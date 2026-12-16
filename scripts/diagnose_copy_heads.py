#!/usr/bin/env python3
"""
Diagnostic script to:
1. Locate copy / induction heads in Qwen3-1.7B (via synthetic prefix-matching attention
   and direct logit attribution for copied tokens).
2. Inspect how RMS-scaled teacher reference embedding noise (matching OPSDTrainer)
   affects reference attention across copy heads vs. non-copy heads on real OPSD batches.
3. Compare clean teacher, noisy teacher, copy-head reference-masked teacher,
   matched-mass non-copy-head reference-masked teacher, and logit-interpolated teacher
   across token buckets (exploration/discourse, verbatim-overlap copy targets, math).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_collator import SelfDistillationDataCollator


# ---------------------------------------------------------------------------
# Custom attention hook for memory-safe per-head stats & selective ref masking
# ---------------------------------------------------------------------------

class AttentionDiagState:
    """Global state used by the custom eager attention implementation during diagnostics."""

    def __init__(self) -> None:
        self.recorder: Callable[[int, torch.Tensor], None] | None = None
        # Optional selective masking of attention logits:
        # mask_heads_by_layer: dict[layer_idx, list[head_idx]]
        # query_mask: bool tensor [T] (True for query positions where mask applies)
        # key_mask: bool tensor [T] (True for key positions to suppress)
        # bias_value: float (e.g., -1e4 or -inf to zero out attention)
        self.mask_heads_by_layer: dict[int, list[int]] | None = None
        self.query_mask: torch.Tensor | None = None
        self.key_mask: torch.Tensor | None = None
        self.bias_value: float = float("-inf")


DIAG_STATE = AttentionDiagState()


def opsd_diag_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None and attention_mask.ndim == 4:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask
    else:
        q_len, k_len = attn_weights.shape[-2], attn_weights.shape[-1]
        if q_len > 1:
            # Standard causal mask for unpadded sequences (matches SDPA is_causal=True)
            causal_bool = torch.ones((q_len, k_len), device=attn_weights.device, dtype=torch.bool).triu(
                diagonal=1 + k_len - q_len
            )
            attn_weights = attn_weights.masked_fill(causal_bool[None, None, :, :], float("-inf"))

    layer_idx = getattr(module, "layer_idx", None)
    if (
        layer_idx is not None
        and DIAG_STATE.mask_heads_by_layer is not None
        and layer_idx in DIAG_STATE.mask_heads_by_layer
        and DIAG_STATE.query_mask is not None
        and DIAG_STATE.key_mask is not None
    ):
        heads = DIAG_STATE.mask_heads_by_layer[layer_idx]
        if heads:
            q_idx = DIAG_STATE.query_mask.to(attn_weights.device)
            k_idx = DIAG_STATE.key_mask.to(attn_weights.device)
            # Only apply when shapes match the full sequence pass (not KV-cached single step)
            if attn_weights.shape[2] == q_idx.shape[0] and attn_weights.shape[3] == k_idx.shape[0]:
                head_tensor = torch.tensor(heads, device=attn_weights.device, dtype=torch.long)
                # Build [1, 1, T, T] boolean mask for (query in completion, key in reference)
                pair_mask = q_idx[:, None] & k_idx[None, :]
                selected = attn_weights[:, head_tensor, :, :]
                if math.isinf(DIAG_STATE.bias_value) and DIAG_STATE.bias_value < 0:
                    selected = selected.masked_fill(pair_mask[None, None, :, :], float("-inf"))
                else:
                    selected = selected + pair_mask[None, None, :, :].to(selected.dtype) * DIAG_STATE.bias_value
                attn_weights[:, head_tensor, :, :] = selected

    attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32)

    if DIAG_STATE.recorder is not None and layer_idx is not None:
        DIAG_STATE.recorder(layer_idx, attn_probs)

    attn_probs_cast = attn_probs.to(query.dtype)
    attn_probs_cast = F.dropout(attn_probs_cast, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_probs_cast, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    # Return None for attn_weights so HF doesn't accumulate all 28 [B, H, L, L] tensors in RAM
    return attn_output, None


ALL_ATTENTION_FUNCTIONS["opsd_diag_attn"] = opsd_diag_attention_forward


@contextmanager
def use_diag_attention(
    model,
    recorder: Callable[[int, torch.Tensor], None] | None = None,
    mask_heads_by_layer: dict[int, list[int]] | None = None,
    query_mask: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    bias_value: float = float("-inf"),
):
    prev_impl = model.config._attn_implementation
    prev_state = (
        DIAG_STATE.recorder,
        DIAG_STATE.mask_heads_by_layer,
        DIAG_STATE.query_mask,
        DIAG_STATE.key_mask,
        DIAG_STATE.bias_value,
    )
    model.config._attn_implementation = "opsd_diag_attn"
    DIAG_STATE.recorder = recorder
    DIAG_STATE.mask_heads_by_layer = mask_heads_by_layer
    DIAG_STATE.query_mask = query_mask
    DIAG_STATE.key_mask = key_mask
    DIAG_STATE.bias_value = bias_value
    try:
        yield
    finally:
        model.config._attn_implementation = prev_impl
        (
            DIAG_STATE.recorder,
            DIAG_STATE.mask_heads_by_layer,
            DIAG_STATE.query_mask,
            DIAG_STATE.key_mask,
            DIAG_STATE.bias_value,
        ) = prev_state


@contextmanager
def noisy_teacher_reference_hook(
    model,
    reference_mask: torch.Tensor,
    noise_std: float,
    generator: torch.Generator | None = None,
):
    """Exact replica of OPSDTrainer._noisy_teacher_reference (RMS-scaled Gaussian noise)."""
    if noise_std <= 0:
        yield
        return

    embeddings = model.get_input_embeddings()
    applied = False

    def add_reference_noise(module, args, output):
        nonlocal applied
        if applied:
            return output
        applied = True
        output = output.clone()
        prompt_embeddings = output[:, : reference_mask.shape[1]]
        mask = reference_mask.to(device=output.device)
        reference_embeddings = prompt_embeddings[mask].float()
        token_rms = reference_embeddings.square().mean(dim=-1, keepdim=True).sqrt()
        if generator is not None:
            noise = torch.randn(
                reference_embeddings.shape,
                dtype=reference_embeddings.dtype,
                device=reference_embeddings.device,
                generator=generator,
            ) * (token_rms * noise_std)
        else:
            noise = torch.randn_like(reference_embeddings) * (token_rms * noise_std)
        prompt_embeddings[mask] = (reference_embeddings + noise).to(output.dtype)
        return output

    handle = embeddings.register_forward_hook(add_reference_noise)
    try:
        yield
        if not applied:
            raise RuntimeError("Teacher forward did not invoke input embeddings.")
    finally:
        handle.remove()


# ---------------------------------------------------------------------------
# Stage 1: Locate copy / induction heads on synthetic repeated-token sequences
# ---------------------------------------------------------------------------

def detect_copy_induction_heads(
    model,
    tokenizer,
    device: torch.device,
    num_seqs: int = 16,
    segment_len: int = 50,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """
    Measure for each (layer, head):
      - induction_attn: attention from second-half pos (1 + P + i) to first-half pos (1 + i + 1)
      - prev_token_attn: attention from pos t to pos t - 1
      - copy_dla: direct logit attribution to copied token t_{i+1} (minus vocab mean)
                  at second-half pos (1 + P + i)
    """
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // num_heads)

    # Sample random non-special token IDs from standard vocab range
    special_ids = set(tokenizer.all_special_ids)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    vocab_low, vocab_high = 1000, min(50000, tokenizer.vocab_size - 100)
    candidate_ids = [tid for tid in range(vocab_low, vocab_high) if tid not in special_ids]
    candidate_tensor = torch.tensor(candidate_ids, dtype=torch.long)

    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        bos_id = tokenizer.eos_token_id

    seqs = []
    for _ in range(num_seqs):
        perm = torch.randperm(len(candidate_tensor), generator=rng)[:segment_len]
        seg = candidate_tensor[perm]
        full = torch.cat([torch.tensor([bos_id], dtype=torch.long), seg, seg], dim=0)
        seqs.append(full)
    input_ids = torch.stack(seqs, dim=0).to(device)  # [B, 1 + 2*P]
    attention_mask = torch.ones_like(input_ids)

    B, T = input_ids.shape
    P = segment_len
    # Query positions in second half: 1 + P + i for i = 0 .. P-2 (predicting t_{i+1})
    q_pos = torch.arange(1 + P, 1 + 2 * P - 1, device=device)  # len P-1
    k_ind_pos = torch.arange(2, 1 + P, device=device)  # pos 1 + i + 1
    target_ids = input_ids[:, 1 + P + 1 : 1 + 2 * P]  # [B, P-1], exact t_{i+1}

    induction_attn = torch.zeros(num_layers, num_heads, dtype=torch.float64)
    prev_token_attn = torch.zeros(num_layers, num_heads, dtype=torch.float64)
    copy_dla = torch.zeros(num_layers, num_heads, dtype=torch.float64)

    # Capture per-layer o_proj inputs at q_pos to compute exact first-order DLA
    o_proj_inputs: dict[int, torch.Tensor] = {}
    final_pre_norm: list[torch.Tensor] = []

    def make_o_proj_pre_hook(l_idx: int):
        def hook(module, args):
            # args[0]: [B, T, num_heads * head_dim]
            o_proj_inputs[l_idx] = args[0][:, q_pos, :].detach().float().cpu()
        return hook

    def final_norm_pre_hook(module, args):
        final_pre_norm.append(args[0][:, q_pos, :].detach().float())

    def attn_recorder(layer_idx: int, attn_probs: torch.Tensor):
        # attn_probs: [B, H, T, T] in float32
        ind = attn_probs[:, :, q_pos, k_ind_pos].mean(dim=(0, 2)).cpu().double()
        induction_attn[layer_idx] = ind
        # Previous token attention across positions 1..T-1
        ar = torch.arange(1, T, device=attn_probs.device)
        prev = attn_probs[:, :, ar, ar - 1].mean(dim=(0, 2)).cpu().double()
        prev_token_attn[layer_idx] = prev

    handles = []
    for l_idx, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_o_proj_pre_hook(l_idx)))
    handles.append(model.model.norm.register_forward_pre_hook(final_norm_pre_hook))

    try:
        with torch.no_grad(), use_diag_attention(model, recorder=attn_recorder):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            # Sanity check: overall model copy accuracy on repeated tokens
            pred_logits = outputs.logits[:, q_pos, :]
            copy_acc = (pred_logits.argmax(dim=-1) == target_ids).float().mean().item()
            copy_prob = F.softmax(pred_logits.float(), dim=-1).gather(
                -1, target_ids.unsqueeze(-1)
            ).mean().item()
    finally:
        for h in handles:
            h.remove()

    # Compute exact first-order DLA using final RMSNorm linear scaling and lm_head
    pre_norm_h = final_pre_norm[0]  # [B, P-1, D] on device
    eps = model.model.norm.variance_epsilon
    inv_rms = torch.rsqrt(pre_norm_h.pow(2).mean(dim=-1, keepdim=True) + eps)  # [B, P-1, 1]
    norm_w = model.model.norm.weight.detach().float()  # [D]
    lm_w = model.lm_head.weight.detach().float()  # [V, D]
    mean_lm_w = lm_w.mean(dim=0, keepdim=True)  # [1, D]
    # Unembedding direction (centered): [B, P-1, D]
    target_dir = (lm_w[target_ids] - mean_lm_w) * norm_w[None, None, :] * inv_rms  # [B, P-1, D]

    for l_idx, layer in enumerate(model.model.layers):
        W_O = layer.self_attn.o_proj.weight.detach().float()  # [D, num_heads * head_dim]
        # Project target_dir back through W_O -> [B, P-1, num_heads, head_dim]
        proj = torch.matmul(target_dir, W_O).view(B, P - 1, num_heads, head_dim)
        h_in = o_proj_inputs[l_idx].to(device).view(B, P - 1, num_heads, head_dim)
        # Dot product per head
        dla = (h_in * proj).sum(dim=-1).mean(dim=(0, 1)).cpu().double()
        copy_dla[l_idx] = dla

    # Combined score: heads that BOTH attend to the next-to-copy token AND push its logit up
    copy_score = induction_attn * torch.clamp(copy_dla, min=0.0)

    return {
        "induction_attn": induction_attn,
        "prev_token_attn": prev_token_attn,
        "copy_dla": copy_dla,
        "copy_score": copy_score,
        "synthetic_copy_acc": copy_acc,
        "synthetic_copy_prob": copy_prob,
    }


# ---------------------------------------------------------------------------
# Token categorization helpers for Stage 4
# ---------------------------------------------------------------------------

CORE_BACKTRACK_WORDS = {
    "wait",
    "alternatively",
    "however",
    "actually",
    "hmm",
    "but",
    "oops",
    "hold",
}

EXPLORATION_WORDS = CORE_BACKTRACK_WORDS | {
    "instead",
    "check",
    "verify",
    "recheck",
    "double",
    "suppose",
    "let",
    "maybe",
    "perhaps",
    "another",
    "different",
    "reconsider",
    "wrong",
    "mistake",
    "careful",
    "again",
}

MATH_PATTERN = re.compile(r"[0-9=+\-*/^\\{}()\[\]<>]|frac|sqrt|boxed|sum|prod|mod|pi|theta|alpha|beta")


def classify_completion_tokens(
    tokenizer,
    completion_ids: list[int],
    reference_ids: list[int],
    min_ngram: int = 2,
) -> dict[str, Any]:
    """
    Build boolean masks over completion positions t in [0, len(completion_ids)):
      - core_backtrack: 'wait', 'alternatively', 'however', 'actually', 'hmm', 'but', ...
      - exploration: broader exploration/verification discourse cues
      - math: digits / operators / LaTeX tokens
      - verbatim_overlap: positions where the preceding n-gram in completion_ids
                          matches an n-gram in reference_ids, plus the literal next
                          reference token id(s) to copy!
    """
    n = len(completion_ids)
    core_backtrack = [False] * n
    exploration = [False] * n
    math_mask = [False] * n
    verbatim_overlap = [False] * n
    # For verbatim_overlap positions, store the literal next token(s) in reference_ids
    verbatim_next_targets: dict[int, list[int]] = {}

    # Build n-gram -> list of next reference tokens lookup
    ngram_to_next: dict[tuple[int, ...], list[int]] = {}
    for i in range(len(reference_ids) - min_ngram):
        key = tuple(reference_ids[i : i + min_ngram])
        nxt = reference_ids[i + min_ngram]
        if key not in ngram_to_next:
            ngram_to_next[key] = [nxt]
        elif nxt not in ngram_to_next[key]:
            ngram_to_next[key].append(nxt)

    for t, tid in enumerate(completion_ids):
        tok_str = tokenizer.decode([tid], skip_special_tokens=False)
        cleaned = re.sub(r"^[^a-zA-Z]+|[^a-zA-Z]+$", "", tok_str).lower()
        if cleaned in CORE_BACKTRACK_WORDS:
            core_backtrack[t] = True
        if cleaned in EXPLORATION_WORDS:
            exploration[t] = True
        if MATH_PATTERN.search(tok_str):
            math_mask[t] = True

        if t >= min_ngram:
            key = tuple(completion_ids[t - min_ngram : t])
            if key in ngram_to_next:
                verbatim_overlap[t] = True
                verbatim_next_targets[t] = ngram_to_next[key]

    return {
        "core_backtrack": torch.tensor(core_backtrack, dtype=torch.bool),
        "exploration": torch.tensor(exploration, dtype=torch.bool),
        "math": torch.tensor(math_mask, dtype=torch.bool),
        "verbatim_overlap": torch.tensor(verbatim_overlap, dtype=torch.bool),
        "verbatim_next_targets": verbatim_next_targets,
    }


def spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x_f = x.flatten().double()
    y_f = y.flatten().double()
    rx = torch.argsort(torch.argsort(x_f)).double()
    ry = torch.argsort(torch.argsort(y_f)).double()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = rx.norm() * ry.norm()
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x_f = x.flatten().double()
    y_f = y.flatten().double()
    x_f = x_f - x_f.mean()
    y_f = y_f - y_f.mean()
    denom = x_f.norm() * y_f.norm()
    return float((x_f * y_f).sum() / denom) if denom > 0 else 0.0


def compute_token_metrics(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    sampled_ids: torch.Tensor,
    temperature: float = 1.1,
    jsd_clip: float = 0.05,
) -> dict[str, torch.Tensor]:
    """
    Compute per-token metrics along completion length L:
      - forward_kl: KL(p_T || p_S)  (matches --beta 0 in run_opsd_1b_2u.sh)
      - clipped_forward_kl: point-wise clipped KL(p_T || p_S) matching OPSDTrainer's jsd_token_clip
      - teacher_entropy: H(p_T)
      - advantage: log p_T(y_t) - log p_S(y_t)
      - teacher_logp_sampled: log p_T(y_t)
    """
    t_logp = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    s_logp = F.log_softmax(student_logits.float() / temperature, dim=-1)
    t_prob = t_logp.exp()

    pointwise_kl = t_prob * (t_logp - s_logp)  # [L, V]
    forward_kl = pointwise_kl.sum(dim=-1)  # [L]
    clipped_forward_kl = torch.clamp(pointwise_kl, max=jsd_clip).sum(dim=-1)  # [L]
    teacher_entropy = -(t_prob * t_logp).sum(dim=-1)  # [L]

    t_sampled = t_logp.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
    s_sampled = s_logp.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
    advantage = t_sampled - s_sampled

    return {
        "forward_kl": forward_kl,
        "clipped_forward_kl": clipped_forward_kl,
        "teacher_entropy": teacher_entropy,
        "advantage": advantage,
        "teacher_logp_sampled": t_sampled,
        "teacher_prob": t_prob,
    }


def select_matched_control_heads(
    ref_attn_clean: torch.Tensor,
    copy_head_set: set[tuple[int, int]],
    induction_attn: torch.Tensor,
    max_control_induction: float = 0.05,
) -> list[tuple[int, int]]:
    """
    Greedily select non-copy heads (with induction_attn < max_control_induction)
    whose total clean attention mass onto the reference matches copy_head_set's
    total clean attention mass onto the reference.
    """
    target_mass = sum(float(ref_attn_clean[l, h]) for (l, h) in copy_head_set)
    num_layers, num_heads = ref_attn_clean.shape

    candidates = []
    for l in range(num_layers):
        for h in range(num_heads):
            if (l, h) in copy_head_set:
                continue
            if float(induction_attn[l, h]) <= max_control_induction:
                candidates.append((float(ref_attn_clean[l, h]), l, h))

    # Sort descending by reference attention mass and greedily match target_mass
    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen: list[tuple[int, int]] = []
    acc = 0.0
    for mass, l, h in candidates:
        if mass <= 0:
            continue
        if acc + mass <= target_mass * 1.05 or len(chosen) == 0:
            chosen.append((l, h))
            acc += mass
        if acc >= target_mass * 0.97:
            break
    return chosen


def heads_to_layer_dict(heads: list[tuple[int, int]]) -> dict[int, list[int]]:
    d: dict[int, list[int]] = {}
    for l, h in heads:
        d.setdefault(l, []).append(h)
    return d


# ---------------------------------------------------------------------------
# Main diagnostic pipeline
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose copy/induction heads under OPSD reference noise.")
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--dataset", type=str, default="siyanzhao/Openthoughts_math_30k_opsd")
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--num_examples", type=int, default=8)
    parser.add_argument("--max_teacher_prompt_tokens", type=int, default=2200)
    parser.add_argument("--max_completion_length", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.1)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--jsd_token_clip", type=float, default=0.05)
    parser.add_argument("--noise_stds", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    parser.add_argument("--primary_noise_std", type=float, default=0.3)
    parser.add_argument("--num_noise_seeds", type=int, default=3)
    parser.add_argument("--top_k_copy_heads", type=int, default=16)
    parser.add_argument("--student_thinking", action="store_true", default=False)
    parser.add_argument("--teacher_thinking", action="store_true", default=True)
    parser.add_argument("--no_teacher_thinking", dest="teacher_thinking", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", type=str, default="scripts/copy_head_diag_results.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading tokenizer & model: {args.model_name_or_path} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    print(f"Model loaded: {num_layers} layers x {num_heads} heads = {num_layers * num_heads} total heads.")

    # =========================================================================
    # STAGE 1: Synthetic Copy / Induction Head Localization
    # =========================================================================
    print("\n" + "=" * 84)
    print("STAGE 1: LOCATING COPY / INDUCTION HEADS (SYNTHETIC REPEATED SEQUENCES)")
    print("=" * 84)
    stage1 = detect_copy_induction_heads(model, tokenizer, device=device, seed=args.seed)
    ind_attn = stage1["induction_attn"]
    prev_attn = stage1["prev_token_attn"]
    copy_dla = stage1["copy_dla"]
    copy_score = stage1["copy_score"]

    print(
        f"Synthetic repeated-sequence copying: acc={stage1['synthetic_copy_acc']:.3f}, "
        f"mean_prob={stage1['synthetic_copy_prob']:.3f}"
    )

    flat_heads = []
    for l in range(num_layers):
        for h in range(num_heads):
            flat_heads.append(
                {
                    "layer": l,
                    "head": h,
                    "induction_attn": float(ind_attn[l, h]),
                    "prev_token_attn": float(prev_attn[l, h]),
                    "copy_dla": float(copy_dla[l, h]),
                    "copy_score": float(copy_score[l, h]),
                }
            )

    top_by_copy = sorted(flat_heads, key=lambda x: x["copy_score"], reverse=True)
    top_by_ind = sorted(flat_heads, key=lambda x: x["induction_attn"], reverse=True)
    top_by_prev = sorted(flat_heads, key=lambda x: x["prev_token_attn"], reverse=True)

    print(f"\nTop {args.top_k_copy_heads} Copy/Induction Heads (ranked by induction_attn * max(copy_dla, 0)):")
    print(f"{'Rank':>4} | {'Head':>7} | {'IndAttn':>8} | {'CopyDLA':>8} | {'CopyScore':>9} | {'PrevAttn':>8}")
    print("-" * 58)
    for rank, item in enumerate(top_by_copy[: args.top_k_copy_heads], 1):
        print(
            f"{rank:4d} | L{item['layer']:02d}H{item['head']:02d}  | "
            f"{item['induction_attn']:8.4f} | {item['copy_dla']:8.3f} | "
            f"{item['copy_score']:9.4f} | {item['prev_token_attn']:8.4f}"
        )

    print("\nTop 8 Previous-Token Heads (sanity check — typically early layers):")
    print(
        "  "
        + ", ".join(
            f"L{x['layer']:02d}H{x['head']:02d} ({x['prev_token_attn']:.3f})"
            for x in top_by_prev[:8]
        )
    )

    copy_heads_topK = [(x["layer"], x["head"]) for x in top_by_copy[: args.top_k_copy_heads]]
    copy_head_set = set(copy_heads_topK)
    ind_heads_topK = [(x["layer"], x["head"]) for x in top_by_ind[: args.top_k_copy_heads]]
    ind_head_set = set(ind_heads_topK)

    print(f"\nTop {args.top_k_copy_heads} Induction Heads (ranked by induction_attn alone):")
    print(
        "  "
        + ", ".join(
            f"L{x['layer']:02d}H{x['head']:02d}(ind={x['induction_attn']:.2f},dla={x['copy_dla']:+.2f})"
            for x in top_by_ind[: args.top_k_copy_heads]
        )
    )

    # =========================================================================
    # STAGE 2: Load Real OPSD Examples & Generate Student On-Policy Rollouts
    # =========================================================================
    print("\n" + "=" * 84)
    print(f"STAGE 2: REAL OPSD ROLLOUTS ({args.dataset}, N={args.num_examples})")
    print("=" * 84)
    ds = load_dataset(args.dataset, split=args.dataset_split)
    collator = SelfDistillationDataCollator(
        tokenizer=tokenizer,
        max_length=20000,
        reason_first=False,
        student_thinking=args.student_thinking,
        teacher_thinking=args.teacher_thinking,
        mask_teacher_reference=True,
    )

    selected_batches = []
    scan_limit = min(len(ds), 300)
    for idx in range(scan_limit):
        item = ds[idx]
        batch = collator([item])
        t_len = int(batch["teacher_prompt_length"])
        ref_tokens = int(batch["teacher_reference_mask"].sum().item())
        if ref_tokens < 40 or t_len > args.max_teacher_prompt_tokens:
            continue
        selected_batches.append((idx, item, batch))
        if len(selected_batches) >= args.num_examples:
            break

    print(
        f"Selected {len(selected_batches)} examples "
        f"(student_thinking={args.student_thinking}, teacher_thinking={args.teacher_thinking})."
    )

    rollouts = []
    for ex_i, (ds_idx, item, batch) in enumerate(selected_batches):
        s_prompt_ids = batch["student_prompts"].to(device)
        s_prompt_mask = batch["student_prompt_attention_mask"].to(device)
        s_prompt_len = s_prompt_ids.shape[1]

        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=s_prompt_ids,
                attention_mask=s_prompt_mask,
                max_new_tokens=args.max_completion_length,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        comp_ids = gen_ids[:, s_prompt_len:]  # [1, L_comp]
        t_prompt_ids = batch["teacher_prompts"].to(device)
        t_ref_mask_prompt = batch["teacher_reference_mask"].to(device)  # [1, L_tprompt]
        t_prompt_len = t_prompt_ids.shape[1]

        t_full_ids = torch.cat([t_prompt_ids, comp_ids], dim=1)
        s_full_ids = gen_ids

        # Build token masks on completion
        ref_token_ids = t_prompt_ids[0][t_ref_mask_prompt[0]].tolist()
        comp_token_list = comp_ids[0].tolist()
        tok_classes = classify_completion_tokens(tokenizer, comp_token_list, ref_token_ids, min_ngram=2)

        n_back = int(tok_classes["core_backtrack"].sum().item())
        n_expl = int(tok_classes["exploration"].sum().item())
        n_verb = int(tok_classes["verbatim_overlap"].sum().item())
        n_math = int(tok_classes["math"].sum().item())
        print(
            f"  Ex {ex_i+1}/{len(selected_batches)} (ds#{ds_idx}): "
            f"t_prompt={t_prompt_len} (ref={len(ref_token_ids)}), comp={len(comp_token_list)} | "
            f"backtrack={n_back}, expl={n_expl}, verbatim2g={n_verb}, math={n_math}"
        )

        rollouts.append(
            {
                "ds_idx": ds_idx,
                "s_full_ids": s_full_ids,
                "s_prompt_len": s_prompt_len,
                "t_full_ids": t_full_ids,
                "t_prompt_len": t_prompt_len,
                "t_ref_mask_prompt": t_ref_mask_prompt,
                "comp_ids": comp_ids[0],
                "tok_classes": tok_classes,
            }
        )

    # =========================================================================
    # STAGE 3: Measure Reference Attention (Clean vs. Noisy Teacher) per Head
    # =========================================================================
    print("\n" + "=" * 84)
    print("STAGE 3: HOW REFERENCE EMBEDDING NOISE AFFECTS ATTENTION ACROSS HEADS")
    print("=" * 84)

    # Track per-head clean reference attention mass & peak attention, and for each noise std
    ref_attn_clean_sum = torch.zeros(num_layers, num_heads, dtype=torch.float64)
    ref_max_clean_sum = torch.zeros(num_layers, num_heads, dtype=torch.float64)
    ref_attn_noisy_sum = {std: torch.zeros(num_layers, num_heads, dtype=torch.float64) for std in args.noise_stds}
    ref_max_noisy_sum = {std: torch.zeros(num_layers, num_heads, dtype=torch.float64) for std in args.noise_stds}

    # Also cache student & clean/primary-noisy teacher logits on CPU per example for Stage 4
    cached_logits: list[dict[str, torch.Tensor]] = []

    for ex_i, r in enumerate(rollouts):
        s_full_ids = r["s_full_ids"]
        t_full_ids = r["t_full_ids"]
        s_prompt_len = r["s_prompt_len"]
        t_prompt_len = r["t_prompt_len"]
        t_ref_mask_prompt = r["t_ref_mask_prompt"]
        T_teacher = t_full_ids.shape[1]
        L_comp = r["comp_ids"].shape[0]

        # Full-sequence boolean masks for teacher pass
        q_comp_mask = torch.zeros(T_teacher, dtype=torch.bool, device=device)
        # Positions predicting completion tokens are t_prompt_len - 1 .. T_teacher - 2
        q_comp_mask[t_prompt_len - 1 : T_teacher - 1] = True
        k_ref_mask = torch.zeros(T_teacher, dtype=torch.bool, device=device)
        k_ref_mask[: t_ref_mask_prompt.shape[1]] = t_ref_mask_prompt[0]

        # 1) Student forward (same attention kernel as teacher for zero kernel-drift)
        with torch.no_grad(), use_diag_attention(model):
            s_out = model(input_ids=s_full_ids, attention_mask=torch.ones_like(s_full_ids), use_cache=False)
            s_logits = s_out.logits[0, s_prompt_len - 1 : -1, :].detach().float().cpu()
            del s_out

        # 2) Clean teacher forward with attention stats
        cur_ref_mass = torch.zeros(num_layers, num_heads, dtype=torch.float64)
        cur_ref_max = torch.zeros(num_layers, num_heads, dtype=torch.float64)

        def make_ref_recorder(mass_buf: torch.Tensor, max_buf: torch.Tensor):
            def rec(layer_idx: int, attn_probs: torch.Tensor):
                # attn_probs: [1, H, T, T] float32
                sub = attn_probs[0][:, q_comp_mask, :][:, :, k_ref_mask]  # [H, L_comp, L_ref]
                mass_buf[layer_idx] = sub.sum(dim=-1).mean(dim=-1).cpu().double()
                max_buf[layer_idx] = sub.max(dim=-1).values.mean(dim=-1).cpu().double()
            return rec

        with torch.no_grad(), use_diag_attention(model, recorder=make_ref_recorder(cur_ref_mass, cur_ref_max)):
            t_out = model(input_ids=t_full_ids, attention_mask=torch.ones_like(t_full_ids), use_cache=False)
            t_clean_logits = t_out.logits[0, t_prompt_len - 1 : -1, :].detach().float().cpu()
            del t_out

        ref_attn_clean_sum += cur_ref_mass
        ref_max_clean_sum += cur_ref_max

        # 3) Noisy teacher forwards across noise_stds (averaged over num_noise_seeds for primary_noise_std)
        primary_noisy_logits_list = []
        for std in args.noise_stds:
            n_seeds = args.num_noise_seeds if abs(std - args.primary_noise_std) < 1e-9 else 1
            std_mass = torch.zeros(num_layers, num_heads, dtype=torch.float64)
            std_max = torch.zeros(num_layers, num_heads, dtype=torch.float64)
            for s_idx in range(n_seeds):
                gen = torch.Generator(device=device).manual_seed(args.seed + 1000 * ex_i + 17 * s_idx + int(std * 100))
                tmp_mass = torch.zeros(num_layers, num_heads, dtype=torch.float64)
                tmp_max = torch.zeros(num_layers, num_heads, dtype=torch.float64)
                with (
                    torch.no_grad(),
                    noisy_teacher_reference_hook(model, t_ref_mask_prompt, std, generator=gen),
                    use_diag_attention(model, recorder=make_ref_recorder(tmp_mass, tmp_max)),
                ):
                    t_nout = model(input_ids=t_full_ids, attention_mask=torch.ones_like(t_full_ids), use_cache=False)
                    if abs(std - args.primary_noise_std) < 1e-9:
                        primary_noisy_logits_list.append(
                            t_nout.logits[0, t_prompt_len - 1 : -1, :].detach().float().cpu()
                        )
                    del t_nout
                std_mass += tmp_mass / n_seeds
                std_max += tmp_max / n_seeds
            ref_attn_noisy_sum[std] += std_mass
            ref_max_noisy_sum[std] += std_max

        cached_logits.append(
            {
                "student": s_logits,
                "clean": t_clean_logits,
                "noisy_list": primary_noisy_logits_list,
                "q_comp_mask": q_comp_mask.cpu(),
                "k_ref_mask": k_ref_mask.cpu(),
            }
        )

    n_ex = len(rollouts)
    ref_attn_clean = ref_attn_clean_sum / n_ex
    ref_max_clean = ref_max_clean_sum / n_ex
    ref_attn_noisy = {std: ref_attn_noisy_sum[std] / n_ex for std in args.noise_stds}
    ref_max_noisy = {std: ref_max_noisy_sum[std] / n_ex for std in args.noise_stds}

    # Select matched-mass non-copy control heads based on clean reference attention
    control_heads = select_matched_control_heads(ref_attn_clean, copy_head_set, ind_attn, max_control_induction=0.05)
    control_head_set = set(control_heads)

    copy_mask_2d = torch.zeros(num_layers, num_heads, dtype=torch.bool)
    for l, h in copy_heads_topK:
        copy_mask_2d[l, h] = True
    ind_mask_2d = torch.zeros(num_layers, num_heads, dtype=torch.bool)
    for l, h in ind_heads_topK:
        ind_mask_2d[l, h] = True
    ctrl_mask_2d = torch.zeros(num_layers, num_heads, dtype=torch.bool)
    for l, h in control_heads:
        ctrl_mask_2d[l, h] = True
    other_mask_2d = (~copy_mask_2d) & (~ind_mask_2d) & (~ctrl_mask_2d)

    print(
        f"\nMatched-mass non-copy control set: {len(control_heads)} heads "
        f"(total clean ref_attn = {ref_attn_clean[ctrl_mask_2d].sum():.4f} vs. "
        f"top-{len(copy_heads_topK)} copy heads = {ref_attn_clean[copy_mask_2d].sum():.4f})"
    )
    print(
        "  Control heads: "
        + ", ".join(f"L{l:02d}H{h:02d}({ref_attn_clean[l,h]:.3f})" for l, h in control_heads[:12])
        + (" ..." if len(control_heads) > 12 else "")
    )

    # Print correlations & group summaries across noise stds
    eps_rel = 1e-4
    stage3_summary: dict[str, Any] = {}
    for std in args.noise_stds:
        drop_abs = ref_attn_clean - ref_attn_noisy[std]
        drop_rel = drop_abs / (ref_attn_clean + eps_rel)
        max_drop_rel = (ref_max_clean - ref_max_noisy[std]) / (ref_max_clean + eps_rel)

        # Restrict relative-drop correlations to heads with non-trivial reference attention (>0.01)
        active = ref_attn_clean > 0.01
        r_ind_abs = spearman_corr(ind_attn, drop_abs)
        r_ind_rel_all = spearman_corr(ind_attn, drop_rel)
        r_ind_rel_act = spearman_corr(ind_attn[active], drop_rel[active])
        r_copy_abs = spearman_corr(copy_score, drop_abs)
        r_copy_rel_act = spearman_corr(copy_score[active], drop_rel[active])
        r_ind_maxrel_act = spearman_corr(ind_attn[active], max_drop_rel[active])

        def group_stats(m: torch.Tensor) -> dict[str, float]:
            c_m = float(ref_attn_clean[m].mean())
            n_m = float(ref_attn_noisy[std][m].mean())
            c_pk = float(ref_max_clean[m].mean())
            n_pk = float(ref_max_noisy[std][m].mean())
            return {
                "clean_ref_attn": c_m,
                "noisy_ref_attn": n_m,
                "abs_drop": c_m - n_m,
                "rel_drop_pct": 100.0 * (c_m - n_m) / max(c_m, 1e-8),
                "clean_ref_peak": c_pk,
                "noisy_ref_peak": n_pk,
                "peak_rel_drop_pct": 100.0 * (c_pk - n_pk) / max(c_pk, 1e-8),
            }

        g_copy = group_stats(copy_mask_2d)
        g_ind = group_stats(ind_mask_2d)
        g_ctrl = group_stats(ctrl_mask_2d)
        g_other = group_stats(other_mask_2d)

        # Layer bands
        bands = {"Early(L0-8)": slice(0, 9), "Mid(L9-18)": slice(9, 19), "Late(L19-27)": slice(19, 28)}
        band_stats = {}
        for bname, bslice in bands.items():
            bm = torch.zeros(num_layers, num_heads, dtype=torch.bool)
            bm[bslice, :] = True
            band_stats[bname] = group_stats(bm)

        stage3_summary[str(std)] = {
            "spearman_ind_vs_abs_drop": r_ind_abs,
            "spearman_ind_vs_rel_drop_all": r_ind_rel_all,
            "spearman_ind_vs_rel_drop_active": r_ind_rel_act,
            "spearman_copyscore_vs_abs_drop": r_copy_abs,
            "spearman_copyscore_vs_rel_drop_active": r_copy_rel_act,
            "spearman_ind_vs_peak_rel_drop_active": r_ind_maxrel_act,
            "groups": {"copy_topK": g_copy, "ind_topK": g_ind, "matched_noncopy": g_ctrl, "other": g_other},
            "bands": band_stats,
        }

        print(f"\n--- Noise std = {std} ---")
        print(
            f"  Spearman(ind_attn, abs_drop)={r_ind_abs:+.3f} | "
            f"Spearman(ind_attn, rel_drop | active)={r_ind_rel_act:+.3f} | "
            f"Spearman(copy_score, rel_drop | active)={r_copy_rel_act:+.3f} | "
            f"Spearman(ind_attn, peak_rel_drop | active)={r_ind_maxrel_act:+.3f}"
        )
        print(
            f"  {'Group':<18} | {'CleanMass':>9} | {'NoisyMass':>9} | {'RelDrop%':>8} | "
            f"{'CleanPeak':>9} | {'NoisyPeak':>9} | {'PeakDrop%':>9}"
        )
        print("  " + "-" * 79)
        for gname, gs in [
            ("TopK Copy(DLA)", g_copy),
            ("TopK Ind(Attn)", g_ind),
            ("Matched NonCopy", g_ctrl),
            ("Other Heads", g_other),
        ]:
            print(
                f"  {gname:<18} | {gs['clean_ref_attn']:9.4f} | {gs['noisy_ref_attn']:9.4f} | "
                f"{gs['rel_drop_pct']:+7.2f}% | {gs['clean_ref_peak']:9.4f} | "
                f"{gs['noisy_ref_peak']:9.4f} | {gs['peak_rel_drop_pct']:+8.2f}%"
            )
        print(
            "  Layer bands rel_drop%: "
            + ", ".join(f"{bn}={bs['rel_drop_pct']:+.1f}% (clean={bs['clean_ref_attn']:.3f})" for bn, bs in band_stats.items())
        )

    # Print per-head table for top-K copy heads at primary noise std
    pstd = args.primary_noise_std
    print(f"\nPer-head reference attention for Top {args.top_k_copy_heads} Copy Heads (noise_std={pstd}):")
    print(
        f"  {'Head':>7} | {'IndAttn':>7} | {'CopyDLA':>7} | {'CleanMass':>9} | "
        f"{'NoisyMass':>9} | {'RelDrop%':>8} | {'CleanPeak':>9} | {'PeakDrop%':>9}"
    )
    print("  " + "-" * 80)
    for l, h in copy_heads_topK:
        cm = float(ref_attn_clean[l, h])
        nm = float(ref_attn_noisy[pstd][l, h])
        cp = float(ref_max_clean[l, h])
        np_ = float(ref_max_noisy[pstd][l, h])
        print(
            f"  L{l:02d}H{h:02d}  | {ind_attn[l,h]:7.3f} | {copy_dla[l,h]:7.2f} | "
            f"{cm:9.4f} | {nm:9.4f} | {100*(cm-nm)/max(cm,1e-8):+7.1f}% | "
            f"{cp:9.4f} | {100*(cp-np_)/max(cp,1e-8):+8.1f}%"
        )

    # =========================================================================
    # STAGE 4: Counterfactual Copy-Head Masking vs. Noise vs. Logit Interp
    # =========================================================================
    print("\n" + "=" * 84)
    print(f"STAGE 4: COUNTERFACTUAL INTERVENTIONS & TOKEN-STRATIFIED ANALYSIS (noise_std={pstd})")
    print("=" * 84)

    copy_mask_dict = heads_to_layer_dict(copy_heads_topK)
    ind_mask_dict = heads_to_layer_dict(ind_heads_topK)
    ctrl_mask_dict = heads_to_layer_dict(control_heads)
    # Also test uniform soft attenuation across ALL heads to reference (bias = -1.0)
    all_heads_dict = {l: list(range(num_heads)) for l in range(num_layers)}

    variant_names = [
        "clean_teacher",
        f"noisy_ref_{pstd}",
        "mask_copy_heads_ref",
        "mask_ind_heads_ref",
        "mask_noncopy_ctrl_ref",
        "uniform_ref_bias_-1",
        "logit_interp_matched",
    ]

    # First run counterfactual teacher forwards
    for ex_i, r in enumerate(rollouts):
        t_full_ids = r["t_full_ids"]
        t_prompt_len = r["t_prompt_len"]
        q_comp_mask = cached_logits[ex_i]["q_comp_mask"].to(device)
        k_ref_mask = cached_logits[ex_i]["k_ref_mask"].to(device)

        with torch.no_grad(), use_diag_attention(
            model,
            mask_heads_by_layer=copy_mask_dict,
            query_mask=q_comp_mask,
            key_mask=k_ref_mask,
            bias_value=float("-inf"),
        ):
            out = model(input_ids=t_full_ids, attention_mask=torch.ones_like(t_full_ids), use_cache=False)
            cached_logits[ex_i]["mask_copy_heads_ref"] = out.logits[0, t_prompt_len - 1 : -1, :].detach().float().cpu()
            del out

        with torch.no_grad(), use_diag_attention(
            model,
            mask_heads_by_layer=ind_mask_dict,
            query_mask=q_comp_mask,
            key_mask=k_ref_mask,
            bias_value=float("-inf"),
        ):
            out = model(input_ids=t_full_ids, attention_mask=torch.ones_like(t_full_ids), use_cache=False)
            cached_logits[ex_i]["mask_ind_heads_ref"] = out.logits[0, t_prompt_len - 1 : -1, :].detach().float().cpu()
            del out

        with torch.no_grad(), use_diag_attention(
            model,
            mask_heads_by_layer=ctrl_mask_dict,
            query_mask=q_comp_mask,
            key_mask=k_ref_mask,
            bias_value=float("-inf"),
        ):
            out = model(input_ids=t_full_ids, attention_mask=torch.ones_like(t_full_ids), use_cache=False)
            cached_logits[ex_i]["mask_noncopy_ctrl_ref"] = out.logits[0, t_prompt_len - 1 : -1, :].detach().float().cpu()
            del out

        with torch.no_grad(), use_diag_attention(
            model,
            mask_heads_by_layer=all_heads_dict,
            query_mask=q_comp_mask,
            key_mask=k_ref_mask,
            bias_value=-1.0,
        ):
            out = model(input_ids=t_full_ids, attention_mask=torch.ones_like(t_full_ids), use_cache=False)
            cached_logits[ex_i]["uniform_ref_bias_-1"] = out.logits[0, t_prompt_len - 1 : -1, :].detach().float().cpu()
            del out

    # Find logit-interpolation alpha (z = (1-a)*z_student + a*z_clean) matching noisy teacher's mean KL(T||S)
    def eval_mean_kl(variant_key: str) -> float:
        vals = []
        for ex_i, r in enumerate(rollouts):
            s_log = cached_logits[ex_i]["student"]
            comp = r["comp_ids"].cpu()
            if variant_key == "noisy":
                ex_kls = [
                    compute_token_metrics(nl, s_log, comp, args.temperature, args.jsd_token_clip)["forward_kl"].mean().item()
                    for nl in cached_logits[ex_i]["noisy_list"]
                ]
                vals.append(sum(ex_kls) / len(ex_kls))
            else:
                m = compute_token_metrics(
                    cached_logits[ex_i][variant_key], s_log, comp, args.temperature, args.jsd_token_clip
                )
                vals.append(m["forward_kl"].mean().item())
        return sum(vals) / len(vals)

    target_noisy_kl = eval_mean_kl("noisy")
    best_alpha = 0.5
    best_diff = 1e9
    for alpha_grid in [i / 20.0 for i in range(1, 21)]:
        kls = []
        for ex_i, r in enumerate(rollouts):
            s_log = cached_logits[ex_i]["student"]
            c_log = cached_logits[ex_i]["clean"]
            z = (1.0 - alpha_grid) * s_log + alpha_grid * c_log
            kls.append(
                compute_token_metrics(z, s_log, r["comp_ids"].cpu(), args.temperature, args.jsd_token_clip)[
                    "forward_kl"
                ]
                .mean()
                .item()
            )
        mk = sum(kls) / len(kls)
        if abs(mk - target_noisy_kl) < best_diff:
            best_diff = abs(mk - target_noisy_kl)
            best_alpha = alpha_grid

    for ex_i in range(len(rollouts)):
        cached_logits[ex_i]["logit_interp_matched"] = (
            (1.0 - best_alpha) * cached_logits[ex_i]["student"] + best_alpha * cached_logits[ex_i]["clean"]
        )
    print(f"Matched logit interpolation weight alpha = {best_alpha:.2f} (matches noisy KL={target_noisy_kl:.4f}).")

    # Bucketed metrics aggregation
    buckets = ["all", "core_backtrack", "exploration", "verbatim_overlap", "math"]
    agg: dict[str, dict[str, dict[str, list[float]]]] = {
        v: {
            b: {"kl": [], "clip_kl": [], "ent": [], "adv": [], "verb_copy_p": []}
            for b in buckets
        }
        for v in variant_names
    }
    # Logit-shift cosine similarity vs. noisy teacher shift (z_variant - z_clean) vs (z_noisy_mean - z_clean)
    shift_cos: dict[str, list[float]] = {v: [] for v in variant_names if v not in ("clean_teacher", f"noisy_ref_{pstd}")}
    kl_from_clean: dict[str, list[float]] = {v: [] for v in variant_names if v != "clean_teacher"}

    for ex_i, r in enumerate(rollouts):
        s_log = cached_logits[ex_i]["student"]
        c_log = cached_logits[ex_i]["clean"]
        noisy_list = cached_logits[ex_i]["noisy_list"]
        noisy_mean_log = torch.stack(noisy_list, dim=0).mean(dim=0)
        comp = r["comp_ids"].cpu()
        tc = r["tok_classes"]
        L_comp = comp.shape[0]

        bucket_masks = {
            "all": torch.ones(L_comp, dtype=torch.bool),
            "core_backtrack": tc["core_backtrack"],
            "exploration": tc["exploration"],
            "verbatim_overlap": tc["verbatim_overlap"],
            "math": tc["math"],
        }
        verb_targets = tc["verbatim_next_targets"]

        c_logp = F.log_softmax(c_log / args.temperature, dim=-1)
        c_prob = c_logp.exp()
        noisy_delta = (noisy_mean_log - c_log)  # [L, V]

        def record_variant(vname: str, logits_list: list[torch.Tensor]):
            # Average metrics across seeds (for noisy) or single forward (for deterministic variants)
            for logits in logits_list:
                m = compute_token_metrics(logits, s_log, comp, args.temperature, args.jsd_token_clip)
                if vname != "clean_teacher":
                    v_logp = F.log_softmax(logits / args.temperature, dim=-1)
                    kl_c = (c_prob * (c_logp - v_logp)).sum(dim=-1).mean().item()
                    kl_from_clean[vname].append(kl_c)
                if vname in shift_cos:
                    delta = logits - c_log
                    cos = F.cosine_similarity(delta, noisy_delta, dim=-1).mean().item()
                    shift_cos[vname].append(cos)

                for bname, bmask in bucket_masks.items():
                    if bmask.any():
                        agg[vname][bname]["kl"].extend(m["forward_kl"][bmask].tolist())
                        agg[vname][bname]["clip_kl"].extend(m["clipped_forward_kl"][bmask].tolist())
                        agg[vname][bname]["ent"].extend(m["teacher_entropy"][bmask].tolist())
                        agg[vname][bname]["adv"].extend(m["advantage"][bmask].tolist())

                # Exact probability assigned to literal next token in reference on verbatim-overlap positions
                if verb_targets:
                    t_prob = m["teacher_prob"]
                    for pos, tgt_ids in verb_targets.items():
                        # Sum prob over valid literal next reference token(s)
                        p_copy = float(t_prob[pos, tgt_ids].sum().item())
                        agg[vname]["verbatim_overlap"]["verb_copy_p"].append(p_copy)

        record_variant("clean_teacher", [c_log])
        record_variant(f"noisy_ref_{pstd}", noisy_list)
        record_variant("mask_copy_heads_ref", [cached_logits[ex_i]["mask_copy_heads_ref"]])
        record_variant("mask_ind_heads_ref", [cached_logits[ex_i]["mask_ind_heads_ref"]])
        record_variant("mask_noncopy_ctrl_ref", [cached_logits[ex_i]["mask_noncopy_ctrl_ref"]])
        record_variant("uniform_ref_bias_-1", [cached_logits[ex_i]["uniform_ref_bias_-1"]])
        record_variant("logit_interp_matched", [cached_logits[ex_i]["logit_interp_matched"]])

    def mean_or_nan(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    # Print comprehensive tables per bucket
    stage4_summary: dict[str, Any] = {
        "matched_logit_interp_alpha": best_alpha,
        "kl_from_clean_teacher": {k: mean_or_nan(v) for k, v in kl_from_clean.items()},
        "logit_shift_cos_vs_noisy": {k: mean_or_nan(v) for k, v in shift_cos.items()},
        "buckets": {},
    }

    print("\nOverall shift relative to Clean Teacher:")
    print(f"  {'Variant':<24} | {'KL(clean||var)':>14} | {'Cos(Δz, Δz_noisy)':>17}")
    print("  " + "-" * 62)
    for v in variant_names[1:]:
        kl_c = mean_or_nan(kl_from_clean[v])
        cs = mean_or_nan(shift_cos[v]) if v in shift_cos else 1.0
        print(f"  {v:<24} | {kl_c:14.4f} | {cs:17.4f}")

    for bname in buckets:
        n_tok = len(agg["clean_teacher"][bname]["kl"])
        print(f"\nBucket: {bname} (n_tokens={n_tok})")
        extra_col = " | {'CopyP(ref_nxt)':>14}" if bname == "verbatim_overlap" else ""
        header = f"  {'Variant':<24} | {'KL(T||S)':>9} | {'ClipKL':>8} | {'H(T)':>7} | {'Adv(T-S)':>9}"
        if bname == "verbatim_overlap":
            header += f" | {'CopyP(ref_nxt)':>14}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        stage4_summary["buckets"][bname] = {"n_tokens": n_tok, "variants": {}}
        for v in variant_names:
            d = agg[v][bname]
            row = {
                "forward_kl": mean_or_nan(d["kl"]),
                "clipped_kl": mean_or_nan(d["clip_kl"]),
                "entropy": mean_or_nan(d["ent"]),
                "advantage": mean_or_nan(d["adv"]),
            }
            line = (
                f"  {v:<24} | {row['forward_kl']:9.4f} | {row['clipped_kl']:8.4f} | "
                f"{row['entropy']:7.4f} | {row['advantage']:+9.4f}"
            )
            if bname == "verbatim_overlap":
                row["verbatim_ref_next_prob"] = mean_or_nan(d["verb_copy_p"])
                line += f" | {row['verbatim_ref_next_prob']:14.4f}"
            print(line)
            stage4_summary["buckets"][bname]["variants"][v] = row

    # Save full JSON results
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "args": vars(args),
        "stage1": {
            "synthetic_copy_acc": stage1["synthetic_copy_acc"],
            "synthetic_copy_prob": stage1["synthetic_copy_prob"],
            "top_copy_heads": top_by_copy[:32],
            "top_induction_heads": top_by_ind[:32],
            "top_prev_token_heads": top_by_prev[:16],
        },
        "stage3": stage3_summary,
        "stage4": stage4_summary,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved detailed diagnostic results to {out_path}")


if __name__ == "__main__":
    main()
