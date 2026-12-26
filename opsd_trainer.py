# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import random
import re
import textwrap
import warnings
from collections import defaultdict, deque
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from math import isfinite, log, log1p
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from accelerate import PartialState
from accelerate.utils import DistributedType, broadcast_object_list, gather_object, is_peft_model
from datasets import Dataset, IterableDataset
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers.data.data_collator import DataCollator
from transformers.feature_extraction_utils import FeatureExtractionMixin
from transformers.generation.configuration_utils import GenerationConfig
from transformers.image_processing_utils import BaseImageProcessor
from transformers.integrations.integration_utils import is_wandb_available
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState
from transformers.trainer_utils import EvalPrediction
from transformers.utils import (
    is_flash_attn_2_available,
    is_liger_kernel_available,
    is_peft_available,
    is_rich_available,
)

from trl.data_utils import is_conversational, maybe_convert_to_chatml, pack_dataset, truncate_dataset
from trl.extras.profiling import profiling_decorator
from trl.extras.vllm_client import VLLMClient
from trl.import_utils import is_vllm_available
from trl.models import prepare_deepspeed
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.utils import (
    DataCollatorForChatML,
    disable_dropout_in_model,
    empty_cache,
    ensure_master_addr_port,
    pad,
)
from trl.experimental.gold.gold_config import GOLDConfig
from data_collator import SelfDistillationDataCollator
from vllm_gpu_uuid import enable_vllm_registry_gpu_uuid_support


if is_peft_available():
    from peft import PeftConfig

if is_wandb_available():
    import wandb

if is_vllm_available():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

if is_rich_available():
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text


VALID_JSD_CLIP_MODES = ("pointwise", "pointwise_log1p", "bregman_log1p", "bregman_clamp")

_REASONING_WAIT_RE = re.compile(r"\bwait\b", re.IGNORECASE)
_REASONING_ALT_RE = re.compile(r"\balternatively\b", re.IGNORECASE)
_REASONING_BACKTRACK_RE = re.compile(
    r"\b(?:wait|alternatively|however|actually|hmm|hold on|let me check|double check)\b",
    re.IGNORECASE,
)


def _compute_reasoning_cue_metrics(completions: list[str]) -> dict[str, float]:
    """Compute rollout-level reconsideration/backtracking frequencies for W&B monitoring."""
    if not completions:
        return {}
    n = float(len(completions))
    wait_sum = alt_sum = bt_sum = 0.0
    wait_rate_sum = alt_rate_sum = bt_rate_sum = 0.0
    char_sum = boxed_sum = 0.0
    for comp in completions:
        text = comp.replace("<|endoftext|>", "").replace("<|im_end|>", "").strip()
        char_len = len(text)
        kchars = max(char_len / 1000.0, 1e-3)
        wc = len(_REASONING_WAIT_RE.findall(text))
        ac = len(_REASONING_ALT_RE.findall(text))
        bc = len(_REASONING_BACKTRACK_RE.findall(text))
        wait_sum += wc
        alt_sum += ac
        bt_sum += bc
        wait_rate_sum += wc / kchars
        alt_rate_sum += ac / kchars
        bt_rate_sum += bc / kchars
        char_sum += char_len
        if "\\boxed{" in text:
            boxed_sum += 1.0
    return {
        "reasoning/wait_per_gen": wait_sum / n,
        "reasoning/alternatively_per_gen": alt_sum / n,
        "reasoning/backtrack_per_gen": bt_sum / n,
        "reasoning/wait_per_1k_chars": wait_rate_sum / n,
        "reasoning/alternatively_per_1k_chars": alt_rate_sum / n,
        "reasoning/backtrack_per_1k_chars": bt_rate_sum / n,
        "reasoning/mean_chars": char_sum / n,
        "reasoning/boxed_rate": boxed_sum / n,
    }


WR_WRAP_WORDS = ("Therefore", "Thus", "So", "Hence", "Finally", "Great", "Done", "Conclusion")
WR_RECHECK_WORDS = ("Wait", "Alternatively", "Let", "But", "However", "Actually", "Hmm", "Hold")


def _collect_wr_token_ids(tokenizer, words) -> list[int]:
    ids = set()
    for w in words:
        for variant in (w, " " + w, "\n" + w):
            enc = tokenizer.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
    return sorted(ids)


class _ChunkedBregmanJSDLoss(torch.autograd.Function):
    """Memory-efficient float32 chunked per-vocab non-negative Bregman JSD/KL loss."""

    @staticmethod
    def forward(
        ctx,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        beta: float,
        temperature: float,
        top_k: int | None,
        token_clip: float,
        clip_mode: str,
        logits_are_probs: bool,
        denom: float,
        entropy_gate: bool = False,
        normalize_by_gated: bool = False,
        base_entropy: torch.Tensor | None = None,
        wr_pos_weight: float = 1.0,
        wr_wrap_ids: torch.Tensor | None = None,
        wr_recheck_ids: torch.Tensor | None = None,
        wr_all_ids: torch.Tensor | None = None,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        num_tokens = student_logits.size(0)
        needs_grad = student_logits.requires_grad
        grad_student = torch.empty_like(student_logits) if needs_grad else None
        total_loss = student_logits.new_zeros((), dtype=torch.float32)
        num_kept = 0
        wr_active = (
            wr_pos_weight != 1.0
            and wr_wrap_ids is not None
            and wr_recheck_ids is not None
            and wr_all_ids is not None
        )
        if wr_active and top_k is not None and top_k > 0:
            raise ValueError("wr_pos_weight != 1.0 requires top_k=None (full vocabulary).")

        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            s_chunk = student_logits[start:end].float()
            t_chunk = teacher_logits[start:end].float()
            topk_idx = None

            if logits_are_probs:
                s_prob = s_chunk.clamp_min(1e-8)
                t_prob = t_chunk.clamp_min(1e-8)
                s_logp = s_prob.log()
                t_logp = t_prob.log()
            else:
                s_scaled = s_chunk / temperature
                t_scaled = t_chunk / temperature
                if top_k is not None and top_k > 0:
                    _, topk_idx = torch.topk(t_scaled, k=top_k, dim=-1)
                    s_scaled = torch.gather(s_scaled, dim=-1, index=topk_idx)
                    t_scaled = torch.gather(t_scaled, dim=-1, index=topk_idx)
                s_logp = F.log_softmax(s_scaled, dim=-1)
                t_logp = F.log_softmax(t_scaled, dim=-1)
                s_prob = s_logp.exp()
                t_prob = t_logp.exp()

            if beta == 0.0:
                kl_term = torch.where(t_prob > 0, t_prob * (t_logp - s_logp), torch.zeros_like(t_prob))
                b = (kl_term - t_prob + s_prob).clamp_min(0.0)
                db_dlogps = s_prob - t_prob
            elif beta == 1.0:
                kl_term = torch.where(s_prob > 0, s_prob * (s_logp - t_logp), torch.zeros_like(s_prob))
                b = (kl_term - s_prob + t_prob).clamp_min(0.0)
                db_dlogps = kl_term
            else:
                m_logp = torch.logsumexp(
                    torch.stack([s_logp + log1p(-beta), t_logp + log(beta)]),
                    dim=0,
                )
                t_term = torch.where(t_prob > 0, t_prob * (t_logp - m_logp), torch.zeros_like(t_prob))
                s_term = torch.where(s_prob > 0, s_prob * (s_logp - m_logp), torch.zeros_like(s_prob))
                b = (beta * t_term + (1.0 - beta) * s_term).clamp_min(0.0)
                db_dlogps = (1.0 - beta) * s_term

            if clip_mode == "bregman_log1p":
                damped = token_clip * torch.log1p(b / token_clip)
                weight = 1.0 / (1.0 + b / token_clip)
            else:
                damped = b.clamp(max=token_clip)
                weight = (b < token_clip).to(b.dtype)

            keep_f = None
            if entropy_gate:
                h_ref = (
                    base_entropy[start:end].float()
                    if base_entropy is not None
                    else -(s_prob * s_logp).sum(dim=-1)
                )
                h_t = -(t_prob * t_logp).sum(dim=-1)
                keep = h_t > h_ref
                num_kept += int(keep.sum().item())
                keep_f = keep.to(damped.dtype).unsqueeze(-1)
                damped = damped * keep_f

            wr_scale = None
            if wr_active:
                s_pw = s_prob[:, wr_wrap_ids].sum(dim=-1)
                s_pr = s_prob[:, wr_recheck_ids].sum(dim=-1)
                t_pw = t_prob[:, wr_wrap_ids].sum(dim=-1)
                t_pr = t_prob[:, wr_recheck_ids].sum(dim=-1)
                is_wr_pos = (s_pw + s_pr + t_pw + t_pr) > 0.1
                wr_up = (t_pw.clamp_min(1e-12) * s_pr.clamp_min(1e-12)) > (
                    s_pw.clamp_min(1e-12) * t_pr.clamp_min(1e-12)
                )
                wr_scale = torch.where(is_wr_pos & wr_up, wr_pos_weight, 1.0).to(damped.dtype).unsqueeze(-1)
                damped = damped * wr_scale

            total_loss = total_loss + damped.sum()

            if needs_grad:
                g = weight * db_dlogps
                if keep_f is not None:
                    g = g * keep_f
                if wr_scale is not None:
                    g = g * wr_scale
                if logits_are_probs:
                    grad_chunk = torch.where(s_chunk > 1e-8, g / s_prob, torch.zeros_like(g))
                    grad_student[start:end] = grad_chunk.to(student_logits.dtype)
                else:
                    grad_scaled = (g - s_prob * g.sum(dim=-1, keepdim=True)) / temperature
                    if topk_idx is not None:
                        grad_full = torch.zeros_like(s_chunk, dtype=student_logits.dtype)
                        grad_full.scatter_(dim=-1, index=topk_idx, src=grad_scaled.to(student_logits.dtype))
                        grad_student[start:end] = grad_full
                    else:
                        grad_student[start:end] = grad_scaled.to(student_logits.dtype)

        if entropy_gate and normalize_by_gated:
            denom = float(max(num_kept, 1))
        ctx.denom = denom
        if needs_grad:
            ctx.save_for_backward(grad_student)
        else:
            ctx.save_for_backward()
        return (total_loss / denom).to(student_logits.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.saved_tensors:
            return (None,) * 17
        (grad_student,) = ctx.saved_tensors
        scale = (grad_output.float() / ctx.denom).to(grad_student.dtype)
        return grad_student * scale, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None


class _ChunkedPointwiseJSDLoss(torch.autograd.Function):
    """Memory-efficient float32 chunked per-vocab signed pointwise JSD/KL loss (hard clamp or smooth log1p)."""

    @staticmethod
    def forward(
        ctx,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        beta: float,
        temperature: float,
        top_k: int | None,
        token_clip: float | None,
        token_clip_min: float | None,
        clip_mode: str,
        logits_are_probs: bool,
        denom: float,
        entropy_gate: bool = False,
        normalize_by_gated: bool = False,
        base_entropy: torch.Tensor | None = None,
        wr_pos_weight: float = 1.0,
        wr_wrap_ids: torch.Tensor | None = None,
        wr_recheck_ids: torch.Tensor | None = None,
        wr_all_ids: torch.Tensor | None = None,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        num_tokens = student_logits.size(0)
        needs_grad = student_logits.requires_grad
        grad_student = torch.empty_like(student_logits) if needs_grad else None
        total_loss = student_logits.new_zeros((), dtype=torch.float32)
        num_kept = 0
        wr_active = (
            wr_pos_weight != 1.0
            and wr_wrap_ids is not None
            and wr_recheck_ids is not None
            and wr_all_ids is not None
        )
        if wr_active and top_k is not None and top_k > 0:
            raise ValueError("wr_pos_weight != 1.0 requires top_k=None (full vocabulary).")

        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            s_chunk = student_logits[start:end].float()
            t_chunk = teacher_logits[start:end].float()
            topk_idx = None

            if logits_are_probs:
                s_prob = s_chunk.clamp_min(1e-8)
                t_prob = t_chunk.clamp_min(1e-8)
                s_logp = s_prob.log()
                t_logp = t_prob.log()
            else:
                s_scaled = s_chunk / temperature
                t_scaled = t_chunk / temperature
                if top_k is not None and top_k > 0:
                    _, topk_idx = torch.topk(t_scaled, k=top_k, dim=-1)
                    s_scaled = torch.gather(s_scaled, dim=-1, index=topk_idx)
                    t_scaled = torch.gather(t_scaled, dim=-1, index=topk_idx)
                s_logp = F.log_softmax(s_scaled, dim=-1)
                t_logp = F.log_softmax(t_scaled, dim=-1)
                s_prob = s_logp.exp()
                t_prob = t_logp.exp()

            if beta == 0.0:
                ell = torch.where(t_prob > 0, t_prob * (t_logp - s_logp), torch.zeros_like(t_prob))
                dell_dlogps = -t_prob
            elif beta == 1.0:
                ell = torch.where(s_prob > 0, s_prob * (s_logp - t_logp), torch.zeros_like(s_prob))
                dell_dlogps = ell + s_prob
            else:
                m_logp = torch.logsumexp(
                    torch.stack([s_logp + log1p(-beta), t_logp + log(beta)]),
                    dim=0,
                )
                t_term = torch.where(t_prob > 0, t_prob * (t_logp - m_logp), torch.zeros_like(t_prob))
                s_term = torch.where(s_prob > 0, s_prob * (s_logp - m_logp), torch.zeros_like(s_prob))
                ell = beta * t_term + (1.0 - beta) * s_term
                dell_dlogps = (1.0 - beta) * s_term

            if token_clip is None and token_clip_min is None:
                damped = ell
                weight = None
            elif clip_mode == "pointwise_log1p":
                damped = ell
                weight = torch.ones_like(ell) if needs_grad else None
                if token_clip is not None:
                    excess_pos = (ell - token_clip).clamp_min(0.0)
                    damped = damped - excess_pos + token_clip * torch.log1p(excess_pos / token_clip)
                    if needs_grad:
                        weight = torch.where(ell > token_clip, 1.0 / (1.0 + excess_pos / token_clip), weight)
                if token_clip_min is not None:
                    neg_scale = (
                        abs(token_clip_min)
                        if token_clip_min < 0
                        else (token_clip if token_clip is not None else 0.05)
                    )
                    excess_neg = (token_clip_min - ell).clamp_min(0.0)
                    damped = damped + excess_neg - neg_scale * torch.log1p(excess_neg / neg_scale)
                    if needs_grad:
                        weight = torch.where(ell < token_clip_min, 1.0 / (1.0 + excess_neg / neg_scale), weight)
            else:
                damped = ell.clamp(min=token_clip_min, max=token_clip)
                if needs_grad:
                    weight = torch.ones_like(ell)
                    if token_clip is not None:
                        weight = weight * (ell < token_clip).to(ell.dtype)
                    if token_clip_min is not None:
                        weight = weight * (ell > token_clip_min).to(ell.dtype)
                else:
                    weight = None

            keep_f = None
            if entropy_gate:
                h_ref = (
                    base_entropy[start:end].float()
                    if base_entropy is not None
                    else -(s_prob * s_logp).sum(dim=-1)
                )
                h_t = -(t_prob * t_logp).sum(dim=-1)
                keep = h_t > h_ref
                num_kept += int(keep.sum().item())
                keep_f = keep.to(damped.dtype).unsqueeze(-1)
                damped = damped * keep_f

            wr_scale = None
            if wr_active:
                s_pw = s_prob[:, wr_wrap_ids].sum(dim=-1)
                s_pr = s_prob[:, wr_recheck_ids].sum(dim=-1)
                t_pw = t_prob[:, wr_wrap_ids].sum(dim=-1)
                t_pr = t_prob[:, wr_recheck_ids].sum(dim=-1)
                is_wr_pos = (s_pw + s_pr + t_pw + t_pr) > 0.1
                wr_up = (t_pw.clamp_min(1e-12) * s_pr.clamp_min(1e-12)) > (
                    s_pw.clamp_min(1e-12) * t_pr.clamp_min(1e-12)
                )
                wr_scale = torch.where(is_wr_pos & wr_up, wr_pos_weight, 1.0).to(damped.dtype).unsqueeze(-1)
                damped = damped * wr_scale

            total_loss = total_loss + damped.sum()

            if needs_grad:
                g = dell_dlogps if weight is None else weight * dell_dlogps
                if keep_f is not None:
                    g = g * keep_f
                if wr_scale is not None:
                    g = g * wr_scale
                if logits_are_probs:
                    grad_chunk = torch.where(s_chunk > 1e-8, g / s_prob, torch.zeros_like(g))
                    grad_student[start:end] = grad_chunk.to(student_logits.dtype)
                else:
                    grad_scaled = (g - s_prob * g.sum(dim=-1, keepdim=True)) / temperature
                    if topk_idx is not None:
                        grad_full = torch.zeros_like(s_chunk, dtype=student_logits.dtype)
                        grad_full.scatter_(dim=-1, index=topk_idx, src=grad_scaled.to(student_logits.dtype))
                        grad_student[start:end] = grad_full
                    else:
                        grad_student[start:end] = grad_scaled.to(student_logits.dtype)

        if entropy_gate and normalize_by_gated:
            denom = float(max(num_kept, 1))
        ctx.denom = denom
        if needs_grad:
            ctx.save_for_backward(grad_student)
        else:
            ctx.save_for_backward()
        return (total_loss / denom).to(student_logits.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.saved_tensors:
            return (None,) * 18
        (grad_student,) = ctx.saved_tensors
        scale = (grad_output.float() / ctx.denom).to(grad_student.dtype)
        return grad_student * scale, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None


class AdaptiveRefStageCallback(TrainerCallback):
    """Update staged closed-loop student/teacher reference attention biases after each optimizer step."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        if self.trainer.adaptive_ref_stages >= 2:
            self.trainer._update_adaptive_ref_biases()


class EMAUpdateCallback(TrainerCallback):
    """Update EMA teacher weights after each optimizer step."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        # Only update when the optimizer actually stepped (end of a gradient accumulation cycle)
        if self.trainer.use_ema_teacher and self.trainer.accelerator.sync_gradients:
            self.trainer._update_ema()


class GOLDVLLMSyncCallback(TrainerCallback):
    """Sync the model weights to vLLM after training steps when it's safe to do so."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """Sync weights after training step when DeepSpeed is stable."""
        if (
            self.trainer.use_vllm
            and state.global_step != self.trainer._last_vllm_sync_step
            and state.global_step % self.trainer.vllm_sync_frequency == 0
        ):
            # Check if this is a step where gradients are synchronized
            # This happens at the end of gradient accumulation cycles
            if (
                hasattr(self.trainer.accelerator, "sync_gradients")
                and self.trainer.accelerator.sync_gradients
            ):
                self.trainer._move_model_to_vllm()
                self.trainer._last_vllm_sync_step = state.global_step


class OPSDTrainer(SFTTrainer):
    _tag_names = ["trl", "opsd"]
    _name = "OPSD"

    def __init__(
        self,
        model: PreTrainedModel | nn.Module | str | None = None,
        args: GOLDConfig | None = None,
        data_collator: DataCollator | None = None,  # type: ignore
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        processing_class: (
            PreTrainedTokenizerBase | BaseImageProcessor | FeatureExtractionMixin | ProcessorMixin | None
        ) = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config: Optional["PeftConfig"] = None,
        use_thinking_machines_loss: bool = False,
        fixed_teacher: bool = False,
        reason_first: bool = False,
        top_k_loss: int | None = None,
        jsd_token_clip: float | None = None,
        jsd_token_clip_min: float | None = None,
        jsd_clip_mode: str = "pointwise",
        teacher_entropy_gate: bool = False,
        wr_pos_weight: float = 1.0,
        external_teacher_model: PreTrainedModel | nn.Module | None = None,
        teacher_use_reference: bool = True,
        alternate_teacher_reference: bool = False,
        use_ema_teacher: bool = False,
        ema_decay: float = 0.999,
        student_thinking: bool = False,
        teacher_thinking: bool = True,
        close_teacher_thinking_before_scoring: bool = False,
        reapply_chat_template_to_input: bool = True,
        problem_field: str = "problem",
        solution_field: str = "solution",
        input_field: str = "input",
        output_field: str = "output",
        draft_field: str = "sft_draft",
        corrector_mode: bool = False,
        teacher_draft_field: str = "",
        opsd_loss_weight: float = 1.0,
        sft_loss_weight: float = 0.0,
        use_muon: bool = False,
        muon_momentum: float = 0.95,
        muon_adjust_lr_fn: str = "match_rms_adamw",
        teacher_guidance_mode: str = "exact",
        teacher_reference_noise: bool = False,
        teacher_reference_noise_std: float = 0.1,
        reference_noise_on_prob: float = 1,
        teacher_reference_attn_bias: bool = False,
        teacher_reference_attn_bias_start: float = -2.0,
        teacher_ref_attn_bias_end: float | None = -4.0,
        teacher_ref_attn_bias_random: bool = False,
        student_ref_attn_bias_start: float | None = None,
        student_ref_attn_bias_end: float = -6.0,
        student_ref_anneal_ratio: float = 0.67,
        adaptive_ref_stages: int = 0,
        adaptive_teacher_bias_step: float = 0.1,
        adaptive_loss_ema_decay: float = 0.85,
        adaptive_loss_tol: float = 0.1,
        teacher_meta_field: str = "",
        teacher_meta_attn_bias_value: float = 0.0,
    ):
        if not isfinite(teacher_reference_noise_std) or teacher_reference_noise_std < 0:
            raise ValueError("teacher_reference_noise_std must be finite and non-negative.")
        if not 0.0 <= reference_noise_on_prob <= 1.0:
            raise ValueError("reference_noise_on_prob must be between 0 and 1 inclusive.")
        if not isfinite(teacher_reference_attn_bias_start):
            raise ValueError("teacher_reference_attn_bias_start must be finite.")
        if teacher_ref_attn_bias_end is not None and not isfinite(teacher_ref_attn_bias_end):
            raise ValueError("teacher_ref_attn_bias_end must be finite when specified.")
        if student_ref_attn_bias_start is not None:
            if not isfinite(student_ref_attn_bias_start) or not isfinite(student_ref_attn_bias_end):
                raise ValueError("student_ref_attn_bias_start and student_ref_attn_bias_end must be finite.")
            if not (0.0 <= student_ref_anneal_ratio <= 1.0):
                raise ValueError(
                    f"student_ref_anneal_ratio must be in [0, 1], got {student_ref_anneal_ratio}."
                )
        if not isfinite(teacher_meta_attn_bias_value):
            raise ValueError("teacher_meta_attn_bias_value must be finite.")
        if teacher_meta_attn_bias_value != 0.0 and not teacher_meta_field:
            raise ValueError("teacher_meta_attn_bias_value requires teacher_meta_field to be set.")
        if jsd_clip_mode not in VALID_JSD_CLIP_MODES:
            raise ValueError(
                f"Invalid jsd_clip_mode={jsd_clip_mode!r}. Expected one of {VALID_JSD_CLIP_MODES}."
            )
        if jsd_token_clip is not None and (not isfinite(jsd_token_clip) or jsd_token_clip <= 0):
            raise ValueError("jsd_token_clip must be finite and positive when specified.")
        if jsd_token_clip_min is not None:
            if not isfinite(jsd_token_clip_min) or jsd_token_clip_min > 0:
                raise ValueError("jsd_token_clip_min must be finite and <= 0 (e.g., -0.1 or -0.2).")
            if jsd_clip_mode not in ("pointwise", "pointwise_log1p"):
                raise ValueError(
                    "jsd_token_clip_min is only supported when jsd_clip_mode is 'pointwise' or 'pointwise_log1p'."
                )
        if not isfinite(wr_pos_weight) or wr_pos_weight < 0.0:
            raise ValueError(f"wr_pos_weight must be finite and >= 0.0, got {wr_pos_weight}.")
        if wr_pos_weight != 1.0 and top_k_loss is not None and top_k_loss > 0:
            raise ValueError("wr_pos_weight != 1.0 requires top_k_loss=0 (full vocabulary).")
        self.reference_noise_on_prob = reference_noise_on_prob
        self.teacher_reference_noise_std = (
            teacher_reference_noise_std if teacher_reference_noise and reference_noise_on_prob > 0 else 0.0
        )
        self.teacher_reference_attn_bias_enabled = bool(teacher_reference_attn_bias)
        self.teacher_reference_attn_bias_start = (
            float(teacher_reference_attn_bias_start) if self.teacher_reference_attn_bias_enabled else 0.0
        )
        self.teacher_ref_attn_bias_end = (
            float(teacher_ref_attn_bias_end)
            if (self.teacher_reference_attn_bias_enabled and teacher_ref_attn_bias_end is not None)
            else self.teacher_reference_attn_bias_start
        )
        self.teacher_reference_attn_bias = self.teacher_reference_attn_bias_start
        self.teacher_ref_attn_bias_random = bool(teacher_ref_attn_bias_random)
        self.student_ref_attn_bias_start = (
            float(student_ref_attn_bias_start) if student_ref_attn_bias_start is not None else None
        )
        self.student_ref_attn_bias_end = float(student_ref_attn_bias_end)
        self.student_ref_anneal_ratio = float(student_ref_anneal_ratio)
        self.adaptive_ref_stages = int(adaptive_ref_stages)
        self.adaptive_teacher_bias_step = float(adaptive_teacher_bias_step)
        self.adaptive_loss_ema_decay = float(adaptive_loss_ema_decay)
        self.adaptive_loss_tol = float(adaptive_loss_tol)
        if self.adaptive_ref_stages == 1 or self.adaptive_ref_stages < 0:
            raise ValueError(f"adaptive_ref_stages must be 0 (disabled) or >= 2, got {self.adaptive_ref_stages}.")
        if self.adaptive_ref_stages >= 2:
            if not self.teacher_reference_attn_bias_enabled or self.student_ref_attn_bias_start is None:
                raise ValueError(
                    "adaptive_ref_stages >= 2 requires --teacher_reference_attn_bias and --student_ref_attn_bias_start."
                )
            if not isfinite(self.adaptive_teacher_bias_step) or self.adaptive_teacher_bias_step <= 0:
                raise ValueError("adaptive_teacher_bias_step must be finite and > 0.")
            if not (0.0 <= self.adaptive_loss_ema_decay < 1.0):
                raise ValueError("adaptive_loss_ema_decay must be in [0, 1).")
            if not isfinite(self.adaptive_loss_tol) or self.adaptive_loss_tol < 0:
                raise ValueError("adaptive_loss_tol must be finite and >= 0.")
            n_st = self.adaptive_ref_stages
            self._stage_student_biases = [
                self.student_ref_attn_bias_start
                + i * (self.student_ref_attn_bias_end - self.student_ref_attn_bias_start) / (n_st - 1)
                for i in range(n_st)
            ]
        else:
            self._stage_student_biases = []
        self._adapt_stage = 0
        self._adapt_teacher_bias = self.teacher_reference_attn_bias_start
        self._adapt_teacher_bias_floor = min(self.teacher_reference_attn_bias_start, self.teacher_ref_attn_bias_end)
        self._adapt_in_transition = False
        self._adapt_target_loss: float | None = None
        self._adapt_ema_loss: float | None = None
        self._adapt_trans_losses: list[float] = []
        self._adapt_transition_window: int = 3
        self._adapt_step_losses: list[float] = []
        self.teacher_meta_field = teacher_meta_field
        self.teacher_meta_attn_bias = (
            float(teacher_meta_attn_bias_value) if teacher_meta_field else 0.0
        )
        if self.teacher_reference_noise_std and reason_first and getattr(args, "use_vllm", False):
            raise ValueError("Teacher reference noise with reason_first requires Transformers, not vLLM.")
        self.model_name_or_path = (
            model
            if isinstance(model, str)
            else getattr(model.config, "_name_or_path", None) or getattr(model, "name_or_path", None)
        )
        self.problem_field = problem_field
        self.solution_field = solution_field
        self.input_field = input_field
        self.output_field = output_field
        self.draft_field = draft_field
        self.corrector_mode = corrector_mode
        self.teacher_draft_field = teacher_draft_field
        self.model_revision = getattr(args, "student_model_revision", None)
        if isinstance(model, str) and self.model_revision is not None:
            args.model_init_kwargs = args.model_init_kwargs or {}
            args.model_init_kwargs.setdefault("revision", self.model_revision)

        # OPSD builds student/teacher inputs in the custom collator from raw
        # problem/solution or input/output columns, so TRL's default SFT text
        # tokenization would look for a "text" column and break this dataset.
        if hasattr(args, "dataset_kwargs"):
            args.dataset_kwargs = dict(args.dataset_kwargs or {})
            args.dataset_kwargs["skip_prepare_dataset"] = True
        if hasattr(args, "remove_unused_columns"):
            args.remove_unused_columns = False

        # Custom data collator for self-distillation
        if data_collator is None:
            data_collator = SelfDistillationDataCollator(
                tokenizer=processing_class,
                max_length=args.max_length,
                reason_first=reason_first,
                student_thinking=student_thinking,
                teacher_thinking=teacher_thinking,
                close_teacher_thinking_before_scoring=close_teacher_thinking_before_scoring,
                reapply_chat_template_to_input=reapply_chat_template_to_input,
                problem_field=problem_field,
                solution_field=solution_field,
                input_field=input_field,
                output_field=output_field,
                draft_field=draft_field,
                corrector_mode=corrector_mode,
                teacher_draft_field=teacher_draft_field,
                teacher_meta_field=teacher_meta_field,
                teacher_guidance_mode=teacher_guidance_mode,
                mask_teacher_reference=(
                    self.teacher_reference_noise_std > 0
                    or self.teacher_reference_attn_bias_enabled
                    or self.student_ref_attn_bias_start is not None
                ),
                mask_teacher_meta=(self.teacher_meta_attn_bias != 0.0),
            )

        super().__init__(
            model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            peft_config=peft_config,
        )

        if args.disable_dropout:
            disable_dropout_in_model(self.model)

        self.lmbda = args.lmbda
        self.beta = args.beta
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.seq_kd = args.seq_kd
        self.use_thinking_machines_loss = use_thinking_machines_loss
        self.fixed_teacher = fixed_teacher
        self.reason_first = reason_first
        self.top_k_loss = top_k_loss
        self.jsd_token_clip = jsd_token_clip
        self.jsd_token_clip_min = jsd_token_clip_min
        self.jsd_clip_mode = jsd_clip_mode
        self.teacher_entropy_gate = bool(teacher_entropy_gate)
        self.wr_pos_weight = float(wr_pos_weight)
        self._wr_wrap_ids = None
        self._wr_recheck_ids = None
        self._wr_all_ids = None
        if self.wr_pos_weight != 1.0:
            tok = getattr(self.processing_class, "tokenizer", self.processing_class)
            wrap_ids = _collect_wr_token_ids(tok, WR_WRAP_WORDS)
            recheck_ids = _collect_wr_token_ids(tok, WR_RECHECK_WORDS)
            all_ids = sorted(set(wrap_ids) | set(recheck_ids))
            if not wrap_ids or not recheck_ids:
                raise ValueError("Failed to collect wrap/recheck single-token IDs from tokenizer.")
            dev = self.accelerator.device
            self._wr_wrap_ids = torch.tensor(wrap_ids, dtype=torch.long, device=dev)
            self._wr_recheck_ids = torch.tensor(recheck_ids, dtype=torch.long, device=dev)
            self._wr_all_ids = torch.tensor(all_ids, dtype=torch.long, device=dev)
            if self.accelerator.is_main_process:
                print(
                    f"Asymmetric W/R reweighting enabled (wr_pos_weight={self.wr_pos_weight:g}): "
                    f"{len(wrap_ids)} wrap IDs, {len(recheck_ids)} recheck IDs ({len(all_ids)} union)."
                )
        self.alternate_teacher_reference = bool(alternate_teacher_reference)
        self.teacher_use_reference = True if self.alternate_teacher_reference else bool(teacher_use_reference)
        self._teacher_ref_call_count = 0
        self.external_teacher_model = external_teacher_model
        if self.external_teacher_model is not None:
            self.external_teacher_model.eval()
            self.external_teacher_model.requires_grad_(False)
            self.external_teacher_model.to(self.accelerator.device)
        self.use_ema_teacher = use_ema_teacher
        self.ema_decay = ema_decay
        self.opsd_loss_weight = opsd_loss_weight
        self.sft_loss_weight = sft_loss_weight
        self.use_muon = bool(use_muon)
        self.muon_momentum = float(muon_momentum)
        self.muon_adjust_lr_fn = muon_adjust_lr_fn
        if self.use_muon:
            ds_plugin = getattr(self.accelerator.state, "deepspeed_plugin", None)
            if ds_plugin is not None and getattr(ds_plugin, "zero_stage", 0) >= 1:
                raise RuntimeError(
                    "Muon requires intact 2D weight matrices, but DeepSpeed ZeRO flattens parameters to 1D. "
                    "Launch with --config_file accelerate_ddp.yaml (or pass --use_muon to scripts/run_opsd_4b.sh)."
                )
        self._ema_params = None  # lazily initialized on first optimizer step

        if self.opsd_loss_weight < 0 or self.sft_loss_weight < 0:
            raise ValueError("opsd_loss_weight and sft_loss_weight must be non-negative.")
        if self.opsd_loss_weight == 0 and self.sft_loss_weight == 0:
            raise ValueError("At least one of opsd_loss_weight or sft_loss_weight must be greater than 0.")

        # Validate fixed_teacher option
        if self.fixed_teacher and peft_config is None:
            raise ValueError(
                "fixed_teacher=True requires a PEFT config (use_peft=True). "
                "The fixed teacher is implemented by disabling LoRA adapters during teacher forward passes."
            )

        if self.use_ema_teacher and self.fixed_teacher:
            raise ValueError(
                "use_ema_teacher=True and fixed_teacher=True are mutually exclusive teacher strategies."
            )

        if self.use_ema_teacher:
            self.add_callback(EMAUpdateCallback(self))
        if self.adaptive_ref_stages >= 2:
            self.add_callback(AdaptiveRefStageCallback(self))
            if self.accelerator.is_main_process:
                stages_str = ", ".join(f"{b:g}" for b in self._stage_student_biases)
                print(
                    f"Adaptive staged ref-bias curriculum enabled ({self.adaptive_ref_stages} stages): "
                    f"S_stages=[{stages_str}], T_init={self._adapt_teacher_bias:g}, "
                    f"T_floor={self._adapt_teacher_bias_floor:g}, T_step={self.adaptive_teacher_bias_step:g}, "
                    f"tol={self.adaptive_loss_tol:g}."
                )
            print(f"\n{'='*80}")
            print("EMA TEACHER MODE ENABLED")
            print(f"EMA decay: {self.ema_decay}")
            print("Teacher is an exponential moving average of the student weights.")
            print("EMA parameters are initialized on the first optimizer step.")
            print(f"{'='*80}\n")

        if self.fixed_teacher:
            print(f"\n{'='*80}")
            print("FIXED TEACHER MODE ENABLED")
            print("Teacher will use the initial policy (base model without LoRA adapters)")
            print("Student will update with LoRA adapters")
            print(f"{'='*80}\n")

        if self.teacher_reference_attn_bias != 0.0 or self.teacher_meta_attn_bias != 0.0:
            print(f"\n{'='*80}")
            print("TEACHER ATTENTION BIAS ENABLED")
            if self.teacher_reference_attn_bias != 0.0:
                print(
                    f"Uniform pre-softmax bias on completion -> reference attention: "
                    f"{self.teacher_reference_attn_bias:g}"
                )
            if self.teacher_meta_field:
                print(
                    f"Teacher meta field: {self.teacher_meta_field} "
                    f"(completion -> meta attention bias: {self.teacher_meta_attn_bias:g})"
                )
            print("Teacher forward will temporarily switch to SDPA with a 4D additive bias mask")
            print(f"{'='*80}\n")
        elif self.teacher_meta_field:
            print(f"\n{'='*80}")
            print(f"TEACHER META SKETCH ENABLED (field={self.teacher_meta_field}, bias=0)")
            print(f"{'='*80}\n")

        if self.jsd_token_clip is not None and self.jsd_clip_mode in ("bregman_log1p", "bregman_clamp"):
            print(f"\n{'='*80}")
            print("NON-NEGATIVE PER-VOCAB BREGMAN JSD CLIPPING ENABLED")
            print(f"Mode: {self.jsd_clip_mode}, clip threshold: {self.jsd_token_clip:g}")
            print(f"{'='*80}\n")
        elif self.jsd_clip_mode == "pointwise_log1p" and (
            self.jsd_token_clip is not None or self.jsd_token_clip_min is not None
        ):
            print(f"\n{'='*80}")
            print("SMOOTH POINTWISE LOG1P JSD DISCOUNTING ENABLED")
            print(f"Thresholds: min={self.jsd_token_clip_min}, max={self.jsd_token_clip}")
            print(f"{'='*80}\n")
        elif self.jsd_token_clip_min is not None:
            print(f"\n{'='*80}")
            print("TWO-SIDED SIGNED POINTWISE JSD CLIPPING ENABLED")
            print(f"Clamp range: min={self.jsd_token_clip_min:g}, max={self.jsd_token_clip}")
            print(f"{'='*80}\n")

        if self.teacher_entropy_gate:
            print(f"\n{'='*80}")
            print("TEACHER ENTROPY GATE ENABLED (distill only where H(p_T) > H(p_base))")
            print(f"{'='*80}\n")

        if self.external_teacher_model is not None or self.alternate_teacher_reference or not self.teacher_use_reference:
            print(f"\n{'='*80}")
            print("EXTERNAL / MIXED-REFERENCE TEACHER MODE (OPD / HYBRID)")
            print(f"External teacher loaded: {self.external_teacher_model is not None}")
            print(f"Teacher uses reference: {self.teacher_use_reference}, alternating: {self.alternate_teacher_reference}")
            print(f"{'='*80}\n")

        print(f"\n{'='*80}")
        print("LOSS MIXING")
        print(f"OPSD loss weight: {self.opsd_loss_weight}")
        print(f"SFT loss weight: {self.sft_loss_weight}")
        print(f"Corrector mode: {self.corrector_mode}")
        if self.corrector_mode:
            print(f"Draft field: {self.draft_field}")
        print(f"Teacher draft field: {self.teacher_draft_field or '<disabled>'}")
        print(f"{'='*80}\n")

        if self.reason_first:
            print(f"\n{'='*80}")
            print("REASON FIRST MODE ENABLED")
            print("Teacher will first reason about the privileged solution, then evaluate student's response")
            print(f"{'='*80}\n")

        # Track per-step loss statistics for on/off-policy batches (used in logging)
        self._on_policy_loss_total = 0.0
        self._off_policy_loss_total = 0.0
        self._on_policy_step_equiv = 0.0
        self._off_policy_step_equiv = 0.0

        self.use_transformers_paged = args.use_transformers_paged or False

        # Track generation outputs for saving
        self._generation_outputs_buffer = []
        self._generation_save_frequency = 5  # Save every 5 steps

        self.generation_config = GenerationConfig(
            max_new_tokens=args.max_completion_length,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=True,
            top_k=args.top_k,
            pad_token_id=self.processing_class.pad_token_id,
            use_cache=True,
        )
        if (
            hasattr(self.model.generation_config, "eos_token_id")
            and self.model.generation_config.eos_token_id is not None
        ):
            self.generation_config.eos_token_id = self.model.generation_config.eos_token_id

        # Generation config for reasoning phase (when reason_first=True)
        max_reasoning_length = getattr(args, "max_reasoning_length", 4096)
        self.reasoning_generation_config = GenerationConfig(
            max_new_tokens=max_reasoning_length,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=True,
            top_k=args.top_k,
            pad_token_id=self.processing_class.pad_token_id,
            use_cache=True,
        )
        if (
            hasattr(self.model.generation_config, "eos_token_id")
            and self.model.generation_config.eos_token_id is not None
        ):
            self.reasoning_generation_config.eos_token_id = self.model.generation_config.eos_token_id

        # Initialize the metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0
        self.log_completions = args.log_completions
        self.log_completion_steps = args.log_completions_steps
        self.wandb_log_unique_prompts = args.wandb_log_unique_prompts
        self.num_completions_to_print = args.num_completions_to_print
        # maxlen is set to the total number of forward passes per step. This value of `maxlen` ensures we log only the
        # final optimization step.
        maxlen = self.accelerator.num_processes * args.per_device_train_batch_size * args.steps_per_generation
        self._textual_logs = {
            "prompt": deque(maxlen=maxlen),
            "completion": deque(maxlen=maxlen),
            "rewards": defaultdict(lambda: deque(maxlen=maxlen)),
            "advantages": deque(maxlen=maxlen),
        }

        self.use_vllm = args.use_vllm
        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and use_vllm is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )
            self.vllm_mode = args.vllm_mode
            self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size
            self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization
            self.vllm_enable_sleep_mode = args.vllm_enable_sleep_mode
            if self.vllm_mode == "server":
                if self.accelerator.is_main_process:
                    self.vllm_client = VLLMClient(
                        host=args.vllm_server_host,
                        server_port=args.vllm_server_port,
                        connection_timeout=args.vllm_server_timeout,
                    )
                    self.vllm_client.init_communicator()
            elif self.vllm_mode == "colocate":
                student_model_name_or_path = self.model_name_or_path

                # Make sure tensor_parallel_size divides world size evenly
                if not self.accelerator.num_processes % self.vllm_tensor_parallel_size == 0:
                    raise ValueError(
                        f"vllm_tensor_parallel_size ({self.vllm_tensor_parallel_size}) must divide world size "
                        f"({self.accelerator.num_processes}) evenly."
                    )

                if self.vllm_tensor_parallel_size > 1:
                    # Create subgroups of ranks for TP
                    self.vllm_tp_group, _ = torch.distributed.new_subgroups_by_enumeration(
                        [
                            list(
                                range(
                                    i * self.vllm_tensor_parallel_size,
                                    (i + 1) * self.vllm_tensor_parallel_size,
                                )
                            )
                            for i in range(self.accelerator.num_processes // self.vllm_tensor_parallel_size)
                        ]
                    )

                # vLLM requires the environment variables to be set for distributed training.
                os.environ["RANK"] = str(self.accelerator.process_index)
                os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
                os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
                ensure_master_addr_port()
                enable_vllm_registry_gpu_uuid_support()

                self.vllm_engine = LLM(
                    model=student_model_name_or_path,
                    revision=self.model_revision,
                    tensor_parallel_size=self.vllm_tensor_parallel_size,
                    gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                    max_num_seqs=self.args.per_device_train_batch_size
                    * self.args.gradient_accumulation_steps,
                    max_model_len=args.max_length,
                    distributed_executor_backend="external_launcher",
                    # Feed identical seed for tp groups to ensure sampling results are the same across workers
                    seed=self.accelerator.process_index // self.vllm_tensor_parallel_size,
                    enable_sleep_mode=self.vllm_enable_sleep_mode,
                )

                if self.vllm_enable_sleep_mode:
                    self.vllm_engine.sleep(level=2)

                # When using vLLM, the main process is responsible for loading the model weights. This can cause process
                # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
                # synchronize all processes after vLLM has been fully initialized.
                self.accelerator.wait_for_everyone()
            else:
                raise ValueError(f"Unknown vllm_mode: {self.vllm_mode}")
            self.vllm_guided_decoding_regex = args.vllm_guided_decoding_regex
            self.vllm_sync_frequency = args.vllm_sync_frequency
            self._last_vllm_sync_step = -1

            self.add_callback(GOLDVLLMSyncCallback(self))

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        required_columns = [
            self.problem_field,
            self.solution_field,
            self.input_field,
            self.output_field,
        ]
        if self.teacher_meta_field:
            required_columns.append(self.teacher_meta_field)
        if self._signature_columns is None:
            self._signature_columns = required_columns
        else:
            for column in required_columns:
                if column not in self._signature_columns:
                    self._signature_columns.append(column)

    @staticmethod
    @torch.no_grad()
    def _chunked_entropy(
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """Compute per-token Shannon entropy H(p) in float32 chunks without materializing full (B, L, V) fp32 tensors."""
        orig_shape = logits.shape[:-1]
        flat = logits.reshape(-1, logits.size(-1))
        out = torch.empty(flat.size(0), device=logits.device, dtype=torch.float32)
        for start in range(0, flat.size(0), chunk_size):
            end = min(start + chunk_size, flat.size(0))
            chunk = flat[start:end].float() / temperature
            if top_k is not None and top_k > 0:
                chunk, _ = torch.topk(chunk, k=top_k, dim=-1)
            logp = F.log_softmax(chunk, dim=-1)
            out[start:end] = -(logp.exp() * logp).sum(dim=-1)
        return out.reshape(orig_shape)

    @staticmethod
    def generalized_jsd_loss(
        student_logits,
        teacher_logits,
        labels=None,
        beta=0.5,
        temperature=1.0,
        reduction="batchmean",
        logits_are_probs=False,
        top_k=None,
        token_clip=None,
        token_clip_min=None,
        clip_mode="pointwise",
        entropy_gate=False,
        base_entropy=None,
        wr_pos_weight=1.0,
        wr_wrap_ids=None,
        wr_recheck_ids=None,
        wr_all_ids=None,
    ):
        """
        Compute the generalized Jensen-Shannon Divergence loss for knowledge distillation using F.kl_div. See Eq. (1)
        of https://huggingface.co/papers/2306.13649 for the definition.

        Args:
            student_logits:
                Tensor of shape (batch_size, sequence_length, vocab_size)
            teacher_logits:
                Tensor of shape (batch_size, sequence_length, vocab_size)
            labels:
                Tensor of shape (batch_size, sequence_length) with -100 for padding tokens to ignore when computing
                loss
            beta:
                Interpolation coefficient between 0 and 1 (default: 0.5)
            temperature:
                Softmax temperature (default: 1.0)
            reduction:
                Specifies the reduction to apply to the output (default: 'batchmean')
            top_k:
                If set, restricts the loss to only the top-k tokens of the teacher distribution. Both student and
                teacher distributions are renormalized over these k tokens before computing JSD. This reduces memory
                and focuses distillation on the teacher's most probable tokens. (default: None = full vocabulary)
            token_clip:
                if set, clips per-token divergence values to this maximum before reduction. Prevents style tokens from dominating the gradient signal over math tokens.
            clip_mode:
                Clipping mode when token_clip is set: 'pointwise' (upstream signed per-vocab clamp),
                'bregman_log1p' (non-negative per-vocab Bregman divergence with smooth clip * log1p(b / clip)),
                or 'bregman_clamp' (non-negative per-vocab Bregman divergence with hard clamp(max=clip)).

        Returns:
            loss: Scalar tensor with the generalized JSD loss
        """
        if clip_mode not in VALID_JSD_CLIP_MODES:
            raise ValueError(f"Invalid clip_mode={clip_mode!r}. Expected one of {VALID_JSD_CLIP_MODES}.")

        if token_clip is not None and clip_mode in ("bregman_log1p", "bregman_clamp"):
            if not isfinite(token_clip) or token_clip <= 0:
                raise ValueError("token_clip must be finite and positive for Bregman clipping modes.")
            beta_f = float(beta)
            if not 0.0 <= beta_f <= 1.0:
                raise ValueError(f"beta must be in [0, 1], got {beta_f}.")

            if not teacher_logits.requires_grad and reduction in ("batchmean", "sum", "mean"):
                if labels is not None:
                    mask = labels != -100
                    num_valid = int(mask.sum().item())
                    if num_valid == 0:
                        return student_logits.sum() * 0.0
                    s_flat = student_logits[mask]
                    t_flat = teacher_logits[mask]
                    base_ent_flat = base_entropy[mask] if base_entropy is not None else None
                    denom = float(num_valid) if reduction == "batchmean" else 1.0
                else:
                    s_flat = student_logits.reshape(-1, student_logits.size(-1))
                    t_flat = teacher_logits.reshape(-1, teacher_logits.size(-1))
                    base_ent_flat = base_entropy.reshape(-1) if base_entropy is not None else None
                    num_valid = s_flat.size(0)
                    denom = float(student_logits.size(0)) if reduction == "batchmean" else 1.0

                if reduction == "mean":
                    vocab_eff = min(top_k, s_flat.size(-1)) if (top_k is not None and top_k > 0) else s_flat.size(-1)
                    denom = float(num_valid * vocab_eff)

                return _ChunkedBregmanJSDLoss.apply(
                    s_flat,
                    t_flat,
                    beta_f,
                    float(temperature),
                    top_k,
                    float(token_clip),
                    clip_mode,
                    logits_are_probs,
                    denom,
                    bool(entropy_gate),
                    False,
                    base_ent_flat,
                    float(wr_pos_weight),
                    wr_wrap_ids,
                    wr_recheck_ids,
                    wr_all_ids,
                )

            # Fallback for teacher_logits.requires_grad=True or reduction="none"
            s_fp32 = student_logits.float()
            t_fp32 = teacher_logits.float()
            if logits_are_probs:
                s_prob = s_fp32.clamp_min(1e-8)
                t_prob = t_fp32.clamp_min(1e-8)
                s_logp = s_prob.log()
                t_logp = t_prob.log()
            else:
                s_scaled = s_fp32 / temperature
                t_scaled = t_fp32 / temperature
                if top_k is not None and top_k > 0:
                    _, top_k_indices = torch.topk(t_scaled, k=top_k, dim=-1)
                    s_scaled = torch.gather(s_scaled, dim=-1, index=top_k_indices)
                    t_scaled = torch.gather(t_scaled, dim=-1, index=top_k_indices)
                s_logp = F.log_softmax(s_scaled, dim=-1)
                t_logp = F.log_softmax(t_scaled, dim=-1)
                s_prob = s_logp.exp()
                t_prob = t_logp.exp()

            if beta_f == 0.0:
                kl_term = torch.where(t_prob > 0, t_prob * (t_logp - s_logp), torch.zeros_like(t_prob))
                b = (kl_term - t_prob + s_prob).clamp_min(0.0)
            elif beta_f == 1.0:
                kl_term = torch.where(s_prob > 0, s_prob * (s_logp - t_logp), torch.zeros_like(s_prob))
                b = (kl_term - s_prob + t_prob).clamp_min(0.0)
            else:
                m_logp = torch.logsumexp(
                    torch.stack([s_logp + log1p(-beta_f), t_logp + log(beta_f)]),
                    dim=0,
                )
                t_term = torch.where(t_prob > 0, t_prob * (t_logp - m_logp), torch.zeros_like(t_prob))
                s_term = torch.where(s_prob > 0, s_prob * (s_logp - m_logp), torch.zeros_like(s_prob))
                b = (beta_f * t_term + (1.0 - beta_f) * s_term).clamp_min(0.0)

            jsd = token_clip * torch.log1p(b / token_clip) if clip_mode == "bregman_log1p" else b.clamp(max=token_clip)
            if entropy_gate:
                with torch.no_grad():
                    h_ref = base_entropy.float() if base_entropy is not None else (-(s_prob * s_logp).sum(dim=-1))
                    ent_keep = (-(t_prob * t_logp).sum(dim=-1)) > h_ref
                jsd = jsd * ent_keep.to(jsd.dtype).unsqueeze(-1)
            if wr_pos_weight != 1.0 and wr_wrap_ids is not None and wr_recheck_ids is not None:
                if top_k is not None and top_k > 0:
                    raise ValueError("wr_pos_weight != 1.0 requires top_k=None (full vocabulary).")
                with torch.no_grad():
                    s_pw = s_prob[..., wr_wrap_ids].sum(dim=-1)
                    s_pr = s_prob[..., wr_recheck_ids].sum(dim=-1)
                    t_pw = t_prob[..., wr_wrap_ids].sum(dim=-1)
                    t_pr = t_prob[..., wr_recheck_ids].sum(dim=-1)
                    is_wr_pos = (s_pw + s_pr + t_pw + t_pr) > 0.1
                    wr_up = (t_pw.clamp_min(1e-12) * s_pr.clamp_min(1e-12)) > (
                        s_pw.clamp_min(1e-12) * t_pr.clamp_min(1e-12)
                    )
                    wr_scale = torch.where(is_wr_pos & wr_up, float(wr_pos_weight), 1.0).to(jsd.dtype).unsqueeze(-1)
                jsd = jsd * wr_scale
            if labels is not None:
                mask = labels != -100
                jsd = jsd[mask]
            if reduction == "batchmean":
                out = jsd.sum() / mask.sum() if labels is not None else jsd.sum() / jsd.size(0)
            elif reduction == "sum":
                out = jsd.sum()
            elif reduction == "mean":
                out = jsd.mean()
            else:
                out = jsd
            return out.to(student_logits.dtype)

        if not teacher_logits.requires_grad and reduction in ("batchmean", "sum", "mean"):
            beta_f = float(beta)
            if labels is not None:
                mask = labels != -100
                num_valid = int(mask.sum().item())
                if num_valid == 0:
                    return student_logits.sum() * 0.0
                s_flat = student_logits[mask]
                t_flat = teacher_logits[mask]
                base_ent_flat = base_entropy[mask] if base_entropy is not None else None
                denom = float(num_valid) if reduction == "batchmean" else 1.0
            else:
                s_flat = student_logits.reshape(-1, student_logits.size(-1))
                t_flat = teacher_logits.reshape(-1, teacher_logits.size(-1))
                base_ent_flat = base_entropy.reshape(-1) if base_entropy is not None else None
                num_valid = s_flat.size(0)
                denom = float(student_logits.size(0)) if reduction == "batchmean" else 1.0

            if reduction == "mean":
                vocab_eff = min(top_k, s_flat.size(-1)) if (top_k is not None and top_k > 0) else s_flat.size(-1)
                denom = float(num_valid * vocab_eff)

            return _ChunkedPointwiseJSDLoss.apply(
                s_flat,
                t_flat,
                beta_f,
                float(temperature),
                top_k,
                float(token_clip) if token_clip is not None else None,
                float(token_clip_min) if token_clip_min is not None else None,
                clip_mode,
                logits_are_probs,
                denom,
                bool(entropy_gate),
                False,
                base_ent_flat,
                float(wr_pos_weight),
                wr_wrap_ids,
                wr_recheck_ids,
                wr_all_ids,
            )

        if logits_are_probs:
            student_log_probs = torch.log(student_logits.clamp_min(1e-8))
            teacher_log_probs = torch.log(teacher_logits.clamp_min(1e-8))
        else:
            # Apply temperature scaling to logits before computing probabilities
            student_logits = student_logits / temperature
            teacher_logits = teacher_logits / temperature

            if top_k is not None and top_k > 0:
                # Restrict to top-k tokens of the teacher distribution and renormalize.
                # Shape: [batch, seq_len, top_k]
                _, top_k_indices = torch.topk(teacher_logits, k=top_k, dim=-1)
                student_logits = torch.gather(student_logits, dim=-1, index=top_k_indices)
                teacher_logits = torch.gather(teacher_logits, dim=-1, index=top_k_indices)

            # Compute log probabilities for student and probabilities for teacher
            student_log_probs = F.log_softmax(student_logits, dim=-1)
            teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)

        if beta == 0:
            jsd = F.kl_div(student_log_probs, teacher_log_probs, reduction="none", log_target=True)
        elif beta == 1:
            jsd = F.kl_div(teacher_log_probs, student_log_probs, reduction="none", log_target=True)
        else:
            # Compute the log of the mixture distribution
            # log(a + b) = log(exp(log(a)) + exp(log(b))) -> for mixture
            beta = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)
            mixture_log_probs = torch.logsumexp(
                torch.stack([student_log_probs + torch.log1p(-beta), teacher_log_probs + torch.log(beta)]),
                dim=0,
            )

            # Compute KL divergences using F.kl_div
            # PyTorch differs from the standard mathematical definition, so the order of the probability distributions is swapped compared to that defined in the paper.
            kl_teacher = F.kl_div(mixture_log_probs, teacher_log_probs, reduction="none", log_target=True)
            kl_student = F.kl_div(mixture_log_probs, student_log_probs, reduction="none", log_target=True)

            # Compute the Generalized Jensen-Shannon Divergence
            jsd = beta * kl_teacher + (1 - beta) * kl_student

        # Per-token clipping/discounting: cap or smoothly compress each vocab entry's divergence value
        if token_clip is not None or token_clip_min is not None:
            if clip_mode == "pointwise_log1p":
                if token_clip is not None:
                    excess_pos = (jsd - token_clip).clamp_min(0.0)
                    jsd = jsd - excess_pos + token_clip * torch.log1p(excess_pos / token_clip)
                if token_clip_min is not None:
                    neg_scale = (
                        abs(token_clip_min)
                        if token_clip_min < 0
                        else (token_clip if token_clip is not None else 0.05)
                    )
                    excess_neg = (token_clip_min - jsd).clamp_min(0.0)
                    jsd = jsd + excess_neg - neg_scale * torch.log1p(excess_neg / neg_scale)
            else:
                jsd = jsd.clamp(min=token_clip_min, max=token_clip)

        if entropy_gate:
            with torch.no_grad():
                h_ref = (
                    base_entropy.float()
                    if base_entropy is not None
                    else -(student_log_probs.exp() * student_log_probs).sum(dim=-1)
                )
                h_t = -(teacher_log_probs.exp() * teacher_log_probs).sum(dim=-1)
                ent_keep = h_t > h_ref
            jsd = jsd * ent_keep.to(jsd.dtype).unsqueeze(-1)

        if wr_pos_weight != 1.0 and wr_wrap_ids is not None and wr_recheck_ids is not None:
            if top_k is not None and top_k > 0:
                raise ValueError("wr_pos_weight != 1.0 requires top_k=None (full vocabulary).")
            with torch.no_grad():
                s_p = student_log_probs.exp()
                t_p = teacher_log_probs.exp()
                s_pw = s_p[..., wr_wrap_ids].sum(dim=-1)
                s_pr = s_p[..., wr_recheck_ids].sum(dim=-1)
                t_pw = t_p[..., wr_wrap_ids].sum(dim=-1)
                t_pr = t_p[..., wr_recheck_ids].sum(dim=-1)
                is_wr_pos = (s_pw + s_pr + t_pw + t_pr) > 0.1
                wr_up = (t_pw.clamp_min(1e-12) * s_pr.clamp_min(1e-12)) > (
                    s_pw.clamp_min(1e-12) * t_pr.clamp_min(1e-12)
                )
                wr_scale = torch.where(is_wr_pos & wr_up, float(wr_pos_weight), 1.0).to(jsd.dtype).unsqueeze(-1)
            jsd = jsd * wr_scale

        # Masking
        if labels is not None:
            mask = labels != -100
            jsd = jsd[mask]

        # Apply reduction
        if reduction == "batchmean":
            return jsd.sum() / mask.sum() if labels is not None else jsd.sum() / jsd.size(0)
        elif reduction == "sum":
            return jsd.sum()
        elif reduction == "mean":
            return jsd.mean()
        else:
            return jsd

    def _update_ema(self):
        """Update EMA parameters after an optimizer step.

        On the very first call this lazily initializes the EMA state as an exact copy of the
        current (trainable) model parameters, then returns without applying a decay step.
        Subsequent calls apply: ema = decay * ema + (1 - decay) * student.

        Only trainable parameters are tracked (i.e. LoRA adapter weights for PEFT models,
        or all parameters for full fine-tuning).

        ZeRO-3 note: with ZeRO-3 each rank only holds a shard of every parameter.
        We use `deepspeed.zero.GatheredParameters` (read-only, modifier_rank=None) so that
        every rank sees the full parameter tensor when snapshotting / updating the EMA.
        The EMA tensors are therefore full-sized copies, which is also required by
        `_ema_teacher_context` when it swaps the gathered student weights with EMA values.
        """
        decay = self.ema_decay
        unwrapped = self.accelerator.unwrap_model(self.model)

        # Detect ZeRO-3 (same pattern used elsewhere in this file)
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3

        if zero_stage_3:
            import deepspeed

            trainable = [(name, param) for name, param in unwrapped.named_parameters() if param.requires_grad]
            params_list = [p for _, p in trainable]

            # modifier_rank=None → read-only gather; original partitions are restored on exit.
            with deepspeed.zero.GatheredParameters(params_list):
                if self._ema_params is None:
                    self._ema_params = {name: param.data.clone().detach() for name, param in trainable}
                    n_tensors = len(self._ema_params)
                    n_params = sum(p.numel() for p in self._ema_params.values())
                    print(
                        f"\nEMA teacher initialized: {n_tensors} tensors, {n_params:,} parameters "
                        f"(decay={decay})"
                    )
                    return  # first call = initialization only, no decay update

                for name, param in trainable:
                    if name not in self._ema_params:
                        continue
                    ema = self._ema_params[name]
                    if ema.device != param.data.device:
                        ema = ema.to(param.data.device)
                        self._ema_params[name] = ema
                    ema.mul_(decay).add_(param.data, alpha=1.0 - decay)
        else:
            if self._ema_params is None:
                # Lazy init: snapshot the current weights as the initial EMA state.
                self._ema_params = {
                    name: param.data.clone().detach()
                    for name, param in unwrapped.named_parameters()
                    if param.requires_grad
                }
                n_tensors = len(self._ema_params)
                n_params = sum(p.numel() for p in self._ema_params.values())
                print(
                    f"\nEMA teacher initialized: {n_tensors} tensors, {n_params:,} parameters "
                    f"(decay={decay})"
                )
                return  # first call = initialization only, no decay update

            for name, param in unwrapped.named_parameters():
                if not param.requires_grad or name not in self._ema_params:
                    continue
                ema = self._ema_params[name]
                # Move EMA buffer to the same device as the live param (handles multi-GPU setups)
                if ema.device != param.data.device:
                    ema = ema.to(param.data.device)
                    self._ema_params[name] = ema
                ema.mul_(decay).add_(param.data, alpha=1.0 - decay)

    @contextmanager
    def _ema_teacher_context(self, model):
        """Context manager that temporarily loads EMA weights for the teacher forward pass.

        Swaps `param.data` of every tracked (trainable) parameter with its EMA counterpart,
        runs the body (teacher forward), then restores the student weights unconditionally.
        Safe to use inside `torch.no_grad()`.  If EMA has not been initialized yet (step 0),
        this is a no-op and the current student weights are used instead.

        ZeRO-3 note: direct `param.data` assignment bypasses ZeRO-3's shard lifecycle and
        corrupts its internal state, causing size-mismatch errors during gradient-checkpoint
        recomputation.  When ZeRO-3 is active we therefore wrap the swap inside
        `deepspeed.zero.GatheredParameters` so the parameters are fully materialised on every
        rank before we touch them, and ZeRO-3 re-partitions cleanly when the context exits.
        """
        if self._ema_params is None:
            yield  # EMA not yet initialized; fall back to current weights
            return

        unwrapped = self.accelerator.unwrap_model(model)

        # Detect ZeRO-3 (same pattern used elsewhere in this file)
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3

        if zero_stage_3:
            import deepspeed

            name_to_param = {
                name: param
                for name, param in unwrapped.named_parameters()
                if param.requires_grad and name in self._ema_params
            }
            params_list = list(name_to_param.values())

            # modifier_rank=0 causes ZeRO-3 to re-partition from rank-0's param.data on exit,
            # which will be the restored student weights.
            with deepspeed.zero.GatheredParameters(params_list, modifier_rank=0):
                saved = {}
                for name, param in name_to_param.items():
                    ema = self._ema_params[name]
                    if ema.device != param.data.device:
                        ema = ema.to(param.data.device)
                        self._ema_params[name] = ema
                    saved[name] = param.data.clone()
                    param.data.copy_(ema)
                try:
                    yield
                finally:
                    for name, param in name_to_param.items():
                        if name in saved:
                            param.data.copy_(saved[name])
        else:
            saved = {}
            for name, param in unwrapped.named_parameters():
                if not param.requires_grad or name not in self._ema_params:
                    continue
                ema = self._ema_params[name]
                if ema.device != param.data.device:
                    ema = ema.to(param.data.device)
                    self._ema_params[name] = ema
                saved[name] = param.data
                param.data = ema
            try:
                yield
            finally:
                for name, param in unwrapped.named_parameters():
                    if name in saved:
                        param.data = saved[name]

    def create_optimizer(self):
        if not self.use_muon:
            return super().create_optimizer()
        if self.optimizer is None:
            from muon_optim import Muon

            decay_parameters = self.get_decay_parameter_names(self.model)
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]
            optimizer_grouped_parameters = [g for g in optimizer_grouped_parameters if g["params"]]
            self.optimizer = Muon(
                optimizer_grouped_parameters,
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay,
                momentum=self.muon_momentum,
                adjust_lr_fn=self.muon_adjust_lr_fn,
            )
            if self.accelerator.is_main_process:
                n_2d = sum(1 for g in optimizer_grouped_parameters for p in g["params"] if p.ndim == 2)
                n_other = sum(1 for g in optimizer_grouped_parameters for p in g["params"] if p.ndim != 2)
                print(
                    f"Using PyTorch 2.9 Muon optimizer (lr={self.args.learning_rate:g}, "
                    f"momentum={self.muon_momentum:g}, adjust_lr_fn={self.muon_adjust_lr_fn!r}; "
                    f"{n_2d} 2D tensors, {n_other} non-2D tensors)."
                )
        return self.optimizer

    def _current_teacher_ref_attn_bias(self) -> float:
        """Return current teacher reference attention bias (adaptive staged, uniform random, or linear anneal)."""
        if not self.teacher_reference_attn_bias_enabled:
            return 0.0
        if self.adaptive_ref_stages >= 2:
            return self._adapt_teacher_bias
        if self.teacher_ref_attn_bias_random:
            lo = min(self.teacher_reference_attn_bias_start, self.teacher_ref_attn_bias_end)
            hi = max(self.teacher_reference_attn_bias_start, self.teacher_ref_attn_bias_end)
            return random.uniform(lo, hi)
        if self.teacher_ref_attn_bias_end == self.teacher_reference_attn_bias_start:
            return self.teacher_reference_attn_bias_start
        total_steps = max(1, int(getattr(self.state, "max_steps", 0) or getattr(self.args, "max_steps", 1)))
        step = int(getattr(self.state, "global_step", 0))
        frac = min(max(step / max(total_steps - 1, 1), 0.0), 1.0)
        return self.teacher_reference_attn_bias_start + frac * (
            self.teacher_ref_attn_bias_end - self.teacher_reference_attn_bias_start
        )

    def _current_student_ref_attn_bias(self) -> float | None:
        """Return current student reference attention bias, or None when unprivileged (disabled or post-anneal)."""
        if self.student_ref_attn_bias_start is None:
            return None
        if self.adaptive_ref_stages >= 2:
            return self._stage_student_biases[self._adapt_stage]
        total_steps = max(1, int(getattr(self.state, "max_steps", 0) or getattr(self.args, "max_steps", 1)))
        anneal_steps = int(round(total_steps * self.student_ref_anneal_ratio))
        step = int(getattr(self.state, "global_step", 0))
        if anneal_steps <= 0 or step >= anneal_steps:
            return None
        frac = min(max(step / max(anneal_steps - 1, 1), 0.0), 1.0)
        return self.student_ref_attn_bias_start + frac * (
            self.student_ref_attn_bias_end - self.student_ref_attn_bias_start
        )

    def _update_adaptive_ref_biases(self) -> None:
        """Update EMA opsd_loss and staged student/teacher biases once per optimizer step (synced across ranks)."""
        if not self._adapt_step_losses:
            return
        local_mean = sum(self._adapt_step_losses) / len(self._adapt_step_losses)
        self._adapt_step_losses.clear()

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            t = torch.tensor(local_mean, device=self.accelerator.device, dtype=torch.float32)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.AVG)
            step_loss = float(t.item())
        else:
            step_loss = local_mean

        d = self.adaptive_loss_ema_decay
        self._adapt_ema_loss = step_loss if self._adapt_ema_loss is None else (d * self._adapt_ema_loss + (1.0 - d) * step_loss)

        total_steps = max(1, int(getattr(self.state, "max_steps", 0) or getattr(self.args, "max_steps", 1)))
        step = int(getattr(self.state, "global_step", 0))
        n_st = self.adaptive_ref_stages
        next_stage = min(n_st - 1, int(step * n_st // total_steps))

        if next_stage > self._adapt_stage:
            if self._adapt_target_loss is None:
                self._adapt_target_loss = self._adapt_ema_loss
            self._adapt_stage = next_stage
            self._adapt_in_transition = True
            self._adapt_trans_losses.clear()
            if self.accelerator.is_main_process:
                print(
                    f"[AdaptiveRef] Step {step}: entering stage {self._adapt_stage}/{n_st - 1} "
                    f"(S_bias={self._stage_student_biases[self._adapt_stage]:g}, "
                    f"T_bias={self._adapt_teacher_bias:g}, target_loss={self._adapt_target_loss:.5f})"
                )
            return

        if self._adapt_in_transition and self._adapt_target_loss is not None:
            self._adapt_trans_losses.append(step_loss)
            if len(self._adapt_trans_losses) < self._adapt_transition_window:
                return
            trans_mean = sum(self._adapt_trans_losses) / len(self._adapt_trans_losses)
            self._adapt_trans_losses.clear()
            s_bias = self._stage_student_biases[self._adapt_stage]
            min_allowed_t = max(self._adapt_teacher_bias_floor, s_bias + 0.25)
            threshold = self._adapt_target_loss * (1.0 + self.adaptive_loss_tol)
            if trans_mean > threshold and self._adapt_teacher_bias > min_allowed_t + 1e-9:
                self._adapt_teacher_bias = max(min_allowed_t, round(self._adapt_teacher_bias - self.adaptive_teacher_bias_step, 4))
                if self.accelerator.is_main_process:
                    print(
                        f"[AdaptiveRef] Step {step} (transition): mean({self._adapt_transition_window})={trans_mean:.5f} > "
                        f"thresh={threshold:.5f} -> T_bias={self._adapt_teacher_bias:g}"
                    )
            else:
                self._adapt_in_transition = False
                self._adapt_ema_loss = trans_mean
                if self.accelerator.is_main_process:
                    print(
                        f"[AdaptiveRef] Step {step}: transition done (mean({self._adapt_transition_window})={trans_mean:.5f}, "
                        f"target={self._adapt_target_loss:.5f}) -> locking T_bias={self._adapt_teacher_bias:g} "
                        f"for stage {self._adapt_stage}/{n_st - 1}"
                    )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute the self-distillation loss with memory-efficient log-prob extraction.

        Memory optimization: Extract only needed log-probs immediately and free large tensors.
        """
        # Get batch-level prompt lengths
        student_prompt_len = inputs["student_prompt_length"]
        teacher_prompt_len = inputs["teacher_prompt_length"]
        sampled_token_ids = inputs["student_input_ids"][:, student_prompt_len:]
        shifted_labels = inputs["labels"][:, student_prompt_len:]

        if self.alternate_teacher_reference:
            call_idx = self._teacher_ref_call_count
            self._teacher_ref_call_count += 1
            use_ref_this_step = (call_idx % 2) == 1
        else:
            use_ref_this_step = self.teacher_use_reference

        student_ref_bias = self._current_student_ref_attn_bias() if use_ref_this_step else None

        # === STUDENT FORWARD - Extract log-probs immediately ===
        if student_ref_bias is not None:
            unwrapped_student = self.accelerator.unwrap_model(model)
            s_mask_dtype = unwrapped_student.get_input_embeddings().weight.dtype
            student_4d_attention_mask = self._build_teacher_reference_biased_attention_mask(
                inputs["teacher_attention_mask"],
                inputs.get("teacher_reference_mask"),
                teacher_prompt_len,
                s_mask_dtype,
                meta_mask=None,
                ref_bias_override=student_ref_bias,
                meta_bias_override=0.0,
            )
            outputs_student = model(
                input_ids=inputs["teacher_input_ids"],
                attention_mask=student_4d_attention_mask,
            )
            del student_4d_attention_mask
            student_logits = outputs_student.logits[:, teacher_prompt_len - 1 : -1, :]
        else:
            outputs_student = model(
                input_ids=inputs["student_input_ids"],
                attention_mask=inputs["student_attention_mask"],
            )
            student_logits = outputs_student.logits[:, student_prompt_len - 1 : -1, :]

        if self.use_thinking_machines_loss:
            # For reverse KL, we only need log-probs of sampled tokens
            student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
            student_log_probs_sampled = torch.gather(
                student_log_probs, dim=-1, index=sampled_token_ids.unsqueeze(-1)
            ).squeeze(-1)
            del student_logits, student_log_probs  # Free immediately!
        else:
            # For JSD, keep logits (temperature will be applied in generalized_jsd_loss)
            student_logits_for_loss = student_logits
            del student_logits

        # Free the full outputs (but keep reference for return_outputs if needed)
        if return_outputs:
            # Create a minimal output object to return (just the loss, no logits)
            class MinimalOutput:
                def __init__(self):
                    self.loss = None

            minimal_output = MinimalOutput()

        del outputs_student
        empty_cache()

        # === TEACHER FORWARD - Extract log-probs immediately ===
        # Choose teacher model and adapter context:
        #   external_teacher_model → separate frozen teacher (OPD / privileged OPD)
        #   use_ema_teacher        → swap in EMA weights temporarily
        #   fixed_teacher          → disable LoRA adapters (base model = initial policy)
        #   default (dynamic)      → no-op, use current student weights
        if self.external_teacher_model is not None:
            teacher_model = self.external_teacher_model
            teacher_adapter_context = nullcontext()
        else:
            ds_plugin = getattr(self.accelerator.state, "deepspeed_plugin", None)
            is_zero3 = ds_plugin is not None and getattr(ds_plugin, "zero_stage", 0) == 3
            teacher_model = model if is_zero3 else self.accelerator.unwrap_model(model)
            if self.use_ema_teacher:
                teacher_adapter_context = self._ema_teacher_context(model)
            elif self.fixed_teacher and is_peft_model(model):
                teacher_adapter_context = self.accelerator.unwrap_model(model).disable_adapter()
            else:
                teacher_adapter_context = nullcontext()

        teacher_4d_attention_mask = None
        teacher_ref_bias = self._current_teacher_ref_attn_bias() if use_ref_this_step else 0.0
        if use_ref_this_step:
            t_input_ids = inputs["teacher_input_ids"]
            t_attention_mask = inputs["teacher_attention_mask"]
            t_prompt_len = teacher_prompt_len
            if teacher_ref_bias != 0.0 or self.teacher_meta_attn_bias != 0.0:
                unwrapped_teacher = (
                    teacher_model
                    if self.external_teacher_model is not None
                    else self.accelerator.unwrap_model(teacher_model)
                )
                mask_dtype = unwrapped_teacher.get_input_embeddings().weight.dtype
                teacher_4d_attention_mask = self._build_teacher_reference_biased_attention_mask(
                    t_attention_mask,
                    inputs.get("teacher_reference_mask"),
                    t_prompt_len,
                    mask_dtype,
                    meta_mask=inputs.get("teacher_meta_mask"),
                    ref_bias_override=teacher_ref_bias,
                )
                t_attention_mask = teacher_4d_attention_mask
        else:
            t_input_ids = inputs["student_input_ids"]
            t_attention_mask = inputs["student_attention_mask"]
            t_prompt_len = student_prompt_len

        with torch.no_grad(), teacher_adapter_context:
            if use_ref_this_step:
                with (
                    self._teacher_sdpa_attention(teacher_model),
                    self._noisy_teacher_reference(
                        teacher_model,
                        inputs.get("teacher_reference_mask"),
                        inputs.get("apply_reference_noise", True),
                    ),
                ):
                    outputs_teacher = teacher_model(
                        input_ids=t_input_ids,
                        attention_mask=t_attention_mask,
                    )
            else:
                outputs_teacher = teacher_model(
                    input_ids=t_input_ids,
                    attention_mask=t_attention_mask,
                )

            teacher_logits = outputs_teacher.logits[:, t_prompt_len - 1 : -1, :]

            if self.use_thinking_machines_loss:
                teacher_log_probs = F.log_softmax(teacher_logits / self.temperature, dim=-1)
                teacher_log_probs_sampled = torch.gather(
                    teacher_log_probs, dim=-1, index=sampled_token_ids.unsqueeze(-1)
                ).squeeze(-1)
                del teacher_logits, teacher_log_probs  # Free immediately!
            else:
                teacher_logits_for_loss = teacher_logits
                del teacher_logits

            del outputs_teacher
            if teacher_4d_attention_mask is not None:
                del teacher_4d_attention_mask, t_attention_mask
            empty_cache()

        base_entropy = None
        if self.teacher_entropy_gate and use_ref_this_step and not self.use_thinking_machines_loss:
            ds_plugin = getattr(self.accelerator.state, "deepspeed_plugin", None)
            is_zero3 = ds_plugin is not None and getattr(ds_plugin, "zero_stage", 0) == 3
            base_model = model if is_zero3 else self.accelerator.unwrap_model(model)
            base_ctx = (
                self.accelerator.unwrap_model(model).disable_adapter()
                if is_peft_model(model)
                else nullcontext()
            )
            with torch.no_grad(), base_ctx:
                outputs_base = base_model(
                    input_ids=inputs["student_input_ids"],
                    attention_mask=inputs["student_attention_mask"],
                )
                base_logits = outputs_base.logits[:, student_prompt_len - 1 : -1, :]
                base_entropy = self._chunked_entropy(
                    base_logits, temperature=self.temperature, top_k=self.top_k_loss
                )
                del outputs_base, base_logits
                empty_cache()

        # === COMPUTE LOSS with only small tensors ===
        if self.use_thinking_machines_loss:
            # Thinking Machines uses RL-style policy gradient:
            # Advantage = log π_teacher(x) - log π_student(x)
            # Loss = -E[Advantage * log π_student(x)]
            #
            # CRITICAL: advantage must be detached to prevent gradients flowing through it.
            # We want: ∇θ L = -E[A(x) * ∇θ log π_student(x)]
            # NOT: ∇θ L = -E[(T(x) - S(x)) * ∇θ S(x)] where both terms differentiate

            advantage = (teacher_log_probs_sampled - student_log_probs_sampled).detach()

            # Apply masking before computing loss
            if shifted_labels is not None:
                mask = shifted_labels != -100
                advantage = advantage[mask]
                student_log_probs_sampled_masked = student_log_probs_sampled[mask]
            else:
                student_log_probs_sampled_masked = student_log_probs_sampled

            # Policy gradient loss: -advantage * log π_student
            # Negative because we minimize loss (gradient descent), but want to maximize reward
            opsd_loss = -(advantage * student_log_probs_sampled_masked).mean()

            del (
                student_log_probs_sampled,
                teacher_log_probs_sampled,
                advantage,
                student_log_probs_sampled_masked,
            )
        else:
            # Temperature is applied inside generalized_jsd_loss
            # On unprivileged (no-reference) microbatches, use unclipped Reverse KL (beta=1.0, standard OPD);
            # on privileged (reference) microbatches, use configured self.beta + clipping.
            opsd_loss = self.generalized_jsd_loss(
                student_logits=student_logits_for_loss,
                teacher_logits=teacher_logits_for_loss,
                labels=shifted_labels,
                beta=self.beta if use_ref_this_step else 1.0,
                temperature=self.temperature,  # Let the function handle temperature
                top_k=self.top_k_loss,
                token_clip=self.jsd_token_clip if use_ref_this_step else None,
                token_clip_min=self.jsd_token_clip_min if use_ref_this_step else None,
                clip_mode=self.jsd_clip_mode,
                entropy_gate=self.teacher_entropy_gate if use_ref_this_step else False,
                base_entropy=base_entropy if use_ref_this_step else None,
                wr_pos_weight=self.wr_pos_weight if use_ref_this_step else 1.0,
                wr_wrap_ids=self._wr_wrap_ids if use_ref_this_step else None,
                wr_recheck_ids=self._wr_recheck_ids if use_ref_this_step else None,
                wr_all_ids=self._wr_all_ids if use_ref_this_step else None,
            )
            del student_logits_for_loss, teacher_logits_for_loss, base_entropy

        sft_loss = None
        if self.sft_loss_weight > 0:
            required_sft_keys = {"sft_input_ids", "sft_attention_mask", "sft_labels"}
            missing_sft_keys = required_sft_keys.difference(inputs)
            if missing_sft_keys:
                missing = ", ".join(sorted(missing_sft_keys))
                raise KeyError(f"sft_loss_weight > 0 but SFT tensors are missing from the batch: {missing}")

            outputs_sft = model(
                input_ids=inputs["sft_input_ids"],
                attention_mask=inputs["sft_attention_mask"],
            )
            sft_logits = outputs_sft.logits[:, :-1, :].contiguous()
            sft_labels = inputs["sft_labels"][:, 1:].contiguous()
            sft_loss = F.cross_entropy(
                sft_logits.view(-1, sft_logits.size(-1)),
                sft_labels.view(-1),
                ignore_index=-100,
            )
            del outputs_sft, sft_logits, sft_labels

        loss = self.opsd_loss_weight * opsd_loss
        if sft_loss is not None:
            loss = loss + self.sft_loss_weight * sft_loss

        mode = "train" if model.training else "eval"
        self._metrics[mode]["opsd_loss"].append(float(opsd_loss.detach()))
        if sft_loss is not None:
            self._metrics[mode]["sft_loss"].append(float(sft_loss.detach()))
        self._metrics[mode]["mixed_loss"].append(float(loss.detach()))
        if self.teacher_reference_attn_bias_enabled and use_ref_this_step:
            self._metrics[mode]["teacher_ref_bias"].append(float(teacher_ref_bias))
        if self.student_ref_attn_bias_start is not None:
            self._metrics[mode]["student_ref_active"].append(1.0 if student_ref_bias is not None else 0.0)
            if student_ref_bias is not None:
                self._metrics[mode]["student_ref_bias"].append(float(student_ref_bias))
        if self.adaptive_ref_stages >= 2 and model.training and use_ref_this_step:
            self._adapt_step_losses.append(float(opsd_loss.detach()))
            self._metrics[mode]["adaptive_stage"].append(float(self._adapt_stage))
            self._metrics[mode]["adaptive_in_transition"].append(1.0 if self._adapt_in_transition else 0.0)
            if self._adapt_ema_loss is not None:
                self._metrics[mode]["adaptive_ema_loss"].append(float(self._adapt_ema_loss))

        del opsd_loss
        if sft_loss is not None:
            del sft_loss

        empty_cache()

        if return_outputs:
            minimal_output.loss = loss
            return (loss, minimal_output)
        else:
            return loss

    def _sample_reference_noise(self):
        return self.teacher_reference_noise_std > 0 and (
            self.reference_noise_on_prob == 1.0 or random.random() < self.reference_noise_on_prob
        )

    @contextmanager
    def _noisy_teacher_reference(self, model, reference_mask, apply_reference_noise=True):
        if not self.teacher_reference_noise_std or not apply_reference_noise:
            yield
            return
        if reference_mask is None:
            raise ValueError("Teacher reference noise requires a teacher_reference_mask from the collator.")

        embeddings = self.accelerator.unwrap_model(model).get_input_embeddings()
        applied = False

        def add_reference_noise(module, args, output):
            nonlocal applied
            if applied:
                return output
            if output.shape[0] != reference_mask.shape[0] or output.shape[1] < reference_mask.shape[1]:
                raise ValueError("Teacher reference mask does not match the embedding input.")
            applied = True
            output = output.clone()
            prompt_embeddings = output[:, : reference_mask.shape[1]]
            mask = reference_mask.to(device=output.device)
            reference_embeddings = prompt_embeddings[mask].float()
            token_rms = reference_embeddings.square().mean(dim=-1, keepdim=True).sqrt()
            noise = torch.randn_like(reference_embeddings) * (token_rms * self.teacher_reference_noise_std)
            prompt_embeddings[mask] = (reference_embeddings + noise).to(output.dtype)
            return output

        handle = embeddings.register_forward_hook(add_reference_noise)
        try:
            yield
            if not applied:
                raise RuntimeError("The teacher forward did not call the input embedding layer.")
        finally:
            handle.remove()

    @contextmanager
    def _teacher_sdpa_attention(self, model):
        """Temporarily switch model attention to SDPA so a 4D additive reference/meta bias mask can be used."""
        if not self.teacher_reference_attn_bias_enabled and self.teacher_meta_attn_bias == 0.0:
            yield
            return

        unwrapped = self.accelerator.unwrap_model(model)
        candidate_models = [unwrapped]
        if hasattr(unwrapped, "get_base_model"):
            try:
                candidate_models.append(unwrapped.get_base_model())
            except Exception:
                pass

        configs = []
        seen_ids = set()
        for m in candidate_models:
            cfg = getattr(m, "config", None)
            for sub_cfg in (cfg, getattr(cfg, "text_config", None)):
                if sub_cfg is not None and id(sub_cfg) not in seen_ids and hasattr(sub_cfg, "_attn_implementation"):
                    seen_ids.add(id(sub_cfg))
                    configs.append(sub_cfg)

        saved_impls = [(cfg, cfg._attn_implementation) for cfg in configs]
        try:
            for cfg in configs:
                cfg._attn_implementation = "sdpa"
            yield
        finally:
            for cfg, prev_impl in saved_impls:
                cfg._attn_implementation = prev_impl

    def _build_teacher_reference_biased_attention_mask(
        self,
        attention_mask: torch.Tensor,
        reference_mask: torch.Tensor | None,
        teacher_prompt_len: int,
        dtype: torch.dtype,
        meta_mask: torch.Tensor | None = None,
        ref_bias_override: float | None = None,
        meta_bias_override: float | None = None,
    ) -> torch.Tensor:
        """
        Build a [B, 1, T, T] additive attention mask matching causal + padding masks,
        plus optional uniform biases on (completion queries -> teacher_reference_mask keys)
        and (completion queries -> teacher_meta_mask keys).
        """
        ref_bias = self.teacher_reference_attn_bias if ref_bias_override is None else float(ref_bias_override)
        meta_bias = self.teacher_meta_attn_bias if meta_bias_override is None else float(meta_bias_override)
        batch_size, seq_len = attention_mask.shape
        if ref_bias != 0.0:
            if reference_mask is None:
                raise ValueError("Teacher reference attention bias requires teacher_reference_mask from the collator.")
            if reference_mask.shape[0] != batch_size or reference_mask.shape[1] > seq_len:
                raise ValueError(
                    f"teacher_reference_mask shape {tuple(reference_mask.shape)} is incompatible with "
                    f"teacher_attention_mask shape {tuple(attention_mask.shape)}."
                )
        if meta_bias != 0.0:
            if meta_mask is None:
                raise ValueError("Teacher meta attention bias requires teacher_meta_mask from the collator.")
            if meta_mask.shape[0] != batch_size or meta_mask.shape[1] > seq_len:
                raise ValueError(
                    f"teacher_meta_mask shape {tuple(meta_mask.shape)} is incompatible with "
                    f"teacher_attention_mask shape {tuple(attention_mask.shape)}."
                )

        device = attention_mask.device
        min_val = torch.finfo(dtype).min

        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        key_valid = attention_mask.bool()[:, None, None, :]
        allowed = causal[None, None, :, :] & key_valid
        # Only unmask the diagonal on completely empty rows (e.g., leading left-pad) to avoid softmax NaN
        empty_rows = ~allowed.any(dim=-1, keepdim=True)
        if empty_rows.any():
            diag = torch.eye(seq_len, dtype=torch.bool, device=device)[None, None, :, :]
            allowed = allowed | (diag & empty_rows)

        mask_4d = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=dtype, device=device)
        mask_4d.masked_fill_(~allowed, min_val)

        q_start = max(0, int(teacher_prompt_len) - 1)
        q_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
        q_mask[q_start:] = True

        if ref_bias != 0.0:
            k_ref = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
            k_ref[:, : reference_mask.shape[1]] = reference_mask.to(device=device, dtype=torch.bool)
            pair_mask = q_mask[None, None, :, None] & k_ref[:, None, None, :] & allowed
            mask_4d = mask_4d + pair_mask.to(dtype) * ref_bias

        if meta_bias != 0.0:
            k_meta = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
            k_meta[:, : meta_mask.shape[1]] = meta_mask.to(device=device, dtype=torch.bool)
            meta_pair_mask = q_mask[None, None, :, None] & k_meta[:, None, None, :] & allowed
            mask_4d = mask_4d + meta_pair_mask.to(dtype) * meta_bias

        return mask_4d

    def generate_teacher_reasoning(
        self,
        model,
        teacher_reasoning_prompts,
        teacher_reasoning_attention_mask=None,
        teacher_reference_mask=None,
        apply_reference_noise=True,
    ):
        """Generate teacher's reasoning about the solution."""
        if self.use_vllm:
            # Use vLLM for fast reasoning generation
            return self._generate_teacher_reasoning_vllm(teacher_reasoning_prompts)
        else:
            # Use transformers generation (slower)
            with torch.no_grad():
                # Temporarily enable KV cache
                original_use_cache = model.config.use_cache
                original_gen_use_cache = self.reasoning_generation_config.use_cache

                model.config.use_cache = True
                self.reasoning_generation_config.use_cache = True

                # If fixed_teacher=True, disable LoRA adapters
                adapter_context = (
                    self.accelerator.unwrap_model(model).disable_adapter()
                    if self.fixed_teacher and is_peft_model(model)
                    else nullcontext()
                )

                try:
                    with adapter_context, self._noisy_teacher_reference(
                        model, teacher_reference_mask, apply_reference_noise
                    ):
                        reasoning_outputs = model.generate(
                            input_ids=teacher_reasoning_prompts,
                            attention_mask=teacher_reasoning_attention_mask,
                            generation_config=self.reasoning_generation_config,
                            return_dict_in_generate=True,
                            use_cache=True,
                        )
                        reasoning_ids = reasoning_outputs.sequences
                finally:
                    model.config.use_cache = original_use_cache
                    self.reasoning_generation_config.use_cache = original_gen_use_cache

                return reasoning_ids

    def generate_on_policy_outputs(self, model, inputs, generation_config, pad_token_id=None):
        """Generate on-policy outputs from student prompts only."""
        import time

        start_time = time.time()

        # Temporarily enable KV cache for generation if it was disabled for training
        original_use_cache = model.config.use_cache
        original_gen_use_cache = generation_config.use_cache

        model.config.use_cache = True
        generation_config.use_cache = True

        print(f"\n{'='*80}")
        print(f"GENERATION DEBUG INFO:")
        print(f"  Model dtype: {model.dtype}")
        print(f"  Model config use_cache: {model.config.use_cache}")
        print(f"  Attention implementation: {getattr(model.config, '_attn_implementation', 'unknown')}")
        print(f"  Generation config use_cache: {generation_config.use_cache}")
        print(f"  Batch size: {inputs['student_prompts'].shape[0]}")
        print(f"  Prompt length: {inputs['student_prompts'].shape[1]}")
        print(f"  Max new tokens: {generation_config.max_new_tokens}")
        print(f"{'='*80}\n")

        # Generate output with respect to the student prompt only
        try:
            generated_outputs = model.generate(
                input_ids=inputs["student_prompts"],
                attention_mask=inputs.get("student_prompt_attention_mask", None),
                generation_config=generation_config,
                return_dict_in_generate=True,
                use_cache=True,
            )
            # Get the generated token IDs
            generated_tokens = generated_outputs.sequences
        finally:
            # Restore original settings
            model.config.use_cache = original_use_cache
            generation_config.use_cache = original_gen_use_cache

        elapsed_time = time.time() - start_time
        num_prompts = generated_tokens.shape[0]
        total_completion_tokens = generated_tokens.shape[1] - inputs["student_prompts"].shape[1]
        num_tokens = total_completion_tokens * num_prompts
        avg_completion_length = total_completion_tokens
        tokens_per_sec = num_tokens / elapsed_time if elapsed_time > 0 else 0
        print(
            f"generation done - elapsed time: {elapsed_time:.2f}s, prompts: {num_prompts}, total tokens: {num_tokens}, avg length: {avg_completion_length}, speed: {tokens_per_sec:.1f} tok/s"
        )

        new_attention_mask = torch.ones_like(generated_tokens)
        new_labels = generated_tokens.clone()

        if pad_token_id is not None:
            new_labels[new_labels == pad_token_id] = -100
            new_attention_mask[generated_tokens == pad_token_id] = 0

        return generated_tokens, new_attention_mask, new_labels

    @profiling_decorator
    def _generate_on_policy_outputs_vllm(self, inputs, generation_config, pad_token_id=None):
        """Generate on-policy outputs from student prompts using vLLM."""
        import time

        device = self.accelerator.device

        prompts_text_for_vllm = self.processing_class.batch_decode(
            inputs["student_prompts"],
            skip_special_tokens=False,
        )
        # Remove padding token text if it appears, as vLLM expects clean prompts
        if self.processing_class.pad_token:
            prompts_text_for_vllm = [
                p.replace(self.processing_class.pad_token, "") for p in prompts_text_for_vllm
            ]

        # Also decode prompts WITH special tokens for logging
        prompts_text_with_special = self.processing_class.batch_decode(
            inputs["student_prompts"],
            skip_special_tokens=False,
        )

        # system_prompt = "Please reason step by step, and put your final answer within \\boxed{}."
        # target_system_prompt = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        # prompts_text = [p.replace(target_system_prompt, system_prompt) for p in prompts_text]
        # Add system prompt to prompts

        max_completion_length = generation_config.max_new_tokens
        temperature = generation_config.temperature
        # vLLM uses top_k=-1 for no top_k, transformers uses 0 or None.
        top_k = generation_config.top_k if generation_config.top_k and generation_config.top_k > 0 else -1
        # top_p, repetition_penalty, min_p, presence_penalty are not directly in generation_config, get from trainer args
        top_p = self.args.top_p if hasattr(self.args, "top_p") else 1.0
        repetition_penalty = self.args.repetition_penalty if hasattr(self.args, "repetition_penalty") else 1.0
        min_p = self.args.min_p if hasattr(self.args, "min_p") else 0.0
        presence_penalty = self.args.presence_penalty if hasattr(self.args, "presence_penalty") else 0.0

        # Start timing for vLLM generation
        start_time = time.time()

        if self.vllm_mode == "server":
            all_prompts_text = gather_object(prompts_text_for_vllm)
            if self.accelerator.is_main_process:
                completion_ids = self.vllm_client.generate(
                    prompts=all_prompts_text,
                    n=1,  # In GKD, we generate 1 completion per prompt from student
                    repetition_penalty=repetition_penalty,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    max_tokens=max_completion_length,
                    presence_penalty=presence_penalty,
                    guided_decoding_regex=self.vllm_guided_decoding_regex,
                )
            else:
                completion_ids = [None] * len(all_prompts_text)
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts_text_for_vllm),
                (self.accelerator.process_index + 1) * len(prompts_text_for_vllm),
            )
            completion_ids = completion_ids[process_slice]
        elif self.vllm_mode == "colocate":
            if self.vllm_guided_decoding_regex:
                guided_decoding = GuidedDecodingParams(
                    backend="outlines", regex=self.vllm_guided_decoding_regex
                )
            else:
                guided_decoding = None
            sampling_params = SamplingParams(
                n=1,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                max_tokens=max_completion_length,
                presence_penalty=presence_penalty,
                guided_decoding=guided_decoding,
            )

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                # Gather prompts from all ranks in the TP group and flatten.
                # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                orig_size = len(prompts_text_for_vllm)
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(
                    gathered_prompts, prompts_text_for_vllm, group=self.vllm_tp_group
                )
                all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
            else:
                all_prompts_text = prompts_text_for_vllm

            all_outputs = self.vllm_engine.generate(
                all_prompts_text, sampling_params=sampling_params, use_tqdm=False
            )
            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                # Slice completions for this rank within its TP group.
                # Each rank generates all outputs — we keep only our share.
                local_rank_in_group = torch.distributed.get_rank(group=self.vllm_tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                completion_ids = completion_ids[tp_slice]

            if self.vllm_enable_sleep_mode:
                self.vllm_engine.sleep(level=2)
        else:
            raise ValueError(f"Unknown vllm_mode: {self.vllm_mode}")

        # Calculate and print vLLM generation statistics
        elapsed_time = time.time() - start_time
        total_completion_tokens = sum(len(ids) for ids in completion_ids)
        num_prompts = len(completion_ids)
        avg_completion_length = total_completion_tokens / num_prompts if num_prompts > 0 else 0
        tokens_per_sec = total_completion_tokens / elapsed_time if elapsed_time > 0 else 0
        print(
            f"vLLM generation done - elapsed time: {elapsed_time:.2f}s, prompts: {num_prompts}, total tokens: {total_completion_tokens}, avg length: {avg_completion_length:.1f}, speed: {tokens_per_sec:.1f} tok/s"
        )

        # We need to combine prompt and completion for new_input_ids
        # Tokenize prompts again to get prompt_ids on the correct device and format
        # Use prompts_text_for_vllm (without special tokens) for tokenization since vLLM expects clean text
        # Ensure add_special_tokens=False as vLLM typically handles prompts as raw text
        # Calculate max_length for prompts, ensuring it's positive
        prompt_max_length = (
            max(1, self.args.max_length - max_completion_length) if self.args.max_length else None
        )
        prompt_tokenized = self.processing_class(
            prompts_text_for_vllm,
            return_tensors="pt",
            padding="longest",
            padding_side="left",
            truncation=True if prompt_max_length else False,
            max_length=prompt_max_length,
            add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokenized.input_ids
        prompt_attention_mask = prompt_tokenized.attention_mask

        completion_ids_tensors = [torch.tensor(ids, device=device) for ids in completion_ids]
        # Manually pad/truncate completions to max_completion_length length before using pad function
        padded_completion_ids_list = []
        for completion_tensor in completion_ids_tensors:
            if len(completion_tensor) > max_completion_length:
                # Truncate if longer than max_completion_length
                padded_completion_ids_list.append(completion_tensor[:max_completion_length])
            elif len(completion_tensor) < max_completion_length:
                # Pad if shorter than max_completion_length
                padding_needed = max_completion_length - len(completion_tensor)
                padded_tensor = torch.cat(
                    [
                        completion_tensor,
                        torch.full(
                            (padding_needed,), pad_token_id, device=device, dtype=completion_tensor.dtype
                        ),
                    ]
                )
                padded_completion_ids_list.append(padded_tensor)
            else:
                # Already the right length
                padded_completion_ids_list.append(completion_tensor)

        # Now all tensors are the same length, so we can stack them
        padded_completion_ids = torch.stack(padded_completion_ids_list)

        # Ensure prompt_ids and padded_completion_ids are 2D
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if padded_completion_ids.ndim == 1:
            padded_completion_ids = padded_completion_ids.unsqueeze(0)

        new_input_ids = torch.cat([prompt_ids, padded_completion_ids], dim=1)

        completion_attention_mask = torch.ones_like(padded_completion_ids, device=device)
        if pad_token_id is not None:
            completion_attention_mask[padded_completion_ids == pad_token_id] = 0
        new_attention_mask = torch.cat([prompt_attention_mask, completion_attention_mask], dim=1)
        new_labels = new_input_ids.clone()
        new_labels[:, : prompt_ids.shape[1]] = -100
        if pad_token_id is not None:
            new_labels[new_labels == pad_token_id] = -100

        # Extract completion texts from the generated completion IDs
        completion_texts = []
        for comp_ids in completion_ids:
            completion_text = self.processing_class.decode(comp_ids, skip_special_tokens=False)
            completion_texts.append(completion_text)

        return new_input_ids, new_attention_mask, new_labels, prompts_text_with_special, completion_texts

    def _generate_teacher_reasoning_vllm(
        self, teacher_reasoning_prompts, teacher_reasoning_attention_mask=None
    ):
        """Generate teacher's reasoning using vLLM."""
        import time

        device = self.accelerator.device

        # Decode prompts for vLLM
        prompts_text = self.processing_class.batch_decode(
            teacher_reasoning_prompts,
            skip_special_tokens=True,
        )
        if self.processing_class.pad_token:
            prompts_text = [p.replace(self.processing_class.pad_token, "") for p in prompts_text]

        max_reasoning_length = self.reasoning_generation_config.max_new_tokens
        temperature = self.reasoning_generation_config.temperature
        top_k = (
            self.reasoning_generation_config.top_k
            if self.reasoning_generation_config.top_k and self.reasoning_generation_config.top_k > 0
            else -1
        )
        top_p = self.args.top_p if hasattr(self.args, "top_p") else 1.0

        start_time = time.time()

        if self.vllm_mode == "server":
            all_prompts_text = gather_object(prompts_text)
            if self.accelerator.is_main_process:
                completion_ids = self.vllm_client.generate(
                    prompts=all_prompts_text,
                    n=1,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    max_tokens=max_reasoning_length,
                )
            else:
                completion_ids = [None] * len(all_prompts_text)
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts_text),
                (self.accelerator.process_index + 1) * len(prompts_text),
            )
            completion_ids = completion_ids[process_slice]

        elif self.vllm_mode == "colocate":
            sampling_params = SamplingParams(
                n=1,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_reasoning_length,
            )

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                orig_size = len(prompts_text)
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(gathered_prompts, prompts_text, group=self.vllm_tp_group)
                all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
            else:
                all_prompts_text = prompts_text

            all_outputs = self.vllm_engine.generate(
                all_prompts_text, sampling_params=sampling_params, use_tqdm=False
            )
            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                local_rank_in_group = torch.distributed.get_rank(group=self.vllm_tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                completion_ids = completion_ids[tp_slice]

            if self.vllm_enable_sleep_mode:
                self.vllm_engine.sleep(level=2)

        elapsed_time = time.time() - start_time
        total_tokens = sum(len(ids) for ids in completion_ids)
        num_prompts = len(completion_ids)
        print(
            f"vLLM teacher reasoning generation done - elapsed: {elapsed_time:.2f}s, prompts: {num_prompts}, tokens: {total_tokens}, speed: {total_tokens/elapsed_time:.1f} tok/s"
        )

        # Combine prompt + completion
        prompt_tokenized = self.processing_class(
            prompts_text,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokenized.input_ids

        completion_ids_tensors = [torch.tensor(ids, device=device) for ids in completion_ids]
        padded_completions = pad(
            completion_ids_tensors, padding_value=self.processing_class.pad_token_id, padding_side="right"
        )

        reasoning_ids = torch.cat([prompt_ids, padded_completions], dim=1)

        return reasoning_ids

    def _sync_fsdp_params_to_vllm(self, module: nn.Module, prefix: str = "", visited=None):
        """Memory-efficient post-order traversal of FSDP modules to extract full parameters and sync with student vLLM."""
        if visited is None:
            visited = set()

        for child_name, child_module in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            # recurse into the child
            self._sync_fsdp_params_to_vllm(child_module, prefix=child_prefix, visited=visited)

        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=False, writeback=False):
                for param_name, param in module.named_parameters():
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    for extra in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module."):
                        full_name = full_name.replace(extra, "")

                    if full_name in visited:
                        continue  # skip FSDP subtrees already traversed
                    visited.add(full_name)

                    if self.vllm_mode == "server" and self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(full_name, param.data)
                    elif self.vllm_mode == "colocate":
                        llm_model = (
                            self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                        )
                        llm_model.load_weights([(full_name, param.data)])

    def _move_model_to_vllm(self):
        """Synchronize student model weights to vLLM engine."""
        # For DeepSpeed ZeRO-3 and FSDP, we need to gather all parameters before operations
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed

            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext

        if self.vllm_mode == "colocate" and self.vllm_enable_sleep_mode:
            empty_cache()
            self.vllm_engine.wake_up(tags=["weights"])

        if is_peft_model(self.model):
            # With PEFT and FSDP/DeepSpeed ZeRO Stage 3, we must gather the full model at once before merging, as
            # merging adapters in a sharded manner is not supported.
            with gather_if_zero3(list(self.model.parameters())):
                self.model.merge_adapter()

                # Update vLLM weights while parameters are gathered
                if self.is_fsdp_enabled:  # note if using FSDP, gather_if_zero3 is nullcontext
                    # Update vLLM weights while parameters are gathered
                    # For PEFT with FSDP we need to use the memory efficient post-order traversal
                    self._sync_fsdp_params_to_vllm(self.model)
                else:
                    # DeepSpeed ZeRO-3 with PEFT
                    for name, param in self.model.named_parameters():
                        # When using PEFT, we need to recover the original parameter name and discard some parameters
                        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                        if self.model.prefix in name:
                            continue
                        # When module to save, remove its prefix and discard the original module
                        if "original_module" in name:
                            continue
                        name = name.replace("modules_to_save.default.", "")

                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = (
                                self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                            )
                            llm_model.load_weights([(name, param.data)])
                # Unmerge adapters while parameters are still gathered
                self.model.unmerge_adapter()
                # Parameters will automatically be repartitioned when exiting the context
        else:
            # For non-PEFT models, simply gather (if needed) and update each parameter individually.
            if self.is_fsdp_enabled:
                # use memory-efficient post-order traversal for FSDP
                self._sync_fsdp_params_to_vllm(self.model)
            else:
                # For DeepSpeed ZeRO-3, gather each parameter individually like GRPO trainer
                for name, param in self.model.named_parameters():
                    with gather_if_zero3([param]):
                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = (
                                self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                            )
                            llm_model.load_weights([(name, param.data)])

        # Reset cache on vLLM
        if self.vllm_mode == "server" and self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
        elif self.vllm_mode == "colocate":
            self.vllm_engine.reset_prefix_cache()

    def _wake_vllm_if_needed(self):
        if self.vllm_mode == "colocate" and self.vllm_enable_sleep_mode:
            empty_cache()
            self.vllm_engine.wake_up(tags=["kv_cache"])

    def _save_generation_outputs(self, step: int):
        """Save generation outputs to disk."""
        if not self.accelerator.is_main_process:
            return

        if len(self._generation_outputs_buffer) == 0:
            return

        import json
        from pathlib import Path

        # Create generations directory in output_dir
        generations_dir = Path(self.args.output_dir) / "generations"
        generations_dir.mkdir(parents=True, exist_ok=True)

        # Save to JSON file
        output_file = generations_dir / f"generations_step_{step}.json"

        output_data = {
            "step": step,
            "num_samples": len(self._generation_outputs_buffer),
            "generations": self._generation_outputs_buffer,
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"\n{'='*80}")
        print(f"Saved {len(self._generation_outputs_buffer)} generation outputs to:")
        print(f"  {output_file}")
        print(f"{'='*80}\n")

        # Clear buffer after saving
        self._generation_outputs_buffer.clear()

    @profiling_decorator
    def training_step(
        self, model: nn.Module, inputs: dict[str, torch.Tensor | Any], num_items_in_batch: int | None = None
    ) -> torch.Tensor:
        """
        Perform a training step with self-distillation.

        If reason_first=True:
        1. Generate teacher's reasoning about the solution
        2. Append reasoning to teacher prompt
        3. Generate completions from student prompts
        4. Compute JSD loss

        Otherwise:
        1. Generate completions from student prompts
        2. Construct full sequences for both student and teacher with the generation
        3. Compute JSD loss on the generation tokens
        """
        on_policy = True
        inputs["apply_reference_noise"] = self._sample_reference_noise()

        # === REASONING PHASE (if enabled) ===
        if self.reason_first:
            print(f"\n{'='*80}")
            print("REASONING PHASE: Teacher analyzing solution...")
            print(f"{'='*80}\n")

            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                # Generate teacher's reasoning
                teacher_reasoning_ids = self.generate_teacher_reasoning(
                    unwrapped_model,
                    inputs["teacher_reasoning_prompts"],
                    inputs.get("teacher_reasoning_attention_mask"),
                    inputs.get("teacher_reference_mask"),
                    inputs["apply_reference_noise"],
                )

                # Decode reasoning
                reasoning_prompt_len = inputs["teacher_reasoning_prompt_length"]
                reasoning_completions = teacher_reasoning_ids[:, reasoning_prompt_len:]
                reasoning_texts = self.processing_class.batch_decode(
                    reasoning_completions, skip_special_tokens=True
                )

                # Occasionally print reasoning
                if random.random() < 0.01:
                    print(f"\n{'='*80}")
                    print(f"TEACHER REASONING SAMPLE (Step {self.state.global_step}):")
                    print(f"{'='*80}")
                    sample_idx = random.randint(0, len(reasoning_texts) - 1)
                    print(f"\n{'='*80}")
                    # Decode the prompt from token IDs to text
                    sample_prompt = self.processing_class.decode(
                        inputs["teacher_reasoning_prompts"][sample_idx], skip_special_tokens=False
                    )
                    print(f"PROMPT:\n{sample_prompt}")
                    print(f"\nReasoning:\n{reasoning_texts[sample_idx]}")
                    print(f"{'='*80}\n")

                # Update teacher prompts with reasoning
                # Construct: [teacher_reasoning_prompt][reasoning][transition_to_teaching]
                teacher_prompts_with_reasoning = torch.cat(
                    [
                        inputs["teacher_reasoning_prompts"],
                        reasoning_completions,
                        inputs["teacher_transition_tokens"],
                    ],
                    dim=1,
                )

                # Update inputs with new teacher prompts
                inputs["teacher_prompts"] = teacher_prompts_with_reasoning
                teacher_attention_mask = torch.ones_like(teacher_prompts_with_reasoning)
                if self.processing_class.pad_token_id is not None:
                    teacher_attention_mask[
                        teacher_prompts_with_reasoning == self.processing_class.pad_token_id
                    ] = 0
                inputs["teacher_prompt_attention_mask"] = teacher_attention_mask
                inputs["teacher_prompt_length"] = teacher_prompts_with_reasoning.shape[1]

        # === GENERATION PHASE ===
        if self.use_vllm:
            self._wake_vllm_if_needed()
            result = self._generate_on_policy_outputs_vllm(
                inputs, self.generation_config, self.processing_class.pad_token_id
            )
            generated_ids, generated_attention_mask, _, prompt_texts, completion_texts = result
        else:
            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                result = self.generate_on_policy_outputs(
                    unwrapped_model, inputs, self.generation_config, self.processing_class.pad_token_id
                )
                generated_ids, generated_attention_mask, _ = result
                # Decode for logging
                prompt_texts = self.processing_class.batch_decode(
                    inputs["student_prompts"], skip_special_tokens=False
                )
                student_prompt_len = inputs["student_prompt_length"]
                completion_ids = generated_ids[:, student_prompt_len:]
                completion_texts = self.processing_class.batch_decode(
                    completion_ids, skip_special_tokens=False
                )

        # Get batch-level student prompt length
        student_prompt_len = inputs["student_prompt_length"]

        # Extract generation part (same slice for all examples since prompts are padded)
        generation_ids = generated_ids[:, student_prompt_len:]

        # Construct student full sequence: [student_prompt][generation]
        inputs["student_input_ids"] = generated_ids
        inputs["student_attention_mask"] = generated_attention_mask

        # Construct teacher full sequence: [teacher_prompt][generation]
        teacher_prompts = inputs["teacher_prompts"]
        teacher_full_ids = torch.cat([teacher_prompts, generation_ids], dim=1)

        # Create attention mask for teacher (left-padded prompt + right-padded completion)
        teacher_completion_attention_mask = torch.ones_like(generation_ids)
        if self.processing_class.pad_token_id is not None:
            teacher_completion_attention_mask[generation_ids == self.processing_class.pad_token_id] = 0
        if "teacher_prompt_attention_mask" in inputs:
            teacher_attention_mask = torch.cat(
                [inputs["teacher_prompt_attention_mask"], teacher_completion_attention_mask], dim=1
            )
        else:
            teacher_attention_mask = torch.ones_like(teacher_full_ids)
            if self.processing_class.pad_token_id is not None:
                teacher_attention_mask[teacher_full_ids == self.processing_class.pad_token_id] = 0

        inputs["teacher_input_ids"] = teacher_full_ids
        inputs["teacher_attention_mask"] = teacher_attention_mask

        # Create labels for generation tokens: mask the entire left-padded prompt slice
        labels = generated_ids.clone()
        labels[:, :student_prompt_len] = -100

        pad_token_id = self.processing_class.pad_token_id
        eos_token_id = self.processing_class.eos_token_id
        if pad_token_id is not None:
            if eos_token_id is not None and pad_token_id == eos_token_id:
                # Qwen-style tokenizers often use the same id for padding and end-of-message.
                # Keep the first generated EOS token as a learnable stop target, and mask
                # only later EOS/pad tokens.
                for i in range(labels.shape[0]):
                    eos_positions = (labels[i, student_prompt_len:] == eos_token_id).nonzero(as_tuple=False)
                    if eos_positions.numel() == 0:
                        continue
                    first_eos = student_prompt_len + eos_positions[0].item()
                    labels[i, first_eos + 1 :] = -100
            else:
                labels[labels == pad_token_id] = -100

        inputs["labels"] = labels

        # Log prompt and completion texts
        gathered_completions = gather_object(completion_texts)
        self._textual_logs["prompt"].extend(gather_object(prompt_texts))
        self._textual_logs["completion"].extend(gathered_completions)

        for key, value in _compute_reasoning_cue_metrics(gathered_completions).items():
            self._metrics["train"][key].append(value)

        # Collect generation outputs for saving
        for prompt, completion in zip(prompt_texts, completion_texts):
            self._generation_outputs_buffer.append(
                {"step": self.state.global_step, "prompt": prompt, "completion": completion}
            )

        # Occasionally print student's generation with 1% probability
        if random.random() < 0.01:
            print(f"\n{'='*80}")
            print(f"STUDENT GENERATION SAMPLE (Step {self.state.global_step}):")
            print(f"{'='*80}")
            sample_idx = random.randint(0, len(prompt_texts) - 1)
            print(f"\nPrompt:\n{prompt_texts[sample_idx]}")
            print(f"\nCompletion:\n{completion_texts[sample_idx]}")
            print(f"{'='*80}\n")

        loss = super().training_step(model, inputs, num_items_in_batch)

        # Save generation outputs every N steps
        if (
            self.state.global_step > 0
            and self.state.global_step % self._generation_save_frequency == 0
            and self.accelerator.sync_gradients
        ):
            self._save_generation_outputs(self.state.global_step)

        loss_scalar = float(loss.detach())
        ga = max(1, int(self.args.gradient_accumulation_steps))
        step_equiv = 1.0 / ga

        if on_policy:
            self._on_policy_loss_total += loss_scalar
            self._on_policy_step_equiv += step_equiv
        else:
            self._off_policy_loss_total += loss_scalar
            self._off_policy_step_equiv += step_equiv
        return loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {
            key: sum(val) / len(val) for key, val in self._metrics[mode].items()
        }  # average the metrics

        if mode == "train":
            device = self.accelerator.device if hasattr(self.accelerator, "device") else torch.device("cpu")
            # Track on/off-policy loss statistics
            vec = torch.tensor(
                [
                    self._on_policy_loss_total,
                    self._off_policy_loss_total,
                    self._on_policy_step_equiv,
                    self._off_policy_step_equiv,
                ],
                dtype=torch.float64,
                device=device,
            )

            # Sum across processes so we mirror Trainer's distributed reduction
            if (
                getattr(self.accelerator, "distributed_type", DistributedType.NO) != DistributedType.NO
                and dist.is_available()
                and dist.is_initialized()
            ):
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)

            (
                on_sum,
                off_sum,
                on_eq,
                off_eq,
            ) = vec.tolist()

            # Compute category averages over the *same window* as Trainer's logs
            # (avoid div-by-zero if, e.g., no on-policy steps in the window)
            if on_eq > 0:
                logs["on_policy_loss"] = round(on_sum / on_eq, 4)
            if off_eq > 0:
                logs["off_policy_loss"] = round(off_sum / off_eq, 4)

            # Reset window accumulators after logging (just like Trainer resets its window)
            self._on_policy_loss_total = self._off_policy_loss_total = 0.0
            self._on_policy_step_equiv = self._off_policy_step_equiv = 0.0

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)
        self._metrics[mode].clear()

        if (
            self.accelerator.is_main_process
            and self.log_completions
            and ((self.state.global_step % self.log_completion_steps) == 0)
        ):

            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                import pandas as pd

                table = {
                    "step": [str(self.state.global_step)] * len(self._textual_logs["prompt"]),
                    "prompt": self._textual_logs["prompt"],
                    "completion": self._textual_logs["completion"],
                }
                df = pd.DataFrame(table)
                if self.wandb_log_unique_prompts:
                    df = df.drop_duplicates(subset=["prompt"])
                if self.num_completions_to_print and len(df) > 0:
                    df = df.sample(n=self.num_completions_to_print, random_state=42)
                wandb.log({"completions": wandb.Table(dataframe=df)})
