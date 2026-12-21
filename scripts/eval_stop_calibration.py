#!/usr/bin/env python3
"""Fast (~10s/ckpt) zero-generation checkpoint screen measuring stop calibration:
  - Δ(W/R)_corr  : wrap-up vs. re-check log-odds shift on CORRECT derivations
  - Δ(W/R)_wrong : wrap-up vs. re-check log-odds shift on WRONG derivations (blind early-stopping detector)
  - DiscGap      : Δ(W/R)_corr - Δ(W/R)_wrong (higher = better discrimination)
  - ΔNLL_corr    : mean token NLL shift on correct prefixes (drift check)

Usage:
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_stop_calibration.py output/<run1>/checkpoint-300 output/<run2>/checkpoint-300
"""

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

WRAP_WORDS = [
    "Therefore", "Thus", "So", "Hence", "Finally",
    "Therefore,", "Thus,", "So,", "Hence,", "Great", "Done", "Conclusion",
]
RECHECK_WORDS = [
    "Wait", "Alternatively", "Let", "But", "However", "Actually", "Hmm", "Hold",
    "Wait,", "Alternatively,", "But,", "However,", "Hmm,",
]


def parse_args():
    p = argparse.ArgumentParser(description="Screen OPSD/OPD LoRA checkpoints via stop-calibration metrics.")
    p.add_argument("checkpoints", nargs="+", help="LoRA checkpoint directories to evaluate.")
    p.add_argument("--base_model", type=str, default="Qwen/Qwen3-4B")
    p.add_argument(
        "--eval_files",
        nargs="+",
        default=[
            "eval_results/eval_results_aime24_Qwen3-4B_thinking_temp1.0_valn12.json",
            "eval_results/eval_results_aime25_Qwen3-4B_thinking_temp1.0_valn12.json",
        ],
        help="Baseline eval JSONs from which to extract fixed correct & wrong prefixes.",
    )
    p.add_argument("--max_tokens", type=int, default=10000, help="Skip prefixes longer than this many tokens.")
    p.add_argument("--max_per_class", type=int, default=25, help="Max correct and max wrong prefixes to score.")
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


def collect_token_ids(tok, words):
    ids = set()
    for w in words:
        for variant in (w, " " + w, "\n" + w):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
    return sorted(ids)


def extract_prefix(think_part: str, target_ans: str):
    m = re.search(rf"(?<!\d){re.escape(target_ans)}(?!\d)", think_part)
    if not m:
        return None
    nl = think_part.find("\n\n", m.end())
    if nl < 0 or nl >= len(think_part) - 20:
        return None
    return think_part[: nl + 2]


def load_prefixes(tok, eval_files, max_tokens: int, max_per_class: int):
    corr_samples, wrong_samples = [], []
    for ef in eval_files:
        path = Path(ef)
        if not path.is_file():
            continue
        data = json.load(path.open("r", encoding="utf-8"))
        for p in data["results"]:
            gt = str(p["ground_truth"]).strip()
            s_msg = f"Problem: {p['problem']}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
            s_prompt = tok.apply_chat_template(
                [{"role": "user", "content": s_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            p_ids = tok(s_prompt, add_special_tokens=False)["input_ids"]

            if len(corr_samples) < max_per_class:
                solved = [g for g in p["generations"] if g["correct"] and "</think>" in g["full_generation"]]
                solved.sort(key=lambda g: len(g["full_generation"]))
                for sg in solved:
                    pref = extract_prefix(sg["full_generation"].split("</think>", 1)[0], gt)
                    if pref is None:
                        continue
                    c_ids = tok(pref, add_special_tokens=False)["input_ids"]
                    if len(p_ids) + len(c_ids) <= max_tokens:
                        corr_samples.append((p_ids, c_ids))
                        break

            if len(wrong_samples) < max_per_class:
                failed = [
                    g for g in p["generations"]
                    if (not g["correct"]) and g["formatted"] and "</think>" in g["full_generation"]
                ]
                failed.sort(key=lambda g: len(g["full_generation"]))
                for fg in failed:
                    w_ans = str(fg["predicted_answer"]).strip()
                    if not w_ans or w_ans == gt:
                        continue
                    pref = extract_prefix(fg["full_generation"].split("</think>", 1)[0], w_ans)
                    if pref is None:
                        continue
                    w_ids = tok(pref, add_special_tokens=False)["input_ids"]
                    if len(p_ids) + len(w_ids) <= max_tokens:
                        wrong_samples.append((p_ids, w_ids))
                        break
    return corr_samples, wrong_samples


@torch.no_grad()
def score_one(model, p_ids, c_ids, stop_id, wrap_ids, recheck_ids, device):
    full_ids = torch.tensor([p_ids + c_ids], device=device, dtype=torch.long)
    out = model(input_ids=full_ids, use_cache=False)
    p_len, c_len = len(p_ids), len(c_ids)
    # Token NLL on the completion prefix
    comp_logits = out.logits[0, p_len - 1 : p_len + c_len - 1, :]
    targets = full_ids[0, p_len:]
    nll = F.cross_entropy(comp_logits.float(), targets).item()
    # Next-token distribution at t*
    last_logits = out.logits[0, p_len + c_len - 1, :].float()
    logp = F.log_softmax(last_logits, dim=-1)
    probs = logp.exp()
    pw = probs[wrap_ids].sum().item()
    pr = probs[recheck_ids].sum().item()
    log_odds = math.log(max(pw, 1e-12)) - math.log(max(pr, 1e-12))
    return logp[stop_id].item(), pw, pr, log_odds, nll


def summarize(rows, base_rows):
    n = len(rows)
    dlp = sum(r[0] - b[0] for r, b in zip(rows, base_rows)) / n
    pw = sum(r[1] for r in rows) / n
    pr = sum(r[2] for r in rows) / n
    dlo = sum(r[3] - b[3] for r, b in zip(rows, base_rows)) / n
    dnll = sum(r[4] - b[4] for r, b in zip(rows, base_rows)) / n
    return dlp, pw, pr, dlo, dnll


def main():
    args = parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    stop_id = tok.encode("</think>", add_special_tokens=False)[0]
    wrap_ids = collect_token_ids(tok, WRAP_WORDS)
    recheck_ids = collect_token_ids(tok, RECHECK_WORDS)

    corr_samples, wrong_samples = load_prefixes(tok, args.eval_files, args.max_tokens, args.max_per_class)
    print(
        f"Loaded {len(corr_samples)} CORRECT prefixes (mean {sum(len(x[1]) for x in corr_samples)/max(1,len(corr_samples)):.0f} tok) "
        f"and {len(wrong_samples)} WRONG prefixes (mean {sum(len(x[1]) for x in wrong_samples)/max(1,len(wrong_samples)):.0f} tok)."
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
    ).to(args.device).eval()

    def eval_model(m):
        c_rows = [score_one(m, p, c, stop_id, wrap_ids, recheck_ids, args.device) for p, c in corr_samples]
        w_rows = [score_one(m, p, w, stop_id, wrap_ids, recheck_ids, args.device) for p, w in wrong_samples]
        return c_rows, w_rows

    base_c, base_w = eval_model(base_model)
    records = [("Base (" + Path(args.base_model).name + ")", base_c, base_w)]

    for ckpt in args.checkpoints:
        cp = Path(ckpt)
        label = f"{cp.parent.name}/{cp.name}" if cp.name.startswith("checkpoint-") else cp.name
        peft_m = PeftModel.from_pretrained(base_model, str(cp)).eval()
        c_rows, w_rows = eval_model(peft_m)
        records.append((label, c_rows, w_rows))
        base_model = peft_m.unload()

    print(f"\nEvaluated {len(records)} models in {time.time() - t0:.1f}s.")
    print("=" * 124)
    print(
        f"{'Checkpoint':52s} | {'Δ(W/R)c':8s} | {'Δ(W/R)w':8s} | {'DiscGap':8s} | "
        f"{'Δstop_w':8s} | {'P(w)c':6s} | {'P(w)w':6s} | {'ΔNLL_c':8s}"
    )
    print("-" * 124)
    for label, c_rows, w_rows in records:
        _, pwc, _, dloc, dnllc = summarize(c_rows, base_c)
        dlpw, pww, _, dlow, _ = summarize(w_rows, base_w)
        disc = dloc - dlow
        short = label if len(label) <= 52 else "..." + label[-49:]
        print(
            f"{short:52s} | {dloc:+8.3f} | {dlow:+8.3f} | {disc:+8.3f} | "
            f"{dlpw:+8.3f} | {100*pwc:5.1f}% | {100*pww:5.1f}% | {dnllc:+8.4f}"
        )


if __name__ == "__main__":
    main()
