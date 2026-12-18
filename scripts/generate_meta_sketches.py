#!/usr/bin/env python3
"""
Generate terse, formula-dense 3-bullet strategy sketches for math OPSD datasets using vLLM.

Usage:
    CUDA_VISIBLE_DEVICES=7 python scripts/generate_meta_sketches.py \
        --dataset siyanzhao/Openthoughts_math_30k_opsd \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --output data/openthoughts_math_30k_q4b_meta.jsonl
"""

import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

SYSTEM_PROMPT = (
    "You distill math solutions into terse, formula-dense strategy sketches. "
    "Use compact mathematical notation and equations with minimal English prose. "
    "Never reveal the final numerical or symbolic answer, and never use \\boxed{}."
)

USER_TEMPLATE = (
    "Distill the reference solution below into 3-4 ultra-terse, formula-dense bullet points "
    "capturing ONLY the key substitutions, identities, theorems, and structural equations needed "
    "to solve the problem.\n"
    "Rules:\n"
    "- Keep English prose minimal; favor symbolic equations, substitutions, and relations.\n"
    "- Omit routine arithmetic and intermediate numerical evaluations.\n"
    "- Do NOT state the final answer and do NOT write \\boxed{{}}.\n"
    "- Output ONLY the bullet points.\n\n"
    "Problem:\n{problem}\n\n"
    "Reference Solution:\n{solution}"
)

BOXED_RE = re.compile(r"\\boxed\s*\{")
FINAL_LINE_RE = re.compile(r"(?im)^.*\b(final answer|answer is|hence the answer)\b.*$")
MATH_CHAR_RE = re.compile(r"[0-9=+\-*/^_{}()\\<>|]")


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def has_leak(sketch: str, answer: str | None) -> bool:
    if not sketch.strip():
        return True
    if BOXED_RE.search(sketch):
        return True
    if FINAL_LINE_RE.search(sketch):
        return True
    # Only flag exact answer leak for multi-character non-trivial answers to avoid false positives on "0", "1", "2"
    if answer and len(answer) >= 3 and re.fullmatch(r"-?\d+(?:\.\d+)?", answer):
        if re.search(rf"(?<!\d){re.escape(answer)}(?!\d)", sketch):
            return True
    return False


def scrub_leak(sketch: str) -> str:
    sketch = FINAL_LINE_RE.sub("", sketch)
    sketch = re.sub(r"\\boxed\s*\{[^{}]*\}", "[answer]", sketch)
    lines = [line.rstrip() for line in sketch.splitlines() if line.strip()]
    return "\n".join(lines).strip()


def format_prompt(tokenizer, problem: str, solution: str, max_ref_chars: int) -> str:
    sol_trimmed = solution[:max_ref_chars] if len(solution) > max_ref_chars else solution
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(problem=problem, solution=sol_trimmed)},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate formula-dense meta-sketches via vLLM.")
    parser.add_argument("--dataset", type=str, default="siyanzhao/Openthoughts_math_30k_opsd")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--problem_field", type=str, default="problem")
    parser.add_argument("--solution_field", type=str, default="solution")
    parser.add_argument("--meta_field", type=str, default="meta_sketch")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--output", type=str, default="data/openthoughts_math_30k_q4b_meta.jsonl")
    parser.add_argument("--max_examples", type=int, default=0, help="0 means all examples.")
    parser.add_argument("--max_new_tokens", type=int, default=320)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--max_ref_chars", type=int, default=12000)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--retry_temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.dataset, split=args.split)
    if args.max_examples > 0:
        ds = ds.select(range(min(args.max_examples, len(ds))))

    # Resume support: count already-written JSONL lines
    done = 0
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            done = sum(1 for _ in f)
        print(f"Resuming from existing {out_path} ({done}/{len(ds)} examples already written).")
        if done >= len(ds):
            print("All examples already processed.")
            return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype="bfloat16",
    )

    sp_main = SamplingParams(
        temperature=args.temperature,
        top_p=0.9,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    sp_retry = SamplingParams(
        temperature=args.retry_temperature,
        top_p=0.95,
        max_tokens=args.max_new_tokens,
        seed=args.seed + 1,
    )

    total_written = done
    total_retries = 0
    total_scrubbed = 0
    math_ratios = []
    tok_lens = []

    with out_path.open("a", encoding="utf-8") as fout:
        for start in range(done, len(ds), args.batch_size):
            end = min(start + args.batch_size, len(ds))
            batch = [ds[i] for i in range(start, end)]
            prompts = [
                format_prompt(tokenizer, str(ex[args.problem_field]), str(ex[args.solution_field]), args.max_ref_chars)
                for ex in batch
            ]
            answers = [extract_boxed(str(ex[args.solution_field])) for ex in batch]

            outputs = llm.generate(prompts, sp_main)
            sketches = [o.outputs[0].text.strip() for o in outputs]

            retry_indices = [
                i for i, (sk, ans, o) in enumerate(zip(sketches, answers, outputs))
                if has_leak(sk, ans) or o.outputs[0].finish_reason == "length"
            ]
            if retry_indices:
                total_retries += len(retry_indices)
                retry_prompts = [prompts[i] for i in retry_indices]
                retry_outputs = llm.generate(retry_prompts, sp_retry)
                for local_i, ro in zip(retry_indices, retry_outputs):
                    cand = ro.outputs[0].text.strip()
                    if cand and not has_leak(cand, answers[local_i]):
                        sketches[local_i] = cand

            for ex, sk, ans in zip(batch, sketches, answers):
                if has_leak(sk, ans):
                    sk = scrub_leak(sk)
                    total_scrubbed += 1
                row = dict(ex)
                row[args.meta_field] = sk
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                if sk:
                    math_ratios.append(len(MATH_CHAR_RE.findall(sk)) / max(1, len(sk)))
                    tok_lens.append(len(tokenizer.encode(sk, add_special_tokens=False)))
            fout.flush()
            total_written = end
            mean_tok = sum(tok_lens) / max(1, len(tok_lens))
            mean_math = 100.0 * sum(math_ratios) / max(1, len(math_ratios))
            print(
                f"[{total_written}/{len(ds)}] mean_tok={mean_tok:.1f}, "
                f"math_char%={mean_math:.1f}%, retries={total_retries}, scrubbed={total_scrubbed}",
                flush=True,
            )

    print(f"Done! Saved {total_written} examples to {out_path}.")


if __name__ == "__main__":
    main()
