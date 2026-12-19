#!/usr/bin/env python3
"""Create a difficulty-focused subset: 2/3 longest by generated_token_count + 1/3 random from medium tier."""

import argparse
import json
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter OPSD JSONL dataset into a hard + medium random mix.")
    parser.add_argument("--input", type=str, default="data/openthoughts_math_30k_q4b_meta.jsonl")
    parser.add_argument("--output", type=str, default="data/openthoughts_math_10k_hardmix_q4b_meta.jsonl")
    parser.add_argument("--num_examples", type=int, default=10000)
    parser.add_argument("--hard_fraction", type=float, default=2.0 / 3.0)
    parser.add_argument("--drop_bottom_pct", type=float, default=0.25, help="Exclude bottom fraction from random pool.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    rows.sort(key=lambda r: int(r.get("generated_token_count") or len(r.get("solution", ""))), reverse=True)
    n_total = len(rows)
    n_target = min(args.num_examples, n_total)
    n_hard = int(round(n_target * args.hard_fraction))
    n_rand = n_target - n_hard

    hard_slice = rows[:n_hard]
    drop_cut = int(n_total * (1.0 - args.drop_bottom_pct))
    med_pool = rows[n_hard:max(n_hard, drop_cut)]
    if len(med_pool) < n_rand:
        med_pool = rows[n_hard:]

    rng = random.Random(args.seed)
    rand_slice = rng.sample(med_pool, n_rand)

    combined = hard_slice + rand_slice
    rng.shuffle(combined)

    with out_path.open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    hard_toks = [int(r["generated_token_count"]) for r in hard_slice]
    rand_toks = [int(r["generated_token_count"]) for r in rand_slice]
    print(f"Wrote {len(combined)} rows to {out_path}")
    print(f"  Hard slice  ({len(hard_slice)}): generated_token_count in [{min(hard_toks)}, {max(hard_toks)}]")
    print(f"  Medium rand ({len(rand_slice)}): generated_token_count in [{min(rand_toks)}, {max(rand_toks)}]")


if __name__ == "__main__":
    main()
