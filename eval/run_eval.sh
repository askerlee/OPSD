#!/bin/bash
set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-1.7B}"
EXP_DIR="${EXP_DIR:-$SCRIPT_DIR/../output/qwen31b_gen1024_fixteacher_temp11_forwardbeta0_clip005}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
VAL_N="${VAL_N:-12}"

evaluate() {
    if [[ -n "${NUM_SAMPLES:-}" ]]; then
        set -- --num_samples "$NUM_SAMPLES" "$@"
    fi
    NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" python "$SCRIPT_DIR/evaluate_math.py" \
        --base_model "$BASE_MODEL" \
        --dataset aime24 \
        --val_n "$VAL_N" \
        --temperature 1.0 \
        --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
        "$@"
}

if [[ "${BASELINE_ONLY:-0}" == "1" ]]; then
    evaluate
    exit 0
fi

if (( $# == 0 )); then
    set -- 25 50 75 100
fi

if [[ "${SKIP_BASELINE:-0}" != "1" ]]; then
    evaluate
fi
for step in "$@"; do
    checkpoint="$EXP_DIR/checkpoint-$step"
    if [[ ! -f "$checkpoint/adapter_config.json" ]] ||
       [[ ! -f "$checkpoint/adapter_model.safetensors" && ! -f "$checkpoint/adapter_model.bin" ]]; then
        printf 'Skipping checkpoint without a complete LoRA adapter: %s\n' "$checkpoint" >&2
        continue
    fi
    evaluate --checkpoint_dir "$checkpoint"
done
