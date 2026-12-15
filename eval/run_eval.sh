#!/bin/bash
set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-1.7B}"
model_name="$(basename -- "$BASE_MODEL")"
model_tag="${model_name,,}"
clip_suffix=005
case "$model_tag" in
    qwen3-1.7b) model_tag=qwen31b ;;
    qwen3-4b) model_tag=qwen34b ;;
    qwen3-8b) model_tag=qwen38b; clip_suffix=006 ;;
esac
EXP_DIR="${EXP_DIR:-$SCRIPT_DIR/../output/${model_tag}_gen1024_fixteacher_temp11_forwardbeta0_clip${clip_suffix}}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
VAL_N="${VAL_N:-12}"
dataset=aime24
steps=()

while (( $# )); do
    case "$1" in
        --dataset)
            if [[ -z "${2:-}" || "$2" == -* ]]; then
                printf '%s requires a dataset name.\n' "$1" >&2
                exit 2
            fi
            dataset="$2"
            shift 2
            ;;
        --dataset=*)
            dataset="${1#*=}"
            if [[ -z "$dataset" ]]; then
                printf '%s requires a dataset name.\n' '--dataset' >&2
                exit 2
            fi
            shift
            ;;
        -*)
            printf 'Unknown option: %s\n' "$1" >&2
            exit 2
            ;;
        *)
            steps+=("$1")
            shift
            ;;
    esac
done

evaluate() {
    if [[ -n "${NUM_SAMPLES:-}" ]]; then
        set -- --num_samples "$NUM_SAMPLES" "$@"
    fi
    NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" python "$SCRIPT_DIR/evaluate_math.py" \
        --base_model "$BASE_MODEL" \
        --dataset "$dataset" \
        --val_n "$VAL_N" \
        --temperature 1.0 \
        --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
        "$@"
}

if [[ "${BASELINE_ONLY:-0}" == "1" ]]; then
    evaluate
    exit 0
fi

if (( ${#steps[@]} == 0 )); then
    steps=(25 50 75 100)
fi

if [[ "${SKIP_BASELINE:-0}" != "1" ]]; then
    evaluate
fi
for step in "${steps[@]}"; do
    checkpoint="$EXP_DIR/checkpoint-$step"
    if [[ ! -f "$checkpoint/adapter_config.json" ]] ||
       [[ ! -f "$checkpoint/adapter_model.safetensors" && ! -f "$checkpoint/adapter_model.bin" ]]; then
        printf 'Skipping checkpoint without a complete LoRA adapter: %s\n' "$checkpoint" >&2
        continue
    fi
    evaluate --checkpoint_dir "$checkpoint"
done
