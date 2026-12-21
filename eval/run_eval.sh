#!/bin/bash
set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-1.7B}"
model_name="$(basename -- "$BASE_MODEL")"
model_tag="${model_name,,}"
case "$model_tag" in
    qwen3-1.7b) model_tag=qwen31b ;;
    qwen3-4b) model_tag=qwen34b ;;
    qwen3-8b) model_tag=qwen38b ;;
esac
EXP_DIR="${EXP_DIR:-$SCRIPT_DIR/../output/${model_tag}_gen1024_forkl}"
export OPSD_EVAL_WANDB_PROJECT="${OPSD_EVAL_WANDB_PROJECT:-OPSD}"
export OPSD_EVAL_WANDB_EXP_DIR="$EXP_DIR"
if [[ -z "${TENSOR_PARALLEL_SIZE:-}" ]]; then
    TENSOR_PARALLEL_SIZE=1
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        IFS=, read -r -a visible_devices <<< "$CUDA_VISIBLE_DEVICES"
        num_gpus="${#visible_devices[@]}"
        tp=1
        while (( tp * 2 <= num_gpus )); do
            tp=$(( tp * 2 ))
        done
        TENSOR_PARALLEL_SIZE="$tp"
    fi
fi
VAL_N="${VAL_N:-12}"
datasets=()
steps=()
tracking_args=(--standalone)

while (( $# )); do
    case "$1" in
        --standalone)
            tracking_args=(--standalone)
            shift
            ;;
        --resume-training)
            tracking_args=()
            shift
            ;;
        --dataset)
            if [[ -z "${2:-}" || "$2" == -* ]]; then
                printf '%s requires a dataset name.\n' "$1" >&2
                exit 2
            fi
            datasets+=("$2")
            shift 2
            ;;
        --dataset=*)
            dataset="${1#*=}"
            if [[ -z "$dataset" ]]; then
                printf '%s requires a dataset name.\n' '--dataset' >&2
                exit 2
            fi
            datasets+=("$dataset")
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
        "${tracking_args[@]}" \
        "$@"
}

if (( ${#datasets[@]} == 0 )); then
    datasets=(aime24)
fi

if (( ${#steps[@]} == 0 )); then
    steps=(25 50 75 100)
fi

for dataset in "${datasets[@]}"; do
    if [[ "${BASELINE_ONLY:-0}" == "1" || "${SKIP_BASELINE:-0}" != "1" ]]; then
        evaluate
    fi
    if [[ "${BASELINE_ONLY:-0}" == "1" ]]; then
        continue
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
done
