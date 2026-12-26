#!/bin/bash
set -e

eval_handoff=
if [[ "${OPSD_AUTO_EVAL:-1}" == "1" ]]; then
    eval_handoff=$(mktemp)
    trap 'rm -f -- "$eval_handoff"' EXIT
fi

NUM_PROCESSES="${NUM_PROCESSES:-}"
if [[ -z "$NUM_PROCESSES" ]]; then
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        IFS=, read -r -a _visible_gpus <<< "$CUDA_VISIBLE_DEVICES"
        NUM_PROCESSES="${#_visible_gpus[@]}"
    else
        NUM_PROCESSES=2
    fi
fi
PER_DEVICE_BS="${PER_DEVICE_BS:-4}"
EFF_BS="${EFF_BS:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-$(( EFF_BS / (NUM_PROCESSES * PER_DEVICE_BS) ))}"
if (( GRAD_ACCUM < 1 )); then
    GRAD_ACCUM=1
fi
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-accelerate.yaml}"
for _arg in "$@"; do
    if [[ "$_arg" == "--alternate_teacher_reference" || "$_arg" == "--alternate-teacher-reference" ]]; then
        if (( GRAD_ACCUM < 2 )); then
            GRAD_ACCUM=2
            if (( PER_DEVICE_BS >= 2 )); then
                PER_DEVICE_BS=$(( PER_DEVICE_BS / 2 ))
            fi
        fi
    elif [[ "$_arg" == "--use_muon" || "$_arg" == "--use-muon" ]]; then
        ACCELERATE_CONFIG="accelerate_ddp.yaml"
    fi
done

OPSD_EVAL_HANDOFF="$eval_handoff" accelerate launch \
    --config_file "$ACCELERATE_CONFIG" \
    --num_processes "$NUM_PROCESSES" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --main_process_port "${MAIN_PROCESS_PORT:-12949}" \
    opsd_train.py \
    --model_name_or_path Qwen/Qwen3-4B \
    --learning_rate 5e-6 \
    --max_grad_norm 0.1 \
    --per_device_train_batch_size "$PER_DEVICE_BS" \
    --gradient_checkpointing \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --output_dir "${OPSD_OUTPUT_DIR:-output/}" \
    --run_config qwen34b_gen1024_forkl \
    --max_steps "${OPSD_MAX_STEPS:-300}" \
    --max_completion_length 1024 \
    --save_steps 50 \
    --logging_steps 2 \
    --attn_implementation flash_attention_2 \
    --torch_dtype bfloat16 \
    --max_length 20000 \
    --beta 0 \
    --use_vllm \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization "${OPSD_VLLM_GPU_MEMORY_UTILIZATION:-0.2}" \
    --vllm_tensor_parallel_size 1 \
    --use_peft \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --temperature 1.1 \
    --top_p 0.95 \
    --top_k 20 \
    --lmbda 1 \
    --fixed_teacher \
    --wandb_project OPSD \
    "$@"

if [[ -n "$eval_handoff" ]]; then
    mapfile -t eval_info < "$eval_handoff"
    if (( ${#eval_info[@]} != 6 )); then
        printf 'Training did not report a final checkpoint for evaluation.\n' >&2
        exit 1
    fi

    SKIP_BASELINE=1 EXP_DIR="${eval_info[0]}" BASE_MODEL="${BASE_MODEL:-${eval_info[2]}}" \
        OPSD_EVAL_WANDB_PROJECT="${eval_info[3]}" OPSD_EVAL_WANDB_ENTITY="${eval_info[4]}" \
        OPSD_EVAL_WANDB_TRAIN_RUN_ID="${eval_info[5]}" \
        bash "$(dirname -- "${BASH_SOURCE[0]}")/../eval/run_eval.sh" \
        --resume-training --dataset aime24 --dataset aime25 --dataset hmmt25 --dataset amo-bench "${eval_info[1]}"

    SKIP_BASELINE=1 VAL_N="${OPSD_MINERVA_VAL_N:-4}" EXP_DIR="${eval_info[0]}" BASE_MODEL="${BASE_MODEL:-${eval_info[2]}}" \
        OPSD_EVAL_WANDB_PROJECT="${eval_info[3]}" OPSD_EVAL_WANDB_ENTITY="${eval_info[4]}" \
        OPSD_EVAL_WANDB_TRAIN_RUN_ID="${eval_info[5]}" \
        bash "$(dirname -- "${BASH_SOURCE[0]}")/../eval/run_eval.sh" \
        --resume-training --dataset minerva "${eval_info[1]}"
fi
