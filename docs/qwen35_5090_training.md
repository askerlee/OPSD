# Qwen3.5 2B OPSD LoRA Training (4x RTX 5090)

[Chinese version](qwen35_5090_training_cn.md)

The [Qwen3.5 launcher](../scripts/run_opsd_qwen35_2b_5090.sh) is configured for four RTX 5090 GPUs. It uses DeepSpeed ZeRO-2 and LoRA, with thinking disabled for both student rollouts and teacher scoring by default.

## Quick Start

Run these Bash examples from the repository root. Activate your training environment and set the paths for your dataset, model, and outputs. Replace the example paths with paths on your machine.

```bash
source .venv/bin/activate
export OPSD_DATASET=/DATA_A/data/hyh/Qwen3.5/qwen3.5_segment_summary_2B_0309/train/train_0115_whole.jsonl
export MODEL_DIR=/DATA_A/models/Qwen3.5-2B
export OUTPUT_DIR=/DATA_B/hyh/opsd_outputs
```

Start with a one-step smoke test to verify model and dataset loading, generation, and backpropagation:

```bash
WANDB_MODE=offline MAX_STEPS=1 bash scripts/run_opsd_qwen35_2b_5090.sh
```

After authenticating with W&B, run a 50-step test to check online logging and checkpoint saves:

```bash
WANDB_MODE=online \
WANDB_PROJECT=OPSD \
WANDB_RUN_NAME=qwen35_2b_opsd_lora_50step \
MAX_STEPS=50 \
SAVE_STEPS=50 \
LOGGING_STEPS=5 \
bash scripts/run_opsd_qwen35_2b_5090.sh
```

If the short run is stable, train for one epoch:

```bash
WANDB_MODE=online \
WANDB_PROJECT=OPSD \
RUN_CONFIG=qwen35_2b_opsd_lora_1epoch \
NUM_TRAIN_EPOCHS=1 \
SAVE_STEPS=500 \
LOGGING_STEPS=10 \
bash scripts/run_opsd_qwen35_2b_5090.sh
```

## W&B Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `WANDB_API_KEY` | Unset | When set, the launcher runs `wandb login --relogin`. Do not put a real key in source code or commit it to Git. |
| `WANDB_MODE` | `online` if `WANDB_API_KEY` is set; otherwise `offline` | Use `online` to sync runs, `offline` to keep logs local, or `disabled` to turn off W&B. |
| `WANDB_PROJECT` | `OPSD` | W&B project name. |
| `WANDB_RUN_NAME` | Unset | Optional alias used when `RUN_CONFIG` is not set. |
| `WANDB_ENTITY` | Unset | Optional W&B user or team. |
| `REPORT_TO` | `wandb`, or `none` when `WANDB_MODE=disabled` | Hugging Face Trainer logging backend. |

To supply an API key without echoing it or putting it directly in a command, run this in Bash and enter the key at the prompt:

```bash
read -r -s -p 'W&B API key: ' WANDB_API_KEY
printf '\n'
export WANDB_API_KEY
```

`LOGGING_STEPS=10` logs metrics every 10 optimizer steps. Metrics include `loss`, `on_policy_loss`, `opsd_loss`, `sft_loss`, `mixed_loss`, `grad_norm`, `learning_rate`, and `epoch`, plus final metrics such as `train_loss`, `train_runtime`, and `train_steps_per_second`.

If a run stays offline because `WANDB_MODE=offline` was exported earlier, run `unset WANDB_MODE` to restore automatic mode selection or set `WANDB_MODE=online` explicitly.

## Training Parameters

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_DIR` | `/Users/hyh/Desktop/Qwen3.5_2B` | Local Qwen3.5 base model path. Set this to your server's model directory. |
| `OPSD_DATASET` | `siyanzhao/Openthoughts_math_30k_opsd` | Hugging Face dataset name or a local `.json`, `.jsonl`, or `.csv` file. |
| `OUTPUT_DIR` | `./outputs/opsd_qwen35_2b_5090` | Output root. The launcher appends a `RUN_CONFIG` subdirectory. |
| `RUN_CONFIG` | `qwen35_2b_5090_lora_nonthink_topk256` | Run name, checkpoint directory name, and part of the W&B run name. |
| `NUM_PROCESSES` | `4` | Number of GPU processes. Keep this at `4` for the four-GPU setup. |
| `PER_DEVICE_BATCH_SIZE` | `1` | Micro-batch size per GPU. |
| `GRAD_ACCUM_STEPS` | `8` | Gradient accumulation steps. Effective batch size is `PER_DEVICE_BATCH_SIZE * GRAD_ACCUM_STEPS * NUM_PROCESSES`, or `32` by default. |
| `GRADIENT_CHECKPOINTING` | `True` | Set to `False` for potentially faster training when GPU memory allows. |
| `NUM_TRAIN_EPOCHS` | `30` | Number of epochs when `MAX_STEPS` is unset. Start with one epoch for a large dataset. |
| `MAX_STEPS` | Unset | Optimizer-step limit. Overrides epoch-based stopping when set. |
| `SAVE_STEPS` | `25` | Checkpoint interval. Consider `500` or more for long runs to limit disk usage. |
| `LOGGING_STEPS` | `2` | Metric logging interval in optimizer steps. |
| `LEARNING_RATE` | `5e-6` | LoRA learning rate. |
| `LORA_R` | `16` | LoRA rank. The smaller rank is intended to limit overfitting and style drift on summaries. |
| `LORA_ALPHA` | `32` | LoRA alpha. The default keeps `alpha/r = 2`, matching the previous `r=64`, `alpha=128` setup. |
| `MAX_LENGTH` | `8192` | Maximum prompt/context length used by the collator. |
| `MAX_COMPLETION_LENGTH` | `1024` | Maximum number of new tokens in a student rollout. |
| `TEMPERATURE` | `1.0` | Rollout sampling temperature. Try `0.5` for short summaries. |
| `TOP_P` | `1.0` | Nucleus sampling threshold. Try `0.8` for short summaries. |
| `TOP_K` | `20` | Rollout top-k sampling. Try `10` for short summaries. |
| `PRESENCE_PENALTY` | `2.0` | Presence penalty on the vLLM path, not the standard PyTorch rollout path. Set to `0` for short summaries to avoid encouraging longer outputs if you switch to vLLM. |
| `OPSD_LOSS_WEIGHT` | `1.0` | Weight of the distillation loss on student rollouts, scored by the teacher with reference context. |
| `SFT_LOSS_WEIGHT` | `1.0` | Weight of the supervised loss on `input -> output + EOS`. Set to `0` for pure OPSD. |
| `TEACHER_GUIDANCE_MODE` | `quality` | `exact` favors matching the reference wording. `quality` uses the reference for meaning and coverage while allowing faithful, concise rewrites. |
| `TEACHER_DRAFT_FIELD` | Unset | Optional draft field visible only to the teacher. Set to `sft_draft` to give the teacher a baseline for style, format, and common errors. |
| `TEACHER_REFERENCE_NOISE` | `False` | Adds zero-mean Gaussian noise only to the teacher's reference-answer token embeddings: `output` for summaries or `solution` for math. Student inputs and draft embeddings are unchanged. Requires a fast tokenizer. With `REASON_FIRST=True`, use Transformers rather than vLLM. |
| `TEACHER_REFERENCE_NOISE_STD` | `0.1` | Gaussian noise std per component as a fraction of each reference token's embedding RMS. `0.1` means 10%; `0` disables noise. |
| `REFERENCE_NOISE_ON_PROB` | `1.0` | Probability per training microbatch of applying reference noise when `TEACHER_REFERENCE_NOISE=True`. Accepts `0` (never) through `1` (always). CLI: `--reference-noise-on-prob`. |
| `CORRECTOR_MODE` | `False` | Trains the student to revise `input + sft_draft` into `output`. |
| `DRAFT_FIELD` | `sft_draft` | Dataset column containing the draft in corrector mode. |
| `TOP_K_LOSS` | `256` | Limits distillation loss to the teacher's top-k tokens to reduce compute and memory use. |
| `JSD_TOKEN_CLIP` | `1e-6` | Per-token JSD clipping for training stability. |

## Thinking Settings

| Variable | Default | Description |
| --- | --- | --- |
| `STUDENT_THINKING` | `False` | Enables thinking in student rollouts when set to `True`. |
| `TEACHER_THINKING` | `False` | Enables Qwen thinking mode in the teacher scoring prompt when set to `True`. |
| `CLOSE_TEACHER_THINKING_BEFORE_SCORING` | `False` | Closes the teacher's thinking block with `</think>` before scoring student tokens. Leave off for a non-thinking teacher. |
| `REASON_FIRST` | `False` | Makes the teacher generate a separate reasoning passage before scoring when enabled. Leave off for short summaries to avoid distilling the teacher's analysis style. |
| `REAPPLY_CHAT_TEMPLATE_TO_INPUT` | `True` | Parses ChatML in `input` and renders it with the current Qwen3.5 tokenizer's chat template. |

Start with the default non-thinking setup for short summaries. For an ablation with `TEACHER_THINKING=True`, set `CLOSE_TEACHER_THINKING_BEFORE_SCORING=True` and keep `REASON_FIRST=False`.

## Dataset Format

The launcher supports SFT-style JSONL records:

```json
{"input": "<|im_start|>user\n...\n<|im_end|><|im_start|>assistant\n", "output": "..."}
```

By default the student sees `input`. The reference `output` is used in two ways:

- **SFT:** Trains directly on `output + EOS`, masking the prompt and padding out of the loss.
- **OPSD:** Gives `output` privately to the teacher, which scores tokens from the student's own rollout.

With `TEACHER_GUIDANCE_MODE=quality`, matching the reference word for word is not required. For short summaries:

- Preserve names, numbers, timing, places, causal relationships, contrasts, tone, and uncertainty. Do not add unsupported claims, explanations, examples, or advice.
- Match the task. Keep short answers direct; don't turn a phrase such as `You sure?` into an explanation of what it means.
- Stay near the reference length. For a long transcript, synthesize the main thread without expanding the answer unnecessarily.
- Keep good reference wording when it works. Do not rephrase for its own sake.
- Output only the final summary, without labels such as `Summary:` or `Final Answer:`, explanations, clarification questions, or thinking text. Emit EOS immediately afterward.

Set `TEACHER_GUIDANCE_MODE=exact` to reproduce the stricter reference-matching setup.

### Teacher-Only SFT Draft

Set `CORRECTOR_MODE=False` and `TEACHER_DRAFT_FIELD=sft_draft` to give the teacher an SFT draft without exposing it to the student. Each record needs all three fields:

```json
{
  "input": "<|im_start|>user\nPlease briefly summarize ...<|im_end|><|im_start|>assistant\n",
  "sft_draft": "SFT model's current summary draft.",
  "output": "Reference or better corrected summary."
}
```

The student generates a summary from `input` alone. The teacher uses `sft_draft` as a baseline for style, format, and concision, and `output` as the factual reference when scoring the student rollout. At inference time the student still maps `input -> final summary`, so this mode works for single-pass deployment.

### SFT Draft Corrector

Set `CORRECTOR_MODE=True` and `DRAFT_FIELD=sft_draft` to train a separate corrector using the same three fields. The student sees both the original request and the draft, with an instruction to revise only when necessary. The teacher also sees the private `output` reference. With quality guidance, leave good drafts alone and correct factual errors, faulty logic, unclear references, omissions, redundancy, or awkward wording.

Use this mode for two-stage inference:

1. SFT adapter: `input -> sft_draft`.
2. OPSD corrector adapter: `input + sft_draft -> corrected_summary`.

Do not use corrector mode for single-pass deployment that has no draft input. If your dataset uses different column names, override them:

```bash
INPUT_FIELD=prompt OUTPUT_FIELD=response bash scripts/run_opsd_qwen35_2b_5090.sh
```

## Recommended Training Sequence

1. Run `MAX_STEPS=1` to verify loading, generation, and backpropagation.
2. Run `MAX_STEPS=50` to verify logging, throughput, loss, and checkpoint saves.
3. Train with `NUM_TRAIN_EPOCHS=1`.
4. Inspect checkpoint predictions and disk usage before increasing the training budget.

The example dataset has 106,919 samples. With an effective batch size of 32, one epoch is approximately 3,342 optimizer steps.

## Performance Tuning

The [ZeRO-2 configuration](../accelerate_5090_zero2.yaml) sets `offload_optimizer_device: none`, so optimizer states are not offloaded to the CPU. If GPU memory usage is low, try the following changes one at a time. Test each for 50 steps and compare throughput, loss, gradient norm, and memory usage.

First increase the per-GPU micro-batch and reduce accumulation to keep the effective batch size at 32:

```bash
PER_DEVICE_BATCH_SIZE=2 GRAD_ACCUM_STEPS=4 \
MAX_STEPS=50 SAVE_STEPS=50 LOGGING_STEPS=5 \
RUN_CONFIG=qwen35_2b_opsd_lora_bs2_ga4_test \
bash scripts/run_opsd_qwen35_2b_5090.sh
```

If there is still headroom, try a micro-batch of 4:

```bash
PER_DEVICE_BATCH_SIZE=4 GRAD_ACCUM_STEPS=2 \
MAX_STEPS=50 SAVE_STEPS=50 LOGGING_STEPS=5 \
RUN_CONFIG=qwen35_2b_opsd_lora_bs4_ga2_test \
bash scripts/run_opsd_qwen35_2b_5090.sh
```

If GPU memory still allows it, disable gradient checkpointing:

```bash
GRADIENT_CHECKPOINTING=False \
PER_DEVICE_BATCH_SIZE=4 GRAD_ACCUM_STEPS=2 \
MAX_STEPS=50 SAVE_STEPS=50 LOGGING_STEPS=5 \
RUN_CONFIG=qwen35_2b_opsd_lora_bs4_ga2_no_ckpt_test \
bash scripts/run_opsd_qwen35_2b_5090.sh
```

If the task does not need 1,024-token completions, try `MAX_COMPLETION_LENGTH=512` with the second configuration. OPSD generates a rollout before computing the training loss, so shorter rollouts can improve throughput. For short summaries, start with a tighter rollout and sampling budget:

```bash
MAX_COMPLETION_LENGTH=64 \
TEMPERATURE=0.5 TOP_P=0.8 TOP_K=10 PRESENCE_PENALTY=0 \
OPSD_LOSS_WEIGHT=1.0 SFT_LOSS_WEIGHT=0.3 \
TEACHER_GUIDANCE_MODE=quality \
LORA_R=16 LORA_ALPHA=32 \
STUDENT_THINKING=False TEACHER_THINKING=False \
CLOSE_TEACHER_THINKING_BEFORE_SCORING=False REASON_FIRST=False \
RUN_CONFIG=summary_segment_quality_teacher_r16_len64_v1 \
bash scripts/run_opsd_qwen35_2b_5090.sh
```

Avoid increasing both micro-batch size and accumulation at the same time unless you intend to change the effective batch size. For example, a micro-batch of 4 with 8 accumulation steps across four GPUs yields a batch of 128 and may require retuning the learning rate.

## Checkpoints and Inference

Checkpoints are saved under `$OUTPUT_DIR/<RUN_CONFIG>/`. Use the base model and LoRA adapter for native PyTorch inference:

```bash
python scripts/generate_qwen35_torch.py \
  --model "$MODEL_DIR" \
  --adapter "$OUTPUT_DIR/qwen35_2b_opsd_lora_1epoch/checkpoint-500" \
  --enable_thinking False \
  --max_new_tokens 256 \
  --prompt "Summarize these points into one sentence: ..."
```

To generate from a JSONL sample and print its reference alongside the prediction:

```bash
python scripts/generate_qwen35_torch.py \
  --model "$MODEL_DIR" \
  --adapter "$OUTPUT_DIR/qwen35_2b_opsd_lora_1epoch/checkpoint-500" \
  --data_file "$OPSD_DATASET" \
  --sample_index 0 \
  --enable_thinking False \
  --max_new_tokens 256
```

For a batch check, run `bash scripts/test_qwen35_summary_checkpoint.sh`. Its default checkpoint is `/DATA_B/hyh/opsd_outputs/summary_segment_0706/qwen3.5_2b_opsd_summary_segment_v1/checkpoint-500`. To evaluate a different checkpoint:

```bash
CHECKPOINT_DIR=/DATA_B/hyh/opsd_outputs/summary_segment_0706/qwen3.5_2b_opsd_summary_segment_v1/checkpoint-1000 \
NUM_SAMPLES=16 \
MAX_NEW_TOKENS=80 \
bash scripts/test_qwen35_summary_checkpoint.sh
```

To select specific samples, pass `SAMPLE_INDICES=0,10,100`. The script prints the prompt, reference, and prediction and flags unwanted output such as `<think>`, `The user wants`, `Summary:`, `Explanation:`, and `Final Answer:`.

The Qwen3.5 warning about an unavailable fast path means it falls back to the PyTorch implementation. The original smoke test completed with that fallback.