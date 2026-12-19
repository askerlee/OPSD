import argparse
import json
import os
import re
import sys
from contextlib import nullcontext
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_gpu_uuid import (
    enable_vllm_gpu_uuid_support,
    enable_vllm_registry_gpu_uuid_support,
    visible_devices_include_uuid,
)

enable_vllm_gpu_uuid_support()

import torch
from datasets import load_dataset
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from transformers import AutoTokenizer
from tqdm import tqdm

# Use math_verify package directly
from math_verify import parse, verify


def extract_boxed_answer(text: str) -> str:
    """
    Extract answer from \\boxed{} command in the text.
    Returns the last boxed answer found.
    """
    # Find all \boxed{...} patterns
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None

    # Find the matching closing brace
    i = idx
    num_left_braces = 0
    right_brace_idx = None

    while i < len(text):
        if text[i] == "{":
            num_left_braces += 1
        if text[i] == "}":
            num_left_braces -= 1
            if num_left_braces == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        return None

    # Extract content inside \boxed{...}
    boxed_str = text[idx : right_brace_idx + 1]

    # Remove the \boxed{ and } wrapper
    if boxed_str.startswith("\\boxed{") and boxed_str.endswith("}"):
        answer = boxed_str[7:-1]  # Remove "\boxed{" and "}"
        return answer.strip()

    return None


def grade_answer(predicted: str, ground_truth: str) -> bool:
    """
    Grade the predicted answer against ground truth using math_verify.

    Args:
        predicted: The predicted answer (already extracted from \\boxed{})
        ground_truth: The ground truth answer

    Returns:
        True if answers match, False otherwise
    """
    if predicted is None:
        return False

    try:
        # Ensure answers are wrapped in $ for latex parsing
        if not "$" in predicted:
            predicted = f"${predicted}$"
        if not "$" in ground_truth:
            ground_truth = f"${ground_truth}$"

        # Parse both answers
        pred_parsed = parse(predicted, fallback_mode="no_fallback")
        gt_parsed = parse(ground_truth, fallback_mode="no_fallback")

        # Verify equivalence
        return verify(gt_parsed, pred_parsed, timeout_seconds=5)
    except Exception as e:
        # If math_verify fails, try simple string comparison
        # Normalize by removing spaces, $, and converting to lowercase
        pred_norm = predicted.replace("$", "").replace(" ", "").lower().strip()
        gt_norm = ground_truth.replace("$", "").replace(" ", "").lower().strip()
        return pred_norm == gt_norm


def evaluation_metric_names(dataset_name):
    return f"{dataset_name}-acc", f"{dataset_name}-completed-generations"


def generate_graded_answers(
    llm, prompts, sampling_params, ground_truths, lora_request, *, dataset_name, wandb_run=None, standalone=False
):
    engine = llm.llm_engine
    val_n = sampling_params.n
    accuracy_label = "Accuracy" if val_n == 1 else f"Avg@{val_n}"
    accuracy_metric, progress_metric = evaluation_metric_names(dataset_name)
    for idx, prompt in enumerate(prompts):
        engine.add_request(str(idx), prompt, sampling_params, lora_request=lora_request)

    graded_answers = {}
    num_correct = num_completed = input_tokens = output_tokens = 0
    with tqdm(
        total=len(prompts) * val_n,
        desc="Completed generations",
        dynamic_ncols=True,
        postfix=f"{accuracy_label}: n/a",
    ) as progress:
        while engine.has_unfinished_requests():
            for output in engine.step():
                if not output.finished:
                    continue
                idx = int(output.request_id)
                generations = []
                for completion in output.outputs:
                    predicted_answer = extract_boxed_answer(completion.text)
                    generations.append({
                        "predicted_answer": predicted_answer or "[No boxed answer found]",
                        "full_generation": completion.text,
                        "correct": grade_answer(predicted_answer, ground_truths[idx]),
                        "formatted": predicted_answer is not None,
                    })
                    output_tokens += len(completion.token_ids)
                graded_answers[idx] = generations
                num_correct += sum(generation["correct"] for generation in generations)
                num_completed += len(generations)
                input_tokens += len(output.prompt_token_ids) * len(generations)
                elapsed = max(progress.format_dict["elapsed"], 1e-9)
                accuracy = num_correct / num_completed
                progress.set_postfix_str(
                    f"{accuracy_label}: {accuracy:.1%}, "
                    f"est. speed input: {input_tokens / elapsed:.2f} toks/s, "
                    f"output: {output_tokens / elapsed:.2f} toks/s",
                    refresh=False,
                )
                progress.update(len(generations))
                if wandb_run is not None:
                    wandb_run.log(
                        {progress_metric: num_completed, accuracy_metric: 100 * accuracy},
                        step=num_completed if standalone else None,
                        commit=True,
                    )

    return [graded_answers[idx] for idx in range(len(prompts))]


def load_vllm_model(
    base_model_path: str,
    lora_adapter_path: str = None,
    gpu_memory_utilization: float = 0.9,
    tensor_parallel_size: int = 1,
    max_model_len: int = None,
    enable_thinking: bool = True,
):
    """
    Load a model using vLLM for fast inference.

    Args:
        base_model_path: Path to the base model
        lora_adapter_path: Path to the LoRA adapters (checkpoint directory). If None, uses base model only.
        gpu_memory_utilization: GPU memory utilization (0.0 to 1.0)
        tensor_parallel_size: Number of GPUs to use for tensor parallelism
        max_model_len: Maximum model context length
        enable_thinking: Whether to enable thinking mode for Qwen3

    Returns:
        Tuple of (vLLM LLM instance, tokenizer)
    """
    print(f"Loading model with vLLM from: {base_model_path}")

    # Set max_model_len based on thinking mode if not specified
    if max_model_len is None:
        # For thinking mode, use larger context as recommended by Qwen3
        max_model_len = 40960 if enable_thinking else 32768
        print(
            f"Auto-setting max_model_len to {max_model_len} for {'thinking' if enable_thinking else 'non-thinking'} mode"
        )

    # Build LLM configuration
    llm_config = {
        "model": base_model_path,
        "gpu_memory_utilization": gpu_memory_utilization,
        "tensor_parallel_size": tensor_parallel_size,
        "trust_remote_code": True,
        "max_model_len": max_model_len,
        "distributed_executor_backend": "mp",
        "enforce_eager": False,
    }

    if tensor_parallel_size > 1 and visible_devices_include_uuid():
        llm_config["disable_custom_all_reduce"] = True

    if lora_adapter_path is not None:
        print(f"LoRA adapter path provided: {lora_adapter_path}")

        # Check if LoRA weights exist
        adapter_path = Path(lora_adapter_path) / "adapter_model.safetensors"
        if not adapter_path.exists():
            # Try alternative name
            adapter_path = Path(lora_adapter_path) / "adapter_model.bin"

        if adapter_path.exists():
            print("LoRA weights found. Enabling LoRA support...")
            llm_config["enable_lora"] = True
            llm_config["max_lora_rank"] = 64  # Adjust based on your LoRA rank
            llm_config["max_loras"] = 1
            llm_config["max_cpu_loras"] = 1
        else:
            print(f"Warning: No LoRA weights found at {lora_adapter_path}")
            print("Continuing with base model only...")
            lora_adapter_path = None

    enable_vllm_registry_gpu_uuid_support()
    llm = LLM(**llm_config)

    # Load tokenizer for chat template
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

    # Print dtype information
    print("\n" + "=" * 70)
    print("MODEL DTYPE INFORMATION")
    print("=" * 70)
    print(f"vLLM Model Config dtype: {llm.llm_engine.model_config.dtype}")
    print(f"vLLM Model quantization: {llm.llm_engine.model_config.quantization}")
    print(f"KV cache dtype: {llm.llm_engine.cache_config.cache_dtype}")
    print("=" * 70 + "\n")

    print("vLLM model loaded successfully!")
    return llm, tokenizer


def evaluate_math500(
    llm,
    tokenizer,
    max_new_tokens: int,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    num_samples: int = None,
    output_file: str = None,
    lora_request=None,
    dataset_name: str = "math500",
    base_model_name: str = None,
    enable_thinking: bool = True,
    val_n: int = 1,
    wandb_run=None,
    standalone=False,
):
    """
    Evaluate model on MATH500 or other datasets using Qwen3 thinking mode with best practices.

    Args:
        llm: The vLLM LLM instance
        tokenizer: The tokenizer for chat template
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (0.6 for thinking, 0.7 for non-thinking)
        top_p: Top-p sampling parameter (0.95 for thinking, 0.8 for non-thinking)
        top_k: Top-k sampling parameter (20 recommended)
        min_p: Minimum probability threshold (0 recommended)
        presence_penalty: Presence penalty to reduce repetitions (0-2)
        num_samples: Number of samples to evaluate (None = all)
        output_file: Path to save detailed results
        lora_request: Optional LoRA request for inference
        dataset_name: Name of dataset to use
        base_model_name: Base model name for logging
        enable_thinking: Whether to use thinking mode
    """
    print(f"\n{'='*70}")
    print(f"EVALUATION CONFIGURATION")
    print(f"{'='*70}")
    print(f"Dataset: {dataset_name.upper()}")
    print(f"Thinking Mode: {'ENABLED' if enable_thinking else 'DISABLED'}")
    print(f"Temperature: {temperature} (Qwen3 {'thinking' if enable_thinking else 'non-thinking'} mode)")
    print(f"Top-P: {top_p}")
    print(f"Top-K: {top_k}")
    print(f"Min-P: {min_p}")
    print(f"Presence Penalty: {presence_penalty}")
    print(f"Max New Tokens: {max_new_tokens}")
    print(f"Val-N (solutions per problem): {val_n}")
    print(f"{'='*70}\n")

    print(f"Loading {dataset_name.upper()} dataset...")
    # Load dataset based on dataset_name
    if dataset_name.lower() == "math500":
        dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
        print(f"Loaded HuggingFaceH4/MATH-500 dataset with {len(dataset)} problems")
    elif dataset_name.lower() == "amo-bench":
        dataset = load_dataset("meituan-longcat/AMO-Bench", split="test")
        print(f"Loaded meituan-longcat/AMO-Bench dataset with {len(dataset)} problems")
    elif dataset_name.lower() == "minerva":
        dataset = load_dataset("math-ai/minervamath", split="test")
        print(f"Loaded minerva dataset with {len(dataset)} problems")
    elif dataset_name.lower() == "amc23":
        dataset = load_dataset("math-ai/amc23", split="test")
        print(f"Loaded amc 23 dataset with {len(dataset)} problems")
    elif dataset_name.lower() == "aime24":
        dataset = load_dataset("HuggingFaceH4/aime_2024", split="train")
        print(f"Loaded HuggingFaceH4/aime_2024 dataset with {len(dataset)} problems")
    elif dataset_name.lower() == "aime25":
        dataset = load_dataset("yentinglin/aime_2025", split="train", trust_remote_code=True)
        print(f"Loaded yentinglin/aime_2025 dataset with {len(dataset)} problems")
    elif dataset_name.lower() == "hmmt25":
        dataset = load_dataset("MathArena/hmmt_feb_2025", split="train", trust_remote_code=True)
        print(f"Loaded MathArena/hmmt_feb_2025 dataset with {len(dataset)} problems")
    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. Choose 'math500', 'amo-bench', 'aime24', 'aime25', 'hmmt25', 'minerva', or 'amc23'"
        )

    # Limit to num_samples if specified
    if num_samples:
        dataset = dataset.select(range(min(num_samples, len(dataset))))

    # # Check if output file already exists with required samples
    # if output_file and Path(output_file).exists():
    #     print(f"\nFound existing results file: {output_file}")
    #     try:
    #         with open(output_file, 'r', encoding='utf-8') as f:
    #             existing_data = json.load(f)

    #         existing_results = existing_data.get('results', [])
    #         existing_count = len(existing_results)
    #         expected_count = len(dataset)

    #         if existing_count >= expected_count:
    #             print(f"✓ Existing results already have {existing_count} samples (expected: {expected_count})")
    #             print(f"Skipping generation and returning existing results.")
    #             print(f"Accuracy: {existing_data.get('accuracy', 0):.2f}%")
    #             print("=" * 70 + "\n")
    #             return existing_data.get('accuracy', 0), existing_results
    #         else:
    #             print(f"✗ Existing results have {existing_count} samples, but need {expected_count}")
    #             print(f"Proceeding with generation...")
    #     except Exception as e:
    #         print(f"Warning: Could not validate existing results: {e}")
    #         print(f"Proceeding with generation...")

    print(f"Evaluating on {len(dataset)} problems with vLLM batch inference...")

    # Setup sampling parameters following Qwen3 best practices
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        max_tokens=max_new_tokens,
        presence_penalty=presence_penalty,
        n=val_n,  # Generate val_n solutions per prompt
        output_kind=RequestOutputKind.FINAL_ONLY,
    )

    total = 0
    formatted_count = 0
    results = []

    # Metrics for val_n > 1
    pass_at_n = 0  # At least one correct
    total_correct_per_problem = 0  # Sum of correct solutions across all problems

    # Prepare all prompts/messages for batch inference
    all_prompts = []
    all_messages = []
    all_gt_answers = []
    all_problems = []
    all_question_ids = []

    for example in dataset:
        # Handle different dataset formats
        if dataset_name.lower() == "amo-bench":
            problem = example["prompt"]
            gt_answer = example["answer"]
            question_id = example.get("question_id", None)
        elif dataset_name.lower() == "aime24":
            problem = example["problem"]
            gt_answer = example["answer"]
            question_id = example.get("id", None)
        elif dataset_name.lower() == "minerva":
            problem = example["question"]
            gt_answer = example["answer"]
            question_id = example.get("id", None)
        elif dataset_name.lower() == "amc23":
            problem = example["question"]
            gt_answer = example["answer"]
            question_id = example.get("id", None)
        elif dataset_name.lower() == "aime25":
            problem = example["problem"]
            gt_answer = str(example["answer"])
            question_id = example.get("problem_idx", None)
        elif dataset_name.lower() == "hmmt25":
            problem = example["problem"]
            gt_answer = str(example["answer"])
            question_id = example.get("problem_idx", None)
        else:
            # MATH500 format
            problem = example["problem"]
            gt_solution = example["solution"]
            question_id = None
            gt_answer = extract_boxed_answer(gt_solution)
            if gt_answer is None:
                gt_answer = gt_solution

        # Format prompt following Qwen3 best practices for math problems
        user_message = (
            f"{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
        )

        messages = [{"role": "user", "content": user_message}]

        all_messages.append(messages)
        all_gt_answers.append(gt_answer)
        all_problems.append(problem)
        all_question_ids.append(question_id)

    # Run batch inference with vLLM using generate interface
    print(f"\nRunning vLLM batch inference on {len(all_messages)} problems...")
    print("Using generate interface with manual chat template...")

    # Apply chat template to all messages
    all_prompts = []
    for messages in all_messages:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
        all_prompts.append(text)

    # Print dtype info before generation
    print("\n" + "=" * 70)
    print("GENERATION DTYPE CHECK")
    print("=" * 70)
    print(f"Model dtype: {llm.llm_engine.model_config.dtype}")
    print(f"Quantization: {llm.llm_engine.model_config.quantization}")
    print(f"KV cache dtype: {llm.llm_engine.cache_config.cache_dtype}")
    print(f"Using LoRA: {lora_request is not None}")
    if lora_request is not None:
        if lora_request.lora_path is None:
            raise ValueError(
                "LoRA request created but lora_local_path is None; lora weights are empty, might be issue with using zero3 + peft; try using zero2"
            )
        print(f"LoRA path: {lora_request.lora_path}")
    print("=" * 70 + "\n")

    graded_answers = generate_graded_answers(
        llm, all_prompts, sampling_params, all_gt_answers, lora_request,
        dataset_name=dataset_name, wandb_run=wandb_run, standalone=standalone,
    )

    # Process results
    print("\nProcessing results...")
    for idx, (generations, problem, gt_answer, question_id) in enumerate(
        zip(graded_answers, all_problems, all_gt_answers, all_question_ids)
    ):
        # Calculate metrics for this problem
        num_correct = sum(generation["correct"] for generation in generations)
        num_formatted = sum(generation["formatted"] for generation in generations)
        has_correct = num_correct > 0

        # Majority vote: find the most common answer among formatted predictions
        majority_vote_correct = False
        if num_formatted > 0:
            from collections import Counter

            formatted_predictions = [generation["predicted_answer"] for generation in generations if generation["formatted"]]
            if formatted_predictions:
                most_common_answer = Counter(formatted_predictions).most_common(1)[0][0]
                majority_vote_correct = grade_answer(most_common_answer, gt_answer)

        # Update global metrics
        if has_correct:
            pass_at_n += 1
        total_correct_per_problem += num_correct
        formatted_count += num_formatted
        total += val_n

        # Store result with all generations
        result = {
            "problem_id": question_id if question_id is not None else idx,
            "problem": problem,
            "ground_truth": gt_answer,
            "val_n": val_n,
            "generations": generations,
            "num_correct": num_correct,
            "pass_at_n": has_correct,
            "majority_vote_correct": majority_vote_correct,
            # For backward compatibility
            **generations[0],
        }
        results.append(result)

        # Print progress for each problem
        format_rate = formatted_count / total * 100
        current_pass_at_n = pass_at_n / (idx + 1) * 100
        current_avg_at_n = total_correct_per_problem / total * 100

        # Print brief update for every problem
        status = "✓" if has_correct else "✗"
        print(
            f"{status} [{idx + 1}/{len(dataset)}] Pass@{val_n}: {current_pass_at_n:.1f}% | Avg@{val_n}: {current_avg_at_n:.1f}% | Formatted: {format_rate:.1f}%"
        )

        # Print detailed info every 10 problems
        if (idx + 1) % 10 == 0:
            print(f"\n{'='*70}")
            print(f"Progress: {idx + 1}/{len(dataset)}")
            print(f"Pass@{val_n}: {current_pass_at_n:.2f}%")
            print(f"Average@{val_n}: {current_avg_at_n:.2f}%")
            print(f"Format Rate: {format_rate:.2f}%")
            print(f"Last problem: {problem[:100]}...")
            print(f"Solutions correct: {num_correct}/{val_n}")
            print(f"Majority vote: {'✓' if majority_vote_correct else '✗'}")
            print(f"Ground truth: {gt_answer}")
            print(f"{'='*70}\n")

    # Calculate final metrics
    num_problems = len(dataset)
    format_rate = formatted_count / total * 100

    # Calculate pass@n, average@n, and majority vote metrics
    pass_at_n_pct = pass_at_n / num_problems * 100
    average_at_n_pct = total_correct_per_problem / total * 100

    # Calculate majority vote accuracy
    majority_vote_correct_count = sum(1 for r in results if r["majority_vote_correct"])
    majority_vote_at_n_pct = majority_vote_correct_count / num_problems * 100

    print("\n" + "=" * 70)
    print(f"FINAL RESULTS")
    print("=" * 70)
    print(f"Dataset: {dataset_name.upper()}")
    print(f"Thinking Mode: {'ENABLED' if enable_thinking else 'DISABLED'}")
    print(f"Total problems: {num_problems}")
    print(f"Solutions per problem: {val_n}")
    print(f"Total solutions: {total}")
    print(f"\nMetrics:")
    print(f"  Pass@{val_n}: {pass_at_n_pct:.2f}% ({pass_at_n}/{num_problems})")
    print(f"  Average@{val_n}: {average_at_n_pct:.2f}% ({total_correct_per_problem}/{total})")
    print(
        f"  Majority Vote@{val_n}: {majority_vote_at_n_pct:.2f}% ({majority_vote_correct_count}/{num_problems})"
    )
    print(f"\nFormatting:")
    print(f"  Formatted (boxed) answers: {formatted_count}/{total}")
    print(f"  Format rate: {format_rate:.2f}%")
    print("=" * 70)

    # Save detailed results if output file specified
    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        summary = {
            "base_model": base_model_name,
            "dataset": dataset_name,
            "enable_thinking": enable_thinking,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "presence_penalty": presence_penalty,
            "max_new_tokens": max_new_tokens,
            "val_n": val_n,
            "num_problems": num_problems,
            "total_solutions": total,
            "pass_at_n": pass_at_n,
            "pass_at_n_pct": pass_at_n_pct,
            "average_at_n": total_correct_per_problem,
            "average_at_n_pct": average_at_n_pct,
            "majority_vote_at_n": majority_vote_correct_count,
            "majority_vote_at_n_pct": majority_vote_at_n_pct,
            "formatted_count": formatted_count,
            "format_rate": format_rate,
            "results": results,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\nDetailed results saved to: {output_file}")

    return average_at_n_pct, results


def evaluation_tracking(args):
    project = os.environ.get("OPSD_EVAL_WANDB_PROJECT")
    run_id = os.environ.get("OPSD_EVAL_WANDB_TRAIN_RUN_ID")
    experiment_dir = os.environ.get("OPSD_EVAL_WANDB_EXP_DIR")
    if not args.standalone and (not project or not (run_id or experiment_dir)):
        return nullcontext()

    import wandb

    mode = wandb.setup().settings.mode
    if mode == "disabled" or (not args.standalone and mode in {"offline", "dryrun"}):
        print(f"W&B is {mode}; continuing evaluation without W&B tracking.", file=sys.stderr)
        return nullcontext()

    if not args.standalone and not run_id:
        from wandb_run_lookup import find_training_run

        wandb_dir = os.environ.get("WANDB_DIR")
        roots = [Path(wandb_dir)] if wandb_dir else [Path.cwd(), Path(__file__).resolve().parents[1]]
        run_id = find_training_run(Path(experiment_dir), [root / "wandb" for root in roots])
        if not run_id:
            print(
                f"No local W&B training run matched {experiment_dir!r}. "
                "Set WANDB_DIR or OPSD_EVAL_WANDB_TRAIN_RUN_ID to enable tracking.",
                file=sys.stderr,
            )
            return nullcontext()

    entity = os.environ.get("OPSD_EVAL_WANDB_ENTITY") or None
    if args.standalone:
        checkpoint = Path(args.checkpoint_dir) if args.checkpoint_dir else None
        if checkpoint is None:
            experiment_name = Path(args.base_model).name
        elif experiment_dir:
            experiment_name = Path(experiment_dir).name
        elif checkpoint.parent.name:
            experiment_name = checkpoint.parent.name
        else:
            experiment_name = Path(args.base_model).name
        checkpoint_name = checkpoint.name if checkpoint else "baseline"
        checkpoint_prefix, _, checkpoint_iter = checkpoint_name.partition("-")
        if checkpoint_prefix == "checkpoint" and checkpoint_iter.isdecimal():
            checkpoint_name = f"iter{checkpoint_iter}"
        run_name = f"{experiment_name}-{checkpoint_name}-{args.dataset}"
    try:
        if args.standalone:
            run = wandb.init(project=project or "OPSD", entity=entity, name=run_name)
        else:
            run = wandb.init(id=run_id, project=project, entity=entity, resume="must")
    except wandb.errors.UsageError as error:
        action = (
            f"start standalone evaluation run {run_name!r} in project {(project or 'OPSD')!r}"
            if args.standalone else f"resume training run {run_id!r} in project {project!r}"
        )
        print(
            f"W&B could not {action}: {error}\nContinuing evaluation without W&B tracking.",
            file=sys.stderr,
        )
        return nullcontext()
    run.summary.update({
        "eval/checkpoint": args.checkpoint_dir,
        "eval/dataset": args.dataset,
        "eval/val_n": args.val_n,
    })
    accuracy_metric, progress_metric = evaluation_metric_names(args.dataset)
    run.define_metric(progress_metric)
    run.define_metric(accuracy_metric, step_metric=progress_metric)
    return run


def main():
    parser = argparse.ArgumentParser(description="Evaluate models on MATH tasks with Qwen3 thinking mode")
    parser.add_argument("--standalone", action="store_true", help="Create a separate W&B evaluation run.")
    parser.add_argument(
        "--base_model",
        type=str,
        default="/infra/old-home/home/siyanzhao/models/Qwen3-4B-Instruct-2507",
        help="Path to base model",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="Path to checkpoint directory with LoRA adapters. If not provided, will use base model only.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="math500",
        choices=["math500", "amo-bench", "aime24", "aime25", "hmmt25", "minerva", "amc23"],
        help="Dataset to use for evaluation (default: math500)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=38912,
        help="Maximum tokens to generate (default: 32768, use 38912 for complex competition problems)",
    )
    parser.add_argument(
        "--enable_thinking",
        action="store_true",
        default=True,
        help="Enable Qwen3 thinking mode (default: True)",
    )
    parser.add_argument(
        "--no_thinking", dest="enable_thinking", action="store_false", help="Disable Qwen3 thinking mode"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (auto: 0.6 for thinking, 0.7 for non-thinking)",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=None,
        help="Top-p sampling parameter (auto: 0.95 for thinking, 0.8 for non-thinking)",
    )
    parser.add_argument(
        "--top_k", type=int, default=-1, help="Top-k sampling parameter (default: -1, disabled)"
    )
    parser.add_argument(
        "--min_p", type=float, default=0.0, help="Minimum probability threshold (default: 0.0)"
    )
    parser.add_argument(
        "--presence_penalty",
        type=float,
        default=0.0,
        help="Presence penalty to reduce repetitions (0-2, default: 0.0)",
    )
    parser.add_argument(
        "--num_samples", type=int, default=None, help="Number of samples to evaluate (None = all)"
    )
    parser.add_argument("--output_file", type=str, default=None, help="Path to save detailed results JSON")
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.9,
        help="GPU memory utilization for vLLM (0.0 to 1.0, default: 0.9)",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=1,
        help="Number of GPUs to use for tensor parallelism (default: 1)",
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=None,
        help="Maximum model context length (auto: 40960 for thinking, 32768 for non-thinking)",
    )
    parser.add_argument(
        "--val_n", type=int, default=6, help="Number of solutions to sample per problem (default: 6)"
    )

    args = parser.parse_args()

    # Validate checkpoint directory exists if provided
    if args.checkpoint_dir is not None:
        checkpoint_path = Path(args.checkpoint_dir)
        if not checkpoint_path.exists():
            print(f"\n{'='*70}")
            print("ERROR: Checkpoint directory does not exist")
            print(f"{'='*70}")
            print(f"Provided checkpoint directory: {args.checkpoint_dir}")
            print("This directory does not exist.")
            print(
                "\nPlease provide a valid checkpoint directory or omit --checkpoint_dir to use the base model only."
            )
            print(f"{'='*70}\n")
            exit(1)

    if args.top_p is None:
        args.top_p = 0.95 if args.enable_thinking else 0.8
        print(
            f"Auto-setting top_p to {args.top_p} for {'thinking' if args.enable_thinking else 'non-thinking'} mode"
        )

    # Warn if using greedy decoding in thinking mode
    if args.enable_thinking and args.temperature == 0.0:
        print("\n" + "!" * 70)
        print("WARNING: Using greedy decoding (temperature=0.0) in thinking mode!")
        print("Qwen3 recommends temperature=0.6 for thinking mode to avoid")
        print("performance degradation and endless repetitions.")
        print("!" * 70 + "\n")

    # Auto-generate output file if not specified
    if args.output_file is None:
        parts = ["eval_results", args.dataset, Path(args.base_model).name]
        if args.checkpoint_dir:
            checkpoint_path = Path(args.checkpoint_dir)
            parts += [checkpoint_path.parent.name, checkpoint_path.name]
        parts += [
            "thinking" if args.enable_thinking else "nonthinking",
            f"temp{args.temperature}",
            f"valn{args.val_n}",
        ]
        args.output_file = str(Path("eval_results") / ("_".join(parts) + ".json"))

    print(f"Results will be saved to: {args.output_file}")

    print("\n" + "=" * 70)
    print("QWEN3 MATH EVALUATION WITH THINKING MODE")
    print("=" * 70)
    print(f"Dataset: {args.dataset.upper()}")
    print(f"Base model: {args.base_model}")
    print(f"Checkpoint: {args.checkpoint_dir or 'None (base model only)'}")
    print(f"Thinking Mode: {'ENABLED ✓' if args.enable_thinking else 'DISABLED'}")
    print(f"Max tokens: {args.max_new_tokens}")
    print(
        f"Temperature: {args.temperature} (Qwen3 {'thinking' if args.enable_thinking else 'non-thinking'} mode)"
    )
    print(f"Top-p: {args.top_p}")
    print(f"Top-k: {args.top_k}")
    print(f"Min-p: {args.min_p}")
    print(f"Presence penalty: {args.presence_penalty}")
    print(f"Num samples: {args.num_samples or 'All'}")
    print(f"Val-N (solutions per problem): {args.val_n}")
    print(f"Output file: {args.output_file}")
    print(f"GPU memory utilization: {args.gpu_memory_utilization}")
    print(f"Tensor parallel size: {args.tensor_parallel_size}")
    print("=" * 70 + "\n")

    # Load model with vLLM
    llm, tokenizer = load_vllm_model(
        args.base_model,
        args.checkpoint_dir,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        enable_thinking=args.enable_thinking,
    )

    # Setup LoRA request if checkpoint is provided
    lora_request = None
    if args.checkpoint_dir is not None:
        from vllm.lora.request import LoRARequest

        checkpoint_path = Path(args.checkpoint_dir)
        if not any((checkpoint_path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
            raise FileNotFoundError(f"No LoRA adapter weights found at {checkpoint_path}")
        lora_request = LoRARequest("checkpoint_lora", 1, args.checkpoint_dir)
        print(f"Created LoRA request for: {args.checkpoint_dir}")

    # Run evaluation
    with evaluation_tracking(args) as wandb_run:
        average_at_n_pct, results = evaluate_math500(
            llm,
            tokenizer,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            presence_penalty=args.presence_penalty,
            num_samples=args.num_samples,
            output_file=args.output_file,
            lora_request=lora_request,
            dataset_name=args.dataset,
            base_model_name=args.base_model,
            enable_thinking=args.enable_thinking,
            val_n=args.val_n,
            wandb_run=wandb_run,
            standalone=args.standalone,
        )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE!")
    print("=" * 70)
    print(f"Final Average@{args.val_n}: {average_at_n_pct:.2f}%")
    print(f"Results saved to: {args.output_file}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
