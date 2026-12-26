import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from vllm_gpu_uuid import enable_vllm_gpu_uuid_support

enable_vllm_gpu_uuid_support()

import wandb

from datasets import load_dataset
from transformers import AutoTokenizer, GenerationConfig

from trl import (
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.experimental.gold import GOLDConfig
from opsd_trainer import OPSDTrainer

# Enable logging in a Hugging Face Space
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if value.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


class OPSDArgumentParser(TrlParser):
    @staticmethod
    def _parse_dataclass_field(parser, dataclass_field):
        if dataclass_field.name == "teacher_reference_noise":
            parser.add_argument(
                "--teacher_reference_noise",
                "--teacher-reference-noise",
                type=str2bool,
                nargs="?",
                const=True,
                default=False,
                help=dataclass_field.metadata["help"],
            )
        elif dataclass_field.name == "teacher_reference_attn_bias":
            parser.add_argument(
                "--teacher_reference_attn_bias",
                "--teacher-reference-attn-bias",
                type=str2bool,
                nargs="?",
                const=True,
                default=False,
                help=dataclass_field.metadata["help"],
            )
        elif dataclass_field.name == "teacher_entropy_gate":
            parser.add_argument(
                "--teacher_entropy_gate",
                "--teacher-entropy-gate",
                type=str2bool,
                nargs="?",
                const=True,
                default=False,
                help=dataclass_field.metadata["help"],
            )
        elif dataclass_field.name == "teacher_use_reference":
            parser.add_argument(
                "--teacher_use_reference",
                "--teacher-use-reference",
                type=str2bool,
                nargs="?",
                const=True,
                default=True,
                help=dataclass_field.metadata["help"],
            )
        elif dataclass_field.name == "alternate_teacher_reference":
            parser.add_argument(
                "--alternate_teacher_reference",
                "--alternate-teacher-reference",
                type=str2bool,
                nargs="?",
                const=True,
                default=False,
                help=dataclass_field.metadata["help"],
            )
        else:
            TrlParser._parse_dataclass_field(parser, dataclass_field)


@dataclass
class CustomScriptArguments(ScriptArguments):
    """Extended script arguments with Thinking Machines loss option."""

    use_tinker_loss: bool = field(
        default=False,
        metadata={
            "help": "Use Thinking Machines style on-policy reverse KL loss instead of GKD's full-vocab JSD loss. "
            "This is much more memory efficient (O(1) vs O(vocab_size) per token)."
        },
    )
    fixed_teacher: bool = field(
        default=False,
        metadata={
            "help": "Use the initial policy (step 0) as a fixed teacher. Only works with use_peft=True. "
            "The teacher will use the base model without LoRA adapters, while the student updates."
        },
    )
    run_config: str = field(
        default=None,
        metadata={
            "help": "Run name for this experiment. Will be used for both the output directory "
            "(appended to output_dir) and WandB run name. If not specified, will generate "
            "automatic name based on hyperparameters."
        },
    )
    presence_penalty: float = field(
        default=0.0,
        metadata={
            "help": "Float that penalizes new tokens based on whether they appear in the generated text so far. "
            "Values > 0 encourage the model to use new tokens, while values < 0 encourage the model to repeat tokens."
        },
    )
    reason_first: bool = field(
        default=False,
        metadata={
            "help": "Let the teacher model first rationalize (generate rationalization explictly) about the given reasoning first then act as teacher."
        },
    )
    top_k_loss: int = field(
        default=0,
        metadata={
            "help": "Restrict the JSD loss to only the top-k tokens of the teacher distribution. Both student and "
            "teacher distributions are renormalized over these k tokens before computing JSD. "
            "Set to 0 (default) to use the full vocabulary."
        },
    )
    jsd_token_clip: Optional[float] = field(
        default=None,
        metadata={
            "help": "Clip/damp the JSD loss to this threshold. Defaults to 0.05 for 'pointwise' and 'pointwise_log1p' "
            "modes and 1.0 for Bregman modes ('bregman_log1p', 'bregman_clamp'). Set to 0 for no clipping."
        },
    )
    jsd_token_clip_min: Optional[float] = field(
        default=-0.05,
        metadata={
            "help": "Optional lower bound (<= 0, e.g. -0.1 or -0.05) for two-sided signed pointwise JSD clipping/discounting. "
            "Supported when jsd_clip_mode is 'pointwise' or 'pointwise_log1p'."
        },
    )
    jsd_clip_mode: str = field(
        default="pointwise_log1p",
        metadata={
            "help": "How jsd_token_clip is applied when > 0. "
            "'pointwise' (default) keeps upstream signed per-vocab hard clamp jsd.clamp(min=clip_min, max=clip). "
            "'pointwise_log1p' applies C1-smooth log1p discounting above clip and below clip_min so clipped entries still backprop. "
            "'bregman_log1p' applies smooth non-negative per-vocab Bregman damping clip * log1p(b / clip) before summing. "
            "'bregman_clamp' applies hard non-negative per-vocab Bregman clamping b.clamp(max=clip) before summing."
        },
    )

    use_ema_teacher: bool = field(
        default=False,
        metadata={
            "help": "Use an exponential moving average (EMA) of student weights as the teacher. "
            "The EMA teacher is a smoothly-lagged version of the student, avoiding the teacher "
            "collapsing to the current policy (dynamic) or staying frozen (fixed_teacher). "
            "Mutually exclusive with fixed_teacher."
        },
    )
    ema_decay: float = field(
        default=0.999,
        metadata={
            "help": "EMA decay factor. Higher values make the teacher change more slowly. "
            "Typical range: 0.99–0.9999. Only used when use_ema_teacher=True."
        },
    )
    student_thinking: bool = field(
        default=False,
        metadata={
            "help": "Whether to enable Qwen3 thinking mode for the student during rollout. "
            "Default False (matches the main OPSD setup: student rolls out without <think>)."
        },
    )
    teacher_thinking: bool = field(
        default=True,
        metadata={
            "help": "Whether to enable Qwen3 thinking mode for the teacher when scoring student tokens. "
            "Default True. Set to False for the matched non-thinking ablation (both nonthink)."
        },
    )
    close_teacher_thinking_before_scoring: bool = field(
        default=False,
        metadata={
            "help": "If teacher_thinking=True, append a teacher-only hidden thought closure before "
            "student tokens are scored. This keeps teacher thinking enabled while aligning the "
            "scoring position with the student's final-answer region."
        },
    )
    reapply_chat_template_to_input: bool = field(
        default=True,
        metadata={
            "help": "For input/output datasets, extract the user content and apply the current tokenizer's "
            "chat template instead of using an older pre-templated input verbatim."
        },
    )
    model_loader: str = field(
        default="auto",
        metadata={
            "help": "Model auto-loader to use. Choose from: auto, causal_lm, image_text_to_text. "
            "Qwen3.5-2B uses a multimodal ForConditionalGeneration architecture, so auto will "
            "prefer AutoModelForImageTextToText when a vision_config is present."
        },
    )
    opsd_dataset: str = field(
        default="siyanzhao/Openthoughts_math_30k_opsd",
        metadata={
            "help": "Training dataset name or local path. Supports Hugging Face dataset names, "
            "local dataset directories, and local .json/.jsonl/.csv files."
        },
    )
    opsd_dataset_split: str = field(
        default="train",
        metadata={"help": "Dataset split to load."},
    )
    problem_field: str = field(
        default="problem",
        metadata={"help": "Problem field for math-style datasets."},
    )
    solution_field: str = field(
        default="solution",
        metadata={"help": "Solution field for math-style datasets."},
    )
    input_field: str = field(
        default="input",
        metadata={"help": "Prompt field for SFT-style datasets."},
    )
    output_field: str = field(
        default="output",
        metadata={"help": "Reference response field for SFT-style datasets."},
    )
    draft_field: str = field(
        default="sft_draft",
        metadata={"help": "Draft summary field for corrector-style datasets."},
    )
    corrector_mode: bool = field(
        default=False,
        metadata={
            "help": "Train OPSD/SFT as a summary corrector using input + draft_field -> output. "
            "When enabled, each input/output sample must also contain draft_field."
        },
    )
    teacher_draft_field: str = field(
        default="",
        metadata={
            "help": "Optional SFT draft field shown only to the teacher as a private baseline. "
            "The student still sees only input unless corrector_mode=True."
        },
    )
    teacher_guidance_mode: str = field(
        default="exact",
        metadata={
            "help": "Teacher prompt style for input/output datasets. "
            "Use 'exact' to prefer the reference wording, or 'quality' to use the reference as "
            "private meaning guidance while preferring faithful, concise, natural summaries."
        },
    )
    teacher_reference_noise: bool = field(
        default=False,
        metadata={"help": "Add Gaussian noise only to the teacher's reference-answer token embeddings."},
    )
    teacher_reference_noise_std: float = field(
        default=0.1,
        metadata={"help": "Gaussian noise std as a fraction of each reference token's embedding RMS (0 disables noise)."},
    )
    reference_noise_on_prob: float = field(
        default=1,
        metadata={"help": "Probability in [0, 1] of applying enabled teacher reference noise per microbatch."},
    )
    teacher_reference_attn_bias: bool = field(
        default=False,
        metadata={
            "help": "Apply a uniform additive pre-softmax attention bias from completion queries to the teacher's "
            "reference-answer tokens across all heads and layers."
        },
    )
    teacher_reference_attn_bias_start: float = field(
        default=-2.0,
        metadata={
            "help": "Initial additive pre-softmax attention logit bias on completion -> teacher reference attention "
            "when teacher_reference_attn_bias is enabled (e.g., -1.0, -2.0)."
        },
    )
    teacher_ref_attn_bias_end: Optional[float] = field(
        default=-2.0,
        metadata={
            "help": "Final teacher reference attention logit bias at max_steps when teacher_reference_attn_bias is "
            "enabled (default -4.0; set equal to teacher_reference_attn_bias_start for a fixed teacher bias). "
            "When teacher_ref_attn_bias_random=True, defines the other endpoint of the Uniform sampling range."
        },
    )
    teacher_ref_attn_bias_random: bool = field(
        default=False,
        metadata={
            "help": "If True (with teacher_reference_attn_bias), sample teacher reference attention bias uniformly "
            "from [min(start, end), max(start, end)] on each referenced microbatch instead of linearly annealing."
        },
    )
    student_ref_attn_bias_start: Optional[float] = field(
        default=None,
        metadata={
            "help": "If set (e.g. -2.5), enables a student reference-fading curriculum during loss scoring: "
            "the student sees the reference prompt with this initial negative attention bias (rollouts stay "
            "unprivileged), linearly annealing to student_ref_attn_bias_end over student_ref_anneal_ratio of "
            "max_steps before dropping the reference completely."
        },
    )
    student_ref_attn_bias_end: float = field(
        default=-6.0,
        metadata={
            "help": "Final student reference attention bias at the end of the annealing window (e.g. -6.0)."
        },
    )
    student_ref_anneal_ratio: float = field(
        default=0.67,
        metadata={
            "help": "Fraction of max_steps over which student_ref_attn_bias anneals from start to end "
            "before switching the student to pure unprivileged scoring (default 0.67)."
        },
    )
    adaptive_ref_stages: int = field(
        default=0,
        metadata={
            "help": "If >= 2, enables staged closed-loop KL-controlled curriculum: splits student_ref_attn_bias "
            "(start -> end) into N constant stages, and at each stage transition steps teacher_ref_attn_bias down "
            "by adaptive_teacher_bias_step until the EMA of opsd_loss matches the previous stage's steady loss."
        },
    )
    adaptive_teacher_bias_step: float = field(
        default=0.1,
        metadata={"help": "Teacher ref-bias decrement per optimizer step during an adaptive stage transition (default 0.1)."},
    )
    adaptive_loss_ema_decay: float = field(
        default=0.85,
        metadata={"help": "EMA decay for steady-state opsd_loss tracking in adaptive_ref_stages mode (default 0.85)."},
    )
    adaptive_loss_tol: float = field(
        default=0.1,
        metadata={
            "help": "Relative tolerance for stopping teacher bias decrease during a stage transition: "
            "stops when transition_ema <= target_loss * (1 + tol) (default 0.1)."
        },
    )
    teacher_meta_field: str = field(
        default="",
        metadata={
            "help": "Optional dataset column containing a terse formula-dense strategy sketch shown to the teacher "
            "before the raw reference solution (e.g., 'meta_sketch')."
        },
    )
    teacher_meta_attn_bias_value: float = field(
        default=0.0,
        metadata={
            "help": "Additive pre-softmax attention logit bias on completion -> teacher meta-sketch attention "
            "when teacher_meta_field is set (e.g., 0.0, -0.5, -1.0)."
        },
    )
    teacher_entropy_gate: bool = field(
        default=False,
        metadata={
            "help": "If True, only apply OPSD distillation loss on token positions where frozen teacher entropy exceeds "
            "frozen base-model entropy (H(p_T) > H(p_base)), filtering out privileged copy/collapse positions without "
            "allowing the student to close the gate."
        },
    )
    wr_pos_weight: float = field(
        default=1.0,
        metadata={
            "help": "Position-level weight applied on privileged (with-ref) microbatches at wrap/recheck decision "
            "points (P_S(W∪R) + P_T(W∪R) > 0.1) whenever the teacher pushes wrap-vs-recheck log-odds upward "
            "relative to the student (Δ_T(W/R) > 0). 1.0 disables reweighting; e.g. 0.05 balances the ~20x "
            "positive-vs-negative teacher judge asymmetry without breaking softmax gradient normalization."
        },
    )
    teacher_use_reference: bool = field(
        default=True,
        metadata={
            "help": "Whether the teacher sees the privileged reference prompt (True, default OPSD / privileged OPD) "
            "or scores the student's unprivileged prompt directly (False, pure OPD with a stronger teacher)."
        },
    )
    alternate_teacher_reference: bool = field(
        default=False,
        metadata={
            "help": "Deterministically alternate unprivileged (no-ref, Reverse KL) and privileged (with-ref) "
            "microbatches. Requires an even gradient_accumulation_steps >= 2 so every optimizer step averages both."
        },
    )
    opsd_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for the on-policy OPSD distillation loss."},
    )
    sft_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight for supervised cross-entropy loss on input/output targets. "
            "This directly trains output tokens plus EOS and helps anchor short-answer format."
        },
    )
    use_muon: bool = field(
        default=False,
        metadata={
            "help": "Use PyTorch 2.9 Muon optimizer (orthogonalized Newton-Schulz updates on 2D weights, "
            "with AdamW fallback for non-2D params) instead of AdamW."
        },
    )
    muon_momentum: float = field(
        default=0.95,
        metadata={"help": "Momentum factor for Muon optimizer (default 0.95)."},
    )
    muon_adjust_lr_fn: str = field(
        default="match_rms_adamw",
        metadata={
            "help": "Muon LR scaling rule: 'match_rms_adamw' (0.2 * sqrt(max(m, n)), default, matches AdamW LR) "
            "or 'original' (sqrt(max(1, m / n)))."
        },
    )

    def __post_init__(self):
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        if self.jsd_token_clip is None:
            self.jsd_token_clip = 0.05 if self.jsd_clip_mode in ("pointwise", "pointwise_log1p") else 1.0
        if self.alternate_teacher_reference:
            self.teacher_use_reference = True


def load_model_for_training(model_args, model_kwargs, model_loader: str = "auto"):
    """Load text-only and image-text Qwen-family models with the right AutoModel class."""
    from transformers import AutoConfig, AutoModelForCausalLM

    loader = (model_loader or "auto").lower()
    valid_loaders = {"auto", "causal_lm", "image_text_to_text"}
    if loader not in valid_loaders:
        raise ValueError(f"model_loader must be one of {sorted(valid_loaders)}, got: {model_loader}")

    config = AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
    )

    archs = list(getattr(config, "architectures", []) or [])
    has_vision_config = getattr(config, "vision_config", None) is not None
    prefers_image_text = has_vision_config or any("ForConditionalGeneration" in arch for arch in archs)

    def get_image_text_loader():
        try:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText
        except ImportError as exc:
            raise ImportError(
                "AutoModelForImageTextToText is not available in this transformers install. "
                "Qwen3.5 requires a recent transformers build; the model README recommends "
                "`pip install \"transformers[serving] @ git+https://github.com/huggingface/transformers.git@main\"`."
            ) from exc

    if loader == "causal_lm":
        loader_plan = [("AutoModelForCausalLM", AutoModelForCausalLM)]
    elif loader == "image_text_to_text":
        loader_plan = [("AutoModelForImageTextToText", get_image_text_loader)]
    elif prefers_image_text:
        loader_plan = [
            ("AutoModelForImageTextToText", get_image_text_loader),
            ("AutoModelForCausalLM", AutoModelForCausalLM),
        ]
    else:
        loader_plan = [
            ("AutoModelForCausalLM", AutoModelForCausalLM),
            ("AutoModelForImageTextToText", get_image_text_loader),
        ]

    failures = []
    for loader_name, loader_or_factory in loader_plan:
        try:
            loader_cls = (
                loader_or_factory()
                if callable(loader_or_factory) and not hasattr(loader_or_factory, "from_pretrained")
                else loader_or_factory
            )
            print(f"Loading model with {loader_name}")
            model = loader_cls.from_pretrained(model_args.model_name_or_path, **model_kwargs)
            if not getattr(model.config, "_name_or_path", None):
                model.config._name_or_path = model_args.model_name_or_path
            return model
        except Exception as exc:
            failures.append(f"{loader_name}: {type(exc).__name__}: {exc}")
            if loader != "auto":
                break

    joined = "\n".join(failures)
    raise RuntimeError(f"Could not load model {model_args.model_name_or_path}.\n{joined}")


def load_opsd_dataset(script_args):
    """Load the OPSD training dataset from Hugging Face or a local data file."""
    dataset_ref = script_args.opsd_dataset
    dataset_path = Path(dataset_ref).expanduser()
    split = script_args.opsd_dataset_split

    if dataset_path.exists():
        if dataset_path.is_file():
            suffix = dataset_path.suffix.lower()
            if suffix in {".json", ".jsonl"}:
                return load_dataset("json", data_files=str(dataset_path), split=split)
            if suffix == ".csv":
                return load_dataset("csv", data_files=str(dataset_path), split=split)
            raise ValueError(
                f"Unsupported local dataset file extension: {suffix}. Use .json, .jsonl, or .csv."
            )
        return load_dataset(str(dataset_path), split=split)

    return load_dataset(dataset_ref, split=split)


if __name__ == "__main__":
    parser = OPSDArgumentParser((CustomScriptArguments, GOLDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    ################
    # WandB Run Name & Output Directory
    ################
    # Get number of processes from environment (set by accelerate launch)
    num_processes = int(os.environ.get("WORLD_SIZE", 1))

    # Calculate effective batch size
    effective_batch_size = (
        training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * num_processes
    )

    if script_args.alternate_teacher_reference and (
        training_args.gradient_accumulation_steps < 2 or training_args.gradient_accumulation_steps % 2 != 0
    ):
        raise ValueError(
            "alternate_teacher_reference=True requires an even gradient_accumulation_steps >= 2 "
            f"(got {training_args.gradient_accumulation_steps}) so each optimizer step averages both modes."
        )

    # Use custom run_config if provided, otherwise generate automatic name
    ext_teacher_suffix = (
        f"_teacher-{Path(training_args.teacher_model_name_or_path.rstrip('/')).name}"
        if training_args.teacher_model_name_or_path
        else ""
    )
    if script_args.alternate_teacher_reference:
        noref_suffix = "_altref"
    elif not script_args.teacher_use_reference:
        noref_suffix = "_noref"
    else:
        noref_suffix = ""
    noise_suffix = (
        f"_noise{script_args.teacher_reference_noise_std}"
        if (script_args.teacher_reference_noise and script_args.teacher_use_reference)
        else ""
    )
    if script_args.teacher_reference_attn_bias and script_args.teacher_use_reference:
        t_end = script_args.teacher_ref_attn_bias_end
        if script_args.teacher_ref_attn_bias_random and t_end is not None and t_end != script_args.teacher_reference_attn_bias_start:
            lo = min(script_args.teacher_reference_attn_bias_start, t_end)
            hi = max(script_args.teacher_reference_attn_bias_start, t_end)
            ref_bias_suffix = f"_refbiasrand{lo:g}to{hi:g}"
        elif t_end is not None and t_end != script_args.teacher_reference_attn_bias_start:
            ref_bias_suffix = f"_refbias{script_args.teacher_reference_attn_bias_start:g}to{t_end:g}"
        else:
            ref_bias_suffix = f"_refbias{script_args.teacher_reference_attn_bias_start:g}"
    else:
        ref_bias_suffix = ""
    meta_suffix = (
        f"_meta{script_args.teacher_meta_attn_bias_value:g}"
        if (script_args.teacher_meta_field and script_args.teacher_use_reference)
        else ""
    )
    clip_mode_suffix = (
        f"_{script_args.jsd_clip_mode}"
        if script_args.jsd_token_clip > 0 and script_args.jsd_clip_mode != "pointwise"
        else ""
    )
    clip_min_suffix = (
        f"_clipmin{script_args.jsd_token_clip_min:g}"
        if script_args.jsd_token_clip_min is not None
        else ""
    )
    ent_gate_suffix = "_entgate" if script_args.teacher_entropy_gate else ""
    wr_suffix = f"_wrpos{script_args.wr_pos_weight:g}" if script_args.wr_pos_weight != 1.0 else ""
    sref_suffix = (
        f"_sref{script_args.student_ref_attn_bias_start:g}to{script_args.student_ref_attn_bias_end:g}r{script_args.student_ref_anneal_ratio:g}"
        if script_args.student_ref_attn_bias_start is not None
        else ""
    )
    muon_suffix = "_muon" if script_args.use_muon else ""
    adapt_suffix = f"_adapt{script_args.adaptive_ref_stages}s" if script_args.adaptive_ref_stages >= 2 else ""
    teacher_suffix = (
        f"{ext_teacher_suffix}{noref_suffix}{noise_suffix}{ref_bias_suffix}"
        f"{meta_suffix}{clip_mode_suffix}{clip_min_suffix}{ent_gate_suffix}{wr_suffix}{sref_suffix}{adapt_suffix}{muon_suffix}"
    )
    if script_args.run_config:
        full_wandb_run_config = f"{script_args.run_config}{teacher_suffix}"
        output_dir = Path(training_args.output_dir)
        if teacher_suffix and output_dir.name == script_args.run_config:
            training_args.output_dir = str(output_dir.with_name(full_wandb_run_config))
        elif not training_args.output_dir.rstrip("/").endswith(full_wandb_run_config):
            training_args.output_dir = str(output_dir / full_wandb_run_config)
    else:
        # Extract model name from path (e.g., "Qwen3-1.7B" from "/home/siyanzhao/models/Qwen3-1.7B")
        model_name = model_args.model_name_or_path.split("/")[-1]

        run_suffix = f"tok{training_args.max_completion_length}"
        if script_args.fixed_teacher:
            run_suffix += "_fixteach"
        run_suffix += teacher_suffix
        full_wandb_run_config = f"opsd_{model_name}_{run_suffix}"

        if teacher_suffix:
            lr_str = f"{training_args.learning_rate:.0e}".replace("e-0", "e-")
            checkpoint_dir_name = f"opsd_{model_name}_lr{lr_str}_bs{effective_batch_size}_{run_suffix}"
            output_dir = Path(training_args.output_dir)
            if output_dir.name != checkpoint_dir_name:
                training_args.output_dir = str(output_dir / checkpoint_dir_name)

    # Print configuration info
    print(f"\n{'='*80}")
    print(f"RUN CONFIGURATION")
    print(f"{'='*80}")
    print(f"WandB Run Name: {full_wandb_run_config}")
    print(f"Output Directory: {training_args.output_dir}")
    print(f"{'='*80}\n")

    ################
    # WandB Initialization
    ################
    # Validate fixed_teacher argument
    if script_args.fixed_teacher and not model_args.use_peft:
        raise ValueError(
            "fixed_teacher=True requires use_peft=True. As the fixed teacher is implemented by disabling LoRA adapters."
        )

    # Only initialize wandb on main process (LOCAL_RANK 0 or not set)
    if os.environ.get("LOCAL_RANK", "0") == "0":
        wandb.init(
            entity=training_args.wandb_entity,
            project=training_args.wandb_project,
            name=full_wandb_run_config,
            config={
                "model_name": model_args.model_name_or_path,
                "learning_rate": training_args.learning_rate,
                "per_device_train_batch_size": training_args.per_device_train_batch_size,
                "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
                "effective_batch_size": effective_batch_size,
                "num_train_epochs": training_args.num_train_epochs,
                "max_completion_length": training_args.max_completion_length,
                "temperature": training_args.temperature,
                "beta": training_args.beta,
                "lmbda": training_args.lmbda,
                "max_length": training_args.max_length,
                "use_peft": model_args.use_peft,
                "lora_r": model_args.lora_r if model_args.use_peft else None,
                "lora_alpha": model_args.lora_alpha if model_args.use_peft else None,
                "gradient_checkpointing": training_args.gradient_checkpointing,
                "num_processes": num_processes,
                "use_tinker_loss": script_args.use_tinker_loss,
                "fixed_teacher": script_args.fixed_teacher,
                "top_k_loss": script_args.top_k_loss if script_args.top_k_loss > 0 else None,
                "jsd_token_clip": script_args.jsd_token_clip if script_args.jsd_token_clip > 0 else None,
                "jsd_token_clip_min": script_args.jsd_token_clip_min,
                "jsd_clip_mode": script_args.jsd_clip_mode,
                "teacher_entropy_gate": script_args.teacher_entropy_gate,
                "wr_pos_weight": script_args.wr_pos_weight,
                "teacher_model_name_or_path": training_args.teacher_model_name_or_path,
                "teacher_use_reference": script_args.teacher_use_reference,
                "alternate_teacher_reference": script_args.alternate_teacher_reference,
                "use_ema_teacher": script_args.use_ema_teacher,
                "ema_decay": script_args.ema_decay if script_args.use_ema_teacher else None,
                "opsd_loss_weight": script_args.opsd_loss_weight,
                "sft_loss_weight": script_args.sft_loss_weight,
                "use_muon": script_args.use_muon,
                "muon_momentum": script_args.muon_momentum if script_args.use_muon else None,
                "muon_adjust_lr_fn": script_args.muon_adjust_lr_fn if script_args.use_muon else None,
                "teacher_guidance_mode": script_args.teacher_guidance_mode,
                "teacher_reference_noise": script_args.teacher_reference_noise,
                "teacher_reference_noise_std": script_args.teacher_reference_noise_std,
                "reference_noise_on_prob": script_args.reference_noise_on_prob,
                "teacher_reference_attn_bias": script_args.teacher_reference_attn_bias,
                "teacher_reference_attn_bias_start": script_args.teacher_reference_attn_bias_start,
                "teacher_ref_attn_bias_end": (
                    script_args.teacher_ref_attn_bias_end
                    if script_args.teacher_reference_attn_bias
                    else None
                ),
                "teacher_ref_attn_bias_random": (
                    script_args.teacher_ref_attn_bias_random
                    if script_args.teacher_reference_attn_bias
                    else False
                ),
                "student_ref_attn_bias_start": script_args.student_ref_attn_bias_start,
                "student_ref_attn_bias_end": (
                    script_args.student_ref_attn_bias_end
                    if script_args.student_ref_attn_bias_start is not None
                    else None
                ),
                "student_ref_anneal_ratio": (
                    script_args.student_ref_anneal_ratio
                    if script_args.student_ref_attn_bias_start is not None
                    else None
                ),
                "adaptive_ref_stages": script_args.adaptive_ref_stages,
                "adaptive_teacher_bias_step": (
                    script_args.adaptive_teacher_bias_step if script_args.adaptive_ref_stages >= 2 else None
                ),
                "adaptive_loss_ema_decay": (
                    script_args.adaptive_loss_ema_decay if script_args.adaptive_ref_stages >= 2 else None
                ),
                "adaptive_loss_tol": (
                    script_args.adaptive_loss_tol if script_args.adaptive_ref_stages >= 2 else None
                ),
                "teacher_meta_field": script_args.teacher_meta_field or None,
                "teacher_meta_attn_bias_value": (
                    script_args.teacher_meta_attn_bias_value if script_args.teacher_meta_field else None
                ),
                "corrector_mode": script_args.corrector_mode,
                "draft_field": script_args.draft_field if script_args.corrector_mode else None,
                "teacher_draft_field": script_args.teacher_draft_field or None,
            },
        )

    ################
    # Model & Tokenizer
    ################
    import torch

    # Determine dtype - handle both old torch_dtype and new dtype attributes
    if hasattr(model_args, "torch_dtype") and model_args.torch_dtype is not None:
        if isinstance(model_args.torch_dtype, str):
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            model_dtype = dtype_map.get(model_args.torch_dtype.lower(), torch.bfloat16)
        else:
            model_dtype = model_args.torch_dtype
    elif hasattr(model_args, "dtype") and model_args.dtype is not None:
        model_dtype = model_args.dtype
    else:
        model_dtype = torch.bfloat16

    student_attn_impl = model_args.attn_implementation or "flash_attention_2"
    if script_args.student_ref_attn_bias_start is not None and student_attn_impl != "sdpa":
        print(
            f"Student ref-bias curriculum active ({script_args.student_ref_attn_bias_start:g} -> "
            f"{script_args.student_ref_attn_bias_end:g}): switching student attn_implementation from "
            f"{student_attn_impl!r} to 'sdpa' to support 4D attention masks with gradient checkpointing."
        )
        student_attn_impl = "sdpa"

    print(f"\n{'='*80}")
    print(f"Loading model with dtype: {model_dtype}")
    print(f"Using attention implementation: {student_attn_impl}")
    print(f"{'='*80}\n")

    # Keep training forwards from materializing KV cache. Generation methods
    # temporarily enable cache around model.generate() and restore this value.
    model_use_cache = False
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=student_attn_impl,
        torch_dtype=model_dtype,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    training_args.model_init_kwargs = model_kwargs
    if script_args.use_muon:
        if training_args.gradient_checkpointing:
            gc_kwargs = dict(training_args.gradient_checkpointing_kwargs or {})
            gc_kwargs.setdefault("use_reentrant", False)
            training_args.gradient_checkpointing_kwargs = gc_kwargs
        if training_args.ddp_find_unused_parameters is None:
            training_args.ddp_find_unused_parameters = False
    if script_args.use_muon:
        if training_args.gradient_checkpointing:
            gc_kwargs = dict(training_args.gradient_checkpointing_kwargs or {})
            gc_kwargs.setdefault("use_reentrant", False)
            training_args.gradient_checkpointing_kwargs = gc_kwargs
        if training_args.ddp_find_unused_parameters is None:
            training_args.ddp_find_unused_parameters = False

    external_teacher_model = None
    if training_args.teacher_model_name_or_path:
        from copy import copy

        teacher_model_args = copy(model_args)
        teacher_model_args.model_name_or_path = training_args.teacher_model_name_or_path
        print(f"\n{'='*80}")
        print(f"Loading external frozen teacher model: {training_args.teacher_model_name_or_path}")
        print(f"Teacher uses reference prompt: {script_args.teacher_use_reference}")
        print(f"{'='*80}\n")
        teacher_load_kwargs = dict(model_kwargs)
        teacher_load_kwargs.pop("device_map", None)
        external_teacher_model = load_model_for_training(
            teacher_model_args,
            teacher_load_kwargs,
            model_loader=script_args.model_loader,
        )
        external_teacher_model.eval()
        external_teacher_model.requires_grad_(False)
        if hasattr(external_teacher_model, "config"):
            external_teacher_model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ################
    # Dataset
    ################
    # Load the math dataset with ground truth solutions
    ################
    # Training
    ################
    # Add presence_penalty to training_args so it can be accessed in the trainer
    training_args.presence_penalty = script_args.presence_penalty

    train_dataset = load_opsd_dataset(script_args)

    model = load_model_for_training(model_args, model_kwargs, script_args.model_loader)
    model.config.use_cache = model_use_cache
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = model_use_cache

    trainer = OPSDTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        use_thinking_machines_loss=script_args.use_tinker_loss,
        fixed_teacher=script_args.fixed_teacher,
        reason_first=script_args.reason_first,
        top_k_loss=script_args.top_k_loss if script_args.top_k_loss > 0 else None,
        jsd_token_clip=script_args.jsd_token_clip if script_args.jsd_token_clip > 0 else None,
        jsd_token_clip_min=script_args.jsd_token_clip_min,
        jsd_clip_mode=script_args.jsd_clip_mode,
        teacher_entropy_gate=script_args.teacher_entropy_gate,
        wr_pos_weight=script_args.wr_pos_weight,
        external_teacher_model=external_teacher_model,
        teacher_use_reference=script_args.teacher_use_reference,
        alternate_teacher_reference=script_args.alternate_teacher_reference,
        use_ema_teacher=script_args.use_ema_teacher,
        ema_decay=script_args.ema_decay,
        student_thinking=script_args.student_thinking,
        teacher_thinking=script_args.teacher_thinking,
        close_teacher_thinking_before_scoring=script_args.close_teacher_thinking_before_scoring,
        reapply_chat_template_to_input=script_args.reapply_chat_template_to_input,
        problem_field=script_args.problem_field,
        solution_field=script_args.solution_field,
        input_field=script_args.input_field,
        output_field=script_args.output_field,
        draft_field=script_args.draft_field,
        corrector_mode=script_args.corrector_mode,
        teacher_draft_field=script_args.teacher_draft_field,
        opsd_loss_weight=script_args.opsd_loss_weight,
        sft_loss_weight=script_args.sft_loss_weight,
        use_muon=script_args.use_muon,
        muon_momentum=script_args.muon_momentum,
        muon_adjust_lr_fn=script_args.muon_adjust_lr_fn,
        teacher_guidance_mode=script_args.teacher_guidance_mode,
        teacher_reference_noise=script_args.teacher_reference_noise,
        teacher_reference_noise_std=script_args.teacher_reference_noise_std,
        reference_noise_on_prob=script_args.reference_noise_on_prob,
        teacher_reference_attn_bias=script_args.teacher_reference_attn_bias,
        teacher_reference_attn_bias_start=script_args.teacher_reference_attn_bias_start,
        teacher_ref_attn_bias_end=script_args.teacher_ref_attn_bias_end,
        teacher_ref_attn_bias_random=script_args.teacher_ref_attn_bias_random,
        student_ref_attn_bias_start=script_args.student_ref_attn_bias_start,
        student_ref_attn_bias_end=script_args.student_ref_attn_bias_end,
        student_ref_anneal_ratio=script_args.student_ref_anneal_ratio,
        adaptive_ref_stages=script_args.adaptive_ref_stages,
        adaptive_teacher_bias_step=script_args.adaptive_teacher_bias_step,
        adaptive_loss_ema_decay=script_args.adaptive_loss_ema_decay,
        adaptive_loss_tol=script_args.adaptive_loss_tol,
        teacher_meta_field=script_args.teacher_meta_field,
        teacher_meta_attn_bias_value=script_args.teacher_meta_attn_bias_value,
    )

    if training_args.eval_strategy != "no":
        from trl import LogCompletionsCallback

        generation_config = GenerationConfig(
            max_new_tokens=training_args.max_completion_length,
            do_sample=True,
            temperature=training_args.temperature,
        )
        completions_callback = LogCompletionsCallback(trainer, generation_config, num_prompts=8)
        trainer.add_callback(completions_callback)

    trainer.train()

    trainer.save_model(training_args.output_dir)

    eval_handoff = os.environ.get("OPSD_EVAL_HANDOFF")
    if eval_handoff and trainer.is_world_process_zero():
        global_step = trainer.state.global_step
        output_dir = Path(training_args.output_dir).resolve()
        checkpoint = output_dir / f"checkpoint-{global_step}"
        if not (checkpoint / "adapter_config.json").is_file() or not any(
            (checkpoint / filename).is_file() for filename in ("adapter_model.safetensors", "adapter_model.bin")
        ):
            raise RuntimeError(f"Final checkpoint does not contain a complete LoRA adapter: {checkpoint}")

        run = wandb.run
        eval_info = (
            str(output_dir),
            str(global_step),
            model_args.model_name_or_path,
            getattr(run, "project", None) or training_args.wandb_project or "",
            getattr(run, "entity", None) or training_args.wandb_entity or "",
            getattr(run, "id", None) or "",
        )
        Path(eval_handoff).write_text("\n".join(eval_info) + "\n", encoding="utf-8")
