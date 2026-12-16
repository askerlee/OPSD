import json
import re
from pathlib import Path

import yaml


def find_training_run(experiment_dir, wandb_dirs):
    experiment_dir = experiment_dir.resolve()
    candidates = sorted(
        (run for directory in wandb_dirs for run in directory.glob("run-*")),
        key=lambda run: run.name,
        reverse=True,
    )
    for candidate in candidates:
        match = re.fullmatch(r"run-\d{8}_\d{6}-(.+)", candidate.name)
        if not match:
            continue
        files = candidate / "files"
        try:
            config = yaml.safe_load((files / "config.yaml").read_text(encoding="utf-8"))
            output_dir = Path(config["output_dir"]["value"])
            metadata = json.loads((files / "wandb-metadata.json").read_text(encoding="utf-8"))
            if not isinstance(metadata, dict) or str(metadata.get("program", "")).endswith("evaluate_math.py"):
                continue
            if not output_dir.is_absolute():
                output_dir = Path(metadata["root"]) / output_dir
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
            continue
        if output_dir.resolve() == experiment_dir:
            return match.group(1)
    return None