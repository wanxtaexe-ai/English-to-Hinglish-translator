"""Future GPU training pipeline scaffold with runnable local --dry-run validation.

Note: Actual neural fine-tuning requires external GPU compute and Hugging Face
model weights, which are NOT available inside the current Arena sandbox.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hinglish.data.pipeline import format_for_training, load_jsonl, validate_records

REQUIRED_CONFIG_KEYS = {
    "experiment_name",
    "architecture_type",
    "base_model_id",
    "training_format",
    "hyperparameters",
    "export_target",
}


@dataclass(slots=True)
class DryRunReport:
    config_valid: bool
    experiment_name: str
    architecture_type: str
    base_model_id: str
    torch_installed: bool
    cuda_available: bool
    can_train_here: bool
    dataset_summary: dict[str, Any] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    sample_formatted_prompt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_training_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    missing = REQUIRED_CONFIG_KEYS - set(cfg.keys())
    if missing:
        raise ValueError(f"Training config missing required keys: {sorted(missing)}")
    if cfg["architecture_type"] not in {"causal_lora", "seq2seq"}:
        raise ValueError(f"Unsupported architecture_type: {cfg['architecture_type']}")
    return cfg


def check_training_environment() -> tuple[bool, bool]:
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        return False, False
    import torch  # type: ignore[import-not-found]

    return True, bool(torch.cuda.is_available())


def dry_run_training(
    config_path: str | Path,
    dataset_path: str | Path | None = None,
) -> DryRunReport:
    """Validate training configuration, dataset readiness, and hardware constraints without training."""
    cfg = load_training_config(config_path)
    torch_installed, cuda_available = check_training_environment()
    issues: list[str] = []

    if not torch_installed:
        issues.append("PyTorch is not installed in this environment (expected in zero-dependency sandbox).")
    if not cuda_available:
        issues.append("No CUDA GPU detected. Fine-tuning must be executed on external GPU hardware.")

    dataset_summary: dict[str, Any] = {}
    sample_prompt = ""
    if dataset_path is not None:
        recs = load_jsonl(dataset_path)
        val = validate_records(recs)
        dataset_summary = val.to_dict()
        if val.invalid_records > 0:
            issues.append(f"Dataset contains {val.invalid_records} invalid record(s).")
        if recs:
            formatted = format_for_training(recs[0], format_type=cfg["training_format"])
            sample_prompt = formatted.get("prompt") or formatted.get("input_text") or ""

    can_train = torch_installed and cuda_available and (not dataset_path or dataset_summary.get("invalid_records", 0) == 0)

    return DryRunReport(
        config_valid=True,
        experiment_name=str(cfg["experiment_name"]),
        architecture_type=str(cfg["architecture_type"]),
        base_model_id=str(cfg["base_model_id"]),
        torch_installed=torch_installed,
        cuda_available=cuda_available,
        can_train_here=can_train,
        dataset_summary=dataset_summary,
        issues=issues,
        sample_formatted_prompt=sample_prompt,
    )


def run_training(config_path: str | Path, dataset_path: str | Path) -> None:
    """Entrypoint for future GPU fine-tuning on external compute."""
    report = dry_run_training(config_path, dataset_path)
    if not report.can_train_here:
        raise RuntimeError(
            "Cannot start neural training in the current environment:\n- "
            + "\n- ".join(report.issues)
        )
    raise NotImplementedError(
        "External GPU fine-tuning hook is ready to connect once training datasets and GPU runtime are provisioned."
    )
