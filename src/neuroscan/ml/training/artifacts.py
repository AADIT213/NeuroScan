"""Experiment artifact writers (history, metrics, metadata, model card)."""

import csv
import json
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from neuroscan.data.dataset import EXPECTED_LABELS
from neuroscan.data.preprocessing import PreprocessingConfig
from neuroscan.ml.config import TrainingConfig


def write_training_history(history: list[dict[str, Any]], output_path: Path) -> Path:
    """Write per-epoch training/validation history to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "val_macro_f1",
        "learning_rate",
        "epoch_seconds",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    return output_path


def write_json_artifact(data: dict[str, Any], output_path: Path) -> Path:
    """Write formatted JSON artifact."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return output_path


def build_experiment_metadata(
    *,
    experiment_id: str,
    training_config: TrainingConfig,
    preprocessing_config: PreprocessingConfig,
    batch_size: int,
    device: str,
    manifest_checksum: str | None,
    split_checksum: str | None,
    train_count: int,
    val_count: int,
    best_val_accuracy: float,
    best_epoch: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Build structured experiment metadata dictionary."""
    return {
        "experiment_id": experiment_id,
        "created_at": datetime.now(UTC).isoformat(),
        "architecture": training_config.model.architecture,
        "model_config": asdict(training_config.model),
        "class_mapping": dict(EXPECTED_LABELS),
        "input_dimensions": [
            training_config.model.in_channels,
            training_config.model.input_size,
            training_config.model.input_size,
        ],
        "preprocessing_config": asdict(preprocessing_config),
        "training_seed": training_config.seed,
        "optimizer": "AdamW",
        "learning_rate": training_config.learning_rate,
        "weight_decay": training_config.weight_decay,
        "batch_size": batch_size,
        "epochs": training_config.epochs,
        "dataset_manifest_sha256": manifest_checksum,
        "split_manifest_sha256": split_checksum,
        "counts": {"train": train_count, "val": val_count},
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "device": device,
        "best_val_accuracy": best_val_accuracy,
        "best_epoch": best_epoch,
        "elapsed_seconds": round(elapsed_seconds, 3),
    }


def write_model_card(
    metadata: dict[str, Any],
    val_metrics: dict[str, Any],
    output_path: Path,
) -> Path:
    """Generate a populated educational model_card.md for the experiment."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = f"""# NeuroScan — Experiment Model Card

> Educational and research prototype only. Not for clinical diagnosis, treatment, or triage.

## Model identity
- **Experiment ID:** {metadata["experiment_id"]}
- **Architecture:** {metadata["architecture"]}
- **PyTorch version:** {metadata["pytorch_version"]}
- **Python version:** {metadata["python_version"]}
- **Created at:** {metadata["created_at"]}

## Data & Splits
- **Class mapping:** `{metadata["class_mapping"]}`
- **Train samples:** {metadata["counts"]["train"]}
- **Validation samples:** {metadata["counts"]["val"]}
- **Manifest SHA-256:** `{metadata["dataset_manifest_sha256"]}`
- **Split SHA-256:** `{metadata["split_manifest_sha256"]}`

## Training configuration
- **Seed:** {metadata["training_seed"]}
- **Optimizer:** {metadata["optimizer"]}
- **Learning rate:** {metadata["learning_rate"]}
- **Weight decay:** {metadata["weight_decay"]}
- **Batch size:** {metadata["batch_size"]}
- **Epochs:** {metadata["epochs"]}
- **Device:** {metadata["device"]}

## Validation evaluation (best checkpoint at epoch {metadata["best_epoch"]})
- **Accuracy:** {val_metrics["accuracy"]:.4f}
- **Macro Precision:** {val_metrics["macro_precision"]:.4f}
- **Macro Recall:** {val_metrics["macro_recall"]:.4f}
- **Macro F1:** {val_metrics["macro_f1"]:.4f}

## Limitations
- Raw Softmax outputs are not calibrated probabilities.
- Held-out test set is not used for model selection.
- Patient-level independence is not established in the source dataset.
"""
    output_path.write_text(content, encoding="utf-8")
    return output_path
