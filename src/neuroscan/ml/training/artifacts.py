"""Experiment artifact writers (history, metrics, metadata, model card)."""
# SVG strings are intentionally kept as single lines for readable output files.
# ruff: noqa: E501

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
        "val_glioma_recall",
        "val_selection_score",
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
    pretrained_loaded: bool | None = None,
    pretrained_error: str | None = None,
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
        "optimizer": training_config.optimizer,
        "scheduler": training_config.scheduler,
        "augmentation": training_config.augmentation,
        "class_weights": training_config.class_weights,
        "early_stopping_patience": training_config.early_stopping_patience,
        "backbone_learning_rate": training_config.backbone_learning_rate,
        "head_learning_rate": training_config.head_learning_rate,
        "pretrained_requested": training_config.model.pretrained,
        "pretrained_loaded": pretrained_loaded,
        "pretrained_error": pretrained_error,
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


def write_evaluation_visuals(
    history: list[dict[str, Any]], metrics: dict[str, Any], output_dir: Path
) -> None:
    """Write dependency-free SVG curves and a labeled confusion matrix."""
    output_dir.mkdir(parents=True, exist_ok=True)
    width, height, left, top, right, bottom = 900, 500, 75, 45, 30, 65

    def line_chart(path: Path, title: str, keys: tuple[str, str], labels: tuple[str, str]) -> None:
        values = [[float(row[key]) for row in history] for key in keys]
        all_values = [item for series in values for item in series]
        low, high = min(all_values), max(all_values)
        if high == low:
            high = low + 1.0

        def point(index: int, value: float) -> tuple[float, float]:
            x = left + (width - left - right) * index / max(1, len(history) - 1)
            y = top + (height - top - bottom) * (high - value) / (high - low)
            return x, y

        colors = ("#25c5e8", "#f0b429")
        paths = []
        for series, color in zip(values, colors, strict=True):
            coords = " ".join(
                f"{point(i, value)[0]:.1f},{point(i, value)[1]:.1f}"
                for i, value in enumerate(series)
            )
            paths.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{coords}"/>'
            )
        legend = "".join(
            f'<text x="{left + i * 150}" y="25" fill="{color}" font-size="14">{label}</text>'
            for i, (label, color) in enumerate(zip(labels, colors, strict=True))
        )
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="#08111f"/><text x="{left}" y="22" fill="#e7eef7" font-size="18">{title}</text>{legend}<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#637083"/><line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#637083"/>{"".join(paths)}<text x="{left}" y="{height - 20}" fill="#94a3b8" font-size="12">Epoch</text></svg>'
        path.write_text(svg, encoding="utf-8")

    line_chart(
        output_dir / "loss_curve.svg",
        "Training vs validation loss",
        ("train_loss", "val_loss"),
        ("train", "validation"),
    )
    line_chart(
        output_dir / "accuracy_curve.svg",
        "Training vs validation accuracy",
        ("train_accuracy", "val_accuracy"),
        ("train", "validation"),
    )

    labels = [
        name for name, _ in sorted(metrics["class_mapping"].items(), key=lambda item: item[1])
    ]
    matrix = metrics["confusion_matrix"]
    cell = 90
    svg_width = 180 + cell * len(labels)
    svg_height = 150 + cell * len(labels)
    cells = []
    max_count = max(max(row) for row in matrix) or 1
    for row, row_values in enumerate(matrix):
        for col, count in enumerate(row_values):
            intensity = int(45 + 170 * count / max_count)
            x, y = 120 + col * cell, 55 + row * cell
            cells.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="rgb(20,{intensity},190)"/><text x="{x + cell / 2}" y="{y + cell / 2 + 6}" text-anchor="middle" fill="white">{count}</text>'
            )
    headings = "".join(
        f'<text x="{120 + i * cell + cell / 2}" y="42" text-anchor="middle" fill="#e7eef7" font-size="12">{label}</text>'
        for i, label in enumerate(labels)
    )
    row_headings = "".join(
        f'<text x="112" y="{55 + i * cell + cell / 2 + 4}" text-anchor="end" fill="#e7eef7" font-size="12">{label}</text>'
        for i, label in enumerate(labels)
    )
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_width}" height="{svg_height}"><rect width="100%" height="100%" fill="#08111f"/><text x="20" y="22" fill="#e7eef7" font-size="18">Validation confusion matrix</text>{headings}{row_headings}{"".join(cells)}</svg>'
    (output_dir / "validation_confusion_matrix.svg").write_text(svg, encoding="utf-8")


def write_confusion_matrix_svg(metrics: dict[str, Any], output_path: Path, title: str) -> None:
    """Write a readable labeled confusion matrix for an evaluation split."""
    labels = [
        name for name, _ in sorted(metrics["class_mapping"].items(), key=lambda item: item[1])
    ]
    matrix = metrics["confusion_matrix"]
    cell = 90
    width, height = 180 + cell * len(labels), 150 + cell * len(labels)
    peak = max(max(row) for row in matrix) or 1
    cells = []
    for row, values in enumerate(matrix):
        for col, count in enumerate(values):
            x, y = 120 + col * cell, 55 + row * cell
            intensity = int(45 + 170 * count / peak)
            cells.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="rgb(20,{intensity},190)"/><text x="{x + cell / 2}" y="{y + cell / 2 + 6}" text-anchor="middle" fill="white">{count}</text>'
            )
    headings = "".join(
        f'<text x="{120 + i * cell + cell / 2}" y="42" text-anchor="middle" fill="#e7eef7" font-size="12">{label}</text>'
        for i, label in enumerate(labels)
    )
    rows = "".join(
        f'<text x="112" y="{55 + i * cell + cell / 2 + 4}" text-anchor="end" fill="#e7eef7" font-size="12">{label}</text>'
        for i, label in enumerate(labels)
    )
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="#08111f"/><text x="20" y="22" fill="#e7eef7" font-size="18">{title}</text>{headings}{rows}{"".join(cells)}</svg>'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(svg, encoding="utf-8")
