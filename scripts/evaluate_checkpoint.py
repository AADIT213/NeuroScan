"""Explicit CLI entry point to evaluate a checkpoint on the held-out test set."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from neuroscan.data.loaders import DataLoaderConfig, create_train_val_test_loaders
from neuroscan.data.splits import compute_file_sha256
from neuroscan.ml.evaluation.evaluator import evaluate_model
from neuroscan.ml.models.factory import build_model
from neuroscan.ml.training.artifacts import write_confusion_matrix_svg, write_json_artifact
from neuroscan.ml.training.checkpointing import load_checkpoint, model_config_from_checkpoint
from neuroscan.ml.training.trainer import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a selected NeuroScan checkpoint on the held-out test set."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/canonical-manifest/canonical_manifest.csv"),
    )
    parser.add_argument("--image-root", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("reports/canonical-manifest/train_val_split.json"),
        help="Saved train/validation split used by the experiment.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_evaluation_model(
    checkpoint_path: Path, target_device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Reconstruct the checkpoint architecture before loading its weights."""
    checkpoint = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary payload.")
    model = build_model(model_config_from_checkpoint(checkpoint)).to(target_device)
    return model, load_checkpoint(checkpoint_path, model=model, map_location=target_device)


def write_final_evaluation_artifacts(
    *,
    metrics: dict[str, Any],
    checkpoint: dict[str, Any],
    checkpoint_path: Path,
    manifest_path: Path,
    split_manifest_path: Path,
    output_path: Path,
) -> None:
    """Write auditable held-out test artifacts next to the metric report."""
    write_json_artifact(metrics, output_path)
    write_confusion_matrix_svg(
        metrics,
        output_path.with_name("test_confusion_matrix.svg"),
        "Held-out test confusion matrix",
    )
    table = ["| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for label, values in metrics["per_class"].items():
        table.append(
            f"| {label} | {values['precision']:.4f} | {values['recall']:.4f} | "
            f"{values['f1']:.4f} | {values['support']} |"
        )
    summary = [
        "# Held-out test classification report",
        "",
        f"Samples: {metrics['num_samples']}",
        f"Accuracy: {metrics['accuracy']:.4f}",
        f"Macro precision: {metrics['macro_precision']:.4f}",
        f"Macro recall: {metrics['macro_recall']:.4f}",
        f"Macro F1: {metrics['macro_f1']:.4f}",
        "",
        *table,
        "",
    ]
    output_path.with_name("test_classification_report.md").write_text(
        "\n".join(summary), encoding="utf-8"
    )

    model_config = model_config_from_checkpoint(checkpoint)
    metadata = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "evaluation_split": "held_out_test",
        "checkpoint": checkpoint_path.name,
        "experiment_id": checkpoint_path.parent.name,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "best_validation_accuracy": checkpoint.get("best_val_accuracy"),
        "model_config": model_config.__dict__,
        "manifest_sha256": compute_file_sha256(manifest_path),
        "split_manifest_sha256": compute_file_sha256(split_manifest_path),
        "metrics": metrics,
        "selection_note": (
            "This checkpoint was selected on validation performance before this one-time "
            "held-out test evaluation; test results were not used for tuning."
        ),
    }
    write_json_artifact(metadata, output_path.with_name("test_evaluation_metadata.json"))

    card = [
        "# NeuroScan — Final held-out test model card",
        "",
        "> Educational and research prototype only. Not for clinical diagnosis, treatment, or "
        "triage.",
        "",
        "## Evaluation identity",
        f"- **Experiment ID:** {checkpoint_path.parent.name}",
        f"- **Architecture:** {model_config.architecture}",
        f"- **Checkpoint:** `{checkpoint_path.name}`",
        f"- **Selected epoch:** {checkpoint.get('epoch')}",
        f"- **Test samples:** {metrics['num_samples']}",
        "",
        "## Held-out test metrics",
        f"- **Accuracy:** {metrics['accuracy']:.4f}",
        f"- **Macro Precision:** {metrics['macro_precision']:.4f}",
        f"- **Macro Recall:** {metrics['macro_recall']:.4f}",
        f"- **Macro F1:** {metrics['macro_f1']:.4f}",
        "",
        "## Per-class performance",
        *table,
        "",
        "## Limitations",
        "- The test result was not used for tuning or model selection.",
        "- Patient-level independence has not been established in the source dataset.",
        "- Raw Softmax scores are not calibrated probabilities and are not diagnostic evidence.",
        "",
    ]
    output_path.with_name("test_model_card.md").write_text("\n".join(card), encoding="utf-8")


def main() -> None:
    args = parse_args()
    target_device = resolve_device(args.device)
    _, _, test_loader = create_train_val_test_loaders(
        args.manifest,
        args.image_root,
        split_manifest_path=args.split_manifest,
        loader_config=DataLoaderConfig(batch_size=args.batch_size, num_workers=0),
    )
    model, checkpoint = load_evaluation_model(args.checkpoint, target_device)
    metrics = evaluate_model(model, test_loader, device=target_device)
    print(json.dumps(metrics, indent=2))
    if args.output is not None:
        write_final_evaluation_artifacts(
            metrics=metrics,
            checkpoint=checkpoint,
            checkpoint_path=args.checkpoint,
            manifest_path=args.manifest,
            split_manifest_path=args.split_manifest,
            output_path=args.output,
        )
        print(f"Saved test metrics to {args.output}")


if __name__ == "__main__":
    main()
