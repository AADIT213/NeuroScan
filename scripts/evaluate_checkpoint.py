"""Explicit CLI entry point to evaluate a checkpoint on the held-out test set."""
# ruff: noqa: E501

import argparse
import json
from pathlib import Path

from neuroscan.data.loaders import DataLoaderConfig, create_train_val_test_loaders
from neuroscan.ml.evaluation.evaluator import evaluate_model
from neuroscan.ml.models.cnn import BaselineCNN
from neuroscan.ml.training.artifacts import write_confusion_matrix_svg, write_json_artifact
from neuroscan.ml.training.checkpointing import load_checkpoint, model_config_from_checkpoint
from neuroscan.ml.training.trainer import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a selected NeuroScan checkpoint on the held-out test set."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the model checkpoint (.pt) to evaluate.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/canonical-manifest/canonical_manifest.csv"),
        help="Path to the canonical manifest.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("data/raw"),
        help="Path to image root directory.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size.")
    parser.add_argument("--device", type=str, default=None, help="Device ('cpu' or 'cuda').")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path for test metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_device = resolve_device(args.device)

    _, _, test_loader = create_train_val_test_loaders(
        args.manifest,
        args.image_root,
        loader_config=DataLoaderConfig(batch_size=args.batch_size, num_workers=0),
    )

    dummy = BaselineCNN()
    ckpt = load_checkpoint(args.checkpoint, model=dummy, map_location=target_device)
    model_cfg = model_config_from_checkpoint(ckpt)
    model = BaselineCNN(model_cfg).to(target_device)
    load_checkpoint(args.checkpoint, model=model, map_location=target_device)

    metrics = evaluate_model(model, test_loader, device=target_device)
    print(json.dumps(metrics, indent=2))
    if args.output is not None:
        write_json_artifact(metrics, args.output)
        write_confusion_matrix_svg(
            metrics,
            args.output.with_name("test_confusion_matrix.svg"),
            "Held-out test confusion matrix",
        )
        report = [
            "# Held-out test classification report",
            "",
            f"Samples: {metrics['num_samples']}",
            f"Accuracy: {metrics['accuracy']:.4f}",
            f"Macro precision: {metrics['macro_precision']:.4f}",
            f"Macro recall: {metrics['macro_recall']:.4f}",
            f"Macro F1: {metrics['macro_f1']:.4f}",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, values in metrics["per_class"].items():
            report.append(
                f"| {label} | {values['precision']:.4f} | {values['recall']:.4f} | {values['f1']:.4f} | {values['support']} |"
            )
        args.output.with_name("test_classification_report.md").write_text(
            "\n".join(report) + "\n", encoding="utf-8"
        )
        print(f"Saved test metrics to {args.output}")


if __name__ == "__main__":
    main()
