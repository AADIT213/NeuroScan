import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from neuroscan.data.dataset import EXPECTED_LABELS
from neuroscan.data.loaders import (
    DataLoaderConfig,
    create_train_val_test_loaders,
)
from neuroscan.ml.models.factory import build_model
from neuroscan.ml.training.checkpointing import (
    load_checkpoint,
    model_config_from_checkpoint,
)
from neuroscan.ml.training.trainer import resolve_device


CHECKPOINT = Path(
    "artifacts/experiments/"
    "resnet18_partial_ft_v1_20261202/best_model.pt"
)

MANIFEST = Path(
    "reports/canonical-manifest/canonical_manifest.csv"
)

SPLIT = Path(
    "reports/canonical-manifest/train_val_split.json"
)

IMAGE_ROOT = Path("data/raw")
OUTPUT_DIR = Path("reports/calibration")

NUM_BINS = 15


def expected_calibration_error(confidence, correctness, bins=15):
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    bin_results = []

    for i in range(bins):
        lower = edges[i]
        upper = edges[i + 1]

        if i == bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)

        count = int(mask.sum())

        if count == 0:
            continue

        avg_confidence = float(confidence[mask].mean())
        accuracy = float(correctness[mask].mean())

        ece += (count / len(confidence)) * abs(
            accuracy - avg_confidence
        )

        bin_results.append({
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "count": count,
            "mean_confidence": avg_confidence,
            "accuracy": accuracy,
        })

    return float(ece), bin_results


def multiclass_brier_score(probabilities, labels):
    targets = np.eye(probabilities.shape[1])[labels]
    return float(np.mean(np.sum((probabilities - targets) ** 2, axis=1)))


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    for path in [MANIFEST, SPLIT]:
        if not path.is_file():
            raise FileNotFoundError(path)

    device = resolve_device("cpu")

    print("Loading canonical validation split...")

    _, val_loader, _ = create_train_val_test_loaders(
        str(MANIFEST),
        str(IMAGE_ROOT),
        split_manifest_path=str(SPLIT),
        loader_config=DataLoaderConfig(
            batch_size=16,
            num_workers=0,
        ),
    )

    print("Loading original ResNet18 checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    model = build_model(
        model_config_from_checkpoint(checkpoint)
    ).to(device)

    load_checkpoint(
        CHECKPOINT,
        model=model,
        map_location=device,
    )

    model.eval()

    all_probabilities = []
    all_labels = []

    print("Collecting validation probabilities...")

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)

            logits = model(images)
            probabilities = F.softmax(logits, dim=1)

            all_probabilities.append(
                probabilities.cpu().numpy()
            )
            all_labels.append(labels.numpy())

    probabilities = np.concatenate(all_probabilities, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correctness = (predictions == labels).astype(float)

    class_names = [
        name for name, _ in sorted(
            EXPECTED_LABELS.items(),
            key=lambda item: item[1],
        )
    ]

    top_ece, top_bins = expected_calibration_error(
        confidence,
        correctness,
        NUM_BINS,
    )

    overall_brier = multiclass_brier_score(
        probabilities,
        labels,
    )

    per_class = {}

    for class_index, class_name in enumerate(class_names):
        class_probability = probabilities[:, class_index]
        class_target = (labels == class_index).astype(float)

        class_ece, class_bins = expected_calibration_error(
            class_probability,
            class_target,
            NUM_BINS,
        )

        class_brier = float(
            np.mean((class_probability - class_target) ** 2)
        )

        per_class[class_name] = {
            "one_vs_rest_ece": class_ece,
            "one_vs_rest_brier": class_brier,
            "mean_probability": float(class_probability.mean()),
            "actual_prevalence": float(class_target.mean()),
            "reliability_bins": class_bins,
        }

    results = {
        "checkpoint": str(CHECKPOINT),
        "evaluation_split": "canonical_validation",
        "sample_count": int(len(labels)),
        "class_order": class_names,
        "metrics": {
            "top_label_ece": top_ece,
            "multiclass_brier_score": overall_brier,
            "mean_top_label_confidence": float(confidence.mean()),
            "accuracy": float(correctness.mean()),
            "num_bins": NUM_BINS,
        },
        "top_label_reliability_bins": top_bins,
        "per_class": per_class,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = OUTPUT_DIR / "calibration_results.json"

    json_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    def plot_reliability(ax, probs, targets, title):
        ece, bins_data = expected_calibration_error(
            probs, targets, NUM_BINS
        )

        x = [item["mean_confidence"] for item in bins_data]
        y = [item["accuracy"] for item in bins_data]
        sizes = [item["count"] for item in bins_data]

        ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
        ax.plot(x, y, marker="o", label="Observed calibration")
        ax.set_title(f"{title}\nECE = {ece:.4f}")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plot_reliability(
        axes[0, 0],
        confidence,
        correctness,
        "Top-label calibration",
    )

    for index, class_name in enumerate(class_names):
        row = 0 if index < 2 else 1
        col = index + 1 if index < 2 else index - 1

        plot_reliability(
            axes[row, col],
            probabilities[:, index],
            (labels == index).astype(float),
            class_name,
        )

    axes[1, 2].axis("off")

    fig.suptitle(
        "NeuroScan — ResNet18 Validation Calibration",
        fontsize=15,
    )
    fig.tight_layout()

    plot_path = OUTPUT_DIR / "reliability_diagram.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\n========== CALIBRATION RESULTS ==========")
    print("Validation samples:", len(labels))
    print("Accuracy:", results["metrics"]["accuracy"])
    print("Mean confidence:", results["metrics"]["mean_top_label_confidence"])
    print("Top-label ECE:", top_ece)
    print("Multiclass Brier:", overall_brier)

    print("\nPer-class results:")

    for name, values in per_class.items():
        print(
            f"{name}: "
            f"ECE={values['one_vs_rest_ece']:.5f}, "
            f"Brier={values['one_vs_rest_brier']:.5f}"
        )

    print("\nJSON saved:", json_path.resolve())
    print("Reliability diagram saved:", plot_path.resolve())


if __name__ == "__main__":
    main()
