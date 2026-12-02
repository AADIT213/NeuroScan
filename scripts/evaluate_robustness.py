import json
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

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
    "artifacts/experiments/resnet18_partial_ft_v1_20261202/best_model.pt"
)
MANIFEST = "reports/canonical-manifest/canonical_manifest.csv"
SPLIT = "reports/canonical-manifest/train_val_split.json"
IMAGE_ROOT = "data/raw"
OUTPUT_DIR = Path("reports/robustness")

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# ImageNet normalization standard deviations.
# Brightness shifts are converted from pixel intensity to normalized tensor scale.
CHANNEL_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def perturb_images(images, condition):
    images = images.clone()
    std = CHANNEL_STD.to(images.device, dtype=images.dtype)

    if condition == "brightness_minus":
        images -= 0.15 / std
    elif condition == "brightness_plus":
        images += 0.15 / std
    elif condition == "contrast_low":
        mean = images.mean(dim=(2, 3), keepdim=True)
        images = mean + 0.70 * (images - mean)
    elif condition == "contrast_high":
        mean = images.mean(dim=(2, 3), keepdim=True)
        images = mean + 1.30 * (images - mean)
    elif condition == "gaussian_noise":
        generator = torch.Generator(device=images.device)
        generator.manual_seed(42)
        noise = torch.randn(
            images.shape,
            generator=generator,
            device=images.device,
            dtype=images.dtype,
        )
        images += noise * 0.08
    elif condition == "blur":
        images = F.avg_pool2d(
            images, kernel_size=3, stride=1, padding=1
        )

    return images


def calculate_metrics(labels, predictions, clean_predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(labels, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "prediction_agreement_with_clean": float(
            np.mean(np.array(predictions) == np.array(clean_predictions))
        ),
    }


def main():
    device = resolve_device("cpu")
    print("Device:", device)

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    _, val_loader, _ = create_train_val_test_loaders(
        MANIFEST,
        IMAGE_ROOT,
        split_manifest_path=SPLIT,
        loader_config=DataLoaderConfig(
            batch_size=16,
            num_workers=0,
        ),
    )

    checkpoint = torch.load(
        CHECKPOINT, map_location=device, weights_only=False
    )
    model = build_model(model_config_from_checkpoint(checkpoint)).to(device)
    load_checkpoint(CHECKPOINT, model=model, map_location=device)
    model.eval()

    conditions = [
        "clean",
        "brightness_minus",
        "brightness_plus",
        "contrast_low",
        "contrast_high",
        "gaussian_noise",
        "blur",
    ]

    all_labels = []
    predictions = {name: [] for name in conditions}

    print("\nRunning robustness evaluation...")

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(val_loader):
            images = images.to(device)
            labels_np = labels.numpy()
            all_labels.extend(labels_np.tolist())

            for condition in conditions:
                test_images = (
                    images if condition == "clean"
                    else perturb_images(images, condition)
                )

                logits = model(test_images)
                predicted = torch.argmax(logits, dim=1)

                predictions[condition].extend(
                    predicted.cpu().numpy().tolist()
                )

            if (batch_index + 1) % 10 == 0:
                print("Processed batches:", batch_index + 1)

    clean_predictions = predictions["clean"]
    results = {}

    for condition in conditions:
        results[condition] = calculate_metrics(
            all_labels,
            predictions[condition],
            clean_predictions,
        )

    output = {
        "checkpoint": str(CHECKPOINT),
        "evaluation_split": "canonical_validation",
        "sample_count": len(all_labels),
        "class_order": CLASS_NAMES,
        "conditions": results,
        "notes": [
            "No model retraining was performed.",
            "The canonical test split was not used.",
            "Perturbations were applied to preprocessed normalized tensors.",
            "Brightness conversion assumes ImageNet channel standard deviations.",
            "These are controlled perturbation experiments, not clinical robustness validation.",
        ],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "robustness_results.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\n========== ROBUSTNESS RESULTS ==========")
    print("Validation samples:", len(all_labels))

    for condition, metrics in results.items():
        print(f"\n{condition.upper()}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.5f}")

    print("\nResults saved:", output_path.resolve())


if __name__ == "__main__":
    main()
