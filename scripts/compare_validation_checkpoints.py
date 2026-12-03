
import argparse
import json
from pathlib import Path

import torch

from neuroscan.data.loaders import (
    DataLoaderConfig,
    create_train_val_test_loaders,
)
from neuroscan.ml.evaluation.evaluator import evaluate_model
from neuroscan.ml.models.factory import build_model
from neuroscan.ml.training.checkpointing import (
    load_checkpoint,
    model_config_from_checkpoint,
)
from neuroscan.ml.training.trainer import resolve_device


def evaluate_checkpoint(path, loader, device):
    checkpoint = torch.load(
        path, map_location=device, weights_only=False
    )

    model = build_model(
        model_config_from_checkpoint(checkpoint)
    ).to(device)

    load_checkpoint(path, model=model, map_location=device)

    return evaluate_model(model, loader, device=device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = resolve_device(args.device)

    _, val_loader, _ = create_train_val_test_loaders(
        "reports/canonical-manifest/canonical_manifest.csv",
        "data/raw",
        split_manifest_path="reports/canonical-manifest/train_val_split.json",
        loader_config=DataLoaderConfig(
            batch_size=16,
            num_workers=0,
        ),
    )

    experiments = {
        "original": Path(
            "artifacts/experiments/"
            "resnet18_partial_ft_v1_20261202/best_model.pt"
        ),
        "brightness_augmented": Path(
            "artifacts/experiments/"
            "resnet18_partial_ft_aug_v1/best_model.pt"
        ),
    }

    results = {}

    for name, checkpoint_path in experiments.items():
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        print(f"\nEvaluating: {name}")

        results[name] = evaluate_checkpoint(
            checkpoint_path, val_loader, device
        )

        print(json.dumps(results[name], indent=2))

    output_dir = Path("reports/validation-comparison")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "comparison.json"
    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(f"\nComparison saved to: {output_path}")


if __name__ == "__main__":
    main()
