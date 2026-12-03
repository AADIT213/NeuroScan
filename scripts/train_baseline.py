"""CLI entry point to train or resume the NeuroScan four-class baseline CNN."""

import argparse
import json
from pathlib import Path

from neuroscan.data.loaders import DataLoaderConfig, create_train_val_test_loaders
from neuroscan.data.preprocessing import PreprocessingConfig
from neuroscan.data.splits import compute_file_sha256
from neuroscan.ml.config import ModelConfig, TrainingConfig
from neuroscan.ml.models.factory import build_model
from neuroscan.ml.training.trainer import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or resume the NeuroScan four-class baseline CNN."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training_baseline.json"),
        help="Path to training configuration JSON.",
    )
    parser.add_argument("--manifest", type=Path, help="Override canonical manifest path.")
    parser.add_argument("--split-manifest", type=Path, help="Override split manifest path.")
    parser.add_argument("--image-root", type=Path, help="Override image root directory.")
    parser.add_argument("--output-dir", type=Path, help="Override experiment output directory.")
    parser.add_argument("--experiment-id", type=str, help="Explicit experiment ID.")
    parser.add_argument("--epochs", type=int, help="Override number of training epochs.")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Path to a checkpoint (.pt) to resume training from.",
    )
    parser.add_argument("--device", type=str, default=None, help="Device ('cpu' or 'cuda').")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = json.loads(args.config.read_text(encoding="utf-8"))

    manifest_path = args.manifest or Path(raw["manifest_path"])
    split_path = args.split_manifest or Path(raw["split_manifest_path"])
    image_root = args.image_root or Path(raw["image_root"])
    output_dir = args.output_dir or Path(raw["output_dir"])

    model_raw = raw.get("model", {})
    model_cfg = ModelConfig(
        architecture=model_raw.get("architecture", "BaselineCNN"),
        num_classes=int(model_raw.get("num_classes", 4)),
        in_channels=int(model_raw.get("in_channels", 3)),
        input_size=int(model_raw.get("input_size", 224)),
        channels=tuple(model_raw.get("channels", [32, 64, 128, 256])),
        dropout=float(model_raw.get("dropout", 0.3)),
        pretrained=bool(model_raw.get("pretrained", False)),
        freeze_backbone=bool(model_raw.get("freeze_backbone", False)),
        unfreeze_layer4=bool(model_raw.get("unfreeze_layer4", False)),
    )
    train_cfg = TrainingConfig(
        epochs=args.epochs if args.epochs is not None else int(raw.get("epochs", 10)),
        learning_rate=float(raw.get("learning_rate", 1e-3)),
        weight_decay=float(raw.get("weight_decay", 1e-4)),
        seed=int(raw.get("seed", 42)),
        use_scheduler=bool(raw.get("use_scheduler", True)),
        grad_clip_norm=raw.get("grad_clip_norm", 1.0),
        deterministic=bool(raw.get("deterministic", True)),
        model=model_cfg,
        optimizer=str(raw.get("optimizer", "AdamW")),
        scheduler=str(
            raw.get("scheduler", "CosineAnnealingLR" if raw.get("use_scheduler", True) else "None")
        ),
        augmentation=bool(raw.get("augmentation", True)),
        class_weights=tuple(raw["class_weights"]) if raw.get("class_weights") else None,
        early_stopping_patience=raw.get("early_stopping_patience"),
        backbone_learning_rate=raw.get("backbone_learning_rate"),
        head_learning_rate=raw.get("head_learning_rate"),
    )

    loader_cfg = DataLoaderConfig(
        batch_size=int(raw.get("batch_size", 32)),
        num_workers=int(raw.get("num_workers", 0)),
        seed=train_cfg.seed,
        val_fraction=float(raw.get("val_fraction", 0.2)),
        preprocessing=PreprocessingConfig(
            image_size=model_cfg.input_size,
            horizontal_flip_probability=0.5 if bool(raw.get("augmentation", True)) else 0.0,
            rotation_degrees=10.0 if bool(raw.get("augmentation", True)) else 0.0,
            brightness_jitter=float(raw.get("brightness_jitter", 0.0)),
        ),
    )
    train_loader, val_loader, _ = create_train_val_test_loaders(
        manifest_path,
        image_root,
        split_manifest_path=split_path if split_path.is_file() else None,
        loader_config=loader_cfg,
    )

    model = build_model(model_cfg)
    result = train_model(
        model,
        train_loader,
        val_loader,
        config=train_cfg,
        output_dir=output_dir,
        experiment_id=args.experiment_id,
        resume_from=args.resume_from,
        device=args.device,
        preprocessing_config=loader_cfg.preprocessing,
        manifest_checksum=compute_file_sha256(manifest_path),
        split_checksum=compute_file_sha256(split_path) if split_path.is_file() else None,
    )
    print(f"Experiment saved to: {result['experiment_dir']}")
    print(
        f"Best val accuracy: {result['best_val_accuracy']:.4f} "
        f"(epoch {result['best_epoch']})"
    )


if __name__ == "__main__":
    main()
