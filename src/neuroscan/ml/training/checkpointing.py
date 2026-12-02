"""Checkpoint saving and loading for reproducible training and resumption."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from neuroscan.ml.config import ModelConfig, TrainingConfig


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Any | None,
    epoch: int,
    best_val_accuracy: float,
    training_config: TrainingConfig,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save model, optimizer, scheduler, and training state to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "best_val_accuracy": best_val_accuracy,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "training_config": asdict(training_config),
        "model_config": asdict(training_config.model),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, target)
    return target


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint into model (and optionally optimizer/scheduler)."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if (
        scheduler is not None
        and checkpoint.get("scheduler_state_dict") is not None
    ):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint


def model_config_from_checkpoint(checkpoint: dict[str, Any]) -> ModelConfig:
    """Reconstruct ModelConfig from a loaded checkpoint dictionary."""
    raw = checkpoint.get("model_config", {})
    if "channels" in raw and isinstance(raw["channels"], list):
        raw = {**raw, "channels": tuple(raw["channels"])}
    raw.pop("architecture", None) if not raw.get("architecture") else None
    return ModelConfig(**raw)
