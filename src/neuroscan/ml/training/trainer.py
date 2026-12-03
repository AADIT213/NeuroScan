"""Reproducible training engine for NeuroScan baseline models."""

import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from neuroscan.data.preprocessing import PreprocessingConfig
from neuroscan.ml.config import TrainingConfig
from neuroscan.ml.evaluation.evaluator import evaluate_model
from neuroscan.ml.training.artifacts import (
    build_experiment_metadata,
    write_json_artifact,
    write_model_card,
    write_training_history,
)
from neuroscan.ml.training.checkpointing import load_checkpoint, save_checkpoint


def resolve_device(preferred: str | None = None) -> torch.device:
    """Resolve execution device (CUDA when available, otherwise CPU)."""
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_deterministic_seed(seed: int, *, deterministic: bool = True) -> None:
    """Configure Python, NumPy, and PyTorch seeds for reproducible execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: float | None,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        if grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    if total == 0:
        raise ValueError("Training DataLoader is empty.")
    return total_loss / total, correct / total


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    config: TrainingConfig | None = None,
    output_dir: str | Path = "artifacts/experiments",
    experiment_id: str | None = None,
    resume_from: str | Path | None = None,
    device: str | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    manifest_checksum: str | None = None,
    split_checksum: str | None = None,
) -> dict[str, Any]:
    """Train a model using train_loader and select best checkpoint via val_loader.

    Never uses test_loader during training or model selection.
    """
    cfg = config or TrainingConfig()
    set_deterministic_seed(cfg.seed, deterministic=cfg.deterministic)
    target_device = resolve_device(device)
    model = model.to(target_device)

    exp_id = experiment_id or f"baseline_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    exp_dir = Path(output_dir) / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    class_weights = (
        torch.tensor(cfg.class_weights, dtype=torch.float32, device=target_device)
        if cfg.class_weights is not None
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer_cls = Adam if cfg.optimizer == "Adam" else AdamW
    if cfg.backbone_learning_rate is not None and cfg.head_learning_rate is not None:
        head_params = list(model.backbone.fc.parameters()) if hasattr(model, "backbone") else []
        head_ids = {id(parameter) for parameter in head_params}
        backbone_params = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad and id(parameter) not in head_ids
        ]
        parameter_groups = [
            {"params": backbone_params, "lr": cfg.backbone_learning_rate},
            {"params": head_params, "lr": cfg.head_learning_rate},
        ]
        optimizer = optimizer_cls(parameter_groups, weight_decay=cfg.weight_decay)
    else:
        optimizer = optimizer_cls(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
    # A resumed experiment starts a NEW scheduler phase. Restoring the original
    # scheduler state would continue its old cosine curve past T_max, potentially
    # leaving the LR at zero and then increasing it again.
    scheduler = None

    start_epoch = 0
    best_val_accuracy = -1.0
    best_selection_score = -1.0
    best_epoch = -1
    best_val_metrics: dict[str, Any] = {}

    if resume_from is not None:
        # Restore model and optimizer moments, but deliberately do not restore the
        # old scheduler state. The continuation gets a fresh cosine schedule.
        ckpt = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=None,
            map_location=target_device,
        )
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_accuracy = -1.0
        best_epoch = -1

    remaining_epochs = max(1, cfg.epochs - start_epoch)
    if cfg.use_scheduler and cfg.scheduler != "None":
        # Reapply configured base rates after optimizer restoration.
        if cfg.backbone_learning_rate is not None and cfg.head_learning_rate is not None:
            for group_index, group in enumerate(optimizer.param_groups):
                group["lr"] = (
                    cfg.backbone_learning_rate if group_index == 0
                    else cfg.head_learning_rate
                )
        else:
            for group in optimizer.param_groups:
                group["lr"] = cfg.learning_rate
        scheduler = CosineAnnealingLR(optimizer, T_max=remaining_epochs)

    history: list[dict[str, Any]] = []
    no_improvement = 0
    run_start = time.perf_counter()

    for epoch in range(start_epoch, cfg.epochs):
        epoch_start = time.perf_counter()
        # Record the rate used for this epoch before the scheduler advances.
        current_lr = float(optimizer.param_groups[0]["lr"])
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)

        train_loss, train_acc = _train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            target_device,
            cfg.grad_clip_norm,
        )
        val_metrics = evaluate_model(model, val_loader, device=target_device, criterion=criterion)
        if scheduler is not None:
            scheduler.step()

        epoch_seconds = time.perf_counter() - epoch_start
        val_acc = float(val_metrics["accuracy"])
        glioma_recall = float(val_metrics["per_class"]["glioma"]["recall"])
        macro_f1 = float(val_metrics["macro_f1"])
        # Balanced selection: improve glioma sensitivity without ignoring overall
        # four-class quality. The held-out test set is never used here.
        selection_score = 0.60 * glioma_recall + 0.40 * macro_f1

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_accuracy": round(train_acc, 6),
                "val_loss": round(float(val_metrics["loss"]), 6),
                "val_accuracy": round(val_acc, 6),
                "val_macro_f1": round(macro_f1, 6),
                "val_glioma_recall": round(glioma_recall, 6),
                "val_selection_score": round(selection_score, 6),
                "learning_rate": current_lr,
                "epoch_seconds": round(epoch_seconds, 3),
            }
        )

        if selection_score > best_selection_score:
            best_selection_score = selection_score
            best_val_accuracy = val_acc
            best_epoch = epoch
            best_val_metrics = val_metrics
            save_checkpoint(
                exp_dir / "best_model.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_accuracy=best_val_accuracy,
                training_config=cfg,
            )
            no_improvement = 0
        else:
            no_improvement += 1

        save_checkpoint(
            exp_dir / "last_checkpoint.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_accuracy=best_val_accuracy,
            training_config=cfg,
        )
        if (
            cfg.early_stopping_patience is not None
            and no_improvement >= cfg.early_stopping_patience
        ):
            break

    elapsed_seconds = time.perf_counter() - run_start
    if not best_val_metrics and history:
        best_val_metrics = evaluate_model(
            model, val_loader, device=target_device, criterion=criterion
        )

    write_training_history(history, exp_dir / "training_history.csv")
    write_json_artifact(best_val_metrics, exp_dir / "validation_metrics.json")
    from neuroscan.ml.training.artifacts import write_evaluation_visuals

    write_evaluation_visuals(history, best_val_metrics, exp_dir / "evaluation")

    prep_cfg = preprocessing_config or PreprocessingConfig()
    metadata = build_experiment_metadata(
        experiment_id=exp_id,
        training_config=cfg,
        preprocessing_config=prep_cfg,
        batch_size=train_loader.batch_size or 1,
        device=str(target_device),
        manifest_checksum=manifest_checksum,
        split_checksum=split_checksum,
        train_count=len(train_loader.dataset),
        val_count=len(val_loader.dataset),
        best_val_accuracy=best_val_accuracy,
        best_epoch=best_epoch,
        elapsed_seconds=elapsed_seconds,
        pretrained_loaded=getattr(model, "pretrained_loaded", None),
        pretrained_error=getattr(model, "pretrained_error", None),
    )
    metadata["parameter_count"] = {
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total": sum(p.numel() for p in model.parameters()),
    }
    write_json_artifact(metadata, exp_dir / "experiment_metadata.json")
    if best_val_metrics:
        write_model_card(metadata, best_val_metrics, exp_dir / "model_card.md")

    return {
        "experiment_dir": str(exp_dir),
        "best_val_accuracy": best_val_accuracy,
        "best_selection_score": best_selection_score,
        "best_epoch": best_epoch,
        "elapsed_seconds": elapsed_seconds,
        "history": history,
        "metadata": metadata,
    }
