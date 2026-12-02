"""Model evaluation on a specified DataLoader."""

from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from neuroscan.data.dataset import EXPECTED_LABELS
from neuroscan.ml.evaluation.metrics import compute_classification_metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device | str = "cpu",
    criterion: nn.Module | None = None,
    class_mapping: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate a model on the provided DataLoader and return loss + metrics."""
    model.eval()
    target_device = torch.device(device)
    loss_fn = criterion or nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, labels in loader:
        images = images.to(target_device)
        labels = labels.to(target_device)
        logits = model(images)
        loss = loss_fn(logits, labels)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        preds = torch.argmax(logits, dim=1)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    if total_samples == 0:
        raise ValueError("Cannot evaluate on an empty DataLoader.")

    metrics = compute_classification_metrics(
        y_true, y_pred, class_mapping=class_mapping or EXPECTED_LABELS
    )
    metrics["loss"] = total_loss / total_samples
    return metrics
