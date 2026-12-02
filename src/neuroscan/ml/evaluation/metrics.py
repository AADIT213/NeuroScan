"""Classification metrics and confusion matrix without external ML dependencies."""

from typing import Any

from neuroscan.data.dataset import EXPECTED_LABELS


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    class_mapping: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, macro/per-class precision/recall/F1, and confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        raise ValueError("Cannot compute metrics on an empty sample list.")

    mapping = class_mapping or EXPECTED_LABELS
    ordered_names = [name for name, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
    num_classes = len(ordered_names)

    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    correct = 0
    for truth, pred in zip(y_true, y_pred, strict=True):
        if not (0 <= truth < num_classes) or not (0 <= pred < num_classes):
            raise ValueError(f"Label index out of range: truth={truth}, pred={pred}")
        cm[truth][pred] += 1
        if truth == pred:
            correct += 1

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for idx, name in enumerate(ordered_names):
        tp = cm[idx][idx]
        fp = sum(cm[r][idx] for r in range(num_classes) if r != idx)
        fn = sum(cm[idx][c] for c in range(num_classes) if c != idx)
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    return {
        "num_samples": len(y_true),
        "accuracy": correct / len(y_true),
        "macro_precision": sum(precisions) / num_classes,
        "macro_recall": sum(recalls) / num_classes,
        "macro_f1": sum(f1s) / num_classes,
        "per_class": per_class,
        "confusion_matrix": cm,
        "class_mapping": dict(mapping),
    }
