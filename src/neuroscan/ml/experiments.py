"""Read-only experiment registry and comparison helpers."""

import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def list_experiments(root: str | Path) -> list[dict[str, Any]]:
    base = Path(root).resolve()
    items = []
    for directory in sorted(base.iterdir() if base.is_dir() else []):
        metadata_path = directory / "experiment_metadata.json"
        metrics_path = directory / "validation_metrics.json"
        if not directory.is_dir() or not metadata_path.is_file() or not metrics_path.is_file():
            continue
        metadata = _read_json(metadata_path)
        metrics = _read_json(metrics_path)
        items.append(
            {
                "experiment_id": metadata.get("experiment_id", directory.name),
                "architecture": metadata.get("architecture"),
                "status": "completed" if (directory / "best_model.pt").is_file() else "incomplete",
                "best_val_accuracy": metrics.get("accuracy", metadata.get("best_val_accuracy")),
                "val_macro_f1": metrics.get("macro_f1"),
                "best_epoch": metadata.get("best_epoch"),
                "elapsed_seconds": metadata.get("elapsed_seconds"),
                "parameter_count": metadata.get("parameter_count"),
            }
        )
    return items


def get_experiment(root: str | Path, experiment_id: str) -> dict[str, Any] | None:
    base = Path(root).resolve()
    if Path(experiment_id).name != experiment_id:
        return None
    directory = (base / experiment_id).resolve()
    if directory.parent != base or not directory.is_dir():
        return None
    metadata_path = directory / "experiment_metadata.json"
    metrics_path = directory / "validation_metrics.json"
    if not metadata_path.is_file() or not metrics_path.is_file():
        return None
    result = {"metadata": _read_json(metadata_path), "validation_metrics": _read_json(metrics_path)}
    history = directory / "training_history.csv"
    if history.is_file():
        import csv
        with history.open(newline="", encoding="utf-8") as handle:
            result["training_history"] = list(csv.DictReader(handle))
    artifact_names = (
        "model_card.md",
        "evaluation/loss_curve.svg",
        "evaluation/accuracy_curve.svg",
        "evaluation/validation_confusion_matrix.svg",
    )
    result["artifacts"] = {
        name: f"/api/v1/experiments/{experiment_id}/artifacts/{name}"
        for name in artifact_names
        if (directory / name).is_file()
    }
    return result


def compare_experiments(
    root: str | Path, experiment_ids: list[str] | None = None
) -> list[dict[str, Any]]:
    selected = set(experiment_ids or [])
    rows = []
    for item in list_experiments(root):
        if not selected or item["experiment_id"] in selected:
            rows.append(item)
    return rows
