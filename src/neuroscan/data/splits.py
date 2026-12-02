"""Deterministic stratified train/validation splitting for NeuroScan."""

import csv
import hashlib
import json
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neuroscan.data.dataset import EXPECTED_LABELS, _as_bool

SPLIT_SCHEMA_VERSION = "1.0.0"


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest_records(manifest_path: str | Path) -> list[dict[str, str]]:
    """Load records from a canonical .csv or .jsonl manifest."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    raise ValueError("Manifest must be a .csv or .jsonl file.")


def create_stratified_train_val_split(
    manifest_path: str | Path,
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Create a deterministic stratified train/val split from eligible train records.

    Never includes held-out test records, ineligible records, or auxiliary binary data.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be strictly between 0.0 and 1.0.")

    path = Path(manifest_path)
    records = load_manifest_records(path)

    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_ids: set[str] = set()

    for record in records:
        if record.get("dataset_id") != "Multilabel_classification_dataset":
            continue
        if record.get("task_type") != "multiclass":
            continue
        if record.get("split") != "train":
            continue
        if not _as_bool(record.get("is_training_eligible", False)):
            continue
        if record.get("has_label_conflict") and _as_bool(
            record.get("has_label_conflict")
        ):
            continue

        label = record.get("label", "")
        label_id = int(record.get("label_id", -1))
        if label not in EXPECTED_LABELS or EXPECTED_LABELS[label] != label_id:
            raise ValueError(
                f"Unexpected label mapping in manifest: {label!r} -> {label_id}"
            )

        image_id = record.get("image_id", "").strip()
        if not image_id:
            raise ValueError("Eligible training record is missing image_id.")
        if image_id in seen_ids:
            raise ValueError(f"Duplicate image_id in eligible training set: {image_id}")
        seen_ids.add(image_id)
        by_label[label].append(record)

    if not by_label:
        raise ValueError("No eligible primary-task training records found in manifest.")

    rng = random.Random(seed)
    train_ids: list[str] = []
    val_ids: list[str] = []
    train_counts: dict[str, int] = {}
    val_counts: dict[str, int] = {}

    for label in sorted(EXPECTED_LABELS.keys()):
        group = sorted(
            by_label.get(label, []),
            key=lambda item: (item.get("relative_path", ""), item["image_id"]),
        )
        if len(group) < 2:
            raise ValueError(
                f"Class {label!r} has fewer than 2 eligible records ({len(group)}); "
                "cannot split into both train and validation."
            )
        rng.shuffle(group)
        val_count = max(1, min(len(group) - 1, round(len(group) * val_fraction)))
        val_group = group[:val_count]
        train_group = group[val_count:]

        val_ids.extend(item["image_id"] for item in val_group)
        train_ids.extend(item["image_id"] for item in train_group)
        val_counts[label] = len(val_group)
        train_counts[label] = len(train_group)

    overlap = set(train_ids) & set(val_ids)
    if overlap:
        raise RuntimeError(f"Train/val split overlap detected: {sorted(overlap)[:5]}")

    return {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "source_manifest": {
            "path": path.as_posix(),
            "sha256": compute_file_sha256(path),
        },
        "seed": seed,
        "val_fraction": val_fraction,
        "counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "total": len(train_ids) + len(val_ids),
        },
        "class_counts": {
            "train": train_counts,
            "val": val_counts,
        },
        "partitions": {
            "train": sorted(train_ids),
            "val": sorted(val_ids),
        },
    }


def save_split_manifest(split_data: dict[str, Any], output_path: str | Path) -> Path:
    """Persist a train/validation split manifest as formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split_data, indent=2) + "\n", encoding="utf-8")
    return path


def load_split_manifest(split_path: str | Path) -> dict[str, Any]:
    """Load and validate a persisted train/validation split manifest."""
    path = Path(split_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    partitions = data.get("partitions", {})
    if "train" not in partitions or "val" not in partitions:
        raise ValueError(
            "Invalid split manifest: missing 'partitions.train' or 'partitions.val'."
        )
    return data
