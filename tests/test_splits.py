import csv
from pathlib import Path

import pytest

from neuroscan.data.dataset import EXPECTED_LABELS
from neuroscan.data.splits import (
    SPLIT_SCHEMA_VERSION,
    create_stratified_train_val_split,
    load_split_manifest,
    save_split_manifest,
)

FIELDS = [
    "image_id",
    "relative_path",
    "dataset_id",
    "task_type",
    "label",
    "label_id",
    "split",
    "is_training_eligible",
    "is_evaluation_eligible",
    "has_label_conflict",
]


def _build_synthetic_manifest(tmp_path: Path) -> Path:
    rows: list[dict[str, str]] = []
    # 10 eligible training records per class (40 total)
    for label, label_id in EXPECTED_LABELS.items():
        for idx in range(10):
            rows.append(
                {
                    "image_id": f"tr_{label}_{idx}",
                    "relative_path": (
                        f"Multilabel_classification_dataset/Training/{label}/{idx}.jpg"
                    ),
                    "dataset_id": "Multilabel_classification_dataset",
                    "task_type": "multiclass",
                    "label": label,
                    "label_id": str(label_id),
                    "split": "train",
                    "is_training_eligible": "True",
                    "is_evaluation_eligible": "False",
                    "has_label_conflict": "False",
                }
            )
    # Ineligible training record (duplicate/conflict)
    rows.append(
        {
            "image_id": "tr_ineligible",
            "relative_path": "Multilabel_classification_dataset/Training/glioma/dup.jpg",
            "dataset_id": "Multilabel_classification_dataset",
            "task_type": "multiclass",
            "label": "glioma",
            "label_id": "0",
            "split": "train",
            "is_training_eligible": "False",
            "is_evaluation_eligible": "False",
            "has_label_conflict": "False",
        }
    )
    # Held-out test record
    rows.append(
        {
            "image_id": "te_0",
            "relative_path": "Multilabel_classification_dataset/Testing/glioma/0.jpg",
            "dataset_id": "Multilabel_classification_dataset",
            "task_type": "multiclass",
            "label": "glioma",
            "label_id": "0",
            "split": "test",
            "is_training_eligible": "False",
            "is_evaluation_eligible": "True",
            "has_label_conflict": "False",
        }
    )
    # Auxiliary binary record
    rows.append(
        {
            "image_id": "bin_0",
            "relative_path": "Navoneel_binary_classification_dataset/yes/0.jpg",
            "dataset_id": "Navoneel_binary_classification_dataset",
            "task_type": "binary",
            "label": "yes",
            "label_id": "1",
            "split": "not_applicable",
            "is_training_eligible": "False",
            "is_evaluation_eligible": "False",
            "has_label_conflict": "False",
        }
    )

    manifest_path = tmp_path / "canonical_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path


def test_stratified_split_determinism_and_no_contamination(tmp_path: Path) -> None:
    manifest = _build_synthetic_manifest(tmp_path)
    split_a = create_stratified_train_val_split(manifest, val_fraction=0.2, seed=42)
    split_b = create_stratified_train_val_split(manifest, val_fraction=0.2, seed=42)
    split_other = create_stratified_train_val_split(manifest, val_fraction=0.2, seed=99)

    assert split_a["schema_version"] == SPLIT_SCHEMA_VERSION
    assert split_a["partitions"] == split_b["partitions"]
    assert split_a["partitions"] != split_other["partitions"]

    train_ids = set(split_a["partitions"]["train"])
    val_ids = set(split_a["partitions"]["val"])

    # No overlap
    assert train_ids.isdisjoint(val_ids)
    # No test, ineligible, or binary records
    assert "te_0" not in train_ids and "te_0" not in val_ids
    assert "tr_ineligible" not in train_ids and "tr_ineligible" not in val_ids
    assert "bin_0" not in train_ids and "bin_0" not in val_ids

    # Stratification: 10 per class -> 8 train, 2 val
    for label in EXPECTED_LABELS:
        assert split_a["class_counts"]["train"][label] == 8
        assert split_a["class_counts"]["val"][label] == 2


def test_split_manifest_save_and_load(tmp_path: Path) -> None:
    manifest = _build_synthetic_manifest(tmp_path)
    split_data = create_stratified_train_val_split(manifest, val_fraction=0.2, seed=42)
    out = save_split_manifest(split_data, tmp_path / "split.json")
    loaded = load_split_manifest(out)
    assert loaded["partitions"] == split_data["partitions"]
    assert loaded["source_manifest"]["sha256"] == split_data["source_manifest"]["sha256"]


def test_split_rejects_invalid_val_fraction(tmp_path: Path) -> None:
    manifest = _build_synthetic_manifest(tmp_path)
    with pytest.raises(ValueError):
        create_stratified_train_val_split(manifest, val_fraction=1.0, seed=42)
