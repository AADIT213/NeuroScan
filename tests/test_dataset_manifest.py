import csv
from pathlib import Path

from scripts.build_dataset_manifest import build_manifest, read_audit_rows


def make_row(path: str, label: str, split: str, sha: str, status: str = "ok") -> dict:
    return {
        "relative_path": path,
        "split": split,
        "class_name": label,
        "extension": ".jpg",
        "size_bytes": "100",
        "sha256": sha,
        "format": "JPEG",
        "width": "512",
        "height": "512",
        "mode": "RGB",
        "status": status,
        "error": "",
    }


def test_identifies_primary_multiclass_and_binary_dataset() -> None:
    rows = [
        make_row(
            "Multilabel_classification_dataset/Training/glioma/a.jpg",
            "glioma", "Training", "hash-a",
        ),
        make_row(
            "Navoneel_binary_classification_dataset/no/b.jpg",
            "no", "Navoneel_binary_classification_dataset", "hash-b",
        ),
    ]
    records, summary = build_manifest(rows)
    by_path = {record["relative_path"]: record for record in records}
    primary = by_path[
        "Multilabel_classification_dataset/Training/glioma/a.jpg"
    ]
    binary = by_path[
        "Navoneel_binary_classification_dataset/no/b.jpg"
    ]
    assert primary["split"] == "train"
    assert primary["label_id"] == 0
    assert primary["is_training_eligible"] is True
    assert binary["split"] == "not_applicable"
    assert binary["is_training_eligible"] is False
    assert binary["is_auxiliary_candidate"] is True
    assert summary["record_count"] == 2


def test_same_split_duplicate_has_one_training_representative() -> None:
    rows = [
        make_row(
            "Multilabel_classification_dataset/Training/glioma/b.jpg",
            "glioma", "Training", "same-hash",
        ),
        make_row(
            "Multilabel_classification_dataset/Training/glioma/a.jpg",
            "glioma", "Training", "same-hash",
        ),
    ]
    records, summary = build_manifest(rows)
    eligible = [record for record in records if record["is_training_eligible"]]
    assert len(eligible) == 1
    assert eligible[0]["relative_path"].endswith("/a.jpg")
    assert summary["exact_duplicate_group_count"] == 1


def test_cross_train_test_duplicate_excludes_both_from_eligibility() -> None:
    rows = [
        make_row(
            "Multilabel_classification_dataset/Training/glioma/a.jpg",
            "glioma", "Training", "leak-hash",
        ),
        make_row(
            "Multilabel_classification_dataset/Testing/glioma/b.jpg",
            "glioma", "Testing", "leak-hash",
        ),
    ]
    records, summary = build_manifest(rows)
    assert not any(record["is_training_eligible"] for record in records)
    assert not any(record["is_evaluation_eligible"] for record in records)
    assert all(record["has_cross_split_duplicate"] for record in records)
    assert summary["cross_split_duplicate_group_count"] == 1


def test_binary_duplicate_does_not_disqualify_primary_training_record() -> None:
    rows = [
        make_row(
            "Multilabel_classification_dataset/Training/notumor/a.jpg",
            "notumor", "Training", "shared-hash",
        ),
        make_row(
            "Navoneel_binary_classification_dataset/no/b.jpg",
            "no", "Navoneel_binary_classification_dataset", "shared-hash",
        ),
    ]
    records, _ = build_manifest(rows)
    primary = next(record for record in records if record["task_type"] == "multiclass")
    binary = next(
        record for record in records if record["task_type"] == "binary_auxiliary"
    )
    assert primary["is_training_eligible"] is True
    assert binary["is_training_eligible"] is False


def test_conflicting_labels_in_duplicate_group_are_excluded() -> None:
    rows = [
        make_row(
            "Multilabel_classification_dataset/Training/glioma/a.jpg",
            "glioma", "Training", "conflict-hash",
        ),
        make_row(
            "Multilabel_classification_dataset/Training/meningioma/b.jpg",
            "meningioma", "Training", "conflict-hash",
        ),
    ]
    records, _ = build_manifest(rows)
    assert not any(record["is_training_eligible"] for record in records)
    assert all(record["has_label_conflict"] for record in records)


def test_unreadable_image_is_never_eligible() -> None:
    rows = [
        make_row(
            "Multilabel_classification_dataset/Training/glioma/bad.jpg",
            "glioma", "Training", "bad-hash", status="unreadable",
        )
    ]
    records, _ = build_manifest(rows)
    assert records[0]["is_readable"] is False
    assert records[0]["is_training_eligible"] is False
    assert records[0]["is_evaluation_eligible"] is False


def test_manifest_reader_requires_expected_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path"])
        writer.writeheader()
        writer.writerow({"path": "image.jpg"})
    try:
        read_audit_rows(csv_path)
    except ValueError as error:
        assert "missing required columns" in str(error)
    else:
        raise AssertionError("Expected missing-column validation to fail")
