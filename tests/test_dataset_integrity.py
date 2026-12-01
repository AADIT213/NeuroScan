import csv
from pathlib import Path

from scripts.analyze_dataset_integrity import analyze, identify_location, load_image_rows


def test_binary_dataset_is_not_misidentified_as_a_split() -> None:
    dataset, split, class_name = identify_location(
        "Navoneel_binary_classification_dataset/no/sample.jpg"
    )
    assert dataset == "Navoneel_binary_classification_dataset"
    assert split == "not_applicable"
    assert class_name == "no"


def test_multiclass_training_and_testing_are_detected() -> None:
    assert identify_location(
        "Multilabel_classification_dataset/Training/glioma/a.jpg"
    ) == ("Multilabel_classification_dataset", "Training", "glioma")
    assert identify_location(
        "Multilabel_classification_dataset/Testing/glioma/b.jpg"
    ) == ("Multilabel_classification_dataset", "Testing", "glioma")


def test_cross_dataset_duplicate_is_not_train_test_leakage() -> None:
    rows = [
        {
            "relative_path": "Multilabel_classification_dataset/Training/notumor/a.jpg",
            "sha256": "same-hash",
            "status": "ok",
            "dataset": "Multilabel_classification_dataset",
            "split": "Training",
            "class_name": "notumor",
        },
        {
            "relative_path": "Navoneel_binary_classification_dataset/no/b.jpg",
            "sha256": "same-hash",
            "status": "ok",
            "dataset": "Navoneel_binary_classification_dataset",
            "split": "not_applicable",
            "class_name": "no",
        },
    ]
    summary, groups = analyze(rows)
    assert summary["cross_dataset_duplicate_group_count"] == 1
    assert summary["multiclass_train_test_exact_overlap_group_count"] == 0
    assert groups[0]["cross_dataset"] is True
    assert groups[0]["cross_multiclass_train_test"] is False


def test_true_multiclass_train_test_duplicate_is_detected() -> None:
    rows = [
        {
            "relative_path": "Multilabel_classification_dataset/Training/glioma/a.jpg",
            "sha256": "same-hash",
            "status": "ok",
            "dataset": "Multilabel_classification_dataset",
            "split": "Training",
            "class_name": "glioma",
        },
        {
            "relative_path": "Multilabel_classification_dataset/Testing/glioma/b.jpg",
            "sha256": "same-hash",
            "status": "ok",
            "dataset": "Multilabel_classification_dataset",
            "split": "Testing",
            "class_name": "glioma",
        },
    ]
    summary, groups = analyze(rows)
    assert summary["multiclass_train_test_exact_overlap_group_count"] == 1
    assert groups[0]["cross_multiclass_train_test"] is True


def test_loads_existing_audit_csv_schema(tmp_path: Path) -> None:
    csv_path = tmp_path / "images.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["relative_path", "sha256", "status"]
        )
        writer.writeheader()
        writer.writerow({
            "relative_path": "Multilabel_classification_dataset/Training/notumor/a.jpg",
            "sha256": "hash1",
            "status": "ok",
        })
    rows = load_image_rows(csv_path)
    assert len(rows) == 1
    assert rows[0]["split"] == "Training"
