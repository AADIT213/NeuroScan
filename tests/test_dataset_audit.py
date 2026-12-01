from pathlib import Path

from PIL import Image

from scripts.audit_dataset import build_report, infer_split_and_class


def make_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 10), color).save(path)


def test_infers_training_split_and_class(tmp_path: Path) -> None:
    image_path = tmp_path / "Training" / "glioma" / "sample.JPG"
    image_path.parent.mkdir(parents=True)
    image_path.touch()

    split, class_name = infer_split_and_class(image_path, tmp_path)

    assert split == "Training"
    assert class_name == "glioma"


def test_counts_images_and_finds_exact_duplicates(tmp_path: Path) -> None:
    make_image(tmp_path / "Training" / "glioma" / "one.jpg", (10, 20, 30))
    make_image(tmp_path / "Training" / "glioma" / "copy.JPG", (10, 20, 30))
    make_image(tmp_path / "Testing" / "notumor" / "other.png", (200, 100, 50))

    summary, records, duplicate_groups = build_report(tmp_path)

    assert summary["image_count"] == 3
    assert summary["readable_count"] == 3
    assert summary["unreadable_count"] == 0
    assert summary["exact_duplicate_group_count"] == 1
    assert summary["duplicate_copies_beyond_first"] == 1
    assert summary["cross_split_duplicate_group_count"] == 0
    assert len(records) == 3
    assert duplicate_groups[0]["file_count"] == 2


def test_detects_cross_split_exact_duplicate(tmp_path: Path) -> None:
    make_image(tmp_path / "Training" / "glioma" / "same.jpg", (1, 2, 3))
    make_image(tmp_path / "Testing" / "glioma" / "same_copy.jpg", (1, 2, 3))

    summary, _, duplicate_groups = build_report(tmp_path)

    assert summary["cross_split_duplicate_group_count"] == 1
    assert duplicate_groups[0]["cross_split"] is True


def test_unreadable_image_is_reported(tmp_path: Path) -> None:
    bad_image = tmp_path / "Training" / "glioma" / "broken.jpeg"
    bad_image.parent.mkdir(parents=True)
    bad_image.write_bytes(b"not an image")

    summary, records, _ = build_report(tmp_path)

    assert summary["image_count"] == 1
    assert summary["unreadable_count"] == 1
    assert records[0]["status"] == "unreadable"
