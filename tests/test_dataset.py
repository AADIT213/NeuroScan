import csv
from pathlib import Path

import pytest
import torch
from PIL import Image

from neuroscan.data.dataset import NeuroScanMRIDataset
from neuroscan.data.preprocessing import PreprocessingConfig

FIELDS = [
    "image_id", "relative_path", "dataset_id", "task_type", "label",
    "label_id", "split", "is_training_eligible", "is_evaluation_eligible",
    "has_label_conflict",
]


def write_manifest(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def record(
    image_id: str,
    relative_path: str,
    label: str,
    label_id: int,
    split: str,
    train_ok: bool,
    test_ok: bool,
    dataset_id: str = "Multilabel_classification_dataset",
) -> dict[str, str]:
    return {
        "image_id": image_id,
        "relative_path": relative_path,
        "dataset_id": dataset_id,
        "task_type": "multiclass" if dataset_id.startswith("Multilabel") else "binary",
        "label": label,
        "label_id": str(label_id),
        "split": split,
        "is_training_eligible": str(train_ok),
        "is_evaluation_eligible": str(test_ok),
        "has_label_conflict": "False",
    }


def setup_data(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "images"
    train_dir = root / "Multilabel_classification_dataset" / "Training" / "glioma"
    test_dir = root / "Multilabel_classification_dataset" / "Testing" / "notumor"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), (120, 100, 80)).save(train_dir / "train.png")
    Image.new("RGB", (64, 64), (80, 100, 120)).save(test_dir / "test.png")

    rows = [
        record(
            "train-1",
            "Multilabel_classification_dataset/Training/glioma/train.png",
            "glioma", 0, "train", True, False,
        ),
        record(
            "test-1",
            "Multilabel_classification_dataset/Testing/notumor/test.png",
            "notumor", 2, "test", False, True,
        ),
        record(
            "binary-1",
            "Navoneel_binary_classification_dataset/no/sample.png",
            "no", 0, "not_applicable", False, False,
            "Navoneel_binary_classification_dataset",
        ),
    ]
    manifest = write_manifest(tmp_path / "manifest.csv", rows)
    return manifest, root


def test_dataset_filters_train_and_test_eligibility(tmp_path: Path) -> None:
    manifest, root = setup_data(tmp_path)
    train = NeuroScanMRIDataset(
        manifest, root, split="train",
        config=PreprocessingConfig(image_size=64),
    )
    test = NeuroScanMRIDataset(
        manifest, root, split="test",
        config=PreprocessingConfig(image_size=64),
    )

    assert len(train) == 1
    assert len(test) == 1
    assert train[0][1] == 0
    assert test[0][1] == 2


def test_dataset_returns_tensor_with_expected_shape(tmp_path: Path) -> None:
    manifest, root = setup_data(tmp_path)
    dataset = NeuroScanMRIDataset(
        manifest, root, split="train",
        config=PreprocessingConfig(image_size=64),
    )

    image, label = dataset[0]

    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 64, 64)
    assert image.dtype == torch.float32
    assert label == 0


def test_training_augmentation_cannot_be_used_for_test_split(tmp_path: Path) -> None:
    manifest, root = setup_data(tmp_path)

    with pytest.raises(ValueError, match="only allowed"):
        NeuroScanMRIDataset(manifest, root, split="test", training=True)


def test_dataset_rejects_unexpected_label_mapping(tmp_path: Path) -> None:
    manifest, root = setup_data(tmp_path)
    rows = [
        record(
            "bad", "Multilabel_classification_dataset/Training/glioma/train.png",
            "glioma", 3, "train", True, False,
        )
    ]
    write_manifest(manifest, rows)

    with pytest.raises(ValueError, match="Unexpected label mapping"):
        NeuroScanMRIDataset(manifest, root, split="train")


def test_dataset_rejects_empty_eligible_split(tmp_path: Path) -> None:
    manifest, root = setup_data(tmp_path)
    rows = [
        record(
            "not-eligible",
            "Multilabel_classification_dataset/Training/glioma/train.png",
            "glioma", 0, "train", False, False,
        )
    ]
    write_manifest(manifest, rows)

    with pytest.raises(ValueError, match="No eligible"):
        NeuroScanMRIDataset(manifest, root, split="train")


def _setup_asymmetric_data(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "images_asym"
    train_dir = root / "Multilabel_classification_dataset" / "Training" / "glioma"
    test_dir = root / "Multilabel_classification_dataset" / "Testing" / "notumor"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    # Asymmetric image so horizontal flip / rotation produces a distinct tensor.
    img = Image.new("RGB", (64, 64), (20, 20, 20))
    for x in range(32):
        for y in range(64):
            img.putpixel((x, y), (220, 40, 40))
    img.save(train_dir / "asym_train.png")
    img.save(test_dir / "asym_test.png")

    rows = [
        record(
            "asym-train-1",
            "Multilabel_classification_dataset/Training/glioma/asym_train.png",
            "glioma", 0, "train", True, False,
        ),
        record(
            "asym-test-1",
            "Multilabel_classification_dataset/Testing/notumor/asym_test.png",
            "notumor", 2, "test", False, True,
        ),
    ]
    manifest = write_manifest(tmp_path / "asym_manifest.csv", rows)
    return manifest, root


def test_epoch_aware_augmentation_reproducibility_and_variation(tmp_path: Path) -> None:
    manifest, root = _setup_asymmetric_data(tmp_path)
    cfg = PreprocessingConfig(
        image_size=64,
        horizontal_flip_probability=0.5,
        rotation_degrees=15.0,
    )
    ds_a = NeuroScanMRIDataset(manifest, root, split="train", training=True, config=cfg, seed=42)
    ds_b = NeuroScanMRIDataset(manifest, root, split="train", training=True, config=cfg, seed=42)

    # Same seed + same epoch + same index -> identical tensor.
    ds_a.set_epoch(3)
    ds_b.set_epoch(3)
    assert torch.equal(ds_a[0][0], ds_b[0][0])

    # Different epochs can produce different augmentations.
    epoch_tensors = []
    for epoch in range(6):
        ds_a.set_epoch(epoch)
        epoch_tensors.append(ds_a[0][0])
    assert any(not torch.equal(epoch_tensors[0], t) for t in epoch_tensors[1:])

    # Different seeds produce reproducibly different augmentations.
    ds_other_seed = NeuroScanMRIDataset(
        manifest, root, split="train", training=True, config=cfg, seed=99
    )
    ds_a.set_epoch(0)
    ds_other_seed.set_epoch(0)
    assert not torch.equal(ds_a[0][0], ds_other_seed[0][0])


def test_val_and_test_transforms_unchanged_across_epochs(tmp_path: Path) -> None:
    manifest, root = _setup_asymmetric_data(tmp_path)
    cfg = PreprocessingConfig(
        image_size=64,
        horizontal_flip_probability=0.5,
        rotation_degrees=15.0,
    )
    val_ds = NeuroScanMRIDataset(manifest, root, split="val", training=False, config=cfg, seed=42)
    test_ds = NeuroScanMRIDataset(manifest, root, split="test", training=False, config=cfg, seed=42)

    val_e0 = val_ds[0][0]
    val_ds.set_epoch(5)
    val_e5 = val_ds[0][0]
    assert torch.equal(val_e0, val_e5)

    test_e0 = test_ds[0][0]
    test_ds.set_epoch(5)
    test_e5 = test_ds[0][0]
    assert torch.equal(test_e0, test_e5)
