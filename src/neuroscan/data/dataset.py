"""Manifest-driven PyTorch dataset for NeuroScan's primary MRI task."""

import csv
import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from neuroscan.data.preprocessing import ImagePreprocessor, PreprocessingConfig

EXPECTED_LABELS = {
    "glioma": 0,
    "meningioma": 1,
    "notumor": 2,
    "pituitary": 3,
}


def _as_bool(value: Any) -> bool:
    """Interpret common CSV and JSON boolean representations."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _derive_sample_seed(base_seed: int, epoch: int, index: int) -> int:
    """Derive a deterministic 64-bit per-sample seed from (base_seed, epoch, index)."""
    payload = f"{base_seed}:{epoch}:{index}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big")


class NeuroScanMRIDataset(Dataset):
    """Load eligible primary-task images using the canonical manifest.

    Args:
        manifest_path: Path to canonical_manifest.csv or canonical_manifest.jsonl.
        image_root: Directory against which manifest relative_path values resolve.
            It should contain the Multilabel_classification_dataset folder.
        split: "train", "val", or "test". Validation is drawn from eligible
            training-partition records, never from the held-out test split.
        training: Enable training-only augmentation. Must be true only for split="train".
        preprocessor: Shared preprocessing implementation. If omitted, defaults are used.
        config: Optional PreprocessingConfig used when preprocessor is omitted.
        seed: Base seed for deterministic epoch-aware augmentation.
        epoch: Initial epoch index (must be >= 0).
        allowed_image_ids: Optional subset of image_id values to include.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        image_root: str | Path,
        *,
        split: str,
        training: bool = False,
        preprocessor: ImagePreprocessor | None = None,
        config: PreprocessingConfig | None = None,
        seed: int = 42,
        epoch: int = 0,
        allowed_image_ids: Iterable[str] | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'.")
        if training and split != "train":
            raise ValueError("Training augmentation is only allowed for split='train'.")
        if epoch < 0:
            raise ValueError("epoch must be non-negative.")

        self.manifest_path = Path(manifest_path)
        self.image_root = Path(image_root)
        self.split = split
        self.training = training
        self.seed = seed
        self.epoch = epoch
        self.allowed_image_ids = (
            set(allowed_image_ids) if allowed_image_ids is not None else None
        )
        self.preprocessor = preprocessor or ImagePreprocessor(config)

        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        if not self.image_root.is_dir():
            raise NotADirectoryError(f"Image root is not a directory: {self.image_root}")

        self.records = self._load_records()
        if not self.records:
            raise ValueError(
                f"No eligible primary-task records found for split={split!r}."
            )

    def _load_records(self) -> list[dict[str, str]]:
        if self.manifest_path.suffix.lower() == ".csv":
            with self.manifest_path.open("r", newline="", encoding="utf-8") as handle:
                records = list(csv.DictReader(handle))
        elif self.manifest_path.suffix.lower() == ".jsonl":
            import json

            with self.manifest_path.open("r", encoding="utf-8") as handle:
                records = [json.loads(line) for line in handle if line.strip()]
        else:
            raise ValueError("Manifest must be a .csv or .jsonl file.")

        manifest_split = "train" if self.split in {"train", "val"} else "test"
        eligibility_field = (
            "is_training_eligible" if manifest_split == "train"
            else "is_evaluation_eligible"
        )
        selected = []
        for record in records:
            if record.get("dataset_id") != "Multilabel_classification_dataset":
                continue
            if record.get("task_type") != "multiclass":
                continue
            if record.get("split") != manifest_split:
                continue
            if not _as_bool(record.get(eligibility_field, False)):
                continue
            if record.get("has_label_conflict") and _as_bool(
                record.get("has_label_conflict")
            ):
                continue
            if (
                self.allowed_image_ids is not None
                and record.get("image_id") not in self.allowed_image_ids
            ):
                continue

            label = record.get("label", "")
            label_id = int(record.get("label_id", -1))
            if label not in EXPECTED_LABELS or EXPECTED_LABELS[label] != label_id:
                raise ValueError(
                    f"Unexpected label mapping in manifest: {label!r} -> {label_id}"
                )
            relative_path = record.get("relative_path", "")
            if not relative_path:
                raise ValueError("Manifest record is missing relative_path.")
            selected.append(record)

        selected.sort(key=lambda item: item["relative_path"])
        return selected

    def set_epoch(self, epoch: int) -> None:
        """Update the current epoch for deterministic epoch-varying augmentation.

        Note: When used with PyTorch DataLoader, keep ``persistent_workers=False``
        so worker processes receive the updated epoch at the start of each epoch.
        """
        if epoch < 0:
            raise ValueError("epoch must be non-negative.")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        image_path = self.image_root / Path(record["relative_path"])
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Manifest image does not exist: {image_path} "
                f"(image_id={record.get('image_id', 'unknown')})"
            )

        # Derive a deterministic per-record, per-epoch seed without mutating global RNG.
        image_seed = _derive_sample_seed(self.seed, self.epoch, index)
        array = self.preprocessor(
            image_path,
            training=self.training,
            seed=image_seed,
        )
        image_tensor = torch.from_numpy(array)
        label = int(record["label_id"])
        return image_tensor, label
