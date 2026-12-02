"""Manifest-driven PyTorch dataset for NeuroScan's primary MRI task."""

import csv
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


class NeuroScanMRIDataset(Dataset):
    """Load eligible primary-task images using the canonical manifest.

    Args:
        manifest_path: Path to canonical_manifest.csv or canonical_manifest.jsonl.
        image_root: Directory against which manifest relative_path values resolve.
            It should contain the Multilabel_classification_dataset folder.
        split: "train" or "test". Validation is not inferred from the test split.
        training: Enable training-only augmentation. Must be true only for split=train.
        preprocessor: Shared preprocessing implementation. If omitted, defaults are used.
        seed: Base seed for deterministic per-record augmentation.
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
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError("split must be either 'train' or 'test'.")
        if training and split != "train":
            raise ValueError("Training augmentation is only allowed for split='train'.")

        self.manifest_path = Path(manifest_path)
        self.image_root = Path(image_root)
        self.split = split
        self.training = training
        self.seed = seed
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

        eligibility_field = (
            "is_training_eligible" if self.split == "train"
            else "is_evaluation_eligible"
        )
        selected = []
        for record in records:
            if record.get("dataset_id") != "Multilabel_classification_dataset":
                continue
            if record.get("task_type") != "multiclass":
                continue
            if record.get("split") != self.split:
                continue
            if not _as_bool(record.get(eligibility_field, False)):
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
            relative_path = record.get("relative_path", "")
            if not relative_path:
                raise ValueError("Manifest record is missing relative_path.")
            selected.append(record)

        selected.sort(key=lambda item: item["relative_path"])
        return selected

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

        # A stable per-record seed makes augmentation reproducible regardless of
        # DataLoader worker scheduling or sample access order.
        image_seed = self.seed + index
        array = self.preprocessor(
            image_path,
            training=self.training,
            seed=image_seed,
        )
        image_tensor = torch.from_numpy(array)
        label = int(record["label_id"])
        return image_tensor, label
