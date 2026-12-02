"""Convenience factories for deterministic NeuroScan data loaders."""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from neuroscan.data.dataset import NeuroScanMRIDataset
from neuroscan.data.preprocessing import ImagePreprocessor, PreprocessingConfig
from neuroscan.data.splits import create_stratified_train_val_split, load_split_manifest


@dataclass(frozen=True)
class DataLoaderConfig:
    """Configuration for reproducible NeuroScan DataLoader creation."""

    batch_size: int = 32
    num_workers: int = 0
    seed: int = 42
    val_fraction: float = 0.2
    pin_memory: bool | None = None
    persistent_workers: bool = False
    preprocessing: PreprocessingConfig | None = None


def _seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy within each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _resolve_pin_memory(pin_memory: bool | None) -> bool:
    return torch.cuda.is_available() if pin_memory is None else pin_memory


def create_train_val_test_loaders(
    manifest_path: str | Path,
    image_root: str | Path,
    *,
    split_manifest_path: str | Path | None = None,
    loader_config: DataLoaderConfig | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and held-out test loaders.

    Training uses epoch-aware augmentation. Validation and test use deterministic
    evaluation preprocessing without random augmentation.
    Note: persistent_workers is False by default so dataset.set_epoch(epoch)
    propagates to worker processes at the start of each epoch.
    """
    cfg = loader_config or DataLoaderConfig()
    if cfg.batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if cfg.num_workers < 0:
        raise ValueError("num_workers cannot be negative.")
    if cfg.persistent_workers and cfg.num_workers == 0:
        raise ValueError("persistent_workers=True requires num_workers > 0.")

    if split_manifest_path is not None:
        split_data = load_split_manifest(split_manifest_path)
    else:
        split_data = create_stratified_train_val_split(
            manifest_path,
            val_fraction=cfg.val_fraction,
            seed=cfg.seed,
        )

    preprocessor = ImagePreprocessor(cfg.preprocessing)
    train_dataset = NeuroScanMRIDataset(
        manifest_path,
        image_root,
        split="train",
        training=True,
        preprocessor=preprocessor,
        seed=cfg.seed,
        allowed_image_ids=split_data["partitions"]["train"],
    )
    val_dataset = NeuroScanMRIDataset(
        manifest_path,
        image_root,
        split="val",
        training=False,
        preprocessor=preprocessor,
        seed=cfg.seed,
        allowed_image_ids=split_data["partitions"]["val"],
    )
    test_dataset = NeuroScanMRIDataset(
        manifest_path,
        image_root,
        split="test",
        training=False,
        preprocessor=preprocessor,
        seed=cfg.seed,
    )

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    pin_memory = _resolve_pin_memory(cfg.pin_memory)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        worker_init_fn=_seed_worker,
        generator=generator,
        pin_memory=pin_memory,
        persistent_workers=cfg.persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        worker_init_fn=_seed_worker,
        pin_memory=pin_memory,
        persistent_workers=cfg.persistent_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        worker_init_fn=_seed_worker,
        pin_memory=pin_memory,
        persistent_workers=cfg.persistent_workers,
    )
    return train_loader, val_loader, test_loader


def create_data_loaders(
    manifest_path: str,
    image_root: str,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    config: PreprocessingConfig | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Create train and test loaders from canonical manifest eligibility flags."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    preprocessor = ImagePreprocessor(config)
    train_dataset = NeuroScanMRIDataset(
        manifest_path,
        image_root,
        split="train",
        training=True,
        preprocessor=preprocessor,
        seed=seed,
    )
    test_dataset = NeuroScanMRIDataset(
        manifest_path,
        image_root,
        split="test",
        training=False,
        preprocessor=preprocessor,
        seed=seed,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader
