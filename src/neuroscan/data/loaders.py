"""Convenience factory for deterministic NeuroScan data loaders."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from neuroscan.data.dataset import NeuroScanMRIDataset
from neuroscan.data.preprocessing import ImagePreprocessor, PreprocessingConfig


def _seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy within each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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
