"""NeuroScan machine learning package."""

from neuroscan.ml.config import ModelConfig, TrainingConfig
from neuroscan.ml.models.cnn import BaselineCNN

__all__ = ["BaselineCNN", "ModelConfig", "TrainingConfig"]
