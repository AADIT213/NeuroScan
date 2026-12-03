"""NeuroScan machine learning package."""

from neuroscan.ml.config import ModelConfig, TrainingConfig
from neuroscan.ml.models.cnn import BaselineCNN
from neuroscan.ml.models.resnet import ResNet18Classifier

__all__ = ["BaselineCNN", "ResNet18Classifier", "ModelConfig", "TrainingConfig"]
