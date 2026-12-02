"""Model construction from persisted configuration."""

from torch import nn

from neuroscan.ml.config import ModelConfig
from neuroscan.ml.models.cnn import BaselineCNN
from neuroscan.ml.models.resnet import ResNet18Classifier


def build_model(config: ModelConfig) -> nn.Module:
    if config.architecture == "BaselineCNN":
        return BaselineCNN(config)
    if config.architecture == "ResNet18":
        return ResNet18Classifier(config)
    raise ValueError(f"Unsupported architecture: {config.architecture}")
