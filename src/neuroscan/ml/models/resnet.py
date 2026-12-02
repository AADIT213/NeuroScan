"""ResNet18 transfer-learning model for the four-class MRI task."""

from __future__ import annotations

import torch
from torch import nn

from neuroscan.ml.config import ModelConfig


class ResNet18Classifier(nn.Module):
    """Torchvision ResNet18 with a configurable four-class classification head."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig(architecture="ResNet18")
        if self.config.num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        try:
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:
            raise RuntimeError("ResNet18 requires the torchvision package.") from exc

        weights = None
        self.pretrained_requested = bool(self.config.pretrained)
        self.pretrained_loaded = False
        if self.config.pretrained:
            try:
                weights = ResNet18_Weights.DEFAULT
            except Exception as exc:  # pragma: no cover - depends on torchvision version
                raise RuntimeError(
                    "This torchvision version does not provide ResNet18 weights."
                ) from exc
        try:
            self.backbone = resnet18(weights=weights)
            self.pretrained_loaded = weights is not None
        except Exception as exc:
            if not self.config.pretrained:
                raise
            # A download/cache failure must be visible to callers and metadata.
            self.pretrained_error = str(exc)
            self.backbone = resnet18(weights=None)

        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, self.config.num_classes)
        if self.config.freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            for parameter in self.backbone.fc.parameters():
                parameter.requires_grad = True
            if self.config.unfreeze_layer4:
                for parameter in self.backbone.layer4.parameters():
                    parameter.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.config.in_channels:
            raise ValueError("Expected input shape [B, 3, H, W].")
        return self.backbone(x)

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters()
        if trainable_only:
            params = (p for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    @property
    def cam_target_layer(self) -> nn.Module:
        return self.backbone.layer4[-1].conv2
