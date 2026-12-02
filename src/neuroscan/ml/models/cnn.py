"""Four-class baseline CNN for educational brain MRI classification."""

import torch
from torch import nn

from neuroscan.ml.config import ModelConfig


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Build a standard Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class BaselineCNN(nn.Module):
    """Modular four-block CNN returning raw logits for four MRI classes.

    Input shape: [batch_size, 3, 224, 224]
    Output shape: [batch_size, 4] (raw logits, never Softmax).
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        if len(self.config.channels) != 4:
            raise ValueError("BaselineCNN requires exactly 4 channel dimensions.")
        if self.config.num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        c1, c2, c3, c4 = self.config.channels
        self.features = nn.Sequential(
            _conv_block(self.config.in_channels, c1),
            _conv_block(c1, c2),
            _conv_block(c2, c3),
            _conv_block(c3, c4),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(c4, self.config.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input tensor [B, C, H, W], got shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected {self.config.in_channels} input channels, got {x.shape[1]}."
            )
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return the number of model parameters."""
        params = self.parameters()
        if trainable_only:
            params = (p for p in params if p.requires_grad)
        return sum(p.numel() for p in params)
