"""Baseline convolutional neural network for four-class MRI classification."""

from torch import Tensor, nn

from neuroscan.ml.config import ModelConfig


class BaselineCNN(nn.Module):
    """Configurable convolutional model that returns class logits."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()

        layers: list[nn.Module] = []
        input_channels = self.config.in_channels
        for output_channels in self.config.channels:
            layers.extend(
                [
                    nn.Conv2d(
                        input_channels,
                        output_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            input_channels = output_channels

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(input_channels, self.config.num_classes),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 4:
            raise ValueError("Expected input with shape (batch, channels, height, width).")
        if inputs.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected {self.config.in_channels} input channels, got {inputs.shape[1]}."
            )
        return self.classifier(self.features(inputs))

    def count_parameters(self) -> int:
        """Return the number of trainable model parameters."""
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
