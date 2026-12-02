"""Configuration dataclasses for NeuroScan ML models and training."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the four-class baseline CNN."""

    architecture: str = "BaselineCNN"
    num_classes: int = 4
    in_channels: int = 3
    input_size: int = 224
    channels: tuple[int, int, int, int] = (32, 64, 128, 256)
    dropout: float = 0.3


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for reproducible baseline training."""

    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    use_scheduler: bool = True
    grad_clip_norm: float | None = 1.0
    deterministic: bool = True
    model: ModelConfig = field(default_factory=ModelConfig)
