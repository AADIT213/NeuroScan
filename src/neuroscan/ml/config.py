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
    pretrained: bool = False
    freeze_backbone: bool = False
    unfreeze_layer4: bool = False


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
    optimizer: str = "AdamW"
    scheduler: str = "CosineAnnealingLR"
    augmentation: bool = True
    class_weights: tuple[float, ...] | None = None
    early_stopping_patience: int | None = None
    backbone_learning_rate: float | None = None
    head_learning_rate: float | None = None

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError(
                "epochs must be positive, learning_rate positive, and weight_decay non-negative."
            )
        if self.optimizer not in {"AdamW", "Adam"}:
            raise ValueError("optimizer must be AdamW or Adam.")
        if self.scheduler not in {"CosineAnnealingLR", "None"}:
            raise ValueError("scheduler must be CosineAnnealingLR or None.")
        if self.early_stopping_patience is not None and self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive when provided.")
        for value in (self.backbone_learning_rate, self.head_learning_rate):
            if value is not None and value <= 0:
                raise ValueError("Differential learning rates must be positive.")
        if self.class_weights is not None and len(self.class_weights) != self.model.num_classes:
            raise ValueError("class_weights must match model.num_classes.")
