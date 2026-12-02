"""Deterministic evaluation and configurable training image preprocessing."""

from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from neuroscan.data.validation import validate_image


@dataclass(frozen=True)
class PreprocessingConfig:
    """Settings shared by model training and inference."""

    image_size: int = 224
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    horizontal_flip_probability: float = 0.5
    rotation_degrees: float = 10.0
    brightness_jitter: float = 0.0

    def __post_init__(self) -> None:
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32.")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("mean and std must each contain three RGB values.")
        if any(value <= 0 for value in self.std):
            raise ValueError("All standard deviation values must be positive.")
        if not 0.0 <= self.horizontal_flip_probability <= 1.0:
            raise ValueError("horizontal_flip_probability must be between 0 and 1.")
        if self.rotation_degrees < 0:
            raise ValueError("rotation_degrees cannot be negative.")
        if not 0.0 <= self.brightness_jitter <= 1.0:
            raise ValueError("brightness_jitter must be between 0 and 1.")


class ImagePreprocessor:
    """Convert MRI image files into normalized RGB arrays.

    Output layout is channel-first (C, H, W), float32. Evaluation and inference
    are deterministic. Random augmentation is enabled only when training=True.
    """

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def __call__(
        self,
        image_path: str | Path,
        *,
        training: bool = False,
        seed: int | None = None,
    ) -> np.ndarray:
        validate_image(image_path)

        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

        if training:
            image = self._augment(image, random.Random(seed))

        # Fit inside the target square and pad rather than stretching the MRI.
        image = ImageOps.pad(
            image,
            (self.config.image_size, self.config.image_size),
            method=Image.Resampling.BILINEAR,
            color=(0, 0, 0),
            centering=(0.5, 0.5),
        )

        pixels = np.asarray(image, dtype=np.float32) / 255.0
        mean = np.asarray(self.config.mean, dtype=np.float32)
        std = np.asarray(self.config.std, dtype=np.float32)
        normalized = (pixels - mean) / std

        return np.transpose(normalized, (2, 0, 1)).astype(np.float32)

    def _augment(self, image: Image.Image, rng: random.Random) -> Image.Image:
        if rng.random() < self.config.horizontal_flip_probability:
            image = ImageOps.mirror(image)

        if self.config.rotation_degrees > 0:
            angle = rng.uniform(
                -self.config.rotation_degrees,
                self.config.rotation_degrees,
            )
            image = image.rotate(
                angle,
                resample=Image.Resampling.BILINEAR,
                fillcolor=(0, 0, 0),
            )

        if self.config.brightness_jitter > 0:
            amount = self.config.brightness_jitter
            factor = rng.uniform(1.0 - amount, 1.0 + amount)
            image = ImageEnhance.Brightness(image).enhance(factor)

        return image


def preprocess_image(
    image_path: str | Path,
    *,
    training: bool = False,
    seed: int | None = None,
    config: PreprocessingConfig | None = None,
) -> np.ndarray:
    """Convenience function for preprocessing one image."""
    return ImagePreprocessor(config)(image_path, training=training, seed=seed)
