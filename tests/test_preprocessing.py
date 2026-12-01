from pathlib import Path

import numpy as np
from PIL import Image

from neuroscan.data.preprocessing import ImagePreprocessor, PreprocessingConfig


def make_image(path: Path, size: tuple[int, int] = (80, 60)) -> Path:
    Image.new("RGB", size, color=(128, 100, 80)).save(path)
    return path


def test_preprocessing_output_shape_dtype_and_range(tmp_path: Path) -> None:
    image_path = make_image(tmp_path / "sample.png")
    processor = ImagePreprocessor(PreprocessingConfig(image_size=64))

    result = processor(image_path)

    assert result.shape == (3, 64, 64)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()


def test_evaluation_preprocessing_is_deterministic(tmp_path: Path) -> None:
    image_path = make_image(tmp_path / "sample.png")
    processor = ImagePreprocessor(PreprocessingConfig(image_size=64))

    first = processor(image_path, training=False)
    second = processor(image_path, training=False)

    np.testing.assert_array_equal(first, second)


def test_training_augmentation_is_reproducible_with_seed(tmp_path: Path) -> None:
    image_path = make_image(tmp_path / "sample.png")
    config = PreprocessingConfig(
        image_size=64,
        horizontal_flip_probability=1.0,
        rotation_degrees=8.0,
        brightness_jitter=0.1,
    )
    processor = ImagePreprocessor(config)

    first = processor(image_path, training=True, seed=123)
    second = processor(image_path, training=True, seed=123)

    np.testing.assert_array_equal(first, second)


def test_training_augmentation_is_not_applied_to_evaluation(tmp_path: Path) -> None:
    image_path = make_image(tmp_path / "sample.png")
    config = PreprocessingConfig(
        image_size=64,
        horizontal_flip_probability=1.0,
        rotation_degrees=10.0,
    )
    processor = ImagePreprocessor(config)

    evaluation = processor(image_path, training=False)
    repeated_evaluation = processor(image_path, training=False)

    np.testing.assert_array_equal(evaluation, repeated_evaluation)
