from pathlib import Path

import pytest
from PIL import Image

from neuroscan.data.validation import ImageValidationError, validate_image


def test_validate_image_returns_dimensions(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (128, 96)).save(image_path)

    assert validate_image(image_path) == (128, 96)


def test_validate_image_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ImageValidationError, match="does not exist"):
        validate_image(tmp_path / "missing.png")


def test_validate_image_rejects_small_image(tmp_path: Path) -> None:
    image_path = tmp_path / "small.png"
    Image.new("RGB", (16, 16)).save(image_path)

    with pytest.raises(ImageValidationError, match="too small"):
        validate_image(image_path)


def test_validate_image_rejects_corrupt_file(tmp_path: Path) -> None:
    image_path = tmp_path / "broken.png"
    image_path.write_bytes(b"not an image")

    with pytest.raises(ImageValidationError, match="cannot be decoded"):
        validate_image(image_path)
