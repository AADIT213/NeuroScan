"""Input image validation helpers."""

from pathlib import Path

from PIL import Image, UnidentifiedImageError

SUPPORTED_FORMATS = {"JPEG", "PNG", "BMP", "TIFF", "WEBP"}


class ImageValidationError(ValueError):
    """Raised when an input image is not suitable for preprocessing."""


def validate_image(
    image_path: str | Path,
    *,
    min_width: int = 32,
    min_height: int = 32,
    max_pixels: int = 40_000_000,
) -> tuple[int, int]:
    """Validate that a file is a supported, decodable image.

    Returns:
        The original image size as (width, height).
    """
    path = Path(image_path)

    if not path.exists():
        raise ImageValidationError(f"Image file does not exist: {path}")
    if not path.is_file():
        raise ImageValidationError(f"Image path is not a file: {path}")

    try:
        with Image.open(path) as image:
            image_format = image.format
            width, height = image.size
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Image cannot be decoded: {path}") from exc

    if image_format not in SUPPORTED_FORMATS:
        raise ImageValidationError(
            f"Unsupported image format: {image_format!r}. "
            f"Supported formats: {sorted(SUPPORTED_FORMATS)}"
        )
    if width < min_width or height < min_height:
        raise ImageValidationError(
            f"Image is too small ({width}x{height}); minimum is "
            f"{min_width}x{min_height}."
        )
    if width * height > max_pixels:
        raise ImageValidationError(
            f"Image is too large ({width}x{height}); maximum pixel count is {max_pixels}."
        )

    return width, height
