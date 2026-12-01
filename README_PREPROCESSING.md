# NeuroScan preprocessing engine patch

## What this adds

- Image validation for supported formats, dimensions, and corrupt files.
- EXIF orientation handling and RGB conversion.
- Aspect-ratio-preserving resize with centered padding (default: 224 x 224).
- ImageNet-style channel normalization.
- Channel-first (`C, H, W`) `float32` NumPy output.
- Optional training-only horizontal flip, rotation, and brightness jitter.
- Seeded augmentation for reproducible experiments.
- Tests that check deterministic evaluation and reproducible training augmentation.

## Integration

Copy the `src/`, `configs/`, and `tests/` folders into the repository, merging with
existing folders. Do not overwrite existing files with the same name.

Add NumPy to the main project dependencies in `pyproject.toml`:

```toml
dependencies = [
    "Pillow>=10.0.0",
    "numpy>=1.26.0",
]
```

If `dependencies` already exists, add only the NumPy entry rather than replacing
the existing dependency list. Then run:

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest
```

## Quick usage

```python
from neuroscan.data.preprocessing import ImagePreprocessor, PreprocessingConfig

config = PreprocessingConfig(image_size=224)
processor = ImagePreprocessor(config)

# Training only: random augmentation is enabled.
training_array = processor("path/to/image.jpg", training=True, seed=42)

# Validation, testing, and inference: deterministic; no random augmentation.
evaluation_array = processor("path/to/image.jpg", training=False)
```

The output is a NumPy array with shape `(3, 224, 224)` and dtype `float32`.
This component does not train a model or modify source images.

## Important research note

Horizontal flips and rotations are configurable engineering defaults, not yet
validated MRI-domain choices. Before model training, review whether these
augmentations are scientifically appropriate for the dataset and intended task.
Keep evaluation and inference transformations identical. Aspect ratio is preserved using centered padding, avoiding geometric stretching.
