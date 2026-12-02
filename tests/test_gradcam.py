from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from neuroscan.data.preprocessing import ImagePreprocessor, PreprocessingConfig
from neuroscan.ml.config import ModelConfig
from neuroscan.ml.explainability import GradCAM
from neuroscan.ml.models.cnn import BaselineCNN


def _create_test_image(path: Path, size: tuple[int, int] = (100, 80)) -> Path:
    img = Image.new("RGB", size, (40, 40, 40))
    for x in range(40):
        for y in range(size[1]):
            img.putpixel((x, y), (200, 100, 50))
    img.save(path)
    return path


def test_gradcam_dimensions_normalization_and_target_selection(tmp_path: Path) -> None:
    model = BaselineCNN(ModelConfig(input_size=64, channels=(8, 16, 32, 64), dropout=0.0))
    preprocessor = ImagePreprocessor(PreprocessingConfig(image_size=64))
    cam = GradCAM(model, preprocessor=preprocessor, device="cpu")

    img_path = _create_test_image(tmp_path / "sample.png", size=(100, 80))

    # Default predicted class
    res_default = cam.generate(img_path)
    heatmap = res_default["heatmap"]
    assert heatmap.shape == (80, 100)
    assert float(np.min(heatmap)) >= 0.0
    assert float(np.max(heatmap)) <= 1.0
    assert isinstance(res_default["overlay"], Image.Image)
    assert res_default["overlay"].size == (100, 80)

    # Explicit target class by name and index
    res_named = cam.generate(img_path, target_class="meningioma")
    assert res_named["target_class"] == "meningioma"
    assert res_named["target_class_index"] == 1

    res_idx = cam.generate(img_path, target_class=3)
    assert res_idx["target_class"] == "pituitary"

    with pytest.raises(ValueError):
        cam.generate(img_path, target_class="unknown_class")


def test_gradcam_handles_zero_gradients_safely(tmp_path: Path) -> None:
    model = BaselineCNN(ModelConfig(input_size=64, channels=(8, 16, 32, 64), dropout=0.0))
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()

    preprocessor = ImagePreprocessor(PreprocessingConfig(image_size=64))
    cam = GradCAM(model, preprocessor=preprocessor, device="cpu")
    img_path = _create_test_image(tmp_path / "zero.png", size=(64, 64))

    res = cam.generate(img_path)
    heatmap = res["heatmap"]
    assert heatmap.shape == (64, 64)
    assert np.isfinite(heatmap).all()
    assert float(np.max(heatmap)) == 0.0
