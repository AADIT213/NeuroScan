from pathlib import Path

import pytest
import torch
from PIL import Image

from neuroscan.data.validation import ImageValidationError
from neuroscan.ml.config import ModelConfig, TrainingConfig
from neuroscan.ml.inference import (
    CheckpointMetadataError,
    InferencePredictor,
    derive_binary_scores,
)
from neuroscan.ml.models.cnn import BaselineCNN
from neuroscan.ml.training.checkpointing import save_checkpoint


def _create_dummy_checkpoint(tmp_path: Path) -> Path:
    cfg = TrainingConfig(
        epochs=1,
        model=ModelConfig(input_size=64, channels=(8, 16, 32, 64), dropout=0.0),
    )
    model = BaselineCNN(cfg.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return save_checkpoint(
        tmp_path / "best_model.pt",
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=0,
        best_val_accuracy=0.75,
        training_config=cfg,
    )


def _create_test_image(path: Path, size: tuple[int, int] = (96, 80)) -> Path:
    Image.new("RGB", size, (120, 90, 60)).save(path)
    return path


def test_inference_from_checkpoint_and_binary_derivation(tmp_path: Path) -> None:
    ckpt_path = _create_dummy_checkpoint(tmp_path)
    img_path = _create_test_image(tmp_path / "mri.png")

    predictor = InferencePredictor.from_checkpoint(ckpt_path, device="cpu")
    result = predictor.predict(img_path)

    assert result["predicted_class"] in {"glioma", "meningioma", "notumor", "pituitary"}
    assert len(result["class_scores"]) == 4
    assert abs(sum(result["class_scores"].values()) - 1.0) < 1e-5

    binary = result["binary_scores"]
    expected_tumor = (
        result["class_scores"]["glioma"]
        + result["class_scores"]["meningioma"]
        + result["class_scores"]["pituitary"]
    )
    assert abs(binary["tumor"] - expected_tumor) < 1e-6
    assert abs(binary["no_tumor"] - result["class_scores"]["notumor"]) < 1e-6
    assert abs((binary["tumor"] + binary["no_tumor"]) - 1.0) < 1e-5


def test_inference_invalid_checkpoint_and_metadata(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        InferencePredictor.from_checkpoint(tmp_path / "missing.pt", device="cpu")

    bad_ckpt = tmp_path / "bad_meta.pt"
    torch.save({"model_state_dict": {}}, bad_ckpt)
    with pytest.raises(CheckpointMetadataError):
        InferencePredictor.from_checkpoint(bad_ckpt, device="cpu")

    incompatible_ckpt = tmp_path / "incompatible.pt"
    torch.save(
        {
            "model_state_dict": {},
            "model_config": {"num_classes": 4, "channels": [8, 16, 32, 64]},
        },
        incompatible_ckpt,
    )
    with pytest.raises(CheckpointMetadataError):
        InferencePredictor.from_checkpoint(incompatible_ckpt, device="cpu")


def test_inference_rejects_invalid_image(tmp_path: Path) -> None:
    ckpt_path = _create_dummy_checkpoint(tmp_path)
    predictor = InferencePredictor.from_checkpoint(ckpt_path, device="cpu")

    bad_img = tmp_path / "not_an_image.png"
    bad_img.write_text("not image bytes", encoding="utf-8")
    with pytest.raises(ImageValidationError):
        predictor.predict(bad_img)


def test_derive_binary_scores_rejects_missing_classes() -> None:
    with pytest.raises(ValueError):
        derive_binary_scores({"glioma": 0.5, "notumor": 0.5})
