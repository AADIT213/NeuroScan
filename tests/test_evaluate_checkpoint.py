"""Regression tests for architecture-aware held-out checkpoint evaluation."""

import importlib.util
from pathlib import Path

import torch

from neuroscan.ml.config import ModelConfig
from neuroscan.ml.models.factory import build_model


def _evaluation_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_checkpoint.py"
    spec = importlib.util.spec_from_file_location("evaluate_checkpoint", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluator_reconstructs_resnet_checkpoint(tmp_path: Path) -> None:
    config = ModelConfig(architecture="ResNet18", pretrained=False)
    model = build_model(config)
    checkpoint_path = tmp_path / "resnet.pt"
    torch.save(
        {"model_config": config.__dict__, "model_state_dict": model.state_dict()},
        checkpoint_path,
    )

    restored, checkpoint = _evaluation_script().load_evaluation_model(
        checkpoint_path, torch.device("cpu")
    )

    assert checkpoint["model_config"]["architecture"] == "ResNet18"
    assert restored(torch.zeros(1, 3, 224, 224)).shape == (1, 4)
