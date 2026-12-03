"""Inference module for NeuroScan four-class MRI classification."""

from pathlib import Path
from typing import Any

import torch

from neuroscan.data.dataset import EXPECTED_LABELS
from neuroscan.data.preprocessing import ImagePreprocessor, PreprocessingConfig
from neuroscan.ml.config import ModelConfig
from neuroscan.ml.inference.binary import derive_binary_scores
from neuroscan.ml.models.factory import build_model
from neuroscan.ml.training.trainer import resolve_device

EDUCATIONAL_DISCLAIMER = (
    "Educational and research model output only. Raw Softmax and derived scores "
    "are not calibrated probabilities and must not be used for diagnosis."
)


class CheckpointMetadataError(ValueError):
    """Raised when a checkpoint is missing required metadata or is incompatible."""


class InferencePredictor:
    """Load a trained BaselineCNN checkpoint and run deterministic inference."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: torch.device,
        preprocessor: ImagePreprocessor,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.device = device
        self.preprocessor = preprocessor
        self.metadata = metadata or {}
        self._ordered_classes = [
            name for name, _ in sorted(EXPECTED_LABELS.items(), key=lambda kv: kv[1])
        ]

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
    ) -> "InferencePredictor":
        """Safely load a checkpoint and reconstruct BaselineCNN from its metadata."""
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        target_device = resolve_device(device)
        checkpoint = torch.load(ckpt_path, map_location=target_device, weights_only=False)
        if not isinstance(checkpoint, dict):
            raise CheckpointMetadataError("Checkpoint must be a dictionary.")

        if "model_state_dict" not in checkpoint:
            raise CheckpointMetadataError("Checkpoint is missing 'model_state_dict'.")
        raw_cfg = checkpoint.get("model_config")
        if not isinstance(raw_cfg, dict):
            raise CheckpointMetadataError("Checkpoint is missing valid 'model_config' metadata.")

        try:
            cfg_dict = dict(raw_cfg)
            if "channels" in cfg_dict and isinstance(cfg_dict["channels"], list):
                cfg_dict["channels"] = tuple(cfg_dict["channels"])
            model_cfg = ModelConfig(**cfg_dict)
        except (TypeError, ValueError) as exc:
            raise CheckpointMetadataError(f"Incompatible 'model_config' metadata: {exc}") from exc

        if model_cfg.num_classes != len(EXPECTED_LABELS):
            raise CheckpointMetadataError(
                f"Expected {len(EXPECTED_LABELS)} classes, got {model_cfg.num_classes}."
            )

        model = build_model(model_cfg).to(target_device)
        try:
            model.load_state_dict(checkpoint["model_state_dict"])
        except RuntimeError as exc:
            raise CheckpointMetadataError(f"Incompatible model weights: {exc}") from exc
        model.eval()

        prep_cfg = preprocessing_config or PreprocessingConfig(image_size=model_cfg.input_size)
        preprocessor = ImagePreprocessor(prep_cfg)
        metadata = {
            "architecture": model_cfg.architecture,
            "experiment_id": ckpt_path.parent.name,
            "epoch": checkpoint.get("epoch"),
            "best_val_accuracy": checkpoint.get("best_val_accuracy"),
            "input_size": model_cfg.input_size,
            "device": str(target_device),
            "checkpoint_path": str(ckpt_path),
        }
        return cls(
            model,
            device=target_device,
            preprocessor=preprocessor,
            metadata=metadata,
        )

    def predict(self, image_path: str | Path) -> dict[str, Any]:
        """Validate, preprocess deterministically, and run four-class inference."""
        array = self.preprocessor(image_path, training=False)
        tensor = torch.from_numpy(array).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        class_scores = {
            name: float(score)
            for name, score in zip(self._ordered_classes, probs, strict=True)
        }
        predicted_idx = max(range(len(probs)), key=lambda i: probs[i])
        predicted_class = self._ordered_classes[predicted_idx]
        predicted_score = float(probs[predicted_idx])

        return {
            "predicted_class": predicted_class,
            "predicted_score": predicted_score,
            "class_scores": class_scores,
            "binary_scores": derive_binary_scores(class_scores),
            "logits": [float(v) for v in logits.squeeze(0).cpu().tolist()],
            "metadata": dict(self.metadata),
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }
