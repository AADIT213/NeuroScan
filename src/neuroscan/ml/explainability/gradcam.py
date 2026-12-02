"""Grad-CAM explainability for NeuroScan BaselineCNN."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from neuroscan.data.dataset import EXPECTED_LABELS
from neuroscan.data.preprocessing import ImagePreprocessor

GRADCAM_DISCLAIMER = (
    "Grad-CAM visualizes regions of model attention. It is not proof of the "
    "model's reasoning, causal explanation, or clinically reliable tumor localization."
)


def _apply_heat_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Map a [0, 1] 2D heatmap to an RGB uint8 array without external plotting libs."""
    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def _default_target_layer(model: nn.Module) -> nn.Module:
    """Select a final convolutional layer for supported NeuroScan models."""
    if hasattr(model, "cam_target_layer"):
        return model.cam_target_layer
    if hasattr(model, "features"):
        return model.features[-1][0]
    raise ValueError("Cannot select a Grad-CAM target layer for this model.")


class GradCAM:
    """Class-specific Grad-CAM for supported NeuroScan classifiers."""

    def __init__(
        self,
        model: nn.Module,
        *,
        target_layer: nn.Module | None = None,
        preprocessor: ImagePreprocessor | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.model.eval()
        self.target_layer = target_layer or _default_target_layer(model)
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.device = torch.device(device)
        self._ordered_classes = [
            name for name, _ in sorted(EXPECTED_LABELS.items(), key=lambda kv: kv[1])
        ]
    def _resolve_target_index(
        self, logits: torch.Tensor, target_class: int | str | None
    ) -> int:
        if target_class is None:
            return int(torch.argmax(logits, dim=1).item())
        if isinstance(target_class, str):
            if target_class not in EXPECTED_LABELS:
                raise ValueError(f"Unknown target_class: {target_class!r}")
            return EXPECTED_LABELS[target_class]
        if not 0 <= target_class < len(self._ordered_classes):
            raise ValueError(
                f"target_class index out of range: {target_class} "
                f"(expected 0..{len(self._ordered_classes) - 1})."
            )
        return int(target_class)

    def generate(
    self,
    image_path: str | Path,
    *,
    target_class: int | str | None = None,
    alpha: float = 0.4,
    target_layer: nn.Module | None = None,
) -> dict[str, Any]:
        """Generate a normalized Grad-CAM heatmap and RGB overlay for an MRI image."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0.")

        array = self.preprocessor(image_path, training=False)
        tensor = torch.from_numpy(array).unsqueeze(0).to(self.device)
        tensor.requires_grad_(True)


        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def _capture_gradient(gradient: torch.Tensor) -> None:
            gradients.append(gradient.detach())

        def _forward_hook(
            _module: nn.Module,
            _inp: Any,
            output: torch.Tensor,
        ) -> None:
            activations.append(output.detach())
            output.register_hook(_capture_gradient)

        active_layer = target_layer or self.target_layer
        fwd_handle = active_layer.register_forward_hook(_forward_hook)

        try:
            self.model.zero_grad(set_to_none=True)

            logits = self.model(tensor)
            target_idx = self._resolve_target_index(logits, target_class)

            score = logits[0, target_idx]
            score.backward()

            if not activations or not gradients:
                raise RuntimeError(
                    "Grad-CAM hooks failed to capture activations or gradients."
                )

            act = activations[0]
            grad = gradients[0]

            weights = grad.mean(dim=(2, 3), keepdim=True)

            cam = torch.relu(
                (weights * act).sum(dim=1, keepdim=True)
            ).squeeze().cpu().numpy()

        finally:
            fwd_handle.remove()
            activations.clear()
            gradients.clear()


        max_val = float(np.max(cam)) if cam.size > 0 else 0.0
        if max_val > 0.0 and np.isfinite(max_val):
            cam_norm = (cam / max_val).astype(np.float32)
        else:
            cam_norm = np.zeros_like(cam, dtype=np.float32)

        with Image.open(image_path) as source:
            orig_rgb = ImageOps.exif_transpose(source).convert("RGB")
        orig_w, orig_h = orig_rgb.size

        cam_pil = Image.fromarray((cam_norm * 255.0).astype(np.uint8), mode="L").resize(
            (orig_w, orig_h), resample=Image.Resampling.BILINEAR
        )
        resized_heatmap = (np.asarray(cam_pil, dtype=np.float32) / 255.0).astype(np.float32)

        heat_rgb = Image.fromarray(_apply_heat_colormap(resized_heatmap), mode="RGB")
        overlay = Image.blend(orig_rgb, heat_rgb, alpha=alpha)

        return {
            "target_class": self._ordered_classes[target_idx],
            "target_class_index": target_idx,
            "heatmap": resized_heatmap,
            "overlay": overlay,
            "disclaimer": GRADCAM_DISCLAIMER,
        }
