"""API route definitions for NeuroScan."""

import base64
import io
import tempfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool

from neuroscan.api.config import APISettings
from neuroscan.api.lifecycle import ModelState, get_model_state, get_settings
from neuroscan.api.schemas import (
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    ReadinessResponse,
)
from neuroscan.data.dataset import EXPECTED_LABELS
from neuroscan.data.validation import ImageValidationError
from neuroscan.ml.experiments import compare_experiments, get_experiment, list_experiments
from neuroscan.ml.inference import EDUCATIONAL_DISCLAIMER

router = APIRouter()

_ORDERED_CLASSES = [
    name for name, _ in sorted(EXPECTED_LABELS.items(), key=lambda kv: kv[1])
]
_CHUNK_SIZE = 64 * 1024  # 64 KiB


@router.get("/api/v1/experiments", tags=["experiments"])
def experiments(settings: Annotated[APISettings, Depends(get_settings)]) -> list[dict[str, Any]]:
    return list_experiments(settings.experiments_dir)


@router.get("/api/v1/experiments/compare", tags=["experiments"])
def compare(
    settings: Annotated[APISettings, Depends(get_settings)],
    ids: Annotated[list[str] | None, Query()] = None,
) -> list[dict[str, Any]]:
    return compare_experiments(settings.experiments_dir, ids)


@router.get("/api/v1/experiments/{experiment_id}", tags=["experiments"])
def experiment_detail(
    experiment_id: str, settings: Annotated[APISettings, Depends(get_settings)]
) -> dict[str, Any]:
    result = get_experiment(settings.experiments_dir, experiment_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return result


@router.get(
    "/api/v1/experiments/{experiment_id}/artifacts/{artifact_path:path}",
    tags=["experiments"],
)
def experiment_artifact(
    experiment_id: str,
    artifact_path: str,
    settings: Annotated[APISettings, Depends(get_settings)],
) -> FileResponse:
    base = Path(settings.experiments_dir).resolve()
    if Path(experiment_id).name != experiment_id:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    target = (base / experiment_id / artifact_path).resolve()
    allowed = (base / experiment_id).resolve()
    if allowed not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(target)
SAFE_METADATA_FIELDS = frozenset(
    {"architecture", "experiment_id", "epoch", "best_val_accuracy", "input_size", "device"}
)


def _filter_public_metadata(raw_meta: dict[str, Any] | None) -> dict[str, Any]:
    """Return only explicitly allowlisted public metadata fields."""
    if not raw_meta:
        return {}
    return {k: v for k, v in raw_meta.items() if k in SAFE_METADATA_FIELDS}


def _encode_pil_png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _encode_heatmap_png_base64(heatmap: np.ndarray) -> str:
    gray = Image.fromarray((np.clip(heatmap, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    return _encode_pil_png_base64(gray)


@asynccontextmanager
async def _streamed_upload_file(
    file: UploadFile, max_bytes: int
) -> AsyncIterator[Path]:
    """Stream upload in bounded chunks to a transient temp file and always delete it."""
    total_bytes = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=".upload") as tmp:
        tmp_path = Path(tmp.name)
        try:
            while True:
                chunk = await file.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"Uploaded file exceeds maximum allowed size of "
                            f"{max_bytes} bytes."
                        ),
                    )
                tmp.write(chunk)
        except Exception:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise

    if total_bytes == 0:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        yield tmp_path
    finally:
        tmp_path.unlink(missing_ok=True)


def _run_predict_locked(state: ModelState, tmp_path: Path) -> dict[str, Any]:
    """Execute prediction under the shared model lock."""
    with state.model_lock:
        return state.predictor.predict(tmp_path)


def _run_gradcam_locked(
    state: ModelState,
    tmp_path: Path,
    target_class: str | None,
    target_layer_name: str,
) -> dict[str, Any]:
    """Execute selected Grad-CAM layer under the shared model lock."""

    with state.model_lock:
        if target_layer_name == "layer4":
            return state.gradcam.generate(
                tmp_path,
                target_class=target_class,
            )

        backbone = getattr(state.predictor.model, "backbone", None)

        if backbone is None or not hasattr(backbone, "layer3"):
            raise ValueError(
                "Layer3 Grad-CAM is supported only for ResNet-style models."
            )

        selected_layer = backbone.layer3[-1].conv2

        return state.gradcam.generate(
            tmp_path,
            target_class=target_class,
            target_layer=selected_layer,
        )


@router.get("/health", response_model=HealthResponse, tags=["operational"])
def health(settings: Annotated[APISettings, Depends(get_settings)]) -> HealthResponse:
    """Liveness check; does not imply the ML model is loaded."""
    return HealthResponse(
        status="ok",
        service=settings.service_name,
        version=settings.version,
    )


@router.get("/ready", response_model=ReadinessResponse, tags=["operational"])
def ready(
    state: Annotated[ModelState, Depends(get_model_state)],
) -> JSONResponse | ReadinessResponse:
    """Readiness check indicating whether inference is available."""
    if state.predictor is None:
        body = ReadinessResponse(
            ready=False,
            model_loaded=False,
            reason=state.load_error or "Model is not loaded.",
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=body.model_dump(),
        )
    return ReadinessResponse(ready=True, model_loaded=True, reason=None)


@router.get("/api/v1/model/info", response_model=ModelInfoResponse, tags=["model"])
def model_info(
    state: Annotated[ModelState, Depends(get_model_state)],
) -> ModelInfoResponse:
    """Return loaded model metadata, class order, and educational disclaimer."""
    if state.predictor is None:
        return ModelInfoResponse(
            available=False,
            architecture=None,
            classes=_ORDERED_CLASSES,
            input_dimensions=[3, 224, 224],
            metadata={},
            disclaimer=EDUCATIONAL_DISCLAIMER,
        )

    safe_meta = _filter_public_metadata(getattr(state.predictor, "metadata", None))
    input_size = int(safe_meta.get("input_size", 224))
    return ModelInfoResponse(
        available=True,
        architecture=safe_meta.get("architecture", "BaselineCNN"),
        classes=_ORDERED_CLASSES,
        input_dimensions=[3, input_size, input_size],
        metadata=safe_meta,
        disclaimer=EDUCATIONAL_DISCLAIMER,
    )


@router.post("/api/v1/predict", response_model=PredictResponse, tags=["inference"])
async def predict(
    file: Annotated[UploadFile, File(...)],
    settings: Annotated[APISettings, Depends(get_settings)],
    state: Annotated[ModelState, Depends(get_model_state)],
) -> PredictResponse:
    """Run four-class MRI inference and derived binary score aggregation."""
    if state.predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not ready for inference.",
        )

    request_id = str(uuid.uuid4())
    async with _streamed_upload_file(file, settings.max_upload_bytes) as tmp_path:
        try:
            result = await run_in_threadpool(_run_predict_locked, state, tmp_path)
        except ImageValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid, unsupported, or corrupted image file.",
            ) from exc

    safe_meta = _filter_public_metadata(result.get("metadata"))

    return PredictResponse(
        request_id=request_id,
        predicted_class=result["predicted_class"],
        predicted_score=result["predicted_score"],
        class_scores=result["class_scores"],
        binary_scores=result["binary_scores"],
        model_metadata=safe_meta,
        disclaimer=result.get("disclaimer", EDUCATIONAL_DISCLAIMER),
    )


@router.post("/api/v1/explain", response_model=ExplainResponse, tags=["explainability"])
async def explain(
    file: Annotated[UploadFile, File(...)],
    settings: Annotated[APISettings, Depends(get_settings)],
    state: Annotated[ModelState, Depends(get_model_state)],
    target_class: Annotated[str | None, Query()] = None,
    target_layer: Annotated[
        Literal["layer3", "layer4"], Query()
    ] = "layer4",
) -> ExplainResponse:
    """Generate a Grad-CAM attention heatmap and overlay for an MRI image."""
    if state.predictor is None or state.gradcam is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Explainability service is not ready.",
        )

    if target_class is not None and target_class not in EXPECTED_LABELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid target_class. Expected one of: {_ORDERED_CLASSES}.",
        )

    request_id = str(uuid.uuid4())
    async with _streamed_upload_file(file, settings.max_upload_bytes) as tmp_path:
        try:
            cam_result = await run_in_threadpool(
                _run_gradcam_locked,
                state,
                tmp_path,
                target_class,
                target_layer,
            )
        except ImageValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid, unsupported, or corrupted image file.",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    return ExplainResponse(
        request_id=request_id,
        target_class=cam_result["target_class"],
        target_class_index=cam_result["target_class_index"],
        target_layer=target_layer,
        heatmap_base64=_encode_heatmap_png_base64(cam_result["heatmap"]),
        overlay_base64=_encode_pil_png_base64(cam_result["overlay"]),
        disclaimer=cam_result["disclaimer"],
    )
