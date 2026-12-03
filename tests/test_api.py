import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from neuroscan.api import APISettings, create_app
from neuroscan.api.config import load_api_settings
from neuroscan.api.lifecycle import ModelState, get_model_state
from neuroscan.data.validation import ImageValidationError
from neuroscan.ml.explainability import GRADCAM_DISCLAIMER
from neuroscan.ml.inference import EDUCATIONAL_DISCLAIMER


def test_checkpoint_path_and_cors_are_environment_configured(monkeypatch) -> None:
    monkeypatch.setenv("NEUROSCAN_CHECKPOINT_PATH", "artifacts/example.pt")
    monkeypatch.setenv("NEUROSCAN_CORS_ORIGINS", "http://localhost:3000,http://localhost:3001")
    settings = load_api_settings()
    assert settings.checkpoint_path == "artifacts/example.pt"
    assert settings.cors_origins == ("http://localhost:3000", "http://localhost:3001")


def test_experiment_endpoint_reads_registered_artifacts(tmp_path) -> None:
    exp = tmp_path / "run_a"
    exp.mkdir()
    (exp / "best_model.pt").write_bytes(b"checkpoint")
    (exp / "experiment_metadata.json").write_text(
        '{"experiment_id":"run_a","architecture":"BaselineCNN"}'
    )
    (exp / "validation_metrics.json").write_text('{"accuracy":0.8,"macro_f1":0.7}')
    app = create_app(APISettings(experiments_dir=str(tmp_path)))
    with TestClient(app) as client:
        assert client.get("/api/v1/experiments").json()[0]["experiment_id"] == "run_a"
        assert client.get("/api/v1/experiments/run_a").status_code == 200
        assert client.get("/api/v1/experiments/missing").status_code == 404


class _MockPredictor:
    def __init__(self) -> None:
        self.metadata = {
            "architecture": "BaselineCNN",
            "input_size": 224,
            "device": "cpu",
            "checkpoint_path": "/secret/internal/path/best_model.pt",
        }

    def predict(self, image_path: Path) -> dict:
        if image_path.read_bytes().startswith(b"BAD"):
            raise ImageValidationError(f"Image cannot be decoded: {image_path}")
        return {
            "predicted_class": "glioma",
            "predicted_score": 0.7,
            "class_scores": {
                "glioma": 0.7,
                "meningioma": 0.1,
                "notumor": 0.1,
                "pituitary": 0.1,
            },
            "binary_scores": {"tumor": 0.9, "no_tumor": 0.1},
            "metadata": self.metadata,
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }


class _MockGradCAM:
    def generate(self, image_path: Path, *, target_class: str | None = None) -> dict:
        if image_path.read_bytes().startswith(b"BAD"):
            raise ImageValidationError(f"Image cannot be decoded: {image_path}")
        resolved = target_class or "glioma"
        return {
            "target_class": resolved,
            "target_class_index": 0,
            "heatmap": np.zeros((32, 32), dtype=np.float32),
            "overlay": Image.new("RGB", (32, 32), (100, 120, 140)),
            "disclaimer": GRADCAM_DISCLAIMER,
        }


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (48, 48), (100, 120, 140)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_missing_checkpoint_readiness() -> None:
    app = create_app(APISettings(checkpoint_path="/nonexistent/model.pt"))
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        ready_res = client.get("/ready")
        assert ready_res.status_code == 503
        assert ready_res.json()["ready"] is False
        assert "/nonexistent/model.pt" not in ready_res.text

        info_res = client.get("/api/v1/model/info")
        assert info_res.status_code == 200
        assert info_res.json()["available"] is False


def test_predict_explain_and_model_info_with_mock_state() -> None:
    app = create_app(APISettings(cors_origins=("http://localhost:3000",)))
    mock_state = ModelState(predictor=_MockPredictor(), gradcam=_MockGradCAM())
    app.dependency_overrides[get_model_state] = lambda: mock_state

    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200

        info = client.get("/api/v1/model/info").json()
        assert info["available"] is True
        assert "checkpoint_path" not in info["metadata"]

        pred = client.post(
            "/api/v1/predict",
            files={"file": ("mri.png", _png_bytes(), "image/png")},
        )
        assert pred.status_code == 200
        pred_json = pred.json()
        assert pred_json["predicted_class"] == "glioma"
        assert pred_json["binary_scores"]["tumor"] == 0.9
        assert "checkpoint_path" not in pred_json["model_metadata"]

        exp = client.post(
            "/api/v1/explain?target_class=meningioma",
            files={"file": ("mri.png", _png_bytes(), "image/png")},
        )
        assert exp.status_code == 200
        exp_json = exp.json()
        assert exp_json["target_class"] == "meningioma"
        assert exp_json["image_encoding"] == "image/png;base64"
        assert len(exp_json["heatmap_base64"]) > 0
        assert len(exp_json["overlay_base64"]) > 0


def test_upload_validation_size_limit_and_invalid_target_class() -> None:
    app = create_app(APISettings(max_upload_bytes=100))
    mock_state = ModelState(predictor=_MockPredictor(), gradcam=_MockGradCAM())
    app.dependency_overrides[get_model_state] = lambda: mock_state

    with TestClient(app) as client:
        # Invalid image bytes -> 400 without leaking temp path
        bad = client.post(
            "/api/v1/predict",
            files={"file": ("bad.png", b"BAD_IMAGE", "image/png")},
        )
        assert bad.status_code == 400
        assert "tmp" not in bad.json()["detail"].lower()

        # Oversized upload -> 413
        oversized = client.post(
            "/api/v1/predict",
            files={"file": ("big.png", b"x" * 101, "image/png")},
        )
        assert oversized.status_code == 413

        # Invalid target_class -> 400
        bad_target = client.post(
            "/api/v1/explain?target_class=invalid_label",
            files={"file": ("mri.png", b"ok", "image/png")},
        )
        assert bad_target.status_code == 400


def test_model_unavailable_and_cors_headers() -> None:
    app = create_app(APISettings(cors_origins=("http://localhost:3000",)))
    with TestClient(app) as client:
        res_pred = client.post(
            "/api/v1/predict",
            files={"file": ("mri.png", _png_bytes(), "image/png")},
            headers={"Origin": "http://localhost:3000"},
        )
        assert res_pred.status_code == 503
        assert res_pred.headers.get("access-control-allow-origin") == "http://localhost:3000"

        res_exp = client.post(
            "/api/v1/explain",
            files={"file": ("mri.png", _png_bytes(), "image/png")},
        )
        assert res_exp.status_code == 503


def test_unhandled_exception_returns_safe_500() -> None:
    class _BrokenPredictor:
        def predict(self, _image_path: Path) -> dict:
            raise RuntimeError("sensitive internal failure")

    app = create_app(APISettings())
    app.dependency_overrides[get_model_state] = lambda: ModelState(
        predictor=_BrokenPredictor(), gradcam=_MockGradCAM()
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        res = client.post(
            "/api/v1/predict",
            files={"file": ("mri.png", _png_bytes(), "image/png")},
        )
        assert res.status_code == 500
        assert "sensitive internal failure" not in res.text
        assert res.json()["error"] == "internal_server_error"


def test_unexpected_checkpoint_loading_failure_returns_503(monkeypatch) -> None:
    def _boom(*_args, **_kwargs):
        raise RuntimeError("internal torch deserialization error")

    monkeypatch.setattr(
        "neuroscan.api.lifecycle.InferencePredictor.from_checkpoint",
        _boom,
    )
    app = create_app(APISettings(checkpoint_path="/some/model.pt"))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert "internal torch deserialization error" not in ready.text
        assert ready.json()["reason"] == "Unexpected error while loading model."


def test_metadata_allowlist_filters_arbitrary_fields() -> None:
    class _RichMetaPredictor(_MockPredictor):
        def __init__(self) -> None:
            super().__init__()
            self.metadata["internal_host"] = "10.0.0.5"
            self.metadata["secret_note"] = "do-not-leak"

    app = create_app(APISettings())
    app.dependency_overrides[get_model_state] = lambda: ModelState(
        predictor=_RichMetaPredictor(), gradcam=_MockGradCAM()
    )
    with TestClient(app) as client:
        info = client.get("/api/v1/model/info").json()
        assert "internal_host" not in info["metadata"]
        assert "secret_note" not in info["metadata"]
        assert info["metadata"]["architecture"] == "BaselineCNN"

        pred = client.post(
            "/api/v1/predict",
            files={"file": ("mri.png", _png_bytes(), "image/png")},
        ).json()
        assert "internal_host" not in pred["model_metadata"]
        assert "secret_note" not in pred["model_metadata"]


def test_explain_validation_error_and_mime_type_content_check() -> None:
    app = create_app(APISettings())
    app.dependency_overrides[get_model_state] = lambda: ModelState(
        predictor=_MockPredictor(), gradcam=_MockGradCAM()
    )
    with TestClient(app) as client:
        # Invalid image bytes on /explain -> 400
        bad_exp = client.post(
            "/api/v1/explain",
            files={"file": ("bad.png", b"BAD_IMAGE", "image/png")},
        )
        assert bad_exp.status_code == 400

        # Wrong MIME type with valid PNG content -> 200
        ok_wrong_mime = client.post(
            "/api/v1/predict",
            files={"file": ("mri.bin", _png_bytes(), "application/octet-stream")},
        )
        assert ok_wrong_mime.status_code == 200


def test_oversized_chunked_upload_and_gradcam_lock_usage() -> None:
    class _SpyLock:
        def __init__(self) -> None:
            self.acquired = 0

        def __enter__(self) -> None:
            self.acquired += 1

        def __exit__(self, *_args) -> None:
            return None

    spy_lock = _SpyLock()
    app = create_app(APISettings(max_upload_bytes=70_000))
    app.dependency_overrides[get_model_state] = lambda: ModelState(
        predictor=_MockPredictor(),
        gradcam=_MockGradCAM(),
        model_lock=spy_lock,  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        # >64 KiB chunked upload exceeding 70,000 bytes -> 413
        oversized = client.post(
            "/api/v1/predict",
            files={"file": ("big.png", b"a" * 70_001, "image/png")},
        )
        assert oversized.status_code == 413

        # /predict and /explain both acquire model_lock
        pred = client.post(
            "/api/v1/predict",
            files={"file": ("mri.png", _png_bytes(), "image/png")},
        )
        assert pred.status_code == 200
        exp = client.post(
            "/api/v1/explain",
            files={"file": ("mri.png", _png_bytes(), "image/png")},
        )
        assert exp.status_code == 200
        assert spy_lock.acquired == 2


def test_shared_model_lock_prevents_overlap_and_releases_on_exception() -> None:
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    active_count = 0
    max_active = 0
    counter_lock = threading.Lock()

    class _TrackingPredictor(_MockPredictor):
        def predict(self, image_path: Path) -> dict:
            nonlocal active_count, max_active
            with counter_lock:
                active_count += 1
                max_active = max(max_active, active_count)
            time.sleep(0.02)
            with counter_lock:
                active_count -= 1
            return super().predict(image_path)

    class _TrackingGradCAM(_MockGradCAM):
        def generate(self, image_path: Path, *, target_class: str | None = None) -> dict:
            nonlocal active_count, max_active
            with counter_lock:
                active_count += 1
                max_active = max(max_active, active_count)
            try:
                if image_path.read_bytes().startswith(b"BOOM"):
                    raise RuntimeError("boom")
                time.sleep(0.02)
                return super().generate(image_path, target_class=target_class)
            finally:
                with counter_lock:
                    active_count -= 1

    app = create_app(APISettings())

    shared_state = ModelState(
        predictor=_TrackingPredictor(),
        gradcam=_TrackingGradCAM(),
    )

    app.dependency_overrides[get_model_state] = lambda: shared_state

    with TestClient(app, raise_server_exceptions=False) as client:
        def _call_explain() -> int:
            return client.post(
                "/api/v1/explain",
                files={"file": ("mri.png", _png_bytes(), "image/png")},
            ).status_code

        def _call_predict() -> int:
            return client.post(
                "/api/v1/predict",
                files={"file": ("mri.png", _png_bytes(), "image/png")},
            ).status_code

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(_call_explain),
                pool.submit(_call_explain),
                pool.submit(_call_predict),
            ]
            statuses = [f.result() for f in futures]

        assert statuses == [200, 200, 200]
        assert max_active == 1

        # Exception during Grad-CAM must release model_lock for subsequent requests.
        err = client.post(
            "/api/v1/explain",
            files={"file": ("boom.png", b"BOOM", "image/png")},
        )
        assert err.status_code == 500
        assert _call_predict() == 200
