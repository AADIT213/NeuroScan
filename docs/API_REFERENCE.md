# NeuroScan API Reference

Base URL for local development: `http://127.0.0.1:8000`

FastAPI interactive documentation is available at `/docs` while the service is running.

## Operational endpoints

### `GET /health`

Liveness endpoint. A successful response means the API process is responding; it does not guarantee that the model is loaded.

### `GET /ready`

Readiness endpoint. Returns `ready=true` when the inference predictor is loaded. Returns HTTP 503 when the model is unavailable.

## Model endpoint

### `GET /api/v1/model/info`

Returns model availability, architecture, class order, input dimensions, allowlisted metadata, preprocessing version, and educational disclaimer.

Class order:
1. `glioma`
2. `meningioma`
3. `notumor`
4. `pituitary`

## Inference endpoint

### `POST /api/v1/predict`

Content type: `multipart/form-data`

Form field:
- `file`: image upload

Response fields include:
- `request_id`
- `predicted_class`
- `predicted_score`
- `class_scores`
- `binary_scores`
- `model_metadata`
- `disclaimer`

The score fields are model outputs. They are not calibrated probabilities or clinical risk estimates.

## Explainability endpoint

### `POST /api/v1/explain`

Content type: `multipart/form-data`

Form field:
- `file`: image upload

Optional query parameters:
- `target_class`: one of the four supported labels.
- `target_layer`: `layer3` or `layer4`; defaults to `layer4`.

Response fields include target class and index, selected layer, Base64 PNG heatmap, Base64 PNG overlay, and disclaimer.

Grad-CAM is an exploratory visualisation, not a clinically validated localisation method.

## Experiment endpoints

- `GET /api/v1/experiments`
- `GET /api/v1/experiments/compare`
- `GET /api/v1/experiments/{experiment_id}`
- `GET /api/v1/experiments/{experiment_id}/artifacts/{artifact_path}`

The artifact route restricts paths to the requested experiment directory and rejects path traversal.

## Upload and CORS configuration

Environment variables:

| Variable | Default / meaning |
|---|---|
| `NEUROSCAN_CHECKPOINT_PATH` | No checkpoint unless configured |
| `NEUROSCAN_DEVICE` | Automatic/default device selection unless configured |
| `NEUROSCAN_MAX_UPLOAD_BYTES` | 10 MiB |
| `NEUROSCAN_CORS_ORIGINS` | `http://localhost:3000` |
| `NEUROSCAN_EXPERIMENTS_DIR` | `artifacts/experiments` |

Uploads are streamed in bounded chunks to a temporary file and deleted after processing. Empty and oversized uploads are rejected.
