# NeuroScan — Architecture Overview

**Version:** 1.0  
**Status:** Proposed target architecture; current implementation status is recorded separately.

## 1. Architecture direction

NeuroScan uses a modular monolith approach. The frontend, API and offline ML workflow have clear boundaries, but the project does not begin with microservices, a database, Redis, message queues or Kubernetes.

## 2. System context

```mermaid
flowchart LR
    U[Educational user / developer] --> FE[Next.js web application]
    FE --> API[FastAPI versioned API]
    API --> IN[Image intake and validation]
    IN --> PRE[Canonical preprocessing]
    PRE --> INF[PyTorch inference module]
    INF --> OUT[Typed prediction result]
    OUT --> FE
    FE --> KH[Curated Knowledge Hub]
    DEV[ML developer] --> TRAIN[Offline training and evaluation]
    TRAIN --> ART[Versioned model artifact + metadata]
    ART --> INF
    CI[GitHub Actions] --> QA[Lint, tests and build checks]
```

## 3. Runtime boundaries

### Frontend
Owns navigation, upload interaction, progress/error states, result visualization and knowledge presentation. It must not load PyTorch or reimplement image preprocessing.

### API (`src/neuroscan/api/`)
Owns HTTP validation, bounded chunked upload streaming (`_streamed_upload_file`, 64 KiB chunks, `NEUROSCAN_MAX_UPLOAD_BYTES`) into transient temp files (always deleted after use), `run_in_threadpool` execution for synchronous PyTorch inference/Grad-CAM, `threading.Lock` (`model_lock`) serializing shared `InferencePredictor` and `GradCAM` model execution for correctness (while upload streaming and independent API work remain concurrent), explicit public metadata allowlist (`SAFE_METADATA_FIELDS`), Pydantic contracts (`schemas.py`), lifespan model loading (`lifecycle.py`), CORS (`NEUROSCAN_CORS_ORIGINS`), and safe error responses with server-side logging. Exposes `GET /health`, `GET /ready`, `GET /api/v1/model/info`, `POST /api/v1/predict`, and `POST /api/v1/explain`.

### ML/inference (`src/neuroscan/ml/inference/`)
Owns safe checkpoint loading (`InferencePredictor.from_checkpoint`), `model_config` and `model_state_dict` metadata validation, deterministic evaluation preprocessing (`ImagePreprocessor(..., training=False)`), four-class `BaselineCNN` inference under `model.eval()` and `torch.inference_mode()`, derived binary score aggregation (`derive_binary_scores`: `tumor = glioma + meningioma + pituitary`, `no_tumor = notumor`), and educational disclaimers.

### Explainability (`src/neuroscan/ml/explainability/`)
Owns `GradCAM`, which attaches forward and backward hooks to the final convolutional layer of `BaselineCNN` (`features[-1][0]`), computes class-specific normalized heatmaps (safely returning zeros on zero gradients/activations), resizes to original image dimensions, and generates an RGB overlay. Hooks are always removed after each call. Grad-CAM is a visualization of model attention, not proof of pathology.

### Offline research
Owns training, validation, evaluation, experiment records, model cards and artifact creation. It must not be imported as a side effect of starting the API.

### Knowledge content
Owns curated educational material and references. It must not infer medical facts from model predictions.

## 4. Prediction data flow

1. Browser submits a supported image.
2. API applies byte/type limits and decode validation.
3. Preprocessing applies the versioned RGB/size/normalization contract.
4. Inference loads the approved model artifact and verifies metadata.
5. Model produces four logits.
6. Softmax produces four model scores.
7. Binary view is derived using named classes.
8. Optional Grad-CAM is generated separately.
9. API returns a typed response with request/model/preprocessing metadata and safety wording.
10. Frontend displays scores and caveats together.

## 5. Data and model lineage

Every experiment records dataset manifest identity, split policy, class order, preprocessing configuration, seed, model architecture, library versions, metrics, source commit and artifact checksum. Model releases are not silently overwritten.

## 6. Proposed repository evolution

The repository currently contains the initial Python package, scripts, tests, configs and docs. Evolve toward this structure gradually:

```text
NeuroScan/
├── src/neuroscan/
│   ├── data/
│   ├── ml/
│   │   ├── models/
│   │   ├── training/
│   │   ├── evaluation/
│   │   └── inference/
│   ├── api/
│   └── core/
├── frontend/
├── configs/
├── scripts/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── docs/
│   ├── decisions/
│   ├── PRD.md
│   ├── TRD.md
│   ├── ARCHITECTURE.md
│   ├── DATASET_CARD.md
│   └── MODEL_CARD_TEMPLATE.md
├── .github/workflows/
├── docker-compose.yml
└── pyproject.toml
```

Do not create empty folders for every future feature. Add a package when its first real implementation is ready.

## 7. Security boundaries

Uploaded images are transient by default. No patient history, DICOM metadata or personal identifiers are persisted in MVP. Logs carry request IDs and operational metadata only. Secrets are environment-provided. Model outputs are educational and non-diagnostic.
