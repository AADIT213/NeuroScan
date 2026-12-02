# NeuroScan — Technical Requirements Document

**Version:** 1.0  
**Status:** Baseline technical specification  
**Architecture style:** Modular monolith with separately deployable frontend and API; offline training workflow

## 1. Technical objectives

- Keep ML training separate from request-time inference.
- Centralize preprocessing so training, evaluation and inference cannot silently diverge.
- Keep model artifacts separate from source code.
- Expose versioned, typed API contracts.
- Make every result traceable to model and preprocessing versions.
- Avoid premature databases, queues, microservices and Kubernetes.

## 2. Proposed technology stack

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | Next.js, React, TypeScript | User interface, navigation and client-side state |
| Styling | Tailwind CSS and accessible component primitives | Design system and responsive layouts |
| Backend/API | FastAPI, Pydantic | Validation, API contracts and orchestration |
| ML | PyTorch, TorchVision | Training, evaluation and inference |
| Image handling | Pillow initially | Safe decoding and raster preprocessing |
| Experiment tracking | MLflow, phase 2 | Parameters, metrics, artifacts and lineage |
| Testing | pytest; frontend tests; Playwright later | Unit, integration and browser workflow tests |
| Quality | Ruff, frontend lint/typecheck | Static quality gates |
| Packaging | Docker, Docker Compose | Reproducible runtime |
| CI/CD | GitHub Actions | Lint, tests, builds and later controlled deployment |
| Persistence | None for MVP | Add PostgreSQL only when a justified persistence use case exists |
| Async work | None initially | Add a worker/queue only if measured latency requires it |

## 3. Logical architecture

```text
Browser
  |
  v
Next.js frontend
  | HTTPS / multipart request
  v
FastAPI API layer
  |-- request/schema validation
  |-- image intake and safety limits
  |-- application services
  v
Inference module
  |-- model registry/metadata loader
  |-- canonical preprocessing
  |-- PyTorch model
  |-- score aggregation
  |-- optional Grad-CAM
  v
Typed response
  |
  v
Result workspace / Knowledge Hub / Report
```

Offline research path:

```text
Canonical manifest
  -> deterministic train/validation datasets
  -> training configuration + seed
  -> model experiment
  -> evaluation on approved split
  -> model artifact + metadata + checksum
  -> model card / experiment record
  -> reviewed inference release
```

## 4. Backend package boundaries

Target backend modules:
- `api/v1`: route definitions and HTTP concerns.
- `core`: settings, logging, exception handling and application lifecycle.
- `schemas`: Pydantic request/response contracts.
- `services`: orchestration for image analysis, reports and knowledge index.
- `ml`: model loading, preprocessing adapter, prediction and explainability.
- `data`: manifest and dataset utilities used by offline research; not imported into request paths unnecessarily.

The current repository is an ML/data foundation. Do not reorganize the existing source tree wholesale just to match a target diagram. Introduce backend and frontend directories as separate, reviewable milestones.

## 5. API contract proposal

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Liveness check; does not imply the ML model is loaded |
| GET | `/ready` | Readiness check; returns 503 if model checkpoint is unavailable |
| GET | `/api/v1/model/info` | Model identity, class order, input shape, and educational disclaimer |
| POST | `/api/v1/predict` | Validated image upload, four-class scores, and derived binary view |
| POST | `/api/v1/explain` | Grad-CAM heatmap and overlay (`image/png;base64`) |
| GET | `/api/v1/metrics` | Published metrics with dataset/split/evaluation metadata |
| GET | `/api/v1/knowledge` | Static knowledge index for MVP |

### Prediction response invariants

- Include a generated request ID.
- Include model name and version.
- Include exactly the canonical four class names.
- Scores must be finite and sum approximately to 1.
- Include derived tumor/no-tumor values computed from class names, not magic indices.
- Include preprocessing version and inference timestamp.
- Include the non-diagnostic disclaimer.
- Do not call raw Softmax values calibrated probabilities.

## 6. Model artifact contract

A model release must include:
- weights file;
- architecture identifier;
- framework/library versions;
- explicit class names and order;
- input dimensions and channel convention;
- normalization constants;
- preprocessing version;
- dataset and split identifiers;
- training seed and configuration;
- evaluation metrics and evaluation date;
- source commit SHA;
- artifact checksum;
- intended use and limitations.

Inference must validate required metadata before accepting an artifact.

## 7. Data and preprocessing requirements

- Manifest-driven loading only; do not infer labels from incidental filesystem order.
- Primary four-class data only in primary training/evaluation.
- Binary dataset remains auxiliary until provenance and label compatibility are established.
- Validation/test transformations are deterministic.
- Augmentation is training-only and should vary across epochs under a reproducible run seed.
- Preserve original data; generated artifacts go outside source data.
- Exact-hash deduplication is not a substitute for near-duplicate or patient-level analysis.
- Keep data and weights out of ordinary Git.

## 8. Security and privacy

- Do not persist uploads by default.
- Enforce upload byte limits, allowed formats, decoded dimensions and request timeouts.
- Use safe temporary storage and cleanup.
- Do not log image bytes, raw filenames or patient metadata.
- Keep secrets outside Git.
- HTTPS for deployed environments.
- DICOM support requires separate metadata/de-identification and threat review.
- The public demo should use consented, non-identifiable demonstration images.

## 9. Observability

Record safe operational facts: request ID, endpoint, duration, outcome category, application version and model version. Do not log image contents or identifying filenames. Health endpoints must not expose secrets, environment variables or internal file paths.

## 10. Testing strategy

- Unit: manifest filters, image validation, preprocessing, score aggregation, model metadata validation.
- Integration: API upload, invalid input, model unavailable, prediction response schema.
- Frontend: component and form states.
- End-to-end: demo image intake through result display.
- Reproducibility: fixed-seed smoke training/evaluation on a tiny synthetic fixture.
- CI: Python lint/tests, frontend lint/typecheck/tests/build, Docker build as those components are introduced.

## 11. CI/CD and environments

- CI runs on pull requests and pushes to main.
- Pin or constrain dependencies and use lockfiles where appropriate.
- Install the package in CI and explicitly smoke-test package imports before tests.
- Add frontend checks only after frontend exists.
- Add Docker build checks after Dockerfiles are introduced.
- Begin with CI, not automatic production deployment.
- Deploy preview/staging only after reproducible local builds and successful CI.
- Gate production deployment and model releases separately.

## 12. Deployment strategy

Candidate topology: Next.js frontend on a suitable frontend host; FastAPI/PyTorch backend on a Docker-capable host. Provider selection remains open pending RAM, cold-start, storage, bandwidth, timeout, build-size and quota measurements. AWS may be a separate learning/deployment milestone. Maintain a local Docker fallback.

## 13. Technical decisions still open

- Dataset licensing and redistribution rights.
- Near-duplicate/perceptual hash audit method.
- Training augmentation policy and epoch-varying deterministic seeding.
- Baseline CNN architecture and model selection protocol.
- Model artifact storage/versioning.
- Cloud provider and cost envelope.
- Whether report generation is server-side or client-side.
- Whether history is needed at all for MVP.
