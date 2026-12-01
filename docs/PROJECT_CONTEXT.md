# NeuroScan — Initial Project Context

**Status:** Repository bootstrap / dataset-audit milestone  
**Version:** 0.1.0  
**Purpose:** A concise context file for contributors and AI-assisted IDEs.

## Product direction

NeuroScan is intended to become an educational brain MRI analysis and learning
workspace, not merely a four-class classifier with an upload form. Proposed
modules include:

1. MRI image intake, validation and viewing.
2. Four-class model inference.
3. A binary tumor/no-tumor view derived from the four-class output.
4. Grad-CAM visualization with explicit limitations.
5. Uncertainty and input-quality communication.
6. Curated educational knowledge pages with traceable sources.
7. Model cards, experiment comparisons and reproducibility metadata.
8. Educational analysis reports and operational health information.

These are proposed capabilities, not implemented or clinically validated
features. Build incrementally and require evidence and tests for each feature.

## Original project findings

The original academic repository used PyTorch/TorchVision, a MobileNetV2
four-class model, a separate custom binary CNN, three notebooks, a Streamlit
application and Grad-CAM utilities.

The uploaded source archive was inspected. Recorded observations:

- Four-class dataset: 5,600 training images and 1,600 testing images.
- Four classes: `glioma`, `meningioma`, `notumor`, `pituitary`.
- Separate binary dataset: 155 `yes` and 98 `no` images.
- Basic Pillow decoding succeeded for all 7,453 image files.
- Exact-byte hash audit found 222 duplicate groups and 269 duplicate copies
  beyond the first file.
- No exact-hash duplicates were observed crossing the four-class train/test
  split in that audit.
- The old binary loader used a case-sensitive extension check; the audit
  observed 253 binary images while the notebook loader reported 179.
- The old demo's tumor probability aggregation used the wrong class indices.
  Given the recorded class order, tumor = glioma + meningioma + pituitary;
  no-tumor = notumor.
- The archived binary evaluation contained only 28 test samples.
- The old Streamlit application mixed UI, model definition, model loading,
  preprocessing and inference.

These findings are historical audit observations. Reproduce and verify them
before using them as final dataset or model claims.

## Initial ML direction

Provisional primary task: four-class classification:

- `glioma`
- `meningioma`
- `notumor`
- `pituitary`

Derived binary view:

- `P(tumor) = P(glioma) + P(meningioma) + P(pituitary)`
- `P(no_tumor) = P(notumor)`

Use explicit class-name mappings; do not rely on unexplained magic indices.
Do not claim the resulting score is clinically calibrated.

## Provisional technology direction

- Frontend: Next.js, React, TypeScript.
- Backend: FastAPI and Pydantic.
- ML: PyTorch/TorchVision.
- Packaging: Docker.
- CI: GitHub Actions.
- Tests: pytest plus frontend tests when the frontend is introduced.

These choices are proposals, not all installed dependencies. Avoid premature
microservices, databases, queues and Kubernetes.

## Safety and privacy

NeuroScan is an educational research prototype, not a medical device and not
for diagnosis or treatment decisions. Do not recommend clinical action.
Do not commit patient data, identifiable images, datasets, model weights,
credentials or `.env` files. Default to not retaining uploaded images.

## Current milestone

Implement a reproducible, read-only dataset audit. It should report image
counts, class counts, extensions, sizes, dimensions, color modes, unreadable
files, exact duplicates and duplicate groups spanning split directories.

## Decisions still open

- Verify dataset licence, attribution and redistribution terms.
- Investigate near-duplicates and possible patient/source leakage.
- Confirm dataset provenance and whether the provided test split is suitable.
- Reproduce original model metrics before making performance claims.
- Select cloud hosting only after measuring model RAM, latency and image size.
- Decide whether DICOM support, persistent history and database storage are
  justified in later phases.
