# NeuroScan — Product Requirements Document

**Version:** 1.0  
**Status:** Baseline specification; implementation is incremental  
**Product:** NeuroScan  
**Repository:** https://github.com/AADIT213/NeuroScan

## 1. Product summary

NeuroScan is an educational brain-MRI analysis and learning platform. It demonstrates an end-to-end machine-learning product workflow through a polished web application: structured image intake, image validation, four-class model inference, derived binary score presentation, explainability, uncertainty communication, curated educational knowledge, experiment traceability and operational health.

NeuroScan is an educational/research prototype. It is not a medical device, does not diagnose, and must not be used for treatment, triage or patient-care decisions.

## 2. Product goals

1. Turn the original academic MRI classification work into a maintainable full-stack application.
2. Demonstrate responsible ML engineering, including reproducible data handling, evaluation, model metadata and explainability limitations.
3. Provide multiple coherent user-facing capabilities rather than a single classifier form.
4. Make the system understandable to students, educators, ML engineers and software engineering interviewers.
5. Keep the architecture modular so features can be delivered over time without premature microservices or infrastructure.
6. Deploy only after resource, security, cost and reliability constraints are measured.

## 3. Non-goals and explicit exclusions

The initial product will not:
- diagnose a person or recommend treatment, urgency, biopsy or other medical action;
- claim clinical validity, clinical-grade accuracy or medical-device compliance;
- store patient records or identifiable medical data;
- offer DICOM ingestion before a separate privacy/security design;
- claim tumor segmentation;
- treat raw Softmax outputs as calibrated probabilities;
- claim Grad-CAM proves pathology or provides causal explanations;
- promise permanent free cloud hosting.

## 4. Target users

- Students and educators learning medical-imaging ML concepts.
- ML engineers reviewing model behaviour, evaluation and experiment history.
- Developers demonstrating a complete ML-enabled software product.
- General educational users exploring a clearly labelled research demonstration.

## 5. Core user journeys

### 5.1 Explore
A visitor opens the overview, understands the platform's capabilities and limitations, and navigates to educational content.

### 5.2 Analyze a demonstration image
A user selects a consented demonstration image, sees file validation and preview, initiates analysis, and receives a traceable educational model result.

### 5.3 Understand the result
The user reviews named four-class scores, derived binary scores, model/preprocessing versions, input warnings and an optional Grad-CAM visualization with clear limitations.

### 5.4 Learn
The user opens a linked knowledge article explaining MRI image basics, class labels, evaluation metrics, preprocessing or explainability. Articles carry traceable sources and review metadata.

### 5.5 Export
The user downloads an educational report containing the image/case identifier, model metadata, scores, timestamp, relevant explanation visual and non-diagnostic caveat.

### 5.6 Research and maintain
A developer reviews model cards, experiment metadata, published metrics, service health and software version.

## 6. Functional requirements

| ID | Requirement | Acceptance condition | Priority |
|---|---|---|---|
| FR-01 | Image intake | Accept supported raster formats; reject unsupported, oversized and corrupted files with safe messages | MVP |
| FR-02 | Image validation | Check decode, dimensions, channels and configured limits | MVP |
| FR-03 | Deterministic preprocessing | Inference preprocessing is versioned and consistent with evaluation | MVP |
| FR-04 | Four-class inference | Return exactly four named scores in the declared class order; values finite and sum approximately to one | MVP |
| FR-05 | Derived binary view | Tumor score sums glioma, meningioma and pituitary; no-tumor maps to notumor | MVP |
| FR-06 | Traceability | Return model name/version, preprocessing version, application version and inference timestamp | MVP |
| FR-07 | Explainability | Generate Grad-CAM where supported; label it as a model visualization, not evidence of pathology | MVP |
| FR-08 | Quality/uncertainty communication | Show input warnings and avoid calling raw Softmax calibrated confidence; abstention only after validation | MVP |
| FR-09 | Knowledge hub | Provide curated articles with source, author/reviewer and last-reviewed date | MVP |
| FR-10 | Educational report | Export result, model metadata, timestamp and non-diagnostic caveat | MVP/later |
| FR-11 | Model card | Publish intended use, data description, method, metrics, limitations and version | MVP |
| FR-12 | Operational health | Expose safe liveness/readiness and model availability information | MVP |
| FR-13 | Experiment tracking | Record parameters, seeds, dataset/split identity, metrics and artifact references | Research phase |
| FR-14 | Case history | Optional local/demo history with explicit retention controls; no patient information by default | Later |
| FR-15 | DICOM workflow | Only after dedicated metadata, de-identification, security and privacy design | Future |

## 7. Non-functional requirements

- Maintainable module boundaries and typed interfaces.
- Reproducible training and inference configuration.
- Upload size limits, decode checks, timeouts and safe temporary-file handling.
- Responsive, accessible interface with keyboard navigation and semantic components.
- Unit, integration and end-to-end tests for critical workflows.
- Containerized local development.
- CI on pushes and pull requests; deploy only after successful quality gates.
- Secrets in environment configuration, never in Git.
- No image bytes or potentially identifying filenames in logs.
- No persistent image retention by default.
- Traceability from prediction to model, preprocessing and source commit.

## 8. MVP boundary

The MVP should deliver a complete, coherent demonstration path:
1. Overview and safety information.
2. Image intake and validation.
3. Four-class model inference with derived binary view.
4. Result workspace with model/preprocessing metadata.
5. Basic Grad-CAM and limitations panel.
6. Curated knowledge pages.
7. Operational health and a tested local deployment.

Experiment dashboards, persistent history, user accounts, DICOM and segmentation are later extensions.

## 9. Product success criteria

- A fresh clone can be installed and tested using documented commands.
- A demonstration image completes the full intake-to-result journey.
- The API returns schema-valid, named outputs and traceability metadata.
- Invalid images fail safely.
- Results and reports visibly communicate educational/non-diagnostic status.
- Every published metric identifies its dataset, split, date and evaluation method.
- The system can be run locally using documented container or development commands.
- CI checks pass on the main implementation branch.

## 10. Safety and content governance

All analysis views and exports must state that outputs are experimental educational model results, not diagnoses. Knowledge content must distinguish general education from model-specific evidence and cite reputable sources. No treatment or care recommendations may be generated from model outputs.
