# NeuroScan — Implementation Status

**Last reconciled:** 2 December 2026  
**Source of truth:** repository commits, local test outputs shared by the owner, and GitHub Actions screenshot evidence. Reconfirm after each milestone.

## Completed

- [x] Fresh NeuroScan repository initialized.
- [x] Python package and project configuration established.
- [x] Dataset audit and integrity-analysis scripts added.
- [x] Canonical manifest builder added.
- [x] Image validation and preprocessing modules added.
- [x] Manifest-driven PyTorch dataset and DataLoader added.
- [x] Unit tests added for audit, manifest, validation, preprocessing and loading.
- [x] Ruff checks passed locally in the latest shared terminal output.
- [x] Four-class `BaselineCNN` architecture (`src/neuroscan/ml/models/cnn.py`) implemented and tested.
- [x] Reproducible training engine, checkpointing, and experiment artifact writers (`src/neuroscan/ml/training/`) implemented.
- [x] Standalone evaluation metrics and held-out test CLI (`src/neuroscan/ml/evaluation/`, `scripts/train_baseline.py`, `scripts/evaluate_checkpoint.py`) implemented.
- [x] Inference module and derived binary score aggregation (`src/neuroscan/ml/inference/`) implemented.
- [x] Grad-CAM explainability module (`src/neuroscan/ml/explainability/gradcam.py`) implemented.
- [x] FastAPI backend (`src/neuroscan/api/`: `/health`, `/ready`, `/api/v1/model/info`, `/api/v1/predict`, `/api/v1/explain`) with environment-configured checkpoint loading, bounded chunked upload streaming, `run_in_threadpool` execution, shared `model_lock` concurrency protection, metadata allowlist, and CORS implemented.
- [x] Baseline experiment `baseline_v1_20261202` trained for 10 epochs on CPU; validation accuracy 90.14% / macro F1 0.9032 and held-out test accuracy 83.02% / macro F1 0.8270.
- [x] Next.js analysis, results, explainability, transient multi-scan session history, filtering/sorting/comparison, analytics, and downloadable actual-result reports implemented.
- [x] Phase 6 committed as `f2f6635` (`feat(app): complete NeuroScan end-to-end workflow`).
- [x] ResNet18 transfer learning, checkpoint reconstruction, and architecture-aware Grad-CAM implemented.
- [x] Configurable optimizer, scheduler, augmentation, class weights, and early stopping added with baseline defaults preserved.
- [x] Initial frozen ResNet18 experiment `resnet18_frozen_v1_20261202`: validation accuracy 88.76%, macro F1 0.8878; meningioma precision 0.8346, recall 0.7653, F1 0.7985.
- [x] Read-only experiment registry/comparison API and frontend Experiment Lab implemented.
- [x] Phase 7B partial fine-tuning completed: 97.70% validation accuracy, 0.9774 macro F1, and 0.9747 meningioma recall.
- [x] Phase 7B full fine-tuning completed: 94.75% validation accuracy, 0.9482 macro F1, and 0.9025 meningioma recall.
- [x] Final validation-selected partial-fine-tuned ResNet18 evaluation completed once on the 1,584-image held-out test split: 94.89% accuracy, 0.9473 macro F1. Meningioma precision/recall/F1 were 0.8806/0.9824/0.9287. The test result was not used for model selection or tuning.
- [x] Default local application checkpoint configured through `NEUROSCAN_CHECKPOINT_PATH` as `resnet18_partial_ft_v1_20261202/best_model.pt`; BaselineCNN checkpoints remain supported when explicitly configured.
- [x] Experiment comparison now exposes duration and trainable/total parameter counts.
- [x] 58 local tests passed in the latest verification run.
- [x] GitHub package discovery/import CI repair committed as `ca188c5`; repository screenshot showed a green check.
- [x] Epoch-aware deterministic augmentation seeding (`set_epoch`) implemented and tested.
- [x] Stratified 80/20 train/validation split utility and `reports/canonical-manifest/train_val_split.json` generated without touching the held-out test set.
- [x] Specification documents (`PRD.md`, `TRD.md`, `ARCHITECTURE.md`, `DATASET_CARD.md`, `MODEL_CARD_TEMPLATE.md`, `decisions/`) integrated into `docs/`.

## In progress / not yet accepted

- [ ] Confirm CI green status for the exact current main commit after Phase 1 changes.
- [ ] Verify dataset source/license and attribution.
- [ ] Run perceptual near-duplicate analysis.

## Not implemented yet

- [x] CNN baseline architecture and training engine.
- [ ] Reproduction of archived MobileNetV2 baseline.
- [ ] Augmentation/class-weight follow-up experiment, if justified by a separate controlled hypothesis.
- [x] Model evaluation report and model card populated with reproduced metrics.
- [x] Inference module and FastAPI backend.
- [x] Next.js frontend.
- [x] Grad-CAM integration in the new application.
- [ ] Knowledge Hub content.
- [x] Session report export (HTML printable to PDF).
- [ ] Docker Compose and container build checks.
- [ ] Cloud deployment and cost/resource benchmark.

## Dataset decisions

- Primary: four-class multiclass dataset.
- Auxiliary: binary dataset excluded from primary training/evaluation.
- Binary presentation: derive from four-class scores using explicit class names.
- Patient-level independence and near-duplicate leakage remain unresolved.

## Next implementation milestone

No further tuning is planned for the selected candidate. Any future candidate must use a new experiment and validation-based selection; the held-out test set must not be reused for tuning. Patient-level independence is not established, so results remain educational/research measurements.
