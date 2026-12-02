# NeuroScan — Phase 7C Handoff

**Date:** 2 December 2026  
**Selected Model:** ResNet18 partial fine-tuning (`resnet18_partial_ft_v1_20261202`)

## 1. Completion Status

- **Selected model & artifacts verified:**
  - `artifacts/experiments/resnet18_partial_ft_v1_20261202/best_model.pt`
  - `artifacts/experiments/resnet18_partial_ft_v1_20261202/model_card.md`
  - `artifacts/experiments/resnet18_partial_ft_v1_20261202/test_model_card.md`
  - `artifacts/experiments/resnet18_partial_ft_v1_20261202/test_metrics.json`
  - `artifacts/experiments/resnet18_partial_ft_v1_20261202/test_classification_report.md`
  - `artifacts/experiments/resnet18_partial_ft_v1_20261202/test_confusion_matrix.svg`
  - `docs/FINAL_MODEL_COMPARISON.md`
- **Verified metrics:**
  - Validation accuracy: `97.70%`
  - Held-out test accuracy: `94.89%` (`1,584` images)
  - Held-out test macro F1: `0.9473`
- **Configuration:** `.env.example` points `NEUROSCAN_CHECKPOINT_PATH` to `artifacts/experiments/resnet18_partial_ft_v1_20261202/best_model.pt`.
- **Browser workflow check:** FastAPI backend (`127.0.0.1:8000`) and Next.js frontend (`localhost:3000`) were started; the browser subagent opened `http://localhost:3000` and was stopped by user takeover before completing the full end-to-end click-through.

## 2. Remaining Work

- Complete manual or automated end-to-end browser verification of Analysis/upload, Prediction results, Grad-CAM explainability, and History/report on `http://localhost:3000`.
- Push the finalized commit to `origin/main` when ready.
- Address open governance items (dataset source/license verification and perceptual near-duplicate analysis).
