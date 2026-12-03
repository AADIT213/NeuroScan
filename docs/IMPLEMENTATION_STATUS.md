# NeuroScan Implementation Status

## Implemented

### Machine learning
- Four-class classification pipeline.
- BaselineCNN and ResNet18 model support.
- Manifest-driven dataset loading and deterministic train/validation splitting.
- Separate held-out test evaluation.
- Image preprocessing and training-only augmentation.
- Checkpoint loading from saved model configuration.
- Prediction with four-class Softmax scores and derived binary score aggregates.
- Grad-CAM heatmap and overlay generation for ResNet layer3 and layer4.
- Experiment metadata, training history, metrics and visual artefacts.

### Backend
- FastAPI application factory.
- Startup model lifecycle and shared model state.
- Health and readiness endpoints.
- Model information endpoint.
- Prediction and explainability endpoints.
- Experiment listing, comparison, detail and artifact endpoints.
- Bounded streaming uploads and temporary-file cleanup.
- Public metadata allowlist and CORS configuration.

### Frontend
- Next.js App Router application.
- Dashboard, MRI Analysis, Prediction Results, Explainability, History & Analytics, and Experiment Lab routes.
- API readiness/unavailable state.
- Static illustrative MRI card on the landing page.
- Prediction and Grad-CAM workflows wired to the backend endpoints.
- In-memory browser session handling for uploaded images; no persistent browser storage is documented.
- No authentication or user accounts.

## Production model

- Retained checkpoint: `artifacts/experiments/resnet18_partial_ft_v1_20261202/best_model.pt`
- Architecture: ResNet18
- Selected epoch: 4
- Held-out accuracy: 94.89%
- Held-out macro F1: 94.73%
- Test samples: 1,584

Checkpoint selection uses validation glioma recall and macro F1 with weights 0.60 and 0.40 respectively.

## Known limitations

- Educational/research prototype only; not for clinical use.
- Raw Softmax scores are not calibrated probabilities.
- Derived binary scores are not clinical risk estimates.
- Grad-CAM is not proof of causal reasoning or reliable tumour localisation.
- Patient-level independence has not been established.
- External clinical validation has not been established.
- The landing-page demonstration card is illustrative, not a live prediction.

## Final release checklist

- [ ] Confirm root `README.md` is restored/updated and not accidentally deleted.
- [ ] Confirm `.gitignore` excludes `.venv/`, `node_modules/`, Python caches, `.env` files, temporary reports and local datasets where appropriate.
- [ ] Decide how to distribute the approximately 112 MB production checkpoint (Git LFS, GitHub Release asset, or external download).
- [ ] Confirm no private dataset images or credentials are staged.
- [ ] Run Python tests.
- [ ] Run frontend lint, type-check, tests and production build.
- [ ] Start backend with the production checkpoint and verify `/health`, `/ready`, `/api/v1/model/info`.
- [ ] Run one prediction and one Grad-CAM request with a permitted test image.
- [ ] Verify frontend-to-backend integration.
- [ ] Review `git status` and staged diff before committing.
- [ ] Commit and push only after explicit review and authorisation.
