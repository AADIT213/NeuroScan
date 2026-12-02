# NeuroScan

An educational brain MRI analysis and learning platform. NeuroScan is intended
to demonstrate reproducible machine-learning experimentation, image intake,
model inference, explainability and responsible software delivery.

> **Safety notice:** NeuroScan is an educational research prototype, not a
> medical device. It does not diagnose disease and must not be used to make
> patient-care or treatment decisions. Model outputs and visual explanations
> are experimental and are not clinical evidence.

## Repository status

The local FastAPI + Next.js application supports transient end-to-end analysis
using the selected partial-fine-tuned ResNet18 checkpoint,
`artifacts/experiments/resnet18_partial_ft_v1_20261202/best_model.pt`. It was
selected on validation performance (97.70% accuracy, macro F1 0.9774) and then
evaluated once on the 1,584-image held-out test set (94.89% accuracy, macro F1
0.9473). These are research measurements, not clinical validation.

## Experiment Lab

The initial transfer-learning candidate is `resnet18_frozen_v1_20261202`. It
uses ImageNet pretrained ResNet18 weights, a frozen feature extractor, the
canonical 4,344/1,085 train/validation split, and five CPU epochs. Its best
validation accuracy was 88.76% and macro F1 was 0.8878; meningioma
precision/recall/F1 were 0.8346/0.7653/0.7985. The BaselineCNN reference and
its artifacts were preserved. The held-out test set is not used for candidate
selection. Results are not calibrated probabilities or clinical evidence.

Phase 7B added two independent candidates on the same validation split:

- Partial fine-tuning (`resnet18_partial_ft_v1_20261202`): 97.70% accuracy,
  macro F1 0.9774, meningioma recall 0.9747, duration 21.0 minutes.
- Full fine-tuning (`resnet18_full_ft_v1_20261202`): 94.75% accuracy, macro F1
  0.9482, meningioma recall 0.9025, duration 29.6 minutes.

These are validation results and are not directly comparable to held-out test
metrics. The partial candidate was strongest on the validation criteria. Its
final held-out test result was measured only after selection and was not used to
tune weights or select an epoch. The baseline test result (83.02% accuracy,
macro F1 0.8270) remains preserved as a separate evaluation. No claim of
generalisation or clinical performance is made; patient-level independence has
not been established.

Launch and compare experiments with:

```bash
python scripts/train_baseline.py --config configs/training_resnet18_frozen.json --experiment-id resnet18_frozen_v1_20261202 --device cpu
python scripts/compare_experiments.py
python scripts/evaluate_checkpoint.py --checkpoint artifacts/experiments/resnet18_partial_ft_v1_20261202/best_model.pt --output artifacts/experiments/resnet18_partial_ft_v1_20261202/test_metrics.json --device cpu
```

## Run the application locally

Copy `.env.example` to `.env` and set `NEUROSCAN_CHECKPOINT_PATH` to the
selected checkpoint. The `.env` file is ignored by Git. Then run:

```bash
uvicorn neuroscan.api.app:create_app --factory --reload
cd frontend
npm install
npm run dev
```

The frontend uses `NEXT_PUBLIC_API_BASE_URL` (default `http://localhost:8000`).
Uploads are validated and sent transiently. Session history stores only result
metadata in application memory; it does not store MRI images or base64 image
content in browser storage or a database. Reports download as self-contained
HTML that can be printed or saved as PDF.

## Initial layout

```text
.
├── docs/                 # Project context and engineering decisions
├── scripts/              # Developer-facing command-line scripts
├── src/neuroscan/        # Reusable Python package (added incrementally)
├── tests/                # Automated tests
├── .github/workflows/    # Continuous integration
├── pyproject.toml        # Python project and tool configuration
└── .gitignore
```

## Dataset handling

Datasets are **not** stored in Git. Place local data under `data/` (ignored by
Git). For the initial audit, point the script at the directory containing the
dataset folders.

Expected layout (the script also supports nested dataset folders):

```text
data/
└── raw/
    ├── Multilabel_classification_dataset/
    │   ├── Training/
    │   │   ├── glioma/
    │   │   ├── meningioma/
    │   │   ├── notumor/
    │   │   └── pituitary/
    │   └── Testing/
    │       ├── glioma/
    │       ├── meningioma/
    │       ├── notumor/
    │       └── pituitary/
    └── Navoneel_binary_classification_dataset/
        ├── yes/
        └── no/
```

Do not upload patient-identifiable images. Verify dataset provenance, licence,
attribution and permitted use before redistributing data or publishing sample
images.

## Local setup

Python 3.11 or 3.12 is recommended for the initial tooling.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Run the dataset audit

```bash
python scripts/audit_dataset.py --dataset-root data/raw --output-dir reports/dataset-audit
```

The script writes:
- `audit_summary.json` — machine-readable dataset summary.
- `images.csv` — per-image metadata and exact file hash.
- `duplicate_groups.csv` — exact duplicate groups.

The audit is read-only: it does not modify, move, rename or delete dataset files.
Generated reports are ignored by Git by default. Review them locally before
deciding whether any derived, non-sensitive summary should be committed.

## Run checks

```bash
pytest
ruff check .
```

## Development principles

- Keep training code separate from request-time inference.
- Centralize preprocessing and class mapping.
- Never infer class indices from folder ordering without recording the mapping.
- Do not commit datasets, model weights, secrets or user-uploaded medical images.
- Add tests with meaningful functionality.
- Treat raw Softmax scores as model scores, not calibrated clinical probabilities.
- Make every output clearly non-diagnostic.

## Project documents

See `docs/PROJECT_CONTEXT.md` for the initial product direction, verified audit
findings and decisions still requiring validation. The detailed master blueprint
is maintained separately as a project handover document.
