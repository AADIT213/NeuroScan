# NeuroScan

An educational brain MRI analysis and learning platform. NeuroScan is intended
to demonstrate reproducible machine-learning experimentation, image intake,
model inference, explainability and responsible software delivery.

> **Safety notice:** NeuroScan is an educational research prototype, not a
> medical device. It does not diagnose disease and must not be used to make
> patient-care or treatment decisions. Model outputs and visual explanations
> are experimental and are not clinical evidence.

## Repository status

This repository is being initialized. The first engineering milestone is a
reproducible audit of the locally supplied MRI datasets. Model training,
inference APIs, frontend features and cloud deployment are not yet implemented.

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
