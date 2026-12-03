# NeuroScan

**An end-to-end educational brain MRI classification and explainability platform.**

NeuroScan is a research-oriented application demonstrating deep learning, reproducible machine-learning experimentation, MRI image analysis, model inference, and visual explainability.

Built using **PyTorch, FastAPI, and Next.js**, the platform combines a ResNet18-based four-class MRI classifier with Grad-CAM visualizations and an interactive research dashboard.

> **Research and safety notice:** NeuroScan is an educational research prototype, not a medical device. It does not diagnose disease and must not be used for patient-care or treatment decisions. Model outputs and visual explanations are experimental and are not clinical evidence.

---

## 1. Project Overview

NeuroScan supports an end-to-end workflow:

- Upload a brain MRI image.
- Perform four-class classification.
- Review predicted classes and model scores.
- Generate Grad-CAM visualizations.
- Explore experiment metadata and model evaluation.
- Review previous analysis results within the current application session.

### Supported classification classes

| Class index | Classification |
|---|---|
| 0 | Glioma |
| 1 | Meningioma |
| 2 | No Tumor |
| 3 | Pituitary |

## 2. Selected Model and Evaluation

The selected production model is a partially fine-tuned **ResNet18** architecture.

Checkpoint:

`artifacts/experiments/resnet18_partial_ft_v1_20261202/best_model.pt`

The model was selected using validation performance and subsequently evaluated on a held-out test set.

### Held-out test performance

| Metric | Result |
|---|---:|
| Accuracy | 94.89% |
| Macro Precision | 95.25% |
| Macro Recall | 94.77% |
| Macro F1-score | 94.73% |

**Dataset split:**

- Training: 4,344 images
- Validation: 1,085 images
- Held-out testing: 1,584 images

The held-out test set was not used for model selection or epoch tuning.

These results represent measurements on the available dataset, not clinical validation or guaranteed generalization. Patient-level independence has not been established.

### Experiment comparison

Two ResNet18 fine-tuning candidates were evaluated using the same validation split.

| Experiment | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|
| Partial fine-tuning | 97.70% | 0.9774 |
| Full fine-tuning | 94.75% | 0.9482 |

The partial fine-tuning candidate was selected based on the validation selection criteria. Its final held-out test evaluation was performed after selection.

The BaselineCNN reference and its evaluation artifacts were preserved separately.

Model scores are not calibrated probabilities or clinical risk estimates.

## 3. Technology Stack

**Machine Learning**
- Python
- PyTorch
- Torchvision
- Scikit-learn
- ResNet18
- Grad-CAM

**Backend**
- FastAPI
- Uvicorn
- Pydantic

**Frontend**
- Next.js
- React
- TypeScript
- Tailwind CSS

**Testing and Code Quality**
- Pytest
- Ruff
- Vitest
- ESLint
- TypeScript

**Version Control and CI**
- Git
- GitHub
- GitHub Actions

## 4. Application Features

### MRI Analysis
Upload MRI images and obtain model predictions through the FastAPI backend.

### Prediction Results
Review the predicted class, class scores, and model metadata.

### Explainability
Generate Grad-CAM visualizations using supported ResNet18 feature layers:
- Layer3
- Layer4

Grad-CAM highlights model activation patterns. It does not establish causal reasoning, tumor boundaries, or reliable clinical localization.

### History and Analytics
Review session-level analysis results and associated metadata.

### Experiment Lab
Explore available experiment information and model evaluation results.

## 5. Repository Structure

```text
NeuroScan/
│
├── .github/
│   └── workflows/             # CI workflows
│
├── configs/                   # Model training configurations
│
├── docs/                      # Public technical documentation
│   ├── API_REFERENCE.md
│   ├── ARCHITECTURE.md
│   ├── DATASET_CARD.md
│   ├── FINAL_MODEL_COMPARISON.md
│   ├── IMPLEMENTATION_STATUS.md
│   └── MODEL_CARD.md
│
├── frontend/                  # Next.js application
│   ├── app/
│   ├── components/
│   ├── lib/
│   ├── public/
│   └── tests/
│
├── scripts/                   # Training and evaluation scripts
│
├── src/
│   └── neuroscan/             # Reusable Python package
│       ├── api/
│       ├── data/
│       └── ml/
│
├── tests/                     # Python automated tests
│
├── artifacts/                 # Local model artifacts (Git-ignored)
├── data/                      # Local datasets (Git-ignored)
│
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## 6. Local Setup

### Prerequisites

- Python 3.11 or 3.12 recommended
- Node.js and npm
- Git

Clone the repository:

```bash
git clone https://github.com/AADIT213/NeuroScan.git
cd NeuroScan
```

### Backend Setup

Create a virtual environment:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Configure the environment using `.env.example` as a reference.

Set `NEUROSCAN_CHECKPOINT_PATH` to the selected model checkpoint and configure the device using `NEUROSCAN_DEVICE`.

The model checkpoint is a local artifact and is not included in the Git repository.

### Start the Backend

From the repository root:

```bash
uvicorn neuroscan.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Backend API:

`http://127.0.0.1:8000`

### Frontend Setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend application:

`http://localhost:3000`

The frontend uses `NEXT_PUBLIC_API_BASE_URL`, which defaults to:

`http://localhost:8000`

Keep both backend and frontend processes running while using the application.

## 7. Dataset Handling

Datasets are not stored in Git.

Place local datasets under `data/`, which is excluded through `.gitignore`.

Expected initial dataset layout:

```text
data/
└── raw/
    ├── Multilabel_classification_dataset/
    │   ├── Training/
    │   │   ├── glioma/
    │   │   ├── meningioma/
    │   │   ├── notumor/
    │   │   └── pituitary/
    │   │
    │   └── Testing/
    │       ├── glioma/
    │       ├── meningioma/
    │       ├── notumor/
    │       └── pituitary/
    │
    └── Navoneel_binary_classification_dataset/
        ├── yes/
        └── no/
```

Run the dataset audit:

```bash
python scripts/audit_dataset.py \
    --dataset-root data/raw \
    --output-dir reports/dataset-audit
```

The audit generates:

- `audit_summary.json` — dataset summary.
- `images.csv` — image metadata and file hashes.
- `duplicate_groups.csv` — exact duplicate groups.

The audit is read-only and does not modify the original dataset.

Verify dataset provenance, licence, attribution, and permitted use before redistribution. Never upload patient-identifiable images.

## 8. Running Automated Checks

### Python tests

```bash
python -m pytest
```

### Python linting

```bash
python -m ruff check .
```

### Frontend tests

```bash
cd frontend
npm test
```

### TypeScript validation

```bash
npx tsc --noEmit
```

### Frontend linting

```bash
npm run lint
```

## 9. Responsible Research Principles

- NeuroScan is not a diagnostic or clinical decision-making system.
- Model scores must not be interpreted as calibrated probabilities.
- Grad-CAM visualizations are exploratory activation maps, not verified tumor localization.
- Dataset provenance and licensing must be respected.
- Training and evaluation splits must remain reproducible.
- Held-out test data must not be used for model selection.
- Model checkpoints, datasets, secrets, and user-uploaded medical images must not be committed to Git.

## 10. Documentation

Additional technical documentation is available under `docs/`:

| Document | Description |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | System architecture and components |
| [API Reference](docs/API_REFERENCE.md) | Backend API endpoints |
| [Dataset Card](docs/DATASET_CARD.md) | Dataset information and limitations |
| [Model Card](docs/MODEL_CARD.md) | Model details and intended use |
| [Model Comparison](docs/FINAL_MODEL_COMPARISON.md) | Experiment evaluation |
| [Implementation Status](docs/IMPLEMENTATION_STATUS.md) | Implemented features and project status |

---

**Repository:** [github.com/AADIT213/NeuroScan](https://github.com/AADIT213/NeuroScan)

**NeuroScan — Exploring Brain Imaging Through Machine Learning Research.**
