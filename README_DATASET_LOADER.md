# NeuroScan manifest-driven dataset loader patch

## Files included

- `src/neuroscan/data/dataset.py`: PyTorch Dataset backed by the canonical manifest.
- `src/neuroscan/data/loaders.py`: deterministic train/test DataLoader factory.
- `tests/test_dataset.py` and `tests/test_loaders.py`: isolation, label, tensor and batching tests.

## Dependencies

Add PyTorch to the main dependencies in `pyproject.toml` if it is not already present:

```toml
"torch>=2.2.0",
```

Do not duplicate an existing torch dependency. Install project dependencies with:

```bash
python -m pip install -e ".[dev]"
```

## Expected dataset layout

`image_root` must be the directory containing the two dataset folders referenced by
manifest `relative_path`, for example:

```text
data/
├── Multilabel_classification_dataset/
│   ├── Training/
│   └── Testing/
└── Navoneel_binary_classification_dataset/
```

The binary dataset is deliberately excluded from this primary four-class loader.

## Usage

```python
from neuroscan.data.loaders import create_data_loaders

train_loader, test_loader = create_data_loaders(
    manifest_path="reports/canonical-manifest/canonical_manifest.csv",
    image_root="data",
    batch_size=32,
    num_workers=0,
    seed=42,
)

for images, labels in train_loader:
    # images: [batch, 3, 224, 224]
    # labels: integer class IDs 0..3
    pass
```

## Safety and research constraints

- Training samples are selected only using `is_training_eligible`.
- Test samples are selected only using `is_evaluation_eligible`.
- Dataset identity, task type, split and label mapping are checked.
- Test data never receives random training augmentation.
- The test loader is not shuffled.
- The loader does not claim patient-level independence; the source dataset has no
  patient identifiers in the manifest.

This patch does not train a model or alter original images.
