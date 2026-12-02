# Final model comparison

> NeuroScan is an educational and research prototype. These metrics are not clinical validation, diagnostic performance, or calibrated probabilities.

## Selection protocol

All four candidates used the canonical four-class order (`glioma`, `meningioma`, `notumor`, `pituitary`), the immutable manifest SHA-256 `c2f394152bc4ed9e1488c35698de4480d576a4adcc82814f96731d8812df5198`, and the saved train/validation split SHA-256 `f1fba1e1c90305d1cfce6dc80cc975221c4f93fed4215d5da6ecad02c2f2a091`. The partial-fine-tuning candidate was selected by validation macro F1 before its one-time held-out test evaluation.

## Validation comparison

| Experiment | Architecture / configuration | Best epoch | Duration | Trainable / total parameters | Accuracy | Macro F1 |
|---|---|---:|---:|---:|---:|---:|
| `baseline_v1_20261202` | BaselineCNN, 10 epochs, AdamW 0.001 | 8 | 45.8 min | 389,924 / 389,924 | 0.9014 | 0.9032 |
| `resnet18_frozen_v1_20261202` | ImageNet ResNet18, frozen backbone, 5 epochs | 4 | 17.2 min | 2,052 / 11,178,564 | 0.8876 | 0.8878 |
| `resnet18_partial_ft_v1_20261202` | ImageNet ResNet18, layer4 + head fine-tuned, backbone/head LR 0.0001/0.001, 5 epochs | 4 | 21.0 min | 8,395,780 / 11,178,564 | 0.9770 | 0.9774 |
| `resnet18_full_ft_v1_20261202` | ImageNet ResNet18, full fine-tuning, backbone/head LR 0.00001/0.0001, 5 epochs | 4 | 29.6 min | 11,178,564 / 11,178,564 | 0.9475 | 0.9482 |

### Per-class validation F1

| Experiment | Glioma | Meningioma | Notumor | Pituitary |
|---|---:|---:|---:|---:|
| BaselineCNN | 0.8889 | 0.8362 | 0.9533 | 0.9343 |
| Frozen ResNet18 | 0.8725 | 0.7985 | 0.9611 | 0.9190 |
| Partial fine-tuning | 0.9728 | 0.9574 | 0.9903 | 0.9889 |
| Full fine-tuning | 0.9433 | 0.9025 | 0.9864 | 0.9604 |

The partial-fine-tuned candidate had the strongest validation macro F1 and meningioma recall (0.9747), so it was selected without using any held-out test result.

## Held-out test results

Validation and test metrics are deliberately separated: they are not interchangeable, and neither result establishes generalisation to clinical data.

| Model | Test samples | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| BaselineCNN (existing evaluation) | 1,584 | 0.8302 | 0.8446 | 0.8285 | 0.8270 |
| Selected partial-fine-tuned ResNet18 (final one-time evaluation) | 1,584 | 0.9489 | 0.9525 | 0.9477 | 0.9473 |

### Selected ResNet18 per-class held-out test metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Glioma | 0.9875 | 0.8161 | 0.8936 | 386 |
| Meningioma | 0.8806 | 0.9824 | 0.9287 | 398 |
| Notumor | 0.9568 | 0.9975 | 0.9767 | 400 |
| Pituitary | 0.9851 | 0.9950 | 0.9900 | 400 |

The selected checkpoint is `artifacts/experiments/resnet18_partial_ft_v1_20261202/best_model.pt`. Its held-out evaluation did not change hyperparameters, model weights, or selection.

## Limitations

- Patient-level independence has not been established in the source dataset.
- The held-out test split must not be reused to tune or select future candidates.
- Scores are raw model outputs, not calibrated probabilities; Grad-CAM shows model attention, not pathology or diagnostic localisation.
