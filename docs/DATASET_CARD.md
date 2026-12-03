# NeuroScan Dataset Card

## Purpose

This card describes how the dataset is represented and consumed by the NeuroScan training and evaluation pipeline. It does not establish that the data is suitable for clinical use.

## Task

Four-class image classification with the following labels:

| Class index | Label |
|---:|---|
| 0 | glioma |
| 1 | meningioma |
| 2 | notumor |
| 3 | pituitary |

The model predicts one of these dataset labels for an input image.

## Recorded split sizes

| Split | Samples |
|---|---:|
| Training | 4,344 |
| Validation | 1,085 |
| Held-out test | 1,584 |
| Total | 7,013 |

Held-out test class supports:

| Class | Test samples |
|---|---:|
| glioma | 386 |
| meningioma | 398 |
| notumor | 400 |
| pituitary | 400 |
| **Total** | **1,584** |

## Split construction and leakage controls

- The canonical manifest is used to identify eligible records.
- Only records matching the configured dataset identifier and multiclass task are eligible.
- Label conflicts are skipped.
- The validation subset is derived from the eligible training partition.
- The held-out test partition is not included in training or validation checkpoint selection.
- The train/validation split is deterministic and stratified, with seed 42 in the recorded configuration.
- Manifest and split checksums are recorded in experiment metadata.

## Preprocessing

- EXIF orientation is applied.
- Images are converted to RGB.
- Images are padded to a square rather than stretched.
- Images are resized to 224 × 224.
- ImageNet mean and standard deviation are used for normalisation.
- Augmentation is applied only to training samples.
- Validation and test preprocessing is deterministic.

Recorded training augmentation includes horizontal flipping and rotation. The production experiment metadata records horizontal flip probability 0.5 and rotation up to 10 degrees.

## Known limitations and unknowns

- Patient-level independence has not been established in the source dataset.
- The available project evidence does not establish external-site, scanner, demographic, or acquisition-protocol representativeness.
- The available evidence does not establish clinical adjudication or prospective validation.
- Dataset-level performance must not be interpreted as clinical performance.
- Do not infer patient counts from image counts.

## Reproducibility identifiers

Production experiment:
`resnet18_partial_ft_v1_20261202`

Manifest SHA-256:
`c2f394152bc4ed9e1488c35698de4480d576a4adcc82814f96731d8812df519`

Split manifest SHA-256:
`f1fba1e1c90305d1cfce6dc80cc975221c4f93fed4215d5da6ecad02c2f2a091`

Training seed: `42`
