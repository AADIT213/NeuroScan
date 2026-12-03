# Final Model Comparison

## Decision

The production model remains `resnet18_partial_ft_v1_20261202` (baseline partial fine-tuned ResNet18). The later targeted glioma experiment was not promoted because its small glioma-recall improvement came with weaker overall and macro performance and a drop in meningioma recall.

## Held-out test comparison

| Metric | Retained baseline | Targeted v2 |
|---|---:|---:|
| Accuracy | **94.886%** | 94.634% |
| Macro precision | **95.252%** | 94.864% |
| Macro recall | **94.774%** | 94.529% |
| Macro F1 | **94.729%** | 94.482% |
| Glioma recall | 81.606% | **82.383%** |
| Glioma F1 | **89.362%** | 89.326% |
| Meningioma recall | **98.241%** | 96.231% |
| No-tumor recall | 99.750% | 99.750% |
| Pituitary recall | 99.500% | **99.750%** |

## Interpretation

Targeted v2 increased glioma recall by approximately 0.78 percentage points. However:
- accuracy decreased by approximately 0.25 percentage points;
- macro F1 decreased by approximately 0.25 percentage points;
- macro recall and macro precision decreased;
- meningioma recall decreased by approximately 2.01 percentage points.

The retained baseline therefore provides the stronger overall balance on the recorded comparison. This is a model-selection decision for this dataset and project, not evidence of clinical superiority.

## Test-set governance

The held-out test results are reported as a final comparison. They must not be used as a repeated tuning target. Future model changes should be selected using training/validation data and assessed on a genuinely untouched external or newly reserved evaluation set where possible.

## Checkpoint-selection rule for the retained experiment

The trainer implementation selects the checkpoint by:

`0.60 × validation glioma recall + 0.40 × validation macro F1`

The held-out test set was not used for that selection.
