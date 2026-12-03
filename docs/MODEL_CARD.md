# NeuroScan Production Model Card

> **Educational and research prototype only. Not for clinical diagnosis, treatment, triage, or patient-care decisions.**

## Model identity

| Field | Value |
|---|---|
| Experiment ID | `resnet18_partial_ft_v1_20261202` |
| Architecture | ResNet18 |
| Checkpoint | `best_model.pt` |
| Selected epoch | 4 |
| Input | RGB, 224 × 224 |
| Output classes | glioma, meningioma, notumor, pituitary |
| Python recorded | 3.15.2 |
| PyTorch recorded | 2.15.0+cpu |
| Device | CPU |

The model uses pretrained ResNet18 weights. The recorded configuration freezes the backbone and unfreezes layer 4 for fine-tuning.

## Intended use

Educational demonstration and research into image classification, model serving, experiment tracking, and visualisation. It is not intended for use in clinical workflows.

## Training data and split

| Split | Samples |
|---|---:|
| Training | 4,344 |
| Validation | 1,085 |
| Held-out test | 1,584 |

Class mapping: `glioma=0`, `meningioma=1`, `notumor=2`, `pituitary=3`.

The validation partition is derived from the eligible training partition. The held-out test set is reserved for final evaluation and is not used for model selection.

## Training configuration

- Seed: 42
- Optimizer: AdamW
- Scheduler: CosineAnnealingLR
- Batch size: 16
- Epochs: 5
- Base learning rate: 0.0001
- Backbone learning rate: 0.0001
- Head learning rate: 0.001
- Weight decay: 0.0001
- Pretrained weights: loaded
- Training augmentation: enabled

## Checkpoint-selection rule

The trainer selects the checkpoint using validation performance:

`selection_score = 0.60 × glioma_recall + 0.40 × macro_f1`

The best recorded checkpoint was epoch 4. The rule balances glioma recall with overall four-class macro F1. It is not accurate to describe this experiment as selecting checkpoints by macro F1 alone.

## Validation results

| Metric | Value |
|---|---:|
| Accuracy | 0.97696 |
| Macro precision | 0.97765 |
| Macro recall | 0.97734 |
| Macro F1 | 0.97735 |

## Held-out test results

The selected checkpoint was evaluated on the held-out test split after model selection.

| Metric | Value |
|---|---:|
| Samples | 1,584 |
| Accuracy | 0.94886 |
| Macro precision | 0.95252 |
| Macro recall | 0.94774 |
| Macro F1 | 0.94729 |

### Per-class test performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| glioma | 0.98746 | 0.81606 | 0.89362 | 386 |
| meningioma | 0.88063 | 0.98241 | 0.92874 | 398 |
| notumor | 0.95683 | 0.99750 | 0.97674 | 400 |
| pituitary | 0.98515 | 0.99500 | 0.99005 | 400 |

The aggregate accuracy should not conceal class-level differences. In particular, glioma recall is lower than the recall recorded for the other classes.

## Output semantics

- Four-class scores are raw Softmax outputs.
- Raw Softmax outputs are not calibrated probabilities.
- The binary tumour/no-tumour values are derived by aggregating class scores; they are not calibrated probabilities or clinical risk estimates.
- The predicted label is a model output, not a diagnosis.

## Explainability

Grad-CAM heatmaps and overlays are available for supported ResNet layers. They are exploratory visualisations, not proof of causal reasoning, model correctness, or clinically reliable tumour localisation.

## Limitations and risks

- Patient-level independence has not been established in the source dataset.
- External validation across hospitals, scanners, populations, and acquisition protocols has not been established.
- Clinical validation, prospective evaluation, and regulatory assessment have not been established.
- Dataset performance does not establish clinical utility.
- A false negative or false positive could have serious consequences if the system were misused clinically.

## Ethical use

Do not use NeuroScan to diagnose, rule out disease, recommend treatment, prioritise patients, or make any patient-care decision. Any medical concern must be evaluated by qualified healthcare professionals using appropriate clinical processes.
