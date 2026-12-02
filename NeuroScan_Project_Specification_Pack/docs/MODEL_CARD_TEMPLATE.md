# NeuroScan — Model Card Template

> Copy this document for each reviewed model release. Do not publish unknown values as facts.

## Model identity
- Model name:
- Version:
- Architecture:
- Framework/version:
- Source commit:
- Artifact checksum:
- Release date:
- Maintainer:

## Intended use
Educational and research demonstration of image-classification workflows. Not for diagnosis, treatment, triage or patient-care decisions.

## Out-of-scope use
Clinical decision-making, patient triage, treatment recommendations, medical-device use or claims of clinical validity.

## Data
- Dataset identifier/version:
- Source and license:
- Split policy:
- Patient-level independence evidence:
- Duplicate/near-duplicate audit:
- Class order:

## Preprocessing
- Input formats:
- Image dimensions:
- Channel conversion:
- Resize/interpolation/padding:
- Normalization:
- Augmentation:
- Preprocessing version:

## Training
- Seed:
- Optimizer:
- Learning rate/schedule:
- Batch size:
- Epochs:
- Loss:
- Hardware/software:
- Checkpoint selection method:

## Evaluation
- Dataset/split:
- Evaluation date:
- Accuracy:
- Macro precision/recall/F1:
- Per-class metrics:
- Confusion matrix:
- Calibration analysis:
- Latency and memory:
- Repeated-run variability:

## Limitations and risks
- Dataset representativeness:
- Potential leakage:
- Domain shift:
- Class ambiguity:
- Calibration status:
- Explainability limitations:
- Known failure modes:

## Explainability
Grad-CAM or similar outputs are model visualizations. They are not proof of pathology, causal explanations or expert interpretation.

## Score interpretation
Raw Softmax scores are not automatically calibrated probabilities and must not be described as diagnostic confidence.

## Change history
| Version | Date | Change | Evaluation impact |
|---|---|---|---|
