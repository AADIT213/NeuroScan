# NeuroScan Architecture

## 1. System overview

NeuroScan is organised as a modular Python ML/backend package and a separate Next.js frontend.

```text
Browser
  |
  v
Next.js frontend (frontend/)
  |
  | HTTP / multipart image upload
  v
FastAPI application (src/neuroscan/api/)
  |
  +--> lifecycle: load checkpoint once at application startup
  |
  +--> inference predictor
  |      |
  |      +--> image validation and preprocessing
  |      +--> ResNet18 classifier
  |      +--> class scores and derived binary scores
  |
  +--> Grad-CAM service
  |      |
  |      +--> selected ResNet layer (layer3 or layer4)
  |      +--> heatmap and overlay
  |
  +--> experiment metadata and artefact endpoints
```

The frontend and backend are independently started applications. The frontend communicates with the FastAPI origin configured by `NEXT_PUBLIC_API_BASE_URL`.

## 2. Python package responsibilities

### `neuroscan.data`

- Reads the canonical dataset manifest.
- Applies dataset/task eligibility rules and label-conflict handling.
- Builds deterministic stratified train/validation splits from eligible training data.
- Keeps the held-out test partition separate from training and validation.
- Validates image inputs and applies deterministic preprocessing.
- Applies augmentation only to training samples.

### `neuroscan.ml`

- Defines supported model architectures, including `BaselineCNN` and `ResNet18`.
- Stores model and training configuration.
- Trains models and saves checkpoints/experiment artefacts.
- Reconstructs inference architecture from checkpoint metadata.
- Performs prediction and derives binary score aggregates.
- Generates Grad-CAM heatmaps and overlays.
- Lists, retrieves, and compares experiment records.

### `neuroscan.api`

- `app.py`: FastAPI application factory and application assembly.
- `config.py`: environment-driven API settings.
- `lifecycle.py`: application startup model loading and shared model state.
- `routes.py`: operational, prediction, explainability and experiment routes.
- `schemas.py`: Pydantic response contracts.

The checkpoint and model are loaded during application lifecycle startup, rather than reloaded for every request. Prediction and Grad-CAM operations share a model lock.

## 3. Image preprocessing

The recorded production preprocessing configuration is:

1. Apply EXIF orientation.
2. Convert the image to RGB.
3. During training only, apply configured augmentation.
4. Pad the image to a square rather than stretching it.
5. Resize to 224 × 224 using bilinear interpolation.
6. Convert pixel values to the tensor range and normalise using ImageNet channel statistics:
   - Mean: `(0.485, 0.456, 0.406)`
   - Standard deviation: `(0.229, 0.224, 0.225)`
7. Return a channel-first float tensor.

The production experiment metadata records horizontal flip probability 0.5 and rotation up to 10 degrees. The production inference path uses deterministic preprocessing without training augmentation.

## 4. Model and class order

The retained production model is a ResNet18 with a four-class output head. Its recorded configuration uses pretrained weights, a frozen backbone with layer 4 unfrozen for fine-tuning, and 224 × 224 RGB input.

Class index mapping:

| Index | Class |
|---:|---|
| 0 | glioma |
| 1 | meningioma |
| 2 | notumor |
| 3 | pituitary |

## 5. Training and checkpoint selection

Training uses the configured optimizer and scheduler. The production experiment records AdamW, CosineAnnealingLR, seed 42, batch size 16, and five epochs.

The current trainer implementation computes the validation checkpoint-selection score as:

`0.60 × glioma recall + 0.40 × macro F1`

The checkpoint with the highest score is retained as `best_model.pt`. The held-out test set is excluded from training, checkpoint selection, and model tuning.

## 6. Inference and score semantics

The prediction API returns:
- predicted class;
- score associated with the predicted class;
- four class Softmax scores;
- derived binary score aggregates;
- allowlisted model metadata;
- educational disclaimer.

The binary aggregation groups the three tumour labels against `notumor`. These are arithmetic score aggregates and are not calibrated probabilities or clinical risk estimates.

## 7. Explainability

The explainability endpoint supports `layer3` and `layer4` target layers for the ResNet-style model. It returns PNG heatmap and overlay images encoded as Base64.

Grad-CAM is an exploratory visualisation. It does not establish that the highlighted region caused the prediction, and it is not validated tumour segmentation or localisation.

## 8. API safety and operational behaviour

- Uploads are streamed in bounded chunks to a temporary file.
- Temporary upload files are removed after request processing.
- Empty uploads and oversized uploads are rejected.
- Image validation errors are returned as client errors.
- Public model metadata is filtered through an allowlist.
- `/health` reports service liveness only.
- `/ready` indicates whether the model is available for inference.
- The default upload limit is 10 MiB.
- The default CORS origin is `http://localhost:3000`.

## 9. Frontend behaviour

The frontend uses Next.js App Router and exposes Dashboard, MRI Analysis, Prediction Results, Explainability, History & Analytics, and Experiment Lab routes. It can show an unavailable state when the backend is offline. The landing-page MRI demonstration card is static and illustrative, not a live model prediction.

The frontend documentation states that uploaded images are held in in-memory browser session state and are not persisted in browser storage.
