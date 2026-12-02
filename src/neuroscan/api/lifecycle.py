"""FastAPI lifespan and model state management."""

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request

from neuroscan.api.config import APISettings
from neuroscan.ml.explainability import GradCAM
from neuroscan.ml.inference import CheckpointMetadataError, InferencePredictor

logger = logging.getLogger(__name__)


@dataclass
class ModelState:
    """Holds the loaded predictor, Grad-CAM instance, and shared model lock."""

    predictor: Any | None = None
    gradcam: Any | None = None
    load_error: str | None = None
    model_lock: threading.Lock = field(default_factory=threading.Lock)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load configured model checkpoint once at startup."""
    settings: APISettings = app.state.settings
    state = ModelState()

    if settings.checkpoint_path:
        try:
            predictor = InferencePredictor.from_checkpoint(
                settings.checkpoint_path,
                device=settings.device,
            )
            state.predictor = predictor
            state.gradcam = GradCAM(
                predictor.model,
                preprocessor=predictor.preprocessor,
                device=predictor.device,
            )
        except FileNotFoundError:
            logger.warning("Configured model checkpoint was not found.")
            state.load_error = "Configured model checkpoint was not found."
        except CheckpointMetadataError:
            logger.warning("Configured model checkpoint metadata is invalid.")
            state.load_error = "Configured model checkpoint metadata is invalid."
        except OSError:
            logger.exception("OS error while loading configured model checkpoint.")
            state.load_error = "Failed to load configured model checkpoint."
        except Exception:
            logger.exception("Unexpected error while initializing model lifecycle.")
            state.load_error = "Unexpected error while loading model."
    else:
        state.load_error = "No model checkpoint configured."

    app.state.model_state = state
    yield
    app.state.model_state = ModelState()


def get_settings(request: Request) -> APISettings:
    """Dependency returning application settings."""
    return request.app.state.settings


def get_model_state(request: Request) -> ModelState:
    """Dependency returning current model lifecycle state."""
    return request.app.state.model_state
