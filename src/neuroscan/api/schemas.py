"""Pydantic request and response contracts for the NeuroScan API."""

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str
    version: str


class ReadinessResponse(BaseModel):
    ready: bool
    model_loaded: bool
    reason: str | None = None


class ModelInfoResponse(BaseModel):
    available: bool
    architecture: str | None = None
    classes: list[str]
    input_dimensions: list[int]
    preprocessing_version: str = "v1-rgb-224-imagenet"
    metadata: dict[str, Any] = Field(default_factory=dict)
    disclaimer: str


class PredictResponse(BaseModel):
    request_id: str
    predicted_class: str
    predicted_score: float
    class_scores: dict[str, float]
    binary_scores: dict[str, float]
    model_metadata: dict[str, Any] = Field(default_factory=dict)
    disclaimer: str


class ExplainResponse(BaseModel):
    request_id: str
    target_class: str
    target_class_index: int
    target_layer: str = "layer4"
    image_encoding: str = "image/png;base64"
    heatmap_base64: str
    overlay_base64: str
    disclaimer: str


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    detail: str
