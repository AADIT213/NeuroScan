"""Evaluation utilities for NeuroScan models."""

from neuroscan.ml.evaluation.evaluator import evaluate_model
from neuroscan.ml.evaluation.metrics import compute_classification_metrics

__all__ = ["compute_classification_metrics", "evaluate_model"]
