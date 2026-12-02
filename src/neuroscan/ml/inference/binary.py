"""Derived binary score aggregation from four-class model outputs."""

from neuroscan.data.dataset import EXPECTED_LABELS


def derive_binary_scores(class_scores: dict[str, float]) -> dict[str, float]:
    """Derive tumor / no_tumor scores from named four-class Softmax scores.

    These are derived model scores, not calibrated probabilities or clinical
    risk estimates.
    """
    missing = [name for name in EXPECTED_LABELS if name not in class_scores]
    if missing:
        raise ValueError(f"Missing required class scores: {missing}")

    tumor_score = (
        float(class_scores["glioma"])
        + float(class_scores["meningioma"])
        + float(class_scores["pituitary"])
    )
    no_tumor_score = float(class_scores["notumor"])
    return {
        "tumor": tumor_score,
        "no_tumor": no_tumor_score,
    }
