from neuroscan.ml.evaluation.metrics import compute_classification_metrics


def test_metrics_and_confusion_matrix_dimensions() -> None:
    y_true = [0, 1, 2, 3, 0, 1]
    y_pred = [0, 1, 2, 2, 0, 3]
    metrics = compute_classification_metrics(y_true, y_pred)

    assert metrics["num_samples"] == 6
    assert len(metrics["confusion_matrix"]) == 4
    assert all(len(row) == 4 for row in metrics["confusion_matrix"])
    assert abs(metrics["accuracy"] - (4 / 6)) < 1e-6


def test_metrics_handles_zero_predictions_for_class() -> None:
    # Class 3 has zero predictions and zero true samples; class 1 has zero predictions.
    y_true = [0, 0, 1, 2]
    y_pred = [0, 0, 0, 2]
    metrics = compute_classification_metrics(y_true, y_pred)

    assert metrics["per_class"]["meningioma"]["precision"] == 0.0
    assert metrics["per_class"]["meningioma"]["recall"] == 0.0
    assert metrics["per_class"]["meningioma"]["f1"] == 0.0
    assert metrics["per_class"]["pituitary"]["f1"] == 0.0
