import json

from neuroscan.ml.experiments import compare_experiments, get_experiment, list_experiments


def test_experiment_registry_and_comparison(tmp_path):
    exp = tmp_path / "run_a"
    exp.mkdir()
    (exp / "best_model.pt").write_bytes(b"checkpoint")
    (exp / "experiment_metadata.json").write_text(
        json.dumps({"experiment_id": "run_a", "architecture": "BaselineCNN", "best_epoch": 1})
    )
    (exp / "validation_metrics.json").write_text(json.dumps({"accuracy": 0.8, "macro_f1": 0.7}))
    assert list_experiments(tmp_path)[0]["experiment_id"] == "run_a"
    assert compare_experiments(tmp_path, ["run_a"])[0]["val_macro_f1"] == 0.7
    assert get_experiment(tmp_path, "run_a")["metadata"]["architecture"] == "BaselineCNN"
