from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from neuroscan.ml.config import ModelConfig, TrainingConfig
from neuroscan.ml.evaluation.evaluator import evaluate_model
from neuroscan.ml.models.cnn import BaselineCNN
from neuroscan.ml.training.trainer import set_deterministic_seed, train_model


class _EpochTrackingDataset(TensorDataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        super().__init__(x, y)
        self.epochs_seen: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.epochs_seen.append(epoch)


def _make_synthetic_loaders() -> tuple[DataLoader, DataLoader]:
    torch.manual_seed(0)
    train_x = torch.randn(8, 3, 64, 64)
    train_y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    val_x = torch.randn(4, 3, 64, 64)
    val_y = torch.tensor([0, 1, 2, 3])

    train_ds = _EpochTrackingDataset(train_x, train_y)
    val_ds = TensorDataset(val_x, val_y)
    return DataLoader(train_ds, batch_size=4, shuffle=False), DataLoader(val_ds, batch_size=4)


def test_training_checkpoints_artifacts_and_resume(tmp_path: Path) -> None:
    train_loader, val_loader = _make_synthetic_loaders()
    cfg = TrainingConfig(
        epochs=2,
        learning_rate=1e-3,
        seed=42,
        model=ModelConfig(input_size=64, channels=(8, 16, 32, 64), dropout=0.1),
    )
    model = BaselineCNN(cfg.model)
    result = train_model(
        model,
        train_loader,
        val_loader,
        config=cfg,
        output_dir=tmp_path,
        experiment_id="exp_test",
        device="cpu",
    )

    assert train_loader.dataset.epochs_seen == [0, 1]
    exp_dir = Path(result["experiment_dir"])
    for filename in (
        "best_model.pt",
        "last_checkpoint.pt",
        "training_history.csv",
        "validation_metrics.json",
        "experiment_metadata.json",
        "model_card.md",
    ):
        assert (exp_dir / filename).is_file()

    # Resume for 1 additional epoch
    resume_cfg = TrainingConfig(
        epochs=3,
        learning_rate=1e-3,
        seed=42,
        model=cfg.model,
    )
    resumed_model = BaselineCNN(resume_cfg.model)
    resumed = train_model(
        resumed_model,
        train_loader,
        val_loader,
        config=resume_cfg,
        output_dir=tmp_path,
        experiment_id="exp_test",
        resume_from=exp_dir / "last_checkpoint.pt",
        device="cpu",
    )
    assert len(resumed["history"]) == 1
    assert resumed["history"][0]["epoch"] == 2

    # Explicit evaluation on a specified loader
    eval_metrics = evaluate_model(resumed_model, val_loader, device="cpu")
    assert eval_metrics["num_samples"] == 4


def test_training_reproducibility_with_same_seed(tmp_path: Path) -> None:
    train_loader_a, val_loader_a = _make_synthetic_loaders()
    train_loader_b, val_loader_b = _make_synthetic_loaders()
    cfg = TrainingConfig(
        epochs=1,
        learning_rate=1e-3,
        seed=123,
        model=ModelConfig(input_size=64, channels=(8, 16, 32, 64), dropout=0.0),
    )
    set_deterministic_seed(cfg.seed)
    model_a = BaselineCNN(cfg.model)
    res_a = train_model(
        model_a,
        train_loader_a,
        val_loader_a,
        config=cfg,
        output_dir=tmp_path,
        experiment_id="run_a",
        device="cpu",
    )
    set_deterministic_seed(cfg.seed)
    model_b = BaselineCNN(cfg.model)
    res_b = train_model(
        model_b,
        train_loader_b,
        val_loader_b,
        config=cfg,
        output_dir=tmp_path,
        experiment_id="run_b",
        device="cpu",
    )
    assert res_a["history"][0]["train_loss"] == res_b["history"][0]["train_loss"]


def test_differential_learning_rate_configuration_is_validated() -> None:
    cfg = TrainingConfig(backbone_learning_rate=1e-5, head_learning_rate=1e-4)
    assert cfg.backbone_learning_rate < cfg.head_learning_rate
