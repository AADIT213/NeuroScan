import pytest
import torch

from neuroscan.ml.config import ModelConfig
from neuroscan.ml.models.cnn import BaselineCNN


def test_baseline_cnn_output_shape_and_parameters() -> None:
    model = BaselineCNN(ModelConfig())
    assert model.count_parameters() > 0

    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 4)
    # Raw logits are not constrained to sum to 1 like Softmax probabilities.
    assert not torch.allclose(logits.sum(dim=1), torch.ones(2), atol=1e-4)


def test_baseline_cnn_rejects_invalid_inputs() -> None:
    model = BaselineCNN(ModelConfig())
    with pytest.raises(ValueError):
        model(torch.randn(3, 224, 224))
    with pytest.raises(ValueError):
        model(torch.randn(2, 1, 224, 224))
