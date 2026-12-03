import pytest
import torch

from neuroscan.ml.config import ModelConfig
from neuroscan.ml.models.cnn import BaselineCNN
from neuroscan.ml.models.resnet import ResNet18Classifier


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


def test_resnet18_has_four_class_output_and_freezes_backbone() -> None:
    model = ResNet18Classifier(
        ModelConfig(architecture="ResNet18", pretrained=False, freeze_backbone=True)
    )
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 4)
    assert all(not p.requires_grad for p in model.backbone.layer1.parameters())
    assert any(p.requires_grad for p in model.backbone.fc.parameters())


def test_resnet18_partial_mode_unfreezes_only_layer4_and_head() -> None:
    model = ResNet18Classifier(
        ModelConfig(architecture="ResNet18", freeze_backbone=True, unfreeze_layer4=True)
    )
    assert all(not p.requires_grad for p in model.backbone.layer1.parameters())
    assert all(not p.requires_grad for p in model.backbone.layer3.parameters())
    assert any(p.requires_grad for p in model.backbone.layer4.parameters())
    assert any(p.requires_grad for p in model.backbone.fc.parameters())


def test_resnet18_full_mode_trains_all_backbone_layers() -> None:
    model = ResNet18Classifier(ModelConfig(architecture="ResNet18", freeze_backbone=False))
    assert all(p.requires_grad for p in model.backbone.parameters())
