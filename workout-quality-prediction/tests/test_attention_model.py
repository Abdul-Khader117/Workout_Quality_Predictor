"""Tests for AttentionBiLSTMClassifier forward pass."""

import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.exercise_classifier import create_model, AttentionBiLSTMClassifier


def test_forward_shape():
    model = AttentionBiLSTMClassifier(num_classes=4, input_features=78)
    model.eval()
    x = torch.randn(2, 30, 78)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 4), f"Expected (2, 4), got {out.shape}"


def test_factory_creation():
    model = create_model("attention_bilstm", num_classes=4)
    assert isinstance(model, AttentionBiLSTMClassifier)


def test_single_sample():
    model = AttentionBiLSTMClassifier(num_classes=4, input_features=78)
    model.eval()
    x = torch.randn(1, 30, 78)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 4)


def test_different_classes():
    model = AttentionBiLSTMClassifier(num_classes=11, input_features=78)
    model.eval()
    x = torch.randn(4, 30, 78)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 11), f"Expected (4, 11), got {out.shape}"


if __name__ == "__main__":
    test_forward_shape()
    test_factory_creation()
    test_single_sample()
    test_different_classes()
    print("PASSED: All attention_model tests")
