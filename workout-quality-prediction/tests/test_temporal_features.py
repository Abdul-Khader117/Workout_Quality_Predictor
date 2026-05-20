"""Tests for temporal features (velocity / acceleration)."""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.feature_extraction.temporal_features import (
    compute_velocity,
    compute_acceleration,
    compute_temporal_features,
)


def test_velocity_shape():
    seq = np.random.rand(30, 33, 4).astype(np.float32)
    vel = compute_velocity(seq)
    assert vel.shape == (30, 66), f"Expected (30, 66), got {vel.shape}"


def test_acceleration_shape():
    seq = np.random.rand(30, 33, 4).astype(np.float32)
    acc = compute_acceleration(seq)
    assert acc.shape == (30, 66), f"Expected (30, 66), got {acc.shape}"


def test_combined_shape():
    seq = np.random.rand(30, 33, 4).astype(np.float32)
    both = compute_temporal_features(seq)
    assert both.shape == (30, 132), f"Expected (30, 132), got {both.shape}"


def test_constant_position_zero_velocity():
    seq = np.ones((30, 33, 4), dtype=np.float32)
    vel = compute_velocity(seq)
    assert np.allclose(vel, 0.0), "Constant position should have zero velocity"


def test_constant_velocity_zero_acceleration():
    # Linear motion → constant velocity → zero acceleration
    seq = np.zeros((30, 33, 4), dtype=np.float32)
    for t in range(30):
        seq[t, :, 0] = t * 0.01  # linear X
    acc = compute_acceleration(seq)
    # First two frames may have small values; rest should be ~0
    assert np.allclose(acc[2:], 0.0, atol=1e-6), "Constant velocity should have zero accel"


if __name__ == "__main__":
    test_velocity_shape()
    test_acceleration_shape()
    test_combined_shape()
    test_constant_position_zero_velocity()
    test_constant_velocity_zero_acceleration()
    print("PASSED: All temporal_features tests")
