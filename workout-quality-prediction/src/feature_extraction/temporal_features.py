"""
Temporal derivative features: velocity and acceleration of landmarks.

Computes first-order (velocity) and second-order (acceleration) finite
differences of the X, Y, Z coordinates for the 22 relevant landmarks.
"""

import numpy as np
from typing import Tuple
import logging

from src.feature_extraction.angle_calculator import get_relevant_landmark_indices

logger = logging.getLogger(__name__)


def compute_velocity(
    landmarks_seq: np.ndarray,
    relevant_indices: list = None,
) -> np.ndarray:
    """
    Compute per-frame velocity (first-order finite difference) of landmark coords.

    Args:
        landmarks_seq: Shape (T, 33, 4) — full MediaPipe landmarks sequence.
        relevant_indices: Which landmark indices to use (default: 22 relevant ones).

    Returns:
        Velocity array of shape (T, len(relevant_indices) * 3).
        The first frame is zero-padded since there is no prior frame.
    """
    if relevant_indices is None:
        relevant_indices = get_relevant_landmark_indices()

    # Extract x, y, z for relevant landmarks → (T, N, 3)
    coords = landmarks_seq[:, relevant_indices, :3]
    T, N, _ = coords.shape

    # First-order diff: v[t] = coords[t] - coords[t-1]
    velocity = np.zeros_like(coords)
    velocity[1:] = coords[1:] - coords[:-1]

    return velocity.reshape(T, -1).astype(np.float32)


def compute_acceleration(
    landmarks_seq: np.ndarray,
    relevant_indices: list = None,
) -> np.ndarray:
    """
    Compute per-frame acceleration (second-order finite difference) of landmark coords.

    Args:
        landmarks_seq: Shape (T, 33, 4) — full MediaPipe landmarks sequence.
        relevant_indices: Which landmark indices to use (default: 22 relevant ones).

    Returns:
        Acceleration array of shape (T, len(relevant_indices) * 3).
        The first two frames are zero-padded.
    """
    if relevant_indices is None:
        relevant_indices = get_relevant_landmark_indices()

    coords = landmarks_seq[:, relevant_indices, :3]
    T, N, _ = coords.shape

    # Velocity first
    velocity = np.zeros_like(coords)
    velocity[1:] = coords[1:] - coords[:-1]

    # Second-order diff: a[t] = v[t] - v[t-1]
    acceleration = np.zeros_like(velocity)
    acceleration[1:] = velocity[1:] - velocity[:-1]

    return acceleration.reshape(T, -1).astype(np.float32)


def compute_temporal_features(
    landmarks_seq: np.ndarray,
    include_velocity: bool = True,
    include_acceleration: bool = True,
    relevant_indices: list = None,
) -> np.ndarray:
    """
    Compute combined temporal derivative features.

    Args:
        landmarks_seq: Shape (T, 33, 4).
        include_velocity: Whether to include velocity features.
        include_acceleration: Whether to include acceleration features.
        relevant_indices: Which landmark indices to use.

    Returns:
        Temporal features of shape (T, D) where D depends on flags:
            - velocity only:      D = 22 * 3 = 66
            - acceleration only:  D = 22 * 3 = 66
            - both:               D = 22 * 3 * 2 = 132
    """
    parts = []

    if include_velocity:
        parts.append(compute_velocity(landmarks_seq, relevant_indices))

    if include_acceleration:
        parts.append(compute_acceleration(landmarks_seq, relevant_indices))

    if not parts:
        return np.zeros((landmarks_seq.shape[0], 0), dtype=np.float32)

    return np.concatenate(parts, axis=1)


# ──────────────────────────────────────────────────────────────────────────────
# Self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Temporal features — self-test")

    T = 30
    seq = np.random.rand(T, 33, 4).astype(np.float32)

    vel = compute_velocity(seq)
    acc = compute_acceleration(seq)
    both = compute_temporal_features(seq)

    print(f"Input:        {seq.shape}")
    print(f"Velocity:     {vel.shape}  (expected ({T}, 66))")
    print(f"Acceleration: {acc.shape}  (expected ({T}, 66))")
    print(f"Combined:     {both.shape} (expected ({T}, 132))")

    # Constant position → velocity should be zero
    const_seq = np.ones((T, 33, 4), dtype=np.float32)
    const_vel = compute_velocity(const_seq)
    assert np.allclose(const_vel, 0.0), "Constant seq should have zero velocity"
    print("✅ PASSED")
