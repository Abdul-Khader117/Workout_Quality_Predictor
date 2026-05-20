"""
Data augmentation for pose landmark sequences.

Applies random transformations to (T, 33, 4) numpy arrays to increase
training data diversity without collecting new videos.

Augmentations:
- Random scaling of X/Y/Z coordinates
- Random rotation around the vertical (Y) axis
- Additive Gaussian noise on coordinates
- Temporal jitter (random frame drop/repeat)
"""

import numpy as np
from typing import Optional, Dict
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class AugmentationConfig:
    """Configuration for landmark augmentation."""
    scale_range: tuple = (0.9, 1.1)       # Uniform scaling factor range
    rotation_range: float = 5.0            # Max rotation in degrees (Y axis)
    noise_std: float = 0.02                # Gaussian noise σ on coordinates
    temporal_jitter_ratio: float = 0.1     # Fraction of frames to drop/repeat
    horizontal_flip: bool = True           # Randomly flip left/right
    enabled: bool = True


# MediaPipe left↔right landmark index pairs for horizontal flip
_LR_PAIRS = [
    (11, 12), (13, 14), (15, 16),  # shoulder, elbow, wrist
    (17, 18), (19, 20), (21, 22),  # hands
    (23, 24), (25, 26), (27, 28),  # hip, knee, ankle
    (29, 30), (31, 32),            # heel, foot index
]


def augment_landmarks(
    sequence: np.ndarray,
    config: Optional[AugmentationConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Apply random augmentations to a pose landmark sequence.

    Args:
        sequence: Shape (T, 33, 4) — [x, y, z, visibility].
        config: Augmentation config (uses defaults if None).
        rng: NumPy random generator for reproducibility.

    Returns:
        Augmented sequence of the same shape.
    """
    if config is None:
        config = AugmentationConfig()
    if not config.enabled:
        return sequence.copy()
    if rng is None:
        rng = np.random.default_rng()

    aug = sequence.copy()

    # ── 1. Random scaling ─────────────────────────────────────────────────
    scale = rng.uniform(*config.scale_range)
    aug[:, :, :3] *= scale

    # ── 2. Random rotation around Y axis ──────────────────────────────────
    if config.rotation_range > 0:
        angle_deg = rng.uniform(-config.rotation_range, config.rotation_range)
        angle_rad = np.radians(angle_deg)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        # Rotation matrix for Y-axis rotation (affects X and Z)
        x_coords = aug[:, :, 0].copy()
        z_coords = aug[:, :, 2].copy()
        aug[:, :, 0] = cos_a * x_coords - sin_a * z_coords
        aug[:, :, 2] = sin_a * x_coords + cos_a * z_coords

    # ── 3. Gaussian noise ─────────────────────────────────────────────────
    if config.noise_std > 0:
        noise = rng.normal(0, config.noise_std, size=aug[:, :, :3].shape)
        aug[:, :, :3] += noise.astype(aug.dtype)

    # ── 4. Temporal jitter (drop/repeat random frames) ────────────────────
    if config.temporal_jitter_ratio > 0:
        T = aug.shape[0]
        n_jitter = max(1, int(T * config.temporal_jitter_ratio))
        for _ in range(n_jitter):
            idx = rng.integers(0, T)
            # Replace with a neighbour (repeat rather than drop to keep shape)
            neighbour = max(0, min(T - 1, idx + rng.choice([-1, 1])))
            aug[idx] = aug[neighbour]

    # ── 5. Horizontal flip ────────────────────────────────────────────────
    if config.horizontal_flip and rng.random() < 0.5:
        # Mirror X coordinate
        aug[:, :, 0] = 1.0 - aug[:, :, 0]
        # Swap left/right landmark pairs
        for l_idx, r_idx in _LR_PAIRS:
            aug[:, [l_idx, r_idx]] = aug[:, [r_idx, l_idx]]

    return aug


def augment_batch(
    sequences: np.ndarray,
    labels: np.ndarray,
    num_augmented: int = 1,
    config: Optional[AugmentationConfig] = None,
    seed: int = 42,
) -> tuple:
    """
    Augment an entire batch of sequences, concatenating originals + augmented.

    Args:
        sequences: Shape (N, T, 33, 4).
        labels: Shape (N,).
        num_augmented: How many augmented copies per original.
        config: Augmentation config.
        seed: Random seed.

    Returns:
        (augmented_sequences, augmented_labels) with shapes
        ((N * (1 + num_augmented)), T, 33, 4) and ((N * (1 + num_augmented)),).
    """
    rng = np.random.default_rng(seed)
    all_seqs = [sequences]
    all_labels = [labels]

    for _ in range(num_augmented):
        aug_seqs = np.stack([
            augment_landmarks(seq, config, rng) for seq in sequences
        ])
        all_seqs.append(aug_seqs)
        all_labels.append(labels.copy())

    return np.concatenate(all_seqs, axis=0), np.concatenate(all_labels, axis=0)


# ──────────────────────────────────────────────────────────────────────────────
# Self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Data augmentation — self-test")

    T, N = 30, 5
    seqs = np.random.rand(N, T, 33, 4).astype(np.float32)
    labels = np.array([0, 1, 2, 0, 1])

    aug_seqs, aug_labels = augment_batch(seqs, labels, num_augmented=2)
    print(f"Original:  seqs={seqs.shape}, labels={labels.shape}")
    print(f"Augmented: seqs={aug_seqs.shape}, labels={aug_labels.shape}")
    assert aug_seqs.shape[0] == N * 3
    assert aug_labels.shape[0] == N * 3

    # Single augment should change the data
    single = augment_landmarks(seqs[0])
    assert not np.array_equal(single, seqs[0]), "Augmented should differ from original"

    print("✅ PASSED")
