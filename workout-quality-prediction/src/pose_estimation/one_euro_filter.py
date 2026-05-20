"""
One Euro Filter — adaptive low-pass filter for smoothing noisy signals.

Reference:
    Casiez, G., Roussel, N., Vogel, D. (2012).
    "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in
    Interactive Systems." CHI 2012.

The key insight: use a HIGH cutoff frequency when the signal changes quickly
(intentional movement), and a LOW cutoff when it's near-static (jitter).

This prevents the "smearing" artifacts of a plain moving-average while still
suppressing high-frequency noise during hold phases.

Usage::

    # One filter per scalar channel
    f = OneEuroFilter(freq=30.0, min_cutoff=1.0, beta=0.007, d_cutoff=1.0)
    smoothed = f(raw_value)

    # Convenience: filter all 33 landmarks × 3 coords simultaneously
    lm_filter = LandmarkFilter(num_landmarks=33, freq=30.0)
    smoothed_landmarks = lm_filter(raw_landmarks_33x4)
"""

import math
import numpy as np
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# Low-level scalar filter
# ──────────────────────────────────────────────────────────────────────────────

class _LowPassFilter:
    """Simple exponential (first-order) low-pass filter."""

    def __init__(self, alpha: float = 0.5):
        self._alpha = alpha
        self._y: Optional[float] = None
        self._dy: Optional[float] = None

    def apply(self, x: float, alpha: Optional[float] = None) -> float:
        a = alpha if alpha is not None else self._alpha
        if self._y is None:
            self._y = x
        else:
            self._y = a * x + (1.0 - a) * self._y
        return self._y

    @property
    def last_value(self) -> Optional[float]:
        return self._y


class OneEuroFilter:
    """
    Scalar One Euro Filter.

    Args:
        freq:       Sampling frequency in Hz (e.g., 30 for a 30fps stream).
        min_cutoff: Minimum cutoff frequency (Hz). Lower → more smoothing when still.
                    Typical range: 0.5 – 2.0.
        beta:       Speed coefficient. Higher → less lag during fast motion.
                    Typical range: 0.0 – 0.1.
        d_cutoff:   Cutoff for the derivative (speed estimate). Usually 1.0.
    """

    def __init__(
        self,
        freq: float = 30.0,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ):
        self._freq = max(freq, 1e-6)
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_time: Optional[float] = None

    # ------------------------------------------------------------------

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        """Convert cutoff frequency (Hz) to EWM alpha."""
        te = 1.0 / freq
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float, timestamp: Optional[float] = None) -> float:
        """
        Filter a new sample.

        Args:
            x:         Raw signal value.
            timestamp: Optional wall-clock time (seconds). If None, use internal
                       frame counter (assumes constant ``freq``).

        Returns:
            Smoothed signal value.
        """
        # Update frequency estimate if timestamp is provided
        if timestamp is not None and self._last_time is not None:
            dt = timestamp - self._last_time
            if dt > 0:
                self._freq = 1.0 / dt
        if timestamp is not None:
            self._last_time = timestamp

        # Estimate derivative
        prev = self._x_filter.last_value
        dx = 0.0 if prev is None else (x - prev) * self._freq
        edx = self._dx_filter.apply(dx, self._alpha(self._d_cutoff, self._freq))

        # Adaptive cutoff: increases with speed → less lag during motion
        cutoff = self._min_cutoff + self._beta * abs(edx)

        return self._x_filter.apply(x, self._alpha(cutoff, self._freq))

    def reset(self):
        """Clear filter state (call when re-starting a session)."""
        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_time = None


# ──────────────────────────────────────────────────────────────────────────────
# Vectorised multi-landmark filter
# ──────────────────────────────────────────────────────────────────────────────

class LandmarkFilter:
    """
    Applies a One Euro Filter independently to each (x, y, z) coordinate of
    all MediaPipe pose landmarks.

    The visibility channel (index 3) is intentionally **not filtered** because
    it is a binary-like confidence score, not a continuous signal.

    Args:
        num_landmarks: Total landmark count (33 for MediaPipe Pose).
        freq:          Camera / processing FPS.
        min_cutoff:    1€ min_cutoff — increase to allow more smoothing.
        beta:          1€ beta — decrease to smooth faster motions more.
        d_cutoff:      Derivative low-pass cutoff (usually 1.0).
    """

    def __init__(
        self,
        num_landmarks: int = 33,
        freq: float = 30.0,
        min_cutoff: float = 1.5,
        beta: float = 0.005,
        d_cutoff: float = 1.0,
    ):
        self._num_landmarks = num_landmarks
        # One filter per landmark × 3 spatial coordinates
        self._filters: list[list[OneEuroFilter]] = [
            [
                OneEuroFilter(freq=freq, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
                for _ in range(3)  # x, y, z
            ]
            for _ in range(num_landmarks)
        ]

    def __call__(
        self,
        landmarks: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> np.ndarray:
        """
        Filter a (33, 4) landmarks array in-place and return the smoothed copy.

        Args:
            landmarks: Shape (N, 4) with columns [x, y, z, visibility].
            timestamp: Optional wall-clock time in seconds.

        Returns:
            Filtered landmarks array of the same shape.
        """
        if landmarks is None:
            return landmarks

        smoothed = landmarks.copy()
        for i in range(min(self._num_landmarks, landmarks.shape[0])):
            for coord in range(3):  # x, y, z only
                smoothed[i, coord] = self._filters[i][coord](
                    float(landmarks[i, coord]), timestamp
                )
        return smoothed

    def reset(self):
        """Reset all filters (call at session start)."""
        for landmark_filters in self._filters:
            for f in landmark_filters:
                f.reset()
