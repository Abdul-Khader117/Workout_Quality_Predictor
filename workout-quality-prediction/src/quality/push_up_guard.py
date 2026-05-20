"""
Trunk orientation guard for push-up spatial misclassification prevention.

The core insight: a push-up is a *horizontal* exercise. If the torso
(shoulder mid-point → hip mid-point vector) makes an angle greater than 45°
with the horizontal plane, the person is standing/seated — not doing a push-up.

Exported helpers
----------------
compute_trunk_angle(landmarks) → float
    Returns the angle (°) between the torso line and the horizontal.
    0° = perfectly horizontal (plank). 90° = fully vertical (standing).

is_standing(landmarks, threshold_deg=45.0) → bool
    Returns True if the user is too upright for push-up counting.

compute_torso_length(landmarks) → float
    Pixel-space diagonal distance from shoulder mid-point to hip mid-point,
    normalised to the [0, 1] coordinate space used by MediaPipe.
    Use this as a normalisation denominator when comparing keypoint distances
    (makes logic invariant to camera distance).
"""

import math
import numpy as np

# MediaPipe landmark indices (from angle_calculator.py for consistency)
_L_SHOULDER = 11
_R_SHOULDER = 12
_L_HIP = 23
_R_HIP = 24


def _midpoint(lm_a: np.ndarray, lm_b: np.ndarray) -> np.ndarray:
    """Return the 2-D midpoint (x, y) of two landmarks."""
    return np.array([(lm_a[0] + lm_b[0]) / 2.0, (lm_a[1] + lm_b[1]) / 2.0])


def compute_trunk_angle(landmarks: np.ndarray) -> float:
    """
    Compute the angle (°) of the torso relative to the horizontal.

    The torso vector runs from the *shoulder mid-point* to the *hip mid-point*.
    In MediaPipe's normalised image space, Y increases downward, so:
      - horizontal torso (plank)  → angle ≈ 0°
      - vertical torso (standing) → angle ≈ 90°

    Args:
        landmarks: Shape (33, 4) MediaPipe landmarks [x, y, z, visibility].

    Returns:
        Trunk angle in degrees [0°, 90°].
        Returns 90.0 (standing assumed) if landmarks are not visible.
    """
    l_shoulder = landmarks[_L_SHOULDER]
    r_shoulder = landmarks[_R_SHOULDER]
    l_hip = landmarks[_L_HIP]
    r_hip = landmarks[_R_HIP]

    # Require all four landmarks to be reasonably visible
    if (l_shoulder[3] < 0.4 or r_shoulder[3] < 0.4 or
            l_hip[3] < 0.4 or r_hip[3] < 0.4):
        return 90.0  # Safe default — assume standing

    shoulder_mid = _midpoint(l_shoulder, r_shoulder)
    hip_mid = _midpoint(l_hip, r_hip)

    # Torso vector: from shoulder to hip
    dx = hip_mid[0] - shoulder_mid[0]
    dy = hip_mid[1] - shoulder_mid[1]

    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 90.0

    # Angle with horizontal (atan2 gives the angle of the vector from +X axis)
    # We want the angle from horizontal, so we measure against the X-axis.
    angle_rad = math.atan2(abs(dy), abs(dx))
    return math.degrees(angle_rad)


def is_standing(landmarks: np.ndarray, threshold_deg: float = 45.0) -> bool:
    """
    Return True if the torso is too upright for push-up counting.

    Args:
        landmarks:     Shape (33, 4) MediaPipe landmarks.
        threshold_deg: Angle above which the user is classified as upright.
                       Default 45° is the industry-standard midpoint between
                       plank (~0°) and standing (~90°).

    Returns:
        True  → person is upright / standing / sitting → disable push-up counter.
        False → person is sufficiently horizontal → proceed with counting.
    """
    return compute_trunk_angle(landmarks) > threshold_deg


def compute_torso_length(landmarks: np.ndarray) -> float:
    """
    Compute the Euclidean distance between shoulder and hip mid-points
    in normalised [0, 1] MediaPipe coordinate space.

    Use this as a normalisation factor to make angular-threshold logic
    invariant to how far the user is standing from the camera.

    Args:
        landmarks: Shape (33, 4) MediaPipe landmarks.

    Returns:
        Torso length as a fraction of frame size.
        Returns 1.0 (neutral) if landmarks are missing.
    """
    l_shoulder = landmarks[_L_SHOULDER]
    r_shoulder = landmarks[_R_SHOULDER]
    l_hip = landmarks[_L_HIP]
    r_hip = landmarks[_R_HIP]

    if (l_shoulder[3] < 0.4 or r_shoulder[3] < 0.4 or
            l_hip[3] < 0.4 or r_hip[3] < 0.4):
        return 1.0  # Neutral — no normalisation applied

    shoulder_mid = _midpoint(l_shoulder, r_shoulder)
    hip_mid = _midpoint(l_hip, r_hip)

    length = math.sqrt(
        (hip_mid[0] - shoulder_mid[0]) ** 2 +
        (hip_mid[1] - shoulder_mid[1]) ** 2
    )
    return max(length, 1e-6)  # Prevent division-by-zero downstream
