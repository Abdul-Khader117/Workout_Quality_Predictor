"""Tests for RepCounter - synthetic angle sequences."""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.quality.rep_counter import RepCounter
from src.feature_extraction.angle_calculator import calculate_joint_angles


def _make_curl_landmarks(target_elbow_angle_deg: float) -> np.ndarray:
    """
    Build (33,4) landmarks where the RIGHT Shoulder-Elbow-Wrist angle
    (index 3 in angle_calculator) equals approximately target_elbow_angle_deg.

    Layout (2-D in XY plane):
      - R shoulder at (0.5, 0.3)
      - R elbow at (0.5, 0.5)
      - R wrist placed so Shoulder-Elbow-Wrist angle = target
      - R hip at (0.5, 0.7)  (needed for Hip-Shoulder-Elbow angle)
    """
    lm = np.zeros((33, 4), dtype=np.float32)
    lm[:, 3] = 1.0  # all visible

    # Fixed positions
    lm[12, :3] = [0.5, 0.3, 0.0]   # R shoulder
    lm[14, :3] = [0.5, 0.5, 0.0]   # R elbow
    lm[24, :3] = [0.5, 0.7, 0.0]   # R hip

    # Place wrist so that the angle (shoulder -> elbow -> wrist) = target
    # Vector shoulder->elbow is (0, 0.2, 0) pointing downward in Y
    # We rotate another vector of length 0.2 by target_angle from that direction
    # The angle is measured between (shoulder - elbow) and (wrist - elbow)
    # shoulder - elbow = (0, -0.2, 0)  (pointing up)
    # We want wrist - elbow such that angle between them = target_elbow_angle_deg
    # Place wrist at elbow + 0.2 * (sin(angle), -cos(angle), 0) -- rotate from the
    # "up" direction (toward shoulder) by the target angle
    rad = np.radians(target_elbow_angle_deg)
    wrist_x = 0.5 + 0.2 * np.sin(rad)
    wrist_y = 0.5 - 0.2 * np.cos(rad)  # negative cos to rotate from "up"
    lm[16, :3] = [wrist_x, wrist_y, 0.0]  # R wrist

    # Mirror for left side (set valid landmarks so symmetry checks don't fail)
    lm[11, :3] = [0.5, 0.3, 0.0]   # L shoulder
    lm[13, :3] = [0.5, 0.5, 0.0]   # L elbow
    lm[15, :3] = [0.5 - 0.2 * np.sin(rad), wrist_y, 0.0]  # L wrist
    lm[23, :3] = [0.5, 0.7, 0.0]   # L hip

    return lm


def _verify_angle_at_target():
    """Quick sanity: verify our geometry produces the right angles."""
    for target in [30.0, 60.0, 90.0, 140.0, 170.0]:
        lm = _make_curl_landmarks(target)
        angles = calculate_joint_angles(lm, check_visibility=True)
        actual = angles[3]  # R Shoulder-Elbow-Wrist
        diff = abs(actual - target)
        assert diff < 2.0, (
            f"Geometry check failed: target={target:.0f}, actual={actual:.1f}"
        )


def test_bicep_curl_5_reps():
    _verify_angle_at_target()

    counter = RepCounter(smoothing_window=3)
    frames_per_half = 20

    for _ in range(5):
        # Extension -> Contraction (angle goes from 160 -> 40)
        for i in range(frames_per_half):
            angle = 160.0 - (120.0 * i / (frames_per_half - 1))
            lm = _make_curl_landmarks(angle)
            counter.update(lm, "bicep_curls")
        # Contraction -> Extension (angle goes from 40 -> 160)
        for i in range(frames_per_half):
            angle = 40.0 + (120.0 * i / (frames_per_half - 1))
            lm = _make_curl_landmarks(angle)
            counter.update(lm, "bicep_curls")

    assert counter.count == 5, f"Expected 5, got {counter.count}"


def test_reset():
    counter = RepCounter()
    counter._count = 10
    counter.reset()
    assert counter.count == 0


def test_exercise_switch_resets():
    counter = RepCounter(smoothing_window=3)
    for i in range(20):
        angle = 160.0 - (120.0 * i / 19)
        counter.update(_make_curl_landmarks(angle), "bicep_curls")
    counter.update(_make_curl_landmarks(160), "push_ups")
    assert counter.count == 0


def test_unsupported_exercise():
    counter = RepCounter()
    lm = np.zeros((33, 4), dtype=np.float32)
    lm[:, 3] = 1.0
    count = counter.update(lm, "unknown_exercise")
    assert count == 0


if __name__ == "__main__":
    test_bicep_curl_5_reps()
    test_reset()
    test_exercise_switch_resets()
    test_unsupported_exercise()
    print("PASSED: All rep_counter tests")
