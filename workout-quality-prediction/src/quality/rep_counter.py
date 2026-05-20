"""
Real-time repetition counter using hysteresis-based peak detection on joint angles.

Each exercise is mapped to a primary joint angle. The counter uses a state machine:
    IDLE  →  CONTRACTED (angle drops below low threshold)
          →  EXTENDED   (angle rises above high threshold)  →  rep counted

This avoids double-counting caused by noise or partial movements.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
from collections import deque
import logging
import cv2

from src.feature_extraction.angle_calculator import (
    calculate_joint_angles,
    LANDMARK_INDICES,
)
from src.quality.push_up_guard import is_standing, compute_trunk_angle

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Exercise-specific configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ExerciseAngleConfig:
    """Configuration for rep counting on a specific exercise."""
    angle_index: int          # Index into the 12-angle array from angle_calculator
    low_threshold: float      # Angle (°) below which we consider "contracted"
    high_threshold: float     # Angle (°) above which we consider "extended"
    use_min_angle: bool = True  # True → rep counted when angle goes LOW then HIGH
                                # (e.g. bicep curl: elbow bends then extends)


# Angle indices (matching order in angle_calculator.py):
#  0: L Hip-Shoulder-Elbow     1: R Hip-Shoulder-Elbow
#  2: L Shoulder-Elbow-Wrist   3: R Shoulder-Elbow-Wrist
#  4: L Hip-Knee-Ankle         5: R Hip-Knee-Ankle
#  6: L Shoulder-Hip-Knee      7: R Shoulder-Hip-Knee
#  8: L Knee-Ankle-Heel        9: R Knee-Ankle-Heel
# 10: L Ankle-Heel-Foot       11: R Ankle-Heel-Foot

EXERCISE_ANGLE_MAP: Dict[str, ExerciseAngleConfig] = {
    # Bicep curls: track RIGHT Shoulder-Elbow-Wrist angle (index 3)
    # "bicep_curls": ExerciseAngleConfig(
    #     angle_index=3,
    #     low_threshold=60.0,     # Fully contracted ≈ 30-60°
    #     high_threshold=140.0,   # Fully extended ≈ 140-170°
    #     use_min_angle=True,
    # ),
    # Barbell squat: track RIGHT Hip-Knee-Ankle angle (index 5)
    "barbell_squat": ExerciseAngleConfig(
        angle_index=5,
        low_threshold=90.0,     # Bottom of squat ≈ 70-90°
        high_threshold=160.0,   # Standing ≈ 160-175°
        use_min_angle=True,
    ),
    # Push-ups: track RIGHT Shoulder-Elbow-Wrist angle (index 3)
    # Thresholds tuned for biomechanical reality:
    #   DOWN  → elbow < 90°  (chest near floor)
    #   UP    → elbow > 160° (arms nearly straight, not requiring full lockout)
    # Combined with a trunk-angle guard (see update()) this prevents the
    # system from counting reps while the user is standing upright.
    "push_ups": ExerciseAngleConfig(
        angle_index=3,
        low_threshold=90.0,     # Bottom of push-up ≈ 60-90°  (was 70)
        high_threshold=160.0,   # Top of push-up ≈ 155-180°   (was 150)
        use_min_angle=True,
    ),
    # Deadlift: track RIGHT Shoulder-Hip-Knee angle (index 7)
    "deadlift": ExerciseAngleConfig(
        angle_index=7,
        low_threshold=110.0,     # Bent over ≈ 90-110°
        high_threshold=170.0,    # Standing ≈ 160-180°
        use_min_angle=True,
    ),
    # Overhead press: track RIGHT Hip-Shoulder-Elbow angle (index 1)
    # "overhead_press": ExerciseAngleConfig(
    #     angle_index=1,
    #     low_threshold=70.0,     # Arms at shoulder level ≈ 60-90°
    #     high_threshold=150.0,   # Arms fully extended ≈ 150-170°
    #     use_min_angle=True,
    # ),
}


# ──────────────────────────────────────────────────────────────────────────────
# State machine
# ──────────────────────────────────────────────────────────────────────────────

class _State:
    IDLE = "idle"
    CONTRACTED = "contracted"
    EXTENDED = "extended"


class RepCounter:
    """
    Real-time repetition counter.

    Usage::

        counter = RepCounter()
        for frame_landmarks in stream:
            count = counter.update(frame_landmarks, exercise_name)
            print(f"Reps: {count}")
    """

    def __init__(self, smoothing_window: int = 5):
        """
        Args:
            smoothing_window: Moving-average window size for angle smoothing.
        """
        self.smoothing_window = smoothing_window

        # Internal state
        self._state: str = _State.IDLE
        self._frames_in_state: int = 0
        self._count: int = 0
        self._current_exercise: Optional[str] = None
        self._angle_buffer: deque = deque(maxlen=smoothing_window)
        self._min_angle_in_rep: float = 180.0
        self._max_angle_in_rep: float = 0.0

        # Trunk-angle guard state
        self._is_standing: bool = False
        self._trunk_angle: float = 90.0

        # Explainability
        self.feedback_delay_frames: int = 15
        self._current_feedback: str = ""

    # ── public API ────────────────────────────────────────────────────────

    @property
    def count(self) -> int:
        return self._count

    def update(self, landmarks: np.ndarray, exercise_name: str) -> int:
        """
        Feed a single frame's landmarks and get back the running rep count.

        Args:
            landmarks: Shape (33, 4) — one frame of MediaPipe landmarks.
            exercise_name: Current classified exercise name (must be a key in
                           ``EXERCISE_ANGLE_MAP``).

        Returns:
            Current cumulative rep count.
        """
        # Reset on exercise change
        if exercise_name != self._current_exercise:
            self._switch_exercise(exercise_name)

        config = EXERCISE_ANGLE_MAP.get(exercise_name)
        if config is None:
            return self._count  # Unsupported exercise — do nothing

        # ── Trunk-angle guard (push-ups only) ────────────────────────────────
        # If the user is standing upright, disable the push-up counter and
        # reset the state machine so it doesn't mis-count when they eventually
        # drop into plank position.
        if exercise_name == "push_ups":
            self._trunk_angle = compute_trunk_angle(landmarks)
            self._is_standing = self._trunk_angle > 45.0
            if self._is_standing:
                # Reset state so there's no "pending" DOWN phase from standing
                if self._state != _State.IDLE:
                    self._state = _State.IDLE
                    self._angle_buffer.clear()
                    self._frames_in_state = 0
                return self._count
        else:
            self._is_standing = False
            self._trunk_angle = 90.0

        # Calculate all 12 angles for this frame
        angles = calculate_joint_angles(landmarks, check_visibility=True)
        angle_value = float(angles[config.angle_index])

        # Skip invalid angles (0.0 means missing landmark)
        if angle_value == 0.0:
            return self._count

        # Smooth the angle
        self._angle_buffer.append(angle_value)
        smoothed = float(np.mean(self._angle_buffer))

        # Track min/max in current rep
        self._min_angle_in_rep = min(self._min_angle_in_rep, smoothed)
        self._max_angle_in_rep = max(self._max_angle_in_rep, smoothed)

        # State machine transitions
        self._step(smoothed, config)

        return self._count

    def reset(self):
        """Reset counter to zero and clear state."""
        self._state = _State.IDLE
        self._frames_in_state = 0
        self._count = 0
        self._angle_buffer.clear()
        self._min_angle_in_rep = 180.0
        self._max_angle_in_rep = 0.0
        self._is_standing = False
        self._trunk_angle = 90.0
        self._current_feedback = ""
        logger.info("RepCounter reset")

    def get_current_angle(self) -> float:
        """Return the latest smoothed angle value (useful for UI)."""
        if len(self._angle_buffer) == 0:
            return 0.0
        return float(np.mean(self._angle_buffer))

    def get_rep_progress(self) -> float:
        """
        Return a 0-1 progress estimate through the current rep.
        Based on how far the angle has moved from extended→contracted→extended.
        """
        config = EXERCISE_ANGLE_MAP.get(self._current_exercise)
        if config is None or len(self._angle_buffer) == 0:
            return 0.0

        current = float(np.mean(self._angle_buffer))
        total_range = config.high_threshold - config.low_threshold
        if total_range <= 0:
            return 0.0

        if self._state == _State.IDLE:
            return 0.0
        elif self._state == _State.CONTRACTED:
            # Going down: progress 0→0.5
            progress_down = max(0, config.high_threshold - current) / total_range
            return min(0.5, progress_down * 0.5)
        else:  # EXTENDED
            # Going up: progress 0.5→1.0
            progress_up = max(0, current - config.low_threshold) / total_range
            return min(1.0, 0.5 + progress_up * 0.5)
            
    def get_feedback(self) -> str:
        """Return actionable form feedback based on the user's current state."""
        if not self._current_exercise or self._frames_in_state < self.feedback_delay_frames:
            return ""

        # Trunk-angle guard override — highest priority
        if self._current_exercise == "push_ups" and self._is_standing:
            return f"Get into plank position (trunk {self._trunk_angle:.0f}° — too upright)"

        if self._state == _State.IDLE:
            return "Get into starting position"
        elif self._state == _State.CONTRACTED:
            return "Extend fully!"
        elif self._state == _State.EXTENDED:
            return "Go deeper/contract more!"
        return ""
        
    def draw_feedback(self, frame: np.ndarray) -> np.ndarray:
        """
        Draws the rep count, progress bar, and feedback text onto the frame.
        We use a smaller font and translucent background to keep it subtle.
        """
        annotated = frame.copy()
        if not self._current_exercise:
            return annotated
            
        # Draw stats (Rep Count and Angle)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1
        
        progress = self.get_rep_progress()
        current_angle = self.get_current_angle()
        feedback = self.get_feedback()
        
        # Transparent overlay for background
        overlay = annotated.copy()
        cv2.rectangle(overlay, (10, 10), (320, 120), (30, 30, 30), -1)
        # Apply the overlay
        cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)
        
        # Text logic
        cv2.putText(annotated, f"Exercise: {self._current_exercise.title()}", (20, 35), font, font_scale, (255, 255, 255), thickness)
        cv2.putText(annotated, f"Reps: {self._count}", (20, 60), font, font_scale, (0, 255, 0), thickness+1)
        cv2.putText(annotated, f"Angle: {current_angle:.1f} deg", (20, 85), font, font_scale, (200, 200, 200), thickness)
        
        # Draw dynamic feedback text in yellow if active
        if feedback:
            cv2.putText(annotated, feedback, (20, 110), font, font_scale - 0.1, (0, 255, 255), thickness)
            
        # Draw progress bar at bottom of overlay box
        bar_x = 20
        bar_y = 115
        bar_w = 280
        bar_h = 5
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
        
        if progress > 0:
            cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + bar_h), (0, 255, 0), -1)
            
        return annotated

    # ── private helpers ───────────────────────────────────────────────────

    def _switch_exercise(self, exercise_name: str):
        """Handle switching to a different exercise."""
        if self._current_exercise is not None:
            logger.info(
                f"Exercise switched from {self._current_exercise} "
                f"({self._count} reps) to {exercise_name}"
            )
        self._current_exercise = exercise_name
        self.reset()

    def _step(self, angle: float, config: ExerciseAngleConfig):
        """Advance the state machine by one frame."""
        state_changed = False
        old_state = self._state

        if config.use_min_angle:
            # Standard pattern: extended → contracted → extended = 1 rep
            if self._state == _State.IDLE:
                if angle < config.low_threshold:
                    self._state = _State.CONTRACTED
                    state_changed = True
                elif angle > config.high_threshold:
                    # Start from extended position (most exercises)
                    self._state = _State.EXTENDED
                    state_changed = True

            elif self._state == _State.EXTENDED:
                if angle < config.low_threshold:
                    self._state = _State.CONTRACTED
                    state_changed = True

            elif self._state == _State.CONTRACTED:
                if angle > config.high_threshold:
                    self._state = _State.EXTENDED
                    self._count += 1
                    self._min_angle_in_rep = 180.0
                    self._max_angle_in_rep = 0.0
                    state_changed = True
                    logger.debug(
                        f"Rep #{self._count} completed "
                        f"(exercise={self._current_exercise}, angle={angle:.1f}°)"
                    )
                    
        if state_changed:
            self._frames_in_state = 0
            self._current_feedback = ""
        else:
            self._frames_in_state += 1


# ──────────────────────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("RepCounter — synthetic test")

    # Simulate 5 bicep-curl reps with a sinusoidal angle signal
    counter = RepCounter(smoothing_window=3)

    # Create fake landmarks array (33, 4)
    def _make_landmarks_with_elbow_angle(target_angle_deg: float) -> np.ndarray:
        """
        Build a minimal (33,4) array where the RIGHT Shoulder-Elbow-Wrist
        angle approximates *target_angle_deg*.
        """
        lm = np.zeros((33, 4), dtype=np.float32)
        lm[:, 3] = 1.0  # all visible

        # Place right shoulder, elbow, wrist in a 2-D plane
        # Shoulder at origin
        shoulder = np.array([0.5, 0.3, 0.0])
        elbow = np.array([0.5, 0.5, 0.0])  # straight down
        angle_rad = np.radians(target_angle_deg)
        wrist = elbow + 0.2 * np.array([np.sin(angle_rad), np.cos(angle_rad), 0.0])

        lm[12, :3] = shoulder   # right shoulder
        lm[14, :3] = elbow      # right elbow
        lm[16, :3] = wrist      # right wrist

        # Need right hip for angle pair 1 (Hip-Shoulder-Elbow)
        lm[24, :3] = [0.5, 0.7, 0.0]

        return lm

    # Simulate 5 reps: angle goes 160→40→160 for each rep
    num_reps = 5
    frames_per_half = 15
    for rep in range(num_reps):
        # Contraction phase
        for i in range(frames_per_half):
            angle = 160.0 - (120.0 * i / frames_per_half)
            lm = _make_landmarks_with_elbow_angle(angle)
            counter.update(lm, "bicep_curls")
        # Extension phase
        for i in range(frames_per_half):
            angle = 40.0 + (120.0 * i / frames_per_half)
            lm = _make_landmarks_with_elbow_angle(angle)
            counter.update(lm, "bicep_curls")

    print(f"Expected 5 reps, got {counter.count}")
    assert counter.count == 5, f"Rep count mismatch: {counter.count}"
    print("✅ PASSED")
