import numpy as np
import cv2
import logging
from typing import Optional, Dict, Tuple
from collections import deque

from src.feature_extraction.angle_calculator import calculate_joint_angles
from src.quality.push_up_guard import compute_trunk_angle, is_standing

logger = logging.getLogger(__name__)

# Map exercise to (Left Angle Index, Right Angle Index)
ADAPTIVE_EXERCISE_MAP: Dict[str, Tuple[int, int]] = {
    "barbell_squat": (4, 5),    # Hip-Knee-Ankle
    "push_ups": (2, 3),         # Shoulder-Elbow-Wrist
    "deadlift": (6, 7),         # Shoulder-Hip-Knee 
    # "bicep_curls": (2, 3),      # Shoulder-Elbow-Wrist (Hidden)
    # "overhead_press": (0, 1),   # Hip-Shoulder-Elbow (Hidden)
}

class AdaptiveRepCounter:
    """
    Robust repetition counter using side-agnostic Exponential Moving Average (EMA)
    and dynamic Peak Detection (Prominence).

    The EMA alpha has been reduced to 0.2 (from 0.4) so that each new reading
    contributes only 20% weight, giving the filter more inertia against
    single-frame spikes. This works in concert with the One Euro Filter that
    is applied upstream in PoseEstimator.process_frame().
    """

    def __init__(self, prominence_threshold: float = 20.0, ema_alpha: float = 0.2):
        # According to MediaPipe repetition counting guidelines, applying a robust hysteresis margin 
        # (prominence) between state entries and exits prevents phantom counts.
        self.prominence = prominence_threshold
        self.ema_alpha = ema_alpha
        
        # Debouncing variables to prevent flickering resets
        self._consecutive_predictions = 0
        self._pending_exercise = None
        self._count = 0
        self._current_exercise: Optional[str] = None
        
        self.reset_state_only()

    def reset(self):
        """Full reset for API compatibility."""
        self._count = 0
        self._current_exercise = None
        self._pending_exercise = None
        self._consecutive_predictions = 0
        self.reset_state_only()

    def reset_state_only(self):
        """Resets the state machine without wiping the rep count or exercise."""
        self._state = "IDLE"
        self._frames_in_state = 0

        # EMA filters for angles
        self._current_left_angle = 180.0
        self._current_right_angle = 180.0

        # Variance tracking for left vs right
        self._left_buffer = deque(maxlen=30)
        self._right_buffer = deque(maxlen=30)
        self._active_side = "right"  # Default

        # Dynamic peaks
        self.local_max = 0.0
        self.local_min = 180.0

        # Trunk-angle guard (push-ups only)
        self._is_standing: bool = False
        self._trunk_angle: float = 90.0

        self._current_feedback = ""
        logger.info("AdaptiveRepCounter reset")

    @property
    def count(self) -> int:
        return self._count

    def update(self, landmarks: np.ndarray, exercise_name: str) -> int:
        # Debounce logic: Only switch exercise if we see it 5 times in a row
        if exercise_name != self._current_exercise:
            if exercise_name == self._pending_exercise:
                self._consecutive_predictions += 1
                if self._consecutive_predictions >= 5:
                    if self._current_exercise is not None:
                        logger.info(f"Switched from {self._current_exercise} to {exercise_name}")
                    self._current_exercise = exercise_name
                    self._count = 0  # Only reset count when we confidently switch
                    self.reset_state_only()
            else:
                self._pending_exercise = exercise_name
                self._consecutive_predictions = 1
            return self._count
        else:
            self._consecutive_predictions = 0

        if exercise_name not in ADAPTIVE_EXERCISE_MAP:
            return self._count

        # ── Trunk-angle guard (push-ups only) ──────────────────────────────
        if exercise_name == "push_ups":
            self._trunk_angle = compute_trunk_angle(landmarks)
            self._is_standing = self._trunk_angle > 45.0
            if self._is_standing:
                if self._state != "IDLE":
                    self._state = "IDLE"
                    self._frames_in_state = 0
                return self._count
        else:
            self._is_standing = False
            self._trunk_angle = 90.0

        left_idx, right_idx = ADAPTIVE_EXERCISE_MAP[exercise_name]
        angles = calculate_joint_angles(landmarks, check_visibility=True)
        
        raw_left = float(angles[left_idx])
        raw_right = float(angles[right_idx])

        # Ignore totally invisible frames
        if raw_left == 0.0 and raw_right == 0.0:
            return self._count
            
        # Apply Exponential Moving Average
        if raw_left > 0.0:
            self._current_left_angle = (self.ema_alpha * raw_left) + ((1 - self.ema_alpha) * self._current_left_angle)
            self._left_buffer.append(self._current_left_angle)
            
        if raw_right > 0.0:
            self._current_right_angle = (self.ema_alpha * raw_right) + ((1 - self.ema_alpha) * self._current_right_angle)
            self._right_buffer.append(self._current_right_angle)
            
        # Determine active side by looking at variance in the buffer
        left_var = np.var(list(self._left_buffer)) if len(self._left_buffer) > 1 else 0
        right_var = np.var(list(self._right_buffer)) if len(self._right_buffer) > 1 else 0
        
        self._active_side = "left" if left_var > right_var else "right"
        active_angle = self._current_left_angle if self._active_side == "left" else self._current_right_angle
        
        # The core peak-detection logic
        self._step(active_angle)

        return self._count
        
    def _step(self, active_angle: float):
        state_changed = False
        
        # Constantly track local peaks and valleys
        self.local_max = max(self.local_max, active_angle)
        self.local_min = min(self.local_min, active_angle)

        if self._state in ["IDLE", "EXTENDED"]:
            # Drop from peak by the prominence threshold
            if active_angle < (self.local_max - self.prominence):
                self._state = "CONTRACTED"
                self.local_min = active_angle  # Reset valley detector
                state_changed = True

        elif self._state == "CONTRACTED":
            # Rise from valley by the prominence threshold
            if active_angle > (self.local_min + self.prominence):
                self._state = "EXTENDED"
                self._count += 1
                self.local_max = active_angle  # Reset peak detector
                state_changed = True
                
        if state_changed:
            self._frames_in_state = 0
            self._current_feedback = ""
        else:
            self._frames_in_state += 1

    def get_current_angle(self) -> float:
        return self._current_left_angle if self._active_side == "left" else self._current_right_angle

    def get_rep_progress(self) -> float:
        """Estimate 0-1 progress using our local min/max."""
        if self._state == "IDLE":
            return 0.0
            
        angle = self.get_current_angle()
        range_so_far = self.local_max - self.local_min
        if range_so_far <= 0:
            return 0.0
            
        if self._state == "CONTRACTED":
            # Going down (angle shrinking). Relative to max.
            # Once we hit max - prominence, we entered CONTRACTED.
            # We treat max -> (max - prominence) as the first 50%.
            progress = (self.local_max - angle) / max(self.prominence, range_so_far)
            return min(0.5, progress * 0.5)
        else:
            # Going up (angle growing). Relative to min.
            progress = (angle - self.local_min) / max(self.prominence, range_so_far)
            return min(1.0, 0.5 + progress * 0.5)

    def get_feedback(self) -> str:
        if not self._current_exercise:
            return ""
            
        # Continuous Contextual Feedback
        if self._state == "IDLE":
            if self._current_exercise == "push_ups":
                return "Get into plank -> Lower body"
            elif self._current_exercise == "barbell_squat":
                return "Stand straight -> Lower hips"
            elif self._current_exercise == "deadlift":
                return "Stand straight -> Hinge hips"
            return "Get into starting position"
            
        elif self._state == "EXTENDED":
            if self._current_exercise == "push_ups":
                return "Go down! (Bend elbows)"
            elif self._current_exercise == "barbell_squat":
                return "Squat down! (Bend knees)"
            elif self._current_exercise == "deadlift":
                return "Hinge down! (Push hips back)"
            return "Go deeper/contract more!"
            
        elif self._state == "CONTRACTED":
            if self._current_exercise == "push_ups":
                return "Push Up! (Extend arms)"
            elif self._current_exercise == "barbell_squat":
                return "Stand Up! (Extend knees)"
            elif self._current_exercise == "deadlift":
                return "Stand Up! (Thrust hips forward)"
            return "Extend fully!"
            
        return ""

    def draw_feedback(self, frame: np.ndarray) -> np.ndarray:
        annotated = frame.copy()
        if not self._current_exercise:
            return annotated
            
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1
        
        progress = self.get_rep_progress()
        current_angle = self.get_current_angle()
        feedback = self.get_feedback()
        side_text = "Left" if self._active_side == "left" else "Right"
        
        overlay = annotated.copy()
        cv2.rectangle(overlay, (10, 10), (320, 140), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)
        
        cv2.putText(annotated, f"Exercise (ADAPTIVE): {self._current_exercise.title()}", (20, 35), font, font_scale, (255, 255, 255), thickness)
        cv2.putText(annotated, f"Reps: {self._count} [{side_text} side]", (20, 60), font, font_scale, (0, 255, 0), thickness+1)
        cv2.putText(annotated, f"Angle: {current_angle:.1f} deg", (20, 85), font, font_scale, (200, 200, 200), thickness)
        
        if feedback:
            cv2.putText(annotated, feedback, (20, 110), font, font_scale - 0.1, (0, 255, 255), thickness)
            
        bar_x, bar_y, bar_w, bar_h = 20, 125, 280, 5
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
        if progress > 0:
            cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + bar_h), (0, 255, 0), -1)
            
        return annotated
