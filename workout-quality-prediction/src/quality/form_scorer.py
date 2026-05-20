"""
Rule-based exercise form scorer.

Evaluates exercise form in real-time by checking biomechanical heuristics
(depth, alignment, symmetry, etc.) against each exercise's ideal ranges.
Returns a composite score (0–100) and a list of actionable feedback strings.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from collections import deque
import logging
from collections import deque, Counter

from src.feature_extraction.angle_calculator import (
    calculate_joint_angles,
    calculate_angle,
    LANDMARK_INDICES,
)
from src.quality.push_up_guard import is_standing

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Data models
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FormFeedback:
    """Result of a single-frame or rep-averaged form evaluation."""
    score: float = 100.0            # 0–100
    issues: List[str] = field(default_factory=list)
    details: Dict[str, float] = field(default_factory=dict)
    danger_landmarks: List[List[float]] = field(default_factory=list) # List of [x, y] coordinates

    def __repr__(self):
        status = "✅" if self.score >= 75 else ("⚠️" if self.score >= 50 else "❌")
        return f"{status} FormScore={self.score:.0f} issues={self.issues} danger={len(self.danger_landmarks)}"


# ──────────────────────────────────────────────────────────────────────────────
# Per-exercise scoring functions
# ──────────────────────────────────────────────────────────────────────────────

def _score_bicep_curls(landmarks: np.ndarray, angles: np.ndarray) -> FormFeedback:
    """
    Bicep curl form checks:
    1. Elbow stability — elbow X should stay close to hip X (no swinging).
    2. Full range of motion — Shoulder-Elbow-Wrist angle should reach < 50°.
    3. Upper arm alignment — Hip-Shoulder-Elbow angle shouldn't deviate too much.
    """
    fb = FormFeedback(score=100.0)

    # --- Check 1: Elbow stability (don't swing arms) ---
    r_elbow = landmarks[LANDMARK_INDICES['right_elbow']]
    r_hip = landmarks[LANDMARK_INDICES['right_hip']]
    l_elbow = landmarks[LANDMARK_INDICES['left_elbow']]
    l_hip = landmarks[LANDMARK_INDICES['left_hip']]

    # Horizontal drift: elbow X vs hip X (normalised coords)
    r_drift = abs(r_elbow[0] - r_hip[0])
    l_drift = abs(l_elbow[0] - l_hip[0])
    avg_drift = (r_drift + l_drift) / 2

    if avg_drift > 0.12:
        penalty = min(25, (avg_drift - 0.12) * 250)
        fb.score -= penalty
        fb.issues.append("Keep elbows close to body")
    fb.details['elbow_drift'] = float(avg_drift)

    # --- Check 2: Upper arm stays relatively still ---
    r_upper_arm_angle = angles[1]  # R Hip-Shoulder-Elbow
    if r_upper_arm_angle > 45:
        penalty = min(20, (r_upper_arm_angle - 45) * 0.8)
        fb.score -= penalty
        fb.issues.append("Don't swing upper arm")
        # Swinging indicates low back usage/momentum
        if r_upper_arm_angle > 60:
            fb.danger_landmarks.append(r_hip[:2].tolist())
    fb.details['upper_arm_angle'] = float(r_upper_arm_angle)

    # --- Check 3: Symmetry ---
    l_curl_angle = angles[2]  # L Shoulder-Elbow-Wrist
    r_curl_angle = angles[3]  # R Shoulder-Elbow-Wrist
    if l_curl_angle > 0 and r_curl_angle > 0:
        asymmetry = abs(l_curl_angle - r_curl_angle)
        if asymmetry > 25:
            penalty = min(15, (asymmetry - 25) * 0.6)
            fb.score -= penalty
            fb.issues.append("Keep arms symmetrical")
        fb.details['arm_asymmetry'] = float(asymmetry)

    fb.score = max(0, fb.score)
    return fb


def _score_barbell_squat(landmarks: np.ndarray, angles: np.ndarray) -> FormFeedback:
    """
    Barbell squat form checks:
    1. Depth — Hip-Knee-Ankle angle should reach ≤ 90° for proper depth.
    2. Knee tracking — knees shouldn't go too far past toes (X comparison).
    3. Back straightness — Shoulder-Hip-Knee angle should be > 150° (upright torso).
    4. Symmetry — left/right knee angles should be close.
    """
    fb = FormFeedback(score=100.0)

    # --- Check 1: Squat depth ---
    r_knee_angle = angles[5]  # R Hip-Knee-Ankle
    l_knee_angle = angles[4]  # L Hip-Knee-Ankle
    avg_knee = (r_knee_angle + l_knee_angle) / 2 if (r_knee_angle > 0 and l_knee_angle > 0) else max(r_knee_angle, l_knee_angle)

    if avg_knee > 0:
        if avg_knee > 120:
            penalty = min(30, (avg_knee - 120) * 1.0)
            fb.score -= penalty
            fb.issues.append("Go deeper — break parallel")
        fb.details['knee_angle'] = float(avg_knee)

    # --- Check 2: Knee over toe ---
    r_hip = landmarks[LANDMARK_INDICES['right_hip']]
    r_knee = landmarks[LANDMARK_INDICES['right_knee']]
    r_ankle = landmarks[LANDMARK_INDICES['right_ankle']]
    r_toe = landmarks[LANDMARK_INDICES['right_foot_index']]

    if r_knee[3] > 0.5 and r_ankle[3] > 0.5 and r_toe[3] > 0.5:
        # In normalised coords, if knee X goes past toe X significantly
        knee_past_toe = r_knee[0] - r_toe[0]
        # Sign depends on which direction the person faces; use absolute
        if abs(knee_past_toe) > 0.08:
            penalty = min(20, abs(knee_past_toe) * 150)
            fb.score -= penalty
            fb.issues.append("Don't let knees go past toes")
        fb.details['knee_past_toe'] = float(knee_past_toe)

    # --- Check 3: Back straightness ---
    r_back_angle = angles[7]  # R Shoulder-Hip-Knee
    if r_back_angle > 0:
        if r_back_angle < 140:
            penalty = min(25, (140 - r_back_angle) * 0.8)
            fb.score -= penalty
            fb.issues.append("Keep back straight — don't lean forward")
            if r_back_angle < 130:
                fb.danger_landmarks.append(r_hip[:2].tolist())
        fb.details['back_angle'] = float(r_back_angle)

    # --- Check 4: Symmetry ---
    if l_knee_angle > 0 and r_knee_angle > 0:
        asym = abs(l_knee_angle - r_knee_angle)
        if asym > 15:
            penalty = min(10, (asym - 15) * 0.5)
            fb.score -= penalty
            fb.issues.append("Keep weight evenly distributed")
        fb.details['knee_asymmetry'] = float(asym)

    fb.score = max(0, fb.score)
    return fb


def _score_push_ups(landmarks: np.ndarray, angles: np.ndarray) -> FormFeedback:
    """
    Push-up form checks:
    1. Body alignment — shoulder, hip, ankle should be roughly linear.
    2. Depth — elbow angle should reach < 90° at bottom.
    3. Elbow flare — elbows shouldn't flare out excessively (> 75°).
    """
    fb = FormFeedback(score=100.0)

    # Landmarks for reference
    r_shoulder = landmarks[LANDMARK_INDICES['right_shoulder']]
    r_hip = landmarks[LANDMARK_INDICES['right_hip']]
    r_elbow = landmarks[LANDMARK_INDICES['right_elbow']]
    r_ankle = landmarks[LANDMARK_INDICES['right_ankle']]
    l_shoulder = landmarks[LANDMARK_INDICES['left_shoulder']]
    l_hip = landmarks[LANDMARK_INDICES['left_hip']]
    l_elbow = landmarks[LANDMARK_INDICES['left_elbow']]

    # --- Check 1: Body alignment (plank position) ---
    if r_shoulder[3] > 0.5 and r_hip[3] > 0.5 and r_ankle[3] > 0.5:
        # Shoulder-Hip-Ankle should be close to 180° for a straight body
        body_angle = calculate_angle(r_shoulder[:3], r_hip[:3], r_ankle[:3])
        if body_angle < 160:
            penalty = min(30, (160 - body_angle) * 1.0)
            fb.score -= penalty
            fb.issues.append("Keep hips up — maintain plank")
            # Only flag as 'danger' if significantly out of alignment
            if body_angle < 150:
                fb.danger_landmarks.append(r_hip[:2].tolist())
        fb.details['body_alignment_angle'] = float(body_angle)

    # --- Check 2: Depth ---
    r_elbow_angle = angles[3]  # R Shoulder-Elbow-Wrist
    if r_elbow_angle > 0:
        if r_elbow_angle > 110:
            penalty = min(20, (r_elbow_angle - 110) * 0.8)
            fb.score -= penalty
            # Only add to issues, depth is a quality issue but flare is a "danger" issue for overlay
            fb.issues.append("Go lower — chest to floor")
        fb.details['elbow_angle'] = float(r_elbow_angle)

    # --- Check 3: Elbow flare (Biomechanical Validation) ---
    # Angle between upper arm (S->E) and torso (S->H)
    # Using Right side as primary reference
    if r_shoulder[3] > 0.5 and r_hip[3] > 0.5 and r_elbow[3] > 0.5:
        flare_angle = calculate_angle(r_hip[:3], r_shoulder[:3], r_elbow[:3])
        if flare_angle > 75:
            penalty = min(30, (flare_angle - 75) * 1.5)
            fb.score -= penalty
            fb.issues.append("Tuck elbows! Flare > 75° puts shoulders at risk.")
            fb.danger_landmarks.append(r_shoulder[:2].tolist())
            fb.danger_landmarks.append(r_elbow[:2].tolist())
        fb.details['flare_angle_r'] = float(flare_angle)

    if l_shoulder[3] > 0.5 and l_hip[3] > 0.5 and l_elbow[3] > 0.5:
        flare_angle_l = calculate_angle(l_hip[:3], l_shoulder[:3], l_elbow[:3])
        if flare_angle_l > 75:
            fb.danger_landmarks.append(l_shoulder[:2].tolist())
            fb.danger_landmarks.append(l_elbow[:2].tolist())
        fb.details['flare_angle_l'] = float(flare_angle_l)

    fb.score = max(0, fb.score)
    return fb


def _score_overhead_press(landmarks: np.ndarray, angles: np.ndarray) -> FormFeedback:
    """
    Overhead press form checks:
    1. Lockout — arms should reach full extension (Hip-Shoulder-Elbow > 160°).
    2. Symmetry — both arms should be at similar angles at top.
    3. Core stability — torso shouldn't lean back excessively.
    """
    fb = FormFeedback(score=100.0)

    # --- Check 1: Lockout at top ---
    r_press_angle = angles[1]  # R Hip-Shoulder-Elbow
    l_press_angle = angles[0]  # L Hip-Shoulder-Elbow
    avg_press = (r_press_angle + l_press_angle) / 2 if (r_press_angle > 0 and l_press_angle > 0) else max(r_press_angle, l_press_angle)

    if avg_press > 0 and avg_press > 120:
        # We're near the top of the press
        r_elbow_angle = angles[3]  # R Shoulder-Elbow-Wrist
        if r_elbow_angle > 0 and r_elbow_angle < 160:
            penalty = min(20, (160 - r_elbow_angle) * 0.7)
            fb.score -= penalty
            fb.issues.append("Fully extend arms at top")
        fb.details['lockout_angle'] = float(r_elbow_angle)

    # --- Check 2: Arm symmetry ---
    if l_press_angle > 0 and r_press_angle > 0:
        asym = abs(l_press_angle - r_press_angle)
        if asym > 20:
            penalty = min(15, (asym - 20) * 0.6)
            fb.score -= penalty
            fb.issues.append("Press evenly with both arms")
        fb.details['press_asymmetry'] = float(asym)

    # --- Check 3: Core stability (don't lean back) ---
    r_back_angle = angles[7]  # R Shoulder-Hip-Knee
    if r_back_angle > 0:
        if r_back_angle < 155:
            penalty = min(20, (155 - r_back_angle) * 0.8)
            fb.score -= penalty
            fb.issues.append("Keep core tight — don't lean back")
        fb.details['back_lean_angle'] = float(r_back_angle)

    fb.score = max(0, fb.score)
    return fb


def _score_deadlift(landmarks: np.ndarray, angles: np.ndarray) -> FormFeedback:
    """
    Deadlift form checks:
    1. Back straightness - Shoulder-Hip-Knee should not round over.
    2. Spine Angle Deviation - line from S to H should remain stable.
    """
    fb = FormFeedback(score=100.0)
    
    # Landmarks
    r_shoulder = landmarks[LANDMARK_INDICES['right_shoulder']]
    r_hip = landmarks[LANDMARK_INDICES['right_hip']]
    r_knee = landmarks[LANDMARK_INDICES['right_knee']]

    # 1. Back straightness (no rounding / S-H-K angle)
    r_back_angle = angles[7]  # R Shoulder-Hip-Knee
    if r_back_angle > 0:
        # A "straight" deadlift back is ideally ~180° relative to hips (depending on phase)
        # But rounding is usually a deviation from the neutral spine.
        # We use a threshold for excessive rounding.
        if r_back_angle < 145:
            deviation = 145 - r_back_angle
            penalty = min(30, deviation * 1.5)
            fb.score -= penalty
            fb.issues.append("Keep your back straight! Spine rounding detected.")
            
            # Highlight lower back (Hip area) - only if deviation is significant
            if deviation > 15 and r_hip[3] > 0.5:
                fb.danger_landmarks.append(r_hip[:2].tolist())
        fb.details['back_angle'] = float(r_back_angle)
        
    # Validation of "Spine Angle" deviation (> 15°)
    # For a real implementation, we'd compare to the start-of-rep angle.
    # Here we'll treat 160°+ as "safe" and 15° deviation from safe as "danger".
    if r_back_angle > 0 and r_back_angle < 130: # 145 - 15 = 130
        fb.issues.append("CRITICAL: Severe spine rounding! Risk of injury.")
        if r_shoulder[3] > 0.5:
            fb.danger_landmarks.append(r_shoulder[:2].tolist())

    fb.score = max(0, fb.score)
    return fb


# ──────────────────────────────────────────────────────────────────────────────
# Scorer registry
# ──────────────────────────────────────────────────────────────────────────────

_SCORERS: Dict[str, Callable[[np.ndarray, np.ndarray], FormFeedback]] = {
    # "bicep_curls": _score_bicep_curls,
    "barbell_squat": _score_barbell_squat,
    "push_ups": _score_push_ups,
    "deadlift": _score_deadlift,
    # "overhead_press": _score_overhead_press,
}


# ──────────────────────────────────────────────────────────────────────────────
# Main FormScorer class
# ──────────────────────────────────────────────────────────────────────────────

class FormScorer:
    """
    Evaluates exercise form in real-time.

    Usage::

        scorer = FormScorer()
        for frame_landmarks in stream:
            feedback = scorer.score(frame_landmarks, "barbell_squat")
            print(feedback.score, feedback.issues)
    """

    def __init__(self, smoothing_window: int = 15):
        """
        Args:
            smoothing_window: Number of frames to average scores over.
        """
        self.smoothing_window = smoothing_window
        self._score_buffer: deque = deque(maxlen=smoothing_window)
        self._current_exercise: Optional[str] = None
        self._last_feedback: FormFeedback = FormFeedback()
        
        # Temporal smoothing for danger landmarks: store a history of pts
        # Key is landmark index (stringified [x, y] rounded to 3 dec) or just indices if we had them.
        # Simpler: just store the list of landmarks from last N frames.
        self._danger_history: deque = deque(maxlen=smoothing_window)

    def score(self, landmarks: np.ndarray, exercise_name: str) -> FormFeedback:
        """
        Score form for a single frame.

        Args:
            landmarks: Shape (33, 4) — one frame of MediaPipe landmarks.
            exercise_name: Current classified exercise name.

        Returns:
            FormFeedback with smoothed score and latest issues.
        """
        # Reset buffer on exercise change
        if exercise_name != self._current_exercise:
            self._current_exercise = exercise_name
            self._score_buffer.clear()
            self._danger_history.clear()

        # --- Push-up Guard ---
        # If user is standing up, we shouldn't be scoring push-ups.
        # This prevents "random" red spots when the user stands between sets.
        if exercise_name == "push_ups" and is_standing(landmarks):
            return FormFeedback(score=100.0, issues=[])

        scorer_fn = _SCORERS.get(exercise_name)
        if scorer_fn is None:
            return FormFeedback(score=100.0, issues=["Exercise not scored"])

        # Compute all angles
        angles = calculate_joint_angles(landmarks, check_visibility=True)

        # Get raw feedback
        raw_feedback = scorer_fn(landmarks, angles)

        # Buffer the score
        self._score_buffer.append(raw_feedback.score)
        smoothed_score = float(np.mean(self._score_buffer))

        # --- Danger Landmark Smoothing & Gating ---
        # Only consider landmarks if raw score is below 'Great' threshold
        final_danger = []
        if raw_feedback.score < 80:
            self._danger_history.append(raw_feedback.danger_landmarks)
        else:
            self._danger_history.append([])

        # A landmark is shown only if it's been present in at least 30% of the buffer
        # Since we use float coordinates, we need to map them to discrete joints or 
        # just check if the raw feedback currently has them and verify persistence.
        
        # Simpler logic: if the raw feedback has a landmark, and we've had any danger 
        # landmarks in the last few frames, we keep them.
        # For better UX, we'll only emit danger landmarks if the SMOOTHED score is low.
        if smoothed_score < 75:
            final_danger = raw_feedback.danger_landmarks
        
        self._last_feedback = FormFeedback(
            score=smoothed_score,
            issues=raw_feedback.issues,
            details=raw_feedback.details,
            danger_landmarks=final_danger,
        )

        return self._last_feedback

    def _get_persistent_landmarks(self, current_danger_landmarks: List[List[float]]) -> List[List[float]]:
        """
        Filter danger landmarks so they only appear if they persist over time.
        Since danger_landmarks are passed as coordinates, we map them back to 
        conceptual joint groups or just use their closest landmark index.
        """
        # For simplicity in this implementation, we assume the scoring functions 
        # return landmarks that are fairly stable in coordinate space. 
        # We only emit the current ones if the smoothed_score is already indicating poor form.
        # The logic in score() already gates this by smoothed_score < 75.
        return current_danger_landmarks

    def get_score_color(self) -> str:
        """
        Return a color string based on current score.

        Returns:
            'green', 'yellow', 'orange', or 'red'.
        """
        s = self._last_feedback.score
        if s >= 80:
            return 'green'
        elif s >= 60:
            return 'yellow'
        elif s >= 40:
            return 'orange'
        else:
            return 'red'

    def get_score_bgr(self) -> tuple:
        """Return BGR color tuple for OpenCV drawing."""
        color_map = {
            'green': (0, 255, 0),
            'yellow': (0, 255, 255),
            'orange': (0, 165, 255),
            'red': (0, 0, 255),
        }
        return color_map.get(self.get_score_color(), (255, 255, 255))

    def reset(self):
        """Clear score buffer."""
        self._score_buffer.clear()
        self._last_feedback = FormFeedback()


# ──────────────────────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("FormScorer — synthetic test")

    scorer = FormScorer(smoothing_window=5)

    # Create "good form" landmarks for bicep curl (elbows tucked, symmetric)
    good_lm = np.zeros((33, 4), dtype=np.float32)
    good_lm[:, 3] = 1.0
    # Right arm — elbow close to hip
    good_lm[12, :3] = [0.4, 0.3, 0.0]   # R shoulder
    good_lm[14, :3] = [0.4, 0.5, 0.0]   # R elbow
    good_lm[16, :3] = [0.4, 0.35, 0.0]  # R wrist (bent)
    good_lm[24, :3] = [0.4, 0.7, 0.0]   # R hip
    # Left arm — mirror
    good_lm[11, :3] = [0.6, 0.3, 0.0]   # L shoulder
    good_lm[13, :3] = [0.6, 0.5, 0.0]   # L elbow
    good_lm[15, :3] = [0.6, 0.35, 0.0]  # L wrist
    good_lm[23, :3] = [0.6, 0.7, 0.0]   # L hip

    fb = scorer.score(good_lm, "bicep_curls")
    print(f"Good form: {fb}")
    assert fb.score >= 70, f"Good form should score ≥ 70, got {fb.score}"

    # Create "bad form" — elbows flared way out
    bad_lm = good_lm.copy()
    bad_lm[14, :3] = [0.2, 0.5, 0.0]   # R elbow swung out
    bad_lm[13, :3] = [0.8, 0.5, 0.0]   # L elbow swung out

    scorer.reset()
    fb_bad = scorer.score(bad_lm, "bicep_curls")
    print(f"Bad form:  {fb_bad}")
    assert fb_bad.score < fb.score, "Bad form should score lower"

    print("✅ PASSED")
