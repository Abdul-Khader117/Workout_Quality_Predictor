"""Tests for FormScorer — synthetic good/bad landmarks."""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.quality.form_scorer import FormScorer, FormFeedback


def _good_curl_landmarks() -> np.ndarray:
    """Landmarks for a well-formed bicep curl (elbows tucked)."""
    lm = np.zeros((33, 4), dtype=np.float32)
    lm[:, 3] = 1.0
    lm[12, :3] = [0.4, 0.3, 0.0]   # R shoulder
    lm[14, :3] = [0.4, 0.5, 0.0]   # R elbow — close to hip X
    lm[16, :3] = [0.4, 0.35, 0.0]  # R wrist
    lm[24, :3] = [0.4, 0.7, 0.0]   # R hip
    lm[11, :3] = [0.6, 0.3, 0.0]   # L shoulder
    lm[13, :3] = [0.6, 0.5, 0.0]   # L elbow
    lm[15, :3] = [0.6, 0.35, 0.0]  # L wrist
    lm[23, :3] = [0.6, 0.7, 0.0]   # L hip
    return lm


def _bad_curl_landmarks() -> np.ndarray:
    """Landmarks with elbows flared way out."""
    lm = _good_curl_landmarks()
    lm[14, :3] = [0.15, 0.5, 0.0]  # R elbow swung out
    lm[13, :3] = [0.85, 0.5, 0.0]  # L elbow swung out
    return lm


def test_good_form_scores_high():
    scorer = FormScorer(smoothing_window=1)
    fb = scorer.score(_good_curl_landmarks(), "bicep_curls")
    assert fb.score >= 60, f"Good form should score ≥ 60, got {fb.score}"


def test_bad_form_scores_lower():
    scorer_good = FormScorer(smoothing_window=1)
    scorer_bad = FormScorer(smoothing_window=1)
    good = scorer_good.score(_good_curl_landmarks(), "bicep_curls")
    bad = scorer_bad.score(_bad_curl_landmarks(), "bicep_curls")
    assert bad.score < good.score, f"Bad ({bad.score}) should be < good ({good.score})"


def test_issues_populated():
    scorer = FormScorer(smoothing_window=1)
    fb = scorer.score(_bad_curl_landmarks(), "bicep_curls")
    assert len(fb.issues) > 0, "Bad form should have issues"


def test_unsupported_exercise():
    scorer = FormScorer()
    lm = np.zeros((33, 4), dtype=np.float32)
    lm[:, 3] = 1.0
    fb = scorer.score(lm, "unknown_exercise")
    assert fb.score == 100.0
    assert "Exercise not scored" in fb.issues


def test_score_color():
    scorer = FormScorer(smoothing_window=1)
    scorer.score(_good_curl_landmarks(), "bicep_curls")
    color = scorer.get_score_color()
    assert color in ('green', 'yellow', 'orange', 'red')


if __name__ == "__main__":
    test_good_form_scores_high()
    test_bad_form_scores_lower()
    test_issues_populated()
    test_unsupported_exercise()
    test_score_color()
    print("PASSED: All form_scorer tests")
