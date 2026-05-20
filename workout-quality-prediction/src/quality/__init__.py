"""
Quality assessment module for workout quality prediction.

Provides:
- RepCounter: Real-time repetition counting using joint angle peak detection
- FormScorer: Rule-based exercise form scoring with feedback
"""

from .rep_counter import RepCounter
from .form_scorer import FormScorer, FormFeedback
