'

"""
Real-time BiLSTM exercise classifier with webcam.

Performs real-time exercise classification with confidence thresholding
to detect "unsure" predictions for unknown exercises.
Includes rep counting and form scoring for workout quality feedback.
"""

import cv2
import torch
import numpy as np
import pickle
from collections import deque, Counter
from pathlib import Path
import argparse
import sys
import time
import datetime
import os

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.pose_estimation.mediapipe_pose import PoseEstimator
from src.feature_extraction.mixed_features import MixedFeatureExtractor
from src.models.exercise_classifier import create_model
from src.quality.rep_counter import RepCounter
from src.quality.adaptive_rep_counter import AdaptiveRepCounter
from src.quality.form_scorer import FormScorer
from src.logger import logging
from src.exception import CustomException

logger = logging.getLogger(__name__)


class BiLSTMRealtimeClassifier:
    """Real-time BiLSTM exercise classifier with confidence thresholding."""
    
    def __init__(
        self,
        model_path: str,
        scaler_path: str,
        confidence_threshold: float = 0.5,
        window_size: int = 30,
        device: str = 'cuda',
        enable_quality: bool = True,
        use_adaptive_rep_counter: bool = False
    ):
        """
        Initialize real-time classifier.
        
        Args:
            model_path: Path to trained model checkpoint
            scaler_path: Path to fitted StandardScaler
            confidence_threshold: Minimum confidence for predictions
            window_size: Temporal window size (30 frames)
            device: Device for inference
            enable_quality: Enable rep counting and form scoring
            use_adaptive_rep_counter: Use the dynamic peak-detection counter
        """
        self.confidence_threshold = confidence_threshold
        self.window_size = window_size
        self.device = device
        self.enable_quality = enable_quality
        self.use_adaptive_rep_counter = use_adaptive_rep_counter
        
        # Load model
        logger.info(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        if 'num_classes' in checkpoint:
            self.num_classes = checkpoint['num_classes']
        else:
            # Infer from state_dict if metadata is missing
            state_dict = checkpoint['model_state_dict']
            # Look for the final classification layer keys (fc_layers.X.weight)
            fc_keys = [k for k in state_dict.keys() if k.startswith('fc_layers.') and k.endswith('.weight')]
            if fc_keys:
                # Get the last layer (highest index)
                last_key = sorted(fc_keys, key=lambda x: int(x.split('.')[1]))[-1]
                self.num_classes = state_dict[last_key].shape[0]
                logger.warning(f"'num_classes' metadata missing. Inferred {self.num_classes} classes from {last_key}")
            else:
                self.num_classes = 4
                logger.warning(f"'num_classes' metadata missing. Defaulting to 4 classes.")

        self.class_mapping = checkpoint.get('class_mapping', {})
        # Generate dummy mapping if missing
        if not self.class_mapping and self.num_classes > 0:
             self.class_mapping = {f"Class_{i}": i for i in range(self.num_classes)}
             
        self.id_to_class = {v: k for k, v in self.class_mapping.items()}
        
        model_config = checkpoint.get('model_config', {'hidden_size': 73, 'dropout': 0.2174})
        
        self.model = create_model('bilstm', self.num_classes, model_config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        logger.info(f"Model loaded: {self.num_classes} classes")
        logger.info(f"Classes: {self.class_mapping}")
        
        # Load scaler
        logger.info(f"Loading scaler from {scaler_path}...")
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        # Initialize feature extractor
        self.feature_extractor = MixedFeatureExtractor(use_scaler=True)
        self.feature_extractor.scaler = scaler
        
        # Initialize pose estimator
        self.pose_estimator = PoseEstimator(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Rolling window buffer
        self.pose_buffer = deque(maxlen=window_size)
        
        # Prediction smoothing
        self.prediction_buffer = deque(maxlen=15)
        
        # Performance tracking
        self.fps_buffer = deque(maxlen=30)
        
        # Quality assessment modules
        if enable_quality:
            if self.use_adaptive_rep_counter:
                logger.info("Using Adaptive Peak-Detection Rep Counter")
                self.rep_counter = AdaptiveRepCounter(prominence_threshold=25.0)
            else:
                logger.info("Using Strict Threshold Rep Counter")
                self.rep_counter = RepCounter(smoothing_window=5)
            self.form_scorer = FormScorer(smoothing_window=15)
        else:
            self.rep_counter = None
            self.form_scorer = None
            
        self._last_form_feedback = None
        self._last_rep_count = 0
        self._current_tracked_exercise = None
        self.workout_history = []
        
        # Ensure logging directory exists
        os.makedirs("logging_output", exist_ok=True)
        
        logger.info(f"Initialized with confidence threshold: {confidence_threshold}")
        if enable_quality:
            logger.info("Quality assessment enabled (rep counting + form scoring)")
    
    def predict_from_window(self):
        """Predict exercise from current rolling window."""
        if len(self.pose_buffer) < self.window_size:
            return "Buffering...", 0.0
        
        # Convert buffer to array
        pose_sequence = np.array(list(self.pose_buffer))  # (30, 33, 4)
        
        # Extract mixed features
        features = self.feature_extractor.extract_and_normalize(pose_sequence)  # (30, 78)
        
        # Convert to tensor
        features_tensor = torch.from_numpy(features).float().unsqueeze(0).to(self.device)  # (1, 30, 78)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(features_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, pred_id = torch.max(probs, dim=1)
        
        pred_id = pred_id.item()
        confidence = confidence.item()
        
        # Check confidence threshold
        if confidence < self.confidence_threshold:
            return "Unsure", confidence
        
        # Get class name
        class_name = self.id_to_class.get(pred_id, f"Class_{pred_id}")
        
        return class_name, confidence
    
    def smooth_predictions(self):
        """Apply temporal smoothing using majority vote."""
        if len(self.prediction_buffer) == 0:
            return "Buffering..."
        
        # Filter out "Buffering..." and "Unsure"
        valid_predictions = [p for p in self.prediction_buffer if p not in ["Buffering...", "Unsure"]]
        
        if len(valid_predictions) == 0:
            # Count "Unsure" predictions
            unsure_count = sum(1 for p in self.prediction_buffer if p == "Unsure")
            if unsure_count > len(self.prediction_buffer) / 2:
                return "Unsure"
            return "Buffering..."
        
        # Majority vote
        most_common = Counter(valid_predictions).most_common(1)[0][0]
        return most_common
    
    def _update_quality(self, landmarks, exercise_name):
        """Update rep counter and form scorer with current frame."""
        if not self.enable_quality:
            return
        if exercise_name in ("Buffering...", "Unsure"):
            return
        
        self.rep_counter.update(landmarks, exercise_name)
        self._last_form_feedback = self.form_scorer.score(landmarks, exercise_name)
        
        # Log rep completion
        if exercise_name != self._current_tracked_exercise:
            self._current_tracked_exercise = exercise_name
            self._last_rep_count = self.rep_counter.count if self.rep_counter else 0
            
        if self.rep_counter:
            if self.rep_counter.count > self._last_rep_count:
                # A full rep was just completed
                score = self._last_form_feedback.score if self._last_form_feedback else 0.0
                self.workout_history.append({
                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "exercise": exercise_name,
                    "rep_number": self.rep_counter.count,
                    "form_score": score
                })
            self._last_rep_count = self.rep_counter.count

    def draw_results(self, frame, landmarks, prediction, confidence, buffer_size):
        """Draw classification results on frame."""
        annotated = frame.copy()
        
        # Draw pose skeleton
        annotated = self.pose_estimator.draw_landmarks(annotated, landmarks)
        
        # Draw bounding box
        bbox = self.pose_estimator.estimate_bounding_box(landmarks)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1, x2, y2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        
        # Color based on confidence
        if prediction == "Unsure":
            color = (0, 0, 255)  # Red for unsure
        elif confidence > 0.7:
            color = (0, 255, 0)  # Green
        elif confidence > 0.5:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red
        
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        
        # Draw prediction text
        text = prediction.replace('_', ' ').title()
        conf_text = f"Confidence: {confidence:.2f}" if prediction != "Buffering..." else ""
        buffer_text = f"Buffer: {buffer_size}/{self.window_size}"
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        thickness = 2
        
        # Main prediction
        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(
            annotated,
            (x1, y1 - text_height - 15),
            (x1 + text_width + 10, y1),
            color,
            -1
        )
        cv2.putText(
            annotated,
            text,
            (x1 + 5, y1 - 10),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )
        
        # Confidence and buffer info
        info_y = y2 + 30
        if conf_text:
            cv2.putText(annotated, conf_text, (x1, info_y), font, 0.6, color, 2)
        cv2.putText(annotated, buffer_text, (x1, info_y + 30), font, 0.6, (255, 255, 255), 2)
        
        # Progress bar for buffer
        bar_width = 200
        bar_height = 20
        bar_x = x1
        bar_y = info_y + 50
        
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        progress = int((buffer_size / self.window_size) * bar_width)
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + progress, bar_y + bar_height), (0, 255, 0), -1)
        
        # ── Quality Overlay (right side of screen) ──
        if self.enable_quality:
            annotated = self._draw_quality_overlay(annotated, prediction)
        
        return annotated

    def _draw_quality_overlay(self, frame, exercise_name):
        """Draw rep count and form score overlay on the right side."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Panel background (semi-transparent dark region)
        panel_w = 420
        panel_x = w - panel_w - 20
        panel_y = 60
        panel_h = 380
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h),
                      (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Panel title
        cv2.putText(frame, "QUALITY & FEEDBACK", (panel_x + 10, panel_y + 35),
                    font, 0.9, (255, 255, 255), 2)
        cv2.line(frame, (panel_x + 10, panel_y + 45),
                 (panel_x + panel_w - 10, panel_y + 45), (100, 100, 100), 1)
        
        # ── Rep Count ──
        rep_count = self.rep_counter.count if self.rep_counter else 0
        cv2.putText(frame, "Reps:", (panel_x + 10, panel_y + 85),
                    font, 0.7, (180, 180, 180), 2)
        cv2.putText(frame, str(rep_count), (panel_x + 10, panel_y + 140),
                    font, 2.0, (0, 255, 255), 4)
        
        # Rep progress arc
        progress = self.rep_counter.get_rep_progress() if self.rep_counter else 0.0
        arc_center = (panel_x + 250, panel_y + 110)
        arc_radius = 40
        cv2.ellipse(frame, arc_center, (arc_radius, arc_radius), -90, 0, 360,
                    (60, 60, 60), 4)
        cv2.ellipse(frame, arc_center, (arc_radius, arc_radius), -90, 0,
                    int(progress * 360), (0, 255, 255), 4)
                    
        # ── Form Score ──
        if self._last_form_feedback:
            form_score = self._last_form_feedback.score
            form_color = self.form_scorer.get_score_bgr()
        else:
            form_score = 0.0
            form_color = (100, 100, 100)
        
        cv2.putText(frame, "Form Score:", (panel_x + 10, panel_y + 185),
                    font, 0.7, (180, 180, 180), 2)
        
        # Score bar
        bar_x = panel_x + 10
        bar_y_pos = panel_y + 200
        bar_w = panel_w - 20
        bar_h = 24
        cv2.rectangle(frame, (bar_x, bar_y_pos),
                      (bar_x + bar_w, bar_y_pos + bar_h), (60, 60, 60), -1)
        fill_w = int((form_score / 100.0) * bar_w)
        cv2.rectangle(frame, (bar_x, bar_y_pos),
                      (bar_x + fill_w, bar_y_pos + bar_h), form_color, -1)
        
        # Score number
        cv2.putText(frame, f"{form_score:.0f}/100",
                    (bar_x + bar_w + 5 - 100, bar_y_pos + 18),
                    font, 0.65, (255, 255, 255), 2)
        
        # ── Feedback Issues ──
        # ── Actionable Feedback Section ──
        # Draw rep tracking hint (e.g., "Go deeper!")
        if self.rep_counter and hasattr(self.rep_counter, "get_feedback"):
            rep_hint = self.rep_counter.get_feedback()
            if rep_hint:
                cv2.putText(frame, rep_hint, (panel_x + 10, panel_y + 260), font, 0.7, (0, 255, 255), 2)
                
        # Draw Form Issues (e.g., "Keep your back straight")
        if self._last_form_feedback and self._last_form_feedback.issues:
            feedback_y = panel_y + 300
            for i, issue in enumerate(self._last_form_feedback.issues[:2]):
                issue_color = form_color
                cv2.putText(frame, f"• {issue}", (panel_x + 10, feedback_y + i * 35),
                            font, 0.65, issue_color, 2)
        
        return frame
    
    def run(self, camera_id=0, display_fps=True):
        """Run real-time inference on webcam."""
        logger.info(f"Starting webcam inference (camera {camera_id})...")
        logger.info(f"Confidence threshold: {self.confidence_threshold}")
        logger.info("Press 'q' to quit")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            logger.error(f"Failed to open camera {camera_id}")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        current_prediction = "Buffering..."
        current_confidence = 0.0
        
        while True:
            start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame")
                break
            
            # Extract pose landmarks
            landmarks = self.pose_estimator.process_frame(frame)
            
            if landmarks is not None:
                # Update rolling window
                self.pose_buffer.append(landmarks)
                
                # Classify when buffer is full
                if len(self.pose_buffer) == self.window_size:
                    prediction, confidence = self.predict_from_window()
                    
                    # Update prediction buffer
                    self.prediction_buffer.append(prediction)
                    
                    # Get smoothed prediction
                    current_prediction = self.smooth_predictions()
                    current_confidence = confidence
                
                # Update quality metrics every frame (uses raw landmarks)
                self._update_quality(landmarks, current_prediction)
                
                # Draw results
                annotated_frame = self.draw_results(
                    frame,
                    landmarks,
                    current_prediction,
                    current_confidence,
                    len(self.pose_buffer)
                )
            else:
                annotated_frame = frame.copy()
                cv2.putText(
                    annotated_frame,
                    "No pose detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2
                )
            
            # Calculate and display FPS
            if display_fps:
                elapsed = time.time() - start_time
                fps = 1.0 / elapsed if elapsed > 0 else 0
                self.fps_buffer.append(fps)
                avg_fps = np.mean(self.fps_buffer)
                
                cv2.putText(
                    annotated_frame,
                    f"FPS: {avg_fps:.1f}",
                    (annotated_frame.shape[1] - 150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
            
            # Display frame
            cv2.imshow('BiLSTM Real-time Exercise Classification', annotated_frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Webcam inference stopped")
        
        # Output summary log
        if self.enable_quality:
            self.save_workout_log()

    def save_workout_log(self):
        """Generates a text file in logging_output detailing the session."""
        if not self.workout_history:
            logger.info("No completed reps to log. Skipping log file generation.")
            return
            
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join("logging_output", f"workout_log_{timestamp}.txt")
        
        with open(filepath, "w") as f:
            f.write(f"Workout Session Log - {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*60 + "\n\n")
            f.write("--- DETAILED REP LOG ---\n")
            
            summary_stats = {}
            for entry in self.workout_history:
                ex = entry['exercise']
                score = entry['form_score']
                
                f.write(f"[{entry['timestamp']}] {ex.title()} - Rep #{entry['rep_number']} | Form Score: {score:.1f}/100\n")
                
                if ex not in summary_stats:
                    summary_stats[ex] = {"total_reps": 0, "scores": []}
                summary_stats[ex]["total_reps"] += 1
                summary_stats[ex]["scores"].append(score)
                
            f.write("\n" + "="*60 + "\n")
            f.write("--- SESSION SUMMARY ---\n\n")
            
            overall_reps = 0
            overall_accurate_reps = 0
            overall_scores = []
            
            for ex, data in summary_stats.items():
                total_reps = data["total_reps"]
                avg_score = sum(data["scores"]) / total_reps if total_reps > 0 else 0
                accurate_reps = sum(1 for s in data["scores"] if s >= 80.0) # >80 is considered accurate/great form
                
                overall_reps += total_reps
                overall_accurate_reps += accurate_reps
                overall_scores.extend(data["scores"])
                
                f.write(f"Exercise: {ex.title()}\n")
                f.write(f"  - Total Reps Done: {total_reps}\n")
                f.write(f"  - Avg Quality (Form Score): {avg_score:.1f}/100\n")
                accuracy_pct = (accurate_reps / total_reps * 100) if total_reps > 0 else 0
                f.write(f"  - Reps with Great Form (Score >= 80): {accurate_reps} ({accuracy_pct:.1f}%)\n\n")
                
            f.write("--- OVERALL TOTALS ---\n")
            f.write(f"Total Unique Exercises Performed: {len(summary_stats)}\n")
            f.write(f"Total Reps Across All Exercises: {overall_reps}\n")
            if overall_reps > 0:
                avg_overall_score = sum(overall_scores) / overall_reps
                overall_accuracy_pct = (overall_accurate_reps / overall_reps) * 100
                f.write(f"Overall Workout Quality (Average Form): {avg_overall_score:.1f}/100\n")
                f.write(f"Overall Accuracy: {overall_accuracy_pct:.1f}% of reps had great form (>80/100).\n")
                
        logger.info(f"Saved session workout log to => {filepath}")


def main():
    parser = argparse.ArgumentParser(description='Real-time BiLSTM exercise classifier')
    parser.add_argument('--model', type=str, default='artifacts/models/bilstm/best_model.pt',
                        help='Path to trained model checkpoint')
    parser.add_argument('--scaler', type=str, default='data/processed/bilstm/scaler.pkl',
                        help='Path to fitted StandardScaler')
    parser.add_argument('--confidence-threshold', type=float, default=0.5,
                        help='Minimum confidence for predictions (default: 0.5)')
    parser.add_argument('--camera-id', type=int, default=0,
                        help='Camera device ID (default: 0)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device for inference')
    parser.add_argument('--enable-quality', action='store_true', default=True,
                        help='Enable rep counting and form scoring (default: True)')
    parser.add_argument('--disable-quality', action='store_true', default=False,
                        help='Disable rep counting and form scoring')
    parser.add_argument('--adaptive-rep-counter', action='store_true', default=False,
                        help='Use the new adaptive peak-detection rep counter instead of the strict threshold one.')
    args = parser.parse_args()
    
    enable_quality = args.enable_quality and not args.disable_quality
    
    logger.info("="*60)
    logger.info("BiLSTM Real-time Exercise Classifier")
    if enable_quality:
        logger.info("Quality Assessment: ENABLED (rep counting + form scoring)")
        logger.info(f"Using Adaptive Rep Counter: {args.adaptive_rep_counter}")
    logger.info("="*60)
    
    # Create classifier
    classifier = BiLSTMRealtimeClassifier(
        model_path=args.model,
        scaler_path=args.scaler,
        confidence_threshold=args.confidence_threshold,
        window_size=30,
        device=args.device,
        enable_quality=enable_quality,
        use_adaptive_rep_counter=args.adaptive_rep_counter
    )
    
    # Run
    classifier.run(camera_id=args.camera_id, display_fps=True)


if __name__ == "__main__":
    main()
