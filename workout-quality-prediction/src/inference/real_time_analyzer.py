"""
Real-time webcam exercise classifier.
"""

import cv2
import torch
import numpy as np
from collections import deque, Counter
from typing import Optional, Dict
import time
import logging

from pose_estimation.mediapipe_pose import PoseEstimator
from feature_extraction.preprocessing import compute_pose_features

logger = logging.getLogger(__name__)


class RealtimeExerciseClassifier:
    """
    Real-time webcam exercise classifier.
    """
    
    def __init__(
        self,
        model_path: str,
        config: Dict,
        device: str = 'cuda',
        window_size: int = 64
    ):
        """
        Initialize real-time classifier.
        
        Args:
            model_path: Path to trained model checkpoint
            config: Configuration dictionary
            device: Device to run inference on
            window_size: Temporal window size for classification
        """
        self.config = config
        self.device = device
        self.window_size = window_size
        
        # Load model
        checkpoint = torch.load(model_path, map_location=device)
        
        # Get model configuration
        if 'config' in checkpoint:
            model_config = checkpoint['config']
            self.model_type = model_config.get('model_type', 'lightweight_cnn')
            self.num_classes = model_config.get('num_classes', 25)
            self.class_mapping = model_config.get('class_mapping', {})
        else:
            self.model_type = config.get('model_type', 'lightweight_cnn')
            self.num_classes = config.get('num_classes', 25)
            self.class_mapping = config.get('class_mapping', {})
        
        # Create reverse mapping
        self.id_to_class = {v: k for k, v in self.class_mapping.items()}
        
        # Load model
        from models.exercise_classifier import create_model
        self.model = create_model(
            self.model_type,
            self.num_classes,
            config.get('model_config', {})
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        # Initialize pose estimator
        mediapipe_config = config.get('mediapipe', {})
        self.pose_estimator = PoseEstimator(
            static_image_mode=False,
            model_complexity=mediapipe_config.get('model_complexity', 1),
            smooth_landmarks=mediapipe_config.get('smooth_landmarks', True),
            min_detection_confidence=mediapipe_config.get('min_detection_confidence', 0.7),
            min_tracking_confidence=mediapipe_config.get('min_tracking_confidence', 0.5)
        )
        
        # Rolling window buffer
        self.pose_buffer = deque(maxlen=window_size)
        
        # Prediction smoothing
        smoothing_config = config.get('inference_params', {}).get('smoothing', {})
        self.smoothing_enabled = smoothing_config.get('enabled', True)
        self.smoothing_window = smoothing_config.get('window_size', 15)
        self.prediction_buffer = deque(maxlen=self.smoothing_window)
        
        # Performance tracking
        self.fps_buffer = deque(maxlen=30)
        
        logger.info(f"Initialized real-time classifier with {self.model_type} model")
        logger.info(f"Temporal window: {window_size} frames")
    
    def run_webcam_inference(
        self,
        camera_id: int = 0,
        display_fps: bool = True,
        skip_frames: int = 1
    ):
        """
        Run real-time inference on webcam feed.
        
        Args:
            camera_id: Camera device ID
            display_fps: Whether to display FPS
            skip_frames: Process every Nth frame (1 = no skipping)
        """
        logger.info(f"Starting webcam inference (camera {camera_id})")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            logger.error(f"Failed to open camera {camera_id}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        frame_count = 0
        current_prediction = "Detecting..."
        current_confidence = 0.0
        
        logger.info("Press 'q' to quit")
        
        while True:
            start_time = time.time()
            
            ret, frame = cap.read()
            
            if not ret:
                logger.error("Failed to read frame")
                break
            
            frame_count += 1
            
            # Skip frames for performance
            if frame_count % skip_frames != 0:
                continue
            
            # Extract pose landmarks
            landmarks = self.pose_estimator.process_frame(frame)
            
            if landmarks is not None:
                # Update rolling window
                self.pose_buffer.append(landmarks)
                
                # Classify when buffer is full
                if len(self.pose_buffer) == self.window_size:
                    prediction, confidence = self._predict_from_window()
                    
                    # Update prediction buffer for smoothing
                    self.prediction_buffer.append(prediction)
                    
                    # Get smoothed prediction
                    if self.smoothing_enabled and len(self.prediction_buffer) > 0:
                        current_prediction = self._smooth_predictions()
                        current_confidence = confidence
                    else:
                        current_prediction = prediction
                        current_confidence = confidence
                
                # Draw results
                annotated_frame = self._draw_results(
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
            cv2.imshow('Real-time Exercise Classification', annotated_frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        logger.info("Webcam inference stopped")
    
    def _predict_from_window(self) -> tuple:
        """
        Predict exercise from current rolling window.
        
        Returns:
            Tuple of (predicted_class_name, confidence)
        """
        # Convert buffer to array
        pose_sequence = list(self.pose_buffer)
        pose_array = np.stack(pose_sequence, axis=0)  # (T, 33, 4)
        
        # Preprocess
        pose_array = compute_pose_features(
            pose_array,
            normalize=True,
            filter_vis=True,
            smooth=False
        )
        
        # Convert to tensor
        pose_tensor = torch.from_numpy(pose_array).float().unsqueeze(0)  # (1, T, 33, 4)
        pose_tensor = pose_tensor.to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(pose_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, pred_id = torch.max(probs, dim=1)
        
        pred_id = pred_id.item()
        confidence = confidence.item()
        
        # Get class name
        class_name = self.id_to_class.get(pred_id, f"Class_{pred_id}")
        
        return class_name, confidence
    
    def _smooth_predictions(self) -> str:
        """Apply temporal smoothing to predictions using majority vote."""
        if len(self.prediction_buffer) == 0:
            return "Detecting..."
        
        # Majority vote
        most_common = Counter(self.prediction_buffer).most_common(1)[0][0]
        return most_common
    
    def _draw_results(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        prediction: str,
        confidence: float,
        buffer_size: int
    ) -> np.ndarray:
        """
        Draw classification results on frame.
        
        Args:
            frame: Input frame
            landmarks: Pose landmarks
            prediction: Predicted class name
            confidence: Prediction confidence
            buffer_size: Current buffer size
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Draw pose skeleton
        annotated = self.pose_estimator.draw_landmarks(annotated, landmarks)
        
        # Draw bounding box
        bbox = self.pose_estimator.estimate_bounding_box(landmarks)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1, x2, y2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        
        # Color based on confidence
        if confidence > 0.7:
            color = (0, 255, 0)  # Green
        elif confidence > 0.5:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red
        
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        
        # Draw prediction text with background
        text = f"{prediction.replace('_', ' ').title()}"
        conf_text = f"Confidence: {confidence:.2f}"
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
        cv2.putText(annotated, conf_text, (x1, info_y), font, 0.6, color, 2)
        cv2.putText(annotated, buffer_text, (x1, info_y + 30), font, 0.6, (255, 255, 255), 2)
        
        # Progress bar for buffer
        bar_width = 200
        bar_height = 20
        bar_x = x1
        bar_y = info_y + 50
        
        # Background
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        
        # Progress
        progress = int((buffer_size / self.window_size) * bar_width)
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + progress, bar_y + bar_height), (0, 255, 0), -1)
        
        return annotated
