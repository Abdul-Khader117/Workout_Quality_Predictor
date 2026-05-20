"""
Offline video classification processor.
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List
import logging
from collections import Counter

from pose_estimation.mediapipe_pose import PoseEstimator
from feature_extraction.preprocessing import compute_pose_features

logger = logging.getLogger(__name__)


class VideoExerciseClassifier:
    """
    Offline video exercise classifier.
    """
    
    def __init__(
        self,
        model_path: str,
        config: Dict,
        device: str = 'cuda'
    ):
        """
        Initialize video classifier.
        
        Args:
            model_path: Path to trained model checkpoint
            config: Configuration dictionary
            device: Device to run inference on
        """
        self.config = config
        self.device = device
        
        # Load model
        checkpoint = torch.load(model_path, map_location=device)
        
        # Get model configuration
        if 'config' in checkpoint:
            model_config = checkpoint['config']
            self.model_type = model_config.get('model_type', 'medium_cnn')
            self.num_classes = model_config.get('num_classes', 25)
            self.class_mapping = model_config.get('class_mapping', {})
        else:
            # Fallback to config file
            self.model_type = config.get('model_type', 'medium_cnn')
            self.num_classes = config.get('num_classes', 25)
            self.class_mapping = config.get('class_mapping', {})
        
        # Create reverse mapping (class_id -> class_name)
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
        
        # Preprocessing parameters
        self.temporal_window = config.get('temporal_window', 64)
        self.smoothing_window = config.get('inference_params', {}).get('smoothing', {}).get('window_size', 15)
        
        logger.info(f"Loaded {self.model_type} model from {model_path}")
        logger.info(f"Number of classes: {self.num_classes}")
    
    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        display: bool = False
    ) -> Dict:
        """
        Process a video file and classify exercises.
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (optional)
            display: Whether to display video during processing
            
        Returns:
            Dictionary with classification results
        """
        logger.info(f"Processing video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return {}
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video: {width}x{height} @ {fps} FPS, {total_frames} frames")
        
        # Setup video writer if output path is specified
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        pose_sequence = []
        frame_predictions = []
        frame_confidences = []
        processed_frames = []
        
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Extract pose landmarks
            landmarks = self.pose_estimator.process_frame(frame)
            
            if landmarks is not None:
                pose_sequence.append(landmarks)
                
                # Classify when we have enough frames
                if len(pose_sequence) >= self.temporal_window:
                    # Use the last temporal_window frames
                    window = pose_sequence[-self.temporal_window:]
                    prediction, confidence = self._classify_sequence(window)
                    
                    frame_predictions.append(prediction)
                    frame_confidences.append(confidence)
                else:
                    # Not enough frames yet
                    frame_predictions.append(None)
                    frame_confidences.append(0.0)
                
                # Draw results on frame
                annotated_frame = self._draw_results(
                    frame,
                    landmarks,
                    frame_predictions[-1] if frame_predictions[-1] is not None else "Detecting...",
                    frame_confidences[-1]
                )
                
                processed_frames.append(annotated_frame)
                
                # Write frame
                if writer:
                    writer.write(annotated_frame)
                
                # Display frame
                if display:
                    cv2.imshow('Exercise Classification', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            
            frame_idx += 1
        
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        
        # Compute overall prediction (majority vote with smoothing)
        valid_predictions = [p for p in frame_predictions if p is not None]
        
        if len(valid_predictions) > 0:
            smoothed_predictions = self._smooth_predictions(valid_predictions)
            overall_prediction = Counter(smoothed_predictions).most_common(1)[0][0]
            overall_confidence = np.mean([c for c in frame_confidences if c > 0])
        else:
            overall_prediction = "Unknown"
            overall_confidence = 0.0
        
        results = {
            'video_path': video_path,
            'output_path': output_path,
            'overall_prediction': overall_prediction,
            'overall_confidence': float(overall_confidence),
            'total_frames': frame_idx,
            'processed_frames': len(valid_predictions),
            'frame_predictions': valid_predictions
        }
        
        logger.info(f"Classification complete: {overall_prediction} (confidence: {overall_confidence:.2f})")
        
        return results
    
    def _classify_sequence(self, pose_sequence: List[np.ndarray]) -> tuple:
        """
        Classify a pose sequence.
        
        Args:
            pose_sequence: List of pose arrays (each (33, 4))
            
        Returns:
            Tuple of (predicted_class_name, confidence)
        """
        # Stack into array
        pose_array = np.stack(pose_sequence, axis=0)  # (T, 33, 4)
        
        # Preprocess
        pose_array = compute_pose_features(
            pose_array,
            normalize=True,
            filter_vis=True,
            smooth=False  # Already smoothed by MediaPipe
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
    
    def _smooth_predictions(self, predictions: List[str]) -> List[str]:
        """Apply temporal smoothing to predictions."""
        if len(predictions) < self.smoothing_window:
            return predictions
        
        smoothed = []
        half_window = self.smoothing_window // 2
        
        for i in range(len(predictions)):
            start = max(0, i - half_window)
            end = min(len(predictions), i + half_window + 1)
            window = predictions[start:end]
            
            # Majority vote
            most_common = Counter(window).most_common(1)[0][0]
            smoothed.append(most_common)
        
        return smoothed
    
    def _draw_results(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        prediction: str,
        confidence: float
    ) -> np.ndarray:
        """
        Draw classification results on frame.
        
        Args:
            frame: Input frame
            landmarks: Pose landmarks
            prediction: Predicted class name
            confidence: Prediction confidence
            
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
        
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        # Draw prediction text
        text = f"{prediction}: {confidence:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        
        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        
        # Draw background rectangle
        cv2.rectangle(
            annotated,
            (x1, y1 - text_height - 10),
            (x1 + text_width + 10, y1),
            color,
            -1
        )
        
        # Draw text
        cv2.putText(
            annotated,
            text,
            (x1 + 5, y1 - 5),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )
        
        return annotated
