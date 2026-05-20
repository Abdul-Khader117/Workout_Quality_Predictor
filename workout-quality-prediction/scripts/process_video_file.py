"""
Process a video file with the BiLSTM classifier and save the annotated output.

Usage:
    python scripts/process_video_file.py --input_video "path/to/video.mp4" --output_video "path/to/output.mp4"
"""

import cv2
import torch
import numpy as np
import pickle
import argparse
import logging
import sys
from pathlib import Path
from collections import deque

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

from feature_extraction.mixed_features import MixedFeatureExtractor
from models.exercise_classifier import create_model
from pose_estimation.mediapipe_pose import PoseEstimator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VideoProcessor:
    def __init__(self, model_path, scaler_path, confidence_threshold=0.5, device=None):
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        logger.info(f"Using device: {self.device}")
        
        self.confidence_threshold = confidence_threshold
        self.window_size = 30
        
        # Load model and scaler
        self.load_model_and_scaler(model_path, scaler_path)
        
        # Initialize components
        self.feature_extractor = MixedFeatureExtractor(use_scaler=True)
        self.feature_extractor.scaler = self.scaler
        self.pose_estimator = PoseEstimator(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True
        )
        
        # Buffers
        self.pose_buffer = deque(maxlen=self.window_size)
        self.prediction_buffer = deque(maxlen=15)

    def load_model_and_scaler(self, model_path, scaler_path):
        # Load Scaler
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
            
        # Load Model
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.num_classes = checkpoint.get('num_classes', 4)
        self.class_mapping = checkpoint.get('class_mapping', {})
        self.id_to_class = {v: k for k, v in self.class_mapping.items()}
        
        model_config = checkpoint.get('model_config', {'hidden_size': 73, 'dropout': 0.2174})
        self.model = create_model('bilstm', self.num_classes, model_config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

    def predict(self):
        if len(self.pose_buffer) < self.window_size:
            return "Buffering...", 0.0
            
        # Prepare input
        pose_sequence = np.array(list(self.pose_buffer))
        features = self.feature_extractor.extract_and_normalize(pose_sequence)
        features_tensor = torch.from_numpy(features).float().unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(features_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, pred_id = torch.max(probs, dim=1)
            
        confidence = confidence.item()
        pred_id = pred_id.item()
        
        if confidence < self.confidence_threshold:
            return "Unsure", confidence
            
        return self.id_to_class.get(pred_id, f"Class_{pred_id}"), confidence

    def process_video(self, input_path, output_path):
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            logger.error(f"Could not open video: {input_path}")
            return

        # Video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Output writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        logger.info(f"Processing video: {width}x{height} @ {fps}fps, {total_frames} frames")
        
        frame_count = 0
        current_pred = "Buffering..."
        current_conf = 0.0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            if frame_count % 30 == 0:
                logger.info(f"Processed {frame_count}/{total_frames} frames ({(frame_count/total_frames)*100:.1f}%)")

            # 1. Pose Estimation
            landmarks = self.pose_estimator.process_frame(frame)
            
            # 2. Update Buffer & Predict
            if landmarks is not None:
                self.pose_buffer.append(landmarks)
                if len(self.pose_buffer) == self.window_size:
                    pred, conf = self.predict()
                    # Simple smoothing: store pred, allow rapid updates or majority vote logic here if desired
                    # For this script, we'll just use the latest raw prediction to be responsive
                    current_pred = pred
                    current_conf = conf
                
                # Draw skeleton
                frame = self.pose_estimator.draw_landmarks(frame, landmarks)
            
            # 3. Draw UI
            self.draw_ui(frame, current_pred, current_conf, len(self.pose_buffer))
            
            out.write(frame)
            
        cap.release()
        out.release()
        logger.info(f"Video saved to: {output_path}")

    def draw_ui(self, frame, pred, conf, buffer_len):
        # Color based on state
        if pred == "Unsure":
            color = (0, 0, 255) # Red
        elif pred == "Buffering...":
            color = (128, 128, 128) # Gray
        elif conf > 0.7:
            color = (0, 255, 0) # Green
        else:
            color = (0, 255, 255) # Yellow

        # Top banner
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 80), (0, 0, 0), -1)
        
        # Prediction Text
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = pred.replace('_', ' ').title()
        cv2.putText(frame, text, (20, 50), font, 1.5, color, 3)
        
        # Confidence
        if pred not in ["Buffering...", "Unsure"]:
            conf_text = f"{conf*100:.1f}%"
            cv2.putText(frame, conf_text, (frame.shape[1] - 180, 50), font, 1.2, color, 2)
            
        # Buffer progress
        bar_width = frame.shape[1]
        progress = int((buffer_len / self.window_size) * bar_width)
        cv2.rectangle(frame, (0, 75), (progress, 80), (0, 255, 0), -1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_video', type=str, required=True, help='Path to input video file')
    parser.add_argument('--output_video', type=str, default='output_classified.mp4', help='Path to output video file')
    args = parser.parse_args()
    
    # Paths (Hardcoded relative to project root for convenience with user's setup)
    base_dir = Path(__file__).parent.parent
    model_path = base_dir / "artifacts/models/bilstm/best_model.pt"
    scaler_path = base_dir / "data/processed/bilstm/scaler.pkl"
    
    if not model_path.exists():
        logger.error("Model not found! Train the model first.")
        return

    processor = VideoProcessor(model_path, scaler_path, device=None)
    processor.process_video(args.input_video, args.output_video)

if __name__ == "__main__":
    main()
