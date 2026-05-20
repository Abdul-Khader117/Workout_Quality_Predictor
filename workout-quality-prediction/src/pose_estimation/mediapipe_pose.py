import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, List, Tuple
import logging

from src.pose_estimation.one_euro_filter import LandmarkFilter

logger = logging.getLogger(__name__)


class PoseEstimator:
    """
    Wrapper for MediaPipe Pose estimation.
    """
    
    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
        use_one_euro_filter: bool = True,
        filter_freq: float = 30.0,
        filter_min_cutoff: float = 1.5,
        filter_beta: float = 0.005,
    ):
        """
        Initialize MediaPipe Pose.
        
        Args:
            static_image_mode: Whether to treat each image independently
            model_complexity: Model complexity (0, 1, or 2)
            smooth_landmarks: Whether to smooth landmarks
            min_detection_confidence: Minimum detection confidence
            min_tracking_confidence: Minimum tracking confidence
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=smooth_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # One Euro Filter applied on top of MediaPipe's built-in smoothing.
        # This extra layer eliminates residual high-frequency jitter that
        # MediaPipe's own EWM does not fully suppress at 30fps.
        self._use_one_euro = use_one_euro_filter
        self._landmark_filter: Optional[LandmarkFilter] = (
            LandmarkFilter(
                num_landmarks=33,
                freq=filter_freq,
                min_cutoff=filter_min_cutoff,
                beta=filter_beta,
            )
            if use_one_euro_filter
            else None
        )

        logger.info(
            f"Initialized MediaPipe Pose (complexity={model_complexity}, "
            f"one_euro_filter={use_one_euro_filter})"
        )
    
    def process_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract pose landmarks from a single frame.
        
        Args:
            frame: RGB image (H, W, 3)
            
        Returns:
            NumPy array of shape (33, 4) with [x, y, z, visibility] or None
        """
        # Convert BGR to RGB if needed
        if frame.shape[2] == 3:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = frame
        
        # Process frame
        results = self.pose.process(frame_rgb)

        if results.pose_landmarks is None:
            return None

        # Convert to numpy array
        landmarks = self._landmarks_to_array(results.pose_landmarks)

        # Apply One Euro Filter to suppress high-frequency jitter.
        # The visibility column is intentionally left unfiltered.
        if self._use_one_euro and self._landmark_filter is not None:
            landmarks = self._landmark_filter(landmarks)

        return landmarks
    
    def process_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Extract pose landmarks from a video file.
        
        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to process
            
        Returns:
            Tuple of (frames_list, landmarks_list)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return [], []
        
        frames = []
        landmarks_list = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            if max_frames is not None and frame_count >= max_frames:
                break
            
            # Process frame
            landmarks = self.process_frame(frame)
            
            if landmarks is not None:
                frames.append(frame)
                landmarks_list.append(landmarks)
            
            frame_count += 1
        
        cap.release()
        
        logger.info(f"Processed {len(landmarks_list)} frames from {video_path}")
        
        return frames, landmarks_list
    
    def draw_landmarks(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        draw_connections: bool = True
    ) -> np.ndarray:
        """
        Draw pose landmarks on frame.
        
        Args:
            frame: Image frame
            landmarks: Landmarks array (33, 4)
            draw_connections: Whether to draw skeleton connections
            
        Returns:
            Frame with drawn landmarks
        """
        annotated_frame = frame.copy()
        h, w = frame.shape[:2]
        
        # Draw landmarks as circles
        for i in range(landmarks.shape[0]):
            if landmarks[i, 3] > 0.5:  # Check visibility
                x = int(landmarks[i, 0] * w)
                y = int(landmarks[i, 1] * h)
                cv2.circle(annotated_frame, (x, y), 5, (0, 255, 0), -1)
        
        # Draw connections if requested
        if draw_connections:
            connections = self.mp_pose.POSE_CONNECTIONS
            for connection in connections:
                start_idx = connection[0]
                end_idx = connection[1]
                
                # Check if both landmarks are visible
                if landmarks[start_idx, 3] > 0.5 and landmarks[end_idx, 3] > 0.5:
                    start_x = int(landmarks[start_idx, 0] * w)
                    start_y = int(landmarks[start_idx, 1] * h)
                    end_x = int(landmarks[end_idx, 0] * w)
                    end_y = int(landmarks[end_idx, 1] * h)
                    
                    cv2.line(annotated_frame, (start_x, start_y), (end_x, end_y), (255, 0, 0), 2)
        
        return annotated_frame
    
    def _landmarks_to_array(self, pose_landmarks) -> np.ndarray:
        """
        Convert MediaPipe landmarks to NumPy array.
        
        Args:
            pose_landmarks: MediaPipe pose landmarks
            
        Returns:
            NumPy array of shape (33, 4)
        """
        landmarks = []
        
        for landmark in pose_landmarks.landmark:
            landmarks.append([
                landmark.x,
                landmark.y,
                landmark.z,
                landmark.visibility
            ])
        
        return np.array(landmarks)
    
    def estimate_bounding_box(self, landmarks: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Estimate bounding box from landmarks.
        
        Args:
            landmarks: Landmarks array (33, 4)
            
        Returns:
            Tuple of (x_min, y_min, x_max, y_max) in normalized coordinates
        """
        # Filter visible landmarks
        visible_mask = landmarks[:, 3] > 0.5
        visible_landmarks = landmarks[visible_mask]
        
        if len(visible_landmarks) == 0:
            return (0, 0, 1, 1)
        
        x_min = visible_landmarks[:, 0].min()
        y_min = visible_landmarks[:, 1].min()
        x_max = visible_landmarks[:, 0].max()
        y_max = visible_landmarks[:, 1].max()
        
        # Add padding
        padding = 0.1
        width = x_max - x_min
        height = y_max - y_min
        
        x_min = max(0, x_min - width * padding)
        y_min = max(0, y_min - height * padding)
        x_max = min(1, x_max + width * padding)
        y_max = min(1, y_max + height * padding)
        
        return (x_min, y_min, x_max, y_max)
    
    def reset_filter(self):
        """Reset the One Euro Filter state (call at the start of each new session)."""
        if self._landmark_filter is not None:
            self._landmark_filter.reset()

    def __del__(self):
        """Cleanup."""
        if hasattr(self, 'pose'):
            self.pose.close()
