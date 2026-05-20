"""
Mixed feature extraction combining raw coordinates and joint angles.

Extracts 78-dimensional features per frame:
- 22 relevant landmarks × 3 coordinates (x, y, z) = 66 features
- 12 joint angles = 12 features
- Total: 78 features per frame
"""

import numpy as np
from typing import Optional, Tuple
import logging
from sklearn.preprocessing import StandardScaler

from .angle_calculator import (
    calculate_angles_sequence,
    get_relevant_landmark_indices
)

logger = logging.getLogger(__name__)


class MixedFeatureExtractor:
    """
    Extract mixed features (raw coordinates + angles) from pose landmarks.
    """
    
    def __init__(
        self,
        use_scaler: bool = True,
        check_visibility: bool = True,
        min_visibility: float = 0.5
    ):
        """
        Initialize mixed feature extractor.
        
        Args:
            use_scaler: Whether to use StandardScaler for normalization
            check_visibility: Whether to check landmark visibility
            min_visibility: Minimum visibility threshold
        """
        self.use_scaler = use_scaler
        self.check_visibility = check_visibility
        self.min_visibility = min_visibility
        self.scaler = StandardScaler() if use_scaler else None
        self.relevant_indices = get_relevant_landmark_indices()
        
        logger.info(f"Initialized MixedFeatureExtractor with {len(self.relevant_indices)} landmarks")
    
    def extract_raw_coordinates(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Extract raw coordinates from relevant landmarks.
        
        Args:
            landmarks: Pose landmarks of shape (T, 33, 4) or (33, 4)
            
        Returns:
            Flattened coordinates of shape (T, 66) or (66,)
        """
        is_sequence = len(landmarks.shape) == 3
        
        if not is_sequence:
            landmarks = landmarks[np.newaxis, :]  # Add time dimension
        
        # Extract relevant landmarks
        relevant_landmarks = landmarks[:, self.relevant_indices, :3]  # (T, 22, 3)
        
        # Handle missing landmarks
        if self.check_visibility:
            visibility = landmarks[:, self.relevant_indices, 3]  # (T, 22)
            
            # Set coordinates to 0 for low-visibility landmarks
            low_vis_mask = visibility < self.min_visibility
            relevant_landmarks[low_vis_mask] = 0.0
        
        # Flatten to (T, 66)
        flattened = relevant_landmarks.reshape(relevant_landmarks.shape[0], -1)
        
        if not is_sequence:
            flattened = flattened[0]  # Remove time dimension
        
        return flattened
    
    def extract_mixed_features(
        self,
        landmarks: np.ndarray,
        return_separate: bool = False
    ) -> np.ndarray:
        """
        Extract mixed features (coordinates + angles).
        
        Args:
            landmarks: Pose landmarks of shape (T, 33, 4) or (33, 4)
            return_separate: If True, return (coords, angles) separately
            
        Returns:
            Mixed features of shape (T, 78) or (78,)
            If return_separate=True: tuple of (coords, angles)
        """
        is_sequence = len(landmarks.shape) == 3
        
        if not is_sequence:
            landmarks = landmarks[np.newaxis, :]  # Add time dimension
        
        # Extract raw coordinates (T, 66)
        coords = self.extract_raw_coordinates(landmarks)
        
        # Calculate angles (T, 12)
        angles = calculate_angles_sequence(landmarks, check_visibility=self.check_visibility)
        
        if return_separate:
            if not is_sequence:
                return coords[0], angles[0]
            return coords, angles
        
        # Concatenate (T, 78)
        mixed_features = np.concatenate([coords, angles], axis=1)
        
        if not is_sequence:
            mixed_features = mixed_features[0]  # Remove time dimension
        
        return mixed_features
    
    def fit_scaler(self, landmarks_list: list):
        """
        Fit StandardScaler on training data.
        
        Args:
            landmarks_list: List of pose landmark sequences
        """
        if not self.use_scaler:
            logger.warning("Scaler is disabled, skipping fit")
            return
        
        logger.info("Fitting StandardScaler on training data...")
        
        # Extract features from all sequences
        all_features = []
        for landmarks in landmarks_list:
            features = self.extract_mixed_features(landmarks)
            all_features.append(features)
        
        # Concatenate all features
        all_features = np.vstack(all_features)
        
        # Fit scaler
        self.scaler.fit(all_features)
        
        logger.info(f"Scaler fitted on {all_features.shape[0]} frames")
    
    def transform(self, features: np.ndarray) -> np.ndarray:
        """
        Apply StandardScaler transformation.
        
        Args:
            features: Features of shape (T, 78) or (78,)
            
        Returns:
            Normalized features
        """
        if not self.use_scaler or self.scaler is None:
            return features
        
        is_sequence = len(features.shape) == 2
        
        if not is_sequence:
            features = features[np.newaxis, :]
        
        # Transform
        normalized = self.scaler.transform(features)
        
        if not is_sequence:
            normalized = normalized[0]
        
        return normalized
    
    def extract_and_normalize(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Extract mixed features and apply normalization.
        
        Args:
            landmarks: Pose landmarks of shape (T, 33, 4) or (33, 4)
            
        Returns:
            Normalized mixed features of shape (T, 78) or (78,)
        """
        features = self.extract_mixed_features(landmarks)
        return self.transform(features)


def create_windows(
    landmarks: np.ndarray,
    window_size: int = 30,
    stride: int = 1,
    pad_short: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding windows from pose sequence.
    
    Args:
        landmarks: Pose landmarks of shape (T, 33, 4)
        window_size: Window size (default 30 frames)
        stride: Stride for sliding window
        pad_short: Whether to pad sequences shorter than window_size
        
    Returns:
        Tuple of (windows, valid_mask)
        - windows: Array of shape (N, window_size, 33, 4)
        - valid_mask: Boolean array indicating valid windows
    """
    num_frames = landmarks.shape[0]
    
    if num_frames < window_size:
        if not pad_short:
            logger.warning(f"Sequence too short ({num_frames} < {window_size}), skipping")
            return np.array([]), np.array([])
        
        # Pad with last frame
        padding = np.repeat(landmarks[-1:], window_size - num_frames, axis=0)
        landmarks = np.vstack([landmarks, padding])
        num_frames = window_size
    
    # Create windows
    windows = []
    valid_mask = []
    
    for start_idx in range(0, num_frames - window_size + 1, stride):
        end_idx = start_idx + window_size
        window = landmarks[start_idx:end_idx]
        windows.append(window)
        
        # Mark as valid if not padded
        is_valid = (start_idx + window_size) <= landmarks.shape[0]
        valid_mask.append(is_valid)
    
    return np.array(windows), np.array(valid_mask)


def extract_mixed_features_from_file(
    npy_file_path: str,
    window_size: int = 30,
    stride: int = 15,
    extractor: Optional[MixedFeatureExtractor] = None
) -> Tuple[np.ndarray, int]:
    """
    Extract mixed features from .npy pose file.
    
    Args:
        npy_file_path: Path to .npy file with pose data
        window_size: Window size for segmentation
        stride: Stride for sliding window
        extractor: MixedFeatureExtractor instance (creates new if None)
        
    Returns:
        Tuple of (features, num_windows)
        - features: Array of shape (N, window_size, 78)
        - num_windows: Number of windows extracted
    """
    # Load pose data
    landmarks = np.load(npy_file_path)
    
    if landmarks.shape[1] != 33 or landmarks.shape[2] != 4:
        raise ValueError(f"Invalid pose data shape: {landmarks.shape}, expected (T, 33, 4)")
    
    # Create windows
    windows, valid_mask = create_windows(landmarks, window_size, stride)
    
    if len(windows) == 0:
        logger.warning(f"No windows created from {npy_file_path}")
        return np.array([]), 0
    
    # Extract features
    if extractor is None:
        extractor = MixedFeatureExtractor(use_scaler=False)
    
    features_list = []
    for window in windows:
        features = extractor.extract_mixed_features(window)
        features_list.append(features)
    
    features = np.array(features_list)  # (N, window_size, 78)
    
    return features, len(windows)


if __name__ == "__main__":
    # Test mixed feature extraction
    print("Testing mixed feature extractor...")
    
    # Create dummy landmarks
    landmarks = np.random.rand(30, 33, 4)
    landmarks[:, :, 3] = 1.0  # Set all visibility to 1.0
    
    # Create extractor
    extractor = MixedFeatureExtractor(use_scaler=False)
    
    # Extract features
    features = extractor.extract_mixed_features(landmarks)
    print(f"Input shape: {landmarks.shape}")
    print(f"Output shape: {features.shape}")
    print(f"Expected: (30, 78), Got: {features.shape}")
    
    # Test separate extraction
    coords, angles = extractor.extract_mixed_features(landmarks, return_separate=True)
    print(f"Coordinates shape: {coords.shape} (expected: (30, 66))")
    print(f"Angles shape: {angles.shape} (expected: (30, 12))")
    
    # Test windowing
    long_sequence = np.random.rand(100, 33, 4)
    long_sequence[:, :, 3] = 1.0
    
    windows, valid_mask = create_windows(long_sequence, window_size=30, stride=15)
    print(f"\nWindowing test:")
    print(f"Input sequence: {long_sequence.shape}")
    print(f"Windows: {windows.shape}")
    print(f"Valid windows: {valid_mask.sum()}/{len(valid_mask)}")
