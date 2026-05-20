"""
Joint angle calculation for pose data.

Calculates 12 specific joint angles from MediaPipe landmarks:
- Hip-Shoulder-Elbow (Left/Right)
- Shoulder-Elbow-Wrist (Left/Right)
- Hip-Knee-Ankle (Left/Right)
- Shoulder-Hip-Knee (Left/Right)
- Knee-Ankle-Heel (Left/Right)
- Ankle-Heel-Foot Index (Left/Right)
"""

import numpy as np
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


# MediaPipe landmark indices
LANDMARK_INDICES = {
    'left_shoulder': 11,
    'right_shoulder': 12,
    'left_elbow': 13,
    'right_elbow': 14,
    'left_wrist': 15,
    'right_wrist': 16,
    'left_hip': 23,
    'right_hip': 24,
    'left_knee': 25,
    'right_knee': 26,
    'left_ankle': 27,
    'right_ankle': 28,
    'left_heel': 29,
    'right_heel': 30,
    'left_foot_index': 31,
    'right_foot_index': 32,
}


def calculate_angle(point1: np.ndarray, point2: np.ndarray, point3: np.ndarray) -> float:
    """
    Calculate angle between three points using vector dot product.
    
    Args:
        point1: First point (x, y, z)
        point2: Vertex point (x, y, z)
        point3: Third point (x, y, z)
        
    Returns:
        Angle in degrees (0-180)
    """
    # Create vectors
    vector1 = point1[:3] - point2[:3]
    vector2 = point3[:3] - point2[:3]
    
    # Calculate angle using dot product
    cos_angle = np.dot(vector1, vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2) + 1e-8)
    
    # Clip to avoid numerical errors
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    
    # Convert to degrees
    angle = np.degrees(np.arccos(cos_angle))
    
    return angle


def calculate_joint_angles(landmarks: np.ndarray, check_visibility: bool = True) -> np.ndarray:
    """
    Calculate 12 specific joint angles from pose landmarks.
    
    Args:
        landmarks: Pose landmarks array of shape (33, 4) with [x, y, z, visibility]
        check_visibility: Whether to check landmark visibility
        
    Returns:
        Array of 12 angles in degrees
    """
    angles = []
    
    # Define angle triplets: (point1_name, vertex_name, point3_name)
    angle_definitions = [
        # Hip-Shoulder-Elbow (Left/Right)
        ('left_hip', 'left_shoulder', 'left_elbow'),
        ('right_hip', 'right_shoulder', 'right_elbow'),
        
        # Shoulder-Elbow-Wrist (Left/Right)
        ('left_shoulder', 'left_elbow', 'left_wrist'),
        ('right_shoulder', 'right_elbow', 'right_wrist'),
        
        # Hip-Knee-Ankle (Left/Right)
        ('left_hip', 'left_knee', 'left_ankle'),
        ('right_hip', 'right_knee', 'right_ankle'),
        
        # Shoulder-Hip-Knee (Left/Right)
        ('left_shoulder', 'left_hip', 'left_knee'),
        ('right_shoulder', 'right_hip', 'right_knee'),
        
        # Knee-Ankle-Heel (Left/Right)
        ('left_knee', 'left_ankle', 'left_heel'),
        ('right_knee', 'right_ankle', 'right_heel'),
        
        # Ankle-Heel-Foot Index (Left/Right)
        ('left_ankle', 'left_heel', 'left_foot_index'),
        ('right_ankle', 'right_heel', 'right_foot_index'),
    ]
    
    for point1_name, vertex_name, point3_name in angle_definitions:
        # Get landmark indices
        idx1 = LANDMARK_INDICES[point1_name]
        idx2 = LANDMARK_INDICES[vertex_name]
        idx3 = LANDMARK_INDICES[point3_name]
        
        # Check visibility if requested
        if check_visibility:
            if (landmarks[idx1, 3] < 0.5 or 
                landmarks[idx2, 3] < 0.5 or 
                landmarks[idx3, 3] < 0.5):
                # Use 0.0 for missing landmarks
                angles.append(0.0)
                continue
        
        # Calculate angle
        angle = calculate_angle(
            landmarks[idx1],
            landmarks[idx2],
            landmarks[idx3]
        )
        
        angles.append(angle)
    
    return np.array(angles, dtype=np.float32)


def calculate_angles_sequence(landmarks_sequence: np.ndarray, check_visibility: bool = True) -> np.ndarray:
    """
    Calculate joint angles for a sequence of pose landmarks.
    
    Args:
        landmarks_sequence: Pose sequence of shape (T, 33, 4)
        check_visibility: Whether to check landmark visibility
        
    Returns:
        Array of shape (T, 12) with angles for each frame
    """
    num_frames = landmarks_sequence.shape[0]
    angles_sequence = np.zeros((num_frames, 12), dtype=np.float32)
    
    for t in range(num_frames):
        angles_sequence[t] = calculate_joint_angles(
            landmarks_sequence[t],
            check_visibility=check_visibility
        )
    
    return angles_sequence


def get_relevant_landmark_indices() -> List[int]:
    """
    Get indices of 22 relevant landmarks for feature extraction.
    
    Returns:
        List of 22 landmark indices
    """
    relevant_names = [
        'left_shoulder', 'right_shoulder',
        'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist',
        'left_hip', 'right_hip',
        'left_knee', 'right_knee',
        'left_ankle', 'right_ankle',
        'left_heel', 'right_heel',
        'left_foot_index', 'right_foot_index',
    ]
    
    # Add hand landmarks
    hand_indices = [17, 18, 19, 20, 21, 22]  # pinkies, indices, thumbs
    
    relevant_indices = [LANDMARK_INDICES[name] for name in relevant_names]
    relevant_indices.extend(hand_indices)
    
    return sorted(relevant_indices)


if __name__ == "__main__":
    # Test angle calculation
    print("Testing angle calculator...")
    
    # Create dummy landmarks
    landmarks = np.random.rand(33, 4)
    landmarks[:, 3] = 1.0  # Set all visibility to 1.0
    
    # Calculate angles
    angles = calculate_joint_angles(landmarks)
    print(f"Calculated {len(angles)} angles: {angles}")
    
    # Test sequence
    sequence = np.random.rand(30, 33, 4)
    sequence[:, :, 3] = 1.0
    
    angles_seq = calculate_angles_sequence(sequence)
    print(f"Sequence shape: {sequence.shape}")
    print(f"Angles sequence shape: {angles_seq.shape}")
    
    # Test relevant landmarks
    relevant_idx = get_relevant_landmark_indices()
    print(f"Relevant landmark indices ({len(relevant_idx)}): {relevant_idx}")
