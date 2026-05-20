"""
Preprocessing utilities for pose data.
"""

import numpy as np
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def normalize_pose_spatial(
    pose_array: np.ndarray,
    method: str = 'hip_center',
    scale_by_body_size: bool = True
) -> np.ndarray:
    """
    Normalize pose coordinates spatially.
    
    Args:
        pose_array: Input array of shape (T, 33, 4) or (33, 4)
        method: Normalization method ('hip_center', 'shoulder_center', 'full_body')
        scale_by_body_size: Whether to scale by body size
        
    Returns:
        Normalized pose array
    """
    is_sequence = len(pose_array.shape) == 3
    
    if not is_sequence:
        pose_array = pose_array[np.newaxis, :]  # Add time dimension
    
    normalized = pose_array.copy()
    
    # MediaPipe landmark indices
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    
    for t in range(normalized.shape[0]):
        frame = normalized[t]
        
        # Calculate reference point
        if method == 'hip_center':
            reference = (frame[LEFT_HIP, :3] + frame[RIGHT_HIP, :3]) / 2
        elif method == 'shoulder_center':
            reference = (frame[LEFT_SHOULDER, :3] + frame[RIGHT_SHOULDER, :3]) / 2
        else:  # full_body
            reference = np.mean(frame[:, :3], axis=0)
        
        # Translate to origin
        normalized[t, :, :3] -= reference
        
        # Scale by body size if requested
        if scale_by_body_size:
            # Use shoulder-hip distance as body size reference
            shoulder_center = (frame[LEFT_SHOULDER, :3] + frame[RIGHT_SHOULDER, :3]) / 2
            hip_center = (frame[LEFT_HIP, :3] + frame[RIGHT_HIP, :3]) / 2
            body_size = np.linalg.norm(shoulder_center - hip_center)
            
            if body_size > 0:
                normalized[t, :, :3] /= body_size
    
    if not is_sequence:
        normalized = normalized[0]  # Remove time dimension
    
    return normalized


def filter_visibility(
    pose_array: np.ndarray,
    threshold: float = 0.5,
    interpolate_missing: bool = True
) -> np.ndarray:
    """
    Filter or interpolate low-visibility keypoints.
    
    Args:
        pose_array: Input array of shape (T, 33, 4)
        threshold: Visibility threshold
        interpolate_missing: Whether to interpolate low-visibility points
        
    Returns:
        Filtered pose array
    """
    filtered = pose_array.copy()
    
    if interpolate_missing:
        # Interpolate low-visibility points
        for joint_idx in range(pose_array.shape[1]):
            visibility = pose_array[:, joint_idx, 3]
            low_vis_mask = visibility < threshold
            
            if np.any(low_vis_mask) and not np.all(low_vis_mask):
                # Interpolate x, y, z coordinates
                for coord_idx in range(3):
                    values = pose_array[:, joint_idx, coord_idx]
                    
                    # Find valid indices
                    valid_indices = np.where(~low_vis_mask)[0]
                    
                    if len(valid_indices) > 1:
                        # Interpolate
                        interpolated = np.interp(
                            np.arange(len(values)),
                            valid_indices,
                            values[valid_indices]
                        )
                        filtered[:, joint_idx, coord_idx] = interpolated
    else:
        # Set low-visibility points to zero
        low_vis_mask = pose_array[:, :, 3] < threshold
        filtered[low_vis_mask, :3] = 0
    
    return filtered


def smooth_temporal(
    pose_array: np.ndarray,
    window_size: int = 5
) -> np.ndarray:
    """
    Apply temporal smoothing to pose sequence.
    
    Args:
        pose_array: Input array of shape (T, 33, 4)
        window_size: Smoothing window size
        
    Returns:
        Smoothed pose array
    """
    if window_size <= 1:
        return pose_array
    
    smoothed = pose_array.copy()
    
    # Apply moving average to x, y, z coordinates
    for joint_idx in range(pose_array.shape[1]):
        for coord_idx in range(3):
            values = pose_array[:, joint_idx, coord_idx]
            
            # Compute moving average
            kernel = np.ones(window_size) / window_size
            smoothed_values = np.convolve(values, kernel, mode='same')
            
            smoothed[:, joint_idx, coord_idx] = smoothed_values
    
    return smoothed


def compute_pose_features(
    pose_array: np.ndarray,
    normalize: bool = True,
    filter_vis: bool = True,
    smooth: bool = True,
    vis_threshold: float = 0.5,
    smooth_window: int = 5
) -> np.ndarray:
    """
    Complete preprocessing pipeline for pose features.
    
    Args:
        pose_array: Input array of shape (T, 33, 4)
        normalize: Whether to normalize spatially
        filter_vis: Whether to filter low-visibility points
        smooth: Whether to apply temporal smoothing
        vis_threshold: Visibility threshold
        smooth_window: Smoothing window size
        
    Returns:
        Preprocessed pose array
    """
    processed = pose_array.copy()
    
    # Filter visibility
    if filter_vis:
        processed = filter_visibility(processed, vis_threshold, interpolate_missing=True)
    
    # Temporal smoothing
    if smooth:
        processed = smooth_temporal(processed, smooth_window)
    
    # Spatial normalization
    if normalize:
        processed = normalize_pose_spatial(processed, method='hip_center', scale_by_body_size=True)
    
    return processed
