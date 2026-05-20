"""
PyTorch Dataset and DataLoader for exercise classification.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class ExercisePoseDataset(Dataset):
    """
    PyTorch Dataset for exercise pose sequences.
    """
    
    def __init__(
        self,
        sequences: List[Tuple[np.ndarray, Dict]],
        temporal_window: int = 64,
        augment: bool = False,
        augmentation_params: Optional[Dict] = None
    ):
        """
        Initialize the dataset.
        
        Args:
            sequences: List of (pose_array, metadata) tuples
            temporal_window: Fixed number of frames per sequence
            augment: Whether to apply data augmentation
            augmentation_params: Augmentation parameters
        """
        self.sequences = sequences
        self.temporal_window = temporal_window
        self.augment = augment
        self.augmentation_params = augmentation_params or {}
        
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict]:
        """
        Get a single item from the dataset.
        
        Returns:
            Tuple of (pose_tensor, class_id, metadata)
        """
        pose_array, metadata = self.sequences[idx]
        
        # Temporal subsampling/padding to fixed length
        pose_array = self._temporal_subsample(pose_array)
        
        # Apply augmentation if enabled
        if self.augment:
            pose_array = self._augment(pose_array)
        
        # Convert to tensor (T, 33, 4)
        pose_tensor = torch.from_numpy(pose_array).float()
        
        # Get class label
        class_id = metadata['class_id']
        
        return pose_tensor, class_id, metadata
    
    def _temporal_subsample(self, pose_array: np.ndarray) -> np.ndarray:
        """
        Subsample or pad the sequence to a fixed temporal length.
        
        Args:
            pose_array: Input array of shape (T, 33, 4)
            
        Returns:
            Array of shape (temporal_window, 33, 4)
        """
        T = pose_array.shape[0]
        
        if T == self.temporal_window:
            return pose_array
        elif T > self.temporal_window:
            # Uniformly subsample
            indices = np.linspace(0, T - 1, self.temporal_window, dtype=int)
            return pose_array[indices]
        else:
            # Pad with last frame
            padding = np.repeat(pose_array[-1:], self.temporal_window - T, axis=0)
            return np.concatenate([pose_array, padding], axis=0)
    
    def _augment(self, pose_array: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation to the pose sequence.
        
        Args:
            pose_array: Input array of shape (T, 33, 4)
            
        Returns:
            Augmented array
        """
        # Temporal jitter (random temporal shift)
        if self.augmentation_params.get('temporal_jitter', 0) > 0:
            jitter = self.augmentation_params['temporal_jitter']
            T = pose_array.shape[0]
            max_shift = int(T * jitter)
            if max_shift > 0:
                shift = np.random.randint(-max_shift, max_shift + 1)
                if shift > 0:
                    pose_array = np.concatenate([pose_array[shift:], pose_array[-shift:]], axis=0)
                elif shift < 0:
                    pose_array = np.concatenate([pose_array[:-shift], pose_array[:abs(shift)]], axis=0)
        
        # Spatial noise
        if self.augmentation_params.get('spatial_noise', 0) > 0:
            noise_std = self.augmentation_params['spatial_noise']
            noise = np.random.normal(0, noise_std, pose_array[:, :, :3].shape)
            pose_array[:, :, :3] += noise
        
        # Random horizontal flip
        if self.augmentation_params.get('random_flip', False):
            if np.random.rand() > 0.5:
                pose_array = self._flip_horizontal(pose_array)
        
        return pose_array
    
    def _flip_horizontal(self, pose_array: np.ndarray) -> np.ndarray:
        """Flip pose horizontally by swapping left/right landmarks."""
        # MediaPipe landmark pairs (left, right)
        swap_pairs = [
            (1, 4), (2, 5), (3, 6),  # Eyes
            (7, 8),  # Ears
            (9, 10),  # Mouth
            (11, 12),  # Shoulders
            (13, 14),  # Elbows
            (15, 16),  # Wrists
            (17, 18),  # Pinkies
            (19, 20),  # Indexes
            (21, 22),  # Thumbs
            (23, 24),  # Hips
            (25, 26),  # Knees
            (27, 28),  # Ankles
            (29, 30),  # Heels
            (31, 32),  # Foot indexes
        ]
        
        flipped = pose_array.copy()
        
        # Flip x coordinates
        flipped[:, :, 0] = 1.0 - flipped[:, :, 0]
        
        # Swap left/right landmarks
        for left_idx, right_idx in swap_pairs:
            temp = flipped[:, left_idx].copy()
            flipped[:, left_idx] = flipped[:, right_idx]
            flipped[:, right_idx] = temp
        
        return flipped


def get_dataloaders(
    train_sequences: List,
    val_sequences: List,
    test_sequences: List,
    batch_size: int = 32,
    temporal_window: int = 64,
    num_workers: int = 4,
    pin_memory: bool = True,
    augment_train: bool = True,
    augmentation_params: Optional[Dict] = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for train/val/test sets.
    
    Args:
        train_sequences: Training sequences
        val_sequences: Validation sequences
        test_sequences: Test sequences
        batch_size: Batch size
        temporal_window: Fixed temporal length
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory for faster GPU transfer
        augment_train: Whether to augment training data
        augmentation_params: Augmentation parameters
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset = ExercisePoseDataset(
        train_sequences,
        temporal_window=temporal_window,
        augment=augment_train,
        augmentation_params=augmentation_params
    )
    
    val_dataset = ExercisePoseDataset(
        val_sequences,
        temporal_window=temporal_window,
        augment=False
    )
    
    test_dataset = ExercisePoseDataset(
        test_sequences,
        temporal_window=temporal_window,
        augment=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False  # Changed to False to support small datasets
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    logger.info(f"Created dataloaders: {len(train_dataset)} train, "
               f"{len(val_dataset)} val, {len(test_dataset)} test")
    
    return train_loader, val_loader, test_loader
