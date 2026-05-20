"""
Dataset loader for exercise classification.

This module handles loading pose keypoint data from JSON files,
aggregating them into sequences, and creating train/val/test splits.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class PoseDatasetLoader:
    """
    Loads pose keypoint data from the extracted_frames directory structure.
    
    Directory structure:
        extracted_frames/
            <exercise_name>/
                <participant_id>/
                    <quality_label>/
                        keypoints_000000.json
                        keypoints_000001.json
                        ...
    """
    
    def __init__(self, dataset_root: str, config_path: str):
        """
        Initialize the dataset loader.
        
        Args:
            dataset_root: Root directory of the dataset
            config_path: Path to dataset_config.json
        """
        self.dataset_root = Path(dataset_root)
        self.extracted_frames_dir = self.dataset_root / "extracted_frames"
        
        # Load dataset configuration
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.exercises = list(self.config['exercises'].keys())
        self.performance_levels = self.config['performance_levels']
        self.landmark_names = self.config['landmark_names']
        
        # Storage for loaded data
        self.sequences = []  # List of (pose_array, metadata) tuples
        self.class_mapping = {}  # exercise_name -> class_id
        
    def scan_dataset(self) -> Dict:
        """
        Scan the dataset directory and collect all video sequences.
        
        Returns:
            Dictionary with dataset statistics
        """
        logger.info(f"Scanning dataset at {self.extracted_frames_dir}")
        
        stats = {
            'total_sequences': 0,
            'exercises': defaultdict(int),
            'quality_labels': defaultdict(int),
            'participants': set(),
            'frame_counts': []
        }
        
        # Create class mapping
        self.class_mapping = {exercise: idx for idx, exercise in enumerate(sorted(self.exercises))}
        
        # Scan each exercise directory
        for exercise_name in self.exercises:
            exercise_dir = self.extracted_frames_dir / exercise_name
            
            if not exercise_dir.exists():
                logger.warning(f"Exercise directory not found: {exercise_dir}")
                continue
            
            # Scan each participant
            for participant_dir in exercise_dir.iterdir():
                if not participant_dir.is_dir():
                    continue
                
                participant_id = participant_dir.name
                stats['participants'].add(participant_id)
                
                # Scan each quality label directory
                for quality_dir in participant_dir.iterdir():
                    if not quality_dir.is_dir():
                        continue
                    
                    quality_label = quality_dir.name
                    
                    # Load all keypoint JSON files for this sequence
                    keypoint_files = sorted(quality_dir.glob("keypoints_*.json"))
                    
                    if len(keypoint_files) == 0:
                        continue
                    
                    # Load sequence
                    pose_sequence = self._load_sequence(keypoint_files)
                    
                    if pose_sequence is not None:
                        # Create metadata
                        metadata = {
                            'exercise': exercise_name,
                            'class_id': self.class_mapping[exercise_name],
                            'participant_id': participant_id,
                            'quality_label': quality_label,
                            'num_frames': len(pose_sequence),
                            'sequence_id': f"{exercise_name}_{participant_id}_{quality_label}"
                        }
                        
                        self.sequences.append((pose_sequence, metadata))
                        
                        # Update statistics
                        stats['total_sequences'] += 1
                        stats['exercises'][exercise_name] += 1
                        stats['quality_labels'][quality_label] += 1
                        stats['frame_counts'].append(len(pose_sequence))
        
        # Convert sets to lists for JSON serialization
        stats['participants'] = list(stats['participants'])
        stats['exercises'] = dict(stats['exercises'])
        stats['quality_labels'] = dict(stats['quality_labels'])
        
        logger.info(f"Loaded {stats['total_sequences']} sequences from {len(stats['participants'])} participants")
        logger.info(f"Exercise distribution: {stats['exercises']}")
        
        return stats
    
    def _load_sequence(self, keypoint_files: List[Path]) -> Optional[np.ndarray]:
        """
        Load a sequence of pose keypoints from JSON files.
        
        Args:
            keypoint_files: List of paths to keypoint JSON files
            
        Returns:
            NumPy array of shape (num_frames, 33, 4) or None if loading fails
        """
        try:
            frames = []
            
            for file_path in keypoint_files:
                with open(file_path, 'r') as f:
                    landmarks = json.load(f)
                
                # Convert to numpy array (33 landmarks, 4 values each: x, y, z, visibility)
                frame_array = np.array([
                    [lm['x'], lm['y'], lm['z'], lm['visibility']]
                    for lm in landmarks
                ])
                
                frames.append(frame_array)
            
            # Stack into (num_frames, 33, 4) array
            sequence = np.stack(frames, axis=0)
            
            return sequence
            
        except Exception as e:
            logger.error(f"Error loading sequence from {keypoint_files[0].parent}: {e}")
            return None
    
    def create_train_val_test_split(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        split_by_participant: bool = True,
        random_seed: int = 42
    ) -> Tuple[List, List, List]:
        """
        Create train/validation/test splits.
        
        Args:
            train_ratio: Proportion of data for training
            val_ratio: Proportion of data for validation
            test_ratio: Proportion of data for testing
            split_by_participant: If True, split by participant to avoid data leakage
            random_seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_sequences, val_sequences, test_sequences)
        """
        np.random.seed(random_seed)
        
        if split_by_participant:
            return self._split_by_participant(train_ratio, val_ratio, test_ratio)
        else:
            return self._split_by_sequence(train_ratio, val_ratio, test_ratio)
    
    def _split_by_participant(
        self,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float
    ) -> Tuple[List, List, List]:
        """Split dataset by participant to avoid data leakage."""
        # Group sequences by participant
        participant_sequences = defaultdict(list)
        for idx, (_, metadata) in enumerate(self.sequences):
            participant_sequences[metadata['participant_id']].append(idx)
        
        # Get list of participants
        participants = list(participant_sequences.keys())
        np.random.shuffle(participants)
        
        # Calculate split points
        n_participants = len(participants)
        n_train = int(n_participants * train_ratio)
        n_val = int(n_participants * val_ratio)
        
        # Split participants
        train_participants = participants[:n_train]
        val_participants = participants[n_train:n_train + n_val]
        test_participants = participants[n_train + n_val:]
        
        # Collect sequence indices
        train_indices = []
        val_indices = []
        test_indices = []
        
        for p in train_participants:
            train_indices.extend(participant_sequences[p])
        for p in val_participants:
            val_indices.extend(participant_sequences[p])
        for p in test_participants:
            test_indices.extend(participant_sequences[p])
        
        # Get actual sequences
        train_sequences = [self.sequences[i] for i in train_indices]
        val_sequences = [self.sequences[i] for i in val_indices]
        test_sequences = [self.sequences[i] for i in test_indices]
        
        logger.info(f"Split by participant: {len(train_participants)} train, "
                   f"{len(val_participants)} val, {len(test_participants)} test")
        logger.info(f"Sequences: {len(train_sequences)} train, "
                   f"{len(val_sequences)} val, {len(test_sequences)} test")
        
        return train_sequences, val_sequences, test_sequences
    
    def _split_by_sequence(
        self,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float
    ) -> Tuple[List, List, List]:
        """Split dataset by sequence (may cause data leakage)."""
        indices = np.arange(len(self.sequences))
        np.random.shuffle(indices)
        
        n_train = int(len(indices) * train_ratio)
        n_val = int(len(indices) * val_ratio)
        
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]
        
        train_sequences = [self.sequences[i] for i in train_indices]
        val_sequences = [self.sequences[i] for i in val_indices]
        test_sequences = [self.sequences[i] for i in test_indices]
        
        logger.info(f"Split by sequence: {len(train_sequences)} train, "
                   f"{len(val_sequences)} val, {len(test_sequences)} test")
        
        return train_sequences, val_sequences, test_sequences
    
    def save_splits(
        self,
        train_sequences: List,
        val_sequences: List,
        test_sequences: List,
        output_dir: str
    ):
        """
        Save train/val/test splits to JSON files.
        
        Args:
            train_sequences: Training sequences
            val_sequences: Validation sequences
            test_sequences: Test sequences
            output_dir: Output directory for split files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        def save_split(sequences, filename):
            split_data = {
                'sequence_ids': [meta['sequence_id'] for _, meta in sequences],
                'exercises': [meta['exercise'] for _, meta in sequences],
                'class_ids': [meta['class_id'] for _, meta in sequences],
                'participants': [meta['participant_id'] for _, meta in sequences],
                'num_sequences': len(sequences)
            }
            
            with open(output_dir / filename, 'w') as f:
                json.dump(split_data, f, indent=2)
        
        save_split(train_sequences, 'train_videos.json')
        save_split(val_sequences, 'val_videos.json')
        save_split(test_sequences, 'test_videos.json')
        
        logger.info(f"Saved splits to {output_dir}")
    
    def save_class_mapping(self, output_path: str):
        """Save exercise class mapping to JSON."""
        with open(output_path, 'w') as f:
            json.dump(self.class_mapping, f, indent=2)
        
        logger.info(f"Saved class mapping to {output_path}")
    
    def get_num_classes(self) -> int:
        """Get the number of exercise classes."""
        return len(self.class_mapping)
