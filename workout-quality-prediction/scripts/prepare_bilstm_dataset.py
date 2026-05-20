"""
Prepare BiLSTM dataset from pose data.

Loads .npy pose files, extracts mixed features, creates 30-frame windows,
and splits into train/val/test sets.
"""

import numpy as np
import json
import logging
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from feature_extraction.mixed_features import MixedFeatureExtractor, create_windows

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Configuration
POSE_DATA_DIR = Path("data/exercise_dataset/pose_data")
OUTPUT_DIR = Path("data/processed/bilstm")
WINDOW_SIZE = 30
STRIDE = 15  # 50% overlap
# SELECTED_EXERCISES = []  # Will be populated dynamically
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def load_pose_files(exercise_name: str, pose_dir: Path):
    """Load all .npy files for an exercise."""
    exercise_dir = pose_dir / exercise_name
    
    if not exercise_dir.exists():
        logger.warning(f"Exercise directory not found: {exercise_dir}")
        return []
    
    npy_files = list(exercise_dir.glob("*.npy"))
    logger.info(f"Found {len(npy_files)} files for {exercise_name}")
    
    return npy_files


def extract_features_from_files(npy_files, extractor, window_size, stride):
    """Extract mixed features from list of .npy files."""
    all_features = []
    all_labels = []
    
    for npy_file in tqdm(npy_files, desc="Processing files"):
        try:
            # Load pose data
            landmarks = np.load(npy_file)
            
            if landmarks.shape[1] != 33 or landmarks.shape[2] != 4:
                logger.warning(f"Invalid shape {landmarks.shape} in {npy_file.name}, skipping")
                continue
            
            # Create windows
            windows, valid_mask = create_windows(landmarks, window_size, stride, pad_short=True)
            
            if len(windows) == 0:
                logger.warning(f"No windows created from {npy_file.name}")
                continue
            
            # Extract features for each window
            for window in windows:
                features = extractor.extract_mixed_features(window)
                all_features.append(features)
            
        except Exception as e:
            logger.error(f"Error processing {npy_file.name}: {e}")
            continue
    
    return all_features


def main():
    """Main dataset preparation pipeline."""
    logger.info("="*60)
    logger.info("BiLSTM Dataset Preparation")
    logger.info("="*60)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Initialize feature extractor
    extractor = MixedFeatureExtractor(use_scaler=False, check_visibility=True)
    
    # Load data for each exercise
    all_features = []
    all_labels = []
    class_mapping = {}
    
    # Dynamic exercise loading
    supported_exercises = {"push_ups", "deadlift", "barbell_squat"}
    exercises = [d.name for d in POSE_DATA_DIR.iterdir() if d.is_dir() and d.name in supported_exercises]
    exercises.sort()  # Ensure deterministic order
    logger.info(f"Found {len(exercises)} exercises: {exercises}")
    
    for class_id, exercise_name in enumerate(exercises):
        logger.info(f"\nProcessing {exercise_name} (class {class_id})...")
        
        # Load pose files
        npy_files = load_pose_files(exercise_name, POSE_DATA_DIR)
        
        if len(npy_files) == 0:
            logger.warning(f"No files found for {exercise_name}, skipping")
            continue
        
        # Extract features
        features = extract_features_from_files(npy_files, extractor, WINDOW_SIZE, STRIDE)
        
        logger.info(f"Extracted {len(features)} windows from {len(npy_files)} files")
        
        # Add to dataset
        all_features.extend(features)
        all_labels.extend([class_id] * len(features))
        class_mapping[exercise_name] = class_id
    
    # Convert to numpy arrays
    all_features = np.array(all_features, dtype=np.float32)  # (N, 30, 78)
    all_labels = np.array(all_labels, dtype=np.int64)  # (N,)
    
    logger.info(f"\nTotal dataset:")
    logger.info(f"  Features shape: {all_features.shape}")
    logger.info(f"  Labels shape: {all_labels.shape}")
    logger.info(f"  Classes: {class_mapping}")
    
    # Split into train/val/test
    logger.info(f"\nSplitting dataset (train={TRAIN_RATIO}, val={VAL_RATIO}, test={TEST_RATIO})...")
    
    # First split: train + val vs test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        all_features, all_labels,
        test_size=TEST_RATIO,
        random_state=42,
        stratify=all_labels
    )
    
    # Second split: train vs val
    val_size_adjusted = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_size_adjusted,
        random_state=42,
        stratify=y_trainval
    )
    
    logger.info(f"  Train: {X_train.shape[0]} samples")
    logger.info(f"  Val: {X_val.shape[0]} samples")
    logger.info(f"  Test: {X_test.shape[0]} samples")
    
    # Fit scaler on training data
    logger.info("\nFitting StandardScaler on training data...")
    extractor_with_scaler = MixedFeatureExtractor(use_scaler=True)
    
    # Reshape for scaler fitting
    X_train_flat = X_train.reshape(-1, X_train.shape[-1])  # (N*30, 78)
    extractor_with_scaler.scaler.fit(X_train_flat)
    
    # Transform all splits
    logger.info("Normalizing features...")
    X_train_normalized = extractor_with_scaler.scaler.transform(X_train.reshape(-1, 78)).reshape(X_train.shape)
    X_val_normalized = extractor_with_scaler.scaler.transform(X_val.reshape(-1, 78)).reshape(X_val.shape)
    X_test_normalized = extractor_with_scaler.scaler.transform(X_test.reshape(-1, 78)).reshape(X_test.shape)
    
    # Save datasets
    logger.info(f"\nSaving datasets to {OUTPUT_DIR}...")
    
    np.save(OUTPUT_DIR / "X_train.npy", X_train_normalized)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val_normalized)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)
    np.save(OUTPUT_DIR / "X_test.npy", X_test_normalized)
    np.save(OUTPUT_DIR / "y_test.npy", y_test)
    
    # Save scaler
    import pickle
    with open(OUTPUT_DIR / "scaler.pkl", 'wb') as f:
        pickle.dump(extractor_with_scaler.scaler, f)
    
    # Save metadata
    metadata = {
        'num_classes': len(exercises),
        'class_mapping': class_mapping,
        'window_size': WINDOW_SIZE,
        'stride': STRIDE,
        'feature_dim': 78,
        'train_samples': int(X_train.shape[0]),
        'val_samples': int(X_val.shape[0]),
        'test_samples': int(X_test.shape[0]),
        'exercises': exercises
    }
    
    with open(OUTPUT_DIR / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info("✓ Dataset preparation completed!")
    logger.info(f"✓ Files saved to: {OUTPUT_DIR}")
    logger.info("\nNext step: Train the model with:")
    logger.info("  python train_bilstm_classifier.py")


if __name__ == "__main__":
    main()
