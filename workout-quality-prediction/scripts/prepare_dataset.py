"""Dataset preparation script."""

import sys
from pathlib import Path
import json
import logging

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from storage.dataset_loader import PoseDatasetLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    # Paths
    dataset_root = "data/exercise_dataset"
    config_path = Path(dataset_root) / "config/dataset_config.json"
    output_dir = "data/processed"
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load dataset
    logger.info("Loading dataset...")
    loader = PoseDatasetLoader(dataset_root, str(config_path))
    
    # Scan dataset
    stats = loader.scan_dataset()
    
    logger.info("\nDataset Statistics:")
    logger.info(f"Total sequences: {stats['total_sequences']}")
    logger.info(f"Number of exercises: {len(stats['exercises'])}")
    logger.info(f"Number of participants: {len(stats['participants'])}")
    logger.info(f"\nExercise distribution:")
    for exercise, count in sorted(stats['exercises'].items()):
        logger.info(f"  {exercise}: {count}")
    
    # Create splits
    logger.info("\nCreating train/val/test splits...")
    train_seq, val_seq, test_seq = loader.create_train_val_test_split(
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        split_by_participant=False  # Changed to False for single-participant training
    )
    
    # Save splits
    loader.save_splits(train_seq, val_seq, test_seq, output_dir)
    loader.save_class_mapping(str(Path(output_dir) / "class_mapping.json"))
    
    # Save dataset info
    dataset_info = {
        'num_classes': loader.get_num_classes(),
        'class_mapping': loader.class_mapping,
        'statistics': stats,
        'split_sizes': {
            'train': len(train_seq),
            'val': len(val_seq),
            'test': len(test_seq)
        }
    }
    
    with open(Path(output_dir) / "dataset_info.json", 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    logger.info(f"\nDataset prepared successfully!")
    logger.info(f"Output directory: {output_dir}")


if __name__ == '__main__':
    main()
