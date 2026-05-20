"""
Main training script for exercise classification.

Usage:
    python train_exercise_classifier.py --config config/config.yaml --model lightweight_cnn
    python train_exercise_classifier.py --config config/config.yaml --model medium_cnn --epochs 100
"""

import argparse
import yaml
import json
import logging
from pathlib import Path
import torch
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from storage.dataset_loader import PoseDatasetLoader
from storage.pytorch_dataset import get_dataloaders
from models.exercise_classifier import create_model
from training.train_classifier import ExerciseClassifierTrainer
from training.evaluation import (
    evaluate_model,
    plot_confusion_matrix,
    plot_training_history,
    plot_per_class_metrics
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train exercise classification model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--model', type=str, default='medium_cnn',
                       choices=['baseline', 'lightweight_cnn', 'medium_cnn', 'lstm'],
                       help='Model architecture')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (overrides config)')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (overrides config)')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (overrides config)')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cuda', 'cpu', 'auto'],
                       help='Device to train on (overrides config)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint')
    args = parser.parse_args()
    
    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config with command-line arguments
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if args.lr is not None:
        config['training']['learning_rate'] = args.lr
    if args.device is not None:
        config['training']['device'] = args.device
    
    # Determine device
    if config['training']['device'] == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = config['training']['device']
    
    logger.info(f"Using device: {device}")
    if device == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Create output directories
    model_dir = Path(config['model']['output_dir'])
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = model_dir / config['model']['checkpoint_dir']
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Load dataset
    logger.info("Loading dataset...")
    dataset_root = config['dataset']['root']
    dataset_config_path = Path(dataset_root) / config['dataset']['config']
    
    loader = PoseDatasetLoader(dataset_root, str(dataset_config_path))
    stats = loader.scan_dataset()
    
    logger.info(f"Dataset statistics:")
    logger.info(f"  Total sequences: {stats['total_sequences']}")
    logger.info(f"  Exercises: {len(stats['exercises'])}")
    logger.info(f"  Participants: {len(stats['participants'])}")
    
    # Create train/val/test splits
    logger.info("Creating train/val/test splits...")
    train_sequences, val_sequences, test_sequences = loader.create_train_val_test_split(
        train_ratio=config['training']['split_ratios']['train'],
        val_ratio=config['training']['split_ratios']['val'],
        test_ratio=config['training']['split_ratios']['test'],
        split_by_participant=config['training']['split_by_participant']
    )
    
    # Save splits and class mapping
    processed_dir = Path(config['dataset']['processed_root'])
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    loader.save_splits(train_sequences, val_sequences, test_sequences, str(processed_dir))
    loader.save_class_mapping(str(processed_dir / config['dataset']['class_mapping']))
    
    # Save dataset info
    dataset_info = {
        'num_classes': loader.get_num_classes(),
        'class_mapping': loader.class_mapping,
        'statistics': stats,
        'split_sizes': {
            'train': len(train_sequences),
            'val': len(val_sequences),
            'test': len(test_sequences)
        }
    }
    
    with open(processed_dir / config['dataset']['dataset_info'], 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    # Create dataloaders
    logger.info("Creating dataloaders...")
    train_loader, val_loader, test_loader = get_dataloaders(
        train_sequences,
        val_sequences,
        test_sequences,
        batch_size=config['training']['batch_size'],
        temporal_window=config['preprocessing']['temporal_window'],
        num_workers=config['training']['num_workers'],
        pin_memory=config['training']['pin_memory'],
        augment_train=config['preprocessing']['augmentation']['enabled'],
        augmentation_params=config['preprocessing']['augmentation']
    )
    
    # Create model
    logger.info(f"Creating {args.model} model...")
    num_classes = loader.get_num_classes()
    
    model_config = config['models'].get(args.model, {})
    model = create_model(args.model, num_classes, model_config)
    
    # Create trainer
    logger.info("Initializing trainer...")
    trainer = ExerciseClassifierTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config['training'],
        device=device
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Train
    logger.info("Starting training...")
    history = trainer.train(
        epochs=config['training']['epochs'],
        checkpoint_dir=str(checkpoint_dir),
        save_best_only=config['training']['save_best_only'],
        save_every_n_epochs=config['training']['save_every_n_epochs']
    )
    
    # Save training history
    with open(model_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    # Plot training history
    plot_training_history(history, str(model_dir / 'training_history.png'))
    
    # Load best model for evaluation
    logger.info("Evaluating best model on test set...")
    best_model_path = checkpoint_dir / 'best_model.pt'
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate on test set
    class_names = sorted(loader.class_mapping.keys(), key=lambda x: loader.class_mapping[x])
    test_metrics = evaluate_model(model, test_loader, class_names, device)
    
    # Save test metrics
    with open(model_dir / config['model']['metrics_file'], 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    # Plot confusion matrix
    import numpy as np
    cm = np.array(test_metrics['confusion_matrix'])
    plot_confusion_matrix(cm, class_names, str(model_dir / 'confusion_matrix.png'))
    plot_confusion_matrix(cm, class_names, str(model_dir / 'confusion_matrix_normalized.png'), normalize=True)
    
    # Plot per-class metrics
    plot_per_class_metrics(
        test_metrics['per_class_metrics'],
        str(model_dir / 'per_class_metrics.png')
    )
    
    # Save final model configuration
    model_config_final = {
        'model_type': args.model,
        'num_classes': num_classes,
        'class_mapping': loader.class_mapping,
        'temporal_window': config['preprocessing']['temporal_window'],
        'model_config': model_config,
        'training_config': config['training'],
        'test_metrics': {
            'accuracy': test_metrics['accuracy'],
            'f1_score': test_metrics['f1_score']
        }
    }
    
    with open(model_dir / config['model']['config_file'], 'w') as f:
        json.dump(model_config_final, f, indent=2)
    
    # Copy best model to final location
    import shutil
    if args.model == 'lightweight_cnn':
        final_model_path = model_dir / config['model']['lightweight_model']
    elif args.model == 'medium_cnn':
        final_model_path = model_dir / config['model']['medium_model']
    else:
        final_model_path = model_dir / config['model']['best_model']
    
    shutil.copy(best_model_path, final_model_path)
    logger.info(f"Saved final model to {final_model_path}")
    
    logger.info("Training complete!")
    logger.info(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    logger.info(f"Test F1 Score: {test_metrics['f1_score']:.4f}")


if __name__ == '__main__':
    main()
