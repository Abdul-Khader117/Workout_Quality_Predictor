"""
Train BiLSTM exercise classifier.

Loads processed dataset and trains BiLSTM model with optimized hyperparameters.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import json
from pathlib import Path
import argparse
import sys
import os

# Set torch serialization to allow numpy types (PyTorch 2.6 compatibility)
torch.serialization.add_safe_globals([np.core.multiarray.scalar])

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.exercise_classifier import create_model
from src.training.train_classifier import ExerciseClassifierTrainer
from src.logger import logging
from src.exception import CustomException

logger = logging.getLogger(__name__)


def load_dataset(data_dir: Path):
    """Load preprocessed dataset."""
    logger.info(f"Loading dataset from {data_dir}...")
    
    X_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "y_train.npy")
    X_val = np.load(data_dir / "X_val.npy")
    y_val = np.load(data_dir / "y_val.npy")
    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")
    
    with open(data_dir / "metadata.json", 'r') as f:
        metadata = json.load(f)
    
    logger.info(f"  Train: {X_train.shape}")
    logger.info(f"  Val: {X_val.shape}")
    logger.info(f"  Test: {X_test.shape}")
    logger.info(f"  Classes: {metadata['class_mapping']}")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), metadata


def create_data_loaders(X_train, y_train, X_val, y_val, batch_size=54):
    """Create PyTorch data loaders."""
    # Convert to tensors
    X_train_tensor = torch.from_numpy(X_train).float()
    y_train_tensor = torch.from_numpy(y_train).long()
    X_val_tensor = torch.from_numpy(X_val).float()
    y_val_tensor = torch.from_numpy(y_val).long()
    
    # Create datasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor, torch.zeros(len(X_train_tensor)))
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor, torch.zeros(len(X_val_tensor)))
    
    # Create loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description='Train BiLSTM exercise classifier')
    parser.add_argument('--data-dir', type=str, default='data/processed/bilstm',
                        help='Directory with processed dataset')
    parser.add_argument('--output-dir', type=str, default='artifacts/models/bilstm',
                        help='Output directory for trained model')
    parser.add_argument('--batch-size', type=int, default=54,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=73,
                        help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=0.0004,
                        help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for training')
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("BiLSTM Exercise Classifier Training")
    logger.info("="*60)
    logger.info(f"Device: {args.device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test), metadata = load_dataset(Path(args.data_dir))
    
    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        X_train, y_train, X_val, y_val,
        batch_size=args.batch_size
    )
    
    # Create model
    logger.info("\nCreating BiLSTM model...")
    model_config = {
        'hidden_size': 73,
        'dropout': 0.2174,
        'fc_dims': [64]
    }
    
    model = create_model(
        model_type='bilstm',
        num_classes=metadata['num_classes'],
        config=model_config
    )
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training configuration
    training_config = {
        'optimizer': 'Adam',
        'learning_rate': args.learning_rate,
        'weight_decay': 0.0001,
        'scheduler': {
            'type': 'ReduceLROnPlateau',
            'patience': 10,
            'factor': 0.5,
            'min_lr': 0.00001
        },
        'early_stopping': {
            'enabled': True,
            'patience': 15,
            'min_delta': 0.001
        },
        'loss': 'CrossEntropyLoss',
        'label_smoothing': 0.1,
        'log_interval': 10
    }
    
    # Create trainer
    trainer_metadata = {
        'num_classes': metadata['num_classes'],
        'class_mapping': metadata['class_mapping'],
        'model_type': 'bilstm'
    }
    
    trainer = ExerciseClassifierTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=args.device,
        metadata=trainer_metadata
    )
    
    # Train
    logger.info(f"\nStarting training for {args.epochs} epochs...")
    history = trainer.train(
        epochs=args.epochs,
        checkpoint_dir=str(output_dir),
        save_best_only=True,
        save_every_n_epochs=10
    )
    
    # Save final model with metadata
    logger.info("\nSaving final model...")
    final_checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_type': 'bilstm',
        'num_classes': metadata['num_classes'],
        'class_mapping': metadata['class_mapping'],
        'model_config': model_config,
        'training_config': training_config,
        'history': history,
        'best_val_acc': trainer.best_val_acc,
        'metadata': metadata
    }
    
    torch.save(final_checkpoint, output_dir / 'bilstm_classifier.pt')
    
    # Save training history
    with open(output_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    logger.info("="*60)
    logger.info("Training completed!")
    logger.info(f"Best validation accuracy: {trainer.best_val_acc:.4f}")
    logger.info(f"Model saved to: {output_dir}")
    logger.info("="*60)
    logger.info("\nNext step: Test the model with:")
    logger.info(f"  python test_bilstm_classifier.py --model {output_dir}/best_model.pt")


if __name__ == "__main__":
    main()
