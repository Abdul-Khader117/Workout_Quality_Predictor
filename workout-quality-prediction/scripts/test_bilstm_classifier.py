"""
Test BiLSTM exercise classifier.

Evaluates trained model on test set and generates metrics.
"""

import sys

import numpy as np

import torch
import json
import logging
from pathlib import Path
import argparse
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.exercise_classifier import create_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_test_data(data_dir: Path):
    """Load test dataset."""
    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")
    
    with open(data_dir / "metadata.json", 'r') as f:
        metadata = json.load(f)
    
    return X_test, y_test, metadata


def evaluate_model(model, X_test, y_test, device='cuda'):
    """Evaluate model on test set."""
    model.eval()
    model.to(device)
    
    # Convert to tensor
    X_test_tensor = torch.from_numpy(X_test).float().to(device)
    
    # Predict
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        batch_size = 64
        for i in range(0, len(X_test_tensor), batch_size):
            batch = X_test_tensor[i:i+batch_size]
            outputs = model(batch)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    return all_preds, all_probs


def plot_confusion_matrix(y_true, y_pred, class_names, output_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path)
    logger.info(f"Confusion matrix saved to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Test BiLSTM exercise classifier')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--data-dir', type=str, default='data/processed/bilstm',
                        help='Directory with processed dataset')
    parser.add_argument('--output-dir', type=str, default='artifacts/models/bilstm',
                        help='Output directory for results')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for inference')
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("BiLSTM Exercise Classifier Testing")
    logger.info("="*60)
    
    # Load test data
    X_test, y_test, metadata = load_test_data(Path(args.data_dir))
    logger.info(f"Test set: {X_test.shape}")
    
    # Load model
    logger.info(f"\nLoading model from {args.model}...")
    checkpoint = torch.load(args.model, map_location=args.device, weights_only=False)
    
    model_config = checkpoint.get('model_config', {'hidden_size': 73, 'dropout': 0.2174})
    num_classes = checkpoint.get('num_classes', metadata['num_classes'])
    class_mapping = checkpoint.get('class_mapping', metadata['class_mapping'])
    
    model = create_model('bilstm', num_classes, model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    logger.info(f"Model loaded successfully")
    logger.info(f"Classes: {class_mapping}")
    
    # Evaluate
    logger.info("\nEvaluating model...")
    predictions, probabilities = evaluate_model(model, X_test, y_test, args.device)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average='weighted')
    
    logger.info("\n" + "="*60)
    logger.info("Test Results")
    logger.info("="*60)
    logger.info(f"Accuracy:  {accuracy:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    
    # Per-class metrics
    logger.info("\nPer-Class Metrics:")
    logger.info("-"*60)
    
    class_names = [k for k, v in sorted(class_mapping.items(), key=lambda x: x[1])]
    
    for i, class_name in enumerate(class_names):
        class_mask = y_test == i
        if class_mask.sum() == 0:
            continue
        
        class_preds = predictions[class_mask]
        class_true = y_test[class_mask]
        
        class_acc = accuracy_score(class_true, class_preds)
        class_prec, class_rec, class_f1, _ = precision_recall_fscore_support(
            class_true, class_preds, average='binary', pos_label=i, zero_division=0
        )
        
        logger.info(f"{class_name:20s}: Acc={class_acc:.4f}, Prec={class_prec:.4f}, "
                    f"Rec={class_rec:.4f}, F1={class_f1:.4f}")
    
    # Confusion matrix
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_confusion_matrix(y_test, predictions, class_names, output_dir / 'confusion_matrix.png')
    
    # Save results
    results = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'per_class_metrics': {}
    }
    
    for i, class_name in enumerate(class_names):
        class_mask = y_test == i
        if class_mask.sum() > 0:
            class_preds = predictions[class_mask]
            class_true = y_test[class_mask]
            class_acc = accuracy_score(class_true, class_preds)
            class_prec, class_rec, class_f1, _ = precision_recall_fscore_support(
                class_true, class_preds, average='binary', pos_label=i, zero_division=0
            )
            
            results['per_class_metrics'][class_name] = {
                'accuracy': float(class_acc),
                'precision': float(class_prec),
                'recall': float(class_rec),
                'f1_score': float(class_f1)
            }
    
    with open(output_dir / 'test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults saved to {output_dir}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
