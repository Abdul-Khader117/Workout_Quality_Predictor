"""
Test BiLSTM model on a video file from the dataset.
"""

import torch
import numpy as np
import pickle
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from feature_extraction.mixed_features import MixedFeatureExtractor, create_windows
from models.exercise_classifier import create_model

# Configuration
VIDEO_FILE = "barbell biceps curl/Final_good_form.mp4"  # Will use pose data instead
POSE_FILE = "data/exercise_dataset/pose_data/bicep_curls/Final_good_form_poses.npy"
MODEL_PATH = "artifacts/models/bilstm/best_model.pt"
SCALER_PATH = "data/processed/bilstm/scaler.pkl"

print("="*60)
print("Testing BiLSTM Model on Video File")
print("="*60)

# Load pose data
print(f"\n📹 Loading pose data from: {POSE_FILE}")
pose_data = np.load(POSE_FILE)
print(f"   Shape: {pose_data.shape}")
print(f"   Frames: {pose_data.shape[0]}")

# Load scaler
print(f"\n📊 Loading scaler from: {SCALER_PATH}")
with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

# Initialize feature extractor
extractor = MixedFeatureExtractor(use_scaler=True)
extractor.scaler = scaler

# Create windows
print(f"\n🪟 Creating 30-frame windows...")
windows, valid_mask = create_windows(pose_data, window_size=30, stride=15)
print(f"   Created {len(windows)} windows")

# Extract features for all windows
print(f"\n🔧 Extracting mixed features (78 dimensions)...")
features_list = []
for i, window in enumerate(windows):
    features = extractor.extract_and_normalize(window)
    features_list.append(features)
    if i == 0:
        print(f"   First window features shape: {features.shape}")

features_array = np.array(features_list)  # (N, 30, 78)
print(f"   Total features shape: {features_array.shape}")

# Load model
print(f"\n🤖 Loading model from: {MODEL_PATH}")
checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)

# Check class mapping
class_mapping = checkpoint.get('class_mapping', {})
num_classes = checkpoint.get('num_classes', 4)
print(f"   Num classes: {num_classes}")
print(f"   Class mapping: {class_mapping}")

if not class_mapping:
    print("\n⚠️  WARNING: No class mapping found in checkpoint!")
    print("   Using default mapping...")
    class_mapping = {
        'bicep_curls': 0,
        'push_ups': 1,
        'barbell_squat': 2,
        'overhead_press': 3
    }

id_to_class = {v: k for k, v in class_mapping.items()}

# Create model
model_config = checkpoint.get('model_config', {'hidden_size': 73, 'dropout': 0.2174})
model = create_model('bilstm', num_classes, model_config)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"   Model loaded successfully")

# Run inference on all windows
print(f"\n🎯 Running inference on {len(features_array)} windows...")
print("-"*60)

features_tensor = torch.from_numpy(features_array).float()

with torch.no_grad():
    outputs = model(features_tensor)
    probs = torch.softmax(outputs, dim=1)
    confidences, predictions = torch.max(probs, dim=1)

# Analyze predictions
predictions_np = predictions.numpy()
confidences_np = confidences.numpy()

print(f"\n📊 Prediction Results:")
print("-"*60)

for i in range(min(10, len(predictions_np))):  # Show first 10 windows
    pred_id = predictions_np[i]
    confidence = confidences_np[i]
    class_name = id_to_class.get(pred_id, f"Class_{pred_id}")
    
    print(f"Window {i+1:2d}: {class_name:20s} (confidence: {confidence:.4f})")

# Overall statistics
print(f"\n📈 Overall Statistics:")
print("-"*60)

from collections import Counter
pred_counts = Counter([id_to_class.get(p, f"Class_{p}") for p in predictions_np])

print(f"Prediction distribution:")
for class_name, count in pred_counts.most_common():
    percentage = (count / len(predictions_np)) * 100
    print(f"   {class_name:20s}: {count:3d} windows ({percentage:5.1f}%)")

print(f"\nAverage confidence: {confidences_np.mean():.4f}")
print(f"Min confidence: {confidences_np.min():.4f}")
print(f"Max confidence: {confidences_np.max():.4f}")

# Check if predictions are correct (should be bicep_curls)
expected_class = "bicep_curls"
correct_predictions = sum(1 for p in predictions_np if id_to_class.get(p) == expected_class)
accuracy = (correct_predictions / len(predictions_np)) * 100

print(f"\n✅ Expected class: {expected_class}")
print(f"   Correct predictions: {correct_predictions}/{len(predictions_np)} ({accuracy:.1f}%)")

if accuracy > 50:
    print(f"\n✅ Model is working correctly on video file!")
else:
    print(f"\n⚠️  Model may have issues - low accuracy on known video")

print("\n" + "="*60)
