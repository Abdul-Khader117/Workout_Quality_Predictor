
import os
import psutil
import torch
import numpy as np
import cv2
import mediapipe as mp
import gc
import sys

def get_mem():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

print(f"Base PID memory: {get_mem():.2f} MB")

# Import models
from src.pose_estimation.mediapipe_pose import PoseEstimator
print(f"After importing PoseEstimator: {get_mem():.2f} MB")

from src.models.exercise_classifier import create_model
print(f"After importing create_model: {get_mem():.2f} MB")

# Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model_path = "artifacts/models/bilstm/best_model.pt"
if os.path.exists(model_path):
    print("Loading model...")
    checkpoint = torch.load(model_path, map_location=device)
    model_config = checkpoint.get("model_config", {"hidden_size": 73, "dropout": 0.2})
    num_classes = checkpoint.get("num_classes", 4)
    model = create_model("bilstm", num_classes, model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"After loading model: {get_mem():.2f} MB")
else:
    print("Model file not found")

# Load MediaPipe
print("Loading MediaPipe Pose...")
pe = PoseEstimator(model_complexity=1)
print(f"After loading MediaPipe: {get_mem():.2f} MB")

# Load OpenCV camera (simulated/dummy if possible)
print("Loading OpenCV...")
cap = cv2.VideoCapture(0)
if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f"After reading one frame: {get_mem():.2f} MB")
    cap.release()
print(f"After releasing camera: {get_mem():.2f} MB")

gc.collect()
print(f"After GC: {get_mem():.2f} MB")
