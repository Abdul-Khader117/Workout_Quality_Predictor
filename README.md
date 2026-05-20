# Work-Out-Quality-Predictor (RepAI)

A comprehensive deep learning system for real-time exercise classification, repetition counting, and form quality assessment. The project features a Python-based backend that handles pose estimation and neural network inference, and a modern Next.js frontend for live workout monitoring.

## Quick Start Guide

This guide assumes you have freshly cloned the repository and have the `data` folder ready.

### Prerequisites
- **Python 3.10+** (for the backend ML pipeline)
- **Node.js 18+** (for the frontend web application)
- **Git**

### 1. Place Your Data Folder
Ensure your `data` folder is placed inside the `workout-quality-prediction` directory.
```
workout-quality-prediction/
├── data/
│   ├── exercise_dataset/    # Raw videos and annotations
│   └── processed/           # Processed features
...
```

### 2. Backend Setup (Python)

The backend handles the BiLSTM neural network, MediaPipe pose tracking, and real-time form scoring.

Open a terminal and run the following commands:
```bash
# Navigate to the backend directory
cd workout-quality-prediction

# Create and activate a virtual environment
python -m venv env

# Activate environment (Windows)
env\Scripts\activate
# Activate environment (Mac/Linux)
# source env/bin/activate

# Install specific versions of core libraries
pip install numpy==1.26.4

# Install PyTorch (CPU version shown; adjust for CUDA if you have an Nvidia GPU)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies from requirements
pip install -r requirements.txt --no-deps
pip install opencv-python mediapipe matplotlib scipy fastapi uvicorn python-multipart
```

### 3. Frontend Setup (Next.js)

The frontend provides a sleek UI to view your webcam feed and real-time exercise metrics.

Open a **new, second terminal** and run:
```bash
# Navigate to the frontend directory
cd repai-frontend

# Install Node.js dependencies
npm install
```

---

## Running the Application

To run the full application, you need to start both the backend server and the frontend web app simultaneously.

### 1. Start the Backend API
In your first terminal (with the python `env` activated):
```bash
cd workout-quality-prediction
python api_server.py
```
*(The backend will start running on `http://localhost:8000`)*

### 2. Start the Frontend Server
In your second terminal:
```bash
cd repai-frontend
npm run dev
```
*(The frontend will start running on `http://localhost:3000`)*

### 3. Access the Web App
Open your browser and navigate to **[http://localhost:3000](http://localhost:3000)**. Click "Start Workout Session" to grant webcam access and begin your workout!

---

## Training the Model (Optional)

If you brought your own `data` folder and wish to retrain the neural network from scratch, run these commands from the `workout-quality-prediction` directory:

```bash
# 1. Process the raw pose data into features
python scripts/prepare_bilstm_dataset.py

# 2. Train the BiLSTM classifier
python scripts/train_bilstm_classifier.py

# 3. Test the trained model
python scripts/test_bilstm_classifier.py --model artifacts/models/bilstm/best_model.pt
```

## Documentation
For a complete architectural overview, features, and deep dive into the math and machine learning pipeline, please see the [PROJECT_SUMMARY_REPORT.md](./PROJECT_SUMMARY_REPORT.md) included in this repository.
