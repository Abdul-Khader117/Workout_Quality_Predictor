# Workout Quality Prediction

A deep learning system for real-time exercise classification and quality assessment using pose estimation and BiLSTM neural networks.

## Project Structure

```
workout-quality-prediction/
├── artifacts/              # Model outputs and results
│   ├── models/            # Trained model checkpoints
│   │   └── bilstm/       # BiLSTM classifier models
│   ├── outputs/          # Generated videos and visualizations
│   └── results/          # Test results and metrics
├── logs/                  # Execution logs (timestamped)
├── data/                  # Dataset and processed data
│   ├── processed/        # Preprocessed features
│   └── exercise_dataset/ # Raw exercise videos and annotations
├── src/                   # Source code
│   ├── feature_extraction/   # Feature extraction modules
│   ├── inference/            # Inference and real-time processing
│   ├── models/               # Model architectures
│   ├── pose_estimation/      # Pose estimation with MediaPipe
│   ├── storage/              # Data loading and storage
│   ├── training/             # Training utilities
│   ├── logger.py             # Centralized logging
│   ├── exception.py          # Custom exception handling
│   └── utils.py              # Utility functions
├── scripts/               # Training and testing scripts
│   ├── prepare_bilstm_dataset.py
│   ├── train_bilstm_classifier.py
│   ├── test_bilstm_classifier.py
│   └── process_video_file.py
├── config/                # Configuration files
│   └── config.yaml
├── notebooks/             # Jupyter notebooks (for future analysis)
├── run_bilstm_realtime.py # Main real-time inference script
├── run_exercise_classifier.py
├── requirements.txt
└── README.md
```

## Features

- **Real-time Exercise Classification**: Classify exercises in real-time using webcam
- **BiLSTM Architecture**: Temporal modeling with bidirectional LSTM
- **Pose Estimation**: MediaPipe-based pose landmark detection
- **Mixed Features**: Combination of spatial and temporal features
- **Confidence Thresholding**: Detect unknown exercises with confidence scores
- **Comprehensive Logging**: Detailed logging for all major operations
- **Exception Handling**: Custom exception handling with detailed error messages

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd workout-quality-prediction
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Real-time Exercise Classification

Run the BiLSTM classifier on webcam feed:

```bash
python run_bilstm_realtime.py --model artifacts/models/bilstm/best_model.pt --confidence-threshold 0.5
```

Options:
- `--model`: Path to trained model checkpoint (default: `artifacts/models/bilstm/best_model.pt`)
- `--scaler`: Path to fitted StandardScaler (default: `data/processed/bilstm/scaler.pkl`)
- `--confidence-threshold`: Minimum confidence for predictions (default: 0.5)
- `--camera-id`: Camera device ID (default: 0)
- `--device`: Device for inference (`cuda` or `cpu`)

### Training

#### 1. Prepare Dataset

```bash
python scripts/prepare_bilstm_dataset.py --data-dir data/exercise_dataset --output-dir data/processed/bilstm
```

#### 2. Train BiLSTM Classifier

```bash
python scripts/train_bilstm_classifier.py --data-dir data/processed/bilstm --output-dir artifacts/models/bilstm --epochs 73
```

Options:
- `--data-dir`: Directory with processed dataset
- `--output-dir`: Output directory for trained model (default: `artifacts/models/bilstm`)
- `--batch-size`: Batch size for training (default: 54)
- `--epochs`: Number of training epochs (default: 73)
- `--learning-rate`: Learning rate (default: 0.0004)
- `--device`: Device to use for training

#### 3. Test Model

```bash
python scripts/test_bilstm_classifier.py --model artifacts/models/bilstm/best_model.pt
```

### Processing Video Files

Process a video file and save annotated output:

```bash
python scripts/process_video_file.py --input path/to/video.mp4 --output artifacts/outputs/annotated.mp4
```

## Logging

All major operations are logged to timestamped files in the `logs/` directory. Each log file is named with the format `MM_DD_YYYY_HH_MM_SS.log`.

Logs include:
- Training progress and metrics
- Model loading and inference
- Data processing steps
- Errors and exceptions with detailed traceback

## Model Architecture

### BiLSTM Classifier

- **Input**: Temporal sequence of mixed features (30 frames × 78 features)
- **Architecture**: 
  - Bidirectional LSTM layers
  - Fully connected layers with dropout
  - Softmax output for classification
- **Features**: 
  - Spatial features (angles, distances, positions)
  - Temporal features (velocity, acceleration)
  - Normalized with StandardScaler

## Supported Exercises

The model currently supports classification of the following exercises:
- Barbell Squat
- Bench Press
- Bent Over Row
- Bicep Curls
- Deadlift
- Lat Pulldowns
- Lateral Raises
- Leg Press
- Overhead Press
- Pull-ups
- Push-ups

## Configuration

Edit `config/config.yaml` to customize:
- Model hyperparameters
- Training configuration
- Data processing settings
- Pose estimation parameters

## Development

### Adding New Exercises

1. Collect video data for the new exercise
2. Process and annotate the data
3. Add to dataset in `data/exercise_dataset/`
4. Retrain the model with updated dataset

### Custom Exception Handling

The project uses custom exception handling for detailed error reporting:

```python
from src.exception import CustomException
import sys

try:
    # Your code here
    pass
except Exception as e:
    raise CustomException(e, sys)
```

### Logging

Import and use the centralized logger:

```python
from src.logger import logging

logger = logging.getLogger(__name__)
logger.info("Your message here")
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- OpenCV
- MediaPipe
- NumPy
- scikit-learn
- tqdm

See `requirements.txt` for complete list.

## License

[Your License Here]

## Acknowledgments

- MediaPipe for pose estimation
- PyTorch for deep learning framework
