"""
Main CLI for exercise classification inference.

Usage:
    # Real-time webcam
    python run_exercise_classifier.py --mode webcam --model_path artifacts/models/exercise_classifier_lightweight.pt
    
    # Offline video
    python run_exercise_classifier.py --mode video --video_path input.mp4 --output_path output.mp4
"""

import argparse
import yaml
import json
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from inference.video_processor import VideoExerciseClassifier
from inference.real_time_analyzer import RealtimeExerciseClassifier

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str, model_config_path: str = None) -> dict:
    """Load configuration from YAML and model config."""
    # Load main config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load model config if available
    if model_config_path and Path(model_config_path).exists():
        with open(model_config_path, 'r') as f:
            model_config = json.load(f)
        
        # Merge configs
        config['model_type'] = model_config.get('model_type')
        config['num_classes'] = model_config.get('num_classes')
        config['class_mapping'] = model_config.get('class_mapping')
        config['temporal_window'] = model_config.get('temporal_window', config['preprocessing']['temporal_window'])
        config['model_config'] = model_config.get('model_config', {})
    
    return config


def run_webcam_mode(args, config):
    """Run real-time webcam classification."""
    logger.info("Starting webcam mode...")
    
    # Determine window size
    window_size = config.get('temporal_window', config['preprocessing']['temporal_window'])
    
    # Create classifier
    classifier = RealtimeExerciseClassifier(
        model_path=args.model_path,
        config=config,
        device=args.device,
        window_size=window_size
    )
    
    # Run inference
    classifier.run_webcam_inference(
        camera_id=args.camera_id,
        display_fps=True,
        skip_frames=config.get('inference_params', {}).get('skip_frames', 1)
    )


def run_video_mode(args, config):
    """Run offline video classification."""
    logger.info(f"Processing video: {args.video_path}")
    
    # Create classifier
    classifier = VideoExerciseClassifier(
        model_path=args.model_path,
        config=config,
        device=args.device
    )
    
    # Process video
    results = classifier.process_video(
        video_path=args.video_path,
        output_path=args.output_path if args.save_output else None,
        display=args.display
    )
    
    # Print results
    logger.info("\n" + "="*50)
    logger.info("CLASSIFICATION RESULTS")
    logger.info("="*50)
    logger.info(f"Video: {results['video_path']}")
    logger.info(f"Predicted Exercise: {results['overall_prediction']}")
    logger.info(f"Confidence: {results['overall_confidence']:.2f}")
    logger.info(f"Processed Frames: {results['processed_frames']}/{results['total_frames']}")
    
    if args.save_output:
        logger.info(f"Output saved to: {results['output_path']}")
    
    logger.info("="*50)


def main():
    parser = argparse.ArgumentParser(
        description='Exercise Classification Inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Real-time webcam with lightweight model
  python run_exercise_classifier.py --mode webcam --model_path artifacts/models/exercise_classifier_lightweight.pt
  
  # Offline video with medium model
  python run_exercise_classifier.py --mode video --video_path input.mp4 --output_path output.mp4 --save_output
  
  # Use specific camera
  python run_exercise_classifier.py --mode webcam --camera_id 1
        """
    )
    
    # Mode selection
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['webcam', 'video'],
        help='Inference mode'
    )
    
    # Model and config paths
    parser.add_argument(
        '--model_path',
        type=str,
        default='artifacts/models/exercise_classifier_best.pt',
        help='Path to trained model checkpoint'
    )
    
    parser.add_argument(
        '--config_path',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--model_config_path',
        type=str,
        default='artifacts/models/model_config.json',
        help='Path to model configuration file'
    )
    
    # Video mode arguments
    parser.add_argument(
        '--video_path',
        type=str,
        help='Input video path (for video mode)'
    )
    
    parser.add_argument(
        '--output_path',
        type=str,
        help='Output video path (for video mode)'
    )
    
    parser.add_argument(
        '--save_output',
        action='store_true',
        help='Save output video'
    )
    
    # Webcam mode arguments
    parser.add_argument(
        '--camera_id',
        type=int,
        default=0,
        help='Camera device ID (for webcam mode)'
    )
    
    # Display options
    parser.add_argument(
        '--display',
        action='store_true',
        default=True,
        help='Display video during processing'
    )
    
    # Device
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to run inference on'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.mode == 'video' and not args.video_path:
        parser.error("--video_path is required for video mode")
    
    if args.save_output and args.mode == 'video' and not args.output_path:
        # Auto-generate output path
        video_path = Path(args.video_path)
        args.output_path = str(video_path.parent / f"{video_path.stem}_classified{video_path.suffix}")
        logger.info(f"Auto-generated output path: {args.output_path}")
    
    # Load configuration
    logger.info(f"Loading configuration from {args.config_path}")
    config = load_config(args.config_path, args.model_config_path)
    
    # Check if model exists
    if not Path(args.model_path).exists():
        logger.error(f"Model not found: {args.model_path}")
        logger.info("Please train a model first using train_exercise_classifier.py")
        return
    
    # Run inference
    if args.mode == 'webcam':
        run_webcam_mode(args, config)
    else:
        run_video_mode(args, config)


if __name__ == '__main__':
    main()
