"""
Installation verification script for Workout Quality Prediction project.
Checks all required packages and their versions.
"""

import sys

def check_package(package_name, import_name=None, version_attr='__version__'):
    """Check if a package is installed and print its version."""
    if import_name is None:
        import_name = package_name
    
    try:
        module = __import__(import_name)
        version = getattr(module, version_attr, 'Unknown')
        print(f"✓ {package_name:20s} {version}")
        return True
    except ImportError:
        print(f"✗ {package_name:20s} NOT INSTALLED")
        return False

def main():
    print("="*60)
    print("Workout Quality Prediction - Installation Verification")
    print("="*60)
    print()
    
    print(f"Python version: {sys.version}")
    print()
    
    print("Checking required packages:")
    print("-"*60)
    
    all_ok = True
    
    # Core packages
    print("\n[Core Deep Learning]")
    all_ok &= check_package("torch")
    all_ok &= check_package("torchvision")
    all_ok &= check_package("torchaudio")
    
    # Check PyTorch CUDA availability
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        device = "CUDA (GPU)" if cuda_available else "CPU"
        print(f"  → PyTorch device: {device}")
        if not cuda_available:
            print(f"  → Running on CPU (expected for this setup)")
    except:
        pass
    
    # Computer Vision
    print("\n[Computer Vision & Pose Estimation]")
    all_ok &= check_package("opencv-python", "cv2")
    all_ok &= check_package("mediapipe")
    
    # Data Processing
    print("\n[Data Processing]")
    all_ok &= check_package("numpy")
    all_ok &= check_package("pandas")
    all_ok &= check_package("scipy")
    
    # Check NumPy version compatibility
    try:
        import numpy as np
        np_version = np.__version__
        major_version = int(np_version.split('.')[0])
        if major_version >= 2:
            print(f"  ⚠ WARNING: NumPy {np_version} detected. PyTorch 2.5 requires numpy<2.0")
            print(f"  → Run: pip install 'numpy<2.0'")
            all_ok = False
    except:
        pass
    
    # Machine Learning
    print("\n[Machine Learning]")
    all_ok &= check_package("scikit-learn", "sklearn")
    
    # Utilities
    print("\n[Configuration & Utilities]")
    all_ok &= check_package("yaml", "yaml")
    all_ok &= check_package("tqdm")
    all_ok &= check_package("dotenv", "dotenv")
    
    # Visualization
    print("\n[Visualization]")
    all_ok &= check_package("matplotlib")
    all_ok &= check_package("seaborn")
    all_ok &= check_package("plotly")
    
    # Video Processing
    print("\n[Video Processing]")
    all_ok &= check_package("imageio")
    
    # Logging & Monitoring
    print("\n[Logging & Monitoring]")
    all_ok &= check_package("tensorboard")
    all_ok &= check_package("wandb")
    
    # Testing
    print("\n[Testing]")
    all_ok &= check_package("pytest")
    
    # Jupyter
    print("\n[Jupyter]")
    all_ok &= check_package("jupyter_core", "jupyter_core")
    all_ok &= check_package("ipykernel")
    
    # Additional
    print("\n[Additional Utilities]")
    all_ok &= check_package("protobuf", "google.protobuf", 'version')
    
    print()
    print("="*60)
    
    if all_ok:
        print("✓ ALL PACKAGES INSTALLED SUCCESSFULLY!")
        print()
        print("Next steps:")
        print("  1. Review the README.md for usage instructions")
        print("  2. Try running: python run_bilstm_realtime.py --help")
        print("  3. Check the INSTALLATION.md for troubleshooting tips")
    else:
        print("✗ SOME PACKAGES ARE MISSING OR INCOMPATIBLE")
        print()
        print("Please install missing packages:")
        print("  pip install -r requirements.txt")
        print()
        print("For PyTorch CPU version:")
        print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu")
    
    print("="*60)
    
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
