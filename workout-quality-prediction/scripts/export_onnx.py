"""
Export trained BiLSTM model to ONNX format for optimized CPU/edge inference.

Usage:
    python scripts/export_onnx.py --model artifacts/models/bilstm/best_model.pt --output artifacts/models/bilstm/model.onnx

Optionally runs a latency benchmark comparing PyTorch vs ONNX Runtime.
"""

import torch
import numpy as np
import argparse
import time
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.exercise_classifier import create_model


def export_to_onnx(
    model_path: str,
    output_path: str,
    window_size: int = 30,
    input_features: int = 78,
    opset_version: int = 14,
):
    """
    Export a PyTorch model checkpoint to ONNX.

    Args:
        model_path: Path to .pt checkpoint.
        output_path: Where to save .onnx file.
        window_size: Temporal window size.
        input_features: Number of input features per frame.
        opset_version: ONNX opset version.
    """
    print(f"Loading checkpoint: {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    # Determine model type
    model_type = checkpoint.get("model_type", "bilstm")
    num_classes = checkpoint.get("num_classes", 4)
    model_config = checkpoint.get("model_config", {"hidden_size": 73, "dropout": 0.2174})

    model = create_model(model_type, num_classes, model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Dummy input
    dummy_input = torch.randn(1, window_size, input_features)

    # Export
    print(f"Exporting to ONNX (opset {opset_version})...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={
            "features": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
    )
    print(f"ONNX model saved to: {output_path}")

    return model, dummy_input


def verify_onnx(model_path: str, onnx_path: str, dummy_input: torch.Tensor, model: torch.nn.Module):
    """Verify ONNX model produces the same output as PyTorch."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("⚠️  onnxruntime not installed — skipping verification")
        print("   Install with: pip install onnxruntime")
        return

    # PyTorch output
    with torch.no_grad():
        pt_output = model(dummy_input).numpy()

    # ONNX Runtime output
    session = ort.InferenceSession(onnx_path)
    ort_output = session.run(None, {"features": dummy_input.numpy()})[0]

    # Compare
    max_diff = np.abs(pt_output - ort_output).max()
    print(f"Max difference (PyTorch vs ONNX): {max_diff:.8f}")

    if max_diff < 1e-5:
        print("✅ Verification PASSED — outputs match")
    else:
        print(f"⚠️  Outputs differ by {max_diff:.6f} (may be acceptable for float32)")


def benchmark(model: torch.nn.Module, onnx_path: str, dummy_input: torch.Tensor, n_runs: int = 100):
    """Compare PyTorch vs ONNX Runtime inference latency."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("⚠️  onnxruntime not installed — skipping benchmark")
        return

    # PyTorch benchmark
    model.eval()
    with torch.no_grad():
        # Warmup
        for _ in range(10):
            model(dummy_input)
        # Timed
        start = time.perf_counter()
        for _ in range(n_runs):
            model(dummy_input)
        pt_time = (time.perf_counter() - start) / n_runs * 1000  # ms

    # ONNX benchmark
    session = ort.InferenceSession(onnx_path)
    np_input = dummy_input.numpy()
    # Warmup
    for _ in range(10):
        session.run(None, {"features": np_input})
    # Timed
    start = time.perf_counter()
    for _ in range(n_runs):
        session.run(None, {"features": np_input})
    ort_time = (time.perf_counter() - start) / n_runs * 1000  # ms

    print(f"\n{'='*50}")
    print(f"Inference Latency Benchmark ({n_runs} runs, CPU)")
    print(f"{'='*50}")
    print(f"PyTorch:      {pt_time:.2f} ms/inference")
    print(f"ONNX Runtime: {ort_time:.2f} ms/inference")
    speedup = pt_time / ort_time if ort_time > 0 else 0
    print(f"Speedup:      {speedup:.2f}x")


def main():
    parser = argparse.ArgumentParser(description="Export BiLSTM to ONNX")
    parser.add_argument("--model", type=str, default="artifacts/models/bilstm/best_model.pt",
                        help="Path to PyTorch model checkpoint")
    parser.add_argument("--output", type=str, default="artifacts/models/bilstm/model.onnx",
                        help="Output ONNX file path")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--input-features", type=int, default=78)
    parser.add_argument("--benchmark", action="store_true", help="Run latency benchmark")
    parser.add_argument("--opset", type=int, default=14, help="ONNX opset version")
    args = parser.parse_args()

    # Ensure output directory exists
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Export
    model, dummy_input = export_to_onnx(
        args.model, args.output, args.window_size, args.input_features, args.opset
    )

    # Verify
    verify_onnx(args.model, args.output, dummy_input, model)

    # Benchmark
    if args.benchmark:
        benchmark(model, args.output, dummy_input)


if __name__ == "__main__":
    main()
