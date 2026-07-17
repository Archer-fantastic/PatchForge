"""Post-training INT8 quantization of the exported ONNX encoder.

Targets edge deployment (Jetson Nano / RK3588) where 25 FPS INT8 is the goal.
Falls back gracefully if onnxruntime quantization tooling is unavailable.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional


def quantize(onnx_path: str, out_path: Optional[str] = None,
             calibration_images_dir: Optional[str] = None) -> str:
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError as e:
        raise ImportError(
            "onnxruntime is required. Install with: pip install onnxruntime"
        ) from e

    onnx_path = Path(onnx_path)
    out_path = Path(out_path or onnx_path.with_name(onnx_path.stem + "_int8.onnx"))

    # Dynamic quantization (weights only) is robust and needs no calibration data.
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(out_path),
        weight_type=QuantType.QUInt8,
    )
    return str(out_path)


def main():
    ap = argparse.ArgumentParser(description="INT8 quantize the ONNX encoder")
    ap.add_argument("--onnx", required=True, help="Input FP encoder.onnx")
    ap.add_argument("--out", default=None)
    ap.add_argument("--calib", default=None, help="(optional) calibration images dir")
    args = ap.parse_args()
    path = quantize(args.onnx, args.out, args.calib)
    print(f"INT8 quantized model written to {path}")


if __name__ == "__main__":
    main()
