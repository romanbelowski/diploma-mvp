"""Export a YOLOv8 PyTorch checkpoint to ONNX format.

Requires the optional export dependencies (``pip install -r requirements-export.txt``
or ``pip install -e ".[export]"``).

Examples:
    python scripts/export_onnx.py --model models/my_model.pt --imgsz 640
    python scripts/export_onnx.py --imgsz 1024 --output /tmp/my_model_1024.onnx
"""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export a YOLOv8 checkpoint to ONNX.")
    parser.add_argument(
        "--model",
        default="models/my_model.pt",
        help="Path to the source .pt checkpoint (default: models/my_model.pt)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Export input image size in pixels (default: 640)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Export with dynamic input shapes",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Simplify the exported ONNX graph (requires onnxslim)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output .onnx path (default: next to the source .pt file)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            dynamic=args.dynamic,
            simplify=args.simplify,
        )
    )

    if args.output:
        dest = Path(args.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(exported), str(dest))
        exported = dest

    size_mb = exported.stat().st_size / (1024 * 1024)
    print(
        f"Exported ONNX model: {exported} "
        f"({size_mb:.2f} MB, imgsz={args.imgsz}, opset={args.opset})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
