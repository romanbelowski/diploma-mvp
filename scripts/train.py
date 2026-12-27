"""Thin training wrapper around Ultralytics YOLOv8.

Defaults match the shipped ``models/my_model.pt`` ("Kaggle v2") checkpoint:
YOLOv8s, imgsz=1024, 81 epochs (the Kaggle run used max 100 epochs with
patience=25 and stopped early at epoch 81), batch=16, cos_lr=True,
close_mosaic=15, seed=42, and the augmentations recorded in the checkpoint's
``train_args``. Any parameter not listed here uses the Ultralytics default.

Example:
    python scripts/train.py --data data.yaml --device 0
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a YOLOv8 detection model with the Kaggle v2 defaults."
    )
    parser.add_argument(
        "--data",
        default="data.yaml",
        help="Path to YOLO dataset YAML (default: data.yaml)",
    )
    parser.add_argument(
        "--model",
        default="yolov8s.pt",
        help="Base weights or model YAML (default: yolov8s.pt)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=81,
        help="Training epochs (default: 81; Kaggle v2 early-stopped at epoch 81 of 100)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=25,
        help="Early-stopping patience in epochs (default: 25)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1024,
        help="Training image size in pixels (default: 1024)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Training device, e.g. '0' for GPU or 'cpu' (default: cpu)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="DataLoader worker threads (default: 4)",
    )
    parser.add_argument(
        "--optimizer",
        default="auto",
        help="Optimizer passed to Ultralytics (default: auto; resolved to AdamW in Kaggle v2)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--close-mosaic",
        type=int,
        default=15,
        help="Disable mosaic augmentation for the last N epochs (default: 15)",
    )
    parser.add_argument(
        "--no-cos-lr",
        action="store_true",
        help="Disable cosine learning-rate schedule (enabled by default)",
    )
    parser.add_argument(
        "--project",
        default="runs/train",
        help="Output project directory (default: runs/train)",
    )
    parser.add_argument(
        "--name",
        default="yolov8s_1024",
        help="Run name inside --project (default: yolov8s_1024)",
    )
    return parser


def build_train_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Build keyword arguments for ``YOLO.train`` matching the Kaggle v2 run."""
    return {
        "data": str(args.data),
        "epochs": args.epochs,
        "patience": args.patience,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
        "pretrained": True,
        "optimizer": args.optimizer,
        "cos_lr": not args.no_cos_lr,
        "close_mosaic": args.close_mosaic,
        "hsv_h": 0.015,
        "hsv_s": 0.6,
        "hsv_v": 0.4,
        "degrees": 10.0,
        "translate": 0.1,
        "scale": 0.5,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.1,
        "seed": args.seed,
        "plots": True,
        "verbose": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_path = Path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"Dataset config not found: {data_path}")

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(**build_train_kwargs(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
