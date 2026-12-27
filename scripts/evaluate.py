"""Thin evaluation wrapper around Ultralytics YOLOv8 validation.

Prints overall and per-class precision, recall, mAP50 and mAP50-95, and
optionally writes the metrics to a JSON file.

Example:
    python scripts/evaluate.py --model models/my_model.pt --data data.yaml --imgsz 640
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def per_class_metrics(box: Any, names: dict[int, str]) -> dict[str, dict[str, float]]:
    """Return metrics for each class that occurs in the evaluated split.

    Ultralytics stores per-class results only for classes with labels in the
    split (``box.ap_class_index``). A split without some classes, such as the
    VisDrone set without ``ifv`` and ``tank``, therefore has fewer rows than
    ``names``. Classes that are absent from the split are not reported.
    """
    per_class: dict[str, dict[str, float]] = {}
    for i, class_id in enumerate(box.ap_class_index):
        p, rec, ap50, ap = box.class_result(i)
        per_class[str(names[int(class_id)])] = {
            "precision": round(float(p), 4),
            "recall": round(float(rec), 4),
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(ap), 4),
        }
    return per_class


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a YOLOv8 checkpoint on a YOLO-format validation split."
    )
    parser.add_argument(
        "--model",
        default="models/my_model.pt",
        help="Model weights path (default: models/my_model.pt)",
    )
    parser.add_argument(
        "--data",
        default="data.yaml",
        help="Path to YOLO dataset YAML (default: data.yaml)",
    )
    parser.add_argument(
        "--split",
        default="val",
        choices=("train", "val", "test"),
        help="Dataset split to evaluate (default: val)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Validation image size in pixels (default: 640)",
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
        help="Evaluation device, e.g. 'cpu' or '0' (default: cpu)",
    )
    parser.add_argument(
        "--save-json",
        default=None,
        help="Optional path to save evaluation metrics as JSON",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for label, raw in (("Model", args.model), ("Dataset config", args.data)):
        if not Path(raw).is_file():
            raise SystemExit(f"{label} not found: {raw}")

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=False,
        verbose=False,
    )

    metrics: dict[str, Any] = {
        "model": str(args.model),
        "data": str(args.data),
        "split": args.split,
        "imgsz": args.imgsz,
        "overall": {
            "precision": round(float(results.box.mp), 4),
            "recall": round(float(results.box.mr), 4),
            "mAP50": round(float(results.box.map50), 4),
            "mAP50_95": round(float(results.box.map), 4),
        },
        "per_class": {},
    }

    print(
        f"Overall (imgsz={args.imgsz}): "
        f"P={metrics['overall']['precision']:.4f} "
        f"R={metrics['overall']['recall']:.4f} "
        f"mAP50={metrics['overall']['mAP50']:.4f} "
        f"mAP50-95={metrics['overall']['mAP50_95']:.4f}"
    )

    for cname, values in per_class_metrics(results.box, model.names).items():
        metrics["per_class"][cname] = values
        print(
            f"  {cname:8s} P={values['precision']:.4f} R={values['recall']:.4f} "
            f"mAP50={values['mAP50']:.4f} mAP50-95={values['mAP50_95']:.4f}"
        )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Saved metrics to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
