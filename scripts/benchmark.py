"""Benchmark PyTorch vs ONNX Runtime CPU latency and full pipeline throughput."""

from __future__ import annotations

import argparse
import cProfile
import io
import os
import platform
import pstats
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.detection import YOLOv8Detector
from core.tracking import Tracker
from core.visualization import Visualizer


def get_cpu_model() -> str:
    """Return a human-readable CPU model name."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def load_frames(
    video_path: str | None,
    image_path: str | None,
    count: int,
    width: int,
    height: int,
) -> list[np.ndarray]:
    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            raise RuntimeError(f"Could not read image: {image_path}")
        return [frame.copy() for _ in range(count)]

    if video_path:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        frames: list[np.ndarray] = []
        while len(frames) < count:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        if not frames:
            raise RuntimeError(f"No frames read from: {video_path}")
        return frames

    rng = np.random.default_rng(42)
    base = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    return [base.copy() for _ in range(count)]


def _predict_single(
    model: YOLO,
    frame: np.ndarray,
    imgsz: int,
    conf: float,
    iou: float,
) -> list[dict[str, Any]]:
    results = model.predict(
        frame,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device="cpu",
        rect=False,
        verbose=False,
    )
    boxes = results[0].boxes
    if boxes is None or len(boxes.data) == 0:
        return []
    names = results[0].names
    dets: list[dict[str, Any]] = []
    for x1, y1, x2, y2, score, cls in boxes.data.tolist():
        cls_id = int(cls)
        dets.append(
            {
                "bbox": (float(x1), float(y1), float(x2), float(y2)),
                "confidence": float(score),
                "class_id": cls_id,
                "class_name": str(names[cls_id]),
            }
        )
    return dets


def benchmark_latency(
    model: YOLO,
    frames: list[np.ndarray],
    imgsz: int,
    conf: float,
    iou: float,
    warmup: int,
    runs: int,
) -> dict[str, float]:
    """Measure per-frame latency (ms) and throughput (FPS) over N timed runs."""
    for i in range(warmup):
        _predict_single(model, frames[i % len(frames)], imgsz, conf, iou)

    times_ms: list[float] = []
    for i in range(runs):
        frame = frames[i % len(frames)]
        t0 = time.perf_counter()
        _predict_single(model, frame, imgsz, conf, iou)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {"mean_ms": mean_ms, "p95_ms": p95_ms, "fps": fps}


def _bbox_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compare_parity(
    pt_dets: list[dict[str, Any]], onnx_dets: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare PyTorch and ONNX detections on the same frame."""
    pt_sorted = sorted(pt_dets, key=lambda d: d["confidence"], reverse=True)
    onnx_sorted = sorted(onnx_dets, key=lambda d: d["confidence"], reverse=True)
    same_count = len(pt_sorted) == len(onnx_sorted)
    same_classes = [d["class_name"] for d in pt_sorted] == [d["class_name"] for d in onnx_sorted]
    max_conf_diff = 0.0
    min_iou = 1.0 if pt_sorted and same_count else 0.0
    if same_count and pt_sorted:
        for p, o in zip(pt_sorted, onnx_sorted, strict=True):
            max_conf_diff = max(max_conf_diff, abs(p["confidence"] - o["confidence"]))
            min_iou = min(min_iou, _bbox_iou(p["bbox"], o["bbox"]))
    return {
        "pt_count": len(pt_sorted),
        "onnx_count": len(onnx_sorted),
        "same_classes": same_classes,
        "max_conf_diff": max_conf_diff,
        "min_iou": min_iou,
        "pt_dets": pt_sorted,
        "onnx_dets": onnx_sorted,
    }


def benchmark_full_pipeline(
    detector: YOLOv8Detector,
    frames: list[np.ndarray],
    conf: float,
    iou: float,
    draw_copy: bool = True,
) -> float:
    tracker = Tracker(max_age=30, min_hits=3, iou_threshold=0.3)
    visualizer = Visualizer()
    detector.detect(frames[0], conf=conf, iou=iou)

    t0 = time.perf_counter()
    for frame in frames:
        dets = detector.detect(frame, conf=conf, iou=iou)
        tracker.update(dets)
        tracks = tracker.active_tracks()
        canvas = frame.copy() if draw_copy else frame
        visualizer.draw_tracks(canvas, tracks)
    elapsed = time.perf_counter() - t0
    return len(frames) / elapsed if elapsed > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch vs ONNX Runtime on CPU and full pipeline throughput."
    )
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models" / "my_model.pt"))
    parser.add_argument(
        "--onnx",
        default=None,
        help="Optional .onnx model path to benchmark with ONNX Runtime on CPU",
    )
    parser.add_argument(
        "--image", default=None, help="Path to a single image frame (synthetic if omitted)"
    )
    parser.add_argument(
        "--video", default=None, help="Path to a video file (synthetic frames if omitted)"
    )
    parser.add_argument("--runs", type=int, default=30, help="Timed runs for latency stats")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup runs before timing")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Skip the Detect+Track+Draw pipeline throughput check",
    )
    parser.add_argument(
        "--parity",
        action="store_true",
        help="Compare PyTorch and ONNX detections on the first frame (requires --onnx)",
    )
    parser.add_argument(
        "--profile", action="store_true", help="Print top cProfile hotspots for full pipeline"
    )
    args = parser.parse_args()

    frames = load_frames(args.video, args.image, args.runs, args.width, args.height)
    ort_ver = None
    if args.onnx:
        import onnxruntime as ort

        ort_ver = ort.__version__

    print(
        f"CPU: {get_cpu_model()} "
        f"({os.cpu_count()} logical cores, PyTorch threads={torch.get_num_threads()})"
    )
    versions = (
        f"Python {platform.python_version()} | PyTorch {torch.__version__} | "
        f"Ultralytics {ultralytics.__version__}"
    )
    if ort_ver:
        versions += f" | ONNX Runtime {ort_ver}"
    print(versions)
    print(
        f"Model: {args.model} | imgsz={args.imgsz} | warmup={args.warmup} | runs={args.runs} | "
        f"frame={frames[0].shape[1]}x{frames[0].shape[0]}"
    )

    pt_model = YOLO(args.model)
    pt_model.to("cpu")
    pt_model.fuse()
    pt_stats = benchmark_latency(
        pt_model, frames, args.imgsz, args.conf, args.iou, args.warmup, args.runs
    )
    print(
        f"PyTorch CPU:      mean={pt_stats['mean_ms']:6.1f} ms | "
        f"p95={pt_stats['p95_ms']:6.1f} ms | {pt_stats['fps']:5.2f} FPS"
    )

    if args.onnx:
        onnx_model = YOLO(args.onnx, task="detect")
        onnx_stats = benchmark_latency(
            onnx_model, frames, args.imgsz, args.conf, args.iou, args.warmup, args.runs
        )
        speedup = pt_stats["mean_ms"] / onnx_stats["mean_ms"] if onnx_stats["mean_ms"] > 0 else 0.0
        print(
            f"ONNX Runtime CPU: mean={onnx_stats['mean_ms']:6.1f} ms | "
            f"p95={onnx_stats['p95_ms']:6.1f} ms | {onnx_stats['fps']:5.2f} FPS "
            f"({speedup:.2f}x vs PyTorch)"
        )

        if args.parity:
            pt_dets = _predict_single(pt_model, frames[0], args.imgsz, args.conf, args.iou)
            onnx_dets = _predict_single(onnx_model, frames[0], args.imgsz, args.conf, args.iou)
            parity = compare_parity(pt_dets, onnx_dets)
            print(
                f"Parity: pt={parity['pt_count']} onnx={parity['onnx_count']} | "
                f"same_classes={parity['same_classes']} | "
                f"max_conf_diff={parity['max_conf_diff']:.6f} | "
                f"min_iou={parity['min_iou']:.4f}"
            )
            for label, dets in (("PyTorch", parity["pt_dets"]), ("ONNX", parity["onnx_dets"])):
                summary = ", ".join(f"{d['class_name']} {d['confidence']:.4f}" for d in dets)
                print(f"  {label}: {summary or 'none'}")

    if not args.skip_pipeline:
        detector = YOLOv8Detector(args.model, imgsz=args.imgsz, device="cpu")
        detector.warmup()
        if args.profile:
            pr = cProfile.Profile()
            pr.enable()
            fps_full = benchmark_full_pipeline(detector, frames, args.conf, args.iou)
            pr.disable()
            print(f"Detect+Track+Draw: {fps_full:6.2f} FPS ({1000.0 / fps_full:.1f} ms/frame)")
            buf = io.StringIO()
            pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(20)
            print("\n--- cProfile top 20 (cumulative) ---")
            print(buf.getvalue())
        else:
            fps_full = benchmark_full_pipeline(detector, frames, args.conf, args.iou)
            print(f"Detect+Track+Draw: {fps_full:6.2f} FPS ({1000.0 / fps_full:.1f} ms/frame)")


if __name__ == "__main__":
    main()
