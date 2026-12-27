"""Benchmark detect-only and full detect+track+draw pipeline throughput."""

import argparse
import cProfile
import io
import os
import platform
import pstats
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.detection import YOLOv8Detector
from core.tracking import Tracker
from core.visualization import Visualizer


def load_frames(video_path: str | None, count: int, width: int, height: int) -> list[np.ndarray]:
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


def benchmark_detect_only(
    detector: YOLOv8Detector, frames: list[np.ndarray], conf: float, iou: float
) -> float:
    detector.detect(frames[0], conf=conf, iou=iou)  # warm-up
    t0 = time.perf_counter()
    for frame in frames:
        detector.detect(frame, conf=conf, iou=iou)
    elapsed = time.perf_counter() - t0
    return len(frames) / elapsed if elapsed > 0 else 0.0


def benchmark_full_pipeline(
    detector: YOLOv8Detector,
    frames: list[np.ndarray],
    conf: float,
    iou: float,
    draw_copy: bool = True,
) -> float:
    tracker = Tracker(max_age=30, min_hits=3, iou_threshold=0.3)
    visualizer = Visualizer()
    detector.detect(frames[0], conf=conf, iou=iou)  # warm-up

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
        description="Benchmark YOLOv8 detection and tracking pipeline."
    )
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models" / "my_model.pt"))
    parser.add_argument(
        "--video", default=None, help="Path to a video file (synthetic frames if omitted)"
    )
    parser.add_argument("--frames", type=int, default=60, help="Number of frames to benchmark")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--profile", action="store_true", help="Print top cProfile hotspots for full pipeline"
    )
    args = parser.parse_args()

    frames = load_frames(args.video, args.frames, args.width, args.height)
    detector = YOLOv8Detector(args.model, imgsz=args.imgsz)
    detector.warmup()
    if detector.model is None:
        raise RuntimeError(f"Failed to load model: {args.model}")

    print(f"CPU: {platform.processor() or platform.machine()} ({os.cpu_count()} logical cores)")
    print(
        f"Model: {args.model} | imgsz={args.imgsz} | Frames: {len(frames)} | "
        f"Frame shape: {frames[0].shape[1]}x{frames[0].shape[0]}"
    )

    fps_detect = benchmark_detect_only(detector, frames, args.conf, args.iou)
    print(f"Detect-only:       {fps_detect:6.2f} FPS ({1000.0 / fps_detect:.1f} ms/frame)")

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
