"""Headless command-line interface for detection and tracking.

Run ``python -m core.cli --help``. This module never imports Qt, so it works on
servers and inside containers without a display.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.config import Config
from core.detection import YOLOv8Detector
from core.tracking import TRACKER_TYPES, TrackerProtocol, create_tracker
from core.visualization import Visualizer

logger = logging.getLogger("core.cli")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_INTERRUPTED = 130


class CliError(Exception):
    """User-facing error with an exit code."""

    def __init__(self, message: str, exit_code: int = EXIT_USAGE_ERROR):
        super().__init__(message)
        self.exit_code = exit_code


@dataclass
class Source:
    """A resolved input source."""

    kind: str  # "image", "folder", "video" or "camera"
    value: Any  # Path for files/folders, int camera index
    label: str


def detect_source_type(source: str) -> Source:
    """Classify ``source`` as an image, a folder of images, a video or a camera index."""
    text = str(source).strip()
    if text.isdigit():
        return Source("camera", int(text), text)

    path = Path(text).expanduser()
    if path.is_dir():
        return Source("folder", path, str(path))
    if not path.exists():
        raise CliError(f"Source not found: {text}")
    if not path.is_file():
        raise CliError(f"Source is not a regular file: {text}")

    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return Source("image", path, str(path))
    if suffix in VIDEO_EXTENSIONS:
        return Source("video", path, str(path))
    raise CliError(
        f"Unsupported source type '{suffix or path.name}'. "
        "Use an image, a folder of images, a video file or a camera index."
    )


def list_images(folder: Path) -> list[Path]:
    """Return image files directly inside ``folder``, sorted by name."""
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m core.cli",
        description=(
            "Run YOLOv8 detection (optionally with tracking) on images, videos or a camera."
        ),
        epilog=(
            "Examples:\n"
            "  python -m core.cli frame.jpg --save-json\n"
            "  python -m core.cli clip.mp4 --track --output runs/cli --save-json\n"
            "  python -m core.cli 0 --max-frames 100 --no-save"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "source", nargs="?", help="Image, folder of images, video file or camera index"
    )
    parser.add_argument(
        "--source", dest="source_opt", help="Same as the positional source argument"
    )
    parser.add_argument(
        "--config", default=None, help="YAML config (default: config.yaml in the project root)"
    )
    parser.add_argument(
        "--model", default=None, help="Model weights (default: model.path from config)"
    )
    parser.add_argument(
        "--conf", type=float, default=None, help="Confidence threshold (default: from config)"
    )
    parser.add_argument(
        "--iou", type=float, default=None, help="NMS IoU threshold (default: from config)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=None, help="Inference image size (default: from config, 640)"
    )
    parser.add_argument(
        "--device", default="cpu", help="Inference device: cpu, cuda, 0, ... (default: cpu)"
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Track objects across frames (uses tracking.tracker from config, default: botsort)",
    )
    parser.add_argument(
        "--tracker",
        choices=TRACKER_TYPES,
        default=None,
        help=(
            "Tracking backend: sort, bytetrack, or botsort "
            "(implies --track; overrides tracking.tracker from config)"
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        default="runs/cli",
        help="Directory for annotated output (default: runs/cli)",
    )
    parser.add_argument(
        "--save-json",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "Write per-frame detections and a summary as JSON "
            "(default path: <output>/detections.json)"
        ),
    )
    parser.add_argument(
        "--no-save", action="store_true", help="Do not write annotated images or video"
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many frames")
    parser.add_argument(
        "--log-every", type=int, default=30, help="Log progress every N frames (default: 30)"
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Only log warnings and errors")
    return parser


def _resolve_source_arg(args: argparse.Namespace) -> str:
    if args.source is not None and args.source_opt is not None and args.source != args.source_opt:
        raise CliError("Source given twice with different values")
    source = args.source if args.source is not None else args.source_opt
    if source is None:
        raise CliError("No source given. Pass an image, folder, video or camera index.")
    return source


def load_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Merge config.yaml defaults with CLI overrides (CLI wins)."""
    if args.config is not None:
        config_path = Path(args.config).expanduser()
        if not config_path.is_file():
            raise CliError(f"Config file not found: {config_path}")
    else:
        config_path = PROJECT_ROOT / "config.yaml"

    config = Config()
    if config_path.is_file():
        if not config.load_config(str(config_path)):
            raise CliError(f"Could not read configuration: {config_path}")
    elif args.config is None:
        logger.debug("No config.yaml found, using built-in defaults")

    if args.model is not None:
        model_path = Path(args.model).expanduser()
    else:
        model_path = Path(config.get_model_path()).expanduser()
        if not model_path.is_absolute():
            # Resolve relative config paths against the config file, then the project root.
            candidate = config_path.parent / model_path
            model_path = candidate if candidate.is_file() else PROJECT_ROOT / model_path

    tracking_config = dict(config.get_tracking_config())
    tracker_name = (
        str(args.tracker if args.tracker is not None else tracking_config.get("tracker", "botsort"))
        .strip()
        .lower()
    )
    if tracker_name not in TRACKER_TYPES:
        allowed = ", ".join(TRACKER_TYPES)
        raise CliError(f"Unsupported tracker {tracker_name!r}. Choose from: {allowed}")
    tracking_config["tracker"] = tracker_name

    settings = {
        "config_path": str(config_path) if config_path.is_file() else None,
        "model": model_path,
        "conf": float(args.conf if args.conf is not None else config.get_confidence_threshold()),
        "iou": float(args.iou if args.iou is not None else config.get_iou_threshold()),
        "imgsz": int(args.imgsz if args.imgsz is not None else config.get_imgsz()),
        "device": args.device,
        "tracking": tracking_config,
        "tracker": tracker_name,
        "tracking_enabled": bool(args.track or args.tracker is not None),
        "visualization": config.get_visualization_config(),
    }

    if not 0.0 <= settings["conf"] <= 1.0:
        raise CliError(f"--conf must be between 0 and 1, got {settings['conf']}")
    if not 0.0 <= settings["iou"] <= 1.0:
        raise CliError(f"--iou must be between 0 and 1, got {settings['iou']}")
    if settings["imgsz"] <= 0:
        raise CliError(f"--imgsz must be positive, got {settings['imgsz']}")
    if not model_path.is_file():
        raise CliError(f"Model file not found: {model_path}")
    return settings


def _build_visualizer(vis_config: dict[str, Any]) -> Visualizer:
    visualizer = Visualizer()
    colors = vis_config.get("colors") or {}
    visualizer.set_class_colors(
        {name: (int(color[0]), int(color[1]), int(color[2])) for name, color in colors.items()}
    )
    visualizer.show_confidence = bool(vis_config.get("show_confidence", True))
    visualizer.show_trajectory = bool(vis_config.get("show_trajectory", True))
    visualizer.trajectory_length = max(1, int(vis_config.get("trajectory_length", 30)))
    return visualizer


def _build_tracker(
    tracking_config: dict[str, Any], *, tracker_type: str | None = None
) -> TrackerProtocol:
    return create_tracker(tracking_config, tracker_type=tracker_type)


def _iter_frames(
    source: Source, max_frames: int | None
) -> Iterator[tuple[int, Path | None, np.ndarray, float]]:
    """Yield (index, path or None, frame, fps hint) for any source kind."""
    if source.kind == "image":
        frame = cv2.imread(str(source.value))
        if frame is None:
            raise CliError(f"Could not read image: {source.value}", EXIT_RUNTIME_ERROR)
        yield 0, source.value, frame, 0.0
        return

    if source.kind == "folder":
        images = list_images(source.value)
        if not images:
            raise CliError(f"No images found in folder: {source.value}")
        for index, path in enumerate(images):
            if max_frames is not None and index >= max_frames:
                break
            frame = cv2.imread(str(path))
            if frame is None:
                logger.warning("Skipping unreadable image: %s", path)
                continue
            yield index, path, frame, 0.0
        return

    capture = cv2.VideoCapture(source.value)
    try:
        if not capture.isOpened():
            raise CliError(
                (
                    f"Could not open {'camera' if source.kind == 'camera' else 'video'}: "
                    f"{source.label}"
                ),
                EXIT_RUNTIME_ERROR,
            )
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        index = 0
        while max_frames is None or index < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            yield index, None, frame, fps
            index += 1
    finally:
        capture.release()


def _round_box(bbox: Sequence[float]) -> list[float]:
    return [round(float(v), 2) for v in bbox]


def _record(det: dict[str, Any], tracked: bool) -> dict[str, Any]:
    item: dict[str, Any] = {
        "class_name": det["class_name"],
        "confidence": round(float(det["confidence"]), 4)
        if det.get("confidence") is not None
        else None,
        "bbox": _round_box(det["bbox"]),
    }
    if "class_id" in det:
        item["class_id"] = int(det["class_id"])
    if tracked:
        item["track_id"] = int(det["id"])
    return item


def run(args: argparse.Namespace) -> int:
    source = detect_source_type(_resolve_source_arg(args))
    if args.max_frames is not None and args.max_frames <= 0:
        raise CliError(f"--max-frames must be positive, got {args.max_frames}")
    if args.log_every <= 0:
        raise CliError(f"--log-every must be positive, got {args.log_every}")

    settings = load_settings(args)
    output_dir = Path(args.output).expanduser()
    save_media = not args.no_save
    json_path: Path | None = None
    if args.save_json is not None:
        json_path = (
            Path(args.save_json).expanduser() if args.save_json else output_dir / "detections.json"
        )

    logger.info("Source: %s (%s)", source.label, source.kind)
    tracking_enabled = bool(settings["tracking_enabled"])
    logger.info(
        "Model: %s | device=%s imgsz=%d conf=%.2f iou=%.2f track=%s",
        settings["model"],
        settings["device"],
        settings["imgsz"],
        settings["conf"],
        settings["iou"],
        settings["tracker"] if tracking_enabled else False,
    )

    detector = YOLOv8Detector(
        str(settings["model"]), imgsz=settings["imgsz"], device=settings["device"]
    )
    if detector.model is None:
        raise CliError(f"Could not load model: {settings['model']}", EXIT_RUNTIME_ERROR)
    class_names = [str(name) for name in detector.classes.values()]

    tracker = (
        _build_tracker(settings["tracking"], tracker_type=settings["tracker"])
        if tracking_enabled
        else None
    )
    trajectory_limit = max(1, int(settings["visualization"].get("trajectory_length", 30)))
    visualizer = _build_visualizer(settings["visualization"]) if save_media else None

    if save_media or json_path is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    writer: cv2.VideoWriter | None = None
    video_path: Path | None = None
    frames_json: list[dict[str, Any]] = []
    per_class_total: Counter = Counter()
    unique_tracks: dict[str, set] = {}
    written_files: list[str] = []
    processed = 0
    started = time.perf_counter()
    interrupted = False

    try:
        for index, path, frame, fps_hint in _iter_frames(source, args.max_frames):
            detections = detector.detect(
                frame, conf=settings["conf"], iou=settings["iou"], imgsz=settings["imgsz"]
            )
            if tracker is not None:
                tracker.update(detections, frame=frame)
                # Same rule as the desktop app: show every track matched in this frame.
                tracker.trim_trajectories(trajectory_limit)
                results = tracker.active_tracks()
            else:
                results = detections

            counts = Counter(item["class_name"] for item in results)
            per_class_total.update(counts)
            if tracker is not None:
                for item in results:
                    unique_tracks.setdefault(item["class_name"], set()).add(int(item["id"]))

            if json_path is not None:
                entry: dict[str, Any] = {"frame": index}
                if path is not None:
                    entry["file"] = path.name
                entry["detections"] = [_record(item, tracker is not None) for item in results]
                entry["counts"] = {name: counts.get(name, 0) for name in class_names}
                frames_json.append(entry)

            if save_media and visualizer is not None:
                annotated = frame.copy()
                if tracker is not None:
                    visualizer.draw_tracks(annotated, results)
                else:
                    visualizer.draw_detections(annotated, results)

                if source.kind in ("image", "folder") and path is not None:
                    target = output_dir / f"{path.stem}_detected{path.suffix.lower()}"
                    if not cv2.imwrite(str(target), annotated):
                        raise CliError(f"Could not write image: {target}", EXIT_RUNTIME_ERROR)
                    written_files.append(str(target))
                else:
                    if writer is None:
                        stem = "camera" if source.kind == "camera" else source.value.stem
                        video_path = output_dir / f"{stem}_detected.mp4"
                        height, width = annotated.shape[:2]
                        out_fps = fps_hint if fps_hint and fps_hint > 0 else 25.0
                        writer = cv2.VideoWriter(
                            str(video_path),
                            cv2.VideoWriter.fourcc(*"mp4v"),
                            out_fps,
                            (width, height),
                        )
                        if not writer.isOpened():
                            raise CliError(
                                f"Could not open video writer: {video_path}", EXIT_RUNTIME_ERROR
                            )
                    writer.write(annotated)

            processed += 1
            if processed % args.log_every == 0:
                elapsed = time.perf_counter() - started
                logger.info(
                    "Processed %d frames (%.1f FPS)",
                    processed,
                    processed / elapsed if elapsed > 0 else 0.0,
                )
    except KeyboardInterrupt:
        interrupted = True
        logger.warning("Interrupted, saving partial results")
    finally:
        if writer is not None:
            writer.release()

    elapsed = time.perf_counter() - started
    fps = processed / elapsed if elapsed > 0 else 0.0
    if video_path is not None:
        written_files.append(str(video_path))

    summary: dict[str, Any] = {
        "frames": processed,
        "detections": int(sum(per_class_total.values())),
        "per_class": {name: int(per_class_total.get(name, 0)) for name in class_names},
        "elapsed_seconds": round(elapsed, 3),
        "fps": round(fps, 2),
    }
    if tracker is not None:
        summary["unique_tracks"] = {name: len(unique_tracks.get(name, ())) for name in class_names}
        summary["count_note"] = (
            "per_class counts tracked objects once per frame; unique_tracks counts distinct IDs"
        )

    if json_path is not None:
        payload = {
            "source": source.label,
            "source_type": source.kind,
            "model": str(settings["model"]),
            "settings": {
                "conf": settings["conf"],
                "iou": settings["iou"],
                "imgsz": settings["imgsz"],
                "device": settings["device"],
                "tracking": tracking_enabled,
                "tracker": tracker.name if tracker is not None else None,
            },
            "classes": class_names,
            "frames": frames_json,
            "summary": summary,
        }
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        written_files.append(str(json_path))

    counts_text = ", ".join(f"{name}={count}" for name, count in summary["per_class"].items())
    logger.info("Done: %d frames in %.2fs, %.1f FPS", processed, elapsed, fps)
    logger.info("Detections per class (sum over frames): %s", counts_text or "none")
    if tracker is not None:
        logger.info(
            "Unique track IDs per class: %s",
            ", ".join(f"{k}={v}" for k, v in summary["unique_tracks"].items()),
        )
    for path_text in written_files:
        logger.info("Saved: %s", path_text)

    if processed == 0 and not interrupted:
        logger.error("No frames were processed from %s", source.label)
        return EXIT_RUNTIME_ERROR
    return EXIT_INTERRUPTED if interrupted else EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    try:
        return run(args)
    except CliError as exc:
        logger.error("%s", exc)
        return exc.exit_code
    except KeyboardInterrupt:
        logger.warning("Interrupted")
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
