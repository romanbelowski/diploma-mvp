"""Evaluate SORT, ByteTrack and BoT-SORT on VisDrone2019-MOT validation sequences.

Expected dataset layout (official VisDrone2019-MOT-val archive, ~1.5 GB):
    <data-root>/
      sequences/
        uav0000137_00458_v/0000001.jpg ...
        ...
      annotations/
        uav0000137_00458_v.txt
        ...

Download source:
    https://github.com/VisDrone/VisDrone-Dataset (Task 4: Multi-Object Tracking, valset).

Class mapping (VisDrone-MOT categories -> model classes):
    1 (pedestrian), 2 (people) -> "person"
    4 (car), 5 (van)           -> "car"
    0 (ignored regions) or score == 0 -> excluded from GT and matching FPs (IoA >= 0.5).
    Other categories (bicycle, truck, bus, motor, etc.) are excluded from evaluation.

Run:
    python scripts/eval_mot.py --data-root /path/to/VisDrone2019-MOT-val \
        --sequences uav0000137_00458_v uav0000182_00000_v uav0000305_00000_v uav0000339_00001_v \
        --cache /tmp/visdrone_mot_dets.json --output-json /tmp/visdrone_mot_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.detection import YOLOv8Detector  # noqa: E402
from core.tracking import TRACKER_TYPES, create_tracker  # noqa: E402

VISDRONE_TO_MODEL: dict[int, str] = {
    1: "person",
    2: "person",
    4: "car",
    5: "car",
}
EVAL_CLASSES: tuple[str, ...] = ("car", "person")


def _iou_distance_matrix(
    gt_xyxy: np.ndarray, pred_xyxy: np.ndarray, iou_thresh: float = 0.5
) -> np.ndarray:
    """Compute (N_gt, N_pred) IoU distance matrix with NaN where IoU < iou_thresh."""
    if len(gt_xyxy) == 0 or len(pred_xyxy) == 0:
        return np.empty((len(gt_xyxy), len(pred_xyxy)), dtype=float)

    ax1, ay1, ax2, ay2 = (gt_xyxy[:, i : i + 1] for i in range(4))
    bx1, by1, bx2, by2 = (pred_xyxy[:, i][None, :] for i in range(4))
    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = inter_w * inter_h
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    iou = np.where(union > 0.0, inter / np.where(union > 0.0, union, 1.0), 0.0)
    dist = 1.0 - iou
    dist[iou < iou_thresh] = np.nan
    return dist


def _in_ignored_region(box: tuple[float, float, float, float], ignored: np.ndarray) -> bool:
    """Return True if at least 50% of `box` area falls inside any ignored region."""
    if len(ignored) == 0:
        return False
    x1, y1, x2, y2 = box
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 0.0:
        return True
    ix1 = np.maximum(x1, ignored[:, 0])
    iy1 = np.maximum(y1, ignored[:, 1])
    ix2 = np.minimum(x2, ignored[:, 2])
    iy2 = np.minimum(y2, ignored[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    return bool(np.any((inter / area) >= 0.5))


def load_visdrone_annotations(
    ann_path: Path,
) -> tuple[
    dict[int, dict[str, list[tuple[int, tuple[float, float, float, float]]]]],
    dict[int, list[tuple[float, float, float, float]]],
]:
    """Parse VisDrone-MOT annotation file into per-frame GT boxes and ignored regions.

    Returns:
        gt_by_frame: frame_idx (1-based) -> class_name -> list of (target_id, xyxy).
        ignored_by_frame: frame_idx (1-based) -> list of xyxy ignored regions.
    """
    gt_by_frame: dict[int, dict[str, list[tuple[int, tuple[float, float, float, float]]]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    ignored_by_frame: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)

    with open(ann_path, encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue
            frame_id = int(parts[0])
            target_id = int(parts[1])
            left, top, width, height = (
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
                float(parts[5]),
            )
            score = int(parts[6])
            category = int(parts[7])
            xyxy = (left, top, left + width, top + height)

            if score == 0 or category == 0:
                ignored_by_frame[frame_id].append(xyxy)
                continue
            mapped = VISDRONE_TO_MODEL.get(category)
            if mapped is not None:
                gt_by_frame[frame_id][mapped].append((target_id, xyxy))

    return gt_by_frame, ignored_by_frame


def cache_or_load_detections(
    data_root: Path,
    sequences: list[str],
    model_path: Path,
    conf: float,
    iou: float,
    imgsz: int,
    device: str,
    cache_path: Path | None,
) -> dict[str, list[list[dict[str, Any]]]]:
    """Run the detector once per frame across sequences and cache detections to JSON."""
    if cache_path is not None and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(seq in cached.get("sequences", {}) for seq in sequences):
            print(f"Loaded cached detections from {cache_path}", file=sys.stderr)
            return cached["sequences"]

    detector = YOLOv8Detector(str(model_path), imgsz=imgsz, device=device)
    if detector.model is None:
        raise RuntimeError(f"Could not load model: {model_path}")

    all_dets: dict[str, list[list[dict[str, Any]]]] = {}
    for seq in sequences:
        img_paths = sorted((data_root / "sequences" / seq).glob("*.jpg"))
        t0 = time.perf_counter()
        seq_dets: list[list[dict[str, Any]]] = []
        for path in img_paths:
            frame = cv2.imread(str(path))
            if frame is None:
                raise RuntimeError(f"Could not read frame: {path}")
            dets = detector.detect(frame, conf=conf, iou=iou, imgsz=imgsz)
            seq_dets.append(
                [
                    {
                        "bbox": [round(float(v), 2) for v in d["bbox"]],
                        "confidence": round(float(d["confidence"]), 5),
                        "class_id": int(d["class_id"]),
                        "class_name": str(d["class_name"]),
                    }
                    for d in dets
                ]
            )
        elapsed = time.perf_counter() - t0
        fps = len(img_paths) / elapsed if elapsed > 0 else 0.0
        print(
            f"Detected {seq}: {len(img_paths)} frames in {elapsed:.1f}s ({fps:.1f} FPS)",
            file=sys.stderr,
        )
        all_dets[seq] = seq_dets

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "model": str(model_path),
                    "conf": conf,
                    "iou": iou,
                    "imgsz": imgsz,
                    "device": device,
                    "sequences": all_dets,
                }
            ),
            encoding="utf-8",
        )
        print(f"Saved detection cache to {cache_path}", file=sys.stderr)
    return all_dets


def evaluate_tracker(
    tracker_name: str,
    data_root: Path,
    sequences: list[str],
    cached_dets: dict[str, list[list[dict[str, Any]]]],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    """Run one tracker backend over cached detections and compute MOT metrics."""
    import motmetrics as mm

    accs_by_class: dict[str, list[Any]] = {cls_name: [] for cls_name in EVAL_CLASSES}
    acc_names_by_class: dict[str, list[str]] = {cls_name: [] for cls_name in EVAL_CLASSES}
    all_accs: list[Any] = []
    all_acc_names: list[str] = []

    total_frames = 0
    total_track_seconds = 0.0
    unique_ids_total = 0
    track_lengths: list[int] = []

    for seq in sequences:
        img_paths = sorted((data_root / "sequences" / seq).glob("*.jpg"))
        ann_path = data_root / "annotations" / f"{seq}.txt"
        gt_by_frame, ignored_by_frame = load_visdrone_annotations(ann_path)
        seq_dets = cached_dets[seq]
        if len(img_paths) != len(seq_dets):
            raise RuntimeError(
                f"Frame count mismatch for {seq}: {len(img_paths)} images vs {len(seq_dets)} cached"
            )

        tracker = create_tracker(tracker_type=tracker_name)
        seq_accs = {cls_name: mm.MOTAccumulator(auto_id=True) for cls_name in EVAL_CLASSES}
        seq_id_counts: dict[int, int] = defaultdict(int)

        for frame_idx, (img_path, raw_dets) in enumerate(
            zip(img_paths, seq_dets, strict=True), start=1
        ):
            frame = cv2.imread(str(img_path)) if tracker_name == "botsort" else None
            dets = [
                {
                    "bbox": tuple(d["bbox"]),
                    "confidence": float(d["confidence"]),
                    "class_id": int(d["class_id"]),
                    "class_name": str(d["class_name"]),
                }
                for d in raw_dets
            ]
            t0 = time.perf_counter()
            tracker.update(dets, frame=frame)
            active = tracker.active_tracks()
            total_track_seconds += time.perf_counter() - t0
            total_frames += 1

            for trk in active:
                if trk["class_name"] in EVAL_CLASSES:
                    seq_id_counts[int(trk["id"])] += 1

            ignored_arr = (
                np.asarray(ignored_by_frame.get(frame_idx, []), dtype=float)
                if ignored_by_frame.get(frame_idx)
                else np.empty((0, 4), dtype=float)
            )
            gt_frame = gt_by_frame.get(frame_idx, {})

            for cls_name in EVAL_CLASSES:
                gt_items = gt_frame.get(cls_name, [])
                gt_ids = [item[0] for item in gt_items]
                gt_boxes = (
                    np.asarray([item[1] for item in gt_items], dtype=float)
                    if gt_items
                    else np.empty((0, 4), dtype=float)
                )

                pred_items = [
                    trk
                    for trk in active
                    if trk["class_name"] == cls_name
                    and not _in_ignored_region(trk["bbox"], ignored_arr)
                ]
                pred_ids = [int(trk["id"]) for trk in pred_items]
                pred_boxes = (
                    np.asarray([trk["bbox"] for trk in pred_items], dtype=float)
                    if pred_items
                    else np.empty((0, 4), dtype=float)
                )

                dist = _iou_distance_matrix(gt_boxes, pred_boxes, iou_thresh=iou_thresh)
                seq_accs[cls_name].update(gt_ids, pred_ids, dist)

        unique_ids_total += len(seq_id_counts)
        track_lengths.extend(seq_id_counts.values())

        for cls_name in EVAL_CLASSES:
            accs_by_class[cls_name].append(seq_accs[cls_name])
            acc_names_by_class[cls_name].append(seq)
            all_accs.append(seq_accs[cls_name])
            all_acc_names.append(f"{seq}:{cls_name}")

    mh = mm.metrics.create()
    metric_names = [
        "mota",
        "idf1",
        "num_switches",
        "precision",
        "recall",
        "num_false_positives",
        "num_misses",
        "num_objects",
    ]

    def _extract_row(df: Any) -> dict[str, Any]:
        row = df.loc["OVERALL"]
        return {
            "mota": round(float(row["mota"]) * 100.0, 2),
            "idf1": round(float(row["idf1"]) * 100.0, 2),
            "idsw": int(row["num_switches"]),
            "precision": round(float(row["precision"]) * 100.0, 2),
            "recall": round(float(row["recall"]) * 100.0, 2),
            "fp": int(row["num_false_positives"]),
            "fn": int(row["num_misses"]),
            "gt_objects": int(row["num_objects"]),
        }

    overall_df = mh.compute_many(
        all_accs, metrics=metric_names, names=all_acc_names, generate_overall=True
    )
    per_class: dict[str, Any] = {}
    for cls_name in EVAL_CLASSES:
        cls_df = mh.compute_many(
            accs_by_class[cls_name],
            metrics=metric_names,
            names=acc_names_by_class[cls_name],
            generate_overall=True,
        )
        per_class[cls_name] = _extract_row(cls_df)

    return {
        "tracker": tracker_name,
        "frames": total_frames,
        "tracker_fps": round(total_frames / total_track_seconds, 1)
        if total_track_seconds > 0
        else 0.0,
        "unique_track_ids": unique_ids_total,
        "avg_track_length": round(float(np.mean(track_lengths)), 1) if track_lengths else 0.0,
        "overall": _extract_row(overall_df),
        "per_class": per_class,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate trackers on VisDrone2019-MOT-val.")
    parser.add_argument(
        "--data-root", type=Path, required=True, help="Path to VisDrone2019-MOT-val"
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=None,
        help="Sequence names to evaluate (default: all under sequences/)",
    )
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/my_model.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--trackers", nargs="+", choices=TRACKER_TYPES, default=list(TRACKER_TYPES))
    parser.add_argument("--cache", type=Path, default=None, help="JSON path for detection cache")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON summary path")
    args = parser.parse_args(argv)

    seq_root = args.data_root / "sequences"
    sequences = args.sequences or sorted(p.name for p in seq_root.iterdir() if p.is_dir())
    cached = cache_or_load_detections(
        args.data_root,
        sequences,
        args.model,
        args.conf,
        args.iou,
        args.imgsz,
        args.device,
        args.cache,
    )

    results = [evaluate_tracker(name, args.data_root, sequences, cached) for name in args.trackers]

    print(
        "\n| Tracker | MOTA (%) | IDF1 (%) | IDSW | Precision (%) | Recall (%) "
        "| Unique IDs | Avg len | Tracker FPS |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for item in results:
        ov = item["overall"]
        print(
            f"| {item['tracker']} | {ov['mota']:.2f} | {ov['idf1']:.2f} | {ov['idsw']} | "
            f"{ov['precision']:.2f} | {ov['recall']:.2f} | {item['unique_track_ids']} | "
            f"{item['avg_track_length']:.1f} | {item['tracker_fps']:.1f} |"
        )

    for cls_name in EVAL_CLASSES:
        print(f"\nClass: {cls_name}")
        print("| Tracker | MOTA (%) | IDF1 (%) | IDSW | Precision (%) | Recall (%) |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for item in results:
            c = item["per_class"][cls_name]
            print(
                f"| {item['tracker']} | {c['mota']:.2f} | {c['idf1']:.2f} | {c['idsw']} | "
                f"{c['precision']:.2f} | {c['recall']:.2f} |"
            )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(
                {
                    "sequences": sequences,
                    "model": str(args.model),
                    "conf": args.conf,
                    "iou": args.iou,
                    "imgsz": args.imgsz,
                    "device": args.device,
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
