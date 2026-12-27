"""
Tracking module for multi-object tracking across frames.
Supports the built-in SORT Kalman tracker as well as Ultralytics ByteTrack and BoT-SORT backends.
"""

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import numpy as np
import ultralytics
import yaml
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment
from ultralytics.trackers import BOTSORT, BYTETracker

TRACKER_TYPES: tuple[str, ...] = ("sort", "bytetrack", "botsort")
TRACKER_DISPLAY_NAMES: dict[str, str] = {
    "sort": "SORT",
    "bytetrack": "ByteTrack",
    "botsort": "BoT-SORT",
}
TRACKER_STATUS_LABELS: dict[str, str] = {
    "sort": "SORT",
    "bytetrack": "BYTE",
    "botsort": "BOTSORT",
}

_ULTRALYTICS_TRACKER_KEYS = (
    "track_high_thresh",
    "track_low_thresh",
    "new_track_thresh",
    "track_buffer",
    "match_thresh",
    "fuse_score",
    "gmc_method",
    "proximity_thresh",
    "appearance_thresh",
    "with_reid",
    "model",
)


class TrackerProtocol(Protocol):
    """Common interface implemented by all tracking backends."""

    name: str

    def update(
        self, detections: list[dict[str, Any]], frame: np.ndarray | None = None
    ) -> list[dict[str, Any]]: ...

    def active_tracks(self) -> list[dict[str, Any]]: ...

    def reset(self) -> None: ...

    def trim_trajectories(self, limit: int) -> None: ...


@dataclass
class Track:
    """Represents a tracked object."""

    id: int
    kalman: KalmanFilter
    class_name: str
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    confidence: float | None = None


class Tracker:
    """Multi-object tracker using SORT-style Kalman filters and Hungarian matching."""

    name: str = "sort"

    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: list[Track] = []
        self.frame_count = 0
        self.next_id = 0

    def _create_kalman_filter(self, bbox: tuple[float, float, float, float]) -> KalmanFilter:
        """Create a constant-velocity Kalman filter for a new track."""
        kf = KalmanFilter(dim_x=7, dim_z=4)  # State: [x, y, s, r, x', y', s']
        dt = 1.0

        kf.F = np.array(
            [
                [1, 0, 0, 0, dt, 0, 0],
                [0, 1, 0, 0, 0, dt, 0],
                [0, 0, 1, 0, 0, 0, dt],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=float,
        )

        kf.H = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
            ],
            dtype=float,
        )

        kf.R[2:, 2:] *= 10.0
        kf.Q[-1, -1] *= 0.01
        kf.Q[4:, 4:] *= 0.01
        kf.x[:4] = self._convert_bbox_to_z(bbox)
        return kf

    def _convert_bbox_to_z(self, bbox: tuple[float, float, float, float]) -> np.ndarray:
        """Convert [x1, y1, x2, y2] bounding box to measurement vector [x, y, s, r]."""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2.0
        y = bbox[1] + h / 2.0
        s = w * h
        r = w / float(h)
        return np.array([x, y, s, r], dtype=float).reshape((4, 1))

    def _convert_x_to_bbox(self, x: np.ndarray) -> tuple[float, float, float, float]:
        """Convert Kalman state vector to [x1, y1, x2, y2] bounding box."""
        flat = np.asarray(x, dtype=float).reshape(-1)
        scale = max(float(flat[2]), 1e-6)
        ratio = max(float(flat[3]), 1e-6)
        w = float(np.sqrt(scale * ratio))
        h = scale / w
        return (
            float(flat[0] - w / 2.0),
            float(flat[1] - h / 2.0),
            float(flat[0] + w / 2.0),
            float(flat[1] + h / 2.0),
        )

    @staticmethod
    def _center(state: np.ndarray) -> tuple[float, float]:
        """Return the box centre stored in a Kalman state as plain floats."""
        flat = np.asarray(state, dtype=float).reshape(-1)
        return (float(flat[0]), float(flat[1]))

    def reset(self) -> None:
        """Forget all tracks and start numbering again."""
        self.tracks = []
        self.frame_count = 0
        self.next_id = 0

    def trim_trajectories(self, limit: int) -> None:
        """Keep at most the latest `limit` trajectory points per track."""
        max_points = max(1, int(limit))
        for track in self.tracks:
            if len(track.trajectory) > max_points:
                del track.trajectory[:-max_points]

    def active_tracks(self) -> list[dict[str, Any]]:
        """Return every track matched in the latest update, including unconfirmed ones."""
        return [self._as_dict(t) for t in self.tracks if t.time_since_update == 0]

    def _as_dict(self, track: Track) -> dict[str, Any]:
        return {
            "id": track.id,
            "bbox": self._convert_x_to_bbox(track.kalman.x),
            "class_name": track.class_name,
            "confidence": track.confidence,
            "trajectory": list(track.trajectory),
        }

    @staticmethod
    def _iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
        """Compute pairwise IoU between arrays of shape (N, 4) and (M, 4)."""
        if boxes_a.size == 0 or boxes_b.size == 0:
            return np.zeros((len(boxes_a), len(boxes_b)), dtype=float)

        ax1, ay1, ax2, ay2 = (boxes_a[:, i : i + 1] for i in range(4))
        bx1, by1, bx2, by2 = (boxes_b[:, i][None, :] for i in range(4))

        inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
        inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
        inter = inter_w * inter_h

        area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
        area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
        union = area_a + area_b - inter
        return np.where(union > 0.0, inter / np.where(union > 0.0, union, 1.0), 0.0)

    def _iou(
        self, bbox1: tuple[float, float, float, float], bbox2: tuple[float, float, float, float]
    ) -> float:
        """Calculate IoU between two bounding boxes."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0.0

    def update(
        self, detections: list[dict[str, Any]], frame: np.ndarray | None = None
    ) -> list[dict[str, Any]]:
        """Update tracks with new detections and return confirmed tracks."""
        del frame  # SORT uses bounding boxes only.
        self.frame_count += 1

        # Predict new locations of existing tracks.
        trks: list[tuple[float, float, float, float]] = []
        for trk in self.tracks:
            if float(trk.kalman.x[2, 0] + trk.kalman.x[6, 0]) <= 0.0:
                trk.kalman.x[6, 0] = 0.0
            trk.kalman.predict()
            trk.kalman.x[2, 0] = max(float(trk.kalman.x[2, 0]), 1e-6)
            trk.kalman.x[3, 0] = max(float(trk.kalman.x[3, 0]), 1e-6)
            trk.age += 1
            trk.time_since_update += 1
            trks.append(self._convert_x_to_bbox(trk.kalman.x))

        matched, unmatched_dets, _ = self._associate_detections_to_tracks(
            detections, trks, self.iou_threshold
        )

        # Update matched tracks.
        for det_idx, trk_idx in matched:
            trk = self.tracks[int(trk_idx)]
            det = detections[int(det_idx)]
            trk.kalman.update(self._convert_bbox_to_z(det["bbox"]))
            trk.time_since_update = 0
            trk.hits += 1
            trk.class_name = det["class_name"]
            trk.confidence = det.get("confidence")
            trk.trajectory.append(self._center(trk.kalman.x))

        # Create new tracks for unmatched detections.
        for i in unmatched_dets:
            kf = self._create_kalman_filter(detections[i]["bbox"])
            trk = Track(
                id=self.next_id,
                kalman=kf,
                class_name=detections[i]["class_name"],
                trajectory=[self._center(kf.x)],
                confidence=detections[i].get("confidence"),
            )
            self.tracks.append(trk)
            self.next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update < self.max_age]
        return [self._as_dict(t) for t in self.tracks if t.hits >= self.min_hits]

    def _associate_detections_to_tracks(
        self,
        detections: list[dict[str, Any]],
        trks: list[tuple[float, float, float, float]],
        iou_threshold: float,
    ) -> tuple[np.ndarray, list[int], list[int]]:
        """Associate detections to tracks using vectorized IoU and Hungarian assignment."""
        if len(trks) == 0:
            return np.empty((0, 2), dtype=int), list(range(len(detections))), []
        if len(detections) == 0:
            return np.empty((0, 2), dtype=int), [], list(range(len(trks)))

        det_boxes = np.asarray([d["bbox"] for d in detections], dtype=float)
        trk_boxes = np.asarray(trks, dtype=float)
        iou_matrix = self._iou_batch(det_boxes, trk_boxes)

        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        matched_det_set = set(row_ind.tolist())
        matched_trk_set = set(col_ind.tolist())

        unmatched_detections = [d for d in range(len(detections)) if d not in matched_det_set]
        unmatched_tracks = [t for t in range(len(trks)) if t not in matched_trk_set]

        matches: list[tuple[int, int]] = []
        for d_idx, t_idx in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
            if iou_matrix[d_idx, t_idx] < iou_threshold:
                unmatched_detections.append(d_idx)
                unmatched_tracks.append(t_idx)
            else:
                matches.append((d_idx, t_idx))

        matched_arr = (
            np.array(matches, dtype=int).reshape(-1, 2) if matches else np.empty((0, 2), dtype=int)
        )
        return matched_arr, unmatched_detections, unmatched_tracks


class _DetectionBatch:
    """Minimal NumPy-backed Boxes adapter accepted by Ultralytics BYTETracker and BOTSORT."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        if len(self.xyxy) > 0:
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            cx = self.xyxy[:, 0] + w / 2.0
            cy = self.xyxy[:, 1] + h / 2.0
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.empty((0, 4), dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, item: Any) -> "_DetectionBatch":
        batch = _DetectionBatch.__new__(_DetectionBatch)
        batch.xyxy = self.xyxy[item]
        batch.xywh = self.xywh[item]
        batch.conf = self.conf[item]
        batch.cls = self.cls[item]
        return batch


def _load_ultralytics_tracker_args(
    tracker_type: str, overrides: dict[str, Any] | None = None
) -> SimpleNamespace:
    """Load Ultralytics default YAML config for bytetrack or botsort and apply overrides."""
    cfg_path = (
        Path(ultralytics.__file__).resolve().parent / "cfg" / "trackers" / f"{tracker_type}.yaml"
    )
    with open(cfg_path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in Ultralytics tracker config: {cfg_path}")

    if overrides:
        for key in _ULTRALYTICS_TRACKER_KEYS:
            if key in overrides and overrides[key] is not None:
                data[key] = overrides[key]
    return SimpleNamespace(**data)


class UltralyticsTrackerAdapter:
    """Adapter that drives Ultralytics BYTETracker or BOTSORT from our detection dicts."""

    def __init__(
        self,
        tracker_type: str,
        tracking_config: dict[str, Any] | None = None,
    ) -> None:
        normalized = tracker_type.strip().lower()
        if normalized not in ("bytetrack", "botsort"):
            raise ValueError(f"Unsupported Ultralytics tracker: {tracker_type!r}")

        self.name: str = normalized
        self.args = _load_ultralytics_tracker_args(normalized, tracking_config)
        tracker_cls = BYTETracker if normalized == "bytetrack" else BOTSORT
        self._tracker: BYTETracker = tracker_cls(self.args)

        self.frame_count: int = 0
        self._trajectories: dict[int, list[tuple[float, float]]] = {}
        self._last_tracks: list[dict[str, Any]] = []
        self._name_to_id: dict[str, int] = {}
        self._id_to_name: dict[int, str] = {}
        self._next_synthetic_cls_id: int = 0

    def _register_class(self, det: dict[str, Any]) -> int:
        class_name = str(det["class_name"])
        if det.get("class_id") is not None:
            cls_id = int(det["class_id"])
            self._id_to_name[cls_id] = class_name
            self._name_to_id[class_name] = cls_id
            self._next_synthetic_cls_id = max(self._next_synthetic_cls_id, cls_id + 1)
            return cls_id

        existing = self._name_to_id.get(class_name)
        if existing is not None:
            return existing

        cls_id = self._next_synthetic_cls_id
        self._next_synthetic_cls_id += 1
        self._name_to_id[class_name] = cls_id
        self._id_to_name[cls_id] = class_name
        return cls_id

    def _build_batch(self, detections: list[dict[str, Any]]) -> _DetectionBatch:
        if not detections:
            return _DetectionBatch(
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        xyxy = np.asarray([det["bbox"] for det in detections], dtype=np.float32)
        conf = np.asarray(
            [
                float(det["confidence"]) if det.get("confidence") is not None else 1.0
                for det in detections
            ],
            dtype=np.float32,
        )
        cls_ids = np.asarray([self._register_class(det) for det in detections], dtype=np.float32)
        return _DetectionBatch(xyxy, conf, cls_ids)

    def reset(self) -> None:
        """Reset internal tracker state, IDs and trajectories."""
        self._tracker.reset()
        self.frame_count = 0
        self._trajectories.clear()
        self._last_tracks = []

    def trim_trajectories(self, limit: int) -> None:
        """Keep at most the latest `limit` trajectory points per track."""
        max_points = max(1, int(limit))
        for points in self._trajectories.values():
            if len(points) > max_points:
                del points[:-max_points]
        for track in self._last_tracks:
            traj = track["trajectory"]
            if len(traj) > max_points:
                track["trajectory"] = traj[-max_points:]

    def active_tracks(self) -> list[dict[str, Any]]:
        """Return tracks matched in the latest update."""
        return [
            {
                "id": item["id"],
                "bbox": item["bbox"],
                "class_name": item["class_name"],
                "confidence": item["confidence"],
                "trajectory": list(item["trajectory"]),
            }
            for item in self._last_tracks
        ]

    def update(
        self, detections: list[dict[str, Any]], frame: np.ndarray | None = None
    ) -> list[dict[str, Any]]:
        """Update tracker with detections and optional BGR frame (used by BoT-SORT GMC)."""
        self.frame_count += 1
        batch = self._build_batch(detections)
        raw_tracks = self._tracker.update(batch, img=frame)

        output: list[dict[str, Any]] = []
        if raw_tracks is not None and len(raw_tracks) > 0:
            for row in raw_tracks:
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                track_id = int(row[4])
                score = float(row[5])
                cls_id = int(round(float(row[6])))
                det_idx = int(round(float(row[7]))) if len(row) > 7 else -1

                class_name = self._id_to_name.get(cls_id)
                if class_name is None and 0 <= det_idx < len(detections):
                    class_name = str(detections[det_idx]["class_name"])
                if class_name is None:
                    class_name = str(cls_id)

                center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                points = self._trajectories.setdefault(track_id, [])
                points.append(center)

                output.append(
                    {
                        "id": track_id,
                        "bbox": (x1, y1, x2, y2),
                        "class_name": class_name,
                        "confidence": score,
                        "trajectory": list(points),
                    }
                )

        # Prune trajectories for tracks no longer in tracked or lost pools.
        live_ids = {
            int(t.track_id)
            for t in (*self._tracker.tracked_stracks, *self._tracker.lost_stracks)
            if t.track_id is not None
        }
        stale_ids = [tid for tid in self._trajectories if tid not in live_ids]
        for tid in stale_ids:
            del self._trajectories[tid]

        self._last_tracks = output
        return self.active_tracks()


def create_tracker(
    tracking_config: dict[str, Any] | None = None, *, tracker_type: str | None = None
) -> TrackerProtocol:
    """Build a tracker backend from config and optional explicit backend override."""
    cfg = tracking_config or {}
    name = str(tracker_type if tracker_type is not None else cfg.get("tracker", "botsort"))
    name = name.strip().lower()
    if name not in TRACKER_TYPES:
        allowed = ", ".join(TRACKER_TYPES)
        raise ValueError(f"Unsupported tracker {name!r}. Choose from: {allowed}")

    if name == "sort":
        return Tracker(
            max_age=int(cfg.get("max_age", 30)),
            min_hits=int(cfg.get("min_hits", 3)),
            iou_threshold=float(cfg.get("iou_threshold", 0.3)),
        )
    return UltralyticsTrackerAdapter(name, cfg)
