"""
Tracking module for object tracking using Kalman filters.
Handles object tracking across frames and trajectory management.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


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
    def _iou(
        bbox1: tuple[float, float, float, float],
        bbox2: tuple[float, float, float, float],
    ) -> float:
        """Calculate Intersection over Union between two bounding boxes."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        return intersection / union if union > 0.0 else 0.0

    @staticmethod
    def _iou_batch(dets: np.ndarray, trks: np.ndarray) -> np.ndarray:
        """Compute pairwise IoU matrix between (N, 4) detections and (M, 4) tracks."""
        if dets.size == 0 or trks.size == 0:
            return np.zeros((len(dets), len(trks)), dtype=float)

        xx1 = np.maximum(dets[:, 0:1], trks[:, 0])
        yy1 = np.maximum(dets[:, 1:2], trks[:, 1])
        xx2 = np.minimum(dets[:, 2:3], trks[:, 2])
        yy2 = np.minimum(dets[:, 3:4], trks[:, 3])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_d = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
        area_t = (trks[:, 2] - trks[:, 0]) * (trks[:, 3] - trks[:, 1])
        union = area_d[:, None] + area_t[None, :] - inter
        return np.where(union > 0.0, inter / union, 0.0)

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Update tracks with new detections and return confirmed tracks."""
        self.frame_count += 1

        trks: list[tuple[float, float, float, float]] = []
        for t in self.tracks:
            if (t.kalman.x[2, 0] + t.kalman.x[6, 0]) <= 0.0:
                t.kalman.x[6, 0] = 0.0
            t.kalman.predict()
            trks.append(self._convert_x_to_bbox(t.kalman.x))

        matched, unmatched_dets, _unmatched_trks = self._associate_detections_to_tracks(
            detections, trks, self.iou_threshold
        )

        matched_by_trk = {int(t_idx): int(d_idx) for d_idx, t_idx in matched}
        for t_idx, trk in enumerate(self.tracks):
            d_idx = matched_by_trk.get(t_idx)
            if d_idx is not None:
                det = detections[d_idx]
                trk.kalman.update(self._convert_bbox_to_z(det["bbox"]))
                trk.hits += 1
                trk.time_since_update = 0
                trk.confidence = det.get("confidence", trk.confidence)
                trk.trajectory.append(self._center(trk.kalman.x))
            else:
                trk.time_since_update += 1

        for i in unmatched_dets:
            bbox = detections[i]["bbox"]
            trk = Track(
                id=self.next_id,
                kalman=self._create_kalman_filter(bbox),
                class_name=detections[i]["class_name"],
                trajectory=[(float(bbox[0] + bbox[2]) / 2.0, float(bbox[1] + bbox[3]) / 2.0)],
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
