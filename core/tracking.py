"""
Tracking module for object tracking using Kalman filters.
Handles object tracking across frames and trajectory management.
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict

@dataclass
class Track:
    """Represents a tracked object"""
    id: int
    kalman: KalmanFilter
    class_name: str
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    trajectory: List[Tuple[float, float]] = None

    def __post_init__(self):
        if self.trajectory is None:
            self.trajectory = []

class Tracker:
    """Multi-object tracker using Kalman filters"""
    
    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        """
        Initialize tracker
        
        Args:
            max_age: Maximum number of frames to keep track without detection
            min_hits: Minimum number of detections before track is confirmed
            iou_threshold: IOU threshold for matching detections to tracks
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: List[Track] = []
        self.frame_count = 0
        self.next_id = 0

    def _create_kalman_filter(self, bbox: Tuple[float, float, float, float]) -> KalmanFilter:
        """Create a Kalman filter for a new track"""
        kf = KalmanFilter(dim_x=7, dim_z=4)  # State: [x, y, s, r, x', y', s'] where s is scale/area
        dt = 1.0  # Time step

        # State transition matrix
        kf.F = np.array([
            [1, 0, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, 0, dt],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])

        # Measurement matrix
        kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])

        # Measurement noise
        kf.R[2:, 2:] *= 10.

        # Process noise
        kf.Q[-1, -1] *= 0.01
        kf.Q[4:, 4:] *= 0.01

        # Initial state
        kf.x[:4] = self._convert_bbox_to_z(bbox)
        
        return kf

    def _convert_bbox_to_z(self, bbox: Tuple[float, float, float, float]) -> np.ndarray:
        """Convert bounding box to measurement vector"""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w/2.
        y = bbox[1] + h/2.
        s = w * h  # scale is just area
        r = w / float(h)  # aspect ratio
        return np.array([x, y, s, r]).reshape((4, 1))

    def _convert_x_to_bbox(self, x: np.ndarray) -> Tuple[float, float, float, float]:
        """Convert state vector to bounding box"""
        w = np.sqrt(x[2] * x[3])
        h = x[2] / w
        return (x[0] - w/2., x[1] - h/2., x[0] + w/2., x[1] + h/2.)

    def _iou(self, bbox1: Tuple[float, float, float, float], 
             bbox2: Tuple[float, float, float, float]) -> float:
        """Calculate Intersection over Union between two bounding boxes"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Update tracks with new detections
        
        Args:
            detections: List of detections from current frame
            
        Returns:
            List of tracks with updated states
        """
        self.frame_count += 1
        
        # Get predicted locations from existing tracks
        trks = []
        for t in self.tracks:
            t.kalman.predict()
            trks.append(self._convert_x_to_bbox(t.kalman.x))
        
        # Associate detections to tracks
        matched, unmatched_dets, unmatched_trks = self._associate_detections_to_tracks(
            detections, trks, self.iou_threshold)
        
        # Update matched tracks
        for t, trk in enumerate(self.tracks):
            if t not in unmatched_trks:
                d = matched[np.where(matched[:, 1] == t)[0], 0]
                trk.kalman.update(self._convert_bbox_to_z(detections[d[0]]['bbox']))
                trk.hits += 1
                trk.time_since_update = 0
                trk.trajectory.append((trk.kalman.x[0], trk.kalman.x[1]))
            else:
                trk.time_since_update += 1
        
        # Create and initialize new tracks for unmatched detections
        for i in unmatched_dets:
            trk = Track(
                id=self.next_id,
                kalman=self._create_kalman_filter(detections[i]['bbox']),
                class_name=detections[i]['class_name'],
                trajectory=[(detections[i]['bbox'][0] + detections[i]['bbox'][2])/2,
                          (detections[i]['bbox'][1] + detections[i]['bbox'][3])/2]
            )
            self.tracks.append(trk)
            self.next_id += 1
        
        # Remove dead tracks
        self.tracks = [t for t in self.tracks if t.time_since_update < self.max_age]
        
        # Return confirmed tracks
        return [{
            'id': t.id,
            'bbox': self._convert_x_to_bbox(t.kalman.x),
            'class_name': t.class_name,
            'trajectory': t.trajectory
        } for t in self.tracks if t.hits >= self.min_hits]

    def _associate_detections_to_tracks(self, detections: List[Dict[str, Any]], 
                                      trks: List[Tuple[float, float, float, float]], 
                                      iou_threshold: float) -> Tuple[np.ndarray, List[int], List[int]]:
        """Associate detections to tracks using Hungarian algorithm"""
        if len(trks) == 0:
            return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)
        
        iou_matrix = np.zeros((len(detections), len(trks)))
        for d, det in enumerate(detections):
            for t, trk in enumerate(trks):
                iou_matrix[d, t] = self._iou(det['bbox'], trk)
        
        # Use Hungarian algorithm to find optimal assignment
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        
        matched_indices = np.column_stack((row_ind, col_ind))
        unmatched_detections = [d for d in range(len(detections)) if d not in matched_indices[:, 0]]
        unmatched_tracks = [t for t in range(len(trks)) if t not in matched_indices[:, 1]]
        
        # Filter out matches with low IOU
        matches = []
        for m in matched_indices:
            if iou_matrix[m[0], m[1]] < iou_threshold:
                unmatched_detections.append(m[0])
                unmatched_tracks.append(m[1])
            else:
                matches.append(m)
        
        return np.array(matches), unmatched_detections, unmatched_tracks 