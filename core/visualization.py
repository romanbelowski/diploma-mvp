"""
Visualization module for drawing detections, tracks, and trajectories.
Handles all visual elements and overlays for the video feed.
"""

from typing import Any

import cv2
import numpy as np


class Visualizer:
    """Handles visualization of detections and tracks"""

    def __init__(self):
        # Default colors for different classes
        self.colors = {
            "tank": (50, 85, 230),  # Vermilion (#E65532)
            "ifv": (248, 189, 56),  # Sky blue (#38BDF8)
            "car": (66, 194, 245),  # Amber gold (#F5C242)
            "person": (252, 132, 192),  # Orchid violet (#C084FC)
        }
        self.default_color = (255, 255, 255)  # White

        # Visualization settings
        self.show_confidence = True
        self.show_trajectory = True
        self.trajectory_length = 30  # Number of points to show in trajectory

    def set_class_colors(self, colors: dict[str, tuple[int, int, int]]):
        """Update colors for different classes"""
        self.colors.update(colors)

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
        enabled_classes: list[str] | None = None,
    ) -> np.ndarray:
        """
        Draw detection bounding boxes and labels

        Args:
            frame: Input frame
            detections: List of detections
            enabled_classes: List of class names to show (None for all)

        Returns:
            Frame with detections drawn
        """
        for det in detections:
            cls_name = det["class_name"]
            if enabled_classes is not None and cls_name not in enabled_classes:
                continue

            # Get bounding box and confidence
            x1, y1, x2, y2 = map(int, det["bbox"])
            conf = det["confidence"]

            # Get color for this class
            color = self.colors.get(cls_name, self.default_color)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Prepare label
            label = cls_name
            if self.show_confidence:
                label += f": {conf:.2f}"

            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)

            # Draw label text
            cv2.putText(
                frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
            )

        return frame

    def format_track_label(self, track: dict[str, Any]) -> str:
        """Format a track overlay label matching the GUI: '<class> #<id>[ <conf>]'."""
        cls_name = str(track.get("class_name", ""))
        track_id = track.get("id", "?")
        label = f"{cls_name} #{track_id}" if cls_name else f"#{track_id}"
        conf = track.get("confidence")
        if self.show_confidence and conf is not None:
            label += f" {float(conf):.2f}"
        return label

    def draw_tracks(
        self,
        frame: np.ndarray,
        tracks: list[dict[str, Any]],
        enabled_classes: list[str] | None = None,
    ) -> np.ndarray:
        """
        Draw tracks with trajectories

        Args:
            frame: Input frame
            tracks: List of tracks
            enabled_classes: List of class names to show (None for all)

        Returns:
            Frame with tracks drawn
        """
        for track in tracks:
            cls_name = track["class_name"]
            if enabled_classes is not None and cls_name not in enabled_classes:
                continue

            # Get bounding box and trajectory
            x1, y1, x2, y2 = map(int, track["bbox"])
            trajectory = track.get("trajectory", [])

            # Get color for this class
            color = self.colors.get(cls_name, self.default_color)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw trajectory if enabled
            if self.show_trajectory and trajectory:
                # Limit trajectory length
                trajectory = trajectory[-self.trajectory_length :]

                if len(trajectory) >= 2:
                    pts = np.asarray(trajectory, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)

            label = self.format_track_label(track)

            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)

            # Draw label text
            cv2.putText(
                frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
            )

        return frame

    def draw_stats(self, frame: np.ndarray, stats: dict[str, int]) -> np.ndarray:
        """
        Draw statistics overlay

        Args:
            frame: Input frame
            stats: Dictionary of class counts

        Returns:
            Frame with statistics drawn
        """
        # Create stats text
        stats_text = []
        for cls_name, count in stats.items():
            stats_text.append(f"{cls_name}: {count}")

        # Draw background
        text = "\n".join(stats_text)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        padding = 10

        # Get text size
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        text_h = text_h * len(stats_text)

        # Draw background rectangle
        cv2.rectangle(
            frame, (padding, padding), (padding + text_w, padding + text_h + padding), (0, 0, 0), -1
        )

        # Draw text
        y = padding + text_h
        for line in stats_text:
            cv2.putText(frame, line, (padding, y), font, font_scale, (255, 255, 255), thickness)
            y += text_h // len(stats_text)

        return frame
