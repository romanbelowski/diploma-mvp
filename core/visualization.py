"""
Visualization module for drawing detections, tracks, and trajectories.
Handles all visual elements and overlays for the video feed.
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

class Visualizer:
    """Handles visualization of detections and tracks"""
    
    def __init__(self):
        # Default colors for different classes
        self.colors = {
            "Танк": (0, 0, 255),      # Red
            "БТР/БМП": (255, 0, 0),   # Blue
            "Авто": (0, 255, 255),    # Yellow
            "Людина": (0, 255, 0),    # Green
        }
        self.default_color = (255, 255, 255)  # White
        
        # Visualization settings
        self.show_confidence = True
        self.show_trajectory = True
        self.trajectory_length = 30  # Number of points to show in trajectory
        
    def set_class_colors(self, colors: Dict[str, Tuple[int, int, int]]):
        """Update colors for different classes"""
        self.colors.update(colors)
        
    def draw_detections(self, frame: np.ndarray, 
                       detections: List[Dict[str, Any]],
                       enabled_classes: Optional[List[str]] = None) -> np.ndarray:
        """
        Draw detection bounding boxes and labels
        
        Args:
            frame: Input frame
            detections: List of detections
            enabled_classes: List of class names to show (None for all)
            
        Returns:
            Frame with detections drawn
        """
        if enabled_classes is None:
            enabled_classes = list(self.colors.keys())
            
        for det in detections:
            cls_name = det['class_name']
            if cls_name not in enabled_classes:
                continue
                
            # Get bounding box and confidence
            x1, y1, x2, y2 = map(int, det['bbox'])
            conf = det['confidence']
            
            # Get color for this class
            color = self.colors.get(cls_name, self.default_color)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label
            label = cls_name
            if self.show_confidence:
                label += f": {conf:.2f}"
                
            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), 
                        (x1 + label_w, y1), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                       
        return frame
        
    def draw_tracks(self, frame: np.ndarray,
                   tracks: List[Dict[str, Any]],
                   enabled_classes: Optional[List[str]] = None) -> np.ndarray:
        """
        Draw tracks with trajectories
        
        Args:
            frame: Input frame
            tracks: List of tracks
            enabled_classes: List of class names to show (None for all)
            
        Returns:
            Frame with tracks drawn
        """
        if enabled_classes is None:
            enabled_classes = list(self.colors.keys())
            
        for track in tracks:
            cls_name = track['class_name']
            if cls_name not in enabled_classes:
                continue
                
            # Get bounding box and trajectory
            x1, y1, x2, y2 = map(int, track['bbox'])
            trajectory = track.get('trajectory', [])
            
            # Get color for this class
            color = self.colors.get(cls_name, self.default_color)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw trajectory if enabled
            if self.show_trajectory and trajectory:
                # Limit trajectory length
                trajectory = trajectory[-self.trajectory_length:]
                
                # Draw trajectory points
                for i in range(1, len(trajectory)):
                    cv2.line(frame,
                            (int(trajectory[i-1][0]), int(trajectory[i-1][1])),
                            (int(trajectory[i][0]), int(trajectory[i][1])),
                            color, 2)
            
            # Draw track ID
            track_id = track.get('id', '?')
            label = f"ID: {track_id}"
            
            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), 
                        (x1 + label_w, y1), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                       
        return frame
        
    def draw_stats(self, frame: np.ndarray,
                  stats: Dict[str, int]) -> np.ndarray:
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
        cv2.rectangle(frame, (padding, padding),
                     (padding + text_w, padding + text_h + padding),
                     (0, 0, 0), -1)
        
        # Draw text
        y = padding + text_h
        for line in stats_text:
            cv2.putText(frame, line, (padding, y),
                       font, font_scale, (255, 255, 255), thickness)
            y += text_h // len(stats_text)
            
        return frame 