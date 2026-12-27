"""
Data pipeline module for video capture and frame processing.
Handles video source management and frame iteration.
"""

import logging
import os
from collections.abc import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)

class VideoSource:
    """Handles video source (camera or file) and frame iteration"""
    
    def __init__(self, source: str | int = 0):
        """
        Initialize video source
        
        Args:
            source: Video source (camera index or file path)
        """
        self.source = source
        self.cap: cv2.VideoCapture | None = None
        self.total_frames = 0
        self.current_frame = 0
        self.fps: float = 0.0
        self.frame_count = 0
        self.start_time = 0
        
    def open(self) -> bool:
        """Open video source"""
        try:
            # Try to convert source to number (for camera index)
            source: int | str
            try:
                source = int(self.source)
            except ValueError:
                source = self.source
                
            self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                return False
                
            # Get total frames for video files
            if isinstance(source, str):
                self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            else:
                self.total_frames = 0  # Camera has no total frame count
                
            # Initialize FPS calculation
            self.frame_count = 0
            self.start_time = cv2.getTickCount()
            self.fps = 0
            
            return True
            
        except Exception as e:
            logger.error("Error opening video source %s: %s", self.source, e)
            return False
            
    def close(self):
        """Close video source"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            
    def read(self) -> tuple[bool, np.ndarray | None]:
        """
        Read next frame
        
        Returns:
            Tuple of (success, frame)
        """
        if self.cap is None:
            return False, None
            
        ret, frame = self.cap.read()
        if not ret:
            # For files: return to the beginning
            if isinstance(self.source, str) and os.path.isfile(self.source):
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.current_frame = 0
                ret, frame = self.cap.read()
                if not ret:
                    return False, None
            else:
                return False, None
                
        self.current_frame += 1
        
        # Update FPS
        self.frame_count += 1
        if self.frame_count >= 10:
            end_time = cv2.getTickCount()
            elapsed_time = (end_time - self.start_time) / cv2.getTickFrequency()
            self.fps = self.frame_count / elapsed_time
            self.frame_count = 0
            self.start_time = cv2.getTickCount()
            
        return True, frame
        
    def seek(self, frame_number: int) -> bool:
        """
        Seek to specific frame
        
        Args:
            frame_number: Frame number to seek to
            
        Returns:
            Success status
        """
        if self.cap is None or not isinstance(self.source, str):
            return False
            
        if 0 <= frame_number < self.total_frames:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            self.current_frame = frame_number
            return True
        return False
        
    def get_frame(self) -> np.ndarray | None:
        """
        Get current frame without advancing
        
        Returns:
            Current frame
        """
        if self.cap is None:
            return None
            
        current_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        ret, frame = self.cap.read()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)
        
        return frame if ret else None
        
    def get_properties(self) -> dict:
        """
        Get video properties
        
        Returns:
            Dictionary of video properties
        """
        if self.cap is None:
            return {}
            
        return {
            'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self.cap.get(cv2.CAP_PROP_FPS),
            'total_frames': self.total_frames,
            'current_frame': self.current_frame
        }
        
    def __iter__(self) -> Iterator[np.ndarray]:
        """Iterator interface for frame iteration"""
        return self
        
    def __next__(self) -> np.ndarray:
        """Get next frame"""
        ret, frame = self.read()
        if not ret or frame is None:
            raise StopIteration
        return frame 