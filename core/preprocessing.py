"""
Image preprocessing module for frame normalization and augmentation.
"""

import cv2
import numpy as np
from typing import Tuple, Optional

class Preprocessor:
    """Image preprocessor for detection pipeline"""
    
    def __init__(self, target_size: Tuple[int, int] = (640, 640)):
        """Initialize preprocessor
        
        Args:
            target_size: Target size for resizing (width, height)
        """
        self.target_size = target_size
        
    def preprocess(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """Preprocess frame for detection
        
        Args:
            frame: Input frame
            
        Returns:
            Tuple of (preprocessed frame, scale factor)
        """
        # Get original dimensions
        height, width = frame.shape[:2]
        
        # Calculate scale factor
        scale = min(self.target_size[0] / width, self.target_size[1] / height)
        
        # Calculate new dimensions
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Resize image
        resized = cv2.resize(frame, (new_width, new_height))
        
        # Create padded image
        padded = np.zeros((self.target_size[1], self.target_size[0], 3), dtype=np.uint8)
        padded[:new_height, :new_width] = resized
        
        return padded, scale
        
    def postprocess(self, 
                   detections: list,
                   scale: float,
                   original_shape: Tuple[int, int]) -> list:
        """Convert detections back to original image coordinates
        
        Args:
            detections: List of detections in preprocessed coordinates
            scale: Scale factor used in preprocessing
            original_shape: Original image shape (height, width)
            
        Returns:
            List of detections in original coordinates
        """
        processed_detections = []
        
        for det in detections:
            # Scale bounding box back to original size
            x1, y1, x2, y2 = det['bbox']
            x1 = int(x1 / scale)
            y1 = int(y1 / scale)
            x2 = int(x2 / scale)
            y2 = int(y2 / scale)
            
            # Clip to image boundaries
            x1 = max(0, min(x1, original_shape[1]))
            y1 = max(0, min(y1, original_shape[0]))
            x2 = max(0, min(x2, original_shape[1]))
            y2 = max(0, min(y2, original_shape[0]))
            
            processed_detections.append({
                'bbox': [x1, y1, x2, y2],
                'confidence': det['confidence'],
                'class': det['class']
            })
            
        return processed_detections 