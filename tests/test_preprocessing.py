"""
Unit tests for the preprocessing module.
"""

import pytest
import numpy as np
import cv2

from core.preprocessing import Preprocessor
from tests.test_utils import create_test_image

class TestPreprocessor:
    """Tests for the Preprocessor class"""
    
    def test_init(self):
        """Test initialization"""
        preprocessor = Preprocessor((640, 640))
        assert preprocessor.target_size == (640, 640)
        
        # Test with different target size
        preprocessor = Preprocessor((416, 416))
        assert preprocessor.target_size == (416, 416)
        
    def test_preprocess_smaller(self):
        """Test preprocessing an image smaller than target size"""
        # Create a test image smaller than target size
        test_image = create_test_image(320, 240)
        
        # Preprocess
        preprocessor = Preprocessor((640, 640))
        processed, scale = preprocessor.preprocess(test_image)
        
        # Check dimensions
        assert processed.shape[:2] == (640, 640)
        assert scale > 1.0  # Image should be scaled up
        
        # Check scale calculation (should be 640/320 = 2.0)
        assert pytest.approx(scale, 0.01) == 2.0
        
    def test_preprocess_larger(self):
        """Test preprocessing an image larger than target size"""
        # Create a test image larger than target size
        test_image = create_test_image(1280, 720)
        
        # Preprocess
        preprocessor = Preprocessor((640, 640))
        processed, scale = preprocessor.preprocess(test_image)
        
        # Check dimensions
        assert processed.shape[:2] == (640, 640)
        assert scale < 1.0  # Image should be scaled down
        
        # Check scale calculation (should be 640/1280 = 0.5)
        assert pytest.approx(scale, 0.01) == 0.5
        
    def test_preprocess_non_square(self):
        """Test preprocessing a non-square image to square target"""
        # Create a rectangular test image
        test_image = create_test_image(800, 400)
        
        # Preprocess
        preprocessor = Preprocessor((640, 640))
        processed, scale = preprocessor.preprocess(test_image)
        
        # Check dimensions
        assert processed.shape[:2] == (640, 640)
        
        # Check scale calculation (should be 640/800 = 0.8)
        assert pytest.approx(scale, 0.01) == 0.8
        
    def test_postprocess(self):
        """Test postprocessing detections back to original coordinates"""
        # Create test image and detection
        original_shape = (480, 640)  # height, width
        detections = [
            {
                'bbox': [100, 100, 200, 200],
                'confidence': 0.9,
                'class': 'Танк'
            }
        ]
        
        # Apply with scale factor of 0.5 (simulating a 1280x960 original image)
        preprocessor = Preprocessor((640, 640))
        scale = 0.5
        processed_detections = preprocessor.postprocess(detections, scale, original_shape)
        
        # Check coordinates (should be doubled)
        assert processed_detections[0]['bbox'] == [200, 200, 400, 400]
        
    def test_postprocess_clipping(self):
        """Test boundary clipping in postprocessing"""
        # Create test image and detection with coordinates that would be outside
        # the original image when scaled back
        original_shape = (480, 640)  # height, width
        detections = [
            {
                'bbox': [600, 600, 700, 700],  # Will be outside original image when scaled
                'confidence': 0.9,
                'class': 'Танк'
            }
        ]
        
        # Apply with scale factor of 0.5
        preprocessor = Preprocessor((640, 640))
        scale = 0.5
        processed_detections = preprocessor.postprocess(detections, scale, original_shape)
        
        # Check coordinates (should be clipped to image boundaries)
        assert processed_detections[0]['bbox'][0] <= 640  # x1 <= width
        assert processed_detections[0]['bbox'][1] <= 480  # y1 <= height
        assert processed_detections[0]['bbox'][2] <= 640  # x2 <= width
        assert processed_detections[0]['bbox'][3] <= 480  # y2 <= height 