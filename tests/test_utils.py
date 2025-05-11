"""
Test utilities and helper functions.
"""

import os
import sys
import numpy as np
from pathlib import Path

# Add parent directory to path so we can import modules
sys.path.insert(0, str(Path(__file__).parent.parent))

def create_test_image(width=640, height=480):
    """Create a test image for detection tests"""
    return np.zeros((height, width, 3), dtype=np.uint8)

def create_mock_detection():
    """Create a mock detection for testing"""
    return {
        'bbox': (100, 100, 200, 200),
        'confidence': 0.85,
        'class_id': 0,
        'class_name': 'Танк'
    }

def create_mock_track():
    """Create a mock track for testing"""
    return {
        'id': 1,
        'bbox': (100, 100, 200, 200),
        'class_name': 'Танк',
        'trajectory': [(150, 150), (151, 151), (152, 152)]
    }

def get_test_resources_dir():
    """Get the path to the test resources directory"""
    return Path(__file__).parent / 'resources'

def create_test_resources_dir():
    """Create test resources directory if it doesn't exist"""
    resources_dir = get_test_resources_dir()
    if not resources_dir.exists():
        resources_dir.mkdir(parents=True)
    return resources_dir 