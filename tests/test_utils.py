"""Test utilities and helper functions."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


def create_test_image(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a blank BGR test image."""
    return np.zeros((height, width, 3), dtype=np.uint8)


def create_mock_detection(class_name: str = "tank") -> dict:
    """Create a sample detection dictionary."""
    return {
        "bbox": (100, 100, 200, 200),
        "confidence": 0.85,
        "class_id": 3,
        "class_name": class_name,
    }


def create_mock_track(class_name: str = "tank") -> dict:
    """Create a sample track dictionary."""
    return {
        "id": 1,
        "bbox": (100, 100, 200, 200),
        "class_name": class_name,
        "confidence": 0.85,
        "trajectory": [(150, 150), (160, 155), (175, 165)],
    }


def get_test_resources_dir() -> Path:
    return Path(__file__).parent / "resources"


def create_test_resources_dir() -> Path:
    resources_dir = get_test_resources_dir()
    resources_dir.mkdir(parents=True, exist_ok=True)
    return resources_dir
