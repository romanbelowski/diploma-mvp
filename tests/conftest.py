"""
Pytest configuration file with shared fixtures.
"""

import pytest
import numpy as np
import os
import sys
import warnings
from pathlib import Path

# Add parent directory to path so we can import modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from tests.test_utils import create_test_image, create_mock_detection, create_mock_track

# Check if running in a virtual environment
def is_in_virtualenv():
    """Check if running in a virtual environment"""
    return (
        hasattr(sys, 'real_prefix') or 
        (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    )

# Show warning if not in virtual environment
if not is_in_virtualenv():
    warnings.warn(
        "Tests are not running in a virtual environment! "
        "This may cause dependency conflicts. "
        "Please activate the project's virtual environment before running tests.",
        UserWarning
    )

@pytest.fixture
def test_image():
    """Fixture for a test image"""
    return create_test_image()

@pytest.fixture
def mock_detection():
    """Fixture for a mock detection"""
    return create_mock_detection()

@pytest.fixture
def mock_track():
    """Fixture for a mock track"""
    return create_mock_track()

@pytest.fixture
def test_config():
    """Fixture for a test configuration"""
    from core.config import Config
    config = Config()
    # Ensure model path is valid for tests
    config.set_model_path('models/yolov8s.pt')
    return config 