"""
Unit tests for the detection module.
"""

import pytest
import numpy as np
import os
from unittest.mock import MagicMock, patch
from pathlib import Path

from core.detection import YOLOv8Detector
from tests.test_utils import create_test_image

class MockYOLOResults:
    """Mock YOLO results class for testing"""
    def __init__(self, detections=None):
        if detections is None:
            detections = []
        
        # Create mock boxes object
        class MockBoxes:
            def __init__(self, data):
                self.data = data
        
        # Initialize with mocked data
        self.boxes = MockBoxes(np.array(detections))

class TestYOLOv8Detector:
    """Tests for the YOLOv8Detector class"""
    
    @pytest.fixture
    def mock_yolo(self):
        """Create a mocked YOLO model"""
        with patch('core.detection.YOLO') as mock_yolo:
            # Configure the mock
            instance = mock_yolo.return_value
            instance.names = {0: 'Танк', 1: 'БТР/БМП', 2: 'Авто', 3: 'Людина'}
            
            # Return the mocked YOLO class
            yield mock_yolo
    
    def test_init_and_load_model(self, mock_yolo):
        """Test initialization and model loading"""
        # Create detector with mocked YOLO
        detector = YOLOv8Detector('models/test_model.pt')
        
        # Check that YOLO was called correctly
        mock_yolo.assert_called_once_with('models/test_model.pt')
        
        # Check that model and classes were set
        assert detector.model is not None
        assert detector.classes == {0: 'Танк', 1: 'БТР/БМП', 2: 'Авто', 3: 'Людина'}
    
    def test_detect(self, mock_yolo):
        """Test detection with a mocked model"""
        # Configure the mock to return specific results
        instance = mock_yolo.return_value
        mock_results = [MockYOLOResults([
            [100, 100, 200, 200, 0.9, 0],  # x1, y1, x2, y2, conf, cls
            [300, 300, 400, 400, 0.8, 1]
        ])]
        instance.return_value = mock_results
        
        # Create detector and test image
        detector = YOLOv8Detector('models/test_model.pt')
        test_image = create_test_image()
        
        # Perform detection
        detections = detector.detect(test_image)
        
        # Check results
        assert len(detections) == 2
        
        # Check first detection
        assert detections[0]['bbox'] == (100, 100, 200, 200)
        assert detections[0]['confidence'] == 0.9
        assert detections[0]['class_id'] == 0
        assert detections[0]['class_name'] == 'Танк'
        
        # Check second detection
        assert detections[1]['bbox'] == (300, 300, 400, 400)
        assert detections[1]['confidence'] == 0.8
        assert detections[1]['class_id'] == 1
        assert detections[1]['class_name'] == 'БТР/БМП'
    
    def test_detect_no_model(self):
        """Test detection behavior when model is not loaded"""
        # Create detector with model set to None
        detector = YOLOv8Detector('models/nonexistent.pt')
        detector.model = None
        
        # Perform detection
        test_image = create_test_image()
        detections = detector.detect(test_image)
        
        # Should return empty list
        assert detections == []
    
    def test_detect_error_handling(self, mock_yolo):
        """Test error handling during detection"""
        # Configure the mock to raise an exception
        instance = mock_yolo.return_value
        instance.side_effect = Exception("Mocked error")
        
        # Create detector
        detector = YOLOv8Detector('models/test_model.pt')
        
        # Perform detection, should handle the exception and return empty list
        test_image = create_test_image()
        detections = detector.detect(test_image)
        
        # Should return empty list
        assert detections == []
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.glob')
    def test_get_available_models(self, mock_glob, mock_exists):
        """Test getting available models"""
        # Configure mocks
        mock_exists.return_value = True
        mock_glob.return_value = [
            Path('models/yolov8s.pt'),
            Path('models/yolov8m.pt'),
            Path('models/custom.pt')
        ]
        
        # Get available models
        models = YOLOv8Detector.get_available_models()
        
        # Check results
        assert sorted(models) == sorted(['yolov8s', 'yolov8m', 'custom'])
    
    @patch('pathlib.Path.exists')
    def test_get_available_models_no_dir(self, mock_exists):
        """Test getting available models when directory doesn't exist"""
        # Configure mock
        mock_exists.return_value = False
        
        # Get available models
        models = YOLOv8Detector.get_available_models()
        
        # Should return empty list
        assert models == []
    
    @patch('pathlib.Path.exists')
    def test_switch_model_existing(self, mock_exists, mock_yolo):
        """Test switching to an existing model"""
        # Configure mocks
        mock_exists.return_value = True
        
        # Create detector
        detector = YOLOv8Detector('models/test_model.pt')
        
        # Switch model
        result = detector.switch_model('yolov8s')
        
        # Check results
        assert result == True
        assert detector.model_path == str(Path('models/yolov8s.pt'))
        assert mock_yolo.call_count == 2  # Initial load + switch
    
    @patch('pathlib.Path.exists')
    def test_switch_model_download(self, mock_exists, mock_yolo):
        """Test switching to a model that needs to be downloaded"""
        # Configure mocks
        mock_exists.return_value = False
        
        # Create detector
        detector = YOLOv8Detector('models/test_model.pt')
        
        # Switch model
        result = detector.switch_model('yolov8n')
        
        # Check results
        assert result == True
        assert detector.model_path == str(Path('models/yolov8n.pt'))
        assert mock_yolo.call_count == 3  # Initial load + download + load
        
        # Check that save was called on the downloaded model
        mock_yolo.return_value.save.assert_called_once()


def test_local_model_directory_is_preserved_when_switching(tmp_path, monkeypatch):
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    (folder / "first.pt").touch()
    (folder / "second.pt").touch()
    monkeypatch.chdir(tmp_path)
    assert YOLOv8Detector.get_available_models(folder) == ["first", "second"]
    with patch("core.detection.YOLO") as model:
        detector = YOLOv8Detector(str(folder / "first.pt"))
        assert detector.switch_model("second")
        model.assert_called_with(str(folder / "second.pt"))
        assert model.call_count == 2


def test_failed_switch_preserves_loaded_model(tmp_path):
    previous_path = tmp_path / "previous.pt"
    (tmp_path / "broken.pt").touch()
    with patch("core.detection.YOLO") as model:
        detector = YOLOv8Detector(str(previous_path))
        previous_model = detector.model
        model.side_effect = ValueError("Invalid checkpoint")
        assert not detector.switch_model("broken")
        assert detector.model_path == str(previous_path)
        assert detector.model is previous_model
