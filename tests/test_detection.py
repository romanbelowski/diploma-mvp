"""Unit and real-model integration tests for the YOLOv8 detector."""

from unittest.mock import patch

import numpy as np
import pytest

from core.detection import YOLOv8Detector
from tests.test_utils import create_test_image


class MockYOLOResults:
    """Minimal stand-in for an ultralytics Results object."""

    def __init__(self, detections=None):
        class MockBoxes:
            def __init__(self, data):
                self.data = data

        self.boxes = MockBoxes(np.array(detections or [], dtype=float))


class TestYOLOv8Detector:
    @pytest.fixture
    def mock_yolo(self):
        with patch("core.detection.YOLO") as mock_cls:
            mock_cls.return_value.names = {0: "car", 1: "ifv", 2: "person", 3: "tank"}
            yield mock_cls

    def test_init_loads_model_and_classes(self, mock_yolo):
        detector = YOLOv8Detector("models/test_model.pt")
        mock_yolo.assert_called_once_with("models/test_model.pt")
        assert detector.model is mock_yolo.return_value
        assert detector.classes == {0: "car", 1: "ifv", 2: "person", 3: "tank"}

    def test_detect_parses_boxes_and_forwards_thresholds(self, mock_yolo):
        instance = mock_yolo.return_value
        instance.return_value = [
            MockYOLOResults(
                [
                    [100, 100, 200, 200, 0.9, 3],
                    [300, 300, 400, 400, 0.8, 0],
                ]
            )
        ]
        detector = YOLOv8Detector("models/test_model.pt")
        frame = create_test_image()

        detections = detector.detect(frame, conf=0.4, iou=0.55)

        assert len(detections) == 2
        assert detections[0] == {
            "bbox": (100.0, 100.0, 200.0, 200.0),
            "confidence": 0.9,
            "class_id": 3,
            "class_name": "tank",
        }
        assert detections[1]["class_name"] == "car"
        _, kwargs = instance.call_args
        assert kwargs["verbose"] is False
        assert kwargs["conf"] == pytest.approx(0.4)
        assert kwargs["iou"] == pytest.approx(0.55)

    def test_detect_returns_empty_when_model_failed_to_load(self):
        with patch("core.detection.YOLO", side_effect=OSError("missing weights")):
            detector = YOLOv8Detector("models/nonexistent.pt")
        assert detector.model is None
        assert detector.detect(create_test_image()) == []

    def test_detect_returns_empty_on_inference_error(self, mock_yolo):
        mock_yolo.return_value.side_effect = RuntimeError("inference boom")
        detector = YOLOv8Detector("models/test_model.pt")
        assert detector.detect(create_test_image()) == []

    def test_get_available_models_lists_only_pt_files_sorted(self, tmp_path):
        (tmp_path / "b_model.pt").touch()
        (tmp_path / "a_model.pt").touch()
        (tmp_path / "notes.txt").touch()
        assert YOLOv8Detector.get_available_models(tmp_path) == ["a_model", "b_model"]
        assert YOLOv8Detector.get_available_models(tmp_path / "missing") == []

    def test_local_model_directory_is_preserved_when_switching(self, tmp_path, monkeypatch):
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

    def test_failed_switch_preserves_loaded_model(self, tmp_path):
        previous_path = tmp_path / "previous.pt"
        (tmp_path / "broken.pt").touch()
        with patch("core.detection.YOLO") as model:
            detector = YOLOv8Detector(str(previous_path))
            previous_model = detector.model
            model.side_effect = ValueError("Invalid checkpoint")
            assert not detector.switch_model("broken")
            assert detector.model_path == str(previous_path)
            assert detector.model is previous_model

    def test_load_fuses_model_and_detect_forwards_imgsz_and_cpu_half_false(self, mock_yolo):
        instance = mock_yolo.return_value
        instance.return_value = [MockYOLOResults([])]
        with patch("core.detection.torch.cuda.is_available", return_value=False):
            detector = YOLOv8Detector("models/test_model.pt", imgsz=480)
            instance.fuse.assert_called_once()
            assert detector.detect(create_test_image()) == []
            _, kwargs = instance.call_args
            assert kwargs["imgsz"] == 480
            assert "half" not in kwargs

    def test_cuda_enables_half_precision_and_warmup_runs_dummy_frame(self, mock_yolo):
        instance = mock_yolo.return_value
        instance.return_value = [MockYOLOResults([])]
        with patch("core.detection.torch.cuda.is_available", return_value=True):
            detector = YOLOv8Detector("models/test_model.pt", imgsz=640)
            detector.warmup()
            args, kwargs = instance.call_args
            assert args[0].shape == (640, 640, 3)
            assert kwargs["half"] is True
