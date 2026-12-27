"""Offscreen checks for thresholds, tracking and trajectories in the desktop window."""

from unittest.mock import patch

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from core.detection import YOLOv8Detector
from core.tracking import Tracker
from ui import app


class FakeDetector:
    """Detector double that records the thresholds of every call."""

    def __init__(self, model_path="models/my_model.pt"):
        self.model_path = model_path
        self.model = object()
        self.classes = {0: "car", 1: "ifv", 2: "person", 3: "tank"}
        self.calls = []
        self.boxes = [(100, 100, 160, 160, "car"), (300, 220, 380, 280, "tank")]

    def detect(self, frame, conf=None, iou=None):
        self.calls.append({"conf": conf, "iou": iou})
        shift = 4 * len(self.calls)
        return [
            {
                "bbox": (x1 + shift, y1, x2 + shift, y2),
                "confidence": 0.9,
                "class_id": 0,
                "class_name": name,
            }
            for x1, y1, x2, y2, name in self.boxes
        ]

    def switch_model(self, model_name):
        return True

    @staticmethod
    def get_available_models(models_dir=None):
        return ["my_model"]


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication(["gui-pipeline-test", "-platform", "offscreen"])


@pytest.fixture
def window(qt):
    with (
        patch.object(app, "YOLOv8Detector", FakeDetector),
        patch.object(app, "SystemMonitor") as monitor,
        patch.object(app.VideoThread, "start", autospec=True),
    ):
        monitor.return_value.gpu_available = False
        window = app.MainWindow()
    window.show()
    qt.processEvents()
    yield window
    window.close()
    window.deleteLater()
    qt.processEvents()


@pytest.fixture
def sort_window(window):
    """Window with the SORT backend selected, for tests of SORT internals."""
    window.tracker_combo.setCurrentIndex(window.tracker_combo.findData("sort"))
    assert window.video_thread.tracker.name == "sort"
    return window


def run_frames(window, count):
    """Process frames through the worker and collect the emitted detections."""
    emitted = []
    worker = window.video_thread
    worker.update_frame.connect(
        lambda frame, detections: emitted.append((frame.copy(), detections))
    )
    for _ in range(count):
        worker.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
    worker.update_frame.disconnect()
    return emitted


def drawn_frame(window, detections):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    window.update_frame(frame, detections)
    return frame


def test_controls_are_enabled(window):
    assert window.confidence_slider.isEnabled()
    assert window.iou_slider.isEnabled()
    assert window.show_trajectory.isEnabled()
    assert window.enable_tracking.isEnabled()
    assert window.enable_tracking.isChecked()


def test_initial_thresholds_come_from_config(sort_window):
    window = sort_window
    assert window.video_thread.get_thresholds() == (
        window.config.get_confidence_threshold(),
        window.config.get_iou_threshold(),
    )
    tracking = window.config.get_tracking_config()
    assert window.video_thread.tracker.max_age == tracking["max_age"]
    assert window.video_thread.tracker.min_hits == tracking["min_hits"]
    assert window.video_thread.tracker.iou_threshold == tracking["iou_threshold"]


def test_sliders_change_detector_arguments(window):
    detector = window.video_thread.detector
    run_frames(window, 1)
    assert detector.calls[-1] == {
        "conf": window.config.get_confidence_threshold(),
        "iou": window.config.get_iou_threshold(),
    }

    window.confidence_slider.setValue(70)
    window.iou_slider.setValue(30)
    assert window.confidence_value.text() == "0.70"
    assert window.iou_value.text() == "0.30"

    run_frames(window, 1)
    assert detector.calls[-1] == {"conf": 0.7, "iou": 0.3}


def test_detector_forwards_thresholds_to_the_model():
    with patch("core.detection.YOLO") as yolo:
        model = yolo.return_value
        model.names = {0: "car"}
        boxes = type("Boxes", (), {"data": np.zeros((0, 6))})()
        model.return_value = [type("Result", (), {"boxes": boxes})()]
        detector = YOLOv8Detector("models/my_model.pt")

        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        detector.detect(frame)
        model.assert_called_with(frame, verbose=False, imgsz=640)

        detector.detect(frame, conf=0.6, iou=0.2)
        model.assert_called_with(frame, verbose=False, imgsz=640, conf=0.6, iou=0.2)


def test_tracker_keeps_ids_across_frames():
    tracker = Tracker()
    ids = []
    for step in range(5):
        tracker.update(
            [
                {
                    "bbox": (10 + step * 3, 10, 60 + step * 3, 60),
                    "class_name": "car",
                    "confidence": 0.8,
                }
            ]
        )
        ids.append([track["id"] for track in tracker.active_tracks()])
    assert ids == [[0]] * 5
    assert all(isinstance(value, float) for value in tracker.active_tracks()[0]["bbox"])

    tracker.reset()
    assert tracker.tracks == []
    assert tracker.next_id == 0


def test_track_ids_persist_across_frames(sort_window):
    window = sort_window
    emitted = run_frames(window, 5)
    ids = [sorted(det["id"] for det in detections) for _, detections in emitted]
    assert ids == [[0, 1]] * 5
    assert [det["class_name"] for det in emitted[-1][1]] == ["car", "tank"]
    assert all(
        len(det["trajectory"]) == index + 1
        for index, (_, dets) in enumerate(emitted)
        for det in dets
    )


def test_trajectory_history_is_bounded(sort_window):
    window = sort_window
    limit = window.config.get_visualization_config()["trajectory_length"]
    emitted = run_frames(window, limit + 5)
    assert all(len(det["trajectory"]) == limit for det in emitted[-1][1])
    assert all(len(track.trajectory) <= limit for track in window.video_thread.tracker.tracks)


def test_trajectories_render_in_class_colour(sort_window):
    window = sort_window
    _, detections = run_frames(window, 6)[-1]
    car = next(det for det in detections if det["class_name"] == "car")
    colour = window.class_colors["car"]

    window.show_trajectory.setChecked(True)
    with_trails = drawn_frame(window, detections)
    window.show_trajectory.setChecked(False)
    without_trails = drawn_frame(window, detections)

    start = tuple(int(v) for v in car["trajectory"][0])
    assert tuple(int(c) for c in with_trails[start[1], start[0]]) == colour
    assert not np.array_equal(with_trails, without_trails)
    assert tuple(int(c) for c in without_trails[start[1], start[0]]) == (0, 0, 0)


def test_track_ids_are_drawn_on_boxes(window):
    _, detections = run_frames(window, 2)[-1]
    window.show_trajectory.setChecked(False)
    window.show_confidence.setChecked(False)
    with_ids = drawn_frame(window, detections)
    plain = [dict((k, v) for k, v in det.items() if k != "id") for det in detections]
    without_ids = drawn_frame(window, plain)
    assert np.count_nonzero(with_ids) > np.count_nonzero(without_ids)


def test_tracking_toggle_removes_ids(sort_window):
    window = sort_window
    run_frames(window, 3)
    window.enable_tracking.setChecked(False)
    assert not window.show_trajectory.isEnabled()
    _, detections = run_frames(window, 1)[-1]
    assert detections and all("id" not in det for det in detections)

    window.enable_tracking.setChecked(True)
    assert window.show_trajectory.isEnabled()
    _, detections = run_frames(window, 1)[-1]
    assert sorted(det["id"] for det in detections) == [0, 1]


def test_tracker_resets_when_source_or_model_changes(sort_window):
    window = sort_window
    run_frames(window, 3)
    assert window.video_thread.tracker.next_id == 2

    window.video_thread.set_source("other.mp4")
    assert window.video_thread.tracker.tracks == []
    assert window.video_thread.tracker.next_id == 0

    run_frames(window, 2)
    assert window.video_thread.tracker.next_id == 2
    assert window.video_thread.switch_model("my_model")
    assert window.video_thread.tracker.next_id == 0


def test_gui_tracker_selector_switches_backend_and_status(window):
    assert window.tracker_combo.currentData() == "botsort"
    assert window.tracking_status_label.text() == "TRACK: BOTSORT"

    run_frames(window, 2)
    byte_idx = window.tracker_combo.findData("bytetrack")
    assert byte_idx >= 0
    window.tracker_combo.setCurrentIndex(byte_idx)
    assert window.video_thread.tracker.name == "bytetrack"
    assert window.tracking_status_label.text() == "TRACK: BYTE"

    _, dets_byte = run_frames(window, 2)[-1]
    assert dets_byte and all("id" in det for det in dets_byte)

    bot_idx = window.tracker_combo.findData("botsort")
    assert bot_idx >= 0
    window.tracker_combo.setCurrentIndex(bot_idx)
    assert window.video_thread.tracker.name == "botsort"
    assert window.tracking_status_label.text() == "TRACK: BOTSORT"

    window.enable_tracking.setChecked(False)
    assert not window.tracker_combo.isEnabled()
    assert window.tracking_status_label.text() == "TRACK: OFF"

    window.enable_tracking.setChecked(True)
    assert window.tracker_combo.isEnabled()
    assert window.tracking_status_label.text() == "TRACK: BOTSORT"
