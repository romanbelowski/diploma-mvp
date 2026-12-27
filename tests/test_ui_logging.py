"""Verify GUI diagnostics without loading weights, starting a camera or opening a window."""

import logging
from unittest.mock import Mock, patch

import numpy as np
import pytest

from ui import app


@pytest.mark.parametrize(
    "model, level, message",
    [
        (object(), logging.INFO, "Loaded model from fixture.pt"),
        (None, logging.ERROR, "Failed to load model from fixture.pt"),
    ],
)
def test_model_load_status(model, level, message, caplog, capsys):
    with patch.object(app, "YOLOv8Detector") as detector:
        detector.return_value.model = model
        with caplog.at_level(logging.INFO, logger=app.__name__):
            app.VideoThread("fixture.pt")

    assert caplog.record_tuples == [(app.__name__, level, message)]
    assert capsys.readouterr().out == ""


def test_detector_initialization_logs_exception(caplog):
    error = RuntimeError("initialization failed")
    with patch.object(app, "YOLOv8Detector", side_effect=error):
        thread = app.VideoThread("fixture.pt")

    assert thread.detector is None
    assert caplog.records[-1].levelno == logging.ERROR
    assert caplog.records[-1].exc_info[1] is error


@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
def test_detection_details_are_debug_only(level, caplog, capsys):
    window = Mock()
    window.class_checkboxes = {"sample": Mock()}
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    detections = [{"class_name": "sample", "bbox": None}]

    with patch.object(app, "QPixmap"), caplog.at_level(level, logger=app.__name__):
        app.MainWindow.update_frame(window, frame, detections)

    expected = []
    if level == logging.DEBUG:
        expected.append((app.__name__, logging.DEBUG, "Detection: class=sample, bbox=None"))
    expected.append(
        (app.__name__, logging.WARNING, "Expected a four-value bounding box, got NoneType")
    )
    assert caplog.record_tuples == expected
    assert capsys.readouterr().out == ""


def test_startup_error_is_logged_and_shown(caplog):
    error = RuntimeError("window unavailable")
    with (
        patch.object(app, "QApplication"),
        patch.object(app, "MainWindow", side_effect=error),
        patch.object(app.QMessageBox, "critical") as dialog,
        pytest.raises(SystemExit) as exit_info,
    ):
        app.main()

    assert exit_info.value.code == 1
    assert caplog.records[-1].exc_info[1] is error
    dialog.assert_called_once_with(None, "Error", "Application failed to start: window unavailable")
