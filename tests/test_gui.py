"""Exercise the Qt window without a physical display, camera or checkpoint."""

from unittest.mock import patch

import pytest
from PyQt6.QtWidgets import QApplication

from ui import app


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication(["gui-test", "-platform", "offscreen"])


@pytest.fixture
def window_factory(qt):
    windows = []

    def create(*, gpu_available=True):
        with patch.object(app, "SystemMonitor") as monitor:
            monitor.return_value.gpu_available = gpu_available
            window = app.MainWindow()
        windows.append(window)
        window.show()
        qt.processEvents()
        return window

    with (
        patch.object(app, "YOLOv8Detector") as detector,
        patch.object(app.VideoThread, "start", autospec=True),
    ):
        detector.return_value.model_path = "sample.pt"
        detector.return_value.classes = {0: "sample"}
        detector.get_available_models.return_value = ["sample"]
        yield create
        for window in windows:
            window.close()
            window.deleteLater()
        qt.processEvents()


def test_window_lifecycle(window_factory):
    window = window_factory()
    assert window.isVisible()
    assert window.gpu_bar.isVisible()
    assert window.stats_timer.isActive()
    assert window.resource_timer.isActive()

    with patch.object(window.video_thread, "stop", wraps=window.video_thread.stop) as stop:
        assert window.close()
        stop.assert_called_once_with()
    assert not window.stats_timer.isActive()
    assert not window.resource_timer.isActive()
    assert not window.isVisible()


def test_window_without_gpu_monitoring(window_factory):
    window = window_factory(gpu_available=False)
    window.system_monitor.get_all_metrics.return_value = {"cpu": 4.0, "ram": 20.0}
    window.update_resources()
    assert window.gpu_label.isVisible()
    assert window.cpu_bar.value() == 4
    assert window.ram_bar.value() == 20
