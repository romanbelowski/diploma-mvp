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
        detector.return_value.model_path = str(app.PROJECT_ROOT / "models" / "my_model.pt")
        detector.return_value.classes = {0: "sample"}
        detector.get_available_models.return_value = ["my_model", "broken"]
        yield create
        for window in windows:
            window.close()
            window.deleteLater()
        qt.processEvents()


def test_window_lifecycle(window_factory):
    window = window_factory()
    assert window.isVisible()
    assert window.gpu_status_label.text() == "GPU n/a"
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
    assert window.cpu_status_label.text() == "CPU 4%"
    assert window.ram_status_label.text() == "RAM 20%"
    assert window.gpu_status_label.text() == "GPU n/a"
    assert not hasattr(window, "cpu_bar")


def test_default_config_is_independent_of_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = app.load_gui_config()
    assert config.config_path == str(app.PROJECT_ROOT / "config.yaml")
    assert config.get_model_path() == str(app.PROJECT_ROOT / "models" / "my_model.pt")


def test_model_override_is_relative_to_caller(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    settings = tmp_path / "settings"
    settings.mkdir()
    config_path = settings / "custom.yaml"
    config_path.write_text("model:\n  path: local.pt\nvisualization:\n  show_confidence: false\n")
    (settings / "local.pt").touch()
    (tmp_path / "override.pt").touch()

    config = app.load_gui_config(config_path)
    assert config.get_model_path() == str(settings / "local.pt")
    assert config.get_visualization_config()["show_confidence"] is False
    overridden = app.load_gui_config(config_path, "override.pt")
    assert overridden.get_model_path() == str(tmp_path / "override.pt")


def test_bad_configuration_does_not_silently_load_another_model(tmp_path):
    config_path = tmp_path / "broken.yaml"
    config_path.write_text("[]")
    with pytest.raises(ValueError, match="Could not read configuration"):
        app.load_gui_config(config_path)
    config_path.write_text("model:\n  path: missing.pt\n")
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        app.load_gui_config(config_path)


def test_idle_window_and_cancelled_file_dialog_leave_camera_closed(window_factory):
    window = window_factory()
    assert window.video_thread.source is None
    assert not window.play_pause_action.isEnabled()
    assert not window.screenshot_action.isEnabled()
    with patch.object(app.QFileDialog, "getOpenFileName", return_value=("", "")):
        window.open_action.trigger()
    window.video_thread.start.assert_not_called()
    assert window.video_thread.source is None


def test_camera_requires_explicit_selection(window_factory):
    window = window_factory()
    window.config.set_video_config({"source": 2})
    window.video_thread.start.assert_not_called()
    window.camera_action.trigger()
    window.video_thread.start.assert_called_once()
    assert window.video_thread.source == 2
    assert window.play_pause_action.isEnabled()
    window.video_thread.finished.emit()
    assert not window.play_pause_action.isEnabled()


def test_file_selection_resets_playback_state(window_factory):
    window = window_factory()
    window.video_thread.pause()
    with patch.object(app.QFileDialog, "getOpenFileName", return_value=("example.mp4", "")):
        window.open_action.trigger()
    assert window.video_thread.source == "example.mp4"
    assert not window.video_thread.paused
    window.video_thread.start.assert_called_once()


def test_window_waits_for_a_slow_capture_to_close(window_factory):
    window = window_factory()
    with patch.object(window.video_thread, "stop", side_effect=[False, True]):
        assert not window.close()
        assert window.isVisible()
        assert not window.isEnabled()
        assert not window.stats_timer.isActive()
        assert not window.resource_timer.isActive()
        window.video_thread.finished.emit()
        assert not window.isVisible()


def test_failed_capture_is_released_once(qt):
    with patch.object(app, "YOLOv8Detector"), patch.object(app.cv2, "VideoCapture") as capture:
        capture.return_value.isOpened.return_value = False
        worker = app.VideoThread("fixture.pt")
        worker.set_source("missing.mp4")
        worker.start()
        assert worker.wait(3000)
        assert worker.stop()
        capture.return_value.release.assert_called_once_with()
        assert worker.cap is None


def test_interrupt_during_source_open_is_not_lost(qt):
    from threading import Event

    opening = Event()
    proceed = Event()

    def open_source():
        opening.set()
        return proceed.wait(3)

    with patch.object(app, "YOLOv8Detector"), patch.object(app.cv2, "VideoCapture") as capture:
        capture.return_value.isOpened.side_effect = open_source
        capture.return_value.read.return_value = (False, None)
        worker = app.VideoThread("fixture.pt")
        worker.set_source(0)
        worker.start()
        try:
            assert opening.wait(3)
            worker.requestInterruption()
        finally:
            proceed.set()
            assert worker.wait(3000)
        capture.return_value.read.assert_not_called()
        capture.return_value.release.assert_called_once_with()


def test_toolbar_is_readable_without_a_desktop_icon_theme(window_factory):
    window = window_factory()
    assert window.toolbar.toolButtonStyle() == app.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
    assert window.open_action.text() == "Open file"
    assert window.camera_action.text() == "Use camera"
    assert window.display_label.text() == window.IDLE_MESSAGE


def test_display_uses_configured_class_names_and_colors(window_factory):
    window = window_factory()
    colors = window.config.get_visualization_config()["colors"]
    assert set(colors) == {"car", "ifv", "person", "tank"}
    assert window.class_colors == {name: tuple(value) for name, value in colors.items()}


def test_failed_model_selection_restores_previous_choice(window_factory):
    window = window_factory()
    detector = window.video_thread.detector
    detector.switch_model.return_value = False
    window.model_combo.setCurrentText("broken")

    assert window.error_banner.isVisible()
    assert "broken" in window.error_banner_label.text()
    detector.switch_model.assert_called_once_with("broken")
    assert window.model_combo.currentText() == "my_model"
    assert window.config.get_model_path() == detector.model_path
    assert "Switched" not in window.statusBar().currentMessage()


def test_unreadable_checkpoint_fails_before_playback(qt):
    with patch.object(app, "YOLOv8Detector") as detector, patch.object(app, "SystemMonitor"):
        detector.return_value.model = None
        with pytest.raises(RuntimeError, match="Could not load model"):
            app.MainWindow()
