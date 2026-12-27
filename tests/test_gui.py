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
