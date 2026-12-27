"""Check the launch path without starting a second Qt application."""

import runpy
import sys
from unittest.mock import patch

import pytest

from ui import app


def test_main_delegates_to_modular_window():
    with patch.object(app, "main") as launch:
        runpy.run_path(str(app.PROJECT_ROOT / "main.py"), run_name="__main__")
        launch.assert_called_once_with()


def test_startup_preserves_qt_arguments_and_uses_model_override(tmp_path, monkeypatch):
    settings = tmp_path / "settings.yaml"
    settings.write_text("model:\n  path: missing.pt\n")
    model = tmp_path / "override.pt"
    model.touch()
    args = ["main.py", "--config", str(settings), "--model", str(model), "-platform", "offscreen"]
    monkeypatch.setattr(sys, "argv", args)
    with (
        patch.object(app, "QApplication") as qt,
        patch.object(app, "MainWindow") as window,
        pytest.raises(SystemExit) as exit_info,
    ):
        qt.return_value.exec.return_value = 0
        app.main()

    assert exit_info.value.code == 0
    qt.assert_called_once_with(["main.py", "-platform", "offscreen"])
    assert window.call_args.args[0].get_model_path() == str(model)
    window.return_value.show.assert_called_once_with()
