"""Focused offscreen tests for operator UI theme, state transitions, shortcuts, and legend."""

from unittest.mock import patch

import numpy as np
import pytest
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import QApplication

from ui import app
from ui.theme import (
    DEFAULT_CLASS_COLORS_BGR,
    AppState,
    TrackEventLog,
    bgr_to_hex,
    format_frame_time,
    get_class_color,
    resource_bar_chunk_color,
)


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication(["ui-ux-test", "-platform", "offscreen"])


@pytest.fixture
def window(qt, tmp_path):
    with (
        patch.object(app, "YOLOv8Detector") as detector,
        patch.object(app, "SystemMonitor") as monitor,
        patch.object(app.VideoThread, "start", autospec=True),
    ):
        detector.return_value.model_path = str(app.PROJECT_ROOT / "models" / "my_model.pt")
        detector.return_value.model = object()
        detector.return_value.classes = {0: "car", 1: "ifv", 2: "person", 3: "tank"}
        detector.return_value.device = "cpu"
        detector.return_value.use_half = False
        detector.get_available_models.return_value = ["my_model"]
        monitor.return_value.gpu_available = False
        win = app.MainWindow()
        win.snapshot_dir = tmp_path / "snapshots"
    win.show()
    qt.processEvents()
    yield win
    win.close()
    win.deleteLater()
    qt.processEvents()


def test_class_color_mapping_and_fallback():
    # All four model classes have distinct color-blind-safe BGR values
    colors = {cls: get_class_color(cls) for cls in ("car", "ifv", "person", "tank")}
    assert len(set(colors.values())) == 4
    assert colors == DEFAULT_CLASS_COLORS_BGR

    # Configured overrides take precedence
    assert get_class_color("car", {"car": (10, 20, 30)}) == (10, 20, 30)
    assert bgr_to_hex((50, 85, 230)) == "#E65532"

    # Unknown class names receive a deterministic fallback color
    unknown_a = get_class_color("drone")
    unknown_b = get_class_color("drone")
    assert unknown_a == unknown_b
    assert len(unknown_a) == 3


def test_isa101_resource_thresholds():
    normal = resource_bar_chunk_color(40.0)
    warn = resource_bar_chunk_color(80.0)
    critical = resource_bar_chunk_color(95.0)
    assert len({normal, warn, critical}) == 3
    assert resource_bar_chunk_color(74.9) == normal
    assert resource_bar_chunk_color(75.0) == warn
    assert resource_bar_chunk_color(90.0) == critical


def test_format_frame_time():
    assert format_frame_time(0, 30.0) == "00:00"
    assert format_frame_time(90, 30.0) == "00:03"
    assert format_frame_time(3750, 30.0) == "02:05"
    assert format_frame_time(10, 0.0) == "00:00"


def test_track_event_log_records_first_seen_and_bounds_history():
    log = TrackEventLog(max_events=3)
    first = log.record(
        [
            {"id": 1, "class_name": "car", "confidence": 0.85},
            {"id": 2, "class_name": "person", "confidence": 0.62},
            {"class_name": "car", "confidence": 0.50},  # untracked detection ignored
        ],
        frame_index=10,
        timestamp="12:00:00",
    )
    assert len(first) == 2
    assert first[0].format_line() == "12:00:00  #1 car 0.85  f10"
    assert log.unique_counts() == {"car": 1, "person": 1}

    # Repeated IDs do not create duplicate events
    repeat = log.record([{"id": 1, "class_name": "car", "confidence": 0.90}], frame_index=11)
    assert repeat == []

    # Bounded to max_events
    log.record(
        [
            {"id": 3, "class_name": "tank", "confidence": 0.91},
            {"id": 4, "class_name": "ifv", "confidence": 0.77},
        ],
        frame_index=12,
        timestamp="12:00:02",
    )
    assert len(log.events) == 3
    assert [e.track_id for e in log.events] == [2, 3, 4]

    log.clear()
    assert log.events == []
    assert log.unique_counts() == {}


def test_state_transitions_and_non_blocking_error_banner(window):
    assert window.state == AppState.IDLE
    assert window.state_badge.text() == AppState.IDLE.value
    assert not window.error_banner.isVisible()

    window.set_state(AppState.LOADING)
    assert window.state_badge.text() == AppState.LOADING.value

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    window.update_frame(frame, [])
    assert window.state == AppState.RUNNING
    assert window.state_badge.text() == AppState.RUNNING.value

    window.toggle_play_pause()
    assert window.state == AppState.PAUSED
    assert window.state_badge.text() == AppState.PAUSED.value

    window.show_error("Capture read failed")
    assert window.state == AppState.ERROR
    assert window.error_banner.isVisible()
    assert "Capture read failed" in window.error_banner_label.text()

    window.dismiss_error()
    assert not window.error_banner.isVisible()
    assert window.state == AppState.IDLE


def test_keyboard_shortcuts_registered_and_active(window):
    expected_action_shortcuts = {
        window.open_action: "O",
        window.camera_action: "C",
        window.play_pause_action: "Space",
        window.prev_frame_action: "Left",
        window.next_frame_action: "Right",
        window.start_stop_action: "D",
        window.screenshot_action: "S",
        window.fullscreen_action: "F",
    }
    for action, key in expected_action_shortcuts.items():
        assert action.shortcut() == QKeySequence(key)
        assert key in action.toolTip()

    assert {"T", "L", "Escape"} <= set(window.shortcuts.keys())

    # Escape dismisses an active error banner
    window.show_error("Temporary warning")
    assert window.error_banner.isVisible()
    window.handle_escape()
    assert not window.error_banner.isVisible()


def test_legend_table_and_event_log_update_from_detections(window):
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = [
        {"id": 10, "class_name": "car", "confidence": 0.88, "bbox": (20, 20, 80, 80)},
        {"id": 11, "class_name": "car", "confidence": 0.74, "bbox": (100, 20, 150, 70)},
        {"id": 12, "class_name": "tank", "confidence": 0.91, "bbox": (180, 90, 260, 160)},
    ]
    window.video_thread.current_frame = 5
    window.update_frame(frame, detections)
    window.update_statistics()

    rows = {}
    for r in range(window.stats_table.rowCount()):
        cls = window.stats_table.item(r, 0).text()
        now = int(window.stats_table.item(r, 1).text())
        tracks = int(window.stats_table.item(r, 2).text())
        rows[cls] = (now, tracks)

    assert rows["car"] == (2, 2)
    assert rows["tank"] == (1, 1)
    assert rows["ifv"] == (0, 0)
    assert window.event_log_list.count() == 3

    window.clear_event_log()
    assert window.event_log_list.count() == 0


def test_snapshot_saves_without_blocking_dialog(window):
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    window.update_frame(frame, [])
    window.take_screenshot()
    saved = list(window.snapshot_dir.glob("snapshot_*.png"))
    assert len(saved) == 1


def test_sidebar_has_no_system_resources_panel(window):
    from PyQt6.QtWidgets import QGroupBox, QProgressBar

    titles = {box.title() for box in window.findChildren(QGroupBox)}
    assert "SYSTEM RESOURCES" not in titles
    assert window.findChildren(QProgressBar) == []


def test_status_bar_resource_readouts_follow_isa101_colours(window):
    window.system_monitor.get_all_metrics.return_value = {"cpu": 40.0, "ram": 80.0}
    window.update_resources()
    assert window.cpu_status_label.text() == "CPU 40%"
    assert window.ram_status_label.text() == "RAM 80%"
    assert window.gpu_status_label.text() == "GPU n/a"
    assert resource_bar_chunk_color(40.0) in window.cpu_status_label.styleSheet()
    assert resource_bar_chunk_color(80.0) in window.ram_status_label.styleSheet()
    assert resource_bar_chunk_color(95.0) != resource_bar_chunk_color(80.0)

    window.system_monitor.gpu_available = True
    window.system_monitor.get_all_metrics.return_value = {
        "cpu": 10.0,
        "ram": 20.0,
        "gpu": 95.0,
    }
    window.update_resources()
    assert window.gpu_status_label.text() == "GPU 95%"
    assert resource_bar_chunk_color(95.0) in window.gpu_status_label.styleSheet()
