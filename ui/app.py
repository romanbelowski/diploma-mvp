"""
Main application module that integrates all components.
"""

import argparse
import logging
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QSignalBlocker, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QColor,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import Config
from core.detection import YOLOv8Detector
from core.system_monitor import SystemMonitor
from core.tracking import Tracker
from ui.theme import (
    DARK_STYLESHEET,
    STATE_STYLES,
    AppState,
    TrackEventLog,
    bgr_to_hex,
    format_frame_time,
    get_class_color,
    resource_bar_chunk_color,
)

logger = logging.getLogger(__name__)


def load_gui_config(config_path=PROJECT_ROOT / "config.yaml", model=None):
    """Resolve YAML paths relative to their file and CLI paths relative to the caller."""
    config_path = Path(config_path).expanduser().resolve()
    config = Config()
    if not config.load_config(str(config_path)):
        raise ValueError(f"Could not read configuration: {config_path}")

    if model is not None:
        path = Path(model).expanduser()
    else:
        path = config_path.parent / Path(config.get_model_path()).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    config.set_model_path(str(path.resolve()))
    return config


class VideoThread(QThread):
    """Thread for video processing."""

    update_frame = pyqtSignal(np.ndarray, list)
    update_fps = pyqtSignal(float)
    update_latency = pyqtSignal(float)
    error_occurred = pyqtSignal(str)
    video_ended = pyqtSignal()

    def __init__(self, model_path=None, parent=None):
        super().__init__(parent)
        self.source = None
        self.paused = False
        self.cap = None
        self.model_path = model_path or "models/my_model.pt"
        try:
            self.detector = YOLOv8Detector(self.model_path)
        except Exception as e:
            logger.exception("Failed to initialize detector for %s", self.model_path)
            self.error_occurred.emit(f"Failed to initialize model: {str(e)}")
            self.detector = None
        else:
            if self.detector.model is None:
                logger.error("Failed to load model from %s", self.model_path)
            else:
                logger.info("Loaded model from %s", self.model_path)
        self.fps = 0.0
        self.source_fps = 30.0
        self.last_latency_ms = 0.0
        self.process_enabled = True
        # Settings written by the GUI thread and read by the worker thread.
        self._settings_lock = threading.Lock()
        self.confidence = 0.25
        self.iou = 0.45
        self.tracking_enabled = True
        self.trajectory_length = 30
        self.tracker = Tracker()
        self.total_frames = 0
        self.current_frame = 0

    @property
    def device_label(self) -> str:
        """Return a short human-readable device tag (CUDA or CPU)."""
        if self.detector is None:
            return "CPU"
        dev = str(getattr(self.detector, "device", "") or "").lower()
        if "cuda" in dev or dev.isdigit() or getattr(self.detector, "use_half", False):
            return "CUDA"
        return "CPU"

    def set_source(self, source):
        """Set video source."""
        self.source = source
        self.reset_tracker()
        self.paused = False
        self.current_frame = 0
        self.total_frames = 0

    def stop(self):
        """Request a stop without releasing the capture during a blocking read."""
        self.requestInterruption()
        return self.wait(1500)

    def pause(self):
        """Pause video playback."""
        self.paused = True

    def resume(self):
        """Resume video playback."""
        self.paused = False

    def next_frame(self):
        """Move to next frame."""
        if self.cap is not None and self.paused:
            ret, frame = self.cap.read()
            if ret:
                self.current_frame += 1
                self.process_frame(frame)
            else:
                self.video_ended.emit()

    def prev_frame(self):
        """Move to previous frame."""
        if self.cap is not None and self.paused and self.current_frame > 0:
            self.current_frame -= 1
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
            ret, frame = self.cap.read()
            if ret:
                self.process_frame(frame)

    def configure_tracking(self, tracking_config, trajectory_length=30):
        """Build the tracker from the tracking section of the configuration."""
        with self._settings_lock:
            self.tracker = Tracker(
                max_age=int(tracking_config.get("max_age", 30)),
                min_hits=int(tracking_config.get("min_hits", 3)),
                iou_threshold=float(tracking_config.get("iou_threshold", 0.3)),
            )
            self.trajectory_length = max(1, int(trajectory_length))

    def set_thresholds(self, confidence=None, iou=None):
        """Store thresholds for the next detector call."""
        with self._settings_lock:
            if confidence is not None:
                self.confidence = float(confidence)
            if iou is not None:
                self.iou = float(iou)

    def get_thresholds(self):
        with self._settings_lock:
            return self.confidence, self.iou

    def set_tracking_enabled(self, enabled):
        """Turn tracking on or off and drop tracks from the previous mode."""
        with self._settings_lock:
            self.tracking_enabled = bool(enabled)
            self.tracker.reset()

    def reset_tracker(self):
        with self._settings_lock:
            self.tracker.reset()

    def _track(self, detections):
        """Update the tracker and return tracks matched in this frame."""
        with self._settings_lock:
            if not self.tracking_enabled:
                return detections
            self.tracker.update(detections)
            tracks = self.tracker.active_tracks()
            limit = self.trajectory_length
            for track in self.tracker.tracks:
                if len(track.trajectory) > limit:
                    del track.trajectory[:-limit]
            for track in tracks:
                track["trajectory"] = track["trajectory"][-limit:]
            return tracks

    def process_frame(self, frame):
        """Process a single frame."""
        if frame is None:
            return

        detections = []
        if self.process_enabled:
            confidence, iou = self.get_thresholds()
            t0 = time.perf_counter()
            try:
                detections = self.detector.detect(frame, conf=confidence, iou=iou)
            except Exception as e:
                self.error_occurred.emit(f"Detection error: {str(e)}")
                return
            try:
                detections = self._track(detections)
            except Exception as e:
                logger.exception("Tracking failed")
                self.error_occurred.emit(f"Tracking error: {str(e)}")
                return
            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
            self.update_latency.emit(self.last_latency_ms)

        self.update_frame.emit(frame, detections)

    def run(self):
        """Main video processing loop."""
        if self.source is None or self.isInterruptionRequested():
            return
        if self.detector is None or self.detector.model is None:
            self.error_occurred.emit("Could not load the selected model.")
            return

        try:
            self.cap = cv2.VideoCapture(self.source)
            self._read_video()
        except cv2.error as exc:
            self.error_occurred.emit(f"Could not read video: {exc}")
        finally:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def _read_video(self):
        """Read an open capture until the user stops playback or the source ends."""
        if not self.cap.isOpened():
            self.error_occurred.emit(f"Error: Could not open video source {self.source}")
            return

        if isinstance(self.source, str):
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        else:
            self.total_frames = 0

        reported_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.source_fps = reported_fps if reported_fps > 0 else 30.0

        frames_count = 0
        start_time = cv2.getTickCount()

        while not self.isInterruptionRequested():
            if not self.paused:
                ret, frame = self.cap.read()
                if self.isInterruptionRequested():
                    break
                if not ret:
                    if isinstance(self.source, str) and os.path.isfile(self.source):
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.current_frame = 0
                        self.reset_tracker()
                        continue
                    break

                self.current_frame += 1
                self.process_frame(frame)

                frames_count += 1
                if frames_count >= 10:
                    end_time = cv2.getTickCount()
                    elapsed_time = (end_time - start_time) / cv2.getTickFrequency()
                    if elapsed_time > 0:
                        self.fps = frames_count / elapsed_time
                        self.update_fps.emit(self.fps)
                    frames_count = 0
                    start_time = cv2.getTickCount()

            self.msleep(15)

    def switch_model(self, model_name: str) -> bool:
        """Keep the current selection on a failed load."""
        if self.detector is None or not self.detector.switch_model(model_name):
            self.error_occurred.emit(f"Failed to switch to model: {model_name}")
            return False
        self.reset_tracker()
        return True


class MainWindow(QMainWindow):
    """Main operator console window."""

    IDLE_MESSAGE = "Open a video file or select the camera to begin."

    def __init__(self, config=None):
        super().__init__()
        self.config = config if config is not None else load_gui_config()
        self.system_monitor = SystemMonitor()
        self.video_thread = VideoThread(model_path=self.config.get_model_path(), parent=self)
        self.video_thread.set_thresholds(
            self.config.get_confidence_threshold(), self.config.get_iou_threshold()
        )
        self.video_thread.configure_tracking(
            self.config.get_tracking_config(),
            self.config.get_visualization_config().get("trajectory_length", 30),
        )
        detector = self.video_thread.detector
        if detector is None or detector.model is None:
            raise RuntimeError(f"Could not load model: {self.config.get_model_path()}")
        self._closing = False
        self.state = AppState.IDLE
        self.snapshot_dir = Path.home() / "Pictures" / "diploma-mvp"
        self.track_event_log = TrackEventLog(max_events=200)
        self.shortcuts: dict[str, QShortcut] = {}

        self.video_thread.finished.connect(self.on_thread_finished)
        self.video_thread.video_ended.connect(self.on_video_ended)
        self.video_thread.update_frame.connect(self.update_frame)
        self.video_thread.update_fps.connect(self.update_fps)
        self.video_thread.update_latency.connect(self.update_latency)
        self.video_thread.error_occurred.connect(self.show_error)

        self.current_frame = None
        self.class_counts: dict[str, int] = {}

        self.setup_ui()
        self.setup_shortcuts()

        self.stats_timer = QTimer(self)
        self.stats_timer.timeout.connect(self.update_statistics)
        self.stats_timer.start(1000)

        self.resource_timer = QTimer(self)
        self.resource_timer.timeout.connect(self.update_resources)
        self.resource_timer.start(1000)

        self.set_playback_enabled(False)
        self.set_state(AppState.IDLE)
        self.update_statistics()

    def _glyph_icon(self, glyph: str, color: str = "#CBD5E1") -> QIcon:
        """Render a crisp monochrome toolbar icon without external image files."""
        pix = QPixmap(16, 16)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(color))
        font = QFont("DejaVu Sans", 11)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, glyph)
        painter.end()
        return QIcon(pix)

    def setup_ui(self):
        """Build the dark video-dominant operator interface."""
        self.setWindowTitle("Aerial Imagery Operator Console — YOLOv8 + SORT")
        self.setMinimumSize(1080, 720)
        self.setStyleSheet(DARK_STYLESHEET)

        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)
        main_layout = QVBoxLayout(self.central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # Non-blocking inline error banner (MIL-STD-1472H 5.17.10.14-17)
        self.error_banner = QFrame(self)
        self.error_banner.setObjectName("errorBanner")
        banner_layout = QHBoxLayout(self.error_banner)
        banner_layout.setContentsMargins(10, 6, 8, 6)
        banner_layout.setSpacing(8)
        self.error_banner_label = QLabel("")
        self.error_banner_label.setObjectName("errorBannerText")
        self.error_banner_label.setWordWrap(True)
        self.error_dismiss_button = QPushButton("Dismiss")
        self.error_dismiss_button.setFixedWidth(68)
        self.error_dismiss_button.clicked.connect(self.dismiss_error)
        banner_layout.addWidget(self.error_banner_label, 1)
        banner_layout.addWidget(self.error_dismiss_button)
        self.error_banner.setVisible(False)
        main_layout.addWidget(self.error_banner)

        # Primary video viewport (~75-80% of window area)
        self.display_label = QLabel(self.IDLE_MESSAGE)
        self.display_label.setObjectName("videoDisplay")
        self.display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.display_label.setMinimumSize(640, 480)
        self.display_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        main_layout.addWidget(self.display_label, 1)

        self.create_toolbar()
        self.create_status_bar()
        self.create_settings_panel()

    def create_toolbar(self):
        """Create main operator toolbar with built-in icons and shortcut tooltips."""
        self.toolbar = self.addToolBar("Playback")
        self.toolbar.setMovable(False)
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        def action(glyph, label, handler, shortcut=None, tooltip=None):
            button = QAction(self._glyph_icon(glyph), label, self)
            if shortcut:
                button.setShortcut(QKeySequence(shortcut))
            if tooltip:
                button.setToolTip(tooltip)
            button.triggered.connect(handler)
            self.toolbar.addAction(button)
            return button

        self.open_action = action(
            "◫",
            "Open file",
            self.open_file,
            shortcut="O",
            tooltip="Open video file (O)",
        )
        self.camera_action = action(
            "◉",
            "Use camera",
            self.use_camera,
            shortcut="C",
            tooltip="Open configured camera feed (C)",
        )
        self.toolbar.addSeparator()
        self.play_pause_action = action(
            "❚❚",
            "Pause",
            self.toggle_play_pause,
            shortcut="Space",
            tooltip="Play / Pause playback (Space)",
        )
        self.prev_frame_action = action(
            "«",
            "Previous frame",
            self.prev_frame,
            shortcut="Left",
            tooltip="Step to previous frame when paused (Left)",
        )
        self.next_frame_action = action(
            "»",
            "Next frame",
            self.next_frame,
            shortcut="Right",
            tooltip="Step to next frame when paused (Right)",
        )
        self.toolbar.addSeparator()
        self.start_stop_action = action(
            "■",
            "Stop detection",
            self.toggle_processing,
            shortcut="D",
            tooltip="Toggle object detection (D)",
        )
        self.screenshot_action = action(
            "⤓",
            "Save frame",
            self.take_screenshot,
            shortcut="S",
            tooltip="Save annotated snapshot to Pictures/diploma-mvp (S)",
        )
        self.fullscreen_action = action(
            "⛶",
            "Fullscreen",
            self.toggle_fullscreen,
            shortcut="F",
            tooltip="Toggle fullscreen viewport (F, Esc to exit)",
        )

    def create_status_bar(self):
        """Create compact ISR telemetry status bar."""
        bar = self.statusBar()

        self.state_badge = QLabel(AppState.IDLE.value)
        self.state_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bar.addPermanentWidget(self.state_badge)

        model_stem = Path(self.config.get_model_path()).stem
        self.model_status_label = QLabel(f"{model_stem} · {self.video_thread.device_label}")
        self.model_status_label.setObjectName("statusSegment")
        bar.addPermanentWidget(self.model_status_label)

        self.tracking_status_label = QLabel("TRACK: ON")
        self.tracking_status_label.setObjectName("statusSegment")
        bar.addPermanentWidget(self.tracking_status_label)

        self.frame_status_label = QLabel("F 0/0 · 00:00")
        self.frame_status_label.setObjectName("statusSegment")
        bar.addPermanentWidget(self.frame_status_label)

        self.latency_label = QLabel("LAT: -- ms")
        self.latency_label.setObjectName("statusSegment")
        bar.addPermanentWidget(self.latency_label)

        self.fps_label = QLabel("FPS: 0.0")
        self.fps_label.setObjectName("statusSegment")
        bar.addPermanentWidget(self.fps_label)

        self.resource_status_label = QLabel("CPU 0% · RAM 0%")
        self.resource_status_label.setObjectName("statusSegment")
        bar.addPermanentWidget(self.resource_status_label)

    def setup_shortcuts(self):
        """Register additional keyboard shortcuts not bound to toolbar actions."""
        specs = [
            ("T", lambda: self.enable_tracking.toggle()),
            ("L", lambda: self.show_labels.toggle()),
            ("Escape", self.handle_escape),
        ]
        for key, handler in specs:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(handler)
            self.shortcuts[key] = shortcut

    def handle_escape(self):
        """Exit fullscreen if active, otherwise dismiss an active error banner."""
        if self.isFullScreen():
            self.showNormal()
        elif self.error_banner.isVisible():
            self.dismiss_error()

    def toggle_fullscreen(self):
        """Toggle fullscreen window mode."""
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def set_state(self, state: AppState, detail: str | None = None):
        """Transition the operator console state and update the status pill."""
        self.state = state
        bg, border, fg = STATE_STYLES[state]
        self.state_badge.setText(state.value)
        self.state_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {border};"
            " border-radius: 3px; padding: 1px 8px; font-weight: 700; font-size: 10px;"
            " letter-spacing: 0.5px;"
        )
        if detail:
            self.statusBar().showMessage(detail, 5000)

    def create_settings_panel(self):
        """Create a single compact right-hand operator sidebar."""
        self.settings_dock = QDockWidget("Operator Controls", self)
        self.settings_dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.settings_dock.setAllowedAreas(
            Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea
        )
        self.settings_dock.setFixedWidth(310)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        settings_container = QWidget()
        settings_container.setObjectName("sidebarContainer")
        settings_layout = QVBoxLayout(settings_container)
        settings_layout.setContentsMargins(8, 4, 8, 8)
        settings_layout.setSpacing(4)

        # 1. Detection group
        detection_group = QGroupBox("DETECTION")
        detection_layout = QGridLayout()
        detection_layout.setHorizontalSpacing(8)
        detection_layout.setVerticalSpacing(6)

        detection_layout.addWidget(QLabel("Conf"), 0, 0)
        self.confidence_slider = QSlider(Qt.Orientation.Horizontal)
        self.confidence_slider.setRange(1, 99)
        self.confidence_slider.setValue(round(self.config.get_confidence_threshold() * 100))
        self.confidence_slider.setToolTip("Minimum detection confidence threshold")
        detection_layout.addWidget(self.confidence_slider, 0, 1)
        self.confidence_value = QLabel(f"{self.confidence_slider.value() / 100:.2f}")
        self.confidence_value.setObjectName("monoValue")
        self.confidence_value.setMinimumWidth(34)
        self.confidence_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        detection_layout.addWidget(self.confidence_value, 0, 2)
        self.confidence_slider.valueChanged.connect(self.on_confidence_changed)

        detection_layout.addWidget(QLabel("IoU"), 1, 0)
        self.iou_slider = QSlider(Qt.Orientation.Horizontal)
        self.iou_slider.setRange(1, 99)
        self.iou_slider.setValue(round(self.config.get_iou_threshold() * 100))
        self.iou_slider.setToolTip("Non-maximum suppression IoU threshold")
        detection_layout.addWidget(self.iou_slider, 1, 1)
        self.iou_value = QLabel(f"{self.iou_slider.value() / 100:.2f}")
        self.iou_value.setObjectName("monoValue")
        self.iou_value.setMinimumWidth(34)
        self.iou_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        detection_layout.addWidget(self.iou_value, 1, 2)
        self.iou_slider.valueChanged.connect(self.on_iou_changed)

        detection_layout.addWidget(QLabel("Model"), 2, 0)
        self.model_combo = QComboBox()
        model_path = Path(self.config.get_model_path())
        available_models = YOLOv8Detector.get_available_models(model_path.parent)
        if not available_models:
            self.model_combo.addItem("No models found")
            self.model_combo.setEnabled(False)
        else:
            self.model_combo.addItems(available_models)
            self.model_combo.setCurrentText(model_path.stem)
        self.model_combo.currentTextChanged.connect(self.on_model_changed)
        detection_layout.addWidget(self.model_combo, 2, 1, 1, 2)

        detection_group.setLayout(detection_layout)
        settings_layout.addWidget(detection_group)

        # 2. Classes & live legend group
        display = self.config.get_visualization_config()
        self.class_colors = {name: tuple(color) for name, color in display["colors"].items()}

        self.display_group = QGroupBox("CLASSES / LEGEND")
        self.display_layout = QVBoxLayout()
        self.display_layout.setSpacing(6)

        self.class_grid = QGridLayout()
        self.class_grid.setHorizontalSpacing(8)
        self.class_grid.setVerticalSpacing(4)
        self.display_layout.addLayout(self.class_grid)

        self.class_checkboxes: dict[str, QCheckBox] = {}
        self._class_swatches: list[QWidget] = []

        self.stats_table = QTableWidget(0, 3)
        self.stats_table.setHorizontalHeaderLabels(["Class", "Now", "Tracks"])
        self.stats_table.verticalHeader().setVisible(False)
        self.stats_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stats_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.stats_table.setAlternatingRowColors(True)
        self.stats_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.stats_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.stats_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )
        self.stats_table.setFixedHeight(112)
        self.display_layout.addWidget(self.stats_table)

        self.display_group.setLayout(self.display_layout)
        settings_layout.addWidget(self.display_group)
        self.update_class_checkboxes()

        # 3. Overlay options group
        overlay_group = QGroupBox("OVERLAY")
        overlay_layout = QGridLayout()
        overlay_layout.setHorizontalSpacing(8)
        overlay_layout.setVerticalSpacing(4)

        self.show_labels = QCheckBox("Labels (L)")
        self.show_labels.setChecked(True)
        self.show_labels.setToolTip("Show class and track ID label chips on boxes (L)")
        overlay_layout.addWidget(self.show_labels, 0, 0)

        self.show_confidence = QCheckBox("Confidence")
        self.show_confidence.setChecked(display["show_confidence"])
        self.show_confidence.setToolTip("Include detection confidence score in label chips")
        overlay_layout.addWidget(self.show_confidence, 0, 1)

        self.enable_tracking = QCheckBox("Tracking (T)")
        self.enable_tracking.setChecked(True)
        self.enable_tracking.setToolTip("Enable SORT multi-object tracking (T)")
        self.enable_tracking.toggled.connect(self.on_tracking_toggled)
        overlay_layout.addWidget(self.enable_tracking, 1, 0)

        self.show_trajectory = QCheckBox("Trajectories")
        self.show_trajectory.setChecked(display["show_trajectory"])
        self.show_trajectory.setToolTip("Draw recent motion trails for tracked objects")
        overlay_layout.addWidget(self.show_trajectory, 1, 1)

        overlay_group.setLayout(overlay_layout)
        settings_layout.addWidget(overlay_group)

        # 4. Event log group (timestamped first-seen per track)
        log_group = QGroupBox("EVENT LOG")
        log_layout = QVBoxLayout()
        log_layout.setSpacing(4)

        log_header = QHBoxLayout()
        log_hint = QLabel("First-seen tracks")
        log_hint.setStyleSheet("color: #9BA7B4; font-size: 10px;")
        self.clear_log_button = QPushButton("Clear")
        self.clear_log_button.setFixedWidth(50)
        self.clear_log_button.clicked.connect(self.clear_event_log)
        log_header.addWidget(log_hint)
        log_header.addStretch()
        log_header.addWidget(self.clear_log_button)
        log_layout.addLayout(log_header)

        self.event_log_list = QListWidget()
        self.event_log_list.setObjectName("eventLog")
        self.event_log_list.setFixedHeight(86)
        log_layout.addWidget(self.event_log_list)

        log_group.setLayout(log_layout)
        settings_layout.addWidget(log_group)

        # 5. Compact system resources group (ISA-101 grey-normal bars)
        res_group = QGroupBox("SYSTEM RESOURCES")
        res_layout = QGridLayout()
        res_layout.setHorizontalSpacing(8)
        res_layout.setVerticalSpacing(5)

        self.cpu_label = QLabel("CPU: 0%")
        self.cpu_label.setObjectName("monoValue")
        self.cpu_bar = QProgressBar()
        self.cpu_bar.setRange(0, 100)
        self.cpu_bar.setValue(0)
        res_layout.addWidget(self.cpu_label, 0, 0)
        res_layout.addWidget(self.cpu_bar, 0, 1)

        self.ram_label = QLabel("RAM: 0%")
        self.ram_label.setObjectName("monoValue")
        self.ram_bar = QProgressBar()
        self.ram_bar.setRange(0, 100)
        self.ram_bar.setValue(0)
        res_layout.addWidget(self.ram_label, 1, 0)
        res_layout.addWidget(self.ram_bar, 1, 1)

        if self.system_monitor.gpu_available:
            self.gpu_label = QLabel("GPU: 0%")
            self.gpu_label.setObjectName("monoValue")
            self.gpu_bar = QProgressBar()
            self.gpu_bar.setRange(0, 100)
            self.gpu_bar.setValue(0)
            res_layout.addWidget(self.gpu_label, 2, 0)
            res_layout.addWidget(self.gpu_bar, 2, 1)

            self.gpu_mem_label = QLabel("VRAM: 0%")
            self.gpu_mem_label.setObjectName("monoValue")
            self.gpu_mem_bar = QProgressBar()
            self.gpu_mem_bar.setRange(0, 100)
            self.gpu_mem_bar.setValue(0)
            res_layout.addWidget(self.gpu_mem_label, 3, 0)
            res_layout.addWidget(self.gpu_mem_bar, 3, 1)
        else:
            self.gpu_label = QLabel("GPU: N/A (CPU mode)")
            self.gpu_label.setStyleSheet("color: #7D8998; font-size: 10px;")
            res_layout.addWidget(self.gpu_label, 2, 0, 1, 2)

        res_group.setLayout(res_layout)
        settings_layout.addWidget(res_group)

        settings_layout.addStretch()
        scroll.setWidget(settings_container)
        self.settings_dock.setWidget(scroll)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.settings_dock)

    def _draw_trajectory(self, frame: np.ndarray, points: list[tuple[int, int]], color):
        """Draw a contrast-haloed tapered trail while keeping the origin in class colour."""
        total = len(points) - 1
        if total <= 0:
            return
        # Dark halo underneath for legibility on bright roads/roofs
        for start, end in zip(points, points[1:], strict=False):
            cv2.line(frame, start, end, (15, 18, 24), 3, lineType=cv2.LINE_AA)
        # Tapered core in class color (1px oldest -> 2px newest)
        for idx, (start, end) in enumerate(zip(points, points[1:], strict=False)):
            thickness = 2 if idx >= total // 2 else 1
            cv2.line(frame, start, end, color, thickness, lineType=cv2.LINE_AA)
        # Preserve exact class color at trail origin point
        ox, oy = points[0]
        if 0 <= oy < frame.shape[0] and 0 <= ox < frame.shape[1]:
            frame[oy, ox] = color

    def _draw_label_chip(
        self, frame: np.ndarray, x1: int, y1: int, label: str, color: tuple[int, int, int]
    ):
        """Draw a high-contrast dark label chip with a class-colored left accent stripe."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.48
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        pad_x = 5
        pad_y = 4
        accent_w = 3
        chip_w = accent_w + pad_x + tw + pad_x
        chip_h = th + baseline + pad_y * 2

        h, w = frame.shape[:2]
        cx1 = max(0, min(x1, max(0, w - chip_w)))
        cy2 = y1 - 2
        cy1 = cy2 - chip_h
        if cy1 < 0:
            cy1 = max(0, y1 + 2)
            cy2 = min(h, cy1 + chip_h)

        # Dark slate chip background (#10141A in BGR)
        cv2.rectangle(
            frame, (cx1, cy1), (min(w - 1, cx1 + chip_w), min(h - 1, cy2)), (26, 20, 16), -1
        )
        # Class-colored left accent bar
        cv2.rectangle(frame, (cx1, cy1), (min(w - 1, cx1 + accent_w), min(h - 1, cy2)), color, -1)
        text_x = cx1 + accent_w + pad_x
        text_y = min(h - 2, cy2 - pad_y - baseline + 2)
        cv2.putText(
            frame,
            label,
            (text_x, text_y),
            font,
            font_scale,
            (240, 244, 248),
            thickness,
            cv2.LINE_AA,
        )

    def update_frame(self, frame, detections):
        """Update displayed frame with high-contrast detections and tracks."""
        if frame is None:
            return

        self.current_frame = frame.copy()
        self.screenshot_action.setEnabled(True)

        self.class_counts = {}
        for cls_name in self.class_checkboxes:
            self.class_counts[cls_name] = 0

        class_colors = (
            self.class_colors if isinstance(getattr(self, "class_colors", None), dict) else {}
        )
        show_labels_widget = getattr(self, "show_labels", None)
        show_labels = show_labels_widget.isChecked() if show_labels_widget is not None else True

        enabled_detections = []
        for det in detections:
            cls_name = det["class_name"]
            if cls_name in self.class_checkboxes and self.class_checkboxes[cls_name].isChecked():
                self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1

                bbox = det["bbox"]
                logger.debug("Detection: class=%s, bbox=%s", cls_name, bbox)

                if (
                    isinstance(bbox, tuple)
                    and len(bbox) == 4
                    or isinstance(bbox, list)
                    and len(bbox) == 4
                ):
                    x1, y1, x2, y2 = bbox
                else:
                    logger.warning(
                        "Expected a four-value bounding box, got %s", type(bbox).__name__
                    )
                    continue

                enabled_detections.append(det)
                confidence = det.get("confidence")
                color = get_class_color(cls_name, class_colors)

                trajectory = det.get("trajectory") or []
                if self.show_trajectory.isChecked() and len(trajectory) > 1:
                    points = [(int(px), int(py)) for px, py in trajectory]
                    self._draw_trajectory(frame, points, color)

                ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
                # Subtle dark outer contrast halo + crisp 2px class box
                cv2.rectangle(
                    frame,
                    (max(0, ix1 - 1), max(0, iy1 - 1)),
                    (min(frame.shape[1] - 1, ix2 + 1), min(frame.shape[0] - 1, iy2 + 1)),
                    (15, 18, 24),
                    1,
                )
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), color, 2)

                if show_labels:
                    label = cls_name
                    if "id" in det:
                        label += f" #{det['id']}"
                    if self.show_confidence.isChecked() and confidence is not None:
                        label += f" {confidence:.2f}"
                    self._draw_label_chip(frame, ix1, iy1, label, color)

        # Keep annotated frame for snapshots
        self.current_frame = frame.copy()

        # Record first-seen track events & update telemetry when running on a real MainWindow
        event_log = getattr(self, "track_event_log", None)
        if isinstance(event_log, TrackEventLog):
            frame_idx = getattr(self.video_thread, "current_frame", 0)
            new_events = event_log.record(enabled_detections, frame_index=frame_idx)
            if new_events and hasattr(self, "event_log_list"):
                for event in new_events:
                    self.event_log_list.addItem(event.format_line())
                while self.event_log_list.count() > event_log.max_events:
                    self.event_log_list.takeItem(0)
                self.event_log_list.scrollToBottom()

            if self.state == AppState.LOADING:
                self.set_state(AppState.RUNNING)
            total = getattr(self.video_thread, "total_frames", 0)
            src_fps = getattr(self.video_thread, "source_fps", 30.0)
            elapsed = format_frame_time(frame_idx, src_fps)
            if total > 0:
                self.frame_status_label.setText(f"F {frame_idx}/{total} · {elapsed}")
            else:
                self.frame_status_label.setText(f"F {frame_idx} · {elapsed}")

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        q_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(
            self.display_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.display_label.setPixmap(scaled_pixmap)

    def on_confidence_changed(self, value: int):
        """Apply the confidence slider to the detector."""
        threshold = value / 100
        self.confidence_value.setText(f"{threshold:.2f}")
        self.video_thread.set_thresholds(confidence=threshold)

    def on_iou_changed(self, value: int):
        """Apply the IoU slider to non-maximum suppression."""
        threshold = value / 100
        self.iou_value.setText(f"{threshold:.2f}")
        self.video_thread.set_thresholds(iou=threshold)

    def on_tracking_toggled(self, enabled: bool):
        """Switch persistent track IDs on or off."""
        self.video_thread.set_tracking_enabled(enabled)
        self.show_trajectory.setEnabled(enabled)
        self.tracking_status_label.setText("TRACK: ON" if enabled else "TRACK: OFF")
        if not enabled:
            self.track_event_log.clear()
            self.event_log_list.clear()

    def on_model_changed(self, model_name: str):
        """Show the active model even if loading the new selection failed."""
        previous = Path(self.config.get_model_path())
        self.set_state(AppState.LOADING, f"Loading model {model_name}…")
        if not self.video_thread.switch_model(model_name):
            with QSignalBlocker(self.model_combo):
                self.model_combo.setCurrentText(previous.stem)
            return
        self.config.set_model_path(self.video_thread.detector.model_path)
        self.track_event_log.clear()
        self.event_log_list.clear()
        self.update_class_checkboxes()
        self.update_statistics()
        self.model_status_label.setText(f"{model_name} · {self.video_thread.device_label}")
        if self.video_thread.isRunning():
            self.set_state(
                AppState.PAUSED if self.video_thread.paused else AppState.RUNNING,
                f"Switched to model: {model_name}",
            )
        else:
            self.set_state(AppState.IDLE, f"Switched to model: {model_name}")

    def update_class_checkboxes(self):
        """Rebuild color-coded class filter checkboxes in a compact 2-column grid."""
        for widget in self._class_swatches:
            self.class_grid.removeWidget(widget)
            widget.deleteLater()
        self._class_swatches.clear()
        self.class_checkboxes.clear()

        for index, name in enumerate(self.video_thread.detector.classes.values()):
            cell = QWidget()
            cell_layout = QHBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(5)

            hex_color = bgr_to_hex(get_class_color(name, self.class_colors))
            swatch = QLabel()
            swatch.setFixedSize(10, 10)
            swatch.setStyleSheet(
                f"background-color: {hex_color}; border-radius: 2px; border: 1px solid #0F1115;"
            )
            checkbox = QCheckBox(name)
            checkbox.setChecked(True)
            cell_layout.addWidget(swatch)
            cell_layout.addWidget(checkbox, 1)

            row, col = divmod(index, 2)
            self.class_grid.addWidget(cell, row, col)
            self._class_swatches.append(cell)
            self.class_checkboxes[name] = checkbox

    def clear_event_log(self):
        """Clear the track event log list and unique-track history."""
        self.track_event_log.clear()
        self.event_log_list.clear()
        self.update_statistics()

    def _apply_bar_color(self, bar: QProgressBar, percent: float):
        chunk = resource_bar_chunk_color(percent)
        bar.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {chunk}; border-radius: 2px; }}"
        )

    def update_resources(self):
        """Update ISA-101 resource monitors and status bar summary."""
        metrics = self.system_monitor.get_all_metrics()

        cpu_usage = float(metrics.get("cpu", 0.0))
        self.cpu_label.setText(f"CPU: {cpu_usage:.0f}%")
        self.cpu_bar.setValue(int(cpu_usage))
        self._apply_bar_color(self.cpu_bar, cpu_usage)

        ram_usage = float(metrics.get("ram", 0.0))
        self.ram_label.setText(f"RAM: {ram_usage:.0f}%")
        self.ram_bar.setValue(int(ram_usage))
        self._apply_bar_color(self.ram_bar, ram_usage)

        if self.system_monitor.gpu_available:
            gpu_usage = float(metrics.get("gpu", 0.0))
            self.gpu_label.setText(f"GPU: {gpu_usage:.0f}%")
            self.gpu_bar.setValue(int(gpu_usage))
            self._apply_bar_color(self.gpu_bar, gpu_usage)

            gpu_mem = float(metrics.get("gpu_memory", 0.0))
            self.gpu_mem_label.setText(f"VRAM: {gpu_mem:.0f}%")
            self.gpu_mem_bar.setValue(int(gpu_mem))
            self._apply_bar_color(self.gpu_mem_bar, gpu_mem)

            self.resource_status_label.setText(
                f"CPU {cpu_usage:.0f}% · RAM {ram_usage:.0f}% · GPU {gpu_usage:.0f}%"
            )
        else:
            self.resource_status_label.setText(f"CPU {cpu_usage:.0f}% · RAM {ram_usage:.0f}%")

    def update_fps(self, fps: float):
        """Update FPS readout in status bar."""
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def update_latency(self, latency_ms: float):
        """Update per-frame inference+tracking latency readout."""
        self.latency_label.setText(f"LAT: {latency_ms:.0f} ms")

    def update_statistics(self):
        """Refresh the live per-class count and unique-track legend table."""
        unique = self.track_event_log.unique_counts()
        classes = list(self.class_checkboxes.keys())
        self.stats_table.setRowCount(len(classes))

        for row, cls_name in enumerate(classes):
            self.stats_table.setRowHeight(row, 22)
            now_count = self.class_counts.get(cls_name, 0)
            track_count = unique.get(cls_name, 0)

            cls_item = QTableWidgetItem(cls_name)
            hex_color = bgr_to_hex(get_class_color(cls_name, self.class_colors))
            cls_item.setForeground(QColor(hex_color))

            now_item = QTableWidgetItem(str(now_count))
            now_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            tracks_item = QTableWidgetItem(str(track_count))
            tracks_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )

            self.stats_table.setItem(row, 0, cls_item)
            self.stats_table.setItem(row, 1, now_item)
            self.stats_table.setItem(row, 2, tracks_item)

    def open_file(self):
        """Open video file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open a video file", "", "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)"
        )
        if file_path:
            self.start_video(file_path)

    def use_camera(self):
        """Open the configured camera only after an explicit selection."""
        self.start_video(self.config.get_video_config()["source"])

    def set_playback_enabled(self, enabled: bool):
        """Keep playback controls inactive until a source has been selected."""
        self.play_pause_action.setEnabled(enabled)
        self.prev_frame_action.setEnabled(enabled)
        self.next_frame_action.setEnabled(enabled)
        self.start_stop_action.setEnabled(enabled)
        self.screenshot_action.setEnabled(enabled and self.current_frame is not None)

    def start_video(self, source):
        """Switch sources only after the previous capture has been released."""
        if not self.video_thread.stop():
            self.statusBar().showMessage("Still closing the previous source. Please try again.")
            return
        self.dismiss_error()
        self.current_frame = None
        self.class_counts.clear()
        self.track_event_log.clear()
        self.event_log_list.clear()
        self.display_label.setText("Opening video…")
        self.update_fps(0.0)
        self.latency_label.setText("LAT: -- ms")
        self.frame_status_label.setText("F 0/0 · 00:00")
        self.video_thread.set_source(source)
        self.play_pause_action.setText("Pause")
        self.play_pause_action.setIcon(self._glyph_icon("❚❚"))
        self.set_playback_enabled(True)
        self.set_state(AppState.LOADING, f"Source: {source}")
        self.video_thread.start()

    def on_thread_finished(self):
        """An earlier source can finish just before another one starts."""
        if self.video_thread.isRunning():
            return
        if self._closing:
            self.close()
            return
        self.set_playback_enabled(False)
        self.update_fps(0.0)
        self.latency_label.setText("LAT: -- ms")
        if self.state != AppState.ERROR:
            self.set_state(AppState.IDLE)
            self.statusBar().clearMessage()
        if self.current_frame is None:
            self.display_label.setText(self.IDLE_MESSAGE)

    def toggle_processing(self):
        """Toggle object detection processing."""
        self.video_thread.process_enabled = not self.video_thread.process_enabled
        if self.video_thread.process_enabled:
            self.statusBar().showMessage("Detection enabled", 3000)
            self.start_stop_action.setIcon(self._glyph_icon("■"))
            self.start_stop_action.setText("Stop detection")
        else:
            self.statusBar().showMessage("Detection disabled", 3000)
            self.start_stop_action.setIcon(self._glyph_icon("▶"))
            self.start_stop_action.setText("Start detection")

    def take_screenshot(self):
        """Save current annotated frame to the user snapshot directory without blocking."""
        if self.current_frame is None:
            return

        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            file_path = self.snapshot_dir / f"snapshot_{stamp}.png"
            if not cv2.imwrite(str(file_path), self.current_frame):
                raise OSError(f"Could not write snapshot to {file_path}")
            self.statusBar().showMessage(f"Snapshot saved: {file_path}", 5000)
        except OSError as exc:
            self.show_error(f"Snapshot failed: {exc}")

    def show_error(self, message: str):
        """Display a non-blocking inline error banner."""
        if not self._closing:
            self.error_banner_label.setText(message)
            self.error_banner.setVisible(True)
            self.set_state(AppState.ERROR)

    def dismiss_error(self):
        """Hide the inline error banner and restore the active state badge."""
        self.error_banner.setVisible(False)
        self.error_banner_label.clear()
        if self.state == AppState.ERROR:
            if self.video_thread.isRunning():
                next_state = AppState.PAUSED if self.video_thread.paused else AppState.RUNNING
            else:
                next_state = AppState.IDLE
            self.set_state(next_state)

    def closeEvent(self, event):
        """Defer closing if the capture backend is still returning from a read."""
        self._closing = True
        self.stats_timer.stop()
        self.resource_timer.stop()
        if not self.video_thread.stop():
            self.setEnabled(False)
            self.statusBar().showMessage("Closing video source…")
            event.ignore()
            return
        event.accept()

    def toggle_play_pause(self):
        """Toggle video playback between running and paused states."""
        if self.video_thread.paused:
            self.video_thread.resume()
            self.play_pause_action.setIcon(self._glyph_icon("❚❚"))
            self.play_pause_action.setText("Pause")
            self.set_state(AppState.RUNNING, "Playing")
        else:
            self.video_thread.pause()
            self.play_pause_action.setIcon(self._glyph_icon("▶"))
            self.play_pause_action.setText("Play")
            self.set_state(AppState.PAUSED, "Paused")

    def on_video_ended(self):
        """Handle video end."""
        self.video_thread.pause()
        self.play_pause_action.setIcon(self._glyph_icon("▶"))
        self.play_pause_action.setText("Play")
        self.set_state(AppState.PAUSED, "End of video")

    def prev_frame(self):
        """Move to previous frame."""
        self.video_thread.prev_frame()

    def next_frame(self):
        """Move to next frame."""
        self.video_thread.next_frame()


def main():
    """Application entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Open the desktop application.", allow_abbrev=False
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "config.yaml", help="YAML settings file"
    )
    parser.add_argument("--model", type=Path, help="Override the model path in the settings file")
    args, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_args])

    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    try:
        window = MainWindow(load_gui_config(args.config, args.model))
        window.show()
        sys.exit(app.exec())
    except Exception as e:
        logger.exception("Application failed to start")
        QMessageBox.critical(None, "Error", f"Application failed to start: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
