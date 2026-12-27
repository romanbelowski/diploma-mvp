"""
Main application module that integrates all components.
"""

import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QSignalBlocker, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QIcon, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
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
    """Thread for video processing"""
    update_frame = pyqtSignal(np.ndarray, list)
    update_fps = pyqtSignal(float)
    error_occurred = pyqtSignal(str)
    video_ended = pyqtSignal()  # New signal for video end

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
        self.fps = 0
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

    def set_source(self, source):
        """Set video source"""
        self.source = source
        self.reset_tracker()
        # Reset video state
        self.paused = False
        self.current_frame = 0

    def stop(self):
        """Request a stop without releasing the capture during a blocking read."""
        self.requestInterruption()
        return self.wait(1500)

    def pause(self):
        """Pause video playback"""
        self.paused = True

    def resume(self):
        """Resume video playback"""
        self.paused = False

    def next_frame(self):
        """Move to next frame"""
        if self.cap is not None and self.paused:
            ret, frame = self.cap.read()
            if ret:
                self.current_frame += 1
                self.process_frame(frame)
            else:
                self.video_ended.emit()

    def prev_frame(self):
        """Move to previous frame"""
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
        """Process a single frame"""
        if frame is None:
            return

        # Object detection (if enabled)
        detections = []
        if self.process_enabled:
            confidence, iou = self.get_thresholds()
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

        # Update UI
        self.update_frame.emit(frame, detections)

    def run(self):
        """Main video processing loop"""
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

        # Get total frames for video files
        if isinstance(self.source, str):
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        else:
            self.total_frames = 0  # Camera has no total frame count

        frames_count = 0
        start_time = cv2.getTickCount()

        while not self.isInterruptionRequested():
            if not self.paused:
                ret, frame = self.cap.read()
                if self.isInterruptionRequested():
                    break
                if not ret:
                    # For files: return to the beginning
                    if isinstance(self.source, str) and os.path.isfile(self.source):
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.current_frame = 0
                        self.reset_tracker()
                        continue
                    break

                self.current_frame += 1
                self.process_frame(frame)

                # Calculate FPS
                frames_count += 1
                if frames_count >= 10:
                    end_time = cv2.getTickCount()
                    elapsed_time = (end_time - start_time) / cv2.getTickFrequency()
                    self.fps = frames_count / elapsed_time
                    self.update_fps.emit(self.fps)
                    frames_count = 0
                    start_time = cv2.getTickCount()

            # Small delay to reduce CPU load
            self.msleep(15)

    def switch_model(self, model_name: str) -> bool:
        """Keep the current selection on a failed load."""
        if self.detector is None or not self.detector.switch_model(model_name):
            self.error_occurred.emit(f"Failed to switch to model: {model_name}")
            return False
        self.reset_tracker()
        return True


class MainWindow(QMainWindow):
    """Main application window"""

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
        self.video_thread.finished.connect(self.on_thread_finished)
        self.video_thread.video_ended.connect(self.on_video_ended)
        self.video_thread.update_frame.connect(self.update_frame)
        self.video_thread.update_fps.connect(self.update_fps)
        self.video_thread.error_occurred.connect(self.show_error)
        
        # Initialize current frame reference and class counts
        self.current_frame = None
        self.class_counts = {}
        
        # Setup UI
        self.setup_ui()
        
        # Setup timers
        self.stats_timer = QTimer(self)
        self.stats_timer.timeout.connect(self.update_statistics)
        self.stats_timer.start(1000)  # Update every second
        
        self.resource_timer = QTimer(self)
        self.resource_timer.timeout.connect(self.update_resources)
        self.resource_timer.start(1000)  # Update every second
        
        self.set_playback_enabled(False)

    def setup_ui(self):
        """Setup user interface"""
        self.setWindowTitle("Aerial imagery viewer")
        self.setMinimumSize(1000, 700)
        
        # Create central widget and layout
        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)
        main_layout = QVBoxLayout(self.central_widget)
        
        # Create video display
        self.display_label = QLabel(self.IDLE_MESSAGE)
        self.display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.display_label.setStyleSheet("background-color: #17191c; color: #e5e7eb; padding: 8px;")
        self.display_label.setMinimumSize(640, 480)
        main_layout.addWidget(self.display_label)
        
        # FPS counter in status bar
        self.fps_label = QLabel("FPS: 0")
        self.statusBar().addPermanentWidget(self.fps_label)
        
        # Create toolbar
        self.create_toolbar()
        
        # Create settings panel
        self.create_settings_panel()
        
        # Create statistics panel
        self.create_stats_panel()
        
        # Create resource monitor panel
        self.create_resource_monitor()
        
    def update_frame(self, frame, detections):
        """Update displayed frame with detections"""
        if frame is None:
            return

        # Store current frame and update class counts
        self.current_frame = frame.copy()
        self.screenshot_action.setEnabled(True)

        # Reset class counts
        self.class_counts = {}
        for cls_name in self.class_checkboxes:
            self.class_counts[cls_name] = 0

        # Draw detections on frame
        for det in detections:
            # Check if this class is enabled
            cls_name = det['class_name']
            if cls_name in self.class_checkboxes and self.class_checkboxes[cls_name].isChecked():
                # Update count
                self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1

                # Get bounding box - handle different possible formats
                bbox = det['bbox']
                logger.debug("Detection: class=%s, bbox=%s", cls_name, bbox)
                
                # Handle different bbox formats
                if isinstance(bbox, tuple) and len(bbox) == 4 or isinstance(bbox, list) and len(bbox) == 4:
                    x1, y1, x2, y2 = bbox
                else:
                    logger.warning("Expected a four-value bounding box, got %s", type(bbox).__name__)
                    continue
                    
                confidence = det.get('confidence')

                color = self.class_colors.get(cls_name, (255, 255, 255))

                trajectory = det.get('trajectory') or []
                if self.show_trajectory.isChecked() and len(trajectory) > 1:
                    points = [(int(px), int(py)) for px, py in trajectory]
                    for start, end in zip(points, points[1:], strict=False):
                        cv2.line(frame, start, end, color, 2)

                # Convert coordinates to integers
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Add label with class name and confidence
                label = cls_name
                if 'id' in det:
                    label += f" #{det['id']}"
                if self.show_confidence.isChecked() and confidence is not None:
                    label += f": {confidence:.2f}"

                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Convert OpenCV frame (BGR) to QImage (RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        q_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

        # Display the QImage in the label
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(
            self.display_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.display_label.setPixmap(scaled_pixmap)
        
    def create_toolbar(self):
        """Create main toolbar"""
        self.toolbar = self.addToolBar("Playback")
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        def action(icon, label, handler):
            button = QAction(QIcon.fromTheme(icon), label, self)
            button.triggered.connect(handler)
            self.toolbar.addAction(button)
            return button

        self.open_action = action("document-open", "Open file", self.open_file)
        self.camera_action = action("camera-video", "Use camera", self.use_camera)
        self.toolbar.addSeparator()
        self.play_pause_action = action("media-playback-pause", "Pause", self.toggle_play_pause)
        self.prev_frame_action = action("media-skip-backward", "Previous frame", self.prev_frame)
        self.next_frame_action = action("media-skip-forward", "Next frame", self.next_frame)
        self.toolbar.addSeparator()
        self.start_stop_action = action("media-playback-pause", "Stop detection", self.toggle_processing)
        self.screenshot_action = action("camera-photo", "Save frame", self.take_screenshot)

    def create_settings_panel(self):
        """Create settings sidebar"""
        # Create dock widget for settings panel
        self.settings_dock = QDockWidget("Settings", self)
        self.settings_dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)

        # Container for settings
        settings_container = QWidget()
        settings_layout = QVBoxLayout(settings_container)

        # Detection settings group
        detection_group = QGroupBox("Detection")
        detection_layout = QGridLayout()

        # Confidence threshold
        detection_layout.addWidget(QLabel("Confidence"), 0, 0)
        self.confidence_slider = QSlider(Qt.Orientation.Horizontal)
        self.confidence_slider.setRange(1, 99)
        self.confidence_slider.setValue(round(self.config.get_confidence_threshold() * 100))
        detection_layout.addWidget(self.confidence_slider, 0, 1)
        self.confidence_value = QLabel(f"{self.confidence_slider.value() / 100:.2f}")
        detection_layout.addWidget(self.confidence_value, 0, 2)
        self.confidence_slider.valueChanged.connect(self.on_confidence_changed)

        # IoU threshold
        detection_layout.addWidget(QLabel("IoU"), 1, 0)
        self.iou_slider = QSlider(Qt.Orientation.Horizontal)
        self.iou_slider.setRange(1, 99)
        self.iou_slider.setValue(round(self.config.get_iou_threshold() * 100))
        detection_layout.addWidget(self.iou_slider, 1, 1)
        self.iou_value = QLabel(f"{self.iou_slider.value() / 100:.2f}")
        detection_layout.addWidget(self.iou_value, 1, 2)
        self.iou_slider.valueChanged.connect(self.on_iou_changed)

        # Model selection
        detection_layout.addWidget(QLabel("Model"), 2, 0)
        self.model_combo = QComboBox()
        
        # Get available models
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

        # Set layout for detection settings group
        detection_group.setLayout(detection_layout)
        settings_layout.addWidget(detection_group)

        # Display settings group
        self.display_group = QGroupBox("Display")
        self.display_layout = QVBoxLayout()

        self.class_checkboxes = {}
        self.update_class_checkboxes()

        # Display options
        self.show_confidence = QCheckBox("Show confidence")
        display = self.config.get_visualization_config()
        self.class_colors = {name: tuple(color) for name, color in display["colors"].items()}
        self.show_confidence.setChecked(display["show_confidence"])
        self.display_layout.addWidget(self.show_confidence)

        self.enable_tracking = QCheckBox("Enable tracking")
        self.enable_tracking.setChecked(True)
        self.display_layout.addWidget(self.enable_tracking)
        self.enable_tracking.toggled.connect(self.on_tracking_toggled)

        self.show_trajectory = QCheckBox("Show trajectories")
        self.show_trajectory.setChecked(display["show_trajectory"])
        self.display_layout.addWidget(self.show_trajectory)

        # Set layout for display settings group
        self.display_group.setLayout(self.display_layout)
        settings_layout.addWidget(self.display_group)

        # Add spacer so widgets don't stretch
        settings_layout.addStretch()

        # Set settings widget in dock
        self.settings_dock.setWidget(settings_container)

        # Add dock to main window
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.settings_dock)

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

    def on_model_changed(self, model_name: str):
        """Show the active model even if loading the new selection failed."""
        previous = Path(self.config.get_model_path())
        if not self.video_thread.switch_model(model_name):
            with QSignalBlocker(self.model_combo):
                self.model_combo.setCurrentText(previous.stem)
            return
        self.config.set_model_path(self.video_thread.detector.model_path)
        self.update_class_checkboxes()
        self.statusBar().showMessage(f"Switched to model: {model_name}")

    def update_class_checkboxes(self):
        """Keep the class list above the other display options."""
        for checkbox in self.class_checkboxes.values():
            self.display_layout.removeWidget(checkbox)
            checkbox.deleteLater()
        self.class_checkboxes.clear()

        for index, name in enumerate(self.video_thread.detector.classes.values()):
            checkbox = QCheckBox(name)
            checkbox.setChecked(True)
            self.display_layout.insertWidget(index, checkbox)
            self.class_checkboxes[name] = checkbox

    def create_stats_panel(self):
        """Create statistics panel"""
        # Create dock widget for statistics
        self.stats_dock = QDockWidget("Statistics", self)
        self.stats_dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea |
                                        Qt.DockWidgetArea.LeftDockWidgetArea |
                                        Qt.DockWidgetArea.BottomDockWidgetArea)

        # Container for statistics
        stats_container = QWidget()
        stats_layout = QVBoxLayout(stats_container)

        # Statistics table for detected objects
        self.stats_table = QTableWidget(0, 2)
        self.stats_table.setHorizontalHeaderLabels(["Class", "Count"])
        self.stats_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.stats_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        stats_layout.addWidget(self.stats_table)

        # Set statistics widget in dock
        self.stats_dock.setWidget(stats_container)

        # Add dock to main window
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.stats_dock)

    def create_resource_monitor(self):
        """Create system resource monitoring panel"""
        # Create dock widget for resource monitor
        self.monitor_dock = QDockWidget("System resources", self)
        self.monitor_dock.setAllowedAreas(Qt.DockWidgetArea.TopDockWidgetArea |
                                          Qt.DockWidgetArea.BottomDockWidgetArea)

        # Container for resource monitors
        monitor_container = QWidget()
        monitor_layout = QVBoxLayout(monitor_container)

        # Create progress bars for each resource
        resource_layout = QHBoxLayout()

        # CPU Monitor
        cpu_layout = QVBoxLayout()
        self.cpu_label = QLabel("CPU: 0%")
        self.cpu_bar = QProgressBar()
        self.cpu_bar.setRange(0, 100)
        self.cpu_bar.setValue(0)
        cpu_layout.addWidget(self.cpu_label)
        cpu_layout.addWidget(self.cpu_bar)
        resource_layout.addLayout(cpu_layout)

        # RAM Monitor
        ram_layout = QVBoxLayout()
        self.ram_label = QLabel("RAM: 0%")
        self.ram_bar = QProgressBar()
        self.ram_bar.setRange(0, 100)
        self.ram_bar.setValue(0)
        ram_layout.addWidget(self.ram_label)
        ram_layout.addWidget(self.ram_bar)
        resource_layout.addLayout(ram_layout)

        # GPU Monitor (if available)
        if self.system_monitor.gpu_available:
            gpu_layout = QVBoxLayout()
            self.gpu_label = QLabel("GPU: 0%")
            self.gpu_bar = QProgressBar()
            self.gpu_bar.setRange(0, 100)
            self.gpu_bar.setValue(0)
            gpu_layout.addWidget(self.gpu_label)
            gpu_layout.addWidget(self.gpu_bar)
            resource_layout.addLayout(gpu_layout)

            # GPU Memory Monitor
            gpu_mem_layout = QVBoxLayout()
            self.gpu_mem_label = QLabel("GPU RAM: 0%")
            self.gpu_mem_bar = QProgressBar()
            self.gpu_mem_bar.setRange(0, 100)
            self.gpu_mem_bar.setValue(0)
            gpu_mem_layout.addWidget(self.gpu_mem_label)
            gpu_mem_layout.addWidget(self.gpu_mem_bar)
            resource_layout.addLayout(gpu_mem_layout)
        else:
            # If GPU is not available, display a message
            self.gpu_label = QLabel("GPU monitoring unavailable")
            resource_layout.addWidget(self.gpu_label)

        monitor_layout.addLayout(resource_layout)

        # Set resource widget in dock
        self.monitor_dock.setWidget(monitor_container)

        # Add dock to main window
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.monitor_dock)

    def update_resources(self):
        """Update resource monitors"""
        metrics = self.system_monitor.get_all_metrics()

        # Update CPU
        cpu_usage = metrics['cpu']
        self.cpu_label.setText(f"CPU: {cpu_usage:.1f}%")
        self.cpu_bar.setValue(int(cpu_usage))

        # Set color based on usage
        if cpu_usage < 50:
            self.cpu_bar.setStyleSheet("QProgressBar::chunk { background-color: green; }")
        elif cpu_usage < 80:
            self.cpu_bar.setStyleSheet("QProgressBar::chunk { background-color: orange; }")
        else:
            self.cpu_bar.setStyleSheet("QProgressBar::chunk { background-color: red; }")

        # Update RAM
        ram_usage = metrics['ram']
        self.ram_label.setText(f"RAM: {ram_usage:.1f}%")
        self.ram_bar.setValue(int(ram_usage))

        # Set color based on usage
        if ram_usage < 50:
            self.ram_bar.setStyleSheet("QProgressBar::chunk { background-color: green; }")
        elif ram_usage < 80:
            self.ram_bar.setStyleSheet("QProgressBar::chunk { background-color: orange; }")
        else:
            self.ram_bar.setStyleSheet("QProgressBar::chunk { background-color: red; }")

        # Update GPU if available
        if self.system_monitor.gpu_available:
            gpu_usage = metrics['gpu']
            self.gpu_label.setText(f"GPU: {gpu_usage:.1f}%")
            self.gpu_bar.setValue(int(gpu_usage))

            # Set color based on usage
            if gpu_usage < 50:
                self.gpu_bar.setStyleSheet("QProgressBar::chunk { background-color: green; }")
            elif gpu_usage < 80:
                self.gpu_bar.setStyleSheet("QProgressBar::chunk { background-color: orange; }")
            else:
                self.gpu_bar.setStyleSheet("QProgressBar::chunk { background-color: red; }")

            gpu_mem = metrics['gpu_memory']
            self.gpu_mem_label.setText(f"GPU RAM: {gpu_mem:.1f}%")
            self.gpu_mem_bar.setValue(int(gpu_mem))

            # Set color based on usage
            if gpu_mem < 50:
                self.gpu_mem_bar.setStyleSheet("QProgressBar::chunk { background-color: green; }")
            elif gpu_mem < 80:
                self.gpu_mem_bar.setStyleSheet("QProgressBar::chunk { background-color: orange; }")
            else:
                self.gpu_mem_bar.setStyleSheet("QProgressBar::chunk { background-color: red; }")

    def update_fps(self, fps):
        """Update FPS display"""
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def update_statistics(self):
        """Update statistics display"""
        # Clear table
        self.stats_table.setRowCount(0)

        # Add rows for each class
        for cls, count in self.class_counts.items():
            row = self.stats_table.rowCount()
            self.stats_table.insertRow(row)
            self.stats_table.setItem(row, 0, QTableWidgetItem(cls))
            self.stats_table.setItem(row, 1, QTableWidgetItem(str(count)))

    def open_file(self):
        """Open video file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open a video file",
            "",
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)"
        )

        if file_path:
            self.start_video(file_path)

    def use_camera(self):
        """Open the configured camera only after an explicit selection."""
        self.start_video(self.config.get_video_config()["source"])

    def set_playback_enabled(self, enabled):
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
        self.current_frame = None
        self.class_counts.clear()
        self.display_label.setText("Opening video…")
        self.update_fps(0)
        self.video_thread.set_source(source)
        self.play_pause_action.setText("Pause")
        self.play_pause_action.setIcon(QIcon.fromTheme("media-playback-pause"))
        self.set_playback_enabled(True)
        self.video_thread.start()
        self.statusBar().showMessage(f"Source: {source}")

    def on_thread_finished(self):
        """An earlier source can finish just before another one starts."""
        if self.video_thread.isRunning():
            return
        if self._closing:
            self.close()
            return
        self.set_playback_enabled(False)
        self.update_fps(0)
        self.statusBar().clearMessage()
        if self.current_frame is None:
            self.display_label.setText(self.IDLE_MESSAGE)

    def toggle_processing(self):
        """Toggle object detection processing"""
        self.video_thread.process_enabled = not self.video_thread.process_enabled

        play_icon = QIcon.fromTheme("media-playback-start")
        pause_icon = QIcon.fromTheme("media-playback-pause")

        if self.video_thread.process_enabled:
            self.statusBar().showMessage("Detection enabled")
            self.start_stop_action.setIcon(pause_icon)
            self.start_stop_action.setText("Stop detection")
        else:
            self.statusBar().showMessage("Detection disabled")
            self.start_stop_action.setIcon(play_icon)
            self.start_stop_action.setText("Start detection")

    def take_screenshot(self):
        """Save current frame as image"""
        if self.current_frame is None:
            return

        # Get file path from save dialog
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save frame",
            f"screenshot_{int(time.time())}.png",
            "Images (*.png *.jpg)"
        )

        if file_path:
            # Save image
            cv2.imwrite(file_path, self.current_frame)
            self.statusBar().showMessage(f"Frame saved: {file_path}")

    def show_error(self, message: str):
        """Display error message to user"""
        if not self._closing:
            QMessageBox.critical(self, "Error", message)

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
        """Toggle between play and pause states"""
        if self.video_thread.paused:
            self.video_thread.resume()
            self.play_pause_action.setIcon(QIcon.fromTheme("media-playback-pause"))
            self.play_pause_action.setText("Pause")
            self.statusBar().showMessage("Playing")
        else:
            self.video_thread.pause()
            self.play_pause_action.setIcon(QIcon.fromTheme("media-playback-start"))
            self.play_pause_action.setText("Play")
            self.statusBar().showMessage("Paused")

    def on_video_ended(self):
        """Handle video end"""
        self.video_thread.pause()
        self.play_pause_action.setIcon(QIcon.fromTheme("media-playback-start"))
        self.play_pause_action.setText("Play")
        self.statusBar().showMessage("End of video")

    def prev_frame(self):
        """Move to previous frame"""
        self.video_thread.prev_frame()

    def next_frame(self):
        """Move to next frame"""
        self.video_thread.next_frame()


def main():
    """Application entry point"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Open the desktop application.", allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml", help="YAML settings file")
    parser.add_argument("--model", type=Path, help="Override the model path in the settings file")
    args, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_args])

    # Try to set Fusion style
    app.setStyle("Fusion")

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
