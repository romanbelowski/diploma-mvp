"""
Basic prototype of user interface for aerial imagery object detection system using PyQt6

Components:
- Video display window
- Control panel for video source selection
- Detection parameter settings
- Statistics display
- Control buttons
"""

import sys
import os
import cv2
import numpy as np
import time
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
                            QPushButton, QVBoxLayout, QHBoxLayout, QGridLayout,
                            QFileDialog, QComboBox, QSlider, QGroupBox,
                            QCheckBox, QSpinBox, QDoubleSpinBox, QTabWidget,
                            QTableWidget, QTableWidgetItem, QHeaderView, QStatusBar,
                            QDockWidget, QMessageBox, QProgressBar)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread, QSize
from PyQt6.QtGui import QImage, QPixmap, QIcon, QFont, QAction
from PyQt6.QtWidgets import QProgressBar, QHBoxLayout, QVBoxLayout, QLabel, QWidget
from PyQt6.QtCore import QTimer
from src.modules.system_monitor import SystemMonitor

# Instead of real system, we use stubs for interface demonstration
# In the full version, these classes will be replaced with actual implementations
class DummyDetector:
    """Stub for object detection system"""
    def __init__(self):
        # Updated classes according to requirements
        self.classes = ["Танк", "БТР/БМП", "Авто", "Людина"]

    def detect(self, frame):
        """Simulate object detection"""
        if frame is None:
            return []

        # Simulate random detections for demonstration
        detections = []
        h, w = frame.shape[:2]

        for _ in range(np.random.randint(0, 5)):
            x1 = np.random.randint(0, w - 100)
            y1 = np.random.randint(0, h - 100)
            x2 = x1 + np.random.randint(50, 100)
            y2 = y1 + np.random.randint(50, 100)

            cls_id = np.random.randint(0, len(self.classes))
            confidence = np.random.uniform(0.3, 0.95)

            detections.append({
                'bbox': (x1, y1, x2, y2),
                'class_id': cls_id,
                'class_name': self.classes[cls_id],
                'confidence': confidence
            })

        return detections

class VideoThread(QThread):
    """Thread for video processing"""
    update_frame = pyqtSignal(np.ndarray, list)
    update_fps = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.running = False
        self.source = 0  # Default - camera
        self.detector = DummyDetector()
        self.fps = 0
        self.process_enabled = True

    def set_source(self, source):
        """Set video source"""
        self.source = source

    def stop(self):
        """Stop the thread"""
        self.running = False
        self.wait()

    def run(self):
        """Main video processing loop"""
        # Try to convert source to number (for camera index)
        try:
            source = int(self.source)
        except ValueError:
            source = self.source

        # Open video stream
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return

        self.running = True
        frames_count = 0
        start_time = cv2.getTickCount()

        while self.running:
            ret, frame = cap.read()
            if not ret:
                # For files: return to the beginning
                if isinstance(self.source, str) and os.path.isfile(self.source):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            # Object detection (if enabled)
            detections = []
            if self.process_enabled:
                detections = self.detector.detect(frame)

            # Calculate FPS
            frames_count += 1
            if frames_count >= 10:
                end_time = cv2.getTickCount()
                elapsed_time = (end_time - start_time) / cv2.getTickFrequency()
                self.fps = frames_count / elapsed_time
                self.update_fps.emit(self.fps)
                frames_count = 0
                start_time = cv2.getTickCount()

            # Update UI
            self.update_frame.emit(frame, detections)

            # Small delay to reduce CPU load
            self.msleep(15)

        cap.release()

class MainWindow(QMainWindow):
    """Main application window"""
    def __init__(self):
        super().__init__()

        # Window setup
        self.setWindowTitle("Система виявлення об'єктів на аерофотознімках")
        self.setMinimumSize(1000, 700)

        # Initialize variables
        self.video_thread = VideoThread()
        self.video_thread.update_frame.connect(self.update_frame)
        self.video_thread.update_fps.connect(self.update_fps)
        self.current_frame = None
        self.class_counts = {}

        # Create UI
        self.init_ui()

        # Start default video source (webcam)
        self.start_video()

    def init_ui(self):
        """Initialize user interface"""
        # Create central widget
        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)

        # Main layout
        main_layout = QVBoxLayout(self.central_widget)

        # Video display area
        self.display_label = QLabel()
        self.display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.display_label.setStyleSheet("background-color: black;")
        self.display_label.setMinimumSize(640, 480)

        # Create toolbar
        self.create_toolbar()

        # Create settings sidebar
        self.create_settings_panel()

        # Create statistics panel
        self.create_stats_panel()

        # Status bar
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)

        # FPS counter and progress bar in status bar
        self.fps_label = QLabel("FPS: 0")
        self.statusBar.addPermanentWidget(self.fps_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(150)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.statusBar.addPermanentWidget(self.progress_bar)

        # Add elements to main layout
        main_layout.addWidget(self.display_label)

        # Timer for statistics update
        self.stats_timer = QTimer(self)
        self.stats_timer.timeout.connect(self.update_statistics)
        self.stats_timer.start(1000)  # Update every second

    def create_toolbar(self):
        """Create main toolbar"""
        self.toolbar = self.addToolBar("Головна панель інструментів")

        # Open file button
        open_icon = QIcon.fromTheme("document-open") or QIcon()
        self.open_action = QAction(open_icon, "Відкрити файл", self)
        self.open_action.triggered.connect(self.open_file)
        self.toolbar.addAction(self.open_action)

        # Use camera button
        camera_icon = QIcon.fromTheme("camera-video") or QIcon()
        self.camera_action = QAction(camera_icon, "Використати камеру", self)
        self.camera_action.triggered.connect(self.use_camera)
        self.toolbar.addAction(self.camera_action)

        self.toolbar.addSeparator()

        # Start/Stop button
        play_icon = QIcon.fromTheme("media-playback-start") or QIcon()
        self.start_stop_action = QAction(play_icon, "Старт/Стоп", self)
        self.start_stop_action.triggered.connect(self.toggle_processing)
        self.toolbar.addAction(self.start_stop_action)

        # Screenshot button
        photo_icon = QIcon.fromTheme("camera-photo") or QIcon()
        self.screenshot_action = QAction(photo_icon, "Знімок екрана", self)
        self.screenshot_action.triggered.connect(self.take_screenshot)
        self.toolbar.addAction(self.screenshot_action)

    def create_settings_panel(self):
        """Create settings sidebar"""
        # Create dock widget for settings panel
        self.settings_dock = QDockWidget("Налаштування", self)
        self.settings_dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)

        # Container for settings
        settings_container = QWidget()
        settings_layout = QVBoxLayout(settings_container)

        # Detection settings group
        detection_group = QGroupBox("Параметри виявлення")
        detection_layout = QGridLayout()

        # Confidence threshold
        detection_layout.addWidget(QLabel("Поріг впевненості:"), 0, 0)
        self.confidence_slider = QSlider(Qt.Orientation.Horizontal)
        self.confidence_slider.setRange(1, 99)
        self.confidence_slider.setValue(25)
        detection_layout.addWidget(self.confidence_slider, 0, 1)
        self.confidence_value = QLabel("0.25")
        detection_layout.addWidget(self.confidence_value, 0, 2)
        self.confidence_slider.valueChanged.connect(
            lambda v: self.confidence_value.setText(f"{v/100:.2f}")
        )

        # IoU threshold
        detection_layout.addWidget(QLabel("Поріг IoU:"), 1, 0)
        self.iou_slider = QSlider(Qt.Orientation.Horizontal)
        self.iou_slider.setRange(1, 99)
        self.iou_slider.setValue(45)
        detection_layout.addWidget(self.iou_slider, 1, 1)
        self.iou_value = QLabel("0.45")
        detection_layout.addWidget(self.iou_value, 1, 2)
        self.iou_slider.valueChanged.connect(
            lambda v: self.iou_value.setText(f"{v/100:.2f}")
        )

        # Model selection
        detection_layout.addWidget(QLabel("Модель:"), 2, 0)
        self.model_combo = QComboBox()
        self.model_combo.addItems(["YOLOv8n", "YOLOv8s", "YOLOv8m", "YOLOv8l", "YOLOv8x"])
        self.model_combo.setCurrentIndex(1)  # YOLOv8s by default
        detection_layout.addWidget(self.model_combo, 2, 1, 1, 2)

        # Set layout for detection settings group
        detection_group.setLayout(detection_layout)
        settings_layout.addWidget(detection_group)

        # Display settings group
        display_group = QGroupBox("Налаштування відображення")
        display_layout = QVBoxLayout()

        # Checkboxes for object classes - updated to match new classes
        self.class_checkboxes = {}
        classes = ["Танк", "БТР/БМП", "Авто", "Людина"]

        for cls in classes:
            checkbox = QCheckBox(cls)
            checkbox.setChecked(True)
            display_layout.addWidget(checkbox)
            self.class_checkboxes[cls] = checkbox

        # Display options
        self.show_confidence = QCheckBox("Показувати впевненість")
        self.show_confidence.setChecked(True)
        display_layout.addWidget(self.show_confidence)

        self.show_trajectory = QCheckBox("Показувати траєкторії")
        self.show_trajectory.setChecked(True)
        display_layout.addWidget(self.show_trajectory)

        # Set layout for display settings group
        display_group.setLayout(display_layout)
        settings_layout.addWidget(display_group)

        # Add spacer so widgets don't stretch
        settings_layout.addStretch()

        # Set settings widget in dock
        self.settings_dock.setWidget(settings_container)

        # Add dock to main window
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.settings_dock)

    def create_stats_panel(self):
        """Create statistics panel"""
        # Create dock widget for statistics
        self.stats_dock = QDockWidget("Статистика", self)
        self.stats_dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea |
                                       Qt.DockWidgetArea.LeftDockWidgetArea |
                                       Qt.DockWidgetArea.BottomDockWidgetArea)

        # Container for statistics
        stats_container = QWidget()
        stats_layout = QVBoxLayout(stats_container)

        # Statistics table for detected objects
        self.stats_table = QTableWidget(0, 2)
        self.stats_table.setHorizontalHeaderLabels(["Клас", "Кількість"])
        self.stats_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.stats_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        stats_layout.addWidget(self.stats_table)

        # Set statistics widget in dock
        self.stats_dock.setWidget(stats_container)

        # Add dock to main window
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.stats_dock)

    def open_file(self):
        """Open video file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Відкрити відеофайл",
            "",
            "Відеофайли (*.mp4 *.avi *.mov *.mkv);;Всі файли (*)"
        )

        if file_path:
            self.video_thread.stop()
            self.video_thread.set_source(file_path)
            self.start_video()
            self.statusBar.showMessage(f"Відкрито файл: {file_path}")

    def use_camera(self):
        """Use camera as video source"""
        self.video_thread.stop()
        self.video_thread.set_source(0)  # Camera index
        self.start_video()
        self.statusBar.showMessage("Використовується камера")

    def start_video(self):
        """Start video processing"""
        if not self.video_thread.isRunning():
            self.video_thread.start()
            self.statusBar.showMessage("Обробка відео запущена")

    def update_frame(self, frame, detections):
        """Update displayed frame with detections"""
        if frame is None:
            return

        # Store current frame and update class counts
        self.current_frame = frame.copy()

        # Reset class counts
        for cls in self.class_checkboxes.keys():
            self.class_counts[cls] = 0

        # Draw detections on frame
        for det in detections:
            # Check if this class is enabled
            cls_name = det['class_name']
            if cls_name in self.class_checkboxes and self.class_checkboxes[cls_name].isChecked():
                # Update count
                if cls_name in self.class_counts:
                    self.class_counts[cls_name] += 1
                else:
                    self.class_counts[cls_name] = 1

                # Draw bounding box
                x1, y1, x2, y2 = det['bbox']
                confidence = det['confidence']

                # Different color for each class - updated for new classes
                colors = {
                    "Танк": (0, 0, 255),      # Red
                    "БТР/БМП": (255, 0, 0),   # Blue
                    "Авто": (0, 255, 255),    # Yellow
                    "Людина": (0, 255, 0),    # Green
                }
                color = colors.get(cls_name, (255, 255, 255))  # Default: white

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Add label with class name and confidence
                label = cls_name
                if self.show_confidence.isChecked():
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
        # In PyQt6, we should use a different approach for scaling
        scaled_pixmap = pixmap.scaled(
            self.display_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.display_label.setPixmap(scaled_pixmap)

    def update_fps(self, fps):
        """Update FPS display"""
        self.fps_label.setText(f"FPS: {fps:.1f}")

        # Update progress bar to show system load (just for visualization)
        # In a real system, this would monitor actual resource usage
        simulated_load = min(100, int(30 + 70 * (1 - min(fps / 30, 1))))
        self.progress_bar.setValue(simulated_load)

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

    def toggle_processing(self):
        """Toggle object detection processing"""
        self.video_thread.process_enabled = not self.video_thread.process_enabled

        play_icon = QIcon.fromTheme("media-playback-start") or QIcon()
        pause_icon = QIcon.fromTheme("media-playback-pause") or QIcon()

        if self.video_thread.process_enabled:
            self.statusBar.showMessage("Обробку увімкнено")
            self.start_stop_action.setIcon(pause_icon)
        else:
            self.statusBar.showMessage("Обробку вимкнено")
            self.start_stop_action.setIcon(play_icon)

    def take_screenshot(self):
        """Save current frame as image"""
        if self.current_frame is None:
            return

        # Get file path from save dialog
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Зберегти знімок екрана",
            f"screenshot_{int(time.time())}.png",
            "Зображення (*.png *.jpg)"
        )

        if file_path:
            # Save image
            cv2.imwrite(file_path, self.current_frame)
            self.statusBar.showMessage(f"Знімок збережено: {file_path}")

    def closeEvent(self, event):
        """Handle window close event"""
        # Stop video thread
        self.video_thread.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)

    # Try to set Fusion style
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())  # Note: in PyQt6, exec() doesn't need parentheses