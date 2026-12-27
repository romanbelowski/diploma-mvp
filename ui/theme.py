"""Dark operator theme, color-blind-safe class palette, state model, and track event log."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class AppState(StrEnum):
    """Explicit operator console states (MIL-STD-1472H / ISA-101)."""

    IDLE = "NO SOURCE"
    LOADING = "LOADING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    ERROR = "ERROR"


# Pill styles: (background, border, text) — neutral for normal/idle, semantic for active/error.
STATE_STYLES: dict[AppState, tuple[str, str, str]] = {
    AppState.IDLE: ("#1E242D", "#364152", "#9BA7B4"),
    AppState.LOADING: ("#2D2312", "#B45309", "#FBBF24"),
    AppState.RUNNING: ("#122833", "#0284C7", "#7DD3FC"),
    AppState.PAUSED: ("#2A2518", "#A16207", "#FDE047"),
    AppState.ERROR: ("#33161A", "#DC2626", "#FCA5A5"),
}

# Color-blind-safe (deuteranopia/protanopia/tritanopia) categorical palette in OpenCV BGR order.
DEFAULT_CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "tank": (50, 85, 230),  # Vermilion (#E65532)
    "ifv": (248, 189, 56),  # Sky blue (#38BDF8)
    "car": (66, 194, 245),  # Amber gold (#F5C242)
    "person": (252, 132, 192),  # Orchid violet (#C084FC)
}

FALLBACK_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (180, 212, 45),  # Teal (#2DD4B4)
    (128, 148, 251),  # Salmon (#FB9480)
    (250, 165, 96),  # Periwinkle (#60A5FA)
    (138, 224, 163),  # Sage (#A3E08A)
)


def bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    """Convert an OpenCV BGR tuple to a CSS hex color string."""
    b, g, r = (max(0, min(255, int(c))) for c in bgr)
    return f"#{r:02X}{g:02X}{b:02X}"


def get_class_color(
    class_name: str,
    configured_colors: dict[str, tuple[int, int, int]] | None = None,
) -> tuple[int, int, int]:
    """Return a consistent BGR color for a class name."""
    if configured_colors and class_name in configured_colors:
        raw = configured_colors[class_name]
        return (int(raw[0]), int(raw[1]), int(raw[2]))
    if class_name in DEFAULT_CLASS_COLORS_BGR:
        return DEFAULT_CLASS_COLORS_BGR[class_name]
    index = sum(ord(ch) for ch in class_name) % len(FALLBACK_PALETTE_BGR)
    return FALLBACK_PALETTE_BGR[index]


def resource_bar_chunk_color(percent: float) -> str:
    """ISA-101 resource color: neutral steel for normal, amber/red only for abnormal load."""
    if percent >= 90.0:
        return "#DC2626"
    if percent >= 75.0:
        return "#D97706"
    return "#6E7B8B"


def format_frame_time(frame_index: int, fps: float) -> str:
    """Format a frame index and nominal FPS as MM:SS."""
    if frame_index <= 0 or fps <= 0:
        return "00:00"
    total_seconds = int(frame_index / fps)
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


@dataclass(frozen=True)
class TrackEvent:
    """Timestamped first-seen record for a tracked object."""

    timestamp: str
    track_id: int
    class_name: str
    confidence: float | None
    frame_index: int

    def format_line(self) -> str:
        conf_part = f" {self.confidence:.2f}" if self.confidence is not None else ""
        return (
            f"{self.timestamp}  #{self.track_id} {self.class_name}{conf_part}  f{self.frame_index}"
        )


class TrackEventLog:
    """Tracks unique IDs per class and records first-seen track events."""

    def __init__(self, max_events: int = 200) -> None:
        self.max_events = max(1, int(max_events))
        self._seen_ids: set[int] = set()
        self._unique_by_class: dict[str, set[int]] = {}
        self._events: list[TrackEvent] = []

    def clear(self) -> None:
        self._seen_ids.clear()
        self._unique_by_class.clear()
        self._events.clear()

    @property
    def events(self) -> list[TrackEvent]:
        return list(self._events)

    def unique_counts(self) -> dict[str, int]:
        return {cls: len(ids) for cls, ids in self._unique_by_class.items()}

    def record(
        self,
        detections: list[dict[str, Any]],
        frame_index: int,
        timestamp: str | None = None,
    ) -> list[TrackEvent]:
        """Record any newly seen track IDs and return the newly created events."""
        stamp = timestamp or datetime.now().strftime("%H:%M:%S")
        added: list[TrackEvent] = []
        for det in detections:
            track_id = det.get("id")
            if track_id is None:
                continue
            tid = int(track_id)
            cls_name = str(det.get("class_name", "unknown"))
            self._unique_by_class.setdefault(cls_name, set()).add(tid)
            if tid in self._seen_ids:
                continue
            self._seen_ids.add(tid)
            raw_conf = det.get("confidence")
            conf = float(raw_conf) if raw_conf is not None else None
            event = TrackEvent(
                timestamp=stamp,
                track_id=tid,
                class_name=cls_name,
                confidence=conf,
                frame_index=int(frame_index),
            )
            self._events.append(event)
            added.append(event)

        if len(self._events) > self.max_events:
            del self._events[: len(self._events) - self.max_events]
        return added


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0F1115;
    color: #E6EDF3;
    font-family: "Inter", "DejaVu Sans", "Segoe UI", sans-serif;
    font-size: 12px;
}

QToolBar {
    background-color: #14181F;
    border: none;
    border-bottom: 1px solid #252C37;
    spacing: 4px;
    padding: 4px 8px;
}

QToolBar::separator {
    background-color: #2A3240;
    width: 1px;
    margin: 4px 6px;
}

QToolButton {
    background-color: transparent;
    color: #E6EDF3;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 5px 9px;
    font-weight: 500;
}

QToolButton:hover {
    background-color: #1F2630;
    border-color: #323C4B;
}

QToolButton:pressed, QToolButton:checked {
    background-color: #263140;
    border-color: #46556B;
}

QToolButton:disabled {
    color: #5C6776;
}

QDockWidget {
    color: #9BA7B4;
    font-weight: 600;
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}

QDockWidget::title {
    background-color: #14181F;
    border-bottom: 1px solid #252C37;
    border-left: 1px solid #252C37;
    padding: 6px 10px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    font-size: 11px;
    color: #9BA7B4;
}

QScrollArea {
    background-color: #14181F;
    border: none;
    border-left: 1px solid #252C37;
}

QWidget#sidebarContainer {
    background-color: #14181F;
}

QGroupBox {
    background-color: #181D25;
    border: 1px solid #252C37;
    border-radius: 5px;
    margin-top: 10px;
    padding: 8px 8px 6px 8px;
    font-size: 10px;
    font-weight: 600;
    color: #9BA7B4;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    color: #9BA7B4;
    letter-spacing: 0.5px;
}

QLabel {
    background-color: transparent;
    color: #D5DEE8;
}

QLabel#monoValue {
    font-family: "JetBrains Mono", "DejaVu Sans Mono", "Consolas", monospace;
    color: #E6EDF3;
    font-size: 11px;
}

QLabel#videoDisplay {
    background-color: #090B0E;
    color: #9BA7B4;
    border: 1px solid #222934;
    border-radius: 4px;
    font-size: 13px;
    padding: 12px;
}

QFrame#errorBanner {
    background-color: #2D1519;
    border: 1px solid #B91C1C;
    border-radius: 4px;
}

QLabel#errorBannerText {
    color: #FECACA;
    font-weight: 500;
}

QPushButton {
    background-color: #1E242D;
    color: #E6EDF3;
    border: 1px solid #323C4B;
    border-radius: 4px;
    padding: 3px 8px;
    font-size: 11px;
}

QPushButton:hover {
    background-color: #28313E;
    border-color: #475569;
}

QPushButton:pressed {
    background-color: #1A2029;
}

QComboBox {
    background-color: #11151B;
    color: #E6EDF3;
    border: 1px solid #2D3644;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 20px;
}

QComboBox:hover {
    border-color: #46556B;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border-left: 1px solid #252C37;
}

QComboBox::down-arrow {
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #9BA7B4;
}

QComboBox QAbstractItemView {
    background-color: #181D25;
    color: #E6EDF3;
    border: 1px solid #323C4B;
    selection-background-color: #263140;
}

QSlider::groove:horizontal {
    background: #252C37;
    height: 4px;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #6E7B8B;
    height: 4px;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #D5DEE8;
    border: 1px solid #0F1115;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}

QSlider::handle:horizontal:hover {
    background: #FFFFFF;
}

QCheckBox {
    spacing: 6px;
    color: #D5DEE8;
    padding: 1px 0;
}

QCheckBox:disabled {
    color: #5C6776;
}

QCheckBox::indicator {
    width: 13px;
    height: 13px;
    border-radius: 3px;
    border: 1px solid #46556B;
    background-color: #11151B;
}

QCheckBox::indicator:checked {
    background-color: #38BDF8;
    border: 2px solid #0F172A;
}

QTableWidget {
    background-color: #11151B;
    alternate-background-color: #151A22;
    color: #E6EDF3;
    border: 1px solid #252C37;
    border-radius: 4px;
    gridline-color: #1F2630;
    font-size: 11px;
}

QHeaderView::section {
    background-color: #181D25;
    color: #9BA7B4;
    border: none;
    border-bottom: 1px solid #252C37;
    padding: 4px 6px;
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
}

QListWidget#eventLog {
    background-color: #11151B;
    color: #C7D2DF;
    border: 1px solid #252C37;
    border-radius: 4px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", "Consolas", monospace;
    font-size: 10px;
    padding: 2px;
}

QListWidget#eventLog::item {
    padding: 2px 4px;
    border-bottom: 1px solid #181E27;
}

QProgressBar {
    background-color: #11151B;
    border: 1px solid #252C37;
    border-radius: 3px;
    height: 7px;
    text-align: center;
    color: transparent;
}

QProgressBar::chunk {
    background-color: #6E7B8B;
    border-radius: 2px;
}

QStatusBar {
    background-color: #14181F;
    color: #9BA7B4;
    border-top: 1px solid #252C37;
    font-size: 11px;
}

QStatusBar::item {
    border: none;
}

QLabel#statusSegment {
    font-family: "JetBrains Mono", "DejaVu Sans Mono", "Consolas", monospace;
    color: #C7D2DF;
    font-size: 11px;
    padding: 1px 7px;
    border-left: 1px solid #252C37;
}

QScrollBar:vertical {
    background: #14181F;
    width: 8px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background: #2D3644;
    min-height: 24px;
    border-radius: 4px;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""
