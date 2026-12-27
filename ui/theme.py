"""Dark operator theme, color-blind-safe class palette, state model, and track event log."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QProxyStyle, QStyle, QStyleOption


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


RESOURCE_WARN_PERCENT = 75.0
RESOURCE_CRITICAL_PERCENT = 90.0
RESOURCE_TEXT_NORMAL = "#6E7B8B"  # Neutral steel grey for normal load and unavailable readouts.
RESOURCE_TEXT_WARN = "#D97706"
RESOURCE_TEXT_CRITICAL = "#DC2626"


def resource_bar_chunk_color(percent: float) -> str:
    """ISA-101 resource text colour: neutral grey, amber at >=75%, red at >=90%."""
    if percent >= RESOURCE_CRITICAL_PERCENT:
        return RESOURCE_TEXT_CRITICAL
    if percent >= RESOURCE_WARN_PERCENT:
        return RESOURCE_TEXT_WARN
    return RESOURCE_TEXT_NORMAL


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

/* The drop-down chevron is painted by OperatorStyle (PE_IndicatorArrowDown). */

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

/* The indicator (outlined box / checked box with check mark) is painted by
   OperatorStyle (PE_IndicatorCheckBox); stylesheet rules would hide the check mark. */
QCheckBox::indicator {
    width: 14px;
    height: 14px;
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


class OperatorStyle(QProxyStyle):
    """Fusion style that paints check boxes and combo-box arrows itself.

    Stylesheet rules for ``QCheckBox::indicator`` replace the native check mark with a
    plain filled square, and the CSS border trick for ``QComboBox::down-arrow`` renders
    as two horizontal lines. Drawing both primitives here keeps a visible check mark
    and a real chevron without shipping any image files.
    """

    BOX_BORDER = "#6B7A8F"
    BOX_BORDER_HOVER = "#9BA7B4"
    BOX_FILL = "#11151B"
    CHECKED_FILL = "#38BDF8"
    CHECK_MARK = "#0B1220"
    DISABLED = "#3A4452"
    ARROW = "#9BA7B4"

    def drawPrimitive(  # noqa: N802 - Qt override
        self,
        element: QStyle.PrimitiveElement,
        option: QStyleOption,
        painter: QPainter | None,
        widget: Any = None,
    ) -> None:
        if painter is None:
            return
        if element == QStyle.PrimitiveElement.PE_IndicatorCheckBox:
            self._draw_checkbox(option, painter)
            return
        if element == QStyle.PrimitiveElement.PE_IndicatorArrowDown:
            self._draw_chevron(option, painter)
            return
        super().drawPrimitive(element, option, painter, widget)

    def _draw_checkbox(self, option: QStyleOption, painter: QPainter) -> None:
        state = option.state
        enabled = bool(state & QStyle.StateFlag.State_Enabled)
        checked = bool(state & QStyle.StateFlag.State_On)
        partial = bool(state & QStyle.StateFlag.State_NoChange)
        hover = bool(state & QStyle.StateFlag.State_MouseOver)

        side = min(option.rect.width(), option.rect.height()) - 1.0
        box = QRectF(
            option.rect.x() + (option.rect.width() - side) / 2.0,
            option.rect.y() + (option.rect.height() - side) / 2.0,
            side,
            side,
        ).adjusted(0.5, 0.5, -0.5, -0.5)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if checked or partial:
            fill = QColor(self.CHECKED_FILL if enabled else self.DISABLED)
            painter.setPen(QPen(fill, 1.0))
            painter.setBrush(fill)
        else:
            border = self.BOX_BORDER_HOVER if hover and enabled else self.BOX_BORDER
            painter.setPen(QPen(QColor(border if enabled else self.DISABLED), 1.2))
            painter.setBrush(QColor(self.BOX_FILL))
        painter.drawRoundedRect(box, 3.0, 3.0)

        mark = QColor(self.CHECK_MARK if enabled else "#1A2029")
        pen = QPen(mark, max(1.6, side * 0.14))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        x, y, w, h = box.x(), box.y(), box.width(), box.height()
        if checked:
            path = QPainterPath(QPointF(x + w * 0.24, y + h * 0.52))
            path.lineTo(QPointF(x + w * 0.43, y + h * 0.72))
            path.lineTo(QPointF(x + w * 0.77, y + h * 0.30))
            painter.drawPath(path)
        elif partial:
            painter.drawLine(QPointF(x + w * 0.25, y + h * 0.5), QPointF(x + w * 0.75, y + h * 0.5))
        painter.restore()

    def _draw_chevron(self, option: QStyleOption, painter: QPainter) -> None:
        enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
        rect = option.rect
        cx = rect.x() + rect.width() / 2.0
        cy = rect.y() + rect.height() / 2.0
        half_w = 4.0
        half_h = 2.2

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(self.ARROW if enabled else self.DISABLED), 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath(QPointF(cx - half_w, cy - half_h))
        path.lineTo(QPointF(cx, cy + half_h))
        path.lineTo(QPointF(cx + half_w, cy - half_h))
        painter.drawPath(path)
        painter.restore()


_INSTALLED_STYLE: OperatorStyle | None = None


def install_operator_style() -> None:
    """Install :class:`OperatorStyle` on the running application (idempotent)."""
    global _INSTALLED_STYLE
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None or _INSTALLED_STYLE is not None:
        return
    _INSTALLED_STYLE = OperatorStyle("Fusion")
    app.setStyle(_INSTALLED_STYLE)


def _chevron_image_path() -> str:
    """Render the combo-box chevron to a PNG in the temp dir and return its path.

    QStyleSheetStyle paints ``QComboBox::down-arrow`` itself and never asks the proxy
    style, so the arrow has to be supplied as an image. It is generated at runtime,
    so no image file is stored in the repository.
    """
    cache_dir = Path(tempfile.gettempdir()) / "diploma-mvp-ui"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "combobox-chevron.png"
    scale = 3
    size = 12
    image = QImage(size * scale, size * scale, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(OperatorStyle.ARROW), 1.6 * scale)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    cx, cy = size * scale / 2.0, size * scale / 2.0
    half_w, half_h = 4.0 * scale, 2.2 * scale
    chevron = QPainterPath(QPointF(cx - half_w, cy - half_h))
    chevron.lineTo(QPointF(cx, cy + half_h))
    chevron.lineTo(QPointF(cx + half_w, cy - half_h))
    painter.drawPath(chevron)
    painter.end()
    image.setDevicePixelRatio(float(scale))
    image.save(str(path), "PNG")
    return path.as_posix()


def build_stylesheet() -> str:
    """Return the dark stylesheet with the runtime-generated combo-box chevron."""
    arrow = _chevron_image_path()
    return (
        DARK_STYLESHEET
        + f"""
QComboBox::down-arrow {{
    image: url("{arrow}");
    width: 12px;
    height: 12px;
}}
"""
    )
