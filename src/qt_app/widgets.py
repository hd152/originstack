"""Small shared widgets and image helpers for the Qt window."""
from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QComboBox, QFrame, QLabel, QSlider, QWidget

from src.i18n import _

_log = logging.getLogger("originstack")


def set_role(widget: QWidget, role: str, **props: str) -> QWidget:
    """Tag ``widget`` for the stylesheet (``QLabel[role="dim"]``) and return it."""
    widget.setProperty('role', role)
    for k, v in props.items():
        widget.setProperty(k, v)
    return widget


def repolish(widget: QWidget) -> None:
    """Re-apply the stylesheet after a dynamic property changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def label(text: str = '', role: str = '', wrap: bool = False) -> QLabel:
    lbl = QLabel(text)
    if role:
        set_role(lbl, role)
    if wrap:
        lbl.setWordWrap(True)
    return lbl


def qimage_from_bytes(data: bytes) -> Optional[QImage]:
    """Decode a JPEG/PNG byte string; None when it is not an image."""
    img = QImage()
    if not data or not img.loadFromData(data):
        return None
    return img.convertToFormat(QImage.Format.Format_RGB888)


class NoWheelComboBox(QComboBox):
    """A combo box that ignores the wheel unless focused: inside a scrolling form the wheel is
    meant to scroll, not to change a setting under the pointer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class ElidedLabel(QLabel):
    """One line cut with an ellipsis where the space ends (the whole text is the tooltip), so a
    long path does not set the width of the Setup column."""

    def setText(self, text: str) -> None:
        super().setText(text)
        self.setToolTip(text)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, _event):
        p = QPainter(self)
        r = self.contentsRect()
        p.drawText(r, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideMiddle, r.width()))
        p.end()


class ClickableLabel(QLabel):
    """A label that emits ``clicked`` (header links, the reset link)."""
    clicked = Signal()

    def __init__(self, text: str = '', parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class ClickableFrame(QFrame):
    """A frame that emits ``clicked`` and can be activated from the keyboard (the target cards)."""
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
        else:
            super().keyPressEvent(event)


class PixmapLabel(QWidget):
    """A picture scaled down (never up) to the width it is given, aspect kept: the target-card
    thumbnails must not set the minimum width of the Setup column."""

    def __init__(self, pixmap: QPixmap, parent=None):
        super().__init__(parent)
        self._pm = pixmap
        self.setMinimumSize(48, 30)

    def sizeHint(self) -> QSize:
        return self._pm.deviceIndependentSize().toSize()

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        size = self.sizeHint()
        return int(min(w, size.width()) * size.height() / max(1, size.width()))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        w = min(self.width(), self.sizeHint().width())
        h = int(w * self._pm.height() / max(1, self._pm.width()))
        if h > self.height():
            h = self.height()
            w = int(h * self._pm.width() / max(1, self._pm.height()))
        p.drawPixmap((self.width() - w) // 2, 0, w, h, self._pm)
        p.end()


class HSlider(QSlider):
    """Horizontal slider reporting a float in [0, 1] (the compare wipe)."""
    moved = Signal(float)

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(0, 1000)
        self.setValue(500)
        self.valueChanged.connect(lambda v: self.moved.emit(v / 1000.0))

    def fraction(self) -> float:
        return self.value() / 1000.0

    def set_fraction(self, f: float) -> None:
        self.setValue(int(round(max(0.0, min(1.0, f)) * 1000)))


def card_pixmap(example_path, key: str, size=(132, 84)) -> QPixmap:
    """Thumbnail of a target card: its example result centre-cropped and scaled, or a small
    drawing for the cards without one."""
    w, h = size
    if example_path is not None and example_path.exists():
        src = QPixmap(str(example_path))
        if not src.isNull():
            cw = int(src.width() * 0.7)
            ch = int(cw * h / w)
            crop = src.copy((src.width() - cw) // 2, (src.height() - ch) // 2, cw, ch)
            return crop.scaled(w, h, Qt.AspectRatioMode.IgnoreAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
    import random
    pm = QPixmap(w, h)
    pm.fill(QColor(6, 7, 10))
    p = QPainter(pm)
    rnd = random.Random(7)
    for _i in range(50):
        v = rnd.randrange(60, 190)
        p.setPen(QColor(v, v, v))
        p.drawPoint(rnd.randrange(w), rnd.randrange(h))
    if key == 'planet':                          # a Moon a little past half
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        r = h * 0.36
        disk = QPainterPath()
        disk.addEllipse(QRectF(w / 2 - r, h / 2 - r, 2 * r, 2 * r))
        p.fillPath(disk, QColor(205, 203, 196))
        p.setClipPath(disk)
        for x, y, s in ((-.35, -.3, .5), (.05, -.45, .4), (-.45, .15, .55), (.1, .1, .3)):
            p.setBrush(QColor(140, 139, 136, 150))
            p.drawEllipse(QRectF(w / 2 + (x - s / 2) * r, h / 2 + (y - s / 2) * r, s * r, s * r))
        shade = QPainterPath()
        shade.addRect(QRectF(0, 0, w, h))
        lit = QPainterPath()
        lit.addEllipse(QRectF(w / 2 - 1.45 * r, h / 2 - 1.15 * r, 2.1 * r, 2.3 * r))
        p.fillPath(shade.subtracted(lit), QColor(12, 13, 17, 235))
        p.setClipping(False)
    elif key == 'cluster':
        p.setPen(Qt.PenStyle.NoPen)
        for r, a in ((16, 20), (9, 40), (4, 70)):
            p.setBrush(QColor(255, 240, 210, a))
            p.drawEllipse(QRectF(w / 2 - r, h / 2 - r, 2 * r, 2 * r))
        for _i in range(260):
            x, y = rnd.gauss(w / 2, w / 9), rnd.gauss(h / 2, h / 7)
            v = rnd.randrange(150, 255)
            p.setPen(QColor(v, v, int(v * 0.9)))
            p.drawPoint(int(x), int(y))
    else:
        p.setPen(QColor(232, 230, 223))
        p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, 'AUTO')
    p.end()
    return pm


def science_pixmap(key: str, size=(132, 60)) -> QPixmap:
    """A small drawing of what a Science card measures. Drawn at twice the size, so the thin
    lines stay sharp on a scaled display. Lower than a target card's picture: Science has more
    to show below its cards."""
    import math
    import random
    w, h = size
    pm = QPixmap(w * 2, h * 2)
    pm.setDevicePixelRatio(2.0)
    pm.fill(QColor(6, 7, 10))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    accent, cool, dim = QColor(255, 107, 61), QColor(80, 210, 215), QColor(110, 116, 130)
    white = QColor(240, 238, 230)

    def dot(x, y, r, color=white):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawEllipse(QRectF(x - r, y - r, 2 * r, 2 * r))

    def star(x, y, r):
        dot(x, y, r * 2.2, QColor(190, 205, 255, 45))
        dot(x, y, r)

    def ring(x, y, r, color, style=Qt.PenStyle.SolidLine):
        p.setPen(QPen(color, 1.2, style))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QRectF(x - r, y - r, 2 * r, 2 * r))

    def field(n, x0, x1, seed=3):
        rnd = random.Random(seed)
        for _i in range(n):
            v = rnd.randrange(70, 170)
            dot(rnd.uniform(x0, x1), rnd.uniform(3, h - 3), rnd.uniform(0.4, 0.9), QColor(v, v, v))

    font = p.font()
    font.setPixelSize(9)
    p.setFont(font)
    if key == 'brightness':                  # stars in their apertures, with magnitudes
        field(30, 2, w - 2)
        for x, y, r, mag in ((24, 21, 3.4, '8.2'), (66, 39, 2.4, '10.6'), (104, 19, 1.6, '12.9')):
            star(x, y, r)
            ring(x, y, 8, accent)
            p.setPen(white)
            p.drawText(QRectF(x - 16, y + 9, 32, 11), Qt.AlignmentFlag.AlignCenter, mag)
    elif key == 'lightcurve':                # brightness against time, with a dip
        p.setPen(QPen(dim, 1))
        p.drawLine(12, 6, 12, h - 8)
        p.drawLine(12, h - 8, w - 8, h - 8)
        rnd = random.Random(5)
        for i in range(34):
            t = i / 33
            y = 17 + 22 * math.exp(-((t - 0.55) / 0.13) ** 4)
            dot(18 + t * (w - 32), y + rnd.gauss(0, 1.1), 1.4, accent)
    elif key == 'movers':                    # one object at even steps against fixed stars
        field(34, 2, w - 2, seed=11)
        star(30, 14, 1.8)
        star(98, 47, 2.2)
        for i in range(6):
            dot(26 + i * 16, 46 - i * 6, 1.8, QColor(255, 107, 61, 90 + 33 * i))
        ring(106, 16, 7, accent)
    elif key == 'changes':                   # the same stars before and after, one of them new
        half = w / 2
        for x0 in (0, half):
            for x, y, r in ((14, 15, 1.8), (50, 44, 2.2), (22, 47, 1.3), (54, 12, 1.1)):
                star(x0 + x, y, r)
        ring(36, 29, 7, dim, Qt.PenStyle.DotLine)
        star(half + 36, 29, 2.6)
        ring(half + 36, 29, 7, accent)
        p.setPen(QPen(dim, 1))
        p.drawLine(int(half), 6, int(half), h - 6)
    elif key == 'comet':                     # a coma with its tail, inside its apertures
        field(26, 2, w - 2, seed=9)
        for i in range(26):
            dot(52 + 2.6 * i, 36 - 0.9 * i, 5.5 - 0.12 * i, QColor(80, 210, 215, 34 - i))
        for r, a in ((9, 40), (6, 70), (3.4, 130)):
            dot(48, 37, r, QColor(150, 235, 225, a))
        dot(48, 37, 1.6)
        ring(48, 37, 8, accent)
        ring(48, 37, 14, accent, Qt.PenStyle.DotLine)
    elif key == 'double':                    # a pair, its separation and its angle from north
        field(24, 2, w - 2, seed=7)
        ax, ay, bx, by = 54.0, 41.0, 84.0, 23.0
        p.setPen(QPen(dim, 1, Qt.PenStyle.DashLine))
        p.drawLine(int(ax), int(ay), int(ax), 8)
        p.setPen(QPen(cool, 1.2))
        p.drawArc(QRectF(ax - 15, ay - 15, 30, 30), 31 * 16, 59 * 16)
        p.setPen(QPen(accent, 1.2))
        p.drawLine(int(ax), int(ay), int(bx), int(by))
        star(ax, ay, 4.2)
        star(bx, by, 2.6)
    p.end()
    return pm


class BackgroundJob:
    """For a dialog that runs one job on a thread. The dialog sets ``_thread`` (None when idle),
    ``_cancel`` (an Event), ``message`` and ``bar``, and has ``_sync`` to enable its buttons."""

    @staticmethod
    def _emit(signal, *values) -> None:
        """Emit from the job's thread."""
        try:
            signal.emit(*values)
        except RuntimeError:                            # the window is gone
            _log.debug("window closed before the result", exc_info=True)

    def stop(self, wait: float = 0.0) -> None:
        """Cancel; what is being measured is finished first."""
        thread = self._thread
        if thread is None:
            return
        self._cancel.set()
        self.message.setText(_('Cancelling…'))
        self._sync()
        if wait > 0:
            thread.join(wait)

    def _show_step(self, n: int, total: int, text: str) -> None:
        if self._cancel.is_set():
            return
        self.bar.setRange(0, total)
        self.bar.setValue(n)
        self.message.setText(text)
