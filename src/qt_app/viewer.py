"""The image viewer: smooth zoom and pan (wheel, pinch), 1:1, a draggable before/after wipe, a
minimap while zoomed in, a pixel inspector, and a histogram."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.i18n import N_, _
from src.qt_app import theme
from src.qt_app.widgets import qimage_from_bytes, set_role

_MINIMAP_W = 150
_WIPE_GRAB = 8

# --field-check findings: kind -> (colour, dashed ring, ring radius in screen px, legend text)
MARKER_STYLES = {
    'new': ((255, 70, 70), False, 15, N_('possible new source')),
    'uncatalogued': ((255, 190, 40), False, 12, N_('in no catalogue')),
    'known_transient': ((255, 120, 200), False, 12, N_('known transient')),
    'brighter': ((60, 220, 255), False, 11, N_('brighter than Gaia')),
    'fainter': ((190, 140, 255), False, 11, N_('fainter than Gaia')),
    'mover': ((80, 230, 120), False, 13, N_('moving object')),
    'asteroid': ((80, 230, 120), True, 10, N_('known asteroid (predicted)')),
}


def image_to_array(img: QImage) -> np.ndarray:
    """(h, w, 3) uint8 view of an RGB888 image (copied, so the QImage may go away)."""
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    buf = np.frombuffer(img.constBits(), dtype=np.uint8, count=bpl * h).reshape(h, bpl)
    return buf[:, :w * 3].reshape(h, w, 3).copy()


def histogram_bins(arr: np.ndarray, bins: int = 64) -> np.ndarray:
    """Per-channel counts, (3, bins), of an 8-bit picture (stride-sampled to ~250 px)."""
    step = max(1, max(arr.shape[0], arr.shape[1]) // 250)
    a = arr[::step, ::step, :3]
    return np.stack([np.histogram(a[..., c], bins=bins, range=(0, 256))[0] for c in range(3)])


class ImageView(QGraphicsView):
    """Zoom with the wheel or a pinch (about the pointer), pan by dragging, an optional wipe
    between two images (left of the line shows A, right shows B; drag the line), a minimap of
    where the view sits once zoomed in, and a pixel read-out under the pointer."""

    zoom_changed = Signal(float)         # percent of the fit scale
    view_changed = Signal()
    wipe_dragged = Signal(float)         # the wipe line was dragged on the picture (0..1)
    hover_pixel = Signal(int, int, object)   # x, y, (r, g, b); x < 0 outside the picture
    key_hold = Signal(str, bool)         # a hold-key (B) went down / up
    detail_wanted = Signal()             # zoomed past the pixels shown: a larger copy would help

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item: Optional[QGraphicsPixmapItem] = None
        self._part: Optional[QGraphicsPixmapItem] = None      # a full-size piece over a reduced copy
        self._overlay: Optional[QGraphicsPixmapItem] = None   # a transparent layer over the picture
        self._overlay_size = (0, 0)      # the real image size the layer was made for
        self._overlay_wanted = False
        self._markers: list = []         # field-check findings (scene items)
        self._markers_size = (0, 0)
        self._markers_wanted = False
        self._pick: Optional[QGraphicsEllipseItem] = None     # the star chosen in Measurements
        self._pick_size = (0, 0)
        self._pix_b: Optional[QPixmap] = None
        self._qimg: Optional[QImage] = None
        self._logical = (0, 0)           # the real image's size; the scene is measured in its pixels
        self._thumb: Optional[QPixmap] = None
        self.compare_on = False
        self.wipe_frac = 0.5
        self.inspect = False
        self.show_minimap = True
        self.empty_hint = ''
        self.hint_covered = False
        self._fit_scale = 1.0
        self._fitted = True
        self._wipe_drag = False
        self._map_drag = False
        self.setBackgroundBrush(QColor(theme.WELL))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.viewport().grabGesture(Qt.GestureType.PinchGesture)
        self.grabGesture(Qt.GestureType.PinchGesture)
        self.setAccessibleName(_('Picture'))

    # ── images ──────────────────────────────────────────────────────────

    def has_image(self) -> bool:
        return self._item is not None

    def image_size(self):
        """The real image's size in pixels (the picture shown may be a reduced copy of it)."""
        return self._logical

    def item_scale(self) -> float:
        """Scene units (real-image pixels) per pixel of the picture shown: 1 for the full-size
        picture, more for a reduced copy."""
        return 1.0 if self._item is None else float(self._item.scale())

    def set_image(self, img: QImage, logical_size=None) -> None:
        """Show ``img`` as a picture of ``logical_size`` real pixels (default: its own size).
        A reduced copy and the full-size picture of the same image are interchangeable: the
        zoom and position stay. A different image size refits."""
        self.set_part(None)
        pm = QPixmap.fromImage(img)
        logical = tuple(logical_size) if logical_size else (pm.width(), pm.height())
        refit = self._item is None or logical != self._logical
        self._qimg = img
        self._logical = logical
        self._thumb = pm.scaledToWidth(_MINIMAP_W, Qt.TransformationMode.SmoothTransformation)
        if self._item is None:
            self._item = self._scene.addPixmap(pm)
        else:
            self._item.setPixmap(pm)
        self._item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._item.setScale(logical[0] / max(1, pm.width()))
        self._scene.setSceneRect(QRectF(0, 0, logical[0], logical[1]))
        self._place_overlay()
        self._place_markers()
        self._place_pick()
        if refit:
            self.fit()
        else:
            self.viewport().update()
            self._check_detail()

    def set_part(self, img: Optional[QImage], x: int = 0, y: int = 0) -> None:
        """Lay ``img``, a piece of the picture at full size, over the reduced copy with its corner
        at real pixel (x, y): what a slider being moved shows where the view is zoomed in. The
        next ``set_image`` takes it away."""
        if self._part is not None:
            self._scene.removeItem(self._part)
            self._part = None
        if img is not None and self._item is not None:
            self._part = self._scene.addPixmap(QPixmap.fromImage(img))
            self._part.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            self._part.setZValue(0.5)
            self._part.setPos(x, y)

    def visible_box(self, magnified: float, max_pixels: int) -> Optional[tuple]:
        """The part of the real image in view as (x0, y0, x1, y1), when a copy with ``magnified``
        real pixels per pixel would be enlarged on screen; None when it would not, or when the
        part is larger than ``max_pixels``."""
        if self._item is None or self.scale_factor() * magnified <= 1.05:
            return None
        r = self.mapToScene(self.viewport().rect()).boundingRect()
        x0, y0 = max(0, int(r.left()) - 2), max(0, int(r.top()) - 2)
        x1, y1 = min(self._logical[0], int(r.right()) + 3), min(self._logical[1], int(r.bottom()) + 3)
        if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) > max_pixels:
            return None
        return x0, y0, x1, y1

    def needs_detail(self) -> bool:
        """True when the picture shown is being magnified: each of its pixels covers more than
        one screen pixel, so a larger copy would show more."""
        return self._item is not None and self.scale_factor() * self.item_scale() > 1.05

    def _check_detail(self) -> None:
        if self.needs_detail():
            self.detail_wanted.emit()

    def set_overlay(self, img: Optional[QImage], size=None) -> None:
        """A transparent picture (RGBA) laid over the image, made for a real image of ``size``
        (w, h) pixels and stretched over it in scene (real-pixel) coordinates, so it follows the
        zoom, the pan and a swap to the full-size copy. Hidden over an image of another size.
        ``None`` removes it."""
        if self._overlay is not None:
            self._scene.removeItem(self._overlay)
            self._overlay = None
        if img is None:
            self.viewport().update()
            return
        pm = QPixmap.fromImage(img)
        self._overlay = self._scene.addPixmap(pm)
        self._overlay.setZValue(1)
        self._overlay.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self._overlay_size = tuple(size) if size else (pm.width(), pm.height())
        self._overlay.setScale(self._overlay_size[0] / max(1, pm.width()))
        self._place_overlay()

    def set_overlay_visible(self, on: bool) -> None:
        self._overlay_wanted = bool(on)
        self._place_overlay()

    def overlay_shown(self) -> bool:
        return self._overlay is not None and self._overlay.isVisible()

    def _place_overlay(self) -> None:
        if self._overlay is None:
            return
        fits = self._item is not None and tuple(self._logical) == tuple(self._overlay_size)
        self._overlay.setVisible(self._overlay_wanted and fits)
        self.viewport().update()

    def set_markers(self, markers: Optional[list], size=None) -> None:
        """Rings and labels at the field check's findings (``field_check.markers_for``), placed in
        real-pixel scene coordinates for an image of ``size`` but drawn at a constant size on
        screen, with the details as a tooltip; a mover's track is drawn along the picture.
        Hidden over an image of another size. ``None`` removes them."""
        for it in self._markers:
            if it.scene() is self._scene:
                self._scene.removeItem(it)
        self._markers = []
        if not markers:
            self.viewport().update()
            return
        self._markers_size = tuple(size) if size else self._logical
        font = QFont()
        font.setBold(True)
        for m in markers:
            col, dashed, r, _legend = MARKER_STYLES.get(m.get('kind'), MARKER_STYLES['uncatalogued'])
            qc = QColor(*col)
            tip = m.get('detail') or m.get('label') or ''
            if m.get('track'):
                path = QPainterPath(QPointF(m['track'][0][0] + 0.5, m['track'][0][1] + 0.5))
                for x, y in m['track'][1:]:
                    path.lineTo(QPointF(x + 0.5, y + 0.5))
                line = QGraphicsPathItem(path)
                pen = QPen(qc, 2, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)
                line.setPen(pen)
                line.setZValue(2)
                line.setToolTip(tip)
                self._scene.addItem(line)
                self._markers.append(line)
            ring = QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r)
            ring.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            ring.setPos(float(m['x']) + 0.5, float(m['y']) + 0.5)
            pen = QPen(qc, 2, Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine)
            ring.setPen(pen)
            ring.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            ring.setZValue(3)
            ring.setToolTip(tip)
            label = QGraphicsSimpleTextItem(m.get('label') or '', ring)
            label.setFont(font)
            label.setBrush(QBrush(qc))
            label.setPos(r + 3, -r - 4)
            label.setToolTip(tip)
            self._scene.addItem(ring)
            self._markers.append(ring)
        self._place_markers()

    def set_markers_visible(self, on: bool) -> None:
        self._markers_wanted = bool(on)
        self._place_markers()

    def markers_shown(self) -> bool:
        return bool(self._markers) and self._markers[0].isVisible()

    def marker_items(self) -> list:
        return list(self._markers)

    def _place_markers(self) -> None:
        if not self._markers:
            return
        fits = self._item is not None and tuple(self._logical) == tuple(self._markers_size)
        for it in self._markers:
            it.setVisible(self._markers_wanted and fits)
        self.viewport().update()

    def set_pick(self, pick) -> None:
        """Ring one star: ``(x, y, (width, height) of its stack, label)``, or None. Hidden over a
        picture of another size, like the findings."""
        if self._pick is not None and self._pick.scene() is self._scene:
            self._scene.removeItem(self._pick)
        self._pick = None
        if pick is not None:
            x, y, size, text = pick
            colour = QColor(theme.ACCENT3)
            ring = QGraphicsEllipseItem(-16, -16, 32, 32)
            ring.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            ring.setPos(float(x) + 0.5, float(y) + 0.5)
            ring.setPen(QPen(colour, 2.5))
            ring.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            ring.setZValue(4)
            ring.setToolTip(text)
            self._scene.addItem(ring)
            self._pick, self._pick_size = ring, tuple(size)
        self._place_pick()

    def pick_shown(self) -> bool:
        return self._pick is not None and self._pick.isVisible()

    def _place_pick(self) -> None:
        if self._pick is not None:
            self._pick.setVisible(self._item is not None
                                  and tuple(self._logical) == tuple(self._pick_size))
        self.viewport().update()

    def set_compare_image(self, img: Optional[QImage]) -> None:
        self._pix_b = None if img is None else QPixmap.fromImage(img)
        self.viewport().update()

    def clear(self) -> None:
        self._scene.clear()
        self._item = self._part = None
        self._overlay = None
        self._markers = []
        self._pick = None
        self._pix_b = None
        self._qimg = self._thumb = None
        self._logical = (0, 0)
        self.compare_on = False
        self.resetTransform()
        self._fit_scale = 1.0
        self.zoom_changed.emit(100.0)
        self.viewport().update()

    # ── view transform ──────────────────────────────────────────────────

    def scale_factor(self) -> float:
        return self.transform().m11()

    def fit(self) -> None:
        if self._item is None:
            return
        self._fitted = True
        self.resetTransform()
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._fit_scale = self.scale_factor()
        self._emit_zoom()

    def one_to_one(self) -> None:
        if self._item is None:
            return
        self._fitted = False
        c = self.mapToScene(self.viewport().rect().center())
        self.resetTransform()
        self.centerOn(c)
        self._emit_zoom()

    def _emit_zoom(self) -> None:
        """Report the zoom as a percentage of the real image's pixels (100 = 1:1)."""
        self.zoom_changed.emit(self.scale_factor() * 100)
        self.view_changed.emit()
        self.viewport().update()
        self._check_detail()

    def _zoom_by(self, factor: float) -> None:
        if self._item is None:
            return
        new = max(self._fit_scale * 0.5, min(self.scale_factor() * factor, 40.0))
        factor = new / self.scale_factor()
        self._fitted = False
        self.scale(factor, factor)
        self._emit_zoom()

    def wheelEvent(self, event):
        self._zoom_by(1.15 if event.angleDelta().y() > 0 else 1 / 1.15)

    def event(self, event):
        # Trackpad pinch: Qt delivers it as a gesture (touch screens) or as a native zoom
        # gesture (macOS trackpads); both give a relative change.
        if event.type() == QEvent.Type.Gesture:
            pinch = event.gesture(Qt.GestureType.PinchGesture)
            if pinch is not None:
                last = pinch.lastScaleFactor() or 1.0
                if last:
                    self._zoom_by(pinch.scaleFactor() / last)
                event.accept()
                return True
        elif event.type() == QEvent.Type.NativeGesture:
            if event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
                self._zoom_by(1.0 + float(event.value()))
                return True
        return super().event(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._item is not None and self._fitted:
            self.fit()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self.view_changed.emit()

    # ── compare ─────────────────────────────────────────────────────────

    def set_compare(self, on: bool) -> None:
        self.compare_on = on
        self.viewport().update()

    def set_wipe(self, frac: float) -> None:
        self.wipe_frac = max(0.0, min(1.0, frac))
        self.viewport().update()

    def _wipe_x(self) -> float:
        return self.wipe_frac * self.viewport().width()

    # ── minimap ─────────────────────────────────────────────────────────

    def _minimap_rect(self) -> Optional[QRectF]:
        """Where the minimap sits (bottom right) while the view is zoomed in past the fit."""
        if (not self.show_minimap or self._thumb is None or self._fit_scale <= 0
                or self.scale_factor() < self._fit_scale * 1.25):
            return None
        w, h = self._thumb.width(), self._thumb.height()
        vp = self.viewport()
        return QRectF(vp.width() - w - 10, vp.height() - h - 10, w, h)

    def _minimap_view(self, mm: QRectF) -> QRectF:
        sr = self._scene.sceneRect()
        vis = self.mapToScene(self.viewport().rect()).boundingRect().intersected(sr)
        sx, sy = mm.width() / sr.width(), mm.height() / sr.height()
        return QRectF(mm.left() + vis.left() * sx, mm.top() + vis.top() * sy,
                      vis.width() * sx, vis.height() * sy)

    def _centre_from_minimap(self, mm: QRectF, pos: QPointF) -> None:
        sr = self._scene.sceneRect()
        x = (pos.x() - mm.left()) / mm.width() * sr.width()
        y = (pos.y() - mm.top()) / mm.height() * sr.height()
        self.centerOn(QPointF(min(max(x, 0), sr.width()), min(max(y, 0), sr.height())))

    # ── mouse and keys ──────────────────────────────────────────────────

    def mousePressEvent(self, event):
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton and self._item is not None:
            mm = self._minimap_rect()
            if mm is not None and mm.contains(pos):
                self._map_drag = True
                self._centre_from_minimap(mm, pos)
                return
            if self.compare_on and self._pix_b is not None and abs(pos.x() - self._wipe_x()) <= _WIPE_GRAB:
                self._wipe_drag = True
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._wipe_drag:
            self.set_wipe(pos.x() / max(1, self.viewport().width()))
            self.wipe_dragged.emit(self.wipe_frac)
            return
        if self._map_drag:
            mm = self._minimap_rect()
            if mm is not None:
                self._centre_from_minimap(mm, pos)
            return
        if self.compare_on and self._pix_b is not None and abs(pos.x() - self._wipe_x()) <= _WIPE_GRAB:
            self.viewport().setCursor(Qt.CursorShape.SplitHCursor)
        elif self.dragMode() == QGraphicsView.DragMode.ScrollHandDrag and not event.buttons():
            self.viewport().unsetCursor()
        super().mouseMoveEvent(event)
        if self.inspect:
            self._emit_pixel(pos)

    def mouseReleaseEvent(self, event):
        if self._wipe_drag or self._map_drag:
            self._wipe_drag = self._map_drag = False
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        if self.inspect:
            self.hover_pixel.emit(-1, -1, ())
        super().leaveEvent(event)

    def _emit_pixel(self, pos: QPointF) -> None:
        if self._qimg is None:
            return
        pt = self.mapToScene(pos.toPoint())
        x, y = int(pt.x()), int(pt.y())                      # real-image pixels
        k = self.item_scale()
        sx, sy = int(pt.x() / k), int(pt.y() / k)            # the same spot in the picture shown
        if 0 <= x < self._logical[0] and 0 <= y < self._logical[1] \
                and 0 <= sx < self._qimg.width() and 0 <= sy < self._qimg.height():
            c = self._qimg.pixelColor(sx, sy)
            self.hover_pixel.emit(x, y, (c.red(), c.green(), c.blue()))
        else:
            self.hover_pixel.emit(-1, -1, ())

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_B and not event.isAutoRepeat():
            self.key_hold.emit('B', True)
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_B and not event.isAutoRepeat():
            self.key_hold.emit('B', False)
            return
        super().keyReleaseEvent(event)

    # ── paint ───────────────────────────────────────────────────────────

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self.viewport())
        vp = self.viewport().rect()
        if self._item is None:
            if not self.hint_covered:            # the pane's empty-state widget is on top
                p.setPen(QColor(theme.TEXT_FAINT))
                hint = self.empty_hint or _('Waiting for the first stack preview…')
                p.drawText(vp, Qt.AlignmentFlag.AlignCenter, '◆\n\n' + hint)
            p.end()
            return
        if self.compare_on and self._pix_b is not None:
            x = int(self._wipe_x())
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.save()
            p.setClipRect(x, 0, vp.width() - x, vp.height())
            p.setTransform(self.viewportTransform())
            p.drawPixmap(QRectF(0, 0, self._logical[0], self._logical[1]), self._pix_b,
                         QRectF(self._pix_b.rect()))
            p.restore()
            p.setPen(QPen(QColor(theme.ACCENT2), 2))
            p.drawLine(x, 0, x, vp.height())
            p.setBrush(QColor(theme.ACCENT2))                # a grip to show it can be dragged
            p.drawRoundedRect(QRectF(x - 5, vp.height() / 2 - 14, 10, 28), 3, 3)
        mm = self._minimap_rect()
        if mm is not None:
            p.setOpacity(0.9)
            p.fillRect(mm.adjusted(-2, -2, 2, 2), QColor(theme.PANEL))
            p.drawPixmap(mm.toRect(), self._thumb)
            p.setOpacity(1.0)
            p.setPen(QPen(QColor(theme.ACCENT), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(self._minimap_view(mm))
            p.setPen(QPen(QColor(theme.LINE), 1))
            p.drawRect(mm)
        p.end()


class HistogramView(QWidget):
    """Red/green/blue outlines of the picture shown: where the sky sits and whether anything
    is clipped at either end (the square root keeps the sky peak from flattening the rest)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(64)
        self.setAccessibleName(_('Histogram of the picture shown'))
        self._counts: Optional[np.ndarray] = None

    def set_array(self, arr: Optional[np.ndarray]) -> None:
        self._counts = None if arr is None else np.sqrt(histogram_bins(arr).astype(float))
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.WELL))
        p.setPen(QColor(theme.LINE))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if self._counts is not None:
            peak = float(self._counts.max()) or 1.0
            w, h = self.width(), self.height()
            n = self._counts.shape[1]
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            for ch, colour in enumerate(('#ff5a5a', '#5adf7a', '#5a9aff')):
                pts = [QPointF(i * (w - 2) / (n - 1) + 1, h - 2 - self._counts[ch, i] / peak * (h - 6))
                       for i in range(n)]
                p.setPen(QPen(QColor(colour), 1))
                p.drawPolyline(QPolygonF(pts))
        p.end()


class PreviewPane(QWidget):
    """The viewer with its toolbar (Fit, 1:1, zoom, Inspect, Histogram) and caption: the Qt
    counterpart of the tkinter ``PreviewCanvas``, with the same loading API."""

    caption_changed = Signal(str)
    hold_original = Signal(bool)         # B held / released
    wipe_dragged = Signal(float)
    detail_wanted = Signal()            # zoomed past the pixels shown (see ImageView)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.linear_sampler = None      # (x, y) -> {'rgb', 'sigma'} of the linear data, or None
        self.detail_sampler = None      # (x, y) -> real-detail support 0-1, or None
        self.current_slug = ''
        self.compare_slug = ''
        self._source_bytes: Optional[bytes] = None
        self._img_a: Optional[QImage] = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self._empty: Optional[QWidget] = None
        self._empty_enabled = True
        self.toolbar = QWidget()
        tools = QHBoxLayout(self.toolbar)
        tools.setContentsMargins(0, 0, 0, 0)
        tools.setSpacing(6)
        fit = QPushButton(_('Fit'))
        fit.clicked.connect(self.fit)
        one = QPushButton('1:1')
        one.clicked.connect(self.one_to_one)
        self.zoom_label = set_role(QLabel('—'), 'dim')
        self.zoom_label.setMinimumWidth(48)
        self.inspect_box = QCheckBox(_('Pixel'))
        self.inspect_box.setToolTip(_('Show the position and colour of the pixel under the pointer (I)'))
        self.inspect_box.toggled.connect(self._toggle_inspect)
        self.hist_box = QCheckBox(_('Histogram'))
        self.hist_box.toggled.connect(self._toggle_histogram)
        self.detail_box = QCheckBox(_('Real detail'))
        self.detail_box.setToolTip(_('Outline the detail your data does not confirm: where the odd '
                                     'and the even frames, each processed the same way, disagree, '
                                     'so the processing probably made it out of noise (D)'))
        self.detail_box.toggled.connect(self._toggle_detail)
        self.detail_box.hide()
        self.detail_all_box = QCheckBox(_('Confirmed too'))
        self.detail_all_box.setToolTip(_('Also outline, in blue, the detail both halves confirm'))
        self.detail_all_box.toggled.connect(lambda _on: (self._show_detail_layer(),
                                                         self._toggle_detail(self.detail_box.isChecked())))
        self.detail_all_box.hide()
        self.findings_box = QCheckBox(_('Findings'))
        self.findings_box.setToolTip(_('Mark what the field check found: possible new sources, '
                                       'stars brighter or fainter than the catalogue, moving objects '
                                       'and known asteroids. Point at a mark for details (M)'))
        self.findings_box.toggled.connect(self._toggle_findings)
        self.findings_box.hide()
        self.anim_button = QPushButton(_('Play animation'))
        self.anim_button.setToolTip(_('Play the animation of what moved during the session '
                                      '(a comet or an asteroid against the stars)'))
        self.anim_button.clicked.connect(self.play_animation)
        self.anim_button.hide()
        self._animation = None              # (path, caption) of --animate's file
        self._anim_dialog = None
        tools.addWidget(fit)
        tools.addWidget(one)
        tools.addWidget(self.zoom_label)
        self.pixel_label = set_role(QLabel(''), 'mono')
        tools.addWidget(self.pixel_label, 1)
        tools.addWidget(self.anim_button)
        tools.addWidget(self.findings_box)
        tools.addWidget(self.detail_box)
        tools.addWidget(self.detail_all_box)
        tools.addWidget(self.inspect_box)
        tools.addWidget(self.hist_box)
        self._simple = False
        for box in (self.inspect_box, self.hist_box):
            box.toggled.connect(lambda _on: self.set_simple(self._simple))
        lay.addWidget(self.toolbar)
        self.view = ImageView()
        self.view.setMinimumHeight(220)
        self.view.zoom_changed.connect(lambda _pct: self.zoom_label.setText(self._zoom_text))
        self.view.hover_pixel.connect(self._on_pixel)
        self.view.key_hold.connect(lambda _k, down: self.hold_original.emit(down))
        self.view.wipe_dragged.connect(self.wipe_dragged.emit)
        self.view.detail_wanted.connect(self.detail_wanted.emit)
        lay.addWidget(self.view, 1)
        self.hist = HistogramView()
        self.hist.hide()
        lay.addWidget(self.hist)
        self.caption_label = set_role(QLabel(_('Waiting for the first stack…')), 'dim')
        lay.addWidget(self.caption_label)
        self.detail_legend = set_role(QLabel(''), 'dim')
        self.detail_legend.setWordWrap(True)
        self.detail_legend.hide()
        lay.addWidget(self.detail_legend)
        self.findings_legend = set_role(QLabel(''), 'dim')
        self.findings_legend.setWordWrap(True)
        self.findings_legend.setTextFormat(Qt.TextFormat.RichText)
        self.findings_legend.hide()
        lay.addWidget(self.findings_legend)
        self._findings_caption = ''
        self._findings_kinds: list = []
        self._detail_caption = ''
        self._sync_empty()
        QShortcut(QKeySequence('I'), self, activated=lambda: self.inspect_box.toggle(),
                  context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence('D'), self, activated=self._toggle_detail_key,
                  context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence('M'), self, activated=self._toggle_findings_key,
                  context=Qt.ShortcutContext.WidgetWithChildrenShortcut)

    # ── same surface as the tk PreviewCanvas ────────────────────────────

    @property
    def compare_on(self) -> bool:
        return self.view.compare_on

    def has_image(self) -> bool:
        return self.view.has_image()

    def set_caption(self, text: str) -> None:
        self.caption_label.setText(text)
        self.caption_changed.emit(text)

    def caption(self) -> str:
        return self.caption_label.text()

    def source_bytes(self) -> bytes:
        return self._source_bytes or b''

    def set_simple(self, on: bool) -> None:
        """Simple window: no *Pixel* and *Histogram* boxes, except one that is on (to turn it off)."""
        self._simple = bool(on)
        for box in (self.inspect_box, self.hist_box):
            box.setVisible(not on or box.isChecked())

    def set_empty_hint(self, text: str) -> None:
        self.view.empty_hint = text
        self.view.viewport().update()

    def set_empty_widget(self, widget: QWidget) -> None:
        """Lay ``widget`` over the picture area while there is no picture (and it is enabled):
        the window's ways to begin, in place of the painted hint."""
        self._empty = widget
        widget.setParent(self.view)
        self.view.installEventFilter(self)
        widget.setGeometry(self.view.rect())
        self._sync_empty()

    def set_empty_enabled(self, on: bool) -> None:
        """Off while a run goes: the painted 'waiting for the first stack' hint shows instead."""
        if on != self._empty_enabled:
            self._empty_enabled = on
            self._sync_empty()

    def eventFilter(self, obj, event):
        if obj is self.view and event.type() == QEvent.Type.Resize and self._empty is not None:
            self._empty.setGeometry(self.view.rect())
        return super().eventFilter(obj, event)

    def _sync_empty(self) -> None:
        """The zoom toolbar and the caption belong to a picture; the empty state to none."""
        has = self.view.has_image()
        covered = self._empty is not None and self._empty_enabled and not has
        self.toolbar.setVisible(has)
        self.caption_label.setVisible(not covered)
        self.view.hint_covered = covered
        if self._empty is not None:
            self._empty.setVisible(covered)
            if covered:
                self._empty.raise_()
        self.view.viewport().update()

    def load_slot(self, jpeg_bytes: bytes, slug: str, caption: str, logical_size=None) -> None:
        """Show a JPEG. ``logical_size``: the real image's pixels when the JPEG is a reduced
        copy (so 1:1 and the zoom percentage mean real pixels)."""
        img = qimage_from_bytes(jpeg_bytes)
        if img is None:
            return
        if logical_size and abs(img.width() / img.height() - logical_size[0] / logical_size[1]) > 0.02:
            logical_size = None                  # not a copy of that image after all
        self._source_bytes = jpeg_bytes
        self._img_a = img
        self.current_slug = slug
        self.view.set_image(img, logical_size)
        self.set_caption(caption)
        self._sync_empty()
        self._update_histogram()
        if self.detail_box.isChecked():
            self._toggle_detail(True)            # the layer fits only the finished picture
        if self.findings_box.isChecked():
            self._toggle_findings(True)

    def load_array(self, rgb8: np.ndarray, size) -> None:
        """Swap in a larger copy (uint8 h x w x 3) of the picture shown, of a ``size`` image;
        the caption, zoom and position stay."""
        h, w = rgb8.shape[:2]
        arr = np.ascontiguousarray(rgb8)
        img = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self._img_a = img
        self.view.set_image(img, size)
        self.set_detail_status('')

    def show_part(self, x: int, y: int, rgb8: np.ndarray) -> None:
        """Lay a full-size piece of the picture shown over it (``ImageView.set_part``)."""
        h, w = rgb8.shape[:2]
        arr = np.ascontiguousarray(rgb8)
        self.view.set_part(QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy(), x, y)

    def set_detail_status(self, text: str) -> None:
        self.zoom_label.setText(self._zoom_text + (f'  {text}' if text else ''))

    @property
    def _zoom_text(self) -> str:
        return f'{round(self.view.scale_factor() * 100)}%' if self.view.has_image() else '—'

    def set_compare_slot(self, jpeg_bytes: Optional[bytes], slug: str) -> None:
        self.compare_slug = slug
        self.view.set_compare_image(qimage_from_bytes(jpeg_bytes) if jpeg_bytes else None)

    def clear(self) -> None:
        self.set_detail_overlay(None)
        self.set_findings(None)
        self.set_animation(None)
        self._img_a = None
        self._source_bytes = None
        self.current_slug = self.compare_slug = ''
        self.view.clear()
        self.set_caption(_('Waiting for the first stack…'))
        self.hist.set_array(None)
        self.pixel_label.setText('')
        self._sync_empty()

    def fit(self) -> None:
        self.view.fit()

    def one_to_one(self) -> None:
        self.view.one_to_one()

    def set_compare(self, on: bool) -> None:
        self.view.set_compare(on)

    def set_wipe(self, frac: float) -> None:
        self.view.set_wipe(frac)

    # ── real-detail layer ───────────────────────────────────────────────

    @staticmethod
    def _rgba_image(rgba: np.ndarray) -> QImage:
        h, w = rgba.shape[:2]
        arr = np.ascontiguousarray(rgba)
        return QImage(arr.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()

    def set_detail_overlay(self, rgba: Optional[np.ndarray], size=None, caption: str = '',
                           rgba_all: Optional[np.ndarray] = None) -> None:
        """The --detail-check map of the finished picture, made for a real image of ``size``:
        ``rgba`` outlines the detail the halves do not confirm, ``rgba_all`` the confirmed detail
        too ("Confirmed too"). None removes it. The boxes that show it appear with it."""
        if rgba is None:
            self.view.set_overlay(None)
            self._detail_imgs = None
            self.detail_box.setChecked(False)
            self.detail_box.hide()
            self.detail_all_box.hide()
            self.detail_legend.hide()
            self._detail_caption = ''
            return
        self._detail_imgs = (self._rgba_image(rgba),
                             self._rgba_image(rgba_all) if rgba_all is not None else None)
        self._detail_size = size
        self._detail_caption = caption
        self.detail_box.show()
        self._show_detail_layer()
        self._toggle_detail(self.detail_box.isChecked())

    def _show_detail_layer(self) -> None:
        imgs = getattr(self, '_detail_imgs', None)
        if not imgs:
            return
        both = self.detail_all_box.isChecked() and imgs[1] is not None
        self.view.set_overlay(imgs[1] if both else imgs[0], self._detail_size)
        self.view.set_overlay_visible(self.detail_box.isChecked())

    # ── field-check findings ────────────────────────────────────────────

    # ── --animate's animation ────────────────────────────────────────────

    def set_animation(self, path: Optional[str], caption: str = '') -> None:
        """The run's animation (WebP or GIF), or None to drop it. The button appears with it."""
        if not path or not os.path.isfile(path):
            self._animation = None
            self.anim_button.hide()
            return
        self._animation = (path, caption)
        self.anim_button.show()

    def play_animation(self) -> None:
        if self._animation is None:
            return
        from src.qt_app.animation_dialog import AnimationDialog
        if self._anim_dialog is not None:
            try:
                self._anim_dialog.close()
            except RuntimeError:                # already deleted on close
                pass
        self._anim_dialog = AnimationDialog(*self._animation, parent=self.window())
        self._anim_dialog.destroyed.connect(self._anim_dialog_gone)
        self._anim_dialog.show()

    def _anim_dialog_gone(self, *_a) -> None:
        self._anim_dialog = None

    def set_findings(self, markers: Optional[list], size=None, caption: str = '') -> None:
        """The field check's findings for the finished picture (``field_check.markers_for``),
        or None to remove them. The box that shows them appears with them."""
        if markers is None:
            self.view.set_markers(None)
            self.findings_box.setChecked(False)
            self.findings_box.hide()
            self.findings_legend.hide()
            self._findings_caption = ''
            self._findings_kinds = []
            return
        self.view.set_markers(markers, size)
        self._findings_caption = caption
        self._findings_kinds = [k for k in MARKER_STYLES if any(m.get('kind') == k for m in markers)]
        self.findings_box.show()
        self._toggle_findings(self.findings_box.isChecked())

    def _toggle_findings_key(self) -> None:
        if not self.findings_box.isHidden():
            self.findings_box.toggle()

    def _toggle_findings(self, on: bool) -> None:
        self.view.set_markers_visible(on)
        if on and self.view.marker_items() and not self.view.markers_shown():
            text = _('The findings belong to the finished picture: pick it in the view list.')
        else:
            import html as _html
            keys = ' &nbsp; '.join(
                f'<span style="color:rgb{MARKER_STYLES[k][0]}">&#9711;</span> '
                f'{_html.escape(_(MARKER_STYLES[k][3]))}' for k in self._findings_kinds)
            text = _html.escape(self._findings_caption or '')
            if keys:
                text = keys + '<br>' + text
            if not self._findings_kinds:
                text += '<br>' + _html.escape(_('Nothing to mark.'))
            text += '<br>' + _html.escape(_('Point at a mark for details. A mark is where to look, '
                                            'not a confirmed discovery.'))
        self.findings_legend.setText(text)
        self.findings_legend.setVisible(on)

    def _toggle_detail_key(self) -> None:
        if not self.detail_box.isHidden():
            self.detail_box.toggle()

    def _toggle_detail(self, on: bool) -> None:
        self.view.set_overlay_visible(on)
        self.detail_all_box.setVisible(on and getattr(self, '_detail_imgs', None) is not None
                                       and self._detail_imgs[1] is not None)
        if on and not self.view.overlay_shown():
            text = _('The real-detail map belongs to the finished picture: pick it in the view list.')
        else:
            text = _('Outlined in orange: detail your data does not confirm. The odd and the even '
                     'frames, processed the same way, disagree there, so the processing probably '
                     'shaped it out of noise (or it is too faint to confirm). Nothing outlined: '
                     'confirmed, or no detail to check.')
            if self.detail_all_box.isChecked():
                text += ' ' + _('Blue outlines: detail both halves confirm.')
            if self._detail_caption:
                text += '\n' + self._detail_caption
        self.detail_legend.setText(text)
        self.detail_legend.setVisible(on)

    def _toggle_inspect(self, on: bool) -> None:
        self.view.inspect = on
        if not on:
            self.pixel_label.setText('')

    def _on_pixel(self, x: int, y: int, rgb) -> None:
        if x < 0:
            self.pixel_label.setText('')
            return
        text = f'x {x}  y {y}   R {rgb[0]:3d}  G {rgb[1]:3d}  B {rgb[2]:3d}'
        sample = self.linear_sampler(x, y) if self.linear_sampler is not None else None
        if sample:
            r, g, b = sample['rgb']
            text += f'   {_("linear")} {r:.4g} {g:.4g} {b:.4g} ({sample["sigma"]:+.1f}σ)'
        if self.view.overlay_shown() and self.detail_sampler is not None:
            sup = self.detail_sampler(x, y)
            text += '   ' + (_('detail: none above the noise') if sup is None
                             else _('detail: {pct}% reproduced', pct=round(100 * sup)))
        self.pixel_label.setText(text)

    def _toggle_histogram(self, on: bool) -> None:
        self.hist.setVisible(on)
        self._update_histogram()

    def _update_histogram(self) -> None:
        if self.hist.isVisible() or self.hist_box.isChecked():
            self.hist.set_array(None if self._img_a is None else image_to_array(self._img_a))
