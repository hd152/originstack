"""The *Finish* tab: what is done to the picture after the stretch. Detail at three sizes, a
curve for the brightness and one for each colour, and saturation for everything or for one
colour. All of it is live and none of it is baked in (``src/finish.py`` does the work).

Only the controls are here. ``stretch_panel.StretchEditor`` owns the panel: it renders the
picture, keeps one undo history over both tabs, and saves.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src import finish as fin
from src.i18n import N_, _
from src.qt_app import theme
from src.qt_app.levels import _CHANNELS
from src.qt_app.param_row import ActionRow, ParamRow
from src.qt_app.widgets import set_role
from src.stretch_editor import PARAM_RANGES

_GRAB = 9.0                      # px round a curve point that still picks it up
_CURVE_NAMES = {'lum': N_('Brightness'), 'red': N_('Red'), 'green': N_('Green'), 'blue': N_('Blue')}
_STRAIGHT = [[0.0, 0.0], [1.0, 1.0]]

_DETAIL_TEXT = {
    'fine': (N_('Fine'), N_('Detail one or two pixels across. Judge it at 1:1, where moving the slider '
                            'shows the real pixels.')),
    'medium': (N_('Medium'), N_('Detail a few pixels across: filaments, dust lanes, spiral arms.')),
    'large': (N_('Large'), N_('Structure ten pixels across and more: gives clouds and arms more body.')),
}
_HUE_TIP = N_('Stronger or weaker colour in this part of the spectrum only.')
_HUES = {'red': (N_('Reds'), '#e5534b'), 'yellow': (N_('Yellows'), '#d1a21c'),
         'green': (N_('Greens'), '#3fae5a'), 'cyan': (N_('Cyans'), '#25a5b5'),
         'blue': (N_('Blues'), '#4c82f0'), 'magenta': (N_('Magentas'), '#c65bcf')}


class CurveView(QWidget):
    """A curve over the histogram of what it acts on: input across, output up, black at the
    bottom left. Click to add a point, drag it, right-click or double-click it to take it away;
    the arrow keys move the chosen point by one level (with Shift by ten)."""

    changed = Signal()
    drag_started = Signal()
    drag_finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.points: Dict[str, List[List[float]]] = {c: [list(p) for p in _STRAIGHT] for c in fin.CURVES}
        self.channel = 'lum'
        self.hist: Optional[np.ndarray] = None
        self.chosen: Optional[int] = None
        self._dragging = False
        self._hover: Optional[float] = None
        self.setMinimumSize(180, 140)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(_('Curve'))
        self.setToolTip(_('Click to add a point and drag it. Right-click or double-click a point to '
                          'remove it. The arrow keys move the chosen point.'))

    # ── data ────────────────────────────────────────────────────────────

    def curves(self) -> dict:
        """The curves that are not straight, as ``finish.clean`` takes them."""
        return {c: [list(p) for p in pts] for c, pts in self.points.items() if self.bent(c)}

    def load(self, curves: Optional[dict]) -> None:
        """Show ``curves`` without reporting an edit."""
        curves = curves or {}
        self.points = {c: [list(p) for p in (curves.get(c) or _STRAIGHT)] for c in fin.CURVES}
        if self.chosen is not None and self.chosen >= len(self.points[self.channel]):
            self.chosen = None
        self.update()

    def bent(self, channel: str) -> bool:
        return self.points[channel] != _STRAIGHT

    def straighten(self) -> None:
        self.points[self.channel] = [list(p) for p in _STRAIGHT]
        self.chosen = None
        self.update()
        self.changed.emit()

    def set_channel(self, channel: str) -> None:
        self.channel, self.chosen = channel, None
        self.update()

    def set_hist(self, hist: Optional[np.ndarray]) -> None:
        self.hist = hist
        self.update()

    # ── geometry ────────────────────────────────────────────────────────

    def _plot(self) -> QRectF:
        return QRectF(8, 8, max(10, self.width() - 16), max(10, self.height() - 16))

    def _at(self, x: float, y: float) -> QPointF:
        r = self._plot()
        return QPointF(r.left() + x * r.width(), r.bottom() - y * r.height())

    def _from(self, pos: QPointF) -> tuple:
        r = self._plot()
        return ((pos.x() - r.left()) / r.width(), (r.bottom() - pos.y()) / r.height())

    def _point_near(self, pos: QPointF) -> Optional[int]:
        best, which = _GRAB, None
        for i, (x, y) in enumerate(self.points[self.channel]):
            q = self._at(x, y) - pos
            d = (q.x() ** 2 + q.y() ** 2) ** 0.5
            if d <= best:
                best, which = d, i
        return which

    # ── editing ─────────────────────────────────────────────────────────

    def _add(self, x: float, y: float) -> Optional[int]:
        """A new point at (x, y); its place in the list, or None where it does not fit."""
        pts = self.points[self.channel]
        x, y = min(1.0, max(0.0, x)), min(1.0, max(0.0, y))
        if len(pts) >= fin.MAX_POINTS or any(abs(x - p[0]) < 2 * fin.MIN_GAP for p in pts):
            return None
        i = sum(p[0] < x for p in pts)
        pts.insert(i, [x, y])
        return i

    def _move(self, i: int, x: float, y: float) -> None:
        """Point ``i`` to (x, y), held between its neighbours and inside the picture's range."""
        pts = self.points[self.channel]
        lo = pts[i - 1][0] + fin.MIN_GAP if i > 0 else 0.0
        hi = pts[i + 1][0] - fin.MIN_GAP if i < len(pts) - 1 else 1.0
        new = [round(min(hi, max(lo, x)), 4), round(min(1.0, max(0.0, y)), 4)]
        if new != pts[i]:
            pts[i] = new
            self.update()
            self.changed.emit()

    def remove(self, i: int) -> None:
        """Take point ``i`` away; an end point goes back to its corner instead."""
        pts = self.points[self.channel]
        if i in (0, len(pts) - 1):
            pts[i] = list(_STRAIGHT[0 if i == 0 else 1])
        else:
            del pts[i]
            self.chosen = None
        self.update()
        self.changed.emit()

    # ── mouse and keys ──────────────────────────────────────────────────

    def mousePressEvent(self, event):
        i = self._point_near(event.position())
        if event.button() == Qt.MouseButton.RightButton:
            if i is not None:
                self.remove(i)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x, y = self._from(event.position())
        if i is None:
            i = self._add(x, y)
            if i is None:
                return
            self.changed.emit()
        self.chosen = i
        self._dragging = True
        self.drag_started.emit()
        self.update()

    def mouseMoveEvent(self, event):
        x, y = self._from(event.position())
        self._hover = min(1.0, max(0.0, x))
        if self._dragging and self.chosen is not None:
            self._move(self.chosen, x, y)
        else:
            near = self._point_near(event.position()) is not None
            self.setCursor(Qt.CursorShape.SizeAllCursor if near else Qt.CursorShape.CrossCursor)
        self.update()

    def mouseReleaseEvent(self, event):
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.drag_finished.emit()

    def mouseDoubleClickEvent(self, event):
        i = self._point_near(event.position())
        if event.button() == Qt.MouseButton.LeftButton and i is not None:
            self.remove(i)

    def leaveEvent(self, _event):
        self._hover = None
        self.update()

    def keyPressEvent(self, event):
        key, pts = event.key(), self.points[self.channel]
        moves = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, 1),
                 Qt.Key.Key_Down: (0, -1)}
        if key in moves:
            if self.chosen is None:
                self.chosen = 0
            step = (10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1) / 255
            x, y = pts[self.chosen]
            self._move(self.chosen, x + step * moves[key][0], y + step * moves[key][1])
        elif key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            step = 1 if key == Qt.Key.Key_PageUp else -1
            self.chosen = 0 if self.chosen is None else (self.chosen + step) % len(pts)
            self.update()
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.chosen is not None:
            self.remove(self.chosen)
        else:
            super().keyPressEvent(event)

    # ── paint ───────────────────────────────────────────────────────────

    @staticmethod
    def _colour(channel: str) -> QColor:
        return QColor(theme.ACCENT3 if channel == 'lum' else _CHANNELS[fin.CURVES.index(channel) - 1])

    def readout(self) -> str:
        """Input and output level (0-255) under the pointer, or of the chosen point."""
        pts = self.points[self.channel]
        x = self._hover
        if self.chosen is not None and (x is None or self._dragging):
            x = pts[self.chosen][0]
        if x is None:
            return ''
        return f'{round(255 * x)} → {round(255 * float(fin.curve_values(pts, x)))}'

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.WELL))
        r = self._plot()
        own = fin.CURVES.index(self.channel)
        if self.hist is not None:
            fill = QColor(theme.TEXT_FAINT) if own == 0 else self._colour(self.channel)
            fill.setAlpha(80)
            path, n = QPainterPath(self._at(0, 0)), self.hist.shape[1]
            for i, v in enumerate(self.hist[own]):
                path.lineTo(self._at((i + 0.5) / n, 0.94 * float(v)))
            path.lineTo(self._at(1, 0))
            p.fillPath(path, fill)
        p.setPen(QPen(QColor(theme.LINE_SOFT), 1))
        for q in (0.25, 0.5, 0.75):
            p.drawLine(self._at(q, 0), self._at(q, 1))
            p.drawLine(self._at(0, q), self._at(1, q))
        p.setPen(QPen(QColor(theme.LINE), 1, Qt.PenStyle.DashLine))
        p.drawLine(self._at(0, 0), self._at(1, 1))
        p.setPen(QPen(QColor(theme.LINE), 1))
        p.drawRect(r)
        xs = np.linspace(0.0, 1.0, 129)
        for c in [c for c in fin.CURVES if c != self.channel and self.bent(c)] + [self.channel]:
            colour = self._colour(c)
            if c != self.channel:
                colour.setAlpha(110)
            p.setPen(QPen(colour, 2 if c == self.channel else 1))
            p.drawPolyline(QPolygonF([self._at(x, y) for x, y in zip(xs, fin.curve_values(self.points[c], xs))]))
        for i, (x, y) in enumerate(self.points[self.channel]):
            p.setPen(QPen(self._colour(self.channel), 1.6))
            p.setBrush(self._colour(self.channel) if i == self.chosen else QColor(theme.WELL))
            p.drawEllipse(self._at(x, y), 4.5, 4.5)
        text = self.readout()
        if text:
            small = QFont(self.font())
            small.setPointSizeF(8)
            p.setFont(small)
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(QRectF(r.left() + 6, r.top() + 4, r.width() - 12, 14),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        p.end()


class FinishPanel(QWidget):
    """The controls. ``edited`` fires for every change the user makes, ``opened`` when the tab
    comes into view."""

    edited = Signal()
    opened = Signal()
    drag_started = Signal()
    drag_finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._base: Optional[dict] = None              # the run's own finishing (a --look), or None
        self._silent = False
        self.planet = False                            # a planetary stack's picture (``set_planet``)
        self.lay = lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.sharpen = ParamRow('sharpen', PARAM_RANGES['sharpen'], (
            N_('Sharpening'),
            N_('Brings out the finest detail of the planet, the Moon or the Sun. Stop before the noise '
               'or bright rims show; the detail sliders below work on top of it.')))
        self.sharpen.edited.connect(lambda _k, _v: self._changed())
        self.sharpen.reset_requested.connect(self._reset_sharpen)
        self.sharpen.drag_started.connect(self.drag_started.emit)
        self.sharpen.drag_finished.connect(self.drag_finished.emit)
        self.sharpen.hide()
        lay.addWidget(self.sharpen)
        body = QHBoxLayout()
        body.setSpacing(16)
        lay.addLayout(body, 1)

        left = QVBoxLayout()
        left.setSpacing(4)
        picks = QHBoxLayout()
        picks.setSpacing(2)
        self.curve = CurveView()
        self.channel_btns: Dict[str, QToolButton] = {}
        self._group = QButtonGroup(self)
        for c in fin.CURVES:
            b = QToolButton()
            b.setCheckable(True)
            b.setChecked(c == 'lum')
            b.setStyleSheet('padding: 3px 6px;')     # four in a row must not set the window's width
            b.setToolTip(_(_CURVE_NAMES[c]))
            b.setAccessibleName(_(_CURVE_NAMES[c]))
            b.clicked.connect(lambda _on, c=c: self.curve.set_channel(c))
            self._group.addButton(b)
            self.channel_btns[c] = b
            picks.addWidget(b)
        picks.addStretch(1)
        self.straight_btn = QToolButton()
        self.straight_btn.setText('↺')
        self.straight_btn.setStyleSheet('padding: 3px 6px;')
        self.straight_btn.setToolTip(_('Straighten this curve'))
        self.straight_btn.setAccessibleName(_('Straighten this curve'))
        self.straight_btn.clicked.connect(self.curve.straighten)
        picks.addWidget(self.straight_btn)
        left.addLayout(picks)
        left.addWidget(self.curve, 1)
        body.addLayout(left, 1)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.rows: Dict[str, ParamRow] = {}
        grid.addWidget(set_role(QLabel(_('Detail')), 'dim'), 0, 0)
        for i, k in enumerate(fin.DETAIL):
            grid.addWidget(self._row(k, *_DETAIL_TEXT[k]), i + 1, 0)
        grid.addWidget(set_role(QLabel(_('Colour')), 'dim'), 4, 0)
        grid.addWidget(self._row('saturation', N_('Saturation'),
                                 N_('Stronger or weaker colour everywhere; -100 leaves none.')), 5, 0)
        self.protect_box = QCheckBox(_('Protect stars and sky'))
        self.protect_box.setChecked(True)
        self.protect_box.setToolTip(_(
            'Detail passes stars by and lifts only what stands out of the noise, and colour leaves the '
            'grey sky alone. Turn it off for the Moon, the Sun and planets.'))
        self.protect_box.toggled.connect(lambda _on: self._changed())
        grid.addWidget(self.protect_box, 7, 0, 1, 2)
        grid.addWidget(set_role(QLabel(_('Single colours')), 'dim'), 0, 1)
        for i, b in enumerate(fin.BANDS):
            name, colour = _HUES[b]
            grid.addWidget(self._row(f'hue_{b}', name, _HUE_TIP, colour), i + 1, 1)
        grid.setRowStretch(8, 1)
        body.addLayout(grid, 2)

        self.actions = ActionRow(_('Take the finishing off again; the stretch stays.'))
        lay.addLayout(self.actions)
        for column in (fin.SLIDERS[:4], fin.SLIDERS[4:]):       # sliders of one length, in any language
            wide = max(self.rows[k].label.sizeHint().width() for k in column)
            for k in column:
                self.rows[k].label.setMinimumWidth(wide)
        self.curve.changed.connect(self._changed)
        self.curve.drag_started.connect(self.drag_started.emit)
        self.curve.drag_finished.connect(self.drag_finished.emit)
        self._mark_channels()

    def showEvent(self, event):
        super().showEvent(event)
        self.opened.emit()

    def _row(self, key: str, label: str, tip: str, swatch: str = '') -> ParamRow:
        lo, hi = fin.RANGE
        row = ParamRow(key, (lo, hi, 1.0, 0), (label, tip), swatch=swatch, compact=True)
        row.set_base(0.0)
        row.edited.connect(lambda _k, _v: self._changed())
        row.reset_requested.connect(self._reset_row)
        row.drag_started.connect(self.drag_started.emit)
        row.drag_finished.connect(self.drag_finished.emit)
        self.rows[key] = row
        return row

    def set_planet(self, on: bool) -> None:
        """The picture is a planetary, lunar or solar stack: show the sharpening, and leave
        *Protect stars and sky* off unless a look turned it on."""
        self.planet = on
        self.sharpen.setVisible(on)

    # ── state ───────────────────────────────────────────────────────────

    def state(self) -> Optional[dict]:
        """What the controls say, as ``finish.clean`` returns it (None: nothing changed)."""
        return fin.clean({**{k: r.value() for k, r in self.rows.items()},
                          'protect': self.protect_box.isChecked(), 'curves': self.curve.curves()})

    def load(self, state: Optional[dict]) -> None:
        """Show ``state`` without reporting an edit."""
        state = state or {}
        self._silent = True
        try:
            for k, r in self.rows.items():
                r.set_value(float(state.get(k, 0.0)))
            # a neutral state says nothing about it (``finish.clean``)
            neutral = not any(state.get(k) for k in fin.SLIDERS)
            self.protect_box.setChecked(not self.planet if neutral else state.get('protect', True))
            self.curve.load(state.get('curves'))
        finally:
            self._silent = False
        self._mark_channels()

    def set_base(self, state: Optional[dict]) -> None:
        """The finishing the run itself made: what a double-click goes back to."""
        self._base = state
        for k, r in self.rows.items():
            r.set_base(float((state or {}).get(k, 0.0)))

    def _reset_row(self, key: str) -> None:
        self.rows[key].set_value(float((self._base or {}).get(key, 0.0)))
        self._changed()

    def _reset_sharpen(self, _key: str) -> None:
        if self.sharpen._base is not None:
            self.sharpen.set_value(self.sharpen._base)
            self._changed()

    def _changed(self) -> None:
        if not self._silent:
            self._mark_channels()
            self.edited.emit()

    def _mark_channels(self) -> None:
        """A dot on the channels whose curve is not straight: a bent one is easy to forget."""
        for c, b in self.channel_btns.items():
            short = _(_CURVE_NAMES[c]) if c == 'lum' else c[0].upper()
            b.setText(short + (' •' if self.curve.bent(c) else ''))
