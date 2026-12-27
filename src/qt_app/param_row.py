"""The rows the *Stretch and levels* and *Finish* tabs are made of: one setting as a slider with
a number box, and the undo / reset / save buttons under them."""
from __future__ import annotations

import math
from typing import Optional, Tuple

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QToolButton,
    QWidget,
)

from src.i18n import _
from src.qt_app import theme
from src.qt_app.widgets import ClickableLabel, set_role


class _ResetSlider(QSlider):
    """Double-click asks for a reset. ``two_way``: a slider with 0 in the middle, filled from
    there to its handle instead of from the left end."""

    double_clicked = Signal()

    def __init__(self, two_way: bool = False, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._two_way = two_way
        if two_way:
            set_role(self, 'twoWay')         # no fill from the stylesheet

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()
        event.accept()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._two_way or not self.isEnabled():
            return
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        handle = self.style().subControlRect(QStyle.ComplexControl.CC_Slider, opt,
                                             QStyle.SubControl.SC_SliderHandle, self)
        mid, x = self.width() / 2, handle.center().x()
        if abs(x - mid) > handle.width() / 2:
            a, b = (mid, handle.left()) if x > mid else (handle.right(), mid)
            p = QPainter(self)
            p.fillRect(QRectF(a, self.height() / 2 - 2, b - a, 4), QColor(theme.ACCENT))
            p.end()


class _ResetLabel(ClickableLabel):
    double_clicked = Signal()

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()
        event.accept()


_FINE_STEPS = 500           # slider positions of a ``fine`` row


class ParamRow(QWidget):
    """A label, a slider and a number box for one setting. ``edited`` fires only when the user
    changes it; ``reset_requested`` on a double-click (or the reset mark, shown while the value
    differs from the run's). ``spec``: (minimum, maximum, step, decimals); ``text``: (label,
    tooltip), translated here; ``swatch``: a colour to put before the label; ``compact``: a
    narrower row, for two columns beside something else; ``fine``: a slider that is nearly even up
    to about this value above the minimum and coarser beyond, for a wide range used mostly low."""

    edited = Signal(str, float)
    reset_requested = Signal(str)
    drag_started = Signal()
    drag_finished = Signal()

    def __init__(self, key: str, spec: Tuple[float, float, float, int], text: Tuple[str, str],
                 swatch: str = '', compact: bool = False, fine: float = 0.0, parent=None):
        super().__init__(parent)
        self.key = key
        lo, hi, step, decimals = spec
        self._lo, self._step, self._fine = lo, step, fine
        self._bend = math.asinh((hi - lo) / fine) / _FINE_STEPS if fine else 0.0
        self._base: Optional[float] = None
        label, tip = text
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if compact:
            lay.setSpacing(4)
        if swatch:
            dot = QLabel('●')
            dot.setStyleSheet(f'color: {swatch};')
            lay.addWidget(dot)
        self.label = _ResetLabel(_(label))
        self.label.setCursor(Qt.CursorShape.ArrowCursor)
        if not compact:
            self.label.setMinimumWidth(120)
        self.label.setToolTip(_(tip) + '\n' + _('Double-click to go back to the run\'s value.'))
        self.label.double_clicked.connect(lambda: self.reset_requested.emit(self.key))
        lay.addWidget(self.label)
        self.slider = _ResetSlider(two_way=lo == -hi)
        self.slider.setRange(0, _FINE_STEPS if fine else int(round((hi - lo) / step)))
        self.slider.setToolTip(_(tip))
        self.slider.setAccessibleName(_(label))
        if compact:
            self.slider.setMinimumWidth(40)
        self.slider.double_clicked.connect(lambda: self.reset_requested.emit(self.key))
        self.slider.sliderPressed.connect(self.drag_started.emit)
        self.slider.sliderReleased.connect(self.drag_finished.emit)
        lay.addWidget(self.slider, 1)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setSingleStep(step)
        self.spin.setDecimals(decimals)
        if compact:
            self.spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            self.spin.setStyleSheet('padding: 1px 3px;')
            self.spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.spin.setFixedWidth(40 if compact else 76)
        self.spin.setToolTip(_(tip))
        self.spin.setAccessibleName(_(label))
        lay.addWidget(self.spin)
        self.mark = set_role(ClickableLabel('↺'), 'reset')
        self.mark.setFixedWidth(16)
        self.mark.setToolTip(_('Back to the run\'s value'))
        self.mark.clicked.connect(lambda: self.reset_requested.emit(self.key))
        keep = self.mark.sizePolicy()
        keep.setRetainSizeWhenHidden(True)      # or the slider shrinks under the pointer
        self.mark.setSizePolicy(keep)
        self.mark.setVisible(False)
        lay.addWidget(self.mark)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)
        self._silent = False

    def value(self) -> float:
        return float(self.spin.value())

    def set_base(self, v: Optional[float]) -> None:
        self._base = v
        self._update_mark()

    def _update_mark(self) -> None:
        differs = self._base is not None and abs(self.value() - self._base) > self._step / 2
        self.mark.setVisible(bool(differs) and self.spin.isEnabled())

    def set_value(self, v: float) -> None:
        """Show ``v`` without reporting an edit."""
        self._silent = True
        try:
            self.spin.setValue(v)
            self.slider.setValue(self._position(self.spin.value()))
        finally:
            self._silent = False
        self._update_mark()

    def _position(self, v: float) -> int:
        """The slider position that shows ``v``."""
        if self._fine:
            return int(round(math.asinh((v - self._lo) / self._fine) / self._bend))
        return int(round((v - self._lo) / self._step))

    def _from_slider(self, i: int) -> None:
        if self._silent:
            return
        self._silent = True
        self.spin.setValue(self._lo + (self._fine * math.sinh(i * self._bend) if self._fine else i * self._step))
        self._silent = False
        self._update_mark()
        self.edited.emit(self.key, self.value())

    def _from_spin(self, v: float) -> None:
        if self._silent:
            return
        self._silent = True
        self.slider.setValue(self._position(v))
        self._silent = False
        self._update_mark()
        self.edited.emit(self.key, self.value())

    def set_active(self, on: bool) -> None:
        for w in (self.label, self.slider, self.spin):
            w.setEnabled(on)
        self._update_mark()


class ActionRow(QHBoxLayout):
    """Undo, redo, reset, save and a line of status; ``reset_tip`` says what a reset takes back."""

    def __init__(self, reset_tip: str):
        super().__init__()
        self.undo_btn = QToolButton()
        self.undo_btn.setText('↶')
        self.undo_btn.setToolTip(_('Undo the last change') + ' (Ctrl+Z)')
        self.redo_btn = QToolButton()
        self.redo_btn.setText('↷')
        self.redo_btn.setToolTip(_('Redo it') + ' (Ctrl+Y)')
        self.reset_btn = QPushButton(_('Reset'))
        self.reset_btn.setToolTip(reset_tip)
        self.apply_btn = QPushButton(_('Apply and save'))
        set_role(self.apply_btn, 'accent')
        self.apply_btn.setToolTip(_('Render at full size and rewrite the preview JPEG (and the '
                                    'PNG exports). The settings are saved beside it as a look file.'))
        self.status = set_role(QLabel(''), 'dim')
        self.status.setWordWrap(True)
        for w in (self.undo_btn, self.redo_btn, self.reset_btn, self.apply_btn):
            self.addWidget(w)
        self.addWidget(self.status, 1)
