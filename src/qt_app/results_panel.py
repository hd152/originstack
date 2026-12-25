"""The Measurements tab: what a Science run measured, as a sortable table beside a plot.

The numbers come from the CSV files the run wrote (``src.measurements``), read on a background
thread. Choosing a row rings the star on the picture and, for light curves and double stars,
draws its measurements frame by frame."""
from __future__ import annotations

import math
import os
import threading
from datetime import datetime, timedelta
from typing import Any, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from src import measurements
from src.i18n import N_, _
from src.qt_app import theme
from src.qt_app.widgets import NoWheelComboBox, set_role

KIND_LABELS = {
    'lightcurve': N_('Light curves'),
    'brightness': N_('Star brightnesses'),
    'movers': N_('Asteroids'),
    'changes': N_('What changed?'),
    'transients': N_('Compare with an earlier stack'),
    'double': N_('Double star'),
    'doubles': N_('Double stars in the field'),
    'comet': N_('Comet'),
}
# column -> (heading, decimals; None: text or a yes/blank flag)
HEADINGS = {
    'source_id': (N_('Gaia star'), None), 'mean_mag_g': (N_('Magnitude'), 3),
    'rms_g': (N_('Scatter'), 3), 'ptp_g': (N_('Range'), 3),
    'chi2red_g': (N_('Variation'), 2), 'variable': (N_('Variable'), None),
    'ls_period_h': (N_('Period (h)'), 3), 'ls_fap': (N_('False alarm'), 3),
    'n_points': (N_('Points'), 0),
    'mag_g': (N_('Green mag'), 3), 'magerr_g': (N_('Error'), 3), 'mag_r': (N_('Red mag'), 3),
    'mag_b': (N_('Blue mag'), 3), 'gaia_g': (N_('Gaia G'), 3), 'snr_g': ('SNR', 0),
    'saturated': (N_('Saturated'), None),
    'track': (N_('Track'), 0), 'speed_px_per_min': (N_('Speed (px/min)'), 3),
    'direction_deg': (N_('Direction (°)'), 0), 'mean_snr': ('SNR', 1),
    'n_frames': (N_('Frames'), 0),
    'id': (N_('Star'), None), 'kind': (N_('Kind'), None), 'catalogue_g': (N_('Catalogue mag'), 2),
    'measured_g': (N_('Measured mag'), 2), 'delta_mag': (N_('Difference (mag)'), 3),
    'significance': (N_('Significance (σ)'), 1), 'vsx': (N_('Known variable'), None),
    'significance_sigma': (N_('Significance (σ)'), 1), 'catalog_name': (N_('Known as'), None),
    'catalog_match': (N_('Catalogue'), None), 'real_probability': (N_('Probably real'), 2),
    'ra_deg': ('RA (°)', 5), 'dec_deg': ('Dec (°)', 5),
    'frame': (N_('Frame'), None), 'sep_arcsec': (N_('Separation (″)'), 3),
    'pa_deg': (N_('Position angle (°)'), 2),
    'span': (N_('Part'), None), 'date_obs': (N_('Time (UTC)'), None),
    'mag_10': (N_('Within 10″'), 2), 'mag_30': (N_('Within 30″'), 2), 'mag_60': (N_('Within 60″'), 2),
    'mag_err': (N_('Error'), 2), 'mag_dist_corr': (N_('At 1 au from Earth'), 2),
    'g_minus_r': ('G−R', 2), 'b_minus_g': ('B−G', 2), 'afrho_cm': ('Afρ (cm)', 0),
    'wds': ('WDS', None), 'discoverer': (N_('Discoverer'), None), 'components': (N_('Pair'), None),
    'status': (N_('Result'), None), 'sep_err_arcsec': (N_('Error (″)'), 2),
    'pa_err_deg': (N_('Error (°)'), 2), 'gaia_sep_arcsec': (N_('Gaia separation (″)'), 3),
    'gaia_pa_deg': (N_('Gaia angle (°)'), 2), 'wds_last_year': (N_('Last measured'), 0),
}
SERIES = {'g': N_('Green'), 'r': N_('Red'), 'b': N_('Blue'), 'g_tfa': N_('Green, detrended'),
          'r_tfa': N_('Red, detrended'), 'b_tfa': N_('Blue, detrended')}
_HIT = 14         # px


def utc_text(mjd: float) -> str:
    return (datetime(1858, 11, 17) + timedelta(days=float(mjd))).strftime('%Y-%m-%d %H:%M:%S')


def nice_ticks(lo: float, hi: float, most: int = 6) -> Tuple[List[float], int]:
    """Round values (1, 2 or 5 times a power of ten apart) inside lo..hi, and their decimals."""
    raw = (hi - lo) / max(1, most)
    if not (math.isfinite(raw) and raw > 0):
        return [lo], 2
    power = math.floor(math.log10(raw))
    step = next(m * 10.0 ** power for m in (1, 2, 5, 10) if m * 10.0 ** power >= raw * (1 - 1e-9))
    first = math.ceil(lo / step - 1e-9)
    ticks = [k * step for k in range(first, math.floor(hi / step + 1e-9) + 1)]
    return ticks, max(0, -math.floor(math.log10(step) + 1e-9))


class ResultTable(QAbstractTableModel):
    """One ``measurements.Result``, sortable; a missing value always sorts last."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.result: Optional[measurements.Result] = None
        self.order: List[int] = []

    def set_result(self, result: Optional[measurements.Result]) -> None:
        self.beginResetModel()
        self.result = result
        self.order = list(range(len(result.rows))) if result else []
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):  # noqa: B008
        return 0 if parent.isValid() else len(self.order)

    def columnCount(self, parent=QModelIndex()):  # noqa: B008
        return 0 if parent.isValid() or self.result is None else len(self.result.columns)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation != Qt.Orientation.Horizontal or role != Qt.ItemDataRole.DisplayRole \
                or self.result is None or section >= len(self.result.columns):
            return None
        return _(HEADINGS[self.result.columns[section]][0])

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or self.result is None:
            return None
        value = self.result.rows[self.order[index.row()]][index.column()]
        if role == Qt.ItemDataRole.TextAlignmentRole:
            right = isinstance(value, (int, float)) and not isinstance(value, bool)
            return int((Qt.AlignmentFlag.AlignRight if right else Qt.AlignmentFlag.AlignLeft)
                       | Qt.AlignmentFlag.AlignVCenter)
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if isinstance(value, bool):
            return _('Yes') if value else ''
        if isinstance(value, float):
            if not math.isfinite(value):
                return ''
            return f'{value:.{HEADINGS[self.result.columns[index.column()]][1] or 0}f}'
        return value

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        if self.result is None or not 0 <= column < len(self.result.columns):
            return
        self.layoutAboutToBeChanged.emit()
        rows = self.result.rows

        def missing(i):
            v = rows[i][column]
            return v == '' or (isinstance(v, float) and not math.isfinite(v))
        full = [i for i in self.order if not missing(i)]
        full.sort(key=lambda i: rows[i][column], reverse=order == Qt.SortOrder.DescendingOrder)
        self.order = full + [i for i in self.order if missing(i)]
        self.layoutChanged.emit()


class CurvePlot(QWidget):
    """One quantity against time (or frame number): points with error bars, the median dashed,
    and the nearest point's values on hover. Magnitudes grow downwards, so brighter is up."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(220, 150)
        self.setMouseTracking(True)
        self.setAccessibleName(_('Plot of the chosen measurement for every frame'))
        self.clear()

    def clear(self, message: str = '') -> None:
        self.x = self.y = self.e = np.zeros(0)
        self.tips: List[str] = []
        self.title = self.x_label = ''
        self.inverted = False
        self.message = message
        self._hover: Optional[int] = None
        self.setToolTip('')
        self.update()

    def set_data(self, x, y, err=None, title: str = '', x_label: str = '', tips=None,
                 inverted: bool = False) -> None:
        self.clear()
        x, y = np.asarray(x, float), np.asarray(y, float)
        e = np.zeros_like(y) if err is None else np.nan_to_num(np.asarray(err, float))
        ok = np.isfinite(x) & np.isfinite(y)
        self.x, self.y, self.e = x[ok], y[ok], e[ok]
        self.tips = [t for t, k in zip(tips or [''] * len(ok), ok) if k]
        self.title, self.x_label, self.inverted = title, x_label, inverted
        if not len(self.x):
            self.message = _('No usable measurement of this star.')

    def _plot(self) -> QRectF:
        return QRectF(56, 24, max(10, self.width() - 68), max(10, self.height() - 62))

    def _ranges(self):
        x0, x1 = float(self.x.min()), float(self.x.max())
        px = (x1 - x0) * 0.03 or 0.5
        # the typical error bar fits; one bad frame's must not squeeze the curve flat
        e = min(float(np.median(self.e)), float(np.ptp(self.y)) or math.inf)
        y0, y1 = float(self.y.min()) - e, float(self.y.max()) + e
        py = (y1 - y0) * 0.08 or max(abs(y1) * 0.01, 0.01)
        return x0 - px, x1 + px, y0 - py, y1 + py

    def points(self) -> List[QPointF]:
        if not len(self.x):
            return []
        r = self._plot()
        x0, x1, _y0, _y1 = self._ranges()
        return [QPointF(r.left() + (x - x0) / (x1 - x0) * r.width(), self._sy(y))
                for x, y in zip(self.x, self.y)]

    def _sy(self, v: float) -> float:
        r = self._plot()
        _x0, _x1, y0, y1 = self._ranges()
        f = (v - y0) / (y1 - y0)
        return r.top() + f * r.height() if self.inverted else r.bottom() - f * r.height()

    def mouseMoveEvent(self, event):
        pts, pos = self.points(), event.position()
        near = min(range(len(pts)), key=lambda i: math.hypot(pts[i].x() - pos.x(), pts[i].y() - pos.y()),
                   default=None)
        if near is not None and math.hypot(pts[near].x() - pos.x(), pts[near].y() - pos.y()) > _HIT:
            near = None
        if near != self._hover:
            self._hover = near
            self.setToolTip(self.tips[near] if near is not None else '')
            self.update()

    def leaveEvent(self, _event):
        self._hover = None
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.WELL))
        r = self._plot()
        small = QFont(self.font())
        small.setPointSizeF(7.5)
        p.setFont(small)
        if not len(self.x):
            p.setPen(QColor(theme.TEXT_FAINT))
            p.drawText(QRectF(self.rect()).adjusted(12, 12, -12, -12),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            p.end()
            return
        x0, x1, y0, y1 = self._ranges()
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        ticks, digits = nice_ticks(y0, y1)
        for v in ticks:
            y = self._sy(v)
            p.setPen(QColor(theme.LINE_SOFT))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(QRectF(0, y - 7, r.left() - 6, 14), right, f'{v:.{digits}f}')
        ticks, digits = nice_ticks(x0, x1)
        for v in ticks:
            x = r.left() + (v - x0) / (x1 - x0) * r.width()
            p.drawText(QRectF(x - 30, r.bottom() + 3, 60, 14), Qt.AlignmentFlag.AlignHCenter,
                       f'{v:.{digits}f}')
        p.drawText(QRectF(r.left(), r.bottom() + 18, r.width(), 16), Qt.AlignmentFlag.AlignCenter, self.x_label)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(8, 4, self.width() - 16, 16),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.title)
        p.setClipRect(r)
        med = self._sy(float(np.median(self.y)))
        p.setPen(QPen(QColor(theme.TEXT_FAINT), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(r.left(), med), QPointF(r.right(), med))
        pts = self.points()
        bar = QColor(theme.ACCENT2)
        bar.setAlpha(110)
        p.setPen(QPen(bar, 1))
        for pt, y, e in zip(pts, self.y, self.e):
            if e > 0:
                p.drawLine(QPointF(pt.x(), self._sy(y - e)), QPointF(pt.x(), self._sy(y + e)))
        radius = 4.0 if len(pts) <= 150 else 2.5         # a long run's points would merge
        p.setPen(QPen(QColor(theme.WELL), 1))
        p.setBrush(QColor(theme.ACCENT2))
        for pt in pts:
            p.drawEllipse(pt, radius, radius)
        if self._hover is not None and self._hover < len(pts):
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(theme.ACCENT), 1.8))
            p.drawEllipse(pts[self._hover], radius + 3, radius + 3)
        p.end()


class ResultsPanel(QWidget):
    """The tab: which stack and measurement, the table, and the plot of the chosen row."""

    #: ring this star on the picture: (x, y, (width, height), label), or None for no ring
    star_picked = Signal(object)
    #: measurements arrived or were dropped: the tab appears or goes
    availability_changed = Signal(bool)
    _loaded = Signal(int, object)
    _curves_loaded = Signal(int, str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.stacks: List[dict] = []
        self._gen = 0
        self._curves: dict = {}              # path -> Curves, or None while (or if not) readable
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.stack_combo = NoWheelComboBox()
        self.stack_combo.currentIndexChanged.connect(lambda _i: self._fill_kinds())
        bar.addWidget(self.stack_combo)
        self.kind_combo = NoWheelComboBox()
        self.kind_combo.currentIndexChanged.connect(lambda _i: self._show_result())
        bar.addWidget(self.kind_combo)
        self.count = set_role(QLabel(''), 'dim')
        bar.addWidget(self.count)
        bar.addStretch(1)
        self.series_combo = NoWheelComboBox()
        self.series_combo.currentIndexChanged.connect(lambda _i: self._draw())
        bar.addWidget(self.series_combo)
        self.open_btn = QPushButton(_('Open the CSV'))
        self.open_btn.clicked.connect(self._open_csv)
        bar.addWidget(self.open_btn)
        for combo in (self.stack_combo, self.kind_combo, self.series_combo):
            combo.setSizeAdjustPolicy(NoWheelComboBox.SizeAdjustPolicy.AdjustToContents)
        lay.addLayout(bar)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        self.table = QTableView()
        self.model = ResultTable(self)
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.selectionModel().currentRowChanged.connect(lambda _a, _b: self._picked())
        self.table.setMinimumHeight(140)
        split.addWidget(self.table)
        self.plot = CurvePlot()
        split.addWidget(self.plot)
        split.setSizes([420, 380])
        lay.addWidget(split, 1)
        self._loaded.connect(self._on_loaded)
        self._curves_loaded.connect(self._on_curves)

    # ── loading ─────────────────────────────────────────────────────────

    @property
    def available(self) -> bool:
        return bool(self.stacks)

    def clear(self) -> None:
        self._gen += 1
        self._curves = {}
        self._set_stacks([])

    def load(self, output: str, since: float = 0.0) -> None:
        """Read what the run that wrote ``output`` measured, on a background thread."""
        self._gen += 1
        gen = self._gen

        def bg() -> None:
            try:
                found = measurements.load_all(output, since)
            except Exception:
                found = []
            self._emit(self._loaded, gen, found)
        threading.Thread(target=bg, name='measurements', daemon=True).start()

    @staticmethod
    def _emit(signal, *values) -> None:
        try:
            signal.emit(*values)
        except RuntimeError:                 # the window closed meanwhile
            pass

    def _on_loaded(self, gen: int, stacks: list) -> None:
        if gen == self._gen:
            self._curves = {}
            self._set_stacks(stacks)

    def _set_stacks(self, stacks: list) -> None:
        self.stacks = stacks
        self.stack_combo.blockSignals(True)
        self.stack_combo.clear()
        self.stack_combo.addItems([os.path.basename(s['stem']) for s in stacks])
        self.stack_combo.blockSignals(False)
        self.stack_combo.setVisible(len(stacks) > 1)
        self._fill_kinds()
        self.availability_changed.emit(self.available)

    def _stack(self) -> Optional[dict]:
        i = self.stack_combo.currentIndex()
        return self.stacks[i] if 0 <= i < len(self.stacks) else None

    def _fill_kinds(self) -> None:
        stack = self._stack()
        self.kind_combo.blockSignals(True)
        self.kind_combo.clear()
        for r in stack['results'] if stack else []:
            self.kind_combo.addItem(_(KIND_LABELS[r.kind]), r)
        self.kind_combo.blockSignals(False)
        self._show_result()

    def result(self) -> Optional[measurements.Result]:
        stack, i = self._stack(), self.kind_combo.currentIndex()
        return stack['results'][i] if stack and 0 <= i < len(stack['results']) else None

    def _show_result(self) -> None:
        res = self.result()
        head = self.table.horizontalHeader()
        head.blockSignals(True)              # keep the file's own order until a heading is clicked
        head.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        head.blockSignals(False)
        self.model.set_result(res)
        self.open_btn.setEnabled(res is not None)
        self.count.setText('' if res is None else _('{n} rows', n=len(res.rows)))
        self.series_combo.blockSignals(True)
        self.series_combo.clear()
        self.series_combo.blockSignals(False)
        self.series_combo.hide()
        self.plot.setVisible(res is not None and res.kind in ('lightcurve', 'double'))
        for c in range(self.model.columnCount()):
            self.table.setColumnWidth(c, 150 if res.columns[c] in ('source_id', 'id', 'frame')
                                      else max(74, head.sectionSizeHint(c)))
        if res is None or not res.rows:
            self.star_picked.emit(None)
            return
        if res.kind == 'lightcurve':
            self._load_curves(measurements.curves_path(res.path))
        self.table.selectRow(0)
        self._picked()

    def _load_curves(self, path: str) -> None:
        if path in self._curves:
            self._fill_series()
            return
        self._curves[path] = None
        gen = self._gen

        def bg() -> None:
            try:
                curves = measurements.load_curves(path)
            except Exception:
                curves = False
            self._emit(self._curves_loaded, gen, path, curves)
        threading.Thread(target=bg, name='light-curves', daemon=True).start()

    def _on_curves(self, gen: int, path: str, curves) -> None:
        if gen != self._gen:
            return
        self._curves[path] = curves
        self._fill_series()

    def _fill_series(self) -> None:
        curves = self._current_curves()
        self.series_combo.blockSignals(True)
        self.series_combo.clear()
        for key in SERIES:
            if curves and key in curves.mag:
                self.series_combo.addItem(_(SERIES[key]), key)
        self.series_combo.blockSignals(False)
        self.series_combo.setVisible(self.series_combo.count() > 1)
        self._draw()

    def _current_curves(self) -> Any:
        res = self.result()
        if res is None or res.kind != 'lightcurve':
            return None
        return self._curves.get(measurements.curves_path(res.path))

    # ── the chosen row ──────────────────────────────────────────────────

    def _row(self) -> Optional[int]:
        i = self.table.currentIndex()
        return self.model.order[i.row()] if i.isValid() and i.row() < len(self.model.order) else None

    def _picked(self) -> None:
        res, i, stack = self.result(), self._row(), self._stack()
        spot = res.xy[i] if res is not None and i is not None else None
        if spot is None or stack is None or stack['size'] is None:
            self.star_picked.emit(None)
        else:
            text = str(res.rows[i][0]) if res.kind in ('lightcurve', 'brightness') else ''
            self.star_picked.emit((spot[0], spot[1], stack['size'], text))
        self._draw()

    def _draw(self) -> None:
        res, i = self.result(), self._row()
        if res is None or i is None:
            self.plot.clear()
        elif res.kind == 'double':
            c = res.columns.index('sep_arcsec')
            names = [str(r[0]) for r in res.rows]
            sep = [r[c] for r in res.rows]
            self.plot.set_data(np.arange(1, len(sep) + 1), sep, title=_('Separation (″)'),
                               x_label=_('Frame'),
                               tips=[f'{n}\n{s:.3f}″' for n, s in zip(names, sep)])
        elif res.kind == 'lightcurve':
            self._draw_curve(str(res.rows[i][0]))

    def _draw_curve(self, star: str) -> None:
        curves = self._current_curves()
        if curves is None:
            self.plot.clear(_('Reading the light curves…'))
            return
        key = self.series_combo.currentData()
        if not curves or star not in curves.ids or key is None:
            self.plot.clear(_('No light curve for this star.'))
            return
        k = curves.ids.index(star)
        mag, err, mjd = curves.mag[key][:, k], curves.err[key][:, k], curves.mjd
        if np.isfinite(mjd).any():
            start = float(np.nanmin(mjd))
            hours = float(np.nanmax(mjd)) - start > 3 / 24
            x = (mjd - start) * (24 if hours else 1440)
            label = (_('Hours after {time} UTC', time=utc_text(start)) if hours
                     else _('Minutes after {time} UTC', time=utc_text(start)))
            when = [utc_text(t) if math.isfinite(t) else '' for t in mjd]
        else:                                # frames without a time: in order
            x, label = np.arange(1, len(mjd) + 1), _('Frame')
            when = [str(n) for n in x]
        tips = [f'{t}\n{m:.3f} ± {e:.3f}' for t, m, e in zip(when, mag, err)]
        self.plot.set_data(x, mag, err, inverted=True, x_label=label, tips=tips,
                           title=_('{series} magnitude of {star}', series=_(SERIES[key]), star=star))

    def _open_csv(self) -> None:
        res = self.result()
        if res is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(res.path))
