"""The stretch editor: pick the stretch, move its strength, symmetry, highlight protection,
black and white points with sliders or by dragging the markers on the histogram, and watch the
picture follow. *Apply and save* renders at full size and rewrites the preview JPEG (and the
PNG exports); until then nothing is written.

Rendering goes through ``UIEvents.live_stretch`` (a point-sampled reduction, see
``src/stretch_editor.py``) on a worker thread; only the newest request is shown, and a smaller
copy is rendered while a slider or marker is being dragged. Edits are kept in an undo history,
double-clicking a slider (or its label) puts it back to the run's value, and holding **B** in
the picture shows the stretch the run used.

The editor also owns the controls of the *Finish* tab (``finish_panel.FinishPanel``, its
``finish`` attribute, shown as a tab of its own): one state, one undo history, one save.

A planetary, lunar or solar stack (``planet``) has no stretch to set: the window then shows the
*Finish* tab alone, with the sharpening and the saved looks on it.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Callable, Dict, List, Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src import stretch_editor as se
from src.i18n import N_, _
from src.qt_app.finish_panel import FinishPanel
from src.qt_app.levels import LevelsView
from src.qt_app.param_row import ActionRow, ParamRow
from src.qt_app.widgets import NoWheelComboBox, set_role

_log = logging.getLogger("originstack")

LIVE_DEBOUNCE_MS = 25
COMMIT_MS = 450            # an edit burst this long after the last change is one undo step
FULL_DIM, DRAG_DIM = 1400, 700
HISTORY_MAX = 100

# label, tooltip (translated where shown)
_PARAM_TEXT = {
    'ghs_b': (N_('Strength'),
              N_('How hard the faint signal is lifted. Higher shows fainter detail and more noise.')),
    'ghs_sp': (N_('Symmetry point'),
               N_('Where the curve puts its contrast, as a fraction of the range between black and '
                  'white. Lower favours the faintest signal.')),
    'ghs_hp': (N_('Highlight protection'),
               N_('Keeps the brightest tones from clipping: closer to 1 protects less.')),
    'black_sigma': (N_('Black point'),
                    N_('Where black sits, in sky noise units (σ) above the sky level. Above 0 clips '
                       'the noise floor to black; below 0 keeps the sky noise visible.')),
    'white_pct': (N_('White point'),
                  N_('The brightness percentile that becomes white. Lower brightens the picture and '
                     'clips more stars. It never sits closer than 50σ to the sky.')),
    'temperature': (N_('Temperature'),
                    N_('Warmer (right) or cooler (left) than the calibrated colour, in mireds. Only '
                       'the picture changes: the sky stays neutral and the linear stack is kept.')),
}

# The sliders of the Simple window.
_SIMPLE_KEYS = ('ghs_b', 'black_sigma', 'white_pct', 'temperature')


class _Results(QObject):
    live = Signal(int, str, object, bool)        # request number, status, value, show the picture
    peek = Signal(str, object)
    applied = Signal(str, object)


class StretchEditor(QWidget):
    """Controls and levels for the finished run's picture."""

    #: a live picture to show (jpeg bytes, caption)
    live_image = Signal(bytes, str)
    #: a full-size piece of that picture, to lay over it: x, y, uint8 pixels
    live_part = Signal(int, int, object)
    #: the saved picture (jpeg bytes, slug, caption)
    image_ready = Signal(bytes, str, str)
    #: the viewer should leave compare mode: the picture is about to change
    leave_compare = Signal()
    #: a finished run left something to edit / no longer does
    availability_changed = Signal(bool)

    def __init__(self, ui, run_manager, stretch_choices: List[str], color_choices: List[str],
                 parent=None):
        super().__init__(parent)
        self.ui = ui
        self.rm = run_manager
        self._res = _Results(self)
        self._res.live.connect(self._on_live)
        self._res.peek.connect(self._on_peek)
        self._res.applied.connect(self._on_applied)
        self._busy = False
        self._pending = False
        self._want_show = False
        self._seq = 0
        self._dragging = 0
        self._peeking = False
        self._sticky = False                       # a Saved / failed message stays until the next edit
        self._last: Optional[dict] = None          # the newest live result
        self._base: Optional[dict] = None          # the run's settings (Reset, double-click, peek)
        #: which part of the picture is on screen enlarged (x0, y0, x1, y1), or None; set by the window
        self.visible_box: Callable[[], Optional[tuple]] = lambda: None
        self._shown_path: Optional[str] = None
        self._history: List[dict] = []
        self._hist_i = -1
        self.available = False
        self.planet = False                        # the picture is a planetary stack
        self.simple = False                        # only the four main sliders on show

        self._lay = lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.top_bar = QWidget()
        top = QHBoxLayout(self.top_bar)
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(QLabel(_('Stretch')))
        self.stretch_combo = NoWheelComboBox()
        self.stretch_combo.addItems(stretch_choices)
        self.stretch_combo.setAccessibleName(_('Stretch'))
        top.addWidget(self.stretch_combo)
        top.addWidget(QLabel(_('Colour')))
        self.color_combo = NoWheelComboBox()
        self.color_combo.addItems(color_choices)
        self.color_combo.setAccessibleName(_('Colour'))
        top.addWidget(self.color_combo)
        self.auto_box = QCheckBox(_('Auto-lift faint nebula'))
        self.auto_box.setChecked(True)
        self.auto_box.setToolTip(_(
            'On a frame-filling bright nebula the stretch raises its strength (and sets the symmetry '
            'point to 0) until the faint outer parts show. On a galaxy, globular cluster or planetary '
            'nebula it raises the white point to the bright core, so the core keeps its detail. Turn it '
            'off to set them yourself.'))
        top.addWidget(self.auto_box)
        top.addStretch(1)
        self.log_box = QCheckBox(_('Log scale'))
        self.log_box.setChecked(True)
        self.log_box.setToolTip(_('Counts on a logarithmic scale, so the faint tail shows.'))
        top.addWidget(self.log_box)
        lay.addWidget(self.top_bar)

        self.looks_bar = QWidget()
        presets = QHBoxLayout(self.looks_bar)
        presets.setContentsMargins(0, 0, 0, 0)
        presets.addWidget(set_role(QLabel(_('Saved looks')), 'dim'))
        self.preset_combo = NoWheelComboBox()
        self.preset_combo.setMinimumWidth(160)
        self.preset_combo.setAccessibleName(_('Saved looks'))
        self.preset_combo.setToolTip(_('The stretch and the finishing, kept under a name.'))
        presets.addWidget(self.preset_combo)
        self.preset_save = QPushButton(_('Save as…'))
        self.preset_delete = QPushButton(_('Delete'))
        presets.addWidget(self.preset_save)
        presets.addWidget(self.preset_delete)
        presets.addStretch(1)
        lay.addWidget(self.looks_bar)

        self.levels = LevelsView()
        lay.addWidget(self.levels)

        self._grid = grid = QGridLayout()
        self.rows: Dict[str, ParamRow] = {}
        for i, key in enumerate(se.PARAM_KEYS):
            row = ParamRow(key, se.PARAM_RANGES[key], _PARAM_TEXT[key], fine=10.0 if key == 'ghs_b' else 0.0)
            row.edited.connect(self._on_param)
            row.reset_requested.connect(self._reset_param)
            row.drag_started.connect(lambda: self._set_dragging(True))
            row.drag_finished.connect(lambda: self._set_dragging(False))
            self.rows[key] = row
            grid.addWidget(row, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)

        actions = ActionRow(_('Back to the stretch this run used.'))
        lay.addLayout(actions)
        self.undo_btn, self.redo_btn = actions.undo_btn, actions.redo_btn
        self.reset_btn, self.apply_btn = actions.reset_btn, actions.apply_btn
        self.status = actions.status
        self.finish = FinishPanel()
        self._rows = (actions, self.finish.actions)       # the same buttons under both tabs
        for r in self._rows:
            r.undo_btn.clicked.connect(self.undo)
            r.redo_btn.clicked.connect(self.redo)
            r.apply_btn.clicked.connect(self._on_apply)
        self.reset_btn.clicked.connect(self._on_reset)
        self.finish.actions.reset_btn.clicked.connect(self._on_reset_finish)
        self.finish.edited.connect(self._on_edit)
        self.finish.opened.connect(self._prepare_finish)
        self.finish.drag_started.connect(lambda: self._set_dragging(True))
        self.finish.drag_finished.connect(lambda: self._set_dragging(False))

        self._white_auto = True                      # the White point row is automatic
        self._white_used = se.WHITE_PCT_SHOWN        # the percentile the last render used
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(lambda: self._request(show=True))
        self._commit_timer = QTimer(self)
        self._commit_timer.setSingleShot(True)
        self._commit_timer.timeout.connect(self._commit)
        self.stretch_combo.activated.connect(lambda _i: self._on_stretch_changed())
        self.color_combo.activated.connect(lambda _i: self._on_edit())
        self.auto_box.toggled.connect(self._on_auto_toggled)
        self.log_box.toggled.connect(self.levels.set_log)
        self.preset_combo.activated.connect(lambda _i: self._load_preset())
        self.preset_save.clicked.connect(self._save_preset)
        self.preset_delete.clicked.connect(self._delete_preset)
        self.levels.black_moved.connect(self._on_black_dragged)
        self.levels.sym_moved.connect(self._on_sym_dragged)
        self.levels.white_moved.connect(self._on_white_dragged)
        self.levels.drag_started.connect(lambda: self._set_dragging(True))
        self.levels.drag_finished.connect(lambda: self._set_dragging(False))
        ctx = Qt.ShortcutContext.WidgetWithChildrenShortcut
        for tab in (self, self.finish):
            QShortcut(QKeySequence('Ctrl+Z'), tab, activated=self.undo, context=ctx)
            QShortcut(QKeySequence('Ctrl+Y'), tab, activated=self.redo, context=ctx)
            QShortcut(QKeySequence('Ctrl+Shift+Z'), tab, activated=self.redo, context=ctx)
        self._refresh_presets()
        self._update_active()
        self._update_history_buttons()

    # ── state ───────────────────────────────────────────────────────────

    def _set_planet(self, on: bool) -> None:
        if on == self.planet:
            return
        self.planet = on
        self.finish.set_planet(on)
        if on:                                       # the saved looks go to the tab that is shown
            self.finish.lay.insertWidget(0, self.looks_bar)
        else:
            self._lay.insertWidget(1, self.looks_bar)

    def set_simple(self, on: bool) -> None:
        """Only strength, black, white and temperature, or everything. The rest keeps its values."""
        self.simple = bool(on)
        for w in (self.top_bar, self.looks_bar, self.levels):
            w.setVisible(not on)
        shown = _SIMPLE_KEYS if on else se.PARAM_KEYS
        for key, row in self.rows.items():
            self._grid.removeWidget(row)
            row.setVisible(key in shown)
        for i, key in enumerate(shown):              # two columns without gaps
            self._grid.addWidget(self.rows[key], i // 2, i % 2)
        self._show_lifted()

    def _show_lifted(self) -> None:
        """Simple has no *Auto-lift* box. While the lift sets the strength, its slider shows the
        lifted one (the same picture: the lift never goes below what is given), so moving it can
        take over from there (``_on_param``)."""
        eff = (self._last or {}).get('effective') or {}
        if not (self.simple and self.auto_box.isChecked() and eff.get('lifted') and 'ghs_b' in eff):
            return
        if self._dragging or self._commit_timer.isActive() or self._hist_i < 0:
            return
        self._show_param('ghs_b', eff['ghs_b'])
        self._update_labels()
        self._history[self._hist_i] = self.state_now()       # not a step of its own

    def params(self) -> dict:
        if self.planet:
            return {'sharpen': self.finish.sharpen.value(), 'finish': self.finish.state()}
        out = {k: r.value() for k, r in self.rows.items()}
        if self._white_auto:
            out['white_pct'] = None
        out['nebula_auto'] = self.auto_box.isChecked()
        out['finish'] = self.finish.state()
        return out

    def _say(self, text: str) -> None:
        for r in self._rows:
            r.status.setText(text)

    def _show_param(self, key: str, value: Optional[float]) -> None:
        """Put ``value`` in the row of ``key``. None is the automatic white point: the row then
        shows the percentile the last render used (``_on_live``) until the user moves it."""
        if key == 'white_pct':
            self._white_auto = value is None
            if value is None:
                value = self._white_used
        self.rows[key].set_value(float(value))

    def state_now(self) -> dict:
        """Everything the editor sets: the stretch, the colour mode, the parameters and the
        finishing."""
        if self.planet:
            return {'stretch': se.PLANET, 'color': 'preserve', **self.params()}
        return {'stretch': self.stretch_combo.currentText(), 'color': self.color_combo.currentText(),
                **self.params()}

    def load_state(self, state: dict) -> None:
        """Show ``state`` (``UIEvents.stretch_state``) in the controls without rendering. One
        without ``finish`` (saved before there was any) leaves the finishing as it is. Between
        a planet and a star field only the finishing is taken over."""
        if self.planet or state.get('stretch') == se.PLANET:
            if self.planet and 'sharpen' in state:
                self.finish.sharpen.set_value(float(state['sharpen']))
            if 'finish' in state:
                self.finish.load(state['finish'])
            return
        self.stretch_combo.setCurrentText(state.get('stretch', 'ghs'))
        self.color_combo.setCurrentText(state.get('color', 'preserve'))
        for k in self.rows:
            self._show_param(k, state.get(k, se.PARAM_DEFAULTS[k]))
        self.auto_box.blockSignals(True)
        self.auto_box.setChecked(bool(state.get('nebula_auto', True)))
        self.auto_box.blockSignals(False)
        if 'finish' in state:
            self.finish.load(state['finish'])
        self._update_active()
        self._update_labels()

    def _update_active(self) -> None:
        stretch = self.stretch_combo.currentText()
        used = se.controls_for(stretch)
        for k, row in self.rows.items():
            row.set_active(k in used)
        self.auto_box.setEnabled(stretch in se.GHS_FAMILY)
        self.levels.set_enabled_markers('black_sigma' in used, 'white_pct' in used,
                                        sym='ghs_sp' in used)

    def _update_labels(self) -> None:
        r = self.rows
        self.levels.set_marker_labels(black=f"{r['black_sigma'].value():.1f}σ",
                                      sym=f"{r['ghs_sp'].value():.2f}",
                                      white=f"{r['white_pct'].value():.2f}%")

    def sync(self, snap: dict) -> None:
        """Follow the UI snapshot: available once a run has finished with its picture kept."""
        info = snap.get('restretch')
        ok = info is not None and snap['run_status'] == 'ok'
        if not ok:
            if self.available:
                self.available = False
                self._shown_path = None
                self._last = None
                self._base = None
                self.levels.set_data(None, None, None, None)
                self.availability_changed.emit(False)
            return
        if self._shown_path != info['path']:
            self._shown_path = info['path']
            state = self.ui.stretch_state()
            if state is None:
                return
            state.setdefault('finish', None)
            self._set_planet(state.get('stretch') == se.PLANET)
            self._base = dict(state)
            self.finish.set_base(state['finish'])
            self.finish.curve.set_hist(None)
            self._white_used = se.WHITE_PCT_SHOWN
            self.load_state(state)
            if self.planet:
                self.finish.sharpen.set_base(self.finish.sharpen.value())
            for k, row in self.rows.items():
                row.set_base(row.value())
            self._history = [self.state_now()]
            self._hist_i = 0
            self._update_history_buttons()
            self._say('')
            self._last = None
            self.available = True
            self.availability_changed.emit(True)
            self._request(show=False)

    def refresh(self) -> None:
        """The picture changed under the editor (a Phase 4 step was switched): redo the levels."""
        if self.available:
            self._request(show=False)

    # ── edits ───────────────────────────────────────────────────────────

    def _schedule(self) -> None:
        self._timer.start(LIVE_DEBOUNCE_MS)

    def _on_edit(self) -> None:
        """Something the user changed: redraw soon, and make it an undo step after a pause."""
        self._sticky = False
        self._schedule()
        self._commit_timer.start(COMMIT_MS)

    def _on_param(self, key: str, value: float) -> None:
        if key == 'white_pct':
            self._take_over_core(value)
            self._white_auto = False
        eff = (self._last or {}).get('effective') or {}
        if key == 'ghs_b' and self.simple and self.auto_box.isChecked() and eff.get('lifted'):
            self.auto_box.setChecked(False)          # hands over the lift's strength and symmetry point
            self._show_param('ghs_b', value)         # and the strength just asked for
        self._update_labels()
        self._on_edit()

    def _take_over_core(self, white: float) -> None:
        """The user moves the white point while the automatic has set it to the target's core: the
        strength and symmetry point it chose with it are handed over too, or the picture jumps."""
        eff = (self._last or {}).get('effective') or {}
        if self._white_auto and self.auto_box.isChecked() and eff.get('core_white'):
            self.auto_box.setChecked(False)
            self._show_param('white_pct', white)

    def _on_stretch_changed(self) -> None:
        self._update_active()
        self._on_edit()

    def _on_auto_toggled(self, on: bool) -> None:
        if not on and self._last is not None:
            # hand over the strength and symmetry point the lift chose, so nothing jumps
            eff = self._last.get('effective') or {}
            for k in ('ghs_b', 'ghs_sp', 'white_pct'):
                if k in eff and not (k == 'white_pct' and eff[k] == se.WHITE_PCT_SHOWN):
                    self._show_param(k, eff[k])
            self._update_labels()
        self._on_edit()

    def _reset_param(self, key: str) -> None:
        if self._base is None:
            return
        self._show_param(key, self._base.get(key, se.PARAM_DEFAULTS[key]))
        self._update_labels()
        self._on_edit()

    def _axis_xs(self):
        """Black and white as sigmas above the sky, or None before the first render."""
        lv = self.levels
        if lv.black is None or lv.white is None:
            return None
        return float(se.from_axis(lv.black)), float(se.from_axis(lv.white))

    def _on_black_dragged(self, u: float) -> None:
        self.rows['black_sigma'].set_value(se.black_sigma_at(u))
        self._update_labels()
        self._on_edit()

    def _on_white_dragged(self, u: float) -> None:
        if self._last is None:
            return
        white = se.white_pct_at(u, self._last['lum'], self._last['med'], self._last['sigma'])
        self._take_over_core(white)
        self._show_param('white_pct', white)
        self._update_labels()
        self._on_edit()

    def _on_sym_dragged(self, u: float) -> None:
        xs = self._axis_xs()
        if xs is None or xs[1] <= xs[0]:
            return
        sp = (float(se.from_axis(u)) - xs[0]) / (xs[1] - xs[0])
        self.rows['ghs_sp'].set_value(sp)
        self._update_labels()
        self._on_edit()

    def _set_dragging(self, on: bool) -> None:
        """While a slider or marker is held, render a smaller copy; let go for the full one."""
        self._dragging = max(0, self._dragging + (1 if on else -1))
        if not on and self._dragging == 0:
            self._timer.stop()
            self._request(show=True)

    # ── undo / redo ─────────────────────────────────────────────────────

    def _commit(self) -> None:
        """Make the current settings an undo step (if they differ from the last one)."""
        if not self._history:
            return
        now = self.state_now()
        if self._history[self._hist_i] == now:
            return
        del self._history[self._hist_i + 1:]
        self._history.append(now)
        del self._history[:-HISTORY_MAX]
        self._hist_i = len(self._history) - 1
        self._update_history_buttons()

    def _update_history_buttons(self) -> None:
        for r in self._rows:
            r.undo_btn.setEnabled(self._hist_i > 0)
            r.redo_btn.setEnabled(0 <= self._hist_i < len(self._history) - 1)

    def _go_to(self, i: int) -> None:
        self._hist_i = max(0, min(i, len(self._history) - 1))
        self.load_state(self._history[self._hist_i])
        self._update_history_buttons()
        self._request(show=True)

    def undo(self) -> None:
        if not self.available:
            return
        self._commit_timer.stop()
        self._commit()                               # a change still waiting becomes a step first
        if self._hist_i > 0:
            self._go_to(self._hist_i - 1)

    def redo(self) -> None:
        if self.available and self._hist_i < len(self._history) - 1:
            self._go_to(self._hist_i + 1)

    # ── saved looks ─────────────────────────────────────────────────────

    @staticmethod
    def _presets() -> dict:
        from src.desktop_control import load_app_setting
        data = load_app_setting('stretch_presets', {})
        return data if isinstance(data, dict) else {}

    def _refresh_presets(self, select: str = '') -> None:
        self.preset_combo.clear()
        self.preset_combo.addItems(sorted(self._presets()))
        self.preset_combo.setCurrentIndex(self.preset_combo.findText(select) if select else -1)

    def _save_preset(self) -> None:
        from src.desktop_control import save_app_setting
        name, ok = QInputDialog.getText(self, _('Save look'), _('Name for this look:'),
                                        text=self.preset_combo.currentText())
        name = name.strip()
        if ok and name:
            presets = self._presets()
            presets[name] = self.state_now()
            save_app_setting('stretch_presets', presets)
            self._refresh_presets(select=name)

    def _load_preset(self) -> None:
        state = self._presets().get(self.preset_combo.currentText())
        if state is not None and self.available:
            self.load_state(state)
            self._on_edit()

    def _delete_preset(self) -> None:
        from src.desktop_control import save_app_setting
        presets = self._presets()
        if presets.pop(self.preset_combo.currentText(), None) is not None:
            save_app_setting('stretch_presets', presets)
            self._refresh_presets()

    def _on_reset(self) -> None:
        """The run's stretch again; the finishing is the other tab's to reset."""
        state = self.ui.reset_stretch()
        if state is not None:
            self._after_reset({**state, 'finish': self.finish.state()})

    def _on_reset_finish(self) -> None:
        if self._base is not None:
            self._after_reset({**self.state_now(), **{k: self._base[k] for k in se.PLANET_KEYS
                                                      if k in self._base}})

    def _after_reset(self, state: dict) -> None:
        self.load_state(state)
        self.leave_compare.emit()
        self._commit()
        self._request(show=True)

    # ── live rendering ──────────────────────────────────────────────────

    def _request(self, show: bool) -> None:
        if self.rm.is_running() or not self.available:
            return
        self._want_show = self._want_show or show
        if self._busy:
            self._pending = True
            return
        self._busy = True
        self._seq += 1
        seq, show = self._seq, self._want_show
        self._want_show = False
        now = self.state_now()
        params, stretch, color = self.params(), now['stretch'], now['color']
        max_dim = DRAG_DIM if self._dragging else FULL_DIM
        if show and not self._sticky:
            self._say(_('Rendering…'))
        box = self.visible_box() if show else None
        extra = {} if box is None else {'box': box}

        def bg() -> None:
            try:
                self._res.live.emit(seq, 'ok', self.ui.live_stretch(params, stretch, color, max_dim,
                                                                    **extra), show)
            except Exception as e:
                self._res.live.emit(seq, 'error', str(e), show)
        threading.Thread(target=bg, daemon=True).start()

    def _on_live(self, seq: int, status: str, value, show: bool) -> None:
        self._busy = False
        if not self.available:                 # a new run began while this rendered: drop it
            self._pending = False
            return
        if status == 'ok' and self.planet:
            self.finish.curve.set_hist(value.get('curve_hist'))
            if not self._sticky and not self._pending:
                self._say(_('Live preview is a reduced copy; Apply and save renders at full size.'))
            self._show_result(value, show)
        elif status == 'ok':
            self._last = value
            m = value['markers']
            eff = value.get('effective') or {}
            if (value.get('kw') or {}).get('white_pct') is None:      # an automatic render
                self._white_used = float(eff.get('white_pct', se.WHITE_PCT_SHOWN))
            if self._white_auto:
                self._show_param('white_pct', None)
                if self._base is not None and self._base.get('white_pct') is None:
                    self.rows['white_pct'].set_base(self._white_used)
                self._update_labels()
            sym = None
            if 'ghs_sp' in eff:
                xb, xw = float(se.from_axis(m['black'])), float(se.from_axis(m['white']))
                sym = float(se.to_axis(xb + float(eff['ghs_sp']) * (xw - xb)))
            self.levels.set_data(value['hist'], value['curve'], m['black'], m['white'], sym)
            self.levels.set_lum(value.get('lum'), value.get('med', 0.0), value.get('sigma', 1.0))
            self.finish.curve.set_hist(value.get('curve_hist'))
            self._show_lifted()
            lifted = self.auto_box.isChecked() and eff.get('lifted')
            core = self.auto_box.isChecked() and eff.get('core_white')
            used = se.controls_for(self.stretch_combo.currentText())
            self.levels.set_enabled_markers('black_sigma' in used, 'white_pct' in used,
                                            sym=('ghs_sp' in used) and not lifted and not core)
            reduced = _('Live preview is a reduced copy; Apply and save renders at full size.')
            if not self._sticky and not self._pending:
                self.finish.actions.status.setText(reduced)
            if self._sticky:
                pass
            elif lifted:
                self.status.setText(_('Auto-lift set strength {b:.1f} and symmetry {sp:.2f} for this '
                                      'nebula. Turn it off to set them yourself.',
                                      b=eff['ghs_b'], sp=eff['ghs_sp']))
            elif core:
                self.status.setText(_('The white point was raised to {w:.2f}% so the bright core keeps its '
                                      'detail. Move it to set it yourself.', w=eff['white_pct']))
            elif not self._pending:
                self.status.setText(reduced)
            self._show_result(value, show)
        else:
            self._say(_('Preview failed: {error}', error=value))
        if self._pending:
            self._pending = False
            self._request(show=False)

    def _show_result(self, value: dict, show: bool) -> None:
        if show and not self._pending and not self._peeking:
            self.leave_compare.emit()
            self.live_image.emit(value['jpeg'], _('Final (live preview)'))
            if value.get('part') is not None:
                self.live_part.emit(*value['part'])

    # ── hold to see the stretch the run used ────────────────────────────

    def peek(self, on: bool) -> None:
        """Show the run's own stretch while held (nothing is changed or kept); on release the
        current settings come back."""
        if not self.available or self._base is None:
            return
        self._peeking = on
        if not on:
            self._request(show=True)
            return
        base = dict(self._base)

        def bg() -> None:
            try:
                r = self.ui.live_stretch({k: base[k] for k in se.PARAM_KEYS + ('nebula_auto', 'finish', 'sharpen')
                                          if k in base}, base.get('stretch'), base.get('color'),
                                         FULL_DIM, persist=False)
                self._res.peek.emit('ok', r['jpeg'])
            except Exception as e:
                self._res.peek.emit('error', str(e))
        threading.Thread(target=bg, daemon=True).start()

    def _on_peek(self, status: str, value) -> None:
        if status == 'ok' and self._peeking:
            self.live_image.emit(value, _('Final (as the run made it)'))

    def _prepare_finish(self) -> None:
        """The *Finish* tab was opened: have ready what its first slider would wait for."""
        def bg() -> None:
            try:
                self.ui.prepare_finish()
            except Exception:                # the slider will say what is wrong
                _log.debug("finishing not prepared", exc_info=True)
        if self.available and not self.rm.is_running():
            threading.Thread(target=bg, daemon=True).start()

    # ── apply ───────────────────────────────────────────────────────────

    def _on_apply(self) -> None:
        if self.rm.is_running():
            return
        now = self.state_now()
        stretch, color, params = now['stretch'], now['color'], self.params()
        self._commit_timer.stop()
        self._commit()
        for r in self._rows:
            r.apply_btn.setEnabled(False)
        self._say(_('Rendering at full size…'))

        def bg() -> None:
            try:
                self._res.applied.emit('ok', self.ui.restretch(stretch, color, params))
            except Exception as e:
                self._res.applied.emit('error', str(e))
        threading.Thread(target=bg, daemon=True).start()

    def _on_applied(self, status: str, value) -> None:
        for r in self._rows:
            r.apply_btn.setEnabled(True)
        if not self.available:
            return
        if status == 'ok':
            self._sticky = True
            self._say(_('Saved {name}', name=os.path.basename(self._shown_path or '')))
            self.leave_compare.emit()
            self.image_ready.emit(value, 'final', _('Final (planetary)') if self.planet else
                                  _('Final ({stretch})', stretch=self.stretch_combo.currentText()))
        else:
            self._sticky = True
            self._say(_('Re-stretch failed: {error}', error=value))
