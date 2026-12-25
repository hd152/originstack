"""The *Sky archive* window (File menu): ``originstack.py archive`` with buttons, tables and the
light curve of the chosen star.

A window of its own because nothing in the Setup form applies: it works on finished stacks. The
work runs in a thread of this process (measuring stacks starts worker processes of its own);
signals bring its progress and result back. The database is opened anew by each task: SQLite
connections stay in the thread that made them."""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableView,
    QVBoxLayout,
)

from src.i18n import N_, _, shown
from src.qt_app.results_panel import HEADINGS, CurvePlot, ResultTable
from src.qt_app.widgets import set_role

_log = logging.getLogger("originstack")

# this window's own column headings (heading, decimals)
_HEADINGS = {
    'field': (N_('Field'), None), 'night_utc': (N_('Night (UT)'), None), 'amplitude': (N_('Change (mag)'), 2),
    'nights_seen': (N_('Nights'), None), 'nights_off': (N_('Nights off'), None), 'evidence': (N_('Evidence'), None),
    'known_as': (N_('Known as'), None), 'mag': (N_('Magnitude'), 1), 'snr': ('SNR', 0),
    'missing_on': (N_('Missing on (nights)'), None), 'seen_on': (N_('Seen on (nights)'), None),
    'asteroid': (N_('Asteroid'), None), 'predicted_v': (N_('Predicted mag'), 1),
    'stacks': (N_('Stacks'), None), 'first_night': (N_('First night'), None), 'last_night': (N_('Last night'), None),
    'telescope': (N_('Telescope'), None), 'file': (N_('File'), None), 'reason': (N_('Reason'), None),
}
HEADINGS.update({k: v for k, v in _HEADINGS.items() if k not in HEADINGS})
_WIDE = {'known_as': 330, 'field': 190, 'file': 420, 'reason': 420, 'asteroid': 150, 'telescope': 190,
         'night_utc': 130, 'evidence': 170}
_KINDS = {'changes': N_('two or more nights'), 'one night': N_('one night only'),
          'follows star width': N_('follows the blur')}


@dataclass
class Found:
    """What a task brings back: a table, the objects its rows stand for, and the words above it."""
    kind: str                               # 'changes', 'new', 'asteroids', 'fields', 'left'
    text: str
    columns: Sequence[str] = ()
    rows: List[tuple] = field(default_factory=list)
    things: List[Any] = field(default_factory=list)


class _Stopped(Exception):
    """The user cancelled."""


# ── the tasks: (open database, say(text, n, total), offline) -> Found ─────────────────────

def _object(row) -> str:
    return row['object'] or _('unnamed')


def holdings(db: sqlite3.Connection) -> Tuple[str, List[tuple], List[tuple]]:
    """(a sentence, the fields, the files left out) from the database alone."""
    from src import archive_search as search
    from src.archive_cli import night
    rows = []
    for g in sorted(search.fields(db), key=len, reverse=True):
        names = Counter(i['object'] for i in g if i['object'])
        days = sorted(i['start_jd'] for i in g)
        rows.append((names.most_common(1)[0][0] if names else _('unnamed'), len(g), night(days[0])[:10],
                     night(days[-1])[:10], g[0]['setup'] or ''))
    left = [(r['path'], r['problem']) for r in
            db.execute('SELECT path, problem FROM images WHERE problem IS NOT NULL ORDER BY path')]
    if not rows and not left:
        return _('The archive is empty. Add a folder with your finished stacks.'), [], []
    text = _('Stacks in the archive: {n}. Fields: {fields}.', n=sum(r[1] for r in rows), fields=len(rows))
    if left:
        text += ' ' + _('Files left out: {n}.', n=len(left))
    return text, rows, left


def find_changes(db, say, offline: bool, everything: bool = False) -> Found:
    from src import archive_search as search
    found, looked, _nights, stars = search.find_changes(
        db, lambda n, total: say(_('Comparing the nights…'), n, total))
    if not looked:
        return Found('changes', _('There is nothing to compare yet: a field needs stacks of at least {n} nights from the '
                                  'same telescope.', n=search.MIN_NIGHTS))
    sure = [c for c in found if c.kind == 'changes']
    listed = sorted(found, key=lambda c: list(_KINDS).index(c.kind)) if everything else sure
    asked = True
    if listed and not offline:
        say(_('Looking the stars up…'), 0, 0)
        asked = search.label_changes(listed)
    text = _('Stars that changed on two or more nights: {n} (of {stars} compared, in {fields} fields).', n=len(sure),
             stars=stars, fields=looked)
    if sure:
        text += ' ' + _('Not every one is real: in a trial on one telescope\'s stacks, about half of them were known '
                        'variable stars. Look at an unknown one in the pictures before you believe it.')
    if offline and listed:
        text += ' ' + _('Offline: known variable stars are not named.')
    elif not asked:
        text += ' ' + _('The index of variable stars did not answer for every field; try again later for the names.')
    cols = ('field', 'ra_deg', 'dec_deg', 'gaia_g', 'amplitude', 'nights_seen', 'nights_off') \
        + (('evidence',) if everything else ()) + ('known_as',)
    rows = [(c.field_name, c.ra, c.dec, c.g, c.amplitude, c.nights, c.deviating)
            + ((_(_KINDS[c.kind]),) if everything else ()) + (shown(c.label),) for c in listed]
    return Found('changes', text, cols, rows, listed)


def find_new(db, say, offline: bool) -> Found:
    from src import archive_search as search
    from src.archive_cli import night
    say(_('Comparing the nights…'), 0, 0)
    found, unchecked, asked = search.new_sources(db), 0, True
    if found:
        found, unchecked = search.check_pictures(
            db, found, lambda n, total: say(_('Checking the pictures: {n} of {total}…', n=n, total=total), n, total))
    if found and not offline:
        say(_('Looking the sources up…'), 0, 0)
        found, asked = search.label_new(found)
    text = _('Points of light that other nights of the same place do not show: {n}.', n=len(found))
    if unchecked:
        text += ' ' + _('Not judged: {n}, because their pictures are not there (is the drive connected?) or hold too '
                        'few good stars.', n=unchecked)
    if offline and found:
        text += ' ' + _('Offline: nothing was looked up, so known stars and asteroids are not named.')
    elif not asked:
        text += ' ' + _('Not every catalogue answered; try again before you believe a source is new.')
    rows = [(_object(s.image), night(s.image['start_jd']), s.ra, s.dec, s.mag, s.snr, len(s.absent), s.present,
             shown(s.label)) for s in found]
    return Found('new', text, ('field', 'night_utc', 'ra_deg', 'dec_deg', 'mag', 'snr', 'missing_on', 'seen_on',
                               'known_as'), rows, found)


def find_asteroids(db, say, offline: bool) -> Found:
    from src import archive_search as search
    from src.archive_cli import night
    say(_('Asking where the known asteroids were…'), 0, 0)
    found, missing = search.asteroids(
        db, not offline, lambda n, total: say(_('Asking where the known asteroids were: stack {n} of {total}…',
                                                n=n, total=total), n, total))
    text = _('Known asteroids found in the stacks: {n}.', n=len(found))
    if missing:
        text += ' ' + _('Stacks without a prediction yet: {n}. Try again to ask for them.', n=missing)
    rows = [(a.name, _object(a.image), night(a.image['start_jd']), a.mag, a.predicted_v, a.ra, a.dec, a.snr)
            for a in found]
    return Found('asteroids', text, ('asteroid', 'field', 'night_utc', 'mag', 'predicted_v', 'ra_deg', 'dec_deg', 'snr'),
                 rows, found)


def add_stacks(db, say, offline: bool, places: List[str]) -> Found:
    from src import sky_archive as sa
    say(_('Looking for stacks…'), 0, 0)
    paths = sa.find_stacks(places, check=lambda: say('', 0, 0))
    if not paths:
        return Found('fields', _('No finished linear stacks found there. Raw frames have to be stacked first.'))
    say(_('Measuring {n} stacks…', n=len(paths)), 0, 0)
    n = sa.add_all(db, paths, 0, None, offline,
                   lambda done, total, *_rest: say(_('Measured {n} of {total} stacks…', n=done, total=total), done, total))
    text = _('Added {added}, left out {left_out}, already there {known}.', **n)
    return Found('fields', text)


class ArchiveDialog(QDialog):
    _progress = Signal(str, int, int)
    _finished = Signal(str, object)                     # 'ok' | 'error' | 'cancelled', value

    def __init__(self, parent=None, busy: Optional[Callable[[], bool]] = None,
                 offline: Optional[Callable[[], bool]] = None, path: Optional[str] = None) -> None:
        super().__init__(parent)
        from src.sky_archive import default_path
        self.setWindowTitle(_('Sky archive'))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.path = path or default_path()
        self._busy = busy or (lambda: False)
        self._offline = offline or (lambda: False)
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._found = Found('fields', '')
        self._last_dir = ''

        lay = QVBoxLayout(self)
        intro = set_role(QLabel(_(
            'Measures every star of your finished stacks once and keeps them in a database on this computer. Then it '
            'can tell what changed between your nights. Linear stacks from any program will do (FITS, TIFF, XISF), also '
            'the Origin\'s own FinalStackedMaster.tiff.')), 'dim')
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.experimental = QLabel(_(
            'Experimental. Your pictures stay on this computer; only sky positions and times are sent, to look up stars '
            'and asteroids.'))
        self.experimental.setWordWrap(True)
        lay.addWidget(self.experimental)

        row = QHBoxLayout()
        self.folder_btn = self._button(row, _('Add a folder…'), self._pick_folder)
        self.files_btn = self._button(row, _('Add stacks…'), self._pick_files)
        row.addStretch(1)
        self.fields_btn = self._button(row, _('What it holds'), lambda: self.show_holdings('fields'))
        self.left_btn = self._button(row, _('Files left out'), lambda: self.show_holdings('left'))
        lay.addLayout(row)
        row = QHBoxLayout()
        self.changes_btn = self._button(row, _('Stars that changed'), self.search_changes)
        self.new_btn = self._button(row, _('New points of light'), lambda: self._run(find_new))
        self.asteroids_btn = self._button(row, _('Known asteroids'), lambda: self._run(find_asteroids))
        for b in (self.changes_btn, self.new_btn, self.asteroids_btn):
            set_role(b, 'accent')
        self.everything = QCheckBox(_('Also list the doubtful changes'))
        self.everything.setToolTip(_('Stars that were off on one night only, and stars whose brightness follows how '
                                     'blurred the night was (close pairs, galaxies).'))
        row.addWidget(self.everything)
        row.addStretch(1)
        lay.addLayout(row)

        row = QHBoxLayout()
        self.message = QLabel('')
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.message, 1)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(180)
        row.addWidget(self.bar)
        self.cancel_btn = self._button(row, _('Cancel'), lambda: self.stop())
        lay.addLayout(row)

        self.split = QSplitter(Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        self.table = QTableView()
        self.model = ResultTable(self)
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.selectionModel().currentRowChanged.connect(lambda _a, _b: self._picked())
        self.split.addWidget(self.table)
        self.plot = CurvePlot()
        self.plot.setAccessibleName(_('The brightness of the chosen star, night by night'))
        self.split.addWidget(self.plot)
        self.split.setSizes([360, 260])
        lay.addWidget(self.split, 1)

        row = QHBoxLayout()
        self.save_btn = self._button(row, _('Save the table…'), self._save_table)
        self.copy_btn = self._button(row, _('Copy the position'), self._copy_position)
        self.show_btn = self._button(row, _('Show the stack in its folder'), self._show_in_folder)
        row.addStretch(1)
        self._button(row, _('Close'), self.close)
        lay.addLayout(row)

        self._progress.connect(self._on_progress)
        self._finished.connect(self._on_finished)
        self.resize(1040, 820)
        self.show_holdings('fields')

    @staticmethod
    def _button(row: QHBoxLayout, text: str, does: Callable[[], Any]) -> QPushButton:
        b = QPushButton(text)
        b.setAutoDefault(False)
        b.clicked.connect(lambda _checked=False: does())
        row.addWidget(b)
        return b

    # ── adding ──────────────────────────────────────────────────────────

    def suggest_folder(self, folder: str) -> None:
        """Where the folder dialog starts: the main window's folder."""
        if folder and os.path.isdir(folder):
            self._last_dir = folder

    def _pick_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, _('Folder with finished stacks'), self._last_dir)
        if path:
            self._last_dir = path
            self.add([path])

    def _pick_files(self) -> None:
        paths, _f = QFileDialog.getOpenFileNames(self, _('Add stacks…'), self._last_dir,
                                                 'FITS, TIFF, XISF (*.fits *.fit *.fts *.fz *.tif *.tiff *.xisf)')
        if paths:
            self._last_dir = os.path.dirname(paths[0])
            self.add(paths)

    def add(self, places: List[str]) -> None:
        if self._busy():
            self.message.setText(_('Wait until the stacking run has finished.'))
            return
        self._run(add_stacks, places=[os.path.normpath(p) for p in places])

    def search_changes(self) -> None:
        self._run(find_changes, everything=self.everything.isChecked())

    # ── what is in it ───────────────────────────────────────────────────

    def show_holdings(self, which: str, before: str = '') -> None:
        """The list of fields, or of the files left out; ``before`` is said first."""
        from src.sky_archive import CannotUse, open_archive
        text, rows, left = _('The archive is empty. Add a folder with your finished stacks.'), [], []
        if os.path.exists(self.path):                   # looking must not create it
            try:
                with closing(open_archive(self.path)) as db:
                    text, rows, left = holdings(db)
            except (CannotUse, sqlite3.Error, OSError) as e:
                text = _('The archive cannot be read: {error}', error=e)
        self._have, self._left = bool(rows), bool(left)
        if which == 'left':
            found = Found('left', text, ('file', 'reason'), left)
        else:
            found = Found('fields', text, ('field', 'stacks', 'first_night', 'last_night', 'telescope'), rows)
        found.text = f'{before} {text}'.strip()
        self._show(found)

    def _show(self, found: Found) -> None:
        self._found = found
        self.message.setText(found.text)
        head = self.table.horizontalHeader()
        head.blockSignals(True)                         # strongest first until a heading is clicked
        head.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        head.blockSignals(False)
        # the table takes anything with columns and rows
        self.model.set_result(found if found.columns else None)
        for c, name in enumerate(found.columns):
            self.table.setColumnWidth(c, _WIDE.get(name, max(84, head.sectionSizeHint(c))))
        self.plot.setVisible(found.kind == 'changes' and bool(found.rows))
        if found.rows and found.things:
            self.table.selectRow(0)
        self._picked()
        self._sync()

    def _thing(self) -> Any:
        """What the chosen row stands for, or None."""
        rows = self.table.selectionModel().selectedRows()
        if not rows or not self._found.things:
            return None
        return self._found.things[self.model.order[rows[0].row()]]

    def _picked(self) -> None:
        thing = self._thing()
        self.copy_btn.setEnabled(thing is not None)
        self.show_btn.setEnabled(thing is not None and hasattr(thing, 'image'))
        if self._found.kind != 'changes' or thing is None:
            self.plot.clear()
            return
        from src.archive_cli import night
        first = thing.curve[0][0]
        self.plot.set_data([j - first for j, _m, _s in thing.curve], [m for _j, m, _s in thing.curve],
                           [s for _j, _m, s in thing.curve], inverted=True,
                           title=_('{name}: magnitudes from its usual brightness, brighter is up',
                                   name=f'RA {thing.ra:.5f} Dec {thing.dec:+.5f}'),
                           x_label=_('Days since {date}', date=night(first)[:10]),
                           tips=[f'{night(j)} UT\n{m:+.2f} ± {s:.2f}' for j, m, s in thing.curve])

    def _copy_position(self) -> None:
        thing = self._thing()
        if thing is not None:
            QGuiApplication.clipboard().setText(f'{thing.ra:.5f} {thing.dec:+.5f}')

    def _show_in_folder(self) -> None:
        thing = self._thing()
        if thing is not None and hasattr(thing, 'image'):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(thing.image['path'])))

    def _save_table(self) -> None:
        from src import archive_cli as cli
        makers = {'changes': cli.changes_table, 'new': cli.new_table, 'asteroids': cli.asteroid_table}
        if self._found.kind not in makers:
            return
        path, _f = QFileDialog.getSaveFileName(self, _('Save the table…'),
                                               os.path.join(self._last_dir, f'sky_archive_{self._found.kind}.csv'),
                                               'CSV (*.csv)')
        if path:
            try:
                cli.write_csv(path, *makers[self._found.kind](self._found.things))
            except OSError as e:
                self.message.setText(_('The table could not be saved: {error}', error=e))

    # ── the work ────────────────────────────────────────────────────────

    def running(self) -> bool:
        return self._thread is not None

    def _sync(self) -> None:
        on = self.running()
        for b in (self.folder_btn, self.files_btn):
            b.setEnabled(not on)
        for b in (self.fields_btn, self.changes_btn, self.new_btn, self.asteroids_btn, self.everything):
            b.setEnabled(not on and self._have)
        self.left_btn.setEnabled(not on and self._left)
        self.bar.setVisible(on)
        self.cancel_btn.setVisible(on)
        self.cancel_btn.setEnabled(on and not self._cancel.is_set())
        self.save_btn.setEnabled(not on and bool(self._found.things))

    def _run(self, task: Callable[..., Found], **options) -> None:
        if self.running():
            return
        self._cancel = cancel = threading.Event()
        offline, path = bool(self._offline()), self.path
        self.bar.setRange(0, 0)

        def say(text: str, n: int, total: int) -> None:
            if cancel.is_set():
                raise _Stopped
            if text:
                self._emit(self._progress, text, n, total)

        def bg() -> None:
            from src.sky_archive import CannotUse, open_archive
            try:
                with closing(open_archive(path)) as db:
                    self._emit(self._finished, 'ok', task(db, say, offline, **options))
            except _Stopped:
                self._emit(self._finished, 'cancelled', None)
            except (CannotUse, sqlite3.Error) as e:
                self._emit(self._finished, 'error', str(e))
            except Exception as e:
                _log.exception("sky archive failed")
                self._emit(self._finished, 'error', f'{type(e).__name__}: {e}')
        self._thread = threading.Thread(target=bg, name='sky-archive', daemon=True)
        self._sync()
        self._thread.start()

    @staticmethod
    def _emit(signal, *values) -> None:
        try:
            signal.emit(*values)
        except RuntimeError:                            # the window is gone
            _log.debug("sky archive: window closed before the result", exc_info=True)

    def stop(self, wait: float = 0.0) -> None:
        """Cancel; the stacks being measured are finished first."""
        thread = self._thread
        if thread is None:
            return
        self._cancel.set()
        self.message.setText(_('Cancelling…'))
        self._sync()
        if wait > 0:
            thread.join(wait)

    def _on_progress(self, text: str, n: int, total: int) -> None:
        if self._cancel.is_set():
            return
        self.bar.setRange(0, total)
        self.bar.setValue(n)
        self.message.setText(text)

    def _on_finished(self, status: str, value) -> None:
        self._thread = None
        if status == 'ok' and value.kind != 'fields':
            self._show(value)
        elif status == 'ok':
            self.show_holdings('fields', before=value.text)
        elif status == 'cancelled':
            self.show_holdings('fields', before=_('Cancelled. What was measured so far is kept.'))
        else:
            self.message.setText(_('That did not work: {error}', error=value))
        self._sync()

    def reject(self) -> None:                           # Esc, and QDialog's own close
        self.stop()
        super().reject()
