"""Report asteroids to the Minor Planet Center: the first-time guide.

With an observatory code it fills in the field check's two fields and says what to do with the
report. Without one it follows the MPC's request rules (``src.mpc_report``): which asteroids of
the sessions stacked so far count, what each still lacks, and the one file to send. Nothing is
sent from here."""
from __future__ import annotations

import os
import threading
from typing import List

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src import camera_choice, mpc_report
from src.i18n import N_, _
from src.qt_app import theme
from src.qt_app.widgets import NoWheelComboBox, set_role

SETTING_KEY = 'mpc'
STATES = {
    'ready': N_('Ready'),
    'nights': N_('Needs a second night'),
    'positions': N_('Needs three clear positions a night'),
    'magnitude': N_('Needs a magnitude on each night'),
    'bright': N_('Too bright: must be fainter than 16'),
    'not_nea': N_('Not a near-Earth asteroid'),
    'unnumbered': N_('Not numbered yet'),
}


def _text(text: str, dim: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    return set_role(lab, 'dim') if dim else lab


def _link(url: str, text: str) -> QLabel:
    lab = QLabel(f'<a href="{url}" style="color: {theme.ACCENT2}">{text}</a>')
    lab.setOpenExternalLinks(True)
    return lab


class MpcDialog(QDialog):
    _scanned = Signal(int, object)

    def __init__(self, model, parent=None):
        super().__init__(parent)
        from src.desktop_control import load_app_setting
        self.model = model
        self.sessions: list = []
        self.rows: List[mpc_report.Progress] = []
        self._scan = 0
        saved = load_app_setting(SETTING_KEY, {})
        saved = saved if isinstance(saved, dict) else {}
        self.setWindowTitle(_('Report asteroids to the Minor Planet Center'))
        outer = QVBoxLayout(self)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        lay = QVBoxLayout(body)
        area.setWidget(body)
        outer.addWidget(area, 1)

        lay.addWidget(_text(_(
            'The Minor Planet Center (MPC) collects asteroid and comet positions from observers '
            'everywhere. The field check measures them on your frames; you send the file yourself.')))
        cam = camera_choice.chosen()
        self.dwarf_note = _text(_(
            'DWARF frames cannot be used yet: their headers hold local time, not the UTC the MPC needs.'))
        self.dwarf_note.setVisible(cam is not None and cam.key == 'dwarf')
        lay.addWidget(self.dwarf_note)

        form = QFormLayout()
        self.observer = QLineEdit(str(model.get('mpc_observer') or saved.get('observer') or ''))
        self.observer.setPlaceholderText('J. R. Smith')
        self.observer.setToolTip(_('Initials, each with a point and a space, then your surname.'))
        form.addRow(_('Your name'), self.observer)
        lay.addLayout(form)

        code = str(model.get('mpc_code') or saved.get('code') or '')
        self.has_code = QRadioButton(_('I have an observatory code'))
        self.no_code = QRadioButton(_('I do not have a code yet'))
        (self.has_code if code else self.no_code).setChecked(True)
        lay.addWidget(self.no_code)
        lay.addWidget(self.has_code)
        lay.addWidget(self._build_code_page(code))
        lay.addWidget(self._build_request_page(saved))
        lay.addStretch(1)

        row = QHBoxLayout()
        self.hint = _text('', dim=True)
        row.addWidget(self.hint, 1)
        close = QPushButton(_('Close'))
        close.clicked.connect(self.reject)
        row.addWidget(close)
        self.apply_btn = QPushButton(_('Set up the field check'))
        self.apply_btn.setToolTip(_('Switches to Science, ticks "What changed?" and fills in your '
                                    'name and code.'))
        self.apply_btn.setDefault(True)
        self.apply_btn.clicked.connect(self._apply)
        row.addWidget(self.apply_btn)
        outer.addLayout(row)

        self._scanned.connect(self._on_scanned)
        self.has_code.toggled.connect(lambda _on: self._sync())
        for w in (self.observer, self.code, self.site, self.altitude):
            w.textChanged.connect(lambda _t: self._sync())
        self.folder.editingFinished.connect(self.scan)
        self.resize(640, 700)
        self._sync()
        self.scan()

    # ── the two pages ───────────────────────────────────────────────────

    def _build_code_page(self, code: str) -> QWidget:
        page = self.code_page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(22, 0, 0, 0)
        form = QFormLayout()
        self.code = QLineEdit(code)
        self.code.setMaxLength(4)
        self.code.setMaximumWidth(90)
        form.addRow(_('MPC observatory code'), self.code)
        lay.addLayout(form)
        lay.addWidget(_text(_(
            'Stack a session with the field check on. When it measures an asteroid at least twice, '
            'a report ending in _mpc_ades.psv is saved beside the stack.')))
        lay.addWidget(_text(_(
            'Before you send it, tick Findings above the picture and look at every object: report '
            'only what you can clearly see. Then test the file, and upload it.')))
        links = QHBoxLayout()
        links.addWidget(_link(mpc_report.URL_TEST, _('Test a file')))
        links.addWidget(_link(mpc_report.URL_SUBMIT, _('Upload a file')))
        links.addStretch(1)
        lay.addLayout(links)
        return page

    def _build_request_page(self, saved: dict) -> QWidget:
        page = self.request_page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(22, 0, 0, 0)
        lay.addWidget(_text(_(
            'The MPC gives you a code once you send one file with ten numbered near-Earth asteroids '
            'fainter than magnitude 16, each measured on two nights. Comets and other asteroids do '
            'not count. A session usually covers one of the ten, so plan for many nights.')))
        links = QHBoxLayout()
        links.addWidget(_link(mpc_report.URL_CODE_RULES, _("The MPC's rules")))
        links.addWidget(_link(mpc_report.URL_TARGETS, _('Find asteroids to observe')))
        links.addStretch(1)
        lay.addLayout(links)
        lay.addWidget(_text(_('Stack each session with the field check on, and keep the results '
                              'under one folder:')))
        row = QHBoxLayout()
        self.folder = QLineEdit(str(saved.get('folder') or ''))
        self.folder.setAccessibleName(_('Folder with your stacks'))
        self.folder.setPlaceholderText(_('Folder with your stacks'))
        row.addWidget(self.folder, 1)
        browse = QPushButton(_('Choose…'))
        browse.clicked.connect(self._choose_folder)
        row.addWidget(browse)
        lay.addLayout(row)
        self.count = QLabel('')
        self.count.setWordWrap(True)
        lay.addWidget(self.count)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([_('Asteroid'), _('Magnitude'), _('Nights'), _('Status')])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 180)
        self.table.setMinimumHeight(130)
        lay.addWidget(self.table, 1)

        lay.addWidget(_text(_(
            'Where the telescope stood, the same place every night. It goes in the file, which the '
            'MPC may publish, and is kept on this computer.')))
        form = QFormLayout()
        self.site = QLineEdit(str(saved.get('site') or ''))
        self.site.setPlaceholderText('40.712345, -74.012345')
        self.site.setToolTip(_('In Google Maps, right-click the spot and click the coordinates to '
                               'copy them. At least five decimals.'))
        form.addRow(_('Coordinates'), self.site)
        alt = QHBoxLayout()
        # empty until typed: a height of 0 m nobody chose would go to the MPC as the site's
        self.altitude = QLineEdit(str(saved.get('altitude') or ''))
        self.altitude.setValidator(QIntValidator(-450, 9000, self))
        self.altitude.setMaximumWidth(70)
        self.altitude.setToolTip(_('Height above sea level, in metres. Google Earth shows it.'))
        alt.addWidget(self.altitude)
        alt.addWidget(QLabel('m'))
        alt.addWidget(QLabel(_('Read from')))
        self.source = NoWheelComboBox()
        self.source.addItems(list(mpc_report.SOURCES))
        self.source.setCurrentIndex(max(0, self.source.findText(str(saved.get('source') or ''))))
        alt.addWidget(self.source)
        alt.addStretch(1)
        form.addRow(_('Altitude'), alt)
        lay.addLayout(form)
        row = QHBoxLayout()
        self.save_btn = QPushButton(_('Save the request file…'))
        self.save_btn.clicked.connect(self._save_request)
        row.addWidget(self.save_btn)
        row.addWidget(_link(mpc_report.URL_TEST, _('Test a file')))
        row.addWidget(_link(mpc_report.URL_SUBMIT, _('Upload a file')))
        row.addWidget(_link(mpc_report.URL_CODE_FORM, _('Request form')))
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(_text(_(
            'Look at every asteroid under Findings first. Upload the file, wait for the email with '
            'the submission ID, then fill in the request form the same day, with the same email '
            'address and the same coordinates.')))
        self.status = _text('', dim=True)
        lay.addWidget(self.status)
        return page

    # ── state ───────────────────────────────────────────────────────────

    def ready(self) -> int:
        return sum(p.state == 'ready' for p in self.rows)

    def _sync(self) -> None:
        with_code = self.has_code.isChecked()
        self.code_page.setVisible(with_code)
        self.request_page.setVisible(not with_code)
        name = mpc_report.valid_name(self.observer.text())
        code = mpc_report.valid_code(self.code.text())
        self.apply_btn.setEnabled(name and (code or not with_code))
        hint = ''
        if self.observer.text().strip() and not name:
            hint = _('Write your name as initials and surname, with spaces: J. R. Smith')
        elif with_code and self.code.text().strip() and not code:
            hint = _('An observatory code has three or four letters and digits.')
        elif not with_code and self.site.text().strip() and mpc_report.parse_site(self.site.text()) is None:
            hint = _('These coordinates are not understood, or not precise enough.')
        self.hint.setText(hint)
        self.save_btn.setEnabled(name and self.ready() >= mpc_report.NEEDED_OBJECTS
                                 and mpc_report.parse_site(self.site.text()) is not None
                                 and self.altitude.hasAcceptableInput())

    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, _('Folder with your stacks'), self.folder.text())
        if path:
            self.folder.setText(os.path.normpath(path))
            self.scan()

    def scan(self) -> None:
        """Read the field checks under the folder, on a background thread."""
        self._scan += 1
        scan, folder = self._scan, self.folder.text().strip()
        if not os.path.isdir(folder):
            self._on_scanned(scan, [])
            return
        self.count.setText(_('Reading…'))

        def bg() -> None:
            try:
                found = mpc_report.collect(folder, stop=lambda: scan != self._scan)
            except Exception:
                found = []
            try:
                self._scanned.emit(scan, found)
            except RuntimeError:             # the window closed meanwhile
                pass
        threading.Thread(target=bg, name='mpc-scan', daemon=True).start()

    def _on_scanned(self, scan: int, sessions: list) -> None:
        if scan != self._scan:
            return
        self.sessions = mpc_report.one_telescope(sessions)
        self.rows = mpc_report.progress(self.sessions)
        self.table.setRowCount(len(self.rows))
        for i, p in enumerate(self.rows):
            for c, text in enumerate((p.name, '' if p.mag is None else f'{p.mag:.1f}',
                                      str(len(p.nights)), _(STATES[p.state]))):
                item = QTableWidgetItem(text)
                if c in (1, 2):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, c, item)
        self.table.setVisible(bool(self.rows))
        if not self.folder.text().strip():
            self.count.setText('')
        elif not self.rows:
            self.count.setText(_('No measured asteroids here yet. Sessions stacked with an earlier '
                                 'version must be stacked again.'))
        else:
            self.count.setText(_('{n} of {needed} asteroids ready', n=self.ready(),
                                 needed=mpc_report.NEEDED_OBJECTS))
        self._sync()

    # ── results ─────────────────────────────────────────────────────────

    def _save_request(self) -> None:
        start = os.path.join(self.folder.text().strip(), mpc_report.REQUEST_NAME)
        path, _filter = QFileDialog.getSaveFileName(self, _('Save the request file…'), start,
                                                    'ADES PSV (*.psv)')
        if path:
            self.write_request(path)

    def write_request(self, path: str) -> None:
        site = mpc_report.parse_site(self.site.text())
        try:
            if site is None:
                raise ValueError(_('These coordinates are not understood, or not precise enough.'))
            mpc_report.write_request(path, self.sessions, self.observer.text(), mpc_report.site_line(
                site[0], site[1], int(self.altitude.text()), self.source.currentText()))
        except (OSError, ValueError) as e:
            self.status.setText(_('Not saved: {error}', error=e))
            return
        self.status.setText(_('Saved {name}', name=os.path.basename(path)))

    def _apply(self) -> None:
        self.model.set_app_mode('science')
        if not self.model.science_on('changes'):
            self.model.toggle_science('changes')
        self.model.set('mpc_observer', self.observer.text().strip())
        self.model.set('mpc_code', self.code.text().strip().upper() if self.has_code.isChecked() else '')
        self.accept()

    def done(self, result: int) -> None:
        """However it closes: keep the answers, and stop reading the folder."""
        from src.desktop_control import save_app_setting
        self._scan += 1
        save_app_setting(SETTING_KEY, {
            'observer': self.observer.text().strip(),
            'code': self.code.text().strip().upper() if self.has_code.isChecked() else '',
            'folder': self.folder.text().strip(), 'site': self.site.text().strip(),
            'altitude': self.altitude.text().strip(), 'source': self.source.currentText()})
        super().done(result)
