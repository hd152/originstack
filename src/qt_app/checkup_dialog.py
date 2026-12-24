"""The *Check a picture* window (File menu, and *Check this picture* under a finished one):
``src/checkup.py`` on a stack or picture from any program, with its findings shown here.

A window of its own because the picture need not have anything to do with the session in Setup. The
checks run in a thread of this process (seconds; there is no cancel, closing the window drops the
result). Nothing is written unless *Save report* is pressed. The findings are in English."""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.i18n import _, current_language
from src.qt_app.widgets import NoWheelComboBox, set_role

_log = logging.getLogger("originstack")

_COLUMN = 720                    # px: the width of the findings, text and pictures alike
_FILTER = '(*.jpg *.jpeg *.png *.fits *.fit *.fts *.fz *.tif *.tiff *.xisf)'


@dataclass
class Checked:
    """A finished check: what the window shows, and the page to save. Not the picture itself,
    which can be a gigabyte."""
    path: str
    results: List[Any]
    notes: List[str]
    whole: Optional[Tuple[Any, str]]
    crops: Dict[str, List[Tuple[Any, str]]]
    page: str
    data: Dict[str, Any]


def run_check(path: str, kind: str, telescope: str, own_run: bool, offline: bool) -> Checked:
    """The whole check, off the GUI thread."""
    from src import checkup, checkup_report
    pic, notes = (checkup.load_run_picture(path, offline) if own_run else
                  checkup.load_picture(path, kind, telescope, offline))
    results = checkup.run_checks(pic)
    figures = checkup_report.draw_figures(results, pic)
    title = os.path.basename(path)
    return Checked(path, results, notes, figures[0], figures[1],
                   checkup_report.render_html(results, figures, title, notes),
                   checkup_report.report_data(results, pic, title, notes))


def can_check(path: str) -> bool:
    from src.checkup import PICTURE_EXTS
    from src.stack_input import is_stack_file
    return os.path.isfile(path) and (path.lower().endswith(PICTURE_EXTS) or is_stack_file(path))


def _pixmap(im, ratio: float) -> QPixmap:
    im = im.convert('RGB')
    q = QImage(im.tobytes(), im.width, im.height, 3 * im.width, QImage.Format.Format_RGB888)
    pm = QPixmap.fromImage(q)                         # copies: ``im``'s bytes may go
    width = min(_COLUMN, im.width)
    pm = pm.scaledToWidth(round(width * ratio), Qt.TransformationMode.SmoothTransformation)
    pm.setDevicePixelRatio(ratio)
    return pm


class CheckupDialog(QDialog):
    _finished = Signal(int, str, object)              # request, 'ok' | 'error', value

    def __init__(self, parent=None, busy: Optional[Callable[[], bool]] = None,
                 offline: Optional[Callable[[], bool]] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(_('Check a picture'))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setAcceptDrops(True)
        self._busy = busy or (lambda: False)
        self._offline = offline or (lambda: False)
        self._thread: Optional[threading.Thread] = None
        self._seq = 0
        self._own_run = False                         # the picture came from *Check this picture*
        self._next = False                            # asked again while a check was running
        self.result_: Optional[Checked] = None

        lay = QVBoxLayout(self)
        intro = set_role(QLabel(_(
            'Shows the three things most worth fixing in a picture from any program: a JPEG or PNG, or better, '
            'the linear stack (FITS, TIFF, XISF). The picture stays on this computer.')), 'dim')
        intro.setWordWrap(True)
        lay.addWidget(intro)

        row = QHBoxLayout()
        self.path = QLineEdit()
        self.path.setReadOnly(True)
        self.path.setAcceptDrops(False)               # the window takes the drop
        self.path.setPlaceholderText(_('Choose a picture, or drop one here'))
        self.path.setAccessibleName(_('Picture to check'))
        self.browse_btn = set_role(QPushButton(_('Choose a picture…')), 'accent')
        self.browse_btn.clicked.connect(self._pick)
        row.addWidget(self.path, 1)
        row.addWidget(self.browse_btn)
        lay.addLayout(row)

        row = QHBoxLayout()
        self.telescope = self._combo(row, _('Telescope'), (
            ('auto', _('As the file says')), ('origin', 'Celestron Origin'), ('seestar', 'ZWO Seestar'),
            ('dwarf', 'DWARF'), ('other', _('Another telescope'))))
        self.kind = self._combo(row, _('Kind of picture'), (
            ('auto', _('Work it out')), ('linear', _('Linear stack')), ('finished', _('Finished picture'))))
        self.again_btn = QPushButton(_('Check again'))
        self.again_btn.setAutoDefault(False)
        self.again_btn.clicked.connect(self._check_again)
        row.addWidget(self.again_btn)
        row.addStretch(1)
        lay.addLayout(row)

        self.message = QLabel('')
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.message)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 0)
        lay.addWidget(self.bar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        lay.addWidget(self.scroll, 1)

        row = QHBoxLayout()
        self.save_btn = QPushButton(_('Save report…'))
        self.save_btn.setToolTip(_('Saves the findings and all measurements as a web page.'))
        self.save_btn.setAutoDefault(False)
        self.save_btn.clicked.connect(self._save)
        close = QPushButton(_('Close'))
        close.setAutoDefault(False)
        close.clicked.connect(self.close)
        row.addWidget(self.save_btn)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)
        self._finished.connect(self._on_finished)
        self.resize(_COLUMN + 90, 860)
        self._show_result(None)
        self._sync()

    def _combo(self, row: QHBoxLayout, text: str, choices) -> NoWheelComboBox:
        label, box = QLabel(text), NoWheelComboBox()
        for value, name in choices:
            box.addItem(name, value)
        label.setBuddy(box)
        row.addWidget(label)
        row.addWidget(box)
        return box

    # ── the check ───────────────────────────────────────────────────────

    def running(self) -> bool:
        return self._thread is not None

    def _sync(self) -> None:
        on = self.running()
        self.bar.setVisible(on)
        self.browse_btn.setEnabled(not on)
        self.again_btn.setEnabled(not on and bool(self.path.text()))
        self.save_btn.setEnabled(not on and self.result_ is not None)

    def _pick(self) -> None:
        start = os.path.dirname(self.path.text())
        path, _f = QFileDialog.getOpenFileName(self, _('Choose a picture'), start, _('Pictures and stacks') + ' ' + _FILTER)
        if path:
            self.check(path)

    def _check_again(self) -> None:
        # a telescope or kind chosen here must count, so the picture is taken as any other file
        own = self._own_run and self.telescope.currentData() == self.kind.currentData() == 'auto'
        self.check(self.path.text(), own_run=own)

    def check(self, path: str, own_run: bool = False) -> None:
        """Check ``path``. ``own_run``: the picture of an OriginStack run, read with the linear
        stack beside it."""
        path = os.path.normpath(path)
        if path != self.path.text():                  # another picture: the last one's answers do not apply
            self.telescope.setCurrentIndex(0)
            self.kind.setCurrentIndex(0)
        self.path.setText(path)
        self._own_run = own_run
        self._seq += 1
        self.result_ = None
        self._show_result(None)
        if self._busy():
            self.message.setText(_('Wait until the stacking run has finished.'))
            self._sync()
            return
        self.message.setText(_('Checking {name}…', name=os.path.basename(path)))
        if self.running():
            self._next = True                         # started when the running one ends
            return
        self._start()

    def _start(self) -> None:
        self._next = False
        seq, job = self._seq, (self.path.text(), self.kind.currentData(), self.telescope.currentData(),
                               self._own_run, bool(self._offline()))

        def bg() -> None:
            try:
                answer = ('ok', run_check(*job))
            except (OSError, ValueError) as e:        # says what is wrong with the file
                answer = ('error', str(e))
            except Exception as e:
                _log.exception('picture check failed')
                answer = ('error', f'{type(e).__name__}: {e}')
            try:
                self._finished.emit(seq, *answer)
            except RuntimeError:                      # the window is gone
                _log.debug('picture check: window closed before the result', exc_info=True)
        self._thread = threading.Thread(target=bg, name='picture-check', daemon=True)
        self._sync()
        self._thread.start()

    def _on_finished(self, seq: int, status: str, value) -> None:
        self._thread = None
        if self._next:
            self._start()
            return
        if seq == self._seq:
            if status == 'ok':
                self.result_ = value
                self.message.setText('' if current_language() == 'en' else
                                     _('The findings are in English for now.'))
                self._show_result(value)
            else:
                self.message.setText(_('The picture could not be checked: {error}', error=value))
        self._sync()

    # ── the findings ────────────────────────────────────────────────────

    def _show_result(self, res: Optional[Checked]) -> None:
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setSpacing(8)

        def text(s: str, role: str = '') -> None:
            w = QLabel(s)
            w.setTextFormat(Qt.TextFormat.PlainText)
            w.setWordWrap(True)
            w.setMaximumWidth(_COLUMN)
            w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lay.addWidget(set_role(w, role) if role else w)

        def heading(s: str) -> None:
            lay.addSpacing(16)
            text(s, 'title')

        def picture(fig: Tuple[Any, str], name: str) -> None:
            w = QLabel()
            w.setPixmap(_pixmap(fig[0], self.devicePixelRatioF()))
            w.setAccessibleName(name)
            lay.addWidget(w)
            if fig[1]:
                text(fig[1], 'dim')
        if res is not None:
            from src.checkup_report import TOP
            probs = [r for r in res.results if r.status == 'problem']
            if res.whole is not None:
                picture(res.whole, os.path.basename(res.path))
            if not probs:
                heading(_('Nothing stands out that needs fixing'))
            for i, r in enumerate(probs[:TOP], 1):
                heading(f'{i}. {r.text}')
                text(_('Fix: {advice}', advice=r.fix), 'changed')
                if r.guess:
                    text(_('Not certain: {reason}', reason=r.guess), 'dim')
                for fig in res.crops.get(r.key, ()):
                    picture(fig, r.name)
            for title, rows in (
                    (_('Already good'), [r.text for r in res.results if r.status == 'good']),
                    (_('Can wait'), [f'{r.text} {r.fix}' for r in probs[TOP:]]),
                    (_('Not checked'), [f'{r.name}: {r.text}' for r in res.results if r.status == 'unknown']),
                    (_('About this check'), res.notes)):
                if rows:
                    heading(title)
                    for s in rows:
                        text(s, 'dim' if title in (_('Not checked'), _('About this check')) else '')
        lay.addStretch(1)
        self.scroll.setWidget(body)                   # deletes the one before

    def _save(self) -> None:
        res = self.result_
        if res is None:
            return
        path, _f = QFileDialog.getSaveFileName(self, _('Save report'), os.path.splitext(res.path)[0] + '_checkup.html',
                                               'HTML (*.html)')
        if not path:
            return
        if not path.lower().endswith(('.html', '.htm')):
            path += '.html'
        from src.checkup_report import save_report
        try:
            save_report(path, res.page, res.data)
        except OSError as e:
            QMessageBox.warning(self, _('Save report'), _('Not saved: {error}', error=e))
            return
        self.message.setText(_('Saved {name}', name=os.path.basename(path)))
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    # ── drops ───────────────────────────────────────────────────────────

    @staticmethod
    def _dropped(event) -> str:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        path = urls[0].toLocalFile() if len(urls) == 1 else ''
        return path if path and can_check(path) else ''

    def dragEnterEvent(self, event) -> None:          # noqa: N802 (Qt override)
        if self._dropped(event):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:               # noqa: N802 (Qt override)
        path = self._dropped(event)
        if path:
            event.acceptProposedAction()
            self.check(path)
