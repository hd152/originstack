"""The *Star spectrum* window (File menu): ``originstack.py spectrum`` with a folder, an output and
an optional calibration star, and the chart it makes.

A window of its own because nothing in the Setup form applies: the frames are measured one by one,
not stacked. The work runs in a thread of this process (seconds to a few minutes, no worker
processes); signals bring its progress and result back to the window."""
from __future__ import annotations

import logging
import os
import threading
from typing import Callable, List, Optional

from PySide6.QtCore import QRectF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPainter, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.i18n import _
from src.qt_app.widgets import set_role

_log = logging.getLogger("originstack")


class ChartView(QWidget):
    """The chart, as large as the window allows and never stretched."""

    def __init__(self) -> None:
        super().__init__()
        self.pixmap = QPixmap()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(480, 300)

    def sizeHint(self) -> QSize:                        # noqa: N802 (Qt override)
        return QSize(960, 600)

    def show_file(self, path: str) -> bool:
        self.pixmap = QPixmap(path) if path else QPixmap()
        self.update()
        return not self.pixmap.isNull()

    def paintEvent(self, _event) -> None:               # noqa: N802 (Qt override)
        if self.pixmap.isNull():
            return
        size = self.pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        ratio = self.devicePixelRatioF()
        # reduced once with averaging: the painter's own scaling drops thin lines
        small = self.pixmap.scaled(size * ratio, Qt.AspectRatioMode.KeepAspectRatio,
                                   Qt.TransformationMode.SmoothTransformation)
        x, y = (self.width() - size.width()) / 2, (self.height() - size.height()) / 2
        QPainter(self).drawPixmap(QRectF(x, y, size.width(), size.height()), small, QRectF(small.rect()))


def default_output(folder: str) -> str:
    """Beside the frames' folder, not in it."""
    folder = os.path.normpath(folder)
    return os.path.join(os.path.dirname(folder), os.path.basename(folder) + '_spectrum.fits')


def describe(result) -> List[str]:
    """The result in words, warnings included."""
    sp, cal = result.spectrum, result.calibration
    out = [_('{n} of {total} frames used.', n=sp.n_frames, total=result.n_total)]
    if cal is None:
        out.append(_('No wavelengths could be found; the chart shows positions in pixels.'))
    elif cal.rough:
        out.append(_('The wavelengths are rough, up to about 25 nm off. For exact ones, take a hot white star '
                     '(Vega, Sirius, Altair) with the same setup and choose its result as the calibration star.'))
    elif cal.mode == 'lines':
        out.append(_('Wavelengths from {n} hydrogen lines, which agree to {rms} nm.', n=len(cal.lines),
                     rms=f'{cal.rms:.2f}'))
    else:
        out.append(_('Wavelengths taken over from the calibration star.'))
    if sp.saturated > 0.03:
        out.append(_('{pct}% of the spectrum is overexposed, so brightness and line depths there are wrong. '
                     'Use shorter exposures.', pct=round(100 * sp.saturated)))
    return out


class SpectrumDialog(QDialog):
    _progress = Signal(int, int)
    _finished = Signal(str, object)                     # 'ok' | 'error' | 'cancelled', value

    def __init__(self, parent=None, busy: Optional[Callable[[], bool]] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(_('Star spectrum'))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self._busy = busy or (lambda: False)
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._suggested = ''                            # the output name the window filled in
        self._replace_ok = ''                           # an output the user already agreed to replace
        self.result_ = None

        lay = QVBoxLayout(self)
        intro = set_role(QLabel(_(
            'For raw frames of a star taken through a grating (such as a Star Analyser) in front of the '
            'telescope. Do not use the telescope\'s own stack.')), 'dim')
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.experimental = QLabel(_(
            'Experimental: tested on simulated frames and one published picture of Vega, not yet on raw frames '
            'from a real grating. Check the wavelengths before you rely on them.'))
        self.experimental.setWordWrap(True)
        lay.addWidget(self.experimental)
        grid = QGridLayout()
        self.folder, self.folder_btn = self._row(grid, 0, _('Folder with the frames'), self._pick_folder)
        self.output, self.output_btn = self._row(grid, 1, _('Save the spectrum as'), self._pick_output)
        self.reference, self.reference_btn = self._row(grid, 2, _('Calibration star (optional)'),
                                                       self._pick_reference)
        self.reference.setPlaceholderText(_('The saved spectrum of a hot white star, same night and setup'))
        lay.addLayout(grid)
        self.folder.textChanged.connect(self._on_folder)

        row = QHBoxLayout()
        self.start_btn = set_role(QPushButton(_('Measure')), 'accent')
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self.start)
        self.cancel_btn = QPushButton(_('Cancel'))
        self.cancel_btn.setAutoDefault(False)
        self.cancel_btn.clicked.connect(lambda: self.stop())
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        policy = self.bar.sizePolicy()
        policy.setRetainSizeWhenHidden(True)            # or the buttons stretch over its place
        self.bar.setSizePolicy(policy)
        row.addWidget(self.start_btn)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.bar, 1)
        lay.addLayout(row)

        self.message = QLabel('')
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.message)
        self.chart = ChartView()
        lay.addWidget(self.chart, 1)

        row = QHBoxLayout()
        self.show_btn = QPushButton(_('Show in folder'))
        self.show_btn.setAutoDefault(False)
        self.show_btn.clicked.connect(self._show_in_folder)
        close = QPushButton(_('Close'))
        close.setAutoDefault(False)
        close.clicked.connect(self.close)
        row.addWidget(self.show_btn)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)

        self._progress.connect(self._on_progress)
        self._finished.connect(self._on_finished)
        self.resize(1000, 820)
        self._sync()

    # ── inputs ──────────────────────────────────────────────────────────

    def _row(self, grid: QGridLayout, r: int, text: str, pick):
        label, edit, button = QLabel(text), QLineEdit(), QPushButton(_('Browse…'))
        label.setBuddy(edit)
        button.setAutoDefault(False)
        button.clicked.connect(pick)
        edit.textChanged.connect(lambda _t: self._sync())
        for c, w in enumerate((label, edit, button)):
            grid.addWidget(w, r, c)
        return edit, button

    def suggest_folder(self, folder: str) -> None:
        """The main window's folder, unless this window already has one."""
        if folder and not self.folder.text().strip() and os.path.isdir(folder):
            self.folder.setText(os.path.normpath(folder))

    def _on_folder(self, text: str) -> None:
        if self.output.text().strip() in ('', self._suggested):
            self._suggested = default_output(text.strip()) if text.strip() else ''
            self.output.setText(self._suggested)

    def _pick_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, _('Folder with the frames'), self.folder.text().strip())
        if path:
            self.folder.setText(os.path.normpath(path))

    def _pick_output(self) -> None:
        path, _f = QFileDialog.getSaveFileName(self, _('Save the spectrum as'), self.output.text().strip(),
                                               'FITS (*.fits)')
        if path:
            self.output.setText(os.path.normpath(path))
            self._replace_ok = os.path.normpath(path)   # the file dialog has asked

    def _pick_reference(self) -> None:
        start = self.reference.text().strip() or os.path.dirname(self.output.text().strip())
        path, _f = QFileDialog.getOpenFileName(self, _('Calibration star (optional)'), start, 'FITS (*.fits *.fit)')
        if path:
            self.reference.setText(os.path.normpath(path))

    # ── the run ─────────────────────────────────────────────────────────

    def running(self) -> bool:
        return self._thread is not None

    def _sync(self) -> None:
        if not hasattr(self, 'show_btn'):
            return                                      # still being built
        on = self.running()
        for w in (self.folder, self.folder_btn, self.output, self.output_btn, self.reference, self.reference_btn):
            w.setEnabled(not on)
        self.start_btn.setEnabled(not on and bool(self.folder.text().strip() and self.output.text().strip()))
        self.cancel_btn.setEnabled(on and not self._cancel.is_set())
        self.bar.setVisible(on)
        self.show_btn.setEnabled(self.result_ is not None)

    def start(self) -> None:
        from src.spectrum_cli import build_spectrum_parser, output_paths
        if self.running():
            return
        folder, reference = self.folder.text().strip(), self.reference.text().strip()
        output = output_paths(self.output.text().strip())[0]
        if self._busy():
            self.message.setText(_('Wait until the stacking run has finished.'))
            return
        if reference and os.path.normcase(os.path.abspath(reference)) == os.path.normcase(os.path.abspath(output)):
            self.message.setText(_('Save under another name: this one is the calibration star.'))
            return
        there = [p for p in output_paths(output) if os.path.exists(p)]
        if there and output != self._replace_ok:
            answer = QMessageBox.question(self, _('Star spectrum'), _('{name} already exists. Replace it?',
                                                                     name=os.path.basename(there[0])))
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._replace_ok = ''
        argv = [f'--directory={folder}', f'--output={output}'] + ([f'--reference={reference}'] if reference else [])
        args = build_spectrum_parser().parse_args(argv)
        self._cancel = cancel = threading.Event()
        self.result_ = None
        self.chart.show_file('')
        self.message.setToolTip('')
        self.message.setText(_('Reading the frames…'))
        self.bar.setRange(0, 0)

        def bg() -> None:
            from src import spectrum_cli
            from src.models import RunCancelled
            from src.spectrum import SpectrumError
            try:
                found = spectrum_cli.run(args, say=lambda text: _log.info(text.strip()),
                                         progress=lambda n, total: self._emit(self._progress, n, total),
                                         cancel=cancel)
                self._emit(self._finished, 'ok', found)
            except RunCancelled:
                self._emit(self._finished, 'cancelled', None)
            except SpectrumError as e:
                self._emit(self._finished, 'error', str(e))
            except Exception as e:
                _log.exception("star spectrum failed")
                self._emit(self._finished, 'error', f'{type(e).__name__}: {e}')
        self._thread = threading.Thread(target=bg, name='star-spectrum', daemon=True)
        self._sync()
        self._thread.start()

    @staticmethod
    def _emit(signal, *values) -> None:
        try:
            signal.emit(*values)
        except RuntimeError:                            # the window is gone
            _log.debug("star spectrum: window closed before the result", exc_info=True)

    def stop(self, wait: float = 0.0) -> None:
        """Cancel a run; it ends after the frames being measured."""
        thread = self._thread
        if thread is None:
            return
        self._cancel.set()
        self.message.setText(_('Cancelling…'))
        self._sync()
        if wait > 0:
            thread.join(wait)

    def _on_progress(self, n: int, total: int) -> None:
        if self._cancel.is_set():
            return
        self.bar.setRange(0, total)
        self.bar.setValue(n)
        self.message.setText(_('Measuring frame {n} of {total}…', n=min(n + 1, total), total=total) if n < total
                             else _('Combining the frames…'))

    def _on_finished(self, status: str, value) -> None:
        self._thread = None
        if status == 'ok':
            self.result_ = value
            self.message.setText(' '.join(describe(value)))
            self.message.setToolTip('\n'.join(f'{name}: {why}' for name, why in value.left_out[:20]))
            self.chart.show_file(value.chart_path)
        elif status == 'cancelled':
            self.message.setText(_('Cancelled. Nothing was saved.'))
        else:
            self.message.setText(_('The spectrum could not be measured: {error}', error=value))
        self._sync()

    def _show_in_folder(self) -> None:
        if self.result_ is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(os.path.abspath(self.result_.fits_path))))

    def reject(self) -> None:                           # Esc, and QDialog's own close
        self.stop()
        super().reject()
