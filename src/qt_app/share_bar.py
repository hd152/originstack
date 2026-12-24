"""The share-picture controls under the viewer: switch the caption strip on for a finished
picture, add a line of your own, copy the details as text for a post."""
from __future__ import annotations

import os
import threading
from typing import Optional

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from src.i18n import _
from src.qt_app.widgets import set_role


class _Results(QObject):
    done = Signal(int, str, str)             # request number, 'ok'/'error', path or message


class ShareBar(QWidget):
    """Shown once a run has left a finished picture (``sync``)."""
    check_wanted = Signal(str)               # the saved picture's path

    def __init__(self, ui, run_manager, parent=None):
        super().__init__(parent)
        self.ui, self.rm = ui, run_manager
        self._res = _Results(self)
        self._res.done.connect(self._on_done)
        self._shown_path: Optional[str] = None
        self._written: Optional[str] = None  # the own line on the card now
        self._seq = 0
        self._order = threading.Lock()       # requests reach the card in the order made
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.box = QCheckBox(_('Caption for sharing'))
        self.box.setToolTip(_(
            'Saves a copy of the picture (_share.jpg) with a strip under it: target, date, '
            'exposure, telescope and filter, ready to post. The picture itself is unchanged. '
            'Apply and save updates the copy too.'))
        row.addWidget(self.box)
        self.text = QLineEdit()
        self.text.setMaxLength(160)
        self.text.setPlaceholderText(_('Your own line: name, sky conditions…'))
        self.text.setAccessibleName(_('Your own line: name, sky conditions…'))
        row.addWidget(self.text, 1)
        self.copy_btn = QPushButton(_('Copy details'))
        self.copy_btn.setToolTip(_('Copies the same details as text, to paste into a post.'))
        row.addWidget(self.copy_btn)
        self.check_btn = QPushButton(_('Check this picture'))
        self.check_btn.setToolTip(_('Shows the three things most worth fixing in the picture as it is saved now.'))
        row.addWidget(self.check_btn)
        self.status = set_role(QLabel(''), 'dim')
        row.addWidget(self.status)
        self.box.toggled.connect(lambda _on: self._apply())
        self.text.editingFinished.connect(self._on_text)
        self.copy_btn.clicked.connect(self._copy)
        self.check_btn.clicked.connect(lambda: self._shown_path and self.check_wanted.emit(self._shown_path))
        self.hide()

    def sync(self, snap: dict) -> None:
        """Follow the UI snapshot: shown while a finished run's picture is kept."""
        info = snap.get('restretch')
        if info is None or snap['run_status'] != 'ok':
            self._shown_path = None
            self._seq += 1                   # an answer still on its way is for the old picture
            self.hide()
            return
        if self._shown_path == info['path']:
            return
        state = self.ui.share_state()
        if state is None:
            return
        from src.desktop_control import load_app_setting
        self._shown_path = info['path']
        own = state['text'] if state['on'] else (state['text'] or load_app_setting('share_text', ''))
        self.text.setText(str(own or ''))
        self._written = self.text.text()
        self.box.blockSignals(True)
        self.box.setChecked(state['on'])
        self.box.blockSignals(False)
        self.status.setText('')
        self.show()

    def _on_text(self) -> None:
        from src.desktop_control import save_app_setting
        if self.text.text() == self._written:    # focus left the field, nothing typed
            return
        save_app_setting('share_text', self.text.text().strip())
        self._written = self.text.text()
        if self.box.isChecked():
            self._apply()

    def _apply(self) -> None:
        """Write (or stop keeping) the card in the background; only the newest answer shows."""
        if self.rm.is_running() or self._shown_path is None:
            return
        self._seq += 1
        seq, on, text = self._seq, self.box.isChecked(), self.text.text().strip()
        self._written = self.text.text()
        self.status.setText(_('Saving…') if on else '')

        def bg() -> None:
            with self._order:
                if seq != self._seq:         # a newer request is waiting
                    return
                try:
                    self._res.done.emit(seq, 'ok', self.ui.set_share(on, text) or '')
                except Exception as e:
                    self._res.done.emit(seq, 'error', str(e))
        threading.Thread(target=bg, daemon=True).start()

    def _on_done(self, seq: int, status: str, value: str) -> None:
        if seq != self._seq:
            return
        if status == 'ok':
            self.status.setText(_('Saved {name}', name=os.path.basename(value)) if value else '')
        else:
            self.status.setText(_('Not saved: {error}', error=value))

    def _copy(self) -> None:
        from src.share_card import post_text
        state = self.ui.share_state()
        if state is not None:
            QApplication.clipboard().setText(
                post_text(state['title'], state['fields'], self.text.text()))
            self.status.setText(_('Copied'))
