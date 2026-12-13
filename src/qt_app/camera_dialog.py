"""Which camera do you use? Asked once on first launch, and again from File > My camera."""
from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from src import camera_choice
from src.i18n import _
from src.qt_app import theme
from src.qt_app.widgets import set_role


class CameraDialog(QDialog):
    def __init__(self, parent=None, first_run: bool = False):
        super().__init__(parent)
        self.setWindowTitle(_('Your camera'))
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(_('Which camera or telescope took your pictures?')))
        intro = set_role(QLabel(_(
            'The Setup tips and options follow your answer. Runs still read the camera from the '
            'frames themselves. You can change this later under File > My camera.')), 'dim')
        intro.setWordWrap(True)
        lay.addWidget(intro)

        self.group = QButtonGroup(self)
        current = camera_choice.chosen()
        self.buttons = {}
        for cam in camera_choice.CAMERAS:
            text = _(cam.label) + (f'  ·  {_(cam.examples)}' if cam.examples else '')
            rb = QRadioButton(text)
            rb.setChecked(current is not None and current.key == cam.key)
            self.group.addButton(rb)
            self.buttons[cam.key] = rb
            lay.addWidget(rb)
        self.group.buttonToggled.connect(lambda *_a: self._sync())

        link = QLabel(f'<a href="{camera_choice.page_url(None)}" style="color: {theme.ACCENT2}">'
                      f'{_("Which cameras work, and how")}</a>')
        link.setOpenExternalLinks(True)
        lay.addWidget(link)

        row = QHBoxLayout()
        row.addStretch(1)
        self.skip = QPushButton(_('Skip') if first_run else _('Cancel'))
        self.skip.clicked.connect(self.reject)
        if first_run:
            # skipped or closed: not asked again (File > My camera still reaches it)
            self.rejected.connect(lambda: camera_choice.asked() or camera_choice.choose(''))
        row.addWidget(self.skip)
        self.ok = QPushButton(_('Continue'))
        self.ok.setDefault(True)
        self.ok.clicked.connect(self._accept)
        row.addWidget(self.ok)
        lay.addLayout(row)
        self._sync()

    def selected(self) -> Optional[str]:
        for key, rb in self.buttons.items():
            if rb.isChecked():
                return key
        return None

    def _sync(self) -> None:
        self.ok.setEnabled(self.selected() is not None)

    def _accept(self) -> None:
        key = self.selected()
        if key is not None:
            camera_choice.choose(key)
            self.accept()
