"""The "Play animation" window: loops --animate's animation (``src/animation.py``) with
pause/play and "Show in folder". Non-modal, so the main window stays usable while it plays.

Frames are decoded with Pillow and stepped by a timer, not handed to ``QMovie``: the packaged
app leaves out Qt's GIF and WebP image plugins (``packaging/originstack.spec`` _DROP_TOKENS),
so a QMovie there could read neither file. Pillow also reads the WebP, whose gradients are
smooth where the GIF's 255-colour palette bands a comet's coma."""
from __future__ import annotations

import os
from typing import List

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from src.i18n import _


def load_frames(path: str):
    """([QPixmap], [ms per frame]) of an animated GIF/WebP, or ([], []) when unreadable."""
    try:
        from PIL import Image, ImageSequence
        pix: List[QPixmap] = []
        ms: List[int] = []
        with Image.open(path) as im:
            for fr in ImageSequence.Iterator(im):
                rgb = fr.convert('RGB')
                data = rgb.tobytes()
                q = QImage(data, rgb.width, rgb.height, 3 * rgb.width,
                           QImage.Format.Format_RGB888).copy()
                pix.append(QPixmap.fromImage(q))
                ms.append(max(20, int(fr.info.get('duration', im.info.get('duration', 120)) or 120)))
        return pix, ms
    except Exception:
        return [], []


class AnimationDialog(QDialog):
    def __init__(self, path: str, caption: str = '', parent=None) -> None:
        super().__init__(parent)
        self.path = path
        self.setWindowTitle(_('Animation'))
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        lay = QVBoxLayout(self)
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.picture, 1)
        self.caption = QLabel(caption)
        self.caption.setWordWrap(True)
        lay.addWidget(self.caption)
        row = QHBoxLayout()
        self.play_button = QPushButton(_('Pause'))
        self.play_button.clicked.connect(self.toggle)
        folder = QPushButton(_('Show in folder'))
        folder.clicked.connect(self.show_in_folder)
        close = QPushButton(_('Close'))
        close.clicked.connect(self.close)
        row.addWidget(self.play_button)
        row.addWidget(folder)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)
        self.frames, self.durations = load_frames(path)
        self.index = 0
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._next)
        if self.frames:
            self.picture.setMinimumSize(self.frames[0].size())
            self._show(0)
            self.timer.start(self.durations[0])
        else:
            self.picture.setText(_('The animation could not be read.'))
            self.play_button.setEnabled(False)

    def frame_count(self) -> int:
        return len(self.frames)

    def playing(self) -> bool:
        return self.timer.isActive()

    def _show(self, i: int) -> None:
        self.index = i % len(self.frames)
        self.picture.setPixmap(self.frames[self.index])

    def _next(self) -> None:
        if not self.frames:
            return
        self._show(self.index + 1)
        self.timer.start(self.durations[self.index])

    def toggle(self) -> None:
        if not self.frames:
            return
        if self.playing():
            self.timer.stop()
            self.play_button.setText(_('Play'))
        else:
            self.timer.start(self.durations[self.index])
            self.play_button.setText(_('Pause'))

    def show_in_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(self.path)))

    def closeEvent(self, event) -> None:              # noqa: N802 (Qt override)
        self.timer.stop()
        super().closeEvent(event)
