"""*File > Merge solar eclipse photos…*, after the folder is chosen: how the finished corona
picture should look (``src/eclipse_filters.py``). The linear FITS is the same with every choice."""
from __future__ import annotations

from typing import Tuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSlider,
    QVBoxLayout,
)

from src.eclipse_filters import DEFAULT_PRESET, DEFAULT_STRENGTH
from src.i18n import N_, _
from src.qt_app.widgets import set_role

LOOKS = (
    ('natural', N_('Natural'), N_("Evens out the brightness between the Moon's edge and the outer corona, and little else.")),
    ('streamers', N_('Streamers'), N_('Brings out the long rays of the corona.')),
    ('detail', N_('Fine detail'), N_('Brings out fine threads and loops as well. Best for sharp photos.')),
)


class EclipseDialog(QDialog):
    def __init__(self, preset: str = DEFAULT_PRESET, strength: int = DEFAULT_STRENGTH, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(_('Merge solar eclipse photos'))
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(_('How should the finished picture look?')))
        self.looks = QButtonGroup(self)
        known = [key for key, _label, _text in LOOKS]
        chosen = known.index(preset if preset in known else DEFAULT_PRESET)
        for i, (_key, label, text) in enumerate(LOOKS):
            button = QRadioButton(_(label))
            button.setChecked(i == chosen)
            self.looks.addButton(button, i)
            lay.addWidget(button)
            note = set_role(QLabel(_(text)), 'hint')
            note.setWordWrap(True)
            note.setIndent(24)
            lay.addWidget(note)
        row = QHBoxLayout()
        row.addWidget(QLabel(_('Strength')))
        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(0, 100)
        self.strength.setAccessibleName(_('Strength'))
        self.strength.setValue(strength)
        self.number = QLabel()
        self.number.setMinimumWidth(self.fontMetrics().horizontalAdvance('100') + 6)
        self.number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.strength.valueChanged.connect(self.number.setNum)
        self.number.setNum(self.strength.value())
        row.addWidget(self.strength, 1)
        row.addWidget(self.number)
        lay.addLayout(row)
        note = set_role(QLabel(_('0 leaves the picture as the photos show it. The FITS file is the same with '
                                 'every choice.')), 'hint')
        note.setWordWrap(True)
        lay.addWidget(note)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton(_('Cancel'))
        cancel.clicked.connect(self.reject)
        self.merge = set_role(QPushButton(_('Merge the photos')), 'accent')
        self.merge.setDefault(True)
        self.merge.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(self.merge)
        lay.addLayout(buttons)
        self.setMinimumWidth(420)

    def choice(self) -> Tuple[str, int]:
        """``(preset, strength)``."""
        return LOOKS[self.looks.checkedId()][0], self.strength.value()
