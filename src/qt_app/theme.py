"""Colours, fonts and the application stylesheet of the Qt window.

Two palettes (dark sky and light). ``apply_mode`` rebinds the module-level colour names, so
code that reads ``theme.ACCENT`` while building widgets gets the active palette; the mode is
chosen before the window is built (a change applies at the next start, like the language).
Every text colour clears WCAG AA (4.5:1) on its background in both palettes
(``tests/test_qt_app.py::TestTheme``).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Surfaces go BG (window) < PANEL (sections) < RAISED (buttons, hovered rows); WELL is the
# recessed input and picture background. ACCENT_SOFT tints a selected card or the running
# status; LINE draws borders that must be seen, LINE_SOFT the quiet dividers.
DARK = dict(
    BG='#0a0c10', PANEL='#11141a', RAISED='#191d25', WELL='#06070a', LINE='#2a2f3a',
    LINE_SOFT='#1c2029', TEXT='#ecebe6', TEXT_DIM='#a3a9b8', TEXT_FAINT='#858b9d',
    ACCENT='#ff6a3d', ACCENT_TEXT='#1a0a04', ACCENT_SOFT='#2b1710', ACCENT2='#3dd6e0',
    ACCENT3='#ffb454', LOG_FG='#ffb454', SUCCESS='#5cd98f', SUCCESS_SOFT='#10261b',
    BAD='#ff5c69', BAD_SOFT='#2c1216', MARK_BLACK='#9aa0b0',
)
LIGHT = dict(
    BG='#f1f2f5', PANEL='#ffffff', RAISED='#f6f7f9', WELL='#fbfbfd', LINE='#cdd1da',
    LINE_SOFT='#e4e6ec', TEXT='#1a1c24', TEXT_DIM='#4c5263', TEXT_FAINT='#646a7c',
    ACCENT='#c2410c', ACCENT_TEXT='#ffffff', ACCENT_SOFT='#fcece4', ACCENT2='#0b6b7a',
    ACCENT3='#9a5b00', LOG_FG='#7a4300', SUCCESS='#18794e', SUCCESS_SOFT='#e3f4ea',
    BAD='#c4202f', BAD_SOFT='#fbe7e9', MARK_BLACK='#4f5566',
)
PALETTES = {'dark': DARK, 'light': LIGHT}

# Active palette (rebound by apply_mode; dark until then).
BG = PANEL = RAISED = WELL = LINE = LINE_SOFT = TEXT = TEXT_DIM = TEXT_FAINT = ''
ACCENT = ACCENT_TEXT = ACCENT_SOFT = ACCENT2 = ACCENT3 = LOG_FG = ''
SUCCESS = SUCCESS_SOFT = BAD = BAD_SOFT = MARK_BLACK = ''
MODE = 'dark'

SANS = 'Segoe UI' if sys.platform == 'win32' else 'DejaVu Sans'
MONO = 'Consolas' if sys.platform == 'win32' else 'DejaVu Sans Mono'
_CJK_SANS = {'ja': 'Yu Gothic UI', 'zh_CN': 'Microsoft YaHei UI'}


def apply_mode(mode: str) -> str:
    """Make ``mode`` ('dark' or 'light') the active palette; returns the mode in force."""
    global MODE
    MODE = mode if mode in PALETTES else 'dark'
    globals().update(PALETTES[MODE])
    return MODE


apply_mode('dark')


def resolve_mode(choice: str) -> str:
    """'dark' / 'light' as given; 'auto' follows the system colour scheme."""
    if choice in PALETTES:
        return choice
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication
        scheme = QGuiApplication.styleHints().colorScheme()
        return 'light' if scheme == Qt.ColorScheme.Light else 'dark'
    except Exception:
        return 'dark'


def sans_for(language: str) -> str:
    """The UI font family for ``language`` (CJK languages need a face that has the glyphs)."""
    return _CJK_SANS.get(language, SANS)


def contrast(fg: str, bg: str) -> float:
    """WCAG contrast ratio of two ``#rrggbb`` colours."""
    def lum(h: str) -> float:
        h = h.lstrip('#')
        c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(fg), lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def palette():
    """A ``QPalette`` in the active colours, for what the stylesheet does not reach (scroll-area
    viewports, native dialogs, a widget that fills its own background)."""
    from PySide6.QtGui import QColor, QPalette
    pal = QPalette()
    R = QPalette.ColorRole
    for role, colour in ((R.Window, BG), (R.Base, WELL), (R.AlternateBase, PANEL),
                         (R.Button, RAISED), (R.Text, TEXT), (R.WindowText, TEXT),
                         (R.ButtonText, TEXT), (R.PlaceholderText, TEXT_FAINT),
                         (R.ToolTipBase, RAISED), (R.ToolTipText, TEXT), (R.Highlight, ACCENT),
                         (R.HighlightedText, ACCENT_TEXT), (R.Link, ACCENT2), (R.Mid, LINE),
                         (R.Dark, LINE), (R.Light, RAISED), (R.Midlight, LINE_SOFT)):
        pal.setColor(role, QColor(colour))
    pal.setColor(QPalette.ColorGroup.Disabled, R.Text, QColor(TEXT_FAINT))
    pal.setColor(QPalette.ColorGroup.Disabled, R.WindowText, QColor(TEXT_FAINT))
    pal.setColor(QPalette.ColorGroup.Disabled, R.ButtonText, QColor(TEXT_FAINT))
    return pal


def make_icons() -> dict:
    """Draw the small glyphs the stylesheet refers to (combo arrow, check mark) in the active
    colours and return their folder-relative URLs. Qt style sheets can only point at image
    files; drawing them here avoids shipping data files."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
    folder = Path(tempfile.gettempdir()) / f'originstack_qt_{MODE}'
    folder.mkdir(parents=True, exist_ok=True)

    def canvas(size=16):
        img = QImage(size, size, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        return img, p

    img, p = canvas()                    # a chevron, drawn as a stroke like the check mark
    p.setPen(QPen(QColor(TEXT_DIM), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                  Qt.PenJoinStyle.RoundJoin))
    p.drawPolyline(QPolygonF([QPointF(4.5, 6.5), QPointF(8, 10), QPointF(11.5, 6.5)]))
    p.end()
    img.save(str(folder / 'down.png'))
    img, p = canvas()
    p.setPen(QPen(QColor(ACCENT_TEXT), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                  Qt.PenJoinStyle.RoundJoin))
    p.drawPolyline(QPolygonF([QPointF(3.5, 8.5), QPointF(6.5, 11.5), QPointF(12.5, 4.5)]))
    p.end()
    img.save(str(folder / 'check.png'))
    return {'down': (folder / 'down.png').as_posix(), 'check': (folder / 'check.png').as_posix()}


# Type scale (pt): 8 eyebrow / small, 9 body (the platform's UI size), 10.5 emphasis, 12 brand.
# Spacing follows a 4 px grid; radii are 4 px (small controls), 6 px (inputs, buttons) and
# 8 px (sections, cards).
def stylesheet(sans: str = SANS) -> str:
    ic = make_icons()
    on_teal = ACCENT_TEXT if MODE == 'light' else '#04161a'
    return f'''
* {{ font-family: "{sans}"; font-size: 9pt; }}
QWidget {{ color: {TEXT}; }}
QMainWindow, QDialog {{ background: {BG}; }}
QTextEdit, QTextBrowser {{ background: {WELL}; border: 1px solid {LINE_SOFT}; border-radius: 6px; }}
QLabel {{ background: transparent; }}
QLabel[role="dim"] {{ color: {TEXT_DIM}; }}
QLabel[role="hint"] {{ color: {TEXT_FAINT}; font-size: 8pt; padding-bottom: 4px; }}
QLabel[role="changed"] {{ color: {ACCENT}; }}
QLabel[role="reset"] {{ color: {ACCENT2}; text-decoration: underline; }}
QLabel[role="section"] {{ color: {TEXT_FAINT}; font-size: 8pt; font-weight: 600; letter-spacing: 1px;
    padding: 4px 0 2px 0; }}
QLabel[role="section"]:hover {{ color: {TEXT_DIM}; }}
QLabel[role="title"] {{ color: {TEXT}; font-size: 10.5pt; font-weight: 600; }}
QLabel[role="link"] {{ color: {TEXT_DIM}; padding: 4px 2px; }}
QLabel[role="link"]:hover {{ color: {ACCENT}; }}
QLabel[role="link"][alert="true"] {{ color: {ACCENT}; }}
QLabel[role="update"] {{ color: {ACCENT}; }}
QLabel[role="mono"] {{ font-family: "{MONO}"; }}
QLabel[role="brand"] {{ font-size: 11pt; font-weight: 700; letter-spacing: 1px; padding: 0 2px; }}
QLabel[role="version"] {{ color: {TEXT_FAINT}; font-family: "{MONO}"; font-size: 8pt; }}
QLabel[role="pill"] {{ border-radius: 10px; padding: 2px 10px; font-size: 8pt; font-weight: 600;
    background: {RAISED}; color: {TEXT_DIM}; border: 1px solid {LINE_SOFT}; }}
QLabel[role="pill"][state="running"] {{ background: {ACCENT_SOFT}; color: {ACCENT}; border-color: {ACCENT}; }}
QLabel[role="pill"][state="done"] {{ background: {SUCCESS_SOFT}; color: {SUCCESS}; border-color: {SUCCESS}; }}
QLabel[role="pill"][state="failed"] {{ background: {BAD_SOFT}; color: {BAD}; border-color: {BAD}; }}
QLabel[role="pill"][state="waiting"] {{ background: {ACCENT_SOFT}; color: {ACCENT3}; border-color: {ACCENT3}; }}
QLabel[role="status"] {{ color: {TEXT_DIM}; }}
QLabel[role="status"][state="done"] {{ color: {SUCCESS}; }}
QLabel[role="status"][state="failed"] {{ color: {BAD}; }}
QLabel[role="readiness"] {{ color: {TEXT_DIM}; padding: 2px 0; }}
QLabel[role="check"] {{ color: {TEXT_DIM}; padding: 1px 0; }}
QLabel[role="check"][state="ok"] {{ color: {SUCCESS}; }}
QLabel[role="check"][state="warn"] {{ color: {ACCENT3}; }}
QFrame#header {{ background: {PANEL}; border-bottom: 1px solid {LINE_SOFT}; }}
QFrame#header QLabel, QFrame#brand, QFrame#brand QLabel, QFrame#headerRight,
QFrame#headerRight QLabel {{ background: transparent; }}
QFrame#runBar {{ background: {PANEL}; border-top: 1px solid {LINE_SOFT}; }}
QFrame#runBar QLabel, QFrame#runBar QCheckBox {{ background: transparent; }}
QFrame#emptyState, QFrame#emptyState QLabel {{ background: transparent; }}
QLabel[role="emptyTitle"] {{ color: {TEXT}; font-size: 12pt; font-weight: 600; }}
QLabel[role="emptyMark"] {{ color: {ACCENT}; font-size: 20pt; }}
QLabel[role="emptyText"] {{ color: {TEXT_DIM}; }}
QMenuBar {{ background: {PANEL}; color: {TEXT_DIM}; border-bottom: 1px solid {LINE_SOFT}; padding: 0 4px; }}
QMenuBar::item {{ background: transparent; padding: 6px 10px; border-radius: 4px; margin: 6px 0; }}
QMenuBar::item:selected {{ background: {RAISED}; color: {TEXT}; }}
QMenu {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 6px; padding: 4px; }}
QMenu::item {{ padding: 6px 28px 6px 20px; border-radius: 4px; }}
QMenu::item:selected {{ background: {RAISED}; color: {TEXT}; }}
QMenu::item:disabled {{ color: {TEXT_FAINT}; }}
QMenu::separator {{ height: 1px; background: {LINE_SOFT}; margin: 4px 8px; }}
QMenu::indicator {{ width: 14px; height: 14px; left: 4px; }}
QGroupBox {{ background: {PANEL}; border: 1px solid {LINE_SOFT}; border-radius: 8px;
    margin-top: 0; padding: 30px 12px 12px 12px; }}
QGroupBox::title {{ subcontrol-origin: padding; subcontrol-position: top left; left: 12px; top: 10px;
    color: {TEXT_FAINT}; font-size: 8pt; font-weight: 600; letter-spacing: 1px; }}
QGroupBox QLabel, QGroupBox QCheckBox, QGroupBox QRadioButton {{ background: transparent; }}
QGroupBox > QWidget {{ background: transparent; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {WELL}; border: 1px solid {LINE};
    border-radius: 6px; padding: 4px 8px; min-height: 18px; selection-background-color: {ACCENT};
    selection-color: {ACCENT_TEXT}; }}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {TEXT_FAINT}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {ACCENT2}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: {TEXT_FAINT};
    border-color: {LINE_SOFT}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: {RAISED};
    selection-color: {TEXT}; border: 1px solid {LINE}; border-radius: 6px; outline: 0; padding: 4px; }}
QComboBox::drop-down {{ border: none; width: 24px; subcontrol-origin: padding;
    subcontrol-position: center right; }}
QComboBox::down-arrow {{ image: url({ic['down']}); width: 16px; height: 16px; }}
QComboBox:disabled {{ color: {TEXT_FAINT}; border-color: {LINE_SOFT}; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 0; border: none; }}
QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 6px;
    padding: 5px 14px; min-height: 18px; }}
QPushButton:hover {{ border-color: {TEXT_FAINT}; background: {LINE_SOFT}; }}
QPushButton:pressed {{ background: {LINE}; }}
QPushButton:focus {{ border: 1px solid {ACCENT2}; }}
QPushButton:disabled {{ color: {TEXT_FAINT}; background: {PANEL}; border-color: {LINE_SOFT}; }}
QPushButton[role="accent"] {{ background: {ACCENT}; color: {ACCENT_TEXT}; border: 1px solid {ACCENT};
    font-weight: 600; }}
QPushButton[role="accent"]:hover {{ border: 1px solid {TEXT}; }}
QPushButton[role="accent"]:focus {{ border: 2px solid {ACCENT2}; }}
QPushButton[role="accent"]:disabled {{ background: {RAISED}; color: {TEXT_FAINT}; border-color: {LINE}; }}
QPushButton[size="large"] {{ font-size: 10.5pt; padding: 8px 24px; min-height: 22px; }}
QPushButton[role="flat"] {{ background: transparent; border: none; color: {TEXT_DIM}; padding: 4px 6px; }}
QPushButton[role="flat"]:hover {{ color: {TEXT}; }}
QPushButton[role="mode"] {{ font-weight: 600; padding: 6px 18px; }}
QPushButton[role="mode"]:checked {{ background: {ACCENT_SOFT}; color: {ACCENT}; border: 1px solid {ACCENT}; }}
QPushButton[role="disclosure"] {{ background: transparent; border: none; border-radius: 6px;
    color: {TEXT_DIM}; font-weight: 600; text-align: left; padding: 8px 4px; }}
QPushButton[role="disclosure"]:hover {{ color: {TEXT}; background: {RAISED}; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px;
    padding: 3px 8px; color: {TEXT_DIM}; }}
QToolButton:hover {{ background: {RAISED}; color: {TEXT}; }}
QToolButton:checked {{ background: {RAISED}; color: {TEXT}; border-color: {LINE}; }}
QCheckBox {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {TEXT_FAINT};
    background: {WELL}; border-radius: 4px; }}
QCheckBox::indicator:hover {{ border-color: {TEXT_DIM}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT};
    image: url({ic['check']}); }}
QCheckBox::indicator:disabled {{ border-color: {LINE}; background: {PANEL}; }}
QCheckBox:disabled {{ color: {TEXT_FAINT}; }}
QRadioButton {{ spacing: 8px; background: transparent; padding: 2px 0; }}
QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {TEXT_FAINT};
    background: {WELL}; border-radius: 8px; }}
QRadioButton::indicator:hover {{ border-color: {TEXT_DIM}; }}
QRadioButton::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QPlainTextEdit#log {{ background: {WELL}; color: {LOG_FG}; border: 1px solid {LINE_SOFT};
    border-radius: 6px; padding: 6px; font-family: "{MONO}"; font-size: 8.5pt; }}
QTableView {{ background: {WELL}; gridline-color: {LINE_SOFT}; border: 1px solid {LINE_SOFT};
    border-radius: 6px; alternate-background-color: {PANEL}; }}
QHeaderView::section {{ background: {PANEL}; color: {TEXT_FAINT}; border: none;
    border-bottom: 1px solid {LINE}; padding: 6px 8px; font-size: 8pt; font-weight: 600; }}
QHeaderView::section:hover {{ color: {TEXT}; }}
QTableView::item {{ padding: 0 6px; }}
QTableView::item:selected {{ background: {RAISED}; color: {TEXT}; }}
QListWidget {{ background: transparent; border: none; outline: 0; }}
QListWidget::item {{ padding: 7px 10px; color: {TEXT_DIM}; border-radius: 6px; margin: 1px 0; }}
QListWidget::item:hover {{ color: {TEXT}; background: {RAISED}; }}
QListWidget::item:selected {{ background: {ACCENT_SOFT}; color: {TEXT}; }}
QTabWidget::pane {{ border: 1px solid {LINE_SOFT}; border-radius: 8px; background: {PANEL};
    top: -1px; }}
QTabWidget::tab-bar {{ left: 8px; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {TEXT_DIM}; padding: 8px 14px 7px 14px;
    border: none; border-bottom: 2px solid transparent; margin-right: 4px; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; font-weight: 600; }}
QProgressBar {{ background: {WELL}; border: none; border-radius: 3px; max-height: 6px;
    min-height: 6px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {LINE}; min-height: 32px; border-radius: 3px; }}
QScrollBar::handle:vertical:hover {{ background: {TEXT_FAINT}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {LINE}; min-width: 32px; border-radius: 3px; }}
QScrollBar::handle:horizontal:hover {{ background: {TEXT_FAINT}; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {ACCENT2}; }}
QSplitter::handle:vertical {{ height: 6px; }}
QSplitter::handle:horizontal {{ width: 6px; }}
QSlider::groove:horizontal {{ background: {LINE}; height: 4px; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider[role="twoWay"]::sub-page:horizontal {{ background: {LINE}; }}
QSlider::handle:horizontal {{ background: {TEXT}; border: 2px solid {ACCENT}; width: 10px;
    margin: -6px 0; border-radius: 7px; }}
QSlider::handle:horizontal:hover {{ background: {ACCENT}; }}
QSlider::groove:horizontal:disabled {{ background: {LINE_SOFT}; }}
QSlider::sub-page:horizontal:disabled {{ background: {TEXT_FAINT}; }}
QSlider::handle:horizontal:disabled {{ background: {LINE}; border-color: {TEXT_FAINT}; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; border-radius: 4px;
    padding: 6px 8px; }}
QFrame[role="card"] {{ background: {PANEL}; border: 1px solid {LINE_SOFT}; border-radius: 8px; }}
QFrame[role="card"]:hover {{ border-color: {TEXT_FAINT}; background: {RAISED}; }}
QFrame[role="card"]:focus {{ border: 2px solid {ACCENT2}; }}
QFrame[role="card"][selected="true"] {{ border: 2px solid {ACCENT}; background: {ACCENT_SOFT}; }}
QFrame[role="card"] QLabel, QFrame[role="card"] QWidget {{ background: transparent; }}
QLabel[role="cardTitle"] {{ font-weight: 600; }}
QLabel[role="cardText"] {{ color: {TEXT_DIM}; font-size: 8pt; }}
QLabel[role="phase"] {{ background: transparent; color: {TEXT_FAINT}; border: none;
    border-top: 3px solid {LINE}; padding: 6px 2px 2px 2px; }}
QLabel[role="phase"][state="active"] {{ color: {TEXT}; border-top-color: {ACCENT}; font-weight: 600; }}
QLabel[role="phase"][state="done"] {{ color: {SUCCESS}; border-top-color: {SUCCESS}; }}
QFrame#reviewBanner {{ background: {ACCENT_SOFT}; border: 1px solid {ACCENT}; border-radius: 8px; }}
QFrame#reviewBanner QLabel {{ border: none; background: transparent; }}
QGroupBox#inTab {{ border: none; background: transparent; padding: 12px 8px 8px 8px; }}
QGroupBox#inTab::title {{ color: transparent; }}
QSplitter#mainSplit::handle {{ background: {LINE_SOFT}; }}
QSplitter#mainSplit::handle:hover {{ background: {ACCENT2}; }}
QSplitter#mainSplit::handle:horizontal {{ width: 2px; }}
QLabel[role="badge"] {{ background: {ACCENT2}; color: {on_teal}; border-radius: 4px;
    font-size: 7pt; font-weight: 700; padding: 1px 5px; }}
'''
