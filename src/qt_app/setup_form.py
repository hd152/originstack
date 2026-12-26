"""The Setup form: folder, target, run mode, output, saved settings and the searchable
"Additional options" sections. All state lives in ``FormModel``; these widgets mirror it."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.desktop_common import (
    _COMMON_DESTS,
    _NO_CHANGE_MARK,
    _PICKER_DESTS,
    _RUN_MODES,
    _SCIENCE_CARDS,
    _SCIENCE_FIELDS,
    _TARGET_CARDS,
    APP_MODES,
    SCIENCE_GROUP,
    _field_label,
    _field_label_ui,
    _is_expert_field,
    _is_expert_group,
)
from src.i18n import _
from src.qt_app.form_model import FormModel
from src.qt_app.widgets import (
    ClickableFrame,
    ClickableLabel,
    ElidedLabel,
    NoWheelComboBox,
    PixmapLabel,
    card_pixmap,
    label,
    repolish,
    science_pixmap,
    set_role,
)

RESCAN_DEBOUNCE_MS = 400


class Card(ClickableFrame):
    """A clickable bordered card: optional picture, title, optional badge, description."""

    def __init__(self, title: str, text: str, pixmap=None, wrap_px: int = 150, parent=None):
        super().__init__(parent)
        set_role(self, 'card', selected='false')
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 10)
        lay.setSpacing(4)
        if pixmap is not None:
            lay.addWidget(PixmapLabel(pixmap))
        row = QHBoxLayout()
        self.title = set_role(QLabel(title), 'cardTitle')
        row.addWidget(self.title)
        row.addStretch(1)
        self.badge = set_role(QLabel(''), 'badge')
        self.badge.hide()
        row.addWidget(self.badge)
        lay.addLayout(row)
        self.text = label(text, 'cardText', wrap=True)
        lay.addWidget(self.text)

    def set_state(self, selected: bool) -> None:
        self.setProperty('selected', 'true' if selected else 'false')
        repolish(self)

    def set_badge(self, text: str) -> None:
        self.badge.setText(text)
        self.badge.setVisible(bool(text))


class GoalPicker(QWidget):
    """The two questions at the top of the form: what was imaged and how to run. Both write the
    target_type / comet_mode / preset values of the model, and follow them when those are
    changed from Additional options. The target cards can be folded to the line that names
    the target."""

    def __init__(self, model: FormModel, parent=None):
        super().__init__(parent)
        self.model = model
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 12, 0, 0)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(set_role(QLabel(_('Target')), 'dim'))
        self.cards_summary = ElidedLabel('')
        head.addWidget(self.cards_summary, 1)
        self.cards_toggle = QPushButton('')
        self.cards_toggle.setToolTip(_('Show or hide the target cards'))
        self.cards_toggle.clicked.connect(lambda: self.set_cards_open(not self.cards_open))
        head.addWidget(self.cards_toggle)
        lay.addLayout(head)
        self.cards_box = QWidget()
        grid = QGridLayout(self.cards_box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        self.cards: Dict[str, Card] = {}
        from src.desktop_common import _EXAMPLES_DIR
        for i, card in enumerate(_TARGET_CARDS):
            example = _EXAMPLES_DIR / card[5] if card[5] else None
            c = Card(_(card[1]), _(card[2]), card_pixmap(example, card[0]))
            c.clicked.connect(lambda k=card[0]: model.pick_target(k))
            grid.addWidget(c, i // 3, i % 3)
            self.cards[card[0]] = c
        for col in range(3):
            grid.setColumnStretch(col, 1)
        lay.addWidget(self.cards_box)
        self.cards_open = True
        self.modes_box = QWidget()
        mlay = QVBoxLayout(self.modes_box)
        mlay.setContentsMargins(0, 8, 0, 0)
        mlay.setSpacing(6)
        mlay.addWidget(set_role(QLabel(_('HOW SHOULD IT RUN?')), 'section'))
        modes = QHBoxLayout()
        modes.setSpacing(8)
        self.modes: Dict[str, Card] = {}
        for key, title, text, _preset in _RUN_MODES:
            m = Card(_(title), _(text))
            m.clicked.connect(lambda k=key: model.pick_mode(k))
            modes.addWidget(m, 1)
            self.modes[key] = m
        mlay.addLayout(modes)
        lay.addWidget(self.modes_box)
        model.detail_changed.connect(self.refresh)
        model.value_changed.connect(self._on_value)
        model.scanned.connect(self.refresh)
        self.set_cards_open(True)
        self.refresh()

    def set_cards_open(self, on: bool) -> None:
        """Show the target cards, or only the line naming the target."""
        self.cards_open = bool(on)
        self.cards_box.setVisible(self.cards_open)
        self.cards_toggle.setText(_('Close') if self.cards_open else _('Change'))

    def _on_value(self, dest: str) -> None:
        if dest in _PICKER_DESTS:
            self.refresh()

    def refresh(self) -> None:
        self.cards_summary.setText(self.model.target_text())
        target, mode = self.model.selected_target(), self.model.selected_mode()
        self.cards['auto'].text.setText(self.model.auto_card_text())
        for key, card in self.cards.items():
            card.set_state(key == target)
            card.set_badge(_('SUGGESTED') if key == self.model.suggested and key != target else '')
        for key, m in self.modes.items():
            m.set_state(key == mode)
        self.modes_box.setVisible(not self.model.simple or mode != 'full')    # Simple: only a choice made


class ModeSwitch(QWidget):
    """Stacking | Science at the top of the form, with one line on what the chosen one does, and
    the link between the Simple and the Advanced window."""

    def __init__(self, model: FormModel, parent=None):
        super().__init__(parent)
        self.model = model
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 12)
        lay.setSpacing(6)
        self.buttons: Dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        for key, title, _text in APP_MODES:
            b = set_role(QPushButton(_(title)), 'mode')
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, k=key: model.set_app_mode(k))
            group.addButton(b)
            lay.addWidget(b)
            self.buttons[key] = b
        lay.addSpacing(6)
        self.text = set_role(QLabel(''), 'dim')
        self.text.setWordWrap(True)
        lay.addWidget(self.text, 1)
        self.detail = set_role(ClickableLabel(''), 'link')
        self.detail.clicked.connect(lambda: model.set_simple(not model.simple))
        lay.addWidget(self.detail)
        model.mode_changed.connect(self.refresh)
        model.detail_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        self.buttons[self.model.app_mode].setChecked(True)
        self.text.setText(next(_(m[2]) for m in APP_MODES if m[0] == self.model.app_mode))
        self.detail.setText(_('Advanced mode') if self.model.simple else _('Simple mode'))
        self.detail.setToolTip(_('Show every setting and tool.') if self.model.simple else
                               _('Show only what most runs need. Your settings stay as they are.'))


class SciencePicker(QWidget):
    """Science mode's question: what to measure. Any number of cards can be ticked."""

    def __init__(self, model: FormModel, parent=None):
        super().__init__(parent)
        self.model = model
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 12, 0, 4)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(set_role(QLabel(_('WHAT DO YOU WANT TO MEASURE?')), 'section'))
        head.addWidget(set_role(QLabel(_('Choose one or more.')), 'dim'))
        head.addStretch(1)
        lay.addLayout(head)
        grid = QGridLayout()
        grid.setSpacing(8)
        self.cards: Dict[str, Card] = {}
        for i, (key, title, text, _sets, _fields) in enumerate(_SCIENCE_CARDS):
            c = Card(_(title), _(text), science_pixmap(key))
            c.clicked.connect(lambda k=key: model.toggle_science(k))
            grid.addWidget(c, i // 3, i % 3)
            self.cards[key] = c
        for col in range(3):
            grid.setColumnStretch(col, 1)
        lay.addLayout(grid)
        self.picture = QCheckBox(_('Finish the picture too (post-processing, as in Stacking)'))
        self.picture.toggled.connect(lambda on: model.set_app_mode(model.app_mode, on))
        lay.addWidget(self.picture)
        model.value_changed.connect(lambda _d: self.refresh())
        model.mode_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        for key, card in self.cards.items():
            card.set_state(self.model.science_on(key))
        self.picture.setChecked(self.model.science_picture)


class FieldView:
    """The widgets of one field, laid out on a grid row: changed dot, label, input, Browse,
    reset link, and the one-line description. That is beside a checkbox, beneath a field of the
    main form, and behind a "?" for the many fields of Additional options."""

    def __init__(self, form: 'SetupForm', parent: QWidget, grid: QGridLayout, row: int,
                 field: Dict[str, Any], group: Optional[str]):
        self.form = form
        self.dest = dest = field['dest']
        self.field = field
        self.group = group
        model = form.model
        kind = field['kind']
        self.widgets: List[QWidget] = []
        self.rows_used = 1
        self._loading = False

        self.dot = set_role(QLabel(''), 'changed')
        self.dot.setFixedWidth(14)
        grid.addWidget(self.dot, row, 0, Qt.AlignmentFlag.AlignRight)
        self.label = QLabel(_field_label_ui(field))
        tip = _(field['help']) if field.get('help') else ''
        if field.get('flag'):
            tip = f"{field['flag']}\n{tip}".strip()
        if tip:
            self.label.setToolTip(tip)
        grid.addWidget(self.label, row, 1)
        self.widgets += [self.dot, self.label]

        summary_en = field.get('summary') or ''
        summary = _(summary_en) if summary_en else ''
        self.hint: Optional[QLabel] = None
        self.help_btn: Optional[QToolButton] = None      # shows and hides ``hint``
        self.edit = None
        if kind in ('bool_true', 'bool_false'):
            holder = QWidget()
            hl = QHBoxLayout(holder)
            hl.setContentsMargins(0, 0, 0, 0)
            self.edit = QCheckBox()
            self.edit.toggled.connect(lambda on: self._edited(on))
            hl.addWidget(self.edit)
            if summary:
                self.hint = set_role(QLabel(summary), 'hint')
                self.hint.setWordWrap(True)
                hl.addWidget(self.hint, 1)
            else:
                hl.addStretch(1)
            grid.addWidget(holder, row, 2, 1, 2)
            self.widgets.append(holder)
        elif kind == 'select':
            self.edit = NoWheelComboBox()
            self.edit.addItems([''] + [str(c) for c in (field['choices'] or [])])
            self.edit.currentTextChanged.connect(self._edited)
            grid.addWidget(self.edit, row, 2)
            self.widgets.append(self.edit)
        else:
            self.edit = QLineEdit()
            self.edit.textEdited.connect(self._edited)
            grid.addWidget(self.edit, row, 2)
            self.widgets.append(self.edit)
            hint_kind = field.get('widget')
            if hint_kind:
                btn = QPushButton(_('Browse…'))
                btn.clicked.connect(lambda _c=False, h=hint_kind: self._browse(h))
                grid.addWidget(btn, row, 3)
                self.widgets.append(btn)
        if tip and self.edit is not None and kind not in ('bool_true', 'bool_false'):
            self.edit.setToolTip(tip)

        self.reset = set_role(ClickableLabel(''), 'reset')
        self.reset.clicked.connect(lambda: model.reset(dest))
        grid.addWidget(self.reset, row, 4)
        self.widgets.append(self.reset)

        if summary and self.hint is None:
            self.hint = set_role(QLabel(summary), 'hint')
            self.hint.setWordWrap(True)
            grid.addWidget(self.hint, row + 1, 1, 1, 5)
            self.rows_used = 2
            if group is None:
                self.widgets.append(self.hint)
            else:
                self.help_btn = QToolButton()
                self.help_btn.setText('?')
                self.help_btn.setCheckable(True)
                self.help_btn.setToolTip(tip or summary)
                self.help_btn.setAccessibleName(_('Explain {setting}', setting=self.label.text()))
                self.help_btn.toggled.connect(self.hint.setVisible)
                grid.addWidget(self.help_btn, row, 5)
                self.widgets.append(self.help_btn)
                self.hint.hide()
            self.edit.setAccessibleDescription(summary)
        if self.hint is not None and tip:
            self.hint.setToolTip(tip)
        if dest == 'directory' and self.hint is not None:
            self._dir_summary = summary

        self.expert = _is_expert_field(field) or (group is not None and _is_expert_group(group))
        self.haystack = ' '.join([
            _field_label(field), _field_label_ui(field), field.get('flag') or '', dest,
            summary_en, summary, ' '.join(str(c) for c in field.get('choices') or [])
        ]).replace('_', ' ').lower()
        self.load()

    # ── model <-> widget ────────────────────────────────────────────────

    def load(self) -> None:
        """Show the model's value in the input (without echoing it back)."""
        v = self.form.model.get(self.dest)
        self._loading = True
        try:
            if isinstance(self.edit, QCheckBox):
                self.edit.setChecked(bool(v))
            elif isinstance(self.edit, NoWheelComboBox):
                i = self.edit.findText(str(v))
                self.edit.setCurrentIndex(i if i >= 0 else 0)
            elif isinstance(self.edit, QLineEdit) and self.edit.text() != str(v):
                self.edit.setText(str(v))
        finally:
            self._loading = False
        self.update_changed()

    def _edited(self, value) -> None:
        if self._loading:
            return
        if self.dest == 'directory':
            self.form.model.set(self.dest, value, rescan=False)
            self.form.schedule_rescan()
        else:
            self.form.model.set(self.dest, value)

    def update_changed(self) -> None:
        changed = self.form.model.is_changed(self.dest)
        mark = changed and self.dest not in _NO_CHANGE_MARK
        self.dot.setText('●' if mark else '')
        self.reset.setText(_('reset') if mark else '')

    def _browse(self, kind: str) -> None:
        if kind == 'dir':
            path = QFileDialog.getExistingDirectory(self.form, '')
        elif kind == 'file-save':
            path, _f = QFileDialog.getSaveFileName(
                self.form, '', '', f"{_('FITS files')} (*.fits);;{_('All files')} (*)")
        else:
            path, _f = QFileDialog.getOpenFileName(self.form)
        if path:
            self.form.model.set(self.dest, path)

    def set_visible(self, visible: bool) -> None:
        for w in self.widgets:
            w.setVisible(visible)
        if self.help_btn is not None:
            self.hint.setVisible(visible and self.help_btn.isChecked())


class SetupForm(QWidget):
    """The few fields most runs need on the form; every other field behind a collapsed "Additional
    options" section (a sidebar of groups, searchable). Field kinds and path widgets come
    straight from the schema; nothing here knows individual flags."""

    #: after "Additional options" opened (so a scroll area can bring it into view)
    expanded = Signal(object)

    def __init__(self, model: Optional[FormModel] = None, parent=None):
        super().__init__(parent)
        self.model = model or FormModel()
        self.fields: Dict[str, FieldView] = {}
        self._advanced_shown = False
        self._run_widgets: List[QCheckBox] = []
        self._current_group: Optional[str] = None
        schema = self.model.schema
        all_fields = self.model.fields

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 14, 16)
        root.setSpacing(0)

        self.mode_switch = ModeSwitch(self.model)
        root.addWidget(self.mode_switch)

        # ── the folder, what was imaged, how to run, and the folded output options ──
        common = QWidget()
        cgrid = QGridLayout(common)
        cgrid.setContentsMargins(0, 0, 0, 0)
        cgrid.setHorizontalSpacing(8)
        cgrid.setVerticalSpacing(4)
        cgrid.setColumnStretch(2, 1)
        row = 0
        self.camera_label = set_role(QLabel(''), 'dim')
        self.camera_label.setWordWrap(True)
        self.camera_label.setOpenExternalLinks(True)
        self.camera_label.hide()
        self.merge_box = QCheckBox('')
        self.merge_box.hide()
        self.merge_box.toggled.connect(self._merge_toggled)
        self.gas_box = QCheckBox(_('One session was shot with a dual-band filter: make hydrogen and '
                                   'oxygen stand out'))
        self.gas_box.setToolTip(_('For a nebula or galaxy with at least one session taken without a dual-band '
                                  'filter and one taken with it. The app tells them apart by their stars. '
                                  'Stars keep their natural colours, and a slider sets the strength of the gas '
                                  'afterwards.'))
        self.gas_box.hide()
        self.gas_box.toggled.connect(lambda on: self.model.set('gas_layers', on))
        for dest in _COMMON_DESTS:
            field = all_fields.get(dest)
            if field is not None:
                fv = FieldView(self, common, cgrid, row, field, None)
                self.fields[dest] = fv
                row += fv.rows_used
            if dest == 'live':
                self.goal = GoalPicker(self.model)
                cgrid.addWidget(self.goal, row, 0, 1, 6)
                # Science's cards and their fields share that row: one of the two shows at a time.
                self.science = self._build_science(all_fields)
                cgrid.addWidget(self.science, row, 0, 1, 6)
                self.run_options = QVBoxLayout()          # the window's own (see add_run_option)
                cgrid.addLayout(self.run_options, row + 1, 0, 1, 6)
                head = QHBoxLayout()
                head.setContentsMargins(0, 12, 0, 0)
                self.output_btn = set_role(QPushButton(''), 'disclosure')
                self.output_btn.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
                self.output_btn.clicked.connect(lambda: self.set_output_open(not self.output_open))
                head.addWidget(self.output_btn)
                self.output_summary = set_role(ElidedLabel(''), 'dim')
                head.addWidget(self.output_summary, 1)
                cgrid.addLayout(head, row + 2, 0, 1, 6)
                row += 3
            if dest == 'directory':
                cgrid.addWidget(self.camera_label, row, 1, 1, 4)    # under the hints
                row += 1
                cgrid.addWidget(self.merge_box, row, 0, 1, 5)
                row += 1
                cgrid.addWidget(self.gas_box, row, 0, 1, 5)
                row += 1
        self.output_options = QVBoxLayout()               # see add_output_option
        cgrid.addLayout(self.output_options, row, 0, 1, 6)
        root.addWidget(common)
        self._output_widgets: List[QWidget] = []
        self._output_note = ''
        self._space_low = False
        self.set_output_open(False)
        self.set_live_offered(False)

        # ── saved settings ──
        self.settings_row = QWidget()
        prow = QHBoxLayout(self.settings_row)
        prow.setContentsMargins(0, 16, 0, 0)
        prow.setSpacing(8)
        prow.addWidget(set_role(QLabel(_('My settings')), 'dim'))
        self.preset_combo = NoWheelComboBox()
        self.preset_combo.setMinimumWidth(180)
        self.preset_combo.activated.connect(lambda _i: self._load_preset())
        prow.addWidget(self.preset_combo)
        save = QPushButton(_('Save as…'))
        save.clicked.connect(self._save_preset_dialog)
        prow.addWidget(save)
        delete = QPushButton(_('Delete'))
        delete.clicked.connect(self._delete_preset)
        prow.addWidget(delete)
        prow.addStretch(1)
        root.addWidget(self.settings_row)
        self.refresh_presets()

        # ── Simple: says when settings it does not show will apply ──
        self.simple_note = set_role(ClickableLabel(''), 'link', alert='true')
        self.simple_note.clicked.connect(self._show_changed)
        self.simple_note.hide()
        root.addWidget(self.simple_note)

        # ── additional options: toggle, search, only-changed ──
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 12, 0, 0)
        bar.setSpacing(8)
        self.toggle_btn = set_role(QPushButton(''), 'disclosure')
        self.toggle_btn.clicked.connect(self.toggle_advanced)
        bar.addWidget(self.toggle_btn, 1)
        self.changed_only = QCheckBox(_('Only changed'))
        self.changed_only.toggled.connect(self._on_changed_only)
        bar.addWidget(self.changed_only)
        bar.addWidget(set_role(QLabel(_('Search settings')), 'dim'))
        self.search = QLineEdit()
        self.search.setMinimumWidth(160)
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._on_search)
        bar.addWidget(self.search)
        self.bar = QWidget()
        self.bar.setLayout(bar)
        root.addWidget(self.bar)

        # ── the sections: a sidebar of group names beside the page of the current group ──
        self.advanced = QWidget()
        arow = QHBoxLayout(self.advanced)
        arow.setContentsMargins(0, 8, 0, 0)
        side = QVBoxLayout()
        self.nav = QListWidget()
        self.nav.setFixedWidth(190)
        self.nav.setWordWrap(True)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.nav.currentRowChanged.connect(self._on_nav)
        side.addWidget(self.nav, 1)
        self.expert = QCheckBox(_('Expert options'))
        self.expert.toggled.connect(lambda _on: self.refresh_visibility())
        side.addWidget(self.expert)
        arow.addLayout(side)
        pages_host = QVBoxLayout()
        self.no_match = set_role(QLabel(_('No settings match.')), 'dim')
        pages_host.addWidget(self.no_match)
        # A search in Stacking that also matches measurements says where they are.
        self.in_science = set_role(ClickableLabel(''), 'link')
        self.in_science.clicked.connect(lambda: self.model.set_app_mode('science'))
        self.in_science.hide()
        pages_host.addWidget(self.in_science)
        self.pages: Dict[str, QWidget] = {}
        self._page_grids: Dict[str, QGridLayout] = {}
        # Hidden pages take no height (a QStackedWidget would size to the tallest one).
        for group in schema:
            page = QWidget()
            grid = QGridLayout(page)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(4)
            grid.setColumnStretch(2, 1)
            grid.setAlignment(Qt.AlignmentFlag.AlignTop)
            self.pages[group] = page
            self._page_grids[group] = grid
            pages_host.addWidget(page)
            page.hide()
        pages_host.addStretch(1)
        arow.addLayout(pages_host, 1)
        root.addWidget(self.advanced)
        self.advanced.hide()

        rows = {g: 0 for g in schema}
        for group, fields in schema.items():
            for f in fields:
                dest = f['dest']
                if dest not in self.fields and self.model.fields[dest] is f:
                    fv = FieldView(self, self.pages[group], self._page_grids[group],
                                   rows[group], f, group)
                    self.fields[dest] = fv
                    rows[group] += fv.rows_used
        root.addStretch(1)

        self._rescan_timer = QTimer(self)
        self._rescan_timer.setSingleShot(True)
        self._rescan_timer.timeout.connect(self.model.rescan_directory)
        self.model.value_changed.connect(self._on_value)
        self.model.scanned.connect(self._on_scanned)
        self.model.mode_changed.connect(self.refresh_mode)
        self.model.detail_changed.connect(self.refresh_detail)
        self.refresh_mode()
        self.refresh_camera_label()

    def _build_science(self, all_fields) -> QWidget:
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(0, 0, 0, 8)
        lay.setSpacing(4)
        self.science_picker = SciencePicker(self.model)
        lay.addWidget(self.science_picker)
        fields = QWidget()
        grid = QGridLayout(fields)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(2, 1)
        row = 0
        for dest in _SCIENCE_FIELDS:
            fv = FieldView(self, fields, grid, row, all_fields[dest], None)
            self.fields[dest] = fv
            row += fv.rows_used
        lay.addWidget(fields)
        # opened by the main window (mpc_dialog)
        self.mpc_guide = set_role(ClickableLabel(_('Reporting asteroids: how to start…')), 'link')
        lay.addWidget(self.mpc_guide)
        return host

    # ── the window's own options, the output section, live stacking ─────

    def add_run_option(self, widget: QCheckBox) -> None:
        """An option that is not a command-line flag, under the run mode."""
        self.run_options.addWidget(widget)
        self._run_widgets.append(widget)
        self.refresh_detail()

    def add_output_option(self, widget: QWidget) -> None:
        """The same in the *Output* section."""
        self.output_options.addWidget(widget)
        self._output_widgets.append(widget)
        widget.setVisible(self.output_open)

    def set_output_open(self, on: bool) -> None:
        self.output_open = bool(on)
        self.fields['output'].set_visible(self.output_open)
        self._show_temp_dir()
        for w in self._output_widgets:
            w.setVisible(self.output_open)
        self.output_btn.setText(f"{'▾' if self.output_open else '▸'} {_('Output')}")
        self.refresh_output_summary()

    def set_output_note(self, text: str) -> None:
        """What is saved besides the stack, named on the folded line."""
        self._output_note = text
        self.refresh_output_summary()

    def refresh_output_summary(self) -> None:
        parts = [self.model.output_text(), self._output_note]
        self.output_summary.setText('' if self.output_open else '  ·  '.join(p for p in parts if p))

    def set_space_low(self, low: bool) -> None:
        """Too little room for the temporary files: the folder for them shows without opening
        *Output*, being the way out."""
        self._space_low = bool(low)
        self._show_temp_dir()

    def _show_temp_dir(self) -> None:
        self.fields['temp_dir'].set_visible(self.output_open or self._space_low)

    def set_live_offered(self, on: bool) -> None:
        """*Live stacking* shows for a folder that may still be filling, or when switched off."""
        self.fields['live'].set_visible(bool(on) or self.model.is_changed('live'))

    def apply_camera(self) -> None:
        """After File > My camera (or the first-run question): its tip and options."""
        self.refresh_visibility()
        self.refresh_camera_label()

    def refresh_camera_label(self) -> None:
        """The scanned folder's camera note, or with no folder chosen the picked camera's tip
        and a link to its guide."""
        import html

        from src import camera_choice
        from src.qt_app import theme
        note = self.model.camera_note
        if note:
            self.camera_label.setTextFormat(Qt.TextFormat.PlainText)
            self.camera_label.setText(note)
        elif not str(self.model.get('directory') or '').strip() and camera_choice.chosen():
            cam = camera_choice.chosen()
            self.camera_label.setTextFormat(Qt.TextFormat.RichText)
            self.camera_label.setText(
                f'{html.escape(_(cam.tip))} <a href="{camera_choice.page_url(cam)}" '
                f'style="color: {theme.ACCENT2}">'
                f'{html.escape(_("Guide"))}</a>')
        else:
            self.camera_label.setText('')
        self.camera_label.setVisible(bool(self.camera_label.text()))

    def refresh_mode(self) -> None:
        """Show what the current mode (Stacking or Science) uses, hide the rest. Both use every
        field of the main form, which has its own rules (the output section, live stacking)."""
        science = self.model.app_mode == 'science'
        self.goal.setVisible(not science)
        self.science.setVisible(science)
        self._refresh_science_fields()
        self._refresh_gas_box()
        self.refresh_visibility()
        self.refresh_toggle_text()

    def refresh_detail(self) -> None:
        """Simple or Advanced: Simple leaves out saved settings, Additional options and the run
        options, except a run option that is on, and counts the changed settings out of sight."""
        simple = self.model.simple
        for w in self._run_widgets:
            w.setVisible(not simple or w.isChecked())
        self.settings_row.setVisible(not simple)
        self.bar.setVisible(not simple)
        self.advanced.setVisible(self._advanced_shown and not simple)
        n = self.model.changed_out_of_sight() if simple else 0
        self.simple_note.setText(_('Advanced settings in use: {n}  ·  Show', n=n))
        self.simple_note.setVisible(n > 0)

    def _show_changed(self) -> None:
        """The Simple form's note: Advanced mode, listing just the changed settings."""
        self.model.set_simple(False)
        self.search.clear()
        self.changed_only.setChecked(True)
        if not self._advanced_shown:
            self.toggle_advanced()

    def _refresh_science_fields(self) -> None:
        shown = self.model.science_fields()
        for dest in _SCIENCE_FIELDS:
            self.fields[dest].set_visible(dest in shown)
        self.mpc_guide.setVisible('mpc_observer' in shown)

    def schedule_rescan(self) -> None:
        """Scan the folder once typing pauses."""
        self._rescan_timer.start(RESCAN_DEBOUNCE_MS)

    # ── model signals ───────────────────────────────────────────────────

    def _on_value(self, dest: str) -> None:
        fv = self.fields.get(dest)
        if fv is not None:
            fv.load()
        if dest == 'merge':
            self._refresh_merge_box()
        if dest == 'gas_layers':
            self._refresh_gas_box()
        if self.model.group_of.get(dest) == SCIENCE_GROUP:
            self._refresh_science_fields()
        if self.changed_only.isChecked():
            self.refresh_visibility()
        self.refresh_toggle_text()
        if dest in ('output', 'directory'):
            self.refresh_output_summary()

    def _merge_toggled(self, on: bool) -> None:
        self.model.set_merge_previous(on)

    def _refresh_merge_box(self) -> None:
        prev = self.model.previous_stacks
        self.merge_box.blockSignals(True)
        if prev:
            name = self.model.inferred[0] or ''
            frames = sum(s['frames'] for s in prev)
            self.merge_box.setText(_(
                'Add {n} earlier stack(s) of {name} ({frames} frames) to this one',
                n=len(prev), name=name, frames=frames))
            self.merge_box.setChecked(self.model.merge_previous())
        self.merge_box.setVisible(bool(prev))
        self.merge_box.blockSignals(False)

    def _refresh_gas_box(self) -> None:
        """Offered for a folder of several sessions (the scan cannot see which filter each had)."""
        self.gas_box.blockSignals(True)
        self.gas_box.setChecked(bool(self.model.get('gas_layers')))
        self.gas_box.setVisible(self.model.several_sessions and self.model.in_use('gas_layers'))
        self.gas_box.blockSignals(False)

    def _on_scanned(self) -> None:
        self._refresh_merge_box()
        self._refresh_gas_box()
        self.refresh_detail()                # an offer that came or went changes the count
        self.refresh_camera_label()
        fv = self.fields.get('directory')
        if fv is not None and fv.hint is not None:
            # the target's name is on the line below
            fv.hint.setText(self.model.data_summary or self.model.count_text or getattr(fv, '_dir_summary', ''))

    # ── additional options: visibility, search ──────────────────────────

    def refresh_visibility(self) -> None:
        """Show or hide expert groups/fields (or, while searching, the matching fields).
        Hidden fields keep their values, so ``read_form`` is unaffected."""
        expert = self.expert.isChecked()
        terms = self.search.text().lower().split()
        only_changed = self.changed_only.isChecked()
        from src import camera_choice
        origin_options = camera_choice.shows_origin_options(camera_choice.chosen())
        matches = {g: 0 for g in self.model.schema}
        elsewhere = 0
        for dest, fv in self.fields.items():
            if fv.group is None:
                continue
            if terms:
                visible = all(t in fv.haystack for t in terms)
            else:
                visible = expert or not fv.expert
                if (dest in camera_choice.ORIGIN_ONLY_DESTS and not origin_options
                        and not self.model.is_changed(dest)):
                    visible = False         # only does something on an Origin session
            if only_changed:
                visible = visible and self.model.is_changed(dest)
            if visible and not self.model.in_use(dest):
                visible = False
                elsewhere += fv.group == SCIENCE_GROUP
            if visible:
                matches[fv.group] += 1
            fv.set_visible(visible)
        filtering = bool(terms) or only_changed
        if filtering:
            groups = [g for g in self.model.schema if matches[g]]
        else:
            groups = [g for g in self.model.schema if (expert or not _is_expert_group(g))
                      and (g != SCIENCE_GROUP or self.model.app_mode == 'science')]
        self.nav.blockSignals(True)
        self.nav.clear()
        for g in groups:
            text = f'{_(g)}  ({matches[g]})' if filtering else _(g)
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, g)
            self.nav.addItem(item)
        self.nav.blockSignals(False)
        self.no_match.setVisible(not groups)
        self.in_science.setText(_('{n} matching settings are in Science mode', n=elsewhere))
        self.in_science.setVisible(filtering and elsewhere > 0)
        if not groups:
            self._current_group = None
            for page in self.pages.values():
                page.hide()
            return
        self.show_group(self._current_group if self._current_group in groups else groups[0])

    def show_group(self, group: str) -> None:
        self._current_group = group
        for g, page in self.pages.items():
            page.setVisible(g == group)
        for i in range(self.nav.count()):
            if self.nav.item(i).data(Qt.ItemDataRole.UserRole) == group:
                self.nav.blockSignals(True)
                self.nav.setCurrentRow(i)
                self.nav.blockSignals(False)
                break

    def _on_nav(self, row: int) -> None:
        item = self.nav.item(row)
        if item is not None:
            self.show_group(item.data(Qt.ItemDataRole.UserRole))

    def _on_changed_only(self, on: bool) -> None:
        if on and not self._advanced_shown:
            self.toggle_advanced()
        if on:
            self.expert.setChecked(True)     # a changed expert option must not hide behind the toggle
        self.refresh_visibility()

    def _on_search(self, _text: str) -> None:
        if self.search.text().strip() and not self._advanced_shown:
            self.toggle_advanced()
        self.refresh_visibility()

    def toggle_advanced(self) -> None:
        self._advanced_shown = not self._advanced_shown
        self.refresh_toggle_text()
        if self._advanced_shown:
            self.expanded.emit(self.bar)

    def refresh_toggle_text(self) -> None:
        """'▸ Additional options · 2 changed': a change made behind the collapsed section stays
        visible from the main form."""
        n = self.model.changed_in_groups()
        arrow = '▾' if self._advanced_shown else '▸'
        suffix = '  ·  ' + _('{n} changed', n=n) if n else ''
        self.toggle_btn.setText(f"{arrow} {_('Additional options')}{suffix}")
        self.refresh_detail()

    # ── saved settings ──────────────────────────────────────────────────

    def refresh_presets(self, select: str = '') -> None:
        self.preset_combo.clear()
        self.preset_combo.addItems(sorted(self.model.presets()))
        i = self.preset_combo.findText(select) if select else -1
        self.preset_combo.setCurrentIndex(i)

    def _save_preset_dialog(self) -> None:
        name, ok = QInputDialog.getText(self, _('Save settings'), _('Name for these settings:'),
                                        text=self.preset_combo.currentText())
        if ok and self.model.save_preset(name):
            self.refresh_presets(select=name.strip())

    def _load_preset(self) -> None:
        state = self.model.presets().get(self.preset_combo.currentText())
        if state is not None:
            self.model.apply_preset(state)

    def _delete_preset(self) -> None:
        if self.model.delete_preset(self.preset_combo.currentText()):
            self.refresh_presets()

    # ── convenience ─────────────────────────────────────────────────────

    def field_choices(self, dest: str) -> List[str]:
        f = self.model.fields.get(dest)
        return list(f['choices'] or []) if f else []

