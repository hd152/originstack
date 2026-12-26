"""The Setup form's state, without any widgets.

``FormModel`` is built from ``desktop_control.get_form_schema()`` (one entry per CLI flag) and
holds one value per ``dest``. It knows which values differ from their defaults, which are
submitted to the run (``read_form``), the folder scan (frame counts, inferred target, camera
note), saved presets and the "This run" description. The widgets in ``setup_form`` only show
and edit it, so everything here is testable without a display.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QObject, Signal

from src.desktop_common import (
    _COMMON_DESTS,
    _DESKTOP_DEFAULTS,
    _NO_CHANGE_MARK,
    _PICKER_DESTS,
    _PICTURE_DESTS,
    _RUN_MODES,
    _SCIENCE_CARD_DESTS,
    _SCIENCE_CARDS,
    _SCIENCE_FIELDS,
    _STACKING_ONLY_DESTS,
    _TARGET_CARDS,
    _TYPE_TO_CARD,
    APP_MODES,
    SCIENCE_GROUP,
    _field_label_ui,
    _frame_count,
    _from_source,
    _target_label,
)
from src.i18n import _


class FormModel(QObject):
    """Values of every Setup field, keyed by the argparse ``dest``."""

    #: a value changed (dest)
    value_changed = Signal(str)
    #: the folder scan finished: frame counts, inferred target or camera note may differ
    scanned = Signal()
    #: Stacking / Science switched, or Science's "finish the picture" box
    mode_changed = Signal()
    #: Simple / Advanced switched
    detail_changed = Signal()

    def __init__(self, schema: Optional[Dict[str, List[Dict[str, Any]]]] = None, parent=None):
        super().__init__(parent)
        if schema is None:
            from src.desktop_control import get_form_schema
            schema = get_form_schema()
        self.schema = schema
        # One field per dest: a dest two flags share (--cosmic-ray-rejection and its --no-
        # form) takes the field of its last action, which is what build_argv_from_form resolves.
        self.fields: Dict[str, Dict[str, Any]] = {}
        self.group_of: Dict[str, str] = {}
        for group, fields in schema.items():
            for f in fields:
                self.fields[f['dest']] = f
                self.group_of[f['dest']] = group
        self.values: Dict[str, Any] = {}
        # What each value started as. ``read_form`` submits only a dest that differs: submitting
        # every field would mark them all "explicit" and stop --auto tuning them.
        self.initial: Dict[str, Any] = {}
        self.app_mode = 'stack'
        self.science_picture = False       # Science: run the post-processing (Phase 4) too
        self.simple = False                # the window shows only what most runs need
        self.path_dests: set = set()
        for dest, f in self.fields.items():
            v = _DESKTOP_DEFAULTS.get(dest, self._default(f))
            self.values[dest] = v
            self.initial[dest] = v
            if f.get('widget'):
                self.path_dests.add(dest)

        self.data_summary = ''
        self.frame_counts: Dict[str, int] = {}
        # (name, type, source) the session/header/folder suggest -- local lookups only.
        self.inferred: Tuple[Optional[str], Optional[str], Optional[str]] = (None, None, None)
        self.camera_note = ''
        self.several_sessions = False         # or one through several filters: gas layers are offered
        self.previous_stacks: List[Dict[str, Any]] = []   # earlier stacks of this target
        self.video = False            # the folder holds video of the Moon, the Sun or a planet
        self.video_temp_bytes = 0     # temporary disk the largest of them needs
        self.has_video = False        # any video at all: the Moon and planets card can be used
        self.count_text = ''          # shown under the folder field
        self.suggested: Optional[str] = None       # the target card the folder suggests

    @staticmethod
    def _default(field: Dict[str, Any]) -> Any:
        kind, default = field['kind'], field['default']
        if kind in ('bool_true', 'bool_false'):
            return bool(default)
        if isinstance(default, list):
            return ', '.join(str(d) for d in default)
        return '' if default is None else str(default)

    # ── values ──────────────────────────────────────────────────────────

    def get(self, dest: str, default: Any = '') -> Any:
        return self.values.get(dest, default)

    def set(self, dest: str, value: Any, rescan: bool = True) -> None:
        """Set a value. ``rescan=False`` for a folder being typed: the caller rescans once the
        typing pauses (every partial path that exists would otherwise be scanned)."""
        if dest not in self.values:
            return
        if isinstance(self.initial[dest], bool):
            value = bool(value)
        elif value is None:
            value = ''
        else:
            value = str(value)
        if self.values[dest] == value:
            return
        self.values[dest] = value
        self.value_changed.emit(dest)
        if dest == 'directory' and rescan:
            self.rescan_directory()

    def is_changed(self, dest: str) -> bool:
        return self.values[dest] != self.initial.get(dest)

    def reset(self, dest: str) -> None:
        self.set(dest, self.initial[dest])

    # ── Stacking / Science ──────────────────────────────────────────────

    def set_app_mode(self, mode: str, picture: Optional[bool] = None) -> None:
        """Switch between Stacking and Science (``picture``: Science's "finish the picture"
        box). No value changes: what the other mode set waits, unused, until it is back."""
        mode = mode if mode in {m[0] for m in APP_MODES} else 'stack'
        picture = self.science_picture if picture is None else bool(picture)
        if (mode, picture) != (self.app_mode, self.science_picture):
            self.app_mode, self.science_picture = mode, picture
            self.mode_changed.emit()

    def in_use(self, dest: str) -> bool:
        """Whether the current mode uses this setting. One it does not is neither shown nor
        submitted: a measurement ticked in Science must not run unseen in Stacking."""
        if self.app_mode != 'science':
            return self.group_of.get(dest) != SCIENCE_GROUP
        if dest in _SCIENCE_FIELDS:
            return dest in self.science_fields()     # an AAVSO report needs its light curve
        if dest in _STACKING_ONLY_DESTS:
            return False
        return self.science_picture or dest not in _PICTURE_DESTS

    def science_on(self, key: str) -> bool:
        """A card is ticked when its first setting is; the rest can be turned off on their own."""
        return bool(self.get(next(iter(next(c[3] for c in _SCIENCE_CARDS if c[0] == key)))))

    def toggle_science(self, key: str) -> None:
        sets = next(c[3] for c in _SCIENCE_CARDS if c[0] == key)
        on = not self.science_on(key)
        for d, v in sets.items():
            self.set(d, v if on else self.initial[d])

    def science_fields(self) -> List[str]:
        """The fields to show under the Science cards."""
        wanted = {'transient_detect'}
        for card in _SCIENCE_CARDS:
            if self.science_on(card[0]):
                wanted.update(card[4])
        return [d for d in _SCIENCE_FIELDS if d in wanted]

    def read_form(self) -> Dict[str, Any]:
        """``{dest: value}`` of the fields changed from their defaults (see ``initial``) that
        the current mode uses. Science without a picture stops at the linear stack."""
        form = {d: v for d, v in self.values.items()
                if (v != self.initial.get(d) or d in _DESKTOP_DEFAULTS) and self.in_use(d)}
        if self.app_mode == 'science' and not self.science_picture:
            form['linear_only'] = True
        return form

    def changed_settings(self) -> List[str]:
        """Labels of the settings changed from their defaults, not counting the folders or what
        the cards and run mode set."""
        card_dests = _SCIENCE_CARD_DESTS | {'transient_detect'}
        return [_field_label_ui(self.fields[d]) for d in self.fields
                if d not in _PICKER_DESTS and d not in _NO_CHANGE_MARK and self.in_use(d)
                and d not in card_dests and self.is_changed(d)]

    def changed_in_groups(self) -> int:
        """How many settings behind "Additional options" differ from their defaults."""
        shown = _SCIENCE_CARD_DESTS | set(_SCIENCE_FIELDS)
        return sum(1 for d in self.fields
                   if d not in _COMMON_DESTS and d not in _PICKER_DESTS and d not in shown
                   and self.in_use(d) and self.is_changed(d))

    # ── Simple / Advanced ───────────────────────────────────────────────

    def set_simple(self, on: bool) -> None:
        """Show the short window or the whole one. Only what is shown changes: a setting made in
        Advanced still applies in Simple, which counts them (``changed_out_of_sight``)."""
        if bool(on) != self.simple:
            self.simple = bool(on)
            self.detail_changed.emit()

    def changed_out_of_sight(self) -> int:
        """How many changed settings the Simple form has nothing on show for."""
        on_show = [str(self.get('from_stack') or '').strip() and self.in_use('from_stack'),  # the line over Start
                   self.merge_previous(),                                             # the two offers
                   self.get('gas_layers') and self.several_sessions and self.in_use('gas_layers')]
        return self.changed_in_groups() - sum(map(bool, on_show))

    # ── target cards and run mode (views over target_type / comet_mode / preset) ─────

    def selected_target(self) -> Optional[str]:
        """The card matching the fields, or None for a type no card shows."""
        if self.planet_picked():
            return 'planet'
        if self.get('comet_mode'):
            return 'comet'
        tt = self.get('target_type')
        for card in _TARGET_CARDS:
            if card[3] == tt and not card[4]:
                return card[0]
        return None

    def selected_mode(self) -> Optional[str]:
        preset = self.get('preset')
        return next((m[0] for m in _RUN_MODES if m[3] == preset), None)

    def planet_picked(self) -> bool:
        return (self.get('planetary_align') or 'off') != 'off'

    def stacks_video(self) -> bool:
        """The run is the planetary stacker's: by the card, or because the folder shows a planet."""
        return self.in_use('planetary_align') and (self.video or (self.planet_picked() and self.has_video))

    def pick_target(self, key: str) -> None:
        card = next(c for c in _TARGET_CARDS if c[0] == key)
        self.set('target_type', card[3])
        self.set('comet_mode', card[4])
        if (key == 'planet') != self.planet_picked():       # 'frame', set by hand, stays
            self.set('planetary_align', 'multipoint' if key == 'planet' else 'off')

    def pick_mode(self, key: str) -> None:
        self.set('preset', next(m[3] for m in _RUN_MODES if m[0] == key))

    def example(self):
        """The example image path and caption for the selected card (the suggested one under
        Auto-detect), or (None, '')."""
        from src.desktop_common import _EXAMPLES_DIR
        if self.app_mode == 'science':
            return None, ''
        key = self.selected_target()
        if key == 'auto' and self.suggested:
            key = self.suggested
        card = next((c for c in _TARGET_CARDS if c[0] == key), None)
        if card and card[5] and (_EXAMPLES_DIR / card[5]).exists():
            return _EXAMPLES_DIR / card[5], _(card[6])
        return None, ''

    # ── the folder ──────────────────────────────────────────────────────

    def rescan_directory(self) -> None:
        directory = str(self.get('directory')).strip()
        self.data_summary = ''
        self.frame_counts = {}
        self.inferred = (None, None, None)
        self.camera_note = ''
        self.several_sessions = False
        self.previous_stacks = []
        self.video, self.video_temp_bytes, self.has_video = False, 0, False
        self.count_text = ''
        self.suggested = None
        if directory and os.path.isdir(directory):
            try:
                self._scan(directory)
            except Exception:
                self.count_text = ''
        self.suggested = 'planet' if self.video else _TYPE_TO_CARD.get(self.inferred[1] or '')
        self.scanned.emit()

    def _scan(self, directory: str) -> None:
        from src.frame_discovery import (
            discover_calibration_tree,
            discover_frames,
            group_lights_by_filter,
            lights_subfolder,
            scan_session_tree,
        )
        found = discover_frames(directory)
        counts = {k: len(v) for k, v in found.items()}
        lights = list(found.get('light', []))
        self.several_sessions = len(group_lights_by_filter(lights)) > 1
        lookup_dir = directory
        cache: dict = {}

        def _disc(d):
            # each folder's headers read once (the scan, then the counts)
            if d not in cache:
                cache[d] = discover_frames(d)
            return cache[d]
        if sum(counts.values()) and lights_subfolder(directory, _disc):
            # the run's rule (cli): lights/ beside another program's results in the folder
            counts, lights = {}, []
        if sum(counts.values()) == 0:
            # the run's own split (cli._split_off_calibration_dirs): sessions, and a
            # calibration library beside them (the DWARF layout) counted with its subfolders
            subs = [os.path.join(directory, d) for d in os.listdir(directory)
                    if os.path.isdir(os.path.join(directory, d))]
            sessions, cal_dirs, _skipped = scan_session_tree(subs, root_has_lights=False,
                                                             discover=_disc)
            session_lights = []
            for d in sessions:
                for k, v in _disc(d).items():
                    counts[k] = counts.get(k, 0) + len(v)
                    if k == 'light':
                        session_lights.append(v)
            for d in cal_dirs:
                for k, v in discover_calibration_tree(d).items():
                    counts[k] = counts.get(k, 0) + len(v)
            self.several_sessions = len(session_lights) > 1 or (
                len(session_lights) == 1 and len(group_lights_by_filter(session_lights[0])) > 1)
            if len(session_lights) == 1:
                # one session: the run stacks it as a single folder; look it up the same
                # way (its info.json, its folder name)
                lights = list(session_lights[0])
                lookup_dir = sessions[0]
        from src.live_stack import folder_videos
        self.has_video = bool(folder_videos(directory))
        videos = self._planetary_videos(directory, counts, lights)
        if videos:
            from src.io_video import unpacked_bytes
            self.video = True
            self.video_temp_bytes = max(map(unpacked_bytes, videos))
            counts, lights = {'video': len(videos)}, []
            self.several_sessions = False
        parts = ', '.join(_frame_count(k, v) for k, v in counts.items() if v)
        self.data_summary = parts
        self.frame_counts = counts
        text = parts or _('no frames found')
        if lights:
            # The same local lookups the run starts with (info.json name, FITS OBJECT, folder
            # name), but never SIMBAD from here.
            from src.desktop_control import unprofiled_camera
            from src.session_info import load_session_info
            from src.target_inference import infer_target_from_metadata
            si = load_session_info(lookup_dir)
            name, ttype, _conf, src = infer_target_from_metadata(
                lookup_dir, lights, use_simbad=False,
                session_name=si.object_name if si else None)
            if ttype == 'unknown':
                ttype = None
            self.inferred = (name, ttype, src)
            self.previous_stacks = self._find_previous(directory, name)
            cam_name = unprofiled_camera(lights)
            if cam_name:
                self.camera_note = _(
                    'Camera: {name}. The learned sharpening was trained on Origin data: it '
                    'runs after the star widths are rescaled, and --auto picks it only when '
                    'stars can be measured.', name=cam_name)
            if name:
                text += f'  ·  {name}' + (f', {_from_source(src)}' if _from_source(src) else '')
        self.count_text = text

    @staticmethod
    def _planetary_videos(directory: str, counts: Dict[str, int], lights: list) -> List[str]:
        """The folder's videos when the run will give them to the planetary stacker (as
        ``cli._route_root_video`` does), else none. SER of anything but a planet is lights."""
        from src.io_ser import is_ser_virtual_path
        from src.live_stack import folder_videos, live_folder_state
        from src.planetary import looks_planetary
        if sum(counts.values()) != sum(is_ser_virtual_path(f.path) for f in lights):
            return []                                   # pictures too: an ordinary session
        kind, folder, _age, _n = live_folder_state(directory)
        if kind != 'video' or folder != directory:
            return []
        videos = folder_videos(directory)
        if videos and videos[0].lower().endswith('.ser') and not looks_planetary(videos[0]):
            return []
        return videos

    def _find_previous(self, directory: str, name: Optional[str]) -> List[Dict[str, Any]]:
        """Earlier stacks of this target next to the folder, in the output folder and in the
        last output folder."""
        from src.desktop_control import load_app_setting
        from src.previous_stacks import find_previous_stacks
        out = str(self.get('output')).strip()
        if out.lower().endswith(('.fits', '.fit')):
            out = os.path.dirname(out)
        last = load_app_setting('last_output', '')
        dirs = [out, last if isinstance(last, str) else '', directory,
                os.path.dirname(os.path.abspath(directory))]
        try:
            return find_previous_stacks(name, dirs)
        except Exception:
            return []

    def merge_previous(self) -> bool:
        """True when the merge field holds exactly the earlier stacks found for this folder."""
        paths = ','.join(s['path'] for s in self.previous_stacks)
        return bool(paths) and str(self.get('merge')) == paths

    def set_merge_previous(self, on: bool) -> None:
        """One click: add the earlier stacks of this target (``--merge``), or clear them."""
        if on:
            self.set('merge', ','.join(s['path'] for s in self.previous_stacks))
        elif self.merge_previous():
            self.set('merge', '')

    def target_text(self) -> str:
        """The target in one line, for the folded cards: the choice, or what was detected."""
        key = self.selected_target()
        if key is None:
            return _('{label} (your choice)', label=_target_label(self.get('target_type')))
        if key != 'auto':
            return _('{label} (your choice)',
                     label=next(_(c[1]) for c in _TARGET_CARDS if c[0] == key))
        if self.video:
            return _('Moon, Sun or planet video')
        name, ttype = self.inferred[0], self.inferred[1]
        if ttype:
            label = _target_label(ttype)
            return (_('{label} ({name}, detected)', label=label, name=name) if name
                    else _('{label} (detected)', label=label))
        return _(_TARGET_CARDS[0][1]) + (f' ({name})' if name else '')

    def output_text(self) -> str:
        """Where the stack will be saved ('' with neither an output nor a light-frames folder)."""
        output = str(self.get('output') or '').strip()
        directory = str(self.get('directory') or '').strip()
        if output or not directory:
            return output
        folder = os.path.abspath(directory.rstrip('/\\'))
        return (os.path.join(os.path.dirname(folder), os.path.basename(folder) + '_stacked.fits')
                + '  ' + _('(next to the folder; never overwrites)'))

    def auto_card_text(self) -> str:
        """The Auto-detect card's description: what it will start from, once known."""
        if self.video:
            return _('Moon, Sun or planet video')
        _name, ttype = self.inferred[0], self.inferred[1]
        if self.suggested and ttype:
            label = _target_label(ttype)
            return (_('Will start from: {label} ({name}).', label=label, name=_name) if _name
                    else _('Will start from: {label}.', label=label))
        return _(_TARGET_CARDS[0][2])

    # ── saved settings ("My settings") ──────────────────────────────────

    @staticmethod
    def presets() -> Dict[str, Dict[str, Any]]:
        from src.desktop_control import load_app_setting
        data = load_app_setting('setup_presets', {})
        return data if isinstance(data, dict) else {}

    def save_preset(self, name: str) -> bool:
        from src.desktop_control import save_app_setting
        name = name.strip()
        if not name:
            return False
        presets = self.presets()
        presets[name] = self.preset_state()
        save_app_setting('setup_presets', presets)
        return True

    def delete_preset(self, name: str) -> bool:
        from src.desktop_control import save_app_setting
        presets = self.presets()
        if presets.pop(name, None) is None:
            return False
        save_app_setting('setup_presets', presets)
        return True

    def preset_state(self) -> Dict[str, Any]:
        """The settings as a saved preset: what differs from the defaults, without the folders
        and files, which belong to one session."""
        state = {d: v for d, v in self.read_form().items()
                 if d not in self.path_dests and d != 'linear_only'}
        if self.app_mode == 'science':
            state['_science'] = {'picture': self.science_picture}
        return state

    def apply_preset(self, state: Dict[str, Any]) -> None:
        """Put a saved preset on the form: every setting not in it returns to its default (a
        preset is the whole of what it describes, not a patch on the previous one); the
        folders stay as they are."""
        science = state.get('_science')
        if isinstance(science, dict):
            self.set_app_mode('science', bool(science.get('picture')))
        elif any(self.group_of.get(d) == SCIENCE_GROUP for d in state):
            self.set_app_mode('science', True)      # saved before the modes: both ran then
        else:
            self.set_app_mode('stack')
        for dest in list(self.values):
            if dest in self.path_dests:
                continue
            self.set(dest, state.get(dest, self.initial.get(dest)))

    # ── remembered folders ──────────────────────────────────────────────

    def remember_folders(self) -> None:
        from src.desktop_control import save_app_setting
        for dest in ('directory', 'output'):
            value = str(self.get(dest)).strip()
            if dest == 'output' and value.lower().endswith(('.fits', '.fit')):
                value = os.path.dirname(value)    # the folder, so the next stack never overwrites
            if value:
                save_app_setting(f'last_{dest}', value)

    def restore_folders(self) -> None:
        """Put back the folders of the last run, where nothing has been typed yet."""
        from src.desktop_control import load_app_setting
        for dest in ('directory', 'output'):
            saved = load_app_setting(f'last_{dest}', '')
            if dest in self.values and not self.get(dest) and isinstance(saved, str) and saved \
                    and os.path.isdir(saved):
                self.set(dest, saved)

    # ── "This run" ──────────────────────────────────────────────────────

    def describe_run(self) -> List[Tuple[str, str]]:
        """(heading, text) rows describing what Start will do with the current form."""
        v = self.values
        directory = str(v.get('directory') or '').strip()
        rows = [(_('Frames'), self.data_summary or
                 (_('No light frames found in that folder.') if directory
                  else _('Choose the folder with your light frames.')))]

        auto = bool(v.get('auto', True))
        rows += self._science_rows() if self.app_mode == 'science' else self._picture_rows(auto)

        changed = self.changed_settings()
        if changed:
            shown = (_('{settings} and {n} more', settings=', '.join(changed[:4]), n=len(changed) - 4)
                     if len(changed) > 4 else ', '.join(changed))
            rows.append((_('Changed'), shown))
        else:
            rows.append((_('Changed'), _('Nothing; defaults, tuned by --auto') if auto
                         else _('Nothing; defaults')))

        output = self.output_text()
        if output:
            rows.append((_('Output'), output))
        return rows

    def measurements(self) -> List[str]:
        """Names of what a Science run measures."""
        what = [_(c[1]) for c in _SCIENCE_CARDS if self.science_on(c[0])]
        if self.get('transient_detect'):
            what.append(_('Compare with an earlier stack'))
        return what

    def _science_rows(self) -> List[Tuple[str, str]]:
        """What a Science run measures, and what it does with the picture."""
        what = self.measurements()
        return [(_('Measure'), ', '.join(what) or _('Nothing yet: choose what to measure')),
                (_('Picture'), _('Finished picture too') if self.science_picture
                 else _('Plain preview of the stack, no post-processing'))]

    def _picture_rows(self, auto: bool) -> List[Tuple[str, str]]:
        """The target and run mode of a Stacking run."""
        v = self.values
        if self.stacks_video():
            return [(_('Target'), _('Moon, Sun or planet video')),
                    (_('Mode'), _('The sharpest frames of each video are aligned and stacked'))]
        rows = []
        name, inf_type, src = self.inferred
        if v.get('comet_mode'):
            target = _('Comet: a second stack aligned on the nucleus')
        elif not auto:
            target = _('Auto advisor off: no tuning for the target')
        elif v.get('target_type'):
            target = _('{label} (your choice)', label=_target_label(v['target_type']))
        elif inf_type and inf_type != 'unknown':
            label = _target_label(inf_type)
            if name and _from_source(src):
                target = _('Auto-detect: starts from {label} ({name}, {source}), then checks the frames',
                           label=label, name=name, source=_from_source(src))
            elif name:
                target = _('Auto-detect: starts from {label} ({name}), then checks the frames',
                           label=label, name=name)
            else:
                target = _('Auto-detect: starts from {label}, then checks the frames', label=label)
        else:
            target = _('Auto-detect from the frames after the first pass')
        rows.append((_('Target'), target))

        mode = self.selected_mode()
        rows.append((_('Mode'), next((_('{mode}. {description}', mode=_(m[1]), description=_(m[2]))
                                      for m in _RUN_MODES if m[0] == mode),
                                     _('Preset: {preset}', preset=v.get('preset')))))
        return rows
