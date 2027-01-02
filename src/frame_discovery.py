"""Frame discovery and classification."""
from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from src.filter_sets import annotate_header, canonical_filter
from src.io_fits import _read_fits_header
from src.models import FrameInfo
from src.utils import CAMERA_SETTING_KEYS, header_get_first, safe_print

_log = logging.getLogger("originstack")


def discover_frames(directory: str, masters_ok: bool = False) -> Dict[str, List[FrameInfo]]:
    """Discover FITS, RAW, TIFF, XISF, and SER files and classify them by
    heuristics and headers. A .ser file is expanded into one virtual
    ``path::frame_index`` entry per frame it contains (see src/io_ser.py).
    ``masters_ok``: a file with NCOMBINE > 1 is a frame, not another program's
    stack (inside a calibration type folder it is a library master)."""
    try:
        from src.io_raw import HAS_RAWPY, RAW_EXTENSIONS, read_raw_header
        _raw_exts: tuple = RAW_EXTENSIONS if HAS_RAWPY else ()
        if not HAS_RAWPY:
            _note_raw_without_rawpy(directory, RAW_EXTENSIONS)
    except Exception:
        _raw_exts = ()
    try:
        from src.io_tiff import HAS_TIFFFILE, TIFF_EXTENSIONS, read_tiff_header
        _tiff_exts: tuple = TIFF_EXTENSIONS if HAS_TIFFFILE else ()
    except Exception:
        _tiff_exts = ()
    try:
        from src.io_xisf import XISF_EXTENSIONS, read_xisf_header
        _xisf_exts: tuple = XISF_EXTENSIONS
    except Exception:
        _xisf_exts = ()
    try:
        from src.io_ser import expand_ser_files, is_ser_virtual_path, read_ser_frame_header
        _ser_files = expand_ser_files(directory)
    except Exception:
        def is_ser_virtual_path(path: str) -> bool:  # type: ignore[misc]
            return False
        _ser_files = []

    _all_exts = ('.fit', '.fits', '.fits.fz', '.fit.fz') + _raw_exts + _tiff_exts + _xisf_exts

    files = sorted(
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith(_all_exts) and not is_os_metadata(f)
    )
    files += _ser_files
    frames = {'light': [], 'dark': [], 'flat': [], 'bias': []}

    def _read_header(path: str) -> dict:
        if is_ser_virtual_path(path):
            return read_ser_frame_header(path)
        if _raw_exts and path.lower().endswith(_raw_exts):
            return read_raw_header(path)
        if _tiff_exts and path.lower().endswith(_tiff_exts):
            return read_tiff_header(path)
        if _xisf_exts and path.lower().endswith(_xisf_exts):
            return read_xisf_header(path)
        return _read_fits_header(path)

    with ThreadPoolExecutor() as ex:
        headers = list(ex.map(_read_header, files))
    n_dark_flats = 0
    unreadable = []
    for p, hdr in zip(files, headers):
        if not hdr or (_FALLBACK_HEADER_KEYS & hdr.keys() and 'NAXIS' not in hdr):
            unreadable.append(p)
            continue
        _merge_json_sidecar(p, hdr)
        _merge_dwarf_calibration_name(p, hdr)
        _backfill_temperature(hdr)
        _backfill_exposure(hdr)
        annotate_header(p, hdr)      # FILTER from the folder, --mono: as every loader does
        ftype = classify_frame(p, hdr, masters_ok=masters_ok)
        if ftype == 'skip':
            continue
        if ftype == 'darkflat':
            n_dark_flats += 1
            continue
        frames[ftype].append(FrameInfo(path=p, type=ftype, header=hdr))
    if n_dark_flats:
        safe_print(f"  Note: {n_dark_flats} dark flat(s) not used -- the flats are bias-corrected "
                   f"instead (keep bias frames in the folder)")
    _note_unreadable(unreadable)
    return frames


# What the RAW, TIFF and XISF header readers return for a file they could not open: these
# keys and no NAXIS (the FITS one returns an empty dict).
_FALLBACK_HEADER_KEYS = frozenset({'_RAW_FILE', '_TIFF_FILE', '_XISF_FILE'})
_UNREADABLE_NOTED: set = set()


def _note_unreadable(paths: List[str]) -> None:
    """Say, once per file, which files are left out because not even their header can be read
    (an interrupted copy, often 0 bytes). Kept as a light, such a file had no filter, size or
    camera: it split the session into two stacks, and as the first light it set up the run."""
    new = [p for p in paths if p not in _UNREADABLE_NOTED]
    if not new:
        return
    _UNREADABLE_NOTED.update(new)
    names = ', '.join(os.path.basename(p) for p in new[:5])
    more = f" and {len(new) - 5} more" if len(new) > 5 else ''
    safe_print(f"  WARNING: {len(new)} file(s) in '{os.path.basename(os.path.dirname(new[0]))}' "
               f"left out, damaged or still being copied: {names}{more}")


_RAW_NOTED: set = set()


def _note_raw_without_rawpy(directory: str, raw_exts: tuple) -> None:
    """Say once per folder that camera RAW files are there but cannot be read: without
    rawpy (an optional install from source; the packaged app has it) they were left out
    without a word, and a DSLR folder looked empty."""
    key = os.path.normcase(os.path.abspath(directory))
    if key in _RAW_NOTED:
        return
    try:
        n = sum(1 for f in os.listdir(directory) if f.lower().endswith(raw_exts))
    except OSError:
        return
    if n:
        _RAW_NOTED.add(key)
        safe_print(f"  NOTE: {n} camera RAW file(s) in '{os.path.basename(os.path.normpath(directory))}' "
                   f"left out: reading them needs rawpy (pip install rawpy)")


_JSON_FITS_MAP = (
    # (json_key, fits_key, transform_fn)
    ('iso',                'ISOSPEED', None),
    ('gain',               'GAIN',     None),
    ('captureTemperatureC','CCD-TEMP', None),
    ('exposureTimeMS',     'EXPTIME',  lambda v: v / 1000.0),
    ('bayerPattern',       'BAYERPAT', lambda v: str(v).upper()),
)


def _merge_json_sidecar(fits_path: str, hdr: dict) -> None:
    """Backfill FITS header from a co-located JSON sidecar (if present).

    Celestron Origin and similar apps write per-frame JSON sidecars with ISO,
    gain, temperature, etc. that may not be embedded in the FITS header.
    Only fills in keys that are absent from the header — never overwrites.
    """
    json_path = os.path.splitext(fits_path)[0] + '.json'
    if not os.path.isfile(json_path):
        return
    try:
        with open(json_path, 'r', encoding='utf-8') as fh:
            data = json.load(fh)
    except Exception:
        return
    for jkey, fkey, transform in _JSON_FITS_MAP:
        if fkey not in hdr and jkey in data and data[jkey] is not None:
            try:
                val = data[jkey]
                hdr[fkey] = transform(val) if transform else val
            except Exception:
                _log.debug("_merge_json_sidecar: ignored error", exc_info=True)


# DWARF calibration library names: 'dark_exp_30.000000_gain_60_bin_1_31C_stack_20.fits',
# 'bias_gain_2_bin_1.fits', 'flat_gain_2_bin_1_ir_1.fits'. Their headers hold only the
# frame size and Bayer pattern, so the exposure, gain, temperature and the number of
# frames the scope averaged come from the name. 'ir_N' is the filter position, kept as
# DWARFIR; FILTER is set from it only where the position's filter is known.
_DWARF_CAL_NAME = re.compile(
    r'^(bias|dark|flat)_(?:exp_(\d+(?:\.\d+)?)_)?gain_(\d+)_bin_(\d+)(?:_(-?\d+)C)?'
    r'(?:_ir_(\d+))?(?:_stack_(\d+))?\.fits?$', re.IGNORECASE)
# The DWARF filter positions: DWARFLAB's help page for the DWARF mini
# (https://help.dwarflab.com/en/docs/help-doc) names the flat files' 'ir_1' Astro and 'ir_2'
# Duo-Band. FILTER takes the name the scope's own lights write, so a flat matches them:
# 'Astro' and 'HO' (DWARF mini firmware 1.1.5.19, 2026-12; a 'Duo-Band' flat matched no
# light and no flat was used). 0 is not documented there; VIS (the standard filter) is our
# assumption for it. A position not listed keeps FILTER unset.
_DWARF_IR_FILTER = {0: 'VIS', 1: 'Astro', 2: 'HO'}


def _merge_dwarf_calibration_name(path: str, hdr) -> None:
    """Backfill a DWARF calibration frame's header from its file name (absent keys only)."""
    m = _DWARF_CAL_NAME.match(os.path.basename(path))
    if not m:
        return
    kind, exp, gain, binning, temp, ir, stack = m.groups()
    vals = {
        'EXPTIME': 0.0 if kind.lower() == 'bias' else (float(exp) if exp else None),
        'GAIN': int(gain), 'XBINNING': int(binning), 'YBINNING': int(binning),
        'CCD-TEMP': float(temp) if temp is not None else None,
        'NCOMBINE': int(stack) if stack else None,
        'DWARFIR': int(ir) if ir is not None else None,
        'FILTER': _DWARF_IR_FILTER.get(int(ir)) if ir is not None else None,
    }
    for k, v in vals.items():
        if v is not None and k not in hdr:
            hdr[k] = v


def _backfill_exposure(hdr: dict) -> None:
    """EXPTIME (seconds) from EXPOSURE when a capture program writes only that: the
    common convention is seconds (MaxIm DL), but a Vaonis Stellina writes milliseconds
    (``EXPOSURE = 10000`` on its 10 s frames), recognised by its INSTRUME."""
    if hdr.get('EXPTIME') is not None or hdr.get('EXPOSURE') is None:
        return
    try:
        v = float(hdr['EXPOSURE'])
    except (TypeError, ValueError):
        return
    if str(hdr.get('INSTRUME') or '').strip().lower().startswith('stellina'):
        v /= 1000.0
    hdr['EXPTIME'] = v


def _backfill_temperature(hdr) -> None:
    """``CCD-TEMP`` from ``DET-TEMP`` (DWARF) when absent: dark matching, the health
    check and the session report read the CCD-TEMP family."""
    try:
        if 'CCD-TEMP' not in hdr and hdr.get('DET-TEMP') is not None:
            hdr['CCD-TEMP'] = float(hdr['DET-TEMP'])
    except (TypeError, ValueError, KeyError):
        pass


# A calibration library folder beside the session folders ('calibration/{bias,dark,flat}'),
# and the type folders inside one. A file's type comes from its own name or header first;
# the folder types a file that names none.
CALIBRATION_DIR_NAMES = frozenset({'calibration', 'calibrations', 'calib', 'cali_frame',
                                   'cali_frames', 'calibration_frames'})
_CAL_TYPE_DIRS = {'bias': 'bias', 'biases': 'bias', 'offset': 'bias', 'offsets': 'bias',
                  'dark': 'dark', 'darks': 'dark', 'flat': 'flat', 'flats': 'flat',
                  'dwarf_dark': 'dark'}
# A project folder laid out the Siril / DeepSkyStacker way keeps its lights in 'lights/'
# beside 'darks/', 'flats/' and 'biases/', and that program's results in the folder itself.
LIGHT_DIR_NAMES = frozenset({'light', 'lights'})
# Where a session folder keeps its lights in a folder of their own (a DWARF dataset's raw/)
_SESSION_LIGHTS_DIRS = LIGHT_DIR_NAMES | {'raw'}
# A DWARF scope's own library splits each type folder by camera: CALI_FRAME/Dark/cam_0 is
# the telephoto camera, cam_1 the wide-angle one (DWARFLAB help documents). Only the
# telephoto camera is profiled, so a type folder with these subfolders gives cam_0 only.
_DWARF_TELE_DIR = 'cam_0'
_DWARF_CAM_DIRS = frozenset({'cam_0', 'cam_1'})


def _camera_subfolders(path: str) -> List[str]:
    """The folders of a type folder to read: itself, plus ``cam_0`` when it holds the
    DWARF camera split (``cam_1``, the wide-angle camera, is left out)."""
    try:
        subs = {s.lower(): s for s in os.listdir(path) if os.path.isdir(os.path.join(path, s))}
    except OSError:
        return [path]
    if _DWARF_TELE_DIR in subs:
        return [path, os.path.join(path, subs[_DWARF_TELE_DIR])]
    return [path]


def discover_calibration_tree(directory: str) -> Dict[str, List[FrameInfo]]:
    """Darks, flats and bias in ``directory`` and in its type subfolders (``bias/``,
    ``darks/``, ``flat/``...). Lights found there are not returned."""
    out: Dict[str, List[FrameInfo]] = {'dark': [], 'flat': [], 'bias': []}
    if not os.path.isdir(directory):
        return out

    def _take(path, kind):
        # in a type folder a file that names no type of its own -- or a master with
        # NCOMBINE, which elsewhere would be another program's stack -- is the folder's type
        found = discover_frames(path, masters_ok=kind is not None)
        for t in out:
            out[t].extend(found.get(t, []))
        if kind is not None:
            out[kind].extend(FrameInfo(path=f.path, type=kind, header=f.header)
                             for f in found.get('light', []))

    own = _CAL_TYPE_DIRS.get(os.path.basename(os.path.normpath(directory)).lower())
    for path in (_camera_subfolders(directory) if own else [directory]):
        _take(path, own)
    for sub in sorted(os.listdir(directory)):
        kind = _CAL_TYPE_DIRS.get(sub.lower())
        path = os.path.join(directory, sub)
        if kind is not None and os.path.isdir(path):
            for p in _camera_subfolders(path):
                _take(p, kind)
    return out


def is_calibration_dir(directory: str, discover=None) -> bool:
    """A calibration library folder: named like one, or holding only type subfolders --
    and no lights of its own (``session/`` with its lights beside ``darks/`` and
    ``flats/`` is a session)."""
    name = os.path.basename(os.path.normpath(directory)).lower()
    looks = name in CALIBRATION_DIR_NAMES
    if not looks:
        try:
            subs = [s for s in os.listdir(directory) if os.path.isdir(os.path.join(directory, s))]
        except OSError:
            return False
        looks = bool(subs) and all(s.lower() in _CAL_TYPE_DIRS for s in subs)
        if not looks and name in _CAL_TYPE_DIRS:
            # a type folder split by camera (CALI_FRAME/Dark with cam_0/ and cam_1/)
            looks = bool(subs) and all(s.lower() in _DWARF_CAM_DIRS for s in subs)
    return looks and not (discover or discover_frames)(directory)['light']


def lights_subfolder(directory: str, discover=None) -> Optional[str]:
    """The ``lights/`` (or ``light/``) subfolder of ``directory`` when it holds light
    frames, else None. Its lights are the ones to stack: FITS files in the folder itself
    are then another program's results (a Siril 0.99 stack carries no frame count, so
    the file alone does not say so)."""
    discover = discover or discover_frames
    try:
        subs = sorted(s for s in os.listdir(directory) if os.path.isdir(os.path.join(directory, s)))
    except OSError:
        return None
    for s in subs:
        if s.lower() in LIGHT_DIR_NAMES:
            path = os.path.join(directory, s)
            if discover(path)['light']:
                return path
    return None


def session_name(path: str) -> str:
    """The name a session goes by in messages and per-session stack files: its folder's
    name, or the folder above when the lights sit in a ``lights/`` or ``raw/`` folder of
    their own (two nights laid out as ``night1/raw`` and ``night2/raw`` would otherwise
    both be called 'raw', and their stacks would overwrite each other)."""
    p = os.path.normpath(os.path.abspath(path))
    base = os.path.basename(p)
    if base.lower() in _SESSION_LIGHTS_DIRS:
        parent = os.path.basename(os.path.dirname(p))
        if parent:
            return parent
    return base


def _nested_session(directory: str, discover, cancel_event=None):
    """``(lights_folder, calibration_dirs)`` when ``directory`` holds no lights of its own
    but is one whole session laid out in subfolders (a DWARF night copied as ``raw/``
    with ``calibration/`` and ``onboard_stack/`` beside it, or a Siril-style ``lights/``
    beside ``darks/`` and ``flats/``), else None. One level only: a folder of several
    sessions is not a session."""
    try:
        subs = [os.path.join(directory, s) for s in os.listdir(directory)
                if os.path.isdir(os.path.join(directory, s)) and not is_os_metadata(s)]
    except OSError:
        return None
    if not subs:
        return None
    sessions, cal, _skipped = scan_session_tree(subs, root_has_lights=False, discover=discover,
                                                cancel_event=cancel_event, _nested=False)
    if len(sessions) != 1:
        return None
    return sessions[0], cal


def scan_session_tree(subdirs, root_has_lights: bool, discover=None, cancel_event=None,
                      progress=None, _nested: bool = True):
    """``(sessions, calibration_dirs, skipped)`` for the subfolders of an input folder.
    A calibration library (``is_calibration_dir``) is not a session. When the folder
    itself holds no lights, a subfolder with no lights is not one either, unless it holds
    one session in subfolders of its own (``_nested_session``: its lights folder is the
    session and its calibration joins the library); otherwise, with calibration frames it
    joins the library, with nothing to stack (a capture app's own stack folder) it is
    skipped. ``discover`` replaces ``discover_frames``; ``cancel_event`` is checked per
    subfolder (raises ``RunCancelled``); ``progress`` is called as ``progress(done, total)``."""
    from src.models import RunCancelled
    discover = discover or discover_frames
    subdirs = sorted(subdirs)
    cal, sessions, skipped = [], [], []
    # beside a lights/ folder, darks/ and flats/ are its calibration even when their files
    # name no type (a DSLR's IMG_1234.CR2 darks would otherwise be taken as lights)
    beside_lights = root_has_lights or any(
        os.path.basename(os.path.normpath(d)).lower() in LIGHT_DIR_NAMES for d in subdirs)
    for i, d in enumerate(subdirs):
        if cancel_event is not None and cancel_event.is_set():
            raise RunCancelled("cancelled during frame discovery")
        if progress is not None:
            progress(i, len(subdirs))
        if is_calibration_dir(d, discover) or (
                beside_lights and os.path.basename(os.path.normpath(d)).lower() in _CAL_TYPE_DIRS):
            # beside lights (in the folder itself or a lights/ folder), a darks/ or flats/
            # folder is calibration too
            cal.append(d)
        elif root_has_lights or discover(d)['light']:
            sessions.append(d)
        elif _nested and (inner := _nested_session(d, discover, cancel_event)) is not None:
            sessions.append(inner[0])
            cal.extend(inner[1])
        elif any(discover_calibration_tree(d).values()):
            cal.append(d)
        else:
            skipped.append(d)
    if progress is not None:
        progress(len(subdirs), len(subdirs))
    return sessions, sorted(cal), skipped


def unique_frames(frames: List[FrameInfo]) -> List[FrameInfo]:
    """``frames`` without repeats of one file (the same folder reached through
    ``--cal-dir`` and as a calibration library, or a relative and an absolute path)."""
    seen, out = set(), []
    for f in frames:
        path = getattr(f, 'path', None)
        if not isinstance(path, str):
            out.append(f)
            continue
        base, sep, rest = path.partition('::')
        key = os.path.normcase(os.path.realpath(base)) + sep + rest
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def is_os_metadata(name: str) -> bool:
    """A file or folder the OS writes beside the data, never a frame: macOS
    AppleDouble files (``._Light_0001.fit``, 4 KB of resource fork with a frame's
    extension) and the ``__MACOSX`` folder a Finder zip unpacks to elsewhere."""
    return name.startswith('._') or name == '__MACOSX'


def classify_frame(path: str, header: dict, masters_ok: bool = False) -> str:
    name = os.path.basename(path).lower()
    # Skip files produced by this pipeline (stacked outputs). Matches both
    # the current CREATOR prefix and the pre-rename one (astro_stack.py ->
    # originstack.py) so outputs from older runs are still recognized.
    _creator = header.get('CREATOR', '')
    # RAWSTACK is written only on this pipeline's stacks: a multi-session combine
    # before 2.11.3 carried it without CREATOR/COMBINED and was taken as a light.
    if (header.get('COMBINED') or header.get('RAWSTACK') is not None
            or str(_creator).startswith(('astro_stack', 'originstack'))):
        return 'skip'
    # Skip the Celestron Origin app's own onboard live-stacked master preview
    # (already stacked + stretched) that it writes into the session folder
    # alongside the raw subs -- must not be treated as another light frame.
    if name in ('finalstackedmaster.tif', 'finalstackedmaster.tiff'):
        return 'skip'
    # The DWARF scopes' onboard stack ('stacked-16_NGC 869_30s60_...fits'), an RGB
    # cube written beside the raw subs: no NCOMBINE, so the check below misses it.
    if _is_dwarf_onboard_stack(name, header):
        return 'skip'
    imagetyp = _imagetyp_kind(header.get('IMAGETYP'))
    # Dark flats (darks matched to the flats) have no step of their own: the flats are
    # bias-corrected instead. Left in, 'dark' in the name made them darks for the lights.
    if _DARK_FLAT_NAME.search(name) or imagetyp == 'darkflat':
        return 'darkflat'
    # The file name comes first: some Origin flats carry IMAGETYP='LIGHT'.
    if 'dark' in name or imagetyp == 'dark':
        return 'dark'
    if 'flat' in name or imagetyp == 'flat':
        return 'flat'
    if 'bias' in name or imagetyp == 'bias' or header.get('EXPTIME', 1) == 0:
        return 'bias'
    # Another program's stack saved in the session folder (PixInsight/Siril/other
    # stackers record how many frames they combined). Taken as a light, an RGB cube
    # among the raw Bayer subs set the shape of the whole frame store when its name
    # sorted first, and every real sub then failed to fit. Only lights are checked:
    # master calibration frames carry NCOMBINE legitimately.
    if not masters_ok and (_combined_count(header) > 1 or _is_master_light(header)):
        return 'skip'
    return 'light'


def _is_master_light(header) -> bool:
    """PixInsight's integrated image: ``IMAGETYP = 'Master Light'``, with no frame count."""
    return re.sub(r'[^a-z]', '', str(header.get('IMAGETYP') or '').lower()) == 'masterlight'


def _is_dwarf_onboard_stack(name: str, header) -> bool:
    """The scope's own stack: a DWARF ``stacked*`` file, or a colour cube the scope itself
    wrote (``ORIGIN = 'DWARFLAB'``). A cube from other capture software that only names
    a DWARF telescope (debayered RGB lights) stays a light."""
    from src.camera_profile import _is_dwarflab
    try:
        if not _is_dwarflab(header):
            return False
        by_scope = str(header.get('ORIGIN') or '').strip().upper() == 'DWARFLAB'
        cube = int(header.get('NAXIS') or 0) == 3
    except (TypeError, ValueError, AttributeError):
        return False
    return name.startswith('stacked') or (by_scope and cube)


def _combined_count(header) -> int:
    for key in ('NCOMBINE', 'STACKCNT'):
        try:
            v = int(header.get(key) or 0)
        except (TypeError, ValueError):
            continue
        if v > 0:
            return v
    return 0


_DARK_FLAT_NAME = re.compile(r'dark[\s_.-]*flat|flat[\s_.-]*dark')


def _imagetyp_kind(value) -> Optional[str]:
    """The frame type an IMAGETYP header names, in any of the usual spellings: 'DARK',
    'Dark Frame', 'Flat Field', 'Bias Frame', 'Offset', 'ZERO', 'Dark Flat', 'Light
    Frame'... -> 'dark' / 'flat' / 'bias' / 'darkflat' / 'light', or None."""
    v = re.sub(r'[^a-z]', '', str(value or '').lower())
    if not v:
        return None
    v = v.removeprefix('master')         # PixInsight: 'Master Dark', 'Master Flat'
    if v.startswith(('darkflat', 'flatdark')):
        return 'darkflat'
    if v.startswith('dark'):
        return 'dark'
    if v.startswith('flat'):
        return 'flat'
    if v.startswith(('bias', 'offset', 'zero')):
        return 'bias'
    if v.startswith(('light', 'object', 'science')):
        return 'light'
    return None


def _frame_iso(f: FrameInfo):
    """Extract ISO/gain value from a frame's header."""
    return header_get_first(f.header, CAMERA_SETTING_KEYS)


def _frame_exptime(f: FrameInfo) -> Optional[float]:
    """Extract exposure time from a frame's header."""
    val = f.header.get('EXPTIME')
    if val is not None:
        try:
            return float(val)
        except (ValueError, TypeError):
            pass
    return None


def _frame_temp(f: FrameInfo) -> Optional[float]:
    """Extract CCD temperature (°C) from a frame's header."""
    from src.utils import header_get_first
    return header_get_first(
        f.header, ('CCDTEMP', 'CCD-TEMP', 'TEMPERAT', 'CCD_TEMP', 'DET-TEMP', 'SET-TEMP'),
        cast=float)


def select_matching_darks(lights: List[FrameInfo], darks: List[FrameInfo]) -> List[FrameInfo]:
    """Select dark frames that best match the light frames.

    Matching priority:
      1. ISO/gain (must match majority of lights)
      2. CCD temperature (dark current doubles every ~6 °C)
      3. Exposure time (prefer matching, but accept with scaling)
      4. Dimensions (must match)

    If all darks already share the same properties, returns them unchanged.
    If no darks match, returns all darks with a warning (better than nothing).
    """
    if not lights or not darks:
        return darks

    # Determine majority light properties
    light_isos = [str(_frame_iso(f)) for f in lights if _frame_iso(f) is not None]
    light_ets = [round(_frame_exptime(f), 1) for f in lights if _frame_exptime(f) is not None]
    light_temps = [_frame_temp(f) for f in lights if _frame_temp(f) is not None]
    light_dims = [(f.header.get('NAXIS2'), f.header.get('NAXIS1')) for f in lights]

    majority_iso = Counter(light_isos).most_common(1)[0][0] if light_isos else None
    majority_et = Counter(light_ets).most_common(1)[0][0] if light_ets else None
    majority_temp = sum(light_temps) / len(light_temps) if light_temps else None
    majority_dims = Counter(light_dims).most_common(1)[0][0] if light_dims else None

    # Check if all darks are already homogeneous — no filtering needed
    dark_isos = set(str(_frame_iso(f)) for f in darks if _frame_iso(f) is not None)
    dark_ets = set(round(_frame_exptime(f), 1) for f in darks if _frame_exptime(f) is not None)
    dark_temps_raw = [_frame_temp(f) for f in darks if _frame_temp(f) is not None]
    dark_temp_spread = (max(dark_temps_raw) - min(dark_temps_raw)) if len(dark_temps_raw) > 1 else 0
    if len(dark_isos) <= 1 and len(dark_ets) <= 1 and dark_temp_spread <= 2.0:
        return darks

    scored = []
    for d in darks:
        score = 0
        d_iso = str(_frame_iso(d)) if _frame_iso(d) is not None else None
        d_et = round(_frame_exptime(d), 1) if _frame_exptime(d) is not None else None
        d_temp = _frame_temp(d)
        d_dims = (d.header.get('NAXIS2'), d.header.get('NAXIS1'))

        # Dimension mismatch is disqualifying
        if majority_dims and d_dims != (None, None) and d_dims != majority_dims:
            score -= 1000

        # ISO match (most important: wrong ISO = wrong gain = wrong noise profile)
        if majority_iso is not None and d_iso is not None:
            if d_iso == majority_iso:
                score += 100
            else:
                score -= 100

        # Temperature match (dark current is exponential in temperature)
        if majority_temp is not None and d_temp is not None:
            delta = abs(d_temp - majority_temp)
            if delta <= 1.0:
                score += 30
            elif delta <= 3.0:
                score += 15
            elif delta <= 7.0:
                score += 5
            else:
                score -= 30   # Large mismatch: dark current will differ significantly

        # Exposure time match (helpful, but darks can be exposure-scaled)
        if majority_et is not None and d_et is not None:
            if abs(d_et - majority_et) < 0.5:
                score += 10  # Exact match
            elif abs(d_et - majority_et) / max(majority_et, 0.1) < 0.5:
                score += 5   # Within 50% — scalable
            if d_et > 0 and majority_et / d_et > 2.0:
                # Scaling a short dark up multiplies its noise, hot pixels and any pedestal
                # error by the ratio: a 1 s dark chosen only for its temperature was
                # scaled x20 onto 20 s lights.
                score -= 60

        scored.append((score, d))

    if not scored:
        return darks

    best_score = max(s for s, _ in scored)
    selected = [d for s, d in scored if s == best_score]

    if len(selected) < len(darks):
        excluded = len(darks) - len(selected)
        sel_iso = str(_frame_iso(selected[0])) if _frame_iso(selected[0]) is not None else '?'
        sel_et = _frame_exptime(selected[0])
        sel_temp = _frame_temp(selected[0])
        et_str = f" exp={sel_et:.1f}s" if sel_et is not None else ''
        temp_str = f" temp={sel_temp:.1f}°C" if sel_temp is not None else ''
        safe_print(f"  ℹ Dark selection: kept {len(selected)}/{len(darks)} darks "
                   f"(ISO={sel_iso}{et_str}{temp_str}) matching lights, excluded {excluded}")

    return selected


# FILTER header values (case-insensitive) that designate a broadband nebula /
# light-pollution-suppression filter in front of an OSC sensor (still Bayer --
# unlike a mono narrowband Ha/OIII/SII sub, this stays fully debayered) rather
# than a plain clear/no-filter exposure. Confirmed against a real Unistellar
# Origin FITS header (FILTER='Nebula', BAYERPAT='RGGB').
# FITS FILTER values of dual-band and other emission-line filters in front of a colour camera,
# compared lower case with everything but letters and digits removed ('Duo-Band' -> 'duoband'):
# the Origin's 'Nebula' slot; the Seestar's built-in dual-band filter, which it writes as 'LP' (its
# other position is 'IRCUT'); the DWARF's Duo-Band position, which its lights write as 'HO'
# (_DWARF_IR_FILTER); and common
# dual-, tri- and quad-band filters as capture programs write their names. Broadband
# light-pollution filters (CLS, L-Pro) pass the continuum and are not here.
_NEBULA_FILTER_NAMES = {
    'nebula', 'lp', 'ho', 'duoband', 'dualband', 'duonarrowband', 'triband', 'quadband',
    'lextreme', 'lenhance', 'lultimate', 'alpt', 'nbz', 'uhc',
}


def is_nebula_filter(filter_name: Optional[str]) -> bool:
    """True when *filter_name* (a FITS FILTER header value) designates a
    nebula/dual-band filter rather than a clear/OSC exposure. Such a
    filter suppresses the continuum, which breaks grayworld/whitepatch white
    balance's neutral-scene assumption -- see the white-balance step in
    src/frame_processor.py::_process_single_frame -- and --auto's SCNR and
    gray-locus colour calibration (auto_settings._apply_nebula_filter)."""
    if not filter_name:
        return False
    key = re.sub(r'[^a-z0-9]+', '', str(filter_name).strip().lower())
    return key in _NEBULA_FILTER_NAMES


def _sanitize_filter_tag(name: str) -> str:
    """Lowercase, filesystem-safe tag for a FITS FILTER header value
    (e.g. 'Nebula' -> 'nebula', 'Clear L' -> 'clear_l'). A mono filter set's names are
    first made one spelling (``filter_sets.canonical_filter``: 'H-Alpha' and 'Ha' -> 'ha',
    'Lum' -> 'l', 'O3' -> 'oiii'), so two nights that spell a filter differently stack
    together."""
    canon = canonical_filter(name)
    if canon:
        return canon.lower()
    tag = re.sub(r'[^a-zA-Z0-9]+', '_', name.strip().lower()).strip('_')
    return tag or 'unfiltered'


def _camera_name(f: FrameInfo) -> str:
    """The camera as the header writes it, serial number included."""
    return str(f.header.get('CAMERA') or f.header.get('INSTRUME') or '').strip()


def _setting_labels(f: FrameInfo) -> Dict[str, str]:
    """Per-light values of the settings that make two lights non-stackable
    together (binning, frame shape, gain/ISO, camera); absent ones are omitted."""
    h = f.header
    out: Dict[str, str] = {}
    xb, yb = h.get('XBINNING'), h.get('YBINNING')
    if xb not in (None, '') or yb not in (None, ''):
        try:
            out['binning'] = f"bin{int(xb or yb)}x{int(yb or xb)}"
        except (TypeError, ValueError):
            pass
    w, hh = h.get('NAXIS1'), h.get('NAXIS2')
    if w and hh:
        out['shape'] = f"{w}x{hh}"
    g = _frame_iso(f)
    if g not in (None, ''):
        try:
            out['gain'] = f"g{round(float(g), 3):g}"
        except (TypeError, ValueError):
            out['gain'] = 'g' + _sanitize_filter_tag(str(g))
    cam = _camera_name(f)
    if cam:
        out['camera'] = _sanitize_filter_tag(cam)
    return out


def differing_settings(lights: List[FrameInfo]) -> List[str]:
    """Names of the settings (binning/shape/gain/camera) that vary across *lights*.

    A setting counts only when every light carries it: a frame without the
    header is not guessed to differ. Homogeneous input returns ``[]``.
    """
    labels = [_setting_labels(f) for f in lights]
    if len(labels) < 2:
        return []
    out = []
    for key in ('binning', 'shape', 'gain', 'camera'):
        vals = [lab.get(key) for lab in labels]
        if all(v is not None for v in vals) and len(set(vals)) > 1:
            out.append(key)
    return out


def group_lights_by_filter(lights: List[FrameInfo]) -> Dict[str, List[FrameInfo]]:
    """Group light frames by their own FITS FILTER header value.

    Stacking lights shot through different filters (e.g. a 'Clear' sub next
    to one shot through 'Nebula') together would blindly average two
    different spectral responses into one frame. Checked per-frame (each
    light's own header), not by directory -- a session directory can mix
    filters within itself. Each distinct FILTER value (case-insensitive,
    trimmed) gets its own group, keyed by a filesystem-safe tag for the
    output filename; frames with no FILTER header (or an empty one) share a
    single 'unfiltered' group. Callers should check ``len(groups) > 1``
    before treating this as a real split -- a single-filter (or all-header-
    less) session returns one group and should stack normally.

    Lights that also differ in binning, frame shape, gain/ISO or camera
    (``differing_settings``) cannot be stacked together either: the tag gets a
    suffix naming only the settings that vary (``clear_bin1x1``). A homogeneous
    folder keeps the plain filter tags. A camera is named by its model; its serial number
    is in the tag only when two units of one model have nothing else to tell them apart.
    """
    keys = differing_settings(lights)
    shown: Dict[str, str] = {}
    if 'camera' in keys:
        from src.camera_profile import without_serial
        names = {_setting_labels(f)['camera']: _sanitize_filter_tag(without_serial(_camera_name(f)))
                 for f in lights}
        n_units = Counter(names.values())
        shown = {cam: name for cam, name in names.items() if n_units[name] == 1}
    groups: Dict[str, List[FrameInfo]] = {}
    for f in lights:
        raw = (f.header.get('FILTER') or '').strip()
        tag = _sanitize_filter_tag(raw) if raw else 'unfiltered'
        if keys:
            lab = _setting_labels(f)
            if 'camera' in lab:
                lab['camera'] = shown.get(lab['camera'], lab['camera'])
            tag = '_'.join([tag] + [lab[k] for k in keys])
        groups.setdefault(tag, []).append(f)
    return groups


def _setting(f: FrameInfo) -> Optional[float]:
    return header_get_first(getattr(f, 'header', None), CAMERA_SETTING_KEYS, cast=float)


def select_by_setting(lights: List[FrameInfo], frames: List[FrameInfo],
                      prefer_common: bool = False) -> List[FrameInfo]:
    """``frames`` at one camera setting (ISO/GAIN, compared as numbers): the lights'
    when any frame has it, else -- with ``prefer_common`` -- the commonest, else all.
    Frames with no recorded setting are kept: nothing says they differ."""
    settings = Counter(v for v in (_setting(f) for f in frames) if v is not None)
    if len(settings) <= 1:
        return frames
    light_settings = [v for v in (_setting(f) for f in lights) if v is not None]
    want = Counter(light_settings).most_common(1)[0][0] if light_settings else None
    if want not in settings:
        if not prefer_common:
            return frames
        want = settings.most_common(1)[0][0]
    return [f for f in frames if _setting(f) is None or _setting(f) == want]


def _is_raw_frame(f: FrameInfo) -> bool:
    """A DSLR / mirrorless RAW file (by extension, so it holds without rawpy too)."""
    from src.io_raw import RAW_EXTENSIONS
    return os.path.splitext(str(getattr(f, 'path', '') or ''))[1].lower() in RAW_EXTENSIONS


def drop_raw_darks_of_another_setting(lights: List[FrameInfo],
                                      darks: List[FrameInfo]) -> List[FrameInfo]:
    """With DSLR / mirrorless RAW lights, drop darks taken at another ISO than the lights.

    A Canon EOS 40D set (PR #397) had ISO 1600 darks only; used on its ISO 640 lights they
    left dark streaks, because a RAW dark's pattern scales with the ISO and the dark is
    scaled by exposure only. Calibrating without a dark is then the better choice; hot
    pixels are still removed later. Origin and other FITS cameras are left alone: on three
    Origin sessions with ISO 500 lights and the scope's ISO 200 dark, leaving the dark out
    was worse on two (``cli._warn_dark_iso_mismatch``, dev-notes/camera-profile.md).
    Darks with no recorded setting are kept: nothing says they differ."""
    if not lights or not darks:
        return darks
    if sum(_is_raw_frame(f) for f in lights) * 2 <= len(lights):
        return darks
    light_settings = [v for v in (_setting(f) for f in lights) if v is not None]
    if not light_settings:
        return darks
    want = Counter(light_settings).most_common(1)[0][0]
    kept = [d for d in darks if _setting(d) is None or _setting(d) == want]
    if len(kept) < len(darks):
        other = sorted({_setting(d) for d in darks if _setting(d) is not None and _setting(d) != want})
        other_str = ', '.join(f'{v:g}' for v in other)
        if kept:
            safe_print(f"  Dark selection: dropped {len(darks) - len(kept)}/{len(darks)} darks taken "
                       f"at ISO {other_str}; the lights are ISO {want:g}")
        else:
            safe_print(f"  WARNING: the darks were taken at ISO {other_str} but the lights at ISO "
                       f"{want:g}. A RAW dark from another ISO leaves dark streaks, so these lights "
                       f"are calibrated without a dark. Take darks at ISO {want:g} to use them.")
    return kept


def select_matching_bias(lights: List[FrameInfo], bias: List[FrameInfo]) -> List[FrameInfo]:
    """Bias frames that fit the lights: the lights' frame size and binning (a binned
    bias cannot be subtracted, and a median of mixed sizes fails), then one camera
    setting -- the lights' when present, else the commonest (a DWARF library keeps
    a bias per gain; the pedestal can depend on it)."""
    if not lights or not bias:
        return bias

    def _dims(f):
        return (f.header.get('NAXIS2'), f.header.get('NAXIS1'))

    def _bin(f):
        return f.header.get('XBINNING')

    light_dims = Counter(_dims(f) for f in lights).most_common(1)[0][0]
    light_bins = [b for b in (_bin(f) for f in lights) if b is not None]
    light_bin = Counter(light_bins).most_common(1)[0][0] if light_bins else None
    kept = [b for b in bias
            if (_dims(b) == (None, None) or light_dims == (None, None) or _dims(b) == light_dims)
            and (light_bin is None or _bin(b) is None or _bin(b) == light_bin)]
    kept = select_by_setting(lights, kept, prefer_common=True)
    if len(kept) < len(bias):
        safe_print(f"  Bias selection: kept {len(kept)}/{len(bias)} bias frames matching the "
                   f"lights (frame size, binning, one camera setting)")
    return kept


def select_matching_flats(lights: List[FrameInfo], flats: List[FrameInfo]) -> List[FrameInfo]:
    """Select flat frames that best match the light frames.

    Matches on optical filter (FILTER header) then sensor dimensions.
    If all flats are already homogeneous, returns them unchanged.
    """
    if not lights or not flats:
        return flats

    flat_filters = set(f.header.get('FILTER') or '' for f in flats)
    flat_dims = set((f.header.get('NAXIS2'), f.header.get('NAXIS1')) for f in flats)
    if len(flat_filters) <= 1 and len(flat_dims) <= 1:
        return flats

    light_filters = [f.header.get('FILTER') or '' for f in lights]
    light_dims = [(f.header.get('NAXIS2'), f.header.get('NAXIS1')) for f in lights]
    majority_filter = Counter(light_filters).most_common(1)[0][0] if light_filters else None
    majority_dims = Counter(light_dims).most_common(1)[0][0] if light_dims else None

    scored = []
    for fl in flats:
        score = 0
        fl_filter = fl.header.get('FILTER') or ''
        fl_dims = (fl.header.get('NAXIS2'), fl.header.get('NAXIS1'))

        if majority_dims and fl_dims != (None, None) and fl_dims != majority_dims:
            score -= 1000

        if majority_filter and fl_filter:
            if fl_filter.lower() == majority_filter.lower():
                score += 50
            else:
                score -= 50

        scored.append((score, fl))

    if not scored:
        return flats

    best_score = max(s for s, _ in scored)
    selected = [f for s, f in scored if s == best_score]
    sel_filters = set((f.header.get('FILTER') or '').strip().lower() for f in selected) - {''}
    if len(sel_filters) > 1:
        # none matches the lights' filter, and averaging flats of several filters
        # divides the lights by a pattern no filter has
        safe_print(f"  ⚠ Flats of {len(sel_filters)} filters "
                   f"({', '.join(sorted(sel_filters))}) and none matches the lights' "
                   f"filter ({majority_filter or 'not recorded'}): no flat used")
        return []

    if len(selected) < len(flats):
        excluded = len(flats) - len(selected)
        sel_filter = selected[0].header.get('FILTER') or '(none)'
        safe_print(f"  ℹ Flat selection: kept {len(selected)}/{len(flats)} flats "
                   f"(filter={sel_filter}) matching lights, excluded {excluded}")

    return selected
