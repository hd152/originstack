"""Mono cameras and their filter sets.

A mono astro camera shoots one filter at a time: luminance and red, green, blue (LRGB) or
the narrowband lines Ha, OIII and SII. Its frames carry no ``BAYERPAT``. This module holds
what the rest of the pipeline needs to know about that:

* ``canonical_filter``: a filter name as capture programs and folder names spell it
  (``'H-alpha'``, ``'O3'``, ``'Lum'``) to one of ``L R G B Ha OIII SII``, or None.
* ``filter_from_path``: the filter a frame's folder names (``Ha/Light_001.fits``,
  ``OIII/lights/...``, ``SII/flats/...``), for frames whose headers have no ``FILTER``.
  A colour camera's frame (a Bayer pattern in its header) takes only an unmistakable name:
  ``S2`` or ``L`` is more likely a session there.
* ``camera_is_mono``: a camera name that only a mono model has (ZWO ``ASI2600MM``,
  QHY ``QHY268M``, Player One ``Poseidon-M``, or the word mono).
* ``annotate_header``: the one place a frame header learns these, called by every loader
  and by frame discovery, so a frame is judged the same way everywhere.
* ``--mono`` (``ORIGINSTACK_MONO=1``, set by ``forced_mono``): every single-channel frame is
  greyscale, whatever its headers say. An environment variable, not a module global,
  because Phase 1's pool workers are spawned processes and inherit only the environment.
* ``plan_combines``: which colour pictures a set of per-filter stacks makes (LRGB, RGB,
  SHO, HOO), for the ``combine`` step after a filter-split run.
"""
from __future__ import annotations

import contextlib
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

_log = logging.getLogger("originstack")

FORCE_MONO_ENV = 'ORIGINSTACK_MONO'

# canonical name -> spellings (compared lowercase, with spaces, '-', '_' and '.' removed)
_FILTER_NAMES: Dict[str, Tuple[str, ...]] = {
    'L': ('l', 'lum', 'luminance', 'lumi'),
    'R': ('r', 'red'),
    'G': ('g', 'green'),
    'B': ('b', 'blue'),
    'Ha': ('ha', 'halpha', 'hα', 'h', 'hydrogenalpha', 'h656'),
    'OIII': ('oiii', 'o3', 'o', 'o501', 'oxygen', 'oxygeniii'),
    'SII': ('sii', 's2', 's', 's672', 'sulfur', 'sulphur', 'sulfurii', 'sulphurii'),
}
_LOOKUP = {sp: canon for canon, sps in _FILTER_NAMES.items() for sp in sps}
# spellings a folder may use: single letters only for the broadband set, where L/R/G/B
# folders are the usual layout (an 'H', 'O' or 'S' folder is too likely something else)
_FOLDER_SKIP = {'h', 'o', 's'}
# spellings that are as likely a session's or a set's label (S1, S2; L, R): a frame whose
# header has a Bayer pattern does not take its filter from a folder with such a name
_AMBIGUOUS_FOLDERS = {'l', 'r', 'g', 'b', 's2', 'o3'}

# folders that sit between a filter folder and its frames (``Ha/lights/``, ``Ha/flats/``)
_INNER_FOLDERS = {'light', 'lights', 'lightframes', 'flat', 'flats', 'dark', 'darks', 'bias',
                  'biases', 'offset', 'offsets', 'flatdark', 'flatdarks', 'darkflat', 'darkflats'}


def _key(name: str) -> str:
    return re.sub(r'[\s\-_.]+', '', str(name).strip().lower())


def canonical_filter(name) -> Optional[str]:
    """``'L' 'R' 'G' 'B' 'Ha' 'OIII' 'SII'`` for a filter name, or None for anything else
    (a broadband ``'Nebula'`` or ``'IRCUT'`` filter in front of a colour camera, an
    empty name)."""
    if name is None:
        return None
    return _LOOKUP.get(_key(name))


def filter_from_path(path: str, colour: bool = False) -> Optional[str]:
    """The filter named by the folder a frame is in, or by that folder's parent when the
    folder is a ``lights/``, ``flats/``, ``darks/`` or ``bias/`` folder. None when neither
    names one. A SER ``path::index`` virtual path is read by its file's folder.

    ``colour``: the frame has a Bayer pattern, so the names in ``_AMBIGUOUS_FOLDERS`` are not
    read as filters. Two nights of colour lights in ``s1/`` and ``s2/`` were stacked apart, as
    'unfiltered' and SII, and the output the user had asked for was never written."""
    path = str(path).split('::', 1)[0]
    folder = os.path.dirname(os.path.abspath(path))
    for _ in range(2):
        name = os.path.basename(folder)
        k = _key(name)
        if k in _INNER_FOLDERS:
            folder = os.path.dirname(folder)
            continue
        if k in _FOLDER_SKIP or (colour and k in _AMBIGUOUS_FOLDERS):
            return None
        return _LOOKUP.get(k)
    return None


# camera names only a mono model has. ZWO ends mono models in MM (colour: MC), QHY in M
# (colour: C), Player One in -M (colour: -C); any name with the word mono.
_MONO_CAMERA = re.compile(
    r'\bASI\s?\d{3,4}[A-Z]*MM\b'
    r'|\bQHY[0-9A-Z-]*\dM\b|\bQHY5L-II-M\b'
    r'|\b(?:ARES|POSEIDON|APOLLO|NEPTUNE|URANUS|SATURN|MARS|XENA|ZEUS|CERES|HADES)-M\b'
    r'|\bMONO(?:CHROME)?\b',
    re.IGNORECASE)


def camera_is_mono(hdr) -> bool:
    """True when the frame's camera name (``INSTRUME`` or ``CAMERA``) is a mono model's."""
    for key in ('INSTRUME', 'CAMERA'):
        try:
            v = hdr.get(key)
        except AttributeError:
            return False
        if v and _MONO_CAMERA.search(str(v)):
            return True
    return False


def force_mono() -> bool:
    """``--mono`` is on for this run (``ORIGINSTACK_MONO=1``)."""
    return os.environ.get(FORCE_MONO_ENV, '') not in ('', '0', 'false', 'False')


@contextlib.contextmanager
def forced_mono(on: bool):
    """Set ``--mono`` for the run inside the block and put the environment back after, so a
    desktop run in the window's own process does not leave it on for the next one."""
    old = os.environ.get(FORCE_MONO_ENV)
    if on:
        os.environ[FORCE_MONO_ENV] = '1'
    else:
        os.environ.pop(FORCE_MONO_ENV, None)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(FORCE_MONO_ENV, None)
        else:
            os.environ[FORCE_MONO_ENV] = old


def _sidecar_pattern(path: str) -> Optional[str]:
    """``bayerPattern`` from the frame's ``.json`` sidecar (the key frame discovery's
    ``_merge_json_sidecar`` reads), or None."""
    if not path or '::' in str(path):
        return None
    json_path = os.path.splitext(str(path))[0] + '.json'
    if not os.path.isfile(json_path):
        return None
    try:
        import json
        with open(json_path, 'r', encoding='utf-8') as fh:
            v = json.load(fh).get('bayerPattern')
        return str(v).upper() if v else None
    except Exception:
        _log.debug("_sidecar_pattern: ignored error", exc_info=True)
        return None


_BAYER_PATTERNS = frozenset({'RGGB', 'BGGR', 'GRBG', 'GBRG'})


def _settle_bayer_origin(hdr) -> None:
    """Rewrite ``BAYERPAT`` to the pattern of the first stored pixel, which is what the rest of
    the pipeline takes it for. ``XBAYROFF``/``YBAYROFF`` shift the pattern (a subframe that
    starts on an odd column or row); ``ROWORDER = 'BOTTOM-UP'`` says the pattern was named for
    the top row while the bottom one is stored first, which flips it when the height is even.
    Without these keywords nothing changes. The rule is Siril 1.4.5's, compared for all 30
    combinations (``tests/test_bayer_origin.py``). The header's own pattern stays in
    ``_BAYERPAT_FILE``, which also keeps a second pass from shifting it again."""
    key = 'BAYERPAT' if hdr.get('BAYERPAT') is not None else 'COLORTYP'
    pattern = str(hdr.get(key) or '').strip().upper()
    if pattern not in _BAYER_PATTERNS or hdr.get('_BAYERPAT_FILE') is not None:
        return

    def _offset(name):
        try:
            return int(float(hdr.get(name) or 0))
        except (TypeError, ValueError, OverflowError):
            return 0

    dx, dy = _offset('XBAYROFF') % 2, _offset('YBAYROFF') % 2
    if str(hdr.get('ROWORDER') or '').strip().upper() == 'BOTTOM-UP':
        height = _offset('NAXIS2')
        if height:
            dy = (dy + height - 1) % 2
    if dx or dy:
        hdr['_BAYERPAT_FILE'] = pattern
        hdr[key] = ''.join(pattern[2 * ((r + dy) % 2) + (c + dx) % 2]
                           for r in (0, 1) for c in (0, 1))


def annotate_header(path: str, hdr) -> None:
    """Fill in what a frame's own header leaves out, in place: a ``.json`` sidecar's
    ``bayerPattern`` when the header names no pattern (as frame discovery reads it, so a
    loaded frame and its discovered header agree), ``FILTER`` from its folder when the
    header has none (``_FILTER_FROM = 'folder'`` records that; a frame with a Bayer pattern,
    without ``--mono``, takes only an unmistakable folder name), and, under ``--mono``,
    ``BAYERPAT = 'MONO'`` (``_MONO_FROM = 'flag'``). A header that already names its filter
    or its pattern keeps them, ``--mono`` aside; the pattern is settled for the first stored
    pixel (``_settle_bayer_origin``)."""
    if hdr is None:
        return
    try:
        if hdr.get('BAYERPAT') is None and hdr.get('COLORTYP') is None:
            pattern = _sidecar_pattern(path)
            if pattern:
                hdr['BAYERPAT'] = pattern
        _settle_bayer_origin(hdr)
        flt = str(hdr.get('FILTER') or '').strip()
        if not flt and path:
            pattern = str(hdr.get('BAYERPAT', hdr.get('COLORTYP')) or '').strip().upper()
            folder_filter = filter_from_path(
                path, colour=pattern in _BAYER_PATTERNS and not force_mono())
            if folder_filter:
                hdr['FILTER'] = folder_filter
                hdr['_FILTER_FROM'] = 'folder'
        if force_mono():
            bp = str(hdr.get('BAYERPAT', hdr.get('COLORTYP')) or '').strip().upper()
            if bp != 'MONO':
                hdr['BAYERPAT'] = 'MONO'
                hdr['_MONO_FROM'] = 'flag'
    except (TypeError, AttributeError, ValueError):
        _log.debug("annotate_header: ignored error", exc_info=True)


# ---------------------------------------------------------------------------
# Colour pictures from per-filter stacks
# ---------------------------------------------------------------------------

def _by_filter(stacks: Dict[str, str], filters: Optional[Dict[str, str]] = None
               ) -> Dict[str, List[str]]:
    """``{canonical filter: [paths]}``: each stack's filter is ``filters[tag]`` (the stack's
    own ``FILTER`` header) when given, else its tag. The header matters when a group's tag
    carries a settings suffix (``l_bin1x1``, ``r_2048x2048``: L shot at 1x1, RGB at 2x2),
    which ``canonical_filter`` does not read, and which is not cut off the tag: a colour
    camera's ``L-eXtreme`` filter tag is ``l_extreme``, not luminance."""
    out: Dict[str, List[str]] = {}
    for tag, path in stacks.items():
        canon = canonical_filter((filters or {}).get(tag) or tag)
        if canon:
            out.setdefault(canon, []).append(path)
    return out


def plan_combines(stacks: Dict[str, str], filters: Optional[Dict[str, str]] = None
                  ) -> List[Tuple[str, str, Dict[str, str]]]:
    """``[(name, mode, {channel: path})]`` for the colour pictures a run's per-filter
    stacks make. ``stacks`` maps each filter group's tag (or name) to its stack;
    ``filters`` optionally maps a tag to its stack's ``FILTER`` (``_by_filter``).

    R, G and B make ``lrgb`` with an L stack and ``rgb`` without one, also when L and RGB
    differ in binning or size (the combine registers and resamples them). Ha, OIII and SII
    make ``sho`` (the Hubble palette); Ha and OIII without SII make ``hoo``. A broadband set
    and a narrowband set in one run make one of each. Groups whose names are not one of
    these filters (``'nebula'``, ``'unfiltered'``), or two groups of one filter (two gains,
    two binnings), make nothing: which of them to use is the user's choice."""
    by_filter = _by_filter(stacks, filters)
    have = {k: v[0] for k, v in by_filter.items() if len(v) == 1}
    plans: List[Tuple[str, str, Dict[str, str]]] = []
    if all(k in have for k in ('R', 'G', 'B')):
        ch = {'red': have['R'], 'green': have['G'], 'blue': have['B']}
        if 'L' in have:
            plans.append(('lrgb', 'lrgb', {'lum': have['L'], **ch}))
        else:
            plans.append(('rgb', 'rgb', ch))
    if 'Ha' in have and 'OIII' in have:
        if 'SII' in have:
            plans.append(('sho', 'sho', {'ha': have['Ha'], 'oiii': have['OIII'], 'sii': have['SII']}))
        else:
            plans.append(('hoo', 'hoo', {'ha': have['Ha'], 'oiii': have['OIII']}))
    return plans


def missing_for_colour(stacks: Dict[str, str], filters: Optional[Dict[str, str]] = None
                       ) -> Optional[str]:
    """A one-line note on what a filter set lacks for a colour picture (``'R, G and B make
    an RGB picture; this run has R and G'``, or which filters have more than one stack),
    or None when it makes one or is not a mono filter set at all."""
    by_filter = _by_filter(stacks, filters)
    if not by_filter or plan_combines(stacks, filters):
        return None
    order = ['L', 'R', 'G', 'B', 'Ha', 'OIII', 'SII']
    twice = sorted((k for k, v in by_filter.items() if len(v) > 1), key=order.index)
    if twice:
        return (', '.join(twice) + " has more than one stack (lights that differ in gain, "
                "binning or size); pick one of each and run: originstack.py combine")
    have = set(by_filter)
    broad = have & {'R', 'G', 'B'}
    narrow = have & {'Ha', 'OIII', 'SII'}
    if broad:
        return ("R, G and B make a colour picture; this run has "
                + ', '.join(sorted(broad, key='RGB'.index)))
    if narrow:
        return ("Ha and OIII (and SII) make a colour picture; this run has "
                + ', '.join(sorted(narrow, key=['Ha', 'OIII', 'SII'].index)))
    return None
