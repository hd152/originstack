"""What a drop on the desktop window means (the Qt window receives the drop itself).

A folder of lights is what the app takes; dropping some of its files (or one light) names that
folder just as well. One file that is a *stack* -- OriginStack's own, the Celestron Origin's
``FinalStackedMaster.tiff``, or any FITS/TIFF/XISF whose header says it combines several subs --
opens it for post-processing alone instead (``stack_from_drop``).
"""
from __future__ import annotations

import os
from typing import List, Optional


def folder_from_drop(paths: List[str]) -> Optional[str]:
    """The folder a drop means: the first dropped folder, else the folder holding the first file.

    A folder of lights is what the app takes; dropping some of its files (or one light) names that
    folder just as well."""
    for p in paths:
        if os.path.isdir(p):
            return p
    for p in paths:
        if os.path.isfile(p):
            return os.path.dirname(p)
    return None


_STACK_COUNT_KEYS = ('NFRAMES', 'STACKCNT', 'NCOMBINE', 'STACKED')


def stack_from_drop(paths: List[str]) -> Optional[str]:
    """The stacked image a drop means, or None (then it means a folder of lights).

    Only a drop of exactly one file counts, and only when the file says it is a stack: an
    OriginStack stack (``RAWSTACK``), a name containing "stack" or "master" that is not a
    calibration master (the Origin's ``FinalStackedMaster.tiff``, ``M31_stacked.fits``), a header
    recording more than one combined sub, or a TIFF/XISF that is not inside a folder of lights.
    A single light dropped from a session still names its folder."""
    if len(paths) != 1 or not os.path.isfile(paths[0]):
        return None
    path = paths[0]
    from src.stack_input import is_stack_file
    if not is_stack_file(path):
        return None
    name = os.path.basename(path).lower()
    if any(w in name for w in ('dark', 'flat', 'bias', 'offset')):
        return None                                 # a calibration master, not a picture
    if 'stack' in name or 'master' in name:
        return path
    if name.endswith(('.fits', '.fit', '.fts', '.fits.fz')):
        try:
            from src import fits_file as fits
            hdr = fits.getheader(path)
        except Exception:
            return None
        if bool(hdr.get('RAWSTACK', False)):
            return path
        for k in _STACK_COUNT_KEYS:
            try:
                if int(hdr.get(k) or 0) > 1:
                    return path
            except (TypeError, ValueError):
                continue
        return None
    # TIFF / XISF without a telling name: a stack unless it sits among lights
    try:
        siblings = [f for f in os.listdir(os.path.dirname(path)) if f.lower().startswith('light')]
    except OSError:
        siblings = []
    return None if siblings else path
