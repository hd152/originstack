"""Catalogue context for ``--transient-detect`` candidates.

ZOGY (``difference_imaging``) reports every significant change between two epochs. Most of
those changes are explained by something already catalogued: a known asteroid that is in one
epoch and not the other, a known variable star, or a residual on a star (a variable, or a
subtraction that did not quite cancel). This module labels each candidate with the
catalogue that explains it, so the few with **no counterpart** -- the ones worth a second
look -- stand out before the CNN triage or a human does.

Labels (column ``catalog_match`` of ``<output>_transients.csv``), first that applies:

* ``asteroid``: a known solar-system object (IMCCE SkyBoT) at the position, in the epoch the
  change points to: a *brightening* is something present in the new stack, so it is matched
  to the objects there at the new stack's mid-time; a *fading* is something that was in the
  reference, matched at the reference's mid-time. An object moving during a session leaves a
  trail, so the match radius grows by its motion over half the session.
* ``variable``: a VSX (AAVSO variable star index) star at the position.
* ``star``: a Gaia DR3 star at the position: a variable VSX does not list, or a residual of
  the subtraction.
* ``bright_star``: within reach of a bright star's halo and spikes (Gaia G < ``BRIGHT_G``),
  where subtraction residuals are most common.
* ``none``: nothing in the catalogues checked. With the Gaia list complete to G ~20.7 (or the
  depth it was fetched to, in a dense field), this is the short list.
* ``unchecked``: Gaia could not be queried (offline with no cached cone, a failed query) and
  no other catalogue matched.

Advisory only, like the triage score: no candidate is dropped. Needs the stack's WCS.
Network: the field centre to Gaia (cached locally, ``gaia_cache``), VizieR (VSX) and SkyBoT
(with each epoch's mid-time); sky coordinates only, the same queries ``--field-check`` makes.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.field_check import BRIGHT_HALO_G as BRIGHT_G
from src.field_check import SKYBOT_MATCH_ARCSEC
from src.utils import safe_print

_log = logging.getLogger("originstack")

# A candidate is the whole-pixel peak of S_corr, and the WCS is good to ~1 px after the
# Gaia refine: a counterpart is accepted within this many pixels, or STAR_MATCH_ARCSEC.
STAR_MATCH_PX = 2.5
STAR_MATCH_ARCSEC = 2.0
VSX_MATCH_ARCSEC = 3.0         # as --field-check's VSX match
# SKYBOT_MATCH_ARCSEC (geocentric positions) and BRIGHT_G (a halo's star) are --field-check's

BRIGHT_REACH_PX = 12.0         # halo and spike reach of a G 12 star ...
BRIGHT_REACH_PER_MAG = 1.5     # ... times this for every magnitude brighter
BRIGHT_REACH_MAX_PX = 120.0
# A stack spanning more than this (a merged, many-night stack) has no one time to ask
# SkyBoT for: its asteroids moved too far between nights.
MAX_EPOCH_SPAN_DAYS = 1.0

LABELS = ('asteroid', 'variable', 'star', 'bright_star', 'none', 'unchecked')


# ---------------------------------------------------------------------------
# Epoch times
# ---------------------------------------------------------------------------

def _utc(value, tz) -> Optional[datetime]:
    from src.utils import obs_time_utc_iso, parse_timestamp
    if not value:
        return None
    iso = obs_time_utc_iso({'DATE-OBS': str(value), 'TIMEZONE': tz or ''})
    return parse_timestamp(iso) if iso else None


def epoch_span_utc(header) -> Optional[Tuple[datetime, datetime]]:
    """(start, end) UTC of a stack from its header: the first frame's start (``DATEFRST``)
    to the last frame's end (``DATELAST`` + ``EXPTIME``), ``TIMEZONE`` applied. A header with
    only ``DATE-OBS`` gives that frame's exposure. None without a usable date."""
    if header is None:
        return None
    tz = header.get('TIMEZONE', '')
    first = _utc(header.get('DATEFRST') or header.get('DATE-OBS'), tz)
    if first is None:
        return None
    last = _utc(header.get('DATELAST'), tz) or first
    try:
        exptime = float(header.get('EXPTIME', 0.0) or 0.0)
    except (TypeError, ValueError):
        exptime = 0.0
    end = last + timedelta(seconds=max(exptime, 0.0))
    return (first, end) if end >= first else (end, first)


def epoch_mid_jd(header) -> Tuple[Optional[float], float, str]:
    """(mid-time JD, half the span in hours, why not) for a SkyBoT query on one epoch."""
    from src.field_check import julian_date
    span = epoch_span_utc(header)
    if span is None:
        return None, 0.0, "no observation date in its header"
    start, end = span
    days = (end - start).total_seconds() / 86400.0
    if days > MAX_EPOCH_SPAN_DAYS:
        return None, 0.0, f"it spans {days:.1f} days (a merged stack)"
    mid = start + (end - start) / 2
    return julian_date(mid), (end - start).total_seconds() / 7200.0, ""


# ---------------------------------------------------------------------------
# Matching (pure: pixel positions in, labels out)
# ---------------------------------------------------------------------------

def bright_reach_px(g: np.ndarray) -> np.ndarray:
    """How far from a star of Gaia G a subtraction residual is still the star's."""
    g = np.asarray(g, float)
    return np.minimum(BRIGHT_REACH_PX * BRIGHT_REACH_PER_MAG ** (BRIGHT_G - g),
                      BRIGHT_REACH_MAX_PX)


def _nearest(xy_from: np.ndarray, xy_to: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Distance to and index of the nearest ``xy_to`` point for each ``xy_from`` point."""
    if len(xy_to) == 0 or len(xy_from) == 0:
        return np.full(len(xy_from), np.inf), np.full(len(xy_from), -1)
    from scipy.spatial import cKDTree
    d, i = cKDTree(xy_to).query(xy_from, k=1)
    return np.asarray(d, float), np.asarray(i, int)


def classify(cand_xy: np.ndarray, cand_kind: Sequence[str], scale_arcsec: float,
             gaia: Optional[Tuple[np.ndarray, np.ndarray]] = None,
             vsx: Optional[Tuple[np.ndarray, Sequence[str]]] = None,
             sso_new: Optional[Sequence[Dict[str, Any]]] = None,
             sso_ref: Optional[Sequence[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Label each candidate. ``gaia`` = (xy, G); ``vsx`` = (xy, names); ``sso_*`` = SkyBoT
    objects with ``x``, ``y``, ``name`` and ``reach_px`` (match radius in pixels), present
    in the new / reference epoch. A catalogue passed as None was not available.

    Returns one dict per candidate: ``label``, ``name`` (catalogue id or ''), ``sep_arcsec``
    (to the counterpart, or None) and ``gaia_g`` (nearest Gaia star's G when it decided the
    label, else None)."""
    cand_xy = np.asarray(cand_xy, float).reshape(-1, 2)
    n = len(cand_xy)
    scale = max(float(scale_arcsec), 1e-6)
    star_r = max(STAR_MATCH_PX, STAR_MATCH_ARCSEC / scale)
    vsx_r = max(STAR_MATCH_PX, VSX_MATCH_ARCSEC / scale)
    # 'none' claims nothing is there, which only the star catalogue can say
    out = [{'label': 'none' if gaia is not None else 'unchecked', 'name': '', 'sep_arcsec': None,
            'gaia_g': None} for _ in range(n)]
    if n == 0:
        return out

    def _set(i, label, name, d_px, g=None):
        out[i].update(label=label, name=name, sep_arcsec=round(float(d_px) * scale, 2),
                      gaia_g=None if g is None else round(float(g), 2))

    # lowest priority first; each later pass overwrites
    if gaia is not None and len(gaia[0]):
        g_xy = np.asarray(gaia[0], float).reshape(-1, 2)
        g_mag = np.asarray(gaia[1], float)
        bright = np.flatnonzero(np.isfinite(g_mag) & (g_mag < BRIGHT_G))
        if len(bright):
            reach = bright_reach_px(g_mag[bright])
            for i in range(n):
                d = np.hypot(*(g_xy[bright] - cand_xy[i]).T)
                inside = np.flatnonzero(d <= reach)
                if len(inside):
                    j = inside[np.argmin(g_mag[bright][inside])]
                    _set(i, 'bright_star', f"Gaia G {g_mag[bright][j]:.1f}", d[j],
                         g_mag[bright][j])
        d, j = _nearest(cand_xy, g_xy)
        for i in np.flatnonzero(d <= star_r):
            _set(i, 'star', '', d[i], g_mag[j[i]])
    if vsx is not None and len(vsx[0]):
        v_xy = np.asarray(vsx[0], float).reshape(-1, 2)
        d, j = _nearest(cand_xy, v_xy)
        for i in np.flatnonzero(d <= vsx_r):
            g = out[i]['gaia_g'] if out[i]['label'] == 'star' else None
            _set(i, 'variable', str(vsx[1][j[i]]), d[i], g)
    for objs, kind in ((sso_new, 'brightening'), (sso_ref, 'fading')):
        if not objs:
            continue
        o_xy = np.array([[o['x'], o['y']] for o in objs], float)
        reach = np.array([o['reach_px'] for o in objs], float)
        for i in range(n):
            if cand_kind[i] != kind:
                continue
            d = np.hypot(*(o_xy - cand_xy[i]).T)
            inside = np.flatnonzero(d <= reach)
            if len(inside):
                j = inside[np.argmin(d[inside])]
                _set(i, 'asteroid', str(objs[j]['name']), d[j])
    return out


def summary_line(matches: Sequence[Dict[str, Any]]) -> str:
    counts = {k: 0 for k in LABELS}
    for m in matches:
        counts[m['label']] += 1
    words = {'asteroid': 'known asteroid', 'variable': 'known variable', 'star': 'on a Gaia star',
             'bright_star': 'by a bright star', 'none': 'no catalogue counterpart',
             'unchecked': 'unchecked'}
    return ", ".join(f"{counts[k]} {words[k]}" for k in LABELS if counts[k])


# ---------------------------------------------------------------------------
# Catalogue lookups and the entry point
# ---------------------------------------------------------------------------

def _skybot_in_field(wcs, shape, ra0, dec0, radius, header, scale) -> Tuple[Optional[list], str]:
    """SkyBoT objects inside the frame at the epoch of ``header``, with a pixel match reach."""
    jd, half_h, why = epoch_mid_jd(header)
    if jd is None:
        return None, why
    from src.net_query import skybot_cone_search
    objs = skybot_cone_search(ra0, dec0, radius, jd)
    if objs is None:
        return None, "SkyBoT could not be queried"
    H, W = shape
    out = []
    for o in objs:
        try:
            x, y = wcs.all_world2pix(o['ra'], o['dec'], 0)
        except Exception as exc:
            _log.debug("transient cross-match: SkyBoT object not projected (%s)", exc)
            continue
        x, y = float(x), float(y)
        if not (0 <= x < W and 0 <= y < H):
            continue
        rate = math.hypot(o.get('dra_arcsec_h') or 0.0, o.get('ddec_arcsec_h') or 0.0)
        reach = (SKYBOT_MATCH_ARCSEC + rate * half_h) / scale
        name = o.get('name') or ''
        if o.get('number'):
            name = f"({o['number']}) {name}".strip()
        out.append({'x': x, 'y': y, 'name': name, 'reach_px': reach,
                    'v_mag': o.get('v_mag')})
    return out, ""


def crossmatch(transients: Sequence[Any], wcs, shape: Tuple[int, int], new_header,
               ref_header) -> Tuple[Optional[List[Dict[str, Any]]], List[str]]:
    """Label ``transients`` (``difference_imaging.Transient``) against Gaia, VSX and SkyBoT.

    ``wcs`` is the new stack's 2-D celestial WCS (the candidates' pixel grid); the headers
    give each epoch's time. Returns (one dict per candidate, notes), or (None, notes) when
    there is no WCS to place the catalogues with."""
    from src.field_check import _gaia_deep, _vsx
    from src.photometry_core import _wcs_centre_and_radius
    notes: List[str] = []
    if wcs is None:
        return None, ["no WCS: candidates were not checked against catalogues"]
    centre = _wcs_centre_and_radius(wcs, shape)
    if centre is None:
        return None, ["no usable WCS: candidates were not checked against catalogues"]
    ra0, dec0, radius, scale = centre
    if not transients:
        return [], notes

    def _xy(ra, dec):
        x, y = wcs.all_world2pix(np.asarray(ra, float), np.asarray(dec, float), 0)
        return np.column_stack([x, y])

    gaia = None
    deep = _gaia_deep(ra0, dec0, radius)
    if deep is None:
        notes.append("Gaia could not be queried: stars were not checked")
    else:
        table, complete_g = deep
        try:
            gaia = (_xy(table['ra'], table['dec']), np.asarray(table['phot_g_mean_mag'], float))
        except Exception as exc:
            _log.debug("transient cross-match: Gaia not projected (%s)", exc)
            notes.append("Gaia stars could not be placed on the stack")
        if gaia is not None and complete_g < 20.0:
            notes.append(f"dense field: Gaia fetched complete to G {complete_g:.1f}; a fainter "
                         "star under a candidate is not seen")

    vsx = None
    vt = _vsx(ra0, dec0, radius)
    if vt is None:
        notes.append("VSX (variable star index) could not be queried")
    else:
        try:
            vsx = (_xy(vt['RAJ2000'], vt['DEJ2000']) if len(vt) else np.zeros((0, 2)),
                   [f"{n} ({t})" for n, t in zip(vt['Name'], vt['Type'])])
        except Exception as exc:
            _log.debug("transient cross-match: VSX not projected (%s)", exc)
            notes.append("VSX stars could not be placed on the stack")

    sso = {}
    for key, header, label in (('new', new_header, 'this stack'),
                               ('ref', ref_header, 'the reference')):
        objs, why = _skybot_in_field(wcs, shape, ra0, dec0, radius, header, scale)
        if objs is None:
            notes.append(f"known asteroids in {label} not checked: {why}")
        sso[key] = objs

    cand_xy = np.array([[t.x, t.y] for t in transients], float)
    matches = classify(cand_xy, [t.kind for t in transients], scale, gaia=gaia, vsx=vsx,
                       sso_new=sso['new'], sso_ref=sso['ref'])
    return matches, notes


def report(matches: Optional[Sequence[Dict[str, Any]]], notes: Sequence[str]) -> None:
    if matches:
        safe_print(f"    catalogues: {summary_line(matches)}")
    for note in notes:
        safe_print(f"    note: {note}")
