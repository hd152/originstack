"""What changed between the nights of a sky archive (``src/sky_archive.py``).

The rules come from a first test on about 50 stacks the Celestron Origin made itself (5 fields,
2025-09 to 2026-12):

* Every night is laid over the others with a smooth surface and a colour term, fitted on the
  stars themselves; constant stars of G 12-14 then repeat to 0.013-0.04 mag.
* A night is judged by its own scatter at the star's brightness, not by a noise formula.
* Red, green and blue have to change together.
* One deviating night is not enough: a cloud edge, a reflection or a satellite does that.
* A star whose brightness follows the nightly star width is a blend or a small galaxy: the wider
  the stars, the less of it falls in the aperture. In M33 every one of the nine strongest false
  alarms did (rank correlation -0.85 to -0.99).
"""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.i18n import T_
from src.sky_archive import BLENDED, EDGE, EXTENDED, SATURATED, STARLIKE

log = logging.getLogger("originstack")

MIN_NIGHTS = 4                  # epochs a star needs
MIN_STARS = 40                  # stars two nights must share for the surface fit
NIGHT_SIGMA = 4.0               # a night's deviation, in that night's own scatter ...
NIGHT_MAG = 0.08                # ... and in magnitudes
SCATTER_FLOOR = 0.012
WIDTH_RANK = 0.8                # rank correlation with the star width that marks a blend
WIDTH_NIGHTS = 6                # nights before that correlation means anything ...
WIDTH_RANK_SHORT = -0.9         # ... unless it is nearly perfect, and with the sign a blend has (brighter when wide)
MAX_SPAN_DAYS = 1.0             # a stack over several nights has no epoch
NEW_MIN_SNR = 10.0
NEW_DEPTH_MARGIN = 0.7          # how much deeper the nights without the source must reach
NEW_MIN_ABSENT = 2
NEW_LOOK_AT = 4                 # nights without the source whose pictures are opened
NEW_CALIBRATORS = 8             # stars a picture needs to put its brightness on the common scale
NEW_SPOT_SIGMA = 5.0            # the gained light against the same difference at spots around it
NEW_CORE = (0.7, 1.3)           # light in the inner half aperture against the picture's stars: no knot, no hot pixel


@contextmanager
def _gaps_allowed():
    """Stars missing on some nights are NaN; numpy warns about every row that holds nothing else."""
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        yield


def _mad(x: np.ndarray, axis=None) -> np.ndarray:
    med = np.nanmedian(x, axis=axis, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(x - med), axis=axis)


def _sep_deg(ra1, dec1, ra2, dec2):
    d = np.radians(np.asarray(dec1, float))
    e = np.radians(np.asarray(dec2, float))
    a = np.radians(np.asarray(ra1, float) - np.asarray(ra2, float))
    h = np.sin((d - e) / 2) ** 2 + np.cos(d) * np.cos(e) * np.sin(a / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


def epochs(images: Sequence[sqlite3.Row]) -> List[sqlite3.Row]:
    """One stack per observation, in time order: of stacks of the same exposures (the telescope's
    own beside OriginStack's or Siril's) the one with the most stars. Stacks of several nights are left out."""
    kept: List[sqlite3.Row] = []
    for im in sorted(images, key=lambda r: -(r['n_stars'] or 0)):
        if im['end_jd'] - im['start_jd'] > MAX_SPAN_DAYS:
            continue
        slack = 2.0 / 1440.0
        if any(im['start_jd'] <= k['end_jd'] + slack and k['start_jd'] <= im['end_jd'] + slack for k in kept):
            continue
        kept.append(im)
    return sorted(kept, key=lambda r: r['start_jd'])


def fields(db: sqlite3.Connection) -> List[List[sqlite3.Row]]:
    """The usable stacks grouped by image scale and place: scales within 5%, centres within half a
    field. The scale stands for the telescope; its name does not, every program writes another one
    (the Origin is 'RASA6F2' in its frames and nothing at all in its own TIFF)."""
    groups: List[List[sqlite3.Row]] = []
    for im in db.execute('SELECT * FROM images WHERE problem IS NULL ORDER BY n_stars DESC'):
        reach = 0.5 * im['scale'] * min(im['width'], im['height']) / 3600.0
        for g in groups:
            if abs(math.log(g[0]['scale'] / im['scale'])) <= 0.05 and _sep_deg(g[0]['ra'], g[0]['dec'], im['ra'], im['dec']) <= reach:
                g.append(im)
                break
        else:
            groups.append([im])
    return groups


@dataclass
class Field:
    """One field's nights on a common scale. Arrays are (night, star); ``resid`` (colour, night, star)."""
    images: List[sqlite3.Row]
    ids: np.ndarray
    ra: np.ndarray
    dec: np.ndarray
    g: np.ndarray
    resid: np.ndarray                      # mag from the star's own median, + is fainter
    sigma: np.ndarray                      # that night's scatter at that star's brightness
    usable: np.ndarray                     # nights the calibration worked for

    @property
    def jd(self) -> np.ndarray:
        return np.array([0.5 * (i['start_jd'] + i['end_jd']) for i in self.images])

    @property
    def name(self) -> str:
        names = [i['object'] for i in self.images if i['object']]
        return max(set(names), key=names.count) if names else f"RA {self.images[0]['ra']:.2f} Dec {self.images[0]['dec']:+.2f}"


def level(db: sqlite3.Connection, images: Sequence[sqlite3.Row]) -> Optional[Field]:
    """Put the nights of one field on a common scale; None with too few nights or stars."""
    images = epochs(images)
    n_im = len(images)
    if n_im < MIN_NIGHTS:
        return None
    rows = [db.execute('SELECT * FROM stars WHERE image_id = ?', (im['id'],)).fetchall() for im in images]
    ids = np.unique(np.array([r['gaia_id'] for rr in rows for r in rr], dtype=np.int64))
    n = len(ids)
    if n < MIN_STARS:
        return None
    mag = np.full((3, n_im, n), np.nan)
    xy = np.full((n_im, n, 2), np.nan)
    ra, dec, g, colour = (np.full(n, np.nan) for _ in range(4))
    bad = SATURATED | EXTENDED | BLENDED | EDGE
    for k, rr in enumerate(rows):
        i = np.searchsorted(ids, np.array([r['gaia_id'] for r in rr], dtype=np.int64))
        ra[i], dec[i], g[i] = ([r[c] for r in rr] for c in ('ra', 'dec', 'g'))
        colour[i] = [r['bp'] - r['rp'] for r in rr]
        xy[k, i] = [(r['x'], r['y']) for r in rr]
        ok = np.array([not (r['flags'] & bad) and r['snr'] >= 8.0 for r in rr])
        for c, col in enumerate(('mag_r', 'mag_g', 'mag_b')):
            mag[c, k, i] = np.where(ok, [r[col] for r in rr], np.nan)
    usable = np.ones(n_im, bool)
    with _gaps_allowed():
        base = np.nanmedian(mag, axis=1)
        for _round in range(4):
            for k in range(n_im):
                x, y = xy[k].T
                A = np.column_stack([np.ones(n), x, y, x * x, y * y, x * y, np.clip(colour - 1.0, -1.5, 2.5)])
                for c in range(3):
                    r = mag[c, k] - base[c]
                    ok = np.isfinite(r) & np.isfinite(A).all(axis=1)
                    fit = None
                    for _clip in range(5):
                        if ok.sum() < MIN_STARS:
                            fit = None
                            break
                        fit = np.linalg.lstsq(A[ok], r[ok], rcond=None)[0]
                        e = r - A @ fit
                        ok = np.isfinite(e) & (np.abs(e) < 3.0 * max(float(_mad(e[ok])), 1e-4))
                    if fit is None:
                        usable[k] = False
                    else:
                        mag[c, k] -= np.nan_to_num(A @ fit)
            mag[:, ~usable] = np.nan
            base = np.nanmedian(mag, axis=1)
        resid = mag - base[:, None]
        white = np.nanmean(resid, axis=0)
        sigma = np.full((n_im, n), np.nan)
        order = np.argsort(np.where(np.isfinite(g), g, 99.0))
        for k in np.flatnonzero(usable):
            seen = order[np.isfinite(white[k, order])]
            for j, i in enumerate(seen):                   # its 41 neighbours in brightness
                a = min(max(j - 20, 0), max(len(seen) - 41, 0))
                sigma[k, i] = max(float(_mad(white[k, seen[a:a + 41]])), SCATTER_FLOOR)
    if usable.sum() < MIN_NIGHTS:
        return None
    return Field(images, ids, ra, dec, g, resid, sigma, usable)


@dataclass
class Change:
    ra: float
    dec: float
    g: float
    amplitude: float                       # mag between its brightest and faintest night
    nights: int
    deviating: int
    strength: float                        # median deviation of those nights, in their own scatter
    field_name: str
    kind: str                              # 'changes', 'one night', 'follows star width'
    curve: List[Tuple[float, float, float]] = field(default_factory=list)   # (jd, mag from median, sigma)
    label: str = ''


def width_rank(width: np.ndarray, resid: np.ndarray) -> float:
    """Spearman's rank correlation of a star's residuals with the nights' star width."""
    ok = np.isfinite(resid) & np.isfinite(width)
    if ok.sum() < 3:
        return 0.0
    a, b = (np.argsort(np.argsort(v[ok])).astype(float) for v in (width, resid))
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / max(math.sqrt((a @ a) * (b @ b)), 1e-12))


def changes(fd: Field) -> List[Change]:
    """Stars whose brightness changed, strongest first, each with the kind of evidence."""
    out: List[Change] = []
    width = np.array([im['fwhm'] for im in fd.images], float)
    with _gaps_allowed():
        white = np.nanmean(fd.resid, axis=0)
    jd = fd.jd
    for i in range(len(fd.ids)):
        w, s, rgb = white[:, i], fd.sigma[:, i], fd.resid[:, :, i]
        seen = np.isfinite(w) & np.isfinite(s) & np.isfinite(rgb).all(axis=0)
        if seen.sum() < MIN_NIGHTS:
            continue
        together = np.all(rgb * np.sign(w) >= 0.4 * np.abs(w), axis=0)
        off = seen & together & (np.abs(w) >= NIGHT_SIGMA * np.where(seen, s, 1.0)) & (np.abs(w) >= NIGHT_MAG)
        if not off.any():
            continue
        kind = 'changes' if off.sum() >= 2 else 'one night'
        rank = width_rank(width[seen], w[seen])
        if rank <= WIDTH_RANK_SHORT + 1e-9 or (seen.sum() >= WIDTH_NIGHTS and abs(rank) >= WIDTH_RANK):
            kind = 'follows star width'
        out.append(Change(float(fd.ra[i]), float(fd.dec[i]), float(fd.g[i]), float(np.ptp(w[seen])), int(seen.sum()),
                          int(off.sum()), float(np.median(np.abs(w[off]) / s[off])), fd.name, kind,
                          [(float(jd[k]), float(w[k]), float(s[k])) for k in np.flatnonzero(seen)]))
    order = {'changes': 0, 'one night': 1, 'follows star width': 2}
    out.sort(key=lambda c: (order[c.kind], -c.strength * math.sqrt(c.deviating)))
    return out


# ------------------------------------------------------------------------------- new sources

@dataclass
class NewSource:
    ra: float
    dec: float
    mag: float
    snr: float
    image: sqlite3.Row
    absent: List[sqlite3.Row]              # one stack each of the other nights it was not detected on
    present: int                           # other nights that show it
    label: str = ''


def _covers(im: sqlite3.Row, ra: np.ndarray, dec: np.ndarray, margin: float = 0.03) -> np.ndarray:
    from src import fits_file as fits
    from src.wcs import WCS
    h = fits.Header()
    for k, v in json.loads(im['wcs']).items():
        h[k] = v
    x, y = WCS(h, naxis=2).all_world2pix(ra, dec, 0)
    W, H = im['width'], im['height']
    near = _sep_deg(ra, dec, im['ra'], im['dec']) < im['scale'] * math.hypot(W, H) / 3600.0
    return near & (x > margin * W) & (x < (1 - margin) * W) & (y > margin * H) & (y < (1 - margin) * H)


def _same_night(a: sqlite3.Row, b: sqlite3.Row, slack: float = 0.4) -> bool:
    return a['start_jd'] <= b['end_jd'] + slack and b['start_jd'] <= a['end_jd'] + slack


def _one_per_night(images: Sequence[sqlite3.Row]) -> List[sqlite3.Row]:
    """The deepest stack of each night: ten stacks of the same frames are one witness, not ten."""
    kept: List[sqlite3.Row] = []
    for im in sorted(images, key=lambda r: -(r['depth'] or 0.0)):
        if not any(_same_night(im, k) for k in kept):
            kept.append(im)
    return kept


def new_sources(db: sqlite3.Connection) -> List[NewSource]:
    """Star-like detections that Gaia's list does not hold and that were not detected on at least
    ``NEW_MIN_ABSENT`` other nights deep enough to show them. Candidates only: the detector also
    misses stars that are plainly there, so ``check_pictures`` has to look."""
    from scipy.spatial import cKDTree
    images = db.execute('SELECT * FROM images WHERE problem IS NULL').fetchall()
    extras = {im['id']: np.array([tuple(r) for r in db.execute(
        'SELECT ra, dec, mag, snr, grade FROM extras WHERE image_id = ?', (im['id'],))], float).reshape(-1, 5)
        for im in images}

    def unit(ra, dec):
        a, d = np.radians(ra), np.radians(dec)
        return np.column_stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    # everything an image shows, matched to the catalogue or not
    trees = {}
    for i, e in extras.items():
        known = np.array([tuple(r) for r in db.execute('SELECT ra, dec FROM stars WHERE image_id = ?', (i,))],
                         float).reshape(-1, 2)
        both = np.vstack([known, e[:, :2]])
        if len(both):
            trees[i] = cKDTree(unit(both[:, 0], both[:, 1]))
    out: List[NewSource] = []
    for im in images:
        e = extras[im['id']]
        e = e[(e[:, 3] >= NEW_MIN_SNR) & (e[:, 4] == STARLIKE)] if len(e) else e
        if not len(e) or im['end_jd'] - im['start_jd'] > MAX_SPAN_DAYS:
            continue
        absent: List[List[sqlite3.Row]] = [[] for _ in e]
        present: List[List[sqlite3.Row]] = [[] for _ in e]
        for other in images:
            if other['id'] == im['id'] or _same_night(im, other) or other['depth'] is None:
                continue
            if _sep_deg(im['ra'], im['dec'], other['ra'], other['dec']) > (
                    im['scale'] * math.hypot(im['width'], im['height'])
                    + other['scale'] * math.hypot(other['width'], other['height'])) / 7200.0:
                continue
            inside = _covers(other, e[:, 0], e[:, 1])
            reach = math.radians(max(1.5 * im['fwhm'] * im['scale'], 1.5 * other['fwhm'] * other['scale']) / 3600.0)
            hit = np.zeros(len(e), bool)
            if other['id'] in trees:
                hit = np.isfinite(trees[other['id']].query(unit(e[:, 0], e[:, 1]), distance_upper_bound=reach)[0])
            for j in np.flatnonzero(inside & hit):
                present[j].append(other)
            for j in np.flatnonzero(inside & ~hit & (other['depth'] >= e[:, 2] + NEW_DEPTH_MARGIN)):
                absent[j].append(other)
        for j in range(len(e)):
            if len(absent[j]) < NEW_MIN_ABSENT:
                continue
            seen = _one_per_night(present[j])
            # a night on which any of its stacks shows it is no night without it
            gone = _one_per_night([o for o in absent[j] if not any(_same_night(o, k) for k in seen)])
            if len(gone) >= NEW_MIN_ABSENT and len(seen) <= len(gone) // 2:
                out.append(NewSource(*(float(v) for v in e[j, :4]), im, gone, len(seen)))
    out.sort(key=lambda s: -s.snr)
    kept: List[NewSource] = []
    for s in out:                                          # the same source in several stacks of its night
        reach = 1.5 * s.image['fwhm'] * s.image['scale']
        if not any(_same_night(s.image, k.image) and _sep_deg(s.ra, s.dec, k.ra, k.dec) * 3600.0 <= reach for k in kept):
            kept.append(s)
    return kept


# Where the brightness is compared: the source, then 16 spots around it (in aperture radii)
_SPOTS = np.array([(0.0, 0.0)] + [(d * math.cos(t), d * math.sin(t)) for d, t0 in ((2.5, 0.0), (4.0, math.pi / 8))
                                  for t in t0 + np.arange(8) * math.pi / 4])


def _spot_fluxes(db: sqlite3.Connection, im: sqlite3.Row, places: Sequence[Tuple[float, float, float]]
                 ) -> Optional[List[Tuple[np.ndarray, float]]]:
    """For each (ra, dec, aperture radius in arcsec): the green flux at ``_SPOTS`` (1.0 = mag 0) and how
    concentrated the source is against the picture's own stars (1 = like a star). None: no picture."""
    from src import fits_file as fits
    from src.photometry_core import aperture_photometry_batch
    from src.stack_input import NotAStackError, load_stack_any
    from src.wcs import WCS
    try:
        st = os.stat(im['path'])
        if st.st_size != im['size'] or abs(st.st_mtime - im['mtime']) > 2.0:
            return None                                    # another picture by now: its numbers do not apply
        green = np.ascontiguousarray(load_stack_any(im['path'])[0][:, :, 1:2])
    except (NotAStackError, OSError, ValueError, KeyError) as e:
        log.debug("archive: %s cannot be read again: %s", im['path'], e)
        return None
    h = fits.Header()
    for k, v in json.loads(im['wcs']).items():
        h[k] = v
    w = WCS(h, naxis=2)
    stars = np.array([tuple(r) for r in db.execute(
        'SELECT x, y, mag_g, snr FROM stars WHERE image_id = ? AND mag_g IS NOT NULL AND flags & ? = 0',
        (im['id'], SATURATED | EXTENDED))], float).reshape(-1, 4)
    sx, sy = (stars[:, 0] + 0.5) * im['width'], (stars[:, 1] + 0.5) * im['height']
    out = []
    for ra, dec, radius in places:
        x, y = (float(v) for v in w.all_world2pix(ra, dec, 0))
        r = radius / im['scale']
        near = np.argsort(np.hypot(sx - x, sy - y))[:80]
        near = near[np.argsort(-stars[near, 3])][:40]      # the best of the nearest; the median takes the blends
        rings = (1.5 * r, 2.2 * r)
        ref = aperture_photometry_batch(green, sx[near], sy[near], r, *rings)[0][:, 0]
        core = aperture_photometry_batch(green, sx[near], sy[near], 0.5 * r, *rings)[0][:, 0]
        with np.errstate(invalid='ignore', divide='ignore'):
            unit = np.nanmedian(np.where(ref > 0, 10 ** (-0.4 * stars[near, 2]) / ref, np.nan)) if len(near) >= NEW_CALIBRATORS else np.nan
            typical = np.nanmedian(np.where(ref > 0, core / ref, np.nan)) if len(near) >= NEW_CALIBRATORS else np.nan
        px, py = x + r * _SPOTS[:, 0], y + r * _SPOTS[:, 1]
        flux = aperture_photometry_batch(green, px, py, r, *rings)[0][:, 0]
        own = aperture_photometry_batch(green, px[:1], py[:1], 0.5 * r, *rings)[0][0, 0]
        out.append((flux * unit, float(own / flux[0] / typical) if flux[0] > 0 else np.nan))
    return out


def spot_verdict(own: np.ndarray, other: np.ndarray) -> Optional[bool]:
    """Whether the source is missing on the other night: True missing, False it is there, None the
    pixels cannot tell. Both are calibrated fluxes at ``_SPOTS``: what the nebula or a neighbour's
    wings do to the difference, they do to the spots around it as well."""
    diff = own - other
    around = diff[1:][np.isfinite(diff[1:])]
    if not (np.isfinite(diff[0]) and own[0] > 0) or len(around) < 8:
        return None
    if other[0] >= 0.5 * own[0]:
        return False
    gain = diff[0] - np.median(around)
    if gain < NEW_SPOT_SIGMA * max(float(_mad(around)), 1e-12) or gain < 0.6 * own[0] or other[0] > 0.3 * own[0]:
        return None
    return True


def on_a_trail(own: np.ndarray, others: Sequence[np.ndarray]) -> bool:
    """Whether light of that night alone runs through the source: a satellite that flashed. Its trail
    shows at two opposite spots of the inner ring, faintly at each (a real one: 3 and 5 sigma)."""
    diff = own - np.median(np.array(others), axis=0)
    around = diff[1:][np.isfinite(diff[1:])]
    if len(around) < 8:
        return False
    z = (diff - np.median(around)) / max(float(_mad(around)), 1e-12)
    a, b = z[1:5], z[5:9]
    return bool(np.any((a > 1.5) & (b > 1.5) & (a + b > 4.0 * math.sqrt(2.0))))


def check_pictures(db: sqlite3.Connection, found: Sequence[NewSource], tell=None) -> Tuple[List[NewSource], int]:
    """Look at the pixels: the candidates that are a point of light on their own night and missing on
    ``NEW_MIN_ABSENT`` others, and how many could not be judged (a picture is gone, or has too few
    good stars to compare its brightness)."""
    scaled = {r[0] for r in db.execute(
        'SELECT image_id FROM stars WHERE mag_g IS NOT NULL AND flags & ? = 0 GROUP BY image_id HAVING COUNT(*) >= ?',
        (SATURATED | EXTENDED, NEW_CALIBRATORS))}
    jobs: Dict[int, List[Tuple[int, float]]] = {}
    rows: Dict[int, sqlite3.Row] = {}
    for n, s in enumerate(found):
        s.absent = [im for im in s.absent if im['id'] in scaled][:NEW_LOOK_AT]
        used = [s.image, *s.absent]
        radius = 1.6 * max(im['fwhm'] * im['scale'] for im in used)
        for im in used:
            rows[im['id']] = im
            jobs.setdefault(im['id'], []).append((n, radius))
    seen: Dict[Tuple[int, int], Tuple[np.ndarray, float]] = {}
    for done, (i, todo) in enumerate(jobs.items(), 1):
        got = _spot_fluxes(db, rows[i], [(found[n].ra, found[n].dec, r) for n, r in todo])
        for (n, _r), g in zip(todo, got or []):
            seen[(n, i)] = g
        if tell:
            tell(done, len(jobs))
    left: List[NewSource] = []
    unchecked = 0
    for n, s in enumerate(found):
        mine = seen.get((n, s.image['id']))
        others = [(im, seen[(n, im['id'])][0]) for im in s.absent if (n, im['id']) in seen]
        others = [(im, o) for im, o in others if np.isfinite(o[0])]
        if mine is None or not np.isfinite(mine[1]) or len(others) < NEW_MIN_ABSENT:
            unchecked += 1
            continue
        if not NEW_CORE[0] <= mine[1] <= NEW_CORE[1]:
            continue
        if on_a_trail(mine[0], [o for _im, o in others]):
            continue
        said = [(im, spot_verdict(mine[0], o)) for im, o in others]
        s.absent = [im for im, v in said if v]
        if len(s.absent) >= NEW_MIN_ABSENT and not any(v is False for _im, v in said):
            left.append(s)
    return left, unchecked


# ------------------------------------------------------------------------------- names from outside

def find_changes(db: sqlite3.Connection, tell=None) -> Tuple[List[Change], int, int, int]:
    """Every field's ``changes``, and the numbers of fields, stacks and stars compared.
    ``tell(done, total)`` before each field and at the end."""
    found, looked, nights, stars = [], 0, 0, 0
    groups = fields(db)
    for n, group in enumerate(groups):
        if tell:
            tell(n, len(groups))
        fd = level(db, group)
        if fd is None:
            continue
        looked += 1
        nights += int(fd.usable.sum())
        stars += int((np.isfinite(fd.resid[1]).sum(axis=0) >= MIN_NIGHTS).sum())
        found += changes(fd)
    if tell and groups:
        tell(len(groups), len(groups))
    return found, looked, nights, stars


def label_changes(found: Sequence[Change]) -> bool:
    """Write the AAVSO index's name and type beside known variables. False: it could not be asked
    about some of them (their label stays empty)."""
    from src.net_query import vizier_mirror_cone
    left = [c for c in found if not c.label]
    failed = 0
    while left and failed < 2:                             # one field may fail, a dead server does not get them all
        first = left[0]
        near = [c for c in left if _sep_deg(c.ra, c.dec, first.ra, first.dec) <= 0.8]
        reach = max(float(_sep_deg(c.ra, c.dec, first.ra, first.dec)) for c in near) + 0.005    # no wider than needed: it is slow
        t = vizier_mirror_cone(first.ra, first.dec, reach, 'B/vsx/vsx',
                               ['Name', 'Type', 'max', 'min', 'Period', 'RAJ2000', 'DEJ2000'], max_rows=20000)
        if t is None:
            failed += 1
            left = [c for c in left if not any(c is n for n in near)]
            continue
        for c in near:
            c.label = T_('not in the AAVSO variable star index')
            if len(t):
                d = _sep_deg(t['RAJ2000'], t['DEJ2000'], c.ra, c.dec) * 3600.0
                k = int(np.argmin(d))
                if d[k] < 5.0:
                    c.label = f"{str(t['Name'][k]).strip()} ({str(t['Type'][k]).strip() or 'type unknown'})"
        left = [c for c in left if not c.label]
    return failed == 0


DEEP_ROWS = 20000               # Gaia stars of one field for the check of new sources


def _asteroids(im: sqlite3.Row) -> Optional[List[Dict[str, Any]]]:
    from src.net_query import skybot_cone_search
    radius = 0.5 * im['scale'] * math.hypot(im['width'], im['height']) / 3600.0
    for _try in range(2):                                  # it is slow and often fails once
        objs = skybot_cone_search(im['ra'], im['dec'], radius, 0.5 * (im['start_jd'] + im['end_jd']))
        if objs is not None:
            return objs
    return None


def label_new(found: Sequence[NewSource], limit: int = 40) -> Tuple[List[NewSource], bool]:
    """Say what is known about each source and drop those a deeper Gaia list explains. Returns
    (what is left, whether every catalogue answered). At most ``limit`` are looked up one by one."""
    from src.net_query import vizier_mirror_cone
    from src.sky_archive import field_stars
    complete = True
    left: List[NewSource] = []
    by_image: Dict[int, List[NewSource]] = {}
    for s in found:
        by_image.setdefault(s.image['id'], []).append(s)
    for group in by_image.values():
        im = group[0].image
        t = field_stars(im['ra'], im['dec'],
                        0.5 * im['scale'] * math.hypot(im['width'], im['height']) / 3600.0, DEEP_ROWS)
        complete &= t is not None
        for s in group:
            if t is not None:
                d = _sep_deg(t['ra'], t['dec'], s.ra, s.dec) * 3600.0
                if np.any((d <= max(5.0, im['fwhm'] * im['scale'])) & (t['phot_g_mean_mag'] <= s.mag + 1.5)):
                    continue
            left.append(s)
    left.sort(key=lambda s: -s.snr)
    asked: Dict[int, Optional[List[Dict[str, Any]]]] = {}
    for s in left[:limit]:
        im = s.image
        if im['id'] not in asked:
            asked[im['id']] = _asteroids(im)
        objs = asked[im['id']]
        complete &= objs is not None
        half_h = 12.0 * (im['end_jd'] - im['start_jd'])
        for o in objs or []:
            rate = math.hypot(o.get('dra_arcsec_h') or 0.0, o.get('ddec_arcsec_h') or 0.0)
            v = o.get('v_mag')
            if (v is None or v <= s.mag + 2.5) and _sep_deg(o['ra'], o['dec'], s.ra, s.dec) * 3600.0 <= 15.0 + rate * half_h:
                who = ' '.join(str(o[k]) for k in ('number', 'name') if o.get(k))
                s.label = T_('asteroid {name}, predicted V {mag}', name=who, mag=f'{v:.1f}') if v is not None \
                    else T_('asteroid {name}', name=who)
                break
        if s.label:
            continue
        reach = max(4.0, 0.5 * im['fwhm'] * im['scale'])
        v = vizier_mirror_cone(s.ra, s.dec, reach / 3600.0, 'B/vsx/vsx',
                               ['Name', 'Type', 'max', 'RAJ2000', 'DEJ2000'], max_rows=20)
        t = vizier_mirror_cone(s.ra, s.dec, 6.0 / 3600.0, 'II/349/ps1', ['RAJ2000', 'DEJ2000', 'gmag', 'rmag'], max_rows=20)
        complete &= t is not None and v is not None
        if v is not None and len(v):
            k = int(np.argmin(_sep_deg(v['RAJ2000'], v['DEJ2000'], s.ra, s.dec)))
            who = str(v['Name'][k]).strip()
            kind = str(v['Type'][k]).strip() or T_('type unknown')
            s.label = T_('known variable star {name} ({kind}), at its brightest mag {mag} in the AAVSO index', name=who, kind=kind,
                         mag=f"{float(v['max'][k]):.1f}") if np.isfinite(v['max'][k]) \
                else T_('known variable star {name} ({kind})', name=who, kind=kind)
        elif t is not None and len(t):
            brightest = min((float(np.nanmin(t[c])) for c in ('gmag', 'rmag') if np.isfinite(t[c]).any()), default=99.0)
            if brightest <= s.mag + 1.5:
                s.label = T_('known: Pan-STARRS source of mag {mag}', mag=f'{brightest:.1f}')
            elif brightest <= s.mag + 5.0:
                s.label = T_('a star or galaxy of mag {mag} is at this place: perhaps an outburst', mag=f'{brightest:.1f}')
        if not s.label:
            s.label = T_('not explained') if objs is not None and t is not None and v is not None \
                else T_('not explained; not every catalogue answered')
    return left, complete


# ------------------------------------------------------------------------------- known asteroids

ASTEROID_REACH_ARCSEC = 8.0     # prediction (SkyBoT, from the Earth's centre) against detection
ASTEROID_MIN_SNR = 2.0          # low: the place is known beforehand, so few chance detections get in
ASTEROID_MAG = 1.3


@dataclass
class Asteroid:
    name: str
    predicted_v: float
    ra: float
    dec: float
    mag: float
    snr: float
    off_arcsec: float
    image: sqlite3.Row


def match_asteroids(objs: Sequence[Dict[str, Any]], im: sqlite3.Row, det: np.ndarray, elsewhere: np.ndarray
                    ) -> List[Asteroid]:
    """Predicted asteroids with a detection where they should be. ``det``: (ra, dec, mag, snr) of the
    stack's detections that are no catalogued star; ``elsewhere``: (ra, dec) of everything other nights
    show there: what is still in place on another night is no asteroid."""
    out: List[Asteroid] = []
    if not len(det):
        return out
    for o in objs:
        v = o.get('v_mag')
        if v is None:
            continue
        d = _sep_deg(det[:, 0], det[:, 1], o['ra'], o['dec']) * 3600.0
        for j in np.argsort(d)[:3]:
            if d[j] > ASTEROID_REACH_ARCSEC:
                break
            ra, dec, mag, snr = (float(x) for x in det[j])
            if snr < ASTEROID_MIN_SNR or abs(mag - v) > ASTEROID_MAG:
                continue
            if len(elsewhere) and np.min(_sep_deg(elsewhere[:, 0], elsewhere[:, 1], ra, dec)) * 3600.0 <= 5.0:
                continue
            name = ' '.join(str(o[k]) for k in ('number', 'name') if o.get(k))
            out.append(Asteroid(name, float(v), ra, dec, mag, snr, float(d[j]), im))
            break
    return out


def asteroids(db: sqlite3.Connection, ask: bool = True, tell=None) -> Tuple[List[Asteroid], int]:
    """Known asteroids in every stack; (found, stacks whose prediction could not be had). The
    predictions are kept in the archive: SkyBoT takes about 10 s per field."""
    images = db.execute('SELECT * FROM images WHERE problem IS NULL AND depth IS NOT NULL').fetchall()
    images = [im for im in images if im['end_jd'] - im['start_jd'] <= MAX_SPAN_DAYS]
    have = {r[0]: json.loads(r[1]) for r in db.execute('SELECT image_id, found FROM asteroids')}
    todo = [im for im in images if im['id'] not in have] if ask else []
    if todo:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as pool:                # a public server: two questions at a time
            for n, (im, objs) in enumerate(zip(todo, pool.map(lambda r: _asteroids(dict(r)), todo)), 1):
                if objs is not None:
                    faint = im['depth'] + 1.5
                    have[im['id']] = [o for o in objs if o.get('v_mag') is not None and o['v_mag'] <= faint]
                    with db:
                        db.execute('INSERT OR REPLACE INTO asteroids VALUES(?, ?)', (im['id'], json.dumps(have[im['id']])))
                if tell:
                    tell(n, len(todo))
    out: List[Asteroid] = []
    for im in images:
        objs = have.get(im['id'])
        if not objs:
            continue
        det = np.array([tuple(r) for r in db.execute(
            'SELECT ra, dec, mag, snr FROM extras WHERE image_id = ? AND grade > 0', (im['id'],))], float).reshape(-1, 4)
        reach = im['scale'] * math.hypot(im['width'], im['height']) / 3600.0
        others = [o['id'] for o in images if o['id'] != im['id'] and _sep_deg(o['ra'], o['dec'], im['ra'], im['dec']) < reach
                  and (o['start_jd'] > im['end_jd'] + 0.02 or im['start_jd'] > o['end_jd'] + 0.02)]
        spots = [tuple(r) for i in others for r in db.execute(
            'SELECT ra, dec FROM extras WHERE image_id = ? AND snr >= 2 UNION ALL SELECT ra, dec FROM stars WHERE image_id = ?',
            (i, i))]
        out += match_asteroids(objs, im, det, np.array(spots, float).reshape(-1, 2))
    out.sort(key=lambda a: a.image['start_jd'])
    return out, sum(im['id'] not in have for im in images)
