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
import math
import sqlite3
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.sky_archive import BLENDED, EDGE, EXTENDED, SATURATED

MIN_NIGHTS = 4                  # epochs a star needs
MIN_STARS = 40                  # stars two nights must share for the surface fit
NIGHT_SIGMA = 4.0               # a night's deviation, in that night's own scatter ...
NIGHT_MAG = 0.08                # ... and in magnitudes
SCATTER_FLOOR = 0.012
WIDTH_RANK = 0.8                # rank correlation with the star width that marks a blend
WIDTH_NIGHTS = 6                # nights before that correlation means anything
MAX_SPAN_DAYS = 1.0             # a stack over several nights has no epoch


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
        if seen.sum() >= WIDTH_NIGHTS and abs(width_rank(width[seen], w[seen])) >= WIDTH_RANK:
            kind = 'follows star width'
        out.append(Change(float(fd.ra[i]), float(fd.dec[i]), float(fd.g[i]), float(np.ptp(w[seen])), int(seen.sum()),
                          int(off.sum()), float(np.median(np.abs(w[off]) / s[off])), fd.name, kind,
                          [(float(jd[k]), float(w[k]), float(s[k])) for k in np.flatnonzero(seen)]))
    rank = {'changes': 0, 'one night': 1, 'follows star width': 2}
    out.sort(key=lambda c: (rank[c.kind], -c.strength * math.sqrt(c.deviating)))
    return out


# ------------------------------------------------------------------------------- names from outside

def label_changes(found: Sequence[Change]) -> bool:
    """Write the AAVSO index's name and type beside known variables. False: it could not be asked."""
    from src.net_query import vizier_mirror_cone
    left = [c for c in found if not c.label]
    while left:
        first = left[0]
        near = [c for c in left if _sep_deg(c.ra, c.dec, first.ra, first.dec) <= 0.8]
        t = vizier_mirror_cone(first.ra, first.dec, 0.85, 'B/vsx/vsx',
                               ['Name', 'Type', 'max', 'min', 'Period', 'RAJ2000', 'DEJ2000'], max_rows=20000)
        if t is None:
            return False
        for c in near:
            c.label = 'not in the AAVSO variable star index'
            if len(t):
                d = _sep_deg(t['RAJ2000'], t['DEJ2000'], c.ra, c.dec) * 3600.0
                k = int(np.argmin(d))
                if d[k] < 5.0:
                    c.label = f"{str(t['Name'][k]).strip()} ({str(t['Type'][k]).strip() or 'type unknown'})"
        left = [c for c in left if not c.label]
    return True


def _asteroids(im: sqlite3.Row) -> Optional[List[Dict[str, Any]]]:
    from src.net_query import skybot_cone_search
    radius = 0.5 * im['scale'] * math.hypot(im['width'], im['height']) / 3600.0
    for _try in range(2):                                  # it is slow and often fails once
        objs = skybot_cone_search(im['ra'], im['dec'], radius, 0.5 * (im['start_jd'] + im['end_jd']))
        if objs is not None:
            return objs
    return None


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
