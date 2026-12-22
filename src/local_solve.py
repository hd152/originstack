"""Offline plate solving against a local Gaia star index (``--plate-solver local``).

No external binary, no API key and -- once the index covers the field -- no
network. Two parts:

**Star index.** Gaia DR3 stars in fixed sky tiles (5 deg Dec bands, each cut
into ~5 deg RA cells), the brightest ``TILE_MAX_STARS`` per tile below
``TILE_MAG_LIMIT``, one ``.npy`` per tile under ``star_index_dir()``. A tile
the solver needs and does not have is fetched from Gaia's TAP service and kept
when the run is online, so any field solved once solves offline afterwards;
``tools/build_star_index.py`` fills a region or the whole sky ahead of time
(~1650 tiles, ~80 MB) for a machine that is never online. ~120 stars/deg^2 --
about 100 in an Origin-sized (1.3 x 0.8 deg) field.

**Solver.** Hint-driven, not all-sky blind: a position hint (an existing WCS in
the header -- e.g. the Origin ``info.json`` session solve -- ``RA``/``DEC``/
``OBJCTRA`` keywords, or a caller-supplied centre) and, when known, a pixel
scale (WCS, ``FOCALLEN``+``XPIXSZ``). Catalogue stars around each candidate
centre are projected onto the tangent plane at the trial scale and matched to
the image's brightest stars with ``blind_match.match_rigid_unknown_rotation``
(the rotation-agnostic native matcher ``--merge`` uses), for both parities.
A hit is refined to a full affine (``CD`` matrix) by iterated nearest-neighbour
least squares, re-centred on the image centre, and accepted only with enough
inliers at a small residual. Candidate centres cover ``search_radius`` in
half-field steps, and the scale is swept in 2 % steps across its uncertainty,
so a coarse hint (an object name's coordinates, a header scale off by a few
percent) still solves -- each trial is a few ms.
"""
from __future__ import annotations

import logging
import math
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from src.utils import safe_print

_log = logging.getLogger('originstack')

BAND_DEG = 5.0
TILE_MAG_LIMIT = 15.0
TILE_MAX_STARS = 3000
_N_BANDS = int(round(180.0 / BAND_DEG))

IMG_STARS = 40            # brightest image stars used for the pattern match
MIN_INLIERS = 8
MAX_RMS_PX = 1.5
TRIAL_THREADS = 6         # the matcher releases the GIL; most of a failed solve is spent in it
TRIALS_BEFORE_THREADS = 2  # both parities at the hint: where a good hint solves
SCALE_STEP = 1.02         # trial-scale ratio; the matcher tolerates ~1% in pair distances


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def star_index_dir() -> str:
    """``$ORIGINSTACK_STAR_INDEX``, else a per-user cache directory."""
    env = os.environ.get('ORIGINSTACK_STAR_INDEX')
    if env:
        return env
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
        return os.path.join(base, 'OriginStack', 'star_index')
    base = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    return os.path.join(base, 'originstack', 'star_index')


def _n_ra(band: int) -> int:
    dec_c = -90.0 + (band + 0.5) * BAND_DEG
    return max(1, int(round(360.0 * math.cos(math.radians(dec_c)) / BAND_DEG)))


def tile_bounds(band: int, r: int) -> Tuple[float, float, float, float]:
    """(ra_lo, ra_hi, dec_lo, dec_hi) of tile (band, r), degrees."""
    n = _n_ra(band)
    return (r * 360.0 / n, (r + 1) * 360.0 / n,
            -90.0 + band * BAND_DEG, -90.0 + (band + 1) * BAND_DEG)


def all_tiles() -> List[Tuple[int, int]]:
    return [(b, r) for b in range(_N_BANDS) for r in range(_n_ra(b))]


def tiles_for_cone(ra: float, dec: float, radius: float) -> List[Tuple[int, int]]:
    """Tiles that may hold stars within *radius* deg of (ra, dec)."""
    lo, hi = max(-90.0, dec - radius), min(90.0, dec + radius)
    b0 = max(0, int((lo + 90.0) // BAND_DEG))
    b1 = min(_N_BANDS - 1, int((hi + 90.0) // BAND_DEG))
    out = []
    for b in range(b0, b1 + 1):
        n = _n_ra(b)
        _, _, blo, bhi = tile_bounds(b, 0)
        # widest RA half-extent of the cone inside this band
        dmax = max(abs(max(lo, blo)), abs(min(hi, bhi)))
        c = math.cos(math.radians(min(dmax, 89.999)))
        if lo <= -89.999 or hi >= 89.999 or radius >= 90.0 or radius / max(c, 1e-6) >= 180.0:
            out.extend((b, r) for r in range(n))
            continue
        half = math.degrees(math.asin(min(1.0, math.sin(math.radians(radius)) / c)))
        width = 360.0 / n
        for r in range(n):
            ra_lo = r * width
            # distance from the cone's RA to the tile's RA interval, with wrap
            d = (ra - ra_lo) % 360.0
            if d <= width or (360.0 - d) <= half or (d - width) <= half:
                out.append((b, r))
    return out


def _tile_path(band: int, r: int, root: Optional[str] = None) -> str:
    return os.path.join(root or star_index_dir(), f'b{band:02d}_r{r:03d}.npy')


def fetch_tile(band: int, r: int, root: Optional[str] = None,
               timeout: float = 120.0) -> Optional[np.ndarray]:
    """Query Gaia DR3 for one tile and store it. Returns the (N, 3) array
    (ra, dec, G) or None when the query failed (offline, network error)."""
    from src import net_query
    ra_lo, ra_hi, dec_lo, dec_hi = tile_bounds(band, r)
    # ADQL for Gaia's TAP service; only float-formatted bounds are interpolated.
    adql = (f"SELECT TOP {TILE_MAX_STARS} ra, dec, phot_g_mean_mag "  # nosec B608
            f"FROM gaiadr3.gaia_source WHERE ra >= {ra_lo:.9f} AND ra < {ra_hi:.9f} "
            f"AND dec >= {dec_lo:.9f} AND dec < {dec_hi:.9f} "
            f"AND phot_g_mean_mag < {TILE_MAG_LIMIT} ORDER BY phot_g_mean_mag")
    try:
        net_query._require_online(net_query._GAIA_TAP)
    except net_query.OfflineError:
        return None
    tb = net_query.tap_query(net_query._GAIA_TAP, adql, timeout=timeout)
    if tb is None:
        return None
    arr = np.column_stack([np.asarray(tb['ra'], float), np.asarray(tb['dec'], float),
                           np.asarray(tb['phot_g_mean_mag'], float)]) if len(tb) else np.zeros((0, 3))
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    path = _tile_path(band, r, root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # a name of its own: the prefetch thread and the main thread can fetch the same tile at once
    tmp = f'{path}.{os.getpid()}.{threading.get_ident()}.tmp.npy'
    np.save(tmp, arr.astype(np.float64))
    _replace_shared(tmp, path)
    return arr


def _replace_shared(tmp: str, path: str, tries: int = 6) -> None:
    """``os.replace(tmp, path)`` when another thread may be replacing ``path`` with the same
    content at the same moment. Windows refuses one of two simultaneous renames onto one name
    (PermissionError, "Access is denied"; tests/test_prefetch.py failed 3 runs in 6 on it), so
    the loser retries briefly, and once a complete file is in place its own copy is dropped."""
    import time
    for attempt in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == tries - 1:
                if os.path.exists(path):        # the other writer's identical tile won
                    try:
                        os.remove(tmp)
                    except OSError:
                        _log.debug("tile temp file not removed: %s", tmp, exc_info=True)
                    return
                raise
            time.sleep(0.02 * (attempt + 1))


def load_tile(band: int, r: int, root: Optional[str] = None) -> Optional[np.ndarray]:
    p = _tile_path(band, r, root)
    if not os.path.exists(p):
        return None
    try:
        return np.load(p)
    except Exception as e:
        _log.debug("star index tile %s unreadable: %s", p, e)
        return None


def cone_catalog(ra: float, dec: float, radius: float, fetch: bool = True,
                 root: Optional[str] = None) -> Tuple[np.ndarray, float]:
    """Index stars within *radius* deg of (ra, dec), brightest first, and the
    fraction of the needed tiles that were available. Missing tiles are fetched
    (and cached) when *fetch* and the run is online."""
    tiles = tiles_for_cone(ra, dec, radius)
    parts, have = [], 0
    for b, r in tiles:
        t = load_tile(b, r, root)
        if t is None and fetch:
            t = fetch_tile(b, r, root)
        if t is not None:
            have += 1
            if len(t):
                parts.append(t)
    cov = have / len(tiles) if tiles else 0.0
    if not parts:
        return np.zeros((0, 3)), cov
    cat = np.concatenate(parts)
    sep = angular_sep_deg(cat[:, 0], cat[:, 1], ra, dec)
    cat = cat[sep <= radius]
    return cat[np.argsort(cat[:, 2], kind='stable')], cov


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def angular_sep_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = (np.sin((d2 - d1) / 2) ** 2
         + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


def project_tan(ra, dec, ra0: float, dec0: float):
    """Gnomonic standard coordinates (xi, eta), degrees, about (ra0, dec0)."""
    a, d = np.radians(ra), np.radians(dec)
    a0, d0 = math.radians(ra0), math.radians(dec0)
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cosc
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cosc
    return np.degrees(xi), np.degrees(eta)


def deproject_tan(xi, eta, ra0: float, dec0: float):
    x, y = np.radians(xi), np.radians(eta)
    a0, d0 = math.radians(ra0), math.radians(dec0)
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    with np.errstate(invalid='ignore', divide='ignore'):
        dec = np.arcsin(np.cos(c) * np.sin(d0)
                        + np.where(rho > 0, y * np.sin(c) * np.cos(d0) / np.where(rho > 0, rho, 1), 0))
        ra = a0 + np.arctan2(x * np.sin(c),
                             rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.degrees(ra) % 360.0, np.degrees(dec)


# ---------------------------------------------------------------------------
# Hints
# ---------------------------------------------------------------------------

@dataclass
class SolveHint:
    ra: float                       # deg
    dec: float                      # deg
    search_radius: float = 0.0      # deg; how far the true centre may be from (ra, dec)
    scale: Optional[float] = None   # arcsec/px
    scale_tol: float = 0.05         # fractional uncertainty of *scale*
    source: str = ''


def _sexagesimal(val, hours: bool) -> Optional[float]:
    """Degrees from a numeric keyword or numeric string (already degrees) or a
    sexagesimal string (hours for RA when *hours*)."""
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return float(val)
    except (TypeError, ValueError):
        pass
    try:
        txt = str(val).strip()
        sign = -1.0 if txt.startswith('-') else 1.0
        for ch in ':hmsd\'"':
            txt = txt.replace(ch, ' ')
        parts = [abs(float(p)) for p in txt.replace('+', ' ').replace('-', ' ').split()]
        v = parts[0] + (parts[1] / 60.0 if len(parts) > 1 else 0.0)             + (parts[2] / 3600.0 if len(parts) > 2 else 0.0)
        return sign * v * (15.0 if hours else 1.0)
    except (IndexError, ValueError):
        return None


# Smart telescopes whose frames carry neither FOCALLEN nor XPIXSZ: (INSTRUME/TELESCOP
# prefix, focal length mm, pixel um). Vaonis Stellina: 80 mm f/5, IMX178 (INSTRUME
# 'stellina-7ba7ce', the unit's id after the dash).
_INSTRUMENT_OPTICS = (
    ('stellina', 400.0, 2.4),
)


def instrument_scale(header) -> Optional[float]:
    """Native arcsec/px of a known instrument named in the header, or None."""
    try:
        names = [str(header.get(k) or '').strip().lower() for k in ('INSTRUME', 'TELESCOP')]
    except AttributeError:
        return None
    for prefix, fl, px in _INSTRUMENT_OPTICS:
        if any(n.startswith(prefix) for n in names):
            return px / 1000.0 / fl * 206264.806
    return None


def hint_from_header(header, shape: Tuple[int, int]) -> Optional[SolveHint]:
    """Position/scale hint from a FITS header: an existing TAN WCS (centre of the
    image, its scale; searched a field-width around, since a capture-app solve
    of the raw frame can be off after cropping), else pointing keywords."""
    h, w = shape
    scale = None
    try:
        if header.get('CD1_1') is not None:
            cd = np.array([[float(header['CD1_1']), float(header.get('CD1_2', 0.0))],
                           [float(header.get('CD2_1', 0.0)), float(header['CD2_2'])]])
            scale = math.sqrt(abs(np.linalg.det(cd))) * 3600.0
        elif header.get('CDELT1') is not None:
            scale = abs(float(header['CDELT1'])) * 3600.0
    except (TypeError, ValueError, KeyError):
        scale = None
    if scale is None:
        try:
            # XPIXSZ is the binned pixel (MaxIm/SBIG convention, which TheSkyX and
            # N.I.N.A. write: 18 um at 2x2 for a 9 um sensor); XBINNING must not scale it again
            fl, px = float(header.get('FOCALLEN') or 0), float(header.get('XPIXSZ') or 0)
            if fl > 0 and px > 0:
                scale = px / 1000.0 / fl * 206264.806
        except (TypeError, ValueError):
            scale = None
    if scale is None:
        scale = instrument_scale(header)
    ctype = str(header.get('CTYPE1', ''))
    if 'TAN' in ctype and header.get('CRVAL1') is not None and scale:
        try:
            from astropy.wcs import WCS
            wcs = WCS(header, naxis=2)
            ra, dec = wcs.all_pix2world([[(w - 1) / 2.0, (h - 1) / 2.0]], 0)[0]
            fov = scale * max(h, w) / 3600.0
            return SolveHint(float(ra) % 360.0, float(dec), search_radius=0.5 * fov,
                             scale=scale, scale_tol=0.03, source='header WCS')
        except Exception as e:
            _log.debug("header WCS hint failed: %s", e)
    for rk, dk in (('RA', 'DEC'), ('OBJCTRA', 'OBJCTDEC'), ('RA_OBJ', 'DEC_OBJ')):
        if header.get(rk) is not None and header.get(dk) is not None:
            # a number is degrees; a sexagesimal string is hours under any of these
            # keys (TheSkyX writes RA = '21 00 12.5' beside OBJCTRA)
            ra = _sexagesimal(header[rk], hours=True)
            dec = _sexagesimal(header[dk], False)
            if ra is not None and dec is not None:
                fov = (scale or 2.0) * max(h, w) / 3600.0
                return SolveHint(ra % 360.0, dec, search_radius=max(1.0, fov),
                                 scale=scale, scale_tol=0.05 if scale else 0.0,
                                 source=f'{rk}/{dk} keywords')
    return None


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

@dataclass
class LocalSolution:
    crval: Tuple[float, float]
    crpix: Tuple[float, float]      # FITS 1-based
    cd: np.ndarray                  # 2x2, deg/px
    n_match: int
    rms_px: float
    scale_arcsec: float

    def header_cards(self) -> Dict[str, tuple]:
        return {
            'CTYPE1': ('RA---TAN', 'WCS axis 1: RA, gnomonic projection'),
            'CTYPE2': ('DEC--TAN', 'WCS axis 2: Dec, gnomonic projection'),
            'CRVAL1': (self.crval[0], 'RA at reference pixel (deg)'),
            'CRVAL2': (self.crval[1], 'Dec at reference pixel (deg)'),
            'CRPIX1': (self.crpix[0], 'X reference pixel (1-based)'),
            'CRPIX2': (self.crpix[1], 'Y reference pixel (1-based)'),
            'CD1_1': (float(self.cd[0, 0]), 'WCS CD matrix [1,1]'),
            'CD1_2': (float(self.cd[0, 1]), 'WCS CD matrix [1,2]'),
            'CD2_1': (float(self.cd[1, 0]), 'WCS CD matrix [2,1]'),
            'CD2_2': (float(self.cd[1, 1]), 'WCS CD matrix [2,2]'),
            'CUNIT1': ('deg', ''), 'CUNIT2': ('deg', ''),
            'EQUINOX': (2000.0, 'Equinox of coordinates'),
            'RADESYS': ('ICRS', 'Gaia DR3 reference frame'),
            'WCSORIG': ('local_solve', 'WCS source: OriginStack local Gaia index'),
            'PLTNSTAR': (self.n_match, 'Stars matched by the plate solve'),
            'PLTRMS': (round(self.rms_px, 3), 'Plate solve residual RMS (px)'),
        }


def _image_stars(lum: np.ndarray) -> np.ndarray:
    from src.star_detect import detect_stars_matched_filter
    img = np.ascontiguousarray(lum, dtype=np.float32)
    img = np.nan_to_num(img - np.float32(np.nanmedian(img)))
    # the detector's default threshold is tuned for registration on deep stacks; a
    # shallow or nebula-filled image can leave a handful of stars, so step it down
    # (as registration.registration_stars does for thin catalogues)
    s = None
    for k in (22.0, 12.0, 8.0, 6.0):
        s = detect_stars_matched_filter(img, k_confirm=k)
        if s is not None and len(s) >= 3 * IMG_STARS:
            break
    if s is None or len(s) == 0:
        return np.zeros((0, 3))
    xy = np.column_stack([s['xcentroid'], s['ycentroid'], s['flux']]).astype(float)
    xy = xy[np.all(np.isfinite(xy), axis=1)]
    xy = xy[np.argsort(-xy[:, 2])]
    # A very bright star's halo, spikes and split core detect as a cluster of
    # "stars" that outrank the real field (a mag-1.7 star put 14 of the top 40
    # within 211 px of itself, and the field did not solve): drop fainter
    # detections within a brightness-scaled radius of each bright one.
    if len(xy) > 10:
        f_ref = float(np.median(xy[:min(len(xy), 100), 2]))
        keep = np.ones(len(xy), bool)
        for i in range(len(xy)):
            if not keep[i]:
                continue
            ratio = xy[i, 2] / max(f_ref, 1e-12)
            r = 10.0 if ratio < 10.0 else 25.0 * math.sqrt(ratio)
            d = np.hypot(xy[i + 1:, 0] - xy[i, 0], xy[i + 1:, 1] - xy[i, 1])
            keep[i + 1:] &= d > r
        xy = xy[keep]
    # drop the very brightest few: saturated cores centroid badly
    return xy[min(3, len(xy) // 10):]


def _as_sources(x, y, flux) -> np.ndarray:
    a = np.zeros(len(x), dtype=[('xcentroid', 'f8'), ('ycentroid', 'f8'), ('flux', 'f8')])
    a['xcentroid'], a['ycentroid'], a['flux'] = x, y, flux
    return a


def _nn_pairs(p: np.ndarray, q: np.ndarray, tol: float) -> Tuple[np.ndarray, np.ndarray]:
    """Mutual nearest neighbours of point sets p -> q within *tol*."""
    from scipy.spatial import cKDTree
    if len(p) == 0 or len(q) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    d, j = cKDTree(q).query(p, distance_upper_bound=tol)
    ok = np.isfinite(d)
    i = np.nonzero(ok)[0]
    j = j[ok]
    _, back = cKDTree(p).query(q[j])
    keep = back == i
    return i[keep], j[keep]


def _fit_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 affine mapping src (n,2) -> dst (n,2), least squares."""
    A = np.column_stack([src, np.ones(len(src))])
    coef, *_ = np.linalg.lstsq(A, dst, rcond=None)
    M = np.eye(3)
    M[:2, :2] = coef[:2].T
    M[:2, 2] = coef[2]
    return M


def _apply(M: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ M[:2, :2].T + M[:2, 2]


def _trial(img_xy: np.ndarray, cat: np.ndarray, ra0: float, dec0: float,
           scale: float, parity: int, center: np.ndarray, n_cat: int):
    """One (centre, scale, parity) attempt. Returns (affine image->tangent-plane
    arcsec, n_inliers, rms_px) or None."""
    from src.blind_match import match_rigid_unknown_rotation
    xi, eta = project_tan(cat[:, 0], cat[:, 1], ra0, dec0)
    # catalogue in trial pixel units about the image centre
    u = parity * xi * 3600.0 / scale
    v = -eta * 3600.0 / scale                    # image rows grow downward-ish; parity covers the rest
    cat_px = np.column_stack([u, v])[:n_cat]
    cflux = 10.0 ** (-0.4 * cat[:n_cat, 2])
    src = img_xy[:IMG_STARS]
    rel = src[:, :2] - center
    res = match_rigid_unknown_rotation(_as_sources(rel[:, 0], rel[:, 1], src[:, 2]),
                                       _as_sources(cat_px[:, 0], cat_px[:, 1], cflux),
                                       max_stars=max(len(src), n_cat), pixel_tol=6.0,
                                       dist_rel_tol=0.012, min_inliers=MIN_INLIERS)
    if res is None:
        return None
    M = np.asarray(res.params, float)
    # refine: similarity guess -> affine by iterated mutual-NN least squares, on
    # every detected image star and the full catalogue at this trial scale
    all_rel = img_xy[:, :2] - center
    all_cat = np.column_stack([parity * xi * 3600.0 / scale, -eta * 3600.0 / scale])
    tol = 6.0
    i = j = None
    for _ in range(6):
        i, j = _nn_pairs(_apply(M, all_rel), all_cat, tol)
        if len(i) < MIN_INLIERS:
            return None
        M = _fit_affine(all_rel[i], all_cat[j])
        tol = max(2.0, tol * 0.6)
    r = _apply(M, all_rel[i]) - all_cat[j]
    rms = float(np.sqrt(np.mean(np.sum(r * r, axis=1))))
    # back to tangent-plane arcsec: undo the trial scale/parity
    to_arcsec = np.diag([parity * scale, -scale, 1.0])
    return to_arcsec @ M, len(i), rms, (i, j)


def _map_in_order(fn: Callable, items: Iterable) -> Iterator:
    """``map(fn, items)`` with the calls after the first ``TRIALS_BEFORE_THREADS`` in threads: the
    results come in the order of ``items``, which is read only a few calls ahead. Close it
    (``contextlib.closing``) to drop the calls not needed any more."""
    items = iter(items)
    for _, item in zip(range(TRIALS_BEFORE_THREADS), items):
        yield fn(item)
    n = min(TRIAL_THREADS, os.cpu_count() or 1)
    pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix='solve-trial')
    ahead: deque = deque()
    try:
        for item in items:
            ahead.append(pool.submit(fn, item))
            if len(ahead) >= 2 * n:
                yield ahead.popleft().result()
        while ahead:
            yield ahead.popleft().result()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _scales(hint: SolveHint) -> List[float]:
    if hint.scale and hint.scale_tol > 0:
        lo, hi = hint.scale * (1 - hint.scale_tol), hint.scale * (1 + hint.scale_tol)
    elif hint.scale:
        return [hint.scale]
    else:
        lo, hi = 0.3, 30.0
    n = int(math.ceil(math.log(hi / lo) / math.log(SCALE_STEP)))
    mid = math.sqrt(lo * hi)
    grid = sorted({mid * SCALE_STEP ** k for k in range(-n // 2 - 1, n // 2 + 2)
                   if lo * 0.99 <= mid * SCALE_STEP ** k <= hi * 1.01})
    return sorted(grid, key=lambda s: abs(math.log(s / (hint.scale or mid))))


DEEP_FIELD_STARS = 60     # index stars on the footprint below which a failed solve retries deeper
DEEP_STARS_PER_FIELD = 250  # rows of the deeper cone, per footprint area
DEEP_MAX_ROWS = 20000


def _deep_catalog(hint: SolveHint, big: np.ndarray, half_diag: float, h: int, w: int,
                  scales: List[float], verbose: bool) -> Optional[np.ndarray]:
    """A brightest-first Gaia cone deeper than the index, for a field the index holds too
    few stars of, or None. The index (~120 stars/deg^2, ``TILE_MAX_STARS`` per tile) is
    sized for an Origin field; a 0.6 deg field at 1"/px (16" RCOS, NGC 7023) held 45 index
    stars to G 12.5 and did not solve, and solved from Gaia to G 13 (rms 0.5 px). Only after
    the index failed, so a field that solves offline today never queries the network."""
    sep = angular_sep_deg(big[:, 0], big[:, 1], hint.ra, hint.dec) if len(big) else np.zeros(0)
    n_field = int(np.sum(sep <= half_diag))
    if n_field >= DEEP_FIELD_STARS:
        return None
    radius = hint.search_radius + half_diag * 1.2
    scale = float(np.median(scales))
    field_area = (h * scale / 3600.0) * (w * scale / 3600.0)
    rows = int(min(DEEP_MAX_ROWS, math.ceil(DEEP_STARS_PER_FIELD * math.pi * radius ** 2
                                             / max(field_area, 1e-6))))
    try:
        from src import net_query
        tb = net_query.gaia_cone_search(hint.ra, hint.dec, radius,
                                        ['ra', 'dec', 'phot_g_mean_mag'], max_rows=rows)
    except Exception as e:                       # offline, network error: keep the index's answer
        _log.debug("deeper Gaia cone for the local solve failed: %s", e)
        return None
    if tb is None or len(tb) <= len(big):
        return None
    arr = np.column_stack([np.asarray(tb['ra'], float), np.asarray(tb['dec'], float),
                           np.asarray(tb['phot_g_mean_mag'], float)])
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    arr = arr[np.argsort(arr[:, 2], kind='stable')]
    if verbose:
        safe_print(f"  [local solve] the index holds {n_field} stars on this field: "
                   f"retrying with {len(arr)} Gaia stars (to G {arr[-1, 2]:.1f})")
    return arr


def solve_local(lum: np.ndarray, hint: SolveHint, fetch: bool = True,
                root: Optional[str] = None, verbose: bool = False,
                time_budget_s: float = 120.0, binning: int = 1) -> Optional[LocalSolution]:
    """Plate-solve *lum* (2-D) near *hint*. Returns the solution or None.

    ``binning``: *lum* is a binned copy of the caller's image (``solve_raw_frame``); only the
    log line uses it, to report the scale of the native pixels the caller will write."""
    import time
    t0 = time.time()
    h, w = lum.shape
    img_xy = _image_stars(lum)
    if len(img_xy) < MIN_INLIERS:
        if verbose:
            safe_print(f"  [local solve] only {len(img_xy)} stars detected -- cannot solve")
        return None
    center = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
    scales = _scales(hint)
    max_scale = max(scales)
    half_diag = 0.5 * math.hypot(w, h) * max_scale / 3600.0
    field_min = min(w, h) * min(scales) / 3600.0
    # candidate centres: the hint, then rings at half-field steps out to the search radius
    step = max(0.5 * field_min, 0.05)
    cands = [(hint.ra, hint.dec)]
    nr = int(math.ceil(hint.search_radius / step)) if hint.search_radius > 0 else 0
    for k in range(1, nr + 1):
        n_on = max(6, int(round(2 * math.pi * k)))
        for q in range(n_on):
            a = 2 * math.pi * q / n_on
            ra, dec = deproject_tan(k * step * math.cos(a), k * step * math.sin(a),
                                    hint.ra, hint.dec)
            cands.append((float(ra), float(dec)))
    big, cov = cone_catalog(hint.ra, hint.dec, hint.search_radius + half_diag * 1.2,
                            fetch=fetch, root=root)
    if verbose:
        safe_print(f"  [local solve] {len(img_xy)} image stars, {len(big)} index stars "
                   f"({cov * 100:.0f}% tile coverage), {len(cands)} centre(s) x "
                   f"{len(scales)} scale(s) x 2 parities; hint from {hint.source or 'caller'}")
    if len(big) < MIN_INLIERS:
        return None
    n_cat = int(np.clip(1.5 * min(len(img_xy), IMG_STARS), 30, 80))

    def search(big, t_start):
        def trials():
            for k, (ra0, dec0) in enumerate(cands):
                sep = angular_sep_deg(big[:, 0], big[:, 1], ra0, dec0)
                cat = big[sep <= half_diag * 1.05]
                if len(cat) < MIN_INLIERS:
                    continue
                for scale in scales:
                    for parity in (1, -1):
                        if time.time() - t_start > time_budget_s:
                            return
                        yield k, ra0, dec0, cat, scale, parity

        def run(trial):
            k, ra0, dec0, cat, scale, parity = trial
            try:
                r = _trial(img_xy, cat, ra0, dec0, scale, parity, center, n_cat)
            except Exception as e:                   # a degenerate trial must not end the search
                _log.debug("local solve trial failed: %s", e)
                r = None
            return trial, r

        # Judged in the order of the trials, whichever thread finishes first: the best of the
        # first centre that matches, and no further than a match of half the stars
        best = best_k = None
        with closing(_map_in_order(run, trials())) as results:
            for (k, ra0, dec0, cat, _scale, _parity), r in results:
                if best is not None and k != best_k:
                    break
                if r is None:
                    continue
                M, n, rms, _pairs = r
                need = max(MIN_INLIERS, int(0.25 * min(len(img_xy), len(cat))))
                if n >= need and rms <= MAX_RMS_PX:
                    if best is None or n > best[1]:
                        best, best_k = (M, n, rms, ra0, dec0, cat), k
                    if n >= 0.5 * min(len(img_xy), len(cat)):
                        break
        return best

    best = search(big, t0)
    if best is None and fetch:
        deep = _deep_catalog(hint, big, half_diag, h, w, scales, verbose)
        if deep is not None:
            big = deep
            best = search(big, time.time())   # a budget of its own
    if best is None:
        if verbose:
            safe_print(f"  [local solve] no match ({time.time() - t0:.1f}s)")
        return None
    M, n, rms, ra0, dec0, cat = best
    # re-centre the tangent point on the image centre and refit once (the trial
    # centre can be a field-width off; a TAN projection about the wrong point
    # bends the mapping away from the affine the fit assumes)
    xi_c, eta_c = _apply(M, np.zeros((1, 2)))[0] / 3600.0
    ra_c, dec_c = deproject_tan(xi_c, eta_c, ra0, dec0)
    ra_c, dec_c = float(ra_c), float(dec_c)
    all_rel = img_xy[:, :2] - center
    for _ in range(2):
        xi, eta = project_tan(big[:, 0], big[:, 1], ra_c, dec_c)
        cat_as = np.column_stack([xi, eta]) * 3600.0
        guess = M.copy()
        guess[:2, 2] = 0.0
        i, j = _nn_pairs(_apply(guess, all_rel), cat_as, 3.0 * np.sqrt(abs(np.linalg.det(M[:2, :2]))))
        if len(i) < MIN_INLIERS:
            break
        M = _fit_affine(all_rel[i], cat_as[j])
        resid = _apply(M, all_rel[i]) - cat_as[j]
        px = np.sqrt(abs(np.linalg.det(M[:2, :2])))
        rms = float(np.sqrt(np.mean(np.sum(resid * resid, axis=1)))) / px
        n = len(i)
        xi_c, eta_c = _apply(M, np.zeros((1, 2)))[0] / 3600.0
        ra_c, dec_c = (float(v) for v in deproject_tan(xi_c, eta_c, ra_c, dec_c))
    cd = M[:2, :2] / 3600.0
    # FITS: CD maps (pixel - CRPIX) -> (xi, eta); xi grows with RA
    sol = LocalSolution(crval=(ra_c % 360.0, dec_c), crpix=(center[0] + 1.0, center[1] + 1.0),
                        cd=cd, n_match=n, rms_px=rms,
                        scale_arcsec=float(np.sqrt(abs(np.linalg.det(cd))) * 3600.0))
    if verbose:
        safe_print(f"  [local solve] solved in {time.time() - t0:.1f}s: RA {sol.crval[0]:.5f} "
                   f"Dec {sol.crval[1]:+.5f}, {sol.scale_arcsec / binning:.3f}\"/px, "
                   f"{n} stars, rms {rms * binning:.2f} px"
                   + (f" (solved on a {binning}x{binning}-binned copy)" if binning > 1 else ""))
    return sol


_WCS_KEYS_TO_CLEAR = ('CDELT1', 'CDELT2', 'CROTA1', 'CROTA2', 'PC1_1', 'PC1_2', 'PC2_1',
                      'PC2_2', 'ORIENTAT', 'A_ORDER', 'B_ORDER', 'AP_ORDER', 'BP_ORDER')


WCS_CHECK_STARS = 50          # brightest image stars checked against the header WCS
WCS_CHECK_MAX_SHIFT_PX = 600.0  # unrefined Origin session solves: 0-48 px off, a comet session 370 px
WCS_CHECK_BIN_PX = 12.0         # shift vote bins; wide enough for a ~1 deg rotation error
WCS_CHECK_MATCH_PX = 16.0       # after the common shift (trailed stars centroid loosely)
WCS_CHECK_DEPTH = 3             # catalogue stars per image star, counted on the image footprint
WCS_CHECK_MIN_COVERAGE = 0.9


def header_wcs_agreement(lum: np.ndarray, header, fetch: bool = False,
                         root: Optional[str] = None) -> Optional[float]:
    """Share of *lum*'s brightest stars that land on an index star once one common shift
    (up to ``WCS_CHECK_MAX_SHIFT_PX``) is applied to where *header*'s WCS puts them; None
    when the index or the image cannot judge.

    Checks a WCS the solver could not refine (``pipeline._settle_stack_wcs``). An unrefined
    Origin session solve mapped onto the stack is a shift (and at most ~1 deg) away from the
    truth: 0.40-1.00 on six real stacks, 0.40 on one with 2:1 trailed stars the solver could
    not match. One for another part of the sky (Stephan's Quintet 2025-10-30, pointed 5.4 deg
    off its info.json solve) gets 0.06: no shift matches more than chance."""
    from astropy.wcs import WCS
    h, w = lum.shape
    try:
        wcs = WCS(header, naxis=2)
        if not wcs.has_celestial:
            return None
        ra0, dec0 = (float(v) for v in wcs.all_pix2world([[(w - 1) / 2.0, (h - 1) / 2.0]], 0)[0])
        scale = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))))   # deg/px
    except Exception as e:
        _log.debug("header WCS check: unusable WCS: %s", e)
        return None
    if not (np.isfinite(ra0) and np.isfinite(dec0) and scale > 0):
        return None
    img = _image_stars(lum)[:WCS_CHECK_STARS, :2]
    if len(img) < MIN_INLIERS:
        return None
    m = WCS_CHECK_MAX_SHIFT_PX
    cat, cov = cone_catalog(ra0 % 360.0, dec0,
                            (0.5 * math.hypot(w, h) + m) * scale * 1.05, fetch=fetch, root=root)
    if cov < WCS_CHECK_MIN_COVERAGE or len(cat) < MIN_INLIERS:
        return None
    try:
        xy = np.asarray(wcs.all_world2pix(cat[:, :2], 0), float)
    except Exception as e:
        _log.debug("header WCS check: projection failed: %s", e)
        return None
    fin = np.all(np.isfinite(xy), axis=1)

    def _within(pad):
        return (fin & (xy[:, 0] >= -pad) & (xy[:, 0] < w + pad)
                & (xy[:, 1] >= -pad) & (xy[:, 1] < h + pad))
    on_img = _within(0.0)
    if on_img.sum() < MIN_INLIERS:
        return None
    # as deep as the image stars, judged on the footprint (brightest first), then every
    # star that bright out to the largest shift
    k = int(min(WCS_CHECK_DEPTH * len(img), on_img.sum()))
    mag_cut = float(cat[on_img, 2][k - 1])
    xy = xy[_within(m) & (cat[:, 2] <= mag_cut)]
    # the common shift: the peak of the catalogue-minus-image offset votes
    dv = (xy[None, :, :] - img[:, None, :]).reshape(-1, 2)
    dv = dv[np.all(np.abs(dv) <= m, axis=1)]
    if len(dv) == 0:
        return 0.0
    b = WCS_CHECK_BIN_PX
    votes, xe, ye = np.histogram2d(dv[:, 0], dv[:, 1], bins=int(2 * m / b), range=[[-m, m], [-m, m]])
    i, j = np.unravel_index(int(votes.argmax()), votes.shape)
    near = dv[(np.abs(dv[:, 0] - 0.5 * (xe[i] + xe[i + 1])) <= b)
              & (np.abs(dv[:, 1] - 0.5 * (ye[j] + ye[j + 1])) <= b)]
    shift = np.median(near, axis=0)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(xy).query(img + shift, distance_upper_bound=WCS_CHECK_MATCH_PX)
    return float(np.isfinite(d).mean())


def solve_header(lum: np.ndarray, header, verbose: bool = False,
                 hint: Optional[SolveHint] = None, fetch: bool = True) -> bool:
    """Solve *lum* and write a TAN WCS into *header*. Returns success."""
    hint = hint or hint_from_header(header, lum.shape)
    if hint is None:
        if verbose:
            safe_print("  [local solve] no position hint (no WCS, RA/DEC or OBJCTRA in the "
                       "header) -- the local solver needs one")
        return False
    sol = solve_local(lum, hint, fetch=fetch, verbose=verbose)
    if sol is None:
        return False
    for k in _WCS_KEYS_TO_CLEAR:
        if k in header:
            del header[k]
    for k, (v, c) in sol.header_cards().items():
        header[k] = (v, c)
    header['PLTSOLVD'] = (True, 'Plate solving successful')
    header['PLTSOLVR'] = ('local', 'Plate solver used (Gaia DR3 index)')
    return True


def solve_raw_frame(data: np.ndarray, header, verbose: bool = False,
                    fetch: bool = True,
                    hint: Optional[SolveHint] = None) -> Optional[Dict[str, tuple]]:
    """Solve one raw sub from its header's pointing (RA/DEC, FOCALLEN, XPIXSZ)
    and return TAN WCS cards for its full-resolution pixel grid, or None.

    For captures without a session solve (Seestar, Dwarf, any camera that writes
    pointing keywords). The sub is 2x2-binned first, so a Bayer mosaic needs no
    debayer and its colour lattice does not reach the star detector; the
    solution is scaled back to native pixels. A scale is required: without one
    the search covers 0.3-30 "/px and a stack is no place to wait for that.
    """
    binned = _bin2_lum(data)
    if binned is None:
        return None
    hint = hint or hint_from_header(header, (2 * binned.shape[0], 2 * binned.shape[1]))
    if hint is None or not hint.scale:
        return None
    hint = SolveHint(hint.ra, hint.dec, search_radius=hint.search_radius,
                     scale=hint.scale * 2.0, scale_tol=hint.scale_tol, source=hint.source)
    sol = solve_local(binned, hint, fetch=fetch, verbose=verbose, binning=2)
    return _native_cards(sol) if sol is not None else None


def _bin2_lum(data: np.ndarray) -> Optional[np.ndarray]:
    """A 2x2-binned luminance of a raw sub (a Bayer mosaic needs no debayer), or None."""
    a = np.asarray(data, dtype=np.float32)
    if a.ndim == 3:
        a = a.mean(axis=0 if a.shape[0] in (1, 3) else 2)
    if a.ndim != 2 or min(a.shape) < 64:
        return None
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    a = a[:h, :w]
    return np.ascontiguousarray(a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def _native_cards(sol: "LocalSolution") -> Dict[str, tuple]:
    """WCS cards of a solve of the 2x2-binned sub, for the native pixel grid."""
    cards = sol.header_cards()
    # binned 1-based c -> native 1-based 2c - 0.5 (binned pixel centre = native 2b + 0.5)
    for k in ('CRPIX1', 'CRPIX2'):
        cards[k] = (2.0 * cards[k][0] - 0.5, cards[k][1])
    for k in ('CD1_1', 'CD1_2', 'CD2_1', 'CD2_2'):
        cards[k] = (cards[k][0] / 2.0, cards[k][1])
    return cards


# Plate-scale search for a sub with a known target but no optics (a DSLR on a telescope
# writes focal length 0): native arcsec/px from a 2,500 mm SCT with small pixels to a
# 200 mm lens, in bands of this ratio.
SCALE_SEARCH_RANGE = (0.5, 8.0)
SCALE_SEARCH_BAND = 1.5
SCALE_SEARCH_LIKELY = 1.8       # "/px searched first in the wide pass (refractor + DSLR)
SCALE_SEARCH_BUDGET_S = 45.0


def solve_raw_frame_scale_search(data: np.ndarray, ra: float, dec: float,
                                 verbose: bool = False, fetch: bool = True,
                                 source: str = '',
                                 budget_s: float = SCALE_SEARCH_BUDGET_S
                                 ) -> Optional[Dict[str, tuple]]:
    """Solve one raw sub whose plate scale is unknown, around a target at (*ra*, *dec*):
    WCS cards for its native grid, or None.

    The scale is searched over ``SCALE_SEARCH_RANGE`` in bands. Every band is tried first
    with the target at the frame centre, as a framed shot puts it (one centre: ~1 s a
    band); only then, while the budget lasts, around it out to a third of the band's
    field, likeliest scales first (20 centres: ~25 s a band). On a Canon EOS 40D
    Rosette sub (2.72 "/px, the nebula 0.13 deg off centre) the first pass solves."""
    import time
    binned = _bin2_lum(data)
    if binned is None:
        return None
    lo, hi = SCALE_SEARCH_RANGE
    bands = []
    s = lo
    while s < hi * 0.999:
        e = min(s * SCALE_SEARCH_BAND, hi)
        bands.append((s, e))
        s = e
    t0 = time.time()
    side = max(binned.shape)
    passes = ((0.0, bands),
              (1.0 / 3.0, sorted(bands, key=lambda b: abs(math.log(math.sqrt(b[0] * b[1])
                                                                  / SCALE_SEARCH_LIKELY)))))
    for radius_frac, order in passes:
        for s, e in order:
            left = budget_s - (time.time() - t0)
            if left <= 1.0:
                return None
            mid = math.sqrt(s * e)                        # native "/px
            fov = 2.0 * mid * side / 3600.0               # deg, binned pixels are 2x
            hint = SolveHint(ra, dec, search_radius=radius_frac * fov, scale=2.0 * mid,
                             scale_tol=(e - s) / (e + s), source=source)
            sol = solve_local(binned, hint, fetch=fetch, verbose=verbose, binning=2,
                              time_budget_s=left)
            if sol is not None:
                return _native_cards(sol)
    return None


def build_index(tiles: Sequence[Tuple[int, int]], root: Optional[str] = None,
                refresh: bool = False, progress=None) -> Tuple[int, int]:
    """Fetch *tiles* into the index. Returns (fetched, failed)."""
    ok = bad = 0
    for k, (b, r) in enumerate(tiles):
        if not refresh and os.path.exists(_tile_path(b, r, root)):
            continue
        if fetch_tile(b, r, root) is None:
            bad += 1
        else:
            ok += 1
        if progress:
            progress(k + 1, len(tiles), ok, bad)
    return ok, bad
