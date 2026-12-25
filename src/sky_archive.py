"""The sky archive: every star of every finished stack, kept in one local database.

``archive add`` measures a stack once (``measure_stack``): where it points (solved again, whatever
its header says), when it was taken, the brightness of its Gaia stars in each colour, and the
detections Gaia's catalogue does not explain. ``archive_search`` compares the nights afterwards
without opening a picture again.

A stack may come from any program: the reading is ``stack_input.load_stack_any`` (OriginStack,
Siril, PixInsight, DeepSkyStacker, the Origin's own ``FinalStackedMaster.tiff``; FITS, TIFF, XISF).
It has to be linear, and it has to say roughly where it points. Nothing is uploaded, and the
observing site is not stored.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

_log = logging.getLogger("originstack")

SCHEMA = 1
MIN_MATCHED = 30                  # Gaia stars a stack needs to be calibrated against the others
MIN_SNR = 5.0
EDGE_FRAC = 0.46                  # |x/W - 0.5| beyond this: corner stars, the widest and least repeatable
SATURATED, EXTENDED, BLENDED, EDGE = 1, 2, 4, 8
NEAR_STAR, ODD_SHAPE, STARLIKE = 0, 1, 2     # detections Gaia's list does not hold

_SIDE_FILES = re.compile(r'(_coverage|_starless|_imagemm|_uncertainty|_confidence|_background|_halo|_noise|'
                         r'_mask|_weight|_detail_check|_comet|_comet_blended|_gas|_hydrogen|_oxygen|_starlight)(_\d+)?$', re.I)
_CALIBRATION = re.compile(r'(dark|flat|bias|offset)', re.I)
_SKIP_DIRS = re.compile(r'(_checkpoint$|^\.|^\$|^__macosx$|^system volume information$)', re.I)


class CannotUse(ValueError):
    """Why a file is not in the archive, in words for the user."""


class TryAgain(CannotUse):
    """It failed for a reason that passes (a catalogue server is down): not remembered."""


# ------------------------------------------------------------------------------- database

def default_path() -> str:
    """``$ORIGINSTACK_ARCHIVE``, else a per-user data file."""
    env = os.environ.get('ORIGINSTACK_ARCHIVE')
    if env:
        return env
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
        return os.path.join(base, 'OriginStack', 'sky_archive.sqlite')
    base = os.environ.get('XDG_DATA_HOME') or os.path.join(os.path.expanduser('~'), '.local', 'share')
    return os.path.join(base, 'originstack', 'sky_archive.sqlite')


def open_archive(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    version = db.execute('PRAGMA user_version').fetchone()[0]
    if version not in (0, SCHEMA):
        db.close()
        raise CannotUse(f"{path} was written by another version of the archive ({version}, this one is {SCHEMA})")
    db.executescript(f'''
        CREATE TABLE IF NOT EXISTS images(
            id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, size INTEGER, mtime REAL,
            problem TEXT, object TEXT, setup TEXT, start_jd REAL, end_jd REAL,
            ra REAL, dec REAL, scale REAL, fwhm REAL, width INTEGER, height INTEGER,
            depth REAL, n_stars INTEGER, wcs TEXT);
        CREATE TABLE IF NOT EXISTS stars(
            image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE, gaia_id INTEGER NOT NULL,
            ra REAL, dec REAL, g REAL, bp REAL, rp REAL, x REAL, y REAL,
            mag_r REAL, mag_g REAL, mag_b REAL, snr REAL, flags INTEGER,
            PRIMARY KEY(image_id, gaia_id)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS extras(
            image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            ra REAL, dec REAL, x REAL, y REAL, mag REAL, snr REAL, grade INTEGER);
        CREATE INDEX IF NOT EXISTS extras_image ON extras(image_id);
        CREATE TABLE IF NOT EXISTS asteroids(
            image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE, found TEXT NOT NULL);
        PRAGMA user_version = {SCHEMA};''')
    db.execute('PRAGMA foreign_keys = ON')
    return db


def is_known(db: sqlite3.Connection, path: str) -> Optional[sqlite3.Row]:
    """The entry of this very file (same size and time), or None when it is new or changed."""
    row = db.execute('SELECT * FROM images WHERE path = ?', (os.path.abspath(path),)).fetchone()
    if row is None:
        return None
    st = os.stat(path)
    return row if row['size'] == st.st_size and abs(row['mtime'] - st.st_mtime) < 2.0 else None


def store(db: sqlite3.Connection, path: str, found: Optional[Dict[str, Any]], problem: Optional[str] = None) -> None:
    """Put one measured stack (or the reason it cannot be used) in, replacing an older entry."""
    path = os.path.abspath(path)
    st = os.stat(path)
    with db:
        db.execute('DELETE FROM images WHERE path = ?', (path,))
        cols = {'path': path, 'size': st.st_size, 'mtime': st.st_mtime, 'problem': problem}
        if found:
            cols.update(found['image'])
        cur = db.execute(f"INSERT INTO images({', '.join(cols)}) VALUES({', '.join('?' * len(cols))})",  # nosec B608
                         tuple(cols.values()))
        if found:
            i = cur.lastrowid
            db.executemany(f"INSERT OR IGNORE INTO stars VALUES({', '.join('?' * 14)})",  # nosec B608
                           [(i, *r) for r in found['stars']])
            db.executemany(f"INSERT INTO extras VALUES({', '.join('?' * 8)})",  # nosec B608
                           [(i, *r) for r in found['extras']])


# ------------------------------------------------------------------------------- finding stacks

def _fits_is_stack(path: str) -> bool:
    """A colour cube, or a header that says several frames went in. A raw Bayer sub is neither."""
    from src import fits_file as fits
    try:
        h = fits.getheader(path)
    except Exception:
        _log.debug("archive: unreadable header: %s", path, exc_info=True)
        return False
    if h.get('RAWSTACK', False):
        return True
    if str(h.get('CREATOR', '')).lower().startswith('originstack'):
        return False                                       # a side file or a finished picture of ours
    if int(h.get('NAXIS', 0) or 0) == 3 and 3 in (h.get('NAXIS1'), h.get('NAXIS3')):
        return True
    for key in ('STACKCNT', 'NFRAMES', 'NCOMBINE', 'NSUBEXP'):
        try:
            if float(h.get(key, 0) or 0) > 1:
                return True
        except (TypeError, ValueError):
            continue
    return False


def looks_like_stack(path: str) -> bool:
    """Whether a file found in a folder is worth measuring (a file named by the user always is)."""
    from src.stack_input import is_stack_file
    name = os.path.basename(path)
    stem = re.sub(r'(\.fits)?\.[^.]+$', '', name)
    if not is_stack_file(path) or _SIDE_FILES.search(stem) or _CALIBRATION.search(stem) or name.startswith('.'):
        return False
    low = name.lower()
    if low.endswith(('.tif', '.tiff')):
        # a TIFF says nothing about itself; the name has to
        return low.startswith('finalstackedmaster') or 'stack' in low or 'autosave' in low
    if low.endswith('.xisf'):
        return low.startswith('masterlight') or 'stack' in low or 'integration' in low
    if re.match(r'light[_\d]', low):
        return False                                       # raw subs, by the thousand: no need to open them
    return _fits_is_stack(path)


def find_stacks(places: Iterable[str], check=None) -> List[str]:
    """The stacks among files and under folders. ``check()`` at every folder (it may raise to stop)."""
    out: List[str] = []
    for place in places:
        if os.path.isfile(place):
            out.append(os.path.abspath(place))
            continue
        if not os.path.isdir(place):
            raise CannotUse(f"no such file or folder: {place}")
        for root, dirs, files in os.walk(place):
            if check:
                check()
            dirs[:] = sorted(d for d in dirs if not _SKIP_DIRS.search(d))
            out += [p for p in (os.path.abspath(os.path.join(root, f)) for f in sorted(files)) if looks_like_stack(p)]
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------------------- when

def _jd(t: datetime) -> float:
    return 2440587.5 + t.timestamp() / 86400.0


_NAME_DATE = re.compile(r'(20\d\d)-?([01]\d)-?([0-3]\d)[_T -]+([0-2]\d)[-:]?([0-5]\d)[-:]?([0-5]\d)')


def observed_span(path: str, header, session_info) -> Tuple[Optional[float], Optional[float]]:
    """(start, end) JD: the header's dates, else the Origin's ``info.json`` beside the file, else
    a date and time in the file's or folder's name (this computer's time zone assumed)."""
    from src.transient_crossmatch import epoch_span_utc
    from src.utils import parse_timestamp
    span = epoch_span_utc(header)
    if span:
        return _jd(span[0]), _jd(span[1])
    if session_info is not None and session_info.date_time:
        t = parse_timestamp(session_info.date_time)
        if t is not None:
            t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
            return _jd(t), _jd(t + timedelta(milliseconds=session_info.total_duration_ms or 0.0))
    for name in (os.path.basename(path), os.path.basename(os.path.dirname(os.path.abspath(path)))):
        m = _NAME_DATE.search(name)
        if m:
            try:
                t = datetime(*(int(v) for v in m.groups())).astimezone()
            except ValueError:
                continue
            return _jd(t), _jd(t)
    return None, None


# ------------------------------------------------------------------------------- measuring

FIELD_PAD_DEG = 0.25               # a field's catalogue reaches this much further: the next night is pointed a little off
_gaia_down = False


def _field_dir() -> str:
    from src.local_solve import star_index_dir
    return os.path.join(star_index_dir(), 'archive_fields')


def field_stars(ra: float, dec: float, radius: float, rows: int):
    """Gaia stars with G, BP and RP within ``radius``, brightest first, at most ``rows``. Kept on this
    computer per field, so the other nights of a target ask nothing. From ESA's server, else from
    VizieR's mirror. None when neither answers."""
    global _gaia_down
    from src import gaia_cache, net_query
    from src.astro_math import Catalog
    from src.local_solve import angular_sep_deg
    from src.photometry import GAIA_FIELD_COLUMNS, GAIA_FIELD_NOT_NULL
    from src.utils import load_arrays, save_arrays
    folder = _field_dir()
    if os.path.isdir(folder):
        for f in sorted(os.listdir(folder)):
            m = re.match(r'(\d+)_([\d.]+)_([-+][\d.]+)_([\d.]+)\.npz$', f)
            if not m or int(m[1]) < rows:
                continue
            if angular_sep_deg(float(m[2]), float(m[3]), ra, dec) + radius <= float(m[4]):
                try:
                    t = Catalog(load_arrays(os.path.join(folder, f)))
                except (OSError, ValueError, KeyError):
                    _log.debug("archive: damaged field catalogue %s", f, exc_info=True)
                    continue
                return t[angular_sep_deg(t['ra'], t['dec'], ra, dec) <= radius][:rows]
    # what earlier runs of this target left behind, before anything is asked of a server
    if gaia_cache.enabled():
        t = gaia_cache.lookup(ra, dec, radius, list(GAIA_FIELD_COLUMNS), rows, list(GAIA_FIELD_NOT_NULL), None)
        if t is not None and len(t) >= 8:
            return t
    big = radius + FIELD_PAD_DEG
    ask = int(rows * (big / radius) ** 2)
    t = None
    if not _gaia_down:
        t = net_query.gaia_cone_search(ra, dec, big, list(GAIA_FIELD_COLUMNS), max_rows=ask,
                                       require_not_null=list(GAIA_FIELD_NOT_NULL))
        _gaia_down = t is None
    if t is None:
        t = net_query.gaia_mirror_cone(ra, dec, big, ask)
    if t is None or len(t) < 8:
        return None
    os.makedirs(folder, exist_ok=True)
    save_arrays(os.path.join(folder, f"{rows}_{ra:.4f}_{dec:+.4f}_{big:.4f}.npz"),
                **{c: np.asarray(t[c], float) for c in GAIA_FIELD_COLUMNS})
    return t[angular_sep_deg(t['ra'], t['dec'], ra, dec) <= radius][:rows]


def _catalogue(ra: float, dec: float, radius: float):
    from src.photometry import GAIA_FIELD_ROWS
    t = field_stars(ra, dec, radius, GAIA_FIELD_ROWS)
    if t is None or len(t) < 8:
        raise TryAgain("no star catalogue: Gaia could not be reached and this field is not stored yet")
    return t


def _solve(lum: np.ndarray, header, position: Optional[Tuple[float, float]]):
    """The stack's own TAN solution, or its header's when that agrees with the stars."""
    from src import local_solve as ls
    hint = ls.hint_from_header(header, lum.shape)
    if hint is None and position is not None:
        hint = ls.SolveHint(position[0], position[1], search_radius=1.5, scale=None, scale_tol=0.0, source='given')
    if hint is None:
        raise CannotUse("it does not say where it points (give --position RA,DEC)")
    sol = ls.solve_local(lum, hint, time_budget_s=45.0)
    if sol is not None:
        return {k: v[0] for k, v in sol.header_cards().items()}
    if hint.source == 'header WCS' and (ls.header_wcs_agreement(lum, header) or 0.0) >= 0.5:
        return {k: header[k] for k in header if re.match(r'(CTYPE|CRVAL|CRPIX|CD|CDELT|CUNIT|PC|A_|B_|AP_|BP_|LONPOLE)',
                                                         str(k))}
    if ls.cone_catalog(hint.ra, hint.dec, hint.search_radius, fetch=False)[1] < 0.99:
        raise TryAgain("the plate solver's star list for this part of the sky could not be downloaded")
    raise CannotUse("its stars could not be matched to the sky (too few, trailed, or pointed elsewhere)")


def _setup(header, scale: float, session_info) -> str:
    """Which telescope and camera, as far as the file tells; shown, not used to compare."""
    who = [str(header.get(k) or '').strip() for k in ('TELESCOP', 'INSTRUME')]
    if not any(who) and session_info is not None:
        who = [str(session_info.telescope or '').strip() or 'Origin']
    return ' / '.join([w for w in who if w] or ['unknown telescope']) + f', {scale:.2f}"/px'


def measure_stack(path: str, position: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    """Everything the archive keeps of one stack. Raises ``CannotUse`` with the reason."""
    from src import fits_file as fits
    from src.field_check import blended_mask, flattened_cores, on_extended_light, stack_depth
    from src.photometry import _match_catalog_to_detections
    from src.photometry_core import _field_centre_and_radius, _pixel_coords, aperture_photometry_batch
    from src.quality import measure_fwhm
    from src.session_info import load_session_info
    from src.stack_input import NotAStackError, load_stack_any
    from src.star_detect import detect_stars_matched_filter

    try:
        rgb, header, _notes = load_stack_any(path)
    except NotAStackError as e:
        raise CannotUse(str(e)) from e
    except (OSError, ValueError, KeyError) as e:
        raise CannotUse(f"it cannot be read ({e})") from e
    H, W = rgb.shape[:2]
    si = load_session_info(os.path.dirname(os.path.abspath(path)))
    start, end = observed_span(path, header, si)
    if start is None:
        raise CannotUse("it does not say when it was taken")
    lum = rgb.mean(axis=2)
    cards = _solve(lum, header, position)
    wcs_header = fits.Header()
    for k, v in cards.items():
        wcs_header[k] = v
    wcs_header['NAXIS1'], wcs_header['NAXIS2'] = W, H
    ra0, dec0, radius, scale = _field_centre_and_radius(wcs_header, rgb.shape)

    src = detect_stars_matched_filter(lum)
    if src is None or len(src) < MIN_MATCHED:
        raise CannotUse(f"only {0 if src is None else len(src)} stars found")
    det = np.column_stack([np.asarray(src['xcentroid'], float), np.asarray(src['ycentroid'], float)])
    fwhm = float(measure_fwhm(lum, src))
    if not 1.0 <= fwhm <= 25.0:
        fwhm = 3.5
    r_ap = max(3.0, 1.6 * fwhm)
    r_in = max(r_ap + 3.0, 2.2 * fwhm)
    r_out = r_in + max(5.0, 2.0 * fwhm)

    cat = _catalogue(ra0, dec0, min(radius, 2.0))
    gxy = _pixel_coords(cat, wcs_header)
    if gxy is None:
        raise CannotUse("its sky coordinates cannot be used")
    G, BP, RP = (np.asarray(cat[c], float) for c in ('phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag'))
    ci, di = _match_catalog_to_detections(gxy, det, max(3.0, 1.0 * fwhm))
    if len(ci) < MIN_MATCHED:
        raise CannotUse(f"only {len(ci)} of its stars match the Gaia catalogue")

    flux, sky, sig, peak, area = aperture_photometry_batch(rgb, det[:, 0], det[:, 1], r_ap, r_in, r_out)
    with np.errstate(invalid='ignore', divide='ignore'):
        inst = np.where(flux > 0, -2.5 * np.log10(np.where(flux > 0, flux, 1.0)), np.nan)
        # sky noise only, three times the white-noise value (stacks have correlated pixels)
        snr = flux[:, 1] / (3.0 * sig[:, 1] * np.sqrt(area))
    # zero points: the median against Gaia's nearest band; the search refines them star by star
    ref = np.column_stack([RP[ci], G[ci], BP[ci]])
    zp = np.nanmedian(ref - inst[di], axis=0)
    if not np.all(np.isfinite(zp)):
        raise CannotUse("its star brightnesses cannot be measured")
    mag = inst + zp

    flags = np.zeros(len(ci), int)
    top = np.nanmax(np.where(np.isfinite(peak), peak, -np.inf), axis=1)
    flags |= SATURATED * flattened_cores(np.where(np.isfinite(top), top, np.nan))[di]
    flags |= EXTENDED * on_extended_light(sky[:, 1], sig[:, 1])[di]
    flags |= BLENDED * blended_mask(gxy[ci], G[ci], gxy, G, r_ap + 0.5 * fwhm)
    # a much brighter star further out: its wings reach in, and more on a night of wide stars
    flags |= BLENDED * blended_mask(gxy[ci], G[ci], gxy, G, r_out + fwhm, flux_ratio=5.0)
    fx, fy = det[:, 0] / W - 0.5, det[:, 1] / H - 0.5
    flags |= EDGE * (np.maximum(np.abs(fx), np.abs(fy)) > EDGE_FRAC)[di]

    good = np.isfinite(mag[di]).all(axis=1) & (snr[di] >= MIN_SNR)
    f = lambda v: None if not np.isfinite(v) else round(float(v), 5)          # noqa: E731
    # float first: Gaia's own server answers in JSON, which is read as float64; the mirror's exact
    # number has to round to the same key
    stars = [(int(float(cat['source_id'][c])), float(cat['ra'][c]), float(cat['dec'][c]), f(G[c]), f(BP[c]), f(RP[c]),
              f(fx[d]), f(fy[d]), f(mag[d, 0]), f(mag[d, 1]), f(mag[d, 2]), f(snr[d]), int(fl))
             for c, d, fl, ok in zip(ci, di, flags, good) if ok]

    # what the catalogue does not explain
    from scipy.spatial import cKDTree

    from src.wcs import WCS
    w = WCS(wcs_header, naxis=2)
    lone = np.setdiff1d(np.arange(len(det)), di)
    halo = np.zeros(len(det), bool)
    for (x, y), g in zip(gxy[G < 12.0], G[G < 12.0]):
        halo |= np.hypot(det[:, 0] - x, det[:, 1] - y) < fwhm * (3.0 + 2.0 * (12.0 - g))
    near = np.isfinite(cKDTree(gxy).query(det, distance_upper_bound=2.0 * fwhm)[0])
    shape = np.column_stack([np.asarray(src['sharpness'], float), np.asarray(src['roundness1'], float)])
    mid = np.median(shape[di], axis=0)
    spread = 1.4826 * np.median(np.abs(shape[di] - mid), axis=0) + 1e-6
    starlike = np.all(np.abs(shape - mid) <= 4.0 * spread, axis=1)
    # all of them: one beside a catalogued star is no candidate, but on another night it says
    # "something is here", which is what keeps an ordinary faint star from looking new
    near |= halo | (np.maximum(np.abs(fx), np.abs(fy)) > EDGE_FRAC)
    grade = np.where(near, NEAR_STAR, np.where(starlike, STARLIKE, ODD_SHAPE))
    keep = [d for d in lone if np.isfinite(snr[d]) and snr[d] > 0 and np.isfinite(mag[d, 1])]
    extras = []
    if keep:
        sky_ra, sky_dec = w.all_pix2world(det[keep, 0], det[keep, 1], 0)
        extras = [(float(a), float(b), f(fx[d]), f(fy[d]), f(mag[d, 1]), f(snr[d]), int(grade[d]))
                  for a, b, d in zip(np.atleast_1d(sky_ra), np.atleast_1d(sky_dec), keep)]
    depth = stack_depth(mag[:, 1], snr)
    name = str(header.get('OBJECT') or (si.object_name if si else '') or '').strip()
    return {'image': {'object': name, 'setup': _setup(header, scale, si), 'start_jd': start, 'end_jd': end,
                      'ra': ra0 % 360.0, 'dec': dec0, 'scale': scale, 'fwhm': fwhm, 'width': W, 'height': H,
                      'depth': depth, 'n_stars': len(stars),
                      'wcs': json.dumps({k: (v if isinstance(v, (str, int)) else float(v)) for k, v in cards.items()})},
            'stars': stars, 'extras': extras}


def measure_or_reason(job: Tuple[str, Optional[Tuple[float, float]], bool]) -> Tuple[Optional[Dict[str, Any]], str, bool]:
    """(measured, reason, remember the reason) for one file; runs in a worker."""
    path, position, offline = job
    if offline:
        from src.net_query import set_offline
        set_offline(True)
    try:
        return measure_stack(path, position), '', True
    except TryAgain as e:
        return None, str(e), False
    except CannotUse as e:
        return None, str(e), True
    except Exception as e:
        _log.debug("archive: %s", path, exc_info=True)
        return None, f"it could not be measured ({type(e).__name__}: {e})", False


def _worker_init() -> None:
    from src.worker_pool import exit_with_parent
    exit_with_parent()


def add_all(db: sqlite3.Connection, paths: List[str], jobs: int = 0, position=None, offline: bool = False,
            tell=None) -> Dict[str, int]:
    """Measure ``paths`` (those not in the archive yet) and store them as they finish.
    ``tell(done, total, path, measured, reason)`` after each; what it raises ends the work, and
    the stacks stored so far stay."""
    todo = [p for p in paths if is_known(db, p) is None]
    count = {'known': len(paths) - len(todo), 'added': 0, 'left_out': 0}
    tasks = [(p, position, offline) for p in todo]
    if jobs <= 0:
        from src.frame_store import _available_mb
        free = _available_mb()[0] or 4000.0
        biggest = max((os.path.getsize(p) for p in todo), default=0) / 1e6
        # float64 copies while detecting: about 20 bytes per sample of a 16-bit file
        jobs = int(max(1, min((os.cpu_count() or 2) // 2, 0.6 * free / max(700.0, 10.0 * biggest))))

    def results():
        if jobs == 1 or len(tasks) < 2:
            for i, t in enumerate(tasks):
                yield i, measure_or_reason(t), None
            return
        from concurrent.futures import ProcessPoolExecutor

        from src.utils import mp_context
        from src.worker_pool import pool_results
        with closing(pool_results(lambda n: ProcessPoolExecutor(n, mp_context=mp_context(), initializer=_worker_init),
                                  measure_or_reason, tasks, min(jobs, len(tasks)))) as it:
            yield from it

    with closing(results()) as finished:                   # tell() may raise to stop: the workers end with it
        for done, (i, res, died) in enumerate(finished, 1):
            found, why, remember = res if res is not None else (None, f"it could not be measured ({died})", False)
            if found or remember:
                store(db, todo[i], found, why or None)
            count['added' if found else 'left_out'] += 1
            if tell:
                tell(done, len(todo), todo[i], found, why)
    return count
