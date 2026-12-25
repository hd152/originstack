"""Reading back what a run measured, for the desktop app's Measurements tab.

The science steps write CSV files beside the stack (``photometry``, ``photometry_timeseries``,
``lightcurve_analysis``, ``moving_objects``, ``double_star``, ``difference_imaging``,
``field_check``). ``find_results`` lists the ones a run wrote, ``load_result`` turns one into a
table and ``load_curves`` reads the light curves. No GUI toolkit here.
"""
from __future__ import annotations

import csv
import logging
import math
import os
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

_log = logging.getLogger("originstack")

# kind -> the end of its file name, in the order the app lists them
SUFFIXES = {
    'lightcurve': '_lightcurve_stats.csv',
    'brightness': '_photometry.csv',
    'movers': '_moving_objects.csv',
    'changes': '_field_check_variables.csv',
    'transients': '_transients.csv',
    'double': '_double_star.csv',
    'doubles': '_double_stars.csv',
    'comet': '_comet_photometry.csv',
}
# kind -> the CSV columns shown, in order. A column the file lacks is left out.
COLUMNS = {
    'lightcurve': ('source_id', 'mean_mag_g', 'rms_g', 'ptp_g', 'chi2red_g', 'variable',
                   'ls_period_h', 'ls_fap', 'n_points'),
    'brightness': ('source_id', 'mag_g', 'magerr_g', 'mag_r', 'mag_b', 'gaia_g', 'snr_g',
                   'saturated'),
    'movers': ('track', 'speed_px_per_min', 'direction_deg', 'mean_snr', 'n_frames'),
    'changes': ('id', 'kind', 'catalogue_g', 'measured_g', 'delta_mag', 'significance', 'vsx'),
    'transients': ('kind', 'significance_sigma', 'catalog_name', 'catalog_match', 'gaia_g',
                   'real_probability', 'ra_deg', 'dec_deg'),
    'double': ('frame', 'sep_arcsec', 'pa_deg', 'delta_mag'),
    'doubles': ('wds', 'discoverer', 'components', 'status', 'sep_arcsec', 'sep_err_arcsec', 'pa_deg',
                'pa_err_deg', 'delta_mag', 'gaia_sep_arcsec', 'gaia_pa_deg', 'wds_last_year'),
    'comet': ('span', 'date_obs', 'mag_10', 'mag_30', 'mag_60', 'mag_err', 'mag_dist_corr', 'g_minus_r',
              'b_minus_g', 'afrho_cm', 'n_frames', 'ra_deg', 'dec_deg'),
}
# Text even where every value looks like a number: a Gaia id does not fit a float.
_TEXT = {'source_id', 'id', 'kind', 'vsx', 'catalog_name', 'catalog_match', 'frame', 'wds',
         'discoverer', 'components', 'status', 'span', 'date_obs'}
_FLAGS = {'variable', 'saturated'}
_XY = (('x', 'y'), ('x_mid', 'y_mid'), ('x1', 'y1'))


class Result(NamedTuple):
    """One measurement: ``rows`` hold str, float (NaN: no value) or bool, one per column."""
    kind: str
    path: str
    columns: Tuple[str, ...]
    rows: List[tuple]
    xy: List[Optional[Tuple[float, float]]]      # where each row is on the stack, in its pixels
    target: Optional[int]                        # the row of the user's own star


class Curves(NamedTuple):
    """Light curves: ``mag``/``err`` hold (n_frames, n_stars) arrays per series."""
    ids: List[str]
    mjd: np.ndarray
    mag: Dict[str, np.ndarray]                   # 'g', 'r', 'b' and, when detrended, 'g_tfa' ...
    err: Dict[str, np.ndarray]


def _num(text: Any) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def _read(path: str) -> List[Dict[str, str]]:
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def find_results(output: str, since: float = 0.0) -> Dict[str, Dict[str, str]]:
    """``{stack stem: {kind: csv path}}`` for the stack ``output`` and any per-session or
    per-filter stacks named after it. ``since`` (a file time) leaves out files of an earlier
    run under the same name."""
    stem = os.path.splitext(os.path.abspath(output))[0]
    folder, base = os.path.split(stem)
    found: Dict[str, Dict[str, str]] = {}
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return found
    for name in names:
        for kind, suffix in SUFFIXES.items():
            if not name.endswith(suffix):
                continue
            own = name[:-len(suffix)]
            path = os.path.join(folder, name)
            # the stack itself, or <stem>_<session>: "M8" must not pick up "M81"
            if (own == base or own.startswith(base + '_')) and os.path.getmtime(path) >= since:
                found.setdefault(os.path.join(folder, own), {})[kind] = path
    return dict(sorted(found.items(), key=lambda kv: (kv[0] != stem, kv[0])))


def load_result(kind: str, path: str) -> Result:
    """Read one measurement table, the rows worth a look first."""
    raw = _read(path)
    if kind == 'lightcurve':
        extra = path[:-len(SUFFIXES[kind])] + '_lightcurve_analysis.csv'
        if os.path.exists(extra) and os.path.getmtime(extra) >= os.path.getmtime(path) - 1:
            periods = {r.get('source_id'): r for r in _read(extra)}
            for r in raw:
                p = periods.get(r.get('source_id'), {})
                r.update({k: p.get(k, '') for k in ('ls_period_h', 'ls_fap')})
        raw.sort(key=lambda r: (r.get('is_target') != '1', r.get('variable') != '1',
                                -(_num(r.get('chi2red_g')) if r.get('chi2red_g') else 0.0)))
    elif kind == 'brightness':
        raw.sort(key=lambda r: _num(r.get('gaia_g')) if r.get('gaia_g') else math.inf)
    have = set().union(*(r.keys() for r in raw)) if raw else set(COLUMNS[kind])
    columns = tuple(c for c in COLUMNS[kind] if c in have)

    def cell(col: str, text: Optional[str]):
        if col in _TEXT:
            return text or ''
        if col in _FLAGS:
            return str(text).strip().lower() in ('1', '1.0', 'true')
        return _num(text)

    xy: List[Optional[Tuple[float, float]]] = []
    for r in raw:
        pair = next(((_num(r[a]), _num(r[b])) for a, b in _XY if a in r and b in r), None)
        xy.append(pair if pair is not None and all(map(math.isfinite, pair)) else None)
    target = next((i for i, r in enumerate(raw) if r.get('is_target') == '1'), None)
    return Result(kind, path, columns, [tuple(cell(c, r.get(c)) for c in columns) for r in raw],
                  xy, target)


def curves_path(stats_path: str) -> str:
    return stats_path[:-len(SUFFIXES['lightcurve'])] + '_lightcurves.csv'


def load_curves(path: str) -> Curves:
    """Read ``<output>_lightcurves.csv`` (one row per frame and star)."""
    with open(path, newline='', encoding='utf-8') as fh:
        reader = csv.reader(fh)
        head = next(reader)
        col = {n: i for i, n in enumerate(head)}
        series = [n[4:] for n in head if n.startswith('mag_')]
        want = [col['mag_' + s] for s in series]
        errs = [col['magerr_' + s[0]] for s in series]
        ids: Dict[str, int] = {}
        frames: Dict[str, int] = {}
        mjd: List[float] = []
        where: List[Tuple[int, int]] = []
        values: List[List[float]] = []
        i_frame, i_star, i_mjd = col['frame'], col['source_id'], col['mjd']
        for row in reader:
            f = frames.setdefault(row[i_frame], len(frames))
            if f == len(mjd):
                mjd.append(_num(row[i_mjd]))
            where.append((f, ids.setdefault(row[i_star], len(ids))))
            values.append([float(row[i]) if row[i] else math.nan for i in (*want, *errs)])
    grid = np.full((len(frames), len(ids), 2 * len(series)), np.nan)
    if where:
        at = np.array(where)
        grid[at[:, 0], at[:, 1]] = np.array(values)
    n = len(series)
    return Curves(list(ids), np.array(mjd), {s: grid[:, :, k] for k, s in enumerate(series)},
                  {s: grid[:, :, n + k] for k, s in enumerate(series)})


def stack_size(stem: str) -> Optional[Tuple[int, int]]:
    """(width, height) of the stack the measurements were made on."""
    from src import fits_file as fits
    for ext in ('.fits', '.fit'):
        try:
            with fits.open(stem + ext) as hdul:
                h = hdul[0].header
                return int(h['NAXIS1']), int(h['NAXIS2'])
        except Exception as exc:
            _log.debug("measurements: no size from %s: %s", stem + ext, exc)
    return None


def load_all(output: str, since: float = 0.0) -> List[Dict[str, Any]]:
    """Everything the run measured: one entry per stack, ``{'stem', 'size', 'results'}``. A file
    that cannot be read is left out."""
    out = []
    for stem, files in find_results(output, since).items():
        results = []
        for kind in SUFFIXES:
            if kind not in files:
                continue
            try:
                results.append(load_result(kind, files[kind]))
            except Exception as exc:
                _log.debug("measurements: could not read %s: %s", files[kind], exc)
        if results:
            out.append({'stem': stem, 'size': stack_size(stem), 'results': results})
    return out
