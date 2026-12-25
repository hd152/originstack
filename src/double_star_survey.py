"""Every catalogued double star in the field (``--double-star all``).

``--double-star auto`` measures one pair. A wide field holds many: this looks up the pairs of the
Washington Double Star Catalog (WDS) that lie on the stack and measures each one that the
picture can split, with the fit of ``src/double_star.py``. Many WDS pairs have not been measured
for decades, so the catalogue's last year is written beside each result.

  1. ``load_catalogue``: the WDS summary file, downloaded once from the US Naval Observatory and
     kept as a small table (nothing about the field is sent).
  2. ``identify``: both stars of a pair are looked up in Gaia DR3, moved to tonight's date with
     their proper motions. WDS positions of old pairs are too rough to say which star is meant.
  3. ``run_survey``: the frames are averaged in up to ``N_IMAGES`` groups in time order and every
     pair is fitted on each, so the error comes from independent images.

Statistics alone understate the error: what is left of the optics' distortion, and the shape of
the star images, shift a pair by the same amount in every image. Ordinary neighbouring stars that
Gaia has measured (``control_pairs``) are therefore fitted on the same stack, and the scatter of
their differences from Gaia is added to the error of every pair.

Gaia's own separation and angle are written beside each measurement. They are a check, never an
input: the fit starts from Gaia's places but is free to move.
"""
from __future__ import annotations

import csv
import logging
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.astro_math import separation_and_angle
from src.double_star import _max_sep, besselian_epoch, fit_pair, luminance, sky_measure, summarize

_log = logging.getLogger("originstack")

N_IMAGES = 15               # groups of frames the pairs are fitted on
MIN_IMAGES = 3              # a pair fitted on fewer has no usable error
MIN_SEP_FWHM = 2.0          # closer pairs came out 0.3-0.45" off on M37, wider ones ~0.1"
MIN_SNR = 10.0              # the fainter star's peak on the stack over the sky noise
FAINTEST_G = 17.0
MAX_SEP_ARCSEC = 120.0      # wider pairs are easy; past this few belong together
NEAR_FWHM = 4.0             # the fit's pixels: this close to one of the two stars
MAX_PAIRS = 200             # brightest companions first; bounds the time spent fitting
GAIA_ROWS = 20000
PRIMARY_ARCSEC = 4.0        # WDS position against Gaia's
OLD_YEARS = 10              # "not measured for": what the summary points out
N_CONTROLS = 60
MIN_CONTROLS = 8
DEFAULT_SYSTEMATIC = 0.15   # arcsec per axis, without enough control pairs
CATALOGUE_MAX_AGE_DAYS = 180
_MIN_CATALOGUE_ROWS = 100000

FIELDS = ['wds', 'discoverer', 'components', 'status', 'ra_deg', 'dec_deg', 'epoch', 'pa_deg',
          'pa_err_deg', 'sep_arcsec', 'sep_err_arcsec', 'delta_mag', 'delta_mag_err', 'n_images',
          'gaia_pa_deg', 'gaia_sep_arcsec', 'gaia_delta_mag', 'wds_last_year', 'wds_n_obs',
          'wds_pa_deg', 'wds_sep_arcsec', 'wds_mag1', 'wds_mag2', 'x1', 'y1', 'x2', 'y2']

_PRECISE = re.compile(r'(\d\d)(\d\d)(\d\d(?:\.\d*)?)([+-])(\d\d)(\d\d)(\d\d(?:\.\d*)?)')


# ---------------------------------------------------------------------------
# The catalogue
# ---------------------------------------------------------------------------

def _num(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float('nan')


def parse_wds(text: str) -> Dict[str, np.ndarray]:
    """The WDS summary format (fixed columns) as arrays; missing numbers are NaN (the catalogue
    writes -1 or a dot). ``pmra``/``pmdec``: the primary's proper motion in mas/yr."""
    cols: Dict[str, list] = {k: [] for k in ('wds', 'disc', 'comp', 'last', 'nobs', 'pa', 'sep',
                                             'm1', 'm2', 'pmra', 'pmdec', 'ra', 'dec')}
    for line in text.splitlines():
        if not re.match(r'\d{5}[+-]\d{4}', line):
            continue
        s = line.ljust(131)
        m = _PRECISE.match(s[112:130].strip())
        if m:
            h, mi, sec, sg, d, dm, ds = m.groups()
            ra = 15.0 * (int(h) + int(mi) / 60.0 + float(sec) / 3600.0)
            dec = (int(d) + int(dm) / 60.0 + float(ds) / 3600.0) * (-1 if sg == '-' else 1)
        else:
            continue                      # known to a few arcminutes only: cannot be identified
        pa, sep = _num(s[42:45]), _num(s[52:57])
        for k, v in (('wds', s[0:10]), ('disc', s[10:17].strip()), ('comp', s[17:22].strip()),
                     ('last', _num(s[28:32])), ('nobs', _num(s[33:37])),
                     ('pa', pa if pa >= 0 else float('nan')),
                     ('sep', sep if sep > 0 else float('nan')),
                     ('m1', _num(s[58:63])), ('m2', _num(s[64:69])),
                     ('pmra', _num(s[80:84])), ('pmdec', _num(s[84:88])),
                     ('ra', ra), ('dec', dec)):
            cols[k].append(v)
    return {k: np.array(v, dtype=str if k in ('wds', 'disc', 'comp') else np.float64)
            for k, v in cols.items()}


def cache_path() -> str:
    from src.local_solve import star_index_dir
    return os.path.join(star_index_dir(), 'wds', 'wds_summary.npz')


def _read_cache(path: str) -> Optional[Dict[str, np.ndarray]]:
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except Exception:
        _log.debug("WDS cache %s not readable", path, exc_info=True)
        return None


def load_catalogue() -> Optional[Dict[str, np.ndarray]]:
    """The WDS table: from the cache while it is under ``CATALOGUE_MAX_AGE_DAYS`` old, else
    downloaded; an old copy is used when the download fails. None without either."""
    from src import net_query
    from src.utils import safe_print
    path = cache_path()
    have = os.path.exists(path)
    if have and time.time() - os.path.getmtime(path) < CATALOGUE_MAX_AGE_DAYS * 86400:
        cat = _read_cache(path)
        if cat is not None:
            return cat
    try:
        if not net_query.is_offline():
            safe_print("    downloading the Washington Double Star Catalog (20 MB, kept for later runs)")
        cat = parse_wds(net_query.fetch_wds_summary())
        if len(cat['ra']) < _MIN_CATALOGUE_ROWS:
            raise ValueError(f"only {len(cat['ra'])} pairs in the downloaded catalogue")
    except Exception as exc:
        _log.debug("WDS download failed: %s", exc)
        return _read_cache(path) if have else None
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.npz"
        np.savez_compressed(tmp, **cat)
        os.replace(tmp, path)
    except OSError as exc:
        _log.debug("WDS cache not written: %s", exc)
    return cat


# ---------------------------------------------------------------------------
# Which stars
# ---------------------------------------------------------------------------

def _tangent(ra, dec, ra0: float, dec0: float) -> Tuple[np.ndarray, np.ndarray]:
    """East and north offsets (arcsec) from (ra0, dec0), for small distances."""
    dra = (np.asarray(ra, float) - ra0 + 180.0) % 360.0 - 180.0
    return (dra * math.cos(math.radians(dec0)) * 3600.0,
            (np.asarray(dec, float) - dec0) * 3600.0)


def identify(pair: Dict[str, float], ra, dec, g, epoch: float) -> Optional[Tuple[int, int]]:
    """Indices of the pair's two stars among Gaia stars placed at ``epoch``, or None. The primary
    is the brightest within ``PRIMARY_ARCSEC`` of the catalogue position (moved with its proper
    motion); the companion lies where the last measurement puts it from there, to 4% of the
    separation (at least 1.5"), and is the best match in brightness when several do."""
    dt = epoch - 2000.0
    pmra, pmdec = (float(np.nan_to_num(pair[k])) for k in ('pmra', 'pmdec'))
    dec0 = pair['dec'] + pmdec * dt / 3.6e6
    ra0 = pair['ra'] + pmra * dt / 3.6e6 / max(math.cos(math.radians(dec0)), 1e-6)
    near = np.flatnonzero(np.abs(np.asarray(dec) - dec0) * 3600.0 < pair['sep'] * 1.1 + 10.0)
    x, y = _tangent(ra[near], dec[near], ra0, dec0)
    d1 = np.hypot(x, y)
    if not (d1 < PRIMARY_ARCSEC).any():
        return None
    i = int(np.argmin(np.where(d1 < PRIMARY_ARCSEC, g[near], np.inf)))
    t = math.radians(pair['pa'])
    d2 = np.hypot(x - x[i] - pair['sep'] * math.sin(t), y - y[i] - pair['sep'] * math.cos(t))
    d2[i] = np.inf
    cand = np.flatnonzero(d2 < max(1.5, 0.04 * pair['sep']))
    if len(cand) == 0:
        return None
    m2 = pair['m2'] if math.isfinite(pair['m2']) else float(np.min(g[near][cand]))
    j = int(cand[np.argmin(np.abs(g[near][cand] - m2) + d2[cand])])
    return int(near[i]), int(near[j])


def _others(i: int, j: int, xy: np.ndarray, g: np.ndarray, tree, fwhm: float
            ) -> Tuple[List[Tuple[float, float, float]], bool]:
    """Discs to leave out of the pair's fit for other stars, and whether one of them is too close
    to a member (under 2 star widths, and not 3 mag fainter than the companion) to be left out."""
    mid = (xy[i] + xy[j]) / 2.0
    reach = float(np.hypot(*(xy[i] - xy[j]))) / 2.0 + 5.0 * fwhm
    discs, blend = [], False
    faint = max(g[i], g[j])
    for k in tree.query_ball_point(mid, reach):
        if k in (i, j) or not g[k] < faint + 3.0:
            continue
        d = min(float(np.hypot(*(xy[k] - xy[i]))), float(np.hypot(*(xy[k] - xy[j]))))
        if d < 2.0 * fwhm:
            blend = True
        else:
            discs.append((float(xy[k][0]), float(xy[k][1]), min(1.5 * fwhm, d - 0.5 * fwhm)))
    return discs, blend


def control_pairs(xy: np.ndarray, g: np.ndarray, usable: np.ndarray, tree, fwhm: float,
                  max_sep_px: float, skip: Sequence[Tuple[int, int]] = ()) -> List[Tuple[int, int]]:
    """Neighbouring Gaia stars, as far apart and as unequal as the pairs that are measured, with no
    third star in the way: brightest companions first, no star used twice."""
    taken = {k for p in skip for k in p}
    idx = np.flatnonzero(usable)
    order = idx[np.argsort(g[idx], kind='stable')]
    out: List[Tuple[int, int]] = []
    for j in order:                       # j: the companion, i: a brighter neighbour
        if len(out) >= N_CONTROLS:
            break
        if j in taken:
            continue
        for i in tree.query_ball_point(xy[j], max_sep_px):
            if (i == j or i in taken or not usable[i] or not g[i] <= g[j] or g[j] - g[i] > 4.0
                    or np.hypot(*(xy[i] - xy[j])) < MIN_SEP_FWHM * fwhm
                    or _others(i, j, xy, g, tree, fwhm)[1]):
                continue
            out.append((int(i), int(j)))
            taken.update((int(i), int(j)))
            break
    return out


def _against_gaia(fit, wcs, ra, dec, i: int, j: int) -> Tuple[float, float]:
    """(along, across) the pair: measured minus Gaia, arcsec."""
    pa, sep, _ = sky_measure(fit, wcs)
    gsep, gpa = separation_and_angle(ra[i], dec[i], ra[j], dec[j])
    gsep *= 3600.0
    t = math.radians(pa - gpa)
    return sep * math.cos(t) - gsep, sep * math.sin(t)


def _spread(v: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def _group_images(final_indices, mem_rgb, shifts, transforms, displacement_fields, crop, order,
                  args):
    """Mean luminance of each group of frames, on the stack's grid, one at a time."""
    from src.models import check_cancel
    from src.registration import apply_transform
    from src.ui_events import get_ui_events
    groups = np.array_split(order, min(N_IMAGES, len(order)))
    ui, done = get_ui_events(), 0
    for grp in groups:
        acc = None
        for j in grp:
            check_cancel(getattr(args, '_cancel_event', None), "cancelled during double stars")
            lf = None
            if displacement_fields is not None and j < len(displacement_fields):
                lf = displacement_fields[j]
            img = luminance(apply_transform(
                np.asarray(mem_rgb[final_indices[j]], dtype=np.float32), shift=shifts[j],
                transform=transforms[j], local_field=lf, crop=crop))
            acc = img.astype(np.float32, copy=True) if acc is None else np.add(acc, img, out=acc)
            done += 1
            ui.progress('Double stars', done, len(order))
        yield acc / np.float32(len(grp))


def _gaia(ra0: float, dec0: float, radius: float, epoch: float):
    """(ra, dec at ``epoch``, G) of the field's Gaia stars down to ``FAINTEST_G`` + 3, or None."""
    from src.net_query import gaia_cone_search
    t = gaia_cone_search(ra0, dec0, min(radius, 2.0),
                         ["source_id", "ra", "dec", "phot_g_mean_mag", "pmra", "pmdec"],
                         max_rows=GAIA_ROWS, require_not_null=["phot_g_mean_mag"])
    if t is None or len(t) < 8:
        return None
    ra, dec, g, pmra, pmdec = (np.asarray(t[c], float) for c in
                               ('ra', 'dec', 'phot_g_mean_mag', 'pmra', 'pmdec'))
    dt = epoch - 2016.0
    return (ra + np.nan_to_num(pmra) * dt / 3.6e6 / np.maximum(np.cos(np.radians(dec)), 1e-6),
            dec + np.nan_to_num(pmdec) * dt / 3.6e6, g)


def star_width(lum: np.ndarray, x: np.ndarray, y: np.ndarray, peak: np.ndarray) -> Optional[float]:
    """Full width at half maximum (pixels) of the brightest of these stars: the size of the area
    above half the peak. ``quality.measure_fwhm`` follows the wings on a stack and came out 1.4 to
    2.1 times wider, which would leave out half of the pairs as too close. None with under 8 stars."""
    h, w = lum.shape
    half = 15
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    out = []
    for i in np.argsort(-peak, kind='stable')[:300]:
        xi, yi = int(round(float(x[i]))), int(round(float(y[i])))
        if xi < half or yi < half or xi >= w - half or yi >= h - half:
            continue
        cut = lum[yi - half:yi + half + 1, xi - half:xi + half + 1]
        d = np.hypot(xx - (x[i] - xi), yy - (y[i] - yi))
        sky = float(np.median(cut[d > 11]))
        top = float(cut[d <= 1.5].max()) - sky
        if top > 0:
            out.append(2.0 * math.sqrt(((cut - sky > top / 2.0) & (d < 9)).sum() / math.pi))
    return float(np.median(out)) if len(out) >= 8 else None


def run_survey(final, final_indices, mem_rgb, shifts, transforms, displacement_fields, crop,
               stacked_linear, session_info, args, output_path) -> Optional[Dict[str, Any]]:
    """Measure the field's WDS pairs; write ``<output>_double_stars.csv``. None when it can't run."""
    from scipy.spatial import cKDTree

    from src.field_check import flattened_cores
    from src.photometry_core import _field_centre_and_radius
    from src.photometry_timeseries import _cropped_session_wcs_header, _frame_time_iso
    from src.quality import measure_fwhm
    from src.star_detect import detect_stars_matched_filter
    from src.utils import safe_print
    from src.wcs import WCS

    def skip(why: str) -> None:
        safe_print(f"    --double-star all skipped: {why}")

    top, bottom, left, right = crop
    header = _cropped_session_wcs_header(session_info, stacked_linear.shape, left, top,
                                         stack_wcs=getattr(args, "_stack_wcs", None))
    centre = _field_centre_and_radius(header, stacked_linear.shape) if header is not None else None
    if centre is None:
        return skip("the stack has no WCS (it needs the session's pointing or the local Gaia solver)")
    ra0, dec0, radius, scale = centre
    wcs = WCS(header).celestial
    isos = [_frame_time_iso(f, session_info, final_indices[j], len(mem_rgb))
            for j, f in enumerate(final)]
    epoch = besselian_epoch(isos)
    if not math.isfinite(epoch):
        return skip("the frames have no time, so the stars' motion since the catalogue is unknown")
    cat = load_catalogue()
    if cat is None:
        return skip("the Washington Double Star Catalog could not be downloaded")
    gaia = _gaia(ra0, dec0, radius, epoch)
    if gaia is None:
        return skip("Gaia could not be asked for the field's stars")
    ra, dec, g = gaia
    H, W = stacked_linear.shape[:2]
    lum = luminance(stacked_linear)
    src = detect_stars_matched_filter(lum)
    fwhm = float(measure_fwhm(lum, src)) if src is not None and len(src) >= 8 else 0.0
    if not 1.0 <= fwhm <= 25.0:
        return skip("too few stars to measure their width")
    x, y = (np.asarray(v, float) for v in wcs.all_world2pix(ra, dec, 0))
    edge = 4.0 * fwhm + 2.0
    inside = (x >= edge) & (x < W - 1 - edge) & (y >= edge) & (y < H - 1 - edge)
    ra, dec, g, x, y = (v[inside] for v in (ra, dec, g, x, y))
    xy = np.column_stack([x, y])
    if len(xy) < 8:
        return skip("too few Gaia stars on the stack")
    tree = cKDTree(xy)

    # each star's peak above the sky around it, for its SNR and for the clipping level
    sky = float(np.median(lum))
    noise = 1.4826 * float(np.median(np.abs(lum - sky))) + 1e-9
    r = max(1, int(round(0.5 * fwhm)))
    xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
    o = np.arange(-r, r + 1)
    peak = lum[yi[:, None, None] + o[None, :, None], xi[:, None, None] + o[None, None, :]].max((1, 2)) - sky
    clipped = flattened_cores(peak)
    good = ~clipped & (peak >= 5.0 * MIN_SNR * noise)
    fwhm = star_width(lum, x[good], y[good], peak[good]) or fwhm
    max_sep = _max_sep(args, MAX_SEP_ARCSEC)

    cx, cy = _tangent(cat['ra'], cat['dec'], ra0, dec0)
    near = np.flatnonzero((np.hypot(cx, cy) < radius * 3600.0) & (cat['sep'] <= max_sep))
    rows: List[Dict[str, Any]] = []
    todo: List[Tuple[Dict[str, Any], int, int, list]] = []
    n_close = 0
    if len(near):
        px, py = (np.asarray(v, float) for v in wcs.all_world2pix(cat['ra'][near], cat['dec'][near], 0))
        on = (px >= edge) & (px < W - 1 - edge) & (py >= edge) & (py < H - 1 - edge)
        near, px, py = near[on], px[on], py[on]
    seen = set()
    for n, k in enumerate(near):
        p = {c: (str(cat[c][k]) if c in ('wds', 'disc', 'comp') else float(cat[c][k])) for c in cat}
        if p['sep'] < MIN_SEP_FWHM * fwhm * scale:
            n_close += 1
            continue
        row: Dict[str, Any] = {
            'wds': p['wds'], 'discoverer': p['disc'], 'components': p['comp'], 'status': '',
            'ra_deg': p['ra'], 'dec_deg': p['dec'], 'epoch': epoch, 'wds_last_year': p['last'],
            'wds_n_obs': p['nobs'], 'wds_pa_deg': p['pa'], 'wds_sep_arcsec': p['sep'],
            'wds_mag1': p['m1'], 'wds_mag2': p['m2'], 'x1': float(px[n]), 'y1': float(py[n])}
        rows.append(row)
        ij = identify(p, ra, dec, g, epoch) if math.isfinite(p['pa']) else None
        if ij is None:
            row['status'] = 'not found in Gaia'
            continue
        i, j = ij
        gsep, gpa = separation_and_angle(ra[i], dec[i], ra[j], dec[j])
        row.update(ra_deg=float(ra[i]), dec_deg=float(dec[i]), gaia_pa_deg=gpa,
                   gaia_sep_arcsec=gsep * 3600.0, gaia_delta_mag=float(g[j] - g[i]),
                   x1=float(x[i]), y1=float(y[i]), x2=float(x[j]), y2=float(y[j]))
        discs, blend = _others(i, j, xy, g, tree, fwhm)
        if ij in seen:
            row['status'] = 'same stars as another entry'
        elif clipped[i] or clipped[j]:
            row['status'] = 'overexposed'
        elif max(g[i], g[j]) > FAINTEST_G or min(peak[i], peak[j]) < MIN_SNR * noise:
            row['status'] = 'too faint'
        elif blend:
            row['status'] = 'blended with a third star'
        elif len(todo) >= MAX_PAIRS:
            row['status'] = 'left out (too many pairs)'
        else:
            todo.append((row, i, j, discs))
        seen.add(ij)

    # what the fit gets wrong on ordinary neighbours in this same picture
    usable = ~clipped & (g <= FAINTEST_G) & (peak >= MIN_SNR * noise)
    diffs = []
    if todo:
        for i, j in control_pairs(xy, g, usable, tree, fwhm, min(max_sep, 40.0) / scale,
                                  skip=[(i, j) for _, i, j, _ in todo]):
            f = fit_pair(lum, tuple(xy[i]), tuple(xy[j]), fwhm0=fwhm, keep_order=True,
                         exclude=_others(i, j, xy, g, tree, fwhm)[0], near_px=NEAR_FWHM * fwhm)
            if f.ok:
                diffs.append(_against_gaia(f, wcs, ra, dec, i, j))
    d = np.array(diffs, float).reshape(-1, 2)
    measured_sys = len(d) >= MIN_CONTROLS
    # per axis, a steady offset counted in: it is an error of every pair alike
    sys_axis = (math.sqrt(sum(_spread(d[:, a]) ** 2 + float(np.median(d[:, a])) ** 2
                              for a in (0, 1)) / 2.0) if measured_sys else DEFAULT_SYSTEMATIC)

    got: List[List[Tuple[float, float, float]]] = [[] for _ in todo]
    if todo:
        # by time; ISO strings without offsets sort by date
        order = sorted(range(len(final)), key=lambda q: isos[q] or '')
        for img in _group_images(final_indices, mem_rgb, shifts, transforms, displacement_fields,
                                 (top, bottom, left, right), np.asarray(order), args):
            for q, (_row, i, j, discs) in enumerate(todo):
                f = fit_pair(img, tuple(xy[i]), tuple(xy[j]), fwhm0=fwhm, keep_order=True,
                             exclude=discs, near_px=NEAR_FWHM * fwhm)
                if f.ok and max(math.hypot(f.x1 - x[i], f.y1 - y[i]),
                                math.hypot(f.x2 - x[j], f.y2 - y[j])) < fwhm:
                    got[q].append(sky_measure(f, wcs))
    for (row, _i, _j, _d), v in zip(todo, got):
        if len(v) < MIN_IMAGES:
            row['status'] = 'no steady fit'
            continue
        s = summarize(*zip(*v))
        row.update(status='measured', pa_deg=s['pa'], sep_arcsec=s['sep'], delta_mag=s['dm'],
                   delta_mag_err=s['dm_err'], n_images=s['sep_n'],
                   sep_err_arcsec=math.hypot(s['sep_err'], sys_axis),
                   pa_err_deg=math.hypot(s['pa_err'], math.degrees(sys_axis / s['sep'])))
    rows.sort(key=lambda q: (q['status'] != 'measured', float(np.nan_to_num(q['wds_last_year'], nan=9999.0)),
                             q['wds'], q['components']))

    path = os.path.splitext(output_path)[0] + '_double_stars.csv'
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for q in rows:
            w.writerow({k: ('' if isinstance(v, float) and not math.isfinite(v) else
                            round(v, 6 if k in ('ra_deg', 'dec_deg') else 4)
                            if isinstance(v, float) else v) for k, v in q.items()})
    return {'csv': path, 'rows': rows, 'n_close': n_close, 'epoch': epoch, 'fwhm_px': fwhm,
            'scale_arcsec': scale, 'systematic_arcsec': sys_axis, 'n_controls': len(d),
            'measured_systematic': measured_sys}


def format_summary(s: Dict[str, Any]) -> str:
    rows = s['rows']
    done = [r for r in rows if r['status'] == 'measured']
    lines = [f"  Double stars in the Washington catalogue on this stack: {len(rows) + s['n_close']} "
             f"({s['n_close']} too close for stars {s['fwhm_px'] * s['scale_arcsec']:.1f} arcsec wide), "
             f"{len(done)} measured, epoch B{s['epoch']:.3f}"]
    if done:
        lines.append(
            f"    accuracy here: {s['systematic_arcsec']:.2f} arcsec per axis, "
            + (f"from {s['n_controls']} ordinary neighbouring stars against Gaia"
               if s['measured_systematic'] else "assumed (too few neighbouring stars to measure it)"))
        lines.append("    WDS         name         angle (deg)      separation (arcsec)  last measured")
    for r in done[:12]:
        last = f"{r['wds_last_year']:.0f}" if math.isfinite(r['wds_last_year']) else '?'
        old = ' *' if math.isfinite(r['wds_last_year']) and s['epoch'] - r['wds_last_year'] >= OLD_YEARS else ''
        name = f"{r['discoverer']} {r['components']}".strip()
        lines.append(f"    {r['wds']:<11} {name:<12} {r['pa_deg']:6.1f} +/- {r['pa_err_deg']:<5.1f} "
                     f"{r['sep_arcsec']:8.2f} +/- {r['sep_err_arcsec']:<5.2f}    {last}{old}")
    if len(done) > 12:
        lines.append(f"    ... and {len(done) - 12} more")
    n_old = sum(1 for r in done if s['epoch'] - r['wds_last_year'] >= OLD_YEARS)
    if n_old:
        lines.append(f"    * {n_old} not measured for {OLD_YEARS} years or more, going by the catalogue")
    why: Dict[str, int] = {}
    for r in rows:
        if r['status'] != 'measured':
            why[r['status']] = why.get(r['status'], 0) + 1
    if why:
        lines.append("    not measured: " + ', '.join(f"{n} {k}" for k, n in sorted(why.items(), key=lambda t: -t[1])))
        if why.get('overexposed'):
            lines.append("    (shorter exposures would bring in the overexposed ones)")
    lines.append(f"    -> {os.path.basename(s['csv'])}")
    return '\n'.join(lines)
