"""Double-star measurement (``--double-star``): position angle, separation and
magnitude difference of one pair, measured on every registered frame.

Both stars are fitted together on each aligned frame (two Moffat profiles with
one shared shape over a flat sky), so a close pair whose images overlap is still
split cleanly, then the two fitted pixel positions are turned into sky positions
with the stack's WCS. The WCS comes from the Gaia-refined solution of the stack
(``pipeline._settle_stack_wcs``), so plate scale and rotation are calibrated
against the surrounding Gaia stars rather than assumed.

Reported values are the clipped mean over frames with the standard error from
the frame-to-frame scatter, plus the same fit on the stack as a check. This is
the measurement amateurs make by hand in AstroImageJ or with a script
(Journal of Double Star Observations 21:306, arXiv 2508.11777), where separation
came out about 15% off.
"""
from __future__ import annotations

import csv
import logging
import math
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, optimize

from src.astro_math import besselian_year, mjd, parse_ra_dec, separation_and_angle

_log = logging.getLogger("originstack")


@dataclass
class PairFit:
    x1: float
    y1: float
    x2: float
    y2: float
    f1: float
    f2: float
    fwhm: float
    ok: bool


def luminance(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32)
    return a.mean(axis=2) if a.ndim == 3 else a


def _centre(img: np.ndarray, x: int, y: int, r: int = 2) -> Tuple[float, float]:
    """Sub-pixel centre of the star peaking at (x, y): a circular Gaussian fitted to
    the core only (radius ``r``), so a companion on the wing barely pulls it."""
    h, w = img.shape
    x0, x1 = max(0, x - r), min(w, x + r + 1)
    y0, y1 = max(0, y - r), min(h, y + r + 1)
    box = np.asarray(img[y0:y1, x0:x1], np.float64)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)

    def resid(p):
        xc, yc, a, sig, sky = p
        return (sky + a * np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2 * sig * sig)) - box).ravel()

    sky0 = float(box.min())
    try:
        r_ = optimize.least_squares(resid, [x, y, max(float(box.max()) - sky0, 1e-6), 1.5, sky0],
                                    bounds=([x - 1, y - 1, 0, 0.4, -np.inf],
                                            [x + 1, y + 1, np.inf, 8.0, np.inf]))
        return float(r_.x[0]), float(r_.x[1])
    except Exception:                 # pragma: no cover - defensive
        return float(x), float(y)


def find_pair(lum: np.ndarray, near: Optional[Tuple[float, float]] = None,
              max_sep_px: float = 30.0, search_px: float = 20.0, n_try: int = 25,
              ) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """``((x1, y1), (x2, y2))`` rough positions of a pair. The primary is the brightest
    star near ``near`` = (x, y) (within ``search_px``) when given, else the brightest of
    the ``n_try`` brightest stars that has a companion.

    The companion is found in the part of the image that is not point-symmetric about
    the primary: the image minus itself turned 180 degrees round the primary's centre.
    A single star cancels whatever its profile (Moffat wings, diffraction rings), while
    a companion stays, even one that only shows as a shoulder on the primary's wing.
    It must stand 5 sigma above the noise and 5% above the image there, and be fainter
    than the primary. None when there is no pair."""
    s = ndimage.gaussian_filter(np.asarray(lum, np.float32), 0.7)
    sky = float(np.median(s))
    noise = float(np.median(np.abs(s - sky))) * 1.4826 + 1e-9
    peaks = (s == ndimage.maximum_filter(s, size=3)) & (s > sky + 5.0 * noise)
    ys, xs = np.nonzero(peaks)
    if len(xs) == 0:
        return None
    vals = s[ys, xs]
    order = np.argsort(vals)[::-1]
    if near is not None:
        d = np.hypot(xs - near[0], ys - near[1])
        order = [i for i in order if d[i] <= search_px][:1]
    else:
        order = list(order[:n_try])
    h, w = s.shape
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = int(math.ceil(max_sep_px)) + 2
    for i in order:
        xc, yc = _centre(s, int(xs[i]), int(ys[i]))
        x0, x1 = max(0, int(xc) - r), min(w, int(xc) + r + 1)
        y0, y1 = max(0, int(yc) - r), min(h, int(yc) + r + 1)
        win = s[y0:y1, x0:x1]
        wx, wy = gx[y0:y1, x0:x1], gy[y0:y1, x0:x1]
        mirror = ndimage.map_coordinates(s, [2 * yc - wy, 2 * xc - wx], order=1,
                                         mode='constant', cval=np.nan)
        asym = win - mirror
        d = np.hypot(wx - xc, wy - yc)
        ok = ((d > 2.0) & (d <= max_sep_px) & np.isfinite(asym) & (win <= vals[i])
              & (asym > 5.0 * math.sqrt(2.0) * noise) & (asym > 0.05 * (win - sky)))
        if not ok.any():
            continue
        k = int(np.argmax(np.where(ok, asym, -np.inf)))
        return (xc, yc), (float(wx.flat[k]), float(wy.flat[k]))
    return None


def _model(p, yy, xx):
    x1, y1, x2, y2, a1, a2, alpha, beta, sky = p
    inv = 1.0 / (alpha * alpha)
    return (sky + a1 * (1.0 + ((xx - x1) ** 2 + (yy - y1) ** 2) * inv) ** (-beta)
            + a2 * (1.0 + ((xx - x2) ** 2 + (yy - y2) ** 2) * inv) ** (-beta))


def fit_pair(lum: np.ndarray, p1: Tuple[float, float], p2: Tuple[float, float],
             fwhm0: float = 3.5, keep_order: bool = False,
             exclude: Sequence[Tuple[float, float, float]] = (),
             near_px: Optional[float] = None) -> PairFit:
    """Joint fit of two Moffat profiles with one shared shape (alpha, beta) and a flat
    sky in a box around both stars. A Moffat follows real star wings, which a
    Gaussian does not: with a Gaussian the separation of a wide, faint companion came
    out about 2% short and its magnitude 0.5 too faint. Fluxes are
    ``a pi alpha^2 / (beta - 1)``; ``fwhm`` is the shared FWHM in pixels. The brighter star
    comes back as the primary, or with ``keep_order`` the one that started at ``p1``.
    ``exclude``: discs (x, y, radius) left out of the fit, for other stars in the box;
    ``near_px``: use only pixels this close to one of the two (a wide pair on uneven sky)."""
    h, w = lum.shape
    sep = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    pad = int(math.ceil(max(8.0, 3.0 * fwhm0)))
    x0 = max(0, int(min(p1[0], p2[0])) - pad)
    x1 = min(w, int(max(p1[0], p2[0])) + pad + 1)
    y0 = max(0, int(min(p1[1], p2[1])) - pad)
    y1 = min(h, int(max(p1[1], p2[1])) + pad + 1)
    box = np.asarray(lum[y0:y1, x0:x1], np.float64)
    bad = PairFit(*p1, *p2, np.nan, np.nan, np.nan, False)
    if box.size < 16 or not np.all(np.isfinite(box)):
        return bad
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    use = np.ones(box.shape, bool)
    for ex, ey, er in exclude:
        use &= np.hypot(xx - ex, yy - ey) > er
    if near_px is not None:
        use &= np.minimum(np.hypot(xx - p1[0], yy - p1[1]),
                          np.hypot(xx - p2[0], yy - p2[1])) <= near_px
    if use.sum() < 16:
        return bad
    yf, xf, bf = yy[use], xx[use], box[use]
    sky0 = float(np.percentile(bf, 20))

    def amp(p):
        xi, yi = int(round(p[0])) - x0, int(round(p[1])) - y0
        xi, yi = min(max(xi, 0), box.shape[1] - 1), min(max(yi, 0), box.shape[0] - 1)
        return max(float(box[yi, xi]) - sky0, 1e-6)

    beta0 = 3.0
    alpha0 = fwhm0 / (2.0 * math.sqrt(2.0 ** (1.0 / beta0) - 1.0))
    start = np.array([p1[0], p1[1], p2[0], p2[1], amp(p1), amp(p2), alpha0, beta0, sky0])
    lim = max(2.0, 0.4 * sep)
    lo = [p1[0] - lim, p1[1] - lim, p2[0] - lim, p2[1] - lim, 0.0, 0.0, 0.3, 1.2, -np.inf]
    hi = [p1[0] + lim, p1[1] + lim, p2[0] + lim, p2[1] + lim, np.inf, np.inf,
          max(6.0 * alpha0, 8.0), 15.0, np.inf]
    start = np.clip(start, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    try:
        r = optimize.least_squares(lambda p: _model(p, yf, xf) - bf, start,
                                   bounds=(lo, hi), x_scale='jac', max_nfev=600)
    except Exception as exc:          # pragma: no cover - defensive
        _log.debug("double star fit failed: %s", exc)
        return bad
    x1f, y1f, x2f, y2f, a1, a2, alpha, beta, _sky = r.x
    k = math.pi * alpha * alpha / (beta - 1.0)
    fwhm = 2.0 * alpha * math.sqrt(2.0 ** (1.0 / beta) - 1.0)
    ok = bool(r.status > 0 and a1 > 0 and a2 > 0
              and math.hypot(x2f - x1f, y2f - y1f) > 0.5)
    if a2 > a1 and not keep_order:          # keep the brighter star as the primary
        x1f, y1f, x2f, y2f, a1, a2 = x2f, y2f, x1f, y1f, a2, a1
    return PairFit(float(x1f), float(y1f), float(x2f), float(y2f),
                   float(a1 * k), float(a2 * k), float(fwhm), ok)


def sky_measure(fit: PairFit, wcs) -> Tuple[float, float, float]:
    """``(position angle deg east of north, separation arcsec, delta mag)``."""
    ra, dec = wcs.all_pix2world([fit.x1, fit.x2], [fit.y1, fit.y2], 0)
    sep, pa = separation_and_angle(ra[0], dec[0], ra[1], dec[1])
    sep *= 3600.0
    dm = -2.5 * math.log10(fit.f2 / fit.f1) if fit.f1 > 0 and fit.f2 > 0 else float('nan')
    return pa, sep, dm


def _clipped(v: np.ndarray, k: float = 3.0) -> np.ndarray:
    v = v[np.isfinite(v)]
    for _ in range(3):
        if len(v) < 3:
            break
        m = np.median(v)
        s = max(1.4826 * float(np.median(np.abs(v - m))), 1e-9 * max(1.0, abs(float(m))))
        keep = np.abs(v - m) <= k * s
        if keep.all():
            break
        v = v[keep]
    return v


def _pa_values(pa: np.ndarray) -> np.ndarray:
    """Unwrap angles around their circular mean so 359 and 1 average to 0."""
    a = np.radians(pa[np.isfinite(pa)])
    if len(a) == 0:
        return pa[np.isfinite(pa)]
    mean = math.atan2(float(np.sin(a).mean()), float(np.cos(a).mean()))
    return np.degrees(mean + np.angle(np.exp(1j * (a - mean))))


def summarize(pa: Sequence[float], sep: Sequence[float], dm: Sequence[float]) -> dict:
    out = {}
    for key, vals in (('pa', _pa_values(np.asarray(pa, float))),
                      ('sep', np.asarray(sep, float)), ('dm', np.asarray(dm, float))):
        v = _clipped(vals)
        n = len(v)
        mean = float(v.mean()) if n else float('nan')
        if key == 'pa' and n:
            mean %= 360.0
        out[key] = mean
        out[key + '_err'] = float(v.std(ddof=1) / math.sqrt(n)) if n > 1 else float('nan')
        out[key + '_n'] = n
    return out


def parse_spec(spec: str, wcs) -> Optional[Tuple[float, float]]:
    """``--double-star`` value to the primary's stack pixel position (x, y), or None
    for 'auto'. Accepts 'RA,DEC' in degrees or sexagesimal ('05:35:17 -05:23:28')."""
    s = str(spec or '').strip()
    if not s or s.lower() == 'auto':
        return None
    if ',' in s:
        a, b = (t.strip() for t in s.split(',', 1))
    else:
        parts = s.split()
        half = len(parts) // 2
        a, b = ' '.join(parts[:half]), ' '.join(parts[half:])
    try:
        ra, dec = float(a), float(b)
    except ValueError:
        ra, dec = parse_ra_dec(a, b)
    if not -90.0 <= dec <= 90.0:
        raise ValueError(f'declination out of range: {b!r}')
    x, y = wcs.all_world2pix(ra, dec, 0)
    return float(x), float(y)


def besselian_epoch(isos: Sequence[Optional[str]]) -> float:
    ts = [t for t in map(mjd, isos) if math.isfinite(t)]
    return besselian_year(float(np.median(ts))) if ts else float('nan')


def _max_sep(args, default: float = 30.0) -> float:
    v = getattr(args, 'double_star_max_sep', None)
    return default if v is None else float(v)


def run_double_star(final, final_indices, mem_rgb, shifts, transforms, displacement_fields,
                    crop, stacked_linear, session_info, args, output_path) -> Optional[dict]:
    """Measure the pair on every registered frame and on the stack; write
    ``<output>_double_star.csv``. Returns the summary, or None when it can't run."""
    from src.photometry_timeseries import _cropped_session_wcs_header, _frame_time_iso
    from src.registration import apply_transform
    from src.utils import safe_print
    from src.wcs import WCS

    top, bottom, left, right = crop
    header = _cropped_session_wcs_header(session_info, stacked_linear.shape, left, top,
                                         stack_wcs=getattr(args, "_stack_wcs", None))
    if header is None:
        safe_print("    --double-star skipped: the stack has no WCS (it needs the session's "
                   "pointing or the local Gaia solver)")
        return None
    wcs = WCS(header).celestial
    stack_lum = luminance(stacked_linear)
    try:
        near = parse_spec(getattr(args, 'double_star', 'auto'), wcs)
    except Exception as exc:
        safe_print(f"    --double-star skipped: could not read the position {args.double_star!r} "
                   f"({exc})")
        return None
    scale = float(np.mean(np.abs(np.linalg.svd(wcs.pixel_scale_matrix, compute_uv=False)))) * 3600.0
    max_sep_px = _max_sep(args) / max(scale, 1e-6)
    pair = find_pair(stack_lum, near, max_sep_px=max_sep_px,
                     search_px=max(10.0, 5.0 / max(scale, 1e-6)))
    if pair is None:
        where = "near the given position" if near is not None else "in the stack"
        safe_print(f"    --double-star skipped: no pair of stars {where} within "
                   f"{_max_sep(args):.0f} arcsec of each other")
        return None
    sfit = fit_pair(stack_lum, *pair)
    if not sfit.ok:
        safe_print("    --double-star skipped: the two stars could not be fitted on the stack")
        return None
    p1, p2 = (sfit.x1, sfit.y1), (sfit.x2, sfit.y2)
    s_pa, s_sep, s_dm = sky_measure(sfit, wcs)

    rows: List[dict] = []
    isos = []
    for j in range(len(final)):
        frame = np.asarray(mem_rgb[final_indices[j]], dtype=np.float32)
        lf = None
        if displacement_fields is not None and j < len(displacement_fields):
            lf = displacement_fields[j]
        aligned = apply_transform(frame, shift=shifts[j], transform=transforms[j],
                                  local_field=lf)
        sub = luminance(aligned[top:bottom, left:right])
        # The stack says which star is the primary. Chosen per frame, the noise swapped a pair of
        # near-equal stars: the angle flipped by 180 deg and delta mag was never negative.
        fit = fit_pair(sub, p1, p2, fwhm0=sfit.fwhm, keep_order=True)
        iso = _frame_time_iso(final[j], session_info, final_indices[j], len(mem_rgb))
        isos.append(iso)
        row = {'frame': os.path.basename(getattr(final[j], 'path', f'frame{j}')),
               'date_obs': iso or '', 'ok': int(fit.ok)}
        if fit.ok:
            pa, sep, dm = sky_measure(fit, wcs)
            row.update(pa_deg=pa, sep_arcsec=sep, delta_mag=dm,
                       fwhm_px=fit.fwhm,
                       x1=fit.x1, y1=fit.y1, x2=fit.x2, y2=fit.y2)
        rows.append(row)
    good = [r for r in rows if r['ok']]
    summ = summarize([r['pa_deg'] for r in good], [r['sep_arcsec'] for r in good],
                     [r['delta_mag'] for r in good])
    ra, dec = wcs.all_pix2world([sfit.x1], [sfit.y1], 0)
    summ.update(n_frames=len(rows), n_fitted=len(good), epoch=besselian_epoch(isos),
                stack_pa=s_pa, stack_sep=s_sep, stack_dm=s_dm, scale_arcsec=scale,
                primary_ra=float(ra[0]), primary_dec=float(dec[0]),
                primary_xy=p1, secondary_xy=p2)

    path = os.path.splitext(output_path)[0] + '_double_star.csv'
    fields = ['frame', 'date_obs', 'ok', 'pa_deg', 'sep_arcsec', 'delta_mag', 'fwhm_px',
              'x1', 'y1', 'x2', 'y2']
    try:
        with open(path, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v)
                            for k, v in r.items()})
        summ['csv'] = path
    except OSError as exc:
        _log.warning("double star: could not write %s: %s", path, exc)
        summ['csv'] = None
    return summ


def format_summary(s: dict) -> str:
    def pm(key, fmt):
        v, e = s.get(key), s.get(key + '_err')
        if v is None or not np.isfinite(v):
            return 'n/a'
        return (fmt.format(v) + (' +/- ' + fmt.format(e) if e is not None and np.isfinite(e) else ''))
    lines = [
        f"  Double star (primary at RA {s['primary_ra']:.5f}, Dec {s['primary_dec']:+.5f}; "
        f"{s['n_fitted']} of {s['n_frames']} frames fitted, {s['scale_arcsec']:.3f} arcsec/px):",
        f"    position angle {pm('pa', '{:.2f}')} deg, separation {pm('sep', '{:.3f}')} arcsec, "
        f"delta mag {pm('dm', '{:.3f}')}",
        f"    on the stack: {s['stack_pa']:.2f} deg, {s['stack_sep']:.3f} arcsec, "
        f"{s['stack_dm']:.3f} mag",
    ]
    if np.isfinite(s.get('epoch', float('nan'))):
        lines.append(f"    epoch B{s['epoch']:.4f}")
    if s.get('csv'):
        lines.append(f"    per-frame values: {os.path.basename(s['csv'])}")
    return '\n'.join(lines)
