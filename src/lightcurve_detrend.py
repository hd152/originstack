"""Light-curve detrending for --photometry-timeseries (``--lightcurve-detrend``, opt-in).

The ensemble zero point takes out what every star shares in a frame (transparency, the
airmass term). What it leaves is what differs from star to star: a star drifting across
a dust shadow or a flat-field error as the field rotates, a colour-dependent extinction
term, an aperture that holds less of a bright star when the seeing is poor. Two standard
steps from wide-field transit surveys take most of that out, as AutoWISP does for colour
DSLR time series (Penev et al. 2025, PASP; github.com/kpenev/AutoWISP):

* External Parameter Decorrelation (EPD, Bakos et al. 2010): per star, a robust linear
  fit of the magnitude against what is known about each frame and the star's place on
  the sensor in it -- airmass, FWHM, sky level, the sensor position offset and its
  squares -- subtracted, keeping the star's mean.
* Trend Filtering Algorithm (TFA, Kovacs, Bakos & Noyes 2005): per star, a least-squares
  fit of its EPD light curve as a combination of the EPD light curves of quiet template
  stars spread over the field, subtracted. The star itself is never one of its templates.

Both are fits, so both can take out real variability that happens to look like a trend
(a long eclipse spanning the whole session looks like an airmass term). The detrended
magnitudes are written next to the originals, never in their place.
"""
from __future__ import annotations

import logging
import warnings
from typing import Dict, Optional, Sequence

import numpy as np

_log = logging.getLogger("originstack")


def _robust_lstsq(A: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 3,
                  clip: float = 3.5) -> Optional[np.ndarray]:
    """Weighted least squares with iterative sigma clipping on the residuals. ``A`` (n, p),
    ``y`` (n,), ``w`` (n,) weights (0 drops a point). Returns the coefficients or None."""
    keep = w > 0
    coef = None
    for _ in range(iters):
        if keep.sum() < A.shape[1] + 3:
            return coef
        sw = np.sqrt(w[keep])
        coef, *_ = np.linalg.lstsq(A[keep] * sw[:, None], y[keep] * sw, rcond=None)
        r = y - A @ coef
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        if not np.isfinite(s) or s <= 0:
            break
        new = (w > 0) & (np.abs(r) <= clip * s)
        if np.array_equal(new, keep):
            break
        keep = new
    return coef


def _standardise(x: np.ndarray) -> Optional[np.ndarray]:
    """Zero-mean, unit-spread copy of a regressor, or None when it carries nothing."""
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return None
    m = float(np.mean(x[ok]))
    s = float(np.std(x[ok]))
    if not np.isfinite(s) or s <= 1e-12:
        return None
    out = (x - m) / s
    out[~ok] = 0.0
    return out


def epd(mag: np.ndarray, err: Optional[np.ndarray], frame_params: Dict[str, np.ndarray],
        dx: Optional[np.ndarray] = None, dy: Optional[np.ndarray] = None) -> np.ndarray:
    """External Parameter Decorrelation of every star's light curve.

    ``mag`` (n_frames, n_star); ``err`` the same shape or None; ``frame_params`` maps a
    name to an (n_frames,) array (airmass, fwhm, sky, ...); ``dx``/``dy`` (n_frames,
    n_star) the star's sensor position minus its mean, or None. Missing magnitudes stay
    NaN; a star with too few points is returned unchanged."""
    mag = np.asarray(mag, dtype=np.float64)
    n_f, n_s = mag.shape
    base = [np.ones(n_f)]
    for name in sorted(frame_params):
        z = _standardise(np.asarray(frame_params[name], dtype=np.float64))
        if z is not None:
            base.append(z)
    out = mag.copy()
    for i in range(n_s):
        y = mag[:, i]
        ok = np.isfinite(y)
        cols = list(base)
        if dx is not None and dy is not None:
            for v in (dx[:, i], dy[:, i]):
                z = _standardise(np.asarray(v, dtype=np.float64))
                if z is not None:
                    cols.extend([z, z * z])
            zx = _standardise(np.asarray(dx[:, i], dtype=np.float64))
            zy = _standardise(np.asarray(dy[:, i], dtype=np.float64))
            if zx is not None and zy is not None:
                cols.append(zx * zy)
        # never more than a third as many terms as points: EPD must not fit the noise
        cols = cols[:max(1, int(ok.sum()) // 3)]
        A = np.stack(cols, axis=1)
        if err is not None:
            e = err[:, i]
            w = np.where(ok & np.isfinite(e) & (e > 0), 1.0 / np.where(e > 0, e, 1.0) ** 2, 0.0)
        else:
            w = ok.astype(np.float64)
        w = np.where(ok & np.isfinite(A).all(axis=1), w, 0.0)
        coef = _robust_lstsq(A, np.where(ok, y, 0.0), w)
        if coef is None:
            continue
        trend = A[:, 1:] @ coef[1:]                 # the mean (column 0) is kept
        out[:, i] = np.where(ok, y - trend, np.nan)
    return out


def pick_templates(mag: np.ndarray, candidates: np.ndarray, n_max: int,
                   min_coverage: float = 0.9) -> np.ndarray:
    """Indices of up to ``n_max`` template stars among ``candidates`` (bool, n_star):
    well covered, and the quietest by robust scatter (variables make poor templates)."""
    cover = np.mean(np.isfinite(mag), axis=0)
    pool = np.flatnonzero(candidates & (cover >= min_coverage))
    if pool.size == 0:
        return pool
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(mag[:, pool], axis=0)
        mad = np.nanmedian(np.abs(mag[:, pool] - med), axis=0)
    order = np.argsort(np.where(np.isfinite(mad), mad, np.inf))
    return pool[order[:n_max]]


def tfa(mag: np.ndarray, templates: Sequence[int], err: Optional[np.ndarray] = None) -> np.ndarray:
    """Trend Filtering Algorithm: subtract from each star the least-squares combination of
    the template stars' light curves (each mean-subtracted, gaps filled with 0) that best
    matches it. A star is never its own template."""
    mag = np.asarray(mag, dtype=np.float64)
    n_f, n_s = mag.shape
    templates = np.asarray(templates, dtype=int)
    out = mag.copy()
    if templates.size == 0:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        T = mag[:, templates] - np.nanmean(mag[:, templates], axis=0)
    T = np.where(np.isfinite(T), T, 0.0)
    for i in range(n_s):
        y = mag[:, i]
        ok = np.isfinite(y)
        if ok.sum() < 5:
            continue
        use = templates != i
        # never more than a third as many templates as points
        k = int(min(use.sum(), max(0, ok.sum() // 3)))
        if k == 0:
            continue
        cols = np.flatnonzero(use)[:k]
        A = np.column_stack([np.ones(n_f), T[:, cols]])
        if err is not None:
            e = err[:, i]
            w = np.where(ok & np.isfinite(e) & (e > 0), 1.0 / np.where(e > 0, e, 1.0) ** 2, 0.0)
        else:
            w = ok.astype(np.float64)
        coef = _robust_lstsq(A, np.where(ok, y, 0.0), w)
        if coef is None:
            continue
        out[:, i] = np.where(ok, y - T[:, cols] @ coef[1:], np.nan)
    return out


def detrend(mag: np.ndarray, err: Optional[np.ndarray], frame_params: Dict[str, np.ndarray],
            template_pool: np.ndarray, dx: Optional[np.ndarray] = None,
            dy: Optional[np.ndarray] = None, n_templates: Optional[int] = None) -> Dict:
    """EPD then TFA for one channel. Returns ``{'epd', 'tfa', 'templates'}``."""
    m_epd = epd(mag, err, frame_params, dx, dy)
    n_f = mag.shape[0]
    if n_templates is None:
        n_templates = max(0, min(50, n_f // 4))
    templates = pick_templates(m_epd, np.asarray(template_pool, dtype=bool), n_templates)
    m_tfa = tfa(m_epd, templates, err) if templates.size >= 2 else m_epd.copy()
    return {'epd': m_epd, 'tfa': m_tfa, 'templates': templates}


def robust_rms(mag: np.ndarray) -> np.ndarray:
    """Per-star 1.4826 x MAD of a (n_frames, n_star) light-curve array."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(mag, axis=0)
        return 1.4826 * np.nanmedian(np.abs(mag - med), axis=0)
