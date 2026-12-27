"""Per-session correction of the dark's glow scale.

Phase 1 scales the master dark by the exposure ratio (light / dark). Amplifier glow is not
linear in exposure and depends steeply on the sensor temperature, so a dark taken at one
temperature over- or under-subtracts the smooth glow in a session shot at another. On the
Origin (one library dark, taken at 31.3 C) a session at 19-21 C needed the dark scaled by a
further 1 - 0.67 = 0.33: the exposure-ratio scaling left 140-160 ADU peak-to-peak of
glow-shaped residual that no sky polynomial describes.

A few lights spread through the session are calibrated as Phase 1 would, 64 px block medians
are taken, and each is fitted with a quadratic sky surface plus a multiple ``delta`` of the
dark's own glow shape. The session's ``delta`` is the median over the probes; it is accepted
only when it is small enough to be physical and tightly determined, then shrunk toward zero.
``masters['dark_scale_adjust'] = 1 + delta`` multiplies the dark scale of every frame.

A dark taken at another ISO than the lights holds the same glow in other units: an ISO 200 dark
of the Origin holds 2.58x fewer ADU than ISO 500 lights. The Whirlpool's two July nights fitted
about 2.8x, were refused as implausible, and left a magenta glow in a corner of the picture (equal
in raw R, G and B, so white balance colours it). When the camera profile knows both gains
(``dark_gain_ratio``), a fit near their ratio is accepted too.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.models import Config
from src.utils import safe_print

_log = logging.getLogger("originstack")

_NSIGMA = 3.0
_ITERS = 6


def _block_medians(a: np.ndarray, block: int) -> np.ndarray:
    hb, wb = a.shape[0] // block, a.shape[1] // block
    return np.median(a[:hb * block, :wb * block].reshape(hb, block, wb, block), axis=(1, 3))


def _poly2_design(hb: int, wb: int) -> np.ndarray:
    yy, xx = np.mgrid[0:hb, 0:wb]
    yn = (yy - (hb - 1) / 2) / max(hb / 2, 1)
    xn = (xx - (wb - 1) / 2) / max(wb / 2, 1)
    return np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn],
                    axis=-1).reshape(-1, 6).astype(np.float64)


def fit_glow_delta(cal_blocks: np.ndarray, glow_blocks: np.ndarray
                   ) -> Optional[Tuple[float, float]]:
    """``cal ~ poly2(x, y) + delta * glow`` on block medians; returns ``(delta, se)``.

    Iteratively 3-sigma-clipped least squares (stars, nebulosity and bad blocks fall out);
    ``se`` is the standard error of ``delta`` from the residual scatter. ``delta`` is the
    fractional change of the dark scale that removes the glow-shaped residual. ``None`` when
    the grid is too small or the glow shape is (nearly) a quadratic and so unidentifiable."""
    if cal_blocks.shape != glow_blocks.shape or cal_blocks.size < 40:
        return None
    X = np.concatenate([_poly2_design(*cal_blocks.shape), glow_blocks.reshape(-1, 1)], axis=1)
    y = cal_blocks.reshape(-1).astype(np.float64)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    sg = 0.0
    coef = None
    for _ in range(_ITERS):
        if ok.sum() < 20:
            return None
        coef, *_r = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        r = y - X @ coef
        sg = 1.4826 * float(np.median(np.abs(r[ok] - np.median(r[ok]))))
        if sg <= 0:
            return None
        ok = ok & (np.abs(r) < _NSIGMA * sg)
    try:
        cov = np.linalg.inv(X[ok].T @ X[ok]) * sg ** 2
    except np.linalg.LinAlgError:
        return None
    var = float(cov[-1, -1])
    if not np.isfinite(var) or var <= 0:
        return None
    return float(coef[-1]), float(np.sqrt(var))


def dark_gain_ratio(lights: list, darks: list) -> Optional[float]:
    """How many times more ADU the lights' ISO gives for the same electrons than the darks'.

    None when it is 1 or not known: one ISO on each side, both with a gain in the lights'
    camera profile, is needed."""
    from src.camera_profile import identify, profile_for, table_gain
    from src.frame_discovery import _frame_iso
    try:
        isos = [{int(round(float(v))) for v in map(_frame_iso, fs) if v is not None}
                for fs in (lights, darks)]
        if len(isos[0]) != 1 or len(isos[1]) != 1 or isos[0] == isos[1]:
            return None
        prof = profile_for(identify(lights[0].header))
        g_light, g_dark = (table_gain(prof, s.pop()) for s in isos)
    except Exception as e:
        _log.debug("dark scale: ISO gain ratio not known: %s", e)
        return None
    return g_dark / g_light if g_light and g_dark else None


_CFA_PLANES = ((0, 0), (0, 1), (1, 0), (1, 1))


def _fit_planes(cal: np.ndarray, glow_planes: List[np.ndarray], block: int
                ) -> Optional[Tuple[float, float]]:
    """``fit_glow_delta`` on each CFA plane by itself; the mean delta and the median error.

    The median of a block of the whole mosaic mixes three sky levels, which biased the scale of an
    ISO 200 dark upwards (Whirlpool 2026-07-09: 3.1 instead of 2.9, 15-20 ADU too much taken off)."""
    fits = [fit_glow_delta(_block_medians(cal[y::2, x::2], block // 2), g)
            for (y, x), g in zip(_CFA_PLANES, glow_planes)]
    if any(f is None for f in fits):
        return None
    return float(np.mean([f[0] for f in fits])), float(np.median([f[1] for f in fits]))


def decide_dark_scale(deltas: List[float], ses: List[float]) -> Optional[Dict[str, float]]:
    """Session verdict from the per-probe fits, or None to leave the scale alone.

    Accepted only when the median ``delta`` is physical (between ``DARK_SCALE_MIN_DELTA`` and
    ``DARK_SCALE_MAX_DELTA``),
    each fit is tight (median se < ``DARK_SCALE_MAX_SE``) and the probes agree (std below
    ``DARK_SCALE_MAX_SPREAD``). The accepted value is shrunk toward zero by
    ``tau^2 / (tau^2 + se^2)`` and dropped when under ``DARK_SCALE_MIN_APPLY`` (the usual
    warm session: nothing changes, bit-identical to before)."""
    return _decide(deltas, ses, Config.DARK_SCALE_MIN_DELTA, Config.DARK_SCALE_MIN_APPLY)


def decide_iso_dark_scale(deltas: List[float], ses: List[float], gain_ratio: float
                          ) -> Optional[Dict[str, float]]:
    """``decide_dark_scale`` for a dark at another ISO: the fits judged against the scale the two
    gains predict (``dark_gain_ratio``), in units of that scale.

    The limits are the same, but the scale may be no less than ``DARK_SCALE_ISO_MIN_DELTA`` below
    the prediction: the ratio alone is never applied (it was not reliable on its own,
    dev-notes/camera-profile.md), the session's lights have to show it."""
    r = _decide([(1.0 + d) / gain_ratio - 1.0 for d in deltas], [s / gain_ratio for s in ses],
                Config.DARK_SCALE_ISO_MIN_DELTA, 0.0)
    if r is None:
        return None
    return {'delta': float(np.median(deltas)), 'se': r['se'] * gain_ratio,
            'spread': r['spread'] * gain_ratio, 'used': gain_ratio * (1.0 + r['used']) - 1.0,
            'n': r['n'], 'gain_ratio': float(gain_ratio)}


def _decide(deltas: List[float], ses: List[float], low: float, min_apply: float
            ) -> Optional[Dict[str, float]]:
    """The limits of both verdicts, for deltas around the scale each expects."""
    if len(deltas) < Config.DARK_SCALE_MIN_PROBES:
        return None
    d = np.asarray(deltas, dtype=np.float64)
    se = float(np.median(ses))
    delta = float(np.median(d))
    spread = float(np.std(d))
    if (not low < delta < Config.DARK_SCALE_MAX_DELTA
            or se >= Config.DARK_SCALE_MAX_SE or spread >= Config.DARK_SCALE_MAX_SPREAD):
        return None
    tau2 = Config.DARK_SCALE_PRIOR_SD ** 2
    used = max(delta * tau2 / (tau2 + se ** 2), -1.0)      # a scale below 0 would add the glow back
    if abs(used) < min_apply:
        return None
    return {'delta': delta, 'se': se, 'spread': spread, 'used': float(used), 'n': len(deltas)}


def measure_session_dark_scale(lights: list, masters: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """Fit the dark's glow scale on probe lights; see the module docstring.

    Needs a master dark with a known exposure time (and optionally bias and flat); mono and
    Bayer mosaics alike (block medians are taken on the 2-D mosaic, the fit's polynomial
    absorbs the colour pattern). Any failure returns None: the exposure-ratio scale stays."""
    dark = masters.get('dark')
    dark_et = masters.get('dark_exptime')
    if dark is None or not dark_et or dark_et <= 0:
        return None
    if len(lights) < Config.DARK_SCALE_MIN_FRAMES:
        return None
    from src.io_fits import load_frame
    bias = masters.get('bias')
    flat = masters.get('flat')
    block = Config.DARK_SCALE_BLOCK
    try:
        flat_norm = None
        if flat is not None and flat.shape == dark.shape:
            med = float(np.median(flat))
            if med > 1e-6:
                flat_norm = np.clip(flat / med, 0.4, 2.5).astype(np.float32)
        dark_term = dark.astype(np.float32)           # what calibrate_frame subtracts, per unit scale
        if bias is not None:
            dark_term = dark_term - bias.astype(np.float32)
        glow = dark_term / flat_norm if flat_norm is not None else dark_term
        glow_b = _block_medians(glow, block)
        ratio = masters.get('dark_gain_ratio')
        glow_planes = ([_block_medians(glow[y::2, x::2], block // 2) for y, x in _CFA_PLANES]
                       if ratio else [])
        dark_level = float(np.median(dark_term))
    except Exception as e:
        _log.debug("dark scale: glow shape failed: %s", e)
        return None

    n = len(lights)
    k = min(Config.DARK_SCALE_PROBE_FRAMES, n)
    idxs = sorted({int((j + 0.5) * n / k) for j in range(k)})
    deltas: List[float] = []
    ses: List[float] = []
    iso_fits: List[Tuple[float, float]] = []       # a dark at another ISO: per CFA plane
    iso_levels: List[Tuple[float, float]] = []     # what the dark removes; the light above the bias
    for i in idxs:
        try:
            data, hdr = load_frame(lights[i].path, replicate_mono=False)
            if data is None or data.ndim != 2 or data.shape != dark.shape:
                continue
            et = float(hdr.get('EXPTIME', 0) or 0)
            s = et / dark_et if et > 0 else 1.0
            cal = data.astype(np.float32)
            if bias is not None:
                cal = cal - bias
            cal = cal - s * dark_term
            if flat_norm is not None:
                cal = cal / flat_norm
            fit = fit_glow_delta(_block_medians(cal, block), glow_b)
            if fit is not None:
                # the fitted multiple of the unscaled glow is s * delta
                fit = (fit[0] / s, fit[1] / s)
            planes = _fit_planes(cal, glow_planes, block) if ratio else None
        except Exception as e:
            _log.debug("dark scale: probe %s failed: %s", i, e)
            continue
        if fit is not None:
            deltas.append(fit[0])
            ses.append(fit[1])
        if planes is not None:
            iso_fits.append((planes[0] / s, planes[1] / s))
            iso_levels.append((s * dark_level, float(np.median(cal)) + s * dark_level))
    res = decide_dark_scale(deltas, ses)
    if res is not None or not iso_fits:
        return res
    res = decide_iso_dark_scale([f[0] for f in iso_fits], [f[1] for f in iso_fits], ratio)
    if res is not None:
        # a dark far above its bias is not a clean pair (Pinwheel 2026-01-18: +1600 ADU): the
        # larger scale would multiply that offset, not only the glow
        removed, signal = np.median(iso_levels, axis=0)
        if (1.0 + res['used']) * removed > 0.25 * signal:
            _log.debug("dark scale: %s refused, the dark's level is too far above the bias", res)
            return None
    return res


def apply_session_dark_scale(masters: Dict[str, Any], lights: list, args=None) -> None:
    """Measure the session's glow scale and store ``masters['dark_scale_adjust']``.

    Skipped (scale stays the exposure ratio) when ``args.session_dark_scale`` is false or the
    dark came from the temperature model, which is already evaluated at the lights'
    temperature."""
    if args is not None and not getattr(args, 'session_dark_scale', True):
        return
    if masters.get('dark_from_temp_model'):
        return
    res = measure_session_dark_scale(lights, masters)
    if res is None:
        return
    masters['dark_scale_adjust'] = 1.0 + res['used']
    why = (f"the lights' ISO predicts x{res['gain_ratio']:.2f}" if 'gain_ratio' in res
           else "sensor temperature differs from the dark's")
    safe_print(f"  Dark glow scale: x{1.0 + res['used']:.2f} on top of the exposure ratio "
               f"(fit {res['delta']:+.2f} +/- {res['se']:.2f} from {res['n']} frames, {why})")
