"""Comet measurements (``--comet-measure``): brightness, colour, coma profile, dust, positions.

A comet is not a star: its light has no edge, so a magnitude means nothing without the aperture it
was measured in, and the field's stars drift through the coma during the session. This measures
the registered frames themselves, before the comet is stacked:

  1. ``run_comet_measure`` cuts a window round the predicted or fitted nucleus from every frame.
     Every Gaia star is masked on the star-aligned grid; the comet moves against the stars, so
     another frame sees what is hidden in one, and what no frame saw is filled from the coma's
     own profile at that distance from the nucleus (``fill_holes``).
  2. The frames are averaged in groups in time order (``MAX_BINS``), and the zero point comes from
     Gaia stars on the mean of the *same* frames, so passing haze cancels.
  3. Red, green and blue are each calibrated on the Gaia G scale for a star of the Sun's colour. A
     coma that only reflects sunlight has G-R = B-G = 0; C2 gas adds to green and lowers G-R.
  4. The error is measured, not modelled: the same apertures on empty places of the same stack
     (``blank_flux``) hold the sky's unevenness and unseen stars, which dominate for a coma.

With the comet's name JPL Horizons gives its distances, and with them the distance-corrected
magnitude, apertures in km and A(theta)f-rho, the usual measure of dust (A'Hearn et al. 1984,
AJ 89, 579). The red channel is used for that, where gas adds least, but a colour camera's red
still holds some (NH2, [O I]): on a gassy comet it is an upper limit. It is given at the phase angle
of the night, uncorrected.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
from datetime import timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_log = logging.getLogger("originstack")

APERTURES = (10.0, 20.0, 30.0, 45.0, 60.0)      # radius, arcsec
MAIN_AP = 30.0
SKY_RING = (180.0, 250.0)                       # arcsec: beyond most comas, still in the frame
RHO_KM = 10000.0
MAX_BINS = 12
MIN_PER_BIN = 5
STAR_AP = 12.0                                  # arcsec: the zero point's aperture and sky ring
STAR_RING = (20.0, 32.0)
WIDE_AP = 20.0                                  # a star's light ends here to 1%; further out neighbours do
STAR_KEEP_OUT = 130.0                           # px: reference stars this close sit in the coma
MIN_REFS = 8
CAL_ERROR = 0.03                                # mag: colour term and aperture correction, alike in every step
MASK_G = 18.0                                   # stars masked down to this, or as deep as...
MAX_MASKED = 0.2                                # ...this share of the picture allows
MAX_HIDDEN = 0.3                                # share of the main aperture no frame of a group shows
REF_COLOUR = (0.45, 1.25)                       # BP-RP of the zero point's stars: near the Sun's, because...
MIN_NEAR_SUN = 25                               # ...the colour term is not a straight line (see reference_stars)
SOLAR_BP_RP = 0.82                              # the Sun's Gaia colour (Creevey et al. 2023)
SOLAR_G = -26.90                                # its apparent G (Casagrande & VandenBerg 2018)
AU_KM = 149597870.7
CHANNELS = ('r', 'g', 'b')

FIELDS = (['span', 'date_obs', 'mjd', 'n_frames', 'ra_deg', 'dec_deg', 'pos_err_arcsec']
          + [f'mag_{int(a)}' for a in APERTURES]
          + ['mag_err', 'mag_dist_corr', 'g_minus_r', 'b_minus_g', 'afrho_cm', 'n_refs'])


# ---------------------------------------------------------------------------
# Small pieces
# ---------------------------------------------------------------------------

def star_mask(shape: Tuple[int, int], xy: np.ndarray, g: np.ndarray, fwhm: float
              ) -> Tuple[np.ndarray, float]:
    """``(mask, faintest G masked)``: True where a Gaia star's light would count, a disc of 1.2 star
    widths for the faintest, growing with brightness as the wings of a real star do.

    In the Milky Way every star to G 18 would cover the whole picture. Only the brightest are masked
    then: the rest add the same light per pixel to the aperture and to the sky ring, and cancel."""
    faintest = MASK_G
    while True:
        out = _discs(shape, xy, g, fwhm, faintest)
        if out.mean() <= MAX_MASKED or faintest <= 9.0:
            return out, faintest
        faintest -= 0.5


def _discs(shape, xy: np.ndarray, g: np.ndarray, fwhm: float, faintest: float) -> np.ndarray:
    out = np.zeros(shape, bool)
    h, w = shape
    deep = g < faintest
    for (x, y), m in zip(xy[deep], g[deep]):
        r = fwhm * (1.2 + 0.35 * (faintest - float(m)))
        x0, x1 = max(0, int(x - r)), min(w, int(x + r) + 2)
        y0, y1 = max(0, int(y - r)), min(h, int(y + r) + 2)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        out[y0:y1, x0:x1] |= (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    return out


def radial_profile(img: np.ndarray, cx: float, cy: float, r_max: float) -> np.ndarray:
    """Median of the finite pixels in rings one pixel wide round (cx, cy); NaN for an empty ring."""
    yy, xx = np.indices(img.shape)
    k = np.rint(np.hypot(xx - cx, yy - cy)).astype(int)
    n = int(math.ceil(r_max)) + 1
    ok = np.isfinite(img) & (k < n)
    order = np.lexsort((img[ok], k[ok]))
    kk, vv = k[ok][order], img[ok][order]
    lo, hi = np.searchsorted(kk, np.arange(n)), np.searchsorted(kk, np.arange(n), side='right')
    out = np.full(n, np.nan)
    some = hi > lo
    a, b = lo[some], hi[some]
    out[some] = (vv[(a + b - 1) // 2] + vv[(a + b) // 2]) / 2.0
    return out


def fill_holes(img: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """``img`` with its NaN pixels set to the median at the same distance from (cx, cy)."""
    bad = ~np.isfinite(img)
    if not bad.any():
        return img
    r_max = float(np.hypot(*img.shape))
    prof = radial_profile(img, cx, cy, r_max)
    r = np.arange(len(prof), dtype=float)
    ok = np.isfinite(prof)
    if ok.sum() < 2:
        return img
    yy, xx = np.nonzero(bad)
    out = img.copy()
    out[bad] = np.interp(np.hypot(xx - cx, yy - cy), r[ok], prof[ok])
    return out


def aperture_sum(img: np.ndarray, cx: float, cy: float, radius: float) -> float:
    """Sum inside a circle, edge pixels by the share of a 5x5 grid inside it."""
    r = int(math.ceil(radius)) + 1
    y0, x0 = max(0, int(cy) - r), max(0, int(cx) - r)
    cut = img[y0:int(cy) + r + 2, x0:int(cx) + r + 2]
    yy, xx = np.mgrid[y0:y0 + cut.shape[0], x0:x0 + cut.shape[1]].astype(float)
    o = (np.arange(5) - 2) / 5.0
    inside = np.zeros(cut.shape)
    for dy in o:
        for dx in o:
            inside += (yy + dy - cy) ** 2 + (xx + dx - cx) ** 2 <= radius * radius
    return float((cut * inside).sum() / 25.0)


def ring_sky(img: np.ndarray, cx: float, cy: float, r_in: float, r_out: float) -> float:
    """Median of a ring, taken over its eight sectors, so that a star field thicker on one side or
    a side cut off by the frame's edge does not weigh more. NaN with fewer than four sectors."""
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - cx, yy - cy)
    use = (r >= r_in) & (r <= r_out) & np.isfinite(img)
    if not use.any():
        return float('nan')
    sector = ((np.arctan2(yy[use] - cy, xx[use] - cx) + math.pi) / (math.pi / 4)).astype(int) % 8
    v = img[use]
    meds = [float(np.median(v[sector == s])) for s in range(8) if (sector == s).sum() >= 50]
    return float(np.median(meds)) if len(meds) >= 4 else float('nan')


def burnt_out(win: np.ndarray, use: np.ndarray, sky: np.ndarray, radius: float,
              ceiling: Optional[float]) -> bool:
    """Whether the comet's middle is clipped in any colour. Its light then has no top: a burnt-out
    core is a plateau, a real one a peak. Told by the shape (the area above 95% of the peak is over a
    quarter of the area above half of it; a Gaussian has 7%, a coma less) or by reaching
    ``ceiling``, the level at which this session's stars are clipped. C/2025 A6 (Lemmon) in 10 s
    frames had 1300 clipped pixels and came out at any magnitude between 6.8 and 7.1."""
    half = win.shape[0] // 2
    yy, xx = np.indices(win.shape[:2])
    near = use & (np.hypot(xx - half, yy - half) <= radius)
    if near.sum() < 20:
        return False
    for c in range(3):
        v = win[..., c][near] - sky[c]
        top = float(v.max())
        flat = int((v > 0.95 * top).sum())
        if flat >= 20 and flat > 0.25 * (v > 0.5 * top).sum():
            return True
    return ceiling is not None and float((win[near] - sky).max()) >= 0.95 * ceiling


def hidden_share(seen: np.ndarray, half: int, radius: float, fwhm: float) -> float:
    """Share of the main aperture that no frame showed; 1 when that includes the middle, where the
    light is steepest and the profile further out cannot stand in for it (a G 9 star passing over
    the nucleus made a test comet 0.3 mag fainter)."""
    yy, xx = np.indices(seen.shape)
    d = np.hypot(xx - half, yy - half)
    if (seen[d <= max(1.5, 0.5 * fwhm)] == 0).any():
        return 1.0
    return float((seen[d <= radius] == 0).mean())


def centroid(img: np.ndarray, cx: float, cy: float, sigma: float) -> Tuple[float, float]:
    """The coma's peak: Gaussian-weighted centroid, narrowing onto it. Returns the start when it
    runs away by more than 6 sigma."""
    yy, xx = np.indices(img.shape)
    x, y = float(cx), float(cy)
    for s in (2.0 * sigma, 1.4 * sigma) + (sigma,) * 6:
        box = np.hypot(xx - x, yy - y) <= 3.0 * s
        v = np.where(box & np.isfinite(img), img, np.nan)
        base = np.nanpercentile(v, 15) if box.any() else 0.0
        w = np.nan_to_num(np.clip(v - base, 0, None)) * np.exp(
            -((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
        t = float(w.sum())
        if t <= 0:
            return float(cx), float(cy)
        x, y = float((w * xx).sum() / t), float((w * yy).sum() / t)
    return (x, y) if math.hypot(x - cx, y - cy) <= 6.0 * sigma else (float(cx), float(cy))


def afrho_cm(mag: float, r_au: float, delta_au: float, rho_km: float) -> float:
    """A(theta)f-rho in cm from a magnitude on the solar scale: (2 r delta)^2 / rho x F/F_sun, with
    r in au and delta and rho in cm (A'Hearn et al. 1984)."""
    delta_cm, rho_cm = delta_au * AU_KM * 1e5, rho_km * 1e5
    return (2.0 * r_au * delta_cm) ** 2 / rho_cm * 10 ** (0.4 * (SOLAR_G - mag))


def profile_slope(r: np.ndarray, sb: np.ndarray, r_lo: float, r_hi: float) -> Optional[float]:
    """Slope of log(surface brightness) against log(radius): -1 for matter leaving steadily."""
    ok = (r >= r_lo) & (r <= r_hi) & np.isfinite(sb) & (sb > 0)
    if ok.sum() < 5:
        return None
    return float(np.polyfit(np.log10(r[ok]), np.log10(sb[ok]), 1)[0])


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def reference_stars(gm, deep_xy: np.ndarray, deep_g: np.ndarray, path_xy: np.ndarray,
                    scale: float, peak: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Indices into ``gm``: (zero-point stars, the brightest usable stars of any colour, for the
    aperture correction). Both constant, not clipped, alone in the aperture and its sky ring to
    2.5 mag, and away from the comet's path.

    The zero point takes stars near the Sun's colour where the field has enough. In the Milky Way
    the brightest stars are mostly red, and a straight colour term drawn through them and extended
    to the Sun's colour was 0.1 mag off."""
    from scipy.spatial import cKDTree

    from src.field_check import flattened_cores
    ok = np.isfinite(gm.g) & np.isfinite(gm.bp - gm.rp) & ~flattened_cores(peak)
    if gm.variable is not None:
        ok &= ~np.asarray(gm.variable, bool)
    xy = np.column_stack([gm.x, gm.y])
    ok &= cKDTree(path_xy).query(xy)[0] > STAR_KEEP_OUT
    tree = cKDTree(deep_xy)
    for i in np.flatnonzero(ok):
        near = [k for k in tree.query_ball_point(xy[i], (STAR_AP + 4.0) / scale)
                if np.hypot(*(deep_xy[k] - xy[i])) > 1.0]
        ok[i] = not any(deep_g[k] < gm.g[i] + 2.5 for k in near)
    idx = np.flatnonzero(ok)
    idx = idx[np.argsort(gm.g[idx], kind='stable')]
    colour = (gm.bp - gm.rp)[idx]
    near_sun = idx[(colour >= REF_COLOUR[0]) & (colour <= REF_COLOUR[1])]
    return (near_sun if len(near_sun) >= MIN_NEAR_SUN else idx)[:200], idx[:200]


def zero_points(star_img: np.ndarray, gm, refs: np.ndarray, scale: float
                ) -> Optional[List[Tuple[float, float, int]]]:
    """(zero point, its error, stars used) for R, G, B: Gaia G = zp - 2.5 log10(flux) for a star of
    the Sun's colour, in ``STAR_AP``. None when a channel has too few stars."""
    from src.photometry import _fit_zeropoint_colorterm
    from src.photometry_core import aperture_photometry_batch
    flux = aperture_photometry_batch(star_img, gm.x[refs], gm.y[refs], STAR_AP / scale,
                                     STAR_RING[0] / scale, STAR_RING[1] / scale)[0]
    out = []
    for c in range(3):
        f = flux[:, c]
        ok = np.isfinite(f) & (f > 0)
        if ok.sum() < MIN_REFS:
            return None
        fit = _fit_zeropoint_colorterm(gm.g[refs][ok] + 2.5 * np.log10(f[ok]),
                                       (gm.bp - gm.rp)[refs][ok], SOLAR_BP_RP, fit_ct=True)
        if fit is None or fit[3] < MIN_REFS:
            return None
        out.append((fit[0], fit[1], fit[3]))
    return out


def aperture_correction(star_img: np.ndarray, gm, stars: np.ndarray, deep_xy: np.ndarray,
                        deep_g: np.ndarray, scale: float) -> Optional[float]:
    """Magnitudes (positive) that a star's light beyond ``STAR_AP`` adds: the zero point misses it,
    the comet's wide apertures do not. Measured to ``WIDE_AP``: in the Milky Way the neighbours
    within 20 arcsec add 2% to a bright star, within 30 arcsec 9%, more than the light looked for.
    Neighbours to 5 mag fainter are taken off by their Gaia magnitudes; the fainter ones are in
    the sky ring too. None with too few stars."""
    from scipy.spatial import cKDTree

    from src.photometry_core import aperture_photometry_batch
    tree = cKDTree(deep_xy)
    xy = np.column_stack([gm.x, gm.y])
    keep, small_n, wide_n = [], [], []
    for i in stars:
        near = np.array(tree.query_ball_point(xy[i], (WIDE_AP + 6.0) / scale), int)
        d = np.hypot(*(deep_xy[near] - xy[i]).T) * scale
        ratio = 10 ** (-0.4 * (deep_g[near] - gm.g[i]))
        other = (d > 1.0 * scale) & (deep_g[near] < gm.g[i] + 5.0)
        edge = other & (np.abs(d - WIDE_AP) < 6.0)
        inside = float(ratio[other & (d <= WIDE_AP)].sum())
        if inside > 0.3 or ratio[edge].sum() > 0.03:      # on the edge: how much is inside is a guess
            continue
        keep.append(i)
        wide_n.append(inside)
        small_n.append(float(ratio[other & (d <= STAR_AP)].sum()))
        if len(keep) == 60:
            break
    if len(keep) < MIN_REFS:
        return None
    x, y = gm.x[keep], gm.y[keep]
    small = aperture_photometry_batch(star_img, x, y, STAR_AP / scale, STAR_RING[0] / scale,
                                      STAR_RING[1] / scale)[0][:, 1] / (1.0 + np.array(small_n))
    wide = aperture_photometry_batch(star_img, x, y, WIDE_AP / scale, 45.0 / scale,
                                     70.0 / scale)[0][:, 1] / (1.0 + np.array(wide_n))
    with np.errstate(invalid='ignore', divide='ignore'):
        d = 2.5 * np.log10(wide / small)
    d = d[np.isfinite(d)]
    return float(np.clip(np.median(d), 0.0, 0.3)) if len(d) >= MIN_REFS else None


def blank_flux(star_img: np.ndarray, mask: np.ndarray, path_xy: np.ndarray, scale: float,
               radii: Sequence[float], n: int = 40) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """What the comet's apertures hold where there is no comet: (median, scatter as 1.4826 MAD),
    each [radius, channel], on empty places of the star-aligned stack treated like the comet (stars
    masked and filled, sky from the same ring). The median is the light of the stars too faint to
    mask, which the sky ring's median misses. None with fewer than 8 places."""
    h, w = mask.shape
    half = int(math.ceil(SKY_RING[1] / scale)) + 1
    away = SKY_RING[1] / scale + MAIN_AP / scale
    if h <= 2 * half + 1 or w <= 2 * half + 1:
        return None
    rng = np.random.default_rng(0)
    core = np.s_[half - int(MAIN_AP / scale):half + int(MAIN_AP / scale) + 1]
    got = []
    for _ in range(n * 6):
        if len(got) >= n:
            break
        x, y = int(rng.integers(half, w - half)), int(rng.integers(half, h - half))
        if np.hypot(*(path_xy - (x, y)).T).min() < away:
            continue
        box = np.s_[y - half:y + half + 1, x - half:x + half + 1]
        m = mask[box]
        if m[core, core].mean() > 0.6:
            continue                       # under a bright star: the comet is not measured there
        place = []
        for c in range(3):
            cut = np.where(m, np.nan, star_img[box][..., c])
            full = fill_holes(cut, half, half) - ring_sky(cut, half, half, SKY_RING[0] / scale,
                                                          SKY_RING[1] / scale)
            place.append([aperture_sum(full, half, half, r) for r in radii])
        if np.isfinite(place).all():
            got.append(np.transpose(place))
    if len(got) < 8:
        return None
    a = np.array(got)
    mid = np.median(a, axis=0)
    return mid, 1.4826 * np.median(np.abs(a - mid), axis=0)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def _window(aligned: np.ndarray, mask: np.ndarray, x: int, y: int, half: int, sensor_ok
            ) -> Tuple[np.ndarray, np.ndarray]:
    """The (2 half + 1)^2 window round (x, y) and where it may be used."""
    h, w = mask.shape
    n = 2 * half + 1
    out, use = np.zeros((n, n, 3), np.float32), np.zeros((n, n), bool)
    y0, y1, x0, x1 = max(0, y - half), min(h, y + half + 1), max(0, x - half), min(w, x + half + 1)
    if y0 >= y1 or x0 >= x1:
        return out, use
    s = np.s_[y0 - y + half:y1 - y + half, x0 - x + half:x1 - x + half]
    cut = aligned[y0:y1, x0:x1]
    fin = np.isfinite(cut).all(axis=2)
    out[s] = np.where(fin[..., None], cut, 0.0)
    use[s] = fin & ~mask[y0:y1, x0:x1] & sensor_ok(y0, y1, x0, x1)
    return out, use


def _gaia_field(ra0: float, dec0: float, radius: float):
    from src.net_query import gaia_cone_search
    t = gaia_cone_search(ra0, dec0, min(radius, 2.0), ["source_id", "ra", "dec", "phot_g_mean_mag"],
                         max_rows=30000, require_not_null=["phot_g_mean_mag"])
    if t is None or len(t) < 8:
        return None
    return tuple(np.asarray(t[c], float) for c in ("ra", "dec", "phot_g_mean_mag"))


def _measure(img: np.ndarray, half: int, scale: float, fwhm: float, zps, extra_px: Optional[float],
             unseen: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    """Centre, magnitudes, colours and (for ``extra_px``) red magnitude of one mean comet image.
    ``unseen``: flux of faint stars per aperture and channel at zero point 25, taken off."""
    cx, cy = centroid(img.mean(axis=2), half, half, max(fwhm / 2.3548, 1.0) * 1.3)
    flux: Dict[Tuple[str, float], float] = {}
    planes = []
    radii = [a / scale for a in APERTURES] + ([extra_px] if extra_px else [])
    for c, name in enumerate(CHANNELS):
        sky = ring_sky(img[..., c], cx, cy, SKY_RING[0] / scale, SKY_RING[1] / scale)
        if not math.isfinite(sky):
            return None
        p = fill_holes(img[..., c], cx, cy) - sky
        planes.append(p)
        for k, r in enumerate(radii):
            flux[name, r] = aperture_sum(p, cx, cy, r)
            if unseen is not None:
                flux[name, r] -= unseen[k, c] * 10 ** (0.4 * (zps[c][0] - 25.0))

    def mag(name: str, r: float) -> float:
        f = flux[name, r]
        return (zps[CHANNELS.index(name)][0] - 2.5 * math.log10(f)) if f > 0 else float('nan')
    m = MAIN_AP / scale
    return {'cx': cx, 'cy': cy, 'planes': planes, 'flux_main': flux['g', m],
            'mags': [mag('g', a / scale) for a in APERTURES],
            'g_minus_r': mag('g', m) - mag('r', m), 'b_minus_g': mag('b', m) - mag('g', m),
            'red_extra': mag('r', extra_px) if extra_px else None}


def _astrometric_rms(lum: np.ndarray, deep_xy: np.ndarray, scale: float, fwhm: float) -> float:
    from src.field_check import astrometric_rms_arcsec
    from src.star_detect import detect_stars_matched_filter
    try:
        s = detect_stars_matched_filter(lum)
        xy = np.column_stack([np.asarray(s["xcentroid"], float), np.asarray(s["ycentroid"], float)])
        peak = np.asarray(s["peak"], float)
        v = astrometric_rms_arcsec(xy, np.where(peak >= np.median(peak), 100.0, 0.0), deep_xy, scale, fwhm)
    except Exception:
        _log.debug("comet: astrometric rms failed", exc_info=True)
        v = None
    return 0.3 if v is None else v


def run_comet_measure(final, final_indices, mem_rgb, shifts, transforms, displacement_fields, crop,
                      stacked_linear, session_info, args, output_path,
                      info: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Measure the comet that ``run_comet_registration_phase`` tracked (``info``: its third result).
    Writes ``<output>_comet_photometry.csv``, ``_comet_profile.csv``, ``_comet_measure.json`` and,
    with an MPC observer name, ``_comet_mpc.psv``. None when it can't run."""
    from src import net_query
    from src.astro_math import mjd
    from src.field_check import flattened_cores
    from src.models import check_cancel
    from src.photometry import match_gaia_field
    from src.photometry_core import _celestial_wcs, _field_centre_and_radius
    from src.photometry_timeseries import _cropped_session_wcs_header, _frame_time_iso
    from src.registration import _aligned_to_raw_yx, apply_transform
    from src.ui_events import get_ui_events
    from src.utils import header_get_first, parse_timestamp, safe_print

    def skip(why: str) -> None:
        safe_print(f"    --comet-measure skipped: {why}")

    if not info or info.get('track') is None or info.get('nucleus_aligned') is None:
        return skip("the comet was not found by its motion against the stars")
    top, bottom, left, right = crop
    header = _cropped_session_wcs_header(session_info, stacked_linear.shape, left, top,
                                         stack_wcs=getattr(args, "_stack_wcs", None))
    centre = _field_centre_and_radius(header, stacked_linear.shape) if header is not None else None
    if centre is None:
        return skip("the stack has no WCS (it needs the session's pointing or the local Gaia solver)")
    ra0, dec0, radius, scale = centre
    wcs = _celestial_wcs(header)
    times = [parse_timestamp(t) if t else None for t in
             (_frame_time_iso(f, session_info, final_indices[j], len(mem_rgb)) for j, f in enumerate(final))]
    if any(t is None for t in times):
        return skip("some frames have no time")
    exp = [header_get_first(getattr(f, 'header', None) or {}, ("EXPTIME", "EXPOSURE"), cast=float) or 0.0
           for f in final]
    times = [t + timedelta(seconds=e / 2.0) for t, e in zip(times, exp)]           # mid-exposure

    gm = match_gaia_field(stacked_linear, header)
    deep = _gaia_field(ra0, dec0, radius)
    if gm is None or deep is None:
        return skip("the field's Gaia stars could not be fetched, or too few of them matched the stack")
    fwhm = float(gm.fwhm)
    H, W = stacked_linear.shape[:2]
    dx, dy = (np.asarray(v, float) for v in wcs.all_world2pix(deep[0], deep[1], 0))
    on = (dx > -50) & (dx < W + 50) & (dy > -50) & (dy < H + 50)
    deep_xy, deep_g = np.column_stack([dx, dy])[on], deep[2][on]
    mask, mask_g = star_mask((H, W), deep_xy, deep_g, fwhm)

    nuc = np.asarray(info['nucleus_aligned'], float) - (top, left)
    pos = (nuc + np.asarray(info['track'], float))[:, ::-1]                       # x, y per frame
    half = int(math.ceil(SKY_RING[1] / scale)) + 2
    reach = MAIN_AP / scale + 2
    seen = ((pos[:, 0] > reach) & (pos[:, 0] < W - reach) & (pos[:, 1] > reach) & (pos[:, 1] < H - reach))
    order = np.array(sorted(np.flatnonzero(seen), key=lambda j: times[j]), int)
    if len(order) < MIN_PER_BIN:
        return skip("the comet is too close to the edge of the picture")

    desig = getattr(args, 'comet_designation', None)
    mid_time = times[order[len(order) // 2]]
    geo = None
    if desig and not net_query.is_offline():
        geo = net_query.horizons_geometry(desig, mid_time.strftime('%Y-%m-%dT%H:%M:%S'))
    rho_px = RHO_KM / (geo['delta_au'] * AU_KM) * 206264.806 / scale if geo else None
    if rho_px is not None and not 1.5 * fwhm <= rho_px <= 0.6 * SKY_RING[0] / scale:
        rho_px = None                       # smaller than the seeing, or into the sky ring

    peak = np.nanmax(aperture_peaks(stacked_linear, gm.x, gm.y, fwhm), axis=1)
    stopped = peak[flattened_cores(peak)]
    ceiling = float(np.median(np.sort(stopped)[-5:])) if len(stopped) else None
    refs, bright = reference_stars(gm, deep_xy, deep_g, pos[order], scale, peak)
    if len(refs) < MIN_REFS:
        return skip(f"only {len(refs)} usable reference stars")

    # on the stack's own scale: into the scale of zero point 25
    zp_stack = zero_points(np.asarray(stacked_linear, np.float32), gm, refs, scale)
    blank = blank_flux(stacked_linear, mask, pos[order], scale,
                       [a / scale for a in APERTURES] + ([rho_px] if rho_px else []))
    unseen = sky_flux = None
    if blank is not None and zp_stack is not None:
        to25 = np.array([10 ** (0.4 * (25.0 - z[0])) for z in zp_stack])
        unseen, sky_flux = blank[0] * to25, float((blank[1] * to25)[APERTURES.index(MAIN_AP), 1])

    ui, done = get_ui_events(), 0
    groups = np.array_split(order, max(1, min(MAX_BINS, len(order) // MIN_PER_BIN)))
    n = 2 * half + 1
    tot_v, tot_w = np.zeros((n, n, 3)), np.zeros((n, n))
    spans: List[Dict[str, Any]] = []
    corrections = []
    n_hidden = n_burnt = 0
    for grp in groups:
        star_sum = np.zeros((H, W, 3), np.float32)
        acc_v, acc_w = np.zeros((n, n, 3)), np.zeros((n, n))
        off, kept = np.zeros(2), []
        for j in grp:
            check_cancel(getattr(args, '_cancel_event', None), "cancelled during comet measurement")
            lf = (displacement_fields[j] if displacement_fields is not None
                  and j < len(displacement_fields) else None)
            frame = np.asarray(mem_rgb[final_indices[j]], dtype=np.float32)
            aligned = apply_transform(frame, shift=shifts[j], transform=transforms[j], local_field=lf,
                                      crop=(top, bottom, left, right))
            fh, fw = frame.shape[:2]

            def sensor_ok(y0, y1, x0, x1, _j=j, _h=fh, _w=fw):
                yy, xx = np.mgrid[y0 + top:y1 + top, x0 + left:x1 + left]
                raw = _aligned_to_raw_yx(np.stack([yy, xx], -1), transforms[_j], shifts[_j])
                return ((raw[..., 0] >= 3) & (raw[..., 0] <= _h - 4)
                        & (raw[..., 1] >= 3) & (raw[..., 1] <= _w - 4))
            xi, yi = int(round(pos[j, 0])), int(round(pos[j, 1]))
            win, use = _window(aligned, mask, xi, yi, half, sensor_ok)
            # each frame's own sky first: masked pixels differ from frame to frame, so a frame with
            # a brighter sky would leave the stars' masks in the mean
            sky = np.array([ring_sky(np.where(use, win[..., c], np.nan), half, half,
                                     SKY_RING[0] / scale, SKY_RING[1] / scale) for c in range(3)])
            if np.isfinite(sky).all() and burnt_out(win, use, sky, MAIN_AP / scale, ceiling):
                n_burnt += 1
            elif np.isfinite(sky).all():
                kept.append(j)
                off += pos[j] - (xi, yi)
                acc_v += np.where(use[..., None], win - sky, 0.0)
                acc_w += use
                star_sum += np.nan_to_num(aligned)
            done += 1
            ui.progress('Comet measurement', done, len(order))
        used = float(acc_w.max())
        if used < 1 or hidden_share(acc_w, half, MAIN_AP / scale, fwhm) > MAX_HIDDEN:
            n_hidden += used >= 1
            continue
        star_sum /= np.float32(len(kept))
        zps = zero_points(star_sum, gm, refs, scale)
        if zps is None:
            continue
        img = np.where(acc_w[..., None] > 0, acc_v / np.maximum(acc_w, 1)[..., None], np.nan)
        m = _measure(img, half, scale, fwhm, zps, rho_px, unseen)
        if m is None:
            continue
        extra = aperture_correction(star_sum, gm, bright, deep_xy, deep_g, scale)
        if extra is not None:
            corrections.append(extra)
        # into the session's mean at one zero point, so that a hazy group counts for its light
        gain = np.array([10 ** (0.4 * (25.0 - z[0])) for z in zps])
        tot_v += acc_v * gain
        tot_w += acc_w
        t = times[kept[0]] + sum((times[j] - times[kept[0]] for j in kept), timedelta()) / len(kept)
        p = pos[kept].mean(axis=0) - off / len(kept) + (m['cx'] - half, m['cy'] - half)
        spans.append(dict(m, time=t, n=int(len(kept)), xy=p, zps=zps, exp_s=float(sum(exp[j] for j in kept))))
    if not spans:
        return skip("the comet's middle is overexposed: take shorter exposures" if n_burnt else
                    "a bright star hides the comet" if n_hidden else
                    "too few reference stars on the frames")

    unit = [(25.0, float(np.median([s['zps'][c][1] for s in spans])),
             int(np.median([s['zps'][c][2] for s in spans]))) for c in range(3)]
    whole_img = np.where(tot_w[..., None] > 0, tot_v / np.maximum(tot_w, 1)[..., None], np.nan)
    whole = _measure(whole_img, half, scale, fwhm, unit, rho_px, unseen)
    if whole is None:
        return skip("no clear sky round the comet")
    apcor = float(np.median(corrections)) if corrections else 0.0
    for m in spans + [whole]:
        m['mags'] = [v + apcor for v in m['mags']]
        if m['red_extra'] is not None:
            m['red_extra'] += apcor
    def mag_err(m, zp) -> float:
        f = m['flux_main'] * 10 ** (0.4 * (25.0 - zp[0]))
        return (math.hypot(1.0857 * sky_flux / f, zp[1], CAL_ERROR) if sky_flux is not None and f > 0 else float('nan'))

    astro = _astrometric_rms(np.asarray(stacked_linear, np.float32).mean(axis=2), deep_xy, scale, fwhm)
    d5 = 5.0 * math.log10(geo['delta_au']) if geo else float('nan')

    def row(name: str, m, zp, t, n_frames: int, xy) -> Dict[str, Any]:
        ra, dec = (float(v) for v in wcs.all_pix2world(float(xy[0]), float(xy[1]), 0))
        out: Dict[str, Any] = {'span': name, 'date_obs': t.strftime('%Y-%m-%dT%H:%M:%S'),
                               'mjd': mjd(t.isoformat()), 'n_frames': n_frames, 'ra_deg': ra, 'dec_deg': dec,
                               'pos_err_arcsec': astro, 'mag_err': mag_err(m, zp[1]),
                               'mag_dist_corr': m['mags'][APERTURES.index(MAIN_AP)] - d5,
                               'g_minus_r': m['g_minus_r'], 'b_minus_g': m['b_minus_g'],
                               'afrho_cm': (afrho_cm(m['red_extra'], geo['r_au'], geo['delta_au'], RHO_KM)
                                            if geo and m['red_extra'] is not None else float('nan')),
                               'n_refs': zp[1][2]}
        out.update({f'mag_{int(a)}': v for a, v in zip(APERTURES, m['mags'])})
        return out
    rows = [row(str(k + 1), s, s['zps'], s['time'], s['n'], s['xy']) for k, s in enumerate(spans)]
    n_all = sum(s['n'] for s in spans)
    t_all = spans[0]['time'] + sum(((s['time'] - spans[0]['time']) * s['n'] for s in spans), timedelta()) / n_all
    # where the comet was at the session's mean time: on the line through the groups' positions
    sec = np.array([(s['time'] - t_all).total_seconds() for s in spans])
    pxy = np.array([s['xy'] for s in spans])
    xy_all = ([np.polyval(np.polyfit(sec, pxy[:, a], 1), 0.0) for a in (0, 1)] if len(spans) > 1 else pxy[0])
    session = row('session', whole, unit, t_all, n_all, xy_all)

    r_px = np.arange(int(SKY_RING[0] / scale))
    prof = radial_profile(whole['planes'][1], whole['cx'], whole['cy'], float(r_px[-1]))[:len(r_px)]
    slope = profile_slope(r_px * scale, prof, max(2.0 * fwhm * scale, 5.0), 60.0)
    base = os.path.splitext(output_path)[0]
    result = {'csv': base + '_comet_photometry.csv', 'session': session, 'spans': rows, 'geometry': geo,
              'designation': desig, 'slope': slope, 'n_hidden': n_hidden, 'n_overexposed': n_burnt,
              'masked_to_g': mask_g, 'aperture_correction': apcor, 'scale_arcsec': scale,
              'rho_arcsec': rho_px * scale if rho_px else None}
    _write(base, rows, session, result, r_px * scale, prof, scale, apcor, geo)
    result['mpc'] = _write_mpc(base, args, desig, spans, wcs, astro)
    return result


def aperture_peaks(img: np.ndarray, x: np.ndarray, y: np.ndarray, fwhm: float) -> np.ndarray:
    """Highest pixel (above the field's sky) within half a star width, per star and channel."""
    a = np.asarray(img, np.float32)
    h, w = a.shape[:2]
    r = max(1, int(round(0.5 * fwhm)))
    xi = np.clip(np.rint(x).astype(int), r, w - r - 1)
    yi = np.clip(np.rint(y).astype(int), r, h - r - 1)
    o = np.arange(-r, r + 1)
    sky = np.median(a[::7, ::7], axis=(0, 1))
    return a[yi[:, None, None] + o[None, :, None], xi[:, None, None] + o[None, None, :]].max(axis=(1, 2)) - sky


def _clean(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return round(float(v), 6) if math.isfinite(v) else ''
    return v


def _write(base: str, rows, session, result, r_arcsec, prof, scale: float, apcor: float, geo) -> None:
    with open(result['csv'], 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in [session] + rows:
            w.writerow({k: _clean(v) for k, v in r.items()})
    with open(base + '_comet_profile.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['radius_arcsec', 'radius_km', 'mag_per_arcsec2'])
        for r, v in zip(r_arcsec, prof):
            km = r / 206264.806 * geo['delta_au'] * AU_KM if geo else float('nan')
            sb = 25.0 + apcor - 2.5 * math.log10(v / scale ** 2) if np.isfinite(v) and v > 0 else float('nan')
            w.writerow([_clean(float(r)), _clean(km), _clean(sb)])
    doc = {k: v for k, v in result.items() if k != 'csv'}
    with open(base + '_comet_measure.json', 'w', encoding='utf-8') as fh:
        json.dump(json.loads(json.dumps(doc, default=str), parse_constant=lambda _c: None), fh, indent=1)


def _write_mpc(base: str, args, desig: Optional[str], spans, wcs, astro: float) -> Optional[str]:
    """Up to three positions as an MPC ADES report; None unless asked for (``--mpc-observer``) and
    possible (a named comet, a camera whose telescope and frame times are known)."""
    from src.field_check import mpc_telescope, mpc_times_ok, write_ades_psv
    observer = getattr(args, 'mpc_observer', None)
    tel = mpc_telescope(args)
    if not (observer and desig and tel and mpc_times_ok(args) and len(spans) >= 2):
        return None
    pick = sorted({0, len(spans) // 2, len(spans) - 1})
    obs = []
    for k in pick:
        s = spans[k]
        ra, dec = (float(v) for v in wcs.all_pix2world(float(s['xy'][0]), float(s['xy'][1]), 0))
        # no magnitude: the MPC wants a total or a nuclear one, and an aperture is neither
        obs.append({'time': s['time'], 'ra': ra, 'dec': dec, 'rms_arcsec': astro, 'mag': None,
                    'exp_s': s['exp_s']})
    numbered = desig.strip().upper().rstrip('PDI').isdigit()
    path = base + '_comet_mpc.psv'
    write_ades_psv(path, [{'number': desig.strip() if numbered else None, 'designation': desig.strip(),
                           'trk_sub': spans[0]['time'].strftime('C%y%j'), 'observations': obs}],
                   getattr(args, 'mpc_code', None), observer, getattr(args, 'mpc_measurer', None), tel)
    return path


def format_summary(s: Dict[str, Any]) -> str:
    q, geo = s['session'], s['geometry']
    lines = [f"  Comet {s['designation'] or ''} at {q['date_obs']} UT: RA {q['ra_deg']:.5f}, Dec {q['dec_deg']:+.5f} "
             f"(+/- {q['pos_err_arcsec']:.2f} arcsec), {q['n_frames']} frames".replace('Comet  at', 'Comet at')]
    lines.append("    magnitude (Gaia G scale) within "
                 + ', '.join(f"{int(a)}\" {q[f'mag_{int(a)}']:.2f}" for a in APERTURES)
                 + (f"; +/- {q['mag_err']:.2f} at {int(MAIN_AP)}\"" if math.isfinite(q['mag_err']) else ''))
    lines.append(f"    colour against sunlight: G-R {q['g_minus_r']:+.2f}, B-G {q['b_minus_g']:+.2f} "
                 "(0 = the Sun's; G-R below 0 = greener, as gas makes it)")
    if s['slope'] is not None:
        lines.append(f"    the coma fades as distance to the power {s['slope']:.2f} (-1 = a steady outflow)")
    if geo:
        lines.append(f"    {geo['r_au']:.3f} au from the Sun, {geo['delta_au']:.3f} au from Earth, phase "
                     f"{geo['phase_deg']:.0f} deg; at 1 au from Earth it would be magnitude "
                     f"{q['mag_dist_corr']:.2f} within {int(MAIN_AP)}\"")
        if math.isfinite(q['afrho_cm']):
            lines.append(f"    dust, A(theta)f-rho: {q['afrho_cm']:.0f} cm within {RHO_KM:.0f} km (red channel; "
                         "gas in it makes this an upper limit)")
    else:
        lines.append("    no distances (needs the comet's name and the network): no distance correction, no dust value")
    v = [r[f'mag_{int(MAIN_AP)}'] for r in s['spans']]
    if len(v) > 2:
        lines.append(f"    through the session: {len(v)} points, {min(v):.2f} to {max(v):.2f}")
    if s['n_hidden']:
        lines.append(f"    {s['n_hidden']} more left out: a bright star hid the comet")
    if s['n_overexposed']:
        lines.append(f"    {s['n_overexposed']} frames left out: the comet's middle is overexposed")
    lines.append(f"    -> {os.path.basename(s['csv'])}" + (f", {os.path.basename(s['mpc'])}" if s.get('mpc') else ''))
    return '\n'.join(lines)
