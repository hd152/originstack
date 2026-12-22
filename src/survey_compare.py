"""Field check's new-source search against one survey image of the whole field.

The catalogue route (a stack detection with no Gaia counterpart, then a Pan-STARRS catalogue
lookup and a small survey cutout per candidate) cannot see a source on a galaxy: Pan-STARRS
lists knots all over a galaxy's disk, the cutout's peak test sees the galaxy's own light, and a
supernova -- the one new source an Origin is likely to catch -- sits exactly there. It also
needs the deep Gaia query, which ESA's archive refuses under load ("maximum number of jobs
allowed per user in the queue"), and then no new-source search ran at all.

Here the survey image *is* the catalogue:

* Pan-STARRS1 g is fetched once, on the stack's own pixel grid binned 2x2 (CDS hips2fits with
  the stack's WCS; ~30 s, ~6 MB). Measured against three plate-solved stacks it lines up to
  0.2-0.25 binned px rms with no gradient across the frame.
* Both images lose their smooth light (a median filter a few star widths across): the sky and
  the galaxy's disk go, stars and knots stay.
* Point sources are detected in the stack's G channel (G rather than luminance: an H-alpha
  region is bright in R and absent from g, and read as "brighter than the survey" on M33).
* For every detection the flux in a small aperture is compared with the survey's at the same
  place, through a brightness curve fitted to the field's own sources (log-log line, clipped).
  The survey's FITS tiles are not exactly linear (the HiPS r and i are compressed ~square-root
  -like and unusable; g's slope against an Origin stack was 0.73-0.81 on three fields), so the
  curve is fitted per field rather than assumed; its scatter was 0.07-0.08 dex.
* A detection at SNR >= 10, not at a Gaia star (bright stars saturate in Pan-STARRS and are
  covered by the brightness-change test anyway), at least ``MIN_RATIO`` times brighter than
  the curve predicts from the survey (or from its 3-sigma upper limit when the survey shows
  nothing) is a candidate, before field check's own shape, halo and half-stack tests.

Measured on real stacks with fake supernovae added to the G channel (Gaussians of the field's
FWHM), final settings: Sunflower (M63) 0 false candidates, fakes at G 15, 16, 16.5 on the disk
found, 17 not; Pinwheel (M33, resolved into stars and HII regions at this scale) 0 false, 13,
14, 14.5 found, 15.5 and 16.5 not (a resolved star under each); Eastern Veil (5600 detections) 0
false, 13 and 15 found, 14 (on a star as bright) not; a second M33 session with nothing added 0.
A supernova in M63 peaks near G 12-13, in a Virgo galaxy near 14. Lowering MIN_SNR to 7-8 found
none of the missed fakes (they fail the ratio, not the SNR); the aperture (0.5 FWHM) and the
noise correction were chosen on these fields.

South of Dec -30 there is no Pan-STARRS; DSS2 is photographic and was not validated, so field
check keeps the per-candidate route there.
"""
from __future__ import annotations

import io
import json
import logging
import math
import warnings
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

_log = logging.getLogger("originstack")

SURVEY_HIPS = "CDS/P/PanSTARRS/DR1/g"
SURVEY_LABEL = "Pan-STARRS1 g"
DEC_MIN = -30.0
BIN = 2
MIN_RATIO = 3.0          # times brighter than the survey predicts
MIN_SNR = 10.0           # in the binned high-passed G channel
SURVEY_SAT_G = 14.5      # Gaia stars brighter than this are saturated in Pan-STARRS: not calibrators
CAL_MIN_SNR = 20.0
CAL_MIN_SOURCES = 30
DETECT_K = 5.0
SHAPE_MAD = 4.0
SHAPE_MIN_SPREAD = 0.03  # roundness spread was 0.065-0.072 on three real fields
BRIGHT_HALO_G = 12.0
AP_FWHM = 0.5           # aperture radius in FWHM (binned grid): 0.5-0.9 tried on three fields;
                        # the wider ones took in crowding (M33) and missed a fake at 15.5
MAX_PIXELS = 4_000_000   # binned request size cap (hips2fits refuses very large images)


def binned_wcs(header, shape: Tuple[int, int], b: int = BIN):
    """The stack's celestial WCS for its ``b`` x ``b`` binned grid, and that grid's (h, w).

    Built explicitly (CD x b, CRPIX moved so binned pixel i is centred on full-resolution
    pixel b*i + (b-1)/2): astropy's ``WCS.slice`` with a step rescales CDELT only, and a stack
    header carries a CD matrix, so the slice kept the full-resolution scale and the survey
    image showed a field half the size (only a warning, which the caller silences, said so)."""
    from astropy.wcs import WCS

    from src.photometry_core import _celestial_wcs
    w = _celestial_wcs(header)
    if w is None or not w.has_celestial:
        return None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = np.asarray(w.wcs.cd if w.wcs.has_cd() else w.wcs.get_pc() * w.wcs.cdelt[:, None], float)
        wb = WCS(naxis=2)
        wb.wcs.ctype = list(w.wcs.ctype)
        wb.wcs.crval = list(w.wcs.crval)
        wb.wcs.cunit = list(w.wcs.cunit)
        wb.wcs.crpix = list((np.asarray(w.wcs.crpix, float) - 0.5) / b + 0.5)
        wb.wcs.cd = m * b
        if w.wcs.radesys:
            wb.wcs.radesys = w.wcs.radesys
        wb.wcs.set()
    return wb, (int(shape[0]) // b, int(shape[1]) // b)


def wcs_json(wb, hw: Tuple[int, int]) -> str:
    """hips2fits' ``wcs`` parameter: the WCS header as JSON, with the image size."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hdr = wb.to_header()
    d: Dict[str, Any] = {k: hdr[k] for k in hdr if k and k not in ('COMMENT', 'HISTORY')}
    d['NAXIS'] = 2
    d['NAXIS1'] = int(hw[1])
    d['NAXIS2'] = int(hw[0])
    return json.dumps(d)


def fetch_survey(header, shape: Tuple[int, int], dec0: float) -> Tuple[Optional[np.ndarray], str]:
    """(survey image on the binned stack grid, reason when None)."""
    if dec0 < DEC_MIN:
        return None, f"south of Dec {DEC_MIN:+.0f}: no Pan-STARRS image"
    wb, hw = binned_wcs(header, shape)
    if wb is None:
        return None, "no WCS"
    b = BIN
    while hw[0] * hw[1] > MAX_PIXELS:
        b += 1
        wb, hw = binned_wcs(header, shape, b)
    if b != BIN:
        return None, "stack too large for one survey image"
    from src.net_query import hips2fits_wcs
    data = hips2fits_wcs(SURVEY_HIPS, wcs_json(wb, hw))
    if not data:
        return None, "the Pan-STARRS image could not be fetched"
    try:
        from src import fits_file as fits
        with fits.open(io.BytesIO(data)) as hl:
            img = np.asarray(hl[0].data, dtype=np.float64)
    except Exception as exc:
        _log.debug("survey image unreadable: %s", exc)
        return None, "the Pan-STARRS image was unreadable"
    if img.shape != hw or not np.isfinite(img).any():
        return None, "the Pan-STARRS image did not cover the field"
    return img, ""


def bin_plane(a: np.ndarray, b: int = BIN) -> np.ndarray:
    h, w = a.shape[0] // b * b, a.shape[1] // b * b
    return a[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3))


def high_pass(a: np.ndarray, size: int) -> np.ndarray:
    """``a`` minus its running median over ``size`` px: removes sky and extended light (a
    galaxy's disk), keeps sources a few star widths across. NaN (no survey coverage) is
    filled with the median first and stays NaN in the result."""
    from scipy.ndimage import median_filter
    bad = ~np.isfinite(a)
    filled = np.where(bad, np.nanmedian(a) if (~bad).any() else 0.0, a)
    out = filled - median_filter(filled, size=int(size) | 1)
    out[bad] = np.nan
    return out


def noise_correction(a: np.ndarray, r_ap: float, n: int = 3000, seed: int = 1) -> float:
    """How much larger an aperture's real noise is than the per-pixel estimate says, measured
    from apertures at random places (robust spread of their sums, so the sources they land on
    do not count). A stack is resampled, so neighbouring pixels share noise, and the estimate
    also leaves out the annulus' own sky error (1.2 on white noise): 1.37-1.53 on four real
    stacks, where a noise peak on M33 read SNR 10 before this (field check's catalogue route
    uses a fixed sqrt(3) for the same reason). Never below 1."""
    from src.photometry_core import aperture_photometry_batch
    h, w = a.shape
    m = int(math.ceil(2.5 * r_ap)) + 2
    if h <= 2 * m or w <= 2 * m:
        return 1.0
    rng = np.random.default_rng(seed)
    x = rng.uniform(m, w - m, n)
    y = rng.uniform(m, h - m, n)
    f, _sky, sig, _pk, area = aperture_photometry_batch(
        np.nan_to_num(a)[..., None].astype(np.float32), x, y, r_ap, 1.75 * r_ap, 2.5 * r_ap)
    f = np.asarray(f, float).ravel()
    pred = np.asarray(sig, float).ravel() * np.sqrt(np.maximum(np.asarray(area, float).ravel(), 1.0))
    ok = np.isfinite(f) & np.isfinite(pred) & (pred > 0)
    if ok.sum() < 100:
        return 1.0
    _, spread = _robust(f[ok])
    return max(1.0, spread / float(np.median(pred[ok])))


def _robust(x: np.ndarray) -> Tuple[float, float]:
    med = float(np.median(x))
    return med, float(1.4826 * np.median(np.abs(x - med)))


def fit_curve(lf_survey: np.ndarray, lf_own: np.ndarray, iters: int = 5
              ) -> Optional[Tuple[np.ndarray, float, int]]:
    """Line through (log survey flux, log own flux), refitted with 3-sigma clipping.
    Returns (polynomial, scatter in dex, sources kept) or None with too few sources."""
    if len(lf_survey) < CAL_MIN_SOURCES:
        return None
    keep = np.ones(len(lf_survey), bool)
    p = np.polyfit(lf_survey, lf_own, 1)
    sc = 0.0
    for _ in range(iters):
        p = np.polyfit(lf_survey[keep], lf_own[keep], 1)
        r = lf_own - np.polyval(p, lf_survey)
        med, sc = _robust(r[keep])
        new = np.abs(r - med) < 3 * max(sc, 1e-3)
        if new.sum() < CAL_MIN_SOURCES or (new == keep).all():
            break
        keep = new
    return p, float(sc), int(keep.sum())


def survey_candidates(own_g: np.ndarray, survey: np.ndarray, gaia_xy: np.ndarray,
                      gaia_g: np.ndarray, fwhm: float, edge: float) -> Dict[str, Any]:
    """Sources in ``own_g`` (the stack's full-resolution G channel) brighter than the survey
    (``survey``, on the ``BIN`` x ``BIN`` binned grid) shows them.

    ``gaia_xy``/``gaia_g``: Gaia stars in full-resolution stack pixels, left out as candidates
    (and, brighter than ``SURVEY_SAT_G``, as calibrators). Returns ``{'x', 'y'`` (full-res px),
    ``'snr', 'ratio', 'survey_snr'`` (arrays), ``'counts'``, ``'curve'``} -- empty arrays and a
    ``'reason'`` when the comparison could not be made."""
    from scipy.spatial import cKDTree

    from src.photometry_core import aperture_photometry_batch
    from src.star_detect import detect_stars_matched_filter
    empty = {'x': np.zeros(0), 'y': np.zeros(0), 'snr': np.zeros(0), 'ratio': np.zeros(0),
             'survey_snr': np.zeros(0), 'counts': {}, 'curve': None}
    own = bin_plane(np.asarray(own_g, np.float64))
    h, w = min(own.shape[0], survey.shape[0]), min(own.shape[1], survey.shape[1])
    own, ref = own[:h, :w], np.asarray(survey, np.float64)[:h, :w]
    fb = max(1.0, float(fwhm) / BIN)
    size = max(7, int(round(4 * fb)))
    L, R = high_pass(own, size), high_pass(ref, size)
    st = detect_stars_matched_filter(np.nan_to_num(L).astype(np.float32), fwhm=fb, k_confirm=DETECT_K)
    if st is None or len(st) == 0:
        return dict(empty, reason="no sources detected")
    x = np.asarray(st['xcentroid'], float)
    y = np.asarray(st['ycentroid'], float)
    shape = np.column_stack([np.asarray(st['sharpness'], float), np.asarray(st['roundness1'], float)])
    r_ap = max(1.5, AP_FWHM * fb)

    def ap(a):
        f, _sky, sig, _pk, area = aperture_photometry_batch(
            np.nan_to_num(a)[..., None].astype(np.float32), x, y, r_ap, 1.75 * r_ap, 2.5 * r_ap)
        return np.asarray(f, float).ravel(), np.asarray(sig, float).ravel() * np.sqrt(
            np.maximum(np.asarray(area, float).ravel(), 1.0))

    fL, eL = ap(L)
    fR, eR = ap(R)
    eL = eL * noise_correction(L, r_ap)
    eR = eR * noise_correction(R, r_ap)
    snr = fL / np.maximum(eL, 1e-12)
    # survey coverage at each source: no NaN within the outer annulus
    nan_near = np.zeros(len(x), bool)
    if not np.isfinite(R).all():
        from scipy.ndimage import maximum_filter
        nanmask = maximum_filter((~np.isfinite(R)).astype(np.uint8), size=int(2 * 2.5 * r_ap) + 1)
        nan_near = nanmask[np.clip(np.round(y).astype(int), 0, h - 1),
                           np.clip(np.round(x).astype(int), 0, w - 1)] > 0

    gxy = np.asarray(gaia_xy, float).reshape(-1, 2) / BIN - (BIN - 1) / (2.0 * BIN)
    gmag = np.full(len(x), np.inf)
    is_gaia = np.zeros(len(x), bool)
    if len(gxy):
        d, j = cKDTree(gxy).query(np.column_stack([x, y]))
        is_gaia = d < max(1.5, fb)
        gmag = np.where(is_gaia, np.asarray(gaia_g, float)[np.minimum(j, len(gxy) - 1)], np.inf)

    cal = (gmag > SURVEY_SAT_G) & (snr > CAL_MIN_SNR) & (fR > 5 * eR) & (fL > 0) & ~nan_near
    fit = fit_curve(np.log10(fR[cal]), np.log10(fL[cal])) if cal.sum() else None
    if fit is None:
        return dict(empty, reason=f"too few sources to compare with the survey ({int(cal.sum())})")
    p, scatter, n_cal = fit
    upper = np.maximum(fR, 3 * eR)                       # the survey's flux, or its 3-sigma limit
    ratio = fL / (10 ** np.polyval(p, np.log10(np.maximum(upper, 1e-30))))
    survey_snr = fR / np.maximum(eR, 1e-12)

    inside = (x >= edge / BIN) & (x < w - edge / BIN) & (y >= edge / BIN) & (y < h - edge / BIN)
    cand = ~is_gaia & inside & ~nan_near & (snr >= MIN_SNR) & (ratio >= MIN_RATIO)
    counts = {'detections': int(len(x)), 'brighter_than_survey': int(cand.sum())}
    # shaped like the field's stars
    ref_stars = is_gaia & (snr > CAL_MIN_SNR) & (gmag > SURVEY_SAT_G - 2)
    if ref_stars.sum() >= 10:
        for k in range(shape.shape[1]):
            med, mad = _robust(shape[ref_stars, k])
            if mad > 0:
                cand &= np.abs(shape[:, k] - med) <= SHAPE_MAD * max(mad, SHAPE_MIN_SPREAD)
    counts['after_shape'] = int(cand.sum())
    # halos of bright stars, and a second detection on the wing of a Gaia star
    if len(gxy):
        g = np.asarray(gaia_g, float)
        for (gx, gy), gm in zip(gxy[g < BRIGHT_HALO_G], g[g < BRIGHT_HALO_G]):
            r = fb * (3.0 + 2.0 * (BRIGHT_HALO_G - gm))
            cand &= np.hypot(x - gx, y - gy) > r
        if is_gaia.any():
            dm, _ = cKDTree(np.column_stack([x[is_gaia], y[is_gaia]])).query(
                np.column_stack([x, y]))
            cand &= (dm > 2.5 * fb) | (dm < 0.25)
    counts['after_halo'] = int(cand.sum())
    i = np.flatnonzero(cand)
    counts['noise_factor'] = round(float(noise_correction(L, r_ap)), 2)
    return {'x': BIN * x[i] + (BIN - 1) / 2.0, 'y': BIN * y[i] + (BIN - 1) / 2.0,
            'snr': snr[i], 'ratio': ratio[i], 'survey_snr': survey_snr[i], 'counts': counts,
            'curve': {'slope': float(p[0]), 'scatter_dex': scatter, 'sources': n_cal}}


def note_for(ratio: float, survey_snr: float) -> str:
    """The candidate's note: what the survey shows at its position."""
    if not math.isfinite(survey_snr) or survey_snr < 3.0:
        return (f"not in the {SURVEY_LABEL} image (at least {ratio:.0f}x brighter than its "
                f"detection limit there)")
    return f"{SURVEY_LABEL} shows a source {ratio:.0f}x fainter at this position"


def describe(counts: Dict[str, int], curve: Optional[Dict[str, float]],
             n_final: int) -> Sequence[str]:
    """Plain-language lines for the report's method section."""
    if curve is None:
        return []
    return [f"{counts.get('detections', 0)} sources compared with {SURVEY_LABEL} "
            f"(brightness curve from {curve['sources']} of them, scatter {curve['scatter_dex']:.2f} dex); "
            f"{counts.get('brighter_than_survey', 0)} at least {MIN_RATIO:.0f}x brighter than the "
            f"survey shows, {n_final} left after the shape, halo and half-stack tests."]
