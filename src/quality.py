"""Frame quality analysis: star detection, FWHM measurement, quality metrics."""
from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.debayer import luminance
from src.models import Config

_log = logging.getLogger("originstack")


def estimate_bortle(background: float, exptime_s: float, gain: float = 100.0) -> Optional[int]:
    """Rough, uncalibrated Bortle-scale bucket (1-9) from measured sky background.

    Not survey-grade photometry: there is no photometric zero-point or pixel
    scale here, so this is a sky-glow *rate* (background ADU/s, normalised to
    an assumed gain/ISO-100 equivalent) bucketed against arbitrary log-spaced
    thresholds -- comparable across frames/sessions with the *same*
    telescope+camera (aperture and pixel scale held fixed), not an absolute
    measurement transferable across different equipment. Returns None when
    there isn't enough header info (exptime/background) to normalise.
    """
    if exptime_s <= 0 or background <= 0:
        return None
    gain_norm = max(gain, 1.0) / 100.0
    rate = background / (exptime_s * gain_norm)
    edges = (0.5, 1.2, 3.0, 7.0, 16.0, 35.0, 80.0, 180.0)
    bortle = 1
    for edge in edges:
        if rate > edge:
            bortle += 1
        else:
            break
    return min(bortle, 9)


def detect_stars_auto(lum: np.ndarray, noise: float,
                      background: Optional[float] = None) -> Optional[np.ndarray]:
    """Unified star-detection dispatcher: every call site across
    quality.py/registration.py routes through here rather than calling a
    backend directly, so the same backend applies everywhere consistently --
    a reference frame detected with one backend and a residual-check
    re-detection with another would silently corrupt the affine-matching /
    residual-RMS machinery that compares the two. 'matched-filter'
    (native/numpy, no external dependency -- see src/star_detect.py) is the
    only backend; sep and DAOStarFinder/photutils were both removed
    (2026-07) since matched-filter is faster and at least as accurate on
    real archive data.

    Returns a structured array (see _SOURCES_DTYPE) or None if nothing was
    detected -- callers already carry their own final local-maxima fallback
    (pure scipy, no dependency at all) for that case, unchanged here.
    """
    from src.star_detect import detect_stars_matched_filter
    # Float32/float64 input goes in as-is: the native kernel takes float32 and
    # the numpy mirror casts to float64 itself, so an f32 -> f64 -> f32 round
    # trip (exact) here only cost two full-frame copies. Other dtypes keep the
    # float64 cast, whose rounding (e.g. int64 -> f64 -> f32) could differ.
    if lum.dtype not in (np.float32, np.float64):
        lum = lum.astype(np.float64)
    try:
        sources = detect_stars_matched_filter(lum)
        return sources if sources is not None and len(sources) > 0 else None
    except Exception as e:
        _log.debug(f"matched-filter detection failed: {type(e).__name__}: {e}")
        return None


_SOURCES_DTYPE = np.dtype([
    ('xcentroid', np.float64), ('ycentroid', np.float64),
    ('flux', np.float64), ('peak', np.float64),
    ('roundness1', np.float64), ('roundness2', np.float64),
    ('sharpness', np.float64),
    ('a', np.float64), ('b', np.float64), ('theta', np.float64),
])


try:
    import astro_native as _native
    _HAS_NATIVE = True
except Exception:
    _native = None
    _HAS_NATIVE = False

# Module-level imports for scipy — avoids repeated sys.modules lookups and
# attribute resolution on every call to compute_quality_metrics.
try:
    from scipy.ndimage import gaussian_filter, laplace, maximum_filter

    from src.background import _gaussian_blur
    _SCIPY_AVAILABLE = True
except ImportError:
    laplace = maximum_filter = gaussian_filter = _gaussian_blur = None
    _SCIPY_AVAILABLE = False



@dataclass
class FrameStatistics:
    """Statistics and shared samples collected once for a luminance frame."""

    native: Optional[tuple]
    validation_sample: np.ndarray
    quality_sample: np.ndarray


def collect_frame_statistics(img: np.ndarray) -> FrameStatistics:
    """Prepare the samples shared by validation and quality analysis."""
    native = _validate_native(img)
    validation_sample = (
        np.ascontiguousarray(img[::3, ::3])
        if min(img.shape[:2]) >= 64 else img
    )
    min_dim = min(img.shape)
    downsample = 4 if min_dim >= 2048 else (2 if min_dim >= 1024 else 1)
    quality_sample = (
        img[::downsample, ::downsample]
        if downsample > 1 else img
    ).astype(np.float32, copy=False)
    return FrameStatistics(native, validation_sample, quality_sample)


def generate_star_mask(shape: Tuple[int, int], star_positions: Optional[object], fwhm: float = 3.0) -> np.ndarray:
    """Generate a float mask with Gaussian PSFs at detected star positions.

    Fast path: centroid coordinates are extracted with a fully vectorised
    operation, bounds-clipped, and scattered onto a point image in one
    indexing call.  scipy.ndimage.gaussian_filter then blurs the whole
    array in a single pass — replacing N per-star np.exp evaluations.
    """
    mask = np.zeros(shape, dtype=np.float32)
    if star_positions is None or len(star_positions) == 0:
        return mask

    sigma = fwhm / 2.355
    H, W = shape
    n_stars = min(len(star_positions), Config.STAR_MASK_MAX_STARS)

    if gaussian_filter is not None:
        # Vectorised centroid extraction and scatter — no Python loop.
        ys = np.round(np.asarray(star_positions['ycentroid'][:n_stars], dtype=np.float64)).astype(int)
        xs = np.round(np.asarray(star_positions['xcentroid'][:n_stars], dtype=np.float64)).astype(int)
        in_bounds = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        point_mask = np.zeros(shape, dtype=np.float32)
        # np.maximum.at handles multiple stars landing on the same pixel safely.
        np.maximum.at(point_mask, (ys[in_bounds], xs[in_bounds]), 1.0)
        blurred = _gaussian_blur(point_mask, sigma)
        max_val = blurred.max()
        if max_val > 0:
            mask = blurred / max_val  # normalise to [0, 1]
        return mask

    # Slow fallback (scipy unavailable): original per-star Gaussian loop.
    radius = int(3 * sigma) + 1
    for i in range(n_stars):
        star = star_positions[i]
        y = int(round(float(star['ycentroid'])))
        x = int(round(float(star['xcentroid'])))
        y0, y1 = max(0, y - radius), min(H, y + radius + 1)
        x0, x1 = max(0, x - radius), min(W, x + radius + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        gaussian = np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2))
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], gaussian)
    return mask


def measure_fwhm(img: np.ndarray, star_positions: Optional[object], cutout_radius: Optional[int] = None) -> float:
    """Measure median FWHM from star cutouts using half-max area method.

    Performance improvements vs original:
    - Border stars are pre-filtered vectorised before the loop.
    - Background estimated with np.partition (O(n)) not np.percentile (O(n log n)).
    - Low-contrast check reuses already-computed peak/bg range instead of
      calling np.std(cutout) — a full extra traversal per star.
    - Breaks early once 20 reliable FWHM samples are collected.
    """
    if cutout_radius is None:
        cutout_radius = Config.FWHM_CUTOUT_RADIUS
    if star_positions is None or len(star_positions) == 0:
        return 0.0

    H, W = img.shape
    fwhms = []
    n_stars = min(len(star_positions), Config.FWHM_MAX_STARS)

    # Sort by flux (brightest first) for more reliable measurements.
    try:
        sorted_idx = np.argsort(star_positions['flux'])[::-1]
    except (KeyError, TypeError, ValueError):
        sorted_idx = range(n_stars)

    # Vectorised border pre-filter — column slicing + fancy indexing in C.
    indices = sorted_idx[:n_stars]
    all_y = np.asarray(star_positions['ycentroid'][indices], dtype=np.float64)
    all_x = np.asarray(star_positions['xcentroid'][indices], dtype=np.float64)

    iy = np.round(all_y).astype(int)
    ix = np.round(all_x).astype(int)
    border_valid = (
        (iy >= cutout_radius) & (iy < H - cutout_radius) &
        (ix >= cutout_radius) & (ix < W - cutout_radius)
    )

    valid_mask = border_valid.nonzero()[0]
    for idx in valid_mask:
        y, x = iy[idx], ix[idx]
        cutout = img[y - cutout_radius:y + cutout_radius + 1,
                     x - cutout_radius:x + cutout_radius + 1].astype(np.float32)

        peak = float(np.max(cutout))

        # O(n) partial sort for background estimate instead of O(n log n) percentile.
        flat = cutout.ravel()
        k = flat.size // 4
        bg = float(np.partition(flat, k)[k])

        # Low-contrast check: reuse peak-bg signal instead of calling np.std —
        # avoids a full extra traversal per star cutout.
        signal = peak - bg
        if signal < bg * 0.5 or signal < 10.0:
            continue

        half_max = (peak + bg) / 2.0
        above_half = int(np.sum(cutout > half_max))
        fwhm_est = 2.0 * np.sqrt(above_half / np.pi)
        if 0.5 <= fwhm_est < cutout_radius * 2.5:
            fwhms.append(fwhm_est)

        # Median stabilises after ~20 good samples — stop early.
        if len(fwhms) >= 20:
            break

    return float(np.median(fwhms)) if fwhms else 0.0


def measure_fwhm_moments(img: np.ndarray, star_positions: Optional[object],
                         coord_scale: float = 1.0, max_stars: int = 20) -> float:
    """Median FWHM (px of ``img``) of the brightest unsaturated stars, from adaptive
    Gaussian-weighted second moments (``psf_field.star_fwhm``), or 0.0 without a usable star.

    ``star_positions`` may come from a reduced grid: ``coord_scale`` maps them onto ``img``.
    The Phase 1 metric used to be ``measure_fwhm`` on the 2x-reduced detection image: a 2 px
    star covers 1-3 of its pixels, so every frame read 2.26, 3.19 or 3.91 px and a 2.0-2.2 px
    star flipped between the first two at random (0.3-0.7 px wide, synthetic Gaussians).
    These read the true width to 0.05 px and cost ~4 ms per frame for 20 stars."""
    from src.psf_field import star_fwhm
    if star_positions is None or len(star_positions) == 0:
        return 0.0
    H, W = img.shape
    try:
        order = np.argsort(np.asarray(star_positions['flux']))[::-1]
    except (KeyError, TypeError, ValueError):
        order = np.arange(len(star_positions))
    ys = np.asarray(star_positions['ycentroid'], dtype=np.float64) * coord_scale
    xs = np.asarray(star_positions['xcentroid'], dtype=np.float64) * coord_scale
    fwhms: List[float] = []
    for i in order[:Config.FWHM_MAX_STARS]:
        y, x = float(ys[i]), float(xs[i])
        iy, ix = int(round(y)), int(round(x))
        if not (2 <= iy < H - 2 and 2 <= ix < W - 2):
            continue
        core = img[iy - 1:iy + 2, ix - 1:ix + 2]
        peak = float(core.max())
        # a clipped (flat-topped) core reads wide: three or more pixels within 0.5% of the peak
        if peak > 0 and int(np.count_nonzero(core >= 0.995 * peak)) >= 3:
            continue
        f = star_fwhm(img, y, x)
        if f is not None and 0.5 <= f < 2.5 * Config.FWHM_CUTOUT_RADIUS:
            fwhms.append(f)
            if len(fwhms) >= max_stars:
                break
    return float(np.median(fwhms)) if fwhms else 0.0


def _validate_native(img):
    """(all finite, max, zero count, saturated count) from one native call, or None.
    Same verdicts as the numpy passes (exact max and counts); float32 2-D frames only."""
    if not (_HAS_NATIVE and hasattr(_native, 'validate_frame_stats') and isinstance(img, np.ndarray)
            and img.dtype == np.float32 and img.ndim == 2):
        return None
    try:
        return _native.validate_frame_stats(img)
    except Exception:
        return None


def validate_image_data(img: np.ndarray, name: str = "", native_stats=None,
                        sample=None, frame_stats: Optional[FrameStatistics] = None
                        ) -> Tuple[bool, Optional[str]]:
    """Validate image data for common issues. Returns (is_valid, error_message).

    Performance improvements vs original:
    - Single np.isfinite pass; NaN/Inf counts only computed on the error path.
    - np.std computed once and reused.
    - max_val derived from percentile batch call, eliminating a standalone
      np.max traversal.
    - Zero boolean array computed once and reused for the fraction check.
    """
    # native_stats / sample: validate_frame_stats(img) and img[::3, ::3], when the caller
    # already has them (debayer.white_balance_grayworld_lum_into computes both while
    # writing the luminance)
    if frame_stats is not None:
        if native_stats is None:
            native_stats = frame_stats.native
        if sample is None:
            sample = frame_stats.validation_sample
    native = native_stats if native_stats is not None else _validate_native(img)
    # One isfinite pass — NaN/Inf counts only paid for on the failure path.
    if (not native[0]) if native is not None else (not np.isfinite(img).all()):
        nan_count = int(np.isnan(img).sum())
        inf_count = int(np.isinf(img).sum())
        return False, f"contains {nan_count} NaN and {inf_count} Inf values"

    # These are pass/fail gates with wide margins, so the spread statistics come
    # from a 1-in-9 strided sample (~700k pixels on a full Origin frame): the
    # full-frame percentile partition was ~70 of this function's ~83 ms per frame.
    # The maximum, the saturation test and the zero count stay full-frame -- a
    # handful of saturated or dead pixels is exactly what a sample would miss.
    if sample is None:
        sample = np.ascontiguousarray(img[::3, ::3]) if min(img.shape[:2]) >= 64 else img
    img_std = float(np.std(sample))
    if img_std < 0.1:
        return False, f"flat image (std={img_std:.3f})"

    p01, p99 = np.percentile(sample, [1, 99])
    max_val = float(native[1]) if native is not None else float(np.max(img))

    if max_val > 0:
        n_sat = native[3] if native is not None else np.sum(img >= max_val * 0.999)
        saturated_fraction = float(n_sat) / img.size
        if saturated_fraction > 0.95:
            return False, f"saturated ({saturated_fraction*100:.1f}% at max)"

    # count_nonzero avoids allocating a full boolean array.
    n_zero = native[2] if native is not None else img.size - np.count_nonzero(img)
    zero_fraction = n_zero / img.size
    if zero_fraction > 0.5:
        return False, f"mostly zeros ({zero_fraction*100:.1f}%)"

    if p99 - p01 < 10:
        return False, f"insufficient dynamic range ({p99-p01:.1f})"

    return True, None


def estimate_strehl_ratio(img: np.ndarray, star_positions,
                           fwhm: float = 0.0) -> float:
    """Estimate a Strehl-proxy metric from bright star PSF profiles.

    True Strehl ratio requires knowledge of the telescope aperture and
    wavelength.  This function computes a normalised proxy:

        S_proxy = peak_norm / peak_gaussian

    where ``peak_norm`` is the measured peak of the background-subtracted,
    unit-integral star profile, and ``peak_gaussian`` is the expected peak
    of a Gaussian PSF with the same measured FWHM:

        peak_gaussian = 4 ln(2) / (π · FWHM²)

    For a perfect Gaussian PSF the ratio is exactly 1.0.  Aberrated or
    atmospherically blurred PSFs have S_proxy < 1.0; over-sharp / spiky
    PSFs (e.g. from lucky imaging) may exceed 1.0.

    Args:
        img:            Float32 stacked image (H, W, 3).
        star_positions: Source table (detect_stars_auto output).
        fwhm:           Pre-measured median FWHM in pixels; if 0 it is
                        re-estimated from cutouts.

    Returns:
        Strehl proxy (float).  0.0 if estimation fails.
    """
    if star_positions is None or len(star_positions) == 0:
        return 0.0

    H, W = img.shape[:2]
    lum = (img if img.ndim == 2
           else luminance(img))

    cutout_r = Config.STREHL_CUTOUT_RADIUS
    try:
        sorted_idx = np.argsort(star_positions['flux'])[::-1]
    except (KeyError, TypeError):
        sorted_idx = range(len(star_positions))

    measured_peaks = []
    measured_fwhms = []

    for idx in list(sorted_idx)[:20]:
        star = star_positions[idx]
        yc = int(round(float(star['ycentroid'])))
        xc = int(round(float(star['xcentroid'])))
        if (yc < cutout_r or yc >= H - cutout_r or
                xc < cutout_r or xc >= W - cutout_r):
            continue

        cutout = lum[yc - cutout_r:yc + cutout_r + 1,
                     xc - cutout_r:xc + cutout_r + 1].astype(np.float64)
        peak = float(cutout.max())
        bg = float(np.percentile(cutout, 25))
        if (peak - bg) < 10.0:
            continue
        # Skip saturated stars
        if int(np.sum(cutout >= peak - 1e-6 * max(peak, 1.0))) > 4:
            continue

        cutout_sub = np.maximum(cutout - bg, 0.0)
        total = cutout_sub.sum()
        if total < 1e-12:
            continue
        norm_peak = float(cutout_sub.max()) / total
        measured_peaks.append(norm_peak)

        # Per-star FWHM estimate
        half_max_val = cutout_sub.max() * 0.5
        above = int(np.sum(cutout_sub > half_max_val))
        if above > 0:
            measured_fwhms.append(2.0 * np.sqrt(above / np.pi))

        if len(measured_peaks) >= 10:
            break

    if not measured_peaks:
        return 0.0

    if fwhm <= 0.0:
        fwhm = float(np.median(measured_fwhms)) if measured_fwhms else 4.0
    if fwhm < 0.5:
        fwhm = 0.5

    # Gaussian peak for unit-integral normalised PSF
    gaussian_peak = 4.0 * np.log(2.0) / (np.pi * fwhm ** 2)

    mean_peak = float(np.median(measured_peaks))
    strehl_proxy = mean_peak / (gaussian_peak + 1e-12)
    return float(np.clip(strehl_proxy, 0.0, 5.0))


def measure_atmospheric_dispersion(img: np.ndarray, star_positions,
                                    cutout_radius: Optional[int] = None) -> float:
    """Measure RGB centroid offsets per star as an atmospheric dispersion proxy.

    Atmospheric dispersion shifts shorter wavelengths (blue) more than longer
    ones (red) along the altitude axis, stretching each star into a tiny
    spectrum.  This function measures the RMS separation between R, G, and B
    channel centroids for a set of bright stars; the result is a proxy for
    how much dispersion is degrading the data.

    A value < 0.3 px is negligible.  Values > 1 px indicate significant
    dispersion that warrants Atmospheric Dispersion Corrector use.

    Args:
        img:            Float32 stacked image (H, W, 3).
        star_positions: Source table (detect_stars_auto output).
        cutout_radius:  Half-size of extraction window (default
                        Config.DISP_CUTOUT_RADIUS = 10 px).

    Returns:
        Median RGB centroid separation in pixels.  0.0 on failure.
    """
    if star_positions is None or len(star_positions) == 0:
        return 0.0
    if img.ndim != 3 or img.shape[2] < 3:
        return 0.0

    if cutout_radius is None:
        cutout_radius = Config.DISP_CUTOUT_RADIUS

    H, W = img.shape[:2]
    try:
        sorted_idx = np.argsort(star_positions['flux'])[::-1]
    except (KeyError, TypeError):
        sorted_idx = range(len(star_positions))

    dispersions = []
    yy, xx = np.mgrid[:2 * cutout_radius + 1, :2 * cutout_radius + 1]

    for idx in list(sorted_idx)[:30]:
        star = star_positions[idx]
        y0 = int(round(float(star['ycentroid'])))
        x0 = int(round(float(star['xcentroid'])))
        if (y0 < cutout_radius or y0 >= H - cutout_radius or
                x0 < cutout_radius or x0 >= W - cutout_radius):
            continue

        centroids = []
        for c in range(3):
            cut = img[y0 - cutout_radius:y0 + cutout_radius + 1,
                      x0 - cutout_radius:x0 + cutout_radius + 1, c].astype(np.float64)
            bg = float(np.percentile(cut, 25))
            cut = np.maximum(cut - bg, 0.0)
            total = cut.sum()
            if total < 1e-9:
                break
            cy = float(np.sum(yy * cut)) / total
            cx = float(np.sum(xx * cut)) / total
            centroids.append((cy, cx))

        if len(centroids) != 3:
            continue

        # RMS distance between all channel-pair centroids
        dists = []
        for i in range(3):
            for j in range(i + 1, 3):
                dy = centroids[i][0] - centroids[j][0]
                dx = centroids[i][1] - centroids[j][1]
                dists.append(np.sqrt(dy ** 2 + dx ** 2))
        dispersions.append(float(np.mean(dists)))

        if len(dispersions) >= 15:
            break

    return float(np.median(dispersions)) if dispersions else 0.0


def compute_brenner_sharpness(img: np.ndarray) -> float:
    """Brenner gradient function: mean of squared 2-pixel horizontal differences.

    More noise-robust than the Laplacian for star fields because the step size
    of two pixels suppresses high-frequency shot noise while still capturing the
    steep edges of star PSF cores.  A sharp frame scores higher than a blurred
    or trailed one of equal SNR.
    """
    lum = (img if img.ndim == 2
           else luminance(img))
    lum = lum.astype(np.float64)
    diff = lum[:, 2:] - lum[:, :-2]
    np.multiply(diff, diff, out=diff)  # == diff * diff, without a temporary
    return float(np.mean(diff))


ELLIPTICITY_FLAG_MIN = 0.18


def ellipticity_limit(values, max_ellipticity: float) -> float:
    """Star ellipticity (1 - b/a) above which a frame of this session is called trailed:
    ``max_ellipticity``, or twice the session's median (at least ``ELLIPTICITY_FLAG_MIN``) when
    that is lower. The detector itself drops sources with 1 - b/a >= 0.5, so a fixed 0.5 was never
    exceeded. Dumbbell 2026-09-01: good frames 0.07-0.10, frames with jumped stars
    0.21-0.36."""
    vals = [float(v) for v in values if v]
    if len(vals) < 5:
        return float(max_ellipticity)
    return min(float(max_ellipticity), max(ELLIPTICITY_FLAG_MIN, 2.0 * float(np.median(vals))))


def measure_psf_anisotropy(sources) -> Tuple[float, float, str]:
    """Compute PSF ellipticity and position-angle scatter from a source catalog.

    Uses the semi-major/minor axes (a, b) and orientation angle (theta) stored
    in the source array returned by detect_stars_auto (see _SOURCES_DTYPE).

    Returns:
        median_ellipticity: median (a²-b²)/(a²+b²) across sources; 0=circular.
        pa_scatter_deg:     circular standard deviation of position angles (°).
        interpretation:     'isotropic' | 'tracking_drift' | 'field_curvature'

    Interpretation heuristics:
        - Low ellipticity → round stars, no issue.
        - High ellipticity + low PA scatter → uniform elongation direction
          (tracking drift or atmospheric dispersion along one axis).
        - High ellipticity + high PA scatter → direction varies spatially
          (field curvature, coma, or optical distortion across the FOV).
    """
    if sources is None or len(sources) == 0:
        return 0.0, 0.0, 'isotropic'

    if 'a' not in sources.dtype.names or 'b' not in sources.dtype.names:
        return 0.0, 0.0, 'isotropic'

    a = np.asarray(sources['a'], dtype=np.float64)
    b = np.asarray(sources['b'], dtype=np.float64)
    a2, b2 = a ** 2, b ** 2
    ellipticity = (a2 - b2) / np.maximum(a2 + b2, 1e-12)
    med_e = float(np.median(ellipticity))

    pa_scatter = 0.0
    if 'theta' in sources.dtype.names and len(sources) >= 3:
        angles = np.asarray(sources['theta'], dtype=np.float64)
        sin_mean = float(np.mean(np.sin(2.0 * angles)))
        cos_mean = float(np.mean(np.cos(2.0 * angles)))
        R = np.sqrt(sin_mean ** 2 + cos_mean ** 2)
        # Circular SD in degrees (factor of 2 because PA is π-periodic)
        pa_scatter = float(np.degrees(np.sqrt(max(-2.0 * np.log(max(R, 1e-12)), 0.0))) * 0.5)

    if med_e < 0.15:
        interp = 'isotropic'
    elif pa_scatter < 20.0:
        interp = 'tracking_drift'
    else:
        interp = 'field_curvature'

    return float(med_e), float(pa_scatter), interp


def compute_multiscale_entropy(img: np.ndarray, levels: int = None) -> float:
    """Wavelet entropy ratio: fine-scale / coarse-scale detail energy.

    Decomposes luminance into ``levels`` wavelet scales using a db4 filter.
    A sharp, well-focused frame concentrates energy in fine (high-frequency)
    scales; a blurry or turbulence-smeared frame redistributes energy to
    coarser scales.  The ratio of finest-scale entropy to coarsest-scale
    entropy is therefore a seeing-quality indicator independent of SNR.

    Native/numpy db4 decomposition (src/wavelet.py, no external dependency).
    Returns 0.0 when the image is too small for the requested decomposition
    depth.
    """
    from src import wavelet

    if levels is None:
        from src.models import Config
        levels = Config.WAVELET_ENTROPY_LEVELS

    lum = (img if img.ndim == 2
           else luminance(img))
    lum = lum.astype(np.float32)

    # Clamp to what the image actually supports -- pywt.wavedec2 does this
    # silently (with a warning) rather than decomposing past the point where
    # the signal is too short for the filter; wavelet.wavedec2 has no such
    # guard itself, so it's the caller's job here.
    max_level = wavelet.dwt_max_level(min(lum.shape), wavelet='db4')
    levels = min(levels, max_level)
    if levels < 1:
        return 0.0

    try:
        coeffs = wavelet.wavedec2(lum, levels, wavelet='db4')
    except Exception:
        return 0.0

    def _band_entropy(band: np.ndarray) -> float:
        # Same operations as (flat / norm) ** 2 -> filter -> sum(p * log2(p)),
        # done in place: no float64 copy of an already-float64 band, and no
        # fresh temporary per step (x ** 2 is np.square, i.e. x * x).
        flat = np.asarray(band, dtype=np.float64).ravel()
        norm = np.linalg.norm(flat)
        if norm < 1e-12:
            return 0.0
        p = flat / norm
        np.multiply(p, p, out=p)
        p = p[p > 1e-15]
        plog = np.log2(p)
        np.multiply(p, plog, out=plog)
        return float(-np.sum(plog))

    # coeffs[0] = approximation; coeffs[1..N] = detail tuples per level
    # Level 1 = finest detail, level N = coarsest detail
    entropies_per_level = []
    for level_detail in coeffs[1:]:
        level_ent = sum(_band_entropy(b) for b in level_detail)
        entropies_per_level.append(level_ent)

    if len(entropies_per_level) < 2:
        return 0.0

    coarse = entropies_per_level[-1]
    fine = entropies_per_level[0]
    return float(fine / (coarse + 1e-12))


def _zernike_radial(n: int, m_abs: int, rho: np.ndarray) -> np.ndarray:
    """Radial polynomial R_n^m_abs(rho) for Zernike basis."""
    from math import factorial
    result = np.zeros(len(rho), dtype=np.float64)
    half = (n - m_abs) // 2
    for s in range(half + 1):
        num = factorial(n - s)
        den = factorial(s) * factorial((n + m_abs) // 2 - s) * factorial(half - s)
        result += ((-1) ** s) * (num / den) * rho ** (n - 2 * s)
    return result


def _build_zernike_matrix(rho: np.ndarray, theta: np.ndarray, max_order: int) -> np.ndarray:
    """Build (N_pixels, N_modes) Zernike basis matrix up to radial order max_order.

    Uses OSA/ANSI normalisation so that each mode has unit RMS on the unit disk.
    Modes are ordered as: (0,0), (1,-1), (1,1), (2,-2), (2,0), (2,2), ...
    """
    cols = []
    for n in range(max_order + 1):
        for m in range(-n, n + 1, 2 if n > 0 else 1):
            m_abs = abs(m)
            R = _zernike_radial(n, m_abs, rho)
            if m == 0:
                norm = np.sqrt(n + 1)
                cols.append(norm * R)
            elif m > 0:
                norm = np.sqrt(2.0 * (n + 1))
                cols.append(norm * R * np.cos(m_abs * theta))
            else:
                norm = np.sqrt(2.0 * (n + 1))
                cols.append(norm * R * np.sin(m_abs * theta))
    return np.column_stack(cols) if len(cols) > 1 else np.array(cols).T


@functools.lru_cache(maxsize=8)
def _zernike_cutout_basis(d, max_order) -> Tuple[np.ndarray, np.ndarray]:
    """(unit-disk mask, Zernike basis matrix) for a (2d+1)^2 cutout.

    Cached: the same handful of (radius, order) pairs are used for every frame
    of a session. Returned arrays are read-only so no caller can corrupt the
    cache.
    """
    yy, xx = np.mgrid[-d:d + 1, -d:d + 1].astype(np.float64)
    r = np.sqrt(xx ** 2 + yy ** 2)
    unit_mask = (r <= d)
    rho_flat = (r[unit_mask] / d).ravel()         # normalised radius in [0,1]
    theta_flat = np.arctan2(yy[unit_mask], xx[unit_mask]).ravel()
    Z = _build_zernike_matrix(rho_flat, theta_flat, max_order)
    unit_mask.flags.writeable = False
    Z.flags.writeable = False
    return unit_mask, Z


def decompose_psf_zernike(img: np.ndarray, star_positions,
                           cutout_radius: int = None,
                           max_order: int = None) -> Dict:
    """Decompose star PSFs into Zernike modes; return per-mode coefficients and RMS.

    Extracts a cutout centred on each bright star, fits the background-subtracted
    PSF to an orthonormal Zernike basis (up to radial order ``max_order``), and
    returns the median coefficients across stars.

    Optical aberration RMS = sqrt(sum of squared coefficients for modes Z4+),
    i.e. ignoring piston (Z1), tip (Z2), and tilt (Z3).

    Returns a dict with keys:
        'zernike_coeffs'  : list of median coefficients (one per mode)
        'zernike_rms'     : optical aberration RMS (modes 4+ only)
        'zernike_defocus' : Z(2,0) defocus coefficient
        'zernike_astig'   : sqrt(Z(2,-2)²+Z(2,2)²) astigmatism magnitude
        'zernike_coma'    : sqrt(Z(3,-1)²+Z(3,1)²) coma magnitude
        'zernike_spherical': |Z(4,0)| spherical aberration
    """
    if cutout_radius is None:
        from src.models import Config
        cutout_radius = Config.ZERNIKE_CUTOUT_RADIUS
    if max_order is None:
        from src.models import Config
        max_order = Config.ZERNIKE_MAX_ORDER
    max_stars = Config.ZERNIKE_MAX_STARS if 'Config' in dir() else 15

    empty = {
        'zernike_coeffs': [], 'zernike_rms': 0.0,
        'zernike_defocus': 0.0, 'zernike_astig': 0.0,
        'zernike_coma': 0.0, 'zernike_spherical': 0.0,
    }

    if star_positions is None or len(star_positions) == 0:
        return empty

    H, W = img.shape[:2]
    lum = (img if img.ndim == 2
           else luminance(img))

    try:
        sorted_idx = list(np.argsort(star_positions['flux'])[::-1])
    except (KeyError, TypeError):
        sorted_idx = list(range(len(star_positions)))

    # Pixel grid + basis for the cutout: depends only on (radius, order), so
    # it is built once per process and reused for every star of every frame.
    d = cutout_radius
    unit_mask, Z = _zernike_cutout_basis(d, max_order)

    all_coeffs = []
    for idx in sorted_idx[:max_stars]:
        star = star_positions[idx]
        yc = int(round(float(star['ycentroid'])))
        xc = int(round(float(star['xcentroid'])))
        if yc < d or yc >= H - d or xc < d or xc >= W - d:
            continue

        cut = lum[yc - d:yc + d + 1, xc - d:xc + d + 1].astype(np.float64)
        bg = float(np.percentile(cut, 25))
        cut_sub = np.maximum(cut - bg, 0.0)
        peak = cut_sub.max()
        if peak < 10.0:
            continue
        # Skip saturated stars (flat top)
        if int(np.sum(cut_sub >= peak * 0.99)) > 6:
            continue

        psf_flat = cut_sub[unit_mask].ravel()
        total = psf_flat.sum()
        if total < 1e-9:
            continue
        psf_norm = psf_flat / total

        try:
            coeffs, _, _, _ = np.linalg.lstsq(Z, psf_norm, rcond=None)
            all_coeffs.append(coeffs)
        except np.linalg.LinAlgError:
            continue

    if not all_coeffs:
        return empty

    med_coeffs = np.median(np.array(all_coeffs), axis=0)

    # Mode index map: (0,0)=0, (1,-1)=1, (1,1)=2, (2,-2)=3, (2,0)=4, (2,2)=5,
    # (3,-3)=6, (3,-1)=7, (3,1)=8, (3,3)=9, (4,-4)=10, (4,-2)=11, (4,0)=12, ...
    # Aberration RMS from mode index 3 onward (skip piston + tip + tilt at 0,1,2)
    aberr_rms = float(np.sqrt(np.sum(med_coeffs[3:] ** 2))) if len(med_coeffs) > 3 else 0.0

    # Extract named aberrations by mode index
    defocus = float(med_coeffs[4]) if len(med_coeffs) > 4 else 0.0
    astig = (float(np.sqrt(med_coeffs[3] ** 2 + med_coeffs[5] ** 2))
             if len(med_coeffs) > 5 else 0.0)
    coma = (float(np.sqrt(med_coeffs[7] ** 2 + med_coeffs[8] ** 2))
            if len(med_coeffs) > 8 else 0.0)
    spherical = float(abs(med_coeffs[12])) if len(med_coeffs) > 12 else 0.0

    return {
        'zernike_coeffs': med_coeffs.tolist(),
        'zernike_rms': aberr_rms,
        'zernike_defocus': defocus,
        'zernike_astig': astig,
        'zernike_coma': coma,
        'zernike_spherical': spherical,
    }


# Block grid for the sky level (``_block_sky_level``): the frame's sample is cut into about this
# many blocks per side, and the sky is a low percentile of their medians.
SKY_BLOCKS = 16
SKY_BLOCK_PERCENTILE = 10.0


def _block_sky_level(img_s: np.ndarray) -> Tuple[float, Optional[list]]:
    """The sky level of a frame: the ``SKY_BLOCK_PERCENTILE``th percentile of the medians of a
    ``SKY_BLOCKS`` x ``SKY_BLOCKS`` grid of blocks. ``background`` (the frame median) is not the sky
    when a nebula or a star cloud covers most of the frame; the darkest blocks still are, and a block
    median ignores the stars in it. Returns ``(sky, [5th, 10th, 25th, 50th percentile])``."""
    a = np.asarray(img_s, np.float32)
    if a.ndim != 2 or min(a.shape) < SKY_BLOCKS * 4:
        v = float(np.median(a))
        return v, None
    bh, bw = a.shape[0] // SKY_BLOCKS, a.shape[1] // SKY_BLOCKS
    blocks = a[:bh * SKY_BLOCKS, :bw * SKY_BLOCKS].reshape(SKY_BLOCKS, bh, SKY_BLOCKS, bw)
    med = np.median(blocks.transpose(0, 2, 1, 3).reshape(SKY_BLOCKS * SKY_BLOCKS, bh * bw), axis=1)
    med = med[np.isfinite(med)]
    if med.size == 0:
        return float(np.median(a)), None
    pcts = [float(x) for x in np.percentile(med, [5, 10, 25, 50])]
    return float(np.percentile(med, SKY_BLOCK_PERCENTILE)), pcts


def compute_quality_metrics(img: np.ndarray, level: str = 'full',
                            advanced_metrics: bool = True,
                            frame_stats: Optional[FrameStatistics] = None,
                            existing_metrics: Optional[Dict] = None) -> Dict:
    """Comprehensive quality analysis with multiple metrics.

    ``level`` picks how much work to do -- one axis, three named points, no
    illegal combinations (replaces the old ``quick`` / ``gate_only`` bool
    pair):

    * ``'full'``   -- everything (default).
    * ``'quick'``  -- SNR-only score for the initial quality gate; no star
      detection, no sharpness/entropy/PSF work.
    * ``'gate'``   -- what ``quality_gate`` and the collection quality sweep
      consume (snr, star_count, contrast, dynamic_range, fwhm, score) but not
      the Laplacian/Brenner sharpness, multiscale-entropy, PSF-anisotropy or
      ellipticity work the sweep discards.

    ``advanced_metrics`` is orthogonal: the Strehl proxy, atmospheric
    dispersion and Zernike decomposition (all expensive per-star cutout work)
    run only when it is True *and* ``level != 'quick'``.

    All skipped keys are still present in the returned dict, set to 0.0, so
    callers reading them don't KeyError.

    Performance improvements vs original:
    - img_s cast to float32 once upfront — all downstream operations share
      the dtype without repeated implicit upcasting.
    - brightness derived from the already-computed p50 percentile — no
      separate np.median traversal.
    - Laplacian skips the per-call astype(float32) since img_s is already float32.
    - Dead elif/re-import branch for unavailable scipy removed — if the
      module-level import failed a per-call import will fail identically.
    - Return dict values explicitly cast to float to avoid returning numpy
      scalars, which can cause downstream serialisation surprises.
    """
    if level not in ('full', 'quick', 'gate'):
        raise ValueError(f"level must be 'full', 'quick' or 'gate', got {level!r}")

    _min_dim = min(img.shape)
    _ds = 4 if _min_dim >= 2048 else (2 if _min_dim >= 1024 else 1)
    # Cast to float32 once — shared by stats, percentile, and laplace below.
    img_s = (frame_stats.quality_sample if frame_stats is not None else
             (img[::_ds, ::_ds] if _ds > 1 else img).astype(np.float32))

    # Star detection on a 2x-downsampled image -- the matched-filter/SEP
    # convolution runs over the whole frame; half-res cuts that cost by 4x.
    # Coordinates are scaled back to full-res after detection.
    _star_ds = 2 if _min_dim >= 1500 else 1
    img_s_stars = img[::_star_ds, ::_star_ds] if _star_ds > 1 else img

    if existing_metrics is None:
        # All percentiles in one pass — p50 replaces a separate np.median call.
        # Percentiles and the median depend only on the multiset of values, not
        # their order (signed zeros aside, handled below), so the median runs in
        # place on the scratch copy the percentile call already partitioned
        # instead of partitioning a fresh copy; the MAD's deviations are built
        # and partitioned in the same buffer, in the same element order as
        # before. Same values exactly.
        _scratch = img_s.copy()
        p01, p50, p75, p95, p99 = np.percentile(
            _scratch, [1, 50, 75, 95, 99], overwrite_input=True)
        brightness = float(p50)  # median == p50, no extra traversal

        mean = float(np.mean(img_s))
        contrast = float(np.std(img_s))

        # MAD-based background/noise — single pass, no iterative sigma clipping.
        # 1.4826 * MAD is an unbiased estimator of Gaussian sigma.
        _bg_median = float(np.median(_scratch, overwrite_input=True))
        if _bg_median == 0.0:
            # The one order-dependent case: +0.0 and -0.0 compare equal, so which
            # one a partition lands on depends on the input order. Recompute on
            # the unpermuted data, as before, to keep the sign bit identical too.
            _bg_median = float(np.median(img_s))
        np.subtract(img_s, _bg_median, out=_scratch)
        np.abs(_scratch, out=_scratch)
        _bg_mad = float(np.median(_scratch, overwrite_input=True))
        del _scratch
        background = _bg_median
        noise = max(1.4826 * _bg_mad, 1e-6)
        snr = (p95 - background) / noise
        sky_level = _block_sky_level(img_s)[0]
    else:
        # Deferred completion runs on the same image as the gate pass. Reusing
        # these values avoids a second percentile/MAD/mean/std pass.
        brightness = float(existing_metrics['brightness'])
        mean = float(existing_metrics['mean'])
        contrast = float(existing_metrics['contrast'])
        snr = float(existing_metrics['snr'])
        background = float(existing_metrics['background'])
        noise = float(existing_metrics['noise'])
        p01 = float(existing_metrics['p01'])
        p50 = float(existing_metrics['p50'])
        p75 = float(existing_metrics['p75'])
        p95 = float(existing_metrics['p95'])
        p99 = float(existing_metrics['p99'])
        sky_level = float(existing_metrics.get('sky_level', background))

    # Star detection
    star_count = 0
    star_snr = 0.0
    sources_s = None
    fwhm = 0.0

    if existing_metrics is not None and existing_metrics.get('_star_sources') is not None:
        sources_s = existing_metrics['_star_sources'].copy()
        if _star_ds > 1:
            sources_s['xcentroid'] /= _star_ds
            sources_s['ycentroid'] /= _star_ds
        star_count = int(existing_metrics.get('star_count', len(sources_s)))
        star_snr = float(existing_metrics.get('star_snr', 0.0))
        # the gate pass stored it in full-resolution pixels; dividing it by _star_ds here
        # halved every completed frame's FWHM (what registration, weights, the frame report
        # and --auto read) on frames >= 1500 px
        fwhm = float(existing_metrics.get('fwhm', 0.0))
    elif level != 'quick':
        # matched-filter (the only detector) -- see detect_stars_auto's
        # docstring for why this must be the single dispatch point rather
        # than each call site picking its own backend.
        sources_s = detect_stars_auto(img_s_stars, noise, background=background)
        if sources_s is not None and len(sources_s) > 0:
            star_count = len(sources_s)
            star_snr = float(np.median(sources_s['peak'])) / (noise + 1e-12)

        # Last-resort fallback: pure-scipy local-maxima detection, no
        # dependency at all -- essentially unreachable now that
        # matched-filter (also no external dependency) is itself the
        # detect_stars_auto default, kept as a final safety net.
        if star_count == 0 and maximum_filter is not None:
            try:
                threshold = background + 5.0 * noise
                local_max = maximum_filter(img_s_stars, size=11)
                detected_peaks = (img_s_stars == local_max) & (img_s_stars > threshold)
                peak_ys, peak_xs = np.nonzero(detected_peaks)
                peak_vals = img_s_stars[peak_ys, peak_xs]
                order = np.argsort(peak_vals)[::-1]
                peak_ys = peak_ys[order]
                peak_xs = peak_xs[order]
                star_count = min(len(peak_ys), 500)
                if star_count > 0:
                    star_snr = float(np.median(peak_vals)) / (noise + 1e-12)
                    sources_s = np.zeros(star_count, dtype=[
                        ('ycentroid', np.float32),
                        ('xcentroid', np.float32),
                        ('peak', np.float32),
                    ])
                    sources_s['ycentroid'] = peak_ys[:star_count].astype(np.float32)
                    sources_s['xcentroid'] = peak_xs[:star_count].astype(np.float32)
                    sources_s['peak'] = peak_vals[order[:star_count]].astype(np.float32)
            except Exception:
                star_count = 0

        # FWHM on the full-resolution frame at the stars found on the reduced grid
        if star_count > 0 and sources_s is not None:
            fwhm = measure_fwhm_moments(img, sources_s, coord_scale=_star_ds)

    # Strehl proxy and atmospheric dispersion — expensive per-star cutout work;
    # only run when the caller opts in via advanced_metrics.
    strehl = 0.0
    dispersion_px = 0.0
    if advanced_metrics and level != 'quick' and star_count > 0 and sources_s is not None:
        fwhm_detect = fwhm / _star_ds if _star_ds > 1 else fwhm  # downsampled-space FWHM
        try:
            strehl = estimate_strehl_ratio(img_s_stars, sources_s, fwhm=fwhm_detect)
        except Exception:
            strehl = 0.0
        if img_s_stars.ndim == 3:
            try:
                dispersion_px = measure_atmospheric_dispersion(img_s_stars, sources_s)
            except Exception:
                dispersion_px = 0.0

    # Laplacian sharpness — img_s is already float32, no cast needed.
    sharpness = 0.0
    if level != 'gate' and laplace is not None:
        try:
            sharpness = float(np.var(laplace(img_s)))
        except Exception:
            sharpness = 0.0

    # Brenner gradient sharpness — noise-robust complement to Laplacian.
    brenner = 0.0
    if level != 'gate':
        try:
            brenner = compute_brenner_sharpness(img_s)
        except Exception:
            brenner = 0.0

    # Wavelet multi-scale entropy ratio — captures seeing quality independently of SNR.
    wavelet_entropy_ratio = 0.0
    if level == 'full':
        try:
            wavelet_entropy_ratio = compute_multiscale_entropy(img_s)
        except Exception:
            wavelet_entropy_ratio = 0.0

    # PSF anisotropy — ellipticity and PA scatter from SEP semi-axes.
    psf_ellipticity = 0.0
    psf_pa_scatter = 0.0
    psf_anisotropy_type = 'isotropic'
    ellipticity = 0.0
    if level == 'full' and sources_s is not None and len(sources_s) > 0:
        try:
            psf_ellipticity, psf_pa_scatter, psf_anisotropy_type = measure_psf_anisotropy(sources_s)
        except Exception:
            _log.debug("compute_quality_metrics: ignored error", exc_info=True)
        # Star ellipticity: median(1 - b/a) for SEP sources; median|roundness1| for DAO
        try:
            if 'a' in sources_s.dtype.names and 'b' in sources_s.dtype.names:
                a_vals = np.asarray(sources_s['a'], dtype=np.float64)
                b_vals = np.asarray(sources_s['b'], dtype=np.float64)
                valid = a_vals > 0
                if valid.sum() > 0:
                    ellipticity = float(np.median(1.0 - b_vals[valid] / a_vals[valid]))
            elif 'roundness1' in sources_s.dtype.names:
                ellipticity = float(np.median(np.abs(sources_s['roundness1'])))
        except Exception:
            ellipticity = 0.0

    # Zernike PSF decomposition — optical aberration fingerprint.
    zernike_result: Dict = {}
    if advanced_metrics and level != 'quick' and star_count > 0 and sources_s is not None:
        try:
            zernike_result = decompose_psf_zernike(img_s_stars, sources_s)
        except Exception:
            zernike_result = {}

    # Composite quality score (0–100 range).
    # Normalisation targets realistic single-frame values:
    #   SNR ~2 = good sky-limited frame; FWHM ~4px = good seeing (gentle penalty above that).
    if existing_metrics is not None:
        score = float(existing_metrics['score'])
    elif level == 'quick':
        # SNR-only score for the initial quality gate (no star detection overhead)
        score = min(max(snr / 2.0, 0.01), 1.0) * 100.0
    else:
        star_factor = min(star_count / 50.0, 1.0) if star_count > 0 else 0.01
        snr_factor = min(snr / 2.0, 1.0) if snr > 0 else 0.01
        fwhm_factor = (
            max(0.1, 1.0 / (1.0 + max(0.0, fwhm - 2.0) ** 2 * 0.02))
            if fwhm > 0 else 1.0
        )
        score = snr_factor * star_factor * fwhm_factor * 100.0

    # Star positions were detected on the downsampled img_s_stars grid;
    # rescale to full-resolution pixel coordinates before returning. FWHM is
    # already in full-resolution pixels; strehl/dispersion/ellipticity/
    # zernike consumers above this point used the still-downsampled sources_s
    # against the still-downsampled img_s_stars, so they stay internally
    # consistent -- this rescale only affects what callers outside this
    # function see (match_stars_affine, score_registration_residuals), which
    # need full-res coordinates to compare against full-res shifts/images.
    if sources_s is not None and _star_ds > 1:
        sources_s = sources_s.copy()
        sources_s['xcentroid'] = sources_s['xcentroid'] * _star_ds
        sources_s['ycentroid'] = sources_s['ycentroid'] * _star_ds

    return {
        'brightness': brightness,
        'mean': mean,
        'contrast': contrast,
        'snr': float(snr),
        'star_count': star_count,
        'star_snr': float(star_snr),
        'sharpness': sharpness,
        'brenner': float(brenner),
        'wavelet_entropy_ratio': float(wavelet_entropy_ratio),
        'fwhm': fwhm,
        'background': float(background),
        'sky_level': float(sky_level),
        'noise': float(noise),
        'score': float(score),
        'p01': float(p01),
        'p50': float(p50),
        'p75': float(p75),
        'p95': float(p95),
        'p99': float(p99),
        'dynamic_range': float(p99 - p01),
        'strehl': float(strehl),
        'dispersion_px': float(dispersion_px),
        'psf_ellipticity': float(psf_ellipticity),
        'psf_pa_scatter': float(psf_pa_scatter),
        'psf_anisotropy_type': psf_anisotropy_type,
        'ellipticity': float(ellipticity),
        'zernike_rms': float(zernike_result.get('zernike_rms', 0.0)),
        'zernike_defocus': float(zernike_result.get('zernike_defocus', 0.0)),
        'zernike_astig': float(zernike_result.get('zernike_astig', 0.0)),
        'zernike_coma': float(zernike_result.get('zernike_coma', 0.0)),
        'zernike_spherical': float(zernike_result.get('zernike_spherical', 0.0)),
        '_star_sources': sources_s,
    }


def complete_quality_metrics(img: np.ndarray, metrics: Dict,
                             advanced_metrics: bool = True) -> Dict:
    """Add diagnostics omitted by the Phase 1 gate pass.

    The gate pass deliberately avoids expensive sharpness, PSF and wavelet
    diagnostics for frames that may be rejected.  Reusing this helper after
    ``quality_gate`` keeps the public full-metrics API unchanged while making
    the normal pipeline pay for diagnostics only on accepted frames.
    """
    diagnostics = compute_quality_metrics(
        img, level='full', advanced_metrics=advanced_metrics,
        existing_metrics=metrics)
    metrics.update(diagnostics)
    return metrics
