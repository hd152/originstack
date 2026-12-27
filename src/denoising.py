"""Denoising and image processing: curvelet/wavelet, ACDNR, bilateral, anisotropic, arcsinh."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import ndimage

from src import wavelet
from src.astro_math import clipped_median_std
from src.background import (
    _estimate_sky_sigma,
    _gaussian_blur,
    gaussian_filter_ds,
)
from src.debayer import luminance
from src.models import Config
from src.utils import get_logger, safe_print

_log = get_logger()

# Optional native (Rust) kernels — graceful degradation to numpy if absent.
try:
    import astro_native as _native
    _HAS_NATIVE = True
except Exception:
    _native = None
    _HAS_NATIVE = False


def _bayesshrink_threshold(coeffs: np.ndarray, sigma_noise: float) -> float:
    """BayesShrink adaptive threshold for one wavelet subband.

    Estimates the signal standard deviation from the observed subband variance
    minus the noise variance and computes T = sigma_noise² / sigma_signal.
    This per-subband threshold adapts naturally: high-noise subbands (e.g.
    finest detail levels of a faint stack) receive a larger threshold and are
    smoothed more aggressively, while signal-rich subbands (coarser scales
    with nebula structure) receive a smaller threshold that preserves detail.

    Returns ``inf`` for subbands that appear to be pure noise (signal variance
    <= 0), causing all coefficients to be zeroed via soft thresholding.
    """
    sigma_sq_y = float(np.mean(coeffs ** 2))
    sigma_sq_s = max(sigma_sq_y - sigma_noise ** 2, 0.0)
    if sigma_sq_s < 1e-30:
        return float('inf')
    return sigma_noise ** 2 / np.sqrt(sigma_sq_s)




def _band_noise_sigma(coeffs: np.ndarray, mult: float, floor: float) -> float:
    """Noise sigma of one wavelet subband: ``MAD / 0.6745`` of its own coefficients
    (Johnstone & Silverman 1997, level-dependent thresholds for correlated noise).

    ``floor`` is the white-noise value (finest diagonal band) already scaled by ``mult``:
    correlation only moves noise power into other bands, and signal in a band can only
    inflate its MAD, so a band that reads below the floor is a small-sample accident, not
    quieter noise. MAD of a signal-rich band over-reads slightly (more shrinkage there);
    ``_bayesshrink_threshold`` then sees a smaller signal variance, which errs towards
    smoothing rather than towards leaving noise.
    """
    mad = float(np.median(np.abs(coeffs - np.median(coeffs)))) / 0.6745
    return max(mad * mult, floor)


def noise_rel_from_coverage(coverage: np.ndarray) -> np.ndarray:
    """Relative noise sigma of a mean stack from the per-pixel count of frames behind it:
    ``sqrt(max_count / count)`` (1 where the stack is deepest, 1.41 where half the frames
    reach). ``--full-field`` extends the stack past the common crop into rims covered by fewer
    frames, which are correspondingly noisier."""
    cov = np.maximum(np.asarray(coverage, dtype=np.float64), 1.0)
    return np.sqrt(cov.max() / cov).astype(np.float32)


def noise_flatten(img: np.ndarray, rel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Make the noise uniform before a denoiser that assumes one global sigma.

    ``img`` is (H, W, C) and ``rel`` (H, W) the relative noise sigma. Each channel is divided by
    ``rel`` about its median (an arbitrary constant: ``noise_restore`` undoes it exactly), so a
    rim that is 1.4x noisier looks like the rest to the denoiser instead of being under-smoothed
    (a global sigma, set by the deep centre) and left speckled. Returns ``(flat, pedestal)``."""
    ped = np.median(img.reshape(-1, img.shape[2]), axis=0).astype(np.float32)
    inv = (1.0 / rel).astype(np.float32)[:, :, None]
    return (ped + (img - ped) * inv).astype(np.float32), ped


def noise_restore(flat: np.ndarray, rel: np.ndarray, pedestal: np.ndarray) -> np.ndarray:
    """Inverse of ``noise_flatten`` (after the denoiser has run on the flattened image)."""
    return (pedestal + (flat - pedestal) * rel.astype(np.float32)[:, :, None]).astype(np.float32)


def _structure_tensor_coherence(plane: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Local structure-tensor coherence, ``(lambda1-lambda2)/(lambda1+lambda2)``
    of the Gaussian-windowed gradient outer-product tensor. Near 1 on a
    straight edge/filament (one dominant local gradient direction), near 0
    on isotropic structure (noise, point-like blobs, flat sky) -- the
    standard anisotropy measure ``anisotropic_diffusion`` doesn't compute
    explicitly (it diffuses by a conductance function of gradient
    *magnitude* alone, not orientation coherence).
    """
    gy, gx = np.gradient(plane.astype(np.float64))
    jxx = _gaussian_blur(gx * gx, sigma)
    jyy = _gaussian_blur(gy * gy, sigma)
    jxy = _gaussian_blur(gx * gy, sigma)
    trace = jxx + jyy
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4 * jxy ** 2, 0.0))
    lam1 = 0.5 * (trace + disc)
    lam2 = 0.5 * (trace - disc)
    denom = lam1 + lam2
    coherence = np.where(denom > 1e-12, (lam1 - lam2) / np.maximum(denom, 1e-12), 0.0)
    return np.clip(coherence, 0.0, 1.0)


def _resize_to(arr: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    if arr.shape == shape:
        return arr
    zy, zx = shape[0] / arr.shape[0], shape[1] / arr.shape[1]
    return ndimage.zoom(arr, (zy, zx), order=1)


# Grid shifts (rows, cols) of the cycle-spun wavelet denoiser, in the order they are added:
# spread over the 16 px period of the 4-level decimated transform.
_CYCLE_SHIFTS = [(0, 0), (2, 1), (1, 3), (3, 2), (4, 2), (2, 6), (6, 4), (5, 7)]

# Grid shifts the chroma planes are averaged over (cycle spinning across the 16 px period of the
# 4-level transform; the band thresholds are computed once, on the unshifted plane). bior1.3
# synthesises with a box filter, and the doubled chroma threshold leaves the coarse chroma bands
# little but the approximation: a single pass rebuilt the colour of a small, strongly coloured
# source as flat 16 px blocks (blue squares around nn-starless leftovers on an Eagle stack; shifts
# of a few px, ``_CYCLE_SHIFTS``, did not remove them). 8 shifts, every row and column offset
# different and odd ones among them (multiples of 4 left the 4 px grid of the zeroed fine bands):
# squares gone, sky chroma noise 10.2 -> 8.7 (16 shifts 8.67), +1.7 s on a 5.4 MP frame.
_CHROMA_SHIFTS = [(0, 0), (3, 10), (6, 4), (9, 14), (12, 8), (15, 2), (2, 13), (5, 7)]
_CHROMA_SPINS = 8


def directional_wavelet_denoise(img: np.ndarray, levels: int = 4,
                                chroma_factor: float = 2.0,
                                star_mask: Optional[np.ndarray] = None,
                                protect_strength: float = 0.6,
                                coherence_sigma: float = 1.5,
                                variance_stabilize: bool = False,
                                band_sigma: bool = True,
                                cycle_spins: int = 1) -> np.ndarray:
    """Directional (curvelet/shearlet-*inspired*) adaptive wavelet
    denoising -- ``--denoiser curvelet``.

    Plain BayesShrink (the plain BayesShrink wavelet denoiser (this function at ``protect_strength=0``)) applies one threshold
    per wavelet subband uniformly across the whole plane: isotropic in
    space. Curvelets/shearlets instead use genuinely directional basis
    functions, so elongated structure (nebula filaments, galaxy arms)
    survives thresholding better than an isotropic wavelet basis naturally
    allows. This function approximates that practical benefit WITHOUT
    implementing a full ridgelet/Radon-based transform or a perfect-
    reconstruction directional filter bank: it computes a per-pixel
    structure-tensor coherence map (``_structure_tensor_coherence`` -- near
    1 on a straight edge/filament, near 0 on isotropic noise or point-like
    blobs), resizes it to match each decomposition level's detail-subband
    resolution, and locally *reduces* the BayesShrink threshold wherever
    coherence is high -- still this project's own validated wavelet
    transform and per-subband noise estimate (``_bayesshrink_threshold``),
    just made spatially adaptive instead of one scalar per subband.

    Deliberately NOT named a claim of implementing curvelets/shearlets
    themselves -- named for the practical goal it approximates. Applied to
    luma only (chroma channels get uniform BayesShrink, averaged over
    ``_CHROMA_SHIFTS`` -- chroma structure isn't what this is meant to protect).

    ``protect_strength``: 0 = falls back to plain uniform BayesShrink
    (protection off); clamped to at most 0.95 so even maximally-coherent
    pixels retain a little thresholding (a thin linear artifact -- a
    satellite trail sliver, a hot column -- is also "coherent" by this
    measure, and shouldn't pass through completely untouched).

    ``variance_stabilize`` applies a generalized Anscombe transform to the
    luma plane before thresholding and inverts it after (luma only: it's the
    plane whose noise is genuinely photon-limited, which is what the
    Poisson+Gaussian model behind the transform assumes).

    ``band_sigma`` estimates the noise of every subband (level x orientation)
    from that band's own MAD (``_band_noise_sigma``) instead of reusing the
    finest diagonal band's value for all of them. That reuse is right only for
    white noise; stacks carry correlated noise (resampling, debayering: lag-1
    correlation ~0.4 on Origin stacks), whose power sits in the coarser bands,
    so the one sigma under-thresholded them. ``False`` restores the single sigma.

    ``cycle_spins`` > 1 averages the result over that many grid shifts of the input (cycle
    spinning, Coifman & Donoho 1995): a decimated wavelet transform is not shift-invariant, so a
    single pass leaves a blocky texture tied to its grid, which the average removes. Costs
    ``cycle_spins`` times the time; 4 shifts cut sky noise a further 4-7% on synthetic scenes but only
    0.3% on a real Pleiades crop. 1 is the plain single pass, bit-identical to before.
    """
    n_spin = int(np.clip(cycle_spins, 1, len(_CYCLE_SHIFTS)))
    if n_spin > 1:
        acc = np.zeros(img.shape, dtype=np.float64)
        for dy, dx in _CYCLE_SHIFTS[:n_spin]:
            shifted = np.roll(img, (dy, dx), axis=(0, 1))
            out = directional_wavelet_denoise(
                shifted, levels, chroma_factor, None, protect_strength, coherence_sigma,
                variance_stabilize, band_sigma, 1)
            acc += np.roll(out, (-dy, -dx), axis=(0, 1))
        result = (acc / n_spin).astype(np.float32)
        if star_mask is not None:
            mask3 = star_mask[:, :, np.newaxis]
            result = (result * (1.0 - mask3) + img.astype(np.float64) * mask3).astype(np.float32)
        return result
    h, w = img.shape[0], img.shape[1]
    src = img.astype(np.float64)
    protect_strength = float(np.clip(protect_strength, 0.0, 0.95))

    Y  =  0.29900 * src[:, :, 0] + 0.58700 * src[:, :, 1] + 0.11400 * src[:, :, 2]
    Cb = -0.16875 * src[:, :, 0] - 0.33126 * src[:, :, 1] + 0.50000 * src[:, :, 2]
    Cr =  0.50000 * src[:, :, 0] - 0.41869 * src[:, :, 1] - 0.08131 * src[:, :, 2]

    coherence = _structure_tensor_coherence(Y, sigma=coherence_sigma)
    if variance_stabilize:
        # Stabilise first: the coherence map is computed on the raw luma so
        # the structure test isn't distorted by the transform's compression.
        gain, sigma_ro = _estimate_noise_level_function(Y)

    def _denoise_plane(plane, chroma_mult, use_coherence, thresholds=None):
        """``thresholds``: a list to reuse (filled on the first call) -- the band statistics
        of a grid-shifted copy are the same, and they are most of the cost."""
        max_level = wavelet.dwt_max_level(min(plane.shape))
        use_levels = min(levels, max_level)
        if use_levels < 1:
            return plane
        coeffs = wavelet.wavedec2(plane, use_levels)
        reuse = bool(thresholds)
        if not reuse:
            sigma_noise = np.median(np.abs(coeffs[-1][-1])) / 0.6745
            sigma_noise = max(sigma_noise * chroma_mult, 1e-12)

        new_coeffs = [coeffs[0]]
        k = 0
        for detail_level in coeffs[1:]:
            new_detail = []
            for d in detail_level:
                if reuse:
                    base_threshold = thresholds[k]
                else:
                    sigma_band = (_band_noise_sigma(d, chroma_mult, sigma_noise)
                                  if band_sigma else sigma_noise)
                    base_threshold = _bayesshrink_threshold(d, sigma_band)
                    if thresholds is not None:
                        thresholds.append(base_threshold)
                k += 1
                if use_coherence and np.isfinite(base_threshold):
                    coh = _resize_to(coherence, d.shape)
                    local_threshold = np.maximum(
                        base_threshold * (1.0 - protect_strength * coh), 0.0)
                else:
                    local_threshold = base_threshold
                new_detail.append(wavelet.soft_threshold(d, local_threshold))
            new_coeffs.append(tuple(new_detail))
        return wavelet.waverec2(new_coeffs)[:h, :w]

    if variance_stabilize:
        Y_d = _inverse_generalized_anscombe(
            _denoise_plane(_generalized_anscombe(np.maximum(Y, 0.0), gain, sigma_ro),
                           1.0, True), gain, sigma_ro)
    else:
        Y_d = _denoise_plane(Y, 1.0, True)

    def _denoise_chroma(plane):
        acc = np.zeros_like(plane)
        thresholds: list = []
        for dy, dx in _CHROMA_SHIFTS[:_CHROMA_SPINS]:
            out = _denoise_plane(np.roll(plane, (dy, dx), axis=(0, 1)), chroma_factor, False,
                                 thresholds)
            acc += np.roll(out, (-dy, -dx), axis=(0, 1))
        return acc / _CHROMA_SPINS

    Cb_d = _denoise_chroma(Cb)
    Cr_d = _denoise_chroma(Cr)

    R = Y_d + 1.40200 * Cr_d
    G = Y_d - 0.34414 * Cb_d - 0.71414 * Cr_d
    B = Y_d + 1.77200 * Cb_d
    result = np.stack([R, G, B], axis=2)

    if star_mask is not None:
        mask3 = star_mask[:, :, np.newaxis]
        result = result * (1.0 - mask3) + src * mask3

    return result.astype(np.float32)


def _estimate_noise_level_function(plane: np.ndarray, tile: int = 16) -> Tuple[float, float]:
    """Estimate an approximate (gain, read_noise_sigma) pair from the
    plane's own local mean-variance relationship (a lightweight photon
    transfer curve fit), so the generalized Anscombe transform below
    doesn't need the caller to supply exact sensor calibration data.

    Splits the plane into tiles, takes each tile's (mean, variance) as one
    sample, and fits ``variance ~= (1/gain) * mean + read_noise_sigma^2`` by
    least squares restricted to the lower half of tiles by mean brightness
    -- background-dominated tiles follow the shot-noise relationship;
    star/nebula-structure tiles have inflated variance from real signal,
    not noise, and would bias the fit if included.
    """
    h, w = plane.shape
    ny, nx = h // tile, w // tile
    if ny * nx < 10:
        return 1.0, 0.0  # too few tiles to fit -- identity-ish transform

    # Vectorized block-reduce: crop to the largest exact-multiple-of-tile
    # region (a trailing partial-tile strip, if any, is dropped -- same
    # effect as the plain Python double loop this replaced, which skipped
    # any undersized trailing patch via a size check), then reshape to
    # (ny, tile, nx, tile) and reduce over the two tile axes in one call --
    # no per-tile Python loop over what can be thousands of tiles on a
    # full-resolution frame.
    cropped = plane[:ny * tile, :nx * tile]
    blocks = cropped.reshape(ny, tile, nx, tile)
    means_arr = blocks.mean(axis=(1, 3)).ravel()
    varis_arr = blocks.var(axis=(1, 3)).ravel()
    order = np.argsort(means_arr)
    means_arr, varis_arr = means_arr[order], varis_arr[order]
    cut = max(10, len(means_arr) // 2)
    m_bg, v_bg = means_arr[:cut], varis_arr[:cut]
    if np.ptp(m_bg) < 1e-6:
        return 1.0, float(max(np.median(v_bg), 0.0))

    slope, intercept = np.polyfit(m_bg, v_bg, 1)
    gain = 1.0 / max(slope, 1e-6)
    read_var = max(intercept, 0.0)
    return gain, float(np.sqrt(read_var))


def _generalized_anscombe(x: np.ndarray, gain: float, sigma: float) -> np.ndarray:
    """Forward generalized Anscombe transform: maps a Poisson(shot noise,
    scaled by ``gain``) + Gaussian(``sigma``) signal to one with
    approximately unit variance everywhere, regardless of brightness --
    the assumption BayesShrink's single per-subband threshold estimate
    (from the finest detail subband's MAD) actually needs to hold.
    """
    return (2.0 / gain) * np.sqrt(np.maximum(gain * x + 0.375 * gain ** 2 + sigma ** 2, 0.0))


def _inverse_generalized_anscombe(z: np.ndarray, gain: float, sigma: float) -> np.ndarray:
    """Algebraic (exact-inverse-of-the-forward-map) inverse of
    ``_generalized_anscombe``. Not the "optimal unbiased inverse" (Makitalo
    & Foi 2011), which needs a precomputed correction table -- the plain
    algebraic inverse is a standard, simpler approximation, adequate at
    the moderate-to-high SNR this pipeline's stacked images sit at, with a
    small known bias only at very low counts (per the same literature).
    """
    return ((z * gain / 2.0) ** 2 - 0.375 * gain ** 2 - sigma ** 2) / gain


def bilateral_denoise(img: np.ndarray, sigma_color: Optional[float] = None,
                      sigma_space: float = 3.0) -> np.ndarray:
    """Edge-preserving bilateral filter denoising (second-pass after wavelet).

    Each output pixel is a Gaussian-weighted average of neighbours that are
    close in *both* space (sigma_space pixels) and value (sigma_color ADU).
    Unlike NLM, the weight of each neighbour is determined independently, so
    there is no "patch pool" whose size varies across the image.  The result
    is spatially uniform: sky noise is reduced by the same factor everywhere
    regardless of whether the pixel sits in open sky or in a gap between
    nebula structures.

    sigma_color:  Value similarity scale in ADU.  Pixels differing by more
                  than ~2xsigma_color are not mixed.  If None (default) it
                  is auto-estimated from the sky noise via adjacent-pixel diffs.
                  A good manual range is 1-5x the stack sky noise.
    sigma_space:  Spatial smoothing radius in pixels (default 3.0).  Larger
                  values smooth over bigger areas but are slower.
    """
    img_max = float(img.max())
    if img_max < 1e-12:
        return img

    if sigma_color is None:
        sigma_color = _estimate_sky_sigma(img)
    sigma_color = float(sigma_color)

    # Neighbourhood radius derived from sigma_space (was cv2's d=-1 auto rule);
    # clamped to avoid extreme runtimes on large sigma_space values.
    radius = min(int(round(3.0 * sigma_space)), 10)  # max 21x21 window

    img_f32 = img.astype(np.float32)
    if _HAS_NATIVE and hasattr(_native, 'bilateral_filter'):
        try:
            return np.asarray(_native.bilateral_filter(
                np.ascontiguousarray(img_f32), sigma_color, float(sigma_space), radius))
        except Exception:
            _log.debug("bilateral_denoise: ignored error", exc_info=True)
    return _bilateral_filter_numpy(img_f32, sigma_color, float(sigma_space), radius)


def _bilateral_filter_numpy(img: np.ndarray, sigma_color: float, sigma_space: float,
                            radius: int) -> np.ndarray:
    """Joint (colour-space) bilateral filter, pure numpy -- native Rust dispatch
    happens one level up in ``bilateral_denoise``. Vectorised over the whole
    image per kernel tap ((2*radius+1)^2 iterations, each an O(H*W*C) numpy op)
    rather than a per-pixel python loop -- the same tap-loop pattern as the
    Malvar debayer's numpy fallback, just with a runtime-sized window instead
    of a fixed 5x5. The colour-similarity weight uses the joint Euclidean
    distance across all 3 channels per neighbour (like cv2.bilateralFilter's
    multi-channel mode), not independent per-channel weights, so it doesn't
    introduce colour fringing at edges.
    """
    H, W, C = img.shape
    img64 = img.astype(np.float64)
    padded = np.pad(img64, ((radius, radius), (radius, radius), (0, 0)), mode='reflect')

    acc = np.zeros((H, W, C), dtype=np.float64)
    wsum = np.zeros((H, W), dtype=np.float64)
    inv_2s2 = 1.0 / (2.0 * sigma_space * sigma_space)
    inv_2c2 = 1.0 / (2.0 * sigma_color * sigma_color)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            neighbor = padded[radius + dy:radius + dy + H, radius + dx:radius + dx + W, :]
            spatial_w = np.exp(-(dy * dy + dx * dx) * inv_2s2)
            color_dist2 = np.sum((neighbor - img64) ** 2, axis=-1)
            w = spatial_w * np.exp(-color_dist2 * inv_2c2)
            acc += neighbor * w[:, :, np.newaxis]
            wsum += w

    return (acc / np.maximum(wsum[:, :, np.newaxis], 1e-12)).astype(np.float32)


def acdnr_denoise(img: np.ndarray, smoothing_sigma: float = 1.5,
                  contrast_k: float = 3.0, chroma_factor: float = 2.0,
                  star_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Adaptive Contrast-based Denoising with Noise Reduction (ACDNR-style).

    Computes a per-pixel adaptive weight from local luminance contrast relative
    to the sky-noise level::

        w(x,y) = exp(-0.5 * (contrast(x,y) / (k * sigma_noise))^2)

    where ``contrast(x,y) = |luma(x,y) - gaussian_smooth(luma, sigma)|``.

    Pixels in flat sky regions (contrast << k·σ) receive w ≈ 1 and are
    fully smoothed.  Pixels near nebula filaments or galaxy edges (contrast >>
    k·σ) receive w ≈ 0 and are left unchanged.  The transition is controlled
    by ``contrast_k``: smaller values smooth more structure aggressively;
    larger values restrict smoothing to featureless sky only.

    Chroma channels (Cb/Cr) use the same luma-derived contrast mask but with
    a higher effective threshold (k * chroma_factor), so colour speckle in the
    sky background is always removed more aggressively than luma detail.

    Args:
        img:             Float32 stacked image (H, W, 3).
        smoothing_sigma: Gaussian σ for contrast detection and smoothing
                         (default 1.5 px).  Larger values remove coarser
                         spatial noise but blur fine structure.
        contrast_k:      Noise-sigma multiplier for the contrast threshold
                         (default 3.0).  Lower → more aggressive; higher →
                         sky-only smoothing.
        chroma_factor:   Chroma channels use k * chroma_factor as threshold
                         (default 2.0), making them 2× more aggressively
                         denoised than luma.
        star_mask:       Optional float mask (0–1, 1 = star core).  Star
                         pixels are blended back from the original.

    Returns:
        Denoised float32 image (H, W, 3).
    """
    src = img.astype(np.float64)

    luma = (0.29900 * src[:, :, 0] + 0.58700 * src[:, :, 1]
            + 0.11400 * src[:, :, 2])

    sigma_noise = float(_estimate_sky_sigma(img))
    if sigma_noise < 1e-10:
        return img.copy()

    # Local contrast map at the smoothing scale
    smooth_luma = _gaussian_blur(luma, smoothing_sigma)
    contrast = np.abs(luma - smooth_luma)

    # YCbCr split (same BT.601 coefficients as the other denoisers)
    Y  =  0.29900 * src[:, :, 0] + 0.58700 * src[:, :, 1] + 0.11400 * src[:, :, 2]
    Cb = -0.16875 * src[:, :, 0] - 0.33126 * src[:, :, 1] + 0.50000 * src[:, :, 2]
    Cr =  0.50000 * src[:, :, 0] - 0.41869 * src[:, :, 1] - 0.08131 * src[:, :, 2]

    # Adaptive weights: Gaussian decay around the noise threshold
    luma_thr   = max(contrast_k * sigma_noise, 1e-12)
    chroma_thr = max(contrast_k * sigma_noise * max(chroma_factor, 1.0), 1e-12)
    luma_w   = np.exp(-0.5 * (contrast / luma_thr)   ** 2)
    chroma_w = np.exp(-0.5 * (contrast / chroma_thr) ** 2)

    # Smooth each YCbCr plane, then adaptively blend
    Y_smooth  = _gaussian_blur(Y,  smoothing_sigma)
    Cb_smooth = _gaussian_blur(Cb, smoothing_sigma)
    Cr_smooth = _gaussian_blur(Cr, smoothing_sigma)

    Y_d  = luma_w   * Y_smooth  + (1.0 - luma_w)   * Y
    Cb_d = chroma_w * Cb_smooth + (1.0 - chroma_w) * Cb
    Cr_d = chroma_w * Cr_smooth + (1.0 - chroma_w) * Cr

    # YCbCr → RGB
    R = Y_d + 1.40200 * Cr_d
    G = Y_d - 0.34414 * Cb_d - 0.71414 * Cr_d
    B = Y_d + 1.77200 * Cb_d
    result = np.stack([R, G, B], axis=2)

    if star_mask is not None:
        mask3 = star_mask[:, :, np.newaxis]
        result = result * (1.0 - mask3) + src * mask3

    return result.astype(np.float32)


def reduce_chroma_noise(img: np.ndarray, sigma: float = 2.0,
                        sigma_large: float = 0.0,
                        large_strength: float = 0.7,
                        star_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Remove chroma (color) noise from sky background using luminance-protected smoothing.

    Stars and bright objects are masked out before the blur so their chroma
    never bleeds into surrounding pixels (which caused the halos/streaks in the
    naive approach).  Only dark background pixels contribute to, and receive,
    the smoothed chroma.  Stars/objects get their original chroma back exactly.

    Algorithm:
      1. Compute luminance and sigma-clipped sky statistics.
      2. Build a soft sky-mask (1 = background, 0 = star/bright object).
      3. For each channel: blur (chroma * sky_mask) and normalise by
         blurred(sky_mask) - this is a masked/weighted Gaussian that cannot
         receive contamination from bright pixels.
      4. Reconstruct: sky pixels use smooth chroma, bright pixels use original.

    ``star_mask`` (optional): a real per-pixel star-PSF mask (e.g. from
    ``generate_star_mask``, 1 = star core, smooth falloff). When given, this
    replaces the luminance-threshold heuristic for what counts as "protected"
    -- the heuristic flags *any* pixel brighter than sky+3sigma, which for a
    galaxy or bright nebula target means the entire object is treated as one
    giant protected star and never receives chroma smoothing at all (visible
    as an under-denoised speckled/mottled texture across the whole target,
    while the surrounding sky is clean). A real star mask only protects
    actual point sources, so extended structure still gets smoothed.
    """
    lum = luminance(img).astype(np.float64)

    if star_mask is not None:
        protect = np.clip(np.asarray(star_mask, dtype=np.float64), 0.0, 1.0)
    else:
        # Sky statistics: sigma-clipped to exclude stars, so protect ramp is
        # correctly calibrated even when background extraction has clipped the
        # sky to >=0 (which makes lum[lum <= median] a list of exact zeros ->
        # std=0 -> protect_range~epsilon -> every non-zero pixel treated as a star ->
        # chroma NR silently disabled for all sky pixels).
        sky_med, sky_std = map(float, clipped_median_std(lum, sigma=3.0, maxiters=5))
        # If std is still near zero (e.g., all sky is exactly 0), estimate from
        # the non-zero pixels which represent the positive half of the noise dist.
        # Their std ~= 0.603*sigma_sky, so scale up to recover the true noise level.
        if sky_std < 0.5:
            pos = lum[lum > 0]
            if pos.size > 100:
                sky_std = float(clipped_median_std(pos, sigma=3.0, maxiters=3)[1]) / 0.603  # half-normal correction

        # protect = 0 -> sky (smooth), protect = 1 -> star (leave alone)
        # Ramp from sky_med to sky_med + 3*sky_std
        protect_range = max(3.0 * sky_std, np.finfo(np.float64).eps)
        protect = np.clip((lum - sky_med) / protect_range, 0.0, 1.0)
    sky_mask = 1.0 - protect  # float [0,1]

    result = np.empty_like(img, dtype=np.float64)
    blurred_weight = _gaussian_blur(sky_mask, sigma)
    safe_weight = np.maximum(blurred_weight, 1e-9)

    # Optional coarse pass — smooths medium-scale colour blotches (walking /
    # chroma-noise mottle, tens of px) that the fine pass leaves untouched.
    # Same object masking, so star/galaxy colour is preserved; only sky chroma
    # is flattened, blended in by large_strength.
    do_large = sigma_large > 0.0
    if do_large:
        weight_large = np.maximum(
            gaussian_filter_ds(sky_mask, sigma=sigma_large), 1e-9)
        blend_large = np.clip(sky_mask * float(large_strength), 0.0, 1.0)

    for c in range(img.shape[2]):
        chroma = img[:, :, c].astype(np.float64) - lum
        # Weighted blur: star pixels contribute 0, background contributes 1
        smooth_chroma = _gaussian_blur(chroma * sky_mask, sigma) / safe_weight
        # Stars keep original chroma; background gets smoothed chroma
        out_chroma = chroma * protect + smooth_chroma * sky_mask
        if do_large:
            coarse = (gaussian_filter_ds(out_chroma * sky_mask,
                                         sigma=sigma_large) / weight_large)
            out_chroma = out_chroma * (1.0 - blend_large) + coarse * blend_large
        result[:, :, c] = lum + out_chroma

    # No non-negativity clip: this runs right after background extraction, which
    # centres the sky on zero, and the sky pedestal that keeps noise above zero is
    # applied later. Clipping here half-wave-rectifies the sky noise (50% exact
    # zeros + positive spikes) -- the stretch then renders the spikes as white dots.
    return result.astype(np.float32)


def generalized_hyperbolic_stretch(
        img: np.ndarray,
        b: float = 8.0,
        SP: float = 0.15,
        LP: float = 0.0,
        HP: float = 0.95,
        black_point: Optional[float] = None,
        white_point: Optional[float] = None) -> np.ndarray:
    """Generalized Hyperbolic Stretch (GHS) for galaxy/nebula imaging.

    The state-of-the-art stretch algorithm for deep-sky display.  Unlike the
    classic arcsinh stretch (which applies a fixed symmetric curve), GHS gives
    independent control over four parameters that together handle the extreme
    dynamic range in galaxy images:

    b  — Stretch factor.  0 = linear; 5 = moderate; 8–12 = galaxy-optimised.
         Higher values push faint outer spiral arms and dust lanes into the
         displayable range while compressing the bright nucleus.
    SP — Symmetry Point [0–1 normalised].  The pivot of the stretch: the curve
         applies equal emphasis to data above and below SP.  Setting SP well
         below the galaxy core (0.10–0.20) lifts faint outer structure
         disproportionately relative to the bright inner regions — exactly what
         is needed for objects like M64 where the outer arms are orders of
         magnitude fainter than the nucleus.
    LP — Linear Point [0–1].  Black-point cut-in: values ≤ LP map to 0.
         All normalised sky noise below LP is clipped to black.  Typical: 0–0.05.
    HP — Highlights Protection [0–1].  Values ≥ HP map to 1.  Protects the
         bright nucleus and star cores from blowing out to pure white while the
         faint outer arms are being stretched into visibility.  Typical: 0.85–0.98.

    The image is normalised via the same sigma-clipped sky estimation used by
    ``arcsinh_stretch``, so sky → ~0 and bright stars → ~1 before the GHS
    transform is applied, ensuring the parameters are object-independent.

    Reference: Cranfield & Symons (2021), https://ghsastro.co.uk/
    """
    # --- Normalise to [0, 1] using sigma-clipped sky statistics ---
    if black_point is None or white_point is None:
        flat = img.ravel().astype(np.float64)
        med = float(np.median(flat))
        for _ in range(3):
            mad = np.median(np.abs(flat - med))
            sig = 1.4826 * mad
            flat = flat[np.abs(flat - med) < 2.5 * sig]
            if len(flat) < 100:
                break
            med = float(np.median(flat))
        bg = med
        bg_sigma = float(np.std(flat)) if len(flat) > 1 else 1.0
        black_point = bg - 1.0 * bg_sigma
        white_point = float(np.percentile(img, 99.9))
    span = white_point - black_point
    if span < 1e-12 or white_point <= 0.0:
        return np.zeros_like(img, dtype=np.float32)

    norm = np.clip((img.astype(np.float64) - black_point) / span, 0.0, 1.0)

    # --- Apply GHS piecewise transform ---
    if abs(b) < 1e-6:
        # b ≈ 0: degenerate case — linear transform over [LP, HP]
        if HP > LP:
            out = np.clip((norm - LP) / (HP - LP), 0.0, 1.0)
        else:
            out = norm.copy()
        return out.astype(np.float32)

    # arcsinh evaluated at LP and HP establishes the normalisation range
    ghs_lp = float(np.arcsinh(b * (LP - SP)))
    ghs_hp = float(np.arcsinh(b * (HP - SP)))
    denom = ghs_hp - ghs_lp
    if abs(denom) < 1e-12:
        return np.zeros_like(img, dtype=np.float32)

    # Core GHS transform: arcsinh-based, centred on SP
    core = (np.arcsinh(b * (norm - SP)) - ghs_lp) / denom

    # Piecewise: below LP → black, above HP → white, middle → GHS curve
    out = np.where(norm <= LP, 0.0, np.where(norm >= HP, 1.0, core))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# Percentile, among the pixels clearly above sky, at which the local-contrast
# detail source is clipped, so a bright star's flux cannot smear outward through
# the blur and carve a dark ring in the nebulosity around it. Also the
# percentile at which the mid-tone mask's highlight protection starts.
_DETAIL_CLIP_PERCENTILE = 99.0
# Noise coring of each detail layer: |detail| below LO x its own sky sigma gets
# no boost, above HI gets the full boost, linear in between.
_LC_CORE_LO, _LC_CORE_HI = 1.0, 3.0
# A core above _LC_TOWER x the above-sky 99th percentile, or a star that rises more than
# _LC_TOWER x the signal around it above that signal, pollutes the detail layers' blur out to a few
# sigma. The mask is faded where the smoothed excess flux is more than _LC_POLLUTION_LO of the local
# signal, fully off at _LC_POLLUTION_HI (the ratio is what makes a collar: detail ~ -pollution).
_LC_TOWER = 4.0
# "The signal around it": the luminance with every peak shorter than this many FWHM in all
# directions taken off (finish._openings; filaments and arms stay).
_LC_STAR_LENGTH_FWHM = 4.0
_LC_POLLUTION_LO, _LC_POLLUTION_HI = 0.05, 0.20
_LC_NOISE_TILE = 128
_LC_NOISE_MIN_SAMPLES = 32
_LC_NOISE_MIN_RATIO, _LC_NOISE_MAX_RATIO = 0.5, 2.0
_LC_REFERENCE_FWHM = 4.0


def _robust_sigma(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _local_detail_sigma(detail: np.ndarray, sky: np.ndarray,
                        global_sigma: float) -> np.ndarray:
    """Estimate smoothly varying detail noise from coarse sky-only tiles.

    The global robust estimate remains the fallback and bounds local values,
    preventing object contamination or an empty tile from producing extreme
    coring thresholds. The coarse estimate and its interpolant are small/full
    single-plane arrays, rather than a per-pixel sliding-window stack.
    """
    h, w = detail.shape
    tile = _LC_NOISE_TILE
    gh = (h + tile - 1) // tile
    gw = (w + tile - 1) // tile
    grid = np.full((gh, gw), global_sigma, dtype=np.float64)
    for gy, y0 in enumerate(range(0, h, tile)):
        y1 = min(y0 + tile, h)
        for gx, x0 in enumerate(range(0, w, tile)):
            x1 = min(x0 + tile, w)
            values = detail[y0:y1:4, x0:x1:4]
            valid = sky[y0:y1:4, x0:x1:4]
            samples = values[valid]
            if samples.size >= _LC_NOISE_MIN_SAMPLES:
                estimate = _robust_sigma(samples)
                if estimate > 0:
                    grid[gy, gx] = estimate

    grid = ndimage.gaussian_filter(grid, sigma=1.0, mode="nearest")
    grid = np.clip(
        grid,
        global_sigma * _LC_NOISE_MIN_RATIO,
        global_sigma * _LC_NOISE_MAX_RATIO,
    )
    local = ndimage.zoom(
        grid,
        (h / gh, w / gw),
        order=1,
        mode="nearest",
        prefilter=False,
    )
    return local[:h, :w]


def _scale_local_contrast_scales(
        scales: Tuple[int, ...], scale_fwhm: Optional[float]) -> Tuple[float, ...]:
    """Scale the default pixel radii within conservative FWHM-based bounds."""
    if scale_fwhm is None or not np.isfinite(scale_fwhm) or scale_fwhm <= 0:
        return tuple(float(scale) for scale in scales)
    factor = float(np.clip(scale_fwhm / _LC_REFERENCE_FWHM, 0.5, 2.0))
    return tuple(max(1.0, float(scale) * factor) for scale in scales)


def _tower_level(lum_m: np.ndarray, med: float, s_m: float, cap: float,
                 scale_fwhm: Optional[float]) -> np.ndarray:
    """Level above which a pixel's flux counts as a towering core (``_LC_TOWER``).

    The frame-wide cap alone is not enough: a bright nebula core or galaxy disk puts the
    above-sky 99th percentile at tens of thousands of ADU, no star reaches 4x that, and every
    bright star on fainter signal gets a black ring. So the level is also held to the signal
    around each place, measured on the luminance with its stars opened away.
    """
    from src.finish import _openings
    fwhm = _scale_local_contrast_scales((_LC_REFERENCE_FWHM,), scale_fwhm)[0]
    around = _openings(lum_m.astype(np.float32), _LC_STAR_LENGTH_FWHM * fwhm)
    tower = around - med
    np.maximum(tower, 3.0 * s_m, out=tower)
    tower *= _LC_TOWER
    tower += around
    return np.minimum(tower, _LC_TOWER * cap, out=tower)


def multiscale_local_contrast(
        img: np.ndarray,
        strength: float = 0.7,
        scales: Tuple[int, ...] = (2, 12, 40),
        scale_weights: Tuple[float, ...] = (0.3, 0.6, 0.1),
        star_mask: Optional[np.ndarray] = None,
        detail_clip_percentile: Optional[float] = _DETAIL_CLIP_PERCENTILE,
        scale_fwhm: Optional[float] = None,
        ) -> np.ndarray:
    """Multiscale local contrast enhancement (MLCE) for galaxy/nebula structure.

    Luminance-domain unsharp masking at fine, medium and coarse scales, applied
    through a mid-tone mask (0 on sky, 1 on the object, back to 0 on the
    brightest cores) and RGB rebuilt by the luminance ratio (hue kept). If
    ``scale_fwhm`` is provided, all radii adapt to the measured stack FWHM,
    bounded to half/twice the default 4 px reference.

    Three things keep it from amplifying noise (measured with
    ``tools/bench_phase4.py`` on Sunflower, Whirlpool and Crab stacks, 2026-10;
    the earlier version raised display sky noise 1.77x / 1.79x / 1.18x and
    added *no* structure to the two galaxies):

      * The mask is built from a 2 px-smoothed luminance with thresholds in
        that image's own noise (robust sigma of its departure from a 40 px
        blur, on the fainter half of the pixels). It used to come from the
        per-pixel luminance against ``_estimate_sky_sigma``, an adjacent-pixel
        estimate that reads far too low after the wavelet denoiser has
        correlated neighbouring pixels -- the mask switched on across the sky
        on every upward noise excursion.
      * The highlight cap and the detail-source clip are percentiles of the
        pixels clearly *above sky*, not of the whole frame: on a galaxy filling
        2.5% of the frame the whole-frame 97th percentile sat below the galaxy,
        so the mask was zero on the galaxy itself.
      * Each detail layer is cored against a smoothed, sky-only local noise
        estimate, bounded to 0.5-2x its global robust sigma (|detail| under
        1 sigma gets no boost, full boost from 3). Bright stellar cores tighten
        the detail-only percentile cap to prevent overlapping saturated wings
        from carving a collar.

    Around a star that towers over the signal it sits on, the enhancement is
    faded out (``_tower_level``), or the star's own light in the blur would
    turn into a dark ring.

    Result: display sky noise 1.02-1.06x of no enhancement on the galaxies,
    structure (2-12 px band on the object) +29-30%; on Crab structure per
    unit sky noise 13.4 -> 19.6 (was 12.8).

    Args:
        img:           Float32 stacked RGB image (H, W, 3), linear scale.
        strength:      Overall enhancement multiplier (0 = off, 1 = full).
        scales:        Gaussian sigma values (px) for each detail layer.
        scale_weights: Relative weight of each scale.
        star_mask:     Float mask (1 = star core). Star pixels receive no
                       enhancement -- their halos must not grow.
        detail_clip_percentile: Percentile of the above-sky pixels at which the
                       detail source is clipped (the bright-star collar guard).
                       ``None`` disables it -- correct for an image with no
                       stars in it (the ``--starless-process`` layer).
        scale_fwhm:    Measured stack FWHM in pixels; ``None`` preserves the
                       literal ``scales`` values.

    Returns:
        Enhanced float32 image (H, W, 3), non-negative.
    """
    lum = np.einsum(
        "...c,c->...",
        img,
        np.array([0.299, 0.587, 0.114], dtype=np.float64),
        dtype=np.float64,
        casting="unsafe",
        optimize=True,
    )
    if strength <= 0:
        return np.clip(img, 0.0, None).astype(np.float32)
    active_scales = _scale_local_contrast_scales(scales, scale_fwhm)

    # Mid-tone mask from a smoothed luminance, in its own noise units
    lum_m = _gaussian_blur(lum, 2.0)
    med = float(np.median(lum_m))
    low = lum_m < med
    resid = (lum_m - gaussian_filter_ds(lum_m, 40.0))[low]
    s_m = _robust_sigma(resid[::7]) if resid.size else 0.0
    if s_m <= 0:
        s_m = max(_robust_sigma(lum_m[::7, ::7]), 1e-6)
    floor = med + 1.5 * s_m
    ramp = 2.0 * s_m
    mask = np.clip((lum_m - floor) / ramp, 0.0, 1.0)

    above = lum_m[::3, ::3]
    above = above[above > floor + ramp]
    if above.size > 100:
        cap = float(np.percentile(above, 99.0))
    else:
        cap = float(np.percentile(lum_m, 97))
    hi_transition = max((cap - floor) * 0.2, 1.0)
    mask *= np.clip(1.0 - (lum_m - cap) / hi_transition, 0.0, 1.0)

    if star_mask is not None:
        mask *= (1.0 - star_mask.astype(np.float64))
    del low
    sky = mask == 0          # noise is measured on the true sky, before the fade below

    # Saturated / very bright cores: the detail source is clipped to a plateau at the percentile
    # cap, which is still far above the star's wings (cap 265 vs wings of 50 on S50 IC 1396A), so
    # the blur under the wings is dominated by the plateau and ``detail`` goes strongly negative
    # over a radius of several sigma -- a dark moat. Fade the enhancement where the smoothed
    # flux the cores hold above ``_tower_level`` is a notable fraction of the local signal;
    # a frame without such a core is untouched. (The star mask does not help: it covers only
    # the core, and can miss a saturated star altogether.)
    excess = lum_m - _tower_level(lum_m, med, s_m, cap, scale_fwhm)
    np.maximum(excess, 0.0, out=excess)
    if excess.any():
        pollution = gaussian_filter_ds(excess, float(active_scales[min(1, len(active_scales) - 1)]))
        pollution /= np.maximum(lum_m - med, s_m)
        pollution -= _LC_POLLUTION_LO
        pollution /= _LC_POLLUTION_HI - _LC_POLLUTION_LO
        np.clip(pollution, 0.0, 1.0, out=pollution)
        pollution *= -1.0
        pollution += 1.0
        mask *= pollution
        del pollution
    del excess

    # Detail is measured against a peak-clipped luminance: otherwise a bright
    # star's flux leaks into its own background estimate -- the blur smears the
    # core outward, ``detail`` goes strongly negative just beyond the protected
    # core and the enhancement subtracts real nebulosity (a dark collar; 6.1%
    # mean / 14.2% worst on a real Lagoon stack before this guard existed). It
    # deliberately does not key off ``star_mask``: that is a narrow core mask,
    # far smaller than the wings that pollute a sigma-12 blur.
    detail_cap_percentile = detail_clip_percentile
    if detail_cap_percentile is not None and star_mask is not None and above.size > 100:
        # A percentile cap can remain dominated by a small cluster of bright
        # stellar wings even after saturated cores are excluded by the soft
        # star mask. Tighten only the detail-source cap when masked cores tower
        # over the ordinary above-sky distribution; keep the mid-tone mask's
        # independently calibrated highlight transition unchanged.
        star_core = star_mask > 0.5
        if star_core.any():
            star_peak = float(np.max(lum, where=star_core, initial=0.0))
            typical_bright = float(np.percentile(above, 99.0))
            if typical_bright > 0 and star_peak > 2.0 * typical_bright:
                detail_cap_percentile = min(detail_cap_percentile, 95.0)

    if detail_cap_percentile is None:
        detail_src = lum
    elif above.size > 100:
        detail_src = np.minimum(lum, float(np.percentile(above, detail_cap_percentile)))
    else:
        detail_src = np.minimum(lum, float(np.percentile(lum, detail_cap_percentile)))

    del above, lum_m
    enhanced_lum = lum.copy()
    for sigma, w in zip(active_scales, scale_weights):
        if w <= 0:
            continue
        # gaussian_filter_ds: full resolution below its 24 px threshold, a
        # downsampled blur above (the 40 px base scale)
        detail = detail_src - gaussian_filter_ds(detail_src, float(sigma))
        sampled = detail[::5, ::5]
        sampled_sky = sky[::5, ::5]
        sd = _robust_sigma(sampled[sampled_sky]) if sampled_sky.any() else _robust_sigma(sampled)
        if sd > 0:
            local_sd = _local_detail_sigma(detail, sky, sd)
            np.divide(detail, local_sd, out=local_sd)
            np.absolute(local_sd, out=local_sd)
            local_sd -= _LC_CORE_LO
            local_sd /= _LC_CORE_HI - _LC_CORE_LO
            np.clip(local_sd, 0.0, 1.0, out=local_sd)
            detail *= local_sd
            del local_sd
        detail *= mask
        detail *= strength * w
        enhanced_lum += detail
        del detail

    # Reconstruct RGB by the luminance ratio (hue/saturation preserved) where the
    # pixel's own luminance is clearly above zero; toward zero, add the luminance
    # change to every channel instead. The sky is centred on zero here, so a pixel
    # can have a luminance near 0 with one channel well above it and another below
    # (a dark lane beside bright nebulosity, where the smoothed mask is on): the
    # ratio then divided a normal enhancement by ~1e-10 and on a real Orion stack
    # 51k pixels reached 1e18.
    ratio = np.maximum(lum, 1e-10)
    np.divide(enhanced_lum, ratio, out=ratio)
    ratio -= 1.0
    delta = enhanced_lum
    delta -= lum
    ref = max(s_m, 1e-6)
    alpha = lum / (3.0 * ref)
    np.clip(alpha, 0.0, 1.0, out=alpha)
    ratio *= alpha
    alpha *= -1.0
    alpha += 1.0
    delta *= alpha
    result = np.empty(img.shape, dtype=np.float32)
    for channel in range(img.shape[2]):
        output_channel = img[:, :, channel].astype(np.float64)
        output_channel *= ratio
        output_channel += img[:, :, channel]
        output_channel += delta
        np.maximum(output_channel, 0.0, out=output_channel)
        result[:, :, channel] = output_channel
    return result


def shrink_stars(img: np.ndarray, sources, fwhm: float, amount: float = 0.5,
                 max_stars: int = 3000) -> np.ndarray:
    """Make stars smaller without blurring them (Phase 4 star reduction).

    The old ``reduce_stars`` (removed) blended each star core toward a
    blurred copy, which lowered the peak but *widened* the profile -- on
    the stacks scored by
    ``tools/bench_phase4.py`` the presets that enable it came out with stars
    several percent wider than the linear stack. This narrows the profile
    instead. Per star (brightest ``max_stars``, detected well above the noise):

      * local background ``B`` = per-channel median of a thin ring just outside
        the star (the inner 1.5 px of the annulus), so a galaxy or nebula under
        the star stays background. Not the whole annulus: a bright star's halo
        still falls across it, its median sits below the halo at the inner edge,
        and flattening the light inside to that level left a dark moat just
        inside the edge -- 11-47 sky sigma deep around the brightest stars of a
        ``--denoiser nn`` Sunflower stack (1-5 sigma at the undenoised noise,
        so it went unseen). For a star without a halo at 2.5 FWHM the two agree;
        the removal stops at R (the light above ``B`` is ~0 there);
      * ``e`` = the star's light above ``B``, lightly smoothed (sigma 0.7 px) so
        the operation acts on the star's profile, not on its noise;
      * keep the fraction ``(e / A) ** amount`` of it (``A`` = the star's
        peak): 1 at the core, falling in the wings. For a Gaussian profile
        this gives a Gaussian with FWHM / sqrt(1 + amount) and the same peak;
        ``amount`` 0.5 is ~18% narrower.

    Only the smooth star light is removed -- the pixel noise is left as it was,
    so the sky around a star keeps its texture (no smooth discs) -- and the
    removal stops at 2.5 FWHM. Star colour is kept (each channel
    loses the same fraction).

    Args:
        img:     (H, W, 3) float32, linear.
        sources: star table with ``xcentroid``/``ycentroid``/``flux``.
        fwhm:    stack FWHM in px.
        amount:  0 = off; 0.3-0.8 typical.
    """
    amount = float(max(amount, 0.0))
    if sources is None or len(sources) == 0 or amount <= 0.0 or img.ndim != 3:
        return img
    out = np.array(img, dtype=np.float32, copy=True)
    H, W = out.shape[:2]
    fwhm = float(np.clip(fwhm, 1.5, 15.0))
    R = 2.5 * fwhm
    Rb = int(np.ceil(R + max(3.0, fwhm)))
    yy, xx = np.mgrid[-Rb:Rb + 1, -Rb:Rb + 1]
    rr = np.hypot(yy, xx)
    ann = (rr > R + 0.5) & (rr <= R + 2.0)
    # B is the light level at R, so the light above it is ~0 there and the reduction
    # (monotone in it) needs no taper of its own; fade over the 1 px ring only. A
    # 0.5 FWHM taper restored the full halo next to pixels keeping ~15% of it: a bump.
    taper = np.clip(R + 1.0 - rr, 0.0, 1.0)
    nbins = int(np.ceil(rr.max())) + 2
    lw = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    sky_sigma = max(float(_estimate_sky_sigma(img)), 1e-6)

    xs = np.asarray(sources['xcentroid'], dtype=np.float64)
    ys = np.asarray(sources['ycentroid'], dtype=np.float64)
    try:
        order = np.argsort(-np.asarray(sources['flux'], dtype=np.float64))
    except (KeyError, ValueError):
        order = np.arange(len(xs))
    n_done = 0
    for i in order[:max_stars]:
        cx, cy = int(round(xs[i])), int(round(ys[i]))
        if cy - Rb < 0 or cx - Rb < 0 or cy + Rb >= H or cx + Rb >= W:
            continue
        cut = out[cy - Rb:cy + Rb + 1, cx - Rb:cx + Rb + 1]
        B = np.median(cut[ann], axis=0)
        e = cut - B
        # Filtering the three colour planes together avoids three native-call
        # setup costs for every small star cutout. The zero-width channel axis
        # keeps the operation independent per channel.
        es = ndimage.gaussian_filter(e, sigma=(0.7, 0.7, 0.0), mode='reflect')
        el = es @ lw
        A = float(el[rr <= 1.5].max())
        if A < 5.0 * sky_sigma:
            continue
        # The star's own profile: the median light at each radius (about the
        # sub-pixel centroid), not each pixel's light. Taken pixel by pixel,
        # whatever lay above B inside R -- a galaxy's granular light, its arms --
        # counted as the star's wing and lost (1 - (e/A)**amount) of itself, most
        # of it where e << A: on Andromeda every star on the disk left a darker disc.
        rs = np.hypot(yy - (ys[i] - cy), xx - (xs[i] - cx))
        rbin = np.minimum(np.rint(rs).astype(np.intp), nbins - 1)
        prof = ndimage.median(np.concatenate([es, el[..., None]], axis=2).reshape(-1, 4).T
                              .ravel(), labels=(rbin.ravel()[None, :]
                                                + nbins * np.arange(4)[:, None]).ravel(),
                              index=np.arange(4 * nbins))
        prof = np.nan_to_num(np.asarray(prof, dtype=np.float32)).reshape(4, nbins)
        # The star ends where its profile stops standing out of the scatter of the
        # light at that radius (a ring's median wanders with the texture under it:
        # +50 ADU at 2 FWHM on a synthetic disk, removed as if it were wing); beyond
        # that, and wherever the profile would rise again outward, it is zero.
        lb = rbin.ravel()
        cnt = np.maximum(np.bincount(lb, minlength=nbins), 1)
        spread = np.sqrt(np.maximum(np.bincount(lb, el.ravel() ** 2, nbins) / cnt
                                    - (np.bincount(lb, el.ravel(), nbins) / cnt) ** 2, 0.0))
        err = 1.25 * spread / np.sqrt(cnt)
        faint = np.nonzero((prof[3] < 3.0 * err) & (np.arange(nbins) >= 1))[0]
        if faint.size:
            # What the profile still holds at the star's end is the light it stands on, seen
            # against B further out: 97 counts for a star on the slope of Andromeda's bulge.
            # Taken away up to there and not beyond it left a ring, 40 times the noise after
            # the learned denoiser. The star's light is counted from that level, so it ends
            # at zero.
            under = np.maximum(prof[:, max(int(faint[0]) - 1, 0)], 0.0)
            prof = prof - under[:, None]
            prof[:, faint[0]:] = 0.0
            e, es, A = e - under[:3], es - under[:3], A - float(under[3])
            if A < 5.0 * sky_sigma:
                continue
        prof = np.minimum.accumulate(np.maximum(prof, 0.0), axis=1)
        # between two radii, not the nearer one: steps of a pixel's width show as rings too
        *rgb_r, el_r = (np.interp(rs, np.arange(nbins), p).astype(np.float32) for p in prof)
        es_r = np.stack(rgb_r, axis=-1)
        keep = np.clip(el_r / A, 0.0, 1.0) ** amount
        removed = (1.0 - keep) * taper
        # Never take a pixel below its local background: the profile can exceed a
        # pixel's own light (a dip between two stars, a noise low), and a
        # near-zero result made local contrast's ratio blow up.
        light = np.minimum(np.clip(es, 0.0, None), 1.5 * np.clip(es_r, 0.0, None))
        cut -= np.minimum(light * removed[..., None], np.clip(e, 0.0, None))
        n_done += 1
    if n_done == 0:
        return img
    return out


def anisotropic_diffusion(img: np.ndarray, iterations: int = 20,
                           kappa: float = 30.0, gamma: float = 0.1,
                           option: int = 1,
                           star_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Perona-Malik anisotropic diffusion for edge-preserving noise reduction.

    Iterates the PDE:  ∂I/∂t = div( c(|∇I|) · ∇I )
    where the conduction coefficient c(·) inhibits diffusion across edges.

    Two conduction functions are available:
      option=1: c(d) = exp(-(d/κ)²)          — favours high-contrast edges
      option=2: c(d) = 1 / (1 + (d/κ)²)     — favours wide regions

    Unlike Gaussian smoothing, fine nebula filaments and galaxy arms whose
    gradient magnitude exceeds κ are preserved while flat-sky regions (gradients
    ≪ κ) are smoothed heavily.

    Args:
        img:        Float32 stacked image (H, W, 3).
        iterations: Number of time steps (default 20; more = smoother).
        kappa:      Gradient edge threshold in ADU (default 30).  Set to ~3×
                    sky noise for conservative structure preservation.
        gamma:      Time step; must satisfy 0 < γ ≤ 0.25 for numerical
                    stability (default 0.1).
        option:     Conduction function choice (1 or 2).
        star_mask:  Optional float mask (1 = star core) blended back.

    Returns:
        Denoised float32 image (H, W, 3).
    """
    src = img.astype(np.float64)
    gamma = float(np.clip(gamma, 1e-6, 0.25))

    # Native fast path (Rust): identical Jacobi iteration with periodic boundary.
    if _HAS_NATIVE and img.ndim == 3 and img.shape[2] == 3:
        try:
            result = _native.anisotropic_diffusion(
                np.ascontiguousarray(img, dtype=np.float32),
                int(iterations), float(kappa), float(gamma), int(option))
            safe_print(f"    [rust] anisotropic diffusion ({iterations} iters)")
            if star_mask is not None:
                mask3 = star_mask[:, :, np.newaxis]
                result = result * (1.0 - mask3) + src * mask3
            return np.clip(result, 0.0, None).astype(np.float32)
        except Exception as _exc:
            _log.debug("native anisotropic_diffusion failed (%s); using numpy", _exc)

    result = src.copy()

    for _ in range(iterations):
        for c in range(3):
            ch = result[:, :, c]

            dN = np.roll(ch, -1, axis=0) - ch
            dS = np.roll(ch,  1, axis=0) - ch
            dE = np.roll(ch, -1, axis=1) - ch
            dW = np.roll(ch,  1, axis=1) - ch

            if option == 1:
                cN = np.exp(-(dN / kappa) ** 2)
                cS = np.exp(-(dS / kappa) ** 2)
                cE = np.exp(-(dE / kappa) ** 2)
                cW = np.exp(-(dW / kappa) ** 2)
            else:
                cN = 1.0 / (1.0 + (dN / kappa) ** 2)
                cS = 1.0 / (1.0 + (dS / kappa) ** 2)
                cE = 1.0 / (1.0 + (dE / kappa) ** 2)
                cW = 1.0 / (1.0 + (dW / kappa) ** 2)

            result[:, :, c] = ch + gamma * (cN * dN + cS * dS + cE * dE + cW * dW)

    if star_mask is not None:
        mask3 = star_mask[:, :, np.newaxis]
        result = result * (1.0 - mask3) + src * mask3

    return np.clip(result, 0.0, None).astype(np.float32)


def scnr(img: np.ndarray, amount: float = 1.0,
         target: str = 'green') -> np.ndarray:
    """Subtractive Chromatic Noise Reduction (SCNR).

    Neutralises an unwanted colour cast (most often a green bias in OSC/DSLR
    images caused by the 2:1 green-pixel Bayer pattern) by replacing each
    target-channel pixel with the smaller of its value and the per-pixel
    average of the two other channels.

    The ``amount`` parameter controls the blend between the corrected and
    original value (1.0 = full correction, 0.0 = no change):

        out = lerp(original, min(original, average_mask), amount)

    Args:
        img:    Float32 stacked image (H, W, 3).
        amount: Correction strength [0, 1] (default 1.0 = full).
        target: Which channel to neutralise: 'green' (default), 'red', or
                'blue'.

    Returns:
        Colour-corrected float32 image (H, W, 3), same dynamic range.
    """
    channel_map = {'red': 0, 'green': 1, 'blue': 2}
    tc = channel_map.get(target, 1)
    others = [i for i in range(3) if i != tc]

    src = img.astype(np.float64)
    result = src.copy()

    avg_mask = (src[:, :, others[0]] + src[:, :, others[1]]) * 0.5
    corrected = np.minimum(src[:, :, tc], avg_mask)
    result[:, :, tc] = src[:, :, tc] * (1.0 - amount) + corrected * amount

    return np.clip(result, 0.0, None).astype(np.float32)


def arcsinh_stretch(img: np.ndarray, factor: Optional[float] = None,
                    black_point: Optional[float] = None,
                    white_point: Optional[float] = None) -> np.ndarray:
    """Non-linear arcsinh stretch with sigma-clipped sky background estimation.

    Estimates the true sky background via iterative sigma-clipping, sets it as
    the black point, then auto-tunes the arcsinh factor so the sky maps to a
    target display level (~15 %).  This preserves faint nebulosity and avoids
    the flat, grey-sky look produced by simple percentile clipping.

    When black_point and white_point are provided (e.g. pre-computed from
    luminance), the per-channel stats step is skipped so all channels share
    the same normalization range, preserving cross-channel color ratios.
    """
    if black_point is None or white_point is None:
        flat = img.ravel().astype(np.float64)
        # Sigma-clipped sky estimate (3 iterations, 2.5-sigma)
        med = np.median(flat)
        for _ in range(3):
            mad = np.median(np.abs(flat - med))
            sig = 1.4826 * mad
            flat = flat[np.abs(flat - med) < 2.5 * sig]
            if len(flat) < 100:
                break
            med = np.median(flat)
        bg = float(med)
        bg_sigma = float(np.std(flat)) if len(flat) > 1 else 1.0
        black_point = bg - 1.0 * bg_sigma
        white_point = float(np.percentile(img, 99.8))
    else:
        bg = black_point  # used below for factor auto-tuning
        bg_sigma = 0.0
    span = white_point - black_point
    if span < 1e-12 or white_point <= 0.0:
        return np.zeros_like(img)

    norm = np.clip((img - black_point) / span, 0.0, 1.0)

    # Auto-tune arcsinh factor so sky maps to ~15 % of output range
    if factor is None:
        target_bg = 0.15
        bg_norm = float(np.clip((bg - black_point) / span, 1e-6, 1.0))
        factor = getattr(Config, 'ARCSINH_STRETCH_FACTOR', 10.0)
        for f in (3.0, 5.0, 10.0, 20.0, 50.0, 100.0):
            if np.arcsinh(bg_norm * f) / np.arcsinh(f) >= target_bg:
                factor = f
                break

    stretched = np.arcsinh(norm * factor) / np.arcsinh(factor)
    return np.clip(stretched, 0.0, 1.0)


def remove_star_halos(img: np.ndarray, star_sources, fwhm: float,
                      protection_radius: float = 2.0) -> np.ndarray:
    """Fit and subtract Gaussian PSF halos from bright stars.

    For each bright star (above 95th percentile of flux), fits a scaled Gaussian
    and subtracts the predicted halo beyond protection_radius * fwhm from center.
    """
    if star_sources is None or len(star_sources) == 0 or fwhm <= 0:
        return img

    H, W = img.shape[:2]
    result = img.copy()

    try:
        fluxes = np.asarray(star_sources['flux'], dtype=np.float64)
    except (KeyError, TypeError):
        return img

    flux_thresh = float(np.percentile(fluxes, 95))
    bright_mask = fluxes >= flux_thresh
    bright_stars = star_sources[bright_mask]

    if len(bright_stars) == 0:
        return img

    sigma = fwhm / 2.355
    protect_radius_px = protection_radius * fwhm

    lum = luminance(img)

    for star in bright_stars:
        try:
            yc = int(round(float(star['ycentroid'])))
            xc = int(round(float(star['xcentroid'])))
        except (KeyError, TypeError):
            continue

        if yc < 0 or yc >= H or xc < 0 or xc >= W:
            continue

        r_cut = int(min(protect_radius_px * 3, 50))
        y0, y1 = max(0, yc - r_cut), min(H, yc + r_cut + 1)
        x0, x1 = max(0, xc - r_cut), min(W, xc + r_cut + 1)
        if y1 <= y0 or x1 <= x0:
            continue

        cut_lum = lum[y0:y1, x0:x1]
        peak = float(cut_lum.max())
        bg = float(np.percentile(cut_lum, 25))
        if peak - bg < 10.0:
            continue

        r_work = int(5 * sigma) + r_cut
        wy0, wy1 = max(0, yc - r_work), min(H, yc + r_work + 1)
        wx0, wx1 = max(0, xc - r_work), min(W, xc + r_work + 1)

        yy, xx = np.mgrid[wy0:wy1, wx0:wx1]
        dist2 = (yy - yc) ** 2 + (xx - xc) ** 2
        gaussian = (peak - bg) * np.exp(-dist2 / (2 * sigma ** 2))

        protect_mask = dist2 < protect_radius_px ** 2
        halo_subtract = np.where(protect_mask, 0.0, gaussian)

        for c in range(img.shape[2] if img.ndim == 3 else 1):
            if img.ndim == 3:
                result[wy0:wy1, wx0:wx1, c] = np.clip(
                    result[wy0:wy1, wx0:wx1, c] - halo_subtract, 0.0, None)
            else:
                result[wy0:wy1, wx0:wx1] = np.clip(
                    result[wy0:wy1, wx0:wx1] - halo_subtract, 0.0, None)

    return result.astype(img.dtype)


# ---------------------------------------------------------------------------
# Comet-specific filters
# ---------------------------------------------------------------------------

def radial_renormalize(img: np.ndarray, nucleus_y: float, nucleus_x: float,
                       smooth_sigma: float = 20.0, n_bins: int = 200) -> np.ndarray:
    """Radial renormalization filter for comet coma structure enhancement.

    Divides the image by a radially-smoothed profile centred on the nucleus,
    flattening the steep coma gradient to reveal jets and fine structure.

    Args:
        img:          Float32 (H, W, 3) or (H, W) stacked image.
        nucleus_y:    Row coordinate of the comet nucleus.
        nucleus_x:    Column coordinate of the comet nucleus.
        smooth_sigma: Gaussian sigma for smoothing the radial profile (degrees
                      of the radial bin profile, not pixels).
        n_bins:       Number of radial bins for the profile estimate.

    Returns:
        Float32 image of the same shape with the coma gradient flattened.
    """
    ndim_orig = img.ndim
    if ndim_orig == 2:
        img = img[:, :, np.newaxis]

    H, W, C = img.shape
    img_f = img.astype(np.float64)

    # Build radial distance map
    yy, xx = np.mgrid[:H, :W]
    radii = np.sqrt((yy - nucleus_y) ** 2 + (xx - nucleus_x) ** 2).astype(np.float64)
    max_radius = float(radii.max())
    if max_radius < 1.0:
        out = img_f.astype(np.float32)
        if ndim_orig == 2:
            out = out[:, :, 0]
        return out

    # Process each channel independently
    result = np.zeros_like(img_f)
    for c in range(C):
        channel = img_f[:, :, c]
        # Build radial profile: median per bin. The numpy reference rebuilds
        # a boolean mask over the whole image once per bin (n_bins full-image
        # passes) just to select each bin's pixels; the native kernel buckets
        # every pixel by radial bin in one O(H*W) pass instead.
        if _HAS_NATIVE and hasattr(_native, 'radial_bin_median'):
            profile = np.asarray(_native.radial_bin_median(
                np.ascontiguousarray(radii, dtype=np.float64),
                np.ascontiguousarray(channel, dtype=np.float64),
                max_radius, n_bins))
        else:
            bin_edges = np.linspace(0.0, max_radius + 1.0, n_bins + 1)
            profile = np.zeros(n_bins, dtype=np.float64)
            for b in range(n_bins):
                in_bin = (radii >= bin_edges[b]) & (radii < bin_edges[b + 1])
                if in_bin.any():
                    profile[b] = float(np.median(channel[in_bin]))

        # Smooth the profile
        from scipy.ndimage import gaussian_filter1d
        profile_smooth = gaussian_filter1d(profile, sigma=smooth_sigma)

        # Interpolate profile to full image
        bin_indices = np.clip(
            ((radii / max_radius) * (n_bins - 1)).astype(int), 0, n_bins - 1
        )
        model = profile_smooth[bin_indices]

        # Scale: protect against near-zero model values
        scale = np.where(model > 1e-12, model, 1e-12)
        # Preserve overall brightness: multiply by mean model
        mean_model = float(np.mean(profile_smooth[profile_smooth > 1e-12])) if np.any(profile_smooth > 1e-12) else 1.0
        renormed = (channel / scale) * mean_model
        result[:, :, c] = renormed

    out = result.astype(np.float32)
    if ndim_orig == 2:
        out = out[:, :, 0]
    return out


def larson_sekanina(img: np.ndarray, nucleus_y: float, nucleus_x: float,
                    rotation_deg: float = 15.0, dr: float = 0.0) -> np.ndarray:
    """Larson-Sekanina rotational difference filter for comet jet detection.

    Subtracts a rotationally-shifted copy of the image from the original,
    revealing asymmetric jet structure in the coma.

    Args:
        img:          Float32 (H, W, 3) or (H, W) image.
        nucleus_y:    Row coordinate of the comet nucleus (rotation centre).
        nucleus_x:    Column coordinate of the comet nucleus (rotation centre).
        rotation_deg: Rotation angle in degrees for the difference.
        dr:           Optional radial shift of the rotated copy in pixels
                      (positive = away from nucleus).

    Returns:
        Float32 image of the same shape with jets enhanced.
    """
    try:
        from scipy.ndimage import rotate as _rotate
        from scipy.ndimage import shift as _shift
    except ImportError:
        safe_print("  WARNING: larson_sekanina requires scipy — skipping")
        return img.astype(np.float32)

    ndim_orig = img.ndim
    if ndim_orig == 2:
        img = img[:, :, np.newaxis]

    H, W, C = img.shape
    img_f = img.astype(np.float64)
    original_max = float(img_f.max()) or 1.0

    # Rotate around nucleus: scipy.ndimage.rotate rotates around image centre.
    # We compensate by shifting the image so nucleus is at centre, rotating, then shifting back.
    centre_y, centre_x = H / 2.0 - 0.5, W / 2.0 - 0.5
    shift_to_centre = (centre_y - nucleus_y, centre_x - nucleus_x)
    shift_back = (nucleus_y - centre_y, nucleus_x - centre_x)

    result = np.zeros_like(img_f)
    for c in range(C):
        ch = img_f[:, :, c]
        # Shift nucleus to image centre
        shifted = _shift(ch, shift=shift_to_centre, order=3, mode='constant', cval=0.0)
        # Rotate
        rotated = _rotate(shifted, angle=rotation_deg, reshape=False,
                          order=3, mode='constant', cval=0.0)
        # Optional radial shift: shift away from image centre (now = nucleus)
        if abs(dr) > 0.1:
            # Direction along the average gradient (use identity for simplicity: shift along Y)
            rotated = _shift(rotated, shift=(dr, 0.0), order=1, mode='constant', cval=0.0)
        # Shift nucleus back to original position
        rotated = _shift(rotated, shift=shift_back, order=3, mode='constant', cval=0.0)
        # Larson-Sekanina: original minus rotated-shifted copy
        diff = ch - rotated
        result[:, :, c] = diff

    # Clip to [0, original_max] and re-normalise
    result = np.clip(result, 0.0, original_max)
    if result.max() > 1e-12:
        result = result / result.max() * original_max

    out = result.astype(np.float32)
    if ndim_orig == 2:
        out = out[:, :, 0]
    return out
