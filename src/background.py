"""Background extraction and sky normalization."""
from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter, zoom

from src.astro_math import clipped_median_std
from src.debayer import luminance
from src.models import Config
from src.utils import safe_print


def _rect_bivariate_spline(*args, **kwargs):
    # scipy.interpolate costs ~0.25 s to import; most runs reach it only in Phase 4.
    from scipy.interpolate import RectBivariateSpline
    return RectBivariateSpline(*args, **kwargs)

_log = logging.getLogger("originstack")

try:
    import astro_native as _native
    HAS_NATIVE = hasattr(_native, 'dbe_fit_surface')
except Exception:
    _native = None
    HAS_NATIVE = False


_HAS_NATIVE_GAUSSIAN = HAS_NATIVE and hasattr(_native, 'gaussian_filter_native')


def _gaussian_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """``gaussian_filter(a, sigma=sigma)`` (mode='reflect', the default and
    the only mode any caller here uses) routed through the native
    ``gaussian_filter_native`` kernel when available. `correlate1d` (the C
    function scipy's gaussian_filter1d calls per axis) was the single
    largest self-time item in every profile taken of a real session --
    ~4x faster at small sigma, ~1.3-1.5x at the large sigmas
    ``gaussian_filter_ds``'s downsampled branch uses, verified within
    double-precision rounding of scipy's own result (`tests/test_native.py`).
    2-D float input only; anything else falls back to scipy untouched.

    Output dtype always matches the input's, same as scipy -- the native
    kernel always computes in float64 internally (like every other kernel in
    this file), so a float32 input is cast back down after the blur rather
    than silently widening every caller's array to float64.
    """
    if _HAS_NATIVE_GAUSSIAN and a.ndim == 2:
        try:
            out = np.asarray(_native.gaussian_filter_native(
                np.ascontiguousarray(a, dtype=np.float64), float(sigma)))
            return out.astype(a.dtype, copy=False) if out.dtype != a.dtype else out
        except Exception:
            _log.debug("_gaussian_blur: ignored error", exc_info=True)
    return gaussian_filter(a, sigma=sigma)


def gaussian_blur_spatial(a: np.ndarray, sigma: float) -> np.ndarray:
    """``gaussian_filter(a, sigma=(sigma, sigma, 0))`` for an ``(H, W, C)``
    array -- blur each channel independently, never across channels --
    routed through ``_gaussian_blur`` per channel instead of scipy's N-D
    path. ``_gaussian_blur`` only accepts a scalar sigma on a 2-D plane, so
    every one of this codebase's ``sigma=(s, s, 0)`` call sites (star
    reduction's halo blur, HDR exposure-fusion's Laplacian pyramid) fell
    back to scipy untouched even after ``_gaussian_blur`` existed. Same
    per-channel-native-call pattern as ``postprocess.py``'s
    ``_median_filter_per_channel``. 2-D input passes straight through to
    ``_gaussian_blur``; anything else (no trailing channel axis to split)
    falls back to plain ``gaussian_filter``."""
    if a.ndim == 2:
        return _gaussian_blur(a, sigma)
    if a.ndim != 3:
        return gaussian_filter(a, sigma=sigma)
    out = np.empty_like(a)
    for c in range(a.shape[2]):
        out[:, :, c] = _gaussian_blur(a[:, :, c], sigma)
    return out


def gaussian_filter_ds(arr: np.ndarray, sigma: float,
                       ds_threshold: float = 24.0) -> np.ndarray:
    """Gaussian blur evaluated on a block-downsampled copy for large sigmas.

    A blur of tens-to-hundreds of pixels produces a field with no content
    anywhere near the downsampled Nyquist limit, so computing it at 1/ds
    resolution with sigma/ds and bilinear-upsampling back is visually and
    numerically indistinguishable (the block-average is itself a small
    pre-filter absorbed by the huge Gaussian) at ~ds^2 less work. Below
    ``ds_threshold`` the plain full-resolution filter runs. 2-D input only.
    Weighted (numerator/denominator) usages stay consistent as long as both
    halves go through the same path, which sigma alone determines.
    """
    sigma = float(sigma)
    a = np.asarray(arr, dtype=np.float64)
    if sigma < ds_threshold or a.ndim != 2:
        return _gaussian_blur(a, sigma)
    ds = 4 if sigma < 96.0 else 8
    H, W = a.shape
    h2, w2 = (H // ds) * ds, (W // ds) * ds
    if h2 < ds or w2 < ds:
        return _gaussian_blur(a, sigma)
    coarse = a[:h2, :w2].reshape(h2 // ds, ds, w2 // ds, ds).mean(axis=(1, 3))
    sm = _gaussian_blur(coarse, sigma / ds)
    # Centre-aligned upsample: coarse pixel j represents fine pixels
    # [j*ds, (j+1)*ds), whose centre is j*ds + (ds-1)/2. Plain zoom is
    # corner-aligned and would return the whole field shifted by ~ds/2 px,
    # which multiplied by the field's gradient near bright features is the
    # dominant error term. affine_transform with the matching offset samples
    # the coarse grid at the true block centres.
    #
    # order=1 (bilinear), not order=3 (cubic spline): measured 3x faster
    # (0.336 -> 0.111s/call on a real full-res field, ds=4) and, on a coarse
    # grid that's already been through this function's own huge Gaussian
    # blur (the only kind of input this ever upsamples), order=1 vs order=3
    # differ by a mean 0.001 / max 0.010 against a field std of ~0.75 --
    # negligible, for the same reason the module docstring gives for the
    # downsample itself: content this smooth has nothing for cubic's extra
    # curvature term to recover that bilinear doesn't already get.
    off = -(ds - 1) / (2.0 * ds)
    out = ndimage.affine_transform(
        sm, np.array([1.0 / ds, 1.0 / ds]), offset=[off, off],
        output_shape=(H, W), order=1, mode='nearest')
    return out


def _estimate_sky_sigma(img: np.ndarray) -> float:
    """Estimate per-pixel sky noise from adjacent-pixel diffs on sky-only pairs."""
    # Ensure float64 for calculations to maintain precision
    G = img[:, :, 1].astype(np.float64)
    img_max = float(img.max())

    pos_g = G[G > 0]
    if pos_g.size < 100:
        return max(img_max * 1e-4, 1.0)

    p80 = float(np.percentile(pos_g, 80))
    if p80 == 0: return max(img_max * 1e-5, 1.0)

    # Vectorize horizontal and vertical difference calculations
    # Using slicing avoids creating temporary lists, only boolean masks and slices
    lft, rgt = G[:, :-1], G[:, 1:]
    tp,  bot = G[:-1, :], G[1:, :]

    msk_h = (lft > 0) & (rgt > 0) & (lft < p80) & (rgt < p80)
    msk_v = (tp  > 0) & (bot > 0) & (tp  < p80) & (bot  < p80)

    # Concatenate diffs
    # Using np.concatenate on flattened arrays is efficient
    h_diffs = (rgt - lft)[msk_h]
    v_diffs = (bot - tp)[msk_v]
    diffs = np.concatenate((h_diffs, v_diffs))

    if diffs.size < 1000:
        return max(img_max * 1e-4, 1.0)

    # Median absolute deviation conversion to Sigma for Gaussian
    # factor 0.6745 is approx 1 / sqrt(2) * erf_inv(0.5) for MAD to Sigma
    raw = float(np.median(np.abs(diffs))) / (0.6745 * np.sqrt(2))
    return max(raw, img_max * 1e-5)


def _border_pixels(lum: np.ndarray, frac: float = None) -> np.ndarray:
    """Return border-strip pixels from a 2-D luminance array."""
    if frac is None:
        frac = Config.BORDER_FRAC
    H, W = lum.shape
    by = max(10, int(H * frac))
    bx = max(10, int(W * frac))
    return np.concatenate([
        lum[:by, :].ravel(), lum[-by:, :].ravel(),
        lum[by:-by, :bx].ravel(), lum[by:-by, -bx:].ravel(),
    ])


def _sigma_sky(arr: np.ndarray, sigma: float = 3.0, maxiters: int = 5) -> Tuple[float, float]:
    """Sigma-clipped (median, std) of sky samples."""
    med, std = clipped_median_std(arr, sigma=sigma, maxiters=maxiters)
    return float(med), float(std)


def _two_point_axes(grid_y, grid_x, bg_grid, H, W):
    """A spline needs at least two nodes per axis; a mesh one cell high or wide
    (an image shorter or narrower than a cell) has one. Repeat that row/column
    at the image's edges so the surface is constant along that axis."""
    bg_grid = np.asarray(bg_grid, dtype=np.float64)
    if len(grid_y) < 2:
        grid_y = np.array([0.0, max(float(H - 1), 1.0)])
        bg_grid = np.repeat(bg_grid[:1, :], 2, axis=0)
    if len(grid_x) < 2:
        grid_x = np.array([0.0, max(float(W - 1), 1.0)])
        bg_grid = np.repeat(bg_grid[:, :1], 2, axis=1)
    return grid_y, grid_x, bg_grid


def extract_background(img: np.ndarray, mesh_size: int = 256, filter_size: int = 3,
                       clip_sigma: float = 3.0, clip_iters: int = 5,
                       star_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Estimate smooth sky background using mesh-based sigma-clipped statistics."""
    H, W = img.shape
    # Prevent division by zero for tiny images
    if H == 0 or W == 0:
        return np.zeros((H, W), dtype=np.float32)

    ny = max(1, H // mesh_size)
    nx = max(1, W // mesh_size)

    cell_h = H / ny
    cell_w = W / nx

    # Pre-allocate grid with NaN for robust outlier handling
    bg_grid = np.full((ny, nx), np.nan, dtype=np.float64)

    # Pre-compute grid boundaries to avoid repeated float math in loop
    y_edges = np.arange(ny + 1) * cell_h
    x_edges = np.arange(nx + 1) * cell_w

    for iy in range(ny):
        y0 = int(round(y_edges[iy]))
        y1 = min(int(round(y_edges[iy + 1])), H)
        # Optimization: If cell height is 0 (unlikely due to max(1)), skip
        if y1 <= y0: continue

        for ix in range(nx):
            x0 = int(round(x_edges[ix]))
            x1 = min(int(round(x_edges[ix + 1])), W)
            if x1 <= x0: continue

            # Extract cell data once
            cell = img[y0:y1, x0:x1].ravel()
            if cell.size == 0:
                continue

            # Mask out star/galaxy pixels if star_mask provided
            # Ensure mask is sliced and checked efficiently
            if star_mask is not None:
                sm = star_mask[y0:y1, x0:x1].ravel()
                # Check masked fraction first (faster than slicing both)
                masked_count = np.sum(sm >= 0.5)
                if masked_count > 10: # Threshold to avoid overhead for trivial masks
                    bg_pixels = cell[sm < 0.5]
                    if bg_pixels.size > 10:
                        cell = bg_pixels
                    elif masked_count > (sm.size * 0.5):
                        # Cell mostly contaminated - leave as NaN for interpolation
                        continue

            if cell.size == 0:
                continue

            bg_grid[iy, ix] = _sigma_sky(cell, sigma=clip_sigma, maxiters=clip_iters)[0]

    # --- Outlier Rejection & Interpolation ---
    nan_mask = np.isnan(bg_grid)

    # Determine global statistics for outlier rejection
    if np.any(~nan_mask):
        finite_vals = bg_grid[~nan_mask].ravel()
        grid_median, grid_std = _sigma_sky(finite_vals, sigma=3.0, maxiters=5)
    else:
        grid_median, grid_std = 0.0, 1.0

    # Outlier Mask
    outlier_mask = nan_mask.copy()
    if grid_std > 1e-6:
        bright_thresh = grid_median + 2.5 * grid_std
        dim_thresh = grid_median - 2.5 * grid_std
        outlier_mask |= (bg_grid > bright_thresh) | (bg_grid < dim_thresh)

    if np.any(outlier_mask) and not np.all(outlier_mask):
        iy_good, ix_good = np.where(~outlier_mask)
        vals_good = bg_grid[iy_good, ix_good]

        # Normalized coordinates for numerical stability
        y_good = (iy_good.astype(float) + 0.5) / ny
        x_good = (ix_good.astype(float) + 0.5) / nx

        # Polynomial degree selection
        # Ensure enough points for degree 3 (10 params) or fallback to degree 2 (6 params)
        min_samples_poly3 = 15
        is_poly3 = len(y_good) >= min_samples_poly3

        if is_poly3:
            features = np.column_stack([
                np.ones(len(y_good)), y_good, x_good,
                y_good ** 2, y_good * x_good, x_good ** 2,
                y_good ** 3, y_good ** 2 * x_good, y_good * x_good ** 2, x_good ** 3])
        else:
            features = np.column_stack([
                np.ones(len(y_good)), y_good, x_good,
                y_good ** 2, y_good * x_good, x_good ** 2])

        try:
            coeffs, _, _, _ = np.linalg.lstsq(features, vals_good, rcond=None)
            iy_bad, ix_bad = np.where(outlier_mask)
            y_bad = (iy_bad.astype(float) + 0.5) / ny
            x_bad = (ix_bad.astype(float) + 0.5) / nx

            if is_poly3:
                bad_features = np.column_stack([
                    np.ones(len(y_bad)), y_bad, x_bad,
                    y_bad ** 2, y_bad * x_bad, x_bad ** 2,
                    y_bad ** 3, y_bad ** 2 * x_bad, y_bad * x_bad ** 2, x_bad ** 3])
            else:
                bad_features = np.column_stack([
                    np.ones(len(y_bad)), y_bad, x_bad,
                    y_bad ** 2, y_bad * x_bad, x_bad ** 2])

            bg_grid[outlier_mask] = bad_features.dot(coeffs)
        except Exception:
            bg_grid[outlier_mask] = grid_median
    elif np.all(outlier_mask):
        bg_grid[:] = grid_median if np.isfinite(grid_median) else 0.0

    # --- Smoothing ---
    # Median filter to remove grid artifacts
    if filter_size > 1 and min(ny, nx) >= max(filter_size, 12):
        # Ensure array is C-contiguous for median_filter if possible
        if not bg_grid.flags['C_CONTIGUOUS']:
            bg_grid = np.ascontiguousarray(bg_grid)
        bg_grid = ndimage.median_filter(bg_grid, size=filter_size)

    # Gaussian smooth
    if min(ny, nx) >= 4:
        bg_grid = _gaussian_blur(bg_grid.astype(np.float64), 0.8)

    # --- Interpolation to Full Res ---
    grid_y = (np.arange(ny) + 0.5) * cell_h
    grid_x = (np.arange(nx) + 0.5) * cell_w

    # Edge extrapolation using linear logic to avoid spline instability at borders
    if ny >= 2 and nx >= 2:
        ext_grid = np.zeros((ny + 2, nx + 2), dtype=np.float64)
        ext_grid[1:-1, 1:-1] = bg_grid

        # Linear extrapolation for edges (preventing spline overshoot)
        # Top
        dy = grid_y[1] - grid_y[0] if ny > 1 else 1.0
        ext_grid[0, 1:-1] = bg_grid[0, :] + (bg_grid[0, :] - bg_grid[1, :]) * (grid_y[0] / dy)
        # Bottom
        dy = grid_y[-1] - grid_y[-2] if ny > 1 else 1.0
        ext_grid[-1, 1:-1] = bg_grid[-1, :] + (bg_grid[-1, :] - bg_grid[-2, :]) * ((H - 1 - grid_y[-1]) / dy)

        # Left
        dx = grid_x[1] - grid_x[0] if nx > 1 else 1.0
        ext_grid[1:-1, 0] = bg_grid[:, 0] + (bg_grid[:, 0] - bg_grid[:, 1]) * (grid_x[0] / dx)
        # Right
        dx = grid_x[-1] - grid_x[-2] if nx > 1 else 1.0
        ext_grid[1:-1, -1] = bg_grid[:, -1] + (bg_grid[:, -1] - bg_grid[:, -2]) * ((W - 1 - grid_x[-1]) / dx)

        # Corners
        ext_grid[0, 0] = 0.5 * (ext_grid[0, 1] + ext_grid[1, 0])
        ext_grid[0, -1] = 0.5 * (ext_grid[0, -2] + ext_grid[1, -1])
        ext_grid[-1, 0] = 0.5 * (ext_grid[-1, 1] + ext_grid[-2, 0])
        ext_grid[-1, -1] = 0.5 * (ext_grid[-1, -2] + ext_grid[-2, -1])

        ext_y = np.concatenate([[0.0], grid_y, [float(H - 1)]])
        ext_x = np.concatenate([[0.0], grid_x, [float(W - 1)]])

        ky = min(3, ny + 1)
        kx = min(3, nx + 1)
        spline = _rect_bivariate_spline(ext_y, ext_x, ext_grid, kx=kx, ky=ky)
    else:
        grid_y, grid_x, bg_grid = _two_point_axes(grid_y, grid_x, bg_grid, H, W)
        # scipy's first axis (its 'x', degree kx) is the image's y here
        spline = _rect_bivariate_spline(grid_y, grid_x, bg_grid,
                                     kx=min(3, len(grid_y) - 1), ky=min(3, len(grid_x) - 1))

    # Evaluate spline
    background = spline(np.arange(H), np.arange(W)).astype(np.float32)

    # Final Gaussian blur to suppress high-frequency mesh ripple
    blur_sigma = cell_h * 0.5
    if blur_sigma > 0:
        background = _gaussian_blur(background.astype(np.float64), blur_sigma)

    return np.asarray(background, dtype=np.float32)


def apply_background_extraction(rgb: np.ndarray, mesh_size: int = 256,
                                filter_size: int = 3, clip_sigma: float = 3.0,
                                verbose: bool = False,
                                star_mask: Optional[np.ndarray] = None,
                                exclusion_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply per-channel background subtraction with automatic extended-source masking."""
    H, W = rgb.shape[:2]
    if H == 0 or W == 0:
        return rgb.copy()

    lum = luminance(rgb)

    # --- Auto-detect extended source ---
    combined_mask = star_mask.astype(np.float32) if star_mask is not None else np.zeros((H, W), dtype=np.float32)
    # Merge caller-supplied exclusion mask (e.g. comet coma region)
    if exclusion_mask is not None:
        try:
            excl = np.asarray(exclusion_mask, dtype=np.float32)
            if excl.shape == (H, W):
                np.clip(combined_mask + excl, 0.0, 1.0, out=combined_mask)
        except Exception:
            _log.debug("apply_background_extraction: ignored error", exc_info=True)

    try:
        smooth_sigma = max(20.0, min(H, W) / 50.0)
        lum_smooth = gaussian_filter_ds(lum.astype(np.float64), sigma=smooth_sigma)

        border_pix = _border_pixels(lum_smooth)
        sky_med = float(np.median(border_pix))
        sky_std = float(np.std(border_pix))

        peak_y, peak_x = np.unravel_index(np.argmax(lum_smooth), (H, W))
        peak_val = float(lum_smooth[peak_y, peak_x])

        detect_thresh = sky_med + 5.0 * max(sky_std, 1.0)
        frac_bright = float(np.mean(lum_smooth > detect_thresh))

        if peak_val > detect_thresh and frac_bright > 0.005:
            excl_radius = int(min(H, W) * 0.30)
            yy, xx = np.mgrid[:H, :W]
            remaining_lum = lum_smooth.copy()
            primary_peak = peak_val
            n_sources = 0

            for _ in range(3):
                py, px = np.unravel_index(int(np.argmax(remaining_lum)), (H, W))
                pv = float(remaining_lum[py, px])
                if pv <= detect_thresh:
                    break

                # Relative brightness check for secondary sources
                if n_sources > 0:
                    primary_excess = primary_peak - sky_med
                    current_excess = pv - sky_med
                    if primary_excess > 0 and current_excess < 0.5 * primary_excess:
                        break

                dist = np.sqrt((yy - py) ** 2 + (xx - px) ** 2)
                galaxy_mask = (dist < excl_radius).astype(np.float32)
                np.clip(combined_mask + galaxy_mask, 0, 1, out=combined_mask)

                # Mask processed source
                remaining_lum[dist < excl_radius] = float(np.min(remaining_lum))
                n_sources += 1

                if verbose:
                    safe_print(f"    Galaxy mask #{n_sources}: centre=({px},{py}), "
                               f"radius={excl_radius}px")
    except Exception as e:
        safe_print(f"    WARNING: Galaxy detection failed ({e}) — proceeding without exclusion mask")

    # --- Per-channel background subtraction ---
    # Process channels in parallel
    result = np.empty_like(rgb)
    channel_names = ['Red', 'Green', 'Blue']

    def _process_channel(c):
        channel_data = rgb[:, :, c]
        bg = extract_background(channel_data, mesh_size=mesh_size,
                                filter_size=filter_size, clip_sigma=clip_sigma,
                                star_mask=combined_mask)
        return c, (channel_data - bg)

    with ThreadPoolExecutor(max_workers=3) as executor:
        for c, ch_result in executor.map(_process_channel, range(3)):
            result[:, :, c] = ch_result

    if verbose:
        for c in range(3):
            bg_median = float(np.median(rgb[:, :, c] - result[:, :, c]))
            safe_print(f"    {channel_names[c]}: bg_median={bg_median:.1f}")

    return result


def _reject_bright_cells(bg_grid: np.ndarray, pixel_sigma: float,
                         k: float = 3.0) -> np.ndarray:
    """NaN out mesh cells standing ``k`` pixel-noise sigmas above their 5x5
    neighbourhood's median.

    The star mask covers a star's core only (a 4 px Gaussian), so a
    saturated star's halo fills a whole fine-mesh cell: on Mizar the cell
    holding Alcor measured ~9750 ADU on a sky near 0 (27 sigma). Subtracted,
    that cell left a dark hole; worse, the nearest-cell fill copied it
    across every cell excluded around Mizar, a dark bar between the two
    stars. The residuals this step removes are a fraction of the pixel
    noise, so such a cell is a source, not sky; it is refilled from its
    neighbours like any other excluded cell. The threshold is the *pixel*
    noise, not the scatter of the cell medians (which average the noise
    away): against that, a faint galaxy disk or a corner glow would count
    as a source too.
    """
    valid = ~np.isnan(bg_grid)
    if valid.sum() < 9 or min(bg_grid.shape) < 3 or not pixel_sigma > 0:
        return bg_grid
    filled = bg_grid
    if not valid.all():
        _, nn_idx = ndimage.distance_transform_edt(~valid, return_indices=True)
        filled = bg_grid[nn_idx[0], nn_idx[1]]
    local = ndimage.median_filter(filled, size=5, mode='nearest')
    bright = valid & (bg_grid - local > k * pixel_sigma)
    if not bright.any():
        return bg_grid
    out = bg_grid.copy()
    out[bright] = np.nan
    return out


def _harmonic_fill(grid: np.ndarray, holes: np.ndarray, iters: int = 500) -> np.ndarray:
    """Fill ``holes`` in a small mesh grid with the smooth (Laplace) surface
    through the cells around them. Copying the nearest valid cell instead
    streaked one cell's value across a whole excluded disk -- on Mizar a
    halo cell beside Alcor, a dark bar right across the region excluded
    around Mizar."""
    if HAS_NATIVE and hasattr(_native, 'harmonic_fill'):
        try:
            return np.asarray(_native.harmonic_fill(
                np.ascontiguousarray(grid, dtype=np.float64),
                np.ascontiguousarray(holes, dtype=np.bool_),
                int(iters), 1e-3))
        except Exception:
            _log.debug("native harmonic fill failed; using numpy", exc_info=True)
    _, nn_idx = ndimage.distance_transform_edt(holes, return_indices=True)
    out = grid[nn_idx[0], nn_idx[1]].astype(np.float64)
    for _ in range(iters):
        p = np.pad(out, 1, mode='edge')
        avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        step = np.abs(avg[holes] - out[holes]).max()
        out[holes] = avg[holes]
        if step < 1e-3:
            break
    return out


def remove_sky_residual(img: np.ndarray, mesh_size: int = 128,
                       filter_size: int = 3,
                       star_mask: Optional[np.ndarray] = None,
                       verbose: bool = False,
                       exclusion_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Remove smooth sky residuals revealed by denoising.

    ``exclusion_mask`` (0-1, full-resolution, e.g. postprocess.py's
    ``--galaxy-mode``/``--comet-mode`` exclusion ellipse): this function has
    its own independent extended-source detection below (a much stricter
    5-sigma threshold, a fixed-radius circle rather than a shape-tracking
    ellipse, capped at the 3 brightest peaks) -- adequate for catching a
    bright star/galaxy core the caller didn't already know about, but not a
    substitute for a caller-supplied mask fit to the actual object. Without
    this parameter, a large diffuse galaxy's faint outer disk (well under
    5-sigma) got zero protection here even when DBE's own exclusion mask
    (this function runs right after DBE, up to 3x per postprocess_stack
    call) correctly protected it one step earlier -- confirmed as a real
    cause of galaxy detail/extent loss surviving the fix to
    desktop_app.py's explicit-flag freeze.
    """
    H, W = img.shape[:2]
    if H == 0 or W == 0:
        return img.astype(np.float32)

    lum = luminance(img)

    # --- Detect extended sources ---
    cell_excluded = np.zeros((max(1, H // mesh_size), max(1, W // mesh_size)), dtype=bool)
    if exclusion_mask is not None:
        ny, nx = cell_excluded.shape
        cell_h, cell_w = H / ny, W / nx
        for iy in range(ny):
            y0, y1 = int(round(iy * cell_h)), min(int(round((iy + 1) * cell_h)), H)
            for ix in range(nx):
                x0, x1 = int(round(ix * cell_w)), min(int(round((ix + 1) * cell_w)), W)
                # A cell counts as excluded once the caller's mask covers a
                # real majority of it, not just a sliver at its edge.
                if float(np.mean(exclusion_mask[y0:y1, x0:x1])) > 0.5:
                    cell_excluded[iy, ix] = True

    # Excluding a cell from the *fit* only keeps it from biasing its own
    # sample -- the cell still gets a background *value*, interpolated from
    # its (possibly also object-contaminated) neighbors. For a smoothly-
    # tapering object with no hard edge (a galaxy's outer disk/arms), that
    # interpolated value comes out inflated near the object regardless, and
    # got subtracted right through it -- confirmed as the actual cause of
    # galaxy loss surviving both the exclusion-mask threading and the DBE
    # dense-field fix. The real fix isn't a better estimate of "background
    # under the galaxy" (there isn't a clean one to have); it's to not
    # subtract anything there at all. Feathered (not a hard cutoff) so the
    # transition at the mask edge doesn't leave a visible seam.
    _feather_protect = None
    if exclusion_mask is not None:
        try:
            # a blurred binary ellipse: smooth at this sigma, so downsampled from 8 px
            _feather_protect = np.clip(gaussian_filter_ds(
                np.asarray(exclusion_mask, dtype=np.float64),
                sigma=max(mesh_size * 0.5, 8.0), ds_threshold=8.0), 0.0, 1.0)
        except Exception:
            _feather_protect = None
    try:
        smooth_sigma = max(20.0, min(H, W) / 50.0)
        lum_smooth = gaussian_filter_ds(lum.astype(np.float64), sigma=smooth_sigma)
        border_pix = _border_pixels(lum_smooth)
        sky_med = float(np.median(border_pix))
        sky_std = float(np.std(border_pix))
        detect_thresh = sky_med + 5.0 * max(sky_std, 1.0)
        frac_bright = float(np.mean(lum_smooth > detect_thresh))

        if frac_bright > 0.005:
            ny = max(1, H // mesh_size)
            nx = max(1, W // mesh_size)
            cell_h = H / ny
            cell_w = W / nx
            excl_radius = int(min(H, W) * 0.30)

            remaining_lum = lum_smooth.copy()
            primary_peak = float(np.max(remaining_lum))

            # Pre-compute full-res pixel grid and cell-centre grids once
            yy, xx = np.mgrid[:H, :W]
            cell_cy = (np.arange(ny) + 0.5) * cell_h  # (ny,)
            cell_cx = (np.arange(nx) + 0.5) * cell_w  # (nx,)
            cy_grid, cx_grid = np.meshgrid(cell_cy, cell_cx, indexing='ij')  # (ny, nx)

            for _src_i in range(3):
                py, px = np.unravel_index(int(np.argmax(remaining_lum)), (H, W))
                pv = float(remaining_lum[py, px])
                if pv <= detect_thresh:
                    break

                if _src_i > 0:
                    primary_excess = primary_peak - sky_med
                    current_excess = pv - sky_med
                    if primary_excess > 0 and current_excess < 0.5 * primary_excess:
                        break

                # Vectorised cell exclusion (replaces O(ny*nx) Python loop)
                cell_excluded |= (
                    np.sqrt((cy_grid - py) ** 2 + (cx_grid - px) ** 2) < excl_radius
                )

                # Suppress this source region to find next peak
                dist = np.sqrt((yy - py) ** 2 + (xx - px) ** 2)
                remaining_lum[dist < excl_radius] = float(np.min(remaining_lum))
    except Exception:
        _log.debug("remove_sky_residual: ignored error", exc_info=True)

    result = np.empty_like(img, dtype=np.float32)

    def _mesh_median_grid_numpy(ch, ny, nx):
        bg_grid = np.full((ny, nx), np.nan, dtype=np.float64)
        for iy in range(ny):
            if cell_excluded[iy, :].all():
                bg_grid[iy, :] = np.nan
                continue

            y0 = int(round(iy * (H/ny)))
            y1 = min(int(round((iy + 1) * (H/ny))), H)

            for ix in range(nx):
                if cell_excluded[iy, ix]:
                    bg_grid[iy, ix] = np.nan
                    continue

                x0 = int(round(ix * (W/nx)))
                x1 = min(int(round((ix + 1) * (W/nx))), W)

                cell = ch[y0:y1, x0:x1].ravel()
                if cell.size == 0: continue

                if star_mask is not None:
                    sm = star_mask[y0:y1, x0:x1].ravel()
                    cell = cell[sm < 0.5]

                if len(cell) > 0:
                    bg_grid[iy, ix] = float(np.median(cell))
        return bg_grid

    def _process_channel(c):
        ch = img[:, :, c].astype(np.float64)
        ny, nx = cell_excluded.shape

        # This loop runs 9x/stack (broad + 2 fine passes x 3 channels) on the
        # default pipeline (also hit as a DBE/wavelet-BG fallback), and
        # per-cell np.median call overhead -- not per-cell compute -- is what
        # dominates at typical mesh sizes, so the native kernel fuses the
        # whole grid into one pass instead of speeding up a single cell.
        if HAS_NATIVE and hasattr(_native, 'mesh_median_grid'):
            sm = star_mask if star_mask is not None else np.zeros((1, 1), dtype=np.float32)
            bg_grid = np.asarray(_native.mesh_median_grid(
                np.ascontiguousarray(ch, dtype=np.float64),
                np.ascontiguousarray(sm, dtype=np.float32),
                star_mask is not None,
                np.ascontiguousarray(cell_excluded, dtype=np.uint8),
                ny, nx))
        else:
            bg_grid = _mesh_median_grid_numpy(ch, ny, nx)

        _sample = ch[::4, ::4]
        _pixel_sigma = 1.4826 * float(np.median(np.abs(_sample - np.median(_sample))))
        bg_grid = _reject_bright_cells(bg_grid, _pixel_sigma)

        # Interpolation
        if np.all(np.isnan(bg_grid)):
            bg_grid[:] = 0.0
        elif np.any(np.isnan(bg_grid)):
            nan_mask = np.isnan(bg_grid)
            try:
                bg_grid = _harmonic_fill(bg_grid, nan_mask)
            except Exception:
                bg_grid[nan_mask] = float(np.nanmedian(bg_grid))

        if filter_size > 1 and min(ny, nx) >= filter_size:
            bg_grid = ndimage.median_filter(bg_grid, size=filter_size)

        if min(ny, nx) >= 4:
            bg_grid = _gaussian_blur(bg_grid.astype(np.float64), 0.8)

        grid_y = (np.arange(ny) + 0.5) * (H / ny)
        grid_x = (np.arange(nx) + 0.5) * (W / nx)

        if ny >= 2 and nx >= 2:
            ext_grid = np.zeros((ny + 2, nx + 2), dtype=np.float64)
            ext_grid[1:-1, 1:-1] = bg_grid
            # Linear Extrapolation Logic reused for brevity
            dy = grid_y[1] - grid_y[0] if ny > 1 else 1.0
            ext_grid[0, 1:-1] = bg_grid[0, :] + (bg_grid[0, :] - bg_grid[1, :]) * (grid_y[0] / dy)
            dy = grid_y[-1] - grid_y[-2] if ny > 1 else 1.0
            ext_grid[-1, 1:-1] = bg_grid[-1, :] + (bg_grid[-1, :] - bg_grid[-2, :]) * ((H - 1 - grid_y[-1]) / dy)
            dx = grid_x[1] - grid_x[0] if nx > 1 else 1.0
            ext_grid[1:-1, 0] = bg_grid[:, 0] + (bg_grid[:, 0] - bg_grid[:, 1]) * (grid_x[0] / dx)
            dx = grid_x[-1] - grid_x[-2] if nx > 1 else 1.0
            ext_grid[1:-1, -1] = bg_grid[:, -1] + (bg_grid[:, -1] - bg_grid[:, -2]) * ((W - 1 - grid_x[-1]) / dx)
            ext_grid[0, 0] = 0.5 * (ext_grid[0, 1] + ext_grid[1, 0])
            ext_grid[0, -1] = 0.5 * (ext_grid[0, -2] + ext_grid[1, -1])
            ext_grid[-1, 0] = 0.5 * (ext_grid[-1, 1] + ext_grid[-2, 0])
            ext_grid[-1, -1] = 0.5 * (ext_grid[-1, -2] + ext_grid[-2, -1])
            ext_y = np.concatenate([[0.0], grid_y, [float(H - 1)]])
            ext_x = np.concatenate([[0.0], grid_x, [float(W - 1)]])
            spline = _rect_bivariate_spline(ext_y, ext_x, ext_grid, kx=min(3, nx+1), ky=min(3, ny+1))
        else:
            gy, gx, gg = _two_point_axes(grid_y, grid_x, bg_grid, H, W)
            spline = _rect_bivariate_spline(gy, gx, gg, kx=min(3, len(gy) - 1), ky=min(3, len(gx) - 1))

        background = spline(np.arange(H), np.arange(W)).astype(np.float64)
        blur_sigma = (H/ny) * 0.5
        if blur_sigma > 0:
            # A spline through a mesh of >= 2*blur_sigma cells has nothing near a
            # 4x-downsampled grid's Nyquist limit, so the downsampled blur applies
            # from 8 px, not gaussian_filter_ds's general 24 px threshold (sigma
            # 16-20 here ran at full resolution: ~1.8 s a call, 9 calls a stack).
            background = gaussian_filter_ds(background, sigma=blur_sigma, ds_threshold=8.0)

        if _feather_protect is not None:
            background = background * (1.0 - _feather_protect)

        result[:, :, c] = (ch - background).astype(np.float32)
        if verbose:
            safe_print(f"    Channel {c}: residual median={float(np.median(background)):.2f}")

    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(_process_channel, range(3)))

    return result


def sky_floor_normalize(rgb: np.ndarray, star_mask: Optional[np.ndarray] = None,
                        verbose: bool = False) -> np.ndarray:
    """Drive the constant sky pedestal to zero."""
    H, W = rgb.shape[:2]
    if H == 0 or W == 0:
        return rgb.copy()

    result = rgb.copy()
    lum = luminance(rgb)

    # --- Build source mask ---
    src_mask = np.zeros((H, W), dtype=np.float32)
    if star_mask is not None:
        np.clip(src_mask + star_mask, 0, 1, out=src_mask)

    # --- Detect emission in border for sky floor estimation ---
    border_lum = _border_pixels(lum)
    sky_med, sky_std = _sigma_sky(border_lum)

    # --- Mask extended sources ---
    smooth_sigma = max(5.0, min(H, W) / 200.0)
    lum_smooth = gaussian_filter_ds(lum.astype(np.float64), sigma=smooth_sigma)
    src_thresh = sky_med + 2.0 * max(sky_std, 1.0)
    np.clip(src_mask + (lum_smooth > src_thresh).astype(np.float32), 0, 1, out=src_mask)

    sky_pix_mask = src_mask < 0.5     # True where it is pure sky

    if sky_pix_mask.sum() < 1000:
        if verbose:
            safe_print("  Sky floor: too few sky pixels to normalise, skipping")
        return result

    sky_frac = 100.0 * sky_pix_mask.sum() / (H * W)

    # --- Per-channel floor subtraction ---
    floors = []
    for c in range(3):
        ch_sky = rgb[:, :, c][sky_pix_mask]
        floor, _ = _sigma_sky(ch_sky, sigma=3.0, maxiters=5)
        floors.append(floor)
        result[:, :, c] -= floor

    # Do NOT clip negatives to zero here.  Floor subtraction shifts the sky
    # noise distribution to centre on zero, so roughly half the sky pixels
    # will be slightly negative.  Hard-clipping those to zero creates a
    # one-sided truncation that makes faint nebula pixels indistinguishable
    # from over-subtracted sky, producing black mottling in the stretch.
    # The stretch functions handle the black point independently.

    if verbose:
        safe_print(f"  Sky floor: {sky_frac:.1f}% sky pixels used, "
                   f"floors subtracted R={floors[0]:.2f} G={floors[1]:.2f} "
                   f"B={floors[2]:.2f} ADU")

    return result


def _flatten_edge_glow(lum_smooth: np.ndarray, sky_med: float, sky_std: float) -> np.ndarray:
    """Return ``lum_smooth`` with edge-anchored glow components set to ``sky_med``.

    A component of the above-sky region (light pollution, a lamp, moonlight
    brightening toward a corner) whose smoothed peak lies within the frame's
    border band is a gradient cut off by the sensor edge, not a compact
    object. Only components larger than 2% of the frame are flattened, so a
    star or small object that happens to sit near the edge is left alone.
    """
    H, W = lum_smooth.shape
    border = max(4, int(min(H, W) * 0.05))
    labeled, n = ndimage.label(lum_smooth > sky_med + 1.0 * max(sky_std, 1.0))
    if n == 0:
        return lum_smooth
    min_area = 0.02 * H * W
    out = lum_smooth
    areas = np.bincount(labeled.ravel(), minlength=n + 1)
    for i in np.nonzero(areas[1:] > min_area)[0] + 1:
        comp = labeled == i
        py, px = np.unravel_index(int(np.argmax(np.where(comp, lum_smooth, -np.inf))), (H, W))
        if py < border or py >= H - border or px < border or px >= W - border:
            if out is lum_smooth:
                out = lum_smooth.copy()
            out[comp] = sky_med
    return out


# A sky that ramps across the frame by more than this share of its own level is a gradient
# (a cloud edge, a lamp, twilight), not a nebula. Measured on 28 stacks of 14 targets: 0.005-0.065
# on 27 of them, nebulae included; 0.31 on the Eagle of 2026-08-25, where it changed from frame to
# frame. M24's star cloud (0.38) passes it too; its picture hardly changes.
_SKY_RAMP_MIN_FRAC = 0.15


def _robust_surface(b: np.ndarray, degree: int) -> np.ndarray:
    """Polynomial surface of ``degree`` 1 or 2 fitted to ``b`` with Huber weights, on ``b``'s grid."""
    y, x = np.mgrid[-1:1:b.shape[0] * 1j, -1:1:b.shape[1] * 1j]
    terms = [np.ones_like(x), x, y] + ([x * x, x * y, y * y] if degree == 2 else [])
    A = np.stack([t.ravel() for t in terms], axis=1)
    v = b.ravel()
    w = np.ones(v.size)
    for _ in range(20):
        coef = np.linalg.lstsq(A * w[:, None], v * w, rcond=None)[0]
        r = v - A @ coef
        s = 1.4826 * float(np.median(np.abs(r))) + 1e-9
        w = np.sqrt(1.0 / np.maximum(1.0, np.abs(r) / (1.5 * s)))
    return (A @ coef).reshape(b.shape)


def _steep_sky_ramp(lum_smooth: np.ndarray, noise: float) -> Tuple[float, Optional[np.ndarray]]:
    """(the sky's ramp across the frame as a share of its level, its smooth surface) when the
    ramp is steep enough to be a gradient (``_SKY_RAMP_MIN_FRAC``), else (0, None).

    A robustly fitted plane must leave less than half of the smoothed luminance's spread: a
    bright nebula in part of the frame does not follow one. Declined when the level is not
    well above the pixel ``noise``: the sky of a background-subtracted stack is near zero,
    and a share of it says nothing. A nebula about as bright as the sky also hides the ramp
    from the fit, and then the usual masking applies."""
    b = np.asarray(lum_smooth[::32, ::32], dtype=np.float64)
    level = float(np.median(b))
    if b.size < 100 or not level > 5.0 * noise:
        return 0.0, None
    plane = _robust_surface(b, 1)

    def spread(a):
        return float(np.subtract(*np.percentile(a, [84, 16])))

    ramp = float(np.ptp(plane)) / level
    if ramp < _SKY_RAMP_MIN_FRAC or spread(b - plane) > 0.5 * spread(b):
        return 0.0, None
    H, W = lum_smooth.shape
    grid = np.meshgrid(np.arange(H) / 32.0, np.arange(W) / 32.0, indexing='ij')
    surface = ndimage.map_coordinates(_robust_surface(b, 2) - level, grid, order=1, mode='nearest')
    return ramp, surface


def _channel_sky(channel: np.ndarray) -> float:
    """Sky level of one channel, measured as ``_dbe_prepare_emission_mask``
    measures the luminance sky (sigma-clipped border of a broad blur).

    The patch sampler's brightness cut must use the channel's own sky: on a
    colour-calibrated stack the channels' skies differ by far more than the
    cut's 2 sky sigma (Sunflower: R 12106, G 16885, B 18485 ADU against a
    luminance sky near 15600), so against the luminance sky every G and B
    patch was rejected and DBE fell back to the mesh for both -- 3.4 s slower,
    and only R was modelled by DBE."""
    H, W = channel.shape
    smooth = gaussian_filter_ds(np.asarray(channel, dtype=np.float64),
                                sigma=max(20.0, min(H, W) / 50.0))
    return _sigma_sky(_border_pixels(smooth))[0]


def _dbe_prepare_emission_mask(rgb: np.ndarray, star_mask: Optional[np.ndarray],
                               exclusion_mask: Optional[np.ndarray],
                               verbose: bool, label: str,
                               diffuse_threshold_sigma: float = 1.0,
                               halpha_sigma: float = 0.0
                               ) -> Tuple[np.ndarray, float, float, bool]:
    """Shared emission-mask setup for DBE-family background extractors
    (dynamic_background_extraction, wavelet_background_extraction).
    Returns (emission_mask, sky_med, sky_std, dense_field)."""
    H, W = rgb.shape[:2]
    lum = luminance(rgb).astype(np.float64)
    smooth_sigma = max(20.0, min(H, W) / 50.0)
    lum_smooth = gaussian_filter_ds(lum, sigma=smooth_sigma)
    sky_med, sky_std = _sigma_sky(_border_pixels(lum_smooth))

    if exclusion_mask is not None:
        # A caller-supplied exclusion (galaxy/comet mode) already protects the
        # target explicitly, so a gradient anchored on the frame edge is not
        # the target -- let DBE model it as background instead of preserving
        # it as "emission".
        lum_smooth = _flatten_edge_glow(lum_smooth, sky_med, sky_std)
    # A steep ramp across the frame passes every test for diffuse nebulosity below: its bright
    # half was kept as nebula and showed as a coloured slab with a sharp edge. Such a sky is
    # not searched for diffuse light by brightness, and brighter objects are found with the ramp
    # taken out. The colour mask below stays: it protects red nebulosity on such a sky.
    ramp, surface = (_steep_sky_ramp(lum_smooth, _pixel_noise_sigma(lum))
                     if exclusion_mask is None else (0.0, None))
    sky_level = (sky_med, sky_std)          # what the caller samples against
    if ramp:
        safe_print(f"    {label}: the sky ramps by {ramp:.0%} across the frame, a gradient and not "
                   "nebula: all of it is modelled (faint nebulosity filling the frame may go with it)")
        lum_smooth = lum_smooth - surface
        sky_med, sky_std = _sigma_sky(_border_pixels(lum_smooth))
        # The surface follows the ramp to a few percent. The object test masks down to 2.5
        # sigma, so this keeps what is under a tenth of the ramp out of the mask.
        sky_std = max(sky_std, 0.04 * float(np.ptp(surface)))
    # With a caller-supplied exclusion (galaxy/comet mode) the target is already
    # protected, so the diffuse-emission rule -- built to save faint nebulosity --
    # only protects residual sky gradient: on a real galaxy field (Sunflower, 158
    # frames) it masked 59% of the frame, DBE sampled only the darker remainder,
    # and the unmodelled gradient came out of the stretch as large coloured blobs.
    emission_mask = _build_emission_mask(lum, star_mask, lum_smooth, sky_med, sky_std,
                                         diffuse=exclusion_mask is None and not ramp,
                                         diffuse_threshold_sigma=diffuse_threshold_sigma)
    if halpha_sigma > 0 and exclusion_mask is None and rgb.ndim == 3 and rgb.shape[2] == 3:
        halpha = _halpha_excess_mask(rgb, smooth_sigma, halpha_sigma)
        if halpha is not None:
            if verbose:
                safe_print(f"    {label}: H-alpha excess masks {float(halpha.mean()) * 100.0:.1f}%"
                           " of image")
            np.maximum(emission_mask, halpha, out=emission_mask)
    if exclusion_mask is not None:
        try:
            excl = np.asarray(exclusion_mask, dtype=np.float32)
            if excl.shape == emission_mask.shape:
                np.clip(emission_mask + excl, 0.0, 1.0, out=emission_mask)
        except Exception:
            _log.debug("_dbe_prepare_emission_mask: ignored error", exc_info=True)

    masked_pct = float(np.mean(emission_mask >= 0.5))
    dense_field = masked_pct > Config.DBE_DENSE_FIELD_THRESH
    if verbose:
        safe_print(f"    {label}: emission mask covers {masked_pct * 100.0:.1f}% of image"
                   + (" (dense star field — sigma-clip mesh fallback)" if dense_field else ""))
    elif dense_field:
        safe_print(f"    {label}: dense star field detected ({masked_pct * 100.0:.0f}% masked) "
                   f"— using sigma-clip mesh without emission mask")
    return emission_mask, *sky_level, dense_field


def _halpha_excess_mask(rgb: np.ndarray, smooth_sigma: float,
                        k_sigma: float) -> Optional[np.ndarray]:
    """Large-scale H-alpha emission, told from sky by colour, not brightness.

    The brightness test measures "above sky" from the frame's border; when a faint
    nebula fills most of the frame (IC 434 behind the Horsehead) the border sky
    is the nebula, it is never masked, and DBE fits it away with the gradient.
    Its colour still sets it apart: red light in excess of the frame's own sky
    colour, ``R - k G`` with ``k`` the lower-quartile R/G ratio of the smoothed
    frame, against the sky's light pollution and a bright star's glare, which
    follow the sky colour. Pixels whose excess clears the frame's lower quartile
    by ``k_sigma`` robust sigmas are masked; None when nothing is.

    Only for emission nebulae (``--auto`` sets ``dbe_halpha_mask``): the excess
    is relative to the frame's own spread, so on a galaxy, cluster or star field
    it marks 11-35% of the frame -- reddish light-pollution gradient -- which DBE
    would then leave in."""
    r = gaussian_filter_ds(rgb[:, :, 0].astype(np.float64), sigma=smooth_sigma)
    g = gaussian_filter_ds(rgb[:, :, 1].astype(np.float64), sigma=smooth_sigma)
    sub = (slice(None, None, 8), slice(None, None, 8))
    rs, gs = r[sub], g[sub]
    ok = gs > 0
    if ok.sum() < 100:
        return None
    k = float(np.percentile(rs[ok] / gs[ok], 25))
    ex = r - k * g
    exs = ex[sub]
    base = float(np.percentile(exs, 25))
    # spread of the excess on sky: the lower half of the distribution, mirrored
    low = exs[exs <= np.median(exs)]
    sig = 1.4826 * float(np.median(np.abs(low - np.median(low)))) if low.size > 10 else 0.0
    if sig <= 0:
        return None
    mask = ex > base + k_sigma * sig
    if not mask.any():
        return None
    return mask.astype(np.float32)


def _pixel_noise_sigma(lum: np.ndarray) -> float:
    """Per-pixel noise of a luminance plane: MAD of the plane minus its 8 px Gaussian blur.

    The blur removes gradients and nebulosity but almost none of the pixel noise (stack noise
    is correlated over 1-2 px), so unlike a global sigma-clipped std it does not read a
    gradient as noise. Stars are rare enough for the MAD to ignore."""
    hp = lum - _gaussian_blur(np.ascontiguousarray(lum, dtype=np.float32), 8.0)
    s = np.asarray(hp[::3, ::3], dtype=np.float64)
    return 1.4826 * float(np.median(np.abs(s - np.median(s))))


def _star_wing_radius(lum: np.ndarray, cy: float, cx: float, sigma: float,
                      k: float, max_radius: int, min_radius: float, step: int = 2) -> float:
    """Radius (px) at which a star's wing sinks below ``k * sigma`` above the local sky.

    Annular medians of ``lum`` around (cy, cx) in ``step`` px bins (robust to neighbouring
    stars covering less than half an annulus); the local sky is the median of the outer
    fifth of the bins, so a linear gradient (which averages out in an annulus) and the
    pedestal drop out. The radius is where the excess first stays under the threshold for
    three bins in a row; ``max_radius`` if it never does."""
    H, W = lum.shape
    R = int(max_radius) // step * step
    y0, y1 = max(0, int(cy) - R), min(H, int(cy) + R + 1)
    x0, x1 = max(0, int(cx) - R), min(W, int(cx) + R + 1)
    r = np.hypot(np.arange(y0, y1)[:, None] - cy, np.arange(x0, x1)[None, :] - cx)
    sel = r < R
    rb = (r[sel] / step).astype(np.int64)
    v = np.asarray(lum[y0:y1, x0:x1], dtype=np.float64)[sel]
    nb = R // step
    counts = np.bincount(rb, minlength=nb)[:nb]
    ok = counts >= 8
    if ok.sum() < 10:
        return float(min_radius)
    v_sorted = v[np.lexsort((v, rb))]
    starts = np.cumsum(np.bincount(rb, minlength=nb + 1))[:nb] - counts
    med = np.full(nb, np.nan)
    med[ok] = v_sorted[(starts + counts // 2)[ok]]
    valid = np.flatnonzero(ok)
    sky = float(np.median(med[valid[-max(3, len(valid) // 5):]]))
    below = ~((med - sky) >= k * sigma)         # NaN (off-frame) bins count as below
    for b in range(int(min_radius // step), nb - 2):
        if below[b] and below[b + 1] and below[b + 2]:
            return float(max(min_radius, b * step))
    return float(R)


def wing_aware_star_mask(lum: np.ndarray, sources, base_mask: Optional[np.ndarray] = None,
                         noise: Optional[float] = None, verbose: bool = False) -> np.ndarray:
    """Star mask for background *sampling* with a radius that grows with the star's brightness.

    The mask DBE normally gets (``quality.generate_star_mask``) is a 4 px FWHM blob at every
    star. A bright star's wing falls only as ~r^-2.5, so tens of pixels out it is still far
    above what a background patch median resolves: the patches around it sample wing light
    as sky, the fitted surface bumps up there, and the subtraction digs a dark moat. Here each
    bright star is masked to where its own measured profile reaches ``Config.WING_MASK_K``
    pixel sigmas (``_star_wing_radius``), the brightest first, until the discs' summed area
    reaches ``Config.WING_MASK_MAX_AREA_FRAC`` of the frame. Returns ``base_mask`` (or zeros)
    with those discs added; for background sampling only -- denoising and deconvolution keep
    the compact mask."""
    H, W = lum.shape
    out = (np.array(base_mask, dtype=np.float32, copy=True) if base_mask is not None
           else np.zeros((H, W), dtype=np.float32))
    if sources is None or len(sources) == 0:
        return out
    sigma = float(noise) if noise else _pixel_noise_sigma(lum)
    if not np.isfinite(sigma) or sigma <= 0:
        return out
    k = Config.WING_MASK_K
    max_r = min(int(Config.WING_MASK_MAX_RADIUS), min(H, W) // 2)
    min_r = 4.0
    budget = Config.WING_MASK_MAX_AREA_FRAC * H * W
    area = 0.0
    n_wide = 0
    order = np.argsort(-np.asarray(sources['flux'], dtype=np.float64))[:Config.WING_MASK_MAX_STARS]
    for i in order:
        cy, cx = float(sources['ycentroid'][i]), float(sources['xcentroid'][i])
        iy, ix = int(round(cy)), int(round(cx))
        if not (0 <= iy < H and 0 <= ix < W):
            continue
        near = lum[max(0, iy - 12):iy + 13, max(0, ix - 12):ix + 13]
        if lum[iy, ix] - np.median(near) < Config.WING_MASK_MIN_PEAK_SIGMA * sigma:
            continue
        rad = _star_wing_radius(lum, cy, cx, sigma, k, max_r, min_r)
        if rad <= min_r + 2.0:
            continue
        area += np.pi * rad * rad
        if area > budget:
            break
        y0, y1 = max(0, int(cy - rad) - 2), min(H, int(cy + rad) + 3)
        x0, x1 = max(0, int(cx - rad) - 2), min(W, int(cx + rad) + 3)
        rr = np.hypot(np.arange(y0, y1)[:, None] - cy, np.arange(x0, x1)[None, :] - cx)
        np.maximum(out[y0:y1, x0:x1], np.clip(rad + 1.0 - rr, 0.0, 1.0).astype(np.float32),
                   out=out[y0:y1, x0:x1])
        n_wide += 1
    if verbose and n_wide:
        safe_print(f"    Wing-aware star mask: {n_wide} bright stars masked beyond their cores "
                   f"(+{100.0 * (np.mean(out >= 0.5) - (np.mean(base_mask >= 0.5) if base_mask is not None else 0.0)):.1f}% of frame)")
    return out


# ============ Dynamic Background Extraction (DBE) =========


def _build_emission_mask(lum: np.ndarray, star_mask: Optional[np.ndarray],
                         lum_smooth: np.ndarray,
                         sky_med: float, sky_std: float,
                         diffuse: bool = True,
                         diffuse_threshold_sigma: float = 1.0) -> np.ndarray:
    """Build a float32 exclusion mask (1 = emission/star, 0 = safe background)."""
    H, W = lum.shape
    emission = np.zeros((H, W), dtype=np.float32)

    if star_mask is not None:
        np.clip(emission + star_mask, 0.0, 1.0, out=emission)

    detect_thresh = sky_med + 5.0 * max(sky_std, 1.0)
    frac_bright = float(np.mean(lum_smooth > detect_thresh))

    if frac_bright > 0.005:
        dil_radius = max(15, int(min(H, W) * 0.02))
        r = dil_radius

        remaining_lum = lum_smooth.copy()
        primary_peak = float(np.max(remaining_lum))

        for src_i in range(3):
            py, px = np.unravel_index(int(np.argmax(remaining_lum)), (H, W))
            pv = float(remaining_lum[py, px])
            if pv <= detect_thresh:
                break

            if src_i > 0:
                if (primary_peak - sky_med) > 0:
                    if (pv - sky_med) < 0.5 * (primary_peak - sky_med):
                        break

            src_thresh = sky_med + 0.5 * (detect_thresh - sky_med)
            src_binary = (lum_smooth > src_thresh).astype(np.uint8)

            # Dilation by a disk of radius r == "within Euclidean distance r
            # of a True pixel", so a distance transform gives the exact same
            # mask as scipy.ndimage.binary_dilation(src_binary, structure=disk)
            # (verified bit-exact) -- and does it in ~O(H*W), not O(H*W*r^2).
            # binary_dilation's generic morphology path is fine for a
            # scattered mask but measured 16s on one real contiguous bright
            # source at this frame size/radius (a big galaxy/comet core, not
            # a handful of stars); the EDT route was 0.37s on the same mask.
            dilated = (ndimage.distance_transform_edt(1 - src_binary) <= r).astype(np.float32)

            np.clip(emission + dilated, 0.0, 1.0, out=emission)
            # Blank out processed source
            remaining_lum[emission > 0.5] = float(np.min(remaining_lum))

    # Diffuse extended emission: large, low-contrast nebulosity that never
    # reaches the compact-source 5-sigma bar above (real signal, but under
    # ~1 sigma above sky per pixel) is otherwise invisible to the detector
    # above -- DBE then samples it as "background" and fits/subtracts it,
    # silently erasing the nebula from the output. lum_smooth is already
    # smoothed at a scale (sigma = max(20, min(H,W)/50)) large enough that
    # pixel noise averages down far below sky_std, so a modest absolute
    # threshold against the *unsmoothed* sky_std reliably separates real
    # large-scale signal from residual smoothed noise without needing
    # per-pixel significance. pre_gradient_removal already runs before DBE,
    # so most smooth optical vignetting/gradient is gone by this point --
    # what's left this broad is far more likely real extended emission than
    # gradient residual.
    if diffuse:
        diffuse_thresh = sky_med + diffuse_threshold_sigma * max(sky_std, 1.0)
        diffuse_binary = (lum_smooth > diffuse_thresh).astype(np.float32)
        if diffuse_binary.any():
            np.clip(emission + diffuse_binary, 0.0, 1.0, out=emission)

    return emission


def _patch_entropy(pixels: np.ndarray, n_bins: int = 16) -> float:
    """Shannon entropy of a pixel sample (lower = more uniform = better background).

    Uses a fixed-width histogram with ``n_bins`` bins spanning the pixel
    range.  Returns 0 for constant patches and log2(n_bins) for perfectly
    uniform histograms.  Sky-background patches are nearly Gaussian around
    the sky mean and have low entropy; patches contaminated by stars or
    nebula emission have high entropy and should be down-weighted.
    """
    if len(pixels) < 4:
        return 0.0
    mn, mx = float(pixels.min()), float(pixels.max())
    rng = mx - mn
    if rng < 1e-12:
        return 0.0
    counts, _ = np.histogram(pixels, bins=n_bins, range=(mn, mx))
    probs = counts / float(counts.sum() + 1e-12)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def _sample_background_patches(
        channel: np.ndarray, emission_mask: np.ndarray,
        patch_size: int, masked_frac_thresh: float,
        sky_ref: float, sky_std: float,
        use_entropy_weights: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Find clean background patches."""
    H, W = channel.shape
    ny = max(1, H // patch_size)
    nx = max(1, W // patch_size)
    cell_h = H / ny
    cell_w = W / nx

    coords = values = variances = None
    if HAS_NATIVE and hasattr(_native, 'dbe_sample_patches'):
        # Native per-patch loop (rayon-parallel): same rejection cascade,
        # medians are exact order statistics so the f32 cast is lossless for
        # f32-representable pixel data. Variance/entropy filters below stay
        # in Python — they operate on the small per-patch result.
        try:
            coords, values, variances = _native.dbe_sample_patches(
                np.ascontiguousarray(channel, dtype=np.float32),
                np.ascontiguousarray(emission_mask, dtype=np.float32),
                int(patch_size), float(masked_frac_thresh),
                float(sky_ref), float(sky_std))
            if len(values) == 0:
                return np.empty((0, 2)), np.empty((0,))
        except Exception:
            coords = values = variances = None

    if coords is not None:
        coords = np.asarray(coords, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        variances = np.asarray(variances, dtype=np.float64)
        return _filter_sampled_patches(channel, emission_mask, patch_size,
                                       coords, values, variances,
                                       use_entropy_weights)

    coords_list = []
    values_list = []
    variances = []

    for iy in range(ny):
        y0 = int(round(iy * cell_h))
        y1 = min(int(round((iy + 1) * cell_h)), H)

        # Optimization: check center pixel of emission mask first if sparse
        # But for correctness, we iterate.

        for ix in range(nx):
            x0 = int(round(ix * cell_w))
            x1 = min(int(round((ix + 1) * cell_w)), W)

            # Slice once for both mask and data
            em_patch = emission_mask[y0:y1, x0:x1]
            if np.any(em_patch >= 0.5): # Fast check for any mask overlap
                 # Check exact masked fraction threshold
                 if np.mean(em_patch >= 0.5) > masked_frac_thresh:
                     continue

            px = channel[y0:y1, x0:x1].ravel()
            px = px[em_patch.ravel() < 0.5]
            if px.size < 10:
                continue

            patch_med = float(np.median(px))
            # Brightness check against sky reference
            if patch_med > sky_ref + 2.0 * max(sky_std, 1.0):
                continue

            # Fast single-pass sigma-clip
            mad = float(np.median(np.abs(px - patch_med)))
            sig = 1.4826 * mad
            if sig > 1e-12:
                px = px[np.abs(px - patch_med) <= 3.0 * sig]

            med_val = float(np.median(px)) if px.size > 0 else patch_med

            coords_list.append(((y0 + (y1 - y0) * 0.5) / H,
                                (x0 + (x1 - x0) * 0.5) / W))
            values_list.append(med_val)
            variances.append(float(np.var(px)))

    if not coords_list:
        return np.empty((0, 2)), np.empty((0,))

    coords = np.array(coords_list, dtype=np.float64)
    values = np.array(values_list, dtype=np.float64)
    variances = np.array(variances, dtype=np.float64)
    return _filter_sampled_patches(channel, emission_mask, patch_size,
                                   coords, values, variances,
                                   use_entropy_weights)


def _poly_design(coords: np.ndarray, deg: int) -> np.ndarray:
    y = coords[:, 0] - 0.5
    x = coords[:, 1] - 0.5
    cols = [np.ones_like(y), y, x, y * y, x * y, x * x]
    if deg >= 3:
        cols += [y ** 3, y * y * x, y * x * x, x ** 3]
    return np.stack(cols, axis=1)


def _admit_gradient_patches(channel: np.ndarray, emission_mask: np.ndarray,
                            patch_size: int, masked_frac_thresh: float,
                            sky_std: float, coords: np.ndarray,
                            values: np.ndarray, use_entropy_weights: bool,
                            max_iter: int = 8, tol_sigma: float = 1.0
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """Re-admit background patches rejected only for being brighter than the
    *global* sky level, when a smooth model explains them.

    ``_sample_background_patches`` drops any patch whose median exceeds
    ``sky_ref + 2*sky_std``. Across a real stack the sky brightens toward the
    frame edges (R +68 to +111 ADU, G/B about half that, measured), so in the
    strongest channel exactly the edge patches were rejected and the surface
    fit had to extrapolate over them: DBE removed the G and B glow completely
    and left the R glow untouched (+114 on the left edge). A gradient is smooth;
    an object is not. So: fit a low-order polynomial to the patches accepted
    so far, admit candidates that sit within ``tol_sigma * sky_std`` of it,
    refit, and repeat -- the model grows outward one patch row at a time,
    following a smooth gradient but stopping at anything that rises off it
    faster than the polynomial can follow. Candidates come from the same
    sampler with the brightness cut disabled, so the emission mask and the
    variance/entropy filters still apply to them. Returns (coords, values).
    """
    if len(values) < 12:
        return coords, values
    hi = float(np.max(channel)) + 10.0 * max(sky_std, 1.0)
    all_c, all_v = _sample_background_patches(
        channel, emission_mask, patch_size, masked_frac_thresh,
        sky_ref=hi, sky_std=sky_std, use_entropy_weights=use_entropy_weights)
    if len(all_v) == 0:
        return coords, values

    def key(c):
        return (np.round(c[:, 0] * 1e6).astype(np.int64) * 4_000_000
                + np.round(c[:, 1] * 1e6).astype(np.int64))

    have = set(key(coords).tolist())
    cand_idx = np.array([i for i, k in enumerate(key(all_c).tolist()) if k not in have],
                        dtype=np.int64)
    if cand_idx.size == 0:
        return coords, values
    cand_c, cand_v = all_c[cand_idx], all_v[cand_idx]

    tol = tol_sigma * max(float(sky_std), 1.0)
    cur_c, cur_v = np.asarray(coords, float), np.asarray(values, float)
    remaining = np.ones(len(cand_v), dtype=bool)
    for _ in range(max_iter):
        deg = 3 if len(cur_v) >= 40 else 2
        A = _poly_design(cur_c, deg)
        keep = np.ones(len(cur_v), dtype=bool)
        coef = None
        for _clip in range(3):
            if keep.sum() < A.shape[1] + 2:
                break
            coef, *_ = np.linalg.lstsq(A[keep], cur_v[keep], rcond=None)
            r = cur_v - A @ coef
            s = 1.4826 * float(np.median(np.abs(r[keep] - np.median(r[keep]))))
            keep = np.abs(r) <= 3.0 * max(s, 1e-6)
        if coef is None:
            break
        pred = _poly_design(cand_c, deg) @ coef
        add = remaining & (cand_v - pred <= tol)
        if not add.any():
            break
        cur_c = np.vstack([cur_c, cand_c[add]])
        cur_v = np.concatenate([cur_v, cand_v[add]])
        remaining &= ~add
    return cur_c, cur_v


def _filter_sampled_patches(channel: np.ndarray, emission_mask: np.ndarray,
                            patch_size: int,
                            coords: np.ndarray, values: np.ndarray,
                            variances: np.ndarray,
                            use_entropy_weights: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Variance and entropy outlier filters over sampled patches — shared by
    the native and numpy sampling paths."""
    if len(variances) >= 5:
        med_var = float(np.median(variances))
        mad_var = float(np.median(np.abs(variances - med_var)))
        var_thresh = med_var + 3.0 * 1.4826 * max(mad_var, 1e-12)
        keep = variances <= var_thresh
        coords = coords[keep]
        values = values[keep]

    # Entropy filter: reject patches whose Shannon entropy is unusually high,
    # indicating residual contamination by stars or emission structure that the
    # binary emission mask missed.  Low-entropy patches (nearly uniform ADU
    # histogram) are genuine sky background samples.
    if use_entropy_weights and len(values) >= 8:
        entropies = None
        if HAS_NATIVE and hasattr(_native, 'patch_entropy_batch'):
            try:
                entropies = np.asarray(_native.patch_entropy_batch(
                    np.ascontiguousarray(channel, dtype=np.float32),
                    np.ascontiguousarray(emission_mask, dtype=np.float32),
                    np.ascontiguousarray(coords, dtype=np.float64),
                    int(patch_size), 16))
            except Exception:
                entropies = None
        if entropies is None:
            H_ch, W_ch = channel.shape
            ny_g = max(1, H_ch // patch_size)
            nx_g = max(1, W_ch // patch_size)
            cell_h_g = H_ch / ny_g
            cell_w_g = W_ch / nx_g
            entropies = []
            for coord in coords:
                iy = int(np.clip(round(coord[0] * ny_g - 0.5), 0, ny_g - 1))
                ix = int(np.clip(round(coord[1] * nx_g - 0.5), 0, nx_g - 1))
                y0 = int(round(iy * cell_h_g))
                y1 = min(int(round((iy + 1) * cell_h_g)), H_ch)
                x0 = int(round(ix * cell_w_g))
                x1 = min(int(round((ix + 1) * cell_w_g)), W_ch)
                em = emission_mask[y0:y1, x0:x1].ravel()
                px = channel[y0:y1, x0:x1].ravel()
                px = px[em < 0.5]
                entropies.append(_patch_entropy(px))
            entropies = np.array(entropies, dtype=np.float64)
        med_ent = float(np.median(entropies))
        mad_ent = float(np.median(np.abs(entropies - med_ent)))
        ent_thresh = med_ent + 2.5 * 1.4826 * max(mad_ent, 1e-9)
        keep_ent = entropies <= ent_thresh
        if keep_ent.sum() >= 6:
            coords = coords[keep_ent]
            values = values[keep_ent]

    return coords, values


def _dbe_solve_local_linear(acc: np.ndarray) -> np.ndarray:
    """Solve the ridge-regularised 3x3 local-linear normal equations for a
    batch of evaluation points. ``acc`` is (M, 9): sw swy swx swyy swyx swxx
    swv swyv swxv. Returns the fitted value (constant term) per point, with a
    plain weighted-mean fallback where ill-conditioned and NaN where sw~0.
    Mirrors the native kernel's ``dbe_solve`` exactly.
    """
    sw, swy, swx, swyy, swyx, swxx, swv, swyv, swxv = acc.T
    lam = 1e-3 * sw
    a22 = swyy + lam
    a33 = swxx + lam
    det = (sw * (a22 * a33 - swyx * swyx) - swy * (swy * a33 - swyx * swx)
           + swx * (swy * swyx - a22 * swx))
    det1 = (swv * (a22 * a33 - swyx * swyx) - swy * (swyv * a33 - swyx * swxv)
            + swx * (swyv * swyx - a22 * swxv))
    scale = np.maximum(np.abs(sw) * np.abs(a22) * np.abs(a33), 1e-30)
    with np.errstate(divide='ignore', invalid='ignore'):
        nw = swv / sw
        ll = det1 / det
    out = np.where(np.abs(det) < 1e-10 * scale, nw, ll)
    return np.where(sw < 1e-12, np.nan, out)


def _dbe_accum_batch(py_: np.ndarray, px_: np.ndarray,
                     ys: np.ndarray, xs: np.ndarray, vs: np.ndarray,
                     wr: np.ndarray, inv_sigma: float,
                     trunc_d2: float) -> np.ndarray:
    """Gaussian-weighted local-linear accumulators for a batch of evaluation
    points against all samples. Returns (M, 9). Mirrors ``dbe_accum``."""
    dy = (ys[None, :] - py_[:, None]) * inv_sigma
    dx = (xs[None, :] - px_[:, None]) * inv_sigma
    d2 = dy * dy + dx * dx
    w = wr[None, :] * np.exp(-0.5 * d2)
    if np.isfinite(trunc_d2):
        w = np.where(d2 > trunc_d2, 0.0, w)
    acc = np.empty((len(py_), 9), dtype=np.float64)
    acc[:, 0] = w.sum(axis=1)
    acc[:, 1] = (w * dy).sum(axis=1)
    acc[:, 2] = (w * dx).sum(axis=1)
    acc[:, 3] = (w * dy * dy).sum(axis=1)
    acc[:, 4] = (w * dy * dx).sum(axis=1)
    acc[:, 5] = (w * dx * dx).sum(axis=1)
    acc[:, 6] = (w * vs[None, :]).sum(axis=1)
    acc[:, 7] = (w * dy * vs[None, :]).sum(axis=1)
    acc[:, 8] = (w * dx * vs[None, :]).sum(axis=1)
    return acc


def _dbe_fit_surface_numpy(coords: np.ndarray, values: np.ndarray,
                           img_h: float, img_w: float,
                           grid_h: int, grid_w: int, sigma_px: float,
                           tukey_c: float = 4.685,
                           irls_iters: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Numpy fallback for the native ``dbe_fit_surface`` kernel — identical
    math (Gaussian-weighted local-linear regression, Tukey-biweight IRLS,
    5-sigma truncation with untruncated retry for empty gaps)."""
    n = len(values)
    ys = coords[:, 0] * img_h
    xs = coords[:, 1] * img_w
    vs = values.astype(np.float64)
    inv_sigma = 1.0 / max(sigma_px, 1e-9)
    wr = np.ones(n, dtype=np.float64)
    chunk = 512

    for _ in range(irls_iters):
        residuals = np.empty(n, dtype=np.float64)
        for i0 in range(0, n, chunk):
            i1 = min(i0 + chunk, n)
            acc = _dbe_accum_batch(ys[i0:i1], xs[i0:i1], ys, xs, vs, wr,
                                   inv_sigma, 25.0)
            # leave-one-out: remove self (d2=0 -> sw and swv only)
            idx = np.arange(i0, i1)
            acc[:, 0] -= wr[idx]
            acc[:, 6] -= wr[idx] * vs[idx]
            fit = _dbe_solve_local_linear(acc)
            residuals[i0:i1] = np.where(np.isnan(fit), 0.0, vs[idx] - fit)
        med_r = float(np.median(residuals))
        s = 1.4826 * float(np.median(np.abs(residuals - med_r)))
        if s < 1e-9:
            break
        u = (residuals - med_r) / (tukey_c * s)
        wr = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)

    wsum = float(wr.sum())
    global_mean = (float((wr * vs).sum()) / wsum if wsum > 1e-12
                   else float(np.median(vs)))

    gy = (np.linspace(0.0, 1.0, grid_h) * img_h if grid_h > 1
          else np.zeros(1))
    gx = (np.linspace(0.0, 1.0, grid_w) * img_w if grid_w > 1
          else np.zeros(1))
    gyy, gxx = np.meshgrid(gy, gx, indexing='ij')
    pts_y, pts_x = gyy.ravel(), gxx.ravel()
    m = len(pts_y)
    surface = np.empty(m, dtype=np.float64)
    for i0 in range(0, m, chunk):
        i1 = min(i0 + chunk, m)
        acc = _dbe_accum_batch(pts_y[i0:i1], pts_x[i0:i1], ys, xs, vs, wr,
                               inv_sigma, 25.0)
        empty = acc[:, 0] < 1e-12
        if np.any(empty):
            acc[empty] = _dbe_accum_batch(pts_y[i0:i1][empty],
                                          pts_x[i0:i1][empty],
                                          ys, xs, vs, wr, inv_sigma, np.inf)
        fit = _dbe_solve_local_linear(acc)
        surface[i0:i1] = np.where(np.isnan(fit), global_mean, fit)
    return surface.reshape(grid_h, grid_w), wr


def _dbe_regression_coarse_grid(coords: np.ndarray, values: np.ndarray,
                                H: int, W: int, outlier_sigma: float, max_iter: int,
                                sigma_px: float, Hc: int, Wc: int, verbose: bool,
                                label: str = "DBE") -> Tuple[np.ndarray, float, float]:
    """Shared robust local-regression core (Gaussian-weighted local-linear,
    Tukey-biweight IRLS; native/Rust when available, exact numpy mirror
    otherwise), evaluated onto a (Hc, Wc) coarse grid. Returns
    ``(coarse_grid, surf_lo, surf_hi)`` -- the finishing step (how that grid
    gets turned into a full-res surface: Gaussian tail for DBE, starlet hard
    cutoff for the wavelet background) is left to the caller.

    This replaced the earlier thin-plate-spline RBF + hard outlier-rejection
    loop: the RBF was globally supported and unbounded, so the large sample
    gaps the rejection loop carved out near bright stars let it extrapolate
    far outside the real sky range (observed as a near-black wedge fanning
    out from a star after subtraction). The local fit stays near the
    surrounding sample values by construction and downweights outliers
    continuously instead of removing samples outright.
    """
    tukey_c = 4.685 * (outlier_sigma / 2.5)

    coarse = None
    if HAS_NATIVE:
        try:
            coarse, wrob = _native.dbe_fit_surface(
                np.ascontiguousarray(coords, dtype=np.float64),
                np.ascontiguousarray(values, dtype=np.float64),
                float(H), float(W), Hc, Wc, float(sigma_px),
                float(tukey_c), int(max_iter))
        except Exception as e:
            safe_print(f"    WARNING: native {label} fit failed ({e}) — using numpy")
            coarse = None
    if coarse is None:
        coarse, wrob = _dbe_fit_surface_numpy(
            coords, values, float(H), float(W), Hc, Wc, float(sigma_px),
            tukey_c=tukey_c, irls_iters=max_iter)

    if verbose:
        n_down = int(np.sum(wrob < 0.5))
        if n_down:
            safe_print(f"    {label} robust fit: downweighted {n_down}/{len(wrob)} patches")

    # The local fit is already bounded near the sample values, but zoom
    # (order=3) can overshoot slightly at sharp coarse-grid transitions —
    # keep a cheap clamp to the sample range plus a noise margin.
    res_scale = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    surf_lo = float(np.min(values)) - 3.0 * res_scale
    surf_hi = float(np.max(values)) + 3.0 * res_scale
    coarse = np.clip(coarse, surf_lo, surf_hi)
    return coarse, surf_lo, surf_hi


_GAP_WIDEN = (3.0, 9.0)        # wider bandwidths (x sigma_px) used across sample gaps
_GAP_MIN_WEIGHT = (1.0, 3.0)   # kernel weight (in samples) below which a node starts / is
#                                fully taken over by the next wider fit


def _fill_sample_gaps(coarse: np.ndarray, coords: np.ndarray, values: np.ndarray,
                      H: int, W: int, outlier_sigma: float, max_iter: int,
                      sigma_px: float, Hc: int, Wc: int) -> np.ndarray:
    """Blend the local fit into wider-bandwidth fits where it has no samples nearby.

    The Gaussian-weighted local-linear fit is evaluated per node from the samples within
    its kernel; in a gap of several kernel widths -- a frame-filling nebula whose faint
    glow DBE rejects as signal, e.g. the Eagle field -- each node is decided by its one or
    two nearest patches (the weights fall off as exp(-d^2)) or by the far-field fallback,
    and the surface becomes flat polygons with straight, sharp edges that the subtraction
    prints into the sky. Per node, the kernel's summed sample weight measures its support;
    below ~3 samples the result moves smoothly to a fit 3x (then 9x) wider. Nodes with
    normal support (several samples within the kernel) keep the original fit exactly.
    """
    ys = coords[:, 0] * H
    xs = coords[:, 1] * W
    gy = np.linspace(0.0, 1.0, Hc) * H if Hc > 1 else np.zeros(1)
    gx = np.linspace(0.0, 1.0, Wc) * W if Wc > 1 else np.zeros(1)
    def support(sig: float) -> np.ndarray:
        # exp(-(dy^2 + dx^2) k) = exp(-dy^2 k) exp(-dx^2 k) and the grid is a tensor
        # product, so the per-node sum over samples is one (Hc, S) @ (S, Wc) product
        # (a dense node x sample exp table was ~1 s per call at Hc x Wc ~ 46k nodes)
        inv = 1.0 / (2.0 * sig * sig)
        ey = np.exp(-(gy[:, None] - ys[None, :]) ** 2 * inv)
        ex = np.exp(-(gx[:, None] - xs[None, :]) ** 2 * inv)
        return ey @ ex.T

    lo, hi = _GAP_MIN_WEIGHT

    def share(s: np.ndarray) -> np.ndarray:      # 1 = keep this level, 0 = hand over
        t = np.clip((s - lo) / (hi - lo), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    keep = share(support(sigma_px))
    if keep.min() >= 1.0:
        return coarse                            # well sampled everywhere: unchanged
    result = coarse * keep
    remaining = 1.0 - keep
    for k, factor in enumerate(_GAP_WIDEN):
        sig = sigma_px * factor
        wide, _lo, _hi = _dbe_regression_coarse_grid(
            coords, values, H, W, outlier_sigma, max_iter, sig, Hc, Wc, False)
        last = k == len(_GAP_WIDEN) - 1
        take = np.ones_like(keep) if last else share(support(sig))
        result += remaining * take * wide
        remaining = remaining * (1.0 - take)
    return result


def _fit_background_surface(coords: np.ndarray, values: np.ndarray,
                            H: int, W: int,
                            outlier_sigma: float, max_iter: int,
                            patch_size: int, verbose: bool) -> np.ndarray:
    """Fit a smooth background surface via robust local regression, finished
    with a Gaussian blur tail (see ``_dbe_regression_coarse_grid``)."""
    if len(coords) < 6:
        return _polynomial_surface(coords, values, H, W, patch_size)

    sigma_px = Config.DBE_FIT_SIGMA_PATCHES * patch_size

    # Use coarser grid for large images to keep evaluation tractable
    min_dim = min(H, W)
    if min_dim > 4000:
        stride = max(8, patch_size // 2)
    else:
        stride = max(4, patch_size // 4)
    Hc = max(4, H // stride)
    Wc = max(4, W // stride)

    coarse, surf_lo, surf_hi = _dbe_regression_coarse_grid(
        coords, values, H, W, outlier_sigma, max_iter, sigma_px, Hc, Wc, verbose)
    coarse = _fill_sample_gaps(coarse, coords, values, H, W, outlier_sigma, max_iter,
                               sigma_px, Hc, Wc)

    # order=1 (bilinear), not order=3 (cubic): the very next line blurs this
    # surface again (sigma=patch_size*0.5, typically >=32px), which absorbs
    # whatever cubic's extra curvature term would have added -- same
    # reasoning as gaussian_filter_ds's own upsample (see its comment).
    surface = zoom(coarse, (H / Hc, W / Wc), order=1)[:H, :W]
    # bilinear upsample of a grid with >= 12 px cells: same reasoning as the
    # mesh path's blur in extract_background (was ~3.7 s a channel at full res)
    surface = gaussian_filter_ds(surface, patch_size * 0.5, ds_threshold=8.0)
    return np.clip(surface, surf_lo, surf_hi)


def _polynomial_surface(coords: np.ndarray, values: np.ndarray,
                        H: int, W: int, patch_size: int) -> np.ndarray:
    """Polynomial least-squares fallback."""
    if len(coords) < 3:
        med_val = float(np.median(values)) if len(values) else 0.0
        return np.full((H, W), med_val, dtype=np.float64)

    def poly3(y, x):
        return np.column_stack([np.ones(len(y)), y, x, y ** 2, y * x, x ** 2,
                                y ** 3, y ** 2 * x, y * x ** 2, x ** 3])

    def poly2(y, x):
        return np.column_stack([np.ones(len(y)), y, x, y ** 2, y * x, x ** 2])

    poly = poly3 if len(coords) >= 10 else poly2
    A = poly(coords[:, 0], coords[:, 1])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(A, values, rcond=None)
    except Exception as e:
        safe_print(f"    WARNING: Polynomial fit failed ({e}) — using flat median background")
        med_val = float(np.median(values)) if len(values) else 0.0
        return np.full((H, W), med_val, dtype=np.float64)

    yy = np.linspace(0.0, 1.0, H)
    xx = np.linspace(0.0, 1.0, W)
    grid_y, grid_x = np.meshgrid(yy, xx, indexing='ij')
    surface = poly(grid_y.ravel(), grid_x.ravel()).dot(coeffs).reshape(H, W)
    return _gaussian_blur(surface, patch_size * 0.5)


_RADIAL_FILL_MIN_FRAC = 0.10


class _Hole:
    """The region ``_fill_exclusion_radial`` bridges (bool, (H, W)) and the distances from its
    edge, transformed once for the channel threads that share it."""

    def __init__(self, mask: np.ndarray):
        self.mask = np.asarray(mask) > 0.5
        self._lock = threading.Lock()
        self._dist: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def distances(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(outside, inside)``: each pixel's distance to the region, and to its outside."""
        with self._lock:
            if self._dist is None:
                self._dist = (ndimage.distance_transform_edt(~self.mask),
                              ndimage.distance_transform_edt(self.mask))
            return self._dist


def _fill_exclusion_radial(background: np.ndarray, coords: np.ndarray,
                           values: np.ndarray, hole: _Hole,
                           patch_size: int) -> np.ndarray:
    """Replace the background model under a caller's exclusion region
    (``--galaxy-mode``/``--comet-mode``) with a vignetting-shaped fit, feathered
    into the local model.

    The local-regression surface is locally *linear*: under a large excluded
    region it can only carry the rim's trend inward. A background that peaks
    under the object -- colour-dependent vignetting centred on the frame,
    where the galaxy usually is -- then leaves a dome under the exclusion (a
    red slab on a real Pinwheel stack, R 6-9x G next to the galaxy) and the
    rim is over-corrected (dark holes either side). There the ellipse covered
    a third of the frame, and a free quadratic through the surrounding
    patches was unconstrained in the middle (it bent the wrong way). The model
    here is a plane plus ``a r^2 + b r^4`` about the frame centre -- the shape
    of vignetting -- which the samples on every side of a central object pin
    down. Its level is matched to the local model just outside the region,
    and it is clipped to the samples' range plus their spread.
    """
    excl = hole.mask
    # Only for a large region: on Sunflower/Whirlpool (exclusion ~5% of the
    # frame) the local fit already bridges it and this made the sky's colour
    # mottle ~10% worse; Pinwheel's was 34%.
    if excl.mean() < _RADIAL_FILL_MIN_FRAC or len(coords) < 12:
        return background
    H, W = background.shape
    cy0, cx0, R = (H - 1) / 2.0, (W - 1) / 2.0, 0.5 * float(np.hypot(H, W))

    def design(y, x):
        u, v = (y - cy0) / R, (x - cx0) / R
        r2 = u * u + v * v
        return np.column_stack([np.ones_like(u), u, v, r2, r2 * r2])

    # coords are normalised (y / H, x / W), as everywhere in DBE
    A = design(coords[:, 0] * H, coords[:, 1] * W)
    bvals = values.astype(np.float64)
    keep = np.ones(len(bvals), bool)
    coef = None
    for _ in range(5):
        if keep.sum() < 8:
            break
        coef, *_ = np.linalg.lstsq(A[keep], bvals[keep], rcond=None)
        res = bvals - A @ coef
        sig = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep])))) + 1e-9
        new = np.abs(res) < 3.0 * sig
        if np.array_equal(new, keep):
            break
        keep = new
    if coef is None:
        return background
    d_out, d_in = hole.distances()
    feather = max(2.0 * patch_size, 1.0)
    # Only a dome the samples actually show: the r^2/r^4 terms are pinned from
    # outside the region, and on a flat noisy sky their noise alone bent the
    # fill by a quarter of a faint central nebula's light. The curvature's
    # contribution between the region's deepest point and its rim must exceed
    # 3x its standard error (Maia: a red vignetting dome of ~400 ADU).
    py, px = np.unravel_index(int(np.argmax(d_in)), d_in.shape)
    ry_rim, rx_rim = np.nonzero((d_out > 0.5 * feather) & (d_out <= feather))
    if ry_rim.size == 0:
        return background
    sel = slice(None, None, max(1, ry_rim.size // 2000))
    dvec = (design(np.array([py], float), np.array([px], float))[0]
            - design(ry_rim[sel].astype(float), rx_rim[sel].astype(float)).mean(axis=0))
    dvec[:3] = 0.0                       # the plane is the local fit's job anyway
    res = bvals[keep] - A[keep] @ coef
    sig = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 1e-9
    try:
        cov = sig * sig * np.linalg.inv(A[keep].T @ A[keep])
    except np.linalg.LinAlgError:
        return background
    if abs(float(dvec @ coef)) < 3.0 * float(np.sqrt(max(dvec @ cov @ dvec, 0.0))):
        return background
    lo, hi = np.percentile(bvals[keep], [2, 98])
    spread = hi - lo
    region = d_out <= feather
    ry, rx = np.nonzero(region)
    ya, yb, xa, xb = ry.min(), ry.max() + 1, rx.min(), rx.max() + 1
    step = max(4, patch_size // 4)
    gy = np.arange(ya, yb, step, dtype=np.float64)
    gx = np.arange(xa, xb, step, dtype=np.float64)
    GY, GX = np.meshgrid(gy, gx, indexing='ij')
    q = (design(GY.ravel(), GX.ravel()) @ coef).reshape(GY.shape)
    q = zoom(q, ((yb - ya) / q.shape[0], (xb - xa) / q.shape[1]), order=1)[:yb - ya, :xb - xa]
    sub_bg = background[ya:yb, xa:xb]
    d_sub = d_out[ya:yb, xa:xb]
    rim = (d_sub > 0.5 * feather) & (d_sub <= feather)
    if rim.any():
        q = q + float(np.median(sub_bg[rim] - q[rim]))
    q = np.clip(q, lo - spread, hi + spread)
    w = np.clip(1.0 - d_sub / feather, 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)                                     # smoothstep
    out = background.copy()
    out[ya:yb, xa:xb] = w * q + (1.0 - w) * sub_bg
    return out


def _large_mask_regions(emission_mask: Optional[np.ndarray],
                        exclusion_mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """The region ``_fill_exclusion_radial`` bridges: the caller's exclusion
    mask plus the emission mask's large connected regions (each at least
    ``_RADIAL_FILL_MIN_FRAC`` / 10 of the frame -- an extended nebula, not the
    star discs). DBE's own diffuse-emission mask leaves the same unsampled
    hole a galaxy ellipse does: on the Maia Nebula it covered the middle of
    the frame and the red vignetting dome under it was left in, a maroon
    blob (residual R 421 / G 161 ADU inside, ~15 outside); a hard-edged red
    patch around the Crab Nebula the same way."""
    hole = None if exclusion_mask is None else np.asarray(exclusion_mask) > 0.5
    if emission_mask is not None:
        em = np.asarray(emission_mask) >= 0.5
        labels, n = ndimage.label(em)
        if n:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            big = sizes >= 0.1 * _RADIAL_FILL_MIN_FRAC * em.size
            if big.any():
                em_big = big[labels]
                hole = em_big if hole is None else (hole | em_big)
    return hole


def _patch_background_extraction(rgb: np.ndarray, label: str, fit, *,
                                 patch_size: int, masked_frac_thresh: float,
                                 clip_sigma: float, star_mask: Optional[np.ndarray],
                                 verbose: bool, use_entropy_weights: bool,
                                 exclusion_mask: Optional[np.ndarray],
                                 diffuse_threshold_sigma: float,
                                 admit_gradient: bool = False,
                                 note: Optional[str] = None,
                                 halpha_sigma: float = 0.0) -> np.ndarray:
    """Shared driver of DBE and the wavelet background: sample sky patches per
    channel, turn them into a surface with ``fit(coords, values, emission_mask)``, subtract.
    Too few samples fall back to the mesh extraction. ``admit_gradient`` adds
    DBE's gradient-following patches; ``note`` is printed (verbose) after the
    emission mask is built."""
    from concurrent.futures import ThreadPoolExecutor

    H, W = rgb.shape[:2]
    if H == 0 or W == 0:
        return rgb.copy()

    emission_mask, _lum_sky, sky_std, _dense_field = _dbe_prepare_emission_mask(
        rgb, star_mask, exclusion_mask, verbose, label,
        diffuse_threshold_sigma=diffuse_threshold_sigma, halpha_sigma=halpha_sigma)

    if verbose and note:
        safe_print(note)

    result = np.empty_like(rgb)
    channel_names = ['Red', 'Green', 'Blue']

    def _process_channel(c):
        channel = rgb[:, :, c].astype(np.float64)
        coords, values = _sample_background_patches(
            channel, emission_mask, patch_size, masked_frac_thresh,
            sky_ref=_channel_sky(channel), sky_std=sky_std,
            use_entropy_weights=use_entropy_weights)

        n0 = len(coords)
        if admit_gradient:
            coords, values = _admit_gradient_patches(
                channel, emission_mask, patch_size, masked_frac_thresh, sky_std,
                coords, values, use_entropy_weights)
        n = len(coords)
        if verbose:
            extra = f" (+{n - n0} admitted along the gradient)" if n > n0 else ""
            safe_print(f"    {label} {channel_names[c]}: {n} background patches accepted{extra}")

        if n < Config.DBE_MIN_SAMPLES:
            if verbose:
                if _dense_field:
                    fallback_desc = 'sigma-clip mesh (no emission mask' + (
                        ', exclusion mask kept' if exclusion_mask is not None else '') + ')'
                else:
                    fallback_desc = 'mesh extraction'
                safe_print(f"    {label} {channel_names[c]}: insufficient samples ({n}), "
                           f"falling back to {fallback_desc}")
            if _dense_field:
                # Ultra-dense field: the full emission mask (many small
                # stars/point sources) would exclude too much -- sigma-
                # clipping within each mesh cell reliably rejects those
                # without needing an explicit mask. But a caller-supplied
                # exclusion_mask (--galaxy-mode/--comet-mode: one large,
                # smooth, contiguous object) is a different case entirely --
                # sigma-clip-within-a-cell cannot reject it the way it
                # rejects point sources, since the object *is* the dominant
                # signal over a wide contiguous area, not a per-cell
                # outlier. Dropping it here was silently discarding the
                # exact protection --galaxy-mode exists to provide,
                # precisely when a large/prominent galaxy pushed the
                # combined mask over the dense-field threshold in the first
                # place -- confirmed as a real cause of galaxy signal loss
                # surviving even the sky_residual exclusion-mask fix.
                background = extract_background(
                    channel, mesh_size=patch_size * 2,
                    clip_sigma=clip_sigma,
                    star_mask=exclusion_mask).astype(np.float64)
            else:
                background = extract_background(channel, mesh_size=patch_size,
                                                clip_sigma=clip_sigma,
                                                star_mask=emission_mask).astype(np.float64)
        else:
            # Subsample if too many for the surface fit
            if n > Config.DBE_MAX_SAMPLES:
                step = max(1, n // Config.DBE_MAX_SAMPLES)
                coords = coords[::step]
                values = values[::step]
                if verbose:
                    safe_print(f"    {label} {channel_names[c]}: subsampled to "
                               f"{len(coords)} patches")
            background = fit(coords, values, emission_mask)

        subtracted = channel - background
        if verbose:
            safe_print(f"    {channel_names[c]}: bg_median="
                       f"{float(np.median(background)):.1f}, "
                       f"subtracted_median={float(np.median(subtracted)):.1f}")
        return c, subtracted.astype(np.float32)

    with ThreadPoolExecutor(max_workers=3) as executor:
        for c, ch_result in executor.map(_process_channel, range(3)):
            result[:, :, c] = ch_result

    return result


def dynamic_background_extraction(
        rgb: np.ndarray,
        patch_size: int = Config.DBE_PATCH_SIZE,
        masked_frac_thresh: float = Config.DBE_MASKED_FRAC_THRESH,
        clip_sigma: float = 3.0,
        outlier_sigma: float = Config.DBE_OUTLIER_SIGMA,
        outlier_iters: int = Config.DBE_OUTLIER_ITERS,
        star_mask: Optional[np.ndarray] = None,
        verbose: bool = False,
        use_entropy_weights: bool = False,
        exclusion_mask: Optional[np.ndarray] = None,
        diffuse_threshold_sigma: float = 1.0,
        halpha_sigma: float = 0.0) -> np.ndarray:
    """Dynamic Background Extraction (DBE): adaptive patch sampling + robust
    local-regression surface fit (see ``_fit_background_surface``)."""
    H, W = rgb.shape[:2]
    lock = threading.Lock()
    holes: dict = {}

    def hole_of(emission_mask: Optional[np.ndarray]) -> Optional[_Hole]:
        # the channels are fitted in threads against one emission mask: one hole for all
        with lock:
            key = id(emission_mask)
            if key not in holes:
                mask = _large_mask_regions(emission_mask, exclusion_mask)
                holes[key] = None if mask is None else _Hole(mask)
            return holes[key]

    def fit(coords: np.ndarray, values: np.ndarray,
            emission_mask: Optional[np.ndarray] = None) -> np.ndarray:
        background = _fit_background_surface(
            coords, values, H, W,
            outlier_sigma=outlier_sigma, max_iter=outlier_iters,
            patch_size=patch_size, verbose=verbose)
        hole = hole_of(emission_mask)
        if hole is not None:
            background = _fill_exclusion_radial(
                background, coords, values, hole, patch_size)
        return background

    return _patch_background_extraction(
        rgb, "DBE", fit, patch_size=patch_size, masked_frac_thresh=masked_frac_thresh,
        clip_sigma=clip_sigma, star_mask=star_mask, verbose=verbose,
        use_entropy_weights=use_entropy_weights, exclusion_mask=exclusion_mask,
        diffuse_threshold_sigma=diffuse_threshold_sigma, admit_gradient=True,
        halpha_sigma=halpha_sigma,
        note="    [rust] DBE robust local-regression surface fit" if HAS_NATIVE else None)


# ============ Wavelet-band (starlet) Background Extraction =========
#
# DBE's surface fit (_fit_background_surface) is a Gaussian-weighted local
# regression: its scale is set by one blur-radius-like sigma, and Gaussian
# tails mean sample points well outside a patch can still tug on it, which
# is what the final large Gaussian blur (patch_size*0.5) is there to hide.
# A starlet (a trous wavelet) decomposition gives a genuine multiresolution
# low-pass instead: convolving with dilated B3-spline kernels at doubling
# scales, then keeping only the coarsest approximation plane, discards *all*
# structure below a hard pixel-scale cutoff by construction -- no long tails,
# and the cutoff is specified directly in "reject anything smaller than N
# pixels" terms rather than a sigma to be reasoned about indirectly. Same
# sky-patch sampling (emission mask + robust per-patch rejection) as DBE;
# only the samples-to-surface fit differs.

_B3_SPLINE_KERNEL = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def _atrous_convolve(img: np.ndarray, step: int) -> np.ndarray:
    """Separable a-trous convolution: the B3-spline kernel with ``step - 1``
    zero-holes inserted between taps (step = 2**scale), applied along both
    axes. step=1 is the plain 5-tap kernel."""
    if step <= 1:
        kernel = _B3_SPLINE_KERNEL
    else:
        kernel = np.zeros((len(_B3_SPLINE_KERNEL) - 1) * step + 1, dtype=np.float64)
        kernel[::step] = _B3_SPLINE_KERNEL
    out = ndimage.convolve1d(img, kernel, axis=0, mode='reflect')
    out = ndimage.convolve1d(out, kernel, axis=1, mode='reflect')
    return out


def _starlet_transform(img: np.ndarray, n_scales: int) -> Tuple[List[np.ndarray], np.ndarray]:
    """Isotropic undecimated wavelet (starlet / a-trous B3-spline) decomposition.

    Returns ``(detail_planes, coarse_approximation)`` such that
    ``img == sum(detail_planes) + coarse_approximation``. Detail plane j
    captures structure at spatial scale ~2**(j+1) px; the coarse
    approximation after ``n_scales`` levels has (by construction, not
    approximately) no structure finer than ~2**n_scales px.
    """
    c = img.astype(np.float64)
    details = []
    for j in range(n_scales):
        c_next = _atrous_convolve(c, step=1 << j)
        details.append(c - c_next)
        c = c_next
    return details, c


def _wavelet_background_surface(coords: np.ndarray, values: np.ndarray,
                                H: int, W: int, patch_size: int,
                                n_scales: int, outlier_sigma: float = 2.5,
                                max_iter: int = 5, verbose: bool = False) -> np.ndarray:
    """Background surface via starlet low-pass instead of a Gaussian blur tail.

    Reuses the exact same robust local-linear regression as DBE
    (``_dbe_regression_coarse_grid``) to reconstruct a smooth field from the
    sparse sky-patch samples -- a naive linear interpolation between ~50-200
    sparse patches (the alternative) can't be decomposed into meaningful
    sub-patch-scale wavelet planes, since it has no real information at that
    resolution to begin with. Only the finishing step differs from DBE:
    instead of one Gaussian blur (soft tail, some sample influence leaks
    past its nominal radius), a starlet decomposition of the regression
    grid keeps just the coarsest approximation -- a hard, construction-time
    guarantee that nothing below ~2**n_scales grid cells survives, so a
    compact-ish nebula sampled as "background" by mistake bleeds less into
    neighbouring genuine sky than a Gaussian tail would.
    """
    if len(coords) < 6:
        return _polynomial_surface(coords, values, H, W, patch_size)

    sigma_px = Config.DBE_FIT_SIGMA_PATCHES * patch_size

    # Finer grid than DBE's own (which is coarse by design -- its Gaussian
    # support does the smoothing): a starlet needs enough cells for
    # n_scales dyadic levels to mean something below the image size.
    min_dim = min(H, W)
    target_dim = 768 if min_dim > 3000 else 512
    stride = max(1, int(round(min_dim / float(target_dim))))
    Hc = max(64, H // stride)
    Wc = max(64, W // stride)

    coarse, surf_lo, surf_hi = _dbe_regression_coarse_grid(
        coords, values, H, W, outlier_sigma, max_iter, sigma_px, Hc, Wc,
        verbose, label="Wavelet BG")

    # Clamp so the coarsest plane still spans several grid cells -- otherwise
    # it collapses to one constant value.
    max_scales = max(1, int(np.log2(max(Hc, Wc))) - 2)
    scales = int(np.clip(n_scales, 1, max_scales))

    _, coarse_approx = _starlet_transform(coarse, scales)

    if verbose:
        safe_print(f"    Wavelet BG: {scales} scales on {Hc}x{Wc} regression grid "
                   f"(cutoff ~{(1 << scales) * stride}px)")

    surface = zoom(coarse_approx, (H / Hc, W / Wc), order=3)[:H, :W]
    return np.clip(surface, surf_lo, surf_hi)


def wavelet_background_extraction(
        rgb: np.ndarray,
        patch_size: int = Config.DBE_PATCH_SIZE,
        masked_frac_thresh: float = Config.DBE_MASKED_FRAC_THRESH,
        clip_sigma: float = 3.0,
        n_scales: int = 6,
        star_mask: Optional[np.ndarray] = None,
        verbose: bool = False,
        use_entropy_weights: bool = False,
        exclusion_mask: Optional[np.ndarray] = None,
        diffuse_threshold_sigma: float = 1.0) -> np.ndarray:
    """Background extraction via starlet (a-trous wavelet) low-pass fit.

    Reuses DBE's sky-patch sampling (star/nebula-safe emission mask, robust
    per-patch sigma-clip and entropy rejection) unchanged -- only the fit
    that turns those samples into a smooth 2-D surface differs from
    ``dynamic_background_extraction``. See ``_wavelet_background_surface``.
    """
    H, W = rgb.shape[:2]

    def fit(coords: np.ndarray, values: np.ndarray, _emission_mask=None) -> np.ndarray:
        return _wavelet_background_surface(coords, values, H, W, patch_size=patch_size,
                                           n_scales=n_scales, verbose=verbose)

    return _patch_background_extraction(
        rgb, "Wavelet BG", fit, patch_size=patch_size, masked_frac_thresh=masked_frac_thresh,
        clip_sigma=clip_sigma, star_mask=star_mask, verbose=verbose,
        use_entropy_weights=use_entropy_weights, exclusion_mask=exclusion_mask,
        diffuse_threshold_sigma=diffuse_threshold_sigma)



def _robust_plane_fit(coords: np.ndarray, values: np.ndarray, outlier_sigma: float,
                      max_iter: int, curved: bool = False) -> np.ndarray:
    """Coefficients (a, b, c) of ``a + b * (y - 0.5) + c * (x - 0.5)`` on normalised patch
    coordinates, fitted with the same Tukey-biweight IRLS constant as DBE's local fit.
    ``curved`` adds the three of ``y**2``, ``x*y`` and ``x**2`` (``_poly_design``'s order)."""
    A = _poly_design(coords, 2)[:, :6 if curved else 3]
    v = values.astype(np.float64)
    tukey_c = 4.685 * (outlier_sigma / 2.5)
    w = np.ones(len(v))
    coef = np.zeros(A.shape[1])
    coef[0] = float(np.median(v))
    for _ in range(max(1, max_iter) * 2):
        sw = np.sqrt(w)
        if sw.sum() < 3:
            break
        coef = np.linalg.lstsq(A * sw[:, None], v * sw, rcond=None)[0]
        r = v - A @ coef
        med = float(np.median(r))
        s = 1.4826 * float(np.median(np.abs(r - med)))
        if s < 1e-9:
            break
        u = (r - med) / (tukey_c * s)
        w = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
    return coef


def plane_background_extraction(
        rgb: np.ndarray,
        patch_size: int = Config.DBE_PATCH_SIZE,
        masked_frac_thresh: float = Config.DBE_MASKED_FRAC_THRESH,
        clip_sigma: float = 3.0,
        outlier_sigma: float = Config.DBE_OUTLIER_SIGMA,
        outlier_iters: int = Config.DBE_OUTLIER_ITERS,
        star_mask: Optional[np.ndarray] = None,
        verbose: bool = False,
        use_entropy_weights: bool = False,
        exclusion_mask: Optional[np.ndarray] = None,
        diffuse_threshold_sigma: float = 1.0,
        halpha_sigma: float = 0.0,
        curved: bool = False) -> np.ndarray:
    """Background extraction with one robust plane per channel (``--bg-method plane``, opt-in).

    Same sky-patch sampling as DBE; only the surface differs. A plane cannot bend around a
    nebula that fills the frame, so it keeps far more of it than DBE's local fit (synthetic
    broad glow: 90% kept against 42%), at the cost of leaving whatever curvature the gradient
    has. On the sample sessions that curvature was small on 5 of 7 and, where it was not, one
    fixed sensor shape per instrument: the job of ``--vignette-map``, applied per frame in
    Phase 1 (dev-notes/research-2026-12.md #15). Meant for frame-filling nebulae, together with
    a vignette map of the instrument.

    ``curved`` fits a quadratic instead, for an image with the narrowband survey's light taken out
    (``halpha_reference``). DBE's surface would follow every broad difference between the picture and
    the survey, and with the survey's light put back the glow in the result would be the survey's.
    Six numbers per channel cannot do that: the glow that stays is the picture's own.
    """
    H, W = rgb.shape[:2]
    yy = ((np.arange(H, dtype=np.float32) + 0.5) / H - 0.5)[:, None]
    xx = ((np.arange(W, dtype=np.float32) + 0.5) / W - 0.5)[None, :]

    def fit(coords: np.ndarray, values: np.ndarray, _emission_mask=None) -> np.ndarray:
        coef = _robust_plane_fit(coords, values, outlier_sigma, outlier_iters, curved)
        if verbose:
            safe_print(f"    {label}: level {coef[0]:.1f}, tilt y {coef[1]:+.1f}, x {coef[2]:+.1f} across the frame")
        surface = np.float32(coef[0]) + np.float32(coef[1]) * yy + np.float32(coef[2]) * xx
        if curved:
            surface = surface + (np.float32(coef[3]) * yy * yy + np.float32(coef[4]) * xx * yy
                                 + np.float32(coef[5]) * xx * xx)
        return surface.astype(np.float64)

    label = "Sky curve" if curved else "Plane BG"
    return _patch_background_extraction(
        rgb, label, fit, patch_size=patch_size, masked_frac_thresh=masked_frac_thresh,
        clip_sigma=clip_sigma, star_mask=star_mask, verbose=verbose,
        use_entropy_weights=use_entropy_weights, exclusion_mask=exclusion_mask,
        diffuse_threshold_sigma=diffuse_threshold_sigma, admit_gradient=True,
        halpha_sigma=halpha_sigma)


# When ``galaxy_runs_off_frame`` says yes. Measured on 9 Andromeda nights and 8 nights of four other
# galaxies (Origin178): border share 0.16-0.35 against <= 0.08, peak 94-267 sigma against <= 23.
_GALAXY_BORDER_MIN = 0.12
_GALAXY_PEAK_MIN = 50.0


def galaxy_runs_off_frame(img: np.ndarray) -> Tuple[bool, float, float]:
    """``(yes, border, peak)``: does a bright galaxy reach past the edge of this linear stack?

    DBE needs sky around the target. Andromeda leaves none on some sides, and DBE then takes
    its outer disc away. The stack is reduced to 16 px block medians (stars drop out), a plane is
    fitted to the darkest blocks, and ``border`` is the share of the blocks along the frame's edge
    more than one pixel sigma above that plane, ``peak`` the brightest block in the same sigmas.
    """
    from scipy import ndimage
    b = 16
    a = np.nan_to_num(np.asarray(img, np.float32))
    lum = a.mean(axis=2) if a.ndim == 3 else a
    h, w = lum.shape[0] // b, lum.shape[1] // b
    if min(h, w) < 16:
        return False, 0.0, 0.0
    diff = lum[::3, 4:] - lum[::3, :-4]
    sigma = 1.4826 * float(np.median(np.abs(diff - np.median(diff)))) / np.sqrt(2.0)
    if not sigma > 0:
        return False, 0.0, 0.0
    blocks = np.median(lum[:h * b, :w * b].reshape(h, b, w, b).transpose(0, 2, 1, 3)
                       .reshape(h, w, b * b), axis=2)
    blocks = ndimage.median_filter(blocks, size=5)
    yy, xx = np.mgrid[:h, :w]
    X = np.c_[yy.ravel(), xx.ravel(), np.ones(h * w)]
    y = blocks.ravel().astype(np.float64)
    keep = np.ones(y.size, bool)
    for _ in range(12):
        res = y - X @ np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
        low = np.percentile(res, 20)
        near = res < low + 2.0 * (np.std(res[res <= np.percentile(res, 40)]) + 1e-6)
        if near.sum() > 50:
            keep = near
    res = (y - X @ np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]).reshape(h, w) / sigma
    edge = np.concatenate([res[0], res[-1], res[:, 0], res[:, -1]])
    border, peak = float(np.mean(edge > 1.0)), float(res.max())
    return border >= _GALAXY_BORDER_MIN and peak >= _GALAXY_PEAK_MIN, border, peak


_EDGE_BAND_MAX_SMOOTH = 3.0   # px, depth smoothing of the edge-band profile


def remove_edge_bands(img: np.ndarray, sky_mask: np.ndarray,
                      band_frac: float = 0.20, min_band: int = 24,
                      max_band: int = 400, min_snr: float = 3.0,
                      verbose: bool = False) -> np.ndarray:
    """Subtract localised offsets along the frame edges from the sky.

    A stack can carry a strip a few tens of rows deep along one edge whose sky
    sits a few ADU off the interior (measured on a real 148-frame stack: the
    bottom ~45 rows were R +13 / G -5 against the middle, three-tenths of a
    sky sigma). Background extraction smooths at half a patch and the final
    flatten at ~1/8 of the frame, both far coarser than the strip, so it
    survived to the preview, where a black point near +1 sigma turned it into a
    visible coloured band.

    Per edge and channel: the median sky level at each depth (sky pixels only,
    from ``sky_mask`` with 1 = sky) is compared with the level just inside the
    band, smoothed along depth, and subtracted only where it is significant
    (``min_snr`` times its standard error) and tapered to zero at the band's
    inner boundary so no step is introduced there. Because the reference is
    the adjacent interior, a smooth gradient across the whole frame produces
    almost no offset inside the band and is left to the steps built for it.
    """
    out = img.astype(np.float32, copy=True)
    H, W = out.shape[:2]
    m = sky_mask > 0.5
    for edge in ('top', 'bottom', 'left', 'right'):
        vertical = edge in ('top', 'bottom')
        depth_len = H if vertical else W
        band = int(np.clip(round(band_frac * depth_len), min_band, max_band))
        if 3 * band > depth_len:
            continue
        for c in range(3):
            ch = out[:, :, c]
            # depth 0 is the edge; work in a view where axis 0 is depth
            if edge == 'top':
                v, vm = ch[:3 * band], m[:3 * band]
            elif edge == 'bottom':
                v, vm = ch[::-1][:3 * band], m[::-1][:3 * band]
            elif edge == 'left':
                v, vm = ch[:, :3 * band].T, m[:, :3 * band].T
            else:
                v, vm = ch[:, ::-1][:, :3 * band].T, m[:, ::-1][:, :3 * band].T
            n_ok = vm.sum(axis=1)
            prof = np.full(v.shape[0], np.nan)
            ok_rows = n_ok >= max(30, 0.3 * v.shape[1])
            for d in np.nonzero(ok_rows)[0]:
                prof[d] = np.median(v[d][vm[d]])
            interior = prof[band:2 * band]
            if np.isfinite(interior).sum() < band // 2 or np.isfinite(prof[:band]).sum() < band // 2:
                continue
            ref = float(np.nanmedian(interior))
            # per-pixel sigma from the interior rows' own scatter
            samp = v[band:2 * band][vm[band:2 * band]]
            sigma = 1.4826 * float(np.median(np.abs(samp - np.median(samp)))) if samp.size else 0.0
            if sigma <= 0:
                continue
            delta = prof[:band] - ref
            idx = np.arange(band)
            good = np.isfinite(delta)
            delta = np.interp(idx, idx[good], delta[good])
            # Smooth over a few rows only: each row's median already averages a
            # whole frame width, and a wider kernel (band / 10 = 40 px on a
            # tall frame) smears a ~30 row strip into its surroundings, leaving
            # a coloured residue at the edge and over-subtracting inside it.
            delta = ndimage.gaussian_filter1d(
                delta, sigma=float(np.clip(band / 10.0, 2.0, _EDGE_BAND_MAX_SMOOTH)), mode='nearest')
            se = 1.2533 * sigma / np.sqrt(np.maximum(n_ok[:band], 1))
            se = np.interp(idx, idx, se)
            sig_mask = np.abs(delta) > min_snr * se
            if not sig_mask.any():
                continue
            corr = np.where(sig_mask, delta, 0.0)
            # taper to 0 over the outer 30% of the band's depth: no step at its inner edge
            t0 = int(0.7 * band)
            taper = np.ones(band)
            taper[t0:] = 0.5 * (1.0 + np.cos(np.pi * (idx[t0:] - t0) / max(band - t0, 1)))
            corr = corr * taper
            if verbose:
                safe_print(f"    Edge band ({edge}, ch{c}): max offset "
                           f"{float(np.abs(corr).max()):+.1f} ADU over {band}px")
            if edge == 'top':
                ch[:band] -= corr[:, None].astype(np.float32)
            elif edge == 'bottom':
                ch[::-1][:band] -= corr[:, None].astype(np.float32)
            elif edge == 'left':
                ch[:, :band] -= corr[None, :].astype(np.float32)
            else:
                ch[:, ::-1][:, :band] -= corr[None, :].astype(np.float32)
    return out
