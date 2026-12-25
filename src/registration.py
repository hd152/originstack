"""Image registration: shift calculation, affine transform, cropping, dither detection."""
from __future__ import annotations

import argparse
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.fft as sfft
from scipy import ndimage

from src.background import _gaussian_blur, gaussian_filter_ds
from src.gpu_context import get_gpu
from src.models import Config, FrameInfo, ProcessingStats, RunCancelled, check_cancel
from src.utils import get_logger, progress_bar, progress_disabled, safe_print

_log = get_logger()

# Optional native (Rust) Lanczos-3 warp — CPU only; GPU path is unaffected.
try:
    import astro_native as _native
    HAS_NATIVE = True
except Exception:
    _native = None
    HAS_NATIVE = False

from src.affine_fit import fit_rigid_ransac
from src.phase_correlate import phase_cross_correlation

# Always available now (fit_rigid_ransac has no external dependency -- native
# Rust kernel with an exact numpy fallback, see src/affine_fit.py). Kept as a
# named flag rather than inlining `True` everywhere it's checked below, both
# for minimal diff against the pre-rewrite code and as a single toggle point.
HAS_SKIMAGE_TRANSFORM = True

try:
    from PIL import Image
except Exception:
    Image = None

from src.blind_match import match_rigid_unknown_rotation

_RANSAC_SEED = 0      # fixed: same input, same transform, every run


def match_stars_affine(ref_positions: Optional[Any], img_positions: Optional[Any],
                       initial_shift: Tuple[float, float] = (0.0, 0.0)) -> Optional[Any]:
    """Match star catalogs and compute a Euclidean (rotation+translation) transform.

    Uses nearest-neighbor matching after applying an initial translation estimate,
    then RANSAC-robust fitting. Returns None if matching fails.
    """
    if not HAS_SKIMAGE_TRANSFORM:
        return None
    from scipy.spatial import cKDTree

    max_stars = Config.AFFINE_MAX_STARS
    if ref_positions is None or img_positions is None:
        return None
    if len(ref_positions) < 3 or len(img_positions) < 3:
        return None

    ref_pts = np.array([(float(s['xcentroid']), float(s['ycentroid']))
                        for s in ref_positions[:max_stars]])
    img_pts = np.array([(float(s['xcentroid']), float(s['ycentroid']))
                        for s in img_positions[:max_stars]])

    # Shift img points by initial estimate for better matching.
    # initial_shift is calculate_shift's (dy, dx): the shift that moves 'img'
    # onto 'ref' (ndimage.shift(img, s) aligns it), so ref_points =
    # img_points + shift. Subtracting it (as this once did) predicted every
    # star 2*|shift| away, so any seed over ~AFFINE_MATCH_RADIUS/2 px failed.
    shift_vec = np.array([initial_shift[1], initial_shift[0]]) # [sx, sy]
    img_pts_shifted = img_pts + shift_vec

    tree = cKDTree(ref_pts)
    distances, indices = tree.query(img_pts_shifted, k=1)

    good = distances < Config.AFFINE_MATCH_RADIUS
    if good.sum() < 3:
        return None

    src = img_pts[good]
    dst = ref_pts[indices[good]]

    try:
        # Seeded: an unseeded draw can settle on a different inlier set from run to
        # run, so the same session stacked twice differed at ~1e-4 px in the shifts
        # (rms 1.7 ADU in the stack) -- reproducible runs are what identity checks need.
        model, inliers = fit_rigid_ransac(
            src, dst, min_samples=3, residual_threshold=2.0, max_trials=1000,
            seed=_RANSAC_SEED)
        if inliers is not None and inliers.sum() >= 3:
            return model
    except Exception:
        _log.debug("match_stars_affine: ignored error", exc_info=True)
    return None


def registration_stars(lum: np.ndarray, noise: float,
                       existing: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Star catalog for registration, with a lower-threshold rescue for thin ones.

    The default detector's confirmation threshold is tuned for clean subs; on a
    noisy or hazy session it returns a handful of stars (2-6 measured on a real
    Whirlpool session), below the 3 that ``match_stars_affine`` needs. Affine
    matching then silently declines for every frame and registration falls back
    to translation-only -- which cannot represent field rotation, so stars arc
    around the field centre in the stack and the residual check (needs >= 5
    reference stars) never runs. When the catalog is thinner than
    ``Config.REG_MIN_STARS``, re-detect on a 2x2-binned luminance (SNR x2 per
    star) at progressively lower confirmation thresholds and keep the larger
    catalog. Coordinates are returned in ``lum``'s own pixel grid.
    """
    from src.quality import detect_stars_auto
    from src.star_detect import detect_stars_matched_filter

    cat = existing if existing is not None else detect_stars_auto(lum, noise)
    n_have = 0 if cat is None else len(cat)
    if n_have >= Config.REG_MIN_STARS or min(lum.shape) < 64:
        return cat
    h, w = (lum.shape[0] // 2) * 2, (lum.shape[1] // 2) * 2
    binned = lum[:h, :w].astype(np.float64).reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    for k in (12.0, 8.0, 6.0):
        try:
            found = detect_stars_matched_filter(binned, fwhm=3.0, k_confirm=k)
        except Exception as e:
            _log.debug("registration star rescue failed: %s", e)
            return cat
        if len(found) >= Config.REG_MIN_STARS:
            break
    if len(found) <= n_have:
        return cat
    found = found[np.argsort(-found['flux'])][:Config.AFFINE_MAX_STARS]
    # Binned pixel i covers full-res pixels 2i and 2i+1: centre at 2i + 0.5.
    found['xcentroid'] = found['xcentroid'] * 2.0 + 0.5
    found['ycentroid'] = found['ycentroid'] * 2.0 + 0.5
    return found


def _blind_match_transform(ref_stars: Optional[Any], img_stars: Optional[Any]) -> Optional[Any]:
    """Find a rigid (rotation+translation) transform between two star
    catalogs with no assumption about the rotation angle -- see
    src/blind_match.py. Called as a fallback when the near-zero-rotation
    RANSAC match in match_stars_affine fails (e.g. too few detected stars,
    or genuinely large rotation between the two frames -- cross-night
    --merge on an alt-az mount is the main case). Returns a RigidTransform
    (same `.params` interface skimage's EuclideanTransform had), or None.
    """
    try:
        return match_rigid_unknown_rotation(img_stars, ref_stars)
    except Exception:
        return None


def blind_match_in(ref_stars, img_stars, ref_shape: Tuple[int, int],
                   img_shape: Tuple[int, int]) -> Optional[Any]:
    """``_blind_match_transform``, also for an image that covers more sky than the reference.

    The matcher compares the 40 brightest stars of each list. In a larger image most of
    those lie outside the reference's field, so when the whole-image match fails or few
    stars agree with it, windows of the reference's size are tried, from the centre
    outward in half-window steps, and the fit most stars agree with is returned. An image
    no larger than the reference on either axis gets the plain match."""
    best = _blind_match_transform(ref_stars, img_stars)
    (H, W), (h, w) = ref_shape, img_shape
    if (h <= H and w <= W) or ref_stars is None or img_stars is None:
        return best

    def _agree(tf):
        n, share = fit_support(tf, ref_stars, img_stars)
        return n, n >= Config.AFFINE_SUPPORT_MIN_STARS and share >= Config.AFFINE_SUPPORT_MIN_FRAC

    n_best, good = _agree(best) if best is not None else (0, False)
    if good:
        return best

    def _starts(size, win):
        last = max(size - win, 0)
        return sorted({*range(0, last, max(win // 2, 1)), last})

    corners = sorted(((y, x) for y in _starts(h, H) for x in _starts(w, W)),
                     key=lambda p: abs(p[0] + H / 2 - h / 2) + abs(p[1] + W / 2 - w / 2))
    xs, ys = np.asarray(img_stars['xcentroid']), np.asarray(img_stars['ycentroid'])
    for y, x in corners:
        inside = (ys >= y) & (ys < y + H) & (xs >= x) & (xs < x + W)
        tf = _blind_match_transform(ref_stars, img_stars[inside])
        if tf is None:
            continue
        n, good = _agree(tf)
        if n > n_best:
            best, n_best = tf, n
        if good:
            return tf
    return best


def centre_shift(shift, transform, H: int, W: int) -> Tuple[float, float]:
    """``(dy, dx)`` of the frame's centre. A transform's own translation is where the
    corner (0, 0) lands, which moves by hundreds of pixels when the field only turns."""
    if transform is None:
        return float(shift[0]), float(shift[1])
    c = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    d = transform.params[:2, :2] @ c + transform.params[:2, 2] - c
    return float(d[1]), float(d[0])


def fit_support(transform, ref_stars, img_stars, tol: float = 3.0) -> Tuple[int, float]:
    """``(n, share)``: reference stars that ``transform`` puts an image star on, and
    their share of the shorter of the two lists. All stars count: the lists run down the
    frame, so the first few of each are different sky once the field has turned."""
    from scipy.spatial import cKDTree
    ref, img = (np.column_stack([np.asarray(s['xcentroid'], np.float64),
                                 np.asarray(s['ycentroid'], np.float64)])
                for s in (ref_stars, img_stars))
    if not len(ref) or not len(img):
        return 0, 0.0
    d, i = cKDTree(ref).query(img @ transform.params[:2, :2].T + transform.params[:2, 2], k=1)
    n = len(np.unique(i[d < tol]))
    return n, n / min(len(ref), len(img))


def _supported(transform, ref_stars, img_stars, H: int, W: int, frac: float) -> bool:
    """The frame's centre stayed near and many stars agree, whatever the angle."""
    dy, dx = centre_shift((0.0, 0.0), transform, H, W)
    if abs(dx) > frac * W or abs(dy) > frac * H:
        return False
    n, share = fit_support(transform, ref_stars, img_stars)
    return n >= Config.AFFINE_SUPPORT_MIN_STARS and share >= Config.AFFINE_SUPPORT_MIN_FRAC


def credible_fit(transform, ref_stars, img_stars, H: int, W: int,
                 shift_frac: Optional[float] = None):
    """The rigid fit to use for a frame, or None: ``transform`` (a star match seeded with a
    shift; may be None) when many stars agree with it, else the rotation-blind match when
    they agree with that, else whichever there is if it moves the frame only a little.

    On an alt-az mount the field turns through a session (70 deg in 3 h 44 min on a DWARF
    mini's Rosette; at every angle 75-80% of the stars matched to 0.4 px and the centre stayed
    within 80 px). Judging by the angle and the corner's shift alone dropped 265 of that
    session's 711 frames, and a seeded match, which assumes little rotation, can settle on
    three or four stars that line up by chance."""
    if ref_stars is None or img_stars is None:
        return None
    frac = Config.MAX_REALISTIC_SHIFT_FRAC if shift_frac is None else shift_frac
    if transform is not None and _supported(transform, ref_stars, img_stars, H, W, frac):
        return transform
    blind = _blind_match_transform(ref_stars, img_stars)
    if blind is not None and _supported(blind, ref_stars, img_stars, H, W, frac):
        return blind
    fit = transform if transform is not None else blind
    if fit is None:
        return None
    P = fit.params
    small = (abs(P[0, 2]) <= frac * W and abs(P[1, 2]) <= frac * H
             and abs(np.degrees(np.arctan2(P[1, 0], P[0, 0]))) <= Config.AFFINE_MAX_ROTATION_DEG)
    return fit if small else None


def native_field_warp() -> bool:
    """Can the native kernel warp a frame with a local displacement field? If not, such a
    frame takes scipy (or the GPU) over full-frame coordinate grids, several times slower."""
    return HAS_NATIVE and hasattr(_native, 'warp_field_lanczos3_into')


def apply_transform(img: np.ndarray, shift: Optional[Tuple[float, float]] = None,
                    transform: Optional[Any] = None,
                    local_field: Optional[np.ndarray] = None,
                    crop: Optional[Tuple[int, int, int, int]] = None,
                    out: Optional[np.ndarray] = None) -> np.ndarray:
    """``_apply_transform_impl``'s warp, optionally of only a window of the output.

    ``crop=(top, bottom, left, right)`` returns ``warp(img)[top:bottom, left:right]``. The
    native Lanczos path computes just that window (bit-identical to slicing the full warp:
    same arithmetic per pixel, see ``warp_affine_lanczos3``'s ``origin``); everything else
    warps the full frame and slices. Phase 3 discards everything outside the common crop, so
    warping it was pure waste -- 41% of the pixels on a session with a 1415x2598 crop of
    2048x3056.

    ``out`` (with ``crop``): an array of the window's shape to write the result into,
    which is returned. The native path warps straight into it (``warp_affine_lanczos3_into``,
    bit-identical); otherwise the result is computed as usual and copied in.

    ``local_field`` (see ``_apply_transform_impl``) goes through the same Lanczos-3 kernel
    (``warp_field_lanczos3_into``), so a session's frames with and without a field are
    resampled alike; only without the native module does it take scipy's cubic spline.
    """
    if (crop is None and local_field is not None and isinstance(img, np.ndarray)
            and img.ndim == 3):
        crop = (0, img.shape[0], 0, img.shape[1])
    if crop is None:
        if out is not None:
            out[...] = _apply_transform_impl(img, shift, transform, local_field)
            return out
        return _apply_transform_impl(img, shift, transform, local_field)
    top, bottom, left, right = (int(v) for v in crop)
    # Native even with --use-gpu: the multithreaded Lanczos-3 kernel is the validated
    # warp, and cupy's order-3 spline ran alignment at 0.8 frames/s on a 4 GB card
    # (VRAM-capped workers) against 10 on the CPU.
    native_ok = ((local_field is None or native_field_warp()) and HAS_NATIVE
                 and isinstance(img, np.ndarray) and img.dtype == np.float32
                 and img.flags['C_CONTIGUOUS'] and img.ndim == 3
                 and hasattr(_native, 'warp_affine_lanczos3')
                 and 0 <= top < bottom <= img.shape[0] and 0 <= left < right <= img.shape[1])
    if native_ok:
        try:
            if transform is not None:
                R = transform.params[:2, :2]
                t_xy = transform.params[:2, 2]
                mat = R
                off = -R @ np.array([t_xy[1], t_xy[0]])
            elif shift is not None:
                mat = np.eye(2)
                off = np.array([-shift[0], -shift[1]], dtype=np.float64)
            else:
                mat, off = np.eye(2), np.zeros(2)
            mat_l = mat.astype(np.float64).ravel().tolist()
            off_l = off.astype(np.float64).tolist()
            shape = (bottom - top, right - left, img.shape[2])
            into = (isinstance(out, np.ndarray) and out.dtype == np.float32
                    and out.shape == shape
                    and out.flags['C_CONTIGUOUS'] and out.flags['WRITEABLE'])
            if local_field is not None:
                dst = out if into else np.empty(shape, np.float32)
                _native.warp_field_lanczos3_into(
                    img, dst, mat_l, off_l,
                    np.ascontiguousarray(local_field, dtype=np.float32), 0.0, (top, left))
                if out is None or into:
                    return dst
                out[...] = dst
                return out
            if into and hasattr(_native, 'warp_affine_lanczos3_into'):
                _native.warp_affine_lanczos3_into(img, out, mat_l, off_l, 0.0, (top, left))
                return out
            res = _native.warp_affine_lanczos3(img, mat_l, off_l, bottom - top, right - left,
                                               0.0, (top, left))
            if out is not None:
                out[...] = res
                return out
            return res
        except Exception as exc:
            _log.debug("native windowed warp failed (%s); warping the full frame", exc)
    res = _apply_transform_impl(img, shift, transform, local_field)[top:bottom, left:right]
    if out is not None:
        out[...] = res
        return out
    return res


def warp_onto(img: np.ndarray, H: int, W: int, shift: Optional[Tuple[float, float]] = None,
              transform: Optional[Any] = None) -> np.ndarray:
    """``apply_transform`` of an image at least ``(H, W)`` large (``utils.embed_on_canvas``)
    onto the ``(H, W)`` grid its transform maps to."""
    if img.shape[:2] == (H, W):
        return apply_transform(img, shift=shift, transform=transform)
    return np.ascontiguousarray(
        apply_transform(img, shift=shift, transform=transform, crop=(0, H, 0, W)))


def _apply_transform_impl(img: np.ndarray, shift: Optional[Tuple[float, float]] = None,
                          transform: Optional[Any] = None,
                          local_field: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply translation or affine transform to a multi-channel image.

    Uses cubic spline interpolation (order=3) for subpixel accuracy.
    Dispatches to GPU (cupyx.scipy.ndimage) when available.

    ``local_field`` (optional): a coarse (Gc, Gc, 2) elastic displacement
    field from ``fit_displacement_field``, composed into the SAME resample
    pass as the affine/shift warp (source coordinate = affine_src(o) -
    R @ D(o), sampled via ``map_coordinates``) rather than a second warp —
    two independent interpolation passes would compound blur/ringing.
    This is the path without the native module (cubic ``map_coordinates``);
    with it, ``apply_transform`` warps such a frame by
    ``warp_field_lanczos3_into`` and never gets here.
    """
    # Ensure 3D shape for consistent channel processing (H, W, 1) for grayscale
    original_ndim = img.ndim
    if original_ndim == 2:
        img = img[:, :, np.newaxis]
        squeeze_back = True
    else:
        squeeze_back = False

    gpu = get_gpu()

    def _run(xp, _ndimage, img_arr):
        if local_field is not None:
            H_i, W_i = img_arr.shape[:2]
            oy, ox = np.mgrid[0:H_i, 0:W_i].astype(np.float64)
            if transform is not None:
                matrix = transform.params
                R = matrix[:2, :2]
                t_xy = matrix[:2, 2]
                t_rowcol = np.array([t_xy[1], t_xy[0]])
                offset = -R @ t_rowcol
                base_y = R[0, 0] * oy + R[0, 1] * ox + offset[0]
                base_x = R[1, 0] * oy + R[1, 1] * ox + offset[1]
            elif shift is not None:
                R = np.eye(2)
                base_y = oy - shift[0]
                base_x = ox - shift[1]
            else:
                R = np.eye(2)
                base_y, base_x = oy, ox
            dy, dx = sample_displacement_field(local_field, H_i, W_i, oy, ox)
            src_y = base_y - (R[0, 0] * dy + R[0, 1] * dx)
            src_x = base_x - (R[1, 0] * dy + R[1, 1] * dx)
            coords = xp.asarray(np.stack([src_y, src_x], axis=0))
            result = xp.empty_like(img_arr)
            for c in range(img_arr.shape[2]):
                result[:, :, c] = _ndimage.map_coordinates(
                    img_arr[:, :, c], coords, order=3, mode='constant', cval=0.0
                )
            return result
        if transform is not None:
            matrix = transform.params
            R = matrix[:2, :2]
            t_xy = matrix[:2, 2]
            t_rowcol = np.array([t_xy[1], t_xy[0]])
            offset = -R @ t_rowcol
            mat_d = xp.asarray(R)
            off_d = xp.asarray(offset)
            result = xp.empty_like(img_arr)
            for c in range(img_arr.shape[2]):
                result[:, :, c] = _ndimage.affine_transform(
                    img_arr[:, :, c], mat_d, offset=off_d,
                    order=3, mode='constant', cval=0.0
                )
            return result
        elif shift is not None:
            result = xp.empty_like(img_arr)
            for c in range(img_arr.shape[2]):
                result[:, :, c] = _ndimage.shift(
                    img_arr[:, :, c], shift=shift, order=3,
                    mode='constant', cval=0.0, prefilter=True
                )
            return result
        return img_arr

    if transform is None and shift is None and local_field is None:
        if squeeze_back:
            img = img[:, :, 0]
        return img

    # The GPU only for warps the native kernel cannot do (an elastic field, a
    # non-float32 or device-resident input): see apply_transform's windowed path.
    native_can = (local_field is None and HAS_NATIVE and isinstance(img, np.ndarray)
                  and img.dtype == np.float32 and img.flags['C_CONTIGUOUS'])
    if gpu.active and not native_can:
        try:
            result = _run(gpu.xp, gpu.xndimage, gpu.to_device(img))
            out = gpu.to_host(result)
            return out[:, :, 0] if squeeze_back else out
        except Exception as exc:
            if gpu.is_oom(exc):
                # Permanent fallback, not just free_pool(): a single freed
                # pool essentially never resolves a real capacity OOM (the
                # workload just doesn't fit in this card's VRAM), so retrying
                # the GPU on every subsequent frame here (this runs once per
                # frame) just repeats the same OOM each time -- observed in
                # the wild as a long cascade of CUDA errors, some from
                # exception classes is_oom() doesn't recognize, escaping
                # uncaught. Matches the disable() convention debayer.py's
                # GPU call sites already use.
                gpu.disable()
            else:
                raise

    # CPU path (also OOM fallback). Prefer the native Lanczos-3 warp: it holds
    # star FWHM and flux identical to scipy order-3, its mild per-frame ringing
    # averages out across dithered frames (validated), and it is multithreaded.
    img_cpu = np.asarray(img)
    if (local_field is None and HAS_NATIVE
            and img_cpu.dtype == np.float32 and img_cpu.flags['C_CONTIGUOUS']):
        try:
            H_i, W_i = img_cpu.shape[:2]
            if transform is not None:
                matrix = transform.params
                R = matrix[:2, :2]
                t_xy = matrix[:2, 2]
                t_rowcol = np.array([t_xy[1], t_xy[0]])
                mat = R
                off = -R @ t_rowcol
            else:  # pure translation: out[o] = in[o - shift]
                mat = np.eye(2)
                off = np.array([-shift[0], -shift[1]], dtype=np.float64)
            out = _native.warp_affine_lanczos3(
                img_cpu, mat.astype(np.float64).ravel().tolist(),
                off.astype(np.float64).tolist(), int(H_i), int(W_i), 0.0)
            return out[:, :, 0] if squeeze_back else out
        except Exception as exc:
            _log.debug("native warp failed (%s); using scipy", exc)

    from scipy import ndimage as _scipy_ndimage
    result = _run(np, _scipy_ndimage, img_cpu)
    out = np.asarray(result)
    return out[:, :, 0] if squeeze_back else out


def calculate_shift(ref: np.ndarray, img: np.ndarray, upsample: int = 10, verbose: bool = False, debug: bool = False, frame_name: str = "", skip_phase_cc: bool = False, use_pyramid: bool = True, seed_shift: Optional[Tuple[float, float]] = None, masked_correlation: bool = False, corr_downsample: int = 1) -> Tuple[float, float]:
    """Calculate the (shift_y, shift_x) needed to align ``img`` to ``ref``.

    Registration cascade:
      1. Multi-scale pyramid (coarse-to-fine) — handles large shifts reliably
      2. Phase cross-correlation (src/phase_correlate.py) — sub-pixel accurate when error < 0.1.
      3. FFT cross-correlation at full resolution — fallback for phase-cc failure.
      4. Centroid difference — last resort for featureless or very noisy frames.

    ``seed_shift`` supplies a pre-computed coarse shift (e.g. the pyramid shift
    already calculated during reference-frame selection).  When given it is used
    in place of running the pyramid pass again, so the expensive coarse-to-fine
    registration runs only once per frame across the whole pipeline.
    """
    debug_info = []

    # Debug mode: save diagnostic images
    if debug and frame_name:
        try:
            os.makedirs('_registration_debug', exist_ok=True)
            # Save normalized versions
            ref_norm = (ref - np.min(ref)) / (np.max(ref) - np.min(ref) + 1e-12) * 255
            img_norm = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-12) * 255

            if Image is not None:
                Image.fromarray(ref_norm.astype(np.uint8)).save(f'_registration_debug/{frame_name}_ref.png')
                Image.fromarray(img_norm.astype(np.uint8)).save(f'_registration_debug/{frame_name}_img.png')

            # Save statistics
            with open(f'_registration_debug/{frame_name}_stats.txt', 'w') as f:
                f.write(f"Reference:\n  min={np.min(ref):.2f}, max={np.max(ref):.2f}, mean={np.mean(ref):.2f}, std={np.std(ref):.2f}\n")
                f.write(f"Image:\n  min={np.min(img):.2f}, max={np.max(img):.2f}, mean={np.mean(img):.2f}, std={np.std(img):.2f}\n")
        except Exception:
            _log.debug("calculate_shift: ignored error", exc_info=True)

    # Step 1: Multi-scale pyramid registration (coarse-to-fine).
    # A caller-supplied seed (from the reference-selection pyramid pass) lets us
    # skip recomputing the pyramid — it is the same coarse-to-fine result.
    pyramid_shift = (0.0, 0.0)
    if seed_shift is not None:
        psy, psx = seed_shift
        if np.isfinite(psy) and np.isfinite(psx):
            pyramid_shift = (float(psy), float(psx))
            debug_info.append(f"pyramid (seeded): shift=({psx:.1f}, {psy:.1f})")
    elif use_pyramid:
        try:
            psy, psx = calculate_shift_pyramid(ref, img)
            if np.isfinite(psy) and np.isfinite(psx):
                pyramid_shift = (psy, psx)
                debug_info.append(f"pyramid: shift=({psx:.1f}, {psy:.1f})")
        except Exception as exc:
            debug_info.append(f"pyramid error: {type(exc).__name__}")

    # Pre-apply pyramid shift once; reused by both phase_cc and FFT paths
    psy, psx = pyramid_shift
    if psy != 0.0 or psx != 0.0:
        img_shifted = ndimage.shift(img, shift=(psy, psx), order=1,
                                    mode='constant', cval=0.0)
    else:
        img_shifted = img

    # Masked cross-correlation: suppress bright nebula emission in background
    if masked_correlation:
        try:
            ref_lum_m = ref.copy().astype(np.float32)
            img_lum_m = img_shifted.copy().astype(np.float32)
            bg_ref = float(np.median(ref_lum_m))
            fill_ref = float(np.mean(ref_lum_m > 2 * bg_ref))
            if fill_ref > 0.3:
                from scipy.ndimage import binary_dilation
                thresh_ref = float(np.percentile(ref_lum_m, 85))
                thresh_img = float(np.percentile(img_lum_m, 85))
                struct = np.ones((21, 21), dtype=bool)
                mask_ref = binary_dilation(ref_lum_m > thresh_ref, structure=struct)
                mask_img = binary_dilation(img_lum_m > thresh_img, structure=struct)
                ref_lum_m[mask_ref] = 0.0
                img_lum_m[mask_img] = 0.0
                ref = ref_lum_m
                img_shifted = img_lum_m
        except Exception:
            _log.debug("calculate_shift: ignored error", exc_info=True)

    # Use phase cross correlation for subpixel shifts
    if not skip_phase_cc:
        try:
            img_pre = img_shifted

            ref_std = float(np.std(ref))
            img_std = float(np.std(img_pre))
            # Skip phase_cc when either image has near-zero variance — normalization
            # produces huge values that confuse the correlation.
            if ref_std < 1.0 or img_std < 1.0:
                debug_info.append("phase_cc skipped: near-zero image variance")
                raise StopIteration  # caught by outer except, falls through to FFT

            ref_norm = (ref - np.mean(ref)) / ref_std
            img_norm = (img_pre - np.mean(img_pre)) / img_std

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                warnings.simplefilter("ignore", UserWarning)
                shift, error, diffphase = phase_cross_correlation(ref_norm, img_norm, upsample_factor=upsample)
            debug_info.append(f"phase_cc: shift={shift}, error={error:.4f}")

            if np.isfinite(shift).all() and np.abs(shift).max() < max(ref.shape) * 0.5:
                if error < 0.1:
                    total_sy = float(shift[0]) + psy
                    total_sx = float(shift[1]) + psx
                    if verbose:
                        if total_sy == 0.0 and total_sx == 0.0:
                            print(f"      [phase_correlation: zero shift (error={error:.4f}, images well-aligned)]")
                        else:
                            print(f"      [phase_correlation succeeded: shift=({total_sx:.3f}, {total_sy:.3f}), error={error:.4f}]")
                    return total_sy, total_sx
                else:
                    debug_info.append(f"phase_cc rejected: high error ({error:.4f} >= 0.1)")
            else:
                debug_info.append(f"phase_cc rejected: nan/inf or too large ({np.abs(shift).max():.1f} > {max(ref.shape) * 0.5:.1f})")
        except Exception as e:
            debug_info.append(f"phase_cc error: {type(e).__name__}")

    # FFT cross-correlation at full resolution with zero-padding.
    try:
        gpu = get_gpu()
        xp = gpu.xp

        img_fft = img_shifted  # reuse pyramid-shifted image computed above

        h, w = ref.shape
        if psy != 0.0 or psx != 0.0:
            # The pre-shift fills vacated edges with zeros. A whole-image mean
            # includes those zeros, making the padded border strongly negative
            # after subtraction. The FFT treats this as a large feature and
            # produces a spurious correlation peak that fails the validity check,
            # causing unnecessary fallback to centroid.
            # Fix: compute means only over the valid overlap region; zero-fill
            # outside so the FFT only operates on real pixel data.
            y0 = max(0, int(round(psy)))
            y1 = h + min(0, int(round(psy)))
            x0 = max(0, int(round(psx)))
            x1 = w + min(0, int(round(psx)))
            # float32 (complex64 FFT) halves the cost/memory of the zero-padded
            # 2H×2W transform; only the correlation-peak location is used.
            if y1 > y0 and x1 > x0:
                ref_region = ref[y0:y1, x0:x1].astype(np.float32)
                img_region = img_fft[y0:y1, x0:x1].astype(np.float32)
                ref_np = np.zeros((h, w), dtype=np.float32)
                img_np = np.zeros((h, w), dtype=np.float32)
                ref_np[y0:y1, x0:x1] = ref_region - ref_region.mean()
                img_np[y0:y1, x0:x1] = img_region - img_region.mean()
            else:
                ref_np = (ref - np.mean(ref)).astype(np.float32)
                img_np = (img_fft - np.mean(img_fft)).astype(np.float32)
        else:
            ref_np = (ref - np.mean(ref)).astype(np.float32)
            img_np = (img_fft - np.mean(img_fft)).astype(np.float32)

        # Optional block-average downsample before correlating: the residual
        # being solved for here is small (the pyramid/seed already removed
        # the bulk of the shift), so a coarser grid still resolves it — and
        # halving the side length quarters the FFT's O(N^2 log N) cost per
        # factor of 2. The recovered (integer + parabolic) offset is in
        # downsampled-pixel units and is scaled back up by the factor.
        scale = 1
        if corr_downsample > 1:
            r_ds, i_ds = ref_np, img_np
            n = corr_downsample
            while n > 1 and min(r_ds.shape) >= 64:
                r_ds = _downsample_half(r_ds)
                i_ds = _downsample_half(i_ds)
                scale *= 2
                n //= 2
            ref_np, img_np = r_ds, i_ds

        h_c, w_c = ref_np.shape
        if gpu.active:
            pad_h, pad_w = 2 * h_c, 2 * w_c
            ref_norm = xp.asarray(ref_np)
            img_norm = xp.asarray(img_np)
            F_ref = xp.fft.rfft2(ref_norm, s=(pad_h, pad_w))
            F_img = xp.fft.rfft2(img_norm, s=(pad_h, pad_w))
            corr = xp.fft.irfft2(F_ref * xp.conj(F_img), s=(pad_h, pad_w))
            del F_ref, F_img, ref_norm, img_norm  # free VRAM immediately
        else:
            # scipy's vendored pocketfft is ~2.7x faster than numpy's at these
            # sizes (measured on this codebase's actual padded shapes) despite
            # being the same algorithm family -- separately-built/optimized
            # copy. workers=1: this call already runs inside a per-frame
            # ThreadPoolExecutor, so internal multi-threading would just
            # oversubscribe the same cores the outer pool is using.
            # Padding to next_fast_len (a highly-composite size >= 2x, never
            # smaller) instead of exactly 2x avoids landing on a dimension
            # with a large prime factor (e.g. 2*3056=6112=2^5*191 forces
            # Bluestein's algorithm); ~2x faster on top of the numpy->scipy
            # switch, same correlation-peak result since it only adds extra
            # zero margin.
            pad_h, pad_w = sfft.next_fast_len(2 * h_c), sfft.next_fast_len(2 * w_c)
            F_ref = sfft.rfft2(ref_np, s=(pad_h, pad_w), workers=1)
            F_img = sfft.rfft2(img_np, s=(pad_h, pad_w), workers=1)
            corr = sfft.irfft2(F_ref * np.conj(F_img), s=(pad_h, pad_w), workers=1)
            del F_ref, F_img

        peak_flat = int(xp.argmax(corr))
        peak = (peak_flat // corr.shape[1], peak_flat % corr.shape[1])
        dy = peak[0] if peak[0] < h_c else peak[0] - pad_h
        dx = peak[1] if peak[1] < w_c else peak[1] - pad_w

        # Parabolic subpixel refinement (wrap-safe)
        py, px = peak
        sub_y = sub_x = 0.0
        vc = float(corr[py, px])
        vm = float(corr[(py - 1) % pad_h, px])
        vp = float(corr[(py + 1) % pad_h, px])
        denom = 2.0 * (2.0 * vc - vm - vp)
        if abs(denom) > 1e-12:
            sub_y = max(-0.5, min(0.5, (vp - vm) / denom))
        vm = float(corr[py, (px - 1) % pad_w])
        vp = float(corr[py, (px + 1) % pad_w])
        denom = 2.0 * (2.0 * vc - vm - vp)
        if abs(denom) > 1e-12:
            sub_x = max(-0.5, min(0.5, (vp - vm) / denom))
        del corr  # free VRAM

        shift_y = float((dy + sub_y) * scale) + psy
        shift_x = float((dx + sub_x) * scale) + psx

        if np.isfinite(shift_y) and np.isfinite(shift_x) and max(abs(shift_y), abs(shift_x)) < max(h, w) * 0.5:
            if verbose:
                print(f"      [fft_xcorr: shift=({shift_x:.1f}, {shift_y:.1f})]")
            return shift_y, shift_x
        else:
            debug_info.append(f"fft_xcorr rejected: shift ({shift_y:.1f}, {shift_x:.1f}) too large")
    except Exception as e:
        debug_info.append(f"fft_xcorr error: {type(e).__name__}")

    # Fallback to centroid difference — compute all percentile thresholds in one pass
    _pcts = list(Config.CENTROID_PERCENTILES)
    _ref_thresholds = np.percentile(ref, _pcts)
    _img_thresholds = np.percentile(img, _pcts)

    for percentile, thresh_ref, thresh_img in zip(_pcts, _ref_thresholds, _img_thresholds):
        try:
            rmask = ref > thresh_ref
            imask = img > thresh_img
            n_ref = rmask.sum()
            n_img = imask.sum()

            if n_ref > 10 and n_img > 10:
                cim = ndimage.center_of_mass(ref * rmask)
                cim2 = ndimage.center_of_mass(img * imask)
                if cim and cim2:
                    shift_y = float(cim[0] - cim2[0])
                    shift_x = float(cim[1] - cim2[1])
                    shift_mag = np.sqrt(shift_x**2 + shift_y**2)

                    if shift_mag > 0.1 or n_ref > 50:
                        if verbose:
                            print(f"      [centroid fallback (p{percentile}): ({shift_x:.1f}, {shift_y:.1f})]")
                        return shift_y, shift_x

            debug_info.append(f"centroid(p{percentile}): n_ref={n_ref}, n_img={n_img}")
        except Exception:
            _log.debug("calculate_shift: ignored error", exc_info=True)

    if verbose and debug_info:
        print("      [CRITICAL: no registration method succeeded] " + " | ".join(debug_info))
    return 0.0, 0.0


def _fft_shift_single(ref: np.ndarray, img: np.ndarray) -> Tuple[float, float]:
    """Fast integer-accurate FFT cross-correlation without GPU, for pyramid levels."""
    # float32 transforms (complex64) halve the FFT cost/memory vs float64; the
    # result is only used for integer-peak detection, which is unaffected.
    ref_n = (ref - ref.mean()).astype(np.float32, copy=False)
    img_n = (img - img.mean()).astype(np.float32, copy=False)
    h, w = ref_n.shape
    pad_h, pad_w = sfft.next_fast_len(2 * h), sfft.next_fast_len(2 * w)
    F_ref = sfft.rfft2(ref_n, s=(pad_h, pad_w), workers=1)
    F_img = sfft.rfft2(img_n, s=(pad_h, pad_w), workers=1)
    corr = sfft.irfft2(F_ref * np.conj(F_img), s=(pad_h, pad_w), workers=1)
    peak_flat = int(np.argmax(corr))
    py, px = peak_flat // corr.shape[1], peak_flat % corr.shape[1]
    dy = py if py < h else py - pad_h
    dx = px if px < w else px - pad_w
    return float(dy), float(dx)


def _downsample_half(arr: np.ndarray) -> np.ndarray:
    """2x box-downsample (even-cropped 2x2 average)."""
    if (HAS_NATIVE and hasattr(_native, 'downsample_half_f32') and isinstance(arr, np.ndarray)
            and arr.dtype == np.float32 and arr.ndim == 2 and arr.flags.c_contiguous):
        # one read pass, same f32 operation order (bit-identical); numpy made three
        # strided adds with temporaries -- most of the reference-selection pass
        return _native.downsample_half_f32(arr)
    h2 = (arr.shape[0] // 2) * 2
    w2 = (arr.shape[1] // 2) * 2
    a = arr[:h2, :w2]
    return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) * 0.25


def _int_shift(arr: np.ndarray, sy: int, sx: int) -> np.ndarray:
    """Integer translation with zero fill — pyramid totals are always whole
    pixels, so bilinear ndimage.shift is pure overhead here."""
    out = np.zeros_like(arr)
    h, w = arr.shape
    ys0, ys1 = max(0, sy), min(h, h + sy)
    xs0, xs1 = max(0, sx), min(w, w + sx)
    if ys1 > ys0 and xs1 > xs0:
        out[ys0:ys1, xs0:xs1] = arr[ys0 - sy:ys1 - sy, xs0 - sx:xs1 - sx]
    return out


# The pyramid's job is a coarse integer seed: calculate_shift's residual FFT
# correlation re-solves the shift on top of it and tolerates seed errors of
# several pixels (measured: 0.9px seed offset -> 0.013px final). Correlating
# the finest (full-res) level therefore buys nothing the residual pass does
# not redo -- and it is 4x the work of the half-res level. Stop there.
_PYRAMID_STOP_LEVEL = 1


def prepare_ref_pyramid(ref: np.ndarray, levels: int = 4, min_size: int = 32) -> list:
    """Precompute a fixed reference's pyramid FFTs once, for reuse across many
    frames. Returns a coarsest-to-finest... no — finest-to-coarsest list matching
    ``calculate_shift_pyramid`` indexing: entry lvl = (F_ref, h, w, pad_h, pad_w).

    When one reference is registered against N frames (reference selection, and
    the whole registration phase), this removes N-1 redundant reference-pyramid
    builds and N-1 redundant reference FFTs per level. Levels below the
    pyramid stop level hold None (never correlated — see _PYRAMID_STOP_LEVEL);
    f32 throughout, the correlation peak is integer-precision anyway.
    """
    ref_pyr = [ref.astype(np.float32)]
    for _ in range(levels - 1):
        if min(ref_pyr[-1].shape) // 2 < min_size:
            break
        ref_pyr.append(_downsample_half(ref_pyr[-1]))
    stop = min(_PYRAMID_STOP_LEVEL, len(ref_pyr) - 1)
    prepared = []
    for lvl, r in enumerate(ref_pyr):
        if lvl < stop:
            prepared.append(None)
            continue
        ref_n = (r - r.mean()).astype(np.float32, copy=False)
        h, w = ref_n.shape
        pad_h, pad_w = sfft.next_fast_len(2 * h), sfft.next_fast_len(2 * w)
        F_ref = sfft.rfft2(ref_n, s=(pad_h, pad_w), workers=1)
        prepared.append((F_ref, h, w, pad_h, pad_w, np.ascontiguousarray(ref_n)))
    return prepared


# Below the coarsest pyramid level the shift is already known to a couple of
# pixels (the coarser estimate, doubled), so the correlation is evaluated
# directly at lags |d| <= _PYRAMID_WINDOW instead of through a full FFT
# zero-padded to twice each axis (~110 of ~155 ms per frame at the half-res
# level). Same linear correlation either way; when the best lag sits on the
# window edge the peak may lie outside it, and the full FFT runs as before.
_PYRAMID_WINDOW = 2


def _xcorr_window_numpy(ref: np.ndarray, img: np.ndarray, radius: int) -> np.ndarray:
    """numpy mirror of the native ``xcorr_window``: c[dy+r, dx+r] =
    sum_p ref[p + d] * img[p] over p with p and p + d inside the frame."""
    h, w = img.shape
    n = 2 * radius + 1
    out = np.zeros((n, n))
    for i, dy in enumerate(range(-radius, radius + 1)):
        for j, dx in enumerate(range(-radius, radius + 1)):
            y0, y1 = max(0, -dy), h - max(0, dy)
            x0, x1 = max(0, -dx), w - max(0, dx)
            if y1 > y0 and x1 > x0:
                a = ref[y0 + dy:y1 + dy, x0 + dx:x1 + dx].astype(np.float64)
                b = img[y0:y1, x0:x1].astype(np.float64)
                out[i, j] = float(np.sum(a * b))
    return out


def _xcorr_window(ref: np.ndarray, img: np.ndarray, radius: int) -> np.ndarray:
    if HAS_NATIVE and hasattr(_native, 'xcorr_window'):
        try:
            return np.asarray(_native.xcorr_window(np.ascontiguousarray(ref, dtype=np.float32),
                                                   np.ascontiguousarray(img, dtype=np.float32),
                                                   int(radius)))
        except Exception:
            _log.debug("_xcorr_window: ignored error", exc_info=True)
    return _xcorr_window_numpy(ref, img, radius)


def calculate_shift_pyramid_pref(prepared: list, img: np.ndarray) -> Tuple[float, float]:
    """Pyramid registration using a precomputed reference pyramid (see
    ``prepare_ref_pyramid``). Matches ``calculate_shift_pyramid`` — only
    the reference-side work is hoisted out of the per-frame loop."""
    levels = len(prepared)
    stop = next((i for i, p in enumerate(prepared) if p is not None), 0)
    img_pyr: List[Optional[np.ndarray]] = [np.asarray(img, dtype=np.float32)]
    for lvl in range(1, levels):
        img_pyr.append(_downsample_half(img_pyr[-1]))
    total_sy, total_sx = 0.0, 0.0
    for lvl in range(levels - 1, stop - 1, -1):
        F_ref, h, w, pad_h, pad_w, ref_n = prepared[lvl]
        i = img_pyr[lvl]
        if total_sy != 0.0 or total_sx != 0.0:
            i = _int_shift(i, int(total_sy), int(total_sx))
        img_n = (i - i.mean()).astype(np.float32, copy=False)
        dy = dx = None
        if lvl < levels - 1:
            r = _PYRAMID_WINDOW
            c = _xcorr_window(ref_n, img_n, r)
            k = int(np.argmax(c))
            wy, wx = k // c.shape[1] - r, k % c.shape[1] - r
            if abs(wy) < r and abs(wx) < r:      # interior: the peak is inside the window
                dy, dx = wy, wx
        if dy is None:
            F_img = sfft.rfft2(img_n, s=(pad_h, pad_w), workers=1)
            corr = sfft.irfft2(F_ref * np.conj(F_img), s=(pad_h, pad_w), workers=1)
            peak_flat = int(np.argmax(corr))
            py, px = peak_flat // corr.shape[1], peak_flat % corr.shape[1]
            dy = py if py < h else py - pad_h
            dx = px if px < w else px - pad_w
        total_sy += dy
        total_sx += dx
        if lvl > 0:
            total_sy *= 2.0
            total_sx *= 2.0
    return total_sy, total_sx


def calculate_shift_pyramid(ref: np.ndarray, img: np.ndarray,
                             levels: int = 4,
                             min_size: int = 32) -> Tuple[float, float]:
    """Coarse-to-fine multi-scale pyramid registration."""
    def _downsample(arr: np.ndarray) -> np.ndarray:
        h2 = (arr.shape[0] // 2) * 2
        w2 = (arr.shape[1] // 2) * 2
        a = arr[:h2, :w2]
        return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) * 0.25

    # Build pyramids (f32: the correlation peak is integer-precision anyway)
    ref_pyr = [np.asarray(ref, dtype=np.float32)]
    img_pyr = [np.asarray(img, dtype=np.float32)]
    for _ in range(levels - 1):
        if min(ref_pyr[-1].shape) // 2 < min_size:
            break
        ref_pyr.append(_downsample(ref_pyr[-1]))
        img_pyr.append(_downsample(img_pyr[-1]))

    actual_levels = len(ref_pyr)
    total_sy, total_sx = 0.0, 0.0

    # Loop from coarsest (N-1) down to the stop level (see _PYRAMID_STOP_LEVEL:
    # the finest level only re-derives what the caller's residual correlation
    # solves again anyway, at 4x the cost of the half-res level).
    stop = min(_PYRAMID_STOP_LEVEL, actual_levels - 1)
    for lvl in range(actual_levels - 1, stop - 1, -1):
        r = ref_pyr[lvl]
        i = img_pyr[lvl]

        # Apply accumulated (always-integer) shift, then compute the residual
        if total_sy != 0.0 or total_sx != 0.0:
            i = _int_shift(i, int(total_sy), int(total_sx))

        sy_res, sx_res = _fft_shift_single(r, i)
        total_sy += sy_res
        total_sx += sx_res

        if lvl > 0:
            # Scale accumulated shift to next finer level (pixel units * 2)
            # We multiply total here so that the accumulated shift from coarser levels
            # is properly scaled when used as a starting point for the finer level.
            total_sy *= 2.0
            total_sx *= 2.0

    _log.debug("pyramid_registration: shift=(%.2f, %.2f) over %d levels",
               total_sy, total_sx, actual_levels)
    return total_sy, total_sx


def _covered_rectangle(shifts, transforms, H: int, W: int,
                       margin: float) -> Optional[Tuple[int, int, int, int]]:
    """Largest rectangle inside every frame's footprint, or None. The footprints are
    convex, so their overlap is too: a rectangle is covered when its corners are."""
    from src.full_field import EDGE_MARGIN_PX, GRID_STEP, coverage_count
    rows = np.unique(np.append(np.arange(0, H, GRID_STEP), H - 1))
    cols = np.unique(np.append(np.arange(0, W, GRID_STEP), W - 1))
    n = len(shifts)
    ok = coverage_count(shifts, transforms, rows, cols, H, W,
                        margin=EDGE_MARGIN_PX + margin) == n
    used = np.flatnonzero(ok.any(axis=1))
    if not len(used):
        return None
    first = cols[ok[used].argmax(axis=1)]
    last = cols[len(cols) - 1 - ok[used][:, ::-1].argmax(axis=1)]
    y = rows[used]
    h = y[None, :] - y[:, None]
    w = np.minimum(last[None, :], last[:, None]) - np.maximum(first[None, :], first[:, None])
    area = np.where((h > 0) & (w > 0), h * w, 0)
    i, j = np.unravel_index(int(area.argmax()), area.shape)
    if area[i, j] == 0:
        return None
    return int(y[i]), int(y[j]) + 1, int(max(first[i], first[j])), int(min(last[i], last[j])) + 1


def calc_common_crop(shifts: List[Tuple[float, float]], shape: Tuple[int, int],
                     transforms: Optional[List[Optional[Any]]] = None,
                     extra_margin_px: float = 0.0) -> Tuple[int, int, int, int]:
    """Compute the largest axis-aligned crop valid in all aligned frames.

    ``extra_margin_px``: additional trim on all four sides, on top of
    ``Config.CROP_MARGIN``. Used by elastic registration to keep the crop
    safely inside the region every frame's local displacement field could
    have pulled pixels from — the corner-based rectangle otherwise has no way
    to know about a spatially-varying (non-rigid) warp.

    The box between the frames' corners shrinks to nothing as the field turns (alt-az,
    hours); past ``AFFINE_MAX_ROTATION_DEG``, or when it is empty, the largest rectangle
    inside every footprint is used. The whole frame is only returned when the frames have
    no area in common: where a frame does not reach, the stack would average zeros in.
    """
    H, W = shape
    transforms = transforms or [None] * len(shifts)
    top_vals, bottom_vals, left_vals, right_vals = [], [], [], []

    for shift, transform in zip(shifts, transforms):
        sy, sx = shift
        if transform is not None:
            matrix = transform.params
            R = matrix[:2, :2]      # rotation in (col=x, row=y) space
            t_xy = matrix[:2, 2]    # [tx, ty] in (col=x, row=y)
            corners_xy = np.array([[0.0, 0.0], [W, 0.0], [0.0, H], [W, H]])
            out_xy = (R @ corners_xy.T).T + t_xy  # forward map to output
            cols_out = out_xy[:, 0]  # x = col
            rows_out = out_xy[:, 1]  # y = row

            top_vals.append(max(rows_out[0], rows_out[1]))
            bottom_vals.append(min(rows_out[2], rows_out[3]))
            left_vals.append(max(cols_out[0], cols_out[2]))
            right_vals.append(min(cols_out[1], cols_out[3]))
        else:
            top_vals.append(max(0.0, sy))
            bottom_vals.append(min(float(H), H + sy))
            left_vals.append(max(0.0, sx))
            right_vals.append(min(float(W), W + sx))

    margin = Config.CROP_MARGIN + int(np.ceil(extra_margin_px))
    top = int(np.ceil(max(top_vals))) + margin
    bottom = int(np.floor(min(bottom_vals))) - margin
    left = int(np.ceil(max(left_vals))) + margin
    right = int(np.floor(min(right_vals))) - margin

    from src.full_field import _turned
    if _turned(transforms) or top >= bottom or left >= right:
        rect = _covered_rectangle(shifts, transforms, H, W, margin)
        if rect is None:
            _log.warning("the frames have no area in common; stacking the whole frame")
            return 0, H, 0, W
        return rect
    return top, bottom, left, right


# Frame-to-frame jitter (median step around the session's average step vector) at
# which shifts count as dithering. Measured on frame headers: the Origin's dithering
# (firmware 1.4.6084+) steps a median 22-26 px between frames; undithered sessions
# 0.5-3 px of tracking drift and seeing.
DITHER_STEP_MIN_PX = 5.0


def detect_dither(shifts: List[Tuple[float, float]], verbose: bool = False) -> Dict[str, Any]:
    """Analyse registration shifts (in frame order) to detect dithering.

    Decided by the frame-to-frame jitter: the median length of each step between
    consecutive frames after removing the session's median step vector (the drift).
    Dithering jumps between positions; drift moves steadily; one large repoint in a
    drifting session is one step, not a median. The old test (random step direction
    and low lag-1 autocorrelation of the steps) mislabelled real sessions both ways:
    steps between independent dither positions have a lag-1 autocorrelation of -0.5,
    right at its threshold."""
    if len(shifts) < 3:
        return {'is_dithered': False, 'pattern': 'aligned',
                'mean_magnitude': 0.0, 'unique_positions': len(shifts),
                'direction_spread_deg': 0.0, 'autocorrelation': 0.0,
                'step_px': 0.0, 'drift_px_per_frame': 0.0}

    sy = np.array([s[0] for s in shifts], np.float64)
    sx = np.array([s[1] for s in shifts], np.float64)
    mags = np.sqrt(sy ** 2 + sx ** 2)
    mean_mag = float(np.mean(mags))
    unique_positions = len(set((int(round(y)), int(round(x))) for y, x in shifts))

    steps = np.column_stack([np.diff(sy), np.diff(sx)])
    drift = np.median(steps, axis=0)
    jitter = float(np.median(np.hypot(*(steps - drift).T)))
    drift_rate = float(np.hypot(*drift))

    non_zero = mags > 0.5
    if non_zero.sum() >= 3:
        ang = np.arctan2(sy[non_zero], sx[non_zero])
        R = np.hypot(np.mean(np.sin(ang)), np.mean(np.cos(ang)))
        direction_spread = float(np.degrees(np.sqrt(-2.0 * np.log(max(R, 1e-12)))))
    else:
        direction_spread = 0.0
    autocorrelation = 0.0
    if len(steps) >= 3:
        acs = [np.corrcoef(steps[:-1, k], steps[1:, k])[0, 1]
               for k in range(2) if np.std(steps[:, k]) > 1e-6]
        acs = [a for a in acs if np.isfinite(a)]
        autocorrelation = float(np.mean(acs)) if acs else 0.0

    if jitter >= DITHER_STEP_MIN_PX:
        pattern, is_dithered = 'dithered', True
    elif mean_mag < 1.0 and jitter < 1.0:
        pattern, is_dithered = 'aligned', False
    else:
        pattern, is_dithered = 'tracking_drift', False

    result = {
        'is_dithered': is_dithered,
        'pattern': pattern,
        'mean_magnitude': mean_mag,
        'unique_positions': unique_positions,
        'direction_spread_deg': direction_spread,
        'autocorrelation': autocorrelation,
        'step_px': jitter,
        'drift_px_per_frame': drift_rate,
    }

    if verbose:
        labels = {'dithered': 'Dithered (random offsets detected)',
                  'tracking_drift': 'Tracking drift (systematic trend)',
                  'aligned': 'Well-aligned (minimal offsets)'}
        safe_print("\n  Dither analysis:")
        safe_print(f"    Pattern: {labels.get(pattern, pattern)}")
        safe_print(f"    Mean offset: {mean_mag:.1f} px")
        safe_print(f"    Unique positions: {unique_positions}/{len(shifts)} frames")
        if direction_spread > 0:
            safe_print(f"    Direction spread: {direction_spread:.1f} deg")
        safe_print(f"    Autocorrelation: {autocorrelation:.2f}")

    return result


def _geometric_median_2d(points: np.ndarray, max_iters: int = 50,
                          tol: float = 1e-5) -> Tuple[float, float]:
    """Weiszfeld algorithm for the L1 geometric median of 2D shift vectors.

    More outlier-robust than the arithmetic mean; used to locate the "central"
    shift position when selecting an alignment-optimal reference frame.
    """
    if len(points) == 0:
        return 0.0, 0.0
    p = points.astype(np.float64)
    med = p.mean(axis=0)
    for _ in range(max_iters):
        dists = np.linalg.norm(p - med, axis=1)
        dists = np.maximum(dists, 1e-10)
        weights = 1.0 / dists
        new_med = (weights[:, None] * p).sum(axis=0) / weights.sum()
        if np.linalg.norm(new_med - med) < tol:
            break
        med = new_med
    return float(med[0]), float(med[1])


def select_reference_frame(
    final: List[FrameInfo],
    final_indices: List[int],
    mem_lum: np.ndarray,
    H: int,
    W: int,
    centrality_weight: float = None,
    n_workers: int = None,
    cached_lums: Optional[List[Optional[np.ndarray]]] = None,
    cancel_event=None,
) -> Tuple[FrameInfo, int, List[Tuple[float, float]]]:
    """Choose reference frame by blending quality score with alignment centrality.

    A purely quality-ranked reference may sit at the edge of the shift
    distribution, forcing all other frames to be shifted further (accumulating
    interpolation error).  This function does a cheap pyramid-only registration
    pass, finds the geometric median of all shifts, and re-scores each frame as:

        combined = quality_norm * (1 - w) + centrality_norm * w

    where w = centrality_weight (default Config.ALIGNMENT_CENTRALITY_WEIGHT).

    Returns:
        best_frame       – FrameInfo of the chosen reference.
        best_lights_idx  – index into the *lights* list (not final).
        pyramid_shifts   – cheap shifts computed during this pass (recycled by
                           the outlier filter so the pyramid pass runs only once).
    """
    from src.models import Config
    check_cancel(cancel_event, "cancelled during reference selection")
    if centrality_weight is None:
        centrality_weight = Config.ALIGNMENT_CENTRALITY_WEIGHT
    if n_workers is None:
        # Uncapped (was hard-limited to Config.REF_PYRAMID_WORKERS=4) — same
        # class of bug as the old Phase-1 8-worker cap: this pass is threaded
        # (ThreadPoolExecutor, GIL-releasing FFT/scipy ops), so it scales with
        # real cores. On a real 233-frame/16-core run this pass was consuming
        # an unaccounted ~3min inside the Registration phase at only 4 workers.
        n_workers = min(os.cpu_count() or 4, len(final))

    def _get_lum(orig_idx: int) -> np.ndarray:
        if cached_lums is not None and orig_idx < len(cached_lums) and cached_lums[orig_idx] is not None:
            return np.asarray(cached_lums[orig_idx], dtype=np.float32)
        # a view, not a copy: only its 2x downsample is read (pyramid levels >= 1)
        return np.asarray(mem_lum[orig_idx], dtype=np.float32)

    # Tentative reference: highest quality frame (for consistent pyramid base)
    tentative_best = max(final, key=lambda f: f.metrics.get('score', 0.0))
    tentative_idx_in_lights = None
    # We need the lights-list index; final_indices maps final[j] → lights[orig_idx]
    tentative_j = final.index(tentative_best)
    tentative_idx_in_lights = final_indices[tentative_j]
    ref_lum = _get_lum(tentative_idx_in_lights)

    # Precompute the (fixed) reference pyramid + per-level FFTs ONCE — every
    # frame registers against this same reference, so this removes N-1 redundant
    # reference-pyramid builds and reference FFTs.
    ref_prepared = prepare_ref_pyramid(ref_lum)

    # Run cheap pyramid registration in parallel
    pyramid_shifts: List[Tuple[float, float]] = [(0.0, 0.0)] * len(final)

    def _pyramid_one(j: int, orig_idx: int) -> Tuple[int, float, float]:
        check_cancel(cancel_event, "cancelled during reference selection")
        if orig_idx == tentative_idx_in_lights:
            return j, 0.0, 0.0
        lum = _get_lum(orig_idx)
        try:
            sy, sx = calculate_shift_pyramid_pref(ref_prepared, lum)
            if np.isfinite(sy) and np.isfinite(sx):
                return j, float(sy), float(sx)
        except RunCancelled:
            raise
        except Exception:
            _log.debug("_pyramid_one: ignored error", exc_info=True)
        return j, 0.0, 0.0

    safe_print(f"  Pyramid pass for reference selection ({len(final)} frames, {n_workers} workers)...")
    _t_pyramid = time.time()
    from src.ui_events import get_ui_events as _get_wv
    _wv = _get_wv()
    _wv_done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futs = {executor.submit(_pyramid_one, j, orig_idx): j
                for j, orig_idx in enumerate(final_indices)}
        for fut in progress_bar(as_completed(futs), total=len(final),
                                desc="  Ref-select", unit="frame",
                                disable=progress_disabled()):
            check_cancel(cancel_event, "cancelled during reference selection")
            j, sy, sx = fut.result()
            pyramid_shifts[j] = (sy, sx)
            _wv_done += 1
            _wv.progress('Reference selection (pyramid pass)', _wv_done, len(final))
    from src.utils import format_time as _format_time
    safe_print(f"    Pyramid pass: {_format_time(time.time() - _t_pyramid)} "
               f"({len(final) / max(time.time() - _t_pyramid, 1e-9):.1f} frame/s)")

    # Geometric median of shift cloud
    shift_arr = np.array(pyramid_shifts, dtype=np.float64)  # (N, 2)
    med_sy, med_sx = _geometric_median_2d(shift_arr)

    # Centrality score: inversely proportional to distance from geometric median
    dists = np.sqrt((shift_arr[:, 0] - med_sy) ** 2 +
                    (shift_arr[:, 1] - med_sx) ** 2)
    max_dist = dists.max()
    if max_dist < 1e-6:
        centrality = np.ones(len(final))
    else:
        centrality = 1.0 - dists / max_dist  # 1 = at median, 0 = furthest away

    # Quality scores (normalised)
    q_scores = np.array([f.metrics.get('score', 1.0) for f in final], dtype=np.float64)
    q_max = q_scores.max()
    q_norm = q_scores / max(q_max, 1e-9)

    combined = q_norm * (1.0 - centrality_weight) + centrality * centrality_weight
    best_j = int(np.argmax(combined))
    best_frame = final[best_j]
    best_lights_idx = final_indices[best_j]

    safe_print(
        f"  Reference selection: {os.path.basename(best_frame.path)} "
        f"(quality={q_norm[best_j]:.3f}, centrality={centrality[best_j]:.3f}, "
        f"combined={combined[best_j]:.3f})"
    )
    if best_frame is not tentative_best:
        safe_print(
            f"    (Alignment-centrality promoted over pure-quality choice "
            f"{os.path.basename(tentative_best.path)})"
        )

    return best_frame, best_lights_idx, pyramid_shifts


def _filter_shift_outliers(
    final: List[FrameInfo],
    final_indices: List[int],
    pyramid_shifts: List[Tuple[float, float]],
    sigma: float = None,
) -> np.ndarray:
    """Flag frames whose pyramid shift lies >sigma*MAD from the session median.

    Returns a boolean array (len = len(final)) where True = frame is an outlier
    that should be skipped in the expensive full registration pass.  Outliers
    are caused by large mount slippage, guiding failures, or meridian flips
    that score fine on per-frame quality metrics.
    """
    from src.models import Config
    if sigma is None:
        sigma = Config.SHIFT_OUTLIER_SIGMA

    shifts_arr = np.array(pyramid_shifts, dtype=np.float64)
    magnitudes = np.sqrt(shifts_arr[:, 0] ** 2 + shifts_arr[:, 1] ** 2)

    med = float(np.median(magnitudes))
    mad = float(np.median(np.abs(magnitudes - med)))
    threshold = med + sigma * max(1.4826 * mad, 1.0)  # floor of 1px avoids zero-threshold

    outlier_mask = magnitudes > threshold
    n_out = int(outlier_mask.sum())
    if n_out > 0:
        safe_print(
            f"  Shift outlier filter: {n_out}/{len(final)} frames exceed "
            f"{sigma:.1f}σ threshold ({threshold:.1f} px); "
            f"skipping expensive registration for these frames"
        )
        for j, is_out in enumerate(outlier_mask):
            if is_out:
                _log.debug(
                    "  Outlier frame: %s (shift=%.1f px)",
                    os.path.basename(final[j].path), magnitudes[j]
                )
    return outlier_mask


def _residual_warp(lum: np.ndarray, shift, transform) -> np.ndarray:
    """``lum`` warped into aligned space for the residual check: scipy's order-1
    ``shift`` (float32 out) or ``affine_transform`` of the float64 copy (float64 out),
    mode='constant'. The native ports (``ndimage_shift_order1`` /
    ``ndimage_affine_order1``) are bit-identical to those calls -- same coordinate
    arithmetic, edge mirroring and summation order as scipy 1.17's ni_interpolation.c --
    ~4x faster, and read the float32 frame without the 50 MB float64 copy."""
    M = None if transform is None else transform.params[:2, :2]
    offset = None if M is None else -(M @ np.array([shift[0], shift[1]]))
    if (_native is not None and hasattr(_native, 'ndimage_affine_order1')
            and isinstance(lum, np.ndarray) and lum.dtype == np.float32 and lum.ndim == 2):
        try:
            if M is None:
                return _native.ndimage_shift_order1(lum, (float(shift[0]), float(shift[1])))
            return _native.ndimage_affine_order1(lum, np.ascontiguousarray(M, np.float64),
                                                 np.ascontiguousarray(offset, np.float64))
        except Exception:
            _log.debug("_residual_warp: ignored error", exc_info=True)
    if M is None:
        return ndimage.shift(lum, shift=shift, order=1, mode='constant', cval=0.0)
    return ndimage.affine_transform(lum.astype(np.float64), M, offset=offset,
                                    order=1, mode='constant', cval=0.0)


def _stars_to_aligned(yx: np.ndarray, shift, transform) -> Optional[np.ndarray]:
    """Frame-grid star positions (N, 2) in (y, x) mapped into aligned space: the inverse of
    the warp ``_residual_warp`` applies, ``output[o] = lum[M @ (o - shift)]``, so a star at
    ``i`` lands at ``o = M^-1 @ i + shift``. None for a singular transform."""
    s = np.array([shift[0], shift[1]], dtype=np.float64)
    if transform is None:
        return yx + s
    M = transform.params[:2, :2]
    if abs(np.linalg.det(M)) < 1e-9:
        return None
    return np.linalg.solve(M, yx.T).T + s


def _match_frame_stars(
    lum: np.ndarray,
    shift: Tuple[float, float],
    transform,
    ref_tree,
    ref_xy: np.ndarray,
    noise_val: float,
    frame_stars=None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The frame's stars in aligned space, KDTree-matched to the reference catalog.

    The stars are the frame's own Phase 1 detections (``frame_stars``, else detected on
    ``lum``), mapped through the frame's shift/transform (``_stars_to_aligned``) and kept
    where they land inside the frame. Warping the whole frame and detecting again (the
    old way, still the fallback for a singular transform) gave the same positions to
    within the interpolation's centroid shift, at a full-resolution warp and detection
    per frame: 83% of registration (16 s) on a rotating 344-frame session whose sampled
    check escalated to every frame.

    Shared by ``score_registration_residuals`` (RMS check) and
    ``fit_displacement_field`` (elastic registration).

    Returns (ref_xy_matched, frame_xy_matched) -- both (N, 2) arrays of matched
    star pairs in (x, y) order -- or None if fewer than 3 stars matched.
    """
    stars = registration_stars(lum, noise_val, frame_stars)
    if stars is None or len(stars) < 3:
        return None
    yx = np.array([(float(t['ycentroid']), float(t['xcentroid'])) for t in stars], dtype=np.float64)
    aligned = _stars_to_aligned(yx, shift, transform)
    if aligned is None:
        stars = registration_stars(_residual_warp(lum, shift, transform), noise_val)
        if stars is None or len(stars) < 3:
            return None
        frame_xy = np.array([(float(t['xcentroid']), float(t['ycentroid'])) for t in stars],
                            dtype=np.float64)
    else:
        h, w = lum.shape[:2]
        inside = ((aligned[:, 0] >= 0) & (aligned[:, 0] <= h - 1)
                  & (aligned[:, 1] >= 0) & (aligned[:, 1] <= w - 1))
        frame_xy = aligned[inside][:, ::-1]
        if len(frame_xy) < 3:
            return None
    dists, idx = ref_tree.query(frame_xy, k=1, distance_upper_bound=10.0)
    valid = np.isfinite(dists) & (dists < 10.0)
    if valid.sum() < 3:
        return None
    return ref_xy[idx[valid]], frame_xy[valid]


def score_registration_residuals(
    final: List[FrameInfo],
    shifts: List[Tuple[float, float]],
    transforms,
    ref_lum: np.ndarray,
    ref_stars,
    mem_lum: np.ndarray,
    final_indices: List[int],
    best_lights_idx: int,
    max_residual_px: float = None,
    cached_lums: Optional[List[Optional[np.ndarray]]] = None,
    return_correspondences: bool = False,
    force_full_check: bool = False,
    checked_out: Optional[set] = None,
    cancel_event=None,
) -> Tuple[List[float], List[bool], Optional[List[Optional[Tuple[np.ndarray, np.ndarray]]]]]:
    """Post-registration centroid residual check.

    After registration, re-detects stars in each registered luminance frame
    and matches them to the reference star catalog.  Frames whose RMS centroid
    displacement exceeds ``max_residual_px`` are flagged as misaligned.

    Args:
        return_correspondences: also return the per-frame matched (ref_xy,
            frame_xy) star pairs (needed by elastic registration's field fit).
        force_full_check: check every frame instead of the risky/random sample
            used for >25 frames (elastic registration needs a field for every
            frame, not just the sampled RMS-check subset).

    Returns:
        residuals       – per-frame RMS centroid displacement in pixels.
        passed          – per-frame bool (True = within tolerance).
        correspondences – per-frame (ref_xy, frame_xy) matched pairs, or None
                          for frames with no match / when not requested.
    """
    from src.models import Config

    if max_residual_px is None:
        max_residual_px = Config.REG_RESIDUAL_MAX_PX

    residuals: List[float] = [0.0] * len(final)
    passed: List[bool] = [True] * len(final)
    correspondences: Optional[List[Optional[Tuple[np.ndarray, np.ndarray]]]] = (
        [None] * len(final) if return_correspondences else None
    )

    if ref_stars is None or len(ref_stars) == 0:
        return residuals, passed, correspondences

    try:
        ref_xy = np.array(
            [(float(s['xcentroid']), float(s['ycentroid'])) for s in ref_stars],
            dtype=np.float64
        )
    except Exception:
        return residuals, passed, correspondences

    from scipy.spatial import cKDTree
    ref_tree = cKDTree(ref_xy)

    def _check_one(j: int, f: FrameInfo, orig_idx: int) -> Tuple[int, float, bool, Optional[Tuple[np.ndarray, np.ndarray]]]:
        check_cancel(cancel_event, "cancelled during registration residual checks")
        if orig_idx == best_lights_idx:
            return j, 0.0, True, None
        try:
            if cached_lums is not None and orig_idx < len(cached_lums) and cached_lums[orig_idx] is not None:
                lum = np.asarray(cached_lums[orig_idx], dtype=np.float32)
            else:
                lum = np.array(mem_lum[orig_idx], dtype=np.float32)
            noise_val = float(f.metrics.get('noise', 1.0)) if f.metrics else 1.0
            match = _match_frame_stars(lum, shifts[j], transforms[j], ref_tree,
                                       ref_xy, noise_val,
                                       f.metrics.get('_star_sources') if f.metrics else None)
            if match is None:
                return j, 0.0, True, None
            matched_ref_xy, matched_frame_xy = match
            dists = np.hypot(matched_ref_xy[:, 0] - matched_frame_xy[:, 0],
                             matched_ref_xy[:, 1] - matched_frame_xy[:, 1])
            rms = float(np.sqrt(np.mean(dists ** 2)))
            return j, rms, rms <= max_residual_px, match
        except RunCancelled:
            raise
        except Exception as exc:
            _log.debug("Residual check failed for frame %s: %s",
                       os.path.basename(f.path), exc)
            return j, 0.0, True, None

    # Sampled check: each frame costs a full-res warp + star detection, and
    # on a healthy run every frame passes. Check the riskiest frames (largest
    # shifts) plus a deterministic ~20% spread of the rest; escalate to the
    # full set only if anything in the sample fails, so the safety net is
    # only paid for when registration actually went wrong.
    n_frames = len(final)
    if n_frames > 25 and not force_full_check:
        mags = [float(np.hypot(s[0], s[1])) if s is not None else 0.0
                for s in shifts]
        order = np.argsort(mags)[::-1]
        n_risky = max(5, n_frames // 10)
        check = set(int(i) for i in order[:n_risky])
        rng = np.random.default_rng(0)
        n_extra = max(10, n_frames // 5) - len(check)
        rest = [j for j in range(n_frames) if j not in check]
        if n_extra > 0 and rest:
            check.update(int(i) for i in
                         rng.choice(rest, size=min(n_extra, len(rest)),
                                    replace=False))
    else:
        check = set(range(n_frames))

    def _run_checks(indices: List[int], label: str) -> None:
        from src.ui_events import get_ui_events as _get_wv
        _wv = _get_wv()
        _done = 0
        n_workers = min(os.cpu_count() or 4, max(len(indices), 1))
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futs = {executor.submit(_check_one, j, final[j], final_indices[j]): j
                    for j in indices}
            for fut in progress_bar(as_completed(futs), total=len(indices),
                                    desc=label, unit="frame",
                                    disable=progress_disabled()):
                check_cancel(cancel_event, "cancelled during registration residual checks")
                j, rms, ok, match = fut.result()
                if checked_out is not None:
                    checked_out.add(j)
                residuals[j] = rms
                passed[j] = ok
                if correspondences is not None:
                    correspondences[j] = match
                _done += 1
                _wv.progress('Residual check', _done, len(indices))

    _run_checks(sorted(check), "  Residual check")
    if len(check) < n_frames and any(not passed[j] for j in check):
        remaining = [j for j in range(n_frames) if j not in check]
        safe_print(f"  Residual check: failures in the {len(check)}-frame sample "
                   f"— checking all {len(remaining)} remaining frames")
        _run_checks(remaining, "  Residual check (full)")

    n_failed = sum(1 for p in passed if not p)
    if n_failed > 0:
        safe_print(
            f"  Post-registration residual check: {n_failed}/{len(final)} frames "
            f"exceeded {max_residual_px:.1f} px RMS threshold"
        )

    return residuals, passed, correspondences


def _patch_grid_geometry(H: int, W: int, grid_size: int = None) -> Tuple[int, int, int, int]:
    """Patch height/width and grid dims for a (H, W) frame — shared by the
    Phase-1 scorer and the Phase-2 map builder so their grids always agree."""
    from src.models import Config
    if grid_size is None:
        grid_size = Config.PATCH_GRID_SIZE
    min_patch = Config.PATCH_MIN_SIZE
    # Enforce minimum patch size; fall back to 1x1 grid if image is tiny
    ph = max(H // grid_size, min_patch)
    pw = max(W // grid_size, min_patch)
    ny = max(H // ph, 1)
    nx = max(W // pw, 1)
    return ph, pw, ny, nx


def compute_patch_scores(lum: np.ndarray, grid_size: int = None) -> np.ndarray:
    """Per-patch Brenner sharpness on a coarse (ny, nx) grid, unnormalised.

    Cheap enough to run in Phase 1 while the frame is already in worker
    memory (one diff pass over the luminance); the tiny grid is stored in
    the frame metrics ('_patch_scores') so Phase 2 does not have to re-read
    and re-warp the full-resolution frame just to score it.
    """
    H, W = lum.shape[:2]
    ph, pw, ny, nx = _patch_grid_geometry(H, W, grid_size)
    if (HAS_NATIVE and hasattr(_native, 'patch_brenner_scores') and isinstance(lum, np.ndarray)
            and lum.ndim == 2 and lum.dtype == np.float32):
        try:
            # same patches and sums, read from the float32 frame without a float64 copy
            # (69 ms per frame under Phase 1's load); equal up to summation order
            return _native.patch_brenner_scores(np.ascontiguousarray(lum), ph, pw, ny, nx)
        except Exception:
            _log.debug("compute_patch_scores: ignored error", exc_info=True)
    patch_scores = np.zeros((ny, nx), dtype=np.float32)
    lum_f = lum.astype(np.float64)
    for iy in range(ny):
        for ix in range(nx):
            y0, y1 = iy * ph, min((iy + 1) * ph, H)
            x0, x1 = ix * pw, min((ix + 1) * pw, W)
            patch = lum_f[y0:y1, x0:x1]
            if patch.size < 4:
                continue
            diff = patch[:, 2:] - patch[:, :-2]
            patch_scores[iy, ix] = float(np.mean(diff * diff))
    return patch_scores


def fit_displacement_field(ref_xy: np.ndarray, frame_xy: np.ndarray,
                           H: int, W: int) -> Optional[np.ndarray]:
    """Fit a smooth (Gc, Gc, 2) local displacement field (dy, dx) from sparse
    matched-star correspondences.

    Reuses DBE's Gaussian-weighted local-linear regression + Tukey-biweight
    IRLS kernel (``src.background``'s ``_dbe_fit_surface_numpy`` / the native
    Rust ``dbe_fit_surface``), repurposed for two scalar channels (row/col
    residual) instead of brightness. Calls the low-level kernel directly
    rather than the ``_fit_background_surface`` wrapper: that wrapper forces a
    full-resolution ``zoom`` output (this field stays coarse, sampled on
    demand — same rationale as the ``quality_maps`` grids) and falls back to
    an unbounded polynomial extrapolation below 6 samples, which is exactly
    wrong for a displacement correction (an unbounded low-sample extrapolation
    on a background *brightness* surface is a subtle blemish; on a pixel
    *displacement* it can misregister the whole frame). ``ref_xy``/``frame_xy``
    are (x, y) matched star pairs in the same aligned (reference) coordinate
    space as returned by ``_match_frame_stars``.

    Returns None below ``Config.LOCAL_WARP_MIN_STARS`` matches — caller must
    fall back to the frame's existing unmodified affine/translation warp.
    """
    n = len(ref_xy)
    if n < Config.LOCAL_WARP_MIN_STARS:
        return None

    from src.background import _dbe_fit_surface_numpy
    try:
        import astro_native as _dbe_native
        has_dbe_native = hasattr(_dbe_native, 'dbe_fit_surface')
    except Exception:
        _dbe_native = None
        has_dbe_native = False

    # coords[:,0] = row fraction (y/H), coords[:,1] = col fraction (x/W) --
    # matches _dbe_fit_surface_numpy's own convention (background.py:958-959).
    coords = np.column_stack([ref_xy[:, 1] / H, ref_xy[:, 0] / W])
    dy = ref_xy[:, 1] - frame_xy[:, 1]
    dx = ref_xy[:, 0] - frame_xy[:, 0]

    Gc = Config.LOCAL_WARP_GRID_SIZE
    sigma_px = Config.LOCAL_WARP_BANDWIDTH_FRAC * min(H, W)
    tukey_c = 4.685 * (Config.LOCAL_WARP_OUTLIER_SIGMA / 2.5)
    iters = Config.LOCAL_WARP_OUTLIER_ITERS

    def _fit(values: np.ndarray) -> np.ndarray:
        coarse = None
        if has_dbe_native:
            try:
                coarse, _ = _dbe_native.dbe_fit_surface(
                    np.ascontiguousarray(coords, dtype=np.float64),
                    np.ascontiguousarray(values, dtype=np.float64),
                    float(H), float(W), Gc, Gc, float(sigma_px),
                    float(tukey_c), int(iters))
            except Exception:
                coarse = None
        if coarse is None:
            coarse, _ = _dbe_fit_surface_numpy(
                coords, values, float(H), float(W), Gc, Gc, float(sigma_px),
                tukey_c=tukey_c, irls_iters=iters)
        return coarse

    field_y = _fit(dy)
    field_x = _fit(dx)
    field = np.stack([field_y, field_x], axis=-1).astype(np.float32)

    mag = np.hypot(field[..., 0], field[..., 1])
    clamp = Config.LOCAL_WARP_MAX_DISPLACEMENT_PX
    scale = np.minimum(1.0, clamp / np.maximum(mag, 1e-9))
    field *= scale[..., None]
    return field


def elastic_residual(ref_xy: np.ndarray, frame_xy: np.ndarray, H: int, W: int,
                     folds: int = 4) -> Optional[float]:
    """RMS star residual (px) a frame would have after its elastic displacement field,
    scored on stars the field was not fit to: the matched pairs are split into ``folds``
    interleaved groups, the field is fit on the others and sampled at each group's
    reference positions. In-sample the field would partly fit the centroid noise and
    flatter the frame. None when a fit would have too few stars (the frame then keeps its
    rigid residual). Same coordinates and pairs as ``fit_displacement_field``."""
    n = len(ref_xy)
    if n < folds or n - (n + folds - 1) // folds < Config.LOCAL_WARP_MIN_STARS:
        return None
    ref_xy = np.asarray(ref_xy, np.float64)
    frame_xy = np.asarray(frame_xy, np.float64)
    group = np.arange(n) % folds
    sq = np.empty(n, np.float64)
    for g in range(folds):
        test = group == g
        field = fit_displacement_field(ref_xy[~test], frame_xy[~test], H, W)
        if field is None:
            return None
        fy, fx = sample_displacement_field(field, H, W, ref_xy[test, 1], ref_xy[test, 0])
        ry = ref_xy[test, 1] - frame_xy[test, 1] - fy
        rx = ref_xy[test, 0] - frame_xy[test, 0] - fx
        sq[test] = ry * ry + rx * rx
    return float(np.sqrt(np.mean(sq)))


# Elastic registration on its own (no --elastic-registration / --no-elastic-registration):
# used when the residual-check sample shows that a local displacement field would move the
# stars closer, scored on stars each field was not fit to (``elastic_residual``). It costs a
# star match on every frame and the full-field extension, so it must pay for itself.
ELASTIC_AUTO_MIN_FRAMES = 5       # sampled frames with a held-out score needed to decide
ELASTIC_AUTO_MAX_RATIO = 0.85     # median held-out residual / median rigid residual
ELASTIC_AUTO_MIN_GAIN_PX = 0.10   # and at least this much closer (px RMS)


def elastic_would_help(residuals, correspondences, H: int, W: int):
    """``(use, summary)``: would per-frame displacement fields align the stars better than
    the rigid/affine registration alone? Compares each sampled frame's rigid RMS residual
    with its held-out elastic residual; ``use`` is None when too few frames could be scored."""
    rigid, elastic = [], []
    for j, corr in enumerate(correspondences or []):
        if corr is None or not np.isfinite(residuals[j]) or residuals[j] <= 0:
            continue
        el = elastic_residual(corr[0], corr[1], H, W)
        if el is None:
            continue
        rigid.append(float(residuals[j]))
        elastic.append(el)
    if len(rigid) < ELASTIC_AUTO_MIN_FRAMES:
        return None, f"{len(rigid)} frames with enough matched stars to judge"
    r, e = float(np.median(rigid)), float(np.median(elastic))
    use = e <= ELASTIC_AUTO_MAX_RATIO * r and r - e >= ELASTIC_AUTO_MIN_GAIN_PX
    return use, (f"star residual {r:.2f} px RMS rigid, {e:.2f} px after a local field "
                 f"(held-out stars, {len(rigid)} frames)")


def sample_displacement_field(field: np.ndarray, H: int, W: int,
                              y: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample a coarse (Gc, Gc, 2) displacement field at full-res
    reference-space coordinates ``(y, x)`` (may be a dense meshgrid or
    fractional drizzle-space coordinates). Returns (dy, dx) matching the
    input arrays' shape."""
    Gc = field.shape[0]
    gi = np.clip(np.asarray(y, dtype=np.float64) / max(H - 1, 1) * (Gc - 1), 0, Gc - 1)
    gj = np.clip(np.asarray(x, dtype=np.float64) / max(W - 1, 1) * (Gc - 1), 0, Gc - 1)
    dy = ndimage.map_coordinates(field[..., 0], [gi, gj], order=1, mode='nearest')
    dx = ndimage.map_coordinates(field[..., 1], [gi, gj], order=1, mode='nearest')
    return dy, dx


_REG_STEP_LABELS = {
    'ref_star_detect': 'Reference star (re-)detection',
    'shift_calculation': 'Shift calculation (phase-corr/RANSAC, all frames)',
    'residual_check': 'Post-registration residual check',
    'patch_quality_maps': 'Patch quality maps (--patch-registration)',
    'displacement_fields': 'Local displacement fields (--elastic-registration)',
}


def _print_registration_breakdown(timings: Dict[str, float]) -> None:
    """Print which Registration sub-step dominates. Unlike Phase 1, the main
    'shift_calculation' step is itself thread-parallel across frames, so these
    numbers are wall-clock for each sub-step directly — no worker-count math
    needed to interpret them."""
    total = sum(timings.values())
    if total <= 0:
        return
    from src.utils import format_time
    safe_print("\n  Registration breakdown (wall-clock per sub-step):")
    for key, label in _REG_STEP_LABELS.items():
        t = timings.get(key, 0.0)
        if t <= 0.01 and key not in ('ref_star_detect', 'shift_calculation'):
            continue  # skip unused optional steps (patch/optical-flow off)
        safe_print(f"    {label:<50} {format_time(t):>8}  ({t / total * 100:4.1f}%)")


def _relative_residual_gate(residuals, max_residual_px: float, n_failed: int):
    """(threshold_px, median_px) when the absolute residual gate is not
    discriminating for this session, else None.

    "Not discriminating" = it fails more than half of >= 10 frames while the
    session's *median* residual is itself within ``REG_RESIDUAL_MAX_PX_CAP``:
    every frame carrying the same modest residual means the threshold is
    mis-set, not that every frame is bad. The replacement is the session's own
    median + 4 robust sigma, never above the cap and never below the absolute
    gate. A session whose median exceeds the cap really is misregistered and
    gets None (keeps the strict result).
    """
    n = len(residuals)
    if n < 10 or n_failed <= 0.5 * n:
        return None
    fin = np.array([r for r in residuals if np.isfinite(r)], dtype=np.float64)
    if fin.size < n // 2:
        return None
    med = float(np.median(fin))
    mad = 1.4826 * float(np.median(np.abs(fin - med)))
    thr = min(Config.REG_RESIDUAL_MAX_PX_CAP,
              max(max_residual_px, med + 4.0 * max(mad, 0.1 * med, 0.05)))
    if med > Config.REG_RESIDUAL_MAX_PX_CAP or thr <= max_residual_px:
        return None
    return thr, med


# Sources at the same sensor pixel in most frames are the sensor's, not the sky's: hot and
# warm pixels a session without darks still carries. Measured on a DWARF 3 Rosette (three
# sessions, no darks): ~125 of ~390 sources per frame sat within a pixel of the reference's,
# the star match locked onto them and returned a shift of ~0 for 157 of 651 frames, which
# the residual gate then rejected. Recurrence is measured per session folder: one sample over
# the whole run is mostly the largest session, and a warm pixel detected in a third of its
# frames (common at 15 s) stayed in. The 60 s sessions of that run share ~140 such positions
# 5 days apart at 0.1 px spread -- sensor positions, not stars.
FIXED_PATTERN_SAMPLE = 40       # frames sampled (evenly over each session) to find them
FIXED_PATTERN_MIN_FRAMES = 10   # fewer catalogues in a session: pooled with the other small ones
FIXED_PATTERN_TOL_PX = 0.75     # same sensor position: centroids this close
FIXED_PATTERN_RECUR = 0.3       # ... in this share of the session's other sampled frames
FIXED_PATTERN_MAX_SHARE = 0.5   # more of a frame's sources than this recur: the field did
                                # not move (a guided, undithered session) -- leave it alone


def _catalog_xy(cat) -> np.ndarray:
    return np.column_stack([np.asarray(cat['xcentroid'], np.float64),
                            np.asarray(cat['ycentroid'], np.float64)])


def _session_key(path: str) -> str:
    return os.path.dirname(str(path).split('::')[0])


def _recurring_in(xys: List[np.ndarray]) -> Optional[np.ndarray]:
    """Positions recurring in ``FIXED_PATTERN_RECUR`` of the other sampled frames of one
    session (every sample's copy), or None when the session's field did not move."""
    from scipy.spatial import cKDTree
    idx = np.unique(np.linspace(0, len(xys) - 1, min(len(xys), FIXED_PATTERN_SAMPLE)).astype(int))
    xys = [xys[i] for i in idx]
    trees = [cKDTree(xy) for xy in xys]
    n = len(xys)
    need = FIXED_PATTERN_RECUR * (n - 1)
    fixed, shares = [], []
    for k, xy in enumerate(xys):
        hits = np.zeros(len(xy), dtype=np.int32)
        for m, t in enumerate(trees):
            if m != k:
                d, _ = t.query(xy, distance_upper_bound=FIXED_PATTERN_TOL_PX)
                hits += np.isfinite(d)
        is_fixed = hits >= need
        shares.append(float(is_fixed.mean()))
        fixed.append(xy[is_fixed])
    if float(np.median(shares)) > FIXED_PATTERN_MAX_SHARE:
        return None
    return np.concatenate(fixed)


def fixed_pattern_sources(final: List[FrameInfo]) -> Optional[np.ndarray]:
    """(N, 2) x/y sensor positions where a source recurs from frame to frame, or None.

    From the Phase 1 catalogues (``metrics['_star_sources']``), per session folder (folders
    with fewer than ``FIXED_PATTERN_MIN_FRAMES`` catalogues pooled), up to
    ``FIXED_PATTERN_SAMPLE`` frames each: a source is fixed when another source lies within
    ``FIXED_PATTERN_TOL_PX`` of it in at least ``FIXED_PATTERN_RECUR`` of the session's other
    sampled frames. Stars move between frames (drift, dither); the sensor's own sources do
    not. A session whose recurring sources are most of a typical frame's catalogue is left
    out: its stars did not move either, and there is nothing to tell apart. None when fewer
    than 10 frames have a catalogue or fewer than 3 positions recur."""
    from scipy.spatial import cKDTree
    groups: Dict[str, List[np.ndarray]] = {}
    for f in final:
        cat = f.metrics.get('_star_sources') if f.metrics else None
        if cat is not None and len(cat) > 0:
            groups.setdefault(_session_key(f.path), []).append(_catalog_xy(cat))
    if sum(len(g) for g in groups.values()) < 10:
        return None
    sessions = [g for g in groups.values() if len(g) >= FIXED_PATTERN_MIN_FRAMES]
    small = [xy for g in groups.values() if len(g) < FIXED_PATTERN_MIN_FRAMES for xy in g]
    if len(small) >= FIXED_PATTERN_MIN_FRAMES or not sessions:
        sessions.append(small)
    found = [r for r in (_recurring_in(g) for g in sessions) if r is not None and len(r)]
    if not found:
        return None
    pts = np.concatenate(found)
    # one position per source: greedy merge of the repeats from every sampled frame
    tree = cKDTree(pts)
    taken = np.zeros(len(pts), dtype=bool)
    out = []
    for i in range(len(pts)):
        if taken[i]:
            continue
        grp = tree.query_ball_point(pts[i], FIXED_PATTERN_TOL_PX)
        taken[grp] = True
        out.append(pts[grp].mean(axis=0))
    out = np.asarray(out)
    return out if len(out) >= 3 else None


def drop_fixed_pattern_sources(final: List[FrameInfo], fixed: np.ndarray) -> int:
    """Remove the *fixed* positions from every frame's ``metrics['_star_sources']`` (in
    place); returns the number of sources removed."""
    from scipy.spatial import cKDTree
    tree = cKDTree(fixed)
    removed = 0
    for f in final:
        cat = f.metrics.get('_star_sources') if f.metrics else None
        if cat is None or len(cat) == 0:
            continue
        d, _ = tree.query(_catalog_xy(cat), distance_upper_bound=2.0 * FIXED_PATTERN_TOL_PX)
        keep = ~np.isfinite(d)
        if not keep.all():
            removed += int((~keep).sum())
            f.metrics['_star_sources'] = cat[keep]
    return removed


def run_registration_phase(
    final: List[FrameInfo],
    final_indices: List[int],
    best: FrameInfo,
    best_idx: int,
    ref_lum: np.ndarray,
    mem_lum: np.ndarray,
    cached_lums: List[Optional[np.ndarray]],
    H: int,
    W: int,
    args: argparse.Namespace,
    stats: ProcessingStats,
    pyramid_shifts: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[List[Tuple[float, float]], List[Optional[Any]], Dict[str, Any]]:
    """Compute per-frame registration shifts/transforms for all accepted frames.

    When ``pyramid_shifts`` is supplied (from select_reference_frame), the
    shift-outlier filter is applied before the expensive full-registration pass,
    saving time on frames with catastrophic guiding failures.
    """
    _reg_timings: Dict[str, float] = {}
    _t = time.time()
    _cancel_event = getattr(args, '_cancel_event', None)
    check_cancel(_cancel_event, "cancelled during registration")

    if not getattr(args, 'no_registration', False):
        try:
            _fixed = fixed_pattern_sources(final)
            if _fixed is not None:
                _n = drop_fixed_pattern_sources(final, _fixed)
                safe_print(f"  Fixed-pattern sources: {len(_fixed)} positions recur at the "
                           f"same sensor pixel from frame to frame (hot pixels a dark did not take "
                           f"out); {_n} detections left out of star matching")
        except Exception as e:      # a catalogue of an unexpected form: match as before
            _log.debug("fixed-pattern source check failed: %s", e)

    ref_stars = best.metrics.get('_star_sources')
    if ref_stars is not None and len(ref_stars) == 0:
        ref_stars = None  # treat empty array same as absent
    if not getattr(args, 'no_affine', False) and (
            ref_stars is None or len(ref_stars) < Config.REG_MIN_STARS):
        _n_before = 0 if ref_stars is None else len(ref_stars)
        _rescued = registration_stars(
            ref_lum, float(best.metrics.get('noise', 1.0)) if best.metrics else 1.0, ref_stars)
        if _rescued is not None and len(_rescued) > _n_before:
            safe_print(f"  Thin reference star catalog ({_n_before}); re-detected "
                       f"{len(_rescued)} stars at a lower threshold for registration")
            ref_stars = _rescued
            best.metrics['_star_sources'] = ref_stars

    # If star sources are missing (lost from checkpoint JSON serialisation, or
    # detection unavailable in Phase 1), attempt re-detection now using the
    # reference luminance already in memory.  Try in order: detect_stars_auto
    # (matched-filter, the only backend), then a pure local-maxima fallback
    # (scipy only, no dependency at all).
    if ref_stars is None and HAS_SKIMAGE_TRANSFORM and not getattr(args, 'no_affine', False):
        noise_val = float(best.metrics.get('noise', 1.0)) if best.metrics else 1.0
        _redet_tried: list = []
        try:
            from src.quality import detect_stars_auto
            _redet_tried.append('detect_stars_auto')
            ref_stars = detect_stars_auto(ref_lum, noise_val)
            if ref_stars is not None and len(ref_stars) > 0:
                safe_print(f"  Re-detected {len(ref_stars)} stars")
            else:
                ref_stars = None
        except Exception as e:
            _log.debug("Star re-detection failed: %s", e)

        if ref_stars is None:
            try:
                # 3. Local-maxima fallback — pure scipy, always available
                from scipy.ndimage import maximum_filter

                from src.background import _gaussian_blur
                _redet_tried.append('local-maxima')
                smoothed = _gaussian_blur(ref_lum.astype(np.float64), 2.0)
                bg = float(np.median(smoothed))
                thresh = bg + 5.0 * max(noise_val, float(np.std(smoothed)) * 0.5)
                local_max = maximum_filter(smoothed, size=11)
                mask = (smoothed == local_max) & (smoothed > thresh)
                peak_ys, peak_xs = np.where(mask)
                peak_vals = smoothed[peak_ys, peak_xs]
                if len(peak_ys) > 0:
                    order = np.argsort(peak_vals)[::-1]
                    n_stars = min(len(order), 200)
                    dt = np.dtype([('xcentroid', np.float64), ('ycentroid', np.float64),
                                   ('flux', np.float64), ('peak', np.float64),
                                   ('roundness1', np.float64), ('roundness2', np.float64),
                                   ('sharpness', np.float64),
                                   ('a', np.float64), ('b', np.float64), ('theta', np.float64)])
                    ref_stars = np.zeros(n_stars, dtype=dt)
                    ref_stars['xcentroid'] = peak_xs[order[:n_stars]]
                    ref_stars['ycentroid'] = peak_ys[order[:n_stars]]
                    ref_stars['peak'] = peak_vals[order[:n_stars]]
                    ref_stars['flux'] = ref_stars['peak']
                    ref_stars['a'] = 2.0
                    ref_stars['b'] = 2.0
                    ref_stars['roundness1'] = 0.1
                    ref_stars['roundness2'] = 0.1
                    ref_stars['sharpness'] = 0.5
                    safe_print(f"  Re-detected {n_stars} stars via local-maxima fallback")
            except Exception as e:
                _log.debug("Local-maxima re-detection failed: %s", e)

        if ref_stars is not None and len(ref_stars) > 0:
            best.metrics['_star_sources'] = ref_stars
        else:
            tried_str = ', '.join(_redet_tried) if _redet_tried else 'none available'
            safe_print(f"  ⚠ No stars detected in reference frame (tried: {tried_str}) — "
                       f"affine (rotation) registration disabled, falling back to translation only")
            ref_stars = None

    elif ref_stars is None and HAS_SKIMAGE_TRANSFORM and not getattr(args, 'no_affine', False):
        safe_print("  ⚠ No stars detected in reference frame — affine (rotation) "
                   "registration disabled, falling back to translation only")

    _reg_timings['ref_star_detect'], _t = time.time() - _t, time.time()

    # Consensus reference frame: override the selected reference with the frame
    # whose pyramid shift is closest to the session median (most central frame).
    if (getattr(args, 'consensus_ref', False)
            and pyramid_shifts is not None
            and len(final) >= 10):
        try:
            # The middle of the session *in time*: on an alt-az mount field rotation and
            # drift both grow with time, so the mid-session frame minimises the largest
            # rotation and offset to every other frame -- which is what sets the common
            # crop. The old rule (frame nearest the median *pyramid* shift) broke under
            # rotation: translation-only shifts of frames rotated against the tentative
            # reference are meaningless, and when better-measured star peaks moved the
            # tentative reference to the session's end, the 'consensus' frame landed at an
            # extreme and the crop shrank 18% on a 532-frame Sculptor session. Best
            # quality within the middle 20% of the session.
            from src.moving_objects import frame_times_min
            t = frame_times_min(final)
            span = float(t.max() - t.min()) if len(t) else 0.0
            t_mid = float(np.median(t))
            near = np.flatnonzero(np.abs(t - t_mid) <= max(0.1 * span, 1e-9))
            if near.size == 0:
                near = np.array([int(np.argmin(np.abs(t - t_mid)))])
            q = np.array([float(final[k].metrics.get('score', 0.0) or 0.0) for k in near])
            best_j = int(near[int(np.argmax(q))])
            new_best_idx = final_indices[best_j]
            if new_best_idx != best_idx:
                best = final[best_j]
                best_idx = new_best_idx
                if cached_lums is not None and best_idx < len(cached_lums) and cached_lums[best_idx] is not None:
                    ref_lum = np.asarray(cached_lums[best_idx], dtype=np.float32)
                else:
                    ref_lum = np.array(mem_lum[best_idx], dtype=np.float32)
                # Swapping the reference frame without also swapping its star
                # catalog leaves ref_stars pointing at the OLD reference: every
                # frame then gets (correctly) affine-matched/warped against the
                # new ref_lum, but the residual check re-detects stars in that
                # correctly-warped frame and compares them against the old
                # reference's star positions -- adding the old-vs-new reference
                # offset as a constant spurious residual on every single frame.
                new_ref_stars = registration_stars(
                    ref_lum, float(best.metrics.get('noise', 1.0)),
                    best.metrics.get('_star_sources'))
                if new_ref_stars is not None and len(new_ref_stars) > 0:
                    ref_stars = new_ref_stars
                safe_print(f"  Consensus reference: {os.path.basename(best.path)} "
                           f"(best quality in the middle of the session)")
        except Exception as _ce:
            _log.debug("Consensus ref failed: %s", _ce)

    # Shift-space outlier pre-filter: skip expensive full registration for
    # frames whose pyramid shift is catastrophically far from the session median.
    outlier_mask = np.zeros(len(final), dtype=bool)
    if (pyramid_shifts is not None
            and not getattr(args, 'no_shift_outlier_filter', False)
            and len(pyramid_shifts) == len(final)):
        outlier_mask = _filter_shift_outliers(final, final_indices, pyramid_shifts)

    shifts = [None] * len(final)
    transforms = [None] * len(final)
    print(f"  Calculating shifts for {len(final)} frames...")

    # Pre-seed outlier frames with their pyramid shift so they still appear in
    # the output with a reasonable (if coarse) alignment rather than zero.
    for j in range(len(final)):
        if outlier_mask[j] and pyramid_shifts is not None:
            shifts[j] = pyramid_shifts[j]
            transforms[j] = None

    # Seed each frame's full registration with the pyramid shift already computed
    # during reference selection, so the coarse-to-fine pyramid runs once per
    # frame across the pipeline instead of twice.  The select_reference_frame
    # pyramid pass measured shifts relative to a *tentative* reference; re-baseline
    # them to the actually-chosen reference by subtracting the reference frame's
    # own pyramid shift (exact for the translation-only pyramid).
    seed_shifts: Optional[List[Tuple[float, float]]] = None
    if pyramid_shifts is not None and len(pyramid_shifts) == len(final):
        try:
            ref_j = final_indices.index(best_idx)
            ref_sy, ref_sx = pyramid_shifts[ref_j]
        except (ValueError, IndexError):
            ref_sy, ref_sx = 0.0, 0.0
        seed_shifts = [(sy - ref_sy, sx - ref_sx) for (sy, sx) in pyramid_shifts]

    gpu = get_gpu()

    _rescued: List[int] = []

    def _rescue_outlier(j, f, orig_idx):
        """Register a shift-outlier frame from its stars instead of giving up.

        The pyramid shift is translation-only, so on an alt-az mount the
        field rotation between the reference and a later frame makes it
        return garbage (a real Fireworks Galaxy session: rotation grew
        0.075 deg/frame, 34 of ~160 frames flagged at ~2300-2600 px while the
        true offsets were a few hundred px). Those frames then went into the
        stack at the wrong position. A blind rigid star-pattern match makes no
        assumption about rotation or offset and registered every one of them.
        Returns (shift, transform) when the fit passes the same sanity limits
        as the normal affine path, else None.
        """
        if not HAS_SKIMAGE_TRANSFORM or getattr(args, 'no_affine', False):
            return None
        try:
            lum = (cached_lums[orig_idx] if cached_lums[orig_idx] is not None
                   else np.array(mem_lum[orig_idx]))
            img_stars = registration_stars(
                lum, float(f.metrics.get('noise', 1.0)), f.metrics.get('_star_sources'))
            tf = credible_fit(None, ref_stars, img_stars, H, W)
            if tf is None:
                return None
            return (tf.params[1, 2], tf.params[0, 2]), tf
        except Exception as exc:
            _log.debug("Outlier rescue failed for %s: %s", f.path, exc)
            return None

    def _register_one(j, f, orig_idx):
        check_cancel(_cancel_event, "cancelled during registration")
        if outlier_mask[j]:
            rescued = _rescue_outlier(j, f, orig_idx)
            if rescued is not None:
                _rescued.append(j)
                return j, rescued[0], rescued[1]
            osy, osx = shifts[j] or (0.0, 0.0)
            if abs(osx) > Config.MAX_REALISTIC_SHIFT_FRAC * W or abs(osy) > Config.MAX_REALISTIC_SHIFT_FRAC * H:
                safe_print(f'Unrealistic pyramid shift {osx},{osy} for {f.path}, ignoring')
                osy, osx = 0.0, 0.0
            return j, (osy, osx), None
        if orig_idx == best_idx or args.no_registration:
            return j, (0.0, 0.0), None
        seed = seed_shifts[j] if seed_shifts is not None else None
        with gpu.stream_context():
            lum = (cached_lums[orig_idx] if cached_lums[orig_idx] is not None
                   else np.array(mem_lum[orig_idx]))
            _masked_corr = getattr(args, 'masked_correlation', False)
            use_affine = HAS_SKIMAGE_TRANSFORM and not getattr(args, 'no_affine', False)
            if use_affine:
                img_stars = registration_stars(
                    lum, float(f.metrics.get('noise', 1.0)), f.metrics.get('_star_sources'))
                # Cheap catalog-only paths first: nearest-neighbor star
                # matching seeded with the pyramid shift already computed
                # during reference selection (seed_shifts[j] -- effectively
                # free, computed once and shared across the pipeline, see
                # the seed_shifts comment above), then blind/unknown-rotation
                # matching (also seed-free). Both work on a few dozen to a
                # few hundred star centroids rather than full images, so
                # they're much cheaper than the image-domain pyramid+FFT
                # search below -- only fall back to that (paying for a
                # second, expensive shift estimate just to re-seed the star
                # match) when neither cheap path finds a confident match
                # (too few stars, cloud-affected sub, or a seed too far off
                # AFFINE_MATCH_RADIUS to matter).
                affine_tf = None
                if seed is not None:
                    affine_tf = match_stars_affine(ref_stars, img_stars, initial_shift=seed)
                affine_tf = credible_fit(affine_tf, ref_stars, img_stars, H, W)
                if affine_tf is None:
                    sy, sx = calculate_shift(ref_lum, lum, verbose=False,
                                             skip_phase_cc=args.skip_phase_correlation,
                                             seed_shift=seed,
                                             masked_correlation=_masked_corr,
                                             corr_downsample=2)
                    affine_tf = credible_fit(
                        match_stars_affine(ref_stars, img_stars, initial_shift=(sy, sx)),
                        ref_stars, img_stars, H, W)
                if affine_tf is not None:
                    return j, (affine_tf.params[1, 2], affine_tf.params[0, 2]), affine_tf
                safe_print(f'No credible star match for {f.path}, falling back to translation-only')
            sy, sx = calculate_shift(
                ref_lum, lum, verbose=args.verbose,
                debug=args.debug_registration,
                frame_name=os.path.splitext(os.path.basename(f.path))[0],
                skip_phase_cc=args.skip_phase_correlation,
                seed_shift=seed,
                masked_correlation=_masked_corr,
                corr_downsample=2)
            if abs(sx) > Config.MAX_REALISTIC_SHIFT_FRAC * W or abs(sy) > Config.MAX_REALISTIC_SHIFT_FRAC * H:
                safe_print(f'Unrealistic shift {sx},{sy} for {f.path}, ignoring')
                sx, sy = 0.0, 0.0
            return j, (sy, sx), None

    if gpu.active:
        n_workers = min(gpu.max_gpu_workers(Config.GPU_FFT_WORKER_MB,
                                            Config.GPU_VRAM_RESERVE_MB), len(final))
    else:
        n_workers = min(os.cpu_count() or 4, len(final))

    from src.ui_events import get_ui_events as _get_wv
    _wv = _get_wv()
    _wv_done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_register_one, j, f, orig_idx): j
                   for j, (f, orig_idx) in enumerate(zip(final, final_indices))}
        for future in progress_bar(as_completed(futures), total=len(final),
                                   desc="  Registering", unit="frame",
                                   disable=progress_disabled(args.verbose)):
            check_cancel(_cancel_event, "cancelled during registration")
            j, shift_val, transform_val = future.result()
            shifts[j] = shift_val
            transforms[j] = transform_val
            final[j].shift = shift_val
            _wv_done += 1
            _wv.progress('Registering frames', _wv_done, len(final))
            if args.verbose:
                f = final[j]
                if transform_val is not None:
                    tx, ty = shift_val[1], shift_val[0]
                    rot_deg = np.degrees(np.arctan2(transform_val.params[1, 0],
                                                    transform_val.params[0, 0]))
                    safe_print(f'    {os.path.basename(f.path)}: affine shift=({tx:+.1f}, '
                               f'{ty:+.1f}) px, rotation={rot_deg:+.3f} deg')
                elif shift_val != (0.0, 0.0):
                    sy, sx = shift_val
                    safe_print(f'    {os.path.basename(f.path)}: shift=({sx:+.1f}, {sy:+.1f}) px, '
                               f'magnitude={np.sqrt(sy**2 + sx**2):.2f} px')

    if _rescued:
        safe_print(f"  Rescued {len(_rescued)} shift-outlier frame(s) by blind star "
                   f"matching (field rotation the pyramid shift cannot represent)")
    _reg_timings['shift_calculation'], _t = time.time() - _t, time.time()

    # Shift statistics, of each frame's centre
    _centres = [centre_shift(s, t, H, W) for s, t in zip(shifts, transforms)]
    shift_x = [s[1] for s in _centres]
    shift_y = [s[0] for s in _centres]
    shift_mags = [np.sqrt(sx**2 + sy**2) for sy, sx in _centres]
    if not args.no_registration:
        print("  Shift statistics:")
        print(f"    X: mean={np.mean(shift_x):+.1f}px, std={np.std(shift_x):.1f}px, "
              f"range=[{np.min(shift_x):+.1f}, {np.max(shift_x):+.1f}]")
        print(f"    Y: mean={np.mean(shift_y):+.1f}px, std={np.std(shift_y):.1f}px, "
              f"range=[{np.min(shift_y):+.1f}, {np.max(shift_y):+.1f}]")
        print(f"    Magnitude: mean={np.mean(shift_mags):.1f}px, max={np.max(shift_mags):.1f}px")
        # A share of the frame, not a fixed count: dithering and drift move 2026 Origin
        # sessions 40-150 px, which registration and --full-field handle; a fixed 20 px
        # flagged every one of them
        _large = Config.LARGE_SHIFT_WARNING_FRAC * min(H, W)
        if np.max(shift_mags) > _large:
            warning = (f"Large shifts detected (max={np.max(shift_mags):.1f}px, "
                       f"{100.0 * np.max(shift_mags) / min(H, W):.0f}% of the frame)")
            stats.add_warning(warning)
            safe_print(f"  ⚠ {warning}")

    shift_set = set(f.shift for f in final)
    zero_shifts = sum(1 for f in final if f.shift == (0.0, 0.0))
    if len(shift_set) == 1 and len(final) > 2:
        unique_shift = list(shift_set)[0]
        if unique_shift != (0.0, 0.0):
            warning = f'All {len(final)} frames have IDENTICAL shift — registration failure!'
            stats.add_warning(warning)
            safe_print(f'\n  ⚠ WARNING: {warning}')
        elif len(final) <= 3:
            safe_print('\n  INFO: All frames registered with zero shift — well-aligned.')
    elif zero_shifts > len(final) * 0.8 and len(final) > 2:
        warning = f'{zero_shifts}/{len(final)} frames have zero shift'
        stats.add_warning(warning)
        safe_print(f'\n  ⚠ WARNING: {warning}')

    # Post-registration centroid residual check: verify alignment quality by
    # re-detecting stars in each registered frame and measuring RMS star position error.
    # Elastic registration reuses this same detect+match pass for its field fit,
    # forcing it to run (full coverage, not the sampled subset) even if the
    # RMS-reject gate itself was disabled via --no-reg-residual-check.
    _elastic_setting = getattr(args, 'elastic_registration', None)
    elastic_on = bool(_elastic_setting) and not args.no_registration
    # Neither flag: decide from the residual check's own sample (elastic_would_help)
    elastic_auto = (_elastic_setting is None and not args.no_registration
                    and not getattr(args, 'no_reg_residual_check', False))
    correspondences: Optional[List[Optional[Tuple[np.ndarray, np.ndarray]]]] = None
    if ((not getattr(args, 'no_reg_residual_check', False) or elastic_on)
            and ref_stars is not None
            and len(ref_stars) >= 5
            and not args.no_registration):
        if elastic_on and getattr(args, 'no_reg_residual_check', False):
            safe_print("  --elastic-registration needs the residual-check star match "
                       "pass; running it despite --no-reg-residual-check "
                       "(RMS-reject gate stays disabled)")
        # Star-centroid RMS noise scales with FWHM/SNR (sigma ~ FWHM / (2*SNR)):
        # a flat px threshold rejects good frames on centroid noise alone when
        # subs are undersampled/noisy (large FWHM, low SNR), not because they're
        # actually misaligned. Scale the gate to the reference frame's measured
        # FWHM/SNR, floored at the old flat default and capped so a genuinely
        # bad registration still gets caught.
        ref_fwhm = float(best.metrics.get('fwhm') or 0.0)
        ref_snr = float(best.metrics.get('snr') or 0.0)
        if ref_fwhm > 0.0 and ref_snr > 0.0:
            centroid_sigma = ref_fwhm / (2.0 * max(ref_snr, 0.5))
            max_residual_px = min(
                Config.REG_RESIDUAL_MAX_PX_CAP,
                max(Config.REG_RESIDUAL_MAX_PX,
                    Config.REG_RESIDUAL_SIGMA_MULT * centroid_sigma)
            )
            if max_residual_px > Config.REG_RESIDUAL_MAX_PX:
                safe_print(f"  Residual RMS threshold: {max_residual_px:.1f}px "
                           f"(adaptive: ref FWHM={ref_fwhm:.1f}px, SNR={ref_snr:.1f})")
        else:
            max_residual_px = Config.REG_RESIDUAL_MAX_PX
        safe_print(f"  Post-registration residual check ({len(final)} frames)...")
        _checked: set = set()
        residuals, res_passed, correspondences = score_registration_residuals(
            final, shifts, transforms, ref_lum, ref_stars,
            mem_lum, final_indices, best_idx,
            max_residual_px=max_residual_px,
            cached_lums=cached_lums,
            return_correspondences=elastic_on or elastic_auto,
            force_full_check=elastic_on,
            cancel_event=_cancel_event,
            checked_out=_checked,
        )
        if elastic_auto:
            try:
                _use, _why = elastic_would_help(residuals, correspondences, H, W)
            except RunCancelled:
                raise
            except Exception as _eex:
                _use, _why = None, f"could not be judged ({_eex})"
            if _use:
                safe_print(f"  Elastic registration: on ({_why})")
                elastic_on = True
                if len(_checked) < len(final):
                    # the field needs every frame's star pairs, not the sample's
                    residuals, res_passed, correspondences = score_registration_residuals(
                        final, shifts, transforms, ref_lum, ref_stars,
                        mem_lum, final_indices, best_idx,
                        max_residual_px=max_residual_px, cached_lums=cached_lums,
                        return_correspondences=True, force_full_check=True,
                        cancel_event=_cancel_event)
            else:
                safe_print(f"  Elastic registration: off ({_why}; not enough to pay for it)"
                           if _use is False else f"  Elastic registration: off ({_why})")
                correspondences = None
        n_res_failed = sum(1 for p in res_passed if not p)
        # A threshold that rejects most of a session is not finding bad frames,
        # it is mis-set for this session: every frame carrying the same modest
        # residual (field distortion + a rotating field fit with a rigid
        # transform) is the signature. That happened on a real 145-frame run
        # whose saved config switched on pre_gradient_removal, which raised the
        # measured SNR from 1.7 to 5.0, which shrank the adaptive threshold to
        # its 1.5 px floor: 144 of 145 frames were rejected and a single frame
        # was stacked, with only a log line to say so. Judge such a session
        # against its own residual distribution instead (median + 4 robust
        # sigma), still capped -- a session whose *median* residual is beyond
        # the cap really is misregistered and keeps the strict result.
        _rel = _relative_residual_gate(residuals, max_residual_px, n_res_failed)
        if _rel is not None:
            _thr, _med = _rel
            res_passed = [bool(np.isfinite(r) and r <= _thr) for r in residuals]
            n_res_failed = sum(1 for p in res_passed if not p)
            safe_print(
                f"  Residual check: the {max_residual_px:.1f}px gate would fail most of "
                f"this session (median residual {_med:.2f}px), so it is not "
                f"discriminating; judging against the session's own spread: "
                f"threshold {_thr:.2f}px -> {len(final) - n_res_failed}/{len(final)} pass")
        # With --elastic-registration the frame is warped by its displacement field too, so
        # judge a failing frame by what is left after that field (scored on held-out stars).
        # Residuals that grow smoothly across the field through a night (a ZWO M8/M20 session:
        # 1.1 -> 1.7 px against a 1.5 px floor, stars widest at the bottom of the frame) are what
        # the field corrects; a frame misregistered beyond the field's clamp still fails.
        _gate_px = _rel[0] if _rel is not None else max_residual_px
        if elastic_on and correspondences is not None and n_res_failed:
            _rescued = []
            for j, ok in enumerate(res_passed):
                if ok or correspondences[j] is None:
                    continue
                _el = elastic_residual(correspondences[j][0], correspondences[j][1], H, W)
                if _el is None:
                    continue
                if final[j].metrics is not None:
                    final[j].metrics['reg_residual_elastic_px'] = round(_el, 3)
                if _el <= _gate_px:
                    res_passed[j] = True
                    _rescued.append(f"{residuals[j]:.2f} -> {_el:.2f}")
            if _rescued:
                n_res_failed -= len(_rescued)
                safe_print(f"  Residual check: {len(_rescued)} frame(s) within {_gate_px:.2f}px after "
                           f"their elastic displacement field (held-out stars; "
                           f"{', '.join(_rescued)} px) -- kept")
        for j, (f, passed, rms) in enumerate(zip(final, res_passed, residuals)):
            if f.metrics is not None:
                f.metrics['reg_residual_px'] = round(rms, 3)
        if (n_res_failed > 0 and not getattr(args, 'no_reg_residual_check', False)
                and getattr(args, 'reg_residual_reject', False)):
            safe_print(
                f"  Residual rejection (--reg-residual-reject): "
                f"removing {n_res_failed} frame(s)"
            )
            keep_mask = [p for p in res_passed]
            for f, k, rms in zip(final, keep_mask, residuals):   # for --frame-report
                if not k and f.metrics is not None:
                    f.metrics['phase2_drop'] = (
                        f"registration residual {rms:.2f} px RMS > {_gate_px:.2f} px")
            final = [f for f, k in zip(final, keep_mask) if k]
            final_indices = [i for i, k in zip(final_indices, keep_mask) if k]
            shifts = [s for s, k in zip(shifts, keep_mask) if k]
            transforms = [t for t, k in zip(transforms, keep_mask) if k]
            if correspondences is not None:
                correspondences = [c for c, k in zip(correspondences, keep_mask) if k]

    # Per-frame transparency from a fixed star ensemble (see src/transparency.py).
    # Always measured (cheap; feeds --session-report); frames are only dropped when
    # --transparency-min is set.
    if ref_stars is not None and not args.no_registration and len(final) >= 3:
        try:
            from src.transparency import measure_transparency, transparency_keep_mask
            _ts = measure_transparency(final, shifts, transforms, ref_stars, ref_frame=best)
            if _ts['measured'] >= max(3, len(final) // 2):
                safe_print(f"  Transparency (relative flux of a fixed star ensemble, "
                           f"session median = 1.00): min {_ts['min']:.2f}  p10 {_ts['p10']:.2f}  "
                           f"max {_ts['max']:.2f}  ({_ts['measured']}/{_ts['frames']} frames, "
                           f"~{_ts['median_matches']} stars each)")
                _thr = float(getattr(args, 'transparency_min', 0.0) or 0.0)
                _keep = transparency_keep_mask(_ts['values'], _thr)
                for _f, _k, _v in zip(final, _keep, _ts['values']):
                    if not _k and _f.metrics is not None:   # for --frame-report
                        _f.metrics['phase2_drop'] = (
                            f"transparency {float(_v):.2f} < --transparency-min {_thr:g}")
                if not all(_keep):
                    safe_print(f"  Transparency gate (--transparency-min {_thr:g}): "
                               f"removing {sum(1 for k in _keep if not k)} frame(s)")
                    final = [f for f, k in zip(final, _keep) if k]
                    final_indices = [i for i, k in zip(final_indices, _keep) if k]
                    shifts = [x for x, k in zip(shifts, _keep) if k]
                    transforms = [x for x, k in zip(transforms, _keep) if k]
                    if correspondences is not None:
                        correspondences = [c for c, k in zip(correspondences, _keep) if k]
            else:
                safe_print("  Transparency: too few frames with a usable star catalogue -- skipped")
        except Exception as _tex:
            _log.debug("transparency measurement failed: %s", _tex)

    _reg_timings['residual_check'], _t = time.time() - _t, time.time()

    # Elastic (non-rigid) local displacement fields, fit from the matched-star
    # residuals collected above. Frames with too few matched stars fall back
    # to unmodified affine-only warping (None field).
    displacement_fields: Optional[List[Optional[np.ndarray]]] = None
    if elastic_on and correspondences is not None:
        safe_print(f"  Fitting local displacement fields ({len(final)} frames)...")
        displacement_fields = []
        n_fit = 0
        for j in range(len(final)):
            corr = correspondences[j]
            if corr is None:
                displacement_fields.append(None)
                continue
            ref_m, frame_m = corr
            field = fit_displacement_field(ref_m, frame_m, H, W)
            displacement_fields.append(field)
            if field is not None:
                n_fit += 1
        safe_print(f"  Local displacement fields: {n_fit}/{len(final)} frames "
                   f"(others fall back to affine-only: too few matched stars)")

    # --distortion-model: one radial distortion for the whole session, applied as
    # per-frame displacement fields through the same path elastic registration uses.
    if getattr(args, 'distortion_model', False) and not args.no_registration:
        if elastic_on:
            safe_print("  --distortion-model skipped: --elastic-registration already fits "
                       "a displacement field per frame")
        elif ref_stars is None:
            safe_print("  --distortion-model skipped: no reference star catalogue")
        else:
            try:
                from src.distortion import (
                    build_displacement_fields,
                    collect_pairs,
                    fit_radial_distortion,
                    format_summary,
                    is_significant,
                )
                _pairs = collect_pairs(final, shifts, transforms, ref_stars)
                _dfit = fit_radial_distortion(_pairs, (H, W))
                if _dfit is None:
                    safe_print("  Distortion model: too few frames with enough matched "
                               "stars -- skipped")
                else:
                    _dok = is_significant(_dfit)
                    safe_print(format_summary(_dfit, _dok))
                    if _dok:
                        displacement_fields = build_displacement_fields(
                            _dfit, shifts, transforms, (H, W))
            except Exception as _dex:
                safe_print(f"  WARNING: distortion model failed ({_dex}); registration unchanged")

    _reg_timings['displacement_fields'], _t = time.time() - _t, time.time()

    # Patch quality maps for per-pixel lucky-imaging weighted stacking.
    quality_maps: Optional[List[np.ndarray]] = None
    if getattr(args, 'patch_registration', False) and not args.no_registration:
        safe_print(f"\n  Computing patch quality maps ({len(final)} frames)...")
        quality_maps = []
        H_map, W_map = int(mem_lum.shape[1]), int(mem_lum.shape[2])
        ph_g, pw_g, _, _ = _patch_grid_geometry(H_map, W_map)
        n_from_scores = 0
        for j, orig_idx in enumerate(final_indices):
            grid = final[j].metrics.get('_patch_scores') if final[j].metrics else None
            if grid is not None and np.asarray(grid).ndim == 2:
                # Fast path: Brenner patch scores were already computed in
                # Phase 1 while the frame was in worker memory. The map is a
                # smooth per-patch weight field (patches are hundreds of px),
                # so translating the coarse grid by the frame's shift in
                # patch units matches the old full-res warp+score to well
                # under a patch width; the <=0.3deg field rotations move
                # corner patches by <0.05 patch and are ignored.
                if transforms[j] is not None:
                    t_xy = transforms[j].params[:2, 2]
                    sy, sx = float(t_xy[1]), float(t_xy[0])
                else:
                    sy, sx = shifts[j]
                g = np.asarray(grid, dtype=np.float32)
                if sy != 0.0 or sx != 0.0:
                    g = ndimage.shift(g, shift=(sy / ph_g, sx / pw_g),
                                      order=1, mode='nearest')
                gmax = float(g.max())
                if gmax > 1e-12:
                    g = g / gmax
                quality_maps.append(np.clip(g, 0.0, 1.0))
                n_from_scores += 1
                continue
            # Fallback (frames without Phase-1 scores, e.g. resumed
            # checkpoints): re-read, warp, and score at coarse resolution.
            lum = np.array(mem_lum[orig_idx]).astype(np.float32)
            if transforms[j] is not None:
                from scipy.ndimage import affine_transform as _aff
                tfm = transforms[j]
                R = tfm.params[:2, :2]
                t_xy = tfm.params[:2, 2]
                t_rc = np.array([t_xy[1], t_xy[0]])
                offset = -R @ t_rc
                lum = _aff(lum.astype(np.float64), R, offset=offset,
                           order=1, mode='constant', cval=0.0).astype(np.float32)
            elif shifts[j] != (0.0, 0.0):
                lum = ndimage.shift(lum, shift=shifts[j], order=1,
                                    mode='constant', cval=0.0)
            g = compute_patch_scores(lum).astype(np.float32)
            gmax = float(g.max())
            if gmax > 1e-12:
                g = g / gmax
            quality_maps.append(np.clip(g, 0.0, 1.0))
        if n_from_scores:
            safe_print(f"  Patch quality maps computed "
                       f"({n_from_scores}/{len(final)} from Phase-1 scores).")
        else:
            safe_print("  Patch quality maps computed.")

    _reg_timings['patch_quality_maps'] = time.time() - _t
    _print_registration_breakdown(_reg_timings)

    dither_info = detect_dither(shifts, verbose=False)
    dither_info['quality_maps'] = quality_maps  # carry through to stacking
    if displacement_fields is not None:
        dither_info['displacement_fields'] = displacement_fields
    if not args.no_registration and len(shifts) > 2:
        labels = {'dithered': 'Dithered (random offsets)',
                  'tracking_drift': 'Tracking drift (systematic trend)',
                  'aligned': 'Well-aligned (minimal offsets)'}
        print("\n  Dither analysis:")
        print(f"    Pattern: {labels.get(dither_info['pattern'], dither_info['pattern'])}")
        print(f"    Mean shift: {dither_info['mean_magnitude']:.1f} px")
        print(f"    Frame-to-frame step: {dither_info['step_px']:.1f} px "
              f"(drift {dither_info['drift_px_per_frame']:.1f} px/frame)")
        print(f"    Unique positions: {dither_info['unique_positions']}/{len(shifts)} frames")
        if dither_info.get('direction_spread_deg', 0) > 0:
            print(f"    Direction spread: {dither_info['direction_spread_deg']:.1f} deg")
        if dither_info['is_dithered'] and args.stack_method == 'mean':
            safe_print("    Warning: mean stacking does not reject cosmic rays; "
                       "consider --stack-method sigma_clip")
        # Drizzle only adds resolution when the stars are undersampled; the Origin's
        # (FWHM ~3.4 px median) are not, and every dithered Origin session got the tip.
        _fw = [float(f.metrics.get('fwhm', 0) or 0) for f in final if getattr(f, 'metrics', None)]
        _fw = [x for x in _fw if x > 0]
        if (dither_info['is_dithered'] and getattr(args, 'drizzle_scale', 1.0) <= 1.0
                and _fw and float(np.median(_fw)) < 2.5):
            safe_print(f"    Tip: dithered and undersampled (median FWHM {np.median(_fw):.1f} px) "
                       f"-- --drizzle-scale 2.0 can recover resolution")

    return shifts, transforms, dither_info, final, final_indices


# ---------------------------------------------------------------------------
# Comet stacking support
# ---------------------------------------------------------------------------

def find_comet_centroid(lum: np.ndarray,
                        smooth_sigma: float = 5.0,
                        percentile: float = 99.5,
                        seed: Optional[Tuple[float, float]] = None,
                        search_radius: float = 50.0) -> Tuple[float, float]:
    """Locate the brightest compact extended object in a luminance frame.

    Uses a Difference-of-Gaussians (DoG) approach to suppress point sources
    (stars) while enhancing the diffuse coma/nucleus blob.  Falls back to the
    original Gaussian-blur method if DoG produces no candidates.

    Args:
        lum:           2-D luminance frame (H, W).
        smooth_sigma:  Gaussian blur radius for the legacy fallback path.
        percentile:    Threshold percentile for nucleus detection.
        seed:          Optional (row, col) approximate nucleus position.  When
                       provided the peak search is restricted to within
                       ``search_radius`` pixels of the seed.
        search_radius: Pixel radius around the seed used to restrict the search.

    Returns:
        (cy, cx) sub-pixel centroid of the brightest region.
    """
    lum64 = lum.astype(np.float64)
    H, W = lum64.shape

    def _find_in_map(filtered: np.ndarray) -> Optional[Tuple[float, float]]:
        """Find the best centroid in a filtered luminance map, optionally restricted by seed."""
        work = filtered.copy()
        if seed is not None:
            # Build a mask that keeps only pixels within search_radius of the seed
            sy, sx = float(seed[0]), float(seed[1])
            yy, xx = np.mgrid[:H, :W]
            outside = (yy - sy) ** 2 + (xx - sx) ** 2 > search_radius ** 2
            work[outside] = work.min() - 1.0  # push outside pixels below any threshold

        threshold = np.percentile(work, percentile)
        mask = work > threshold
        if not mask.any():
            return None

        labeled, n_labels = ndimage.label(mask)
        if n_labels == 0:
            cy, cx = np.unravel_index(int(np.argmax(work)), work.shape)
            return float(cy), float(cx)

        fluxes = [float(np.sum(work[labeled == i])) for i in range(1, n_labels + 1)]
        best_label = int(np.argmax(fluxes)) + 1
        cy, cx = ndimage.center_of_mass(work, labeled, best_label)
        return float(cy), float(cx)

    # --- DoG detection: suppress point sources, enhance diffuse blobs ---
    try:
        sigma_small = Config.COMET_DOG_SIGMA_SMALL
        sigma_large = Config.COMET_DOG_SIGMA_LARGE
        dog = (_gaussian_blur(lum64, sigma_large) -
               _gaussian_blur(lum64, sigma_small))
        dog = np.clip(dog, 0.0, None)  # keep only positive (bright blob) response
        if dog.max() > 0:
            result = _find_in_map(dog)
            if result is not None:
                return result
    except Exception:
        _log.debug("find_comet_centroid: ignored error", exc_info=True)

    # --- Fallback: original Gaussian-blur + threshold method ---
    smoothed = _gaussian_blur(lum64, smooth_sigma)
    result = _find_in_map(smoothed)
    if result is not None:
        return result

    return lum.shape[0] / 2.0, lum.shape[1] / 2.0


def _star_suppressed(lum: np.ndarray, smooth_sigma: float) -> np.ndarray:
    """``lum`` with compact sources removed, then smoothed like the detector's
    frame: a 9-tap median on a copy binned to ~min(H, W)/500 px (a ~36 px window
    on an Origin stack), back to full size."""
    H, W = lum.shape
    f = max(1, int(round(min(H, W) / 500.0)))
    hb, wb = H // f, W // f
    small = lum[:hb * f, :wb * f].reshape(hb, f, wb, f).mean(axis=(1, 3))
    small = ndimage.median_filter(small, size=9, mode='nearest')
    full = np.repeat(np.repeat(small, f, axis=0), f, axis=1)
    full = np.pad(full, ((0, H - hb * f), (0, W - wb * f)), mode='edge')
    return gaussian_filter_ds(full, smooth_sigma)


def find_extended_source_ellipse(
        lum: np.ndarray, smooth_sigma: Optional[float] = None,
        thresh_sigma: float = 1.0, margin: float = 1.3,
        moment_scale: float = 3.0, max_axis_frac: float = 0.48,
        ) -> Optional[Tuple[float, float, float, float, np.ndarray]]:
    """Locate the brightest extended (diffuse) source in a luminance frame
    and fit a generous covering ellipse to it via weighted second moments.

    Used to build a background-extraction exclusion mask (``--galaxy-mode``):
    a smooth-surface background model cannot tell a large object's own
    tapering halo apart from residual gradient at its edge, so the fit needs
    to be kept out of the object entirely rather than relying on a per-pixel
    significance test. An ellipse (vs a fixed circle) tracks real objects'
    elongation -- galaxies in particular are often 2-3x longer on one axis,
    and a circular exclusion sized for the minor axis leaves the major-axis
    tips exposed to being fit away as "background".

    Args:
        lum: 2-D luminance frame.
        thresh_sigma: detection threshold, in sky sigma above sky median on
            the smoothed frame, used only to find the object's extent -- not
            a photometric measurement.
        margin: safety multiplier applied on top of moment_scale so the
            fitted ellipse sits comfortably outside the visible signal.
        moment_scale: converts the RMS second-moment radius to a covering
            radius (a uniform disk's variance is R^2/4, i.e. R = 2*sqrt(var);
            3.0 is a deliberately generous multiple of that for a
            centrally-concentrated real profile, not a rigorous aperture).
        max_axis_frac: caps the semi-major axis at this fraction of
            max(H, W) so a runaway fit can never swallow the whole frame and
            starve background extraction of real sky samples.

    Returns (cy, cx, semi_major, semi_minor, axes) where ``axes`` is a (2, 2)
    array whose columns are the (major, minor) unit eigenvectors in (dy, dx)
    order -- or None if no extended source cleared the detection threshold.
    """
    H, W = lum.shape[:2]
    lum64 = lum.astype(np.float64)
    if smooth_sigma is None:
        smooth_sigma = max(20.0, min(H, W) / 50.0)
    # sigma >= 20 px: evaluated on a 4x block-downsampled copy (background.gaussian_filter_ds),
    # ~16x less work; the field has no detail near that scale
    lum_smooth = gaussian_filter_ds(lum64, smooth_sigma)

    border = max(4, int(min(H, W) * 0.05))
    edge = np.concatenate([
        lum_smooth[:border, :].ravel(), lum_smooth[-border:, :].ravel(),
        lum_smooth[:, :border].ravel(), lum_smooth[:, -border:].ravel(),
    ])
    sky_med = float(np.median(edge))
    sky_std = float(np.std(edge)) or 1.0

    binary = lum_smooth > (sky_med + thresh_sigma * sky_std)
    if not binary.any():
        return None

    labeled, n = ndimage.label(binary)
    if n == 0:
        return None
    # Largest-area blob, not whichever blob contains the single brightest
    # pixel: a bright foreground star (even after this function's own
    # smoothing) forms a small, compact, high-peak blob that can easily
    # out-peak a genuinely extended but comparatively low-surface-brightness
    # object -- confirmed on a real frame (a rich Milky Way star field with
    # a faint galaxy) where the old peak-pixel rule locked onto a star
    # nowhere near the actual galaxy, so --galaxy-mode's exclusion mask was
    # faithfully protecting the wrong object the whole time. Area is what
    # "extended source" actually means here; peak brightness is not a proxy
    # for it once there's anything brighter-but-smaller in the frame.
    #
    # Blobs whose *center* sits near a frame edge/corner are excluded from
    # consideration: on a real frame, the single largest blob by area
    # (bigger even than the actual galaxy) turned out to be a vignetting/
    # corner-glow gradient peaking right at pixel (0,0) -- a smooth
    # brightness falloff hugging the sensor edge, not a real object. Checking
    # the *centroid* rather than whether the blob's extent merely touches
    # the border matters: a deliberately-framed target that's large relative
    # to the frame (exactly what max_axis_frac above exists to still allow)
    # can legitimately have its thresholded extent reach or pass the edge
    # while still being centered well within the frame -- only a center
    # genuinely near the edge/corner is the artifact signature.
    # Intensity-weighted centroid, not the bounding-box's geometric center:
    # an edge/corner artifact's blob can still have a bounding box that
    # extends far into the frame (a bright peak at the corner tapering
    # gradually inward), which would place a geometric bbox center well away
    # from the edge despite the blob clearly being anchored there. Weighting
    # by brightness (same principle the moment fit below already uses)
    # correctly keeps the centroid near the true peak regardless of how far
    # a faint tail happens to extend.
    edge_margin_y, edge_margin_x = 0.08 * H, 0.08 * W
    weights = np.clip(lum_smooth - sky_med, 0.0, None)
    centroids = ndimage.center_of_mass(weights, labeled, index=range(1, n + 1))
    sizes = ndimage.sum(binary, labeled, index=range(1, n + 1))
    # A glow (light pollution, a nearby lamp, moonlight) that brightens toward
    # a corner can have its intensity-weighted centroid well inside the frame
    # while its smoothed *peak* sits on the sensor edge -- the signature of a
    # gradient cut off by the frame, not an object. Seen on a real alt-az
    # session: a 590k-px blob anchored at (0,0) with centroid (379,312) beat
    # the actual galaxy (5k px), so the exclusion ellipse protected the glow
    # from background extraction and it survived into the output. Reject a
    # blob whose peak lies in the border band.
    def _peaks_at_edge(label_idx: int) -> bool:
        m = labeled == label_idx + 1
        py, px = np.unravel_index(int(np.argmax(np.where(m, lum_smooth, -np.inf))), lum_smooth.shape)
        return bool(py < border or py >= H - border or px < border or px >= W - border)

    def _central(i: int) -> bool:
        center_y, center_x = centroids[i]
        return (edge_margin_y < center_y < H - edge_margin_y
                and edge_margin_x < center_x < W - edge_margin_x
                and not _peaks_at_edge(i))

    # Seed from a high-significance core, not the largest 1-sigma blob: sky_std is
    # the scatter of the *smoothed* border, i.e. gradient scale, so a broad residual
    # gradient clears 1 sigma over most of the frame and wins on area. On a real
    # galaxy field (Sunflower, 158 frames) that gave a 1427x862 px "galaxy" ellipse
    # covering 69% of the frame away from M63; DBE then sampled only the rest and
    # the unmodelled gradient came out of the stretch as large coloured blobs. A
    # real object's core stands far above the gradient (the emission mask's own
    # compact-source bar, 5 sigma) and carries the most integrated excess; its
    # extent is then measured down to 10% of its own peak excess, so a gradient
    # plateau it happens to touch is not swept in. The moment ellipse below
    # (3.9x the RMS radius) still reaches well past that level into the halo.
    hi = lum_smooth > (sky_med + 5.0 * sky_std)
    lab_hi, n_hi = ndimage.label(hi)
    blob = None
    if n_hi:
        cen_hi = ndimage.center_of_mass(weights, lab_hi, index=range(1, n_hi + 1))
        # integrated excess: a galaxy core beats a bright star's (small) and a
        # gradient's (low) on it
        flux_hi = ndimage.sum(weights, lab_hi, index=range(1, n_hi + 1))

        def _central_hi(i: int) -> bool:
            cy_, cx_ = cen_hi[i]
            if not (edge_margin_y < cy_ < H - edge_margin_y
                    and edge_margin_x < cx_ < W - edge_margin_x):
                return False
            m = lab_hi == i + 1
            py, px = np.unravel_index(int(np.argmax(np.where(m, lum_smooth, -np.inf))), (H, W))
            return not (py < border or py >= H - border or px < border or px >= W - border)

        cand_hi = [i for i in range(n_hi) if _central_hi(i)]
        if len(cand_hi) > 1:
            # Rank on a star-suppressed frame: a saturated star's halo, smoothed,
            # out-weighed the galaxy on Black Eye (1.46e7 vs 1.36e7) and Fornax A
            # (three stars above it). A median over ~2% of the frame removes stars
            # and keeps an extended object's light (Black Eye 1.1e7 vs 2.7e6).
            ext = _star_suppressed(lum64, smooth_sigma)
            ext_sky = float(np.median(np.concatenate([
                ext[:border, :].ravel(), ext[-border:, :].ravel(),
                ext[:, :border].ravel(), ext[:, -border:].ravel()])))
            flux_ext = ndimage.sum(np.clip(ext - ext_sky, 0.0, None),
                                   lab_hi, index=range(1, n_hi + 1))
        else:
            flux_ext = flux_hi
        if cand_hi:
            core = lab_hi == max(cand_hi, key=lambda i: (flux_ext[i], flux_hi[i])) + 1
            peak = float(lum_smooth[core].max())
            # 10% of the object's own peak excess: on Sunflower 5% already merged
            # M63 (108k px region) into the 1.3M px gradient plateau
            t_obj = sky_med + max(thresh_sigma * sky_std, 0.10 * (peak - sky_med))
            lab_obj, _ = ndimage.label(lum_smooth > t_obj)
            ids = np.unique(lab_obj[core])
            blob = np.isin(lab_obj, ids[ids > 0])
            # A faint galaxy's 10% is under 1 sigma of the gradient scale, and at
            # that level it merged into the gradient too (Antennae, peak 9 sigma:
            # a 1370 px ellipse, and DBE left a bright column through the frame).
            # Such a merge covers a large part of the frame; then measure the
            # object at 3 sigma. (A fixed 3 sigma floor everywhere halved the
            # Needle Galaxy's ellipse.)
            if blob.mean() > 0.2:
                t_obj = sky_med + max(3.0 * thresh_sigma * sky_std,
                                      0.10 * (peak - sky_med))
                lab_obj, _ = ndimage.label(lum_smooth > t_obj)
                ids = np.unique(lab_obj[core])
                blob = np.isin(lab_obj, ids[ids > 0])
    if blob is None:
        # No significant core: the faint-object path (largest central 1-sigma blob)
        candidates = [i for i in range(n) if _central(i)]
        if not candidates:
            return None
        blob = labeled == max(candidates, key=lambda i: sizes[i]) + 1

    # A handful of pixels clearing the threshold by chance (shot noise, a
    # single hot pixel surviving the smooth) isn't an extended source --
    # require a size floor before trusting the moment fit.
    min_pixels = max(30, int(0.0005 * H * W))
    if int(blob.sum()) < min_pixels:
        return None

    ys, xs = np.nonzero(blob)
    w = np.clip(lum_smooth[blob] - sky_med, 0.0, None)
    wsum = float(w.sum())
    if wsum <= 0:
        return None
    cy = float((w * ys).sum() / wsum)
    cx = float((w * xs).sum() / wsum)
    dy = ys - cy
    dx = xs - cx
    ixx = float((w * dy * dy).sum() / wsum)
    iyy = float((w * dx * dx).sum() / wsum)
    ixy = float((w * dy * dx).sum() / wsum)

    evals, evecs = np.linalg.eigh(np.array([[ixx, ixy], [ixy, iyy]]))
    evals = np.clip(evals, 1e-6, None)
    order = np.argsort(evals)[::-1]  # major axis first
    axes = evecs[:, order]

    scale = moment_scale * margin
    a = float(np.sqrt(evals[order[0]]) * scale)
    b = float(np.sqrt(evals[order[1]]) * scale)
    max_a = max_axis_frac * max(H, W)
    if a > max_a:
        shrink = max_a / a
        a *= shrink
        b *= shrink
    b = min(b, a)
    return cy, cx, a, b, axes


def parse_galaxy_center_override(
        center_str: str, radius: Optional[float] = None
        ) -> Tuple[float, float, float, float, np.ndarray]:
    """Build a ``find_extended_source_ellipse``-shaped result
    ``(cy, cx, a, b, axes)`` directly from a user-supplied ``--galaxy-center
    X,Y`` pixel coordinate, bypassing detection entirely.

    For fields where auto-detection keeps finding the wrong feature --
    confirmed on a real dense-star-field target where the largest-area
    non-border-touching blob (this module's own best-effort heuristic) still
    wasn't the actual galaxy, having already fixed two earlier failure modes
    (a brighter star, then a vignetting-adjacent artifact) -- a pixel
    coordinate read off the stacked preview sidesteps the whole detection
    question. There's no fitted shape to take an aspect ratio from, so this
    is always a circle (identity axes); ``radius`` defaults to 200px.

    Raises ``ValueError`` if ``center_str`` isn't a valid "X,Y" pair --
    callers should catch this the same way they already handle a failed fit.
    """
    cx_str, cy_str = center_str.split(',')
    cx, cy = float(cx_str), float(cy_str)
    r = float(radius) if radius else 200.0
    return cy, cx, r, r, np.eye(2)


def find_comet_tail_pa(lum: np.ndarray, nucleus_y: float, nucleus_x: float,
                       sample_radius: float = 50.0) -> float:
    """Estimate the position angle (degrees, N through E) of the comet tail.

    The tail extends anti-solar (away from the intensity gradient), so we
    compute the gradient of the smoothed image at the nucleus position and
    return the angle pointing *away* from the brighter direction.

    Args:
        lum:           2-D luminance (H, W).
        nucleus_y:     Row coordinate of the nucleus.
        nucleus_x:     Column coordinate of the nucleus.
        sample_radius: Radius around nucleus used to compute the gradient.

    Returns:
        Tail position angle in degrees (measured clockwise from North = up).
        Returns 0.0 if gradient is below noise.
    """
    try:
        H, W = lum.shape
        # Smooth strongly to get a clean gradient at the coma scale
        smoothed = _gaussian_blur(lum.astype(np.float64), max(sample_radius * 0.3, 5.0))
        # Compute gradient at nucleus location (via sobel or finite differences on the smoothed image)
        gy = ndimage.sobel(smoothed, axis=0)
        gx = ndimage.sobel(smoothed, axis=1)
        # Sample gradient in a small window around nucleus
        r = max(1, int(sample_radius * 0.2))
        y0 = max(0, int(nucleus_y) - r)
        y1 = min(H, int(nucleus_y) + r + 1)
        x0 = max(0, int(nucleus_x) - r)
        x1 = min(W, int(nucleus_x) + r + 1)
        gy_n = float(np.mean(gy[y0:y1, x0:x1]))
        gx_n = float(np.mean(gx[y0:y1, x0:x1]))
        if abs(gy_n) < 1e-12 and abs(gx_n) < 1e-12:
            return 0.0
        # The tail is anti-solar (opposite to the gradient direction)
        # angle_from_north_cw: north is -row direction, east is +col direction
        # PA (N through E CW) = atan2(gx_tail, -gy_tail)
        # tail direction is anti-gradient: (-gx_n, -gy_n) in (col, row) convention
        pa_rad = np.arctan2(-gx_n, gy_n)  # tail col component, then row component
        return float(np.degrees(pa_rad) % 360.0)
    except Exception:
        return 0.0


def fetch_comet_ephemeris(designation: str, obs_times: List[str],
                          observer_location: Optional[str] = None):
    """Fetch predicted RA/Dec of a comet at given UTC times using JPL Horizons.

    Args:
        designation:       JPL Horizons designation, e.g. "C/2023 A3".
        obs_times:         List of ISO UTC timestamp strings ('YYYY-MM-DDTHH:MM:SS').
        observer_location: MPC code or 'lon,lat,elev' string (default: geocentric).

    Returns:
        List of (ra_deg, dec_deg) tuples per obs_time, or None on failure.
    """
    from src import net_query

    try:
        # Parse observer location
        location = None
        if observer_location:
            parts = observer_location.split(',')
            if len(parts) == 3:
                try:
                    location = {'lon': float(parts[0]), 'lat': float(parts[1]),
                                'elevation': float(parts[2])}
                except ValueError:
                    location = observer_location  # try as MPC code
            else:
                location = observer_location  # MPC code

        results = []
        for t in obs_times:
            try:
                radec = net_query.horizons_ephemeris(designation, t, location=location)
                results.append(radec)
            except Exception as _e:
                _log.debug("Horizons query failed for %s at %s: %s", designation, t, _e)
                results.append(None)
        return results
    except Exception as e:
        safe_print(f"  [Comet] WARNING: ephemeris fetch failed: {e}")
        return None


def _frame_times(final: List[FrameInfo]) -> np.ndarray:
    """Seconds since the earliest DATE-OBS, one per frame; frame order when any is
    missing or unreadable (the motion model then assumes evenly spaced frames)."""
    from src.utils import parse_timestamp
    stamps = []
    for f in final:
        h = getattr(f, 'header', None) or {}
        stamps.append(parse_timestamp(str(h.get('DATE-OBS') or h.get('DATE_OBS') or '')))
    if not stamps or any(t is None for t in stamps):
        return np.arange(len(final), dtype=np.float64)
    t0 = min(stamps)
    return np.array([(t - t0).total_seconds() for t in stamps], dtype=np.float64)


def _aligned_to_raw_yx(yx, transform: Optional[Any],
                       shift: Optional[Tuple[float, float]]) -> np.ndarray:
    """Reference-aligned (row, col) -> the frame's own (row, col); the inverse of
    ``transparency.to_aligned_yx`` (aligned o = R^-1 s + t, so s = R (o - t))."""
    yx = np.asarray(yx, dtype=np.float64)
    if transform is not None:
        m = transform.params
        t_rc = np.array([m[1, 2], m[0, 2]])
        return (yx - t_rc) @ m[:2, :2].T
    if shift is not None:
        return yx - np.asarray(shift, dtype=np.float64)
    return yx.copy()


def _comet_frame_transform(transform: Optional[Any], shift: Optional[Tuple[float, float]],
                           d: np.ndarray) -> Tuple[Tuple[float, float], Optional[Any]]:
    """The frame's star registration moved by the comet's displacement ``d`` (row,
    col) in reference-aligned coordinates: stars land where they do in the star
    stack, shifted by -d, so the nucleus lands on its reference position -- and
    the frame keeps its own field rotation correction, which a nucleus-only
    translation threw away (stars arced round the nucleus, the tail turned)."""
    from src.affine_fit import RigidTransform
    s = shift if shift is not None else (0.0, 0.0)
    new_shift = (float(s[0] - d[0]), float(s[1] - d[1]))
    if transform is None:
        return new_shift, None
    p = np.array(transform.params, dtype=np.float64, copy=True)
    p[0, 2] -= d[1]
    p[1, 2] -= d[0]
    return new_shift, RigidTransform(p)


def _comet_ephemeris_track(final: List[FrameInfo], args, designation: str) -> Optional[np.ndarray]:
    """Predicted nucleus position per frame, (n, 2) [y, x] on the star-aligned reference
    grid, from JPL Horizons and the settled stack WCS; None when either is missing.

    Three queries (first, middle and last frame, quadratic in time) rather than one per
    frame: 185 requests on a SWAN session. Times are UTC via ``obs_time_utc_iso``: the
    Origin's DATE-OBS is local time with the offset in TIMEZONE, and read as UTC it put
    3I/ATLAS 0.38 deg (8 h of motion) from where the telescope was pointing."""
    from src.utils import obs_time_utc_iso, parse_timestamp
    if getattr(args, 'offline', False) or len(final) < 2:
        return None
    stamps = [obs_time_utc_iso(getattr(f, 'header', None) or {}) for f in final]
    times = [parse_timestamp(t) if t else None for t in stamps]
    if any(t is None for t in times):
        return None
    sec = np.array([(t - min(times)).total_seconds() for t in times], dtype=np.float64)
    order = np.argsort(sec, kind='stable')
    probe = sorted({int(order[0]), int(order[len(order) // 2]), int(order[-1])})
    site = getattr(args, 'observer_site', None)
    si = getattr(args, '_session_info', None)
    if site is None and si is not None and getattr(si, 'has_gps', False):
        try:
            # 0.1 deg (~10 km): plenty for the parallax, and it does not send a home address
            site = f"{round(float(si.longitude), 1)},{round(float(si.latitude), 1)},0"
        except Exception:
            site = None
    radec = fetch_comet_ephemeris(designation, [stamps[i] for i in probe], site)
    if not radec or any(p is None for p in radec):
        safe_print(f"  [Comet] Horizons gave no position for '{designation}'")
        return None
    ra = np.unwrap(np.radians([p[0] for p in radec]))
    dec = np.array([p[1] for p in radec], dtype=np.float64)
    deg = min(2, len(probe) - 1)
    ra_t = np.degrees(np.polyval(np.polyfit(sec[probe], ra, deg), sec))
    dec_t = np.polyval(np.polyfit(sec[probe], dec, deg), sec)
    try:
        from src.pipeline import _stack_wcs_header
        from src.wcs import WCS
        hdr = _stack_wcs_header(args)
        if hdr is None:
            return None
        w = WCS(hdr, naxis=2)
        px, py = w.all_world2pix(ra_t % 360.0, dec_t, 0)
    except Exception as exc:
        _log.debug("comet ephemeris -> pixels failed: %s", exc)
        return None
    top, left = getattr(args, '_stack_wcs_origin', (0, 0))
    return np.stack([np.asarray(py) + top, np.asarray(px) + left], axis=1)


def _comet_motion_track(final: List[FrameInfo], final_indices: List[int], mem_lum: np.ndarray,
                        star_shifts: List[Any], star_transforms: List[Optional[Any]],
                        verbose: bool = False,
                        expect: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
    """Find the comet as the object that moves against the stars, and its motion.

    The earliest and latest ~1/6 of the frames are averaged in star-aligned
    coordinates and subtracted: the stars cancel and the comet is left as a
    positive (early) and a negative (late) blob. On a real SWAN session the
    brightest extended blob in the reference frame was a bright star, so the
    "nucleus-aligned" stack was aligned on that star. The positions are refined
    as the intensity-weighted centroids of the two lobes, and the comet is then
    assumed to move linearly in time across the session. Returns None when no moving object stands out
    clearly (a slow comet; the per-frame centroid path is used instead).

    ``expect`` (the ephemeris track, ``_comet_ephemeris_track``): the early and late
    lobes are searched only within ``_COMET_EPHEM_RADIUS`` px of where it puts the comet,
    at a lower significance bar; when they are not found there, the ephemeris track is
    used as it is. Unconstrained, on 3I/ATLAS the strongest early/late difference was a
    satellite crossing at 1870 px/h, where the comet moved ~120 px/h.
    """
    n = len(final)
    if n < 6:
        return None
    t = _frame_times(final)
    order = np.argsort(t, kind='stable')
    k = int(np.clip(n // 6, 3, 25))
    early, late = order[:k], order[-k:]

    def _mean(idx) -> Tuple[np.ndarray, np.ndarray]:
        # The warp leaves NaN outside a frame's footprint: average finite pixels and
        # report where every frame covered.
        acc = cnt = None
        for j in idx:
            img = np.asarray(mem_lum[final_indices[j]], dtype=np.float32)
            a = np.asarray(apply_transform(img, shift=star_shifts[j],
                                           transform=star_transforms[j]), dtype=np.float64)
            ok = np.isfinite(a)
            if acc is None:
                acc, cnt = np.zeros_like(a), np.zeros(a.shape, dtype=np.int32)
            acc += np.where(ok, a, 0.0)
            cnt += ok
        return acc / np.maximum(cnt, 1), cnt == len(idx)

    (E, e_ok), (L, l_ok) = _mean(early), _mean(late)
    H, W = E.shape[:2]
    covered = e_ok & l_ok
    # sigma 6: a coma survives it, a star's registration/seeing residual does not.
    # Minus the sigma-100 trend: the sky itself changes between the early and the
    # late frames (twilight, moon, altitude), and on a real SWAN session that
    # gradient's extremes on the frame edge, 2689 px apart, out-scored the comet.
    diff = np.where(covered, E - L, 0.0)
    D = ndimage.gaussian_filter(diff, 6.0) - ndimage.gaussian_filter(diff, 100.0)
    # The telescope was pointed at the comet: search the middle 70% of the field.
    # Within 6% of the edge, on a real SWAN session, a change between the early
    # and late frames near the bottom-right corner (~300 sigma) beat the comet.
    by, bx = int(0.15 * H), int(0.15 * W)
    core = ndimage.binary_erosion(covered, iterations=20)
    core[:by] = core[H - by:] = False
    core[:, :bx] = core[:, W - bx:] = False
    # a peak on the search area's own edge is a cut-off gradient, not an object
    core = ndimage.binary_erosion(core, iterations=10)
    if not core.any():
        return None
    vals = D[core]
    noise = 1.4826 * float(np.median(np.abs(vals - np.median(vals)))) or 1e-12
    te, tl = float(t[early].mean()), float(t[late].mean())
    if expect is not None:
        expect = np.asarray(expect, dtype=np.float64)
        pe_x, pl_x = expect[early].mean(axis=0), expect[late].mean(axis=0)
        # Both lobes, the predicted distance apart: score(p) = min(D(p), -D(p + delta)).
        # A brighter mover elsewhere (a satellite) has one lobe at that spacing, not two;
        # searching each lobe's window on its own took a satellite 44 px from the comet.
        delta = pl_x - pe_x
        late_of = ndimage.shift(D, -delta, order=1, mode='constant', cval=0.0)
        score = np.minimum(D, -late_of)
        yy, xx = np.ogrid[:H, :W]
        near_e = (yy - pe_x[0]) ** 2 + (xx - pe_x[1]) ** 2 <= _COMET_EPHEM_RADIUS ** 2
        score = np.where(covered & near_e, score, -np.inf)
        if not np.isfinite(score).any():
            return None                      # predicted off the frame
        ye, xe = np.unravel_index(int(np.argmax(score)), D.shape)
        yl = int(np.clip(round(ye + delta[0]), 0, H - 1))
        xl = int(np.clip(round(xe + delta[1]), 0, W - 1))
        sig_e, sig_l = float(D[ye, xe]) / noise, -float(D[yl, xl]) / noise
        if verbose:
            safe_print(f"    [Comet] ephemeris-guided search: early {sig_e:.0f} sigma, "
                       f"late {sig_l:.0f} sigma within {_COMET_EPHEM_RADIUS} px of the prediction")
        if min(sig_e, sig_l) < _COMET_EPHEM_MIN_SIGMA:
            # too faint to measure against the stars: the ephemeris alone
            v = (pl_x - pe_x) / (tl - te) if tl > te else np.zeros(2)
            return {'positions': [np.asarray(p) for p in expect], 'early': pe_x, 'late': pl_x,
                    'significance': (sig_e, sig_l), 'velocity': v, 'source': 'ephemeris'}
    else:
        Dm = np.where(core, D, 0.0)
        ye, xe = np.unravel_index(int(np.argmax(Dm)), D.shape)
        yl, xl = np.unravel_index(int(np.argmin(Dm)), D.shape)
        sig_e, sig_l = float(Dm[ye, xe]) / noise, -float(Dm[yl, xl]) / noise
    sep = float(np.hypot(ye - yl, xe - xl))
    if verbose and expect is None:
        safe_print(f"    [Comet] motion search: early peak {sig_e:.0f} sigma at ({xe}, {ye}), "
                   f"late {sig_l:.0f} sigma at ({xl}, {yl}), {sep:.0f} px apart")
    if expect is None and (min(sig_e, sig_l) < _COMET_MOTION_MIN_SIGMA or sep < 4.0):
        return None
    def _lobe_centroid(img: np.ndarray, y0: int, x0: int, r: int = 12) -> np.ndarray:
        y_lo, y_hi = max(0, y0 - r), min(H, y0 + r + 1)
        x_lo, x_hi = max(0, x0 - r), min(W, x0 + r + 1)
        w = np.clip(img[y_lo:y_hi, x_lo:x_hi], 0.0, None)
        if not np.any(w > 0):
            return np.array([float(y0), float(x0)])
        yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
        return np.array([float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())])

    # Intensity-weighted centroids of the two lobes. A peak search on the averages
    # themselves jumped to a compact star a few pixels away.
    pe = _lobe_centroid(D, ye, xe)
    pl = _lobe_centroid(-D, yl, xl)
    if tl <= te:
        return None
    v = (pl - pe) / (tl - te)
    positions = [pe + v * (t[j] - te) for j in range(n)]
    return {'positions': positions, 'early': pe, 'late': pl,
            'significance': (sig_e, sig_l), 'velocity': v,
            'source': 'motion' if expect is None else 'motion+ephemeris'}


# A moving object must stand this far above the noise of the early-minus-late
# difference, at both ends, to be taken as the comet.
_COMET_MOTION_MIN_SIGMA = 10.0
# With an ephemeris: search this close to the predicted early / late positions (px; WCS and
# Horizons agree to well under this), and accept a lower significance there.
_COMET_EPHEM_RADIUS = 60
_COMET_EPHEM_MIN_SIGMA = 5.0
# The fallback's tracked object must move at least this far against the stars
# over the session (in star-aligned pixels) to be taken as the comet.
_COMET_STATIONARY_PX = 2.0


def run_comet_registration_phase(
    final: List[FrameInfo],
    final_indices: List[int],
    best_idx: int,
    ref_lum: np.ndarray,
    mem_lum: np.ndarray,
    H: int,
    W: int,
    args: argparse.Namespace,
    stats: ProcessingStats,
    star_shifts: Optional[List[Any]] = None,
    star_transforms: Optional[List[Optional[Any]]] = None,
) -> Tuple[List[Tuple[float, float]], List[Optional[Any]], Dict[str, Any]]:
    """Compute per-frame registration shifts aligned on a comet nucleus.

    With the star registration (``star_shifts``/``star_transforms``), the comet
    is found by its motion against the stars (``_comet_motion_track``) and each
    frame keeps its own rotation correction (``_comet_frame_transform``); the
    per-frame centroid search below is the fallback when nothing clearly moves.

    Instead of aligning on the star field, this tracks the brightest extended
    blob (comet nucleus) in each frame relative to the reference frame.

    Supports:
        - DoG-based nucleus detection (more robust than simple Gaussian blur).
        - Manual seed via args.comet_xy (X,Y string parsed to floats).
        - Frame-to-frame predicted position tracking within search_radius.
        - Optional affine (rotation+scale) correction via args.comet_affine.
        - Tail position angle estimation stored in returned dither_info.
        - Ephemeris-aided tracking via args.comet_designation.
        - Trailing warning when angular velocity x exptime > 1 pixel.

    Returns:
        (shifts, transforms, comet_dither_info)
    """
    search_radius = float(getattr(args, 'comet_search_radius', 50.0))

    # --- Parse manual seed (--comet-xy X,Y) ---
    ref_seed = None
    comet_xy_str = getattr(args, 'comet_xy', None)
    if comet_xy_str:
        try:
            parts = str(comet_xy_str).split(',')
            cx_user = float(parts[0].strip())
            cy_user = float(parts[1].strip())
            # CLI gives (X=col, Y=row) -> seed is (row, col)
            ref_seed = (cy_user, cx_user)
            safe_print(f"  [Comet] Using manual seed: X={cx_user:.1f}, Y={cy_user:.1f}")
        except Exception as _e:
            safe_print(f"  [Comet] WARNING: could not parse --comet-xy '{comet_xy_str}': {_e}")

    # --- Ephemeris-aided tracking ---
    eph_track = None
    comet_designation = getattr(args, 'comet_designation', None)
    if comet_designation:
        safe_print(f"  [Comet] Fetching ephemeris for '{comet_designation}'...")
        eph_track = _comet_ephemeris_track(final, args, comet_designation)
        if eph_track is not None:
            safe_print("  [Comet] Ephemeris track mapped onto the stack (JPL Horizons + WCS)")

    print("  [Comet] Locating nucleus in reference frame...")
    # Find the reference frame index in final
    try:
        ref_j = next(j for j, orig_idx in enumerate(final_indices) if orig_idx == best_idx)
    except StopIteration:
        ref_j = 0

    rotation_aware = (star_shifts is not None and star_transforms is not None
                      and len(star_shifts) == len(final) and len(star_transforms) == len(final))
    motion = None
    if rotation_aware and ref_seed is None:
        try:
            motion = _comet_motion_track(final, final_indices, mem_lum, star_shifts,
                                         star_transforms, getattr(args, 'verbose', False),
                                         expect=eph_track)
        except Exception as _me:
            safe_print(f"  [Comet] WARNING: motion search failed ({_me}); "
                       f"using the per-frame nucleus search")
            motion = None
    if motion is not None:
        pos = motion['positions']
        ref_cy, ref_cx = (float(v) for v in _aligned_to_raw_yx(
            pos[ref_j], star_transforms[ref_j], star_shifts[ref_j]))
        vy, vx = motion['velocity']
        _how = {'ephemeris': "Placed by its ephemeris (too faint to measure against the stars)",
                'motion+ephemeris': "Found by its motion, where its ephemeris puts it",
                }.get(motion.get('source'), "Found by its motion against the stars")
        print(f"  [Comet] {_how}: nucleus ({ref_cx:.1f}, {ref_cy:.1f}) "
              f"in the reference, moving {float(np.hypot(vy, vx)) * 3600:.0f} px/h")
        tail_pa_deg = find_comet_tail_pa(ref_lum, ref_cy, ref_cx)
        shifts_m: List[Tuple[float, float]] = []
        transforms_m: List[Optional[Any]] = []
        centroids_m: List[Optional[Tuple[float, float]]] = []
        for j in range(len(final)):
            d = np.asarray(pos[j]) - np.asarray(pos[ref_j])
            sh, tf = _comet_frame_transform(star_transforms[j], star_shifts[j], d)
            shifts_m.append(sh)
            transforms_m.append(tf)
            ry, rx = _aligned_to_raw_yx(pos[j], star_transforms[j], star_shifts[j])
            centroids_m.append((float(ry), float(rx)))
        mags = [float(np.hypot(*(np.asarray(p) - np.asarray(pos[ref_j])))) for p in pos]
        print(f"  [Comet] Motion over the session: max {max(mags):.1f} px from the reference")
        return shifts_m, transforms_m, {
            'nucleus_y': ref_cy, 'nucleus_x': ref_cx, 'tail_pa_deg': tail_pa_deg,
            'centroids': centroids_m, 'method': 'motion', 'found': True,
            'nucleus_aligned': tuple(float(v) for v in pos[ref_j]),
            'track': np.array([np.asarray(p) - np.asarray(pos[ref_j]) for p in pos]),
        }

    ref_cy, ref_cx = find_comet_centroid(ref_lum, seed=ref_seed, search_radius=search_radius)
    print(f"  [Comet] Reference nucleus centroid: ({ref_cx:.1f}, {ref_cy:.1f})")

    # Estimate tail PA from the reference frame
    tail_pa_deg = find_comet_tail_pa(ref_lum, ref_cy, ref_cx)
    if getattr(args, 'verbose', False):
        safe_print(f"  [Comet] Estimated tail PA: {tail_pa_deg:.1f} deg")

    shifts: List[Tuple[float, float]] = [(0.0, 0.0)] * len(final)
    transforms: List[Optional[Any]] = [None] * len(final)
    # Store per-frame centroids for affine post-correction
    centroids: List[Optional[Tuple[float, float]]] = [None] * len(final)
    centroids[ref_j] = (ref_cy, ref_cx)

    use_affine = getattr(args, 'comet_affine', False) and HAS_SKIMAGE_TRANSFORM

    def _register_comet(j: int, orig_idx: int) -> Tuple[int, Tuple[float, float], Optional[Tuple[float, float]]]:
        if orig_idx == best_idx or getattr(args, 'no_registration', False):
            return j, (0.0, 0.0), (ref_cy, ref_cx)
        lum = np.array(mem_lum[orig_idx])
        # Predicted seed: previous shift extrapolated linearly (use ref centroid displaced)
        pred_seed = None
        if j > 0 and centroids[j - 1] is not None:
            prev_cy, prev_cx = centroids[j - 1]
            # Extrapolate linearly: keep same position as last known
            pred_seed = (prev_cy, prev_cx)
        elif ref_seed is not None:
            pred_seed = ref_seed
        cy, cx = find_comet_centroid(lum, seed=pred_seed, search_radius=search_radius)
        sy = ref_cy - cy
        sx = ref_cx - cx
        return j, (sy, sx), (cy, cx)

    print(f"  [Comet] Tracking nucleus in {len(final)} frames...")
    # Process sequentially to allow linear seed extrapolation
    for j, orig_idx in enumerate(progress_bar(
            final_indices, total=len(final), desc="  Comet tracking",
            unit="frame", disable=progress_disabled(getattr(args, 'verbose', False)))):
        j_result, shift_val, centroid_val = _register_comet(j, orig_idx)
        shifts[j] = shift_val
        centroids[j] = centroid_val
        if getattr(args, 'verbose', False):
            sy, sx = shift_val
            safe_print(
                f"    {os.path.basename(final[j].path)}: "
                f"comet shift=({sx:+.1f}, {sy:+.1f}) px"
            )

    # --- Optional affine correction around nucleus ---
    if use_affine:
        safe_print("  [Comet] Computing affine (rotation+scale) corrections per frame...")
        ref_stars = None
        try:
            from src.quality import detect_stars_auto
            ref_stars = detect_stars_auto(ref_lum, float(np.std(ref_lum)))
        except Exception:
            _log.debug("run_comet_registration_phase: ignored error", exc_info=True)

        if ref_stars is not None and len(ref_stars) >= 3:
            for j, orig_idx in enumerate(final_indices):
                if orig_idx == best_idx:
                    continue
                try:
                    lum = np.array(mem_lum[orig_idx]).astype(np.float32)
                    from src.quality import detect_stars_auto
                    frame_stars = detect_stars_auto(lum, float(np.std(lum)))
                    if frame_stars is not None and len(frame_stars) >= 3:
                        sy, sx = shifts[j]
                        affine_tf = match_stars_affine(ref_stars, frame_stars,
                                                       initial_shift=(sy, sx))
                        if affine_tf is not None:
                            transforms[j] = affine_tf
                except Exception as _ae:
                    _log.debug("Comet affine failed for frame %d: %s", j, _ae)
        else:
            safe_print("  [Comet] Not enough stars for affine correction — using translation only")

    track = None
    if rotation_aware and not use_affine:
        # Same composition as the motion path, from the per-frame centroids: each
        # frame keeps its own star rotation correction.
        from src.transparency import to_aligned_yx
        ref_al = to_aligned_yx(np.array(centroids[ref_j]), star_transforms[ref_j],
                               star_shifts[ref_j])
        track = []
        for j in range(len(final)):
            if centroids[j] is None:
                continue
            al = to_aligned_yx(np.array(centroids[j]), star_transforms[j], star_shifts[j])
            shifts[j], transforms[j] = _comet_frame_transform(
                star_transforms[j], star_shifts[j], al - ref_al)
            track.append(al - ref_al)
        track = np.array(track) if track else None
        # Without a seed or an ephemeris this search takes the brightest compact
        # blob. When it does not move against the stars it is a star (C/2024 J3,
        # too faint for the motion search: a star at (2503, 1862) was "tracked"),
        # or a comet too slow to need its own alignment: either way the star
        # stack is the answer, not a comet stack built around a star.
        if (ref_seed is None and eph_track is None and track is not None
                and len(track) and float(np.max(np.hypot(track[:, 0], track[:, 1])))
                < _COMET_STATIONARY_PX):
            safe_print("  [Comet] WARNING: no comet found -- nothing moves against the stars "
                       f"(the brightest object, at ({ref_cx:.0f}, {ref_cy:.0f}), stays within "
                       f"{_COMET_STATIONARY_PX:.0f} px). No comet stack is written; the "
                       "star-aligned stack holds a slow comet as well. Give its position "
                       "with --comet-xy X,Y to align on it anyway.")
            return list(star_shifts), list(star_transforms), {
                'found': False, 'nucleus_y': ref_cy, 'nucleus_x': ref_cx,
                'tail_pa_deg': None, 'centroids': centroids, 'track': track,
                'nucleus_aligned': None,
            }

    shift_mags = [np.sqrt(s[0] ** 2 + s[1] ** 2) for s in shifts]
    print(f"  [Comet] Mean shift: {np.mean(shift_mags):.1f} px, "
          f"max: {np.max(shift_mags):.1f} px")

    comet_dither_info: Dict[str, Any] = {
        'nucleus_y': ref_cy,
        'nucleus_x': ref_cx,
        'tail_pa_deg': tail_pa_deg,
        'found': True,
        'centroids': centroids,
        'track': track,
        'nucleus_aligned': (tuple(float(v) for v in ref_al)
                            if rotation_aware and not use_affine else (ref_cy, ref_cx)),
    }

    return shifts, transforms, comet_dither_info
