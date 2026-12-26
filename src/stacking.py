"""Stacking algorithms: Lanczos resampling, drizzle combine, sigma-clip combine."""
from __future__ import annotations

import argparse
import os
import tempfile
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from src.cleanup import deregister as _cleanup_deregister
from src.cleanup import register as _cleanup_register
from src.gpu_context import get_gpu
from src.models import Config, FrameInfo, ProcessingStats, RunCancelled, check_cancel
from src.utils import (
    diff_mad_sigma,
    format_time,
    get_logger,
    progress_bar,
    progress_disabled,
    safe_print,
    write_fits,
)

# Optional native (Rust) kernels — graceful degradation to numpy if absent.
try:
    import astro_native as _native
    HAS_NATIVE = True
except Exception:
    _native = None
    HAS_NATIVE = False

_log = get_logger()


def _native_usable(data: np.ndarray) -> bool:
    """The native combine kernels require a C-contiguous float32 (N,H,W,C) view.
    A non-matching array (wrong dtype / non-contiguous) falls back to numpy."""
    if getattr(data, 'decodes', False):     # frame_store.HalfFloatStack: reads are float32 blocks
        return HAS_NATIVE
    return (HAS_NATIVE and data.ndim == 4 and data.dtype == np.float32
            and data.flags['C_CONTIGUOUS'])


def _half_stack_wanted(args, quality_maps, n_final: int, displacement_fields) -> bool:
    """Hold the aligned stack as float16 (``frame_store.HalfFloatStack``)? Yes on the default
    path -- the fused native patch-weighted sigma-clip combine, then proper coadd and the
    noise validation, all of which read it in decoded float32 blocks -- unless
    ``--aligned-stack full``. Local normalisation is subtracted while decoding
    (``HalfFloatStack.background``). The other combines, the moving-object search and the
    GPU coadd take the stack as one float32 array and keep it, as do frames with a
    displacement field when the native kernel cannot warp them. The choice never depends
    on where the stack is placed, so RAM and disk give the same bits."""
    if getattr(args, 'aligned_stack', 'half') != 'half':
        return False
    from src.registration import native_field_warp
    return bool(HAS_NATIVE
                and hasattr(_native, 'patch_weighted_sigma_combine_fast')
                and args.stack_method in ('sigma_clip', 'winsorized')
                and quality_maps is not None and len(quality_maps) == n_final
                and (displacement_fields is None or native_field_warp())
                and not getattr(args, 'moving_objects', False)
                and not getattr(args, 'moving_objects_stack', False)
                and not getattr(args, 'gpu_coadd', False))


# Row bands for combining a disk-backed aligned stack: each band of every frame
# is read into RAM with one sequential read per frame, then combined in memory.
_BAND_BYTES = 1.5e9


def _combine_in_bands(stack: np.ndarray, combine, args, label: str) -> np.ndarray:
    """``combine(block, r0)`` over row bands of ``stack`` (N, H, W, C), or in one
    call when the stack is in RAM.

    A disk-backed aligned stack larger than RAM was combined in one native call
    over the memmap: on an 849-frame session (60 GB aligned stack, 64 GB of RAM)
    that call ran 5.5 min with no output while the machine paged at ~400k
    pages/s -- on a smaller machine it looked hung. Band by band, each frame's
    rows are one contiguous read, progress is reported and Cancel is honoured.
    ``combine`` must be per-pixel (the band's first row is passed as ``r0`` for
    position-dependent weights), so the result is identical to one call.
    """
    half = getattr(stack, 'decodes', False)     # frame_store.HalfFloatStack: always in bands,
    if not half and not isinstance(stack, np.memmap) and not getattr(stack, 'on_disk', False):
        return combine(stack, 0)                         # (half: each decoded to float32 first)
    N, H, W, C = stack.shape
    rows = int(max(1, min(H, _BAND_BYTES // max(N * W * C * 4, 1))))
    out = np.empty((H, W, C), dtype=np.float32)
    from src.ui_events import get_ui_events
    ui = get_ui_events()
    n_bands = (H + rows - 1) // rows
    t0 = time.time()
    for b, r0 in enumerate(range(0, H, rows)):
        ev = getattr(args, '_cancel_event', None)
        if ev is not None and ev.is_set():
            raise RunCancelled("cancelled during stacking")
        r1 = min(H, r0 + rows)
        block = stack.read_band(r0, r1) if half else np.ascontiguousarray(stack[:, r0:r1])
        out[r0:r1] = combine(block, r0)
        del block
        ui.progress(label, b + 1, n_bands)
        if b == 0 or (b + 1) % max(1, n_bands // 10) == 0 or b + 1 == n_bands:
            el = time.time() - t0
            safe_print(f"    {label}: {r1}/{H} rows ({format_time(el)}, "
                       f"~{format_time(el / (b + 1) * (n_bands - b - 1))} left)")
    return out


def lacosmic_noise_model(img: np.ndarray):
    """Per-channel ``(a, b)`` for ``noise^2 = a + b * max(level, 0)``, measured from
    the frame: sky sigma from the MAD of lag-4 pixel differences (lag 4 clears the
    debayer's neighbour correlation), Poisson growth above sky referenced to a
    near-zero floor (the 0.1th percentile) so ``b = sigma^2 / (sky - floor)``.

    The fixed default (gain 1 e-/ADU, read noise 6.5 ADU) predicted ~139 ADU on a
    real 20 s Origin sub whose measured noise is ~963, so ``sigclip`` 4.5 was
    really ~0.65 sigma and lacosmic median-replaced ~22% of all pixels -- a 5x5
    median smoothing, not cosmic-ray removal. Returns None for non-RGB input.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        return None
    a, b = [], []
    for c in range(3):
        ch = img[::4, :, c]
        d = (ch[:, 4:] - ch[:, :-4]).astype(np.float64).ravel()
        d = d[np.isfinite(d)]
        sig = diff_mad_sigma(d) if d.size else 0.0
        sub = img[::4, ::4, c].astype(np.float64)
        sub = sub[np.isfinite(sub)]
        if sub.size == 0 or not sig > 0:
            sig, sky, floor = 1.0, 0.0, 0.0
        else:
            sky = float(np.median(sub))
            floor = float(np.percentile(sub, 0.1))
        bb = sig * sig / max(sky - floor, sig)
        a.append(max(sig * sig - bb * max(sky, 0.0), 0.0))
        b.append(bb)
    return a, b


def lacosmic_reject(img: np.ndarray, sigclip: float = 4.5, objlim: float = 5.0,
                    gain: Optional[float] = None, readnoise: Optional[float] = None) -> np.ndarray:
    """L.A.Cosmic-style cosmic ray rejection for a single RGB frame.

    Implements a simplified version of the Laplacian edge detection algorithm
    (van Dokkum 2001) adapted for debayered RGB data.  Works per-channel so
    single-channel cosmic ray hits (the common case for OSC sensors) are
    detected and cleaned independently.

    Algorithm:
      1. Convolve channel with a 3x3 Laplacian kernel — cosmic rays produce
         a sharp positive spike in the fine-structure image.
      2. Build a Poisson + read-noise model: noise = sqrt(signal/gain + (RN/gain)²).
      3. Normalise the Laplacian by the noise model to get a detection statistic S.
      4. Reject pixels where S > ``sigclip`` **and** S / median(S, 3x3) > ``objlim``.
         The second condition prevents real compact objects (star cores) from
         being flagged — their Laplacian spike is surrounded by a similarly
         elevated neighbourhood, so the ratio stays below ``objlim``.
      5. Replace flagged pixels with the 5x5 local median.

    Args:
        img: Calibrated, debayered float32 RGB frame (H, W, 3).
        sigclip: Detection threshold in units of the per-pixel noise model
                 (default 4.5 — conservative to avoid touching star cores).
        objlim: Minimum ratio of S to local-median(S) required for CR flagging
                (default 5.0).  Increase to flag only sharper spikes.
        gain, readnoise: a fixed noise model (e-/ADU and ADU). Default None:
              measure it from the frame (``lacosmic_noise_model``). The old
              fixed default (1.0, 6.5) underestimated real Origin noise ~7x and
              turned this into a smoothing filter -- pass both to get it back.

    Returns:
        Cleaned float32 RGB image with cosmic rays replaced by local median.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        return img
    model = None
    if gain is None or readnoise is None:
        model = lacosmic_noise_model(img)
        gain, readnoise = 1.0, 6.5           # unused when model is set

    if HAS_NATIVE and img.dtype == np.float32 and img.flags['C_CONTIGUOUS']:
        try:
            if model is not None:
                return _native.lacosmic_reject_native(
                    img, float(sigclip), float(objlim), 1.0, 6.5,
                    [float(v) for v in model[0]], [float(v) for v in model[1]])
            return _native.lacosmic_reject_native(
                img, float(sigclip), float(objlim), float(gain), float(readnoise))
        except Exception as exc:
            _log.debug("native lacosmic_reject failed (%s); using numpy", exc)

    result = img.astype(np.float32, copy=True)
    lap_kernel = np.array([[0.0, -1.0, 0.0],
                           [-1.0,  4.0, -1.0],
                           [0.0, -1.0, 0.0]], dtype=np.float64)
    rn_term = (readnoise / gain) ** 2
    total_fixed = 0

    for c in range(3):
        ch = img[:, :, c].astype(np.float64)

        # Fine-structure image via Laplacian — keep only positive spikes
        fine = ndimage.convolve(ch, lap_kernel, mode='reflect')
        fine = np.clip(fine, 0.0, None)

        # Local median for signal estimate (5x5) and noise model
        med5 = ndimage.median_filter(ch, size=5)
        if model is not None:
            noise = np.sqrt(model[0][c] + model[1][c] * np.maximum(med5, 0.0))
        else:
            noise = np.sqrt(np.maximum(med5, 0.0) / gain + rn_term)
        noise = np.maximum(noise, 1e-6)

        # Normalised detection statistic
        S = fine / (2.0 * noise)  # factor of 2: Laplacian amplifies noise by ~2

        # Object rejection: local median of S in 3x3 neighbourhood
        S_med = ndimage.median_filter(S, size=3)
        ratio = S / np.maximum(S_med, 1e-6)

        mask = (S > sigclip) & (ratio > objlim)
        n_cr = int(np.sum(mask))
        if n_cr > 0:
            result[:, :, c][mask] = med5[mask].astype(np.float32)
            total_fixed += n_cr
            _log.debug("lacosmic ch%d: %d cosmic ray pixels replaced", c, n_cr)

    if total_fixed:
        _log.info("lacosmic_reject: replaced %d cosmic ray pixels total", total_fixed)
    return result


# ---------------------------------------------------------------------------
# Memory-bounded helpers for large stacks
# ---------------------------------------------------------------------------

_REJ_MASK_THRESHOLD = 200 * 1024 * 1024  # 200 MB — above this use a disk memmap


def _make_rej_mask(N: int, H: int, W: int, C: int) -> np.ndarray:
    """Allocate a rejection mask, falling back to a disk-backed memmap for large N."""
    total = N * H * W * C  # bool: 1 byte per element
    if total > _REJ_MASK_THRESHOLD:
        path = os.path.join(tempfile.gettempdir(),
                            f'stack_rejmap_{os.getpid()}_{N}x{H}x{W}.dat')
        arr = np.memmap(path, dtype=bool, mode='w+', shape=(N, H, W, C))
        arr._cleanup_path = path  # type: ignore[attr-defined]
        _cleanup_register(path)
        return arr
    return np.zeros((N, H, W, C), dtype=bool)


def _cap_tile_workers(n_workers: int, N: int, tile_size: int, C: int) -> int:
    """Limit tile workers so concurrent tile buffers fit within available RAM.

    Each tile worker holds two (N, tile, tile, C) float32 buffers — the
    input tile and the masked copy inside _sigma_clip_tile.
    """
    per_worker_bytes = N * tile_size * tile_size * C * 4 * 2  # float32, 2 copies
    try:
        import psutil
        avail = psutil.virtual_memory().available
        safe = max(1, int(avail * 0.5 / max(per_worker_bytes, 1)))
    except Exception:
        # psutil absent, or present but its call failed (e.g. a sandboxed
        # CI runner with a broken/partial psutil) -- conservatively allow a
        # 1 GB budget for tile workers either way.
        safe = max(1, (1024 * 1024 * 1024) // max(per_worker_bytes, 1))
    return min(n_workers, safe)


def _tile_grid(H: int, W: int, tile_size: int) -> List[Tuple[int, int, int, int]]:
    """``(y0, y1, x0, x1)`` of every tile of a ``tile_size`` grid over H x W."""
    return [(ty, min(ty + tile_size, H), tx, min(tx + tile_size, W))
            for ty in range(0, H, tile_size) for tx in range(0, W, tile_size)]


def _combine_tiles(data: np.ndarray, tile_size: int, tile_fn, *outs) -> int:
    """Run ``tile_fn`` on every spatial tile of ``data`` (N, H, W, C) in a
    thread pool and write its result(s) into ``outs``.

    ``tile_fn(tile)`` gets a float32 copy of the (N, th, tw, C) tile and
    returns one array per entry of ``outs`` (a bare array for one). A 4-D
    out is a per-frame map (N, H, W, C); 2-D/3-D outs are (H, W[, C]). A
    ``None`` out skips that result. Returns the number of tiles."""
    N, H, W, C = data.shape
    tiles = _tile_grid(H, W, tile_size)

    def _run(coords):
        ty, ty_end, tx, tx_end = coords
        return tile_fn(np.array(data[:, ty:ty_end, tx:tx_end, :], dtype=np.float32))

    n_workers = _cap_tile_workers(min(os.cpu_count() or 4, len(tiles)), N, tile_size, C)
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for (ty, ty_end, tx, tx_end), res in zip(tiles, executor.map(_run, tiles)):
            if not isinstance(res, tuple):
                res = (res,)
            for dest, val in zip(outs, res):
                if dest is None:
                    continue
                if dest.ndim == 4:
                    dest[:, ty:ty_end, tx:tx_end] = val
                else:
                    dest[ty:ty_end, tx:tx_end] = val
    return len(tiles)


def _free_rej_mask(mask: np.ndarray) -> None:
    """Delete a rejection mask and clean up its backing file if disk-based."""
    path = getattr(mask, '_cleanup_path', None)
    if path is not None:
        try:
            if hasattr(mask, '_mmap') and mask._mmap is not None:
                mask._mmap.close()
        except Exception:
            _log.debug("_free_rej_mask: ignored error", exc_info=True)
    del mask
    if path is not None:
        try:
            os.remove(path)
        except Exception:
            _log.debug("_free_rej_mask: ignored error", exc_info=True)
        _cleanup_deregister(path)


def _adaptive_tile_size(N: int, C: int) -> int:
    """Return the largest tile size that keeps one tile's working set in available RAM.

    For large N (e.g. 972 frames) the default 256-pixel tile requires
    N×T²×C×4×2 bytes per worker (float32 tile + masked/sorted copy).
    When that exceeds available RAM every tile triggers OS paging and
    throughput collapses by 10–100×.  This function scales T down until
    one tile fits comfortably, without dropping below 16 px.
    """
    default = Config.TILE_SIZE
    try:
        import psutil
        avail = psutil.virtual_memory().available
        # Budget: 40 % of available RAM for one tile worker's working set
        budget = avail * 0.4
        max_t_sq = budget / max(N * C * 4 * 2, 1)
        max_t = int(max_t_sq ** 0.5)
        # Round down to nearest multiple of 16, min 16, cap at default
        return max(16, (min(default, max_t) // 16) * 16)
    except Exception:
        # psutil absent, or present but its call failed (e.g. a sandboxed
        # CI runner with a broken/partial psutil) -- fall back to the
        # unscaled default tile size either way.
        return default


def _build_wiener_sharpen_kernel(psf: np.ndarray, halo: int,
                                 k: float = Config.DRIZZLE_PSF_WIENER_K,
                                 pad: int = 64) -> np.ndarray:
    """Build a small deconvolution-flavoured resample kernel from a PSF via
    a windowed Wiener inverse filter, instead of using the raw PSF shape.

    Using the raw PSF as a resample/interpolation kernel is wrong: convolving
    an already-PSF-blurred star with the PSF *again* broadens it further
    (two Gaussians of width sigma combine to sigma*sqrt(2)) -- measured
    directly (a synthetic sigma=2px star came out sigma=2.7px through the raw
    PSF, vs sigma=2.0px through Lanczos-3), not just a theoretical concern.
    The frequency-domain Wiener inverse filter ``conj(H)/(|H|^2 + k)``
    (``H`` = PSF's OTF) is the standard regularized approach to (partially)
    undo a known blur; ``k`` controls the aggressiveness/noise tradeoff
    (smaller = sharper but more prone to ringing/noise amplification). The
    inverse filter has unbounded spatial support in principle, so it's
    cropped to the small ``halo`` resample radius and Hann-windowed to tame
    the truncation ringing that a hard crop alone introduces.
    """
    ps = psf.shape[0]
    center_pad = pad // 2
    big = np.zeros((pad, pad))
    half = ps // 2
    big[center_pad - half:center_pad - half + ps,
        center_pad - half:center_pad - half + ps] = psf
    big = np.fft.ifftshift(big)
    H_otf = np.fft.fft2(big)
    W_otf = np.conj(H_otf) / (np.abs(H_otf) ** 2 + k)
    w_spatial = np.fft.fftshift(np.fft.ifft2(W_otf).real)

    taps = 2 * halo + 1
    lo = center_pad - halo
    kernel = w_spatial[lo:lo + taps, lo:lo + taps].copy()
    win1d = np.hanning(taps + 2)[1:-1]  # zero only just past the edge, not at tap 0/taps-1
    kernel *= np.outer(win1d, win1d)
    total = kernel.sum()
    if abs(total) > 1e-9:
        kernel /= total
    return kernel


def build_drizzle_psf_table(psf: np.ndarray, halo: Optional[int] = None,
                            phases: int = Config.DRIZZLE_PSF_PHASES,
                            wiener_k: float = Config.DRIZZLE_PSF_WIENER_K) -> Tuple[np.ndarray, int]:
    """Build a subpixel tap-weight table for ``--drizzle-kernel psf`` from an
    estimated PSF kernel (``src.psf_deconvolution.estimate_psf``'s output).

    The table is built from a Wiener-regularized inverse filter of the PSF
    (``_build_wiener_sharpen_kernel``), not the raw PSF shape -- see that
    function's docstring for why. For each of ``phases x phases`` subpixel
    offsets, bilinearly resamples the small sharpening kernel at that shift
    (``scipy.ndimage.map_coordinates``) and renormalizes the tap set to sum
    to 1, matching ``warp_affine_kernel_table``'s expected flat
    ``(phases, phases, taps, taps)`` layout.

    Returns ``(flat_table, halo)``.
    """
    if halo is None:
        halo = Config.DRIZZLE_PSF_KERNEL_SIZE // 2
    taps = 2 * halo + 1
    psf = np.asarray(psf, dtype=np.float64)
    cropped = _build_wiener_sharpen_kernel(psf, halo, k=wiener_k)

    table = np.zeros((phases, phases, taps, taps), dtype=np.float64)
    tap_idx = np.arange(taps, dtype=np.float64)
    for py in range(phases):
        gy = tap_idx - py / phases
        for px in range(phases):
            gx = tap_idx - px / phases
            grid_y, grid_x = np.meshgrid(gy, gx, indexing='ij')
            tap = ndimage.map_coordinates(cropped, [grid_y, grid_x], order=1,
                                          mode='constant', cval=0.0)
            tsum = tap.sum()
            table[py, px] = tap / tsum if tsum > 1e-12 else tap
    return table.ravel(), halo


def _magic_kernel_1d(x: np.ndarray) -> np.ndarray:
    """Costella's base Magic Kernel: the quadratic B-spline that results
    from convolving a box filter with itself twice more (box*box*box),
    support radius 1.5px. Provably non-negative everywhere (unlike
    Lanczos-3's negative sidelobes), so genuinely ringing-free -- at the
    cost of being softer than Lanczos-3 by construction.

    This is the *base* Magic Kernel, not the sharpened "Magic Kernel Sharp"
    variant -- MKS adds a further small sharpening convolution pass whose
    published coefficients aren't reproduced here; implementing those from
    memory risked a subtly-wrong kernel that looks plausible but isn't the
    real filter, whereas the base kernel's quadratic-B-spline closed form is
    unambiguous and directly verifiable (its taps sum to 1 and match the
    B-spline's own recurrence by construction).
    """
    ax = np.abs(x)
    out = np.zeros_like(ax)
    m1 = ax < 0.5
    m2 = (ax >= 0.5) & (ax < 1.5)
    out[m1] = 0.75 - ax[m1] ** 2
    out[m2] = 0.5 * (1.5 - ax[m2]) ** 2
    return out


def build_magic_kernel_table(halo: int = 2,
                             phases: int = Config.DRIZZLE_PSF_PHASES) -> Tuple[np.ndarray, int]:
    """Build a subpixel tap-weight table for ``--drizzle-kernel magic`` from
    the base Magic Kernel (see ``_magic_kernel_1d``) -- a third fixed-formula
    resample kernel alongside Lanczos-3 (``warp_affine_lanczos3``) and the
    PSF-matched path (``build_drizzle_psf_table``), dispatched through the
    same ``warp_affine_kernel_table`` machinery the PSF-matched path uses
    since a closed-form fixed kernel is exactly the ``phases x phases x taps
    x taps`` shape that machinery already expects -- no new native kernel
    needed. Separable (``wy outer wx``), unlike the PSF-matched table.

    Returns ``(flat_table, halo)``, same layout as ``build_drizzle_psf_table``.
    """
    taps = 2 * halo + 1
    table = np.zeros((phases, phases, taps, taps), dtype=np.float64)
    tap_idx = np.arange(taps, dtype=np.float64)
    for py in range(phases):
        frac_y = py / phases
        wy = _magic_kernel_1d(tap_idx - halo - frac_y)
        for px in range(phases):
            frac_x = px / phases
            wx = _magic_kernel_1d(tap_idx - halo - frac_x)
            tap = np.outer(wy, wx)
            tsum = tap.sum()
            table[py, px] = tap / tsum if tsum > 1e-12 else tap
    return table.ravel(), halo


def _warp_affine_kernel_table_numpy(data: np.ndarray, mat, off, out_h: int, out_w: int,
                                    table: np.ndarray, halo: int, phases: int,
                                    cval: float = 0.0) -> np.ndarray:
    """Numpy mirror of the native ``warp_affine_kernel_table`` Rust kernel --
    per-tap loop vectorised over the whole output image (same pattern as this
    file's other native-kernel numpy fallbacks, e.g. the bilateral filter's).
    Boundary convention matches the Rust kernel exactly: out-of-range taps
    are skipped (not renormalised); ``cval`` only where no in-bounds tap in
    the window had nonzero weight.
    """
    H, W, C = data.shape
    taps = 2 * halo + 1
    tab = np.asarray(table, dtype=np.float64).reshape(phases, phases, taps, taps)
    m00, m01, m10, m11 = mat
    o0, o1 = off

    oy, ox = np.meshgrid(np.arange(out_h, dtype=np.float64),
                         np.arange(out_w, dtype=np.float64), indexing='ij')
    iy = m00 * oy + m01 * ox + o0
    ix = m10 * oy + m11 * ox + o1
    fy, fx = np.floor(iy), np.floor(ix)
    phase_y = np.clip(((iy - fy) * phases).astype(np.int64), 0, phases - 1)
    phase_x = np.clip(((ix - fx) * phases).astype(np.int64), 0, phases - 1)
    base_y = (fy - halo).astype(np.int64)
    base_x = (fx - halo).astype(np.int64)

    acc = np.zeros((out_h, out_w, C), dtype=np.float64)
    any_valid = np.zeros((out_h, out_w), dtype=bool)
    data64 = data.astype(np.float64, copy=False)
    for ty in range(taps):
        yy = base_y + ty
        valid_y = (yy >= 0) & (yy < H)
        yy_c = np.clip(yy, 0, H - 1)
        for tx in range(taps):
            xx = base_x + tx
            valid = valid_y & (xx >= 0) & (xx < W)
            xx_c = np.clip(xx, 0, W - 1)
            w = tab[phase_y, phase_x, ty, tx]
            any_valid |= valid & (w != 0.0)
            wv = np.where(valid, w, 0.0)
            acc += wv[..., np.newaxis] * data64[yy_c, xx_c, :]

    out = np.where(any_valid[..., np.newaxis], acc, cval)
    return out.astype(np.float32)


def warp_affine_psf(data: np.ndarray, mat, off, out_h: int, out_w: int,
                    table: np.ndarray, halo: int, phases: int,
                    cval: float = 0.0) -> np.ndarray:
    """Dispatch to the native ``warp_affine_kernel_table`` kernel, falling
    back to the numpy mirror on any failure (module absent, bad input)."""
    if HAS_NATIVE:
        try:
            return np.asarray(_native.warp_affine_kernel_table(
                np.ascontiguousarray(data, dtype=np.float32),
                [float(mat[0]), float(mat[1]), float(mat[2]), float(mat[3])],
                [float(off[0]), float(off[1])],
                int(out_h), int(out_w),
                np.ascontiguousarray(table, dtype=np.float64),
                int(halo), int(phases), float(cval)))
        except Exception:
            _log.debug("native warp_affine_kernel_table failed; using numpy", exc_info=True)
    return _warp_affine_kernel_table_numpy(data, mat, off, out_h, out_w, table, halo, phases, cval)


def _drizzle_matrix(transform_j: Optional[Any], shift_j: Optional[Tuple[float, float]],
                    top: float, left: float, inv_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """The affine (matrix, offset) drizzle uses to resample one frame:
    ``output[o] = raw[M @ o + off]`` for a drizzle-grid output coordinate
    ``o`` (scipy ``affine_transform``'s convention). Shared by the drizzle
    resample loop and ``iterative_back_projection`` (which also needs the
    *inverse* of this same mapping) -- extracted so both stay exactly in
    sync, no risk of the two independently-derived versions drifting apart.
    """
    crop_offset = np.array([float(top), float(left)])
    if transform_j is not None:
        R = transform_j.params[:2, :2]
        t_xy = transform_j.params[:2, 2]
        t_rowcol = np.array([t_xy[1], t_xy[0]])
        align_offset = -R @ t_rowcol
        M = R * inv_scale
        off = R @ crop_offset + align_offset
    else:
        sy, sx = shift_j if shift_j is not None else (0.0, 0.0)
        M = np.array([[inv_scale, 0.0], [0.0, inv_scale]])
        off = crop_offset - np.array([sy, sx])
    return M, off


def iterative_back_projection(stacked: np.ndarray, mem_rgb: np.ndarray,
                              final_indices: List[int],
                              shifts: List[Tuple[float, float]],
                              transforms: List[Optional[Any]],
                              weights: Optional[np.ndarray],
                              top: float, left: float, drizzle_scale: float,
                              psf: np.ndarray, H: int, W: int, C: int,
                              iters: int = 5, relax: float = Config.IBP_RELAX,
                              verbose: bool = False, cancel_event=None) -> np.ndarray:
    """Refine a drizzle output via iterative back-projection (Irani & Peleg
    1991): forward-simulate what each original frame *should* look like
    given the current super-res estimate, compare to what was actually
    observed, and back-project the residual to correct the estimate.

    Reuses ``_drizzle_matrix`` for the exact same per-frame affine mapping
    drizzle itself used, so the forward-simulate step is a literal inverse of
    the resample that built ``stacked`` in the first place -- not an
    independently-derived approximation of it. PSF blur (``scipy.signal.
    fftconvolve``, same primitive ``psf_deconvolution.py`` uses for
    Richardson-Lucy) is applied identically in both directions since the
    estimated PSF (Moffat/Gaussian) is radially symmetric, so no separate
    transpose kernel is needed.

    Not a replacement for drizzle -- refines its output in place, starting
    from it as the initial estimate.
    """
    from scipy.signal import fftconvolve

    inv_scale = 1.0 / drizzle_scale
    out_h, out_w = stacked.shape[:2]
    n_final = len(final_indices)
    estimate = stacked.astype(np.float64).copy()
    n_workers = min(os.cpu_count() or 4, n_final)
    acc_lock = threading.Lock()

    # Per-frame geometry (M/off/M_inv/off_inv/weight/coverage) depends only on
    # each frame's fixed registration transform, not on the evolving estimate
    # -- compute it once here rather than inside the iteration loop below.
    frame_geom: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    weight_accum = np.zeros((out_h, out_w), dtype=np.float64)
    for j in range(n_final):
        check_cancel(cancel_event, "cancelled during iterative back-projection")
        M, off = _drizzle_matrix(transforms[j], shifts[j], top, left, inv_scale)
        M_inv = np.linalg.inv(M)
        off_inv = -M_inv @ off
        w = float(weights[j]) if weights is not None else 1.0
        coverage = ndimage.affine_transform(
            np.ones((H, W), dtype=np.float64), M, offset=off,
            output_shape=(out_h, out_w), order=1, mode='constant', cval=0.0)
        frame_geom.append((M, off, M_inv, off_inv, w))
        weight_accum += coverage * w
    safe_w = np.where(weight_accum > 1e-6, weight_accum, 1.0)

    for it in range(iters):
        check_cancel(cancel_event, "cancelled during iterative back-projection")
        accum = np.zeros((out_h, out_w, C), dtype=np.float64)

        def _backproject_one(j: int) -> None:
            check_cancel(cancel_event, "cancelled during iterative back-projection")
            M, off, M_inv, off_inv, w = frame_geom[j]

            # Forward-simulate: current estimate (drizzle grid) -> frame j's
            # raw geometry, via the exact inverse of drizzle's own mapping.
            # Reads `estimate` only (fixed for the whole iteration) -- safe
            # to run across frames concurrently.
            sim = np.empty((H, W, C), dtype=np.float64)
            for c in range(C):
                sim[:, :, c] = ndimage.affine_transform(
                    estimate[:, :, c], M_inv, offset=off_inv,
                    output_shape=(H, W), order=3, mode='constant', cval=0.0)
                sim[:, :, c] = fftconvolve(sim[:, :, c], psf, mode='same')

            raw = np.asarray(mem_rgb[final_indices[j]], dtype=np.float64)
            residual = raw - sim

            # Back-project: blur the residual, then warp it forward into the
            # drizzle grid using drizzle's own (raw -> drizzle-grid) mapping.
            back = np.empty((out_h, out_w, C), dtype=np.float64)
            for c in range(C):
                blurred = fftconvolve(residual[:, :, c], psf, mode='same')
                back[:, :, c] = ndimage.affine_transform(
                    blurred, M, offset=off, output_shape=(out_h, out_w),
                    order=3, mode='constant', cval=0.0)

            # accum is shared across frames -- same acc_lock +
            # np.add(..., out=...) pattern _drizzle_one uses for its
            # accumulator (in-place, not `+=`: `+=` inside a closure rebinds
            # the name as a new local instead of mutating the outer one).
            with acc_lock:
                np.add(accum, back * w, out=accum)

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            list(executor.map(_backproject_one, range(n_final)))

        update = accum / safe_w[..., np.newaxis]
        estimate += relax * update
        if verbose:
            safe_print(f"    IBP iter {it + 1}/{iters}: "
                      f"mean|update|={float(np.mean(np.abs(update))):.4f}")

    return estimate.astype(np.float32)


def _sigma_clip_tile(tile: np.ndarray, sigma: float, max_iters: int,
                     weights: Optional[np.ndarray], winsorize: bool,
                     use_mad: bool = True) -> np.ndarray:
    """Process a single spatial tile for sigma-clip combine.

    Uses MAD (Median Absolute Deviation) by default for robust spread
    estimation.  When ``use_mad=False``, uses standard deviation instead
    (equivalent to PixInsight's "Linear Clipping").
    """
    N = tile.shape[0]
    mask = np.ones(tile.shape, dtype=bool)
    # Pre-allocate once; avoids allocating a new float64 array on every iteration.
    # Using float32 throughout also prevents the silent float64 promotion that
    # np.where(mask, tile, np.nan) causes (np.nan is float64).
    masked = tile.astype(np.float32, copy=True)

    for iteration in range(max_iters):
        with np.errstate(all='ignore'):
            if use_mad:
                median = np.nanmedian(masked, axis=0)
                # MAD * 1.4826 is a consistent estimator of std for normal data
                spread = np.nanmedian(np.abs(masked - median[np.newaxis]), axis=0) * 1.4826
                center = median
            else:
                center = np.nanmean(masked, axis=0)
                spread = np.nanstd(masked, axis=0)

        # Fallback to std/mad where spread is zero (constant regions)
        zero_spread = spread < 1e-12
        if np.any(zero_spread):
            with np.errstate(all='ignore'):
                fallback = np.nanstd(masked, axis=0) if use_mad else \
                           np.nanmedian(np.abs(masked - np.nanmedian(masked, axis=0)[np.newaxis]), axis=0) * 1.4826
            spread[zero_spread] = fallback[zero_spread]

        deviation = np.abs(masked - center[np.newaxis])
        new_mask = mask & (deviation <= sigma * spread[np.newaxis])

        # Ensure at least 1 frame survives at every pixel
        surviving = new_mask.sum(axis=0)
        all_rejected = surviving == 0
        if np.any(all_rejected):
            for frame_idx in range(N):
                new_mask[frame_idx][all_rejected] = mask[frame_idx][all_rejected]

        newly_rejected = mask & ~new_mask
        rejected = int(mask.sum() - new_mask.sum())
        total_valid = int(mask.sum())
        mask = new_mask
        masked[newly_rejected] = np.nan
        if rejected == 0:
            break
        # Early stopping: <0.1% change means convergence
        if total_valid > 0 and rejected / total_valid < 0.001:
            break

    if winsorize:
        # Replace outliers with clip boundaries instead of masking to NaN
        # masked already equals np.where(mask, tile, np.nan) at this point
        with np.errstate(all='ignore'):
            if use_mad:
                med_final = np.nanmedian(masked, axis=0)
                spread_final = np.nanmedian(
                    np.abs(masked - med_final[np.newaxis]), axis=0) * 1.4826
                center_final = med_final
            else:
                center_final = np.nanmean(masked, axis=0)
                spread_final = np.nanstd(masked, axis=0)
        spread_final = np.maximum(spread_final, 1e-12)
        upper = center_final + sigma * spread_final
        lower = center_final - sigma * spread_final
        clipped = np.clip(tile, lower[np.newaxis], upper[np.newaxis])
        if weights is not None:
            w = weights[:, np.newaxis, np.newaxis, np.newaxis]
            return (np.sum(clipped * w, axis=0) / np.sum(w)).astype(np.float32)
        return np.mean(clipped, axis=0).astype(np.float32)
    else:
        if weights is not None:
            w = np.where(mask, weights[:, np.newaxis, np.newaxis, np.newaxis], 0.0)
            with np.errstate(all='ignore'):
                total_w = np.sum(w, axis=0)
                total_w[total_w == 0] = 1.0
                result = np.nansum(masked * w, axis=0) / total_w
            np.nan_to_num(result, copy=False, nan=0.0)
            return result.astype(np.float32)
        with np.errstate(all='ignore'):
            result = np.nanmean(masked, axis=0)
        np.nan_to_num(result, copy=False, nan=0.0)
        return result.astype(np.float32)


def _sigma_clip_tile_with_mask(tile: np.ndarray, sigma: float, max_iters: int,
                               weights: Optional[np.ndarray], winsorize: bool,
                               use_mad: bool = True):
    """Like _sigma_clip_tile but also returns the (N, th, tw, C) rejection mask."""
    N = tile.shape[0]
    mask = np.ones(tile.shape, dtype=bool)
    masked = tile.astype(np.float32, copy=True)

    for iteration in range(max_iters):
        with np.errstate(all='ignore'):
            if use_mad:
                median = np.nanmedian(masked, axis=0)
                spread = np.nanmedian(np.abs(masked - median[np.newaxis]), axis=0) * 1.4826
                center = median
            else:
                center = np.nanmean(masked, axis=0)
                spread = np.nanstd(masked, axis=0)
        zero_spread = spread < 1e-12
        if np.any(zero_spread):
            with np.errstate(all='ignore'):
                fallback = np.nanstd(masked, axis=0) if use_mad else \
                           np.nanmedian(np.abs(masked - np.nanmedian(masked, axis=0)[np.newaxis]), axis=0) * 1.4826
            spread[zero_spread] = fallback[zero_spread]
        deviation = np.abs(masked - center[np.newaxis])
        new_mask = mask & (deviation <= sigma * spread[np.newaxis])
        surviving = new_mask.sum(axis=0)
        all_rejected = surviving == 0
        if np.any(all_rejected):
            for frame_idx in range(N):
                new_mask[frame_idx][all_rejected] = mask[frame_idx][all_rejected]
        newly_rejected = mask & ~new_mask
        rejected = int(mask.sum() - new_mask.sum())
        total_valid = int(mask.sum())
        mask = new_mask
        masked[newly_rejected] = np.nan
        if rejected == 0:
            break
        if total_valid > 0 and rejected / total_valid < 0.001:
            break

    rejection_mask = ~mask  # True where rejected

    if winsorize:
        with np.errstate(all='ignore'):
            if use_mad:
                med_final = np.nanmedian(masked, axis=0)
                spread_final = np.nanmedian(np.abs(masked - med_final[np.newaxis]), axis=0) * 1.4826
                center_final = med_final
            else:
                center_final = np.nanmean(masked, axis=0)
                spread_final = np.nanstd(masked, axis=0)
        spread_final = np.maximum(spread_final, 1e-12)
        upper = center_final + sigma * spread_final
        lower = center_final - sigma * spread_final
        clipped = np.clip(tile, lower[np.newaxis], upper[np.newaxis])
        if weights is not None:
            w = weights[:, np.newaxis, np.newaxis, np.newaxis]
            return (np.sum(clipped * w, axis=0) / np.sum(w)).astype(np.float32), rejection_mask
        return np.mean(clipped, axis=0).astype(np.float32), rejection_mask
    else:
        if weights is not None:
            w = np.where(mask, weights[:, np.newaxis, np.newaxis, np.newaxis], 0.0)
            with np.errstate(all='ignore'):
                total_w = np.sum(w, axis=0)
                total_w[total_w == 0] = 1.0
                result = np.nansum(masked * w, axis=0) / total_w
            np.nan_to_num(result, copy=False, nan=0.0)
            return result.astype(np.float32), rejection_mask
        with np.errstate(all='ignore'):
            result = np.nanmean(masked, axis=0)
        np.nan_to_num(result, copy=False, nan=0.0)
        return result.astype(np.float32), rejection_mask


def sigma_clip_combine(data: np.ndarray, sigma: float = 3.0, max_iters: int = 3,
                       weights: Optional[np.ndarray] = None,
                       winsorize: bool = False,
                       use_mad: bool = True,
                       verbose: bool = False,
                       return_mask: bool = False):
    """Combine frames using tiled, optionally winsorized sigma-clip.

    Processes the image in spatial tiles to keep peak memory low.  Uses
    MAD (Median Absolute Deviation) by default; pass ``use_mad=False`` for
    standard-deviation-based clipping (PixInsight "Linear Clipping").

    Args:
        data: Array of shape ``(N, H, W, C)`` (all aligned frames).
        sigma: Rejection threshold in MADs (or std when use_mad=False).
        max_iters: Maximum clipping iterations.
        weights: Optional 1-D array of length N with per-frame quality weights.
        winsorize: If True, clip outliers to boundary instead of rejecting.
        use_mad: If True (default), use MAD for spread; False uses std.
        verbose: Print per-tile progress.
    """
    N, H, W, C = data.shape

    # Native fast path (Rust): per-pixel sigma-clip, row-parallel, streaming the
    # float32 memmap in place (no per-tile copies). Only when a rejection mask is
    # not requested — the mask variant stays on the numpy path.
    if not return_mask and _native_usable(data):
        w32 = weights.astype(np.float32, copy=False) if weights is not None else None
        try:
            result = _native.sigma_clip_combine(
                data, float(sigma), int(max_iters), w32, bool(winsorize), bool(use_mad))
            estimator = 'MAD' if use_mad else 'std'
            mode = 'winsorized' if winsorize else 'reject'
            safe_print(f"    [rust] sigma-clip combine (estimator={estimator}, mode={mode})")
            return result
        except Exception as exc:
            _log.debug("native sigma_clip_combine failed (%s); using numpy", exc)

    tile_size = _adaptive_tile_size(N, C)
    result = np.zeros((H, W, C), dtype=np.float32)
    rej_mask_full = _make_rej_mask(N, H, W, C) if return_mask else None

    def _tile(tile):
        if return_mask:
            return _sigma_clip_tile_with_mask(tile, sigma, max_iters, weights, winsorize, use_mad)
        return _sigma_clip_tile(tile, sigma, max_iters, weights, winsorize, use_mad)

    n_tiles = _combine_tiles(data, tile_size, _tile, result, rej_mask_full)

    if verbose:
        estimator = 'MAD' if use_mad else 'std'
        mode = 'winsorized' if winsorize else 'reject'
        safe_print(f"    Tiled sigma-clip: {n_tiles} tiles of "
                   f"{tile_size}x{tile_size}, estimator={estimator}, mode={mode}")
    if return_mask:
        return result, rej_mask_full
    return result


# Accepted samples a pixel needs before online_sigma_clip_fold_frame starts
# rejecting. Mirrored by ONLINE_CLIP_MIN_SAMPLES in ext/astro_native/src/combine.rs.
ONLINE_CLIP_MIN_SAMPLES = 3.0


def online_sigma_clip_seed_burnin(burn_stack: np.ndarray, coverage: np.ndarray,
                                   sigma: float = 3.0
                                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Seed a running Welford (mean, M2, n_acc) state from a small ``(K,H,W,C)``
    burn-in stack via one MAD-reject pass over the whole window.

    ``K`` is expected small and bounded (e.g. 10 — the streaming stacker's
    burn-in size), not the full session frame count. Part of the online
    (single-pass, frame-at-a-time) sigma-clip combine used by ``--stream``;
    see ``online_sigma_clip_fold_frame`` for the per-frame update this seeds.

    ``coverage`` is ``(K,H,W)`` (>=0.5 = that frame's warp covers this pixel;
    one mask per burn-in frame). A burn-in window mixes several frames' own
    out-of-frame zero-fill regions (large dithers easily reach 100+ px), so
    uncovered samples are excluded from the median/MAD/mean/M2 computation
    entirely — otherwise zero-fill pixels masquerade as real (very dark)
    samples at every frame's border.

    Returns ``(mean, m2, n_acc)`` each ``(H, W, C)`` float64, plus the
    rejected-sample count (summed over all pixels in the burn-in window;
    uncovered samples count as rejected too, since they never became a
    sample).
    """
    if _native_usable(burn_stack):
        try:
            mean, m2, n_acc, n_rej = _native.online_sigma_clip_seed_burnin(
                burn_stack, np.ascontiguousarray(coverage, dtype=np.float32), float(sigma))
            return np.asarray(mean), np.asarray(m2), np.asarray(n_acc), int(n_rej)
        except Exception as exc:
            _log.debug("native online_sigma_clip_seed_burnin failed (%s); using numpy", exc)

    burn_arr = burn_stack.astype(np.float64)
    valid = (coverage >= 0.5)[:, :, :, None]  # (K,H,W,1) -> broadcasts over C
    masked = np.where(valid, burn_arr, np.nan)
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        med = np.nan_to_num(np.nanmedian(masked, axis=0), nan=0.0)
        mad = np.nan_to_num(np.nanmedian(np.abs(masked - med), axis=0), nan=0.0)
    robust_sigma = np.maximum(1.4826 * mad, 1e-6)
    thresh0 = sigma * robust_sigma
    accept = valid & (np.abs(burn_arr - med) <= thresh0)

    # A pixel with zero accepted samples (no burn-in frame covered it — large
    # or drifting dithers can leave 100+ px borders uncovered) is left
    # unseeded (n_acc=0 sentinel) rather than clamped to a phantom
    # (mean=0, n_acc=1) state: `online_sigma_clip_fold_frame` special-cases
    # n_acc<=0 to initialize directly from the first real covered sample
    # instead of accept-testing it against a fabricated near-zero-variance
    # estimate (which would reject every real sample forever).
    accept_count = accept.sum(axis=0).astype(np.float64)
    n_acc = np.where(accept_count > 0, accept_count, 0.0)
    divisor = np.maximum(n_acc, 1.0)
    running_mean = np.where(accept, burn_arr, 0.0).sum(axis=0) / divisor
    m2 = np.where(accept, (burn_arr - running_mean) ** 2, 0.0).sum(axis=0)
    n_rejected = int(np.size(accept) - accept.sum())
    return running_mean, m2, n_acc, n_rejected


def online_sigma_clip_fold_frame(mean: np.ndarray, m2: np.ndarray, n_acc: np.ndarray,
                                  frame: np.ndarray, coverage: np.ndarray,
                                  sigma: float = 3.0) -> int:
    """Fold ONE new frame into a running Welford (mean, M2, n_acc) state.

    Elementwise accept-test + update — no N-samples-per-pixel gather, unlike
    the batch combine kernels; this is the per-frame step a true streaming
    (one-frame-in-memory-at-a-time) stack calls once per accepted frame.
    ``coverage`` (H,W), >=0.5 = covered, matches the shift-coverage mask
    ``LiveStacker`` already computes (live_stack.py): pixels a shift didn't
    fill from within the frame pass through unchanged — not a sample, not a
    rejection either.

    Mutates ``mean``/``m2``/``n_acc`` IN PLACE and returns just the
    rejected-pixel count for this frame (among covered pixels only) — a
    ``--stream`` session calls this once per accepted frame, and at full
    sensor resolution allocating+copying three fresh (H,W,C) float64 arrays
    every time (the previous alloc-and-return contract) was ~1.7GB of
    allocator churn per frame, most of it a pure copy-through of pixels
    the frame doesn't even cover. Caller must not hold another reference to
    ``mean``/``m2``/``n_acc`` expecting the pre-call value.
    """
    if (HAS_NATIVE and mean.ndim == 3 and frame.ndim == 3 and coverage.ndim == 2
            and mean.dtype == np.float64 and m2.dtype == np.float64
            and n_acc.dtype == np.float64 and frame.dtype == np.float32
            and mean.flags['C_CONTIGUOUS'] and m2.flags['C_CONTIGUOUS']
            and n_acc.flags['C_CONTIGUOUS']):
        try:
            n_rej = _native.online_sigma_clip_fold_frame(
                mean, m2, n_acc, np.ascontiguousarray(frame, dtype=np.float32),
                np.ascontiguousarray(coverage, dtype=np.float32), float(sigma))
            return int(n_rej)
        except Exception as exc:
            _log.debug("native online_sigma_clip_fold_frame failed (%s); using numpy", exc)

    x = frame.astype(np.float64)
    covered = (coverage >= 0.5)[:, :, None]
    # n_acc<=0 marks a pixel the burn-in window never covered (see
    # `online_sigma_clip_seed_burnin`); its first real covered sample seeds
    # the state directly instead of being accept-tested against a fabricated
    # zero-variance estimate, which would reject it (and every sample after
    # it) forever.
    unseeded = (n_acc <= 0.0) & covered
    # Below ONLINE_CLIP_MIN_SAMPLES there is no spread to clip against (one
    # sample has m2 = 0, so every later sample failed the test and the pixel
    # froze on a single frame): accept unconditionally until then.
    warming = n_acc < ONLINE_CLIP_MIN_SAMPLES

    var_est = m2 / np.maximum(n_acc, 1.0)
    std_est = np.sqrt(np.maximum(var_est, 1e-12))
    accept = covered & (unseeded | warming | (np.abs(x - mean) <= sigma * std_est))

    n_acc_new = np.where(unseeded, 1.0, n_acc + accept)
    delta = x - mean
    inv_n = 1.0 / np.maximum(n_acc_new, 1.0)
    new_mean = np.where(unseeded, x, np.where(accept, mean + delta * inv_n, mean))
    delta2 = x - new_mean
    new_m2 = np.where(unseeded, 0.0, np.where(accept, m2 + delta * delta2, m2))

    covered_count = int(np.broadcast_to(covered, mean.shape).sum())
    n_rejected = covered_count - int(accept.sum())

    mean[...] = new_mean
    m2[...] = new_m2
    n_acc[...] = n_acc_new
    return n_rejected


def median_combine(data: np.ndarray, verbose: bool = False) -> np.ndarray:
    """Median-combine frames in spatial tiles to bound peak memory.

    ``np.median(data, axis=0)`` over an ``(N, H, W, C)`` stack materialises a
    full sort buffer the size of the whole stack at once.  Processing the image
    in tiles keeps peak memory to roughly one tile-stack, matching the other
    rejection combiners, while producing an identical result.

    Args:
        data: Array of shape ``(N, H, W, C)`` (all aligned frames; usually a memmap).
        verbose: Print tiling summary.
    """
    N, H, W, C = data.shape

    if _native_usable(data):
        try:
            result = _native.median_combine(data)
            safe_print("    [rust] median combine")
            return result
        except Exception as exc:
            _log.debug("native median_combine failed (%s); using numpy", exc)

    tile_size = _adaptive_tile_size(N, C)
    result = np.zeros((H, W, C), dtype=np.float32)

    def _tile(tile):
        return np.median(tile, axis=0).astype(np.float32)

    n_tiles = _combine_tiles(data, tile_size, _tile, result)

    if verbose:
        safe_print(f"    Tiled median: {n_tiles} tiles of "
                   f"{tile_size}x{tile_size}")
    return result


def _percentile_clip_tile(tile: np.ndarray, low: float, high: float,
                          weights: Optional[np.ndarray]) -> np.ndarray:
    """Percentile-clip a single spatial tile."""
    N = tile.shape[0]
    lo = np.percentile(tile, low, axis=0)
    hi = np.percentile(tile, high, axis=0)
    mask = (tile >= lo[np.newaxis]) & (tile <= hi[np.newaxis])

    # Ensure at least 1 frame survives at every pixel
    surviving = mask.sum(axis=0)
    all_rejected = surviving == 0
    if np.any(all_rejected):
        for frame_idx in range(N):
            mask[frame_idx][all_rejected] = True

    masked = np.where(mask, tile, np.nan)
    if weights is not None:
        w = np.where(mask, weights[:, np.newaxis, np.newaxis, np.newaxis], 0.0)
        with np.errstate(all='ignore'):
            total_w = np.sum(w, axis=0)
            total_w[total_w == 0] = 1.0
            result = np.nansum(masked * w, axis=0) / total_w
    else:
        with np.errstate(all='ignore'):
            result = np.nanmean(masked, axis=0)
    np.nan_to_num(result, copy=False, nan=0.0)
    return result.astype(np.float32)


def percentile_clip_combine(data: np.ndarray, low: float = 20.0, high: float = 80.0,
                            weights: Optional[np.ndarray] = None,
                            verbose: bool = False,
                            return_mask: bool = False):
    """Combine frames using percentile clipping rejection.

    Rejects pixels outside the [low, high] percentile range across the
    frame stack at each pixel position, then averages survivors.  This is
    PixInsight's "Percentile Clipping" method.  Works well for small frame
    counts (< 8) where sigma-based estimators are unreliable.

    Args:
        data: Array of shape ``(N, H, W, C)``.
        low: Lower rejection percentile (default 20 — symmetric with high=80).
        high: Upper rejection percentile (default 80).
        weights: Optional 1-D per-frame quality weights.
        verbose: Print summary.
    """
    N, H, W, C = data.shape

    if not return_mask and _native_usable(data):
        w32 = weights.astype(np.float32, copy=False) if weights is not None else None
        try:
            result = _native.percentile_clip_combine(data, float(low), float(high), w32)
            safe_print(f"    [rust] percentile-clip combine ([{low}, {high}])")
            return result
        except Exception as exc:
            _log.debug("native percentile_clip_combine failed (%s); using numpy", exc)

    tile_size = _adaptive_tile_size(N, C)
    result = np.zeros((H, W, C), dtype=np.float32)
    rej_mask_full = _make_rej_mask(N, H, W, C) if return_mask else None

    def _tile(tile):
        tile_result = _percentile_clip_tile(tile, low, high, weights)
        if return_mask:
            lo = np.percentile(tile, low, axis=0)
            hi = np.percentile(tile, high, axis=0)
            return tile_result, ~((tile >= lo[np.newaxis]) & (tile <= hi[np.newaxis]))
        return tile_result

    n_tiles = _combine_tiles(data, tile_size, _tile, result, rej_mask_full)

    if verbose:
        safe_print(f"    Percentile clip: low={low}%, high={high}%, "
                   f"{n_tiles} tiles of {tile_size}x{tile_size}")
    if return_mask:
        return result, rej_mask_full
    return result


def _esd_clip_tile(tile: np.ndarray, max_outliers: int, significance: float,
                   weights: Optional[np.ndarray]) -> np.ndarray:
    """Generalized ESD (Extreme Studentized Deviate) rejection for a tile.

    Iteratively removes the most extreme outlier at each pixel position
    using the Grubbs test statistic, corrected for multiple comparisons via
    the t-distribution.  Better than sigma-clip for small N (< ~10 frames)
    because it accounts for the sample size in the rejection threshold.
    """
    try:
        from scipy import stats as scipy_stats
    except ImportError:
        # Fall back to sigma-clip if scipy unavailable
        return _sigma_clip_tile(tile, 3.0, 3, weights, False, True)

    N = tile.shape[0]
    mask = np.ones(tile.shape, dtype=bool)

    # Precompute Grubbs critical values: lambda(n_eff, i) for each iteration i
    # lambda = (n-1)/sqrt(n) * t / sqrt(n-2+t^2)
    # where t = t_{alpha/(2*n), n-2} (two-tailed, Bonferroni-corrected)
    lambda_lut: dict = {}
    for n_eff in range(3, N + 1):
        for i in range(min(max_outliers, n_eff - 2)):
            n_cur = n_eff - i
            if n_cur <= 2:
                lambda_lut[(n_eff, i)] = np.inf
                continue
            p = significance / (2.0 * n_cur)
            p = min(max(p, 1e-10), 0.4999)
            df = max(n_cur - 2, 1)
            t_crit = scipy_stats.t.ppf(1.0 - p, df=df)
            denom = np.sqrt((n_cur - 2.0 + t_crit ** 2) * n_cur)
            lambda_lut[(n_eff, i)] = (n_cur - 1.0) * t_crit / denom if denom > 0 else np.inf

    for i in range(max_outliers):
        masked = np.where(mask, tile, np.nan)
        with np.errstate(all='ignore'):
            mean = np.nanmean(masked, axis=0)
            std = np.nanstd(masked, axis=0, ddof=1)
        std = np.maximum(std, 1e-12)

        deviation = np.where(mask, np.abs(tile - mean[np.newaxis]) / std[np.newaxis], -1.0)
        max_dev = deviation.max(axis=0)
        most_extreme_idx = deviation.argmax(axis=0)

        n_active = mask.sum(axis=0)  # (th, tw, C)

        # Build per-pixel critical value map from LUT using vectorized indexing
        lam_arr = np.full(N + 1, np.inf)
        for n_c in range(3, N + 1):
            lam_arr[n_c] = lambda_lut.get((n_c, i), np.inf)
        lambda_map = lam_arr[n_active]

        reject = max_dev > lambda_map
        if not np.any(reject):
            break

        # Remove the most extreme frame at each rejected pixel position
        for frame_idx in range(N):
            is_extreme_rejected = (most_extreme_idx == frame_idx) & reject
            mask[frame_idx][is_extreme_rejected] = False

        # Ensure at least 1 frame survives: restore only the least-bad frame
        surviving = mask.sum(axis=0)
        all_gone = surviving == 0
        if np.any(all_gone):
            raw_dev = np.abs(tile - mean[np.newaxis]) / std[np.newaxis]
            best_frame = raw_dev.argmin(axis=0)
            for frame_idx in range(N):
                is_best = (best_frame == frame_idx) & all_gone
                mask[frame_idx][is_best] = True

    masked_final = np.where(mask, tile, np.nan)
    if weights is not None:
        w = np.where(mask, weights[:, np.newaxis, np.newaxis, np.newaxis], 0.0)
        with np.errstate(all='ignore'):
            total_w = np.sum(w, axis=0)
            total_w[total_w == 0] = 1.0
            result = np.nansum(masked_final * w, axis=0) / total_w
    else:
        with np.errstate(all='ignore'):
            result = np.nanmean(masked_final, axis=0)
    np.nan_to_num(result, copy=False, nan=0.0)
    return result.astype(np.float32)


def _esd_lambda_table(N: int, max_outliers: int, significance: float) -> np.ndarray:
    """Grubbs critical-value table λ[(n_active, iteration)] for the native ESD
    kernel. Identical formula to `_esd_clip_tile`; +inf where undefined."""
    from scipy import stats as scipy_stats
    lut = np.full((N + 1, max_outliers), np.inf, dtype=np.float64)
    for n_eff in range(3, N + 1):
        for i in range(min(max_outliers, n_eff - 2)):
            n_cur = n_eff - i
            if n_cur <= 2:
                continue
            p = significance / (2.0 * n_cur)
            p = min(max(p, 1e-10), 0.4999)
            df = max(n_cur - 2, 1)
            t_crit = scipy_stats.t.ppf(1.0 - p, df=df)
            denom = np.sqrt((n_cur - 2.0 + t_crit ** 2) * n_cur)
            lut[n_eff, i] = (n_cur - 1.0) * t_crit / denom if denom > 0 else np.inf
    return lut


def esd_combine(data: np.ndarray, max_outliers: int = 0, significance: float = 0.05,
                weights: Optional[np.ndarray] = None,
                verbose: bool = False,
                return_mask: bool = False):
    """Combine frames using Generalized ESD (Extreme Studentized Deviate) rejection.

    Recommended for small frame counts (< ~15) where sigma-clip's MAD
    estimator is unreliable.  Uses per-pixel Grubbs test with t-distribution
    critical values corrected for multiple comparisons.

    Args:
        data: Array of shape ``(N, H, W, C)``.
        max_outliers: Maximum outliers to remove per pixel (default: N//4).
        significance: Type-I error rate for the ESD test (default: 0.05).
        weights: Optional 1-D per-frame quality weights.
        verbose: Print summary.
    """
    N, H, W, C = data.shape
    if max_outliers <= 0:
        max_outliers = max(1, N // 4)

    if not return_mask and _native_usable(data):
        try:
            lut = _esd_lambda_table(N, max_outliers, significance)  # needs scipy
            w32 = weights.astype(np.float32, copy=False) if weights is not None else None
            result = _native.esd_combine(data, int(max_outliers), lut, w32)
            safe_print(f"    [rust] ESD combine (max_outliers={max_outliers}, "
                       f"significance={significance})")
            return result
        except Exception as exc:
            _log.debug("native esd_combine failed (%s); using numpy", exc)

    tile_size = _adaptive_tile_size(N, C)
    result = np.zeros((H, W, C), dtype=np.float32)
    rej_mask_full = _make_rej_mask(N, H, W, C) if return_mask else None

    def _tile(tile):
        tile_result = _esd_clip_tile(tile, max_outliers, significance, weights)
        if return_mask:
            # Re-compute mask for return: use nanmean+nanstd approach (approx)
            # The ESD mask is expensive to recompute; use a simpler proxy mask
            # based on whether each pixel is outside sigma*std of the result
            with np.errstate(all='ignore'):
                mean_r = np.mean(tile, axis=0)
                std_r = np.std(tile, axis=0)
                std_r = np.maximum(std_r, 1e-12)
                tile_mask = np.abs(tile - mean_r[np.newaxis]) > 3.0 * std_r[np.newaxis]
            return tile_result, tile_mask
        return tile_result

    n_tiles = _combine_tiles(data, tile_size, _tile, result, rej_mask_full)

    if verbose:
        safe_print(f"    ESD: max_outliers={max_outliers}, significance={significance}, "
                   f"{n_tiles} tiles of {tile_size}x{tile_size}")
    if return_mask:
        return result, rej_mask_full
    return result


def _linear_fit_clip_tile(tile: np.ndarray, sigma_low: float, sigma_high: float,
                          max_iters: int, weights: Optional[np.ndarray]) -> np.ndarray:
    """Linear Fit Clipping rejection for a single tile (PixInsight's algorithm).

    Sorts each pixel's per-frame stack ascending (order statistics) and fits
    a straight line to value-vs-rank by least squares. Unlike sigma-clip
    (which compares each sample to the mean/std of the *whole* stack), this
    compares each sample to where it falls on the otherwise near-linear
    sorted-value curve -- real outliers (cosmic rays, satellite trails, a
    single badly-aligned frame) show up as a sudden jump away from that
    curve, which is a robust signal indpendent of whether the per-pixel
    distribution across frames is exactly Gaussian.

    Iterates: refit the line using only currently-accepted ranks, recompute
    the residual sigma from just those points, re-test, repeat up to
    max_iters (or until nothing new is rejected, or until rejecting further
    would leave fewer than 2 survivors at a pixel -- at which point that
    pixel's accepted set is frozen for the rest of the iterations).
    """
    N = tile.shape[0]
    order = np.argsort(tile, axis=0)
    sorted_y = np.take_along_axis(tile, order, axis=0).astype(np.float64)
    x = np.arange(N, dtype=np.float64).reshape((N,) + (1,) * (tile.ndim - 1))

    accepted = ~np.isnan(sorted_y)

    for _ in range(max(1, max_iters)):
        n_acc = accepted.sum(axis=0)
        can_fit = n_acc >= 2
        n_acc_safe = np.maximum(n_acc, 1).astype(np.float64)

        x_masked = np.where(accepted, x, 0.0)
        y_masked = np.where(accepted, sorted_y, 0.0)
        x_mean = x_masked.sum(axis=0) / n_acc_safe
        y_mean = y_masked.sum(axis=0) / n_acc_safe

        dx = np.where(accepted, x - x_mean[np.newaxis], 0.0)
        dy = np.where(accepted, sorted_y - y_mean[np.newaxis], 0.0)
        sxx = np.sum(dx * dx, axis=0)
        sxx = np.where(sxx <= 1e-12, 1.0, sxx)
        sxy = np.sum(dx * dy, axis=0)
        slope = np.where(can_fit, sxy / sxx, 0.0)
        intercept = y_mean - slope * x_mean

        fit = intercept[np.newaxis] + slope[np.newaxis] * x
        resid = sorted_y - fit

        ss = np.where(accepted, resid * resid, 0.0).sum(axis=0)
        denom = np.maximum(n_acc.astype(np.float64) - 1.0, 1.0)
        sigma = np.maximum(np.sqrt(ss / denom), 1e-6)

        violates = accepted & ((resid < -sigma_low * sigma[np.newaxis]) |
                                (resid > sigma_high * sigma[np.newaxis]))
        n_violate = violates.sum(axis=0)
        would_survive = n_acc - n_violate
        apply = can_fit & (n_violate > 0) & (would_survive >= 2)
        if not np.any(apply):
            break
        accepted = accepted & ~(apply[np.newaxis] & violates)

    accepted_orig = np.zeros_like(accepted)
    np.put_along_axis(accepted_orig, order, accepted, axis=0)

    masked_final = np.where(accepted_orig, tile, np.nan)
    if weights is not None:
        w = np.where(accepted_orig, weights[:, np.newaxis, np.newaxis, np.newaxis], 0.0)
        with np.errstate(all='ignore'):
            total_w = np.sum(w, axis=0)
            total_w[total_w == 0] = 1.0
            result = np.nansum(masked_final * w, axis=0) / total_w
    else:
        with np.errstate(all='ignore'):
            result = np.nanmean(masked_final, axis=0)
    np.nan_to_num(result, copy=False, nan=0.0)
    return result.astype(np.float32)


def linear_fit_clip_combine(data: np.ndarray, sigma_low: float = 4.0, sigma_high: float = 2.0,
                            max_iters: int = 5,
                            weights: Optional[np.ndarray] = None,
                            verbose: bool = False,
                            return_mask: bool = False):
    """Combine frames using Linear Fit Clipping rejection (PixInsight's algorithm).

    See `_linear_fit_clip_tile` for the algorithm. Asymmetric thresholds
    (sigma_high tighter than sigma_low by default) match PixInsight's own
    default bias towards rejecting bright outliers (satellite trails, cosmic
    rays, plane trails) more readily than faint ones.

    Args:
        data: Array of shape ``(N, H, W, C)``.
        sigma_low: Rejection threshold for samples *below* the fitted line.
        sigma_high: Rejection threshold for samples *above* the fitted line.
        max_iters: Maximum refit/re-test iterations (default: 5).
        weights: Optional 1-D per-frame quality weights.
        verbose: Print summary.
    """
    N, H, W, C = data.shape

    if not return_mask and _native_usable(data):
        w32 = weights.astype(np.float32, copy=False) if weights is not None else None
        try:
            result = _native.linear_fit_clip_combine(
                data, float(sigma_low), float(sigma_high), int(max_iters), w32)
            safe_print(f"    [rust] linear-fit-clip combine "
                       f"(sigma=[{sigma_low}, {sigma_high}], iters={max_iters})")
            return result
        except Exception as exc:
            _log.debug("native linear_fit_clip_combine failed (%s); using numpy", exc)

    tile_size = _adaptive_tile_size(N, C)
    result = np.zeros((H, W, C), dtype=np.float32)
    rej_mask_full = _make_rej_mask(N, H, W, C) if return_mask else None

    def _tile(tile):
        tile_result = _linear_fit_clip_tile(tile, sigma_low, sigma_high, max_iters, weights)
        if return_mask:
            order = np.argsort(tile, axis=0)
            sorted_y = np.take_along_axis(tile, order, axis=0)
            # Cheap proxy mask for the caller's diagnostics: same rank-based
            # comparison, single-pass (no iteration) -- exact iterated mask
            # isn't recomputed here, matching esd_combine's return_mask note.
            n = tile.shape[0]
            x = np.arange(n, dtype=np.float64).reshape((n,) + (1,) * (tile.ndim - 1))
            y64 = sorted_y.astype(np.float64)
            x_mean = (n - 1) / 2.0
            sxx = np.sum((np.arange(n, dtype=np.float64) - x_mean) ** 2)
            y_mean = y64.mean(axis=0)
            slope = np.sum((x - x_mean) * (y64 - y_mean[np.newaxis]), axis=0) / sxx
            intercept = y_mean - slope * x_mean
            resid = y64 - (intercept[np.newaxis] + slope[np.newaxis] * x)
            sigma = np.maximum(resid.std(axis=0), 1e-6)
            sorted_mask = (resid < -sigma_low * sigma[np.newaxis]) | (resid > sigma_high * sigma[np.newaxis])
            tile_mask = np.zeros_like(sorted_mask)
            np.put_along_axis(tile_mask, order, sorted_mask, axis=0)
            return tile_result, tile_mask
        return tile_result

    n_tiles = _combine_tiles(data, tile_size, _tile, result, rej_mask_full)

    if verbose:
        safe_print(f"    Linear fit clip: sigma=[{sigma_low}, {sigma_high}], "
                   f"iters={max_iters}, {n_tiles} tiles of {tile_size}x{tile_size}")
    if return_mask:
        return result, rej_mask_full
    return result


def _ivw_tile(tile: np.ndarray, noise: np.ndarray, sky: Optional[np.ndarray],
             gain: Optional[float], weights: Optional[np.ndarray],
             return_wsum: bool = False):
    """Inverse-variance-weighted combine for a single tile.

    Per-frame-per-pixel weight = 1 / variance, where variance is the
    per-frame measured background noise (constant across that frame) plus
    an optional per-pixel shot-noise term if a calibrated gain (e-/ADU) is
    supplied. This is the minimum-variance linear unbiased estimator
    (Gauss-Markov) under that noise model -- distinct from the ad-hoc
    multiplicative SNR/FWHM/star-count heuristic in ``--weight-snr`` etc.,
    which has no such optimality property.

    ``return_wsum``: also return the per-pixel summed weight (H,W,C) --
    the Gauss-Markov estimator's own variance is exactly ``1/wsum``, so this
    is the quantity ``ivw_combine(..., return_sigma=True)`` turns into a
    per-pixel uncertainty map.
    """
    tile64 = tile.astype(np.float64)
    noise2 = (noise.astype(np.float64) ** 2)[:, np.newaxis, np.newaxis, np.newaxis]
    if gain is not None and sky is not None:
        sky_b = sky.astype(np.float64)[:, np.newaxis, np.newaxis, np.newaxis]
        shot = np.maximum(tile64 - sky_b, 0.0) / float(gain)
        var = noise2 + shot
    else:
        var = np.broadcast_to(noise2, tile64.shape)
    var = np.maximum(var, 1e-12)
    w = 1.0 / var
    if weights is not None:
        w = w * weights.astype(np.float64)[:, np.newaxis, np.newaxis, np.newaxis]
    wsum = w.sum(axis=0)
    wsum = np.where(wsum <= 0, 1.0, wsum)
    result = (w * tile64).sum(axis=0) / wsum
    if return_wsum:
        return result.astype(np.float32), wsum.astype(np.float64)
    return result.astype(np.float32)


def ivw_combine(data: np.ndarray, noise: np.ndarray, sky: Optional[np.ndarray] = None,
                gain: Optional[float] = None, weights: Optional[np.ndarray] = None,
                verbose: bool = False, return_sigma: bool = False):
    """Combine frames using inverse-noise-variance weighting (Gauss-Markov
    optimal linear combiner, i.e. the "Bayesian" weighted-mean stacking
    method).

    Each frame's contribution to every pixel is weighted by 1/variance
    rather than a fixed per-frame heuristic score. With ``gain`` unset, this
    is a per-frame-constant weight (1/noise^2, ``noise`` from each frame's
    already-measured Phase 1 background sigma) -- still the statistically
    optimal combiner under a per-frame-homoscedastic noise model, and a real
    improvement over ``--weight-noise``'s ad-hoc heuristic. With ``gain``
    (electrons/ADU) and ``sky`` (each frame's background level) both
    supplied, adds a per-pixel Poisson shot-noise term so brighter regions
    (galaxy cores, bright stars) are correctly down-weighted relative to sky
    background in frames where they carry more shot noise -- the fully
    heteroscedastic version.

    This method does not reject outliers -- cosmic rays and satellite/plane
    trails get a (small but nonzero) weight like everything else. Pair it
    with this pipeline's existing per-frame pre-filters
    (``--cosmic-ray-rejection``, ``--trail-reject``), which already run
    before combine, rather than expecting this to substitute for rejection.

    Args:
        data: Array of shape ``(N, H, W, C)``.
        noise: (N,) per-frame background noise sigma (ADU).
        sky: Optional (N,) per-frame background level (ADU); required
            together with ``gain`` for the shot-noise term.
        gain: Optional detector gain (electrons/ADU) for the shot-noise term.
        weights: Optional 1-D per-frame quality multiplier, composed
            multiplicatively with the inverse-variance weight.
        verbose: Print summary.
        return_sigma: When True, also return a per-pixel uncertainty map
            (H, W) -- the Gauss-Markov estimator's own standard error,
            ``1/sqrt(sum_i 1/var_i)``, collapsed across channels by
            averaging their weight sums (one confidence map, not three).
            Tries the native ``ivw_combine_with_sigma`` kernel first (a
            sibling of the plain combine kernel that also emits the
            per-pixel weight sum), falling back to the numpy tiled path
            only on failure -- same dispatch shape as every other kernel in
            this file.
    """
    N, H, W, C = data.shape
    noise32 = np.asarray(noise, dtype=np.float32)
    sky32 = np.asarray(sky, dtype=np.float32) if sky is not None else None
    w32 = weights.astype(np.float32, copy=False) if weights is not None else None

    if return_sigma:
        if _native_usable(data):
            try:
                result, wsum = _native.ivw_combine_with_sigma(
                    data, noise32, sky32, gain if gain is not None else None, w32)
                wsum_px = np.asarray(wsum).mean(axis=-1)  # one confidence map, not per-channel
                sigma = (1.0 / np.sqrt(np.maximum(wsum_px, 1e-12))).astype(np.float32)
                safe_print("    [rust] inverse-variance-weighted combine + uncertainty map")
                return np.asarray(result), sigma
            except Exception as exc:
                _log.debug("native ivw_combine_with_sigma failed (%s); using numpy", exc)

        tile_size = _adaptive_tile_size(N, C)
        result = np.zeros((H, W, C), dtype=np.float32)
        sigma = np.zeros((H, W), dtype=np.float32)

        def _tile_sigma(tile):
            combined, wsum = _ivw_tile(tile, noise32, sky32, gain, weights, return_wsum=True)
            wsum_px = wsum.mean(axis=-1)  # one confidence map, not per-channel
            return combined, (1.0 / np.sqrt(np.maximum(wsum_px, 1e-12))).astype(np.float32)

        n_tiles = _combine_tiles(data, tile_size, _tile_sigma, result, sigma)
        if verbose:
            safe_print(f"    Inverse-variance-weighted: uncertainty map computed "
                       f"({n_tiles} tiles of {tile_size}x{tile_size})")
        return result, sigma

    if _native_usable(data):
        try:
            result = _native.ivw_combine(
                data, noise32, sky32, gain if gain is not None else None, w32)
            safe_print(f"    [rust] inverse-variance-weighted combine"
                       f"{' (+shot noise)' if gain is not None else ''}")
            return result
        except Exception as exc:
            _log.debug("native ivw_combine failed (%s); using numpy", exc)

    tile_size = _adaptive_tile_size(N, C)
    result = np.zeros((H, W, C), dtype=np.float32)

    def _tile(tile):
        return _ivw_tile(tile, noise32, sky32, gain, weights)

    n_tiles = _combine_tiles(data, tile_size, _tile, result)

    if verbose:
        safe_print(f"    Inverse-variance-weighted: "
                   f"{'per-pixel shot noise' if gain is not None else 'per-frame constant'}, "
                   f"{n_tiles} tiles of {tile_size}x{tile_size}")
    return result


_PATCH_FRAME_CHUNK = 64  # frames processed per vectorised batch inside each tile worker


def _grid_sample_axis(n_out: int, offset: float, n_grid: int,
                      full: float) -> Tuple[np.ndarray, np.ndarray]:
    """Corner-aligned bilinear sample coordinates for one axis: output pixel i
    maps to grid coordinate (i+offset)*(n_grid-1)/(full-1) — the same mapping
    scipy zoom(order=1) uses when upsampling a grid to the full frame."""
    scale = (n_grid - 1) / (full - 1.0) if (full > 1.0 and n_grid > 1) else 0.0
    g = np.clip((np.arange(n_out, dtype=np.float64) + offset) * scale,
                0.0, n_grid - 1)
    g0 = np.minimum(g.astype(np.int64), max(n_grid - 2, 0))
    return g0, (g - g0).astype(np.float32)


def patch_weighted_mean_combine(
    mem_aligned: np.ndarray,
    quality_maps: List[np.ndarray],
    global_weights: Optional[np.ndarray] = None,
    rejection_mask: Optional[np.ndarray] = None,
    grid_geom: Optional[Tuple[float, float, float, float]] = None,
) -> np.ndarray:
    """Quality-map-weighted mean combine for per-pixel lucky-imaging stacking.

    Each frame contributes to each output pixel with a weight equal to its
    normalised per-patch quality score at that position, optionally further
    multiplied by the frame's global quality weight.  Pixels that fall in a
    sharp isoplanatic patch of a frame receive more weight than pixels in a
    blurry region of the same frame — exactly the lucky imaging principle
    applied to deep-sky (non-planetary) data.

    Implemented as a tiled, parallel combine matching the pattern used by
    sigma_clip_combine and median_combine.  Each tile reads frames in batches
    of _PATCH_FRAME_CHUNK and accumulates with a vectorised einsum, eliminating
    the per-frame Python loop overhead that dominated runtime for large stacks.

    Args:
        mem_aligned:    (N, H, W, C) float32 memmap of aligned, cropped frames.
        quality_maps:   List of N (H, W) float32 per-pixel quality weight arrays.
                        Must be pre-cropped to match the aligned frame dimensions.
        global_weights: Optional (N,) global per-frame weights (e.g. SNR-based).

    Returns:
        (H, W, C) float32 stacked image.
    """
    N, H, W, C = mem_aligned.shape
    tile_size = Config.TILE_SIZE

    gw = (np.asarray(global_weights, dtype=np.float32)
          if global_weights is not None else None)

    # Coarse-grid mode: quality_maps are (gh, gw) patch grids; sample them
    # bilinearly at full-frame coordinates instead of requiring full-res maps.
    _gtabs = None
    if grid_geom is not None and len(quality_maps) > 0:
        h_full, w_full, top_off, left_off = grid_geom
        gh, gw_ = quality_maps[0].shape
        gy0, gyf = _grid_sample_axis(H, top_off, gh, h_full)
        gx0, gxf = _grid_sample_axis(W, left_off, gw_, w_full)
        _gtabs = (gy0, gyf, gx0, gxf, gh, gw_)

    result = np.zeros((H, W, C), dtype=np.float32)

    tile_coords = _tile_grid(H, W, tile_size)

    def _process_tile(coords):
        ty, ty_end, tx, tx_end = coords
        th, tw = ty_end - ty, tx_end - tx

        acc = np.zeros((th, tw, C), dtype=np.float64)
        wsum = np.zeros((th, tw), dtype=np.float64)

        for start in range(0, N, _PATCH_FRAME_CHUNK):
            end = min(start + _PATCH_FRAME_CHUNK, N)
            F = end - start

            # (F, th, tw, C) float32 — one strided memmap read per chunk
            chunk = np.asarray(mem_aligned[start:end, ty:ty_end, tx:tx_end, :],
                               dtype=np.float32)

            # Per-frame patch weights for this tile: (F, th, tw)
            qstack = np.empty((F, th, tw), dtype=np.float32)
            if _gtabs is not None:
                gy0, gyf, gx0, gxf, gh, gw_ = _gtabs
                y0i = gy0[ty:ty_end]
                y1i = np.minimum(y0i + 1, gh - 1)
                fy = gyf[ty:ty_end][:, None]
                x0i = gx0[tx:tx_end]
                x1i = np.minimum(x0i + 1, gw_ - 1)
                fx = gxf[tx:tx_end][None, :]
                for k, j in enumerate(range(start, end)):
                    g = quality_maps[j]
                    q00 = g[np.ix_(y0i, x0i)]
                    q01 = g[np.ix_(y0i, x1i)]
                    q10 = g[np.ix_(y1i, x0i)]
                    q11 = g[np.ix_(y1i, x1i)]
                    top_v = q00 + (q01 - q00) * fx
                    bot_v = q10 + (q11 - q10) * fx
                    qstack[k] = top_v + (bot_v - top_v) * fy
            else:
                for k, j in enumerate(range(start, end)):
                    qmap = quality_maps[j]
                    if qmap.shape[0] >= ty_end and qmap.shape[1] >= tx_end:
                        qstack[k] = qmap[ty:ty_end, tx:tx_end]
                    else:
                        from scipy.ndimage import zoom as _zoom
                        zoomed = _zoom(qmap, (H / qmap.shape[0], W / qmap.shape[1]), order=1)
                        qstack[k] = np.clip(zoomed[ty:ty_end, tx:tx_end], 0.0, 1.0)

            w = qstack
            if gw is not None:
                w = w * gw[start:end, np.newaxis, np.newaxis]

            if rejection_mask is not None:
                rej = np.asarray(rejection_mask[start:end, ty:ty_end, tx:tx_end, :])
                w = w * (1.0 - rej.mean(axis=3).astype(np.float32))

            # Vectorised weighted sum across the frame dimension.
            # einsum avoids materialising an (F, th, tw, C) float64 intermediate.
            acc  += np.einsum('fhwc,fhw->hwc', chunk.astype(np.float64),
                              w.astype(np.float64))
            wsum += w.astype(np.float64).sum(axis=0)

        safe_denom = np.maximum(wsum[:, :, np.newaxis], 1e-12)
        return coords, (acc / safe_denom).astype(np.float32)

    # Peak per worker per chunk iteration: float64 chunk + float64 w (both copied)
    per_worker_mb = (_PATCH_FRAME_CHUNK * tile_size * tile_size
                     * (C * 8 + 8) * 2) / 1e6
    n_workers = min(os.cpu_count() or 4, len(tile_coords))
    try:
        import psutil
        avail_mb = psutil.virtual_memory().available / 1e6
        n_workers = min(n_workers, max(1, int(avail_mb * 0.5 / per_worker_mb)))
    except Exception:
        # psutil absent, or present but its call failed (e.g. a sandboxed
        # CI runner with a broken/partial psutil) -- assume a 512 MB budget
        # either way.
        n_workers = min(n_workers, max(1, int(512 / per_worker_mb)))

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for coords, tile_result in executor.map(_process_tile, tile_coords):
            ty, ty_end, tx, tx_end = coords
            result[ty:ty_end, tx:tx_end, :] = tile_result

    return result


def _sigma_clip_subband(data: np.ndarray, sigma: float, max_iters: int,
                        weights: Optional[np.ndarray], use_mad: bool) -> np.ndarray:
    """Sigma-clip combine one wavelet subband's (N, sh, sw, 1) coefficient
    stack. Calls the native kernel directly (bypassing ``sigma_clip_combine``'s
    per-call ``[rust] ...`` status print, which would otherwise fire once per
    subband -- tens of times per channel); falls back to the full
    ``sigma_clip_combine`` (numpy path included) on any native failure.
    """
    if _native_usable(data):
        w32 = weights.astype(np.float32, copy=False) if weights is not None else None
        try:
            return np.asarray(_native.sigma_clip_combine(
                data, float(sigma), int(max_iters), w32, False, bool(use_mad)))
        except Exception as exc:
            _log.debug("native sigma_clip_combine (subband) failed (%s); using numpy", exc)
    return sigma_clip_combine(data, sigma=sigma, max_iters=max_iters,
                              weights=weights, winsorize=False, use_mad=use_mad)


def wavelet_combine(mem_aligned: np.ndarray, levels: int = 4, sigma: float = 3.0,
                    max_iters: int = 3, weights: Optional[np.ndarray] = None,
                    use_mad: bool = True, verbose: bool = False) -> np.ndarray:
    """Combine an aligned ``(N, H, W, C)`` stack in the wavelet domain instead
    of pixel space: decompose every frame, sigma-clip-combine each subband's
    coefficients *across frames* (reusing the native ``sigma_clip_combine``
    kernel -- it doesn't care whether its input is pixel values or wavelet
    coefficients), then reconstruct.

    Preserves faint fine-scale structure (nebula filaments) that a
    pixel-domain outlier test can shave off at an aggressive threshold, while
    genuine outliers (cosmic rays, satellite trails) still show up as strong,
    rejectable coefficient spikes at the appropriate subband/position.

    Real cost: decomposes every one of the N frames individually (N wavelet
    transforms per channel, vs. a single transform on the final stack the way
    ``--denoiser wavelet`` post-processing does it) -- slower than the
    pixel-domain combine methods; not a v1 drop-in replacement for them.
    """
    from src import wavelet

    n, h, w, c = mem_aligned.shape
    result = np.zeros((h, w, c), dtype=np.float32)

    for ch in range(c):
        if verbose:
            safe_print(f"  Wavelet combine: channel {ch + 1}/{c}, decomposing {n} frames...")

        # Probe frame 0 to learn this channel's subband structure/shapes
        # (coarsest cA, then (cH,cV,cD) coarsest -> finest -- see
        # wavelet.wavedec2's docstring for the exact ordering; this function
        # only needs internal consistency between the fill and reassembly
        # loops below, not the absolute level numbering).
        probe = wavelet.wavedec2(np.asarray(mem_aligned[0, :, :, ch], dtype=np.float64), levels)
        subband_shapes = [('A', -1, probe[0].shape)]
        for lvl_idx, detail in enumerate(probe[1:]):
            for name, arr in zip(('H', 'V', 'D'), detail):
                subband_shapes.append((name, lvl_idx, arr.shape))

        mmap_paths = []
        mmaps: Dict[Tuple[str, int], np.memmap] = {}
        try:
            for name, lvl_idx, shp in subband_shapes:
                path = os.path.join(tempfile.gettempdir(),
                                    f'wavelet_combine_{os.getpid()}_{ch}_{name}_{lvl_idx}.dat')
                mmap_paths.append(path)
                mmaps[(name, lvl_idx)] = np.memmap(path, dtype='float32', mode='w+',
                                                   shape=(n, shp[0], shp[1]))

            # Decompose every frame once; scatter each subband's coefficients
            # into its (N, sh, sw) memmap column. Each thread writes only its
            # own frame index i across all subband memmaps -- disjoint writes,
            # no lock needed, same reasoning as the drizzle/alignment loops
            # elsewhere in this file.
            def _decompose_one(i: int) -> None:
                plane = np.asarray(mem_aligned[i, :, :, ch], dtype=np.float64)
                coeffs = wavelet.wavedec2(plane, levels)
                mmaps[('A', -1)][i] = coeffs[0]
                for lvl_idx, detail in enumerate(coeffs[1:]):
                    for name, arr in zip(('H', 'V', 'D'), detail):
                        mmaps[(name, lvl_idx)][i] = arr

            n_decompose_workers = min(os.cpu_count() or 4, n)
            with ThreadPoolExecutor(max_workers=n_decompose_workers) as executor:
                list(executor.map(_decompose_one, range(n)))

            # Sigma-clip-combine each subband across frames (native kernel,
            # reused as-is -- a wavelet coefficient array is just another
            # (N, sh, sw, 1) stack to it). Independent per subband -- each
            # worker owns a distinct dict key, combined[] assembled back on
            # the main thread from the (key, array) results.
            def _combine_one(key: Tuple[str, int]) -> Tuple[Tuple[str, int], np.ndarray]:
                mm = mmaps[key]
                data32 = np.ascontiguousarray(mm[:], dtype=np.float32)[..., np.newaxis]
                comb = _sigma_clip_subband(data32, sigma, max_iters, weights, use_mad)
                return key, np.asarray(comb)[..., 0].astype(np.float64)

            combined: Dict[Tuple[str, int], np.ndarray] = {}
            n_combine_workers = min(os.cpu_count() or 4, len(mmaps))
            with ThreadPoolExecutor(max_workers=n_combine_workers) as executor:
                for key, arr in executor.map(_combine_one, list(mmaps.keys())):
                    combined[key] = arr

            new_coeffs: wavelet.Coeffs2D = [combined[('A', -1)]]
            for lvl_idx in range(levels):
                new_coeffs.append((combined[('H', lvl_idx)],
                                   combined[('V', lvl_idx)],
                                   combined[('D', lvl_idx)]))
            recon = wavelet.waverec2(new_coeffs)[:h, :w]
            result[:, :, ch] = recon.astype(np.float32)
        finally:
            mmaps.clear()
            for path in mmap_paths:
                try:
                    os.remove(path)
                except Exception:
                    _log.debug("wavelet_combine: ignored error", exc_info=True)

    return result


# Stack methods run_stacking_phase's patch-weighted combine reproduces: plain
# mean, or a rejection method whose mask it builds before weighting.
_PATCH_WEIGHTED_METHODS = ('mean', 'sigma_clip', 'winsorized', 'percentile', 'esd')


def _imagemm_path(args, out_path: Optional[str]) -> Optional[str]:
    """Where ``--imagemm`` writes for the stack ``out_path``: ``<output>_imagemm.fits``, or, when
    a run stacks several sessions, ``<output>_<session>_imagemm.fits``. The sessions' own stacks
    (``<session>_stack.fits`` in the temp folder) are deleted after the combine, and named after
    ``args.output`` alone every session overwrote the one before."""
    output = getattr(args, 'output', None)
    if not output:
        return None
    base = os.path.splitext(output)[0]
    if out_path and os.path.abspath(out_path) != os.path.abspath(output):
        session = os.path.splitext(os.path.basename(out_path))[0]
        if session.endswith('_stack'):
            session = session[:-len('_stack')]
        base = f'{base}_{session}'
    return base + '_imagemm.fits'


def _imagemm_side_file(args, mem_aligned, pc_stats: dict, coadd: np.ndarray,
                       out_path: Optional[str] = None) -> None:
    """``--imagemm N``: restore the aligned frames jointly (src/imagemm.py) and write the result
    beside the stack as ``<output>_imagemm.fits`` (``--imagemm-scale 2``: on a grid twice as fine).
    The stack itself is never changed, and a failure only costs the side file."""
    iters = int(getattr(args, 'imagemm', 0) or 0)
    out = _imagemm_path(args, out_path)
    if iters <= 0 or not out or not pc_stats.get('frames_psf'):
        return
    _t = time.time()
    try:
        from src import fits_file as _fits
        from src.imagemm import imagemm
        _st = {}
        scale = int(getattr(args, 'imagemm_scale', 1) or 1)
        res = imagemm(mem_aligned, pc_stats['frames_psf'], coadd, iterations=iters,
                      cancel_event=getattr(args, '_cancel_event', None), stats=_st, scale=scale)
        if res is None:
            safe_print("  ImageMM: too few frames with a measured PSF -- no restoration written")
            return
        path = out
        # a multi-session run stacks its sessions before the output folder exists
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        h = _fits.Header()
        h['IMAGEMM'] = (True, 'joint multi-frame restoration (Sukurdeep+ 2025)')
        h['IMMITER'] = (iters, 'maximum MM iterations')
        h['IMMGRP'] = (int(_st.get('groups', 0)), 'seeing groups')
        h['IMMFRM'] = (int(_st.get('frames', 0)), 'frames used')
        h['IMMSCALE'] = (scale, 'pixel grid scale vs the stack')
        h['COMMENT'] = 'ImageMM restoration (deconvolved): not the stack, not for photometry'
        write_fits(_fits.PrimaryHDU(np.transpose(res, (2, 0, 1)).astype(np.float32), h), path)
        safe_print(f"  ImageMM ({format_time(time.time() - _t)}) -> {os.path.basename(path)}")
    except RunCancelled:
        raise
    except Exception as e:
        safe_print(f"  WARNING: ImageMM failed ({e}); the stack is unchanged")


def run_stacking_phase(
    final: List[FrameInfo],
    final_indices: List[int],
    mem_rgb: np.ndarray,
    shifts: List[Tuple[float, float]],
    transforms: List[Optional[Any]],
    H: int,
    W: int,
    C: int,
    args: argparse.Namespace,
    stats: ProcessingStats,
    quality_maps: Optional[List[np.ndarray]] = None,
    displacement_fields: Optional[List[Optional[np.ndarray]]] = None,
    psf_kernel_table: Optional[Tuple[np.ndarray, int, int]] = None,
    psf: Optional[np.ndarray] = None,
    sigma_out: Optional[dict] = None,
    phase_timings: Optional[dict] = None,
    imagemm_output: Optional[str] = None,
    track_known: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray, int, int, int, int]:
    """Align and combine frames into a stacked image.

    Returns (stacked, fits_stacked, top, bottom, left, right).
    fits_stacked is the pre-post-processing copy saved in the FITS file.

    ``psf_kernel_table``: optional ``(flat_table, halo, phases)`` from
    ``build_drizzle_psf_table``, used by drizzle (``drizzle_scale > 1``) when
    ``args.drizzle_kernel == 'psf'``. ``None`` (default, or PSF estimation
    failed upstream) keeps the standard Lanczos-3 drizzle kernel.

    ``imagemm_output``: the stack this call makes (``--imagemm`` names its side file after it);
    ``None`` (the comet stack) writes no ImageMM restoration.

    ``track_known``: called as ``track_known(aligned frames, stack, top, left)`` after the
    moving-object search, while the aligned frames exist (``--field-check``).

    ``psf``: the raw estimated PSF array (not the tap table), used by
    ``iterative_back_projection`` when ``args.super_res_iters > 0``.

    ``sigma_out``: optional dict this function populates in place with
    ``{'sigma': <(H,W) float32 array>}`` when ``args.stack_method == 'ivw'``
    and ``args.uncertainty_map`` is set -- an out-of-band side channel
    (matching the existing ``stats`` object's role) rather than a 7th
    return value, so the two existing call sites in ``pipeline.py`` (main
    and comet-mode) don't both need updating for a feature only one needs.
    """
    from src.registration import apply_transform, calc_common_crop, sample_displacement_field

    check_cancel(getattr(args, '_cancel_event', None), "cancelled during stacking")
    _phase_timings = phase_timings if phase_timings is not None else {}
    n_final = len(final)
    print(f"  Method: {args.stack_method}")
    print(f"  Combining {n_final} frames...")

    # Quality weights
    w_snr   = getattr(args, 'weight_snr',   1.0)
    w_fwhm  = getattr(args, 'weight_fwhm',  1.0)
    w_stars = getattr(args, 'weight_stars', 1.0)
    use_noise_weight = getattr(args, 'weight_noise', False)

    if w_snr != 1.0 or w_fwhm != 1.0 or w_stars != 1.0 or use_noise_weight:
        snr_vals  = np.array([f.metrics.get('snr', 1.0)       for f in final], dtype=np.float64)
        fwhm_vals = np.array([f.metrics.get('fwhm', 0.0)      for f in final], dtype=np.float64)
        star_vals = np.array([f.metrics.get('star_count', 1)  for f in final], dtype=np.float64)

        snr_factor = np.clip(snr_vals / max(snr_vals.max(), 1e-9), 0.01, 1.0)

        fwhm_pos = fwhm_vals[fwhm_vals > 0]
        if len(fwhm_pos):
            fwhm_inv = np.where(fwhm_vals > 0, 1.0 / np.maximum(fwhm_vals, 0.5), 1.0)
            fwhm_factor = np.clip(fwhm_inv / fwhm_inv.max(), 0.01, 1.0)
        else:
            fwhm_factor = np.ones(n_final)

        star_factor = np.clip(star_vals / max(star_vals.max(), 1e-9), 0.01, 1.0)
        weights = (snr_factor ** w_snr) * (fwhm_factor ** w_fwhm) * (star_factor ** w_stars)

        if use_noise_weight:
            brightness = np.array([f.metrics.get('brightness', 1.0) for f in final],
                                   dtype=np.float64)
            noise_est = brightness / np.maximum(snr_vals, 0.001)
            noise_factor = np.clip(noise_est.max() / np.maximum(noise_est, 1e-6), 0.01, 1.0)
            weights *= noise_factor

        weights = np.sqrt(weights / max(weights.max(), 1e-9))
        print(f"  Quality weights (per-component SNR^{w_snr} FWHM^{w_fwhm} stars^{w_stars}"
              f"{' noise' if use_noise_weight else ''}): "
              f"min={weights.min():.3f}, max={weights.max():.3f}, mean={weights.mean():.3f}")
    else:
        scores = np.array([f.metrics.get('score', 1.0) for f in final])
        weights = np.sqrt(scores / max(scores.max(), 1e-9))
        print(f"  Quality weights: min={weights.min():.3f}, max={weights.max():.3f}, "
              f"mean={weights.mean():.3f} (sqrt-compressed)")

    extra_margin_px = 0.0
    if displacement_fields is not None:
        mags = [float(np.abs(f).max()) for f in displacement_fields if f is not None]
        extra_margin_px = max(mags) if mags else 0.0
    top, bottom, left, right = calc_common_crop(shifts, (H, W), transforms=transforms,
                                                extra_margin_px=extra_margin_px)
    stats.output_shape = (bottom - top, right - left)
    stats.cropped_pixels = (H - (bottom - top), W - (right - left))

    # Desktop app: a rough look at the stack now, instead of an empty preview until the combine ends.
    # Not with elastic registration: a rigid warp would misplace the stars it corrected.
    if displacement_fields is None:
        from src.quick_look import publish_quick_look
        publish_quick_look(mem_rgb, final, final_indices, shifts, transforms,
                           (top, bottom, left, right), args)

    drizzle_scale = getattr(args, 'drizzle_scale', 1.0)
    use_aligned_memmap = (drizzle_scale <= 1.0 and
                          args.stack_method in ('median', 'sigma_clip', 'winsorized',
                                                'percentile', 'esd',
                                                'linear_fit', 'ivw', 'wavelet'))
    if args.stack_method == 'wavelet' and drizzle_scale > 1.0:
        safe_print("  WARNING: --stack-method wavelet is not compatible with "
                   "--drizzle-scale > 1 (v1 limitation -- wavelet combine needs the "
                   "batch aligned-stack array drizzle's per-frame resample path "
                   "doesn't build); falling back to sigma_clip for this run.")
        args.stack_method = 'sigma_clip'
    if use_aligned_memmap:
        crop_h, crop_w = bottom - top, right - left
        # RAM when it fits (src/frame_store.py), temp file otherwise; only this
        # process's threads touch it, so no shared memory is needed
        from src.frame_store import FrameStore, announce
        _aligned_store = FrameStore(getattr(args, 'frame_store', 'auto'))
        _half = _half_stack_wanted(args, quality_maps, n_final, displacement_fields)
        mem_aligned, _ = _aligned_store.create('stack_aligned_', 'float16' if _half else 'float32',
                                               (n_final, crop_h, crop_w, C), reserve_mb=2000.0,
                                               frames_ok=_half)
        if _half:
            from src.frame_store import HalfFloatStack
            mem_aligned = HalfFloatStack(mem_aligned)
            import threading as _threading
            _scratch = _threading.local()
        announce(_aligned_store)

        gpu = get_gpu()
        # --local-normalize: each frame's coarse background grid, measured by the worker
        # that warps it (the frame is in hand; reading the stack back cost a full pass)
        _ln_grids = None
        _ln_setting = getattr(args, 'local_normalize', None)
        # None (neither flag): the grids are measured and local_normalize.worth_it decides
        if (_ln_setting or _ln_setting is None) and n_final >= 2:
            from src import local_normalize as _lnorm
            _ln_grids = np.empty((n_final, _lnorm.GRID, _lnorm.GRID, C), np.float32)
        # Without it, each frame's sky level per channel, so the rejection combine sees the
        # frames at one sky. On a twilight or moonrise session most frames sit near one sky
        # and a few far above it: the clip's robust spread comes from the many, so the
        # bright-sky frames land at the rejection threshold and are kept or dropped pixel
        # by pixel by their noise. That made a 71-frame twilight stack (Omega 2025-11-06,
        # sky 25600 -> 12200 ADU) 3x noisier than its frames allow and its stars 5% wider.
        # Local normalization's grids already carry this constant part.
        _sky = (np.full((n_final, C), np.nan, np.float32)
                if _ln_grids is None and n_final >= 2 and Config.STACK_SKY_MATCH else None)

        def _measure_sky(j, frame):
            try:
                s = np.asarray(frame)[::4, ::4]
                for c in range(C):
                    ch = s[..., c]
                    ch = ch[np.isfinite(ch)]
                    _sky[j, c] = np.median(ch) if ch.size else np.nan
            except Exception:
                _log.debug("sky level failed for frame %d", j, exc_info=True)

        def _measure_ln(j, frame):
            try:
                _ln_grids[j] = _lnorm.frame_grid(np.asarray(frame))
            except Exception:
                # a NaN grid makes the step after alignment skip local normalisation with a
                # warning, as a failure there did; it never fails the alignment
                _log.debug("local normalization grid failed for frame %d", j, exc_info=True)
                _ln_grids[j] = np.nan

        def _align_one(j):
            check_cancel(getattr(args, '_cancel_event', None), "cancelled during alignment")
            with gpu.stream_context():
                # a view, not a copy: the native warp reads the frame store in place and
                # writes straight into this frame's slot of the aligned stack (two 70 MB
                # copies and two fresh, OS-zero-filled allocations less per frame)
                rgb = np.asarray(mem_rgb[final_indices[j]])
                lf = (displacement_fields[j]
                      if displacement_fields is not None and j < len(displacement_fields)
                      else None)
                # only the crop is warped (the rest is discarded)
                if _half:
                    # warp into this thread's float32 buffer, then store it as float16
                    buf = getattr(_scratch, 'buf', None)
                    if buf is None:
                        buf = _scratch.buf = np.empty((crop_h, crop_w, C), np.float32)
                    apply_transform(rgb, shift=shifts[j], transform=transforms[j], local_field=lf,
                                    crop=(top, bottom, left, right), out=buf)
                    if _ln_grids is not None:          # before write_frame overwrites buf
                        _measure_ln(j, buf)
                    if _sky is not None:
                        _measure_sky(j, buf)
                    mem_aligned.write_frame(j, buf)
                    return
                apply_transform(rgb, shift=shifts[j], transform=transforms[j], local_field=lf,
                                crop=(top, bottom, left, right), out=mem_aligned[j])
                if _ln_grids is not None:
                    _measure_ln(j, mem_aligned[j])
                if _sky is not None:
                    _measure_sky(j, mem_aligned[j])

        from src.registration import HAS_NATIVE as _warp_native
        from src.registration import native_field_warp
        # Frames with a displacement field that the native kernel cannot warp
        _slow_fields = displacement_fields is not None and not native_field_warp()
        # VRAM caps workers only when the GPU really warps (no native kernel for the
        # frames); the native warp runs on the CPU with --use-gpu too.
        _gpu_warps = gpu.active and (not _warp_native or _slow_fields)
        n_align = (min(gpu.max_gpu_workers(Config.GPU_ALIGN_WORKER_MB,
                                           Config.GPU_VRAM_RESERVE_MB), n_final)
                   if _gpu_warps else min(os.cpu_count() or 4, n_final))
        # Cap alignment workers by the private memory each one allocates while
        # available RAM is short. A frame-store view (memmap / RAM array) is read in
        # place and the native warp writes straight into the slot, so a worker then
        # holds almost nothing; counting a source + warped frame regardless cut a
        # disk-backed run to 4 workers once Phase 1's memmap pages filled the cache.
        # The compressed store returns a fresh decompressed frame; the GPU and
        # non-native paths build the warped crop before copying it in.
        try:
            import psutil as _ps

            from src.registration import _native as _reg_native_mod
            _avail_mb = _ps.virtual_memory().available / 1e6
            _src_view = isinstance(mem_rgb, np.ndarray)
            _warp_into = (not _gpu_warps and not _slow_fields
                          and hasattr(_reg_native_mod, 'warp_affine_lanczos3_into')
                          and isinstance(mem_aligned, np.ndarray))
            _src_mb  = 0.0 if _src_view else H * W * C * 4 / 1e6
            _crop_mb = 0.0 if _warp_into else crop_h * crop_w * C * 4 / 1e6
            _per_align_mb = _src_mb + _crop_mb + 64          # +64 MB headroom
            _safe = max(1, int(_avail_mb * 0.6 / _per_align_mb))
            if _safe < n_align:
                n_align = _safe
        except Exception:
            _log.debug("run_stacking_phase: ignored error", exc_info=True)
        from src.registration import HAS_NATIVE as _reg_native
        if _reg_native:
            safe_print("    [rust] Lanczos-3 warp (per-frame alignment)")
        _t_align = time.time()
        _t_align_perf = time.perf_counter()
        from src.ui_events import get_ui_events as _get_wv
        _wv = _get_wv()
        _wv_done = 0
        with ThreadPoolExecutor(max_workers=n_align) as executor:
            futures = {executor.submit(_align_one, j): j for j in range(n_final)}
            for future in progress_bar(as_completed(futures), total=n_final,
                                       desc="  Aligning", unit="frame",
                                       disable=progress_disabled(getattr(args, 'verbose', False))):
                check_cancel(getattr(args, '_cancel_event', None), "cancelled during alignment")
                future.result()
                _wv_done += 1
                _wv.progress('Aligning frames', _wv_done, n_final)
        mem_aligned.flush()
        _phase_timings['alignment'] = time.perf_counter() - _t_align_perf
        safe_print(f"    Alignment: {n_final} frames in {format_time(time.time() - _t_align)} "
                   f"({n_align} workers, {n_final / max(time.time() - _t_align, 1e-9):.1f} frame/s)")

        # Local Normalization: additively match every frame's background to the
        # per-frame median before the rejection combine, so per-frame gradients
        # (moonlight, LP drift, thin cloud) don't tilt the stack or skew
        # sigma-clip. The grids were measured during alignment; a float16 stack
        # subtracts the correction as it decodes, a float32 one is corrected in place.
        _t_local_normalize = time.perf_counter()
        check_cancel(getattr(args, '_cancel_event', None), "cancelled during stacking")
        if _ln_grids is not None:
            _t_ln = time.time()
            try:
                if not np.isfinite(_ln_grids).all():
                    raise RuntimeError("a frame's background grid could not be measured")
                _devs, _ln_max = _lnorm.corrections(_ln_grids)
                if _ln_setting is None:
                    _noise = [float(f.metrics.get('noise', 0) or 0) for f in final if f.metrics]
                    _ln_use, _ln_why = _lnorm.worth_it(_devs, _noise)
                    if _ln_use:
                        safe_print(f"    Local normalization: on ({_ln_why})")
                    else:
                        # the constant part only: each frame to the session's sky, as without it
                        safe_print(f"    Local normalization: off ({_ln_why}); sky levels matched")
                        _devs = _lnorm.constant_part(_devs)
                _ln_bg = _lnorm.SmoothBackground(_devs, crop_h, crop_w)
                if getattr(mem_aligned, 'decodes', False):
                    mem_aligned.background = _ln_bg
                else:
                    _lnorm.apply_in_place(mem_aligned, _ln_bg)
                if args.verbose:
                    safe_print(f"  Local normalization: matched {n_final} frame backgrounds "
                               f"(max correction {_ln_max:.1f} ADU)")
                safe_print(f"    Local normalization: {n_final} frames "
                           f"({format_time(time.time() - _t_ln)})")
            except RunCancelled:
                raise
            except Exception as _lnexc:
                safe_print(f"    WARNING: local normalization failed: {_lnexc}")
        elif _sky is not None:
            # every frame to the session's mean sky (per channel): the stack keeps the sky
            # level its photon noise belongs to. Applied as a 1x1 local-normalization grid
            # (a constant per frame and channel), through the same read-time correction.
            if np.isfinite(_sky).all():
                from src import local_normalize as _lnorm
                _sky_dev = _sky - _sky.mean(axis=0, keepdims=True)
                _sky_bg = _lnorm.SmoothBackground(_sky_dev[:, np.newaxis, np.newaxis, :],
                                                  crop_h, crop_w)
                if getattr(mem_aligned, 'decodes', False):
                    mem_aligned.background = _sky_bg
                else:
                    _lnorm.apply_in_place(mem_aligned, _sky_bg)
                _spread = float(np.ptp(_sky, axis=0).max())
                if _spread > 0:
                    safe_print(f"    Sky levels matched: {n_final} frames "
                               f"(spread {_spread:.0f} ADU)")
            else:
                _log.info("sky levels not matched: a frame's sky could not be measured")
        _phase_timings['local_normalize'] = time.perf_counter() - _t_local_normalize

        # --outlier-masks: whole outlier regions (trails with their faint wings) replaced
        # by the per-pixel median before any combine reads the stack
        if getattr(args, 'outlier_masks', False):
            from src import outlier_masks as _om
            _om.run_if_enabled(args, mem_aligned, n_final)

        # Patch-weighted lucky-imaging combine (if quality maps were computed in
        # Phase 2). quality_maps holds small per-frame patch-score GRIDS in
        # aligned space (not full-res maps): both combine paths sample them
        # bilinearly at full-frame coordinates, so N full-resolution weight
        # maps (~5 GB at 200+ frames) are never materialised.
        # Only for methods the patch path reproduces (mean, or a rejection
        # method it builds a mask for). median/linear_fit/ivw/wavelet used to
        # fall in here too and silently became an unrejected weighted mean --
        # --auto turns patch weighting on at 15+ frames, so a requested
        # median kept every cosmic ray and trail while the log said "median".
        _t_combine = time.perf_counter()
        check_cancel(getattr(args, '_cancel_event', None), "cancelled during stacking")
        _patch_ok = args.stack_method in _PATCH_WEIGHTED_METHODS
        if quality_maps is not None and len(quality_maps) == n_final and not _patch_ok:
            safe_print(f"  NOTE: patch weighting is not available for --stack-method "
                       f"{args.stack_method}; using {args.stack_method} without it")
        if quality_maps is not None and len(quality_maps) == n_final and _patch_ok:
            print(f"  Patch-weighted mean combine ({n_final} frames × {top},{bottom},{left},{right} crop)...")
            qgrids = np.ascontiguousarray(np.stack(quality_maps), dtype=np.float32)
            qgrid_geom = (float(H), float(W), float(top), float(left))
            # Fused native fast path: sigma-clip rejection + patch weighting in a
            # single Rust pass, no (N,H,W,C) rejection-mask array. Covers the
            # sigma_clip/winsorized methods (the mask is clip-based, identical
            # for both). Falls back to the two-pass numpy path below on any error.
            _fused_done = False
            if (args.stack_method in ('sigma_clip', 'winsorized')
                    and _native_usable(mem_aligned)):
                try:
                    _t_fused = time.time()
                    _w32 = (weights.astype(np.float32, copy=False)
                            if weights is not None else None)
                    _use_mad = (getattr(args, 'rejection_estimator', 'mad') == 'mad')

                    def _fused(block, r0):
                        return _native.patch_weighted_sigma_combine_fast(
                            block, qgrids, _w32, float(args.rejection_sigma),
                            int(args.rejection_iters), _use_mad,
                            (qgrid_geom[0], qgrid_geom[1], qgrid_geom[2] + r0, qgrid_geom[3]))
                    stacked = _combine_in_bands(mem_aligned, _fused, args, 'Combining')
                    safe_print(f"    [rust] fused patch-weighted + sigma-clip combine "
                               f"({format_time(time.time() - _t_fused)})")
                    _fused_done = True
                except RunCancelled:
                    raise
                except Exception as _fexc:
                    _log.debug("native fused patch combine failed (%s); using numpy", _fexc)
            if not _fused_done and getattr(mem_aligned, 'decodes', False):
                # the numpy combines need a real array: decode the float16 stack once
                mem_aligned = mem_aligned.to_float32(_aligned_store)

            # Pre-rejection + patch-weighted hybrid stacking (numpy two-pass)
            rej_mask = None
            if _fused_done:
                pass
            elif args.stack_method in ('sigma_clip', 'winsorized'):
                use_winsorize = (args.stack_method == 'winsorized')
                use_mad = (getattr(args, 'rejection_estimator', 'mad') == 'mad')
                _, rej_mask = sigma_clip_combine(mem_aligned, sigma=args.rejection_sigma,
                                                 max_iters=args.rejection_iters, weights=weights,
                                                 winsorize=use_winsorize, use_mad=use_mad,
                                                 return_mask=True)
            elif args.stack_method == 'percentile':
                low_p = getattr(args, 'percentile_low', 20.0)
                high_p = getattr(args, 'percentile_high', 80.0)
                _, rej_mask = percentile_clip_combine(mem_aligned, low=low_p, high=high_p,
                                                      weights=weights, return_mask=True)
            elif args.stack_method == 'esd':
                max_out = getattr(args, 'esd_max_outliers', 0)
                sig_esd = getattr(args, 'esd_significance', 0.05)
                _, rej_mask = esd_combine(mem_aligned, max_outliers=max_out, significance=sig_esd,
                                          weights=weights, return_mask=True)
            if not _fused_done:
                _t_pw = time.time()
                stacked = patch_weighted_mean_combine(mem_aligned, list(qgrids),
                                                      global_weights=weights,
                                                      rejection_mask=rej_mask,
                                                      grid_geom=qgrid_geom)
                safe_print(f"    Patch-weighted combine (numpy 2-pass): "
                           f"{format_time(time.time() - _t_pw)}")
            if rej_mask is not None:
                _free_rej_mask(rej_mask)
                rej_mask = None
        elif args.stack_method in ('sigma_clip', 'winsorized'):
            use_winsorize = (args.stack_method == 'winsorized')
            use_mad = (getattr(args, 'rejection_estimator', 'mad') == 'mad')
            print(f"  Sigma-clip: sigma={args.rejection_sigma}, iters={args.rejection_iters}, "
                  f"estimator={'MAD' if use_mad else 'std'}, "
                  f"mode={'winsorized' if use_winsorize else 'reject'}")
            stacked = sigma_clip_combine(mem_aligned, sigma=args.rejection_sigma,
                                         max_iters=args.rejection_iters, weights=weights,
                                         winsorize=use_winsorize, use_mad=use_mad,
                                         verbose=args.verbose)
        elif args.stack_method == 'percentile':
            low  = getattr(args, 'percentile_low',  20.0)
            high = getattr(args, 'percentile_high', 80.0)
            print(f"  Percentile clip: low={low}%, high={high}%")
            stacked = percentile_clip_combine(mem_aligned, low=low, high=high,
                                              weights=weights, verbose=args.verbose)
        elif args.stack_method == 'esd':
            max_out = getattr(args, 'esd_max_outliers', 0)
            sig     = getattr(args, 'esd_significance', 0.05)
            print(f"  ESD: max_outliers={'N//4' if max_out == 0 else max_out}, significance={sig}")
            stacked = esd_combine(mem_aligned, max_outliers=max_out, significance=sig,
                                  weights=weights, verbose=args.verbose)
        elif args.stack_method == 'linear_fit':
            sig_lo = getattr(args, 'linear_fit_sigma_low', 4.0)
            sig_hi = getattr(args, 'linear_fit_sigma_high', 2.0)
            lf_iters = getattr(args, 'linear_fit_iters', 5)
            print(f"  Linear fit clip: sigma=[{sig_lo}, {sig_hi}], iters={lf_iters}")
            stacked = linear_fit_clip_combine(mem_aligned, sigma_low=sig_lo, sigma_high=sig_hi,
                                              max_iters=lf_iters, weights=weights,
                                              verbose=args.verbose)
        elif args.stack_method == 'ivw':
            noise_arr = np.array([f.metrics.get('noise', 10.0) for f in final], dtype=np.float32)
            gain = getattr(args, 'ivw_gain', None)
            sky_arr = (np.array([f.metrics.get('background', 0.0) for f in final], dtype=np.float32)
                      if gain is not None else None)
            print(f"  Inverse-variance-weighted combine"
                  f"{f' (gain={gain} e-/ADU, +shot noise)' if gain is not None else ' (per-frame noise only)'}")
            want_sigma = sigma_out is not None and getattr(args, 'uncertainty_map', False)
            if want_sigma:
                stacked, sigma_map = ivw_combine(mem_aligned, noise=noise_arr, sky=sky_arr,
                                                 gain=gain, weights=weights,
                                                 verbose=args.verbose, return_sigma=True)
                sigma_out['sigma'] = sigma_map
            else:
                stacked = ivw_combine(mem_aligned, noise=noise_arr, sky=sky_arr, gain=gain,
                                     weights=weights, verbose=args.verbose)
        elif args.stack_method == 'wavelet':
            wv_levels = getattr(args, 'wavelet_combine_levels', 4)
            use_mad = (getattr(args, 'rejection_estimator', 'mad') == 'mad')
            print(f"  Wavelet-domain combine: levels={wv_levels}, sigma={args.rejection_sigma}, "
                  f"iters={args.rejection_iters}, estimator={'MAD' if use_mad else 'std'}")
            stacked = wavelet_combine(mem_aligned, levels=wv_levels, sigma=args.rejection_sigma,
                                     max_iters=args.rejection_iters, weights=weights,
                                     use_mad=use_mad, verbose=args.verbose)
        else:
            stacked = median_combine(mem_aligned, verbose=args.verbose)

        check_cancel(getattr(args, '_cancel_event', None), "cancelled during stacking")
        # Poisson factor of the stack (photometry's shot-noise term): for a weighted
        # mean, var = f k * sum w^2 / (sum w)^2 with k the frames' own coefficient.
        # Proper coadd below replaces it with its own exact value.
        _w = np.asarray(weights, np.float64) if weights is not None else np.ones(n_final)
        args._stack_poisson_factor = [float((_w ** 2).sum() / max(_w.sum(), 1e-300) ** 2)] * C
        _phase_timings['combine'] = time.perf_counter() - _t_combine

        # --proper-coadd: replace the stack with the Zackay-Ofek proper coadd of the
        # same aligned frames (src/proper_coadd.py); the stack above is its outlier
        # reference and the fallback.
        _want_imagemm = imagemm_output is not None and int(getattr(args, 'imagemm', 0) or 0) > 0
        if _want_imagemm and not getattr(args, 'proper_coadd', False):
            safe_print("  ImageMM skipped: it needs the proper coadd (--no-proper-coadd is set)")
        elif _want_imagemm and n_final < 3:
            safe_print(f"  ImageMM skipped: it needs the proper coadd, which needs 3 frames ({n_final} left)")
        if getattr(args, 'proper_coadd', False) and n_final >= 3:
            check_cancel(getattr(args, '_cancel_event', None), "cancelled before proper coaddition")
            _t_pc_perf = time.perf_counter()
            try:
                from src.proper_coadd import proper_coadd
                _fw = [float(f.metrics.get('fwhm', 0) or 0) for f in final if f.metrics]
                _fw = [x for x in _fw if x > 0]
                _t_pc = time.time()
                _pc_stats = {}
                _pc = proper_coadd(mem_aligned, stacked,
                                   fwhm=float(np.median(_fw)) if _fw else 5.0,
                                   verbose=True, stats=_pc_stats,
                                   cancel_event=getattr(args, '_cancel_event', None),
                                   gpu=bool(getattr(args, 'gpu_coadd', False)))
                if _pc is not None:
                    stacked = _pc
                    if _pc_stats.get('poisson_factor'):
                        args._stack_poisson_factor = list(_pc_stats['poisson_factor'])
                    safe_print(f"  Proper coadd ({format_time(time.time() - _t_pc)})")
                    if imagemm_output is not None:
                        _imagemm_side_file(args, mem_aligned, _pc_stats, _pc, imagemm_output)
                else:
                    safe_print("  Proper coadd: PSF could not be measured -- keeping the normal stack")
                    if _want_imagemm:
                        safe_print("  ImageMM skipped: it needs the proper coadd's per-frame PSFs")
            except RunCancelled:
                raise
            except Exception as _pce:
                safe_print(f"  WARNING: proper coadd failed ({_pce}); keeping the normal stack")
                if _want_imagemm:
                    safe_print("  ImageMM skipped: it needs the proper coadd")
            finally:
                _phase_timings['proper_coadd'] = time.perf_counter() - _t_pc_perf

        # Odd/even half-stacks, read while the aligned frames are still on disk: for
        # --noise-validate and for the real-detail / field checks (args._want_halves, set by
        # the pipeline; src/detail_check.py, src/field_check.py). Never changes the stack.
        _halves = None
        if ((getattr(args, 'noise_validate', False) or getattr(args, '_want_halves', False))
                and n_final >= 6):
            try:
                from src.noise_validation import half_means
                _halves = half_means(mem_aligned)
                if getattr(args, '_want_halves', False):
                    args._halves = _halves
            except RunCancelled:
                raise
            except Exception as _hme:
                safe_print(f"  WARNING: odd/even half-stacks failed: {_hme}")
        if getattr(args, 'noise_validate', False) and _halves is not None:
            _t_noise_validation = time.perf_counter()
            try:
                from src import fits_file as _nfits
                from src.noise_validation import format_summary, validate_noise
                _fn = [float(f.metrics.get('noise', 0) or 0) for f in final if f.metrics]
                _fn = [x for x in _fn if x > 0]
                _nv = validate_noise(None, halves=_halves,
                                     frame_noise=float(np.median(_fn)) if _fn else None)
                safe_print(format_summary(_nv))
                _nbase = getattr(args, 'output', None)
                if _nbase:
                    _nbase = os.path.splitext(_nbase)[0]
                    _h = _nfits.Header()
                    _h['COMMENT'] = 'per-pixel noise sigma of the full stack from odd/even halves'
                    write_fits(_nfits.PrimaryHDU(np.transpose(_nv['sigma'], (2, 0, 1)), _h),
                               _nbase + '_noise.fits')
                    _h2 = _nfits.Header()
                    _h2['COMMENT'] = 'local correlation between odd/even half-stacks (0-1)'
                    write_fits(_nfits.PrimaryHDU(_nv['consistency'], _h2), _nbase + '_consistency.fits')
                    safe_print(f"    -> {os.path.basename(_nbase)}_noise.fits, "
                               f"{os.path.basename(_nbase)}_consistency.fits")
                if sigma_out is not None:
                    sigma_out['noise_validation'] = {
                        k: _nv[k] for k in ('median_sigma', 'n') if k in _nv}
            except Exception as _nve:
                safe_print(f"  WARNING: noise validation failed: {_nve}")
            finally:
                _phase_timings['noise_validation'] = time.perf_counter() - _t_noise_validation

        # --animate: time-binned groups of the star-aligned frames, kept while they exist
        # (src/animation.py). The first stacking pass is the star-aligned one; a comet
        # mode's second pass must not replace them.
        if getattr(args, '_want_anim', False) and getattr(args, '_anim', None) is None:
            try:
                from src import animation as _anim
                from src import moving_objects as _mo_t
                _t_anim = time.time()
                args._anim = _anim.bin_frames(mem_aligned, _mo_t.frame_times_min(final))
                if args._anim is not None:
                    safe_print(f"  Animation frames: {len(args._anim['times'])} groups "
                               f"({time.time() - _t_anim:.1f}s)")
            except RunCancelled:
                raise
            except Exception as _ane:
                safe_print(f"  WARNING: animation frames not kept: {_ane}")
                args._anim = None

        # --moving-objects: link per-frame residuals into tracks while the aligned
        # frames are still on disk (see src/moving_objects.py).
        if (getattr(args, 'moving_objects', False)
                or getattr(args, 'moving_objects_stack', False)
                or getattr(args, 'synthetic_tracking', False)
                or getattr(args, '_want_movers', False)) and n_final >= 8:
            _t_moving_objects = time.perf_counter()
            try:
                from src import moving_objects as _mo
                _t_mo = time.time()
                _times = _mo.frame_times_min(final)
                _fw = [float(f.metrics.get('fwhm', 0) or 0) for f in final if f.metrics]
                _fw = [x for x in _fw if x > 0]
                _res = _mo.find_moving_objects(
                    mem_aligned, _times, stacked,
                    fwhm=float(np.median(_fw)) if _fw else 4.0,
                    threshold=float(getattr(args, 'moving_objects_threshold', 5.0)))
                safe_print(_mo.format_summary(_res))
                if getattr(args, 'synthetic_tracking', False):
                    # movers too faint for single frames: shift-and-add along trial velocities
                    from src import synthetic_tracking as _st
                    _fwhm_st = float(np.median(_fw)) if _fw else 4.0
                    _sres = _st.search(
                        mem_aligned, _times, stacked, fwhm=_fwhm_st,
                        threshold=float(getattr(args, 'synthetic_tracking_snr', 7.0)),
                        max_speed=float(getattr(args, 'synthetic_tracking_max_speed', 1.5)),
                        sources=_res.get('sources'), verbose=True)
                    _new = _st.merge_new(_res['tracks'], _sres['tracks'], _fwhm_st)
                    _res['tracks'] = list(_res['tracks']) + _new
                    _res['synthetic'] = _sres
                    safe_print(_st.format_summary(_sres))
                    if len(_new) < len(_sres['tracks']):
                        safe_print(f"    {len(_sres['tracks']) - len(_new)} of them already "
                                   "found by the per-frame search")
                # the field check reports the tracks with sky positions and times
                _exps = _mo.frame_exptimes_s(final)
                args._moving_result = {'result': _res, 'times_min': _times,
                                       't0_utc': _mo.frame_time0_utc(final),
                                       'exptime_s': _exps}
                if getattr(args, 'field_check', False):
                    # positions for the MPC report are measured on stacks along each track,
                    # which need the aligned frames: cut them now (a few small windows)
                    args._moving_result['segments'] = [
                        _mo.segment_stacks(mem_aligned, _times, _t, exptime_s=_exps)
                        for _t in _res['tracks']]
                _mbase = _mo.output_base(getattr(args, 'output', None))
                if _mbase and _res['tracks']:
                    for _p in _mo.write_outputs(
                            _res, mem_aligned, _times, _mbase,
                            stack_tracks=bool(getattr(args, 'moving_objects_stack', False))):
                        safe_print(f"    -> {os.path.basename(_p)}")
                safe_print(f"  Moving-object search ({time.time() - _t_mo:.1f}s)")
            except Exception as _moe:
                safe_print(f"  WARNING: moving-object search failed: {_moe}")
            try:
                if track_known is not None:
                    _t_known = time.time()
                    track_known(mem_aligned, stacked, top, left)
                    safe_print(f"  Known asteroids followed ({time.time() - _t_known:.1f}s)")
            except RunCancelled:
                raise
            except Exception as _kae:
                safe_print(f"  WARNING: known asteroids not followed: {_kae}")
                _log.debug("known asteroids not followed", exc_info=True)
            finally:
                _phase_timings['moving_objects'] = time.perf_counter() - _t_moving_objects

        del mem_aligned
        _aligned_store.cleanup()

    else:
        if drizzle_scale > 1.0:
            _t_drizzle = time.perf_counter()
            crop_h, crop_w = bottom - top, right - left
            out_h = int(round(crop_h * drizzle_scale))
            out_w = int(round(crop_w * drizzle_scale))
            pixfrac = float(getattr(args, 'drizzle_pixfrac', 1.0))
            use_pixfrac = pixfrac < 1.0 - 1e-9
            msg = f"  Drizzle: {drizzle_scale:.1f}x ({crop_h}x{crop_w} -> {out_h}x{out_w})"
            if use_pixfrac:
                msg += f", pixfrac={pixfrac:.2f}"
            print(msg)
            if psf_kernel_table is not None:
                _psf_halo = psf_kernel_table[1]
                print(f"    [rust] PSF-matched warp (drizzle resample, "
                      f"{2 * _psf_halo + 1}x{2 * _psf_halo + 1} taps)"
                      if HAS_NATIVE else
                      f"    PSF-matched warp (numpy, drizzle resample, "
                      f"{2 * _psf_halo + 1}x{2 * _psf_halo + 1} taps)")
            elif HAS_NATIVE:
                print("    [rust] Lanczos-3 warp (drizzle resample)")
            acc = np.zeros((out_h, out_w, C), dtype=np.float64)
            gpu = get_gpu()

            use_elastic = displacement_fields is not None
            # Native fused paths (src: drizzle_accumulate_lanczos3 / drizzle_splat_frame):
            # warp + weight + accumulate in one pass, no per-frame temporaries, no lock.
            _native_ok = (HAS_NATIVE and C == 3 and not use_elastic
                          and psf_kernel_table is None)
            want_splat = getattr(args, 'drizzle_method', 'resample') == 'splat'
            if want_splat and not (_native_ok and hasattr(_native, 'drizzle_splat_frame')):
                safe_print("  --drizzle-method splat needs the native kernel, the Lanczos-3 kernel and no "
                           "--elastic-registration -- using resample")
                want_splat = False
            use_fused = (_native_ok and not want_splat
                         and hasattr(_native, 'drizzle_accumulate_lanczos3'))
            if (use_pixfrac or use_elastic) and not want_splat and not use_fused:
                # Tent-kernel footprint shrink (classic drizzle pixfrac): each
                # input pixel's contribution falls off toward the edge of its
                # shrunken footprint instead of covering the whole output cell
                # it lands on. half_drop is in raw (input-pixel) units, so it
                # stays correct under rotation -- the footprint is defined in
                # input space, independent of the output grid's orientation.
                half_drop = max(pixfrac / 2.0, 1e-6)
                _grid_oy, _grid_ox = np.meshgrid(
                    np.arange(out_h, dtype=np.float64),
                    np.arange(out_w, dtype=np.float64), indexing='ij')
                if use_pixfrac and not use_fused:
                    weight_map = np.zeros((out_h, out_w, 1), dtype=np.float64)
            spline_order = 5
            inv_scale = 1.0 / drizzle_scale

            # Compose alignment + crop + upscale into a single affine_transform
            # per frame, avoiding large per-worker coordinate arrays.
            #
            # apply_transform uses ndimage.affine_transform(raw, R, offset) or
            # ndimage.shift(raw, shift), both computing:
            #   aligned[o] = raw[R @ o + offset]   (affine)
            #   aligned[o] = raw[o - shift]         (shift)
            #
            # We want: for drizzle output pixel (oy, ox), read from raw at:
            #   raw_coord = R @ (oy/scale + top, ox/scale + left) + alignment_offset
            # Rearranging as affine_transform form (raw[M @ out + off]):
            #   M = R / scale,  off = R @ [top, left] + alignment_offset
            #
            # calc_common_crop guarantees the crop is valid for all frames,
            # so all output pixels map to valid raw pixels — no per-frame
            # validity mask needed.

            acc_lock = threading.Lock()

            def _drizzle_one(j):
                """Single-pass drizzle: raw frame → upscaled output via one affine."""
                check_cancel(getattr(args, '_cancel_event', None), "cancelled during drizzle")
                rgb = np.array(mem_rgb[final_indices[j]])
                w = float(weights[j])
                shift_j = shifts[j]
                transform_j = transforms[j]
                lf = (displacement_fields[j]
                      if use_elastic and j < len(displacement_fields) else None)

                M, off = _drizzle_matrix(transform_j, shift_j, top, left, inv_scale)

                raw_y = raw_x = None
                if lf is not None:
                    # Elastic correction: bypass the native/scipy affine fast
                    # path (matrix+offset only) for a per-pixel coordinate
                    # grid instead -- sample the field at reference-space
                    # (pre-crop, pre-upscale) coordinates, then subtract the
                    # rotated displacement from the affine source coordinate
                    # (same composition as apply_transform's local_field).
                    raw_y = M[0, 0] * _grid_oy + M[0, 1] * _grid_ox + off[0]
                    raw_x = M[1, 0] * _grid_oy + M[1, 1] * _grid_ox + off[1]
                    aligned_y = _grid_oy * inv_scale + top
                    aligned_x = _grid_ox * inv_scale + left
                    dy, dx = sample_displacement_field(lf, H, W, aligned_y, aligned_x)
                    R_ = transform_j.params[:2, :2] if transform_j is not None else np.eye(2)
                    raw_y = raw_y - (R_[0, 0] * dy + R_[0, 1] * dx)
                    raw_x = raw_x - (R_[1, 0] * dy + R_[1, 1] * dx)
                    resampled = np.empty((out_h, out_w, C), dtype=np.float32)
                    for c in range(C):
                        resampled[:, :, c] = ndimage.map_coordinates(
                            rgb[:, :, c], [raw_y, raw_x], order=spline_order,
                            mode='constant', cval=0.0)
                elif psf_kernel_table is not None:
                    # Matched-filter drizzle kernel (--drizzle-kernel psf):
                    # not separable like Lanczos, so always the full 2D
                    # tap-table path (native, with a numpy fallback).
                    psf_table, psf_halo, psf_phases = psf_kernel_table
                    resampled = warp_affine_psf(
                        rgb, [M[0, 0], M[0, 1], M[1, 0], M[1, 1]],
                        [off[0], off[1]], out_h, out_w,
                        psf_table, psf_halo, psf_phases, 0.0)
                else:
                    resampled = None
                    if HAS_NATIVE:
                        # Rust Lanczos-3 warp: all channels in one pass; the
                        # no-rotation case (diagonal M) takes its separable fast
                        # path. True Lanczos-3 vs the quintic-spline
                        # approximation of the scipy fallback.
                        try:
                            resampled = _native.warp_affine_lanczos3(
                                np.ascontiguousarray(rgb, dtype=np.float32),
                                [float(M[0, 0]), float(M[0, 1]),
                                 float(M[1, 0]), float(M[1, 1])],
                                [float(off[0]), float(off[1])],
                                int(out_h), int(out_w), 0.0)
                        except Exception:
                            resampled = None
                    if resampled is None:
                        resampled = np.empty((out_h, out_w, C), dtype=np.float32)
                        for c in range(C):
                            resampled[:, :, c] = ndimage.affine_transform(
                                rgb[:, :, c], M, offset=off,
                                output_shape=(out_h, out_w),
                                order=spline_order, mode='constant', cval=0.0)

                if use_pixfrac:
                    # Map each output pixel back to the raw frame with the
                    # same M/off used for the resample (or the elastic-
                    # corrected raw_y/raw_x above, if set), then weight it by
                    # how close it falls to the shrunken input-pixel footprint.
                    if raw_y is None:
                        raw_y = M[0, 0] * _grid_oy + M[0, 1] * _grid_ox + off[0]
                        raw_x = M[1, 0] * _grid_oy + M[1, 1] * _grid_ox + off[1]
                    frac_y = np.abs(raw_y - np.round(raw_y))
                    frac_x = np.abs(raw_x - np.round(raw_x))
                    w_y = np.maximum(0.0, 1.0 - frac_y / half_drop)
                    w_x = np.maximum(0.0, 1.0 - frac_x / half_drop)
                    pfw = (w_y * w_x * w)[:, :, np.newaxis]  # (out_h, out_w, 1)
                    resampled = resampled.astype(np.float64, copy=False) * pfw
                    with acc_lock:
                        np.add(acc, resampled, out=acc)
                        np.add(weight_map, pfw, out=weight_map)
                else:
                    resampled *= w  # in-place float32, avoids float64 temporary
                    with acc_lock:
                        np.add(acc, resampled, out=acc)  # float64 += float32 (promoted)
                        total_weight_ref[0] += w

            total_weight_ref = [0.0]

            # Cap workers based on available RAM.
            # Per worker: raw frame (H*W*C*4) + resampled output (out_h*out_w*C*4)
            # + affine_transform internal buffer (~out_h*out_w*8 per channel call).
            n_drizzle = min(os.cpu_count() or 4, n_final)
            try:
                import psutil
                avail_mb = psutil.virtual_memory().available / 1e6
                raw_mb = H * W * C * 4 / 1e6
                out_mb = out_h * out_w * C * 4 / 1e6
                affine_buf_mb = out_h * out_w * 8 / 1e6  # scipy internal float64
                # pixfrac path builds several out_h x out_w float64 temporaries
                # (raw_y/raw_x/frac_y/frac_x/w_y/w_x/pfw) per call.
                pixfrac_buf_mb = (out_h * out_w * 8 * 7 / 1e6) if use_pixfrac else 0.0
                per_worker_mb = raw_mb + out_mb + affine_buf_mb + pixfrac_buf_mb + 100
                safe_workers = max(1, int(avail_mb / per_worker_mb))
                if safe_workers < n_drizzle:
                    print(f"  NOTE: limiting drizzle threads {n_drizzle}\u2192{safe_workers} "
                          f"(avail RAM {avail_mb:.0f} MB, ~{per_worker_mb:.0f} MB/worker)")
                    n_drizzle = safe_workers
            except Exception:
                _log.debug("run_stacking_phase: ignored error", exc_info=True)

            def _load_frame(j):
                return np.ascontiguousarray(mem_rgb[final_indices[j]], dtype=np.float32)

            def _run_native_frames(consume):
                # The kernels parallelise inside a frame, so frames go one at a time;
                # only the next frame's load overlaps with the current one's compute.
                with ThreadPoolExecutor(max_workers=2) as loader:
                    pending = loader.submit(_load_frame, 0)
                    for j in progress_bar(range(n_final), desc="  Drizzling", unit="frame",
                                          disable=progress_disabled(getattr(args, 'verbose', False))):
                        check_cancel(getattr(args, '_cancel_event', None), "cancelled during drizzle")
                        rgb_j = pending.result()
                        if j + 1 < n_final:
                            pending = loader.submit(_load_frame, j + 1)
                        M, off = _drizzle_matrix(transforms[j], shifts[j], top, left, inv_scale)
                        consume(j, rgb_j, M, off)

            if want_splat:
                # Original drizzle: input pixels are square drops of side pixfrac*scale.
                num = np.zeros((out_h, out_w, C), dtype=np.float64)
                den = np.zeros((out_h, out_w, 1), dtype=np.float64)
                half_side = max(pixfrac, 1e-3) * drizzle_scale / 2.0
                safe_print(f"    [rust] area-overlap drizzle (drop side "
                           f"{2 * half_side:.2f} output px)")

                def _splat(j, rgb_j, M, off):
                    fwd = np.linalg.inv(M)
                    _native.drizzle_splat_frame(
                        rgb_j, [float(fwd[0, 0]), float(fwd[0, 1]), float(fwd[1, 0]), float(fwd[1, 1])],
                        [float(off[0]), float(off[1])], float(half_side), float(weights[j]), num, den)

                _run_native_frames(_splat)
                # Output pixels no frame's drops reached are holes: left at zero.
                stacked = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0).astype(np.float32)
                del num, den
            elif use_fused:
                if use_pixfrac:
                    weight_map = np.zeros((out_h, out_w, 1), dtype=np.float64)

                def _fused(j, rgb_j, M, off):
                    _native.drizzle_accumulate_lanczos3(
                        acc, rgb_j, [float(M[0, 0]), float(M[0, 1]), float(M[1, 0]), float(M[1, 1])],
                        [float(off[0]), float(off[1])], float(weights[j]), pixfrac,
                        weight_map if use_pixfrac else None)
                    if not use_pixfrac:
                        total_weight_ref[0] += float(weights[j])

                print("    [rust] fused warp+accumulate")
                _run_native_frames(_fused)
            else:
                with ThreadPoolExecutor(max_workers=n_drizzle) as executor:
                    futures = {executor.submit(_drizzle_one, j): j for j in range(n_final)}
                    for future in progress_bar(as_completed(futures), total=n_final,
                                               desc="  Drizzling", unit="frame",
                                               disable=progress_disabled(getattr(args, 'verbose', False))):
                        check_cancel(getattr(args, '_cancel_event', None), "cancelled during drizzle")
                        future.result()

            if want_splat:
                pass
            elif use_pixfrac:
                # Pixels no dithered frame's shrunken footprint ever landed on
                # (holes) are left at zero rather than divided by an empty sum.
                safe_weight = np.where(weight_map <= 0.0, 1.0, weight_map)
                stacked = (acc / safe_weight).astype(np.float32)
            else:
                stacked = (acc / max(total_weight_ref[0], 1e-12)).astype(np.float32)

            ibp_iters = int(getattr(args, 'super_res_iters', 0) or 0)
            if ibp_iters > 0:
                if psf is None:
                    safe_print("  WARNING: --super-res-iters requires a PSF estimate "
                               "(same as --drizzle-kernel psf) which failed upstream -- "
                               "skipping iterative back-projection")
                elif use_elastic:
                    safe_print("  WARNING: --super-res-iters is not compatible with "
                               "--elastic-registration yet (IBP's forward model doesn't "
                               "account for the local displacement field) -- skipping")
                else:
                    ibp_relax = getattr(args, 'ibp_relax', Config.IBP_RELAX)
                    safe_print(f"  Iterative back-projection: {ibp_iters} iterations "
                              f"(relax={ibp_relax})")
                    stacked = iterative_back_projection(
                        stacked, mem_rgb, final_indices, shifts, transforms, weights,
                        top, left, drizzle_scale, psf, H, W, C,
                        iters=ibp_iters, relax=ibp_relax, verbose=args.verbose,
                        cancel_event=getattr(args, '_cancel_event', None))
            _phase_timings['drizzle_resample_combine'] = time.perf_counter() - _t_drizzle

        else:
            _t_align_combine = time.perf_counter()
            acc = np.zeros((bottom - top, right - left, C), dtype=np.float64)
            total_weight = 0.0
            gpu = get_gpu()

            def _align_crop(j):
                check_cancel(getattr(args, '_cancel_event', None), "cancelled during stacking")
                with gpu.stream_context():
                    rgb = np.array(mem_rgb[final_indices[j]])
                    lf = (displacement_fields[j]
                          if displacement_fields is not None and j < len(displacement_fields)
                          else None)
                    return j, apply_transform(rgb, shift=shifts[j], transform=transforms[j],
                                             local_field=lf, crop=(top, bottom, left, right))

            from src.registration import HAS_NATIVE as _warp_native
            from src.registration import native_field_warp
            _gpu_warps = gpu.active and (not _warp_native or (
                displacement_fields is not None and not native_field_warp()))
            n_workers = (min(gpu.max_gpu_workers(Config.GPU_ALIGN_WORKER_MB,
                                                  Config.GPU_VRAM_RESERVE_MB), n_final)
                         if _gpu_warps else min(os.cpu_count() or 4, n_final))
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = {executor.submit(_align_crop, j): j for j in range(n_final)}
                for future in progress_bar(as_completed(futures), total=n_final,
                                           desc="  Stacking", unit="frame",
                                           disable=progress_disabled(getattr(args, 'verbose', False))):
                    check_cancel(getattr(args, '_cancel_event', None), "cancelled during stacking")
                    j, cropped = future.result()
                    w = float(weights[j])
                    acc += cropped.astype(np.float64) * w
                    total_weight += w
            stacked = (acc / max(total_weight, 1e-12)).astype(np.float32)
            _phase_timings['align_combine'] = time.perf_counter() - _t_align_combine

    # --cfa-drizzle: recombine the measured Bayer samples onto the stack's grid
    # (see src/cfa_drizzle.py); the stack built above is its rejection
    # reference and the fallback where the mosaic lattice is still too sparse.
    _t_finalize = time.perf_counter()
    if getattr(args, 'cfa_drizzle', False):
        check_cancel(getattr(args, '_cancel_event', None), "cancelled before CFA drizzle")
        from src.cfa_drizzle import apply_cfa_drizzle
        stacked = apply_cfa_drizzle(stacked, mem_rgb, final_indices, shifts, transforms,
                                    top, left, args, displacement_fields)

    # Save a pre-post-processing copy for FITS output (preserves high sky SNR)
    fits_stacked = stacked.copy()
    try:
        from src.ui_events import get_ui_events
        get_ui_events().preview(stacked, 'Linear stack (pre-post-processing)',
                              args=args, min_interval=0.0)
    except Exception:
        _log.debug("run_stacking_phase: ignored error", exc_info=True)
    _phase_timings['finalize'] = time.perf_counter() - _t_finalize
    return stacked, fits_stacked, top, bottom, left, right


# ---------------------------------------------------------------------------
# HDR stack blending
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Comet dual-track stacking
# ---------------------------------------------------------------------------

def _comet_mask(comet_stack: np.ndarray, thresh_sigma: float = 2.0,
                grow_px: int = 10,
                nucleus: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Soft (0..1) mask of the comet in a comet-aligned stack: the region of the
    smoothed, gradient-removed luminance above ``thresh_sigma`` sky sigma that
    contains the nucleus (``nucleus`` (row, col) when the caller knows it, else
    the brightest compact blob), grown and feathered. Not the largest region:
    these stacks have had no background extraction, and on a real SWAN session a
    sky gradient in a corner was larger than the comet; nor a re-detected nucleus
    there, which on that faint comet landed elsewhere."""
    from scipy import ndimage as _ndi

    from src.registration import find_comet_centroid
    lum = comet_stack.astype(np.float64).mean(axis=2)
    sm = _ndi.gaussian_filter(lum, 4.0) - _ndi.gaussian_filter(lum, 150.0)
    med = float(np.median(sm))
    sig = 1.4826 * float(np.median(np.abs(sm - med))) or 1e-12
    lab, n = _ndi.label(sm > med + thresh_sigma * sig)
    if n == 0:
        return np.zeros(lum.shape, dtype=np.float32)
    cy, cx = nucleus if nucleus is not None else find_comet_centroid(lum)
    H, W = lum.shape
    yi, xi = int(np.clip(round(cy), 0, H - 1)), int(np.clip(round(cx), 0, W - 1))
    k = int(lab[yi, xi])
    if k == 0:
        # nearest region within 25 px of the nucleus
        y0, y1, x0, x1 = max(0, yi - 25), min(H, yi + 26), max(0, xi - 25), min(W, xi + 26)
        win = lab[y0:y1, x0:x1]
        if not win.any():
            return np.zeros(lum.shape, dtype=np.float32)
        yy, xx = np.nonzero(win)
        nearest = int(np.argmin((yy + y0 - yi) ** 2 + (xx + x0 - xi) ** 2))
        k = int(win[yy[nearest], xx[nearest]])
    m = lab == k
    m = _ndi.binary_dilation(m, iterations=grow_px)
    return np.clip(_ndi.gaussian_filter(m.astype(np.float64), grow_px / 2.0), 0.0, 1.0).astype(np.float32)


def _track_kernel(track: np.ndarray) -> np.ndarray:
    """Normalised kernel of the comet's displacements (row, col) from its reference
    position, bilinearly splatted, centred: convolving the comet with it gives the
    comet as the star-aligned stack records it, smeared along its track."""
    d = np.asarray(track, dtype=np.float64)
    ry = int(np.ceil(np.abs(d[:, 0]).max())) + 1
    rx = int(np.ceil(np.abs(d[:, 1]).max())) + 1
    K = np.zeros((2 * ry + 1, 2 * rx + 1))
    for dy, dx in d:
        y, x = dy + ry, dx + rx
        y0, x0 = int(np.floor(y)), int(np.floor(x))
        fy, fx = y - y0, x - x0
        K[y0, x0] += (1 - fy) * (1 - fx)
        K[y0, x0 + 1] += (1 - fy) * fx
        K[y0 + 1, x0] += fy * (1 - fx)
        K[y0 + 1, x0 + 1] += fy * fx
    return K / K.sum()


def blend_comet_star_stacks(star_stack: np.ndarray,
                             comet_stack: np.ndarray,
                             comet_lum: Optional[np.ndarray] = None,
                             tail_pa_deg: Optional[float] = None,
                             track: Optional[np.ndarray] = None,
                             nucleus: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Comet + stars composite of a star-aligned and a comet-aligned stack.

    The star-aligned stack holds the sky, sharp stars and the comet smeared along
    its track; the comet-aligned stack the sky, the sharp comet and (with outlier
    rejection) little of the stars. With the comet's ``track`` (its per-frame
    displacements (row, col) from the reference position, star-aligned
    coordinates), the smear is modelled -- the masked comet convolved with the
    track -- and subtracted from the star stack, and the masked comet added once:

        composite = star_stack - comet * track + comet

    This replaced a Gaussian window of the comet stack pasted over the star stack
    around the nucleus: the star stack's own smeared comet stayed in it, so a comet
    that moved further than the window during the session (C/2025 A6 Lemmon,
    360 px) came out with two heads. Without a track the comet stack is pasted
    through the comet mask, which still has the second head of a fast comet.
    The subtraction is floored at the sky where the smear is real (the star
    stack's outlier rejection removes part of a moving comet), and the brightest
    core comes straight from the comet stack. ``nucleus``
    (row, col): its position in these arrays, when known.

    ``comet_lum`` and ``tail_pa_deg`` are accepted for callers of the old blend and
    ignored.
    """
    from scipy.signal import fftconvolve

    if star_stack.shape != comet_stack.shape:
        raise ValueError(f"star stack {star_stack.shape} and comet stack "
                         f"{comet_stack.shape} differ in shape")
    star = star_stack.astype(np.float64)
    comet = comet_stack.astype(np.float64)
    mask = _comet_mask(comet_stack, nucleus=nucleus).astype(np.float64)
    sky = np.median(comet.reshape(-1, comet.shape[2]), axis=0)
    comet_only = (comet - sky) * mask[:, :, None]
    if track is None or len(track) < 2:
        out = star * (1.0 - mask[:, :, None]) + comet * mask[:, :, None]
        return np.clip(out, 0.0, None).astype(np.float32)
    K = _track_kernel(np.asarray(track))
    star_sky = np.median(star.reshape(-1, star.shape[2]), axis=0)
    out = np.empty_like(star)
    for c in range(star.shape[2]):
        smear = fftconvolve(comet_only[:, :, c], K, mode='same')
        sig = 1.4826 * float(np.median(np.abs(star[:, :, c] - star_sky[c]))) or 1e-12
        background = star[:, :, c] - smear
        # Never below the sky where the smear is real: the star stack's outlier
        # rejection removes part of a moving comet (it is in any pixel for only
        # some frames), so the linear model over-subtracts -- a black notch beside
        # Lemmon's nucleus, green / magenta where the channels were clipped
        # differently.
        background = np.where(smear > 0.5 * sig,
                              np.maximum(background, star_sky[c] - sig), background)
        out[:, :, c] = background + comet_only[:, :, c]
    # the bright core straight from the comet stack, faded in over 25-50% of its peak
    core_lum = comet_only.mean(axis=2)
    peak = float(core_lum.max())
    if peak > 0:
        wc = np.clip((core_lum / peak - 0.25) / 0.25, 0.0, 1.0)[:, :, None]
        out = out * (1.0 - wc) + comet * wc
    return np.clip(out, 0.0, None).astype(np.float32)
