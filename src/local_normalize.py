"""Per-frame Local Normalization (additive background matching).

Frames taken across a session drift in background: the Moon rises, light
pollution shifts, thin cloud rolls through, gradients rotate on an alt-az
mount. A single post-stack background extraction (DBE) cannot undo *per-frame*
differences — by then the frames are already averaged together, so a bright
gradient in a few subs has permanently tilted the stack and skewed pixel
rejection.

Local Normalization fixes this **before** the combine. For each aligned frame it
estimates a smooth per-channel background (star-rejected coarse mesh), builds a
robust **median background across all frames** as the reference, and subtracts
each frame's *deviation* from that reference:

    frame_i  ->  frame_i - (bg_i - bg_median)

The component common to every frame (real extended nebulosity, the sky pedestal)
lives in ``bg_median`` and cancels out, so genuine signal is preserved; only the
per-frame gradient/level *variation* is removed. Backgrounds end up mutually
consistent, which both flattens the stack and sharpens sigma-clip rejection
(outliers are now measured against a matched background).

This is the additive counterpart of PixInsight's LocalNormalization. It replaces
the old ``--local-normalize`` (which divided by local sigma and amplified
background noise — removed for that reason); this version only shifts levels,
never scales noise.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from src.utils import safe_print

try:
    from scipy.ndimage import gaussian_filter as _gauss
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _gauss = None
    _HAS_SCIPY = False

try:
    import astro_native as _native
    _HAS_NATIVE = hasattr(_native, 'local_normalize_grid')
    _SUBTRACT = getattr(_native, 'local_normalize_subtract', None)
except Exception:  # pragma: no cover
    _native = None
    _HAS_NATIVE = False
    _SUBTRACT = None

import logging

_log = logging.getLogger("originstack")


def _coarse_background_numpy(frame: np.ndarray, grid: int, pct: float) -> np.ndarray:
    """numpy fallback -- see `_coarse_background`."""
    h, w, c = frame.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    bg = np.empty((grid, grid, c), dtype=np.float32)
    for iy in range(grid):
        y0, y1 = ys[iy], max(ys[iy] + 1, ys[iy + 1])
        for ix in range(grid):
            x0, x1 = xs[ix], max(xs[ix] + 1, xs[ix + 1])
            cell = frame[y0:y1, x0:x1, :].reshape(-1, c)
            bg[iy, ix] = np.percentile(cell, pct, axis=0)
    return bg


def _coarse_background(frame: np.ndarray, grid: int, pct: float) -> np.ndarray:
    """Star-rejected coarse background grid (grid, grid, C).

    Per mesh cell the background is a low percentile of the cell pixels — stars
    and bright objects sit in the high tail and are excluded, so the estimate
    tracks the sky level without a separate star mask.

    Called once per frame, so the numpy reference's per-cell `np.percentile`
    call overhead is multiplied by the session's frame count (e.g. 200 frames
    x 24^2 grid = ~115k tiny percentile calls per run) -- the native kernel
    fuses one frame's whole grid into a single pass.
    """
    if _HAS_NATIVE:
        return np.asarray(_native.local_normalize_grid(
            np.ascontiguousarray(frame, dtype=np.float32), int(grid), float(pct)))
    return _coarse_background_numpy(frame, grid, pct)


def _interp_taps(g: int, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(i0, i1, w)``: output sample k of n reads ``(1 - w[k]) * in[i0[k]] + w[k] * in[i1[k]]``
    from g input samples, with the end samples on the end pixels (the mapping of
    ``scipy.ndimage.zoom(order=1)``). ``i0``/``i1`` are int64 and ``w`` float32 (what the
    native kernels take)."""
    if n == 1 or g == 1:
        z = np.zeros(n, np.int64)
        return z, z, np.zeros(n, np.float32)
    pos = np.arange(n) * ((g - 1) / (n - 1))
    i0 = np.minimum(np.floor(pos).astype(np.int64), g - 2)
    return i0, i0 + 1, (pos - i0).astype(np.float32)


def _upsample(grid_bg: np.ndarray, h: int, w: int) -> np.ndarray:
    """Smoothly upsample a (gy, gx, C) grid to (h, w, C) by bilinear interpolation
    (``SmoothBackground``): the values of ``scipy.ndimage.zoom(order=1)`` to float32
    rounding, ~16x faster on a 3017 x 1963 frame (50 ms against 0.78 s)."""
    g = np.asarray(grid_bg, dtype=np.float32)[np.newaxis]
    return SmoothBackground(g, h, w).frame(0)


GRID = 8               # coarse background mesh resolution per axis (24 printed its cells into the stack)
BG_PERCENTILE = 30.0   # per-cell percentile taken as the sky level


def frame_grid(frame: np.ndarray, grid: int = GRID,
               bg_percentile: float = BG_PERCENTILE) -> np.ndarray:
    """One aligned frame's coarse background grid (grid, grid, C) float32. Called by the
    alignment workers on each frame as it is warped, so the stack is not read again."""
    return np.asarray(_coarse_background(np.ascontiguousarray(frame, dtype=np.float32),
                                         grid, bg_percentile), dtype=np.float32)


def corrections(grids: np.ndarray) -> Tuple[np.ndarray, float]:
    """Each frame's smooth deviation from the robust reference (the per-cell median
    background across all frames): ``(devs (N, g, g, C) float32, largest |deviation|)``.
    Subtracting ``devs[i]`` upsampled to the frame is the whole correction."""
    grids = np.asarray(grids, dtype=np.float32)
    dev = grids - np.median(grids, axis=0)[np.newaxis]
    out = np.empty_like(dev)
    for i in range(dev.shape[0]):
        out[i] = _gauss(dev[i], sigma=(0.6, 0.6, 0))
    return out, float(np.abs(dev).max()) if dev.size else 0.0


# Local normalization on its own (no --local-normalize / --no-local-normalize): used when the
# frames' backgrounds differ in *shape* (a gradient that moves or comes and goes), not only in
# level, by enough to matter to the rejection: the largest shape deviation of the frames at the
# WORTH_IT_PCT percentile, against a frame's own pixel noise. A level difference alone is
# matched either way (constant_part).
WORTH_IT_SIGMA = 0.25
WORTH_IT_PCT = 90.0


def _shape(devs: np.ndarray) -> np.ndarray:
    """``devs`` less each frame's own mean per channel: what a level match leaves."""
    return devs - devs.mean(axis=(1, 2), keepdims=True)


def constant_part(devs: np.ndarray) -> np.ndarray:
    """Each frame's mean deviation per channel as a (N, 1, 1, C) grid: the level match."""
    return np.ascontiguousarray(devs.mean(axis=(1, 2), keepdims=True), dtype=np.float32)


def worth_it(devs: np.ndarray, frame_noise) -> Tuple[bool, str]:
    """``(use, summary)``: do the frames' background shapes differ by more than
    ``WORTH_IT_SIGMA`` of a frame's pixel noise (median of ``frame_noise``)? With no noise
    measured it is used (the setting's old default)."""
    amp = np.abs(_shape(np.asarray(devs, np.float32))).max(axis=(1, 2, 3))
    level = float(np.percentile(amp, WORTH_IT_PCT)) if amp.size else 0.0
    noise = [n for n in frame_noise if n > 0]
    if not noise:
        return True, f"gradient differences up to {level:.1f} ADU; frame noise not measured"
    sigma = float(np.median(noise))
    ratio = level / sigma
    return (ratio >= WORTH_IT_SIGMA,
            f"frame gradients differ by {ratio:.2f} sky sigma, {level:.1f} ADU")


class SmoothBackground:
    """The local-normalization correction of every frame of an (N, H, W, C) stack, held as
    the small per-frame grids and evaluated for whatever part of a frame is read.

    A float16 aligned stack (``frame_store.HalfFloatStack``) subtracts it while decoding,
    so the frames are never rewritten. Bilinear interpolation of the grid, done per
    element in float32: a pixel's correction is the same bits whichever region (a whole
    frame, a row band, a star stamp) it is read in."""

    def __init__(self, devs: np.ndarray, h: int, w: int):
        self.devs = np.ascontiguousarray(devs, dtype=np.float32)
        self.h, self.w = int(h), int(w)
        gy, gx = self.devs.shape[1:3]
        self._ty = _interp_taps(gy, self.h)
        self._tx = _interp_taps(gx, self.w)

    def _eval(self, j: int, ri: np.ndarray, ci: np.ndarray) -> np.ndarray:
        """Correction of frame j at rows ``ri`` x columns ``ci``: (len(ri), len(ci), C)."""
        d = self.devs[j]
        if len(ri) == 0 or len(ci) == 0:
            return np.empty((len(ri), len(ci), d.shape[2]), np.float32)
        x0, x1, wx = (t[ci] for t in self._tx)
        wx = wx[np.newaxis, :, np.newaxis]
        tx = d[:, x0, :] * (np.float32(1.0) - wx) + d[:, x1, :] * wx       # (gy, nc, C)
        y0, y1, wy = (t[ri] for t in self._ty)
        out = np.empty((len(ri),) + tx.shape[1:], np.float32)
        # rows between the same two grid knots share their two source rows: per run of
        # equal (y0, y1), out = a + w * (b - a) with (b - a) taken once on the small grid,
        # broadcast instead of gathering full-size copies. Per element the same float32
        # operations whatever the region, so every read path sees the same bits.
        cut = np.flatnonzero((np.diff(y0) != 0) | (np.diff(y1) != 0)) + 1
        for s, e in zip(np.r_[0, cut], np.r_[cut, len(ri)]):
            a = tx[y0[s]]
            np.multiply(tx[y1[s]] - a, wy[s:e, np.newaxis, np.newaxis], out=out[s:e])
            np.add(out[s:e], a, out=out[s:e])
        return out

    def rows(self, j: int, r0: int, r1: int) -> np.ndarray:
        """Rows ``r0:r1`` of frame j's correction: (r1 - r0, W, C)."""
        return self._eval(j, np.arange(r0, r1), np.arange(self.w))

    def frame(self, j: int) -> np.ndarray:
        return self.rows(j, 0, self.h)

    def region(self, j: int, key) -> np.ndarray:
        """Frame j's correction indexed as ``frame[key]`` would index an (H, W, C) frame."""
        k = key if isinstance(key, tuple) else (key,)
        basic = len(k) <= 3 and all(isinstance(e, (int, np.integer, slice)) for e in k)
        if not basic:
            return self.frame(j)[key]
        k = k + (slice(None),) * (3 - len(k))
        ri = np.atleast_1d(np.arange(self.h)[k[0]])
        ci = np.atleast_1d(np.arange(self.w)[k[1]])
        out = self._eval(j, ri, ci)
        pick = tuple(0 if isinstance(e, (int, np.integer)) else slice(None) for e in k[:2])
        return out[pick + (k[2],)]


def apply_in_place(stack: np.ndarray, background: SmoothBackground) -> None:
    """Subtract each frame's correction from a float32 (N, H, W, C) array/memmap, one frame
    at a time (the stacks that are not held as float16)."""
    for i in range(stack.shape[0]):
        frame = stack[i]
        if _SUBTRACT is not None and frame.dtype == np.float32 and frame.flags.c_contiguous:
            _SUBTRACT(frame, background.devs[i], background._ty, background._tx)
            continue
        for r0 in range(0, frame.shape[0], 128):      # row chunks: no frame-size temporary
            r1 = min(r0 + 128, frame.shape[0])
            np.subtract(frame[r0:r1], background.rows(i, r0, r1), out=frame[r0:r1])
    if hasattr(stack, 'flush'):
        try:
            stack.flush()
        except Exception:
            _log.debug("apply_in_place: ignored flush error", exc_info=True)


def local_normalize_stack(mem_aligned: np.ndarray, grid: int = GRID,
                          bg_percentile: float = BG_PERCENTILE,
                          verbose: bool = False) -> int:
    """Additively background-match every frame of an aligned float32 stack in place
    (measure, then apply: ``frame_grid`` + ``corrections`` + ``apply_in_place``; the
    pipeline measures during alignment instead, ``stacking.run_stacking_phase``).

    Returns the number of frames normalized (0 if unavailable / degenerate).
    """
    if not _HAS_SCIPY:
        safe_print("  Local normalization requires scipy — skipping")
        return 0
    N = mem_aligned.shape[0]
    if N < 2:
        return 0
    H, W, C = mem_aligned.shape[1:]
    grids = np.stack([frame_grid(np.asarray(mem_aligned[i]), grid, bg_percentile)
                      for i in range(N)])
    devs, max_shift = corrections(grids)
    apply_in_place(mem_aligned, SmoothBackground(devs, H, W))
    if verbose:
        safe_print(f"  Local normalization: matched {N} frame backgrounds "
                   f"(max correction {max_shift:.1f} ADU)")
    return N
