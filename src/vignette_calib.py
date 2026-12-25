"""Per-instrument vignetting/background calibration map: load + apply side.

The map itself is built offline from many past sessions' individual
calibrated (dark/flat/debayer-corrected) light frames -- see
``tools/build_vignette_map.py``. It captures whatever smooth, spatially
fixed pattern survives robust-averaging across sessions pointed in
different sky directions: real optical vignetting, a repeatable
flat-calibration residual, and/or fixed local light-pollution direction all
show up here and all genuinely benefit from being subtracted before DBE/the
wavelet background extractor have to guess at them from one session's sparse
sky patches alone.

Critical constraint: the map lives in *native sensor pixel space* (built
from individual frames before any registration warp rotates/crops them). It
must be applied per-frame, right after debayer and before registration --
never to a final stack, which has already been warped to some session's
arbitrary reference-frame orientation and would no longer line up with it.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from src.utils import safe_print

try:
    import astro_native as _native
except ImportError:
    _native = None


def load_vignette_map(path: str) -> Optional[np.ndarray]:
    """Load a vignetting calibration map saved by ``build_vignette_map.py``.

    Returns an (H, W, 3) float32 array, or None if the file is missing/unreadable.
    """
    if not path or not os.path.isfile(path):
        return None
    try:
        from src import fits_file as fits
        with fits.open(path) as hdul:
            data = np.asarray(hdul[0].data, dtype=np.float32)
        if data.ndim == 3 and data.shape[0] in (3, 4):
            data = np.moveaxis(data, 0, -1)[..., :3]
        if data.ndim != 3 or data.shape[2] != 3:
            safe_print(f"  WARNING: vignette map {path} has unexpected shape "
                       f"{data.shape} -- ignoring")
            return None
        return data
    except Exception as e:
        safe_print(f"  WARNING: could not load vignette map {path}: {e}")
        return None


def _spline_taps(n_in: int, n_out: int):
    """Cubic B-spline taps for ``n_out`` samples spread over ``n_in`` points, first on first and
    last on last (``scipy.ndimage.zoom``'s grid): (indexes (n_out, 4) int64, weights (n_out, 4)).
    Taps past an end are mirrored about it, as scipy does."""
    x = np.arange(n_out) * ((n_in - 1) / max(n_out - 1, 1))
    i0 = np.minimum(np.floor(x), max(n_in - 2, 0))
    t = x - i0
    u = 1.0 - t
    w = np.stack([u ** 3 / 6.0, (3.0 * t ** 3 - 6.0 * t ** 2 + 4.0) / 6.0,
                  (3.0 * u ** 3 - 6.0 * u ** 2 + 4.0) / 6.0, t ** 3 / 6.0], axis=1)
    idx = i0.astype(np.int64)[:, None] + np.arange(-1, 3)
    if n_in == 1:
        return np.zeros_like(idx), w
    period = 2 * (n_in - 1)
    idx = np.abs(idx) % period
    return np.where(idx >= n_in, period - idx, idx), w


class SplineMap:
    """A coarse (gh, gw, 3) map, cubic-spline interpolated to frame size (H, W).

    The surface is ``scipy.ndimage.zoom(order=3)``'s, to float64 rounding. scipy evaluates
    64 taps per value (it treats the channel axis as a third dimension), which took over 10 s
    per worker process; the spline is a tensor product, so the columns are done
    once here and each frame row is then four taps (``subtract_from``)."""

    def __init__(self, coarse: np.ndarray, shape):
        from scipy.ndimage import spline_filter1d
        H, W = shape
        coef = np.asarray(coarse, dtype=np.float64)[..., :3]
        for axis in (0, 1):
            if coef.shape[axis] > 1:
                coef = spline_filter1d(coef, order=3, axis=axis, mode='mirror')
        idx, w = _spline_taps(coef.shape[1], W)
        cols = np.zeros((coef.shape[0], W, 3))
        for k in range(4):
            cols += coef[:, idx[:, k]] * w[None, :, k, None]
        self.shape = (H, W)
        self.cols = cols
        self.row_idx, self.row_w = _spline_taps(coef.shape[0], H)

    def rows(self, r0: int, r1: int) -> np.ndarray:
        """Rows ``r0:r1`` of the full-size map, float32."""
        i, w = self.row_idx[r0:r1], self.row_w[r0:r1, :, None, None]
        s = w[:, 0] * self.cols[i[:, 0]]
        for k in range(1, 4):
            s = s + w[:, k] * self.cols[i[:, k]]
        return s.astype(np.float32)

    def full(self) -> np.ndarray:
        return self.rows(0, self.shape[0])

    def subtract_from(self, rgb: np.ndarray, gain) -> None:
        """``rgb[..., c] -= map[..., c] * gain[c]`` in place on a float32 frame."""
        gain = [float(np.float32(g)) for g in gain]
        if (_native is not None and hasattr(_native, 'vignette_apply_inplace')
                and rgb.dtype == np.float32 and rgb.ndim == 3 and rgb.shape[2] == 3
                and rgb.flags.c_contiguous and rgb.flags.writeable):
            _native.vignette_apply_inplace(rgb, self.cols, self.row_idx, self.row_w, gain)
            return
        g = np.array(gain, np.float32)
        for r0 in range(0, self.shape[0], 64):
            r1 = min(r0 + 64, self.shape[0])
            rgb[r0:r1, :, :3] -= self.rows(r0, r1) * g


_spline_cache: tuple = (None, None, None)       # (coarse map, frame shape, SplineMap)


def spline_map(coarse: np.ndarray, shape) -> SplineMap:
    """``SplineMap(coarse, shape)``, made once per map and frame size (per process). The map is
    compared by identity: a session's masters hold one array for the whole run."""
    global _spline_cache
    held, held_shape, sm = _spline_cache
    if held is not coarse or held_shape != tuple(shape):
        sm = SplineMap(coarse, shape)
        _spline_cache = (coarse, tuple(shape), sm)
    return sm


def apply_vignette_correction(rgb: np.ndarray, vignette_map: np.ndarray, inplace: bool = False) -> np.ndarray:
    """Subtract the calibration map from a calibrated+debayered RGB frame.

    Resizes the map to match ``rgb`` if it was built at a lower resolution
    (the map is smooth by construction, so a cubic resize introduces no
    meaningful error). Result is NOT clipped to non-negative here -- the
    caller's existing post-calibration clip handles that, same as flat
    division. ``inplace`` overwrites a float32 ``rgb`` instead of a copy.
    """
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return rgb
    out = rgb if inplace and rgb.dtype == np.float32 else rgb.astype(np.float32, copy=True)
    if vignette_map.shape[:2] != rgb.shape[:2]:
        spline_map(vignette_map, rgb.shape[:2]).subtract_from(out, (1.0, 1.0, 1.0))
    else:
        out[..., :3] -= vignette_map[..., :3]
    return out
