"""Damp the blotches the learned denoiser and deconvolver leave in empty sky (``nn_sky_smooth``).

The networks cut the pixel noise 7x or more but the 8 px noise only about 2x, so what is left of
the grain on a short stack is 4-32 px blotches, the coloured ones made by the demosaic's own
correlation (dev-notes/research-2026-12.md #16, #17). How much of each scale is noise is read off
the image the network was given: its 2-4 px band is noise on every stack measured, and noise
carries on to the wider scales in a known proportion (``LUM_GROWTH``, ``CHROMA_GROWTH``: white
noise through RCD). What a scale holds beyond that is light -- unresolved stars, nebulosity --
and is kept in that proportion, a Wiener gain per scale. Whatever stands out by itself (a star, a
galaxy, a faint disc at any width) is left as it is.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.background import _gaussian_blur
from src.debayer import luminance

# Gaussian widths (px) between which the bands lie: under 2, 2-4, 4-8, 8-16, 16-32. Wider than 32
# is left alone: there the light is most of the signal even in a dark field.
SIGMAS = (2.0, 4.0, 8.0, 16.0, 32.0)
# Noise of each band over the 2-4 px one, times the width ratio (1 = white noise). Measured on white
# noise through RCD with white-balance gains; the linear stacks of M101 read 1.01 / 1.02 and
# 1.18 / 1.25. Malvar's chroma grows less (1.12 / 1.15), which errs toward damping.
LUM_GROWTH = (1.0, 1.0, 1.04, 1.05, 1.05)
CHROMA_GROWTH = (1.0, 1.0, 1.19, 1.26, 1.27)
KEEP_MIN = 0.15           # never flatter than this: a sky with no grain at all looks painted
GATE_Z = (2.5, 4.5)       # sigmas of its own band: damped below the first, untouched above the second
MIN_SKY_PX = 5000         # fewer sky pixels than this cannot give a noise level: no smoothing


def _robust(v: np.ndarray) -> Tuple[float, float]:
    """Clipped median and MAD sigma of ``v`` (1-D)."""
    m, s = 0.0, 0.0
    for _ in range(8):
        m = float(np.median(v))
        s = 1.4826 * float(np.median(np.abs(v - m)))
        keep = np.abs(v - m) < 3.0 * s
        if s <= 0 or keep.all():
            break
        v = v[keep]
    return m, s


def _sample(a: np.ndarray, ok: np.ndarray) -> np.ndarray:
    v = a[ok]
    return v[::max(1, v.size // 500_000)]


def _bands(p: np.ndarray, pool: ThreadPoolExecutor) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    low = [p] + list(pool.map(lambda s: _gaussian_blur(p, s), SIGMAS))
    return [low[i] - low[i + 1] for i in range(len(SIGMAS))], low[1:]


def _ramp(z: np.ndarray) -> np.ndarray:
    return np.clip((z - GATE_Z[0]) / (GATE_Z[1] - GATE_Z[0]), 0.0, 1.0)


def scale_gains(before: List[float], after: List[float], growth) -> List[float]:
    """Share of each band's variance in ``after`` that is light, from the bands' sky sigmas in the
    network's input (``before``) and output (``after``)."""
    gains = []
    for i, (b, a) in enumerate(zip(before, after)):
        noise = b if i < 2 else growth[i] * before[1] / 2.0 ** (i - 1)
        light = max(0.0, b * b - noise * noise)
        gains.append(float(np.clip(light / (a * a), KEEP_MIN, 1.0)) if a > 0 else 1.0)
    return gains


def smooth_sky(before: np.ndarray, after: np.ndarray,
               valid: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[Dict[str, List[float]]]]:
    """``after`` (H, W, 3; the network's output) with its sky blotches damped, and the gain used per
    band (None: too little sky to measure, ``after`` returned as it came). ``before`` is the image
    the network was given; ``valid`` (H, W) marks the pixels holding data."""
    if after.ndim != 3 or after.shape[2] != 3 or min(after.shape[:2]) < 4 * int(SIGMAS[-1]):
        return after, None
    finite = np.isfinite(after).all(axis=2) & np.isfinite(before).all(axis=2)
    if valid is not None:
        finite &= valid
    if np.count_nonzero(finite) < MIN_SKY_PX:
        return after, None
    a = after if finite.all() else np.where(finite[..., None], after, 0.0)
    b = before if finite.all() else np.where(finite[..., None], before, 0.0)
    lum_a = luminance(a).astype(np.float32)
    lum_b = luminance(b).astype(np.float32)
    with ThreadPoolExecutor(max_workers=5, thread_name_prefix='sky-mottle') as pool:
        lum_bands, lows = _bands(lum_a, pool)
        light = np.zeros(lum_a.shape, np.float32)      # 1 where something stands out at any width
        for low, (m, s) in zip(lows, pool.map(lambda q: _robust(_sample(q, finite)), lows)):
            if s > 0:
                np.maximum(light, _ramp(np.abs(low - m) / s), out=light)
        np.maximum(light, _gaussian_blur(light, 3.0), out=light)
        sky = finite & (light < 0.02)
        if np.count_nonzero(sky) < MIN_SKY_PX:
            return after, None

        def sky_sigma(q: np.ndarray) -> float:
            return _robust(_sample(q, sky))[1]

        def damped(q_s_g) -> np.ndarray:
            q, s, g = q_s_g
            return q * np.float32(g - 1.0) * (1.0 - np.maximum(_ramp(np.abs(q) / s), light))

        def change(bands: List[np.ndarray], ref: np.ndarray, growth) -> Tuple[np.ndarray, List[float]]:
            """What to add to a plane with these ``bands``, and the gains."""
            s_ref = list(pool.map(sky_sigma, _bands(ref, pool)[0]))
            s_out = list(pool.map(sky_sigma, bands))
            gains = scale_gains(s_ref, s_out, growth)
            d = np.zeros(ref.shape, np.float32)
            for part in pool.map(damped, [x for x in zip(bands, s_out, gains) if x[2] < 1.0]):
                d += part
            return d, gains

        d_lum, used = change(lum_bands, lum_b, LUM_GROWTH)
        info = {'luminance': used}
        d_rgb = {}
        for c, name in ((0, 'red'), (2, 'blue')):
            d_rgb[c], info[name] = change(_bands(a[..., c] - lum_a, pool)[0], b[..., c] - lum_b, CHROMA_GROWTH)
    out = np.array(after, dtype=np.float32)
    # the colour changes must not move the luminance: green takes up the difference
    wr, wg, wb = (float(luminance(np.eye(3, dtype=np.float32)[None, i:i + 1])[0, 0]) for i in range(3))
    d_g = -(wr * d_rgb[0] + wb * d_rgb[2]) / wg
    for c, d in ((0, d_rgb[0]), (1, d_g), (2, d_rgb[2])):
        out[..., c] += np.where(finite, d_lum + d, 0.0).astype(np.float32)
    return out, info
