"""Write a simulated planetary SER video with a known true image, for testing the
planetary stacker (``src/planetary.py``) without real captures.

The planet is a banded, limb-darkened, slightly oblate disk with a few ovals and fine
texture (Jupiter-like, not Jupiter). Each frame gets what the atmosphere does to a real
capture:

- a whole-frame jump (tip-tilt), a few pixels;
- a smooth local distortion field (each part of the disk moves on its own by about a
  pixel), new every frame;
- blur that differs across the disk: a sharp and a soft version blended by a smooth
  random mask, so a frame can be sharp on one side and smeared on the other;
- a little transparency flicker, sky glow, shot noise and read noise;
- an RGGB Bayer mosaic, written as 8- or 16-bit SER.

    python tools/simulate_planetary_ser.py out.ser [--frames 400] [--size 320] [--seed 1]
        [--radius 80] [--depth 8] [--distortion 1.0]

``simulate`` and ``write_ser`` are importable; ``truth`` is the planet before seeing,
for scoring a stack against it. ``simulate_surface`` makes a frame-filling, drifting
Moon-like surface as an unlabelled colour mosaic (a smart telescope's RAW AVI; write it
with ``src.io_avi.write_avi``).
"""
from __future__ import annotations

import argparse
import struct
from typing import Iterator, Tuple

import numpy as np
from scipy import ndimage

_COLOUR = np.array([1.0, 0.86, 0.66], np.float32)        # beige disk
_BAND_CONTRAST = np.array([0.25, 0.32, 0.42], np.float32)  # bands stronger in blue


def truth_image(size: int, radius: float, seed: int = 1) -> np.ndarray:
    """(size, size, 3) float32 in 0..1: the planet before the atmosphere."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    c = (size - 1) / 2
    y = (yy - c) / (radius * 0.93)
    x = (xx - c) / radius
    r2 = x * x + y * y
    inside = r2 < 1
    mu = np.sqrt(np.clip(1 - r2, 0, 1))
    limb = 1 - 0.55 * (1 - mu)
    lat = np.arcsin(np.clip(y, -1, 1))
    bands = (0.55 * np.sin(7 * lat + 0.3) + 0.3 * np.sin(13 * lat + 1.1)
             + 0.2 * np.sin(23 * lat + 2.0) + 0.12 * np.sin(41 * lat))
    tex = ndimage.gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), 1.2)
    tex /= tex.std() + 1e-9
    # festoons: texture stretched along the bands
    streak = ndimage.gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), (0.8, 4))
    streak /= streak.std() + 1e-9
    detail = bands + 0.18 * tex + 0.22 * streak
    for _ in range(5):
        oy, ox = rng.uniform(-0.6, 0.6, 2)
        ry, rx = rng.uniform(0.04, 0.1), rng.uniform(0.08, 0.2)
        s = rng.choice([-1.2, 1.0])
        detail += s * np.exp(-(((y - oy) / ry) ** 2 + ((x - ox) / rx) ** 2))
    img = np.empty((size, size, 3), np.float32)
    for ch in range(3):
        img[:, :, ch] = _COLOUR[ch] * limb * (1 + _BAND_CONTRAST[ch] * detail * 0.5)
    img *= inside[:, :, None]
    # a soft limb edge, as a real disk has after the telescope
    img = ndimage.gaussian_filter(img, (0.7, 0.7, 0))
    return np.clip(img, 0, None)


def _smooth_field(rng, size: int, corr: float) -> np.ndarray:
    f = ndimage.gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), corr)
    return f / (f.std() + 1e-9)


def simulate(n_frames: int = 400, size: int = 320, radius: float = 80, seed: int = 1,
             depth: int = 8, distortion: float = 1.0, tiptilt: float = 3.0
             ) -> Tuple[np.ndarray, Iterator[np.ndarray]]:
    """``(truth, frames)``: truth (size, size, 3) 0..1, and a generator of Bayer RGGB
    mosaics (uint8 or uint16)."""
    truth = truth_image(size, radius, seed)
    peak = 200.0 if depth == 8 else 3000.0
    sky = 6.0 if depth == 8 else 90.0
    read = 1.5 if depth == 8 else 20.0
    gain = 1.0 if depth == 8 else 0.25        # ADU per electron, sets the shot noise
    corr = radius / 3

    def gen():
        rng = np.random.default_rng(seed + 1000)
        yy, xx = np.mgrid[:size, :size].astype(np.float32)
        for _ in range(n_frames):
            ty, tx = rng.normal(0, tiptilt, 2)
            dy = distortion * _smooth_field(rng, size, corr)
            dx = distortion * _smooth_field(rng, size, corr)
            moved = np.empty_like(truth)
            for ch in range(3):
                moved[:, :, ch] = ndimage.map_coordinates(
                    truth[:, :, ch], [yy - ty - dy, xx - tx - dx], order=1, mode='constant')
            lo = rng.uniform(0.7, 1.6)
            hi = rng.uniform(2.2, 3.6)
            m = 1 / (1 + np.exp(-2.5 * _smooth_field(rng, size, radius / 2.5)))
            a = ndimage.gaussian_filter(moved, (lo, lo, 0))
            b = ndimage.gaussian_filter(moved, (hi, hi, 0))
            img = (1 - m[:, :, None]) * a + m[:, :, None] * b
            img = img * peak * rng.uniform(0.95, 1.05) + sky
            mosaic = np.empty((size, size), np.float32)
            mosaic[0::2, 0::2] = img[0::2, 0::2, 0]
            mosaic[0::2, 1::2] = img[0::2, 1::2, 1]
            mosaic[1::2, 0::2] = img[1::2, 0::2, 1]
            mosaic[1::2, 1::2] = img[1::2, 1::2, 2]
            electrons = rng.poisson(np.clip(mosaic, 0, None) / gain) * gain
            out = electrons + rng.normal(0, read, mosaic.shape)
            hi_val = 255 if depth == 8 else 65535
            yield np.clip(np.round(out), 0, hi_val).astype(np.uint8 if depth == 8 else np.uint16)

    return truth, gen()


# Moon-like colour (sunlight on regolith, a little red)
_MOON = (1.0, 0.93, 0.82)
_SITES = {'RGGB': ('R', 'G', 'G', 'B'), 'BGGR': ('B', 'G', 'G', 'R'),
          'GRBG': ('G', 'R', 'B', 'G'), 'GBRG': ('G', 'B', 'R', 'G')}


def truth_surface(height: int, width: int, seed: int = 1, limb: bool = True) -> np.ndarray:
    """(height, width, 3) float32 in 0..1: a cratered surface filling the frame (Moon-like,
    not the Moon), with dark maria and, when ``limb``, the edge of a disk larger than the
    frame cutting off one corner into black sky."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    maria = ndimage.gaussian_filter(rng.standard_normal((height, width)).astype(np.float32),
                                    min(height, width) / 8)
    maria /= maria.std() + 1e-9
    albedo = 0.75 - 0.25 * np.clip(maria, -1.2, 1.5)
    tex = ndimage.gaussian_filter(rng.standard_normal((height, width)).astype(np.float32), 1.0)
    tex /= tex.std() + 1e-9
    relief = 0.05 * tex
    for _ in range(int(height * width / 1500)):
        cy, cx = rng.uniform(0, height), rng.uniform(0, width)
        r = rng.pareto(2.0) * 3 + 2
        d = np.hypot(yy - cy, xx - cx) / r
        # a sunward-lit bowl: dark floor on one side, bright rim on the other
        bowl = np.exp(-d ** 2 * 3) * (-0.35 + 0.25 * (xx - cx) / (r + 1e-6))
        rim = 0.25 * np.exp(-((d - 1.0) / 0.18) ** 2)
        relief += np.where(d < 2.5, bowl + rim, 0.0)
    img = np.clip(albedo * (1 + relief), 0, None)
    if limb:
        c = (height * 1.35, width * 1.25)
        rr = np.hypot(yy - c[0], xx - c[1])
        edge = min(height, width) * 1.3 + 0.0 * rr
        img = img * np.clip((edge - (rr - max(height, width) * 0.6)) / 3.0, 0, 1)
    out = np.empty((height, width, 3), np.float32)
    for ch in range(3):
        out[:, :, ch] = _MOON[ch] * img
    return ndimage.gaussian_filter(np.clip(out, 0, None), (0.7, 0.7, 0))


def mosaic_of(img: np.ndarray, pattern: str = 'RGGB') -> np.ndarray:
    """Sample an (h, w, 3) image through a Bayer colour filter: (h, w)."""
    ch = {'R': 0, 'G': 1, 'B': 2}
    sites = _SITES[pattern]
    out = np.empty(img.shape[:2], np.float32)
    for k, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        out[dy::2, dx::2] = img[dy::2, dx::2, ch[sites[k]]]
    return out


def simulate_surface(n_frames: int = 200, height: int = 240, width: int = 320, seed: int = 1,
                     pattern: str = 'GRBG', distortion: float = 1.0, tiptilt: float = 2.0,
                     drift: float = 12.0, limb: bool = True,
                     channel_gain: Tuple[float, float, float] = (0.55, 1.0, 0.7)
                     ) -> Tuple[np.ndarray, Iterator[np.ndarray]]:
    """``(truth, frames)``: a frame-filling surface (``truth_surface``) seen through the
    same atmosphere as ``simulate``, drifting ``drift`` px across the capture, sampled
    as an 8-bit ``pattern`` mosaic with the sensor's channel gains (a colour sensor sees
    green brightest), the way a smart telescope's RAW AVI holds it."""
    big_h, big_w = height + 2 * int(drift + 4 * tiptilt + 8), width + 2 * int(drift + 4 * tiptilt + 8)
    truth_big = truth_surface(big_h, big_w, seed, limb=limb)
    oy, ox = (big_h - height) // 2, (big_w - width) // 2
    truth = truth_big[oy:oy + height, ox:ox + width]
    corr = min(height, width) / 8

    def gen():
        rng = np.random.default_rng(seed + 1000)
        yy, xx = np.mgrid[:height, :width].astype(np.float32)
        for k in range(n_frames):
            f = k / max(n_frames - 1, 1) - 0.5
            ty, tx = rng.normal(0, tiptilt, 2) + (0.4 * drift * f, drift * f)
            dy = distortion * _smooth_field(rng, max(height, width), corr)[:height, :width]
            dx = distortion * _smooth_field(rng, max(height, width), corr)[:height, :width]
            moved = np.empty((height, width, 3), np.float32)
            for ch in range(3):
                moved[:, :, ch] = ndimage.map_coordinates(
                    truth_big[:, :, ch], [yy + oy - ty - dy, xx + ox - tx - dx], order=1,
                    mode='nearest') * channel_gain[ch]
            lo = rng.uniform(0.7, 1.6)
            hi = rng.uniform(2.2, 3.6)
            m = 1 / (1 + np.exp(-2.5 * _smooth_field(rng, max(height, width), corr * 1.5)[:height, :width]))
            a = ndimage.gaussian_filter(moved, (lo, lo, 0))
            b = ndimage.gaussian_filter(moved, (hi, hi, 0))
            img = ((1 - m[:, :, None]) * a + m[:, :, None] * b) * 200.0 * rng.uniform(0.95, 1.05) + 4.0
            electrons = rng.poisson(np.clip(mosaic_of(img, pattern), 0, None))
            out = electrons + rng.normal(0, 1.5, (height, width))
            yield np.clip(np.round(out), 0, 255).astype(np.uint8)

    return truth, gen()


def write_ser(path: str, frames, width: int, height: int, depth: int = 8,
              color_id: int = 8) -> int:
    """Write frames (iterable of 2-D arrays) as a SER file; returns the frame count."""
    n = 0
    with open(path, 'wb') as fh:
        fh.write(b'\x00' * 178)
        for fr in frames:
            a = np.asarray(fr)
            fh.write(a.astype('<u2' if depth > 8 else np.uint8).tobytes())
            n += 1
        fh.seek(0)
        fh.write(struct.pack('<14s7i40s40s40sqq', b'LUCAM-RECORDER', 0, color_id, 0,
                             width, height, depth, n, b'simulated'.ljust(40),
                             b'simulated'.ljust(40), b'simulated'.ljust(40), 0, 0))
    return n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('output')
    p.add_argument('--frames', type=int, default=400)
    p.add_argument('--size', type=int, default=320)
    p.add_argument('--radius', type=float, default=80)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--depth', type=int, choices=[8, 16], default=8)
    p.add_argument('--distortion', type=float, default=1.0,
                   help='RMS local distortion in px (0 = whole-frame motion only)')
    p.add_argument('--truth', default=None, help='also save the true image as .npy here')
    a = p.parse_args(argv)
    truth, frames = simulate(a.frames, a.size, a.radius, a.seed, a.depth, a.distortion)
    write_ser(a.output, frames, a.size, a.size, a.depth)
    if a.truth:
        np.save(a.truth, truth)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
