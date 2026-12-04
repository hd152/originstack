"""How much flickering-pixel (random telegraph) noise reaches an Origin stack?

Research tool (2026-12, dev-notes/research-2026-12.md). Reads one session's raw light
frames (a central crop, sensor coordinates, no registration), and for every pixel measures
its frame-to-frame noise after removing slow changes: the residual against a running
temporal median (sky level, transparency and objects drifting across the sensor change
slowly; a flicker changes from one frame to the next). Each pixel's robust temporal sigma is
divided by the median sigma of its same-colour neighbours (a 15 x 15 block of its Bayer
plane), so a ratio of 1 is an ordinary pixel.

Reported: the ratio distribution, the share of pixels above 1.5 / 2 / 3, and the extra
variance those pixels add, as a share of the frame's total. That share is an upper bound on
what per-pixel weights could take out of the stack's variance (drift moves every sky point
over different pixels, so a stack pixel carries the session's average of it).

Usage: python tools/eval_pixel_flicker.py SESSION_DIR [--crop 1024] [--max-frames 150]
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np


def load_crop(path, crop):
    from astropy.io import fits
    d = fits.getdata(path)
    h, w = d.shape
    y0 = (h // 2 - crop // 2) & ~1
    x0 = (w // 2 - crop // 2) & ~1
    return np.asarray(d[y0:y0 + crop, x0:x0 + crop], dtype=np.uint16)


def plane_block_median(a, block=15):
    """Median of each pixel's same-colour neighbours: per Bayer plane, a block median."""
    from scipy.ndimage import median_filter
    out = np.empty_like(a)
    for dy in (0, 1):
        for dx in (0, 1):
            out[dy::2, dx::2] = median_filter(a[dy::2, dx::2], size=block, mode='reflect')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('session')
    ap.add_argument('--crop', type=int, default=1024)
    ap.add_argument('--max-frames', type=int, default=150)
    ap.add_argument('--window', type=int, default=9, help='running temporal median, frames')
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(a.session, 'Light*.fits')))[:a.max_frames]
    if len(files) < 3 * a.window:
        raise SystemExit(f'{len(files)} frames: too few')
    cube = np.stack([load_crop(f, a.crop) for f in files])           # (T, H, W) uint16
    T = cube.shape[0]
    half = a.window // 2
    resid = np.empty((T - 2 * half, a.crop, a.crop), np.float32)
    for r0 in range(0, a.crop, 128):                                 # row bands: memory
        blk = cube[:, r0:r0 + 128].astype(np.float32)
        from numpy.lib.stride_tricks import sliding_window_view
        med = np.median(sliding_window_view(blk, a.window, axis=0), axis=-1)   # (T-2h, b, W)
        resid[:, r0:r0 + 128] = blk[half:T - half] - med
    mean = cube.mean(axis=0, dtype=np.float64).astype(np.float32)
    del cube
    # robust temporal sigma per pixel; and a 4-sigma-clipped std (what survives rejection)
    mad = 1.4826 * np.median(np.abs(resid - np.median(resid, axis=0)), axis=0)
    clip = np.abs(resid) < 4.0 * np.maximum(mad, 1e-3)[None]
    cstd = np.sqrt((np.where(clip, resid, 0.0) ** 2).sum(0) / np.maximum(clip.sum(0), 1))
    del resid, clip
    for name, s in (('MAD sigma', mad), ('clipped std', cstd)):
        ref = plane_block_median(s)
        r = s / np.maximum(ref, 1e-3)
        excess = np.clip(r ** 2 - 1.0, 0.0, None)
        flag = r > 1.5
        share = float(excess[flag].sum() / r.size)          # extra variance of flagged pixels
        print(f'{name:12s}: median sigma {np.median(s):.1f} ADU; ratio > 1.5: {100 * flag.mean():.3f}%  '
              f'> 2: {100 * (r > 2).mean():.3f}%  > 3: {100 * (r > 3).mean():.3f}%  '
              f'extra variance of the > 1.5 pixels: {100 * share:.2f}% of the frame\'s')
    hot = mean - plane_block_median(mean)
    hs = hot > 10 * np.median(mad)
    print(f'hot by mean (> 10 sigma over neighbours): {100 * hs.mean():.3f}%; '
          f'{100 * ((cstd / np.maximum(plane_block_median(cstd), 1e-3) > 1.5) & hs).sum() / max(hs.sum(), 1):.0f}% '
          f'of them also flicker')
    print(f'{T} frames, {a.crop} px crop, window {a.window}: {os.path.basename(os.path.normpath(a.session))}')


if __name__ == '__main__':
    main()
