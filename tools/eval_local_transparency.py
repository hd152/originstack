"""Does transparency vary across a frame enough that per-tile weights would pay?

Research tool (2026-12, dev-notes/research-2026-12.md). Proper coadd gives each frame one
transparency F_j; a thin cloud over one corner is weighted as if the whole frame were clear.
For one session's raw lights (2 x 2 superpixel luminance, no calibration: flux ratios of the
same star cancel the flat and the pedestal is subtracted with the sky annulus), stars of a
reference frame are tracked through the session (a similarity transform fitted frame to
frame), measured by aperture photometry, and each star's flux is divided by its session
median. Per frame:

* T      -- the frame's transparency (median ratio),
* a plane T(x, y) fitted to the ratios (robust), evaluated on a 4 x 4 grid of the reference
  field; its spread over the grid against T is the frame's transparency gradient,
* the SNR a per-tile weight (w = T_tile^2) would give against a per-frame weight
  (w = T^2), summed over the session, per tile: the gain proper coadd could get from tiles.

A null run with the stars' positions shuffled within each frame measures how much of the
"gain" is fitting noise; the honest gain is the difference.

Usage: python tools/eval_local_transparency.py SESSION_DIR [--max-frames 200]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.photometry_core import aperture_photometry_batch  # noqa: E402
from src.star_detect import detect_stars_matched_filter  # noqa: E402


def superpixel(path):
    from astropy.io import fits
    d = fits.getdata(path).astype(np.float32)
    h, w = (d.shape[0] // 2) * 2, (d.shape[1] // 2) * 2
    d = d[:h, :w]
    return d[0::2, 0::2] + d[0::2, 1::2] + d[1::2, 0::2] + d[1::2, 1::2]


def detect(img):
    s = detect_stars_matched_filter(img - np.median(img), fwhm=2.5)
    return np.c_[s['xcentroid'], s['ycentroid']], np.asarray(s['flux'])


def fit_similarity(src, dst):
    """dst ~ s R src + t (least squares, Umeyama without scale freedom beyond s)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sv, vt = np.linalg.svd(b.T @ a)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    s = sv.sum() / (a ** 2).sum()
    return s, R, md - s * (R @ ms)


def track(files, ref_idx, n_ref=400):
    """Positions of the reference frame's brightest stars in every frame (NaN when lost)."""
    from scipy.spatial import cKDTree
    ref_img = superpixel(files[ref_idx])
    p, f = detect(ref_img)
    keep = np.argsort(f)[::-1][:n_ref]
    ref = p[keep]
    pos = np.full((len(files), len(ref), 2), np.nan)
    pos[ref_idx] = ref
    for order in (range(ref_idx + 1, len(files)), range(ref_idx - 1, -1, -1)):
        cur = ref.copy()
        for j in order:
            q, _ = detect(superpixel(files[j]))
            if len(q) < 10:
                continue
            tree = cKDTree(q)
            # offset mode first (drift accumulates), then a similarity on matched pairs
            d, i = tree.query(cur, distance_upper_bound=25)
            ok = np.isfinite(d)
            if ok.sum() < 10:
                continue
            off = np.median(q[i[ok]] - cur[ok], axis=0)
            d, i = tree.query(cur + off, distance_upper_bound=3)
            ok = np.isfinite(d)
            if ok.sum() < 10:
                continue
            s, R, t = fit_similarity(cur[ok], q[i[ok]])
            cur = (s * (R @ cur.T)).T + t
            d, i = tree.query(cur, distance_upper_bound=2)
            ok = np.isfinite(d)
            pos[j, ok] = q[i[ok]]
            cur[ok] = q[i[ok]]
    return ref, pos


def robust_plane(x, y, v, iters=6):
    A = np.c_[np.ones_like(x), x, y]
    w = np.ones_like(v)
    for _ in range(iters):
        c = np.linalg.lstsq(A * w[:, None], v * w, rcond=None)[0]
        r = v - A @ c
        s = 1.4826 * np.median(np.abs(r)) + 1e-9
        u = r / (4.685 * s)
        w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
    return c


def gains(ratio, ref, shape, grid=4, rng=None):
    """Per-tile SNR gain of tile weights over frame weights, and per-frame gradient spread."""
    h, w = shape
    gy, gx = np.mgrid[0:grid, 0:grid]
    cx = (gx.ravel() + 0.5) / grid * w
    cy = (gy.ravel() + 0.5) / grid * h
    T, Tt = [], []
    for j in range(ratio.shape[0]):
        ok = np.isfinite(ratio[j])
        if ok.sum() < 30:
            continue
        x, y, v = ref[ok, 0], ref[ok, 1], ratio[j, ok]
        if rng is not None:
            perm = rng.permutation(len(v))
            v = v[perm]
        c = robust_plane(x / w - 0.5, y / h - 0.5, v)
        T.append(np.median(v))
        Tt.append(np.clip(c[0] + c[1] * (cx / w - 0.5) + c[2] * (cy / h - 0.5), 0.01, None))
    T, Tt = np.array(T), np.array(Tt)                       # (J,), (J, tiles)
    spread = np.std(Tt / T[:, None], axis=1)
    snr_frame = (T[:, None] * Tt).sum(0) / np.sqrt((T ** 2).sum())
    snr_tile = np.sqrt((Tt ** 2).sum(0))
    return snr_tile / snr_frame - 1.0, spread, T


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('session')
    ap.add_argument('--max-frames', type=int, default=200)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.session, 'Light*.fits')))[:a.max_frames]
    ref_idx = len(files) // 2
    ref, pos = track(files, ref_idx)
    flux = np.full(pos.shape[:2], np.nan)
    shape = None
    for j, f in enumerate(files):
        img = superpixel(f)
        shape = img.shape
        ok = np.isfinite(pos[j, :, 0])
        if ok.sum() == 0:
            continue
        fl, *_ = aperture_photometry_batch(img[..., None], pos[j, ok, 0], pos[j, ok, 1], 4.0, 7.0, 11.0)
        flux[j, ok] = fl[:, 0]
    flux[flux <= 0] = np.nan
    good = np.sum(np.isfinite(flux), axis=0) > 0.7 * len(files)
    if good.sum() < 30:
        raise SystemExit(f'{os.path.basename(os.path.normpath(a.session))}: only {good.sum()} stars '
                         f'tracked through 70% of the frames (tracking lost)')
    ratio = flux[:, good] / np.nanmedian(flux[:, good], axis=0)
    refg = ref[good]
    g, spread, T = gains(ratio, refg, shape)
    g0, spread0, _ = gains(ratio, refg, shape, rng=np.random.default_rng(0))
    name = os.path.basename(os.path.normpath(a.session))
    print(f'{name}: {len(files)} frames, {good.sum()} tracked stars; T median {np.median(T):.3f}, '
          f'5-95% {np.percentile(T, 5):.3f}-{np.percentile(T, 95):.3f}')
    print(f'  across-field spread of T per frame: median {100 * np.median(spread):.1f}%, '
          f'95th pct {100 * np.percentile(spread, 95):.1f}%, max {100 * spread.max():.1f}%  '
          f'(shuffled null: median {100 * np.median(spread0):.1f}%, max {100 * spread0.max():.1f}%)')
    print(f'  per-tile weight SNR gain: median tile {100 * np.median(g):.2f}%, best tile {100 * g.max():.2f}%  '
          f'(null {100 * np.median(g0):.2f}% / {100 * g0.max():.2f}%)')


if __name__ == '__main__':
    main()
