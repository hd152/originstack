#!/usr/bin/env python3
"""Quick check: does a session's gradient follow its sky level?

Idea 1 of the gradient research doc: light pollution and flat-field error on a bright sky
both grow when the sky brightens; the target does not. If, block by block in sensor
coordinates, the frames' background shape follows each frame's sky level, the slope of that
relation is the gradient pattern, measured even under a nebula that fills the frame.

This script answers, before anything is built:
  * how much the sky level changes through the session (the method needs range),
  * what share of the frame-to-frame change in background *shape* follows the sky level,
  * how big the sky-proportional gradient is in the final stack (ADU and % of sky),
  * whether the slope map is reliable (odd frames vs even frames),
  * with --compare, whether two sessions give the same pattern (an instrumental one should).

Caveat: anything that changes steadily through the session also changes with the sky level
when the sky changes steadily (a run into twilight): field drift and rotation move the target
across blocks and leak into the slope. On a synthetic session with a 3 px drift that leak was
0.12% of sky, against a 1.85% planted pattern recovered at 1.85%. Treat a sky-proportional
gradient well above that, with a high odd/even correlation, as real.

Input: a folder of raw light frames (FITS, Bayer or mono, as the telescope wrote them), and
optionally the session's master dark and flat. Frames are binned 2x2 (one value per Bayer
cell), cut into blocks and reduced to block medians; nothing is registered, so the numbers are
in sensor coordinates. It reads only. With --save it also writes the slope map as FITS.

Needs numpy and astropy (both in OriginStack's environment).

    python sky_level_check.py "D:/Origin/2025-11-10 Pleiades/Light"
    python sky_level_check.py LIGHTS --dark master_dark.fits --flat master_flat.fits
    python sky_level_check.py NIGHT1_LIGHTS --compare NIGHT2_LIGHTS
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

SKIP_WORDS = ('dark', 'flat', 'bias', 'offset', 'stack', 'master')


def find_frames(folder):
    files = []
    for ext in ('*.fit', '*.fits', '*.fts', '*.FIT', '*.FITS', '*.FTS'):
        files.extend(glob.glob(os.path.join(folder, ext)))
    files = sorted(set(files))
    return [f for f in files if not any(w in os.path.basename(f).lower() for w in SKIP_WORDS)]


def read_fits(path):
    from astropy.io import fits
    with fits.open(path, memmap=False) as hdul:
        hdu = next(h for h in hdul if h.data is not None and h.data.ndim >= 2)
        return np.asarray(hdu.data, dtype=np.float32), hdu.header


def to_plane(a):
    """One value per 2x2 Bayer cell (mean of the four sites); a colour cube is averaged."""
    if a.ndim == 3:
        a = a.mean(axis=0) if a.shape[0] in (3, 4) else a.mean(axis=2)
        return a
    H, W = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    return a[:H, :W].reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))


def block_medians(p, block):
    nby, nbx = p.shape[0] // block, p.shape[1] // block
    v = p[:nby * block, :nbx * block].reshape(nby, block, nbx, block)
    v = v[:, ::2, :, ::2].transpose(0, 2, 1, 3).reshape(nby, nbx, -1)
    return np.median(v, axis=2)


def pixel_noise(p):
    d = np.diff(p[::2, :2000], axis=1).ravel()
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def load_session(folder, dark, flat, block, max_frames, label):
    files = find_frames(folder)
    if not files:
        raise SystemExit(f"{folder}: no FITS light frames found")
    if len(files) > max_frames:
        idx = np.linspace(0, len(files) - 1, max_frames).round().astype(int)
        files = [files[i] for i in idx]
    rows, times, noise, shape0 = [], [], [], None
    for i, f in enumerate(files):
        try:
            a, hdr = read_fits(f)
        except Exception as e:
            print(f"  skipped {os.path.basename(f)}: {e}")
            continue
        if shape0 is None:
            shape0 = a.shape
        if a.shape != shape0:
            continue
        if dark is not None and dark.shape == a.shape:
            a = a - dark
        if flat is not None and flat.shape == a.shape:
            a = a / flat
        exp = float(hdr.get('EXPTIME', hdr.get('EXPOSURE', 1.0)) or 1.0)
        p = to_plane(a) / exp
        rows.append(block_medians(p, block))
        times.append(str(hdr.get('DATE-OBS', i)))
        if len(noise) < 5:
            noise.append(pixel_noise(p))
        if (i + 1) % 50 == 0:
            print(f"  {label}: {i + 1}/{len(files)} frames read")
    if len(rows) < 20:
        raise SystemExit(f"{folder}: only {len(rows)} usable frames; need at least 20")
    order = np.argsort(times)
    B = np.stack(rows)[order]
    return B, float(np.median(noise)), len(rows)


def fit_slopes(B):
    """Per block, robust (Tukey) fit of the shape change D = B - m on the sky level m.
    Returns slope map (nby, nbx), its standard error, explained share, sky levels."""
    T = B.shape[0]
    flat = B.reshape(T, -1).astype(np.float64)
    m = np.median(flat, axis=1)
    D = flat - m[:, None]
    x = m - m.mean()
    W = np.ones_like(D)
    for _ in range(6):
        sw = W.sum(0)
        xm = (W * x[:, None]).sum(0) / sw
        dm = (W * D).sum(0) / sw
        sxx = (W * (x[:, None] - xm) ** 2).sum(0)
        s = (W * (x[:, None] - xm) * (D - dm)).sum(0) / np.maximum(sxx, 1e-12)
        R = D - dm - s * (x[:, None] - xm)
        sig = 1.4826 * np.median(np.abs(R), axis=0) + 1e-9
        u = R / (4.685 * sig)
        W = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
    dof = np.maximum(W.sum(0) - 2, 1)
    se = np.sqrt((W * R ** 2).sum(0) / dof / np.maximum(sxx, 1e-12))
    Dc = D - D.mean(0)
    explained = 1.0 - float(np.sum(R ** 2)) / float(np.sum(Dc ** 2) + 1e-12)
    shp = B.shape[1:]
    return s.reshape(shp), se.reshape(shp), explained, m


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-12))


def report(label, B, noise, n):
    s, se, explained, m = fit_slopes(B)
    s_odd = fit_slopes(B[0::2])[0]
    s_even = fit_slopes(B[1::2])[0]
    sky_mean = float(m.mean())
    pattern = (s - np.median(s)) * sky_mean            # sky-proportional shape in the stack
    lo, hi = np.percentile(pattern, [5, 95])
    shape_mean = (B.reshape(B.shape[0], -1) - m[:, None]).mean(0)
    slo, shi = np.percentile(shape_mean, [5, 95])
    stack_noise = noise / np.sqrt(n)
    snr = np.abs(s - np.median(s)) / np.maximum(se, 1e-12)
    print(f"\n{label}: {n} frames, {B.shape[1]} x {B.shape[2]} blocks")
    print(f"  sky level (per s, after dark if given): {m.min():.1f} to {m.max():.1f}, "
          f"range {m.max() - m.min():.1f} = {100 * (m.max() - m.min()) / max(sky_mean, 1e-9):.0f}% of the mean")
    print(f"  share of the change in background shape that follows the sky level: {explained:.2f}")
    print(f"  sky-proportional gradient in the stack (5-95%): {hi - lo:.2f} per s "
          f"= {100 * (hi - lo) / max(sky_mean, 1e-9):.2f}% of sky "
          f"= {(hi - lo) / max(stack_noise, 1e-12):.1f} stack pixel sigmas")
    print(f"  whole background shape of the stack, target included (5-95%): {shi - slo:.2f} per s")
    print(f"  slope map reliability, odd vs even frames: correlation {corr(s_odd, s_even):+.2f}; "
          f"blocks with slope beyond 3 standard errors: {100 * np.mean(snr > 3):.0f}%")
    if (m.max() - m.min()) < 0.2 * sky_mean:
        print("  note: the sky changed by under 20%, so the slope is poorly constrained here")
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('lights', help='folder of raw light frames')
    ap.add_argument('--dark', help='master dark (same size as the lights)')
    ap.add_argument('--flat', help='master flat (same size as the lights; normalised here)')
    ap.add_argument('--compare', help='a second session folder from the same telescope')
    ap.add_argument('--block', type=int, default=64, help='block size in binned px (default 64)')
    ap.add_argument('--max-frames', type=int, default=300)
    ap.add_argument('--save', help='write the slope map to this FITS file')
    args = ap.parse_args(argv)
    dark = read_fits(args.dark)[0] if args.dark else None
    flat = None
    if args.flat:
        flat = read_fits(args.flat)[0]
        flat = flat / float(np.median(flat))
        flat = np.clip(flat, 0.2, 5.0)
    if dark is None:
        print("note: no dark given, so the sky level includes the camera's offset; the shape "
              "and slopes are unaffected, the % figures are lower bounds")
    B1, n1, c1 = load_session(args.lights, dark, flat, args.block, args.max_frames, 'session 1')
    s1 = report(os.path.basename(os.path.normpath(args.lights)), B1, n1, c1)
    if args.compare:
        B2, n2, c2 = load_session(args.compare, dark, flat, args.block, args.max_frames, 'session 2')
        s2 = report(os.path.basename(os.path.normpath(args.compare)), B2, n2, c2)
        if s1.shape == s2.shape:
            print(f"\nslope maps, session 1 vs session 2: correlation {corr(s1, s2):+.2f} "
                  "(high = an instrumental pattern shared between nights)")
    if args.save:
        from astropy.io import fits
        fits.PrimaryHDU(s1.astype(np.float32)).writeto(args.save, overwrite=True)
        print(f"slope map written to {args.save}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
