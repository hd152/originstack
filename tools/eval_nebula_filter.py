"""What does the Origin 'Nebula' filter pass, and which luminance suits it?

Research tool (2026-12, dev-notes/research-2026-12.md). Takes a linear stack made with
``--white-balance none --no-color-calibrate`` from a FILTER = 'Nebula' session and

1. puts it back into raw sensor units (OriginStack divides by the flat over its global
   median, so each channel carries the flat's colour; ``--flat`` undoes it),
2. measures the R/G and B/G ratios of the bright nebula (large scale, stars masked) and of
   the stars, for comparison with a sensor curve's ratios at the emission lines (IMX178:
   OIII 501 nm R/G 0.035, B/G 0.56; H-alpha 656 nm G/R 0.185, B/R 0.07),
3. compares the signal-to-noise of luminance weightings at 1, 4 and 8 px: the standard
   0.299/0.587/0.114, G only, G + B, G + 0.3 B.

Usage: python tools/eval_nebula_filter.py STACK.fits --flat FLAT.fits [--pattern RGGB]
"""
from __future__ import annotations

import argparse

import numpy as np


def flat_channel_scale(flat_path, pattern):
    from astropy.io import fits
    f = fits.getdata(flat_path).astype(np.float64)
    g = np.median(f)
    sites = {(0, 0): pattern[0], (0, 1): pattern[1], (1, 0): pattern[2], (1, 1): pattern[3]}
    vals = {c: [] for c in 'RGB'}
    for (dy, dx), c in sites.items():
        vals[c].append(f[dy::2, dx::2].ravel())
    return np.array([np.median(np.concatenate(vals[c])) / g for c in 'RGB'])


def bin_mean(a, b):
    h, w = (a.shape[-2] // b) * b, (a.shape[-1] // b) * b
    return a[..., :h, :w].reshape(*a.shape[:-2], h // b, b, w // b, b).mean((-3, -1))


def noise(img):
    from scipy.ndimage import gaussian_filter
    d = img - gaussian_filter(img, 2)
    return 1.4826 * np.median(np.abs(d - np.median(d)))


def main():
    from astropy.io import fits
    from scipy.ndimage import gaussian_filter
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('stack')
    ap.add_argument('--flat', required=True)
    ap.add_argument('--pattern', default='RGGB')
    a = ap.parse_args()
    s = fits.getdata(a.stack).astype(np.float64)
    if s.shape[-1] == 3:
        s = np.moveaxis(s, -1, 0)
    h, w = s.shape[1:]
    s = s[:, h // 10:h - h // 10, w // 10:w - w // 10]          # away from the coverage edges
    scale = flat_channel_scale(a.flat, a.pattern)
    raw = s * scale[:, None, None]
    lum = raw.mean(0)
    hp = lum - gaussian_filter(lum, 6)
    nz = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    stars = hp > 15 * nz
    from scipy.ndimage import maximum_filter
    near = maximum_filter(stars, size=11)
    big = np.stack([gaussian_filter(c, 25) for c in raw])
    big -= np.percentile(big[:, ::16, ::16].reshape(3, -1), 2, axis=1)[:, None, None]
    neb = ~near & (big[1] > np.percentile(big[1], 90))
    hpc = np.stack([c - gaussian_filter(c, 6) for c in raw])
    print(f'flat colour undone: R {scale[0]:.3f} G {scale[1]:.3f} B {scale[2]:.3f}')
    print(f'bright nebula (top 10% large-scale G, stars masked): R/G {np.median(big[0][neb] / big[1][neb]):.3f}  '
          f'B/G {np.median(big[2][neb] / big[1][neb]):.3f}')
    print(f'stars (> 15 sigma high-pass): R/G {hpc[0][stars].sum() / hpc[1][stars].sum():.3f}  '
          f'B/G {hpc[2][stars].sum() / hpc[1][stars].sum():.3f}')
    # signal in stack units (weights act on the stack the pipeline sees)
    bigs = np.stack([gaussian_filter(c, 25) for c in s])
    bigs -= np.percentile(bigs[:, ::16, ::16].reshape(3, -1), 2, axis=1)[:, None, None]
    sig = np.array([np.median(c[neb]) for c in bigs])
    combos = {'luminance': (0.299, 0.587, 0.114), 'G only': (0, 1, 0), 'G+B': (0, 0.5, 0.5),
              'G+0.3B': (0, 1, 0.3)}
    for b in (1, 4, 8):
        sb = bin_mean(s, b)
        res = []
        base = None
        for k, wts in combos.items():
            wv = np.array(wts, float)
            snr = (wv @ sig) / noise(np.tensordot(wv, sb, 1))
            base = base or snr
            res.append(f'{k} {100 * (snr / base - 1):+.0f}%')
        print(f'  SNR vs the standard luminance at {b} px: ' + ', '.join(res))


if __name__ == '__main__':
    main()
