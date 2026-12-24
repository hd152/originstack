"""Frames of a star seen through a grating, with the truth known (tests, ``originstack.py spectrum``).

    python tools/simulate_spectrum.py OUT_DIR [--star A|K] [--frames 12] [--angle 36] [--nm-per-px 0.18]

A Bayer sensor with an IR-cut filter, a slightly bent dispersion, a drifting star, field stars that
turn around the middle of the frame while the spectrum keeps its direction, photon and read noise.
The filter curves are made up on purpose: they cross at other wavelengths than the program assumes.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

GAIN = 0.5              # e-/ADU
PEDESTAL = 800.0


def _bell(x, mid, w, p=2.0):
    return np.exp(-0.5 * np.abs((x - mid) / w) ** p)


def sensor(nm):
    """(3, N) response of R, G, B: blue = green near 497 nm, green = red near 572 nm."""
    cut = 1.0 / ((1 + np.exp(-(nm - 398) / 4.0)) * (1 + np.exp((nm - 694) / 3.0)))
    r = 0.80 * _bell(nm, 612, 36, 2.6) + 0.45 / (1 + np.exp(-(nm - 625) / 9.0)) * _bell(nm, 650, 60) + 0.03
    g = 0.95 * _bell(nm, 532, 34, 2.4) + 0.07
    b = 0.82 * _bell(nm, 456, 32, 2.5) + 0.04
    return np.stack([r, g, b]) * cut


def star_light(nm, kind='A'):
    """Relative photons per nm with the lines of a hot (A) or cool (K) star, and the air's oxygen."""
    t = 9600.0 if kind == 'A' else 4400.0
    y = (nm / 550.0) ** -4 / (np.exp(1.4388e7 / (nm * t)) - 1) * (np.exp(1.4388e7 / (550.0 * t)) - 1)
    if kind == 'A':
        for lam, depth, w in ((656.28, .55, 1.3), (486.13, .62, 1.5), (434.05, .62, 1.5), (410.17, .62, 1.5),
                              (397.01, .6, 1.4), (388.9, .55, 1.2)):
            y *= 1 - depth * (0.6 * _bell(nm, lam, 0.8 * w) + 0.4 / (1 + ((nm - lam) / (1.8 * w)) ** 2))
    else:
        for lam, depth, w in ((393.37, .8, 1.5), (396.85, .8, 1.5), (430.8, .45, 1.2), (517.5, .4, 1.0),
                              (589.3, .5, .6), (656.28, .2, .3), (486.13, .15, .3), (438.4, .35, .5),
                              (526.9, .25, .5), (495.7, .18, .5), (422.7, .5, .5), (610.3, .12, .4), (649.5, .15, .4)):
            y *= 1 - depth * _bell(nm, lam, w)
        rng = np.random.default_rng(5)                  # the many weak metal lines
        for lam, depth in zip(rng.uniform(395, 690, 160), rng.uniform(0.02, 0.12, 160)):
            y *= 1 - depth * _bell(nm, lam, 0.25)
    y *= 1 - 0.35 * np.where(nm > 686.7, np.exp(-(nm - 686.7) / 1.2), 0.0)
    return y


def nm_at(s, nm_per_px, nm_mid=545.0, bend=2.0e-6):
    """Wavelength ``s`` px along the streak from the frame's middle."""
    return nm_mid + nm_per_px * (s + bend * s ** 2)


def render(shape=(1080, 1920), angle=36.0, nm_per_px=0.18, kind='A', peak=9000.0, drift=(0.0, 0.0),
           field_turn=0.0, seed=0, fwhm=3.2, pattern='GRBG', colour='bayer', n_stars=60, sky=350.0, noise=True):
    """One frame (float32 ADU). ``colour``: 'bayer', 'rgb' (H, W, 3) or 'mono'."""
    h, w = shape
    rng = np.random.default_rng(seed)
    a = math.radians(angle)
    c, s_ = math.cos(a), math.sin(a)
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    dx, dy = xx - w / 2 - drift[0], yy - h / 2 - drift[1]
    along, across = dx * c + dy * s_, dy * c - dx * s_
    across = across - 1.2 * (along / 1000.0) ** 2           # the lens bends it a little
    reach = int(math.hypot(h, w))
    fine = np.arange(-reach, reach, 0.25)
    nm = nm_at(fine, nm_per_px)
    light = np.where((nm > 300) & (nm < 1000), 1.0, 0.0) * star_light(np.clip(nm, 300, 1000), kind)
    chan = light * sensor(nm)
    if colour == 'mono':
        chan = chan.sum(axis=0, keepdims=True)
    chan *= peak / chan.max()
    from scipy.ndimage import gaussian_filter1d
    img = np.zeros((len(chan), h, w))
    near = np.abs(across) < 40
    for frac, sig in ((0.85, fwhm / 2.355), (0.15, 2.2 * fwhm / 2.355)):
        for k, f in enumerate(chan):
            fs = gaussian_filter1d(f, sig / 0.25)
            img[k][near] += frac * np.interp(along[near], fine, fs) * (fwhm / 2.355 / sig) \
                * np.exp(-0.5 * (across[near] / sig) ** 2)
    stars = np.random.default_rng(77)                       # the same field in every frame
    turn = math.radians(field_turn)
    for _ in range(n_stars):
        x0, y0 = stars.uniform(-w / 2, w / 2), stars.uniform(-h / 2, h / 2)
        amp = 10 ** stars.uniform(2.3, 4.5)
        tint = stars.uniform(0.6, 1.0, 3)
        x = w / 2 + x0 * math.cos(turn) - y0 * math.sin(turn)
        y = h / 2 + x0 * math.sin(turn) + y0 * math.cos(turn)
        xi, yi = int(x), int(y)
        if not (12 < xi < w - 12 and 12 < yi < h - 12):
            continue
        box = np.s_[yi - 12:yi + 13, xi - 12:xi + 13]
        g = amp * np.exp(-0.5 * ((xx[box] - x) ** 2 + (yy[box] - y) ** 2) / (fwhm / 2.355) ** 2)
        for k in range(len(img)):
            img[k][box] += g * (tint[k] if len(img) == 3 else 1.0)
    for k in range(len(img)):
        img[k] += sky * (1 + 0.1 * dx / w) * ((1.0, 1.3, 0.9)[k] if len(img) == 3 else 1.0)
    if colour == 'bayer':
        m = np.array([['RGB'.index(pattern[0]), 'RGB'.index(pattern[1])],
                      ['RGB'.index(pattern[2]), 'RGB'.index(pattern[3])]])[yy.astype(int) % 2, xx.astype(int) % 2]
        out = np.take_along_axis(img, m[None], axis=0)[0]
    else:
        out = img[0] if colour == 'mono' else np.moveaxis(img, 0, -1)
    if noise:
        out = rng.poisson(np.maximum(out * GAIN, 0)) / GAIN + rng.normal(0, 12.0, out.shape)
    return np.clip(np.round(out + PEDESTAL), 0, 65535).astype(np.float32)


def write_session(folder, n=12, kind='A', **kw):
    from src import fits_file as fits
    from src.utils import write_fits
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = render(kind=kind, drift=(1.7 * i, -0.9 * i), field_turn=0.35 * i, seed=100 + i, **kw)
        hdu = fits.PrimaryHDU(img.astype(np.uint16))
        for k, v in (('IMAGETYP', 'Light'), ('BAYERPAT', kw.get('pattern', 'GRBG')), ('EXPTIME', 10.0),
                     ('OBJECT', f'Simulated {kind} star'), ('DATE-OBS', f'2026-12-01T03:{i // 6:02d}:{i % 6 * 10:02d}')):
            hdu.header[k] = v
        write_fits(hdu, str(folder / f'Light_{i:04d}.fits'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('out')
    p.add_argument('--star', choices=('A', 'K'), default='A')
    p.add_argument('--frames', type=int, default=12)
    p.add_argument('--angle', type=float, default=36.0)
    p.add_argument('--nm-per-px', type=float, default=0.18)
    a = p.parse_args()
    write_session(a.out, a.frames, a.star, angle=a.angle, nm_per_px=a.nm_per_px)
