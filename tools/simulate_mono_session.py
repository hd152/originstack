"""Simulated mono-camera session: one star field shot through a set of filters.

Writes raw single-channel lights the way a mono astro camera and its filter wheel do:
no ``BAYERPAT``, a camera name, and the filter either in each frame's ``FILTER`` header
(``--layout headers``, one folder, as N.I.N.A., ASIAIR and SharpCap write) or as the name
of a subfolder per filter (``--layout folders``, frames carry no ``FILTER``). Every filter
sees the same stars (coloured: their red, green and blue fluxes differ) and an emission
nebula that is bright in Ha, smaller in OIII and faint in SII. Frames are dithered by a
few pixels, and each filter has its own small offset, as after a filter-wheel move.

    python tools/simulate_mono_session.py OUT --filters L,R,G,B
    python tools/simulate_mono_session.py OUT --filters Ha,OIII,SII --layout folders
    python tools/simulate_mono_session.py OUT --filters Ha,OIII --format tiff --layout folders

``OUT_truth/truth_<filter>.fits`` (beside ``OUT``, not in it, so it is not taken as
lights) holds each filter's noiseless scene.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.ndimage import shift as nd_shift

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import fits_file as fits  # noqa: E402

# relative flux of a star's light through each filter, by star colour (blue, white, red)
_STAR_RESPONSE = {
    'L': (1.00, 1.00, 1.00), 'R': (0.20, 0.33, 0.55), 'G': (0.35, 0.34, 0.30),
    'B': (0.45, 0.33, 0.15), 'Ha': (0.02, 0.03, 0.05), 'OIII': (0.04, 0.03, 0.02),
    'SII': (0.02, 0.03, 0.05),
}
# nebula brightness through each filter: (Ha blob, OIII blob, SII blob)
_NEBULA_RESPONSE = {
    'L': (1.0, 0.8, 0.3), 'R': (1.0, 0.0, 0.3), 'G': (0.0, 0.6, 0.0), 'B': (0.0, 0.5, 0.0),
    'Ha': (1.0, 0.0, 0.0), 'OIII': (0.0, 1.0, 0.0), 'SII': (0.0, 0.0, 1.0),
}


def scene(filt: str, shape=(384, 384), n_stars=60, seed=7) -> np.ndarray:
    """Noiseless scene through ``filt`` (sky not included), float64."""
    rng = np.random.default_rng(seed)
    H, W = shape
    yy, xx = np.indices(shape, dtype=np.float64)
    img = np.zeros(shape)
    star_r = _STAR_RESPONSE[filt]
    for _ in range(n_stars):
        y, x = rng.uniform(16, H - 16), rng.uniform(16, W - 16)
        amp = rng.uniform(1500.0, 20000.0) * (1.0 if rng.random() > 0.1 else 3.0)
        colour = int(rng.integers(0, 3))
        sigma = 1.6
        img += amp * star_r[colour] * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2))
    cy, cx = H * 0.5, W * 0.45
    blobs = (
        (cy, cx, 70.0, 900.0),            # Ha: broad
        (cy + 10, cx + 15, 30.0, 700.0),  # OIII: compact core
        (cy - 40, cx - 30, 45.0, 400.0),  # SII: offset, fainter
    )
    for (by, bx, s, a), k in zip(blobs, _NEBULA_RESPONSE[filt]):
        if k:
            img += k * a * np.exp(-((yy - by) ** 2 + (xx - bx) ** 2) / (2 * s ** 2))
    return img


def make_session(out: str, filters, n_frames: int = 8, layout: str = 'headers',
                 fmt: str = 'fits', camera: str = 'ZWO ASI2600MM Pro', filter_header: bool = True,
                 shape=(384, 384), sky: float = 800.0, pedestal: float = 500.0,
                 seed: int = 1) -> dict:
    """Write the session; returns ``{filter: folder its lights are in}``."""
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    truth_dir = os.path.normpath(out) + '_truth'
    os.makedirs(truth_dir, exist_ok=True)
    where = {}
    for fi, filt in enumerate(filters):
        base = scene(filt, shape)
        fits.PrimaryHDU(base.astype(np.float32)).writeto(os.path.join(truth_dir, f'truth_{filt}.fits'), overwrite=True)
        folder = os.path.join(out, filt) if layout == 'folders' else out
        os.makedirs(folder, exist_ok=True)
        where[filt] = folder
        wheel = rng.uniform(-3, 3, 2)              # filter-wheel move between filters
        for i in range(n_frames):
            d = wheel + rng.uniform(-4, 4, 2)
            img = nd_shift(base, d, order=1, mode='nearest') + sky * (0.4 if filt in ('Ha', 'OIII', 'SII') else 1.0)
            img = rng.poisson(np.clip(img, 0, None)).astype(np.float64) + pedestal
            img += rng.normal(0.0, 6.0, shape)
            data = np.clip(img, 0, 65535).astype(np.uint16)
            name = f'Light_{filt}_300s_{i:03d}'
            if fmt == 'tiff':
                import tifffile
                tifffile.imwrite(os.path.join(folder, name + '.tif'), data)
                continue
            hdr = fits.Header()
            hdr['IMAGETYP'] = 'Light Frame'
            hdr['EXPTIME'] = 300.0
            if camera:
                hdr['INSTRUME'] = camera
            hdr['GAIN'] = 100
            hdr['DATE-OBS'] = f'2026-12-10T{2 + fi:02d}:{i * 5 % 60:02d}:00'
            if filter_header:
                hdr['FILTER'] = filt
            fits.PrimaryHDU(data, header=hdr).writeto(os.path.join(folder, name + '.fits'), overwrite=True)
    return where


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('out')
    p.add_argument('--filters', default='L,R,G,B', help='comma-separated: L,R,G,B,Ha,OIII,SII')
    p.add_argument('--frames', type=int, default=8, help='lights per filter (default 8)')
    p.add_argument('--layout', choices=['headers', 'folders'], default='headers')
    p.add_argument('--format', choices=['fits', 'tiff'], default='fits')
    p.add_argument('--camera', default='ZWO ASI2600MM Pro', help="INSTRUME ('' for none)")
    p.add_argument('--no-filter-header', action='store_true',
                   help='leave FILTER out of the headers (implied by --layout folders)')
    a = p.parse_args(argv)
    filters = [f.strip() for f in a.filters.split(',') if f.strip()]
    unknown = [f for f in filters if f not in _STAR_RESPONSE]
    if unknown:
        p.error(f"unknown filter(s): {', '.join(unknown)}")
    where = make_session(a.out, filters, a.frames, a.layout, a.format, a.camera,
                         filter_header=not (a.no_filter_header or a.layout == 'folders'))
    for f, d in where.items():
        print(f'  {f}: {a.frames} lights in {d}')


if __name__ == '__main__':
    main()
