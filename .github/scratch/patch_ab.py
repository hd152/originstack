"""Scratch (not for main): does --auto's patch weighting change the stack when the proper coadd runs?

    python patch_ab.py ON.fits OFF.fits ON.log OFF.log
"""
import re
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, '.')
from tools.check_samples import tile_noise  # noqa: E402

on, off = (np.asarray(fits.getdata(p), np.float64) for p in sys.argv[1:3])
if on.ndim == 3 and on.shape[0] == 3:
    on, off = np.moveaxis(on, 0, -1), np.moveaxis(off, 0, -1)
lum = lambda a: a.mean(axis=-1) if a.ndim == 3 else a  # noqa: E731
n_on, n_off = tile_noise(lum(on)), tile_noise(lum(off))
d = lum(on) - lum(off)
print(f"shape {on.shape}  noise on {n_on:.3f}  off {n_off:.3f}  ratio {n_on / n_off:.4f}")
print(f"difference: rms {d.std():.3f} ADU = {d.std() / n_off:.4f} sigma; p99.9 |d| {np.percentile(abs(d), 99.9):.2f}")
for label, p in (('on', sys.argv[3]), ('off', sys.argv[4])):
    t = open(p, errors='replace').read()
    m = re.search(r'Total time:\s*(?:(\d+)m\s*)?([\d.]+)s', t)
    pc = 'Proper coadd (' in t
    print(f"{label}: total {m.group(0) if m else '?'}; proper coadd ran: {pc}; "
          f"patch lines: {len(re.findall('patch', t, re.I))}")
