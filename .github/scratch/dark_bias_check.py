"""Scratch check (not for main): bias, dark and light levels of the sample sessions.

For each session: master or single bias / dark / flat levels, exposure, ISO and sensor
temperature; delta = bias - dark median (astro-analyzer reports Origin darks 120-410 ADU
below their bias); the uniform offset that light - bias - s*(dark - bias) leaves, s*delta,
with s = light / dark exposure; and that offset's vignetting-shaped residual after the flat.
"""
import os, sys, glob
import numpy as np
from astropy.io import fits

ROOT = sys.argv[1]

def kind(path, h):
    n = os.path.basename(path).lower()
    t = str(h.get('IMAGETYP', '')).lower()
    if 'dark' in n or t.startswith('dark'):
        return 'dark'
    if 'flat' in n or 'flat' in t:
        return 'flat'
    if 'bias' in n or t.startswith(('bias', 'offset', 'zero')) or h.get('EXPTIME', 1) == 0:
        return 'bias'
    return 'light'

def med(a):
    return float(np.median(a[::4, ::4]))

for sess in sorted(os.listdir(ROOT)):
    d = os.path.join(ROOT, sess)
    if not os.path.isdir(d):
        continue
    files = sorted(glob.glob(os.path.join(d, '**', '*.fit*'), recursive=True))
    groups = {'light': [], 'dark': [], 'flat': [], 'bias': []}
    for p in files:
        try:
            h = fits.getheader(p)
        except Exception:
            continue
        if h.get('NAXIS', 0) < 2:
            continue
        groups[kind(p, h)].append((p, h))
    print(f"\n=== {sess}: {', '.join(f'{k} {len(v)}' for k, v in groups.items())}")
    if not groups['light']:
        continue
    lh = groups['light'][0][1]
    print(f"  camera {lh.get('CAMERA')}  ISO {lh.get('ISOSPEED') or lh.get('GAIN')}  "
          f"exp {lh.get('EXPTIME')}  temp {lh.get('CCD-TEMP')}  creator {lh.get('CREATOR')}")
    lv = []
    for p, h in groups['light'][len(groups['light']) // 2:][:3]:
        a = fits.getdata(p).astype(np.float64)
        lv.append((med(a), float(np.percentile(a[::4, ::4], 0.5))))
    print("  lights (median, 0.5th pct): " + ", ".join(f"{m:.0f}/{q:.0f}" for m, q in lv))
    lev = {}
    for k in ('bias', 'dark', 'flat'):
        rows = []
        for p, h in groups[k][:5]:
            a = fits.getdata(p).astype(np.float64)
            rows.append(med(a))
            info = (f"    {k:5s} {os.path.relpath(p, d)}  median {med(a):.1f}  "
                    f"exp {h.get('EXPTIME')}  ISO {h.get('ISOSPEED') or h.get('GAIN')}  "
                    f"temp {h.get('CCD-TEMP')}  nstack {h.get('NSTACK') or h.get('NCOMBINE')}  "
                    f"imagetyp {h.get('IMAGETYP')}")
            print(info)
            if k == 'flat':
                sub = a[::2, ::2]
                print(f"      flat percentiles 0.01/0.1/1/50: " + " ".join(
                    f"{np.percentile(sub, q):.0f}" for q in (0.01, 0.1, 1, 50))
                    + f"  min {a.min():.0f}  BZERO {h.get('BZERO')}  BITPIX {h.get('BITPIX')}")
                for k2 in ('PEDESTAL', 'OFFSET', 'BLKLEVEL', 'CALSTAT', 'HISTORY', 'COMMENT'):
                    if k2 in h:
                        print(f"      {k2}: {str(h[k2])[:160]}")
                hh, ww = a.shape
                c = np.median(a[hh//2-64:hh//2+64, ww//2-64:ww//2+64])
                cn = np.median(a[:128, :128])
                lev['flat_corner_rel'] = (cn - lev.get('bias', 0)) / max(c - lev.get('bias', 0), 1)
        if rows:
            lev[k] = float(np.median(rows))
            lev[k + '_exp'] = float(groups[k][0][1].get('EXPTIME') or 0)
    if 'bias' in lev and 'dark' in lev:
        delta = lev['bias'] - lev['dark']
        lexp = float(lh.get('EXPTIME') or 0)
        s = lexp / lev['dark_exp'] if lev.get('dark_exp') else float('nan')
        off = s * delta
        fc = lev.get('flat_corner_rel')
        vig = off * (1 / fc - 1) if fc else float('nan')
        sky = lv[0][0] - lev['bias'] if lv else float('nan')
        print(f"  RESULT bias {lev['bias']:.0f}  dark {lev['dark']:.0f}  delta(bias-dark) {delta:+.0f} ADU"
              f"  scale {s:.2f}  offset added {off:+.0f} ADU  sky above bias {sky:.0f}"
              f"  flat corner/centre {fc if fc else float('nan'):.2f}  corner residual {vig:+.0f} ADU")
