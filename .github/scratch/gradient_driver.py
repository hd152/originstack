"""Scratch (not for main): run the two gradient checks on one sample session.

    python gradient_driver.py SESSION_DIR NAME [--dust-map PATH] [--halpha-map PATH]

Sky-level check on the session's lights (calibrated with its own dark/bias/flat when present),
then the dust/H-alpha check on a quick unregistered mean of the lights, split into its Bayer
colours at half resolution, with the WCS from the frames or the session's info.json.
"""
import argparse
import glob
import importlib.util
import math
import os
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sky_level_check as slc  # noqa: E402
import dust_reference_check as drc     # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
_spec = importlib.util.spec_from_file_location('session_info', os.path.join(REPO, 'src', 'session_info.py'))
session_info = importlib.util.module_from_spec(_spec)
sys.modules['session_info'] = session_info
_spec.loader.exec_module(session_info)


def kind(path, h):
    n = os.path.basename(path).lower()
    t = str(h.get('IMAGETYP', '')).lower()
    if 'dark' in n or t.startswith('dark'):
        return 'dark'
    if 'flat' in n or 'flat' in t:
        return 'flat'
    if 'bias' in n or 'offset' in n or t.startswith(('bias', 'offset', 'zero')) or h.get('EXPTIME', 1) == 0:
        return 'bias'
    if 'stack' in n or 'master' in n or h.get('NAXIS', 0) != 2:
        return 'other'
    return 'light'


def master(items, n=12):
    if not items:
        return None
    pick = items[:: max(1, len(items) // n)][:n]
    return np.median(np.stack([fits.getdata(p).astype(np.float32) for p, _ in pick]), axis=0)


def bayer_rgb(a, pattern):
    pattern = (pattern or 'RGGB').upper()[:4]
    H, W = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    sites = {(0, 0): pattern[0], (0, 1): pattern[1], (1, 0): pattern[2], (1, 1): pattern[3]}
    planes = {'R': [], 'G': [], 'B': []}
    for (dy, dx), c in sites.items():
        planes[c].append(a[dy:H:2, dx:W:2])
    return np.stack([np.mean(planes[c], axis=0) for c in 'RGB'])


def wcs_header(lh, sess_dir, shape):
    keys = ('CTYPE1', 'CTYPE2', 'CRVAL1', 'CRVAL2', 'CRPIX1', 'CRPIX2', 'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2',
            'CDELT1', 'CDELT2', 'PC1_1', 'PC1_2', 'PC2_1', 'PC2_2', 'CROTA2')
    if 'CTYPE1' in lh and 'CRVAL1' in lh:
        h = fits.Header()
        for k in keys:
            if k in lh:
                h[k] = lh[k]
        return h, 'frame header'
    for root, _dirs, _files in os.walk(sess_dir):
        si = session_info.load_session_info(root)
        if si is not None and si.has_wcs:
            h = fits.Header()
            for k, (v, c) in session_info.build_wcs_keywords(si).items():
                h[k] = (v, c)
            return h, f'info.json ({os.path.relpath(root, sess_dir) or "."})'
    return None, 'none'


def half_res(h):
    """WCS of the 2x2-binned grid."""
    h = h.copy()
    for k in ('CRPIX1', 'CRPIX2'):
        if k in h:
            h[k] = (h[k] - 0.5) / 2.0 + 0.5
    for k in ('CD1_1', 'CD1_2', 'CD2_1', 'CD2_2', 'CDELT1', 'CDELT2'):
        if k in h:
            h[k] = h[k] * 2.0
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('session')
    ap.add_argument('name')
    ap.add_argument('--dust-map')
    ap.add_argument('--halpha-map')
    ap.add_argument('--max-frames', type=int, default=300)
    ap.add_argument('--skip-sky', action='store_true')
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.session, '**', '*.fit*'), recursive=True))
    groups = {'light': [], 'dark': [], 'flat': [], 'bias': [], 'other': []}
    for p in files:
        try:
            h = fits.getheader(p)
        except Exception:
            continue
        if h.get('NAXIS', 0) < 2:
            continue
        groups[kind(p, h)].append((p, h))
    print(f"\n######## {a.name}: " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()))
    if len(groups['light']) < 20:
        print("RESULT too few lights")
        return
    by_dir = {}
    for p, h in groups['light']:
        by_dir.setdefault(os.path.dirname(p), []).append((p, h))
    lights = max(by_dir.values(), key=len)
    shape = (lights[0][1].get('NAXIS2'), lights[0][1].get('NAXIS1'))
    lights = [(p, h) for p, h in lights if (h.get('NAXIS2'), h.get('NAXIS1')) == shape]
    lights.sort(key=lambda t: str(t[1].get('DATE-OBS', t[0])))
    lh = lights[0][1]
    print(f"lights: {len(lights)} in {os.path.relpath(os.path.dirname(lights[0][0]), a.session)}; "
          f"{shape[1]}x{shape[0]}; exp {lh.get('EXPTIME')}; gain/iso {lh.get('GAIN') or lh.get('ISOSPEED')}; "
          f"bayer {lh.get('BAYERPAT')}; filter {lh.get('FILTER')}; camera {lh.get('INSTRUME') or lh.get('CAMERA')}; "
          f"first {lh.get('DATE-OBS')} last {lights[-1][1].get('DATE-OBS')}")

    lexp = float(lh.get('EXPTIME') or 0)
    darks = [(p, h) for p, h in groups['dark'] if (h.get('NAXIS2'), h.get('NAXIS1')) == shape]
    darks_m = [(p, h) for p, h in darks if lexp and abs(float(h.get('EXPTIME') or 0) - lexp) <= 0.02 * lexp]
    biases = [(p, h) for p, h in groups['bias'] if (h.get('NAXIS2'), h.get('NAXIS1')) == shape]
    flats = [(p, h) for p, h in groups['flat'] if (h.get('NAXIS2'), h.get('NAXIS1')) == shape]
    dark = master(darks_m) if darks_m else master(biases)
    dark_note = (f"dark ({len(darks_m)} matching exposure)" if darks_m
                 else (f"bias ({len(biases)})" if biases else "none"))
    flat = master(flats)
    if flat is not None:
        b = master(biases)
        if b is not None:
            flat = flat - b
        flat = np.clip(flat / float(np.median(flat)), 0.2, 5.0)
    print(f"calibration: subtract {dark_note}; flat {'yes (' + str(len(flats)) + ')' if flat is not None else 'none'}")

    if len(lights) > a.max_frames:
        idx = np.linspace(0, len(lights) - 1, a.max_frames).round().astype(int)
        lights_used = [lights[i] for i in idx]
    else:
        lights_used = lights
    paths = [p for p, _ in lights_used]
    slc.find_frames = lambda folder: paths
    if not a.skip_sky:
        try:
            B, noise, n = slc.load_session(a.session, dark, flat, 64, a.max_frames, a.name)
            print("SKY-LEVEL CHECK")
            slc.report(a.name, B, noise, n)
        except SystemExit as e:
            print(f"sky-level check failed: {e}")
        except Exception as e:
            print(f"sky-level check failed: {type(e).__name__}: {e}")

    if not a.dust_map:
        print("dust check skipped: no dust map")
        return
    hw, src = wcs_header(lh, a.session, shape)
    print(f"WCS source: {src}")
    if hw is None:
        print("dust check skipped: no WCS")
        return
    pick = lights[:: max(1, len(lights) // 60)][:60]
    acc = None
    for p, _ in pick:
        x = fits.getdata(p).astype(np.float32)
        if dark is not None:
            x = x - dark
        if flat is not None:
            x = x / flat
        acc = x if acc is None else acc + x
    mean = acc / len(pick)
    rgb = bayer_rgb(mean, lh.get('BAYERPAT') or 'RGGB') if mean.ndim == 2 else mean
    out = os.path.join(os.environ.get('RUNNER_TEMP', '/tmp'), f'{a.name}_mean.fits')
    fits.PrimaryHDU(rgb.astype(np.float32), header=half_res(hw)).writeto(out, overwrite=True)
    drc.BLOCK = 32          # 64 raw px on the half-resolution grid
    dust = drc.load_healpix(a.dust_map)
    halpha = drc.load_healpix(a.halpha_map) if a.halpha_map and os.path.exists(a.halpha_map) else None
    print(f"DUST CHECK (mean of {len(pick)} unregistered lights)")
    try:
        drc.check_stack(out, dust, halpha)
    except Exception as e:
        print(f"dust check failed: {type(e).__name__}: {e}")


if __name__ == '__main__':
    main()
