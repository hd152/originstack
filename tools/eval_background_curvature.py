"""How far from a plane is a real background, and is the rest one shape per instrument?
(dev-notes/research-2026-12.md #15)

    python tools/eval_background_curvature.py measure SESSION_DIR NAME --out DIR
    python tools/eval_background_curvature.py compare DIR

``measure``: the session's lights calibrated with its own dark or bias and flat, an unregistered
mean of up to 60 of them, split into Bayer colours at half resolution; DBE with galaxy settings
(patch scaled to half resolution); a robust plane and a quadratic fitted to DBE's surface on 32 px
blocks (64 raw px). Prints what each leaves in ADU, % of sky and pixel sigma of a 1-hour stack of
the session's subs, and saves the plane residual on a 24 x 36 sensor grid to ``DIR/NAME.npz``.
Use galaxy, cluster or comet sessions: DBE's surface then is mostly gradient (a large target's own
light still gets into it, e.g. M13's halo).

``compare``: pairwise shape correlation of the saved plane residuals, and for each session what a
plane plus one template learned from the other sessions (leave-one-out) leaves.
"""
import argparse
import glob
import os
import sys

import numpy as np
from astropy.io import fits
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import background as B  # noqa: E402


def kind(path, h):
    n = os.path.basename(path).lower(); t = str(h.get('IMAGETYP', '')).lower()
    if 'dark' in n or t.startswith('dark'): return 'dark'
    if 'flat' in n or 'flat' in t: return 'flat'
    if 'bias' in n or 'offset' in n or t.startswith(('bias', 'offset', 'zero')) or h.get('EXPTIME', 1) == 0: return 'bias'
    if 'stack' in n or 'master' in n or h.get('NAXIS', 0) != 2: return 'other'
    return 'light'


def master(items, n=12):
    if not items: return None
    pick = items[:: max(1, len(items) // n)][:n]
    return np.median(np.stack([fits.getdata(p).astype(np.float32) for p, _ in pick]), axis=0)


def bayer_rgb(a, pattern):
    pattern = (pattern or 'RGGB').upper()[:4]
    H, W = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    sites = {(0, 0): pattern[0], (0, 1): pattern[1], (1, 0): pattern[2], (1, 1): pattern[3]}
    planes = {'R': [], 'G': [], 'B': []}
    for (dy, dx), c in sites.items(): planes[c].append(a[dy:H:2, dx:W:2])
    return np.stack([np.mean(planes[c], axis=0) for c in 'RGB'], axis=-1)


def block_medians(a, b=32):
    hb, wb = a.shape[0] // b, a.shape[1] // b
    v = a[:hb * b, :wb * b].reshape(hb, b, wb, b).transpose(0, 2, 1, 3).reshape(hb, wb, -1)
    yy, xx = np.mgrid[0:hb, 0:wb]
    return np.median(v, axis=2).ravel(), (yy.ravel() + 0.5) / hb - 0.5, (xx.ravel() + 0.5) / wb - 0.5


def grid_resample(v, hb, wb, gh=24, gw=36):
    from scipy.ndimage import zoom
    g = v.reshape(hb, wb)
    return zoom(g, (gh / hb, gw / wb), order=1)


def robust_fit(v, y, x, deg):
    cols = [np.ones_like(y), y, x] + ([y * y, y * x, x * x] if deg >= 2 else [])
    A = np.column_stack(cols); w = np.ones(len(v))
    for _ in range(8):
        coef, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], v * np.sqrt(w), rcond=None)
        r = v - A @ coef; s = 1.4826 * np.median(np.abs(r - np.median(r)))
        if s <= 0: break
        u = r / (4.685 * s); w = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
    return v - A @ coef


def measure(a):
    files = sorted(glob.glob(os.path.join(a.session, '**', '*.fit*'), recursive=True))
    groups = {'light': [], 'dark': [], 'flat': [], 'bias': [], 'other': []}
    for p in files:
        try: h = fits.getheader(p)
        except Exception: continue
        if h.get('NAXIS', 0) < 2: continue
        groups[kind(p, h)].append((p, h))
    print(f"\n######## {a.name}: " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()))
    by_dir = {}
    for p, h in groups['light']: by_dir.setdefault(os.path.dirname(p), []).append((p, h))
    if not by_dir: print("RESULT no lights"); return
    lights = max(by_dir.values(), key=len)
    shape = (lights[0][1].get('NAXIS2'), lights[0][1].get('NAXIS1'))
    lights = sorted([(p, h) for p, h in lights if (h.get('NAXIS2'), h.get('NAXIS1')) == shape],
                    key=lambda t: str(t[1].get('DATE-OBS', t[0])))
    lh = lights[0][1]; lexp = float(lh.get('EXPTIME') or 0)
    same = lambda L: [(p, h) for p, h in L if (h.get('NAXIS2'), h.get('NAXIS1')) == shape]
    darks = [(p, h) for p, h in same(groups['dark']) if lexp and abs(float(h.get('EXPTIME') or 0) - lexp) <= 0.02 * lexp]
    biases = same(groups['bias']); flats = same(groups['flat'])
    dark = master(darks) if darks else master(biases)
    flat = master(flats)
    if flat is not None:
        b = master(biases)
        if b is not None: flat = flat - b
        flat = np.clip(flat / float(np.median(flat)), 0.2, 5.0)
    print(f"lights {len(lights)}, exp {lexp}s, bayer {lh.get('BAYERPAT')}; "
          f"subtract {'dark' if darks else ('bias' if biases else 'nothing')}; flat {'yes' if flat is not None else 'NO'}")
    pick = lights[:: max(1, len(lights) // 60)][:60]
    acc = None
    for p, _ in pick:
        x = fits.getdata(p).astype(np.float32)
        if dark is not None: x = x - dark
        if flat is not None: x = x / flat
        acc = x if acc is None else acc + x
    mean = acc / len(pick)
    rgb = bayer_rgb(mean, lh.get('BAYERPAT') or 'RGGB') if mean.ndim == 2 else np.moveaxis(mean, 0, -1)
    rgb = rgb.astype(np.float32)
    lum = rgb.mean(axis=2)
    hp = lum - ndimage.median_filter(lum, size=15)
    sig = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    star_mask = ndimage.binary_dilation(hp > 5 * sig, iterations=3).astype(np.float32)
    out = B.dynamic_background_extraction(rgb, patch_size=24, star_mask=star_mask, verbose=False,
                                          use_entropy_weights=False, diffuse_threshold_sigma=1.0)
    n_1h = 3600.0 / lexp if lexp > 0 else len(pick)
    print(f"mean of {len(pick)} lights; star mask {star_mask.mean() * 100:.1f}% of frame; "
          f"a 1-hour stack is {n_1h:.0f} subs")
    print("chan  sky ADU  DBE surface span  beyond plane       beyond quadratic   "
          "(ADU, % sky, 1-h stack px sigma)")
    keep = {'resid': [], 'sig1h': [], 'sky': []}
    for c, name in enumerate('RGB'):
        ch = rgb[:, :, c]; surf = (ch - out[:, :, c]).astype(np.float64)
        sky = float(np.median(ch))
        hpc = ch - ndimage.median_filter(ch, size=7)
        psig = 1.4826 * float(np.median(np.abs(hpc - np.median(hpc)))) * 1.2   # per-pixel noise of the mean
        sig1h = psig * np.sqrt(len(pick) / n_1h)
        v, y, x = block_medians(surf)
        span = float(np.percentile(v, 95) - np.percentile(v, 5))
        rp = robust_fit(v, y, x, 1); rq = robust_fit(v, y, x, 2)
        hb, wb = surf.shape[0] // 32, surf.shape[1] // 32
        keep['resid'].append(grid_resample(rp, hb, wb)); keep['sig1h'].append(sig1h); keep['sky'].append(sky)
        rms_p = float(np.sqrt(np.mean(rp ** 2))); rms_q = float(np.sqrt(np.mean(rq ** 2)))
        print(f"  {name}  {sky:8.1f}  {span:7.2f} ({span / sky * 100:5.2f}%)   "
              f"{rms_p:6.2f} {rms_p / sky * 100:5.2f}% {rms_p / sig1h:6.2f}s   "
              f"{rms_q:6.2f} {rms_q / sky * 100:5.2f}% {rms_q / sig1h:6.2f}s")
    np.savez(os.path.join(a.out, f'{a.name}.npz'), resid=np.array(keep['resid']),
             sig1h=np.array(keep['sig1h']), sky=np.array(keep['sky']), bayer=str(lh.get('BAYERPAT') or 'RGGB'),
             shape=np.array(shape))
    print(f"RESULT {a.name} done")


def unit(g):
    g = g - g.mean()
    n = np.sqrt((g * g).sum())
    return g / n if n > 0 else g


def compare(a):
    files = sorted(glob.glob(os.path.join(a.folder, '**', '*.npz'), recursive=True))
    S = {os.path.basename(f)[:-4]: np.load(f) for f in files}
    names = list(S)
    print(f"{len(names)} sessions: " + ", ".join(f"{n[:2]} ({str(S[n]['bayer'])})" for n in names))
    R = {n: S[n]['resid'].astype(float) for n in names}     # (3, 24, 36) ADU
    print("pairwise correlation of green plane residuals:")
    print("      " + " ".join(f"{n[:2]:>5s}" for n in names))
    for p in names:
        print(f"  {p[:2]}  " + " ".join(f"{np.sum(unit(R[p][1]) * unit(R[q][1])):5.2f}" for q in names))
    print("leave-one-out (1-h stack px sigma): plane alone -> plane + template from the others [shape match]")
    for c, cn in ((1, 'G'), (0, 'R'), (2, 'B')):
        line = []
        for n in names:
            t = unit(np.mean([unit(R[m][c]) for m in names if m != n], axis=0))
            r = R[n][c] - R[n][c].mean()
            sig = float(S[n]['sig1h'][c])
            left = r - float((r * t).sum()) * t
            line.append(f"{n[:2]} {np.sqrt((r * r).mean()) / sig:4.2f}->{np.sqrt((left * left).mean()) / sig:4.2f}"
                        f" [{np.sum(unit(r) * t):+.2f}]")
        print(f"  {cn}: " + " | ".join(line))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('measure')
    m.add_argument('session')
    m.add_argument('name')
    m.add_argument('--out', default='.')
    c = sub.add_parser('compare')
    c.add_argument('folder')
    a = ap.parse_args()
    if a.cmd == 'measure':
        os.makedirs(a.out, exist_ok=True)
        measure(a)
    else:
        compare(a)


if __name__ == '__main__':
    main()
