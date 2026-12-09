"""Gaia check of the saturated-core network on REAL saturated stars (research, 2026-12).

No truth exists for a saturated core, but Gaia gives two independent ones: the flux-vs-G relation
fitted on the same image's unsaturated stars (with a BP-RP colour term, per channel), and the star's own
BP-RP colour. For every isolated Gaia star whose core is clipped, the aperture flux and the B/R colour of
(a) the stack as it is, (b) the classical repair, (c) the network are compared with what the relation
predicts. Usage: python tools/eval_sat_core_gaia.py STACK.fits MODEL.pt
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from astropy.io import fits  # noqa: E402
from scipy import stats  # noqa: E402

R, AP = 24, 6
CORE_FRAC = float(os.environ.get("CORE_FRAC", "0.9"))
SAT_FRAC = float(os.environ.get("SAT_FRAC", "0.92"))   # the classical repair's own threshold
GMAX = float(os.environ.get("GMAX", "99"))


def main():
    import torch
    from train_sat_core import build_net, pad

    from src.photometry import match_gaia_field
    from src.star_repair import repair_saturated_stars
    path, model = sys.argv[1], sys.argv[2]
    with fits.open(path) as h:
        d = h[0].data.astype(np.float32)
        hd = h[0].header
    if d.shape[0] == 3:
        d = np.moveaxis(d, 0, -1)
    H, W, _ = d.shape
    gm = match_gaia_field(d, hd)
    if gm is None:
        print('no Gaia match'); return
    chmax = np.array([d[..., c].max() for c in range(3)])
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    ap = np.hypot(yy, xx) <= AP
    net = build_net(torch); net.load_state_dict(torch.load(model, map_location='cpu')); net.eval()
    xs, ys = gm.x, gm.y
    d2 = (xs[:, None] - xs[None]) ** 2 + (ys[:, None] - ys[None]) ** 2
    np.fill_diagonal(d2, np.inf)
    rows = []
    for i in range(len(xs)):
        x, y = int(round(xs[i])), int(round(ys[i]))
        if not (R + 2 <= y < H - R - 2 and R + 2 <= x < W - R - 2):
            continue
        if d2[i].min() < 14 ** 2:
            continue
        p = d[y - R:y + R + 1, x - R:x + R + 1].astype(np.float64)
        bg = np.median(np.concatenate([p[0], p[-1], p[:, 0], p[:, -1]]), axis=0)
        q = p - bg
        core = (p >= CORE_FRAC * chmax).astype(np.float32)           # per channel
        ncore = int(core[:, :, 1].sum())
        peak_frac = float((p.max((0, 1))).max() / chmax.max())
        rows.append(dict(i=i, p=p, bg=bg, q=q, core=core, ncore=ncore, g=gm.g[i], c=gm.bp[i] - gm.rp[i],
                         pk=peak_frac))
    fl = lambda q: q[ap].sum(0)
    m = lambda f: -2.5 * np.log10(np.maximum(f, 1e-9))
    uns = [r for r in rows if r['ncore'] == 0 and r['pk'] < 0.6 and np.all(fl(r['q']) > 0)
           and np.isfinite(r['c']) and -0.3 < r['c'] < 2.5]
    sat = [r for r in rows if r['ncore'] >= 3 and r['g'] < GMAX and np.isfinite(r['c']) and -0.3 < r['c'] < 2.5]
    print(f'{os.path.basename(path)}: unsaturated {len(uns)}  saturated {len(sat)}  '
          f'(Gaia G {min(r["g"] for r in sat):.1f}-{max(r["g"] for r in sat):.1f} sat; '
          f'{min(r["g"] for r in uns):.1f}-{max(r["g"] for r in uns):.1f} unsat)' if sat and uns else 'too few')
    if len(uns) < 15 or len(sat) < 5:
        return
    G = np.array([r['g'] for r in uns]); C = np.array([r['c'] for r in uns])
    F = np.array([fl(r['q']) for r in uns])
    fit = [stats.theilslopes(m(F[:, k]) - G, C)[:2] for k in range(3)]
    res = np.array([m(F[:, k]) - G - (fit[k][1] + fit[k][0] * C) for k in range(3)]).T
    mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    print('relation scatter on unsaturated stars (mag, R/G/B): ' + ' '.join(f'{mad(res[:, k]):.3f}' for k in range(3)))
    # bright end of the unsaturated set: is the relation still linear there?
    br = G < np.percentile(G, 25)
    print('  brightest quartile of unsaturated: median residual (R/G/B) '
          + ' '.join(f'{np.median(res[br, k]):+.3f}' for k in range(3)))
    out = {'stack': [], 'classical': [], 'network': []}
    for r in sat:
        p, bg, q, core = r['p'], r['bg'], r['q'], r['core']
        T = np.maximum(CORE_FRAC * chmax - bg, 1e-3)
        s = float(T.mean())
        x = np.concatenate([q / s, core], 2).transpose(2, 0, 1)[None].astype(np.float32)
        with torch.no_grad():
            y = net(torch.from_numpy(pad(x[None][0:1].reshape(1, 6, 2 * R + 1, 2 * R + 1))))[:, :, 3:-4, 3:-4]
        y = y[0].numpy().transpose(1, 2, 0) * s
        net_q = np.where(core > 0, np.maximum(y, q), q)
        cls = repair_saturated_stars(np.pad(p.astype(np.float32), ((R, R), (R, R), (0, 0)), mode='edge'),
                                     wing_radius=R - 2, sat_frac=SAT_FRAC)[R:-R, R:-R] - bg
        for k, qq in (('stack', q), ('classical', cls), ('network', net_q)):
            f = fl(qq)
            mm = m(f)
            pred = np.array([fit[j][1] + fit[j][0] * r['c'] + r['g'] for j in range(3)])
            dm = mm - pred                                   # mag, +: too faint
            col = (mm[2] - mm[0]) - (pred[2] - pred[0])
            out[k].append((dm[0], dm[1], dm[2], col))
    for k, v in out.items():
        a = np.array(v)
        print(f'  {k:9s} flux error mag R/G/B median {np.median(a[:,0]):+.3f} {np.median(a[:,1]):+.3f} '
              f'{np.median(a[:,2]):+.3f}  |G| median {np.median(np.abs(a[:,1])):.3f}  '
              f'colour (B-R) error median {np.median(a[:,3]):+.3f} MAD {mad(a[:,3]):.3f}')


if __name__ == '__main__':
    main()
