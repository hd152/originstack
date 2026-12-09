"""Feasibility run: restore artificially clipped bright stars (research, 2026-12).

Truth = real bright stars that did not saturate (tools/gen_sat_core_bank.py). Each patch is clipped at a
random per-channel ceiling; the network sees the clipped patch (in ceiling units) plus the clip mask and
predicts the unclipped one; only clipped pixels are replaced. Scored against the shipped classical repair
(star_repair.repair_saturated_stars) on held-out TARGETS.

Usage: python tools/train_sat_core.py --bank C:/nn_work/satcore/bank.npz --steps 6000 --out C:/nn_work/satcore/m1.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
HOLDOUT = ("Omega_Nebula", "Sunflower_Galaxy", "Sculptor_Galaxy", "Orion_Nebula", "Pleiades")
R = 24
AP = 6


def clip_patch(p, frac, chan, ):
    """Clip patch p (H,W,3) at ceilings = frac * channel-scaled luminance peak. Returns clipped, ceilings."""
    lum_pk = float(p.mean(2).max())
    T = frac * lum_pk * chan
    return np.minimum(p, T), T


def make_batch(P, rng, fr=(0.25, 0.8)):
    xs, ys, ms = [], [], []
    for p in P:
        k = rng.integers(4)
        p = np.rot90(p, k)
        if rng.random() < 0.5:
            p = p[:, ::-1]
        p = p * rng.uniform(0.7, 1.5)
        chan = rng.uniform(0.8, 1.25, size=3)
        c, T = clip_patch(p, rng.uniform(*fr), chan)
        s = float(T.mean())
        m = (c >= T - 1e-6 * abs(s)).astype(np.float32)
        xs.append(np.concatenate([c / s, m], 2)); ys.append(p / s); ms.append(m)
    f = lambda a: np.ascontiguousarray(np.stack(a).transpose(0, 3, 1, 2), dtype=np.float32)
    return f(xs), f(ys), f(ms)


def build_net(torch):
    nn = torch.nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())

    class Net(nn.Module):
        def __init__(self, c=32):
            super().__init__()
            self.e1, self.e2, self.e3 = blk(6, c), blk(c, 2 * c), blk(2 * c, 4 * c)
            self.u2, self.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), blk(4 * c, 2 * c)
            self.u1, self.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), blk(2 * c, c)
            self.out = nn.Conv2d(c, 3, 1)

        def forward(self, x):                     # x: (B,6,56,56)
            e1 = self.e1(x)
            e2 = self.e2(torch.nn.functional.max_pool2d(e1, 2))
            e3 = self.e3(torch.nn.functional.max_pool2d(e2, 2))
            d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
            d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
            return x[:, :3] + self.out(d1)        # residual on the clipped image

    torch = __import__('torch')
    return Net()


def pad(a):
    return np.pad(a, ((0, 0), (0, 0), (3, 4), (3, 4)), mode='edge')


def metrics(P, rec, fr, rng_seed=1):
    """P truth, rec reconstructions (both (N,H,W,3), in the same units). Aperture flux, peak, colour."""
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    ap = np.hypot(yy, xx) <= AP
    ft = P[:, ap].sum(1); fr_ = rec[:, ap].sum(1)
    flux = fr_.sum(1) / ft.sum(1)
    peak = rec.mean(3).max((1, 2)) / P.mean(3).max((1, 2))
    col = np.log(np.maximum(fr_[:, 2], 1e-9) / np.maximum(fr_[:, 0], 1e-9)) - np.log(ft[:, 2] / ft[:, 0])
    return flux, peak, col


def evaluate(net, torch, dev, P, fracs=(0.3, 0.5, 0.7)):
    from src.star_repair import repair_saturated_stars
    rng = np.random.default_rng(123)
    rows = {}
    for fr in fracs:
        chans = rng.uniform(0.8, 1.25, size=(len(P), 3))
        cl, T = zip(*[clip_patch(p, fr, ch) for p, ch in zip(P, chans)])
        cl, T = np.stack(cl), np.stack(T)
        s = T.mean(1)
        m = (cl >= T[:, None, None, :] - 1e-6 * s[:, None, None, None]).astype(np.float32)
        x = np.concatenate([cl / s[:, None, None, None], m], 3).transpose(0, 3, 1, 2).astype(np.float32)
        with torch.no_grad():
            y = []
            for i in range(0, len(x), 128):
                xb = torch.from_numpy(pad(x[i:i + 128])).to(dev)
                y.append(net(xb)[:, :, 3:-4, 3:-4].cpu().numpy())
        y = np.concatenate(y).transpose(0, 2, 3, 1) * s[:, None, None, None]
        nn_rec = np.where(m > 0, y, cl)
        cls = np.stack([repair_saturated_stars(np.pad(c, ((R, R), (R, R), (0, 0)), mode='edge'),
                                               wing_radius=R - 2)[R:-R, R:-R] for c in cl])
        rows[fr] = {k: metrics(P, r, fr) for k, r in (('clipped', cl), ('classical', cls), ('network', nn_rec))}
    return rows


def report(rows):
    mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    for fr, d in rows.items():
        print(f'clip at {fr:.1f} x peak:')
        for k, (flux, peak, col) in d.items():
            print(f'  {k:9s} flux {np.median(flux):.3f} (IQR {np.percentile(flux,25):.3f}-{np.percentile(flux,75):.3f})  '
                  f'peak {np.median(peak):.3f}  colour err median {np.median(col):+.3f} MAD {mad(col):.3f}  '
                  f'|flux-1| median {np.median(np.abs(flux-1)):.3f}')


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=6000); ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    a = ap.parse_args()
    z = np.load(a.bank)
    P, tg = z['patches'], z['target']
    held = np.array([any(str(t).startswith(h) for h in HOLDOUT) for t in tg])
    rng = np.random.default_rng(0)
    tr_idx = np.nonzero(~held)[0]; rng.shuffle(tr_idx)
    nval = max(100, len(tr_idx) // 12)
    val, tr = tr_idx[:nval], tr_idx[nval:]
    print(f'train {len(tr)} val {len(val)} held-out targets {int(held.sum())}')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = build_net(torch).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    apw = torch.from_numpy(pad((np.hypot(yy, xx) <= AP).astype(np.float32)[None, None])).to(dev)
    best = 1e9
    for step in range(1, a.steps + 1):
        idx = rng.choice(tr, a.batch)
        x, y, m = make_batch(P[idx], rng)
        x, y, m = (torch.from_numpy(pad(v)).to(dev) for v in (x, y, m))
        pr = net(x)
        # clipped pixels (weighted 1), everything else lightly, plus aperture flux and colour terms
        l_core = ((pr - y).abs() * m).sum() / m.sum().clamp(min=1)
        l_all = (pr - y).abs().mean()
        fp, ft = (pr * apw).sum((2, 3)), (y * apw).sum((2, 3))
        l_flux = ((fp.sum(1) - ft.sum(1)).abs() / ft.sum(1).clamp(min=1e-3)).mean()
        l_col = ((torch.log(fp[:, 2].clamp(min=1e-3) / fp[:, 0].clamp(min=1e-3))
                  - torch.log(ft[:, 2].clamp(min=1e-3) / ft[:, 0].clamp(min=1e-3))).abs()).mean()
        loss = l_core + 0.1 * l_all + l_flux + l_col
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0:
            with torch.no_grad():
                xv, yv, mv = (torch.from_numpy(pad(v)).to(dev) for v in make_batch(P[val], np.random.default_rng(7)))
                vl = ((net(xv) - yv).abs() * mv).sum() / mv.sum()
            print(f'step {step} loss {loss.item():.4f} val core L1 {vl.item():.4f}', flush=True)
            if vl.item() < best:
                best = vl.item(); torch.save(net.state_dict(), a.out)
    net.load_state_dict(torch.load(a.out))
    print('--- held-out targets (never trained on)')
    report(evaluate(net, torch, dev, P[held]))
    print('--- validation (same targets as training, other stars)')
    report(evaluate(net, torch, dev, P[val]))


if __name__ == '__main__':
    main()
