"""Train the survey-fusion network (dev-notes/survey-fusion-runbook.md).

The input is the stack crop and the same field's PS1 prior, the target an independent survey
(SDSS / Legacy); see ``gen_fusion_pairs.py``. Both are put in Origin colour and at the v4 target
(FWHM 2 px, scales above 16 px from the stack) by ``gen_survey_pairs.make_target``, then in the
stack's noise units. The network sees asinh(z) of both and the prior's local noise in stack-noise
units, log scale (``prior_quality``; 7 channels), and predicts a correction to
the prior in units of sqrt(1 + z_prior), the U-Net of ``nn_denoise`` (same layer names; the
shipped forward pass runs it unchanged).

Honesty is taught by augmentation: point sources put into the stack and the target but not the
prior (a transient, a variable, a comet), stars erased from the prior but kept in stack and
target, and a 5% per-channel scale jitter of the prior. v2 (2026-12-03): the v1 fusion was only
as good as its prior (behind v4 at dec -25, where PS1 is shallow), so the prior is also degraded
in training (extra noise, 0-0.6 stack sigma, in half the patches) and its measured noise is an
input: the network has to learn when to trust the stack instead.

    python tools/train_survey_fusion.py bank DIR [DIR ...] --out BANK_DIR
    python tools/train_survey_fusion.py train BANK_DIR --out model.npz [--steps 15000]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from gen_survey_pairs import crop_scale, gauss_fwhm, make_target, star_fluxes  # noqa: E402

from src import nn_denoise as nd  # noqa: E402

M = np.array([[.33, .51, .16], [.56, .43, .01], [.91, .09, .00]])   # Origin RGB <- survey g, r, i
TARGET_FWHM, KEEP_SIGMA = 2.0, 16.0
PATCH = 128
PER_CROP = 16
QUALITY_SCALE = 16.0   # px: the window over which the prior's noise is measured


def prior_target(A, S):
    """(survey in Origin colour at the target, valid & not-saturated mask, star positions), or None."""
    fo, fs, pos = star_fluxes(A, S)
    if len(fo) < 3:
        return None
    T, mask, _ = make_target(A, S, M, crop_scale(fo, fs, M), TARGET_FWHM, KEEP_SIGMA, pos)
    return T.astype(np.float32), mask, pos


def to_z(img, bg, sigma):
    return ((img - bg) / sigma).astype(np.float32)


def prep(A, P):
    """Network-ready (zA, zP, bg, sigma, stack PSF sigma) for one crop; None without stars."""
    pt = prior_target(A, P)
    if pt is None:
        return None
    Tp, mask_p, pos = pt
    bg = np.stack([ndi.gaussian_filter(A[..., c], KEEP_SIGMA) for c in range(3)], -1)
    sigma = nd.noise_sigma(A).astype(np.float32)
    s_stack = gauss_fwhm(A @ np.array([0.299, 0.587, 0.114]), pos) / 2.3548
    return to_z(A, bg, sigma), to_z(Tp, bg, sigma), bg, sigma, mask_p, float(s_stack)


def bank(dirs, out, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    X, Y, W, meta = [], [], [], []
    for p in sorted(sum((glob.glob(os.path.join(d, "*.npz")) for d in dirs), [])):
        f = np.load(p)
        A, P, L = (f[k].astype(np.float32) for k in ("origin", "ps1", "truth"))
        r = prep(A, P)
        tl = prior_target(A, L)
        if r is None or tl is None:
            print(f"{os.path.basename(p)}: too few stars -- skipped", flush=True)
            continue
        zA, zP, bg, sigma, mask_p, s_stack = r
        Tl, mask_t, _ = tl
        zT = to_z(Tl, bg, sigma)
        valid = (mask_p & mask_t).astype(np.float32)
        h, w = valid.shape
        for _ in range(PER_CROP):
            y, x = rng.integers(0, h - PATCH), rng.integers(0, w - PATCH)
            v = valid[y:y + PATCH, x:x + PATCH]
            if v.mean() < 0.8:
                continue
            X.append(np.concatenate([zA[y:y + PATCH, x:x + PATCH], zP[y:y + PATCH, x:x + PATCH]], -1).astype(np.float16))
            Y.append(zT[y:y + PATCH, x:x + PATCH].astype(np.float16))
            W.append(v.astype(np.float16))
            meta.append((os.path.basename(p), s_stack))
        print(f"{os.path.basename(p)}: {len(X)} patches so far", flush=True)
    np.save(os.path.join(out, "x.npy"), np.stack(X))
    np.save(os.path.join(out, "y.npy"), np.stack(Y))
    np.save(os.path.join(out, "w.npy"), np.stack(W))
    np.save(os.path.join(out, "meta.npy"), np.array(meta, dtype=object), allow_pickle=True)
    print(f"bank: {len(X)} patches -> {out}")


def make_net(filters=24):
    import torch
    import torch.nn as nn

    def conv(i, o):
        return nn.Conv2d(i, o, 3, padding=1)

    class FusionNet(nn.Module):
        """``train_nn_denoise.NnDenoiseNet`` with 7 input channels (stack, prior, prior noise), 3 out."""

        def __init__(self, f=filters):
            super().__init__()
            self.e0a, self.e0b = conv(7, f), conv(f, f)
            self.e1a, self.e1b = conv(f, 2 * f), conv(2 * f, 2 * f)
            self.ma, self.mb = conv(2 * f, 4 * f), conv(4 * f, 4 * f)
            self.d1a, self.d1b = conv(6 * f, 2 * f), conv(2 * f, 2 * f)
            self.d0a, self.d0b = conv(3 * f, f), conv(f, f)
            self.out = nn.Conv2d(f, 3, 1)
            self.act = nn.LeakyReLU(nd.LEAK)
            self.pool = nn.AvgPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            a = self.act
            s0 = a(self.e0b(a(self.e0a(x))))
            s1 = a(self.e1b(a(self.e1a(self.pool(s0)))))
            m = a(self.mb(a(self.ma(self.pool(s1)))))
            d1 = a(self.d1b(a(self.d1a(torch.cat([self.up(m), s1], 1)))))
            d0 = a(self.d0b(a(self.d0a(torch.cat([self.up(d1), s0], 1)))))
            return self.out(d0)

    return FusionNet()


def augment(zA, zP, zT, s_stack, rng):
    """Honesty augmentation on one (H, W, 3) patch triple, numpy, in place copies."""
    zA, zP, zT = zA.copy(), zP.copy(), zT.copy()
    h, w = zA.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    s_t = TARGET_FWHM / 2.3548
    if rng.random() < 0.5:                       # transients: in the data and the sky, not the prior
        for _ in range(rng.integers(1, 4)):
            y, x = rng.uniform(8, h - 8), rng.uniform(8, w - 8)
            peak = rng.uniform(3, 20)
            flux = peak * 2 * np.pi * s_stack ** 2
            col = np.clip(rng.normal(1.0, 0.25, 3), 0.3, 2.0)
            r2 = (yy - y) ** 2 + (xx - x) ** 2
            zA += (flux * np.exp(-0.5 * r2 / s_stack ** 2) / (2 * np.pi * s_stack ** 2))[..., None] * col
            zT += (flux * np.exp(-0.5 * r2 / s_t ** 2) / (2 * np.pi * s_t ** 2))[..., None] * col
    # stars the prior lacks (pilot, 2026-12-03: one bright star in 30% of patches left erased stars at
    # 0.63-0.72 of their flux on held-out Sculptor)
    if rng.random() < 0.5:
        lum = zP.mean(-1)
        mx = ndi.maximum_filter(lum, 7)
        pk = np.argwhere((lum == mx) & (lum > 5))
        pk = pk[(pk[:, 0] > 8) & (pk[:, 0] < h - 8) & (pk[:, 1] > 8) & (pk[:, 1] < w - 8)]
        for y, x in pk[rng.permutation(len(pk))[:rng.integers(1, 4)]]:
            d = np.hypot(yy - y, xx - x)
            for c in range(3):
                ring = zP[..., c][(d >= 7) & (d <= 9)]
                zP[..., c] = np.where(d <= 6, np.median(ring), zP[..., c])
    zP *= np.clip(rng.normal(1.0, 0.05, 3), 0.85, 1.15)
    if rng.random() < 0.5:                       # a shallower prior (PS1 far south, or a thin field)
        amp = rng.uniform(0.0, 0.6)
        n = ndi.gaussian_filter(rng.standard_normal(zP.shape).astype(np.float32), (0.7, 0.7, 0))
        zP = zP + n * (amp / max(float(n.std()), 1e-6))
    return zA, zP, zT


def prior_quality(zP):
    """(H, W, 1): log of the prior's local noise in stack-noise units (fine-scale residual, clipped
    so that stars do not count, averaged over ``QUALITY_SCALE``)."""
    lum = zP.mean(-1)
    hp = lum - ndi.gaussian_filter(lum, 1.5)
    s0 = 1.4826 * float(np.median(np.abs(hp))) + 1e-4
    v = ndi.gaussian_filter(np.minimum(hp * hp, (4 * s0) ** 2), QUALITY_SCALE)
    return np.log(np.sqrt(v) + 1e-3)[..., None].astype(np.float32)


def net_input(zA, zP):
    return np.concatenate([nd.to_input(zA), nd.to_input(zP), prior_quality(zP)], -1)


def train(bank_dir, out, steps=15000, batch=16, lr=3e-4, seed=0):
    import torch
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.load(os.path.join(bank_dir, "x.npy"), mmap_mode="r")
    Y = np.load(os.path.join(bank_dir, "y.npy"), mmap_mode="r")
    Wm = np.load(os.path.join(bank_dir, "w.npy"), mmap_mode="r")
    meta = np.load(os.path.join(bank_dir, "meta.npy"), allow_pickle=True)
    crops = np.array([m[0] for m in meta])
    targets = np.array([c.rsplit("_c", 1)[0] for c in crops])
    uniq = sorted(set(targets))
    val_t = set(uniq[::7])                        # ~1 in 7 stacks for validation
    tr = np.flatnonzero(~np.isin(targets, list(val_t)))
    va = np.flatnonzero(np.isin(targets, list(val_t)))
    if len(uniq) < 3:                             # smoke tests: too few stacks to hold one out
        perm = rng.permutation(len(targets))
        va, tr = perm[: len(perm) // 5], perm[len(perm) // 5:]
    print(f"{len(tr)} train / {len(va)} validation patches ({len(uniq)} stacks, {len(val_t)} for validation)")
    net = make_net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def batch_of(idx, aug):
        xs, ys, ws, ss = [], [], [], []
        for i in idx:
            zA, zP = X[i][..., :3].astype(np.float32), X[i][..., 3:].astype(np.float32)
            zT = Y[i].astype(np.float32)
            if aug:
                zA, zP, zT = augment(zA, zP, zT, float(meta[i][1]), rng)
                k = rng.integers(4)
                zA, zP, zT = (np.rot90(a, k) for a in (zA, zP, zT))
                wv = np.rot90(Wm[i].astype(np.float32), k)
            else:
                wv = Wm[i].astype(np.float32)
            xs.append(net_input(zA, zP).transpose(2, 0, 1))
            ys.append(np.stack([zP, zT]).transpose(0, 3, 1, 2))
            # weight: 1 / (stack-noise-like variance + 5% systematic of the signal), floor 0.25
            var = np.maximum(1.0 + np.maximum(zA, 0), 0.25) + (0.05 * zT) ** 2
            ws.append((wv[..., None] / var).transpose(2, 0, 1))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a), dtype=np.float32)).to(dev)  # noqa: E731
        return t(xs), t(ys), t(ws)

    def loss_of(x, y, w):
        zP, zT = y[:, 0], y[:, 1]
        pred = zP + net(x) * torch.sqrt(1.0 + torch.clamp(zP, min=0))
        return (w * (pred - zT) ** 2).sum() / w.sum()

    def validate():
        net.eval()
        with torch.no_grad():
            tot = 0.0
            ident = 0.0
            for j in range(0, len(va), 32):
                x, y, w = batch_of(va[j:j + 32], False)
                tot += float(loss_of(x, y, w)) * len(x)
                ident += float(((w * (y[:, 0] - y[:, 1]) ** 2).sum() / w.sum())) * len(x)
        net.train()
        return tot / len(va), ident / len(va)

    best = np.inf
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y, w = batch_of(rng.choice(tr, batch), True)
        loss = loss_of(x, y, w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            v, v0 = validate()
            print(f"step {step}: train {loss.item():.4f} val {v:.4f} (prior alone {v0:.4f}) "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
            if v < best:
                best = v
                np.savez(out, **{k: p.detach().cpu().numpy().astype(np.float32) for k, p in net.state_dict().items()})
    print(f"best val {best:.4f} -> {out}")


def apply(A, P, weights):
    """The fused image (H, W, 3) for a stack crop and its PS1 crop; H, W multiples of 4."""
    r = prep(A.astype(np.float32), P.astype(np.float32))
    if r is None:
        return None
    zA, zP, bg, sigma, _mask, _s = r
    w = nd.load_weights(weights)
    x = net_input(zA, zP)[..., :w["e0a.weight"].shape[1]]   # v1 weights: no prior-noise channel
    pred = nd.forward(x.transpose(2, 0, 1).astype(np.float32), w).transpose(1, 2, 0)
    z = zP + pred * np.sqrt(1.0 + np.maximum(zP, 0))
    return z * sigma + bg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("bank")
    b.add_argument("dirs", nargs="+")
    b.add_argument("--out", required=True)
    t = sp.add_parser("train")
    t.add_argument("bank")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=15000)
    t.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    if a.cmd == "bank":
        bank(a.dirs, a.out)
    else:
        train(a.bank, a.out, a.steps, lr=a.lr)


if __name__ == "__main__":
    main()
