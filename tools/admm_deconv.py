"""Unrolled plug-and-play ADMM deconvolver: the stack's own PSF inside the network.

Research tool (dev-notes/nn-deconv-runbook.md, "Unrolled ADMM", 2026-12-15; Li & Alexander,
MNRAS Letters 522, L31, 2023). The shipped deconvolver (``--deconvolve nn``) learns one mapping
for the PSFs it was trained on (star FWHM 2.3-5.2 px) and resamples any other stack into that
range. Here the PSF is an input: each stack's measured elliptical Moffat PSF, relative to the
2 px Gaussian of the survey-truth target (``psf_deconvolution.relative_kernel``), enters a
data-consistency step that is solved exactly in Fourier space, and the same small U-Net as the
shipped networks is the prior between those steps:

    x_k = argmin_x |y - K x|^2 + rho_k |x - (z_{k-1} - u_{k-1})|^2      (FFT, closed form)
    z_k = D(x_k + u_{k-1}; log rho_k)                                     (U-Net, 4 inputs)
    u_k = u_{k-1} + x_k - z_k

``y`` is the stack in its own noise units (``nn_denoise.normalise``), ``z_0 = y``, ``u_0 = 0``,
the output is ``z_K``. ``rho_k`` are learned per iteration; ``D`` is one network shared by
every iteration, told the iteration's ``log rho_k`` by a constant 4th input (the width-condition
slot of ``nn_denoise.denoise_z``), so the numpy/native forward pass runs it unchanged.

Subcommands:
  ``train BANK --out W.npz``   bank from ``gen_survey_pairs.py --psf`` (za, zb, w, sess, psf)
  ``check W.npz``               torch vs numpy on one bank patch

Run time: ``admm_deconvolve(img, weights)`` (numpy; ``K`` network passes over the image).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import src.nn_denoise as nd  # noqa: E402

TARGET_FWHM = 2.0      # px: the survey-truth target's Gaussian (gen_survey_pairs --target-fwhm)
KR = 15                # relative-kernel half-size (31 x 31)
PAD = 32               # reflect padding around a patch / image for the Fourier step
ITERS = 5
LOG_EVERY = int(os.environ.get("ADMM_LOG_EVERY", "500"))


# ── PSF ────────────────────────────────────────────────────────────────────────

def measure_psf(img: np.ndarray) -> Optional[np.ndarray]:
    """Elliptical Moffat parameters (``proper_coadd`` parametrisation) of an (H, W, 3) linear
    image's isolated unsaturated stars, or None."""
    from src.proper_coadd import fit_psf, moffat_params, select_psf_stars
    lum = (np.nan_to_num(img) @ np.array([0.299, 0.587, 0.114])).astype(np.float32)
    # sky-subtracted: select_psf_stars calls a star saturated above half the 99.99th percentile,
    # a rule for sky-free data; on a stack with a 15900 ADU sky (M66) that cut every star
    lum = lum - np.float32(np.median(lum))
    fw = nd.measure_star_fwhm(img.astype(np.float32)) or 4.0
    stars = select_psf_stars(lum, fw)
    p, _ = fit_psf(lum, stars, moffat_params(fw, fw))
    return None if p is None else np.asarray(p, np.float64)


_STACK_PSF = {}


def stack_psf(path: str) -> np.ndarray:
    """``measure_psf`` of a whole linear stack FITS ((3, H, W) on disk), cached per path in this
    process and beside the stack (``<stem>_admm_psf.json``); NaN x 4 when the fit fails."""
    if path in _STACK_PSF:
        return _STACK_PSF[path]
    side = os.path.splitext(path)[0] + "_admm_psf.json"
    if os.path.exists(side):
        q = np.array(json.load(open(side))["psf"], np.float64)
    else:
        from astropy.io import fits
        st = np.ascontiguousarray(np.moveaxis(fits.getdata(path).astype(np.float32), 0, -1))
        p = measure_psf(st)
        q = np.full(4, np.nan) if p is None else p
        json.dump({"psf": [float(v) for v in q], "fwhm": psf_fwhm(q) if p is not None else None},
                  open(side, "w"))
    print(f"  {os.path.basename(path)}: PSF " + (f"FWHM {psf_fwhm(q):.2f} px, beta "
          f"{1.5 + 18.5 / (1 + np.exp(-q[3])):.1f}" if np.isfinite(q).all() else "fit failed"), flush=True)
    _STACK_PSF[path] = q
    return q


def psf_fwhm(p) -> float:
    return float(np.exp(0.5 * (p[0] + p[1])))


def rel_kernel(p, target_fwhm: float = TARGET_FWHM) -> np.ndarray:
    """(2 KR + 1)^2 kernel K with PSF = G(target) * K; a delta when the PSF is not wider than
    the target (nothing left to undo)."""
    from src.proper_coadd import _moffat_grid
    from src.psf_deconvolution import relative_kernel
    k = np.zeros((2 * KR + 1, 2 * KR + 1))
    if p is None or psf_fwhm(p) < 1.15 * target_fwhm:
        k[KR, KR] = 1.0
        return k
    yy, xx = np.mgrid[-KR:KR + 1, -KR:KR + 1].astype(np.float64)
    psf = _moffat_grid(yy, xx, p)
    try:
        return relative_kernel(psf / psf.sum(), target_fwhm)
    except ValueError:
        k[KR, KR] = 1.0
        return k


def kernel_plane(k: np.ndarray, shape) -> np.ndarray:
    """``k`` centred on index [0, 0] of a zero plane of ``shape`` (the FFT origin)."""
    out = np.zeros(shape, np.float64)
    out[:2 * KR + 1, :2 * KR + 1] = k
    return np.roll(out, (-KR, -KR), axis=(0, 1))


# ── numpy run time ────────────────────────────────────────────────────────────

def _x_step(Yf, KtY, K2, z, u, rho):
    """Per channel: argmin |y - K x|^2 + rho |x - (z - u)|^2."""
    out = np.empty_like(z)
    for c in range(z.shape[2]):
        V = np.fft.rfft2(z[..., c] - u[..., c])
        out[..., c] = np.fft.irfft2((KtY[c] + rho * V) / (K2 + rho), s=z.shape[:2])
    return out


def admm_z(y: np.ndarray, w: dict, kern: np.ndarray) -> np.ndarray:
    """ADMM on noise-unit data ``y`` (H, W, 3); returns ``z_K`` (H, W, 3)."""
    log_rho = np.asarray(w["admm.log_rho"], np.float64)
    H, W = y.shape[:2]
    yp = np.pad(y.astype(np.float64), ((PAD, PAD), (PAD, PAD), (0, 0)), mode="reflect")
    Kf = np.fft.rfft2(kernel_plane(kern, yp.shape[:2]))
    K2 = (Kf * np.conj(Kf)).real
    KtY = [np.conj(Kf) * np.fft.rfft2(yp[..., c]) for c in range(3)]
    z, u = yp.copy(), np.zeros_like(yp)
    net = {k: v for k, v in w.items() if not k.startswith("admm.")}
    for lr in log_rho:
        rho = float(np.exp(lr))
        x = _x_step(None, KtY, K2, z, u, rho)
        v = (x + u).astype(np.float32)
        cond = np.full(v.shape[:2], np.float32(lr), np.float32)
        z = nd.denoise_z(v, net, cond=cond).astype(np.float64)
        u = u + x - z
    return z[PAD:PAD + H, PAD:PAD + W].astype(np.float32)


def admm_deconvolve(img: np.ndarray, weights: str, psf=None, restore_sigma: float = nd.RESTORE_SIGMA,
                    target_fwhm: float = TARGET_FWHM) -> np.ndarray:
    """``nn_denoise``'s normalisation, low-frequency restore and NaN handling around ``admm_z``,
    with one PSF for the image (measured here unless ``psf`` gives Moffat parameters)."""
    img = np.asarray(img, np.float32)
    w = nd.load_weights(weights)
    finite = np.isfinite(img)
    src = np.where(finite, img, 0.0).astype(np.float32)
    p = measure_psf(src) if psf is None else psf
    kern = rel_kernel(p, target_fwhm)
    grid, sigma = nd.normalise(src)
    bg = nd.background_at(grid, 0, 0, *src.shape[:2])
    sig = sigma.astype(np.float32)
    den = admm_z((src - bg) / sig, w, kern) * sig + bg
    if restore_sigma > 0:
        res = src - den
        for c in range(3):
            den[..., c] += ndi.gaussian_filter(res[..., c], restore_sigma, mode="reflect")
    return np.where(finite, den, img).astype(np.float32)


# ── torch ─────────────────────────────────────────────────────────────────────

def make_admm(iters: int = ITERS, filters: int = 24):
    import torch
    import torch.nn as nn
    from train_nn_denoise import make_net

    class Admm(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = make_net(filters, 4)
            # early iterations trust the data less (heavier prior), later ones more
            self.log_rho = nn.Parameter(torch.linspace(np.log(0.5), np.log(0.05), iters))

        def forward(self, a, kplanes, checkpoint: bool = False):
            """a: (B, 3, H, W) noise units, already padded by PAD; kplanes: (B, H, W)
            kernels centred on the FFT origin. Returns z_K on the same grid."""
            from torch.utils.checkpoint import checkpoint as ckpt
            Kf = torch.fft.rfft2(kplanes)[:, None]
            K2 = (Kf * Kf.conj()).real
            KtY = Kf.conj() * torch.fft.rfft2(a)
            z, u = a, torch.zeros_like(a)
            for lr in self.log_rho:
                rho = torch.exp(lr)
                x = torch.fft.irfft2((KtY + rho * torch.fft.rfft2(z - u)) / (K2 + rho), s=a.shape[-2:])
                v = x + u
                c = lr.expand(v.shape[0], 1, *v.shape[2:])

                def den(v, c):
                    return v + self.net(torch.cat([torch.asinh(v / nd.ASINH_SOFT), c], 1)) \
                        * torch.sqrt(1.0 + torch.clamp(v, min=0.0))
                z = ckpt(den, v, c, use_reentrant=False) if checkpoint else den(v, c)
                u = u + x - z
            return z

    return Admm()


def export(model, path: str) -> None:
    d = {f"{k}": v.detach().cpu().numpy().astype(np.float32) for k, v in model.net.state_dict().items()}
    d["admm.log_rho"] = model.log_rho.detach().cpu().numpy().astype(np.float32)
    np.savez(path, **d)


def train(bank: str, out: str, steps: int, batch: int, lr: float, init: Optional[str], iters: int,
          seed: int = 0, checkpoint: bool = False, resume: bool = False) -> None:
    import torch
    from train_nn_denoise import widen_first_layer
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f = np.load(bank)
    za, zb, w, sess, psf = f["za"], f["zb"], f["w"], f["sess"], f["psf"]
    n, P = len(za), za.shape[1]
    S = P + 2 * PAD
    # one kernel plane per distinct PSF (one per crop) and per symmetry of the augmentation:
    # rot90 swaps the Moffat's two widths and negates its correlation, a flip negates the
    # correlation (180 degrees leaves it unchanged); index [odd rotation * 2 + flip]
    uniq, inv = np.unique(psf, axis=0, return_inverse=True)
    inv = inv.ravel()

    def variant(q, odd, flip):
        if not np.isfinite(q).all():
            return None
        q = np.array([q[1], q[0], -q[2], q[3]]) if odd else np.array(q, np.float64)
        return np.array([q[0], q[1], -q[2], q[3]]) if flip else q
    planes = torch.from_numpy(np.stack([np.stack([kernel_plane(rel_kernel(variant(q, o, fl)), (S, S)) for q in uniq])
                                        for o in (0, 1) for fl in (0, 1)]).astype(np.float32)).to(dev)
    fw = [psf_fwhm(q) if np.isfinite(q).all() else np.nan for q in uniq]
    print(f"{n} patches, {len(uniq)} PSFs (FWHM {np.nanmin(fw):.2f}-{np.nanmax(fw):.2f} px, "
          f"median {np.nanmedian(fw):.2f}, {int(np.isnan(fw).sum())} failed fits -> delta), device {dev}", flush=True)
    rng = np.random.default_rng(seed)
    val_sess = rng.choice(np.unique(sess), max(1, len(np.unique(sess)) // 20), replace=False)
    val = np.isin(sess, val_sess)
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)
    model = make_admm(iters).to(dev)
    if init:
        with np.load(init) as fw_:
            st = {k: torch.from_numpy(fw_[k]) for k in fw_.files if not k.startswith("admm.")}
        model.net.load_state_dict(widen_first_layer(st, 4))
        print(f"denoiser initialised from {init}", flush=True)
    opt = torch.optim.Adam([{"params": model.net.parameters()},
                            {"params": [model.log_rho], "lr": 10 * lr}], lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, 10 * lr], total_steps=steps, pct_start=0.05)

    def batch_of(idx, aug):
        ts = [torch.from_numpy(arr[idx].astype(np.float32)).permute(0, 3, 1, 2).to(dev) for arr in (za, zb, w)]
        k, flip = (int(rng.integers(4)), bool(rng.random() < 0.5)) if aug else (0, False)
        if k:
            ts = [torch.rot90(t, k, (2, 3)) for t in ts]
        if flip:
            ts = [torch.flip(t, (3,)) for t in ts]
        kp = planes[(k % 2) * 2 + int(flip)][torch.from_numpy(inv[idx]).to(dev)]
        a = torch.nn.functional.pad(ts[0], (PAD, PAD, PAD, PAD), mode="reflect")
        return a, ts[1], ts[2], kp

    def loss_of(a, b, ww, kp):
        z = model(a, kp, checkpoint)[..., PAD:-PAD, PAD:-PAD]
        ain = a[..., PAD:-PAD, PAD:-PAD]
        return (ww * (z - b) ** 2).mean(), (ww * (ain - b) ** 2).mean()

    def validate():
        model.eval()
        tot = base = 0.0
        with torch.no_grad():
            for s in range(0, len(va_idx), 32):
                lo, bl = loss_of(*batch_of(va_idx[s:s + 32], False))
                tot += float(lo) * len(va_idx[s:s + 32])
                base += float(bl) * len(va_idx[s:s + 32])
        model.train()
        return tot / len(va_idx), base / len(va_idx)

    ckpt = os.path.splitext(out)[0] + "_ckpt.pt"
    start = 1
    if resume and os.path.exists(ckpt):
        st = torch.load(ckpt, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]
        start = st["step"] + 1
        print(f"resumed at step {st['step']}", flush=True)
    v0, vb = validate()
    print(f"train {len(tr_idx)}, val {len(va_idx)}; start val {v0:.4f} (identity {vb:.4f})", flush=True)
    t0, run, best = time.time(), 0.0, [float("inf"), None]
    for step in range(start, steps + 1):
        lo, _ = loss_of(*batch_of(rng.choice(tr_idx, batch), True))
        opt.zero_grad()
        lo.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run += lo.item()
        if step % LOG_EVERY == 0 or step == steps:
            v, vb = validate()
            if v < best[0]:
                best = [v, {k: t.detach().clone() for k, t in model.state_dict().items()}]
            rho = np.exp(model.log_rho.detach().cpu().numpy())
            print(f"step {step:6d}  train {run / LOG_EVERY:.4f}  val {v:.4f} (identity {vb:.4f})  "
                  f"rho {np.array2string(rho, precision=3)}  {time.time() - t0:.0f} s", flush=True)
            run = 0.0
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "rng": rng.bit_generator.state, "step": step}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    model.load_state_dict(best[1])
    print(f"best validation {best[0]:.4f} kept", flush=True)
    export(model, out)
    with open(os.path.splitext(out)[0] + "_train.json", "w") as fh:
        json.dump({"bank": bank, "steps": steps, "batch": batch, "lr": lr, "init": init, "iters": iters,
                   "val": best[0], "rho": np.exp(model.log_rho.detach().cpu().numpy()).tolist()}, fh)
    print(f"exported {out}; parity {check(out, bank, model):.2e}", flush=True)


def check(weights: str, bank: str, model=None) -> float:
    """Max relative |torch - numpy| of z_K on one bank patch (float32 torch vs float64 FFTs)."""
    import torch
    f = np.load(bank)
    a, q = f["za"][0].astype(np.float32), f["psf"][0]
    kern = rel_kernel(q if np.isfinite(q).all() else None)
    nd._weights_cache.pop(weights, None)
    w = nd.load_weights(weights)
    if model is None:
        model = make_admm(len(w["admm.log_rho"]))
        model.net.load_state_dict({k: torch.from_numpy(v) for k, v in w.items() if not k.startswith("admm.")})
        model.log_rho.data = torch.from_numpy(w["admm.log_rho"])
    model = model.cpu().eval()
    ap = np.pad(a, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="reflect")
    with torch.no_grad():
        ref = model(torch.from_numpy(ap).permute(2, 0, 1)[None],
                    torch.from_numpy(kernel_plane(kern, ap.shape[:2]).astype(np.float32))[None])[0]
    ref = ref.permute(1, 2, 0).numpy()[PAD:-PAD, PAD:-PAD]
    got = admm_z(a, w, kern)
    return float(np.abs(ref - got).max() / (np.abs(ref).max() + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("bank")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--iters", type=int, default=ITERS)
    t.add_argument("--init", default=os.path.join(ROOT, "src", "data", "nn_denoise.npz"))
    t.add_argument("--checkpoint", action="store_true", help="gradient checkpointing (less GPU memory)")
    t.add_argument("--resume", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("weights")
    c.add_argument("bank")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.bank, a.out, a.steps, a.batch, a.lr, a.init or None, a.iters, checkpoint=a.checkpoint,
              resume=a.resume)
    else:
        print(f"max rel diff {check(a.weights, a.bank):.2e}")


if __name__ == "__main__":
    main()
