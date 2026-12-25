"""Synthetic test of two background ideas against DBE (dev-notes/research-2026-12.md #15).

Variants (all share DBE's patch sampler and masks; only the surface fit changes):
  dbe      -- OriginStack DBE as shipped (numpy mirror of the native fit)
  poly1/2  -- robust (Tukey IRLS) global polynomial of degree 1 / 2 on the same patches
  asym     -- DBE with one-sided Tukey weights: positive residuals use c_hi = k * c
Scenes: control (stars + gradient), smooth (broad faint glow: the case DBE is known to eat),
blobs (partial emission nebula), filling (frame-filling fractal field). Each scene runs with and
without the nebula (same noise and stars). On 64 px block medians, star-masked, in pixel sigma:
  left = gradient left on the copy without nebula (rms)
  kept = share of the nebula's large-scale shape that survives (blocks smoothed, slope on truth)
  err  = total error with the nebula

    python tools/sim_background_fits.py --seeds 1 2 --scenes smooth --variants dbe poly1 poly2 asym
Runs on the numpy DBE path (the native fit is not patched by the one-sided variant). Keep the default
frame size: with 2,500 stars a small frame falls back to the mesh and every variant reads the same.
"""
import argparse
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import background as B  # noqa: E402

B.HAS_NATIVE = False   # the one-sided variant patches the numpy fit, so every variant uses it

ap = argparse.ArgumentParser()
ap.add_argument('--H', type=int, default=2000); ap.add_argument('--W', type=int, default=3000)
ap.add_argument('--seeds', type=int, nargs='+', default=[1]); ap.add_argument('--scenes', nargs='+', default=['control', 'smooth', 'blobs', 'filling'])
ap.add_argument('--variants', nargs='+', default=['dbe', 'poly1', 'poly2', 'asym'])
ap.add_argument('--asym-k', type=float, default=0.35)
args = ap.parse_args()
H, W = args.H, args.W
SIG = 8.0                                     # per-pixel stack noise, ADU
SKY = np.array([1200.0, 1000.0, 900.0])
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
yn, xn = yy / H, xx / W

def gradient(rng):
    g = np.zeros((H, W, 3))
    r2 = ((yn - 0.5) ** 2 + ((xn - 0.5) * W / H) ** 2) / 0.25
    for c, amp in enumerate([1.0, 0.75, 0.5]):
        th = rng.uniform(0, 2 * np.pi)
        plane = 7 * SIG * amp * (np.cos(th) * (yn - .5) + np.sin(th) * (xn - .5))
        quad = 1.5 * SIG * amp * ((yn - .5) ** 2 * 4 - 0.33)          # horizon-ward curvature
        vig = -1.0 * SIG * (r2 - 0.4 + 0.8 * (r2 * r2 - 0.3)) * (1.2 - 0.3 * c)   # flat-error residual, r^2 + r^4
        cy, cx = rng.choice([0.0, 1.0]), rng.choice([0.0, 1.0])
        glow = 1.5 * SIG * amp * np.exp(-np.sqrt((yn - cy) ** 2 + ((xn - cx) * W / H) ** 2) / 0.25)  # stray light / dome
        g[:, :, c] = plane + quad + vig + glow
    return g

def stars(rng, n=2500):
    img = np.zeros((H, W)); mask = np.zeros((H, W), np.float32)
    s = 1.7
    flux = 400 * (1 + rng.pareto(1.3, n)); flux = np.minimum(flux, 4e6)
    ys = rng.uniform(0, H, n); xs = rng.uniform(0, W, n)
    for y, x, f in zip(ys, xs, flux):
        peak = f / (2 * np.pi * s * s)
        r = s * np.sqrt(2 * np.log(max(peak / (0.5 * SIG), 1.01))) + 3
        R = int(np.ceil(r)) + 1
        y0, y1, x0, x1 = max(0, int(y) - R), min(H, int(y) + R + 1), max(0, int(x) - R), min(W, int(x) + R + 1)
        sy, sx = np.mgrid[y0:y1, x0:x1]
        d2 = (sy - y) ** 2 + (sx - x) ** 2
        img[y0:y1, x0:x1] += peak * np.exp(-0.5 * d2 / (s * s))
        mask[y0:y1, x0:x1][d2 <= r * r] = 1.0
    return img, mask

def fractal(rng, slope=-2.9, kmin_px=3000.0, kmax_px=40.0):
    ky = np.fft.fftfreq(H)[:, None]; kx = np.fft.rfftfreq(W)[None, :]
    k = np.sqrt(ky ** 2 + kx ** 2); k[0, 0] = 1.0
    amp = k ** (slope / 2); amp[k < 1.0 / kmin_px] = (1.0 / kmin_px) ** (slope / 2)
    amp[k > 1.0 / kmax_px] = 0; amp[0, 0] = 0
    f = np.fft.irfft2(amp * (rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape)), s=(H, W))
    return (f - f.mean()) / f.std()

def nebula(scene, rng):
    neb = np.zeros((H, W, 3))
    if scene == 'blobs':                     # emission: red-heavy, ~30% of frame
        col = np.array([1.0, 0.35, 0.3])
        for _ in range(4):
            cy, cx = rng.uniform(.3, .7) * H, rng.uniform(.3, .7) * W
            sg = rng.uniform(120, 320); a = rng.uniform(2, 5) * SIG
            neb += a * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / sg ** 2)[:, :, None] * col
        neb *= (1 + 0.3 * fractal(rng, kmax_px=20))[:, :, None].clip(0.2)
    elif scene == 'filling':                 # reflection/IFN-like: fills the frame, blue-ish
        col = np.array([0.6, 0.8, 1.0])
        f = fractal(rng)
        lvl = np.exp(0.8 * f)                # positive, lognormal-ish
        neb = (1.5 * SIG * lvl / lvl.mean())[:, :, None] * col
    elif scene == 'smooth':                  # broad low-contrast glow: the case DBE is known to eat
        col = np.array([0.9, 0.7, 0.8])
        cy, cx = rng.uniform(.35, .65) * H, rng.uniform(.3, .7) * W
        glow = np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / rng.uniform(700, 1000) ** 2)
        lvl = 2.0 * SIG * glow * (1 + 0.15 * fractal(rng, kmax_px=30))
        neb = lvl[:, :, None] * col
    return neb

CALLS = [0]
def robust_poly(deg, c_tukey):
    def fit(coords, values, emission_mask=None):
        y, x = coords[:, 0] - .5, coords[:, 1] - .5
        cols = [np.ones_like(y), y, x] + ([y * y, y * x, x * x] if deg >= 2 else [])
        A = np.column_stack(cols); w = np.ones(len(values))
        for _ in range(6):
            coef, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], values * np.sqrt(w), rcond=None)
            r = values - A @ coef; med = np.median(r); s = 1.4826 * np.median(np.abs(r - med))
            if s < 1e-9: break
            u = (r - med) / (c_tukey * s); w = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
        gy, gx = yn - .5, xn - .5
        cols = [np.ones_like(gy), gy, gx] + ([gy * gy, gy * gx, gx * gx] if deg >= 2 else [])
        return sum(c * t for c, t in zip(coef, cols))
    return fit

_orig_numpy_fit = B._dbe_fit_surface_numpy
def make_asym(k):
    def asym_fit(coords, values, img_h, img_w, grid_h, grid_w, sigma_px, tukey_c=4.685, irls_iters=3):
        # same as the shipped numpy fit, but residuals above the surface are judged by k*c
        CALLS[0] += 1
        n = len(values); ys = coords[:, 0] * img_h; xs = coords[:, 1] * img_w; vs = values.astype(np.float64)
        inv_sigma = 1.0 / max(sigma_px, 1e-9); wr = np.ones(n)
        for _ in range(irls_iters):
            res = np.empty(n)
            for i0 in range(0, n, 512):
                i1 = min(i0 + 512, n)
                acc = B._dbe_accum_batch(ys[i0:i1], xs[i0:i1], ys, xs, vs, wr, inv_sigma, 25.0)
                idx = np.arange(i0, i1); acc[:, 0] -= wr[idx]; acc[:, 6] -= wr[idx] * vs[idx]
                f = B._dbe_solve_local_linear(acc); res[i0:i1] = np.where(np.isnan(f), 0.0, vs[idx] - f)
            med = float(np.median(res)); s = 1.4826 * float(np.median(np.abs(res - med)))
            if s < 1e-9: break
            c = np.where(res > med, k * tukey_c, tukey_c)
            u = (res - med) / (c * s); wr = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
        # evaluation identical to the shipped fit, with these weights
        wsum = wr.sum(); gm = float((wr * vs).sum() / wsum) if wsum > 1e-12 else float(np.median(vs))
        gy = np.linspace(0, 1, grid_h) * img_h; gx = np.linspace(0, 1, grid_w) * img_w
        gyy, gxx = np.meshgrid(gy, gx, indexing='ij'); py, px = gyy.ravel(), gxx.ravel()
        surf = np.empty(len(py))
        for i0 in range(0, len(py), 512):
            i1 = min(i0 + 512, len(py))
            acc = B._dbe_accum_batch(py[i0:i1], px[i0:i1], ys, xs, vs, wr, inv_sigma, 25.0)
            e = acc[:, 0] < 1e-12
            if e.any(): acc[e] = B._dbe_accum_batch(py[i0:i1][e], px[i0:i1][e], ys, xs, vs, wr, inv_sigma, np.inf)
            f = B._dbe_solve_local_linear(acc); surf[i0:i1] = np.where(np.isnan(f), gm, f)
        return surf.reshape(grid_h, grid_w), wr
    return asym_fit

def run_variant(name, img, star_mask, scene):
    kw = dict(patch_size=48, masked_frac_thresh=B.Config.DBE_MASKED_FRAC_THRESH, clip_sigma=3.0,
              star_mask=star_mask, verbose=False, use_entropy_weights=scene != 'control', exclusion_mask=None,
              diffuse_threshold_sigma=1.0 if scene == 'control' else 0.25,
              halpha_sigma=B.Config.DBE_HALPHA_SIGMA if scene == 'blobs' else 0.0)
    B._dbe_fit_surface_numpy = _orig_numpy_fit
    if name in ('dbe', 'asym'):
        if name == 'asym': B._dbe_fit_surface_numpy = make_asym(args.asym_k)
        try:
            return B.dynamic_background_extraction(img, **kw)
        finally:
            B._dbe_fit_surface_numpy = _orig_numpy_fit
    deg = 1 if name == 'poly1' else 2
    c = 4.685 * (B.Config.DBE_OUTLIER_SIGMA / 2.5)
    return B._patch_background_extraction(img, name, robust_poly(deg, c), admit_gradient=True, **kw)

def block_med(a, m, b=64):
    hb, wb = H // b, W // b
    a = a[:hb * b, :wb * b].reshape(hb, b, wb, b).transpose(0, 2, 1, 3).reshape(hb, wb, -1)
    m = m[:hb * b, :wb * b].reshape(hb, b, wb, b).transpose(0, 2, 1, 3).reshape(hb, wb, -1)
    a = np.where(m > 0, np.nan, a)
    return np.nanmedian(a, axis=2).ravel()

def smooth_grid(g, s=4.0):
    m = np.isfinite(g).astype(float); v = np.where(m > 0, g, 0.0)
    return gaussian_filter(v, s) / np.maximum(gaussian_filter(m, s), 1e-6)

def score(out, neb, star_mask):
    errs, kepts = [], []
    for c in range(3):
        o = block_med(out[:, :, c].astype(np.float64), star_mask); t = block_med(neb[:, :, c], star_mask)
        ok = np.isfinite(o) & np.isfinite(t)
        d = o[ok] - t[ok]; d -= np.median(d)
        errs.append(np.sqrt(np.mean(d ** 2)) / SIG)
        tv = t[ok] - t[ok].mean()
        kepts.append(float(np.sum(tv * (o[ok] - o[ok].mean())) / np.sum(tv * tv)) if np.sum(tv * tv) > 1e-6 else np.nan)
    return np.mean(errs), np.nanmean(kepts) if not np.all(np.isnan(kepts)) else np.nan

print(f"frame {H}x{W}, noise {SIG} ADU/px. left = gradient left on the no-nebula copy (rms of 64 px block medians, px sigma); "
      f"kept = share of the injected nebula that survives (slope of with-minus-without on truth); err = total error with nebula")
res = {}
for scene in args.scenes:
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        g = gradient(rng); st, smask = stars(rng); neb = nebula(scene, rng)
        noise = rng.normal(0, SIG, (H, W, 3))
        base = SKY[None, None, :] + g + st[:, :, None] * np.array([1.0, 1.0, 0.9]) + noise
        img0 = base.astype(np.float32); img1 = (base + neb).astype(np.float32)
        line = [f"{scene:8s} s{seed}"]
        for v in args.variants:
            o0 = run_variant(v, img0, smask, scene); o1 = run_variant(v, img1, smask, scene)
            left, _ = score(o0, np.zeros_like(neb), smask)
            err, _ = score(o1, neb, smask)
            ks = []
            for c in range(3):
                d = block_med((o1 - o0)[:, :, c].astype(np.float64), smask); t = block_med(neb[:, :, c], smask)
                hb, wb = H // 64, W // 64
                d = smooth_grid(d.reshape(hb, wb)).ravel(); t = smooth_grid(t.reshape(hb, wb)).ravel()
                ok = np.isfinite(d) & np.isfinite(t); tv = t[ok] - t[ok].mean()
                if np.sum(tv * tv) > 1e-6: ks.append(np.sum(tv * (d[ok] - d[ok].mean())) / np.sum(tv * tv))
            kept = float(np.mean(ks)) if ks else float('nan')
            res.setdefault((scene, v), []).append((left, kept, err))
            line.append(f"{v}: left {left:4.2f} kept {kept:4.2f} err {err:4.2f}")
        print(" | ".join(line), f"[asym fit calls {CALLS[0]}]", flush=True)
print("\nmeans over seeds")
for (scene, v), r in res.items():
    a = np.array(r); print(f"{scene:8s} {v:6s} left {a[:,0].mean():4.2f}  kept {np.nanmean(a[:,1]):4.2f}  err {a[:,2].mean():4.2f}")
