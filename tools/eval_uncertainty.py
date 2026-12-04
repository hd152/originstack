"""Calibrated per-pixel uncertainty for the learned steps (dev-notes/ROADMAP.md, 2026-12 candidates).

Conformal intervals in the sense of Angelopoulos et al. (ICML 2022): for a model output ``out`` and
a heuristic scale map ``s`` built only from what a run has (the stack, the output, the prior), the
interval is ``out +- lam * s``. ``lam`` is calibrated on crops with an independent survey truth so
that, for a new image from the same distribution, with probability >= 1 - beta at least 1 - alpha of
its pixels are covered (per-image score = the (1 - alpha) quantile of |error| / s over its pixels;
``lam`` = the ceil((n + 1)(1 - beta))-th smallest score: split conformal over images, since pixels
within an image are not exchangeable).

The quantity is the one ``eval_survey_prior`` scores: luminance on scales below ``KEEP_SIGMA`` (the
larger scales come from the stack in every method), in units of the stack's sky noise, on pixels
outside saturated stars.

    python tools/eval_uncertainty.py collect CROPS_DIR --method v4 --out DIR
    python tools/eval_uncertainty.py collect CROPS_DIR --method shipped --out DIR [--keys-from SPLIT_DIR]
    python tools/eval_uncertainty.py collect CROPS_DIR --method fusion --fusion W.npz --out DIR
    python tools/eval_uncertainty.py calibrate --tune DIR [DIR ...] --cal DIR [DIR ...] --test DIR [DIR ...]
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import eval_survey_prior as E  # noqa: E402
from gen_survey_pairs import crop_scale, make_target, star_fluxes  # noqa: E402

ALPHA, BETA = 0.1, 0.1
SMOOTH = 3.0          # px: the scale map's local averaging
GRID_A = (0.0, 0.03, 0.1, 0.3)      # weight of the signal term
GRID_B = (0.0, 0.3, 1.0, 3.0)       # weight of what the model changed in the stack
GRID_C = (0.0, 0.3, 1.0, 3.0)       # weight of the output's departure from the prior (fusion only)


def shipped_nn(A, blend=0.75):
    """The default Phase 4 ``--deconvolve nn`` call (postprocess.py): the deconvolver with star
    rescaling and the star-aware restore, blended ``blend`` / ``1 - blend`` with the nn denoiser
    (0.75 by default, 0.35 under ``--auto`` for galaxies)."""
    from src.nn_denoise import DECONV_MODEL_PATH, TRAIN_FWHM_RANGE, nn_denoise
    A = A.astype(np.float32)
    dec = nn_denoise(A, model_path=DECONV_MODEL_PATH, restore_sigma=4.0, fwhm_range=TRAIN_FWHM_RANGE,
                     star_restore_frac=0.4)
    den = nn_denoise(A, restore_sigma=4.0)
    return (np.float32(blend) * dec + np.float32(1.0 - blend) * den).astype(np.float64)


def collect(crops, method, out_dir, fusion=None, keys_from=None, blend=0.75):
    """Per crop: the error d and the run-time inputs of the scale map, in noise units."""
    from src.nn_denoise import nn_denoise
    v4 = os.path.join(ROOT, "src", "data", "nn_deconv.npz")
    os.makedirs(out_dir, exist_ok=True)
    keys = None
    if keys_from:
        keys = {os.path.basename(q)[:-4] for q in glob.glob(os.path.join(keys_from, "*.npz"))}
    for p in sorted(glob.glob(os.path.join(crops, "*.npz"))):
        k = os.path.basename(p)[:-4]
        dst = os.path.join(out_dir, k + ".npz")
        if os.path.exists(dst) or (keys is not None and k not in keys):
            continue
        f = np.load(p)
        A = f["origin"].astype(np.float64)
        P, L = f["ps1"].astype(np.float64), f["truth"].astype(np.float64)
        fo, fp, pos = star_fluxes(A, P)
        fo2, fl, pos2 = star_fluxes(A, L)
        if len(fo) < 3 or len(fo2) < 3:
            print(f"{k}: too few stars -- skipped", flush=True)
            continue
        Tp, mp, _ = make_target(A, P, E.M, crop_scale(fo, fp, E.M), E.TARGET_FWHM, E.KEEP_SIGMA, pos)
        Tl, ml, _ = make_target(A, L, E.M, crop_scale(fo2, fl, E.M), E.TARGET_FWHM, E.KEEP_SIGMA, pos2)
        la, lt, lp = A @ E.LUMA, Tl @ E.LUMA, Tp @ E.LUMA
        mask = mp & ml
        sm = ndi.gaussian_filter(la, 3)
        sig = E.mad(E.hp(la)[mask & (sm < np.quantile(sm[mask], 0.4))])
        if method == "v4":
            out = nn_denoise(A.astype(np.float32), model_path=v4, restore_sigma=4.0).astype(np.float64)
        elif method == "shipped":
            out = shipped_nn(A, blend)
        else:
            import train_survey_fusion as TF
            o = TF.apply(A, P, fusion)
            if o is None:
                print(f"{k}: fusion declined -- skipped", flush=True)
                continue
            out = o.astype(np.float64)
        zo, za, zp, zt = (E.hp(x) / sig for x in (out @ E.LUMA, la, lp, lt))
        np.savez_compressed(dst, d=(zo - zt).astype(np.float32), zo=zo.astype(np.float32),
                            za=za.astype(np.float32), zp=zp.astype(np.float32), mask=mask)
        print(f"{k}: rms error {np.sqrt(np.mean((zo - zt)[mask] ** 2)):.2f}", flush=True)


def scale_map(z, a, b, c):
    g = lambda x: ndi.gaussian_filter(x, SMOOTH)  # noqa: E731
    return np.sqrt(1.0 + b * g((z["zo"] - z["za"]) ** 2) + c * g((z["zo"] - z["zp"]) ** 2)
                   + (a * np.maximum(g(z["zo"]), 0.0)) ** 2)


def load(dirs):
    out = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
            f = np.load(p)
            out.append((os.path.basename(p)[:-4], {k: f[k].astype(np.float64) if k != "mask" else f[k] for k in f.files}))
    return out


def image_scores(crops, abc, alpha=ALPHA):
    """Per image: the (1 - alpha) quantile of |d| / s over its unmasked pixels, and mean s there."""
    sc, ms = [], []
    for _k, z in crops:
        s = scale_map(z, *abc)
        m = z["mask"]
        sc.append(float(np.quantile(np.abs(z["d"][m]) / s[m], 1 - alpha)))
        ms.append(float(s[m].mean()))
    return np.array(sc), np.array(ms)


def conformal_lambda(scores, beta=BETA):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - beta)))
    return float(np.sort(scores)[min(k, n) - 1]) if k <= n else float("inf")


def calibrate(tune, cal, test, has_prior, alpha=ALPHA, beta=BETA):
    """Pick the scale map's weights on ``tune`` (narrowest mean interval at its own conformal
    lambda), calibrate lambda on ``cal``, report coverage and width on ``test``."""
    T, C, X = load(tune), load(cal), load(test)
    grid = itertools.product(GRID_A, GRID_B, GRID_C if has_prior else (0.0,))
    best = None
    for abc in grid:
        sc, ms = image_scores(T, abc, alpha)
        lam = conformal_lambda(sc, beta)
        w = lam * float(ms.mean())
        if best is None or w < best[0]:
            best = (w, abc)
    rows = {}
    for abc in ([(0.0, 0.0, 0.0)] + [best[1]]):
        sc, _ = image_scores(C, abc, alpha)
        lam = conformal_lambda(sc, beta)
        cov, width, per = [], [], {}
        for k, z in X:
            s = scale_map(z, *abc)
            m = z["mask"]
            c = float(np.mean(np.abs(z["d"][m]) <= lam * s[m]))
            cov.append(c)
            width.append(float(lam * s[m].mean()))
            per[k] = {"coverage": c, "half_width": width[-1]}
        name = "constant" if abc == (0.0, 0.0, 0.0) else "adaptive"
        rows[name] = {"weights": abc, "lambda": lam, "n_cal": len(C), "n_test": len(X),
                      "images_covered": float(np.mean(np.array(cov) >= 1 - alpha)),
                      "pixel_coverage_mean": float(np.mean(cov)), "half_width_mean": float(np.mean(width)),
                      "per_crop": per}
        print(f"{name:9s} weights {abc}: lambda {lam:.2f} (n_cal {len(C)}), test {len(X)} images: "
              f"{rows[name]['images_covered']:.2f} reach {1 - alpha:.0%} pixel coverage "
              f"(target >= {1 - beta:.0%}), mean pixel coverage {np.mean(cov):.3f}, "
              f"mean half-width {np.mean(width):.2f} sigma", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("crops")
    c.add_argument("--method", choices=("v4", "shipped", "fusion"), required=True,
                   help="v4: the deconvolver alone; shipped: the default Phase 4 --deconvolve nn call")
    c.add_argument("--fusion")
    c.add_argument("--out", required=True)
    c.add_argument("--keys-from", help="only the crops with a file of the same name in this directory "
                                       "(reuse an earlier tune / calibration split)")
    c.add_argument("--blend", type=float, default=0.75, help="shipped: the deconvolver's share (default 0.75)")
    k = sp.add_parser("calibrate")
    k.add_argument("--tune", nargs="+", required=True)
    k.add_argument("--cal", nargs="+", required=True)
    k.add_argument("--test", nargs="+", required=True)
    k.add_argument("--prior", action="store_true", help="the method saw the prior (fusion): fit its weight too")
    k.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a.crops, a.method, a.out, a.fusion, a.keys_from, a.blend)
    else:
        rows = calibrate(a.tune, a.cal, a.test, a.prior)
        if a.json:
            json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
