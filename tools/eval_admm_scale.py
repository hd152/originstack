"""Pixel-scale test of the unrolled ADMM deconvolver against the shipped resampling (2026-12-15).

Research tool (dev-notes/nn-deconv-runbook.md, "Unrolled ADMM"). The shipped deconvolver only saw
star FWHM 2.3-5.2 px; outside that ``nn_denoise(fwhm_range=TRAIN_FWHM_RANGE)`` resamples the image
so the stars land on the nearest bound. ADMM takes the PSF instead. Each held-out survey-truth crop
is resampled by ``f`` (cubic spline; stars become ``f`` x wider, as on a camera with ``1 / f`` the
pixel scale), deconvolved, resampled back by ``1 / f`` and scored on the original grid against the
crop's own truth target (``eval_survey_prior`` metric: fine-scale luminance error in the input's
noise units, star width / truth, invented peaks per Mpx). Methods:

  ``v41``         the shipped call: ``nn_denoise(..., fwhm_range=TRAIN_FWHM_RANGE)``, restore 4 px
  ``admm``        ADMM with the stack's PSF scaled by ``f`` and a ``2 f`` px target (the same
                  sharpening relative to the sky as at ``f = 1``), restore ``4 f`` px
  ``admm_fixed``  the same with the fixed 2 px target (what the network was trained to reach)

Usage: python tools/eval_admm_scale.py CROPS_DIR --admm W.npz --stacks DIR [DIR ...]
       [--factors 0.6 1.6 2.2] [--json out.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from eval_survey_prior import KEEP_SIGMA, TARGET_FWHM, M, hp, mad, peaks  # noqa: E402
from gen_survey_pairs import LUMA, crop_scale, gauss_fwhm, make_target, star_fluxes  # noqa: E402


def zoom_to(img: np.ndarray, shape) -> np.ndarray:
    zy, zx = shape[0] / img.shape[0], shape[1] / img.shape[1]
    return np.stack([ndi.zoom(img[..., c], (zy, zx), order=3, mode="reflect", grid_mode=True)
                     for c in range(img.shape[2])], -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("crops")
    ap.add_argument("--admm", required=True)
    ap.add_argument("--stacks", nargs="+", required=True)
    ap.add_argument("--factors", nargs="+", type=float, default=[0.6, 1.6, 2.2])
    ap.add_argument("--json")
    a = ap.parse_args()
    from admm_deconv import admm_deconvolve, psf_fwhm, stack_psf

    from src.nn_denoise import TRAIN_FWHM_RANGE, nn_denoise
    v41 = os.path.join(ROOT, "src", "data", "nn_deconv.npz")
    res = {}
    for p in sorted(glob.glob(os.path.join(a.crops, "*.npz"))):
        f = np.load(p)
        if "truth" not in f:
            continue
        k = os.path.basename(p)[:-4]
        sess = re.sub(r"_c\d+$", "", k)
        A = f["origin"].astype(np.float64)
        L = f["truth"].astype(np.float64)
        fo2, fl, pos2 = star_fluxes(A, L)
        if len(fo2) < 3:
            continue
        Tl, ml, _ = make_target(A, L, M, crop_scale(fo2, fl, M), TARGET_FWHM, KEEP_SIGMA, pos2)
        la, lt = A @ LUMA, Tl.astype(np.float64) @ LUMA
        sm = ndi.gaussian_filter(la, 3)
        sky = ml & (sm < np.quantile(sm[ml], 0.4))
        sig_in = mad(hp(la)[sky])
        tsig = mad(hp(lt)[sky])
        tpk = peaks(hp(lt), 1.5 * tsig)
        tmap = np.zeros(la.shape, bool)
        tmap[tpk[:, 0], tpk[:, 1]] = True
        tmap = ndi.binary_dilation(tmap, iterations=2)
        fw_t = gauss_fwhm(lt, pos2)
        sp = next(q for q in (os.path.join(d, sess + ".fits") for d in a.stacks) if os.path.exists(q))
        q0 = stack_psf(sp)

        def score(out):
            lo = out @ LUMA
            d = (hp(lo) - hp(lt)) / sig_in
            osig = mad(hp(lo)[sky])
            pk = peaks(hp(lo), 3 * osig)
            fake = (~tmap[pk[:, 0], pk[:, 1]] & ml[pk[:, 0], pk[:, 1]]).sum()
            return {"error": float(np.sqrt(np.mean(d[ml] ** 2))), "width": gauss_fwhm(lo, pos2) / fw_t,
                    "invented_per_mpx": float(fake / (ml.sum() / 1e6)), "noise": osig / sig_in}
        res[k] = {}
        for fac in a.factors:
            shape = (int(round(A.shape[0] * fac / 4)) * 4, int(round(A.shape[1] * fac / 4)) * 4)
            As = zoom_to(A, shape).astype(np.float32)
            q = np.array(q0, np.float64)
            q[:2] += np.log(fac)
            outs = {
                "input": As,
                "v41": nn_denoise(As, model_path=v41, restore_sigma=4.0, fwhm_range=TRAIN_FWHM_RANGE),
                "admm": admm_deconvolve(As, a.admm, psf=q, restore_sigma=4.0 * fac, target_fwhm=TARGET_FWHM * fac),
                "admm_fixed": admm_deconvolve(As, a.admm, psf=q, restore_sigma=4.0 * fac),
            }
            r = {n: score(zoom_to(o.astype(np.float64), A.shape[:2])) for n, o in outs.items()}
            r["stack_fwhm"] = psf_fwhm(q)
            res[k][f"{fac:g}"] = r
            print(f"{k} f {fac:g} (PSF {psf_fwhm(q):.2f} px): " + "  ".join(
                f"{n} err {v['error']:.2f} w {v['width']:.2f} inv {v['invented_per_mpx']:.0f}"
                for n, v in r.items() if n != "stack_fwhm"), flush=True)
    print(f"\nmedians over {len(res)} crops (ratios to v41 per crop):")
    for fac in a.factors:
        ks = [k for k in res if f"{fac:g}" in res[k]]
        line = []
        for n in ("input", "v41", "admm", "admm_fixed"):
            e = np.median([res[k][f"{fac:g}"][n]["error"] for k in ks])
            rr = np.median([res[k][f"{fac:g}"][n]["error"] / res[k][f"{fac:g}"]["v41"]["error"] for k in ks])
            w = np.median([res[k][f"{fac:g}"][n]["width"] for k in ks])
            inv = np.median([res[k][f"{fac:g}"][n]["invented_per_mpx"] for k in ks])
            better = sum(res[k][f"{fac:g}"][n]["error"] < res[k][f"{fac:g}"]["v41"]["error"] for k in ks)
            line.append(f"{n} err {e:.3f} (x{rr:.3f}, better {better}/{len(ks)}) width {w:.2f} inv {inv:.0f}")
        print(f"  f {fac:g}:\n    " + "\n    ".join(line))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
