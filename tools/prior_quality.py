"""Can a run tell whether the survey prior will help? A split-stack test (2026-12-15).

Research tool (dev-notes/survey-fusion-runbook.md). The survey fusion beats v4 on four of five
held-out fields, but its error follows the Pan-STARRS prior's (Spearman 0.95 per crop) and nothing
a run had predicted that: the stack-prior disagreement was dominated by the stack's noise. Here
the noise is taken out instead of compared against. With the odd/even half-stacks ``a`` and ``b``
(``tools/stack_with_halves.py``), any method ``X`` run on ``a`` and blurred to the stack's PSF
(``K``, the relative kernel from the 2 px target to the stack's Moffat PSF) is compared with ``b``:

    E[ |K X(a) - b|^2 ] = |K X(a) - truth_stack|^2 + var(b)        (b's noise is independent of a)

so ``|K X(a) - b|^2 - var(b)`` is an unbiased estimate of X's error at the stack's resolution,
and the difference between fusion and v4.1 needs no noise estimate at all. ``var(b)`` per pixel
comes from ``(a - b)^2`` (smoothed). Everything here is available at run time except the truth,
which only scores the measure.

Per held-out crop (``origin`` / ``ps1`` / ``truth`` crops of ``run_fusion_data.py``):
  truth score:  error of fusion and of v4.1 on the full stack against the survey truth
                (``eval_survey_prior`` metric), and their ratio;
  proxies:      ``d_split``   (split error of fusion - split error of v4.1) / var(b)
                ``r_split``   ratio of the noise-corrected split errors
                ``prior_fwd`` noise-corrected |K T_prior - stack|^2 / var(stack) (no halves needed)

A biased truth shows up as a truth chi^2 well above v4.1's. ``truth_bw`` re-weights the truth's
three channels so its luminance best matches the stack's (``fit_bands``, fitted on half a): the
part of the bias that is only a band / colour-model mismatch. ``--admm`` adds the unrolled ADMM
deconvolver (``tools/admm_deconv.py``) to both scores; ``--fusion`` is optional.

Usage: python tools/prior_quality.py --crops DIR [DIR ...] --halves DIR --stacks DIR [DIR ...]
       [--fusion W.npz] [--admm W.npz] [--json out.json]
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
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from eval_survey_prior import KEEP_SIGMA, TARGET_FWHM, M, hp, mad  # noqa: E402
from gen_survey_pairs import LUMA, crop_scale, make_target, star_fluxes  # noqa: E402

_SESSION = re.compile(r"_c\d+$")


def locate(crop_lum: np.ndarray, full_lum: np.ndarray):
    """(y, x) of ``crop_lum``'s top-left corner in ``full_lum`` by FFT cross-correlation of the
    high-passed, clipped images, and the normalised correlation at the peak."""
    def prep(x):
        x = x - ndi.gaussian_filter(x, 8)
        s = mad(x) + 1e-9
        return np.clip(x / s, -5, 20)
    a, b = prep(crop_lum), prep(full_lum)
    H, W = b.shape
    h, w = a.shape
    F = np.fft.rfft2(b) * np.conj(np.fft.rfft2(a, s=(H, W)))
    cc = np.fft.irfft2(F, s=(H, W))
    cc[H - h + 1:, :] = -np.inf
    cc[:, W - w + 1:] = -np.inf
    y, x = np.unravel_index(int(np.argmax(cc)), cc.shape)
    seg = b[y:y + h, x:x + w]
    r = float(np.corrcoef(a.ravel(), seg.ravel())[0, 1])
    return int(y), int(x), r


def match_scale(A: np.ndarray, Hm: np.ndarray):
    """Per channel (gain, offset) with A ~ gain * Hm + offset (robust: the halves are before
    colour calibration, the crop after); fitted on 1..99.5 percentile pixels."""
    g, o = np.empty(3), np.empty(3)
    for c in range(3):
        x, y = Hm[..., c].ravel(), A[..., c].ravel()
        lo, hi = np.percentile(x, [1, 99.5])
        k = (x > lo) & (x < hi)
        g[c], o[c] = np.polyfit(x[k], y[k], 1)
    return g, o


FIT_R = 7


def fit_conv(x: np.ndarray, y: np.ndarray, m: np.ndarray, seed: int = 1, return_kernel: bool = False) -> np.ndarray:
    """``x`` correlated with the (2 FIT_R + 1)^2 kernel that best maps it onto ``y`` (least squares
    on up to 60000 pixels of ``m``)."""
    from numpy.lib.stride_tricks import sliding_window_view
    n = 2 * FIT_R + 1
    win = sliding_window_view(np.pad(x, FIT_R, mode="reflect"), (n, n))
    ok = np.argwhere(m)
    pick = ok[np.random.default_rng(seed).choice(len(ok), min(len(ok), 60000), replace=False)]
    X = win[pick[:, 0], pick[:, 1]].reshape(len(pick), -1)
    k = np.linalg.lstsq(X, y[pick[:, 0], pick[:, 1]], rcond=None)[0].reshape(n, n)
    return k if return_kernel else ndi.correlate(x, k, mode="reflect")


def fit_bands(T: np.ndarray, y: np.ndarray, m: np.ndarray, seed: int = 2) -> np.ndarray:
    """Non-negative weights ``s`` (3) such that the luminance ``T @ s`` best explains ``y``: one
    shared kernel fitted from ``T``'s luminance onto ``y`` (``fit_conv``), then each high-passed
    channel blurred by it and the three regressed onto ``y`` (NNLS on up to 30000 pixels of ``m``).
    Free per-channel kernels were ill-conditioned (weights like -17 / 41 / -24)."""
    from scipy.optimize import nnls
    k = fit_conv(hp(T @ LUMA), y, m, return_kernel=True)
    ok = np.argwhere(m)
    pick = ok[np.random.default_rng(seed).choice(len(ok), min(len(ok), 30000), replace=False)]
    X = np.stack([ndi.correlate(hp(T[..., c]), k, mode="reflect")[pick[:, 0], pick[:, 1]] for c in range(3)], 1)
    s = nnls(X, y[pick[:, 0], pick[:, 1]])[0]
    return s if s.sum() > 0 else np.asarray(LUMA, float)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--crops", nargs="+", required=True)
    ap.add_argument("--halves", required=True, help="folder of <session>_halves.npz")
    ap.add_argument("--stacks", nargs="+", required=True, help="folders of the crops' own stacks (<session>.fits)")
    ap.add_argument("--fusion")
    ap.add_argument("--admm", help="unrolled ADMM deconvolver weights (tools/admm_deconv.py)")
    ap.add_argument("--json")
    a = ap.parse_args()
    import train_survey_fusion as TF

    from src.nn_denoise import nn_denoise
    v41 = os.path.join(ROOT, "src", "data", "nn_deconv.npz")

    def v4(x):
        return nn_denoise(x.astype(np.float32), model_path=v41, restore_sigma=4.0).astype(np.float64)

    def fusion(x, P):
        out = TF.apply(x, P, a.fusion)
        return None if out is None else out.astype(np.float64)

    def admm(x, psf):
        from admm_deconv import admm_deconvolve
        return admm_deconvolve(x.astype(np.float32), a.admm, psf=psf, restore_sigma=4.0).astype(np.float64)

    halves = {}
    res = {}
    files = sorted(sum((glob.glob(os.path.join(d, "*.npz")) for d in a.crops), []))
    for p in files:
        f = np.load(p)
        if "truth" not in f:
            continue
        k = os.path.basename(p)[:-4]
        sess = _SESSION.sub("", k)
        hpath = os.path.join(a.halves, sess + "_halves.npz")
        if not os.path.exists(hpath):
            print(f"{k}: no halves yet", flush=True)
            continue
        if sess not in halves:
            h = np.load(hpath)
            ha, hb = h["a"].astype(np.float32), h["b"].astype(np.float32)
            # where the halves (the frames' common crop) sit in the crops' own stack, which with
            # --full-field reaches past it: a central 1024 px block of the halves, found in the stack
            from astropy.io import fits
            spath = next(q for q in (os.path.join(d, sess + ".fits") for d in a.stacks) if os.path.exists(q))
            st = np.moveaxis(fits.getdata(spath).astype(np.float32), 0, -1) @ LUMA
            hl = (0.5 * (ha + hb)) @ LUMA
            cy, cx = max(0, hl.shape[0] // 2 - 512), max(0, hl.shape[1] // 2 - 512)
            by, bx, rr = locate(hl[cy:cy + 1024, cx:cx + 1024], st)
            psf = None
            if a.admm:
                from admm_deconv import stack_psf
                psf = stack_psf(spath)
            halves[sess] = (ha, hb, by - cy, bx - cx, psf)
            print(f"  {sess}: halves {ha.shape[:2]} at {by - cy},{bx - cx} of the stack {st.shape} (r {rr:.3f})", flush=True)
        ha, hb, oy, ox, psf = halves[sess]
        A = f["origin"].astype(np.float64)
        P, L = f["ps1"].astype(np.float64), f["truth"].astype(np.float64)
        y0, x0 = (int(v) for v in f["box"][:2])
        # the part of the crop the halves cover, trimmed to multiples of 4 (the U-Nets' poolings)
        Hh, Wh = ha.shape[:2]
        ty0, tx0 = max(y0, oy), max(x0, ox)
        ty1, tx1 = min(y0 + A.shape[0], oy + Hh), min(x0 + A.shape[1], ox + Wh)
        hh, ww = (ty1 - ty0) // 4 * 4, (tx1 - tx0) // 4 * 4
        if hh * ww < 0.6 * A.shape[0] * A.shape[1]:
            print(f"{k}: halves cover {max(hh, 0) * max(ww, 0) / (A.shape[0] * A.shape[1]):.0%} of it, skipped", flush=True)
            continue
        sl = (slice(ty0 - y0, ty0 - y0 + hh), slice(tx0 - x0, tx0 - x0 + ww))
        A, P, L = A[sl], P[sl], L[sl]
        Ha = ha[ty0 - oy:ty0 - oy + hh, tx0 - ox:tx0 - ox + ww].astype(np.float64)
        Hb = hb[ty0 - oy:ty0 - oy + hh, tx0 - ox:tx0 - ox + ww].astype(np.float64)
        r = float(np.corrcoef(hp(A @ LUMA).ravel(), hp((Ha + Hb) @ LUMA).ravel())[0, 1])
        if r < 0.5:
            print(f"{k}: the halves do not match the crop (correlation {r:.2f})", flush=True)
            continue
        g, o = match_scale(A, 0.5 * (Ha + Hb))
        Ha, Hb = Ha * g + o, Hb * g + o
        # truth score, exactly as eval_survey_prior: fine-scale luminance error in the input's noise units
        fo, fp, pos = star_fluxes(A, P)
        fo2, fl, pos2 = star_fluxes(A, L)
        if len(fo) < 3 or len(fo2) < 3:
            print(f"{k}: too few stars", flush=True)
            continue
        Tp, mp, _ = make_target(A, P, M, crop_scale(fo, fp, M), TARGET_FWHM, KEEP_SIGMA, pos)
        Tl, ml, _ = make_target(A, L, M, crop_scale(fo2, fl, M), TARGET_FWHM, KEEP_SIGMA, pos2)
        mask = mp & ml
        la = A @ LUMA
        sm = ndi.gaussian_filter(la, 3)
        sky = mask & (sm < np.quantile(sm[mask], 0.4))
        sig_in = mad(hp(la)[sky])
        lt = Tl.astype(np.float64) @ LUMA

        def terr(out, ref=lt):
            d = (hp(out @ LUMA if out.ndim == 3 else out) - hp(ref)) / sig_in
            return float(np.sqrt(np.mean(d[mask] ** 2)))
        full = {"v41": v4(A)}
        if a.fusion:
            full["fusion"] = fusion(A, P)
            if full["fusion"] is None:
                print(f"{k}: fusion declines", flush=True)
                continue
        if a.admm:
            full["admm"] = admm(A, psf)
        # split test: each method run on half a, a 15 x 15 kernel fitted from it to half b (absorbs
        # PSF, sub-pixel offset and scale; 225 parameters on ~2.6e5 pixels), then chi^2 of the
        # rest in b's own noise units: 1.0 = agrees with the data to within its noise
        half = {"v41": v4(Ha)}
        if a.fusion:
            half["fusion"] = fusion(Ha, P)
            if half["fusion"] is None:
                print(f"{k}: fusion declines on the half", flush=True)
                continue
        if a.admm:
            half["admm"] = admm(Ha, psf)
        lb = hp(Hb @ LUMA)
        var_b = ndi.gaussian_filter(hp((Ha - Hb) @ LUMA) ** 2, 4.0) / 2.0     # var(b) ~ var(a - b) / 2
        sm = ndi.gaussian_filter(Hb @ LUMA, 3)
        m = mp & (sm < np.quantile(sm, 0.999))
        sky = m & (sm < np.quantile(sm[m], 0.4))
        star = m & (ndi.maximum_filter(hp(sm), 9) > 10 * np.sqrt(np.median(var_b)))
        regions = {"sky": sky, "mid": m & ~sky & ~star, "all": m & ~star}
        # the truth with its band weights fitted to the data (half a, so b's noise stays independent),
        # rescaled to the truth's own luminance scale
        bw = fit_bands(Tl.astype(np.float64), hp(Ha @ LUMA), m & ~star)
        lt_bw = Tl.astype(np.float64) @ bw
        lt_bw *= float(np.sum(hp(lt)[mask] * hp(lt_bw)[mask]) / max(np.sum(hp(lt_bw)[mask] ** 2), 1e-30))
        err = {n: terr(X) for n, X in full.items()}
        err_bw = {n: terr(X, lt_bw) for n, X in full.items()}
        err["prior"] = terr(Tp.astype(np.float64))
        chi = {}
        lums = {n: X @ LUMA for n, X in half.items()}
        lums.update(prior=Tp.astype(np.float64) @ LUMA, truth=lt, truth_bw=lt_bw)
        for name, X in lums.items():
            r2 = (fit_conv(hp(X), lb, m) - lb) ** 2 / var_b
            chi[name] = {rn: float(np.mean(r2[rm])) if rm.any() else float("nan") for rn, rm in regions.items()}
        res[k] = {"err": err, "err_bw": err_bw, "band_w": (bw / bw.sum()).tolist(), "chi": chi,
                  "truth_excess": chi["truth"]["all"] - chi["v41"]["all"],
                  "truth_bw_excess": chi["truth_bw"]["all"] - chi["v41"]["all"], "loc_corr": r, "gain": g.tolist()}
        for n in full:
            if n != "v41":
                res[k][f"truth_ratio_{n}"] = err[n] / err["v41"]
                res[k][f"truth_bw_ratio_{n}"] = err_bw[n] / err_bw["v41"]
                res[k][f"d_split_{n}"] = chi[n]["all"] - chi["v41"]["all"]
        q = res[k]
        print(f"{k}: truth err " + " ".join(f"{n} {v:.2f}" for n, v in q["err"].items())
              + "  bw-truth err " + " ".join(f"{n} {v:.2f}" for n, v in q["err_bw"].items())
              + "  chi2 all/mid " + "  ".join(f"{n} {c['all']:.2f}/{c['mid']:.2f}" for n, c in chi.items())
              + f"  bands {np.round(q['band_w'], 2).tolist()}  ({hh}x{ww} px, r {r:.3f})", flush=True)
    ks = sorted(res)
    if not ks:
        return
    others = [n for n in res[ks[0]]["err"] if n not in ("v41", "prior")]
    print(f"\n{len(ks)} crops")
    for n in others:
        for t in ("truth", "truth_bw"):
            tr = np.array([res[k][f"{t}_ratio_{n}"] for k in ks])
            print(f"  {n} / v4.1 against {t:8s}: median {np.median(tr):.3f}, better on {int((tr < 1).sum())}/{len(ks)}")
        ds = np.array([res[k][f"d_split_{n}"] for k in ks])
        print(f"  {n} - v4.1 split chi2 (all): median {np.median(ds):+.3f}, better on {int((ds < 0).sum())}/{len(ks)}")
        if len(ks) >= 5:
            tr = np.array([res[k][f"truth_ratio_{n}"] for k in ks])
            for name in ("truth_excess", "truth_bw_excess"):
                v = np.array([res[k][name] for k in ks])
                print(f"    {name} Spearman vs {n} truth ratio {stats.spearmanr(v, tr).statistic:+.2f}")
    by = {}
    for k in ks:
        by.setdefault(_SESSION.sub("", k).rsplit("_20", 1)[0], []).append(k)
    names = list(res[ks[0]]["chi"])
    print("  per field, median split chi2 (all): " + " ".join(names))
    for t, kk in by.items():
        print(f"  {t:22s} n {len(kk):2d}  "
              + "  ".join(f"{n} {np.median([res[k]['chi'][n]['all'] for k in kk]):.2f}" for n in names)
              + "  |  " + "  ".join(f"{n}/v41 truth {np.median([res[k][f'truth_ratio_{n}'] for k in kk]):.2f}"
                                    f" bw {np.median([res[k][f'truth_bw_ratio_{n}'] for k in kk]):.2f}"
                                    for n in others)
              + f"  bands {np.round(np.median([res[k]['band_w'] for k in kk], axis=0), 2).tolist()}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
