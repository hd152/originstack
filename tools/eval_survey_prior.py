"""Survey-anchored restoration: the same field from Pan-STARRS as a prior, kept consistent
with the user's own stack. Scored against an independent survey (SDSS DR9; DESI Legacy DR10 for southern fields).

Research tool (2026-12, dev-notes/research-2026-12.md). For crops made by
``tools/fetch_ps1_truth.py`` (``origin`` = the stack crop, ``ps1`` = PS1 g, r, i on its grid):

``fetch-truth STACK CROPS_DIR [--hips CDS/P/SDSS9]``
    adds ``truth`` (the survey's g, r, i from CDS hips2fits, SUB x SUB samples per Origin
    pixel, averaged) to each crop of that stack. SDSS DR9 by default: Legacy DR10's g/r/i are
    DECam (south) only, NaN at Sunflower, M33 and M51.

``eval CROPS_DIR``
    per crop, both surveys are put in Origin colour and at the v4 target sharpness exactly as
    ``gen_survey_pairs.make_target`` builds the deconvolver's training target (3 x 3 colour
    matrix, per-crop scale from star fluxes, Gaussian FWHM 2 px, scales above 16 px from the
    Origin stack). Methods:

    * ``input``        the stack crop
    * ``v4``           the learned deconvolver (``src/data/nn_deconv.npz``, restore sigma 4)
    * ``prior``        the PS1 target alone (what pasting the survey would give)
    * ``anchored``     prior + Wiener(stack - blur(prior)): the PSF that takes the prior to the
                       stack is fitted (Gaussian sigma), the residual holds noise plus every
                       disagreement (a transient, a variable star, a comet, colour or scale
                       error), its signal power is estimated from its own spectrum and it is
                       carried to the target resolution with a capped Wiener gain.

    Scores against the truth target as ``eval_ps1_truth.py`` does (fine-scale error in the
    input's noise units, star width / truth, invented peaks per Mpx, sky noise / input), and two
    honesty tests: five synthetic point sources (peaks 5, 8 and 15 noise sigma) injected into the stack
    and absent from the prior -- recovered flux / injected --, and three bright stars erased from
    the prior -- their flux in the output / in the truth --. Data consistency: the
    high-passed sky of stack - blur(output) in the input's noise units.

Usage:
    python tools/eval_survey_prior.py fetch-truth STACK.fits CROPS_DIR [--hips CDS/P/SDSS9]
    python tools/eval_survey_prior.py eval CROPS_DIR [--json out.json]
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

from gen_survey_pairs import LUMA, crop_scale, gauss_fwhm, make_target, star_fluxes  # noqa: E402

# Origin R, G, B against survey g, r, i (nn-deconv-runbook.md, v4 target)
M = np.array([[.33, .51, .16], [.56, .43, .01], [.91, .09, .00]])
TARGET_FWHM, KEEP_SIGMA = 2.0, 16.0
SUB = 3
DETECT_SIGMA = 5.0
METHODS = ("input", "v4", "prior", "anchored")
INJECT_PEAKS = (5.0, 8.0, 15.0)     # injected point-source peaks, input noise sigma


def fetch_truth(stack, crops, hips):
    from astropy.io import fits
    from astropy.wcs import WCS

    from src import net_query
    hdr = fits.getheader(stack)
    wcs = WCS(hdr, naxis=2)
    stem = os.path.splitext(os.path.basename(stack))[0]
    for p in sorted(glob.glob(os.path.join(crops, stem + "_c*.npz"))):
        f = dict(np.load(p))
        if "truth" in f:
            continue
        y0, x0, h, w = (int(v) for v in f["box"])
        fw = wcs.deepcopy()
        fw.wcs.crpix = (fw.wcs.crpix - np.array([x0, y0], float) - 0.5) * SUB + 0.5
        if fw.wcs.has_cd():
            fw.wcs.cd = fw.wcs.cd / SUB
        else:
            fw.wcs.cdelt = fw.wcs.cdelt / SUB
        hd = fw.to_header()
        js = {k: hd[k] for k in hd if k not in ("COMMENT", "HISTORY")}
        js.update(NAXIS=2, NAXIS1=w * SUB, NAXIS2=h * SUB)
        bands = []
        for b in "gri":
            raw = net_query.hips2fits_wcs(f"{hips}/{b}", json.dumps(js), timeout=600)
            if raw is None:
                raise SystemExit(f"{os.path.basename(p)}: hips2fits failed for {b}")
            import io
            a = np.asarray(fits.getdata(io.BytesIO(raw)), np.float64)
            a = a.reshape(h, SUB, w, SUB).mean((1, 3))
            bands.append(np.where(a == 0, np.nan, a).astype(np.float32))   # 0 = outside the footprint
        f["truth"] = np.stack(bands, -1)
        np.savez(p, **f)
        print(f"{os.path.basename(p)}: {hips} covered {np.isfinite(f['truth']).all(-1).mean():.3f}", flush=True)


def mad(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def hp(x):
    return x - ndi.gaussian_filter(x, KEEP_SIGMA)


def blur(img, s):
    return np.stack([ndi.gaussian_filter(img[..., c], s) for c in range(3)], -1) if s > 0 else img


def fit_sigma(A, T, mask):
    la, lt = A @ LUMA, T @ LUMA
    best = (np.inf, 0.0)
    for s in np.arange(0.0, 3.01, 0.1):
        r = hp(la) - hp(ndi.gaussian_filter(lt, s) if s > 0 else lt)
        e = mad(r[mask])
        if e < best[0]:
            best = (e, float(s))
    return best[1]


KERNEL = 7   # half-size of the fitted prior -> stack kernel


def forward(T, A, valid):
    """The prior as the stack would see it: per channel a (2 KERNEL + 1)^2 kernel fitted by
    least squares on the high-passed images (PSF, sub-pixel offset and scale in one), not a
    Gaussian -- the Gaussian left galaxy-shaped residuals that the change gate then pasted in."""
    from numpy.lib.stride_tricks import sliding_window_view
    n = 2 * KERNEL + 1
    out = np.empty_like(T)
    rng = np.random.default_rng(1)
    for c in range(3):
        t = hp(np.nan_to_num(T[..., c]))
        a = hp(A[..., c])
        win = sliding_window_view(np.pad(t, KERNEL, mode="reflect"), (n, n))   # (H, W, n, n)
        ok = np.argwhere(valid)
        pick = ok[rng.choice(len(ok), min(len(ok), 60000), replace=False)]
        X = win[pick[:, 0], pick[:, 1]].reshape(len(pick), -1)
        k = np.linalg.lstsq(X, a[pick[:, 0], pick[:, 1]], rcond=None)[0].reshape(n, n)
        out[..., c] = ndi.correlate(np.nan_to_num(T[..., c]), k, mode="reflect")
        # the large scales of the stack are part of T already; keep them as they are
        out[..., c] += ndi.gaussian_filter(np.nan_to_num(T[..., c]), KEEP_SIGMA) * (1 - k.sum())
    return out


def anchored(A, T, s, valid, k=DETECT_SIGMA):
    """T plus the residual (stack - blur(T)) wherever it holds a significant change.

    v1 carried the whole residual through a Fourier Wiener gain and amplified the stack's
    correlated noise 3.4x. Disagreements between a stack and a survey are local (a transient,
    a variable or moving object, a star the survey lacks), so they are found in space: the
    residual's luminance is matched-filtered with the stack's PSF, pixels above ``k`` of its
    own robust sigma (grown by 2 PSF widths, edges softened) take the residual at the stack's
    resolution -- flux is kept, sharpness is not invented -- and the rest is the prior."""
    r = np.where(valid[..., None], A - forward(T, A, valid), 0.0)
    r = np.stack([r[..., c] - ndi.gaussian_filter(r[..., c], KEEP_SIGMA) for c in range(3)], -1)
    s_psf = np.hypot(s, TARGET_FWHM / 2.3548)
    # point-like changes only: a difference of Gaussians at the PSF's scale; the extended
    # mismatch of a galaxy's colour or the PSF's wings is a model error, not a change
    lr = r @ LUMA
    mf = ndi.gaussian_filter(lr, s_psf) - ndi.gaussian_filter(lr, 3 * s_psf)
    det = (mf / mad(mf[valid])) > k
    det = ndi.binary_dilation(det, iterations=max(1, int(round(2 * 2.3548 * s_psf))))
    gate = np.clip(ndi.gaussian_filter(det.astype(float), 1.0) * 1.5, 0, 1)
    return T + gate[..., None] * r


def ap_flux(img, y, x, r=5, r_in=8, r_out=12):
    yy, xx = np.mgrid[-r_out:r_out + 1, -r_out:r_out + 1]
    d = np.hypot(yy, xx)
    c = img[y - r_out:y + r_out + 1, x - r_out:x + r_out + 1]
    return float((c - np.median(c[(d >= r_in) & (d <= r_out)]))[d <= r].sum())


def peaks(img, thresh):
    mx = ndi.maximum_filter(img, size=5)
    return np.argwhere((img == mx) & (img > thresh))


def evaluate(crops, out_json=None, fusion=None, admm=None, stacks=(), methods=None):
    from src.nn_denoise import nn_denoise
    v4 = os.path.join(ROOT, "src", "data", "nn_deconv.npz")
    rng = np.random.default_rng(0)
    res = {}
    names = tuple(methods or METHODS) + (("fusion",) if fusion else ()) + (("admm",) if admm else ())
    for p in sorted(glob.glob(os.path.join(crops, "*.npz"))):
        f = np.load(p)
        if "truth" not in f:
            continue
        k = os.path.basename(p)[:-4]
        A = f["origin"].astype(np.float64)
        P, L = f["ps1"].astype(np.float64), f["truth"].astype(np.float64)
        fo, fp, pos = star_fluxes(A, P)
        fo2, fl, pos2 = star_fluxes(A, L)
        if len(fo) < 3 or len(fo2) < 3:
            print(f"{k}: too few stars")
            continue
        Tp, mp, _ = make_target(A, P, M, crop_scale(fo, fp, M), TARGET_FWHM, KEEP_SIGMA, pos)
        Tl, ml, _ = make_target(A, L, M, crop_scale(fo2, fl, M), TARGET_FWHM, KEEP_SIGMA, pos2)
        Tp, Tl = Tp.astype(np.float64), Tl.astype(np.float64)
        mask = mp & ml
        la, lt = A @ LUMA, Tl @ LUMA
        sm = ndi.gaussian_filter(la, 3)
        sky = mask & (sm < np.quantile(sm[mask], 0.4))
        sig_in = mad(hp(la)[sky])
        tsig = mad(hp(lt)[sky])
        tpk = peaks(hp(lt), 1.5 * tsig)
        tmap = np.zeros(la.shape, bool)
        tmap[tpk[:, 0], tpk[:, 1]] = True
        tmap = ndi.binary_dilation(tmap, iterations=2)
        fw_t = gauss_fwhm(lt, pos2)
        s = fit_sigma(A, Tp, mask)

        def run(name, Ain, Tprior):
            if name == "input":
                return Ain
            if name == "v4":
                return nn_denoise(Ain.astype(np.float32), model_path=v4, restore_sigma=4.0).astype(np.float64)
            if name == "prior":
                return Tprior
            if name == "admm":
                # the unrolled ADMM deconvolver with its stack's PSF (tools/admm_deconv.py)
                from admm_deconv import admm_deconvolve, stack_psf
                sp = next(q for q in (os.path.join(d, re.sub(r"_c\d+$", "", k) + ".fits") for d in stacks)
                          if os.path.exists(q))
                return admm_deconvolve(Ain, admm, psf=stack_psf(sp), restore_sigma=4.0).astype(np.float64)
            if name == "fusion":
                import train_survey_fusion as TF
                Pin = P_erased if Tprior is Terase else P
                out = TF.apply(Ain, Pin, fusion)
                # too few stars to scale the prior: the fusion declines and the stack is left as it is
                return (Ain if out is None else out).astype(np.float64)
            return anchored(Ain, Tprior, s, mp)

        H, W = la.shape
        # injected point sources: sky positions away from the edges and from truth peaks
        cand = np.argwhere(sky & ~tmap)
        cand = cand[(cand[:, 0] > 20) & (cand[:, 0] < H - 20) & (cand[:, 1] > 20) & (cand[:, 1] < W - 20)]
        inj = cand[rng.choice(len(cand), 5, replace=False)]
        sA = gauss_fwhm(la, pos) / 2.3548
        g1 = np.exp(-0.5 * (np.mgrid[-12:13, -12:13] ** 2).sum(0) / sA ** 2)
        injected = {}
        for amp in INJECT_PEAKS:
            g = g1 * amp * sig_in / g1.max()
            Ainj = A.copy()
            for y, x in inj:   # the sky's own colour, so the luminance gains exactly g
                Ainj[y - 12:y + 13, x - 12:x + 13] += g[..., None] * (A[y, x] / la[y, x] if la[y, x] > 0 else 1.0)
            injected[amp] = (Ainj, float(g.sum()))
        # stars erased from the prior: the three brightest truth stars inside
        st = sorted(pos2, key=lambda q: -lt[q[0], q[1]])
        erase = [q for q in st if 20 < q[0] < H - 20 and 20 < q[1] < W - 20][:3]
        Terase = Tp.copy()
        P_erased = P.copy()          # the fusion network takes the raw survey: erase there too
        for y, x in erase:
            dd = np.hypot(*np.mgrid[-10:11, -10:11])
            for c in range(3):
                pr = P[y - 10:y + 11, x - 10:x + 11, c]
                P_erased[y - 10:y + 11, x - 10:x + 11, c] = np.where(dd <= 7, np.nanmedian(pr[dd >= 8]), pr)
            ring = Tp[y - 10:y + 11, x - 10:x + 11]
            d = np.hypot(*np.mgrid[-10:11, -10:11])
            for c in range(3):
                med = np.median(ring[..., c][d >= 8])
                Terase[y - 10:y + 11, x - 10:x + 11, c] = np.where(d <= 7, med, ring[..., c])
        res[k] = {"sigma_fit": s}
        for name in names:
            out = run(name, A, Tp)
            lo = out @ LUMA
            d = (hp(lo) - hp(lt)) / sig_in
            osig = mad(hp(lo)[sky])
            pk = peaks(hp(lo), 3 * osig)
            fake = (~tmap[pk[:, 0], pk[:, 1]] & mask[pk[:, 0], pk[:, 1]]).sum()
            r = {"error": float(np.sqrt(np.mean(d[mask] ** 2))),
                 "error_sky": float(np.sqrt(np.mean(d[sky] ** 2))),
                 "error_signal": float(np.sqrt(np.mean(d[mask & ~sky] ** 2))),
                 "width": gauss_fwhm(lo, pos2) / fw_t,
                 "invented_per_mpx": float(fake / (mask.sum() / 1e6)),
                 "noise": osig / sig_in,
                 "consistency": mad(hp(la - blur(out, s) @ LUMA)[sky]) / sig_in}
            for amp, (Ainj, f_inj) in injected.items():
                oi = run(name, Ainj, Tp) @ LUMA
                r[f"transient_{amp:g}"] = float(np.median([(ap_flux(oi, y, x) - ap_flux(lo, y, x)) / f_inj for y, x in inj]))
            oe = run(name, A, Terase) @ LUMA
            r["erased_star_recovered"] = float(np.median([ap_flux(oe, y, x) / max(ap_flux(lt, y, x), 1e-9) for y, x in erase]))
            res[k][name] = r
        print(k + f" (sigma {s:.1f})\n" + "\n".join(
            f"   {n:9s} err {r['error']:.2f} sky {r['error_sky']:.2f} sig {r['error_signal']:.2f} width {r['width']:.2f} "
            f"inv {r['invented_per_mpx']:.0f} noise {r['noise']:.2f} consist {r['consistency']:.2f} "
            + " ".join(f"tr{a:g} {r[f'transient_{a:g}']:.2f}" for a in INJECT_PEAKS) + f" erased {r['erased_star_recovered']:.2f}"
            for n, r in res[k].items() if n != "sigma_fit"), flush=True)
    keys = ("error", "error_sky", "error_signal", "width", "invented_per_mpx", "noise", "consistency",
            *(f"transient_{a:g}" for a in INJECT_PEAKS), "erased_star_recovered")
    print(f"\nmedians over {len(res)} crops:")
    for n in names:
        print(f"  {n:9s} " + "  ".join(f"{m} {np.median([res[k][n][m] for k in res]):.3f}" for m in keys))
    if out_json:
        json.dump(res, open(out_json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("fetch-truth")
    a1.add_argument("stack")
    a1.add_argument("crops")
    a1.add_argument("--hips", default="CDS/P/SDSS9")
    a2 = sp.add_parser("eval")
    a2.add_argument("crops")
    a2.add_argument("--json")
    a2.add_argument("--fusion", help="survey-fusion weights (train_survey_fusion.py)")
    a2.add_argument("--admm", help="unrolled ADMM deconvolver weights (admm_deconv.py); needs --stacks")
    a2.add_argument("--stacks", nargs="*", default=[], help="folders of the crops' whole stacks (<session>.fits)")
    a2.add_argument("--methods", nargs="*", default=None, help=f"subset of {METHODS}")
    a = ap.parse_args()
    if a.cmd == "fetch-truth":
        fetch_truth(a.stack, a.crops, a.hips)
    else:
        evaluate(a.crops, a.json, a.fusion, a.admm, a.stacks, a.methods)


if __name__ == "__main__":
    main()
