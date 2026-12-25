"""Figures for the learned-deconvolution manuscript (paper/deconvolution).

    python make_figures.py crops CROP.npz [CROP.npz ...] --out crops.pdf [--zoom Y X SIZE]
    python make_figures.py curve --out width_noise.pdf
    python make_figures.py sheet CROPS_DIR --out sheet.png      # contact sheet, to pick a crop

``crops``: held-out survey-truth crops as written by tools/gen_fusion_pairs.py (keys ``origin``,
``ps1``, ``truth``): the Origin stack, the shipped ``--deconvolve nn`` call (v4.1, star rescaling,
star-aware restore, blend 0.75 with the nn denoiser), the opt-in survey fusion
(``src.survey_fusion.fuse`` with the deconvolver's unblended output for its gaps), the survey truth
mapped to Origin colour at the 2 px target (``gen_survey_pairs.make_target``), and the conformal
half-width map of the shipped output (``src.nn_uncertainty``). Every panel uses one stretch, set
from the stack.

``curve``: star width at the shipped model's noise for each trained variant, from the tables in
dev-notes/nn-deconv-runbook.md (2026-10-23 and 2026-10-24; tools/eval_nn_matched_noise.py on the
nine held-out seeing inputs). The numbers are typed in below, with the table they come from.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def _methods(path):
    import eval_survey_prior as E
    from gen_survey_pairs import crop_scale, make_target, star_fluxes

    from src import nn_uncertainty as U
    from src import survey_fusion as SF
    from src.nn_denoise import DECONV_MODEL_PATH, TRAIN_FWHM_RANGE, nn_denoise

    f = np.load(path)
    A = f["origin"].astype(np.float32)
    P = f["ps1"].astype(np.float32)
    L = f["truth"].astype(np.float64)
    dec = nn_denoise(A, model_path=DECONV_MODEL_PATH, restore_sigma=4.0,
                     fwhm_range=TRAIN_FWHM_RANGE, star_restore_frac=0.4)
    den = nn_denoise(A, restore_sigma=4.0)
    shipped = 0.75 * dec + 0.25 * den
    fused, info = SF.fuse(A, P, dec)
    fo, fl, pos = star_fluxes(A.astype(np.float64), L)
    T, _m, _ = make_target(A.astype(np.float64), L, E.M, crop_scale(fo, fl, E.M), E.TARGET_FWHM,
                           E.KEEP_SIGMA, pos)
    h, hinfo = U.half_width_map(A, shipped, 0.75)
    return {"stack": A, "v4.1": shipped, "fusion": fused, "truth": T,
            "h": h, "hinfo": hinfo, "src": str(f["truth_src"])}


LUMA = np.array([0.299, 0.587, 0.114])


def _stretch(img, lo, hi):
    """One arcsinh stretch of the luminance for every panel (the quantity the evaluation
    scores): ``lo`` the stack's sky, ``hi`` a common white level above it."""
    x = np.clip((np.nan_to_num(img) @ LUMA - lo) / hi, 0, None)
    return np.clip(np.arcsinh(x * 12) / np.arcsinh(12), 0, 1)


def _levels(A):
    lum = A @ LUMA
    sky = float(np.median(lum))
    sd = 1.4826 * float(np.median(np.abs(lum - sky)))
    return sky - 2.0 * sd, float(np.percentile(lum - sky, 99.9))


def crops(paths, out, zoom=None):
    rows = [_methods(p) for p in paths]
    cols = ["stack", "v4.1", "fusion", "truth", "h"]
    titles = ["Origin stack (input)", "Learned deconvolution\n(v4.1, shipped call)",
              "Survey fusion\n(opt-in)", "Survey truth\n(2 px target)", "Conformal half-width\n(sky $\\sigma$)"]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(7.4, 1.55 * len(rows) + 0.35))
    axes = np.atleast_2d(axes)
    for r, (row, path) in enumerate(zip(rows, paths)):
        lo, hi = _levels(row["stack"])
        sl = (slice(None), slice(None))
        if zoom:
            y, x, s = zoom
            sl = (slice(y, y + s), slice(x, x + s))
        for c, key in enumerate(cols):
            ax = axes[r, c]
            if key == "h":
                im = ax.imshow(row["h"][sl] / row["hinfo"]["sigma"], cmap="magma", vmin=0.4, vmax=3.0,
                               interpolation="nearest")
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, ticks=[0.5, 1, 2, 3])
                cb.ax.set_yticklabels(["0.5", "1", "2", "3"])
                cb.ax.tick_params(labelsize=6, width=0.4, length=2)
            elif row[key] is None:
                ax.text(0.5, 0.5, "declined", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.imshow(_stretch(row[key][sl], lo, hi), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=7)
        name = os.path.basename(path).replace(".npz", "")
        truth = "SDSS DR9" if "SDSS" in row["src"] else "Legacy DR10"
        axes[r, 0].set_ylabel(name.split("_Galaxy")[0].replace("_", " ") + f"\ntruth: {truth}", fontsize=6.5)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.3)
    fig.savefig(out, dpi=300)
    print("wrote", out)


def sheet(crops_dir, out):
    paths = sorted(glob.glob(os.path.join(crops_dir, "*.npz")))
    n = len(paths)
    k = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(k, k, figsize=(2 * k, 2 * k))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, p in zip(axes.ravel(), paths):
        A = np.load(p)["origin"]
        lo, hi = _levels(A)
        ax.imshow(_stretch(A, lo, hi), cmap="gray")
        ax.set_title(os.path.basename(p)[:-4][-22:], fontsize=6)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    print("wrote", out)


# Star width (output / input, same stars) at the shipped seeing-pair model's noise, nine held-out
# seeing inputs, medians. nn-deconv-runbook.md: "Matched noise" and "Capacity sweep" (2026-10-23),
# "Survey truth: v4" (2026-10-24, equal-noise width).
CURVE = [
    ("v3: seeing pairs (shipped Oct.)", 0.868, "origin"),
    ("f24: v3 recipe, retrained", 0.856, "origin"),
    ("f32: 1.7$\\times$ parameters", 0.877, "origin"),
    ("f48: 3.9$\\times$ parameters", 0.871, "origin"),
    ("x1: + cross-night pairs, blended", 0.892, "origin"),
    ("v1: Pan-STARRS target, no gate", 0.496, "survey"),
    ("v4: Pan-STARRS target, S/N gate", 0.581, "survey"),
]


def curve(out):
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    y = np.arange(len(CURVE))[::-1]
    col = {"origin": "#7a8796", "survey": "#2f6db3"}
    for yy, (name, w, kind) in zip(y, CURVE):
        ax.barh(yy, w, color=col[kind], height=0.62)
        ax.text(w + 0.01, yy, f"{w:.3f}", va="center", fontsize=6.5)
    ax.set_yticks(y)
    ax.set_yticklabels([c[0] for c in CURVE], fontsize=6.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("star FWHM out / in, at v3's sky noise")
    ax.axvline(1.0, color="k", lw=0.5, ls=":")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("crops")
    c.add_argument("paths", nargs="+")
    c.add_argument("--out", required=True)
    c.add_argument("--zoom", type=int, nargs=3)
    s = sp.add_parser("sheet")
    s.add_argument("dir")
    s.add_argument("--out", required=True)
    k = sp.add_parser("curve")
    k.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "crops":
        crops(a.paths, a.out, a.zoom)
    elif a.cmd == "sheet":
        sheet(a.dir, a.out)
    else:
        curve(a.out)


if __name__ == "__main__":
    main()
