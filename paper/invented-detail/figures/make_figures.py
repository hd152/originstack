"""Figures for the invented-detail paper.

    python make_figures.py plane  RESULTS.json --out plane.pdf     # sharpness vs unsupported claims
    python make_figures.py bands  RESULTS.json --out bands.pdf     # prediction excess per band
    python make_figures.py crops  SESSION_DIR  --out crops.pdf     # outputs with unsupported claims ringed

RESULTS.json is ``tools/eval_invented_detail.py summary ... --json``; SESSION_DIR a ``process``
output directory. Needs matplotlib (not a pipeline dependency).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAMILY = {  # colour = tool family (categorical slots 1-3), grey = linear filters and controls
    "OriginStack": "#257de0", "Siril": "#f47230", "GraXpert": "#00b894", "linear / control": "#8c8c8c"}
METHODS = [  # key, label, family
    ("raw", "raw half", "linear / control"),
    ("gauss1", "Gaussian 1 px", "linear / control"),
    ("unsharp", "unsharp mask", "linear / control"),
    ("inventor", "NN denoise + pasted stars", "linear / control"),
    ("os_wavelet", "OS wavelet", "OriginStack"),
    ("os_nn_denoise", "OS NN denoise", "OriginStack"),
    ("os_nn_deconv", "OS NN deconv", "OriginStack"),
    ("siril_denoise", "Siril NL-Bayes", "Siril"),
    ("siril_rl", "Siril RL (default)", "Siril"),
    ("siril_rl_mul", "Siril RL mult. 20", "Siril"),
    ("graxpert_05", "GX denoise 0.5", "GraXpert"),
    ("graxpert_10", "GX denoise 1.0", "GraXpert"),
    ("gx_deconv_obj", "GX deconv obj 0.5", "GraXpert"),
    ("gx_deconv_star", "GX deconv star 0.5", "GraXpert"),
    ("gx_deconv_star10", "GX deconv star 1.0", "GraXpert"),
]


def style(plt):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "legend.frameon": False, "pdf.fonttype": 42})


def per_session(res, key, f):
    return np.array([f(v["methods"][key]) if key in v["methods"] else np.nan for v in res.values()], float)


def fig_plane(res, out):
    import matplotlib.pyplot as plt
    style(plt)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pos = []
    for key, label, fam in METHODS:
        if key in ("siril_rl", "gauss1", "unsharp"):
            continue                        # identical to the raw half after reprojection (Table 2)
        u = per_session(res, key, lambda m: m["mean"]["claims"]["all"]["unsupported_per_mpx"])
        w = np.array([v["width"].get(key, np.nan) for v in res.values()], float)
        um, (u1, u3) = np.nanmedian(u), np.nanpercentile(u, [25, 75])
        wm, (w1, w3) = np.nanmedian(w), np.nanpercentile(w, [25, 75])
        c = FAMILY[fam]
        hollow = key == "inventor"
        ax.errorbar(wm, um, xerr=[[wm - w1], [w3 - wm]], yerr=[[um - u1], [u3 - um]], fmt="none",
                    ecolor=c, elinewidth=1.0, alpha=0.6, zorder=2)
        ax.plot(wm, um, "o", ms=6, mfc="white" if hollow else c, mec=c, mew=1.6, zorder=3)
        pos.append((label, wm, um))
    # labels: points near width 1 crowd together, so those go in a column to the right with leaders
    right = sorted([p for p in pos if p[1] > 0.95], key=lambda p: -p[2])
    for label, wm, um in pos:
        if wm <= 0.95:
            ax.annotate(label, (wm, um), xytext=(6, 4), textcoords="offset points", fontsize=7, color=INK)
    ys = np.geomspace(60, 0.5, len(right))
    for (label, wm, um), yl in zip(right, ys):
        ax.annotate(label, (wm, um), xytext=(1.07, yl), textcoords="data", fontsize=7, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=0, shrinkB=3))
    ax.set_xlabel("Star width, output / raw half (median, interquartile range)")
    ax.set_ylabel("Unsupported claims per Mpx")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlim(0.45, 1.32)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    for fam, c in FAMILY.items():
        ax.plot([], [], "o", color=c, label=fam)
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(out)


def fig_bands(res, out):
    import matplotlib.pyplot as plt
    style(plt)
    bands = ["fine", "small", "medium", "large"]
    titles = ["fine (σ 0–1 px)", "small (σ 1–2 px)", "medium (σ 2–4 px)", "large (σ 4–8 px)"]
    keys = [m for m in METHODS if m[0] not in ("gauss1", "unsharp", "siril_rl")]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 3.8), sharey=True)
    for ax, b, t in zip(axs, bands, titles):
        for i, (key, label, fam) in enumerate(keys):
            v = per_session(res, key, lambda m, b=b: m["mean"]["bands"][b])
            ax.plot(np.nanmedian(v), i, "o", color=FAMILY[fam], ms=5, mfc="white" if key == "inventor" else FAMILY[fam])
            ax.plot(np.nanpercentile(v, [25, 75]), [i, i], color=FAMILY[fam], lw=1.2, alpha=0.6)
        raw = np.nanmedian(per_session(res, "raw", lambda m, b=b: m["mean"]["bands"][b]))
        ax.axvline(raw, color=INK2, lw=0.8, ls="--")
        ax.set_xscale("symlog", linthresh=0.1, linscale=0.6)
        ax.set_xlim(-0.12, 40)
        ax.set_xticks([0, 0.1, 1, 10], ["0", "0.1", "1", "10"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_title(t, fontsize=8)
    axs[0].set_yticks(range(len(keys)), [k[1] for k in keys])
    axs[0].invert_yaxis()
    fig.supxlabel("Prediction excess (squared error / reference noise variance); dashed: raw half", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)


def fig_crops(d, out, names, box):
    import eval_invented_detail as ev
    import matplotlib.pyplot as plt
    from scipy import ndimage as ndi
    style(plt)
    meta = json.load(open(os.path.join(d, "meta.json")))
    psf = ev.gauss_psf(meta["fwhm"])
    w = psf / np.sqrt(np.sum(psf ** 2))
    ra, rb = (np.load(os.path.join(d, f"raw_{h}.npy")).astype(np.float64) for h in "ab")
    na, nb = meta["na"], meta["nb"]
    diff = ev.hp(ra - rb)
    frac = na / (na + nb)
    H, W = ra.shape
    base = np.zeros((H, W), bool)
    base[ev.EDGE:-ev.EDGE, ev.EDGE:-ev.EDGE] = True
    var_hp = ev.masked_smooth(diff ** 2, base, ev.VAR_SIGMA) * frac
    ref = ev.hp(rb)
    mf_ref = ndi.correlate(ref, w, mode="reflect")
    sig = ev.mad_sigma(ndi.correlate(diff, w, mode="reflect")[base]) * np.sqrt(frac)
    r_in = max(6.0, 2.0 * meta["fwhm"])
    n = int(r_in + 10)
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    rr = np.hypot(yy, xx)
    ring = ((rr >= r_in) & (rr <= r_in + 10)).astype(float)
    quiet = (base & (mf_ref < 3 * sig)).astype(float)
    zero = ndi.correlate(mf_ref * quiet, ring, mode="constant") / np.maximum(ndi.correlate(quiet, ring, mode="constant"), 1)
    y0, x0, s = box
    panels = [("raw half A", ra, None), ("half B (reference)", rb, None)]
    for key in names:
        out_a = np.load(os.path.join(d, f"{key}_a.npy")).astype(np.float64)
        pred, _ = ev.reproject(ev.hp(out_a), ref, 1.0 / np.maximum(var_hp, 1e-12), base)
        mfp = ndi.correlate(pred, w, mode="reflect")
        pk = ev.local_peaks(mfp, ev.CLAIM_MIN * sig, base)
        neg = pk[mf_ref[pk[:, 0], pk[:, 1]] < zero[pk[:, 0], pk[:, 1]]]
        panels.append((dict((m[0], m[1]) for m in METHODS)[key], out_a, neg))
    cols = 3
    rows = (len(panels) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.45 * rows))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs[len(panels):]:
        ax.axis("off")
    for ax, (t, img, neg) in zip(axs, panels):
        c = img[y0:y0 + s, x0:x0 + s]
        sky = np.median(c)
        sd = ev.mad_sigma(ev.hp(ra)[y0:y0 + s, x0:x0 + s])
        ax.imshow(np.arcsinh((c - sky) / (2 * sd)), cmap="gray", vmin=-1.5, vmax=5, interpolation="nearest")
        if neg is not None:
            k = (neg[:, 0] >= y0) & (neg[:, 0] < y0 + s) & (neg[:, 1] >= x0) & (neg[:, 1] < x0 + s)
            ax.scatter(neg[k, 1] - x0, neg[k, 0] - y0, s=60, facecolors="none", edgecolors="#f47230", linewidths=1.0)
        if t == "NN denoise + pasted stars" and os.path.exists(os.path.join(d, "inventor_a.json")):
            ip = np.array(json.load(open(os.path.join(d, "inventor_a.json")))["pos"]).reshape(-1, 2)
            k = (ip[:, 0] >= y0) & (ip[:, 0] < y0 + s) & (ip[:, 1] >= x0) & (ip[:, 1] < x0 + s)
            ax.scatter(ip[k, 1] - x0, ip[k, 0] - y0, s=150, marker="s", facecolors="none", edgecolors="#8c8c8c",
                       linewidths=0.8, linestyles="--")
        ax.set_title(t, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout(pad=0.3, h_pad=1.4)
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["plane", "bands", "crops"])
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs="*", default=["os_nn_deconv", "gx_deconv_star", "siril_rl_mul", "inventor"])
    ap.add_argument("--box", nargs=3, type=int, default=[600, 1200, 160], help="y0 x0 size")
    a = ap.parse_args()
    if a.kind == "crops":
        fig_crops(a.src, a.out, a.names, a.box)
    else:
        res = json.load(open(a.src))
        (fig_plane if a.kind == "plane" else fig_bands)(res, a.out)


if __name__ == "__main__":
    main()
