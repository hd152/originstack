"""Figures for the instrument manuscript (paper/instrument).

    python make_figures.py derotation ../data/derotation_census.csv --mark2 ../data/derotation_census_mark2.csv --out derotation.pdf
    python make_figures.py tilt --out tilt.pdf
    python make_figures.py gain GAIN.jsonl --out gain.pdf [--csv ../data/gain_census.csv]

``derotation``: per session, the span of the per-frame header rotation (CROTA1) against the swing
of the parallactic angle over the session, by date (zenith_swing.py on the archive drive; the
CSV keeps firmware, angles and the period only, no session names). A field that turns with the sky lies on the
diagonal, a steady one on the floor.

``tilt``: star FWHM in four columns across the sensor for five held-out stacks
(tools/stack_optics_census.py, 2026-11-02; dev-notes/stack-optics.md, typed in below).

``gain``: the two-point raw gain of every session (tools/measure_camera_profile.py --no-cfa,
JSON lines) against its sky level above the pedestal, with the fit 1/g = 1/g0 + floor/S per ISO.
``--csv`` writes the per-session values used (no session names or paths).
"""
from __future__ import annotations

import argparse
import csv
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})

OLD = "#c0392b"
NEW = "#2f6db3"


def derotation(path, out, mark2=None):
    """Grouped by date, not firmware: 1.3.5330 has sessions on both sides (period 'before' = until 2025-12-06)."""
    rows = list(csv.DictReader(open(path)))
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for period, name, mk, col in (("before", "until 2025 Dec 6", "^", OLD), ("after", "from 2025 Dec 9", "o", NEW)):
        g = [r for r in rows if r["period"] == period]
        ax.scatter([float(r["parallactic_swing_deg"]) for r in g], [float(r["crota1_span_deg"]) for r in g],
                   s=7, marker=mk, lw=0.3, facecolor=col if mk == "o" else "none", edgecolor=col,
                   alpha=0.75, label=f"{name} ({len(g)})")
    if mark2:
        g = list(csv.DictReader(open(mark2)))
        ax.scatter([float(r["parallactic_swing_deg"]) for r in g], [float(r["star_rotation_deg"]) for r in g],
                   s=14, marker="x", lw=0.8, color="k", label=f"Mark II, from stars ({len(g)})")
    lim = 90
    ax.plot([0.1, lim], [0.1, lim], color="k", lw=0.5, ls=":")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("parallactic-angle swing over the session (deg)")
    ax.set_ylabel("field rotation over the session (deg)")
    ax.legend(fontsize=5.5, frameon=False, loc="upper left", title="sessions",
              title_fontsize=5.5, handletextpad=0.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    print("wrote", out)


# dev-notes/stack-optics.md (2026-11-02): cell FWHM (px) by column, left to right
TILT = {
    "Sunflower": [4.02, 3.70, 3.39, 3.17],
    "Omega": [5.11, 4.64, 3.98, 3.30],
    "Orion": [5.64, 5.27, 4.88, 4.06],
    "Pleiades": [5.22, 4.70, 4.09, 3.41],
    "Sculptor": [3.26, 3.05, 2.92, 2.90],
}


def tilt(out):
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = (np.arange(4) + 0.5) / 4
    mk = ["o", "s", "^", "D", "v"]
    for (name, w), m in zip(TILT.items(), mk):
        w = np.array(w)
        ax.plot(x, w / w.mean(), marker=m, ms=3.5, lw=0.8, label=f"{name} (mean {w.mean():.2f} px)")
    ax.axhline(1, color="k", lw=0.4, ls=":")
    ax.set_xlim(0, 1)
    ax.set_xlabel("position along sensor x (fraction of width)")
    ax.set_ylabel("star FWHM / stack mean")
    ax.legend(fontsize=6, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    print("wrote", out)


def _load_gain(path):
    out = []
    for line in open(path):
        d = json.loads(line)
        g = d.get("gain")
        s = d.get("sky_above_pedestal")
        if not g or s is None or not np.all(np.isfinite(g)) or s <= 0:
            continue
        out.append(dict(iso=d.get("iso"), bias_iso=d.get("bias_iso"), g=np.array(g, float), sky=float(s),
                        egain=d.get("egain"), fw=(d.get("firmware") or "").split(" ")[-1],
                        temp=d.get("temp"), exptime=d.get("exptime"), pedestal=d.get("pedestal"),
                        pattern=d.get("pattern")))
    return out


def fit_floor(sky, g):
    """1/g = 1/g0 + floor/S: least squares in (1/S, 1/g). Returns (g0, floor ADU^2)."""
    A = np.c_[np.ones_like(sky), 1.0 / sky]
    (a, b), *_ = np.linalg.lstsq(A, 1.0 / g, rcond=None)
    return 1.0 / a, b


EARLY = "1.2.5227"   # firmware whose files are encoded differently (pedestal, Bayer label, value steps)


def gain(path, out, csv_out=None):
    """Sessions whose bias was taken at the lights' ISO only (the pedestal comes from the bias)."""
    rows = _load_gain(path)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    groups = [
        ("ISO 200, firmware 1.2.5282+", lambda x: x["iso"] == 200 and x["fw"] != EARLY, NEW, "o", True),
        ("ISO 200, firmware 1.2.5227", lambda x: x["iso"] == 200 and x["fw"] == EARLY, "#8e44ad", "s", False),
        ("ISO 500, firmware 1.3.5343+", lambda x: x["iso"] == 500, OLD, "^", False),
    ]
    for name, sel, col, mk, fit in groups:
        r = [x for x in rows if sel(x) and x["bias_iso"] == x["iso"]]
        if len(r) < 3:
            continue
        sky = np.array([x["sky"] for x in r])
        gg = np.array([x["g"][1] for x in r])        # G channel
        rb = np.array([0.5 * (x["g"][0] + x["g"][2]) for x in r])
        # A G gain unrelated to the same session's R and B (two short ISO 500 sessions on the brightest
        # skies) is dropped; firmware 1.2.5227's own G/RB ratio of 0.86 stays well inside this.
        keep = (gg < 0.05) & (np.abs(gg / rb - 1) < 0.5)
        ax.scatter(sky[keep], gg[keep], s=6, color=col, marker=mk, lw=0, alpha=0.75,
                   label=f"{name} ({keep.sum()})")
        med = float(np.median(gg[keep]))
        mad = 1.4826 * float(np.median(np.abs(gg[keep] - med))) / med
        msg = f"{name}: n={keep.sum()} median {med:.5f} robust {100 * mad:.1f}%"
        if fit:
            g0, fl = fit_floor(sky[keep], gg[keep])
            ss = np.geomspace(sky[keep].min() * 0.9, sky[keep].max() * 1.1, 100)
            ax.plot(ss, 1 / (1 / g0 + fl / ss), color=col, lw=0.8)
            msg += f" fit g0 {g0:.5f} floor {fl:.0f}"
        print(msg)
    ax.set_xscale("log")
    ax.set_ylim(0.004, 0.026)
    ax.set_xlabel("sky above pedestal (ADU)")
    ax.set_ylabel("two-point gain, G (e$^-$/ADU)")
    ax.legend(fontsize=5.5, frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    print("wrote", out)
    if csv_out:
        with open(csv_out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["iso", "bias_iso", "firmware", "bayer_label", "pedestal_adu", "sensor_temp_c", "exptime_s",
                        "sky_above_pedestal_adu", "gain_r", "gain_g", "gain_b", "header_egain"])
            for x in sorted(rows, key=lambda x: (x["iso"] or 0, x["fw"], x["sky"])):
                w.writerow([x["iso"], x["bias_iso"], x["fw"], x["pattern"], x["pedestal"], x["temp"], x["exptime"],
                            round(x["sky"], 1), *(f"{v:.6f}" for v in x["g"]), x["egain"]])
        print("wrote", csv_out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("derotation")
    d.add_argument("csv")
    d.add_argument("--out", required=True)
    d.add_argument("--mark2", help="derotation_census_mark2.csv")
    t = sp.add_parser("tilt")
    t.add_argument("--out", required=True)
    g = sp.add_parser("gain")
    g.add_argument("jsonl")
    g.add_argument("--out", required=True)
    g.add_argument("--csv")
    a = ap.parse_args()
    if a.cmd == "derotation":
        derotation(a.csv, a.out, a.mark2)
    elif a.cmd == "tilt":
        tilt(a.out)
    else:
        gain(a.jsonl, a.out, a.csv)


if __name__ == "__main__":
    main()
