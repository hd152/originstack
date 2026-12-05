"""What the noise of a real Origin stack looks like, measured from odd/even half-stacks.

Research tool for the "physical noise model" roadmap item: before generating training pairs
from a sensor noise model, find out where real stack noise departs from the simple model the
earlier synthetic pairs used (empty-sky noise patches scaled by sqrt(1 + signal / sky)).

``stack``: runs the normal stacker on a session, in this process, and while the aligned frames
still exist writes odd/even half-stacks on the stack's own grid, three ways:
    pc_a / pc_b      proper coadd of each half (what the networks see at run time)
    clip_a / clip_b  sigma-clipped mean (what the denoiser / deconvolver pairs were made of)
    mean_a / mean_b  plain mean
plus ``pc_full`` (the real stack) and ``meta.json``. The run then exits; Phase 4 is not needed.

``analyze``: noise = (a - b) / 2 (one half-stack's noise / sqrt 2 = the full stack's noise
for equal halves). Reports, per kind and channel:
    * variance against signal (binned on the smoothed full stack) vs the sqrt(1 + S/B) model
    * spatial autocorrelation (lag 1-3, x / y / diagonal), and on bright pixels
    * cross-channel correlation of the noise
    * kurtosis and tail fraction (> 5 sigma) on the sky
    * noise variance across the field (corners vs centre)
    * fixed pattern: row / column structure in the full stack that the difference does not
      have (a pattern common to every frame cancels in a - b)

Usage:
    python tools/measure_stack_noise.py stack SESSION_DIR --out C:/nn_work/noise
    python tools/measure_stack_noise.py analyze C:/nn_work/noise/<name> [...] --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


class SubsetStack:
    """Frames ``idx`` of an aligned stack (np array, memmap or HalfFloatStack), read one at a
    time as private float32 copies -- what ``proper_coadd`` needs from its input."""

    decodes = True

    def __init__(self, base, idx):
        self.base = base
        self.idx = np.asarray(idx, int)
        self.shape = (len(self.idx),) + tuple(base.shape[1:])
        self.ndim = 4
        self.dtype = np.dtype(np.float32)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            j, rest = key[0], key[1:]
        else:
            j, rest = key, ()
        if not isinstance(j, (int, np.integer)):
            raise TypeError("SubsetStack supports integer frame indices only")
        k = int(self.idx[j])
        part = self.base[(k,) + rest] if rest else self.base[k]
        return np.array(part, dtype=np.float32)

    def lazy_frame(self, j):
        lazy = getattr(self.base, 'lazy_frame', None)
        return lazy(int(self.idx[j])) if lazy is not None else self[j]


# ── stack ──────────────────────────────────────────────────────────────────────────────

def clipped_mean(frames, idx, sigma=3.0, iters=3, band_rows=256):
    """MAD sigma-clipped mean of frames ``idx`` (the stacker's combine, as the training pairs
    used it), per row band; reads ``frames[j, rows]`` so a HalfFloatStack works too."""
    from src.stacking import sigma_clip_combine
    _, h, w, c = frames.shape
    out = np.empty((h, w, c), np.float32)
    for y0 in range(0, h, band_rows):
        band = np.stack([np.asarray(frames[int(j), y0:y0 + band_rows], np.float32) for j in idx])
        out[y0:y0 + band.shape[1]] = sigma_clip_combine(band, sigma=sigma, max_iters=iters)
    return out


def _worker(session: str, out_dir: str) -> None:
    import src.noise_validation as nv
    import src.proper_coadd as pcm

    real_pc = pcm.proper_coadd
    real_half = nv.half_means
    seen = {}

    def pc_hook(aligned, reference, fwhm=5.0, **kw):
        out = real_pc(aligned, reference, fwhm=fwhm, **kw)
        seen.update(reference=np.array(reference, np.float32), fwhm=fwhm, full=out)
        return out

    def half_hook(frames):
        os.makedirs(out_dir, exist_ok=True)
        t = time.time()
        n = frames.shape[0]
        a, b, na, nb = real_half(frames)
        np.save(os.path.join(out_dir, "mean_a.npy"), a)
        np.save(os.path.join(out_dir, "mean_b.npy"), b)
        ia, ib = np.arange(0, n, 2), np.arange(1, n, 2)
        np.save(os.path.join(out_dir, "clip_a.npy"), clipped_mean(frames, ia))
        np.save(os.path.join(out_dir, "clip_b.npy"), clipped_mean(frames, ib))
        meta = {"session": session, "frames": int(n), "shape": list(frames.shape[1:])}
        if seen.get('full') is not None:
            np.save(os.path.join(out_dir, "pc_full.npy"), seen['full'])
            for name, idx in (("pc_a", ia), ("pc_b", ib)):
                r = real_pc(SubsetStack(frames, idx), seen['reference'], fwhm=seen['fwhm'], verbose=False)
                if r is None:
                    raise SystemExit(f"[noise] proper coadd of {name} failed")
                np.save(os.path.join(out_dir, name + ".npy"), r)
            meta["fwhm"] = float(seen['fwhm'])
        else:
            print("[noise] proper coadd did not run; pc_* not written", flush=True)
        with open(os.path.join(out_dir, "meta.json"), "w") as fh:
            json.dump(meta, fh)
        print(f"[noise] {n} frames, halves written in {time.time() - t:.0f} s", flush=True)
        raise SystemExit(0)      # BaseException: the stacker's fail-soft except does not swallow it

    pcm.proper_coadd = pc_hook
    nv.half_means = half_hook
    tmp = os.path.join(out_dir, "_stack.fits")
    sys.argv = ["originstack", "-d", session, "-o", tmp, "--noise-validate", "--offline"]
    from src.cli import main
    main()


def _name(session: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.basename(os.path.normpath(session)))


def cmd_stack(args) -> None:
    for i, s in enumerate(args.sessions, 1):
        dst = os.path.join(args.out, _name(s))
        if os.path.exists(os.path.join(dst, "meta.json")):
            print(f"[{i}/{len(args.sessions)}] {_name(s)}: done already")
            continue
        os.makedirs(dst, exist_ok=True)
        t = time.time()
        with open(os.path.join(dst, "_run.log"), "w", encoding="utf-8", errors="replace") as log:
            subprocess.run([sys.executable, os.path.abspath(__file__), "_worker", s, dst],
                           stdout=log, stderr=subprocess.STDOUT)
        ok = os.path.exists(os.path.join(dst, "meta.json"))
        print(f"[{i}/{len(args.sessions)}] {_name(s)}: {'ok' if ok else 'FAILED'} ({time.time() - t:.0f} s)",
              flush=True)
        for f in os.listdir(dst):
            if f.startswith("_stack"):
                p = os.path.join(dst, f)
                shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)


# ── analyze ────────────────────────────────────────────────────────────────────────────

def _valid_box(*imgs, margin=64):
    """Rows/cols where every image is finite and non-zero (the common crop), less a margin."""
    ok = np.ones(imgs[0].shape[:2], bool)
    for im in imgs:
        ok &= np.all(np.isfinite(im), axis=2) & np.any(im != 0, axis=2)
    rows, cols = np.flatnonzero(ok.mean(axis=1) > 0.99), np.flatnonzero(ok.mean(axis=0) > 0.99)
    return slice(rows[0] + margin, rows[-1] - margin), slice(cols[0] + margin, cols[-1] - margin)


def _mad(x):
    x = x[np.isfinite(x)]
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def _sky_mask(full, k=1.0):
    """Sky pixels: smoothed luminance within ``k`` sigma of its sky level, away from sources."""
    from scipy import ndimage
    lum = full @ _LUMA
    sm = ndimage.uniform_filter(lum, 5)
    lo = ndimage.uniform_filter(lum, 129)            # local background
    resid = sm - lo
    s = _mad(resid)
    src = ndimage.binary_dilation(resid > 3 * s, iterations=6)
    return (np.abs(resid) < k * s) & ~src


def _autocorr(d, mask, lags=((0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (0, 3), (3, 0))):
    """Correlation of d with itself shifted by (dy, dx), over pixels where both ends are in mask."""
    out = {}
    v = d - np.median(d[mask])
    for dy, dx in lags:
        a = v[:v.shape[0] - dy, :v.shape[1] - dx]
        b = v[dy:, dx:]
        m = mask[:v.shape[0] - dy, :v.shape[1] - dx] & mask[dy:, dx:]
        a, b = a[m], b[m]
        out[f"{dy},{dx}"] = float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return out


def _kurt(x):
    x = x - np.mean(x)
    return float(np.mean(x ** 4) / np.mean(x ** 2) ** 2 - 3.0)


def analyze_one(path: str, kinds=("pc", "clip", "mean"), nbins=14) -> dict:
    from scipy import ndimage
    full = np.load(os.path.join(path, "pc_full.npy")) if os.path.exists(os.path.join(path, "pc_full.npy")) \
        else 0.5 * (np.load(os.path.join(path, "mean_a.npy")) + np.load(os.path.join(path, "mean_b.npy")))
    meta = json.load(open(os.path.join(path, "meta.json")))
    res = {"session": os.path.basename(os.path.normpath(path)), "frames": meta.get("frames")}
    pairs = {k: (np.load(os.path.join(path, f"{k}_a.npy")), np.load(os.path.join(path, f"{k}_b.npy")))
             for k in kinds if os.path.exists(os.path.join(path, f"{k}_a.npy"))}
    ry, rx = _valid_box(full, *[p for ab in pairs.values() for p in ab])
    full = full[ry, rx]
    sky = _sky_mask(full)
    res["sky_fraction"] = float(sky.mean())
    smooth = np.stack([ndimage.uniform_filter(full[..., c], 7) for c in range(3)], axis=2)
    wide = np.stack([ndimage.uniform_filter(full[..., c], 31) for c in range(3)], axis=2)
    skyl = np.array([np.median(full[..., c][sky]) for c in range(3)])
    # compactness: how much of the local signal above sky is concentrated within ~7 px
    compact = (smooth - wide) / np.maximum(smooth - skyl, 1e-6 + 0.05 * skyl)
    H, W = sky.shape

    # fixed pattern: row/column means of (full - its smooth background) on sky, vs the same
    # from the difference (noise only); a pattern common to every frame shows in the first only
    def _rowcol_power(img2d, m):
        bg = ndimage.uniform_filter(img2d, 65)
        r = np.where(m, img2d - bg, np.nan)
        rows = np.nanmedian(r, axis=1)
        cols = np.nanmedian(r, axis=0)
        return float(np.nanstd(rows)), float(np.nanstd(cols))

    for kind, (a, b) in pairs.items():
        a, b = a[ry, rx].astype(np.float64), b[ry, rx].astype(np.float64)
        d = 0.5 * (a - b)
        kr = {"channels": []}
        for c in range(3):
            dc = d[..., c]
            sig_sky = _mad(dc[sky])
            B = float(np.median(full[..., c][sky]))           # sky level (calibrated ADU)
            # variance vs signal above sky: bins on the smoothed full stack
            s_above = smooth[..., c] - B
            edges = np.concatenate([[-np.inf], B * np.array([0.05, 0.15, 0.4, 1, 2.5, 6, 15, 40, 100]), [np.inf]])
            vs = []
            pts = {"ext": [], "cmp": []}
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (s_above >= lo) & (s_above < hi)
                if lo == -np.inf:
                    m &= sky
                if m.sum() < 400:
                    continue
                meas = _mad(dc[m])
                sa = float(np.median(s_above[m]))
                model = sig_sky * np.sqrt(max(1.0 + sa / B, 0.0)) if B > 0 else np.nan
                row = {"signal_over_sky": sa / B if B > 0 else None, "n": int(m.sum()),
                       "sigma": meas, "model": model, "ratio": meas / model if model else None}
                # extended (smooth) vs compact (star-like) signal at this level
                for cls, cm in (("ext", compact[..., c] < 0.25), ("cmp", compact[..., c] > 0.6)):
                    mm = m & cm
                    if lo != -np.inf and mm.sum() >= 400:
                        row[cls] = {"n": int(mm.sum()), "ratio": _mad(dc[mm]) / model}
                        pts[cls].append((sa, _mad(dc[mm])))
                vs.append(row)
            # sigma^2 = sky^2 (1 + S/B) + (eps S)^2: eps is the part that grows with the signal
            # itself (seeing / registration / transparency differences between the halves)
            eps = {}
            for cls, pp in pts.items():
                if len(pp) >= 2:
                    S = np.array([p[0] for p in pp]); s = np.array([p[1] for p in pp])
                    extra = np.maximum(s ** 2 - sig_sky ** 2 * (1 + S / B), 0.0)
                    eps[cls] = float(np.sqrt(np.sum(extra * S ** 2) / np.sum(S ** 4)))
            # spatial variance across the field: 3x3 grid of sky noise relative to the centre
            grid = []
            for gy in range(3):
                for gx in range(3):
                    sl = (slice(gy * H // 3, (gy + 1) * H // 3), slice(gx * W // 3, (gx + 1) * W // 3))
                    m = sky[sl]
                    grid.append(_mad(dc[sl][m]) if m.sum() > 1000 else None)
            centre = grid[4]
            x = dc[sky] / sig_sky
            bright = s_above > 2 * B
            kr["channels"].append({
                "sky_level": B, "sky_sigma": sig_sky,
                "var_vs_signal": vs, "eps": eps,
                "autocorr_sky": _autocorr(dc, sky),
                "autocorr_bright": _autocorr(dc, bright) if bright.sum() > 2000 else None,
                "kurtosis_sky_clip8": _kurt(x[np.abs(x) < 8]),
                "tail_gt5": float(np.mean(np.abs(x) > 5)), "tail_gauss_gt5": 5.7e-7,
                "field_grid_rel": [g / centre if (g and centre) else None for g in grid],
                "rowcol_noise": _rowcol_power(dc, sky),
            })
        # cross-channel correlation of the noise on the sky
        dd = d[sky] - np.median(d[sky], axis=0)
        cc = np.corrcoef(dd.T)
        kr["cross_channel"] = {"RG": float(cc[0, 1]), "RB": float(cc[0, 2]), "GB": float(cc[1, 2])}
        # spectrum shape: radially averaged power of the luminance noise, normalised (white = 1)
        dl = d @ _LUMA
        dl = np.where(sky, dl - np.median(dl[sky]), 0.0)
        tile = dl[:min(H, 1024), :min(W, 1024)]
        mt = sky[:tile.shape[0], :tile.shape[1]]
        P = np.abs(np.fft.rfft2(tile)) ** 2 / max(mt.sum(), 1)
        fy = np.fft.fftfreq(tile.shape[0])[:, None]
        fx = np.fft.rfftfreq(tile.shape[1])[None, :]
        fr = np.hypot(fy, fx)
        prof = []
        for lo, hi in zip(np.arange(0, 0.7, 0.05), np.arange(0.05, 0.75, 0.05)):
            m = (fr >= lo) & (fr < hi)
            if m.any():
                prof.append([round(float(lo + 0.025), 3), float(P[m].mean())])
        tot = np.mean([p for _, p in prof])
        kr["power_profile"] = [[f, p / tot] for f, p in prof]
        # x vs y power along the axes (anisotropy, e.g. row-wise interpolation or banding)
        ax_x = float(P[0:2, 1:].mean()); ax_y = float(P[1:, 0:2].mean())
        kr["axis_power_x_over_y"] = ax_x / ax_y if ax_y else None
        res[kind] = kr

    # fixed pattern in the stack itself vs the pc difference
    fp = []
    for c in range(3):
        fr_, fc_ = _rowcol_power(full[..., c].astype(np.float64), sky)
        fp.append({"stack_rows": fr_, "stack_cols": fc_})
    res["fixed_pattern"] = fp
    return res


def _fmt(res: dict) -> str:
    L = [f"== {res['session']} ({res['frames']} frames, sky {res['sky_fraction']:.0%} of the crop)"]
    for kind in ("pc", "clip", "mean"):
        if kind not in res:
            continue
        kr = res[kind]
        L.append(f"  [{kind}] cross-channel noise corr RG {kr['cross_channel']['RG']:.2f} "
                 f"RB {kr['cross_channel']['RB']:.2f} GB {kr['cross_channel']['GB']:.2f}; "
                 f"x/y axis power {kr['axis_power_x_over_y']:.2f}")
        for c, ch in zip("RGB", kr["channels"]):
            ac = ch["autocorr_sky"]
            acb = ch["autocorr_bright"]
            L.append(f"    {c}: sky {ch['sky_level']:.0f} sigma {ch['sky_sigma']:.2f}  lag1 x {ac['0,1']:.2f} "
                     f"y {ac['1,0']:.2f} diag {ac['1,1']:.2f} lag2 {ac['0,2']:.2f}/{ac['2,0']:.2f} "
                     f"lag3 {ac['0,3']:.2f}/{ac['3,0']:.2f}"
                     + (f"  bright lag1 {acb['0,1']:.2f}/{acb['1,0']:.2f}" if acb else "")
                     + f"  kurt {ch['kurtosis_sky_clip8']:+.2f} tail>5 {ch['tail_gt5']:.1e}")
            L.append("       sigma/model by S/B: " + "  ".join(
                f"{v['signal_over_sky']:.2g}:{v['ratio']:.2f}"
                + (f"(e{v['ext']['ratio']:.2f}" if 'ext' in v else "(e--")
                + (f",c{v['cmp']['ratio']:.2f})" if 'cmp' in v else ",c--)")
                for v in ch["var_vs_signal"] if v["ratio"])
                + "   eps ext {} cmp {}".format(*(f"{ch['eps'][k]:.3f}" if k in ch['eps'] else "--"
                                                  for k in ("ext", "cmp"))))
            g = ch["field_grid_rel"]
            L.append("       field grid (sky sigma / centre): " + " ".join(f"{x:.2f}" if x else "--" for x in g)
                     + f"  row/col noise {ch['rowcol_noise'][0]:.3f}/{ch['rowcol_noise'][1]:.3f}")
        L.append("    power profile (white=1): " + " ".join(f"{p:.2f}" for _, p in kr["power_profile"]))
    for c, fp in zip("RGB", res["fixed_pattern"]):
        pc = res.get("pc", {}).get("channels", [{}] * 3)[ "RGB".index(c)].get("rowcol_noise", (np.nan, np.nan))
        L.append(f"  fixed pattern {c}: stack rows/cols {fp['stack_rows']:.3f}/{fp['stack_cols']:.3f} "
                 f"vs noise-only {pc[0]:.3f}/{pc[1]:.3f}")
    return "\n".join(L)


def cmd_analyze(args) -> None:
    out = []
    for p in args.paths:
        r = analyze_one(p)
        print(_fmt(r), flush=True)
        out.append(r)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)


def main() -> None:
    if len(sys.argv) >= 4 and sys.argv[1] == "_worker":
        _worker(sys.argv[2], sys.argv[3])
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stack")
    s.add_argument("sessions", nargs="+")
    s.add_argument("--out", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("paths", nargs="+")
    a.add_argument("--json")
    args = ap.parse_args()
    {"stack": cmd_stack, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
