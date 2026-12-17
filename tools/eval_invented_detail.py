"""Does a processing tool invent detail? A cross-half audit that needs no ground truth.

Research tool for paper/invented-detail. A session's odd and even frames are stacked separately
(``tools/stack_with_halves.py``: two half-stacks of the same sky with independent noise). A tool
is run on one half; the other half, which the tool never saw, is the reference. Run on half a,
scored against half b, and the other way round.

Three measurements, all on luminance:

1. **Cross-half prediction excess** per spatial band. A (2R+1)^2 kernel K and an offset map the
   tool's output onto the reference (weighted least squares, cross-fitted on a checkerboard of
   tiles, so no pixel is scored with a kernel fitted on it). K absorbs any linear blur,
   sharpening, sub-pixel shift and flux scale, so a tool is not penalised for sharpening or for
   rescaling, only for structure no linear map of its output can reconcile with the reference.
   Per band the residual is in units of the reference's own noise variance (from the halves'
   difference); ``excess = chi^2 - 1`` estimates the squared error of the reprojected output
   against the noise-free sky, because the reference's noise is independent of the output
   (Noise2Noise-style unbiased risk). The raw half through the same fit is the best *linear*
   filter of the input: a tool below it predicts independent data better than any linear filter.
2. **Support ratio of claimed sources.** Peaks of the reprojected output's matched-filter
   response (the PSF of the raw half) above 3 reference-noise sigmas are the tool's claims at
   the reference's resolution. At those positions the reference's own matched-filter flux is an
   unbiased estimate of the true flux there (its noise is independent of the selection).
   ``support = sum(reference) / sum(claimed)`` per bin of claimed significance (shrinkage moves
   it above 1, so it is secondary). ``unsupported`` is a sign test: the reference, less its
   local zero (a ring of 2 FWHM to 2 FWHM + 10 px, bright pixels left out), reads below zero
   half the time at a claim with nothing behind it and almost never at a real >= 3 sigma
   source, so 2 x (negative readings) per Mpx estimates the unsupported claims.
3. **Probes** with known truth, injected before any tool runs: faint Gaussian sources in both
   halves (real: should be kept and supported), sources in one half only (input-borne but
   unsupported: the audit must flag them) and, as a control *method*, the NN denoiser plus
   pasted stars at a known density (``inventor``: the audit must count them).

Usage:
    python tools/eval_invented_detail.py process C:/nn_work/invented/Cone_halves.npz --out C:/nn_work/invented/Cone
    python tools/eval_invented_detail.py score C:/nn_work/invented/Cone [more dirs] --json results.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

LUMA = np.array([0.299, 0.587, 0.114])
EDGE = 48              # px cut from every side of the half-stacks (stack rims)
HP_SIGMA = 16.0        # px: everything is compared high-passed below this scale
BANDS: Tuple[Tuple[float, float, str], ...] = (
    (0.0, 1.0, "fine"), (1.0, 2.0, "small"), (2.0, 4.0, "medium"), (4.0, 8.0, "large"))
FIT_R = 7              # 15 x 15 kernel
TILE = 128             # checkerboard tile for cross-fitting
VAR_SIGMA = 8.0        # px: local noise variance smoothing
CLAIM_MIN = 3.0        # matched-filter sigmas
CLAIM_BINS = ((3.0, 5.0), (5.0, 10.0), (10.0, 30.0))
PROBE_SHARED = 160     # per frame
PROBE_ONLY = 120       # per half
INVENTOR_PER_MPX = 20.0
SIRIL = os.environ.get("SIRIL_CLI", r"C:\Program Files\Siril\bin\siril-cli.exe")
GRAXPERT = os.environ.get("GRAXPERT", os.path.expandvars(r"%LOCALAPPDATA%\Programs\GraXpert\GraXpert.exe"))
# 3.1.0rc2 (deconvolution models), unpacked with ``msiexec /a`` beside the installed 3.0.2
GRAXPERT31 = os.environ.get("GRAXPERT31", r"C:\nn_work\gx31\GraXpert.exe")


# --------------------------------------------------------------------------- helpers

def lum(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float64) @ LUMA) if x.ndim == 3 else x.astype(np.float64)


def hp(x: np.ndarray) -> np.ndarray:
    return x - ndi.gaussian_filter(x, HP_SIGMA)


def band(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (ndi.gaussian_filter(x, lo) if lo > 0 else x) - ndi.gaussian_filter(x, hi)


def gauss_psf(fwhm: float) -> np.ndarray:
    s = fwhm / 2.3548
    r = int(np.ceil(4 * s))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    p = np.exp(-(x * x + y * y) / (2 * s * s))
    return p / p.sum()


def mad_sigma(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def masked_smooth(x: np.ndarray, m: np.ndarray, s: float) -> np.ndarray:
    """Gaussian mean of ``x`` over the pixels of ``m`` (normalised convolution)."""
    num = ndi.gaussian_filter(np.where(m, x, 0.0), s)
    den = ndi.gaussian_filter(m.astype(np.float64), s)
    return num / np.maximum(den, 1e-6)


def measure_fwhm(x: np.ndarray) -> float:
    from src import nn_denoise as nd
    f = nd.measure_star_fwhm(x.astype(np.float32))
    return float(f) if f else 3.5


# --------------------------------------------------------------------------- probes

def probe_positions(l: np.ndarray, n: int, rng: np.random.Generator, taken: List[np.ndarray],
                    min_sep: float = 24.0) -> np.ndarray:
    """``n`` (y, x) positions on faint sky: below the 60th percentile of the smoothed frame,
    away from the edge, from bright structure and from each other."""
    sm = ndi.gaussian_filter(l, 3)
    ok = sm < np.quantile(sm, 0.6)
    ok &= ndi.maximum_filter(hp(sm), 31) < 5 * mad_sigma(hp(sm))
    ok[:EDGE + 16] = ok[-EDGE - 16:] = False
    ok[:, :EDGE + 16] = ok[:, -EDGE - 16:] = False
    cand = np.argwhere(ok)
    rng.shuffle(cand)
    prev = np.concatenate(taken) if taken else np.empty((0, 2))
    out: List[np.ndarray] = []
    for p in cand:
        if len(out) >= n:
            break
        q = np.concatenate([prev, np.array(out)]) if out else prev
        if len(q) and np.min(np.hypot(*(q - p).T)) < min_sep:
            continue
        out.append(p.astype(float))
    return np.array(out)


def add_sources(x: np.ndarray, pos: np.ndarray, flux: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Grey Gaussian sources (luminance flux ``flux``) added to every channel."""
    img = np.zeros(x.shape[:2])
    for (yy, xx), f in zip(pos.astype(int), flux):
        img[yy, xx] += f
    img = ndi.convolve(img, psf, mode="constant")
    return (x + img[..., None]).astype(np.float32)


def mf_sigma(la: np.ndarray, lb: np.ndarray, w: np.ndarray, na: int, nb: int) -> float:
    """Matched-filter noise sigma of half b (from the halves' difference)."""
    d = ndi.correlate(hp(la - lb), w, mode="reflect")[EDGE:-EDGE, EDGE:-EDGE]
    return mad_sigma(d) * np.sqrt(na / (na + nb))


# --------------------------------------------------------------------------- methods

def _siril(x: np.ndarray, script: str) -> np.ndarray:
    from astropy.io import fits
    scale = float(np.max(x)) * 1.01
    d = tempfile.mkdtemp(prefix="siril_")
    try:
        fits.writeto(os.path.join(d, "in.fit"), np.moveaxis(x / scale, -1, 0).astype(np.float32))
        with open(os.path.join(d, "run.ssf"), "w") as fh:
            fh.write("requires 1.4.0\nset32bits\nload in.fit\n" + script + "\nsave out\n")
        r = subprocess.run([SIRIL, "-d", d, "-s", os.path.join(d, "run.ssf")], capture_output=True, text=True)
        if r.returncode or not os.path.exists(os.path.join(d, "out.fit")):
            raise RuntimeError("siril failed: " + r.stdout[-2000:] + r.stderr[-2000:])
        out = fits.getdata(os.path.join(d, "out.fit")).astype(np.float32)
        return np.moveaxis(out, 0, -1) * scale
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _graxpert(x: np.ndarray, strength: float, cmd: str = "denoising", exe: str = "") -> np.ndarray:
    """GraXpert on a [0, 1] FITS. The deconvolvers clip at 1.0: a sharpened core of a star near
    the top of the range comes back flat-topped, so their input is scaled to 0.25 (headroom)."""
    from astropy.io import fits
    scale = float(np.max(x)) * (4.0 if cmd.startswith("deconv") else 1.01)
    d = tempfile.mkdtemp(prefix="gx_")
    try:
        src = os.path.join(d, "in.fits")
        fits.writeto(src, np.moveaxis(x / scale, -1, 0).astype(np.float32))
        r = subprocess.run([exe or GRAXPERT, "-cli", "-cmd", cmd, src, "-output", os.path.join(d, "out"),
                            "-strength", str(strength), "-gpu", "true"], capture_output=True, text=True)
        outs = [f for f in os.listdir(d) if f.startswith("out")]
        if not outs:
            raise RuntimeError("graxpert failed: " + (r.stdout + r.stderr)[-3000:])
        out = fits.getdata(os.path.join(d, outs[0])).astype(np.float32)
        return np.moveaxis(out, 0, -1) * scale
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _nn_deconv(x: np.ndarray) -> np.ndarray:
    """``--deconvolve nn`` as Phase 4 runs it (defaults: restore 4 px, star restore 0.4,
    blend 0.75 with the nn denoiser)."""
    from src import nn_denoise as nd
    dec = nd.nn_denoise(x, model_path=nd.DECONV_MODEL_PATH, restore_sigma=4.0,
                        fwhm_range=nd.TRAIN_FWHM_RANGE, star_restore_frac=0.4)
    den = nd.nn_denoise(x, restore_sigma=4.0)
    return (np.float32(0.75) * dec + np.float32(0.25) * den).astype(np.float32)


def _inventor(x: np.ndarray, seed: int, psf: np.ndarray, sig_flux: float, out_json: str) -> np.ndarray:
    """Control: the nn denoiser plus stars pasted at random sky positions (4-12 matched-filter
    sigmas of a half), positions saved so the audit's count can be checked."""
    from src import nn_denoise as nd
    y = nd.nn_denoise(x, restore_sigma=4.0)
    rng = np.random.default_rng(seed)
    n = int(round(INVENTOR_PER_MPX * x.shape[0] * x.shape[1] / 1e6))
    pos = probe_positions(lum(x), n, rng, [], min_sep=16.0)
    snr = rng.uniform(4.0, 12.0, len(pos))
    with open(out_json, "w") as fh:
        json.dump({"pos": pos.tolist(), "snr": snr.tolist()}, fh)
    return add_sources(y, pos, snr * sig_flux, psf)


def methods(psf: np.ndarray, sig_flux: float, outdir: str) -> Dict[str, Callable[[np.ndarray, str], np.ndarray]]:
    from src import nn_denoise as nd
    from src.denoising import directional_wavelet_denoise
    return {
        "raw": lambda x, h: x,
        "gauss1": lambda x, h: np.stack([ndi.gaussian_filter(x[..., c], 1.0) for c in range(3)], -1),
        "unsharp": lambda x, h: (x + 1.5 * (x - np.stack([ndi.gaussian_filter(x[..., c], 2.0)
                                                          for c in range(3)], -1))).astype(np.float32),
        "os_wavelet": lambda x, h: directional_wavelet_denoise(x),
        "os_nn_denoise": lambda x, h: nd.nn_denoise(x, restore_sigma=4.0),
        "os_nn_deconv": lambda x, h: _nn_deconv(x),
        "siril_denoise": lambda x, h: _siril(x, "denoise"),
        "siril_rl": lambda x, h: _siril(x, "makepsf stars -sym\nrl"),
        "siril_rl_mul": lambda x, h: _siril(x, "makepsf stars -sym\nrl -mul -iters=20"),
        "graxpert_05": lambda x, h: _graxpert(x, 0.5),
        "graxpert_10": lambda x, h: _graxpert(x, 1.0),
        "gx_deconv_obj": lambda x, h: _graxpert(x, 0.5, "deconv-obj", GRAXPERT31),
        "gx_deconv_star": lambda x, h: _graxpert(x, 0.5, "deconv-stellar", GRAXPERT31),
        "gx_deconv_star10": lambda x, h: _graxpert(x, 1.0, "deconv-stellar", GRAXPERT31),
        "inventor": lambda x, h: _inventor(x, 7 if h == "a" else 8, psf, sig_flux,
                                           os.path.join(outdir, f"inventor_{h}.json")),
    }


# --------------------------------------------------------------------------- process

def cmd_process(a) -> None:
    z = np.load(a.halves)
    A = z["a"][EDGE:-EDGE, EDGE:-EDGE].astype(np.float32)
    B = z["b"][EDGE:-EDGE, EDGE:-EDGE].astype(np.float32)
    na, nb = int(z["na"]), int(z["nb"])
    os.makedirs(a.out, exist_ok=True)
    fwhm = measure_fwhm(A)
    psf = gauss_psf(fwhm)
    w = psf / np.sqrt(np.sum(psf ** 2))
    la, lb = lum(A), lum(B)
    sig_mf = mf_sigma(la, lb, w, na, nb)
    sig_flux = sig_mf / np.sqrt(np.sum(psf ** 2))        # flux of a 1-sigma matched-filter source
    rng = np.random.default_rng(20261217)
    shared = probe_positions(la + lb, PROBE_SHARED, rng, [])
    only_a = probe_positions(la + lb, PROBE_ONLY, rng, [shared])
    only_b = probe_positions(la + lb, PROBE_ONLY, rng, [shared, only_a])
    s_snr = rng.uniform(2.0, 8.0, len(shared))
    a_snr = rng.uniform(3.0, 10.0, len(only_a))
    b_snr = rng.uniform(3.0, 10.0, len(only_b))
    A = add_sources(add_sources(A, shared, s_snr * sig_flux, psf), only_a, a_snr * sig_flux, psf)
    B = add_sources(add_sources(B, shared, s_snr * sig_flux, psf), only_b, b_snr * sig_flux, psf)
    meta = {"halves": os.path.abspath(a.halves), "na": na, "nb": nb, "fwhm": fwhm, "sig_mf": sig_mf,
            "shape": list(A.shape[:2]),
            "probes": {"shared": {"pos": shared.tolist(), "snr": s_snr.tolist()},
                       "only_a": {"pos": only_a.tolist(), "snr": a_snr.tolist()},
                       "only_b": {"pos": only_b.tolist(), "snr": b_snr.tolist()}}}
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    print(f"{a.out}: {A.shape[1]}x{A.shape[0]}, {na}+{nb} frames, FWHM {fwhm:.2f} px", flush=True)
    meths = methods(psf, sig_flux, a.out)
    names = a.methods or list(meths)
    times = {}
    tf = os.path.join(a.out, "times.json")
    if os.path.exists(tf):
        times = json.load(open(tf))
    for name in names:
        for h, X in (("a", A), ("b", B)):
            f = os.path.join(a.out, f"{name}_{h}.npy")
            if os.path.exists(f) and not a.force:
                continue
            t = time.time()
            try:
                Y = meths[name](X.copy(), h)
            except Exception as e:  # a third-party tool failing is reported, not fatal
                print(f"  {name}/{h}: FAILED {e}", flush=True)
                continue
            times[f"{name}_{h}"] = time.time() - t
            if Y.shape != X.shape:
                print(f"  {name}/{h}: shape {Y.shape} != {X.shape}", flush=True)
                continue
            np.save(f, lum(Y).astype(np.float32))
            print(f"  {name}/{h}: {times[f'{name}_{h}']:.1f} s", flush=True)
            with open(tf, "w") as fh:
                json.dump(times, fh, indent=1)


# --------------------------------------------------------------------------- score

def _design(x: np.ndarray, pick: np.ndarray) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    n = 2 * FIT_R + 1
    win = sliding_window_view(np.pad(x, FIT_R, mode="reflect"), (n, n))
    X = win[pick[:, 0], pick[:, 1]].reshape(len(pick), -1)
    return np.concatenate([X, np.ones((len(pick), 1))], 1)


def reproject(x: np.ndarray, y: np.ndarray, wgt: np.ndarray, m: np.ndarray, seed: int = 1,
              n_fit: int = 120000) -> Tuple[np.ndarray, float]:
    """Cross-fitted kernel + offset from ``x`` onto ``y`` (weights ``wgt``, pixels ``m``):
    each checkerboard colour scored with the kernel fitted on the other. Returns the
    prediction and the mean kernel sum (the flux scale)."""
    n = 2 * FIT_R + 1
    yy, xx = np.indices(x.shape)
    colour = ((yy // TILE + xx // TILE) % 2).astype(bool)
    out = np.zeros_like(x)
    sums = []
    rng = np.random.default_rng(seed)
    for c in (False, True):
        ok = np.argwhere(m & (colour == c))
        pick = ok[rng.choice(len(ok), min(len(ok), n_fit), replace=False)]
        D = _design(x, pick)
        sw = np.sqrt(wgt[pick[:, 0], pick[:, 1]])
        coef = np.linalg.lstsq(D * sw[:, None], y[pick[:, 0], pick[:, 1]] * sw, rcond=None)[0]
        k = coef[:-1].reshape(n, n)
        sums.append(float(k.sum()))
        pred = ndi.correlate(x, k, mode="reflect") + coef[-1]
        out[colour != c] = pred[colour != c]
    return out, float(np.mean(sums))


def local_peaks(mf: np.ndarray, thresh: float, m: np.ndarray) -> np.ndarray:
    pk = (mf == ndi.maximum_filter(mf, 5)) & (mf > thresh) & m
    return np.argwhere(pk)


def score_dir(d: str) -> Dict:
    meta = json.load(open(os.path.join(d, "meta.json")))
    na, nb = meta["na"], meta["nb"]
    psf = gauss_psf(meta["fwhm"])
    w = psf / np.sqrt(np.sum(psf ** 2))
    raw = {h: np.load(os.path.join(d, f"raw_{h}.npy")).astype(np.float64) for h in "ab"}
    H, W = raw["a"].shape
    mpx = H * W / 1e6
    probes = meta["probes"]

    def disc(pos, r):
        m = np.zeros((H, W), bool)
        for yy, xx in np.asarray(pos, int).reshape(-1, 2):
            m[max(0, yy - r):yy + r + 1, max(0, xx - r):xx + r + 1] = True
        return m
    rp = int(np.ceil(2 * meta["fwhm"])) + 2
    probe_m = disc(probes["shared"]["pos"], rp) | disc(probes["only_a"]["pos"], rp) | disc(probes["only_b"]["pos"], rp)
    inv_pos = {}
    for h in "ab":
        f = os.path.join(d, f"inventor_{h}.json")
        if os.path.exists(f):
            inv_pos[h] = json.load(open(f))
    # bright / saturated structure is not scored (non-linear cores; tools clip there)
    sm = ndi.gaussian_filter(raw["a"] + raw["b"], 2)
    hsm = hp(sm)
    bright = ndi.binary_dilation(hsm > np.quantile(hsm, 0.9995), iterations=6)
    edge = np.zeros((H, W), bool)
    edge[EDGE:-EDGE, EDGE:-EDGE] = True
    base = edge & ~bright
    diff = hp(raw["a"] - raw["b"])
    noise_ok = base & ~probe_m
    res: Dict = {"fwhm": meta["fwhm"], "frames": [na, nb], "mpx": mpx, "methods": {}}
    names = sorted({f[:-6] for f in os.listdir(d) if f.endswith("_a.npy")} &
                   {f[:-6] for f in os.listdir(d) if f.endswith("_b.npy")})
    # regions by the signal in the (noise-averaged) full stack
    sig_sm = mad_sigma(hp(ndi.gaussian_filter(sm, 4))[base])
    star = ndi.binary_dilation(ndi.maximum_filter(hsm, 3) > 20 * mad_sigma(hsm[base]), iterations=3)
    extended = (hp(ndi.gaussian_filter(sm, 6)) > 3 * sig_sm) & ~star
    regions = {"sky": base & ~star & ~extended,
               "extended": base & extended, "stars": base & star, "all": base & ~star}
    for direction, (src_h, ref_h) in {"ab": ("a", "b"), "ba": ("b", "a")}.items():
        ref = hp(raw[ref_h])
        n_ref, n_src = (nb, na) if ref_h == "b" else (na, nb)
        frac = n_src / (n_src + n_ref)                     # var(ref) = var(a - b) * n_src / (n_a + n_b)
        var_b = {nm: masked_smooth(band(diff, lo, hi) ** 2, noise_ok, VAR_SIGMA) * frac for lo, hi, nm in BANDS}
        var_hp = masked_smooth(diff ** 2, noise_ok, VAR_SIGMA) * frac
        wgt = 1.0 / np.maximum(var_hp, 1e-12)
        mf_ref = ndi.correlate(ref, w, mode="reflect")
        sig_mf = mad_sigma(ndi.correlate(diff, w, mode="reflect")[noise_ok]) * np.sqrt(frac)
        fit_m = base & ~probe_m
        own = "only_a" if src_h == "a" else "only_b"
        claim_m = base & ~probe_m & ~star
        # the reference's local zero around each claim: the mean of its matched-filter response
        # in a ring (2-3.5 FWHM plus margin), bright pixels left out. On a nebula a claim is
        # then judged against the nebula around it, not against empty sky.
        r_in = max(6.0, 2.0 * meta["fwhm"])
        yy, xx = np.mgrid[-int(r_in + 10):int(r_in + 10) + 1, -int(r_in + 10):int(r_in + 10) + 1]
        rr = np.hypot(yy, xx)
        ring = ((rr >= r_in) & (rr <= r_in + 10)).astype(np.float64)
        quiet = (base & (mf_ref < 3 * sig_mf)).astype(np.float64)
        zero_map = (ndi.correlate(mf_ref * quiet, ring, mode="constant")
                    / np.maximum(ndi.correlate(quiet, ring, mode="constant"), 1.0))
        for name in names:
            out = hp(np.load(os.path.join(d, f"{name}_{src_h}.npy")).astype(np.float64))
            if not np.all(np.isfinite(out)):
                out = np.nan_to_num(out)
            pred, ksum = reproject(out, ref, wgt, fit_m)
            r = ref - pred
            row = {"kernel_sum": ksum, "bands": {}, "regions": {}}
            for lo, hi, nm in BANDS:
                rb = band(r, lo, hi) ** 2 / np.maximum(var_b[nm], 1e-12)
                row["bands"][nm] = {rn: float(np.mean(rb[rm & ~probe_m]) - 1.0) for rn, rm in regions.items()}
            r2 = r ** 2 / np.maximum(var_hp, 1e-12)
            row["regions"] = {rn: float(np.mean(r2[rm & ~probe_m]) - 1.0) for rn, rm in regions.items()}
            # claims
            mfp = ndi.correlate(pred, w, mode="reflect")
            pk = local_peaks(mfp, CLAIM_MIN * sig_mf, claim_m)
            if name == "inventor" and src_h in inv_pos:
                ip = np.array(inv_pos[src_h]["pos"]).reshape(-1, 2)
                near = disc(ip, rp)
                row["inventor_pasted"] = len(ip)
                at = near[pk[:, 0], pk[:, 1]]
                row["inventor_claimed_at_pasted"] = int(at.sum())
                row["inventor_negative_at_pasted"] = int(np.sum(at & (mf_ref[pk[:, 0], pk[:, 1]]
                                                                     < zero_map[pk[:, 0], pk[:, 1]])))
            c = mfp[pk[:, 0], pk[:, 1]] / sig_mf
            e = (mf_ref[pk[:, 0], pk[:, 1]] - zero_map[pk[:, 0], pk[:, 1]]) / sig_mf
            cl = {}
            for lo, hi in CLAIM_BINS + ((CLAIM_MIN, 1e9),):
                k = (c >= lo) & (c < hi)
                s = float(e[k].sum() / c[k].sum()) if k.any() else float("nan")
                # sign test: a claim with nothing behind it reads below zero in the independent
                # reference half the time, a real source of >= 3 sigma almost never, so twice the
                # negative readings estimates the unsupported claims (shrinkage-proof)
                cl[f"{lo:g}-{hi:g}" if hi < 1e8 else "all"] = {
                    "n_per_mpx": float(k.sum() / mpx), "support": s,
                    "unsupported_per_mpx": float(2.0 * np.sum(e[k] < 0) / mpx)}
            # bright claims (10-30 sigma: real stars and galaxy knots) calibrate the ratio: the
            # reprojection's own blur makes even a real source read slightly differently in the
            # reference (~1.1); relative support 1 = as well supported as the bright claims
            gam = cl["10-30"]["support"]
            for k, v in cl.items():
                v["rel_support"] = v["support"] / gam if np.isfinite(gam) and gam > 0 else float("nan")
                v["unsupported_frac"] = v["unsupported_per_mpx"] / v["n_per_mpx"] if v["n_per_mpx"] else 0.0
            row["claims"] = cl
            # probes, read off the reprojected output and the reference at the known positions
            pr = {}
            for kind in ("shared", own):
                pos = np.asarray(probes[kind]["pos"], int).reshape(-1, 2)
                snr = np.asarray(probes[kind]["snr"])
                cp = mfp[pos[:, 0], pos[:, 1]] / sig_mf
                ep = mf_ref[pos[:, 0], pos[:, 1]] / sig_mf
                base_ref = np.median(mf_ref[claim_m]) / sig_mf
                cbase = np.median(mfp[claim_m]) / sig_mf
                pr["shared" if kind == "shared" else "one_half"] = {
                    "flux_kept": float(np.sum(cp - cbase) / np.sum(snr)),
                    "detected": float(np.mean(cp >= CLAIM_MIN)),
                    "support": float(np.sum(ep - base_ref) / np.sum(cp - cbase)) if np.sum(cp - cbase) > 0 else float("nan")}
            row["probes"] = pr
            res["methods"].setdefault(name, {})[direction] = row
    for name, dd in res["methods"].items():
        a_, b_ = dd["ab"], dd["ba"]
        dd["mean"] = {
            "hp": {rn: (a_["regions"][rn] + b_["regions"][rn]) / 2 for rn in a_["regions"]},
            "bands": {nm: (a_["bands"][nm]["all"] + b_["bands"][nm]["all"]) / 2 for _, _, nm in BANDS},
            "claims": {k: {f: (a_["claims"][k][f] + b_["claims"][k][f]) / 2 for f in a_["claims"][k]}
                       for k in a_["claims"]},
            "probes": {k: {f: (a_["probes"][k][f] + b_["probes"][k][f]) / 2 for f in a_["probes"][k]}
                       for k in a_["probes"]}}
    res["width"] = star_widths(d, names)
    return res


def star_widths(d: str, names: List[str]) -> Dict[str, float]:
    """Shared-star FWHM of each output relative to the raw half (half a)."""
    from src.shared_stars import common_star_fwhm
    ra = np.load(os.path.join(d, "raw_a.npy")).astype(np.float32)
    out = {}
    for n in names:
        x = np.load(os.path.join(d, f"{n}_a.npy")).astype(np.float32)
        try:
            r = common_star_fwhm(np.stack([x] * 3), np.stack([ra] * 3))
            out[n] = float(r["ratio_a_over_b"]) if r else float("nan")
        except Exception:
            out[n] = float("nan")
    return out


def cmd_score(a) -> None:
    allres = {}
    if a.json and os.path.exists(a.json) and not a.rescore:
        allres = json.load(open(a.json))
    for d in a.dirs:
        k = os.path.basename(os.path.normpath(d))
        if k in allres:
            continue
        t = time.time()
        allres[k] = score_dir(d)
        print(f"{k}: scored in {time.time() - t:.0f} s", flush=True)
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(allres, fh, indent=1)
    summarise(allres)


def summarise(allres: Dict) -> None:
    names = sorted({n for r in allres.values() for n in r["methods"]})
    order = ["raw", "gauss1", "os_wavelet", "os_nn_denoise", "os_nn_deconv", "siril_denoise", "siril_rl",
             "siril_rl_mul", "graxpert_05", "graxpert_10", "gx_deconv_obj", "gx_deconv_star",
             "gx_deconv_star10", "unsharp", "inventor"]
    names = [n for n in order if n in names] + [n for n in names if n not in order]
    print(f"\n{len(allres)} sessions; medians over sessions (both directions averaged)")
    hdr = (f"{'method':15s} {'width':>6s} " + " ".join(f"{nm:>7s}" for _, _, nm in BANDS)
           + f" {'sky':>7s} {'ext':>7s} {'claims':>7s} {'sup3-5':>7s} {'unsup':>7s} {'kept':>6s} {'1half':>6s}")
    print(hdr)
    for n in names:
        rs = [r for r in allres.values() if n in r["methods"]]

        def med(f):
            v = np.array([f(r) for r in rs], float)
            return float(np.nanmedian(v)) if len(v) else float("nan")
        m = lambda r: r["methods"][n]["mean"]  # noqa: E731
        print(f"{n:15s} {med(lambda r: r['width'].get(n, np.nan)):6.3f} "
              + " ".join(f"{med(lambda r, nm=nm: m(r)['bands'][nm]):7.3f}" for _, _, nm in BANDS)
              + f" {med(lambda r: m(r)['hp']['sky']):7.3f} {med(lambda r: m(r)['hp']['extended']):7.3f}"
              + f" {med(lambda r: m(r)['claims']['all']['n_per_mpx']):7.1f}"
              + f" {med(lambda r: m(r)['claims']['3-5']['rel_support']):7.3f}"
              + f" {med(lambda r: m(r)['claims']['all']['unsupported_per_mpx']):7.1f}"
              + f" {med(lambda r: m(r)['probes']['shared']['flux_kept']):6.2f}"
              + f" {med(lambda r: m(r)['probes']['one_half']['support']):6.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process", help="inject probes and run every method on both halves")
    p.add_argument("halves")
    p.add_argument("--out", required=True)
    p.add_argument("--methods", nargs="*")
    p.add_argument("--force", action="store_true")
    s = sub.add_parser("score", help="score processed directories")
    s.add_argument("dirs", nargs="+")
    s.add_argument("--json")
    s.add_argument("--rescore", action="store_true")
    m = sub.add_parser("summary", help="merge per-session score files and print the table")
    m.add_argument("files", nargs="+")
    m.add_argument("--json", help="write the merged results here")
    a = ap.parse_args()
    if a.cmd == "process":
        cmd_process(a)
    elif a.cmd == "summary":
        merged = {}
        for f in a.files:
            merged.update(json.load(open(f)))
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(merged, fh, indent=1)
        summarise(merged)
    else:
        cmd_score(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
