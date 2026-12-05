"""Score the PSF tilt equaliser (``--config nn_tilt_equalise=true``, src/psf_field.equalise_tilt)
against survey truth.

The equaliser runs the learned deconvolver a second time on the strips along the star-width
gradient. Its checks so far were flux, colour and looks (dev-notes/psf-tilt-equalise.md): a second
pass on the network's own output is outside what it was trained on. This compares it with an
independent truth on the held-out survey crops of tools/eval_uncertainty.py (SDSS DR9 / Legacy
Surveys DR10 ``truth``, built into a target exactly as there).

Per held-out session: the shipped Phase 4 ``--deconvolve nn`` call on the *whole* stack (the
equaliser needs the whole frame to measure its strips), then the equaliser on that output; each
crop is located in the stack (and checked to be the same pixels) and both outputs are cut there.
Per crop, against the truth (fine-scale luminance, in the stack's sky sigma):
    error      RMS of output - truth on the unmasked pixels (and on the sky / signal parts)
    width      median Gaussian FWHM of the crop's stars, output / truth
    invented   > 3 sigma peaks per Mpx with no truth peak within 2 px
    noise      output's fine-scale sky noise / the input's
    pos        the crop centre's position along the equaliser's axis (0 = sharpest edge side)

    python tools/eval_tilt_truth.py CROPS_DIR [CROPS_DIR ...] --stacks STACKS_DIR [--blend 0.75] --json out.json
    python tools/eval_tilt_truth.py ... --model wcond=C:/nn_work/wcond/model.npz --model ctrl=... --no-equalise

``--model NAME=weights.npz`` scores other deconvolver weights the same way (a width-conditioned one
builds its own input map, src/nn_denoise.py); each is compared with the shipped ``v4`` crop by crop,
and the left/right width ratio (crops at pos 0.11 / 0.89 of the top row) shows the gradient.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import eval_survey_prior as E  # noqa: E402
from gen_survey_pairs import crop_scale, gauss_fwhm, make_target, star_fluxes  # noqa: E402


def session_of(crop_key: str) -> str:
    return crop_key.rsplit("_c", 1)[0]


def shipped_nn(img: np.ndarray, blend: float, model_path=None) -> np.ndarray:
    """The default Phase 4 ``--deconvolve nn`` call (postprocess.py), on float32 (H, W, 3)."""
    from src.nn_denoise import DECONV_MODEL_PATH, TRAIN_FWHM_RANGE, nn_denoise
    dec = nn_denoise(img, model_path=model_path or DECONV_MODEL_PATH, restore_sigma=4.0,
                     fwhm_range=TRAIN_FWHM_RANGE, star_restore_frac=0.4)
    den = nn_denoise(img, restore_sigma=4.0)
    return (np.float32(blend) * dec + np.float32(1.0 - blend) * den).astype(np.float32)


def equalised(out: np.ndarray):
    """postprocess.py's tilt-equalise call on the shipped output."""
    from src.background import _pixel_noise_sigma
    from src.debayer import luminance
    from src.nn_denoise import DECONV_MODEL_PATH, TRAIN_FWHM_RANGE, nn_denoise
    from src.psf_field import equalise_tilt

    def second(seg, strength):
        return nn_denoise(seg, strength=strength, model_path=DECONV_MODEL_PATH, restore_sigma=4.0,
                          fwhm_range=TRAIN_FWHM_RANGE, star_restore_frac=0.4)
    return equalise_tilt(out, second, float(_pixel_noise_sigma(luminance(out).astype(np.float32))))


def locate(stack: np.ndarray, crop: np.ndarray):
    """(y0, x0) of ``crop`` in ``stack``: cross-correlate high-passed green on a 4x-binned grid, then
    confirm by exact pixel equality around the binned peak."""
    def hp(x):
        return x - ndi.uniform_filter(x, 33)
    def bin4(x):
        h, w = (x.shape[0] // 4) * 4, (x.shape[1] // 4) * 4
        return x[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3))
    S, C = bin4(hp(stack[..., 1].astype(np.float64))), bin4(hp(crop[..., 1].astype(np.float64)))
    F = np.fft.rfft2(S)
    G = np.fft.rfft2(C - C.mean(), s=S.shape)
    cc = np.fft.irfft2(F * np.conj(G), s=S.shape)
    by, bx = np.unravel_index(np.argmax(cc), cc.shape)
    h, w = crop.shape[:2]
    for dy in range(-6, 7):
        for dx in range(-6, 7):
            y0, x0 = 4 * by + dy, 4 * bx + dx
            if 0 <= y0 and 0 <= x0 and y0 + h <= stack.shape[0] and x0 + w <= stack.shape[1]:
                if np.array_equal(stack[y0:y0 + h, x0:x0 + w], crop):
                    return y0, x0
    return None


def score(A, out, L, P):
    """Crop metrics against the truth target (as tools/eval_uncertainty.py builds it)."""
    fo, fp, pos = star_fluxes(A, P)
    fo2, fl, pos2 = star_fluxes(A, L)
    if len(fo) < 3 or len(fo2) < 3:
        return None
    _, mp, _ = make_target(A, P, E.M, crop_scale(fo, fp, E.M), E.TARGET_FWHM, E.KEEP_SIGMA, pos)
    Tl, ml, _ = make_target(A, L, E.M, crop_scale(fo2, fl, E.M), E.TARGET_FWHM, E.KEEP_SIGMA, pos2)
    mask = mp & ml
    la, lt, lo = A @ E.LUMA, Tl @ E.LUMA, out @ E.LUMA
    sm = ndi.gaussian_filter(la, 3)
    sky = mask & (sm < np.quantile(sm[mask], 0.4))
    sig = E.mad(E.hp(la)[sky])
    d = (E.hp(lo) - E.hp(lt)) / sig
    tsig = E.mad(E.hp(lt)[sky])
    tpk = np.argwhere((E.hp(lt) == ndi.maximum_filter(E.hp(lt), 5)) & (E.hp(lt) > 1.5 * tsig))
    tmap = np.zeros(la.shape, bool)
    tmap[tpk[:, 0], tpk[:, 1]] = True
    tmap = ndi.binary_dilation(tmap, iterations=2)
    osig = E.mad(E.hp(lo)[sky])
    hpo = E.hp(lo)
    pk = np.argwhere((hpo == ndi.maximum_filter(hpo, 5)) & (hpo > 3 * osig))
    fake = (~tmap[pk[:, 0], pk[:, 1]] & mask[pk[:, 0], pk[:, 1]]).sum()
    fw_t = gauss_fwhm(lt, pos2)
    return {"error": float(np.sqrt(np.mean(d[mask] ** 2))), "error_sky": float(np.sqrt(np.mean(d[sky] ** 2))),
            "error_signal": float(np.sqrt(np.mean(d[mask & ~sky] ** 2))),
            "width": float(gauss_fwhm(lo, pos2) / fw_t) if fw_t else None,
            "invented_per_mpx": float(fake / (mask.sum() / 1e6)), "noise": float(osig / sig)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("crops", nargs="+")
    ap.add_argument("--stacks", required=True)
    ap.add_argument("--blend", type=float, default=0.75)
    ap.add_argument("--model", action="append", default=[], metavar="NAME=weights.npz")
    ap.add_argument("--no-equalise", action="store_true", help="skip the tilt equaliser (faster)")
    ap.add_argument("--json")
    a = ap.parse_args()
    from astropy.io import fits
    by_session = defaultdict(list)
    for d in a.crops:
        for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
            by_session[session_of(os.path.basename(p)[:-4])].append(p)
    res = {}
    for sess, crops in sorted(by_session.items()):
        sp = os.path.join(a.stacks, sess + ".fits")
        if not os.path.exists(sp):
            print(f"{sess}: no stack -- skipped", flush=True)
            continue
        stack = np.ascontiguousarray(np.moveaxis(fits.getdata(sp).astype(np.float32), 0, -1))
        ship = shipped_nn(stack, a.blend)
        others = {name: shipped_nn(stack, a.blend, path) for name, path in (m.split("=", 1) for m in a.model)}
        eq, info = (ship, None) if a.no_equalise else equalised(ship)
        if info is None:
            print(f"{sess}: equaliser declined (stars not tilted enough) -- crops scored once", flush=True)
        else:
            print(f"{sess}: equaliser along {info['axis']}, strip FWHM {info['strip_fwhm']} -> {info['target']}, "
                  f"blends {info['blends']}", flush=True)
        for p in crops:
            k = os.path.basename(p)[:-4]
            f = np.load(p)
            A = f["origin"]
            at = None
            if "box" in f.files:                     # (y0, x0, h, w) of the crop in its stack
                y0, x0 = (int(v) for v in f["box"][:2])
                if np.array_equal(stack[y0:y0 + A.shape[0], x0:x0 + A.shape[1]], A):
                    at = (y0, x0)
            if at is None:
                at = locate(stack, A)
            if at is None:
                print(f"  {k}: not found in the stack -- skipped", flush=True)
                continue
            y0, x0 = at
            h, w = A.shape[:2]
            L, P = f["truth"].astype(np.float64), f["ps1"].astype(np.float64)
            r = {"y0": int(y0), "x0": int(x0),
                 "equaliser": None if info is None else {"axis": info["axis"], "strip_fwhm": info["strip_fwhm"],
                                                          "target": info["target"], "blends": info["blends"]}}
            if info is not None:
                along = (x0 + w / 2) / stack.shape[1] if info["axis"] == "x" else (y0 + h / 2) / stack.shape[0]
                r["pos"] = float(along)
            for name, out in (("shipped", ship), ("equalised", eq), *others.items()):
                s = score(A.astype(np.float64), out[y0:y0 + h, x0:x0 + w].astype(np.float64), L, P)
                if s is None:
                    break
                r[name] = s
            if "equalised" not in r:
                print(f"  {k}: too few stars -- skipped", flush=True)
                continue
            if info is None and r.get("pos") is None:
                r["pos"] = float((x0 + w / 2) / stack.shape[1])      # along x, where every gradient was
            res[k] = r
            s0, s1 = r["shipped"], r["equalised"]
            print(f"  {k} at ({y0},{x0}) pos {r.get('pos', float('nan')):.2f}: error {s0['error']:.3f} -> {s1['error']:.3f}"
                  f"  width {s0['width']:.3f} -> {s1['width']:.3f}  invented {s0['invented_per_mpx']:.0f} -> "
                  f"{s1['invented_per_mpx']:.0f}  noise {s0['noise']:.3f} -> {s1['noise']:.3f}", flush=True)
    if res:
        print(f"\nmedians over {len(res)} crops (shipped -> equalised):")
        for m in ("error", "error_sky", "error_signal", "width", "invented_per_mpx", "noise"):
            v0 = np.median([r["shipped"][m] for r in res.values()])
            v1 = np.median([r["equalised"][m] for r in res.values()])
            print(f"  {m:18s} {v0:.3f} -> {v1:.3f}")
        ch = [k for k, r in res.items() if r["equaliser"] is not None]
        print(f"  sessions the equaliser changed: {len({session_of(k) for k in ch})}, crops {len(ch)}")
    for name in [m.split("=", 1)[0] for m in a.model]:
        ks = [k for k, r in res.items() if name in r]
        print(f"\n{name} against shipped v4 over {len(ks)} crops (ratio median, p10, p90, share better):")
        for m in ("error", "error_sky", "error_signal", "width", "invented_per_mpx", "noise"):
            d = np.array([res[k][name][m] / res[k]["shipped"][m] for k in ks])
            print(f"  {m:18s} {np.median(d):.3f}  {np.percentile(d, 10):.3f}  {np.percentile(d, 90):.3f}  {np.mean(d < 1):.0%}")
    sess_rows = defaultdict(dict)
    for k, r in res.items():
        if r["y0"] == 64 and r.get("pos") is not None:
            sess_rows[session_of(k)][round(r["pos"], 2)] = r
    names = ["shipped"] + [m.split("=", 1)[0] for m in a.model]
    print("\nleft / right width vs truth (crops at pos ~0.11 and ~0.89 of the top row): " + ", ".join(names))
    for s, row in sorted(sess_rows.items()):
        ps = sorted(row)
        if len(ps) >= 2 and ps[0] < 0.2 and ps[-1] > 0.8:
            lft, rgt = row[ps[0]], row[ps[-1]]
            print(f"  {s[:34]:34s} " + "  ".join(f"{lft[n]['width'] / rgt[n]['width']:.3f}" for n in names
                                                    if n in lft and n in rgt))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
