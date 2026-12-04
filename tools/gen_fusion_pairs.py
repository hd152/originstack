"""Training crops for the survey-fusion network (dev-notes/survey-fusion-runbook.md).

For each linear stack (``RAWSTACK``, celestial WCS), crops on a grid across the field, each saved
as ``<out>/<stack>_c<k>.npz`` with

* ``origin``  the stack crop (h, w, 3)
* ``ps1``     PS1 DR1 g, r, i on the crop's grid: fitscut with server-side binning
              (``output_size``: an exact block mean, BIN x BIN -> 1"/px), then an area-like
              resample (``fetch_ps1_truth.reproject_onto``)
* ``truth``   an independent survey's g, r, i on the same grid (SDSS DR9 by default; Legacy DR10
              DECam where SDSS is empty and dec < +32), via CDS hips2fits, SUB x SUB samples
              per pixel averaged
* ``box``, ``center``, ``truth_src``

Crops are skipped when PS1 or the truth covers under 95% of them. Existing crops are kept, so an
interrupted run resumes.

Usage: python tools/gen_fusion_pairs.py STACK.fits [...] --out DIR [--size 512] [--max-crops 6]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import fetch_ps1_truth as F  # noqa: E402

BIN = 4          # PS1 0.25" -> 1"/px
SUB_PS1 = 2      # samples per Origin pixel per axis from the binned PS1 image
SUB_TRUTH = 3
MIN_COVER = 0.95


def crop_wcs(wcs, x0, y0):
    w = wcs.deepcopy()
    w.wcs.crpix = w.wcs.crpix - np.array([x0, y0], float)
    return w


def grid_boxes(H, W, size, n, margin=64):
    ys = np.linspace(margin, H - margin - size, max(1, int(np.sqrt(n))) + 1).astype(int)
    xs = np.linspace(margin, W - margin - size, max(1, int(np.ceil(n / max(1, int(np.sqrt(n)))))) + 1).astype(int)
    boxes = [(int(y), int(x)) for y in ys for x in xs]
    return boxes[:n]


def ps1_band(ra, dec, need, cells, band, sub_wcs, size):
    from astropy.io import fits
    from astropy.wcs import WCS
    acc = np.zeros((size, size))
    cnt = np.zeros((size, size))
    for files in cells:
        url = (f"{F.PS1}/fitscut.cgi?ra={ra}&dec={dec}&size={need}&format=fits&red={files[band]}"
               f"&output_size={need // BIN}")
        with fits.open(io.BytesIO(F._get(url))) as h:
            img, w = np.asarray(h[0].data, np.float32), WCS(h[0].header)
        r = F.reproject_onto(img, w, sub_wcs, (size, size), SUB_PS1)
        ok = np.isfinite(r)
        acc[ok] += r[ok]
        cnt[ok] += 1
    out = np.full((size, size), np.nan, np.float32)
    out[cnt > 0] = (acc[cnt > 0] / cnt[cnt > 0]).astype(np.float32)
    return out


def truth_bands(sub_wcs, size, hips):
    from astropy.io import fits

    from src import net_query
    fw = sub_wcs.deepcopy()
    fw.wcs.crpix = (fw.wcs.crpix - 0.5) * SUB_TRUTH + 0.5
    if fw.wcs.has_cd():
        fw.wcs.cd = fw.wcs.cd / SUB_TRUTH
    else:
        fw.wcs.cdelt = fw.wcs.cdelt / SUB_TRUTH
    hd = fw.to_header()
    js = {k: hd[k] for k in hd if k not in ("COMMENT", "HISTORY")}
    js.update(NAXIS=2, NAXIS1=size * SUB_TRUTH, NAXIS2=size * SUB_TRUTH)
    bands = []
    for b in "gri":
        raw = net_query.hips2fits_wcs(f"{hips}/{b}", json.dumps(js), timeout=600)
        if raw is None:
            return None
        a = np.asarray(fits.getdata(io.BytesIO(raw)), np.float64)
        a = a.reshape(size, SUB_TRUTH, size, SUB_TRUTH).mean((1, 3))
        bands.append(np.where(a == 0, np.nan, a).astype(np.float32))
    return np.stack(bands, -1)


def main():
    from astropy.io import fits
    from astropy.wcs import WCS
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stacks", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--max-crops", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for stack in a.stacks:
        data, hdr = fits.getdata(stack, header=True)
        if not hdr.get("RAWSTACK") or not str(hdr.get("CTYPE1", "")).startswith("RA"):
            print(f"{os.path.basename(stack)}: not a linear stack with a WCS -- skipped", flush=True)
            continue
        d = np.asarray(data, np.float32)
        A = np.moveaxis(d, 0, -1) if d.shape[0] == 3 else d
        wcs = WCS(hdr, naxis=2)
        H, W = A.shape[:2]
        scale = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))) * 3600.0
        stem = os.path.splitext(os.path.basename(stack))[0].replace(" ", "_")
        for k, (y0, x0) in enumerate(grid_boxes(H, W, a.size, a.max_crops)):
            dst = os.path.join(a.out, f"{stem}_c{k}.npz")
            if os.path.exists(dst) or os.path.exists(dst + ".skip"):
                continue
            t = time.time()
            sw = crop_wcs(wcs, x0, y0)
            cy, cx = y0 + a.size / 2, x0 + a.size / 2
            ra, dec = (float(v) for v in wcs.pixel_to_world_values(cx, cy))
            if dec < -29.5:
                open(dst + ".skip", "w").write("south of PS1")
                continue
            need = int(np.ceil(a.size * scale / F.PS1_SCALE * 1.45 / BIN)) * BIN + 16 * BIN
            n = a.size - 1
            corners = [(0, 0), (0, n), (n, 0), (n, n), (n / 2, n / 2)]
            cells = F.skycells_for([tuple(float(v) for v in sw.pixel_to_world_values(x, y)) for y, x in corners])
            try:
                ps1 = np.stack([ps1_band(ra, dec, need, cells, b, sw, a.size) for b in "gri"], -1)
            except Exception as exc:
                print(f"{stem}_c{k}: PS1 failed ({exc})", flush=True)
                continue
            if np.isfinite(ps1).all(-1).mean() < MIN_COVER:
                open(dst + ".skip", "w").write("PS1 coverage")
                continue
            truth, src = None, None
            for hips in ("CDS/P/SDSS9",) + (("CDS/P/DESI-Legacy-Surveys/DR10",) if dec < 32 else ()):
                t2 = truth_bands(sw, a.size, hips)
                if t2 is not None and np.isfinite(t2).all(-1).mean() >= MIN_COVER:
                    truth, src = t2, hips
                    break
            if truth is None:
                open(dst + ".skip", "w").write("no truth survey")
                print(f"{stem}_c{k}: no truth survey covers it", flush=True)
                continue
            np.savez(dst, origin=A[y0:y0 + a.size, x0:x0 + a.size], ps1=ps1, truth=truth,
                     box=np.array([y0, x0, a.size, a.size]), center=np.array([ra, dec]),
                     truth_src=np.array(src), scale=scale)
            print(f"{stem}_c{k}: ra {ra:.3f} dec {dec:+.3f}, {len(cells)} skycell(s), truth {src.split('/')[-1]} "
                  f"({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
