"""Does interstellar reddening bias the solar white point of ``fit_channel_scales_solar``?

Research tool (2026-12). For each linear stack (``RAWSTACK``, with a WCS), the colour
calibration already applied (``COLCAL_R/G/B``) is divided out, Gaia stars are matched and
measured exactly as the solar fit does, and each matched star's GSP-Phot reddening
``ebpminrp_gspphot`` is fetched by source_id. Three estimates of the instrumental colour of
an unreddened solar-colour star are compared:

* ``solar``  -- the shipped fit: Theil-Sen of instrumental colour against observed BP-RP,
  read at BP-RP = 0.82. A reddened field puts hotter, dust-reddened stars at 0.82.
* ``lowext`` -- the same fit on stars with E(BP-RP) < 0.10 only (unbiased, fewer stars).
* ``twodir`` -- a robust plane ci = a + b (BP-RP - E) + c E, read at (0.82, E = 0): the
  temperature and reddening directions fitted separately.

Usage: python tools/eval_colour_reddening.py STACK.fits [...] [--csv out.csv]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import net_query  # noqa: E402
from src.merge import load_merge_stack  # noqa: E402
from src.photometry import match_gaia_field  # noqa: E402
from src.photometry_core import aperture_photometry_batch  # noqa: E402

SOLAR = 0.82
LOW_EXT = 0.10


def gspphot(source_ids):
    """E(BP-RP), A0 and Teff from GSP-Phot for these source_ids (NaN when absent)."""
    out = {}
    ids = [int(s) for s in source_ids]
    for i in range(0, len(ids), 400):
        chunk = ",".join(str(s) for s in ids[i:i + 400])
        t = net_query.tap_query(
            net_query._GAIA_TAP,
            "SELECT source_id, ebpminrp_gspphot, azero_gspphot, teff_gspphot "
            f"FROM gaiadr3.gaia_source WHERE source_id IN ({chunk})", timeout=120)
        if t is None:
            raise RuntimeError("Gaia TAP query failed")
        for row in t:
            out[int(row["source_id"])] = (float(row["ebpminrp_gspphot"]),
                                          float(row["azero_gspphot"]), float(row["teff_gspphot"]))
    nan = (np.nan, np.nan, np.nan)
    return np.array([out.get(int(s), nan) for s in source_ids])


def theil_at(ci, x, at=SOLAR):
    from scipy import stats
    s, i = stats.theilslopes(ci, x)[:2]
    return i + s * at, s


def robust_plane(ci, x0, e, iters=10):
    """ci = a + b x0 + c e by iteratively reweighted least squares (Tukey biweight)."""
    A = np.c_[np.ones_like(x0), x0, e]
    w = np.ones_like(ci)
    for _ in range(iters):
        coef = np.linalg.lstsq(A * w[:, None], ci * w, rcond=None)[0]
        r = ci - A @ coef
        s = 1.4826 * np.median(np.abs(r)) + 1e-9
        u = r / (4.685 * s)
        w = np.where(np.abs(u) < 1, (1 - u**2) ** 2, 0.0)
    return coef


def measure(path, verbose=False):
    img, _meta = load_merge_stack(path)
    from astropy.io import fits
    hdr = fits.getheader(path)
    if hdr.get("COLCAL"):
        img /= np.array([hdr["COLCAL_R"], hdr["COLCAL_G"], hdr["COLCAL_B"]], np.float32)
    gm = match_gaia_field(img, hdr, verbose=verbose)
    if gm is None:
        return None
    # star selection as fit_channel_scales_solar
    lum = img.mean(axis=2, dtype=np.float64)
    sat = 0.6 * float(np.percentile(lum, 99.99))
    xs, ys = gm.x, gm.y
    d2 = (xs[:, None] - xs[None, :]) ** 2 + (ys[:, None] - ys[None, :]) ** 2
    np.fill_diagonal(d2, np.inf)
    bp_rp = gm.bp - gm.rp
    ok = (np.isfinite(bp_rp) & (bp_rp > -0.3) & (bp_rp < 2.5)
          & (d2.min(axis=1) > (2.0 * gm.r_out) ** 2) & (gm.det_peak < sat))
    if ok.sum() < 15:
        return None
    flux, _sky, sky_sigma, _peak, area = aperture_photometry_batch(
        np.ascontiguousarray(img), xs[ok], ys[ok], float(gm.ap_radius), float(gm.r_in), float(gm.r_out))
    snr = flux / np.maximum(sky_sigma * np.sqrt(area)[:, None], 1e-12)
    good = np.all(np.isfinite(flux) & (flux > 0) & (snr > 20.0), axis=1)
    f = flux[good]
    c = bp_rp[ok][good]
    ci_br = -2.5 * np.log10(f[:, 2] / f[:, 0])
    ci_gr = -2.5 * np.log10(f[:, 1] / f[:, 0])
    gsp = gspphot(gm.source_id[ok][good])
    e = gsp[:, 0]
    has = np.isfinite(e)
    res = dict(name=os.path.basename(path), n=int(good.sum()), n_gsp=int(has.sum()),
               e_med=float(np.nanmedian(e)) if has.any() else np.nan)
    for lab, ci in (("br", ci_br), ("gr", ci_gr)):
        res[f"solar_{lab}"], res[f"slope_{lab}"] = theil_at(ci, c)
        # the shipped fit on the same stars the two-direction fit sees: separates a
        # reddening effect from a star-sample effect
        res[f"solargsp_{lab}"] = theil_at(ci[has], c[has])[0] if has.sum() >= 15 else np.nan
        low = has & (e < LOW_EXT)
        res["n_low"] = int(low.sum())
        res[f"lowext_{lab}"] = theil_at(ci[low], c[low])[0] if low.sum() >= 15 else np.nan
        if has.sum() >= 30:
            a, b, cc = robust_plane(ci[has], c[has] - e[has], e[has])
            res[f"twodir_{lab}"] = a + b * SOLAR
            res[f"temp_slope_{lab}"], res[f"red_slope_{lab}"] = b, cc
        else:
            res[f"twodir_{lab}"] = np.nan
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stacks", nargs="+")
    ap.add_argument("--csv")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    rows = []
    for p in a.stacks:
        try:
            r = measure(p, a.verbose)
        except Exception as exc:  # report and continue with the next stack
            print(f"{os.path.basename(p)}: failed ({exc})")
            continue
        if r is None:
            print(f"{os.path.basename(p)}: no Gaia match")
            continue
        rows.append(r)
        print(f"{r['name'][:44]:44s} n={r['n']:4d} gsp={r['n_gsp']:4d} low={r['n_low']:4d} "
              f"E_med={r['e_med']:.3f} | B-R solar {r['solar_br']:+.3f} same-stars "
              f"{r['solargsp_br']:+.3f} low {r['lowext_br']:+.3f} "
              f"2dir {r['twodir_br']:+.3f} | G-R solar {r['solar_gr']:+.3f} low {r['lowext_gr']:+.3f} "
              f"2dir {r['twodir_gr']:+.3f} | slopes T {r.get('temp_slope_br', np.nan):.2f} "
              f"E {r.get('red_slope_br', np.nan):.2f}", flush=True)
    if a.csv and rows:
        import csv
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
