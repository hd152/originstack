"""Per-frame differential photometry / light curves (--photometry-timeseries).

The streaming stacker collapses the time axis; this runs a separate pass
over the same registered frames (still in memory right after Phase 3),
aperture-photometering a fixed Gaia-matched star list on every sub, then
ensemble-differential-calibrating so a per-frame zero point removes
transparency / airmass drift. Output is two CSVs:

  <output>_lightcurves.csv       long format, one row per (frame, star)
  <output>_lightcurve_stats.csv  one row per star: mean, rms, reduced chi2,
                                 a crude variability flag

Needs a WCS on the stacked grid to build the star list: the stack WCS that
``pipeline._settle_stack_wcs`` settles right after Phase 3 (the session
info.json solve on a Celestron Origin, else the first sub solved from its
header pointing on Seestar, DWARF and other cameras). --plate-solve runs
after Phase 4, too late for this, so it is skipped with a message when
neither exists. Differential only: no absolute zero point,
extinction cancels in the ensemble (same field), airmass is recorded but
not applied.
"""
from __future__ import annotations

import csv
import logging
import math
import os
import warnings
from typing import Optional

import numpy as np

from src.astro_math import add_seconds
from src.astro_math import mjd as _to_mjd
from src.noise_model import temporal_noise
from src.photometry import (
    _GAIA_BAND_FOR_CHANNEL,
    _airmass,
    _read_gain,
    _variable_mask,
    match_gaia_field,
    poisson_coefficients,
)
from src.photometry_core import _id_str, aperture_photometry_batch, row_nanmax
from src.utils import header_get_first, obs_time_utc_iso

_log = logging.getLogger("originstack")
_CH = ("r", "g", "b")
_WARP_REACH = 3.0     # px: the registration kernel (Lanczos-3) mixes in pixels this far away


def _cropped_session_wcs_header(session_info, shape_hw, left, top, stack_wcs=None):
    """FITS header carrying the session (Origin) WCS on the cropped stacked
    grid, or None if the session provides no WCS. *stack_wcs* (the cards
    ``pipeline._settle_stack_wcs`` mapped through the registration and refined
    against Gaia) wins when given; the crop-only shift below is the fallback."""
    if stack_wcs:
        from src import fits_file as fits
        h = fits.Header()
        h["NAXIS"] = 2
        h["NAXIS1"] = int(shape_hw[1])
        h["NAXIS2"] = int(shape_hw[0])
        for key, (val, _c) in stack_wcs.items():
            h[key] = val
        return h
    if session_info is None or not getattr(session_info, "has_wcs", False):
        return None
    try:
        from src import fits_file as fits
        from src.session_info import build_wcs_keywords
        kw = build_wcs_keywords(session_info)
        if not kw:
            return None
        h = fits.Header()
        H, W = shape_hw[:2]
        h["NAXIS"] = 2
        h["NAXIS1"] = int(W)
        h["NAXIS2"] = int(H)
        for key, val in kw.items():
            h[key] = val
        if "CRPIX1" in h:
            h["CRPIX1"] = float(h["CRPIX1"]) - float(left)
        if "CRPIX2" in h:
            h["CRPIX2"] = float(h["CRPIX2"]) - float(top)
        return h
    except Exception as exc:
        _log.debug("Time-series photometry: WCS header build failed: %s", exc)
        return None


def _frame_time_iso(frame, session_info, j, n):
    """Naive-UTC ISO timestamp for sub *j*: the frame's own DATE-OBS (with
    its TIMEZONE applied -- Origin stamps local time) if present, else
    interpolated from the session start + total duration: *j* is then the frame's place among
    the *n* frames taken, not among those kept, or every rejected frame would shift the later
    ones. Always offset-free."""
    hdr = getattr(frame, "header", {}) or {}
    own = obs_time_utc_iso(hdr)
    if own:
        return own
    start = obs_time_utc_iso(fallback=getattr(session_info, "date_time", None)
                             if session_info else None)
    dur_ms = getattr(session_info, "total_duration_ms", None) if session_info else None
    if start and dur_ms and n > 1:
        return add_seconds(start, (dur_ms / 1000.0) * (j / (n - 1))) or start
    return start


def _parse_target(spec, gm, header):
    """Resolve --photometry-target to an index into the matched star list.

    Accepts 'RA,DEC' in degrees, or 'px:X,Y' in cropped-stack pixels.
    Returns the nearest matched-star index within the match tolerance, or
    None.
    """
    if not spec:
        return None
    try:
        s = str(spec).strip()
        if s.lower().startswith("px:"):
            xs, ys = s[3:].split(",")
            tx, ty = float(xs), float(ys)
        else:
            ra_s, dec_s = s.replace(";", ",").split(",")
            ra, dec = float(ra_s), float(dec_s)
            from src.wcs import WCS
            w = WCS(header).celestial
            tx, ty = [float(v) for v in w.all_world2pix(ra, dec, 0)]
    except Exception as exc:
        _log.warning("Time-series photometry: could not parse --photometry-target "
                     "%r (%s)", spec, exc)
        return None
    d2 = (gm.x - tx) ** 2 + (gm.y - ty) ** 2
    i = int(np.argmin(d2))
    tol = max(3.0, 2.0 * gm.fwhm)
    if math.sqrt(d2[i]) > tol:
        _log.warning("Time-series photometry: --photometry-target has no Gaia "
                     "match within %.1f px", tol)
        return None
    return i


def _off_sensor(rx, ry, shape_hw, reach) -> np.ndarray:
    """True for the stars closer than ``reach`` px to the edge of the frame's sensor."""
    h, w = shape_hw
    return ~((rx >= reach) & (rx <= w - 1 - reach) & (ry >= reach) & (ry <= h - 1 - reach))


def run_timeseries_photometry(final, final_indices, mem_rgb, shifts, transforms,
                              displacement_fields, crop, stacked_linear,
                              session_info, args, output_path) -> Optional[dict]:
    top, bottom, left, right = crop
    header = _cropped_session_wcs_header(session_info, stacked_linear.shape, left, top,
                                         stack_wcs=getattr(args, "_stack_wcs", None))
    if header is None:
        _log.info("Time-series photometry: no stack WCS (no session solve, and "
                  "the first sub did not solve from its header pointing) -- skipping "
                  "(--plate-solve runs too late in the pipeline for per-frame "
                  "photometry)")
        return None

    gm = match_gaia_field(stacked_linear, header,
                          verbose=getattr(args, "verbose", False))
    if gm is None:
        return None

    from src.registration import apply_transform

    n_frames = len(final)
    n_star = len(gm.x)
    gaia_mag = {c: getattr(gm, _GAIA_BAND_FOR_CHANNEL[c.upper()]) for c in _CH}
    gain = _read_gain(header, args)
    # single (aligned) frames: no stack factor
    pcoef, pcoef_src = poisson_coefficients(header, args, stacked=False)

    flux = np.full((n_frames, n_star, 3), np.nan)
    fpeak = np.full((n_frames, n_star), np.nan)
    mjd = np.full(n_frames, np.nan)
    airmass = np.full(n_frames, np.nan)
    exptime = np.full(n_frames, np.nan)
    fnames = []
    obs_ceiling = 0.0     # max pixel value actually seen across the subs
    area_all = np.full(n_star, np.nan)
    sig_ann = np.full((n_frames, n_star, 3), np.nan)
    sig_t = np.full((n_frames, 3), np.nan)        # per-pixel temporal noise of each frame
    corr_r = []                                    # block-sum correlation factor, per frame pair
    blk = max(4, int(round(np.sqrt(np.pi) * float(gm.ap_radius))))   # block of the aperture's area
    prev = None

    # --photometry-bayer: the same stars on each raw Bayer plane (R, G1, G2, B) of the
    # unregistered frame. --lightcurve-detrend: per-frame conditions and each star's
    # sensor position, the regressors of the EPD fit.
    from src import bayer_photometry as _bp
    planes = None
    if getattr(args, "photometry_bayer", False):
        why = _bp.usable(args, mem_rgb, displacement_fields)
        if why:
            from src.utils import safe_print
            safe_print(f"    --photometry-bayer skipped: {why}")
        else:
            planes = _bp.bayer_planes(args._session_bayer)
    detrend_on = bool(getattr(args, "lightcurve_detrend", False))
    if planes is not None:
        b_flux = np.full((n_frames, n_star, 4), np.nan)
        b_sig = np.full((n_frames, n_star, 4), np.nan)
        b_peak = np.full((n_frames, n_star, 4), np.nan)
        b_area = np.full((n_star, 4), np.nan)
    sens_x = np.full((n_frames, n_star), np.nan)
    sens_y = np.full((n_frames, n_star), np.nan)
    fwhm = np.full(n_frames, np.nan)
    sky_lvl = np.full(n_frames, np.nan)

    for j in range(n_frames):
        idx = final_indices[j]
        frame = np.ascontiguousarray(np.asarray(mem_rgb[idx], dtype=np.float32))
        lf = None
        if displacement_fields is not None and j < len(displacement_fields):
            lf = displacement_fields[j]
        aligned = apply_transform(frame, shift=shifts[j],
                                  transform=transforms[j], local_field=lf)
        sub = np.ascontiguousarray(aligned[top:bottom, left:right])
        obs_ceiling = max(obs_ceiling, float(np.nanmax(sub)))
        f, _sky, sig, pk, area = aperture_photometry_batch(
            sub, gm.x, gm.y, float(gm.ap_radius), gm.r_in, gm.r_out)
        flux[j] = f
        sens_x[j], sens_y[j] = _bp.sensor_positions(gm.x, gm.y, transforms[j], shifts[j],
                                                   top, left)
        # A star whose aperture or sky ring runs off this frame's sensor has no value in it:
        # the pixels filled in beyond the edge moved it by up to 5 mag on a real session, and
        # those stars headed the list of variables.
        off = _off_sensor(sens_x[j], sens_y[j], frame.shape[:2], gm.r_out + _WARP_REACH)
        flux[j, off] = np.nan
        if planes is not None or detrend_on:
            _fw = (getattr(final[j], "metrics", None) or {}).get("fwhm")
            fwhm[j] = float(_fw) if _fw else np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sky_lvl[j] = float(np.nanmedian(_sky[:, 1]))
        if planes is not None:
            bf, _bs, bsg, bpk, bar = _bp.plane_photometry(
                frame, planes, sens_x[j], sens_y[j], float(gm.ap_radius), gm.r_in, gm.r_out)
            bf[off] = np.nan
            b_flux[j], b_sig[j], b_peak[j] = bf, bsg, bpk
            b_area = bar
        area_all = area
        sig_ann[j] = sig
        if prev is not None:
            st, r = temporal_noise(sub, prev, (blk,))
            r = r.get(blk)
            sig_t[j] = st
            if j == 1:
                sig_t[0] = st
            if r is not None:
                corr_r.append(r)
        prev = sub
        fpeak[j] = row_nanmax(pk, np.zeros(n_star))
        iso = _frame_time_iso(final[j], session_info, idx, len(mem_rgb))
        exptime[j] = header_get_first(getattr(final[j], "header", {}) or {},
                                      ("EXPTIME", "EXPOSURE"), cast=float) or np.nan
        mjd[j] = _to_mjd(iso)
        airmass[j] = _airmass(header, session_info, gm.field_ra, gm.field_dec,
                              when=iso) or np.nan
        fnames.append(os.path.basename(getattr(final[j], "path", f"frame{j}")))

    # Errors. The sky term is the frame's *temporal* per-pixel noise (consecutive aligned
    # frames differenced, so static structure -- faint sources, background ripples --
    # cancels) times the aperture area times R, the correlated-noise factor of an
    # aperture-sized block sum: debayering and the registration warp correlate
    # neighbouring pixels, so area x sigma_pixel^2 understated the noise of the sum (a
    # real Sunflower series: constant faint stars at reduced chi^2 4-5). Plus the Poisson
    # term, f x k with k from the session's own noise model.
    R = np.nanmedian(np.array(corr_r), axis=0) if corr_r else np.ones(3)
    R = np.where(np.isfinite(R) & (R > 0), R, 1.0)
    from src.utils import safe_print
    safe_print(f"    errors: temporal sky noise x correlated-noise factor R {R[0]:.2f}/{R[1]:.2f}/{R[2]:.2f} "
               f"(R/G/B, {blk}x{blk} blocks)"
               + ("" if pcoef is None else f" + Poisson term ({pcoef_src})"))
    use_t = np.isfinite(sig_t).all(axis=1)
    sky_var = np.where(use_t[:, None, None], (sig_t ** 2 * R)[:, None, :], sig_ann ** 2)
    # the annulus sky level subtracted from the aperture carries the same correlated
    # noise: var(sum - area * mean_annulus) = area sigma^2 R (1 + area / n_annulus)
    n_ann = np.pi * (float(gm.r_out) ** 2 - float(gm.r_in) ** 2)
    var = area_all[None, :, None] * sky_var * (1.0 + area_all[None, :, None] / max(n_ann, 1.0))
    if pcoef is not None:
        var = var + np.clip(flux, 0.0, None) * pcoef[None, None, :]
    ferr = np.sqrt(np.clip(var, 1e-12, None))

    # Instrumental magnitudes.
    with np.errstate(invalid="ignore", divide="ignore"):
        m_inst = np.where(flux > 0, -2.5 * np.log10(np.where(flux > 0, flux, 1.0)),
                          np.nan)
        magerr = 1.0857 * ferr / np.where(flux > 0, flux, np.nan)

    # Only a pixel at the actual observed ceiling counts as saturated -- a
    # bright star's per-frame peak routinely exceeds a fraction of the
    # (fainter) mean-stack max, so a stack-derived threshold would wrongly
    # exclude the best comparison stars.
    _hdr_sat = header_get_first(header, ("SATURATE", "DATAMAX"), cast=float)
    sat_level = _hdr_sat if _hdr_sat is not None else obs_ceiling * (1.0 - 1e-6)
    ever_sat = np.any(fpeak >= sat_level, axis=0)
    finite_frac = np.mean(np.isfinite(m_inst[:, :, 1]), axis=0)

    # Ensemble comparison stars: well-detected, unsaturated, mid-brightness.
    g_lo, g_hi = np.nanpercentile(gm.g, [15, 85])
    dr4_var = _variable_mask(gm)     # Gaia DR4 large-amplitude variables: never comparison stars
    ensemble = (finite_frac >= 0.8) & (~ever_sat) & (gm.g >= g_lo) & (gm.g <= g_hi) & ~dr4_var
    target_idx = _parse_target(getattr(args, "photometry_target", None), gm, header)
    if target_idx is not None:
        ensemble[target_idx] = False
    if ensemble.sum() < 3:
        ensemble = (finite_frac >= 0.8) & (~ever_sat) & ~dr4_var
        if ensemble.sum() < 3:      # a young cluster: nearly every star varies
            ensemble = (finite_frac >= 0.8) & (~ever_sat)
        if target_idx is not None:
            ensemble[target_idx] = False
    if ensemble.sum() < 3:
        _log.warning("Time-series photometry: only %d usable comparison stars "
                     "-- light curves will be noisy", int(ensemble.sum()))

    # Iterative ensemble differential zero point (per channel, per frame).
    # A frame or star with no finite ensemble residual makes nanmedian/nanstd
    # emit an "All-NaN slice" RuntimeWarning; the NaN it returns is handled
    # downstream as a missing point, so silence just this block.
    zp = np.zeros((n_frames, 3))
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for _ in range(4):
            for c in range(3):
                diff = gaia_mag[_CH[c]][None, :] - m_inst[:, :, c]
                zp[:, c] = np.nanmedian(
                    np.where(ensemble[None, :], diff, np.nan), axis=1)
            m_corr = m_inst + zp[:, None, :]
            rms_g = np.nanstd(m_corr[:, :, 1], axis=0)
            if ensemble.sum() <= 3:
                break
            thr = np.nanmedian(rms_g[ensemble]) + 2.0 * 1.4826 * np.nanmedian(
                np.abs(rms_g[ensemble] - np.nanmedian(rms_g[ensemble])))
            new_ens = ensemble & (rms_g <= max(thr, 1e-6))
            if new_ens.sum() < 3 or new_ens.sum() == ensemble.sum():
                ensemble = new_ens if new_ens.sum() >= 3 else ensemble
                break
            ensemble = new_ens

        m_corr = m_inst + zp[:, None, :]
        # per-frame zero-point scatter folds into every star's error
        zp_err = np.zeros((n_frames, 3))
        for c in range(3):
            r = np.where(ensemble[None, :],
                         gaia_mag[_CH[c]][None, :] - m_corr[:, :, c], np.nan)
            n_ens = max(int(ensemble.sum()), 1)
            zp_err[:, c] = 1.4826 * np.nanmedian(
                np.abs(r - np.nanmedian(r, axis=1, keepdims=True)),
                axis=1) / math.sqrt(n_ens)
    zp_err = np.nan_to_num(zp_err, nan=0.0)
    tot_err = np.sqrt(magerr ** 2 + (zp_err[:, None, :]) ** 2)

    # --lightcurve-detrend: EPD then TFA per channel (src/lightcurve_detrend.py), written
    # as extra mag_<c>_tfa columns beside the ensemble-calibrated magnitudes
    m_tfa = None
    detrend_info = None
    if detrend_on:
        m_tfa, detrend_info = _detrend_channels(
            m_corr, tot_err, airmass, fwhm, sky_lvl, sens_x, sens_y, ensemble, target_idx)

    bayer_summary = None
    bayer_path = None
    if planes is not None:
        bayer_path = os.path.splitext(output_path)[0] + "_lightcurves_bayer.csv"
        bayer_summary = _bayer_lightcurves(
            b_flux, b_sig, b_peak, b_area, gm, ensemble, target_idx, pcoef, sat_level,
            planes, airmass, fwhm, sky_lvl, sens_x, sens_y, detrend_on, mjd, fnames,
            bayer_path)
        if bayer_summary is None:
            bayer_path = None

    lc_path = os.path.splitext(output_path)[0] + "_lightcurves.csv"
    stats_path = os.path.splitext(output_path)[0] + "_lightcurve_stats.csv"

    lc_fields = (["frame", "filename", "mjd", "exptime", "airmass", "source_id", "x", "y",
                  "gaia_g", "is_target"]
                 + [f"{p}_{c}" for c in _CH for p in ("mag", "magerr")]
                 + ([f"mag_{c}_tfa" for c in _CH] if m_tfa is not None else [])
                 + ["flag"])
    try:
        with open(lc_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=lc_fields, extrasaction="ignore")
            w.writeheader()
            for j in range(n_frames):
                for i in range(n_star):
                    flag = ""
                    if fpeak[j, i] >= sat_level:
                        flag = "s"
                    elif not np.isfinite(m_inst[j, i, 1]):
                        flag = "e"
                    row = {
                        "frame": j, "filename": fnames[j],
                        "mjd": round(float(mjd[j]), 8) if np.isfinite(mjd[j]) else "",
                        "exptime": round(float(exptime[j]), 4) if np.isfinite(exptime[j]) else "",
                        "airmass": round(float(airmass[j]), 4) if np.isfinite(airmass[j]) else "",
                        "source_id": _id_str(gm.source_id[i]),
                        "x": round(float(gm.x[i]), 3), "y": round(float(gm.y[i]), 3),
                        "gaia_g": round(float(gm.g[i]), 4),
                        "is_target": int(i == target_idx),
                        "flag": flag,
                    }
                    for c, ch in enumerate(_CH):
                        mv = m_corr[j, i, c]
                        row[f"mag_{ch}"] = round(float(mv), 4) if np.isfinite(mv) else ""
                        ev = tot_err[j, i, c]
                        row[f"magerr_{ch}"] = round(float(ev), 4) if np.isfinite(ev) else ""
                        if m_tfa is not None:
                            tv = m_tfa[j, i, c]
                            row[f"mag_{ch}_tfa"] = round(float(tv), 4) if np.isfinite(tv) else ""
                    w.writerow(row)
    except Exception as exc:
        _log.warning("Time-series photometry: could not write %s: %s", lc_path, exc)
        lc_path = None

    # Per-star summary.
    n_variable = 0
    st_fields = ["source_id", "x", "y", "gaia_g", "gaia_bp_rp", "is_target",
                 "is_ensemble", "n_points", "n_saturated",
                 "mean_mag_g", "rms_g", "mad_g", "ptp_g", "chi2red_g",
                 "mean_mag_r", "rms_r", "mean_mag_b", "rms_b", "variable", "gaia_dr4_variable"]
    if m_tfa is not None:
        st_fields = st_fields + ["rms_g_tfa", "mad_g_tfa"]
    stats_rows = []
    for i in range(n_star):
        g = m_corr[:, i, 1]
        ok = np.isfinite(g)
        npts = int(ok.sum())
        row = {
            "source_id": _id_str(gm.source_id[i]),
            "x": round(float(gm.x[i]), 3), "y": round(float(gm.y[i]), 3),
            "gaia_g": round(float(gm.g[i]), 4),
            "gaia_bp_rp": round(float(gm.bp[i] - gm.rp[i]), 4),
            "is_target": int(i == target_idx),
            "is_ensemble": int(bool(ensemble[i])),
            "n_points": npts,
            "n_saturated": int(np.nansum(fpeak[:, i] >= sat_level)),
            "gaia_dr4_variable": int(bool(dr4_var[i])),
        }
        if npts >= 3:
            gm_mean = float(np.nanmean(g))
            gm_rms = float(np.nanstd(g))
            gm_mad = float(1.4826 * np.nanmedian(np.abs(g[ok] - np.nanmedian(g[ok]))))
            gm_ptp = float(np.nanmax(g[ok]) - np.nanmin(g[ok]))
            e = tot_err[:, i, 1]
            e_ok = e[ok & np.isfinite(e)]
            g_ok = g[ok & np.isfinite(e)]
            if e_ok.size >= 3:
                chi2red = float(np.sum(((g_ok - gm_mean) / e_ok) ** 2) / (e_ok.size - 1))
                med_e = float(np.median(e_ok))
            else:
                chi2red, med_e = float("nan"), float("nan")
            variable = int(np.isfinite(chi2red) and chi2red > 3.0
                           and gm_rms > 3.0 * med_e
                           and row["n_saturated"] == 0
                           and not bool(ensemble[i]))
            n_variable += variable
            row.update({
                "mean_mag_g": round(gm_mean, 4), "rms_g": round(gm_rms, 4),
                "mad_g": round(gm_mad, 4), "ptp_g": round(gm_ptp, 4),
                "chi2red_g": round(chi2red, 3) if np.isfinite(chi2red) else "",
                "mean_mag_r": round(float(np.nanmean(m_corr[:, i, 0])), 4),
                "rms_r": round(float(np.nanstd(m_corr[:, i, 0])), 4),
                "mean_mag_b": round(float(np.nanmean(m_corr[:, i, 2])), 4),
                "rms_b": round(float(np.nanstd(m_corr[:, i, 2])), 4),
                "variable": variable,
            })
            if m_tfa is not None:
                gt = m_tfa[:, i, 1]
                okt = np.isfinite(gt)
                if okt.sum() >= 3:
                    row["rms_g_tfa"] = round(float(np.std(gt[okt])), 4)
                    row["mad_g_tfa"] = round(float(1.4826 * np.median(
                        np.abs(gt[okt] - np.median(gt[okt])))), 4)
        else:
            row.update({k: "" for k in st_fields[9:]})
            row["variable"] = 0
        stats_rows.append(row)

    try:
        with open(stats_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=st_fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(stats_rows)
    except Exception as exc:
        _log.warning("Time-series photometry: could not write %s: %s", stats_path, exc)
        stats_path = None

    valid_mjd = mjd[np.isfinite(mjd)]
    span_min = (float(valid_mjd.max() - valid_mjd.min()) * 1440.0
                if valid_mjd.size >= 2 else None)

    target_stats = None
    if target_idx is not None and stats_rows[target_idx].get("mean_mag_g") != "":
        tr = stats_rows[target_idx]
        target_stats = {"source_id": tr["source_id"], "mean_mag_g": tr["mean_mag_g"],
                        "rms_g": tr["rms_g"], "chi2red_g": tr["chi2red_g"],
                        "n_points": tr["n_points"]}

    return {
        "lightcurves_csv": lc_path,
        "stats_csv": stats_path,
        "n_frames": n_frames,
        "n_stars": n_star,
        "n_ensemble": int(ensemble.sum()),
        "n_variable_candidates": int(n_variable),
        "span_minutes": round(span_min, 1) if span_min else None,
        "median_zp_scatter_g": round(float(np.nanmedian(zp_err[:, 1])), 4),
        "gain_e_per_adu": round(gain, 4) if gain else None,
        "target": target_stats,
        "detrend": detrend_info,
        "bayer": bayer_summary,
        "bayer_csv": bayer_path,
        "wcs_header": header,      # for --aavso-report (not printed)
    }


def _detrend_channels(m_corr, tot_err, airmass, fwhm, sky_lvl, sens_x, sens_y,
                      ensemble, target_idx):
    """EPD + TFA of an (n_frames, n_star, C) magnitude array, channel by channel.
    Returns (detrended array, summary dict for the log)."""
    from src import lightcurve_detrend as _ld
    frame_params = {"airmass": airmass, "fwhm": fwhm, "sky": sky_lvl}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dx = sens_x - np.nanmean(sens_x, axis=0, keepdims=True)
        dy = sens_y - np.nanmean(sens_y, axis=0, keepdims=True)
    pool = np.asarray(ensemble, dtype=bool).copy()
    if target_idx is not None:
        pool[target_idx] = False
    out = np.full(m_corr.shape, np.nan)
    n_templates = 0
    for c in range(m_corr.shape[2]):
        res = _ld.detrend(m_corr[:, :, c], tot_err[:, :, c], frame_params, pool, dx, dy)
        out[:, :, c] = res["tfa"]
        n_templates = max(n_templates, int(len(res["templates"])))
    g = min(1, m_corr.shape[2] - 1)
    before = _ld.robust_rms(m_corr[:, :, g])
    after = _ld.robust_rms(out[:, :, g])
    ok = np.isfinite(before) & np.isfinite(after) & pool
    info = {"n_templates": n_templates,
            "median_rms_before": round(float(np.median(before[ok])), 4) if ok.any() else None,
            "median_rms_after": round(float(np.median(after[ok])), 4) if ok.any() else None}
    return out, info


def _bayer_lightcurves(b_flux, b_sig, b_peak, b_area, gm, ensemble, target_idx, pcoef,
                       sat_level, planes, airmass, fwhm, sky_lvl, sens_x, sens_y,
                       detrend_on, mjd, fnames, path):
    """Ensemble-calibrated magnitudes per Bayer plane, written to ``path`` (long format,
    one row per frame x star). Returns a summary dict, or None if nothing was written."""
    from src.bayer_photometry import GAIA_BAND
    n_frames, n_star, n_p = b_flux.shape
    names = [p[0] for p in planes]
    # raw samples carry no debayer or warp correlation: the annulus sigma is the
    # per-sample noise as measured
    n_ann = np.pi * ((float(gm.r_out) / 2.0) ** 2 - (float(gm.r_in) / 2.0) ** 2)
    area = b_area[None, :, :]
    var = area * b_sig ** 2 * (1.0 + area / max(n_ann, 1.0))
    if pcoef is not None:
        ch = np.array([p[3] for p in planes])
        var = var + np.clip(b_flux, 0.0, None) * np.asarray(pcoef)[ch][None, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        m_inst = np.where(b_flux > 0, -2.5 * np.log10(np.where(b_flux > 0, b_flux, 1.0)), np.nan)
        merr = 1.0857 * np.sqrt(np.clip(var, 1e-12, None)) / np.where(b_flux > 0, b_flux, np.nan)
    ens = np.asarray(ensemble, dtype=bool)
    if ens.sum() < 3:
        _log.warning("Bayer-plane photometry: fewer than 3 comparison stars, not written")
        return None
    m_cal = np.full(m_inst.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for p, name in enumerate(names):
            ref = getattr(gm, GAIA_BAND[name])
            zp = np.nanmedian(np.where(ens[None, :], ref[None, :] - m_inst[:, :, p], np.nan), axis=1)
            m_cal[:, :, p] = m_inst[:, :, p] + zp[:, None]
    m_tfa = None
    if detrend_on:
        m_tfa, _info = _detrend_channels(m_cal, merr, airmass, fwhm, sky_lvl, sens_x, sens_y,
                                         ens, target_idx)
    fields = (["frame", "filename", "mjd", "source_id", "x", "y", "gaia_g", "is_target"]
              + [f"{q}_{n}" for n in names for q in ("mag", "magerr")]
              + ([f"mag_{n}_tfa" for n in names] if m_tfa is not None else [])
              + ["flag"])
    try:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for j in range(n_frames):
                for i in range(n_star):
                    row = {"frame": j, "filename": fnames[j],
                           "mjd": round(float(mjd[j]), 8) if np.isfinite(mjd[j]) else "",
                           "source_id": _id_str(gm.source_id[i]),
                           "x": round(float(gm.x[i]), 3), "y": round(float(gm.y[i]), 3),
                           "gaia_g": round(float(gm.g[i]), 4),
                           "is_target": int(i == target_idx),
                           "flag": "s" if np.nanmax(b_peak[j, i]) >= sat_level else ""}
                    for p, n in enumerate(names):
                        v, e = m_cal[j, i, p], merr[j, i, p]
                        row[f"mag_{n}"] = round(float(v), 4) if np.isfinite(v) else ""
                        row[f"magerr_{n}"] = round(float(e), 4) if np.isfinite(e) else ""
                        if m_tfa is not None:
                            t = m_tfa[j, i, p]
                            row[f"mag_{n}_tfa"] = round(float(t), 4) if np.isfinite(t) else ""
                    w.writerow(row)
    except OSError as exc:
        _log.warning("Bayer-plane photometry: could not write %s: %s", path, exc)
        return None
    from src.lightcurve_detrend import robust_rms
    summ = {}
    for p, n in enumerate(names):
        r = robust_rms(m_cal[:, :, p])[ens]
        r = r[np.isfinite(r)]
        summ[n] = round(float(np.median(r)), 4) if r.size else None
    return {"median_rms": summ}


def format_timeseries_summary(s: dict) -> str:
    lines = [f"  Time-series photometry: {s['n_stars']} stars x {s['n_frames']} "
             f"frames, {s['n_ensemble']} comparison stars"]
    if s["span_minutes"]:
        lines.append(f"    baseline {s['span_minutes']} min, "
                     f"ensemble zp scatter {s['median_zp_scatter_g']} mag (G)")
    lines.append(f"    variability candidates: {s['n_variable_candidates']}")
    if s.get("target"):
        t = s["target"]
        lines.append(f"    target {t['source_id']}: <G>={t['mean_mag_g']} "
                     f"rms={t['rms_g']} chi2red={t['chi2red_g']} (n={t['n_points']})")
    if s.get("detrend") and s["detrend"].get("median_rms_before") is not None:
        d = s["detrend"]
        lines.append(f"    detrended (EPD + TFA, {d['n_templates']} templates): comparison-star "
                     f"scatter {d['median_rms_before']} -> {d['median_rms_after']} mag (G)")
    if s.get("bayer"):
        mr = s["bayer"]["median_rms"]
        lines.append("    Bayer planes, comparison-star scatter (mag): "
                     + ", ".join(f"{k} {v}" for k, v in mr.items() if v is not None))
    for key in ("lightcurves_csv", "stats_csv", "bayer_csv"):
        if s.get(key):
            lines.append(f"    {os.path.basename(s[key])}")
    return "\n".join(lines)
