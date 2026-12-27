"""Tests for src/photometry_timeseries.py -- per-frame differential light curves.

Builds a short synthetic run: N registered frames of the same star field
with one injected variable star, a session info.json-style WCS, and a
mocked Gaia catalogue that projects onto the planted stars. Checks that
the variable star is flagged and a constant star is not, and that the
--photometry-target path reports stats.
"""
from __future__ import annotations

import csv
import math
import os
import types
from unittest.mock import patch

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from src.photometry_timeseries import run_timeseries_photometry
from src.session_info import SessionInfo
from tests._helpers import near
from tests._photometry_helpers import FakeTable as _FakeTable


class _Args:
    verbose = False
    photometry_target = None
    photometry_gain = None


def _session_info(H, W, scale_arcsec=2.0):
    si = SessionInfo()
    si.image_width = W
    si.image_height = H
    si.ra_rad = math.radians(180.0)
    si.dec_rad = math.radians(0.0)
    si.fov_x_rad = math.radians(W * scale_arcsec / 3600.0)
    si.fov_y_rad = math.radians(H * scale_arcsec / 3600.0)
    si.orientation_rad = 0.0
    si.latitude = 40.0
    si.longitude = -105.0
    si.altitude = 1600.0
    si.date_time = "2026-03-15T05:00:00"
    si.total_duration_ms = 40 * 60 * 1000.0
    return si



@pytest.fixture
def synthetic_run(tmp_path):
    rng = np.random.default_rng(20)
    H = W = 300
    N = 14
    si = _session_info(H, W)

    from src.session_info import build_wcs_keywords
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = W
    hdr["NAXIS2"] = H
    for k, v in build_wcs_keywords(si).items():
        hdr[k] = v
    wcs = WCS(hdr)

    n_stars = 26
    margin = 30
    xs = rng.uniform(margin, W - margin, n_stars)
    ys = rng.uniform(margin, H - margin, n_stars)
    g_mag = rng.uniform(11.0, 13.5, n_stars)
    bp = g_mag + rng.uniform(0.2, 0.7, n_stars)
    rp = g_mag - rng.uniform(0.2, 0.7, n_stars)

    var_idx = 7                      # this star pulses +/- ~0.25 mag
    const_bright_idx = int(np.argmin(g_mag))
    base_flux = 10.0 ** (-0.4 * (g_mag - 20.0))

    yy, xx = np.mgrid[0:H, 0:W]
    spots = [near((H, W), y, x, 1.8) for x, y in zip(xs, ys)]
    frames = np.empty((N, H, W, 3), np.float32)
    for j in range(N):
        img = np.full((H, W, 3), 20.0, np.float64)
        amp = 1.0 + 0.25 * math.sin(2 * math.pi * j / N)
        for i, s in enumerate(spots):
            f = base_flux[i] * (amp if i == var_idx else 1.0)
            for ci, m_off in enumerate((rp[i] - g_mag[i], 0.0, bp[i] - g_mag[i])):
                fc = f * 10.0 ** (-0.4 * m_off)
                img[s + (ci,)] += fc * np.exp(
                    -(((xx[s] - xs[i]) ** 2 + (yy[s] - ys[i]) ** 2) / (2 * 1.8 ** 2)))
        img += rng.normal(0.0, 1.0, img.shape)
        frames[j] = np.clip(img, 0, None).astype(np.float32)

    ra, dec = wcs.all_pix2world(xs, ys, 0)
    catalog = _FakeTable({
        "source_id": np.arange(5000, 5000 + n_stars),
        "ra": ra, "dec": dec,
        "phot_g_mean_mag": g_mag,
        "phot_bp_mean_mag": bp,
        "phot_rp_mean_mag": rp,
    })

    final = []
    for j in range(N):
        f = types.SimpleNamespace()
        f.path = str(tmp_path / f"sub_{j:03d}.fits")
        t = 5.0 / 24.0 + (40.0 / 60.0 / 24.0) * (j / (N - 1))
        f.header = {"DATE-OBS": (
            "2026-03-15T" + _hms(t))}
        final.append(f)

    out_path = str(tmp_path / "stack.fits")
    stacked = frames.mean(axis=0)
    return dict(frames=frames, final=final, stacked=stacked, si=si,
               catalog=catalog, out_path=out_path, var_id=5000 + var_idx,
               const_id=5000 + const_bright_idx, N=N, H=H, W=W,
               var_xy=(xs[var_idx], ys[var_idx]))


def _hms(day_frac):
    secs = int(round(day_frac * 86400)) % 86400
    return f"{secs // 3600:02d}:{secs % 3600 // 60:02d}:{secs % 60:02d}"


def _run(sr, args=None):
    args = args or _Args()
    N = sr["N"]
    with patch("src.net_query.gaia_cone_search", return_value=sr["catalog"]):
        return run_timeseries_photometry(
            sr["final"], list(range(N)), sr["frames"],
            [(0.0, 0.0)] * N, [None] * N, None,
            (0, sr["H"], 0, sr["W"]), sr["stacked"], sr["si"], args,
            sr["out_path"])


def test_flags_variable_and_not_constant(synthetic_run):
    summary = _run(synthetic_run)
    assert summary is not None
    assert summary["n_frames"] == synthetic_run["N"]
    assert os.path.isfile(summary["stats_csv"])
    assert os.path.isfile(summary["lightcurves_csv"])

    with open(summary["stats_csv"], newline="") as fh:
        stats = {int(r["source_id"]): r for r in csv.DictReader(fh)}

    var_row = stats[synthetic_run["var_id"]]
    const_row = stats[synthetic_run["const_id"]]
    assert var_row["variable"] == "1"
    assert float(var_row["rms_g"]) > 0.05
    assert const_row["variable"] == "0"
    assert float(const_row["rms_g"]) < float(var_row["rms_g"])
    assert summary["n_variable_candidates"] >= 1

    # long-format light curve has N x n_stars rows
    with open(summary["lightcurves_csv"], newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == summary["n_frames"] * summary["n_stars"]


def test_a_star_off_the_edge_of_some_frames_is_left_out_there(synthetic_run):
    """Three frames pointed 70 px lower: stars near the top are off their sensor."""
    sr = synthetic_run
    drift, moved = 70, 3
    for j in range(moved):
        sr["frames"][j] = np.concatenate([sr["frames"][j][drift:], np.zeros((drift, sr["W"], 3), np.float32)])
    with patch("src.net_query.gaia_cone_search", return_value=sr["catalog"]):
        summary = run_timeseries_photometry(
            sr["final"], list(range(sr["N"])), sr["frames"],
            [(float(drift), 0.0)] * moved + [(0.0, 0.0)] * (sr["N"] - moved), [None] * sr["N"],
            None, (0, sr["H"], 0, sr["W"]), sr["stacked"], sr["si"], _Args(), sr["out_path"])
    with open(summary["lightcurves_csv"], newline="") as fh:
        rows = list(csv.DictReader(fh))
    early = [r for r in rows if int(r["frame"]) < moved]
    gone = [r for r in early if float(r["y"]) < drift + 5]
    assert gone and all(r["mag_g"] == "" and r["flag"] == "e" for r in gone)
    inside = [r for r in early if 120 < float(r["y"]) < 200]
    assert inside and all(r["mag_g"] for r in inside)         # the shift does line the stars up
    with open(summary["stats_csv"], newline="") as fh:
        flagged = {int(r["source_id"]) for r in csv.DictReader(fh) if r["variable"] == "1"}
    assert flagged == {sr["var_id"]}


def test_target_selection_by_pixel(synthetic_run):
    args = _Args()
    vx, vy = synthetic_run["var_xy"]
    args.photometry_target = f"px:{vx:.1f},{vy:.1f}"
    summary = _run(synthetic_run, args)
    assert summary is not None
    assert summary["target"] is not None
    assert int(summary["target"]["source_id"]) == synthetic_run["var_id"]
    assert summary["target"]["n_points"] >= synthetic_run["N"] - 2


def test_needs_session_wcs(synthetic_run):
    sr = synthetic_run
    bare_si = SessionInfo()          # no WCS fields -> has_wcs is False
    N = sr["N"]
    with patch("src.net_query.gaia_cone_search", return_value=sr["catalog"]):
        out = run_timeseries_photometry(
            sr["final"], list(range(N)), sr["frames"],
            [(0.0, 0.0)] * N, [None] * N, None,
            (0, sr["H"], 0, sr["W"]), sr["stacked"], bare_si, _Args(),
            sr["out_path"])
    assert out is None


def test_stack_wcs_without_session_solve(synthetic_run):
    """Seestar, DWARF and DSLR sessions have no info.json solve: the light curves
    run on the stack WCS that pipeline._settle_stack_wcs solved from the first sub."""
    from src.session_info import build_wcs_keywords
    sr = synthetic_run
    args = _Args()
    args._stack_wcs = {k: (v, "") for k, v in build_wcs_keywords(sr["si"]).items()}
    N = sr["N"]
    with patch("src.net_query.gaia_cone_search", return_value=sr["catalog"]):
        out = run_timeseries_photometry(
            sr["final"], list(range(N)), sr["frames"],
            [(0.0, 0.0)] * N, [None] * N, None,
            (0, sr["H"], 0, sr["W"]), sr["stacked"], SessionInfo(), args,
            sr["out_path"])
    assert out is not None
    with open(out["stats_csv"], newline="") as fh:
        stats = {int(r["source_id"]): r for r in csv.DictReader(fh)}
    assert stats[sr["var_id"]]["variable"] == "1"
    assert stats[sr["const_id"]]["variable"] == "0"


def test_bayer_planes_and_detrend(synthetic_run):
    args = _Args()
    args.photometry_bayer = True
    args.lightcurve_detrend = True
    args._session_bayer = "RGGB"
    args.debayer_method = "rcd"
    summary = _run(synthetic_run, args)
    assert summary is not None
    assert summary["bayer_csv"] and os.path.isfile(summary["bayer_csv"])
    with open(summary["bayer_csv"], newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == summary["n_frames"] * summary["n_stars"]
    for col in ("mag_R", "mag_G1", "mag_G2", "mag_B", "mag_G1_tfa"):
        assert col in rows[0]
    by_star = {}
    for r in rows:
        if r["mag_G1"]:
            by_star.setdefault(int(r["source_id"]), []).append(float(r["mag_G1"]))
    var = np.array(by_star[synthetic_run["var_id"]])
    const = np.array(by_star[synthetic_run["const_id"]])
    assert var.std() > 0.05 and const.std() < var.std() / 3
    # the detrended columns sit beside the originals in the main CSV
    with open(summary["lightcurves_csv"], newline="") as fh:
        head = next(csv.DictReader(fh))
    assert "mag_g_tfa" in head and "mag_g" in head
    assert summary["detrend"]["n_templates"] >= 2


def test_bayer_skipped_without_raw_samples(synthetic_run):
    args = _Args()
    args.photometry_bayer = True
    args._session_bayer = "RGGB"
    args.debayer_method = "menon2007"
    summary = _run(synthetic_run, args)
    assert summary is not None and summary["bayer_csv"] is None


def test_sensor_positions_invert_the_registration_shift():
    from src.bayer_photometry import sensor_positions
    from src.registration import apply_transform
    H = W = 64
    yy, xx = np.mgrid[0:H, 0:W]
    star = np.exp(-((xx - 30.0) ** 2 + (yy - 22.0) ** 2) / (2 * 1.5 ** 2))
    frame = np.repeat(star[..., None], 3, axis=2).astype(np.float32)
    aligned = apply_transform(frame, shift=(3.0, -5.0), transform=None)
    a = aligned[..., 1]
    ay = float((a * yy).sum() / a.sum())
    ax = float((a * xx).sum() / a.sum())
    rx, ry = sensor_positions(np.array([ax]), np.array([ay]), None, (3.0, -5.0), 0, 0)
    assert abs(rx[0] - 30.0) < 0.05 and abs(ry[0] - 22.0) < 0.05


def test_light_curves_carry_each_exposure(synthetic_run):
    for j, f in enumerate(synthetic_run["final"]):
        f.header["EXPTIME"] = 10.0 if j % 2 else 30.0
    summary = _run(synthetic_run)
    with open(summary["lightcurves_csv"], newline="") as fh:
        exps = {int(r["frame"]): float(r["exptime"]) for r in csv.DictReader(fh)}
    assert exps == {j: (10.0 if j % 2 else 30.0) for j in range(synthetic_run["N"])}


def test_interpolated_times_do_not_move_when_frames_are_rejected(synthetic_run):
    """Frames without DATE-OBS get a time from their place in the session, so dropping the
    first ones must not shift the others."""
    sr = synthetic_run
    for f in sr["final"]:
        f.header = {}
    sr["si"].total_duration_ms = 1000 * (sr["N"] - 1)       # 1 s per frame

    def times(keep):
        k = len(keep)
        with patch("src.net_query.gaia_cone_search", return_value=sr["catalog"]):
            out = run_timeseries_photometry(
                [sr["final"][i] for i in keep], keep, sr["frames"], [(0.0, 0.0)] * k, [None] * k,
                None, (0, sr["H"], 0, sr["W"]), sr["stacked"], sr["si"], _Args(), sr["out_path"])
        with open(out["lightcurves_csv"], newline="") as fh:
            return {r["filename"]: float(r["mjd"]) for r in csv.DictReader(fh)}
    every = times(list(range(sr["N"])))
    kept = times(list(range(3, sr["N"])))
    assert kept == {name: every[name] for name in kept}
