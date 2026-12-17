"""Photometry on the raw Bayer samples (``--photometry-bayer``, with --photometry-timeseries).

The light curves of --photometry-timeseries are measured on registered, debayered
frames: two thirds of every colour value there is interpolated from neighbours, and the
registration warp then blends neighbouring pixels again. Both correlate the noise of
neighbouring pixels (the time-series errors carry a factor R for it) and smear a
star's light between colour channels in a way that depends on where it falls on the
Bayer grid -- which changes from frame to frame as the field drifts and rotates.

AutoWISP (Penev et al. 2025, PASP; github.com/kpenev/AutoWISP) measures colour-camera time
series on the raw mosaic instead, one channel per Bayer position, keeping the two
green positions apart (they differ in sensitivity and in how light leaks between
neighbouring pixels). This module does the same without re-reading the raw files: the
debayered frames in memory still hold each colour's raw sample, unchanged, at the
sensor positions where that colour was measured (``--debayer-method`` rcd or malvar,
as ``--cfa-drizzle`` relies on). Each star's position on the stacked grid is mapped
back to the frame's own sensor coordinates through the registration transform, and
aperture photometry is done on each quarter-resolution Bayer plane (R, G1, G2, B) with
no interpolation and no warp.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from src.photometry_core import aperture_photometry_batch

PLANES = ("R", "G1", "G2", "B")
_RGB = {"R": 0, "G": 1, "B": 2}
# Gaia band each plane is calibrated against (as the debayered channels are)
GAIA_BAND = {"R": "rp", "G1": "g", "G2": "g", "B": "bp"}


def bayer_planes(pattern: str) -> List[Tuple[str, int, int, int]]:
    """(name, row offset, column offset, debayered channel) for R, G1, G2, B, in that
    order. G1 is the first G of the 2x2 pattern read row by row, G2 the second."""
    pat = (pattern or "").strip().upper()
    if len(pat) != 4 or sorted(pat) != ["B", "G", "G", "R"]:
        raise ValueError(f"unusable Bayer pattern {pattern!r}")
    by_name = {}
    n_g = 0
    for k, letter in enumerate(pat):
        py, px = divmod(k, 2)
        if letter == "G":
            n_g += 1
            name = f"G{n_g}"
        else:
            name = letter
        by_name[name] = (name, py, px, _RGB[letter])
    return [by_name[n] for n in PLANES]


def sensor_positions(xs: np.ndarray, ys: np.ndarray, transform, shift,
                     top: float, left: float) -> Tuple[np.ndarray, np.ndarray]:
    """Map star positions on the cropped stacked grid (x, y) to the frame's own sensor
    pixel coordinates (x, y), through the same affine the stacker resampled with."""
    from src.stacking import _drizzle_matrix
    M, off = _drizzle_matrix(transform, shift, top, left, 1.0)
    oy = np.asarray(ys, dtype=np.float64)
    ox = np.asarray(xs, dtype=np.float64)
    ry = M[0, 0] * oy + M[0, 1] * ox + off[0]
    rx = M[1, 0] * oy + M[1, 1] * ox + off[1]
    return rx, ry


def plane_photometry(rgb: np.ndarray, planes, rx: np.ndarray, ry: np.ndarray,
                     r_ap: float, r_in: float, r_out: float):
    """Aperture photometry of every star on each Bayer plane of one debayered frame.

    ``rgb`` (H, W, 3), the frame before registration; ``rx``/``ry`` sensor coordinates.
    Radii are in sensor pixels; on a plane (half the resolution) they are halved.
    Returns ``(flux, sky, sky_sigma, peak, area)``: the first four (n_star, 4) in PLANES
    order, ``area`` (n_star, 4) in plane pixels."""
    n = len(rx)
    flux = np.full((n, 4), np.nan)
    sky = np.full((n, 4), np.nan)
    sig = np.full((n, 4), np.nan)
    peak = np.full((n, 4), np.nan)
    area = np.full((n, 4), np.nan)
    for p, (_name, py, px, ch) in enumerate(planes):
        plane = np.ascontiguousarray(rgb[py::2, px::2, ch:ch + 1], dtype=np.float32)
        f, s, sg, pk, ar = aperture_photometry_batch(
            plane, (np.asarray(rx) - px) / 2.0, (np.asarray(ry) - py) / 2.0,
            r_ap / 2.0, r_in / 2.0, r_out / 2.0)
        flux[:, p] = f[:, 0]
        sky[:, p] = s[:, 0]
        sig[:, p] = sg[:, 0]
        peak[:, p] = pk[:, 0]
        area[:, p] = ar
    return flux, sky, sig, peak, area


def usable(args, mem_rgb, displacement_fields) -> Optional[str]:
    """None when --photometry-bayer can run, else the reason it cannot."""
    if mem_rgb.ndim != 4 or mem_rgb.shape[-1] != 3:
        return "needs 3-channel colour frames"
    pattern = getattr(args, "_session_bayer", None)
    if not pattern:
        return "no Bayer pattern known for this session (pre-debayered or mono input)"
    try:
        bayer_planes(pattern)
    except ValueError as exc:
        return str(exc)
    method = getattr(args, "debayer_method", "rcd")
    if method not in ("malvar", "rcd"):
        return (f"needs --debayer-method rcd or malvar (their output keeps each channel's "
                f"raw sample; '{method}' does not)")
    if displacement_fields is not None and any(f is not None for f in displacement_fields):
        return "not supported with --elastic-registration"
    return None
