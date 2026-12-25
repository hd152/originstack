"""Field check (``--field-check``): did anything in this field change?

One switch, no reference image needed. On the linear stack, with the stack's WCS:

* **Brightness changes.** Every star matched to Gaia DR3 is photometered (the ``--photometry``
  machinery, zero point and colour term per channel). A star whose three channels agree that it
  is brighter or fainter than Gaia says, by more than the field's own scatter allows, is listed,
  together with its VSX (AAVSO's variable star index) name and type when it has one. Stars with a
  Gaia neighbour inside the aperture are left out: the stack measures the blend, Gaia the parts.
  Known variables in the field are also listed with the magnitude measured tonight.
* **New sources.** Point sources detected in the stack with no Gaia counterpart, down to the
  depth Gaia was fetched complete to. Artifacts are dropped first: unlike a star's (sharpness,
  roundness), near a bright star's halo, or -- with the odd/even half-stacks -- not present in
  both halves (a cosmic ray, a satellite remnant, a hot pixel). What is left is checked against
  Pan-STARRS, SIMBAD and a survey image cut out at the position (CDS hips2fits): a source no
  catalogue lists and the survey image does not show is reported as a **possible new source**.
* **Solar-system objects.** Known asteroids and comets in the field at mid-session (IMCCE
  SkyBoT), matched to the moving-object tracks found in the aligned frames and to unmatched
  stack sources. A track no known object explains is reported as an **unidentified mover**.
  Each track's positions are measured on stacks along its motion (three time segments,
  ``moving_objects.segment_stacks``) against the Gaia-solved WCS, with a Gaia G magnitude, and
  written as an MPC ADES (PSV) report when the observer's name is given (``--mpc-observer``).
  Check it before sending: the MPC accepts only clear detections.

Writes ``<stem>_field_check.json``, ``<stem>_field_check.html`` (with your-stack / survey image
pairs for every candidate), ``<stem>_field_check.jpg`` (marked picture) and, with tracks,
``<stem>_mpc_ades.psv``. Network: Gaia, VizieR (VSX, Pan-STARRS), SIMBAD, SkyBoT and hips2fits,
sky coordinates only. Never alters the stack.

What a candidate is not: a confirmed discovery. The report says where to look and why; the
survey cutout beside your own picture is the first check, the MPC's NEO checker / TNS the next.
"""
from __future__ import annotations

import base64
import copy
import csv
import html
import json
import logging
import math
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.mpc_report import MIN_REPORTED
from src.utils import safe_print

_log = logging.getLogger("originstack")

# Brightness changes
VAR_MIN_SNR = 20.0          # in the G channel
VAR_MIN_DELTA = 0.15        # mag: below this a change is not reported, whatever its significance
VAR_SIGMA = 5.0             # times the combined scatter
# New sources
NEW_MIN_SNR = 10.0
DETECT_K = 5.0             # matched-filter detection threshold for the field's sources
WIDE_FACTOR = 1.3           # a change candidate this much wider than the stars is taken as extended
GAIA_DEEP_ROWS = 30000
GAIA_LIMIT_G = 20.7         # Gaia's own completeness limit, used when the cone was not truncated
MAX_CANDIDATES = 12         # checked against catalogues and survey images, brightest first
SHAPE_MAD = 4.0             # a candidate's sharpness/roundness within this many MADs of the stars'
BRIGHT_HALO_G = 12.0        # Gaia stars brighter than this exclude a halo around them
HALF_SNR = 3.0              # flux significance required in each half-stack
# Solar-system objects
SKYBOT_MATCH_ARCSEC = 15.0  # SkyBoT positions are geocentric; topocentric parallax is up to ~9"
PS1_DEC_MIN = -30.0
# WCS sanity check
WCS_CHECK_BRIGHT = 100      # brightest detections tested
WCS_CHECK_MIN = 20          # fewer bright detections than this: no verdict
WCS_MIN_AGREEMENT = 0.5     # share of them with a Gaia star within wcs_match_radius

_VSX_COLUMNS = ["Name", "Type", "max", "min", "Period", "RAJ2000", "DEJ2000"]
_PS1_COLUMNS = ["RAJ2000", "DEJ2000", "gmag", "rmag"]


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

def session_times_utc(final: Sequence[Any]) -> List[datetime]:
    """UTC start time of every frame with a usable DATE-OBS (``TIMEZONE`` applied)."""
    from src.utils import obs_time_utc_iso, parse_timestamp
    out = []
    for f in final:
        iso = obs_time_utc_iso(getattr(f, 'header', None) or {})
        dt = parse_timestamp(iso) if iso else None
        if dt is not None:
            out.append(dt)
    return out


def julian_date(dt: datetime) -> float:
    return 2440587.5 + (dt - datetime(1970, 1, 1)).total_seconds() / 86400.0


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------

def _kd(xy: np.ndarray):
    from scipy.spatial import cKDTree
    return cKDTree(xy) if len(xy) else None


def _nearest(tree, xy: np.ndarray, r: float) -> Tuple[np.ndarray, np.ndarray]:
    if tree is None or len(xy) == 0:
        return np.full(len(xy), np.inf), np.full(len(xy), -1)
    d, i = tree.query(xy, k=1, distance_upper_bound=r)
    return d, np.where(np.isfinite(d), i, -1)


def wcs_match_radius(fwhm: float) -> float:
    return max(2.0, 0.5 * fwhm)


def wcs_agreement(det_xy: np.ndarray, det_snr: np.ndarray, ref_xy: np.ndarray,
                  fwhm: float) -> Optional[float]:
    """Share of the WCS_CHECK_BRIGHT highest-SNR detections with a Gaia star (``ref_xy``,
    projected through the WCS) within ``wcs_match_radius``; None when too few to judge."""
    snr = np.asarray(det_snr, float)
    ok = np.isfinite(snr)
    if ok.sum() < WCS_CHECK_MIN or len(ref_xy) < WCS_CHECK_MIN:
        return None
    idx = np.flatnonzero(ok)[np.argsort(-snr[ok])][:WCS_CHECK_BRIGHT]
    d, _ = _nearest(_kd(np.asarray(ref_xy, float)), np.asarray(det_xy, float)[idx],
                    wcs_match_radius(fwhm))
    return float(np.isfinite(d).mean())


def _robust(x: np.ndarray) -> Tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 0.0
    med = float(np.median(x))
    return med, float(1.4826 * np.median(np.abs(x - med)))


# ---------------------------------------------------------------------------
# Brightness changes
# ---------------------------------------------------------------------------

def find_brightness_changes(rows: List[Dict[str, Any]], blended: np.ndarray
                            ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Stars whose measured R/G/B magnitudes all depart from Gaia's in the same direction.

    ``rows`` are ``photometry._photometer_matched`` rows (``mag_r``/``gaia_rp`` etc., each
    channel calibrated against its own Gaia band with a colour term, so a constant star sits at
    ~0 in every channel). The combined offset is the mean over channels; its scatter over the
    field (robust) is the yardstick, combined with the star's own photometric error."""
    pairs = (("r", "gaia_rp"), ("g", "gaia_g"), ("b", "gaia_bp"))
    n = len(rows)
    d = np.full((n, 3), np.nan)
    err = np.full(n, np.nan)
    snr = np.full(n, np.nan)
    for i, row in enumerate(rows):
        for c, (ch, cat) in enumerate(pairs):
            m = row.get(f"mag_{ch}")
            if m not in ("", None) and row.get(cat) is not None:
                d[i, c] = float(m) - float(row[cat])
        e = row.get("magerr_g")
        err[i] = float(e) if e not in ("", None) else np.nan
        s = row.get("snr_g")
        snr[i] = float(s) if s not in ("", None) else np.nan
    mean = np.nanmean(np.where(np.isfinite(d), d, np.nan), axis=1) if n else np.zeros(0)
    good = (np.isfinite(mean) & (snr >= VAR_MIN_SNR) & ~blended
            & np.array([not r.get("saturated") for r in rows], bool))
    centre, scatter = _robust(mean[good])
    stats = {"n_checked": int(good.sum()), "scatter_mag": scatter, "offset_mag": centre}
    out = []
    if good.sum() < 10 or scatter <= 0:
        return out, stats
    for i in np.flatnonzero(good):
        delta = float(mean[i] - centre)
        sig = math.hypot(scatter, err[i] if np.isfinite(err[i]) else 0.0)
        if abs(delta) < max(VAR_MIN_DELTA, VAR_SIGMA * sig):
            continue
        chans = d[i] - centre
        # a real change shows in every channel (at least half of it each, same direction); one
        # channel alone is a defect, a blend of different colours or a bad flat
        if not np.all(np.isfinite(chans)) or np.any(chans * np.sign(delta) < 0.5 * abs(delta)):
            continue
        row = rows[i]
        out.append({"source_id": row["source_id"], "x": row["x"], "y": row["y"],
                    "ra": row["ra_deg"], "dec": row["dec_deg"], "gaia_g": row["gaia_g"],
                    "measured_g": round(float(row["gaia_g"]) + delta, 3),
                    "delta_mag": round(delta, 3), "significance": round(abs(delta) / sig, 1),
                    "direction": "brighter" if delta < 0 else "fainter"})
    out.sort(key=lambda r: -abs(r["delta_mag"]))
    return out, stats


def blended_mask(match_xy: np.ndarray, match_g: np.ndarray, gaia_xy: np.ndarray,
                 gaia_g: np.ndarray, radius_px: float, flux_ratio: float = 0.1) -> np.ndarray:
    """True for a matched star with another Gaia source within ``radius_px`` holding at least
    ``flux_ratio`` of its flux."""
    out = np.zeros(len(match_xy), bool)
    if len(match_xy) == 0 or len(gaia_xy) == 0:
        return out
    tree = _kd(gaia_xy)
    for i, (xy, g) in enumerate(zip(match_xy, match_g)):
        for j in tree.query_ball_point(xy, radius_px):
            if np.hypot(*(gaia_xy[j] - xy)) < 0.5:
                continue                                     # itself
            if 10 ** (-0.4 * (gaia_g[j] - g)) >= flux_ratio:
                out[i] = True
                break
    return out


def broader_than_stars(lum: np.ndarray, cand_xy: np.ndarray, star_xy: np.ndarray,
                       factor: float = None) -> np.ndarray:
    """True for a candidate whose fitted profile is more than ``factor`` times as wide as the
    median of the field's stars (``star_xy``, up to 150 fitted the same way): a small galaxy
    that Gaia measures at its core while the aperture takes all of it, so it reads "brighter".
    Sunflower 2026-03-12: a G 17.1 "star" read 1.5 mag brighter at 4.9 px against 3.5 px."""
    from src.shared_stars import _gauss_fit
    factor = WIDE_FACTOR if factor is None else factor
    out = np.zeros(len(cand_xy), bool)
    if len(cand_xy) == 0 or len(star_xy) < 10:
        return out
    widths = [f[0] for f in (_gauss_fit(lum, x, y) for x, y in star_xy[:150]) if f]
    if len(widths) < 10:
        return out
    ref = float(np.median(widths))
    for i, (x, y) in enumerate(cand_xy):
        f = _gauss_fit(lum, x, y)
        out[i] = f is not None and f[0] > factor * ref
    return out


def flattened_cores(peak: np.ndarray, plateau_spread: float = 0.15, near: float = 0.6
                    ) -> np.ndarray:
    """True for stars near the stack's clipping ceiling. Saturated cores all stop at about the
    same peak (the frames' clip level, averaged), so the brightest peaks pile up: when the top
    five agree within ``plateau_spread``, every star whose peak reaches ``near`` x that level is
    flagged (a core that close to the ceiling has lost its top in some frames). No pile-up, no
    saturation, nothing flagged. Works without a SATURATE keyword (Origin stacks have none).

    Not from the catalogue flux (a star that faded has a low peak too) nor from the star's own
    peak-to-flux ratio (that follows the PSF width, which varies up to 1.5x across an Origin field)."""
    peak = np.asarray(peak, float)
    out = np.zeros(len(peak), bool)
    ok = np.isfinite(peak) & (peak > 0)
    if ok.sum() < 10:
        return out
    top = np.sort(peak[ok])[-5:]
    level = float(np.median(top))
    if (top[-1] - top[0]) > plateau_spread * level:
        return out
    out[ok] = peak[ok] >= near * level
    return out


def stack_depth(det_mag: np.ndarray, det_snr: np.ndarray) -> Optional[float]:
    """The stack's limiting magnitude (G, about SNR 5) from its own detections: the median
    magnitude of those at SNR 5-7, else the faintest few percent. None without a zero point."""
    m = np.asarray(det_mag, float)
    s = np.asarray(det_snr, float)
    ok = np.isfinite(m) & np.isfinite(s)
    near = ok & (s >= 5) & (s < 7)
    if near.sum() >= 5:
        return float(np.median(m[near]))
    if ok.sum() >= 20:
        return float(np.percentile(m[ok & (s >= 5)], 97)) if (ok & (s >= 5)).sum() >= 20 else None
    return None


def on_extended_light(sky: np.ndarray, sky_sigma: np.ndarray, n_sigma: float = 5.0) -> np.ndarray:
    """True for stars whose local sky (annulus median) sits far above the field's typical sky:
    on a galaxy or a bright nebula, where the annulus cannot remove the light under the star and
    its magnitude is wrong in a way that looks like a brightening."""
    sky = np.asarray(sky, float)
    ok = np.isfinite(sky)
    out = np.zeros(len(sky), bool)
    if ok.sum() < 10:
        return out
    med, spread = _robust(sky[ok])
    noise = float(np.nanmedian(sky_sigma)) if np.isfinite(sky_sigma).any() else 0.0
    out[ok] = sky[ok] > med + n_sigma * max(spread, noise, 1e-12)
    return out


# ---------------------------------------------------------------------------
# New sources
# ---------------------------------------------------------------------------

def unmatched_sources(det_xy: np.ndarray, det_snr: np.ndarray, det_shape: np.ndarray,
                      gaia_xy: np.ndarray, gaia_g: np.ndarray, shape: Tuple[int, int],
                      fwhm: float, edge: float, complete_mask: np.ndarray
                      ) -> Tuple[np.ndarray, Dict[str, int]]:
    """Indices of detections with no Gaia counterpart that look like stars and lie clear of
    bright-star halos and the frame edge. ``det_shape`` is (sharpness, roundness) per
    detection; ``complete_mask`` marks detections bright enough that Gaia would list them."""
    H, W = shape
    n = len(det_xy)
    counts = {"detections": n}
    if n == 0:
        return np.zeros(0, int), counts
    r_match = max(3.0, 1.0 * fwhm)
    d, _ = _nearest(_kd(gaia_xy), det_xy, r_match)
    matched = np.isfinite(d)
    inside = ((det_xy[:, 0] >= edge) & (det_xy[:, 0] < W - edge)
              & (det_xy[:, 1] >= edge) & (det_xy[:, 1] < H - edge))
    cand = ~matched & inside & (det_snr >= NEW_MIN_SNR) & complete_mask
    counts["unmatched"] = int((~matched & inside & (det_snr >= NEW_MIN_SNR)).sum())
    counts["beyond_gaia_depth"] = int((~matched & inside & (det_snr >= NEW_MIN_SNR)
                                       & ~complete_mask).sum())
    # shape like the matched stars
    ok_ref = matched & inside & (det_snr >= NEW_MIN_SNR)
    if ok_ref.sum() >= 10:
        for k in range(det_shape.shape[1]):
            med, mad = _robust(det_shape[ok_ref, k])
            if mad > 0:
                cand &= np.abs(det_shape[:, k] - med) <= SHAPE_MAD * mad
    counts["after_shape"] = int(cand.sum())
    # halos of bright stars
    bright = gaia_g < BRIGHT_HALO_G
    for (x, y), g in zip(gaia_xy[bright], gaia_g[bright]):
        r = fwhm * (3.0 + 2.0 * (BRIGHT_HALO_G - g))
        cand &= np.hypot(det_xy[:, 0] - x, det_xy[:, 1] - y) > r
    # a second detection on the wing of a matched star
    if matched.any():
        dm, _ = _nearest(_kd(det_xy[matched]), det_xy, 2.5 * fwhm)
        cand &= ~np.isfinite(dm) | (dm < 0.5)
    counts["after_halo"] = int(cand.sum())
    return np.flatnonzero(cand), counts


def in_both_halves(half_a: np.ndarray, half_b: np.ndarray, xy: np.ndarray,
                   r_ap: float, r_in: float, r_out: float) -> np.ndarray:
    """True where each half-stack alone shows the source at >= ``HALF_SNR`` (G channel)."""
    from src.photometry_core import aperture_photometry_batch
    if len(xy) == 0:
        return np.zeros(0, bool)
    ok = np.ones(len(xy), bool)
    for half in (half_a, half_b):
        flux, _sky, sig, _pk, area = aperture_photometry_batch(half, xy[:, 0], xy[:, 1],
                                                               r_ap, r_in, r_out)
        g = flux[:, 1] if flux.ndim == 2 and flux.shape[1] >= 2 else flux.ravel()
        s = sig[:, 1] if sig.ndim == 2 and sig.shape[1] >= 2 else sig.ravel()
        noise = s * np.sqrt(np.maximum(area, 1.0)) * math.sqrt(3.0)   # correlated-noise factor
        ok &= np.isfinite(g) & (g >= HALF_SNR * noise)
    return ok


def survey_for(dec: float) -> Tuple[str, str, str]:
    """(FITS HiPS, colour JPEG HiPS, label) of the survey to compare against at ``dec``."""
    if dec >= PS1_DEC_MIN:
        return "CDS/P/PanSTARRS/DR1/g", "CDS/P/PanSTARRS/DR1/color-z-zg-g", "Pan-STARRS1"
    return "CDS/P/DSS2/red", "CDS/P/DSS2/color", "DSS2"


def survey_shows_source(fits_bytes: Optional[bytes], core_arcsec: float, fov_arcsec: float
                        ) -> Optional[bool]:
    """Does a survey cutout centred on the position show a source there? A peak within
    ``core_arcsec`` of the centre above 5 robust sigmas of the cutout's outer ring. None when the
    cutout is missing or unreadable."""
    if not fits_bytes:
        return None
    try:
        import io

        from src import fits_file as fits
        with fits.open(io.BytesIO(fits_bytes)) as hl:
            img = np.asarray(hl[0].data, dtype=np.float64)
    except Exception:
        return None
    if img.ndim != 2 or not np.isfinite(img).any():
        return None
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - (h - 1) / 2.0, xx - (w - 1) / 2.0) * (fov_arcsec / w)
    ring = img[(r > 0.3 * fov_arcsec) & np.isfinite(img)]
    core = img[(r <= core_arcsec) & np.isfinite(img)]
    if ring.size < 20 or core.size == 0:
        return None
    med, sig = _robust(ring)
    if sig <= 0:
        sig = float(np.std(ring)) or 1e-9
    return bool((core.max() - med) / sig >= 5.0)


def classify_candidate(gaia_hit: bool, ps1_rows: Optional[int], simbad: Optional[Tuple[str, str]],
                       survey_present: Optional[bool]) -> Tuple[str, str]:
    """(class, note) for a candidate from the outside checks. ``None`` inputs = not checked."""
    if gaia_hit:
        return "known", "in Gaia"
    if simbad is not None and simbad[1] and ('SN' in simbad[1] or simbad[1] in ('No*', 'NL*', 'CV*')):
        return "known_transient", f"SIMBAD: {simbad[0]} ({simbad[1]})"
    if ps1_rows:
        return "known", "in Pan-STARRS (not in Gaia: a galaxy or a faint star)"
    if survey_present is True:
        note = "shown by the survey image but in no catalogue checked"
        if simbad is not None and simbad[0]:
            note += f"; on {simbad[0]} ({simbad[1]})"
        return "uncatalogued", note
    if survey_present is False and (ps1_rows == 0 or ps1_rows is None):
        note = "in no catalogue checked and not in the survey image"
        if simbad is not None and simbad[0]:
            note += f"; on/near {simbad[0]} ({simbad[1]})"
        return "new", note
    return "unchecked", "the outside checks could not be made"


# ---------------------------------------------------------------------------
# Solar-system objects and movers
# ---------------------------------------------------------------------------

def match_solar_system(objs: List[Dict[str, Any]], wcs, shape: Tuple[int, int],
                       tracks_xy: np.ndarray, sources_xy: np.ndarray, scale_arcsec: float,
                       limit_mag: Optional[float]) -> List[Dict[str, Any]]:
    """Project SkyBoT objects onto the stack and say for each whether a track (``tracks_xy``:
    each track's position at mid-session) or a stack source lies at its position."""
    H, W = shape
    out = []
    if not objs:
        return out
    ra = np.array([o['ra'] for o in objs])
    dec = np.array([o['dec'] for o in objs])
    try:
        x, y = wcs.all_world2pix(ra, dec, 0)
    except Exception:
        return out
    r_px = SKYBOT_MATCH_ARCSEC / max(scale_arcsec, 1e-6)
    t_tree, s_tree = _kd(tracks_xy), _kd(sources_xy)
    for o, xi, yi in zip(objs, x, y):
        if not (0 <= xi < W and 0 <= yi < H):
            continue
        rec = dict(o, x=float(xi), y=float(yi))
        dt, it = _nearest(t_tree, np.array([[xi, yi]]), r_px)
        ds, _ = _nearest(s_tree, np.array([[xi, yi]]), r_px)
        if np.isfinite(dt[0]):
            rec['seen'], rec['track'] = 'track', int(it[0]) + 1
        elif np.isfinite(ds[0]):
            rec['seen'] = 'in stack'
        elif limit_mag is not None and o.get('v_mag') is not None and o['v_mag'] > limit_mag:
            rec['seen'] = 'too faint'
        else:
            rec['seen'] = 'not found'
        out.append(rec)
    out.sort(key=lambda r: (r.get('v_mag') if r.get('v_mag') is not None else 99))
    return out


MPC_MIN_SNR = 8.0            # a segment's detection must be this clear to be reported
MAG_COLOUR_ALLOWANCE = 0.05  # mag: the asteroid's unknown colour against the colour-term fit
BLEND_PEAK_FRAC = 0.5       # anything around the aperture above this share of the object's peak


def measure_segment(image: np.ndarray, fwhm: float, ap_radius: float, r_in: float,
                    r_out: float) -> Optional[Dict[str, float]]:
    """Position and G-channel flux of the object at the centre of a segment stack
    (``moving_objects.segment_stacks``: object fixed at the window centre).

    Gaussian-weighted centroid (sigma = the stars' PSF sigma) on the channel mean, sky from an
    annulus, iterated from the centre. Returns ``dx``/``dy`` (offset from the centre, px),
    ``flux_g``, ``snr`` (the field check's aperture SNR, as for the stack's own sources) or
    None when nothing is there, the window is too small for the apertures, or the ring just
    outside the aperture (half an FWHM wide, where the object's own light has faded) rises
    above ``BLEND_PEAK_FRAC`` of the object's peak: a neighbour or a star's smear is then
    spilling into the aperture and would pull the position and flux."""
    from src.photometry_core import aperture_photometry_batch
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape[:2]
    cx0, cy0 = (w - 1) / 2.0, (h - 1) / 2.0
    if r_out + 2 > min(cx0, cy0):
        return None
    lum = img.mean(axis=2) if img.ndim == 3 else img
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx0, yy - cy0)
    ann = (rr >= r_in) & (rr <= r_out)
    sky = float(np.median(lum[ann]))
    sig = max(float(fwhm) / 2.3548, 0.5)
    cx, cy = cx0, cy0
    for _ in range(20):
        wgt = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig))
        wgt *= np.clip(lum - sky, 0, None)
        wgt[np.hypot(xx - cx, yy - cy) > 3 * sig] = 0
        tot = float(wgt.sum())
        if tot <= 0:
            return None
        nx, ny = float((wgt * xx).sum() / tot), float((wgt * yy).sum() / tot)
        done = abs(nx - cx) < 1e-3 and abs(ny - cy) < 1e-3
        cx, cy = nx, ny
        if done:
            break
    if np.hypot(cx - cx0, cy - cy0) > max(float(fwhm), 2.0):
        return None                                  # drifted onto something else
    # a star's smear (or another source) near the object biases the centroid: leave it out
    rc = np.hypot(xx - cx, yy - cy)
    peak = float(np.max(lum[rc <= max(1.0, 0.5 * float(fwhm))])) - sky
    ring = (rc > ap_radius) & (rc <= ap_radius + 0.5 * float(fwhm))
    if peak <= 0 or float(np.max(lum[ring])) - sky > BLEND_PEAK_FRAC * peak:
        return None
    img3 = img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
    flux, _sky, sg, _pk, area = aperture_photometry_batch(img3, np.array([cx]), np.array([cy]),
                                                          float(ap_radius), r_in, r_out)
    fg = float(flux[0, 1])
    snr = fg / max(float(sg[0, 1]) * math.sqrt(max(float(area[0]), 1.0)) * math.sqrt(3.0), 1e-12)
    return {'dx': cx - cx0, 'dy': cy - cy0, 'flux_g': fg, 'snr': snr}


def astrometric_rms_arcsec(det_xy: np.ndarray, det_snr: np.ndarray, gaia_xy: np.ndarray,
                           scale_arcsec: float, fwhm: float) -> Optional[float]:
    """Per-axis rms (arcsec) of bright detections about their Gaia positions through the stack's
    WCS: the systematic part of every reported position's uncertainty. None with < 10 pairs."""
    if len(det_xy) == 0 or len(gaia_xy) == 0:
        return None
    bright = np.asarray(det_snr) >= 30
    d, i = _nearest(_kd(gaia_xy), det_xy[bright], max(1.0, 0.5 * fwhm))
    ok = np.isfinite(d)
    if ok.sum() < 10:
        return None
    off = det_xy[bright][ok] - gaia_xy[i[ok]]
    off = off - np.median(off, axis=0)
    mad = 1.4826 * np.median(np.abs(off), axis=0)
    return float(np.sqrt(np.mean(mad ** 2))) * scale_arcsec


def segment_observations(segments: Sequence[Dict[str, Any]], core: Tuple[int, int], wcs,
                         t0: datetime, fwhm: float, apertures: Tuple[float, float, float],
                         scale_arcsec: float, astro_rms_arcsec: Optional[float],
                         zp_g: Optional[float], kx: float, zp_err: float,
                         min_snr: float = MPC_MIN_SNR) -> List[Dict[str, Any]]:
    """MPC observations of one track: a measured position (and G magnitude) per segment stack
    whose detection reaches ``min_snr``. ``t0`` is the UTC start of the session's first
    frame; times are mid-exposure (the segment's mean frame start + half a frame's exposure).
    ``core`` offsets aligned-frame pixels onto the stack's grid."""
    out = []
    for seg in segments:
        m = measure_segment(seg['image'], fwhm, *apertures)
        if m is None or m['snr'] < min_snr:
            continue
        x = seg['x_pred'] + m['dx'] + core[1]
        y = seg['y_pred'] + m['dy'] + core[0]
        try:
            ra, dec = (float(v[0]) for v in wcs.all_pix2world(np.array([x]), np.array([y]), 0))
        except Exception:
            continue
        exp_s = seg.get('exp_s')
        half_frame_s = (exp_s / seg['n_frames'] / 2.0) if exp_s else 0.0
        centroid = (fwhm / 2.3548) / m['snr'] * scale_arcsec * math.sqrt(2.0)
        rms = math.hypot(centroid, astro_rms_arcsec if astro_rms_arcsec is not None else 0.3)
        mag = rms_mag = None
        if zp_g is not None and m['flux_g'] > 0:
            mag = -2.5 * math.log10(m['flux_g']) - kx + zp_g
            rms_mag = math.sqrt((1.0857 / m['snr']) ** 2 + zp_err ** 2 + MAG_COLOUR_ALLOWANCE ** 2)
        out.append({'time': t0 + timedelta(minutes=float(seg['t_min']), seconds=half_frame_s),
                    'x': float(x), 'y': float(y), 'ra': ra, 'dec': dec, 'rms_arcsec': rms,
                    'snr': m['snr'], 'mag': mag, 'rms_mag': rms_mag, 'n_frames': seg['n_frames'],
                    'exp_s': exp_s})
    return out


FWHM_DISAGREE = 1.25    # the stack's measured star width against the frames' own


def segment_apertures(gm, final: Sequence[Any]) -> Tuple[float, Tuple[float, float, float], bool]:
    """(star FWHM, (aperture, ring inner, ring outer) radii, same as the zero point's) for
    measuring segment stacks. The photometry's own, unless its star width is far above the
    frames' (nebulosity does that: 18.5 px among 6.6 px stars on the Pleiades 2025-12-09, a
    30 px aperture that no segment window holds); then radii from the frames' width, and no
    magnitudes, since the zero point belongs to the other aperture."""
    fw = [float((getattr(f, 'metrics', None) or {}).get('fwhm') or 0) for f in final]
    fw = [v for v in fw if v > 0]
    own = float(np.median(fw)) if fw else None
    if own is None or float(gm.fwhm) <= FWHM_DISAGREE * own:
        return float(gm.fwhm), (float(gm.ap_radius), float(gm.r_in), float(gm.r_out)), True
    ap = max(3.0, float(round(1.6 * own)))              # photometry.match_gaia_field's rules
    r_in = max(ap + 3.0, float(round(2.2 * own)))
    return own, (ap, r_in, r_in + max(5.0, float(round(2.0 * own)))), False


def _add_known(movers: List[Dict[str, Any]], sso: List[Dict[str, Any]], cut: Dict[str, Any],
               core: Tuple[int, int], wcs, fwhm: float, apertures: Tuple[float, float, float],
               scale: float, gaia_xy: np.ndarray, gaia_g: np.ndarray,
               zp_g: Optional[float], kx: float, zp_err: float, astro_rms: Optional[float],
               mid: datetime) -> None:
    """Measure the known asteroids stacked along their predicted paths in Phase 3
    (``known_asteroids``): each one seen joins ``movers``, and its ``sso`` record says so (or,
    in ``why``, what kept it from being measured)."""
    from src import known_asteroids as ka

    def observe(segments, min_snr):
        return segment_observations(segments, core, wcs, cut['t0'], fwhm, apertures, scale,
                                    astro_rms, zp_g, kx, zp_err, min_snr)
    by_name = {(o.get('number'), o['name']): o for o in sso}
    for r in ka.measure(cut, observe, core, fwhm, scale, gaia_xy, gaia_g):
        o = by_name.get((r['object'].get('number'), r['object']['name']))
        if o is None or o.get('seen') == 'track':
            continue
        if not r['observations']:
            o['why'] = r['why']
            continue
        k, t = len(movers) + 1, r['track']
        o['seen'], o['track'] = 'track', k
        x, y = float(t['x0'] + core[1]), float(t['y0'] + core[0])
        ra, dec = (float(v[0]) for v in wcs.all_pix2world(np.array([x]), np.array([y]), 0))
        movers.append({
            'track': k, 'x': x, 'y': y, 'ra': ra, 'dec': dec,
            'speed_arcsec_min': math.hypot(t['vx'], t['vy']) * scale, 'rms_px': None,
            'n_frames': cut['n_frames'], 'guided': True,
            'identified': f"{o.get('number') or ''} {o['name']}".strip(), 'number': o.get('number'),
            'class': o.get('class'), 'v_mag': o.get('v_mag'),
            'designation': None if o.get('number') else o['name'],
            'trk_sub': f"OS{mid.strftime('%y%j')[-4:]}{k:02d}", 'observations': r['observations']})


def mpc_telescope(args) -> Optional[Dict[str, Any]]:
    """The ADES telescope block for this session's camera (``args._camera``), from its camera
    profile's ``telescope`` entry. None for a camera without one."""
    cam = getattr(args, '_camera', None) or {}
    model = cam.get('model') if isinstance(cam, dict) else None
    if not model:
        return None
    from src.camera_profile import load_profile
    prof = load_profile(model) or {}
    tel = prof.get('telescope')
    return dict(tel) if tel else None


def mpc_times_ok(args) -> bool:
    """False for a camera whose frame times cannot be reported: DWARF headers hold the phone's
    local time, with no zone, at the *end* of the exposure (dev-notes/camera-profile.md)."""
    cam = getattr(args, '_camera', None) or {}
    return not str(cam.get('model') or '').upper().startswith('DWARF')


def _sig2(x: float) -> str:
    """An uncertainty with two significant figures (ADES: more than two may be rejected)."""
    x = min(max(float(x), 1e-4), 99.0)
    return f"{x:.2g}" if x >= 1 else f"{float(f'{x:.2g}'):.{max(1, 1 - int(math.floor(math.log10(x))))}f}"


def _decimals(sigma: float, lo: int, hi: int) -> int:
    """Digits after the point for a value with uncertainty ``sigma`` (same unit): ADES's
    ``CEILING(1 - LOG10(SIGMA))``."""
    return int(min(hi, max(lo, math.ceil(1 - math.log10(max(sigma, 1e-12))))))


def write_ades_psv(path: str, movers: List[Dict[str, Any]], mpc_code: Optional[str],
                   observer: str, measurer: Optional[str], telescope: Dict[str, Any],
                   site: Optional[str] = None) -> None:
    """An MPC ADES (version 2022, what the IAU schema accepts) PSV report of the movers'
    measured positions.

    ``observer`` is the submitter and observer, ``measurer`` (default: the observer) the
    measurer, in the MPC's "initials + surname" form. ``telescope``: ``design``,
    ``aperture_m``, ``detector`` and optionally ``f_ratio`` (camera profile). Without
    ``mpc_code`` the code is ``XXX``, the MPC's placeholder for an observatory-code request;
    ``site`` is the site comment such a request must hold (``mpc_report.site_line``).
    Precision follows the ADES rules: uncertainties to two significant figures, positions
    and magnitudes to about one digit beyond them; ``mode`` CMO (CMOS), note K (stacked)."""
    code = (mpc_code or 'XXX').strip().upper()[:4]
    lines = [
        "# version=2022",
        "# observatory",
        f"! mpcCode {code}",
        "# submitter",
        f"! name {observer}",
        "# observers",
        f"! name {observer}",
        "# measurers",
        f"! name {measurer or observer}",
        "# telescope",
        f"! design {telescope['design']}",
        f"! aperture {telescope['aperture_m']:g}",
        f"! detector {telescope['detector']}",
    ]
    if telescope.get('f_ratio'):
        lines.append(f"! fRatio {telescope['f_ratio']:g}")
    lines += ["# software", "! astrometry OriginStack", "! objectDetection OriginStack",
              "# comment",
              "! line Positions measured on stacks along each track (note K); Gaia DR3 reference."]
    if site:
        lines.append(f"! line {site}")
    elif code == 'XXX':
        # ADES comment lines hold at most 100 characters
        lines += ["! line XXX: for an observatory-code request, add the site line the MPC asks for",
                  "! line (Long., Lat., Alt., source) and report numbered NEOs only."]
    lines.append("permID |provID     |trkSub  |mode|stn |obsTime               |ra          |"
                 "dec         |rmsRA|rmsDec|astCat|mag  |rmsMag|band|photCat|exp |notes|remarks")
    for m in movers:
        perm = (m.get('number') or '')[:7]
        prov = '' if perm else (m.get('designation') or '')[:11]
        trk = m['trk_sub'][:8]
        for ob in m['observations']:
            ts = ob['time'].strftime('%Y-%m-%dT%H:%M:%S.') + f"{ob['time'].microsecond // 100000:01d}Z"
            rms = _sig2(ob['rms_arcsec'])
            dp = _decimals(float(rms) / 3600.0, 4, 7)
            ra = round(ob['ra'], dp) % 360.0           # 359.9999997 must not print as 360.0
            mag = rmag = band = pcat = ''
            if ob.get('mag') is not None and math.isfinite(ob['mag']):
                rmag = _sig2(ob['rms_mag'])
                mag = f"{ob['mag']:.{_decimals(float(rmag), 1, 3)}f}"
                band, pcat = 'G', 'Gaia3'
            exp = f"{ob['exp_s']:.0f}" if ob.get('exp_s') else ''
            lines.append(f"{perm:<7}|{prov:<11}|{trk:<8}|CMO |{code:<4}|{ts:<22}|"
                         f"{ra:<12.{dp}f}|{ob['dec']:<+12.{dp}f}|{rms:<5}|{rms:<6}|Gaia3 |"
                         f"{mag:<5}|{rmag:<6}|{band:<4}|{pcat:<7}|{exp:<4}|K    |{m.get('remark', '')}")
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Outside lookups (each returns None when it could not be made)
# ---------------------------------------------------------------------------

def _gaia_deep(ra0, dec0, radius):
    from src.net_query import gaia_cone_search
    t = gaia_cone_search(ra0, dec0, min(radius, 2.0), ["source_id", "ra", "dec", "phot_g_mean_mag"],
                         max_rows=GAIA_DEEP_ROWS, require_not_null=["phot_g_mean_mag"])
    if t is None:
        return None
    g = np.asarray(t["phot_g_mean_mag"], float)
    complete = (float(np.nanmax(g)) if len(t) >= GAIA_DEEP_ROWS and len(g) else GAIA_LIMIT_G)
    return t, complete


def _vsx(ra0, dec0, radius):
    from src.net_query import vizier_cone_search
    return vizier_cone_search(ra0, dec0, radius, "B/vsx/vsx", _VSX_COLUMNS, max_rows=3000,
                              order_by="max")


def _ps1_count(ra, dec, radius_arcsec=3.0) -> Optional[int]:
    if dec < PS1_DEC_MIN:
        return None
    from src.net_query import vizier_cone_search
    t = vizier_cone_search(ra, dec, radius_arcsec / 3600.0, "II/349/ps1", _PS1_COLUMNS, max_rows=5)
    return None if t is None else len(t)


def _simbad_near(ra, dec, radius_arcsec=6.0) -> Optional[Tuple[str, str]]:
    from src.net_query import simbad_cone_search
    t = simbad_cone_search(ra, dec, radius_arcsec / 3600.0)
    if t is None:
        return None
    if len(t) == 0:
        return ("", "")
    return (str(t["main_id"][0]), str(t["otype"][0]))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _stamp_from_preview(preview: Optional[np.ndarray], x: float, y: float, half: int,
                        out_px: int = 128) -> Optional[bytes]:
    if preview is None:
        return None
    try:
        import io

        from PIL import Image
        H, W = preview.shape[:2]
        x0, y0 = int(round(x)) - half, int(round(y)) - half
        crop = np.zeros((2 * half, 2 * half, 3), np.uint8)
        xs, ys = max(0, x0), max(0, y0)
        xe, ye = min(W, x0 + 2 * half), min(H, y0 + 2 * half)
        if xe <= xs or ye <= ys:
            return None
        crop[ys - y0:ye - y0, xs - x0:xe - x0] = preview[ys:ye, xs:xe, :3]
        im = Image.fromarray(crop).resize((out_px, out_px), Image.NEAREST)
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=88)
        return buf.getvalue()
    except Exception:
        return None


def _img_tag(data: Optional[bytes], alt: str) -> str:
    if not data:
        return f'<div class="nostamp">{html.escape(alt)}<br>unavailable</div>'
    return (f'<img alt="{html.escape(alt)}" width="128" height="128" '
            f'src="data:image/jpeg;base64,{base64.b64encode(data).decode()}">')


def write_html(path: str, res: Dict[str, Any]) -> None:
    def coord(ra, dec):
        return f"{ra:.5f}, {dec:+.5f}"
    css = """
:root{--bg:#fff;--fg:#1b1f24;--muted:#5b6470;--line:#d8dde3;--card:#f5f7f9;--warn:#b35900;--ok:#1d6fbf}
@media (prefers-color-scheme:dark){:root{--bg:#121417;--fg:#e6e8eb;--muted:#9aa3ad;--line:#2c3138;
--card:#1b1f24;--warn:#ff9d3c;--ok:#6fb3ff}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0;padding:16px}
main{max-width:980px;margin:auto}h1{font-size:22px}h2{font-size:18px;margin-top:28px;
border-bottom:1px solid var(--line);padding-bottom:4px}.muted{color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid var(--line);
padding:4px 6px;text-align:left;vertical-align:top}.card{background:var(--card);border-radius:8px;
padding:10px;margin:10px 0;display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start}
.card img,.nostamp{width:128px;height:128px;border-radius:4px}.nostamp{display:flex;
align-items:center;justify-content:center;text-align:center;border:1px dashed var(--line);
color:var(--muted);font-size:12px}.tag{font-weight:600}.new{color:var(--warn)}.wrap{overflow-x:auto}
"""
    s = res['summary']
    parts = [f"<!doctype html><html lang=en><head><meta charset=utf-8>"
             f"<meta name=viewport content='width=device-width,initial-scale=1'>"
             f"<title>Field check</title><style>{css}</style></head><body><main>",
             f"<h1>Field check: {html.escape(res.get('target') or 'this field')}</h1>",
             f"<p class=muted>Centre {coord(res['field']['ra'], res['field']['dec'])} deg, "
             f"mid-session {html.escape(res.get('mid_utc') or 'unknown')} UTC. "
             "A candidate is where to look, not a confirmed discovery.</p>",
             "<ul>",
             f"<li><b>{s['new']}</b> possible new source(s), {s['uncatalogued']} uncatalogued</li>",
             f"<li><b>{s['changes']}</b> star(s) brighter or fainter than Gaia</li>",
             f"<li><b>{s['movers']}</b> moving object(s), {s['unidentified_movers']} not identified</li>",
             f"<li>{s['known_sso']} known asteroid(s)/comet(s) in the field</li>",
             "</ul>"]
    cands = res['new_sources']
    if cands:
        parts.append("<h2>Sources no catalogue explains</h2>")
        for c in cands:
            cls = 'new' if c['class'] == 'new' else ''
            parts.append(
                f"<div class=card>{_img_tag(c.get('_stamp_own'), 'your stack')}"
                f"{_img_tag(c.get('_stamp_survey'), res.get('survey', 'survey'))}"
                f"<div><div class='tag {cls}'>{html.escape(c['class'].replace('_', ' '))}</div>"
                f"RA, Dec {coord(c['ra'], c['dec'])}<br>x {c['x']:.0f}, y {c['y']:.0f} px<br>"
                f"about G {c['mag']:.1f}, SNR {c['snr']:.0f}<br>"
                f"<span class=muted>{html.escape(c['note'])}</span></div></div>")
    if res['brightness_changes']:
        parts.append("<h2>Brightness changes against Gaia</h2><div class=wrap><table><tr>"
                     "<th>Gaia DR3</th><th>RA, Dec</th><th>Gaia G</th><th>tonight</th>"
                     "<th>change</th><th>VSX</th></tr>")
        for v in res['brightness_changes']:
            parts.append(f"<tr><td>{v['source_id']}</td><td>{coord(v['ra'], v['dec'])}</td>"
                         f"<td>{v['gaia_g']:.2f}</td><td>{v['measured_g']:.2f}</td>"
                         f"<td>{v['delta_mag']:+.2f} ({v['significance']:.0f}&sigma;)</td>"
                         f"<td>{html.escape(v.get('vsx') or '')}</td></tr>")
        parts.append("</table></div>")
    if res['known_variables']:
        parts.append("<h2>Known variables measured</h2><div class=wrap><table><tr><th>VSX</th>"
                     "<th>type</th><th>range</th><th>tonight (G)</th></tr>")
        for v in res['known_variables']:
            parts.append(f"<tr><td>{html.escape(v['name'])}</td><td>{html.escape(v['type'])}</td>"
                         f"<td>{html.escape(v['range'])}</td><td>{v['measured_g']:.2f}</td></tr>")
        parts.append("</table></div>")
    if res['movers'] or res['solar_system']:
        parts.append("<h2>Moving objects</h2><div class=wrap><table><tr><th>track</th>"
                     "<th>identified as</th><th>speed</th><th>at mid-session</th></tr>")
        for m in res['movers']:
            parts.append(f"<tr><td>#{m['track']}</td><td>{html.escape(m.get('identified') or 'unidentified')}"
                         f"</td><td>{m['speed_arcsec_min']:.2f}\"/min</td>"
                         f"<td>{coord(m['ra'], m['dec'])}</td></tr>")
        parts.append("</table></div>")
        if res['solar_system']:
            parts.append("<p class=muted>Known objects in the field (SkyBoT): " + ", ".join(
                html.escape(f"{o['name']} V{o['v_mag']:.1f} ({o['seen']})" if o.get('v_mag') is not None
                            else f"{o['name']} ({o['seen']})") for o in res['solar_system'][:25]) + "</p>")
    parts.append("<h2>How this was checked</h2><p class=muted>" + html.escape(res['method']) + "</p>")
    parts.append("</main></body></html>")
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write("\n".join(parts))


def _marked_picture(preview: np.ndarray, res: Dict[str, Any]) -> Optional[np.ndarray]:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None
    im = Image.fromarray(np.ascontiguousarray(preview[..., :3]))
    dr = ImageDraw.Draw(im)
    r = max(10, int(min(preview.shape[:2]) / 80))
    lw = max(2, r // 6)

    def ring(x, y, col, label):
        dr.ellipse([x - r, y - r, x + r, y + r], outline=col, width=lw)
        dr.text((x + r + 3, y - r), label, fill=col)
    for c in res['new_sources']:
        if c['class'] in ('new', 'uncatalogued', 'known_transient'):
            ring(c['x'], c['y'], (255, 140, 20), 'new?' if c['class'] == 'new' else c['class'][:12])
    for v in res['brightness_changes']:
        ring(v['x'], v['y'], (255, 220, 0), f"{v['delta_mag']:+.1f}")
    for m in res['movers']:
        ring(m['x'], m['y'], (80, 220, 120), m.get('identified') or f"mover {m['track']}")
    return np.asarray(im)


def markers_for(res: Dict[str, Any], movers: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The findings as viewer markers: {'x', 'y' (real-picture px), 'kind', 'label' (a few
    words, drawn beside the ring), 'detail' (the tooltip), optional 'track' [(x, y), ...]}.

    Kinds: ``new`` (no catalogue lists it, the survey image does not show it), ``uncatalogued``,
    ``known_transient``, ``brighter``/``fainter`` (against Gaia), ``mover`` (a track through the
    frames, identified or not) and ``asteroid`` (a known object SkyBoT puts in the field that no
    track matched: where it should be, and why it was not seen)."""
    out: List[Dict[str, Any]] = []

    def pos(ra, dec):
        return f"RA {ra:.5f}  Dec {dec:+.5f}"
    for c in res['new_sources']:
        if c['class'] not in ('new', 'uncatalogued', 'known_transient'):
            continue
        label = {'new': 'new source?', 'uncatalogued': 'uncatalogued',
                 'known_transient': 'known transient'}[c['class']]
        mag = f"about G {c['mag']:.1f}, " if np.isfinite(c.get('mag', np.nan)) else ''
        out.append({'x': c['x'], 'y': c['y'], 'kind': c['class'], 'label': label,
                    'detail': f"{label}: {mag}SNR {c['snr']:.0f}\n{c['note']}\n{pos(c['ra'], c['dec'])}"})
    for v in res['brightness_changes']:
        name = v.get('vsx') or f"Gaia DR3 {v['source_id']}"
        out.append({'x': v['x'], 'y': v['y'], 'kind': v['direction'],
                    'label': f"{v['delta_mag']:+.1f} mag",
                    'detail': f"{v['direction']} than Gaia: G {v['gaia_g']:.2f} -> {v['measured_g']:.2f} "
                              f"({v['significance']:.0f} sigma)\n{name}\n{pos(v['ra'], v['dec'])}"})
    for m in movers:
        obs = m.get('observations') or []
        name = m.get('identified') or f"unidentified mover #{m['track']}"
        mk = {'x': m['x'], 'y': m['y'], 'kind': 'mover', 'label': name,
              'detail': f"{name}: moving {m['speed_arcsec_min']:.2f}\"/min, "
                        + ("measured on stacks along its predicted path" if m.get('guided')
                           else f"seen in {m['n_frames']} frames")
                        + f"\n{pos(m['ra'], m['dec'])} at mid-session"
                        + ("" if m.get('identified') else "\nnot a known object: check the MPC report")}
        if len(obs) >= 2:
            mk['track'] = [(o['x'], o['y']) for o in obs]
        out.append(mk)
    for o in res['solar_system']:
        if o.get('seen') == 'track':
            continue                                     # drawn with its track
        v = f" V{o['v_mag']:.1f}" if o.get('v_mag') is not None else ''
        why = {'in stack': 'a source at its position in the stack',
               'too faint': 'too faint for this stack', 'not found': 'not found at its position'}
        short = {'too faint': ' (too faint)', 'not found': ' (not seen)'}.get(o.get('seen'), '')
        out.append({'x': o['x'], 'y': o['y'], 'kind': 'asteroid', 'label': f"{o['name']}{v}{short}",
                    'detail': f"known asteroid {o.get('number') or ''} {o['name']}{v} ({o.get('class', '')})"
                              f"\npredicted position: {why.get(o.get('seen'), o.get('seen', ''))}"
                              + (f"\nnot measured: {o['why']}" if o.get('why') else "")})
    return out


def format_summary(res: Dict[str, Any]) -> str:
    s = res['summary']
    lines = [f"  Field check: {s['new']} possible new source(s), {s['uncatalogued']} uncatalogued; "
             f"{s['changes']} brightness change(s) against Gaia; {s['movers']} mover(s) "
             f"({s['unidentified_movers']} unidentified); {s['known_sso']} known asteroid(s) in the field"]
    for c in res['new_sources']:
        if c['class'] in ('new', 'uncatalogued', 'known_transient'):
            lines.append(f"    {c['class']:<15} RA {c['ra']:.5f} Dec {c['dec']:+.5f}  G~{c['mag']:.1f}  "
                         f"SNR {c['snr']:.0f}  {c['note']}")
    for v in res['brightness_changes'][:10]:
        lines.append(f"    {v['direction']:<15} Gaia DR3 {v['source_id']}  G {v['gaia_g']:.2f} -> "
                     f"{v['measured_g']:.2f} ({v['significance']:.0f} sigma)"
                     + (f"  [{v['vsx']}]" if v.get('vsx') else ""))
    for m in res['movers']:
        lines.append(f"    mover #{m['track']:<8} {m.get('identified') or 'unidentified'}  "
                     f"{m['speed_arcsec_min']:.2f}\"/min  RA {m['ra']:.5f} Dec {m['dec']:+.5f}"
                     + ("  (along its predicted path)" if m.get('guided') else ""))
    for n in res['notes']:
        lines.append(f"    note: {n}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_METHOD = ("Stars matched to Gaia DR3 were photometered on the linear stack (aperture, zero point "
           "and colour term per channel). Blends, stars whose core reaches the stack's clipping ceiling "
           "and stars on a galaxy or nebula are left out; a star is listed when all three channels move the same "
           "way by more than max(0.15 mag, 5x the field's scatter combined with its own error). "
           "New sources are stack detections at SNR >= 10 with no Gaia DR3 counterpart, down to the "
           "magnitude the Gaia query was complete to, shaped like the field's stars, clear of "
           "bright-star halos and present in both odd/even half-stacks; each was then looked up in "
           "Pan-STARRS DR1 and SIMBAD and compared with a survey cutout (CDS hips2fits). Moving "
           "objects are straight constant-speed tracks through the aligned frames, and known "
           "asteroids to V 18 measured on stacks along the path IMCCE SkyBoT predicts: one is listed "
           "when it lies within 3 arcsec of its prediction and moves with it through the session. "
           "SkyBoT's positions are geocentric; they are shifted to the observing site when the "
           "session records it.")
_SURVEY_METHOD = (" With a Pan-STARRS1 g image of the whole field (north of Dec -30), new sources were "
                  "found differently: smooth light (sky, a galaxy's disk) was removed from the stack's "
                  "G channel and from the survey image, and every source at SNR >= 10 that is not a "
                  "Gaia star and is at least 3x brighter than a brightness curve fitted to the "
                  "field's own sources predicts from the survey was a candidate, before the shape, "
                  "halo and half-stack tests. This finds a new source on a galaxy, which the "
                  "catalogue route cannot.")


def run_field_check(linear: np.ndarray, header, args, output_path: str, final: Sequence[Any],
                    preview: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
    """Run the field check on the linear (H, W, 3) stack whose WCS is in ``header``."""
    from src.photometry import _photometer_matched, match_gaia_field
    from src.photometry_core import _celestial_wcs, _field_centre_and_radius, _pixel_coords
    img = np.ascontiguousarray(np.asarray(linear, dtype=np.float64))
    H, W = img.shape[:2]
    centre = _field_centre_and_radius(header, img.shape)
    if centre is None:
        safe_print("  Field check: no WCS (needs a session solve or --plate-solve) -- skipped")
        return None
    ra0, dec0, radius, scale = centre
    wcs = _celestial_wcs(header)
    notes: List[str] = []
    times = session_times_utc(final)
    mid = (min(times) + (max(times) - min(times)) / 2) if times else None

    # -- Gaia photometry of the field (zero point, FWHM, apertures)
    gm = match_gaia_field(img, header)
    if gm is None:
        safe_print("  Field check: could not match the field to Gaia (offline, no stars, or a "
                   "bad WCS) -- skipped")
        return None
    pargs = copy.copy(args)
    pargs.photometry_color_terms = True
    phot = _photometer_matched(gm, img, header, pargs, getattr(args, '_session_info', None))
    if phot is None:
        safe_print("  Field check: zero-point fit failed -- skipped")
        return None
    rows = phot['rows']
    zp_g = phot['fit'].get('G', {}).get('zp')
    kx = phot['k']['G'] * phot['X']

    deep = _gaia_deep(ra0, dec0, radius)
    if deep is None:
        notes.append("the deep Gaia query failed: blends were judged from the brighter Gaia "
                     "stars of the photometry match only")
        gaia_xy = np.zeros((0, 2))
        gaia_g = np.zeros(0)
        complete_g = None
    else:
        gt, complete_g = deep
        gp = _pixel_coords(gt, header)
        gaia_xy = gp if gp is not None else np.zeros((0, 2))
        gaia_g = np.asarray(gt["phot_g_mean_mag"], float) if gp is not None else np.zeros(0)
        if len(gt) >= GAIA_DEEP_ROWS:
            notes.append(f"dense field: Gaia fetched complete to G {complete_g:.1f}; fainter "
                         "sources were not checked for counterparts")

    # -- detections over the whole stack (new sources, asteroid matches)
    from src.photometry_core import aperture_photometry_batch
    from src.star_detect import detect_stars_matched_filter
    luma = img.mean(axis=2)
    # deep: the default threshold (22) is the registration detector's, ~50 sky sigmas on an
    # Origin stack; the aperture SNR cut (NEW_MIN_SNR) guards the candidates
    src = detect_stars_matched_filter(luma, fwhm=float(gm.fwhm), k_confirm=DETECT_K)
    if src is None or len(src) == 0:
        det_xy = np.zeros((0, 2))
        det_snr = det_mag = np.zeros(0)
        det_shape = np.zeros((0, 2))
    else:
        det_xy = np.column_stack([np.asarray(src["xcentroid"], float), np.asarray(src["ycentroid"], float)])
        det_shape = np.column_stack([np.asarray(src["sharpness"], float), np.asarray(src["roundness1"], float)])
        flux, _sky, sig, _pk, area = aperture_photometry_batch(img, det_xy[:, 0], det_xy[:, 1],
                                                               float(gm.ap_radius), gm.r_in, gm.r_out)
        fg = flux[:, 1]
        det_snr = fg / np.maximum(sig[:, 1] * np.sqrt(np.maximum(area, 1.0)) * math.sqrt(3.0), 1e-12)
        with np.errstate(divide='ignore', invalid='ignore'):
            det_mag = np.where(fg > 0, -2.5 * np.log10(np.where(fg > 0, fg, 1.0)) - kx + (zp_g or 0.0), np.nan)
    # -- the WCS must put Gaia on the stars: an unrefined Origin session solve can sit ~10 px
    # off, and every star then reads as a "new source" (Stephan's Quintet 2025-10-30: 6% of
    # the bright detections on a Gaia star; 85-100% on 19 refined stacks)
    ref_xy = gaia_xy if len(gaia_xy) else np.column_stack([np.asarray(gm.x, float),
                                                           np.asarray(gm.y, float)])
    agree = wcs_agreement(det_xy, det_snr, ref_xy, float(gm.fwhm))
    if agree is not None and agree < WCS_MIN_AGREEMENT:
        safe_print(f"  Field check: the WCS does not put Gaia stars on this stack's stars "
                   f"(only {agree:.0%} of the bright stars have one within "
                   f"{wcs_match_radius(float(gm.fwhm)):.1f} px) -- skipped; try --plate-solve")
        return None

    # -- brightness changes (blends, flattened cores and stars on extended light left out)
    from src.photometry_core import aperture_photometry_batch
    match_xy = np.array([[r['x'], r['y']] for r in rows]) if rows else np.zeros((0, 2))
    # Without the deep list, the photometry match's own Gaia stars (brightest first) stand in:
    # they hold the bright neighbours whose light spills into a star's aperture. With no blend
    # check at all, two stars 12-13 px from stars 4x and 25x brighter read 0.25 and 0.84 mag
    # "brighter" (Sunflower 2026-03-12).
    if len(gaia_xy):
        blend_xy, blend_g = gaia_xy, gaia_g
    else:
        blend_xy = np.column_stack([np.asarray(gm.x, float), np.asarray(gm.y, float)])
        blend_g = np.asarray(gm.g, float)
    blend = blended_mask(match_xy, np.array([r['gaia_g'] for r in rows]), blend_xy, blend_g,
                         radius_px=gm.ap_radius + gm.fwhm)
    _f, m_sky, m_sig, m_peak, _a = aperture_photometry_batch(img, gm.x, gm.y, float(gm.ap_radius),
                                                             gm.r_in, gm.r_out)
    flat = flattened_cores(np.nanmax(m_peak - m_sky, axis=1))
    extended = on_extended_light(m_sky[:, 1], m_sig[:, 1])
    changes, var_stats = find_brightness_changes(rows, blend | flat | extended)
    wide = broader_than_stars(np.asarray(img, float).mean(axis=2),
                              np.array([[c['x'], c['y']] for c in changes]).reshape(-1, 2),
                              match_xy[~(blend | flat | extended)])
    changes = [c for c, w in zip(changes, wide) if not w]
    var_stats.update(n_blended=int(blend.sum()), n_saturated=int(flat.sum()),
                     n_on_extended_light=int(extended.sum()), n_extended_shape=int(wide.sum()))

    # -- known variables (VSX)
    known_vars = []
    vsx = _vsx(ra0, dec0, radius)
    if vsx is None:
        notes.append("VSX (variable star index) could not be queried")
    elif len(vsx) and rows:
        vp = _pixel_coords(vsx, header)
        if vp is not None:
            d, idx = _nearest(_kd(vp), match_xy, max(2.0, 3.0 / scale))
            for i in np.flatnonzero(np.isfinite(d)):
                j = int(idx[i])
                row = rows[i]
                name, vtype = str(vsx["Name"][j]), str(vsx["Type"][j])
                rng = f"{vsx['max'][j]}-{vsx['min'][j]}"
                for c in changes:
                    if c['source_id'] == row['source_id']:
                        c['vsx'] = f"{name} ({vtype})"
                if row.get('mag_g') not in ('', None) and not row.get('saturated'):
                    known_vars.append({'name': name, 'type': vtype, 'range': rng,
                                       'measured_g': float(row['mag_g']),
                                       'ra': row['ra_deg'], 'dec': row['dec_deg']})

    complete_mask = (np.isfinite(det_mag) & (det_mag <= (complete_g - 0.3))
                     if complete_g is not None and zp_g is not None else np.zeros(len(det_xy), bool))
    # One survey image of the whole field is the reference where there is one (Pan-STARRS g,
    # north of Dec -30): it sees sources on a galaxy, which the catalogue route cannot, and it
    # does not need the deep Gaia list. Elsewhere, or when it cannot be fetched, the catalogue
    # route below (Gaia, then Pan-STARRS/SIMBAD and a cutout per candidate).
    from src import survey_compare
    survey_label = None
    sc = None
    if not getattr(args, '_no_survey_image', False):
        survey_img, why = survey_compare.fetch_survey(header, (H, W), dec0)
        if survey_img is None:
            if dec0 >= survey_compare.DEC_MIN:
                notes.append(f"survey image comparison not made ({why}): new sources were checked "
                             "against catalogues only, which cannot see one on a galaxy")
        else:
            excl_xy, excl_g = (gaia_xy, gaia_g) if len(gaia_xy) else (blend_xy, blend_g)
            sc = survey_compare.survey_candidates(img[..., 1], survey_img, excl_xy, excl_g,
                                                  float(gm.fwhm), gm.r_out + 4)
            if sc['curve'] is None:
                notes.append(f"survey image comparison not made: {sc.get('reason', '')}")
                sc = None
    if sc is not None:
        survey_label = survey_compare.SURVEY_LABEL
        counts = dict(sc['counts'])
        cand_xy = np.column_stack([sc['x'], sc['y']])
        cand_snr = np.asarray(sc['snr'], float)
        cand_extra = [survey_compare.note_for(float(r), float(q))
                      for r, q in zip(sc['ratio'], sc['survey_snr'])]
        if len(cand_xy) and zp_g is not None:
            flux, _sky, _sig, _pk, _ar = aperture_photometry_batch(
                img, cand_xy[:, 0], cand_xy[:, 1], float(gm.ap_radius), gm.r_in, gm.r_out)
            fg = flux[:, 1]
            with np.errstate(divide='ignore', invalid='ignore'):
                cand_mag = np.where(fg > 0, -2.5 * np.log10(np.where(fg > 0, fg, 1.0)) - kx + zp_g,
                                    np.nan)
        else:
            cand_mag = np.full(len(cand_xy), np.nan)
    else:
        if deep is None:
            notes.append("no new-source check: it needs either the survey image or the deep "
                         "Gaia list")
        idx, counts = (unmatched_sources(det_xy, det_snr, det_shape, gaia_xy, gaia_g, (H, W), gm.fwhm,
                                         gm.r_out + 4, complete_mask)
                       if deep is not None else (np.zeros(0, int), {}))
        cand_xy = det_xy[idx].reshape(-1, 2)
        cand_snr = det_snr[idx]
        cand_mag = det_mag[idx]
        cand_extra = [None] * len(idx)
    keep = np.ones(len(cand_xy), bool)
    halves = getattr(args, '_halves', None)
    if halves is not None and len(cand_xy):
        r0, c0 = getattr(args, '_halves_core', (0, 0))
        ha, hb = halves[0], halves[1]
        loc = cand_xy - np.array([c0, r0])
        inside = ((loc[:, 0] >= gm.r_out + 2) & (loc[:, 0] < ha.shape[1] - gm.r_out - 2)
                  & (loc[:, 1] >= gm.r_out + 2) & (loc[:, 1] < ha.shape[0] - gm.r_out - 2))
        both = np.zeros(len(cand_xy), bool)
        if inside.any():
            both[inside] = in_both_halves(ha, hb, loc[inside], float(gm.ap_radius), gm.r_in, gm.r_out)
        keep &= both
        counts['in_both_halves'] = int(keep.sum())
    elif len(cand_xy):
        notes.append("no half-stacks in this run: new-source candidates were not checked for "
                     "cosmic rays and satellite remnants")
    order = [i for i in np.argsort(-cand_snr) if keep[i]][:MAX_CANDIDATES]
    if sc is not None:
        res_method_extra = list(survey_compare.describe(sc['counts'], sc['curve'], int(keep.sum())))
    else:
        res_method_extra = []

    survey_fits, survey_jpg, cutout_label = survey_for(dec0)
    new_sources = []
    half_stamp = 24
    for i in order:
        x, y = float(cand_xy[i, 0]), float(cand_xy[i, 1])
        try:
            ra, dec = (float(v[0]) for v in wcs.all_pix2world(np.array([x]), np.array([y]), 0))
        except Exception:
            continue
        sim = _simbad_near(ra, dec)
        fov_arcsec = 2 * half_stamp * scale
        from src.net_query import hips2fits_cutout
        if cand_extra[i] is not None:
            # the survey image already decided; SIMBAD only says what it is on or whether it is known
            if sim is not None and sim[1] and ('SN' in sim[1] or sim[1] in ('No*', 'NL*', 'CV*')):
                cls, note = "known_transient", f"SIMBAD: {sim[0]} ({sim[1]})"
            else:
                cls, note = "new", cand_extra[i]
                if sim is not None and sim[0]:
                    note += f"; on/near {sim[0]} ({sim[1]})"
        else:
            ps1 = _ps1_count(ra, dec)
            sfits = hips2fits_cutout(survey_fits, ra, dec, fov_arcsec / 3600.0, 64, fmt='fits')
            present = survey_shows_source(sfits, core_arcsec=max(2.5, 1.0 * gm.fwhm * scale),
                                          fov_arcsec=fov_arcsec)
            cls, note = classify_candidate(False, ps1, sim, present)
        new_sources.append({
            'x': x, 'y': y, 'ra': ra, 'dec': dec, 'snr': float(cand_snr[i]),
            'mag': float(cand_mag[i]) if np.isfinite(cand_mag[i]) else float('nan'),
            'class': cls, 'note': note,
            '_stamp_own': _stamp_from_preview(preview, x, y, half_stamp),
            '_stamp_survey': hips2fits_cutout(survey_jpg, ra, dec, fov_arcsec / 3600.0, 128),
        })

    # -- movers and known solar-system objects
    movers = []
    mv = getattr(args, '_moving_result', None)
    core = getattr(args, '_halves_core', (0, 0))
    tracks = mv['result']['tracks'] if mv else []
    t0 = None
    if mv and mv.get('t0_utc'):
        from src.utils import parse_timestamp
        t0 = parse_timestamp(mv['t0_utc'])
    tracks_xy = np.array([[t['x0'] + core[1], t['y0'] + core[0]] for t in tracks]) if tracks else np.zeros((0, 2))
    sso = []
    limit_mag = stack_depth(det_mag, det_snr)
    if mid is not None:
        from src import known_asteroids as ka
        from src.net_query import skybot_cone_search
        site = ka.observing_site(args)
        got = ka.result(args, 30.0)              # asked for as the run began
        if got is None:
            again = skybot_cone_search(ra0, dec0, radius, julian_date(mid))
            got = (mid, again) if again is not None else None
        objs = ka.at_time(got[1], got[0], mid, site) if got is not None else None
        if objs is None:
            notes.append("SkyBoT (known asteroids) could not be queried")
        else:
            unmatched_xy = det_xy[np.isinf(_nearest(_kd(gaia_xy), det_xy, max(3.0, gm.fwhm))[0])] \
                if len(det_xy) else det_xy
            sso = match_solar_system(objs, wcs, (H, W), tracks_xy, unmatched_xy, scale, limit_mag)
    else:
        notes.append("no observation times: no asteroid lookup and no MPC report")
    segments = (mv.get('segments') if mv else None) or [[] for _ in tracks]
    astro_rms = (astrometric_rms_arcsec(det_xy, det_snr, gaia_xy, scale, float(gm.fwhm))
                 if tracks else None)
    zp_err = float(phot['fit'].get('G', {}).get('zp_err') or 0.0)
    seg_fwhm, seg_ap, same_ap = segment_apertures(gm, final)
    seg_zp = zp_g if same_ap else None
    for k, t in enumerate(tracks, 1):
        x, y = float(tracks_xy[k - 1, 0]), float(tracks_xy[k - 1, 1])
        try:
            ra, dec = (float(v[0]) for v in wcs.all_pix2world(np.array([x]), np.array([y]), 0))
        except Exception:
            continue
        ident = next((o for o in sso if o.get('track') == k), None)
        movers.append({
            'track': k, 'x': x, 'y': y, 'ra': ra, 'dec': dec,
            'speed_arcsec_min': float(t['speed_px_per_min']) * scale,
            'rms_px': float(t.get('rms_px', 0.5)), 'n_frames': int(t['n_frames']),
            'identified': (f"{ident['number']} {ident['name']}".strip() if ident and ident.get('number')
                           else (ident['name'] if ident else None)),
            'number': ident.get('number') if ident else None,
            'class': ident.get('class') if ident else None,
            'v_mag': ident.get('v_mag') if ident else None,
            'designation': ident['name'] if ident and not ident.get('number') else None,
            'trk_sub': f"OS{(mid or datetime(2000, 1, 1)).strftime('%y%j')[-4:]}{k:02d}",
            'observations': (segment_observations(
                segments[k - 1] if k - 1 < len(segments) else [], core, wcs, t0, seg_fwhm,
                seg_ap, scale, astro_rms, seg_zp, kx, zp_err) if t0 is not None else []),
        })
    if sso and getattr(args, '_known_tracks', None):
        # known asteroids the blind search did not link, measured along their predicted paths
        try:
            _add_known(movers, sso, args._known_tracks, core, wcs, seg_fwhm, seg_ap, scale,
                       gaia_xy, gaia_g, seg_zp, kx, zp_err,
                       astrometric_rms_arcsec(det_xy, det_snr, gaia_xy, scale, float(gm.fwhm)), mid)
        except Exception as exc:
            notes.append("the known asteroids could not be measured along their paths")
            _log.debug("known asteroids not measured: %s", exc, exc_info=True)
    if sso and new_sources:
        from src import known_asteroids as ka
        span_h = (max(times) - min(times)).total_seconds() / 3600.0
        kept = []
        for c in new_sources:
            o = ka.explained_by(c, sso, span_h, scale, float(gm.fwhm))
            if o is None:
                kept.append(c)
                continue
            notes.append(f"the source at RA {c['ra']:.5f} Dec {c['dec']:+.5f} is asteroid "
                         f"{((o.get('number') or '') + ' ' + o['name']).strip()} (V {o['v_mag']:.1f}), "
                         "not a new source")
        counts['known_asteroids'] = len(new_sources) - len(kept)
        new_sources = kept

    # the MPC report: decided here so its notes reach the JSON and HTML written below
    stem = os.path.splitext(output_path)[0]
    mpc_report = None
    obs_movers = [m for m in movers if m['observations']]
    if movers and not obs_movers:
        notes.append(f"no MPC report: no track reached SNR {MPC_MIN_SNR:g} on its segment stacks")
    # one object with a single position makes the MPC reject the whole file
    reportable = [m for m in obs_movers if len(m['observations']) >= MIN_REPORTED]
    if obs_movers and not reportable:
        notes.append("no MPC report: no track has two clear positions, and the MPC rejects a "
                     "file with a single position of an object")
    if reportable:
        for m in reportable:
            m['remark'] = '' if m['identified'] else 'unidentified'
        observer = (getattr(args, 'mpc_observer', None) or '').strip()
        telescope = mpc_telescope(args)
        if not mpc_times_ok(args):
            notes.append("no MPC report written: this camera's frame times are local time at the "
                         "end of each exposure, not the UTC the MPC needs")
        elif not observer:
            notes.append("no MPC report written: give your name with --mpc-observer "
                         "(the MPC's \"initials + surname\" form)")
        elif telescope is None:
            notes.append("no MPC report written: the telescope of this camera is not known "
                         "(no camera profile with telescope details)")
        else:
            mpc_report = (reportable, getattr(args, 'mpc_code', None), observer,
                          (getattr(args, 'mpc_measurer', None) or '').strip() or None, telescope)

    target = getattr(args, '_inferred_target', None) or str(header.get('OBJECT', '') or '') or None
    res = {
        'target': target,
        'field': {'ra': ra0, 'dec': dec0, 'radius_deg': radius, 'scale_arcsec': scale},
        'mid_utc': mid.isoformat(timespec='seconds') if mid else None,
        'survey': cutout_label,
        'survey_image': survey_label,
        'brightness_changes': changes, 'brightness_stats': var_stats,
        'known_variables': known_vars, 'new_sources': new_sources, 'new_source_counts': counts,
        'movers': [{k: v for k, v in m.items() if k != 'observations'} for m in movers],
        'solar_system': sso, 'notes': notes,
        'method': _METHOD + (" " + " ".join(res_method_extra) if res_method_extra else "")
        + (_SURVEY_METHOD if survey_label else ""),
        'gaia_complete_g': complete_g, 'limiting_g': limit_mag,
        'telescope': mpc_telescope(args), 'mpc_times_ok': mid is not None and mpc_times_ok(args),
    }
    res['summary'] = {
        'new': sum(1 for c in new_sources if c['class'] == 'new'),
        'uncatalogued': sum(1 for c in new_sources if c['class'] == 'uncatalogued'),
        'changes': len(changes), 'movers': len(movers),
        'unidentified_movers': sum(1 for m in movers if not m['identified']),
        'known_sso': len(sso),
    }
    paths = []
    with open(stem + '_field_check.json', 'w', encoding='utf-8') as fh:
        # with the measured positions: src.mpc_report gathers them over several sessions
        json.dump(dict(res, movers=movers,
                       new_sources=[{k: v for k, v in c.items() if not k.startswith('_')}
                                    for c in new_sources]),
                  fh, indent=2, default=_json_default)
    paths.append(stem + '_field_check.json')
    write_html(stem + '_field_check.html', res)
    paths.append(stem + '_field_check.html')
    if changes or known_vars:
        with open(stem + '_field_check_variables.csv', 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['kind', 'id', 'ra_deg', 'dec_deg', 'catalogue_g', 'measured_g', 'delta_mag',
                        'significance', 'vsx'])
            for c in changes:
                w.writerow(['change', c['source_id'], c['ra'], c['dec'], c['gaia_g'], c['measured_g'],
                            c['delta_mag'], c['significance'], c.get('vsx', '')])
            for v in known_vars:
                w.writerow(['known_variable', v['name'], v['ra'], v['dec'], '', round(v['measured_g'], 3),
                            '', '', f"{v['type']} {v['range']}"])
        paths.append(stem + '_field_check_variables.csv')
    if mpc_report is not None:
        write_ades_psv(stem + '_mpc_ades.psv', *mpc_report)
        paths.append(stem + '_mpc_ades.psv')
    if preview is not None:
        marked = _marked_picture(preview, res)
        if marked is not None:
            try:
                from PIL import Image

                from src.io_fits import JPEG_SAVE_KW
                Image.fromarray(marked).save(stem + '_field_check.jpg', format='JPEG', quality=90,
                                             **JPEG_SAVE_KW)
                paths.append(stem + '_field_check.jpg')
            except Exception as exc:
                _log.debug("field check picture not written: %s", exc)
    try:
        from src.ui_events import get_ui_events
        ui = get_ui_events()
        if ui.active:            # the viewer's "Findings" markers over the finished picture
            s = res['summary']
            ui.set_field_markers(markers_for(res, movers), (W, H),
                                 f"{s['new']} possible new source(s), {s['uncatalogued']} uncatalogued, "
                                 f"{s['changes']} brightness change(s), {s['movers']} moving object(s), "
                                 f"{s['known_sso']} known asteroid(s) in the field")
    except Exception as exc:
        _log.debug("field check markers not handed to the viewer: %s", exc)
    safe_print(format_summary(res))
    for p in paths:
        safe_print(f"    -> {os.path.basename(p)}")
    return res


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (bytes, bytearray)):
        return None
    if isinstance(o, datetime):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
