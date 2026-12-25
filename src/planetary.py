"""Lucky-imaging stacker for planetary video: SER, AVI, MP4, MOV (``--planetary-align``, opt-in).

The deep-sky pipeline treats every frame of a SER file as a light and aligns whole
frames. Planetary video needs something else: thousands of short frames, each blurred
and *locally* distorted by the atmosphere in its own way, so one shift per frame
leaves the detail smeared even when the disk is centred perfectly.

This module stacks each SER file on its own, outside Phases 1-3:

1. **Find the planet** in every frame (smoothed luminance above a fraction of its
   peak, largest blob) and cut a region of interest (ROI) around it, so the work
   scales with the planet, not the sensor.
2. **Rank the frames** by sharpness (gradient energy of the lightly smoothed
   luminance, divided by its mean squared so a passing cloud does not count as blur).
3. **Reference**: the best frames, aligned and averaged.
4. **Whole-frame alignment** of every frame to the reference (cross-correlation,
   sub-pixel).
5. ``multipoint`` only: **alignment points (APs)**, a grid of boxes over the bright
   disk. In each frame every AP gets its own residual shift and its own sharpness.
   Each AP keeps its own best ``keep`` fraction of frames, so a frame that is sharp on
   one side of the disk and smeared on the other is used only where it is sharp.
6. **Stack**: each used frame is debayered once and resampled through one smooth
   shift field (whole-frame shift plus the AP shifts, blended between AP centres), and
   added with a per-pixel weight that is 1 where that frame was kept by the nearby APs.

``frame`` mode runs the same code with step 5 left out (one shift per frame, the best
``keep`` fraction of whole frames), which makes it the like-for-like comparison.

``--planetary-derotate`` (opt-in) adds **derotation** for captures long enough that the
planet's spin smears its detail (Jupiter turns about 0.6 degrees a minute): every frame
is warped on the sphere to one reference time before steps 3-6 measure and stack it,
as PlanetFlow does (Kim et al. 2025, github.com/CODEJIN/planetflow) and WinJUPOS does
for finished stacks. It needs the per-frame timestamps a SER file carries. The spin
axis on the image and the direction of rotation are measured from the video itself
(features near the centre of the disk drift along the equator), unless
``--planetary-pole-angle`` gives the axis.

**Surface video** (the Moon or the Sun filling or running off the frame, no disk on a
dark sky to find): the whole frame is the region, every frame is ranked on its inner
part, the whole-frame shift follows the drift, alignment points cover everything lit
(dark maria included), and a pixel a drifting frame did not see gets no weight. Chosen
automatically when the target is cut by the frame edge or nearly fills it
(``--planetary-surface auto``).

**Unlabelled colour AVI**: AVI has no field for a Bayer pattern, and some cameras (the
ZWO Seestar's RAW video among them) save the raw colour mosaic as 8-bit grey frames. An
8/16-bit AVI is checked for one (``detect_mosaic``): the four sites of a colour sensor's
2x2 cell differ in brightness, a mono sensor's agree. ``--video-bayer`` sets it by hand.

**MP4, MOV and compressed AVI** (phones, DSLRs, a Seestar's normal video) are unpacked to a
temporary raw file first (``src/io_video.py``, needs PyAV); their stack is not linear.

Out of scope: drizzle, atmospheric dispersion correction.
Output stays linear and unsharpened like other lucky-imaging stackers; only the
preview JPEG is sharpened.
"""
from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import fft as _fft
from scipy import ndimage

from src.io_video import COMPRESSED_EXTENSIONS
from src.utils import write_fits

try:
    import astro_native as _native
    _HAS_NATIVE = hasattr(_native, 'warp_coords_lanczos3')   # the warp; the shift is checked on its own
except ImportError:
    _native = None
    _HAS_NATIVE = False

_log = logging.getLogger("originstack")

MODES = ('frame', 'multipoint')
BAYER_PATTERNS = ('RGGB', 'BGGR', 'GRBG', 'GBRG')
# The colour layout read for an unlabelled mosaic, by the diagonal its two green sites
# sit on. Which of the other two sites is red cannot be read from the frames, so the
# usual sensor of each kind is assumed: GRBG is the ZWO Seestar S50's (IMX462).
_ASSUMED_PATTERN = {'main': 'GRBG', 'anti': 'RGGB'}
# Spread of the four Bayer sites' brightness (relative) above which 2-D frames are a
# colour mosaic, not a mono camera's: a mono sensor's sites agree to noise.
_MOSAIC_MIN_SPREAD = 0.06
# A target this close to filling the frame (its size over the frame's short side), or
# cut by the frame edge, is stacked as a surface: the whole frame is the region.
_SURFACE_DISK_FRAC = 0.85

# Fraction of the (smoothed) peak above the sky that counts as planet.
_DISK_FRAC = 0.15
# An AP is placed where the reference's box mean is at least this far up from sky to peak.
_AP_MIN_FRAC = 0.20
# Frequency (cycles/px) of the Gaussian low-pass on the cross-power spectrum: keeps
# pixel noise out of the correlation peak.
_LOWPASS_CYC = 0.20
# Sigma (px) of the smoothing before the sharpness measure.
_SHARP_SIGMA = 1.0
# A frame covered this much by one disk has no "typical" pixel left to measure the noise on.
_BIG_DISK_AREA = 0.3
# Sensor pixels that read too low or too high (``find_bad_pixels``): how many robust sigmas and
# what fraction of the target's brightness they must be off by, how far the target must have
# moved between the two groups of frames (px), and how many frames to average at most.
_BAD_SIGMAS = 3.5
_BAD_MIN_FRAC = 0.015
_BAD_MIN_MOVE = 3.0
_BAD_MAX_FRAMES = 400
# Weight of the whole-frame selection where APs do not reach (limb, sky), relative to
# a fully covered pixel.
_BG_EPS = 0.02


@dataclass
class PlanetaryResult:
    """One video file's stack and what went into it."""
    stack: np.ndarray                  # (H, W, 3) float32, linear, ADU scale
    mode: str
    n_frames: int                      # frames in the file
    n_usable: int                      # planet found and aligned
    n_keep: int                        # frames kept per pixel (per AP in multipoint)
    ap_size: int = 0
    ap_centers: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    disk_size: int = 0
    seconds: float = 0.0
    notes: List[str] = field(default_factory=list)
    derotation: Optional[dict] = None  # period_h, pole_angle_deg, span_s, sense when derotated
    surface: bool = False              # stacked as a frame-filling surface (Moon, Sun)
    pattern: Optional[str] = None      # colour layout used ('RGB'/'BGR' for colour video)
    compressed: bool = False           # from MP4/MOV...: values as the camera encoded them, not linear


# ── small building blocks (pure numpy/scipy, tested on their own) ─────────────────────

# Rotation periods (hours) for --planetary-derotate: Jupiter System II (the belts and
# most visible features), Saturn System III, Mars sidereal.
ROTATION_HOURS = {'jupiter': 9.927944, 'saturn': 10.560556, 'mars': 24.622962}
_TICKS_PER_S = 10_000_000          # .NET ticks in the SER timestamp trailer


def rotation_period_hours(spec) -> Optional[float]:
    """A planet name or a period in hours -> hours; None for off/empty."""
    if spec is None:
        return None
    t = str(spec).strip().lower()
    if t in ('', 'off', 'none'):
        return None
    if t in ROTATION_HOURS:
        return ROTATION_HOURS[t]
    try:
        h = float(t)
    except ValueError:
        raise ValueError(f"--planetary-derotate takes jupiter, saturn, mars or a period in "
                         f"hours, not {spec!r}") from None
    if not h > 0:
        raise ValueError(f"rotation period must be positive, not {spec!r}")
    return h


def ser_timestamps(path: str) -> Optional[np.ndarray]:
    """Per-frame timestamps (seconds, from the first frame) from a SER file's
    trailer or an unpacked MP4/MOV, or None when it has none or they are unusable (all zero, not increasing)."""
    from src import io_video
    if io_video.is_raw(path):
        return io_video.raw_timestamps(path)
    if not path.lower().endswith('.ser'):
        return None
    from src.io_ser import SER_HEADER_SIZE, _parse_ser_header
    info = _parse_ser_header(path)
    n = int(info['FrameCount'])
    off = SER_HEADER_SIZE + n * int(info['FrameSize'])
    if n < 2 or os.path.getsize(path) < off + 8 * n:
        return None
    t = np.fromfile(path, dtype='<i8', count=n, offset=off).astype(np.float64)
    if not (t > 0).all() or np.any(np.diff(t) < 0) or t[-1] <= t[0]:
        return None
    return (t - t[0]) / _TICKS_PER_S


def derotation_shift(qy: np.ndarray, qx: np.ndarray, yc: float, xc: float, radius: float,
                     e: Tuple[float, float], n: Tuple[float, float], tilt: float,
                     theta: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where a point of the disk at the reference time was ``theta`` radians of spin
    earlier/later. ``(qy, qx)`` image points, ``(yc, xc)`` the disk centre, ``e`` the unit
    image vector (x, y) along the equator in the direction of rotation, ``n`` the unit
    vector toward the visible pole, ``tilt`` the sub-observer latitude (radians).

    Returns ``(dy, dx, weight)``: the image displacement to add to a point to find the
    same surface feature in the other frame (0 off the disk and where the feature has
    turned out of view), and a weight that fades to 0 as the feature reaches the limb."""
    ex, ey = e
    nx, ny = n
    ddx = qx - xc
    ddy = qy - yc
    a = (ddx * ex + ddy * ey) / radius
    b = (ddx * nx + ddy * ny) / radius
    r2 = a * a + b * b
    inside = r2 < 1.0
    c = np.sqrt(np.clip(1.0 - r2, 0.0, None))
    cb, sb = math.cos(tilt), math.sin(tilt)
    yb = b * cb + c * sb                    # body frame: y along the spin axis
    zb = -b * sb + c * cb
    ct, st = math.cos(theta), math.sin(theta)
    x2 = a * ct + zb * st
    z2 = -a * st + zb * ct
    b2 = yb * cb - z2 * sb
    c2 = yb * sb + z2 * cb
    ok = inside & (c2 > 0)
    dx = np.where(ok, radius * ((x2 - a) * ex + (b2 - b) * nx), 0.0)
    dy = np.where(ok, radius * ((x2 - a) * ey + (b2 - b) * ny), 0.0)
    w = np.where(inside, np.clip(c2 / 0.1, 0.0, 1.0), 1.0)
    return dy.astype(np.float32), dx.astype(np.float32), w.astype(np.float32)


def axes_from_pole_angle(pole_deg: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """(e, n) image unit vectors (x right, y down) for a north pole ``pole_deg`` degrees
    counter-clockwise from image up; e points right when the pole is up."""
    p = math.radians(pole_deg)
    return (math.cos(p), -math.sin(p)), (-math.sin(p), -math.cos(p))


def _derotate_lum(lum: np.ndarray, i: int) -> np.ndarray:
    st = _STATE
    d = st['derot']
    roi = st['roi']
    cy, cx = st['centres'][i]
    oy, ox = st['origins'][i]
    qy, qx = np.mgrid[0:roi, 0:roi].astype(np.float32)
    dy, dx, _w = derotation_shift(qy, qx, cy - oy, cx - ox, d['radius'], d['e'], d['n'],
                                  d['tilt'], d['theta'][i])
    return ndimage.map_coordinates(lum, [qy + dy, qx + dx], order=1, mode='nearest')

def luminance_proxy(raw: np.ndarray, pattern: Optional[str]) -> np.ndarray:
    """A luminance image at full resolution without debayering.

    RGB frames average their channels; a Bayer mosaic is averaged over 2x2 blocks (each
    holds one R, two G and one B), which shifts it by half a pixel in both axes, the
    same in every frame, so relative shifts are unaffected.
    """
    a = np.asarray(raw, dtype=np.float32)
    if a.ndim == 3:
        return a.mean(axis=2)
    if pattern and pattern not in ('RGB', 'BGR'):
        return ndimage.uniform_filter(a, size=2, mode='nearest')
    return a


def find_planet(lum: np.ndarray) -> Optional[Tuple[float, float, int, int]]:
    """``(cy, cx, height, width)`` of the planet (brightness-weighted centre and the
    blob's bounding box), or ``None`` when no clear blob stands above the sky."""
    s = ndimage.gaussian_filter(lum.astype(np.float32, copy=False), 2.0)
    bg = float(np.percentile(s, 10))
    peak = float(s.max())
    noise = float(np.median(np.abs(s - np.median(s)))) * 1.4826 + 1e-6
    clear = peak - bg >= 8 * noise
    mask = s > bg + _DISK_FRAC * (peak - bg)
    if not clear:
        # a disk over about half the frame is itself what the median spread measures: judge it
        # against the sky around it
        if not (_BIG_DISK_AREA <= mask.mean() <= 0.9):
            return None
        sky = s[~mask]
        if peak - bg < 8 * (float(np.median(np.abs(sky - np.median(sky)))) * 1.4826 + 1e-6):
            return None
    lab, n = ndimage.label(mask)
    if n == 0:
        return None
    w = np.clip(s - bg, 0, None)
    sums = ndimage.sum(w, lab, index=np.arange(1, n + 1))
    k = int(np.argmax(sums)) + 1
    blob = lab == k
    if blob.sum() < 25:
        return None
    ys, xs = np.nonzero(blob)
    if not clear and (blob.mean() < _BIG_DISK_AREA or ys.min() == 0 or xs.min() == 0
                      or ys.max() == s.shape[0] - 1 or xs.max() == s.shape[1] - 1):
        return None                    # noise, a gradient or a surface, not one disk in the sky
    ww = w[ys, xs]
    cy = float((ys * ww).sum() / ww.sum())
    cx = float((xs * ww).sum() / ww.sum())
    return cy, cx, int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)


def _outliers(mean: np.ndarray, step: int) -> Tuple[np.ndarray, np.ndarray]:
    """``(off, sigma)``: how far each pixel of an averaged frame is from the median of its
    neighbours of the same colour (``step`` 2 on a Bayer mosaic), and the usual size of that:
    at the pixel's brightness, or in the 9x9 pixels around it when that is larger. (Without the
    second, craters that happened to land on one pixel in both halves passed as bad pixels: 863
    in one real lunar video, none of them on the camera's other one.)"""
    ring = np.zeros((2 * step + 1, 2 * step + 1), bool)
    ring[::step, ::step] = True
    ring[step, step] = False
    level = ndimage.median_filter(mean, footprint=ring, mode='mirror')
    off = mean - level
    edges = np.unique(np.percentile(level, np.linspace(0, 100, 13)))
    group = np.clip(np.searchsorted(edges, level.ravel(), side='right') - 1, 0, max(len(edges) - 2, 0))
    sigma = np.zeros(max(len(edges) - 1, 1), np.float32)
    flat = np.abs(off).ravel()
    for k in range(len(sigma)):
        v = flat[group == k]
        sigma[k] = 1.4826 * float(np.median(v)) if len(v) else 0.0
    usual = sigma[group].reshape(mean.shape)
    size = np.minimum(np.abs(off), 20 * usual + 1e-6)          # one dead pixel must not hide the next
    around = (ndimage.uniform_filter(size, 9, mode='mirror') * 81 - size) / 80
    return off, np.maximum(usual, 1.25 * around)               # 1.25: mean size to sigma


def find_bad_pixels(frames, places: dict, pattern: Optional[str]) -> Tuple[np.ndarray, np.ndarray]:
    """``(rows, columns)`` of the sensor's weak and hot pixels, from the video itself.

    ``places`` maps frame index to where the target sat in the frame (y, x; any origin). The
    frames are split into the half with the target to one side and the half with it to the
    other, and each half averaged: detail of the target lands on other pixels in the other
    half, a pixel of the sensor that reads wrong is the same one in both. Without enough
    movement the two cannot be told apart, and none is reported. Only for frames as the sensor
    gave them (mono or a Bayer mosaic): in colour video a bad pixel is already smeared."""
    none = np.zeros(0, np.int64), np.zeros(0, np.int64)
    idx = np.array(sorted(places))
    if len(idx) < 20 or len(frames.shape) != 3:
        return none
    if len(idx) > _BAD_MAX_FRAMES:
        idx = idx[np.linspace(0, len(idx) - 1, _BAD_MAX_FRAMES).astype(int)]
    pos = np.array([places[i] for i in idx], np.float64)
    pos -= pos.mean(axis=0)
    axis = np.linalg.eigh(pos.T @ pos)[1][:, -1]           # the direction it moved most in
    along = pos @ axis
    order = np.argsort(along, kind='stable')
    halves = np.array_split(order, 2)
    if np.median(along[halves[1]]) - np.median(along[halves[0]]) < _BAD_MIN_MOVE:
        return none
    step = 2 if pattern in BAYER_PATTERNS else 1
    means = []
    for half in halves:
        acc = np.zeros(frames.shape[1:3], np.float64)
        for i in np.sort(idx[half]):
            acc += np.asarray(frames[int(i)])
        means.append((acc / len(half)).astype(np.float32))
    both = (means[0] + means[1]) / 2
    least = _BAD_MIN_FRAC * float(np.percentile(both, 99.5) - np.percentile(both, 1))
    if least <= 0:
        return none
    bad = np.ones(both.shape, bool)
    sign = 0
    for m in means:
        off, sigma = _outliers(m, step)
        bad &= np.abs(off) > np.maximum(_BAD_SIGMAS * sigma, least)
        bad &= (np.sign(off) == sign) | np.equal(sign, 0)
        sign = np.sign(off)
    return tuple(np.nonzero(bad))


def repair_pixels(raw: np.ndarray, bad: np.ndarray, step: int) -> np.ndarray:
    """``raw`` (2-D, as float32) with the pixels marked in ``bad`` replaced by the mean of the
    two neighbours of the same colour across them, left-right or up-down, whichever pair agrees
    better. A pixel with no whole pair of good neighbours keeps its value."""
    a = np.array(raw, dtype=np.float32)
    ys, xs = np.nonzero(bad)
    if not len(ys):
        return a
    h, w = a.shape
    best = np.full(len(ys), np.inf, np.float32)
    value = a[ys, xs]
    for dy, dx in ((0, step), (step, 0)):
        y0, y1, x0, x1 = ys - dy, ys + dy, xs - dx, xs + dx
        ok = (y0 >= 0) & (y1 < h) & (x0 >= 0) & (x1 < w)
        k = np.nonzero(ok)[0]
        k = k[~(bad[y0[k], x0[k]] | bad[y1[k], x1[k]])]
        p, q = a[y0[k], x0[k]], a[y1[k], x1[k]]
        closer = np.abs(p - q) < best[k]
        k, p, q = k[closer], p[closer], q[closer]
        best[k] = np.abs(p - q)
        value[k] = (p + q) / 2
    a[ys, xs] = value
    return a


def detect_mosaic(frames, n_probe: int = 6) -> Tuple[Optional[str], Optional[str]]:
    """``(pattern, note)`` for 2-D video frames that carry no colour label (an 8- or
    16-bit AVI): a Bayer pattern when the four sites of each 2x2 cell differ in
    brightness the way a colour sensor's do, else ``(None, None)`` (a mono camera).

    Each site's signal above its own dark end is compared with the cell mean over the
    bright part of a few frames. The two green sites are the diagonal pair that is
    brighter and more alike; which of the other two is red cannot be told from the
    frames, so the usual layout for that diagonal is assumed and the note says so.
    ``pattern`` is None with a note when the frames look coloured but the green pair
    is unclear."""
    n = int(frames.shape[0])
    idx = np.unique(np.linspace(0, n - 1, min(n_probe, n)).astype(int))
    rows = []
    for i in idx:
        a = np.asarray(frames[i], dtype=np.float32)
        if a.ndim != 2:
            return None, None
        h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
        if h < 16 or w < 16:
            return None, None
        sites = [a[0:h:2, 0:w:2], a[0:h:2, 1:w:2], a[1:h:2, 0:w:2], a[1:h:2, 1:w:2]]
        cell = (sites[0] + sites[1] + sites[2] + sites[3]) / 4.0
        lo, hi = float(np.percentile(cell, 1)), float(np.percentile(cell, 99.5))
        bright = cell > lo + 0.25 * (hi - lo)
        if hi - lo <= 0 or bright.sum() < 200:
            continue
        ref = float((cell[bright] - lo).mean())
        if ref <= 0:
            continue
        rows.append([float((sk[bright] - np.percentile(sk, 1)).mean()) / ref for sk in sites])
    if not rows:
        return None, None
    r = np.median(np.array(rows), axis=0)
    spread = float(r.max() - r.min())
    if spread < _MOSAIC_MIN_SPREAD:
        return None, None
    main, anti = (r[0] + r[3]) / 2, (r[1] + r[2]) / 2
    d_main, d_anti = abs(r[0] - r[3]), abs(r[1] - r[2])
    if main > anti and d_main <= d_anti:
        diag = 'main'
    elif anti > main and d_anti <= d_main:
        diag = 'anti'
    else:
        return None, ('the video looks like an unlabelled colour mosaic, but its layout is '
                      'unclear; stacked as mono (give --video-bayer to read it as colour)')
    pattern = _ASSUMED_PATTERN[diag]
    other = {'GRBG': 'GBRG', 'RGGB': 'BGGR'}[pattern]
    return pattern, (f'read the video as a {pattern} colour mosaic (the file does not say; '
                     f'green found on the {"main" if diag == "main" else "other"} diagonal, '
                     f'red and blue assumed); if red and blue look swapped, give '
                     f'--video-bayer {other}')


def _touches_edge(found: Tuple[float, float, int, int], fh: int, fw: int) -> bool:
    """True when the blob ``found`` (centre, height, width) runs into the frame edge."""
    cy, cx, h, w = found
    m = 0.02 * min(fh, fw)
    return (cy - h / 2 < m or cy + h / 2 > fh - m or cx - w / 2 < m or cx + w / 2 > fw - m)


def surface_ap_size(short_side: int) -> int:
    """AP box side for a frame-filling surface (Moon, Sun close up): about 1/12 of the
    frame's short side, even, 32 to 96 px."""
    return int(np.clip(2 * round(short_side / 24), 32, 96))


def place_aps_surface(ref: np.ndarray, ap_size: int) -> np.ndarray:
    """AP centres for a surface: the same half-box grid as ``place_aps``, kept wherever
    the box is lit (above the dark sky beyond a limb, if any), so dark maria get APs too."""
    h, w = ref.shape
    step = max(2, ap_size // 2)
    half = ap_size // 2
    s = ndimage.gaussian_filter(ref.astype(np.float32, copy=False), 2.0)
    dark = float(np.percentile(s, 1))
    top = float(np.percentile(s, 99))
    thr = dark + 0.08 * (top - dark)
    box = ndimage.uniform_filter(s, size=ap_size, mode='nearest')
    out = [(y, x) for y in range(half, h - half + 1, step)
           for x in range(half, w - half + 1, step) if box[y, x] > thr]
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def crop_to_coverage(stack: np.ndarray, den: np.ndarray, frac: float = 0.5) -> np.ndarray:
    """Trim the border rows and columns that fewer than ``frac`` of the best-covered
    pixels' frames saw (a drifting surface leaves a thin, noisy edge)."""
    if den.size == 0 or float(den.max()) <= 0:
        return stack
    good = den >= frac * float(den.max())
    rows = np.nonzero(good.mean(axis=1) >= 0.5)[0]
    cols = np.nonzero(good.mean(axis=0) >= 0.5)[0]
    if len(rows) < 16 or len(cols) < 16:
        return stack
    return stack[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def looks_surface(path: str, n_probe: int = 5) -> bool:
    """True when ``path`` is a video of a bright surface that fills or runs off the frame
    (the Moon or the Sun up close): in most of a few frames, light covers a fifth of the
    frame or more and there is no small disk clear of the edges. A star field covers a
    tiny fraction; a planet is ``looks_planetary``."""
    try:
        frames, _info, _pattern = open_video(path)
    except Exception:
        return False
    found = frames_look_surface(frames, n_probe)
    del frames
    return found


def frames_look_surface(frames, n_probe: int = 5) -> bool:
    """``looks_surface`` on frames already open."""
    n = int(frames.shape[0])
    if n < 2:
        return False
    hits = 0
    idx = np.unique(np.linspace(0, n - 1, min(n_probe, n)).astype(int))
    for i in idx:
        # 2x2 cells: an unlabelled colour mosaic would read as fine-scale noise
        lum = _binned_lum(frames, i)
        s = ndimage.gaussian_filter(lum, 2.0)
        dark, top = float(np.percentile(s, 0.5)), float(np.percentile(s, 99.5))
        # pixel noise from the fine scale (the scene itself varies too much on a surface)
        noise = float(np.median(np.abs(lum - s))) * 1.4826 + 1e-6
        if top - dark < 8 * noise:
            continue
        if float((s > dark + 0.25 * (top - dark)).mean()) >= 0.2:
            hits += 1
    return hits * 2 > len(idx)


def sharpness(lum: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Gradient energy of the lightly smoothed image over its mean squared (inside
    ``mask`` when given): higher is sharper, independent of overall brightness."""
    g = ndimage.gaussian_filter(lum.astype(np.float32, copy=False), _SHARP_SIGMA)
    gy, gx = np.gradient(g)
    e = gx * gx + gy * gy
    if mask is not None and mask.any():
        e = e[mask]
        g = g[mask]
    m = float(g.mean())
    return float(e.mean()) / (m * m + 1e-12)


def sharpness_batch(patches: np.ndarray) -> np.ndarray:
    """``sharpness`` of each of ``n`` equal-size patches ``(n, h, w)`` in one pass (no
    mask): the multipoint measurement rates every AP of a frame, and per-patch calls
    were a third of its time in call overhead."""
    a = np.asarray(patches, dtype=np.float32)
    g = ndimage.gaussian_filter(a, (0.0, _SHARP_SIGMA, _SHARP_SIGMA))
    gy, gx = np.gradient(g, axis=(1, 2))
    e = (gx * gx + gy * gy).reshape(len(a), -1).mean(axis=1, dtype=np.float64)
    m = g.reshape(len(a), -1).mean(axis=1, dtype=np.float64)
    return e / (m * m + 1e-12)


def _lowpass(shape: Tuple[int, int]) -> np.ndarray:
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    return np.exp(-(fy * fy + fx * fx) / (2 * _LOWPASS_CYC ** 2)).astype(np.float32)


def estimate_shift(ref: np.ndarray, img: np.ndarray, window: Optional[np.ndarray] = None,
                   lowpass: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """Sub-pixel ``(dy, dx)`` to give ``scipy.ndimage.shift`` so ``img`` lines up with
    ``ref`` (so ``img`` sampled at ``x - shift`` matches ``ref`` at ``x``).

    Cross-correlation with the cross-power spectrum half-whitened (a sharper peak than
    plain correlation, less noise gain than full phase correlation) and low-passed,
    then a parabola through the peak in each axis.
    """
    s = estimate_shift_batch(np.asarray(ref)[None], np.asarray(img)[None], window, lowpass)[0]
    return float(s[0]), float(s[1])


def estimate_shift_batch(refs: np.ndarray, imgs: np.ndarray, window: Optional[np.ndarray] = None,
                         lowpass: Optional[np.ndarray] = None) -> np.ndarray:
    """``estimate_shift`` of ``n`` pairs of equal-size images ``(n, h, w)`` at once:
    ``(n, 2)`` float64 ``(dy, dx)``. One batched FFT per stage (``scipy.fft``, which on
    a stack of small float32 images is several times faster than ``numpy.fft``) instead
    of a Python call per pair."""
    a = np.array(refs, dtype=np.float32)
    b = np.array(imgs, dtype=np.float32)
    n, h, w = a.shape
    a -= a.mean(axis=(1, 2), keepdims=True, dtype=np.float32)
    b -= b.mean(axis=(1, 2), keepdims=True, dtype=np.float32)
    if window is not None:
        a *= window
        b *= window
    x = _fft.rfft2(a) * np.conj(_fft.rfft2(b))
    x /= np.sqrt(np.abs(x)) + 1e-9
    x *= lowpass if lowpass is not None else _lowpass((h, w))
    c = _fft.irfft2(x, s=(h, w))
    k = c.reshape(n, -1).argmax(axis=1)
    iy, ix = np.unravel_index(k, (h, w))
    r = np.arange(n)
    c0 = c[r, iy, ix]
    dy = _parabola_v(c[r, (iy - 1) % h, ix], c0, c[r, (iy + 1) % h, ix])
    dx = _parabola_v(c[r, iy, (ix - 1) % w], c0, c[r, iy, (ix + 1) % w])
    sy = iy + dy
    sx = ix + dx
    sy = np.where(sy > h / 2, sy - h, sy)
    sx = np.where(sx > w / 2, sx - w, sx)
    return np.stack([sy, sx], axis=1)


def _parabola_v(m1: np.ndarray, c0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Vertex offset (-0.5..0.5) of the parabola through three samples around a peak,
    elementwise (float64); 0 where the samples do not curve down."""
    m1, c0, p1 = (np.asarray(v, np.float64) for v in (m1, c0, p1))
    d = m1 - 2 * c0 + p1
    with np.errstate(divide='ignore', invalid='ignore'):
        v = np.clip(0.5 * (m1 - p1) / d, -0.5, 0.5)
    return np.where(d >= 0, 0.0, v)


def _shift_batch_order1(imgs: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """``ndimage.shift(img, s, order=1, mode='nearest')`` for each of ``n`` images
    ``(n, h, w)`` by its own ``(dy, dx)`` (bit for bit): the native kernel when built,
    else its numpy mirror."""
    shifts = np.ascontiguousarray(shifts, dtype=np.float64).reshape(-1, 2)
    if _native is not None and hasattr(_native, 'shift_order1_nearest_batch'):
        return np.asarray(_native.shift_order1_nearest_batch(
            np.ascontiguousarray(imgs, dtype=np.float32), shifts))
    return _shift_batch_order1_numpy(imgs, shifts)


def _shift_batch_order1_numpy(imgs: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """numpy mirror of ``astro_native.shift_order1_nearest_batch``: bilinear, the sample
    taken at ``k - s`` with the coordinate held to the frame (what ``mode='nearest'`` does
    for a linear tap), along x within each row and then between the two rows along y."""
    a = np.asarray(imgs, dtype=np.float32)
    n, h, w = a.shape

    def taps(length: int, s: np.ndarray):
        c = np.clip(np.arange(length, dtype=np.float64)[None, :] - s[:, None], 0.0, length - 1)
        i0 = np.minimum(np.floor(c).astype(np.int64), max(length - 2, 0))
        f = c - i0
        return i0, np.minimum(i0 + 1, length - 1), 1.0 - f, f

    y0, y1, wy0, wy1 = taps(h, np.asarray(shifts[:, 0], np.float64))
    x0, x1, wx0, wx1 = taps(w, np.asarray(shifts[:, 1], np.float64))
    # separable: along x within each row, then between the two rows along y
    gx0 = np.take_along_axis(a, np.broadcast_to(x0[:, None, :], a.shape), axis=2)
    gx1 = np.take_along_axis(a, np.broadcast_to(x1[:, None, :], a.shape), axis=2)
    rows = gx0 * wx0[:, None, :] + gx1 * wx1[:, None, :]
    t = (np.take_along_axis(rows, np.broadcast_to(y0[:, :, None], a.shape), axis=1) * wy0[:, :, None]
         + np.take_along_axis(rows, np.broadcast_to(y1[:, :, None], a.shape), axis=1) * wy1[:, :, None])
    return t.astype(np.float32)


def refine_shift(ref: np.ndarray, img: np.ndarray, window: Optional[np.ndarray] = None,
                 lowpass: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """``estimate_shift`` and one more pass on the shifted image: the parabola's bias
    shrinks with the residual it measures."""
    s = refine_shift_batch(np.asarray(ref)[None], np.asarray(img)[None], window, lowpass)[0]
    return float(s[0]), float(s[1])


def refine_shift_batch(refs: np.ndarray, imgs: np.ndarray, window: Optional[np.ndarray] = None,
                       lowpass: Optional[np.ndarray] = None) -> np.ndarray:
    """``refine_shift`` of ``n`` pairs ``(n, h, w)`` at once: ``(n, 2)``."""
    s = estimate_shift_batch(refs, imgs, window, lowpass)
    moved = _shift_batch_order1(imgs, s)
    return s + estimate_shift_batch(refs, moved, window, lowpass)


def auto_ap_size(disk_size: int) -> int:
    """AP box side for a planet ``disk_size`` px across: about a quarter of it, even,
    24 to 112 px (on the simulated videos a quarter beat a sixth and a third)."""
    return int(np.clip(2 * round(disk_size / 8), 24, 112))


def place_aps(ref: np.ndarray, ap_size: int) -> np.ndarray:
    """AP centres ``(n, 2)`` on a grid with half-box spacing, kept where the reference's
    box is bright planet (not sky or the faint limb), whole box inside the image."""
    h, w = ref.shape
    step = max(2, ap_size // 2)
    half = ap_size // 2
    s = ndimage.gaussian_filter(ref.astype(np.float32, copy=False), 2.0)
    bg = float(np.percentile(s, 10))
    peak = float(s.max())
    thr = bg + _AP_MIN_FRAC * (peak - bg)
    box = ndimage.uniform_filter(s, size=ap_size, mode='nearest')
    out = []
    for y in range(half, h - half + 1, step):
        for x in range(half, w - half + 1, step):
            if box[y, x] > thr:
                out.append((y, x))
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def _even_origin(c: float, size: int, limit: int) -> int:
    """Even top-left corner of a ``size`` box centred on ``c``, inside ``[0, limit)``
    (even keeps a Bayer crop's pattern unchanged)."""
    o = int(math.floor((c - size / 2) / 2)) * 2
    hi = ((limit - size) // 2) * 2
    return int(min(max(o, 0), max(hi, 0)))


def _hann(n: int, m: Optional[int] = None) -> np.ndarray:
    """2-D Hann window, ``n`` x ``n`` (or ``n`` x ``m``)."""
    w = np.hanning(n).astype(np.float32)
    return np.outer(w, w if m is None else np.hanning(m).astype(np.float32))


def _roi_shape(roi) -> Tuple[int, int]:
    """``(height, width)`` of a region of interest given as one side or a pair."""
    if isinstance(roi, (tuple, list)):
        return int(roi[0]), int(roi[1])
    return int(roi), int(roi)


def _linear_taps(coords: np.ndarray, n: int):
    """Order-1 interpolation taps ``(i0, i1, w0, w1)`` for sampling an ``n``-long axis at
    ``coords``, held to ``[0, n - 1]`` (``mode='nearest'``)."""
    c = np.clip(np.asarray(coords, np.float64), 0.0, n - 1)
    i0 = np.minimum(np.floor(c).astype(np.int64), max(n - 2, 0))
    f = c - i0
    return i0, np.minimum(i0 + 1, n - 1), 1.0 - f, f


class _ShiftField:
    """Turns per-AP values into smooth full-ROI maps.

    The APs sit on a regular grid, so the blending is done on that small grid (a
    normalised Gaussian convolution, which fills cells with no AP from their
    neighbours) and then resampled to pixels, far cheaper than filtering full-size maps.
    """

    def __init__(self, centers: np.ndarray, ap_size: int, roi):
        self.step = max(2, ap_size // 2)
        self.half = ap_size // 2
        rh, rw = _roi_shape(roi)
        self.ngy = int(math.ceil((rh - self.half) / self.step)) + 1
        self.ngx = int(math.ceil((rw - self.half) / self.step)) + 1
        self.roi = (rh, rw)
        self.gy = ((centers[:, 0] - self.half) // self.step).astype(np.int64) if len(centers) else np.zeros(0, np.int64)
        self.gx = ((centers[:, 1] - self.half) // self.step).astype(np.int64) if len(centers) else np.zeros(0, np.int64)
        self.sigma = 0.75
        cover = np.zeros((self.ngy, self.ngx), np.float32)
        cover[self.gy, self.gx] = 1.0
        self.cover = ndimage.gaussian_filter(cover, self.sigma, mode='constant')
        piy = (np.arange(rh, dtype=np.float32) - self.half) / self.step
        pix = (np.arange(rw, dtype=np.float32) - self.half) / self.step
        self.taps_y = _linear_taps(piy.astype(np.float64), self.ngy)
        self.taps_x = _linear_taps(pix.astype(np.float64), self.ngx)

    def _grid(self, values: np.ndarray, present: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        num = np.zeros((self.ngy, self.ngx), np.float32)
        den = np.zeros((self.ngy, self.ngx), np.float32)
        num[self.gy, self.gx] = values * present
        den[self.gy, self.gx] = present.astype(np.float32)
        return (ndimage.gaussian_filter(num, self.sigma, mode='constant'),
                ndimage.gaussian_filter(den, self.sigma, mode='constant'))

    def _to_pixels(self, grid: np.ndarray) -> np.ndarray:
        # ``map_coordinates(grid, [py, px], order=1, mode='nearest')``: py depends on the
        # row only and px on the column only, so the bilinear resample separates into
        # one gather-and-blend per axis (no matrix product: in the spawned workers BLAS
        # starts its own thread pool before the pool initializer can cap it, and four of
        # those spinning made this the slowest step).
        i0, i1, w0, w1 = self.taps_y
        j0, j1, v0, v1 = self.taps_x
        g = np.asarray(grid, np.float64)
        rows = g[i0] * w0[:, None] + g[i1] * w1[:, None]
        return (rows[:, j0] * v0[None, :] + rows[:, j1] * v1[None, :]).astype(np.float32)

    def shifts(self, dy: np.ndarray, dx: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ny, den = self._grid(dy, valid)
        nx, _ = self._grid(dx, valid)
        d = den + 1e-3
        return self._to_pixels(ny / d), self._to_pixels(nx / d)

    def weight(self, selected: np.ndarray, frame_selected: bool) -> np.ndarray:
        num, _ = self._grid(selected.astype(np.float32), np.ones(len(selected), bool))
        g = (num + _BG_EPS * float(frame_selected)) / (self.cover + _BG_EPS)
        return self._to_pixels(g)


# ── the stacker ───────────────────────────────────────────────────────────────────────
#
# The per-frame work runs in chunks of frame indices, in worker processes when there is
# more than one worker (threads gave no speed-up: the small FFTs and filters hold the
# GIL long enough to serialise them). A worker gets the run's fixed state once, opens
# the SER file itself, and sends back only small results (or, when stacking, its
# chunk's running sums).

_STATE: dict = {}


def _init_worker(state: dict) -> None:
    _STATE.clear()
    _STATE.update(state)
    _STATE['frames'] = open_video(state['path'])[0]


def _binned_lum(frames, i: int) -> np.ndarray:
    """Half-resolution luminance (2x2 sums; for a Bayer mosaic one full colour cell)."""
    quick = getattr(frames, 'brightness', None)       # compressed video keeps it apart
    a = np.array(frames[i] if quick is None else quick(i), dtype=np.float32)
    if a.ndim == 3:
        a = a.mean(axis=2)
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3))


def _roi_lum(i: int) -> np.ndarray:
    st = _STATE
    oy, ox = st['origins'][i]
    rh, rw = _roi_shape(st['roi'])
    lum = luminance_proxy(np.array(st['frames'][i, oy:oy + rh, ox:ox + rw]), st['pattern'])
    if st.get('derot') is not None:
        lum = _derotate_lum(lum, i)
    return lum


def _debayer_crop(raw: np.ndarray, pattern: Optional[str], method: str) -> np.ndarray:
    a = np.asarray(raw, dtype=np.float32)
    if a.ndim == 3:
        return a[:, :, ::-1].copy() if pattern == 'BGR' else a.copy()
    if not pattern:
        return np.repeat(a[:, :, None], 3, axis=2)
    from src.debayer import debayer
    return np.asarray(debayer(np.ascontiguousarray(a), pattern, method), dtype=np.float32)


def _locate_chunk(idx: Sequence[int]) -> list:
    out = []
    for i in idx:
        p = find_planet(_binned_lum(_STATE['frames'], i))
        out.append((i, None if p is None else (2 * p[0] + 0.5, 2 * p[1] + 0.5, 2 * p[2], 2 * p[3])))
    return out


def _rate_chunk(idx: Sequence[int]) -> list:
    st = _STATE
    rh, rw = _roi_shape(st['roi'])
    out = []
    if st.get('surface'):
        # the whole frame, less a border the drift moves in and out of view
        by, bx = max(2, rh // 12), max(2, rw // 12)
        inner = np.zeros((rh, rw), bool)
        inner[by:rh - by, bx:rw - bx] = True
        for i in idx:
            out.append((i, sharpness(_roi_lum(i), inner)))
        return out
    yy, xx = np.ogrid[:rh, :rw]
    r2 = (st['disk'] / 2) ** 2
    for i in idx:
        cy, cx = st['centres'][i]
        oy, ox = st['origins'][i]
        mask = (yy - (cy - oy)) ** 2 + (xx - (cx - ox)) ** 2 <= r2
        out.append((i, sharpness(_roi_lum(i), mask)))
    return out


def _measure_chunk(idx: Sequence[int]) -> list:
    st = _STATE
    ref, ref_mask = st['ref'], st['ref_mask']
    rh, rw = _roi_shape(st['roi'])
    win_roi, lp_roi = _hann(rh, rw), _lowpass((rh, rw))
    aps, centers, search = st['aps'], st['centers'], st['search']
    half = aps // 2
    win_ap = _hann(aps) if aps else None
    lp_ap = _lowpass((aps, aps)) if aps else None
    ref_patches = (np.stack([ref[y - half:y + half, x - half:x + half] for y, x in centers])
                   if len(centers) else None)
    out = []
    for i in idx:
        lum = _roi_lum(i)
        s = refine_shift(ref, lum, win_roi, lp_roi)
        aligned = _shift_batch_order1(lum[None], np.array([s]))[0]
        lvl = float(np.median(aligned[ref_mask]))
        res = np.zeros((len(centers), 4), np.float32)
        if len(centers):
            # every AP of the frame in one batch (see ``refine_shift_batch``)
            p = np.stack([aligned[y - half:y + half, x - half:x + half] for y, x in centers])
            d = refine_shift_batch(ref_patches, p, win_ap, lp_ap)
            res[:, 0] = d[:, 0]
            res[:, 1] = d[:, 1]
            res[:, 2] = sharpness_batch(p)
            res[:, 3] = (np.abs(d[:, 0]) <= search) & (np.abs(d[:, 1]) <= search)
        out.append((i, s, lvl, res))
    return out


def _warp_chunk(idx: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    st = _STATE
    frames, pad = st['frames'], st['pad']
    rh, rw = _roi_shape(st['roi'])
    surface = bool(st.get('surface'))
    fh, fw = frames.shape[1], frames.shape[2]
    bigh, bigw = rh + 2 * pad, rw + 2 * pad
    by, bx = np.meshgrid(np.arange(rh, dtype=np.float32), np.arange(rw, dtype=np.float32),
                         indexing='ij')
    sfield = (_ShiftField(st['centers'], st['aps'], (rh, rw)) if st['mode'] == 'multipoint'
              else None)
    num = np.zeros((rh, rw, 3), np.float64)
    den = np.zeros((rh, rw), np.float64)
    for i in idx:
        oy, ox = st['origins'][i]
        cy0 = int(min(max(oy - pad, 0), ((fh - bigh) // 2) * 2)) if fh >= bigh else 0
        cx0 = int(min(max(ox - pad, 0), ((fw - bigw) // 2) * 2)) if fw >= bigw else 0
        raw = np.array(frames[i, cy0:cy0 + bigh, cx0:cx0 + bigw])
        if st.get('bad') is not None:
            raw = repair_pixels(raw, st['bad'][cy0:cy0 + bigh, cx0:cx0 + bigw],
                                2 if st['pattern'] in BAYER_PATTERNS else 1)
        rgb = _debayer_crop(raw, st['pattern'], st['debayer_method']) * st['scale'][i]
        gy, gx = st['gshift'][i]
        if sfield is not None:
            sy, sx = sfield.shifts(st['ap_dy'][i], st['ap_dx'][i], st['ap_ok'][i])
            w = sfield.weight(st['sel'][i], i in st['frame_sel'])
        else:
            sy = sx = 0.0
            w = None
        qy = by - gy - sy               # in the frame's (derotated) ROI coordinates
        qx = bx - gx - sx
        d = st.get('derot')
        if d is not None:
            ccy, ccx = st['centres'][i]
            ry, rx, wr = derotation_shift(qy, qx, ccy - oy, ccx - ox, d['radius'], d['e'],
                                          d['n'], d['tilt'], d['theta'][i])
            qy = qy + ry
            qx = qx + rx
            w = wr if w is None else w * wr
        cy = qy + (oy - cy0)
        cx = qx + (ox - cx0)
        if surface:
            # a frame-filling target drifts: a pixel the frame did not see adds nothing
            # (3 px in, where the Lanczos-3 kernel still has data on both sides)
            seen = ((cy >= 2) & (cy <= raw.shape[0] - 3) & (cx >= 2)
                    & (cx <= raw.shape[1] - 3)).astype(np.float32)
            w = seen if w is None else w * seen
        planes = warp_coords_lanczos3(rgb, cy, cx)
        num += planes if w is None else planes * w[:, :, None]
        den += 1.0 if w is None else w
    return num, den


def _lanczos3_weights(r: np.ndarray) -> np.ndarray:
    """Normalised Lanczos-3 tap weights ``(..., 6)`` for fractional offsets ``r`` in
    [0, 1), taps at floor - 2 .. floor + 3 (``warp.rs``'s ``lanczos6_weights``)."""
    r = np.asarray(r, np.float64)[..., None]
    x = np.arange(-2.0, 4.0) - r
    px = np.pi * x
    with np.errstate(divide='ignore', invalid='ignore'):
        wt = np.where(np.abs(x) >= 3.0, 0.0, 3.0 * np.sin(px) * np.sin(px / 3.0) / (px * px))
    wt = np.where(x == 0.0, 1.0, wt)
    return wt / wt.sum(axis=-1, keepdims=True)


def _warp_coords_lanczos3_numpy(img: np.ndarray, cy: np.ndarray, cx: np.ndarray) -> np.ndarray:
    """numpy mirror of ``astro_native.warp_coords_lanczos3``: Lanczos-3 sample of ``img``
    (h, w, c) at input coordinates ``(cy, cx)``, taps beyond the frame from the nearest
    edge pixel. Same tap order and float64 sums as the kernel; the kernel's weights come
    from a table, so the two agree to ~1e-7 relative, not bit for bit."""
    a = np.asarray(img, np.float32)
    h, w, c = a.shape
    iy = np.asarray(cy, np.float32).astype(np.float64)
    ix = np.asarray(cx, np.float32).astype(np.float64)
    fy, fx = np.floor(iy), np.floor(ix)
    wy, wx = _lanczos3_weights(iy - fy), _lanczos3_weights(ix - fx)
    by, bx = fy.astype(np.int64) - 2, fx.astype(np.int64) - 2
    acc = np.zeros(iy.shape + (c,), np.float64)
    for ty in range(6):
        yy = np.clip(by + ty, 0, h - 1)
        ra = np.zeros_like(acc)
        for tx in range(6):
            xx = np.clip(bx + tx, 0, w - 1)
            ra += wx[..., tx, None] * a[yy, xx].astype(np.float64)
        acc += wy[..., ty, None] * ra
    return acc.astype(np.float32)


def warp_coords_lanczos3(img: np.ndarray, cy: np.ndarray, cx: np.ndarray) -> np.ndarray:
    """Lanczos-3 resample of ``img`` (h, w, c) at per-pixel input coordinates ``(cy, cx)``
    ((H, W) each), edges held (``mode='nearest'``): ``(H, W, c)`` float32. The native
    kernel when built, else its numpy mirror."""
    cy = np.ascontiguousarray(cy, dtype=np.float32)
    cx = np.ascontiguousarray(cx, dtype=np.float32)
    if _HAS_NATIVE:
        return np.asarray(_native.warp_coords_lanczos3(
            np.ascontiguousarray(img, dtype=np.float32), cy, cx))
    return _warp_coords_lanczos3_numpy(img, cy, cx)


def _one_thread_per_worker() -> None:
    """Pool initializer: the frames already run in parallel across processes, so the
    native kernels (``warp_coords_lanczos3``, the debayer) run single-threaded in each;
    rayon's own pool on top would oversubscribe the cores. (OpenBLAS starts its threads
    while the worker imports numpy, before this runs: src/__init__.py holds it to one.)"""
    for var in ('RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = '1'
    from src.worker_pool import exit_with_parent
    exit_with_parent()


def _chunks(idx: Sequence[int], n_chunks: int) -> List[List[int]]:
    idx = list(idx)
    n_chunks = max(1, min(n_chunks, len(idx)))
    return [idx[k::n_chunks] for k in range(n_chunks)]


def _run_chunk(fn, token: int, state: dict, idx: Sequence[int]):
    """Worker entry: (re)load the run state when it changed since this worker's last
    chunk, then run ``fn`` on the chunk."""
    if _STATE.get('_token') != token:
        _init_worker(state)
        _STATE['_token'] = token
    return fn(idx)


class _Runner:
    """Runs chunk functions in this process (one worker) or in one spawn-context process
    pool kept for the whole run, ticking progress and the cancel check between chunks.
    Each pass's state goes with its chunks (it is small: the per-frame shifts and the
    reference); a worker reloads it once per pass."""

    def __init__(self, workers: int, tick: Callable[[str, int, int], None]):
        self.workers = max(1, workers)
        self.tick = tick
        self.pool = None
        self.state: dict = {}
        self.token = 0

    def start(self, state: dict) -> None:
        self.state = dict(state)
        self.token += 1
        if self.workers > 1 and self.pool is None:
            from concurrent.futures import ProcessPoolExecutor

            from src.utils import mp_context
            self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp_context(),
                                            initializer=_one_thread_per_worker)

    def map(self, fn, idx: Sequence[int], label: str, per_worker: int = 6):
        chunks = _chunks(idx, self.workers * per_worker)
        self.tick(label, 0, len(chunks))
        if self.pool is None:
            for k, c in enumerate(chunks, 1):
                yield _run_chunk(fn, self.token, self.state, c)
                self.tick(label, k, len(chunks))
            return
        futures = [self.pool.submit(_run_chunk, fn, self.token, self.state, c)
                   for c in chunks]
        try:
            for k, f in enumerate(futures, 1):
                yield f.result()
                self.tick(label, k, len(chunks))
        except BaseException:
            for f in futures:
                f.cancel()
            raise

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


def _measure_drift(ok: Sequence[int], times: np.ndarray, quality: dict, roi: int,
                   disk: int) -> Tuple[np.ndarray, float]:
    """(drift (dy, dx) px, time between the two halves in s): how far features near the
    centre of the disk moved from the first third of the capture to the last, measured on
    the sharpest frames of each third, aligned on the disk's centre. Runs in this process
    with ``_STATE`` loaded (before derotation is set)."""
    st = _STATE
    order = sorted(ok, key=lambda i: times[i])
    k = max(1, len(order) // 3)
    parts = []
    mid = roi / 2.0
    for grp in (order[:k], order[-k:]):
        best = sorted(grp, key=lambda i: -quality[i])[:max(3, min(60, len(grp) // 4))]
        acc = np.zeros((roi, roi), np.float64)
        for i in best:
            cy, cx = st['centres'][i]
            oy, ox = st['origins'][i]
            acc += ndimage.shift(_roi_lum(i), (mid - (cy - oy), mid - (cx - ox)), order=1,
                                 mode='nearest')
        m = (acc / len(best)).astype(np.float32)
        # features only: limb darkening and the disk's edge would pin the peak at zero
        m = m - ndimage.gaussian_filter(m, max(2.0, 0.08 * disk))
        parts.append((m, float(np.mean([times[i] for i in best]))))
    yy, xx = np.ogrid[:roi, :roi]
    rr = np.sqrt((yy - mid) ** 2 + (xx - mid) ** 2)
    win = np.clip((0.55 * disk / 2 - rr) / (0.15 * disk / 2), 0.0, 1.0).astype(np.float32)
    s = refine_shift(parts[0][0], parts[1][0], win, _lowpass((roi, roi)))
    return -np.asarray(s, dtype=np.float64), parts[1][1] - parts[0][1]


def stack_ser(path: str, mode: str = 'multipoint', keep: float = 0.25, ap_size: int = 0,
              debayer_method: str = 'rcd', workers: int = 0,
              progress: Optional[Callable[[str, int, int], None]] = None,
              cancel: Optional[Callable[[], None]] = None,
              derotate=None, pole_angle: Optional[float] = None,
              pole_tilt: float = 0.0, bayer: str = 'auto',
              surface: str = 'auto', name: Optional[str] = None) -> PlanetaryResult:
    """Stack one video file (SER, AVI, MP4, MOV). ``mode`` 'frame' (whole-frame alignment) or 'multipoint'.
    ``workers`` 0 = up to 8 processes, 1 = this process only. ``derotate``: a planet name
    or rotation period in hours to derotate to the capture's middle (None = off);
    ``pole_angle`` the north pole's position angle on the image in degrees counter-clockwise
    from up (None = measured); ``pole_tilt`` the sub-observer latitude in degrees.
    ``bayer``: 'auto' (an unlabelled 8/16-bit AVI is checked for a colour mosaic), 'none'
    (mono), or a pattern (RGGB, BGGR, GRBG, GBRG) for 2-D frames. ``surface``: 'auto'
    (a target that fills or runs off the frame is stacked over the whole frame), 'on' or
    'off'.
    MP4, MOV and compressed AVI are unpacked to a temporary raw file first (``io_video``)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    if not 0.0 < keep <= 1.0:
        raise ValueError(f"keep must be in (0, 1], not {keep}")
    if surface not in ('auto', 'on', 'off'):
        raise ValueError(f"surface must be auto, on or off, not {surface!r}")
    from src import io_video
    if io_video.is_compressed(path):
        def _unpack_tick(label, done, total):
            if cancel is not None:
                cancel()
            if progress is not None:
                progress(label, done, total)

        t0 = time.time()
        raw, unpack_notes = io_video.unpack(path, _unpack_tick)
        try:
            res = stack_ser(raw, mode, keep, ap_size, debayer_method, workers, progress, cancel,
                            derotate, pole_angle, pole_tilt, bayer, surface, name=os.path.basename(path))
        finally:
            io_video.discard(raw)
        res.notes[:0] = unpack_notes
        res.compressed = True
        res.seconds = time.time() - t0
        return res
    name = name or os.path.basename(path)
    t0 = time.time()
    notes: List[str] = []
    frames, _info, pattern = open_video(path)
    n = int(frames.shape[0])
    fh, fw = int(frames.shape[1]), int(frames.shape[2])
    pattern = _choose_pattern(frames, pattern, bayer, path, notes)
    # a bright surface covering the frame (needed before 'auto' may stack as one)
    surface_seen = surface == 'auto' and frames_look_surface(frames)
    del frames
    workers = workers or min(8, os.cpu_count() or 1)
    if n < 40:
        workers = 1          # starting processes would cost more than the work

    def _tick(label, done, total):
        if cancel is not None:
            cancel()
        if progress is not None:
            progress(label, done, total)

    run = _Runner(workers, _tick)
    state = {'path': path, 'pattern': pattern}
    try:
        # 1. the planet in every frame; its size from all of them
        run.start(state)
        found = {}
        for part in run.map(_locate_chunk, range(n), 'Planetary: finding the planet'):
            found.update({i: p for i, p in part if p is not None})
        ok = sorted(found)
        short = min(fh, fw)
        on_surface = surface == 'on'
        if surface == 'auto' and surface_seen:
            if len(ok) * 2 < n:
                on_surface = True
            else:
                big = np.percentile([max(found[i][2], found[i][3]) for i in ok], 90)
                cut = sum(_touches_edge(found[i], fh, fw) for i in ok)
                on_surface = bool(big >= _SURFACE_DISK_FRAC * short or cut * 2 > len(ok))
        if on_surface:
            # the Moon or the Sun filling (or running off) the frame: the whole frame is
            # the region, every frame is used, and the drift is the whole-frame shift
            roi = ((fh // 2) * 2, (fw // 2) * 2)
            ok = list(range(n))
            disk = int(min(roi))
            margin = int(max(16, 0.1 * disk))
            origins = {i: (0, 0) for i in ok}
            centres = {i: (roi[0] / 2.0, roi[1] / 2.0) for i in ok}
            notes.append('the target fills or runs off the frame: stacked as a surface '
                         '(Moon or Sun) over the whole frame')
        else:
            if len(ok) < 3:
                raise ValueError(f'No planet found in {name} '
                                 f'({len(ok)} of {n} frames): the planetary stacker needs a '
                                 'bright disk on a dark sky, or --planetary-surface on for '
                                 'the Moon or the Sun filling the frame')
            disk = int(np.percentile([max(found[i][2], found[i][3]) for i in ok], 90))
            margin = int(max(16, 0.15 * disk))
            roi = int(2 * math.ceil((disk * 1.2 + 2 * margin) / 2))
            roi = min(roi, (short // 2) * 2)
            origins = {i: (_even_origin(found[i][0], roi, fh), _even_origin(found[i][1], roi, fw))
                       for i in ok}
            centres = {i: found[i][:2] for i in ok}
        rh, rw = _roi_shape(roi)
        state.update(roi=roi, disk=disk, origins=origins, centres=centres,
                     surface=on_surface)

        # 2. whole-frame sharpness on the planet itself
        run.start(state)
        quality = {}
        for part in run.map(_rate_chunk, ok, 'Planetary: rating frames'):
            quality.update(dict(part))
        ranked = sorted(ok, key=lambda i: -quality[i])

        # 2b. derotation: every frame's luminance (and later its colour) warped on the sphere
        # to the capture's middle, before the reference and the alignment see it
        derot_info = None
        period_h = rotation_period_hours(derotate)
        if period_h is not None and on_surface:
            notes.append('derotation skipped: it is for a planet disk, not a surface')
        elif period_h is not None:
            derot_info = _plan_derotation(path, ok, quality, state, roi, disk, period_h,
                                          pole_angle, pole_tilt, notes)

        # 3. reference: the best frames, aligned to the best one, averaged
        _init_worker(state)
        _STATE['_token'] = None
        n_ref = int(np.clip(round(0.1 * len(ok)), 3, 50))
        win_roi, lp_roi = _hann(rh, rw), _lowpass((rh, rw))
        best = _roi_lum(ranked[0])
        acc = np.zeros((rh, rw), np.float64)
        for i in ranked[:n_ref]:
            lum = _roi_lum(i)
            acc += ndimage.shift(lum, refine_shift(best, lum, win_roi, lp_roi), order=1,
                                 mode='nearest')
        ref = (acc / n_ref).astype(np.float32)
        if on_surface:
            # the lit part (not the sky past a limb), clear of the drifting border
            lo, top = float(np.percentile(ref, 1)), float(np.percentile(ref, 99))
            ref_mask = ref > lo + 0.1 * (top - lo)
            by, bx = max(2, rh // 12), max(2, rw // 12)
            ref_mask[:by] = ref_mask[-by:] = False
            ref_mask[:, :bx] = ref_mask[:, -bx:] = False
            if ref_mask.sum() < 25:
                ref_mask = np.ones((rh, rw), bool)
        else:
            ref_disk = find_planet(ref)
            yy, xx = np.ogrid[:rh, :rw]
            if ref_disk is not None:
                ref_mask = (yy - ref_disk[0]) ** 2 + (xx - ref_disk[1]) ** 2 <= (0.4 * disk) ** 2
            else:
                ref_mask = np.ones((rh, rw), bool)
        ref_level = float(np.median(ref[ref_mask]))

        # 4-5. whole-frame shift of every frame; AP shifts and sharpness in multipoint
        mode_eff, aps, centers = 'frame', 0, np.zeros((0, 2), np.int64)
        if mode == 'multipoint':
            if ap_size and ap_size > 0:
                aps = ap_size
            else:
                aps = surface_ap_size(disk) if on_surface else auto_ap_size(disk)
            aps = int(max(8, aps - aps % 2))
            centers = place_aps_surface(ref, aps) if on_surface else place_aps(ref, aps)
            if len(centers):
                mode_eff = 'multipoint'
            else:
                notes.append('no alignment points fit on the planet; used whole-frame '
                             'alignment')
                aps = 0
        n_ap = len(centers)
        search = max(2.0, aps / 4) if aps else 0.0
        state.update(ref=ref, ref_mask=ref_mask, aps=aps, centers=centers, search=search)
        run.start(state)
        gshift, scale = {}, {}
        ap_dy = np.zeros((n, n_ap), np.float32)
        ap_dx = np.zeros((n, n_ap), np.float32)
        ap_q = np.full((n, n_ap), -np.inf, np.float32)
        ap_ok = np.zeros((n, n_ap), bool)
        for part in run.map(_measure_chunk, ok, 'Planetary: aligning'):
            for i, s, lvl, res in part:
                gshift[i] = s
                scale[i] = float(np.clip(ref_level / lvl, 0.5, 2.0)) if lvl > 0 else 1.0
                ap_dy[i], ap_dx[i], ap_q[i] = res[:, 0], res[:, 1], res[:, 2]
                ap_ok[i] = res[:, 3] > 0

        # a frame whose whole-frame shift is far off the rest did not lock on the planet
        gs = np.array([gshift[i] for i in ok])
        off = np.hypot(*(gs - np.median(gs, axis=0)).T)
        lim = max(margin / 2, 6 * float(np.median(off)) + 2.0)
        usable = [i for i, o in zip(ok, off) if o <= lim]
        n_keep = max(1, int(round(keep * len(usable))))
        frame_sel = set(sorted(usable, key=lambda i: -quality[i])[:n_keep])
        sel = np.zeros((n, n_ap), bool)
        if mode_eff == 'multipoint':
            u = np.array(usable)
            for j in range(n_ap):
                cand = u[ap_ok[u, j]]
                if len(cand):
                    sel[cand[np.argsort(-ap_q[cand, j])[:n_keep]], j] = True
            used = [i for i in usable if sel[i].any() or i in frame_sel]
        else:
            used = sorted(frame_sel)

        # 5b. weak and hot pixels of the sensor: the target's drift tells them from its detail
        _tick('Planetary: checking the sensor', 0, 1)
        rows, cols = find_bad_pixels(open_video(path)[0],
                                     {i: np.subtract(origins[i], gshift[i]) for i in usable}, pattern)
        if len(rows):
            state['bad'] = np.zeros((fh, fw), bool)
            state['bad'][rows, cols] = True
            notes.append(f'{len(rows)} weak or hot pixels of the camera repaired')

        # 6. resample each used frame once through its shift field, add with its weight
        pad = int(2 * math.ceil((search + 6) / 2))
        state.update(mode=mode_eff, pad=pad, debayer_method=debayer_method,
                     gshift=gshift, scale=scale, frame_sel=frame_sel,
                     ap_dy=ap_dy, ap_dx=ap_dx, ap_ok=ap_ok, sel=sel)
        for key in ('ref', 'ref_mask'):
            state.pop(key, None)
        run.start(state)
        num = np.zeros((rh, rw, 3), np.float64)
        den = np.zeros((rh, rw), np.float64)
        for part_num, part_den in run.map(_warp_chunk, used, 'Planetary: stacking',
                                          per_worker=2):
            num += part_num
            den += part_den
    finally:
        run.close()
        _STATE.clear()
    stack = (num / np.maximum(den, 1e-9)[:, :, None]).astype(np.float32)
    if on_surface:
        stack = crop_to_coverage(stack, den)
    return PlanetaryResult(stack=stack, mode=mode_eff, n_frames=n, n_usable=len(usable),
                           n_keep=n_keep, ap_size=aps, ap_centers=centers, disk_size=disk,
                           seconds=time.time() - t0, notes=notes, derotation=derot_info,
                           surface=on_surface, pattern=pattern)


def _choose_pattern(frames, pattern: Optional[str], bayer: str, path: str,
                    notes: List[str]) -> Optional[str]:
    """The colour layout to read the frames with: the file's own unless ``bayer``
    says otherwise; an unlabelled 2-D AVI (``pattern`` None) is checked for a mosaic."""
    two_d = len(frames.shape) == 3
    b = (bayer or 'auto').strip().upper()
    if b in BAYER_PATTERNS:
        if not two_d or pattern in ('RGB', 'BGR'):
            notes.append(f'--video-bayer {b} ignored: the video is already colour')
            return pattern
        return b
    if b == 'NONE':
        return pattern if pattern in ('RGB', 'BGR') else None
    if b != 'AUTO':
        raise ValueError(f"bayer must be auto, none or one of {BAYER_PATTERNS}, not {bayer!r}")
    if pattern is None and two_d and path.lower().endswith('.avi'):
        found, note = detect_mosaic(frames)
        if note:
            notes.append(note)
        return found
    return pattern


def _plan_derotation(path, ok, quality, state, roi, disk, period_h, pole_angle, pole_tilt,
                     notes) -> Optional[dict]:
    """Work out the derotation (axis, direction, per-frame angle) and put it in ``state``.
    Returns a summary for the header and the log, or None with a note when it is skipped."""
    times = ser_timestamps(path)
    if times is None:
        notes.append('derotation skipped: the video has no per-frame timestamps (a SER '
                     'file written with timestamps, an MP4 or a MOV is needed)')
        return None
    omega = 2.0 * math.pi / (period_h * 3600.0)
    radius = disk / 2.0
    span = float(times[ok].max() - times[ok].min())
    if omega * span * radius < 0.5:
        notes.append(f'derotation skipped: the planet turns less than half a pixel in this '
                     f'{span:.0f} s capture')
        return None
    _init_worker(state)
    _STATE['_token'] = None
    drift, dt = _measure_drift(ok, times, quality, roi, disk)
    _STATE.clear()
    expected = omega * dt * radius
    mag = float(np.hypot(*drift))
    if pole_angle is not None:
        e, nv = axes_from_pole_angle(float(pole_angle))
        along = float(drift[1] * e[0] + drift[0] * e[1])
        if abs(along) >= 0.3 * expected:
            sense = 1.0 if along > 0 else -1.0
        else:
            sense = 1.0
            notes.append('derotation: the direction of rotation could not be measured; '
                         'assumed the planet turns toward the right of the pole angle '
                         '(an unmirrored image)')
        pa = float(pole_angle)
    else:
        if not 0.3 * expected <= mag <= 3.0 * expected:
            notes.append(f'derotation skipped: the features drifted {mag:.1f} px where the '
                         f'rotation predicts {expected:.1f} px; give --planetary-pole-angle '
                         'to derotate anyway')
            return None
        e = (float(drift[1] / mag), float(drift[0] / mag))
        nv = (e[1], -e[0])
        sense = 1.0
        pa = math.degrees(math.atan2(-nv[0], -nv[1]))
    if sense < 0:
        e = (-e[0], -e[1])
    t_ref = float(np.median(times[ok]))
    theta = {int(i): omega * (float(times[i]) - t_ref) for i in ok}
    state['derot'] = dict(radius=radius, e=e, n=nv, tilt=math.radians(float(pole_tilt)),
                          theta=theta)
    return {'period_h': period_h, 'pole_angle_deg': round(pa % 360.0, 1),
            'span_s': round(span, 1), 'drift_px': round(mag, 2),
            'expected_px': round(expected, 2),
            'max_turn_deg': round(math.degrees(omega * span / 2.0), 2)}


def white_balance_disk(rgb: np.ndarray, surface: bool = False) -> np.ndarray:
    """Equal channel means over the bright disk (one gain per channel: stays linear).
    ``surface``: the sky level is the darkest 0.1% (a frame-filling Moon has little or
    no sky, and its darkest 10% is lit ground whose colour must not stay as an offset)."""
    lum = rgb.mean(axis=2)
    s = ndimage.gaussian_filter(lum, 2.0)
    bg = float(np.percentile(s, 10))
    mask = s > bg + 0.3 * (float(s.max()) - bg)
    if mask.sum() < 25:
        return rgb
    sky = np.percentile(rgb.reshape(-1, 3), 0.1 if surface else 10, axis=0)
    means = rgb[mask].mean(axis=0) - sky
    if np.any(means <= 0):
        return rgb
    gains = means.mean() / means
    return ((rgb - sky) * gains + sky).astype(np.float32)


SHARPEN = 1.5                   # the preview's sharpening unless a look or the editor says otherwise


def sharpen_preview(rgb: np.ndarray, amount: float = SHARPEN) -> np.ndarray:
    """Two-layer unsharp mask (fine and medium detail) for the preview JPEG only."""
    g1 = ndimage.gaussian_filter(rgb, (1.0, 1.0, 0))
    g2 = ndimage.gaussian_filter(rgb, (2.5, 2.5, 0))
    return rgb + amount * (rgb - g1) + 0.6 * amount * (g1 - g2)


def display(rgb: np.ndarray, sharpen: float = SHARPEN, surface: bool = False) -> np.ndarray:
    """The display image in [0, 1] of a linear planetary stack: sharpened (``sharpen_preview``),
    sky to black, the disk's bright end to white, gamma 1/1.2. The black and white points come
    from the stack before sharpening, so the slider does not move them. ``surface``: the black
    point at the darkest 0.5%, not the darkest 10%, so a frame-filling Moon keeps its dark maria."""
    img = sharpen_preview(rgb, sharpen) if sharpen else rgb
    lum = rgb.mean(axis=2)
    black = float(np.percentile(lum, 0.5 if surface else 10))
    white = float(np.percentile(lum, 99.9))
    if white <= black:
        white = black + 1.0
    return (np.clip((img - black) / (white - black), 0, 1) ** (1 / 1.2)).astype(np.float32)


def render_preview(rgb: np.ndarray, sharpen: float = SHARPEN, surface: bool = False,
                   finish: Optional[dict] = None) -> np.ndarray:
    """``display`` in 8 bits. ``finish``: detail, curves and colour of a saved look
    (``src/finish.py``)."""
    from src.finish import apply_finish
    x = apply_finish(display(rgb, float(sharpen), surface), finish, rgb)
    return (x * 255 + 0.5).astype(np.uint8)


def preview_kw(surface: bool, args=None) -> dict:
    """The stretch settings of a planetary picture: ``--look`` gives the sharpening and the
    finishing (its stretch is for the deep sky)."""
    from src.stretch_editor import PLANET, look_settings
    look = look_settings(args.look) if args is not None and getattr(args, 'look', None) else {}
    return {'stretch': PLANET, 'color': 'preserve', 'surface': bool(surface),
            'sharpen': float(look.get('sharpen', SHARPEN)), 'finish': look.get('finish')}


def sharpness_report(rgb: np.ndarray) -> float:
    """The same sharpness measure as the frame ranking, on a stack's luminance over its
    disk: for comparing stacks of the same video."""
    lum = rgb.mean(axis=2)
    p = find_planet(lum)
    if p is None:
        return sharpness(lum)
    yy, xx = np.ogrid[:lum.shape[0], :lum.shape[1]]
    mask = (yy - p[0]) ** 2 + (xx - p[1]) ** 2 <= (0.4 * max(p[2], p[3])) ** 2
    return sharpness(lum, mask)


# ── command line ──────────────────────────────────────────────────────────────────────

VIDEO_EXTENSIONS = ('.ser', '.avi') + COMPRESSED_EXTENSIONS


def open_video(path: str):
    """``(frames, info, pattern)`` for a SER or AVI file, or the raw file of an unpacked
    MP4/MOV. A compressed file itself gives a few frames spread through it, enough to see what
    it shows (``stack_ser`` unpacks it)."""
    from src import io_video
    if io_video.is_raw(path):
        return io_video.RawVideo(path), {}, 'RGB'
    if path.lower().endswith('.avi'):
        from src.io_avi import CompressedAvi, open_avi
        try:
            return open_avi(path)
        except CompressedAvi:
            return io_video.probe(path), {}, 'RGB'
    if path.lower().endswith(COMPRESSED_EXTENSIONS):
        return io_video.probe(path), {}, 'RGB'
    from src.io_ser import open_ser
    return open_ser(path)


def video_files_in(directory: str) -> List[str]:
    return sorted(os.path.join(directory, f) for f in os.listdir(directory)
                  if f.lower().endswith(VIDEO_EXTENSIONS)
                  and os.path.isfile(os.path.join(directory, f)))


def looks_planetary(path: str, n_probe: int = 5) -> bool:
    """True when ``path`` is a video of a planet: in most of a few frames spread through
    it, one bright disk at least 20 px across and clear of the frame edge holds most of
    the light above the sky. A star field (light spread over many small stars) or a
    disk that fills the frame (the Moon or the Sun up close) is not."""
    try:
        frames, _info, pattern = open_video(path)
    except Exception:
        return False
    n = int(frames.shape[0])
    if n < 2:
        return False
    fh, fw = int(frames.shape[1]), int(frames.shape[2])
    hits = 0
    idx = np.unique(np.linspace(0, n - 1, min(n_probe, n)).astype(int))
    for i in idx:
        lum = luminance_proxy(np.asarray(frames[i]), pattern)
        found = find_planet(lum)
        if found is None:
            continue
        cy, cx, h, w = found
        if max(h, w) < 20 or h > 0.9 * fh or w > 0.9 * fw:
            continue
        s = ndimage.gaussian_filter(lum.astype(np.float32, copy=False), 2.0)
        light = np.clip(s - float(np.percentile(s, 10)), 0, None)
        total = float(light.sum())
        y0, y1 = int(max(0, cy - h)), int(min(fh, cy + h + 1))
        x0, x1 = int(max(0, cx - w)), int(min(fw, cx + w + 1))
        if total > 0 and float(light[y0:y1, x0:x1].sum()) >= 0.5 * total:
            hits += 1
    del frames
    return hits * 2 > len(idx)


def output_paths(sers: Sequence[str], output: str) -> List[str]:
    if len(sers) == 1:
        return [output]
    stem, ext = os.path.splitext(output)
    return [f"{stem}_{os.path.splitext(os.path.basename(s))[0]}{ext or '.fits'}" for s in sers]


def save_result(res: PlanetaryResult, video_path: str, output: str, args=None) -> None:
    from src import fits_file as fits
    from src.utils import read_version
    rgb = white_balance_disk(res.stack, surface=res.surface)
    hdr = fits.Header()
    if res.compressed:
        hdr['RAWSTACK'] = (False, 'from compressed video: not linear')
        hdr['VIDCOMPR'] = (True, 'brightness as the camera encoded it (gamma)')
    else:
        hdr['RAWSTACK'] = (True, 'linear stack, not post-processed')
    hdr['NFRAMES'] = (res.n_keep, 'frames stacked per pixel')
    hdr['PLANALGN'] = (res.mode, 'planetary alignment: frame or multipoint')
    hdr['PLANKEEP'] = (round(res.n_keep / max(res.n_usable, 1), 4), 'fraction of frames kept')
    hdr['PLANAPS'] = (int(len(res.ap_centers)), 'alignment points')
    hdr['PLANAPSZ'] = (int(res.ap_size), 'alignment point box (px)')
    hdr['VIDFILE'] = os.path.basename(video_path)[:68]
    hdr['VIDNFRM'] = (res.n_frames, 'frames in the video file')
    hdr['VIDUSED'] = (res.n_usable, 'frames with the planet found and aligned')
    if res.surface:
        hdr['PLANSURF'] = (True, 'stacked as a frame-filling surface (Moon, Sun)')
    if res.pattern in BAYER_PATTERNS:
        hdr['BAYERIN'] = (res.pattern, 'colour layout the video was read with')
    if res.derotation:
        d = res.derotation
        hdr['DEROT'] = (True, 'frames derotated to the capture middle')
        hdr['DEROTPER'] = (round(d['period_h'], 6), 'rotation period used (h)')
        hdr['DEROTPA'] = (d['pole_angle_deg'], 'pole angle on the image (deg CCW from up)')
        hdr['DEROTSPN'] = (d['span_s'], 'capture span derotated (s)')
    try:
        hdr['SWCREATE'] = f'OriginStack {read_version()}'
    except Exception:
        _log.debug("planetary: no version for header", exc_info=True)
    write_fits(fits.PrimaryHDU(np.transpose(rgb, (2, 0, 1)).astype(np.float32), header=hdr), output)
    from src.io_fits import preview_exports, render_preview_rgb_float, to_uint8, write_final_images
    kw = preview_kw(res.surface, args)
    jpg = os.path.splitext(output)[0] + '.jpg'
    exports = preview_exports(args) if args is not None else ()
    img = render_preview_rgb_float(rgb, **kw)
    write_final_images(img, jpg, exports)
    title = ' '.join(os.path.splitext(os.path.basename(video_path))[0].replace('_', ' ').split())[:60] or None
    line = f'best {res.n_keep} of {res.n_frames} video frames'
    want_card = bool(args is not None and getattr(args, 'share_card', False))
    share_text = getattr(args, 'share_text', None) if args is not None else None
    from src.ui_events import get_ui_events
    ui = get_ui_events()
    if ui.active:                # the window shows it and can sharpen it live (the Finish tab)
        ui.publish_image(to_uint8(img), 'final', 'Final (planetary)', max_dim=1400)
        ui.remember_final_preview(rgb, jpg, args, kw=kw,
                                  share={'title': title, 'fields': [('Frames', line)],
                                         'text': share_text, 'on': want_card})
    if want_card:
        try:
            from src.share_card import CREDIT, write_share_card
            card = write_share_card(jpg, title, [line, CREDIT], share_text)
            if card:
                from src.utils import safe_print
                safe_print(f"  Share card: {os.path.basename(card)}")
        except Exception:
            _log.warning("planetary: share card not written", exc_info=True)
    export = (getattr(args, 'export', None) or '') if args is not None else ''
    if 'tiff' in [e.strip().lower() for e in export.split(',')]:
        from src.pipeline import _save_tiff
        _save_tiff(rgb, output, args)


def run_planetary_directory(directory: str, output: str, args) -> List[str]:
    """``--planetary-align``: stack every video file in ``directory`` with this module.
    Returns the FITS paths written."""
    from src.models import check_cancel
    from src.utils import safe_print
    mode = getattr(args, 'planetary_align', 'multipoint')
    keep = float(getattr(args, 'planetary_keep', 0.25))
    ap_size = int(getattr(args, 'planetary_ap_size', 0) or 0)
    method = getattr(args, 'debayer_method', 'rcd') or 'rcd'
    sers = video_files_in(directory)
    if not sers:
        safe_print(f"  ERROR: --planetary-align needs SER, AVI, MP4 or MOV video; none in {directory}")
        raise SystemExit(1)
    try:
        from src.ui_events import get_ui_events
        ui = get_ui_events()
        progress = ui.progress
    except Exception:
        progress = None
    ev = getattr(args, '_cancel_event', None)
    written = []
    for ser, out in zip(sers, output_paths(sers, output)):
        safe_print(f"\nPlanetary stack ({mode}, keep {keep:.0%}): {os.path.basename(ser)}")
        res = stack_ser(ser, mode=mode, keep=keep, ap_size=ap_size, debayer_method=method,
                        workers=int(getattr(args, 'parallel', 0) or 0), progress=progress,
                        cancel=lambda: check_cancel(ev, "cancelled during planetary stacking"),
                        derotate=getattr(args, 'planetary_derotate', None),
                        pole_angle=getattr(args, 'planetary_pole_angle', None),
                        pole_tilt=float(getattr(args, 'planetary_pole_tilt', 0.0) or 0.0),
                        bayer=getattr(args, 'video_bayer', 'auto') or 'auto',
                        surface=getattr(args, 'planetary_surface', 'auto') or 'auto')
        for note in res.notes:
            safe_print(f"  Note: {note}")
        aps = (f", {len(res.ap_centers)} alignment points of {res.ap_size} px"
               if res.mode == 'multipoint' else '')
        what = (f"Surface {res.stack.shape[1]} x {res.stack.shape[0]} px" if res.surface
                else f"Planet {res.disk_size} px across")
        safe_print(f"  {what}; {res.n_usable} of {res.n_frames} frames "
                   f"usable, {res.n_keep} kept per pixel{aps}; {res.seconds:.1f} s")
        if res.derotation:
            d = res.derotation
            safe_print(f"  Derotated {d['span_s']:.0f} s of capture to its middle "
                       f"(up to {d['max_turn_deg']:.1f} deg of spin; pole angle "
                       f"{d['pole_angle_deg']:.0f} deg)")
        save_result(res, ser, out, args)
        safe_print(f"  Wrote {out} ({'not linear' if res.compressed else 'linear'}) and {os.path.splitext(out)[0]}.jpg (sharpened preview)")
        written.append(out)
    return written
