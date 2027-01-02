"""Total solar eclipse: one high-dynamic-range corona from a run of exposures.

``python originstack.py eclipse PHOTOS... -o corona.fits`` reads the photos of totality
(``eclipse_frames``), aligns them and merges them into one linear picture:

1. **Moon.** Its limb gives every frame's position to a fraction of a pixel. It is not the
   position of the corona: the Moon slides across the Sun by about half an arcsecond a second.
2. **Sun.** The corona itself is matched frame against frame (``match_corona``): the logarithm
   of two exposures of one scene differs by a constant, so shift, rotation and brightness ratio
   come out of one least-squares fit, with the Moon and everything clipped or noisy left out.
   Corona and prominences belong to the Sun and are aligned on it; the Moon's own disk
   (earthshine) is aligned on the Moon.
3. **Merge.** Every pixel is the inverse-variance mean of the frames that measured it, on one
   brightness scale. Clipped samples are left out. Faint ones are *not* cut at a noise floor:
   keeping only the values above it keeps the upward noise and brightens the outer corona;
   their small weight is what keeps them from adding noise.

The FITS output is linear and holds only what was measured. The JPEG beside it is the finished
picture, with the streamers brought out (``eclipse_filters``).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from src import fits_file as fits
from src.eclipse_filters import DEFAULT_PRESET, DEFAULT_STRENGTH, LUMA, PRESETS, finished_rgb, plain_rgb
from src.eclipse_frames import EclipseFrame, UnusableFrame, expand_inputs, group_brackets, linear_rgb, load_frame
from src.models import RunCancelled
from src.ui_events import get_ui_events
from src.utils import atomic_path, progress_bar, progress_disabled, safe_print, write_fits

try:
    from PIL import Image
except ImportError:      # optional dependency (OS002)
    Image = None

_log = logging.getLogger("originstack")

# Moon radius, in pixels, of the reduced images the corona is matched on.
MATCH_RADIUS = 110
# The match uses the corona between these distances from the Moon's centre, in its radii.
MATCH_INNER, MATCH_OUTER = 1.07, 3.2
MATCH_MIN_SNR = 12.0
MATCH_MIN_PIXELS = 1500
# A frame whose brightness is off its exposure by more than this factor is not of the same
# scene (a filter, thick cloud, sunlight at second or third contact).
MAX_GAIN = 1.6
# A frame that clips where the others say it should not, over this share of the Moon's area,
# holds direct sunlight.
MAX_SURPRISE = 0.01
# A sharp limb is round to a few thousandths of its radius, a little worse where the corona
# beside it is burnt out. Camera shake during the exposure doubles it: 0.027 to 0.035.
MAX_LIMB_SCATTER = 0.015
SMEARED = "the Moon's edge is smeared (camera shake?)"
# A frame whose Sun is this far (in Moon radii) off the Moon's path was matched on something
# else: at third contact, on the glare of the first sunlight.
MAX_OFF_PATH = 0.015
# The Moon's slide across the Sun, in Moon radii per second: 0.25 to 0.7 arcseconds.
SLIDE_RANGE = (0.25 / 980, 0.7 / 980)
# Without a measured path, a photo this close in time stands in for it: the Moon slides about
# 2 arcseconds meanwhile, 0.8 px for a Moon of 400 px radius.
NEAR_SECONDS = 4.0
# Rows of the picture worked on at a time while merging.
BAND_ROWS = 128
# Sensor noise when nothing better is known: a full-frame pixel at ISO 100.
FULL_WELL, READ_ELECTRONS = 60000.0, 4.0


@dataclass
class Pose:
    """Where the Sun is in a frame: frame = sun + R(angle) x (sun-centred output offset)."""
    sun: np.ndarray                      # (y, x) in the crop
    angle: float = 0.0                   # radians
    gain: float = 1.0                    # the frame's brightness over what its exposure says

    def rotation(self) -> np.ndarray:
        c, s = np.cos(self.angle), np.sin(self.angle)
        return np.array([[c, s], [-s, c]])       # on (y, x)

    def to_frame(self, dy, dx) -> Tuple[np.ndarray, np.ndarray]:
        # plain floats: a numpy float64 would turn float32 grids into float64 ones
        (a, b), (c, d) = self.rotation().tolist()
        y, x = float(self.sun[0]), float(self.sun[1])
        return y + a * dy + b * dx, x + c * dy + d * dx

    def from_frame(self, yx) -> np.ndarray:
        return self.rotation().T @ (np.asarray(yx, float) - self.sun)


@dataclass
class EclipseResult:
    image: np.ndarray                    # (H, W, 3) linear, white-balanced, 1.0 = brightest corona
    frames: List[EclipseFrame]           # those used
    poses: List[Pose]
    moons: np.ndarray                    # (n, 2) the Moon per frame, offset from the output's origin
    moon_at: np.ndarray                  # the Moon as drawn, offset from the output's origin
    sun_at: Tuple[int, int]              # the output's origin: the Sun's (y, x) in the picture
    radius: float
    slide: Optional[np.ndarray]          # (y, x) pixels per second, None when not measurable
    slide_rms: Optional[float]
    left_out: List[Tuple[str, str]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    noise: Optional[np.ndarray] = None   # (H, W) expected noise of the brightness, in the image's
    # units; infinite where every photo is burnt out or masked, NaN where no photo reaches
    matrix: Optional[np.ndarray] = None  # (3, 3) the image's colours to linear sRGB, None if unknown


def _track(items, desc: str, cancel=None):
    """Go through ``items`` one photo at a time: progress on the console and in the desktop
    window, and a stop between two photos once ``cancel`` (a ``threading.Event``) is set."""
    items = list(items)
    ui = get_ui_events()
    ui.progress(desc, 0, len(items))
    for n, item in enumerate(progress_bar(items, desc=desc, unit='photo', disable=progress_disabled()), 1):
        if cancel is not None and cancel.is_set():
            raise RunCancelled('cancelled by the user')
        yield item
        ui.progress(desc, n, len(items))


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def _noise(frame: EclipseFrame) -> Tuple[float, float]:
    """``(read variance, variance per unit of signal)`` in white-level units."""
    per_e = frame.iso / 100.0 / FULL_WELL
    step = 1.0 / max(frame.white - float(frame.black.mean()), 1.0)
    return (READ_ELECTRONS * per_e) ** 2 + step ** 2 / 12, per_e


@dataclass
class _Small:
    """A frame reduced for matching, in white-level units, with everything that does not
    depend on its pose worked out once."""
    lum: np.ndarray
    clipped: np.ndarray                  # share of clipped pixels per reduced pixel
    weight: np.ndarray                   # inverse variance of the brightness, 0 where unusable
    strong: np.ndarray                   # well above the noise, and so are its neighbours


def _reduce(frame: EclipseFrame, b: int, moon, moon_r: float, k: float) -> _Small:
    rgb, clipped = linear_rgb(frame)
    h, w = rgb.shape[0] // b * b, rgb.shape[1] // b * b

    def down(a):
        return a[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3), dtype=np.float32)
    lum = down(rgb @ np.array([0.25, 0.5, 0.25], np.float32))
    bad = down(clipped.astype(np.float32))
    v0, v1 = _noise(frame)
    n = max(b * b / 2.0, 1.0)            # a demosaiced luminance averages about b*b/2 samples
    level = np.maximum(ndimage.uniform_filter(lum, 5), 0)
    var = (v0 + v1 * level) / n
    yy, xx = np.ogrid[:lum.shape[0], :lum.shape[1]]
    dist = np.hypot(yy - moon[0], xx - moon[1])
    ok = ~ndimage.binary_dilation(bad > 0) & (dist > MATCH_INNER * moon_r) & (dist < MATCH_OUTER * moon_r)
    strong = ndimage.binary_erosion(ok & (level > MATCH_MIN_SNR * np.sqrt(var)) & (lum > 0), iterations=2)
    return _Small(lum, bad, np.where(ok, k * k / var, 0).astype(np.float32), strong)


def _nearest(a: np.ndarray, fy: np.ndarray, fx: np.ndarray):
    """``a`` at the pixels nearest ``(fy, fx)``, 0 outside."""
    iy, ix = np.rint(fy).astype(np.intp), np.rint(fx).astype(np.intp)
    inside = (iy >= 0) & (iy < a.shape[0]) & (ix >= 0) & (ix < a.shape[1])
    return np.where(inside, a[np.where(inside, iy, 0), np.where(inside, ix, 0)], 0)


class _Reference:
    """The corona so far, Sun-centred on the reduced grid: weighted sums of brightness."""

    def __init__(self, size: int):
        self.num = np.zeros((size, size), np.float32)
        self.den = np.zeros((size, size), np.float32)
        c = (size - 1) / 2
        self.dy, self.dx = (np.mgrid[:size, :size].astype(np.float32) - np.float32(c))

    def warped(self, small: _Small, pose: Pose, k: float):
        """The frame on this grid: ``(brightness, weight)``, weight 0 where unusable."""
        fy, fx = pose.to_frame(self.dy, self.dx)
        lum = ndimage.map_coordinates(small.lum, [fy, fx], order=1, mode='constant', cval=0)
        return lum / np.float32(k * pose.gain), _nearest(small.weight, fy, fx)

    def add(self, value, weight):
        self.num += weight * value
        self.den += weight


def match_corona(ref_num: np.ndarray, ref_den: np.ndarray, grid: _Reference, small: _Small,
                 pose: Pose, k: float, iterations: int = 20) -> Optional[Pose]:
    """Refine ``pose`` so the frame's corona lies on the reference's; None when too little of
    it overlaps.

    Gauss-Newton on ``log(frame) - log(reference)`` with unknown shift, rotation and gain,
    Huber weights. The gradients are the reference's, so they are worked out once."""
    have = ref_den > 0
    mean = np.where(have, ref_num / np.maximum(ref_den, 1e-30), 0)
    good = ndimage.binary_erosion(have, iterations=2) & (mean * np.sqrt(ref_den) > MATCH_MIN_SNR)
    log_ref = np.log(np.maximum(mean, 1e-30))
    gy, gx = np.gradient(np.where(good, log_ref, 0))
    at = np.flatnonzero(ndimage.binary_erosion(good))        # gradients there use good pixels only
    if at.size < MATCH_MIN_PIXELS:
        return None
    dy, dx, log_ref = grid.dy.ravel()[at], grid.dx.ravel()[at], log_ref.ravel()[at]
    gy, gx = gy.ravel()[at], gx.ravel()[at]
    # moving the sampling point by (sy, sx) + t x (dx, -dy) changes the value by grad . move
    a = np.stack([gy, gx, gy * dx - gx * dy, -np.ones_like(gy)]).astype(np.float32)
    pose = Pose(pose.sun.copy(), pose.angle, pose.gain)
    for _ in range(iterations):
        fy, fx = pose.to_frame(dy, dx)
        use = _nearest(small.strong, fy, fx) > 0
        if np.count_nonzero(use) < MATCH_MIN_PIXELS:
            return None
        value = ndimage.map_coordinates(small.lum, [fy, fx], order=1, mode='nearest')
        res = np.log(np.maximum(value, 1e-30)) - log_ref - np.float32(np.log(k * pose.gain))
        off = np.abs(res - np.median(res[use]))
        scatter = max(1.4826 * float(np.median(off[use])), 1e-4)
        w = np.where(use, 1 / np.maximum(1, off / (2 * scatter)), 0).astype(np.float32)
        aw = a * w
        try:
            sy, sx, t, g = np.linalg.solve((aw @ a.T).astype(float), -(aw @ res).astype(float))
        except np.linalg.LinAlgError:
            return None
        sy, sx = np.clip([sy, sx], -5, 5)
        t = float(np.clip(t, -0.05, 0.05))
        pose.sun = pose.sun + pose.rotation() @ np.array([sy, sx])
        pose.angle += t
        pose.gain *= float(np.exp(np.clip(g, -1, 1)))
        if abs(sy) < 2e-3 and abs(sx) < 2e-3 and abs(t) < 2e-5:
            break
    return pose


def fit_slide(times: np.ndarray, offsets: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """The Moon's straight path across the Sun: ``(position at the mean time, velocity, rms)``
    from its offsets per frame, outliers down-weighted."""
    t = times - times.mean()
    w = np.ones(len(t))
    for _ in range(15):
        a = np.stack([np.ones_like(t), t], 1) * w[:, None]
        coef = np.linalg.lstsq(a, offsets * w[:, None], rcond=None)[0]
        miss = np.hypot(*(offsets - np.stack([np.ones_like(t), t], 1) @ coef).T)
        s = max(1.5 * float(np.median(miss)), 0.02)
        w = np.sqrt(1 / np.maximum(1, miss / (2 * s)))
    return coef[0], coef[1], float(np.sqrt(np.mean(np.minimum(miss, 3 * s) ** 2)))


def align(frames: List[EclipseFrame], cancel=None
          ) -> Tuple[List[EclipseFrame], List[Pose], float, List[Tuple[str, str]]]:
    """Poses for the frames that show the same corona, the Moon's radius, and those left out
    with the reason. The Sun's position is relative until ``merge`` places it."""
    out: List[Tuple[str, str]] = []
    typical = float(np.median([f.limb_rms for f in frames]))
    sharp = [f for f in frames if f.limb_rms <= max(MAX_LIMB_SCATTER * f.radius, 4 * typical)]
    if 2 <= len(sharp) < len(frames):
        out += [(f.name, SMEARED) for f in frames
                if not any(f is g for g in sharp)]
        frames = sharp
    unclipped = [f.radius for f in frames if f.limb_clipped < 0.2] or [f.radius for f in frames]
    radius = float(np.median(unclipped))
    b = max(1, int(round(radius / MATCH_RADIUS)))
    small_r = radius / b
    moons = [(np.asarray(f.moon) - (b - 1) / 2) / b for f in frames]
    k = np.array([f.sensitivity for f in frames])
    k = k / np.median(k)
    smalls = [_reduce(f, b, moons[i], small_r, k[i])
              for i, f in enumerate(_track(frames, 'Preparing', cancel))]
    grid = _Reference(int(2 * (MATCH_OUTER + 0.2) * small_r) | 1)
    poses: List[Optional[Pose]] = [Pose(m.copy()) for m in moons]

    usable = [int(np.count_nonzero(s.strong)) for s in smalls]
    start = int(np.argmax(usable))
    if usable[start] < MATCH_MIN_PIXELS:
        raise UnusableFrame('no photo shows enough of the corona to align on')

    def seed_from_track(i: int, done: List[int]) -> np.ndarray:
        """The Sun's place in frame i from its Moon and the Moon's path so far."""
        t = np.array([frames[j].when if frames[j].when is not None else np.nan for j in done])
        if frames[i].when is None or len(done) < 4 or np.isnan(t).any() or np.ptp(t) < 10:
            near = min(done, key=lambda j: abs((frames[j].when or 0) - (frames[i].when or 0)))
            off = poses[near].from_frame(moons[near])
        else:
            off0 = np.array([poses[j].from_frame(moons[j]) for j in done])
            p, v, _ = fit_slide(t, off0)
            off = p + v * (frames[i].when - t.mean())
        return moons[i] - poses[i].rotation() @ off

    order = sorted(range(len(frames)), key=lambda i: (i != start, abs(np.log(k[i] / k[start])), i))
    done: List[int] = []
    limb_only: List[int] = []
    for i in _track(order, 'Aligning', cancel):
        if i != start:
            near = min(done, key=lambda j: abs((frames[j].when or 0) - (frames[i].when or 0)))
            poses[i].angle = poses[near].angle
            poses[i].sun = seed_from_track(i, done)
            got = match_corona(grid.num, grid.den, grid, smalls[i], poses[i], k[i])
            if got is None:
                limb_only.append(i)
                continue
            poses[i] = got
        grid.add(*grid.warped(smalls[i], poses[i], k[i]))
        done.append(i)

    def rebuild() -> None:
        grid.num[:] = 0
        grid.den[:] = 0
        for i in done:
            grid.add(*grid.warped(smalls[i], poses[i], k[i]))

    def refine() -> None:
        """Each frame against all the others: the first frames met a thin reference."""
        rebuild()
        fresh = {}
        for i in _track(done, 'Refining the alignment', cancel):
            value, weight = grid.warped(smalls[i], poses[i], k[i])
            den = grid.den - weight
            den = np.where(den > 1e-4 * grid.den, den, 0)       # rounding, not other frames
            got = match_corona(grid.num - weight * value, den, grid, smalls[i], poses[i], k[i],
                               iterations=8)
            if got is not None:
                fresh[i] = got
        for i, p in fresh.items():
            poses[i] = p
        middle = float(np.exp(np.median([np.log(poses[i].gain) for i in done])))
        for i in done:
            poses[i].gain /= middle

    def misfits() -> List[Tuple[int, str]]:
        """Frames of another scene: sunlight at the contacts, a filter left on, cloud."""
        rebuild()
        mean = np.where(grid.den > 0, grid.num / np.maximum(grid.den, 1e-30), 0)
        found = []
        timed = [i for i in done if frames[i].when is not None]
        off_path = {}
        if len(timed) >= 6 and np.ptp([frames[i].when for i in timed]) >= 15:
            t = np.array([frames[i].when for i in timed])
            offsets = np.array([poses[i].from_frame(moons[i]) for i in timed])
            p, v, _rms = fit_slide(t, offsets)
            miss = np.hypot(*(offsets - p - np.outer(t - t.mean(), v)).T)
            limit = max(MAX_OFF_PATH * small_r, 6 * float(np.median(miss)))
            off_path = {i: m for i, m in zip(timed, miss) if m > limit}
        for i in done:
            fy, fx = poses[i].to_frame(grid.dy, grid.dx)
            dist = np.hypot(fy - float(moons[i][0]), fx - float(moons[i][1]))
            surprise = ((_nearest(smalls[i].clipped, fy, fx) > 0.5) & (dist > MATCH_INNER * small_r)
                        & (mean > 0) & (mean * k[i] * poses[i].gain < 0.4))
            if np.count_nonzero(surprise) > MAX_SURPRISE * np.pi * small_r ** 2:
                found.append((i, "direct sunlight (diamond ring or Baily's beads)"))
            elif not 1 / MAX_GAIN < poses[i].gain < MAX_GAIN:
                found.append((i, f'its brightness is {poses[i].gain:.2f} x what its exposure says '
                                 '(filter, cloud or sunlight?)'))
            elif i in off_path:
                found.append((i, "its corona does not fit the Moon's path (sunlight at the contact, or cloud?)"))
        return found

    # Until nothing foreign is left in the reference: a diamond-ring frame that stayed in it
    # pulled its neighbours 0.1 px aside.
    refine()
    for _pass in range(5):
        found = misfits()
        for i, why in found:
            out.append((frames[i].name, why))
            done.remove(i)
        if not done:
            raise UnusableFrame('the photos do not show the same scene')
        refine()
        if not found:
            break

    # The shortest exposures show the prominences and next to no corona. The Moon's limb and
    # its path across the Sun, known from the other photos, place them.
    timed = [i for i in done if frames[i].when is not None]
    tracked = len(timed) >= 4 and np.ptp([frames[i].when for i in timed]) >= 10
    for i in limb_only:
        near = min(timed, key=lambda j: abs(frames[j].when - (frames[i].when or 0)), default=None)
        placed = near is not None and frames[i].when is not None and (
            tracked or abs(frames[near].when - frames[i].when) <= NEAR_SECONDS)
        if not placed or frames[i].limb_rms > 0.02 * radius:
            out.append((frames[i].name, 'too little of its corona is well exposed to align on'))
            continue
        poses[i] = Pose(moons[i].copy(), poses[near].angle, 1.0)
        poses[i].sun = seed_from_track(i, timed)
        done.append(i)

    done.sort(key=lambda i: (frames[i].when or 0.0, frames[i].path))
    # reduced pixels back to the crop's own
    result = [Pose(poses[i].sun * b + (b - 1) / 2, poses[i].angle, poses[i].gain) for i in done]
    return [frames[i] for i in done], result, radius, out


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def _sample(img: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    from src.planetary import warp_coords_lanczos3
    return warp_coords_lanczos3(img, fy, fx)


def _burnt_out(rgb: np.ndarray) -> np.ndarray:
    """The channels of ``rgb`` (white level 1) that are at or beside a clipped sample."""
    return rgb >= 0.9


def _add_frame(acc, frame: EclipseFrame, pose: Pose, moon_offset, target, areas, k: float,
               grids, radius: float, favour: float) -> None:
    """Add one frame to the Sun-aligned and Moon-aligned sums, and, ``favour`` times, to the sum
    that keeps what a frame reads where no frame so far is well exposed."""
    (dy, dx), (num, den, mnum, mden, low, low_den, burnt), (disk, near) = grids, acc, areas
    rgb, clipped = linear_rgb(frame)
    var0, var1 = _noise(frame)
    # Weights come from a smoothed image: taken from the pixel itself, a low reading would get
    # a higher weight than a high one and the mean would come out too dark.
    level = ndimage.uniform_filter(rgb.max(axis=2), 5)
    weight = 1 / (var0 + var1 * np.maximum(level, 0))
    weight *= np.clip((0.95 - level) / 0.15, 0, 1)               # fade out towards clipping
    soft = ndimage.uniform_filter(clipped.astype(np.float32), 3)
    weight = (weight * (soft <= 1e-6)).astype(np.float32)
    scale = k * pose.gain
    weight *= np.float32(scale * scale)
    h, w = level.shape

    def off_the_limb(dist):
        return np.clip((dist - 1.008 * radius - 1.5) / 3.0, 0, 1)

    def put(band, oy, ox, into_num, into_den, inside: bool):
        fy, fx = pose.to_frame(oy[band], ox[band])
        inside_frame = (fy >= 2) & (fy <= h - 3) & (fx >= 2) & (fx <= w - 3)
        if not inside_frame.any():
            return
        wt = ndimage.map_coordinates(weight, [fy, fx], order=1, mode='constant', cval=0)
        dist = np.hypot(fy - frame.moon[0], fx - frame.moon[1])
        if inside:
            wt = wt * (dist < 1.05 * radius)
        else:                       # off the limb, with a soft edge
            wt = wt * off_the_limb(dist)
        wt = np.where(inside_frame, wt, 0).astype(np.float32)
        into_num[band] += _sample(rgb, fy, fx) * (wt / np.float32(scale))[..., None]
        into_den[band] += wt

    shift = np.asarray(moon_offset) - np.asarray(target)
    my, mx = dy[disk] + np.float32(shift[0]), dx[disk] + np.float32(shift[1])
    # Bands of rows: small temporary arrays, and each thread writes its own rows only.
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = [pool.submit(put, slice(r, r + BAND_ROWS), *what)
                for what in ((dy, dx, num, den, False), (my, mx, mnum, mden, True))
                for r in range(0, len(what[0]), BAND_ROWS)]
        for job in jobs:
            job.result()
    fy, fx = pose.to_frame(dy[near], dx[near])
    todo = (den[near] == 0) & (fy >= 2) & (fy <= h - 3) & (fx >= 2) & (fx <= w - 3)
    fy, fx = fy[todo], fx[todo]
    wt = (off_the_limb(np.hypot(fy - frame.moon[0], fx - frame.moon[1])) * favour).astype(np.float32)
    val = np.stack([ndimage.map_coordinates(rgb[..., c], [fy, fx], order=1, mode='nearest')
                    for c in range(3)], axis=1)
    low[todo] += np.minimum(val, 1) * (wt / np.float32(scale))[:, None]
    low_den[todo] += wt
    burnt[todo] += _burnt_out(val) * wt[:, None]


def _fill_burnt_out(image: np.ndarray, low: np.ndarray, burnt: np.ndarray, holes: np.ndarray,
                    dist: np.ndarray, radius: float) -> None:
    """Corona clipped in every photo, in place: the least it can be.

    ``low`` is what the shortest exposure reads there. A channel that is not ``burnt`` out is a
    measurement. One that is follows from the others: the inner corona is scattered sunlight and
    has one colour all round. Red sets the level only where green and blue are both lost: a prominence is
    far redder than the corona, and would turn yellow."""
    ring = ~np.isnan(image[..., 0]) & (dist > 1.05 * radius) & (dist < 1.6 * radius)
    if not ring.any():
        ring = ~np.isnan(image[..., 0])
    colour = np.maximum(np.median(image[ring], axis=0), 1e-30)
    value, over = low[holes], burnt[holes] > 0.5
    level = value / colour
    level[:, 0] = np.where(over[:, 1] & over[:, 2], level[:, 0], 0)
    image[holes] = np.where(over, np.maximum(value, level.max(axis=1, keepdims=True) * colour), value)


def merge(frames: List[EclipseFrame], poses: List[Pose], radius: float,
          half_width: float = 4.0, cancel=None) -> EclipseResult:
    """One linear picture, centred on the Sun. The Moon is drawn where it was at the middle
    frame's time, from its own Moon-aligned mean."""
    notes: List[str] = []
    offsets = np.array([p.from_frame(f.moon) for f, p in zip(frames, poses)])
    times = np.array([np.nan if f.when is None else f.when for f in frames])
    slide = slide_rms = None
    tracks = offsets
    if len(frames) >= 4 and np.isfinite(times).all() and np.ptp(times) >= 15:
        p0, v, slide_rms = fit_slide(times, offsets)
        slide = v
        tracks = p0 + v * (times - times.mean())[:, None]
        speed = float(np.hypot(*v)) / radius
        if not SLIDE_RANGE[0] < speed < SLIDE_RANGE[1]:
            notes.append(f"the Moon's measured slide ({speed * 980:.2f} arcsec/s) is outside the "
                         "expected 0.25 to 0.7: check the camera's clock and the alignment")
    # At mid-totality the two centres nearly coincide: the Moon's place then stands for the
    # Sun's. Off the centre line this is wrong by up to a few percent of a radius.
    if np.isfinite(times).all():
        t_mid = 0.5 * (times.min() + times.max())
        middle = int(np.argmin(np.abs(times - t_mid)))
        centre = tracks[middle] if slide is None else p0 + slide * (t_mid - times.mean())
    else:
        middle = len(frames) // 2
        centre = np.median(tracks, axis=0)
        notes.append('the photos carry no capture time: the Moon\'s slide was not checked')
    poses = [Pose(np.array(p.to_frame(*centre)), p.angle, p.gain) for p in poses]
    # turn the output to the middle frame's orientation
    turn = poses[middle].angle
    rot = Pose(np.zeros(2), turn).rotation()
    poses = [Pose(p.sun, p.angle - turn, p.gain) for p in poses]
    offsets = (offsets - centre) @ rot.T
    tracks = (tracks - centre) @ rot.T
    if slide is not None:
        slide = rot @ slide
    target = np.zeros(2)

    # The asked-for square, or as much of it as the photos reach.
    half = int(np.ceil(half_width * radius))
    corners = np.array([p.from_frame((y, x)) for f, p in zip(frames, poses)
                        for y in (0, f.data.shape[0]) for x in (0, f.data.shape[1])])
    y0, x0 = (int(v) for v in np.clip(np.floor(corners.min(0)), -half, 0))
    y1, x1 = (int(v) for v in np.clip(np.ceil(corners.max(0)), 0, half))
    dy, dx = np.mgrid[y0:y1 + 1, x0:x1 + 1].astype(np.float32)

    def around(reach: int):
        """The part of the grid within ``reach`` pixels of the Sun, each way."""
        return (slice(max(-reach - y0, 0), min(reach, y1) - y0 + 1),
                slice(max(-reach - x0, 0), min(reach, x1) - x0 + 1))
    num, den = np.zeros((*dy.shape, 3), np.float32), np.zeros(dy.shape, np.float32)
    disk = around(int(np.ceil(1.06 * radius)) + 2)
    mden = np.zeros(dy[disk].shape, np.float32)
    mnum = np.zeros((*mden.shape, 3), np.float32)
    k = np.array([f.sensitivity for f in frames])
    k = k / np.median(k)
    near = around(int(np.ceil(2 * radius)))         # as far out as the corona can be clipped
    low_den = np.zeros(dy[near].shape, np.float32)
    low, burnt = np.zeros((2, *low_den.shape, 3), np.float32)
    acc = (num, den, mnum, mden, low, low_den, burnt)
    # shortest first: what they show well needs no stand-in
    for i in _track(np.argsort(k, kind='stable'), 'Merging', cancel):
        f, p, off, kk = frames[i], poses[i], offsets[i], k[i]
        # the limb as this frame shows it is where its own Moon is masked and lined up
        _add_frame(acc, f, p, off, target, (disk, near), kk, (dy, dx), radius,
                   float((k.min() / kk) ** 6))      # the shortest exposure that covers a place wins

    corona = num / np.maximum(den, 1e-30)[..., None]
    moon = mnum / np.maximum(mden, 1e-30)[..., None]
    image = np.full_like(corona, np.nan)
    image[den > 0] = corona[den > 0]
    lost = np.isnan(image[near][..., 0]) & (low_den > 0)
    if lost.any():
        if lost.sum() > 0.001 * np.pi * radius ** 2:
            notes.append('part of the inner corona is clipped in every photo; it is filled with the '
                         'least brightness it can have. Shorter exposures would show it')
        some = np.maximum(low_den, 1e-30)[..., None]
        _fill_burnt_out(image[near], low / some, burnt / some, lost, np.hypot(dy, dx)[near], radius)
    sub, dist = image[disk], np.hypot(dy, dx)[disk]
    seen = mden > 0
    # The Moon's disk, and the thread of corona beside it that no other frame uncovered.
    holes = np.isnan(sub[..., 0]) & seen
    sub[holes] = moon[holes]
    # A last thread between the Moon and the corona that every photo masked: its neighbour's value.
    gap = np.isnan(sub[..., 0]) & (dist < 1.06 * radius)
    if gap.any() and not gap.all():
        at = ndimage.distance_transform_edt(np.isnan(sub[..., 0]), return_distances=False, return_indices=True)
        sub[gap] = sub[at[0][gap], at[1][gap]]
    cover = np.where(seen, np.clip(radius - dist + 0.5, 0, 1), 0)[..., None].astype(np.float32)
    sub[:] = np.where(cover > 0, cover * moon + (1 - cover) * np.nan_to_num(sub), sub)
    # Only what a photo covers: the frame may end well inside the asked-for field.
    seen_at = ~np.isnan(image[..., 0])
    if not seen_at.any():
        raise UnusableFrame('nothing in the photos is well exposed')
    r0, r1 = np.flatnonzero(seen_at.any(axis=1))[[0, -1]]
    c0, c1 = np.flatnonzero(seen_at.any(axis=0))[[0, -1]]
    kept = (slice(r0, r1 + 1), slice(c0, c1 + 1))
    image, dy, dx = np.nan_to_num(image[kept], copy=True), dy[kept], dx[kept]
    noise = np.where(seen_at[kept], np.float32(np.inf), np.float32(np.nan))
    np.divide(1, np.sqrt(den[kept]), out=noise, where=den[kept] > 0)
    coloured = next((f for f in frames if f.balance is not None), None)
    if coloured is not None:
        image *= coloured.balance.astype(np.float32)
        noise *= np.float32(np.sqrt(np.sum((LUMA * coloured.balance) ** 2)))
    else:
        noise *= np.float32(np.sqrt(np.sum(LUMA ** 2)))
    ring = (np.hypot(dy, dx) > 1.02 * radius) & (np.hypot(dy, dx) < 1.3 * radius)
    unit = np.float32(max(float(np.percentile(image[ring], 99.5)), 1e-30))
    image /= unit
    noise /= unit
    return EclipseResult(image=image, frames=frames, poses=poses, moons=offsets, moon_at=target,
                         sun_at=(-y0 - int(r0), -x0 - int(c0)), radius=radius, slide=slide, slide_rms=slide_rms, notes=notes,
                         noise=noise, matrix=None if coloured is None else coloured.matrix)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def check_tone_curve(frames: Sequence[EclipseFrame]) -> Optional[float]:
    """How brightness follows exposure, from the corona's median brightness at fixed distances
    from the Moon in photos of different exposure: 1 for linear files, about 0.4 to 0.5 for
    ones with a display curve. None when no two photos can be compared."""
    prof = []
    for f in frames:
        rgb, clipped = linear_rgb(f)
        step = max(1, int(f.radius / 60))
        g, c = rgb[::step, ::step, 1], clipped[::step, ::step]
        yy, xx = np.mgrid[:g.shape[0], :g.shape[1]] * step
        ring = ((np.hypot(yy - f.moon[0], xx - f.moon[1]) / f.radius - 1.1) / 0.1).astype(int)
        row = np.full(15, np.nan)
        for j in range(15):
            sel = ring == j
            if sel.sum() > 50 and not c[sel].any():
                v = float(np.median(g[sel]))
                row[j] = v if 0.01 < v < 0.7 else np.nan
        prof.append(row)
    slopes = []
    for i in range(len(frames)):
        for j in range(i):
            dk = np.log(frames[i].sensitivity / frames[j].sensitivity)
            if abs(dk) > 0.6:
                d = (np.log(prof[i]) - np.log(prof[j])) / dk
                slopes += list(d[np.isfinite(d)])
    return float(np.median(slopes)) if len(slopes) >= 3 else None


def _settle_tone_curve(frames: List[EclipseFrame], notes: List[str]) -> None:
    """TIFFs do not say whether they are linear: decide by what makes brightness follow
    exposure. JPEGs carry a camera's own curve, undone only as well as sRGB describes it."""
    tiffs = [f for f in frames if f.kind == 'tiff']
    if tiffs:
        slope = check_tone_curve(tiffs)
        if slope is not None and slope < 0.75:
            for f in tiffs:
                f.srgb = True
            notes.append('the TIFF files carry a display curve; it was undone as sRGB')
    slope = check_tone_curve(frames)
    if slope is not None and not 0.85 < slope < 1.15:
        notes.append(f'brightness does not follow the exposure times (power {slope:.2f} instead '
                     'of 1): were the files edited? RAW files or linear TIFFs give a truer corona')


def save(res: EclipseResult, output: str, picture: Optional[np.ndarray] = None) -> List[str]:
    """The linear FITS and, beside it, the finished ``picture`` (default: the plain view) as a JPEG."""
    hdu = fits.PrimaryHDU(np.moveaxis(res.image, 2, 0).astype(np.float32))
    hdr = hdu.header
    exposures = [f.exposure for f in res.frames]
    sun_y, sun_x = res.sun_at[0] + 1, res.sun_at[1] + 1
    for key, value, comment in (
            ('OBJECT', 'Total solar eclipse', None),
            ('NFRAMES', len(res.frames), 'photos merged'),
            ('TOTEXP', float(sum(exposures)), '[s] summed exposure'),
            ('EXPMIN', float(min(exposures)), '[s] shortest exposure'),
            ('EXPMAX', float(max(exposures)), '[s] longest exposure'),
            ('ECLIPSE', True, 'linear HDR corona, not a star stack'),
            ('SUNX', sun_x, 'Sun centre, FITS pixel (estimated)'),
            ('SUNY', sun_y, 'Sun centre, FITS pixel (estimated)'),
            ('MOONX', sun_x + float(res.moon_at[1]), 'Moon centre as drawn, FITS pixel'),
            ('MOONY', sun_y + float(res.moon_at[0]), 'Moon centre as drawn, FITS pixel'),
            ('MOONRAD', res.radius, '[pix] Moon radius'),
            ('SOFTWARE', 'OriginStack', None)):
        hdr[key] = (value, comment) if comment else value
    write_fits(hdu, output)
    written = [output]
    if Image is not None:
        path = os.path.splitext(output)[0] + '.jpg'
        with atomic_path(path) as tmp:
            Image.fromarray(plain_rgb(res) if picture is None else picture).save(tmp, format='JPEG', quality=93, subsampling=0)
        written.append(path)
    return written


def _readers() -> int:
    """How many photos to read at once: a 60 MP one needs 2 GB for a moment."""
    try:
        import psutil
        free = psutil.virtual_memory().available
    except ImportError:
        return 1
    return max(1, min(4, (os.cpu_count() or 2) // 2, int(free / 2e9)))


def process(paths: Sequence[str], half_width: float = 4.0, cancel=None) -> EclipseResult:
    """Photos (files or folders) to one linear corona. Raises ``RunCancelled`` between two
    photos once ``cancel`` is set."""
    ui = get_ui_events()
    files = expand_inputs(paths)
    if not files:
        raise UnusableFrame('no RAW, TIFF or JPEG photos found')
    frames, left_out = [], []
    ui.phase(1, 'Reading the photos')
    # The folder of a whole eclipse holds hundreds of partial phases, each read to be refused.
    pool = ThreadPoolExecutor(_readers())
    try:
        jobs = [pool.submit(load_frame, path, half_width) for path in files]
        for path, job in _track(zip(files, jobs), 'Reading', cancel):
            try:
                frames.append(job.result())
            except UnusableFrame as e:
                left_out.append((os.path.basename(path), str(e)))
    finally:
        pool.shutdown(cancel_futures=True)
    if frames:                  # one lens and camera: a very different Moon is a misfit
        r = float(np.median([f.radius for f in frames]))
        for f in [f for f in frames if abs(f.radius / r - 1) > 0.05]:
            left_out.append((f.name, SMEARED if f.limb_rms > MAX_LIMB_SCATTER * f.radius
                             else f'its Moon is {f.radius:.0f} px, the others\' {r:.0f} px'))
            frames.remove(f)
    if len(frames) < 2:
        why = '; '.join(f'{n}: {w}' for n, w in left_out[:5])
        raise UnusableFrame(f'fewer than two usable photos of totality ({why})')
    if len({f.aperture is None for f in frames}) > 1:
        for f in frames:        # comparable only when every photo has it
            f.aperture = None
    notes: List[str] = []
    _settle_tone_curve(frames, notes)
    ui.phase(2, 'Aligning on the corona')
    used, poses, radius, dropped = align(frames, cancel)
    if len(used) < 2:
        why = '; '.join(f'{n}: {w}' for n, w in dropped[:5])
        raise UnusableFrame(f'fewer than two photos could be aligned ({why})')
    ui.phase(3, 'Merging')
    res = merge(used, poses, radius, half_width, cancel)
    res.left_out = left_out + dropped
    res.notes = notes + res.notes
    return res


def format_exposure(seconds: float) -> str:
    return f'1/{round(1 / seconds)}' if seconds < 0.4 else f'{seconds:g}'


def left_out_summary(left_out: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """``(photos, reason)``: one entry per photo, but one per reason once more than five share
    it. A whole eclipse folder holds hundreds of partial phases."""
    groups: Dict[str, List[Tuple[str, str]]] = {}
    for name, why in left_out:
        groups.setdefault(why.split(':')[0], []).append((name, why))
    out: List[Tuple[str, str]] = []
    for reason, photos in groups.items():
        out += photos if len(photos) <= 5 else [(f'{len(photos)} photos', reason)]
    return out


def report(res: EclipseResult) -> str:
    runs = group_brackets(res.frames)
    ex = [f.exposure for f in res.frames]
    lines = [f'{len(res.frames)} photos in {len(runs)} bracket{"s" if len(runs) != 1 else ""}, '
             f'{format_exposure(min(ex))} to {format_exposure(max(ex))} s; '
             f"the Moon's radius is {res.radius:.1f} px"]
    if res.slide is not None:
        speed = float(np.hypot(*res.slide))
        lines.append(f'The Moon slid {speed:.3f} px/s across the Sun '
                     f'(about {speed / res.radius * 980:.2f} arcsec/s); path scatter {res.slide_rms:.2f} px')
    turn = np.rad2deg(max(p.angle for p in res.poses) - min(p.angle for p in res.poses))
    if turn > 0.05:
        lines.append(f'Field rotation corrected: {turn:.2f} degrees')
    lines += [f'Left out {name}: {why}' for name, why in left_out_summary(res.left_out)]
    lines += [f'Note: {n}' for n in res.notes]
    return '\n'.join(lines)


def build_eclipse_parser() -> argparse.ArgumentParser:
    """The ``eclipse`` subcommand's parser."""
    p = argparse.ArgumentParser(
        prog='originstack.py eclipse',
        description='Merge bracketed photos of a total solar eclipse into one linear picture of the corona, with a finished JPEG beside it.')
    p.add_argument('photos', nargs='+', help='photos of totality (RAW, TIFF or JPEG), or folders of them')
    p.add_argument('-o', '--output', default='corona.fits', metavar='FILE.fits',
                   help='linear output; the finished picture is written beside it as a JPEG (default: corona.fits)')
    p.add_argument('--field', type=float, default=4.0, metavar='RADII',
                   help='how far the picture reaches from the Sun, in Moon radii (default: 4)')
    p.add_argument('--preset', choices=list(PRESETS), default=DEFAULT_PRESET,
                   help='the look of the JPEG: natural (evens out the brightness, little else), streamers '
                        '(brings out the rays of the corona) or detail (fine threads and loops as well). '
                        f'The FITS is the same with each (default: {DEFAULT_PRESET})')
    p.add_argument('--strength', type=float, default=DEFAULT_STRENGTH, metavar='0-100',
                   help='how strongly the preset is applied; 0 gives the plain logarithmic picture '
                        f'(default: {DEFAULT_STRENGTH})')
    p.add_argument('-v', '--verbose', action='store_true', help='list every photo')
    return p


def default_output(folder: str) -> str:
    """``<folder>_corona.fits`` beside the photos' folder (inside it for a whole drive), with a
    number when that exists: never over an earlier picture."""
    folder = os.path.abspath(folder)
    parent, name = os.path.split(folder)
    stem = os.path.join(parent or folder, f'{name}_corona' if name else 'corona')
    path, n = stem + '.fits', 2
    while os.path.exists(path) or os.path.exists(os.path.splitext(path)[0] + '.jpg'):
        path, n = f'{stem}_{n}.fits', n + 1
    return path


def run_eclipse_desktop(args, cancel) -> None:
    """The desktop window's run: the same work, with the picture and a summary published."""
    res = process(args.photos, args.field, cancel)
    if cancel.is_set():
        raise RunCancelled('cancelled by the user')
    for line in report(res).splitlines():
        safe_print(line)
    picture = finished_rgb(res, args.preset, args.strength)
    for path in save(res, args.output, picture):
        safe_print(f'Saved {path}')
    ui = get_ui_events()
    # Not remember_final_preview: the stretch editor and Phase 4 switches are for star fields.
    ui.publish_image(picture, 'corona', 'Corona', max_dim=8192)
    ex = [f.exposure for f in res.frames]
    runs = len(group_brackets(res.frames))
    fields = {'Photos merged': f'{len(res.frames)} in {runs} bracket{"s" if runs != 1 else ""}',
              'Exposures': f'{format_exposure(min(ex))} to {format_exposure(max(ex))} s'}
    if res.left_out:
        fields['Left out'] = '; '.join(f'{name} ({why})' for name, why in left_out_summary(res.left_out))
    if res.notes:
        fields['Notes'] = '; '.join(res.notes)
    fields['Saved'] = args.output
    ui.summary(**fields)


def run_eclipse_cli(argv: Optional[Sequence[str]] = None) -> None:
    p = build_eclipse_parser()
    args = p.parse_args(argv)
    if not 1.5 <= args.field <= 12:
        p.error('--field must be between 1.5 and 12')
    if not 0 <= args.strength <= 100:
        p.error('--strength must be between 0 and 100')
    if os.path.splitext(args.output)[1].lower() not in ('.fits', '.fit'):
        p.error('the output must be a .fits file')
    try:
        res = process(args.photos, args.field)
    except (UnusableFrame, FileNotFoundError) as e:
        safe_print(f'ERROR: {e}')
        sys.exit(1)
    safe_print(report(res))
    if args.verbose:
        for f, pose in zip(res.frames, res.poses):
            safe_print(f'  {f.name}  {format_exposure(f.exposure):>7} s  ISO {f.iso:g}  '
                       f'brightness x{pose.gain:.3f}  rotation {np.rad2deg(pose.angle):+.2f} deg')
    for path in save(res, args.output, finished_rgb(res, args.preset, args.strength)):
        safe_print(f'Saved {path}')
