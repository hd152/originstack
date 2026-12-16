"""Lucky-imaging stacker for planetary video, SER or uncompressed AVI (``--planetary-align``, opt-in).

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

Out of scope: derotation of long captures, drizzle, atmospheric dispersion
correction, lunar/solar surface video (no disk on a dark sky to find), compressed AVI.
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
from scipy import ndimage

_log = logging.getLogger("originstack")

MODES = ('frame', 'multipoint')

# Fraction of the (smoothed) peak above the sky that counts as planet.
_DISK_FRAC = 0.15
# An AP is placed where the reference's box mean is at least this far up from sky to peak.
_AP_MIN_FRAC = 0.20
# Frequency (cycles/px) of the Gaussian low-pass on the cross-power spectrum: keeps
# pixel noise out of the correlation peak.
_LOWPASS_CYC = 0.20
# Sigma (px) of the smoothing before the sharpness measure.
_SHARP_SIGMA = 1.0
# Weight of the whole-frame selection where APs do not reach (limb, sky), relative to
# a fully covered pixel.
_BG_EPS = 0.02


@dataclass
class PlanetaryResult:
    """One SER file's stack and what went into it."""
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


# ── small building blocks (pure numpy/scipy, tested on their own) ─────────────────────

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
    if peak - bg < 8 * noise:
        return None
    mask = s > bg + _DISK_FRAC * (peak - bg)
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
    ww = w[ys, xs]
    cy = float((ys * ww).sum() / ww.sum())
    cx = float((xs * ww).sum() / ww.sum())
    return cy, cx, int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)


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


def _lowpass(shape: Tuple[int, int]) -> np.ndarray:
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    return np.exp(-(fy * fy + fx * fx) / (2 * _LOWPASS_CYC ** 2)).astype(np.float32)


def _parabola(m1: float, c0: float, p1: float) -> float:
    d = m1 - 2 * c0 + p1
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (m1 - p1) / d, -0.5, 0.5))


def estimate_shift(ref: np.ndarray, img: np.ndarray, window: Optional[np.ndarray] = None,
                   lowpass: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """Sub-pixel ``(dy, dx)`` to give ``scipy.ndimage.shift`` so ``img`` lines up with
    ``ref`` (so ``img`` sampled at ``x - shift`` matches ``ref`` at ``x``).

    Cross-correlation with the cross-power spectrum half-whitened (a sharper peak than
    plain correlation, less noise gain than full phase correlation) and low-passed,
    then a parabola through the peak in each axis.
    """
    a = ref.astype(np.float32, copy=False)
    b = img.astype(np.float32, copy=False)
    a = a - a.mean()
    b = b - b.mean()
    if window is not None:
        a = a * window
        b = b * window
    x = np.fft.rfft2(a) * np.conj(np.fft.rfft2(b))
    x /= np.sqrt(np.abs(x)) + 1e-9
    x *= lowpass if lowpass is not None else _lowpass(a.shape)
    c = np.fft.irfft2(x, s=a.shape)
    h, w = c.shape
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    dy = _parabola(c[(iy - 1) % h, ix], c[iy, ix], c[(iy + 1) % h, ix])
    dx = _parabola(c[iy, (ix - 1) % w], c[iy, ix], c[iy, (ix + 1) % w])
    sy = iy + dy
    sx = ix + dx
    if sy > h / 2:
        sy -= h
    if sx > w / 2:
        sx -= w
    return float(sy), float(sx)


def refine_shift(ref: np.ndarray, img: np.ndarray, window: Optional[np.ndarray] = None,
                 lowpass: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """``estimate_shift`` and one more pass on the shifted image: the parabola's bias
    shrinks with the residual it measures."""
    s = estimate_shift(ref, img, window, lowpass)
    moved = ndimage.shift(img.astype(np.float32, copy=False), s, order=1, mode='nearest')
    r = estimate_shift(ref, moved, window, lowpass)
    return s[0] + r[0], s[1] + r[1]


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


def _crop(a: np.ndarray, oy: int, ox: int, size: int) -> np.ndarray:
    return a[oy:oy + size, ox:ox + size]


def _even_origin(c: float, size: int, limit: int) -> int:
    """Even top-left corner of a ``size`` box centred on ``c``, inside ``[0, limit)``
    (even keeps a Bayer crop's pattern unchanged)."""
    o = int(math.floor((c - size / 2) / 2)) * 2
    hi = ((limit - size) // 2) * 2
    return int(min(max(o, 0), max(hi, 0)))


def _hann(n: int) -> np.ndarray:
    w = np.hanning(n).astype(np.float32)
    return np.outer(w, w)


class _ShiftField:
    """Turns per-AP values into smooth full-ROI maps.

    The APs sit on a regular grid, so the blending is done on that small grid (a
    normalised Gaussian convolution, which fills cells with no AP from their
    neighbours) and then resampled to pixels, far cheaper than filtering full-size maps.
    """

    def __init__(self, centers: np.ndarray, ap_size: int, roi: int):
        self.step = max(2, ap_size // 2)
        self.half = ap_size // 2
        self.ng = int(math.ceil((roi - self.half) / self.step)) + 1
        self.roi = roi
        self.gy = ((centers[:, 0] - self.half) // self.step).astype(np.int64) if len(centers) else np.zeros(0, np.int64)
        self.gx = ((centers[:, 1] - self.half) // self.step).astype(np.int64) if len(centers) else np.zeros(0, np.int64)
        self.sigma = 0.75
        cover = np.zeros((self.ng, self.ng), np.float32)
        cover[self.gy, self.gx] = 1.0
        self.cover = ndimage.gaussian_filter(cover, self.sigma, mode='constant')
        pix = (np.arange(roi, dtype=np.float32) - self.half) / self.step
        self.py, self.px = np.meshgrid(pix, pix, indexing='ij')

    def _grid(self, values: np.ndarray, present: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        num = np.zeros((self.ng, self.ng), np.float32)
        den = np.zeros((self.ng, self.ng), np.float32)
        num[self.gy, self.gx] = values * present
        den[self.gy, self.gx] = present.astype(np.float32)
        return (ndimage.gaussian_filter(num, self.sigma, mode='constant'),
                ndimage.gaussian_filter(den, self.sigma, mode='constant'))

    def _to_pixels(self, grid: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(grid, [self.py, self.px], order=1, mode='nearest')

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
    a = np.array(frames[i], dtype=np.float32)
    if a.ndim == 3:
        a = a.mean(axis=2)
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3))


def _roi_lum(i: int) -> np.ndarray:
    st = _STATE
    oy, ox = st['origins'][i]
    roi = st['roi']
    return luminance_proxy(np.array(st['frames'][i, oy:oy + roi, ox:ox + roi]), st['pattern'])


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
    roi = st['roi']
    yy, xx = np.ogrid[:roi, :roi]
    r2 = (st['disk'] / 2) ** 2
    out = []
    for i in idx:
        cy, cx = st['centres'][i]
        oy, ox = st['origins'][i]
        mask = (yy - (cy - oy)) ** 2 + (xx - (cx - ox)) ** 2 <= r2
        out.append((i, sharpness(_roi_lum(i), mask)))
    return out


def _measure_chunk(idx: Sequence[int]) -> list:
    st = _STATE
    ref, ref_mask = st['ref'], st['ref_mask']
    win_roi, lp_roi = _hann(st['roi']), _lowpass((st['roi'], st['roi']))
    aps, centers, search = st['aps'], st['centers'], st['search']
    half = aps // 2
    win_ap = _hann(aps) if aps else None
    lp_ap = _lowpass((aps, aps)) if aps else None
    ref_patches = [ref[y - half:y + half, x - half:x + half] for y, x in centers]
    out = []
    for i in idx:
        lum = _roi_lum(i)
        s = refine_shift(ref, lum, win_roi, lp_roi)
        aligned = ndimage.shift(lum, s, order=1, mode='nearest')
        lvl = float(np.median(aligned[ref_mask]))
        res = np.zeros((len(centers), 4), np.float32)
        for j, (y, x) in enumerate(centers):
            p = aligned[y - half:y + half, x - half:x + half]
            d = refine_shift(ref_patches[j], p, win_ap, lp_ap)
            res[j] = (d[0], d[1], sharpness(p), abs(d[0]) <= search and abs(d[1]) <= search)
        out.append((i, s, lvl, res))
    return out


def _warp_chunk(idx: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    st = _STATE
    frames, roi, pad = st['frames'], st['roi'], st['pad']
    fh, fw = frames.shape[1], frames.shape[2]
    big = roi + 2 * pad
    by, bx = np.meshgrid(np.arange(roi, dtype=np.float32), np.arange(roi, dtype=np.float32),
                         indexing='ij')
    sfield = (_ShiftField(st['centers'], st['aps'], roi) if st['mode'] == 'multipoint'
              else None)
    num = np.zeros((roi, roi, 3), np.float64)
    den = np.zeros((roi, roi), np.float64)
    for i in idx:
        oy, ox = st['origins'][i]
        cy0 = int(min(max(oy - pad, 0), ((fh - big) // 2) * 2)) if fh >= big else 0
        cx0 = int(min(max(ox - pad, 0), ((fw - big) // 2) * 2)) if fw >= big else 0
        raw = np.array(frames[i, cy0:cy0 + big, cx0:cx0 + big])
        rgb = _debayer_crop(raw, st['pattern'], st['debayer_method']) * st['scale'][i]
        gy, gx = st['gshift'][i]
        if sfield is not None:
            sy, sx = sfield.shifts(st['ap_dy'][i], st['ap_dx'][i], st['ap_ok'][i])
            w = sfield.weight(st['sel'][i], i in st['frame_sel'])
        else:
            sy = sx = 0.0
            w = None
        cy = by + (oy - cy0) - gy - sy
        cx = bx + (ox - cx0) - gx - sx
        for c in range(3):
            plane = ndimage.map_coordinates(rgb[:, :, c], [cy, cx], order=3, mode='nearest')
            num[:, :, c] += plane if w is None else plane * w
        den += 1.0 if w is None else w
    return num, den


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
            self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp_context())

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


def stack_ser(path: str, mode: str = 'multipoint', keep: float = 0.25, ap_size: int = 0,
              debayer_method: str = 'rcd', workers: int = 0,
              progress: Optional[Callable[[str, int, int], None]] = None,
              cancel: Optional[Callable[[], None]] = None) -> PlanetaryResult:
    """Stack one SER or uncompressed AVI file. ``mode`` 'frame' (whole-frame alignment) or 'multipoint'.
    ``workers`` 0 = up to 8 processes, 1 = this process only."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    if not 0.0 < keep <= 1.0:
        raise ValueError(f"keep must be in (0, 1], not {keep}")
    t0 = time.time()
    frames, _info, pattern = open_video(path)
    n = int(frames.shape[0])
    fh, fw = int(frames.shape[1]), int(frames.shape[2])
    del frames
    workers = workers or min(8, os.cpu_count() or 1)
    if n < 40:
        workers = 1          # starting processes would cost more than the work
    notes: List[str] = []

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
        if len(ok) < 3:
            raise ValueError(f'No planet found in {os.path.basename(path)} '
                             f'({len(ok)} of {n} frames): the planetary stacker needs a '
                             'bright disk on a dark sky')
        disk = int(np.percentile([max(found[i][2], found[i][3]) for i in ok], 90))
        margin = int(max(16, 0.15 * disk))
        roi = int(2 * math.ceil((disk * 1.2 + 2 * margin) / 2))
        roi = min(roi, (min(fh, fw) // 2) * 2)
        origins = {i: (_even_origin(found[i][0], roi, fh), _even_origin(found[i][1], roi, fw))
                   for i in ok}
        state.update(roi=roi, disk=disk, origins=origins,
                     centres={i: found[i][:2] for i in ok})

        # 2. whole-frame sharpness on the planet itself
        run.start(state)
        quality = {}
        for part in run.map(_rate_chunk, ok, 'Planetary: rating frames'):
            quality.update(dict(part))
        ranked = sorted(ok, key=lambda i: -quality[i])

        # 3. reference: the best frames, aligned to the best one, averaged
        _init_worker(state)
        _STATE['_token'] = None
        n_ref = int(np.clip(round(0.1 * len(ok)), 3, 50))
        win_roi, lp_roi = _hann(roi), _lowpass((roi, roi))
        best = _roi_lum(ranked[0])
        acc = np.zeros((roi, roi), np.float64)
        for i in ranked[:n_ref]:
            lum = _roi_lum(i)
            acc += ndimage.shift(lum, refine_shift(best, lum, win_roi, lp_roi), order=1,
                                 mode='nearest')
        ref = (acc / n_ref).astype(np.float32)
        ref_disk = find_planet(ref)
        yy, xx = np.ogrid[:roi, :roi]
        if ref_disk is not None:
            ref_mask = (yy - ref_disk[0]) ** 2 + (xx - ref_disk[1]) ** 2 <= (0.4 * disk) ** 2
        else:
            ref_mask = np.ones((roi, roi), bool)
        ref_level = float(np.median(ref[ref_mask]))

        # 4-5. whole-frame shift of every frame; AP shifts and sharpness in multipoint
        mode_eff, aps, centers = 'frame', 0, np.zeros((0, 2), np.int64)
        if mode == 'multipoint':
            aps = ap_size if ap_size and ap_size > 0 else auto_ap_size(disk)
            aps = int(max(8, aps - aps % 2))
            centers = place_aps(ref, aps)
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

        # 6. resample each used frame once through its shift field, add with its weight
        pad = int(2 * math.ceil((search + 6) / 2))
        state.update(mode=mode_eff, pad=pad, debayer_method=debayer_method,
                     gshift=gshift, scale=scale, frame_sel=frame_sel,
                     ap_dy=ap_dy, ap_dx=ap_dx, ap_ok=ap_ok, sel=sel)
        for key in ('ref', 'ref_mask'):
            state.pop(key, None)
        run.start(state)
        num = np.zeros((roi, roi, 3), np.float64)
        den = np.zeros((roi, roi), np.float64)
        for part_num, part_den in run.map(_warp_chunk, used, 'Planetary: stacking',
                                          per_worker=2):
            num += part_num
            den += part_den
    finally:
        run.close()
        _STATE.clear()
    stack = (num / np.maximum(den, 1e-9)[:, :, None]).astype(np.float32)
    return PlanetaryResult(stack=stack, mode=mode_eff, n_frames=n, n_usable=len(usable),
                           n_keep=n_keep, ap_size=aps, ap_centers=centers, disk_size=disk,
                           seconds=time.time() - t0, notes=notes)


def white_balance_disk(rgb: np.ndarray) -> np.ndarray:
    """Equal channel means over the bright disk (one gain per channel: stays linear)."""
    lum = rgb.mean(axis=2)
    s = ndimage.gaussian_filter(lum, 2.0)
    bg = float(np.percentile(s, 10))
    mask = s > bg + 0.3 * (float(s.max()) - bg)
    if mask.sum() < 25:
        return rgb
    sky = np.percentile(rgb.reshape(-1, 3), 10, axis=0)
    means = rgb[mask].mean(axis=0) - sky
    if np.any(means <= 0):
        return rgb
    gains = means.mean() / means
    return ((rgb - sky) * gains + sky).astype(np.float32)


def sharpen_preview(rgb: np.ndarray, amount: float = 1.5) -> np.ndarray:
    """Two-layer unsharp mask (fine and medium detail) for the preview JPEG only."""
    g1 = ndimage.gaussian_filter(rgb, (1.0, 1.0, 0))
    g2 = ndimage.gaussian_filter(rgb, (2.5, 2.5, 0))
    return rgb + amount * (rgb - g1) + 0.6 * amount * (g1 - g2)


def render_preview(rgb: np.ndarray, sharpen: bool = True) -> np.ndarray:
    """8-bit display image: sky to black, the disk's bright end to white, gamma 1/1.2."""
    img = sharpen_preview(rgb) if sharpen else rgb
    lum = rgb.mean(axis=2)
    black = float(np.percentile(lum, 10))
    white = float(np.percentile(lum, 99.9))
    if white <= black:
        white = black + 1.0
    x = np.clip((img - black) / (white - black), 0, 1) ** (1 / 1.2)
    return (x * 255 + 0.5).astype(np.uint8)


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

VIDEO_EXTENSIONS = ('.ser', '.avi')


def open_video(path: str):
    """``(frames, info, pattern)`` for a SER or uncompressed AVI file."""
    if path.lower().endswith('.avi'):
        from src.io_avi import open_avi
        return open_avi(path)
    from src.io_ser import open_ser
    return open_ser(path)


def video_files_in(directory: str) -> List[str]:
    return sorted(os.path.join(directory, f) for f in os.listdir(directory)
                  if f.lower().endswith(VIDEO_EXTENSIONS)
                  and os.path.isfile(os.path.join(directory, f)))


def output_paths(sers: Sequence[str], output: str) -> List[str]:
    if len(sers) == 1:
        return [output]
    stem, ext = os.path.splitext(output)
    return [f"{stem}_{os.path.splitext(os.path.basename(s))[0]}{ext or '.fits'}" for s in sers]


def save_result(res: PlanetaryResult, video_path: str, output: str, args=None) -> None:
    from astropy.io import fits

    from src.utils import read_version
    rgb = white_balance_disk(res.stack)
    hdr = fits.Header()
    hdr['RAWSTACK'] = (True, 'linear stack, not post-processed')
    hdr['NFRAMES'] = (res.n_keep, 'frames stacked per pixel')
    hdr['PLANALGN'] = (res.mode, 'planetary alignment: frame or multipoint')
    hdr['PLANKEEP'] = (round(res.n_keep / max(res.n_usable, 1), 4), 'fraction of frames kept')
    hdr['PLANAPS'] = (int(len(res.ap_centers)), 'alignment points')
    hdr['PLANAPSZ'] = (int(res.ap_size), 'alignment point box (px)')
    hdr['VIDFILE'] = os.path.basename(video_path)[:68]
    hdr['VIDNFRM'] = (res.n_frames, 'frames in the video file')
    hdr['VIDUSED'] = (res.n_usable, 'frames with the planet found and aligned')
    try:
        hdr['SWCREATE'] = f'OriginStack {read_version()}'
    except Exception:
        _log.debug("planetary: no version for header", exc_info=True)
    fits.PrimaryHDU(np.transpose(rgb, (2, 0, 1)).astype(np.float32), header=hdr).writeto(
        output, overwrite=True)
    from PIL import Image
    Image.fromarray(render_preview(rgb)).save(os.path.splitext(output)[0] + '.jpg', quality=92)
    export = (getattr(args, 'export', None) or '') if args is not None else ''
    if 'tiff' in [e.strip().lower() for e in export.split(',')]:
        from src.pipeline import _save_tiff
        _save_tiff(rgb, output, args)


def run_planetary_directory(directory: str, output: str, args) -> List[str]:
    """``--planetary-align``: stack every SER or AVI file in ``directory`` with this module.
    Returns the FITS paths written."""
    from src.models import check_cancel
    from src.utils import safe_print
    mode = getattr(args, 'planetary_align', 'multipoint')
    keep = float(getattr(args, 'planetary_keep', 0.25))
    ap_size = int(getattr(args, 'planetary_ap_size', 0) or 0)
    method = getattr(args, 'debayer_method', 'rcd') or 'rcd'
    sers = video_files_in(directory)
    if not sers:
        safe_print(f"  ERROR: --planetary-align needs SER or AVI video; none in {directory}")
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
                        cancel=lambda: check_cancel(ev, "cancelled during planetary stacking"))
        for note in res.notes:
            safe_print(f"  Note: {note}")
        aps = (f", {len(res.ap_centers)} alignment points of {res.ap_size} px"
               if res.mode == 'multipoint' else '')
        safe_print(f"  Planet {res.disk_size} px across; {res.n_usable} of {res.n_frames} frames "
                   f"usable, {res.n_keep} kept per pixel{aps}; {res.seconds:.1f} s")
        save_result(res, ser, out, args)
        safe_print(f"  Wrote {out} (linear) and {os.path.splitext(out)[0]}.jpg (sharpened preview)")
        written.append(out)
    return written
