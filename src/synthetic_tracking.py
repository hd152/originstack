"""Synthetic tracking: a blind search for movers too faint for any single frame
(``--synthetic-tracking``, opt-in).

``moving_objects.find_moving_objects`` detects candidates in each frame first and then links
them, so a mover must reach ~5 sigma in single frames. On real Origin sessions that found none
of seven V 15-16 asteroids whose light the known-path stack (``known_asteroids.py``) recovers
(1658 Innes, V 15.3, reached 5 sigma in only 8 of 80 frames; dev-notes/module-notes.md,
2026-12-24).

Synthetic tracking turns the order round (Zhai et al., PASP 136, 034401, 2024; Zhai & Zhai,
arXiv 2610.37594, 2026): the star-subtracted frames are shifted and added along every trial
velocity of a grid, and detection runs on each sum. A mover of SNR s per frame reaches about
s * sqrt(N) in the sum along its own velocity, so 1.5 sigma a frame over 80 frames is ~13 sigma.

Steps (all numpy):

  1. residual_j = lum(frame_j) - lum(stack), stars and edges masked to zero (the same mask as
     the linker), binned b x b so the PSF is ~2.5 binned px, divided by its own robust
     variance (inverse-variance weights);
  2. frames close in time are summed into groups: within a group the fastest trial mover
     drifts at most ``SMEAR_PX`` binned px, so a group can be shifted as one frame;
  3. for every velocity in the grid the groups are shifted by whole binned pixels to the
     session's middle time and added, smoothed at the PSF (the matched filter) and divided by
     the sum's robust noise; local maxima above the threshold are candidates;
  4. candidates are merged (one per position), their velocity refined from the two halves of
     the session, and kept only when (a) each half alone shows it, (b) it is brighter at its
     own velocity than standing still (a residual of a fixed source peaks at v = 0), and
     (c) with scipy, it is not much sharper than the stars (a hot pixel the alignment carries
     along: ``moving_objects.sharper_than_stars``).

The result is in ``moving_objects``' track format, so the CSV, the tracked stacks and the
field check's MPC report take it as they take a linked track.

Cost: velocities x (groups + ~20) x binned pixels. A session whose grid would exceed
``MAX_OPS`` is binned more coarsely (printed); very long sessions want the hierarchical
partial sums of Zhai & Zhai 2026, which this prototype does not have.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_log = logging.getLogger("originstack")

DEFAULT_SNR = 7.0           # in the sum; the PASP paper uses 7.5 on its survey fields
DEFAULT_MAX_SPEED = 1.5     # aligned px / min: main belt at ~1.5"/px is 0.2-0.6
MIN_SPEED_FWHM = 1.5        # slower than this many FWHM over the session = not told from fixed
SMEAR_PX = 0.35             # binned px the fastest trial mover may drift inside one time group
GRID_PX = 0.6               # velocity step: drift error at the session's ends, binned px
HALF_FRACTION = 0.45        # each half's SNR over the whole sum's (0.71 expected)
HALF_MIN_SNR = 3.0
STILL_FRACTION = 0.7        # the v = 0 sum's SNR must stay below this x the candidate's
MAX_OPS = 1.5e11            # element operations before the search bins more coarsely
MAX_CANDIDATES = 20


def _lum(frame: np.ndarray) -> np.ndarray:
    f = np.asarray(frame, dtype=np.float32)
    if f.ndim == 2:
        return f
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def _bin(a: np.ndarray, b: int) -> np.ndarray:
    if b <= 1:
        return np.ascontiguousarray(a, dtype=np.float32)
    h, w = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    return a[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3)).astype(np.float32)


def _gauss_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def _blur(img: np.ndarray, kern: np.ndarray) -> np.ndarray:
    """Separable convolution with zero padding (edges are masked anyway)."""
    r = len(kern) // 2
    tmp = np.zeros_like(img)
    for i, w in enumerate(kern):
        d = i - r
        if d >= 0:
            tmp[:, :img.shape[1] - d] += w * img[:, d:]
        else:
            tmp[:, -d:] += w * img[:, :d]
    out = np.zeros_like(img)
    for i, w in enumerate(kern):
        d = i - r
        if d >= 0:
            out[:img.shape[0] - d, :] += w * tmp[d:, :]
        else:
            out[-d:, :] += w * tmp[:d, :]
    return out


def _shift_add(acc: np.ndarray, img: np.ndarray, dx: int, dy: int) -> None:
    """acc[y, x] += img[y + dy, x + dx] where both exist."""
    h, w = img.shape
    if abs(dx) >= w or abs(dy) >= h:
        return
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    acc[yd, xd] += img[ys, xs]


def _local_max(snr: np.ndarray, ys: np.ndarray, xs: np.ndarray, r: int) -> np.ndarray:
    h, w = snr.shape
    keep = np.ones(len(ys), bool)
    v = snr[ys, xs]
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            yy, xx = np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)
            keep &= v >= snr[yy, xx]
    return keep


class _Cube:
    """Binned, weighted residual groups of one session."""

    def __init__(self, groups: np.ndarray, t: np.ndarray, frame_group: np.ndarray,
                 valid: np.ndarray, b: int, fwhm_b: float, t_mid: float):
        self.groups, self.t, self.frame_group = groups, t, frame_group
        self.valid, self.b, self.fwhm_b, self.t_mid = valid, b, fwhm_b, t_mid
        self.kern = _gauss_kernel(max(fwhm_b / 2.355, 0.6))

    def shifted_sum(self, vx: float, vy: float, which: Optional[np.ndarray] = None
                    ) -> np.ndarray:
        acc = np.zeros(self.groups.shape[1:], np.float32)
        idx = range(len(self.t)) if which is None else np.nonzero(which)[0]
        for g in idx:
            tt = self.t[g] - self.t_mid
            _shift_add(acc, self.groups[g], int(round(vx * tt)), int(round(vy * tt)))
        return acc

    def filtered(self, vx: float, vy: float, which: Optional[np.ndarray] = None) -> np.ndarray:
        return _blur(self.shifted_sum(vx, vy, which), self.kern)

    def noise(self, img: np.ndarray) -> float:
        s = img[::3, ::3][self.valid[::3, ::3]]
        if s.size < 100:
            return float('nan')
        med = float(np.median(s))
        return 1.4826 * float(np.median(np.abs(s - med)))


REF_BLOCKS = 8              # time blocks for the leave-out reference
REF_GAP = 0.25              # of the span: a frame's reference leaves out frames this close in time
MAX_CUBE_BYTES = 2.5e9      # binned frames held in memory for the leave-out reference


def _leave_out_refs(lum: np.ndarray, times: np.ndarray, span: float
                    ) -> Tuple[List[np.ndarray], np.ndarray]:
    """Per-frame references that leave out the frames close in time.

    The session's own stack holds a faint mover smeared along its path (no frame rejects
    light at 1-2 sigma), so subtracting it takes away a share of the mover that grows as
    the motion shrinks: 40% at 2.4 FWHM of motion in simulation. Here each frame's
    reference is the median of the frames at least ``REF_GAP`` of the span away in time,
    where the mover stood elsewhere. Frames are grouped in ``REF_BLOCKS`` time blocks so
    only that many medians are taken. Returns (references, block of each frame)."""
    n = len(times)
    edges = np.linspace(times.min(), times.max(), REF_BLOCKS + 1)
    block = np.clip(np.searchsorted(edges, times, side='right') - 1, 0, REF_BLOCKS - 1)
    centre = 0.5 * (edges[:-1] + edges[1:])
    refs: List[np.ndarray] = []
    for k in range(REF_BLOCKS):
        far = np.abs(centre - centre[k]) > REF_GAP * span
        use = np.isin(block, np.nonzero(far)[0])
        if use.sum() < 5:
            use = block != k
        refs.append(np.median(lum[use], axis=0).astype(np.float32) if use.any()
                    else np.median(lum, axis=0).astype(np.float32))
    return refs, block


def _build_cube(frames, times_min: np.ndarray, ref_lum: np.ndarray, mask: np.ndarray,
                fwhm: float, b: int, vmax_b: float) -> Optional[_Cube]:
    n = frames.shape[0]
    span = float(times_min.max() - times_min.min())
    valid = _bin(mask.astype(np.float32), b) < 0.5 if b > 1 else ~mask
    shape = valid.shape
    lum = None
    if n * shape[0] * shape[1] * 4 <= MAX_CUBE_BYTES:
        lum = np.empty((n,) + shape, np.float32)
        for j in range(n):
            lum[j] = _bin(_lum(frames[j]), b)
        refs, block = _leave_out_refs(lum, times_min, span)
    else:
        # too many frames to hold: subtract the session stack (loses light of slow movers)
        ref_b = _bin(ref_lum, b)
    order = np.argsort(times_min, kind='stable')
    t_sorted = times_min[order]
    tau = SMEAR_PX / max(vmax_b, 1e-6)
    gid = np.zeros(n, int)
    g, start = 0, t_sorted[0]
    for k in range(n):
        if t_sorted[k] - start > tau:
            g, start = g + 1, t_sorted[k]
        gid[k] = g
    n_groups = g + 1
    groups = np.zeros((n_groups,) + shape, np.float32)
    wsum = np.zeros(n_groups)
    twsum = np.zeros(n_groups)
    frame_group = np.empty(n, int)
    for k, j in enumerate(order):
        if lum is not None:
            r = lum[j] - refs[block[j]]
        else:
            r = _bin(_lum(frames[j]), b) - ref_b
        r[~valid] = 0.0
        s = r[valid]
        med = float(np.median(s)) if s.size else 0.0
        sig = 1.4826 * float(np.median(np.abs(s - med))) if s.size else 0.0
        if not np.isfinite(sig) or sig <= 0:
            frame_group[j] = -1
            continue
        w = 1.0 / sig ** 2
        groups[gid[k]] += (r - med) * w * valid
        wsum[gid[k]] += w
        twsum[gid[k]] += w * times_min[j]
        frame_group[j] = gid[k]
    del lum
    used = wsum > 0
    if used.sum() < 4:
        return None
    t = np.where(used, twsum / np.maximum(wsum, 1e-30), 0.0)
    remap = -np.ones(n_groups, int)
    remap[used] = np.arange(int(used.sum()))
    frame_group = np.where(frame_group >= 0, remap[np.maximum(frame_group, 0)], -1)
    t_mid = float(np.median(times_min))
    return _Cube(groups[used], t[used], frame_group, valid, b, fwhm / b, t_mid)


def _grid(vmax_b: float, vmin_b: float, span: float) -> Tuple[np.ndarray, np.ndarray]:
    dv = GRID_PX / max(span / 2.0, 1e-6)
    g = np.arange(-vmax_b, vmax_b + dv / 2, dv)
    vx, vy = np.meshgrid(g, g)
    keep = np.hypot(vx, vy) >= vmin_b
    return vx[keep], vy[keep]


def _refine(cube: _Cube, vx: float, vy: float, x: float, y: float, dv: float, sigma: float
            ) -> Tuple[float, float, float, float, float]:
    """The velocity near a grid candidate that makes the source peak highest, on a grid three
    times finer, and where it peaks. (Centroids of the two halves' sums were tried first and
    drifted: at a few sigma per half the window's noise pulls them.)"""
    best = (-np.inf, vx, vy, x, y)
    r = max(1, int(round(cube.fwhm_b)))
    for ddy in np.linspace(-dv, dv, 7):
        for ddx in np.linspace(-dv, dv, 7):
            img = cube.filtered(vx + ddx, vy + ddy)
            ix, iy = int(round(x)), int(round(y))
            h, w = img.shape
            y0, y1, x0, x1 = max(iy - r, 0), min(iy + r + 1, h), max(ix - r, 0), min(ix + r + 1, w)
            win = img[y0:y1, x0:x1]
            if win.size == 0:
                continue
            k = int(np.argmax(win))
            py, px = divmod(k, win.shape[1])
            v = float(win[py, px]) / sigma
            if v > best[0]:
                best = (v, vx + ddx, vy + ddy, float(x0 + px), float(y0 + py))
    return best


def _snr_at(img: np.ndarray, sigma: float, x: float, y: float, r: int = 1) -> float:
    ix, iy = int(round(x)), int(round(y))
    h, w = img.shape
    if not (0 <= ix < w and 0 <= iy < h):
        return float('nan')
    return float(img[max(iy - r, 0):iy + r + 1, max(ix - r, 0):ix + r + 1].max()) / sigma


def search(frames, times_min: Sequence[float], reference: np.ndarray, fwhm: float = 4.0,
           threshold: float = DEFAULT_SNR, max_speed: float = DEFAULT_MAX_SPEED,
           sources=None, mask: Optional[np.ndarray] = None, bin_factor: Optional[int] = None,
           max_ops: float = MAX_OPS, verbose: bool = False) -> Dict[str, Any]:
    """Synthetic-tracking search of an (N, H, W[, C]) aligned stack. Speeds in aligned px per
    minute. Returns {'tracks': [...] in moving_objects' format with 'method': 'synthetic',
    'n_velocities', 'bin', 'seconds', 'rejected': {reason: count}}."""
    t0 = time.time()
    times_min = np.asarray(times_min, dtype=float)
    n = int(frames.shape[0])
    span = float(times_min.max() - times_min.min()) if n else 0.0
    out: Dict[str, Any] = {'tracks': [], 'n_velocities': 0, 'bin': 0, 'seconds': 0.0,
                           'span_min': span, 'n_frames': n, 'rejected': {}}
    if n < 8 or span <= 0:
        return out
    ref_lum = _lum(reference)
    H, W = ref_lum.shape
    if mask is None:
        from src.moving_objects import EDGE_FWHM, star_mask
        mask = star_mask(ref_lum, sources, fwhm)
        e = int(np.ceil(EDGE_FWHM * fwhm))
        mask[:e] = mask[-e:] = True
        mask[:, :e] = mask[:, -e:] = True
    b = bin_factor or max(1, int(fwhm // 2.5))
    while True:
        vmax_b = max_speed / b
        vmin_b = MIN_SPEED_FWHM * (fwhm / b) / span
        vx_g, vy_g = _grid(vmax_b, vmin_b, span)
        n_groups = min(n, int(math.ceil(span * vmax_b / SMEAR_PX)) + 1)
        ops = len(vx_g) * (n_groups + 20) * (H // b) * (W // b)
        if ops <= max_ops or bin_factor is not None or b >= 8:
            break
        b += 1
    if len(vx_g) == 0:
        return out
    cube = _build_cube(frames, times_min, ref_lum, mask, fwhm, b, vmax_b)
    if cube is None:
        return out
    out['bin'], out['n_velocities'], out['n_groups'] = b, int(len(vx_g)), int(len(cube.t))
    if verbose:
        print(f"    synthetic tracking: {len(vx_g)} velocities x {len(cube.t)} time groups, "
              f"{H // b} x {W // b} px (bin {b})")
    # one noise level for the whole grid: the same frames, shifted
    pick = np.linspace(0, len(vx_g) - 1, min(7, len(vx_g))).astype(int)
    sigma = float(np.nanmedian([cube.noise(cube.filtered(vx_g[i], vy_g[i])) for i in pick]))
    if not np.isfinite(sigma) or sigma <= 0:
        return out
    pre = 0.85 * threshold
    rmax = max(1, int(round(cube.fwhm_b)))
    # a fixed source (a star's seeing residual, a variable) is brightest standing still:
    # leave out what the v = 0 sum already explains before candidates are ranked
    still = cube.filtered(0.0, 0.0) / sigma
    cands: List[Tuple[float, float, float, int, int]] = []
    for vx, vy in zip(vx_g, vy_g):
        snr = cube.filtered(vx, vy) / sigma
        ys, xs = np.nonzero((snr > pre) & cube.valid)
        if len(ys) == 0:
            continue
        lm = _local_max(snr, ys, xs, rmax)
        ys, xs = ys[lm], xs[lm]
        moving = still[ys, xs] < STILL_FRACTION * snr[ys, xs]
        for yy, xx in zip(ys[moving], xs[moving]):
            cands.append((float(snr[yy, xx]), float(vx), float(vy), int(xx), int(yy)))
    cands.sort(key=lambda c: -c[0])
    # one per position at mid-session, whatever its velocity: a mover also shows, weaker and
    # smeared, at the velocities next to its own
    sep = 3.0 * cube.fwhm_b
    chosen: List[Tuple[float, float, float, int, int]] = []
    for c in cands:
        if all(math.hypot(c[3] - d[3], c[4] - d[4]) > sep for d in chosen):
            chosen.append(c)
        if len(chosen) >= MAX_CANDIDATES:
            break
    rej: Dict[str, int] = {}
    early = cube.t < cube.t_mid
    tracks: List[Dict[str, Any]] = []
    dv = GRID_PX / max(span / 2.0, 1e-6)
    for snr0, vx, vy, xx, yy in chosen:
        s_full, vx_r, vy_r, x_r, y_r = _refine(cube, vx, vy, float(xx), float(yy), dv, sigma)
        if not np.isfinite(s_full) or s_full < threshold:
            rej['below threshold after refining'] = rej.get('below threshold after refining', 0) + 1
            continue
        if math.hypot(vx_r, vy_r) < vmin_b:
            rej['too slow'] = rej.get('too slow', 0) + 1
            continue
        s_still = _snr_at(still, 1.0, x_r, y_r)
        if np.isfinite(s_still) and s_still >= STILL_FRACTION * s_full:
            rej['fixed source'] = rej.get('fixed source', 0) + 1
            continue
        halves = []
        for h in (early, ~early):
            img = cube.filtered(vx_r, vy_r, h)
            halves.append(_snr_at(img, cube.noise(img), x_r, y_r))
        if not all(np.isfinite(s) and s >= max(HALF_MIN_SNR, HALF_FRACTION * s_full)
                   for s in halves):
            rej['one half only'] = rej.get('one half only', 0) + 1
            continue
        trk = _as_track(cube, times_min, vx_r, vy_r, x_r, y_r, s_full, halves, H, W)
        if trk is not None:
            tracks.append(trk)
    tracks = _drop_hot_pixels(frames, ref_lum, tracks, sources, fwhm, rej)
    out['tracks'] = tracks
    out['rejected'] = rej
    out['noise'] = sigma
    out['seconds'] = time.time() - t0
    return out


def _as_track(cube: _Cube, times_min: np.ndarray, vx_b: float, vy_b: float, x_b: float,
              y_b: float, snr: float, halves: Sequence[float], H: int, W: int
              ) -> Optional[Dict[str, Any]]:
    b = cube.b
    # binned pixel (i) covers aligned pixels [i*b, i*b + b): its centre is i*b + (b - 1)/2
    x0, y0 = x_b * b + (b - 1) / 2.0, y_b * b + (b - 1) / 2.0
    vx, vy = vx_b * b, vy_b * b
    tt = times_min - cube.t_mid
    xs, ys = x0 + vx * tt, y0 + vy * tt
    inside = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    if inside.sum() < 4:
        return None
    n_in = int(inside.sum())
    per = snr / math.sqrt(n_in)
    det = np.column_stack([np.nonzero(inside)[0], times_min[inside], xs[inside], ys[inside],
                           np.full(n_in, per)]).astype(np.float64)
    return {'vx': float(vx), 'vy': float(vy), 'x0': float(x0), 'y0': float(y0),
            't_mid': float(cube.t_mid), 'n_frames': n_in, 'rms_px': 0.0,
            'mean_snr': float(per), 'snr_sum': float(snr),
            'snr_halves': [float(h) for h in halves],
            'speed_px_per_min': float(math.hypot(vx, vy)),
            'direction_deg': float(math.degrees(math.atan2(vy, vx))),
            'detections': det, 'method': 'synthetic'}


def _drop_hot_pixels(frames, ref_lum, tracks, sources, fwhm, rej) -> List[Dict[str, Any]]:
    try:
        from src.moving_objects import _HAS_SCIPY, sharper_than_stars
    except Exception:
        return tracks
    if not _HAS_SCIPY or sources is None:
        return tracks
    kept = []
    for t in tracks:
        try:
            sharp = sharper_than_stars(frames, ref_lum, t, sources, fwhm)
        except Exception:
            _log.debug("synthetic tracking: sharpness test failed", exc_info=True)
            sharp = False
        if sharp:
            rej['sharper than stars'] = rej.get('sharper than stars', 0) + 1
        else:
            kept.append(t)
    return kept


def merge_new(linked: List[Dict[str, Any]], synthetic: List[Dict[str, Any]], fwhm: float
              ) -> List[Dict[str, Any]]:
    """The synthetic tracks that the linker did not already find (by position at the
    synthetic track's mid time, within 3 FWHM)."""
    out = []
    for s in synthetic:
        dup = False
        for t in linked:
            tt = s['t_mid'] - t['t_mid']
            x, y = t['x0'] + t['vx'] * tt, t['y0'] + t['vy'] * tt
            if math.hypot(x - s['x0'], y - s['y0']) <= 3.0 * fwhm:
                dup = True
                break
        if not dup:
            out.append(s)
    return out


def format_summary(res: Dict[str, Any]) -> str:
    head = (f"  Synthetic tracking: {res['n_velocities']} trial velocities, bin {res['bin']}, "
            f"{len(res['tracks'])} mover(s) at SNR >= threshold in the sum "
            f"({res['seconds']:.0f}s)")
    lines = [head]
    if res.get('rejected'):
        lines.append("    left out: " + ", ".join(f"{v} {k}" for k, v in sorted(res['rejected'].items())))
    for k, t in enumerate(res['tracks'], 1):
        lines.append(f"    S{k}: {t['speed_px_per_min']:.3f} px/min toward {t['direction_deg']:+.0f} deg, "
                     f"SNR {t['snr_sum']:.1f} in the sum ({t['snr_halves'][0]:.1f} / "
                     f"{t['snr_halves'][1]:.1f} in each half), near ({t['x0']:.0f}, {t['y0']:.0f})")
    return "\n".join(lines)
