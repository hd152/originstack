"""``--animate``: an animation of what moved during the session -- a comet against the
stars, or an asteroid the mover search found -- as ``<stem>_animation.webp`` (lossy, ~300 KB,
for sharing) and ``.gif`` (640 px, plays everywhere; noisy sky makes it several MB).

Phase 3 hands over the star-aligned frames while they still exist (``bin_frames``): the frames
are put in time order and averaged in ``N_BINS`` consecutive groups, each group 2x2-binned and
kept as float16 (~9 MB per group for an Origin frame), so the animation costs one pass over the
frames (~20 s) and a few hundred MB, and every animation frame is several subs deep. After the
run (``run_animation``) the region around the comet's or the mover's track is cut out, each
group's own smooth background is removed per channel (the sky brightens and its gradient turns
as the target sets), and every frame gets one identical stretch so brightness does not flicker
(``render_frames``: display-only smoothing, one stretch for all channels, clipped cores faded
to white). Each frame carries its UTC time.

It shows where comet mode put the comet: with the ephemeris (online) that is reliable; offline
on a faint comet the brightest-blob fallback can pick a star. Nothing moving -> a note and no
file. Never touches the stack.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.utils import safe_print

_log = logging.getLogger("originstack")

try:
    from scipy import ndimage as _ndi
except ImportError:
    _ndi = None

N_BINS = 30                 # animation frames (fewer when there are fewer subs)
MIN_PER_BIN = 2             # subs averaged per animation frame, at least
BINNING = 2                 # 2x2 pixel binning of the kept groups
MARGIN_FRAC = 0.35          # crop margin around the track, as a share of its larger side
MIN_CROP = 220              # smallest crop side, binned px
MAX_SIDE = 900              # WebP frames at most this many px wide/high
GIF_SIDE = 640              # the GIF smaller: noisy sky compresses badly in GIF
TEMPORAL = 3                # display frame = running mean of this many groups
BLUR = 0.7                  # display-only Gaussian blur, binned px
DESAT_FROM = 0.55           # fade to white above this display level (clipped cores)
FRAME_MS = (90, 220)        # display time per frame, clamped; ~4 s per loop
STF_SHADOWS = -2.8          # automatic screen stretch (PixInsight's rule)
STF_TARGET = 0.18


# ── Phase 3: keep time-binned groups of the aligned frames ─────────────

def _bin2(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:h, :w].reshape(h // k, k, w // k, k, -1).mean(axis=(1, 3))


def bin_frames(aligned, times_min: Sequence[float], n_bins: int = N_BINS,
               binning: int = BINNING, progress=None) -> Optional[Dict[str, Any]]:
    """Average ``aligned`` (N, H, W, C; anything indexable by frame, e.g. the half-float
    store) in ``n_bins`` consecutive groups of the frames in time order. Returns
    {'bins': (B, h, w, C) float16, 'times': (B,) mean minutes, 'counts': (B,), 'binning'}, or
    None with fewer than 2 * MIN_PER_BIN frames."""
    n = len(times_min)
    if n < 2 * MIN_PER_BIN:
        return None
    order = np.argsort(np.asarray(times_min, dtype=float), kind='stable')
    b = int(max(2, min(n_bins, n // MIN_PER_BIN)))
    groups = np.array_split(order, b)
    out = None
    for gi, g in enumerate(groups):
        acc = None
        for j in g:
            f = _bin2(np.asarray(aligned[int(j)], dtype=np.float32), binning)
            acc = f if acc is None else acc + f
        mean = acc / float(len(g))
        if out is None:
            out = np.empty((b,) + mean.shape, dtype=np.float16)
        out[gi] = np.clip(mean, -65000, 65000).astype(np.float16)
        if progress is not None:
            progress(gi + 1, b)
    t = np.asarray(times_min, dtype=float)
    return {'bins': out, 'times': np.array([float(np.mean(t[g])) for g in groups]),
            'counts': np.array([len(g) for g in groups]), 'binning': int(binning)}


# ── where to look ────────────────────────────────────────────────────────

def mover_points(moving_result: Optional[Dict[str, Any]], times_min: Sequence[float]
                 ) -> List[Tuple[str, np.ndarray]]:
    """(label, (K, 2) y, x positions over the session) for each mover track, in aligned-stack
    pixels. ``moving_result``: ``args._moving_result`` (``moving_objects`` tracks move as
    x0 + vx * (t - t_mid))."""
    if not moving_result:
        return []
    res = moving_result.get('result') or {}
    t = np.asarray(moving_result.get('times_min', times_min), dtype=float)
    if t.size == 0:
        return []
    out = []
    for k, tr in enumerate(res.get('tracks') or [], 1):
        try:
            ts = np.linspace(t.min(), t.max(), 8) - float(tr['t_mid'])
            ys = float(tr['y0']) + float(tr['vy']) * ts
            xs = float(tr['x0']) + float(tr['vx']) * ts
            out.append((f"mover {k}", np.column_stack([ys, xs])))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def comet_points(info: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    """(K, 2) y, x positions of the comet nucleus in aligned-stack pixels, from
    ``args._comet_info`` ({'nucleus_aligned', 'track', 'crop_top_left'}), or None."""
    if not info or info.get('nucleus_aligned') is None:
        return None
    ny, nx = (float(v) for v in info['nucleus_aligned'])
    top, left = info.get('crop_top_left', (0, 0))
    track = info.get('track')
    pts = np.array([[ny, nx]], dtype=float)
    if track is not None and len(track):
        pts = np.vstack([pts, np.asarray(track, dtype=float).reshape(-1, 2) + [ny, nx]])
    return pts - np.array([top, left], dtype=float)


def crop_box(points: np.ndarray, shape_hw: Tuple[int, int], binning: int,
             comet: bool = False) -> Tuple[int, int, int, int]:
    """(y0, y1, x0, x1) in binned pixels around ``points`` (real pixels): the track's box plus
    a margin (a comet's tail and coma need more: 3x), at least ``MIN_CROP`` square, kept in
    the frame. The whole frame when that is nearly as large."""
    h, w = shape_hw
    p = np.asarray(points, dtype=float) / binning
    y0, x0 = p.min(axis=0)
    y1, x1 = p.max(axis=0)
    side = max(y1 - y0, x1 - x0)
    margin = max(MARGIN_FRAC * side, MIN_CROP / 2) * (3.0 if comet else 1.0)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    half = max(side / 2 + margin, MIN_CROP / 2)
    hy = min(half, h / 2)
    hx = min(half * 1.25, w / 2)                       # a little wider than tall
    ya = int(np.clip(round(cy - hy), 0, max(0, h - 2 * hy)))
    xa = int(np.clip(round(cx - hx), 0, max(0, w - 2 * hx)))
    yb, xb = int(min(h, ya + round(2 * hy))), int(min(w, xa + round(2 * hx)))
    if (yb - ya) * (xb - xa) > 0.7 * h * w:
        return 0, h, 0, w
    return ya, yb, xa, xb


# ── rendering ────────────────────────────────────────────────────────────

def _background(x: np.ndarray, cell: Optional[int] = None) -> np.ndarray:
    """Smooth background of one channel: block medians (3x3 median filtered), bilinear.
    Cells a quarter of the region's shorter side by default: ~100 px cells ate into a
    comet's coma and tail (Lemmon 2025-10-24) and left a dark band beside the tail."""
    h, w = x.shape
    if cell is None:
        cell = max(32, min(h, w) // 4)
    cell = max(8, min(cell, h // 3, w // 3))
    hb, wb = max(1, h // cell), max(1, w // cell)
    m = np.median(x[:hb * cell, :wb * cell].reshape(hb, cell, wb, cell), axis=(1, 3))
    if m.shape[0] >= 3 and m.shape[1] >= 3:
        m = _ndi.median_filter(m, 3)
    return _ndi.zoom(m, (h / hb, w / wb), order=1)[:h, :w]


def _mtf(m: float, x):
    return (m - 1) * x / ((2 * m - 1) * x - m)


def render_frames(bins: np.ndarray, box: Tuple[int, int, int, int]) -> List[np.ndarray]:
    """(h, w, 3) uint8 frames: each group's region with each channel's own smooth background
    removed (so the sky is neutral), a running mean over ``TEMPORAL`` neighbouring groups and a
    light blur (display only: each group is a few subs, and noise made a 900 px GIF 21 MB),
    then one stretch for every frame and channel, computed on the luminance of the mean of all
    groups: shadows 2.8 sky sigma below the sky, the sky at ``STF_TARGET`` grey, white near the
    brightest light. One stretch for the three channels keeps colour: per-channel white points
    turned a comet's coma magenta (Lemmon 2025-10-24)."""
    ya, yb, xa, xb = box
    reg = np.asarray(bins[:, ya:yb, xa:xb, :3], dtype=np.float32)
    flat = np.empty_like(reg)
    for i in range(reg.shape[0]):
        for c in range(3):
            flat[i, :, :, c] = reg[i, :, :, c] - _background(reg[i, :, :, c])
    if reg.shape[0] >= TEMPORAL:
        k = TEMPORAL // 2
        cs = np.cumsum(np.concatenate([np.zeros_like(flat[:1]), flat]), axis=0)
        idx = np.arange(flat.shape[0])
        lo_i, hi_i = np.clip(idx - k, 0, None), np.clip(idx + k + 1, None, flat.shape[0])
        flat = (cs[hi_i] - cs[lo_i]) / (hi_i - lo_i)[:, None, None, None]
    flat = _ndi.gaussian_filter(flat, (0, BLUR, BLUR, 0))
    lum = flat.mean(axis=3)
    mean = lum.mean(axis=0)
    med = float(np.median(mean))
    mad = 1.4826 * float(np.median(np.abs(mean - med)))
    noise = mad * np.sqrt(reg.shape[0] / min(TEMPORAL, reg.shape[0]))   # one frame's noise
    lo = med + STF_SHADOWS * noise
    white = max(float(np.percentile(_ndi.gaussian_filter(mean, 1.0), 99.995)), med + 10 * noise)
    x_med = (med - lo) / max(white - lo, 1e-12)
    m = float(_mtf(STF_TARGET, np.clip(x_med, 1e-6, 1 - 1e-6)))
    frames = []
    for i in range(flat.shape[0]):
        x = np.clip((flat[i] - lo) / max(white - lo, 1e-12), 0, 1)
        y = np.clip(_mtf(m, x), 0, 1)
        # A core that clips in one channel (a comet's coma in green) turns that channel's
        # complement (magenta): fade toward white as the brightest channel nears the top.
        top = y.max(axis=2, keepdims=True)
        wgt = np.clip((top - DESAT_FROM) / (1.0 - DESAT_FROM), 0, 1)
        y = y + (top - y) * wgt
        frames.append((y * 255 + 0.5).astype(np.uint8))
    return frames


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    size = max(12, im.width // 40)
    try:
        f = ImageFont.load_default(size=size)
    except TypeError:
        f = ImageFont.load_default()
    pad = max(4, size // 3)
    box = d.textbbox((pad, im.height - size - 2 * pad), text, font=f)
    d.rectangle((box[0] - pad // 2, box[1] - pad // 2, box[2] + pad // 2, box[3] + pad // 2),
                fill=(0, 0, 0))
    d.text((pad, im.height - size - 2 * pad), text, font=f, fill=(230, 230, 230))
    return np.asarray(im)


def _resized(frames: List[np.ndarray], side: int):
    from PIL import Image
    ims = [Image.fromarray(f) for f in frames]
    if max(ims[0].size) > side:
        sc = side / max(ims[0].size)
        size = (max(1, round(ims[0].width * sc)), max(1, round(ims[0].height * sc)))
        ims = [im.resize(size, Image.LANCZOS) for im in ims]
    return ims


def write_gif(frames: List[np.ndarray], path: str, frame_ms: int) -> None:
    from PIL import Image
    ims = _resized(frames, GIF_SIDE)
    # one shared palette from all frames: per-frame palettes make the sky flicker
    sheet = Image.new('RGB', (ims[0].width, ims[0].height * len(ims)))
    for i, im in enumerate(ims):
        sheet.paste(im, (0, i * ims[0].height))
    pal = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(frame_ms), loop=0,
              optimize=False, disposal=1)


def write_webp(frames: List[np.ndarray], path: str, frame_ms: int) -> bool:
    """Animated WebP (lossy): smooth gradients and a fraction of the GIF's size. False when
    this Pillow has no WebP."""
    from PIL import features
    if not features.check('webp'):
        return False
    ims = _resized(frames, MAX_SIDE)
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(frame_ms), loop=0,
                quality=80, method=4)
    return True


def _clock(t0_utc: Optional[str], minutes: float) -> str:
    if t0_utc:
        try:
            t = datetime.fromisoformat(str(t0_utc).replace('Z', '')) + timedelta(minutes=minutes)
            return t.strftime('%Y-%m-%d %H:%M UTC')
        except ValueError:
            pass
    return f"+{minutes:.0f} min"


def run_animation(args, output_path: str) -> Optional[str]:
    """Write ``<stem>_animation.webp`` (small, for sharing) and ``.gif`` (plays everywhere)
    from ``args._anim`` (Phase 3's groups) around the comet (``args._comet_info``) or the
    first mover track (``args._moving_result``). Returns the first path written, or None (with
    a note) when there is nothing to show."""
    anim = getattr(args, '_anim', None)
    if not anim or _ndi is None:
        safe_print("  Animation: the aligned frames were not kept (checkpoint resume, or too "
                   "few frames) -- skipped")
        return None
    bins, k = anim['bins'], int(anim['binning'])
    h, w = bins.shape[1:3]
    pts, what, comet = None, None, False
    cp = comet_points(getattr(args, '_comet_info', None))
    if cp is not None:
        pts, what, comet = cp, "the comet", True
    else:
        movers = mover_points(getattr(args, '_moving_result', None), anim['times'])
        if movers:
            what, pts = movers[0]
    if pts is None:
        safe_print("  Animation: nothing moved in this session (no comet, no mover track) -- "
                   "skipped")
        return None
    box = crop_box(pts, (h, w), k, comet=comet)
    frames = render_frames(bins, box)
    t0 = getattr(args, '_anim_t0_utc', None)
    target = getattr(args, '_anim_label', '') or ''
    frames = [_label(f, (f"{target}  " if target else "") + _clock(t0, float(t)))
              for f, t in zip(frames, anim['times'])]
    span = float(anim['times'][-1] - anim['times'][0]) if len(anim['times']) > 1 else 0.0
    ms = int(np.clip(4000 / max(len(frames), 1), *FRAME_MS))
    stem = os.path.splitext(output_path)[0] + '_animation'
    written = []
    for ext, writer in (('.webp', write_webp), ('.gif', write_gif)):
        try:
            if writer(frames, stem + ext, ms) is not False:
                written.append(stem + ext)
        except Exception as exc:
            safe_print(f"  Animation: could not write {ext} ({exc})")
            _log.debug("animation write failed", exc_info=True)
    if not written:
        return None
    caption = f"{target or what.capitalize()}: {span:.0f} min in {len(frames)} frames"
    safe_print(f"  Animation: {what} over {span:.0f} min, {len(frames)} frames of "
               f"{int(np.mean(anim['counts'])):d} subs each -> "
               + ", ".join(os.path.basename(p) for p in written))
    try:                                        # the window plays the WebP when there is one
        from src.ui_events import get_ui_events
        get_ui_events().set_animation(written[0], caption)
    except Exception as exc:
        _log.debug("animation: not handed to the window: %s", exc)
    return written[0]
