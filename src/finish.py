"""Finishing by hand after the stretch: detail, curves, saturation and single colours.

The display image ([0, 1], what the stretch made) goes through one fixed chain, so an edit is a
handful of numbers and nothing is ever baked in: the desktop app's *Finish* tab renders the same
chain live, *Apply and save* renders it at full size, and ``--look`` runs it from a file.

    detail (fine, medium, large) -> brightness curve -> red, green, blue curves
    -> saturation, all colours and by hue

What usually needs hand-made masks is built in (``protect``, on by default):

* Stars. The detail layers are taken from the image with its stars cut down to what surrounds
  them (``_openings``), so sharpening neither blows a star up nor digs a dark ring round it.
* Noise. A detail layer is lifted by the share of its local energy that is not noise
  (``_Noise``, ``_Stretch``), and a colour only where it stands out of the sky's colour noise.

With ``protect`` off the layers are the plain ones, as a planet, the Moon or the Sun needs.

There is no highlight recovery here on purpose: where the stretch has faded a bright core to
white its colour is gone, and pulling the brightness back down makes it grey (seen on M31). The
stretch's white point and highlight protection work on the linear data and keep the colour.

Plain numpy, no toolkit. A neutral state is no operation: the very same array comes back.
Measurements: ``dev-notes/finish-editor.md``.
"""
from __future__ import annotations

import concurrent.futures
import os
import threading
from typing import Callable, List, Optional

import numpy as np

BANDS = ('red', 'yellow', 'green', 'cyan', 'blue', 'magenta')      # hues 0, 60, ... 300 degrees
CURVES = ('lum', 'red', 'green', 'blue')
DETAIL = ('fine', 'medium', 'large')
SLIDERS = DETAIL + ('saturation',) + tuple(f'hue_{b}' for b in BANDS)
RANGE = (-100.0, 100.0)

MAX_POINTS = 16                 # per curve
MIN_GAP = 0.004                 # between two curve points, one 8-bit level
_IDENTITY = [[0.0, 0.0], [1.0, 1.0]]

_SIGMAS = {'fine': 1.5, 'medium': 4.0, 'large': 11.0}     # upper edge of each layer, real pixels
_MAX_GAIN = 4.0                 # of a detail layer at 100
_STAR_LENGTH = 15.0             # a bright peak shorter than this in every direction is a star
_STAR_MARGIN = 0.02             # how far above its surroundings a peak still counts as detail
_NOISE_SHARE = 2.0              # local energy below this many noise variances is taken for noise
_NOISE_WINDOW = 2.0             # over a window this many times the layer's own scale
_GRAIN_TILE = 12                # the noise is measured place by place, in squares of this many pixels
_GRAIN_SHARE = 0.6              # most of its growth a coarser layer takes part in, relative to the fine one
_MIN_BLUR = 0.3                 # a narrower blur does nothing: too fine for a reduced copy
_MAX_MISFIT = 0.03              # a stretch that differs from place to place (CLAHE) is no curve
_CHROMA_GATE = (2.0, 5.0)       # colour is lifted between these many sigmas of the sky's colour noise


_BAND_ROWS = 64


def _threads() -> int:
    return max(1, min(6, os.cpu_count() or 1))


def _by_rows(fn: Callable, *planes) -> np.ndarray:
    """``fn(*planes)`` worked out on bands of rows, several at a time. ``fn`` treats every pixel
    by itself, so the numbers are the same; the pieces fit in the cache, where numpy's
    temporaries for a whole picture cost more than the arithmetic."""
    n = planes[0].shape[0]
    if n <= _BAND_ROWS:
        return fn(*planes)

    def band(r: int) -> np.ndarray:
        return fn(*(p[r:r + _BAND_ROWS] for p in planes))
    with concurrent.futures.ThreadPoolExecutor(max_workers=_threads()) as pool:
        return np.concatenate(list(pool.map(band, range(0, n, _BAND_ROWS))))


# ── settings ──────────────────────────────────────────────────────────


def _clean_points(points) -> Optional[List[List[float]]]:
    """A curve's points sorted, inside [0, 1] and apart from each other, or None for the straight
    line (and for anything that is not a curve)."""
    try:
        pts = sorted((min(1.0, max(0.0, float(x))), min(1.0, max(0.0, float(y)))) for x, y in points)
    except (TypeError, ValueError):
        return None
    if any(not np.isfinite(v) for p in pts for v in p):
        return None
    out: List[List[float]] = []
    for x, y in pts[:MAX_POINTS]:
        if not out or x - out[-1][0] >= MIN_GAP:
            out.append([round(x, 4), round(y, 4)])
    if len(out) < 2 or all(abs(x - y) < 5e-4 for x, y in out) and out[0][0] == 0.0 and out[-1][0] == 1.0:
        return None
    return out


def clean(state: Optional[dict]) -> Optional[dict]:
    """``state`` with only what is known and changes something, every number inside its range, or
    None when that leaves nothing: two states that look the same compare equal. ``protect`` is
    kept (as False) only beside a setting it acts on."""
    if not isinstance(state, dict):
        return None
    out: dict = {}
    for k in SLIDERS:
        try:
            v = float(state.get(k) or 0.0)
        except (TypeError, ValueError):
            continue
        v = round(min(RANGE[1], max(RANGE[0], v)), 1) if np.isfinite(v) else 0.0
        if v:
            out[k] = v
    if out and state.get('protect') is False:
        out['protect'] = False
    given = state.get('curves')
    curves = {}
    for c in CURVES:
        pts = _clean_points(given[c]) if isinstance(given, dict) and given.get(c) else None
        if pts:
            curves[c] = pts
    if curves:
        out['curves'] = curves
    return out or None


# ── curves ────────────────────────────────────────────────────────────


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Slopes at the points of a monotone cubic (Fritsch-Carlson, weighted harmonic mean): between
    two points the curve never leaves the range of their two values."""
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    if len(d) == 1:
        return np.array([d[0], d[0]])
    m = np.zeros_like(x)
    same = d[:-1] * d[1:] > 0
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    m[1:-1][same] = ((w1 + w2)[same]
                     / (w1[same] / d[:-1][same] + w2[same] / d[1:][same]))

    def end(h0, h1, d0, d1):
        s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if s * d0 <= 0:
            return 0.0
        return 3 * d0 if d0 * d1 <= 0 and abs(s) > 3 * abs(d0) else s
    m[0], m[-1] = end(h[0], h[1], d[0], d[1]), end(h[-1], h[-2], d[-1], d[-2])
    return m


def curve_values(points, x) -> np.ndarray:
    """The curve through ``points`` at ``x``; level beyond the first and last point."""
    pts = np.asarray(points if points is not None else _IDENTITY, np.float64)
    px, py = pts[:, 0], pts[:, 1]
    m = _pchip_slopes(px, py)
    q = np.clip(np.asarray(x, np.float64), px[0], px[-1])
    i = np.clip(np.searchsorted(px, q, side='right') - 1, 0, len(px) - 2)
    h = px[i + 1] - px[i]
    t = (q - px[i]) / h
    return np.clip((1 + 2 * t) * (1 - t) ** 2 * py[i] + t * (1 - t) ** 2 * h * m[i]
                   + t * t * (3 - 2 * t) * py[i + 1] + t * t * (t - 1) * h * m[i + 1], 0.0, 1.0)


_LUT_N = 4096


def _through_curve(plane: np.ndarray, points) -> np.ndarray:
    """``plane`` through the curve: a table with straight lines between its 4097 entries, so a
    smooth ramp stays smooth (a rounded index would step a 16-bit file)."""
    lut = curve_values(points, np.linspace(0.0, 1.0, _LUT_N + 1)).astype(np.float32)
    p = np.clip(plane, 0.0, 1.0) * np.float32(_LUT_N)
    i = np.minimum(p.astype(np.int32), _LUT_N - 1)
    p -= i
    lo = lut[i]
    return lo + p * (lut[i + 1] - lo)


# ── detail ────────────────────────────────────────────────────────────


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _openings(lum: np.ndarray, length: float) -> np.ndarray:
    """``lum`` with every bright peak that is short in all directions taken off.

    The highest of four openings along lines (across, down and both diagonals): a star is
    shorter than the line whichever way it lies, a filament or a spiral arm fits it along its
    own length and stays. An opening with a square took thin filaments out with the stars
    (their gain in the detail layers fell from 2.1x to 1.1x)."""
    from scipy import ndimage
    n = max(3, int(round(length)) | 1)
    diagonal = np.eye(max(3, int(round(n / 2 ** 0.5)) | 1), dtype=bool)
    lines = ({'size': (1, n)}, {'size': (n, 1)}, {'footprint': diagonal}, {'footprint': diagonal[::-1]})
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, _threads())) as pool:
        opened = list(pool.map(lambda kw: ndimage.grey_opening(lum, **kw), lines))
    return _by_rows(lambda a, b, c, d: np.maximum(np.maximum(a, b), np.maximum(c, d)), *opened)


def _tile_samples(plane: np.ndarray, tile: int, step: int) -> np.ndarray:
    """Every ``step``-th pixel (both ways) of the whole ``tile`` px squares: (tiles, samples)."""
    ny, nx = plane.shape[0] // tile, plane.shape[1] // tile
    v = plane[:ny * tile, :nx * tile].reshape(ny, tile, nx, tile)[:, ::step, :, ::step]
    return v.transpose(0, 2, 1, 3).reshape(ny * nx, -1)


def _scatter(samples: np.ndarray) -> tuple:
    """Median and median absolute deviation of each row."""
    med = np.median(samples, axis=1)
    return med, np.median(np.abs(samples - med[:, None]), axis=1)


class _QuietTiles:
    """Where to measure noise: the darkest quarter of the picture's tiles, which on a frame a
    nebula fills hold the least of it. Tiles without any scatter (no data) are left out.
    ``strip``: the picture is such tiles already, one under the other."""

    def __init__(self, lum: np.ndarray, tile: int = 48, strip: bool = False):
        self.tile = lum.shape[1] if strip else min(tile, max(8, min(lum.shape) // 6))
        self.keep = np.arange(lum.shape[0] // self.tile if strip else 0)
        if not strip and min(lum.shape) >= self.tile:
            med, mad = _scatter(_tile_samples(lum, self.tile, 3))
            seen = np.flatnonzero(mad > 0)
            self.keep = seen[np.argsort(med[seen], kind='stable')[:max(8, seen.size // 4)]]

    def sigma(self, layer: np.ndarray) -> float:
        """Robust noise of ``layer`` there: the lower third of the tiles' own scatter, so the
        tiles a star or a cloud edge crosses do not count."""
        if not self.keep.size:
            return 0.0
        _med, mad = _scatter(_tile_samples(layer, self.tile, 2)[self.keep])
        return 1.4826 * float(np.percentile(mad, 33))


def _grain(plane: np.ndarray) -> np.ndarray:
    """What ``plane`` holds at the scale of single pixels (unit response to white noise)."""
    from scipy import ndimage
    k = np.array([1.0, -2.0, 1.0]) / 6 ** 0.5
    return ndimage.correlate1d(ndimage.correlate1d(plane, k, axis=0), k, axis=1)


class _Noise:
    """The noise of the detail layers of a linear picture: ``sky``, one number a layer, and
    ``rise``, how many times the sky's it is from place to place.

    The sky's noise alone does not do: photon noise grows with the light, and a denoiser that
    cleaned the sky left the bright parts of M31 with 3 to 28 times as much, which *Fine* then
    turned into black speckle. The place itself tells its noise at the scale of single pixels
    (``_grain``): noise is there and in the detail layers alike, in one ratio all over the
    picture, while what came through a telescope is spread over several pixels and is not. The
    scatter in small squares is a robust one, so stars do not count."""

    def __init__(self, source: np.ndarray, per_px: float = 1.0):
        from src.background import _gaussian_blur
        tiles, finer, fine = _QuietTiles(source), source, None
        self.sky: List[float] = []
        self.share = [0.0] * len(DETAIL)           # how much of ``rise`` each layer takes part in
        self.rise: Optional[np.ndarray] = None
        for name in DETAIL:
            sigma = _SIGMAS[name] / per_px
            if sigma < _MIN_BLUR:
                self.sky.append(0.0)
                continue
            coarser = _gaussian_blur(source, sigma)
            layer = _by_rows(np.subtract, finer, coarser)
            fine = layer if fine is None else fine
            self.sky.append(tiles.sigma(layer))
            finer = coarser
        grain = _grain(source)
        quiet = tiles.sigma(grain)
        if quiet <= 0 or self.sky[0] <= 0 or min(source.shape) < 2 * _GRAIN_TILE:
            return
        ny, nx = source.shape[0] // _GRAIN_TILE, source.shape[1] // _GRAIN_TILE
        self.rise = (1.4826 / quiet * _scatter(_tile_samples(grain, _GRAIN_TILE, 1))[1]
                     ).reshape(ny, nx).astype(np.float32)
        # fine noise per unit of grain, where the grain is well above the sky's: that is where it
        # is used, and a denoiser leaves another kind of noise in the sky. Detail only adds to it
        ratio, side = self.sky[0] / quiet, 2 * _GRAIN_TILE
        g, f = (_scatter(_tile_samples(a, side, 2))[1] for a in (grain, fine))
        noisy = 1.4826 * g > 1.5 * quiet
        if noisy.sum() >= 8:
            ratio = min(ratio, float(np.percentile(f[noisy] / g[noisy], 33)))
        self.share = [min(1.0, ratio * quiet / v * (1.0 if i == 0 else _GRAIN_SHARE)) if v else 0.0
                      for i, v in enumerate(self.sky)]

    def rise_at(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """``rise`` at the pixels of these rows and columns, straight lines between the squares."""
        if self.rise is None:
            return np.zeros((len(rows), len(cols)), np.float32)

        def between(at, n):
            q = np.clip((at + 0.5) / _GRAIN_TILE - 0.5, 0.0, n - 1.0)
            i = np.minimum(q.astype(np.intp), max(0, n - 2))
            return i, np.minimum(i + 1, n - 1), (q - i).astype(np.float32)
        c0, c1, fc = between(cols, self.rise.shape[1])

        def band(at):
            r0, r1, fr = between(at, self.rise.shape[0])
            line = self.rise[r0] * (1 - fr)[:, None] + self.rise[r1] * fr[:, None]
            return line[:, c0] * (1 - fc) + line[:, c1] * fc
        return _by_rows(band, rows)


class _Stretch:
    """The stretch as a rising curve, display luminance against linear luminance, read off the
    pixels, so it holds for every stretch.

    It gives the noise of the display at every brightness: the linear image's, times the slope
    there. Measured on the display itself that noise is wrong at both ends. The sky sits so
    close to black that much of its noise is clipped away (M101: level 0.017, noise 0.018; read
    1.7x too low), and in the highlights the stretch squeezes noise and structure alike (slope
    0.06 of the sky's on the Trifid), so the sky's noise would hide real detail."""

    LEVELS = 256

    def __init__(self, linear: Optional[np.ndarray], shown: np.ndarray):
        self.slope = np.ones(self.LEVELS + 1, np.float32)      # linear None: the display is all there is
        self.x = self.y = None
        self.misfit = 1.0
        if linear is None:
            return
        step = max(1, int((shown.size / 300_000) ** 0.5))
        x, y = linear[::step, ::step].ravel(), shown[::step, ::step].ravel()
        order = np.argsort(x, kind='stable')
        x, y, n = x[order], y[order], x.size
        # as many pixels in each step for the sky, ever fewer towards the brightest, where a
        # galaxy's core is a few hundred of them
        cuts = np.unique(np.concatenate([np.linspace(0, n, 200), n - np.geomspace(1, max(2, n / 2), 120),
                                         [0, n]]).astype(int))
        xs = np.array([np.median(x[i:j]) for i, j in zip(cuts[:-1], cuts[1:])], np.float64)
        ys = np.array([np.median(y[i:j]) for i, j in zip(cuts[:-1], cuts[1:])], np.float64)
        ys = np.maximum.accumulate(ys)
        apart = np.concatenate([[True], np.diff(xs) > 0])
        xs, ys = xs[apart], ys[apart]
        if xs.size < 4:
            return
        self.x, self.y = xs, ys
        self.misfit = float(np.percentile(np.abs(np.interp(x[::4], xs, ys) - y[::4]), 90))
        rising = np.concatenate([[True], np.diff(ys) > 1e-6])
        xs, ys = xs[rising], ys[rising]
        if xs.size < 4:
            return
        level = np.linspace(0.0, 1.0, self.LEVELS + 1)
        wide = 0.02                          # a slope over 5 levels: steadier than from neighbours
        rise = np.interp(level + wide, ys, xs) - np.interp(level - wide, ys, xs)
        run = np.minimum(level + wide, ys[-1]) - np.maximum(level - wide, ys[0])
        good = (rise > 0) & (run > wide / 2)
        if good.any():
            self.slope = np.interp(level, level[good], run[good] / rise[good]).astype(np.float32)

    @property
    def sky_slope(self) -> float:
        return float(self.slope[:self.LEVELS // 8].max())

    def slope_at(self, shown: np.ndarray) -> np.ndarray:
        """The slope at every pixel of a display luminance."""
        return self.slope[np.rint(np.clip(shown, 0.0, 1.0) * self.LEVELS).astype(np.intp)]

    def of(self, linear: np.ndarray) -> np.ndarray:
        """``linear`` as the stretch shows it."""
        return _by_rows(lambda v: np.interp(v, self.x, self.y).astype(np.float32), linear)


class FullPicture:
    """The full-size linear luminance behind a reduced copy, for the copy's detail layers.

    The live preview shows every n-th pixel. Taken from those pixels alone the layers are
    wrong: a pixel's own noise stands where the full picture has the average of many, so the
    noise gate closes too far, and a star is a single pixel (Veil Nebula: *Large* showed half
    of what saving then did). So the full picture goes through the stretch's own curve, is
    blurred at its own size, and only then sampled. Kept by the caller for one picture: the
    openings and the noise do not depend on the stretch (an opening takes the smallest and
    largest of its neighbours, which a rising curve does not change). Each is worked out when
    first asked for, by one thread, for which another that wants it waits."""

    def __init__(self, linear: np.ndarray):
        self._linear, self._kept, self._lock = linear, {}, threading.RLock()

    def _once(self, name: str, make: Callable):
        with self._lock:
            if name not in self._kept:
                self._kept[name] = make()
            return self._kept[name]

    @property
    def lum(self) -> np.ndarray:
        from src.debayer import luminance
        return self._once('lum', lambda: luminance(self._linear))

    @property
    def opened(self) -> np.ndarray:
        return self._once('opened', lambda: _openings(self.lum, _STAR_LENGTH))

    @property
    def noise(self) -> _Noise:
        return self._once('noise', lambda: _Noise(self.lum))


class Whole:
    """What a cut-out of the full-size display image ``img`` must know about the rest of it to
    come out the same: the noise, the stretch's curve, and some of the quietest sky (for the
    noise of its colour). Independent of the finishing, so kept while that is edited."""

    TILES = 48

    def __init__(self, img: np.ndarray, full: FullPicture):
        from src.debayer import luminance
        lum = luminance(img)
        self.noise = full.noise
        self.stretch = _Stretch(full.lum, lum)
        quiet = _QuietTiles(lum)
        t, across = quiet.tile, img.shape[1] // quiet.tile
        some = quiet.keep[np.linspace(0, len(quiet.keep) - 1, min(self.TILES, len(quiet.keep))).astype(int)] \
            if len(quiet.keep) else []
        cut = [img[k // across * t:(k // across + 1) * t, k % across * t:(k % across + 1) * t] for k in some]
        self.sky = np.concatenate(cut) if cut else None              # one under the other


class _Layers:
    """The picture's detail layers at one stretch: ``planes`` holds the source and its three
    blurs, each layer being the difference of two neighbours."""

    def __init__(self, shown: np.ndarray, linear: Optional[np.ndarray], per_px: float, protect: bool,
                 full: Optional[FullPicture] = None, step: int = 1, whole: Optional[Whole] = None,
                 corner: tuple = (0, 0)):
        from src.background import _gaussian_blur
        stretch = (whole.stretch if whole is not None
                   else _Stretch(linear, shown) if protect or full is not None else None)
        if full is not None and (stretch.x is None or stretch.misfit > _MAX_MISFIT):
            full = None
        src, scale = (shown, per_px) if full is None else (stretch.of(full.lum), 1.0)

        def sampled(a):                   # a copy: a view would keep the full-size plane alive
            return a if full is None else np.ascontiguousarray(a[::step, ::step])
        self.noise, self.slope, self.rise = None, None, None
        if protect:
            known = whole or full
            self.noise = (known.noise if known is not None
                          else _Noise(shown if linear is None else linear, scale))
            # a peak this little above its surroundings still counts as detail
            margin = min(0.1, max(_STAR_MARGIN, 4.0 * self.noise.sky[0] * stretch.sky_slope))
            opened = (_openings(shown, _STAR_LENGTH / scale) if full is None
                      else stretch.of(full.opened))
            self.slope = stretch.slope_at(sampled(_gaussian_blur(src, 2.0)))
            src = _by_rows(lambda a, b: np.minimum(a, b + np.float32(margin)), src,
                           _gaussian_blur(opened, 1.0))
            n = 1 if full is None else step
            self.rise = self.noise.rise_at(*(at + n * np.arange(size) for at, size in zip(corner, shown.shape)))
        self.planes = [sampled(src)]
        for name in DETAIL:
            sigma = _SIGMAS[name] / scale
            self.planes.append(None if sigma < _MIN_BLUR else sampled(_gaussian_blur(src, sigma)))


def _layer_gain(value: float) -> float:
    """Slider -> gain added to a layer: fine steps low down, ``_MAX_GAIN`` at 100; -100 takes
    the layer out."""
    v = value / 100.0
    return _MAX_GAIN * v ** 1.7 if v > 0 else v


def _with_detail(shown: np.ndarray, state: dict, per_px: float, layers: _Layers) -> np.ndarray:
    """The display luminance ``shown`` with its detail layers lifted or smoothed. ``per_px``:
    real pixels per pixel."""
    from src.background import _gaussian_blur
    out, finer = shown, layers.planes[0]
    for i, name in enumerate(DETAIL):
        coarser, g = layers.planes[i + 1], np.float32(_layer_gain(state.get(name, 0.0)))
        if coarser is None:
            continue
        if g > 0 and layers.noise is not None:
            sky = np.float32(_NOISE_SHARE ** 0.5 * layers.noise.sky[i])
            share = np.float32(layers.noise.share[i])
            energy = _gaussian_blur(_by_rows(lambda a, b: (a - b) ** 2, finer, coarser),
                                    max(1.5, _NOISE_WINDOW * _SIGMAS[name] / per_px))
            out = _by_rows(lambda o, a, b, e, s, r: o + g * (a - b) * np.maximum(
                0.0, 1.0 - (sky * s * np.maximum(1.0, share * r)) ** 2 / np.maximum(e, 1e-12)),
                out, finer, coarser, energy, layers.slope, layers.rise)
        elif g:
            out = _by_rows(lambda o, a, b: o + g * (a - b), out, finer, coarser)
        finer = coarser
    return np.clip(out, 0.0, 1.0)


# ── colour ────────────────────────────────────────────────────────────


def _colour_gain(value: float) -> float:
    """Slider -> factor on the colour: 0 at -100, 1 at 0, 1.75 at 50, 3 at 100."""
    v = value / 100.0
    return 1.0 + (v + v * v if v > 0 else v)


def _smooth_colour(rgb: np.ndarray, per_px: float) -> tuple:
    """Brightness, colour (what differs from grey of the same brightness) and the colour with
    its pixel noise smoothed off."""
    from src.background import _gaussian_blur
    from src.debayer import luminance
    lum = luminance(rgb)
    chroma = _by_rows(lambda c, y: c - y[..., None], rgb, lum)
    s = max(0.5, 1.5 / per_px)
    return lum, chroma, np.stack([_gaussian_blur(chroma[..., c], s) for c in range(3)], axis=-1)


def _colour_noise(quiet: _QuietTiles, smooth: np.ndarray) -> float:
    return float(np.mean([quiet.sigma(smooth[..., c]) for c in range(3)])) * 3 ** 0.5


def _with_colour(rgb: np.ndarray, state: dict, per_px: float, protect: bool,
                 sky: Optional[np.ndarray] = None) -> np.ndarray:
    """``rgb`` with its colour scaled, for all hues and hue by hue. Brightness stays, and a
    pixel stops at the edge of what can be shown, so its hue stays too. ``sky``: measure the
    colour noise there instead (``Whole``)."""
    lum, chroma, smooth = _smooth_colour(rgb, per_px)
    overall = np.float32(_colour_gain(state.get('saturation', 0.0)))
    hues = [state.get(f'hue_{b}', 0.0) for b in BANDS]
    by_hue = [_colour_gain(v) for v in hues]
    unit = 0.0
    if protect:
        unit = (_colour_noise(_QuietTiles(lum), smooth) if sky is None
                else _colour_noise(_QuietTiles(sky[..., 0], strip=True), _smooth_colour(sky, per_px)[2]))

    def scaled(y, c, sm):
        gain = np.full(y.shape, overall, np.float32)
        if any(hues):
            # the hue of the smoothed colour: a single pixel's is mostly noise in faint light
            a = sm[..., 0] - 0.5 * (sm[..., 1] + sm[..., 2])
            b = np.float32(0.75 ** 0.5) * (sm[..., 1] - sm[..., 2])
            hue = np.degrees(np.arctan2(b, a)) % 360.0
            gain *= np.interp(hue, np.arange(7) * 60.0, by_hue + by_hue[:1]).astype(np.float32)
        if unit > 1e-5:
            size = np.sqrt((sm ** 2).sum(axis=-1)) / np.float32(unit)
            w = _smooth((size - _CHROMA_GATE[0]) / (_CHROMA_GATE[1] - _CHROMA_GATE[0]))
            gain = np.where(gain > 1.0, 1.0 + (gain - 1.0) * w, gain)
        top, low = c.max(axis=-1), c.min(axis=-1)
        room = np.minimum((1.0 - y) / np.maximum(top, 1e-6), y / np.maximum(-low, 1e-6))
        gain = np.minimum(gain, np.maximum(room, 1.0))
        return np.clip(y[..., None] + c * gain[..., None], 0.0, 1.0).astype(np.float32)
    return _by_rows(scaled, lum, chroma, smooth)


# ── the chain ─────────────────────────────────────────────────────────

HIST_BINS = 128


def curve_histogram(rgb: np.ndarray, lum: np.ndarray) -> np.ndarray:
    """What the curves act on: counts of brightness, red, green and blue in ``HIST_BINS`` equal
    steps of [0, 1], each as a square root of the count scaled so its tallest bar is 1 (clipped
    black and white left out of the scale)."""
    out = np.zeros((4, HIST_BINS))
    for i, plane in enumerate((lum, rgb[..., 0], rgb[..., 1], rgb[..., 2])):
        step = max(1, int((plane.size / 100_000) ** 0.5))
        n = np.sqrt(np.histogram(plane[::step, ::step], bins=HIST_BINS, range=(0.0, 1.0))[0])
        out[i] = np.minimum(n / max(1.0, n[1:-1].max()), 1.0)
    return out


def _through_curves(img: np.ndarray, lum: np.ndarray, new: np.ndarray, curves: dict) -> np.ndarray:
    """``img`` (of brightness ``lum``) given the brightness ``new``, then the curves."""
    from src.io_fits import _apply_display_luminance
    if 'lum' in curves:
        new = _by_rows(lambda v: _through_curve(v, curves['lum']), new)
    if new is not lum:                       # once for both, from the untouched colours
        img = _by_rows(_apply_display_luminance, img, new)
    if any(c in curves for c in CURVES[1:]):
        img = _by_rows(lambda v: np.stack(
            [_through_curve(v[..., i], curves[c]) if c in curves else v[..., i]
             for i, c in enumerate(CURVES[1:])], axis=-1), img)
    return img


def apply_finish(img: np.ndarray, state: Optional[dict], linear: Optional[np.ndarray] = None,
                 pixel_scale: float = 1.0, info: Optional[dict] = None, memo: Optional[dict] = None,
                 full: Optional[FullPicture] = None, step: int = 1, whole: Optional[Whole] = None,
                 corner: tuple = (0, 0)) -> np.ndarray:
    """The display image ``img`` (HWC float in [0, 1]) with the finishing ``state``; ``img``
    itself when that changes nothing.

    ``linear``: the image ``img`` was stretched from, for its noise (``_Stretch``).
    ``pixel_scale``: the area of ``img`` relative to the full picture (a reduced copy), so the
    detail scales stay the same size in the picture. For the live preview: ``info`` gets
    ``curve_hist`` (``curve_histogram`` of what the curves act on), ``memo`` is a dict kept for
    one ``img``, so a curve can be dragged without working the detail out again, and ``full``
    the picture of which ``img`` shows every ``step``-th pixel; ``whole`` when ``img`` is a
    cut-out of the full-size one, whose first pixel is ``corner`` (``finish_part``)."""
    from src.debayer import luminance
    state = clean(state)
    if state is None and info is None:
        return img
    lum = luminance(img)
    if state is None:
        info['curve_hist'] = curve_histogram(img, lum)
        return img
    per_px = 1.0 / max(float(pixel_scale), 1e-6) ** 0.5
    protect = state.get('protect', True)
    curves = state.get('curves', {})
    new = lum
    if any(state.get(k) for k in DETAIL):
        memo = {} if memo is None else memo          # each entry is replaced whole: threads share it
        key = tuple(state.get(k, 0.0) for k in DETAIL) + (protect,)
        done = memo.get('detail')
        if done is None or done[0] != key:
            layers = memo.get('layers')
            if layers is None or layers[0] is not protect:
                lin = None if linear is None or linear.shape[:2] != lum.shape else luminance(linear)
                layers = memo['layers'] = (protect, _Layers(lum, lin, per_px, protect, full, step, whole, corner))
            done = memo['detail'] = (key, _with_detail(lum, state, per_px, layers[1]))
        new = done[1]
    if info is not None:
        info['curve_hist'] = curve_histogram(_through_curves(img, lum, new, {}), new)
    out = _through_curves(img, lum, new, curves)
    if state.get('saturation') or any(state.get(f'hue_{b}') for b in BANDS):
        sky = None
        if whole is not None and whole.sky is not None:
            level = luminance(whole.sky)
            sky = _through_curves(whole.sky, level, level, curves)
        out = _with_colour(out, state, per_px, protect, sky)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def finish_part(img: np.ndarray, state: Optional[dict], whole: Whole, box,
                memo: Optional[dict] = None) -> np.ndarray:
    """``apply_finish`` of the full-size display image ``img``, worked out only inside ``box``
    (x0, y0, x1, y1). ``memo``: a dict kept for one ``img``."""
    x0, y0, x1, y1 = box
    state = clean(state) or {}
    reach = 0
    for name in DETAIL:                      # as far as the blurs of the widest layer used look
        if state.get(name):
            reach = int(3 * _SIGMAS[name] * (1 + _NOISE_WINDOW)) + int(_STAR_LENGTH)
    reach = max(reach, 8)
    top, left = max(0, y0 - reach), max(0, x0 - reach)
    cut = np.ascontiguousarray(img[top:y1 + reach, left:x1 + reach])
    here = (top, left) + cut.shape
    kept = (memo or {}).get('part')
    if kept is None or kept[0] != here:
        kept = (here, {})
        if memo is not None:
            memo['part'] = kept
    return apply_finish(cut, state, whole=whole, memo=kept[1], corner=(top, left))[y0 - top:y1 - top, x0 - left:x1 - left]
