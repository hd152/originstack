"""The finished corona picture: what ``eclipse.save`` writes as the JPEG beside the linear FITS.

The corona falls about a thousandfold in brightness between the Moon's edge and the picture's
edge, and its streamers differ from their surroundings by some ten percent. Two filters bring
them out, both about the *Sun's* centre:

1. **Radial gradient filter** (``_Polar.profile``). The brightness is divided by its own radial
   profile, so that every distance from the Sun gets about the same tone.
2. **Rotational gradient filter** (after Larson and Sekanina). What differs from its
   surroundings along the circle round the Sun is a streamer, and is strengthened, at several
   widths. A comparison along the circle cannot make a ring. Averages of the surroundings, not
   the single rotated copies of the original recipe, leave no ghost beside a bright streamer.

Every layer is compared with the noise the merge expects (``EclipseResult.noise``) and only the
part above it is kept, so that the outer corona turns smooth, not grainy. What no photo shows
well (the Moon, corona burnt out in every photo, corners outside the photos) takes no part in any
average and so casts no halo.

``strength`` mixes the result with the plain logarithmic view, which is what 0 gives.

The averages are taken on a small grid; what needs every pixel is done in bands of rows on
threads, so that a picture of 30 megapixels does not need several GB.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy import ndimage

LUMA = np.array([0.25, 0.5, 0.25], np.float32)
# Widths of the layers (standard deviation, degrees around the Sun).
SCALES = (0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8)
# A layer counts where its local power is above this many times the noise's.
NOISE_POWER = 4.0
# A cell this much brighter than the corona further in and out is a prominence, star or planet.
COMPACT = 1.7
# The colour of the corona is averaged this widely, in degrees.
COLOUR_SCALE = 6.0
# Rows worked on at a time, and the extra ones a band needs around it for its local averages.
BAND_ROWS, MARGIN = 128, 8


@dataclass(frozen=True)
class Preset:
    outer: float                         # tone of the corona's faint end (0..1) ...
    inner: float                         # ... and beside the Moon, before the streamers
    contrast: float                      # display range per factor e of brightness
    gains: Tuple[float, ...]             # extra weight of the rotational layers, by SCALES[:-1]
    fine: float                          # weight of detail finer than SCALES[0]


PRESETS: Dict[str, Preset] = {
    'natural': Preset(0.12, 0.92, 0.17, (0.3, 0.5, 0.7, 0.7, 0.5, 0.2), 1.0),
    'streamers': Preset(0.24, 0.72, 0.20, (0.5, 1.2, 2.2, 2.6, 2.0, 1.0), 1.2),
    'detail': Preset(0.24, 0.72, 0.20, (3.0, 3.5, 3.0, 1.6, 0.8, 0.3), 2.5),
}
DEFAULT_PRESET, DEFAULT_STRENGTH = 'streamers', 60
# The strength at which the camera's colour has fully replaced the plain view's.
FULL_COLOUR = 0.25


def _step(x, lo: float, hi: float):
    """0 at ``lo``, 1 at ``hi``, smooth between and level beyond."""
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _brightness(img: np.ndarray) -> np.ndarray:
    return np.maximum(img, 0) @ LUMA


def _bands(rows: int) -> List[slice]:
    return [slice(r, min(r + BAND_ROWS, rows)) for r in range(0, rows, BAND_ROWS)]


def _on_threads(work: Callable, items) -> list:
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        return list(pool.map(work, items))


# ---------------------------------------------------------------------------
# The plain view
# ---------------------------------------------------------------------------

def _black_level(lum: np.ndarray, sun_at) -> float:
    """The brightness drawn as black: half that of the corona's faint end."""
    yy, xx = np.ogrid[:lum.shape[0], :lum.shape[1]]
    dist = np.hypot(yy - sun_at[0], xx - sun_at[1])
    seen = lum > 0
    far = seen & (dist > 0.9 * min(dist[seen].max(), max(lum.shape) / 2))
    return max(float(np.percentile(lum[far], 20)), 1e-6) * 0.5


def _plain(img: np.ndarray, black: float) -> Tuple[np.ndarray, np.ndarray]:
    """``(tone 0..1, colour ratios)`` of the plain logarithmic view."""
    img = np.maximum(img, 0)
    lum = img @ LUMA
    tone = np.log(np.maximum(lum, black) / black) / np.log(1 / black)
    return np.clip(tone, 0, 1), np.clip(img / np.maximum(lum, black / 2)[..., None], 0, 3)


def _to_uint8(tone: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    return np.clip(255 * tone[..., None] * ratio, 0, 255).astype(np.uint8)


def plain_rgb(res) -> np.ndarray:
    """What was measured on a logarithmic scale, uint8: no filter, the camera's own colours."""
    black = _black_level(_brightness(res.image), res.sun_at)
    return np.concatenate(_on_threads(lambda band: _to_uint8(*_plain(res.image[band], black)),
                                      _bands(len(res.image))))


# ---------------------------------------------------------------------------
# The grid round the Sun
# ---------------------------------------------------------------------------

class _Polar:
    """The corona on a grid of angle and logarithm of the distance from the Sun, whose cells are
    squares at every distance. Each cell holds sums over the pixels in it, so an average over
    any window is one division and leaves out what is masked."""

    def __init__(self, good: np.ndarray, sun_at, radius: float):
        self.good, self.sun = good, (float(sun_at[0]), float(sun_at[1]))
        self.n = int(np.clip(np.pi * radius, 720, 2880))
        self.cell = 2 * np.pi / self.n
        self.nearest = 0.9 * radius
        h, w = good.shape
        reach = np.hypot(max(self.sun[0], h - self.sun[0]), max(self.sun[1], w - self.sun[1]))
        self.rows = int(np.log((reach + 1) / self.nearest) / self.cell) + 2
        middle = self.nearest * np.exp((np.arange(self.rows) + 0.5) * self.cell)
        self.full = ((middle * self.cell) ** 2)[:, None]        # pixels in a cell that is all seen
        self.count = self.total(lambda band: None)

    def distance(self, band: slice) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(distance, dy, dx)`` from the Sun, pixels."""
        dy = np.arange(band.start, band.stop, dtype=np.float32)[:, None] - np.float32(self.sun[0])
        dx = np.arange(self.good.shape[1], dtype=np.float32)[None] - np.float32(self.sun[1])
        return np.hypot(dy, dx), dy, dx

    def place(self, band: slice) -> Tuple[np.ndarray, np.ndarray]:
        """The pixels' ``(row, column)`` on the grid, with fractions."""
        r, dy, dx = self.distance(band)
        row = np.log(np.maximum(r, self.nearest) / np.float32(self.nearest)) / np.float32(self.cell)
        return row, np.arctan2(dy, dx) / np.float32(self.cell) % self.n

    def total(self, value: Callable) -> np.ndarray:
        """Per cell, the sum of ``value(band)`` over the good pixels (None: how many)."""
        def one(band):
            use = self.good[band]
            row, col = self.place(band)
            at = row[use].astype(np.intp) * self.n + np.minimum(col[use].astype(np.intp), self.n - 1)
            v = value(band)
            return np.bincount(at, None if v is None else v[use], self.rows * self.n)
        out = np.zeros(self.rows * self.n)
        for part in _on_threads(one, _bands(len(self.good))):
            out += part
        return out.reshape(self.rows, self.n)

    def blur(self, a: np.ndarray, along: float, out: float) -> np.ndarray:
        """Gaussian mean, widths in degrees along the circle and outwards."""
        a = ndimage.gaussian_filter1d(a, np.deg2rad(along) / self.cell, axis=1, mode='wrap', truncate=3.0)
        return ndimage.gaussian_filter1d(a, np.deg2rad(out) / self.cell, axis=0, mode='constant', truncate=3.0)

    def sampler(self, band: slice) -> Callable[[np.ndarray], np.ndarray]:
        """A function that reads a cell map (``wrapped``) at the band's pixels."""
        row, col = self.place(band)
        at = np.stack([row - 0.5, col + 0.5])
        return lambda a: ndimage.map_coordinates(a, at, order=1, mode='nearest', output=np.float32)

    @staticmethod
    def wrapped(a: np.ndarray) -> np.ndarray:
        return np.concatenate([a[:, -1:], a, a[:, :1]], axis=1).astype(np.float32)

    def profile(self, total: np.ndarray) -> np.ndarray:
        """Logarithm of the radial profile per row, from the change between neighbouring rows
        where both are seen. The median brightness of each row by itself would jump where a
        bright streamer leaves the photo, and draw an arc."""
        n = self.blur(self.count, 1.5, 0.3)
        mean = self.blur(total, 1.5, 0.3) / np.maximum(n, 1e-9)
        ok = (n > 0.3 * self.full) & (mean > 0)
        log = np.log(np.where(ok, mean, 1))
        both = ok[1:] & ok[:-1]
        have = np.flatnonzero(both.sum(axis=1) > 0.05 * self.n)
        if not have.size:
            return np.zeros(self.rows)
        slope = np.array([np.median((log[i + 1] - log[i])[both[i]]) for i in have])
        slope = np.interp(np.arange(self.rows - 1), have, slope)
        slope = ndimage.gaussian_filter1d(slope, 0.012 / self.cell, mode='nearest')
        out = np.concatenate([[0], np.cumsum(slope)])
        best = int(np.argmax(ok.sum(axis=1)))
        return out - out[best] + float(np.median(log[best][ok[best]]))

    def along_profile(self, profile: np.ndarray, band: slice) -> np.ndarray:
        """The logarithmic profile at the band's pixels."""
        return np.interp(self.place(band)[0], np.arange(self.rows) + 0.5, profile).astype(np.float32)


def _significant(power: np.ndarray, var: np.ndarray, mean: Callable) -> np.ndarray:
    """0..1: how much of a layer stands above its noise, from its power (the layer squared)
    averaged by ``mean``."""
    return np.clip(1 - NOISE_POWER * var / np.maximum(mean(power), 1e-20), 0, 1)


def _quiet_quarter(samples: List[Tuple[np.ndarray, np.ndarray]]) -> float:
    """Scatter of ``(value, distance)`` samples in the quietest quarter of the rings."""
    value, ring = (np.concatenate([s[i] for s in samples]) for i in (0, 1))
    if value.size < 200:
        return 1.0
    order = np.argsort(ring)
    found = [1.4826 * float(np.median(np.abs(value[part])))
             for part in np.array_split(order, min(16, value.size // 100))]
    return float(np.clip(np.percentile(found, 25), 0.3, 3.0))


class _Corona:
    """Both filters' averages, ready to be read at any pixel."""

    def __init__(self, res, lum: np.ndarray, preset: Preset):
        self.res, self.lum, self.preset = res, lum, preset
        self.moon = tuple(float(s) + float(m) for s, m in zip(res.sun_at, res.moon_at))
        self.measured = np.isfinite(res.noise)
        good = self.measured.copy()      # clear of the Moon's edge, which would pull averages down
        for band in _bands(len(good)):
            good[band] &= self.from_moon(band) > 1.015 * res.radius + 3
        polar = self.polar = _Polar(good, res.sun_at, res.radius)
        self.empty = not polar.count.any()
        if self.empty:
            return
        self.profile = polar.profile(polar.total(lambda band: lum[band]))
        for _ in range(2):               # from here on without the slope inside a cell
            self.profile += polar.profile(polar.total(self.flat))

        count, total = polar.count, polar.total(self.flat)
        n = polar.blur(count, 0.8, 0.8)
        mean = np.where(n > 0.1 * polar.full, polar.blur(total, 0.8, 0.8) / np.maximum(n, 1e-9), 1)
        window = int(0.3 / polar.cell) | 1
        around = ndimage.median_filter(mean, size=(window, 1), mode='nearest')
        self.compact = ndimage.binary_dilation(mean > COMPACT * np.maximum(around, 1e-3), iterations=2)
        self.pixel_scale, wide_scale = self._noise_scales(polar.wrapped(np.maximum(mean, 0.05)))
        variance = polar.total(lambda band: self.flat_noise(band) ** 2) * wide_scale ** 2
        self.natural, self.rotational = (
            polar.wrapped(a) for a in self._layers(*(np.where(self.compact, 0, a) for a in (count, total, variance))))

    def from_moon(self, band: slice) -> np.ndarray:
        yy = np.arange(band.start, band.stop, dtype=np.float32)[:, None] - np.float32(self.moon[0])
        xx = np.arange(self.lum.shape[1], dtype=np.float32)[None] - np.float32(self.moon[1])
        return np.hypot(yy, xx)

    def flat(self, band: slice) -> np.ndarray:
        """Brightness over the radial profile's."""
        return self.lum[band] * np.exp(-self.polar.along_profile(self.profile, band))

    def flat_noise(self, band: slice) -> np.ndarray:
        noise = np.where(self.measured[band], self.res.noise[band], 0)
        return noise * np.exp(-self.polar.along_profile(self.profile, band))

    def _noise_scales(self, smooth: np.ndarray) -> Tuple[float, float]:
        """The noise over what the merge expects, for one pixel and for averages of 6 x 6: the
        camera's true noise is not in the files, and its own noise reduction or a JPEG makes
        it blotchy. Structure only adds to the scatter, so the quietest rings decide."""
        def one(band):
            z = (self.flat(band) - self.polar.sampler(band)(smooth)) / np.maximum(self.flat_noise(band), 1e-12)
            z[~self.polar.good[band]] = np.nan
            r = self.polar.distance(band)[0]
            out = []
            for b in (1, 6):
                h, w = z.shape[0] // b * b, z.shape[1] // b * b
                m = z[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3)) * b
                d = (m[:, 1:-1] - 0.5 * (m[:, :-2] + m[:, 2:])) / np.sqrt(1.5)
                ring = r[b // 2:h:b, b // 2:w:b][:, 1:-1]
                if b == 1:
                    d, ring = d[::7], ring[::7]
                ok = np.isfinite(d)
                out.append((d[ok], ring[ok]))
            return out
        found = _on_threads(one, _bands(len(self.lum)))
        return _quiet_quarter([f[0] for f in found]), _quiet_quarter([f[1] for f in found])

    def _layers(self, count: np.ndarray, total: np.ndarray, variance: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray]:
        """Logarithms, per cell, of the corona over its radial profile with every place averaged
        as widely as its noise asks for, and of the rotational gradient."""
        polar = self.polar

        def average(along: float, out: float):
            """``(mean, its variance, share of the window that was seen)``."""
            n = polar.blur(count, along, out)
            a, b = (max(np.deg2rad(v) / polar.cell, 0.3) for v in (along, out))
            safe = np.maximum(n, 1e-6 * polar.full)
            var = polar.blur(variance, along / np.sqrt(2), out / np.sqrt(2)) / (4 * np.pi * a * b) / safe ** 2
            return np.maximum(polar.blur(total, along, out) / safe, 0.05), var, n / polar.full

        def layer(fine, wide, along: float, out: float):
            """One average over a wider one, as far as it is above the noise."""
            diff = _step(np.minimum(fine[2], wide[2]), 0.05, 0.3) * np.log(fine[0] / wide[0])
            return diff * _significant(diff * diff, fine[1] / fine[0] ** 2,
                                       lambda p: polar.blur(p, 2 * along, 2 * out))

        round_ones = [average(s, s) for s in SCALES]
        widest = round_ones[-1]
        natural = _step(widest[2], 0.02, 0.2) * np.log(widest[0])
        rotational = np.zeros_like(natural)
        for j, gain in enumerate(self.preset.gains):
            s, wider = SCALES[j], SCALES[j + 1]
            natural += layer(round_ones[j], round_ones[j + 1], s, s)
            # the same average, and one wider along the circle only
            rotational += gain * layer(average(s, 2 * s), average(wider, 2 * s), s, 2 * s)
        return natural, rotational

    def around(self, read: Callable) -> np.ndarray:
        """The averaged corona over its radial profile, at the pixels of ``read`` (``sampler``)."""
        return np.maximum(np.exp(read(self.natural)), 0.02)

    def tones(self, band: slice, black: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(the filtered tone, the averaged corona's tone in the plain view, relative noise)``
        of a band, meant for everything off the Moon."""
        read, good = self.polar.sampler(band), self.measured[band]
        at = self.polar.along_profile(self.profile, band)
        here, base = read(self.natural), self.around(read)
        noise = self.flat_noise(band) * self.pixel_scale / base
        own = np.where(good, self.flat(band) / base - 1, 0)
        detail = _local_trust(own * own, noise ** 2, good) * np.log(np.clip(1 + own, 0.2, 20))

        top, preset = np.log(1 / black), self.preset
        fall = np.clip((at - np.log(black)) / top, 0, 1)        # the profile in the plain view
        tone = preset.outer + (preset.inner - preset.outer) * fall
        change = preset.contrast * (here + read(self.rotational) + preset.fine * detail)
        room = np.where(change > 0, 1 - tone, tone) + 1e-6      # levels off before black and white
        return np.clip(tone + room * np.tanh(change / room), 0, 1), np.clip(fall + here / top, 0, 1), noise


def _local_trust(power: np.ndarray, var: np.ndarray, good: np.ndarray) -> np.ndarray:
    """``_significant`` for pixels, over their nearest neighbours that were measured."""
    share = np.maximum(ndimage.gaussian_filter(good.astype(np.float32), 1.5), 1e-3)
    return _significant(power, var, lambda p: ndimage.gaussian_filter(p, 1.5) / share) * good


# ---------------------------------------------------------------------------
# Colour, and the picture
# ---------------------------------------------------------------------------

class _Colour:
    """Colour ratios for the screen, through the camera's matrix when the RAW file has one. The
    corona's colour changes slowly and is averaged; a pixel keeps its own where that stands out
    from the noise (a prominence, a star). The matrix would make the noise more colourful.

    The inner corona is set to white: it is sunlight scattered by electrons, which has the
    Sun's own colour, and what tint it shows comes from the air and the daylight balance."""

    def __init__(self, corona: _Corona, black: float):
        self.corona, self.res, self.polar, self.measured = corona, corona.res, corona.polar, corona.measured
        self.white = np.ones(3, np.float32)
        polar = self.polar
        sums = [np.where(corona.compact, 0, polar.total(lambda band, c=c: self.screen(band)[..., c])) for c in range(3)]
        sums = [polar.blur(s, COLOUR_SCALE, COLOUR_SCALE) for s in sums]
        inner = slice(*(int(np.log(v * corona.res.radius / polar.nearest) / polar.cell) for v in (1.1, 1.6)))
        white = np.array([np.median(s[inner][polar.count[inner] > 0]) if polar.count[inner].any() else 1 for s in sums])
        if (white > 0).all():
            self.white = np.clip(white @ LUMA / white, 0.4, 2.5).astype(np.float32)
        sums = [s * k for s, k in zip(sums, self.white)]
        n = np.maximum(sum(k * s for k, s in zip(LUMA, sums)), 1e-12)
        self.mean = [polar.wrapped(s / n) for s in sums]
        # Most of the corona has the average colour, so half of all pixels tell the colour noise.
        def one(band):
            good = polar.good[band]
            return (self.apart(band)[0] / np.maximum(corona.tones(band, black)[2], 1e-9) ** 2)[good][::5]
        bands = _bands(len(polar.good))
        found = np.concatenate(_on_threads(one, bands[::max(1, len(bands) // 16)]))
        self.unit = float(np.median(found)) / 0.5 if found.size else 1.0

    def screen(self, band: slice) -> np.ndarray:
        img = self.res.image[band]
        if self.res.matrix is not None:
            img = img @ np.asarray(self.res.matrix, np.float32).T
        return img * self.white

    def apart(self, band: slice) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(how far apart the two are, squared, each pixel's own colour, the average)``. Apart in
        light over the corona's there, whose noise is even: a ratio of two noisy numbers has outliers."""
        img, read = self.screen(band), self.polar.sampler(band)
        lum = (img @ LUMA)[..., None]
        mean = np.stack([read(m) for m in self.mean], axis=-1)
        level = np.exp(self.polar.along_profile(self.corona.profile, band)) * self.corona.around(read)
        far = np.sum((img - mean * lum) ** 2, axis=-1) / np.maximum(level, 1e-9) ** 2
        return far, np.clip(img / np.maximum(lum, 1e-9), 0, 4), mean

    def ratios(self, band: slice, noise: np.ndarray, covered: np.ndarray) -> np.ndarray:
        good = self.measured[band]
        far, own, mean = self.apart(band)
        keep = _local_trust(np.where(good, far, 0), self.unit * np.maximum(noise, 1e-9) ** 2, good)
        keep = np.where(good, keep, covered).astype(np.float32)[..., None]
        # the tone is a display value, so the ratios take the display's curve too
        return np.clip(keep * own + (1 - keep) * mean, 0, 4) ** np.float32(1 / 2.2)


def _beyond(covered: np.ndarray, radius: float) -> np.ndarray:
    """1 where a photo reaches, falling to 0 over a third of the Moon's radius beyond."""
    if covered.all():
        return np.ones(covered.shape, np.float32)
    b = max(1, int(radius / 60))
    h, w = covered.shape
    small = np.pad(covered, ((0, -h % b), (0, -w % b)), mode='edge')
    small = small.reshape(small.shape[0] // b, b, small.shape[1] // b, b).any(axis=(1, 3))
    fade = _step(ndimage.distance_transform_edt(~small) * b, radius / 3, 0).astype(np.float32)
    yy, xx = ((np.arange(n, dtype=np.float32) + 0.5) / b - 0.5 for n in (h, w))

    def one(band):
        at = np.meshgrid(yy[band], xx, indexing='ij')
        return np.where(covered[band], np.float32(1),
                        ndimage.map_coordinates(fade, at, order=1, mode='nearest', output=np.float32))
    return np.concatenate(_on_threads(one, _bands(h)))


def finished_rgb(res, preset: str = DEFAULT_PRESET, strength: float = DEFAULT_STRENGTH) -> np.ndarray:
    """The finished picture, uint8. ``strength`` 0 (the plain view) to 100."""
    amount = float(np.clip(strength / 100.0, 0, 1))
    if amount == 0 or res.noise is None:
        return plain_rgb(res)
    lum = _brightness(res.image)
    black = _black_level(lum, res.sun_at)
    corona = _Corona(res, lum, PRESETS[preset])
    if corona.empty:
        return plain_rgb(res)
    colour = _Colour(corona, black)
    early = min(1.0, amount / FULL_COLOUR)
    covered = ~np.isnan(res.noise)
    fade = _beyond(covered, res.radius)
    radius, rows = res.radius, len(lum)

    def rim_free(dist):                  # the Moon's disk clear of its edge
        return (dist > 0.80 * radius) & (dist < 0.90 * radius)
    inner = np.concatenate(_on_threads(
        lambda band: _plain(res.image[band], black)[0][rim_free(corona.from_moon(band))], _bands(rows)))
    disk = float(np.median(inner)) if inner.size else 0.0

    def one(inside: slice) -> np.ndarray:
        band = slice(max(inside.start - MARGIN, 0), min(inside.stop + MARGIN, rows))
        tone, ratio = _plain(res.image[band], black)
        new, averaged, noise = corona.tones(band, black)
        seen, dist = covered[band], corona.from_moon(band)
        # The merge's resampling leaves dark and coloured pixels in the Moon's own rim.
        rim = _step(dist, 0.90 * radius, 0.94 * radius) * early
        moon = tone + rim * (disk - tone)
        # Past the photos' edge the picture fades out from the averages beside it, not from black.
        old = np.where(seen, tone, early * averaged)
        sky = (old + amount * (new - old)) * fade[band]
        cover = np.clip(dist - radius + 0.5, 0, 1)              # as the merge draws the limb
        limb = np.clip((dist - radius - 0.5) / 2, 0, 1)[..., None]   # its first pixels hold fringes
        tone = moon + cover * (sky - moon)
        tint = limb * colour.ratios(band, noise, seen) + (1 - limb)
        ratio = ratio + (early * np.maximum(cover, rim))[..., None] * (tint - ratio)
        keep = slice(inside.start - band.start, inside.stop - band.start)
        return _to_uint8(tone[keep], ratio[keep])
    return np.concatenate(_on_threads(one, _bands(rows)))
