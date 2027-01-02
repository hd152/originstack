"""A stack that grows one finished stack at a time, and can give one back.

``--merge`` and ``--mosaic`` need every stack at once. A stack that keeps growing over months
cannot be rebuilt from all of them for each new one, so this keeps sums instead:

* ``match``: brings one placed stack (``mosaic.reproject``) onto the brightness scale and background
  of the stack built so far, from the stars both hold. The stacks already in are not touched, and
  the time does not grow with their number.
* ``RunningStack.seed``: the first few stacks together. With few stacks a bad pixel can only be told
  from a real one by comparing all of them, so outliers are looked for in the whole set.
* ``RunningStack.add``: one more. Each of its samples is tested against the weighted mean so far.
* ``RunningStack.remove``: takes one out again by subtraction, with the ``Entry`` that ``seed`` or
  ``add`` returned for it.

Two sets of sums are kept. The plain one is ``sum(w x)`` and ``sum(w)`` per pixel, for the
inverse-variance mean. The sharp one is the proper coadd (Zackay & Ofek 2017; ``merge.proper_merge``)
as two sums over spatial frequency, ``sum(w conj(P) M)`` and ``sum(w |P|^2)``, where P is a stack's
star shape: a soft night then does not blur a sharp one. A frequency has no place in the picture, so
that part takes stacks that cover only some of the grid by fading them to nothing at their edges and
dividing by the share of the weight that covers each pixel (``RunningStack.image``).

Outliers are left out of the plain sums. In the sharp ones, which work on whole pictures, the mean
stands in for them; those values are kept in the ``Entry``, or a subtraction would leave a trace.
"""
from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy import fft as sfft
    from scipy import ndimage as ndi
except Exception:
    sfft = ndi = None

from src import merge, mosaic
from src.photometry_core import aperture_photometry_batch
from src.proper_coadd import _STAMP_R, fit_psf, moffat_params, psf_fwhm, select_psf_stars

_log = logging.getLogger("originstack")

FWHM = 2.3548                  # of a Gaussian, in sigmas

# ---- matching
STAR_SNR = 10.0                # peak of a star used for matching, in noise sigmas
STAR_RADIUS = 10, 20           # px: circle a star is measured in, at least and at most
RADIUS_FWHM = 2.0              # and in between, this many times the widest stars' width
MATCH_BLUR = 1.5               # px: least extra blur (sigma) for measuring those stars
WIDTH_STARS = 40               # brightest of them that the star width is measured on
LINEAR = 0.5                   # share of the brightness range, above the sky, taken as unsaturated
CLEAR_STAR = 25.0              # brightness over its noise, for a star that can show a stretch
MIN_STARS, MAX_STARS = 8, 300
MAX_CANDIDATES = 1500

# ---- outliers
REJECT = 5.0                   # noise sigmas
MIN_FOR_REJECTION = 3          # stacks covering a pixel before one of them can be called an outlier
DETAIL_TOLERANCE = 8.0         # a sharp night's star can stand this many times above a soft one's, at least
DETAIL_BOX = 9                 # px, at least: where the other stacks' star is looked for around a pixel
CHUNK = 128                    # rows combined at a time, on each thread

# ---- sharpness weighting
PAD = merge._NIGHT_PSF_R[1] + 8    # px around the grid: the matched filters must not wrap round
COVERED = 0.5, 0.8             # share of the weight that covers a pixel: the plain mean below, the sharp one above

_THREADS = 4
_FORMAT = 'running stack 1'


def _each(f, items):
    with ThreadPoolExecutor(_THREADS) as pool:
        return list(pool.map(f, items))


class Placed:
    """One stack on the grid, over its own box: ``data`` (h, w, 3) float32 with 0 where ``valid`` is
    False, its top left corner ``y0, x0``.

    ``sigma``: noise per channel from pixel to pixel, for finding outliers. ``depth_sigma``: the noise
    that sets its weight; white noise that would be as strong under a star. Smoothing lowers the
    first without adding depth, so give the second where it is known. ``width``: star width
    (sigma, px of the grid), nan when unknown."""

    def __init__(self, data, valid, y0, x0, sigma=None, depth_sigma=None, width=math.nan):
        self.data, self.valid, self.y0, self.x0 = data, valid, int(y0), int(x0)
        self.sigma = mosaic._noise_sigma(data, valid) if sigma is None else np.array(sigma, float)
        self.depth_sigma = self.sigma.copy() if depth_sigma is None else np.maximum(depth_sigma, self.sigma)
        self.width = float(width)
        self._fade = None

    @property
    def fade(self) -> np.ndarray:
        """Its weight over its box: 1 inside, falling to 0 at its edges, so no edge shows in the result."""
        if self._fade is None:
            self._fade = mosaic._feather(self.valid) * self.valid
        return self._fade

    @property
    def box(self):
        return slice(self.y0, self.y0 + self.data.shape[0]), slice(self.x0, self.x0 + self.data.shape[1])


# --------------------------------------------------------------------- matching

class Match(NamedTuple):
    """How ``match`` changed a stack. ``linear`` compares its bright and faint stars, 1 when it agrees
    with the stack so far, nan when that could not be checked; ``linear_error`` is its uncertainty."""
    gain: np.ndarray               # (3,)
    plane: np.ndarray              # (3, 3): per channel a + b u + c v, added after the gain
    widths: Tuple[float, float]    # star sigma (px) of the stack so far and of this one, 0 when unknown
    linear: np.ndarray             # (3,)
    linear_error: np.ndarray       # (3,)
    stars: int                     # 0: too few, matched on whole blocks


def _width(lum, ys, xs) -> float:
    """Star width (sigma, px) from the stars at these peaks, each centred in this picture first: two
    solved stacks can be half a pixel apart. nan when it cannot be fitted."""
    r = 4
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    stamps = lum[ys[:, None, None] + yy, xs[:, None, None] + xx].astype(np.float64)
    stamps -= stamps.min((1, 2), keepdims=True)
    total = np.maximum(stamps.sum((1, 2)), 1e-30)
    stars = np.stack([ys + (stamps * yy).sum((1, 2)) / total, xs + (stamps * xx).sum((1, 2)) / total], axis=1)
    if len(stars) < MIN_STARS:
        return math.nan
    p, _ = fit_psf(lum, stars)
    return psf_fwhm(p) / FWHM if p is not None and np.all(np.isfinite(p)) else math.nan


def star_pairs(a, b, m, sigma_a, sigma_b, widest: float = 0.0):
    """(brightness in ``a``, in ``b``, star sigma of each, clear: at least ``CLEAR_STAR`` times its noise in
    both), the brightnesses (N, 3), brightest first, of the stars that stand out in both pictures over
    the mask ``m`` and are saturated in neither; None with too few.

    The two can differ in brightness scale by any factor and in star width by several times. So the
    saturated stars go before the brightest are kept (a deep stack's brightest are all saturated), and
    both pictures are blurred to one star width before measuring, in a circle that grows with it. With
    a fixed 10 px circle a DWARF mini's wide stars came out 20% too faint beside an Origin's.
    ``widest`` is the widest star sigma already in ``a``: a sharp stack mixed with a wide one has a
    narrow core on wide wings, and the circle has to hold the wings."""
    radius, largest = STAR_RADIUS
    inner = ndi.minimum_filter(m.view(np.uint8), 2 * (largest + 12) + 1, mode='constant') > 0
    if not inner.any():
        return None
    some = np.zeros_like(m)
    some[::3, ::3] = m[::3, ::3]
    if not some.any():
        return None
    la, lb = _each(lambda x: x.sum(-1), (a, b))
    peak = inner
    for lum, sigma in ((la, sigma_a), (lb, sigma_b)):
        peak &= lum > np.median(lum[some]) + STAR_SNR * float(np.sqrt(np.sum(np.square(sigma))))
    if not peak.any():
        return None
    peak &= la == ndi.maximum_filter(la, 2 * radius + 1)
    ys, xs = np.nonzero(peak)
    ok = np.ones(ys.size, bool)
    for img in (a, b):
        inside = img[some]
        sky, top = np.median(inside, axis=0), np.where(m[..., None], img, -np.inf).max(axis=(0, 1))
        highest = aperture_photometry_batch(img, xs, ys, radius, radius + 4.0, radius + 10.0)[3]
        ok &= np.all(highest < sky + LINEAR * (top - sky), axis=1)
    ys, xs = ys[ok], xs[ok]
    if ys.size < MIN_STARS:
        return None
    order = np.argsort(-la[ys, xs], kind='stable')[:MAX_CANDIDATES]
    ys, xs = ys[order], xs[order]
    width = [_width(lum, ys[:WIDTH_STARS], xs[:WIDTH_STARS]) for lum in (la, lb)]
    if not np.all(np.isfinite(width)):
        width = [0.0, 0.0]
    r = int(np.clip(round(RADIUS_FWHM * FWHM * max(widest, *width)), radius, largest))

    def soft(which):
        img, w, c = (a, width[0], which) if which < 3 else (b, width[1], which - 3)
        return ndi.gaussian_filter(img[..., c], math.sqrt(max(width) ** 2 - w ** 2 + MATCH_BLUR ** 2))
    planes = _each(soft, range(6))
    fa, fb = (aperture_photometry_batch(np.stack(planes[k:k + 3], axis=-1), xs, ys, r, r + 4.0, r + 10.0)[0]
              for k in (0, 3))
    ok = np.all(np.isfinite(fa) & np.isfinite(fb) & (fa > 0) & (fb > 0), axis=1)
    if ok.sum() < MIN_STARS:
        return None
    fa, fb = fa[ok], fb[ok]
    best = np.argsort(-fa.sum(-1), kind='stable')[:MAX_STARS]
    clear = np.logical_and(*(np.mean(f / s, axis=1) > CLEAR_STAR * math.sqrt(math.pi) * r
                             for f, s in ((fa, sigma_a), (fb, sigma_b))))
    return fa[best], fb[best], (float(width[0]), float(width[1])), clear[best]


def _linearity(ratio):
    """(the fainter half's brightness ratio over the brighter half's, its standard error) from the
    clear stars' ratios, brightest first; nan with too few."""
    half = len(ratio) // 2
    if half < MIN_STARS:
        return np.full(3, np.nan), np.zeros(3)
    halves = ratio[:half], ratio[half:]
    mid = [np.median(r, axis=0) for r in halves]
    # standard error of a median from the scatter: 1.2533 * 1.4826 * MAD / sqrt(n)
    error = np.sqrt(sum((1.858 * np.median(np.abs(r / c - 1), axis=0)) ** 2 / len(r) for r, c in zip(halves, mid)))
    return mid[1] / mid[0], error


def _add_plane(img, valid, plane) -> None:
    h, w = valid.shape
    u = (np.arange(w, dtype=np.float32) + 0.5) / w - 0.5
    v = ((np.arange(h, dtype=np.float32) + 0.5) / h - 0.5)[:, None]
    for c in range(3):
        k0, ku, kv = (np.float32(k) for k in plane[c])
        img[..., c] += k0 + ku * u + kv * v
    img[~valid] = 0.0


def match(new: Placed, base, base_valid, base_sigma, widest: float = 0.0) -> Match:
    """Put ``new`` on the brightness scale and background of ``base`` (H, W, 3), the stack so far, in
    place: a gain per channel from the stars both hold, then a plane per channel from the block
    medians of what is left. Only this one pair is compared."""
    b, m = base[new.box], base_valid[new.box] & new.valid
    base_sigma = np.asarray(base_sigma, float)
    stars = star_pairs(b, new.data, m, base_sigma, new.sigma, widest)
    linear, error, widths, n = np.full(3, np.nan), np.zeros(3), (0.0, 0.0), 0
    if stars is not None:
        fa, fb, widths, clear = stars
        n = len(fa)
        gain = np.array([1.0 / mosaic._ratio_through_origin(fa[:, c], fb[:, c]) for c in range(3)])
        linear, error = _linearity((fa / fb)[clear])
    else:                                             # too few stars: the brightness of whole blocks
        p = mosaic._Placed(new.data, new.valid, new.y0, new.x0, new.sigma, 1.0, '')
        mosaic._match([mosaic._Placed(base, base_valid, 0, 0, base_sigma, 1.0, ''), p], base_valid.shape, 0, False)
        gain = np.array(p.gain, float)
    new.data *= gain.astype(np.float32)
    new.sigma, new.depth_sigma = new.sigma * gain, new.depth_sigma * gain
    h, w = new.valid.shape
    B = mosaic._BLOCK

    def offsets(c):
        gh, gw = h // B, w // B

        def blocks(x):
            return x[:gh * B, :gw * B].reshape(gh, B, gw, B).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
        full = blocks(m).all(-1)
        by, bx = np.nonzero(full)
        if by.size < mosaic._MIN_OVERLAP_BLOCKS:
            return np.zeros(3)
        d = np.median(blocks(b[..., c] - new.data[..., c])[by, bx], axis=-1)
        return mosaic._robust_plane((bx + 0.5) * B / w - 0.5, (by + 0.5) * B / h - 0.5, d.astype(np.float64))
    plane = np.array(_each(offsets, range(3)))
    _add_plane(new.data, new.valid, plane)
    return Match(gain, plane, widths, linear, error, n)


# --------------------------------------------------------------------- outliers

def _star_height(others, ok, width: float, widest: float):
    """How far a star may take a stack from ``others`` (their mean, luminance) at each pixel: how much
    they vary around it, beyond their noise, times a tolerance. A star is there in all of them, only
    sharper in some; a satellite trail or a bad pixel is in one.

    A star's height goes with the inverse square of its width, so the tolerance does too: beside a
    DWARF mini an Origin's star stands 16 times higher, and with a fixed 8 it lost its centre. The
    box holds the widest star, or its own slope would hide how high it is."""
    box = max(DETAIL_BOX, 2 * math.ceil(FWHM * widest) + 1)
    others = ndi.gaussian_filter(np.where(ok, others, np.median(others[ok][::7]) if ok.any() else 0.0)
                                 .astype(np.float32), 1.0)
    high, low, smooth = _each(lambda f: f(), (lambda: ndi.maximum_filter(others, box),
                                              lambda: ndi.minimum_filter(others, box),
                                              lambda: ndi.gaussian_filter(others, 3.0)))
    # the noise from pixel to pixel, not the usual spread: in a crowded field most boxes hold a star
    fine = (others - smooth)[::3, ::3][ok[::3, ::3]]
    noise = 1.4826 * float(np.median(np.abs(fine - np.median(fine)))) if fine.size else 0.0
    tolerance = max(DETAIL_TOLERANCE, 2.0 * (widest / width) ** 2 if width > 0 else 0.0)
    return tolerance * np.maximum(high - low - 6.0 * noise, 0.0)


def _mean_sigma(s, widths_known: bool) -> np.ndarray:
    """The noise that sets a stack's weight in the plain mean. A star of a soft stack is spread over more
    noise, so it grows with the star width. Only ratios matter: the unit is noise times px."""
    return s.depth_sigma * (s.width if widths_known else 1.0)


def _batch(stacks: Sequence[Placed], shape, reject: float):
    """(mean (H, W, 3), per stack the samples left out as (rows, columns, channels) on the grid) of all
    the stacks together. At most two stacks are left out of a pixel, the worst first, and only where
    ``MIN_FOR_REJECTION`` are there to compare."""
    H, W = shape
    known = all(s.width > 0 for s in stacks)
    counted = [_mean_sigma(s, known) for s in stacks]
    hits: List[list] = [[] for _ in stacks]
    slack = []
    if reject > 0 and len(stacks) >= MIN_FOR_REJECTION:
        num, den = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        lum = []
        for s, sig in zip(stacks, counted):
            w = np.where(s.valid, np.float32(1.0 / np.mean(sig ** 2)), np.float32(0.0))
            x = s.data.mean(-1, dtype=np.float32) * w
            num[s.box] += x
            den[s.box] += w
            lum.append((x, w))
        widest = max((s.width for s in stacks if s.width > 0), default=0.0)
        for s, (x, w) in zip(stacks, lum):
            d = den[s.box] - w
            ok = d > 1e-3 * den[s.box]
            slack.append(_star_height((num[s.box] - x) / np.where(ok, d, 1.0), ok, s.width, widest))
        del lum, num, den
    mean = np.zeros((H, W, 3), np.float32)

    def rows(r0):
        r1 = min(H, r0 + CHUNK)
        x = np.zeros((len(stacks), r1 - r0, W, 3), np.float32)
        w, free = np.zeros_like(x), np.zeros((len(stacks), r1 - r0, W, 1), np.float32)
        for k, s in enumerate(stacks):
            a, b = max(r0, s.y0), min(r1, s.y0 + s.data.shape[0])
            if a >= b:
                continue
            src, dst, cols = slice(a - s.y0, b - s.y0), slice(a - r0, b - r0), s.box[1]
            x[k, dst, cols] = s.data[src]
            w[k, dst, cols] = s.fade[src][..., None] * (1.0 / counted[k]).astype(np.float32) ** 2
            if slack:
                free[k, dst, cols, 0] = slack[k][src]
        found = []
        for _ in range(2 if slack else 0):
            num, den = (w * x).sum(0), w.sum(0)
            spread = sum((w[k] * s.sigma.astype(np.float32)) ** 2 for k, s in enumerate(stacks))
            enough = np.count_nonzero(w, axis=0) >= MIN_FOR_REJECTION
            worst, which = np.ones_like(num), np.full(num.shape, -1)
            for k, s in enumerate(stacks):
                rest = den - w[k]
                ok = enough & (w[k] > 0) & (rest > 1e-3 * den)
                safe = np.where(ok, rest, 1.0)
                noise = s.sigma.astype(np.float32)
                others = np.maximum(spread - (w[k] * noise) ** 2, 0.0) / safe ** 2         # variance of their mean
                limit = reject * np.sqrt(noise ** 2 + others) + free[k]
                z = np.where(ok, np.abs(x[k] - (num - w[k] * x[k]) / safe) / limit, 0.0)
                which = np.where(z > worst, k, which)
                worst = np.maximum(worst, z)
            if not (which >= 0).any():
                break
            for k in range(len(stacks)):
                out = which == k
                w[k][out] = 0.0
                ys, xs, cs = np.nonzero(out)
                found.append((k, (ys + r0, xs, cs)))
        den = w.sum(0)
        mean[r0:r1] = np.where(den > 0, (w * x).sum(0) / np.maximum(den, 1e-30), 0.0)
        return found
    for found in _each(rows, range(0, H, CHUNK)):
        for k, where in found:
            hits[k].append(where)
    return mean, [tuple(np.concatenate(a) for a in zip(*h)) if h else (np.zeros(0, np.intp),) * 3 for h in hits]


# --------------------------------------------------------------------- the sums

class Entry(NamedTuple):
    """What ``RunningStack.remove`` needs to take a stack out again, beside the stack itself exactly as it
    was added (``Placed`` after ``match``). Small enough to keep with every stack's record."""
    sigma: np.ndarray              # (3,)
    depth_sigma: np.ndarray        # (3,)
    width: float
    psf: Optional[np.ndarray]      # the star shape (``proper_coadd`` parameters); None: not in the sharp sums
    hits: Tuple[np.ndarray, np.ndarray, np.ndarray]     # samples left out: rows, columns, channels on the grid
    values: np.ndarray             # what stands in for them in the sharp sums


def star_shape(s: Placed) -> Optional[np.ndarray]:
    """The shape of a stack's stars (``proper_coadd`` parameters), or None when it cannot be told.

    From its own isolated stars, not those of the mix, as ``merge.proper_merge`` takes them: beside a
    DWARF mini, whose stars are four times as wide, what looks like one star in the mix is several in
    an Origin's stack, and its 2.2 px stars were measured as 8.6 px."""
    lum = merge._lum(s.data)
    stars = select_psf_stars(lum, FWHM * s.width if s.width > 0 else 4.0)
    if len(stars):
        inside = ndi.minimum_filter(s.valid.view(np.uint8), 2 * (_STAMP_R + 2) + 1, mode='constant') > 0
        stars = stars[inside[tuple(np.rint(stars).astype(int).T)]]
    psf = merge._night_psf(lum, stars) if len(stars) >= MIN_STARS else None
    if psf is None and s.width > 0:                 # too few stars: a round one of its width
        psf = moffat_params(FWHM * s.width, FWHM * s.width)
    return psf


def _entry(s: Placed, psf, hits, values) -> Entry:
    return Entry(s.sigma.copy(), s.depth_sigma.copy(), s.width, psf, hits, np.asarray(values, np.float32))


class RunningStack:
    """The sums of a stack on a grid of ``shape`` (H, W). All stacks must have a known ``width``, or
    none: weights in the plain mean depend on it (``_mean_sigma``)."""

    def __init__(self, shape):
        if ndi is None:
            raise RuntimeError('a running stack needs scipy')
        H, W = self.shape = tuple(int(n) for n in shape)
        self.num, self.den = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 3), np.float32)
        self.count = np.zeros((H, W), np.uint16)
        self.sky = np.zeros(3)          # taken off before summing, so the sums stay small and lose no digits
        self.entries: List[Entry] = []
        self._fft_shape = tuple(sfft.next_fast_len(n + 2 * PAD, real=True) for n in (H, W))
        self.spec = self.power = None   # sum(w conj(P) M), sum(w |P|^2): (3, rows, columns)
        self.cover = None               # sum(w feather), channel mean: which share of the weight covers a pixel
        self.total = np.zeros(3)        # sum(w)

    # ---- what is in it
    @property
    def valid(self) -> np.ndarray:
        return self.count > 0

    @property
    def mean(self) -> np.ndarray:
        """The plain inverse-variance mean (H, W, 3), 0 where nothing covers the grid."""
        d = self.den
        return np.where(d > 0, self.num / np.maximum(d, np.float32(1e-30)) + self.sky.astype(np.float32), np.float32(0))

    @property
    def widest(self) -> float:
        return max((e.width for e in self.entries if e.width > 0), default=0.0)

    @property
    def sigma(self) -> np.ndarray:
        """The mean's noise per channel, from pixel to pixel, where all stacks cover it."""
        return np.sqrt(self._variance() / np.sum([1.0 / _mean_sigma(e, e.width > 0) ** 2 for e in self.entries], axis=0))

    def _variance(self) -> np.ndarray:
        """v (3,) such that ``v / den`` is the variance of the mean at a pixel. It is not 1: a weight comes
        from the noise under a star, which is several times that from pixel to pixel in a smooth stack.
        Taken as 1, the others looked so noisy that a trail of 20 sigma in the deepest stack stayed."""
        w = np.array([1.0 / _mean_sigma(e, e.width > 0) ** 2 for e in self.entries])
        return np.sum((w * [e.sigma for e in self.entries]) ** 2, axis=0) / np.sum(w, axis=0)

    # ---- putting stacks in and taking them out
    def seed(self, stacks: Sequence[Placed], reject: float = REJECT) -> List[Entry]:
        """The first stacks, together, already matched to each other. Replaces what was there."""
        self.__init__(self.shape)
        mean, hits = _batch(stacks, self.shape, reject)
        covered = np.zeros(self.shape, bool)
        for s in stacks:
            covered[s.box] |= s.valid
        self.sky = np.median(mean[covered][::7], axis=0).astype(np.float64)
        for s, h, psf in zip(stacks, hits, _each(star_shape, stacks)):
            self._sum(s, _entry(s, psf, h, mean[h]), 1)
        return list(self.entries)

    def add(self, s: Placed, reject: float = REJECT) -> Entry:
        """One more stack, already matched (``match``). A sample further from the mean of the stacks so
        far than the noise and a star's shape allow is left out."""
        if not self.entries:
            raise ValueError('seed the stack first')
        box, mean = s.box, self.mean
        there = self.valid[box] & s.valid
        hits = (np.zeros(0, np.intp),) * 3
        if reject > 0:
            base, den = mean[box], self.den[box]
            enough = (self.count[box] >= MIN_FOR_REJECTION - 1) & there
            widest = max(self.widest, s.width if s.width > 0 else 0.0)
            free = _star_height(base.mean(-1, dtype=np.float32), there, s.width, widest)
            noise, others = (np.asarray(v, np.float32) for v in (s.sigma ** 2, self._variance()))

            def rows(r0):
                q = slice(r0, r0 + CHUNK)
                limit = reject * np.sqrt(noise + others / np.maximum(den[q], 1e-30)) + free[q][..., None]
                ys, xs, cs = np.nonzero((np.abs(s.data[q] - base[q]) > limit) & enough[q][..., None] & (den[q] > 0))
                return ys + r0 + s.y0, xs + s.x0, cs
            hits = tuple(np.concatenate(a) for a in zip(*_each(rows, range(0, base.shape[0], CHUNK))))
        entry = _entry(s, star_shape(s), hits, mean[hits])
        self._sum(s, entry, 1)
        return entry

    def remove(self, s: Placed, entry: Entry) -> None:
        """Take out a stack that went in with ``entry``. ``s`` must hold the same pixels as then: keep
        what was added, not what it was made from. The samples the other stacks lost stay lost."""
        k = next((k for k, e in enumerate(self.entries) if e is entry or
                  (np.array_equal(e.depth_sigma, entry.depth_sigma) and len(e.values) == len(entry.values)
                   and np.array_equal(e.values, entry.values))), None)
        if k is None:
            raise ValueError('that stack is not in this one')
        self._sum(s, self.entries[k], -1)
        gone = self.count == 0                      # rounding must not leave a ghost where nothing is left
        self.num[gone], self.den[gone] = 0.0, 0.0
        np.maximum(self.den, 0.0, out=self.den)

    def _sum(self, s: Placed, e: Entry, sign: int) -> None:
        """Add (``sign`` 1) or subtract (-1) a stack, both sets of sums."""
        box, sky = s.box, self.sky.astype(np.float32)
        feather = s.fade
        w = (1.0 / _mean_sigma(s, e.width > 0) ** 2).astype(np.float32)
        ys, xs, cs = e.hits
        at = (ys - s.y0, xs - s.x0, cs)
        keep = np.repeat(feather[..., None], 3, axis=-1)
        keep[at] = 0.0
        x = s.data - sky

        def plain(c):
            wc = keep[..., c] * w[c]
            self.num[(*box, c)] += sign * wc * x[..., c]
            self.den[(*box, c)] += sign * wc
        _each(plain, range(3))
        self.count[box] += np.asarray(s.valid, np.uint16) if sign > 0 else np.uint16(0) - np.asarray(s.valid, np.uint16)
        if sign > 0:
            self.entries.append(e)
        else:
            self.entries = [o for o in self.entries if o is not e]
        if e.psf is None:
            return
        x[at] = e.values - sky[cs]
        self._sum_sharp(x, feather, box, e, sign)

    def _kernel_fft(self, psf):
        k = merge._night_kernel(psf)
        r = k.shape[0] // 2
        plane = np.zeros(self._fft_shape, np.float32)
        plane[:2 * r + 1, :2 * r + 1] = k
        return sfft.rfft2(np.roll(plane, (-r, -r), axis=(0, 1)), workers=_THREADS)

    def _add_power(self, e: Entry, sign: int):
        """Add a stack's part of ``power`` and ``total``; returns the transform of its star shape."""
        P = self._kernel_fft(e.psf)
        P2 = P.real ** 2 + P.imag ** 2
        w = sign / e.depth_sigma ** 2
        for c in range(3):
            self.power[c] += np.float32(w[c]) * P2
        self.total += w
        return P

    def _sum_sharp(self, x, feather, box, e: Entry, sign: int) -> None:
        if self.spec is None:
            half = (3, self._fft_shape[0], self._fft_shape[1] // 2 + 1)
            self.spec, self.power = np.zeros(half, np.complex64), np.zeros(half, np.float32)
            self.cover = np.zeros(self.shape, np.float32)
        P = self._add_power(e, sign)
        w = sign / e.depth_sigma ** 2
        plane = np.zeros(self._fft_shape, np.float32)
        here = tuple(slice(b.start + PAD, b.stop + PAD) for b in box)
        for c in range(3):
            plane[here] = x[..., c] * feather
            F = sfft.rfft2(plane, workers=_THREADS)
            F *= np.conj(P)
            F *= np.float32(w[c])
            self.spec[c] += F
        self.cover[box] += np.float32(np.mean(w)) * feather

    # ---- the result
    def sharp(self):
        """(the proper coadd (H, W, 3), how much of it to use per pixel, 0..1), or None when no stack's
        star shape is known or some stack is not in it.

        Where a stack ends, its share of the light at every frequency goes with it, so the picture is
        divided by the share of the weight that is still there: the brightness is right everywhere.
        The filter belongs to all the stacks together, though, so where little of the weight is left
        the stars no longer have the right shape, and the plain mean takes over (``COVERED``)."""
        if self.spec is None or any(e.psf is None for e in self.entries):
            return None
        H, W = self.shape
        share = self.cover / np.float32(np.mean(self.total))
        lo, hi = COVERED
        t = np.clip((share - lo) / (hi - lo), 0.0, 1.0)
        use = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        out = np.empty((H, W, 3), np.float32)
        safe = np.maximum(share, np.float32(0.5 * lo))
        for c in range(3):
            F = self.spec[c] / np.sqrt(np.maximum(self.power[c], np.float32(1e-6 * self.total[c])))
            r = sfft.irfft2(F, s=self._fft_shape, workers=_THREADS)[PAD:PAD + H, PAD:PAD + W]
            out[..., c] = r / (np.float32(math.sqrt(self.total[c])) * safe) + np.float32(self.sky[c])
        return out, use

    def image(self) -> np.ndarray:
        """The stack (H, W, 3), linear: sharpness-weighted where it can be, the plain mean elsewhere."""
        mean, best = self.mean, self.sharp()
        if best is None:
            return mean
        out, use = best
        use = use[..., None]
        return use * out + (1.0 - use) * mean

    # ---- keeping it between runs
    def save(self, path: str) -> None:
        """Write the sums to ``path`` (.fits), without any loss: rounding would build up over many stacks.
        ``power`` is left out, as ``load`` can work it out from the entries. A Celestron Origin field
        takes about 220 MB, as much as 18 of its stacks at 8 noise steps."""
        from src import fits_file as fits
        from src.utils import write_fits
        hdus = [fits.PrimaryHDU(header=fits.Header([('FORMAT', _FORMAT), ('GRIDY', self.shape[0]), ('GRIDX', self.shape[1])]))]

        def put(name, a):
            if a.size:
                h = fits.Header([('EXTNAME', name)])
                packed = a.dtype != np.float64
                hdus.append(fits.CompressedImageHDU(a, h, None) if packed else fits.ImageHDU(a, h))
        put('NUM', np.moveaxis(self.num, -1, 0))
        put('DEN', np.moveaxis(self.den, -1, 0))
        put('COUNT', self.count)
        put('SKY', self.sky)
        if self.spec is not None:
            put('SPECRE', self.spec.real)
            put('SPECIM', self.spec.imag)
            put('COVER', self.cover)
        nan = np.full(4, np.nan)
        put('ENTRIES', np.array([[*e.sigma, *e.depth_sigma, e.width, *(nan if e.psf is None else e.psf), len(e.values)]
                                 for e in self.entries], np.float64).reshape(len(self.entries), 12))
        if any(len(e.values) for e in self.entries):
            put('HITS', np.concatenate([np.array(e.hits, np.int32) for e in self.entries], axis=1))
            put('VALUES', np.concatenate([e.values for e in self.entries])[None])
        write_fits(fits.HDUList(hdus), path)

    @classmethod
    def load(cls, path: str) -> 'RunningStack':
        from src import fits_file as fits
        with fits.open(path) as f:
            if f[0].header.get('FORMAT') != _FORMAT:
                raise ValueError(f'{path} does not hold a running stack this version can read')
            r = cls((f[0].header['GRIDY'], f[0].header['GRIDX']))
            have = {h.name: h for h in f[1:]}

            def get(name, dtype):
                return np.ascontiguousarray(have[name].data, dtype=dtype)
            r.num, r.den = (np.ascontiguousarray(np.moveaxis(get(n, np.float32), 0, -1)) for n in ('NUM', 'DEN'))
            r.count, r.sky = get('COUNT', np.uint16), get('SKY', np.float64)
            hits = get('HITS', np.intp) if 'HITS' in have else np.zeros((3, 0), np.intp)
            values = get('VALUES', np.float32)[0] if 'VALUES' in have else np.zeros(0, np.float32)
            at = 0
            for row in get('ENTRIES', np.float64) if 'ENTRIES' in have else ():
                n = int(row[11])
                psf = row[7:11].copy() if np.all(np.isfinite(row[7:11])) else None
                r.entries.append(Entry(row[:3].copy(), row[3:6].copy(), float(row[6]), psf,
                                       tuple(hits[:, at:at + n]), values[at:at + n]))
                at += n
            if 'SPECRE' in have:
                r.spec = get('SPECRE', np.float32) + 1j * get('SPECIM', np.float32)
                r.cover = get('COVER', np.float32)
                r.power = np.zeros(r.spec.shape, np.float32)
                for e in r.entries:
                    if e.psf is not None:
                        r._add_power(e, 1)
        return r
