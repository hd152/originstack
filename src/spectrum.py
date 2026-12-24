"""Star spectra from frames taken through a grating or prism (``originstack.py spectrum``).

A smart telescope with a grating (Star Analyser and the like) in front of it draws every star as
a long thin streak. Three things set these frames apart from the usual grating-in-the-eyepiece
picture that spectroscopy programs expect:

* the grating is in front of the whole lens, so the dispersion is large and the star itself (the
  zero order, which other programs measure wavelengths from) is usually outside the frame;
* the sensor has a colour filter array, so every pixel sees one colour of the spectrum only;
* the scope is alt-az: the sky turns during the session, but the grating turns with the tube, so
  the spectrum keeps its direction on the sensor. A normal stack, aligned on the field stars,
  smears it.

So the spectrum is measured in every frame by itself and the measured curves are combined:

1. ``find_traces``: the straight streaks of a frame, brightest first.
2. ``extract``: the light along one streak, per colour, from the raw samples. Nothing is
   debayered, rotated or resampled: each pixel is a sample of (light at its distance along the
   streak) x (the streak's cross profile at its distance from the middle), and the light is the
   weighted least-squares answer (Horne 1986's optimal extraction, with a local slope).
3. ``combine``: the frames' curves are shifted along the streak onto each other (the star drifts)
   and averaged with outliers left out; a field star crossing the streak is an outlier.
4. ``calibrate_lines`` / ``calibrate_manual`` / ``calibrate_reference`` / ``calibrate_colour``:
   pixels to wavelengths.

Because blue, green and red pixels see the *same* light at one place along the streak, the ratio
of two colours there depends on the sensor's filters and not on the star. That gives the
direction of the spectrum, a rough wavelength scale from any star, and a way to carry a
calibration from one star to another with no line in common.
"""
from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_log = logging.getLogger("originstack")

BIN = 4                         # the streak search runs on 4x4 block means (whole Bayer cells)
MIN_LENGTH = 160                # px: a shorter streak is not taken for a spectrum
_KERNEL = 1.5                   # half-width (px along the streak) of the local fit on a mosaic:
                                # the least that always reaches a sample of every colour

# Where two colour filters pass the same light (nm). Measured on one public Seestar S30 Pro
# picture of Vega (483 and 581, IMX585); other sensors differ, hence the wide tolerance.
CROSS_BG, CROSS_GR = 485.0, 581.0
_CROSS_TOL = 25.0

BALMER = (('H-alpha', 656.28), ('H-beta', 486.13), ('H-gamma', 434.05), ('H-delta', 410.17),
          ('H-epsilon', 397.01))
_CORE = 4                       # the first four; H-epsilon is blended with calcium H (396.85)

# name, wavelength in air (nm), where it arises
LINES = (
    ('Ca II K', 393.37, 'star'), ('H-epsilon', 397.01, 'star'), ('H-delta', 410.17, 'star'),
    ('CH (G band)', 430.8, 'star'), ('H-gamma', 434.05, 'star'), ('He I 447', 447.15, 'star'),
    ('He II 469', 468.57, 'star'), ('H-beta', 486.13, 'star'), ('[O III]', 500.68, 'nebula'),
    ('Mg I b', 517.5, 'star'), ('He I 588', 587.56, 'star'), ('Na I D', 589.3, 'star'),
    ('H-alpha', 656.28, 'star'), ('He I 668', 667.82, 'star'),
    ('O2 (air)', 687.2, 'air'), ('H2O (air)', 718.6, 'air'), ('O2 (air) A', 760.5, 'air'),
)


class SpectrumError(RuntimeError):
    """The frames do not allow what was asked, with a message for the user."""


# --------------------------------------------------------------------- finding the streak

@dataclass
class Trace:
    """A straight streak: the line through (``x0``, ``y0``) in direction ``angle`` (degrees, from
    +x towards +y), covered between ``s_lo`` and ``s_hi`` (px along it)."""
    angle: float
    x0: float
    y0: float
    s_lo: float
    s_hi: float
    flux: float = 0.0

    @property
    def u(self) -> Tuple[float, float]:
        a = math.radians(self.angle)
        return math.cos(a), math.sin(a)

    def st(self, x, y):
        """Distance along the streak and from it."""
        ux, uy = self.u
        dx, dy = np.asarray(x) - self.x0, np.asarray(y) - self.y0
        return dx * ux + dy * uy, dy * ux - dx * uy

    def reversed(self) -> 'Trace':
        return Trace((self.angle + 180.0) % 360.0, self.x0, self.y0, -self.s_hi, -self.s_lo, self.flux)

    def distance(self, x: float, y: float) -> float:
        s, t = self.st(x, y)
        return float(math.hypot(t, max(self.s_lo - s, 0.0, s - self.s_hi)))


def _search_image(img: np.ndarray) -> np.ndarray:
    """Block means of the frame less the local sky, in units of their noise."""
    im = img.mean(axis=2) if img.ndim == 3 else img
    h, w = im.shape[0] // BIN, im.shape[1] // BIN
    im = im[:h * BIN, :w * BIN].reshape(h, BIN, w, BIN).mean(axis=(1, 3)).astype(np.float64)
    cell = 16
    ny, nx = max(h // cell, 1), max(w // cell, 1)
    ye, xe = np.linspace(0, h, ny + 1).astype(int), np.linspace(0, w, nx + 1).astype(int)
    grid = np.array([[np.median(im[ye[j]:ye[j + 1], xe[i]:xe[i + 1]]) for i in range(nx)]
                     for j in range(ny)])
    from scipy.ndimage import map_coordinates
    yc, xc = (ye[1:] + ye[:-1] - 1) / 2.0, (xe[1:] + xe[:-1] - 1) / 2.0
    gy = np.interp(np.arange(h), yc, np.arange(ny))
    gx = np.interp(np.arange(w), xc, np.arange(nx))
    sky = map_coordinates(grid, np.meshgrid(gy, gx, indexing='ij'), order=1, mode='nearest')
    d = im - sky
    sigma = 1.4826 * float(np.median(np.abs(d)))
    return d / sigma if sigma > 0 else d


def _longest_run(s: np.ndarray, max_gap: float = 6.0) -> Tuple[float, float]:
    """The longest stretch of positions with no gap over ``max_gap`` that is at least half full."""
    u = np.unique(np.round(s).astype(int))
    if u.size == 0:
        return 0.0, 0.0
    cuts = np.flatnonzero(np.diff(u) > max_gap)
    starts, ends = np.r_[0, cuts + 1], np.r_[cuts, u.size - 1]
    best = (0.0, 0.0)
    for a, b in zip(starts, ends):
        length = u[b] - u[a] + 1
        if (b - a + 1) >= 0.5 * length and length > best[1] - best[0]:
            best = (float(u[a]), float(u[b] + 1))
    return best


def find_traces(img: np.ndarray, n_max: int = 5, angle: Optional[float] = None,
                threshold: float = 3.5) -> List[Trace]:
    """The straight streaks of a frame, brightest first. ``angle``: look within 2 degrees of this
    direction only."""
    snr = _search_image(img)
    h, w = snr.shape
    ys, xs = np.nonzero(snr > threshold)
    val = snr[ys, xs]
    if val.size > 25000:                                    # a crowded field: the brightest
        keep = np.argpartition(val, -25000)[-25000:]
        ys, xs, val = ys[keep], xs[keep], val[keep]
    x, y = xs - w / 2.0, ys - h / 2.0
    weight = np.minimum(val, 15.0)                          # a bright star is not a streak
    angles = np.arange(0.0, 180.0, 0.5) if angle is None else np.arange(-2.0, 2.01, 0.25) + angle
    th = np.radians(angles)
    r_max = int(math.hypot(h, w) / 2) + 2
    alive = np.ones(val.size, bool)
    out: List[Trace] = []
    for _ in range(4 * n_max):
        if len(out) >= n_max or alive.sum() < MIN_LENGTH // BIN:
            break
        xa, ya, wa = x[alive], y[alive], weight[alive]
        best, line = 0.0, None
        for a, c, s in zip(angles, np.cos(th), np.sin(th)):
            hist = np.bincount((ya * c - xa * s + r_max + 0.5).astype(np.int64), weights=wa,
                               minlength=2 * r_max + 2)
            k = int(hist.argmax())
            if hist[k] > best:
                best, line = float(hist[k]), (math.radians(a), float(k - r_max))
        if line is None:
            break
        # Straighten the line on the points near it, over the stretch they fill.
        a, rho = line
        run = (0.0, 0.0)
        for half in (3.0, 2.5, 2.0, 2.0):
            c, s = math.cos(a), math.sin(a)
            t = y * c - x * s - rho
            along = x * c + y * s
            near = alive & (np.abs(t) <= half)
            run = _longest_run(along[near])
            fit = near & (along >= run[0]) & (along <= run[1])
            if fit.sum() < 8 or run[1] - run[0] < 8:
                break
            slope, off = np.polyfit(along[fit], t[fit], 1, w=np.sqrt(weight[fit]))
            a_new = a + math.atan(slope)
            # the same point of the line, seen from the turned axes
            mid = 0.5 * (run[0] + run[1])
            px, py = mid * c - (rho + off + slope * mid) * s, mid * s + (rho + off + slope * mid) * c
            a, rho = a_new, py * math.cos(a_new) - px * math.sin(a_new)
        c, s = math.cos(a), math.sin(a)
        t = y * c - x * s - rho
        along = x * c + y * s
        run = _longest_run(along[alive & (np.abs(t) <= 2.0)])
        on = alive & (np.abs(t) <= 4.0) & (along >= run[0] - 4) & (along <= run[1] + 4)
        if run[1] - run[0] >= MIN_LENGTH / BIN:
            flux = float(np.minimum(val[on], 1e4).sum())
            # block (i, j) covers pixels i*BIN .. i*BIN + BIN-1
            half_px = (BIN - 1) / 2.0
            x0 = (w / 2.0 - rho * s) * BIN + half_px
            y0 = (h / 2.0 + rho * c) * BIN + half_px
            out.append(Trace(math.degrees(a), x0, y0, run[0] * BIN, run[1] * BIN, flux))
        else:
            on = alive & (np.abs(t) <= 2.0)
        if not on.any():
            break
        alive &= ~on
    out.sort(key=lambda tr: -tr.flux)
    return out


# --------------------------------------------------------------------- extraction

@dataclass
class Extracted:
    """Light along one streak: ``flux[c, k]`` at ``s0 + k`` px along it, per colour (R, G, B; one
    row for a mono camera), NaN where the frame does not reach."""
    s0: int
    flux: np.ndarray
    error: np.ndarray
    fwhm: float                 # px, across the streak
    saturated: float            # fraction of the streak's length with clipped pixels
    trace: Trace = field(repr=False, default=None)      # type: ignore[assignment]


def _channel_map(pattern: str) -> np.ndarray:
    pat = (pattern or '').strip().upper()
    if len(pat) != 4 or sorted(pat) != ['B', 'G', 'G', 'R']:
        raise SpectrumError(f"unusable Bayer pattern {pattern!r}")
    return np.array([['RGB'.index(pat[0]), 'RGB'.index(pat[1])],
                     ['RGB'.index(pat[2]), 'RGB'.index(pat[3])]])


def _band_pixels(shape, tr: Trace, s_lo: float, s_hi: float, half: float):
    """(y, x) of the frame's pixels within ``half`` px of the streak and between the two ends."""
    h, w = shape
    ux, uy = tr.u
    if abs(ux) >= abs(uy):
        major = np.arange(w)
        centre = tr.y0 + (major - tr.x0) * uy / ux
        reach = int(math.ceil(half / abs(ux))) + 1
        off = np.arange(-reach, reach + 1)
        yy = np.round(centre).astype(int)[:, None] + off
        xx = np.broadcast_to(major[:, None], yy.shape)
    else:
        major = np.arange(h)
        centre = tr.x0 + (major - tr.y0) * ux / uy
        reach = int(math.ceil(half / abs(uy))) + 1
        off = np.arange(-reach, reach + 1)
        xx = np.round(centre).astype(int)[:, None] + off
        yy = np.broadcast_to(major[:, None], xx.shape)
    ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    yy, xx = yy[ok], xx[ok]
    s, t = tr.st(xx, yy)
    ok = (np.abs(t) <= half) & (s >= s_lo) & (s <= s_hi)
    return yy[ok], xx[ok], s[ok], t[ok]


def _samples(img: np.ndarray, pattern: Optional[str], tr: Trace, s_lo, s_hi, half):
    """Every raw sample near the streak: (s, t, colour, value), and the number of colours."""
    y, x, s, t = _band_pixels(img.shape[:2], tr, s_lo, s_hi, half)
    if img.ndim == 3:
        n = img.shape[2]
        return (np.tile(s, n), np.tile(t, n), np.repeat(np.arange(n), s.size),
                np.concatenate([img[y, x, c] for c in range(n)]).astype(np.float64), n)
    v = img[y, x].astype(np.float64)
    if pattern is None:
        return s, t, np.zeros(s.size, int), v, 1
    return s, t, _channel_map(pattern)[y % 2, x % 2], v, 3


def _sky(s, t, c, v, n_c: int, inner: float, window: float = 64.0):
    """The sky under each sample and its scatter per colour, from the strips on both sides: a
    median per side every ``window`` px, so field stars and neighbouring streaks drop out."""
    k = np.floor((s - s.min()) / window).astype(int)
    centres = s.min() + (np.arange(k.max() + 1) + 0.5) * window
    side = np.abs(t) >= inner
    sky = np.zeros_like(v)
    sigma = np.zeros(n_c)
    for ch in range(n_c):
        of = c == ch
        sides = []
        for sign in (-1, 1):
            sel = of & side & (np.sign(t) == sign)
            order = np.argsort(k[sel], kind='stable')
            ks, vs = k[sel][order], v[sel][order]
            edge = np.searchsorted(ks, np.arange(k.max() + 2))
            med = np.array([np.median(vs[a:b]) if b - a >= 12 else np.nan
                            for a, b in zip(edge[:-1], edge[1:])])
            if np.isfinite(med).any():
                good = np.isfinite(med)
                sides.append(np.interp(centres, centres[good], med[good]))
        if not sides:
            raise SpectrumError("no sky beside the spectrum to measure")
        sky[of] = np.interp(s[of], centres, np.mean(sides, axis=0))
        r = (v - sky)[of & side]
        sigma[ch] = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), 1e-6)
    return sky, sigma


def _fit_ridge(s, t, c, d, sigma, n_c: int, n_chunks: int = 24):
    """Where the streak's middle runs and how wide it is: polynomials ``t0(s)``, ``width(s)`` (a
    Gaussian sigma), from fits to stretches of it with one height per colour. A plain centroid
    would lean towards whichever rows hold the brighter colour."""
    from scipy.optimize import least_squares
    lo, hi = float(s.min()), float(s.max())
    chunk = max(40.0, (hi - lo) / n_chunks)
    core = np.abs(t) <= 12.0
    rows = []
    for a in np.arange(lo, hi - 0.5 * chunk, chunk):
        sel = core & (s >= a) & (s < a + chunk)
        if sel.sum() < 60:
            continue
        ts, cs, ds = t[sel], c[sel], d[sel] / sigma[c[sel]]

        def parts(p):
            g = np.exp(-0.5 * ((ts - p[0]) / p[1]) ** 2)
            den = np.bincount(cs, g * g, n_c)
            amp = np.bincount(cs, g * ds, n_c) / np.maximum(den, 1e-12)
            return g, amp, den

        def misfit(p):
            g, amp, _ = parts(p)
            return ds - amp[cs] * g

        start = min(((t0, 1.6) for t0 in np.arange(-6.0, 6.1, 1.0)),
                    key=lambda p: float((misfit(p) ** 2).sum()))
        r = least_squares(misfit, start, bounds=([-10.0, 0.5], [10.0, 8.0]), loss='soft_l1',
                          f_scale=max(3.0, 0.05 * float(np.percentile(np.abs(ds), 99))))
        _, amp, den = parts(r.x)
        snr = float(np.sqrt(np.sum(np.maximum(amp, 0) ** 2 * den)))
        if snr > 8.0 and 0.55 < r.x[1] < 7.5:
            rows.append((a + chunk / 2, r.x[0], r.x[1], min(snr, 200.0)))
    if len(rows) < 2:
        raise SpectrumError("the streak is too faint to follow")
    m = np.array(rows)
    scale = (0.5 * (lo + hi), 0.5 * (hi - lo))
    z = (m[:, 0] - scale[0]) / scale[1]

    def poly(y, deg, min_tol):
        keep = np.ones(len(y), bool)
        p = np.array([np.median(y)])
        for _ in range(4):
            deg_now = min(deg, max(int(keep.sum()) // 3 - 1, 0)) if keep.sum() < 9 else deg
            p = np.polyfit(z[keep], y[keep], deg_now, w=m[keep, 3])
            r = y - np.polyval(p, z)
            tol = max(3.5 * 1.4826 * float(np.median(np.abs(r[keep]))), min_tol)
            new = np.abs(r) <= tol
            if new.sum() < 2 or (new == keep).all():
                break
            keep = new
        return p

    p_t, p_w = poly(m[:, 1], 2, 0.3), poly(m[:, 2], 2, 0.2)
    med_w = float(np.median(m[:, 2]))
    # held flat outside the stretch that was measured
    z_lo, z_hi = float(z.min()), float(z.max())

    def ridge(at):
        q = np.clip((np.asarray(at) - scale[0]) / scale[1], z_lo, z_hi)
        q_t = (np.asarray(at) - scale[0]) / scale[1]
        return np.polyval(p_t, q_t), np.clip(np.polyval(p_w, q), 0.6 * med_w, 1.8 * med_w)
    return ridge, med_w


def _local_fit(s, c, d, prof, weight, n_c: int, s0: int, n: int, half: float):
    """Least-squares light at each whole px along the streak, per colour: around position k the
    samples are ``prof * (a + b (s - k))`` and ``a`` is wanted. ``b`` keeps a one-sided set of
    samples (every other column has red) from biasing a steep part of the spectrum."""
    k0 = np.round(s).astype(int)
    acc = np.zeros((8, n_c * n))
    for step in (-1, 0, 1):
        k = k0 + step
        u = s - k
        near = np.maximum(1.0 - np.abs(u) / half, 0.0)
        w = weight * near
        idx = k - s0
        ok = (idx >= 0) & (idx < n) & (w > 0)
        j = c[ok] * n + idx[ok]
        wp, uk = w[ok] * prof[ok], u[ok]
        pp = wp * prof[ok]
        kk = pp * near[ok]                      # for the errors: the taper is not a variance
        for m, q in enumerate((pp, pp * uk, pp * uk ** 2, wp * d[ok], wp * d[ok] * uk,
                               kk, kk * uk, kk * uk ** 2)):
            acc[m] += np.bincount(j, q, n_c * n)
    s_pp, s_pu, s_uu, s_d, s_du, k_pp, k_pu, k_uu = acc
    ridge = 0.02 * s_pp + 1e-300                # b -> 0 where the samples cannot tell
    det = s_pp * (s_uu + ridge) - s_pu ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        a = (s_d * (s_uu + ridge) - s_du * s_pu) / det
        p, q = (s_uu + ridge) / det, -s_pu / det
        var = p * p * k_pp + 2 * p * q * k_pu + q * q * k_uu
    bad = ~(det > 0) | (s_pp <= 0)
    a[bad], var[bad] = np.nan, np.nan
    return a.reshape(n_c, n), var.reshape(n_c, n)


def saturation_level(img: np.ndarray) -> Optional[float]:
    """The value clipped pixels sit at, None when the frame has none: ten or more pixels at (or
    within 0.2% of) the maximum. One bright pixel is not clipping."""
    top = float(np.nanmax(img))
    return top * 0.998 if top > 0 and int((img >= top * 0.998).sum()) >= 10 else None


def _orient(img, pattern, tr: Trace) -> Trace:
    """The streak with its blue end first (colour cameras)."""
    s, t, c, v, n_c = _samples(img, pattern, tr, tr.s_lo, tr.s_hi, 30.0)
    if n_c < 3:
        return tr
    sky, _ = _sky(s, t, c, v, n_c, 14.0)
    d = (v - sky) * (np.abs(t) <= 5.0)
    mid = [float((d * s)[c == ch].sum() / max(d[c == ch].sum(), 1e-9)) for ch in (0, 2)]
    return tr if mid[0] >= mid[1] else tr.reversed()


def extract(img: np.ndarray, pattern: Optional[str], tr: Trace, gain: float = 0.5) -> Extracted:
    """The light along ``tr`` in one frame. ``pattern``: the Bayer pattern of a 2-D mosaic, None
    for a mono frame; an (H, W, 3) image is taken as three measured colours. ``gain`` (e-/ADU)
    only sets how much the bright middle counts against the wings."""
    length = tr.s_hi - tr.s_lo
    s_lo, s_hi = tr.s_lo - 0.2 * length - 20, tr.s_hi + 0.2 * length + 20     # its faint ends
    s, t, c, v, n_c = _samples(img, pattern, tr, s_lo, s_hi, 44.0)
    if s.size < 500:
        raise SpectrumError("the spectrum is at the edge of the frame")
    sky, sigma = _sky(s, t, c, v, n_c, 18.0)
    d = v - sky
    bright = (s >= tr.s_lo) & (s <= tr.s_hi)
    ridge, width = _fit_ridge(s[bright], t[bright], c[bright], d[bright], sigma, n_c)
    if 4.5 * 2.355 * width > 24.0:
        raise SpectrumError(f"the streak is {2.355 * width:.0f} px wide; out of focus?")
    t0, wid = ridge(s)
    x = (t - t0) / wid
    near = np.abs(x) <= 5.0
    level = saturation_level(img)
    clipped = (v >= level) & near if level is not None else np.zeros(s.size, bool)
    use = near & ~clipped

    s0 = int(math.ceil(s.min())) if s.size else 0
    n = int(math.floor(s.max())) - s0 + 1
    half = _KERNEL if (pattern is not None and img.ndim == 2) else 1.0
    prof = np.exp(-0.5 * x ** 2) / (wid * math.sqrt(2 * math.pi))
    grid = np.arange(-5.0, 5.001, 0.125)
    sky_var = sigma[c] ** 2
    light = np.zeros_like(s)
    flux = var = np.empty((n_c, n))
    at = s0 + np.arange(n)
    for step in range(4):
        weight = np.where(use, 1.0 / (sky_var + np.maximum(light * prof, 0.0) / gain), 0.0)
        flux, var = _local_fit(s, c, d, prof, weight, n_c, s0, n, half)
        for ch in range(n_c):
            ok = np.isfinite(flux[ch])
            if ok.any():
                of = c == ch
                light[of] = np.interp(s[of], at[ok], flux[ch][ok])
        model = light * prof
        resid = d - model
        if step < 2:
            # the real cross profile, in units of the local width, from the bright part
            sel = use & (light > 0) & bright
            j = np.clip(np.round((x[sel] + 5.0) / 0.125).astype(int), 0, grid.size - 1)
            lw, wp = light[sel] / wid[sel], weight[sel]
            num, den = np.bincount(j, wp * lw * d[sel], grid.size), np.bincount(j, wp * lw * lw, grid.size)
            shape = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
            shape = np.maximum(np.convolve(np.pad(shape, 1, mode='edge'), (0.25, 0.5, 0.25), 'valid'), 0.0)
            area = float(shape.sum() * 0.125)
            if area > 0:
                prof = np.interp(x, grid, shape / area) / wid
        elif step == 2:
            # a field star on the streak, a hot pixel, a cosmic ray
            noise = np.sqrt(sky_var + np.maximum(model, 0.0) / gain)
            z = resid / noise
            spread = max(1.4826 * float(np.median(np.abs(z[use]))), 1.0)
            use &= ~((np.abs(z) > 6.0 * spread) & (np.abs(resid) > 0.35 * np.maximum(model, 0.0)))
    # The errors follow the scatter that is there, not the assumed gain.
    noise2 = sky_var + np.maximum(light * prof, 0.0) / gain
    chi2 = (d - light * prof) ** 2 / noise2
    k = np.clip(np.round(s).astype(int) - s0, 0, n - 1)
    box = np.ones(65)
    for ch in range(n_c):
        of = use & (c == ch)
        a, b = np.bincount(k[of], chi2[of], n), np.bincount(k[of], minlength=n)
        ratio = np.convolve(a, box, 'same') / np.maximum(np.convolve(b, box, 'same'), 1.0)
        var[ch] *= np.maximum(ratio, 0.25)
    core = bright & (np.abs(x) <= 1.0)
    hit = np.unique(np.round(s[clipped & core])).size / max(length, 1.0) if clipped.any() else 0.0
    return Extracted(s0, flux, np.sqrt(var), 2.355 * width, float(min(hit, 1.0)), tr)


# --------------------------------------------------------------------- combining frames

def total(flux: np.ndarray) -> np.ndarray:
    """All colours together: with every filter's light added, the response is one smooth curve."""
    return flux.sum(axis=0)


def _nanmedian(x: np.ndarray, axis: int = 0) -> np.ndarray:
    with warnings.catch_warnings():             # places no frame covers are NaN, not a problem
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def _smooth(y: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing that steps over NaN."""
    from scipy.ndimage import gaussian_filter1d
    ok = np.isfinite(y)
    num = gaussian_filter1d(np.where(ok, y, 0.0), sigma, mode='constant')
    den = gaussian_filter1d(ok.astype(float), sigma, mode='constant')
    return np.where(den > 0.05, num / np.maximum(den, 1e-9), np.nan)


def _masked_ncc(a: np.ndarray, b: np.ndarray, max_lag: int, min_overlap: float = 0.5):
    """Correlation of ``b`` shifted by each lag with ``a`` ((C, N) arrays, NaN = no data), over
    what both cover: ``b[k + lag]`` against ``a[k]``."""
    from scipy.signal import fftconvolve
    ma, mb = np.isfinite(a), np.isfinite(b)
    a0, b0 = np.where(ma, a, 0.0), np.where(mb, b, 0.0)

    def corr(p, q):
        return fftconvolve(q, p[:, ::-1], axes=1).sum(axis=0)
    num = corr(a0, b0)
    aa, bb = corr(a0 ** 2, mb.astype(float)), corr(ma.astype(float), b0 ** 2)
    lags = np.arange(-(a.shape[1] - 1), b.shape[1])
    enough = (aa > min_overlap * (a0 ** 2).sum()) | (bb > min_overlap * (b0 ** 2).sum())
    ncc = np.where(enough & (aa > 0) & (bb > 0), num / np.sqrt(np.maximum(aa * bb, 1e-300)), -np.inf)
    keep = np.abs(lags) <= max_lag
    return lags[keep], ncc[keep]


def _peak(lags: np.ndarray, ncc: np.ndarray) -> Tuple[float, float]:
    i = int(np.argmax(ncc))
    if not np.isfinite(ncc[i]):
        return 0.0, -1.0
    if 0 < i < len(ncc) - 1 and np.isfinite(ncc[i - 1]) and np.isfinite(ncc[i + 1]):
        den = ncc[i - 1] - 2 * ncc[i] + ncc[i + 1]
        if den < 0:
            return float(lags[i] + 0.5 * (ncc[i - 1] - ncc[i + 1]) / den), float(ncc[i])
    return float(lags[i]), float(ncc[i])


def _without_spikes(flux: np.ndarray, top: float = 1.2, grow: int = 7) -> np.ndarray:
    """The curves without the stretches that rise over ``top`` times their surroundings: a field
    star on the middle of the streak has the streak's own cross profile, so one frame cannot tell
    it from light of the spectrum. It must not decide how the frames are laid on each other."""
    from scipy.ndimage import binary_dilation, median_filter
    y = total(flux)
    ok = np.isfinite(y)
    out = flux.copy()
    if ok.sum() > 61:
        around = median_filter(y[ok], 61, mode='nearest')
        high = np.zeros(y.size, bool)
        high[ok] = (_smooth(y[ok], 1.0) > top * around) & (around > 0.03 * np.percentile(around, 95))
        out[:, binary_dilation(high, iterations=grow)] = np.nan
    return out


def _detail(flux: np.ndarray, error: np.ndarray, sigma: float = 12.0) -> np.ndarray:
    """The spectrum's fine structure relative to its own smooth course, where it is well measured."""
    y, e = total(_without_spikes(flux)), np.sqrt((error ** 2).sum(axis=0))
    smooth = _smooth(y, sigma)
    with np.errstate(divide='ignore', invalid='ignore'):
        h = _smooth(y, 1.0) / smooth - 1.0
        good = (smooth > 10.0 * _smooth(e, sigma)) & np.isfinite(y)
    return np.where(good, np.clip(h, -0.5, 0.5), np.nan)[None]


def shift_between(ref: Extracted, cur: Extracted, max_shift: int = 1500) -> Tuple[float, float]:
    """(shift, match): what lies at ``s`` in ``ref`` lies at ``s + shift`` in ``cur``. First the
    colours' whole course (their crossovers say where on the spectrum one is), then the lines."""
    base = cur.s0 - ref.s0
    lags, ncc = _masked_ncc(np.stack([_smooth(f, 2.0) for f in _without_spikes(ref.flux)]),
                            np.stack([_smooth(f, 2.0) for f in _without_spikes(cur.flux)]),
                            max_shift + abs(base))
    lag, match = _peak(lags, ncc)
    da, db = _detail(ref.flux, ref.error), _detail(cur.flux, cur.error)
    lags, ncc = _masked_ncc(da, db, max_shift + abs(base), 0.4)
    for reach, enough in ((60, 0.6), (10, 0.35)):   # a clear pattern of lines may move it further
        near = np.abs(lags - lag) <= reach
        fine, q = _peak(lags[near], ncc[near]) if near.any() else (0.0, -1.0)
        if q > enough and abs(fine - lag) < reach - 0.5:
            lag = fine
            # A field star too faint to cut above still pulls: leave out where the two disagree.
            from scipy.ndimage import binary_dilation
            k = np.arange(da.shape[1], dtype=float)
            for _ in range(3):
                there = np.interp(k + lag, np.arange(db.shape[1]), db[0], left=np.nan, right=np.nan)
                with np.errstate(invalid='ignore'):
                    apart = binary_dilation(np.abs(da[0] - there) > 0.06, iterations=4)
                if np.isfinite(np.where(apart, np.nan, da[0])).sum() < 0.4 * np.isfinite(da[0]).sum():
                    break
                near_lags, near_ncc = _masked_ncc(np.where(apart, np.nan, da), db, max_shift + abs(base), 0.2)
                near = np.abs(near_lags - lag) <= 3
                fine, q = _peak(near_lags[near], near_ncc[near])
                if q <= enough or abs(fine - lag) < 0.01:
                    break
                lag = fine
            break
    return lag + base, match


@dataclass
class Spectrum:
    """The combined spectrum on whole px along the streak."""
    s: np.ndarray
    flux: np.ndarray                    # (C, N)
    error: np.ndarray
    n_frames: int
    fwhm: float
    saturated: float
    rejected: List[Tuple[int, str]] = field(default_factory=list)
    shifts: List[float] = field(default_factory=list)

    @property
    def total(self) -> np.ndarray:
        return total(self.flux)

    @property
    def total_error(self) -> np.ndarray:
        return np.sqrt((self.error ** 2).sum(axis=0))


def _resample(e: Extracted, s: np.ndarray, shift: float):
    from scipy.interpolate import CubicSpline
    at = e.s0 + np.arange(e.flux.shape[1], dtype=float)
    want = s + shift
    f, err = np.full((e.flux.shape[0], s.size), np.nan), np.full((e.flux.shape[0], s.size), np.nan)
    for c in range(e.flux.shape[0]):
        ok = np.isfinite(e.flux[c])
        if ok.sum() < 8:
            continue
        inside = (want >= at[ok][0]) & (want <= at[ok][-1])
        f[c, inside] = CubicSpline(at[ok], e.flux[c][ok])(want[inside])
        err[c, inside] = np.interp(want[inside], at[ok], e.error[c][ok])
    return f, err


def combine(frames: Sequence[Extracted], min_match: float = 0.9) -> Spectrum:
    """Shift the frames' spectra onto the best one, scale them to it, and average, leaving out
    values far from the others (from three frames on)."""
    if not frames:
        raise SpectrumError("no frame with a usable spectrum")
    ref = max(frames, key=lambda e: float(np.nanpercentile(total(e.flux), 75) / np.nanmedian(e.error)))
    rejected: List[Tuple[int, str]] = []
    shifts: List[Optional[float]] = [None] * len(frames)
    target = ref
    mean = err = s = np.empty(0)
    for _ in range(2):                              # onto one frame, then onto their mean
        rejected = []
        for i, e in enumerate(frames):
            shift, match = (0.0, 1.0) if e is target else shift_between(target, e)
            shifts[i] = shift if match >= min_match else None
            if shifts[i] is None:
                rejected.append((i, f"does not look like the others (match {match:.2f})"))
        kept = [(e, sh) for e, sh in zip(frames, shifts) if sh is not None]
        s = np.arange(ref.s0, ref.s0 + ref.flux.shape[1], dtype=float)
        cube, errs = [], []
        base = target.flux if target is ref else np.stack(
            [np.interp(s, target.s0 + np.arange(target.flux.shape[1]), f) for f in target.flux])
        for e, sh in kept:
            f, er = _resample(e, s, sh)
            # the usual ratio, not a least-squares one: a field star must not set the scale
            both = np.isfinite(f) & np.isfinite(base)
            both &= base > 0.3 * np.percentile(base[both], 95)
            gain = float(np.median(f[both] / base[both]))
            if gain <= 0:
                continue
            cube.append(f / gain)
            errs.append(er / gain)
        x, er = np.stack(cube), np.stack(errs)
        w = np.where(np.isfinite(x), 1.0 / np.maximum(er, 1e-12) ** 2, 0.0)
        # one weight per frame and colour: a weight that follows the noisy value itself is biased
        w = np.where(np.isfinite(x), _nanmedian(np.where(w > 0, w, np.nan), 2)[..., None], 0.0)
        if len(x) >= 3:
            med, spread = _nanmedian(x), _nanmedian(er)
            if len(x) >= 5:
                spread = np.maximum(spread, 1.4826 * _nanmedian(np.abs(x - med)))
            off = np.abs(x - med)
            w = np.where((off > 4.0 * spread) & (off > 0.05 * np.abs(med)), 0.0, w)
        weight = w.sum(axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            mean = np.where(weight > 0, (w * np.nan_to_num(x)).sum(axis=0) / weight, np.nan)
            formal = np.sqrt((w ** 2 * np.nan_to_num(er) ** 2).sum(axis=0)) / weight
            err = formal
            if len(x) >= 5:
                seen = (w > 0).sum(axis=0)
                scatter = np.sqrt((w * (np.nan_to_num(x) - np.nan_to_num(mean)) ** 2).sum(axis=0)
                                  / weight / np.maximum(seen - 1, 1))
                scatter = np.stack([_smooth(q, 8.0) for q in scatter])
                err = np.fmax(formal, scatter)
        # a stretch only a few frames reach is no better than those frames
        few = (w > 0).sum(axis=0) < max(1, 0.3 * len(x))
        mean, err = np.where(few, np.nan, mean), np.where(few, np.nan, err)
        target = Extracted(ref.s0, mean, err, ref.fwhm, 0.0, ref.trace)
        if len(frames) == 1:
            break
    used = [e for e, sh in zip(frames, shifts) if sh is not None]
    return Spectrum(s, mean, err, len(used), float(np.median([e.fwhm for e in used])),
                    float(np.median([e.saturated for e in used])), rejected,
                    [float(sh) for sh in shifts if sh is not None])


# --------------------------------------------------------------------- wavelengths

@dataclass
class Calibration:
    """Wavelength (nm) of position ``s``: ``coef`` for ``np.polyval`` in ``s - s_ref``, or for a
    prism the Hartmann formula ``a + b / (s - c)`` (``hartmann``)."""
    mode: str                           # 'lines', 'manual', 'reference', 'colour'
    s_ref: float
    coef: Tuple[float, ...]
    rms: float = math.nan               # nm, of the lines used
    lines: List[Tuple[str, float, float]] = field(default_factory=list)     # name, nm, s
    hartmann: Optional[Tuple[float, float, float]] = None
    note: str = ''

    @property
    def rough(self) -> bool:
        return self.mode == 'colour'

    def nm(self, s):
        s = np.asarray(s, dtype=float)
        if self.hartmann is not None:
            a, b, c = self.hartmann
            return a + b / (s - c)
        return np.polyval(self.coef, s - self.s_ref)

    def dispersion(self, s) -> np.ndarray:
        """nm per px."""
        s = np.asarray(s, dtype=float)
        return (self.nm(s + 0.5) - self.nm(s - 0.5))


def usable_range(sp: Spectrum, snr: float = 5.0) -> Tuple[int, int]:
    """(first, last + 1) index of the stretch that is well above the noise."""
    y, e = _smooth(sp.total, 3.0), _smooth(sp.total_error, 3.0)
    with np.errstate(invalid='ignore'):
        good = np.isfinite(sp.total) & (y > snr * e) & (y > 0.01 * np.nanpercentile(y, 99))
    idx = np.flatnonzero(good)
    if idx.size == 0:
        raise SpectrumError("the combined spectrum is lost in the noise")
    lo, hi = _longest_run(idx.astype(float), 25.0)
    return int(lo), int(hi)


def continuum(y: np.ndarray, width: float) -> np.ndarray:
    """The smooth course above the absorption lines: a high percentile in a window of ``width`` px,
    smoothed. Lines much narrower than the window do not pull it down."""
    from scipy.ndimage import gaussian_filter1d, percentile_filter
    w = max(int(width) | 1, 9)
    y = np.where(np.isfinite(y), y, np.nanmin(y) if np.isfinite(y).any() else 0.0)
    ys = gaussian_filter1d(y, 1.0, mode='nearest')
    # The window's percentile of a slope is off its middle: take the slope out first.
    c = gaussian_filter1d(percentile_filter(ys, 75, size=w, mode='nearest'), w / 4.0, mode='nearest')
    for _ in range(3):
        c = np.where(c > 0, c, np.nanmax(c) * 1e-6 + 1e-12)
        c = c * gaussian_filter1d(percentile_filter(ys / c, 70, size=w, mode='nearest'), w / 4.0, mode='nearest')
    return np.where(c > 0, c, np.nan)


def find_dips(sp: Spectrum, emission: bool = False, width: Optional[float] = None,
              n_max: int = 25) -> List[Tuple[float, float]]:
    """(position s, depth) of the lines that stand out of the noise, most prominent first; depth is
    the fraction of the continuum missing (or added, ``emission``)."""
    from scipy.signal import find_peaks
    lo, hi = usable_range(sp)
    y = sp.total[lo:hi]
    if y.size < 60:
        return []
    width = max(y.size / 14.0, 12.0 * sp.fwhm) if width is None else width
    c = continuum(y, width)
    smooth = max(sp.fwhm / 2.355, 1.0) * 0.8
    d = _smooth(1.0 - y / c, smooth) * (-1.0 if emission else 1.0)
    noise = _smooth(sp.total_error[lo:hi], 6.0) / c / math.sqrt(max(3.5 * smooth, 1.0))
    peaks, props = find_peaks(np.nan_to_num(d), prominence=0.02)
    out = []
    for p, prom in zip(peaks, props['prominences']):
        if prom < 5.0 * noise[p]:
            continue
        a, b = max(p - 1, 0), min(p + 1, d.size - 1)
        den = d[a] - 2 * d[p] + d[b]
        frac = 0.5 * (d[a] - d[b]) / den if den < 0 and b - a == 2 else 0.0
        out.append((float(sp.s[lo] + p + frac), float(prom)))
    out.sort(key=lambda q: -q[1])
    return out[:n_max]


def refine_centre(sp: Spectrum, s: float, half: Optional[float] = None) -> float:
    """The middle of a line near ``s``: a Gaussian on a sloping background."""
    from scipy.optimize import curve_fit
    half = max(2.2 * sp.fwhm, 7.0) if half is None else half
    sel = (np.abs(sp.s - s) <= half) & np.isfinite(sp.total)
    if sel.sum() < 7:
        return s
    x, y = sp.s[sel] - s, sp.total[sel]
    scale = float(np.median(y)) or 1.0

    def model(q, a, x0, w, b, m):
        return b + m * q + a * np.exp(-0.5 * ((q - x0) / w) ** 2)
    try:
        p, _ = curve_fit(model, x, y / scale, (float(y[np.argmin(np.abs(x))] / scale - y.max() / scale),
                                               0.0, half / 3, float(y.max() / scale), 0.0),
                         bounds=([-3, -half / 2, 0.6, -1, -1], [3, half / 2, half, 5, 1]))
    except (RuntimeError, ValueError):
        return s
    return s + float(p[1])


def crossovers(sp: Spectrum) -> Dict[str, float]:
    """Positions where blue = green and green = red (blue end first), where the frame shows them."""
    if sp.flux.shape[0] < 3:
        return {}
    r, g, b = (_smooth(f, 4.0) for f in sp.flux)
    lo, hi = usable_range(sp)
    out = {}
    for name, p, q in (('bg', b, g), ('gr', g, r)):
        d = (p - q)[lo:hi] / np.maximum((p + q)[lo:hi], 1e-9)
        # the one crossing with most of the first colour before it and of the second after it
        up = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0))
        best, where = 0.12, None
        for i in up:
            before, after = d[max(i - 80, 0):i + 1], d[i + 1:i + 81]
            if after.size < 10 or before.size < 10:
                continue
            q_ = min(float(np.mean(before)), -float(np.mean(after)))
            if q_ > best * 0.2 and q_ > (0.0 if where is None else best):
                best, where = q_, i + d[i] / max(d[i] - d[i + 1], 1e-12)
        if where is not None:
            out[name] = float(sp.s[lo] + where)
    return out


def _expected_dispersion(sp: Spectrum, nm_per_px: Optional[float]) -> Tuple[float, float]:
    """Range of nm/px to look in: from the grating and focal length when given, else from the
    colours, else anything that puts a sensible part of the spectrum on the streak."""
    if nm_per_px:
        return 0.88 * nm_per_px, 1.12 * nm_per_px
    x = crossovers(sp)
    if len(x) == 2 and x['gr'] - x['bg'] > 20:
        d = (CROSS_GR - CROSS_BG) / (x['gr'] - x['bg'])
        return 0.72 * d, 1.38 * d
    lo, hi = usable_range(sp)
    return 100.0 / (hi - lo), 700.0 / (hi - lo)


def _fit_poly(names, nms, ss, mode, allow_curve=True) -> Calibration:
    s, nm = np.asarray(ss, float), np.asarray(nms, float)
    s_ref = float(s.mean())
    p = np.polyfit(s - s_ref, nm, 1)
    rms = float(np.sqrt(np.mean((np.polyval(p, s - s_ref) - nm) ** 2)))
    if allow_curve and len(s) >= 4 and rms > 0.7 * abs(p[0]):       # over 0.7 px: a real bend
        q = np.polyfit(s - s_ref, nm, 2)
        r2 = float(np.sqrt(np.mean((np.polyval(q, s - s_ref) - nm) ** 2)))
        if r2 < 0.5 * rms:
            p, rms = q, r2
    return Calibration(mode, s_ref, tuple(float(v) for v in p), rms,
                       [(n, float(a), float(b)) for n, a, b in zip(names, nm, s)])


def calibrate_lines(sp: Spectrum, nm_per_px: Optional[float] = None) -> Calibration:
    """Recognise the hydrogen lines of a hot star by their spacing.

    Every pair of dips is tried as every pair of Balmer lines; a solution must agree with the
    expected dispersion and with the colours, find at least three lines (and with only three, miss
    none it should show; H-beta and H-gamma never), leave no deep dip unexplained
    (one, when all four strong lines are there), and beat every different solution clearly.
    Otherwise it is refused: a wrong wavelength scale looks just as good as a right one. The
    first version, without the last rules, accepted a wrong scale for 106 of 300 simulated cool
    stars; this one for 2 of 1200."""
    d_lo, d_hi = _expected_dispersion(sp, nm_per_px)
    cross = crossovers(sp)
    lo, hi = usable_range(sp)
    s_lo, s_hi = float(sp.s[lo]), float(sp.s[hi - 1])
    lam = np.array([v for _, v in BALMER])
    best_fail = "no hydrogen lines stand out"
    signs = (1.0,) if sp.flux.shape[0] >= 3 else (1.0, -1.0)
    for emission in (False, True):
        dips = find_dips(sp, emission)
        if len(dips) < 3:
            continue
        pos, depth = np.array([p for p, _ in dips]), np.array([q for _, q in dips])
        tol_px = max(2.5, 0.003 * (s_hi - s_lo), 0.5 * sp.fwhm)
        found: Dict[tuple, tuple] = {}
        for i in range(len(pos)):
            for j in range(len(pos)):
                if i == j:
                    continue
                for a in range(len(lam)):
                    for b in range(a + 1, len(lam)):
                        slope = (lam[a] - lam[b]) / (pos[i] - pos[j]) if pos[i] != pos[j] else 0.0
                        if not d_lo <= abs(slope) <= d_hi or math.copysign(1.0, slope) not in signs:
                            continue
                        zero = lam[a] - slope * pos[i]
                        if any(abs(zero + slope * cross[k] - v) > _CROSS_TOL
                               for k, v in (('bg', CROSS_BG), ('gr', CROSS_GR)) if k in cross):
                            continue
                        where = (lam - zero) / slope
                        gap = np.abs(where[:, None] - pos[None])
                        k = gap.argmin(axis=1)
                        hit = gap[np.arange(len(lam)), k] <= tol_px
                        margin = 2 * sp.fwhm
                        inside = (where > s_lo + margin) & (where < s_hi - margin)
                        missed = int((inside & ~hit)[:_CORE].sum())
                        if (hit.sum() < 3 or missed > (hit.sum() > 3) or (inside & ~hit)[1:3].any()
                                or len(set(k[hit])) < hit.sum()):
                            continue
                        # In a hot star hydrogen makes the deepest lines. A deep dip it does not
                        # explain means another kind of star, whose metal lines can fall into
                        # hydrogen's spacing by chance (a simulated K star did).
                        core = depth[k[:_CORE][hit[:_CORE]]]
                        if core.size < 2 or core.min() < 0.3 * core.max():
                            continue
                        at = zero + slope * pos
                        other = np.ones(len(pos), bool)
                        other[k[hit]] = False
                        other &= (at > 402.0) & (at < 684.0)
                        # All four strong lines in place outweigh one odd dip (noise in the real
                        # Vega picture's red end); three do not.
                        if (depth[other] > 0.6 * np.median(core)).sum() > (core.size == _CORE):
                            continue
                        score = float(np.sqrt(np.minimum(depth[k[hit]], 0.4)).sum()) - 0.4 * missed
                        key = tuple(int(q) if h else -1 for q, h in zip(k, hit))
                        if key not in found or score > found[key][0]:
                            found[key] = (score, slope, zero)
        if not found:
            best_fail = "the dips do not fit the spacing of the hydrogen lines"
            continue
        ranked = sorted(found.items(), key=lambda q: -q[1][0])
        key, (score, slope, zero) = ranked[0]
        mid = 0.5 * (s_lo + s_hi)
        rivals = [v for _, v in ranked[1:]
                  if abs(v[1] / slope - 1.0) > 0.03 or abs((v[1] - slope) * mid + v[2] - zero) > 5.0]
        if rivals and rivals[0][0] > 0.85 * score:
            best_fail = "the dips fit the hydrogen lines in more than one way"
            continue
        used = [(n, v, refine_centre(sp, float(pos[k]))) for (n, v), k in zip(BALMER, key) if k >= 0]
        solid = [q for q in used if q[0] != 'H-epsilon']
        cal = _fit_poly(*zip(*(solid if len(solid) >= 3 else used)), mode='lines')
        if cal.rms > (1.5 if len(cal.lines) > 3 else 0.8) * abs(slope):
            best_fail = f"the hydrogen lines found disagree by {cal.rms:.1f} nm"
            continue
        if emission:
            cal.note = 'hydrogen in emission'
        return cal
    raise SpectrumError(best_fail)


def calibrate_manual(points: Sequence[Tuple[str, float, float]], prism: bool = False) -> Calibration:
    """From (name, nm, s) given by the user: a line through two, a curve through more; for a prism
    the Hartmann formula, which needs three."""
    names, nm, s = zip(*sorted(points, key=lambda q: q[2]))
    if prism:
        if len(points) < 3:
            raise SpectrumError("a prism needs at least three known lines (--line, three times)")
        from scipy.optimize import least_squares
        x, y = np.asarray(s, float), np.asarray(nm, float)
        span = float(np.ptp(x))
        best = None
        for c0 in (x.min() - 0.3 * span, x.min() - 2 * span, x.max() + 0.3 * span, x.max() + 2 * span):
            def solve(c):
                m = np.stack([np.ones_like(x), span / (x - c)], axis=1)
                ab, *_ = np.linalg.lstsq(m, y, rcond=None)
                return ab, m @ ab - y
            bounds = (-np.inf, x.min() - 1e-3 * span) if c0 < x.min() else (x.max() + 1e-3 * span, np.inf)
            r = least_squares(lambda q: solve(q[0])[1], [c0], bounds=bounds, x_scale=span, xtol=1e-14, ftol=1e-14)
            if best is None or r.cost < best[0]:
                ab, resid = solve(r.x[0])
                best = (r.cost, (float(ab[0]), float(ab[1] * span), float(r.x[0])), resid)
        cal = Calibration('manual', float(x.mean()), (), float(np.sqrt(np.mean(best[2] ** 2))),
                          list(zip(names, map(float, nm), map(float, s))), best[1])
        return cal
    if len(points) < 2:
        raise SpectrumError("two known lines are needed for a wavelength scale (--line, twice)")
    return _fit_poly(names, nm, s, 'manual')


def calibrate_colour(sp: Spectrum) -> Calibration:
    """A rough scale from the two places where the sensor's colours cross, good to about 25 nm (sensors differ)."""
    x = crossovers(sp)
    if len(x) < 2 or x['gr'] - x['bg'] < 20:
        raise SpectrumError("the colours do not show both of their crossovers")
    cal = _fit_poly(('blue = green', 'green = red'), (CROSS_BG, CROSS_GR), (x['bg'], x['gr']), 'colour')
    cal.rms = math.nan
    cal.note = 'rough, from the colours alone'
    return cal


def _colour_ratios(flux: np.ndarray, error: np.ndarray):
    """B/(B+G) and R/(R+G) along the streak with their errors: the sensor's, not the star's."""
    r, g, b = (_smooth(f, 2.0) for f in flux)
    er, eg, eb = (_smooth(e, 6.0) / math.sqrt(7.0) for e in error)       # sigma 2 averages ~7 px
    out, err = [], []
    for p, ep in ((b, eb), (r, er)):
        with np.errstate(divide='ignore', invalid='ignore'):
            q = p / (p + g)
            e = np.hypot(g * ep, p * eg) / (p + g) ** 2
        ok = np.isfinite(q) & np.isfinite(e) & (p + g > 0) & (e < 0.05)
        out.append(np.where(ok, q, np.nan))
        err.append(np.where(ok, np.hypot(e, 0.004), np.nan))
    return np.stack(out), np.stack(err)


def calibrate_reference(sp: Spectrum, ref: Spectrum, ref_cal: Calibration, max_shift: int = 2500
                        ) -> Calibration:
    """Carry the wavelength scale of ``ref`` (a hot star, same scope, grating and night) over to
    ``sp``: both stars' light went through the same colour filters, so B/G and R/G run through the
    same values at the same wavelengths, whatever lines each star has. The shift that lays one
    pair of curves on the other is the difference in position."""
    if sp.flux.shape[0] < 3 or ref.flux.shape[0] < 3:
        raise SpectrumError("a calibration star can only be used with a colour camera")
    qa, ea = _colour_ratios(ref.flux, ref.error)
    qb, eb = _colour_ratios(sp.flux, sp.error)
    n = int(np.isfinite(qa).sum())
    base = float(sp.s[0] - ref.s[0])

    def cost(lag: float) -> float:
        k = np.arange(qa.shape[1]) + lag - base
        c, m = 0.0, 0
        for a, e1, b, e2 in zip(qa, ea, qb, eb):
            y = np.interp(k, np.arange(b.size), b, left=np.nan, right=np.nan)
            e = np.interp(k, np.arange(b.size), e2, left=np.nan, right=np.nan)
            ok = np.isfinite(a) & np.isfinite(y) & np.isfinite(e)
            if ok.any():
                z = (a[ok] - y[ok]) ** 2 / (e1[ok] ** 2 + e[ok] ** 2)
                c += float(np.minimum(z, 25.0).sum())
                m += int(ok.sum())
        return c / m if m > 0.4 * min(n, int(np.isfinite(qb).sum())) else math.inf

    coarse = np.arange(-max_shift, max_shift + 1, 8.0)
    costs = np.array([cost(v) for v in coarse])
    if not np.isfinite(costs).any():
        raise SpectrumError("the two spectra share too little of their colours")
    lag = float(coarse[int(np.argmin(costs))])
    for step in (1.0, 0.1):
        near = lag + np.arange(-10, 11) * step
        lag = float(near[int(np.argmin([cost(v) for v in near]))])
    coef = ref_cal.coef
    h = ref_cal.hartmann
    cal = Calibration('reference', ref_cal.s_ref + lag, coef, ref_cal.rms, [],
                      (h[0], h[1], h[2] + lag) if h else None, 'scale from the calibration star')
    return cal


# --------------------------------------------------------------------- lines in the result

@dataclass
class Line:
    name: str
    nm: float                           # laboratory wavelength
    measured: float                     # nm, where the dip (or peak) is
    depth: float                        # fraction of the continuum; negative in emission
    snr: float
    origin: str = 'star'


def normalised(sp: Spectrum, cal: Optional[Calibration], width_nm: float = 26.0) -> np.ndarray:
    """The spectrum divided by its smooth course, NaN outside the usable range."""
    lo, hi = usable_range(sp)
    y = sp.total[lo:hi]
    if cal is not None:
        width = width_nm / max(abs(float(np.median(cal.dispersion(sp.s[lo:hi])))), 1e-6)
    else:
        width = y.size / 14.0
    width = min(max(width, 12.0 * sp.fwhm, 25.0), 0.5 * y.size)
    out = np.full(sp.s.size, np.nan)
    out[lo:hi] = y / continuum(y, width)
    return out


def identify(sp: Spectrum, cal: Calibration, min_snr: float = 6.0, min_depth: float = 0.015) -> List[Line]:
    """Known lines that are really there: a dip (or peak) at the right wavelength that stands out
    of the noise and of the ripples around it. Lines too close to tell apart share one entry."""
    from scipy.signal import find_peaks
    norm = normalised(sp, cal)
    ok = np.isfinite(norm)
    if ok.sum() < 30:
        return []
    s, y = sp.s[ok], norm[ok]
    nm, disp = cal.nm(s), np.abs(cal.dispersion(s))
    e = _smooth(sp.total_error[ok] / np.maximum(np.abs(sp.total[ok]), 1e-9), 6.0)
    sm = max(sp.fwhm / 2.355, 1.0) * 0.7
    d = _smooth(1.0 - y, sm)
    noise = e / math.sqrt(max(3.5 * sm, 1.0))
    ripple = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    feats = []
    for sign in (1.0, -1.0):
        pk, props = find_peaks(sign * d, prominence=min_depth)
        for p, prom in zip(pk, props['prominences']):
            snr = prom / math.hypot(noise[p], ripple / 2.0)
            if snr >= min_snr and sign * d[p] > 0.5 * prom:
                feats.append((p, sign * prom, float(snr)))
    best: Dict[int, List[Tuple[float, tuple]]] = {}
    for name, lam, origin in LINES:
        cand = []
        for p, prom, snr in feats:
            tol = max(1.2 * sp.fwhm * disp[p], 2.0 * (cal.rms if math.isfinite(cal.rms) else 0.0), 0.6)
            if origin == 'air':
                tol = max(tol, 2.5)                     # a band with a sharp blue edge, not a line
            if abs(nm[p] - lam) <= tol and not (origin == 'nebula' and prom > 0) \
                    and not (origin == 'air' and prom < 0):
                cand.append((abs(nm[p] - lam), p, prom, snr))
        if cand:
            off, p, prom, snr = min(cand, key=lambda q: q[0] - 1e-3 * abs(q[2]))
            best.setdefault(p, []).append((off, (name, lam, origin, prom, snr)))
    out = []
    for p, claims in best.items():
        claims.sort(key=lambda q: q[0])
        near = [q for q in claims if q[0] - claims[0][0] < 0.5 * sp.fwhm * disp[p]]
        name = ' or '.join(q[1][0] for q in near)
        _, lam, origin, prom, snr = claims[0][1]
        out.append(Line(name, lam, float(nm[p]), float(prom), snr, origin))
    # A line the scale was fitted to is there by its place in the pattern, however noisy.
    for name, lam, at in cal.lines if cal.mode in ('lines', 'manual') else ():
        i = int(np.argmin(np.abs(s - at)))
        if abs(s[i] - at) <= 1.0 and not any(abs(q.measured - nm[i]) <= 1.5 * sp.fwhm * disp[i] for q in out):
            origin = next((o for n, _, o in LINES if n == name), 'star')
            out.append(Line(name, lam, float(nm[i]), float(d[i]), float(abs(d[i]) / noise[i]), origin))
    return sorted(out, key=lambda q: q.nm)
