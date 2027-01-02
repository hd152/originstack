"""Gas layers (``--gas-layers``): split stacks of one target into starlight, hydrogen and oxygen, using the
field's own stars, and add the gas to the regular stack when it is finished (dev-notes/gas-layers.md).

It takes a regular stack (no filter, a UV/IR-cut or a broadband one) and at least one through a dual-band
filter, or filters for single lines. ``cli._make_gas_picture`` makes the stacks and calls this module; beside
the regular stack, which stays as it is, it leaves

    <stem>_hydrogen.fits, <stem>_oxygen.fits    gas light in the regular stack's own units (its red, its green)
    <stem>_gas.jpg                              the gas alone, hydrogen red and oxygen teal

and Phase 4 adds ``--gas-strength`` times that light (``finished_with_gas``), so the strength can be changed with
``--from-stack`` or in the desktop app without stacking again.

Method. A star of any temperature, behind any dust, lies on one curve in the space of log colours,
``ln F_c = ln F_G + alpha_c + beta_c t`` with ``t = ln(F_G / F_B)``; the stars of the field give the
curve for this camera, filter and sky, in every channel of every stack. A pixel is then solved for

    y = S rho(t) + D rho'(t) + H h + O o

(starlight, its first-order colour error, hydrogen, oxygen) by least squares with the measured noise
covariance. The D column makes the line maps blind to an error in the star colour; a prior
``|D| < S * SIGMA_T`` keeps it from costing noise where there is no starlight.

Behind a dual-band filter H-beta falls in the [OIII] band: the "oxygen" map is [OIII] + H-beta. With a filter for one
line the stars show which colours it blocks, and the other gas then comes from the remaining stacks.
"""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize_scalar
from scipy.signal import oaconvolve
from scipy.spatial import cKDTree

from src import fits_file as fits
from src.blind_match import match_rigid_unknown_rotation
from src.camera_profile import setting_is_not_gain
from src.frame_discovery import is_nebula_filter
from src.photometry_core import aperture_photometry_batch
from src.star_detect import detect_stars_matched_filter
from src.utils import safe_print, write_fits
from src.wcs import WCS

_log = logging.getLogger("originstack")

MAG = 2.5 / np.log(10.0)
G, B = 1, 2                                   # BASE's green and blue: they define the star colour t
RAW_HYDROGEN = np.array([1.0, 0.185, 0.070])  # IMX178 response to 656.3 nm, relative to red
RAW_OXYGEN = np.array([0.035, 1.0, 0.560])    # and to 500.7 nm, relative to green
# stack / raw per channel: white balance makes a G2V star white through any filter, so it depends on the filter
CHANNEL_SCALE = {'none': np.array([1.46, 1.0, 1.55]), 'broadband': np.array([1.81, 1.0, 1.18]),
                 'narrowband': np.array([1.85, 1.0, 1.50])}
THROUGHPUT = {'none': (1.0, 1.0), 'broadband': (1.0, 1.0), 'narrowband': (0.70, 1.0)}   # hydrogen, oxygen: five targets
KINDS = ('none', 'broadband', 'narrowband', 'hydrogen', 'oxygen')      # header FILTKIND
SIGMA_T = 0.12                                # how far the smoothed star colour may be off (ln units)
MIN_COLOUR_SPREAD = 0.06                      # mag, of a stack's own stars: 16 regular stacks 0.068 to 0.157, 6 dual-band ones to 0.052
CLOSED = 0.25                                 # stars this faint in a channel, against the stack's brightest: the filter blocks it
STAR_LEFTOVER = 0.06                          # share of a star's light a line map may keep
GAS_SHARE = 0.15                              # more line light than this: a compact nebula, not a star
FILLED = 5.0                                  # sky blocks this much rougher than their neighbours: a nebula fills the frame
SKY_LEFT = 0.010                              # smooth glow below this share of the sky is not claimed
UNEVEN = 3.0                                  # nor, where the sky is flatter than that, below this many sigma of its unevenness
STARLIGHT_LEFT = 0.04                         # nor below this share of the starlight in the same place
HALO_REACH = 550                              # px: how far out the glow round a bright star is looked for
HALO_ALIKE = 1.6                              # glow over brightness may differ this much from star to star
HALO_SHARE = 0.5                              # at most this share of the star's own light close to it: more is gas


def mad(v) -> float:
    v = np.asarray(v)
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else float('nan')


# ------------------------------------------------------------------------------- stars and sharpness
def centroid(stamp: np.ndarray, r: int, s: float = 2.0) -> Optional[Tuple[float, float, float]]:
    """Gaussian-weighted centre and width (x, y, sigma) of a (2r+1)^2 stamp, or None."""
    c = stamp - np.median(np.r_[stamp[0], stamp[-1], stamp[:, 0], stamp[:, -1]])
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    cx = cy = 0.0
    for _ in range(10):
        wc = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)) * c
        m = wc.sum()
        if not m > 0:
            return None
        cx, cy = (wc * xx).sum() / m, (wc * yy).sum() / m
        v = (wc * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / m / 2
        if not v > 0 or abs(cx) > 3 or abs(cy) > 3:
            return None
        s = float(np.sqrt(np.clip(1 / max(1 / v - 1 / s ** 2, 1e-3), 0.4, 36)))
    return float(cx), float(cy), s


def _stamps(img, x, y, r):
    H, W = img.shape[:2]
    for xi, yi in zip(x, y):
        ix, iy = int(round(xi)), int(round(yi))
        if r <= ix < W - r and r <= iy < H - r:
            yield xi, yi, img[iy - r:iy + r + 1, ix - r:ix + r + 1].astype(float)


def register_channels(img: np.ndarray, x, y) -> np.ndarray:
    """Red and blue moved onto green (affine, from star centres): lateral colour and dispersion."""
    H, W, _ = img.shape
    rows = []
    for xi, yi, st in _stamps(img, x, y, 8):
        c = [centroid(st[..., i], 8) for i in range(3)]
        if all(v is not None for v in c):
            rows.append((xi, yi, c[0][0] - c[1][0], c[0][1] - c[1][1], c[2][0] - c[1][0], c[2][1] - c[1][1]))
        if len(rows) >= 500:
            break
    if len(rows) < 12:
        return img
    a = np.array(rows)
    u = np.c_[np.ones(len(a)), (a[:, 0] - W / 2) / W, (a[:, 1] - H / 2) / H]
    out = img.copy()
    for ch, col in ((0, 2), (2, 4)):
        fit = []
        for q in (col, col + 1):
            ok = np.ones(len(a), bool)
            for _ in range(8):
                p = np.linalg.lstsq(u[ok], a[ok, q], rcond=None)[0]
                res = a[:, q] - u @ p
                ok = np.abs(res - np.median(res[ok])) < 3 * max(mad(res[ok]), 1e-3)
            fit.append(p)
        (a0, ax, ay), (b0, bx, by) = fit
        out[..., ch] = ndi.affine_transform(img[..., ch], np.array([[1 + by / H, bx / W], [ay / H, 1 + ax / W]]),
                                            offset=np.array([b0 - by / 2 - bx / 2, a0 - ax / 2 - ay / 2]),
                                            order=3, mode='nearest')
    return out


def channel_psfs(img: np.ndarray, x, y, r: int = 14, nmax: int = 120) -> np.ndarray:
    """Mean star image per channel, centred on green, unit sum."""
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    rad = np.hypot(yy, xx)
    f = np.fft.fftfreq(2 * r + 1)
    acc: List[list] = [[], [], []]
    for _, _, st in _stamps(img, x, y, r):
        c = centroid(st[r - 8:r + 9, r - 8:r + 9, 1], 8)
        if c is None or not np.isfinite(st).all():
            continue
        phase = np.exp(2j * np.pi * (f[:, None] * c[1] + f[None, :] * c[0]))
        for i in range(3):
            s = np.fft.ifft2(np.fft.fft2(st[..., i] - np.median(st[..., i][rad > r - 2.5])) * phase).real
            m = s[rad < r - 3].sum()
            if m > 0:
                acc[i].append(s / m)
        if len(acc[1]) >= nmax:
            break
    if min(len(a) for a in acc) < 8:
        raise ValueError('fewer than 8 clean stars to measure the sharpness from')
    out = []
    for i in range(3):
        a = np.array(acc[i])
        m = np.median(a, axis=0)
        ok = np.abs(a - m) < 3 * np.maximum(1.4826 * np.median(np.abs(a - m), axis=0), 1e-6)
        p = (a * ok).sum(0) / np.maximum(ok.sum(0), 1) * np.clip((r - rad) / 3.0, 0, 1)
        out.append(p / p.sum())
    return np.array(out)


def psf_fwhm(p: np.ndarray) -> float:
    c = centroid(p, p.shape[0] // 2, s=1.8)
    return 2.3548 * c[2] if c else float('nan')


def star_shape(p: np.ndarray, s: float = 3.0) -> np.ndarray:
    """2x2 covariance (x, y) of a star image, from moments under a round Gaussian weight that is then taken out."""
    r = p.shape[0] // 2
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    w = np.maximum(p, 0) * np.exp(-(xx ** 2 + yy ** 2) / (2 * s * s))
    m = np.array([[(w * xx * xx).sum(), (w * xx * yy).sum()], [(w * xx * yy).sum(), (w * yy * yy).sum()]]) / w.sum()
    return np.linalg.inv(np.linalg.inv(m) - np.eye(2) / s ** 2)


def common_shape(psfs: Sequence[np.ndarray]) -> Tuple[int, np.ndarray]:
    """(k, E): star image k blurred by covariance E is at least as wide as every other one in every direction.
    Matching mean widths alone sharpens a stack along its long axis, and each bright star leaves a double dot."""
    shapes = [star_shape(p) for p in psfs]
    k = int(np.argmax([np.trace(m) for m in shapes]))
    cover = shapes[k].copy()
    for m in shapes:
        val, vec = np.linalg.eigh(m - cover)
        cover += (vec * np.maximum(val, 0)) @ vec.T
    return k, cover - shapes[k]


def to_sharpness(plane: np.ndarray, own: np.ndarray, target: np.ndarray, extra: Optional[np.ndarray] = None) -> np.ndarray:
    """*plane* (star image *own*) convolved so its stars look like *target* blurred by covariance *extra*."""
    n, r = 64, own.shape[0] // 2
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing='ij')

    def spec(p):
        z = np.zeros((n, n))
        z[:2 * r + 1, :2 * r + 1] = p
        return np.fft.fft2(np.roll(z, (-r, -r), (0, 1)))

    S, T, e = spec(own), spec(target), np.zeros((2, 2)) if extra is None else extra
    T = T * np.exp(-2 * np.pi ** 2 * (e[0, 0] * fx ** 2 + 2 * e[0, 1] * fx * fy + e[1, 1] * fy ** 2))
    k = np.fft.fftshift(np.fft.ifft2(T * np.conj(S) / (np.abs(S) ** 2 + 0.02 ** 2)).real)[12:53, 12:53]
    yy, xx = np.mgrid[-20:21, -20:21]
    k = k * np.clip((9 - np.hypot(yy, xx)) / 3, 0, 1)
    return oaconvolve(np.pad(plane, 20, mode='reflect'), k / k.sum(), mode='same')[20:-20, 20:-20].astype(np.float32)


# ------------------------------------------------------------------------------------------ the sky
def _blocks(a: np.ndarray, keep: Optional[np.ndarray], b: int = 48) -> np.ndarray:
    h, w = a.shape[0] // b, a.shape[1] // b
    v = np.where(keep, a, np.nan) if keep is not None else a
    v = v[:h * b, :w * b].reshape(h, b, w, b).swapaxes(1, 2).reshape(h * w, -1)
    out = np.full(h * w, np.nan)
    some = np.isfinite(v).mean(1) > 0.1
    out[some] = np.nanmedian(v[some], axis=1)
    return out.reshape(h, w)


def sky_surface(a: np.ndarray, keep: np.ndarray, degree: int, b: int = 48) -> Tuple[np.ndarray, float]:
    """Robust low-order surface through block medians, and the blocks' scatter about it; blocks brighter than it
    (the target) are dropped."""
    H, W = a.shape
    m = _blocks(a, keep, b)
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w]
    u, v = ((xx + 0.5) * b / W - 0.5).ravel(), ((yy + 0.5) * b / H - 0.5).ravel()
    pw = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]
    P, z = np.stack([u ** i * v ** j for i, j in pw], 1), m.ravel()
    ok = np.isfinite(z)
    z0 = np.percentile(z[ok], 40)
    use = ok & (z < z0 + 6 * max(mad(z[ok][z[ok] <= z0]), 1e-6))
    for _ in range(25):
        c = np.linalg.lstsq(P[use], z[use], rcond=None)[0]
        r = z - P @ c
        s = max(mad(r[use]), 1e-9)
        new = ok & (r > -4.8 * s) & (r < 2.2 * s)
        if (new == use).all() or new.sum() < 12:
            break
        use = new
    Y, X = np.arange(H) / H - 0.5, np.arange(W) / W - 0.5
    return sum((ci * np.outer(Y ** j, X ** i)).astype(np.float32) for ci, (i, j) in zip(c, pw)), s


def sky_level(a: np.ndarray, keep: np.ndarray, degree: int) -> np.ndarray:
    """The sky under one channel. A nebula that fills the frame passes for uneven sky, so there the darkest part is the
    sky. And no place can be darker than the sky: one that is had too much taken off, and would come out of the fit as
    negative starlight made up for with false gas."""
    sky, uneven = sky_surface(a, keep, degree)
    a = a - sky
    m = _blocks(a, keep)
    p = np.pad(m, 1, constant_values=np.nan)
    h, w = m.shape
    near = np.stack([p[1 + i:h + 1 + i, 1 + j:w + 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
    seen = np.isfinite(m) & np.isfinite(near).any(0)
    rough = mad(m[seen] - np.nanmedian(near[:, seen], axis=0))
    if uneven > FILLED * rough:
        a = a - np.float32(np.nanpercentile(m, 4))
        sky = sky + np.float32(np.nanpercentile(m, 4))
    return sky + np.minimum(local_level(a, keep, 48) + 2 * np.float32(rough), 0)


def local_level(a: np.ndarray, keep: np.ndarray, b: int = 40) -> np.ndarray:
    """What varies more slowly than about two blocks: block medians, smoothed, spread back over the frame."""
    H, W = a.shape
    m = _blocks(a, keep, b)
    have = np.isfinite(m)
    m = ndi.median_filter(np.where(have, m, np.median(m[have])), 3)
    yy, xx = (np.arange(H) + .5) / b - .5, (np.arange(W) + .5) / b - .5
    return ndi.map_coordinates(ndi.gaussian_filter(m, 0.7), np.meshgrid(yy, xx, indexing='ij'), order=1,
                               mode='nearest').astype(np.float32)


# ------------------------------------------------------------------------------------ one stack ready
def load_stack(path: str) -> Tuple[np.ndarray, object]:
    with fits.open(path) as h:
        d, hd = np.asarray(h[0].data, dtype=np.float32), h[0].header.copy()
    if d.ndim != 3 or d.shape[0] != 3:
        raise ValueError(f'{os.path.basename(path)}: not a colour stack')
    if not bool(hd.get('RAWSTACK', False)):
        raise ValueError(f'{os.path.basename(path)}: not a linear OriginStack stack (header RAWSTACK is missing or false)')
    return np.ascontiguousarray(np.moveaxis(d, 0, -1)), hd


def _empty_sky(e: np.ndarray) -> np.ndarray:
    """The rows of *e* (light in apertures on empty sky) without the outliers."""
    e = e[np.isfinite(e).all(1)]
    if len(e) < 100:
        raise ValueError('not enough empty sky to measure the noise')
    for _ in range(5):
        e = e[(np.abs(e - np.median(e, 0)) < 4 * np.array([mad(c) for c in e.T])).all(1)]
    return e


def star_light(img: np.ndarray, x, y, fwhm: float) -> np.ndarray:
    """Median light of the given stars per channel. Behind a dual-band filter every channel gets at least three quarters
    of what the brightest one gets; behind a filter for one line the other colours stay dark."""
    f = aperture_photometry_batch(np.ascontiguousarray(img), x, y, max(1.5 * fwhm, 3.0), 3 * fwhm, 5 * fwhm)[0]
    return np.median(f[np.isfinite(f).all(1)], axis=0)


def _star_list(path: str, img: np.ndarray, sky0: np.ndarray) -> Dict:
    """The stars of a stack, brightest first, which of them are fit to measure, and their width."""
    H, W, _ = img.shape
    s = detect_stars_matched_filter(img.mean(axis=2), fwhm=4.0, k_confirm=22.0)
    o = np.argsort(-np.asarray(s['flux']))
    x, y = np.asarray(s['xcentroid'], float)[o], np.asarray(s['ycentroid'], float)[o]
    if len(x) < 40:
        raise ValueError(f'{os.path.basename(path)}: only {len(x)} stars; the starlight curve needs at least 40')
    limit = sky0 + 0.55 * (np.minimum(np.nanmax(img, axis=(0, 1)), 65535) - sky0)
    ix, iy = x.round().astype(int).clip(2, W - 3), y.round().astype(int).clip(2, H - 3)
    unsat = np.array([(img[b - 2:b + 3, a - 2:a + 3].max((0, 1)) < limit).all() for a, b in zip(ix, iy)])
    alone = cKDTree(np.c_[x, y]).query(np.c_[x, y], k=2)[0][:, 1]
    w0 = [c[2] for c in (centroid(st.mean(2), 8) for _, _, st in _stamps(img, x[20:220], y[20:220], 8)) if c]
    fw0 = 2.3548 * float(np.median(w0)) if w0 else 4.0
    good = unsat & (alone > 3.5 * fw0)
    if good.sum() < 8:
        raise ValueError(f'{os.path.basename(path)}: too few separate, unclipped stars to measure')
    return dict(x=x, y=y, unsat=unsat, alone=alone, good=good, limit=limit, fwhm=fw0)


def stack_kind(path: str) -> Tuple[str, float]:
    """``filter_kind`` of a finished stack, from its header when that holds it (then the colour difference is nan)."""
    hd = fits.getheader(path)
    if hd.get('FILTKIND') in KINDS and hd.get('RAWSTACK', False):
        return hd['FILTKIND'], float('nan')
    img, hd = load_stack(path)
    return filter_kind(img, hd.get('FILTER'), os.path.basename(path))


def filter_kind(img: np.ndarray, name=None, label: str = 'the stack') -> Tuple[str, float]:
    """What was in front of the camera, from the stack's own stars: 'none' (no filter, or one that cuts only UV and
    infrared), 'broadband' (a light-pollution filter), 'narrowband' (dual-band), 'hydrogen' or 'oxygen' (one line), and
    how much the colours of the stars differ (mag). Two narrow bands see hardly any difference between a red star and a
    blue one. *name*, the FILTER header, settles it only when it names a dual-band filter: the Origin
    writes 'Clear' for all."""
    H, W, _ = img.shape
    s = _star_list(label, img, np.median(img[::7, ::7].reshape(-1, 3), 0))
    x, y, fw, good = s['x'], s['y'], s['fwhm'], s['good']
    light = star_light(img, x[good], y[good], fw)
    closed = light < CLOSED * light.max()
    if closed.any():
        return ('oxygen' if closed[0] else 'hydrogen'), 0.0
    ring, m = (max(1.5 * fw, 3.0), 3 * fw, 5 * fw), 5 * fw + 3
    rng = np.random.default_rng(0)
    rx, ry = rng.uniform(m, W - m, 20000), rng.uniform(m, H - m, 20000)
    clear = cKDTree(np.c_[x, y]).query(np.c_[rx, ry])[0] > 4 * fw
    img = np.ascontiguousarray(img)
    e = _empty_sky(aperture_photometry_batch(img, rx[clear][:2000], ry[clear][:2000], *ring)[0])
    cv = starlight_curve(aperture_photometry_batch(img, x, y, *ring)[0], np.cov(e.T), x / W - .5, y / H - .5, good)
    if is_nebula_filter(name) or cv['spread'] < MIN_COLOUR_SPREAD:
        return 'narrowband', cv['spread']
    return filter_of(np.array([cv['beta'][0], 0.0, -1.0])), cv['spread']


def prepare(path: str, degree: int) -> Dict:
    """Channels aligned, equally sharp and sky-subtracted, with the star list."""
    img, hd = load_stack(path)
    H, W, _ = img.shape
    sky0 = np.median(img[::7, ::7].reshape(-1, 3), 0)
    stars = _star_list(path, img, sky0)
    x, y, good, limit, fw0 = (stars[k] for k in ('x', 'y', 'good', 'limit', 'fwhm'))
    light = star_light(img, x[good], y[good], fw0)
    closed = light < CLOSED * light.max()
    if closed.any():                           # noise only: the best channel stands in for alignment and sharpness; the fit skips it
        best = int(np.argmax(light))
        img[..., closed], sky0[closed], limit[closed] = img[..., [best]], sky0[best], limit[best]
    img = register_channels(img, x[good], y[good])
    psf = channel_psfs(img, x[good], y[good])
    k, wider = common_shape(psf)
    img = np.stack([to_sharpness(img[..., i], psf[i], psf[k], wider + 0.5 * np.eye(2)) for i in range(3)], -1)
    keep = np.ones((H, W), bool)
    r = int(round(2.5 * fw0))
    ix, iy = x.round().astype(int).clip(2, W - 3), y.round().astype(int).clip(2, H - 3)
    for a, b in zip(ix, iy):
        keep[max(b - r, 0):b + r + 1, max(a - r, 0):a + r + 1] = False
    sky = np.stack([sky_level(img[..., i], keep, degree) for i in range(3)], -1)
    return dict(path=path, hd=hd, z=img - sky, sky=sky, sky0=sky0, limit=limit, x=x, y=y, unsat=stars['unsat'],
                alone=stars['alone'], keep=keep, good=good, closed=closed)


def _cubic(u, v):
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3], -1)


def _by_star_pattern(base: Dict, other: Dict) -> np.ndarray:
    """3x3 rotation and shift from *base*'s pixels to *other*'s, found from the brightest stars alone."""
    lists = []
    for s in (base, other):
        a = np.zeros(len(s['x']), [('xcentroid', float), ('ycentroid', float), ('flux', float)])
        a['xcentroid'], a['ycentroid'], a['flux'] = s['x'], s['y'], np.arange(len(a), 0, -1)     # brightest first
        lists.append(a)
    for n in (40, 100):
        found = match_rigid_unknown_rotation(*lists, max_stars=n)
        if found is not None:
            return np.asarray(found.params)
    raise ValueError('the stacks have no sky position and their star patterns do not match')


def onto_base(base: Dict, other: Dict) -> np.ndarray:
    """*other*'s channels on *base*'s pixel grid: header WCS (the star pattern without one: same camera, any rotation),
    then a cubic fit on the shared stars."""
    H, W = base['z'].shape[:2]
    wa, wb = WCS(base['hd'], naxis=2), WCS(other['hd'], naxis=2)
    solved = wa.has_celestial and wb.has_celestial
    turn = None if solved else _by_star_pattern(base, other)

    def predict(px, py):
        if solved:
            at = np.stack(wb.all_world2pix(*wa.all_pix2world(px, py, 0), 0), -1)
        else:
            at = np.c_[px, py] @ turn[:2, :2].T + turn[:2, 2]
        return at, _cubic((px - W / 2) / W, (py - H / 2) / H)

    P, D = predict(base['x'], base['y'])
    Q = np.c_[other['x'], other['y']]
    tree, coef, first = cKDTree(Q), np.zeros((10, 2)), base['unsat']
    near = tree.query_ball_point(P[first], 40)
    v = [Q[k] - p for p, k in zip(P[first], near) if k]
    if not v:
        raise ValueError('the stacks do not overlap')
    v = np.concatenate(v)
    h, ex, ey = np.histogram2d(v[:, 0], v[:, 1], bins=40)
    q = np.unravel_index(ndi.gaussian_filter(h, 1).argmax(), h.shape)
    coef[0] = (ex[q[0]] + ex[q[0] + 1]) / 2, (ey[q[1]] + ey[q[1] + 1]) / 2
    for rad in (12, 4, 2, 1.2, 1.0):
        d, i = tree.query(P + D @ coef)
        ok = (d < rad) & first
        if ok.sum() < 20:
            raise ValueError(f'only {ok.sum()} shared stars: are these stacks of the same field?')
        nt = 3 if rad > 4 else 6 if rad > 2 else 10
        coef = np.zeros((10, 2))
        coef[:nt] = np.linalg.lstsq(D[ok][:, :nt], Q[i[ok]] - P[ok], rcond=None)[0]
    d, _ = tree.query(P + D @ coef)
    ok = (d < 1.0) & first
    safe_print(f"  aligned on {ok.sum()} shared stars, rms {np.sqrt(np.mean(d[ok] ** 2) / 2):.2f} px")
    g = 16
    gx, gy = np.meshgrid(np.arange(0, W + g, g, float), np.arange(0, H + g, g, float))
    P, D = predict(gx.ravel(), gy.ravel())
    P = (P + D @ coef).reshape(*gx.shape, 2)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    at = [ndi.map_coordinates(P[..., k], [yy / g, xx / g], order=1) for k in (1, 0)]
    with ThreadPoolExecutor(3) as ex_:
        return np.stack(list(ex_.map(lambda c: ndi.map_coordinates(other['z'][..., c], at, order=3, cval=np.nan),
                                     range(3))), -1).astype(np.float32)


# ------------------------------------------------------------------------------ starlight and the gas
def starlight_curve(f, C, u, v, ok, closed=None) -> Dict:
    """``ln F_c = ln F_G + alpha_c(u, v) + beta_c t`` for every channel that is not *closed*, by least squares with the
    errors of all three fluxes involved (Eddington-style bias otherwise) and rejection of stars off the curve."""
    N, s = f.shape[1], np.sqrt(np.diag(C))
    closed = np.zeros(N, bool) if closed is None else closed
    ok = ok & np.isfinite(f).all(1) & (f[:, ~closed] > 0).all(1) & (f[:, :3] / s[:3] > 12).all(1)
    if ok.sum() < 30:
        raise ValueError(f'only {ok.sum()} usable stars for the starlight curve')
    F, u, v = f[ok].astype(float), u[ok], v[ok]
    t = np.log(F[:, G] / F[:, B])
    noise = np.sqrt(C[G, G] / F[:, G] ** 2 + C[B, B] / F[:, B] ** 2 - 2 * C[G, B] / F[:, G] / F[:, B])
    A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v][:6 if ok.sum() >= 90 else 3], 1)
    beta, alpha = np.zeros(N), np.zeros((N, 6))
    beta[B] = -1.0
    left = []
    for c in range(N):
        if c in (G, B) or closed[c]:
            continue
        Y, C3 = np.log(F[:, c] / F[:, G]), C[np.ix_([c, G, B], [c, G, B])]
        good, extra = np.ones(len(Y), bool), 0.02

        def trial(b):
            J = np.stack([1 / F[:, c], -(1 + b) / F[:, G], b / F[:, B]], 1)
            var = np.einsum('ni,ij,nj->n', J, C3, J) + extra ** 2
            w = 1 / np.sqrt(var[good])
            p = np.linalg.lstsq(A[good] * w[:, None], (Y - b * t)[good] * w, rcond=None)[0]
            r = Y - b * t - A @ p
            return (r * r / var)[good].sum() + np.log(var[good]).sum(), p, r, var

        for it in range(12):
            grid = np.arange(-0.8, 3.01, 0.38)
            b0 = grid[int(np.argmin([trial(b)[0] for b in grid]))]
            b = minimize_scalar(lambda q: trial(q)[0], bounds=(b0 - 0.4, b0 + 0.4), method='bounded',
                                options=dict(xatol=0.004)).x
            _, p, r, var = trial(b)
            extra = float(np.sqrt(max(mad(r[good]) ** 2 - np.median((var - extra ** 2)[good]), 0.004 ** 2)))
            new = np.abs(r) < 3.2 * np.sqrt(var)
            if (new == good).all() and it > 2:
                break
            good = new
        beta[c], alpha[c, :len(p)] = b, p
        left.append(extra)
    return dict(beta=beta, alpha=alpha, t0=float(np.median(t)), lo=float(np.percentile(t, 1)), hi=float(np.percentile(t, 99)),
                n=int(ok.sum()), spread=float(np.sqrt(max(mad(t) ** 2 - np.median(noise) ** 2, 0))) * MAG, left=left)


def solve_pixels(z, C, rho, h, o, t, S, lo, hi) -> List[np.ndarray]:
    """[S, D, H, O] per pixel: the least-squares weights are tabulated in the star colour and the starlight
    (the answer is blind to a small error in either) and looked up in threads."""
    N, cols = z.shape[-1], [h, o]
    ts, Ci, K = np.linspace(lo, hi, 160), np.linalg.inv(C), 2 + len(cols)
    mid = rho(ts[80])
    s0, le = 1 / np.sqrt(mid @ Ci @ mid), np.arange(-1.5, 9.1, 0.25)
    M = np.zeros((len(ts), len(le), K, N), np.float32)
    for i, ti in enumerate(ts):
        A = np.stack([rho(ti), (rho(ti + .01) - rho(ti - .01)) / .02] + cols, 1)
        Q = A.T @ Ci @ A
        for j, e in enumerate(le):
            Qj = Q.copy()
            Qj[1, 1] += 1 / (s0 * 2 ** e * SIGMA_T) ** 2
            M[i, j] = np.linalg.solve(Qj, A.T @ Ci)
    F = M.reshape(-1, K, N)
    H, W = t.shape
    out = np.empty((K, H, W), np.float32)

    def rows(a):
        b = min(a + 48, H)
        i = np.clip(np.rint((t[a:b] - ts[0]) / (ts[1] - ts[0])), 0, len(ts) - 1).astype(np.int32)
        j = np.clip(np.rint((np.log2(np.maximum(S[a:b], 1e-6) / s0) - le[0]) / 0.25), 0, len(le) - 1).astype(np.int32)
        w = F[(i * len(le) + j).ravel()]
        out[:, a:b] = np.einsum('pkc,pc->kp', w, z[a:b].reshape(-1, N)).reshape(K, b - a, W)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(rows, range(0, H, 48)))
    return list(out)


def filter_of(beta: np.ndarray) -> str:
    """What was in front of the camera, from how three channels follow the star colour (their slopes)."""
    spread = beta[1] - beta[2]
    if spread < 0.4:
        return 'narrowband'
    return 'broadband' if (beta[0] - beta[1]) / spread > 1.0 else 'none'


def sensitivity(hd) -> float:
    """The camera's amplification, up to a factor that is the same for every stack of one camera; 0 when unknown.
    ISO counts linearly, the DWARF's GAIN in steps of 0.3 dB (measured: 8.3x from 0 to 60), the Seestar's in 0.1 dB."""
    try:
        if setting_is_not_gain(hd):
            step = 0.1 if 'SEESTAR' in f"{hd.get('INSTRUME')} {hd.get('CREATOR')} {hd.get('TELESCOP')}".upper() else 0.3
            return 10 ** (float(hd['GAIN']) * step / 20)
        iso = str(hd.get('ISO') or hd.get('ISOVALUS') or 0).split(',')      # a stack of several lists them all
        return float(np.mean([float(v) for v in iso]))
    except (KeyError, TypeError, ValueError):
        return 0.0


def line_vectors(stacks: Sequence[Dict], beta: np.ndarray, closed=None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Colour of pure H-alpha and [OIII] light in every channel, relative to BASE's exposure. A filter that keeps red dark
    passes no H-alpha, one that keeps green and blue dark no [OIII]."""
    closed = np.zeros(3 * len(stacks), bool) if closed is None else closed
    iso = [sensitivity(s['hd']) for s in stacks]
    if not all(iso):
        if any(iso):
            safe_print('  Note: not every stack says its ISO or gain; they are taken to have the same')
        iso = [1.0] * len(stacks)
    light = [float(s['hd'].get('EXPTIME') or 1) * i for s, i in zip(stacks, iso)]
    kinds, h, o = [s['hd'].get('FILTKIND') if s['hd'].get('FILTKIND') in CHANNEL_SCALE else filter_of(beta[3 * i:3 * i + 3])
                   for i, s in enumerate(stacks)], [], []
    for exposure, kind, dark in zip(light, kinds, closed.reshape(-1, 3)):
        k = CHANNEL_SCALE[kind] * exposure / light[0]
        h.append(RAW_HYDROGEN * k * THROUGHPUT[kind][0] * (not dark[0]))
        o.append(RAW_OXYGEN * k * THROUGHPUT[kind][1] * (not dark[1:].all()))
    return np.concatenate(h), np.concatenate(o), kinds


def separate(stacks: List[Dict], check: Callable[[], None] = lambda: None) -> Dict:
    """Starlight and line light on the first stack's grid."""
    base = stacks[0]
    if base['closed'].any():
        raise ValueError("the first stack's stars are missing in one colour: it was taken through a narrowband filter. "
                         'Put a stack without one first.')
    H, W, _ = base['z'].shape
    x, y = base['x'], base['y']
    Z = [base['z']]
    for s in stacks[1:]:
        check()
        Z.append(onto_base(base, s))
    edge = np.logical_or.reduce([~np.isfinite(z).all(-1) for z in Z])
    if edge.mean() > 0.9:
        raise ValueError('the stacks hardly overlap')
    good = base['good'] & ~edge[y.astype(int).clip(0, H - 1), x.astype(int).clip(0, W - 1)]
    Z = [np.nan_to_num(z) for z in Z]
    psf = [channel_psfs(z, x[good], y[good]).mean(0) for z in Z]
    k, wider = common_shape(psf)
    Z = [np.stack([to_sharpness(z[..., c], p, psf[k], wider) for c in range(3)], -1) for z, p in zip(Z, psf)]
    psf = [channel_psfs(z, x[good], y[good]).mean(0) for z in Z]
    F = float(max(psf_fwhm(p) for p in psf))
    edge = ndi.binary_dilation(edge, iterations=24) if edge.any() else edge
    keep = base['keep'] & ~edge
    ring = (max(1.5 * F, 3.0), 3 * F, 5 * F)

    def phot(px, py):
        return np.concatenate([aperture_photometry_batch(np.ascontiguousarray(z), px, py, *ring)[0] for z in Z], 1)

    f = phot(x, y)
    rng = np.random.default_rng(0)
    m = 5 * F + 3
    rx, ry = rng.uniform(m, W - m, 30000), rng.uniform(m, H - m, 30000)
    clear = ndi.distance_transform_edt(keep)[ry.astype(int), rx.astype(int)] > 0.6 * ring[0]
    C = np.cov(_empty_sky(phot(rx[clear][:3000], ry[clear][:3000])).T)
    unsat, bright = base['unsat'].copy(), np.zeros((H, W), bool)
    for s, z in zip(stacks, Z):
        over = (z + s['sky0'] > s['limit']).any(-1)
        bright |= over
        near = ndi.maximum_filter(over, 5)
        unsat &= ~near[y.astype(int).clip(0, H - 1), x.astype(int).clip(0, W - 1)]
    closed = np.concatenate([s['closed'] for s in stacks])
    cv = starlight_curve(f, C, x / W - .5, y / H - .5, unsat & good & (base['alone'] > 3 * F), closed)
    if cv['spread'] < MIN_COLOUR_SPREAD:
        raise ValueError(f"the first stack's stars show almost no colour ({cv['spread']:.3f} mag): it was taken through a "
                         'narrowband filter. Put a stack without one first.')
    z = np.concatenate(Z, -1)
    N = z.shape[-1]
    if closed.any():                           # no weight in the fit
        C[closed], C[:, closed] = 0, 0
        C[closed, closed] = 1e8 * np.diag(C).max()
        z[..., closed] = 0
    a0 = cv['alpha'][:, 0].copy()
    X, Y = np.arange(W) / W - .5, np.arange(H)[:, None] / H - .5
    for c in range(N):                         # the flat's colour error: stars across the field share one curve
        _, p1, p2, p3, p4, p5 = cv['alpha'][c]
        if p1 or p2:
            g = np.exp(p1 * X + p2 * Y + p3 * X * X + p4 * X * Y + p5 * Y * Y)
            z[..., c] /= (g / g.mean()).astype(np.float32)
            a0[c] += np.log(g.mean())

    def rho(t):
        return np.exp(a0 + cv['beta'] * t)

    hv, ov, kinds = line_vectors(stacks, cv['beta'], closed)
    Cp, lo, hi = C / (np.pi * ring[0] ** 2) ** 2 * 6, cv['lo'], cv['hi']
    pn = max(mad((z[..., i] - ndi.uniform_filter(z[..., i], 9))[keep][::11]) for i in (G, B))

    def once(zz, Hm, Om, blur, noise):
        g = np.maximum(ndi.gaussian_filter(zz[..., G] - hv[G] * Hm - ov[G] * Om, blur), 0)
        b = np.maximum(ndi.gaussian_filter(zz[..., B] - hv[B] * Hm - ov[B] * Om, blur), 0)
        soft = 2.5 * noise / (np.sqrt(np.pi) * blur) * 1.8       # noise-dominated pixels take the median star colour
        t = np.clip(np.log((g + soft) / (b + soft * np.exp(-cv['t0']))), lo - .12, hi + .05).astype(np.float32)
        r = solve_pixels(zz, Cp, rho, hv, ov, t, g, lo - .15, hi + .1)
        return r[0], r[2], r[3]

    h2, w2 = H // 2, W // 2
    zb = z[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2, N).mean((1, 3))
    Hb = Ob = np.zeros((h2, w2), np.float32)
    for _ in range(2):
        check()
        _, Hb, Ob = once(zb, Hb, Ob, 0.8, 0.7 * pn)
        Hb, Ob = ndi.gaussian_filter(Hb, 0.7), ndi.gaussian_filter(Ob, 0.7)

    def up(a):
        a = np.pad(np.repeat(np.repeat(a, 2, 0), 2, 1), ((0, H - 2 * h2), (0, W - 2 * w2)), mode='edge')
        return ndi.gaussian_filter(a, 1.0)

    check()
    S, Hm, Om = once(z, up(Hb), up(Ob), 1.6, pn)
    bad = edge | (ndi.binary_dilation(bright, iterations=max(int(F), 2)) if bright.any() else bright)
    for i, (a, b) in enumerate(zip(hv[::3], ov[1::3])):
        if not (a and b):
            safe_print(f"  the filter of stack {i + 1} passes no {'oxygen' if a else 'hydrogen'}: that comes from the other stacks")
    safe_print(f"  starlight measured from {cv['n']} stars; {100 * np.median(cv['left']):.1f}% scatter beyond their noise")
    _log.debug("gas layers: filters %s, slopes %s, common sharpness %.1f px", kinds, np.round(cv['beta'], 2), F)
    return dict(H=Hm, O=Om, S=S, z=z, bad=bad, edge=edge, bright=bright & ~edge, keep=keep, C=C, f=f, x=x, y=y, unsat=unsat, fwhm=F, closed=closed,
                hv=hv, ov=ov, curve=cv, kinds=kinds, sky0=np.concatenate([s['sky0'] for s in stacks]))


# ------------------------------------------------------------------------------ the glow of bright stars
def _rings(a: np.ndarray, keep: np.ndarray, x: float, y: float, edges: np.ndarray, sectors: int = 0) -> np.ndarray:
    """Median of *a* in rings round a star (in *sectors* of them when given); NaN where less than a quarter is usable."""
    H, W = a.shape
    R = int(edges[-1]) + 1
    s = np.s_[max(int(y) - R, 0):min(int(y) + R + 1, H), max(int(x) - R, 0):min(int(x) + R + 1, W)]
    dy, dx = np.ogrid[s]
    dy, dx = dy - y, dx - x
    q = np.digitize(np.hypot(dy, dx), edges) - 1
    n, full = len(edges) - 1, np.pi * np.diff(np.square(edges.astype(float)))
    if sectors:
        turn = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors
        q = np.where((q >= 0) & (q < n), q * sectors + turn, -1)
        n, full = n * sectors, np.repeat(full, sectors) / sectors
    ok = keep[s] & (q >= 0) & (q < n)
    v, q = a[s][ok], q[ok]
    order = np.argsort(q, kind='stable')
    parts = np.split(v[order], np.cumsum(np.bincount(q, minlength=n))[:-1])
    return np.array([np.median(p) if len(p) > 0.25 * f else np.nan for p, f in zip(parts, full)])


def _bright_stars(r: Dict) -> np.ndarray:
    """Clipped stars, brightest first: x, y and brightness, the light of the base stack in one ring outside the largest
    clipped disc (their own light is lost, and the ring holds the same share of every star)."""
    lab, n = ndi.label(ndi.binary_dilation(r['bright'], iterations=2))
    if not n:
        return np.empty((0, 3))
    at = np.arange(1, n + 1)
    size, middle = ndi.sum(r['bright'], lab, at), np.array(ndi.center_of_mass(r['bright'], lab, at))
    radius = max(float(np.sqrt(size.max() / np.pi)), r['fwhm'])
    clear, out = ~ndi.binary_dilation(r['bright'], iterations=3) & ~r['edge'], []
    for (y, x), s in zip(middle, size):
        if s >= 6:
            near, _, far = _rings(r['z'][..., G], clear, x, y, np.array([1.6, 2.6, 3.8, 5.5]) * radius)
            if near - far > 0:
                out.append((x, y, near - far))
    return np.array(sorted(out, key=lambda q: -q[2])).reshape(-1, 3)


def star_glow(r: Dict, m: np.ndarray, vec: np.ndarray, stars: np.ndarray) -> Tuple[np.ndarray, int]:
    """What thin cloud or a reflection in the filter adds round bright stars in one stack and not in the other, and how
    many stars it was taken from: it passes for gas in line map *m*. It is round, falls outwards, and is the same for
    every star but for the star's brightness. Gas is not, so without at least three bright stars that agree, or for a
    star that differs from them, nothing is taken away."""
    model, edges = np.zeros_like(m), np.r_[40, np.arange(60, HALO_REACH + 1, 20)]
    keep, mid, c = r['keep'] & ~r['edge'], (edges[1:] + edges[:-1]) / 2, 3 + int(np.argmax(vec[3:6]))
    inner = mid < HALO_REACH / 2

    def level(p):               # the lowest place in the outer half: further out the glow of the next star may come in
        return np.convolve(p, np.ones(3) / 3, 'valid')[len(p) // 2 - 1:].min()

    def profile(a, x, y):
        p = _rings(a, keep, x, y, edges)
        return p - level(p) if np.isfinite(p).all() else None

    def light(p):
        return float(np.average(p[inner], weights=mid[inner]))

    found = []
    for i, (x, y, f) in enumerate(stars):
        if f > 0.15 * stars[0, 2] and all(np.hypot(x - a, y - b) > 0.75 * HALO_REACH for a, b, _ in stars[:i]):
            p = profile(m, x, y)
            if p is not None:
                found.append((i, f, p, light(p) / f))
    if len(found) < 3 or found[0][0] != 0:
        return model, 0
    usual = float(np.median([q[3] for q in found]))
    same = [q for q in found if usual > 0 and usual / HALO_ALIKE < q[3] < usual * HALO_ALIKE]
    if len(same) < max(3, 0.6 * len(found)) or same[0][0] != 0:
        return model, 0
    shape = np.maximum(np.minimum.accumulate(sum(q[2] for q in same) / sum(q[1] for q in same)), 0)
    share = shape[0] * vec[c] / np.exp(r['curve']['alpha'][c, 0] + r['curve']['beta'][c] * r['curve']['t0'])
    if share > HALO_SHARE or shape[0] * stars[0, 2] < 0.25 * SKY_LEFT * r['sky0'][c] / vec[c]:
        return model, 0
    x, y, _ = stars[0]
    around = _rings(m, keep, x, y, np.array([60, HALO_REACH // 2]), 8) - level(_rings(m, keep, x, y, edges))
    if not np.nanmin(around) > 0.4 * np.nanmax(around):               # not round
        return model, 0
    H, W = m.shape
    n = 0
    for x, y, f in stars[stars[:, 2] > 0.03 * stars[0, 2]]:           # the brightest first: a weaker star stands in its glow
        p = profile(m - model, x, y)
        part = 0.0 if p is None else light(p) / (f * light(shape))
        if not 1 / 3 < part < HALO_ALIKE:
            continue
        gy, gx = np.ogrid[max(int(y) - HALO_REACH, 0):min(int(y) + HALO_REACH + 1, H),
                          max(int(x) - HALO_REACH, 0):min(int(x) + HALO_REACH + 1, W)]
        model[gy[0, 0]:gy[-1, 0] + 1, gx[0, 0]:gx[0, -1] + 1] += np.interp(
            np.hypot(gy - y, gx - x), np.r_[mid, HALO_REACH], np.r_[shape, 0], right=0) * min(part, 1) * f
        n += 1
    return model, n


# --------------------------------------------------------------------------------------- clean layers
def _starlet(a: np.ndarray, n: int):
    k, c, out = np.array([1, 4, 6, 4, 1], np.float32) / 16, a, []
    for j in range(n):
        ker = np.zeros(4 * 2 ** j + 1, np.float32)
        ker[::2 ** j] = k
        s = ndi.convolve1d(ndi.convolve1d(c, ker, axis=0, mode='reflect'), ker, axis=1, mode='reflect')
        out.append(c - s)
        c = s
    return out, c


def _fill(a: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Masked pixels from their surroundings, nearest scale first; wide holes (a clipped nebula core) on 8x8 bins."""
    v, w, left = np.where(bad, 0, a).astype(np.float32), (~bad).astype(np.float32), bad.copy()
    out = v.copy()
    for s in (2, 4, 8):
        if not left.any():
            return out
        ws = ndi.gaussian_filter(w, s)
        ok = left & (ws > 0.08)
        out[ok] = ndi.gaussian_filter(v, s)[ok] / ws[ok]
        left &= ~ok
    if left.any() and not bad.all():
        H, W = a.shape
        pad = ((0, -H % 8), (0, -W % 8))
        v, w = (np.pad(q, pad).reshape((H + 7) // 8, 8, (W + 7) // 8, 8).mean((1, 3)) for q in (v, w))
        low, have = np.zeros_like(v), np.zeros(v.shape, bool)
        for s in (1, 2, 4, 8, 16, 32, 64, 128):
            ws = ndi.gaussian_filter(w, s)
            ok = ~have & (ws > 0.08)
            low[ok] = ndi.gaussian_filter(v, s)[ok] / ws[ok]
            have |= ok
            if have.all():
                break
        at = np.nonzero(left)
        out[left] = ndi.map_coordinates(ndi.gaussian_filter(low, 1.0), [(q + .5) / 8 - .5 for q in at], order=1, mode='nearest')
    return out


def gas_share(r: Dict, m: np.ndarray, vec: np.ndarray, c: int) -> np.ndarray:
    """Line light at every detected star as a share of its light in channel *c*: near 0 for a star."""
    F = r['fwhm']
    q = aperture_photometry_batch(np.ascontiguousarray(np.repeat(m[..., None], 3, -1).astype(np.float32)), r['x'], r['y'],
                                  max(1.5 * F, 3.0), 3 * F, 5 * F)[0][:, 0]
    with np.errstate(all='ignore'):
        return np.nan_to_num(q * vec[c] / r['f'][:, c])


def clearest_channel(r: Dict, vec: np.ndarray) -> int:
    """The channel in which a line stands out most from starlight: the stars' leftover is judged there."""
    s = np.sqrt(np.diag(r['C']))
    f = r['f'][r['unsat'] & np.isfinite(r['f']).all(1) & (r['f'][:, :3] / s[:3] > 12).all(1)]
    light = np.median(f / f[:, [G]], axis=0)
    return int(np.argmax(np.where(r['closed'], 0, vec / np.maximum(light, 1e-3))))


def clean_layer(r: Dict, m: np.ndarray, vec: np.ndarray, c: int, compact: bool) -> Tuple[np.ndarray, float]:
    """A line map ready to look at, and its noise per pixel. Leftovers of bright stars are filled and noise is removed scale by scale; where gas is
    found, half of the measured texture stays, all of it where it is strong (a threshold alone leaves blobs and rings).
    Smooth glow must stand out from the unevenness of the sky and from what an error in the star colour can fake.
    *compact* drops smooth light altogether: the blended starlight of a galaxy is not quite the mix of the foreground
    stars and leaves a few per cent of itself."""
    keep, bad = r['keep'], r['bad'].copy()
    if compact:
        m = m - local_level(m, ~bad)
    n0 = mad((m - ndi.uniform_filter(m, 11))[keep][::11])
    s, (H, W) = r['fwhm'] / 2.3548, m.shape
    share = gas_share(r, m, vec, c)
    for xi, yi, fl, q, u in zip(r['x'], r['y'], np.nan_to_num(r['f'][:, c]) / vec[c], share, r['unsat']):
        a = STAR_LEFTOVER * max(fl, 0) / (2 * np.pi * s * s) / max(n0, 1e-9)
        if u and (q > GAS_SHARE or a <= 1):
            continue
        rad = s * np.sqrt(2 * np.log(a)) if a > 1 else 0.0
        rad = rad if u else max(1.3 * rad, 2.6 * r['fwhm'])
        R = int(np.ceil(rad))
        y0, x0 = max(int(round(yi)) - R, 0), max(int(round(xi)) - R, 0)
        gy, gx = np.ogrid[y0:min(int(round(yi)) + R + 1, H), x0:min(int(round(xi)) + R + 1, W)]
        bad[y0:y0 + gy.shape[0], x0:x0 + gx.shape[1]] |= (gy - yi) ** 2 + (gx - xi) ** 2 <= rad * rad
    f = _fill(m, bad)
    planes, d = _starlet(f / n0, 6)
    if not compact:
        S = ndi.zoom(ndi.gaussian_filter(np.maximum(_fill(r['S'], bad), 0)[::8, ::8], 6), (H / len(range(0, H, 8)), W / len(range(0, W, 8))),
                     order=1)[:H, :W]
        dark, quarter = np.percentile(d[~r['edge']][::7], (2, 25))        # 1.38 sigma apart in an uneven sky
        level = min(SKY_LEFT * r['sky0'][c] / vec[c] / n0, UNEVEN * (quarter - dark) / 1.38)
        floor = np.hypot(level, STARLIGHT_LEFT * S / vec[:3].max() / n0)
        d = d * np.clip(np.abs(d) / np.maximum(floor, 1e-9) - 1, 0, 1)
    sky = keep & ~bad
    for w, k in zip(planes, (4.0, 3.5, 3.2, 3.0, 3.0, 3.0)):
        a = np.abs(w) / max(mad(w[sky][::7]), 1e-9)
        a = 0.5 * (a + ndi.uniform_filter(a, 3))
        d = d + w * np.clip((a - 0.7 * k) / (0.6 * k), 0, 1)
    d = d * n0
    here = np.clip(ndi.gaussian_filter(np.abs(d), 4) / n0 - .3, 0, 1)
    soft = ndi.gaussian_filter(f, 1.0)
    sure = np.clip(ndi.gaussian_filter(np.abs(f), 2) / n0 - 1, 0, 1)
    out = d + here * (0.5 + 0.5 * sure) * (soft - d)
    return np.where(r['edge'], 0, out).astype(np.float32), n0


# ------------------------------------------------------------------------------------ files and Phase 4
_SKY_STEP = 8                                 # the sky is stored on every 8th pixel: it varies over hundreds


def layer_paths(stack_path: str) -> Tuple[str, str]:
    stem = os.path.splitext(stack_path)[0]
    return f'{stem}_hydrogen.fits', f'{stem}_oxygen.fits'


def _resample(a: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """*a* (h, w, 3) at *shape*, corners on corners, linear in between."""
    at = np.meshgrid(*(np.linspace(0, n - 1, m) for n, m in zip(a.shape[:2], shape)), indexing='ij')
    return np.stack([ndi.map_coordinates(a[..., c], at, order=1, output=np.float32) for c in range(a.shape[2])], -1)


def make_layers(paths: Sequence[str], galaxy: bool = False, check: Callable[[], None] = lambda: None) -> Dict:
    """Hydrogen and oxygen light on the grid of the first of *paths* (the regular stack), ready to save: ``h`` in the
    units of its red channel, ``o`` in those of its green. *galaxy*: compact gas only, since the smooth starlight of a
    galaxy is not quite the mix of the foreground stars. ``ValueError`` says why the stacks cannot be separated."""
    stacks = []
    for i, p in enumerate(paths):
        check()
        safe_print(f"  Measuring the stars of {os.path.basename(p)}")
        stacks.append(prepare(p, 2 if galaxy else 1))
        if i:
            del stacks[-1]['sky']
    r = separate(stacks, check)
    if 'narrowband' not in r['kinds'][1:] and not r['closed'].any():
        raise ValueError('the same stars look alike in every stack: no dual-band filter among them')
    check()
    hv, ov = r['hv'], r['ov']
    stars = _bright_stars(r)
    for line, vec, name in (('H', hv, 'hydrogen'), ('O', ov, 'oxygen')) if len(stars) >= 3 else ():
        glow, n = star_glow(r, r[line], vec, stars)
        if n:
            r[line] = r[line] - glow
            safe_print(f"  glow round {n} bright stars taken out of the {name}")
    check()
    h, noise = clean_layer(r, r['H'], hv, clearest_channel(r, hv), galaxy)
    check()
    o = clean_layer(r, r['O'], ov, clearest_channel(r, ov), galaxy)[0]
    h, o = np.maximum(h, 0), np.maximum(o, 0)
    if r['edge'].any():                        # no hard line in the picture where the other stack ends
        fade = np.clip(ndi.distance_transform_edt(~r['edge']) / 100, 0, 1).astype(np.float32)
        h, o = h * fade, o * fade
    r.update(h=h * np.float32(hv[0]), o=o * np.float32(ov[1]), h_colour=hv[:3] / hv[0], o_colour=ov[:3] / ov[1],
             picture=gas_picture(h, o, noise), sky=None if galaxy else stacks[0]['sky'], level=float(np.median(stacks[0]['sky0'])),
             hd=stacks[0]['hd'])
    return r


def save_layers(stack_path: str, r: Dict) -> None:
    """The two gas maps beside *stack_path* and the picture of the gas alone. With the first map goes the sky of the
    stack, for a nebula: background extraction would take faint gas for sky. Compact gas in a galaxy is safe from it."""
    h_path, o_path = layer_paths(stack_path)
    for path, m, line, where, colour in ((h_path, r['h'], 'H-alpha', 'red', r['h_colour']),
                                         (o_path, r['o'], '[OIII]+H-beta', 'green', r['o_colour'])):
        hdu = fits.PrimaryHDU(m.astype(np.float32), header=r['hd'])
        for k in ('COLORTYP', 'NAXIS3'):
            hdu.header.remove(k, ignore_missing=True)
        hdu.header['RAWSTACK'] = (False, 'A gas map, not a stack: not for --merge or photometry')
        hdu.header['GASLINE'] = (line, f"gas light, in the stack's {where} channel")
        for c, v in zip('RGB', colour):
            hdu.header[f'GASCOL_{c}'] = (round(float(v), 5), f"its light in the stack's {c}, for 1 here")
        hdus = [hdu]
        if path == h_path and r['sky'] is not None:
            small = _resample(r['sky'], tuple(n // _SKY_STEP + 2 for n in r['sky'].shape[:2]))
            hdu.header['GASLEVEL'] = (round(r['level'], 2), 'flat sky level of the finished picture')
            hdus.append(fits.ImageHDU(np.moveaxis(small, -1, 0), name='SKY'))
        write_fits(fits.HDUList(hdus), path)
        safe_print(f"  ✓ {'Hydrogen' if path == h_path else 'Oxygen'}: {os.path.basename(path)}")
    try:
        from PIL import Image
    except ImportError:
        return
    jpg = os.path.splitext(stack_path)[0] + '_gas.jpg'
    Image.fromarray(r['picture']).save(jpg, quality=93)
    safe_print(f"  ✓ The gas alone: {os.path.basename(jpg)}")


def gas_picture(h: np.ndarray, o: np.ndarray, noise: float) -> np.ndarray:
    """uint8 RGB: hydrogen red, oxygen teal. White is at least 25 times the *noise*, so maps that hold next to nothing
    stay dark."""
    rgb = np.stack([h + .05 * o, .10 * h + .90 * o, .20 * h + .75 * o], -1)
    top = max(float(np.percentile(rgb.max(-1), 99.93)), 25 * noise, 1e-9)
    return (255 * np.arcsinh(8 * np.clip(rgb / top, 0, 1)) / np.arcsinh(8)).astype(np.uint8)


def load_layers(stack_path: str, header, shape, scales=None) -> Optional[Dict]:
    """The gas light that belongs to *stack_path* (its header says ``GASLAYER``), for ``args._gas``; None when it has
    none or its files are gone. *scales*: per-channel factors the stack was multiplied by after it was read."""
    if not header.get('GASLAYER', False):
        return None
    try:
        light, sky, level = 0.0, None, 0.0
        for path in layer_paths(stack_path):
            with fits.open(path) as f:
                hd, m = f[0].header, np.asarray(f[0].data, np.float32)
                if m.shape != tuple(shape[:2]):
                    raise ValueError(f'{os.path.basename(path)} does not match the stack')
                light = light + m[..., None] * np.array([hd[f'GASCOL_{c}'] for c in 'RGB'], np.float32)
                if 'GASLEVEL' in hd:
                    level, sky = float(hd['GASLEVEL']), np.moveaxis(np.asarray(f['SKY'].data, np.float32), 0, -1)
        k = np.asarray(scales if scales is not None else (1, 1, 1), np.float32)
        return dict(light=light * k, sky=None if sky is None else _resample(sky, tuple(shape[:2])) * k, level=np.float32(level))
    except (OSError, KeyError, ValueError) as exc:
        safe_print(f"  Note: the gas maps beside this stack cannot be used ({exc}); finishing it without them")
        return None


def gas_is_on(args) -> bool:
    return (getattr(args, '_gas', None) is not None and float(getattr(args, 'gas_strength', 0) or 0) > 0
            and 'gas' not in (getattr(args, 'skip_step', None) or ()))


def gas_sets_the_sky(args) -> bool:
    """The sky comes off with the gas layers, and the background steps stay out."""
    return gas_is_on(args) and args._gas['sky'] is not None


@contextmanager
def finished_with_gas(stacked: np.ndarray, args):
    """Phase 4's input with the gas added, for as long as Phase 4 runs. For a nebula the measured sky comes off here, and
    the background steps, which would take faint gas for sky, are off for that time."""
    if not gas_is_on(args):
        yield stacked
        return
    gas, k, background = args._gas, float(args.gas_strength), args.background_extraction
    safe_print(f"\n  Gas layers: adding hydrogen and oxygen, strength {k:g}")
    if gas['sky'] is None:
        yield stacked + np.float32(k) * gas['light']
        return
    args.background_extraction = False
    try:
        yield np.maximum(stacked - gas['sky'] + gas['level'] + np.float32(k) * gas['light'], 0)
    finally:
        args.background_extraction = background
