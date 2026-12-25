"""Measurements for the image check-up (``checkup``): numbers only, no judgement.

``src/checkup.py`` turns them into findings. Everything works on one picture, (H, W, 3) float32 on
a 0..65535 scale, with row 0 at the top as the report shows it. ``finished`` pictures (JPEG, PNG,
anything stretched) and linear stacks share the star and sky measurements; clipping, bloat and
grain are read on the display scale and mean something only for a finished picture.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

_log = logging.getLogger("originstack")

FULL = 65535.0
LEVEL = FULL / 255.0          # one 8-bit display level
MIN_STARS = 30                # below this the star checks say they could not measure
MIN_CELL_STARS = 5
_MAX_STARS = 1500
_BIN_ABOVE = 6.0              # px FWHM: bin 2x2 above this (the detector looks for small stars)
_MORE_STRETCHED = 0.2          # rise of the shared elongation that rejects the finer measurement


def bin2(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w]
    return 0.25 * (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2])


def trim_border(rgb: np.ndarray) -> Tuple[int, int, int, int]:
    """(top, bottom, left, right) of the picture inside a flat frame (a black border left by
    stacking or added to a finished picture): rows and columns that hold one value only."""
    lum = rgb[..., 1]
    # up to 1% of a border line may differ (JPEG noise, a rotated corner)
    lo, hi = np.percentile(lum, [1, 99], axis=1)
    rows = np.flatnonzero(hi - lo > 2 * LEVEL * 1e-3 + 1e-6)
    lo, hi = np.percentile(lum, [1, 99], axis=0)
    cols = np.flatnonzero(hi - lo > 2 * LEVEL * 1e-3 + 1e-6)
    H, W = lum.shape
    if rows.size < H // 2 or cols.size < W // 2:
        return 0, H, 0, W
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


# ---------------------------------------------------------------------------
# Stars
# ---------------------------------------------------------------------------

def star_shapes(lum: np.ndarray, ys: np.ndarray, xs: np.ndarray, half: int = 10
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fwhm, e1, e2) of each star from adaptive Gaussian-weighted second moments, as
    ``psf_field.star_fwhm`` but with the full 2x2 matrix and all stars at once. ``e1``/``e2`` are
    (a^2-b^2)/(a^2+b^2) times cos/sin of twice the position angle (x right, y down). NaN where a
    stamp leaves the frame or does not converge."""
    H, W = lum.shape
    n = len(ys)
    out = np.full((3, n), np.nan)
    iy, ix = np.rint(ys).astype(int), np.rint(xs).astype(int)
    ok = (iy >= half) & (ix >= half) & (iy < H - half) & (ix < W - half)
    idx = np.flatnonzero(ok)
    if not idx.size:
        return out[0], out[1], out[2]
    off = np.arange(-half, half + 1)
    st = lum[(iy[idx, None] + off)[:, :, None], (ix[idx, None] + off)[:, None, :]].astype(np.float64)
    ring = np.concatenate([st[:, 0], st[:, -1], st[:, 1:-1, 0], st[:, 1:-1, -1]], axis=1)
    st -= np.median(ring, axis=1)[:, None, None]
    yy, xx = np.meshgrid(off.astype(float), off.astype(float), indexing='ij')
    m = len(idx)
    cy, cx, v = np.zeros(m), np.zeros(m), np.full(m, 1.8 ** 2)
    good = np.ones(m, bool)
    sxx = syy = sxy = np.full(m, np.nan)
    with np.errstate(all='ignore'):
        for _ in range(12):
            dy = yy[None] - cy[:, None, None]
            dx = xx[None] - cx[:, None, None]
            w = st * np.exp(-(dy * dy + dx * dx) / (2 * v[:, None, None]))
            tot = w.sum((1, 2))
            my, mx = (w * dy).sum((1, 2)) / tot, (w * dx).sum((1, 2)) / tot
            mxx = (w * dx * dx).sum((1, 2)) / tot - mx * mx
            myy = (w * dy * dy).sum((1, 2)) / tot - my * my
            mxy = (w * dx * dy).sum((1, 2)) / tot - mx * my
            det = mxx * myy - mxy * mxy
            # the star's own matrix: inverse(inverse(measured) - inverse(window))
            a, b, c = myy / det - 1 / v, mxx / det - 1 / v, -mxy / det
            d = a * b - c * c
            sxx, syy, sxy = b / d, a / d, -c / d
            nv = 0.5 * (sxx + syy)
            good &= (np.isfinite(nv) & (tot > 0) & (a > 0) & (b > 0) & (d > 0) & (nv > 0.2)
                     & (nv < (half / 1.5) ** 2) & (np.hypot(cy + my, cx + mx) < half / 2))
            cy, cx = np.where(good, cy + my, 0.0), np.where(good, cx + mx, 0.0)
            v = np.where(good, nv, 3.0)
        fw = 2.3548 * np.sqrt(nv)
        e1, e2 = (sxx - syy) / (sxx + syy), 2 * sxy / (sxx + syy)
    out[0, idx[good]], out[1, idx[good]], out[2, idx[good]] = fw[good], e1[good], e2[good]
    return out[0], out[1], out[2]


def axis_ratio(e: float) -> float:
    """b/a of an ellipse with (a^2-b^2)/(a^2+b^2) = ``e``."""
    e = min(max(float(e), 0.0), 0.999)
    return math.sqrt((1 - e) / (1 + e))


def measure_stars(lum: np.ndarray, sigma: float, finished: bool) -> Optional[Dict[str, Any]]:
    """Star catalogue with shapes: positions in full-resolution pixels, ``fwhm``, ``e1``, ``e2``,
    ``peak`` (above the sky). None with fewer than ``MIN_STARS`` measurable stars.

    Wide stars are measured on a 2x2 binned picture. So are trailed ones: the detector splits a long
    star into pieces and what is left to measure is specks. Binning can only make stars rounder, so
    when they come out clearly more stretched one step coarser, the finer step measured the wrong
    things (M31 2026-12-13, JPEG: 1.27 times as long as wide at full size, 3.5 binned 4x4, 3.7 in
    the linear stack; over 76 other finished pictures the elongation rose by at most 0.12)."""
    from src.quality import detect_stars_auto
    img, scale, best = lum, 1, None
    for _ in range(3):
        cat = _shapes_at(img, detect_stars_auto(img, sigma, background=float(np.median(img))),
                         finished)
        settled = best is not None and np.median(best['fwhm']) <= _BIN_ABOVE
        if settled and (cat is None or _shared_stretch(cat) < _shared_stretch(best) + _MORE_STRETCHED):
            break
        if cat is not None:
            cat['scale'] = scale
            best = cat
        if min(img.shape) < 600:
            break
        img, scale = bin2(img), scale * 2
    if best is None:
        return None
    s = best['scale']
    for k in ('x', 'y'):
        best[k] = best[k] * s + (s - 1) / 2.0
    best['fwhm'] = best['fwhm'] * s
    return best


def _shared_stretch(cat: Dict[str, Any]) -> float:
    return math.hypot(float(np.median(cat['e1'])), float(np.median(cat['e2'])))


def _shapes_at(img: np.ndarray, src, finished: bool) -> Optional[Dict[str, Any]]:
    from src.background import _pixel_noise_sigma
    if src is None or len(src) < MIN_STARS:
        return None
    H, W = img.shape
    ys, xs = np.asarray(src['ycentroid'], float), np.asarray(src['xcentroid'], float)
    iy, ix = np.clip(np.rint(ys).astype(int), 0, H - 1), np.clip(np.rint(xs).astype(int), 0, W - 1)
    sig = max(float(_pixel_noise_sigma(img)), 1e-9)
    local = ndimage.median_filter(img[::8, ::8], size=5)
    sky = local[np.minimum(iy // 8, local.shape[0] - 1), np.minimum(ix // 8, local.shape[1] - 1)]
    peak = img[iy, ix] - sky
    top = 0.85 * FULL if finished else 0.7 * float(np.percentile(img, 99.995))
    from scipy.spatial import cKDTree
    near = cKDTree(np.c_[ys, xs]).query(np.c_[ys, xs], k=2)[0][:, 1]
    for snr in (25.0, 12.0):
        floor = max(snr * sig, 6 * LEVEL if finished else 0.0)
        use = np.flatnonzero((peak > floor) & (img[iy, ix] < top) & (near > 8))
        if use.size >= MIN_STARS:
            break
    if use.size < MIN_STARS:
        return None
    if use.size > _MAX_STARS:
        use = np.random.default_rng(0).choice(use, _MAX_STARS, replace=False)
    f, e1, e2 = star_shapes(img, ys[use], xs[use])
    ok = np.isfinite(f) & (np.hypot(e1, e2) < 0.9)
    if ok.sum() < MIN_STARS:
        return None
    med = np.median(f[ok])
    mad = max(1.4826 * np.median(np.abs(f[ok] - med)), 0.05 * med)
    ok &= np.abs(f - med) < 5 * mad                # galaxies, doubles, leftover hot pixels
    if ok.sum() < MIN_STARS:
        return None
    u = use[ok]
    return {'x': xs[u], 'y': ys[u], 'fwhm': f[ok], 'e1': e1[ok], 'e2': e2[ok], 'peak': peak[u],
            'n_detected': len(src), 'n': int(ok.sum())}


def _robust_fit(A: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Least squares with 3-MAD clipping: (coefficients, their standard errors)."""
    ok = np.isfinite(y)
    for _ in range(6):
        c = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]
        r = y - A @ c
        s = max(1.4826 * float(np.median(np.abs(r[ok] - np.median(r[ok])))), 1e-9)
        new = np.isfinite(y) & (np.abs(r) < 3 * s)
        if new.sum() < A.shape[1] + 5 or np.array_equal(new, ok):
            break
        ok = new
    cov = np.linalg.pinv(A[ok].T @ A[ok]) * float(np.var(r[ok]))
    return c, np.sqrt(np.maximum(np.diag(cov), 0))


def field_shape(st: Dict[str, Any], shape: Tuple[int, int]) -> Dict[str, Any]:
    """How star width and roundness change over the field: a 3x3 table and a fit.

    ``side``: width change from one side to the other as a fraction of the middle's width, with the
    direction it widens (x right, y down); ``corner``: the extra width at the corners that no tilt
    explains; ``stretch``: the elongation all stars share (``ratio`` = b/a, ``angle`` of the long
    axis, degrees up from the right); ``radial``: extra elongation at the edge pointing at the
    centre (positive) or along the edge (negative). Each comes with its ``*_snr``."""
    H, W = shape
    X, Y = (st['x'] - W / 2.0) / (W / 2.0), (st['y'] - H / 2.0) / (H / 2.0)
    R2 = (X ** 2 + Y ** 2) / 2.0                              # 1 at the corners
    f, e1, e2 = st['fwhm'], st['e1'], st['e2']
    A = np.column_stack([np.ones_like(X), X, Y, R2])
    c, se = _robust_fit(A, f)
    base = max(float(c[0]), 0.3 * float(np.median(f)))
    g = math.hypot(c[1], c[2])
    # tilt shows from one corner to the opposite one, or one side to the other
    end = 2 * (abs(c[1]) + abs(c[2])) if min(abs(c[1]), abs(c[2])) > 0.4 * g else 2 * g
    out: Dict[str, Any] = {
        'fwhm': float(np.median(f)), 'n': int(st['n']),
        'side': end / base, 'side_snr': g / max(math.hypot(se[1], se[2]) / math.sqrt(2), 1e-9),
        'side_dx': float(c[1] / g) if g else 0.0, 'side_dy': float(c[2] / g) if g else 0.0,
        'corner': float(c[3]) / base, 'corner_snr': float(c[3] / max(se[3], 1e-9)),
    }
    # elongation: shared part, and the part pointing at / around the centre at the edge
    phi = np.arctan2(Y * H, X * W)
    er = e1 * np.cos(2 * phi) + e2 * np.sin(2 * phi)
    B1 = np.column_stack([np.ones_like(X), R2 * np.cos(2 * phi)])
    B2 = np.column_stack([np.ones_like(X), R2 * np.sin(2 * phi)])
    (c1, s1), (c2, s2) = _robust_fit(B1, e1), _robust_fit(B2, e2)
    m = math.hypot(c1[0], c2[0])
    out['stretch'] = m
    out['stretch_snr'] = m / max(math.hypot(s1[0], s2[0]) / math.sqrt(2), 1e-9)
    out['ratio'] = axis_ratio(m)
    out['angle'] = (-math.degrees(0.5 * math.atan2(c2[0], c1[0]))) % 180.0      # y down -> up
    w1, w2 = 1 / max(s1[1], 1e-9) ** 2, 1 / max(s2[1], 1e-9) ** 2
    out['radial'] = float((c1[1] * w1 + c2[1] * w2) / (w1 + w2))
    out['radial_snr'] = float(abs(out['radial']) * math.sqrt(w1 + w2))
    out['e_radial_edge'] = float(np.median(er[R2 > 0.5])) if (R2 > 0.5).sum() > 8 else 0.0
    gx, gy = np.minimum((X + 1) * 1.5, 2.999).astype(int), np.minimum((Y + 1) * 1.5, 2.999).astype(int)
    fw, ro, cnt = np.full((3, 3), np.nan), np.full((3, 3), np.nan), np.zeros((3, 3), int)
    for i in range(3):
        for j in range(3):
            k = (gy == i) & (gx == j)
            cnt[i, j] = k.sum()
            if cnt[i, j] >= MIN_CELL_STARS:
                fw[i, j] = np.median(f[k])
                ro[i, j] = axis_ratio(math.hypot(np.median(e1[k]), np.median(e2[k])))
    out['fwhm_grid'], out['ratio_grid'], out['count_grid'] = fw, ro, cnt
    return out


def width_growth(st: Dict[str, Any]) -> float:
    """Width of the brightest third of the measured stars over the faintest third. A linear image
    gives every star one width (1.0); a stretch lifts the wings, so bright stars come out wider."""
    o = np.argsort(st['peak'])
    k = max(len(o) // 3, 8)
    return float(np.median(st['fwhm'][o[-k:]]) / np.median(st['fwhm'][o[:k]]))


# ---------------------------------------------------------------------------
# Sky
# ---------------------------------------------------------------------------

def sky_blocks(rgb: np.ndarray, n: int = 32) -> Dict[str, Any]:
    """The picture as blocks (``n`` along the long side): each channel's median, and which blocks
    are sky. Sky is decided by fitting a quadratic surface and dropping what stands above it, so a
    galaxy or a nebula patch leaves the fit; a nebula that fills the frame cannot be told from a
    gradient this way, which ``object_frac`` and the caller's wording allow for."""
    H, W = rgb.shape[:2]
    b = max(int(math.ceil(max(H, W) / n)), 8)
    ny, nx = H // b, W // b
    oy, ox = (H - ny * b) // 2, (W - nx * b) // 2
    step = max(b // 32, 1)
    a = rgb[oy:oy + ny * b, ox:ox + nx * b]
    a = a.reshape(ny, b, nx, b, 3)[:, ::step, :, ::step]
    med = np.median(a.transpose(0, 2, 1, 3, 4).reshape(ny, nx, -1, 3), axis=2).astype(np.float64)
    lum = med.mean(axis=2)
    yy, xx = np.mgrid[0:ny, 0:nx]
    X, Y = (xx + 0.5) / nx * 2 - 1, (yy + 0.5) / ny * 2 - 1
    A = np.column_stack([np.ones(ny * nx), X.ravel(), Y.ravel(), (X * Y).ravel(),
                         (X ** 2).ravel(), (Y ** 2).ravel()])
    z = lum.ravel()
    keep = z <= np.percentile(z, 90)
    for _ in range(12):
        c = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        r = z - A @ c
        mid = float(np.median(r[keep]))
        below = r[keep][r[keep] < mid]           # empty for a sky at one value (pure black)
        s = max(1.4826 * float(np.median(mid - below)) if below.size else 0.0, 1e-6 * LEVEL)
        new = (r < 2.5 * s) & (r > -4 * s)
        if new.sum() < 0.15 * z.size or np.array_equal(new, keep):
            break
        keep = new
    return {'med': med, 'lum': lum, 'keep': keep.reshape(ny, nx), 'A': A, 'block': b,
            'origin': (oy, ox), 'object_frac': float(1 - keep.mean())}


def sky_gradient(bl: Dict[str, Any]) -> Dict[str, Any]:
    """Brightness slope of the sky blocks: a plane per channel. ``pv`` = brightest minus darkest
    edge of the brightness plane, ``dx``/``dy`` the direction it brightens, ``colour_pv`` = the
    largest slope left in one channel against the mean of the three."""
    ny, nx = bl['lum'].shape
    A = bl['A'][:, :3]
    keep = bl['keep'].ravel()
    lim = 1 - 1.0 / max(nx, ny)

    def plane(z):
        c = np.linalg.lstsq(A[keep], z.ravel()[keep], rcond=None)[0]
        return c, 2 * lim * (abs(c[1]) + abs(c[2]))
    c, pv = plane(bl['lum'])
    g = math.hypot(c[1], c[2])
    smooth = bl['A'] @ np.linalg.lstsq(bl['A'][keep], bl['lum'].ravel()[keep], rcond=None)[0]
    col = [plane(bl['med'][..., k] - bl['lum']) for k in range(3)]
    k = int(np.argmax([p for _, p in col]))
    # How much of the unevenness a smooth slope accounts for, over all but the brightest tenth of
    # the blocks: near 1 for a gradient, low when nebulosity makes the sky uneven
    z = bl['lum'].ravel()
    m = z <= np.percentile(z, 90)
    var = float(np.var(z[m]))
    r = z[m] - (bl['A'][m] @ np.linalg.lstsq(bl['A'][m], z[m], rcond=None)[0])
    return {'pv': float(pv), 'explained': 1 - float(np.var(r)) / var if var > 0 else 0.0, 'dx': float(c[1] / g) if g else 0.0,
            'dy': float(c[2] / g) if g else 0.0,
            'pv_curved': float(np.ptp(smooth[keep])),
            'colour_pv': float(col[k][1]), 'colour_channel': 'RGB'[k],
            'object_frac': bl['object_frac']}


def _dark_blocks(bl: Dict[str, Any]) -> np.ndarray:
    """The darker half of the sky blocks: the emptiest sky there is."""
    lum, keep = bl['lum'], bl['keep']
    return keep & (lum <= np.median(lum[keep]))


def sky_level(rgb: np.ndarray, bl: Dict[str, Any]) -> Dict[str, Any]:
    """Colour and grain of the darkest sky: the channel medians, and the pixel noise of the
    brightness (MAD against an 8 px blur, inside those blocks)."""
    from src.background import _gaussian_blur
    m = _dark_blocks(bl)
    sky = [float(np.median(bl['med'][..., k][m])) for k in range(3)]
    lum = rgb.mean(axis=2, dtype=np.float32)
    hp = lum - _gaussian_blur(np.ascontiguousarray(lum), 8.0)
    b, (oy, ox) = bl['block'], bl['origin']
    s = []
    for i, j in np.argwhere(m):
        t = hp[oy + i * b:oy + (i + 1) * b:2, ox + j * b:ox + (j + 1) * b:2]
        s.append(1.4826 * float(np.median(np.abs(t - np.median(t)))))
    return {'rgb': sky, 'noise': float(np.median(s)) if s else 0.0}


# ---------------------------------------------------------------------------
# Display-scale checks (finished pictures)
# ---------------------------------------------------------------------------

def clipping(rgb: np.ndarray) -> Dict[str, Any]:
    """Pixels at the ends of the scale. ``white_area`` is the largest burnt patch, in fractions of
    the frame, with its centre: many small burnt star cores are normal, one large patch is a lost
    galaxy core or nebula. ``black`` = share of pixels with every channel at black, ``black_any`` =
    with at least one."""
    lo, hi = 1.0 * LEVEL, 253.5 * LEVEL
    white = (rgb >= hi).all(axis=2)
    lab, n = ndimage.label(white)
    out = {'white': float(white.mean()), 'black': float((rgb < lo).all(axis=2).mean()),
           'black_any': float((rgb < lo).any(axis=2).mean()), 'white_area': 0.0, 'white_at': None}
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        k = int(np.argmax(sizes)) + 1
        sl = ndimage.find_objects(lab)[k - 1]
        out['white_area'] = float(sizes[k - 1] / white.size)
        out['white_px'] = int(sizes[k - 1])
        out['white_at'] = ((sl[1].start + sl[1].stop) / 2.0, (sl[0].start + sl[0].stop) / 2.0)
    return out


def bloat(lum: np.ndarray, fwhm: float) -> Optional[Dict[str, Any]]:
    """Size of the bright stars' discs against the picture's sharpness: the diameter at half white
    of the 5th-25th largest round bright spots, over the width of its ordinary stars, and the share
    of the frame those discs cover."""
    lab, n = ndimage.label(lum > 0.5 * FULL)
    if n < 10:
        return None
    area = np.bincount(lab.ravel())[1:].astype(float)
    sl = ndimage.find_objects(lab)
    keep: List[Tuple[float, float, float]] = []
    for k in np.argsort(-area)[:400]:
        s = sl[k]
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
        # round and filled: a star disc fills pi/4 of its box; nebula and galaxies do not
        if max(h, w) > 1.4 * min(h, w) + 1 or area[k] < 0.6 * h * w or max(h, w) > 0.08 * max(lum.shape):
            continue
        keep.append((2 * math.sqrt(area[k] / math.pi), (s[1].start + s[1].stop) / 2.0,
                     (s[0].start + s[0].stop) / 2.0))
    if len(keep) < 10:
        return None
    d = np.array([k[0] for k in keep])
    big = d[4:25]
    return {'disc': float(np.median(big)), 'ratio': float(np.median(big) / max(fwhm, 1.0)),
            'cover': float((d ** 2).sum() * math.pi / 4 / lum.size), 'n': len(keep),
            'at': [k[1:] for k in keep[:12]]}
