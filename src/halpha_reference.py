"""Survey references for background extraction: H-alpha (``--config dbe_halpha_reference=true``) and
dust (``--config dbe_dust_reference=true``).

DBE cannot tell a faint nebula that fills the frame from a sky gradient: both are large and
smooth, and the surface it fits takes both. The all-sky H-alpha composite of Finkbeiner (2003;
VTSS + SHASSA + WHAM, 6 arcmin FWHM, Rayleigh) knows where the emission is. Here the map is
resampled onto the stack's grid, its scale to each channel is fitted on the image's own block
medians together with a quadratic surface (the gradient), and the scaled map is taken out of
the image before DBE runs and put back afterwards, so DBE never sees -- and never removes --
that part of the nebula. This is the idea of PixInsight's MultiscaleGradientCorrection with a
public reference instead of the MARS survey.

The map is coarse (6.9 arcmin pixels: ~280 px of an Origin frame), so it only carries the
nebula's low-order shape; finer structure is still DBE's own masks' job. It declines (plain
DBE) when the field has no emission to speak of, when the map's shape over the field is itself
close to a quadratic surface (the scale is then not measurable: Flaming Star), or when the
image does not follow the map.

Measured on two nights of NGC 2244 (tools/eval_background_nights.py ``--method dbe dbe_ref``):
night-to-night mismatch 0.351 -> 0.199 sky sigma, target light kept 0.21 -> 0.42; the Eagle
Nebula 0.339 -> 0.221, kept 0.36 -> 0.76.

The map (12.6 MB, NASA LAMBDA) is downloaded once into the star index folder;
``$ORIGINSTACK_HALPHA_MAP`` points at a copy elsewhere.

**Dust.** Reflection nebulae and cirrus shine by starlight that dust scatters, which H-alpha does not
show; the same dust glows in the far infrared. ``dbe_dust_reference`` does the above with the IRIS
100 um map (Miville-Deschenes & Lagache 2005, 4.3 arcmin, MJy/sr; 50 MB, ``$ORIGINSTACK_DUST_MAP``).
With both settings on, the two maps are fitted together (``fit_maps``). Each map has its own gates.
Measurements: dev-notes/research-2026-12.md #14.
"""
from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import numpy as np

_log = logging.getLogger('originstack')

MAP_NAME = 'lambda_halpha_fwhm06_0512.fits'
MAP_URL = 'https://lambda.gsfc.nasa.gov/data/foregrounds/halpha/' + MAP_NAME
MAP_BYTES = 12_594_240
HEALPIX_PIXEL_ARCMIN = 6.87          # nside 512
DUST_NAME = 'IRIS_nohole_4_1024.fits'
DUST_URL = 'https://lambda.gsfc.nasa.gov/data/foregrounds/iris/' + DUST_NAME
DUST_BYTES = 50_339_520
DUST_PIXEL_ARCMIN = 3.44             # nside 1024
MIN_CONTRAST_DUST = 3.0              # MJy/sr, 5th-95th percentile over the field: below, no dust to see
BLOCK = 64                           # px; the fit runs on block medians
MIN_CONTRAST_R = 20.0                # Rayleigh, 5th-95th percentile over the field: below, no nebula
MIN_INDEPENDENT = 0.25               # share of the map's spread a quadratic surface cannot follow
MIN_PARTIAL_CORR = 0.30              # image vs map, both with the quadratic surface fitted out

# ICRS (J2000) -> Galactic rotation (Hipparcos definition, ESA 1997 vol. 1 eq. 1.5.11)
_TO_GALACTIC = np.array([
    [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
    [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
    [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])

_map_cache: dict = {}


def _spread_bits(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.int64) & 0xFFFFFFFF
    v = (v | (v << 16)) & 0x0000FFFF0000FFFF
    v = (v | (v << 8)) & 0x00FF00FF00FF00FF
    v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0F
    v = (v | (v << 2)) & 0x3333333333333333
    v = (v | (v << 1)) & 0x5555555555555555
    return v


def ang2pix_nest(nside: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """HEALPix NESTED pixel of colatitude ``theta`` and longitude ``phi`` (radians); ``nside``
    a power of two. Gorski et al. 2005, as healpy's ``ang2pix(nest=True)``."""
    theta = np.asarray(theta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    z = np.cos(theta)
    za = np.abs(z)
    tt = np.mod(phi, 2.0 * np.pi) / (0.5 * np.pi)            # [0, 4)
    # equatorial belt
    t1 = nside * (0.5 + tt)
    t2 = nside * z * 0.75
    jp = np.floor(t1 - t2).astype(np.int64)
    jm = np.floor(t1 + t2).astype(np.int64)
    ifp, ifm = jp // nside, jm // nside
    f_eq = np.where(ifp == ifm, (ifp & 3) + 4, np.where(ifp < ifm, ifp & 3, (ifm & 3) + 8))
    ix_eq = jm & (nside - 1)
    iy_eq = nside - (jp & (nside - 1)) - 1
    # polar caps
    ntt = np.minimum(tt.astype(np.int64), 3)
    tp = tt - ntt
    tmp = nside * np.sqrt(3.0 * (1.0 - za))
    jp2 = np.minimum((tp * tmp).astype(np.int64), nside - 1)
    jm2 = np.minimum(((1.0 - tp) * tmp).astype(np.int64), nside - 1)
    north = z >= 0
    f_pol = np.where(north, ntt, ntt + 8)
    ix_pol = np.where(north, nside - jm2 - 1, jp2)
    iy_pol = np.where(north, nside - jp2 - 1, jm2)
    eq = za <= 2.0 / 3.0
    face = np.where(eq, f_eq, f_pol)
    ix = np.where(eq, ix_eq, ix_pol)
    iy = np.where(eq, iy_eq, iy_pol)
    return face * nside * nside + _spread_bits(ix) + 2 * _spread_bits(iy)


def ang2pix_ring(nside: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """HEALPix RING pixel of colatitude ``theta`` and longitude ``phi`` (radians). Gorski et al.
    2005, as healpy's ``ang2pix(nest=False)``."""
    z = np.cos(np.asarray(theta, dtype=np.float64))
    za = np.abs(z)
    tt = np.mod(np.asarray(phi, dtype=np.float64), 2.0 * np.pi) / (0.5 * np.pi)
    ncap = 2 * nside * (nside - 1)
    # equatorial belt
    t1 = nside * (0.5 + tt)
    t2 = nside * z * 0.75
    jp = np.floor(t1 - t2).astype(np.int64)
    jm = np.floor(t1 + t2).astype(np.int64)
    ir = nside + 1 + jp - jm
    ip = np.mod((jp + jm - nside + 1 - (ir & 1) + 1) // 2, 4 * nside)
    p_eq = ncap + (ir - 1) * 4 * nside + ip
    # polar caps
    tp = tt - np.floor(tt)
    tmp = nside * np.sqrt(3.0 * (1.0 - za))
    ir = (tp * tmp).astype(np.int64) + ((1.0 - tp) * tmp).astype(np.int64) + 1
    ip = np.mod((tt * ir).astype(np.int64), 4 * ir)
    p_pol = np.where(z >= 0, 2 * ir * (ir - 1) + ip, 12 * nside * nside - 2 * ir * (ir + 1) + ip)
    return np.where(za <= 2.0 / 3.0, p_eq, p_pol)


def icrs_to_galactic(ra_deg: np.ndarray, dec_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Galactic ``(l, b)`` in radians of ICRS positions in degrees (a fixed rotation)."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    v = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)
    g = v @ _TO_GALACTIC.T
    return np.arctan2(g[..., 1], g[..., 0]), np.arcsin(np.clip(g[..., 2], -1.0, 1.0))


def map_path() -> str:
    env = os.environ.get('ORIGINSTACK_HALPHA_MAP')
    if env:
        return env
    from src.local_solve import star_index_dir
    return os.path.join(star_index_dir(), 'halpha', MAP_NAME)


def dust_map_path() -> str:
    env = os.environ.get('ORIGINSTACK_DUST_MAP')
    if env:
        return env
    from src.local_solve import star_index_dir
    return os.path.join(star_index_dir(), 'dust', DUST_NAME)


def load_dust_map(download: bool = True) -> Optional[np.ndarray]:
    """The IRIS 100 um map as a float32 RING HEALPix array (MJy/sr, Galactic), or None."""
    return load_map(dust_map_path(), download, label='dust', url=DUST_URL, size=DUST_BYTES,
                    ordering='RING')


def load_map(path: Optional[str] = None, download: bool = True, *, label: str = 'H-alpha',
             url: str = MAP_URL, size: int = MAP_BYTES, ordering: str = 'NESTED'
             ) -> Optional[np.ndarray]:
    """The H-alpha map (or the one the keywords describe) as a float32 HEALPix array, or None when it is
    not on disk and cannot be fetched (``--offline``, no network). Read once per process."""
    path = path or map_path()
    m = _map_cache.get(path)
    if m is not None:
        return m
    if not os.path.exists(path):
        if not download:
            return None
        try:
            from src.net_query import fetch_sky_map
            fetch_sky_map(url, path, size)
        except Exception as e:
            _log.debug("%s map download failed", label, exc_info=True)
            from src.utils import safe_print
            safe_print(f"    {label} reference map not available ({e})")
            return None
    try:
        from src import fits_file as fits
        with fits.open(path, memmap=False) as hdul:
            hdr = hdul[1].header
            if str(hdr.get('ORDERING', '')).strip().upper() != ordering:
                raise ValueError(f'not a {ordering} HEALPix table')
            m = np.asarray(hdul[1].data.field(0), dtype=np.float32).ravel()
        nside = int(round(np.sqrt(m.size / 12.0)))
        if 12 * nside * nside != m.size or nside & (nside - 1):
            raise ValueError(f'{m.size} pixels is not a HEALPix map')
    except Exception as e:
        _log.debug("%s map unreadable", label, exc_info=True)
        from src.utils import safe_print
        safe_print(f"    {label} reference map unreadable ({e})")
        return None
    _map_cache[path] = m
    return m


def halpha_at(hmap: np.ndarray, ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Map value (Rayleigh) at ICRS positions: the HEALPix pixel each falls in."""
    nside = int(round(np.sqrt(hmap.size / 12.0)))
    lon, lat = icrs_to_galactic(ra_deg, dec_deg)
    return hmap[ang2pix_nest(nside, 0.5 * np.pi - lat, lon)]


def dust_at(dmap: np.ndarray, ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Dust map value (MJy/sr) at ICRS positions: the HEALPix pixel each falls in."""
    nside = int(round(np.sqrt(dmap.size / 12.0)))
    lon, lat = icrs_to_galactic(ra_deg, dec_deg)
    return dmap[ang2pix_ring(nside, 0.5 * np.pi - lat, lon)]


def field_map(hmap: np.ndarray, header, shape: Tuple[int, int], step: int = 32,
              lookup=halpha_at, pixel_arcmin: float = HEALPIX_PIXEL_ARCMIN) -> Optional[np.ndarray]:
    """The map on the stack's pixel grid (H, W) float32, or None without a celestial WCS.
    Sampled every ``step`` px, smoothed by about half a map pixel (the lookup is
    nearest-pixel) and interpolated linearly."""
    from scipy import ndimage

    from src.photometry_core import _celestial_wcs
    try:
        w = _celestial_wcs(header)
        if w is None or not w.has_celestial:
            return None
        from src.wcs import proj_plane_pixel_scales
        scale_deg = float(np.mean(np.abs(proj_plane_pixel_scales(w))))
    except Exception:
        _log.debug("H-alpha reference: no usable WCS", exc_info=True)
        return None
    if not np.isfinite(scale_deg) or scale_deg <= 0:
        return None
    H, W = int(shape[0]), int(shape[1])
    ys = np.arange(-2 * step, H + 3 * step, step, dtype=np.float64)
    xs = np.arange(-2 * step, W + 3 * step, step, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    ra, dec = w.all_pix2world(X, Y, 0)
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))):
        return None
    grid = lookup(hmap, ra, dec).astype(np.float64)
    map_px = pixel_arcmin / 60.0 / scale_deg          # stack px per map pixel
    grid = ndimage.gaussian_filter(grid, 0.45 * map_px / step, mode='nearest')
    zy = (np.arange(H, dtype=np.float64) + 2 * step) / step
    zx = (np.arange(W, dtype=np.float64) + 2 * step) / step
    out = ndimage.map_coordinates(grid, np.meshgrid(zy, zx, indexing='ij'), order=1, mode='nearest')
    return out.astype(np.float32)


def _block_medians(a: np.ndarray) -> np.ndarray:
    nby, nbx = a.shape[0] // BLOCK, a.shape[1] // BLOCK
    v = a[:nby * BLOCK, :nbx * BLOCK].reshape(nby, BLOCK, nbx, BLOCK)
    # every 2nd pixel of a block: 1024 samples, plenty for a median
    return np.median(v[:, ::2, :, ::2].transpose(0, 2, 1, 3).reshape(nby, nbx, -1), axis=2)


def _robust_fit(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    w = np.ones_like(y)
    co = np.zeros(A.shape[1])
    for _ in range(10):
        sw = np.sqrt(w)
        co = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        r = y - A @ co
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        u = r / (4.685 * s)
        w = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
    return co


def fit_scales(rgb: np.ndarray, hfield: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
    """Per-channel scale (image units per Rayleigh) of the map in ``rgb`` (H, W, 3), from block
    medians fitted as ``scale * map + quadratic surface``. Returns ``(scales, note)``; scales
    is None when the reference is declined, and ``note`` says why (or what was found)."""
    Hb = _block_medians(hfield).astype(np.float64)
    nby, nbx = Hb.shape
    if nby < 6 or nbx < 6:
        return None, "frame too small"
    lo, hi = np.percentile(Hb, [5, 95])
    if hi - lo < MIN_CONTRAST_R:
        return None, f"no H-alpha structure in the field ({lo:.0f}-{hi:.0f} R)"
    yy, xx = np.mgrid[0:nby, 0:nbx]
    yy = (yy / nby - 0.5).ravel()
    xx = (xx / nbx - 0.5).ravel()
    P = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], axis=1)
    h = Hb.ravel()
    h_res = h - P @ np.linalg.lstsq(P, h, rcond=None)[0]
    independent = float(np.std(h_res) / (np.std(h) + 1e-12))
    if independent < MIN_INDEPENDENT:
        return None, (f"the map's shape over this field is close to a smooth gradient "
                      f"({independent:.2f} of its spread is not): its scale cannot be measured")
    A = np.column_stack([h, P])
    scales = np.zeros(3, dtype=np.float64)
    corr = np.zeros(3, dtype=np.float64)
    for c in range(3):
        y = _block_medians(rgb[:, :, c]).astype(np.float64).ravel()
        ok = np.isfinite(y)
        if ok.sum() < 30:
            continue
        co = _robust_fit(A[ok], y[ok])
        y_res = y[ok] - P[ok] @ np.linalg.lstsq(P[ok], y[ok], rcond=None)[0]
        hr = h_res[ok]
        # rank correlation: stars and the bright core must not carry it
        ry, rh = np.argsort(np.argsort(y_res)), np.argsort(np.argsort(hr))
        corr[c] = float(np.corrcoef(ry, rh)[0, 1])
        if co[0] > 0 and corr[c] >= MIN_PARTIAL_CORR:
            scales[c] = co[0]
    if scales[0] <= 0:
        return None, f"the image does not follow the map (red correlation {corr[0]:+.2f})"
    return scales, (f"scale R/G/B {scales[0]:.3g}/{scales[1]:.3g}/{scales[2]:.3g} per Rayleigh, "
                    f"correlation {corr[0]:.2f}/{corr[1]:.2f}/{corr[2]:.2f}, field {lo:.0f}-{hi:.0f} R")


def _rank_partial(y: np.ndarray, m: np.ndarray, base: np.ndarray) -> float:
    """Rank correlation of ``y`` and ``m`` with the columns of ``base`` fitted out of both: by
    rank, so stars and a bright core do not carry it."""
    ry, rm = (np.argsort(np.argsort(v - base @ np.linalg.lstsq(base, v, rcond=None)[0])) for v in (y, m))
    return float(np.corrcoef(ry, rm)[0, 1])


def fit_maps(rgb: np.ndarray, fields: dict) -> Tuple[dict, str]:
    """Per-channel scales of several maps, from block medians fitted as ``sum(scale * map) +
    quadratic surface``. ``fields``: ``{name: (map on the image's grid, least contrast)}``.
    Returns ``({name: scales}, note)`` holding only the maps the image follows.

    A map must pass the gates of ``fit_scales`` (contrast, a shape a quadratic cannot follow, a red
    rank correlation of ``MIN_PARTIAL_CORR``, as it is or with the other map taken out); a channel
    uses it only when that channel follows it too. Scales then come from one joint fit, so light two maps share is not
    taken twice, and a map whose red scale is not positive there is left out."""
    names, notes, columns, usable = [], [], {}, {}
    P = shape = None
    Y = []
    for name, (field, min_contrast) in fields.items():
        b = _block_medians(field).astype(np.float64)
        if P is None:
            shape = b.shape
            if min(shape) < 6:
                return {}, "frame too small"
            yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
            yy, xx = (yy / shape[0] - 0.5).ravel(), (xx / shape[1] - 0.5).ravel()
            P = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], axis=1)
            Y = [_block_medians(rgb[:, :, c]).astype(np.float64).ravel() for c in range(3)]
        lo, hi = np.percentile(b, [5, 95])
        m = b.ravel()
        res = m - P @ np.linalg.lstsq(P, m, rcond=None)[0]
        independent = float(np.std(res) / (np.std(m) + 1e-12))
        if hi - lo < min_contrast:
            notes.append(f"{name}: no structure in the field ({lo:.0f}-{hi:.0f})")
            continue
        if independent < MIN_INDEPENDENT:
            notes.append(f"{name}: its shape over this field is close to a smooth gradient")
            continue
        columns[name] = m
    for name, m in columns.items():
        others = [columns[n] for n in columns if n != name]
        corr = np.zeros(3)
        for c, y in enumerate(Y):
            ok = np.isfinite(y)
            if ok.sum() >= 30:
                corr[c] = _rank_partial(y[ok], m[ok], P[ok])
                if others:
                    # a strong nebula in the other map can hide this one's light, so also
                    # with the other map's share of both taken out
                    corr[c] = max(corr[c], _rank_partial(y[ok], m[ok], np.column_stack([P, *others])[ok]))
        if corr[0] < MIN_PARTIAL_CORR:
            notes.append(f"{name}: the image does not follow the map (red correlation {corr[0]:+.2f})")
            continue
        names.append(name)
        usable[name] = corr
    scales: dict = {}
    while names:
        scales = {n: np.zeros(3) for n in names}
        for c, y in enumerate(Y):
            use = [n for n in names if usable[n][c] >= MIN_PARTIAL_CORR]
            ok = np.isfinite(y)
            while use:
                co = _robust_fit(np.column_stack([columns[n] for n in use] + [P])[ok], y[ok])[:len(use)]
                if co.min() > 0:
                    for n, v in zip(use, co):
                        scales[n][c] = v
                    break
                use.pop(int(np.argmin(co * [np.std(columns[n]) for n in use])))
        gone = [n for n in names if scales[n][0] <= 0]
        if not gone:
            break
        for n in gone:
            names.remove(n)
            scales.pop(n)
            notes.append(f"{n}: adds nothing in red beside the other map")
    for n in names:
        s, r = scales[n], usable[n]
        notes.append(f"{n}: scale R/G/B {s[0]:.3g}/{s[1]:.3g}/{s[2]:.3g}, "
                     f"correlation {r[0]:.2f}/{r[1]:.2f}/{r[2]:.2f}")
    return scales, "; ".join(notes)


def _above_base(field: np.ndarray) -> np.ndarray:
    """The map above its faintest part over the field (5th percentile), never negative."""
    return np.maximum(field - np.float32(np.percentile(field[::8, ::8], 5)), np.float32(0.0))


def dust_reference_model(rgb: np.ndarray, header, halpha: bool = False, download: bool = True
                         ) -> Tuple[Optional[np.ndarray], str]:
    """``reference_model`` with the dust map, and with ``halpha`` the H-alpha map fitted beside it."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return None, "needs a colour image"
    if header is None:
        return None, "no stack WCS"
    fields = {}
    dmap = load_dust_map(download=download)
    if dmap is not None:
        f = field_map(dmap, header, rgb.shape[:2], lookup=dust_at, pixel_arcmin=DUST_PIXEL_ARCMIN)
        if f is None:
            return None, "no usable WCS"
        fields['dust'] = (f, MIN_CONTRAST_DUST)
    hmap = load_map(download=download) if halpha else None
    if hmap is not None:
        f = field_map(hmap, header, rgb.shape[:2])
        if f is not None:
            fields['H-alpha'] = (f, MIN_CONTRAST_R)
    if not fields:
        return None, "map not available"
    scales, note = fit_maps(rgb, fields)
    if not scales:
        return None, note
    model = np.zeros(rgb.shape, dtype=np.float32)
    for n, s in scales.items():
        model += _above_base(fields[n][0])[:, :, None] * s.astype(np.float32)[None, None, :]
    return model, note


def reference_model(rgb: np.ndarray, header, download: bool = True) -> Tuple[Optional[np.ndarray], str]:
    """The nebula's large-scale light as the survey sees it, in the image's units: an
    (H, W, 3) float32 array to subtract before background extraction and add back after, or
    None with the reason. Zero at the field's faintest part (5th percentile of the map), so the
    sky DBE leaves still sits at zero there."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return None, "needs a colour image"
    if header is None:
        return None, "no stack WCS"
    hmap = load_map(download=download)
    if hmap is None:
        return None, "map not available"
    hfield = field_map(hmap, header, rgb.shape[:2])
    if hfield is None:
        return None, "no usable WCS"
    scales, note = fit_scales(rgb, hfield)
    if scales is None:
        return None, note
    base = float(np.percentile(hfield[::8, ::8], 5))
    shape = np.maximum(hfield - np.float32(base), np.float32(0.0))
    return shape[:, :, None] * scales.astype(np.float32)[None, None, :], note
