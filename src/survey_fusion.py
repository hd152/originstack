"""Survey-assisted deconvolution (``--deconvolve survey``, opt-in).

The stack's own Pan-STARRS DR1 g, r, i image is put in Origin colour, matched to the stack by its
stars and used as a prior by a learned fusion network (``src/data/nn_fusion.npz``, trained by
``tools/train_survey_fusion.py``; dev-notes/survey-fusion-runbook.md). It is much closer to survey
truth than the learned deconvolver alone (median error 0.89 of v4.1's on 47 held-out crops), but
agrees with the stack's own data less (odd/even split test worse on 43 of 47): part of the detail
comes from the survey, not the stack. So it is off by default, never touches the linear stack, and
outputs carrying it say so in their headers (``header_cards``).

Run time, inside Phase 4's ``nn`` step (``run``):
  1. ``fetch_prior``: the PS1 stack cutouts covering the field, binned on the server to about the
     stack's pixel scale (an exact block average, checked 2026-12-15), reprojected onto the stack's
     grid; cached on disk (``cache_dir``; a cached field works under ``--offline``). North of Dec -30 only.
  2. ``fuse``: the network on the stack and the prior (noise units, tiled like ``nn_denoise``),
     then saturated / missing prior cores and the prior's gaps refilled from the learned
     deconvolver's output, carrying the fusion-minus-deconvolver offset from around each hole
     across it (``core+match`` in the runbook, 2026-12-09).
Whatever stops it (no WCS, south of Dec -30, ``--offline``, a failed download, too few stars
matched) returns a note, and Phase 4 keeps the learned deconvolver's output.

All HTTP goes through ``net_query._http_get`` (the ``--offline`` guard).
"""
from __future__ import annotations

import hashlib
import io
import logging
import math
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi

from src import nn_denoise as nd

_log = logging.getLogger("originstack")

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'nn_fusion.npz')
WEIGHTS_NAME = 'fusion-v2'
SURVEY_NAME = 'Pan-STARRS1 DR1 g,r,i'

PS1_URL = "https://ps1images.stsci.edu/cgi-bin"
PS1_SCALE = 0.25          # arcsec / px of the PS1 stacks
PS1_MIN_DEC = -30.0       # the 3pi survey's southern limit
PROBE_DEG = 0.3           # first skycell lookup grid (skycells are ~0.4 deg)
PROBE_ROUNDS = 4          # further lookups only where no cell covers the field yet
PROBE_RETRY = 8
MIN_COVER = 0.5           # least share of the field the prior must cover
FETCH_WORKERS = 6
REPROJECT_SUB = 2         # samples per stack pixel per axis (the cutout is binned to ~1 stack pixel)
FOOTPRINT_PX = 256        # low-resolution footprint cutouts (px a side)
COARSE_PX = 16            # stack-grid spacing of the footprint test

# Origin RGB <- survey g, r, i (fit_colour in tools/gen_survey_pairs.py; the training's matrix)
M = np.array([[.33, .51, .16], [.56, .43, .01], [.91, .09, .00]])
LUMA = np.array([0.299, 0.587, 0.114])
TARGET_FWHM, KEEP_SIGMA = 2.0, 16.0
QUALITY_SCALE = 16.0      # px: the window over which the prior's noise is measured

# star apertures (as gen_survey_pairs.py)
_R = 6
_yy, _xx = np.mgrid[-_R:_R + 1, -_R:_R + 1]
_rad = np.hypot(_yy, _xx)
_AP, _ANN = _rad <= 4, (_rad > 5) & (_rad <= 6)

# core refill (fixrun.py core+match, 2026-12-09)
HOLE_GROW = 4             # px around missing prior pixels
BRIGHT_SIGMA = 40.0       # a "bright" stack pixel, in robust sky sigmas
CORE_LOW = 0.5            # fusion under this share of the deconvolver at a bright pixel: a hole
OFFSET_SIGMA = 6.0        # px: normalised-convolution scale of the carried offset


def available() -> bool:
    return nd.model_available(WEIGHTS_PATH)


def cache_dir() -> str:
    from src.local_solve import star_index_dir
    return os.path.join(star_index_dir(), 'ps1_cutouts')


# ---------------------------------------------------------------- Pan-STARRS prior

def _get(url: str, timeout: float = 120.0) -> bytes:
    from src.net_query import _http_get
    return _http_get(url, timeout=timeout)


def _skycell_files(ra: float, dec: float) -> Dict[str, str]:
    """{'g': filename, 'r': ..., 'i': ...} of the PS1 stack skycell holding (ra, dec); the
    answer is cached on disk (the lookup takes 1-4 s)."""
    key = hashlib.sha1(f"{ra:.6f}|{dec:.6f}".encode(), usedforsecurity=False).hexdigest()[:20]
    path = os.path.join(cache_dir(), 'lookup_' + key + '.txt')
    txt = None
    if os.path.exists(path):
        try:
            with open(path, encoding='utf-8') as fh:
                txt = fh.read()
        except OSError:
            txt = None
    if txt is None:
        txt = _get(f"{PS1_URL}/ps1filenames.py?ra={ra:.6f}&dec={dec:.6f}&filters=gri&type=stack", 60).decode()
        try:
            os.makedirs(cache_dir(), exist_ok=True)
            with open(path + '.part', 'w', encoding='utf-8') as fh:
                fh.write(txt)
            os.replace(path + '.part', path)
        except OSError as e:
            _log.debug("PS1 lookup not cached: %s", e)
    rows = [ln.split() for ln in txt.strip().splitlines()[1:]]
    return {r[4]: r[7] for r in rows if len(r) >= 8}


def _cutout(ra: float, dec: float, size: int, out_size: int, filename: str):
    """A (out_size, out_size) block-averaged cutout and its WCS, from the disk cache when present."""
    from astropy.wcs import WCS

    from src import fits_file as fits
    key = hashlib.sha1(f"{filename}|{ra:.6f}|{dec:.6f}|{size}|{out_size}".encode(), usedforsecurity=False).hexdigest()[:20]
    path = os.path.join(cache_dir(), key + '.fits')
    data = None
    if os.path.exists(path):
        try:
            with open(path, 'rb') as fh:
                data = fh.read()
        except OSError:
            data = None
    if data is None:
        data = _get(f"{PS1_URL}/fitscut.cgi?ra={ra:.6f}&dec={dec:.6f}&size={size}"
                    f"&output_size={out_size}&format=fits&red={filename}")
        try:
            os.makedirs(cache_dir(), exist_ok=True)
            tmp = path + '.part'
            with open(tmp, 'wb') as fh:
                fh.write(data)
            os.replace(tmp, path)
        except OSError as e:
            _log.debug("PS1 cutout not cached: %s", e)
    with fits.open(io.BytesIO(data)) as h:
        return np.asarray(h[0].data, np.float32), WCS(h[0].header, naxis=2)


def _pixel_scale(wcs) -> float:
    from astropy.wcs.utils import proj_plane_pixel_scales
    return float(np.mean(proj_plane_pixel_scales(wcs)) * 3600.0)


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        from src.models import RunCancelled
        raise RunCancelled()


def _footprint_cutout(ra: float, dec: float, size_arcsec: float, filename: str):
    """A low-resolution cutout of one skycell over the whole field: finite where the cell has data."""
    raw = int(math.ceil(size_arcsec / PS1_SCALE))
    out = int(min(FOOTPRINT_PX, raw))
    return _cutout(ra, dec, raw - raw % out + out, out, filename)


def _pixel_map(wcs, cw, y0: int, y1: int, x0: int, x1: int):
    """f(yy, xx) -> (px, py): stack pixel -> cutout pixel over the box, as a cubic polynomial
    fitted to the exact WCS transform on a coarse grid (both are TAN projections a degree
    across: the fit is good to ~1e-4 px); the exact transform where the fit is worse than 0.01 px."""
    gy, gx = np.meshgrid(np.linspace(y0, y1, 12), np.linspace(x0, x1, 12), indexing='ij')
    sra, sdec = wcs.pixel_to_world_values(gx.ravel(), gy.ravel())
    px, py = cw.world_to_pixel_values(sra, sdec)
    cyc, cxc, sc = (y0 + y1) / 2.0, (x0 + x1) / 2.0, max(y1 - y0, x1 - x0, 1) / 2.0

    def basis(yy, xx):
        u, v = (xx - cxc) / sc, (yy - cyc) / sc
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3], -1)
    B = basis(gy.ravel(), gx.ravel())
    cx_, cy_ = np.linalg.lstsq(B, px, rcond=None)[0], np.linalg.lstsq(B, py, rcond=None)[0]
    ty, tx = np.meshgrid(np.linspace(y0 + 3.3, y1 - 2.7, 9), np.linspace(x0 + 1.7, x1 - 4.1, 9), indexing='ij')
    tra, tdec = wcs.pixel_to_world_values(tx.ravel(), ty.ravel())
    tpx, tpy = cw.world_to_pixel_values(tra, tdec)
    Bt = basis(ty.ravel(), tx.ravel())
    if max(np.abs(Bt @ cx_ - tpx).max(), np.abs(Bt @ cy_ - tpy).max()) > 0.01:
        def exact(yy, xx):
            r, d = wcs.pixel_to_world_values(xx, yy)
            return cw.world_to_pixel_values(r, d)
        return exact

    def poly(yy, xx):
        u, v = (xx - cxc) / sc, (yy - cyc) / sc
        px_ = np.full(u.shape, cx_[0])
        py_ = np.full(u.shape, cy_[0])
        for k, t in enumerate((u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3), 1):
            px_ += cx_[k] * t
            py_ += cy_[k] * t
        return px_, py_
    return poly


def fetch_prior(wcs, shape: Tuple[int, int], cancel=None) -> Tuple[Optional[np.ndarray], str]:
    """(prior (H, W, 3) float32 in g, r, i order on the stack's grid, NaN where uncovered, note),
    or (None, reason). ``wcs``: the stack's celestial WCS (2 axes).

    1. the skycells, by looking up a grid of points (``PROBE_DEG``);
    2. each cell's footprint on the field, from a low-resolution cutout of the whole field (PS1
       returns NaN outside the cell);
    3. each part of the field assigned to one cell (largest cover first) and one block-averaged
       cutout per cell and band over its part only (binned on the server to ~the stack's scale);
    4. reprojected onto the stack's grid."""
    H, W = shape
    ra0, dec0 = (float(v) for v in wcs.pixel_to_world_values((W - 1) / 2.0, (H - 1) / 2.0))
    if dec0 < PS1_MIN_DEC:
        return None, f"field at Dec {dec0:+.1f} is south of Pan-STARRS' limit ({PS1_MIN_DEC:+.0f})"
    scale = _pixel_scale(wcs)
    g = COARSE_PX
    cy, cx = np.mgrid[0:H + g:g, 0:W + g:g].astype(np.float64)
    cy, cx = np.minimum(cy, H - 1), np.minimum(cx, W - 1)
    cra, cdec = wcs.pixel_to_world_values(cx, cy)
    diag = math.hypot(H, W) * scale * 1.05
    step = max(32, int(PROBE_DEG * 3600.0 / scale))
    pts = [(int(y), int(x)) for y in np.unique(np.r_[np.arange(step // 2, H, step), H - 1])
           for x in np.unique(np.r_[np.arange(step // 2, W, step), W - 1])]
    cells: Dict[str, Dict[str, str]] = {}
    cover: List[np.ndarray] = []
    feet: List[tuple] = []
    for _round in range(PROBE_ROUNDS):
        sky = [tuple(float(v) for v in wcs.pixel_to_world_values(x, y)) for y, x in pts]
        with ThreadPoolExecutor(max_workers=FETCH_WORKERS, thread_name_prefix='ps1') as pool:
            found = list(pool.map(lambda rd: _skycell_files(*rd), sky))
        _check_cancel(cancel)
        new = []
        for files in found:
            if all(b in files for b in 'gri') and files['r'] not in cells:
                cells[files['r']] = files
                new.append(files)
        # 2. each new cell's footprint on the coarse grid
        with ThreadPoolExecutor(max_workers=FETCH_WORKERS, thread_name_prefix='ps1') as pool:
            nf = list(pool.map(lambda f: _footprint_cutout(ra0, dec0, diag, f['r']), new))
        _check_cancel(cancel)
        for data, fw in nf:
            fin = ndi.binary_erosion(np.isfinite(data), iterations=1, border_value=0)
            px, py = fw.world_to_pixel_values(cra, cdec)
            ix, iy = np.round(px).astype(int), np.round(py).astype(int)
            inside = (ix >= 0) & (iy >= 0) & (ix < fin.shape[1]) & (iy < fin.shape[0])
            cov = np.zeros(cx.shape, bool)
            cov[inside] = fin[iy[inside], ix[inside]]
            cover.append(cov)
            feet.append((data, fw))
        missing = ~np.any(cover, axis=0) if cover else np.ones(cx.shape, bool)
        if not missing.any() or not new and _round > 0:
            break
        # look up again only where nothing covers the field yet, a few spread-out points
        my, mx = np.nonzero(missing)
        pick = np.unique(np.round(np.linspace(0, len(my) - 1, min(len(my), PROBE_RETRY))).astype(int))
        pts = [(int(cy[my[k], mx[k]]), int(cx[my[k], mx[k]])) for k in pick]
    if not cells:
        return None, "Pan-STARRS has no stack images here"
    # 3. assign coarse points to cells, largest cover first; a box per cell around its points
    order = np.argsort([-c.sum() for c in cover])
    taken = np.zeros(cx.shape, bool)
    bin_ = max(1, int(round(scale / PS1_SCALE)))
    fw0 = feet[0][1]
    jobs, boxes = [], []
    names = list(cells)
    for k in order:
        mine = cover[k] & ~taken
        if not mine.any():
            continue
        taken |= mine
        yy, xx = cy[mine], cx[mine]
        pad = g + 16
        y0, y1 = int(max(0, yy.min() - pad)), int(min(H, yy.max() + pad + 1))
        x0, x1 = int(max(0, xx.min() - pad)), int(min(W, xx.max() + pad + 1))
        bra, bdec = (float(v) for v in wcs.pixel_to_world_values((x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0))
        # the box's extent in the north-up frame of the footprint cutouts (any field rotation)
        corners = np.array(wcs.pixel_to_world_values(np.array([x0, x1, x0, x1], float),
                                                     np.array([y0, y0, y1, y1], float)))
        qx, qy = fw0.world_to_pixel_values(corners[0], corners[1])
        mx, my = fw0.world_to_pixel_values(bra, bdec)
        foot_scale = _pixel_scale(fw0)
        half = max(np.abs(qx - mx).max(), np.abs(qy - my).max()) * foot_scale + 4 * scale
        out_size = int(math.ceil(2 * half / (PS1_SCALE * bin_)))
        boxes.append((y0, y1, x0, x1))
        for b in 'gri':
            jobs.append((len(boxes) - 1, b, bra, bdec, out_size * bin_, out_size, cells[names[k]][b]))
    _check_cancel(cancel)
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS, thread_name_prefix='ps1') as pool:
        results = list(pool.map(lambda j: _cutout(*j[2:]), jobs))
    _check_cancel(cancel)
    # 4. reproject, cell by cell (in assignment order), filling only what is still missing
    prior = np.full((H, W, 3), np.nan, np.float32)
    per_box: Dict[int, Dict[str, tuple]] = {}
    for (bi, b, *_), res in zip(jobs, results):
        per_box.setdefault(bi, {})[b] = res
    off = (np.arange(REPROJECT_SUB) + 0.5) / REPROJECT_SUB - 0.5
    for bi, (y0, y1, x0, x1) in enumerate(boxes):
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        acc = np.zeros((y1 - y0, x1 - x0, 3))
        bad = np.zeros((y1 - y0, x1 - x0), bool)
        fmap = _pixel_map(wcs, per_box[bi]['g'][1], y0, y1, x0, x1)
        for dy in off:
            for dx in off:
                px, py = fmap(yy + dy, xx + dx)
                for k, b in enumerate('gri'):
                    src = per_box[bi][b][0]
                    finite = np.isfinite(src)
                    v = ndi.map_coordinates(np.where(finite, src, 0.0), [py, px], order=1,
                                            mode='constant', cval=np.nan)
                    ok = ndi.map_coordinates(finite.astype(np.float32), [py, px], order=1,
                                             mode='constant', cval=0.0)
                    bad |= ~np.isfinite(v) | (ok < 0.999)
                    acc[..., k] += np.nan_to_num(v)
            _check_cancel(cancel)
        part = (acc / off.size ** 2).astype(np.float32)
        part[bad] = np.nan
        view = prior[y0:y1, x0:x1]
        fill = ~np.isfinite(view).all(-1) & ~bad
        view[fill] = part[fill]
    covered = float(np.isfinite(prior).all(-1).mean())
    mb = sum(r[0].nbytes for r in results) / 1e6
    return prior, f"{len(boxes)} skycell(s), {mb:.0f} MB, {covered:.0%} of the field covered"


# ---------------------------------------------------------------- fusion

def star_fluxes(A: np.ndarray, P: np.ndarray):
    """Aperture fluxes (n, 3) in Origin channels and (n, 3) in PS1 g, r, i, plus positions, of
    isolated stars unsaturated in the stack and fully covered by PS1."""
    from src.star_detect import detect_stars_matched_filter as detect
    lum = A @ LUMA
    st = detect((lum - np.median(lum)).astype(np.float32))
    if st is None or len(st) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2), int)
    H, W = lum.shape
    cov = np.isfinite(P).all(-1)
    top = 0.7 * float(lum.max())
    ys, xs = np.asarray(st["ycentroid"]), np.asarray(st["xcentroid"])
    fo, fp, pos = [], [], []
    for y, x in zip(np.round(ys).astype(int), np.round(xs).astype(int)):
        if not (_R + 2 < y < H - _R - 2 and _R + 2 < x < W - _R - 2) or lum[y, x] > top:
            continue
        if not cov[y - _R:y + _R + 1, x - _R:x + _R + 1].all():
            continue
        cA = A[y - _R:y + _R + 1, x - _R:x + _R + 1]
        cP = P[y - _R:y + _R + 1, x - _R:x + _R + 1]
        o = [(cA[..., c] - np.median(cA[..., c][_ANN]))[_AP].sum() for c in range(3)]
        q = [(cP[..., b] - np.median(cP[..., b][_ANN]))[_AP].sum() for b in range(3)]
        if min(o) > 0 and min(q) > 0:
            fo.append(o)
            fp.append(q)
            pos.append((y, x))
    return np.array(fo, float), np.array(fp, float), np.array(pos, int)


def crop_scale(fo: np.ndarray, fp: np.ndarray, Mx: np.ndarray) -> np.ndarray:
    """Per-channel scale: median log ratio of the stars' stack and mapped PS1 fluxes."""
    return np.exp(np.median(np.log(np.maximum(fo, 1e-12) / np.maximum(fp @ Mx.T, 1e-12)), axis=0))


def gauss_fwhm(img: np.ndarray, pos) -> float:
    """Median Gaussian FWHM (second moments) of the stars at ``pos`` in a single-channel image."""
    out = []
    for y, x in pos:
        c = img[y - _R:y + _R + 1, x - _R:x + _R + 1]
        e = np.clip(c - np.median(c[_ANN]), 0, None) * (_rad <= 5)
        if e.sum() <= 0:
            continue
        cy, cx = (e * _yy).sum() / e.sum(), (e * _xx).sum() / e.sum()
        v = (e * ((_yy - cy) ** 2 + (_xx - cx) ** 2)).sum() / e.sum() / 2
        out.append(2.3548 * np.sqrt(max(v, 1e-6)))
    return float(np.median(out)) if out else float("nan")


def nan_gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    ok = np.isfinite(x)
    num = ndi.gaussian_filter(np.where(ok, x, 0.0), sigma)
    den = ndi.gaussian_filter(ok.astype(float), sigma)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), np.nan)


def make_target(A: np.ndarray, P: np.ndarray, Mx: np.ndarray, s: np.ndarray, fwhm_target: float,
                keep_sigma: float, pos):
    """The survey in Origin colour at ``fwhm_target`` with the stack's scales above ``keep_sigma``
    (NaN -> 0), and where it is valid and not saturated. As ``gen_survey_pairs.make_target``."""
    T = s * np.einsum("cb,hwb->hwc", Mx, P)
    fw = gauss_fwhm(T @ LUMA, pos)
    if not np.isfinite(fw):
        fw = 1.2
    sig = np.sqrt(max((fwhm_target / 2.3548) ** 2 - (fw / 2.3548) ** 2, 0.0))
    mask = np.isfinite(T).all(-1)
    T = np.stack([nan_gauss(T[..., c], sig) if sig > 0 else T[..., c] for c in range(3)], -1)
    T = np.stack([T[..., c] - nan_gauss(T[..., c], keep_sigma) + ndi.gaussian_filter(A[..., c], keep_sigma)
                  for c in range(3)], -1)
    mask &= np.isfinite(T).all(-1)
    return np.nan_to_num(T).astype(np.float32), mask


def prior_quality(zP: np.ndarray) -> np.ndarray:
    """(H, W, 1): log of the prior's local noise in stack-noise units."""
    lum = zP.mean(-1)
    hp = lum - ndi.gaussian_filter(lum, 1.5)
    s0 = 1.4826 * float(np.median(np.abs(hp))) + 1e-4
    v = ndi.gaussian_filter(np.minimum(hp * hp, (4 * s0) ** 2), QUALITY_SCALE)
    return np.log(np.sqrt(v) + 1e-3)[..., None].astype(np.float32)


def _forward_tiled(x: np.ndarray, zP: np.ndarray, w: Dict[str, np.ndarray]) -> np.ndarray:
    """zP + net(x) * sqrt(1 + max(zP, 0)), tile by tile with ``nn_denoise``'s tile and margin."""
    h, wd, _ = zP.shape
    T, Mg = nd.TILE, nd.MARGIN
    ph, pw = (-h) % T, (-wd) % T
    xp = np.pad(x, ((Mg, Mg + ph), (Mg, Mg + pw), (0, 0)), mode='reflect')
    out = np.empty_like(zP)

    def one(pos):
        y0, x0 = pos
        t = xp[y0:y0 + T + 2 * Mg, x0:x0 + T + 2 * Mg]
        pred = nd.forward(np.ascontiguousarray(t.transpose(2, 0, 1)), w).transpose(1, 2, 0)
        hh, ww = min(T, h - y0), min(T, wd - x0)
        zp = zP[y0:y0 + hh, x0:x0 + ww]
        out[y0:y0 + hh, x0:x0 + ww] = zp + pred[Mg:Mg + hh, Mg:Mg + ww] * np.sqrt(1.0 + np.maximum(zp, 0))

    tiles = [(y0, x0) for y0 in range(0, h, T) for x0 in range(0, wd, T)]
    with ThreadPoolExecutor(max_workers=max(1, min(nd.TILE_WORKERS, len(tiles))),
                            thread_name_prefix='fusion-tile') as pool:
        for _ in pool.map(one, tiles):
            pass
    return out


def fuse(A: np.ndarray, P: np.ndarray, V: np.ndarray,
         weights: Optional[str] = None) -> Tuple[Optional[np.ndarray], Dict]:
    """(fused (H, W, 3) float32, info) for the stack ``A``, its prior ``P`` (g, r, i on A's grid,
    NaN where missing) and the learned deconvolver's output ``V``; (None, {'reason': ...}) when
    too few stars tie the prior to the stack."""
    A = np.nan_to_num(np.asarray(A, np.float32))
    P = np.asarray(P, np.float32)
    fo, fp, pos = star_fluxes(A, P)
    if len(fo) < 3:
        return None, {'reason': f"only {len(fo)} star(s) matched between the stack and Pan-STARRS"}
    Tp, _mask = make_target(A, P, M, crop_scale(fo, fp, M), TARGET_FWHM, KEEP_SIGMA, pos)
    bg = np.stack([ndi.gaussian_filter(A[..., c], KEEP_SIGMA) for c in range(3)], -1)
    sigma = nd.noise_sigma(A).astype(np.float32)
    zA = ((A - bg) / sigma).astype(np.float32)
    zP = ((Tp - bg) / sigma).astype(np.float32)
    w = nd.load_weights(weights or WEIGHTS_PATH)
    x = np.concatenate([nd.to_input(zA), nd.to_input(zP), prior_quality(zP)], -1)
    x = x[..., :w["e0a.weight"].shape[1]].astype(np.float32)
    F = (_forward_tiled(x, zP, w) * sigma + bg).astype(np.float64)
    del x, zA, zP
    # refill the prior's gaps and saturated cores from the deconvolver, offset-matched
    V = np.asarray(V, np.float64)
    hole = ndi.binary_dilation(~np.isfinite(P).all(-1), iterations=HOLE_GROW)
    lumA = A.mean(-1)
    med = float(np.median(lumA))
    bright = lumA > med + BRIGHT_SIGMA * 1.4826 * float(np.median(np.abs(lumA - med)))
    hole |= ndi.binary_dilation(bright & (F.mean(-1) < CORE_LOW * V.mean(-1)), iterations=3)
    wgt = np.clip(ndi.gaussian_filter(hole.astype(np.float64), 2.0) * 1.8, 0, 1)[..., None]
    keep = (~ndi.binary_dilation(hole, iterations=2)).astype(np.float64)
    den = np.maximum(ndi.gaussian_filter(keep, OFFSET_SIGMA), 1e-3)
    G = np.empty_like(F)
    for c in range(3):
        off = ndi.gaussian_filter((F[..., c] - V[..., c]) * keep, OFFSET_SIGMA) / den
        G[..., c] = V[..., c] + off
    out = (wgt * G + (1 - wgt) * F).astype(np.float32)
    return out, {'stars': int(len(fo)), 'fused_frac': float(1.0 - wgt.mean())}


# ---------------------------------------------------------------- Phase 4 entry point

def stack_wcs(args, shape: Tuple[int, int]):
    """The stack's 2-axis celestial WCS for Phase 4, or None."""
    try:
        from astropy.wcs import WCS

        from src.pipeline import stack_header_for_phase4
        hdr = stack_header_for_phase4(args)
        if hdr is None:
            return None
        w = WCS(hdr, naxis=2)
        return w if w.has_celestial else None
    except Exception as e:
        _log.debug("survey fusion: no WCS (%s)", e)
        return None


_LOCK = threading.Lock()
_PRIORS: Dict[str, Future] = {}     # the last field's prior (a re-run of Phase 4 reuses it)


def _prior_future(wcs, shape: Tuple[int, int], cancel=None, start: bool = True) -> Optional[Future]:
    """The (running or finished) fetch of this field's prior, started in a daemon thread."""
    key = wcs.to_header_string(relax=True) + f"|{shape[0]}x{shape[1]}"
    with _LOCK:
        fut = _PRIORS.get(key)
        if fut is not None or not start:
            return fut
        fut = Future()
        _PRIORS.clear()
        _PRIORS[key] = fut

    def work():
        try:
            fut.set_result(fetch_prior(wcs, shape, cancel))
        except BaseException as e:      # handed to run(), which reports it
            fut.set_exception(e)
            with _LOCK:
                if _PRIORS.get(key) is fut:
                    del _PRIORS[key]    # a failed or cancelled fetch is tried again next time
    threading.Thread(target=work, name='ps1-prior', daemon=True).start()
    return fut


def prefetch(args, shape: Tuple[int, int]) -> None:
    """Start fetching the prior at the start of Phase 4, so the download overlaps the steps
    before the nn step. Never raises."""
    try:
        if not available():
            return
        wcs = stack_wcs(args, shape)
        if wcs is not None:
            _prior_future(wcs, shape, getattr(args, '_cancel_event', None))
    except Exception as e:
        _log.debug("survey fusion prefetch not started: %s", e)


def run(A: np.ndarray, V: np.ndarray, args) -> Tuple[Optional[np.ndarray], str]:
    """Phase 4: (fused image, note) or (None, why it fell back to the learned deconvolver).
    ``A``: the image entering the nn step; ``V``: the learned deconvolver's output of it."""
    from src.models import RunCancelled
    from src.net_query import OfflineError
    if not available():
        return None, "model file src/data/nn_fusion.npz is missing"
    from src.utils import is_mono_rgb
    if is_mono_rgb(A):
        return None, "a mono stack (the fusion maps Pan-STARRS g, r, i onto colour channels)"
    wcs = stack_wcs(args, A.shape[:2])
    if wcs is None:
        return None, "no plate solution for the stack"
    cancel = getattr(args, '_cancel_event', None)
    try:
        prior, note = _prior_future(wcs, A.shape[:2], cancel).result()
    except RunCancelled:
        raise
    except OfflineError:
        return None, "--offline and this field's Pan-STARRS images are not cached"
    except Exception as e:
        _log.debug("survey fusion: fetch failed", exc_info=True)
        return None, f"Pan-STARRS download failed ({e.__class__.__name__}: {e})"
    if prior is None:
        return None, note
    cover = float(np.isfinite(prior).all(-1).mean())
    if cover < MIN_COVER:
        return None, f"Pan-STARRS covers only {cover:.0%} of the field"
    _check_cancel(cancel)
    try:
        out, info = fuse(A, prior, V)
    except RunCancelled:
        raise
    except Exception as e:
        _log.debug("survey fusion failed", exc_info=True)
        return None, f"fusion failed ({e.__class__.__name__}: {e})"
    if out is None:
        return None, info['reason']
    args._survey_fusion = {'weights': WEIGHTS_NAME, 'frac': info['fused_frac'], 'stars': info['stars']}
    return out, f"{note}; {info['stars']} stars matched, {info['fused_frac']:.0%} of pixels fused"


def header_cards(args) -> List[Tuple[str, object, str]]:
    """FITS cards disclosing that the post-processed image carries survey detail ([] if not)."""
    sf = getattr(args, '_survey_fusion', None)
    if not sf:
        return []
    return [('SURVFUSE', True, 'Processed image has survey-assisted detail'),
            ('SURVSRC', SURVEY_NAME, 'Survey image used as prior'),
            ('SURVMODL', sf['weights'], 'Survey-fusion network weights'),
            ('SURVFRAC', round(float(sf['frac']), 3), 'Share of pixels taken from the fusion')]
