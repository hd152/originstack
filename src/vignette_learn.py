"""Self-learning vignette map (``--learned-vignette``; on with the auto advisor unless
``--no-learned-vignette``).

``--vignette-map`` needs a map built offline with ``tools/build_vignette_map.py``; almost nobody
does that, so the plane background (``--bg-method plane``) usually runs without the per-instrument
template it was designed to pair with (dev-notes/research-2026-12.md #15). This module learns the
template as a side effect of ordinary stacking: every session stacked with ``--learned-vignette``
leaves its sensor-fixed background shape in a small per-camera store, and once a camera has
``MIN_SESSIONS`` other sessions their median is applied to each frame, exactly where the offline
map is (after debayer, before registration).

**What one session contributes.** Up to ``SAMPLE_FRAMES`` lights spread over the session, each
calibrated with the session's masters (bias/dark subtracted, flat divided), split into its four
Bayer planes (R, mean G, B) at half resolution and block-averaged to a coarse grid. Each plane's
background is estimated with DBE's emission mask and ``extract_background`` (as the offline tool
does) and turned into a *fraction of the sky*: ``bg / median(bg) - 1``. The session's shape is the
median over its frames, less its plane: an alt-az session rotates the sky across the sensor, so
the sky's own structure averages down while the sensor-fixed part stays, and the plane (as much
the night's light-pollution tilt as the sensor's) is left to the background extraction.

**Why a fraction.** Vignetting and flat residuals scale with the sky: the same unit under a
Bortle 4 and a Bortle 8 sky leaves the same fractional shape but ADU shapes six times apart. The
offline map stores ADU and so fits only skies like the ones it was built under; the learned map is
applied as ``fraction x the frame's own sky level`` per channel.

**What the map is.** The per-pixel median of the stored shapes of the camera's *other* sessions
(the session being stacked never corrects itself, so its own target cannot leak into its
correction). Sessions where diffuse light stands more than ``DENSE_EXCESS`` of the sky
above a quadratic over more than ``DENSE_FRACTION`` of the frame are not stored: a frame-filling
nebula is exactly what the map must not learn. Different targets, nights and sky directions in the median remove what is not
fixed to the sensor (each night's light-pollution tilt, a cluster's halo).

**The camera key.** ``CAMERA`` (Origin writes ``Origin178-<serial>``), ``INSTRUME`` as fallback,
plus frame size, Bayer pattern, focal length and pixel size, so two units, or one unit's RGGB and
GBRG firmware read-outs, never share a map. Store: ``$ORIGINSTACK_VIGNETTE_DIR`` or a per-user
data folder; one ``.npz`` per camera, at most ``MAX_SESSIONS`` sessions (oldest dropped). A session
stacked again replaces its own entry. Nothing is written by ``--dry-run`` or ``--health-check``.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.utils import safe_print

SAMPLE_FRAMES = 12        # lights measured per session
MIN_LIGHTS = 8            # fewer lights: nothing learned (e.g. the first minutes of --live)
GRID_W = 96               # coarse map width (height follows the sensor aspect)
MIN_SESSIONS = 5          # other sessions needed before the map is applied
MAX_SESSIONS = 60         # stored per camera, oldest dropped
DENSE_EXCESS = 0.02       # diffuse light this far above a quadratic (fraction of sky) counts as target
DENSE_FRACTION = 0.20     # share of the frame above which a session is not learned from
STORE_VERSION = 1


# ----------------------------------------------------------------------------- store
def store_dir() -> str:
    """``$ORIGINSTACK_VIGNETTE_DIR``, else a per-user data folder (not a cache: it is learned)."""
    env = os.environ.get('ORIGINSTACK_VIGNETTE_DIR')
    if env:
        return env
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
        return os.path.join(base, 'OriginStack', 'learned_vignette')
    base = os.environ.get('XDG_DATA_HOME') or os.path.join(os.path.expanduser('~'), '.local', 'share')
    return os.path.join(base, 'originstack', 'learned_vignette')


def _num(hdr, key) -> float:
    try:
        return float(hdr.get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def camera_key(hdr, shape: Tuple[int, int]) -> str:
    """A file-safe key for one camera + optics + read-out."""
    cam = str(hdr.get('CAMERA') or hdr.get('INSTRUME') or 'camera').strip() or 'camera'
    pat = str(hdr.get('BAYERPAT') or 'mono').strip().upper()
    fl, px = _num(hdr, 'FOCALLEN'), _num(hdr, 'XPIXSZ')
    raw = f"{cam}_{shape[1]}x{shape[0]}_{pat}_fl{fl:.0f}_px{px:.2f}"
    return re.sub(r'[^A-Za-z0-9._-]+', '_', raw)[:120]


def session_id(light_paths: Sequence[str], hdr) -> str:
    """Stable for one session however it is stacked again (folder moved, outputs renamed)."""
    names = sorted(os.path.basename(p) for p in light_paths)
    key = f"{hdr.get('DATE-OBS', '')}|{len(names)}|{names[0] if names else ''}|{names[-1] if names else ''}"
    return hashlib.sha1(key.encode('utf-8'), usedforsecurity=False).hexdigest()[:16]


def _store_path(key: str, root: Optional[str] = None) -> str:
    return os.path.join(root or store_dir(), f'{key}.npz')


def load_store(key: str, root: Optional[str] = None) -> Tuple[List[str], List[str], Optional[np.ndarray]]:
    """(session ids, labels, shapes (N, h, w, 3)) or empty lists and None."""
    p = _store_path(key, root)
    if not os.path.isfile(p):
        return [], [], None
    try:
        with np.load(p, allow_pickle=False) as z:
            if int(z['version']) != STORE_VERSION:
                return [], [], None
            return [str(s) for s in z['ids']], [str(s) for s in z['labels']], np.asarray(z['shapes'], np.float32)
    except Exception as e:
        safe_print(f"  WARNING: learned vignette store {os.path.basename(p)} unreadable ({e}); starting afresh")
        return [], [], None


def save_session(key: str, sid: str, label: str, shape: np.ndarray, root: Optional[str] = None) -> int:
    """Add (or replace) one session's shape; returns the camera's session count."""
    ids, labels, shapes = load_store(key, root)
    keep = [i for i, s in enumerate(ids) if s != sid]
    if shapes is not None and shapes.shape[1:] != shape.shape:
        keep, shapes = [], None          # sensor read-out changed size: start again
    ids = [ids[i] for i in keep] + [sid]
    labels = [labels[i] for i in keep] + [label]
    rows = [shapes[i] for i in keep] if shapes is not None else []
    rows.append(shape.astype(np.float32))
    if len(rows) > MAX_SESSIONS:
        ids, labels, rows = ids[-MAX_SESSIONS:], labels[-MAX_SESSIONS:], rows[-MAX_SESSIONS:]
    p = _store_path(key, root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f'{p}.{os.getpid()}.tmp.npz'
    np.savez_compressed(tmp, version=np.int32(STORE_VERSION), ids=np.array(ids), labels=np.array(labels),
                        shapes=np.stack(rows, axis=0))
    os.replace(tmp, p)
    return len(ids)


def learned_map(key: str, exclude_id: Optional[str] = None,
                root: Optional[str] = None) -> Tuple[Optional[np.ndarray], int]:
    """Median fractional shape over the camera's stored sessions other than *exclude_id*:
    ((h, w, 3) float32 or None when fewer than ``MIN_SESSIONS``, sessions used)."""
    ids, _, shapes = load_store(key, root)
    if shapes is None:
        return None, 0
    use = [i for i, s in enumerate(ids) if s != exclude_id]
    if len(use) < MIN_SESSIONS:
        return None, len(use)
    m = np.median(shapes[use], axis=0).astype(np.float32)
    return m - np.median(m, axis=(0, 1), keepdims=True), len(use)


# ----------------------------------------------------------------------------- measuring
_PLANES = {  # Bayer pattern -> (R, G1, G2, B) offsets in the 2x2 cell (row, col)
    'RGGB': ((0, 0), (0, 1), (1, 0), (1, 1)),
    'BGGR': ((1, 1), (0, 1), (1, 0), (0, 0)),
    'GRBG': ((0, 1), (0, 0), (1, 1), (1, 0)),
    'GBRG': ((1, 0), (0, 0), (1, 1), (0, 1)),
}


def bayer_planes(cfa: np.ndarray, pattern: str) -> Optional[np.ndarray]:
    """(H/2, W/2, 3) R, mean G, B of a Bayer mosaic, or None for an unknown pattern."""
    offs = _PLANES.get(str(pattern).strip().upper())
    if offs is None or cfa.ndim != 2:
        return None
    h, w = (cfa.shape[0] // 2) * 2, (cfa.shape[1] // 2) * 2
    a = cfa[:h, :w]
    (ry, rx), (g1y, g1x), (g2y, g2x), (by, bx) = offs
    return np.dstack([a[ry::2, rx::2], 0.5 * (a[g1y::2, g1x::2] + a[g2y::2, g2x::2]), a[by::2, bx::2]])


def _block(img: np.ndarray, gh: int, gw: int) -> np.ndarray:
    fy, fx = img.shape[0] // gh, img.shape[1] // gw
    a = img[:gh * fy, :gw * fx]
    return a.reshape(gh, fy, gw, fx, -1).mean(axis=(1, 3))


def grid_shape(frame_shape: Tuple[int, int]) -> Tuple[int, int]:
    h, w = frame_shape[0] // 2, frame_shape[1] // 2
    gw = min(GRID_W, w)
    return max(8, int(round(gw * h / w))), gw


def _robust_quadratic(z: np.ndarray, iters: int = 4) -> np.ndarray:
    """Tukey-weighted quadratic surface through *z* (2-D), evaluated on its grid."""
    H, W = z.shape
    yy, xx = np.mgrid[0:H, 0:W]
    y, x = (yy / H - 0.5).ravel(), (xx / W - 0.5).ravel()
    A = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    v = z.ravel().astype(np.float64)
    w = np.ones_like(v)
    co = np.zeros(A.shape[1])
    for _ in range(iters):
        sw = np.sqrt(w)
        co = np.linalg.lstsq(A * sw[:, None], v * sw, rcond=None)[0]
        r = v - A @ co
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        u = r / (4.685 * s)
        w = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
    return (A @ co).reshape(H, W)


def frame_shape_fraction(rgb_small: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
    """One frame's background as a fraction of its sky per channel, and the share of the
    frame where diffuse light stands more than ``DENSE_EXCESS`` of the sky above a quadratic
    (a target filling the frame; vignetting and flat residuals stay near a quadratic)."""
    from src.background import _border_pixels, _build_emission_mask, _sigma_sky, extract_background, gaussian_filter_ds
    lum = rgb_small.mean(axis=2)
    H, W = lum.shape
    lum_smooth = gaussian_filter_ds(lum.astype(np.float64), sigma=max(2.0, min(H, W) / 20.0))
    sky_med, sky_std = _sigma_sky(_border_pixels(lum_smooth))
    # bright sources only: the diffuse rule would also take the vignetted centre for emission
    mask = _build_emission_mask(lum, None, lum_smooth, sky_med, sky_std, diffuse=False)
    level = float(np.median(lum_smooth))
    if not np.isfinite(level) or level <= 0:
        return None, 1.0
    rel = lum_smooth / level
    dense = float(np.mean(rel - _robust_quadratic(rel) > DENSE_EXCESS))
    out = np.empty(rgb_small.shape, dtype=np.float32)
    for c in range(3):
        bg = extract_background(rgb_small[..., c].astype(np.float64), mesh_size=max(4, W // 24),
                                clip_sigma=3.0, star_mask=mask)
        lv = float(np.median(bg))
        if not np.isfinite(lv) or lv <= 0:
            return None, dense
        out[..., c] = bg / lv - 1.0
    return out, dense


def measure_session(light_paths: Sequence[str], masters: dict,
                    verbose: bool = True) -> Tuple[Optional[np.ndarray], float, int]:
    """(session shape (h, w, 3) or None, median emission share, frames used)."""
    from src.io_fits import load_frame
    n = len(light_paths)
    if n < MIN_LIGHTS:
        return None, 0.0, 0
    picks = [light_paths[int(round(i))] for i in np.linspace(0, n - 1, min(SAMPLE_FRAMES, n))]
    pedestal = masters.get('dark')
    if pedestal is None:
        pedestal = masters.get('bias')
    flat = masters.get('flat')
    flat_norm = None
    if flat is not None:
        fm = float(np.median(flat))
        if fm > 1e-6:
            flat_norm = np.clip(np.asarray(flat, np.float32) / fm, 0.2, 5.0)
    shapes, dens = [], []
    for p in picks:
        try:
            data, hdr = load_frame(p, replicate_mono=False)
            data = np.asarray(data, dtype=np.float32)
            if data.ndim != 2:
                continue
            if pedestal is not None and pedestal.shape == data.shape:
                data = data - pedestal
            if flat_norm is not None and flat_norm.shape == data.shape:
                data = data / flat_norm
            planes = bayer_planes(data, hdr.get('BAYERPAT', ''))
            if planes is None:
                continue
            small = _block(planes, *grid_shape(data.shape))
            s, d = frame_shape_fraction(small)
            if s is not None:
                shapes.append(s)
                dens.append(d)
        except Exception as e:
            if verbose:
                safe_print(f"    learned vignette: {os.path.basename(p)} skipped ({e})")
    if len(shapes) < max(3, len(picks) // 2):
        return None, float(np.median(dens)) if dens else 0.0, len(shapes)
    return remove_plane(np.median(np.stack(shapes), axis=0)), float(np.median(dens)), len(shapes)


def remove_plane(shape: np.ndarray) -> np.ndarray:
    """*shape* minus its least-squares plane per channel. A plane is each night's light-pollution
    tilt as much as the sensor's: it differs from session to session, so keeping it only adds
    scatter to the median, and every background method (plane, DBE, mesh) removes planes itself."""
    H, W = shape.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    A = np.column_stack([np.ones(H * W), (xx / W - 0.5).ravel(), (yy / H - 0.5).ravel()])
    out = np.empty_like(shape, dtype=np.float32)
    for c in range(shape.shape[2]):
        v = shape[..., c].ravel().astype(np.float64)
        out[..., c] = (v - A @ np.linalg.lstsq(A, v, rcond=None)[0]).reshape(H, W)
    return out


# ----------------------------------------------------------------------------- pipeline hooks
def prepare(frames: dict, masters: dict, args, root: Optional[str] = None, quiet: bool = False) -> None:
    """Called from ``cli._build_masters``: learn from this session and, when the camera has
    enough other sessions, put the map in ``masters['vignette_frac']``. *quiet* (on through the
    auto advisor rather than asked for): no line for a session that cannot take part (mono,
    no dark or bias), since every such run would print it."""
    def _skip(msg: str) -> None:
        if not quiet:
            safe_print(msg)

    items = list(frames.get('light') or [])
    masters['vignette_frac'] = None
    if not items:
        return
    t0 = time.time()
    lights = [str(getattr(f, 'path', f)) for f in items]
    try:
        hdr = getattr(items[0], 'header', None)
        if hdr is None:
            from astropy.io import fits
            hdr = fits.getheader(lights[0])
        shape = (int(hdr.get('NAXIS2', 0) or 0), int(hdr.get('NAXIS1', 0) or 0))
    except Exception as e:
        _skip(f"  Learned vignette: skipped ({e})")
        return
    if str(hdr.get('BAYERPAT', '')).strip().upper() not in _PLANES or min(shape) < 64:
        _skip("  Learned vignette: skipped (needs raw Bayer frames)")
        return
    if masters.get('dark') is None and masters.get('bias') is None:
        _skip("  Learned vignette: skipped (needs a dark or bias to remove the sensor offset)")
        return
    key = camera_key(hdr, shape)
    sid = session_id(lights, hdr)
    vmap, n_other = learned_map(key, exclude_id=sid, root=root)
    if vmap is not None and masters.get('vignette') is not None:
        safe_print("  Learned vignette: --vignette-map given, so the learned map is not applied")
        vmap = None
    if vmap is not None:
        masters['vignette_frac'] = vmap
        args._learned_vignette_digest = hashlib.sha1(vmap.tobytes(), usedforsecurity=False).hexdigest()[:12]
        span = [float(np.ptp(vmap[..., c])) * 100 for c in range(3)]
        safe_print(f"  ✓ Learned vignette: applied, from {n_other} earlier sessions of this camera "
                   f"(span R/G/B {span[0]:.1f}/{span[1]:.1f}/{span[2]:.1f}% of sky)")
    else:
        safe_print(f"  Learned vignette: {n_other} earlier session(s) of this camera; "
                   f"applied from {MIN_SESSIONS}")
    if getattr(args, 'dry_run', False) or getattr(args, 'health_check', False):
        return
    s, dense, used = measure_session(lights, masters)
    if s is None:
        if used or len(lights) >= MIN_LIGHTS:
            safe_print("  Learned vignette: this session not learned from (too few usable frames)")
        return
    if dense > DENSE_FRACTION:
        safe_print(f"  Learned vignette: this session not learned from (target covers "
                   f"{dense:.0%} of the frame)")
        return
    label = f"{hdr.get('OBJECT', '')}|{hdr.get('DATE-OBS', '')}"
    try:
        total = save_session(key, sid, label, s, root=root)
        safe_print(f"  Learned vignette: learned from this session ({used} frames, "
                   f"{time.time() - t0:.1f} s); {total} stored for this camera")
    except OSError as e:
        safe_print(f"  Learned vignette: could not save ({e})")


_FULL_CACHE: Dict[tuple, np.ndarray] = {}


def _full_res(frac_map: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """The coarse map at full frame size, made once per map and frame size (per process)."""
    key = (hashlib.sha1(np.ascontiguousarray(frac_map).tobytes(), usedforsecurity=False).hexdigest(), shape)
    full = _FULL_CACHE.get(key)
    if full is None:
        from scipy.ndimage import zoom
        zy, zx = shape[0] / frac_map.shape[0], shape[1] / frac_map.shape[1]
        full = zoom(frac_map, (zy, zx, 1.0), order=3)[:shape[0], :shape[1], :]
        if full.shape[:2] != shape:
            pad = ((0, shape[0] - full.shape[0]), (0, shape[1] - full.shape[1]), (0, 0))
            full = np.pad(full, pad, mode='edge')
        full = np.ascontiguousarray(full, dtype=np.float32)
        _FULL_CACHE.clear()
        _FULL_CACHE[key] = full
    return full


def apply_fraction(rgb: np.ndarray, frac_map: np.ndarray) -> np.ndarray:
    """Subtract ``frac_map x the frame's own sky level`` per channel (debayered RGB, sensor space).
    The sky level is the 30th percentile of a sparse sample, so a bright target does not raise it."""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return rgb
    full = _full_res(frac_map, rgb.shape[:2])
    out = rgb.astype(np.float32, copy=True)
    for c in range(3):
        sub = out[::16, ::16, c]
        sub = sub[np.isfinite(sub)]
        sky = float(np.percentile(sub, 30)) if sub.size else 0.0
        if np.isfinite(sky) and sky > 0:
            out[..., c] -= full[..., c] * sky
    return out


def summary(root: Optional[str] = None) -> Dict[str, int]:
    """{camera key: stored sessions} (for reports and tests)."""
    d = root or store_dir()
    if not os.path.isdir(d):
        return {}
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith('.npz') and '.tmp' not in f:
            out[f[:-4]] = len(load_store(f[:-4], d)[0])
    return out
