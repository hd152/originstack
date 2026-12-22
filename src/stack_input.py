"""Read a stacked image from anywhere for ``--from-stack`` (Phase 4 alone).

OriginStack's own linear FITS (``RAWSTACK``) goes through ``merge.load_merge_stack`` as before.
Anything else -- a Siril, DeepSkyStacker, Seestar or StackingWizard stack, the Celestron Origin's
own ``FinalStackedMaster.tiff`` -- is read here: FITS, TIFF or XISF, colour or mono, integer or
float. Phase 4 assumes *linear* data, so an image that is already stretched (a JPEG, a finished
picture) is refused with a reason instead of being processed into nonsense.

What a foreign stack lacks is filled in where it can be:
* the brightness range: 0..1 floats (Siril, PixInsight) are put on the 0..65535 scale the Phase 4
  constants were tuned on;
* where it points: RA/Dec/scale keywords for the local plate solver, or for an Origin TIFF the
  session's ``info.json`` beside it (``position_hint``);
* the target's name, for the ``--auto`` presets (``OBJECT`` or the session's object name).
"""
from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, Tuple

import numpy as np

_log = logging.getLogger("originstack")

STACK_EXTS = ('.fits', '.fit', '.fts', '.fits.fz', '.tif', '.tiff', '.xisf')
REFUSED_EXTS = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif')
FULL_SCALE = 65535.0
# Below this, a warning that the image may already be stretched -- only a warning: measured
# 2026-12-02, linear stacks read 313-2713 (an Origin TIFF of M64 313, comet stacks ~420) and
# stretched JPEGs 64-499 (one with a clipped black sky: infinite), so the ranges overlap and a
# refusal would turn away good stacks. 8-bit files are refused outright: they are always
# stretched.
WARN_LINEAR_DYNAMIC = 150.0


class NotAStackError(ValueError):
    """The file cannot be used as a linear stack (format, shape, or already stretched)."""


def is_stack_file(path: str) -> bool:
    p = path.lower()
    return any(p.endswith(e) for e in STACK_EXTS)


def _to_hwc3(a: np.ndarray, name: str) -> Tuple[np.ndarray, bool]:
    """(H, W, 3) float32 from (3, H, W), (H, W, 3), (H, W, 4) or mono (H, W); mono flag."""
    a = np.asarray(a)
    a = np.squeeze(a)
    if a.ndim == 2:
        return np.repeat(a.astype(np.float32)[..., None], 3, axis=2), True
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[2] not in (3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 3 and a.shape[2] in (3, 4):
        return np.ascontiguousarray(a[..., :3], dtype=np.float32), False
    raise NotAStackError(f"{name}: expected a colour or mono image, got shape {a.shape}")


def _read_fits(path: str):
    from src import fits_file as fits
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if getattr(hdu, 'data', None) is not None and np.asarray(hdu.data).ndim >= 2:
                return np.asarray(hdu.data), fits.Header(hdu.header)
    raise NotAStackError(f"{os.path.basename(path)}: no image in the FITS file")


def _read_tiff(path: str):
    from src import fits_file as fits
    try:
        import tifffile
    except ImportError as exc:
        raise NotAStackError("reading a TIFF stack needs tifffile (pip install tifffile)") from exc
    return np.asarray(tifffile.imread(path)), fits.Header()


def _read_xisf(path: str):
    from src import fits_file as fits
    from src.io_xisf import read_xisf
    data, hdr = read_xisf(path)
    h = fits.Header()
    for k, v in (hdr or {}).items():
        try:
            if isinstance(v, (str, int, float, bool)) and len(str(k)) <= 8:
                h[str(k)] = v
        except (ValueError, KeyError):
            continue
    return np.asarray(data), h


def linear_dynamic(rgb: np.ndarray) -> float:
    """How far the brightest light reaches above the sky, in sky-noise units: the maximum of
    the 3x3-median-filtered luminance (lone hot pixels do not count), over the robust sky
    sigma. Not a high percentile: the Origin's TIFF has few bright stars, and its 99.99th
    percentile is faint sky (94 sigma), while its brightest star reaches ~1300."""
    from scipy import ndimage
    lum = rgb.mean(axis=2)
    sub = lum[::4, ::4] if lum.size > 4_000_000 else lum
    sub = sub[np.isfinite(sub)]
    med = float(np.median(sub))
    sigma = 1.4826 * float(np.median(np.abs(sub - med)))
    top = float(np.max(ndimage.median_filter(lum, size=3)))
    return (top - med) / sigma if sigma > 0 else float('inf')


def position_hint(path: str, header) -> Dict[str, Any]:
    """Pointing and target name for a stack without them, from the Origin session folder the
    file sits in (``info.json``): RA/DEC in degrees, CDELT (deg/px) and OBJECT, written into
    ``header`` where missing. Returns what was added."""
    added: Dict[str, Any] = {}
    try:
        from src.session_info import load_session_info
        si = load_session_info(os.path.dirname(os.path.abspath(path)))
    except Exception as exc:
        _log.debug("no session info beside %s: %s", path, exc)
        return added
    if si is None:
        return added
    if si.ra_rad is not None and si.dec_rad is not None and 'RA' not in header:
        header['RA'] = (math.degrees(si.ra_rad) % 360.0, '[deg] pointing (info.json)')
        header['DEC'] = (math.degrees(si.dec_rad), '[deg] pointing (info.json)')
        added['RA'], added['DEC'] = header['RA'], header['DEC']
        if si.fov_x_rad and si.image_width and 'CDELT1' not in header and 'CD1_1' not in header:
            scale = math.degrees(si.fov_x_rad) / si.image_width
            header['CDELT1'] = (scale, '[deg/px] scale (info.json)')
            header['CDELT2'] = (scale, '[deg/px] scale (info.json)')
            added['CDELT1'] = scale
    if si.object_name and not str(header.get('OBJECT', '')).strip():
        header['OBJECT'] = (si.object_name, 'target (info.json)')
        added['OBJECT'] = si.object_name
    return added


def _refuse_own_processed(path: str) -> None:
    """OriginStack's own *post-processed* files are not stacks to post-process again (twice
    through Phase 4: the background taken twice, the noise reduced twice): a FITS it wrote
    without ``RAWSTACK`` (comet-mode stacks excepted: they are linear), or the ``.tiff``/``.xisf``
    export beside a linear ``<stem>.fits``. The message names the file to open instead."""
    from src import fits_file as fits
    name = os.path.basename(path)
    stem, ext = os.path.splitext(path)
    if ext.lower() in ('.fits', '.fit', '.fts'):
        try:
            hdr = fits.getheader(path)
        except Exception:
            return
        creator = str(hdr.get('CREATOR', '')).lower()
        if (creator.startswith('originstack') and not hdr.get('RAWSTACK', False)
                and 'comet' not in creator):
            raise NotAStackError(f"{name} was written by OriginStack but is not its linear stack "
                                 "(RAWSTACK); open the main .fits of that run instead")
        return
    if ext.lower() in ('.tif', '.tiff', '.xisf'):
        linear = stem + '.fits'
        try:
            own = os.path.isfile(linear) and bool(fits.getheader(linear).get('RAWSTACK', False))
        except Exception:
            own = False
        if own:
            raise NotAStackError(f"{name} is OriginStack's post-processed export; open "
                                 f"{os.path.basename(linear)} (the linear stack) instead")


def load_stack_any(path: str) -> Tuple[np.ndarray, Any, Dict[str, Any]]:
    """(H, W, 3) float32 linear stack, its FITS header, and notes about the input.

    ``notes``: ``external`` (not an OriginStack stack), ``mono``, ``scaled`` (the factor applied
    to 0..1 floats), ``dynamic`` (``linear_dynamic``), ``warning`` (may be stretched), ``hint``
    (keywords added from ``info.json``). Raises ``NotAStackError`` with a reason the user can
    act on."""
    name = os.path.basename(path)
    low = path.lower()
    if low.endswith(REFUSED_EXTS):
        raise NotAStackError(f"{name}: an 8-bit picture is already stretched; Phase 4 needs the "
                             "linear stack (FITS, 16/32-bit TIFF or XISF) it was made from")
    if not os.path.isfile(path):
        raise NotAStackError(f"{name}: no such file")
    _refuse_own_processed(path)
    if low.endswith(('.fits', '.fit', '.fts', '.fits.fz')):
        from src import fits_file as fits
        if bool(fits.getheader(path).get('RAWSTACK', False)):
            from src.merge import load_merge_stack
            stacked, _meta = load_merge_stack(path)
            return stacked, fits.getheader(path), {'external': False}
        data, header = _read_fits(path)
    elif low.endswith(('.tif', '.tiff')):
        data, header = _read_tiff(path)
    elif low.endswith('.xisf'):
        data, header = _read_xisf(path)
    else:
        raise NotAStackError(f"{name}: not a FITS, TIFF or XISF file")
    if data.dtype == np.uint8:
        raise NotAStackError(f"{name}: 8-bit data is already stretched; use the linear stack")
    rgb, mono = _to_hwc3(data, name)
    finite = np.isfinite(rgb)
    if not finite.all():
        rgb = np.where(finite, rgb, np.nanmedian(rgb)).astype(np.float32)
    notes: Dict[str, Any] = {'external': True, 'mono': mono, 'scaled': 1.0}
    if np.issubdtype(data.dtype, np.floating) and float(np.max(rgb)) <= 1.5:
        rgb *= np.float32(FULL_SCALE)                      # Siril / PixInsight 0..1
        notes['scaled'] = FULL_SCALE
    dyn = linear_dynamic(rgb)
    notes['dynamic'] = dyn
    if dyn < WARN_LINEAR_DYNAMIC:
        notes['warning'] = (f"{name} may already be stretched (its brightest light is only "
                            f"{dyn:.0f} sky-noise units above the sky). Phase 4 expects the "
                            "linear stack; if the result looks wrong, use the file the picture "
                            "was made from.")
    notes['hint'] = position_hint(path, header)
    return rgb, header, notes
