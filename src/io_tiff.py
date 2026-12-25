"""tifffile-based loader for 16/32-bit linear TIFF astro images.

Common intermediate/export format from acquisition software (N.I.N.A.,
SharpCap) and other stacking tools (PixInsight, DeepSkyStacker). Returns a
(float32 array, header dict) pair compatible with the FITS/RAW load path.

TIFF carries no standard tag for Bayer pattern, exposure time, or ISO the way
FITS headers or RAW EXIF do. A 3-channel TIFF is treated as already-debayered
RGB (passed through untouched, matching how a pre-debayered FITS/RAW frame is
handled). A 2-D (mono) TIFF is genuinely ambiguous -- it could be a real
monochrome capture or an undemosaiced Bayer export with no way to tell them
apart from the file alone -- so it is left as a bare 2-D array and falls
through to the pipeline's existing session-Bayer/RGGB default, exactly like a
headerless FITS Bayer frame. Supply a `.json` sidecar with a `bayerPattern`
key (the same mechanism already used for FITS/RAW) to override this.
"""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

_log = logging.getLogger("originstack")

TIFF_EXTENSIONS: Tuple[str, ...] = ('.tif', '.tiff')

try:
    import tifffile as _tifffile
    HAS_TIFFFILE = True
except Exception:
    _tifffile = None  # type: ignore[assignment]
    HAS_TIFFFILE = False


def _colour_axis(shape: Tuple[int, ...], axes: str) -> int:
    """Which axis of a 3-D image holds its colours: 0 for ``(3, H, W)`` (planar storage, or
    three grey pages), 2 for ``(H, W, 3)``. More pages than colours is a stack of images,
    refused: read as one, it was cut to three columns."""
    if axes.endswith('S') or (shape[2] <= 4 and shape[0] > 4):
        return 2
    if axes.startswith('S') or shape[0] <= 4:
        return 0
    raise ValueError(f'the TIFF file holds {shape[0]} images; save one image per file')


def _channels_last(data: np.ndarray, axes: str) -> np.ndarray:
    """``(H, W)`` or ``(H, W, 3)`` from what tifffile returns, alpha left out."""
    if data.ndim != 3:
        if data.ndim == 2:
            return data
        raise ValueError(f'not a single image: shape {data.shape}')
    data = np.moveaxis(data, _colour_axis(data.shape, axes), 2)
    return data[:, :, :3] if data.shape[2] >= 3 else data[:, :, 0]


def read_tiff_header(path: str) -> dict:
    """Read shape/dtype from TIFF tags only, without decoding pixel data."""
    hdr: dict = {'_TIFF_FILE': True, 'IMAGETYP': 'Light Frame'}
    if not HAS_TIFFFILE:
        return hdr
    try:
        with _tifffile.TiffFile(path) as tf:
            series = tf.series[0]
            shape, axes = tuple(series.shape), series.axes
            if series.dtype is not None and series.dtype.kind == 'f':
                hdr['_FLOAT_DATA'] = True
        if len(shape) == 3:
            k = _colour_axis(shape, axes)
            shape = tuple(n for i, n in enumerate(shape) if i != k) + (min(shape[k], 3),)
            if shape[2] < 3:
                shape = shape[:2]
        hdr['NAXIS'] = len(shape)
        hdr['NAXIS2'] = shape[0]
        hdr['NAXIS1'] = shape[1]
        if len(shape) == 3:
            hdr['NAXIS3'] = shape[2]
    except Exception:
        _log.debug("read_tiff_header: ignored error", exc_info=True)
    return hdr


def read_tiff(path: str) -> Tuple[np.ndarray, dict]:
    """Load a TIFF file and return ``(float32_array, header_dict)``.

    Returns a 2-D array for mono/Bayer-mosaic TIFFs (routes through the
    pipeline's normal debayer step) or ``(H, W, 3)`` for already-RGB TIFFs
    (passed through untouched, same as a pre-debayered FITS/RAW frame).
    """
    if not HAS_TIFFFILE:
        raise RuntimeError(
            f"tifffile is not installed — cannot load TIFF file: {path}\n"
            "Install with: pip install tifffile"
        )
    with _tifffile.TiffFile(path) as tf:
        series = tf.series[0]
        data = _channels_last(series.asarray(), series.axes)
    is_float = data.dtype.kind == 'f'
    # No rescaling: integer sample values are cast to float32 as-is (same
    # convention as load_fits, which never normalises pixel values either) so
    # a TIFF light stays on the same ADU-count scale as sibling FITS/RAW
    # calibration frames -- rescaling here would silently break bias/dark/flat
    # subtraction against calibration masters built from a different format.
    # (0..1 floats are put on that scale by load_frame, in every format alike.)
    data = np.ascontiguousarray(data, dtype=np.float32)

    hdr: dict = {
        '_TIFF_FILE': True,
        'IMAGETYP': 'Light Frame',
        'NAXIS': data.ndim,
        'NAXIS2': data.shape[0],
        'NAXIS1': data.shape[1],
    }
    if data.ndim == 3:
        hdr['NAXIS3'] = data.shape[2]
    if is_float:
        hdr['_FLOAT_DATA'] = True
    return data, hdr
