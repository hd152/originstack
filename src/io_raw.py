"""rawpy-based loader for DSLR/mirrorless RAW files.

Reads the raw Bayer mosaic directly (no in-camera demosaicing) and returns a
(float32 array, header dict) pair that is compatible with the FITS load path.
The existing debayer step (bilinear / Malvar / VNG) then handles demosaicing.

Supported extensions: CR2, CR3, NEF, ARW, DNG, ORF, RW2, RAF, PEF, 3FR, …
"""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

_log = logging.getLogger("originstack")

# Canonical set of extensions handled by rawpy
RAW_EXTENSIONS: Tuple[str, ...] = (
    '.cr2', '.cr3',               # Canon
    '.nef', '.nrw',               # Nikon
    '.arw', '.srf', '.sr2',       # Sony
    '.dng',                       # Adobe Digital Negative (multi-vendor)
    '.orf',                       # Olympus / OM System
    '.rw2', '.rwl',               # Panasonic / Leica
    '.raf',                       # Fujifilm
    '.pef', '.ptx',               # Pentax
    '.3fr',                       # Hasselblad
    '.mrw',                       # Minolta
    '.x3f',                       # Sigma
    '.iiq',                       # Phase One
)

try:
    import rawpy as _rawpy
    HAS_RAWPY = True
except Exception:
    _rawpy = None  # type: ignore[assignment]
    HAS_RAWPY = False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _margin_phase(raw) -> Tuple[int, int]:
    """(top_margin, left_margin) mod 2 for the visible-area crop.

    ``raw_pattern`` / ``raw_color`` are defined "relative to the full RAW
    size" (rawpy docs), but ``read_raw`` returns ``raw_image_visible``, which
    is cropped by those margins. When a margin is odd the CFA phase of the
    visible top-left pixel differs from ``raw_pattern[0, 0]``, so the pattern
    must be shifted to visible-image coordinates. Returns (0, 0) when the
    margins are unavailable (e.g. a test mock)."""
    try:
        return int(raw.sizes.top_margin) % 2, int(raw.sizes.left_margin) % 2
    except Exception:
        return 0, 0


def _visible_raw_pattern(raw) -> np.ndarray:
    """2×2 CFA colour-index tile as seen at ``raw_image_visible[0, 0]``.

    Phase-shifts the full-frame ``raw_pattern`` by the (odd) crop margins so the
    black-level channel assignment and BAYERPAT string stay correct on sensors
    whose visible area starts on an odd row/column. For any standard 2×2 CFA
    this equals ``raw_colors_visible[:2, :2]`` but uses metadata only, so it
    never forces a pixel unpack in the header-only scan path."""
    pattern = np.asarray(raw.raw_pattern)
    tm, lm = _margin_phase(raw)
    if tm or lm:
        pattern = np.roll(pattern, shift=(-tm, -lm), axis=(0, 1))
    return pattern.astype(int)


def _bayer_pattern_str(raw) -> str:
    """Convert rawpy's raw_pattern matrix + color_desc to 'RGGB' / 'BGGR' etc.,
    in visible-image coordinates (margin-corrected)."""
    try:
        desc = raw.color_desc.decode('ascii')   # e.g. b'RGBG' → 'RGBG'
        pattern = _visible_raw_pattern(raw)      # 2×2 int array (visible origin)
        return ''.join(desc[int(pattern[r, c])] for r in range(2) for c in range(2))
    except Exception:
        return 'RGGB'


def _is_monochrome(raw) -> bool:
    """A RAW with no colour filter array: LibRaw reports one colour (``num_colors == 1``),
    as for a monochrome DNG or a camera made monochrome. A missing CFA pattern alone is not
    enough (a Foveon file has none and is colour)."""
    n = getattr(raw, 'num_colors', None)
    return isinstance(n, (int, np.integer)) and not isinstance(n, bool) and int(n) == 1


def _pattern_str(raw) -> str:
    """``BAYERPAT`` for this RAW: its CFA pattern, or ``'MONO'`` for a monochrome sensor."""
    return 'MONO' if _is_monochrome(raw) else _bayer_pattern_str(raw)


def _exif_from_pillow(path: str) -> dict:
    """Exposure, ISO and camera from the file's EXIF, through Pillow's public
    ``getexif()``: most RAW formats (CR2, NEF, ARW, DNG, ...) are TIFF containers, and
    exposure and ISO sit in the Exif sub-IFD. ``_getexif()`` exists on JPEG images only,
    so on a CR2 it raised and every RAW frame came without EXPTIME and ISO (darks then
    could not be matched or scaled). Formats Pillow cannot open (CR3) give {}."""
    try:
        from PIL import ExifTags
        from PIL import Image as _Img
        with _Img.open(path) as img:
            base = img.getexif()
            sub = base.get_ifd(ExifTags.IFD.Exif)
        out: dict = {}
        et = sub.get(0x829A)                       # ExposureTime
        if et is not None:
            try:
                out['EXPTIME'] = float(et)
            except (TypeError, ValueError, ZeroDivisionError):
                try:
                    out['EXPTIME'] = float(et[0]) / float(et[1])
                except Exception:
                    _log.debug("_exif_from_pillow: unreadable ExposureTime %r", et)
        iso = sub.get(0x8827)                      # ISOSpeedRatings
        if isinstance(iso, (tuple, list)):
            iso = iso[0] if iso else None
        if iso is not None:
            try:
                out['ISO'] = out['ISOSPEED'] = int(iso)
            except (TypeError, ValueError):
                _log.debug("_exif_from_pillow: unreadable ISO %r", iso)
        model, make = base.get(0x0110), base.get(0x010F)
        if model:
            out['INSTRUME'] = str(model).strip().strip(chr(0))
        if make:
            out['TELESCOP'] = str(make).strip().strip(chr(0))
        return out
    except Exception:
        _log.debug("_exif_from_pillow: no EXIF from %s", path, exc_info=True)
        return {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def read_raw_header(path: str) -> dict:
    """Read metadata from a RAW file without decoding pixel data.

    Returns a dict shaped like the FITS header dicts used elsewhere.
    Used by frame_discovery for fast header-only scanning.
    """
    hdr: dict = {'_RAW_FILE': True, 'IMAGETYP': 'Light Frame'}
    if not HAS_RAWPY:
        return hdr
    try:
        with _rawpy.imread(path) as raw:
            sz = raw.sizes
            hdr.update({
                'NAXIS':   2,
                'NAXIS1':  sz.width,
                'NAXIS2':  sz.height,
                'BAYERPAT': _pattern_str(raw),
                'COLORTYP': _pattern_str(raw),
            })
        hdr.update(_exif_from_pillow(path))
    except Exception:
        _log.debug("read_raw_header: ignored error", exc_info=True)
    return hdr


def read_raw(path: str) -> tuple:
    """Load a RAW file and return ``(float32_bayer_mosaic, header_dict)``.

    The Bayer mosaic is in the camera's own units, black level included, as a FITS
    camera delivers it: the bias and dark frames take the offset out, and their noise
    keeps both signs. (Black-subtracted, clipped at zero and scaled to [0, 1], a
    Canon's bias read 0.0 +- 0.0 and every light failed the flat-image check.) The
    header carries BAYERPAT / COLORTYP so the debayer step knows how to demosaic
    the returned 2-D array, and the black and white levels for reference.
    """
    if not HAS_RAWPY:
        raise RuntimeError(
            f"rawpy is not installed — cannot load RAW file: {path}\n"
            "Install with: pip install rawpy"
        )
    with _rawpy.imread(path) as raw:
        sz = raw.sizes
        bayer_str = _pattern_str(raw)
        hdr: dict = {
            'NAXIS':    2,
            'NAXIS1':   sz.width,
            'NAXIS2':   sz.height,
            'BAYERPAT': bayer_str,
            'COLORTYP': bayer_str,
            'IMAGETYP': 'Light Frame',
            '_RAW_FILE': True,
        }
        hdr.update(_exif_from_pillow(path))

        # Raw Bayer mosaic as float32, in ADU
        bayer = raw.raw_image_visible.copy().astype(np.float32)
        bl_per_ch = raw.black_level_per_channel
        if bl_per_ch is not None:
            try:
                hdr['BLKLEVEL'] = float(np.mean([float(b) for b in bl_per_ch]))
            except (TypeError, ValueError):
                pass
        if raw.white_level:
            hdr['SATURATE'] = float(raw.white_level)

    return bayer, hdr
