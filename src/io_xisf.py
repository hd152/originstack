"""Hand-rolled reader for PixInsight XISF 1.0 files.

Counterpart to ``src/xisf_writer.py``. Covers the common/simple case this
codebase's own writer produces, and most straightforward external exports:
uncompressed, attached (not embedded/inline) pixel data, Float32/UInt16/
UInt32/UInt8 sample format, mono or RGB, planar or normal pixel storage
(planar when the file does not say, as PixInsight leaves it out).
Checked against files PixInsight 1.9.3-1.9.5 wrote.
Compressed blocks, embedded/inline data, and other sample formats or colour
spaces raise a clear error naming what is unsupported rather than silently
misreading.

XISF layout (see xisf_writer.py's module docstring for the exact byte
layout this writer produces; this reader follows the general XISF 1.0
spec so it can also read files from other tools):
  Bytes 0-7:    signature "XISF0100"
  Bytes 8-11:   uint32 LE  length of the XML header block (NOT including
                            this 16-byte preamble)
  Bytes 12-15:  uint32 LE  reserved
  Bytes 16-N:   XML header (UTF-8)
  Bytes N-pad:  zero padding
  attachment:   raw pixel data at the byte offset named in the Image
                element's ``location`` attribute
"""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from typing import List, Optional, Tuple

import numpy as np

XISF_EXTENSIONS: Tuple[str, ...] = ('.xisf',)

_XISF_NS = '{http://www.pixinsight.com/xisf}'
_SIGNATURE = b'XISF0100'
_BAYER = frozenset({'RGGB', 'BGGR', 'GRBG', 'GBRG'})
# Keywords that describe a FITS file's own layout, not the image: the geometry says that here.
_LAYOUT_KEYWORDS = frozenset({'SIMPLE', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'NAXIS3', 'EXTEND',
                              'BZERO', 'BSCALE', 'COMMENT', 'HISTORY', 'END'})

_SAMPLE_DTYPES = {
    'UInt8': np.uint8,
    'UInt16': np.uint16,
    'UInt32': np.uint32,
    'Float32': np.float32,
    'Float64': np.float64,
}


def _children(el: ET.Element, name: str) -> List[ET.Element]:
    """Child elements called ``name``, with or without the XISF namespace declared."""
    return el.findall(f'{_XISF_NS}{name}') or el.findall(name)


def _find_image_element(root: ET.Element) -> ET.Element:
    images = _children(root, 'Image')
    if not images:
        raise ValueError('XISF file has no <Image> element')
    return images[0]        # the main image; PixInsight writes rejection maps and masks after it


def _parse_xisf_preamble(fh) -> Tuple[ET.Element, ET.Element]:
    """Read and validate the 16-byte preamble + XML header block.

    Returns (root_element, image_element).
    """
    preamble = fh.read(16)
    if len(preamble) < 16 or preamble[:8] != _SIGNATURE:
        raise ValueError(
            f'Not a supported XISF file (expected signature {_SIGNATURE!r}, '
            f'got {preamble[:8]!r})'
        )
    header_length, _reserved = struct.unpack('<II', preamble[8:16])
    xml_bytes = fh.read(header_length)
    # XISF headers come from local capture-software output (same trust
    # boundary as the FITS files this pipeline already processes, see
    # SECURITY.md), not attacker-supplied network input; stdlib
    # ElementTree's entity-expansion risk doesn't apply to a bounded local
    # astro file header, and adding defusedxml as a dependency for it would
    # cut against this codebase's stdlib-only-where-reasonable stance.
    root = ET.fromstring(xml_bytes)  # nosec B314
    return root, _find_image_element(root)


def _parse_geometry(geometry: str) -> Tuple[int, int, int]:
    parts = [int(p) for p in geometry.split(':')]
    if len(parts) == 2:
        w, h = parts
        c = 1
    elif len(parts) == 3:
        w, h, c = parts
    else:
        raise ValueError(f'Unsupported XISF geometry: {geometry!r}')
    return w, h, c


def _keyword_value(text: str):
    """A FITSKeyword's value: quoted text is a string (even ``'2026'``), ``T``/``F`` a
    logical, the rest an int, a float or, failing those, text as it is."""
    t = text.strip()
    if len(t) >= 2 and t[0] == t[-1] == "'":
        return t[1:-1].replace("''", "'").rstrip()
    if t in ('T', 'F'):
        return t == 'T'
    for cast in (int, float):
        try:
            return cast(t)
        except ValueError:
            continue
    return text


def _keyword_elements(root: ET.Element, image_el: ET.Element) -> List[ET.Element]:
    """The image's ``FITSKeyword`` elements: children of ``Image``, else of the file's root.
    OriginStack up to 2.32 wrote them as ``FITSKeywords/Keyword``."""
    for wrapper in _children(image_el, 'FITSKeywords'):
        return list(wrapper)
    return _children(image_el, 'FITSKeyword') or _children(root, 'FITSKeyword')


def _cfa_pattern(root: ET.Element, image_el: ET.Element, hdr: dict) -> Optional[str]:
    """The Bayer pattern of a one-channel image that is still a colour mosaic, else None.

    A ``ColorFilterArray`` element says it is one. PixInsight's calibrated, not yet debayered
    frames carry only the camera's ``BAYERPAT`` keyword, which also stays in a debayered image
    and in a channel taken from one: those are told by the ``PCL:CFASourcePattern`` property."""
    for cfa in _children(image_el, 'ColorFilterArray') or _children(root, 'ColorFilterArray'):
        pattern = str(cfa.get('pattern', '')).strip().upper()
        if pattern in _BAYER:
            return pattern
    if any(p.get('id') == 'PCL:CFASourcePattern' for p in _children(image_el, 'Property')):
        return None
    pattern = str(hdr.get('BAYERPAT') or '').strip().upper()
    return pattern if pattern in _BAYER else None


def _image_element_to_header(root: ET.Element, image_el: ET.Element) -> dict:
    hdr: dict = {'_XISF_FILE': True, 'IMAGETYP': 'Light Frame'}
    for kw in _keyword_elements(root, image_el):
        name, value = (kw.get('name') or '').strip().upper(), kw.get('value')
        if name and value is not None and name not in _LAYOUT_KEYWORDS:
            hdr[name] = _keyword_value(value)
    w, h, c = _parse_geometry(image_el.get('geometry', ''))
    hdr['NAXIS'] = 3 if c > 1 else 2
    hdr['NAXIS1'] = w
    hdr['NAXIS2'] = h
    if c > 1:
        hdr['NAXIS3'] = c
    else:
        pattern = _cfa_pattern(root, image_el, hdr)
        hdr['BAYERPAT'] = pattern or 'MONO'     # MONO: a grey image, whatever camera took it
    if image_el.get('sampleFormat', '').startswith('Float'):
        hdr['_FLOAT_DATA'] = True
    return hdr


def read_xisf_header(path: str) -> dict:
    """Read shape/metadata from an XISF file without decoding pixel data."""
    try:
        with open(path, 'rb') as fh:
            root, image_el = _parse_xisf_preamble(fh)
        return _image_element_to_header(root, image_el)
    except Exception:
        return {'_XISF_FILE': True, 'IMAGETYP': 'Light Frame'}


def read_xisf(path: str) -> Tuple[np.ndarray, dict]:
    """Load an XISF file and return ``(float32_array, header_dict)``.

    Returns ``(H, W, 3)`` for RGB and ``(H, W)`` for a one-channel image. The
    header's ``BAYERPAT`` says what the latter is: a pattern for a frame that is
    still a colour mosaic (``_cfa_pattern``; debayered like a raw FITS frame),
    ``MONO`` for a grey one, which ``load_frame`` replicates. Values are the
    file's own: ``load_frame`` puts 0..1 frames on the 0..65535 scale.
    """
    with open(path, 'rb') as fh:
        root, image_el = _parse_xisf_preamble(fh)

        compression = image_el.get('compression')
        if compression:
            raise NotImplementedError(
                f'XISF compression ({compression!r}) is not supported by this '
                f'reader: {path}'
            )

        sample_format = image_el.get('sampleFormat', 'Float32')
        dtype = _SAMPLE_DTYPES.get(sample_format)
        if dtype is None:
            raise ValueError(
                f'Unsupported XISF sampleFormat {sample_format!r} in {path} '
                f'(supported: {sorted(_SAMPLE_DTYPES)})'
            )
        dtype = np.dtype(dtype)
        if image_el.get('byteOrder', 'little') == 'big':
            dtype = dtype.newbyteorder('>')

        color_space = image_el.get('colorSpace', 'Gray')
        if color_space not in ('Gray', 'RGB'):
            raise ValueError(
                f'Unsupported XISF colorSpace {color_space!r} in {path} '
                f'(supported: Gray, RGB)'
            )

        location = image_el.get('location', '')
        if not location.startswith('attachment:'):
            kind = location.split(':', 1)[0] if location else '(missing)'
            raise NotImplementedError(
                f'XISF location type {kind!r} is not supported by this reader '
                f'(only "attachment" blocks are); install the xisf package for '
                f'full XISF compatibility: {path}'
            )
        _, offset_str, size_str = location.split(':')[:3]
        offset, size = int(offset_str), int(size_str)

        w, h, c = _parse_geometry(image_el.get('geometry', ''))
        storage = image_el.get('pixelStorage', 'Planar')    # the spec's default

        fh.seek(offset)
        raw = fh.read(size)

    if len(raw) < w * h * c * dtype.itemsize:
        raise ValueError(f'XISF file is cut short: {path}')
    flat = np.frombuffer(raw, dtype=dtype, count=w * h * c)
    if storage == 'Normal':
        data = flat.reshape(h, w, c)
    else:
        data = flat.reshape(c, h, w).transpose(1, 2, 0)

    hdr = _image_element_to_header(root, image_el)
    if color_space == 'Gray' or c == 1:
        return np.ascontiguousarray(data[:, :, 0], dtype=np.float32), hdr
    return np.ascontiguousarray(data[:, :, :3], dtype=np.float32), hdr      # c > 3: alpha
