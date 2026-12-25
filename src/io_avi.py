"""Uncompressed AVI video reader (planetary capture: FireCapture, SharpCap, ...).

Reads the frames of an AVI file without decoding anything, so it needs no video
library. Supported: video streams stored uncompressed as

* 8-bit mono: ``Y800``, ``Y8  ``, ``GREY``, or ``BI_RGB`` with 8 bits and a grey
  palette (what FireCapture and SharpCap write for mono and raw captures);
* 16-bit mono: ``Y16 `` (little-endian);
* 24-bit colour: ``BI_RGB`` with 24 bits (stored BGR, returned RGB).

``BI_RGB`` rows are stored bottom-up unless the header height is negative, and padded
to 4 bytes; the reader undoes both. OpenDML files over 1 GB (``AVIX`` extension
chunks) are read too, because the frames are found by walking every ``movi`` list
rather than trusting the ``idx1`` index.

Compressed AVI (MJPEG, H.264, ...) is rejected with a clear error: it would need a
video decoder, which OriginStack does not depend on.

AVI has no field for a Bayer pattern, so a raw colour capture saved as 8-bit AVI reads
as mono here; ``planetary.detect_mosaic`` recognises the mosaic from the frames
themselves, and ``--video-bayer`` sets it by hand.
"""
from __future__ import annotations

import os
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

AVI_EXTENSIONS = ('.avi',)

_MONO8 = {b'Y800', b'Y8  ', b'GREY'}
_MONO16 = {b'Y16 '}
_BI_RGB = (b'\x00\x00\x00\x00', b'DIB ', b'RGB ', b'raw ')


class AviError(ValueError):
    """The file is not an AVI this reader can use."""


class CompressedAvi(AviError):
    """A compressed AVI: ``src/io_video.py`` reads it when PyAV is installed."""


def _walk(f, start: int, end: int, out: Dict[str, list], depth: int = 0) -> None:
    """Collect the parts of a RIFF tree that matter: the video stream headers and the
    offsets of every video frame chunk inside ``movi`` lists."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            break
        cid, size = hdr[:4], struct.unpack('<I', hdr[4:])[0]
        body = pos + 8
        if body + size > end + 1:            # a truncated file: stop at what is there
            size = max(0, end - body)
        if cid in (b'RIFF', b'LIST'):
            kind = f.read(4)
            if kind == b'movi':
                _walk_movi(f, body + 4, body + size, out)
            elif depth < 8:
                if kind == b'strl':
                    out['strl'].append({})
                _walk(f, body + 4, body + size, out, depth + 1)
        elif cid in (b'strh', b'strf') and out['strl']:
            out['strl'][-1][cid.decode()] = f.read(min(size, 1024))
        pos = body + size + (size & 1)


def _walk_movi(f, start: int, end: int, out: Dict[str, list]) -> None:
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            break
        cid, size = hdr[:4], struct.unpack('<I', hdr[4:])[0]
        if cid == b'LIST':                    # 'rec ' lists group chunks
            _walk_movi(f, pos + 12, min(pos + 8 + size, end), out)
        elif cid[2:] in (b'db', b'dc') and cid[:2].isdigit():
            out['chunks'].append((int(cid[:2]), pos + 8, size))
        pos += 8 + size + (size & 1)


class AviFrames:
    """Frames of one video stream, indexed like a NumPy array of shape (N, H, W) or
    (N, H, W, 3): ``frames[i]`` or ``frames[i, y0:y1, x0:x1]``."""

    def __init__(self, path: str, offsets: List[Tuple[int, int]], width: int, height: int,
                 kind: str, bottom_up: bool):
        self.path = path
        self._offsets = offsets
        self._w, self._h = width, height
        self._kind = kind
        self._bottom_up = bottom_up
        self._mm = np.memmap(path, dtype=np.uint8, mode='r')
        if kind == 'rgb24':
            self.dtype = np.dtype(np.uint8)
            self._stride = (width * 3 + 3) & ~3
            self.shape = (len(offsets), height, width, 3)
        elif kind == 'mono16':
            self.dtype = np.dtype('<u2')
            self._stride = width * 2
            self.shape = (len(offsets), height, width)
        else:
            self.dtype = np.dtype(np.uint8)
            self._stride = (width + 3) & ~3 if kind == 'mono8_dib' else width
            self.shape = (len(offsets), height, width)
        self.ndim = len(self.shape)

    def __len__(self) -> int:
        return self.shape[0]

    def frame(self, i: int) -> np.ndarray:
        off, _size = self._offsets[i]
        raw = self._mm[off:off + self._stride * self._h].reshape(self._h, self._stride)
        if self._bottom_up:
            raw = raw[::-1]
        if self._kind == 'rgb24':
            return raw[:, :self._w * 3].reshape(self._h, self._w, 3)[:, :, ::-1]
        if self._kind == 'mono16':
            return raw.view('<u2')[:, :self._w]
        return raw[:, :self._w]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            i, rest = key[0], key[1:]
        else:
            i, rest = key, ()
        if not isinstance(i, (int, np.integer)):
            raise TypeError('AviFrames is indexed one frame at a time')
        n = self.shape[0]
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f'frame {i} out of range (0..{n - 1})')
        img = self.frame(int(i))
        return img[rest] if rest else img


def _video_format(strf: bytes) -> Tuple[int, int, int, bytes]:
    if len(strf) < 40:
        raise AviError('video stream format header is missing or short')
    _size, width, height, _planes, bits, comp = struct.unpack('<IiiHH4s', strf[:20])
    return width, height, bits, comp


def _grey_palette(strf: bytes) -> bool:
    pal = strf[40:40 + 256 * 4]
    if len(pal) < 256 * 4:
        return True                           # no palette written: treat as grey
    p = np.frombuffer(pal, np.uint8).reshape(256, 4)[:, :3].astype(int)
    return bool(np.all(p[:, 0] == p[:, 1]) and np.all(p[:, 1] == p[:, 2])
                and np.all(np.diff(p[:, 0]) >= 0))


def open_avi(path: str) -> Tuple[AviFrames, dict, Optional[str]]:
    """``(frames, info, pattern)`` for an uncompressed AVI, in the same form as
    ``io_ser.open_ser``: ``pattern`` is ``None`` for mono and ``'RGB'`` for colour."""
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b'RIFF' or head[8:12] != b'AVI ':
            raise AviError(f'{os.path.basename(path)} is not an AVI file')
        out: Dict[str, list] = {'strl': [], 'chunks': []}
        _walk(f, 0, size, out)
    video = [(n, s) for n, s in enumerate(out['strl'])
             if 'strh' in s and s['strh'][:4] == b'vids' and 'strf' in s]
    if not video:
        raise AviError(f'{os.path.basename(path)} has no video stream')
    stream, s = video[0]
    width, height, bits, comp = _video_format(s['strf'])
    bottom_up = height > 0 and comp in _BI_RGB
    height = abs(height)
    if comp in _MONO8 and bits in (8, 0):
        kind = 'mono8'
    elif comp in _MONO16:
        kind = 'mono16'
    elif comp in _BI_RGB and bits == 8:
        if not _grey_palette(s['strf']):
            raise AviError(f'{os.path.basename(path)}: 8-bit AVI with a colour palette '
                           'is not supported')
        kind = 'mono8_dib'
    elif comp in _BI_RGB and bits == 24:
        kind = 'rgb24'
    else:
        name = comp.decode('latin-1').strip() or repr(comp)
        raise CompressedAvi(f'{os.path.basename(path)} is compressed ({name}, {bits}-bit); only '
                            'uncompressed AVI (Y800, 8-bit or 24-bit RGB, Y16) can be read here. '
                            'Save the capture as SER or uncompressed AVI.')
    frame_bytes = {'rgb24': ((width * 3 + 3) & ~3) * height,
                   'mono16': width * 2 * height,
                   'mono8_dib': ((width + 3) & ~3) * height,
                   'mono8': width * height}[kind]
    offsets = [(off, sz) for n, off, sz in out['chunks']
               if n == stream and sz >= frame_bytes and off + frame_bytes <= size]
    if not offsets:
        raise AviError(f'{os.path.basename(path)} has no complete video frames')
    frames = AviFrames(path, offsets, width, height, kind, bottom_up)
    info = {'Width': width, 'Height': height, 'FrameCount': len(offsets),
            'PixelDepthPerPlane': 16 if kind == 'mono16' else 8,
            'Compression': comp.decode('latin-1'), 'Colour': kind == 'rgb24'}
    return frames, info, ('RGB' if kind == 'rgb24' else None)


def write_avi(path: str, frames, width: int, height: int, kind: str = 'mono8',
              fps: int = 30) -> int:
    """Write an uncompressed AVI (``mono8`` as Y800, ``rgb24`` as BI_RGB bottom-up,
    ``mono16`` as Y16). For tests and the simulator; returns the frame count."""
    frames = [np.asarray(a) for a in frames]
    if kind == 'rgb24':
        stride = (width * 3 + 3) & ~3
        comp, bits = b'\x00\x00\x00\x00', 24
    elif kind == 'mono16':
        stride, comp, bits = width * 2, b'Y16 ', 16
    else:
        stride, comp, bits = width, b'Y800', 8
    fsize = stride * height

    def chunk(cid: bytes, data: bytes) -> bytes:
        return cid + struct.pack('<I', len(data)) + data + (b'\x00' if len(data) & 1 else b'')

    def lst(kind4: bytes, data: bytes) -> bytes:
        return chunk(b'LIST', kind4 + data)

    n = len(frames)
    avih = struct.pack('<14I', 1000000 // fps, 0, 0, 0x10, n, 0, 1, fsize, width, height,
                       0, 0, 0, 0)
    strh = struct.pack('<4s4sIHHIIIIIIIIhhhh', b'vids', comp, 0, 0, 0, 0, 1, fps, 0, n,
                       fsize, 0xFFFFFFFF, 0, 0, 0, width, height)
    strf = struct.pack('<IiiHH4sIiiII', 40, width, height, 1, bits, comp, fsize, 0, 0, 0, 0)
    hdrl = lst(b'hdrl', chunk(b'avih', avih) + lst(b'strl', chunk(b'strh', strh)
                                                    + chunk(b'strf', strf)))
    movi = bytearray()
    for a in frames:
        if kind == 'rgb24':
            rows = a[::-1, :, ::-1].astype(np.uint8).reshape(height, width * 3)
            buf = np.zeros((height, stride), np.uint8)
            buf[:, :width * 3] = rows
            data = buf.tobytes()
        elif kind == 'mono16':
            data = a.astype('<u2').tobytes()
        else:
            data = a.astype(np.uint8).tobytes()
        movi += chunk(b'00db', data)
    body = b'AVI ' + hdrl + lst(b'movi', bytes(movi))
    with open(path, 'wb') as fh:
        fh.write(b'RIFF' + struct.pack('<I', len(body)) + body)
    return n
