"""Reader for SER (planetary/lucky-imaging video) files.

Used by FireCapture, SharpCap, Genika, and similar capture tools for
planetary/lunar/solar lucky imaging. A single .ser file holds many
sequential frames -- unlike every other format this pipeline reads, so a
.ser file is never a valid frame path on its own. ``expand_ser_files``
turns each .ser file into N virtual paths of the form
``"<real_path>::<frame_index>"`` (one per frame), which flow through the
rest of the pipeline as ordinary ``FrameInfo.path`` strings -- ``::`` is
not a filesystem path separator on Windows or POSIX, so filename-substring
classification, dict/set keys, logging, and checkpoint JSON serialization
all keep working unmodified.

No third-party dependency: SER is a simple, fully-specified binary format
(178-byte fixed header + sequential raw frames), parsed with the stdlib
``struct`` module and ``numpy.memmap`` for O(1) random-access frame reads.

SER 178-byte header layout (all integers little-endian per the format spec):
  FileID              14s   "LUCAM-RECORDER"
  LuID                i     (legacy, unused)
  ColorID             i     see _COLOR_ID_MAP below
  LittleEndian        i     0 -> little-endian samples in practice (see below)
  ImageWidth          i
  ImageHeight         i
  PixelDepthPerPlane  i     8 or 16
  FrameCount          i
  Observer            40s
  Instrume            40s
  Telescope           40s
  DateTime            q     .NET ticks, local time
  DateTime_UTC        q     .NET ticks, UTC

Byte order: the specification says a nonzero ``LittleEndian`` means little-endian
samples, but the first programs wrote it the other way round and later ones (Siril,
GoQat, the capture programs) kept to that, so in practice 0 is little-endian and 1
big-endian. Files that follow the specification exist too, so 16-bit samples are read
both ways and the order in which neighbouring pixels agree is used; the flag, in its
practical meaning, decides only when the pixels do not (``_sample_dtype``).
"""
from __future__ import annotations

import os
import re
import struct
from functools import lru_cache
from typing import List, Tuple

import numpy as np

from src.utils import safe_print

SER_HEADER_SIZE = 178

_VPATH_RE = re.compile(r'^(.*\.ser)::(\d+)$', re.IGNORECASE)

# SER ColorID -> BAYERPAT string. None = mono (no Bayer pattern). RGB/BGR are
# already 3-channel per frame, handled separately (not a Bayer pattern).
_COLOR_ID_BAYER = {
    0: None,       # MONO
    8: 'RGGB',
    9: 'GRBG',
    10: 'GBRG',
    11: 'BGGR',
    100: 'RGB',
    101: 'BGR',
}
# CMY-filter Bayer variants: rare, not supported by src/debayer.py's 4
# standard patterns. Explicitly rejected rather than silently mismapped.
_COLOR_ID_UNSUPPORTED = {16: 'CYYM', 17: 'YCMY', 18: 'MYCY', 19: 'YMCY'}


def is_ser_virtual_path(path: str) -> bool:
    return bool(_VPATH_RE.match(path))


def _split_vpath(virtual_path: str) -> Tuple[str, int]:
    m = _VPATH_RE.match(virtual_path)
    if not m:
        raise ValueError(f'Not a SER virtual path: {virtual_path!r}')
    return m.group(1), int(m.group(2))


def _sample_dtype(real_path: str, little_endian_flag: int, width: int, height: int,
                  planes: int, frames: int) -> np.dtype:
    """The byte order of a 16-bit file, from its pixels. Read the wrong way round, the noisy
    low byte becomes the high one and neighbouring pixels differ by thousands, so the order
    with the smaller step to the next pixel of the same colour is the right one. Without a
    clear answer (an even picture, or 8-bit data in the upper byte, where both orders look the
    same) the flag decides as capture programs write it: 0 little-endian, else big-endian."""
    by_flag = np.dtype('>u2') if little_endian_flag else np.dtype('<u2')
    size = width * height * planes
    if frames < 1 or width < 4:
        return by_flag
    steps = np.zeros(2)
    low_byte_used = np.zeros(2, bool)
    for i in sorted({0, frames // 2, frames - 1}):
        raw = np.memmap(real_path, dtype='<u2', mode='r', shape=(height, width, planes),
                        offset=SER_HEADER_SIZE + 2 * size * i)
        rows = np.array(raw[::max(1, height // 64)])
        del raw
        for k, a in enumerate((rows, rows.byteswap())):
            steps[k] += np.abs(np.diff(a[:, ::2].astype(np.float64), axis=1)).mean()
            low_byte_used[k] |= bool((a & 0xFF).any())
    if low_byte_used.all() and min(steps) < 0.5 * max(steps):
        return np.dtype('<u2') if steps[0] < steps[1] else np.dtype('>u2')
    return by_flag


@lru_cache(maxsize=64)
def _parse_ser_header(real_path: str) -> dict:
    """Parse the 178-byte SER header, memoized per real file path so every
    virtual frame of one file shares a single header parse."""
    with open(real_path, 'rb') as fh:
        raw = fh.read(SER_HEADER_SIZE)
    if len(raw) < SER_HEADER_SIZE:
        raise ValueError(f'Not a valid SER file (truncated header): {real_path}')
    (file_id, _lu_id, color_id, little_endian, width, height, depth,
     frame_count, _observer, _instrume, _telescope, _dt, _dt_utc) = struct.unpack(
        '<14s7i40s40s40sqq', raw)
    if not file_id.startswith(b'LUCAM-RECORDER'):
        raise ValueError(f'Not a valid SER file (bad FileID): {real_path}')

    if width <= 0 or height <= 0:
        raise ValueError(f'Not a valid SER file (frame size {width}x{height}): {real_path}')

    bytes_per_sample = 1 if depth <= 8 else 2
    num_planes = 3 if color_id in (100, 101) else 1
    frame_size = width * height * bytes_per_sample * num_planes
    # What the file holds, not what the header promises: a capture cut short lists more
    # frames than it wrote, or 0 when the count was never filled in.
    held = max(0, (os.path.getsize(real_path) - SER_HEADER_SIZE) // frame_size)
    frames = min(frame_count, held) if frame_count > 0 else held
    return {
        'ColorID': color_id,
        'Width': width,
        'Height': height,
        'PixelDepth': depth,
        'FrameCount': frames,
        'HeaderFrameCount': frame_count,
        'Dtype': (np.dtype(np.uint8) if bytes_per_sample == 1 else
                  _sample_dtype(real_path, little_endian, width, height, num_planes, frames)),
        'BytesPerSample': bytes_per_sample,
        'NumPlanes': num_planes,
        'FrameSize': frame_size,
    }


def expand_ser_files(directory: str) -> List[str]:
    """Pre-pass for discover_frames: parse each .ser file's header once (O(1)
    I/O per file), synthesize one virtual path per frame it contains."""
    out: List[str] = []
    try:
        entries = sorted(os.listdir(directory))
    except OSError:
        return out
    for fn in entries:
        if not fn.lower().endswith('.ser'):
            continue
        real = os.path.join(directory, fn)
        try:
            info = _parse_ser_header(real)
        except Exception as exc:
            safe_print(f"  WARNING: {fn} left out: {exc}")
            continue
        if info['FrameCount'] < info['HeaderFrameCount']:
            safe_print(f"  NOTE: {fn} was cut short: it holds {info['FrameCount']} of the "
                       f"{info['HeaderFrameCount']} frames its header lists")
        out.extend(f'{real}::{i}' for i in range(info['FrameCount']))
    return out


def read_ser_frame_header(virtual_path: str) -> dict:
    real_path, _idx = _split_vpath(virtual_path)
    info = _parse_ser_header(real_path)
    color_id = info['ColorID']
    hdr: dict = {
        '_SER_FILE': True,
        'IMAGETYP': 'Light Frame',
        'NAXIS': 2,
        'NAXIS1': info['Width'],
        'NAXIS2': info['Height'],
    }
    bayer = _COLOR_ID_BAYER.get(color_id)
    if bayer and bayer not in ('RGB', 'BGR'):
        hdr['BAYERPAT'] = bayer
        hdr['COLORTYP'] = bayer
    return hdr


def read_ser_frame(virtual_path: str) -> Tuple[np.ndarray, dict]:
    """Load a single frame from a SER file by virtual path index.

    Mono (ColorID==0) frames are replicated to (H,W,3) so they route through
    the pipeline's existing "already 3-channel, skip debayer" pass-through
    instead of being (wrongly) demosaiced as an unknown Bayer pattern.
    """
    real_path, idx = _split_vpath(virtual_path)
    info = _parse_ser_header(real_path)
    color_id = info['ColorID']
    if color_id in _COLOR_ID_UNSUPPORTED:
        raise NotImplementedError(
            f'SER ColorID {color_id} ({_COLOR_ID_UNSUPPORTED[color_id]}, a CMY-filter '
            f'Bayer variant) is not supported by this pipeline\'s debayer step: {real_path}'
        )
    if idx < 0 or idx >= info['FrameCount']:
        raise IndexError(f'Frame index {idx} out of range for {real_path} '
                         f'(FrameCount={info["FrameCount"]})')

    dtype = info['Dtype']

    shape = ((info['Height'], info['Width'], info['NumPlanes'])
             if info['NumPlanes'] == 3 else (info['Height'], info['Width']))
    offset = SER_HEADER_SIZE + idx * info['FrameSize']

    mm = np.memmap(real_path, dtype=dtype, mode='r', offset=offset, shape=shape)
    # Copy out of the memmap before returning -- downstream calibration code
    # mutates frame arrays in place, and a bare memmap view would corrupt the
    # source file on write-through.
    data = np.array(mm, dtype=np.float32)
    del mm

    # No rescaling: unlike RAW (which corrects a real per-camera black-level
    # offset via EXIF/rawpy metadata), SER carries no calibration metadata at
    # all -- sample values are kept as-is (same ADU-count convention as
    # load_fits/read_tiff) so a SER light stays on the same scale as sibling
    # FITS/TIFF calibration frames. Rescaling to [0,1] here previously made
    # dark/flat subtraction against ADU-scale masters clip everything to
    # ~zero ("flat image" rejection) -- caught by an end-to-end mixed-format
    # smoke test, not a unit test in isolation.

    if color_id == 0:
        data = np.repeat(data[:, :, None], 3, axis=2)
    elif color_id == 101:  # BGR -> RGB channel order
        data = data[:, :, ::-1].copy()

    hdr = read_ser_frame_header(virtual_path)
    return data, hdr


def open_ser(real_path: str) -> Tuple[np.ndarray, dict, object]:
    """Every frame of one SER file as a read-only memmap, for the planetary stacker.

    Returns ``(frames, info, pattern)``: ``frames`` is ``(N, H, W)`` for mono and Bayer
    files and ``(N, H, W, 3)`` for RGB/BGR ones (raw samples, not copied, not scaled);
    ``info`` is the parsed header; ``pattern`` is the Bayer pattern string, ``None`` for
    mono, or ``'RGB'``/``'BGR'``. A file shorter than its header's frame count is read
    as the frames it holds (a capture cut short).
    """
    info = _parse_ser_header(real_path)
    color_id = info['ColorID']
    if color_id in _COLOR_ID_UNSUPPORTED:
        raise NotImplementedError(
            f'SER ColorID {color_id} ({_COLOR_ID_UNSUPPORTED[color_id]}) is not supported: '
            f'{real_path}')
    dtype = info['Dtype']
    n = info['FrameCount']
    if n <= 0:
        raise ValueError(f'SER file holds no frames: {real_path}')
    shape = ((n, info['Height'], info['Width'], 3) if info['NumPlanes'] == 3
             else (n, info['Height'], info['Width']))
    frames = np.memmap(real_path, dtype=dtype, mode='r', offset=SER_HEADER_SIZE, shape=shape)
    return frames, info, _COLOR_ID_BAYER.get(color_id)
