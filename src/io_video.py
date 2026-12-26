"""Compressed video (MP4, MOV, M4V, MKV, compressed AVI) for the lucky-imaging stacker.

The formats a phone, a DSLR or a Seestar's normal Solar System mode writes. They are decoded with
PyAV (FFmpeg's libraries; optional, ``pip install av``). A compressed file cannot be read frame by
frame at random, and the stacker reads every frame several times from several processes, so the
video is decoded once into a temporary raw file (``unpack``) that ``RawVideo`` maps like an
uncompressed AVI.

The raw file keeps the picture as the video stored it (brightness at full resolution, colour at
half, in most files): 1.5 bytes a pixel for 8-bit video, against 3 for RGB. Frames are turned into
RGB when read, only the part asked for. Layout: the frames one after the other, then a JSON
trailer, its length (8 bytes) and ``_MAGIC``.

The values stay as the camera encoded them, brightened by its gamma: they are *not* proportional
to light, and the header of the stack says so.
"""
from __future__ import annotations

import json
import logging
import math
import os
import shutil
import struct
import tempfile
from typing import Callable, List, Optional, Tuple

import numpy as np

try:
    import av as _av
except ImportError:
    _av = None  # type: ignore[assignment]

_log = logging.getLogger("originstack")

COMPRESSED_EXTENSIONS = ('.mp4', '.mov', '.m4v', '.mkv')
RAW_SUFFIX = '.osvid'
_MAGIC = b'OSVIDEO1'
_KEEP_FREE = 500_000_000                 # bytes of the temp disk never filled

# Stored layouts: base name -> (chroma width divisor, chroma height divisor); None = no colour.
_YUV = {'yuv420p': (2, 2), 'yuv422p': (2, 1), 'yuv444p': (1, 1), 'gray': None}
# Colour matrices (Kr, Kb) by FFmpeg's AVCOL_SPC number.
_MATRIX = {1: (0.2126, 0.0722), 4: (0.30, 0.11), 5: (0.299, 0.114), 6: (0.299, 0.114),
           7: (0.212, 0.087), 9: (0.2627, 0.0593), 10: (0.2627, 0.0593)}


class VideoError(ValueError):
    """A video that cannot be read; the message is for the user."""


def available() -> bool:
    return _av is not None


def is_raw(path: str) -> bool:
    return path.lower().endswith(RAW_SUFFIX)


def is_compressed(path: str) -> bool:
    """True when ``path`` needs the decoder: by its extension, or an AVI the built-in reader
    refuses because it is compressed."""
    ext = os.path.splitext(path)[1].lower()
    if ext in COMPRESSED_EXTENSIONS:
        return True
    if ext != '.avi':
        return False
    from src.io_avi import CompressedAvi, open_avi
    try:
        open_avi(path)
    except CompressedAvi:
        return True
    except Exception:
        _log.debug("is_compressed: %s unreadable", path, exc_info=True)
    return False


def _need_av(path: str) -> None:
    if _av is None:
        raise VideoError(f'{os.path.basename(path)} is compressed video, and reading it needs PyAV: '
                         'pip install av. Or save the capture as SER or uncompressed AVI.')


# ── stored frames ─────────────────────────────────────────────────────────────────────

def _layout(pix_fmt: str) -> Tuple[str, str, int, bool]:
    """``(format to store, base, bits, full range)`` for a decoded frame's pixel format:
    planar YUV and grey as they are, everything else as RGB."""
    full = pix_fmt.startswith('yuvj')
    name = pix_fmt.replace('yuvj', 'yuv')
    for suffix, bits in (('', 8), ('10le', 10), ('12le', 12), ('16le', 16)):
        for base in _YUV:
            if name == base + suffix:
                return name, base, bits, full
    if name in ('nv12', 'nv21'):
        return 'yuv420p', 'yuv420p', 8, full
    if name in ('p010le', 'p016le'):
        return 'yuv420p10le', 'yuv420p', 10, full
    deep = max((c.bits for c in _av.VideoFormat(pix_fmt).components), default=8) > 8
    return ('rgb48le', 'rgb', 16, True) if deep else ('rgb24', 'rgb', 8, True)


def _plane_shapes(base: str, h: int, w: int) -> List[Tuple[int, ...]]:
    if base == 'rgb':
        return [(h, w, 3)]
    if _YUV[base] is None:
        return [(h, w)]
    dx, dy = _YUV[base]
    c = ((h + dy - 1) // dy, (w + dx - 1) // dx)
    return [(h, w), c, c]


def _frame_bytes(base: str, bits: int, h: int, w: int) -> int:
    return sum(math.prod(s) for s in _plane_shapes(base, h, w)) * (1 if bits == 8 else 2)


def _planes(frame, base: str, bits: int) -> List[np.ndarray]:
    """The frame's planes without the decoder's row padding."""
    dt = np.dtype(np.uint8 if bits == 8 else '<u2')
    out = []
    for p, shape in zip(frame.planes, _plane_shapes(base, frame.height, frame.width)):
        row = math.prod(shape[1:]) * dt.itemsize
        a = np.frombuffer(p, np.uint8)[:p.line_size * shape[0]].reshape(shape[0], p.line_size)
        out.append(np.ascontiguousarray(a[:, :row]).view(dt).reshape(shape))
    return out


def _taps(a: int, b: int, div: int, n: int, centred: bool):
    """Where the colour samples for pixels ``a..b`` lie: ``(lower index, upper index, weight of
    the upper)``. ``div`` 2: samples sit on every even pixel (``centred`` False, the usual
    horizontal place) or midway between two (True, vertical)."""
    pos = np.arange(a, b, dtype=np.float32)
    if div == 2:
        pos = (pos - 0.5) / 2 if centred else pos / 2
    lo = np.floor(pos)
    f = pos - lo
    lo = lo.astype(np.intp)
    return np.clip(lo, 0, n - 1), np.clip(lo + 1, 0, n - 1), f


def _chroma(c: np.ndarray, y0: int, y1: int, x0: int, x1: int, dx: int, dy: int) -> np.ndarray:
    """A colour plane at the full resolution of the crop, linearly between its samples."""
    if dx == 1 and dy == 1:
        return c[y0:y1, x0:x1].astype(np.float32)
    ylo, yhi, fy = _taps(y0, y1, dy, c.shape[0], True)
    xlo, xhi, fx = _taps(x0, x1, dx, c.shape[1], False)
    r0, c0 = int(ylo[0]), int(xlo[0])
    s = c[r0:int(yhi[-1]) + 1, c0:int(xhi[-1]) + 1].astype(np.float32)
    s = s[ylo - r0] * (1 - fy)[:, None] + s[yhi - r0] * fy[:, None]
    return s[:, xlo - c0] * (1 - fx) + s[:, xhi - c0] * fx


def to_rgb(planes: List[np.ndarray], base: str, bits: int, full: bool, matrix: Tuple[float, float],
           y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """The crop as float32 RGB on the 0..65535 scale. Values below the video's black are kept
    (clipping them would lift the average of a noisy dark sky)."""
    top = float((1 << bits) - 1)
    if base == 'rgb':
        return planes[0][y0:y1, x0:x1].astype(np.float32) * np.float32(65535.0 / top)
    unit = 1 << (bits - 8)
    if full:
        y_off, y_gain, c_gain = 0.0, 65535.0 / top, 65535.0 / top
    else:
        y_off, y_gain, c_gain = 16.0 * unit, 65535.0 / (219 * unit), 65535.0 / (224 * unit)
    y = (planes[0][y0:y1, x0:x1].astype(np.float32) - np.float32(y_off)) * np.float32(y_gain)
    if _YUV[base] is None:
        return np.repeat(y[:, :, None], 3, axis=2)
    dx, dy = _YUV[base]
    mid = np.float32(128 * unit)
    cb = (_chroma(planes[1], y0, y1, x0, x1, dx, dy) - mid) * np.float32(c_gain)
    cr = (_chroma(planes[2], y0, y1, x0, x1, dx, dy) - mid) * np.float32(c_gain)
    kr, kb = matrix
    kg = 1.0 - kr - kb
    out = np.empty(y.shape + (3,), np.float32)
    out[:, :, 0] = y + np.float32(2 * (1 - kr)) * cr
    out[:, :, 1] = (y - np.float32(2 * kb * (1 - kb) / kg) * cb
                    - np.float32(2 * kr * (1 - kr) / kg) * cr)
    out[:, :, 2] = y + np.float32(2 * (1 - kb)) * cb
    return out


class _Frames:
    """Frames indexed like an array of shape (N, H, W, 3): ``frames[i]`` or
    ``frames[i, y0:y1, x0:x1]``, float32 RGB, turned upright (``quarter`` turns of 90 degrees
    counter-clockwise)."""
    dtype = np.dtype(np.float32)
    ndim = 4

    def __init__(self, n: int, meta: dict):
        self._m = meta
        self._quarter = int(meta['quarter']) % 4
        h, w = meta['height'], meta['width']
        self.shape = (n, w, h, 3) if self._quarter % 2 else (n, h, w, 3)

    def _stored(self, i: int) -> List[np.ndarray]:
        raise NotImplementedError

    def __len__(self) -> int:
        return self.shape[0]

    def brightness(self, i: int) -> np.ndarray:
        """The whole frame's brightness as stored (its own scale), without the cost of its colours."""
        a = self._stored(int(i))[0]
        if a.ndim == 3:
            a = a.mean(axis=2, dtype=np.float32)
        return np.rot90(a, self._quarter)

    def __getitem__(self, key):
        i, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        if not isinstance(i, (int, np.integer)):
            raise TypeError('video frames are indexed one at a time')
        n, oh, ow, _ = self.shape
        i = int(i) + (n if i < 0 else 0)
        if not 0 <= i < n:
            raise IndexError(f'frame {i} out of range (0..{n - 1})')
        spans = []
        for s, size in zip(list(rest) + [slice(None)] * (2 - len(rest)), (oh, ow)):
            a, b, step = s.indices(size)
            if step != 1:
                raise TypeError('video frames are read in whole blocks')
            spans.append((a, max(a, b)))
        (y0, y1), (x0, x1) = spans
        if y1 == y0 or x1 == x0:
            return np.zeros((y1 - y0, x1 - x0, 3), np.float32)
        h, w, k = self._m['height'], self._m['width'], self._quarter
        crop = {0: (y0, y1, x0, x1), 1: (x0, x1, w - y1, w - y0),
                2: (h - y1, h - y0, w - x1, w - x0), 3: (h - x1, h - x0, y0, y1)}[k]
        out = to_rgb(self._stored(i), self._m['base'], self._m['bits'], self._m['full'],
                     self._m['matrix'], *crop)
        return np.ascontiguousarray(np.rot90(out, k)) if k else out


class RawVideo(_Frames):
    """The temporary raw file ``unpack`` writes."""

    def __init__(self, path: str):
        with open(path, 'rb') as f:
            f.seek(-16, os.SEEK_END)
            size, magic = struct.unpack('<Q8s', f.read(16))
            if magic != _MAGIC:
                raise VideoError(f'{os.path.basename(path)} was not written completely')
            f.seek(-16 - size, os.SEEK_END)
            meta = json.loads(f.read(size))
        super().__init__(len(meta['times']), meta)
        self.times = np.array(meta['times'], dtype=np.float64)
        self._shapes = _plane_shapes(meta['base'], meta['height'], meta['width'])
        self._size = _frame_bytes(meta['base'], meta['bits'], meta['height'], meta['width'])
        self._mm = np.memmap(path, dtype=np.uint8, mode='r', shape=(self.shape[0] * self._size,))

    def _stored(self, i: int) -> List[np.ndarray]:
        a = self._mm[i * self._size:(i + 1) * self._size]
        if self._m['bits'] > 8:
            a = a.view('<u2')
        out, pos = [], 0
        for s in self._shapes:
            k = math.prod(s)
            out.append(a[pos:pos + k].reshape(s))
            pos += k
        return out


class _Probe(_Frames):
    """A few frames in memory."""

    def __init__(self, planes: List[List[np.ndarray]], meta: dict):
        super().__init__(len(planes), meta)
        self._list = planes

    def _stored(self, i: int) -> List[np.ndarray]:
        return self._list[i]


# ── decoding ──────────────────────────────────────────────────────────────────────────

def _open(path: str):
    _need_av(path)
    try:
        c = _av.open(path)
    except (OSError, ValueError) as e:
        raise VideoError(f'{os.path.basename(path)} cannot be read as video ({e})') from None
    # not the cover picture some files carry as a second video stream
    streams = [s for s in c.streams.video if not int(s.disposition or 0) & 0x400]
    if not streams:
        c.close()
        raise VideoError(f'{os.path.basename(path)} has no video in it')
    streams[0].codec_context.thread_type = 'AUTO'
    return c, streams[0]


def _meta(frame) -> dict:
    fmt, base, bits, full = _layout(frame.format.name)
    said = int(frame.color_range or 0)              # 1 limited, 2 full, 0 not said
    full = full or said == 2 or (base == 'gray' and said != 1)
    # a file that does not say: as players do, by the picture's size
    matrix = _MATRIX.get(int(frame.colorspace or 0),
                         _MATRIX[1] if min(frame.width, frame.height) >= 720 else _MATRIX[5])
    return {'format': fmt, 'base': base, 'bits': bits, 'full': bool(full), 'matrix': list(matrix),
            'height': frame.height, 'width': frame.width,
            'quarter': int(round((frame.rotation or 0) / 90.0)) % 4,
            'source': frame.format.name}


def _stored_planes(frame, meta: dict) -> List[np.ndarray]:
    if frame.format.name.replace('yuvj', 'yuv') != meta['format']:
        frame = frame.reformat(format=meta['format'])
    return _planes(frame, meta['base'], meta['bits'])


def _expected_frames(container, stream) -> int:
    if stream.frames:
        return int(stream.frames)
    seconds = (float(stream.duration * stream.time_base) if stream.duration
               else (container.duration or 0) / 1e6)
    return int(math.ceil(seconds * float(stream.average_rate or 0)))


def probe(path: str, n_probe: int = 5) -> _Probe:
    """A few frames spread through the video, without decoding all of it."""
    c, stream = _open(path)
    try:
        start = stream.start_time or 0
        length = stream.duration or int((c.duration or 0) / 1e6 / stream.time_base)
        planes: List[List[np.ndarray]] = []
        seen = set()
        meta = None
        for k in range(n_probe):
            try:
                if k:
                    # to the key frame before; then on to the first frame that is new
                    c.seek(start + int(length * k / n_probe), stream=stream)
                for frame in c.decode(stream):
                    if frame.pts in seen:
                        continue
                    if meta is None:
                        meta = _meta(frame)
                    if (frame.height, frame.width) == (meta['height'], meta['width']):
                        seen.add(frame.pts)
                        planes.append(_stored_planes(frame, meta))
                    break
            except (_av.FFmpegError, OSError):
                _log.debug("probe: %s part %d unreadable", path, k, exc_info=True)
    finally:
        c.close()
    if meta is None or not planes:
        raise VideoError(f'{os.path.basename(path)} has no readable video frames')
    return _Probe(planes, meta)


def unpacked_bytes(path: str) -> int:
    """About how much temporary disk ``unpack`` will need, from the file's header alone; 0 for
    a video that is not compressed or cannot be read."""
    if not available() or not is_compressed(path):
        return 0
    try:
        c, stream = _open(path)
        with c:
            ctx = stream.codec_context
            _fmt, base, bits, _full = _layout(ctx.pix_fmt or 'yuv420p')
            return _frame_bytes(base, bits, ctx.height, ctx.width) * _expected_frames(c, stream)
    except Exception:
        _log.debug("unpacked_bytes: %s", path, exc_info=True)
        return 0


def _check_space(folder: str, need: float, name: str) -> None:
    free = shutil.disk_usage(folder).free
    if need + _KEEP_FREE > free:
        raise VideoError(f'{name} needs about {need / 1e9:.1f} GB of temporary space once unpacked, and '
                         f'{folder} has {free / 1e9:.1f} GB free. Free some space, choose another '
                         'temp folder (--temp-dir) or use a shorter clip.')


def unpack(path: str, progress: Optional[Callable[[str, int, int], None]] = None,
           label: str = 'Planetary: unpacking the video') -> Tuple[str, List[str]]:
    """Decode ``path`` into a raw file in the temp folder: ``(its path, notes)``. The caller
    deletes it with ``discard``. ``progress`` may raise to cancel."""
    from src.cleanup import register
    name = os.path.basename(path)
    c, stream = _open(path)
    notes: List[str] = []
    fd, raw = tempfile.mkstemp(prefix=f'originstack_video_{os.getpid()}_', suffix=RAW_SUFFIX)
    register(raw)
    try:
        with os.fdopen(fd, 'wb') as f, c:
            expected = _expected_frames(c, stream)
            folder = os.path.dirname(raw)
            meta, size, skipped, broken = None, 0, 0, False
            times: List[float] = []
            frames = c.decode(stream)
            while True:
                if progress is not None and len(times) % 16 == 0:
                    # the count in the file is an estimate: never past the end, never 0
                    progress(label, len(times), max(expected, len(times) + 1))
                try:
                    frame = next(frames)
                except StopIteration:
                    break
                except (_av.FFmpegError, OSError):
                    _log.debug("unpack: %s stopped at frame %d", path, len(times), exc_info=True)
                    broken = True
                    break
                if meta is None:
                    meta = _meta(frame)
                    size = _frame_bytes(meta['base'], meta['bits'], frame.height, frame.width)
                    _check_space(folder, float(size) * expected, name)
                if (frame.height, frame.width) != (meta['height'], meta['width']) or frame.is_corrupt:
                    skipped += 1
                    continue
                if len(times) % 64 == 63:
                    _check_space(folder, 64.0 * size, name)
                for p in _stored_planes(frame, meta):
                    f.write(p.data)
                times.append(float(frame.time) if frame.time is not None else math.nan)
            if meta is None or not times:
                raise VideoError(f'{name} has no readable video frames')
            meta['times'] = times if np.all(np.isfinite(times)) else [0.0] * len(times)
            trailer = json.dumps(meta).encode()
            f.write(trailer + struct.pack('<Q8s', len(trailer), _MAGIC))
    except BaseException:
        discard(raw)
        raise
    if broken:
        notes.append(f'{name} is damaged or cut off: used the {len(times)} frames before the damage')
    if skipped:
        notes.append(f'{skipped} damaged or odd-sized frames of the video left out')
    notes.append('compressed video: its brightness is not proportional to light and fine detail is '
                 'already partly lost in the file; good for pictures, not for measurements')
    return raw, notes


def discard(raw: str) -> None:
    """Delete a raw file ``unpack`` wrote (kept on the at-exit list when still in use)."""
    from src.cleanup import deregister
    try:
        os.remove(raw)
    except FileNotFoundError:
        pass
    except OSError:
        _log.debug("discard: %s still in use", raw, exc_info=True)
        return
    deregister(raw)


def raw_timestamps(raw: str) -> Optional[np.ndarray]:
    """Seconds from the first frame, or None when the video has no usable times."""
    t = RawVideo(raw).times
    if len(t) < 2 or np.any(np.diff(t) < 0) or t[-1] <= t[0]:
        return None
    return t - t[0]
