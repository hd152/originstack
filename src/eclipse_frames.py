"""Reading a total solar eclipse's exposure brackets (``originstack.py eclipse``).

Each photo becomes an ``EclipseFrame``: exposure time, ISO, aperture and capture time from
the file, and a square crop around the Moon kept as the file's own samples (a RAW stays a
16-bit Bayer mosaic, a sixth of the memory of float RGB). ``linear_rgb`` turns one crop into
linear light when it is needed, so only one frame at a time is ever held as float RGB.

The Moon is found from the photo itself (``find_moon``): its limb is the only long edge that
is dark inside and bright outside, in a short exposure of the inner corona and in a long one
whose corona is burnt out alike.
"""
from __future__ import annotations

import calendar
import datetime
import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from src.io_raw import RAW_EXTENSIONS
from src.io_tiff import TIFF_EXTENSIONS

try:
    import rawpy as _rawpy
except Exception:        # optional dependency (OS002)
    _rawpy = None

try:
    from PIL import ExifTags, Image
except ImportError:      # optional dependency (OS002)
    ExifTags = Image = None

try:
    import tifffile as _tifffile
except Exception:        # optional dependency (OS002)
    _tifffile = None

_log = logging.getLogger("originstack")

JPEG_EXTENSIONS: Tuple[str, ...] = ('.jpg', '.jpeg')
EXTENSIONS: Tuple[str, ...] = RAW_EXTENSIONS + TIFF_EXTENSIONS + JPEG_EXTENSIONS
# A sample at or above this fraction of the black-to-white range counts as clipped.
CLIP_FRACTION = 0.97
# Extra crop, in Moon radii, so the merged picture's edge is covered by every frame although
# the Moon moves and the field turns.
EDGE_MARGIN = 0.15
# Share of the limb that must be dark inside and bright outside for a photo to be of totality.
# A crescent lights at most about half of it.
MIN_RING = 0.75


class UnusableFrame(Exception):
    """A photo that cannot take part, with the reason as its message."""


@dataclass
class EclipseFrame:
    path: str
    exposure: float                      # seconds
    iso: float
    aperture: Optional[float]            # f-number; None when the lens did not report one
    when: Optional[float]                # mid-exposure, seconds since 1970 in the camera's own clock
    kind: str                            # 'raw', 'tiff' or 'jpeg'
    data: np.ndarray                     # the crop: (h, w) mosaic or (h, w, 3)
    origin: Tuple[int, int]              # the crop's first pixel (y, x) in the photo
    white: float
    black: np.ndarray                    # (2, 2) per mosaic position, zeros for RGB
    moon: Tuple[float, float]            # the Moon's centre (y, x) in the crop
    radius: float                        # the Moon's radius, pixels
    limb_rms: float                      # scatter of the limb about the circle, pixels
    limb_clipped: float                  # share of the limb whose bright side is clipped
    pattern: Optional[str] = None
    balance: Optional[np.ndarray] = None # daylight white balance (r, g, b), green = 1
    matrix: Optional[np.ndarray] = None  # (3, 3) white-balanced camera colour to linear sRGB
    srgb: bool = False                   # samples carry the sRGB curve
    notes: List[str] = field(default_factory=list)

    @property
    def sensitivity(self) -> float:
        """Signal per unit of light: exposure x ISO / f-number squared."""
        n = self.aperture or 1.0
        return self.exposure * self.iso / (n * n)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


# ---------------------------------------------------------------------------
# What the file says about the shot
# ---------------------------------------------------------------------------

def _ratio(value) -> Optional[float]:
    """An EXIF rational, as the float, pair or one-element tuple different readers give."""
    if value is None:
        return None
    try:
        if isinstance(value, (tuple, list)):
            value = value[0] / value[1] if len(value) == 2 else value[0]
        v = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return v if np.isfinite(v) and v > 0 else None


def _seconds(text, subsec=None) -> Optional[float]:
    """``'2027:08:02 10:05:33'`` and its fraction as seconds; only differences are used, so
    the camera's time zone does not matter."""
    try:
        t = datetime.datetime.strptime(str(text).strip()[:19], '%Y:%m:%d %H:%M:%S')
    except ValueError:
        return None
    digits = ''.join(c for c in str(subsec or '') if c.isdigit())
    return calendar.timegm(t.timetuple()) + (float('0.' + digits) if digits else 0.0)


def _shot_from_tags(get) -> dict:
    return {
        'exposure': _ratio(get(0x829A)),
        'iso': _ratio(get(0x8827)),
        'aperture': _ratio(get(0x829D)),
        'start': _seconds(get(0x9003) or get(0x9004) or '', get(0x9291) or get(0x9292)),
    }


def _shot_from_pillow(path: str) -> dict:
    if Image is None:
        return {}
    try:
        with Image.open(path) as img:
            sub = img.getexif().get_ifd(ExifTags.IFD.Exif)
        return _shot_from_tags(sub.get)
    except Exception:
        _log.debug("eclipse: Pillow reads no EXIF from %s", path, exc_info=True)
        return {}


_TIFF_NAMES = {0x829A: 'ExposureTime', 0x8827: 'ISOSpeedRatings', 0x829D: 'FNumber',
               0x9003: 'DateTimeOriginal', 0x9004: 'DateTimeDigitized',
               0x9291: 'SubsecTimeOriginal', 0x9292: 'SubsecTimeDigitized'}


def _shot_from_tifffile(page) -> dict:
    """tifffile's view of the Exif block: Pillow does not open 16-bit RGB files."""
    tag = page.tags.get(34665)
    exif = tag.value if tag is not None and isinstance(tag.value, dict) else {}
    lower = {str(k).lower(): v for k, v in exif.items()}

    def get(code):
        value = lower.get(_TIFF_NAMES[code].lower())
        if value is None and code in page.tags:
            value = page.tags[code].value
        return value
    return _shot_from_tags(get)


def _shot_from_exif(path: str) -> dict:
    """Exif of a RAW file: most are TIFF files inside. LibRaw's own time has whole seconds only.
    Pillow refuses one whose first image is the mosaic itself, tifffile reads its tags; a CR3
    is neither and keeps LibRaw's values."""
    shot = _shot_from_pillow(path)
    if shot.get('start') is None and _tifffile is not None:
        try:
            with _tifffile.TiffFile(path) as tf:
                shot = _shot_from_tifffile(tf.pages[0])
        except Exception:
            _log.debug("eclipse: tifffile reads no EXIF from %s", path, exc_info=True)
    return shot


# ---------------------------------------------------------------------------
# Pixels
# ---------------------------------------------------------------------------

# Linear sRGB to XYZ (D65).
_SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                         [0.2126729, 0.7151522, 0.0721750],
                         [0.0193339, 0.1191920, 0.9503041]])


def colour_matrix(xyz_to_camera, camera_to_srgb=None) -> Optional[np.ndarray]:
    """White-balanced camera colour to linear sRGB; grey stays grey. LibRaw knows many cameras'
    XYZ-to-camera matrix, and gives the matrix a DNG file brings the other way round, ready made.
    None when the file has no usable one."""
    def usable(m) -> bool:
        return m.shape == (3, 3) and bool(np.isfinite(m).all()) and np.linalg.cond(m) < 50
    try:
        m = np.asarray(xyz_to_camera, float)[:3, :3] @ _SRGB_TO_XYZ
        white = m.sum(axis=1)
        if (white > 0).all() and usable(m / white[:, None]):
            return np.linalg.inv(m / white[:, None])
        m = np.asarray(camera_to_srgb, float)[:3, :3]
        white = m.sum(axis=1)
        if np.all(np.abs(white - 1) < 0.1) and usable(m):
            return m / white[:, None]
    except (TypeError, ValueError, IndexError, np.linalg.LinAlgError):
        pass
    return None


def _read_raw(path: str) -> dict:
    if _rawpy is None:
        raise UnusableFrame('reading RAW files needs rawpy (pip install rawpy)')
    from src.io_raw import _is_monochrome, _pattern_str, _visible_raw_pattern
    with _rawpy.imread(path) as raw:
        data = raw.raw_image_visible.copy()
        if data.ndim != 2:
            raise UnusableFrame('a RAW without a sensor mosaic is not supported')
        mono = _is_monochrome(raw)
        pattern = None if mono else _pattern_str(raw)
        if not mono and (np.shape(raw.raw_pattern) != (2, 2) or sorted(pattern) != list('BGGR')):
            raise UnusableFrame('this sensor has no 2 x 2 Bayer pattern (Fujifilm X-Trans?): '
                                'export 16-bit linear TIFFs instead')
        levels = list(raw.black_level_per_channel or [0])
        black = (np.full((2, 2), float(levels[0])) if mono or len(levels) < 4 else
                 np.array([[levels[int(c)] for c in row] for row in _visible_raw_pattern(raw)], float))
        balance = np.asarray(list(raw.daylight_whitebalance or [])[:3], float)
        matrix = colour_matrix(raw.rgb_xyz_matrix, raw.color_matrix)
        other = raw.other
        shot = {'exposure': _ratio(other.shutter_speed), 'iso': _ratio(other.iso_speed),
                'aperture': _ratio(other.aperture), 'start': None}
        stamp = getattr(other, 'timestamp', None)
        if stamp is not None:
            shot['start'] = float(calendar.timegm(stamp.timetuple()))
        white = float(raw.white_level or np.iinfo(data.dtype).max)
    shot.update({k: v for k, v in _shot_from_exif(path).items() if v is not None})
    good = balance.size == 3 and np.all(np.isfinite(balance)) and np.all(balance > 0)
    return dict(shot, kind='raw', data=data, pattern=pattern, black=black, white=white,
                balance=balance / balance[1] if good and not mono else None,
                matrix=matrix if good and not mono else None)


def _read_tiff(path: str) -> dict:
    if _tifffile is None:
        raise UnusableFrame('reading TIFF files needs tifffile (pip install tifffile)')
    from src.io_tiff import _channels_last
    with _tifffile.TiffFile(path) as tf:
        series = tf.series[0]
        shot = _shot_from_tifffile(tf.pages[0])
        data = _channels_last(series.asarray(), series.axes)
    white = float(np.iinfo(data.dtype).max) if data.dtype.kind in 'ui' else 1.0
    return dict(shot, kind='tiff', data=data, white=white)


def _read_jpeg(path: str) -> dict:
    if Image is None:
        raise UnusableFrame('reading JPEG files needs Pillow (pip install Pillow)')
    shot = _shot_from_pillow(path)
    with Image.open(path) as img:
        data = np.asarray(img.convert('RGB'))
    return dict(shot, kind='jpeg', data=data, white=255.0, srgb=True)


def _read(path: str) -> dict:
    ext = os.path.splitext(path)[1].lower()
    if ext in RAW_EXTENSIONS:
        return _read_raw(path)
    return _read_tiff(path) if ext in TIFF_EXTENSIONS else _read_jpeg(path)


# ---------------------------------------------------------------------------
# Finding the Moon
# ---------------------------------------------------------------------------

def _binned(lum: np.ndarray, b: int) -> np.ndarray:
    h, w = lum.shape[0] // b * b, lum.shape[1] // b * b
    return lum[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3), dtype=np.float32)


def _coarse_moon(img: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """``(y, x, radius)`` of the dark disk in a small square-root image: the point where the
    limb's gradients, which point straight away from the Moon's centre, meet."""
    s = ndimage.gaussian_filter(img, 1.0)
    lo, hi = np.percentile(s, 20), float(s.max())
    if not hi > lo:
        return None
    labels, n = ndimage.label(ndimage.binary_fill_holes(s > lo + 0.3 * (hi - lo)))
    if not n:
        return None
    blob = labels == 1 + int(np.argmax(ndimage.sum_labels(np.ones_like(s), labels, np.arange(1, n + 1))))
    cy, cx = ndimage.center_of_mass(blob)
    reach = 1.5 * np.sqrt(blob.sum() / np.pi) + 3
    gy, gx = ndimage.sobel(s, 0), ndimage.sobel(s, 1)
    mag = np.hypot(gy, gx)
    yy, xx = np.mgrid[:s.shape[0], :s.shape[1]].astype(np.float32)
    near = np.hypot(yy - cy, xx - cx) < reach
    keep = near & (mag > 0.15 * mag[near].max())
    for _ in range(12):
        out = keep & ((yy - cy) * gy + (xx - cx) * gx > 0)
        if out.sum() < 20:
            return None
        y, x, w = yy[out], xx[out], mag[out]
        ny, nx = gy[out] / w, gx[out] / w
        miss = (y - cy) * nx - (x - cx) * ny          # distance from centre to the gradient's line
        w = w / (1 + (miss / 2.0) ** 2)
        # least squares over lines through (y, x) along (ny, nx)
        a11, a22, a12 = np.sum(w * nx * nx), np.sum(w * ny * ny), -np.sum(w * nx * ny)
        c = y * nx - x * ny
        b1, b2 = np.sum(w * nx * c), -np.sum(w * ny * c)
        det = a11 * a22 - a12 * a12
        if not abs(det) > 1e-9:
            return None
        ny_, nx_ = (a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det
        moved = np.hypot(ny_ - cy, nx_ - cx)
        cy, cx = float(ny_), float(nx_)
        if moved < 0.01:
            break
    r = np.hypot(yy[out] - cy, xx[out] - cx)
    hist = np.bincount(np.round(r).astype(int), weights=mag[out] / np.maximum(r, 1))
    if hist.size < 4:
        return None
    return cy, cx, float(np.argmax(ndimage.gaussian_filter1d(hist, 1.0)))


def _fit_circle(y: np.ndarray, x: np.ndarray, start: Tuple[float, float, float],
                radius: Optional[float]) -> Tuple[float, float, float, float]:
    """Robust circle through limb points (prominences and beads stand off it); a given
    ``radius`` is kept. Returns ``(y, x, radius, rms)``."""
    cy, cx, r = start
    if radius:
        r = radius
    scale = None
    for _ in range(25):
        d = np.hypot(y - cy, x - cx)
        res = d - r
        scale = max(1.4826 * float(np.median(np.abs(res - (0 if radius else np.median(res))))), 0.03)
        w = np.clip(1 - (res / (4.0 * scale)) ** 2, 0, None) ** 2
        cols = [(cy - y) / d, (cx - x) / d] + ([] if radius else [-np.ones_like(d)])
        a = np.stack(cols, 1)
        aw = a * w[:, None]
        step = np.linalg.lstsq(aw.T @ a, -aw.T @ res, rcond=None)[0]
        cy, cx = cy + step[0], cx + step[1]
        if not radius:
            r += step[2]
        if np.abs(step).max() < 1e-4:
            break
    return float(cy), float(cx), float(r), float(scale)


def measure_limb(lum: np.ndarray, start: Tuple[float, float, float], clip_at: float,
                 radius: Optional[float] = None) -> Optional[dict]:
    """The Moon's limb to a fraction of a pixel around ``start``: the steepest dark-to-bright
    step along each of 720 rays, then a circle through them."""
    cy, cx, r0 = start
    ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    step = max(r0 / 400.0, 0.25)
    rr = np.arange(0.80 * r0, 1.20 * r0, step)
    if rr.size < 9:
        return None
    ry = cy + rr[None] * np.sin(ang)[:, None]
    rx = cx + rr[None] * np.cos(ang)[:, None]
    prof = ndimage.map_coordinates(lum, [ry, rx], order=1, mode='nearest')
    prof = np.sqrt(np.clip(prof, 0, None))
    prof = ndimage.gaussian_filter1d(ndimage.gaussian_filter1d(prof, 1.5, axis=0, mode='wrap'),
                                     1.5, axis=1)
    slope = np.diff(prof, axis=1)
    j = np.argmax(slope[:, 1:-1], axis=1) + 1
    i = np.arange(ang.size)
    a, b, c = slope[i, j - 1], slope[i, j], slope[i, j + 1]
    curve = a - 2 * b + c
    frac = np.where(curve < 0, 0.5 * (a - c) / np.where(curve == 0, 1, curve), 0.0)
    at = rr[0] + (j + 0.5 + np.clip(frac, -0.5, 0.5)) * step
    n = prof.shape[1]
    inside, outside = prof[:, : n // 3].mean(1), prof[:, n // 2: n // 2 + n // 5].mean(1)
    noise = 1.4826 * np.median(np.abs(np.diff(prof[:, : n // 3], axis=1))) + 1e-9
    good = (outside - inside > 5 * noise) & (outside > 1.15 * inside) & (b > 0)
    if good.sum() < 60:
        return None
    y, x = cy + at * np.sin(ang), cx + at * np.cos(ang)
    fy, fx, fr, rms = _fit_circle(y[good], x[good], start, radius)
    near = ndimage.map_coordinates(lum, [fy + 1.03 * fr * np.sin(ang), fx + 1.03 * fr * np.cos(ang)],
                                   order=1, mode='nearest')
    return {'moon': (fy, fx), 'radius': fr, 'rms': rms, 'ring': float(good.mean()),
            'clipped': float(np.mean(near >= clip_at))}


def _mosaic_lum(data: np.ndarray, black: np.ndarray, white: float, srgb: bool) -> Tuple[np.ndarray, int]:
    """A luminance good enough to find the Moon in, 0..1, and its scale: one value per 2 x 2
    mosaic cell, or per pixel of an RGB photo."""
    if data.ndim == 3:
        lum = data[:, :, 1].astype(np.float32) / white
        return (_undo_srgb(lum) if srgb else lum), 1
    h, w = data.shape[0] // 2 * 2, data.shape[1] // 2 * 2
    d = data[:h, :w].astype(np.float32)
    lum = (d[0::2, 0::2] + d[0::2, 1::2] + d[1::2, 0::2] + d[1::2, 1::2]) / 4 - float(black.mean())
    return lum / float(white - black.mean()), 2


def find_moon(data: np.ndarray, black: np.ndarray, white: float, srgb: bool = False) -> dict:
    """The Moon in a whole photo, in the photo's pixels. Raises ``UnusableFrame``."""
    lum, scale = _mosaic_lum(data, black, white, srgb)
    # half a percent of stray values (hot pixels) must not set the scale
    b = max(1, int(np.ceil(max(lum.shape) / 900)))
    small = np.sqrt(np.clip(ndimage.median_filter(_binned(lum, b), 3), 0, None))
    if float(small.max()) ** 2 < 0.004:
        raise UnusableFrame('too dark to find the Moon')
    coarse = _coarse_moon(small)
    if coarse is None or coarse[2] * b < 12:
        raise UnusableFrame('no eclipsed Sun found')
    start = tuple(v * b + (b - 1) / 2 for v in coarse[:2]) + (coarse[2] * b,)
    fit = measure_limb(lum, start, CLIP_FRACTION)
    if fit is not None:                      # once more from the better centre
        fit = measure_limb(lum, (*fit['moon'], fit['radius']), CLIP_FRACTION) or fit
    if fit is None or not 0.7 < fit['radius'] / start[2] < 1.4:
        raise UnusableFrame('no eclipsed Sun found')
    if fit['ring'] < MIN_RING:
        raise UnusableFrame(f"not totality: only {100 * fit['ring']:.0f}% of the Moon's edge is lit")
    off = (scale - 1) / 2
    fit['moon'] = tuple(v * scale + off for v in fit['moon'])
    fit['radius'] *= scale
    fit['rms'] *= scale
    return fit


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------

def load_frame(path: str, half_width: float = 4.0) -> EclipseFrame:
    """One photo, cropped to ``half_width`` Moon radii each way around the Moon. Raises
    ``UnusableFrame`` with the reason when it cannot take part."""
    try:
        got = _read(path)
    except UnusableFrame:
        raise
    except Exception as e:
        _log.debug("eclipse: cannot read %s", path, exc_info=True)
        raise UnusableFrame(f'cannot be read ({type(e).__name__}: {e})') from e
    if not got.get('exposure') or not got.get('iso'):
        missing = 'exposure time' if not got.get('exposure') else 'ISO'
        raise UnusableFrame(f'the file does not hold the {missing}')
    data, white = got['data'], got['white']
    black = got.get('black')
    black = np.zeros((2, 2)) if black is None else black
    fit = find_moon(data, black, white, got.get('srgb', False))
    (my, mx), r = fit['moon'], fit['radius']
    half = (half_width + EDGE_MARGIN) * r
    y0, x0 = (max(0, int(v - half) // 2 * 2) for v in (my, mx))       # even: keeps the CFA phase
    y1, x1 = int(np.ceil(my + half)) + 1, int(np.ceil(mx + half)) + 1
    crop = data[y0:y1, x0:x1]
    if crop.ndim == 2:
        crop = crop[: crop.shape[0] // 2 * 2, : crop.shape[1] // 2 * 2]
    start = got.get('start')
    return EclipseFrame(
        path=path, exposure=got['exposure'], iso=got['iso'], aperture=got.get('aperture'),
        when=None if start is None else start + got['exposure'] / 2, kind=got['kind'],
        data=crop.copy(), origin=(y0, x0), white=white, black=black,
        moon=(my - y0, mx - x0), radius=r, limb_rms=fit['rms'], limb_clipped=fit['clipped'],
        pattern=got.get('pattern'), balance=got.get('balance'),
        matrix=got.get('matrix'), srgb=got.get('srgb', False))


def _undo_srgb(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.04045) + 0.055) / 1.055) ** 2.4
                    ).astype(np.float32)


def linear_rgb(frame: EclipseFrame) -> Tuple[np.ndarray, np.ndarray]:
    """``(rgb, clipped)`` of the crop: linear light with 1.0 = the sensor's white level, no
    white balance, and the pixels a clipped sample could have reached.

    Noise keeps both signs. The Bayer path is the plain linear Malvar filter:
    ``debayer.debayer``'s methods re-measure the greens or steer by the data, which moved the
    mean of a signal below the noise (green 9 came out as 12 to 21), and the outer corona of a
    short exposure is such a signal."""
    d = frame.data
    if d.ndim == 3:
        clipped = (d >= CLIP_FRACTION * frame.white).any(axis=2)
        rgb = d.astype(np.float32) / np.float32(frame.white)
        return (_undo_srgb(rgb) if frame.srgb else rgb), clipped
    x = d.astype(np.float32)
    for r in range(2):
        for c in range(2):
            b = float(frame.black[r, c])
            x[r::2, c::2] = (x[r::2, c::2] - b) / (frame.white - b)
    clipped = x >= CLIP_FRACTION
    if frame.pattern is None:
        return np.repeat(x[:, :, None], 3, axis=2), clipped
    from src.debayer import _malvar_raw
    # the filter reaches two pixels: every output a clipped sample went into is marked
    clipped = ndimage.maximum_filter(clipped, size=5)
    return np.asarray(_malvar_raw(x, frame.pattern), np.float32), clipped


def expand_inputs(paths: Sequence[str]) -> List[str]:
    """The photos in ``paths`` (files and folders), each once. A folder that holds RAW files
    gives only those: the JPEG and TIFF beside a RAW are copies of the same shot."""
    out: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            names = sorted(n for n in os.listdir(p) if os.path.splitext(n)[1].lower() in EXTENSIONS)
            for group in (RAW_EXTENSIONS, TIFF_EXTENSIONS, JPEG_EXTENSIONS):
                picked = [n for n in names if os.path.splitext(n)[1].lower() in group]
                if picked:
                    out += [os.path.join(p, n) for n in picked]
                    break
        elif os.path.isfile(p):
            out.append(p)
        else:
            raise FileNotFoundError(p)
    seen, unique = set(), []
    for p in out:
        key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def group_brackets(frames: Sequence[EclipseFrame], pause: float = 5.0) -> List[List[int]]:
    """Frame indices in bracket runs: a new run starts after a pause, or when the exposure
    turns back towards where the run began (..., 1/8, 1/2, 2 | 1/2000, 1/500, ...)."""
    order = sorted(range(len(frames)), key=lambda i: (frames[i].when or 0.0, frames[i].path))
    runs: List[List[int]] = []
    for i in order:
        if runs:
            run = runs[-1]
            prev, cur = frames[run[-1]], frames[i]
            gap = (cur.when or 0) - (prev.when or 0) - (cur.exposure + prev.exposure) / 2
            step = np.log2(cur.sensitivity / prev.sensitivity)
            first = np.log2(prev.sensitivity / frames[run[0]].sensitivity)
            back = len(run) > 2 and step * first < 0 and abs(step) > 0.6 * abs(first)
            if gap <= pause and not back:
                run.append(i)
                continue
        runs.append([i])
    return runs
