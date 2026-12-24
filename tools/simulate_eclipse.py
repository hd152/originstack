"""Simulated exposure brackets of a total solar eclipse with a known true corona, for testing
``src/eclipse.py`` without anyone's photographs.

Everything is a formula of position in solar radii, so the truth can be evaluated on any
pixel grid without resampling: a K+F corona (Baumbach's profile) with streamers, polar
plumes and fine threads, red prominences on the *Sun*, a Moon that slides across it
carrying an earthshine pattern, and sky light. Each frame then gets what a camera on a
tripod or tracker does to it: pointing drift and shake, field rotation, a shutter that is
not quite the nominal speed, shot and read noise, a black level, clipping, a Bayer mosaic.

    python tools/simulate_eclipse.py OUT_DIR [--radius 100] [--runs 3] [--mount tripod]
        [--format dng|tiff|jpeg] [--contact] [--seed 1]

``dng`` files are real RAW files (LibRaw decodes them) with exposure, ISO, aperture and
time in their EXIF. ``truth.json`` holds each frame's true geometry. Not simulated:
atmospheric blur, scattered light in the lens, cloud, motion blur within an exposure.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

MOON_RATIO = 1.04                    # the Moon's radius in solar radii (2027's is 1.04)
MOON_SPEED = 0.5 / 978.0             # its slide across the Sun, solar radii per second
NOMINAL = (1 / 1000, 1 / 250, 1 / 60, 1 / 15, 1 / 4, 1.0, 4.0)
CAMERA_RGB = np.array([0.52, 1.0, 0.66])     # daylight as this camera's raw channels see it
WHITE, BLACK = 15871, 512
FULL_WELL, READ_E = 60000.0, 3.0     # electrons at ISO 100
# White-level units per (B/Bsun x s) at ISO 100, f/8. From the sunny-16 rule: a white sheet in
# sunlight (2.2e-5 Bsun) fills about half the range in 1/400 s.
EXPOSURE_SCALE = 1.0e7


@dataclass
class Shot:
    name: str
    exposure: float                  # what the EXIF says
    true_exposure: float
    iso: float
    aperture: float
    time: float                      # start, seconds after the first frame
    sun: Tuple[float, float]         # (y, x), pixels
    moon: Tuple[float, float]
    angle: float                     # field rotation, radians
    contact: bool = False


def corona(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True brightness ``(..., 3)`` in units of the Sun's disk, at ``x, y`` solar radii from
    the Sun's centre: corona and prominences, no Moon, no sky."""
    r = np.maximum(np.hypot(x, y), 0.9)
    a = np.arctan2(y, x)
    q = 1 / r
    q2 = q * q
    q4 = q2 * q2
    q16 = q4 * q4 * q4 * q4
    base = 1e-6 * (2.565 * q16 * q + 1.425 * q4 * q2 * q + 0.0532 * q2 * np.sqrt(q))
    f = np.ones_like(r)
    for at, width, amp in ((0.2, 0.30, 1.6), (2.9, 0.26, 1.3), (3.9, 0.17, 0.9), (5.6, 0.2, 1.1)):
        d = np.mod(a - at - 0.05 * (r - 1) + np.pi, 2 * np.pi) - np.pi
        f += amp * np.exp(-0.5 * (d / (width / (0.6 + 0.4 * r))) ** 2) * (1 - np.exp(-(r - 0.9) / 0.5))
    polar = np.abs(np.sin(a)) ** 8
    f *= 1 - 0.35 * polar * (1 + 0.5 * np.sin(46 * a))
    f *= 1 + 0.05 * np.sin(61 * a + 3 * np.sin(2 * r)) + 0.04 * np.sin(97 * a - 2.0 * r)
    out = np.repeat((base * f)[..., None], 3, axis=-1)
    for at, height, size in ((0.9, 1.035, 0.022), (2.2, 1.05, 0.03), (4.6, 1.03, 0.018)):
        g = np.exp(-0.5 * (((x - height * np.cos(at)) ** 2 + (y - height * np.sin(at)) ** 2) / size ** 2))
        for ch, tint in enumerate((1.0, 0.18, 0.35)):
            out[..., ch] += 1.2e-5 * tint * g
    return out


def _moonlight(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Earthshine at ``u, v`` lunar radii from the Moon's centre."""
    m = 1 + 0.35 * np.sin(5 * u + 1) * np.cos(4 * v) + 0.25 * np.sin(11 * u - 7 * v)
    return 6e-10 * m


def scene(shape: Tuple[int, int], sun, moon, radius: float, angle: float, beads: bool = False,
          sky: float = 1.5e-9) -> np.ndarray:
    """``(h, w, 3)`` brightness on a pixel grid. ``radius``: the Sun's, in pixels."""
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    dy, dx = (yy - sun[0]) / radius, (xx - sun[1]) / radius
    c, s = np.cos(angle), np.sin(angle)
    img = corona(c * dx + s * dy, -s * dx + c * dy)
    my, mx = (yy - moon[0]) / radius, (xx - moon[1]) / radius
    rm = np.hypot(my, mx)
    if beads:                        # a sliver of photosphere at the trailing limb
        d2 = (mx - MOON_RATIO * 1.004) ** 2 + my ** 2
        img += (3e-2 * np.exp(-0.5 * d2 / 0.02 ** 2) + 4e-7 / (d2 + 0.02))[..., None]
    cover = np.clip((MOON_RATIO - rm) * radius + 0.5, 0, 1)[..., None]
    return img * (1 - cover) + cover * _moonlight(mx / MOON_RATIO, my / MOON_RATIO)[..., None] + sky


def expose(img: np.ndarray, shot: Shot, rng) -> np.ndarray:
    """uint16 RGGB mosaic of a scene."""
    k = EXPOSURE_SCALE * shot.true_exposure * shot.iso / 100 * (8 / shot.aperture) ** 2
    x = np.empty(img.shape[:2])
    for r, c, ch in ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)):
        x[r::2, c::2] = img[r::2, c::2, ch] * CAMERA_RGB[ch] * k
    well = FULL_WELL * 100 / shot.iso
    e = np.minimum(x, 4.0) * well
    e = rng.poisson(e) + rng.normal(0, READ_E, x.shape)
    return np.clip(np.round(BLACK + e / well * (WHITE - BLACK)), 0, WHITE).astype(np.uint16)


def plan(radius: float, runs: int = 3, mount: str = 'tripod', contact: bool = False,
         seed: int = 1, shape: Optional[Tuple[int, int]] = None, iso: float = 100,
         run_gap: float = 40.0) -> Tuple[Tuple[int, int], List[Shot]]:
    """The camera's program: ``runs`` brackets spread over totality."""
    rng = np.random.default_rng(seed)
    shape = shape or (int(11 * radius) // 2 * 2, int(14 * radius) // 2 * 2)
    times, t = [], 0.0
    for run in range(runs):
        for e in NOMINAL:
            times.append((t, e))
            t += e + 0.6
        t += run_gap
    mid = times[-1][0] / 2
    drift = 15 / 978 if mount == 'tripod' else 0.05 / 978       # solar radii per second
    spin = np.deg2rad(0.004) if mount == 'tripod' else 0.0      # per second
    track = 0.35                                                # direction of the Moon's slide
    shots = []
    centre = np.array(shape) / 2 - 0.5
    for i, (start, e) in enumerate(times):
        dt = start + e / 2 - mid
        run_no = i // len(NOMINAL)
        rel = dt if mount != 'tripod' else dt - (times[run_no * len(NOMINAL)][0] - mid) - 3.0
        sun = centre + radius * drift * rel * np.array([0.55, 0.83]) + rng.normal(0, 0.012 * radius, 2)
        slide = MOON_SPEED * dt * radius
        ang = spin * dt
        moon = sun + slide * np.array([np.sin(track + ang), np.cos(track + ang)]) \
            + 0.01 * radius * np.array([np.cos(ang), -np.sin(ang)])
        # real shutters run in exact thirds of a stop (1/60 is 1/64) and scatter a little
        true = 2.0 ** (round(3 * np.log2(e)) / 3) * float(np.exp(rng.normal(0, 0.01)))
        shots.append(Shot(f'IMG_{i + 1:04d}', e, true, iso, 8.0, start, tuple(sun), tuple(moon), ang))
    if contact:
        s = shots[1]
        shots.append(Shot(f'IMG_{len(shots) + 1:04d}', s.exposure, s.true_exposure, iso, 8.0,
                          shots[-1].time + 4, tuple(centre),
                          tuple(centre + radius * np.array([0.0, -0.035])), shots[-1].angle, True))
    return shape, shots


# --- writers -----------------------------------------------------------------

def _tiff(tags: dict, pixels: bytes) -> bytes:
    """A one-image little-endian TIFF. ``tags``: code -> (type, values); code 34665's values
    are the Exif block's own tags."""
    size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 10: 8}
    code = {1: 'B', 3: 'H', 4: 'I', 5: 'II', 7: 'B', 10: 'ii'}

    def pack(kind, values):
        if kind == 2:
            return values.encode('ascii') + b'\0'
        flat = [v for pair in values for v in pair] if kind in (5, 10) else values
        return struct.pack('<' + code[kind][0] * len(flat), *flat)

    def block(entries: dict, at: int) -> bytes:
        head, tail = struct.pack('<H', len(entries)), b''
        data_at = at + 2 + 12 * len(entries) + 4
        for tag in sorted(entries):
            kind, values = entries[tag]
            raw = pack(kind, values)
            count = len(raw) // size[kind]
            if len(raw) <= 4:
                field = raw.ljust(4, b'\0')
            else:
                tail += b'\0' * (len(tail) % 2)
                field = struct.pack('<I', data_at + len(tail))
                tail += raw
            head += struct.pack('<HHI', tag, kind, count) + field
        out = head + b'\0\0\0\0' + tail
        return out + b'\0' * (len(out) % 2)

    exif = tags.pop(34665)
    tags = dict(tags)
    tags[279] = (4, [len(pixels)])
    tags[273] = (4, [8])
    exif_at = 8 + len(pixels) + len(pixels) % 2
    exif_block = block(exif, exif_at)
    tags[34665] = (4, [exif_at])
    main_at = exif_at + len(exif_block)
    return (b'II*\0' + struct.pack('<I', main_at) + pixels + b'\0' * (len(pixels) % 2)
            + exif_block + block(tags, main_at))


def _exif(shot: Shot) -> dict:
    when = datetime.datetime(2027, 8, 2, 10, 5, 0) + datetime.timedelta(seconds=shot.time)
    e = shot.exposure
    return {0x829A: (5, [(1, round(1 / e)) if e < 0.4 else (round(e * 10), 10)]),
            0x829D: (5, [(round(shot.aperture * 10), 10)]),
            0x8827: (3, [int(shot.iso)]),
            0x9003: (2, when.strftime('%Y:%m:%d %H:%M:%S')),
            0x9291: (2, f'{when.microsecond // 10000:02d}')}


def write_dng(path: str, mosaic: np.ndarray, shot: Shot) -> None:
    h, w = mosaic.shape
    neutral = [(round(v * 10000), 10000) for v in CAMERA_RGB]
    # XYZ to camera: daylight (D65) must come out as the camera's neutral
    diag = [round(v / w * 10000) for v, w in zip(CAMERA_RGB, (0.9505, 1.0, 1.0890))]
    xyz = [(diag[i // 4], 10000) if i % 4 == 0 else (0, 1) for i in range(9)]
    tags = {254: (4, [0]), 256: (4, [w]), 257: (4, [h]), 258: (3, [16]), 259: (3, [1]),
            262: (3, [32803]), 271: (2, 'Simulated'), 272: (2, 'Eclipse camera'), 274: (3, [1]),
            277: (3, [1]), 278: (4, [h]), 33421: (3, [2, 2]), 33422: (1, [0, 1, 1, 2]),
            50706: (1, [1, 4, 0, 0]), 50708: (2, 'Simulated Eclipse camera'),
            50714: (3, [BLACK]), 50717: (3, [WHITE]), 50721: (10, xyz), 50728: (5, neutral),
            50778: (3, [21]), 34665: _exif(shot)}
    with open(path, 'wb') as fh:
        fh.write(_tiff(tags, mosaic.astype('<u2').tobytes()))


def _rgb16(img: np.ndarray, shot: Shot, rng, srgb: bool) -> np.ndarray:
    k = EXPOSURE_SCALE * shot.true_exposure * shot.iso / 100 * (8 / shot.aperture) ** 2
    well = FULL_WELL * 100 / shot.iso
    e = rng.poisson(np.minimum(img * k, 4.0) * well) + rng.normal(0, READ_E, img.shape)
    x = np.clip(e / well, 0, 1)
    if srgb:
        x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)
    return x


def write_tiff(path: str, x: np.ndarray, shot: Shot) -> None:
    h, w = x.shape[:2]
    tags = {254: (4, [0]), 256: (4, [w]), 257: (4, [h]), 258: (3, [16, 16, 16]), 259: (3, [1]),
            262: (3, [2]), 277: (3, [3]), 278: (4, [h]), 284: (3, [1]), 34665: _exif(shot)}
    with open(path, 'wb') as fh:
        fh.write(_tiff(tags, np.round(x * 65535).astype('<u2').tobytes()))


def write_jpeg(path: str, x: np.ndarray, shot: Shot) -> None:
    from PIL import ExifTags, Image
    exif = Image.Exif()
    sub = exif.get_ifd(ExifTags.IFD.Exif)
    for tag, (kind, values) in _exif(shot).items():
        sub[tag] = values if kind == 2 else (values[0][0] / values[0][1] if kind == 5 else values[0])
    Image.fromarray(np.round(x * 255).astype(np.uint8)).save(path, quality=95, subsampling=0, exif=exif)


def write_session(out_dir: str, radius: float = 100, fmt: str = 'dng', seed: int = 1,
                  srgb_tiff: bool = False, workers: int = 4, only: Optional[Sequence[int]] = None, **program) -> dict:
    """Write the photos (``only``: these indices of the program) and ``truth.json``; returns
    the truth."""
    shape, shots = plan(radius, seed=seed, **program)
    os.makedirs(out_dir, exist_ok=True)

    def write(i: int) -> None:
        shot = shots[i]
        rng = np.random.default_rng([seed, i])
        img = scene(shape, shot.sun, shot.moon, radius, shot.angle, shot.contact)
        stem = os.path.join(out_dir, shot.name)
        if fmt == 'dng':
            write_dng(stem + '.dng', expose(img, shot, rng), shot)
        elif fmt == 'tiff':
            write_tiff(stem + '.tif', _rgb16(img, shot, rng, srgb_tiff), shot)
        else:
            write_jpeg(stem + '.jpg', _rgb16(img, shot, rng, True), shot)

    with ThreadPoolExecutor(max(1, min(workers, len(shots)))) as pool:
        list(pool.map(write, range(len(shots)) if only is None else only))
    truth = {'radius': radius, 'shape': list(shape), 'shots': [asdict(s) for s in shots]}
    with open(os.path.join(out_dir, 'truth.json'), 'w', encoding='utf-8') as fh:
        json.dump(truth, fh, indent=1)
    return truth


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('out_dir')
    p.add_argument('--radius', type=float, default=100, help="the Sun's radius in pixels")
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--mount', choices=['tripod', 'tracker'], default='tripod')
    p.add_argument('--format', choices=['dng', 'tiff', 'jpeg'], default='dng')
    p.add_argument('--contact', action='store_true', help='add a diamond-ring frame')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    truth = write_session(a.out_dir, a.radius, a.format, a.seed, runs=a.runs, mount=a.mount,
                          contact=a.contact)
    print(f"{len(truth['shots'])} photos in {a.out_dir}")


if __name__ == '__main__':
    main()
