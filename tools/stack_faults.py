#!/usr/bin/env python3
"""Numbers for three faults that combining nights has left in a picture (issues #645, #646, #647).

    python tools/stack_faults.py STACK.fits [PICTURE.jpg]

* ``grey_patches``: colourless areas beside a clipped core, darker than the core itself. In the
  linear stack.
* ``dark_rings``: bright stars in a dark hole in the finished picture that is not in the linear
  stack, so the finishing made it.
* ``corner_tint``: how much one corner's sky differs in colour from the rest. In both.

``tools/check_samples.py`` runs them on its combined cases. ``LIMITS`` holds the largest value a
sound picture may have; dev-notes/maintenance.md has the measurements behind them.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _lum(rgb: np.ndarray) -> np.ndarray:
    from src.debayer import luminance
    return luminance(rgb).astype(np.float32)


# --- grey patches ---------------------------------------------------------------------------

GREY_TOL = 0.01          # channels within 1% of each other: no colour left
GREY_WHITE = 0.90        # from this share of the brightest level on it is the white core itself
GREY_DARK = 0.15         # below this share it is not beside a burnt-out core
GREY_MIN_AREA = 80       # px left after the opening; a bright star's clipped core leaves less
GREY_CORE_AREA = 1000    # px at the white level: a burnt-out core, not a star
GREY_CORE_REACH = 60     # px from it that count as beside it


def grey_patches(rgb: np.ndarray) -> Dict[str, float]:
    """Area (px) of the colourless patches beside the white core, and the largest one's share of
    the white level. A nebula passes through grey only along thin lines, which the opening drops.
    Elsewhere grey is no fault: in the rim that one night alone covers, bright stars burn out at
    that night's own level."""
    top = rgb.max(axis=2)
    white = float(np.percentile(top, 99.995))
    grey = (top - rgb.min(axis=2)) <= GREY_TOL * np.maximum(top, 1e-6)
    m = grey & (top > GREY_DARK * white) & (top < GREY_WHITE * white)
    m = ndi.binary_opening(m, structure=np.ones((3, 3), bool), iterations=2)
    core, _ = ndi.label(top >= GREY_WHITE * white)
    core = (np.bincount(core.ravel()) >= GREY_CORE_AREA)[core] & (core > 0)
    lab, n = ndi.label(m)
    if n == 0 or not core.any():
        return {'area': 0, 'level': 0.0}
    beside = np.unique(lab[ndi.distance_transform_edt(~core) <= GREY_CORE_REACH])
    lab[~np.isin(lab, beside)] = 0
    if not lab.any():
        return {'area': 0, 'level': 0.0}
    size = np.bincount(lab.ravel())[1:]
    big = int(np.argmax(size)) + 1
    return {'area': int(size[size >= GREY_MIN_AREA].sum()),
            'level': round(float(np.median(top[lab == big])) / white, 2)}


# --- dark rings -----------------------------------------------------------------------------

def _ring_profile(lum: np.ndarray, y: float, x: float, radii: np.ndarray) -> Optional[np.ndarray]:
    """Median of ``lum`` in one-pixel rings around (y, x), one per radius; None at the edge."""
    r = int(radii[-1]) + 2
    y0, x0 = int(round(y)), int(round(x))
    if y0 < r or x0 < r or y0 + r >= lum.shape[0] or x0 + r >= lum.shape[1]:
        return None
    gy, gx = np.mgrid[-r:r + 1, -r:r + 1]
    d = np.hypot(gy + y0 - y, gx + x0 - x)
    cut = lum[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1]
    return np.array([np.median(cut[np.abs(d - q) <= 0.5]) for q in radii])


def bright_stars(lum: np.ndarray, count: int = 40, apart: float = 60.0) -> List[Tuple[float, float]]:
    """(y, x) of up to ``count`` bright stars with no brighter one within ``apart`` px."""
    from src.quality import detect_stars_auto
    src = detect_stars_auto(lum)
    if src is None or len(src) == 0:
        return []
    yy, xx = np.asarray(src['ycentroid'], float), np.asarray(src['xcentroid'], float)
    order = np.argsort(-np.asarray(src['flux'], float))
    out: List[Tuple[float, float]] = []
    for i in order[:20 * count]:
        if all(np.hypot(yy[i] - a, xx[i] - b) >= apart for a, b in out):
            out.append((float(yy[i]), float(xx[i])))
            if len(out) >= count:
                break
    return out


RING_FROM, RING_TO, RING_AROUND = 8, 46, 56     # px: the hole is looked for in 8-46, compared with 46-56
HOLE_LEVELS = 4.0        # grey levels (of 255) a hole is at least deep
HOLE_SHARE = 0.6         # and this share of the brightness around it
HOLE_SIGMA = 3.0         # already in the linear stack when this many noise sigmas deep there


def _hole(lum: np.ndarray, y: float, x: float) -> Optional[Tuple[float, float]]:
    """(how far the darkest ring around the star is below its surroundings, the surroundings)."""
    radii = np.arange(RING_FROM, RING_AROUND + 1, dtype=float)
    p = _ring_profile(lum, y, x, radii)
    if p is None:
        return None
    around = float(np.median(p[radii >= RING_TO]))
    return around - float(p[radii < RING_TO].min()), around


def dark_rings(stack: np.ndarray, picture: np.ndarray, stars: List[Tuple[float, float]],
               noise: float) -> Dict[str, float]:
    """Holes around the given stars before (linear luminance, in ``noise``) and after the finishing
    (picture luminance, 0-255).

    ``share``: the part of the stars that sit in a hole in the picture and not in the stack, among
    those whose surroundings are bright enough to show one. ``before`` / ``after``: median depth."""
    before, after, made = [], [], []
    for y, x in stars:
        a, b = _hole(stack, y, x), _hole(picture, y, x)
        if a is None or b is None:
            continue
        before.append(a[0] / max(noise, 1e-9))
        after.append(b[0])
        if b[1] >= HOLE_LEVELS:
            made.append(b[0] >= max(HOLE_LEVELS, HOLE_SHARE * b[1]) and before[-1] < HOLE_SIGMA)
    return {'stars': len(made), 'share': round(float(np.mean(made)), 3) if made else 0.0,
            'before': round(float(np.median(before)), 2) if before else 0.0,
            'after': round(float(np.median(after)), 2) if after else 0.0}


# --- corner tint ----------------------------------------------------------------------------

def corner_tint(rgb: np.ndarray, unit: float = 1.0, part: float = 0.08, block: int = 32) -> Dict[str, object]:
    """The corner whose sky colour is furthest from the rest of the frame's, in ``unit``.

    Block means without the brightest tenth (stars drop out; a median reads 0 all over a picture
    whose sky is black); a corner is ``part`` of each side. ``tint`` is the largest
    difference between two channels' offsets from their own sky, so a corner that is only brighter
    or darker has none."""
    h, w = rgb.shape[:2]
    ny, nx = h // block, w // block
    b = rgb[:ny * block, :nx * block].reshape(ny, block, nx, block, 3).transpose(0, 2, 1, 3, 4)
    keep = int(0.9 * block * block)
    med = np.partition(b.reshape(ny, nx, block * block, 3), keep, axis=2)[:, :, :keep].mean(axis=2)
    sky = np.median(med, axis=(0, 1))
    cy, cx = max(2, int(round(part * ny))), max(2, int(round(part * nx)))
    best = {'tint': 0.0, 'corner': '', 'offsets': [0.0, 0.0, 0.0]}
    for name, sl in {'upper left': (slice(0, cy), slice(0, cx)), 'upper right': (slice(0, cy), slice(-cx, None)),
                     'lower left': (slice(-cy, None), slice(0, cx)),
                     'lower right': (slice(-cy, None), slice(-cx, None))}.items():
        off = (np.median(med[sl].reshape(-1, 3), axis=0) - sky) / unit
        tint = float(off.max() - off.min())
        if tint > best['tint']:
            best = {'tint': round(tint, 2), 'corner': name, 'offsets': [round(float(v), 2) for v in off]}
    return best


# --- together -------------------------------------------------------------------------------

LIMITS = {'grey_patch': 300,       # px; 0 on one Orion night, 43,000 with the fault
          'dark_ring': 0.10,
          'corner_stack': 1.1,      # of the pixel noise
          'corner_picture': 0.5}    # grey levels


def measure(stack_path: str, picture_path: Optional[str] = None) -> Dict[str, object]:
    """All three on a linear stack and, when it is there, its picture."""
    from src.merge import load_merge_stack
    rgb, _ = load_merge_stack(stack_path)
    return measure_images(rgb, _read_picture(picture_path) if picture_path else None)


def _read_picture(path: str) -> Optional[np.ndarray]:
    if not os.path.isfile(path):
        return None
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB')).astype(np.float32)


def measure_images(rgb: np.ndarray, picture: Optional[np.ndarray]) -> Dict[str, object]:
    from check_samples import tile_noise
    lum = _lum(rgb)
    noise = tile_noise(lum)
    out: Dict[str, object] = {'grey_patch': grey_patches(rgb), 'corner_stack': corner_tint(rgb, noise)}
    if picture is not None and picture.shape == rgb.shape:
        out['dark_ring'] = dark_rings(lum, _lum(picture), bright_stars(lum), noise)
        out['corner_picture'] = corner_tint(picture)
    return out


def problems(m: Dict[str, object], checks: Tuple[str, ...]) -> List[str]:
    """The faults over their limit, in words; a measure that could not be made is one too."""
    out = []
    if 'grey_patch' in checks:
        g = m.get('grey_patch')
        if g is None:
            out.append('grey patches: not measured')
        elif g['area'] > LIMITS['grey_patch']:
            out.append(f"grey patches beside the burnt-out core: {g['area']} px at {g['level']:.0%} of white "
                       f"(limit {LIMITS['grey_patch']} px)")
    if 'dark_ring' in checks:
        d = m.get('dark_ring')
        if d is None or not d['stars']:
            out.append('dark holes around stars: not measured (no picture, or no star on a bright enough sky)')
        elif d['share'] > LIMITS['dark_ring']:
            out.append(f"dark holes around {d['share']:.0%} of {d['stars']} bright stars in the picture, not in the "
                       f"stack (limit {LIMITS['dark_ring']:.0%})")
    if 'corner' in checks:
        for key, where, unit in (('corner_stack', 'linear stack', 'x the noise'),
                                 ('corner_picture', 'picture', 'grey levels')):
            c = m.get(key)
            if c is None:
                out.append(f'corner colour in the {where}: not measured')
            elif c['tint'] > LIMITS[key]:
                out.append(f"coloured {c['corner']} corner in the {where}: {c['tint']} {unit}, R/G/B "
                           f"{'/'.join(f'{v:+.1f}' for v in c['offsets'])} (limit {LIMITS[key]})")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if not 1 <= len(a) <= 2:
        sys.exit('usage: python tools/stack_faults.py STACK.fits [PICTURE.jpg]')
    pic = a[1] if len(a) > 1 else os.path.splitext(a[0])[0] + '.jpg'
    for k, v in measure(a[0], pic).items():
        print(f'{k}: ' + ', '.join(f'{i} {j}' for i, j in v.items()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
