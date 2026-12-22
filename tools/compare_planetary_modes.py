"""Stack one SER video with whole-frame and with multi-point alignment, side by side.

Prints each stack's sharpness (``planetary.sharpness_report``: gradient energy over the
disk divided by its brightness squared, the same measure that ranks frames) and writes
both stacks' sharpened previews next to each other in one JPEG. With ``--truth`` (the
.npy from ``tools/simulate_planetary_ser.py``) it also scores each stack against the
true image: the Gaussian blur that, applied to the truth, best matches the stack
("equivalent blur", smaller is sharper), and the residual left after that match.

    python tools/compare_planetary_modes.py video.ser [--keep 0.25] [--ap-size 0]
        [--truth truth.npy] [--out compare.jpg] [--also stack.fits ...]

``--also`` adds other stacks of the same video (e.g. the deep-sky pipeline's
``--preset planetary`` FITS) to the table and the picture.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import planetary  # noqa: E402


def _crop_like(truth: np.ndarray, stack: np.ndarray) -> Optional[np.ndarray]:
    """The part of ``truth`` that lines up with ``stack`` (planet centres matched, then a
    sub-pixel shift)."""
    pt = planetary.find_planet(truth.mean(axis=2))
    ps = planetary.find_planet(stack.mean(axis=2))
    if pt is None or ps is None:
        return None
    h, w = stack.shape[:2]
    pad = max(h, w)
    big = np.pad(truth, ((pad, pad), (pad, pad), (0, 0)))
    oy = int(round(pt[0] - ps[0])) + pad
    ox = int(round(pt[1] - ps[1])) + pad
    cut = big[oy:oy + h, ox:ox + w]
    s = planetary.refine_shift(stack.mean(axis=2), cut.mean(axis=2),
                               planetary._hann(h) if h == w else None)
    return ndimage.shift(cut, (s[0], s[1], 0), order=3, mode='nearest')


def equivalent_blur(stack: np.ndarray, truth: np.ndarray) -> Tuple[float, float]:
    """``(sigma, residual)``: the truth's Gaussian blur (px) that best explains the stack,
    each channel fitted with its own gain and offset over the inner disk, and the RMS
    residual relative to the disk's mean at that blur."""
    t = _crop_like(truth, stack)
    if t is None:
        return float('nan'), float('nan')
    p = planetary.find_planet(stack.mean(axis=2))
    yy, xx = np.ogrid[:stack.shape[0], :stack.shape[1]]
    mask = (yy - p[0]) ** 2 + (xx - p[1]) ** 2 <= (0.42 * max(p[2], p[3])) ** 2
    best = (float('nan'), float('inf'))
    for sigma in np.arange(0.0, 4.01, 0.05):
        tb = ndimage.gaussian_filter(t, (sigma, sigma, 0)) if sigma > 0 else t
        err = 0.0
        level = 0.0
        for c in range(3):
            a = np.stack([tb[:, :, c][mask], np.ones(mask.sum())], axis=1)
            y = stack[:, :, c][mask]
            coef, *_ = np.linalg.lstsq(a, y, rcond=None)
            err += float(np.mean((a @ coef - y) ** 2))
            level += float(y.mean())
        rel = np.sqrt(err / 3) / (level / 3)
        if rel < best[1]:
            best = (float(sigma), float(rel))
    return best


def _load_fits(path: str) -> np.ndarray:
    from src import fits_file as fits
    d = np.asarray(fits.getdata(path), dtype=np.float32)
    if d.ndim == 3 and d.shape[0] == 3:
        d = np.transpose(d, (1, 2, 0))
    if d.ndim == 2:
        d = np.repeat(d[:, :, None], 3, axis=2)
    # the deep-sky stack is the whole sensor: cut it to the planet
    p = planetary.find_planet(d.mean(axis=2))
    if p is not None:
        half = int(max(p[2], p[3]) * 0.8)
        cy, cx = int(round(p[0])), int(round(p[1]))
        d = d[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half]
    return np.nan_to_num(d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('ser')
    ap.add_argument('--keep', type=float, default=0.25)
    ap.add_argument('--ap-size', type=int, default=0)
    ap.add_argument('--truth', default=None)
    ap.add_argument('--out', default=None, help='side-by-side JPEG (default: beside the SER)')
    ap.add_argument('--also', nargs='*', default=[], metavar='FITS')
    ap.add_argument('--debayer-method', default='rcd')
    a = ap.parse_args(argv)

    stacks: Dict[str, np.ndarray] = {}
    for path in a.also:
        stacks[os.path.basename(path)] = _load_fits(path)
    for mode in planetary.MODES:
        res = planetary.stack_ser(a.ser, mode=mode, keep=a.keep, ap_size=a.ap_size,
                                  debayer_method=a.debayer_method)
        label = 'whole-frame' if mode == 'frame' else f'multi-point ({len(res.ap_centers)} APs)'
        print(f'{label}: {res.n_keep} of {res.n_usable} frames per pixel, {res.seconds:.1f} s')
        stacks[label] = res.stack
    truth = np.load(a.truth) if a.truth else None

    rows: List[str] = []
    ref_sharp = None
    for label, st in stacks.items():
        sh = planetary.sharpness_report(st)
        ref_sharp = ref_sharp or (sh if label == 'whole-frame' else None)
        line = f'{label:28s} sharpness {sh:.5f}'
        if truth is not None:
            sigma, resid = equivalent_blur(st, truth)
            line += f'   equivalent blur {sigma:.2f} px   residual {resid:.4f}'
        rows.append(line)
    wf = planetary.sharpness_report(stacks['whole-frame'])
    for line in rows:
        print(line)
    mp = [k for k in stacks if k.startswith('multi-point')][0]
    print(f'multi-point / whole-frame sharpness: {planetary.sharpness_report(stacks[mp]) / wf:.3f}')

    from PIL import Image
    tiles = []
    size = max(s.shape[0] for s in stacks.values())
    for st in stacks.values():
        img = planetary.render_preview(planetary.white_balance_disk(st))
        im = Image.fromarray(img)
        if im.size[0] != size:
            im = im.resize((size, int(size * im.size[1] / im.size[0])), Image.LANCZOS)
        tiles.append(im)
    w = sum(t.size[0] for t in tiles)
    h = max(t.size[1] for t in tiles)
    canvas = Image.new('RGB', (w, h))
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.size[0]
    out = a.out or os.path.splitext(a.ser)[0] + '_compare.jpg'
    canvas.save(out, quality=92)
    print(f'side by side ({", ".join(stacks)}): {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
