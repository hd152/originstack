"""Compare a run with the Celestron Origin's own stack (``FinalStackedMaster.tiff``).

Every Origin session folder holds the telescope's result: a 16-bit RGB TIFF, linear but on a
large pedestal (sky ~6000-16000 of 65535 per channel, a teal cast), bright cores clipped, the
field rotated against ours. This puts it on OriginStack's grid and flux scale and gives three
things:

* **Two honest pictures for the desktop app's Compare wipe**, published as named previews:
  - *the Origin's own stack, auto-stretched*: the TIFF with the usual automatic screen stretch
    (PixInsight's STF rule, each channel on its own), i.e. what anyone opening the file sees.
    Compared with the finished picture this is "what you get each way", processing included.
  - *the Origin's stack and OriginStack's linear stack given one identical stretch*: the same
    background removal and one black/white/midtone mapping computed on OriginStack's stack and
    applied unchanged to both, so a difference on screen is a difference in the data.
* **Numbers**: star width on the same stars, each image on its own grid
  (``shared_stars.common_star_fwhm``), and noise at the scale of a star (the matched-filter
  noise that limits what can be seen; per-pixel noise mostly reflects how much a stack smooths).
  On four sessions (README, ``tools/bench_vs_origin.py``) OriginStack's stars were 4-27%
  narrower and the star-scale noise a tie; the summary says so rather than claiming less noise.
* ``<stem>_vs_origin.jpg`` (left half the Origin's picture, right half OriginStack's finished
  one, labelled) and ``<stem>_vs_origin.json``.

Fail-soft: no TIFF, no ``tifffile``, or no star match -> a note and nothing else. Never touches
the stack.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils import safe_print

_log = logging.getLogger("originstack")

try:
    import tifffile as _tifffile
except ImportError:                    # optional: TIFF input; the packaged apps include it
    _tifffile = None

try:
    from scipy import ndimage as _ndi
except ImportError:
    _ndi = None

ORIGIN_TIFF_NAMES = ('finalstackedmaster.tiff', 'finalstackedmaster.tif')
CLIP = 65000                            # Origin TIFF values at or above this are clipped
LINEAR_RANGE = (300.0, 15000.0)         # counts above sky where its response is linear
MAX_WIDTH_STARS = 150                   # shared stars fitted for the width figure
_EDGE = 200                             # border left out of the noise figures (px)
STF_SHADOWS = -2.8                      # automatic screen stretch: shadows at median - 2.8 sigma
STF_TARGET = 0.25                       # ... and the median mapped to 25% grey
SLUG_OWN = 'origin-own'
SLUG_SAME_ORIGIN = 'origin-same'
SLUG_SAME_OURS = 'stack-same'


# ── finding and reading the Origin's stack ─────────────────────────────

def find_origin_stack(directory: Optional[str]) -> Optional[str]:
    """Path of the Origin's ``FinalStackedMaster.tiff`` directly in ``directory``, or None."""
    if not directory or not os.path.isdir(directory):
        return None
    try:
        for name in os.listdir(directory):
            if name.lower() in ORIGIN_TIFF_NAMES:
                return os.path.join(directory, name)
    except OSError:
        return None
    return None


def load_origin_stack(path: str) -> Optional[np.ndarray]:
    """The TIFF as a (3, H, W) float64 array in its own counts, or None when it cannot be read
    at full depth (no ``tifffile``: Pillow reduces 16-bit RGB to 8 bits) or is not RGB."""
    if _tifffile is None:
        return None
    try:
        a = _tifffile.imread(path)
    except Exception as exc:
        _log.debug("origin compare: cannot read %s: %s", path, exc)
        return None
    if a.ndim != 3 or a.shape[-1] != 3:
        return None
    return np.moveaxis(a.astype(np.float64), -1, 0)


# ── registration and flux scale ─────────────────────────────────────────

def _stars(cube: np.ndarray):
    from src.star_detect import detect_stars_matched_filter as detect
    lum = np.nan_to_num(cube.mean(0))
    s = detect(lum - np.median(lum))
    return s[np.argsort(-s["flux"])]


def register(os_cube: np.ndarray, org: np.ndarray
             ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(the Origin image the right way up, the same resampled onto OriginStack's grid with NaN
    outside), or None when the star patterns do not match. A rigid match with unknown rotation
    (the Origin stacks in its own field orientation); tried mirrored too, since FITS and TIFF
    readers differ on which row comes first. Bilinear, for the pictures and the gain fit only:
    widths and noise are measured on each image's own grid."""
    from src.blind_match import match_rigid_unknown_rotation
    ref = _stars(os_cube)
    m = match_rigid_unknown_rotation(ref, _stars(org), max_stars=60, pixel_tol=2.0)
    if m is None:
        org = org[:, ::-1].copy()
        m = match_rigid_unknown_rotation(ref, _stars(org), max_stars=60, pixel_tol=2.0)
    if m is None:
        return None
    p = m.params
    matrix = np.array([[p[1, 1], p[1, 0]], [p[0, 1], p[0, 0]]])
    offset = [p[1, 2], p[0, 2]]
    on = np.stack([_ndi.affine_transform(org[c], matrix, offset=offset,
                                         output_shape=os_cube.shape[1:], order=1,
                                         mode="constant", cval=np.nan) for c in range(3)])
    return org, on


def channel_gains(os_cube: np.ndarray, org_on: np.ndarray) -> List[Tuple[float, float, float, float]]:
    """Per channel: (gain, how far the faint and the bright stars' gains differ from it, Origin
    sky, OriginStack sky). ``gain`` turns Origin counts above its sky into OriginStack counts
    above its sky.

    It is the median ratio of total star flux in a wide aperture (r = 10 px: over 98% of a star
    up to 8 px FWHM) on the same isolated, unclipped stars, so it does not depend on how sharp
    either stack is. Comparing smoothed pixel brightness instead (as ``tools/bench_vs_origin.py``
    did until 2026-12) is biased by the width difference itself: on a synthetic pair with
    1.3 vs 1.7 px stars (``tests/test_origin_compare.py``) it read 0.55 / 1.00 / 1.53 for a true
    0.50 / 0.83 / 1.25, i.e. 10-23% high, which inflates the softer stack's noise in OriginStack's
    units and flatters OriginStack."""
    from src.photometry_core import aperture_photometry_batch
    s = _stars(os_cube)
    xs, ys = np.asarray(s["xcentroid"], float), np.asarray(s["ycentroid"], float)
    h, w = os_cube.shape[1:]
    keep = (xs > 30) & (xs < w - 30) & (ys > 30) & (ys < h - 30)
    xs, ys = xs[keep][:600], ys[keep][:600]
    if xs.size:                                     # isolated: no other detection within 20 px
        d2 = (xs[:, None] - xs[None]) ** 2 + (ys[:, None] - ys[None]) ** 2
        np.fill_diagonal(d2, np.inf)
        iso = d2.min(1) > 20 ** 2
        xs, ys = xs[iso], ys[iso]
    ours = np.moveaxis(os_cube, 0, -1)
    theirs = np.moveaxis(org_on, 0, -1)
    skies = [(float(np.nanmedian(org_on[c])), float(np.nanmedian(os_cube[c]))) for c in range(3)]
    if xs.size < 8:
        return [(float("nan"), float("nan"), sa, sb) for sa, sb in skies]
    fb, _, nb, _, area = aperture_photometry_batch(ours, xs, ys, 10.0, 16.0, 24.0)
    fa, _, na, pa, _ = aperture_photometry_batch(np.nan_to_num(theirs, nan=-1e9), xs, ys,
                                                 10.0, 16.0, 24.0)
    out = []
    for c in range(3):
        sa, sb = skies[c]
        snr_a = fa[:, c] / (na[:, c] * np.sqrt(area))
        snr_b = fb[:, c] / (nb[:, c] * np.sqrt(area))
        ok = (np.isfinite(fa[:, c]) & np.isfinite(fb[:, c]) & (fa[:, c] > 0) & (fb[:, c] > 0)
              & (pa[:, c] < CLIP) & (pa[:, c] > -1e8) & (snr_a > 20) & (snr_b > 20))
        if ok.sum() < 8:
            out.append((float("nan"), float("nan"), sa, sb))
            continue
        r = fb[ok, c] / fa[ok, c]
        g = float(np.median(r))
        f = fa[ok, c]
        faint, bright = r[f <= np.median(f)], r[f > np.median(f)]
        spread = max(abs(float(np.median(faint)) / g - 1), abs(float(np.median(bright)) / g - 1))
        out.append((g, spread, sa, sb))
    return out


def to_os_units(org: np.ndarray, gains) -> np.ndarray:
    """The Origin image in OriginStack's flux units: gain * (x - its sky) + OriginStack's sky."""
    return np.stack([g * (org[c] - sa) + sb for c, (g, _, sa, sb) in enumerate(gains)])


# ── measurements ────────────────────────────────────────────────────────

def lag4_noise(x: np.ndarray) -> float:
    d = x[:, 4:] - x[:, :-4]
    return 1.4826 * float(np.nanmedian(np.abs(d - np.nanmedian(d)))) / np.sqrt(2)


def star_scale_noise(cube: np.ndarray, fwhm: float) -> List[float]:
    """Per channel: noise at the scale of a star -- a wide high-pass, then a Gaussian of the
    stars' FWHM (a matched filter), robust sigma over the central field. This limits how faint
    a star can be seen; per-pixel noise on oversampled stars mostly says how much a stack
    smooths."""
    from src.background import _gaussian_blur  # native, scipy's result to double rounding
    sigma = fwhm / 2.3548
    sl = (slice(_EDGE, -_EDGE), slice(_EDGE, -_EDGE))
    out = []
    for c in range(3):
        x = np.nan_to_num(cube[c])
        hp = _gaussian_blur(x, sigma) - _gaussian_blur(x, 10 * sigma)
        v = hp[sl]
        out.append(1.4826 * float(np.median(np.abs(v - np.median(v)))))
    return out


def measure(os_cube: np.ndarray, org: np.ndarray, gains) -> Dict[str, Any]:
    """Star width on the same stars (luminance) and star-scale noise, OriginStack vs the Origin
    (in OriginStack's units, own grid; its clipped stars left out of the width fits)."""
    from src.shared_stars import common_star_fwhm
    other = to_os_units(org, gains)
    clipped = (org >= CLIP).any(0)
    width = common_star_fwhm(os_cube, other, max_stars=MAX_WIDTH_STARS, exclude_b=clipped)
    fwhm = width["a"] if width else 4.0
    s_os, s_o = star_scale_noise(os_cube, fwhm), star_scale_noise(other, fwhm)
    noise = [a / b if b > 0 else float("nan") for a, b in zip(s_os, s_o)]
    return {'width': width, 'star_noise_ratio': noise}


# ── pictures ────────────────────────────────────────────────────────────

def _mtf(m: float, x):
    """PixInsight's midtones transfer function: 0 -> 0, m -> 0.5, 1 -> 1."""
    return (m - 1) * x / ((2 * m - 1) * x - m)


def _stf_points(v: np.ndarray, white: float) -> Tuple[float, float]:
    """(shadows, midtone balance) of the automatic screen stretch for sample ``v``."""
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    lo = med + STF_SHADOWS * mad
    x_med = (med - lo) / max(white - lo, 1e-12)
    return lo, float(_mtf(STF_TARGET, np.clip(x_med, 1e-6, 1 - 1e-6)))


def _apply_stf(ch: np.ndarray, lo: float, white: float, m: float) -> np.ndarray:
    x = np.clip((ch - lo) / max(white - lo, 1e-12), 0, 1)
    return _mtf(m, x)


def _to_u8(chw: np.ndarray) -> np.ndarray:
    """(C, H, W) in [0, 1] -> (H, W, C) uint8: the same operations as
    ``(clip(nan_to_num(x), 0, 1) * 255 + 0.5).astype(uint8)``, done in place on one copy
    (the chained form made four full-size float64 temporaries: 0.5 s per picture at 6 MP)."""
    x = np.ascontiguousarray(np.moveaxis(chw, 0, -1), dtype=np.float64)
    if x is chw or np.shares_memory(x, chw):
        x = x.copy()
    np.nan_to_num(x, copy=False)
    np.clip(x, 0, 1, out=x)
    x *= 255
    x += 0.5
    return x.astype(np.uint8)


def render_auto_stretch(cube: np.ndarray, valid: np.ndarray, white: float = 65535.0) -> np.ndarray:
    """(H, W, 3) uint8: the automatic screen stretch, each channel on its own (unlinked, as
    PixInsight's default auto-stretch), over the pixels in ``valid``; black outside."""
    out = []
    for ch in cube:
        lo, m = _stf_points(ch[valid], white)
        out.append(np.where(valid, _apply_stf(ch, lo, white, m), 0.0))
    return _to_u8(np.stack(out))


def _background(x: np.ndarray, valid: np.ndarray, cell: int = 128) -> np.ndarray:
    """Smooth background of one channel: 3x3-median-filtered block medians, bilinear."""
    h, w = x.shape
    hb, wb = max(1, h // cell), max(1, w // cell)
    y = np.where(valid, x, np.nan)[:hb * cell, :wb * cell].reshape(hb, cell, wb, cell)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            m = np.nanmedian(y, axis=(1, 3))
    fill = np.nanmedian(m) if np.isfinite(m).any() else 0.0
    m = _ndi.median_filter(np.where(np.isfinite(m), m, fill), 3)
    return _ndi.zoom(m, (h / hb, w / wb), order=1)[:h, :w]


def render_same_stretch(os_cube: np.ndarray, other_on: np.ndarray, valid: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """(OriginStack's, the Origin's) linear stacks as (H, W, 3) uint8 given one identical
    treatment: each channel's smooth background removed the same way, then one linked
    automatic stretch whose points come from OriginStack's stack, applied unchanged to both.
    ``other_on``: the Origin's stack in OriginStack's units on its grid."""
    a = np.stack([os_cube[c] - _background(os_cube[c], valid) for c in range(3)])
    b = np.stack([other_on[c] - _background(other_on[c], valid) for c in range(3)])
    lum = a.mean(0)
    core = lum[_EDGE:-_EDGE, _EDGE:-_EDGE] if min(lum.shape) > 4 * _EDGE else lum
    white = float(np.percentile(lum[valid], 99.95))
    lo, m = _stf_points(core[np.isfinite(core)], white)
    ours = _to_u8(np.where(valid, _apply_stf(a, lo, white, m), 0.0))
    theirs = _to_u8(np.where(valid, _apply_stf(np.nan_to_num(b), lo, white, m), 0.0))
    return ours, theirs


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                   # Pillow < 10.1: fixed-size bitmap font
        return ImageFont.load_default()


def target_centre(lum: np.ndarray) -> Tuple[int, int]:
    """(y, x) of the brightest extended light -- the target, which the Origin centres: stars
    clipped at the 99.5th percentile and blurred away (sigma 30 px), searched over the central
    80% of the frame; the frame centre when nothing extended stands out."""
    h, w = lum.shape
    x = np.nan_to_num(lum, nan=float(np.nanmedian(lum)))
    x = np.minimum(x, np.percentile(x, 99.5))
    from src.background import _gaussian_blur
    s = _gaussian_blur(np.ascontiguousarray(x, dtype=np.float64), 30)
    my, mx = int(h * 0.1), int(w * 0.1)
    core = s[my:h - my, mx:w - mx]
    rest = s[np.isfinite(s)]
    med, mad = float(np.median(rest)), 1.4826 * float(np.median(np.abs(rest - np.median(rest))))
    iy, ix = np.unravel_index(int(np.argmax(core)), core.shape)
    if mad > 0 and core[iy, ix] - med < 5 * mad:
        return h // 2, w // 2
    return int(iy + my), int(ix + mx)


def side_by_side(left: np.ndarray, right: np.ndarray, centre: Tuple[int, int],
                 left_label: str, right_label: str, size: int = 1000) -> np.ndarray:
    """The same square around ``centre`` cut from ``left`` and ``right`` (same shape, 1:1),
    side by side with a gap and a label on each."""
    from PIL import Image, ImageDraw
    h, w = left.shape[:2]
    s = int(min(size, h, w // 2))
    y0 = int(np.clip(centre[0] - s // 2, 0, h - s))
    x0 = int(np.clip(centre[1] - s // 2, 0, w - s))
    gap = max(4, s // 150)
    out = np.full((s, 2 * s + gap, 3), 230, np.uint8)
    out[:, :s] = left[y0:y0 + s, x0:x0 + s]
    out[:, s + gap:] = right[y0:y0 + s, x0:x0 + s]
    im = Image.fromarray(out)
    d = ImageDraw.Draw(im)
    f = _font(max(14, s // 36))
    pad = max(8, s // 100)
    for text, x in ((left_label, pad), (right_label, s + gap + pad)):
        box = d.textbbox((x, pad), text, font=f)
        d.rectangle((box[0] - pad // 2, box[1] - pad // 2, box[2] + pad // 2, box[3] + pad // 2),
                    fill=(0, 0, 0))
        d.text((x, pad), text, font=f, fill=(235, 235, 235))
    return np.asarray(im)


# ── report ──────────────────────────────────────────────────────────────

def _pct(r: float) -> str:
    return f"{abs(1 - r) * 100:.0f}%"


def format_summary(res: Dict[str, Any]) -> str:
    """Plain-language lines for the log."""
    lines = []
    fr = res.get('frames') or {}
    if fr.get('originstack') and fr.get('origin'):
        lines.append(f"    frames: OriginStack {fr['originstack']}, the Origin {fr['origin']}")
    w = res.get('width')
    if w:
        r = w['ratio_a_over_b']
        how = ("sharper" if r < 0.97 else "wider" if r > 1.03 else "about as sharp")
        amount = "" if how == "about as sharp" else f" ({_pct(r)} {how})"
        lines.append(f"    star width on the same {w['n']} stars: OriginStack {w['a']:.2f} px, "
                     f"the Origin {w['b']:.2f} px{amount}")
    else:
        lines.append("    star width: too few shared stars to compare")
    n = res.get('star_noise_ratio') or []
    if n and all(np.isfinite(n)):
        mean = float(np.mean(n))
        verdict = ("lower" if mean < 0.9 else "higher" if mean > 1.1 else "about the same")
        lines.append(f"    noise at star scale, OriginStack / Origin: R {n[0]:.2f}  G {n[1]:.2f}  "
                     f"B {n[2]:.2f} ({verdict}; each rests on a fitted gain, read it as +-5-10%)")
    return "\n".join(lines)


def caption_for(res: Dict[str, Any]) -> str:
    w = res.get('width')
    if not w:
        return "The Origin's own stack"
    r = w['ratio_a_over_b']
    if r < 0.97:
        return f"The Origin's own stack (OriginStack's stars {_pct(r)} sharper)"
    return "The Origin's own stack"


def run_origin_compare(linear_hwc: np.ndarray, finished_path: Optional[str], args,
                       output_path: str, directory: Optional[str],
                       n_frames: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Compare ``linear_hwc`` (the run's linear stack, H x W x 3) with the Origin's own stack in
    ``directory``; ``finished_path``: the run's finished preview JPEG (same grid), for the split
    picture. Publishes the Compare pictures in the desktop app and writes the side files.
    Returns the result dict, or None when there is nothing to compare."""
    path = find_origin_stack(directory)
    if path is None:
        return None
    if _ndi is None:
        return None
    if _tifffile is None:
        safe_print("  Compare with the Origin: tifffile is not installed, so its 16-bit stack "
                   "cannot be read (pip install tifffile)")
        return None
    org = load_origin_stack(path)
    if org is None:
        safe_print("  Compare with the Origin: could not read FinalStackedMaster.tiff as RGB")
        return None
    os_cube = np.moveaxis(np.asarray(linear_hwc, dtype=np.float64), -1, 0)
    reg = register(os_cube, org)
    if reg is None:
        safe_print("  Compare with the Origin: its stars do not match this stack's "
                   "(a different target or session?)")
        return None
    org, on = reg
    valid = np.isfinite(on).all(0)
    if valid.mean() < 0.25:
        safe_print("  Compare with the Origin: the two stacks overlap too little")
        return None
    gains = channel_gains(os_cube, on)
    if not all(np.isfinite(g[0]) and g[0] > 0 for g in gains):
        safe_print("  Compare with the Origin: no common brightness scale (too few unclipped "
                   "stars)")
        return None

    res: Dict[str, Any] = measure(os_cube, org, gains)
    res['origin_file'] = os.path.basename(path)
    res['gains'] = [{'gain': g, 'nonlinearity': nl} for g, nl, _, _ in gains]
    res['overlap'] = float(valid.mean())
    origin_depth = None
    si = getattr(args, '_session_info', None)
    if si is not None and getattr(si, 'stacked_depth', None):
        origin_depth = int(si.stacked_depth)
    res['frames'] = {'originstack': n_frames, 'origin': origin_depth}

    own = render_auto_stretch(on, valid)
    on_os = to_os_units(on, gains)
    ours_same, theirs_same = render_same_stretch(os_cube, on_os, valid)

    stem = os.path.splitext(output_path)[0]
    finished = None
    if finished_path and os.path.isfile(finished_path):
        try:
            from PIL import Image
            finished = np.asarray(Image.open(finished_path).convert('RGB'))
            if finished.shape[:2] != own.shape[:2]:
                finished = None
        except Exception as exc:
            _log.debug("origin compare: finished picture unreadable: %s", exc)
            finished = None
    try:
        from PIL import Image

        from src.io_fits import JPEG_SAVE_KW
        centre = target_centre(np.where(valid, os_cube.mean(0), np.nan))
        res['centre_yx'] = list(centre)
        if finished is not None:
            pic = side_by_side(own, finished, centre,
                               "Celestron Origin (its own stack, auto-stretched)", "OriginStack")
        else:
            pic = side_by_side(theirs_same, ours_same, centre, "Celestron Origin (same stretch)",
                               "OriginStack (same stretch)")
        Image.fromarray(pic).save(stem + '_vs_origin.jpg', quality=92, **JPEG_SAVE_KW)
        res['picture'] = os.path.basename(stem + '_vs_origin.jpg')
    except Exception as exc:
        _log.debug("origin compare: picture not written: %s", exc)
    try:
        with open(stem + '_vs_origin.json', 'w', encoding='utf-8') as fh:
            json.dump(res, fh, indent=1, default=float)
    except OSError as exc:
        _log.debug("origin compare: json not written: %s", exc)

    try:
        from src.ui_events import get_ui_events
        ui = get_ui_events()
        if ui.active:
            big = max(own.shape[:2])
            ui.publish_image(own, SLUG_OWN, caption_for(res) + ", auto-stretched", max_dim=big)
            ui.publish_image(theirs_same, SLUG_SAME_ORIGIN,
                             "The Origin's stack, same stretch as OriginStack's", max_dim=big)
            ui.publish_image(ours_same, SLUG_SAME_OURS,
                             "OriginStack's stack, same stretch as the Origin's", max_dim=big)
    except Exception as exc:
        _log.debug("origin compare: not published: %s", exc)

    safe_print(format_summary(res))
    return res
