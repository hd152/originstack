"""Real-detail check (``--detail-check``): which detail in the finished picture the data supports.

The question an observer asks of a denoised, deconvolved, contrast-enhanced picture is *is that
wisp real, or did the processing make it?* This answers it by reproducibility rather than by a
noise model:

  1. Phase 3 also stacks the even- and the odd-numbered frames on their own (two half-stacks: the
     same sky, independent noise; ``noise_validation.half_means``).
  2. Each half goes through the **same Phase 4 chain** as the real stack (quietly: no side files,
     no network, no previews), so every denoiser, the NN deconvolution, star reduction and local
     contrast treat each half as they treated the full stack.
  3. Detail is compared scale by scale (difference-of-Gaussians bands of 1-2, 2-4 and 4-8 px):
     where the finished picture shows structure, the two processed halves either show the same
     structure (local correlation near 1: the data in both halves led the chain to it) or they
     disagree (near 0: the chain made it out of that half's noise).

What it does **not** catch, stated plainly: anything the chain does the same way to any input --
ringing around a star, a halo the deconvolution leaves, a texture a network always adds -- is
"reproducible" here, because it is. The check is for detail that depends on the noise, which is
what a denoiser or a learned deconvolution invents. Each half holds half the frames, so it is a
conservative test: detail at the edge of detectability in the full stack can fail to reproduce
in the halves and is then reported as unconfirmed, not as false.

Never alters the stack or the picture. Costs two extra Phase 4 passes.
"""
from __future__ import annotations

import io
import logging
import os
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.utils import safe_print, write_fits

try:
    from scipy import ndimage
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    ndimage = None
    _HAS_SCIPY = False

_log = logging.getLogger("originstack")

# (lo, hi) Gaussian sigmas in px of the bands compared, finest first, with display names.
BANDS: Tuple[Tuple[float, float, str], ...] = (
    (0.0, 1.5, "fine (1-2 px)"),
    (1.5, 3.0, "small (2-4 px)"),
    (3.0, 6.0, "medium (4-8 px)"),
)
# Detail is "claimed" where the finished picture's band power is this many times the typical
# irreproducible power (the processed halves' disagreement over the frame): 4x power is 2x
# amplitude, i.e. clearly more than the picture's own noise would show.
CLAIM_POWER_RATIO = 4.0
SUPPORTED = 0.5        # local correlation of the processed halves at or above: reproduced
UNSUPPORTED = 0.2      # below: not reproduced
# Pixels this far inside the halves' footprint are assessed (the half-stack replaces the core and
# the processed images differ in a band along the seam).
EDGE_MARGIN = 24
# Overlay colours (colour-blind safe: blue / orange), alpha
_BLUE = np.array([60, 140, 255], np.float32)
_ORANGE = np.array([255, 140, 20], np.float32)
_EDGE_ALPHA = 230      # outline of an area
_FILL_ALPHA = 45       # faint fill inside it, so the picture stays readable
_MIN_AREA_PX = 60      # real-picture pixels: smaller specks are not drawn


def _lum(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        from src.debayer import luminance
        return np.asarray(luminance(a.astype(np.float32)), dtype=np.float64)
    return a


def _band(x: np.ndarray, s_lo: float, s_hi: float) -> np.ndarray:
    lo = ndimage.gaussian_filter(x, s_lo) if s_lo > 0 else x
    return lo - ndimage.gaussian_filter(x, s_hi)


def _box(x: np.ndarray, w: int) -> np.ndarray:
    return ndimage.uniform_filter(x, size=w, mode='nearest')


# ---------------------------------------------------------------------------
# Halves -> Phase 4 inputs
# ---------------------------------------------------------------------------

def _gain_offset(src: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    """``src * g + o ~ ref`` from a robust straight-line fit on 4x4-binned pixels.

    The half-stacks are plain means; the real stack is a proper coadd (or a rejection combine)
    that is then colour calibrated, so the two differ by a per-channel gain and offset. Binned
    so the halves' extra noise does not flatten the slope (regression dilution)."""
    s = np.asarray(src, np.float64)
    r = np.asarray(ref, np.float64)
    h, w = (s.shape[0] // 4) * 4, (s.shape[1] // 4) * 4
    if h < 8 or w < 8:
        return 1.0, 0.0
    sb = s[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3)).ravel()
    rb = r[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3)).ravel()
    ok = np.isfinite(sb) & np.isfinite(rb)
    sb, rb = sb[ok], rb[ok]
    if sb.size < 16:
        return 1.0, 0.0
    # percentiles carry the slope: robust against stars clipped differently by the combines
    qs = np.percentile(sb, [5, 50, 99])
    qr = np.percentile(rb, [5, 50, 99])
    if qs[2] - qs[0] <= 0:
        return 1.0, float(np.median(rb) - np.median(sb))
    g = (qr[2] - qr[0]) / (qs[2] - qs[0])
    o = qr[1] - g * qs[1]
    return float(g), float(o)


def half_inputs(stacked: np.ndarray, half_a: np.ndarray, half_b: np.ndarray,
                core: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two Phase 4 inputs shaped like ``stacked``, the core replaced by each matched half.

    ``core`` is the (row, column) of the halves' top-left corner in ``stacked`` (non-zero with
    ``--full-field``, which extends the stack past the common crop the halves cover). Outside the
    core both inputs keep the real stack, so the global steps (background, sky, colour) see the
    same picture; the returned boolean mask marks where the halves differ and are assessed."""
    H, W = stacked.shape[:2]
    hh, hw = half_a.shape[:2]
    r0, c0 = int(core[0]), int(core[1])
    if r0 < 0 or c0 < 0 or r0 + hh > H or c0 + hw > W:
        raise ValueError(f"half-stacks {half_a.shape} do not fit the stack {stacked.shape} at {core}")
    sl = (slice(r0, r0 + hh), slice(c0, c0 + hw))
    outs = []
    for half in (half_a, half_b):
        inp = np.array(stacked, dtype=np.float32, copy=True)
        region = np.empty_like(half, dtype=np.float32)
        for c in range(stacked.shape[2]):
            g, o = _gain_offset(half[..., c], stacked[sl][..., c])
            region[..., c] = (half[..., c].astype(np.float64) * g + o).astype(np.float32)
        inp[sl] = region
        outs.append(inp)
    mask = np.zeros((H, W), bool)
    m = EDGE_MARGIN
    if hh > 2 * m and hw > 2 * m:
        mask[r0 + m:r0 + hh - m, c0 + m:c0 + hw - m] = True
    return outs[0], outs[1], mask


def process_halves(inputs: Sequence[np.ndarray], args, final, stats, postprocess_fn
                   ) -> List[np.ndarray]:
    """Run Phase 4 on each half input with the side-effect-free ``args`` the Monte Carlo
    uncertainty uses (``uncertainty._quiet_args``), its log swallowed and its live previews
    muted (they would show a half-stack in the desktop window)."""
    from src.ui_events import get_ui_events
    from src.uncertainty import _quiet_args
    quiet = _quiet_args(args)
    ui = get_ui_events()
    out = []
    for k, inp in enumerate(inputs):
        if ui.active:
            ui.progress("Real-detail check", k, len(inputs))
        with ui.muted_previews(), redirect_stdout(io.StringIO()):
            res = postprocess_fn(np.array(inp, dtype=np.float32, copy=True), quiet, final, stats)
        res = np.asarray(res, dtype=np.float32)
        if res.shape[:2] != inp.shape[:2]:
            raise ValueError(f"post-processing changed the image shape {inp.shape} -> {res.shape}")
        out.append(res)
    if ui.active:
        ui.progress("Real-detail check", len(inputs), len(inputs))
    return out


# ---------------------------------------------------------------------------
# The assessment
# ---------------------------------------------------------------------------

def _noise_floors(linear: np.ndarray, lin_a: np.ndarray, lin_b: np.ndarray, final: np.ndarray,
                  valid: np.ndarray, bands) -> List[float]:
    """Per band, the band power the full stack's own noise has in the finished picture's units.

    ``(lin_a - lin_b) / 2`` is pure noise with the full stack's variance (each half has twice
    it), so its band power is what noise looks like *before* processing. The finished picture's
    scale against the linear stack comes from the coarsest band (real structure, which no step
    makes up); Phase 4 keeps ADU, so this is ~1 unless a step rescales."""
    f, lin = _lum(final), _lum(linear)
    d = 0.5 * (_lum(lin_a) - _lum(lin_b))
    s_lo, s_hi = bands[-1][0], bands[-1][1]
    pf = float(np.mean(_band(f, s_lo, s_hi)[valid] ** 2))
    pl = float(np.mean(_band(lin, s_lo, s_hi)[valid] ** 2))
    g2 = pf / pl if pl > 0 and pf > 0 else 1.0
    out = []
    for lo, hi, _name in bands:
        w = max(9, int(round(4 * hi)) | 1)
        out.append(float(np.median(_box(_band(d, lo, hi) ** 2, w)[valid])) * g2)
    return out


def assess(final: np.ndarray, proc_a: np.ndarray, proc_b: np.ndarray,
           mask: Optional[np.ndarray] = None,
           bands: Sequence[Tuple[float, float, str]] = BANDS,
           linear: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None) -> Dict[str, Any]:
    """Compare the finished picture's detail with the two processed halves, band by band.

    Detail is *claimed* where the finished picture's band power exceeds ``CLAIM_POWER_RATIO``
    times the noise floor: with ``linear`` = (linear stack, linear half A, linear half B), the
    unprocessed stack's own noise (so noise a step amplified counts as claimed detail, and is then
    found not reproduced); without, the processed halves' typical disagreement over the frame
    (which a chain inventing detail everywhere raises along with it).

    Returns ``support`` (H, W) in [0, 1] (NaN where no detail is claimed or outside ``mask``),
    ``claimed`` (H, W) bool, and ``bands``: per band the fraction of the picture's claimed detail
    power that the halves reproduce, and of the claimed area that is reproduced / not."""
    if not _HAS_SCIPY:
        raise RuntimeError("scipy is required")
    f, a, b = _lum(final), _lum(proc_a), _lum(proc_b)
    H, W = f.shape
    valid = np.ones((H, W), bool) if mask is None else np.asarray(mask, bool)
    if valid.sum() < 1000:
        raise ValueError("too few pixels to assess")
    floors = (_noise_floors(linear[0], linear[1], linear[2], final, valid, bands)
              if linear is not None else None)
    num = np.zeros((H, W))
    den = np.zeros((H, W))
    claimed_any = np.zeros((H, W), bool)
    per_band = []
    for k, (s_lo, s_hi, name) in enumerate(bands):
        w = max(9, int(round(4 * s_hi)) | 1)
        F, A, B = _band(f, s_lo, s_hi), _band(a, s_lo, s_hi), _band(b, s_lo, s_hi)
        c2 = _box(F * F, w)
        if floors is not None and floors[k] > 0:
            floor = floors[k]
        else:
            n2 = _box(0.25 * (A - B) ** 2, w)      # irreproducible power of the halves' mean
            floor = float(np.median(n2[valid]))
            if not np.isfinite(floor) or floor <= 0:
                floor = float(np.mean(n2[valid])) or 1e-30
        claimed = valid & (c2 > CLAIM_POWER_RATIO * floor)
        aa, bb, ab = _box(A * A, w), _box(B * B, w), _box(A * B, w)
        corr = np.clip(ab / np.sqrt(np.maximum(aa * bb, 1e-300)), 0.0, 1.0)
        wgt = np.where(claimed, c2, 0.0)
        num += wgt * corr
        den += wgt
        claimed_any |= claimed
        tot = float(wgt.sum())
        n_cl = int(claimed.sum())
        per_band.append({
            'band': name,
            'claimed_fraction': n_cl / float(valid.sum()),
            'reproduced_power': float((wgt * corr).sum() / tot) if tot > 0 else None,
            'reproduced_area': float((claimed & (corr >= SUPPORTED)).sum() / n_cl) if n_cl else None,
            'unreproduced_area': float((claimed & (corr < UNSUPPORTED)).sum() / n_cl) if n_cl else None,
        })
    support = np.full((H, W), np.nan, np.float32)
    support[claimed_any] = (num[claimed_any] / np.maximum(den[claimed_any], 1e-300)).astype(np.float32)
    overall_den = float(den[claimed_any].sum())
    return {
        'support': support,
        'claimed': claimed_any,
        'mask': valid,
        'bands': per_band,
        'reproduced_power': float(num[claimed_any].sum() / overall_den) if overall_den > 0 else None,
        'regions': unsupported_regions(support),
    }


def unsupported_regions(support: np.ndarray, min_area: int = 40, max_regions: int = 10
                        ) -> List[Dict[str, Any]]:
    """The largest connected areas of unreproduced claimed detail, biggest first: where to look."""
    bad = np.nan_to_num(support, nan=1.0) < UNSUPPORTED
    if not bad.any():
        return []
    bad = ndimage.binary_closing(bad, iterations=2)
    lab, n = ndimage.label(bad)
    if n == 0:
        return []
    areas = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    order = np.argsort(areas)[::-1]
    out = []
    for i in order[:max_regions]:
        if areas[i] < min_area:
            break
        ys, xs = np.nonzero(lab == i + 1)
        out.append({'x': float(xs.mean()), 'y': float(ys.mean()), 'area_px': int(areas[i]),
                    'box': [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    return out


def _soft_region(mask: np.ndarray, scale: float) -> np.ndarray:
    """``mask`` (map pixels standing for ``scale`` real pixels each) as rounded shapes: the
    support map is measured over box windows, so its regions come out as squares; smoothing
    ~6 real px and dropping specks under ~60 real px leaves the areas themselves."""
    if not mask.any():
        return mask
    sig = max(1.0, 6.0 / scale)
    soft = ndimage.gaussian_filter(mask.astype(np.float32), sig) > 0.5
    lab, n = ndimage.label(soft)
    if n:
        area = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        keep = np.concatenate([[False], area * scale * scale >= _MIN_AREA_PX])
        soft = keep[lab]
    return soft


def overlay_rgba(support: np.ndarray, confirmed: bool = False, scale: float = 1.0) -> np.ndarray:
    """The map as a transparent layer: (h, w, 4) uint8. Detail the halves do not reproduce is
    outlined in orange over a faint fill; with ``confirmed``, reproduced detail is outlined in
    blue too. Everything else is clear. ``scale``: real-picture pixels per map pixel."""
    s = np.asarray(support, np.float32)
    out = np.zeros(s.shape + (4,), np.uint8)
    width = max(2, int(round(max(s.shape) / 700.0)))          # ~1.5 screen px at fit
    layers = [(np.isfinite(s) & (s < UNSUPPORTED), _ORANGE)]
    if confirmed:
        layers.insert(0, (np.nan_to_num(s, nan=0.0) >= SUPPORTED, _BLUE))
    for raw, col in layers:
        region = _soft_region(raw, scale)
        if not region.any():
            continue
        edge = region & ~ndimage.binary_erosion(region, iterations=width)
        c = col.astype(np.uint8)
        out[region] = (*c, _FILL_ALPHA)
        out[edge] = (*c, _EDGE_ALPHA)
    return out


def overlay(preview_uint8: np.ndarray, support: np.ndarray, confirmed: bool = False) -> np.ndarray:
    """``overlay_rgba`` composited onto the picture (for ``<stem>_detail_check.jpg``)."""
    img = np.asarray(preview_uint8, np.float32)[..., :3].copy()
    s = np.asarray(support, np.float32)
    scale = s.shape[1] / img.shape[1]
    if img.shape[:2] != s.shape:
        zy, zx = img.shape[0] / s.shape[0], img.shape[1] / s.shape[1]
        s = ndimage.zoom(np.nan_to_num(s, nan=-1.0), (zy, zx), order=0)[:img.shape[0], :img.shape[1]]
        s = np.where(s < 0, np.nan, s)
    rgba = overlay_rgba(s, confirmed=confirmed, scale=scale).astype(np.float32)
    a = rgba[..., 3:4] / 255.0
    return np.clip(img * (1 - a) + rgba[..., :3] * a, 0, 255).astype(np.uint8)


def caption_for(res: Dict[str, Any]) -> str:
    """One line for the viewer: the reproduced share of the area showing detail, per band."""
    parts = []
    for b in res['bands']:
        if b['reproduced_area'] is not None:
            parts.append(f"{b['band'].split(' ')[0]} {100 * b['reproduced_area']:.0f}%")
    return "Confirmed by both halves: " + (", ".join(parts) if parts else "no detail above the noise")


def format_summary(res: Dict[str, Any]) -> str:
    lines = ["  Real-detail check (Phase 4 re-run on the odd and even half-stacks):"]
    for b in res['bands']:
        if b['reproduced_power'] is None:
            lines.append(f"    {b['band']:<16} no detail above the noise")
            continue
        # by area, not power: bright star cores (always reproduced) dominate a band's power
        lines.append(f"    {b['band']:<16} detail over {100 * b['claimed_fraction']:5.1f}% of the area: "
                     f"{100 * (b['reproduced_area'] or 0):5.1f}% reproduced in both halves, "
                     f"{100 * (b['unreproduced_area'] or 0):5.1f}% not")
    regs = res['regions']
    if regs:
        lines.append("    largest areas of unreproduced detail (x, y, px): "
                     + "; ".join(f"({r['x']:.0f}, {r['y']:.0f}) {r['area_px']}" for r in regs[:5]))
    lines.append("    Detail the chain makes the same way from any data (ringing, halos) counts as "
                 "reproduced; each half has half the frames, so faint real detail can fail to reproduce.")
    return "\n".join(lines)


def write_outputs(res: Dict[str, Any], output_path: str, preview_uint8: Optional[np.ndarray]
                  ) -> List[str]:
    """``<stem>_detail_check.fits`` (support, claimed) and ``.jpg`` (overlay), ``.json``."""
    import json

    from src import fits_file as fits
    stem = os.path.splitext(output_path)[0]
    paths = []
    hdr = fits.Header()
    hdr['COMMENT'] = 'plane 0: support (0-1, NaN = no detail claimed); plane 1: claimed (0/1)'
    hdr['DCREPRO'] = (res['reproduced_power'] if res['reproduced_power'] is not None else -1.0,
                      'fraction of claimed detail power reproduced')
    data = np.stack([res['support'], res['claimed'].astype(np.float32)])
    write_fits(fits.PrimaryHDU(data, hdr), stem + '_detail_check.fits')
    paths.append(stem + '_detail_check.fits')
    with open(stem + '_detail_check.json', 'w', encoding='utf-8') as fh:
        json.dump({k: res[k] for k in ('bands', 'reproduced_power', 'regions')}, fh, indent=2)
    paths.append(stem + '_detail_check.json')
    if preview_uint8 is not None:
        try:
            from PIL import Image

            from src.io_fits import JPEG_SAVE_KW
            Image.fromarray(overlay(preview_uint8, res['support'])).save(
                stem + '_detail_check.jpg', format='JPEG', quality=90, **JPEG_SAVE_KW)
            paths.append(stem + '_detail_check.jpg')
        except Exception as exc:
            _log.debug("detail check overlay not written: %s", exc)
    return paths


def run_detail_check(final_img: np.ndarray, linear: np.ndarray, args, final, stats,
                     postprocess_fn, output_path: str) -> Optional[Dict[str, Any]]:
    """Pipeline entry: ``linear`` is the stack Phase 4 started from, ``final_img`` its result.
    Reads ``args._halves`` (half_a, half_b, n_a, n_b) and ``args._halves_core`` (row, col)."""
    halves = getattr(args, '_halves', None)
    if halves is None:
        safe_print("  Real-detail check: no half-stacks (needs Phase 3 in this run with an "
                   "aligned-frame array and >= 6 frames; not after a checkpoint resume, "
                   "--merge, drizzle or --stream) -- skipped")
        return None
    half_a, half_b, na, nb = halves
    core = getattr(args, '_halves_core', (0, 0))
    inp_a, inp_b, mask = half_inputs(linear, half_a, half_b, core)
    proc_a, proc_b = process_halves((inp_a, inp_b), args, final, stats, postprocess_fn)
    res = assess(final_img, proc_a, proc_b, mask=mask, linear=(linear, inp_a, inp_b))
    del inp_a, inp_b
    res['n_halves'] = (int(na), int(nb))
    safe_print(format_summary(res))
    preview = None
    try:
        from src.io_fits import preview_stretch_kw, render_preview_uint8
        preview = render_preview_uint8(final_img, **preview_stretch_kw(args))
    except Exception as exc:
        _log.debug("detail check: preview not rendered: %s", exc)
    for p in write_outputs(res, output_path, preview):
        safe_print(f"    -> {os.path.basename(p)}")
    try:
        from src.ui_events import get_ui_events
        ui = get_ui_events()
        if ui.active:            # the viewer's "Real detail" layer over the finished picture
            ui.set_detail_overlay(res['support'], caption_for(res))
    except Exception as exc:
        _log.debug("detail check: overlay not handed to the viewer: %s", exc)
    return res
