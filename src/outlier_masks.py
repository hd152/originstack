"""Contiguous outlier masks for the aligned stack (``--outlier-masks``, opt-in).

The rejection combines judge every pixel on its own: a pixel of a frame is dropped when
it sits too far from the other frames at that pixel. A satellite trail, a plane's lights
or a meteor is brightest along its centre line and fades into the sky on both sides, so
the per-pixel test drops the centre and keeps the faint wings, which survive into the
stack as a soft ghost line.

This step follows Gnuastro's ``madclip-maskfilled`` operator (Akhlaghi 2024, Gnuastro
0.23 manual, "Statistical operators"): it flags outliers per frame with a MAD clip
against the median of all frames, then grows each flagged region into a solid mask --
a 4-connected dilation (to take in the wings), hole filling, then an 8-connected
opening (3x3), which drops isolated noise pixels and keeps anything at least three
pixels wide. Every pixel under a frame's mask is replaced by the median of all frames,
before the combine runs.

Replaced rather than set to NaN, so every consumer downstream (the native combines, the
proper coadd's FFTs, the odd/even noise halves) reads finite values. A masked pixel then
counts as one more frame at the stack's median, which is what the rejection would have
kept there.

A frame whose mask covers more than ``max_fraction`` of it is left alone: that is a
transparency or registration problem for the weights and the rejection, not an artefact.
"""
from __future__ import annotations

import time
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage

from src.models import RunCancelled, check_cancel
from src.utils import format_time, get_logger, safe_print

_log = get_logger()

_BAND_BYTES = 1.0e9            # one row band of the whole stack, read at once
_MAD_TO_SIGMA = np.float32(1.4826)
_FOUR = ndimage.generate_binary_structure(2, 1)    # 4-connected cross
_EIGHT = np.ones((3, 3), dtype=bool)               # 8-connected square


def _read_band(stack, r0: int, r1: int) -> np.ndarray:
    if getattr(stack, 'decodes', False):           # frame_store.HalfFloatStack
        return stack.read_band(r0, r1)
    return np.array(stack[:, r0:r1], dtype=np.float32)       # a copy: it is overwritten


def robust_reference(stack, cancel_event=None) -> Tuple[np.ndarray, np.ndarray]:
    """Per-pixel median and MAD sigma over the frames of an (N, H, W, C) stack, read in
    row bands. Pixels with no finite sample get NaN."""
    N, H, W, C = stack.shape
    rows = int(max(1, min(H, _BAND_BYTES // max(N * W * C * 4, 1))))
    ref = np.empty((H, W, C), np.float32)
    sig = np.empty((H, W, C), np.float32)
    for r0 in range(0, H, rows):
        check_cancel(cancel_event, "cancelled during outlier masks")
        r1 = min(H, r0 + rows)
        block = _read_band(stack, r0, r1)
        if np.isfinite(block).all():
            med = np.median(block, axis=0)
            np.subtract(block, med, out=block)
            np.abs(block, out=block)
            mad = np.median(block, axis=0)
        else:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN columns
                med = np.nanmedian(block, axis=0)
                mad = np.nanmedian(np.abs(block - med), axis=0)
        ref[r0:r1] = med
        sig[r0:r1] = mad * _MAD_TO_SIGMA
        del block
    return ref, sig


def _floor_sigma(sig: np.ndarray, size: int = 15) -> np.ndarray:
    """A per-pixel MAD over a few dozen frames is itself noisy: at a fifth of pixels it
    comes out well under the true noise, and those pixels would be flagged on noise alone.
    Each pixel's sigma is raised to at least the local mean of the sigma map (per channel),
    which is close to the true noise on the sky and higher than it next to stars. A pixel
    with no spread at all (a constant border, a saturated core) is never flagged."""
    fin = np.where(np.isfinite(sig), sig, 0.0).astype(np.float32)
    size_hw = (size, size) + (1,) * (sig.ndim - 2)
    local = ndimage.uniform_filter(fin, size=size_hw, mode='nearest')
    out = np.maximum(fin, local)
    return np.where(out > 0, out, np.inf).astype(np.float32)


def frame_mask(frame: np.ndarray, ref: np.ndarray, sig: np.ndarray,
               k: float) -> np.ndarray:
    """(H, W) bool: the filled, contiguous outlier regions of one (H, W, C) frame."""
    with np.errstate(invalid='ignore', divide='ignore'):
        z = np.abs(frame - ref) / sig
    z = np.where(np.isfinite(z), z, 0.0)
    core = (z > k).any(axis=2) if z.ndim == 3 else (z > k)
    if not core.any():
        return core
    grown = ndimage.binary_dilation(core, structure=_FOUR)
    grown = ndimage.binary_fill_holes(grown)
    return ndimage.binary_opening(grown, structure=_EIGHT)


def _replace(stack, j: int, mask: np.ndarray, ref: np.ndarray) -> None:
    """Set frame j's pixels under ``mask`` to ``ref`` in place."""
    if getattr(stack, 'decodes', False):
        # HalfFloatStack: write only the masked samples, encoded the way the frame's other
        # samples are, so the rest of the frame keeps its bits. A read subtracts the
        # background correction after decoding, so it is added back here.
        ys, xs = np.nonzero(mask)
        val = ref[ys, xs].astype(np.float32)
        bg = stack.background
        if bg is not None and len(ys):
            y0, x0 = int(ys.min()), int(xs.min())
            box = bg._eval(j, np.arange(y0, int(ys.max()) + 1), np.arange(x0, int(xs.max()) + 1))
            val = val + box[ys - y0, xs - x0]
        enc = (val - stack.offset[j]) / stack.scale[j]
        enc = np.clip(enc, -65504.0, 65504.0).astype(np.float16)
        raw = stack.raw[j]
        raw[ys, xs] = enc
        return
    frame = stack[j]
    frame[mask] = ref[mask]


def apply_outlier_masks(stack, k: float = 4.0, max_fraction: float = 0.05,
                        cancel_event=None, label: str = 'Outlier masks') -> dict:
    """Mask contiguous outlier regions in every frame of an aligned (N, H, W, C) stack,
    in place. Returns counts for the log and the tests."""
    from src.ui_events import get_ui_events
    N, H, W, C = stack.shape
    t0 = time.time()
    ref, sig = robust_reference(stack, cancel_event)
    sig = _floor_sigma(sig)
    ui = get_ui_events()
    stats = dict(frames_masked=0, frames_skipped=0, pixels=0)
    for j in range(N):
        check_cancel(cancel_event, "cancelled during outlier masks")
        frame = stack[j]
        mask = frame_mask(np.asarray(frame, dtype=np.float32), ref, sig, k)
        n = int(mask.sum())
        if n:
            if n > max_fraction * H * W:
                stats['frames_skipped'] += 1
                _log.info("outlier masks: frame %d left alone (%.1f%% flagged)",
                          j, 100.0 * n / (H * W))
            else:
                _replace(stack, j, mask, ref)
                stats['frames_masked'] += 1
                stats['pixels'] += n
        ui.progress(label, j + 1, N)
    if isinstance(getattr(stack, 'raw', stack), np.memmap):
        stack.flush()
    safe_print(f"    {label}: {stats['pixels']} px in {stats['frames_masked']} of {N} frames"
               + (f", {stats['frames_skipped']} frames left alone" if stats['frames_skipped'] else "")
               + f" ({format_time(time.time() - t0)})")
    return stats


def run_if_enabled(args, stack, n_final: int) -> Optional[dict]:
    """The stacking phase's hook: run when ``--outlier-masks`` is on and there are enough
    frames for a per-pixel median to mean something."""
    if not getattr(args, 'outlier_masks', False):
        return None
    if n_final < 5:
        safe_print("    Outlier masks: skipped (needs 5 or more frames)")
        return None
    try:
        return apply_outlier_masks(stack, k=float(getattr(args, 'outlier_mask_sigma', 4.0)),
                                   cancel_event=getattr(args, '_cancel_event', None))
    except RunCancelled:
        raise
    except Exception as exc:
        safe_print(f"    WARNING: outlier masks failed: {exc}")
        _log.debug("outlier masks failed", exc_info=True)
        return None
