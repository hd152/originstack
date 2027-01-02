"""Pipeline orchestrator: stack_target ties together the four processing phases."""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import logging
import math
import os
import shutil
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.checkpoint import (
    can_resume,
    cleanup_checkpoint,
    early_linear_path,
    load_field_list,
    load_raw_stack,
    load_transforms,
    restore_frame_state,
    save_checkpoint,
    save_raw_stack,
    stack_fingerprint,
)
from src.cleanup import deregister as _cleanup_deregister
from src.cleanup import register as _cleanup_register
from src.debayer import autodetect_bayer_orientation, debayer
from src.frame_processor import (
    _check_cancel,
    apply_frame_review,
    execute_frame_processing,
    quality_gate,
    reload_accepted_frames,
)
from src.io_fits import (
    load_fits,
    load_frame,
    populate_fits_header,
    preview_exports,
    preview_stretch_kw,
    save_preview_rgb,
)
from src.models import FrameInfo, ProcessingStats, RunCancelled
from src.plate_solve import solve_plate
from src.postprocess import postprocess_stack
from src.quality import complete_quality_metrics
from src.registration import run_registration_phase, select_reference_frame
from src.stacking import run_stacking_phase
from src.utils import (
    _replace_file,
    format_time,
    get_memory_usage_mb,
    print_phase,
    safe_print,
    write_fits,
)

_log = logging.getLogger("originstack")


def _print_stacking_breakdown(phase_timings: Dict[str, float],
                              total_seconds: float) -> None:
    labels = (
        ('psf_setup', 'PSF/kernel setup'),
        ('alignment', 'Frame alignment'),
        ('local_normalize', 'Local normalization'),
        ('combine', 'Stack combine'),
        ('proper_coadd', 'Proper coadd'),
        ('noise_validation', 'Noise validation'),
        ('moving_objects', 'Moving-object search'),
        ('drizzle_resample_combine', 'Drizzle resample + combine'),
        ('align_combine', 'Align + weighted combine'),
        ('full_field', 'Full-field extension'),
        ('finalize', 'Finalization'),
    )
    items = [(label, phase_timings[key]) for key, label in labels
             if key in phase_timings and phase_timings[key] > 0]
    if not items:
        return
    measured = sum(seconds for _, seconds in items)
    remainder = max(total_seconds - measured, 0.0)
    safe_print("\n  Stacking breakdown:")
    for label, seconds in items:
        safe_print(f"    {label+':':<30} {format_time(seconds):>8}  "
                   f"({seconds / max(total_seconds, 1e-9) * 100:4.1f}%)")
    safe_print(f"    {'Other (setup/cleanup):':<30} {format_time(remainder):>8}  "
               f"({remainder / max(total_seconds, 1e-9) * 100:4.1f}%)")


try:
    HAS_PSUTIL = True
except Exception:
    HAS_PSUTIL = False


class _MemmapManager:
    """Context manager for safe memmap creation and cleanup. The per-session
    frame arrays go through ``self.store`` (src/frame_store.py: RAM when it fits,
    temp file otherwise); ``create`` stays a plain temp-file memmap."""

    def __init__(self, frame_store_mode: str = 'auto'):
        from src.frame_store import FrameStore
        self._files: List[str] = []
        self._memmaps: List = []
        self.store = FrameStore(frame_store_mode)

    def create(self, prefix: str, dtype: str, shape: tuple) -> np.ndarray:
        fd, path = tempfile.mkstemp(suffix='.dat', prefix=prefix)
        os.close(fd)
        mm = np.memmap(path, dtype=dtype, mode='w+', shape=shape)
        self._files.append(path)
        self._memmaps.append(mm)
        _cleanup_register(path)
        return mm

    def cleanup(self):
        # Explicitly close the underlying mmap handles.  On Windows,
        # os.remove() on an open memory-mapped file raises PermissionError,
        # so we must release the OS file lock before attempting deletion.
        # No flush: every file here is a temp file removed just below, so msync would
        # only write pages nobody reads (12+ GB serial I/O on a 158-frame session).
        for mm in self._memmaps:
            try:
                if hasattr(mm, '_mmap') and mm._mmap is not None:
                    mm._mmap.close()
            except Exception:
                _log.debug("cleanup: ignored error", exc_info=True)
        self._memmaps.clear()
        gc.collect()  # flush any remaining mmap references held by GC cycles
        for p in self._files:
            try:
                os.remove(p)
            except Exception:
                _log.debug("cleanup: ignored error", exc_info=True)
            _cleanup_deregister(p)
        self._files.clear()
        self.store.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cleanup()
        return False


def _save_blink_frames(final: List[FrameInfo], final_indices: List[int],
                       mem_rgb: np.ndarray, shifts: List, transforms: List,
                       top: int, bottom: int, left: int, right: int,
                       output_path: str) -> None:
    """Save aligned, cropped frames as a multi-extension FITS for blink comparison."""
    from src import fits_file as afits
    from src.registration import apply_transform

    blink_path = os.path.splitext(output_path)[0] + '_blink.fits'
    try:
        hdu_list = [afits.PrimaryHDU()]
        for j, f in enumerate(final):
            rgb = mem_rgb[final_indices[j]]
            aligned = apply_transform(rgb, shift=shifts[j], transform=transforms[j])
            cropped = aligned[top:bottom, left:right, :]
            data_out = np.transpose(cropped, (2, 0, 1)).astype(np.float32)
            ext = afits.ImageHDU(data=data_out, name=os.path.basename(f.path)[:68])
            ext.header['FRAMEIDX'] = (j, 'Frame index in stack')
            ext.header['QSCORE'] = (round(f.metrics.get('score', 0), 1), 'Quality score')
            ext.header['SHIFT_Y'] = (round(f.shift[0], 2), 'Applied Y shift (pixels)')
            ext.header['SHIFT_X'] = (round(f.shift[1], 2), 'Applied X shift (pixels)')
            hdu_list.append(ext)
        write_fits(afits.HDUList(hdu_list), blink_path)
        safe_print(f"  Saved blink frames: {os.path.basename(blink_path)} "
                   f"({len(final)} extensions)")
    except Exception as e:
        safe_print(f"  Blink frame save failed: {e}")


# ---------------------------------------------------------------------------
# New output helpers
# ---------------------------------------------------------------------------

def _write_quality_report(lights: List[FrameInfo], rejected_reasons: dict,
                           report_path: str) -> None:
    """Write per-frame quality metrics to a CSV file."""
    rows = []
    for f in lights:
        m = f.metrics or {}
        rows.append({
            'filename':        os.path.basename(f.path),
            'snr':             round(float(m.get('snr', 0)), 3),
            'fwhm':            round(float(m.get('fwhm', 0)), 3),
            'star_count':      int(m.get('star_count', 0)),
            'quality_score':   round(float(m.get('score', 0)), 2),
            'accepted':        getattr(f, 'accepted', True),
            'rejection_reason': rejected_reasons.get(f.path, ''),
        })
    if not rows:
        return
    try:
        with open(report_path, 'w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        safe_print(f"  Quality report: {os.path.basename(report_path)} ({len(rows)} frames)")
    except Exception as e:
        safe_print(f"  WARNING: could not write quality report: {e}")


def _export_frame_jpegs(final: List[FrameInfo], final_indices: List[int],
                         mem_rgb: np.ndarray, export_dir: str,
                         args: argparse.Namespace) -> None:
    """Write a stretched JPEG preview for each accepted frame."""
    os.makedirs(export_dir, exist_ok=True)
    kw = preview_stretch_kw(args)
    kw.pop('finish', None)                           # a --look's finishing is for the final picture
    for j, f in zip(final_indices, final):
        rgb = np.array(mem_rgb[j])
        stem = os.path.splitext(os.path.basename(f.path))[0]
        out_path = os.path.join(export_dir, stem + '.jpg')
        try:
            save_preview_rgb(rgb, out_path, **kw)
        except Exception as e:
            safe_print(f"  WARNING: frame JPEG export failed for {stem}: {e}")
    safe_print(f"  Exported {len(final)} frame JPEGs → {export_dir}")


def save_final_preview(rgb: np.ndarray, preview_path: str, args,
                       starless: Optional[np.ndarray] = None) -> None:
    """Write the run's preview JPEG with ``args``' stretch settings and keep
    its source so the desktop app can re-stretch it after the run. With
    ``--remove-stars`` also write the starless picture (``args._starless_final``,
    post-processed like ``rgb``) as ``<stem>_starless.jpg`` with the same settings."""
    from src.ui_events import get_ui_events
    save_preview_rgb(rgb, preview_path, starless=starless, exports=preview_exports(args),
                     **preview_stretch_kw(args))
    starless_img = getattr(args, '_starless_final', None)
    if starless_img is not None and np.shape(starless_img) != np.shape(rgb):
        safe_print("  WARNING: the starless image does not match the final image's size; "
                   "no starless picture")
        starless_img = None
    if starless_img is not None:
        sl_path = os.path.splitext(preview_path)[0] + '_starless.jpg'
        try:
            save_preview_rgb(starless_img, sl_path, exports=preview_exports(args),
                             **preview_stretch_kw(args))
            safe_print(f"  ✓ Starless picture: {os.path.basename(sl_path)}")
        except Exception as e:
            safe_print(f"  WARNING: starless picture not written: {e}")
            starless_img = None
    ui = get_ui_events()
    share = None
    if ui.active:                # the window can write the share card later (UIEvents.set_share)
        try:
            from src.share_card import details_for_stack
            title, fields = details_for_stack(preview_path, args)
            share = {'title': title, 'fields': fields, 'text': getattr(args, 'share_text', None),
                     'on': bool(getattr(args, 'share_card', False))}
        except Exception:
            _log.debug("share card: no details for the window", exc_info=True)
    ui.remember_final_preview(rgb, preview_path, args, starless=starless,
                              starless_img=starless_img, share=share)
    if getattr(args, 'share_card', False):
        try:
            from src.share_card import share_card_for_stack
            card = share_card_for_stack(preview_path, args)
            if card:
                safe_print(f"  ✓ Share card: {os.path.basename(card)}")
        except Exception as e:
            safe_print(f"  WARNING: share card not written: {e}")



def _prefetch_session_lookups(lights: List[FrameInfo], args, directory: str,
                              use_simbad: bool):
    """Start target inference (a SIMBAD lookup: ~1.3 s of network) in a background
    thread before Phase 1: it reads only headers, and it used to run on the critical
    path after it. Returns the future for ``_infer_target_and_advise(prefetched=...)``."""
    from concurrent.futures import ThreadPoolExecutor

    from src.target_inference import infer_target_from_metadata
    _si = getattr(args, '_session_info', None)
    ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix='prefetch')
    fut_t = ex.submit(infer_target_from_metadata, directory, list(lights), use_simbad=use_simbad,
                      session_name=_si.object_name if _si else None)
    ex.shutdown(wait=False)
    from src import prefetch
    prefetch.start(args, lights)        # Gaia tiles and the colour-calibration cone, cached
    return fut_t


def _infer_target_and_advise(final: List[FrameInfo], args, directory: str,
                             use_simbad: bool, prefetched=None) -> None:
    """Target inference, then the auto-advisor: the sequence every path into
    Phases 2-4 must run, fresh or resumed from any checkpoint phase.

    Inference always runs (the result is written to the FITS header); its
    type and confidence are the advisor's prior.
    """
    from src.target_inference import infer_target_from_metadata
    _si = getattr(args, '_session_info', None)
    fut_t = prefetched
    try:
        name, ttype, conf, src = fut_t.result() if fut_t is not None else (None,) * 4
    except Exception:
        fut_t = None
    if fut_t is None:
        name, ttype, conf, src = infer_target_from_metadata(
            directory, final, use_simbad=use_simbad,
            session_name=_si.object_name if _si else None)
    # --target-type: the user said what it is, at full confidence.
    if getattr(args, 'target_type', None):
        ttype, conf, src = args.target_type, 1.0, 'user'
    args._inferred_target = name
    args._inferred_type = ttype
    from src.target_inference import _object_from_headers, comet_designation
    args._inferred_comet = comet_designation(
        _object_from_headers(final), _si.object_name if _si else None, name, directory)
    args._inferred_confidence = conf
    args._inferred_source = src
    if ttype and ttype != 'unknown' and src == 'user':
        safe_print(f"\n  Target: {name or 'unnamed'} [{ttype.replace('_', ' ').title()}]  "
                   f"(set with --target-type)")
    elif name and ttype and ttype != 'unknown':
        safe_print(f"\n  Target: {name} [{ttype.replace('_', ' ').title()}]  "
                   f"conf={conf:.0%}  source={src}")

    _run_auto_advisor(final, args, prior_type=ttype, prior_confidence=conf)


def _run_auto_advisor(final: List[FrameInfo], args,
                      prior_type: Optional[str] = None,
                      prior_confidence: float = 0.0) -> None:
    """Classify the target and apply heuristic post-processing settings in-place.

    Runs on both the normal path and the checkpoint-resume path: the galaxy /
    nebula presets (SCNR, photometric calibration, deconvolution, etc.) are set
    here, so skipping it on resume would silently post-process with bare CLI
    defaults and reintroduce colour casts the presets exist to remove.
    """
    if not getattr(args, 'auto', False):
        return
    from src.auto_settings import apply_auto_settings
    _target_type, label, signals, changes, weights = apply_auto_settings(
        final, args, prior_type=prior_type, prior_confidence=prior_confidence)
    print(f"\n  Auto Advisor: detected '{label}'")
    # an even blend (no target named) has no top three to show
    if weights and max(weights.values()) > 1.5 / len(weights):
        top = sorted(weights.items(), key=lambda kv: -kv[1])[:3]
        from src.auto_settings import TARGET_LABELS
        blend_str = ", ".join(f"{w * 100:.0f}% {TARGET_LABELS.get(t, t)}"
                              for t, w in top if w > 0.01)
        if blend_str:
            safe_print(f"    Blend: {blend_str}")
    if signals:
        print(f"    median_filling={signals.get('median_filling', 0):.2f}  "
              f"diffuse_excess={signals.get('diffuse_excess', 0):.2f}  "
              f"peak_excess={signals.get('peak_excess', 0):.1f}  "
              f"stars={signals.get('star_count', 0):.0f}  "
              f"FWHM={signals.get('fwhm', 0):.1f}px  "
              f"frames={signals.get('n_frames', 0)}")
    if changes:
        safe_print("  Applied auto settings:")
        for c in changes:
            safe_print(f"    * {c}")
    else:
        safe_print("  Current settings already optimal — no changes applied.")

    # Advice, not action: these cost real runtime or extra outputs, and --auto
    # is on by default, so the user opts in rather than discovering them.
    try:
        from src.auto_settings import suggest_optional_features
        _suggestions = suggest_optional_features(args, weights)
        if _suggestions:
            safe_print("  Suggested for this target (not enabled):")
            for s in _suggestions:
                safe_print(f"    - {s}")
    except Exception as _exc:
        _log.debug("auto suggestions failed (%s)", _exc)


def _complete_accepted_quality_metrics(final: List[FrameInfo],
                                       final_indices: List[int],
                                       mem_lum,
                                       args) -> None:
    """Compute expensive diagnostics after the gate has accepted frames.

    In parallel threads (the per-frame work is numpy and native code, which release
    the GIL; each frame's metrics depend only on its own luminance, so the result is
    the same in any order). One frame at a time in the main process, this took
    10.8 s of a 532-frame Sculptor run -- 17% of Phase 1 -- against ~2 s spread out.
    Reports progress and stops on Cancel between frames."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from src.models import RunCancelled
    from src.ui_events import get_ui_events
    todo = [(f, i) for f, i in zip(final, final_indices) if f.metrics]
    if not todo:
        return
    adv = getattr(args, 'advanced_metrics', True)
    cancel = getattr(args, '_cancel_event', None)

    def _one(item):
        if cancel is not None and cancel.is_set():
            raise RunCancelled()
        frame, index = item
        complete_quality_metrics(np.asarray(mem_lum[index]), frame.metrics, advanced_metrics=adv)

    ui = get_ui_events()
    with ThreadPoolExecutor(max_workers=max(1, min(os.cpu_count() or 4, 8, len(todo)))) as ex:
        futs = [ex.submit(_one, it) for it in todo]
        try:
            for done, fut in enumerate(as_completed(futs), 1):
                fut.result()
                ui.progress('Quality metrics', done, len(todo))
        except BaseException:
            for f in futs:
                f.cancel()
            raise


def _compute_patch_scores_if_needed(final: List[FrameInfo],
                                   final_indices: List[int],
                                   mem_lum,
                                   args) -> None:
    """Populate patch scores only when patch-quality registration is enabled."""
    if not getattr(args, 'patch_registration', False):
        return
    from src.registration import compute_patch_scores
    for frame, index in zip(final, final_indices):
        if frame.metrics is not None and '_patch_scores' not in frame.metrics:
            frame.metrics['_patch_scores'] = compute_patch_scores(
                np.asarray(mem_lum[index]))


def _survey_disclosure(args) -> list:
    """``--deconvolve survey``'s header cards for an export of the post-processed image."""
    if args is None:
        return []
    from src.survey_fusion import header_cards
    return header_cards(args)


def _save_tiff(stacked: np.ndarray, output_path: str, args=None) -> None:
    """Save (H, W, 3) float32 image as TIFF alongside the FITS output.

    Normalized to [0, 1] by the frame's own peak before writing (a pure
    scale factor -- stays linear, no stretch). 32-bit float TIFF
    conventionally holds display-range values, which the Pillow fallback
    below already assumed (`np.clip(..., 0, 1)`) -- but the primary
    tifffile path never actually normalized, writing raw linear ADU
    counts (thousands) straight through. With ~99.9% of pixels above 1.0,
    most readers either clip the whole image to solid white or refuse to
    render it sensibly.
    """
    tiff_path = os.path.splitext(output_path)[0] + '.tiff'
    peak = float(np.nanmax(stacked)) if stacked.size else 0.0
    normalized = stacked / peak if peak > 1e-6 else stacked
    try:
        import tifffile
        # Planar (3, H, W) byte layout -- must be tagged 'separate', not
        # 'contig' ('contig' asserts interleaved/chunky RGB, which this
        # isn't; a reader that trusts the tag over the bytes -- which is
        # the point of the tag -- decodes garbage or refuses the file
        # outright ("More samples per pixel than can be decoded")).
        data = np.ascontiguousarray(np.transpose(normalized.astype(np.float32), (2, 0, 1)))
        cards = _survey_disclosure(args)
        desc = ('; '.join(f"{k}={v} ({c})" for k, v, c in cards) if cards else None)
        tifffile.imwrite(tiff_path, data, photometric='rgb', planarconfig='separate',
                         imagej=False, description=desc)
    except ImportError:
        try:
            from PIL import Image
            # Pillow's Image.fromarray has no mode for (H,W,3) uint16 -- TIFF
            # itself supports 16-bit RGB, but Pillow can only construct that
            # via a real TIFF writer (tifffile), not fromarray/merge. This
            # fallback-of-a-fallback (only reached when tifffile isn't
            # installed) drops to 8-bit RGB, which Image.fromarray(..., 'RGB')
            # does support directly.
            arr8 = np.clip(np.rint(normalized * 255), 0, 255).astype(np.uint8)
            Image.fromarray(arr8, mode='RGB').save(tiff_path)
            safe_print("  NOTE: tifffile not installed; saved 8-bit TIFF via Pillow "
                       "(install tifffile for 16-bit)")
        except Exception as e:
            safe_print(f"  WARNING: TIFF export failed: {e}")
            return
    safe_print(f"  TIFF output: {os.path.basename(tiff_path)}")


def _save_xisf(stacked: np.ndarray, output_path: str, header, args=None) -> None:
    """Save stacked image as PixInsight XISF alongside the FITS output."""
    xisf_path = os.path.splitext(output_path)[0] + '.xisf'
    try:
        from src.xisf_writer import write_xisf
        meta = {k: header.get(k) for k in
                ['OBJECT', 'DATE-OBS', 'EXPTIME', 'TELESCOP', 'INSTRUME',
                 'CRVAL1', 'CRVAL2', 'EQUINOX']
                if header.get(k) is not None}
        meta.update({k: v for k, v, _c in _survey_disclosure(args)})
        write_xisf(stacked, xisf_path, header_meta=meta)
        safe_print(f"  XISF output: {os.path.basename(xisf_path)}")
    except Exception as e:
        safe_print(f"  WARNING: XISF export failed: {e}")


def _hdr_blend(long_stack: np.ndarray, short_fits_path: str,
               verbose: bool = False, mode: str = 'threshold') -> np.ndarray:
    """Blend a short-exposure stack into the saturated regions of the long stack.

    Rescales the short stack to match the long stack's background level,
    then blends via one of two methods:
      - ``threshold`` (default, original behaviour): a smooth sigmoid mask
        centred on the long stack's 98th-percentile value.
      - ``fusion``: Mertens multiresolution exposure fusion
        (``src/exposure_fusion.py``) -- blends through a Laplacian pyramid
        weighted by local contrast/saturation/well-exposedness instead of a
        single spatial mask, avoiding the seam a hard/sigmoid threshold can
        leave at the transition band. Costs more (a handful of pyramid
        levels of Gaussian-filter passes) for a smoother result.
    """
    try:
        short_data, _ = load_fits(short_fits_path)
    except Exception as e:
        safe_print(f"  WARNING: HDR combine: could not load '{short_fits_path}': {e}")
        return long_stack

    # Normalise short to (H, W, 3)
    if short_data.ndim == 3 and short_data.shape[0] == 3:
        short_rgb = np.transpose(short_data, (1, 2, 0)).astype(np.float32)
    elif short_data.ndim == 3 and short_data.shape[2] == 3:
        short_rgb = short_data.astype(np.float32)
    else:
        safe_print("  WARNING: HDR combine: unexpected short-stack shape — skipping")
        return long_stack

    H, W, C = long_stack.shape
    if short_rgb.shape[:2] != (H, W):
        from scipy.ndimage import zoom
        zy, zx = H / short_rgb.shape[0], W / short_rgb.shape[1]
        short_rgb = zoom(short_rgb, (zy, zx, 1), order=1).astype(np.float32)

    # Per-channel sky-level scale: match short sky to long sky
    sat_threshold = float(np.percentile(long_stack, 98))
    # sky_mask is 2D: pixels where luminance is below median
    lum_long = long_stack.mean(axis=2)
    sky_mask = lum_long < float(np.percentile(lum_long, 50))
    for c in range(C):
        sky_long  = long_stack[:, :, c][sky_mask]
        sky_short = short_rgb[:, :, c][sky_mask]
        if len(sky_short) > 0 and sky_short.mean() > 0:
            short_rgb[:, :, c] *= sky_long.mean() / sky_short.mean()

    if mode == 'fusion':
        from src.exposure_fusion import fuse_exposures
        blended = fuse_exposures([long_stack, short_rgb])
        if verbose:
            safe_print("  HDR blend: Mertens multiresolution exposure fusion")
        return blended

    # Smooth blend mask centred around the saturation threshold
    blend_width = sat_threshold * 0.1
    sat_mask = np.clip((long_stack - (sat_threshold - blend_width)) / (2 * blend_width),
                       0.0, 1.0)
    blended = long_stack * (1.0 - sat_mask) + short_rgb * sat_mask
    if verbose:
        n_blended = int(np.sum(sat_mask > 0.01))
        safe_print(f"  HDR blend: {n_blended:,} pixels blended from short stack")
    return blended.astype(np.float32)


def _stack_wcs_header(args):
    """The settled stack WCS (``args._stack_wcs``) as a Header, or None."""
    cards = getattr(args, '_stack_wcs', None)
    if not cards:
        return None
    from src import fits_file as fits
    hdr = fits.Header()
    for k, (v, c) in cards.items():
        hdr[k] = (v, c)
    return hdr


def stack_header_for_phase4(args):
    """The header with the stack's WCS for Phase 4 steps that need the sky position (the halo
    model): ``--from-stack`` keeps the input FITS header on ``args._stack_header``; a full run
    has the settled WCS cards."""
    return getattr(args, '_stack_header', None) or _stack_wcs_header(args)


def _colour_calibrate_stack(args, stacked: np.ndarray, *also, header=None) -> None:
    """Gaia colour calibration of the linear stack, in place (``stacked`` and any
    other arrays in ``also`` -- the linear FITS copy). Remembers the scales on
    ``args._colcal_scales`` for the header. Never fails the run."""
    args._colcal_scales = None
    if not getattr(args, 'color_calibrate', False):
        return
    from src.utils import is_mono_rgb
    if is_mono_rgb(stacked):
        safe_print("\n  Colour calibration: mono stack (one filter or a mono camera) -- skipped")
        return
    hdr = header if header is not None else _stack_wcs_header(args)
    if hdr is None:
        safe_print("\n  Colour calibration: no stack WCS -- skipped")
        return
    t0 = time.time()
    try:
        from src.camera_profile import colour_slopes
        from src.color_calibrate import calibrate_linear_stack
        reasons: list = []
        res = calibrate_linear_stack(stacked, hdr, reasons=reasons,
                                     method=getattr(args, 'color_calibrate_method', 'solar'),
                                     verbose=bool(getattr(args, 'verbose', False)),
                                     slope_prior=colour_slopes(getattr(args, '_camera', None)))
    except Exception as e:
        safe_print(f"\n  WARNING: colour calibration failed: {e}")
        return
    if res is None:
        why = reasons[0] if reasons else 'not enough well-measured Gaia stars'
        safe_print(f"\n  Colour calibration: {why} -- skipped")
        return
    scales, info = res
    from src.color_calibrate import apply_scales_inplace
    for arr in also:
        if arr is not None and arr is not stacked:
            apply_scales_inplace(arr, scales)
    args._colcal_scales = scales
    safe_print(f"\n  Colour calibration: R x{scales[0]:.3f} G x{scales[1]:.3f} "
               f"B x{scales[2]:.3f} ({info}, {format_time(time.time() - t0)})")


def _recognise_filter(args, stacked: np.ndarray, final: List[FrameInfo], merged: Sequence[str] = ()) -> None:
    """``args._filter_kind`` for the header (FILTKIND): what the colours of the stars say was in front of the sensor.
    None for a mono stack, too few stars, a comet's, whose stars are trailed, or one that holds a ``--merge`` stack
    taken through another filter."""
    from src.utils import is_mono_rgb
    args._filter_kind = None
    if is_mono_rgb(stacked) or getattr(args, 'comet_mode', False) or not final:
        return
    try:
        from src import fits_file as fits
        from src.gas_layers import filter_kind
        kind = filter_kind(stacked, final[0].header.get('FILTER'))[0]
        if all(fits.getheader(p).get('FILTKIND', kind) == kind for p in merged):
            args._filter_kind = kind
    except Exception:
        _log.debug("the filter was not recognised", exc_info=True)


def prepare_linear_for_phase4(args, stacked: np.ndarray, header) -> None:
    """``--from-stack``'s step between loading the linear FITS and Phase 4:
    colour-calibrate a stack that was not calibrated when it was made, or
    take the scales a calibrated one records (so Phase 4 knows the colour is
    already Gaia-referenced)."""
    if header.get('COLCAL', False):
        args._colcal_scales = tuple(float(header.get(f'COLCAL_{c}', 1.0)) for c in 'RGB')
    else:
        _colour_calibrate_stack(args, stacked, header=header)


def _colcal_header(header, scales) -> None:
    if not scales:
        return
    header['COLCAL'] = (True, 'Gaia colour calibration applied (linear)')
    for ch, s in zip('RGB', scales):
        header[f'COLCAL_{ch}'] = (round(float(s), 4), f'{ch} scale factor')


def _reference_from_registration(final, final_indices, shifts, transforms, mem_lum):
    """(best_idx, ref_lum) recovered from a restored registration: the reference
    is the frame registered onto itself (zero shift, no transform). Falls back to
    the highest-scoring frame if none is exactly the identity."""
    j = next((k for k, (s, t) in enumerate(zip(shifts, transforms))
              if t is None and abs(float(s[0])) < 1e-9 and abs(float(s[1])) < 1e-9), None)
    if j is None:
        j = max(range(len(final)), key=lambda k: final[k].metrics.get('score', 0))
    best_idx = final_indices[j]
    return best_idx, np.array(mem_lum[best_idx])


def _sky_neutral_preview(img: np.ndarray) -> np.ndarray:
    """A linear stack with each channel's sky median moved to their mean, for display.

    A session stack whose Phase 4 is deferred to the multi-night combine is previewed
    linear: no background extraction, no neutralisation, and the stretch's black point
    is shared by the channels. A light-polluted sky that sits higher in one channel
    (a real M15 night: R 4139, G 4504, B 4652) then tinted the whole preview -- it
    turned bright blue at the end of every session. Display only; the stack itself is
    untouched.
    """
    sub = img[::4, ::4].reshape(-1, img.shape[2])
    sky = np.nanmedian(sub, axis=0).astype(np.float32)
    return img - sky + np.float32(sky.mean())


def _shared_crop(a: np.ndarray, crop_a, b: np.ndarray, crop_b):
    """Cut two stacks on the same reference grid to the rectangle both crops
    cover. ``crop_*`` = (top, bottom, left, right) of each array in that grid.
    Raises ValueError when the crops do not overlap."""
    ta, ba, la, ra = (int(v) for v in crop_a)
    tb, bb, lb, rb = (int(v) for v in crop_b)
    if a.shape[0] != ba - ta or a.shape[1] != ra - la or b.shape[0] != bb - tb or b.shape[1] != rb - lb:
        raise ValueError(f"crop/array mismatch: {a.shape} vs {crop_a}, {b.shape} vs {crop_b}")
    t, bt, lft, rt = max(ta, tb), min(ba, bb), max(la, lb), min(ra, rb)
    if t >= bt or lft >= rt:
        raise ValueError(f"crops {crop_a} and {crop_b} do not overlap")
    return (a[t - ta:bt - ta, lft - la:rt - la], b[t - tb:bt - tb, lft - lb:rt - lb])


def _noise_model_min_signal(args) -> float:
    """Least raw ADU above the pedestal the noise model's processing scale reads: the
    camera profile's ``min_signal_adu`` when it sets one (a 12-bit camera's night sky is
    100-300 ADU over its pedestal, so the Origin's 500 left no pixels: no model), else 500."""
    from src import camera_profile as cp
    cam = getattr(args, '_camera', None) or {}
    prof = cp.load_profile(cam['model']) if cam.get('model') else None
    try:
        return float(prof['min_signal_adu']) if prof and 'min_signal_adu' in prof else 500.0
    except (TypeError, ValueError):
        return 500.0


def _raw_gain_for_noise_model(args, lights, masters):
    """(gain e- per raw ADU, source label, pedestal ADU) for src/noise_model.py, or
    (None, None, None). The camera profile's gain when this session agreed with it;
    otherwise the two-point photon-transfer estimate on this session's raw lights.
    The pedestal is the master bias's median, else the profile's."""
    from src import camera_profile as cp
    cam = getattr(args, '_camera', None)
    ped = None
    bias = masters.get('bias') if masters else None
    if bias is not None:
        ped = float(np.median(np.asarray(bias)[::8, ::8]))
    # a profile that matched this session (resolve_camera: model and frame size), or a
    # crop of its sensor (unbinned, same pedestal); a binned mode may have another
    # pedestal and gain. The table gain is used only through cam['gain'] (matched).
    prof = (cp.load_profile(cam['model'])
            if cam and (cam.get('profiled') or cam.get('crop_mode')) else None)
    if ped is None and prof is not None:
        ped = cp.table_pedestal(prof, cam.get('iso'))
    if ped is None:
        return None, None, None
    if cam and cam.get('gain'):
        if cam.get('gain_rgb'):
            # the firmware scales R and B before writing the raw FITS (Seestar >= 7.75)
            return (np.asarray(cam['gain_rgb'], dtype=np.float64),
                    f"camera profile {cam['label']}, per channel", ped)
        return float(cam['gain']), f"camera profile {cam['label']}", ped
    pattern = getattr(args, '_session_bayer', None) or 'RGGB'
    g = cp.measure_raw_gain([f.path for f in lights], pattern, ped,
                            min_signal=cp.table_min_signal(prof))
    if g is None or not np.isfinite(g).any():
        return None, None, None
    return float(np.nanmedian(g)), "measured on this session's raw lights", ped


def _apply_full_field(args, stacked, final, final_indices, mem_rgb, shifts, transforms,
                      displacement_fields, H, W, C, crop, output_path, stats):
    """``--full-field``: extend the stack past the common crop (src/full_field.py).
    Returns (stacked, crop) on the extended rectangle, or None to keep the normal stack."""
    blockers = [name for name, on in (
        ('--drizzle-scale > 1', float(getattr(args, 'drizzle_scale', 1.0) or 1.0) > 1.0),
        ('--cfa-drizzle', getattr(args, 'cfa_drizzle', False)),
        ('--elastic-registration', displacement_fields is not None),
        ('--comet-mode', getattr(args, 'comet_mode', False)),
        ('--uncertainty-map', getattr(args, 'uncertainty_map', False)),
    ) if on]
    if blockers:
        # on by default: only say so when it was asked for
        if 'full_field' in getattr(args, '_explicit_cli_dests', set()) or getattr(args, 'verbose', False):
            safe_print(f"  Full field: skipped (not supported with {', '.join(blockers)})")
        return None
    if mem_rgb is None or len(final_indices) < 3:
        return None
    from src.full_field import extend_full_field
    scores = np.array([f.metrics.get('score', 1.0) for f in final], dtype=np.float64)
    weights = np.sqrt(scores / max(scores.max(), 1e-9))
    try:
        res = extend_full_field(stacked, mem_rgb, final_indices, shifts, transforms,
                                H, W, C, crop, weights, args, frac=float(args.full_field))
    except RunCancelled:
        raise
    except Exception as exc:
        safe_print(f"  WARNING: full field failed ({exc}); keeping the common crop")
        _log.debug("full field failed", exc_info=True)
        return None
    if res is None:
        return None
    out, rect, coverage = res
    from src.denoising import noise_rel_from_coverage
    args._noise_rel = noise_rel_from_coverage(coverage)       # the denoisers flatten the noise
    stats.output_shape = (rect[1] - rect[0], rect[3] - rect[2])
    stats.cropped_pixels = (H - stats.output_shape[0], W - stats.output_shape[1])
    try:
        from src import fits_file as fits
        cov_path = os.path.splitext(output_path)[0] + '_coverage.fits'
        hdu = fits.PrimaryHDU(coverage.astype(np.int16))
        hdu.header['NFRAMES'] = (len(final_indices), 'Frames in the stack')
        hdu.header['COMMENT'] = 'Frames covering each pixel (--full-field)'
        write_fits(hdu, cov_path)
        safe_print(f"  Coverage map: {os.path.basename(cov_path)}")
    except Exception as exc:
        _log.debug("coverage map not written: %s", exc)
    return out, rect


def _stack_wcs_in_header(args, header) -> bool:
    """True when ``_settle_stack_wcs`` put a celestial WCS on ``args._stack_wcs``
    and *header* (the output stack's) carries it. Lets --photometry and
    --field-check run on a session without an info.json solve (Seestar, DWARF,
    DSLR folders) without --plate-solve: the first sub was solved and mapped
    through the registration, which is Gaia-accurate on an S50 stack."""
    cards = getattr(args, '_stack_wcs', None)
    if not cards or header is None:
        return False
    try:
        return ('CTYPE1' in header and 'CTYPE2' in header
                and str(header['CTYPE1']).startswith('RA')
                and str(header['CTYPE2']).startswith('DEC'))
    except Exception:
        return False


def _settle_stack_wcs(args, lights: List[FrameInfo], final: List[FrameInfo],
                      shifts: List, transforms: List, top: int, left: int,
                      stacked_linear: np.ndarray, quiet: bool = False) -> None:
    """Put a correct WCS for the stack on ``args._stack_wcs`` (header cards).

    The info.json WCS describes the session's first sub; the stack is on the
    registration reference's grid, cropped. Written as-is it was ~58 px off on
    a real stack (0 of 42 Gaia stars within 2 px). Two steps: map that sub's
    WCS through its own registration transform and the crop
    (``session_info.stack_wcs_keywords``), then -- unless ``--no-wcs-refine`` --
    refine it with the local Gaia solver (``local_solve.solve_header``), which
    fetches missing index tiles only when the run is online. Runs right after
    Phase 3 so Phase 4's sky model, --photometry-timeseries and the output
    header all read the same WCS. Never raises.
    """
    args._stack_wcs_origin = (int(top), int(left))   # stack pixel -> reference grid
    from src import prefetch
    prefetch.join(args)             # the catalogue prefetch fills the caches read below
    si = getattr(args, '_session_info', None)
    has_si = si is not None and si.has_wcs
    if not has_si and not getattr(args, 'wcs_refine', True):
        return
    try:
        from src import fits_file as fits
        from src.session_info import map_wcs_keywords, stack_wcs_keywords
        from src.transparency import to_aligned_yx

        def _t(f):
            return str((f.header or {}).get('DATE-OBS') or ''), f.path
        first = min(lights, key=_t) if lights else None
        idx = {id(f): j for j, f in enumerate(final)}
        j = idx.get(id(first)) if first is not None else None
        exact = j is not None
        if j is None:
            j = min(range(len(final)), key=lambda k: _t(final[k])) if final else None
        scale = float(getattr(args, 'drizzle_scale', 1.0) or 1.0)
        tr = transforms[j] if (j is not None and transforms and j < len(transforms)) else None
        sh = shifts[j] if (j is not None and shifts and j < len(shifts)) else None

        def to_stack(yx):
            a = to_aligned_yx(yx, tr, sh)
            return (a - np.array([top, left], dtype=np.float64)) * scale

        if has_si:
            cards = stack_wcs_keywords(si, to_stack)
            source = "session info.json solve"
        else:
            # No session solve (Seestar, Dwarf, other capture apps): solve that
            # same sub from its header's pointing. The stack itself solves less
            # reliably (an S50 M101 stack failed in 120 s; its first sub took 0.4 s).
            cards = _solve_first_sub(first if exact else (final[j] if j is not None else None),
                                     args)
            _hint_src = cards.pop('_HINT', None) if cards else None
            if cards:
                cards = map_wcs_keywords(cards, to_stack)
                cards['WCSORIG'] = ('local_solve', 'WCS source: first sub solved, mapped to the stack')
            source = ("first sub solved from its header pointing," if _hint_src is None
                      else f"first sub solved around {_hint_src},")
        if not cards:
            return
        how = "mapped through the first sub's registration" if exact else \
            "mapped through the earliest accepted sub's registration (the first was rejected)"
        # a solved sub mapped through registration is already Gaia-accurate (0.03 px
        # mean offset on an S50 stack); the refine is for the approximate info.json solve
        if has_si and getattr(args, 'wcs_refine', True):
            from src.local_solve import solve_header
            hdr = fits.Header()
            for k, (v, c) in cards.items():
                hdr[k] = (v, c)
            lum = np.ascontiguousarray(stacked_linear.mean(axis=2), dtype=np.float32)
            if solve_header(lum, hdr, verbose=bool(getattr(args, 'verbose', False))):
                cards = {k: (hdr[k], hdr.comments[k]) for k in hdr.keys()
                         if k not in ('PLTSOLVD', 'PLTSOLVR')}
                how = (f"refined against Gaia ({hdr.get('PLTNSTAR')} stars, "
                       f"rms {hdr.get('PLTRMS')} px)")
            elif _session_wcs_misses_stars(lum, hdr, si, quiet=quiet):
                return
        args._stack_wcs = cards
        if not quiet:
            safe_print(f"  WCS: {source} {how}")
    except Exception as e:
        _log.debug("settling the stack WCS failed: %s", e)


def _track_known_asteroids(args, lights: List[FrameInfo], final: List[FrameInfo], shifts: List,
                           transforms: List, frames: np.ndarray, core: np.ndarray,
                           top: int, left: int) -> None:
    """``--field-check``: stack the aligned ``frames`` along the known asteroids' predicted
    paths, onto ``args._known_tracks``. Runs inside Phase 3, before the run's own
    ``_settle_stack_wcs``, so the common crop (``core``) is solved here on copies: a WCS
    rejected here must not change what the run itself decides."""
    from src import known_asteroids
    probe = copy.copy(args)
    probe._session_info = copy.copy(getattr(args, '_session_info', None))
    probe._stack_wcs = None
    _settle_stack_wcs(probe, lights, final, shifts, transforms, top, left, core, quiet=True)
    if not getattr(probe, '_stack_wcs', None):
        return
    args._known_tracks = known_asteroids.cut_tracks(args, frames, final, _stack_wcs_header(probe))


# Below this local_solve.header_wcs_agreement an unrefined session solve is for another part
# of the sky: Stephan's Quintet 2025-10-30 (pointed 5.4 deg off its info.json solve) 0.06,
# six correctly pointed stacks with the refine disabled 0.40-1.00.
SESSION_WCS_MIN_AGREEMENT = 0.2


def _session_wcs_misses_stars(lum: np.ndarray, hdr, si, quiet: bool = False) -> bool:
    """True (and the session WCS rejected on *si*) when the info.json solve, which the local
    solver could not refine, does not put the stack's bright stars on Gaia stars. Without the
    check every WCS step ran on the wrong sky: colour calibration fitted chance matches and
    --field-check listed every star as new. Undecidable (no index tiles) keeps the WCS."""
    from src.local_solve import WCS_CHECK_MAX_SHIFT_PX, header_wcs_agreement
    agree = header_wcs_agreement(lum, hdr, fetch=False)
    _log.debug("session WCS check: agreement %s", agree)
    if agree is None or agree >= SESSION_WCS_MIN_AGREEMENT:
        return False
    si.wcs_rejected = True
    if quiet:
        return True
    safe_print(f"  WARNING: the session's own plate solve (info.json) does not match the stars: "
               f"no shift of up to {WCS_CHECK_MAX_SHIFT_PX:.0f} px puts more than {agree:.0%} of "
               "the brightest on a Gaia star. "
               "The scope was probably pointed elsewhere; the stack gets no WCS, so colour "
               "calibration and the other sky-position steps are skipped.")
    return True


def _solve_first_sub(frame: Optional[FrameInfo], args) -> dict:
    """WCS cards for *frame*'s native grid from a local solve seeded by its
    header's pointing keywords; {} when it has none or the solve fails."""
    if frame is None:
        return {}
    from src.io_fits import load_frame
    from src.local_solve import hint_from_header, solve_raw_frame, solve_raw_frame_scale_search
    hdr = frame.header or {}
    hint = None
    if hint_from_header(hdr, (1, 1)) is None:
        hint = _target_solve_hint(hdr, args)
        if hint is None:
            return {}
    try:
        data, _ = load_frame(frame.path)
    except Exception as e:
        _log.debug("loading %s for a header solve failed: %s", frame.path, e)
        return {}
    verbose = bool(getattr(args, 'verbose', False))
    if hint is not None and not hint.scale:
        safe_print(f"  WCS: the frames have no pointing or optics; searching the plate scale "
                   f"around {hint.source}...")
        cards = solve_raw_frame_scale_search(data, hint.ra, hint.dec, verbose=verbose,
                                             source=hint.source) or {}
    else:
        cards = solve_raw_frame(data, hdr, verbose=verbose, hint=hint) or {}
    if hint is not None:
        if not cards:
            safe_print(f"  WCS: the frames have no pointing and the solve around {hint.source} "
                       f"failed: no Gaia colour calibration")
            return {}
        src = hint.source
        if not hint.scale:
            cd = np.array([[cards['CD1_1'][0], cards['CD1_2'][0]],
                           [cards['CD2_1'][0], cards['CD2_2'][0]]], dtype=np.float64)
            src += f' (plate scale found: {math.sqrt(abs(np.linalg.det(cd))) * 3600.0:.2f}"/px)'
        cards['_HINT'] = src                # for the log line; popped before use
    return cards


def _target_solve_hint(hdr, args):
    """A solve seed for frames without pointing keywords (Stellina, a DSLR): the inferred
    target's position (CDS Sesame) and a known instrument's plate scale; None without
    the position. The target may sit anywhere in the field, so the search covers most of
    a field width around it. Without a known instrument the hint has no scale and no
    radius: ``_solve_first_sub`` then searches the scale
    (``local_solve.solve_raw_frame_scale_search``)."""
    from src.local_solve import SolveHint, instrument_scale
    from src.target_inference import target_position
    scale = instrument_scale(hdr)
    name = getattr(args, '_inferred_target', None)
    if not name:
        return None
    pos = target_position(name)
    if pos is None:
        return None
    if scale is None:
        return SolveHint(pos[0], pos[1], source=f"{name}'s position")
    try:
        h, w = int(hdr.get('NAXIS2') or 0), int(hdr.get('NAXIS1') or 0)
    except (TypeError, ValueError):
        h = w = 0
    fov = scale * max(h, w, 1000) / 3600.0
    return SolveHint(pos[0], pos[1], search_radius=0.6 * fov, scale=scale, scale_tol=0.05,
                     source=f"{name}'s position")


def _summary_error_lines(errors: List[Tuple[str, str]], limit: int = 5) -> List[str]:
    """The run summary's error lines: frames that could not be processed, by name.

    An overexposed frame is a quality rejection, already counted under "Frames
    rejected"; listed here too, a clean Black Eye run ended in "Errors: 8"."""
    real = [(p, e) for p, e in errors if not str(e).startswith('overexposed')]
    if not real:
        return []
    lines = [f"  Errors: {len(real)} frame(s) could not be processed"]
    lines += [f"    - {os.path.basename(p)}: {e}" for p, e in real[:limit]]
    if len(real) > limit:
        lines.append(f"    ... and {len(real) - limit} more")
    return lines


def _linear_header(header, args, final, stats, shape, shifts, masters, dither_info,
                   merge_info) -> None:
    """Everything the linear output FITS records about itself."""
    populate_fits_header(
        header=header, frames=final, stats=stats, args=args,
        stacked_shape=shape, shifts=shifts,
        masters=masters, dither_info=dither_info,
        post_processed=False)
    _colcal_header(header, getattr(args, '_colcal_scales', None))
    if merge_info is not None:
        from src.merge import apply_merge_header
        apply_merge_header(header, merge_info)


def _save_linear_early(args, output_path: str, linear: np.ndarray, *header_args) -> None:
    """Write the finished linear stack before Phase 4, into the checkpoint folder: Phase 4 is
    the slowest and most memory-hungry phase, and a crash in it cost the whole stack. Not at
    ``output_path`` yet, so a run cancelled in Phase 4 leaves an earlier output alone. A
    failure here only costs the safety copy."""
    from src import fits_file as fits
    path = early_linear_path(output_path)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        hdu = fits.PrimaryHDU(np.transpose(linear, (2, 0, 1)).astype(np.float32))
        _linear_header(hdu.header, args, *header_args)
        write_fits(hdu, path)
        args._early_linear = path
    except Exception as exc:
        safe_print(f"  WARNING: could not save the linear stack before post-processing ({exc})")
        _log.debug("early linear stack not written", exc_info=True)


def _drop_early_linear(args) -> None:
    path, args._early_linear = getattr(args, '_early_linear', None), None
    if path:
        try:
            os.remove(path)
        except OSError:
            _log.debug("early linear stack not removed: %s", path, exc_info=True)


def _rescue_linear(args, output_path: str) -> None:
    """The run failed after Phase 3: make the linear stack saved before Phase 4 the output."""
    path, args._early_linear = getattr(args, '_early_linear', None), None
    if not path or not os.path.exists(path):
        return
    try:
        _replace_file(path, output_path)
        path = output_path
    except OSError:
        _log.debug("rescued stack stays at %s", path, exc_info=True)
    safe_print(f"\n  The run failed after stacking. The finished linear stack is saved, without a "
               f"preview: {path}\n  Post-process it with --from-stack, without stacking again.")


def stack_target(frames: List[FrameInfo], output_path: str, args: argparse.Namespace,
                 masters: Dict[str, Optional[np.ndarray]], stats: ProcessingStats) -> Optional[str]:
    """Phases 1-4 for one target; returns the path of the linear output FITS, or None when no
    frame could be stacked. When it fails after Phase 3 the linear stack is still written."""
    args._early_linear = None
    try:
        return _stack_target(frames, output_path, args, masters, stats)
    except (RunCancelled, KeyboardInterrupt):
        _drop_early_linear(args)
        raise
    except BaseException:
        _rescue_linear(args, output_path)
        raise


def _first_readable_light(lights: List[FrameInfo], args):
    """``(pixels, header, path)`` of the first light that can be read, which sets the run's
    frame size and Bayer pattern; None when none can. A damaged one before it stays in
    ``lights``: Phase 1 rejects it by name, like a damaged one further on."""
    reason = None
    for i, f in enumerate(lights):
        _check_cancel(args)
        try:
            data, hdr = load_frame(f.path)
            if data is None or data.size == 0:
                raise ValueError('no pixels')
        except MemoryError:
            raise
        except Exception as e:
            _log.debug("first light: %s not read", f.path, exc_info=True)
            reason = reason or f"{os.path.basename(f.path)}: {str(e) or type(e).__name__}"
            continue
        if i:
            safe_print(f"  WARNING: the first {'light' if i == 1 else f'{i} lights'} could not be "
                       f"read ({reason}); starting from {os.path.basename(f.path)}")
        return data, hdr, f.path
    safe_print(f"  ERROR: none of the {len(lights)} light frames could be read ({reason})")
    return None


def _stack_target(frames: List[FrameInfo], output_path: str, args: argparse.Namespace,
                  masters: Dict[str, Optional[np.ndarray]], stats: ProcessingStats) -> Optional[str]:
    lights = [f for f in frames if f.type == 'light']
    if not lights:
        print('  No light frames found for target')
        return None

    stats.total_frames = len(lights)
    n = len(lights)

    try:
        from src.ui_events import get_ui_events
        get_ui_events().set_run_info(
            target=getattr(args, '_inferred_target', None)
                   or os.path.basename(os.path.dirname(lights[0].path)),
            output=os.path.basename(output_path), n_frames=n)
    except Exception:
        _log.debug("stack_target: ignored error", exc_info=True)

    # Check for a checkpoint from a previous interrupted run
    resume_phase = 0
    # Bound here, not only inside Phase 3: a >=phase-3 checkpoint resume skips that
    # block, and the matched-filter step after Phase 4 reads both.
    want_matched_filter = getattr(args, 'matched_filter', False)
    psf_estimate = None
    ckpt_state: Optional[Dict] = None
    _sigma_out: dict = {}  # populated by run_stacking_phase when --uncertainty-map
    # --detail-check / --field-check: Phase 3 keeps the odd/even half-stacks and the mover
    # tracks for them (args._halves, args._moving_result); a stale pair from an earlier
    # target of the same run must not be read.
    args._halves = None
    args._halves_core = (0, 0)
    args._checkup_night = args._checkup_detail = None        # --checkup: this run's own reports
    args._moving_result = None
    args._want_halves = bool(getattr(args, 'detail_check', False)
                             or getattr(args, 'field_check', False))
    args._want_movers = bool(getattr(args, 'field_check', False))
    # --field-check: the field's known asteroids, asked for now (SkyBoT takes ~40 s) and
    # stacked along their predicted paths at the end of Phase 3 (src/known_asteroids.py)
    args._asteroid_query = args._known_tracks = None
    if getattr(args, 'field_check', False):
        from src import known_asteroids
        known_asteroids.start(args, lights)
    # --animate: Phase 3 keeps time-binned groups of the aligned frames (args._anim); the
    # comet's track (args._comet_info) or a mover track says where to look.
    args._anim = None
    args._comet_info = None
    args._want_anim = bool(getattr(args, 'animate', False))
    if args._want_anim and not getattr(args, 'comet_mode', False):
        args._want_movers = True
    # applies; defined unconditionally since Phase 3 (where it's normally set)
    # is skipped entirely on a >=phase-3 checkpoint resume below.
    # Settings/input fingerprint: taken before --auto or Phase 1 change args
    try:
        _ckpt_fp = stack_fingerprint(args, lights, calibration=frames)
    except Exception as _e:   # never let bookkeeping stop a run
        _log.debug("checkpoint fingerprint failed: %s", _e)
        _ckpt_fp = None
    if not getattr(args, 'no_resume', False):
        _ok, resume_phase, ckpt_state = can_resume(output_path, lights, _ckpt_fp)
        # Drizzle must re-run phase 3: the saved raw_stack.npy is at input
        # resolution, not the upscaled drizzle output.  Downgrade so stacking
        # is repeated with the correct drizzle pass.
        if resume_phase >= 3 and getattr(args, 'drizzle_scale', 1.0) > 1.0:
            resume_phase = 2
            safe_print("  Drizzle requested — phase 3 checkpoint skipped; stacking will re-run")

    # Load session info (info.json written by capture app)
    from src.session_info import load_session_info
    _directory = getattr(args, '_input_directory', None)
    if not isinstance(_directory, (str, os.PathLike)):
        _directory = getattr(args, 'directory', None)
    if not isinstance(_directory, (str, os.PathLike)):
        _directory = os.path.dirname(output_path)
    _session_info = load_session_info(_directory)
    args._session_info = _session_info
    args._session_bayer = _session_info.bayer if _session_info else None
    if _session_info:
        _si_parts = ["  Session info (info.json):"]
        if _session_info.object_name:
            _si_parts.append(f"object={_session_info.object_name!r}")
        if _session_info.bayer:
            _si_parts.append(f"bayer={_session_info.bayer}")
        if _session_info.has_wcs:
            _si_parts.append("WCS=yes")
        if _session_info.has_gps:
            _si_parts.append("GPS=yes")
        safe_print("  ".join(_si_parts))
    else:
        safe_print(f"  Session info: no info.json found in {os.path.basename(_directory)!r}")

    # Camera profile (src/camera_profile.py): the model's measured gain -- the Origin's
    # FITS EGAIN is ~4.7x off -- checked on two of this session's lights when
    # photometry will use it.
    try:
        from src.camera_profile import resolve_camera
        resolve_camera(lights, args, verify=bool(getattr(args, 'photometry', False)
                                                 or getattr(args, 'photometry_timeseries', False)))
    except Exception as _ce:
        args._camera = None
        _log.debug("camera profile failed: %s", _ce)

    # Probe first frame for dimensions
    _first = _first_readable_light(lights, args)
    if _first is None:
        return None
    first_data, first_hdr, first_path = _first
    del _first
    if first_hdr.get('_ADU_SCALE'):
        safe_print("  Frames stored as 0..1 values: put on the 0..65535 scale")
    from src.io_fits import mono_reason
    _mono_why = mono_reason(first_hdr)
    if _mono_why and first_data.ndim == 3 and os.path.splitext(
            first_path)[1].lower() not in ('.ser', '.xisf'):
        _flt = first_hdr.get('FILTER')
        if first_hdr.get('_MONO_FROM') == 'flag':
            safe_print("  Monochrome frames (--mono): read as greyscale, not debayered")
        elif _mono_why == 'filter':
            _src = (f"filter '{_flt}' from the folder name" if first_hdr.get('_FILTER_FROM') == 'folder'
                    else f"FILTER='{_flt}'")
            safe_print(f"  Monochrome frames: no BAYERPAT, {_src} (not debayered). For a colour "
                       "camera set BAYERPAT in the FITS headers (or a .json sidecar's bayerPattern)")
        elif _mono_why == 'camera':
            from src.camera_profile import without_serial
            _cam = without_serial(first_hdr.get('INSTRUME') or first_hdr.get('CAMERA'))
            safe_print(f"  Monochrome frames: no BAYERPAT, mono camera '{_cam}' (not debayered)")
    if first_data.ndim == 2:
        _probe_bayer = first_hdr.get('BAYERPAT',
                                     first_hdr.get('COLORTYP', args._session_bayer or 'RGGB'))
        # Resolve the Bayer row-orientation once for the whole session (on the
        # reference/first frame) rather than re-running detection on every
        # frame -- avoids per-frame noise flipping the decision inconsistently
        # within one session. All per-frame debayer call sites use this
        # resolved args._session_bayer directly instead of re-detecting.
        if getattr(args, 'bayer_autodetect', True):
            _probe_bayer = autodetect_bayer_orientation(first_data, _probe_bayer)
        args._session_bayer = _probe_bayer
        first_rgb = debayer(first_data, pattern=_probe_bayer, method=args.debayer_method)
        H_rgb, W_rgb, C = first_rgb.shape
    else:
        H_rgb, W_rgb = first_data.shape[:2]
        C = first_data.shape[2] if first_data.ndim == 3 else 1
    del first_data

    rejected_reasons: dict = {}

    if resume_phase >= 3:
        # ======================================================================
        # PHASE 3 RESUME: load saved raw stack, skip phases 1-3 entirely
        # ======================================================================
        print_phase(3, "Stacking (resumed from checkpoint — loading saved raw stack)")
        stacked = load_raw_stack(output_path)
        if stacked is None:
            safe_print("  WARNING: raw_stack.npy missing — falling back to phase 2 resume")
            resume_phase = 2

        if resume_phase >= 3:
            final = restore_frame_state(lights, ckpt_state, output_path)
            _lights_index = {f.path: i for i, f in enumerate(lights)}
            final_indices = [_lights_index[f.path] for f in final if f.path in _lights_index]
            shifts = [tuple(s) for s in ckpt_state.get('shifts', [[0.0, 0.0]] * len(final))]
            transforms = [None] * len(final)
            dither_info = ckpt_state.get('dither_info', {})
            crop = ckpt_state.get('crop', [0, stacked.shape[0], 0, stacked.shape[1]])
            top, bottom, left, right = [int(v) for v in crop]
            fits_stacked = stacked.copy()
            H, W, C = stacked.shape
            stats.accepted_frames = len(final)
            stats.rejected_frames = n - len(final)

            # Auto-advisor must also run on resume: phases 1-3 are skipped here,
            # so without this the galaxy/nebula presets (SCNR, photometric
            # calibration, deconvolution) never get applied and post-processing
            # runs with bare CLI defaults — reintroducing colour casts.
            # Recover the metadata prior (folder/header/session) locally so the
            # classifier matches a fresh run; skip Simbad to avoid a network hit.
            _infer_target_and_advise(final, args, _directory, use_simbad=False)
            # No transforms on a phase-3 resume: shifts only, then the Gaia refine
            _settle_stack_wcs(args, lights, final, shifts, [None] * len(final),
                              top, left, stacked)

            if getattr(args, 'photometry_timeseries', False):
                safe_print("\n  NOTE: --photometry-timeseries needs the registered "
                           "frames in memory (Phase 1-3); it is skipped on a "
                           "checkpoint-resume run. Re-run without resuming to get "
                           "light curves.")

    if resume_phase < 3:
        # ======================================================================
        # PHASES 1-3: Normal path (requires memmap)
        # ======================================================================
        mm_mgr = _MemmapManager(getattr(args, 'frame_store', 'auto'))
        rgb_shape = (n, H_rgb, W_rgb, C)
        lum_shape = (n, H_rgb, W_rgb)
        bytes_needed = (n * H_rgb * W_rgb * C * 4) + (n * H_rgb * W_rgb * 4)
        try:
            tmpdir = tempfile.gettempdir()
            _, _, free_bytes = shutil.disk_usage(tmpdir)
            if free_bytes < bytes_needed:
                safe_print(f"  WARNING: temp dir may lack space for memmaps: "
                           f"need ~{bytes_needed / 1e9:.2f} GB, "
                           f"{free_bytes / 1e9:.2f} GB free in {tmpdir}")
        except Exception:
            _log.debug("stack_target: ignored error", exc_info=True)
        # RAM (shared memory: Phase 1's worker processes write into these) when it
        # fits beside what the workers themselves will use, temp file otherwise
        _p1_reserve_mb = (os.cpu_count() or 4) * (H_rgb * W_rgb * 4 * 9 / 1e6 + 200)
        _compress_phase1 = getattr(args, 'compress_phase1', None)
        if _compress_phase1 is None:
            _compress_phase1, _why = mm_mgr.store.phase1_compression_decision(
                bytes_needed, _p1_reserve_mb)
            if _compress_phase1 is None:
                safe_print(f"  Phase 1 compression: auto disabled ({_why})")
            elif _compress_phase1:
                try:
                    from src.frame_store import _require_native_compressor
                    _require_native_compressor()
                except RuntimeError as exc:
                    safe_print(f"  NOTE: Phase 1 compression would reduce memory pressure, "
                               f"but is unavailable ({exc}); using uncompressed disk frames")
                    _compress_phase1 = False
                else:
                    safe_print(f"  Phase 1 compression: auto enabled ({_why})")
            else:
                safe_print(f"  Phase 1 compression: auto disabled ({_why})")
        else:
            _compress_phase1 = bool(_compress_phase1)
        # (auto: these prefer the temp file -- see src/frame_store.py for why)
        mem_rgb, mm_rgb_path = mm_mgr.store.create('stack_rgb_', 'float32', rgb_shape,
                                                   shared=True, reserve_mb=_p1_reserve_mb,
                                                   prefer='disk',
                                                   compressed=_compress_phase1, frames_ok=True)
        mem_lum, mm_lum_path = mm_mgr.store.create('stack_lum_', 'float32', lum_shape,
                                                   shared=True, reserve_mb=_p1_reserve_mb,
                                                   prefer='disk',
                                                   compressed=_compress_phase1, frames_ok=True)
        from src.frame_store import announce as _announce_store
        _announce_store(mm_mgr.store)
        cached_lums: list = [None] * n

        try:
            # Resolve the cosmic-ray-rejection tri-state (None = auto).
            # With >= 20 frames and a rejection-based combine, per-pixel stack
            # rejection removes cosmic rays on its own. Otherwise (few frames,
            # mean, drizzle -- no per-pixel rejection) they need removing per
            # frame, and auto uses the cheap mosaic spike rejector
            # (--spike-reject, ~0.17 s/frame, before the debayer smears them)
            # rather than L.A.Cosmic (~1 s/frame on the debayered frame);
            # --cosmic-ray-rejection still asks for L.A.Cosmic explicitly.
            #
            # History: lacosmic was once kept on for >= 25 s subs because it
            # "cut stacked noise 11-16%". That was its fixed noise model (gain
            # 1, RN 6.5 -> ~140 ADU against a real ~960) median-smoothing ~22%
            # of all pixels; on Sunflower it lowered noise to x0.83 at +6.7%
            # star width, where a plain Gaussian blur gives the same x0.83 at
            # +4%. With the noise measured per frame it replaces ~550 px/frame
            # and changes neither noise nor star width -- so that rule went.
            if getattr(args, 'cosmic_ray_rejection', None) is None:
                _method = getattr(args, 'stack_method', 'auto')
                _drizzling = float(getattr(args, 'drizzle_scale', 1.0) or 1.0) > 1.0
                args.cosmic_ray_rejection = False
                if n >= 20 and _method != 'mean' and not _drizzling:
                    safe_print(f"  NOTE: per-frame cosmic-ray rejection skipped: {n} frames "
                               f"with rejection stacking remove them per pixel "
                               f"(force with --cosmic-ray-rejection or --spike-reject)")
                elif not getattr(args, 'spike_reject', False):
                    args.spike_reject = True
                    _why = ('drizzle' if _drizzling else 'mean stacking'
                            if _method == 'mean' else f'only {n} frames')
                    safe_print(f"  NOTE: {_why} -- removing cosmic-ray spikes per frame "
                               f"(--spike-reject; --cosmic-ray-rejection for L.A.Cosmic)")

            # ======================================================================
            # PHASE 1: Process & Analyse
            # ======================================================================
            if resume_phase >= 1:
                print_phase(1, "Processing & Quality Analysis (resumed from checkpoint)")
                final = restore_frame_state(lights, ckpt_state, output_path)
                _lights_index = {id(f): i for i, f in enumerate(lights)}
                final_indices = [_lights_index[id(f)] for f in final]
                stats.accepted_frames = len(final)
                stats.rejected_frames = n - len(final)
                safe_print(f"  Restored {len(final)}/{n} accepted frames — "
                           f"reloading pixel data (skipping quality analysis)...")
                _lost = reload_accepted_frames(final, final_indices, masters, args,
                                               mem_rgb, mem_lum, cached_lums,
                                               mm_rgb_path=mm_rgb_path,
                                               mm_lum_path=mm_lum_path,
                                               rgb_shape=rgb_shape,
                                               lum_shape=lum_shape)
                if _lost:
                    for _j, _why in _lost.items():
                        final[_j].accepted = False
                        rejected_reasons[final[_j].path] = f"could not be reloaded: {_why}"
                        stats.add_error(final[_j].path, _why)
                    _kept = [j for j in range(len(final)) if j not in _lost]
                    final = [final[j] for j in _kept]
                    final_indices = [final_indices[j] for j in _kept]
                    stats.accepted_frames = len(final)
                    stats.rejected_frames = n - len(final)
                    safe_print(f"  WARNING: {len(_lost)} frame(s) could not be reloaded and are "
                               f"left out of the stack")
                    if resume_phase >= 2:
                        # the saved shifts, transforms and fields are lists over the old set
                        safe_print("  Registering the others again")
                        resume_phase = 1
                stats.quality_time = 0.0
                # Same sequence as the fresh path and the phase-3 resume:
                # without it a run resumed at phase 1 or 2 registered, stacked
                # and post-processed with bare CLI defaults (no --auto presets).
                _infer_target_and_advise(final, args, _directory, use_simbad=False)
            else:
                print_phase(1, "Processing & Quality Analysis")
                phase_start = time.time()
                try:
                    _prefetched = _prefetch_session_lookups(
                        lights, args, _directory, use_simbad=not getattr(args, 'offline', False))
                except Exception:
                    _prefetched = None

                execute_frame_processing(
                    lights, masters, args,
                    mem_rgb, mem_lum, mm_rgb_path, mm_lum_path,
                    cached_lums, rgb_shape, lum_shape,
                    rejected_reasons, stats)

                final = quality_gate(lights, args, rejected_reasons, stats)
                # The desktop app can pause here for the user to look at the per-frame
                # graph and drop frames; nothing has been registered yet.
                final = apply_frame_review(final, lights, rejected_reasons, stats,
                                           getattr(args, '_review_hook', None))
                stats.quality_time = time.time() - phase_start

                if not final:
                    print(f'\n  ERROR: All {n} frames rejected!')
                    if rejected_reasons:
                        print('  Rejection reasons:')
                        for path, reason in list(rejected_reasons.items())[:10]:
                            print(f'    - {os.path.basename(path)}: {reason}')
                    mm_mgr.cleanup()
                    return None

                _lights_index = {id(f): i for i, f in enumerate(lights)}
                final_indices = [_lights_index[id(f)] for f in final]

                _complete_accepted_quality_metrics(final, final_indices, mem_lum, args)

                # Free rejected frames' luminance — they are never needed again.
                accepted_set = set(final_indices)
                for _i in range(len(cached_lums)):
                    if _i not in accepted_set:
                        cached_lums[_i] = None

                # If the remaining cache would consume more than half of available
                # RAM, release it entirely and let registration read from the
                # mem_lum memmap instead (slightly slower, no RAM cost).
                try:
                    import psutil
                    _cache_bytes = sum(
                        a.nbytes for a in cached_lums if a is not None)
                    _avail_bytes = psutil.virtual_memory().available
                    if _cache_bytes > _avail_bytes * 0.5:
                        safe_print(
                            f"  NOTE: luminance cache ({_cache_bytes / 1e9:.1f} GB) "
                            f"exceeds 50 % of available RAM "
                            f"({_avail_bytes / 1e9:.1f} GB) — "
                            f"releasing cache; registration will read from disk")
                        for _i in range(len(cached_lums)):
                            cached_lums[_i] = None
                except Exception:
                    _log.debug("stack_target: ignored error", exc_info=True)

                # Quality metrics CSV export
                if getattr(args, 'quality_report', None):
                    _write_quality_report(lights, rejected_reasons, args.quality_report)

                # Per-frame JPEG export
                if getattr(args, 'export_frames_dir', None):
                    _export_frame_jpegs(final, final_indices, mem_rgb,
                                        args.export_frames_dir, args)

                # Save checkpoint after phase 1
                save_checkpoint(output_path, phase=1, lights=lights, final=final, stats=stats,
                                fingerprint=_ckpt_fp)

                # Target inference + auto-advisor.
                _infer_target_and_advise(
                    final, args, _directory,
                    use_simbad=not getattr(args, 'offline', False), prefetched=_prefetched)

            if not final:
                print('\n  ERROR: No accepted frames after checkpoint restore!')
                mm_mgr.cleanup()
                return None

            # ======================================================================
            # PHASE 2: Registration
            # ======================================================================
            _compute_patch_scores_if_needed(final, final_indices, mem_lum, args)
            H, W = H_rgb, W_rgb

            if resume_phase >= 2:
                print_phase(2, "Registration (resumed from checkpoint)")
                shifts = [tuple(s) for s in ckpt_state.get('shifts', [[0.0, 0.0]] * len(final))]
                transforms = load_transforms(output_path, len(final))
                n_affine = sum(1 for t in transforms if t is not None)
                dither_info = ckpt_state.get('dither_info', {})
                # Displacement fields (--elastic-registration) and patch quality
                # maps (--patch-registration) are ndarray lists saved separately
                # as .npz (JSON can't hold them); restore so phase-3 stacking
                # reproduces the uninterrupted result rather than silently
                # dropping the elastic/patch-weighted correction.
                _df = load_field_list(output_path, 'displacement_fields', len(final))
                if _df is not None:
                    dither_info['displacement_fields'] = _df
                _qm = load_field_list(output_path, 'quality_maps', len(final))
                if _qm is not None:
                    dither_info['quality_maps'] = _qm
                n_disp = sum(1 for d in (_df or []) if d is not None)
                safe_print(f"  Restored {len(shifts)} frame shifts"
                           + (f", {n_affine} affine transforms" if n_affine else "")
                           + (f", {n_disp} displacement fields" if n_disp else "")
                           + " from checkpoint")
                stats.registration_time = 0.0
                del cached_lums
                # Comet mode registers a second pass against the reference frame, so
                # it needs best_idx / ref_lum even when registration was restored --
                # without them a resumed comet session died with an UnboundLocalError.
                best_idx, ref_lum = _reference_from_registration(
                    final, final_indices, shifts, transforms, mem_lum)
                best = lights[best_idx]
            else:
                print_phase(2, "Registration")
                phase_start = time.time()

                # Reference frame selection: alignment-centrality scoring
                # (does a cheap pyramid pass, then blends quality + centrality).
                # Falls back to pure quality if --no-alignment-centrality is set.
                pyramid_shifts = None
                if getattr(args, 'no_alignment_centrality', False):
                    best = max(final, key=lambda x: x.metrics.get('score', 0))
                    best_idx = lights.index(best)
                else:
                    best, best_idx, pyramid_shifts = select_reference_frame(
                        final, final_indices, mem_lum,
                        cached_lums=cached_lums,
                        cancel_event=getattr(args, '_cancel_event', None),
                    )

                print(f"  Reference frame: {os.path.basename(best.path)} "
                      f"(score={best.metrics.get('score', 0):.1f})")

                ref_lum = np.array(mem_lum[best_idx])
                if args.verbose:
                    print(f'  Reference luminance: min={np.min(ref_lum):.1f}, '
                          f'max={np.max(ref_lum):.1f}, mean={np.mean(ref_lum):.1f}, '
                          f'std={np.std(ref_lum):.1f}')

                shifts, transforms, dither_info, final, final_indices = run_registration_phase(
                    final, final_indices, best, best_idx,
                    ref_lum, mem_lum, cached_lums, H, W, args, stats,
                    pyramid_shifts=pyramid_shifts)

                # The post-registration residual check (--reg-residual-reject)
                # can drop frames here, on top of Phase 1's quality gate --
                # keep the frame counts the summary reports in sync.
                stats.accepted_frames = len(final)
                stats.rejected_frames = stats.total_frames - len(final)

                stats.registration_time = time.time() - phase_start
                del cached_lums

                save_checkpoint(output_path, phase=2, lights=lights, final=final,
                                shifts=shifts, transforms=transforms,
                                dither_info=dither_info, stats=stats,
                                fingerprint=_ckpt_fp)

            if getattr(args, 'frame_report', False):
                from src.frame_report import emit_frame_report
                emit_frame_report(lights, rejected_reasons, final, args, output_path)

            # Resolve 'auto' and legacy --winsorize shorthand
            if args.stack_method == 'auto':
                if len(final) < 8:
                    args.stack_method = 'percentile'
                    safe_print("    Auto-selected percentile clipping (<8 frames)")
                else:
                    args.stack_method = 'sigma_clip'
                    safe_print(f"    Auto-selected sigma_clip ({len(final)} frames)")
            elif getattr(args, 'winsorize', False) and args.stack_method not in ('winsorized',):
                args.stack_method = 'winsorized'

            # ======================================================================
            # PHASE 3: Stacking
            # ======================================================================
            print_phase(3, "Stacking")
            phase_start = time.time()
            phase3_timings: Dict[str, float] = {}
            _t_psf_setup = time.perf_counter()

            quality_maps = dither_info.pop('quality_maps', None)
            displacement_fields = dither_info.pop('displacement_fields', None)

            psf_kernel_table = None
            psf_estimate = None
            drizzle_scale_val = getattr(args, 'drizzle_scale', 1.0)
            want_psf_kernel = (getattr(args, 'drizzle_kernel', 'lanczos3') == 'psf'
                               and drizzle_scale_val > 1.0)
            want_ibp = (int(getattr(args, 'super_res_iters', 0) or 0) > 0
                       and drizzle_scale_val > 1.0)
            want_matched_filter = getattr(args, 'matched_filter', False)
            def _psf_fallback_suffix() -> str:
                return (f"{'--drizzle-kernel psf falls back to lanczos3' if want_psf_kernel else ''}"
                        f"{'; ' if want_psf_kernel and want_ibp else ''}"
                        f"{'--super-res-iters skipped' if want_ibp else ''}")

            if want_psf_kernel or want_ibp or want_matched_filter:
                try:
                    from src.models import Config as _Config
                    from src.psf_deconvolution import estimate_psf
                    from src.stacking import build_drizzle_psf_table
                    star_positions = best.metrics.get('_star_sources') if best.metrics else None
                    psf_estimate, psf_fwhm = estimate_psf(ref_lum, star_positions)
                    if psf_estimate is not None:
                        safe_print(f"  PSF estimate: FWHM={psf_fwhm:.2f}px "
                                   f"(used by{' --drizzle-kernel psf' if want_psf_kernel else ''}"
                                   f"{' and' if want_psf_kernel and want_ibp else ''}"
                                   f"{' --super-res-iters' if want_ibp else ''}"
                                   f"{' --matched-filter' if want_matched_filter else ''})")
                        if want_psf_kernel:
                            wiener_k = getattr(args, 'drizzle_psf_wiener_k',
                                               _Config.DRIZZLE_PSF_WIENER_K)
                            psf_table, psf_halo = build_drizzle_psf_table(
                                psf_estimate, wiener_k=wiener_k)
                            psf_kernel_table = (psf_table, psf_halo, _Config.DRIZZLE_PSF_PHASES)
                            safe_print(f"    drizzle kernel: {2 * psf_halo + 1}x{2 * psf_halo + 1} "
                                      f"taps, wiener_k={wiener_k:.3f}")
                    else:
                        safe_print("  PSF estimation failed (too few reference stars) -- "
                                   f"{_psf_fallback_suffix()}")
                except Exception as exc:
                    safe_print(f"  PSF estimation failed ({exc}) -- {_psf_fallback_suffix()}")

            if getattr(args, 'drizzle_kernel', 'lanczos3') == 'magic' and drizzle_scale_val > 1.0:
                from src.models import Config as _Config
                from src.stacking import build_magic_kernel_table
                magic_table, magic_halo = build_magic_kernel_table(phases=_Config.DRIZZLE_PSF_PHASES)
                psf_kernel_table = (magic_table, magic_halo, _Config.DRIZZLE_PSF_PHASES)
                safe_print(f"  drizzle kernel: Magic Kernel (base, not Sharp), "
                          f"{2 * magic_halo + 1}x{2 * magic_halo + 1} taps")

            phase3_timings['psf_setup'] = time.perf_counter() - _t_psf_setup
            stacked, fits_stacked, top, bottom, left, right = run_stacking_phase(
                final, final_indices, mem_rgb,
                shifts, transforms, H, W, C, args, stats,
                quality_maps=quality_maps,
                displacement_fields=displacement_fields,
                psf_kernel_table=psf_kernel_table,
                psf=psf_estimate,
                sigma_out=_sigma_out,
                imagemm_output=output_path,
                phase_timings=phase3_timings,
                track_known=(lambda frames, core, r0, c0: _track_known_asteroids(
                    args, lights, final, shifts, transforms, frames, core, r0, c0))
                if getattr(args, '_asteroid_query', None) is not None else None)

            if getattr(args, 'full_field', None):
                _t_full_field = time.perf_counter()
                _ff = _apply_full_field(args, stacked, final, final_indices, mem_rgb, shifts,
                                        transforms, displacement_fields, H, W, C,
                                        (top, bottom, left, right), output_path, stats)
                phase3_timings['full_field'] = time.perf_counter() - _t_full_field
                if _ff is not None:
                    _core_tl = (top, left)
                    stacked, (top, bottom, left, right) = _ff
                    fits_stacked = stacked.copy()
                    # the half-stacks cover the common crop, now inside the extended field
                    args._halves_core = (_core_tl[0] - top, _core_tl[1] - left)

            stats.stacking_time = time.time() - phase_start
            _print_stacking_breakdown(phase3_timings, stats.stacking_time)

            if getattr(args, 'dither_report', False):
                from src.dither_report import run_dither_report
                run_dither_report(shifts, output_path,
                                  drizzle_scale=getattr(args, 'drizzle_scale', 1.0))

            # Save blink comparator frames (before memmap cleanup)
            if getattr(args, 'keep_intermediates', False):
                _save_blink_frames(final, final_indices, mem_rgb, shifts, transforms,
                                   top, bottom, left, right, output_path)

            # The stack's WCS, before anything below (time-series photometry,
            # Phase 4's sky model, the output header) reads it.
            _settle_stack_wcs(args, lights, final, shifts, transforms, top, left, fits_stacked)

            # Shot-noise model for photometry's error bars, measured on the processed
            # frames while they are still in mem_rgb (src/noise_model.py): the FITS
            # EGAIN of Origin data is ~5x off and the stack carries no gain at all.
            if ((getattr(args, 'photometry', False) or getattr(args, 'photometry_timeseries', False))
                    and getattr(args, '_session_bayer', None)
                    and getattr(args, 'debayer_method', 'rcd') in ('rcd', 'malvar')):
                try:
                    from src.noise_model import format_noise_model, measure_noise_model
                    _g, _src, _ped = _raw_gain_for_noise_model(args, lights, masters)
                    _nm = (measure_noise_model(mem_rgb, final_indices, [f.path for f in final],
                                               args._session_bayer, _g, _ped,
                                               min_signal=_noise_model_min_signal(args))
                           if _g is not None else None)
                    if _nm is not None:
                        args._noise_model_k = [float(v) for v in _nm['k']]
                        safe_print(format_noise_model(_nm, _src))
                    # correlated-noise factor of aperture sums, for the stack's photometry
                    # (the aligned frames are gone by then): two aligned middle frames
                    if len(final_indices) >= 2:
                        from src.noise_model import temporal_noise
                        from src.registration import apply_transform as _at
                        _m = len(final_indices) // 2
                        _pair = [np.asarray(_at(np.asarray(mem_rgb[final_indices[i]], np.float32),
                                                shift=shifts[i], transform=transforms[i],
                                                crop=(top, bottom, left, right)), np.float32)
                                 for i in (_m - 1, _m)]
                        _, _rs = temporal_noise(_pair[0], _pair[1])
                        if _rs:
                            args._noise_corr_R = {int(b): [float(v) for v in r] for b, r in _rs.items()}
                except Exception as _nme:
                    _log.debug("noise model failed: %s", _nme)

            # Per-frame differential light curves (needs the registered frames
            # still in mem_rgb, so it runs here rather than in the post-output
            # section; uses the session info.json WCS).
            if getattr(args, 'photometry_timeseries', False):
                safe_print("\n  Time-series photometry (per-frame light curves)...")
                _ts_start = time.time()
                try:
                    from src.photometry_timeseries import format_timeseries_summary, run_timeseries_photometry
                    _ts = run_timeseries_photometry(
                        final, final_indices, mem_rgb, shifts, transforms,
                        displacement_fields, (top, bottom, left, right),
                        fits_stacked, getattr(args, '_session_info', None),
                        args, output_path)
                    if _ts is not None:
                        safe_print(format_timeseries_summary(_ts))
                        safe_print(f"  Time-series photometry "
                                   f"({format_time(time.time() - _ts_start)})")
                        if getattr(args, 'lightcurve_analysis', False):
                            from src.lightcurve_analysis import analyze_lightcurves, format_analysis_summary
                            _base = os.path.splitext(output_path)[0]
                            _la = analyze_lightcurves(
                                _base + '_lightcurves.csv', _base + '_lightcurve_stats.csv',
                                _base + '_lightcurve_analysis.csv')
                            if _la is not None:
                                safe_print(format_analysis_summary(_la))
                            else:
                                safe_print("  Light-curve analysis: no light curve had enough "
                                           "points")
                        if getattr(args, 'aavso_report', False):
                            from src.aavso_report import format_summary, write_aavso_report
                            from src.utils import header_get_first
                            _exp = header_get_first(getattr(final[0], 'header', {}) or {},
                                                    ("EXPTIME", "EXPOSURE"), cast=float) if final else None
                            _av = write_aavso_report(args, output_path, _ts["wcs_header"], float(_exp or 0.0))
                            safe_print(format_summary(_av, _av.get("path")))
                    elif getattr(args, '_stack_wcs', None) is None:
                        safe_print("  Time-series photometry: skipped -- the stack has no WCS "
                                   "(no session solve, and the first sub did not solve from "
                                   "its header pointing)")
                except Exception as e:
                    safe_print(f"  WARNING: time-series photometry failed: {e}")

            # Double-star position angle and separation on every registered frame
            # (needs the registered frames in mem_rgb, like the light curves above).
            if getattr(args, 'double_star', None):
                safe_print("\n  Double-star measurement...")
                try:
                    if str(args.double_star).strip().lower() == 'all':
                        from src.double_star_survey import format_summary as _ds_format
                        from src.double_star_survey import run_survey as _ds_run
                    else:
                        from src.double_star import format_summary as _ds_format
                        from src.double_star import run_double_star as _ds_run
                    _ds = _ds_run(
                        final, final_indices, mem_rgb, shifts, transforms,
                        displacement_fields, (top, bottom, left, right),
                        fits_stacked, getattr(args, '_session_info', None),
                        args, output_path)
                    if _ds is not None:
                        safe_print(_ds_format(_ds))
                except RunCancelled:
                    raise
                except Exception as e:
                    safe_print(f"  WARNING: double-star measurement failed: {e}")

            # Session diagnostics: drift, rotation, focus trend, transparency.
            if getattr(args, 'session_report', False):
                try:
                    from src.session_report import write_session_report
                    _sr = write_session_report(final, shifts, transforms, output_path,
                                               n_rejected=stats.rejected_frames,
                                               shape_hw=(H, W))
                    if _sr is not None:
                        args._checkup_night = _sr
                        safe_print("\n  Session report:")
                        for _ln in _sr['lines']:
                            safe_print(f"    {_ln}")
                        safe_print(f"    -> {os.path.basename(_sr['png'] or _sr['csv'] or '')}")
                except Exception as e:
                    safe_print(f"  WARNING: session report failed: {e}")

            # Comet stacking: second pass aligned on comet nucleus
            _measure_comet = bool(getattr(args, 'comet_measure', False))
            if getattr(args, 'comet_mode', False) or _measure_comet:
                if getattr(args, 'comet_mode', False):
                    print_phase(3, "Comet Stacking (nucleus-aligned pass)")
                elif not getattr(args, 'comet_designation', None):
                    from src.target_inference import horizons_designation
                    args.comet_designation = horizons_designation(getattr(args, '_inferred_comet', None))
                from src.registration import run_comet_registration_phase
                comet_shifts, comet_transforms, comet_dither_info = run_comet_registration_phase(
                    final, final_indices, best_idx,
                    ref_lum, mem_lum, args,
                    star_shifts=shifts, star_transforms=transforms)
            if _measure_comet:
                safe_print("\n  Comet measurement...")
                try:
                    from src.comet_measure import format_summary as _cm_format
                    from src.comet_measure import run_comet_measure
                    _cm = run_comet_measure(
                        final, final_indices, mem_rgb, shifts, transforms,
                        displacement_fields, (top, bottom, left, right),
                        fits_stacked, getattr(args, '_session_info', None),
                        args, output_path, comet_dither_info)
                    if _cm is not None:
                        safe_print(_cm_format(_cm))
                except RunCancelled:
                    raise
                except Exception as e:
                    safe_print(f"  WARNING: comet measurement failed: {e}")
                    _log.debug("comet measurement failed", exc_info=True)
            if getattr(args, 'comet_mode', False) and comet_dither_info.get('found', True):
                args._comet_info = {'nucleus_aligned': comet_dither_info.get('nucleus_aligned'),
                                    'track': comet_dither_info.get('track'),
                                    'crop_top_left': (top, left)}
                comet_stacked, _, ct, cb, cl, cr = run_stacking_phase(
                    final, final_indices, mem_rgb,
                    comet_shifts, comet_transforms, H, W, C, args, stats)
                comet_out = os.path.splitext(output_path)[0] + '_comet.fits'
                from src import fits_file as _cfits
                comet_hdu = _cfits.PrimaryHDU(
                    data=np.transpose(comet_stacked.astype(np.float32), (2, 0, 1))
                )
                comet_hdu.header['COMET'] = (True, 'Nucleus-aligned comet stack')
                comet_hdu.header['CREATOR'] = 'originstack.py comet_mode'
                write_fits(comet_hdu, comet_out)
                comet_prev = os.path.splitext(comet_out)[0] + '.jpg'
                save_preview_rgb(comet_stacked, comet_prev,
                                 **preview_stretch_kw(args))
                safe_print(f"  Comet stack: {os.path.basename(comet_out)}")

                # Blend star-aligned and comet-aligned stacks into a composite. Each
                # pass has its own common crop, so the two stacks differ in shape
                # (2013x3031 vs 2022x3032 on a real SWAN session); both sit on the
                # reference frame's grid, so cut both to the shared rectangle.
                from src.stacking import blend_comet_star_stacks
                _star_c, _comet_c = _shared_crop(stacked, (top, bottom, left, right),
                                                 comet_stacked, (ct, cb, cl, cr))
                tail_pa = comet_dither_info.get('tail_pa_deg', None)
                _nuc = comet_dither_info.get('nucleus_aligned')
                if _nuc is not None:
                    _nuc = (_nuc[0] - max(top, ct), _nuc[1] - max(left, cl))
                blended = blend_comet_star_stacks(_star_c, _comet_c,
                                                  track=comet_dither_info.get('track'),
                                                  nucleus=_nuc)
                blended_out = os.path.splitext(output_path)[0] + '_comet_blended.fits'
                blended_hdu = _cfits.PrimaryHDU(
                    data=np.transpose(blended.astype(np.float32), (2, 0, 1))
                )
                blended_hdu.header['COMET'] = (True, 'Blended comet+star stack')
                blended_hdu.header['CREATOR'] = 'originstack.py comet_mode'
                if tail_pa is not None:
                    blended_hdu.header['TAIL_PA'] = (round(tail_pa, 1), 'Estimated tail PA (deg)')
                write_fits(blended_hdu, blended_out)
                blended_prev = os.path.splitext(blended_out)[0] + '.jpg'
                save_preview_rgb(blended, blended_prev,
                                 **preview_stretch_kw(args))
                safe_print(f"  Comet blended stack: {os.path.basename(blended_out)}")

            # Save raw stack so post-processing can be re-run without phases 1-3
            if getattr(args, 'keep_checkpoint', False):
                save_raw_stack(output_path, stacked)
                save_checkpoint(output_path, phase=3, lights=lights, final=final,
                                shifts=shifts, transforms=transforms,
                                dither_info=dither_info, stats=stats,
                                crop=[top, bottom, left, right],
                                fingerprint=_ckpt_fp)

        finally:
            # Release the frame store before Phase 4 starts. Running this in a background
            # thread made the next phase compete with gc.collect() and large temp-file
            # deletion, which looked like a hang because there was no completion message.
            _cleanup_start = time.perf_counter()
            safe_print("  Releasing frame store...")
            mm_mgr.cleanup()
            safe_print(f"  Frame store released "
                       f"({format_time(time.perf_counter() - _cleanup_start)})")
        # end: if resume_phase < 3

    # ======================================================================
    # Incremental merge: fold previously saved linear stacks into this run
    # before Phase 4, so post-processing runs once on the combined result.
    # ======================================================================
    merge_info = None
    if getattr(args, 'merge', None):
        if float(getattr(args, 'drizzle_scale', 1.0) or 1.0) > 1.0:
            raise ValueError("--merge is not supported with --drizzle-scale > 1 "
                             "(pixel grids differ between runs)")
    # Not into a stack that is itself combined with others afterwards: the earlier stacks
    # join that combine (cli._process_directory), once. Merged here they were counted once
    # per session, and went into every filter's stack.
    if getattr(args, 'merge', None) and not getattr(args, '_defer_phase4', False):
        from src.merge import merge_previous_stacks
        safe_print(f"\n  Merging {len(args.merge)} previous stack(s)...")
        _t_merge = time.time()
        stacked, merge_info = merge_previous_stacks(
            stacked, len(final), list(args.merge),
            consistency=getattr(args, 'merge_consistency', False),
            proper=getattr(args, 'merge_proper', True))
        from src.merge import crop_to_coverage, shift_crpix
        stacked, _cut = crop_to_coverage(stacked, merge_info)
        if _cut is not None and getattr(args, '_stack_wcs', None):
            shift_crpix(args._stack_wcs, *_cut)
        fits_stacked = stacked.copy()
        if getattr(args, '_halves', None) is not None:
            # the merged stack holds other nights the half-stacks do not
            args._halves = None
        safe_print(f"  ✓ Merge: {merge_info['total_frames']} total frames "
                   f"({format_time(time.time() - _t_merge)})")
        # The preview depth rule capped preview_black_sigma using tonight's
        # frame count; the merged stack is deeper. Re-apply the rule with the
        # combined count, restoring toward the preset value it capped.
        _precap = getattr(args, '_preview_black_sigma_precap', None)
        if _precap is not None:
            from src.auto_settings import DEPTH_SUB_S, cap_preview_black_sigma
            # depth in 10 s subs, as the rule measured tonight's: tonight's plus the merged
            # stacks' INTGTIME, or the frame count when either is unknown
            _tonight = getattr(args, '_auto_depth_frames', None)
            _merged_s = float(merge_info.get('total_intgtime', 0.0) or 0.0)
            _n_merged = merge_info['total_frames'] - len(final)
            if _tonight is not None and (_merged_s > 0 or _n_merged <= 0):
                _depth = float(_tonight) + _merged_s / DEPTH_SUB_S
            else:
                _depth = float(merge_info['total_frames'])
            args.preview_black_sigma = cap_preview_black_sigma(_precap, _depth)

    # Colour calibration against Gaia, on the LINEAR stack: before Phase 4 so
    # post-processing and the preview work on calibrated colour, and applied to
    # the linear FITS too (a per-channel scale keeps it linear, RAWSTACK).
    _colour_calibrate_stack(args, stacked, fits_stacked)
    _recognise_filter(args, fits_stacked, final, args.merge if merge_info is not None else ())

    if not getattr(args, '_defer_phase4', False) and not getattr(args, 'linear_only', False):
        _save_linear_early(args, output_path, fits_stacked, final, stats, fits_stacked.shape,
                           shifts, masters, dither_info, merge_info)

    # ======================================================================
    # PHASE 4: Post-processing
    # ======================================================================
    _linear_only = bool(getattr(args, 'linear_only', False))
    if not _linear_only:
        print_phase(4, "Post-processing")
    phase_start = time.time()

    _set_diagnostic_dir(args, output_path, stacked.shape)

    # --uncertainty-propagate re-runs Phase 4 on noise realizations of this
    # exact array, so keep the linear pre-post-processing stack (Phase 4
    # mutates its input in place in several steps).
    # Hierarchical multi-session runs combine the per-session linear stacks and run
    # Phase 4 once on the combined image (cli._postprocess_combined), so a stack that
    # is only an input to that combine skips it: the combine reads the linear FITS,
    # nothing Phase 4 does here can reach the result, and it is the slowest phase.
    _defer_phase4 = bool(getattr(args, '_defer_phase4', False))
    # --linear-only: the linear FITS is the product (Siril, PixInsight), so Phase 4 and what
    # is built on it are left out, for this stack and for a combine of several.
    _skip_phase4 = _defer_phase4 or _linear_only
    _unc_input = (stacked.copy() if getattr(args, 'uncertainty_propagate', False)
                  and not _skip_phase4 else None)
    # --detail-check re-runs Phase 4 on the half-stacks, matched to this exact input
    _dc_input = (stacked.copy() if getattr(args, 'detail_check', False)
                 and not _skip_phase4 else None)

    if _defer_phase4:
        safe_print("\n  Phase 4 deferred: this session's stack is combined with the others "
                   "first" + ("" if _linear_only else ", then post-processed once"))
    elif _linear_only:
        safe_print("\n  Post-processing (Phase 4) left out (--linear-only): the linear stack is "
                   "the result; --from-stack post-processes it later")
    else:
        # The desktop app lets the user switch Phase 4 steps off and on afterwards: keep the
        # linear stack and a snapshot of the image at each step (postprocess.StepSnapshots).
        # Not with anything that alters or adds to the image after Phase 4.
        from src.ui_events import get_ui_events
        _ui = get_ui_events()
        _keep = (_ui.active and not getattr(args, 'uncertainty_propagate', False)
                 and not getattr(args, 'hdr_combine', None) and not getattr(args, 'annotate', False)
                 and getattr(args, 'error_aware_stretch', None) is None)
        if _keep:
            from src.postprocess import StepSnapshots
            _snaps = StepSnapshots()
            _linear_keep = stacked.copy()
            args._pp_snaps = _snaps
        try:
            stacked = postprocess_stack(stacked, args, final, stats)
        finally:
            if _keep:
                _args_pp = copy.copy(args)
                del args._pp_snaps
        if _keep:
            _ui.remember_postprocess(_linear_keep, _args_pp, final, stats, _snaps)

    stats.post_processing_time = time.time() - phase_start

    _snr_map = None
    if _unc_input is not None:
        from src.uncertainty import (
            confidence_map,
            flat_sigma_from_image,
            propagate_uncertainty,
            save_uncertainty_outputs,
            summarize_confidence,
        )
        _k = int(getattr(args, 'uncertainty_realizations', 8))
        safe_print(f"\n  Propagating uncertainty through post-processing ({_k} realizations)...")
        _unc_start = time.time()
        try:
            _sigma_in = _sigma_out.get('sigma')
            if _sigma_in is None:
                _flat = flat_sigma_from_image(_unc_input)
                safe_print(f"    No analytic input sigma (needs --stack-method ivw "
                           f"--uncertainty-map); using a flat sky-noise estimate "
                           f"({_flat:.4g} ADU) -- no per-pixel shot-noise structure")
                _sigma_in = np.full(_unc_input.shape[:2], _flat, dtype=np.float32)
            _sigma_post, _, _adaptivity = propagate_uncertainty(
                _unc_input, _sigma_in, args, final, stats,
                postprocess_fn=postprocess_stack,
                n_realizations=_k,
                seed=int(getattr(args, 'seed', 0) or 0),
                verbose=bool(getattr(args, 'verbose', False)))
            _snr_map = confidence_map(stacked, _sigma_post)
            save_uncertainty_outputs(output_path, _sigma_post, _snr_map)
            safe_print(f"  {summarize_confidence(_snr_map)}")
            # Realizations carry sqrt(2)x the real noise, so Phase 4 steps that
            # estimate their parameters from the data denoise them slightly
            # harder than they denoised the real image. Measured at only a few
            # percent for this pipeline's own denoisers (see uncertainty.py),
            # so this warns only when the chain behaves far more adaptively
            # than those -- i.e. when the measured caveat no longer applies.
            if _adaptivity is not None and _adaptivity < 1.5:
                safe_print(
                    f"    NOTE: spread scaled {_adaptivity:.2f}x rather than 2.00x "
                    f"when handed 2x the noise -- this chain adapts strongly to its "
                    f"input noise level, so read these error bars as a lower bound")
            safe_print(f"  Uncertainty propagation: {time.time() - _unc_start:.1f}s")
        except RunCancelled:
            raise
        except Exception as e:
            safe_print(f"  WARNING: uncertainty propagation failed: {e}")
            _snr_map = None

    if _dc_input is not None:
        safe_print("\n  Real-detail check: Phase 4 on the odd and even half-stacks...")
        _dc_start = time.time()
        try:
            if getattr(args, 'comet_mode', False):
                safe_print("  Real-detail check: not with comet mode (the picture blends two "
                           "stacks the halves do not follow) -- skipped")
            else:
                from src.detail_check import run_detail_check
                args._checkup_detail = run_detail_check(stacked, _dc_input, args, final, stats,
                                                        postprocess_stack, output_path)
                if args._checkup_detail is not None:
                    safe_print(f"  Real-detail check ({format_time(time.time() - _dc_start)})")
        except RunCancelled:
            raise
        except Exception as e:
            # a diagnostic: a failure must never cost the stack
            safe_print(f"  WARNING: real-detail check failed: {e}")
            _log.debug("real-detail check failed", exc_info=True)
        del _dc_input

    # HDR multi-exposure blend (applied to post-processed stack)
    if getattr(args, 'hdr_combine', None) and not _linear_only:
        safe_print(f"\n  Applying HDR blend from {os.path.basename(args.hdr_combine)}...")
        hdr_start = time.time()
        stacked = _hdr_blend(stacked, args.hdr_combine, verbose=args.verbose,
                            mode=getattr(args, 'hdr_blend_mode', 'threshold'))
        safe_print(f"  ✓ HDR blend ({format_time(time.time() - hdr_start)})")

    # ======================================================================
    # Output
    # ======================================================================
    if HAS_PSUTIL:
        stats.peak_memory_mb = get_memory_usage_mb()

    from src import fits_file as fits
    out_h, out_w, _ = stacked.shape
    hdu = fits.PrimaryHDU()
    data_out = np.transpose(fits_stacked, (2, 0, 1)).astype(np.float32)
    hdu.data = data_out
    # Difference imaging runs on the LINEAR stack, not the post-processed one.
    # Phase 4 applies nonlinear stretches, denoising and local contrast, all of
    # which break photometric linearity and make a flux comparison between two
    # epochs meaningless -- and the reference a user supplies is a previous
    # run's output FITS, which is this same linear product. Comparing the
    # post-processed array against a linear reference mismatches the
    # photometric scale by a fraction of a percent, which on a bright star is
    # several sigma, and reports a "transient" at every star in the field.
    _transient_src = (fits_stacked.copy()
                      if getattr(args, 'transient_detect', None) else None)
    del fits_stacked

    _linear_header(hdu.header, args, final, stats, stacked.shape, shifts, masters, dither_info,
                   merge_info)
    write_fits(hdu, output_path)
    _drop_early_linear(args)
    if getattr(args, '_starless_linear_path', None):
        from src.postprocess import complete_starless_header
        complete_starless_header(args._starless_linear_path, hdu.header)

    _sigma_map = _sigma_out.get('sigma')
    if _sigma_map is not None:
        sigma_path = os.path.splitext(output_path)[0] + '_sigma.fits'
        try:
            sigma_hdu = fits.PrimaryHDU(data=_sigma_map.astype(np.float32))
            sigma_hdu.header['COMMENT'] = ('Per-pixel uncertainty (standard error) from '
                                           'inverse-variance-weighted combine')
            write_fits(sigma_hdu, sigma_path)
            safe_print(f"  Uncertainty map: {os.path.basename(sigma_path)}")
        except Exception as e:
            safe_print(f"  WARNING: could not write uncertainty map: {e}")

    if getattr(args, 'nmf_separate', False):
        from src.source_separation import run_nmf_separation_report
        run_nmf_separation_report(stacked, output_path)

    if getattr(args, 'transient_detect', None):
        from src.difference_imaging import run_transient_detection
        safe_print("\n  Difference imaging against "
                   f"{os.path.basename(args.transient_detect)}...")
        _td_start = time.time()
        try:
            _wcs_for_transients = None
            try:
                from src.wcs import WCS

                _w = WCS(hdu.header, naxis=2)
                _wcs_for_transients = _w if _w.has_celestial else None
            except Exception as _we:
                _log.debug("transient catalogue: no usable WCS (%s)", _we)
                _wcs_for_transients = None
            run_transient_detection(
                _transient_src, args.transient_detect, output_path,
                threshold=float(getattr(args, 'transient_threshold', 5.0)),
                wcs=_wcs_for_transients,
                triage=bool(getattr(args, 'transient_triage', False)),
                triage_model_path=getattr(args, 'transient_triage_model', None),
                header=hdu.header)
            safe_print(f"  Difference imaging: {time.time() - _td_start:.1f}s")
        except Exception as e:
            # Diagnostic add-on: a failure here must never cost the stack.
            safe_print(f"  WARNING: difference imaging failed: {e}")

    if want_matched_filter and psf_estimate is not None:
        try:
            from src.background import _estimate_sky_sigma
            from src.matched_filter import apply_matched_filter
            noise_sigma = _estimate_sky_sigma(stacked)
            mf_result = apply_matched_filter(stacked, psf_estimate, noise_sigma=noise_sigma)
            mf_path = os.path.splitext(output_path)[0] + '_matched_filter.fits'
            mf_hdu = fits.PrimaryHDU(data=mf_result)
            mf_hdu.header['COMMENT'] = ('Point-source matched filter SNR map '
                                        '(correlated with the estimated PSF)')
            write_fits(mf_hdu, mf_path)
            safe_print(f"  Matched filter: {os.path.basename(mf_path)}")
        except Exception as e:
            safe_print(f"  WARNING: could not write matched filter output: {e}")
    elif want_matched_filter:
        safe_print("  Matched filter: skipped (PSF estimation failed)")

    # The output header already carries a WCS from the session info.json when the
    # capture app (e.g. Celestron Origin) plate-solved the session — written by
    # populate_fits_header via build_wcs_keywords. --plate-solve re-solves and
    # overwrites it with an astrometry.net/ASTAP solution.
    _si = getattr(args, '_session_info', None)
    _session_has_wcs = _si is not None and _si.has_wcs

    if getattr(args, 'plate_solve', False):
        if args.verbose:
            print("\n  Attempting plate solving...")
        solver   = getattr(args, 'plate_solver', 'auto')
        astap_bin = getattr(args, 'astap_path', None)
        if solve_plate(data_out, hdu.header,
                       verbose=args.verbose, solver=solver, astap_path=astap_bin):
            write_fits(hdu, output_path)
            _wcs_available = True
            safe_print(f"  Plate solved: WCS from the {hdu.header.get('PLTSOLVR', 'plate')} solver")
        elif _session_has_wcs:
            _wcs_available = True
            safe_print("  Plate solve failed — output keeps WCS from session info.json")
        else:
            _wcs_available = False
            safe_print("  Plate solve failed — no WCS written")
    elif _session_has_wcs:
        # No solver run, but the session already provides a plate solution.
        _wcs_available = True
        safe_print("  Plate solving not run — output tagged with WCS from "
                   "session info.json (Origin session solve)")
    elif _stack_wcs_in_header(args, hdu.header):
        # No session solve (Seestar, DWARF, a DSLR folder), but _settle_stack_wcs
        # solved the first sub and mapped it onto the stack; the output header
        # carries those cards. Photometry and the field check can use it.
        _wcs_available = True
        safe_print("  Plate solving not run — output tagged with the stack WCS "
                   "(first sub solved and mapped to the stack)")
    else:
        _wcs_available = False
        if args.verbose:
            print("\n  Plate solving skipped (use --plate-solve to enable)")

    if getattr(args, 'photometry', False):
        if _wcs_available:
            safe_print("\n  Aperture photometry (Gaia DR3)...")
            _phot_start = time.time()
            try:
                from src.photometry import format_photometry_summary, run_photometry
                # hdu.data is still the linear pre-Phase-4 stack here (colour
                # calibration below is the first step that would mutate it).
                _lin = np.transpose(np.asarray(hdu.data, dtype=np.float64),
                                    (1, 2, 0))
                _phot = run_photometry(_lin, hdu.header, args,
                                       getattr(args, '_session_info', None),
                                       output_path)
                if _phot is not None:
                    for _ch in ('R', 'G', 'B'):
                        _zp = _phot['zeropoints'].get(_ch)
                        if _zp:
                            hdu.header[f'MAGZP_{_ch}'] = (
                                round(_zp['zp'], 4),
                                f'{_ch} photometric zero point (mag)')
                            hdu.header[f'MAGZPE_{_ch}'] = (
                                round(_zp['zp_err'], 4),
                                f'{_ch} zero-point uncertainty (mag)')
                            if _zp.get('ct_fitted'):
                                hdu.header[f'MAGCT_{_ch}'] = (
                                    round(_zp['ct'], 4),
                                    f'{_ch} colour term (mag per mag BP-RP)')
                    if _phot.get('color_terms_fitted'):
                        hdu.header['PHOTCREF'] = (_phot['ref_color'],
                                                 'Colour-term reference Gaia BP-RP')
                    hdu.header['PHOTNSTR'] = (_phot['n_matched'],
                                              'Gaia stars used for photometry')
                    if _phot['airmass'] is not None:
                        hdu.header['PHOTAIRM'] = (_phot['airmass'],
                                                  'Airmass at field centre')
                    if _phot.get('gain_e_per_adu'):
                        hdu.header['PHOTGAIN'] = (_phot['gain_e_per_adu'],
                                                 'Gain used for Poisson errors (e-/ADU)')
                    hdu.header['PHOTAPR'] = (_phot['aperture_px'],
                                             'Photometry aperture radius (px)')
                    write_fits(hdu, output_path)
                    safe_print(format_photometry_summary(_phot))
                    safe_print(f"  Photometry ({format_time(time.time() - _phot_start)})")
            except Exception as e:
                safe_print(f"  WARNING: photometry failed: {e}")
        else:
            safe_print("\n  Photometry: no WCS available (needs --plate-solve or a "
                       "session solve) -- skipping")

    if getattr(args, 'field_check', False):
        if _wcs_available:
            safe_print("\n  Field check (Gaia, VSX, Pan-STARRS, SkyBoT)...")
            _fc_start = time.time()
            try:
                from src.field_check import run_field_check
                from src.io_fits import preview_stretch_kw as _fc_kw
                from src.io_fits import render_preview_uint8 as _fc_render
                _lin = np.transpose(np.asarray(hdu.data, dtype=np.float64), (1, 2, 0))
                try:
                    _fc_prev = _fc_render(stacked, **_fc_kw(args))
                except Exception as _pe:
                    _log.debug("field check: no preview (%s)", _pe)
                    _fc_prev = None
                if run_field_check(_lin, hdu.header, args, output_path, final,
                                   preview=_fc_prev) is not None:
                    safe_print(f"  Field check ({format_time(time.time() - _fc_start)})")
            except RunCancelled:
                raise
            except Exception as e:
                # a diagnostic: a failure must never cost the stack
                safe_print(f"  WARNING: field check failed: {e}")
                _log.debug("field check failed", exc_info=True)
        else:
            safe_print("\n  Field check: no WCS available (needs --plate-solve or a "
                       "session solve) -- skipping")

    if getattr(args, 'animate', False):
        safe_print("\n  Animation...")
        try:
            from src.animation import run_animation
            from src.moving_objects import frame_time0_utc
            args._anim_t0_utc = frame_time0_utc(final)
            _si_a = getattr(args, '_session_info', None)
            args._anim_label = (_si_a.object_name if _si_a is not None and _si_a.object_name
                                else '')
            run_animation(args, output_path)
        except RunCancelled:
            raise
        except Exception as e:
            # an extra: a failure must never cost the stack
            safe_print(f"  WARNING: animation failed: {e}")
            _log.debug("animation failed", exc_info=True)
        finally:
            args._anim = None            # a few hundred MB: not kept past this target

    # TIFF export
    if getattr(args, 'output_tiff', False):
        _save_tiff(stacked, output_path, args)

    # XISF export
    if getattr(args, 'output_xisf', False):
        _save_xisf(stacked, output_path, hdu.header, args)

    preview_path = os.path.splitext(output_path)[0] + '.jpg'
    stretch_method = getattr(args, 'stretch', 'linear')
    # without Phase 4 the sky keeps its colour, which the preview's shared black point shows
    _preview_src = _sky_neutral_preview(stacked) if _linear_only else stacked
    _eas = getattr(args, 'error_aware_stretch', None)
    if _eas is not None:
        if _snr_map is None:
            safe_print("  WARNING: --error-aware-stretch needs --uncertainty-propagate "
                       "(no confidence map available); using the normal black point")
        else:
            from src.uncertainty import error_aware_black_point
            _floor = error_aware_black_point(_snr_map, stacked, n_sigma=float(_eas))
            if _floor is None:
                safe_print(f"  WARNING: no pixel reaches {float(_eas):g}-sigma confidence; "
                           f"using the normal black point")
            else:
                # Floor sub-threshold pixels at the contour value so the stretch's
                # own black point lands there: everything the error bars can't
                # separate from sky renders black instead of being lifted into
                # apparent structure.
                _preview_src = np.maximum(stacked, _floor)
                safe_print(f"  Error-aware stretch: black point at the {float(_eas):g}-sigma "
                           f"contour ({_floor:.4g} ADU)")
    _preview_starless = None
    if getattr(args, 'layered_stretch', False) and stretch_method == 'ghs':
        from src.star_removal import starless_from_image
        _preview_starless = starless_from_image(_preview_src)
        if _preview_starless is None:
            safe_print("  Layered stretch: no usable star detections -- using the single stretch")
        else:
            safe_print("  Preview: layered stretch (starless layer + stars)")
    save_final_preview(_preview_src, preview_path, args, starless=_preview_starless)

    # Compare with the Origin's own stack (FinalStackedMaster.tiff in a single-session folder).
    # Before the final preview is published below: the desktop viewer follows the newest
    # picture, and that must stay the finished one.
    if getattr(args, 'origin_compare', True) and not _skip_phase4:
        _oc_dir = os.path.dirname(frames[0].path) if frames else None
        try:
            from src.origin_compare import find_origin_stack, run_origin_compare
            if find_origin_stack(_oc_dir):
                safe_print("\n  Compare with the Origin's own stack...")
                _oc_start = time.time()
                _oc_lin = np.transpose(np.asarray(hdu.data, dtype=np.float32), (1, 2, 0))
                if run_origin_compare(_oc_lin, preview_path, args, output_path, _oc_dir,
                                      n_frames=len(final)) is not None:
                    safe_print(f"  Compare with the Origin ({format_time(time.time() - _oc_start)})")
        except RunCancelled:
            raise
        except Exception as e:
            # a comparison: a failure must never cost the stack
            safe_print(f"  WARNING: comparison with the Origin's stack failed: {e}")
            _log.debug("origin compare failed", exc_info=True)

    if getattr(args, 'annotate', False):
        if _wcs_available:
            try:
                from src.annotation import run_annotation
                run_annotation(_preview_src if _linear_only else stacked, hdu.header, output_path, args)
            except Exception as e:
                safe_print(f"  WARNING: annotation failed: {e}")
        else:
            safe_print("  Annotate: no WCS available (needs --plate-solve or a "
                       "session solve) -- skipping")

    if getattr(args, 'checkup', False):
        if _defer_phase4:
            safe_print("  Image check-up: not on one session's part of a combined stack; check the "
                       "finished stack with 'originstack.py checkup'")
        else:
            from src.checkup import checkup_after_run
            from src.utils import header_get_first
            args._checkup_exposure = header_get_first(final[0].header or {}, ("EXPTIME", "EXPOSURE"),
                                                      cast=float) if final else None
            args._checkup_rejected = {'kept': stats.accepted_frames, 'left out': stats.rejected_frames}
            checkup_after_run(args, np.transpose(np.asarray(hdu.data, dtype=np.float32), (1, 2, 0)),
                              '' if _linear_only else preview_path, hdu.header, output_path)

    crop_str = (f"(cropped {stats.cropped_pixels[0]}x{stats.cropped_pixels[1]} pixels)"
                if stats.cropped_pixels else "(crop info not available)")
    print(f"  Output size: {out_h}x{out_w} {crop_str}")

    try:
        from src.ui_events import get_ui_events
        _wv = get_ui_events()
        if _wv.active:
            _wv.preview(_sky_neutral_preview(stacked) if _skip_phase4 else stacked,
                        'Session stack (linear)' if _skip_phase4 else 'Final (post-processed)',
                        args=args,
                        slot='final', min_interval=0.0)
            _fw = [f.metrics.get('fwhm', 0) for f in final
                   if f.metrics and f.metrics.get('fwhm', 0) > 0]
            _wv.summary(
                frames_stacked=f"{stats.accepted_frames} / {stats.total_frames}",
                avg_fwhm_px=(f"{np.mean(_fw):.2f}" if _fw else "n/a"),
                output=os.path.basename(output_path),
                total_time=format_time(stats.total_time()))
    except Exception:
        _log.debug("stack_target: ignored error", exc_info=True)

    from src.utils import print_header
    print_header("SUMMARY", "=")
    print(f"  Frames analyzed:  {stats.total_frames}")
    print(f"  Frames stacked:   {stats.accepted_frames} "
          f"({stats.accepted_frames/stats.total_frames*100:.1f}%)")
    if stats.rejected_frames > 0:
        print(f"  Frames rejected:  {stats.rejected_frames}")
    # Integration time
    total_integration = 0.0
    for f in final:
        try:
            total_integration += float(f.header.get('EXPTIME', 0) or 0)
        except (ValueError, TypeError):
            pass
    if total_integration > 0:
        if total_integration >= 3600:
            int_str = f"{total_integration/3600:.1f} hours"
        elif total_integration >= 60:
            int_str = f"{total_integration/60:.1f} minutes"
        else:
            int_str = f"{total_integration:.0f} seconds"
        print(f"  Integration time: {int_str}")
    print(f"  Output:           {os.path.basename(output_path)} ({out_h}x{out_w}x3)")
    print(f"  Preview:          {os.path.basename(preview_path)} ({stretch_method} stretch)")
    # Stack quality summary
    fwhms = [f.metrics.get('fwhm', 0) for f in final if f.metrics and f.metrics.get('fwhm', 0) > 0]
    snrs = [f.metrics.get('snr', 0) for f in final if f.metrics]
    if fwhms:
        print(f"  Avg FWHM:         {np.mean(fwhms):.2f} px (best: {np.min(fwhms):.2f})")
    if snrs:
        print(f"  Avg SNR:          {np.mean(snrs):.1f} (best: {np.max(snrs):.1f})")
    bortles = [f.metrics.get('bortle_estimate') for f in final
               if f.metrics and f.metrics.get('bortle_estimate') is not None]
    if bortles:
        print(f"  Sky (Bortle est): ~{int(round(np.median(bortles)))} "
              f"(rough, same-equipment-only estimate from background level)")
    # Per-phase timing with % of wall-clock so the bottleneck is obvious. The
    # five phases (Calibration + the four stack phases) rarely sum to the
    # total — "Other" is what's left over: frame discovery, plate-solve/WCS,
    # colour calibration, and the file writes between phases. Calibration
    # (master bias/dark/flat -- including --flat-from-lights's synthetic
    # flat, the slowest thing that function can do) used to be folded into
    # "Other" too, sight unseen: a real --auto run with no flat frames spent
    # 2 of its 3 minutes inside _build_masters and "Other (I/O)" was the only
    # place that showed, unlabeled, as 69% of the run with no clue why.
    _tt = max(stats.total_time(), 1e-9)
    _phases = [
        ("Calibration", stats.calibration_time),
        ("Quality+Load", stats.quality_time),
        ("Registration", stats.registration_time),
        ("Stacking", stats.stacking_time),
        ("Post-process", stats.post_processing_time),
    ]
    _other = max(_tt - sum(t for _, t in _phases), 0.0)
    print(f"  Processing time:  {format_time(_tt)}")
    for _name, _t in _phases:
        print(f"    {_name+':':<15} {format_time(_t):>8}  ({_t / _tt * 100:4.1f}%)")
    print(f"    {'Other (I/O):':<15} {format_time(_other):>8}  ({_other / _tt * 100:4.1f}%)")
    if HAS_PSUTIL:
        print(f"  Peak memory:      {stats.peak_memory_mb:.1f} MB")

    if stats.warnings:
        safe_print("\n  Warnings:")
        for w in stats.warnings[:5]:
            safe_print(f"    - {w}")
    _err_lines = _summary_error_lines(stats.errors)
    if _err_lines:
        safe_print("")
        for _ln in _err_lines:
            safe_print(_ln)

    safe_print("\n  Stack complete!")
    if getattr(args, 'keep_checkpoint', False):
        safe_print("  Checkpoint preserved (--keep-checkpoint). Re-run with same "
                   "output path to test different post-processing settings.")
    else:
        cleanup_checkpoint(output_path)

    return output_path


def _set_diagnostic_dir(args, output_path: str, shape) -> None:
    """``args._diagnostic_dir`` for ``--debug diagnostic`` (a FITS snapshot before each
    Phase 4 step), or None. Both the full run and ``--from-stack`` call this."""
    if not getattr(args, 'diagnostic', False):
        args._diagnostic_dir = None
        return
    diag_dir = getattr(args, 'diagnostic_dir', None) or os.path.splitext(output_path)[0] + '_diagnostic'
    os.makedirs(diag_dir, exist_ok=True)
    h, w, c = shape
    safe_print(f"\n  [diagnostic] Output folder: {diag_dir}")
    safe_print(f"  [diagnostic] Estimated disk usage: ~{h * w * c * 4 * 14 / 1024 ** 2:.0f} MB "
               f"(up to 14 snapshots x {h * w * c * 4 / 1024 ** 2:.0f} MB each)")
    args._diagnostic_dir = diag_dir


def _load_noise_rel(args, stack_path: str, shape) -> None:
    """``--from-stack``: the relative noise map from the ``<stem>_coverage.fits`` a
    ``--full-field`` run wrote beside the stack (frames behind each pixel), when it matches."""
    cov_path = os.path.splitext(stack_path)[0] + '_coverage.fits'
    if not os.path.exists(cov_path):
        return
    try:
        from src import fits_file as fits
        from src.denoising import noise_rel_from_coverage
        cov = np.asarray(fits.getdata(cov_path))
        if cov.shape == tuple(shape):
            args._noise_rel = noise_rel_from_coverage(cov)
    except Exception as exc:
        _log.debug("coverage map not read: %s", exc)


def _stack_frame_count(header, session_info) -> int:
    """How many subs a foreign stack holds, from what its writer recorded (1 when unknown)."""
    for key in ('NFRAMES', 'STACKCNT', 'NCOMBINE', 'STACKED'):
        try:
            v = int(header.get(key) or 0)
        except (TypeError, ValueError):
            v = 0
        if v > 0:
            return v
    depth = getattr(session_info, 'stacked_depth', None) if session_info is not None else None
    return int(depth) if depth else 1


def _settle_external_stack(args, stacked: np.ndarray, header, stack_path: str) -> None:
    """What a stack OriginStack did not make lacks before Phase 4: the camera (from a light
    beside it, e.g. the Origin's own TIFF in its session folder), a WCS (the local plate
    solver, from the header's pointing or ``info.json``), and ``--auto``'s per-target settings
    -- the stack measured as one frame (Phase 1's metrics), with the target inferred from its
    name, standing for the subs it holds."""
    from src.debayer import luminance
    from src.quality import compute_quality_metrics
    from src.session_info import load_session_info
    from src.wcs import WCS

    directory = os.path.dirname(os.path.abspath(stack_path))
    try:
        args._session_info = load_session_info(directory)
    except Exception as exc:
        _log.debug("no session info: %s", exc)
        args._session_info = None
    try:
        from src.camera_profile import resolve_camera
        from src.frame_discovery import discover_frames
        _lights = [f for f in discover_frames(directory).get('light', [])][:1]
        resolve_camera(_lights, args)
    except Exception as exc:
        _log.debug("camera not identified: %s", exc)
    lum = luminance(stacked)
    try:
        has_wcs = WCS(header, naxis=2).has_celestial
    except Exception:
        has_wcs = False
    if not has_wcs:
        try:
            from src.local_solve import solve_header
            if solve_header(lum, header, verbose=bool(getattr(args, 'verbose', False)),
                            fetch=not getattr(args, 'offline', False)):
                safe_print("  Plate solved (local Gaia solver)")
            else:
                safe_print("  Not plate solved (no pointing in the file): colour calibration "
                           "and the sky-position steps are skipped")
        except Exception as exc:
            safe_print(f"  Not plate solved: {exc}")
    if not getattr(args, 'auto', False):
        safe_print("  Settings: command line only")
        return
    metrics = compute_quality_metrics(lum)
    n = _stack_frame_count(header, args._session_info)
    frame = FrameInfo(path=stack_path, type='light',
                      header={k: header[k] for k in header if k}, metrics=metrics)
    safe_print(f"  Settings: --auto, from the stack itself ({n} sub(s) recorded)")
    _infer_target_and_advise([frame] * n, args, directory,
                             use_simbad=not getattr(args, 'offline', False))


def postprocess_from_stack(stack_path: str, output_path: str,
                           args: argparse.Namespace, own_output: bool = False) -> np.ndarray:
    """``--from-stack``: Phase 4 alone, on the linear main FITS of an earlier run.

    That FITS (``RAWSTACK=True``) is exactly what Phase 3 handed Phase 4, so
    re-running only the post-processing chain -- the slowest part to iterate on
    and the one whose settings change most -- needs no light frames, no
    checkpoint and no memmaps. The earlier run's ``<stem>_config.toml`` (loaded
    by ``cli.apply_post_parse_setup``) carries ``--auto``'s choices over; the
    auto-advisor itself is not re-run, since it classifies from per-frame
    metrics this path does not have. Writes the preview JPEG and any
    ``--export`` files for *output_path*; the input FITS is left untouched.
    *own_output*: a run finishing the linear stack it has just written, under its own name.
    """
    from src.stack_input import load_stack_any

    stacked, header, notes = load_stack_any(stack_path)
    if not own_output and os.path.abspath(output_path) == os.path.abspath(stack_path):
        raise ValueError("--from-stack: -o must differ from the input stack "
                         "(the linear FITS is never overwritten)")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)   # as a full run does
    external = bool(notes.get('external'))
    if external:
        safe_print(f"  Stacked image: {os.path.basename(stack_path)} "
                   f"({stacked.shape[0]}x{stacked.shape[1]}"
                   f"{', mono' if notes.get('mono') else ''}; not made by OriginStack)")
        if notes.get('scaled', 1.0) != 1.0:
            safe_print("    0..1 values put on the 0..65535 scale")
        if notes.get('hint'):
            safe_print("    pointing and target from the session's info.json")
        if notes.get('warning'):
            safe_print(f"  WARNING: {notes['warning']}")
    else:
        safe_print(f"  Linear stack: {os.path.basename(stack_path)} "
                   f"({stacked.shape[0]}x{stacked.shape[1]}, "
                   f"{int(header.get('NFRAMES', 0) or 0)} frames)")
    if getattr(args, 'config', None):
        safe_print(f"  Settings: {os.path.basename(args.config)} + command-line overrides")
    elif external:
        _settle_external_stack(args, stacked, header, stack_path)
    else:
        safe_print("  Settings: command line only (no <stem>_config.toml next to the "
                   "stack, so --auto's per-target choices are not available)")

    args._stack_header = header
    prepare_linear_for_phase4(args, stacked, header)
    _load_noise_rel(args, stack_path, stacked.shape[:2])
    from src.gas_layers import load_layers
    args._gas = load_layers(stack_path, header, stacked.shape,      # --gas-layers: added by Phase 4
                            None if header.get('COLCAL', False) else getattr(args, '_colcal_scales', None))

    _checkup_linear = stacked.copy() if getattr(args, 'checkup', False) else None
    stats = ProcessingStats()
    # Background/sky steps are reused from this file while the stack and their
    # settings are unchanged (postprocess._early_cache_*)
    args._pp_early_cache = os.path.splitext(stack_path)[0] + '_phase4cache.npz'
    _set_diagnostic_dir(args, output_path, stacked.shape)   # --debug diagnostic
    print_phase(4, "Post-processing (from an existing linear stack)")
    t0 = time.time()
    # As after a full run: the desktop app can switch Phase 4 steps off and on afterwards
    from src.ui_events import get_ui_events
    _ui = get_ui_events()
    _keep = (_ui.active and not getattr(args, 'uncertainty_propagate', False)
             and getattr(args, 'error_aware_stretch', None) is None)
    if _keep:
        from src.postprocess import StepSnapshots
        _snaps = StepSnapshots()
        _linear_keep = stacked.copy()
        args._pp_snaps = _snaps
    try:
        result = postprocess_stack(stacked, args, [], stats)
    finally:
        if _keep:
            _args_pp = copy.copy(args)
            del args._pp_snaps
    if _keep:
        _ui.remember_postprocess(_linear_keep, _args_pp, [], stats, _snaps)
    stats.post_processing_time = time.time() - t0

    if getattr(args, 'output_tiff', False):
        _save_tiff(result, output_path, args)
    if getattr(args, 'output_xisf', False):
        _save_xisf(result, output_path, header, args)
    preview_path = os.path.splitext(output_path)[0] + '.jpg'
    stretch_method = getattr(args, 'stretch', 'linear')
    starless = None
    if getattr(args, 'layered_stretch', False) and stretch_method == 'ghs':
        from src.star_removal import starless_from_image
        starless = starless_from_image(result)
    save_final_preview(result, preview_path, args, starless=starless)
    safe_print(f"  ✓ Preview: {os.path.basename(preview_path)} "
               f"(Phase 4 {format_time(stats.post_processing_time)})")
    if _checkup_linear is not None:
        from src.checkup import checkup_after_run
        args._checkup_night = args._checkup_detail = args._checkup_rejected = None
        checkup_after_run(args, _checkup_linear, preview_path, header, output_path)
    return result
