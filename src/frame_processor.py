"""Frame-level processing: calibration, debayering, parallel dispatch, quality gating."""
from __future__ import annotations

import argparse
import functools
import logging
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.debayer import (
    apply_chromatic_aberration,
    apply_hot_pixel_map_bayer,
    apply_hot_pixel_map_mono,
    autodetect_bayer_orientation,
    calibrate_frame,
    calibrate_frame_be16,
    cfa_frame_stats,
    combine_cfa_stats,
    correct_chromatic_aberration,
    debayer,
    green_equalize,
    luminance,
    measure_chromatic_aberration,
    neutralise_clipped,
    raw_clip_mask,
    remove_hot_pixels_bayer,
    remove_hot_pixels_rgb_with_lum,
    remove_spikes_bayer,
    set_session_cfa,
    white_balance_grayworld,
    white_balance_grayworld_lum,
    white_balance_grayworld_lum_into,
    white_balance_whitepatch,
)
from src.frame_discovery import is_nebula_filter
from src.gpu_context import get_gpu
from src.io_fits import load_frame, mono_reason
from src.models import Config, FrameInfo, ProcessingStats, RunCancelled, check_cancel
from src.quality import (
    collect_frame_statistics,
    compute_quality_metrics,
    ellipticity_limit,
    estimate_bortle,
    validate_image_data,
)
from src.stacking import lacosmic_reject
from src.utils import (
    CAMERA_SETTING_KEYS,
    format_time,
    header_get_first,
    mp_context,
    print_quality_table,
    processes_available,
    progress_bar,
    progress_disabled,
    safe_print,
)
from src.worker_pool import exit_with_parent, pool_results

_log = logging.getLogger("originstack")


def _get_ui_events():
    from src.ui_events import get_ui_events
    return get_ui_events()


def _prefetch_window(n_workers: int) -> int:
    """Frames the loaders may hold ahead of the compute workers: one batch in flight
    plus one batch loading, so a worker that finishes finds its next frame ready."""
    return max(2, 2 * int(n_workers))


class _FramePrefetcher:
    """Keep only a bounded window of loaded frame results alive."""

    def __init__(self, paths: List[str], workers: int, window: int, cancel_event=None):
        self._paths = paths
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._window = max(1, min(len(paths), window))
        self._cancel_event = cancel_event
        self._futures = {}
        self._next = 0
        self._closed = False
        self._lock = threading.Lock()
        with self._lock:
            self._fill_locked()

    def _fill_locked(self) -> None:
        while (not self._closed and self._next < len(self._paths)
               and len(self._futures) < self._window
               and not (self._cancel_event is not None and self._cancel_event.is_set())):
            i = self._next
            self._next += 1
            self._futures[i] = self._pool.submit(load_frame, self._paths[i])

    def result(self, index: int):
        with self._lock:
            future = self._futures.get(index)
        if future is None:
            # a cancel stops the refill, so a frame that was never loaded is a cancel
            check_cancel(self._cancel_event, "cancelled during Phase 1 frame loading")
            raise RuntimeError(f"frame {index} is outside the active prefetch window")
        return future.result()

    def release(self, index: int) -> None:
        with self._lock:
            self._futures.pop(index, None)
            self._fill_locked()

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=wait, cancel_futures=cancel_futures)


def _publish_frame_thumb(wv, args, name: str, rgb, counter: list) -> None:
    """Publish a per-frame thumbnail every Nth accepted frame (Phase 1).

    counter is a one-element list [int] of accepted frames seen so far, mutated
    in place. `every` comes from --ui-frame-every (0 disables); the first
    frame is always shown so the viewer lights up immediately. `rgb` may be a
    zero-argument callable: a compressed frame store decodes a whole 75 MB frame
    on every read, so callers pass `lambda: mem_rgb[i]` and only shown frames are read.
    """
    every = int(getattr(args, 'ui_frame_every', 1) or 0)
    if every <= 0 or not wv.active or rgb is None:
        return
    counter[0] += 1
    c = counter[0]
    if c == 1 or c % every == 0:
        try:
            wv.frame_preview(name, np.asarray(rgb() if callable(rgb) else rgb), args=args)
        except Exception:
            _log.debug("_publish_frame_thumb: ignored error", exc_info=True)


def _get_frame_rotation(hdr: dict) -> Optional[float]:
    """Extract camera/rotator angle from FITS header. Returns degrees or None."""
    for key in ('ROTATANG', 'ROTANGLE', 'POSANGLE', 'PA', 'ANGLE', 'ROTATOR'):
        val = hdr.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return None


def _pre_gradient_removal(rgb: np.ndarray) -> np.ndarray:
    """Fit a degree-2 surface to the luminance (sampled every 32 px), subtract it from
    every channel in place (floored at 0) and return the new luminance.

    Native path: only the sample points' luminance is built for the fit, and the
    surface evaluation, subtraction and luminance are one parallel pass --
    bit-identical to the numpy sequence below (2.7 s/frame under 16 workers, a third
    of Phase 1 when the option is on).
    """
    import src.debayer as _dbm
    H_pg, W_pg = rgb.shape[:2]
    step = 32
    ys = np.arange(step // 2, H_pg, step)
    xs = np.arange(step // 2, W_pg, step)
    Ys, Xs = np.meshgrid(ys, xs, indexing='ij')
    Yn = Ys.ravel() / H_pg
    Xn = Xs.ravel() / W_pg
    A = np.column_stack([np.ones(len(Yn)), Yn, Xn, Yn * Yn, Yn * Xn, Xn * Xn])

    native = (_dbm._HAS_NATIVE and hasattr(_dbm._native, 'pre_gradient_apply')
              and isinstance(rgb, np.ndarray) and rgb.dtype == np.float32
              and rgb.ndim == 3 and rgb.shape[2] == 3
              and rgb.flags['C_CONTIGUOUS'] and rgb.flags['WRITEABLE'])
    if native:
        vals = (0.299 * rgb[Ys, Xs, 0] + 0.587 * rgb[Ys, Xs, 1] + 0.114 * rgb[Ys, Xs, 2])
    else:
        lum_pg = luminance(rgb)
        vals = lum_pg[Ys, Xs]
    b_vec = vals.ravel().astype(np.float64)
    coeffs, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
    if native:
        return _dbm._native.pre_gradient_apply(rgb, [float(c) for c in coeffs])

    rows_n = np.arange(H_pg, dtype=np.float64) / H_pg
    cols_n = np.arange(W_pg, dtype=np.float64) / W_pg
    Rf, Cf = np.meshgrid(rows_n, cols_n, indexing='ij')
    bg_model = (coeffs[0] + coeffs[1] * Rf + coeffs[2] * Cf
                + coeffs[3] * Rf * Rf + coeffs[4] * Rf * Cf
                + coeffs[5] * Cf * Cf).astype(np.float32)
    for c in range(rgb.shape[2]):
        rgb[:, :, c] = np.clip(rgb[:, :, c] - bg_model, 0.0, None)
    return luminance(rgb)


def _build_flat_norm(
    masters: Dict[str, Optional[np.ndarray]],
    lights: Optional[List['FrameInfo']] = None,
) -> None:
    """Pre-compute masters['_flat_norm'], rotating the flat to match lights if needed.

    Stores the result in masters['_flat_norm'].  Safe to call multiple times —
    returns immediately if '_flat_norm' is already set.
    """
    if masters.get('_flat_norm') is not None:
        return

    flat_arr = masters.get('flat')
    if flat_arr is None:
        return

    med = float(np.median(flat_arr))
    if med <= 1e-6:
        return

    zero_frac = float(np.mean(flat_arr < med * 0.05))
    if zero_frac > 0.01:
        safe_print(f"  WARNING: flat field has {zero_frac * 100:.1f}% near-zero pixels "
                   f"(< 5% of median) — possible sensor defects or bad flat")

    flat_norm = np.clip(flat_arr / med, 0.4, 2.5).astype(np.float32)

    # Rotate flat to match light frame orientation when a mismatch is detected.
    # A flat taken with the camera at a different rotation angle creates a
    # vignetting correction that is offset from the actual vignetting pattern
    # of the light frames, producing swirly/crescent dark artifacts.
    flat_rotation = masters.get('flat_rotation')
    if flat_rotation is not None and lights:
        light_rots = [_get_frame_rotation(f.header) for f in lights]
        light_rots = [r for r in light_rots if r is not None]
        if light_rots:
            light_rotation = float(np.median(light_rots))
            delta = (light_rotation - flat_rotation + 180.0) % 360.0 - 180.0
            if abs(delta) > 0.5:
                try:
                    from scipy.ndimage import rotate as _ndimage_rotate
                    safe_print(f"  Rotating master flat by {delta:+.1f}° to match lights "
                               f"(flat={flat_rotation:.1f}°, lights={light_rotation:.1f}°)")
                    flat_norm = _ndimage_rotate(flat_norm, -delta, reshape=False,
                                               order=1, mode='nearest')
                    flat_norm = np.clip(flat_norm, 0.4, 2.5).astype(np.float32)
                except Exception as e:
                    safe_print(f"  WARNING: flat rotation correction failed ({e}) — "
                               "proceeding with unrotated flat")

    masters['_flat_norm'] = flat_norm


def raw_saturated_fraction(data, be16_bzero=None, step: int = 3):
    """Fraction of raw pixels at the sensor's full scale (1-in-``step``^2 sample; an odd
    step, so a Bayer mosaic is sampled at all four colour sites -- a step of 4 saw only
    red, which had not clipped, and read 0.6% on a 52%-saturated frame), or
    None when the full scale is unknown.

    The quality gate in ``validate_image_data`` runs after calibration and white
    balance, which spread each channel's clip level apart, so it only rejected a
    frame above 95% "at max". A real comet session shot in bright twilight had a raw
    median of 65535 and 52% of its pixels clipped; it passed, and the clipped star
    cores came out magenta or green depending on which channel clipped. Here the
    count is on the raw values: the BITPIX=16 block from ``read_fits_be16`` (still
    big-endian), an integer array, or a float array whose maximum is 16-bit full scale.
    """
    if be16_bzero is not None:
        s = np.ascontiguousarray(data[::step, ::step]).byteswap()
        if float(be16_bzero) == 32768.0:
            v = s.view(np.int16).astype(np.int32) + 32768
            full = 65535
        else:
            v = s.view(np.int16).astype(np.int32)
            full = 32767
    else:
        a = np.asarray(data)
        if a.ndim != 2:
            return None
        v = a[::step, ::step]
        if np.issubdtype(v.dtype, np.integer):
            full = int(np.iinfo(v.dtype).max)
        else:
            vmax = float(np.nanmax(v)) if v.size else 0.0
            if not (65535 * 0.999 <= vmax <= 65535.5):
                return None
            full = 65535
    if v.size == 0:
        return None
    return float(np.count_nonzero(v >= 0.99 * full)) / v.size


# Key in a frame's ``timings`` for the steps the user asked for that failed on it,
# {option: reason}. It travels with the timings because every dispatch path already returns them.
_SKIPPED = '_skipped'

# metrics keys: the factors white balance put on this frame's red, green and blue (header WBGAIN_*)
WB_KEYS = ('wb_r', 'wb_g', 'wb_b')


def _colour_sample(rgb):
    return np.array(get_gpu().to_host(rgb[::61, ::67]), dtype=np.float32)


def _wb_gains(before: np.ndarray, rgb) -> Dict[str, float]:
    """The factor per channel between a sample taken before white balance and the frame after it. Read off the
    pixels because the balance and the luminance are one native pass that does not return its factors."""
    after = _colour_sample(rgb)
    out = {}
    for c, key in enumerate(WB_KEYS):
        ok = before[..., c] > 0
        gain = float(np.median(after[..., c][ok] / before[..., c][ok])) if ok.any() else 0.0
        if not (np.isfinite(gain) and gain > 0):
            return {}
        out[key] = round(gain, 6)
    return out


def _process_single_frame(path: str, header: dict, masters: Dict[str, Optional[np.ndarray]],
                          debayer_method: str, white_balance: str,
                          ca_correction: bool = False,
                          cosmic_ray_rejection: bool = False,
                          quick_quality: bool = False,
                          skip_quality: bool = False,
                          advanced_metrics: bool = True,
                          preloaded_data: Optional[tuple] = None,
                          session_bayer: Optional[str] = None,
                          pre_gradient_removal: bool = False,
                          ca_shifts: Optional[dict] = None,
                          trail_reject: bool = False,
                          banding: Optional[tuple] = None,
                          cfa_probe: bool = False,
                          allow_gpu: bool = True,
                          spike_reject: bool = False,
                          out_rgb: Optional[np.ndarray] = None,
                          out_lum: Optional[np.ndarray] = None,
                          quality_level: str = 'full') -> Dict[str, Any]:
    """Process one frame: load, calibrate, debayer, hot-pixel, quality.

    ``out_lum``: this frame's luminance frame-store slot (pool workers); when the
    white-balance pass emits the luminance it writes it there directly.

    Returns dict with keys: 'rgb', 'lum', 'metrics', 'error'.
    Used by both sequential and parallel paths.
    """
    timings: Dict[str, Any] = {}    # seconds per step, plus _SKIPPED
    _t = time.perf_counter()

    _be16 = None        # BZERO when `data` is a raw BITPIX=16 block still to be converted
    try:
        if preloaded_data is not None:
            data, hdr = preloaded_data
        else:
            _fast = None
            if not (allow_gpu and get_gpu().active):
                from src.io_fits import read_fits_be16
                _fast = read_fits_be16(path)
            if _fast is not None:
                # converted and calibrated in one native pass below
                data, _be16, hdr = _fast
            else:
                data, hdr = load_frame(path, replicate_mono=False)
    except Exception as e:
        return {'error': f'load error: {e}'}
    if data is None or data.size == 0:
        return {'error': 'empty data array'}
    if data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3:
        data = np.ascontiguousarray(data.transpose(1, 2, 0))
    # A monochrome frame (no CFA) is calibrated as the one plane it is and replicated to three
    # channels after the hot-pixel fix, where a Bayer frame is debayered: three identical planes
    # through every master and calibration pass cost 3x the memory and left the hot-pixel map
    # (a 2-D mosaic fix) unapplied
    _mono = data.ndim == 2 and bool(mono_reason(hdr))
    timings['load'], _t = time.perf_counter() - _t, time.perf_counter()
    _sat = raw_saturated_fraction(data, _be16)
    if _sat is not None and _sat > Config.OVEREXPOSED_FRACTION:
        return {'error': f'overexposed ({_sat * 100:.0f}% of pixels at the sensor maximum)'}
    # Where the raw mosaic clipped, read before calibration spreads the channels' clip
    # levels apart (debayer.raw_clip_mask); those pixels are made neutral after white balance
    _clip_mask = None
    if data.ndim == 2 and not _mono:
        try:
            _clip_mask = raw_clip_mask(data, _be16)
        except Exception:
            _log.debug("_process_single_frame: raw clip mask failed", exc_info=True)
    # True once hot pixels have been fixed on the mosaic itself (map + statistical
    # pass with the star-support rule); the luminance-based RGB pass after the
    # debayer is then skipped -- see the hot-pixel step below
    _bayer_hot_fixed = False

    # ── GPU calibration probe: decide once per frame size whether GPU is faster ──
    _gpu_ctx = get_gpu()
    _use_gpu_calib = False
    if allow_gpu and _gpu_ctx.active and data.ndim == 2 and not _mono:
        _shape = data.shape
        with _gpu_calib_lock:
            # Every frame, not only on a new shape: the next target in the same
            # process (hierarchical run, second desktop-app job) has the same
            # sensor size but different masters. The check is an identity
            # comparison; a change re-uploads and clears the probe cache.
            _ensure_gpu_masters(masters, _gpu_ctx)
            if _shape not in _gpu_calib_cache:
                _gpu_calib_cache[_shape] = _probe_gpu_calibration(
                    _shape[0], _shape[1], _gpu_ctx, masters)
            _use_gpu_calib = _gpu_calib_cache[_shape]

    # Calibration — preserve negative noise through bias/dark subtraction,
    # clip only once after all steps to avoid cumulative truncation of shadow detail
    try:
        if _use_gpu_calib:
            # ── GPU path: H→D transfer once, then dark/flat on device ──
            # data stays as CuPy through green_equalize + bilinear debayer.
            try:
                xp  = _gpu_ctx.xp
                gm  = _gpu_masters
                data_g = xp.asarray(data.astype(np.float32))

                bias_g = gm.get('bias')
                if bias_g is not None and bias_g.shape == data_g.shape:
                    data_g = data_g - bias_g

                dark_g = gm.get('dark')
                if dark_g is not None and dark_g.shape == data_g.shape:
                    dark_exptime = masters.get('dark_exptime') or None
                    light_exptime = float(hdr.get('EXPTIME', 0) or 0) or None
                    # the run's one note on this is cli._note_dark_scaling
                    if dark_exptime and light_exptime and dark_exptime > 0:
                        dark_scale = light_exptime / dark_exptime
                    else:
                        dark_scale = 1.0
                    dark_scale *= masters.get('dark_scale_adjust') or 1.0   # dark_scale.py
                    data_g = data_g - dark_g * dark_scale
                    if bias_g is not None and bias_g.shape == data_g.shape:
                        data_g = data_g + bias_g * dark_scale

                flat_norm_g = gm.get('_flat_norm')
                if flat_norm_g is not None and flat_norm_g.shape == data_g.shape:
                    data_g = data_g / flat_norm_g

                if not bool(xp.all(xp.isfinite(data_g))):
                    return {'error': 'calibration produced non-finite values'}
                data_g = xp.clip(data_g, 0, None)

                # Back to the host: the hot-pixel passes, the session CFA probe and the
                # RCD/Malvar debayer are host-native. Keeping the frame on the device and
                # skipping the mosaic hot-pixel pass (the RGB pass after the debayer stood
                # in) clipped star peaks and left the session CFA probe without a sample:
                # Black Eye's stars went 3.8 -> 4.0 px against the CPU run.
                data = data_g.get()
            except Exception as _gpu_exc:
                # GPU calibration failed — disable for this shape and fall back to CPU
                _gpu_calib_cache[data.shape] = False
                _use_gpu_calib = False
                if _gpu_ctx.is_oom(_gpu_exc):
                    _gpu_ctx.free_pool()

        if not _use_gpu_calib:
            bias_arr = masters.get('bias')
            if bias_arr is not None and bias_arr.shape != data.shape:
                bias_arr = None

            dark_arr = masters.get('dark')
            if dark_arr is not None and dark_arr.shape != data.shape:
                dark_arr = None
            dark_scale = 1.0
            if dark_arr is not None:
                dark_exptime = masters.get('dark_exptime') or None
                light_exptime = float(hdr.get('EXPTIME', 0) or 0) or None
                # the run's one note on this is cli._note_dark_scaling
                if dark_exptime and light_exptime and dark_exptime > 0:
                    dark_scale = light_exptime / dark_exptime
                else:
                    dark_scale = 1.0
                dark_scale *= masters.get('dark_scale_adjust') or 1.0   # dark_scale.py

            flat_norm = masters.get('_flat_norm')  # pre-computed by caller when possible
            if flat_norm is None:
                flat_arr = masters.get('flat')
                if flat_arr is not None and flat_arr.shape == data.shape:
                    med = np.median(flat_arr)
                    if med > 1e-6:
                        zero_frac = float(np.mean(flat_arr < med * 0.05))
                        if zero_frac > 0.01:
                            safe_print(f"  WARNING: flat field has {zero_frac * 100:.1f}% near-zero "
                                       f"pixels -- possible sensor defects or bad flat")
                        flat_norm = np.clip(flat_arr / med, 0.4, 2.5)
            if flat_norm is not None and flat_norm.shape != data.shape:
                flat_norm = None

            # Bias, scaled dark, flat, non-finite check and the clip at zero, in one
            # pass when native (src/debayer.py::calibrate_frame).
            if _be16 is not None:
                data, _finite = calibrate_frame_be16(data, _be16, bias_arr, dark_arr, dark_scale,
                                                     flat_norm, out=_mosaic_buffer(data.shape))
            else:
                data, _finite = calibrate_frame(data, bias_arr, dark_arr, dark_scale, flat_norm)
            if not _finite:
                return {'error': 'calibration produced non-finite values'}
        if data.ndim == 2 and masters.get('hot_pixel_map') is not None:
            hot_map = masters['hot_pixel_map']
            if hot_map.shape == data.shape:
                data = (apply_hot_pixel_map_mono(data, hot_map) if _mono
                        else apply_hot_pixel_map_bayer(data, hot_map))
        if data.ndim == 2 and not _mono:
            # in place unless `data` is still the caller's preloaded array
            data = remove_hot_pixels_bayer(
                data, inplace=preloaded_data is None or data is not preloaded_data[0])
            _bayer_hot_fixed = True
    except Exception as e:
        return {'error': f'calibration error: {e}'}
    timings['calibrate'], _t = time.perf_counter() - _t, time.perf_counter()

    # --spike-reject: sharp cosmic-ray/hot-pixel spikes on the calibrated mosaic,
    # before the debayer spreads each over its neighbours (and before the session
    # CFA probe, so the probe measures the frame the pass will debayer).
    if spike_reject and isinstance(data, np.ndarray) and data.ndim == 2 and not _mono:
        try:
            data, _n_spk = remove_spikes_bayer(data)
        except Exception as e:
            _log.debug("_process_single_frame: spike rejection failed", exc_info=True)
            timings.setdefault(_SKIPPED, {})['--spike-reject'] = str(e) or type(e).__name__
    timings['spike_reject'], _t = time.perf_counter() - _t, time.perf_counter()

    # Row/column banding removal (--banding-removal): on the calibrated mosaic,
    # per colour plane, before debayering spreads a row offset across rows.
    if banding is not None:
        try:
            from src.banding import remove_banding_2d, remove_banding_bayer, remove_banding_rgb
            if hasattr(data, 'get'):
                data = data.get()
            _amt, _sig = banding
            data = (remove_banding_2d(data, _amt, _sig) if _mono
                    else remove_banding_bayer(data, _amt, _sig) if data.ndim == 2
                    else remove_banding_rgb(data, _amt, _sig))
        except Exception as e:
            _log.debug("_process_single_frame: banding removal failed", exc_info=True)
            timings.setdefault(_SKIPPED, {})['--banding-removal'] = str(e) or type(e).__name__
    timings['banding'], _t = time.perf_counter() - _t, time.perf_counter()

    # Session CFA probe (`_measure_session_cfa`): report what the per-frame
    # equalisation would measure on this calibrated mosaic, and stop.
    if cfa_probe:
        if data.ndim != 2 or hasattr(data, 'get') or _mono:
            return {'error': None, 'cfa_stats': None}
        _pb = session_bayer or autodetect_bayer_orientation(
            data, hdr.get('BAYERPAT', hdr.get('COLORTYP', 'RGGB')))
        return {'error': None, 'cfa_stats': cfa_frame_stats(data, _pb, debayer_method),
                'cfa_pattern': _pb}

    # Debayer
    try:
        if _mono:
            # not a mosaic: the calibrated plane is every channel (out_rgb: this frame's own
            # frame-store slot, as for the debayer)
            if out_rgb is not None and out_rgb.shape[:2] == data.shape:
                out_rgb[...] = np.asarray(data, dtype=np.float32)[:, :, None]
                rgb = out_rgb
            else:
                rgb = np.repeat(np.asarray(data, dtype=np.float32)[:, :, None], 3, axis=2)
            _rgb_owned = True
        elif data.ndim == 2:
            if session_bayer:
                # Orientation already resolved once for the whole session
                # (see pipeline.py's probe step) -- trust it instead of
                # re-running detection per frame.
                bayer = session_bayer
            else:
                bayer = hdr.get('BAYERPAT', hdr.get('COLORTYP', 'RGGB'))
                bayer = autodetect_bayer_orientation(data, bayer)
            # `data` is this frame's own calibrated mosaic, consumed by the debayer just
            # below: correct it where it lies instead of copying 25 MB
            data = green_equalize(data, pattern=bayer, inplace=True)
            # Malvar/VNG run on native/numpy, not cupy — transfer D→H if data is on GPU
            if debayer_method != 'bilinear' and hasattr(data, 'get'):
                data = data.get()
            # out_rgb: this frame's own frame-store slot (pool workers) -- the native RCD
            # writes there directly, so no 75 MB output buffer and no copy into the store
            rgb = debayer(data, pattern=bayer, method=debayer_method, out=out_rgb)
            _rgb_owned = True      # fresh from the debayer (or our own slot): editable in place
        else:
            rgb = data
            _rgb_owned = False     # the loaded array itself
    except Exception as e:
        return {'error': f'debayering error: {e}'}
    timings['debayer'], _t = time.perf_counter() - _t, time.perf_counter()

    # Hot pixel removal — returns (rgb_fixed, lum) to avoid recomputing luminance.
    try:
        if rgb.ndim != 3 or rgb.shape[2] < 1:
            return {'error': f'Invalid RGB shape: {rgb.shape}'}
        if _bayer_hot_fixed and _rgb_owned:
            # Hot pixels were already fixed on this frame's mosaic, where a star's
            # neighbouring samples protect it. The RGB pass flags any luminance pixel far
            # above its 3x3 median -- which is the peak of every undersampled star: on a
            # real Sculptor frame (FWHM ~2.7 px) 82% of the pixels it replaced were within
            # 3 px of a star centre and 24 of the 30 brightest stars lost their peak (to a
            # median 77%). Without it the stack's stars were 3% narrower against Siril and,
            # at matched sharpness, its noise went from 1.07/0.89/1.01 to 0.93/0.88/0.86 x
            # Siril's. Pre-debayered input and the GPU calibration path (no mosaic pass)
            # keep it.
            lum = None          # computed below only if white balance does not emit it
        else:
            rgb, lum = remove_hot_pixels_rgb_with_lum(rgb, inplace=_rgb_owned)
    except Exception as e:
        return {'error': f'hot pixel removal error: {e}'}
    timings['hotpix'], _t = time.perf_counter() - _t, time.perf_counter()

    # Vignetting/background calibration map (--vignette-map): must run here,
    # in native per-frame sensor space before registration warps this frame
    # to some session-specific orientation, and before white balance (which
    # would rescale channels by a different per-frame factor than whatever
    # the map was built under) -- see src/vignette_calib.py. rgb may still
    # be a CuPy array at this point (GPU calibration path keeps it on-device
    # through debayer); the map itself is always host numpy, so force host
    # here rather than requiring apply_vignette_correction to be GPU-aware.
    vignette_map = masters.get('vignette')
    if vignette_map is not None:
        try:
            from src.vignette_calib import apply_vignette_correction
            rgb = get_gpu().to_host(rgb)
            rgb = apply_vignette_correction(rgb, vignette_map, inplace=_rgb_owned)
        except Exception as e:
            return {'error': f'vignette correction error: {e}'}
    # Learned map (--learned-vignette): a fraction of the sky, scaled by this frame's own sky.
    vignette_frac = masters.get('vignette_frac')
    if vignette_frac is not None:
        try:
            from src.vignette_learn import apply_fraction
            rgb = get_gpu().to_host(rgb)
            rgb = apply_fraction(rgb, vignette_frac, inplace=_rgb_owned)
        except Exception as e:
            return {'error': f'learned vignette correction error: {e}'}
    timings['vignette'], _t = time.perf_counter() - _t, time.perf_counter()

    # White balance -- skipped under a nebula/light-pollution filter (e.g.
    # FILTER='Nebula'): grayworld/whitepatch both assume a neutral-color scene,
    # which a continuum-suppressing bandpass filter breaks.
    # wb_lum: luminance emitted by the white-balance pass itself, valid only when
    # nothing between here and the luminance recompute below touches rgb.
    wb_lum = None
    wb_validate = None   # (native stats, sample) of wb_lum, from the same pass
    # session-constant CA shifts with no channel to move leave rgb untouched
    # (apply_chromatic_aberration returns its input), so they do not void wb_lum
    _ca_noop = ca_shifts is not None and not any(ca_shifts.get(c) is not None for c in (0, 2))
    _rgb_rewritten_later = (ca_correction and not _ca_noop) or cosmic_ray_rejection or trail_reject
    wb: Dict[str, float] = {}
    try:
        _before = _colour_sample(rgb) if rgb.shape[2] == 3 else None
        if is_nebula_filter(hdr.get('FILTER')):
            if white_balance in ('grayworld', 'whitepatch') and not _warned_nebula_wb_skip:
                _warned_nebula_wb_skip.add(True)
                safe_print(f"  ℹ Nebula filter detected ({hdr.get('FILTER')}) -- "
                           f"skipping {white_balance} white balance")
        elif white_balance == 'grayworld':
            if _rgb_owned and not _rgb_rewritten_later:
                _into = (white_balance_grayworld_lum_into(rgb, out_lum)
                         if out_lum is not None else None)
                if _into is not None:
                    wb_lum, _wb_stats, _wb_sample = _into
                    wb_validate = (_wb_stats, _wb_sample)
                else:
                    rgb, wb_lum = white_balance_grayworld_lum(rgb)
            else:
                rgb = white_balance_grayworld(rgb, inplace=_rgb_owned)
        elif white_balance == 'whitepatch':
            rgb = white_balance_whitepatch(rgb)
        if _before is not None:
            wb = _wb_gains(_before, rgb)
    except Exception as e:
        return {'error': f'white balance error: {e}'}

    gpu = get_gpu()
    rgb = gpu.to_host(rgb)
    if _clip_mask is not None:
        try:
            if not (_rgb_owned and rgb.flags['WRITEABLE']):
                rgb = np.array(rgb, dtype=np.float32)
            if neutralise_clipped(rgb, _clip_mask, lum=wb_lum):
                wb_validate = None      # its statistics were of the luminance before
                if wb_lum is None:
                    lum = None          # recomputed below
        except Exception:
            _log.debug("_process_single_frame: clipped-core neutralising failed", exc_info=True)
    timings['white_balance'], _t = time.perf_counter() - _t, time.perf_counter()

    if ca_correction:
        try:
            if ca_shifts is not None:
                # Session-constant shifts measured once up front — CA is a
                # property of the optics, fixed in the sensor frame; only the
                # (cheap) warp runs per frame.
                rgb = apply_chromatic_aberration(rgb, ca_shifts)
            else:
                rgb = correct_chromatic_aberration(rgb)
        except Exception:
            _log.debug("_process_single_frame: ignored error", exc_info=True)
    timings['ca_correction'], _t = time.perf_counter() - _t, time.perf_counter()

    if cosmic_ray_rejection:
        try:
            rgb = lacosmic_reject(rgb)
        except Exception:
            _log.debug("_process_single_frame: ignored error", exc_info=True)
    timings['cosmic_ray_rejection'], _t = time.perf_counter() - _t, time.perf_counter()

    # Satellite / aircraft trail rejection — erase long straight streaks before
    # the frame enters the stack (robust even at low frame counts, where
    # sigma-clip can't reject them).
    if trail_reject:
        try:
            from src.trail_reject import reject_trails
            rgb, _ = reject_trails(rgb, verbose=False)
        except Exception:
            _log.debug("_process_single_frame: ignored error", exc_info=True)
    timings['trail_reject'], _t = time.perf_counter() - _t, time.perf_counter()

    # Recompute lum only when white balance or post-processing changed the image.
    try:
        if wb_lum is not None:
            lum = wb_lum
        elif white_balance != 'none' or ca_correction or cosmic_ray_rejection or lum is None:
            lum = luminance(np.ascontiguousarray(rgb))
        else:
            lum = np.asarray(lum)  # ensure host numpy array
    except Exception as e:
        return {'error': f'luminance computation error: {e}'}
    timings['lum_recompute'], _t = time.perf_counter() - _t, time.perf_counter()

    # Per-frame polynomial gradient removal (degree-2 background subtraction)
    if pre_gradient_removal:
        try:
            lum = _pre_gradient_removal(rgb)
        except Exception:
            _log.debug("_process_single_frame: ignored error", exc_info=True)
    timings['pre_gradient_removal'], _t = time.perf_counter() - _t, time.perf_counter()

    frame_stats = collect_frame_statistics(lum)
    if wb_validate is not None and lum is wb_lum:      # nothing has replaced it since
        is_valid, validation_error = validate_image_data(lum,
                                                         native_stats=wb_validate[0],
                                                         sample=wb_validate[1],
                                                         frame_stats=frame_stats)
    else:
        is_valid, validation_error = validate_image_data(
            lum, frame_stats=frame_stats)
    if not is_valid:
        return {'error': f'validation failed: {validation_error}'}
    timings['validate'], _t = time.perf_counter() - _t, time.perf_counter()

    metrics = {} if skip_quality else compute_quality_metrics(
        lum, level='quick' if quick_quality else quality_level,
        advanced_metrics=advanced_metrics, frame_stats=frame_stats)
    if metrics:
        try:
            _exptime = float(header.get('EXPTIME', 0) or 0)
            # the estimate's scale is ISO; a DWARF GAIN (0, 60, ...) is not on it: the
            # default, as for a header without a setting
            from src.camera_profile import setting_is_not_gain
            _setting = (None if setting_is_not_gain(header)
                        else header_get_first(header, CAMERA_SETTING_KEYS, cast=float))
            _gain = _setting if _setting and _setting > 0 else 100.0
            metrics['bortle_estimate'] = estimate_bortle(metrics.get('background', 0.0), _exptime, _gain)
        except (ValueError, TypeError):
            metrics['bortle_estimate'] = None
        metrics.update(wb)
    timings['quality'], _t = time.perf_counter() - _t, time.perf_counter()

    return {'rgb': rgb, 'lum': lum, 'metrics': metrics, 'error': None, 'timings': timings, 'wb': wb}


# Module-level state for parallel workers (must be module-level for pickling)
_worker_masters: Dict[str, Any] = {}
_worker_trail_reject: bool = False  # per-session trail-rejection flag for pool workers
_worker_banding: Optional[tuple] = None  # (amount, sigma) for pool workers, or None
_worker_spike_reject: bool = False  # --spike-reject flag for pool workers
_warned_nebula_wb_skip: set = set()  # dedup nebula-filter white-balance-skip notice

# GPU calibration probe cache — probed once per unique frame size per session
_gpu_calib_cache: Dict[Tuple[int, int], bool] = {}
_gpu_calib_lock = threading.Lock()

# Per-thread scratch for the calibrated mosaic of the fused BITPIX=16 load+calibrate:
# that mosaic lives only inside one `_process_single_frame` call (hot pixels are fixed
# in place, green equalisation is in place, the debayer reads it into its own output),
# so reusing one buffer skips a fresh 25 MB allocation the OS zero-fills on first touch.
_mosaic_scratch = threading.local()


def _mosaic_buffer(shape) -> np.ndarray:
    buf = getattr(_mosaic_scratch, 'buf', None)
    if buf is None or buf.shape != tuple(shape):
        buf = np.empty(shape, np.float32)
        _mosaic_scratch.buf = buf
    return buf


_gpu_masters: Dict[str, Any] = {}        # GPU-resident copies of master arrays
_gpu_masters_sig: Optional[Tuple] = None  # the host arrays they were uploaded from

_GPU_MASTER_KEYS = ('bias', 'dark', 'flat', '_flat_norm', 'hot_pixel_map')


def _masters_sig(masters: Dict) -> Tuple:
    """The host master arrays themselves, compared by identity.

    A (shape, dtype) signature matched every target from the same sensor, so
    the next target in the process was calibrated with the previous target's
    GPU-side dark/flat -- even one with no dark at all. Holding the arrays
    (not their ``id()``) means a freed array's address can't be reused into a
    false match.
    """
    return tuple(masters.get(k) for k in _GPU_MASTER_KEYS)


def _same_masters(a: Optional[Tuple], b: Optional[Tuple]) -> bool:
    return a is not None and b is not None and all(x is y for x, y in zip(a, b))


def _ensure_gpu_masters(masters: Dict, gpu) -> None:
    """Upload master calibration arrays to GPU; re-uploads (and drops the
    per-shape calibration probe results) when the host masters change."""
    global _gpu_masters, _gpu_masters_sig
    sig = _masters_sig(masters)
    if _same_masters(sig, _gpu_masters_sig) and _gpu_masters:
        return
    _gpu_calib_cache.clear()
    xp = gpu.xp
    result: Dict[str, Any] = {}
    for key in _GPU_MASTER_KEYS:
        arr = masters.get(key)
        if isinstance(arr, np.ndarray):
            result[key] = xp.asarray(arr)
        elif arr is not None:
            result[key] = arr
    # Derive GPU _flat_norm if not pre-computed
    if result.get('_flat_norm') is None and result.get('flat') is not None:
        flat_g = result['flat']
        med = float(xp.median(flat_g))
        if med > 1e-6:
            result['_flat_norm'] = xp.clip(flat_g / med, 0.4, 2.5)
    for key, val in masters.items():
        if key not in result:
            result[key] = val
    _gpu_masters = result
    _gpu_masters_sig = sig


def _probe_gpu_calibration(H: int, W: int, gpu, masters: Dict) -> bool:
    """Benchmark CPU vs GPU for one frame's calibration.

    Measures CPU numpy (dark/flat ops) vs GPU path (PCIe H→D transfer + CuPy ops).
    Masters are assumed pre-uploaded to GPU.  Returns True if GPU wins.
    """
    import time
    xp = gpu.xp
    has_dark = masters.get('dark') is not None
    has_flat = masters.get('_flat_norm') is not None or masters.get('flat') is not None

    rng = np.random.default_rng(0)
    frame_np = rng.random((H, W)).astype(np.float32)
    dark_np  = np.full((H, W), 0.05, dtype=np.float32) if has_dark else None
    flat_np  = np.ones((H, W), dtype=np.float32)        if has_flat else None
    dark_g   = xp.asarray(dark_np) if dark_np is not None else None
    flat_g   = xp.asarray(flat_np) if flat_np is not None else None

    N = 8
    # CPU warmup
    for _ in range(2):
        d = frame_np.copy()
        if dark_np is not None: d -= dark_np
        if flat_np is not None: d /= flat_np
    t0 = time.perf_counter()
    for _ in range(N):
        d = frame_np.copy()
        if dark_np is not None: np.subtract(d, dark_np, out=d)
        if flat_np is not None: d /= flat_np
    cpu_s = (time.perf_counter() - t0) / N

    try:
        # GPU warmup (H→D transfer included; masters already on device)
        for _ in range(3):
            d_g = xp.asarray(frame_np)
            if dark_g is not None: d_g -= dark_g
            if flat_g is not None: d_g /= flat_g
            xp.cuda.Device(0).synchronize()
        t0 = time.perf_counter()
        for _ in range(N):
            d_g = xp.asarray(frame_np)
            if dark_g is not None: d_g -= dark_g
            if flat_g is not None: d_g /= flat_g
        xp.cuda.Device(0).synchronize()
        gpu_s = (time.perf_counter() - t0) / N
    except Exception:
        return False

    winner = 'GPU' if gpu_s < cpu_s else 'CPU'
    safe_print(f"  Calibration probe {W}x{H}: "
               f"CPU {cpu_s*1000:.1f}ms  GPU {gpu_s*1000:.1f}ms  -> {winner} path selected")
    return gpu_s < cpu_s


# Per-worker rayon thread cap — see _pin_worker_to_single_thread. Isolated
# lacosmic_reject_native scaling (1/2/4/8/16 threads -> 3865/2150/1118/680/603
# ms) argued for capping at 4 rather than 1, to keep some of that speedup. But
# a real 233-frame production run with n_workers == os.cpu_count() (Phase 1
# already saturates every core one-frame-per-process) showed the cap=4 choice
# was net negative: lacosmic's real per-call cost was 7955ms/frame under
# n_workers x 4 = 64-thread oversubscription -- *worse* than the isolated
# fully-serial 1-thread number (3865ms), let alone the 4-thread one (1118ms).
# When workers already equal core count, any per-worker internal parallelism
# is oversubscription by construction; there's no free core left for rayon to
# use. 1 thread avoids that regardless of what isolated (uncontended)
# benchmarks show.
_RAYON_WORKER_CAP = 1


def phase1_layout(args, n: int) -> Tuple[int, int]:
    """(worker processes, native threads per worker) for Phase 1's process pool.

    Default: single-threaded workers on three quarters of the *physical* cores (6 x 1 on
    an 8-core / 16-thread CPU). Phase 1 is bound by memory traffic, not cores: on a
    Ryzen 7 5800H with dual-channel DDR4 a frame took 172 ms alone and 850 ms under
    8 x 2 workers, while an in-cache loop slowed only 2.4x at 16 threads. Phase 1 alone,
    alternating runs: Sunflower (158 frames) 8 x 2 30.6 / 30.7 s, 6 x 1 28.3 / 27.6 s,
    4 x 2 27.7 / 27.4 s, 8 x 1 29.3 / 27.9 s; Messier 101 (214) 8 x 2 42.8 / 43.4 s,
    6 x 1 38.3 / 40.5 s, 4 x 2 41.0 / 44.9 s. Fewer workers also hold fewer frames:
    16 single-threaded processes held 16.5 GB on a 178-frame Sculptor subset (8 x 2:
    8.9 GB). An explicit -j N keeps N single-threaded workers, as before."""
    if getattr(args, 'parallel', 0) and args.parallel > 0:
        return max(1, min(args.parallel, n)), _RAYON_WORKER_CAP
    logical = os.cpu_count() or 4
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or max(1, logical // 2)
    except Exception:
        physical = max(1, logical // 2)
    workers = max(1, min(3 * physical // 4, n))
    return workers, 1


def phase1_thread_workers(args, n: int, available: int) -> int:
    """Choose the worker count for the non-process Phase 1 path."""
    requested = getattr(args, 'parallel', 0)
    if requested and requested > 0:
        return max(1, min(requested, n))
    return min(available, n)


def _pin_worker_to_single_thread(rayon_threads: int = _RAYON_WORKER_CAP) -> None:
    """Bound (not necessarily eliminate) each worker process's internal
    threading, so Phase 1's ProcessPoolExecutor parallelism (one process per
    worker, already using all cores) isn't multiplied by each worker ALSO
    spinning up a full-core-count thread pool internally.

    Two different libraries need two different treatments here, found by
    measuring rather than assuming:

    - BLAS/OpenMP (numpy/scipy) is pinned to exactly 1 thread. It has no
      per-call algorithmic dependency on parallelism in our usage (small
      per-frame arrays), and confirmed by measurement: with W worker
      processes each defaulting to `cores` internal threads, that's up to
      W x cores OS threads fighting over `cores` physical cores — pinning
      to 1 measurably cut Calibrate/Debayer time (~25-28%).

    - rayon (our own native kernels — lacosmic, median filter, debayer,
      etc.) is capped at a small number instead of 1. Unlike BLAS, these
      calls ARE where the real per-frame work happens, and forcing them
      fully serial costs a lot: measured 603ms (full/no-contention) vs
      3865ms (1 thread) for lacosmic_reject_native on a full-res frame —
      6.4x slower. Capping at _RAYON_WORKER_CAP keeps most of that speedup
      (~3.5x back at 4 threads) while bounding worst-case oversubscription
      to workers x _RAYON_WORKER_CAP instead of workers x cores.

    rayon and MKL read their variables at first use, so setting them here (in the
    pool initializer, before any task runs) takes effect. OpenBLAS reads its own
    while numpy loads, which is before this runs: src/__init__.py sets that one.
    """
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = '1'
    os.environ['RAYON_NUM_THREADS'] = str(max(1, int(rayon_threads)))
    exit_with_parent()


def phase1_uses_gpu(args: argparse.Namespace) -> bool:
    """Whether Phase 1 runs its GPU thread path (vs the CPU process pool).

    Only the bias/dark/flat calibration runs on the GPU; the frame then returns
    to the host for the hot-pixel passes, the debayer and everything after, so
    the stack is bit-identical to the CPU pool's. The GPU thread path's worker
    count is capped by VRAM (``max_gpu_workers``: 5 on a 4 GB RTX 3050 against
    16 CPU workers): on Black Eye (26 frames) Phase 1 took 8.6 s against 9.3 s
    on the pool, and an older build measured 54 s against ~37 s elsewhere. ``auto`` therefore keeps the GPU path
    only when VRAM is not the constraint -- at least one GPU worker per core --
    or when the run is sequential anyway (``-j 1``: one GPU-calibrated thread
    beats one CPU thread). Pool workers are spawned without a GPU context, so
    the CPU pool never touches the card; later phases still use it.

    Decided once per Phase 1 and remembered on ``args._phase1_gpu`` so the
    session-CFA probe and a checkpoint reload agree with the frame pass.
    """
    gpu = get_gpu()
    if not gpu.active:
        return False
    cached = getattr(args, '_phase1_gpu', None)
    if cached is not None:
        return bool(cached)
    mode = getattr(args, 'gpu_phase1', 'auto') or 'auto'
    if mode == 'on':
        use = True
    elif mode == 'off':
        use = False
    elif getattr(args, 'parallel', 1) == 1:
        use = True
    else:
        cores = os.cpu_count() or 4
        gpu_workers = gpu.max_gpu_workers(Config.GPU_PHASE1_WORKER_MB,
                                          Config.GPU_VRAM_RESERVE_MB)
        use = gpu_workers >= cores
        if not use:
            safe_print(f"  GPU: Phase 1 on the CPU process pool ({cores} workers) -- "
                       f"VRAM fits only {gpu_workers} GPU workers and most Phase 1 "
                       f"work is CPU-native (force with --gpu-phase1 on)")
    args._phase1_gpu = use
    return use


def _gpu_quality_pool_size(n_workers: int, cpu_count: int, n_frames: int) -> int:
    """Thread count for ``execute_frame_processing``'s GPU-mode quality pool.

    Runs concurrently with ``n_workers`` GPU threads in the same process --
    neither pool is rayon/BLAS-thread-pinned the way CPU mode's
    ``ProcessPoolExecutor`` workers are (that pinning only runs in a fresh
    subprocess's own initializer, which a ``ThreadPoolExecutor`` never
    spawns), so an unbounded quality pool stacks a full ``cpu_count`` more OS
    threads on top of the GPU workers, each independently capable of
    launching full-core-count native rayon parallelism for its own
    (still-CPU-only) work -- real oversubscription, measured on a real
    4GB-card session. Capped so the two pools' thread counts together stay
    near the physical core budget instead of stacking on top of each other.
    """
    return max(1, min(cpu_count - n_workers, n_frames))


def _banding_cfg(args) -> Optional[tuple]:
    """(amount, sigma) when --banding-removal is on, else None. Carried to pool
    workers through the initializer (like trail_reject), not the task tuple."""
    if not getattr(args, 'banding_removal', False):
        return None
    return (float(getattr(args, 'banding_amount', 1.0)),
            float(getattr(args, 'banding_sigma', 3.0)))


def _share_masters(masters: Dict[str, Any]) -> Tuple[list, Dict[str, tuple], Dict[str, Any]]:
    """Split *masters* for pool workers: numpy arrays go into shared memory
    (returned as the blocks to unlink plus name -> (shm_name, dtype, shape)
    specs), everything else -- scalars such as ``dark_exptime`` -- is
    returned as a plain dict passed through the initializer.

    The scalars used to be dropped, so every worker saw no ``dark_exptime``
    and subtracted a dark of a different exposure unscaled.
    """
    shm_blocks: list = []
    shm_specs: Dict[str, tuple] = {}
    scalars: Dict[str, Any] = {}
    for name, arr in masters.items():
        if arr is None or name.startswith('_shm_'):
            continue
        if not isinstance(arr, np.ndarray):
            scalars[name] = arr
            continue
        arr_c = np.ascontiguousarray(arr)
        shm = SharedMemory(create=True, size=arr_c.nbytes)
        shm_arr = np.ndarray(arr_c.shape, dtype=arr_c.dtype, buffer=shm.buf)
        shm_arr[:] = arr_c
        shm_blocks.append(shm)
        shm_specs[name] = (shm.name, arr_c.dtype.str, arr_c.shape)
    return shm_blocks, shm_specs, scalars


def _init_worker_shm(shm_specs: Dict[str, tuple], trail_reject: bool = False,
                     banding: Optional[tuple] = None,
                     session_cfa: Optional[dict] = None,
                     scalar_masters: Optional[Dict[str, Any]] = None,
                     spike_reject: bool = False, rayon_threads: int = _RAYON_WORKER_CAP) -> None:
    """Initializer for pool workers — attach to shared-memory calibration arrays.

    *shm_specs* maps master name → (shm_name, dtype_str, shape).  Workers
    attach (read-only view) without copying data or touching the filesystem.
    *trail_reject* is a per-session flag stashed in a module global so it need
    not be threaded through the per-frame task tuple.
    """
    _pin_worker_to_single_thread(rayon_threads)
    global _worker_masters, _worker_trail_reject, _worker_banding, _worker_spike_reject
    _worker_trail_reject = bool(trail_reject)
    _worker_spike_reject = bool(spike_reject)
    _worker_banding = banding
    set_session_cfa(session_cfa)
    _worker_masters = dict(scalar_masters or {})
    for name, (shm_name, dtype_str, shape) in shm_specs.items():
        shm = SharedMemory(name=shm_name, create=False)
        arr = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=shm.buf)
        # Keep shm alive for the process lifetime; store both so we can close later.
        _worker_masters[name] = arr
        _worker_masters[f'_shm_{name}'] = shm


def _measure_session_ca(frames: List[FrameInfo], args) -> Optional[dict]:
    """Median CA channel shifts from a few sample frames, or None to fall
    back to per-frame measurement.

    Lateral chromatic aberration is a property of the optics, fixed in the
    sensor frame for a whole session (field rotation moves the sky, not the
    lens), so measuring it on every frame re-derives the same constant ~200
    times. Three frames spread through the session are measured (in
    parallel) on uncalibrated debayered data — dark/flat correction shifts
    no channel structure and the correlation is global — and the medians are
    applied to every frame. Requires >=2 agreeing samples per channel;
    returns None (per-frame fallback) otherwise. Skipped for short sessions
    where the measurement overhead wouldn't pay back.
    """
    if not getattr(args, 'ca_correction', False) or len(frames) < 12:
        return None
    n = len(frames)
    idxs = sorted({n // 6, n // 2, (5 * n) // 6})
    _sb = getattr(args, '_session_bayer', None)

    def _one(i: int):
        data, hdr = load_frame(frames[i].path)
        if data is None or data.size == 0:
            return None
        if data.ndim == 2:
            if _sb:
                bayer = _sb
            else:
                bayer = hdr.get('BAYERPAT', hdr.get('COLORTYP', 'RGGB'))
                bayer = autodetect_bayer_orientation(np.asarray(data), bayer)
            data = green_equalize(np.asarray(data), pattern=bayer)
            rgb = debayer(np.asarray(data), pattern=bayer, method='bilinear')
        else:
            rgb = data
        # With --use-gpu the main process's debayer returns a cupy array, and
        # np.ascontiguousarray on it raised inside this probe: every sample was
        # lost, so each Phase 1 worker measured CA itself (3.3 s/frame).
        return measure_chromatic_aberration(
            np.ascontiguousarray(get_gpu().to_host(rgb), dtype=np.float32))

    samples = []
    try:
        with ThreadPoolExecutor(max_workers=len(idxs)) as ex:
            for fut in [ex.submit(_one, i) for i in idxs]:
                try:
                    s = fut.result()
                    if s is not None:
                        samples.append(s)
                except Exception:
                    _log.debug("_measure_session_ca: ignored error", exc_info=True)
    except Exception:
        return None

    out: dict = {}
    measured_any = False
    for c in (0, 2):
        vals = [s[c] for s in samples if s.get(c) is not None]
        if len(vals) >= 2:
            measured_any = True
            sy = float(np.median([v[0] for v in vals]))
            sx = float(np.median([v[1] for v in vals]))
            # Sub-threshold skip: correcting less than a quarter pixel does
            # more harm than good — the Lanczos resample costs time and adds
            # mild ringing, while a <0.25px channel offset is invisible under
            # a ~5px FWHM PSF. None here means "measured, negligible": the
            # apply step becomes a no-op rather than falling back to
            # per-frame measurement.
            if max(abs(sy), abs(sx)) < Config.CA_MIN_SHIFT_PX:
                out[c] = None
            else:
                out[c] = (sy, sx)
        else:
            out[c] = None
    if not measured_any:
        return None  # measurement failed -> per-frame fallback
    if out[0] is None and out[2] is None:
        safe_print("  CA correction: measured shifts below "
                   f"{Config.CA_MIN_SHIFT_PX}px — no correction needed")
    return out


def _measure_session_cfa(frames: List[FrameInfo], masters: Dict[str, Any],
                         args) -> Optional[dict]:
    """Session-constant G1/G2 gain and 2x2 green offsets (see debayer.py's
    "Session-constant CFA equalisation"), or None to keep the per-frame path.

    A few frames spread through the session go through the real calibration
    (masters, dark scaling, flat, hot pixels) and report what the per-frame
    equalisation would have measured; `combine_cfa_stats` takes the median and
    refuses a session whose samples disagree. Malvar/RCD only, and not for
    short sessions where the probe would not pay back.
    """
    if (not getattr(args, 'session_cfa_eq', True)
            or len(frames) < Config.SESSION_CFA_MIN_FRAMES
            or getattr(args, 'debayer_method', 'rcd') not in ('malvar', 'rcd')):
        # (GPU Phase 1 included: its frames return to the host after calibration
        # and take the same RCD/Malvar debayer)
        return None
    n = len(frames)
    k = min(Config.SESSION_CFA_PROBE_FRAMES, n)
    idxs = sorted({int((j + 0.5) * n / k) for j in range(k)})
    _sb = getattr(args, '_session_bayer', None)

    def _one(i: int):
        # CPU calibration, as the pool workers that will apply the result run it
        return _process_single_frame(frames[i].path, {}, masters, args.debayer_method,
                                     args.white_balance, session_bayer=_sb, cfa_probe=True,
                                     allow_gpu=False,
                                     spike_reject=getattr(args, 'spike_reject', False))

    samples, patterns = [], set()
    try:
        with ThreadPoolExecutor(max_workers=min(4, len(idxs))) as ex:
            for fut in [ex.submit(_one, i) for i in idxs]:
                try:
                    res = fut.result()
                except Exception:
                    continue
                if res.get('error') or res.get('cfa_stats') is None:
                    continue
                samples.append(res['cfa_stats'])
                patterns.add(res.get('cfa_pattern'))
    except Exception:
        return None
    if len(patterns) != 1:      # nothing measured, or frames disagree about the pattern
        return None
    return combine_cfa_stats(samples, patterns.pop())


def _fmt_cfa(cfg: dict) -> str:
    return (f"G2 gain {cfg['gain']:.5f}, 2x2 green offsets "
            + ", ".join(f"{x:+.2f}" for x in cfg['grid']) + " ADU"
            + ("" if cfg['apply_grid'] else " (negligible: not applied)"))


def _with_session_cfa(fn):
    """The session CFA values live in a debayer.py global the pool initialiser and
    the sequential/thread paths both read; clear it when the phase ends so a later
    target, or a caller debayering a single frame, never inherits this session's."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        finally:
            set_session_cfa(None)
    return wrapper


def _prepare_session_cfa(frames: List[FrameInfo], masters: Dict[str, Any], args) -> Optional[dict]:
    """Measure (or reuse) the session CFA values, install them for this process
    and remember them on ``args`` so the reload pass applies the same ones."""
    if hasattr(args, '_session_cfa'):
        cfg = args._session_cfa
    else:
        cfg = _measure_session_cfa(frames, masters, args)
        args._session_cfa = cfg
        if cfg is not None:
            safe_print(f"  CFA equalisation: session-constant from {cfg['n']} frames "
                       f"({_fmt_cfa(cfg)}) -- replaces per-frame medians")
    set_session_cfa(cfg)
    return cfg


def _fmt_ca(s: Optional[Tuple[float, float]]) -> str:
    return f"({s[1]:+.2f}, {s[0]:+.2f})px" if s is not None else "none"


def _worker_ready() -> None:
    """No-op pool task: submitting one per worker makes the executor spawn them all now."""
    return None


def _parallel_frame_worker(
        args_tuple: tuple) -> Tuple[int, Optional[dict], Optional[str], Optional[dict]]:
    """Worker function for ProcessPoolExecutor. Must be module-level for pickling."""
    (path, frame_idx, debayer_method, white_balance,
     mm_rgb_path, mm_lum_path, rgb_shape, lum_shape,
     ca_correction, cosmic_ray_rejection, advanced_metrics, session_bayer,
     pre_gradient_removal, skip_quality, ca_shifts) = args_tuple[:15]
    if len(args_tuple) > 15:
        # session CFA values sent with the task (the pool was started before they were
        # measured, so its initializer could not carry them)
        set_session_cfa(args_tuple[15])
    global _worker_masters
    from src.frame_store import COMPRESSED_PREFIX, FILES_PREFIX, open_frame_array
    # a frame-indexed store (compressed, or one file per frame): reads are copies, so the
    # finished frame is written back as a whole
    compressed_store = mm_rgb_path.startswith((COMPRESSED_PREFIX, FILES_PREFIX))
    mem_rgb = open_frame_array(mm_rgb_path, 'float32', rgb_shape)
    slot = (np.empty(rgb_shape[1:], dtype=np.float32) if compressed_store
            else mem_rgb[frame_idx])
    mem_lum = open_frame_array(mm_lum_path, 'float32', lum_shape)
    lum_slot = (np.empty(lum_shape[1:], dtype=np.float32) if compressed_store
                else mem_lum[frame_idx])
    result = _process_single_frame(path, {}, _worker_masters, debayer_method, white_balance,
                                   out_rgb=slot,
                                   out_lum=lum_slot,
                                   ca_correction=ca_correction,
                                   cosmic_ray_rejection=cosmic_ray_rejection,
                                   advanced_metrics=advanced_metrics,
                                   skip_quality=skip_quality,
                                   session_bayer=session_bayer,
                                   pre_gradient_removal=pre_gradient_removal,
                                   ca_shifts=ca_shifts,
                                   trail_reject=_worker_trail_reject,
                                   banding=_worker_banding,
                                   spike_reject=_worker_spike_reject,
                                   quality_level='gate')
    if result.get('error'):
        return (frame_idx, None, result['error'], None)

    metrics_clean = dict(result['metrics'])
    timings = result.get('timings', {})

    _t = time.perf_counter()
    try:
        def _is(a, b):
            return (isinstance(a, np.ndarray) and a.shape == b.shape
                    and a.__array_interface__['data'][0] == b.__array_interface__['data'][0])
        rgb = result['rgb']
        if compressed_store:
            # The worker's slot is a decompressed temporary array, not a shared
            # writable view; commit the finished frame as one compressed chunk.
            mem_rgb[frame_idx] = rgb
            mem_lum[frame_idx] = result['lum']
        elif not _is(rgb, slot):        # a step replaced the debayered array: copy it in
            mem_rgb[frame_idx] = rgb
        if not compressed_store and not _is(result['lum'], lum_slot):
            # The white-balance pass may have written luminance directly.
            mem_lum[frame_idx] = result['lum']
        # Flush deferred to main process after all workers complete — flushing
        # the entire memmap on every frame causes excessive concurrent I/O.
        del mem_rgb, mem_lum, slot, lum_slot
    except Exception as e:
        if compressed_store:
            raise RuntimeError(f"compressed frame-store write failed for frame {frame_idx}: {e}") from e
        return (frame_idx, None, f'memmap write error: {e}', None)
    timings['memmap_write'] = time.perf_counter() - _t

    return (frame_idx, metrics_clean, None, timings)


def _check_cancel(args: argparse.Namespace) -> None:
    """Raise ``RunCancelled`` when the GUI's cancel button has been pressed
    (``RunManager.cancel()``, ``args._cancel_event``). A plain CLI run never
    sets this, so it's a no-op there. Called between frames -- not inside a
    worker, which has already committed to processing the frame it picked
    up -- so cancelling stops new work starting, not work in flight."""
    check_cancel(getattr(args, '_cancel_event', None),
                 "cancelled during Phase 1 frame processing")


@_with_session_cfa
def execute_frame_processing(
    lights: List[FrameInfo],
    masters: Dict[str, Optional[np.ndarray]],
    args: argparse.Namespace,
    mem_rgb: np.ndarray,
    mem_lum: np.ndarray,
    mm_rgb_path: str,
    mm_lum_path: str,
    cached_lums: list,
    rgb_shape: tuple,
    lum_shape: tuple,
    rejected_reasons: dict,
    stats: ProcessingStats,
) -> None:
    """Process all light frames and write results to memmaps.

    Selects between ProcessPool, ThreadPool, or sequential execution.
    Mutates lights[*].metrics / .accepted and rejected_reasons in-place.
    """
    # Aggregate per-step timing (sum of per-frame seconds) across whichever
    # dispatch path runs below, so Phase 1 can report which sub-step actually
    # dominates "Quality+Load" instead of leaving it as one opaque number.
    _step_totals: Dict[str, float] = {}
    _step_frames = 0
    _skipped: Dict[str, List[str]] = {}     # option -> one reason per frame it failed on
    _worker_count_used = 1  # updated below once the real dispatch path is known
    _wv_thumb_count = [0]   # accepted frames seen, for per-frame thumbnails

    def _accum(timings: Optional[dict]) -> None:
        nonlocal _step_frames
        if not timings:
            return
        _step_frames += 1
        for option, reason in timings.pop(_SKIPPED, {}).items():
            _skipped.setdefault(option, []).append(reason)
        for k, v in timings.items():
            _step_totals[k] = _step_totals.get(k, 0.0) + v

    n = len(lights)
    if hasattr(args, '_phase1_gpu'):
        del args._phase1_gpu            # a new Phase 1 re-decides GPU vs CPU pool
    use_process_pool = (getattr(args, 'parallel', 1) != 1
                        and processes_available()
                        and not phase1_uses_gpu(args)
                        and n >= 4)

    # Pre-compute flat_norm once (with rotation correction) so workers don't redo it.
    _build_flat_norm(masters, lights)
    if hasattr(args, '_session_cfa'):
        del args._session_cfa           # a new Phase 1 measures its own session
    # The process pool is started first and its workers spawn and import while the
    # session probes (CFA statistics, chromatic aberration) run; on Windows the spawn
    # alone took ~3 s and used to wait for them.
    _session_cfa = None if use_process_pool else _prepare_session_cfa(lights, masters, args)

    if use_process_pool:
        # Auto: use all cores (RAM cap below governs the real limit). The old
        # hard cap of 8 throttled Phase 1 on high-core machines; -j N overrides.
        workers, _rayon_threads = phase1_layout(args, n)

        # Cap workers so total frame-data memory stays within available RAM.
        # Each worker peak: raw Bayer + calibration intermediates (~3×raw) + RGB + Python overhead.
        try:
            import psutil
            avail_mb = psutil.virtual_memory().available / 1e6
            H_f, W_f = rgb_shape[1], rgb_shape[2]
            bayer_mb = H_f * W_f * 4 / 1e6
            rgb_mb   = H_f * W_f * 3 * 4 / 1e6
            per_worker_mb = bayer_mb * 4 + rgb_mb + 200  # 4× bayer for cal intermediates + RGB + Python
            safe_workers = max(1, int(avail_mb / per_worker_mb))
            if safe_workers < workers:
                safe_print(f"  NOTE: limiting workers {workers}→{safe_workers} "
                           f"(avail RAM {avail_mb:.0f} MB, ~{per_worker_mb:.0f} MB/worker)")
                workers = safe_workers
        except Exception:
            _log.debug("execute_frame_processing: ignored error", exc_info=True)

        _worker_count_used = max(workers, 1)
        safe_print(f"  Processing {n} frames in parallel ({workers} workers x {_rayon_threads} native threads)...")

        # Share calibration arrays via shared memory — zero disk I/O, one copy
        # in RAM shared across all workers (read-only view per worker process).
        shm_blocks, shm_specs, scalar_masters = _share_masters(masters)

        _ca = getattr(args, 'ca_correction', False)
        _cr = getattr(args, 'cosmic_ray_rejection', False)
        _adv = getattr(args, 'advanced_metrics', True)
        _sb = getattr(args, '_session_bayer', None)
        _pgr = getattr(args, 'pre_gradient_removal', False)
        _tr = getattr(args, 'trail_reject', False)

        def _new_pool(k: int) -> ProcessPoolExecutor:
            return ProcessPoolExecutor(max_workers=k, mp_context=mp_context(),
                                       initializer=_init_worker_shm,
                                       initargs=(shm_specs, _tr, _banding_cfg(args),
                                                 None, scalar_masters,
                                                 getattr(args, 'spike_reject', False),
                                                 _rayon_threads))

        try:
            with _new_pool(workers) as pool:
                # start every worker now (one trivial task each): they spawn and import
                # while the main process measures the session below
                try:
                    for _ in range(workers):
                        pool.submit(_worker_ready)
                except BrokenProcessPool:       # pool_results starts another
                    _log.debug("a worker died while starting", exc_info=True)
                # The two session probes are independent: measure them concurrently. The
                # session CFA values are installed only after both finish, so the CA
                # measurement's green_equalize never sees them half-way (deterministic).
                with ThreadPoolExecutor(max_workers=2) as _pre:
                    _f_cfa = (None if hasattr(args, '_session_cfa')
                              else _pre.submit(_measure_session_cfa, lights, masters, args))
                    _f_ca = _pre.submit(_measure_session_ca, lights, args) if _ca else None
                    _ca_shifts = _f_ca.result() if _f_ca is not None else None
                    if _f_cfa is not None:
                        args._session_cfa = _f_cfa.result()
                        if args._session_cfa is not None:
                            safe_print(f"  CFA equalisation: session-constant from "
                                       f"{args._session_cfa['n']} frames ({_fmt_cfa(args._session_cfa)}) "
                                       f"-- replaces per-frame medians")
                _session_cfa = _prepare_session_cfa(lights, masters, args)
                if _ca_shifts is not None:
                    safe_print(f"  CA correction: session-constant shifts "
                               f"R={_fmt_ca(_ca_shifts.get(0))} B={_fmt_ca(_ca_shifts.get(2))} "
                               f"(measured once, applied per frame)")
                tasks = [(lights[i].path, i, args.debayer_method, args.white_balance,
                          mm_rgb_path, mm_lum_path, rgb_shape, lum_shape, _ca, _cr, _adv, _sb, _pgr,
                          False, _ca_shifts, _session_cfa)
                         for i in range(n)]
                _wv = _get_ui_events()
                _wv_done = 0
                # closing: on a cancel or an error the frames not yet started are dropped, and
                # the `with` block's own shutdown waits only for those already in a worker
                with closing(pool_results(_new_pool, _parallel_frame_worker, tasks, workers,
                                          pool)) as results:
                    for frame_idx, result, died in progress_bar(
                            results, total=n, desc="  Processing", unit="frame",
                            disable=progress_disabled(getattr(args, 'verbose', False))):
                        _check_cancel(args)
                        _, metrics, error, timings = result or (frame_idx, None, died, None)
                        _accum(timings)
                        f = lights[frame_idx]
                        _wv_done += 1
                        _wv.progress('Processing frames', _wv_done, n)
                        _wv.frame_metrics(os.path.basename(f.path), metrics,
                                          accepted=error is None)
                        if error:
                            f.accepted = False
                            f.metrics = {'error': error}
                            rejected_reasons[f.path] = error
                            stats.add_error(f.path, error)
                            if args.verbose:
                                safe_print(f'  REJECT {os.path.basename(f.path)}: {error}')
                        else:
                            f.metrics = metrics
                            _publish_frame_thumb(_wv, args,
                                                 os.path.basename(f.path),
                                                 lambda: mem_rgb[frame_idx], _wv_thumb_count)
                            if args.verbose:
                                m = f.metrics
                                safe_print(f'    {os.path.basename(f.path)}: '
                                           f'score={m["score"]:.0f}  SNR={m["snr"]:.1f}  '
                                           f'stars={m["star_count"]}  FWHM={m.get("fwhm",0):.1f}  '
                                           f'sharpness={m.get("sharpness",0):.0f}')
                                safe_print(f'      bg={m.get("background",0):.1f}  '
                                           f'noise={m.get("noise",0):.2f}  '
                                           f'brightness={m.get("brightness",0):.1f}  '
                                           f'contrast={m.get("contrast",0):.1f}  '
                                           f'dynamic_range={m.get("dynamic_range",0):.0f}')
        finally:
            # Release shared memory after all workers are done.
            for shm in shm_blocks:
                try:
                    shm.close()
                    shm.unlink()
                except Exception:
                    _log.debug("execute_frame_processing: ignored error", exc_info=True)

        # No flush here. The workers wrote through their own mappings of these temp
        # files; views of one file are coherent across processes without msync, and
        # the files are deleted when the run ends (a checkpoint restore rebuilds the
        # frames from the raw files, never from these), so flushing only forced ~12 GB
        # of writes onto the critical path (8.8 s on a 158-frame session).
        _step_totals['final_flush'] = 0.0

    elif n >= 2:
        gpu = get_gpu()
        if gpu.active:
            available_workers = gpu.max_gpu_workers(
                Config.GPU_PHASE1_WORKER_MB, Config.GPU_VRAM_RESERVE_MB)
        else:
            available_workers = os.cpu_count() or 4
        n_workers = phase1_thread_workers(args, n, available_workers)

        _adv = getattr(args, 'advanced_metrics', True)
        _sb  = getattr(args, '_session_bayer', None)
        _pgr = getattr(args, 'pre_gradient_removal', False)
        _ca  = getattr(args, 'ca_correction', False)
        _cr  = getattr(args, 'cosmic_ray_rejection', False)
        _ca_shifts = _measure_session_ca(lights, args) if _ca else None
        if _ca_shifts is not None:
            safe_print(f"  CA correction: session-constant shifts "
                       f"R={_fmt_ca(_ca_shifts.get(0))} B={_fmt_ca(_ca_shifts.get(2))} "
                       f"(measured once, applied per frame)")

        # I/O prefetch pool — sized to keep GPU workers fed without thrashing the disk
        _io_workers = min(max(n_workers, 8), 32, n)
        _load_pool = _FramePrefetcher(
            [f.path for f in lights], _io_workers, _prefetch_window(n_workers),
            getattr(args, '_cancel_event', None))

        # When GPU is active, quality metrics (CPU-bound: star detection, FWHM) run
        # in a dedicated CPU pool so GPU workers are never idle waiting for them.
        # GPU workers skip quality (skip_quality=True) and return immediately after
        # writing to memmap, keeping VRAM freed as quickly as possible. Pool size
        # is capped -- see _gpu_quality_pool_size's docstring.
        _use_qpool = gpu.active
        _n_cpu = (_gpu_quality_pool_size(n_workers, os.cpu_count() or 4, n) if _use_qpool
                  else min(os.cpu_count() or 4, n))
        _qpool = ThreadPoolExecutor(max_workers=_n_cpu) if _use_qpool else None
        _qfuts: Dict[int, Any] = {}   # frame index → quality Future

        _worker_count_used = max(n_workers, 1)
        safe_print(f"  Processing {n} frames: {n_workers} GPU + {_n_cpu} quality threads"
                   if _use_qpool else
                   f"  Processing {n} frames with {n_workers} threads...")

        _wb_of: Dict[int, Dict[str, float]] = {}

        def _thread_process_frame(i, f):
            try:
                _check_cancel(args)
                preloaded = _load_pool.result(i)
            except RunCancelled:
                _load_pool.release(i)
                raise
            except Exception as e:
                _load_pool.release(i)
                return i, None, f'load error: {e}', None, None
            try:
                with gpu.stream_context():
                    result = _process_single_frame(
                        f.path, f.header, masters, args.debayer_method, args.white_balance,
                        ca_correction=_ca,
                        cosmic_ray_rejection=_cr,
                        advanced_metrics=_adv,
                        preloaded_data=preloaded,
                        session_bayer=_sb,
                        pre_gradient_removal=_pgr,
                        skip_quality=_use_qpool,  # GPU workers skip quality
                        ca_shifts=_ca_shifts,
                        trail_reject=getattr(args, 'trail_reject', False),
                        banding=_banding_cfg(args),
                        spike_reject=getattr(args, 'spike_reject', False),
                        quality_level='gate')
                if result.get('error'):
                    return i, None, result['error'], None, None
                mem_rgb[i] = result['rgb']
                mem_lum[i] = result['lum']
                if _use_qpool:                  # its metrics come from the quality pool, without them
                    _wb_of[i] = result['wb']
                return i, result['metrics'], None, result['lum'], result.get('timings')
            finally:
                del preloaded
                _load_pool.release(i)

        _completed = 0
        _free_interval = Config.GPU_POOL_FREE_INTERVAL

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_thread_process_frame, i, f): i
                       for i, f in enumerate(lights)}
            try:
                for future in progress_bar(as_completed(futures), total=n,
                                           desc="  Processing", unit="frame",
                                           disable=progress_disabled(getattr(args, 'verbose', False))):
                    _check_cancel(args)
                    i, metrics, error, lum_arr, timings = future.result()
                    _accum(timings)
                    f = lights[i]
                    if error:
                        f.accepted = False
                        f.metrics = {'error': error}
                        rejected_reasons[f.path] = error
                        stats.add_error(f.path, error)
                        if args.verbose:
                            safe_print(f'  REJECT {os.path.basename(f.path)}: {error}')
                    else:
                        cached_lums[i] = lum_arr
                        if _use_qpool and lum_arr is not None:
                            # Submit quality to CPU pool; GPU thread is already freed.
                            # Its compute time runs concurrently with other frames'
                            # GPU work and isn't attributable to a single frame here,
                            # so it is not folded into the per-step totals below —
                            # the GPU path's timing breakdown is best-effort.
                            _qfuts[i] = _qpool.submit(
                                compute_quality_metrics, lum_arr, level='gate',
                                advanced_metrics=_adv)
                        else:
                            f.metrics = metrics
                            if args.verbose:
                                m = f.metrics
                                safe_print(f'    {os.path.basename(f.path)}: '
                                           f'score={m["score"]:.0f}  SNR={m["snr"]:.1f}  '
                                           f'stars={m["star_count"]}  FWHM={m.get("fwhm",0):.1f}  '
                                           f'sharpness={m.get("sharpness",0):.0f}')
                                safe_print(f'      bg={m.get("background",0):.1f}  '
                                           f'noise={m.get("noise",0):.2f}  '
                                           f'brightness={m.get("brightness",0):.1f}  '
                                           f'contrast={m.get("contrast",0):.1f}  '
                                           f'dynamic_range={m.get("dynamic_range",0):.0f}')
                    _completed += 1
                    _wv = _get_ui_events()
                    _wv.progress('Processing frames', _completed, n)
                    if error is None and f.metrics:
                        _wv.frame_metrics(os.path.basename(f.path), f.metrics)
                    if error is None:
                        _publish_frame_thumb(_wv, args, os.path.basename(f.path),
                                             lambda: mem_rgb[i], _wv_thumb_count)
                    # Periodically free CuPy's cached memory pool to prevent VRAM exhaustion
                    # from accumulating unused cached blocks across many completed frames.
                    if gpu.active and (_completed % _free_interval == 0):
                        gpu.free_pool()
            except BaseException:
                # A cancel, or an error no frame recovers from: every future was
                # submitted upfront, so cancel the ones not yet started before
                # letting the `with` block's own shutdown wait only on whatever's
                # already in flight.
                if _use_qpool:
                    _qpool.shutdown(wait=False, cancel_futures=True)
                _load_pool.shutdown(wait=False, cancel_futures=True)
                executor.shutdown(wait=False, cancel_futures=True)
                raise
        _load_pool.shutdown(wait=True)

        # Collect deferred quality results (CPU pool runs while GPU was active)
        if _qfuts:
            for i, q_fut in _qfuts.items():
                f = lights[i]
                try:
                    f.metrics = {**q_fut.result(), **_wb_of.get(i, {})}
                except Exception:
                    f.metrics = {}
                if args.verbose and f.metrics:
                    m = f.metrics
                    safe_print(f'    {os.path.basename(lights[i].path)}: '
                               f'score={m.get("score",0):.0f}  SNR={m.get("snr",0):.1f}  '
                               f'stars={m.get("star_count",0)}  '
                               f'FWHM={m.get("fwhm",0):.1f}  '
                               f'sharpness={m.get("sharpness",0):.0f}')
            _qpool.shutdown(wait=False)

        if gpu.active:
            gpu.free_pool()  # final pool flush before moving to Phase 2

        mem_rgb.flush()
        mem_lum.flush()

    else:
        print(f"  Processing {n} frames sequentially...")
        _sb = getattr(args, '_session_bayer', None)
        _pgr = getattr(args, 'pre_gradient_removal', False)
        _ca_shifts = (_measure_session_ca(lights, args)
                      if getattr(args, 'ca_correction', False) else None)
        if _ca_shifts is not None:
            safe_print(f"  CA correction: session-constant shifts "
                       f"R={_fmt_ca(_ca_shifts.get(0))} B={_fmt_ca(_ca_shifts.get(2))} "
                       f"(measured once, applied per frame)")
        for i, f in progress_bar(enumerate(lights), total=n,
                                 desc="  Processing", unit="frame",
                                 disable=progress_disabled(getattr(args, 'verbose', False))):
            _check_cancel(args)
            result = _process_single_frame(
                f.path, f.header, masters, args.debayer_method, args.white_balance,
                ca_correction=getattr(args, 'ca_correction', False),
                cosmic_ray_rejection=getattr(args, 'cosmic_ray_rejection', False),
                advanced_metrics=getattr(args, 'advanced_metrics', True),
                session_bayer=_sb,
                pre_gradient_removal=_pgr,
                ca_shifts=_ca_shifts,
                trail_reject=getattr(args, 'trail_reject', False),
                banding=_banding_cfg(args),
                spike_reject=getattr(args, 'spike_reject', False),
                quality_level='gate')
            _wv = _get_ui_events()
            _wv.progress('Processing frames', i + 1, n)
            if result.get('error'):
                f.accepted = False
                f.metrics = {'error': result['error']}
                rejected_reasons[f.path] = result['error']
                stats.add_error(f.path, result['error'])
                if args.verbose:
                    print(f'  REJECT {os.path.basename(f.path)}: {result["error"]}')
            else:
                mem_rgb[i] = result['rgb']
                mem_lum[i] = result['lum']
                cached_lums[i] = result['lum']
                f.metrics = result['metrics']
                _wv.frame_metrics(os.path.basename(f.path), f.metrics)
                _publish_frame_thumb(_wv, args, os.path.basename(f.path),
                                     result['rgb'], _wv_thumb_count)
                _accum(result.get('timings'))
                if args.verbose:
                    m = f.metrics
                    print(f'    {os.path.basename(f.path)}: '
                          f'score={m["score"]:.0f}  SNR={m["snr"]:.1f}  '
                          f'stars={m["star_count"]}  FWHM={m.get("fwhm",0):.1f}  '
                          f'sharpness={m.get("sharpness",0):.0f}')
                    print(f'      bg={m.get("background",0):.1f}  '
                          f'noise={m.get("noise",0):.2f}  '
                          f'brightness={m.get("brightness",0):.1f}  '
                          f'contrast={m.get("contrast",0):.1f}  '
                          f'dynamic_range={m.get("dynamic_range",0):.0f}')
        mem_rgb.flush()
        mem_lum.flush()

    _print_step_breakdown(_step_totals, _step_frames, _worker_count_used)
    _print_skipped_steps(_skipped, _step_frames)


def _print_skipped_steps(skipped: Dict[str, List[str]], n_frames: int) -> None:
    """One warning per requested step that failed: those frames are in the stack without it."""
    for option, reasons in skipped.items():
        safe_print(f"  WARNING: {option} failed on {len(reasons)} of {n_frames} frames, which are "
                   f"used without it ({reasons[0]})")


_STEP_ORDER = ('load', 'calibrate', 'banding', 'debayer', 'hotpix', 'vignette', 'white_balance',
              'ca_correction', 'cosmic_ray_rejection', 'lum_recompute',
              'pre_gradient_removal', 'validate', 'quality',
              'patch_scores', 'memmap_write', 'final_flush')
_STEP_LABELS = {
    'load': 'Load (disk read)',
    'calibrate': 'Calibrate (bias/dark/flat)',
    'banding': 'Banding removal (--banding-removal)',
    'debayer': 'Debayer',
    'hotpix': 'Hot-pixel removal',
    'vignette': 'Vignette map (--vignette-map / --learned-vignette)',
    'white_balance': 'White balance',
    'ca_correction': 'CA correction (--ca-correction)',
    'cosmic_ray_rejection': 'Cosmic-ray rejection (lacosmic)',
    'lum_recompute': 'Luminance recompute',
    'pre_gradient_removal': 'Pre-gradient removal',
    'validate': 'Validate',
    'quality': 'Quality metrics (star detect, FWHM)',
    'patch_scores': 'Patch quality scores (for Phase 2)',
    'memmap_write': 'Memmap write',
    'final_flush': 'Final memmap flush',
}


def _print_step_breakdown(step_totals: Dict[str, float], n_frames: int,
                          worker_count: int = 1) -> None:
    """Print which Phase-1 sub-step actually dominates "Quality+Load".

    Values are summed per-frame seconds across however many workers ran in
    parallel, so the raw total looks alarming (can exceed the actual wall
    clock many times over) — an "est. wall-clock" column divides by the actual
    worker count used for this run to give the real contribution. On the GPU
    dispatch path this is best-effort: deferred quality metrics run on a
    separate CPU pool and are not attributable to a single frame, so they are
    omitted here.
    """
    if not step_totals or n_frames == 0:
        return
    total = sum(step_totals.values())
    if total <= 0:
        return
    w = max(worker_count, 1)
    # final_flush is one call in the main process after all workers finish —
    # already wall-clock, not summed-across-workers like everything else.
    _not_parallel = {'final_flush'}
    safe_print(f"\n  Quality+Load breakdown ({n_frames} frames, {w} workers):")
    safe_print(f"    {'':<38} {'sum (all workers)':>18}  {'est. wall-clock':>16}  {'':>7}")
    keys = list(_STEP_ORDER) + [k for k in step_totals if k not in _STEP_ORDER]
    for key in keys:
        t = step_totals.get(key)
        if t is None:
            continue
        label = _STEP_LABELS.get(key, key)
        wall = t if key in _not_parallel else t / w
        safe_print(f"    {label:<38} {format_time(t):>18}  {format_time(wall):>16}  "
                   f"({t / total * 100:4.1f}%)  [{t / n_frames * 1000:5.1f} ms/frame]")


@_with_session_cfa
def reload_accepted_frames(
    final: List[FrameInfo],
    final_indices: List[int],
    masters: Dict[str, Optional[np.ndarray]],
    args: argparse.Namespace,
    mem_rgb: np.ndarray,
    mem_lum: np.ndarray,
    cached_lums: list,
    mm_rgb_path: str = '',
    mm_lum_path: str = '',
    rgb_shape: tuple = (),
    lum_shape: tuple = (),
) -> Dict[int, str]:
    """Re-load and calibrate accepted frames into memmaps after a checkpoint restore.

    Returns ``{position in final: reason}`` for the frames that could not be loaded, also not
    on a second try: their place in the frame store is empty, so the caller must drop them.

    Skips quality analysis — metrics were already restored from the checkpoint JSON.
    Mirrors execute_frame_processing: uses ProcessPoolExecutor when args.parallel != 1
    (bypasses the GIL for debayering), and adds an I/O prefetch pool on the thread
    path so compute threads are never idle waiting for FITS reads.
    """
    n = len(final)
    gpu = get_gpu()

    _build_flat_norm(masters, final)
    _session_cfa = _prepare_session_cfa(final, masters, args)

    _ca  = getattr(args, 'ca_correction', False)
    _cr  = getattr(args, 'cosmic_ray_rejection', False)
    _sb  = getattr(args, '_session_bayer', None)
    _pgr = getattr(args, 'pre_gradient_removal', False)
    _tr  = getattr(args, 'trail_reject', False)
    _ca_shifts = _measure_session_ca(final, args) if _ca else None
    if _ca_shifts is not None:
        safe_print(f"  CA correction: session-constant shifts "
                   f"R={_fmt_ca(_ca_shifts.get(0))} B={_fmt_ca(_ca_shifts.get(2))}")

    def _worker_count_cap(n_workers: int) -> int:
        try:
            import psutil
            avail_mb = psutil.virtual_memory().available / 1e6
            H_f, W_f = mem_rgb.shape[1], mem_rgb.shape[2]
            bayer_mb = H_f * W_f * 4 / 1e6
            rgb_mb   = H_f * W_f * 3 * 4 / 1e6
            per_worker_mb = bayer_mb * 4 + rgb_mb + 200
            safe = max(1, int(avail_mb / per_worker_mb))
            if safe < n_workers:
                safe_print(f"  NOTE: limiting reload workers {n_workers}→{safe} "
                           f"(avail RAM {avail_mb:.0f} MB, ~{per_worker_mb:.0f} MB/worker)")
                return safe
        except Exception:
            _log.debug("_worker_count_cap: ignored error", exc_info=True)
        return n_workers

    use_process_pool = (getattr(args, 'parallel', 1) != 1
                        and processes_available()
                        and not phase1_uses_gpu(args)
                        and n >= 4
                        and bool(mm_rgb_path and mm_lum_path and rgb_shape and lum_shape))

    failed: Dict[int, str] = {}
    fatal: set = set()              # ended their worker process: never tried in this one

    def _process(f: FrameInfo, preloaded=None) -> dict:
        return _process_single_frame(
            f.path, f.header, masters, args.debayer_method, args.white_balance,
            ca_correction=_ca,
            cosmic_ray_rejection=_cr,
            skip_quality=True,
            session_bayer=_sb,
            pre_gradient_removal=_pgr,
            preloaded_data=preloaded,
            ca_shifts=_ca_shifts,
            trail_reject=_tr,
            banding=_banding_cfg(args),
            spike_reject=getattr(args, 'spike_reject', False),
            quality_level='gate')

    if use_process_pool:
        workers, _rayon_threads = phase1_layout(args, n)
        workers = _worker_count_cap(workers)

        safe_print(f"  Reloading {n} accepted frames ({workers} workers, "
                   f"quality analysis skipped)...")

        shm_blocks, shm_specs, scalar_masters = _share_masters(masters)

        tasks = [(final[i].path, final_indices[i], args.debayer_method, args.white_balance,
                  mm_rgb_path, mm_lum_path, rgb_shape, lum_shape,
                  _ca, _cr, False, _sb, _pgr, True, _ca_shifts)
                 for i in range(n)]

        def _new_pool(k: int) -> ProcessPoolExecutor:
            return ProcessPoolExecutor(max_workers=k, mp_context=mp_context(),
                                       initializer=_init_worker_shm,
                                       initargs=(shm_specs, _tr, _banding_cfg(args),
                                                 _session_cfa, scalar_masters,
                                                 getattr(args, 'spike_reject', False),
                                                 _rayon_threads))

        try:
            with closing(pool_results(_new_pool, _parallel_frame_worker, tasks,
                                      workers)) as results:
                for j, result, died in progress_bar(
                        results, total=n, desc="  Reloading", unit="frame",
                        disable=progress_disabled(getattr(args, 'verbose', False))):
                    _check_cancel(args)
                    error = died or result[2]
                    if died:
                        fatal.add(j)
                    if error:
                        failed[j] = error
                    elif args.verbose:
                        safe_print(f"    Reloaded: {os.path.basename(final[j].path)}")
        finally:
            for shm in shm_blocks:
                try:
                    shm.close()
                    shm.unlink()
                except Exception:
                    _log.debug("reload_accepted_frames: ignored error", exc_info=True)

        mem_rgb.flush()
        mem_lum.flush()

    else:
        # Thread pool with I/O prefetch — mirrors execute_frame_processing thread path.
        # Reload is I/O-dominated (FITS reads >> debayer time), so allow 2× cpu_count
        # threads: threads blocked on disk let others continue, saturating both disk
        # and CPU rather than one or the other.
        if gpu.active:
            n_workers = min(gpu.max_gpu_workers(Config.GPU_PHASE1_WORKER_MB,
                                                Config.GPU_VRAM_RESERVE_MB), n)
        else:
            n_workers = min((os.cpu_count() or 4) * 2, 32, n)
        n_workers = _worker_count_cap(n_workers)

        safe_print(f"  Reloading {n} accepted frames ({n_workers} threads, "
                   f"quality analysis skipped)...")

        # Match I/O prefetch threads to compute threads so compute is never
        # idle waiting on file reads.
        _load_pool = _FramePrefetcher(
            [f.path for f in final], n_workers, _prefetch_window(n_workers),
            getattr(args, '_cancel_event', None))

        def _reload_one(j: int, f: FrameInfo, orig_idx: int):
            try:
                _check_cancel(args)
                preloaded = _load_pool.result(j)
            except RunCancelled:
                _load_pool.release(j)
                raise
            except Exception as e:
                _load_pool.release(j)
                return j, orig_idx, None, None, f'load error: {e}'
            try:
                with gpu.stream_context():
                    result = _process(f, preloaded)
                if result.get('error'):
                    return j, orig_idx, None, None, result['error']
                return j, orig_idx, result['rgb'], result['lum'], None
            finally:
                del preloaded
                _load_pool.release(j)

        try:
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = {executor.submit(_reload_one, j, f, orig_idx): j
                           for j, (f, orig_idx) in enumerate(zip(final, final_indices))}
                for future in progress_bar(as_completed(futures), total=n,
                                           desc="  Reloading", unit="frame",
                                           disable=progress_disabled(getattr(args, 'verbose', False))):
                    _check_cancel(args)
                    j, orig_idx, rgb, lum, error = future.result()
                    futures.pop(future)
                    if error:
                        failed[j] = error
                    else:
                        mem_rgb[orig_idx] = rgb
                        mem_lum[orig_idx] = lum
                        cached_lums[orig_idx] = lum
                        if args.verbose:
                            safe_print(f"    Reloaded: {os.path.basename(final[j].path)}")
        except BaseException:
            _load_pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            _load_pool.shutdown(wait=True)

        mem_rgb.flush()
        mem_lum.flush()

    # A second try, one frame at a time: a disk that hiccuped answers again, and a frame that
    # ran out of memory beside the others has room now
    for j in sorted(failed):
        _check_cancel(args)
        try:
            if j in fatal:
                error = failed[j]
            else:
                with gpu.stream_context():
                    result = _process(final[j])
                error = result.get('error')
                if not error:
                    mem_rgb[final_indices[j]] = result['rgb']
                    mem_lum[final_indices[j]] = result['lum']
        except RunCancelled:
            raise
        except Exception as e:
            error = str(e) or type(e).__name__
        if error:
            failed[j] = error
            safe_print(f"  WARNING: Could not reload {os.path.basename(final[j].path)}: {error}")
        else:
            del failed[j]
    if len(failed) == n:
        raise RuntimeError("All frames failed to reload — cannot proceed "
                           "(likely out of memory)")
    return failed


def parse_frame_names(text) -> set:
    """File names from a comma, semicolon or newline separated list (``--exclude-frames``)."""
    if not text:
        return set()
    if isinstance(text, (list, tuple, set)):
        text = ','.join(str(t) for t in text)
    import re
    return {t.strip() for t in re.split(r'[,;\n]', str(text)) if t.strip()}


def apply_frame_exclusions(lights: List[FrameInfo], names) -> List[FrameInfo]:
    """``lights`` without the frames whose file name is in ``names`` (see ``parse_frame_names``);
    says how many were left out. A name matching nothing is ignored."""
    wanted = parse_frame_names(names)
    if not wanted:
        return lights
    kept = [f for f in lights if os.path.basename(f.path) not in wanted]
    if len(kept) != len(lights):
        safe_print(f'  Leaving out {len(lights) - len(kept)} frame(s) named in --exclude-frames')
    return kept


def apply_frame_review(final: List[FrameInfo], lights: List[FrameInfo], rejected_reasons: dict,
                       stats: ProcessingStats, hook) -> List[FrameInfo]:
    """The user's pause between quality analysis and registration.

    ``hook(final, lights, rejected_reasons)`` returns the file names the user dropped; those
    frames become rejected (reason "excluded by you") and the accepted list and the stats
    follow. Returns the frames that stay."""
    if hook is None or not final:
        return final
    drop = parse_frame_names(hook(final, lights, rejected_reasons))
    if not drop:
        return final
    kept = []
    for f in final:
        if os.path.basename(f.path) in drop:
            f.accepted = False
            rejected_reasons[f.path] = 'excluded by you (frame review)'
        else:
            kept.append(f)
    stats.accepted_frames = len(kept)
    stats.rejected_frames = len(lights) - len(kept)
    safe_print(f'  Frame review: {len(final) - len(kept)} frame(s) left out by you')
    return kept


def quality_gate(
    lights: List[FrameInfo],
    args: argparse.Namespace,
    rejected_reasons: dict,
    stats: ProcessingStats,
    outlier_sigma: float = 2.5,
    stages: Tuple[str, ...] = ('hard_limit', 'statistical', 'percentile'),
) -> List[FrameInfo]:
    """Apply hard-limit, statistical-outlier, and percentile quality filters.

    Mutates lights[*].accepted and rejected_reasons in-place.
    Updates stats.accepted_frames / rejected_frames.
    ``outlier_sigma`` controls the statistical-outlier stage's z-score cutoff
    (default 2.5, matching the main stacking pipeline); callers that want a
    more sensitive sweep-only pass can tighten it.
    ``stages`` selects which of the three filters run (default: all three,
    matching every existing caller's behavior unchanged). The statistical and
    percentile stages need population-wide stats (mean/std or percentile of
    quality scores across all accepted frames) and so can't run on a partial
    frame set — a streaming caller that only has hard-limit-safe per-frame
    data available passes ``stages=('hard_limit',)``.
    Returns the list of accepted FrameInfo objects.
    """
    n = len(lights)

    # Hard-limit rejection
    accepted = []
    for f in lights:
        if not f.accepted or not f.metrics or 'score' not in f.metrics:
            continue
        if 'hard_limit' not in stages:
            accepted.append(f)
            continue
        m = f.metrics
        reject_reason = None
        if m['star_count'] == 0:
            reject_reason = "no stars detected"
        elif m['snr'] < 0.5:
            reject_reason = f"extremely low SNR ({m['snr']:.2f} < 0.5)"
        elif m['contrast'] < 2.0:
            reject_reason = f"extremely low contrast ({m['contrast']:.1f} < 2.0)"
        elif m['dynamic_range'] < 20 and m['star_count'] < Config.REG_MIN_STARS:
            # A blank frame. ADU, so a 12-bit camera behind a dual-band filter under a dark
            # sky falls below it with good frames: 15 of 15 on a DWARF mini (19 ADU, 40 stars)
            reject_reason = f"extremely low dynamic range ({m['dynamic_range']:.1f} < 20)"
        # NOTE: the old "excessive noise" hard limit (noise > brightness*0.8)
        # compared a robust noise *sigma* to the background *median* — a
        # dimensionless-mismatch that fires on well-calibrated frames: dark
        # subtraction lowers the pedestal (brightness) while a light-pollution
        # gradient inflates the whole-frame MAD (noise), so good frames with
        # healthy SNR get rejected wholesale. Genuinely noise-dominated frames
        # are already caught by the snr < 0.5 check above and by the relative
        # SNR outlier test in the statistical stage below (SNR = signal / noise,
        # so an abnormally noisy frame shows up as a low-SNR outlier).
        if reject_reason:
            f.accepted = False
            rejected_reasons[f.path] = reject_reason
            if args.verbose:
                print(f'  REJECT {os.path.basename(f.path)}: {reject_reason}')
        else:
            accepted.append(f)

    # Statistical outlier detection
    if 'statistical' in stages and len(accepted) > 3:
        snrs      = np.array([f.metrics['snr']         for f in accepted])
        star_cnts = np.array([f.metrics['star_count']  for f in accepted])
        contrasts = np.array([f.metrics['contrast']    for f in accepted])

        def _is_inlier(values, threshold=outlier_sigma):
            if len(values) < 3:
                return np.ones(len(values), dtype=bool)
            m, s = np.mean(values), np.std(values)
            if s < 1e-6:
                # All values identical — everyone is an inlier.
                # Always return an array; returning a Python bool causes
                # (~bool).astype(int) to raise AttributeError.
                return np.ones(len(values), dtype=bool)
            return np.abs((values - m) / s) < threshold

        snr_ok   = _is_inlier(snrs)
        star_ok  = _is_inlier(star_cnts)
        cont_ok  = _is_inlier(contrasts)
        n_outlier = (~snr_ok).astype(int) + (~star_ok).astype(int) + (~cont_ok).astype(int)
        for i, f in enumerate(accepted):
            if n_outlier[i] >= 2:
                parts = []
                if not snr_ok[i]:
                    parts.append(f"SNR={f.metrics['snr']:.1f}")
                if not star_ok[i]:
                    parts.append(f"stars={f.metrics['star_count']}")
                if not cont_ok[i]:
                    parts.append(f"contrast={f.metrics['contrast']:.1f}")
                rejected_reasons[f.path] = "statistical outlier: " + ", ".join(parts)
                f.accepted = False
            else:
                f.accepted = True

    # Relative quality threshold: reject frames whose score falls more than
    # quality_threshold% below a robust reference score.
    #
    # Reference is the 90th-percentile score rather than the single maximum.
    # The quality score formula is multiplicative with a star_factor that spans
    # 0.01–1.0 (100× range), so one frame with unusually good star detection
    # would set an unreachable threshold if we used the raw maximum.  The 90th
    # percentile is much more robust while still reflecting the top tier of the
    # session.
    if 'percentile' in stages and args.quality_filter and accepted:
        valid = [f for f in accepted if f.accepted]
        if valid:
            scores = np.array([f.metrics['score'] for f in valid])
            if len(scores) >= 10:
                ref_score = float(np.percentile(scores, 90))
            else:
                ref_score = float(scores.max())
            if ref_score > 1e-6:
                min_score = ref_score * (1.0 - args.quality_threshold / 100.0)
                for f in valid:
                    if f.metrics['score'] < min_score:
                        f.accepted = False
                        rejected_reasons[f.path] = (
                            f'score {f.metrics["score"]:.1f} < {min_score:.1f} '
                            f'({args.quality_threshold:.0f}% below ref {ref_score:.1f})'
                        )

    # Soft ellipticity check — warns but does NOT reject frames
    max_ellipticity = getattr(args, 'max_ellipticity', 0.5)
    if max_ellipticity > 0:
        _shown = [fr for fr in lights if fr.accepted and fr.metrics]
        max_ellipticity = ellipticity_limit([fr.metrics.get('ellipticity') for fr in _shown],
                                            max_ellipticity)
        for f in _shown:
            ellip = f.metrics.get('ellipticity', 0.0)
            if ellip > max_ellipticity:
                print(f"  WARNING: {os.path.basename(f.path)}: high star ellipticity "
                      f"({ellip:.3f} > {max_ellipticity:.2f}) — tracking error suspected")

    final = [f for f in lights if f.accepted]
    stats.accepted_frames = len(final)
    stats.rejected_frames = n - len(final)

    if args.verbose:
        print_quality_table(lights, show_all=len(lights) <= 50)
    safe_print(f"  ✓ Accepted: {len(final)}/{n} ({len(final)/n*100:.1f}%)")
    if stats.rejected_frames > 0:
        reason_counts: dict = {}
        for reason in rejected_reasons.values():
            if 'score' in reason:
                cat = 'Below quality threshold'
            elif 'outlier' in reason:
                cat = 'Statistical outlier'
            elif any(k in reason for k in ('brightness', 'contrast', 'dynamic', 'noise')):
                cat = 'Poor quality'
            elif 'star' in reason:
                cat = 'No stars detected'
            elif 'overexposed' in reason:
                cat = 'Overexposed (sensor saturated)'
            elif 'load' in reason or 'empty' in reason:
                cat = 'Load/data errors'
            else:
                cat = 'Other'
            reason_counts[cat] = reason_counts.get(cat, 0) + 1
        safe_print(f"  ✗ Rejected: {stats.rejected_frames} "
                   f"({', '.join(f'{c}: {v}' for c, v in reason_counts.items())})")
        if reason_counts.get('Overexposed (sensor saturated)'):
            safe_print("    Overexposed subs have most of the frame at the sensor's maximum "
                       "(bright twilight or moonlit sky); clipped pixels have no usable "
                       "colour. Shorter exposures or lower gain avoid it.")

    return final
