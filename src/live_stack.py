"""Real-time (live) stacking.

Watches a capture directory and folds each new light frame into a running
stack as it lands — the classic "live stacking" workflow (SharpCap / ASIStudio)
that lets you watch signal build up at the telescope instead of stacking after
the session. Each new sub is calibrated, debayered, registered to the running
reference frame, and accumulated into a per-pixel weighted-mean stack; the
growing result and a running SNR / integration-time readout are pushed to
whatever UI is attached (``src/ui_events.py``) after every frame -- a no-op
on a plain CLI run.

Design (keeps the streaming, low-memory model):
  * The first accepted frame is the registration reference and seeds the
    accumulators. Every later frame is aligned to it: a translation from the
    pyramid + phase-correlation cascade (seeded from the previous shift)
    seeds a rigid star match (rotation + translation), with a blind
    star-pattern match as fallback -- an alt-az mount's field rotates through
    the night (~2 deg/h near the meridian), which a translation-only live
    stack smeared into arcs toward the corners. Translation is the fallback
    when no star match passes Phase 2's sanity limits.
  * Two full-frame float64 buffers only: ``acc`` (Σ weight·pixel) and ``wsum``
    (Σ weight, per pixel, honouring each frame's valid coverage after the
    shift). The live stack is ``acc / wsum`` — O(1) memory in the frame count.
  * Files still being written are skipped until their mtime is a poll-interval
    old, so a half-flushed sub is never read.

Runs until Ctrl-C (or an optional ``--live-duration``); on exit the running
linear stack is written to the output path (plus a preview JPEG), ready to feed
a normal post-processing run.
"""
from __future__ import annotations

import os
import time
from typing import Dict, Optional, Tuple

import numpy as np

from src.debayer import luminance
from src.utils import format_time, safe_print, write_fits

try:
    from scipy import ndimage as _ndi
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _ndi = None
    _HAS_SCIPY = False

import logging

_log = logging.getLogger("originstack")

# The viewer slot of the running stack (``live`` is the stretch editor's own slot).
LIVE_SLOT = 'live-stack'

# Cards of the reference frame not carried into the stack's header: they describe the raw
# frame's layout (and its Bayer mosaic, gone after debayering), not the stack.
_STRUCTURAL_CARDS = {'SIMPLE', 'BITPIX', 'EXTEND', 'BZERO', 'BSCALE', 'BAYERPAT', 'COLORTYP',
                     'XBAYROFF', 'YBAYROFF', 'COMMENT', 'HISTORY', 'CHECKSUM', 'DATASUM',
                     'CREATOR', 'RAWSTACK', 'NFRAMES', 'TOTEXP', 'INTGTIME', 'COMBINED',
                     'EXPTIME', 'EXPOSURE', 'END', ''}


def _stack_snr(lum: np.ndarray) -> float:
    """SNR of the running stack: (mean object signal - sky) / sky-noise.

    The object set is the pixels a stable 5-sigma above the sky, so as more
    frames average the sky noise down (signal fixed) the number rises — the
    live "signal building up" indicator."""
    med = float(np.median(lum))
    sig = 1.4826 * float(np.median(np.abs(lum - med)))
    if sig <= 1e-9:
        sig = float(np.std(lum)) or 1.0
    obj = lum > med + 5.0 * sig
    if obj.sum() >= 5:
        signal = float(lum[obj].mean()) - med
    else:
        signal = float(np.percentile(lum, 99.9)) - med
    return max(signal / sig, 0.0)


class LiveStacker:
    """Incremental per-pixel weighted-mean stacker driven by new files."""

    def __init__(self, args, masters: Dict, webview=None):
        self.args = args
        self.masters = masters
        self.wv = webview
        self.ref_lum: Optional[np.ndarray] = None
        self.ref_stars = None
        self.n_rotated = 0
        self.acc: Optional[np.ndarray] = None     # (H, W, C) float64 Σ w·px
        self.wsum: Optional[np.ndarray] = None    # (H, W) float64 Σ w
        self.n = 0
        self.n_rejected = 0
        self.seed_shift: Tuple[float, float] = (0.0, 0.0)
        self.total_exposure = 0.0
        self.snr_history = []  # list of (n_frames, snr)
        self.ref_header: Dict = {}
        self.stop_reason = ''
        self._sb = getattr(args, '_session_bayer', None)

    # ── per-frame ──────────────────────────────────────────────────────────

    def add_frame(self, path: str, header: Optional[dict] = None) -> bool:
        """Process one light frame and fold it into the running stack.
        Returns True if the frame was accepted."""
        from src.frame_processor import _process_single_frame
        from src.full_field import frame_coverage
        from src.registration import apply_transform, calculate_shift

        try:
            res = _process_single_frame(
                path, header or {}, self.masters,
                self.args.debayer_method, self.args.white_balance,
                ca_correction=getattr(self.args, 'ca_correction', False),
                cosmic_ray_rejection=False,   # per-pixel rejection needs the stack
                advanced_metrics=False,
                session_bayer=self._sb,
                pre_gradient_removal=getattr(self.args, 'pre_gradient_removal', False),
                trail_reject=getattr(self.args, 'trail_reject', False))
        except Exception as exc:
            safe_print(f"  LIVE skip {os.path.basename(path)}: {exc}")
            self.n_rejected += 1
            return False
        if res.get('error'):
            safe_print(f"  LIVE skip {os.path.basename(path)}: {res['error']}")
            self.n_rejected += 1
            return False

        rgb = np.asarray(res['rgb'], dtype=np.float32)
        lum = np.asarray(res['lum'], dtype=np.float32)
        metrics = res.get('metrics') or {}

        # Minimal quality gate: only drop essentially-blank frames. Registration
        # runs on any structure (stars OR nebula via phase-correlation), and a
        # genuinely misregistered frame is caught by the shift sanity check
        # below — so we don't hard-require detected stars here.
        if metrics.get('snr', 1.0) < 0.3:
            safe_print(f"  LIVE reject {os.path.basename(path)}: low quality "
                       f"(stars={metrics.get('star_count', 0)}, "
                       f"snr={metrics.get('snr', 0):.2f})")
            self.n_rejected += 1
            if self.wv is not None:
                self.wv.frame_metrics(os.path.basename(path), metrics, accepted=False)
            return False

        weight = max(float(metrics.get('score', 1.0)), 0.01)

        if self.ref_lum is None:
            # First frame becomes the reference and seeds the accumulators.
            self.ref_lum = lum
            self.ref_stars = self._stars(lum, metrics)
            self.ref_header = dict(header or {})
            self.acc = rgb.astype(np.float64) * weight
            self.wsum = np.full(lum.shape, weight, dtype=np.float64)
        else:
            if lum.shape != self.ref_lum.shape:
                safe_print(f"  LIVE skip {os.path.basename(path)}: shape "
                           f"{lum.shape} != reference {self.ref_lum.shape}")
                self.n_rejected += 1
                return False
            try:
                sy, sx = calculate_shift(self.ref_lum, lum, seed_shift=self.seed_shift)
            except Exception:
                sy, sx = 0.0, 0.0
            H, W = self.ref_lum.shape
            if not (np.isfinite(sy) and np.isfinite(sx)) or abs(sy) > 0.3 * H or abs(sx) > 0.3 * W:
                safe_print(f"  LIVE reject {os.path.basename(path)}: bad shift "
                           f"({sx:.1f}, {sy:.1f})")
                self.n_rejected += 1
                if self.wv is not None:
                    self.wv.frame_metrics(os.path.basename(path), metrics, accepted=False)
                return False
            self.seed_shift = (sy, sx)
            tf = self._rigid(lum, metrics, (sy, sx))
            if tf is not None:
                self.n_rotated += 1
                aligned = apply_transform(rgb, transform=tf, crop=(0, H, 0, W))
            else:
                aligned = apply_transform(rgb, shift=(sy, sx), crop=(0, H, 0, W))
            # Coverage: output pixels whose source lies inside the frame (the warp
            # reads zeros beyond it, which must not drag the mean down).
            cov = frame_coverage(None if tf is not None else (sy, sx), tf,
                                 np.arange(H), np.arange(W), H, W)
            w_pix = cov.astype(np.float64) * weight
            self.acc += aligned.astype(np.float64) * w_pix[:, :, None]
            self.wsum += w_pix

        self.n += 1
        try:
            self.total_exposure += float((header or {}).get('EXPTIME', 0) or 0)
        except (TypeError, ValueError):
            pass

        self._publish(os.path.basename(path), metrics)
        return True

    def _stars(self, lum: np.ndarray, metrics: dict):
        from src.registration import registration_stars
        try:
            return registration_stars(lum, float(metrics.get('noise', 1.0) or 1.0),
                                      metrics.get('_star_sources'))
        except Exception:
            return None

    def _rigid(self, lum: np.ndarray, metrics: dict, seed: Tuple[float, float]):
        """Rotation + translation onto the reference from the two star catalogs
        (Phase 2's own matchers and sanity limits), or None."""
        from src.registration import HAS_SKIMAGE_TRANSFORM, credible_fit, match_stars_affine
        if (not HAS_SKIMAGE_TRANSFORM or self.ref_stars is None
                or getattr(self.args, 'no_affine', False)):
            return None
        stars = self._stars(lum, metrics)
        if stars is None or len(stars) < 3:
            return None
        H, W = lum.shape
        tf = match_stars_affine(self.ref_stars, stars, initial_shift=seed)
        return credible_fit(tf, self.ref_stars, stars, H, W)

    def current_stack(self) -> Optional[np.ndarray]:
        if self.acc is None:
            return None
        safe = np.maximum(self.wsum, 1e-9)
        return (self.acc / safe[:, :, None]).astype(np.float32)

    def _publish(self, name: str, metrics: dict) -> None:
        stack = self.current_stack()
        if stack is None:
            return
        lum = luminance(stack)
        snr = _stack_snr(lum)
        self.snr_history.append((self.n, snr))
        exp_str = (f", {format_time(self.total_exposure)} integration"
                   if self.total_exposure > 0 else "")
        safe_print(f"  LIVE +{name}: {self.n} stacked, stack SNR {snr:.1f}{exp_str}")
        if self.wv is not None:
            self.wv.set_run_info(target='Live stacking',
                                 frames_stacked=self.n,
                                 rejected=self.n_rejected,
                                 stack_snr=round(snr, 1),
                                 integration=format_time(self.total_exposure)
                                 if self.total_exposure > 0 else f"{self.n} subs")
            self.wv.frame_metrics(name, metrics, accepted=True)
            self.wv.progress('Live stacking', self.n, self.n)
        self._show(stack, snr, min_interval=2.0)

    def _show(self, stack: np.ndarray, snr: float, min_interval: float) -> None:
        """The running stack in the viewer's ``live-stack`` slot (not ``live``: that is the
        stretch editor's). Throttled inside a burst of frames; ``min_interval=0`` at the end of
        each poll so the newest frame is always shown."""
        if self.wv is not None:
            self.wv.preview(stack, f"Live stack: {self.n} frames, SNR {snr:.1f}",
                            args=self.args, slot=LIVE_SLOT, min_interval=min_interval)

    def show_latest(self) -> None:
        stack = self.current_stack()
        if stack is not None and self.snr_history:
            self._show(stack, self.snr_history[-1][1], min_interval=0.0)

    # ── watch loop ─────────────────────────────────────────────────────────

    def _discover_new_lights(self, directory: str, seen: set,
                             min_age: float) -> list:
        """Return sorted new light-frame paths whose files are done writing."""
        from src.frame_discovery import discover_frames
        try:
            frames = discover_frames(directory)
        except Exception:
            return []
        out = []
        now = time.time()
        for fi in frames.get('light', []):
            p = fi.path
            if p in seen:
                continue
            # SER virtual paths (real::idx) and real files: age-gate the real file.
            real = p.split('::', 1)[0]
            try:
                if now - os.path.getmtime(real) < min_age:
                    continue  # still being written
            except OSError:
                continue
            out.append((p, fi.header))
        out.sort(key=lambda t: t[0])
        return out

    def run(self, directory: str, interval: float = 4.0,
            duration: Optional[float] = None) -> None:
        """Poll *directory* every *interval* seconds, stacking new frames until
        Ctrl-C, *duration* seconds, or ``args._cancel_event`` (the desktop app's Stop button:
        a graceful stop between frames, the stack so far is kept)."""
        stop = getattr(self.args, '_cancel_event', None)
        how = 'Stop to finish' if stop is not None else 'Ctrl-C to stop'
        safe_print(f"\n  Live stacking: watching {directory} "
                   f"(poll {interval:.0f}s, {how})")
        seen: set = set()
        start = time.time()
        try:
            while True:
                if stop is not None and stop.is_set():
                    self.stop_reason = 'stopped'
                    safe_print(f"  Live stacking stopped: {self.n} frames stacked")
                    break
                new = self._discover_new_lights(directory, seen, min_age=interval)
                added = 0
                for path, header in new:
                    if stop is not None and stop.is_set():
                        break                     # between frames; the rest are not read
                    seen.add(path)
                    added += bool(self.add_frame(path, header))
                if added:
                    self.show_latest()
                if stop is not None and stop.is_set():
                    continue
                if duration is not None and (time.time() - start) >= duration:
                    self.stop_reason = 'duration'
                    safe_print(f"  Live stacking: reached {format_time(duration)} limit")
                    break
                if self.wv is not None:
                    self.wv.progress(f'Live stacking: {self.n} frames, waiting for the next',
                                     self.n, self.n)
                if stop is not None:
                    stop.wait(interval)           # a Stop ends the wait at once
                else:
                    time.sleep(interval)
        except KeyboardInterrupt:
            self.stop_reason = 'interrupted'
            safe_print("\n  Live stacking stopped (Ctrl-C)")

    # ── finish ─────────────────────────────────────────────────────────────

    def save(self, output_path: str) -> None:
        stack = self.current_stack()
        if stack is None or self.n == 0:
            safe_print("  Live stacking: no frames stacked — nothing to save")
            return
        from src import fits_file as fits
        data_out = np.transpose(stack, (2, 0, 1)).astype(np.float32)
        hdu = fits.PrimaryHDU(data=data_out)
        # The reference frame's cards (time, pointing, camera, a WCS): every other frame was
        # warped onto it over the full frame, so its WCS describes the stack.
        for key, value in self.ref_header.items():
            if (not isinstance(key, str) or key.upper() in _STRUCTURAL_CARDS
                    or key.upper().startswith('NAXIS') or len(key) > 8):
                continue
            if isinstance(value, (bool, int, float, str)):
                try:
                    hdu.header[key] = value
                except Exception:
                    _log.debug("save: card %s not copied", key, exc_info=True)
        hdu.header['CREATOR'] = 'originstack.py live'
        hdu.header['COMBINED'] = (True, 'Live-stacked image')
        hdu.header['RAWSTACK'] = (True, 'Linear pre-post-processing live stack')
        hdu.header['NFRAMES'] = (self.n, 'Frames in live stack')
        if self.total_exposure > 0:
            hdu.header['TOTEXP'] = (round(self.total_exposure, 1), 'Total exposure (s)')
            hdu.header['INTGTIME'] = (round(self.total_exposure, 1), 'Integration time (s)')
        write_fits(hdu, output_path)
        safe_print(f"  Live stack saved: {output_path} ({self.n} frames)")
        try:
            from src.io_fits import preview_stretch_kw, save_preview_rgb
            prev = os.path.splitext(output_path)[0] + '.jpg'
            save_preview_rgb(stack, prev, **preview_stretch_kw(self.args))
            safe_print(f"  Preview: {prev}")
        except Exception:
            _log.debug("save: ignored error", exc_info=True)


def build_session_masters(args, directory: str) -> Tuple[Dict, Dict]:
    """Build calibration masters from whatever darks/flats/bias exist in
    *directory* (plus any ``--dark-dir``/``--flat-dir``/``--bias-dir``), and
    set ``args._session_bayer`` from the first light frame's header. Shared
    by ``--live`` and ``--stream`` so the two streaming modes can't silently
    drift on calibration setup. Returns ``(masters, frames)``."""
    from src.cli import _build_masters, _load_calibration_dir
    from src.frame_discovery import discover_frames
    frames = discover_frames(directory)
    extra = _load_calibration_dir(args)
    for k in ('dark', 'flat', 'bias'):
        frames[k] = (frames.get(k) or []) + extra.get(k, [])
    masters = _build_masters(frames, args=args)
    from src.frame_processor import _build_flat_norm
    _build_flat_norm(masters, frames.get('light', []))

    # Session Bayer pattern from the first light header (headerless -> default),
    # resolved once (row-orientation autodetect on the first frame's actual
    # pixel data) so every subsequent frame trusts this single decision
    # instead of each re-running detection independently.
    lights = frames.get('light', [])
    if lights and getattr(args, '_session_bayer', None) is None:
        _sb = lights[0].header.get('BAYERPAT') or lights[0].header.get('COLORTYP')
        if _sb and getattr(args, 'bayer_autodetect', True):
            try:
                from src.debayer import autodetect_bayer_orientation
                from src.io_fits import load_frame
                _probe_data, _ = load_frame(lights[0].path)
                if _probe_data is not None and _probe_data.ndim == 2:
                    _sb = autodetect_bayer_orientation(_probe_data, _sb)
            except Exception:
                _log.debug("build_session_masters: ignored error", exc_info=True)
        args._session_bayer = _sb

    return masters, frames


def run_live_stack(args) -> int:
    """Entry point for ``--live``: build masters, then watch + stack."""
    if not _HAS_SCIPY:
        safe_print("  ERROR: live stacking requires scipy")
        return 1
    directory = args.directory
    if not os.path.isdir(directory):
        safe_print(f"  ERROR: not a directory: {directory}")
        return 1

    masters, frames = build_session_masters(args, directory)

    # A plain CLI run has no window: the singleton is inactive and publishing is a no-op.
    # The desktop app runs live stacking through run_live_desktop instead.
    from src.ui_events import get_ui_events
    wv = get_ui_events()

    stacker = LiveStacker(args, masters, webview=wv)
    stacker.run(directory,
                interval=float(getattr(args, 'live_interval', 4.0)),
                duration=(float(args.live_duration) * 60.0
                          if getattr(args, 'live_duration', None) else None))
    stacker.save(args.output)
    if wv is not None:
        wv.summary(frames_stacked=stacker.n, rejected=stacker.n_rejected,
                   output=os.path.basename(args.output))
    return 0


# A folder whose newest light frame is older than this when Start is pressed is a finished
# session: the desktop app (live by default) stacks it as usual instead of watching it.
LIVE_RECENT_S = 600.0


def _frame_files(folder: str) -> list:
    """Image files directly in *folder* that could be frames (by extension, no header read:
    this runs when Start is pressed)."""
    from src.frame_discovery import is_os_metadata
    from src.io_raw import RAW_EXTENSIONS
    from src.io_tiff import TIFF_EXTENSIONS
    from src.io_xisf import XISF_EXTENSIONS
    exts = tuple(e.lower() for e in ('.fit', '.fits', '.fts', '.fits.fz', '.fit.fz', '.ser',
                                    *RAW_EXTENSIONS, *TIFF_EXTENSIONS, *XISF_EXTENSIONS))
    out = []
    try:
        with os.scandir(folder) as it:
            for e in it:
                if e.is_file() and e.name.lower().endswith(exts) and not is_os_metadata(e.name):
                    out.append(e)
    except OSError:
        pass
    return out


def folder_videos(folder: str) -> list:
    from src.frame_discovery import is_os_metadata
    from src.planetary import video_files_in
    return [p for p in video_files_in(folder) if not is_os_metadata(os.path.basename(p))]


def live_folder_state(directory: str, now: Optional[float] = None) -> Tuple[str, Optional[str], float, int]:
    """``(kind, folder, age_s, n_files)`` for a desktop live run on *directory*. *kind*:
    ``'watch'`` (frames arriving: the newest image file landed within ``LIVE_RECENT_S``),
    ``'empty'`` (no images yet: a capture about to start; also watched), ``'finished'``
    (nothing new for *age_s*), ``'sessions'`` (sessions in subfolders), ``'video'`` (nothing
    but video, SER included: a recording is stacked, never watched, however new) or ``'missing'``.
    *folder* is the one watched: *directory*, or its ``lights/`` subfolder in a Siril-style
    project. Reads no headers."""
    from src.frame_discovery import LIGHT_DIR_NAMES, is_os_metadata
    if not directory or not os.path.isdir(directory):
        return 'missing', None, 0.0, 0
    folder = directory
    for name in sorted(os.listdir(directory)):
        if name.lower() in LIGHT_DIR_NAMES and os.path.isdir(os.path.join(directory, name)):
            folder = os.path.join(directory, name)
            break
    files = _frame_files(folder)
    if not files:
        subs = [os.path.join(folder, d) for d in os.listdir(folder)
                if os.path.isdir(os.path.join(folder, d)) and not is_os_metadata(d)]
        if any(_frame_files(d) for d in subs):
            return 'sessions', folder, 0.0, 0
    now = time.time() if now is None else now
    if all(e.name.lower().endswith('.ser') for e in files):
        videos = folder_videos(folder)
        if videos:
            return 'video', folder, max(0.0, now - max(map(os.path.getmtime, videos))), len(videos)
        return 'empty', folder, 0.0, 0
    newest = max(e.stat().st_mtime for e in files)
    age = max(0.0, now - newest)
    return ('finished' if age > LIVE_RECENT_S else 'watch'), folder, age, len(files)


def live_watch_folder(directory: str, now: Optional[float] = None) -> Tuple[Optional[str], str]:
    """``(folder, reason)``: the folder a desktop live run watches, or None and why it stacks
    as usual (``live_folder_state``). A folder of several sessions, a finished one, or video is
    stacked as usual. Reads no headers: the window asks when Start is pressed."""
    kind, folder, age, n = live_folder_state(directory, now)
    if kind == 'missing':
        return None, f'not a folder: {directory}'
    if kind == 'sessions':
        return None, 'the folder holds sessions in subfolders'
    if kind == 'video':
        return None, 'the folder holds video'
    if kind == 'finished':
        return None, f'no new frame for {format_time(age)}: the session looks finished'
    return folder, ('no frames yet' if kind == 'empty' else f'{n} files so far')


def run_live_desktop(args, renew_cancel) -> None:
    """The desktop app's run with *Live* on (its default): watch the session folder and show
    the running stack until *Stop and finish*, then stack every frame in the folder with the
    full pipeline (``process_directory``: rejection, proper coadd, Phase 4), so the result is
    the one a normal run gives. The live stack itself is a preview and is not saved.

    A folder that is not being written to (``live_watch_folder``) goes straight to the full
    run. ``renew_cancel()`` gives ``args`` a fresh cancel flag once watching ends: the first
    Stop finishes, a second one cancels the full run. Raises ``RunCancelled`` when the folder
    still has no light frames."""
    from src.cli import process_directory
    from src.frame_discovery import discover_frames
    from src.models import RunCancelled
    from src.ui_events import get_ui_events

    directory = args.directory
    output = args.output
    folder, reason = live_watch_folder(directory)
    if (getattr(args, 'planetary_align', None) or 'off') != 'off':
        folder, reason = None, '--planetary-align stacks video'
    if folder is None:
        safe_print(f"  Live stacking off for this run: {reason}; stacking it as usual")
        process_directory(directory, output, args)
        return
    if not _HAS_SCIPY:
        raise RuntimeError('live stacking requires scipy')
    safe_print(f"  Live stacking ({reason})")
    masters, _frames = build_session_masters(args, folder)
    wv = get_ui_events()
    stacker = LiveStacker(args, masters, webview=wv)
    stacker.run(folder,
                interval=float(getattr(args, 'live_interval', 4.0) or 4.0),
                duration=(float(args.live_duration) * 60.0
                          if getattr(args, 'live_duration', None) else None))
    renew_cancel()
    args._session_bayer = None                    # the full run resolves its own
    if not discover_frames(folder).get('light'):
        raise RunCancelled('live stacking stopped before any light frame arrived')
    safe_print(f"\n  Live stack: {stacker.n} frames. Stacking the session with the full pipeline...")
    if wv is not None:
        wv.clear_frames()
    process_directory(directory, output, args)
