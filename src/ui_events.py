"""In-process UI event/state sink for the desktop app.

Replaces ``src/webview.py``'s HTTP/SSE dashboard: the pipeline runs on a
background thread (``src/desktop_control.py``'s ``RunManager``) while
tkinter's mainloop owns the main thread, so state can't be pushed into
widgets directly from pipeline code (tkinter widgets may only be touched from
the main thread). Instead this class holds the same state ``WebView`` used to
serve over SSE, and the GUI polls ``version`` on a ``root.after()`` timer and
re-reads whatever changed -- the same poll-a-version-counter pattern the old
SSE endpoint used internally, just without the HTTP hop.

Inactive by default: every publish method is a no-op until ``attach()`` is
called, so the pipeline instrumentation costs nothing on a plain CLI run.
Mirrors the ``get_gpu()`` module-level singleton pattern.
"""
from __future__ import annotations

import functools
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Dict, Iterable, Optional

import numpy as np

_log = logging.getLogger("originstack")

_MAX_LOG_LINES = 500
_MAX_FRAME_ROWS = 1500        # the frame graph plots every frame of a session
_MAX_FRAME_THUMBS = 300    # per-frame preview ring (the frame graph picks frames from the whole session)
_MAX_NAMED = 16            # retained milestone previews


def _decimate(rgb, max_dim: int):
    """Average ``rgb`` (HWC float) down by an integer factor to at most ``max_dim`` px.

    Stretching a full 2048x3056 sub to make a 512 px thumbnail took ~2.5 s, nearly all of it
    in the stretch's statistics over pixels the thumbnail then throws away; averaging first
    leaves ~0.2 s, so every processed frame can have a thumbnail rather than every fifth.
    """
    import numpy as np
    a = np.asarray(rgb)
    h, w = a.shape[:2]
    f = -(-max(h, w) // max_dim)
    if f <= 1 or a.ndim != 3:
        return a
    hb, wb = h // f, w // f
    if hb < 1 or wb < 1:
        return a
    return a[:hb * f, :wb * f].reshape(hb, f, wb, f, a.shape[2]).mean(axis=(1, 3), dtype=np.float32)


def compare_skip_sets(old_skip, step_id: str):
    """For a before/after comparison of one Phase 4 step: ``(other_skip, on_now)`` -- the
    skip list with ``step_id`` flipped, and whether the step is applied in the current
    result. Pure; ``ValueError`` for a name that is not a toggleable step."""
    from src.postprocess import PHASE4_TOGGLES
    if step_id not in {i for i, _, _, _ in PHASE4_TOGGLES}:
        raise ValueError(f'not a Phase 4 step: {step_id}')
    old = set(old_skip or [])
    on_now = step_id not in old
    return sorted(old ^ {step_id}), on_now


def compare_order(img_cur, img_other, on_now: bool):
    """The pair as ``(off, on)`` whichever of the two is the current result."""
    return (img_other, img_cur) if on_now else (img_cur, img_other)


def compare_reduce(rgb, starless, max_dim: int):
    """``rgb`` (and its starless layer, same shape) averaged down to at most ``max_dim``
    px on the long side by the same integer factor."""
    small = _decimate(rgb, max_dim)
    if starless is not None:
        starless = _decimate(starless, max_dim)
        if starless.shape != small.shape:
            starless = None
    return small, starless


def render_compare_jpeg(rgb, starless, kw: dict, max_dim: int = 1600) -> bytes:
    """One side of a comparison: reduce, stretch with ``kw`` and encode a JPEG whose long
    side is at most ``max_dim``. ``RuntimeError`` when the stretch backend is missing."""
    from src.io_fits import preview_jpeg_from_uint8, render_preview_rgb_float, to_uint8
    small, sl = compare_reduce(rgb, starless, max_dim)
    h, w = np.shape(rgb)[:2]
    img = render_preview_rgb_float(small, starless=sl, pixel_scale=small.shape[0] * small.shape[1] / (h * w), **kw)
    if img is None:
        raise RuntimeError(f"the {kw['stretch']} stretch is unavailable")
    return preview_jpeg_from_uint8(to_uint8(img), max_dim=max_dim)


_IMMUTABLE = (str, int, float, bool, bytes, type(None))


def _plain_copy(obj):
    """``copy.deepcopy`` for the state's plain dicts, lists and scalars, several times faster:
    ``snapshot`` copies up to 1500 frame rows under the lock on every poll of a long run.
    Anything else still goes through ``deepcopy``."""
    if isinstance(obj, _IMMUTABLE):
        return obj
    if type(obj) is dict:
        return {k: _plain_copy(v) for k, v in obj.items()}
    if type(obj) is list:
        return [_plain_copy(v) for v in obj]
    if type(obj) is tuple:
        return tuple(_plain_copy(v) for v in obj)
    import copy
    return copy.deepcopy(obj)


def _slugify(text: str) -> str:
    s = re.sub(r'[^a-z0-9]+', '-', str(text).lower()).strip('-')
    return s or 'preview'


def _forwarded(fn):
    """A publish method that, in a run's own process (``run_process``), is sent to the
    window's process and applied there instead of here."""
    name = fn.__name__

    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        if self._sink is not None:
            if self.active:
                self._sink(name, a, kw)
            return None
        return fn(self, *a, **kw)
    return wrapper


class UIEvents:
    def __init__(self) -> None:
        self.active = False
        # In a run's own process: ``sink(op, args, kwargs)`` sends what would change the state
        # here to the window's process (``run_process``), which applies it. None in the window.
        self._sink = None
        # In the window: ``remote(name, args)`` calls the run's process for the Phase 4 work
        # its session holds (``remember_postprocess`` stayed there).
        self._remote = None
        self._lock = threading.Lock()
        self._version = 0          # bumped on every state change (GUI polls this)
        # latest preview (back-compat single slot)
        self._preview_version = 0
        self._preview_caption = ""
        self._last_preview_time = 0.0
        # > 0 while a hidden Phase 4 re-run (real-detail check) must not show its pictures
        self._preview_mute = 0
        # --detail-check's map for the viewer's "Real detail" layer (set_detail_overlay)
        self._detail: Optional[dict] = None
        self._detail_version = 0
        # --field-check's findings for the viewer's "Findings" markers (set_field_markers)
        self._findings: Optional[dict] = None
        self._findings_version = 0
        # --animate's file (WebP, else GIF) for the viewer's "Play animation" button
        self._animation: Optional[dict] = None
        self._animation_version = 0
        # named milestone previews: slug -> {caption, ver, jpeg}
        self._named: "OrderedDict[str, dict]" = OrderedDict()
        self._named_version = 0
        self._latest_slug = ""
        # per-frame thumbnails (ring)
        self._frame_thumbs: "OrderedDict[int, dict]" = OrderedDict()
        self._frame_thumb_seq = 0
        self._frame_thumbs_version = 0
        # The image the run's preview JPEG was stretched from, kept so the
        # user can pick another stretch once the run is done (restretch()).
        self._final_src: Optional[dict] = None
        self._share_lock = threading.Lock()
        # What switching Phase 4 steps off and on afterwards needs (remember_postprocess).
        self._pp_session: Optional[dict] = None
        self._state: Dict[str, Any] = {
            'run': {},                 # target/output/frame counts
            'phase': 0,
            'phase_title': '',
            'phases': {},              # {n: {'title', 'started', 'elapsed'}}
            'progress': {'label': '', 'done': 0, 'total': 0,
                         'started': None, 'eta': None},
            'log': [],
            'log_total': 0,            # lines logged this run, also those 'log' no longer keeps
            'frames': [],              # recent per-frame metric rows
            'frame_report': [],        # --frame-report: kept/rejected verdict per light
            'review': {'waiting': False, 'frames': []},   # the run is paused for the user's frame review
            'summary': None,
            'done': False,
            'run_status': 'idle',      # 'idle' | 'running' | 'ok' | 'error'
            'run_error': None,
        }
        # Static for the process lifetime -- computed once rather than on
        # every snapshot() call, unlike the other snap fields above which
        # genuinely change per-run.
        from src.utils import read_version
        self._app_version = read_version()

    # ── attach/detach (replaces WebView's HTTP server lifecycle) ──────────

    def attach(self) -> None:
        """Activate publishing -- called once by the desktop app before a
        run starts. A plain CLI run never calls this, so ``active`` stays
        False and every publish method below stays a true no-op."""
        self.active = True

    def detach(self) -> None:
        self.active = False

    # ── publish API (no-ops while inactive) ──────────────────────────────

    def _bump(self) -> None:
        self._version += 1

    @_forwarded
    def log(self, text: str) -> None:
        if not self.active:
            return
        with self._lock:
            log = self._state['log']
            for line in str(text).split('\n'):
                if line.strip():
                    log.append(line)
                    self._state['log_total'] += 1
            if len(log) > _MAX_LOG_LINES:
                del log[:len(log) - _MAX_LOG_LINES]
            self._bump()

    @_forwarded
    def set_run_info(self, **info: Any) -> None:
        if not self.active:
            return
        with self._lock:
            self._state['run'].update(info)
            self._bump()

    @_forwarded
    def phase(self, num: int, title: str) -> None:
        if not self.active:
            return
        now = time.time()
        with self._lock:
            prev = self._state['phase']
            if prev and prev in self._state['phases']:
                p = self._state['phases'][prev]
                p['elapsed'] = now - p['started']
            self._state['phase'] = num
            self._state['phase_title'] = title
            self._state['phases'][num] = {'title': title, 'started': now,
                                          'elapsed': None}
            self._state['progress'] = {'label': '', 'done': 0, 'total': 0,
                                       'started': now, 'eta': None}
            self._bump()

    @_forwarded
    def progress(self, label: str, done: int, total: int) -> None:
        if not self.active:
            return
        with self._lock:
            done = int(done)
            total = int(total)
            previous = self._state['progress']
            # done == 0 opens a new count: its time left is not measured from the last one's start
            started = (previous.get('started') if done > 0 else None) or time.time()
            elapsed = max(0.0, time.time() - started)
            eta = None
            if done > 0 and total > done:
                eta = elapsed * (total - done) / done
            self._state['progress'] = {'label': label, 'done': done,
                                       'total': total, 'started': started,
                                       'eta': eta}
            self._bump()

    @_forwarded
    def clear_frames(self) -> None:
        """Empty the per-frame table (a live stack's rows, before the full run scores the
        same frames again)."""
        with self._lock:
            self._state['frames'] = []
            self._bump()

    @_forwarded
    def frame_metrics(self, name: str, metrics: Optional[dict],
                      accepted: bool = True) -> None:
        if not self.active:
            return
        m = metrics or {}
        row = {'name': name,
               'score': round(float(m.get('score', 0.0)), 1),
               'snr': round(float(m.get('snr', 0.0)), 2),
               'stars': int(m.get('star_count', 0)),
               'fwhm': round(float(m.get('fwhm', 0.0)), 2),
               'ok': bool(accepted)}
        with self._lock:
            rows = self._state['frames']
            rows.append(row)
            if len(rows) > _MAX_FRAME_ROWS:
                del rows[:len(rows) - _MAX_FRAME_ROWS]
            self._bump()

    @_forwarded
    def review_request(self, rows: list) -> None:
        """The run is waiting for the user to look at the frames (``RunManager._review_hook``).
        ``rows``: one dict per light (name, score, snr, stars, fwhm, ok, reason)."""
        if not self.active:
            return
        with self._lock:
            self._state['review'] = {'waiting': True, 'frames': [dict(r) for r in rows]}
            self._bump()

    @_forwarded
    def review_done(self) -> None:
        with self._lock:
            if self._state.get('review'):
                self._state['review'] = {'waiting': False, 'frames': []}
                self._bump()

    @_forwarded
    def frame_report(self, rows: list) -> None:
        """Publish the per-frame kept/rejected table (``src/frame_report.py``)."""
        if not self.active:
            return
        with self._lock:
            self._state['frame_report'] = [dict(r) for r in rows]
            self._bump()

    @staticmethod
    def _stretch_kw(args) -> dict:
        """Extract stretch parameters from an args namespace (or defaults)."""
        from src.io_fits import preview_stretch_kw
        return preview_stretch_kw(args)

    def _set_named_slot(self, slug: str, caption: str, data: bytes) -> None:
        """Register / update a named viewer slot (caller holds the lock)."""
        self._named_version += 1
        self._named[slug] = {'caption': caption, 'ver': self._named_version,
                             'jpeg': data}
        self._named.move_to_end(slug)
        self._latest_slug = slug
        # evict oldest slots beyond the cap (keep 'final' + newest)
        while len(self._named) > _MAX_NAMED:
            for k in list(self._named.keys()):
                if k != 'final' and k != self._latest_slug:
                    del self._named[k]
                    break
            else:
                break
        self._bump()

    def preview(self, rgb, caption: str, args=None, slot: Optional[str] = None,
                min_interval: float = 2.0) -> None:
        """Publish a stretched preview of an HWC float32 image. Encoding is
        throttled so frequent milestones don't spend time on JPEG encodes.
        The preview is registered as a named slot so it can be picked for
        before/after compare."""
        if not self.active or self._preview_mute:
            return
        now = time.time()
        if now - self._last_preview_time < min_interval:
            return
        kw = self._stretch_kw(args)
        if slot not in ('final', 'live-stack'):      # a --look's finishing is for the result only
            kw.pop('finish', None)
        try:
            from src.io_fits import preview_jpeg_bytes
            data = preview_jpeg_bytes(rgb, max_dim=1024, **kw)
        except Exception:
            return
        if not data:
            return
        self._last_preview_time = now
        self._deliver('_apply_preview', _slugify(slot or caption), caption, data, now)

    def _deliver(self, op: str, *a) -> None:
        """Apply a computed change here, or send it to the window's process."""
        if self._sink is not None:
            self._sink(op, a, {})
        else:
            getattr(self, op)(*a)

    def _apply_preview(self, slug: str, caption: str, data: bytes, now: float) -> None:
        with self._lock:
            self._preview_caption = caption
            self._preview_version += 1
            self._last_preview_time = now
            self._set_named_slot(slug, caption, data)

    def _apply_named(self, slug: str, caption: str, data: bytes) -> None:
        with self._lock:
            self._set_named_slot(slug, caption, data)

    @contextmanager
    def muted_previews(self):
        """Inside the block, ``preview`` publishes nothing: a hidden re-run of Phase 4 on
        other data (the real-detail check's half-stacks) would otherwise show its steps."""
        with self._lock:
            self._preview_mute += 1
        try:
            yield
        finally:
            with self._lock:
                self._preview_mute -= 1

    def publish_image(self, rgb8, slug: str, caption: str, max_dim: int = 1024) -> None:
        """Publish an already-rendered uint8 HWC picture (an overlay, a report image) as a named
        slot, unthrottled: it is a result, not a progress milestone."""
        if not self.active:
            return
        try:
            import io as _io

            from PIL import Image

            from src.io_fits import JPEG_SAVE_KW
            im = Image.fromarray(rgb8)
            im.thumbnail((max_dim, max_dim))
            buf = _io.BytesIO()
            im.save(buf, format='JPEG', quality=90, **JPEG_SAVE_KW)
            data = buf.getvalue()
        except Exception:
            _log.debug("publish_image: encode failed", exc_info=True)
            return
        self._deliver('_apply_named', slug, caption, data)

    def set_detail_overlay(self, support, caption: str, max_dim: int = 2048) -> None:
        """Keep the real-detail map (``detail_check.assess``'s ``support``, the finished
        picture's size) for the viewer: a transparent RGBA layer, point-sampled to at most
        ``max_dim`` px, and the support values at the same pixels for the read-out."""
        if not self.active:
            return
        from src.detail_check import overlay_rgba
        sup = np.asarray(support, np.float32)
        h, w = sup.shape
        step = max(1, int(np.ceil(max(h, w) / float(max_dim))))
        small = sup[::step, ::step]
        rgba = overlay_rgba(small, scale=step)                       # unconfirmed detail only
        rgba_all = overlay_rgba(small, confirmed=True, scale=step)   # and the confirmed
        self._deliver('_apply_detail', {'rgba': rgba, 'rgba_all': rgba_all, 'support': small,
                                        'step': step, 'size': (w, h), 'caption': caption})

    def _apply_detail(self, detail: dict) -> None:
        with self._lock:
            self._detail = detail
            self._detail_version += 1
            self._bump()

    @_forwarded
    def set_field_markers(self, markers: list, size, caption: str) -> None:
        """Keep the field check's findings (``field_check.markers_for``) for the viewer, made for
        a real picture of ``size`` (w, h) pixels."""
        if not self.active:
            return
        with self._lock:
            self._findings = {'markers': [dict(m) for m in markers], 'size': tuple(size),
                              'caption': caption}
            self._findings_version += 1
            self._bump()

    @_forwarded
    def set_animation(self, path: str, caption: str) -> None:
        """Keep the path of --animate's animation (``animation.run_animation``) for the window."""
        if not self.active:
            return
        with self._lock:
            self._animation = {'path': os.path.abspath(path), 'caption': caption}
            self._animation_version += 1
            self._bump()

    def animation(self) -> Optional[dict]:
        """{'path', 'caption'} of the run's animation, or None."""
        with self._lock:
            return None if self._animation is None else dict(self._animation)

    def field_markers(self) -> Optional[dict]:
        """{'markers': [...], 'size': (W, H), 'caption'} or None."""
        with self._lock:
            f = self._findings
            return None if f is None else {'markers': [dict(m) for m in f['markers']],
                                           'size': f['size'], 'caption': f['caption']}

    def clear_detail_overlay(self) -> None:
        with self._lock:
            if self._detail is not None:
                self._detail = None
                self._detail_version += 1
                self._bump()

    def detail_overlay(self) -> Optional[dict]:
        """{'rgba': (h, w, 4) uint8 (unconfirmed detail), 'rgba_all' (confirmed too), 'size':
        (W, H) of the real picture, 'caption'} or None."""
        with self._lock:
            d = self._detail
            return None if d is None else {k: d[k] for k in ('rgba', 'rgba_all', 'size', 'caption')}

    def detail_at(self, x: int, y: int) -> Optional[float]:
        """The real-detail support (0-1) at real-picture pixel (x, y); None where the picture
        shows no detail above the noise there, or without a map."""
        with self._lock:
            d = self._detail
        if d is None:
            return None
        sup, step = d['support'], d['step']
        j, i = int(x) // step, int(y) // step
        if not (0 <= i < sup.shape[0] and 0 <= j < sup.shape[1]):
            return None
        v = float(sup[i, j])
        return v if np.isfinite(v) else None

    def frame_preview(self, name: str, rgb, args=None,
                      max_dim: int = 512) -> None:
        """Publish a small thumbnail of a single processed light (Phase 1).
        Stored in a bounded ring; the viewer can page through them.

        A single unstacked sub's per-pixel colour noise (no rejection-combine
        averaging yet) can blow up into a misleading solid green/blue blob
        once downsized to ring-thumbnail size -- partially desaturated here
        (this path only) so it reads as noisy-but-legible star field instead.
        """
        if not self.active:
            return
        kw = self._stretch_kw(args)
        kw.pop('finish', None)
        try:
            from src.io_fits import preview_jpeg_bytes
            data = preview_jpeg_bytes(_decimate(rgb, max_dim), max_dim=max_dim,
                                      desaturate=0.6, **kw)
        except Exception:
            return
        if not data:
            return
        self._deliver('_apply_frame_thumb', name, data)

    def _apply_frame_thumb(self, name: str, data: bytes) -> None:
        with self._lock:
            self._frame_thumb_seq += 1
            fid = self._frame_thumb_seq
            self._frame_thumbs[fid] = {'id': fid, 'name': name, 'jpeg': data}
            while len(self._frame_thumbs) > _MAX_FRAME_THUMBS:
                self._frame_thumbs.popitem(last=False)
            self._frame_thumbs_version += 1
            self._bump()

    def remember_final_preview(self, rgb, path: str, args=None, starless=None,
                               starless_img=None, share=None, kw: Optional[dict] = None) -> None:
        """Keep the image ``path`` (the run's preview JPEG) was just stretched
        from, with the settings used, so ``restretch`` can redo it with another
        stretch. Holds a full-resolution float image until the next run starts,
        so it is only kept while the desktop app is attached. The last call
        wins: in a multi-target run that is the last JPEG written. ``starless``
        is the layered stretch's layer; ``starless_img`` the run's own starless
        picture (``--remove-stars``), which ``starless_view`` then shows. ``share``: what the share card says
        (``{'title', 'fields', 'text', 'on'}``, see ``set_share``). ``kw``: its stretch
        settings, when they are not those of ``args`` (a planetary stack)."""
        if not self.active:
            return
        kw = self._stretch_kw(args) if kw is None else dict(kw)
        from src.io_fits import preview_exports
        exports = tuple(preview_exports(args)) if args is not None else ()
        if self._sink is not None:       # the window needs its own copy of the pixels
            rgb = np.asarray(rgb)
            starless = None if starless is None else np.asarray(starless)
            starless_img = None if starless_img is None else np.asarray(starless_img)
        self._deliver('_apply_final_src', rgb, starless, os.path.abspath(path), kw, exports,
                      starless_img, share)

    def _apply_final_src(self, rgb, starless, path: str, kw: dict, exports,
                         starless_img=None, share=None) -> None:
        with self._lock:
            self._final_src = {'rgb': rgb, 'starless': starless, 'path': path,
                               'kw': kw, 'kw0': dict(kw), 'exports': exports,
                               'share': dict(share or {'title': None, 'fields': [],
                                                       'text': None, 'on': False})}
            if starless_img is not None:
                self._final_src['starless_img'] = starless_img
            self._bump()

    def _apply_pp_remote(self) -> None:
        """The run's process holds a finished Phase 4 (``remember_postprocess``)."""
        with self._lock:
            self._pp_session = {'remote': True}
            self._bump()

    def _remote_call(self, name: str, *a):
        if self._remote is None:
            raise RuntimeError("the run's process has ended; start a new run")
        return self._remote(name, a)

    def remember_postprocess(self, linear, args, final, stats, snaps) -> None:
        """Keep a finished Phase 4 -- the linear stack it started from, its settings and the
        per-step snapshots -- so ``rerun_postprocess`` can redo it with steps switched on or
        off. Holds the linear stack plus about one image per enabled step until the next
        run starts, so only while the desktop app is attached. The last call wins."""
        if not self.active:
            return
        with self._lock:
            self._pp_session = {'linear': linear, 'args': args, 'final': final,
                                'stats': stats, 'snaps': snaps}
            self._bump()
        if self._sink is not None:       # kept here; the window asks for the work by name
            self._sink('_apply_pp_remote', (), {})

    def postprocess_steps(self) -> Optional[list]:
        """The Phase 4 steps of the remembered run as {id, label, on}, or None."""
        from src.postprocess import phase4_toggles
        with self._lock:
            sess = self._pp_session
        if sess is not None and sess.get('remote'):
            return self._remote_call('postprocess_steps')
        return None if sess is None else phase4_toggles(sess['args'])

    def rerun_postprocess(self, off: Iterable[str], gas: Optional[float] = None) -> Optional[bytes]:
        """Redo Phase 4 with exactly the toggleable steps in ``off`` skipped (and the gas layers at
        strength ``gas``, when the run has them), resuming at the
        earliest step that differs from the last run (``postprocess.StepSnapshots``), then
        re-render the final preview with the stretch it has now (as ``restretch``). Returns
        the viewer JPEG, or None when nothing changed. Slow (seconds to a minute): call it
        off the GUI thread. ``RuntimeError`` when there is no run to redo."""
        with self._lock:
            sess, fs = self._pp_session, self._final_src
        if sess is None or fs is None:
            raise RuntimeError('no finished run to post-process again')
        out = (self._remote_call('_rerun_compute', sorted(off), gas) if sess.get('remote')
               else self._rerun_compute(off, gas))
        if out is None:
            return None
        result, starless, kw = out
        # the real-detail map described the picture before this change
        self.clear_detail_overlay()
        with self._lock:
            if self._final_src is not fs:
                raise RuntimeError('a new run started')
            from src.stretch_editor import STRETCH_KEYS
            # what the user set in the stretch editor (and the stretch and colour picked) stays;
            # the noise scale and anchor come from the new run
            kw.update({k: fs['kw'][k] for k in STRETCH_KEYS if k in fs['kw']})
            fs.update(rgb=result, starless=starless, kw=kw)
            fs.pop('starless_img', None)
            for cached in ('_edit', '_full', '_sky', '_stretched', '_picture'):
                fs.pop(cached, None)
        return self.restretch(kw['stretch'], kw['color'])

    def _rerun_compute(self, off: Iterable[str], gas: Optional[float] = None):
        """The Phase 4 re-run of ``rerun_postprocess``, where the session is held: ``(result,
        starless, stretch kw of the new run)``, or None when nothing changed."""
        from src.postprocess import phase4_resume_step, phase4_toggles, postprocess_stack
        with self._lock:
            sess = self._pp_session
        if sess is None:
            raise RuntimeError('no finished run to post-process again')
        args, snaps = sess['args'], sess['snaps']
        # a step this run cannot switch (the background steps while the gas layers are on)
        # keeps its setting
        ids = {t['id'] for t in phase4_toggles(args)}
        old = set(getattr(args, 'skip_step', None) or [])
        new = (old - ids) | (set(off) & ids)
        changed = (old ^ new) & ids
        strength = getattr(args, 'gas_strength', None)
        if gas is not None and 'gas' in ids and gas != strength:
            changed.add('gas')
        else:
            gas = strength
        if not changed:
            return None
        resume = phase4_resume_step(changed)
        snaps.resume = None if resume == 'early' else resume
        args.skip_step, args.gas_strength = sorted(new), gas
        args._pp_snaps = snaps
        try:
            result = postprocess_stack(sess['linear'].copy(), args, sess['final'], sess['stats'])
        except BaseException:
            # the snapshots no longer match args.skip_step: restore it and start over
            args.skip_step, args.gas_strength = sorted(old), strength
            snaps.reset()
            raise
        finally:
            snaps.resume = None
            del args._pp_snaps
        starless = None
        if getattr(args, 'layered_stretch', False) and getattr(args, 'stretch', 'ghs') == 'ghs':
            from src.star_removal import starless_from_image
            starless = starless_from_image(result)
        return result, starless, self._stretch_kw(args)

    def compare_postprocess_step(self, step_id: str, max_dim: int = 1600, cancel=None):
        """Before/after of one Phase 4 step: ``(off_jpeg, on_jpeg)`` -- the finished run's
        final image with ``step_id`` skipped and applied, each stretched like the final
        preview and reduced to ``max_dim`` px. The current result is one side; the other
        is a Phase 4 re-run resumed from the snapshots on a private copy of the settings
        and the snapshot table, so the run's image, JPEG, side files and ``skip_step`` are
        untouched (nothing is written; steps that write files or query the network are
        switched off on the copy, as in the uncertainty runs). Slow (the re-run), so call
        it off the GUI thread. ``cancel`` (a ``threading.Event``) set -> ``RunCancelled``
        once the re-run returns (Phase 4 steps do not poll it). ``RuntimeError`` without a
        finished run; ``ValueError`` for a step this run did not use."""
        from src.models import RunCancelled
        with self._lock:
            sess, fs = self._pp_session, self._final_src
        if sess is None or fs is None:
            raise RuntimeError('no finished run to compare steps of')
        if sess.get('remote'):
            # Phase 4 steps do not poll the cancel flag, so the remote side needs none
            result, starless, kw_other, on_now = self._remote_call('_compare_compute', step_id)
        else:
            result, starless, kw_other, on_now = self._compare_compute(step_id, cancel)
        if cancel is not None and cancel.is_set():
            raise RunCancelled()
        with self._lock:
            if self._final_src is not fs:
                raise RuntimeError('a new run started')
            kw_cur = dict(fs['kw'])
            rgb_cur, sl_cur = fs['rgb'], fs['starless']
        from src.stretch_editor import STRETCH_KEYS
        kw_other.update({k: kw_cur[k] for k in STRETCH_KEYS if k in kw_cur})
        jpeg_cur = render_compare_jpeg(rgb_cur, sl_cur, kw_cur, max_dim)
        jpeg_other = render_compare_jpeg(result, starless, kw_other, max_dim)
        return compare_order(jpeg_cur, jpeg_other, on_now)

    def _compare_compute(self, step_id: str, cancel=None):
        """The Phase 4 re-run of ``compare_postprocess_step``, where the session is held:
        ``(result, starless, stretch kw of the re-run, whether the step is on now)``."""
        import copy

        from src.postprocess import phase4_resume_step, phase4_toggles, postprocess_stack
        from src.uncertainty import _QUIET_OFF
        with self._lock:
            sess = self._pp_session
        if sess is None:
            raise RuntimeError('no finished run to compare steps of')
        args = sess['args']
        if step_id not in {t['id'] for t in phase4_toggles(args)}:
            raise ValueError(f'this run did not use the step {step_id}')
        other_skip, on_now = compare_skip_sets(getattr(args, 'skip_step', None), step_id)
        other = copy.copy(args)
        for name in _QUIET_OFF:
            if name != 'photometric_calibration' and hasattr(other, name):
                setattr(other, name, False)
        other._diagnostic_dir = None
        other.skip_step = other_skip
        other._cancel_event = cancel
        snaps = sess['snaps'].fork()
        resume = phase4_resume_step({step_id})
        snaps.resume = None if resume == 'early' else resume
        other._pp_snaps = snaps
        result = postprocess_stack(sess['linear'].copy(), other, sess['final'], sess['stats'])
        if cancel is not None and cancel.is_set():
            return None, None, {}, on_now
        starless = None
        if getattr(other, 'layered_stretch', False) and getattr(other, 'stretch', 'ghs') == 'ghs':
            from src.star_removal import starless_from_image
            starless = starless_from_image(result)
        return result, starless, self._stretch_kw(other), on_now

    def starless_view(self, on: bool) -> bytes:
        """Show the final image without its stars (``on``) or with them again, in the
        viewer's 'final' slot. A run with ``--remove-stars`` brought its own starless
        picture (with nn: the starless linear stack post-processed like the main image);
        otherwise stars come out with the remover ``--remove-stars-method inpaint`` uses, on
        the finished image (the nn method works on the linear stack, not here).
        Switching on also writes ``<preview stem>_starless.jpg`` (and the run's PNG exports)
        next to the preview; the stars-in files are left alone. The first switch after a
        run or a re-run detects and removes the stars, so call it off the GUI thread.
        Returns the viewer-sized JPEG; ``RuntimeError`` when there is no finished image or
        no usable star detections."""
        from src.io_fits import (
            preview_jpeg_from_uint8,
            render_preview_rgb_float,
            to_uint8,
            write_final_images,
        )
        with self._lock:
            fs = self._final_src
            if fs is None:
                raise RuntimeError('no finished preview to remove stars from')
            cached = fs.get('starless_img')
            rgb, kw = fs['rgb'], dict(fs['kw'])
        if on:
            starless = cached
            if starless is None:
                from src.star_removal import starless_from_image
                starless = starless_from_image(rgb)
                if starless is None:
                    raise RuntimeError('no usable star detections to remove')
            src = starless
        else:
            src = rgb
        img = render_preview_rgb_float(src, starless=None if on else fs['starless'], **kw)
        if img is None:
            raise RuntimeError(f"the {kw['stretch']} stretch is unavailable")
        if on:
            stem = os.path.splitext(fs['path'])[0] + '_starless.jpg'
            write_final_images(img, stem, fs.get('exports', ()))
        data = preview_jpeg_from_uint8(to_uint8(img))
        with self._lock:
            if self._final_src is fs and fs['rgb'] is rgb:    # not replaced by a new run / re-run
                if on:
                    fs['starless_img'] = starless
                caption = 'Final (starless)' if on else 'Final (post-processed)'
                self._set_named_slot('final', caption, data)
        return data

    def restretch(self, stretch: str, color: str, params: Optional[dict] = None) -> bytes:
        """Re-render the remembered final preview with ``stretch``/``color`` (and the stretch
        editor's ``params``: ghs_b, ghs_sp, ghs_hp, black_sigma, white_pct, finish ...), overwrite
        its JPEG (and its ``--export png``/``png16`` copies) and update the 'final' viewer slot.
        With ``params`` the settings are also saved beside it (``<stem>_look.json``, ``--look``);
        from then on that file follows the picture.
        Returns the viewer-sized JPEG bytes. Runs the full-resolution stretch, so call it
        off the GUI thread. Raises ``RuntimeError`` when there is nothing to re-stretch or
        the stretch backend is unavailable; ``OSError`` when the file cannot be written."""
        from src.io_fits import preview_jpeg_from_uint8, to_uint8, write_final_images
        from src.stretch_editor import kw_for_render, write_look
        with self._lock:
            src = self._final_src
        if src is None:
            raise RuntimeError('no finished preview to re-stretch')
        kw = kw_for_render(src['kw'], params, stretch, color) if params else \
            dict(src['kw'], stretch=stretch, color=color)
        img = self._render_full(src, src['rgb'], src['starless'], kw)
        write_final_images(img, src['path'], src.get('exports', ()))
        if params or src.get('look_saved'):
            try:
                write_look(os.path.splitext(src['path'])[0] + '_look.json', kw)
                src['look_saved'] = True
            except OSError as e:         # the picture itself is saved
                _log.warning("look file not written: %s", e)
        try:
            self._write_share(src)       # a share card shows the picture as it is now
        except Exception as e:           # the picture itself is saved
            _log.warning("share card not updated: %s", e)
        data = preview_jpeg_from_uint8(to_uint8(img))
        with self._lock:
            # A new run may have started while this rendered: its state wins.
            if self._final_src is src:
                src['kw'] = kw
                caption = self._named.get('final', {}).get('caption', 'Final (post-processed)')
                self._set_named_slot('final', caption, data)
        return data

    # Pictures up to this size keep their full-size stretch, 12 bytes a pixel, and about 36 more
    # once detail is edited.
    _KEEP_STRETCHED_PIXELS = 13_000_000

    @staticmethod
    def _split_finish(rgb, kw: dict) -> tuple:
        """The settings of ``kw`` without the finishing, and what a stretch with them is kept as."""
        stretch = {k: v for k, v in kw.items() if k != 'finish'}
        return stretch, (id(rgb), repr(sorted(stretch.items())))

    def _full_picture(self, fs: dict, rgb):
        """``finish.FullPicture`` of the final image, made when first needed."""
        from src.finish import FullPicture
        with self._lock:
            kept = fs.get('_picture')
            if kept is None or kept[0] is not rgb:
                kept = fs['_picture'] = (rgb, FullPicture(rgb))
            return kept[1]

    def prepare_finish(self) -> None:
        """Work out what the detail sliders need to know of the full picture (about a second), so
        the first one moved does not wait for it. Call it off the GUI thread."""
        with self._lock:
            fs = self._final_src
        from src.stretch_editor import PLANET
        if fs is not None and fs['kw']['stretch'] != PLANET:     # that one is drawn at full size
            full = self._full_picture(fs, fs['rgb'])
            _ready = full.noise, full.opened

    def _render_full(self, fs: dict, rgb, starless, kw: dict, pixel_scale: float = 1.0):
        """``rgb`` (the picture in ``fs``, or its reduced copy) rendered with ``kw``. The stretch
        is kept apart from the finishing, so changing only the latter skips the slower half."""
        from src.finish import apply_finish
        from src.io_fits import render_preview_rgb_float
        stretch, key = self._split_finish(rgb, kw)
        kept = fs.get('_stretched')
        if kept is None or kept['key'] != key:
            img = render_preview_rgb_float(rgb, starless=starless, pixel_scale=pixel_scale, **stretch)
            if img is None:
                raise RuntimeError(f"the {kw['stretch']} stretch is unavailable")
            kept = {'key': key, 'img': img, 'memo': {}}
            keep = rgb is fs['rgb'] and rgb.shape[0] * rgb.shape[1] <= self._KEEP_STRETCHED_PIXELS
            with self._lock:
                if keep and self._final_src is fs and fs['rgb'] is rgb:
                    fs['_stretched'] = kept
                else:
                    fs.pop('_stretched', None)
                    kept['memo'] = None
        return apply_finish(kept['img'], kw.get('finish'), rgb, pixel_scale, memo=kept['memo'])

    def _render_part(self, fs: dict, rgb, kw: dict, box) -> Optional[tuple]:
        """Only ``box`` (x0, y0, x1, y1) of the final picture at full size: ``(x0, y0, uint8
        pixels)``. None while its full-size stretch with these settings is not there
        (``full_view`` leaves it)."""
        from src.finish import Whole, finish_part
        from src.io_fits import to_uint8
        kept = fs.get('_stretched')
        if kept is None or kept['key'] != self._split_finish(rgb, kw)[1]:
            return None
        whole = kept.get('whole')
        if whole is None:
            whole = kept['whole'] = Whole(kept['img'], self._full_picture(fs, rgb))
        return box[0], box[1], to_uint8(finish_part(kept['img'], kw.get('finish'), whole, box, kept['memo']))

    # ── the picture with a caption strip (share card) ───────────────────

    def share_state(self) -> Optional[dict]:
        """What the finished picture's share card says: ``{'title', 'fields', 'text', 'on'}``,
        or None without a finished picture."""
        with self._lock:
            fs = self._final_src
            return None if fs is None else dict(fs['share'])

    def set_share(self, on: bool, text: Optional[str] = None) -> Optional[str]:
        """Switch the share card of the finished picture on or off, with the user's own line
        ``text``. On: writes ``<stem>_share.jpg`` from the saved preview JPEG, shows it in the
        viewer's 'share' slot and returns its path; ``restretch`` then keeps it up to date.
        Off: takes the slot away; a card already written stays on disk. Call it off the GUI
        thread. ``RuntimeError`` when there is no finished picture or no card could be made."""
        with self._lock:
            fs = self._final_src
            if fs is None:
                raise RuntimeError('no finished picture to caption')
            fs['share'].update(on=bool(on), text=text)
            if not on:
                if self._named.pop('share', None) is not None:
                    self._named_version += 1
                    self._latest_slug = next(reversed(self._named), '')
                    self._bump()
                return None
        path = self._write_share(fs)
        if path is None:
            raise RuntimeError('the saved picture is missing')
        return path

    def _write_share(self, fs: dict) -> Optional[str]:
        """Write the share card of ``fs`` when it is on, and show it in the 'share' slot."""
        from PIL import Image

        from src.io_fits import preview_jpeg_from_uint8
        from src.share_card import CREDIT, write_share_card
        with self._share_lock:           # a tick and a re-stretch must not write it at once
            with self._lock:
                share = dict(fs['share'])
            if not share['on']:
                return None
            path = write_share_card(fs['path'], share['title'],
                                    [t for _label, t in share['fields']] + [CREDIT], share['text'])
            if path is None:
                return None
            with Image.open(path) as im:
                data = preview_jpeg_from_uint8(np.asarray(im.convert('RGB')))
            with self._lock:
                if self._final_src is fs and fs['share']['on']:
                    self._set_named_slot('share', 'Share picture', data)
                    self._bump()
        return path

    # ── interactive stretch editor ─────────────────────────────────────

    def stretch_state(self) -> Optional[dict]:
        """The stretch settings the remembered final preview has now (stretch, color and the
        editor's ghs_b, ghs_sp, ghs_hp, black_sigma, white_pct), or None without one. The
        settings a run started with are kept apart (``reset_stretch``). For a planetary stack
        (stretch ``stretch_editor.PLANET``) the sharpening and the finishing only."""
        from src.stretch_editor import PARAM_DEFAULTS, PLANET, STRETCH_KEYS
        with self._lock:
            fs = self._final_src
            if fs is None:
                return None
            now = {k: fs['kw'][k] for k in STRETCH_KEYS if k in fs['kw']}
            return now if now.get('stretch') == PLANET else {**PARAM_DEFAULTS, **now}

    def reset_stretch(self) -> Optional[dict]:
        """Put the stretch settings back to what the run used; returns them."""
        from src.stretch_editor import STRETCH_KEYS
        with self._lock:
            fs = self._final_src
            if fs is None:
                return None
            for k in STRETCH_KEYS:
                if k in fs['kw0']:
                    fs['kw'][k] = fs['kw0'][k]
                else:
                    fs['kw'].pop(k, None)
        return self.stretch_state()

    def live_stretch(self, params: Optional[dict] = None, stretch: Optional[str] = None,
                     color: Optional[str] = None, max_dim: int = 1400,
                     persist: bool = True, box: Optional[tuple] = None) -> dict:
        """A quick render of the final image with the editor's settings, nothing written.

        The image is a point-sampled reduction (``stretch_editor.subsample``) so the stretch
        sees the full image's noise and percentiles. The settings are kept as the preview's
        current ones (a later Phase 4 re-run or ``restretch`` uses them) unless ``persist`` is
        false (the editor's "show the stretch the run used" peek). Returns ``{'jpeg':
        viewer JPEG bytes, 'hist': linear histogram, 'curve': (axis, output), 'markers':
        {'black': axis position, 'white': axis position}, 'kw': settings used, 'effective':
        the strength, symmetry point and white percentile actually used and whether the nebula
        lift changed the first two, 'lum', 'med', 'sigma', 'curve_hist': what the finishing
        curves act on (``finish.curve_histogram``), 'part': the area ``box`` (x0, y0, x1, y1 on the
        real image) at full size as (x0, y0, uint8 pixels), or None (``_render_part``)}``. The
        stretched copy is kept, so a change to the finishing alone is quicker. ``RuntimeError``
        when there is no finished preview or the stretch is unavailable. Call it off the GUI
        thread."""
        from src import stretch_editor as se
        from src.finish import DETAIL, apply_finish
        from src.io_fits import (
            luminance,
            preview_jpeg_from_uint8,
            render_preview_rgb_float,
            to_uint8,
        )
        with self._lock:
            fs = self._final_src
            if fs is None:
                raise RuntimeError('no finished preview to adjust')
            rgb, starless = fs['rgb'], fs['starless']
            kw = se.kw_for_render(fs['kw'], params, stretch, color)
            cache = fs.get('_edit', {}).get(max_dim)
        if kw['stretch'] == se.PLANET:
            return self._live_planet(fs, rgb, kw, max_dim, persist, box)
        if cache is None or cache['rgb'] is not rgb:
            small = se.subsample(rgb, max_dim)
            sl = starless
            if sl is not None:
                sl = se.subsample(sl, max_dim)
                if sl.shape != small.shape:
                    sl = None
            lum = luminance(small)
            med, sigma = se.sky_of(lum, kw.get('noise_scale', 1.0), kw.get('sky_ref'))
            cache = {'rgb': rgb, 'small': small, 'starless': sl, 'lum': lum, 'med': med,
                     'sigma': sigma, 'hist': se.linear_histogram(small, lum, med, sigma),
                     'scale': (small.shape[0] * small.shape[1]) / (rgb.shape[0] * rgb.shape[1]),
                     'step': se.step_for(rgb.shape, max_dim), 'shown': {}}
            with self._lock:
                if self._final_src is fs and fs['rgb'] is rgb:
                    caches = fs.setdefault('_edit', {})
                    if len(caches) >= 3:                     # a few sizes (drag, rest, ...)
                        caches.pop(next(iter(caches)))
                    caches[max_dim] = cache
        med, sigma, lum = cache['med'], cache['sigma'], cache['lum']
        finish = kw.get('finish')
        plain, key = self._split_finish(rgb, kw)
        shown = cache['shown'].get(key)
        if shown is None:
            info: dict = {}
            img = render_preview_rgb_float(cache['small'], starless=cache['starless'], info=info,
                                           pixel_scale=cache['scale'], **plain)
            if img is None:
                raise RuntimeError(f"the {kw['stretch']} stretch is unavailable")
            shown = {'img': img, 'info': info, 'memo': {},
                     'curve': se.tone_curve(lum, luminance(img), med, sigma)}
            with self._lock:                         # the settings now, and the run's (peek)
                while len(cache['shown']) >= 2:
                    cache['shown'].pop(next(iter(cache['shown'])))
                cache['shown'][key] = shown
        info, full = shown['info'], None
        if cache['step'] > 1 and finish and any(finish.get(k) for k in DETAIL):
            full = self._full_picture(fs, rgb)
        extra: dict = {}
        img = apply_finish(shown['img'], finish, cache['small'], cache['scale'], extra,
                           shown['memo'], full, cache['step'])
        black = se.marker_axis(med + kw['black_sigma'] * sigma, med, sigma)
        white = se.marker_axis(se.white_value(lum, med, sigma, info.get('white_pct', se.WHITE_PCT_SHOWN), kw['black_sigma'],
                                                   kw.get('noise_scale', 1.0)),
                               med, sigma)
        if persist:
            with self._lock:
                if self._final_src is fs and fs['rgb'] is rgb:
                    fs['kw'] = {**fs['kw'], **{k: kw[k] for k in se.STRETCH_KEYS if k in kw}}
        return {'jpeg': preview_jpeg_from_uint8(to_uint8(img), max_dim=max_dim),
                'hist': cache['hist'], 'curve': shown['curve'],
                'markers': {'black': black, 'white': white}, 'kw': kw, 'effective': info,
                'lum': lum, 'med': med, 'sigma': sigma, 'curve_hist': extra['curve_hist'],
                'part': None if box is None else self._render_part(fs, rgb, kw, box)}

    def _live_planet(self, fs: dict, rgb, kw: dict, max_dim: int, persist: bool,
                     box: Optional[tuple]) -> dict:
        """``live_stretch`` for a planetary stack. It is worked out at full size and only the
        JPEG is reduced: every other pixel of a sharpened picture shows neither its detail nor
        its noise, and these pictures are small. There is no sky to draw a histogram of."""
        from src import stretch_editor as se
        from src.finish import apply_finish
        from src.io_fits import preview_jpeg_from_uint8, render_preview_rgb_float, to_uint8
        plain, key = self._split_finish(rgb, kw)
        with self._lock:
            shown = fs.setdefault('_planet', {}).get(key)
        if shown is None:
            shown = {'img': render_preview_rgb_float(rgb, **plain), 'memo': {}}
            with self._lock:                         # the settings now, and the run's (peek)
                kept = fs.setdefault('_planet', {})
                while len(kept) >= 2:
                    kept.pop(next(iter(kept)))
                kept[key] = shown
        extra: dict = {}
        out = to_uint8(apply_finish(shown['img'], kw.get('finish'), rgb, info=extra, memo=shown['memo']))
        if persist:
            with self._lock:
                if self._final_src is fs and fs['rgb'] is rgb:
                    fs['kw'] = {**fs['kw'], **{k: kw[k] for k in se.PLANET_KEYS if k in kw}}
        part = None
        if box is not None:
            x0, y0, x1, y1 = box
            part = (x0, y0, np.ascontiguousarray(out[y0:y1, x0:x1]))
        return {'jpeg': preview_jpeg_from_uint8(out, max_dim=max_dim), 'hist': None, 'curve': None,
                'markers': None, 'kw': kw, 'effective': {}, 'lum': None, 'med': 0.0, 'sigma': 1.0,
                'curve_hist': extra['curve_hist'], 'part': part}

    # ── full-size view and linear sampling (1:1 zoom, the pixel inspector) ──

    def final_size(self) -> Optional[tuple]:
        """(width, height) of the remembered final image in pixels, or None."""
        with self._lock:
            fs = self._final_src
            if fs is None:
                return None
            h, w = fs['rgb'].shape[:2]
        return (int(w), int(h))

    def full_view(self, max_pixels: int = 60_000_000) -> dict:
        """The final image stretched with its current settings at full size, for zooming to 1:1.

        Returns ``{'rgb8': uint8 (h, w, 3), 'size': (width, height) of the real image,
        'key': what it was rendered from}``. Over ``max_pixels`` it is a point-sampled
        reduction (``size`` still says what the pixels stand for; the viewer scales it). The
        newest result is kept, so asking again for the same settings is free; a different
        stretch renders again (seconds on a big stack), so call it off the GUI thread.
        ``RuntimeError`` with no finished preview or when the stretch is unavailable."""
        import math

        from src import stretch_editor as se
        from src.io_fits import to_uint8
        with self._lock:
            fs = self._final_src
            if fs is None:
                raise RuntimeError('no finished preview to show at full size')
            rgb, starless = fs['rgb'], fs['starless']
            kw = se.kw_for_render(fs['kw'])
            cached = fs.get('_full')
        key = (id(rgb), tuple(sorted((k, repr(v)) for k, v in kw.items())), int(max_pixels))
        if cached is not None and cached['key'] == key:
            return cached
        h, w = rgb.shape[:2]
        src, sl = rgb, starless
        if h * w > max_pixels:
            step = math.ceil(math.sqrt(h * w / max_pixels))
            max_dim = max(h, w) // step
            src = se.subsample(rgb, max_dim)
            sl = se.subsample(starless, max_dim) if starless is not None else None
            if sl is not None and sl.shape != src.shape:
                sl = None
        img = self._render_full(fs, src, sl, kw, (src.shape[0] * src.shape[1]) / (h * w))
        out = {'key': key, 'rgb8': to_uint8(img), 'size': (int(w), int(h))}
        with self._lock:
            if self._final_src is fs and fs['rgb'] is rgb:
                fs['_full'] = out
        return out

    def sample_linear(self, x: int, y: int) -> Optional[dict]:
        """The linear-stack value at pixel (x, y) of the final image: ``{'rgb': (r, g, b),
        'sigma': levels above the sky in sky sigmas}``, or None outside the image / without one.
        Cheap (one pixel); the sky is measured once on a sample and kept."""
        from src import stretch_editor as se
        from src.io_fits import luminance
        with self._lock:
            fs = self._final_src
            if fs is None:
                return None
            rgb = fs['rgb']
            sky = fs.get('_sky')
        h, w = rgb.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return None
        if sky is None or sky[0] is not rgb:
            small = se.subsample(rgb, 800)
            med, sigma = se.sky_of(luminance(small))
            sky = (rgb, med, sigma)
            with self._lock:
                if self._final_src is fs and fs['rgb'] is rgb:
                    fs['_sky'] = sky
        px = rgb[y, x].astype(float)
        lum = float(luminance(px.reshape(1, 1, 3).astype('float32'))[0, 0])
        return {'rgb': (float(px[0]), float(px[1]), float(px[2])),
                'sigma': (lum - sky[1]) / (sky[2] if sky[2] > 0 else 1.0)}

    @_forwarded
    def summary(self, **fields: Any) -> None:
        if not self.active:
            return
        with self._lock:
            self._state['summary'] = fields
            self._state['done'] = True
            self._bump()

    @_forwarded
    def run_started(self) -> None:
        """Mark the start of a GUI-triggered pipeline run and clear state left
        over from a previous run. ``summary``/``done`` track per-*target*
        completion (set once per ``stack_target`` call, so they can fire
        several times in one hierarchical/mosaic run) -- ``run_status`` tracks
        the whole ``process_directory()`` call instead, which is what a
        long-lived desktop app session actually needs to know."""
        if not self.active:
            return
        with self._lock:
            self._state['log'] = []
            self._state['log_total'] = 0
            self._state['frames'] = []
            self._state['frame_report'] = []
            self._state['review'] = {'waiting': False, 'frames': []}
            self._state['summary'] = None
            self._state['done'] = False
            self._state['phase'] = 0
            self._state['phase_title'] = ''
            self._state['phases'] = {}
            self._state['progress'] = {'label': '', 'done': 0, 'total': 0}
            self._state['run_status'] = 'running'
            self._state['run_error'] = None
            # Drop every preview from the previous run: the single back-compat
            # slot, the retained milestone slots and the per-frame thumbnail
            # ring. Version counters are
            # bumped, not reset, so the GUI's poll loop sees the change and
            # redraws an empty viewer instead of showing last run's images.
            self._preview_caption = ''
            self._preview_version += 1
            self._last_preview_time = 0.0
            self._named.clear()
            self._latest_slug = ''
            self._named_version += 1
            self._frame_thumbs.clear()
            self._frame_thumb_seq = 0
            self._frame_thumbs_version += 1
            self._final_src = None
            self._pp_session = None
            self._detail = None
            self._detail_version += 1
            self._findings = None
            self._findings_version += 1
            self._animation = None
            self._animation_version += 1
            self._bump()

    @_forwarded
    def run_finished(self, status: str, error: Optional[str] = None) -> None:
        if not self.active:
            return
        with self._lock:
            now = time.time()
            last = self._state['phases'].get(self._state['phase'])
            if last is not None and last['elapsed'] is None:
                last['elapsed'] = now - last['started']      # the phase the run ended in
            self._state['run_status'] = status
            self._state['run_error'] = error
            self._bump()
        self._notify(status, error)

    def _notify(self, status: str, error: Optional[str]) -> None:
        """Best-effort native OS notification -- cosmetic, so a failure here
        must never affect run state. Useful because a long stacking run is
        exactly the kind of thing a user tabs away from."""
        try:
            from src.notify import notify_windows
            if status == 'ok':
                msg = 'Stacking run complete.'
            elif status == 'error':
                msg = f'Run failed: {error or "unknown error"}'
            else:
                return
            notify_windows('OriginStack', msg)
        except Exception:
            _log.debug("_notify: ignored error", exc_info=True)

    # ── snapshot for the GUI's poll loop ───────────────────────────────────

    def snapshot(self) -> Dict[str, Any]:
        """A plain-dict copy of everything the GUI needs to redraw itself --
        the in-process equivalent of what ``WebView``'s SSE endpoint used to
        JSON-serialize per client. No serialization needed here; the caller
        (tkinter, same process) can use the nested dicts/lists directly."""
        with self._lock:
            snap = _plain_copy(self._state)
            snap['version'] = self._version
            snap['app_version'] = self._app_version
            snap['preview_version'] = self._preview_version
            snap['preview_caption'] = self._preview_caption
            snap['latest_slug'] = self._latest_slug
            snap['named_version'] = self._named_version
            snap['named'] = [{'slug': k, 'caption': v['caption'], 'ver': v['ver']}
                             for k, v in self._named.items()]
            snap['frames_img_version'] = self._frame_thumbs_version
            snap['frames_img'] = [{'id': v['id'], 'name': v['name']}
                                  for v in self._frame_thumbs.values()]
            snap['postprocess'] = self._pp_session is not None
            snap['detail_version'] = self._detail_version
            snap['findings_version'] = self._findings_version
            snap['animation_version'] = self._animation_version
            snap['detail_caption'] = None if self._detail is None else self._detail['caption']
            fs = self._final_src
            snap['restretch'] = (None if fs is None else
                                 {'stretch': fs['kw']['stretch'], 'color': fs['kw']['color'],
                                  'path': fs['path']})
            return snap

    def named_jpeg(self, slug: str) -> Optional[bytes]:
        with self._lock:
            slot = self._named.get(slug)
            return slot['jpeg'] if slot else None

    def frame_jpeg(self, fid: int) -> Optional[bytes]:
        with self._lock:
            slot = self._frame_thumbs.get(fid)
            return slot['jpeg'] if slot else None

    def frame_jpeg_for(self, name: str) -> Optional[bytes]:
        """The newest kept thumbnail of the frame called ``name`` (its row in the frames
        table), or None when none was published or it has left the ring."""
        with self._lock:
            for slot in reversed(self._frame_thumbs.values()):
                if slot['name'] == name:
                    return slot['jpeg']
        return None


_ui_events: Optional[UIEvents] = None


def get_ui_events() -> UIEvents:
    global _ui_events
    if _ui_events is None:
        _ui_events = UIEvents()
    return _ui_events
