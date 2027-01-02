"""OriginStack in a web browser: the Python side of originstack.site/stack-in-browser.html.

The page runs this code in Pyodide (CPython compiled to WebAssembly) inside a Web Worker
(``docs/browser/worker.js``). The worker mounts the folder the user picked, read-only and
read lazily from their disk, at ``SESSION_DIR``, then calls ``summarize`` to describe it
and ``run`` to stack it. Nothing is uploaded: the frames, the run and the results stay in
the tab.

A browser tab is not a desktop process, and three things differ:

* No threads and no child processes. ``install_shims`` makes thread and process pools run
  each job at once in the caller, starts a ``threading.Thread`` by running its target there
  and then, and supplies the two C modules ``multiprocessing`` imports and Pyodide lacks.
  ``-j 1`` keeps the pipeline on its sequential paths, so the pools mostly go unused.
* About 4 GB of memory at most (32-bit WebAssembly). The frame arrays do not live there:
  where files cannot be memory-mapped, ``frame_store`` keeps them as frame files, and the
  worker gives the run a scratch file on the tab's private disk (the Origin Private File
  System, ``Scratch``) to hold them, so they need neither the 4 GB nor the computer's RAM.
  What stays in WebAssembly memory still grows a little with the frame count:
  ``estimate_memory_mb`` says whether a session fits, and the page shows it before the run.
  Measured in Chromium on simulated Seestar sessions of 41 and 200 frames.
* No network from Python (no sockets): the run is ``--offline``, so no SIMBAD lookup and no
  Gaia colour calibration.

The run reports to the page through ``ui_events.UIEvents`` in forwarding mode, as the
desktop app's run process does (``run_process``): every phase, progress step, log line and
preview goes to ``post(kind, data)``, a JavaScript function the worker passes in, as plain
JSON-like values (JPEG previews as bytes).

Nothing here imports Pyodide's ``js`` module; the worker hands its callbacks in. The module
imports and its pure parts are tested on the desktop (``tests/test_browser_run.py``).
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
import types
from typing import Any, Callable, Dict, List, Optional

_log = logging.getLogger("originstack")

SESSION_DIR = '/session'
OUTPUT_DIR = '/output'

# What a tab can address (32-bit WebAssembly), and what the run may plan to use of it: the
# rest is Python, numpy, scipy and the engine itself (about 300 MB measured) plus headroom.
PLANNED_LIMIT_MB = 3600.0
# Peak WebAssembly memory of a browser run, with the frame arrays on the private disk: a fixed
# part, and so much per light-frame pixel. Measured in headless Chromium
# (``tools/browser_smoke.mjs``) on simulated 1920 x 1080 Seestar sessions: 895 MB for 41
# frames, 1885 MB for 200. See ``estimate_memory_mb``.
BASE_MB = 640.0
BYTES_PER_FRAME_PIXEL = 3.0

# Rows per band when the aligned stack is combined from its frame files
# (``stacking._combine_in_bands``): each band of every frame is decoded into memory at once.
BAND_BYTES = 160e6

# Bytes per light-frame pixel the frame arrays take on the scratch disk: Phase 1's RGB and
# luminance (float32) and the aligned stack (float16). 200 Seestar frames used 8.9 GB.
SCRATCH_BYTES_PER_FRAME_PIXEL = 22.0

# Target types the page offers (--target-type), beside Auto.
TARGET_TYPES = ('galaxy', 'emission_nebula', 'reflection_nebula', 'planetary_nebula',
                'globular_cluster', 'star_field', 'wide_field')

_SHIMS_INSTALLED = False


# ── the browser's missing pieces ────────────────────────────────────────────────────────


class InlineExecutor:
    """A thread or process pool that runs each job at once, in the caller, in order."""

    def __init__(self, *a, **k) -> None:
        self._shutdown = False

    def submit(self, fn, *args, **kwargs):
        import concurrent.futures as cf
        fut: cf.Future = cf.Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except BaseException as e:      # handed to the caller through the future, as a pool does
            fut.set_exception(e)
        return fut

    def map(self, fn, *iterables, timeout=None, chunksize=1):
        return [fn(*a) for a in zip(*iterables)]

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self._shutdown = True

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        self.shutdown()
        return False


def _inline_start(self) -> None:
    """``Thread.start`` without threads: run the target now, in the caller."""
    started = getattr(self, '_started', None)
    if started is not None:
        started.set()
    try:
        self.run()
    except Exception:
        _log.debug("browser: inline thread %s raised", getattr(self, 'name', '?'), exc_info=True)


def _missing_module(name: str, funcs=(), **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)

    def _unavailable(*a, **k):
        raise OSError(f'{name} is not available in a web browser')
    for f in funcs:
        setattr(mod, f, _unavailable)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def install_shims(force: bool = False) -> bool:
    """Make the pipeline's threads and pools run inline, and supply the C modules
    ``multiprocessing`` needs to import. Only in the browser (or with ``force``, for a
    test in its own process); True when it changed anything. Idempotent."""
    global _SHIMS_INSTALLED
    if _SHIMS_INSTALLED or not (force or sys.platform == 'emscripten'):
        return False
    import concurrent.futures as cf
    import concurrent.futures.process as cfp
    import concurrent.futures.thread as cft
    sys.modules.setdefault('_posixshmem', _missing_module('_posixshmem',
                                                          funcs=('shm_open', 'shm_unlink')))
    sys.modules.setdefault('_multiprocessing', _missing_module('_multiprocessing',
                                                               funcs=('sem_unlink', 'SemLock'),
                                                               flags={}))
    cf.ThreadPoolExecutor = cft.ThreadPoolExecutor = InlineExecutor   # type: ignore[misc]
    cf.ProcessPoolExecutor = cfp.ProcessPoolExecutor = InlineExecutor  # type: ignore[misc]
    threading.Thread.start = _inline_start                             # type: ignore[method-assign]
    threading.Thread.join = lambda self, timeout=None: None            # type: ignore[method-assign]
    threading.Thread.is_alive = lambda self: False                     # type: ignore[method-assign]
    _SHIMS_INSTALLED = True
    return True


# ── the frame arrays' scratch store ─────────────────────────────────────────────────────


class Scratch:
    """``frame_store.SCRATCH`` for a browser run: every frame array in one file on the tab's
    private disk, which the worker opens with a synchronous access handle and hands in as
    ``js`` (``read(offset, buffer)`` and ``write(offset, buffer)``, the buffer a flat uint8
    numpy array read into or written from in place). Arrays are laid out one after another
    and never freed: the worker deletes the file after the run."""

    ALIGN = 1 << 16

    def __init__(self, js) -> None:
        self._js = js
        self.used = 0

    def alloc(self, nbytes: int) -> int:
        offset = self.used
        self.used += -(-max(0, int(nbytes)) // self.ALIGN) * self.ALIGN
        return offset

    def read_into(self, offset: int, buf) -> None:
        self._js.read(int(offset), buf)

    def write(self, offset: int, buf) -> None:
        self._js.write(int(offset), buf)


# ── describing the chosen folder ────────────────────────────────────────────────────────


def estimate_memory_mb(n_lights: int, width: int, height: int) -> float:
    """Peak memory (MB) a browser run of ``n_lights`` frames of ``width`` x ``height``
    pixels is expected to need."""
    return BASE_MB + BYTES_PER_FRAME_PIXEL * max(0, n_lights) * max(0, width) * max(0, height) / 1e6


def max_frames(width: int, height: int, limit_mb: float = PLANNED_LIMIT_MB) -> int:
    """The most frames of this size a browser run is expected to fit."""
    px = max(1, width) * max(1, height)
    return max(0, int((limit_mb - BASE_MB) * 1e6 / (BYTES_PER_FRAME_PIXEL * px)))


def _header_value(hdr: dict, *keys: str) -> Optional[str]:
    for k in keys:
        v = hdr.get(k)
        if v not in (None, ''):
            s = str(v).strip()
            if s:
                return s
    return None


def _exposure(hdr: dict) -> Optional[float]:
    for k in ('EXPTIME', 'EXPOSURE'):
        try:
            v = float(hdr.get(k))
        except (TypeError, ValueError):
            continue
        if v > 0:
            return v
    return None


def _frame_size(hdr: dict) -> tuple:
    try:
        return int(hdr.get('NAXIS1') or 0), int(hdr.get('NAXIS2') or 0)
    except (TypeError, ValueError):
        return 0, 0


def _session_folders(directory: str) -> List[str]:
    """The folder itself, or, when it holds no frames, its subfolders (one level), as a
    run finds sessions in them."""
    from src.frame_discovery import discover_frames
    found = discover_frames(directory)
    if any(found.values()):
        return [directory]
    try:
        subs = sorted(os.path.join(directory, d) for d in os.listdir(directory)
                      if os.path.isdir(os.path.join(directory, d)))
    except OSError:
        return [directory]
    return subs or [directory]


def summarize(directory: str = SESSION_DIR) -> Dict[str, Any]:
    """What the page shows about the chosen folder before a run: frame counts by kind,
    camera, target, exposure, frame size and whether the session fits in a tab."""
    from src.camera_profile import without_serial
    from src.frame_discovery import discover_frames
    counts = {'light': 0, 'dark': 0, 'flat': 0, 'bias': 0}
    lights = []
    for d in _session_folders(directory):
        for kind, frames in discover_frames(d).items():
            counts[kind] = counts.get(kind, 0) + len(frames)
            if kind == 'light':
                lights.extend(frames)
    out: Dict[str, Any] = {'counts': counts, 'lights': len(lights), 'camera': None,
                           'target': None, 'exposure_s': None, 'total_exposure_s': None,
                           'width': 0, 'height': 0, 'memory_mb': None, 'fits': None,
                           'max_frames': None, 'scratch_mb': None, 'video': False}
    if not lights:
        return out
    hdr = lights[0].header or {}
    out['camera'] = without_serial(_header_value(hdr, 'INSTRUME', 'CAMERA', 'TELESCOP')) or None
    out['target'] = _header_value(hdr, 'OBJECT')
    exps = [e for e in (_exposure(f.header or {}) for f in lights) if e]
    if exps:
        out['exposure_s'] = round(sorted(exps)[len(exps) // 2], 3)
        out['total_exposure_s'] = round(sum(exps), 1)
    w, h = _frame_size(hdr)
    out['width'], out['height'] = w, h
    out['video'] = any('::' in f.path for f in lights)
    if w and h:
        mem = estimate_memory_mb(len(lights), w, h)
        out['memory_mb'] = round(mem)
        out['fits'] = mem <= PLANNED_LIMIT_MB
        out['max_frames'] = max_frames(w, h)
        out['scratch_mb'] = round(SCRATCH_BYTES_PER_FRAME_PIXEL * len(lights) * w * h / 1e6)
    return out


# ── the run ─────────────────────────────────────────────────────────────────────────────


def build_argv(options: Optional[dict], directory: str = SESSION_DIR,
               output_dir: str = OUTPUT_DIR) -> List[str]:
    """The command line a browser run uses, from the page's choices: ``target_type``
    (one of ``TARGET_TYPES`` or 'auto'), ``quick`` (the quick preset), ``share_card``,
    ``name`` (the output file's stem)."""
    o = dict(options or {})
    stem = _safe_stem(o.get('name') or 'stack')
    argv = ['-d', directory, '-o', f'{output_dir}/{stem}.fits', '--offline', '-j', '1']
    tt = o.get('target_type')
    if tt in TARGET_TYPES:
        argv += ['--target-type', tt]
    if o.get('quick'):
        argv += ['--preset', 'quick']
    if o.get('share_card'):
        argv.append('--share-card')
    return argv


def _safe_stem(name: str) -> str:
    keep = ''.join(c if (c.isalnum() or c in ' -_.') else '_' for c in str(name)).strip(' ._')
    return (keep or 'stack')[:80]


EVENTS = frozenset({'log', 'phase', 'progress', 'summary', 'run_started', 'run_finished',
                    '_apply_preview', '_apply_named', 'set_run_info'})


def make_sink(post: Callable[[str, Any], None]) -> Callable:
    """A ``UIEvents._sink`` that sends what the page draws to ``post(kind, data)``, as plain
    values, and drops the rest (frame tables, review, re-stretch state)."""
    def sink(op: str, a: tuple, kw: dict) -> None:
        if op not in EVENTS:
            return
        try:
            if op == 'log':
                post('log', str(a[0] if a else kw.get('text', '')))
            elif op == 'phase':
                num, title = (list(a) + [kw.get('num'), kw.get('title')])[:2]
                post('phase', {'num': int(num or 0), 'title': str(title or '')})
            elif op == 'progress':
                label, done, total = (list(a) + [None, 0, 0])[:3]
                post('progress', {'label': str(label or ''), 'done': int(done or 0),
                                  'total': int(total or 0)})
            elif op in ('_apply_preview', '_apply_named'):
                slug, caption, data = a[0], a[1], a[2]
                post('preview', {'slug': str(slug), 'caption': str(caption), 'jpeg': bytes(data)})
            elif op == 'summary':
                post('summary', {k: _plain(v) for k, v in kw.items()})
            elif op == 'set_run_info':
                post('run_info', {k: _plain(v) for k, v in kw.items()})
        except Exception:
            _log.debug("browser sink: %s not sent", op, exc_info=True)
    return sink


def _plain(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def output_files(output_dir: str = OUTPUT_DIR) -> List[Dict[str, Any]]:
    """The run's results the page offers for download: the linear FITS, the preview JPEG
    and the share card, in that order (any other file after them)."""
    try:
        names = sorted(os.listdir(output_dir))
    except OSError:
        return []

    def rank(n: str) -> tuple:
        low = n.lower()
        if low.endswith('_share.jpg'):
            return (2, n)
        if low.endswith(('.fits', '.fit')) and '_coverage' not in low:
            return (0, n)
        if low.endswith(('.jpg', '.jpeg')):
            return (1, n)
        return (3, n)
    out = []
    for n in sorted(names, key=rank):
        p = os.path.join(output_dir, n)
        if os.path.isfile(p):
            kind = {0: 'fits', 1: 'jpeg', 2: 'share'}.get(rank(n)[0], 'other')
            out.append({'name': n, 'path': p, 'kind': kind, 'size': os.path.getsize(p)})
    return out


def run(options: Optional[dict], post: Callable[[str, Any], None],
        directory: str = SESSION_DIR, output_dir: str = OUTPUT_DIR,
        scratch=None) -> Dict[str, Any]:
    """Stack the mounted folder. Sends events through ``post`` while it runs and returns
    ``{'status', 'error', 'files', 'seconds', 'scratch_mb'}``. ``scratch``: the worker's
    private-disk file (see ``Scratch``); without it the frame files are kept in memory."""
    install_shims()
    from src import frame_store, stacking
    from src.cli import apply_post_parse_setup, parse_args, process_directory
    from src.ui_events import get_ui_events

    os.makedirs(output_dir, exist_ok=True)
    stacking._BAND_BYTES = min(stacking._BAND_BYTES, BAND_BYTES)
    store = Scratch(scratch) if scratch is not None else None
    frame_store.SCRATCH = store
    ui = get_ui_events()
    ui._sink = make_sink(post)
    ui.attach()
    t0 = time.time()
    status, error = 'ok', None
    try:
        args = parse_args(build_argv(options, directory, output_dir))
        apply_post_parse_setup(args)
        ui.run_started()
        process_directory(args.directory, args.output, args)
    except (Exception, SystemExit) as e:
        status = 'error'
        error = str(e) or e.__class__.__name__
        _log.exception("browser run failed: %s", error)
    finally:
        try:
            from src.cleanup import cleanup_now
            cleanup_now()
        except Exception:
            _log.debug("browser run: cleanup failed", exc_info=True)
        ui.run_finished(status, error)
        ui.detach()
        ui._sink = None
        frame_store.SCRATCH = None
    files = output_files(output_dir)
    if status == 'ok' and not any(f['kind'] == 'fits' for f in files):
        status, error = 'error', 'The run ended without writing a stack.'
    return {'status': status, 'error': error, 'files': files,
            'seconds': round(time.time() - t0, 1),
            'scratch_mb': round(store.used / 1e6) if store is not None else None}


# ── the picture check-up (check-picture.html) ───────────────────────────────────────────


def check_picture(path: str, language: str = 'en', telescope: str = 'auto', kind: str = 'auto') -> Dict[str, Any]:
    """``src/checkup.py`` on one file, in ``language`` (the page's ``lang``), as plain values the
    page can draw: ``{'error': reason}``, or the findings with their pictures as data addresses, and
    ``page``, the same as one HTML file to save. Offline, so star colours are not compared."""
    from src import checkup, i18n
    from src import checkup_report as cr
    from src.i18n import T_, _, shown
    from src.utils import is_mono_rgb
    i18n.set_language(i18n.normalize(language) or 'en')
    name = os.path.basename(path)
    try:
        pic, notes = checkup.load_picture(path, kind, telescope, offline=True)
        results = checkup.run_checks(pic)
        if pic.linear is not None and not is_mono_rgb(pic.linear):
            next(r for r in results if r.key == 'colour').text = T_(
                'Only the desktop app compares them with the Gaia catalogue.')
    except (OSError, ValueError) as e:                # a damaged or unsuitable file: says which
        return {'error': checkup.reason(e)}
    figures = cr.draw_figures(results, pic)
    whole, crops = figures

    def drawn(fig, alt: str) -> Dict[str, str]:
        return {'src': cr._uri(fig[0]), 'caption': shown(fig[1]), 'alt': alt}
    problems = [r for r in results if r.status == 'problem']
    first, later = problems[:cr.TOP], problems[cr.TOP:]
    lists = [(_('Already good'), 'good', [shown(r.text) for r in results if r.status == 'good']),
             (_('Can wait'), 'later', [f'{shown(r.text)} {shown(r.fix)}' for r in later]),
             (_('Not checked'), 'dim', [f'{shown(r.name)}: {shown(r.text)}' for r in results
                                        if r.status == 'unknown']),
             (_('About this check'), 'dim', [shown(n) for n in notes])]
    return {
        'name': name,
        'picture': drawn(whole, _('The picture that was checked')) if whole else None,
        'heading': (_('Nothing stands out that needs fixing') if not first else
                    _('What to fix first') if len(first) > 1 else _('What to fix')),
        'findings': [{'text': shown(r.text), 'fix': _('Fix: {advice}', advice=shown(r.fix)),
                      'guess': _('Not certain: {reason}', reason=shown(r.guess)) if r.guess else '',
                      'pictures': [drawn(f, shown(r.name)) for f in crops.get(r.key, ())]} for r in first],
        'lists': [{'title': t, 'kind': k, 'items': rows} for t, k, rows in lists if rows],
        'page': cr.render_html(results, figures, name, notes),
        'page_name': os.path.splitext(name)[0] + '_checkup.html',
    }
