"""OriginStack in the Android app: the Python side of ``android/``.

The app's engine service (``EngineService.kt``) runs in a process of its own and calls this
module through Chaquopy (CPython inside the app). The window's process only copies the chosen
frames into the app's storage and polls: every call here takes and returns plain strings (JSON)
and pictures go through files, so nothing large crosses between the two processes.

What a phone lacks, against a desktop:

* Worker processes (no POSIX semaphores or shared memory): ``install_shims`` lets
  ``multiprocessing`` import, and ``utils.processes_available`` keeps Phase 1 on its threads.
* Memory. The system ends an app that takes too much, so ``worker_count`` plans from what is
  available, and the frame arrays stay in memory-mapped files (``--frame-store disk``), whose
  pages the system can take back.

``tests/test_android_run.py`` runs all of it on the desktop.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

_log = logging.getLogger("originstack")

MAX_WORKERS = 4
# Of the memory available at the start, what Phase 1's workers may plan to use together.
WORKER_MEMORY_SHARE = 0.4
# Rows per band when the aligned stack is combined from disk (``stacking._combine_in_bands``).
BAND_BYTES = 256e6
LOG_TAIL = 200
OUTPUT_KINDS = (('_share.jpg', 'share'), ('.jpg', 'jpeg'), ('.fits', 'fits'))

_cancel = threading.Event()
_work_dir = ''
_seen_preview = -1
# The window and the service's notification poll from threads of their own.
_view_lock = threading.RLock()


def install_shims() -> None:
    """Let ``multiprocessing`` import where its C modules are missing. Before any ``src``
    module that binds the pool classes."""
    import importlib

    from src.browser_run import _missing_module
    for name, funcs, attrs in (('_posixshmem', ('shm_open', 'shm_unlink'), {}),
                               ('_multiprocessing', ('sem_unlink', 'SemLock'), {'flags': {}})):
        if os.name == 'nt' or name in sys.modules:
            continue
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = _missing_module(name, funcs=funcs, **attrs)


def setup(work_dir: str, data_dir: str) -> str:
    """Call once, first. ``work_dir``: temporary files and preview pictures; ``data_dir``:
    caches kept between runs (Gaia, learned vignette). Returns the engine's description."""
    global _work_dir
    _work_dir = work_dir
    for sub in ('tmp', 'view'):
        os.makedirs(os.path.join(work_dir, sub), exist_ok=True)
    for var in ('XDG_CACHE_HOME', 'XDG_DATA_HOME', 'XDG_CONFIG_HOME', 'XDG_STATE_HOME'):
        os.environ[var] = data_dir
    import tempfile
    tempfile.tempdir = os.environ['TMPDIR'] = os.path.join(work_dir, 'tmp')
    install_shims()
    from src.ui_events import get_ui_events
    from src.utils import native_status, read_version
    get_ui_events().attach()
    return json.dumps({'version': read_version(), 'native': str(native_status()),
                       'python': sys.version.split()[0], 'cores': os.cpu_count()})


def worker_count(width: int, height: int, available_mb: Optional[float] = None,
                 cores: Optional[int] = None) -> int:
    """Phase 1 threads: half the cores (a phone's other half are slow ones), at most
    ``MAX_WORKERS``, and no more than the memory available now has room for."""
    cores = cores or os.cpu_count() or 4
    if available_mb is None:
        from src.frame_store import _available_mb
        available_mb = _available_mb()[0]
    n = min(MAX_WORKERS, max(1, cores // 2))
    if available_mb and width and height:
        # raw frame and calibration intermediates (4 float32 planes), RGB, quality maps
        per_worker = max(1, width) * max(1, height) * 40 / 1e6 + 30
        n = min(n, int(available_mb * WORKER_MEMORY_SHARE / per_worker))
    return max(1, n)


def summarize(directory: str) -> str:
    """The folder card: frame counts, camera, target, exposure, and the temporary disk space
    a run needs (``browser_run.summarize`` without its browser-tab limits)."""
    from src import browser_run
    s = browser_run.summarize(directory)
    out = {k: s[k] for k in ('counts', 'lights', 'camera', 'target', 'exposure_s',
                             'total_exposure_s', 'width', 'height', 'scratch_mb')}
    return json.dumps(out)


def build_argv(options: Dict[str, Any], directory: str, output: str, workers: int) -> List[str]:
    from src.browser_run import TARGET_TYPES
    argv = ['-d', directory, '-o', output, '-j', str(workers), '--frame-store', 'disk',
            '--no-origin-compare']
    if options.get('target_type') in TARGET_TYPES:
        argv += ['--target-type', options['target_type']]
    if options.get('cal_dir'):
        argv += ['--cal-dir', options['cal_dir']]
    if options.get('quick'):
        argv += ['--preset', 'quick']
    if options.get('offline'):
        argv.append('--offline')
    return argv


def run(options_json: str, directory: str, output_dir: str) -> str:
    """Stack ``directory``; the calling thread is busy until the end. Returns
    ``{'status': 'ok' | 'cancelled' | 'error', 'error', 'files', 'seconds'}``."""
    from src import stacking
    from src.browser_run import _safe_stem, summarize
    from src.cli import apply_post_parse_setup, parse_args, process_directory
    from src.models import RunCancelled
    from src.ui_events import get_ui_events

    _cancel.clear()
    options = json.loads(options_json or '{}')
    os.makedirs(output_dir, exist_ok=True)
    stacking._BAND_BYTES = min(stacking._BAND_BYTES, BAND_BYTES)
    ui = get_ui_events()
    ui.run_started()
    t0 = time.time()
    status, error = 'ok', None
    try:
        s = summarize(directory)
        output = os.path.join(output_dir, _safe_stem(options.get('name') or 'stack') + '.fits')
        args = parse_args(build_argv(options, directory, output,
                                     worker_count(s['width'], s['height'])))
        args._cancel_event = _cancel
        apply_post_parse_setup(args)
        process_directory(args.directory, args.output, args)
    except RunCancelled:
        status = 'cancelled'
    except (Exception, SystemExit) as e:
        status = 'error'
        error = str(e) or e.__class__.__name__
        _log.exception("run failed: %s", error)
    finally:
        try:
            from src.cleanup import cleanup_now
            cleanup_now()
        except Exception:
            _log.debug("android run: cleanup failed", exc_info=True)
    files = output_files(output_dir)
    if status == 'ok' and not any(f['kind'] == 'fits' for f in files):
        status, error = 'error', 'The run ended without writing a stack.'
    ui.run_finished(status, error)
    return json.dumps({'status': status, 'error': error, 'files': files,
                       'seconds': round(time.time() - t0, 1)})


def cancel() -> None:
    _cancel.set()


def output_files(output_dir: str) -> List[Dict[str, Any]]:
    """The run's pictures and its linear stack, by kind."""
    out = []
    for name in sorted(os.listdir(output_dir)) if os.path.isdir(output_dir) else []:
        path = os.path.join(output_dir, name)
        low = name.lower()
        kind = next((k for end, k in OUTPUT_KINDS if low.endswith(end)), None)
        if kind == 'fits' and '_coverage' in low:
            kind = None
        if kind and os.path.isfile(path):
            out.append({'name': name, 'path': path, 'kind': kind, 'size': os.path.getsize(path)})
    return out


# ── what the window polls ───────────────────────────────────────────────────────────────


def _write_view(name: str, data: bytes) -> str:
    """Put a picture where the window reads it, whole or not at all."""
    path = os.path.join(_work_dir, 'view', name)
    with _view_lock:
        with open(path + '.part', 'wb') as f:
            f.write(data)
        os.replace(path + '.part', path)
    return path


def snapshot() -> str:
    """The run's state: phase, progress, the log's tail, and the newest preview as a file."""
    global _seen_preview
    from src.ui_events import get_ui_events
    ui = get_ui_events()
    s = ui.snapshot()
    view = os.path.join(_work_dir, 'view', 'preview.jpg')
    with _view_lock:
        if s['named_version'] != _seen_preview:
            data = ui.named_jpeg(s['latest_slug']) if s['latest_slug'] else None
            if data:
                _write_view('preview.jpg', data)
            elif os.path.exists(view):
                os.remove(view)
            _seen_preview = s['named_version']
    progress = s['progress']
    return json.dumps({
        'status': s['run_status'], 'error': s['run_error'],
        'phase': s['phase'], 'phase_title': s['phase_title'],
        'label': progress.get('label') or '', 'done': progress.get('done') or 0,
        'total': progress.get('total') or 0, 'eta': progress.get('eta'),
        'log': s['log'][-LOG_TAIL:], 'cancelling': _cancel.is_set(),
        'preview': view if os.path.exists(view) else None,
        'preview_version': s['named_version'],
        'preview_caption': next((n['caption'] for n in s['named']
                                 if n['slug'] == s['latest_slug']), ''),
        'editable': s['restretch'] is not None})


# ── the finished picture ────────────────────────────────────────────────────────────────

_PARAMS = ('ghs_b', 'ghs_sp', 'ghs_hp', 'black_sigma', 'white_pct')


def stretch_state() -> str:
    """The finished picture's stretch settings, or ``null`` when there is none to adjust."""
    from src.ui_events import get_ui_events
    s = get_ui_events().stretch_state()
    if s is not None and s.get('stretch') == 'planet':       # its sliders are for the deep sky
        s = None
    return json.dumps(None if s is None else {k: s[k] for k in _PARAMS if k in s})


def reset_stretch() -> str:
    from src.ui_events import get_ui_events
    get_ui_events().reset_stretch()
    return stretch_state()


def _params(params_json: str) -> Dict[str, float]:
    given = json.loads(params_json or '{}')
    return {k: float(given[k]) for k in _PARAMS if given.get(k) is not None}


def live_stretch(params_json: str, max_dim: int = 1200) -> str:
    """A quick render with the sliders' settings; the path of its JPEG."""
    from src.ui_events import get_ui_events
    r = get_ui_events().live_stretch(_params(params_json) or None, max_dim=int(max_dim))
    return _write_view('live.jpg', r['jpeg'])


def save_stretch(params_json: str) -> None:
    """Render the full-size picture with these settings over the run's JPEG."""
    from src.ui_events import get_ui_events
    ui = get_ui_events()
    now = ui.stretch_state()
    if now is None:
        raise RuntimeError('no finished picture to adjust')
    ui.restretch(now['stretch'], now['color'], _params(params_json) or None)


def share_card() -> str:
    """Write the picture with its caption strip; the card's path."""
    from src.ui_events import get_ui_events
    path = get_ui_events().set_share(True)
    if path is None:
        raise RuntimeError('no share card was written')
    return path
