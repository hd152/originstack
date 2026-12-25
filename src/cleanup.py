"""Global temporary-file registry: auto-remove all registered paths on exit or interrupt."""
from __future__ import annotations

import atexit
import gc
import logging
import os
import shutil
import threading
from typing import Dict, List, Optional

try:
    import msvcrt
except ImportError:             # not Windows
    msvcrt = None  # type: ignore[assignment]
try:
    import fcntl
except ImportError:             # Windows
    fcntl = None  # type: ignore[assignment]

_log = logging.getLogger("originstack")

_lock: threading.Lock = threading.Lock()
_paths: List[str] = []


def register(path: str) -> None:
    """Register *path* for deletion when the process exits (including Ctrl+C)."""
    with _lock:
        if path not in _paths:
            _paths.append(path)


def deregister(path: str) -> None:
    """Remove *path* from the cleanup registry after a successful manual deletion."""
    with _lock:
        try:
            _paths.remove(path)
        except ValueError:
            pass


def _do_cleanup() -> None:
    """atexit handler: delete every registered path still on disk (closing any open
    frame store first: Windows cannot delete a file that is still memory-mapped)."""
    try:
        from src.frame_store import cleanup_all_stores
        cleanup_all_stores()
    except Exception:
        _log.debug("_do_cleanup: ignored error", exc_info=True)
    gc.collect()
    with _lock:
        remaining = list(_paths)
        _paths.clear()
    for p in remaining:
        try:
            if os.path.isfile(p):
                os.remove(p)
            elif os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
        except Exception:
            _log.debug("_do_cleanup: ignored error", exc_info=True)
        _drop_session_dir(os.path.dirname(p))
    _release_session_dirs()


atexit.register(_do_cleanup)


def cleanup_now() -> None:
    """Delete every registered path now and close any frame store still open.

    For the end of each run, success or not. The desktop app keeps one process
    for many runs, so the at-exit handler alone left a failed run's temp files
    (60 GB of aligned frames on an 850-light session) until the app was closed --
    and never, if it was killed. Paths that cannot be removed yet stay
    registered for the at-exit pass."""
    try:
        from src.frame_store import cleanup_all_stores
        cleanup_all_stores()
    except Exception:
        _log.debug("cleanup_now: ignored error", exc_info=True)
    gc.collect()
    with _lock:
        remaining = list(_paths)
    for p in remaining:
        try:
            if os.path.isfile(p):
                os.remove(p)
            elif os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            if not os.path.exists(p):
                deregister(p)
        except Exception:
            _log.debug("cleanup_now: ignored error", exc_info=True)
        _drop_session_dir(os.path.dirname(p))
    _release_session_dirs()


# Temp files only OriginStack writes (frame arrays, rejection masks). The temp folder
# may be any folder the user picked (--temp-dir), also one with their own images in it:
# a name a person could give a file must not be listed here.
_ORPHAN_PATTERNS = ('stack_aligned_*.dat', 'stack_rgb_*.dat', 'stack_lum_*.dat',
                    'stack_rgb_compressed_*.lz4', 'stack_lum_compressed_*.lz4',
                    'stream_rgb_*.dat', 'stack_rejmap_*.dat', 'wavelet_combine_*.dat',
                    'originstack_master_*.dat', 'originstack_video_*.osvid')

# A hierarchical run's per-session stacks and their sidecars are named after the user's
# session folders (M31_stack.fits), so they get a folder of their own and are swept there only.
_SESSION_ROOT = 'originstack_sessions'
_SESSION_PATTERNS = ('*_stack.fits', '*_stack.jpg', '*_stack_config.toml', '*_stack_coverage.fits')
_KEEP_MARK = 'KEEP.txt'
_LOCK_SUFFIX = '.lock'
_MAX_SESSION_DIRS = 50          # runs of one input at once; past it something else is wrong

# Session folders this process works in -> the open, locked ``<folder>.lock``
_session_locks: Dict[str, object] = {}


class _LockHeld(Exception):
    """Another process has the lock."""


def _open_lock(path: str) -> Optional[object]:
    """``path`` opened and locked for this process; the system lets go of the lock when the
    process ends, however it ends. ``_LockHeld`` when another process has it, None when files
    cannot be locked here (the browser, some network drives)."""
    if msvcrt is None and fcntl is None:
        return None
    try:
        fh = open(path, 'a+b')
    except PermissionError:         # Windows: being deleted by the run that just ended
        raise _LockHeld from None
    except OSError:
        return None
    try:
        if msvcrt is not None:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            # the run that held it may have deleted the file between our open and our lock
            if not os.path.exists(path) or not os.path.samestat(os.fstat(fh.fileno()), os.stat(path)):
                fh.close()
                return _open_lock(path)
        return fh
    except (PermissionError, BlockingIOError):
        fh.close()
        raise _LockHeld from None
    except OSError:
        _log.debug("_open_lock: no file locks at %s", path, exc_info=True)
        fh.close()
        return None


def _close_lock(fh, path: str) -> None:
    """Let go of a lock and delete its file. Elsewhere than on Windows the file goes first,
    while it is still ours; Windows deletes no open file, and none another run has opened."""
    try:
        if msvcrt is None:
            os.remove(path)
        fh.close()
        if msvcrt is not None:
            os.remove(path)
    except OSError:
        _log.debug("_close_lock: %s stays", path, exc_info=True)


def _release_session_dirs() -> None:
    """The run is over: another one may use its session folders."""
    with _lock:
        held = dict(_session_locks)
        _session_locks.clear()
    for folder, fh in held.items():
        _close_lock(fh, folder + _LOCK_SUFFIX)


def session_stack_dir(directory: str) -> str:
    """The folder for the per-session stacks of a hierarchical run over ``directory``, made
    if missing: ``<temp>/originstack_sessions/<hash of the path>``. The same input gives the
    same folder, so an interrupted run finds its checkpoints again -- except while another
    process is stacking that input: then ``<hash>_2``, ``<hash>_3``... (two runs in one folder
    deleted each other's stacks). Ours until ``cleanup_now`` or the end of the process."""
    import hashlib
    import tempfile
    key = os.path.normcase(os.path.abspath(directory)).encode('utf-8', 'surrogatepass')
    name = hashlib.sha1(key, usedforsecurity=False).hexdigest()[:12]
    base = os.path.join(tempfile.gettempdir(), _SESSION_ROOT, name)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    folder, n = base, 1
    with _lock:
        while folder not in _session_locks:
            try:
                fh = _open_lock(folder + _LOCK_SUFFIX)
            except _LockHeld:
                if n >= _MAX_SESSION_DIRS:      # no file can be opened there: go on as if unlocked
                    folder = base
                    break
                n += 1
                folder = f"{base}_{n}"
                continue
            if fh is not None:
                _session_locks[folder] = fh
            break
    os.makedirs(folder, exist_ok=True)
    try:
        os.remove(os.path.join(folder, _KEEP_MARK))     # a new run replaces what was kept
    except OSError:
        pass                                            # there was none
    return folder


def keep_session_stacks(stack_path: str) -> None:
    """Mark the folder of ``stack_path`` so ``sweep_orphans`` leaves it alone: the combine
    failed and the run told the user the per-session stacks are kept. No-op elsewhere."""
    folder = os.path.dirname(stack_path)
    if not _is_session_dir(folder):
        return
    try:
        with open(os.path.join(folder, _KEEP_MARK), 'w', encoding='utf-8') as fh:
            fh.write("OriginStack could not combine these session stacks and kept them for a "
                     "manual --merge. Delete this folder when you no longer need them.\n")
    except OSError:
        _log.debug("keep_session_stacks: could not mark %s", folder, exc_info=True)


def _is_session_dir(folder: str) -> bool:
    return os.path.basename(os.path.dirname(folder)) == _SESSION_ROOT


def _drop_session_dir(folder: str) -> None:
    """Remove a run's session folder once it is empty (a checkpoint kept for a resume
    leaves it in place)."""
    if _is_session_dir(folder):
        try:
            os.rmdir(folder)
        except OSError:
            pass            # not empty, or already gone


def _busy_session_dirs(root: str) -> set:
    """The session folders under ``root`` another process is stacking in, by their locks;
    the lock file of a run that was killed is deleted."""
    import glob
    busy = set()
    for path in glob.glob(os.path.join(glob.escape(root), '*' + _LOCK_SUFFIX)):
        folder = path[:-len(_LOCK_SUFFIX)]
        if folder in _session_locks:            # this process's own
            continue
        try:
            fh = _open_lock(path)
        except _LockHeld:
            busy.add(folder)
            continue
        if fh is not None:
            _close_lock(fh, path)
    return busy


def sweep_orphans(folders=None, min_age_hours=None):
    """Remove OriginStack temp files left by a run that crashed or was killed.

    Only names OriginStack itself creates, directly in ``folders``, and the per-session
    stacks in its own subfolder of them (``session_stack_dir``). Frame arrays (``.dat``) on Windows at
    any age: they stay memory-mapped while a run uses them, and Windows refuses
    to delete an open file, so a concurrent instance is safe. Everything else --
    and anything on other systems, where deleting an open file succeeds -- only
    once untouched for 6 hours: a hierarchical run's per-session stacks are
    closed while they wait for the combine. A session folder another process has locked is
    left alone at any age. Returns (files removed, bytes freed)."""
    import glob
    import tempfile
    import time
    if folders is None:
        folders = [tempfile.gettempdir()]
    now = time.time()
    n = freed = 0
    for folder in {os.path.abspath(f) for f in folders if f}:
        busy = _busy_session_dirs(os.path.join(folder, _SESSION_ROOT))
        sessions = [d for d in glob.glob(os.path.join(glob.escape(folder), _SESSION_ROOT, '*'))
                    if os.path.isdir(d) and d not in busy
                    and not os.path.exists(os.path.join(d, _KEEP_MARK))]
        places = [(folder, pat) for pat in _ORPHAN_PATTERNS]
        places += [(d, pat) for d in sessions for pat in _SESSION_PATTERNS]
        swept = set()
        for where, pat in places:
            if min_age_hours is not None:
                age_h = min_age_hours
            else:
                age_h = 0.0 if (os.name == 'nt' and pat.endswith('.dat')) else 6.0
            cutoff = now - age_h * 3600.0
            for p in glob.glob(os.path.join(glob.escape(where), pat)):
                try:
                    st = os.stat(p)
                    if st.st_mtime > cutoff or not os.path.isfile(p):
                        continue
                    os.remove(p)
                    n += 1
                    freed += st.st_size
                    swept.add(where)
                except OSError:
                    pass          # in use, or no permission: leave it
        for d in swept:
            _drop_session_dir(d)
    return n, freed
