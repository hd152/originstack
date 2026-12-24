"""The desktop app's runs in a process of their own.

A run used to be a thread of the window's process, so anything that ended the process
-- running out of memory, a crash in native code -- closed the window and lost the log.
Now ``RunManager`` (``desktop_control``) starts ``child_main`` in a spawned process.
There the usual ``RunManager._run`` runs with ``UIEvents`` in forwarding mode (its
``_sink``): every change it would make to the window's state is sent over a pipe and
applied by the window's ``UIEvents``, so the window code reads the same state as before.

After the run the process stays: it holds the finished Phase 4 session
(``remember_postprocess``: the linear stack and the per-step snapshots), and the window
asks it for the step re-runs by name (``CALLS``). The final image itself is copied to the
window, so the stretch editor and re-stretching do not cross the pipe. A new run or the
window closing ends the process.

Messages, child -> window: ``('ev', op, args, kwargs)`` a ``UIEvents`` change;
``('done', status, error, last_output)`` the run ended; ``('reply', id, ok, value)``.
Window -> child: ``('cancel',)``, ``('review', names)``, ``('call', id, name, args)``,
``('shutdown',)``. The pipe closing (the window's process ended) ends the child.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable, Dict, List, Optional

from src.i18n import current_language, set_language

_log = logging.getLogger("originstack")

# What the window may apply (UIEvents methods) and ask for (on the child's UIEvents).
EVENTS = frozenset({
    'log', 'set_run_info', 'phase', 'progress', 'frame_metrics', 'clear_frames', 'review_request',
    'review_done', 'frame_report', 'set_field_markers', 'set_animation', 'summary',
    'run_started', 'run_finished', '_apply_preview', '_apply_named', '_apply_detail',
    '_apply_frame_thumb', '_apply_final_src', '_apply_pp_remote'})
CALLS = frozenset({'postprocess_steps', '_rerun_compute', '_compare_compute'})
_REMOTE_ERRORS = {'RuntimeError': RuntimeError, 'ValueError': ValueError}


def child_main(conn, argv: List[str], review_frames: bool, language: str = 'en') -> None:
    """The run's process: one run, then serve the window's Phase 4 calls until told to stop."""
    from src.desktop_control import RunManager
    from src.ui_events import get_ui_events

    set_language(language)              # for what the run writes for the user to read (the check-up)
    send_lock = threading.Lock()

    def send(msg) -> None:
        with send_lock:
            conn.send(msg)

    ui = get_ui_events()
    ui._sink = lambda op, a, kw: send(('ev', op, a, kw))
    ui.attach()
    rm = RunManager()
    rm.review_frames = review_frames
    rm.status = 'running'
    stop = threading.Event()

    def call(cid, name, a) -> None:
        try:
            if name not in CALLS:
                raise RuntimeError(f'not a run-process call: {name}')
            send(('reply', cid, True, getattr(ui, name)(*a)))
        except BaseException as e:   # sent back and raised in the window
            try:
                send(('reply', cid, False, (type(e).__name__, str(e))))
            except Exception:
                _log.debug("run process: reply failed", exc_info=True)

    def listen() -> None:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                os._exit(1)        # the window's process is gone: nothing to report to
            kind = msg[0]
            if kind == 'cancel':
                rm.cancel()
            elif kind == 'review':
                rm.review_continue(msg[1])
            elif kind == 'call':
                threading.Thread(target=call, args=msg[1:], daemon=True).start()
            elif kind == 'shutdown':
                stop.set()
                return

    threading.Thread(target=listen, name='run-process-listen', daemon=True).start()
    rm._run(argv)
    send(('done', rm.status, rm.last_error, rm.last_output))
    stop.wait()


class RunProcess:
    """The window's side of one run's process: start it, apply what it sends, call it."""

    def __init__(self, argv: List[str], review_frames: bool,
                 on_done: Callable[[str, Optional[str], Optional[str]], None]) -> None:
        import multiprocessing
        ctx = multiprocessing.get_context('spawn')
        self._conn, child_conn = ctx.Pipe(duplex=True)
        self._on_done = on_done
        self._done = False
        self._send_lock = threading.Lock()
        self._calls: Dict[int, list] = {}
        self._calls_lock = threading.Lock()
        self._next_id = 0
        # Not a daemon: the run starts Phase 1 worker processes of its own.
        self.proc = ctx.Process(target=child_main, args=(child_conn, list(argv), bool(review_frames),
                                                          current_language()),
                                name='originstack-run')
        self.proc.start()
        child_conn.close()
        # Ends with the run (``RunManager.thread``); the rest of the messages (replies to
        # Phase 4 calls) are read by a second thread it starts.
        self.thread = threading.Thread(target=self._read, args=(True,), name='desktop-run', daemon=True)
        self.thread.start()

    def _send(self, msg) -> bool:
        try:
            with self._send_lock:
                self._conn.send(msg)
            return True
        except (OSError, EOFError, ValueError):
            return False

    def cancel(self) -> None:
        self._send(('cancel',))

    def review_continue(self, names) -> None:
        self._send(('review', [str(n) for n in names]))

    def call(self, name: str, a=()) -> Any:
        """Run ``name`` on the run process's ``UIEvents`` and return its result."""
        with self._calls_lock:
            self._next_id += 1
            cid = self._next_id
            slot = [threading.Event(), None]
            self._calls[cid] = slot
        if not self._send(('call', cid, name, tuple(a))):
            raise RuntimeError("the run's process has ended; start a new run")
        slot[0].wait()
        ok, value = slot[1]
        if ok:
            return value
        kind, text = value
        if kind == 'RunCancelled':
            from src.models import RunCancelled
            raise RunCancelled(text)
        raise _REMOTE_ERRORS.get(kind, RuntimeError)(text if kind in _REMOTE_ERRORS else f'{kind}: {text}')

    def _read(self, until_done: bool) -> None:
        from src.ui_events import get_ui_events
        ui = get_ui_events()
        while True:
            try:
                # Not a bare recv(): the run's own worker processes may hold the pipe's
                # other end open after the run process died, so also watch the process.
                if not self._conn.poll(0.5):
                    if self.proc.is_alive():
                        continue
                    if not self._conn.poll(0):
                        break
                msg = self._conn.recv()
            except (EOFError, OSError):
                break
            kind = msg[0]
            if kind == 'ev':
                _, op, a, kw = msg
                if op in EVENTS:
                    try:
                        getattr(ui, op)(*a, **kw)
                    except Exception:
                        _log.debug("run process: applying %s failed", op, exc_info=True)
            elif kind == 'reply':
                with self._calls_lock:
                    slot = self._calls.pop(msg[1], None)
                if slot is not None:
                    slot[1] = (msg[2], msg[3])
                    slot[0].set()
            elif kind == 'done':
                self._done = True
                self._on_done(msg[1], msg[2], msg[3])
                if until_done:
                    threading.Thread(target=self._read, args=(False,), name='run-process-read',
                                     daemon=True).start()
                    return
        self._ended(ui)

    def _ended(self, ui) -> None:
        """The pipe closed: fail waiting calls; a run that had not finished crashed."""
        with self._calls_lock:
            waiting, self._calls = list(self._calls.values()), {}
        for slot in waiting:
            slot[1] = (False, ('RuntimeError', "the run's process has ended; start a new run"))
            slot[0].set()
        if ui._remote is self.call:
            ui._remote = None
        if self._done:
            return
        self._done = True
        self.proc.join(timeout=5)
        self._kill_workers()
        code = self.proc.exitcode
        error = (f"the run's process stopped unexpectedly (exit code {code}). This usually means "
                 "it ran out of memory or a native library crashed; the log above shows how far "
                 "it got.")
        try:
            ui.log(f"  ERROR: {error}")
            ui.run_finished('error', error)
        except Exception:
            _log.debug("run process: reporting the crash failed", exc_info=True)
        self._on_done('error', error, None)

    def _kill_workers(self) -> None:
        """Phase 1 workers of a run process that died are orphans holding RAM and temp files."""
        try:
            import psutil
            for p in psutil.process_iter(['pid', 'ppid']):
                if p.info['ppid'] == self.proc.pid:
                    p.kill()
        except Exception:
            _log.debug("run process: killing workers failed", exc_info=True)

    def shutdown(self, wait_s: float = 3.0) -> None:
        """Stop the process (after its run: it is only serving Phase 4 calls)."""
        self._send(('shutdown',))
        self.proc.join(timeout=wait_s)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=wait_s)
        try:
            self._conn.close()
        except OSError:
            pass
