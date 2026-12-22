"""A dying worker process costs at most its frame, and no worker outlives its parent.

The workers are real spawned processes, so what they run is at module level here."""
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from src.utils import mp_context
from src.worker_pool import DIED, exit_with_parent, pool_results

ROOT = str(Path(__file__).resolve().parents[1])


def _task(t):
    kind, i, folder = t
    with open(os.path.join(folder, f'ran_{i}'), 'a') as fh:
        fh.write('x')
    if kind == 'fatal':
        os._exit(3)
    if kind == 'once' and len(open(os.path.join(folder, f'ran_{i}')).read()) == 1:
        os._exit(3)
    if kind == 'error':
        raise ValueError(f'task {i}')
    if kind == 'slow':
        time.sleep(0.3)
    return i * i


def _pool(k):
    return ProcessPoolExecutor(max_workers=k, mp_context=mp_context(), initializer=exit_with_parent)


def _run(tmp_path, kinds, workers=2):
    tasks = [(k, i, str(tmp_path)) for i, k in enumerate(kinds)]
    with closing(pool_results(_pool, _task, tasks, workers)) as results:
        return sorted(results, key=lambda r: r[0])


def test_no_worker_dies(tmp_path):
    assert _run(tmp_path, ['ok'] * 6) == [(i, i * i, None) for i in range(6)]


def test_a_worker_that_dies_once_costs_nothing(tmp_path, capsys):
    """Out of memory beside the others: there is room with fewer workers."""
    assert _run(tmp_path, ['ok', 'once'] + ['ok'] * 4) == [(i, i * i, None) for i in range(6)]
    assert 'a worker process died' in capsys.readouterr().out


def test_a_task_that_always_ends_its_worker_is_named(tmp_path):
    got = _run(tmp_path, ['ok', 'ok', 'fatal', 'ok', 'ok', 'ok'])
    assert got == [(i, None if i == 2 else i * i, DIED if i == 2 else None) for i in range(6)]


def test_workers_that_keep_dying_end_the_run(tmp_path):
    with pytest.raises(RuntimeError, match='out of memory'):
        _run(tmp_path, ['fatal'] * 5, workers=1)


def test_an_exception_drops_the_tasks_still_waiting(tmp_path):
    with pytest.raises(ValueError, match='task 0'):
        _run(tmp_path, ['error'] + ['slow'] * 30)
    assert len(list(tmp_path.glob('ran_*'))) < 15


_PARENT = '''
import os, sys, time
sys.path.insert(0, {root!r})
from tests.test_worker_pool import _pool, _pid
if __name__ == '__main__':
    ex = _pool(2)
    print(*sorted(set(ex.map(_pid, range(8)))), flush=True)
    os._exit(1)
'''


def _pid(_):
    time.sleep(0.2)
    return os.getpid()


def test_workers_end_with_their_parent(tmp_path):
    psutil = pytest.importorskip('psutil')
    script = tmp_path / 'parent.py'
    script.write_text(_PARENT.format(root=ROOT))
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    # readline, not communicate(): the workers inherit stdout, and orphans would keep it open
    pids = [int(p) for p in parent.stdout.readline().split()]
    parent.wait(timeout=60)
    assert pids
    try:
        end = time.time() + 15
        while time.time() < end and any(psutil.pid_exists(p) for p in pids):
            time.sleep(0.1)
        assert [p for p in pids if psutil.pid_exists(p)] == []
    finally:
        for p in pids:
            if psutil.pid_exists(p):
                psutil.Process(p).kill()
        parent.stdout.close()


def test_every_pool_initializer_ends_with_the_parent(monkeypatch):
    from src import frame_processor, planetary, worker_pool
    called = []
    for var in ('RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        monkeypatch.setenv(var, os.environ.get(var, '1'))        # put back what they set
    monkeypatch.setattr(worker_pool, 'exit_with_parent', lambda: called.append('planetary'))
    monkeypatch.setattr(frame_processor, 'exit_with_parent', lambda: called.append('frames'))
    planetary._one_thread_per_worker()
    frame_processor._pin_worker_to_single_thread()
    assert called == ['planetary', 'frames']


def _dies_starting(folder, times):
    """Pool initializer: the first ``times`` workers die before they get a task."""
    n = len(os.listdir(folder))
    if n < times:
        with open(os.path.join(folder, str(n)), 'x'):
            os._exit(3)


@pytest.mark.parametrize('times', [3, 99])
def test_a_worker_that_cannot_start_is_no_frames_fault(tmp_path, monkeypatch, times):
    """Seen with another program holding the memory: good frames were rejected for it."""
    from src import worker_pool
    monkeypatch.setattr(worker_pool, 'START_WAITS', (0.0, 0.0))
    starts = tmp_path / 'starts'
    starts.mkdir()

    def make(k):
        return ProcessPoolExecutor(max_workers=k, mp_context=mp_context(), initializer=_dies_starting,
                                   initargs=(str(starts), times))
    tasks = [('ok', i, str(tmp_path)) for i in range(3)]
    with closing(pool_results(make, _task, tasks, 1)) as results:
        if times == 99:
            with pytest.raises(RuntimeError, match='no worker process can start'):
                list(results)
        else:
            assert sorted(results) == [(i, i * i, None) for i in range(3)]


class _Flushable(np.ndarray):
    def flush(self):
        pass


def test_a_reload_never_tries_a_fatal_frame_in_this_process(monkeypatch):
    """Frames that fail to reload get a second try in the main process; one that crashed its
    worker would crash the run there."""
    from src import frame_processor as fp
    from src.models import FrameInfo
    from tests.test_e2e import _make_minimal_args
    tried = []
    monkeypatch.setattr(fp, 'pool_results', lambda *a, **k: (r for r in [
        (0, (0, {}, None, {}), None), (1, None, DIED), (2, (2, None, 'read error', None), None),
        (3, (3, {}, None, {}), None)]))
    monkeypatch.setattr(fp, '_process_single_frame', lambda path, *a, **k: tried.append(path) or {
        'rgb': np.ones((8, 8, 3), np.float32), 'lum': np.ones((8, 8), np.float32)})
    final = [FrameInfo(f'l{i}.fits', 'light', {}) for i in range(4)]
    rgb = np.zeros((4, 8, 8, 3), np.float32).view(_Flushable)
    lum = np.zeros((4, 8, 8), np.float32).view(_Flushable)
    masters = {'dark': None, 'flat': None, 'bias': None}
    failed = fp.reload_accepted_frames(final, [0, 1, 2, 3], masters, _make_minimal_args(parallel=2),
                                       rgb, lum, [None] * 4, 'rgb', 'lum', rgb.shape, lum.shape)
    assert failed == {1: DIED}
    assert tried == ['l2.fits'] and rgb[2].all()
