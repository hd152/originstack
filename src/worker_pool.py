"""Worker processes that die, and worker processes whose parent died.

A pool worker can end without an exception: the system kills it when memory runs out, or
native code crashes on one frame. ``ProcessPoolExecutor`` then fails every frame still to do
(``BrokenProcessPool``), so one bad frame used to end the run. The other way round, a worker
only waits on a queue, so when the run's process is killed its workers stay behind, each
holding its memory and the temp files."""
from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable, Iterator, Optional, Sequence, Tuple

from src.utils import safe_print

_log = logging.getLogger("originstack")

MAX_FATAL_TASKS = 3        # this many frames each ending a worker of their own: not the frames' fault
START_WAITS = (2.0, 5.0, 10.0)     # s between tries when not even an idle worker can start
OUT_OF_MEMORY = "{}: probably out of memory. Close other programs or use fewer workers (-j)"
DIED = "its worker process died (out of memory, or a crash in native code)"
_watching = False


def exit_with_parent() -> None:
    """In a pool worker (call it from the pool's initializer): end when the parent does."""
    global _watching
    import multiprocessing
    parent = multiprocessing.parent_process()
    if parent is None or _watching:
        return
    _watching = True

    def watch() -> None:
        parent.join()
        os._exit(1)
    threading.Thread(target=watch, name='exit-with-parent', daemon=True).start()


def _started() -> bool:
    return True


def pool_results(make_pool: Callable[[int], ProcessPoolExecutor], fn: Callable, tasks: Sequence,
                 workers: int, pool: Optional[ProcessPoolExecutor] = None,
                 ) -> Iterator[Tuple[int, Any, Optional[str]]]:
    """Run ``fn`` over ``tasks`` in ``pool`` (else ``make_pool(workers)``) and yield
    ``(index, result, None)`` as they finish.

    When a worker dies, the tasks without a result run again with half the workers, which is
    enough when memory was short. Down to one worker they run one at a time, so the task that
    ends its worker is known: it is yielded as ``(index, None, DIED)`` and the rest go on with
    all workers. A worker that dies before it has a task is no task's fault (other programs hold
    the memory): that is tried again after a pause.

    An exception ``fn`` raises is raised here at once, without running the tasks still waiting.
    Close the generator (``contextlib.closing``) when leaving it early."""
    left = dict(enumerate(tasks))
    now, fatal, alone, waits = max(1, workers), 0, False, list(START_WAITS)
    try:
        while left:
            if pool is None:
                pool = make_pool(now)
                if alone:
                    try:
                        pool.submit(_started).result()
                    except BrokenProcessPool:
                        pool.shutdown(wait=True, cancel_futures=True)
                        pool = None
                        if not waits:
                            raise RuntimeError(OUT_OF_MEMORY.format("no worker process can start"))
                        time.sleep(waits.pop(0))
                        continue
                    waits = list(START_WAITS)
            batch = list(left)[:1] if alone else list(left)
            futures, broken = {}, False
            try:
                for i in batch:
                    futures[pool.submit(fn, left[i])] = i
            except BrokenProcessPool:
                broken = True
            for future in as_completed(futures):
                try:
                    result = future.result()
                except BrokenProcessPool:
                    broken = True
                    continue
                i = futures[future]
                del left[i]
                yield i, result, None
            if not broken:
                continue
            pool.shutdown(wait=True, cancel_futures=True)       # its other workers write to the
            pool = None                                         # same frame slots: gone first
            if alone:
                i = batch[0]
                if i in left:
                    fatal += 1
                    if fatal >= MAX_FATAL_TASKS:
                        raise RuntimeError(OUT_OF_MEMORY.format(
                            f"worker processes keep dying ({fatal} frames each ended theirs)"))
                    del left[i]
                    yield i, None, DIED
                now, alone = max(1, workers), False
            elif left:
                now, alone = max(1, now // 2), now == 1
                safe_print(f"  WARNING: a worker process died (out of memory, or a crash in native "
                           f"code); {len(left)} frame(s) left, going on with {now} worker(s)"
                           f"{', one frame at a time' if alone else ''}")
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)       # waits for frames in progress only
