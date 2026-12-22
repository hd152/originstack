"""Steps that run their independent parts in threads give what running them one by one gives."""
import threading
import time
from contextlib import closing

import numpy as np
import pytest

from src import io_fits
from src import local_solve as ls
from src import nn_denoise as nn
from tests.test_local_solve import _cd, _render, _write_index


def test_results_come_in_order_and_only_a_few_calls_ahead(monkeypatch):
    monkeypatch.setattr(ls, 'TRIAL_THREADS', 3)
    read = []

    def items():
        for i in range(100):
            read.append(i)
            yield i

    def slow_first(i):
        time.sleep(0.02 if i % 3 == 0 else 0.0)
        return i * i
    with closing(ls._map_in_order(slow_first, items())) as results:
        assert [next(results) for _ in range(20)] == [i * i for i in range(20)]
    assert len(read) <= 20 + 2 * 3
    assert list(ls._map_in_order(slow_first, range(30))) == [i * i for i in range(30)]
    assert list(ls._map_in_order(slow_first, [])) == []


def test_a_solve_at_the_hint_starts_no_threads(monkeypatch):
    seen = []
    with closing(ls._map_in_order(lambda i: seen.append(threading.current_thread().name) or i,
                                  range(9))) as results:
        assert [next(results), next(results)] == [0, 1]
    assert set(seen) == {threading.current_thread().name}


@pytest.mark.parametrize('off, scale_off, rot', [(0.0, 1.0, 20.0), (0.35, 1.04, 37.0), (0.5, 0.96, -120.0)])
def test_the_solver_finds_the_same_solution(tmp_path, monkeypatch, off, scale_off, rot):
    ra0, dec0 = 198.95, 42.03
    _write_index(tmp_path, ra0, dec0, 3.0)
    cat, _ = ls.cone_catalog(ra0, dec0, 1.2, fetch=False, root=str(tmp_path))
    img = _render(cat, (ra0, dec0), _cd(1.48, rot, 1), (900, 1300))
    hint = ls.SolveHint(ra0, dec0 - off, search_radius=0.6, scale=1.48 * scale_off, scale_tol=0.05)
    got = ls.solve_local(img, hint, fetch=False, root=str(tmp_path))
    monkeypatch.setattr(ls, 'TRIALS_BEFORE_THREADS', 10**9)
    want = ls.solve_local(img, hint, fetch=False, root=str(tmp_path))
    assert want is not None
    assert (got.crval, got.crpix, got.n_match, got.rms_px) == (want.crval, want.crpix, want.n_match, want.rms_px)
    assert np.array_equal(got.cd, want.cd)


def test_a_field_that_does_not_match_ends_without_a_solution(tmp_path):
    ra0, dec0 = 198.95, 42.03
    _write_index(tmp_path, ra0, dec0, 3.0)
    _write_index(tmp_path, 30.0, 10.0, 3.0, seed=7)
    cat, _ = ls.cone_catalog(30.0, 10.0, 1.2, fetch=False, root=str(tmp_path))
    img = _render(cat, (30.0, 10.0), _cd(1.48, 5.0, 1), (900, 1300))
    hint = ls.SolveHint(ra0, dec0, search_radius=0.3, scale=1.48, scale_tol=0.02)
    assert ls.solve_local(img, hint, fetch=False, root=str(tmp_path)) is None
    t = time.time()                                          # no budget: no trial at all
    assert ls.solve_local(img, hint, fetch=False, root=str(tmp_path), time_budget_s=-1.0) is None
    assert time.time() - t < 5


@pytest.mark.parametrize('masked', [False, True])
def test_restore_gate(monkeypatch, masked):
    rng = np.random.default_rng(0)
    low = rng.normal(0, 1, (200, 240, 3))
    low[80:120, 100:150] += 3.0
    valid = np.ones((200, 240), bool)
    valid[:20] = False
    valid = valid if masked else None
    got = nn.restore_gate(low, valid)
    monkeypatch.setattr(nn, 'GATE_THREADS_MAX_PX', 0)
    assert np.array_equal(got, nn.restore_gate(low, valid))
    assert 0 < got.mean() < 1
    assert (nn.restore_gate(low, np.zeros((200, 240), bool)) == 1).all()


@pytest.mark.parametrize('shape', [(9, 40, 60), (8, 40, 60), (1, 40, 60), (2, 40, 60), (7, 20, 30, 3)])
@pytest.mark.parametrize('special', [None, np.nan, np.inf])
def test_the_master_median_is_numpys(shape, special):
    stack = np.random.default_rng(0).normal(500, 20, shape).astype(np.float32)
    if special is not None:
        stack[0, 3, 4] = special
    want = np.median(stack, axis=0).astype(np.float32)
    got = io_fits._median_of(stack)
    assert got.dtype == np.float32 and got.flags.c_contiguous
    np.testing.assert_array_equal(got, want)
