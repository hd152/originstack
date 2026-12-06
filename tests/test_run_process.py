"""A desktop run in a process of its own (src/run_process.py): the window's UIEvents sees the
same state, a crash of the run is reported instead of ending the window, and the Phase 4
step switches work across the pipe."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pytest

from src.desktop_control import RunManager
from src.ui_events import get_ui_events


def _wait(cond, seconds=240.0):
    end = time.time() + seconds
    while time.time() < end and not cond():
        time.sleep(0.05)
    return cond()


@pytest.fixture
def ui():
    u = get_ui_events()
    u.attach()
    u._state['run_status'] = 'idle'
    yield u
    u._remote = None
    u.detach()


@pytest.fixture
def dataset(tmp_path):
    from astropy.io import fits
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
    from create_synthetic import make_star_image
    d = tmp_path / 'synthetic_data'
    d.mkdir()
    for i in range(3):
        fits.writeto(str(d / f'dark_{i:03d}.fit'),
                     np.random.default_rng(i).normal(50.0, 1.5, (256, 256)).astype(np.float32))
    yy, xx = np.indices((256, 256))
    r = np.sqrt((yy - 128) ** 2 + (xx - 128) ** 2)
    for i in range(2):
        fits.writeto(str(d / f'flat_{i:03d}.fit'), (1000.0 * (1.0 - 0.0003 * r)).astype(np.float32))
    for i, (dy, dx) in enumerate([(0, 0), (2, -2), (-3, 3), (1, 4), (4, 1), (-2, -3)]):
        img = np.roll(np.roll(make_star_image((256, 256), n_stars=30, seed=42 + i, bg=1000.0), dy, 0), dx, 1)
        hdr = fits.Header()
        hdr['BAYERPAT'] = 'RGGB'
        fits.writeto(str(d / f'light_{i:03d}.fit'), img.astype(np.float32), header=hdr)
    return str(d)


def test_a_run_in_its_own_process_reaches_the_windows_state(ui, dataset, tmp_path):
    out = str(tmp_path / 'out.fits')
    rm = RunManager(isolated=True)
    try:
        form = {'directory': dataset, 'output': out, 'stack_method': 'median', 'parallel': 1}
        assert rm.start(form)['ok']
        assert _wait(lambda: not rm.is_running())
        snap = ui.snapshot()
        assert rm.status == 'ok', snap['run_error']
        assert snap['run_status'] == 'ok'
        assert os.path.exists(out)
        assert any('PHASE' in line for line in snap['log'])
        assert snap['phases'] and snap['restretch'] is not None
        assert rm.last_output == os.path.abspath(out)
        # Phase 4 stays in the run's process; the window asks it across the pipe
        steps = ui.postprocess_steps()
        assert steps and all({'id', 'label', 'on'} <= set(s) for s in steps)
        toggle = next(s for s in steps if s['on'])
        jpeg = ui.rerun_postprocess([toggle['id']])
        assert jpeg and jpeg[:2] == b'\xff\xd8'
        off, on = ui.compare_postprocess_step(toggle['id'], max_dim=256)
        assert off[:2] == on[:2] == b'\xff\xd8'
    finally:
        rm.shutdown()
    with pytest.raises(RuntimeError):
        ui.rerun_postprocess([])


def test_a_crashing_run_is_reported_and_the_window_stays(ui, dataset, tmp_path, monkeypatch):
    """Killing the run's process (what the out-of-memory killer does) ends the run with an
    error naming it; nothing else in this process is touched."""
    rm = RunManager(isolated=True)
    try:
        form = {'directory': dataset, 'output': str(tmp_path / 'c.fits'), 'stack_method': 'median',
                'parallel': 1}
        assert rm.start(form)['ok']
        assert _wait(lambda: rm._proc is not None and rm._proc.proc.pid is not None)
        rm._proc.proc.kill()
        assert _wait(lambda: not rm.is_running(), 30)
        snap = ui.snapshot()
        assert rm.status == 'error'
        assert snap['run_status'] == 'error' and 'stopped unexpectedly' in snap['run_error']
    finally:
        rm.shutdown()


def test_cancel_reaches_the_run_process(ui, dataset, tmp_path):
    rm = RunManager(isolated=True)
    try:
        form = {'directory': dataset, 'output': str(tmp_path / 'd.fits'), 'stack_method': 'median',
                'parallel': 1}
        assert rm.start(form)['ok']
        assert _wait(lambda: ui.snapshot()['phase'] >= 1)
        rm.cancel()
        assert _wait(lambda: not rm.is_running())
        assert rm.status in ('cancelled', 'ok')      # a tiny run may finish first
    finally:
        rm.shutdown()
