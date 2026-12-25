"""A resumed run stacks the frames an uninterrupted one would.

A frame that could not be read again on resume stayed in the stack as an all-zero image. And
new registration settings, which restart from Phase 1's frames, started from the frames the old
registration had kept, so the ones it had dropped were gone for good."""
import threading
from unittest import mock

import numpy as np
import pytest
from astropy.io import fits

from src import checkpoint as ck
from src import frame_processor as fp
from src import pipeline
from src.cli import parse_args
from src.models import FrameInfo, ProcessingStats, RunCancelled
from tests.test_e2e import _create_synthetic_dataset, _make_minimal_args

MASTERS = {'dark': None, 'flat': None, 'bias': None, 'dark_exptime': None}


def _lights(paths):
    return [FrameInfo(path=p, type='light',
                      header={'BAYERPAT': 'RGGB', 'EXPTIME': 120.0,
                              'NAXIS1': paths['W'], 'NAXIS2': paths['H']})
            for p in paths['light']]


def _run(paths, out, stats=None, **settings):
    args = _make_minimal_args(**{**dict(no_resume=False, keep_checkpoint=True), **settings})
    assert pipeline.stack_target(_lights(paths), out, args, dict(MASTERS), stats or ProcessingStats())
    return fits.getdata(out, memmap=False), fits.getheader(out)   # the next run replaces it


def _set_phase(out, phase):
    """Make the finished run's checkpoint one of a run interrupted after ``phase``."""
    import json
    path = ck._ckpt_json_path(ck._checkpoint_dir(out))
    with open(path) as fh:
        state = json.load(fh)
    state['phase'] = phase
    with open(path, 'w') as fh:
        json.dump(state, fh)


def _failing(name, times):
    """``_process_single_frame`` that fails ``times`` times for the frame ``name``."""
    real, left = fp._process_single_frame, [times]

    def process(path, *a, **k):
        if path.endswith(name) and left[0] > 0:
            left[0] -= 1
            return {'error': 'simulated read error'}
        return real(path, *a, **k)
    return mock.patch.object(fp, '_process_single_frame', process)


@pytest.mark.parametrize('phase', [1, 2])
def test_a_frame_that_cannot_be_reloaded_is_left_out(tmp_path, capsys, phase):
    paths = _create_synthetic_dataset(str(tmp_path))
    out = str(tmp_path / 'o.fits')
    whole, hdr = _run(paths, out)
    assert hdr['NFRAMES'] == 6
    _set_phase(out, phase)
    stats = ProcessingStats()
    with _failing('light_002.fits', times=99):
        got, hdr = _run(paths, out, stats)
    assert hdr['NFRAMES'] == 5
    assert (stats.accepted_frames, stats.rejected_frames) == (5, 1)
    # a zero frame in the mix pulls the sky down
    assert np.median(got) == pytest.approx(np.median(whole), rel=0.02)
    said = capsys.readouterr().out
    assert 'Could not reload light_002.fits: simulated read error' in said
    assert ('Registering the others again' in said) == (phase == 2)


@pytest.mark.parametrize('phase', [1, 2])
def test_a_passing_read_error_changes_nothing(tmp_path, phase):
    paths = _create_synthetic_dataset(str(tmp_path))
    out = str(tmp_path / 'o.fits')
    _run(paths, out)
    _set_phase(out, phase)
    clean, _ = _run(paths, out)
    _set_phase(out, phase)
    with _failing('light_002.fits', times=1):
        got, hdr = _run(paths, out)
    assert hdr['NFRAMES'] == 6 and np.array_equal(got, clean)


def test_new_registration_settings_start_from_all_phase1_frames(tmp_path):
    paths = _create_synthetic_dataset(str(tmp_path))
    out, fresh = str(tmp_path / 'o.fits'), str(tmp_path / 'fresh.fits')
    real = pipeline.run_registration_phase

    def drops_two(*a, **k):                       # as --reg-residual-reject does
        shifts, transforms, info, final, idx = real(*a, **k)
        for f in final[4:]:
            f.metrics['_star_sources'] = None
        return shifts[:4], transforms[:4], {**info, 'quality_maps': None}, final[:4], idx[:4]
    with mock.patch.object(pipeline, 'run_registration_phase', drops_two):
        _, hdr = _run(paths, out)
    assert hdr['NFRAMES'] == 4
    got, hdr = _run(paths, out, stack_method='median')
    want, _ = _run(paths, fresh, stack_method='median', no_resume=True)
    assert hdr['NFRAMES'] == 6
    assert np.array_equal(got, want)


def test_a_checkpoint_of_an_earlier_version_starts_fresh(tmp_path, capsys):
    """It has no Phase 1 state to go back to, and does not say what registration dropped."""
    paths = _create_synthetic_dataset(str(tmp_path))
    out, lights = str(tmp_path / 'o.fits'), _lights(paths)
    args = parse_args(['-d', 'x'])
    ck.save_checkpoint(out, 2, lights, final=lights[:4], fingerprint=ck.stack_fingerprint(args, lights))
    other = ck.stack_fingerprint(parse_args(['-d', 'x', '--stack-method', 'median']), lights)
    assert ck.can_resume(out, lights, other)[:2] == (False, 0)
    assert 'starting fresh' in capsys.readouterr().out


def test_phase1_state_of_other_inputs_is_not_used(tmp_path):
    paths = _create_synthetic_dataset(str(tmp_path))
    out, lights = str(tmp_path / 'o.fits'), _lights(paths)
    prints = ck.stack_fingerprint(parse_args(['-d', 'x']), lights)
    ck.save_checkpoint(out, 1, lights, final=lights, fingerprint={**prints, 'inputs': 'other'})
    ck.save_checkpoint(out, 2, lights, final=lights[:4], fingerprint=prints)
    other = ck.stack_fingerprint(parse_args(['-d', 'x', '--stack-method', 'median']), lights)
    assert ck.can_resume(out, lights, other)[:2] == (False, 0)


def test_cancel_stops_a_reload_in_worker_processes(tmp_path):
    from src.frame_store import FrameStore
    paths = _create_synthetic_dataset(str(tmp_path))
    lights, n = _lights(paths), len(paths['light'])
    args = _make_minimal_args(parallel=2, _session_bayer='RGGB')
    args._cancel_event = threading.Event()
    args._cancel_event.set()
    shape = (n, paths['H'], paths['W'], 3)
    store = FrameStore('disk')
    try:
        rgb, rgb_path = store.create('t_rgb_', 'float32', shape, shared=True)
        lum, lum_path = store.create('t_lum_', 'float32', shape[:3], shared=True)
        with pytest.raises(RunCancelled):
            fp.reload_accepted_frames(lights, list(range(n)), dict(MASTERS), args, rgb, lum, [None] * n,
                                      mm_rgb_path=rgb_path, mm_lum_path=lum_path,
                                      rgb_shape=shape, lum_shape=shape[:3])
        del rgb, lum
    finally:
        store.cleanup()
