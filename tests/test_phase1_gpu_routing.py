"""--use-gpu: Phase 1 goes to the CPU process pool unless VRAM fits a GPU worker per core.

Measured on a real 4 GB card: the VRAM-capped GPU thread path (7 workers) ran
54 s against ~37 s for all 16 CPU workers, because only calibration, the
hot-pixel map and white balance dispatch to the GPU.
"""
import argparse

import pytest

from src import frame_processor as fp


class _FakeGpu:
    def __init__(self, active, workers):
        self.active = active
        self._workers = workers

    def max_gpu_workers(self, per_worker_mb, reserve_mb=512.0):
        return self._workers


def _args(**kw):
    base = dict(gpu_phase1='auto', parallel=0)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def cores(monkeypatch):
    monkeypatch.setattr(fp.os, 'cpu_count', lambda: 16)


@pytest.mark.parametrize('workers,mode,parallel,expect', [
    (7, 'auto', 0, False),      # 4 GB card: VRAM-capped -> CPU pool
    (16, 'auto', 0, True),      # a card that fits one worker per core keeps the GPU path
    (40, 'auto', 0, True),
    (7, 'on', 0, True),         # forced
    (40, 'off', 0, False),
    (7, 'auto', 1, True),       # sequential: one GPU-calibrated thread beats one CPU thread
])
def test_decision(monkeypatch, cores, workers, mode, parallel, expect):
    monkeypatch.setattr(fp, 'get_gpu', lambda: _FakeGpu(True, workers))
    args = _args(gpu_phase1=mode, parallel=parallel)
    assert fp.phase1_uses_gpu(args) is expect
    assert args._phase1_gpu is expect


def test_no_gpu_means_no_gpu_path(monkeypatch, cores):
    monkeypatch.setattr(fp, 'get_gpu', lambda: _FakeGpu(False, 99))
    args = _args(gpu_phase1='on')
    assert fp.phase1_uses_gpu(args) is False


def test_decision_is_remembered_for_the_reload_and_cfa_probe(monkeypatch, cores):
    gpu = _FakeGpu(True, 7)
    monkeypatch.setattr(fp, 'get_gpu', lambda: gpu)
    args = _args()
    assert fp.phase1_uses_gpu(args) is False
    gpu._workers = 64                       # VRAM freed later in the run
    assert fp.phase1_uses_gpu(args) is False


def test_frame_prefetcher_limits_loaded_frames_to_its_window(monkeypatch):
    seen = []
    monkeypatch.setattr(fp, 'load_frame', lambda path: seen.append(path) or path)
    prefetch = fp._FramePrefetcher(['f0', 'f1', 'f2', 'f3'], workers=1, window=2)
    try:
        assert prefetch.result(0) == 'f0'
        assert prefetch.result(1) == 'f1'
        assert seen == ['f0', 'f1']
        prefetch.release(0)
        assert prefetch.result(2) == 'f2'
        prefetch.release(1)
        assert prefetch.result(3) == 'f3'
        assert seen == ['f0', 'f1', 'f2', 'f3']
    finally:
        prefetch.shutdown()


def test_prefetch_window_keeps_a_batch_ahead_of_the_workers():
    assert fp._prefetch_window(1) == 2
    assert fp._prefetch_window(6) == 12


def test_frame_prefetcher_reports_a_cancel_not_a_window_error(monkeypatch):
    import threading

    from src.models import RunCancelled
    monkeypatch.setattr(fp, 'load_frame', lambda path: path)
    event = threading.Event()
    prefetch = fp._FramePrefetcher(['f0', 'f1', 'f2'], workers=1, window=1, cancel_event=event)
    try:
        event.set()                  # the refill stops; f1 is never loaded
        prefetch.release(0)
        with pytest.raises(RunCancelled):
            prefetch.result(1)
    finally:
        prefetch.shutdown()


def test_cli_flag_parses():
    from src.cli import parse_args
    assert parse_args(['-d', 'x']).gpu_phase1 == 'auto'
    assert parse_args(['-d', 'x', '--gpu-phase1', 'off']).gpu_phase1 == 'off'


def test_cfa_probe_calibrates_on_the_cpu(monkeypatch):
    """The probe measures what the CPU pool workers will debayer, so it must not
    take the GPU calibration path in the main process (which returns a cupy
    array the probe cannot use, silently disabling session CFA)."""
    seen = []
    monkeypatch.setattr(fp, '_process_single_frame',
                        lambda *a, **k: seen.append(k.get('allow_gpu')) or {'error': 'x'})
    monkeypatch.setattr(fp, 'phase1_uses_gpu', lambda a: False)
    args = argparse.Namespace(session_cfa_eq=True, debayer_method='malvar',
                              white_balance='none', _session_bayer='RGGB')
    frames = [argparse.Namespace(path=f'f{i}.fits') for i in range(20)]
    fp._measure_session_cfa(frames, {}, args)
    assert seen and all(v is False for v in seen)


def test_session_ca_probe_survives_a_device_array_debayer(monkeypatch):
    # With --use-gpu the main process's debayer returns a cupy array; the probe
    # must bring it to host, or every sample is lost and each Phase 1 worker
    # measures CA per frame (3.3 s/frame on a real session).
    import argparse

    import numpy as np

    import src.frame_processor as fp
    from src.models import FrameInfo

    class Device:                       # stands in for a cupy array
        def __init__(self, a):
            self.a = a

        def __array__(self, *a, **k):
            raise TypeError('Implicit conversion to a NumPy array is not allowed')

    class FakeGpu:
        active = True

        def to_host(self, x):
            return x.a if isinstance(x, Device) else x

    raw = np.random.default_rng(0).normal(100, 5, (64, 64)).astype(np.float32)
    monkeypatch.setattr(fp, 'get_gpu', lambda: FakeGpu())
    monkeypatch.setattr(fp, 'load_frame', lambda p: (raw, {'BAYERPAT': 'RGGB'}))
    monkeypatch.setattr(fp, 'green_equalize', lambda d, pattern='RGGB': d)
    monkeypatch.setattr(fp, 'debayer', lambda d, pattern='RGGB', method='bilinear':
                        Device(np.repeat(d[..., None], 3, axis=2)))
    seen = []
    monkeypatch.setattr(fp, 'measure_chromatic_aberration',
                        lambda rgb, **k: seen.append(type(rgb)) or {0: (0.0, 0.0), 2: (0.0, 0.0)})
    args = argparse.Namespace(ca_correction=True, _session_bayer='RGGB')
    frames = [FrameInfo(path=f'f{i}.fits', type='light', header={}) for i in range(20)]
    out = fp._measure_session_ca(frames, args)
    assert seen and all(t is np.ndarray for t in seen)
    assert out is not None


@pytest.mark.parametrize('physical, frames, expected', [
    (8, 158, (6, 1)), (4, 50, (3, 1)), (16, 300, (12, 1)), (1, 10, (1, 1)), (8, 4, (4, 1))])
def test_phase1_layout_uses_three_quarters_of_physical_cores(monkeypatch, physical, frames,
                                                             expected):
    # memory-bound: single-threaded workers on 3/4 of the physical cores beat 8 x 2
    psutil = pytest.importorskip('psutil')
    monkeypatch.setattr(psutil, 'cpu_count', lambda logical=True: physical if not logical else 2 * physical)
    assert fp.phase1_layout(_args(), frames) == expected
    assert fp.phase1_layout(_args(parallel=3), frames) == (min(3, frames), fp._RAYON_WORKER_CAP)


@pytest.mark.parametrize('parallel, expected', [(0, 16), (1, 1), (3, 3), (40, 20)])
def test_phase1_thread_workers_honor_requested_parallelism(parallel, expected):
    assert fp.phase1_thread_workers(_args(parallel=parallel), 20, 16) == expected


def test_cfa_probe_runs_when_phase1_uses_the_gpu(monkeypatch):
    """GPU-calibrated frames return to the host and take the same RCD/Malvar
    debayer, so the session CFA values apply to them too; skipping the probe left
    the GPU path on per-frame medians and its stack differed from the CPU one."""
    seen = []
    monkeypatch.setattr(fp, '_process_single_frame',
                        lambda *a, **k: seen.append(k.get('allow_gpu')) or {'error': 'x'})
    monkeypatch.setattr(fp, 'phase1_uses_gpu', lambda a: True)
    args = argparse.Namespace(session_cfa_eq=True, debayer_method='rcd',
                              white_balance='none', _session_bayer='RGGB')
    frames = [argparse.Namespace(path=f'f{i}.fits') for i in range(20)]
    fp._measure_session_cfa(frames, {}, args)
    assert seen and all(v is False for v in seen)


class _ExplodingXp:
    def __getattr__(self, name):
        raise AssertionError(f'host frame sent to the device (xp.{name})')


class _ActiveGpu:
    active = True
    xp = _ExplodingXp()
    xndimage = _ExplodingXp()

    def to_host(self, a):
        return a

    def is_oom(self, exc):
        return False


def test_host_frames_stay_on_the_host_with_an_active_gpu(monkeypatch):
    """White balance and the RGB hot-pixel pass used the device whenever the GPU
    was active: ~1.5 s/frame against ~0.1 s native, and a different sum order."""
    import numpy as np

    from src import debayer as db
    monkeypatch.setattr(db, 'get_gpu', lambda: _ActiveGpu())
    rgb = np.random.default_rng(0).random((32, 48, 3)).astype(np.float32) + 1.0
    for out in (db.white_balance_grayworld(rgb.copy()),
                db.white_balance_whitepatch(rgb.copy()),
                db.remove_hot_pixels_rgb_with_lum(rgb.copy())[0]):
        assert isinstance(out, np.ndarray)


def test_gpu_calibrated_frame_is_bit_identical_to_the_cpu_one():
    """On a real CUDA device: a frame through the GPU calibration path equals the
    CPU path's (Black Eye, 26 frames: the stacks were 922 ADU apart before)."""
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip('no CUDA device')
    except Exception:
        pytest.skip('no CUDA device')
    import numpy as np

    from src import gpu_context
    rng = np.random.default_rng(3)
    H, W = 256, 384
    raw = (rng.random((H, W)) * 3000 + 600).astype(np.uint16)
    raw[50, 60] = 60000                                   # a hot pixel
    masters = {
        'bias': (rng.random((H, W)) * 10 + 490).astype(np.float32),
        'dark': (rng.random((H, W)) * 30 + 495).astype(np.float32),
        '_flat_norm': (rng.random((H, W)) * 0.3 + 0.85).astype(np.float32),
        'dark_exptime': 30.0,
        'hot_pixel_map': np.zeros((H, W), dtype=bool),
    }
    masters['hot_pixel_map'][100, 200] = True
    hdr = {'EXPTIME': 25.0, 'BAYERPAT': 'RGGB'}
    old = gpu_context._gpu
    try:
        gpu_context.reset_gpu(True)
        fp._gpu_calib_cache.clear()
        fp._gpu_masters_sig = None
        fp._gpu_calib_cache[(H, W)] = True                # skip the timing probe: force the GPU path
        fp._ensure_gpu_masters(masters, gpu_context.get_gpu())
        fp._gpu_calib_cache[(H, W)] = True
        kw = dict(session_bayer='RGGB', skip_quality=True)
        on = fp._process_single_frame('x.fits', {}, masters, 'rcd', 'grayworld',
                                      preloaded_data=(raw.copy(), hdr), allow_gpu=True, **kw)
        off = fp._process_single_frame('x.fits', {}, masters, 'rcd', 'grayworld',
                                       preloaded_data=(raw.copy(), hdr), allow_gpu=False, **kw)
    finally:
        gpu_context.reset_gpu(False)
        gpu_context._gpu = old
        fp._gpu_calib_cache.clear()
    assert on['error'] is None and off['error'] is None
    assert isinstance(on['rgb'], np.ndarray)
    np.testing.assert_array_equal(on['rgb'], off['rgb'])
