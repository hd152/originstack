"""--frame-store: where the per-session frame arrays live (src/frame_store.py)."""
import importlib.util
import multiprocessing as mp
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from src import frame_store as fs


@pytest.fixture
def mem(monkeypatch):
    """Pretend memory (MB): available, total."""
    state = {'avail': 40_000.0, 'total': 64_000.0}
    monkeypatch.setattr(fs, '_available_mb', lambda: (state['avail'], state['total']))
    return state


@pytest.fixture
def disk(monkeypatch):
    """Pretend temp-disk free space (bytes)."""
    import shutil
    from collections import namedtuple
    du = namedtuple('du', 'total used free')
    state = {'free': 500e9, 'total': 1000e9}
    monkeypatch.setattr(shutil, 'disk_usage',
                        lambda p: du(state['total'], state['total'] - state['free'], state['free']))
    return state


def _placed(store, prefix):
    return store.placement[prefix].split()[0]


def test_available_memory_falls_back_to_windows_api_without_psutil(monkeypatch):
    monkeypatch.setitem(sys.modules, 'psutil', None)
    monkeypatch.setattr(fs.sys, 'platform', 'win32')
    monkeypatch.setattr(fs, '_windows_memory_mb', lambda: (32_000.0, 64_000.0))
    assert fs._available_mb() == (32_000.0, 64_000.0)


@pytest.fixture
def process(monkeypatch):
    """Pretend system memory (bytes available) and this process's ``memory_info``."""
    psutil = pytest.importorskip('psutil')

    def pretend(available, **info):
        monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=available))
        monkeypatch.setattr(psutil, 'Process', lambda: SimpleNamespace(
            memory_info=lambda: SimpleNamespace(**info)))
    return pretend


def test_free_memory_adds_mapped_temp_files_on_windows(process):
    process(1_000, rss=9_000, private=2_000)
    assert fs.free_memory() == 8_000
    process(1_000, rss=2_000, private=5_000)        # memory reserved but not used yet
    assert fs.free_memory() == 1_000


def test_free_memory_is_the_available_memory_elsewhere(process):
    process(1_000, rss=9_000)                       # Linux, macOS: no ``private``
    assert fs.free_memory() == 1_000


def test_free_memory_leaves_out_frames_in_shared_memory(process, mem, disk):
    """They are mapped like a temp file, but Windows could only write them to the page file."""
    s = fs.FrameStore('ram')
    s.create('shm_', 'float32', (3, 8, 8), shared=True)
    size = s._shms[0].size
    process(1_000, rss=size + 9_000, private=2_000)
    assert fs.free_memory() == 8_000
    s.cleanup()
    assert fs.free_memory() == size + 8_000


def test_free_memory_is_unknown_without_psutil(monkeypatch):
    monkeypatch.setitem(sys.modules, 'psutil', None)
    assert fs.free_memory() is None


def test_auto_aligned_prefers_ram_when_it_fits(mem, disk):
    s = fs.FrameStore('auto')
    a, spec = s.create('aligned_', 'float32', (4, 100, 100, 3))
    assert isinstance(a, fs._RamArray) and spec == '' and _placed(s, 'aligned_') == 'RAM'
    a.flush()                                 # memmap API is accepted
    s.cleanup()


def test_auto_respects_the_memory_reserve(mem, disk):
    mem['avail'] = 13_000.0                   # 20% of 64 GB reserve = 12.8 GB
    s = fs.FrameStore('auto')
    a, spec = s.create('aligned_', 'float32', (1, 1000, 1000, 1), reserve_mb=1_000.0)
    assert _placed(s, 'aligned_') == 'disk' and os.path.exists(spec)
    s.cleanup()
    assert not os.path.exists(spec)


def test_phase1_compression_only_when_temp_files_would_thrash(mem, monkeypatch):
    # Safe budget: 40 GB available - 12.8 GB reserve - 20 GB for workers = 7.2 GB.
    monkeypatch.setattr(fs.FrameStore, '_disk_ok', staticmethod(lambda nbytes: True))
    assert fs.FrameStore.phase1_compression_decision(7_199_000_000, 20_000.0)[0] is False   # RAM
    # beyond the budget, temp files: compress only past 1.5 x the 40 GB available
    assert fs.FrameStore.phase1_compression_decision(7_201_000_000, 20_000.0)[0] is False
    assert fs.FrameStore.phase1_compression_decision(59_000_000_000, 20_000.0)[0] is False
    assert fs.FrameStore.phase1_compression_decision(61_000_000_000, 20_000.0)[0] is True
    ok, why = fs.FrameStore.phase1_compression_decision(61_000_000_000, 20_000.0)
    assert ok and 'thrash' in why


def test_phase1_compression_when_the_temp_disk_is_short(mem, monkeypatch):
    monkeypatch.setattr(fs.FrameStore, '_disk_ok', staticmethod(lambda nbytes: False))
    ok, why = fs.FrameStore.phase1_compression_decision(7_201_000_000, 20_000.0)
    assert ok and 'disk' in why
    # but arrays that fit in RAM never need it
    assert fs.FrameStore.phase1_compression_decision(7_199_000_000, 20_000.0)[0] is False


def test_phase1_compression_auto_is_undecided_without_memory_telemetry(monkeypatch):
    monkeypatch.setattr(fs, '_available_mb', lambda: (None, None))
    assert fs.FrameStore.phase1_compression_decision(1, 0.0)[0] is None


def test_auto_phase1_arrays_stay_on_disk_unless_the_disk_is_short(mem, disk):
    s = fs.FrameStore('auto')
    a, spec = s.create('rgb_', 'float32', (2, 64, 64, 3), shared=True, prefer='disk')
    assert _placed(s, 'rgb_') == 'disk'
    disk['free'] = 50e9                       # below 10% of a 1 TB disk
    b, spec2 = s.create('lum_', 'float32', (2, 64, 64), shared=True, prefer='disk')
    assert _placed(s, 'lum_') == 'RAM' and spec2.startswith(fs.SHM_PREFIX)
    del a, b
    s.cleanup()


def test_forced_modes(mem, disk):
    s = fs.FrameStore('ram')
    mem['avail'] = 0.0
    a, _ = s.create('x_', 'float32', (10,))
    assert _placed(s, 'x_') == 'RAM'
    s2 = fs.FrameStore('disk')
    b, path = s2.create('y_', 'float32', (10,))
    assert _placed(s2, 'y_') == 'disk' and os.path.exists(path)
    del a, b
    s.cleanup()
    s2.cleanup()


def _child_write(spec, shape, value):
    arr = fs.open_frame_array(spec, 'float32', shape)
    arr[1] = value


def test_compressed_frames_round_trip_and_support_channel_updates(mem, disk):
    pytest.importorskip('astro_native')
    store = fs.FrameStore('disk')
    shape = (3, 8, 7, 3)
    arr, spec = store.create('stack_rgb_', 'float32', shape, compressed=True)
    source = np.random.default_rng(42).normal(size=shape).astype(np.float32)
    for i in range(shape[0]):
        arr[i] = source[i]
    np.testing.assert_array_equal(np.asarray(arr), source)

    arr[1, :, :, 2] = 0.0
    expected = source.copy()
    expected[1, :, :, 2] = 0.0
    np.testing.assert_array_equal(arr[1], expected[1])
    np.testing.assert_array_equal(arr[1:3], expected[1:3])
    assert spec.startswith(fs.COMPRESSED_PREFIX)
    assert store.placement['stack_rgb_'].startswith('compressed')
    paths = list(store._files)
    del arr
    store.cleanup()
    assert all(not os.path.exists(path) for path in paths)


def test_compressed_frame_store_is_writable_from_another_process(mem, disk):
    pytest.importorskip('astro_native')
    store = fs.FrameStore('disk')
    shape = (3, 8, 8)
    arr, spec = store.create('stack_lum_', 'float32', shape, compressed=True)
    p = mp.get_context('spawn').Process(target=_child_write, args=(spec, shape, 7.5))
    p.start()
    p.join(60)
    assert p.exitcode == 0
    np.testing.assert_array_equal(arr[1], np.full(shape[1:], 7.5, dtype=np.float32))
    with pytest.raises(FileNotFoundError):
        _ = arr[0]
    del arr
    store.cleanup()


def test_shared_ram_array_is_written_by_another_process(mem, disk):
    s = fs.FrameStore('ram')
    shape = (3, 8, 8)
    arr, spec = s.create('shm_', 'float32', shape, shared=True)
    arr[:] = 0
    p = mp.get_context('spawn').Process(target=_child_write, args=(spec, shape, 7.5))
    p.start()
    p.join(60)
    assert p.exitcode == 0
    assert np.all(arr[1] == 7.5) and np.all(arr[0] == 0)
    del arr
    s.cleanup()


def test_disk_spec_opens_as_memmap(mem, disk):
    s = fs.FrameStore('disk')
    arr, path = s.create('f_', 'float32', (2, 4))
    arr[:] = 3.0
    arr.flush()
    view = fs.open_frame_array(path, 'float32', (2, 4))
    assert np.all(view == 3.0)
    del view, arr
    s.cleanup()
    assert path.startswith(tempfile.gettempdir()) and not os.path.exists(path)


def test_pipeline_results_do_not_depend_on_placement(tmp_path, monkeypatch):
    """The whole stack through stack_target, process-pool Phase 1 included."""
    from astropy.io import fits

    from src.models import FrameInfo, ProcessingStats
    from src.pipeline import stack_target
    from tests.test_e2e import _create_synthetic_dataset, _make_minimal_args

    paths = _create_synthetic_dataset(str(tmp_path), n_lights=6)
    lights = [FrameInfo(path=p, type='light',
                        header={'BAYERPAT': 'RGGB', 'EXPTIME': 120.0,
                                'NAXIS1': paths['W'], 'NAXIS2': paths['H']})
              for p in paths['light']]
    out = {}
    modes = ['disk', 'ram', 'files']
    if importlib.util.find_spec('astro_native') is not None:
        modes.append('compressed')
    for mode in modes:
        # 'files': one file per frame, as in a browser
        monkeypatch.setattr(fs, 'CAN_MAP_FILES', mode != 'files')
        o = str(tmp_path / f'stack_{mode}.fits')
        args = _make_minimal_args(parallel=2, frame_store=mode if mode in ('disk', 'ram') else 'disk',
                                  no_resume=True,
                                  stack_method='sigma_clip')
        args.compress_phase1 = mode == 'compressed'
        stack_target([FrameInfo(path=f.path, type='light', header=dict(f.header))
                      for f in lights], o, args, {}, ProcessingStats())
        out[mode] = np.array(fits.getdata(o, memmap=False))
    np.testing.assert_array_equal(out['disk'], out['ram'])
    np.testing.assert_array_equal(out['disk'], out['files'])
    if 'compressed' in out:
        np.testing.assert_array_equal(out['disk'], out['compressed'])


# --- frame files: where temp files cannot be memory-mapped (a web browser) -------------------


@pytest.fixture
def no_mmap(monkeypatch):
    monkeypatch.setattr(fs, 'CAN_MAP_FILES', False)


def test_frame_files_round_trip_rows_views_and_updates(mem, disk, no_mmap):
    store = fs.FrameStore('disk')
    shape = (3, 9, 7, 3)
    arr, spec = store.create('stack_rgb_', 'float32', shape, frames_ok=True)
    assert spec.startswith(fs.FILES_PREFIX) and getattr(arr, 'on_disk', False)
    assert store.placement['stack_rgb_'].startswith('frame files')
    np.testing.assert_array_equal(arr[2], np.zeros(shape[1:], np.float32))   # never written
    source = np.random.default_rng(3).normal(size=shape).astype(np.float32)
    for i in range(shape[0]):
        arr[i] = source[i]
    np.testing.assert_array_equal(np.asarray(arr), source)
    for key in [(1, slice(2, 6)), (1, slice(2, 6), slice(1, 4)), (2, 4), (0, -1, 3),
                (1, slice(None, None, 2)), (slice(0, 2),), (slice(1, 3), slice(0, 4)),
                (-1, Ellipsis), (np.int64(1), slice(5, 99))]:
        np.testing.assert_array_equal(arr[key], source[key], err_msg=str(key))
    arr[1, :, :, 2] = 0.0
    source[1, :, :, 2] = 0.0
    arr[0:2] = source[0:2] * 2
    source[0:2] *= 2
    np.testing.assert_array_equal(np.asarray(arr), source)
    bits = arr.view(np.uint32)
    np.testing.assert_array_equal(bits[2, 3:5], source[2, 3:5].view(np.uint32))
    with pytest.raises(ValueError):
        arr.view(np.float64)
    other = fs.open_frame_array(spec, 'float32', shape)        # a worker's view: same files
    np.testing.assert_array_equal(other[2], source[2])
    paths = list(store._files)
    del arr, other, bits
    store.cleanup()
    assert all(not os.path.exists(p) for p in paths)


def test_without_mmap_other_arrays_stay_in_ram(mem, disk, no_mmap):
    store = fs.FrameStore('disk')
    arr, spec = store.create('stack_aligned_', 'float32', (2, 4, 4, 3))
    assert spec == '' and isinstance(arr, np.ndarray) and not isinstance(arr, np.memmap)
    assert _placed(store, 'stack_aligned_') == 'RAM'
    store.cleanup()


def test_half_stack_reads_the_same_from_frame_files(mem, disk, no_mmap):
    rng = np.random.default_rng(5)
    frames = rng.normal(1000, 30, size=(4, 12, 10, 3)).astype(np.float32)
    stacks = []
    for frames_ok in (False, True):
        store = fs.FrameStore('disk')
        raw, _ = store.create('stack_aligned_', 'float16', frames.shape, frames_ok=frames_ok)
        h = fs.HalfFloatStack(raw)
        for j in range(frames.shape[0]):
            h.write_frame(j, frames[j].copy())
        stacks.append((h, store))
    (a, sa), (b, sb) = stacks
    assert isinstance(b.raw, fs._FrameFileArray)
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(a[0:3], b[0:3])
    np.testing.assert_array_equal(a.read_band(3, 9), b.read_band(3, 9))
    np.testing.assert_array_equal(a[2, 4:7, 1:5], b[2, 4:7, 1:5])
    sa.cleanup()
    sb.cleanup()


class _FakeDisk:
    """A scratch store like the browser's private-disk file (browser_run.Scratch)."""

    def __init__(self):
        self.data = bytearray()
        self.used = 0

    def alloc(self, nbytes):
        off, self.used = self.used, self.used + int(nbytes) + 64
        return off

    def read_into(self, offset, buf):
        b = memoryview(buf).cast('B')
        chunk = self.data[offset:offset + len(b)]
        b[:len(chunk)] = chunk

    def write(self, offset, buf):
        b = bytes(memoryview(buf).cast('B'))
        end = offset + len(b)
        if len(self.data) < end:
            self.data.extend(bytes(end - len(self.data)))
        self.data[offset:end] = b


def test_frame_files_in_a_scratch_store(mem, disk, no_mmap, monkeypatch):
    scratch = _FakeDisk()
    monkeypatch.setattr(fs, 'SCRATCH', scratch)
    store = fs.FrameStore('disk')
    shape = (3, 6, 5, 3)
    a, spec_a = store.create('stack_rgb_', 'float32', shape, frames_ok=True)
    b, spec_b = store.create('stack_lum_', 'float32', shape[:3], frames_ok=True)
    assert spec_a.startswith(fs.FILES_PREFIX + '@') and spec_a != spec_b
    assert 'scratch disk' in store.placement['stack_rgb_'] and not store._files
    np.testing.assert_array_equal(a[1], 0)                  # never written: zeros
    src = np.random.default_rng(9).normal(size=shape).astype(np.float32)
    for i in range(3):
        a[i] = src[i]
        b[i] = src[i, ..., 0]
    np.testing.assert_array_equal(np.asarray(a), src)       # b's frames did not overwrite a's
    np.testing.assert_array_equal(np.asarray(b), src[..., 0])
    np.testing.assert_array_equal(a[2, 1:4, 2:], src[2, 1:4, 2:])
    np.testing.assert_array_equal(a.view(np.int32)[0, 5], src[0, 5].view(np.int32))
    np.testing.assert_array_equal(fs.open_frame_array(spec_a, 'float32', shape)[1], src[1])
    store.cleanup()


def test_every_frame_store_has_a_length():
    """``len(mem_rgb)`` is how the science steps ask for the number of frames taken; on a computer
    short of memory the compressed store had none, and light curves and double stars failed."""
    assert len(fs._CompressedFrameArray('x', 'float32', (7, 4, 4, 3))) == 7
