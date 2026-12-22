"""One damaged file (an interrupted copy: cut short, or 0 bytes) costs that file, not the run.

A cut first light ended the run, a cut first dark silently left the lights without a dark, and
a 0-byte light, which has no header, made a second "unfiltered" stack beside the real one."""
import os
from unittest import mock

import numpy as np
import pytest
from astropy.io import fits

import src.cleanup as cleanup
import src.cli as cli
from src import frame_discovery, io_fits, net_query, pipeline
from src.frame_discovery import discover_frames
from src.io_fits import make_master
from src.models import FrameInfo
from tests.test_e2e import _create_synthetic_dataset


@pytest.fixture(autouse=True)
def _private(tmp_path, monkeypatch):
    (tmp_path / 'tmp').mkdir()
    monkeypatch.setattr(cli.tempfile, 'tempdir', str(tmp_path / 'tmp'))
    monkeypatch.setattr(frame_discovery, '_UNREADABLE_NOTED', set())
    yield
    cleanup.cleanup_now()
    cli.apply_temp_dir(None)
    net_query.set_offline(False)


def _cut(path, size=8000):
    with open(path, 'r+b') as fh:
        fh.truncate(size)


def _frame(path, value, shape=(64, 96), kind='DARK', **cards):
    h = fits.Header()
    h['IMAGETYP'], h['EXPTIME'] = kind, 10.0
    for k, v in cards.items():
        h[k] = v
    fits.PrimaryHDU(np.full(shape, value, np.uint16), h).writeto(path)
    return FrameInfo(str(path), kind.lower(), h)


# --- masters -------------------------------------------------------------------------------

@pytest.mark.parametrize('method', ['median', 'mean', 'robust_pca'])
@pytest.mark.parametrize('bad', [0, 2])
def test_a_damaged_dark_costs_only_itself(tmp_path, capsys, method, bad):
    darks = [_frame(tmp_path / f'dark_{i}.fits', 100 + i) for i in range(5)]
    good = [f for i, f in enumerate(darks) if i != bad]
    want = make_master(good, method=method)
    _cut(darks[bad].path)
    left_out = []
    got = make_master(darks, method=method, left_out=left_out)
    assert np.array_equal(got, want)
    assert left_out == [darks[bad]]
    assert f'1 of 5 dark frames left out of the master: dark_{bad}.fits' in capsys.readouterr().out


def test_the_disk_backed_median_leaves_it_out_too(tmp_path, monkeypatch):
    darks = [_frame(tmp_path / f'dark_{i}.fits', 100 + i) for i in range(5)]
    _cut(darks[0].path)
    made = []
    real = np.memmap

    def spy(path, *a, **k):
        made.append(str(path))
        return real(path, *a, **k)
    monkeypatch.setattr(io_fits.np, 'prod', lambda s: 10**12)      # "does not fit in memory"
    monkeypatch.setattr(io_fits.np, 'memmap', spy)
    left_out = []
    assert float(make_master(darks, left_out=left_out)[0, 0]) == 102.5     # of 101..104
    scratch = [p for p in made if 'originstack_master_' in p]
    assert scratch and not os.path.exists(scratch[0])
    assert left_out == [darks[0]]


def test_weighted_masters_leave_it_out(tmp_path):
    darks = [_frame(tmp_path / f'd{i}.fits', v, NCOMBINE=n)
             for i, (v, n) in enumerate([(500, 7), (100, 20), (121, 1)])]
    _cut(darks[0].path)
    assert np.allclose(make_master(darks), (20 * 100 + 121) / 21)


def test_a_dark_of_another_size_is_left_out(tmp_path, capsys):
    """np.stack raised on it and ended the run."""
    darks = [_frame(tmp_path / f'dark_{i}.fits', 100) for i in range(3)]
    darks.append(_frame(tmp_path / 'dark_binned.fits', 400, shape=(32, 48)))
    assert np.array_equal(make_master(darks), np.full((64, 96), 100, np.float32))
    assert 'dark_binned.fits' in capsys.readouterr().out


def test_no_readable_dark_is_said(tmp_path, capsys):
    darks = [_frame(tmp_path / f'dark_{i}.fits', 100) for i in range(3)]
    for f in darks:
        _cut(f.path)
    assert make_master(darks) is None
    assert 'no dark frame could be read (3 tried)' in capsys.readouterr().out


def test_build_masters_counts_the_frames_it_used(tmp_path, capsys):
    """The count sets the smoothing, the first dark's header the dark's exposure."""
    lights = [_frame(tmp_path / f'light_{i}.fits', 900, kind='LIGHT', BAYERPAT='RGGB')
              for i in range(3)]
    darks = [_frame(tmp_path / f'dark_{i}.fits', 100) for i in range(4)]
    _cut(darks[0].path)
    frames = {'light': lights, 'dark': list(darks), 'flat': [], 'bias': []}
    masters = cli._build_masters(frames)
    assert frames['dark'] == darks[1:]
    assert masters['dark'] is not None and masters['dark_exptime'] == 10.0
    assert 'Master dark:  3 frames' in capsys.readouterr().out


def test_the_dark_check_uses_another_light_when_the_middle_one_is_damaged(tmp_path, capsys):
    lights = [_frame(tmp_path / f'light_{i}.fits', 900, kind='LIGHT') for i in range(5)]
    _cut(lights[2].path)
    masters = {'dark': np.full((64, 96), 20000, np.float32), 'dark_exptime': 10.0}
    cli._guard_dark_calibration(masters, lights)
    assert masters['dark'] is None
    assert 'does not match these lights' in capsys.readouterr().out


# --- discovery -----------------------------------------------------------------------------

def test_a_file_without_a_readable_header_is_left_out_and_named(tmp_path, capsys):
    d = tmp_path / 'night'
    d.mkdir()
    for i in range(3):
        _frame(d / f'light_{i}.fits', 900, kind='LIGHT', FILTER='Nebula')
    (d / 'light_0.fits').write_bytes(b'')
    (d / 'light_9.xisf').write_bytes(b'\0' * 64)
    for _ in range(2):                                    # named once, not at every look
        found = discover_frames(str(d))
        assert [os.path.basename(f.path) for f in found['light']] == ['light_1.fits', 'light_2.fits']
    said = capsys.readouterr().out
    assert said.count('light_0.fits') == 1 and 'light_9.xisf' in said
    # it used to be a group of its own ("unfiltered"), so a second stack
    assert len(frame_discovery.group_lights_by_filter(found['light'])) == 1


def test_a_file_that_becomes_readable_is_taken(tmp_path):
    """Live stacking looks again while a frame is still being copied."""
    (tmp_path / 'light_0.fits').write_bytes(b'')
    assert discover_frames(str(tmp_path))['light'] == []
    os.remove(tmp_path / 'light_0.fits')
    _frame(tmp_path / 'light_0.fits', 900, kind='LIGHT')
    assert len(discover_frames(str(tmp_path))['light']) == 1


# --- whole runs ----------------------------------------------------------------------------

def _session(tmp_path, n=6):
    d = tmp_path / 'lights'
    d.mkdir()
    lights = _create_synthetic_dataset(str(d), n_lights=n)['light']
    out = str(tmp_path / 'out.fits')
    args = cli.parse_args(['-d', str(d), '-o', out, '--offline', '-j', '1', '--no-color-calibrate',
                           '--temp-dir', str(tmp_path / 'tmp')])
    cli.apply_post_parse_setup(args)
    return str(d), out, args, lights


@pytest.mark.parametrize('size', [8000, 0], ids=['cut short', 'empty'])
def test_a_damaged_first_light_does_not_stop_the_run(tmp_path, capsys, size):
    d, out, args, lights = _session(tmp_path)
    _cut(lights[0], size)
    cli.process_directory(d, out, args)
    assert fits.getheader(out)['NFRAMES'] == len(lights) - 1
    assert os.path.basename(lights[0]) in capsys.readouterr().out


def test_no_readable_light_ends_the_run_with_the_reason(tmp_path, capsys):
    d, out, args, lights = _session(tmp_path, n=3)
    for p in lights:
        _cut(p)
    with pytest.raises(SystemExit, match='No stack was made'):
        cli.process_directory(d, out, args)
    assert 'none of the 3 light frames could be read' in capsys.readouterr().out
    assert not os.path.exists(out)


def test_out_of_memory_is_not_taken_for_a_damaged_light():
    lights = [FrameInfo(f'l{i}.fits', 'light', {}) for i in range(3)]
    with mock.patch.object(pipeline, 'load_frame', side_effect=MemoryError) as load, \
         pytest.raises(MemoryError):
        pipeline._first_readable_light(lights, mock.Mock(_cancel_event=None))
    assert load.call_count == 1
