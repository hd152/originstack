"""Temporary files: --temp-dir, cleanup at the end of every run, and removal of
files a crashed run left behind (an 850-light session filled the system drive and
the reporter found the temp files were never deleted)."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

import src.cleanup as cleanup
import src.frame_store as fs
from src.cli import apply_temp_dir


def _session_dir(tmp_path, monkeypatch, of='target'):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    return Path(cleanup.session_stack_dir(str(tmp_path / of)))


def test_sweep_removes_only_old_originstack_files(tmp_path, monkeypatch):
    old = time.time() - 24 * 3600
    keep, gone = [], []
    sessions = _session_dir(tmp_path, monkeypatch)
    for p in [tmp_path / n for n in ('stack_rgb_abc.dat', 'stack_aligned_x.dat',
                                     'stack_rgb_compressed_abc_00000000.lz4',
                                     'stack_lum_compressed_abc_00000000.lz4',
                                     'originstack_master_123.dat')] + \
            [sessions / n for n in ('M42_stack.fits', 'M42_stack.jpg', 'M42_stack_config.toml',
                                    'M42_stack_coverage.fits')]:
        p.write_bytes(b'x' * 10)
        os.utime(p, (old, old))
        gone.append(p)
    fresh = tmp_path / 'stack_rgb_new.dat'
    fresh.write_bytes(b'x')                             # a run in progress
    other = tmp_path / 'holiday.jpg'
    other.write_bytes(b'x')
    os.utime(other, (old, old))                         # not ours
    keep += [fresh, other]
    n, freed = cleanup.sweep_orphans([str(tmp_path)], min_age_hours=6)
    assert n == len(gone) and freed == 10 * len(gone)
    assert not any(p.exists() for p in gone) and all(p.exists() for p in keep)
    assert not sessions.exists()                        # emptied: the folder goes too


def test_sweep_leaves_the_users_own_files_in_the_temp_dir(tmp_path):
    """--temp-dir can be a folder with the user's images in it. M31_stack.fits is a name
    people give a finished stack, and the sweep deleted it, its preview and a master."""
    old = time.time() - 30 * 24 * 3600
    mine = [tmp_path / n for n in ('M31_stack.fits', 'M31_stack.jpg', 'M31_stack_config.toml',
                                   'M31_stack_coverage.fits', 'master_flat.dat', 'master_1.dat')]
    for p in mine:
        p.write_bytes(b'x')
        os.utime(p, (old, old))
    assert cleanup.sweep_orphans([str(tmp_path)]) == (0, 0)
    assert all(p.exists() for p in mine)


def test_session_stack_dir_is_stable_and_private(tmp_path, monkeypatch):
    a = _session_dir(tmp_path, monkeypatch, 'a')
    assert a == _session_dir(tmp_path, monkeypatch, 'a')        # an interrupted run resumes
    assert a != _session_dir(tmp_path, monkeypatch, 'b')
    assert a.is_dir() and a.parent.parent == tmp_path
    cleanup.register(str(a / 'x_stack.fits'))                   # never written: the run failed
    cleanup.cleanup_now()
    assert not a.exists()


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _OtherRun:
    """A second process that takes the session folder of ``directory`` and waits."""

    def __init__(self, tmp_path, directory):
        code = ("import sys, tempfile; sys.path.insert(0, sys.argv[1]); tempfile.tempdir = sys.argv[2]\n"
                "import src.cleanup as c; print(c.session_stack_dir(sys.argv[3]), flush=True)\n"
                "sys.stdin.readline(); c.cleanup_now()")
        self.proc = subprocess.Popen([sys.executable, '-c', code, ROOT, str(tmp_path), str(directory)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.folder = Path(self.proc.stdout.readline().strip())

    def end(self, kill=False):
        if kill:
            self.proc.kill()
        self.proc.communicate('' if kill else '\n', timeout=60)


def test_two_runs_on_one_input_get_their_own_folders(tmp_path, monkeypatch):
    """Two at once shared <hash>/: the first to finish deleted the other's stacks, which
    then failed with FileNotFoundError on night1_stack.fits."""
    other = _OtherRun(tmp_path, tmp_path / 'target')
    try:
        mine = _session_dir(tmp_path, monkeypatch)
        assert mine != other.folder and mine.is_dir() and other.folder.is_dir()
        assert mine == _session_dir(tmp_path, monkeypatch)      # asked again: still ours
        old = time.time() - 24 * 3600
        for d in (mine, other.folder):
            (d / 'n1_stack.fits').write_bytes(b'x')
            os.utime(d / 'n1_stack.fits', (old, old))
        cleanup.sweep_orphans([str(tmp_path)])                  # the other one is still at work
        assert (other.folder / 'n1_stack.fits').exists() and not (mine / 'n1_stack.fits').exists()
    finally:
        cleanup.cleanup_now()
        other.end()
    assert not list((tmp_path / 'originstack_sessions').glob('*.lock'))


def test_a_killed_run_gives_its_folder_back(tmp_path, monkeypatch):
    other = _OtherRun(tmp_path, tmp_path / 'target')
    (other.folder / 'n1_stack_checkpoint').mkdir()
    other.end(kill=True)
    lock = Path(str(other.folder) + '.lock')
    assert lock.exists()
    cleanup.sweep_orphans([str(tmp_path)])                      # nobody holds it: swept
    assert not lock.exists()
    try:
        mine = _session_dir(tmp_path, monkeypatch)
        assert mine == other.folder and (mine / 'n1_stack_checkpoint').is_dir()     # so it resumes
    finally:
        cleanup.cleanup_now()


def test_session_folder_without_file_locks(tmp_path, monkeypatch):
    """The browser build has neither msvcrt nor fcntl."""
    monkeypatch.setattr(cleanup, 'msvcrt', None)
    monkeypatch.setattr(cleanup, 'fcntl', None)
    a = _session_dir(tmp_path, monkeypatch)
    assert a.is_dir() and a == _session_dir(tmp_path, monkeypatch)
    assert not list(a.parent.glob('*.lock'))


def test_a_checkpoint_keeps_the_session_folder(tmp_path, monkeypatch):
    a = _session_dir(tmp_path, monkeypatch)
    (a / 'n1_stack_checkpoint').mkdir()
    (a / 'n1_stack.fits').write_bytes(b'x')
    cleanup.register(str(a / 'n1_stack.fits'))
    cleanup.cleanup_now()
    assert [p.name for p in a.iterdir()] == ['n1_stack_checkpoint']


@pytest.mark.skipif(os.name != 'nt', reason='Windows refuses to delete an open file')
def test_windows_sweep_takes_any_age_but_never_an_open_file(tmp_path, monkeypatch):
    closed = tmp_path / 'stack_rgb_done.dat'
    closed.write_bytes(b'x')
    busy = tmp_path / 'stack_aligned_busy.dat'
    with open(busy, 'wb') as fh:          # another instance still running
        fh.write(b'x')
        fresh_stack = _session_dir(tmp_path, monkeypatch) / 'M42_stack.fits'   # closed, waiting for the combine
        fresh_stack.write_bytes(b'x')
        n, _ = cleanup.sweep_orphans([str(tmp_path)])
        assert n == 1 and not closed.exists() and busy.exists() and fresh_stack.exists()


def test_cleanup_now_closes_and_deletes_an_open_frame_store(tmp_path, monkeypatch):
    monkeypatch.setattr(fs.tempfile, 'tempdir', str(tmp_path))
    store = fs.FrameStore('disk')
    arr, path = store.create('stack_aligned_', 'float32', (4, 16, 16, 3))
    arr[:] = 1.0                                       # mapped and written, as mid-run
    assert os.path.exists(path)
    cleanup.cleanup_now()                              # the run failed: nobody called cleanup()
    assert not os.path.exists(path)


def test_temp_dir_applies_and_resets(tmp_path):
    system = tempfile.gettempdir()
    try:
        got = apply_temp_dir(str(tmp_path / 'big'))
        assert got == str(tmp_path / 'big') and os.path.isdir(got)
        assert tempfile.gettempdir() == got and os.environ.get('TEMP') == got
        store = fs.FrameStore('disk')
        _, path = store.create('stack_rgb_', 'float32', (2, 4, 4, 3))
        assert os.path.dirname(path) == got
        store.cleanup()
    finally:
        apply_temp_dir(None)
    assert tempfile.gettempdir() == system


def test_run_manager_records_output_and_cleans_up_after_a_failed_run(tmp_path, monkeypatch):
    from src import cli
    from src import desktop_control as dc
    leftover = tmp_path / 'leftover.dat'

    def boom(directory, output, args):
        leftover.write_bytes(b'x')
        cleanup.register(str(leftover))
        raise RuntimeError('disk full')
    monkeypatch.setattr(cli, 'process_directory', boom)
    rm = dc.RunManager()
    (tmp_path / 'lights').mkdir()
    rm._run(['-d', str(tmp_path / 'lights'), '-o', str(tmp_path / 'out.fits'),
             '--no-color-calibrate', '--offline'])
    assert rm.status == 'error'
    assert not leftover.exists()
    assert rm.last_output == os.path.abspath(str(tmp_path / 'out.fits'))


def test_failed_combine_really_keeps_the_per_session_stacks(tmp_path, monkeypatch):
    """The log says the per-session stacks are kept for a manual --merge; the
    end-of-run cleanup must not then delete them."""
    import argparse
    from unittest import mock

    from astropy.io import fits

    import src.cli as cli
    monkeypatch.setattr(cli.tempfile, 'tempdir', str(tmp_path / 'tmp'))
    os.makedirs(tmp_path / 'tmp')
    root = tmp_path / 'target'
    for i in range(2):
        (root / f'session{i}').mkdir(parents=True)
    users_own = tmp_path / 'tmp' / 'session0_stack.fits'     # same name as a per-session stack
    users_own.write_bytes(b'mine')

    def fake_stack_target(frames, output, args, masters, stats):
        hdu = fits.PrimaryHDU(np.zeros((3, 8, 8), np.float32))
        hdu.header['RAWSTACK'] = True
        hdu.header['NFRAMES'] = 5
        hdu.header['INTGTIME'] = 50.0
        hdu.writeto(output)
        return output

    light = mock.Mock(header={'NAXIS1': 8, 'NAXIS2': 8})
    args = argparse.Namespace(skip_step=[], hierarchical=True, mosaic=False,
                              combine_sessions=False, dry_run=False, health_check=False,
                              preset=None, verbose=False, stack_method='auto',
                              _explicit_cli_dests=set())
    with mock.patch.object(cli, 'discover_frames', return_value={
                'light': [light] * 5, 'dark': [], 'flat': [], 'bias': []}), \
         mock.patch.object(cli, '_load_calibration_dir', return_value={
                'dark': [], 'flat': [], 'bias': []}), \
         mock.patch.object(cli, 'group_lights_by_filter', side_effect=lambda lights: {'L': lights}), \
         mock.patch.object(cli, '_build_masters', return_value={}), \
         mock.patch.object(cli, 'stack_target', side_effect=fake_stack_target), \
         mock.patch('src.merge.merge_previous_stacks', side_effect=ValueError('no match')):
        with pytest.raises(ValueError):
            cli.process_directory(str(root), str(tmp_path / 'out.fits'), args)
    cleanup.cleanup_now()
    assert users_own.read_bytes() == b'mine'
    old = time.time() - 24 * 3600
    kept = sorted((tmp_path / 'tmp' / 'originstack_sessions').rglob('*_stack.fits'))
    for p in kept:
        os.utime(p, (old, old))
    cleanup.sweep_orphans([str(tmp_path / 'tmp')])           # the next day's run
    assert [p.name for p in kept if p.exists()] == ['session0_stack.fits', 'session1_stack.fits']
