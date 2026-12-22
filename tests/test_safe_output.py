"""The linear stack survives what comes after it: a crash in Phase 4 used to lose hours of
stacking (the FITS was written only afterwards), and a full disk during the write used to
destroy the earlier output it was replacing."""
import errno
import os
import threading
from unittest import mock

import numpy as np
import pytest
from astropy.io import fits

import src.pipeline as pl
from src.models import RunCancelled
from src.utils import atomic_path, write_fits
from tests.test_e2e import _create_synthetic_dataset, _load_hwc, _stack


def _hdu(value, n=64):
    return fits.PrimaryHDU(np.full((n, n), value, np.float32))


class _DiskFull:
    """An HDU whose write stops part-way, as on a full disk."""

    def writeto(self, path, overwrite=False):
        with open(path, 'wb') as fh:
            fh.write(b'SIMPLE  =' + b' ' * 2000)
        raise OSError(errno.ENOSPC, 'No space left on device')


def test_a_failed_write_keeps_the_earlier_file(tmp_path):
    out = tmp_path / 'm31.fits'
    write_fits(_hdu(1.0), str(out))
    before = out.read_bytes()
    with pytest.raises(OSError, match='No space left'):
        write_fits(_DiskFull(), str(out))
    assert out.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ['m31.fits']       # no half file left behind


@pytest.mark.parametrize('name', ['new.fits', 'new.fits.gz'])
def test_write_fits_writes_and_replaces(tmp_path, name):
    out = str(tmp_path / name)
    for value in (1.0, 2.0):
        write_fits(_hdu(value), out)
        assert (fits.getdata(out) == value).all()
    with open(out, 'rb') as fh:
        assert (fh.read(2) == b'\x1f\x8b') == name.endswith('.gz')    # still compressed by name
    assert os.listdir(tmp_path) == [name]


def test_a_viewer_that_blocks_the_replace_does_not_cost_the_file(tmp_path, monkeypatch):
    out = tmp_path / 'm31.fits'
    out.write_bytes(b'old')
    monkeypatch.setattr('src.utils.time.sleep', lambda s: None)
    monkeypatch.setattr('src.utils.os.replace', mock.Mock(side_effect=PermissionError('in use')))
    with atomic_path(str(out)) as tmp:                      # open, but deletion is allowed
        with open(tmp, 'wb') as fh:
            fh.write(b'new')
    assert out.read_bytes() == b'new'

    def locked(path, _real=os.remove):
        if path == str(out):
            raise PermissionError('in use')
        _real(path)
    monkeypatch.setattr('src.utils.os.remove', locked)
    with pytest.raises(PermissionError):                    # open and locked: refused, untouched
        with atomic_path(str(out)) as tmp:
            with open(tmp, 'wb') as fh:
                fh.write(b'newer')
    assert out.read_bytes() == b'new' and os.listdir(tmp_path) == ['m31.fits']


@pytest.fixture(scope='module')
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp('lights')
    return _create_synthetic_dataset(str(d), n_lights=4)


@pytest.fixture(scope='module')
def good(dataset, tmp_path_factory):
    d = tmp_path_factory.mktemp('good')
    _res, out, _stats = _stack(str(d), dataset)
    return out


def test_a_successful_run_leaves_no_extra_files(good):
    left = sorted(os.listdir(os.path.dirname(good)))
    assert not [n for n in left if 'linear' in n or 'checkpoint' in n or n.endswith('.tmp')], left


def test_a_crash_in_phase4_still_gives_the_linear_stack(dataset, good, tmp_path, capsys):
    (tmp_path / 'stacked.fits').write_bytes(b'an earlier output')
    with mock.patch.object(pl, 'postprocess_stack', side_effect=MemoryError('out of memory')):
        with pytest.raises(MemoryError):                    # still reported as a failure
            _stack(str(tmp_path), dataset)
    out = str(tmp_path / 'stacked.fits')
    np.testing.assert_array_equal(_load_hwc(out), _load_hwc(good))
    a, b = fits.getheader(out), fits.getheader(good)
    timing = {'DATE', 'PROCTIME', 'QUALTIME', 'REGTIME', 'STKTIME', 'PEAKMEM', 'POSTTIME'}
    assert set(b) - set(a) <= timing                        # --from-stack and --merge read these
    assert {k for k in a if k in b and k not in timing and k not in ('COMMENT', 'HISTORY')
            and a[k] != b[k]} == set()
    assert a['RAWSTACK'] and a['NFRAMES'] == b['NFRAMES']
    said = capsys.readouterr().out
    assert 'The finished linear stack is saved' in said and '--from-stack' in said


def test_a_failed_final_write_keeps_both_stacks(dataset, good, tmp_path, monkeypatch):
    """The old output is locked: it stays, and the new stack is kept beside the checkpoint."""
    out = tmp_path / 'stacked.fits'
    out.write_bytes(b'an earlier output')
    real = pl.write_fits

    def refuse(hdu, path):
        if path == str(out):
            raise PermissionError('in use')
        real(hdu, path)
    monkeypatch.setattr(pl, 'write_fits', refuse)
    monkeypatch.setattr(pl, '_replace_file', mock.Mock(side_effect=PermissionError('in use')))
    with pytest.raises(PermissionError):
        _stack(str(tmp_path), dataset)
    assert out.read_bytes() == b'an earlier output'
    kept = tmp_path / 'stacked_checkpoint' / 'linear_stack.fits'
    np.testing.assert_array_equal(_load_hwc(str(kept)), _load_hwc(good))


def test_cancel_in_phase4_leaves_an_earlier_output_alone(dataset, tmp_path):
    out = tmp_path / 'stacked.fits'
    out.write_bytes(b'an earlier output')
    ev = threading.Event()

    def cancelled(*a, **k):
        assert (tmp_path / 'stacked_checkpoint' / 'linear_stack.fits').exists()
        raise RunCancelled('cancelled')
    with mock.patch.object(pl, 'postprocess_stack', side_effect=cancelled):
        with pytest.raises(RunCancelled):
            _stack(str(tmp_path), dataset, _cancel_event=ev)
    assert out.read_bytes() == b'an earlier output'
    assert not (tmp_path / 'stacked_checkpoint' / 'linear_stack.fits').exists()


def test_an_old_safety_copy_is_never_taken_for_this_runs_stack(dataset, tmp_path):
    ck = tmp_path / 'stacked_checkpoint'
    ck.mkdir()
    write_fits(_hdu(7.0), str(ck / 'linear_stack.fits'))    # a killed run left it
    with mock.patch.object(pl, 'execute_frame_processing', side_effect=ValueError('bad frame')):
        with pytest.raises(ValueError):
            _stack(str(tmp_path), dataset)
    assert not (tmp_path / 'stacked.fits').exists()


def test_the_safety_copy_is_not_stacked_as_a_light(dataset, good, tmp_path):
    from src.frame_discovery import discover_frames
    d = tmp_path / 'out_checkpoint'
    d.mkdir()
    write_fits(fits.open(good)[0], str(d / 'linear_stack.fits'))
    assert not discover_frames(str(d))['light']
