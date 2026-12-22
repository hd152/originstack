"""A multi-session run where only one session gives a stack (the other nights were clouded out)
must still write that stack to the output, and a run that gives none must fail: the first used
to delete its only stack with the temp files, and both ended in "All processing complete"."""
import argparse
import os
from unittest import mock

import numpy as np
import pytest
from astropy.io import fits

import src.cleanup as cleanup
import src.cli as cli
from src import net_query
from tests.test_e2e import _create_synthetic_dataset


@pytest.fixture(autouse=True)
def _private_temp(tmp_path, monkeypatch):
    (tmp_path / 'tmp').mkdir()
    monkeypatch.setattr(cli.tempfile, 'tempdir', str(tmp_path / 'tmp'))
    yield
    cleanup.cleanup_now()
    cli.apply_temp_dir(None)            # --temp-dir and --offline are process-wide switches:
    net_query.set_offline(False)        # left on, they failed the tests after this one


def _linear_stack(path, name, n=5):
    hdu = fits.PrimaryHDU(np.full((3, 8, 8), float(len(name)), np.float32))
    hdu.header['RAWSTACK'] = True
    hdu.header['NFRAMES'] = n
    hdu.header['INTGTIME'] = 50.0
    hdu.header['OBJECT'] = name
    hdu.writeto(path, overwrite=True)
    return path


def _run(tmp_path, sessions, good, filters=None, **overrides):
    """process_directory over ``sessions`` with a stacker that gives a stack only for ``good``;
    Phase 4 is a marker, so the test sees it ran once on the right stack."""
    root = tmp_path / 'target'
    for s in sessions:
        (root / s).mkdir(parents=True)
    post = []

    def fake_stack_target(frames, output, args, masters, stats):
        name = os.path.basename(args._input_directory)
        if name not in good:
            return None
        fits.PrimaryHDU(np.ones((8, 8), np.int16)).writeto(output[:-5] + '_coverage.fits')
        return _linear_stack(output, name)

    light = mock.Mock(header={'NAXIS1': 8, 'NAXIS2': 8})
    args = argparse.Namespace(**{**dict(
        skip_step=[], hierarchical=True, mosaic=False, combine_sessions=False, dry_run=False,
        health_check=False, preset=None, verbose=False, stack_method='auto',
        _explicit_cli_dests=set()), **overrides})
    out = str(tmp_path / 'final.fits')
    with mock.patch.object(cli, 'discover_frames', return_value={
                'light': [light] * 5, 'dark': [], 'flat': [], 'bias': []}), \
         mock.patch.object(cli, '_load_calibration_dir',
                           return_value={'dark': [], 'flat': [], 'bias': []}), \
         mock.patch.object(cli, 'group_lights_by_filter',
                           side_effect=lambda lights: filters or {'x': lights}), \
         mock.patch.object(cli, '_build_masters', return_value={}), \
         mock.patch.object(cli, 'stack_target', side_effect=fake_stack_target), \
         mock.patch.object(cli, '_postprocess_combined',
                           side_effect=lambda img, eff, path: post.append(path) or img), \
         mock.patch.object(cli, 'save_final_preview'):
        cli.process_directory(str(root), out, args)
    return out, post


@pytest.mark.parametrize('mosaic', [False, True])
def test_the_only_good_session_becomes_the_output(tmp_path, capsys, mosaic):
    out, post = _run(tmp_path, ['night1', 'night2'], good={'night1'}, mosaic=mosaic)
    hdr = fits.getheader(out)
    # its own header, whole: --merge refuses a stack without NFRAMES
    assert (hdr['RAWSTACK'], hdr['NFRAMES'], hdr['INTGTIME'], hdr['OBJECT']) == (True, 5, 50.0, 'night1')
    assert (fits.getdata(out) == 6.0).all()
    assert os.path.exists(tmp_path / 'final_coverage.fits')     # --from-stack reads it
    assert post == [out]
    said = capsys.readouterr().out
    assert '1 of 2 sessions gave no stack and are left out: night2' in said


def test_two_good_sessions_still_combine_and_name_the_third(tmp_path, capsys):
    with mock.patch.object(cli, '_combine_stacks') as combine:
        _run(tmp_path, ['night1', 'night2', 'night3'], good={'night1', 'night3'})
    assert [os.path.basename(p) for p in combine.call_args[0][0]] == [
        'night1_stack.fits', 'night3_stack.fits']
    assert 'left out: night2' in capsys.readouterr().out


@pytest.mark.parametrize('sessions, extra', [
    (['night1', 'night2'], {}),                             # one stack per session
    (['night1'], {}),                                       # a single folder
    (['night1', 'night2'], {'combine_sessions': True}),     # pooled
])
def test_no_stack_at_all_is_a_failure(tmp_path, capsys, sessions, extra):
    with pytest.raises(SystemExit, match='No stack was made') as e:
        _run(tmp_path, sessions, good=(), **extra)
    assert e.value.code != 0 and 'night1' in str(e.value)
    assert 'All processing complete' not in capsys.readouterr().out
    assert not list(tmp_path.glob('final*'))


def test_no_stack_from_any_filter_is_a_failure(tmp_path):
    light = mock.Mock(header={'NAXIS1': 8, 'NAXIS2': 8})
    with pytest.raises(SystemExit, match='No stack was made'):
        _run(tmp_path, ['night1', 'night2'], good=(), filters={'ha': [light], 'oiii': [light]})


@pytest.mark.parametrize('mode', ['dry_run', 'health_check'])
def test_dry_run_and_health_check_are_not_failures(tmp_path, mode):
    with mock.patch.object(cli, 'run_health_check'):
        _run(tmp_path, ['night1', 'night2'], good=(), **{mode: True})


def test_hierarchical_over_one_session_writes_the_output(tmp_path):
    """--hierarchical on a folder with one session wrote only a temp file, deleted at exit."""
    out, _post = _run(tmp_path, ['night1'], good={'night1'})
    assert fits.getheader(out)['OBJECT'] == 'night1'


def test_a_real_run_with_one_clouded_night(tmp_path, capsys):
    """End to end: night 2 holds no stars, so its every frame is rejected."""
    root = tmp_path / 'target'
    for i, night in enumerate(('night1', 'night2')):
        (root / night).mkdir(parents=True)
        paths = _create_synthetic_dataset(str(root / night), n_lights=4)
        if i:
            rng = np.random.default_rng(1)
            for p in paths['light']:
                with fits.open(p, mode='update') as hdul:
                    hdul[0].data[:] = rng.normal(1000, 0.5, hdul[0].data.shape)
    out = tmp_path / 'final.fits'
    args = cli.parse_args(['-d', str(root), '-o', str(out), '--hierarchical', '--offline',
                           '-j', '1', '--no-color-calibrate', '--temp-dir', str(tmp_path / 'tmp')])
    cli.apply_post_parse_setup(args)
    cli.process_directory(args.directory, args.output, args)
    assert 'left out: night2' in capsys.readouterr().out
    hdr = fits.getheader(out)
    assert hdr['RAWSTACK'] and hdr['NFRAMES'] >= 3
    assert out.with_suffix('.jpg').exists()
