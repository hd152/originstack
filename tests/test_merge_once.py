"""``--merge`` adds an earlier stack to a run exactly once.

``stack_target`` used to merge it into every stack it made: over two nights stacked
separately an 8-frame stack counted twice (NFRAMES 32 for 24 frames), and in a run split
by filter it went into every filter's stack, whatever it was shot through.
"""
import argparse
import os
from unittest import mock

import numpy as np
import pytest
from astropy.io import fits

import src.cli as cli
from src import mosaic
from src.merge import merge_previous_stacks
from tests.test_e2e import _create_synthetic_dataset, _stack
from tests.test_merge import _star_field


@pytest.fixture(autouse=True)
def _private_temp(tmp_path, monkeypatch):
    d = tmp_path / 'tmp'
    d.mkdir()
    monkeypatch.setattr(cli.tempfile, 'tempdir', str(d))


def _linear(path, filt=None, frames=8, seed=0, wcs=False, raw=True):
    rgb = _star_field(noise=5.0) + np.random.default_rng(100 + seed).normal(0, 3, (256, 320, 3))
    hdu = fits.PrimaryHDU(np.moveaxis(rgb.astype(np.float32), -1, 0))
    hdu.header.update({'RAWSTACK': raw, 'NFRAMES': frames, 'INTGTIME': 10.0 * frames})
    if filt:
        hdu.header['FILTER'] = filt
    if wcs:
        hdu.header.update({'CTYPE1': 'RA---TAN', 'CRVAL1': 10.0, 'CRPIX1': 160.0,
                           'CTYPE2': 'DEC--TAN', 'CRVAL2': 20.0, 'CRPIX2': 128.0})
    hdu.writeto(path)
    return str(path)


def _light(filt=None, seconds=10.0):
    hdr = {'NAXIS1': 8, 'NAXIS2': 8, 'EXPTIME': seconds}
    if filt:
        hdr['FILTER'] = filt
    return mock.Mock(header=hdr)


def _run(tmp_path, filters, merge, groups=None, **overrides):
    """process_directory over ``len(filters)`` sessions with a fake stack_target whose stacks
    carry those filters. Returns ``(output, {stack name: the args.merge it was made with})``."""
    root = tmp_path / 'target'
    root.mkdir()
    for i in range(len(filters)):
        (root / f'night{i}').mkdir()
    given, made = {}, iter(filters)

    def fake_stack_target(frames, output, args, masters, stats):
        given[os.path.basename(output)] = None if args._defer_phase4 else args.merge
        return _linear(output, next(made) if groups is None else None, seed=len(given))

    args = argparse.Namespace(**{**dict(
        skip_step=[], hierarchical=True, mosaic=False, combine_sessions=False, dry_run=False,
        health_check=False, preset=None, verbose=False, stack_method='auto', merge=merge,
        filter_combine=False, _explicit_cli_dests=set()), **overrides})
    out = str(tmp_path / 'final.fits')
    lights = [f for g in (groups or {}).values() for f in g] or [_light()] * 5
    with mock.patch.object(cli, 'discover_frames', return_value={
                'light': lights, 'dark': [], 'flat': [], 'bias': []}), \
         mock.patch.object(cli, '_load_calibration_dir',
                           return_value={'dark': [], 'flat': [], 'bias': []}), \
         mock.patch.object(cli, 'group_lights_by_filter', side_effect=lambda x: groups or {'x': x}), \
         mock.patch.object(cli, '_build_masters', return_value={}), \
         mock.patch.object(cli, 'stack_target', side_effect=fake_stack_target), \
         mock.patch.object(cli, '_postprocess_combined', side_effect=lambda img, eff, path: img), \
         mock.patch.object(cli, 'save_final_preview'):
        cli.process_directory(str(root), out, args)
    assert args.merge == merge              # the user's setting is as it was
    return out, given


def test_nights_stacked_separately_get_the_earlier_stack_once(tmp_path):
    old = _linear(tmp_path / 'old.fits', 'Clear', seed=50)
    out, _ = _run(tmp_path, ['Clear', 'Clear'], [old])
    hdr = fits.getheader(out)
    assert (hdr['NFRAMES'], hdr['INTGTIME'], hdr['RAWSTACK']) == (24, 240.0, True)
    assert hdr['FILTER'] == 'Clear'         # a later --merge finds the right filter by it


def test_stacks_without_a_filter_header(tmp_path):
    old = _linear(tmp_path / 'old.fits', seed=50)
    out, _ = _run(tmp_path, [None, None], [old])
    hdr = fits.getheader(out)
    assert hdr['NFRAMES'] == 24 and 'FILTER' not in hdr


def test_the_deeper_earlier_stack_is_not_the_reference(tmp_path):
    """Phase 4 takes the reference session's settings; an earlier stack has none here."""
    old = _linear(tmp_path / 'old.fits', frames=500, seed=50)
    night = _linear(tmp_path / 'n.fits', frames=5)
    _img, ref, info = cli._merge_stacks([night], str(tmp_path / 'o.fits'),
                                        argparse.Namespace(), [old])
    assert ref == night and info['total_frames'] == 505


def test_each_filters_combine_takes_its_own_earlier_stack(tmp_path, capsys):
    ha = _linear(tmp_path / 'old_ha.fits', 'H-alpha', seed=50)
    sii = _linear(tmp_path / 'old_sii.fits', 'SII', seed=51)
    _run(tmp_path, ['Ha', 'OIII', 'Ha'], [ha, sii])
    assert fits.getheader(tmp_path / 'final_ha.fits')['NFRAMES'] == 24
    assert fits.getheader(tmp_path / 'final_oiii.fits')['NFRAMES'] == 8
    assert 'old_sii.fits was shot through the filter' in capsys.readouterr().out


def test_filters_of_one_folder(tmp_path):
    ha = _linear(tmp_path / 'old_ha.fits', 'Ha', seed=50)
    plain = _linear(tmp_path / 'old.fits', seed=51)
    _, given = _run(tmp_path, ['only'], [ha, plain], hierarchical=False,
                    groups={'ha': [_light('Ha')] * 5, 'oiii': [_light('OIII')] * 5})
    assert given == {'final_ha.fits': [ha], 'final_oiii.fits': None}


def test_two_groups_of_one_filter_do_not_both_get_it(tmp_path):
    ha = _linear(tmp_path / 'old_ha.fits', 'Ha', seed=50)
    _, given = _run(tmp_path, ['only'], [ha], hierarchical=False, groups={
        'ha_g100': [_light('Ha', 10.0)] * 5, 'ha_g200': [_light('Ha', 60.0)] * 5})
    assert given == {'final_ha_g100.fits': None, 'final_ha_g200.fits': [ha]}


def test_a_mosaic_takes_an_earlier_stack_as_a_panel(tmp_path, capsys):
    old = _linear(tmp_path / 'old.fits', wcs=True, seed=50)
    unsolved = _linear(tmp_path / 'unsolved.fits', seed=51)
    calls = []

    def stitch(panels, output, args):
        calls.append([os.path.basename(p) for p in panels])
        return len(calls) == 2              # with the earlier stack it does not fit

    with mock.patch.object(mosaic, 'stitch_mosaic_panels', stitch), \
         mock.patch.object(cli, '_finish_mosaic') as finish:
        _run(tmp_path, [None, None], [old, unsolved], mosaic=True, plate_solve=True)
    nights = ['night0_stack.fits', 'night1_stack.fits']
    assert calls == [nights + ['old.fits'], nights]
    assert [os.path.basename(p) for p in finish.call_args[0][1]] == nights
    assert 'unsolved.fits is left out of the mosaic' in capsys.readouterr().out


def test_an_earlier_mosaics_empty_corner_is_not_sky(tmp_path):
    from src.wcs import WCS
    data = np.full((3, 64, 64), 1000.0, np.float32)
    data[:, :20, :20] = 0.0
    path = tmp_path / 'm.fits'
    fits.PrimaryHDU(data, fits.Header({'MOSAIC': True})).writeto(path)
    img, _ = mosaic._load_panel(str(path))
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval = ['RA---TAN', 'DEC--TAN'], [10.0, 20.0]
    w.wcs.crpix, w.wcs.cd = [32.0, 32.0], np.diag([-1e-4, 1e-4])
    shifted = WCS(naxis=2)
    shifted.wcs.ctype, shifted.wcs.crval = ['RA---TAN', 'DEC--TAN'], [10.0, 20.0]
    shifted.wcs.crpix, shifted.wcs.cd = [32.4, 32.4], np.diag([-1e-4, 1e-4])
    out, valid, _y, _x = mosaic._reproject(img, w, shifted, (64, 64))
    assert valid.any() and not valid[:18, :18].any()
    np.testing.assert_allclose(out[valid], 1000.0, rtol=1e-4)      # no ringing at its edge


@pytest.mark.parametrize('make, says', [
    (lambda p: str(p / 'gone.fits'), 'does not exist'),
    (lambda p: _linear(p / 'processed.fits', raw=False), 'not a linear stack'),
])
def test_an_unusable_file_stops_the_run_before_it_stacks(tmp_path, make, says):
    with pytest.raises(SystemExit, match=says):
        _run(tmp_path, [None, None], [make(tmp_path)])
    assert not list((tmp_path / 'tmp').rglob('*.fits'))


def test_a_named_stack_that_does_not_fit_is_an_error(tmp_path):
    ref = _star_field(noise=5.0)
    other = np.random.default_rng(3).normal(1000, 5, ref.shape).astype(np.float32)
    path = str(tmp_path / 'other.fits')
    fits.PrimaryHDU(np.moveaxis(other, -1, 0), fits.Header(
        {'RAWSTACK': True, 'NFRAMES': 5})).writeto(path)
    _, info = merge_previous_stacks(ref, 5, [path], skip_unusable=True)
    assert info['skipped'] == ['other.fits']
    with pytest.raises(ValueError):
        merge_previous_stacks(ref, 5, [path], skip_unusable=True, required=[path])


def test_a_stack_to_be_combined_later_is_not_merged_into(tmp_path):
    paths = _create_synthetic_dataset(str(tmp_path), n_lights=4)
    with mock.patch('src.merge.merge_previous_stacks', side_effect=RuntimeError('merged')) as merge:
        _stack(str(tmp_path), paths, 'a.fits', _defer_phase4=True, merge=['old.fits'])
        merge.assert_not_called()
        with pytest.raises(RuntimeError, match='merged'):
            _stack(str(tmp_path), paths, 'b.fits', merge=['old.fits'])


@pytest.mark.parametrize('calibrated', [(0, 1), (0,), (1,), ()])
def test_the_combined_stack_says_whose_colour_it_has(tmp_path, calibrated):
    """Its colour is the reference's (the deepest night). Without COLCAL, --from-stack calibrated
    the combined stack a second time; a reference that was never calibrated leaves no mark."""
    paths = [_linear(tmp_path / f'n{i}.fits', frames=16 - 8 * i, seed=i) for i in range(2)]
    for i in calibrated:
        with fits.open(paths[i], mode='update') as h:
            h[0].header.update({'COLCAL': True, 'COLCAL_R': 0.8 + i, 'COLCAL_G': 1.0, 'COLCAL_B': 1.2})
    out = str(tmp_path / 'both.fits')
    _, ref, info = cli._merge_stacks(paths, out, argparse.Namespace())
    assert ref == paths[0] and info is not None
    hdr = fits.getheader(out)
    if 0 not in calibrated:
        assert not [k for k in hdr if k.startswith('COLCAL')]
        return
    assert [hdr[f'COLCAL{c}'] for c in ('', '_R', '_G', '_B')] == [True, 0.8, 1.0, 1.2]
    # what --from-stack does with it: takes the scales, leaves the pixels alone
    from src.pipeline import prepare_linear_for_phase4
    args = argparse.Namespace(color_calibrate=True)
    img = np.ones((8, 8, 3), np.float32)
    prepare_linear_for_phase4(args, img, hdr)
    assert args._colcal_scales == (0.8, 1.0, 1.2) and (img == 1).all()
