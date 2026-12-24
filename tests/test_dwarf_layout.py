"""DWARF mini sessions as the scope's files come (a real NGC 869 session, 2026-09-03):
the raw subs, the scope's own stack beside them, and a calibration library in
``calibration/{bias,dark,flat}`` whose headers hold only the frame size, with exposure,
gain, temperature and stack count in the file names."""
import argparse
import os

import numpy as np
import pytest
from astropy.io import fits

from src import frame_discovery as fd
from src.cli import _load_calibration_dir, _split_off_calibration_dirs


def _dwarf(**kw):
    h = {'ORIGIN': 'DWARFLAB', 'TELESCOP': 'DWARF mini', 'INSTRUME': 'DWARF mini',
         'CAMERA': 'TELE', 'GAIN': 60, 'EXPTIME': 30.0, 'DET-TEMP': 31, 'BAYERPAT': 'RGGB'}
    h.update(kw)
    return h


def _write(path, shape=(8, 8), **keys):
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(np.full(shape, 200, np.uint16))
    for k, v in keys.items():
        hdu.header[k] = v
    hdu.writeto(path)


def _session(root):
    """The NGC 869 layout, with tiny frames."""
    for i in range(3):
        _write(root / 'raw' / f'NGC 869_30s60_Astro_20260903-0139{i}1613_31C.fits', **_dwarf())
    _write(root / 'onboard_stack' / 'stacked-16_NGC 869_30s60_Astro_20260903-013842468.fits',
           shape=(3, 8, 8), **_dwarf(EXPTIME=1350.0))
    cal = root / 'calibration'
    _write(cal / 'bias' / 'bias_gain_2_bin_1.fits', BAYERPAT='RGGB')
    _write(cal / 'dark' / 'dark_exp_30.000000_gain_60_bin_1_31C_stack_20.fits', BAYERPAT='RGGB')
    _write(cal / 'dark' / 'dark_exp_30.000000_gain_60_bin_1_32C_stack_1.fits', BAYERPAT='RGGB')
    _write(cal / 'flat' / 'flat_gain_2_bin_1_ir_1.fits', BAYERPAT='RGGB')
    return cal


# ── A: the scope's own stack is not a light ──────────────────────────────────

def test_dwarf_onboard_stack_is_skipped():
    name = 'stacked-16_ngc 869_30s60_astro_20260903-013842468.fits'
    assert fd.classify_frame(name, _dwarf(NAXIS=3)) == 'skip'
    assert fd.classify_frame('x.fits', _dwarf(NAXIS=3)) == 'skip'        # a cube, renamed
    assert fd.classify_frame('stacked-16_x.fits', _dwarf(NAXIS=2)) == 'skip'
    # the raw subs, including the ones the scope names failed_*, stay lights
    assert fd.classify_frame('ngc 869_30s60_astro_20260903-013911613_31c.fits', _dwarf(NAXIS=2)) == 'light'
    assert fd.classify_frame('failed_ngc 869_30s60.fits', _dwarf(NAXIS=2)) == 'light'
    # another camera's file called stacked*: unchanged
    assert fd.classify_frame('stacked_0001.fits', {'NAXIS': 2, 'TELESCOP': 'Dwarfstar 80'}) == 'light'


# ── B: the calibration library ───────────────────────────────────────────────

def test_dwarf_calibration_names_fill_the_header():
    h = {}
    fd._merge_dwarf_calibration_name('c/dark_exp_30.000000_gain_60_bin_1_31C_stack_20.fits', h)
    assert h == {'EXPTIME': 30.0, 'GAIN': 60, 'XBINNING': 1, 'YBINNING': 1,
                 'CCD-TEMP': 31.0, 'NCOMBINE': 20}
    h = {}
    fd._merge_dwarf_calibration_name('c/bias_gain_2_bin_1.fits', h)
    assert h['EXPTIME'] == 0.0 and h['GAIN'] == 2
    h = {}
    fd._merge_dwarf_calibration_name('c/flat_gain_2_bin_1_ir_1.fits', h)
    assert h['GAIN'] == 2 and 'EXPTIME' not in h
    assert h['DWARFIR'] == 1 and h['FILTER'] == 'Astro'
    h = {}
    fd._merge_dwarf_calibration_name('c/flat_gain_2_bin_1_ir_2.fits', h)
    assert h['DWARFIR'] == 2 and h['FILTER'] == 'HO'                     # as the lights write it
    h = {}
    fd._merge_dwarf_calibration_name('c/flat_gain_2_bin_1_ir_7.fits', h)
    assert h['DWARFIR'] == 7 and 'FILTER' not in h                       # position unknown
    h = {'GAIN': 0}                                                        # never overwrites
    fd._merge_dwarf_calibration_name('c/dark_exp_30_gain_60_bin_1_31C.fits', h)
    assert h['GAIN'] == 0 and h['EXPTIME'] == 30.0
    h = {}
    fd._merge_dwarf_calibration_name('c/Dark_0001.fits', h)
    assert h == {}


def test_det_temp_and_gain_zero_are_read():
    f = fd.FrameInfo(path='x', type='light', header={'GAIN': 0, 'DET-TEMP': 22})
    assert fd._frame_iso(f) == 0                 # `or` used to turn GAIN 0 into None
    assert fd._frame_temp(f) == 22.0
    h = {'DET-TEMP': 31}
    fd._backfill_temperature(h)
    assert h['CCD-TEMP'] == 31.0
    h = {'DET-TEMP': 31, 'CCD-TEMP': 5}
    fd._backfill_temperature(h)
    assert h['CCD-TEMP'] == 5


def test_calibration_tree_types_by_folder(tmp_path):
    cal = _session(tmp_path)
    _write(cal / 'dark' / '0001.fits', BAYERPAT='RGGB')     # a file that names no type
    got = fd.discover_calibration_tree(str(cal))
    assert len(got['dark']) == 3 and len(got['bias']) == 1 and len(got['flat']) == 1
    d20 = next(f for f in got['dark'] if 'stack_20' in f.path)
    assert d20.header['EXPTIME'] == 30.0 and d20.header['GAIN'] == 60
    assert d20.header['CCD-TEMP'] == 31.0 and d20.header['NCOMBINE'] == 20
    assert fd.is_calibration_dir(str(cal))
    assert not fd.is_calibration_dir(str(tmp_path / 'raw'))


def test_dwarf_session_layout_is_one_session_with_a_library(tmp_path, capsys):
    cal = _session(tmp_path)
    args = argparse.Namespace(cal_dir=None)
    subdirs = [str(tmp_path / d) for d in ('raw', 'onboard_stack', 'calibration')]
    sessions = _split_off_calibration_dirs(subdirs, args, root_has_lights=False)
    assert sessions == [str(tmp_path / 'raw')]
    assert args._auto_cal_dirs == [str(cal)]
    out = capsys.readouterr().out
    assert 'Calibration folder(s): calibration' in out and 'Not a session' in out
    assert 'onboard_stack' in out
    extra = _load_calibration_dir(args)
    assert (len(extra['dark']), len(extra['flat']), len(extra['bias'])) == (2, 1, 1)
    # the raw subs: three lights, the onboard stack not among them
    assert len(fd.discover_frames(str(tmp_path / 'raw'))['light']) == 3
    assert fd.discover_frames(str(tmp_path / 'onboard_stack'))['light'] == []


def test_a_darks_only_subfolder_joins_the_library(tmp_path):
    for s in ('night1', 'night2'):
        _write(tmp_path / s / 'Light_001.fits', IMAGETYP='Light', EXPTIME=10.0)
    _write(tmp_path / 'Library' / 'Dark_001.fits', IMAGETYP='Dark', EXPTIME=10.0)
    args = argparse.Namespace(cal_dir=None)
    subdirs = [str(tmp_path / s) for s in ('night1', 'night2', 'Library')]
    sessions = _split_off_calibration_dirs(subdirs, args, root_has_lights=False)
    assert sessions == [str(tmp_path / 'night1'), str(tmp_path / 'night2')]
    assert args._auto_cal_dirs == [str(tmp_path / 'Library')]


def test_root_with_lights_keeps_its_subfolders_but_uses_a_calibration_folder(tmp_path):
    _write(tmp_path / 'Light_001.fits', IMAGETYP='Light')
    _write(tmp_path / 'calibration' / 'darks' / 'Dark_001.fits', IMAGETYP='Dark')
    (tmp_path / 'notes').mkdir()
    args = argparse.Namespace(cal_dir=None)
    subdirs = [str(tmp_path / 'calibration'), str(tmp_path / 'notes')]
    assert _split_off_calibration_dirs(subdirs, args, root_has_lights=True) == [str(tmp_path / 'notes')]
    assert len(_load_calibration_dir(args)['dark']) == 1


def test_auto_calibration_dirs_are_in_the_fingerprint():
    from src.checkpoint import stack_fingerprint
    from src.cli import parse_args
    args = parse_args(['-d', 'x', '-o', 'y.fits'])
    args._auto_cal_dirs = ['a/calibration']
    p1 = stack_fingerprint(args, [])['p1']
    args._auto_cal_dirs = []
    assert stack_fingerprint(args, [])['p1'] != p1


# ── review fixes: photometry gain, noise-model profile ───────────────────────

def test_photometry_does_not_take_a_dwarf_gain_setting_as_e_per_adu():
    from src.photometry import _read_gain
    assert _read_gain(_dwarf(GAIN=60)) is None
    assert _read_gain(_dwarf(GAIN=60, EGAIN=1.25)) == pytest.approx(1.25)
    args = argparse.Namespace(_camera={'model': 'X', 'setting': 'gain', 'gain': None})
    assert _read_gain({'GAIN': 60}, args) is None
    assert _read_gain({'GAIN': 1.5}) == pytest.approx(1.5)       # other cameras: unchanged


def test_noise_model_ignores_a_profile_the_session_did_not_match():
    from src.pipeline import _raw_gain_for_noise_model
    # a DWARF mini mode the profile rejected (binned): no pedestal from the profile
    args = argparse.Namespace(_camera={'model': 'DWARFminiTele', 'iso': 0, 'gain': None,
                                       'profiled': False, 'label': 'DWARFminiTele'})
    assert _raw_gain_for_noise_model(args, [], {}) == (None, None, None)


# ── second review ────────────────────────────────────────────────────────────

def test_a_session_with_its_own_calibration_subfolders_stays_a_session(tmp_path):
    # night1/ holds its lights beside darks/ and flats/: a session, not a library
    _write(tmp_path / 'night1' / 'Light_001.fits', IMAGETYP='Light')
    _write(tmp_path / 'night1' / 'darks' / 'Dark_001.fits', IMAGETYP='Dark')
    _write(tmp_path / 'night1' / 'flats' / 'Flat_001.fits', IMAGETYP='Flat')
    assert not fd.is_calibration_dir(str(tmp_path / 'night1'))
    args = argparse.Namespace(cal_dir=None)
    assert _split_off_calibration_dirs([str(tmp_path / 'night1')], args,
                                       root_has_lights=False) == [str(tmp_path / 'night1')]
    assert args._auto_cal_dirs == []


def test_the_same_library_through_cal_dir_and_discovery_loads_once(tmp_path, monkeypatch):
    cal = _session(tmp_path)
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(cal_dir='calibration/flat', _auto_cal_dirs=[str(cal)])
    extra = _load_calibration_dir(args)
    assert len(extra['flat']) == 1 and len(extra['dark']) == 2


def _fi(path, **h):
    return fd.FrameInfo(path=path, type='bias', header=h)


def test_bias_matches_the_lights_size_binning_and_setting():
    lights = [_fi('l1', NAXIS1=1920, NAXIS2=1080, XBINNING=1, GAIN=60)]
    bias = [_fi('b1', NAXIS1=1920, NAXIS2=1080, XBINNING=1, GAIN=2),
            _fi('b2', NAXIS1=960, NAXIS2=540, XBINNING=2, GAIN=2),
            _fi('b3', NAXIS1=1920, NAXIS2=1080, XBINNING=1, GAIN=60)]
    assert [b.path for b in fd.select_matching_bias(lights, bias)] == ['b3']
    # no bias at the lights' setting: the commonest of the right size
    assert [b.path for b in fd.select_matching_bias(lights, bias[:2])] == ['b1']
    # nothing to choose between: unchanged
    assert fd.select_matching_bias(lights, bias[:1]) == bias[:1]


def test_library_masters_are_weighted_by_their_frame_count(tmp_path):
    from src.io_fits import make_master
    a, b = tmp_path / 'dark_stack_20.fits', tmp_path / 'dark_stack_1.fits'
    fits.PrimaryHDU(np.full((4, 4), 100, np.float32)).writeto(a)
    fits.PrimaryHDU(np.full((4, 4), 121, np.float32)).writeto(b)
    # the DWARF names: '..._stack_20' and '..._stack_1' (NCOMBINE 20 and 1)
    frames = [fd.FrameInfo(str(a), 'dark', {'NCOMBINE': 20}),
              fd.FrameInfo(str(b), 'dark', {'NCOMBINE': 1})]
    assert np.allclose(make_master(frames, 'median'), 101.0)           # (20*100 + 121) / 21
    plain = [fd.FrameInfo(str(a), 'dark', {}), fd.FrameInfo(str(b), 'dark', {})]
    assert np.allclose(make_master(plain, 'median'), 110.5)            # as before
    # a raw frame (no NCOMBINE) among masters keeps the requested method (its rejection)
    mixed = [fd.FrameInfo(str(a), 'dark', {'NCOMBINE': 20}), fd.FrameInfo(str(b), 'dark', {})]
    assert np.allclose(make_master(mixed, 'median'), 110.5)


def test_dark_temperature_model_weights_deeper_masters(tmp_path):
    from src.dark_temp_model import build_dark_temperature_model
    frames = []
    # truth: 100 + 2 (t - 30); the one-frame darks are 6 ADU off, the 20-frame ones exact
    for i, (t, n, off) in enumerate([(30, 20, 0), (31, 20, 0), (32, 20, 0),
                                     (30, 1, 6), (31, 1, -6), (32, 1, 6)]):
        p = tmp_path / f'd{i}.fits'
        fits.PrimaryHDU(np.full((4, 4), 100 + 2 * (t - 30) + off, np.float32)).writeto(p)
        frames.append(fd.FrameInfo(str(p), 'dark', {'CCD-TEMP': t, 'EXPTIME': 30.0, 'NCOMBINE': n}))
    m = build_dark_temperature_model(frames, degree=2, light_exposure=30.0)
    c = m['coeffs'][:, 0, 0]
    at31 = c[0] + c[1] * 31 + c[2] * 31 ** 2
    assert abs(at31 - 102.0) < 0.3                                     # unweighted: ~100.0


def test_flats_of_several_filters_are_never_averaged():
    lights = [fd.FrameInfo('l', 'light', {'FILTER': 'Astro', 'NAXIS1': 8, 'NAXIS2': 8})]
    flats = [fd.FrameInfo('f1', 'flat', {'FILTER': 'Astro', 'NAXIS1': 8, 'NAXIS2': 8}),
             fd.FrameInfo('f2', 'flat', {'FILTER': 'Duo-Band', 'NAXIS1': 8, 'NAXIS2': 8})]
    assert [f.path for f in fd.select_matching_flats(lights, flats)] == ['f1']
    # neither matches: none, rather than an average of two filters
    other = [fd.FrameInfo('l', 'light', {'FILTER': 'VIS', 'NAXIS1': 8, 'NAXIS2': 8})]
    assert fd.select_matching_flats(other, flats) == []


def test_duo_band_lights_take_the_ir_2_flat():
    # DWARF mini firmware 1.1.5.19 writes FILTER = 'HO' on Duo-Band lights and 'Astro' on
    # Astro ones; the library's flats carry the filter only as 'ir_N' in their names
    flats = []
    for ir in (1, 2):
        h = {'NAXIS1': 1920, 'NAXIS2': 1080}
        fd._merge_dwarf_calibration_name(f'c/flat_gain_2_bin_1_ir_{ir}.fits', h)
        flats.append(fd.FrameInfo(f'ir_{ir}', 'flat', h))
    for light_filter, want in (('HO', 'ir_2'), ('Astro', 'ir_1')):
        lights = [fd.FrameInfo('l', 'light', {'FILTER': light_filter, 'NAXIS1': 1920,
                                              'NAXIS2': 1080})]
        assert [f.path for f in fd.select_matching_flats(lights, flats)] == [want]
    assert fd.is_nebula_filter('HO') and not fd.is_nebula_filter('Astro')


def test_session_scan_is_cancellable_and_reports_progress(tmp_path):
    import threading

    from src.models import RunCancelled
    for s in ('a', 'b'):
        _write(tmp_path / s / 'Light_001.fits', IMAGETYP='Light')
    seen = []
    fd.scan_session_tree([str(tmp_path / 'a'), str(tmp_path / 'b')], False,
                         progress=lambda d, t: seen.append((d, t)))
    assert seen == [(0, 2), (1, 2), (2, 2)]
    ev = threading.Event()
    ev.set()
    with pytest.raises(RunCancelled):
        fd.scan_session_tree([str(tmp_path / 'a')], False, cancel_event=ev)


def test_older_checkpoints_still_match_without_the_new_key():
    from src.checkpoint import _changed
    saved = {'auto': 'True'}
    assert _changed(saved, {'auto': 'True', '_auto_cal_dirs': '[]'}) == []
    assert _changed(saved, {'auto': 'True', '_auto_cal_dirs': "['x/calibration']"}) == ['_auto_cal_dirs']


def test_desktop_scan_counts_the_library_and_finds_the_session(tmp_path):
    pytest.importorskip('PySide6')
    import os
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from src.qt_app.form_model import FormModel
    _session(tmp_path)
    fm = FormModel.__new__(FormModel)
    calls = {}
    fm._find_previous = lambda d, n: []
    try:
        fm._scan(str(tmp_path))
    except Exception as e:      # a FormModel built without __init__ may lack Qt state
        calls['err'] = e
    counts = getattr(fm, 'frame_counts', {})
    if 'err' in calls and not counts:
        pytest.skip(f"FormModel needs its Qt state: {calls['err']!r}")
    assert counts.get('light') == 3 and counts.get('dark') == 2
    assert counts.get('flat') == 1 and counts.get('bias') == 1


# ── third review ─────────────────────────────────────────────────────────────

def test_settings_compare_as_numbers_and_unrecorded_ones_stay():
    lights = [_fi('l', GAIN=100)]
    bias = [_fi('b1', GAIN=100.0), _fi('b2', GAIN=100), _fi('b3'), _fi('b4', GAIN=2)]
    assert [b.path for b in fd.select_matching_bias(lights, bias)] == ['b1', 'b2', 'b3']
    assert fd.select_by_setting(lights, bias[:3]) == bias[:3]          # one setting: as is


def test_darks_at_another_gain_stay_out_of_the_temperature_model(tmp_path, monkeypatch):
    from src import cli
    seen = {}

    def fake_model(frames, **kw):
        seen['gains'] = sorted({f.header['GAIN'] for f in frames})
        return None
    monkeypatch.setattr('src.dark_temp_model.build_dark_temperature_model', fake_model)
    lights = [fd.FrameInfo('l', 'light', {'GAIN': 60, 'CCD-TEMP': 31, 'EXPTIME': 30.0})]
    darks = [fd.FrameInfo(f'd{i}', 'dark', {'GAIN': g, 'CCD-TEMP': t, 'EXPTIME': 30.0})
             for i, (g, t) in enumerate([(60, 25), (60, 31), (60, 33), (2, 18), (2, 20)])]
    args = argparse.Namespace(dark_temp_model=True, auto=False, master_method='median',
                              _explicit_cli_dests=set())
    try:
        cli._build_masters({'light': lights, 'dark': darks, 'flat': [], 'bias': []},
                           cli.ProcessingStats(), args)
    except Exception:
        pass                    # the fake frames have no pixels; the model call is what counts
    assert seen.get('gains') == [60]


def test_a_neutral_master_in_a_type_folder_is_kept(tmp_path):
    _write(tmp_path / 'calibration' / 'bias' / 'MasterOffset.fits', NCOMBINE=50)
    got = fd.discover_calibration_tree(str(tmp_path / 'calibration'))
    assert [os.path.basename(f.path) for f in got['bias']] == ['MasterOffset.fits']
    # outside a type folder it is still another program's stack
    assert fd.classify_frame('MasterOffset.fits', {'NCOMBINE': 50}) == 'skip'


def test_type_folders_beside_lights_in_the_root_are_calibration(tmp_path):
    _write(tmp_path / 'Light_001.fits', IMAGETYP='Light')
    _write(tmp_path / 'darks' / '0001.fits')
    args = argparse.Namespace(cal_dir=None)
    assert _split_off_calibration_dirs([str(tmp_path / 'darks')], args, root_has_lights=True) == []
    assert args._auto_cal_dirs == [str(tmp_path / 'darks')]
    assert len(_load_calibration_dir(args)['dark']) == 1          # typed by its folder


def test_rgb_lights_from_other_software_naming_a_dwarf_stay_lights():
    other = {'TELESCOP': 'DWARF II', 'NAXIS': 3}
    assert fd.classify_frame('light_0001.fits', other) == 'light'
    assert fd.classify_frame('stacked-16_x.fits', other) == 'skip'
    assert fd.classify_frame('light_0001.fits', _dwarf(NAXIS=3)) == 'skip'   # the scope's own


def test_a_crop_mode_keeps_the_profile_pedestal():
    from src import camera_profile as cp
    from src.pipeline import _raw_gain_for_noise_model
    args = argparse.Namespace()
    hdr = _dwarf(GAIN=0, NAXIS1=1600, NAXIS2=900, XBINNING=1, YBINNING=1)
    info = cp.resolve_camera([type('F', (), {'header': hdr, 'path': 'x'})()], args)
    assert not info['profiled'] and info['crop_mode'] and info['gain'] is None
    seen = {}
    import src.camera_profile as cpm
    orig = cpm.measure_raw_gain
    try:
        cpm.measure_raw_gain = lambda paths, pattern, ped, **k: seen.update(ped=ped) or None
        _raw_gain_for_noise_model(args, [], {})
    finally:
        cpm.measure_raw_gain = orig
    assert seen['ped'] == pytest.approx(200.0)
    binned = _dwarf(GAIN=0, NAXIS1=960, NAXIS2=540, XBINNING=2, YBINNING=2)
    assert not cp.resolve_camera([type('F', (), {'header': binned, 'path': 'x'})()], args)['crop_mode']


def test_discovery_reads_each_folder_once_per_run(tmp_path, monkeypatch):
    from src import cli
    calls = []
    real = cli.discover_frames
    monkeypatch.setattr(cli, 'discover_frames', lambda d, **k: calls.append(d) or real(d, **k))
    monkeypatch.setattr(cli, '_DISCOVERY_CACHE', {})
    _write(tmp_path / 's' / 'Light_001.fits', IMAGETYP='Light')
    for _ in range(3):
        cli._discover(str(tmp_path / 's'))
    assert len(calls) == 1


# ── fourth review ────────────────────────────────────────────────────────────

def test_darks_keep_one_setting_when_the_lights_setting_is_absent(tmp_path, monkeypatch):
    from src import cli
    seen = {}

    def fake_model(frames, **kw):
        seen['gains'] = sorted({f.header['GAIN'] for f in frames})
        return None
    monkeypatch.setattr('src.dark_temp_model.build_dark_temperature_model', fake_model)
    lights = [fd.FrameInfo('l', 'light', {'GAIN': 80, 'CCD-TEMP': 31, 'EXPTIME': 30.0})]
    darks = [fd.FrameInfo(f'd{i}', 'dark', {'GAIN': g, 'CCD-TEMP': t, 'EXPTIME': 30.0})
             for i, (g, t) in enumerate([(60, 25), (60, 31), (60, 33), (100, 18), (100, 20)])]
    args = argparse.Namespace(dark_temp_model=True, auto=False, master_method='median',
                              _explicit_cli_dests=set())
    try:
        cli._build_masters({'light': lights, 'dark': darks, 'flat': [], 'bias': []},
                           cli.ProcessingStats(), args)
    except Exception:
        pass
    assert seen.get('gains') == [60]


def test_a_library_fills_only_what_a_session_lacks(tmp_path, capsys):
    from src import cli
    _write(tmp_path / 'lib' / 'flats' / 'Flat_lib.fits', IMAGETYP='Flat')
    _write(tmp_path / 'lib' / 'darks' / 'Dark_lib.fits', IMAGETYP='Dark')
    own_flat = fd.FrameInfo(str(tmp_path / 'night2' / 'Flat_own.fits'), 'flat', {})
    frames = {'light': [], 'dark': [], 'flat': [own_flat], 'bias': []}
    args = argparse.Namespace(cal_dir=None, _auto_cal_dirs=[str(tmp_path / 'lib')])
    cli._add_calibration(frames, args)
    assert [os.path.basename(f.path) for f in frames['flat']] == ['Flat_own.fits']
    assert [os.path.basename(f.path) for f in frames['dark']] == ['Dark_lib.fits']
    assert 'not used -- this session has its own' in capsys.readouterr().out
    # an explicit --cal-dir still supplements the session's own frames
    _write(tmp_path / 'cal' / 'Flat_cal.fits', IMAGETYP='Flat')
    frames = {'light': [], 'dark': [], 'flat': [own_flat], 'bias': []}
    cli._add_calibration(frames, argparse.Namespace(cal_dir=str(tmp_path / 'cal'), _auto_cal_dirs=[]))
    assert sorted(os.path.basename(f.path) for f in frames['flat']) == ['Flat_cal.fits', 'Flat_own.fits']


# ── The scope's own layout: CALI_FRAME/<Type>/cam_0 (tele) and cam_1 (wide) ─

def _scope_layout(root):
    cal = root / 'CALI_FRAME'
    for cam, temp in (('cam_0', 31), ('cam_1', 40)):
        _write(cal / 'Bias' / cam / 'bias_gain_2_bin_1.fits', BAYERPAT='RGGB')
        _write(cal / 'Dark' / cam / f'dark_exp_30.000000_gain_60_bin_1_{temp}C_stack_20.fits',
               BAYERPAT='RGGB')
        _write(cal / 'Flat' / cam / 'flat_gain_2_bin_1_ir_1.fits', BAYERPAT='RGGB')
    _write(root / 'DWARF_DARK' / 'dark_exp_30.000000_gain_60_bin_1_29C_stack_1.fits',
           BAYERPAT='RGGB')
    for i in range(3):
        _write(root / 'DWARF_RAW_TELE_NGC 869_EXP_30_GAIN_60_2026-09-03-01-39-00'
               / f'NGC 869_30s60_Astro_{i}.fits', **_dwarf())
    return cal


def test_scope_library_takes_the_tele_camera_only(tmp_path):
    cal = _scope_layout(tmp_path)
    got = fd.discover_calibration_tree(str(cal))
    assert (len(got['dark']), len(got['flat']), len(got['bias'])) == (1, 1, 1)
    assert all(os.sep + 'cam_0' + os.sep in f.path for t in got for f in got[t])
    assert got['dark'][0].header['CCD-TEMP'] == 31.0
    assert got['flat'][0].header['FILTER'] == 'Astro'
    # pointed at one type folder, or straight at cam_0, the same
    assert len(fd.discover_calibration_tree(str(cal / 'Dark'))['dark']) == 1
    assert len(fd.discover_calibration_tree(str(cal / 'Dark' / 'cam_0'))['dark']) == 1
    assert fd.is_calibration_dir(str(cal)) and fd.is_calibration_dir(str(cal / 'Dark'))


def test_scope_folder_is_one_session_with_both_libraries(tmp_path):
    cal = _scope_layout(tmp_path)
    args = argparse.Namespace(cal_dir=None)
    subdirs = [str(p) for p in tmp_path.iterdir()]
    sessions = _split_off_calibration_dirs(subdirs, args, root_has_lights=False)
    assert [os.path.basename(s) for s in sessions] == [
        'DWARF_RAW_TELE_NGC 869_EXP_30_GAIN_60_2026-09-03-01-39-00']
    assert sorted(args._auto_cal_dirs) == sorted([str(cal), str(tmp_path / 'DWARF_DARK')])
    extra = _load_calibration_dir(args)
    assert (len(extra['dark']), len(extra['flat']), len(extra['bias'])) == (2, 1, 1)
    assert not any('cam_1' in f.path for t in extra for f in extra[t])


# ── C: several nights ────────────────────────────────────────────────────────

def test_nights_copied_as_raw_and_calibration_are_sessions(tmp_path, capsys):
    """Two DWARF nights each laid out as the NGC 869 dataset is (raw/, onboard_stack/,
    calibration/): the folder of nights used to give 'no frames found'."""
    for night in ('night1', 'night2'):
        _session(tmp_path / night)
    subdirs = [str(tmp_path / d) for d in ('night1', 'night2')]
    args = argparse.Namespace(cal_dir=None)
    sessions = _split_off_calibration_dirs(subdirs, args, root_has_lights=False)
    assert sessions == [str(tmp_path / 'night1' / 'raw'), str(tmp_path / 'night2' / 'raw')]
    assert args._auto_cal_dirs == [str(tmp_path / n / 'calibration') for n in ('night1', 'night2')]
    out = capsys.readouterr().out
    assert os.path.join('night1', 'calibration') in out and 'Not a session' not in out
    # each night goes by its own name, not 'raw'
    assert [fd.session_name(s) for s in sessions] == ['night1', 'night2']


def test_a_folder_of_several_nights_is_not_one_nested_session(tmp_path):
    for night in ('night1', 'night2'):
        _session(tmp_path / 'target' / night)
    sessions, cal, skipped = fd.scan_session_tree([str(tmp_path / 'target')], root_has_lights=False)
    assert sessions == [] and cal == [] and skipped == [str(tmp_path / 'target')]


def test_session_names():
    assert fd.session_name(os.path.join('a', 'M 42_sub')) == 'M 42_sub'
    assert fd.session_name(os.path.join('a', 'Pleiades', 'lights')) == 'Pleiades'
    assert fd.session_name(os.path.join('a', 'NGC869_2026-09-03', 'raw')) == 'NGC869_2026-09-03'
