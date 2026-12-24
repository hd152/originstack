"""tools/make_sample_session.py: location scrubbing of a shareable sample session."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

_spec = importlib.util.spec_from_file_location(
    'make_sample_session', Path(__file__).resolve().parents[1] / 'tools' / 'make_sample_session.py')
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)

LAT, LON = 33.8258129999915, -117.78890269997


def _write_fits(path, kind='LIGHT', seed=0):
    h = fits.Header()
    h['IMAGETYP'] = kind
    h['CAMERA'] = 'Origin178-932f562381e97ce70'
    h['RA'] = 202.4
    if kind == 'LIGHT':
        h['LATITUDE'], h['LONGITUD'], h['ALTITUDE'] = LAT, LON, 0.0
        h['AIRMASS'] = 1.34
        h['SITELAT'] = LAT
        h['OBSGEO-B'] = LAT
    data = np.random.default_rng(seed).integers(0, 60000, (16, 24)).astype(np.uint16)
    fits.PrimaryHDU(data, h).writeto(path)


def _session(tmp_path, n=6):
    src = tmp_path / 'session'
    src.mkdir()
    for i in range(n):
        _write_fits(src / f'Light{i + 1:04d}.fits', seed=i)
    _write_fits(src / 'flat.fits', 'FLAT')
    (src / 'FinalStackedMaster.tiff').write_bytes(b'II*\x00' + f'{LAT:.6f}'.encode())
    (src / 'info.json').write_text(json.dumps({'StackedInfo': {
        'gps': {'latitude': LAT, 'longitude': LON, 'altitude': 0.0},
        'uuid': 'abc', 'objectName': 'Whirlpool Galaxy'}}))
    (src / 'dark.json').write_text(json.dumps({'cameraID': 'Origin178-932f562381e97ce70', 'iso': 200}))
    return src


def test_is_site_key():
    for k in ('LATITUDE', 'longitud', 'ALTITUDE', 'AIRMASS', 'SITELAT', 'SITELONG', 'OBSGEO-B'):
        assert ms.is_site_key(k)
    for k in ('RA', 'DEC', 'EXPTIME', 'DATE-OBS', 'TIMEZONE', 'CAMERA'):
        assert not ms.is_site_key(k)


def test_scrub_json_drops_gps_uuid_and_serial():
    out = ms.scrub_json({'StackedInfo': {'gps': {'latitude': 1}, 'uuid': 'x', 'iso': 500},
                         'cameraID': 'Origin178-932f562381e97ce70'})
    assert 'gps' not in out['StackedInfo'] and 'uuid' not in out['StackedInfo']
    assert out['StackedInfo']['iso'] == 500
    assert out['cameraID'] == 'Origin178-' + ms.FAKE_UNIT


def test_pick_evenly():
    names = [str(i) for i in range(100)]
    got = ms.pick_evenly(names, 5)
    assert got == ['0', '25', '50', '74', '99'] or (len(got) == 5 and got[0] == '0' and got[-1] == '99')
    assert ms.pick_evenly(names[:3], 5) == names[:3]


def test_build_is_clean_and_keeps_pixels(tmp_path):
    src = _session(tmp_path)
    dst = tmp_path / 'sample'
    rep = ms.build(str(src), str(dst), 4)
    assert rep['lights'] == 4
    assert ms.verify(str(src), str(dst), rep) == []
    assert not (dst / 'FinalStackedMaster.tiff').exists()
    h = fits.getheader(dst / 'Light0001.fits')
    assert 'LATITUDE' not in h and 'SITELAT' not in h and 'OBSGEO-B' not in h and 'AIRMASS' not in h
    assert h['RA'] == 202.4 and h['CAMERA'] == 'Origin178-' + ms.FAKE_UNIT
    info = json.loads((dst / 'info.json').read_text())
    assert 'gps' not in info['StackedInfo']


def test_verify_catches_a_leftover(tmp_path):
    src = _session(tmp_path)
    dst = tmp_path / 'sample'
    rep = ms.build(str(src), str(dst), 4)
    (dst / 'notes.json').write_text(json.dumps({'where': f'{abs(LAT):.3f}'}))
    assert any('contains' in p for p in ms.verify(str(src), str(dst), rep))


def test_pick_best_spread_takes_the_best_of_each_time_bin():
    names = [f'Light{i:04d}.fits' for i in range(1, 21)]
    scores = {n: float(i) for i, n in enumerate(names)}
    scores[names[1]] = 99.0                    # bin 0 (frames 0-3 of 5 bins)
    scores[names[7]] = 98.0                    # bin 1
    got = ms.pick_best_spread(names, scores, 5)
    assert len(got) == 5 and got == sorted(got)
    assert names[1] in got and names[7] in got
    assert got[-1] == names[19]                # the last bin's best is its last frame
    # spread over the night: one per bin, never two from the same bin
    bins = [i // 4 for i in (names.index(g) for g in got)]
    assert bins == [0, 1, 2, 3, 4]
    assert ms.pick_best_spread(names[:3], scores, 5) == names[:3]
    assert ms.pick_best_spread(names, {}, 4) == [names[0], names[5], names[10], names[15]]   # no scores: first of each bin
    scores_nan = {names[0]: float('nan'), names[1]: 1.0}
    assert ms.pick_best_spread(names[:4], scores_nan, 1) == [names[1]]


MAC = '40FDF36A0000'
_DWARF_SUB = 'NGC 2237_15s60_HO_20261222-2012{:02d}528_8C.fits'


def _write_dwarf(path, seed=0):
    h = fits.Header()
    h['CAMERA'], h['FILTER'], h['MACADDR'], h['TELESCOP'] = 'TELE', 'HO', MAC, 'DWARF mini'
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.random.default_rng(seed).integers(0, 4000, (16, 24)).astype(np.uint16)
    fits.PrimaryHDU(data, h).writeto(path)


def _dwarf_night(tmp_path):
    src = tmp_path / 'astro' / 'DWARF_RAW_TELE_NGC 2237'
    for i in range(6):
        _write_dwarf(src / (('failed_' if i == 2 else '') + _DWARF_SUB.format(i)), seed=i)
    _write_dwarf(src / 'stacked-16_NGC 2237_15s60_HO_20261222-201236737.fits')
    (src / 'shotsInfo.json').write_text(json.dumps({'target': 'NGC 2237', 'gain': 60}))
    cal = tmp_path / 'astro' / 'CALI_FRAME'
    _write_dwarf(cal / 'dark' / 'cam_0' / 'dark_exp_15.000000_gain_60_bin_1_8C_stack_1.fits')
    _write_dwarf(cal / 'bias' / 'cam_1' / 'bias_gain_2_bin_1.fits')
    return src, cal


def test_dwarf_session_with_its_calibration_library(tmp_path):
    src, cal = _dwarf_night(tmp_path)
    out = tmp_path / 'out' / src.name
    assert ms.main([str(src), str(out), '--max-lights', '99', '--calibration', str(cal)]) == 0
    written = ms._walk(str(tmp_path / 'out'))
    assert len([n for n in written if '_15s60_' in n]) == 6            # the rejected sub too, not the stack
    assert not any('stacked-16' in n or 'cam_1' in n for n in written)
    assert 'CALI_FRAME/dark/cam_0/dark_exp_15.000000_gain_60_bin_1_8C_stack_1.fits' in written
    for n in written:
        assert MAC.encode() not in (tmp_path / 'out' / n).read_bytes()
    h = fits.getheader(out / _DWARF_SUB.format(0))
    assert h['CAMERA'] == 'TELE' and h['FILTER'] == 'HO' and h['TELESCOP'] == 'DWARF mini'


def test_dwarf_subset_leaves_out_the_rejected_subs(tmp_path):
    src, _cal = _dwarf_night(tmp_path)
    rep = ms.build(str(src), str(tmp_path / 'small'), 99, first=3)
    assert sorted(rep['digests']) == [_DWARF_SUB.format(i) for i in (0, 1, 3)]
    rep = ms.build(str(src), str(tmp_path / 'tail'), 99, last=2)
    assert sorted(rep['digests']) == [_DWARF_SUB.format(i) for i in (4, 5)]


def test_verify_catches_a_network_address(tmp_path):
    src, _cal = _dwarf_night(tmp_path)
    dst = tmp_path / 'sample'
    rep = ms.build(str(src), str(dst), 99)
    (dst / 'notes.json').write_text(json.dumps({'unit': '40:fd:f3:6a:00:00'}))
    assert any('contains' in p for p in ms.verify(str(src), str(dst), rep))
