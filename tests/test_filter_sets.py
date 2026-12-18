"""Mono cameras and their filter sets (src/filter_sets.py): filter names, folder filters,
mono camera names, --mono, and which colour pictures a run's per-filter stacks make. The
last test stacks a small simulated narrowband session end to end."""
import os
import sys

import numpy as np
import pytest
from astropy.io import fits

from src import filter_sets, io_fits
from src.filter_sets import (
    annotate_header,
    camera_is_mono,
    canonical_filter,
    filter_from_path,
    forced_mono,
    missing_for_colour,
    plan_combines,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize('name,expected', [
    ('L', 'L'), ('Lum', 'L'), ('Luminance', 'L'), ('Red', 'R'), ('g', 'G'), ('Blue', 'B'),
    ('Ha', 'Ha'), ('H-Alpha', 'Ha'), ('H_alpha', 'Ha'), ('OIII', 'OIII'), ('O3', 'OIII'),
    ('SII', 'SII'), ('S2', 'SII'), ('Sulphur', 'SII'),
    ('Clear', None),     # Origin's Clear filter is in front of a colour sensor
    ('Nebula', None), ('IRCUT', None), ('', None), (None, None),
])
def test_canonical_filter(name, expected):
    assert canonical_filter(name) == expected


@pytest.mark.parametrize('parts,expected', [
    (('Ha', 'Light_001.fits'), 'Ha'),
    (('OIII', 'lights', 'Light_001.fits'), 'OIII'),
    (('SII', 'flats', 'Flat_001.fits'), 'SII'),
    (('L', 'Light_001.fits'), 'L'),
    (('M42', 'Light_001.fits'), None),
    (('H', 'Light_001.fits'), None),        # a lone H/O/S folder is not trusted
    (('lights', 'Light_001.fits'), None),
])
def test_filter_from_path(tmp_path, parts, expected):
    assert filter_from_path(str(tmp_path.joinpath(*parts))) == expected


@pytest.mark.parametrize('camera,mono', [
    ('ZWO ASI2600MM Pro', True), ('ZWO ASI1600MM-Cool', True), ('ZWO ASI183MM', True),
    ('QHY268M', True), ('QHY600M', True), ('Player One Poseidon-M Pro', True),
    ('Atik 460EX Mono', True),
    ('ZWO ASI2600MC Pro', False), ('QHY268C', False), ('Player One Poseidon-C Pro', False),
    ('Celestron Origin', False), ('Canon EOS Ra', False), ('', False),
])
def test_camera_is_mono(camera, mono):
    assert camera_is_mono({'INSTRUME': camera}) is mono


def test_annotate_header_adds_a_folder_filter_only_when_the_header_has_none(tmp_path):
    path = str(tmp_path / 'OIII' / 'Light_001.fits')
    hdr = fits.Header()
    annotate_header(path, hdr)
    assert hdr['FILTER'] == 'OIII' and hdr['_FILTER_FROM'] == 'folder'
    assert io_fits.mono_reason(hdr) == 'filter'
    hdr = fits.Header({'FILTER': 'Ha'})
    annotate_header(path, hdr)
    assert hdr['FILTER'] == 'Ha' and '_FILTER_FROM' not in hdr


def test_a_colour_frame_in_a_filter_folder_stays_colour(tmp_path):
    hdr = fits.Header({'BAYERPAT': 'RGGB'})
    annotate_header(str(tmp_path / 'Ha' / 'Light_001.fits'), hdr)
    assert io_fits.mono_reason(hdr) is None


def test_mono_flag_overrides_a_bayer_pattern_and_is_put_back(tmp_path, monkeypatch):
    monkeypatch.delenv(filter_sets.FORCE_MONO_ENV, raising=False)
    path = str(tmp_path / 'Light_001.fits')
    with forced_mono(True):
        hdr = fits.Header({'BAYERPAT': 'RGGB'})
        annotate_header(path, hdr)
        assert hdr['BAYERPAT'] == 'MONO' and io_fits.mono_reason(hdr) == 'header'
    assert filter_sets.FORCE_MONO_ENV not in os.environ
    hdr = fits.Header({'BAYERPAT': 'RGGB'})
    annotate_header(path, hdr)
    assert hdr['BAYERPAT'] == 'RGGB'


def test_mono_flag_makes_load_frame_greyscale(tmp_path):
    path = str(tmp_path / 'Light_001.fits')
    data = np.arange(64, dtype=np.uint16).reshape(8, 8)
    fits.writeto(path, data, fits.Header({'BAYERPAT': 'RGGB'}))
    raw, _ = io_fits.load_frame(path)
    assert raw.ndim == 2
    with forced_mono(True):
        img, hdr = io_fits.load_frame(path)
    assert img.shape == (8, 8, 3)
    np.testing.assert_array_equal(img[..., 0], img[..., 2])


def test_plan_combines():
    assert plan_combines({'l': 'L.fits', 'r': 'R.fits', 'g': 'G.fits', 'b': 'B.fits'}) == [
        ('lrgb', 'lrgb', {'lum': 'L.fits', 'red': 'R.fits', 'green': 'G.fits', 'blue': 'B.fits'})]
    assert plan_combines({'r': 'R', 'g': 'G', 'b': 'B'})[0][0] == 'rgb'
    assert plan_combines({'ha': 'H', 'oiii': 'O', 'sii': 'S'})[0] == (
        'sho', 'sho', {'ha': 'H', 'oiii': 'O', 'sii': 'S'})
    assert plan_combines({'ha': 'H', 'oiii': 'O'})[0][0] == 'hoo'
    names = [p[0] for p in plan_combines({'r': 1, 'g': 2, 'b': 3, 'ha': 4, 'oiii': 5})]
    assert names == ['rgb', 'hoo']
    assert plan_combines({'clear': 'a', 'nebula': 'b'}) == []
    assert plan_combines({'ha': 'H'}) == []


def test_missing_for_colour():
    assert missing_for_colour({'r': 1, 'g': 2}) == 'R, G and B make a colour picture; this run has R, G'
    assert 'this run has Ha' in missing_for_colour({'ha': 1})
    assert missing_for_colour({'r': 1, 'g': 2, 'b': 3}) is None
    assert missing_for_colour({'clear': 1}) is None


def test_rgb_combine_mode(tmp_path):
    from src import channel_combine
    rng = np.random.default_rng(0)
    paths = {}
    for i, ch in enumerate(('red', 'green', 'blue')):
        img = rng.normal(100, 5, (64, 64)).astype(np.float32) * (1 + i)
        paths[ch] = str(tmp_path / f'{ch}.fits')
        fits.writeto(paths[ch], img)
    out = str(tmp_path / 'rgb.fits')
    channel_combine.run_combine_cli(['--mode', 'rgb', '-o', out,
                                     '--red', paths['red'], '--green', paths['green'],
                                     '--blue', paths['blue']])
    data = fits.getdata(out)
    assert data.shape[0] == 3 or data.shape[-1] == 3


def test_simulated_hoo_session_stacks_per_filter_and_combines(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    import simulate_mono_session
    sess = str(tmp_path / 'sess')
    simulate_mono_session.make_session(sess, ['Ha', 'OIII'], n_frames=5, layout='folders',
                                       camera='', filter_header=False, shape=(192, 192))
    import src.cli as cli
    out = str(tmp_path / 'out' / 'stack.fits')
    os.makedirs(os.path.dirname(out))
    args = cli.build_parser().parse_args(['-d', sess, '-o', out])
    cli.process_directory(sess, out, args)
    folder = os.path.dirname(out)
    files = os.listdir(folder)
    assert 'stack_ha.fits' in files and 'stack_oiii.fits' in files, files
    assert 'stack_hoo.fits' in files, files
    for name in ('stack_ha.fits', 'stack_oiii.fits'):
        with fits.open(os.path.join(folder, name)) as hd:
            data = hd[0].data
            assert hd[0].header.get('FILTER', '').upper() in ('HA', 'OIII')
        np.testing.assert_allclose(data[0], data[1])   # greyscale: identical channels
