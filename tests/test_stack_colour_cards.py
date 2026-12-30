"""What a stack's header says about its colours: the white-balance factors of its frames (WBGAIN_*, WBSPREAD) and the
filter told from its stars (FILTKIND), which ``--gas-layers`` reads."""
import argparse
import types

import numpy as np
import pytest

from src import checkpoint, cli, gas_layers, merge, pipeline
from src import fits_file as fits
from src import frame_processor as fp
from src.io_fits import populate_fits_header
from src.models import FrameInfo, ProcessingStats
from src.utils import write_fits
from tests.test_merge import _star_field

SKY = (1000, 2000, 1500)


@pytest.fixture
def light(tmp_path):
    data = np.random.default_rng(0).normal(0, 15, (128, 160))
    for c, (y, x) in ((0, (0, 0)), (1, (0, 1)), (1, (1, 0)), (2, (1, 1))):
        data[y::2, x::2] += SKY[c]
    data[40:60, 40:60] = 60000             # a star, less bright in red: pixels near the brightest are greyed
    data[40:60:2, 40:60:2] = 40000
    path = tmp_path / 'light.fits'
    fits.PrimaryHDU(data.astype(np.uint16), header=fits.Header({'BAYERPAT': 'RGGB'})).writeto(path)
    return str(path)


def _gains(light, balance, header=None, **kw):
    r = fp._process_single_frame(light, header or {}, {}, 'malvar', balance, **kw)
    assert not r['error']
    return r


@pytest.mark.parametrize('balance', ['grayworld', 'whitepatch'])
def test_a_frame_says_what_white_balance_did(light, balance):
    plain = _gains(light, 'none', skip_quality=True)
    r = _gains(light, balance, skip_quality=True)
    want = np.median(r['rgb'] / plain['rgb'], (0, 1))
    np.testing.assert_allclose([r['wb'][k] for k in fp.WB_KEYS], want, rtol=1e-5)
    assert want[0] / want[1] > 1.2                                      # there was something to balance


def test_no_white_balance_is_a_factor_of_one(light):
    r = _gains(light, 'none', quality_level='quick')
    assert [r['metrics'][k] for k in fp.WB_KEYS] == [1.0, 1.0, 1.0]     # with the metrics: they reach the header and
    r = _gains(light, 'grayworld', quality_level='quick')               # the checkpoint
    assert r['metrics']['wb_r'] == r['wb']['wb_r'] > 1.2


def _frames(gains):
    return [FrameInfo(path=f'{i}.fits', type='light', header={}, metrics=dict(zip(fp.WB_KEYS, g))) for i, g in enumerate(gains)]


def _header(frames, **args):
    h = fits.Header()
    populate_fits_header(h, frames, ProcessingStats(), argparse.Namespace(**{**vars(cli.parse_args(['-d', 'x'])), **args}),
                         (3, 8, 8), [(0.0, 0.0)] * len(frames), {})
    return h


def test_the_header_has_the_median_and_the_scatter():
    h = _header(_frames([(1.2, 0.8, 1.1), (1.3, 0.8, 1.1), (1.25, 0.8, 1.1), (9.0, 0.8, 1.1)]), _filter_kind='narrowband')
    assert [h[f'WBGAIN_{c}'] for c in 'RGB'] == pytest.approx([1.275, 0.8, 1.1])
    assert 0.02 < h['WBSPREAD'] < 0.1
    assert h['FILTKIND'] == 'narrowband'


def test_frames_without_factors_leave_no_cards():
    frames = _frames([()])
    assert not [k for k in _header(frames) if k.startswith(('WBGAIN', 'WBSPREAD', 'FILTKIND'))]


def test_the_factors_survive_a_checkpoint(tmp_path):
    lights = _frames([(1.2, 0.8, 1.1), (1.3, 0.8, 1.2)])
    out = str(tmp_path / 'o.fits')
    checkpoint.save_checkpoint(out, phase=1, lights=lights, final=lights)
    again = [FrameInfo(path=f.path, type='light', header={}) for f in lights]
    saved = checkpoint.load_checkpoint(out)
    checkpoint.restore_frame_state(again, saved)
    assert [f.metrics for f in again] == [f.metrics for f in lights]


def _stack(tmp_path, name, frames, kind=None, gain=None):
    rgb = _star_field(noise=5.0) + np.random.default_rng(frames).normal(0, 3, (256, 320, 3))
    hdu = fits.PrimaryHDU(np.moveaxis(rgb.astype(np.float32), -1, 0))
    for k, v in {'RAWSTACK': True, 'NFRAMES': frames, 'INTGTIME': 10.0 * frames}.items():
        hdu.header[k] = v
    if kind:
        hdu.header['FILTKIND'] = kind
    for c, g in zip('RGB', gain or ()):
        hdu.header[f'WBGAIN_{c}'] = g
    write_fits(hdu, str(tmp_path / name))
    return str(tmp_path / name)


@pytest.mark.parametrize('other, kept', [('narrowband', 'narrowband'), ('none', None), (None, None)])
def test_a_combined_stack_keeps_its_references_cards(tmp_path, other, kept):
    deep = _stack(tmp_path, 'deep.fits', 30, 'narrowband', (1.2, 0.8, 1.1))
    short = _stack(tmp_path, 'short.fits', 8, other, (1.6, 0.9, 1.0))
    cli._merge_stacks([short, deep], str(tmp_path / 'o.fits'), argparse.Namespace())
    h = fits.getheader(str(tmp_path / 'o.fits'))
    assert [h.get(f'WBGAIN_{c}') for c in 'RGB'] == [1.2, 0.8, 1.1]
    assert h.get('FILTKIND') == kept


def test_older_stacks_combine_as_before():
    h = fits.Header()
    merge.carry_colour_cards(h, fits.Header(), [fits.Header()])
    assert not len(h)


@pytest.mark.parametrize('earlier, kept', [((), 'none'), (('none',), 'none'), ((None,), 'none'), (('none', 'narrowband'), None)])
def test_a_merge_across_filters_has_no_filter(tmp_path, monkeypatch, earlier, kept):
    monkeypatch.setattr(gas_layers, 'filter_kind', lambda *a: ('none', 0.1))
    paths = [_stack(tmp_path, f'{i}.fits', 8, k) for i, k in enumerate(earlier)]
    args = types.SimpleNamespace(_filter_kind='from the session before')
    pipeline._recognise_filter(args, _star_field(noise=5.0) * np.array([1.0, 1.1, 1.2]), _frames([()]), paths)
    assert args._filter_kind == kept


def test_too_few_stars_give_no_filter():
    args = types.SimpleNamespace()
    pipeline._recognise_filter(args, np.random.default_rng(0).normal(100, 5, (200, 300, 3)).astype(np.float32), _frames([()]))
    assert args._filter_kind is None


def test_gas_layers_believe_the_header(tmp_path):
    path = _stack(tmp_path, 'a.fits', 8, 'broadband')
    assert gas_layers.stack_kind(path)[0] == 'broadband'
    beta = np.array([0.6, 0, -1, 0.7, 0, -1])                           # what the stars say: no filter, twice
    hd = fits.Header()
    old = [{'hd': hd}, {'hd': hd}]
    assert gas_layers.line_vectors(old, beta)[2] == ['none', 'none']
    named = fits.Header()
    named['FILTKIND'] = 'narrowband'
    assert gas_layers.line_vectors([{'hd': hd}, {'hd': named}], beta)[2] == ['none', 'narrowband']
