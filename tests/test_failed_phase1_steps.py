"""A requested Phase 1 step that fails on a frame must be reported, not only logged at debug: the
frame goes into the stack without the correction the user asked for."""
import numpy as np
import pytest
from astropy.io import fits

import src.banding
import src.frame_processor as fp


@pytest.fixture
def light(tmp_path):
    rng = np.random.default_rng(0)
    data = np.clip(rng.normal(1000, 20, (128, 160)), 0, 65535).astype(np.uint16)
    path = tmp_path / 'light.fits'
    fits.PrimaryHDU(data, header=fits.Header({'BAYERPAT': 'RGGB'})).writeto(path)
    return str(path)


def _boom(*a, **k):
    raise ValueError('no good')


def _process(path, **kw):
    return fp._process_single_frame(path, {}, {}, 'malvar', 'none', skip_quality=True, **kw)


def test_failed_steps_are_returned_with_their_reason(light, monkeypatch):
    monkeypatch.setattr(fp, 'remove_spikes_bayer', _boom)
    monkeypatch.setattr(src.banding, 'remove_banding_bayer', _boom)
    res = _process(light, spike_reject=True, banding=(1.0, 3.0))
    assert res['error'] is None
    assert res['timings'][fp._SKIPPED] == {'--spike-reject': 'no good', '--banding-removal': 'no good'}


def test_nothing_reported_when_the_steps_work(light):
    res = _process(light, spike_reject=True, banding=(1.0, 3.0))
    assert res['error'] is None and fp._SKIPPED not in res['timings']


@pytest.mark.parametrize('parallel', ['1', '2'])
def test_run_prints_one_warning(light, monkeypatch, capsys, tmp_path, parallel):
    """Through the real frame loop: once per option, with the number of frames."""
    from src.cli import parse_args
    from src.models import FrameInfo, ProcessingStats
    monkeypatch.setattr(fp, 'remove_spikes_bayer', _boom)
    n = 3                                   # below 4 frames the loop never starts a process pool
    lights = [FrameInfo(path=light, type='light', header={'BAYERPAT': 'RGGB'}) for _ in range(n)]
    rgb_shape, lum_shape = (n, 128, 160, 3), (n, 128, 160)
    rgb_path, lum_path = str(tmp_path / 'rgb.dat'), str(tmp_path / 'lum.dat')
    rgb = np.memmap(rgb_path, 'float32', 'w+', shape=rgb_shape)
    lum = np.memmap(lum_path, 'float32', 'w+', shape=lum_shape)
    args = parse_args(['-d', str(tmp_path), '-o', str(tmp_path / 'o.fits'), '--spike-reject',
                       '-j', parallel])
    fp.execute_frame_processing(lights, {}, args, rgb, lum, rgb_path, lum_path, [None] * n,
                                rgb_shape, lum_shape, {}, ProcessingStats())
    out = capsys.readouterr().out
    assert out.count('WARNING: --spike-reject failed on 3 of 3 frames') == 1 and 'no good' in out
