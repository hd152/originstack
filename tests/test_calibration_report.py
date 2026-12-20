"""The calibration report's flat channel names follow the session's Bayer pattern."""
from types import SimpleNamespace

import numpy as np

from src.cli import _flat_channel_ratios, _report_bayer_pattern


def _flat(pattern: str, levels: dict) -> np.ndarray:
    flat = np.zeros((40, 60), dtype=np.float32)
    for (r, c), colour in zip([(0, 0), (0, 1), (1, 0), (1, 1)], pattern):
        flat[r::2, c::2] = levels[colour]
    return flat


def test_gbrg_flat_channels_named_by_pattern():
    # an Origin Mark II flat: blue sits at (0, 1), red at (1, 0)
    flat = _flat('GBRG', {'R': 35000.0, 'G': 40000.0, 'B': 17000.0})
    med = float(np.median(flat))
    got = dict(_flat_channel_ratios(flat, med, 'GBRG'))
    assert list(got) == ['R', 'G1', 'G2', 'B']
    assert got['B'] < got['R'] < got['G1'] == got['G2']
    assert abs(got['B'] * med - 17000.0) < 1e-3


def test_rggb_unchanged():
    flat = _flat('RGGB', {'R': 1.0, 'G': 2.0, 'B': 3.0})
    got = dict(_flat_channel_ratios(flat, 2.0, 'RGGB'))
    assert got == {'R': 0.5, 'G1': 1.0, 'G2': 1.0, 'B': 1.5}


def test_report_pattern_from_light_header():
    lights = [SimpleNamespace(header={'BAYERPAT': 'GBRG    '})]
    assert _report_bayer_pattern({'light': lights}) == 'GBRG'
    assert _report_bayer_pattern({'light': [SimpleNamespace(header={})]}) == 'RGGB'
    assert _report_bayer_pattern({'light': [SimpleNamespace(header={'BAYERPAT': 'MONO'})]}) == 'RGGB'
