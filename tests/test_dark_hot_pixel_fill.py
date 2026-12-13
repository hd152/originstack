"""The master dark is blurred (``_build_masters``, sigma ``20 // sqrt(n)``) after its hot-pixel map is
built. Blurred with its hot pixels in, each one became a disc tens of ADU deep that was subtracted from
every light and, as the frames drifted, walked into dark curved streaks (Canon EOS 40D, Pleiades: ~1,000
hot pixels near 14,700 ADU, 18 darks, sigma 5). The hot pixels are filled from their neighbours first.
"""
import numpy as np

from src.background import _gaussian_blur
from src.cli import _fill_hot_pixels_in_dark
from src.debayer import build_hot_pixel_map
from src.models import FrameInfo

SHAPE = (64, 64)
LEVEL = 1000.0


def _dark_with_hot_pixels(seed=0):
    rng = np.random.default_rng(seed)
    dark = (LEVEL + rng.normal(0.0, 5.0, SHAPE)).astype(np.float32)
    hot = [(20, 20), (21, 41), (44, 30)]
    for y, x in hot:
        dark[y, x] = 14700.0
    return dark, hot


def _frames(bayer='RGGB'):
    return {'light': [FrameInfo('l.fits', 'light', {'BAYERPAT': bayer})]}


def test_blurred_dark_has_no_halo_around_hot_pixels():
    dark, hot = _dark_with_hot_pixels()
    hot_map = build_hot_pixel_map(dark)
    assert all(hot_map[y, x] for y, x in hot)

    old = _gaussian_blur(dark, 5)
    new = _gaussian_blur(_fill_hot_pixels_in_dark(dark, hot_map, _frames()), 5)
    for y, x in hot:
        assert old[y, x] - LEVEL > 50          # the disc the old order left
        assert abs(new[y, x] - LEVEL) < 3      # gone: the level of the sky around it


def test_filled_dark_keeps_everything_else():
    dark, _ = _dark_with_hot_pixels()
    hot_map = build_hot_pixel_map(dark)
    filled = _fill_hot_pixels_in_dark(dark, hot_map, _frames())
    assert filled.dtype == np.float32
    np.testing.assert_array_equal(filled[~hot_map], dark[~hot_map])
    assert np.all(np.abs(filled[hot_map] - LEVEL) < 30)


def test_mono_dark_filled_too():
    dark, hot = _dark_with_hot_pixels()
    hot_map = build_hot_pixel_map(dark)
    filled = _fill_hot_pixels_in_dark(dark, hot_map, _frames('MONO'))
    for y, x in hot:
        assert abs(filled[y, x] - LEVEL) < 30


def test_mismatched_shapes_leave_the_dark_alone():
    dark, _ = _dark_with_hot_pixels()
    assert _fill_hot_pixels_in_dark(dark, np.zeros((8, 8), bool), _frames()) is dark
    cube = np.stack([dark] * 3)
    assert _fill_hot_pixels_in_dark(cube, np.zeros(SHAPE, bool), _frames()) is cube
