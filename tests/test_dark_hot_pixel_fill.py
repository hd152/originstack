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


# --- sharp rows and columns (``_line_structure``) ---------------------------------------------

def _master_with_bright_edge(seed=1, shape=(200, 300)):
    rng = np.random.default_rng(seed)
    m = (LEVEL + rng.normal(0.0, 5.0, shape)).astype(np.float32)
    m[-1] += 14000.0          # Canon EOS 40D: the last sensor rows read high in every frame
    m[-2] += 1500.0
    m[-3] += 170.0
    m[:, 37] += 60.0          # a bad column
    return m


def test_bright_edge_rows_are_not_smeared_up_the_master():
    from src.cli import _smooth_master
    m = _master_with_bright_edge()
    old = _gaussian_blur(m, 5)
    new = _smooth_master(m, 5)
    above = slice(-25, -4)
    assert np.median(old[above] - LEVEL) > 30                  # the band the old blur made
    assert np.all(np.abs(np.median(new[above], axis=1) - LEVEL) < 3)
    np.testing.assert_allclose(np.median(new[-3:], axis=1) - LEVEL, [170, 1500, 14000], rtol=0.02)
    assert abs(np.median(new[:, 37]) - LEVEL - 60) < 3          # the column stays sharp too
    assert abs(np.median(new[:, 39]) - LEVEL) < 3


def test_a_master_without_lines_is_only_blurred():
    from src.cli import _line_structure, _smooth_master
    rng = np.random.default_rng(2)
    m = (LEVEL + rng.normal(0.0, 5.0, (200, 300))).astype(np.float32)
    assert not np.any(_line_structure(m, 5))
    np.testing.assert_allclose(_smooth_master(m, 5), _gaussian_blur(m, 5), atol=1e-3)


def test_integer_master_with_flat_profile_still_finds_the_edge():
    from src.cli import _line_structure
    m = np.full((120, 160), 1027.0, dtype=np.float32)          # medians all equal: MAD 0
    m[::2, ::2] += 1.0
    m[-1] += 14000.0
    rows = _line_structure(m, 5)[:, 80]
    assert rows[-1] > 13000 and np.all(np.abs(rows[:-1]) <= 0.5)
