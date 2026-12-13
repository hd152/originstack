"""Sources at the same sensor pixel in most frames are hot pixels, not stars.

A DWARF 3 Rosette without darks: ~125 of ~390 sources per frame sat within a pixel of the
reference's, the star match locked onto them and returned a shift of ~0 for 157 of 651
frames, which the residual gate then rejected. ``fixed_pattern_sources`` finds them from the
Phase 1 catalogues; ``drop_fixed_pattern_sources`` takes them out of every catalogue.
"""
import numpy as np

from src.models import FrameInfo
from src.registration import drop_fixed_pattern_sources, fixed_pattern_sources

DT = np.dtype([('xcentroid', np.float64), ('ycentroid', np.float64), ('flux', np.float64)])


def _catalog(xy):
    c = np.zeros(len(xy), dtype=DT)
    c['xcentroid'], c['ycentroid'], c['flux'] = xy[:, 0], xy[:, 1], 1.0
    return c


def _frames(n=30, n_stars=200, n_hot=60, move=True, seed=0):
    rng = np.random.default_rng(seed)
    stars = rng.uniform(100, 1900, (n_stars, 2))
    hot = rng.uniform(0, 2000, (n_hot, 2))
    frames = []
    for k in range(n):
        off = rng.uniform(-80, 80, 2) if move else rng.normal(0, 0.05, 2)
        xy_s = stars + off + rng.normal(0, 0.1, stars.shape)
        xy_h = hot + rng.normal(0, 0.05, hot.shape)          # the sensor's own: they stay
        f = FrameInfo(f'f{k}.fits', 'light', {})
        f.metrics = {'_star_sources': _catalog(np.vstack([xy_s, xy_h]))}
        frames.append(f)
    return frames, hot


def test_hot_pixels_found_and_dropped_in_a_moving_field():
    frames, hot = _frames()
    fixed = fixed_pattern_sources(frames)
    assert fixed is not None and abs(len(fixed) - len(hot)) <= 2
    removed = drop_fixed_pattern_sources(frames, fixed)
    assert removed >= 0.95 * len(hot) * len(frames)
    for f in frames:
        assert len(f.metrics['_star_sources']) >= 195            # the stars stay


def test_a_field_that_did_not_move_is_left_alone():
    frames, _ = _frames(move=False)         # guided, undithered: every source recurs
    assert fixed_pattern_sources(frames) is None


def test_too_few_frames_or_no_catalogues():
    frames, _ = _frames(n=5)
    assert fixed_pattern_sources(frames) is None
    bare = [FrameInfo(f'f{k}.fits', 'light', {}) for k in range(20)]
    for f in bare:
        f.metrics = {}
    assert fixed_pattern_sources(bare) is None


def test_no_hot_pixels_nothing_found():
    frames, _ = _frames(n_hot=0)
    assert fixed_pattern_sources(frames) is None
