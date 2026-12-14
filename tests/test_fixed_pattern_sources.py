"""Sources at the same sensor pixel in most frames are hot pixels, not stars.

A DWARF 3 Rosette without darks: ~125 of ~390 sources per frame sat within a pixel of the
reference's, the star match locked onto them and returned a shift of ~0 for 157 of 651
frames, which the residual gate then rejected. ``fixed_pattern_sources`` finds them from the
Phase 1 catalogues, per session folder; ``drop_fixed_pattern_sources`` takes them out of
every catalogue.
"""
import numpy as np

from src.models import FrameInfo
from src.registration import drop_fixed_pattern_sources, fixed_pattern_sources

DT = np.dtype([('xcentroid', np.float64), ('ycentroid', np.float64), ('flux', np.float64)])


def _catalog(xy):
    c = np.zeros(len(xy), dtype=DT)
    c['xcentroid'], c['ycentroid'], c['flux'] = xy[:, 0], xy[:, 1], 1.0
    return c


def _frames(n=30, n_stars=200, n_hot=60, move=True, seed=0, session='s', detect=1.0):
    rng = np.random.default_rng(seed)
    stars = rng.uniform(100, 1900, (n_stars, 2))
    hot = rng.uniform(0, 2000, (n_hot, 2))
    frames = []
    for k in range(n):
        off = rng.uniform(-80, 80, 2) if move else rng.normal(0, 0.05, 2)
        xy_s = stars + off + rng.normal(0, 0.1, stars.shape)
        xy_h = hot + rng.normal(0, 0.05, hot.shape)          # the sensor's own: they stay
        xy_h = xy_h[rng.random(len(hot)) < detect]           # a warm pixel: not every frame
        f = FrameInfo(f'{session}/f{k}.fits', 'light', {})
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


def test_warm_pixels_in_a_minority_session_are_found():
    # A large short-exposure session whose warm pixels are detected in ~40% of its frames,
    # beside a small session: one sample over the run (the old rule, 60%) left them in.
    big, hot = _frames(n=120, n_hot=20, detect=0.4, session='exp15', seed=1)
    small, _ = _frames(n=20, n_hot=0, session='exp60', seed=2)
    fixed = fixed_pattern_sources(big + small)
    assert fixed is not None and len(fixed) >= 0.9 * len(hot)


def test_a_static_session_does_not_hide_another_sessions_hot_pixels():
    moving, hot = _frames(session='a', seed=3)
    static, _ = _frames(move=False, n_hot=0, session='b', seed=4)
    fixed = fixed_pattern_sources(moving + static)
    assert fixed is not None and abs(len(fixed) - len(hot)) <= 2


def test_small_session_folders_are_pooled():
    frames = []
    for s in range(6):                       # six folders of five frames each
        part, hot = _frames(n=5, session=f'd{s}', seed=0)
        for k, f in enumerate(part):
            f.path = f'd{s}/g{k}.fits'
        frames += part
    rng = np.random.default_rng(9)
    for f in frames:                         # move each frame's stars independently
        cat = f.metrics['_star_sources']
        cat['xcentroid'][:200] += rng.uniform(-80, 80)
    fixed = fixed_pattern_sources(frames)
    assert fixed is not None and abs(len(fixed) - len(hot)) <= 2


def test_catalogues_survive_a_checkpoint_resume(tmp_path):
    # A Phase 1 resume restored metrics from JSON only: no catalogues, so no fixed-pattern
    # filter and no star match (DWARF 3 Rosette: 279 of 651 frames over the residual gate
    # instead of 44 uninterrupted).
    from src import checkpoint as ck
    frames, _ = _frames(n=12)
    frames[3].metrics = {'noise': 1.0}                       # a frame without a catalogue
    out = str(tmp_path / 'x.fits')
    ck.save_checkpoint(out, phase=1, lights=frames, final=frames)
    fresh = [FrameInfo(f.path, 'light', {}) for f in frames]
    final = ck.restore_frame_state(fresh, ck.load_checkpoint(out), out)
    assert len(final) == len(frames)
    for a, b in zip(frames, fresh):
        cat = a.metrics.get('_star_sources')
        if cat is None:
            assert '_star_sources' not in b.metrics
        else:
            np.testing.assert_array_equal(b.metrics['_star_sources'], cat)
    assert fixed_pattern_sources(fresh) is not None
