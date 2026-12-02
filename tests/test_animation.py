"""src/animation.py (--animate): time-binned groups of the aligned frames, where to look, one
stretch for every frame, and the files written."""
import os
import types

import numpy as np
import pytest

from src import animation as an

H, W = 240, 320


def _frames(n=24, speed=3.0, seed=0, peak=400.0):
    """n aligned frames (H, W, 3): sky 100 + noise, two fixed stars, a blob moving +x."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W]
    out = []
    for j in range(n):
        f = 100 + rng.normal(0, 5, (H, W))
        for sy, sx in ((40, 60), (200, 280)):
            f += 300 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / 4.0)
        bx = 100 + speed * j
        f += peak * np.exp(-((yy - 120) ** 2 + (xx - bx) ** 2) / 18.0)
        out.append(np.repeat(f[..., None], 3, axis=2).astype(np.float32))
    return np.stack(out)


def test_bin_frames_groups_in_time_order():
    fr = _frames(12)
    times = np.arange(12, dtype=float)[::-1].copy()          # stored newest first
    res = an.bin_frames(fr, times, n_bins=4, binning=2)
    assert res['bins'].shape == (4, H // 2, W // 2, 3) and res['bins'].dtype == np.float16
    assert list(res['counts']) == [3, 3, 3, 3]
    assert np.all(np.diff(res['times']) > 0)
    # the first group is the three oldest frames (indices 11, 10, 9)
    expect = an._bin2(fr[[11, 10, 9]].mean(axis=0), 2)
    np.testing.assert_allclose(res['bins'][0].astype(np.float32), expect, rtol=2e-3, atol=0.5)


def test_bin_frames_needs_a_few_frames_and_caps_the_groups():
    assert an.bin_frames(_frames(3), np.arange(3.0)) is None
    res = an.bin_frames(_frames(10), np.arange(10.0), n_bins=30)
    assert len(res['times']) == 10 // an.MIN_PER_BIN


def test_mover_points_follow_the_track():
    mr = {'result': {'tracks': [{'x0': 50.0, 'y0': 80.0, 'vx': 2.0, 'vy': -1.0, 't_mid': 10.0}]},
          'times_min': np.arange(21.0)}
    (label, pts), = an.mover_points(mr, np.arange(21.0))
    assert pts.shape == (8, 2)
    assert np.allclose(pts[0], [80 + 10, 50 - 20]) and np.allclose(pts[-1], [80 - 10, 50 + 20])
    assert an.mover_points(None, []) == [] and an.mover_points({'result': {'tracks': []}}, [1.0]) == []


def test_comet_points_are_moved_onto_the_stack_crop():
    info = {'nucleus_aligned': (500.0, 700.0), 'track': np.array([[0, 0], [2, 5], [4, 10]]),
            'crop_top_left': (30, 40)}
    pts = an.comet_points(info)
    assert np.allclose(pts[0], [470, 660]) and np.allclose(pts[-1], [474, 670])
    assert an.comet_points(None) is None and an.comet_points({'nucleus_aligned': None}) is None


def test_crop_box_holds_the_track_inside_the_frame():
    pts = np.array([[200.0, 300.0], [210.0, 340.0]])          # real px; binned 2x below
    ya, yb, xa, xb = an.crop_box(pts, (H, W), 2)
    assert 0 <= ya < yb <= H and 0 <= xa < xb <= W
    p = pts / 2
    assert ya <= p[:, 0].min() and yb >= p[:, 0].max() and xa <= p[:, 1].min() and xb >= p[:, 1].max()
    assert an.crop_box(pts, (H, W), 2, comet=True) == (0, H, 0, W)   # nearly all: the whole frame


def test_one_stretch_for_every_frame_no_flicker_and_motion_shows():
    fr = _frames(24)
    res = an.bin_frames(fr, np.arange(24.0), n_bins=12, binning=1)
    out = an.render_frames(res['bins'], (0, H, 0, W))
    assert len(out) == 12 and out[0].dtype == np.uint8 and out[0].shape == (H, W, 3)
    sky = [np.median(f[150:, :50]) for f in out]
    assert max(sky) - min(sky) <= 2                          # same sky level in every frame
    assert 8 < np.median(sky) < 80                          # dark grey, not black, not white
    lum = [f.mean(axis=2)[110:130] for f in out]
    x_first, x_last = (int(np.argmax(v.max(axis=0))) for v in (lum[0], lum[-1]))
    assert x_last - x_first > 40                             # the blob moved right


def test_a_core_clipped_in_one_channel_renders_white_not_magenta():
    fr = _frames(8, speed=0.0, peak=5000.0)
    fr[..., 1] = np.minimum(fr[..., 1], 1500.0)              # green saturates first
    res = an.bin_frames(fr, np.arange(8.0), n_bins=4, binning=1)
    f = an.render_frames(res['bins'], (0, H, 0, W))[0].astype(int)
    core = f[118:123, 98:103].reshape(-1, 3)
    assert np.all(core.max(axis=1) - core.min(axis=1) < 25)


def _args(fr, **kw):
    a = types.SimpleNamespace(_anim=an.bin_frames(fr, np.arange(len(fr), dtype=float), n_bins=12),
                              _comet_info=None, _moving_result=None,
                              _anim_t0_utc='2025-10-24T02:10:00', _anim_label='Test comet')
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_run_writes_webp_and_gif_around_the_comet(tmp_path):
    fr = _frames(24)
    info = {'nucleus_aligned': (120.0, 100.0), 'track': np.array([[0.0, 3.0 * j] for j in range(24)]),
            'crop_top_left': (0, 0)}
    out = str(tmp_path / 'c.fits')
    path = an.run_animation(_args(fr, _comet_info=info), out)
    assert path is not None
    from PIL import Image, ImageSequence, features
    gif = Image.open(tmp_path / 'c_animation.gif')
    assert sum(1 for _ in ImageSequence.Iterator(gif)) == 12
    if features.check('webp'):
        assert os.path.isfile(tmp_path / 'c_animation.webp')


def test_run_skips_when_nothing_moves(tmp_path, capsys):
    out = str(tmp_path / 'n.fits')
    assert an.run_animation(_args(_frames(12)), out) is None
    assert 'nothing moved' in capsys.readouterr().out
    assert not os.path.exists(tmp_path / 'n_animation.gif')
    assert an.run_animation(types.SimpleNamespace(_anim=None), out) is None


def test_clock_labels():
    assert an._clock('2025-10-24T02:10:00', 13.0) == '2025-10-24 02:23 UTC'
    assert an._clock(None, 7.4) == '+7 min'


@pytest.mark.parametrize('k', [1, 2, 3])
def test_bin2_means(k):
    a = np.arange(36, dtype=np.float32).reshape(6, 6, 1)
    b = an._bin2(a, k)
    assert b.shape == (6 // k, 6 // k, 1) and abs(b.mean() - a.mean()) < 1e-4
