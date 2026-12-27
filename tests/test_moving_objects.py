"""Moving-object detection, velocity-space linking and tracked stacking."""
import csv

import numpy as np

from src.moving_objects import (
    collect_detections,
    detect_in_residual,
    find_moving_objects,
    find_tracks,
    format_summary,
    frame_exptimes_s,
    segment_stacks,
    star_mask,
    tracked_stack,
    write_outputs,
)
from tests._helpers import near

_H, _W, _N, _SPAN = 220, 320, 40, 30.0


def _scene(mover=True, v=(0.55, -0.30), amp=200.0, sigma=8.0, seed=0, n=_N, hot_pixel=True,
           n_stars=25):
    """N aligned frames: fixed stars (with a little per-frame seeing variation), noise,
    optionally one point source moving at v px/min, optionally a stationary hot pixel."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:_H, :_W].astype(np.float32)
    sr = np.random.default_rng(99)
    stars = [(sr.uniform(15, _H - 15), sr.uniform(15, _W - 15), sr.uniform(2000, 12000))
             for _ in range(n_stars)]
    t = np.sort(rng.uniform(0, _SPAN, n))
    t -= t[0]
    frames = np.empty((n, _H, _W, 3), np.float32)
    x0, y0 = 60.0, 150.0
    for j in range(n):
        img = np.full((_H, _W), 500.0, np.float32)
        fw = 1.8 * (1.0 + 0.05 * rng.normal())                     # seeing wobble
        for (cy, cx, a) in stars:
            s = near((_H, _W), cy, cx, fw)
            img[s] += a * np.exp(-((yy[s] - cy) ** 2 + (xx[s] - cx) ** 2) / (2 * fw ** 2))
        if mover:
            mx, my = x0 + v[0] * t[j], y0 + v[1] * t[j]
            img += amp * np.exp(-((yy - my) ** 2 + (xx - mx) ** 2) / (2 * 1.8 ** 2))
        if hot_pixel:
            img[100:102, 200:202] += 300.0
        img += rng.normal(0, sigma, img.shape)
        frames[j] = np.repeat(img[:, :, None], 3, axis=2)
    return frames, t, (x0, y0, v)


def _reference(frames):
    return np.median(frames, axis=0).astype(np.float32)


def test_finds_the_mover_and_its_velocity():
    frames, t, (x0, y0, v) = _scene()
    res = find_moving_objects(frames, t, _reference(frames), fwhm=4.2)
    assert len(res['tracks']) == 1
    trk = res['tracks'][0]
    assert abs(trk['vx'] - v[0]) < 0.03 and abs(trk['vy'] - v[1]) < 0.03
    assert trk['n_frames'] >= 0.75 * _N
    assert trk['rms_px'] < 1.0 and trk['mean_snr'] > 5.0
    tmid = trk['t_mid']
    assert abs(trk['x0'] - (x0 + v[0] * tmid)) < 1.5 and abs(trk['y0'] - (y0 + v[1] * tmid)) < 1.5


def test_no_mover_means_no_tracks_despite_stars_and_a_hot_pixel():
    frames, t, _ = _scene(mover=False)
    res = find_moving_objects(frames, t, _reference(frames), fwhm=4.2)
    assert res['tracks'] == []


def test_a_stationary_source_is_not_reported():
    frames, t, _ = _scene(mover=True, v=(0.02, 0.01))          # ~0.6 px in 30 min: < 2 FWHM
    res = find_moving_objects(frames, t, _reference(frames), fwhm=4.2)
    assert res['tracks'] == []


def test_a_faster_mover_in_another_direction():
    frames, t, (x0, y0, v) = _scene(v=(-0.9, 0.5), seed=3)
    res = find_moving_objects(frames, t, _reference(frames), fwhm=4.2)
    assert len(res['tracks']) == 1
    assert abs(res['tracks'][0]['vx'] - v[0]) < 0.04 and abs(res['tracks'][0]['vy'] - v[1]) < 0.04


def test_two_movers_are_both_found():
    a, t, _ = _scene(v=(0.55, -0.30), seed=1)
    # second mover starts elsewhere: shift its source by re-adding a displaced copy
    yy, xx = np.mgrid[:_H, :_W].astype(np.float32)
    frames = a.copy()
    for j in range(_N):
        mx, my = 250.0 + (-0.4) * t[j], 40.0 + 0.6 * t[j]
        frames[j] += (200.0 * np.exp(-((yy - my) ** 2 + (xx - mx) ** 2) / (2 * 1.8 ** 2)))[:, :, None]
    res = find_moving_objects(frames, t, _reference(frames), fwhm=4.2)
    assert len(res['tracks']) == 2
    found = sorted((round(tr['vx'], 2), round(tr['vy'], 2)) for tr in res['tracks'])
    (ax_, ay_), (bx_, by_) = found                     # sorted by vx: the -0.4 mover first
    assert abs(ax_ + 0.4) < 0.04 and abs(ay_ - 0.6) < 0.04
    assert abs(bx_ - 0.55) < 0.04 and abs(by_ + 0.30) < 0.04


def test_star_mask_covers_stars_more_for_bright_ones():
    n = 6
    yx = np.zeros(n, dtype=[('xcentroid', 'f8'), ('ycentroid', 'f8'), ('flux', 'f8')])
    yx['xcentroid'] = [40.0, 10.0, 80.0, 60.0, 150.0, 120.0]
    yx['ycentroid'] = [50.0, 20.0, 80.0, 20.0, 80.0, 50.0]
    yx['flux'] = [1000.0] * 5 + [300000.0]              # five ordinary stars, one very bright
    m = star_mask(np.zeros((100, 200), np.float32), yx, 4.0)
    assert m[50, 40] and m[50, 120]
    assert m[:, 100:140].sum() > 3 * m[:, 25:55].sum()


def test_detect_in_residual_respects_threshold_and_mask():
    rng = np.random.default_rng(0)
    d = rng.normal(0, 5, (100, 100)).astype(np.float32)
    yy, xx = np.mgrid[:100, :100]
    d += 60 * np.exp(-((yy - 30) ** 2 + (xx - 40) ** 2) / (2 * 1.8 ** 2))
    det = detect_in_residual(d, 4.2, 5.0)
    assert any(abs(x - 40) < 2 and abs(y - 30) < 2 for x, y, _ in det)
    mask = np.zeros((100, 100), bool)
    mask[20:40, 30:50] = True
    det2 = detect_in_residual(d, 4.2, 5.0, mask)
    assert not any(abs(x - 40) < 3 and abs(y - 30) < 3 for x, y, _ in det2)
    assert len(detect_in_residual(np.zeros((50, 50), np.float32), 4.0, 5.0)) == 0


def test_tracked_stack_brings_a_faint_mover_out_of_the_noise(tmp_path):
    frames, t, (x0, y0, v) = _scene(amp=25.0, sigma=8.0, seed=5)   # ~1 sigma per frame
    trk = {'x0': x0 + v[0] * np.median(t), 'y0': y0 + v[1] * np.median(t), 'vx': v[0], 'vy': v[1],
           't_mid': float(np.median(t))}
    img = tracked_stack(frames, t, trk, half=25)
    assert img is not None and img.shape == (51, 51, 3)
    centre = img[22:29, 22:29, 1].mean() - np.median(img[:, :, 1])
    noise = 1.4826 * np.median(np.abs(img[:, :, 1] - np.median(img[:, :, 1])))
    assert centre > 4 * noise                                   # invisible per frame, clear stacked
    # off-frame tracks are skipped, and too few windows gives None
    far = dict(trk, x0=1e4)
    assert tracked_stack(frames, t, far, half=25) is None


def test_outputs_and_summary(tmp_path):
    frames, t, _ = _scene(seed=7)
    res = find_moving_objects(frames, t, _reference(frames), fwhm=4.2)
    paths = write_outputs(res, frames, t, str(tmp_path / 'run'), stack_tracks=True)
    assert any(p.endswith('_moving_objects.csv') for p in paths)
    assert any(p.endswith('_moving_1.fits') for p in paths)
    rows = list(csv.DictReader(open(paths[0])))
    assert len(rows) == len(res['tracks']) and float(rows[0]['speed_px_per_min']) > 0.4
    assert 'linked track' in format_summary(res)
    assert write_outputs({'tracks': []}, frames, t, str(tmp_path / 'none')) == []


def test_link_step_alone_ignores_random_clutter():
    rng = np.random.default_rng(11)
    det = np.column_stack([rng.integers(0, 40, 800), rng.uniform(0, 30, 800),
                           rng.uniform(0, _W, 800), rng.uniform(0, _H, 800),
                           rng.uniform(5, 7, 800)])
    assert find_tracks(det, (_H, _W), 30.0, 4.0, 40) == []
    assert collect_detections(np.zeros((2, 20, 20, 3), np.float32), np.array([0.0, 1.0]),
                              np.zeros((20, 20), np.float32), 4.0, 5.0, None).shape[1] == 5


def test_segment_stacks_let_the_true_position_be_measured():
    """Stacks along the track over three time segments: the object is near each window's centre
    even when the track's prediction is off, and centroiding there recovers where it really
    was at the segment's mean frame time (what the MPC report needs: measured positions)."""
    from src.field_check import measure_segment
    frames, t, (x0, y0, v) = _scene(amp=120.0, sigma=8.0, seed=3, n_stars=0)
    err = (0.6, -0.4)                                  # the fitted line is off by this much
    trk = {'x0': x0 + v[0] * np.median(t) + err[0], 'y0': y0 + v[1] * np.median(t) + err[1],
           'vx': v[0], 'vy': v[1], 't_mid': float(np.median(t))}
    segs = segment_stacks(frames, t, trk, half=25, exptime_s=[10.0] * len(t))
    assert len(segs) == 3
    assert [s['n_frames'] for s in segs] == [14, 13, 13]
    assert all(s['exp_s'] == 10.0 * s['n_frames'] for s in segs)
    assert segs[0]['t_min'] < segs[1]['t_min'] < segs[2]['t_min']
    for s in segs:
        m = measure_segment(s['image'], fwhm=4.2, ap_radius=5.0, r_in=9.0, r_out=14.0)
        assert m is not None and m['snr'] > 20
        true_x, true_y = x0 + v[0] * s['t_min'], y0 + v[1] * s['t_min']
        assert abs(s['x_pred'] + m['dx'] - true_x) < 0.15
        assert abs(s['y_pred'] + m['dy'] - true_y) < 0.15


def _window(dx, dy, amp=110.0, sigma=1.8, star=None, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:51, :51].astype(float)
    img = 500.0 + amp * np.exp(-((xx - 25 - dx) ** 2 + (yy - 25 - dy) ** 2) / (2 * sigma ** 2))
    if star is not None:
        sx, sy, sa = star
        img = img + sa * np.exp(-((xx - 25 - sx) ** 2 + (yy - 25 - sy) ** 2) / (2 * sigma ** 2))
    img = img + rng.normal(0, 2.0, img.shape)
    return np.repeat(img[:, :, None], 3, axis=2).astype(np.float32)


def test_measure_segment_is_accurate_and_refuses_blends():
    from src.field_check import measure_segment
    m = measure_segment(_window(0.7, -0.4), fwhm=4.2, ap_radius=5.0, r_in=9.0, r_out=14.0)
    assert abs(m['dx'] - 0.7) < 0.05 and abs(m['dy'] + 0.4) < 0.05 and m['snr'] > 20
    # a star ten times brighter 6 px away would pull the position: not measured
    assert measure_segment(_window(0.7, -0.4, star=(6.0, 0.0, 1100.0)), fwhm=4.2, ap_radius=5.0,
                           r_in=9.0, r_out=14.0) is None
    # the same star 13 px away (in the sky annulus only) does not matter
    far = measure_segment(_window(0.7, -0.4, star=(13.0, 0.0, 1100.0)), fwhm=4.2, ap_radius=5.0,
                          r_in=9.0, r_out=14.0)
    assert far is not None and abs(far['dx'] - 0.7) < 0.05
    # nothing there, or a window too small for the apertures
    empty = measure_segment(_window(0, 0, amp=0.0), fwhm=4.2, ap_radius=5.0, r_in=9.0, r_out=14.0)
    assert empty is None or empty['snr'] < 8                 # below the report's SNR floor
    assert measure_segment(_window(0, 0)[10:41, 10:41], fwhm=4.2, ap_radius=5.0, r_in=9.0,
                           r_out=14.0) is None


def test_segment_stacks_fewer_segments_for_short_tracks():
    frames, t, (x0, y0, v) = _scene(seed=4, n=9)
    trk = {'x0': x0 + v[0] * np.median(t), 'y0': y0 + v[1] * np.median(t), 'vx': v[0], 'vy': v[1],
           't_mid': float(np.median(t))}
    segs = segment_stacks(frames, t, trk, half=25)           # 9 frames: one segment of 9
    assert len(segs) == 1 and segs[0]['n_frames'] == 9 and segs[0]['exp_s'] is None
    assert segment_stacks(frames, t, dict(trk, x0=1e4), half=25) == []      # off the frame


def test_frame_exptimes():
    class F:
        def __init__(self, h):
            self.header = h
    assert frame_exptimes_s([F({'EXPTIME': 10}), F({}), F({'EXPTIME': 'x'})]) == [10.0, None, None]



def test_a_hot_pixel_carried_by_the_alignment_is_not_a_mover():
    """A hot pixel walks through the aligned frames as the field drifts over the sensor: a
    straight track, 1-3 px wide among wider stars. The real mover beside it stays."""
    frames, t, (_x0, _y0, v) = _scene(hot_pixel=False)
    ref = _reference(frames)
    for j in range(len(t)):
        x, y = int(round(250 - 1.1 * t[j])), int(round(60 + 0.8 * t[j]))
        frames[j, y, x - 1:x + 2] += np.array([250, 500, 250], np.float32)[:, None]
    res = find_moving_objects(frames, t, ref, fwhm=4.2)
    assert res['n_sharp'] == 1 and 'hot pixel' in format_summary(res)
    trk, = res['tracks']
    assert abs(trk['vx'] - v[0]) < 0.03 and abs(trk['vy'] - v[1]) < 0.03
    assert trk['width_px'] > 0.7 * trk['star_width_px']


def test_a_mover_faint_in_each_frame_is_not_taken_for_a_hot_pixel():
    """At ~6 sigma a frame the brightest pixel is noise; the width must not follow it."""
    for seed in range(4):
        frames, t, _ = _scene(amp=30.0, seed=seed, hot_pixel=False)
        res = find_moving_objects(frames, t, _reference(frames), fwhm=4.2, threshold=4.0)
        assert res['n_sharp'] == 0
