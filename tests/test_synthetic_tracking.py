"""Synthetic tracking: shift-and-add search for movers below single-frame detection."""
import csv

import numpy as np

from src import synthetic_tracking as st
from src.moving_objects import write_tracks_csv
from tests._helpers import near

_H, _W, _N, _SPAN, _FWHM = 200, 260, 48, 30.0, 4.0


def _scene(snr_frame=1.6, v=(0.45, -0.25), seed=0, mover=True, variable=False):
    """N aligned frames of sky noise and a few stars; optionally one faint point source moving
    at v px/min (SNR ``snr_frame`` per frame for an ideal matched filter), optionally a star
    whose brightness changes from frame to frame (a fixed source)."""
    rng = np.random.default_rng(seed)
    s = _FWHM / 2.355
    sigma = 20.0
    yy, xx = np.mgrid[:_H, :_W].astype(np.float32)
    t = np.linspace(0, _SPAN, _N)
    amp = snr_frame * sigma * np.sqrt(4 * np.pi * s * s) / (2 * np.pi * s * s)
    sr = np.random.default_rng(7)
    stars = [(sr.uniform(20, _H - 20), sr.uniform(20, _W - 20), sr.uniform(800, 6000))
             for _ in range(12)]
    frames = np.empty((_N, _H, _W), np.float32)
    x0, y0 = 120.0, 90.0
    for j in range(_N):
        img = np.full((_H, _W), 500.0, np.float32)
        sj = s * (1 + 0.05 * rng.normal())
        for cy, cx, a in stars:
            p = near((_H, _W), cy, cx, sj)
            img[p] += a * np.exp(-((yy[p] - cy) ** 2 + (xx[p] - cx) ** 2) / (2 * sj * sj))
        if variable:
            img += (150.0 + 120.0 * np.sin(j / 3.0)) * np.exp(
                -((yy - 150) ** 2 + (xx - 60) ** 2) / (2 * s * s))
        if mover:
            mx, my = x0 + v[0] * (t[j] - _SPAN / 2), y0 + v[1] * (t[j] - _SPAN / 2)
            img += amp * np.exp(-((yy - my) ** 2 + (xx - mx) ** 2) / (2 * s * s))
        img += rng.normal(0, sigma, img.shape).astype(np.float32)
        frames[j] = img
    src = {'flux': np.array([a * 2 * np.pi * s * s for *_, a in stars]),
           'xcentroid': np.array([c[1] for c in stars]),
           'ycentroid': np.array([c[0] for c in stars])}
    return frames, t, (x0, y0, v), src


def _search(frames, t, src):
    return st.search(frames, t, np.median(frames, axis=0), fwhm=_FWHM, sources=src, max_speed=0.8)


def test_finds_a_mover_too_faint_for_single_frames():
    frames, t, (x0, y0, v), src = _scene()
    res = _search(frames, t, src)
    hits = [k for k in res['tracks'] if np.hypot(k['x0'] - x0, k['y0'] - y0) < 4]
    assert len(hits) == 1
    trk = hits[0]
    assert trk['method'] == 'synthetic'
    assert trk['snr_sum'] >= st.DEFAULT_SNR
    assert np.hypot(trk['vx'] - v[0], trk['vy'] - v[1]) < 0.15
    # each frame alone: far below the per-frame search's 5 sigma
    assert trk['mean_snr'] < 2.0
    assert len(res['tracks']) == 1


def test_empty_sky_gives_nothing():
    for seed in (1, 2):
        frames, t, _, src = _scene(mover=False, seed=seed)
        assert _search(frames, t, src)['tracks'] == []


def test_a_fixed_variable_source_is_not_a_mover():
    frames, t, _, src = _scene(mover=False, variable=True, seed=3)
    res = _search(frames, t, src)
    assert all(np.hypot(k['x0'] - 60, k['y0'] - 150) > 8 for k in res['tracks'])


def test_merge_keeps_only_new_tracks():
    linked = [{'x0': 100.0, 'y0': 50.0, 'vx': 0.5, 'vy': 0.0, 't_mid': 10.0}]
    same = {'x0': 102.5, 'y0': 50.0, 'vx': 0.5, 'vy': 0.0, 't_mid': 15.0}   # 2.5 min on: x 102.5
    other = {'x0': 30.0, 'y0': 160.0, 'vx': 0.2, 'vy': 0.1, 't_mid': 15.0}
    assert st.merge_new(linked, [same, other], fwhm=4.0) == [other]


def test_csv_marks_the_method(tmp_path):
    frames, t, _, src = _scene()
    res = _search(frames, t, src)
    path = tmp_path / 'm.csv'
    write_tracks_csv(res, str(path))
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    assert rows and rows[0]['method'] == 'synthetic'
    assert 'synthetic' in st.format_summary(res).lower()


def test_shift_add_moves_content_the_right_way():
    img = np.zeros((10, 10), np.float32)
    img[5, 7] = 1.0
    acc = np.zeros_like(img)
    st._shift_add(acc, img, 2, 1)          # acc[y, x] = img[y + 1, x + 2]
    assert acc[4, 5] == 1.0 and acc.sum() == 1.0
