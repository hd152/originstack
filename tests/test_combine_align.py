"""``combine`` aligns separately stacked channels (src/channel_combine.align_channels).

Each filter is stacked on its own reference frame and crop, so the channels arrive
offset, and a 2x2-binned colour set comes at half the luminance's scale. The combine
used to stretch them to the luminance's shape and lay them on top of each other: three
coloured copies of every star on a 16" RCOS LRGB set (NGC 7023).
"""
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from src import channel_combine as cc
from src.merge import _detect_stars


def _stars(n, size, seed):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(20, size - 20, (n, 2))
    flux = 10 ** rng.uniform(2.5, 4.5, n)
    return xy, flux


def _render(xy, flux, shape, fwhm, seed):
    h, w = shape
    img = np.zeros(shape, np.float32)
    s = fwhm / 2.3548
    r = int(math.ceil(4 * s))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    for (x, y), f in zip(xy, flux):
        if not (r <= x < w - r - 1 and r <= y < h - r - 1):
            continue
        x0, y0 = int(x), int(y)
        img[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1] += (f / (2 * math.pi * s * s)) * np.exp(
            -((xx - (x - x0)) ** 2 + (yy - (y - y0)) ** 2) / (2 * s * s))
    rng = np.random.default_rng(seed)
    return img + 500.0 + rng.normal(0, 3.0, shape).astype(np.float32)


def _channel(xy, flux, size, rot_deg, scale, shift, crop, seed):
    """The field binned 2x2 (half scale), turned, scaled and shifted, then cropped."""
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    centre = size / 2.0
    p = (xy - centre) * scale
    p = np.column_stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]]) + centre
    p = (p + shift) / 2.0 - 0.25                  # 2x2 binning: pixel centres move by -1/4
    img = _render(p, flux, (size // 2, size // 2), 1.8, seed)
    top, left, bottom, right = crop
    return img[top:size // 2 - bottom, left:size // 2 - right]


def _positions(img):
    s = _detect_stars(img)
    return np.column_stack([np.asarray(s['xcentroid'], float), np.asarray(s['ycentroid'], float)])


def test_binned_offset_channels_land_on_the_luminance_stars():
    size = 1200
    xy, flux = _stars(700, size, 1)
    L = _render(xy, flux, (size, size), 3.6, 2)
    R = _channel(xy, flux, size, 0.05, 1.0, (9.0, -14.0), (3, 7, 0, 11), 3)
    B = _channel(xy, flux, size, -0.08, 1.0006, (-21.0, 6.0), (10, 0, 6, 2), 4)
    ref, out = cc.align_channels(L, {'R': R, 'B': B}, verbose=False)
    assert out['R'].shape == ref.shape == out['B'].shape
    tree = cKDTree(_positions(ref))
    for name in ('R', 'B'):
        d, _ = tree.query(_positions(out[name]))
        ok = d < 3.0
        assert ok.mean() > 0.8, name
        assert np.median(d[ok]) < 0.15, (name, np.median(d[ok]))


def test_crop_leaves_no_uncovered_border():
    size = 800
    xy, flux = _stars(400, size, 5)
    L = _render(xy, flux, (size, size), 3.6, 6)
    G = _channel(xy, flux, size, 0.0, 1.0, (30.0, 24.0), (0, 0, 0, 0), 7)
    ref, out = cc.align_channels(L, {'G': G}, verbose=False)
    # the 15x12 px (luminance) offset leaves a band G does not cover: cut off
    assert ref.shape[0] <= size - 12 and ref.shape[1] <= size - 15
    assert out['G'].min() > 100.0                 # no zero fill left (sky ~500)


def test_unregistrable_channel_is_kept():
    size = 400
    xy, flux = _stars(200, size, 8)
    L = _render(xy, flux, (size, size), 3.6, 9)
    noise = np.random.default_rng(10).normal(500, 3, (size, size)).astype(np.float32)
    ref, out = cc.align_channels(L, {'X': noise}, verbose=False)
    assert out['X'].shape == ref.shape


@pytest.mark.parametrize('corner', [(110, 110), (220, 220)])
def test_channel_that_covers_more_sky_is_matched_whole(corner):
    """A channel larger than the reference was cut to its top-left corner first, and the
    combine was then cropped to what was left of the overlap."""
    size, small = 800, 580
    xy, flux = _stars(500, size, 11)
    top, left = corner
    L = _render(xy, flux, (size, size), 3.6, 12)[top:top + small, left:left + small]
    wide = _render(xy, flux, (size, size), 3.6, 13)
    ref, out = cc.align_channels(L, {'G': wide}, verbose=False)
    assert out['G'].shape == ref.shape
    assert min(ref.shape) >= small - 12
    d, _ = cKDTree(_positions(ref)).query(_positions(out['G']))
    assert np.median(d) < 0.15


def test_unregistrable_larger_channel_is_kept_at_the_reference_size():
    xy, flux = _stars(200, 400, 8)
    L = _render(xy, flux, (400, 400), 3.6, 9)
    noise = np.random.default_rng(10).normal(500, 3, (500, 480)).astype(np.float32)
    ref, out = cc.align_channels(L, {'X': noise}, verbose=False)
    assert out['X'].shape == ref.shape
