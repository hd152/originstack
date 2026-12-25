"""The hot-pixel map against amplifier glow: bright, smooth, and not hot (``build_hot_pixel_map``)."""
import numpy as np
import pytest

from src.debayer import build_hot_pixel_map

SHAPE = (400, 600)


def _dark(seed=0):
    return np.random.default_rng(seed).normal(500.0, 10.0, SHAPE).astype(np.float32)


def _glow(kind):
    y, x = np.mgrid[:SHAPE[0], :SHAPE[1]].astype(np.float32)
    if kind == 'edge':                               # 7.5 ADU a pixel over the last 40 columns
        return np.clip(x - (SHAPE[1] - 41), 0, None) * 7.5
    return 3000.0 * np.exp(-np.hypot(y, x) / 60.0)   # a corner, 50 ADU a pixel at its steepest


@pytest.mark.parametrize('kind', ['edge', 'corner'])
def test_glow_is_not_hot(kind):
    rng = np.random.default_rng(5)
    glow = _glow(kind)
    dark = _dark() + glow + rng.normal(0, 1, SHAPE).astype(np.float32) * np.sqrt(glow)
    marked = build_hot_pixel_map(dark)[glow > 100].mean()
    assert marked < 0.005


@pytest.mark.parametrize('kind', ['edge', 'corner'])
def test_hot_pixels_inside_the_glow_are_found(kind):
    dark = _dark() + _glow(kind)
    hot = [(5, 7), (12, 30), (200, 590), (300, 599), (399, 599), (0, 0)]
    for y, x in hot:
        dark[y, x] += 5000.0
    found = build_hot_pixel_map(dark)
    assert all(found[y, x] for y, x in hot)


def test_clusters_and_hot_columns_stay_hot():
    dark = _dark()
    dark[100:105, 100:105] += 2000.0
    dark[:, 300] += 500.0
    found = build_hot_pixel_map(dark)
    assert found[100:105, 100:105].all()
    assert found[:, 300].all()


def test_a_dark_without_glow_keeps_its_hot_pixels():
    dark = _dark()
    rng = np.random.default_rng(3)
    y, x = rng.integers(0, SHAPE[0], 300), rng.integers(0, SHAPE[1], 300)
    dark[y, x] += rng.uniform(100, 40000, 300).astype(np.float32)
    assert build_hot_pixel_map(dark)[y, x].mean() > 0.98


def test_a_tiny_or_flat_dark_still_works():
    assert build_hot_pixel_map(np.full((4, 4), 100.0, np.float32)).sum() == 0
    assert build_hot_pixel_map(np.full((64, 64), 100.0, np.float32)).sum() == 0
