"""--detail-check (src/detail_check.py): is the finished picture's detail reproduced by the halves?"""
import argparse

import numpy as np
import pytest
from scipy import ndimage

from src import detail_check as dc


def _scene(h=256, w=256, seed=0):
    """Smooth blobs (real structure at 2-8 px) on a flat sky, RGB."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.float64)
    for _ in range(40):
        y, x = rng.uniform(10, h - 10), rng.uniform(10, w - 10)
        s = rng.uniform(1.2, 4.0)
        yy, xx = np.mgrid[0:h, 0:w]
        img += rng.uniform(50, 200) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * s * s))
    return np.repeat((img + 100.0)[..., None], 3, axis=2).astype(np.float32)


def _texture(shape, seed, amp=30.0):
    """Structure a processing chain could invent from one realisation of noise."""
    rng = np.random.default_rng(seed)
    t = ndimage.gaussian_filter(rng.standard_normal(shape[:2]), 1.2) * amp * 4
    return np.repeat(t[..., None], 3, axis=2).astype(np.float32)


def test_half_inputs_embeds_matched_halves_in_the_core():
    rng = np.random.default_rng(1)
    stacked = _scene(120, 140)
    core = (20, 30)
    sl = (slice(20, 100), slice(30, 110))
    # a plain-mean half differs from the real stack by a gain and an offset per channel
    half = (stacked[sl] - 100.0) / 2.5 + 7.0 + rng.normal(0, 0.2, stacked[sl].shape)
    a, b, mask = dc.half_inputs(stacked, half.astype(np.float32), half.astype(np.float32), core)
    assert a.shape == stacked.shape
    np.testing.assert_array_equal(a[:20], stacked[:20])                 # outside: the real stack
    assert np.median(np.abs(a[sl] - stacked[sl])) < 1.0                 # inside: matched half
    assert mask[sl][dc.EDGE_MARGIN:-dc.EDGE_MARGIN, dc.EDGE_MARGIN:-dc.EDGE_MARGIN].all()
    assert not mask[:20].any() and mask.sum() < (80 * 80)


def test_half_inputs_rejects_halves_that_do_not_fit():
    with pytest.raises(ValueError):
        dc.half_inputs(np.zeros((50, 50, 3), np.float32), np.zeros((40, 40, 3), np.float32),
                       np.zeros((40, 40, 3), np.float32), (20, 0))


def test_assess_tells_reproduced_from_invented_detail():
    scene = _scene()
    rng = np.random.default_rng(2)
    noise = lambda: rng.normal(0, 1.0, scene.shape).astype(np.float32)  # noqa: E731
    left = np.zeros(scene.shape, bool)
    left[:, :96] = True
    # the chain invents a different texture from each input's noise, on the left only
    final = scene + noise() + np.where(left, _texture(scene.shape, 10), 0)
    pa = scene + noise() + np.where(left, _texture(scene.shape, 11), 0)
    pb = scene + noise() + np.where(left, _texture(scene.shape, 12), 0)
    res = dc.assess(final, pa, pb)
    s = res['support']
    inv = np.isfinite(s[:, 10:86])
    assert inv.mean() > 0.5                                   # the invented texture is claimed
    assert np.nanmedian(s[:, 10:86]) < dc.UNSUPPORTED          # ... and not reproduced
    real = np.isfinite(s[:, 120:246])
    assert real.any()
    assert np.nanmedian(s[:, 120:246]) > dc.SUPPORTED          # the blobs are
    assert res['regions'] and res['regions'][0]['x'] < 96


def test_assess_without_invention_reproduces_almost_everything():
    scene = _scene(seed=3)
    rng = np.random.default_rng(4)
    res = dc.assess(scene + rng.normal(0, 1.0, scene.shape), scene + rng.normal(0, 1.4, scene.shape),
                    scene + rng.normal(0, 1.4, scene.shape))
    assert res['reproduced_power'] > 0.85
    assert all(b['reproduced_power'] is None or b['reproduced_power'] > 0.7 for b in res['bands'])


def test_run_detail_check_end_to_end(tmp_path):
    """The pipeline entry with a stand-in Phase 4 that sharpens hard (amplifies each input's own
    noise): the fine scale is flagged, the files are written, the real result is untouched."""
    scene = _scene(seed=5)
    rng = np.random.default_rng(6)
    linear = scene + rng.normal(0, 1.0, scene.shape).astype(np.float32)
    half_a = scene + rng.normal(0, 1.4, scene.shape).astype(np.float32)
    half_b = scene + rng.normal(0, 1.4, scene.shape).astype(np.float32)

    def pp(img, args, final, stats):
        blur = ndimage.gaussian_filter(img, (0.8, 0.8, 0))
        return img + 6.0 * (img - blur)

    args = argparse.Namespace(_halves=(half_a, half_b, 5, 5), _halves_core=(0, 0), stretch='ghs')
    final_img = pp(linear.copy(), args, None, None)
    keep = final_img.copy()
    out = tmp_path / "stack.fits"
    res = dc.run_detail_check(final_img, linear, args, [], None, pp, str(out))
    assert res is not None
    np.testing.assert_array_equal(final_img, keep)
    fine, medium = res['bands'][0], res['bands'][2]
    # the amplified noise is claimed detail over most of the frame and is not reproduced ...
    assert fine['claimed_fraction'] > 0.5 and fine['unreproduced_area'] > 0.5
    # ... while the real blobs at the coarse scale are
    assert medium['reproduced_area'] > 0.9
    for suffix in ('_detail_check.fits', '_detail_check.json'):
        assert (tmp_path / f"stack{suffix}").exists()


def test_run_detail_check_without_halves_says_why(capsys):
    args = argparse.Namespace(_halves=None)
    assert dc.run_detail_check(np.zeros((8, 8, 3)), np.zeros((8, 8, 3)), args, [], None,
                               lambda *a: a[0], "x.fits") is None
    assert "no half-stacks" in capsys.readouterr().out


def test_overlay_outlines_unconfirmed_detail_only_by_default():
    sup = np.full((60, 90), np.nan, np.float32)
    sup[10:50, 5:30] = 0.9                       # confirmed area
    sup[10:50, 55:85] = 0.05                     # unconfirmed area
    sup[2, 45] = 0.05                            # a one-pixel speck: not drawn
    rgba = dc.overlay_rgba(sup)
    assert rgba[..., 3][:, :40].max() == 0       # nothing over the confirmed area by default
    right = rgba[:, 50:]
    assert right[..., 3].max() == dc._EDGE_ALPHA and right[..., 0].max() > right[..., 2].max()
    assert rgba[30, 70, 3] == dc._FILL_ALPHA     # inside: a faint fill, not a solid tint
    assert rgba[..., 3][:6, 40:50].max() == 0
    both = dc.overlay_rgba(sup, confirmed=True)
    left = both[:, :40]
    assert left[..., 3].max() == dc._EDGE_ALPHA and left[..., 2].max() > left[..., 0].max()
    out = dc.overlay(np.full((60, 90, 3), 100, np.uint8), sup)
    assert out[30, 70, 0] > out[30, 70, 2] and (out[30, 15] == 100).all()


def test_muted_previews_and_publish_image():
    from src.ui_events import UIEvents
    ui = UIEvents()
    ui.attach()
    img = _scene(32, 32)
    with ui.muted_previews():
        ui.preview(img, "hidden step", min_interval=0)
    assert ui.named_jpeg('hidden-step') is None
    ui.publish_image(np.zeros((20, 30, 3), np.uint8), 'real-detail', 'Real detail')
    assert ui.named_jpeg('real-detail')
    ui.preview(img, "shown step", min_interval=0)
    assert ui.named_jpeg('shown-step')
