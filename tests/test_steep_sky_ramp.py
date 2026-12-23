"""A sky that ramps steeply across the frame is a gradient, not a nebula
(background._steep_sky_ramp): seen on an Eagle Nebula session as a green slab over the
bottom third of the default picture."""
import numpy as np
import pytest

from src import background as bg

H, W = 480, 720
# Green level down the real stack (Eagle Nebula, 2026-08-25), every 150 rows from row 120
PROFILE = np.array([3439, 3416, 3379, 3390, 3471, 3636, 3790, 3933, 4057, 4164, 4268], float) / 3439


def _sky(ramp=0.0, nebula=0.0, level=2400.0, real=False):
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    t = yy / H
    img = level * (np.interp(t, np.linspace(0, 1, PROFILE.size), PROFILE) if real else 1.0 + ramp * t)
    img += nebula * np.exp(-(((xx - 380) / 120) ** 2 + ((yy - 220) / 90) ** 2))
    return (img[..., None] + rng.normal(0, 40, (H, W, 3))).astype(np.float32)


def _ramp(img):
    lum = bg.luminance(img).astype(np.float64)
    return bg._steep_sky_ramp(bg.gaussian_filter_ds(lum, sigma=20.0), bg._pixel_noise_sigma(lum))[0]


def test_a_steep_ramp_is_found_with_or_without_a_nebula_on_it():
    assert 0.2 < _ramp(_sky(0.30)) < 0.35
    assert _ramp(_sky(real=True)) > 0.15
    assert _ramp(_sky(0.30, nebula=400)) > 0.15


@pytest.mark.parametrize('kw', [dict(ramp=0.065), dict(nebula=1500), dict(ramp=0.05, nebula=4000), {}])
def test_ordinary_gradients_and_nebulae_are_left_alone(kw):
    assert _ramp(_sky(**kw)) == 0.0


def test_a_background_subtracted_stack_is_left_alone():
    assert _ramp(_sky(3.0, level=30.0)) == 0.0


def test_the_bright_half_is_not_masked_but_a_nebula_is():
    mask = bg._dbe_prepare_emission_mask(_sky(nebula=1000, real=True), None, None, False, 'DBE',
                                         diffuse_threshold_sigma=0.25, halpha_sigma=3.0)[0]
    assert mask[-60:].mean() < 0.02
    assert mask[200:240, 360:400].mean() > 0.95
    # galaxy mode has its own handling of edge glow and is not touched
    excl = np.zeros((H, W), np.float32)
    bg._dbe_prepare_emission_mask(_sky(0.30), None, excl, False, 'DBE')


def test_dbe_flattens_a_steep_ramp():
    img = _sky(real=True)
    out = bg.dynamic_background_extraction(img, patch_size=16, diffuse_threshold_sigma=0.25)
    rows = np.median(out[..., 1], axis=1).reshape(12, 40).mean(axis=1)
    assert np.ptp(rows) < 0.05 * np.ptp(np.median(img[..., 1], axis=1))
