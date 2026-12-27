"""The automatic white point of a small bright target (a galaxy, a globular cluster, a planetary
nebula): its core used to come out as a burnt or flat grey disc (io_fits._raised_core_white)."""
import argparse

import numpy as np
import pytest

import src.io_fits as iof
from src.debayer import luminance
from src.models import Config

KW = dict(stretch='ghs', ghs_b=9.1, ghs_sp=0.127, ghs_hp=0.92, black_sigma=0.1)
H, W = 700, 1000
YY, XX = np.mgrid[:H, :W]
R = np.hypot(YY - 350, XX - 500)


def _field(seed=0, stars=250):
    """Sky with stars far brighter than any core here: they set the top of the old roll-off."""
    rng = np.random.default_rng(seed)
    img = (500.0 + rng.normal(0, 20.0, (H, W, 3))).astype(np.float32)
    for _ in range(stars):
        y, x, peak = rng.uniform(10, H - 10), rng.uniform(10, W - 10), 10 ** rng.uniform(3.3, 5.0)
        if np.hypot(y - 350, x - 500) < 150:
            continue
        y0, x0 = int(y) - 8, int(x) - 8
        sl = np.s_[max(y0, 0):y0 + 17, max(x0, 0):x0 + 17]
        img[sl] += (peak * np.exp(-((YY[sl] - y) ** 2 + (XX[sl] - x) ** 2) / 3.2))[..., None].astype(np.float32)
    return img


def _galaxy(color=(1.0, 1.0, 1.0)):
    """A disk and a bright bulge with a dust lane across it (30% darker)."""
    light = 1500.0 * np.exp(-R / 45.0) + 9000.0 * np.exp(-(R / 22.0) ** 2)
    lane = (np.abs(YY - 360) < 3) & (R < 30)
    light = np.where(lane, 0.7 * light, light)
    return _field() + (light[..., None] * np.asarray(color)).astype(np.float32), lane


def _off(monkeypatch, img, **kw):
    with monkeypatch.context() as m:
        m.setattr(Config, 'PREVIEW_CORE_WHITE_MAX_PEAK', 0.0)
        return iof.render_preview_float(img, **{**KW, **kw})


@pytest.mark.parametrize('stretch', ['ghs', 'masked', 'oklab', 'clahe'])
def test_the_core_shows_its_dust_lane_and_the_faint_light_stays(stretch, monkeypatch):
    img, lane = _galaxy()
    info = {}
    new = luminance(iof.render_preview_float(img, info=info, **{**KW, 'stretch': stretch}))
    old = luminance(_off(monkeypatch, img, stretch=stretch))
    assert info['core_white'] and info['white_pct'] > Config.PREVIEW_WHITE_PCT and 'lifted' not in info
    beside = (np.abs(YY - 351) < 2) & (np.abs(XX - 500) < 8)
    lane = lane & (np.abs(XX - 500) < 8)
    assert new[beside].mean() - new[lane].mean() > 2.0 * max(old[beside].mean() - old[lane].mean(), 0.02)
    disk = (R > 70) & (R < 100)
    # 'masked' blends in a second curve, matched at one level too: M27's outer light is within 10%
    near = 0.2 if stretch == 'masked' else 0.15
    assert abs(np.median(new[disk]) - np.median(old[disk])) < near * np.median(old[disk])


def test_a_bright_star_is_not_a_core(monkeypatch):
    """A saturated star's top is many times its rim; raising white for it would dim the target."""
    img = _field(stars=60)
    img += np.minimum(4e5 * np.exp(-R / 4.5), 6e4)[..., None].astype(np.float32)
    lum = luminance(img)
    med, sig = iof._sky_stats(lum)
    white, _ = iof._preview_white(lum, med, sig, 99.5, med)
    assert ((lum > white) & (R < 60)).sum() > Config.PREVIEW_CORE_WHITE_MIN_PIXELS
    info = {}
    np.testing.assert_array_equal(iof.render_preview_float(img, info=info, **KW), _off(monkeypatch, img))
    assert 'core_white' not in info


@pytest.mark.parametrize('kw', [
    {'black_sigma': -0.5},                       # a nebula preset: the roll-off and the lift
    {'white_pct': 99.5}, {'nebula_auto': False},     # the user's own white point, the switch off
    {'stretch': 'multiscale'}, {'stretch': 'object'}])
def test_other_cases_are_left_alone(kw, monkeypatch):
    img, _ = _galaxy()
    np.testing.assert_array_equal(iof.render_preview_float(img, **{**KW, **kw}), _off(monkeypatch, img, **kw))


def test_a_strongly_coloured_core_that_white_cannot_clear_keeps_its_colour(monkeypatch):
    """The Ring Nebula in a field with few stars: no percentile is above the ring, which went white."""
    img = _field(stars=0)
    ring = np.where(R < 28, 1300.0 + 1700.0 * np.exp(-0.5 * ((R - 20.0) / 4.0) ** 2), 0.0)
    img += (ring[..., None] * np.array([0.34, 1.12, 0.95])).astype(np.float32)
    info = {}
    out = iof.render_preview_float(img, info=info, **{**KW, 'black_sigma': 0.86})
    assert 'core_white' not in info
    rgb = out[(R > 18) & (R < 22)].mean(axis=0)
    assert rgb[1] - rgb[0] > 0.4


def test_the_settings_it_reports_give_the_same_picture_by_hand():
    """The stretch editor hands the automatic's values to its sliders when the user takes over."""
    from src import stretch_editor as se
    img, _ = _galaxy()
    info = {}
    auto = iof.render_preview_float(img, info=info, **KW)
    given = se.clamp_params({k: info[k] for k in ('ghs_b', 'ghs_sp', 'white_pct')})
    hand = iof.render_preview_float(img, **{**KW, **given, 'nebula_auto': False})
    np.testing.assert_allclose(auto, hand, atol=2e-3)


def test_a_combined_run_keeps_what_phase_4_found_out_for_the_preview(monkeypatch):
    """Phase 4 of combined sessions runs on a copy of the settings. The noise scale stayed behind
    in the copy, and the preview's white point came out several times too low (M51)."""
    from src import cli, postprocess

    def phase4(img, args, final, stats):
        args._preview_noise_scale, args._preview_sky_ref = 9.2, (1.0, 2.0)
        return img
    monkeypatch.setattr(postprocess, 'postprocess_stack', phase4)
    eff = argparse.Namespace(output='x.fits')
    cli._postprocess_combined(np.zeros((8, 8, 3), np.float32), eff, 'new.fits')
    kw = iof.preview_stretch_kw(eff)
    assert kw['noise_scale'] == 9.2 and kw['sky_ref'] == (1.0, 2.0)
