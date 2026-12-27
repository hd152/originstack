"""Phase 4 image-quality changes (2026-10): colour-preserving stretch,
noise-relative anisotropic diffusion threshold, Gaia colour calibration of the
linear stack before Phase 4."""
import argparse

import numpy as np
import pytest

from src.denoising import generalized_hyperbolic_stretch
from src.io_fits import colour_preserving_stretch, render_preview_uint8
from tests._helpers import near

LUMA = np.array([0.299, 0.587, 0.114])


def _coloured_stars(H=128, seed=0):
    """Sky + noise + a red, a blue and a yellow star of different brightness."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :H]
    img = np.full((H, H, 3), 500.0)
    stars = [((30, 30), 4000.0, (1.0, 0.6, 0.35)),     # red, moderate
             ((90, 40), 9000.0, (0.45, 0.7, 1.0)),     # blue, bright
             ((60, 100), 2500.0, (1.0, 0.9, 0.6))]     # yellow, faint
    for (cy, cx), amp, col in stars:
        prof = amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 1.8 ** 2))
        img += prof[..., None] * np.array(col)
    return (img + rng.normal(0, 10, img.shape)).astype(np.float32), stars


# ---------------------------------------------------------------- stretch

def test_preserve_keeps_rgb_ratios_and_luminance():
    rgb = np.array([[[0.30, 0.20, 0.10], [0.05, 0.10, 0.30]]], np.float32) * 100
    black, white, sky = 0.0, 100.0, 0.1
    lum = rgb @ LUMA
    T = generalized_hyperbolic_stretch(lum, b=6, SP=0.1, black_point=black, white_point=white)
    out = colour_preserving_stretch(rgb, T, black, white, sky)
    for i in range(2):
        r_in = rgb[0, i] / rgb[0, i].sum()
        r_out = out[0, i] / out[0, i].sum()
        np.testing.assert_allclose(r_out, r_in, atol=1e-5)
    np.testing.assert_allclose(out[0] @ LUMA, T[0], atol=1e-5)


def test_preserve_over_range_keeps_hue_and_saturation():
    # A saturated red whose luminance maps near 1: R would exceed 1.
    rgb = np.array([[[95.0, 20.0, 10.0]]], np.float32)
    T = np.array([[0.6]])
    out = colour_preserving_stretch(rgb, T, 0.0, 100.0, 0.1)
    assert out.max() == pytest.approx(1.0) and out.min() >= 0.0
    np.testing.assert_allclose(out[0, 0] / out[0, 0].sum(), rgb[0, 0] / rgb[0, 0].sum(),
                               atol=1e-5)
    # A core at display white goes white instead of a flat saturated disc ...
    core = colour_preserving_stretch(np.array([[[45.0, 70.0, 100.0]]], np.float32),
                                     np.array([[1.0]]), 0.0, 70.0, 0.1)
    assert core.min() > 0.95
    # ... while one well below it keeps its colour
    mid = colour_preserving_stretch(np.array([[[30.0, 45.0, 70.0]]], np.float32),
                                    np.array([[0.5]]), 0.0, 100.0, 0.1)
    assert mid[0, 0, 2] > 1.5 * mid[0, 0, 0]


def test_preserve_greys_the_noise_floor():
    rgb = np.array([[[1.0, -1.0, 0.5]]], np.float32)       # just above black, noise
    T = np.array([[0.002]])
    out = colour_preserving_stretch(rgb, T, 0.0, 100.0, sky_sigma=5.0)
    assert np.ptp(out[0, 0]) < 1e-3                        # no colour speckle


def test_preserve_keeps_star_colours_channel_mode_shifts_them():
    img, stars = _coloured_stars()
    lum = img @ LUMA.astype(np.float32)
    black, white = float(np.median(lum)), float(lum.max())
    kw = dict(b=8.0, SP=0.1, black_point=black, white_point=white)
    pres = colour_preserving_stretch(img, generalized_hyperbolic_stretch(lum, **kw),
                                     black, white, 10.0)
    chan = np.stack([generalized_hyperbolic_stretch(img[..., c], **kw) for c in range(3)], 2)
    sky = np.median(img, axis=(0, 1))
    for (cy, cx), _amp, _col in stars:
        for dx, tol in ((3, 0.05),):                       # wing (cores fade to white)
            lin = img[cy, cx + dx] - sky
            ci_lin = np.log(lin[2] / lin[0])
            ci_p = np.log(pres[cy, cx + dx, 2] / pres[cy, cx + dx, 0])
            ci_c = np.log(chan[cy, cx + dx, 2] / chan[cy, cx + dx, 0])
            assert abs(ci_p - ci_lin) < abs(ci_c - ci_lin)
            if tol is not None:
                assert abs(ci_p - ci_lin) < tol


def test_channel_mode_is_the_old_per_channel_curve():
    img, _ = _coloured_stars()
    out = render_preview_uint8(img, stretch='ghs', ghs_b=8.0, ghs_sp=0.1, color='channel')
    lum = img @ LUMA.astype(np.float32)
    from src.io_fits import _sky_stats
    med, _ = _sky_stats(lum)
    white = float(np.percentile(lum, 99.5))
    ref = np.stack([generalized_hyperbolic_stretch(img[..., c], b=8.0, SP=0.1, LP=0.0, HP=0.95,
                                                   black_point=med, white_point=white)
                    for c in range(3)], axis=2)
    np.testing.assert_array_equal(out, np.clip(np.rint(ref * 255), 0, 255).astype(np.uint8))


def test_stretch_color_flag_parses():
    from src import cli
    assert cli.parse_args(['-d', '.']).stretch_color == 'preserve'
    assert cli.parse_args(['-d', '.', '--stretch-color', 'preserve']).stretch_color == 'preserve'
    assert cli.parse_args(['-d', '.', '--stretch-color', 'channel']).stretch_color == 'channel'


# ---------------------------------------------------------------- aniso kappa

def test_aniso_kappa_scales_with_noise():
    from src.postprocess import _aniso_kappa
    rng = np.random.default_rng(3)
    a = (100 + rng.normal(0, 10, (128, 128, 3))).astype(np.float32)
    b = (100 + rng.normal(0, 40, (128, 128, 3))).astype(np.float32)
    ka, kb = _aniso_kappa(a, None), _aniso_kappa(b, None)
    assert 3.0 < kb / ka < 5.0
    assert _aniso_kappa(a, 2.0) == pytest.approx(4 * _aniso_kappa(a, 0.5))


def test_old_saved_aniso_kappa_is_ignored(tmp_path):
    from src import cli
    cfg = tmp_path / 'c.toml'
    cfg.write_text('aniso_kappa = 30.0\n')
    args = cli.parse_args(['-d', '.'])
    cli.load_config_file(str(cfg), args)
    assert not hasattr(args, 'aniso_kappa')
    assert args.aniso_kappa_sigma == 1.0


# ---------------------------------------------------------------- colour calibration

def test_colour_calibration_flags():
    from src import cli
    assert cli.parse_args(['-d', '.']).color_calibrate is True
    assert cli.parse_args(['-d', '.', '--no-color-calibrate']).color_calibrate is False
    assert cli.parse_args(['-d', '.', '--color-calibrate']).color_calibrate is True
    assert cli.parse_args(['-d', '.']).color_calibrate_method == 'solar'


def _star_field_with_colour_law(n=60, H=600, seed=5, gain=(0.8, 1.0, 1.4)):
    """Stars whose true B/R follows a Gaia-like colour law, seen through
    channel gains the calibration has to undo."""
    from src.photometry import GaiaMatch
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :H]
    img = np.full((H, H, 3), 200.0)
    xs = rng.uniform(30, H - 30, n)
    ys = rng.uniform(30, H - 30, n)
    bp_rp = rng.uniform(0.2, 1.8, n)
    amps = rng.uniform(800, 4000, n)
    for x, y, c, a in zip(xs, ys, bp_rp, amps):
        # true flux ratios: B/R and G/R fall with redder BP-RP; 1 at solar 0.82
        br = 10 ** (-0.4 * 1.1 * (c - 0.82))
        gr = 10 ** (-0.4 * 0.5 * (c - 0.82))
        s = near((H, H), y, x, 1.5)
        prof = a * np.exp(-((yy[s] - y) ** 2 + (xx[s] - x) ** 2) / (2 * 1.5 ** 2))
        img[s] += prof[..., None] * (np.array([1.0, gr, br]) * np.array(gain))
    img += rng.normal(0, 3, img.shape)
    gm = GaiaMatch(source_id=np.arange(n), ra=np.zeros(n), dec=np.zeros(n), x=xs, y=ys,
                   g=np.full(n, 12.0), bp=12.0 + bp_rp / 2, rp=12.0 - bp_rp / 2,
                   det_peak=amps * 1.2, fwhm=3.5, ap_radius=6, r_in=9.0,
                   r_out=15.0, field_ra=0.0, field_dec=0.0, plate_scale=1.0)
    return img.astype(np.float32), gm, gain


def test_solar_fit_makes_g2v_white(monkeypatch):
    import src.photometry as ph
    from src import color_calibrate as cc
    img, gm, gain = _star_field_with_colour_law()
    monkeypatch.setattr(ph, 'match_gaia_field', lambda *a, **k: gm)
    res = cc.fit_channel_scales_solar(img, header=None)
    assert res is not None
    (sr, sg, sb), info = res
    assert sg == 1.0
    np.testing.assert_allclose(sr * gain[0], sg * gain[1], rtol=0.03)
    np.testing.assert_allclose(sb * gain[2], sg * gain[1], rtol=0.03)
    assert info['n'] >= 15


def test_solar_fit_declines_with_too_few_stars(monkeypatch):
    import src.photometry as ph
    from src import color_calibrate as cc
    img, gm, _ = _star_field_with_colour_law(n=8)
    monkeypatch.setattr(ph, 'match_gaia_field', lambda *a, **k: gm)
    assert cc.fit_channel_scales_solar(img, header=None) is None


def test_solar_fit_with_camera_slopes_on_a_sparse_field(monkeypatch):
    # too few stars for a free fit: the camera profile's slopes leave only the
    # intercepts to fit (src/camera_profile.py colour_slopes)
    import src.photometry as ph
    from src import color_calibrate as cc
    # a field large enough that the 99.99th-percentile saturation guard sits on
    # the sky, as on a real frame, not on the eight star peaks
    img, gm, gain = _star_field_with_colour_law(n=10, H=1500)
    monkeypatch.setattr(ph, 'match_gaia_field', lambda *a, **k: gm)
    res = cc.fit_channel_scales_solar(img, header=None, slope_prior=(1.1, 0.5))
    assert res is not None
    (sr, sg, sb), info = res
    assert info['prior'] and info['n'] < 15
    np.testing.assert_allclose(sr * gain[0], sg * gain[1], rtol=0.03)
    np.testing.assert_allclose(sb * gain[2], sg * gain[1], rtol=0.03)


def test_solar_fit_requeries_fainter_on_a_saturated_rich_field(monkeypatch):
    # the brightest-first catalogue rows of a rich field are all saturated: query again
    # from just fainter than the faintest saturated star
    import dataclasses

    import src.photometry as ph
    from src import color_calibrate as cc
    img, gm, gain = _star_field_with_colour_law()
    ceiling = float(img.mean(axis=2).max())
    bright = dataclasses.replace(gm, det_peak=np.full(len(gm.x), 2.0 * ceiling),
                                 g=np.linspace(9.0, 12.5, len(gm.x)))
    calls = []

    def fake(*a, min_g=None, **k):
        calls.append(min_g)
        return bright if min_g is None else gm
    monkeypatch.setattr(ph, 'match_gaia_field', fake)
    res = cc.fit_channel_scales_solar(img, header=None)
    # (a third call is the deeper query a thin magnitude slice triggers; it adds
    # nothing here, every star of it is already matched)
    assert len(calls) >= 2 and calls[0] is None and 12.0 < calls[1] <= 12.5
    (sr, sg, sb), info = res
    np.testing.assert_allclose(sb * gain[2], sg * gain[1], rtol=0.03)


def test_solar_fit_ignores_camera_slopes_when_stars_suffice(monkeypatch):
    import src.photometry as ph
    from src import color_calibrate as cc
    img, gm, gain = _star_field_with_colour_law()
    monkeypatch.setattr(ph, 'match_gaia_field', lambda *a, **k: gm)
    (sr, sg, sb), info = cc.fit_channel_scales_solar(img, header=None, slope_prior=(0.3, 0.1))
    assert not info['prior'] and info['slope_br'] == pytest.approx(1.1, abs=0.1)
    np.testing.assert_allclose(sb * gain[2], sg * gain[1], rtol=0.03)


def test_colour_calibrate_stack_scales_both_arrays(monkeypatch):
    from src import color_calibrate as cc
    from src import pipeline
    monkeypatch.setattr(cc, 'calibrate_linear_stack', cc.calibrate_linear_stack.__wrapped__)
    monkeypatch.setattr(cc, 'fit_channel_scales_solar',
                        lambda img, header, **k: ((0.5, 1.0, 2.0), dict(
                            n=20, slope_br=1.0, slope_gr=0.5, scatter_br=0.05)))
    # a colour stack (distinct channels): identical ones are a mono stack, which skips the step
    stacked = np.ones((4, 4, 3), np.float32) * np.float32([1.0, 2.0, 4.0])
    fits_copy = stacked.copy()
    args = argparse.Namespace(color_calibrate=True, color_calibrate_method='solar',
                              verbose=False, _stack_wcs={'CTYPE1': ('RA---TAN', '')})
    pipeline._colour_calibrate_stack(args, stacked, fits_copy)
    np.testing.assert_array_equal(stacked[0, 0], [0.5, 2.0, 8.0])
    np.testing.assert_array_equal(fits_copy[0, 0], [0.5, 2.0, 8.0])
    assert args._colcal_scales == (0.5, 1.0, 2.0)
    from astropy.io import fits
    h = fits.Header()
    pipeline._colcal_header(h, args._colcal_scales)
    assert h['COLCAL'] is True and h['COLCAL_B'] == 2.0


@pytest.mark.parametrize('reason, shown', [
    (None, 'not enough well-measured Gaia stars'),
    ('star colours disagree by 0.56 mag', 'star colours disagree by 0.56 mag')])
def test_colour_calibrate_stack_says_why_it_skipped(monkeypatch, capsys, reason, shown):
    from src import color_calibrate as cc
    from src import pipeline
    monkeypatch.setattr(cc, 'calibrate_linear_stack', cc.calibrate_linear_stack.__wrapped__)

    def refuse(img, header, reasons=None, **k):
        if reason:
            reasons.append(reason)
    monkeypatch.setattr(cc, 'fit_channel_scales_solar', refuse)
    stacked = np.ones((4, 4, 3), np.float32) * np.float32([1.0, 2.0, 4.0])
    args = argparse.Namespace(color_calibrate=True, color_calibrate_method='solar',
                              verbose=False, _stack_wcs={'CTYPE1': ('RA---TAN', '')})
    pipeline._colour_calibrate_stack(args, stacked)
    assert f'Colour calibration: {shown} -- skipped' in capsys.readouterr().out
    assert args._colcal_scales is None and stacked.max() == 4.0


def test_colour_calibrate_stack_leaves_data_alone_when_off_or_failing(monkeypatch):
    from src import color_calibrate as cc
    from src import pipeline
    stacked = np.ones((4, 4, 3), np.float32)
    args = argparse.Namespace(color_calibrate=False, verbose=False,
                              _stack_wcs={'CTYPE1': ('RA---TAN', '')})
    pipeline._colour_calibrate_stack(args, stacked)
    assert args._colcal_scales is None and stacked.max() == 1.0

    monkeypatch.setattr(cc, 'calibrate_linear_stack', cc.calibrate_linear_stack.__wrapped__)

    def boom(*a, **k):
        raise RuntimeError("network down")
    monkeypatch.setattr(cc, 'fit_channel_scales_solar', boom)
    args.color_calibrate, args.color_calibrate_method = True, 'solar'
    pipeline._colour_calibrate_stack(args, stacked)
    assert args._colcal_scales is None and stacked.max() == 1.0
    args._stack_wcs = None
    pipeline._colour_calibrate_stack(args, stacked)
    assert args._colcal_scales is None


# ---------------------------------------------------------------- star reduction

def _star_grid(H=300, sigma=1.6, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :H]
    img = np.full((H, H, 3), 500.0)
    pos = [(40 + 45 * (i // 6), 40 + 45 * (i % 6)) for i in range(30)]
    for y, x in pos:
        img += (3000 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2)))[..., None] \
            * np.array([1.0, 0.8, 0.6])
    img = (img + rng.normal(0, 10, img.shape)).astype(np.float32)
    from astropy.table import Table
    src = Table({'xcentroid': np.array([p[1] for p in pos], float),
                 'ycentroid': np.array([p[0] for p in pos], float),
                 'flux': np.ones(len(pos))})
    return img, src, pos


def test_shrink_stars_narrows_without_blurring_or_touching_noise():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
    from common_star_fwhm import _gauss_fit

    from src.denoising import shrink_stars
    img, src, pos = _star_grid()
    lum = lambda a: a @ LUMA  # noqa: E731
    out = shrink_stars(img, src, 3.77, amount=0.5)
    f0 = np.array([_gauss_fit(lum(img), x, y)[0] for y, x in pos])
    f1 = np.array([_gauss_fit(lum(out), x, y)[0] for y, x in pos])
    p0 = np.array([lum(img)[y, x] for y, x in pos])
    p1 = np.array([lum(out)[y, x] for y, x in pos])
    assert np.median(f1 / f0) == pytest.approx(1 / np.sqrt(1.5), abs=0.03)
    assert np.median(p1 / p0) > 0.97                       # peak kept
    sky = (slice(0, 20), slice(0, 20))
    np.testing.assert_array_equal(out[sky], img[sky])      # noise untouched away from stars
    for y, x in pos[:5]:                                   # colour kept
        r0 = (img[y, x] - 500)[2] / (img[y, x] - 500)[0]
        r1 = (out[y, x] - 500)[2] / (out[y, x] - 500)[0]
        assert r1 == pytest.approx(r0, rel=0.05)


def test_shrink_stars_leaves_no_moat_around_a_haloed_star():
    """A bright star whose Moffat halo still falls across the background annulus: the
    reduced profile must fall monotonically outward. With B the median of the whole
    annulus and a 0.5 FWHM taper it dipped below the halo just inside 2.5 FWHM and rose
    again (11-47 sky sigma on a denoised stack)."""
    from astropy.table import Table

    from src.denoising import shrink_stars
    fwhm, beta = 5.3, 2.0
    alpha = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    yy, xx = np.mgrid[:161, :161]
    r = np.hypot(yy - 80, xx - 80)
    star = 60000.0 * (1 + (r / alpha) ** 2) ** -beta
    rng = np.random.default_rng(0)
    img = (500.0 + star[..., None] + rng.normal(0, 1.0, (161, 161, 3))).astype(np.float32)
    src = Table({'xcentroid': [80.0], 'ycentroid': [80.0], 'flux': [1.0]})
    out = shrink_stars(img, src, fwhm, amount=0.5) @ LUMA
    prof = np.array([out[(r >= k) & (r < k + 1)].mean() for k in range(30)])
    assert prof[2] < (img @ LUMA)[80, 82] * 0.99              # it did shrink
    rise = np.maximum(np.diff(prof), 0).max()                 # largest outward increase
    assert rise < 10.0          # old code: 93 ADU (a 157 ADU moat); now ~6 (the 1 px fade)


def test_shrink_stars_leaves_a_galaxys_texture_under_a_star():
    """A star on granular galaxy light: the light inside the star's radius that is not
    the star must keep its level. Taken pixel by pixel, every bright grain above the
    ring's median counted as star wing and lost most of itself, and each star on the
    Andromeda disk left a disc darker than the disk around it."""
    from astropy.table import Table

    from src.denoising import shrink_stars
    rng = np.random.default_rng(1)
    H = 201
    yy, xx = np.mgrid[:H, :H]
    texture = 300.0 * np.abs(rng.normal(0, 1, (H, H)))      # skewed, like unresolved stars
    from scipy import ndimage
    texture = ndimage.gaussian_filter(texture, 1.0) * 3
    fwhm = 6.0
    s = fwhm / 2.3548
    star = 20000.0 * np.exp(-((yy - 100) ** 2 + (xx - 100) ** 2) / (2 * s * s))
    img = (1000.0 + texture + star)[..., None] * np.ones(3)
    img = img.astype(np.float32)
    src = Table({'xcentroid': [100.0], 'ycentroid': [100.0], 'flux': [1.0]})
    out = shrink_stars(img, src, fwhm, amount=0.5) @ LUMA
    r = np.hypot(yy - 100, xx - 100)
    ring = (r >= 1.6 * fwhm) & (r <= 2.4 * fwhm)          # inside R, star light ~gone
    outside = (r >= 3.5 * fwhm) & (r <= 5 * fwhm)
    disc = np.median(out[ring]) - np.median(out[outside])
    assert disc > -0.05 * np.std(texture)                 # old code: about -0.6 std
    assert out[100, 100] > 0.97 * (img @ LUMA)[100, 100]  # core kept


def test_shrink_stars_leaves_no_ring_where_the_star_ends_on_sloping_light():
    """A star on the slope of a galaxy, after a denoiser: its profile stops standing out while
    it still holds the light of the slope against the background further out. Taken away up to
    there and not beyond, that made a sharp ring round every bright star of Andromeda."""
    from astropy.table import Table

    from src.denoising import shrink_stars
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:161, :161]
    r = np.hypot(yy - 80, xx - 80)
    galaxy = 6000.0 + 25.0 * (xx - 80) + 600.0 * np.exp(-(r / 14.0) ** 2)
    star = 20000.0 * (1 + (r / 4.2) ** 2) ** -3.0
    img = ((galaxy + star)[..., None] + rng.normal(0, 2.0, (161, 161, 3))).astype(np.float32)
    src = Table({'xcentroid': [80.0], 'ycentroid': [80.0], 'flux': [1.0]})
    before = img @ LUMA
    after = shrink_stars(img, src, 6.3, amount=0.5) @ LUMA
    near = ((r > 9) & (r < 16))[1:-1, 1:-1]                  # where the star ends

    def roughness(a):                                        # at the scale of single pixels
        return np.diff(np.diff(a, 2, axis=0), 2, axis=1)[near].std() / 6
    assert (before - after)[(r >= 4) & (r < 5)].mean() > 1000        # the star did shrink
    assert roughness(after) < 4 * roughness(before)          # 2.8 times; with the ring 15 times


def test_shrink_stars_noop_cases():
    from src.denoising import shrink_stars
    img, src, _ = _star_grid()
    assert shrink_stars(img, src, 3.8, amount=0.0) is img
    assert shrink_stars(img, None, 3.8) is img
    faint = np.full_like(img, 500.0)
    assert shrink_stars(faint, src, 3.8) is faint          # nothing above 5 sigma


def test_gray_locus_skipped_after_gaia_calibration(monkeypatch):
    import src.postprocess as pp
    from src import cli
    calls = []
    monkeypatch.setattr(pp, 'photometric_color_calibrate',
                        lambda img, src, verbose=False, info=None: (calls.append(1) or img, None))
    img, _ = _coloured_stars()
    args = cli.parse_args(['-d', '.', '--skip-step', 'background'])
    args.photometric_calibration = True
    args._diagnostic_dir = None
    from src.models import ProcessingStats
    args._colcal_scales = (0.9, 1.0, 1.1)
    pp.postprocess_stack(img.copy(), args, [], ProcessingStats())
    assert calls == []
    args._colcal_scales = None
    pp.postprocess_stack(img.copy(), args, [], ProcessingStats())
    assert calls == [1]


def test_from_stack_reads_recorded_calibration():
    from astropy.io import fits

    from src.pipeline import prepare_linear_for_phase4
    h = fits.Header()
    h['COLCAL'] = True
    h['COLCAL_R'], h['COLCAL_G'], h['COLCAL_B'] = 0.8, 1.0, 1.2
    args = argparse.Namespace(color_calibrate=True)
    img = np.ones((4, 4, 3), np.float32)
    prepare_linear_for_phase4(args, img, h)
    assert args._colcal_scales == (0.8, 1.0, 1.2)
    assert img.max() == 1.0                                # not scaled twice


def test_early_cache_key_changes_with_pixels(tmp_path):
    from src import cli
    from src.postprocess import _early_cache_key
    f = tmp_path / 's.fits'
    f.write_bytes(b'x')
    args = cli.parse_args(['--from-stack', str(f)])
    img = np.ones((32, 32, 3), np.float32)
    k1 = _early_cache_key(img, args, set())
    scaled = img * np.array([0.8, 1.0, 1.2], np.float32)
    assert _early_cache_key(scaled, args, set()) != k1
    assert _early_cache_key(img.copy(), args, set()) == k1


# ---------------------------------------------------------------- DBE under a large exclusion

def test_dbe_radial_fill_follows_a_vignetting_dome_under_a_large_exclusion():
    from src.background import dynamic_background_extraction
    rng = np.random.default_rng(4)
    H, W = 400, 600
    yy, xx = np.mgrid[:H, :W]
    r2 = ((yy - H / 2) ** 2 + (xx - W / 2) ** 2) / (0.5 * np.hypot(H, W)) ** 2
    dome = 1000.0 + 600.0 * (1.0 - r2)                     # peaks in the middle
    img = np.repeat(dome[..., None], 3, axis=2) + rng.normal(0, 5, (H, W, 3))
    excl = (((yy - H / 2) / 120.0) ** 2 + ((xx - W / 2) / 180.0) ** 2) <= 1.0  # ~28% of frame
    out = dynamic_background_extraction(img.astype(np.float32), exclusion_mask=excl.astype(float))
    inside = out[excl].mean(axis=0)
    assert np.all(np.abs(inside) < 40.0)                   # dome removed under the object
    small = (((yy - H / 2) / 40.0) ** 2 + ((xx - W / 2) / 60.0) ** 2) <= 1.0
    from src import background as bgm
    assert small.mean() < bgm._RADIAL_FILL_MIN_FRAC          # small regions keep the local fit


def test_solar_fit_declines_when_star_colours_scatter(monkeypatch):
    # crowded-field photometry (M24): measured colours unrelated to the catalogue's
    import dataclasses

    import src.photometry as ph
    from src import color_calibrate as cc
    img, gm, _gain = _star_field_with_colour_law()
    perm = np.random.default_rng(3).permutation(len(gm.x))
    scrambled = dataclasses.replace(gm, bp=gm.bp[perm], rp=gm.rp[perm])
    monkeypatch.setattr(ph, 'match_gaia_field', lambda *a, **k: scrambled)
    assert cc.fit_channel_scales_solar(img, header=None) is None


def test_early_cache_key_ignores_the_output_name_and_side_file_runs_skip_the_cache(tmp_path):
    """A --from-stack to a new -o must reuse the early steps (27 s -> 9 s on a
    real stack); runs that write side files from those steps must not."""
    from src import cli
    from src.postprocess import _early_cache_key, _early_cache_usable
    f = tmp_path / 's.fits'
    f.write_bytes(b'x')
    img = np.ones((32, 32, 3), np.float32)
    a = cli.parse_args(['--from-stack', str(f), '-o', str(tmp_path / 'a.fits')])
    b = cli.parse_args(['--from-stack', str(f), '-o', str(tmp_path / 'b.fits')])
    assert _early_cache_key(img, a, set()) == _early_cache_key(img, b, set())
    a._pp_early_cache = str(tmp_path / 's_phase4cache.npz')
    assert _early_cache_usable(a, None)
    for flag in ('export_masks', 'keep_intermediates'):
        setattr(a, flag, True)
        assert not _early_cache_usable(a, None)
        setattr(a, flag, False)
