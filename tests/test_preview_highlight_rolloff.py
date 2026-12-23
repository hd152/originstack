"""Preview highlight roll-off for extended bright regions, and the local-contrast
RGB rebuild near zero luminance (both found on a real Orion Nebula stack)."""
import numpy as np
import pytest

import src.io_fits as iof
from src.denoising import multiscale_local_contrast


def _sky(h=400, w=600, seed=0):
    rng = np.random.default_rng(seed)
    return (500.0 + rng.normal(0, 20.0, (h, w, 3))).astype(np.float32)


def _add_star(img, y, x, peak, fwhm=3.0):
    s = fwhm / 2.355
    radius = int(np.ceil(8 * s))
    y0, y1 = max(0, int(y - radius)), min(img.shape[0], int(y + radius) + 1)
    x0, x1 = max(0, int(x - radius)), min(img.shape[1], int(x + radius) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    img[y0:y1, x0:x1] += (
        peak * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * s * s))
    )[..., None].astype(np.float32)


@pytest.mark.parametrize('color', ['preserve', 'channel'])
def test_extended_core_keeps_structure(color):
    # 'channel' is the CLI default: the roll-off was once wired to 'preserve' only
    img = _sky()
    yy, xx = np.mgrid[:400, :600]
    r = np.hypot(yy - 200, xx - 300)
    # a broad nebula and a bright core with a ripple well above the 99.5% white point
    core = 20000.0 * np.exp(-(r / 60.0) ** 2) + 80000.0 * np.exp(-(r / 25.0) ** 2) * (
        1.0 + 0.3 * np.sin(xx / 3.0))
    img += core[..., None].astype(np.float32)
    out = iof.render_preview_float(img, 'ghs', color=color)
    lum = out @ np.array([0.299, 0.587, 0.114])
    inner = r < 15
    assert np.mean(lum[inner] >= 0.999) < 0.5          # not a flat white blob
    assert np.std(lum[inner]) > 0.01                   # the ripple survives


def test_star_cores_do_not_trigger_rolloff():
    img = _sky()
    rng = np.random.default_rng(1)
    for _ in range(300):
        _add_star(img, rng.uniform(5, 395), rng.uniform(5, 595), rng.uniform(2e3, 6e4))
    lum = img.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    med, sig = iof._sky_stats(lum.astype(np.float32))
    white, _ = iof._preview_white(lum, med, sig, 99.5, med)
    assert iof._extended_highlight_top(lum, white) is None


def test_local_contrast_finite_near_zero_luminance():
    # Sky centred on zero (as after DBE): a dark lane where luminance ~0 while
    # red is positive and blue negative, beside bright nebulosity.
    rng = np.random.default_rng(2)
    h, w = 300, 300
    img = rng.normal(0, 5.0, (h, w, 3)).astype(np.float32)
    yy, xx = np.mgrid[:h, :w]
    neb = 3000.0 * np.exp(-((xx - 150) / 50.0) ** 2)
    img += neb[..., None].astype(np.float32)
    lane = (np.abs(xx - 150) < 4)
    img[lane, 0] = 400.0
    img[lane, 2] = -400.0 * 0.299 / 0.114
    img[lane, 1] = 0.0
    out = multiscale_local_contrast(img)
    assert np.all(np.isfinite(out))
    assert out.max() < 10 * img.max()


def test_frame_filling_nebula_wings_are_lifted():
    # A bright core well above the white point plus faint wings filling the frame
    # (Orion): the wings must not render near-black.
    img = _sky()
    yy, xx = np.mgrid[:400, :600]
    r = np.hypot(yy - 200, xx - 300)
    img += (40000.0 * np.exp(-(r / 30.0) ** 2) + 600.0 * np.exp(-(r / 120.0) ** 2))[..., None].astype(np.float32)
    out = iof.render_preview_float(img, 'ghs', ghs_b=5.64, ghs_sp=0.115)
    lum = out @ np.array([0.299, 0.587, 0.114])
    wings = (r > 70) & (r < 100)
    assert np.median(lum[wings]) > 0.15


def test_no_extended_highlight_keeps_the_curve():
    img = _sky()
    _add_star(img, 100, 100, 3e4)
    lum = img.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    med, sig = iof._sky_stats(lum.astype(np.float32))
    white, _ = iof._preview_white(lum, med, sig, 99.5, med)
    assert iof._extended_highlight_top(lum, white) is None


def test_masked_stretch_boosts_faint_nebula_without_changing_fits_input():
    rng = np.random.default_rng(12)
    h, w = 300, 400
    img = (500.0 + rng.normal(0.0, 8.0, (h, w, 3))).astype(np.float32)
    yy, xx = np.mgrid[:h, :w]
    nebula = 150.0 * np.exp(-(((xx - 200.0) / 70.0) ** 2
                              + ((yy - 150.0) / 50.0) ** 2))
    img += nebula[..., None].astype(np.float32)
    _add_star(img, 150, 200, 40000.0, fwhm=4.0)
    original = img.copy()

    standard = iof.render_preview_float(img, 'ghs', ghs_b=6.0, ghs_sp=0.1,
                                        black_sigma=-0.5)
    masked = iof.render_preview_float(img, 'masked', ghs_b=6.0, ghs_sp=0.1,
                                      black_sigma=-0.5)

    faint_region = (nebula > 50.0) & (nebula < 90.0)
    sky_region = nebula < 2.0
    luma = np.array([0.299, 0.587, 0.114])
    standard_lum = standard @ luma
    masked_lum = masked @ luma

    assert np.mean(masked_lum[faint_region]) > np.mean(standard_lum[faint_region]) + 0.02
    assert np.mean(masked_lum[sky_region]) < np.mean(standard_lum[sky_region]) + 0.01
    assert np.all(np.isfinite(masked))
    assert masked.min() >= 0.0 and masked.max() <= 1.0
    np.testing.assert_array_equal(img, original)


def test_masked_stretch_flag_parses():
    from src import cli
    assert cli.parse_args(['-d', '.', '--stretch', 'masked']).stretch == 'masked'


def test_multiscale_stretch_lifts_faint_filaments_without_raising_sky():
    rng = np.random.default_rng(23)
    h, w = 300, 400
    img = (500.0 + rng.normal(0.0, 8.0, (h, w, 3))).astype(np.float32)
    yy, xx = np.mgrid[:h, :w]
    broad_nebula = 100.0 * np.exp(-(((xx - 200.0) / 85.0) ** 2
                                    + ((yy - 150.0) / 65.0) ** 2))
    filament = 180.0 * np.exp(-((yy - (150.0 + 0.18 * (xx - 200.0))) / 2.0) ** 2)
    filament *= (np.abs(xx - 200.0) < 100.0)
    img += (broad_nebula + filament)[..., None].astype(np.float32)
    original = img.copy()

    standard = iof.render_preview_float(img, 'ghs', ghs_b=6.0, ghs_sp=0.1,
                                        black_sigma=-0.5)
    multiscale = iof.render_preview_float(img, 'multiscale', ghs_b=6.0, ghs_sp=0.1,
                                          black_sigma=-0.5)
    luma = np.array([0.299, 0.587, 0.114])
    linear_lum = img @ luma
    sky, sky_sigma = iof._sky_stats(linear_lum)
    black = sky - 0.5 * sky_sigma
    white, _ = iof._preview_white(linear_lum, sky, sky_sigma, 99.5, black)
    diffuse_weight, filament_weight = iof._multiscale_stretch_weights(
        linear_lum, sky, sky_sigma, white)
    standard_lum = standard @ luma
    multiscale_lum = multiscale @ luma
    sky = broad_nebula < 2.0
    filament_region = (filament > 80.0) & (broad_nebula > 20.0)
    diffuse_region = (broad_nebula > 45.0) & (filament < 1.0)

    assert np.mean(diffuse_weight[diffuse_region]) > 0.5
    assert np.mean(filament_weight[filament_region]) > 0.5
    assert np.mean(multiscale_lum[diffuse_region] - standard_lum[diffuse_region]) > 0.005
    assert np.mean(multiscale_lum[filament_region] - standard_lum[filament_region]) > 0.02
    assert np.mean(multiscale_lum[sky] - standard_lum[sky]) < 0.01
    assert np.all(np.isfinite(multiscale))
    assert multiscale.min() >= 0.0 and multiscale.max() <= 1.0
    np.testing.assert_array_equal(img, original)


def test_multiscale_stretch_flag_parses():
    from src import cli
    assert cli.parse_args(['-d', '.', '--stretch', 'multiscale']).stretch == 'multiscale'


def test_seti_stretch_maps_median_to_target_and_preserves_input():
    values = np.linspace(0.0, 1.0, 1001, dtype=np.float32)
    stretched = iof._statistical_stretch(values, float(np.median(values)))
    np.testing.assert_allclose(np.median(stretched), 0.2, atol=1e-6)

    ramp = np.linspace(100.0, 1000.0, 400, dtype=np.float32)
    image = np.broadcast_to(ramp[None, :, None], (200, 400, 3)).copy()
    original = image.copy()
    preview = iof.render_preview_float(image, stretch='seti')
    assert np.all(np.isfinite(preview))
    assert preview.min() >= 0.0 and preview.max() <= 1.0
    np.testing.assert_allclose(np.median(preview @ np.array([0.299, 0.587, 0.114])),
                               0.2, atol=1e-5)
    np.testing.assert_array_equal(image, original)


def test_seti_channel_stretch_returns_valid_preview():
    ramp = np.linspace(100.0, 1000.0, 400, dtype=np.float32)
    image = np.broadcast_to(ramp[None, :, None], (200, 400, 3)).copy()
    original = image.copy()

    preview = iof.render_preview_float(image, stretch='seti', color='channel')

    assert np.all(np.isfinite(preview))
    assert preview.min() >= 0.0 and preview.max() <= 1.0
    np.testing.assert_array_equal(image, original)


def test_seti_stretch_flag_parses():
    from src import cli
    assert cli.parse_args(['-d', '.', '--stretch', 'seti']).stretch == 'seti'


def test_compact_planetary_nebula_is_rolled_off():
    # The Ring Nebula (M57): ~2100 px above white on a 5.8 Mpx stack (0.037%), its
    # central hole 1/4 as bright as the ring -- flat white under a 0.1% area gate.
    img = _sky(1200, 1800)
    yy, xx = np.mgrid[:1200, :1800]
    r = np.hypot(yy - 600, xx - 900)
    ring = 60000.0 * np.exp(-((r - 18.0) / 7.0) ** 2) + 15000.0 * (r < 18)
    img += ring[..., None].astype(np.float32)
    out = iof.render_preview_float(img, 'ghs', color='channel')
    lum = out @ np.array([0.299, 0.587, 0.114])
    assert lum[600, 900] < lum[600, 918] - 0.02        # the hole is darker than the ring


def test_dark_sky_preset_does_not_lift_wings():
    # black_sigma > 0 (cluster / galaxy presets) keeps the roll-off but not the
    # frame-filling-nebula wing lift
    img = _sky()
    yy, xx = np.mgrid[:400, :600]
    r = np.hypot(yy - 200, xx - 300)
    img += (40000.0 * np.exp(-(r / 30.0) ** 2) + 600.0 * np.exp(-(r / 120.0) ** 2))[..., None].astype(np.float32)
    lifted = iof.render_preview_float(img, 'ghs', ghs_b=5.64, ghs_sp=0.115, color='channel')
    dark = iof.render_preview_float(img, 'ghs', ghs_b=5.64, ghs_sp=0.115, color='channel',
                                    black_sigma=2.5)
    wings = (r > 70) & (r < 100)
    assert np.median(dark[wings]) < 0.5 * np.median(lifted[wings])


@pytest.mark.parametrize('stretch', ['masked', 'ghs'])
def test_single_hue_object_above_white_keeps_its_ring(stretch, monkeypatch):
    """A small planetary nebula entirely above the white point: with the knee at
    0.85 its whole range shared the top 15% of the display, and a teal colour
    (green 1.3x luminance) clipped that to one value -- the dual-band M57 as a
    flat disc. The ring must stand out from the centre; the stars stay as they
    were."""
    rng = np.random.default_rng(2)
    h, w = 800, 1200
    img = (500.0 + rng.normal(0, 20.0, (h, w, 3))).astype(np.float32)
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - 400, xx - 600)
    neb = np.where(r < 28, 1300.0 + 1700.0 * np.exp(-0.5 * ((r - 20.0) / 4.0) ** 2), 0.0)
    teal = np.array([0.3, 1.3, 1.1], dtype=np.float32)
    img += neb[..., None].astype(np.float32) * (teal / (teal @ [0.299, 0.587, 0.114]))
    _add_star(img, 150, 200, 3000.0)
    out = iof.render_preview_float(img, stretch, black_sigma=0.86, color='channel')
    lum = out @ np.array([0.299, 0.587, 0.114])
    ring, centre = lum[(r > 18) & (r < 22)].mean(), lum[r < 6].mean()
    assert ring - centre > 0.1
    from src.models import Config
    monkeypatch.setattr(Config, 'PREVIEW_ROLLOFF_TARGET_FRACTION', (2.0, 3.0))
    before = iof.render_preview_float(img, stretch, black_sigma=0.86, color='channel')
    lum0 = before @ np.array([0.299, 0.587, 0.114])
    assert ring - centre > lum0[(r > 18) & (r < 22)].mean() - lum0[r < 6].mean() + 0.05
    far = r > 60
    np.testing.assert_array_equal(out[far], before[far])


def _diffuse_nebula_with_stars(seed=3):
    """A faint nebula filling the frame (~5 sky sigma per pixel, nowhere near the white point)
    plus bright stars, which set the white point: 10 h of Soul Nebula H-alpha rendered dim."""
    rng = np.random.default_rng(seed)
    img = _sky(seed=seed)
    yy, xx = np.mgrid[:400, :600]
    neb = 100.0 * np.exp(-(((yy - 200) / 95.0) ** 2 + ((xx - 300) / 140.0) ** 2))   # ~a third of the frame
    img += neb[..., None].astype(np.float32)
    for _ in range(250):
        _add_star(img, rng.uniform(10, 390), rng.uniform(10, 590), rng.uniform(2e3, 4e4))
    return img, neb


def test_diffuse_extent_tells_a_frame_filling_nebula_from_a_galaxy_and_a_star_field():
    img, _ = _diffuse_nebula_with_stars()
    W = np.array([0.299, 0.587, 0.114])
    sky = float(iof._sky_stats((img @ W.astype(np.float32)))[0])
    assert iof._diffuse_extent(img @ W, sky) > 0.10           # twice the threshold
    galaxy = _sky(seed=4)
    yy, xx = np.mgrid[:400, :600]
    # a galaxy of typical size (a disk covering ~5% of the frame does read as ~5% diffuse light,
    # correctly; galaxy presets never use the lift, black_sigma > 0)
    galaxy += (3000.0 * np.exp(-(np.hypot(yy - 200, xx - 300) / 15.0) ** 2))[..., None].astype(np.float32)
    lg = galaxy @ W
    assert iof._diffuse_extent(lg, float(iof._sky_stats(lg.astype(np.float32))[0])) < 0.05
    stars = _sky(seed=5)
    rng = np.random.default_rng(5)
    for _ in range(600):                       # ~2500 per megapixel: a rich Milky Way field
        _add_star(stars, rng.uniform(10, 390), rng.uniform(10, 590), rng.uniform(300, 4e4))
    ls = stars @ W
    assert iof._diffuse_extent(ls, float(iof._sky_stats(ls.astype(np.float32))[0])) < 0.05


def test_diffuse_nebula_below_white_gets_the_wing_lift(monkeypatch):
    from src.models import Config
    img, neb = _diffuse_nebula_with_stars()
    info = {}
    on = iof.render_preview_float(img, 'ghs', ghs_b=5.6, ghs_sp=0.11, info=info)
    assert info.get('lifted') and info['diffuse_frac'] > Config.PREVIEW_DIFFUSE_NEBULA_FRAC
    monkeypatch.setattr(Config, 'PREVIEW_DIFFUSE_NEBULA_FRAC', 9.0)    # the trigger off: as before
    off = iof.render_preview_float(img, 'ghs', ghs_b=5.6, ghs_sp=0.11)
    W = np.array([0.299, 0.587, 0.114])
    faint = (neb > 30) & (neb < 60)
    assert np.median((on @ W)[faint]) > 1.3 * np.median((off @ W)[faint])
    # a dark-sky (galaxy / cluster) preset is never lifted
    monkeypatch.setattr(Config, 'PREVIEW_DIFFUSE_NEBULA_FRAC', 0.05)
    info2 = {}
    dark = iof.render_preview_float(img, 'ghs', ghs_b=5.6, ghs_sp=0.11, black_sigma=2.5, info=info2)
    monkeypatch.setattr(Config, 'PREVIEW_DIFFUSE_NEBULA_FRAC', 9.0)
    dark_off = iof.render_preview_float(img, 'ghs', ghs_b=5.6, ghs_sp=0.11, black_sigma=2.5)
    assert not info2.get('lifted') and np.array_equal(dark, dark_off)


def _white_share(img, **kw):
    out = iof.to_uint8(iof.render_preview_float(img, 'ghs', ghs_b=5.6, ghs_sp=0.11, **kw))
    return float((out.min(axis=2) >= 250).mean())


def test_automatic_white_point_goes_up_on_a_diffuse_nebula_and_the_nebula_keeps_its_level():
    from src.models import Config
    img, neb = _diffuse_nebula_with_stars()
    info = {}
    auto = iof.render_preview_float(img, 'ghs', ghs_b=5.6, ghs_sp=0.11, info=info)
    given = iof.render_preview_float(img, 'ghs', ghs_b=5.6, ghs_sp=0.11, white_pct=99.5)
    # these stars are so bright that the curve cannot follow white to 99.97: the next one it can
    assert info['white_pct'] == 99.9 and info['lifted'] and info['ghs_b'] < Config.PREVIEW_NEBULA_MAX_B
    assert _white_share(img) < 0.5 * _white_share(img, white_pct=99.5)
    W = np.array([0.299, 0.587, 0.114])
    for lo, hi in ((30, 60), (60, 100)):
        m = (neb > lo) & (neb < hi)
        assert np.median((auto @ W)[m]) > 0.8 * np.median((given @ W)[m])


@pytest.mark.parametrize('kw', [
    {'black_sigma': 2.5},                    # a dark-sky (galaxy / cluster) preset
    {'nebula_auto': False},                  # the lift switched off
    {'stretch': 'masked'}, {'stretch': 'multiscale'}, {'stretch': 'arcsinh'}])
def test_automatic_white_point_stays_at_the_usual_percentile_elsewhere(kw):
    from src.models import Config
    img, _ = _diffuse_nebula_with_stars()
    kw = {'stretch': 'ghs', 'ghs_b': 5.6, 'ghs_sp': 0.11, **kw}
    info = {}
    auto = iof.render_preview_float(img, info=info, **kw)
    assert info['white_pct'] == Config.PREVIEW_WHITE_PCT
    np.testing.assert_array_equal(auto, iof.render_preview_float(img, white_pct=99.5, **kw))


def test_automatic_white_point_leaves_a_nebula_with_a_bright_core_to_the_roll_off():
    """The case is decided at the usual percentile. At the higher one the core is no longer an
    extended region above white, so a flat 99.97 lost the roll-off and rendered such fields dark."""
    img, _ = _diffuse_nebula_with_stars()
    yy, xx = np.mgrid[:400, :600]
    img += (9e4 * np.exp(-(((yy - 200) ** 2 + (xx - 300) ** 2) / 24.0 ** 2)))[..., None].astype(np.float32)
    info = {}
    auto = iof.render_preview_float(img, 'ghs', ghs_b=5.6, ghs_sp=0.11, info=info)
    assert info['white_pct'] == 99.5 and 'diffuse_frac' not in info
    np.testing.assert_array_equal(
        auto, iof.render_preview_float(img, 'ghs', ghs_b=5.6, ghs_sp=0.11, white_pct=99.5))


def test_white_point_goes_only_as_far_as_the_curve_can_hold_the_faint_light(monkeypatch):
    from src.models import Config
    img, _ = _diffuse_nebula_with_stars()
    for max_b, pct in ((1000.0, 99.97), (30.0, 99.5)):
        monkeypatch.setattr(Config, 'PREVIEW_NEBULA_MAX_B', max_b)
        info = {}
        iof.render_preview_float(img, 'ghs', ghs_b=5.6, ghs_sp=0.11, info=info)
        assert info['white_pct'] == pct
