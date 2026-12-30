"""The softer default look: a dark grey sky (io_fits.sky_level_black_sigma, --preview-sky-level)
and gentler learned sharpening on a galaxy's own light (src/galaxy_arms.py)."""
import numpy as np
import pytest

import src.io_fits as iof
from src import auto_settings as a
from src import galaxy_arms as ga
from src import nn_denoise as nd
from src.cli import apply_post_parse_setup, parse_args
from src.models import Config

W = np.array([0.299, 0.587, 0.114], np.float32)
LEVEL = 20.0 / 255.0


def _galaxy_scene(h=360, w=480, seed=0, sky_noise=2.0):
    """Clean (denoised-looking) sky, a small galaxy disc and a few stars."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    img = (300.0 + rng.normal(0, sky_noise, (h, w, 3))).astype(np.float32)
    r = np.hypot((yy - 180) / 0.7, xx - 240)
    disc = 400.0 * np.exp(-r / 25.0)
    img += (disc[..., None] * np.array([1.0, 0.9, 0.8])).astype(np.float32)
    stars = [(40, 60), (300, 400), (90, 420), (250, 90)]
    for y, x in stars:
        g = np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.7 ** 2))
        img += (20000.0 * g)[..., None].astype(np.float32)
    return img, r, stars


def _sources(stars):
    return {'ycentroid': np.array([s[0] for s in stars], float),
            'xcentroid': np.array([s[1] for s in stars], float)}


def _kw(black_sigma=0.1):
    return dict(stretch='ghs', ghs_b=10.0, ghs_sp=0.12, ghs_hp=0.92, black_sigma=black_sigma,
                color='preserve', noise_scale=1.0)


def _sky_display(img, kw):
    d = iof.render_preview_float(img, **kw)
    return float(np.median(d @ W))


def test_a_black_sky_is_lifted_to_the_level():
    img, _r, _s = _galaxy_scene()
    kw = _kw(0.1)
    assert _sky_display(img, kw) < 2.0 / 255.0          # the preset's black point: a black sky
    bs = iof.sky_level_black_sigma(img, kw, LEVEL)
    assert bs < 0.1
    assert _sky_display(img, dict(kw, black_sigma=bs)) == pytest.approx(LEVEL, abs=2.0 / 255.0)


def test_a_sky_already_brighter_than_the_level_is_left_alone():
    img, _r, _s = _galaxy_scene()
    kw = _kw(-40.0)
    assert _sky_display(img, kw) > LEVEL
    assert iof.sky_level_black_sigma(img, kw, LEVEL) == -40.0


@pytest.mark.parametrize('kw', [dict(_kw(), stretch='noisefloor'), dict(_kw(), stretch='seti')])
def test_stretches_with_their_own_black_point_are_left_alone(kw):
    img, _r, _s = _galaxy_scene()
    assert iof.sky_level_black_sigma(img, kw, LEVEL) == kw['black_sigma']


def test_level_zero_turns_it_off():
    img, _r, _s = _galaxy_scene()
    assert iof.sky_level_black_sigma(img, _kw(0.1), 0.0) == 0.1


def _run_args(*flags):
    args = parse_args(['-d', 'x', '-o', 'y.fits', *flags])
    apply_post_parse_setup(args)
    args.stretch, args.ghs_b, args.ghs_sp, args.ghs_hp = 'ghs', 10.0, 0.12, 0.92
    return args


def test_apply_lowers_the_black_point_by_default():
    img, _r, _s = _galaxy_scene()
    args = _run_args()
    args.preview_black_sigma = 0.1
    assert args.preview_sky_level == pytest.approx(Config.PREVIEW_SKY_LEVEL, abs=1e-4)
    new = iof.apply_preview_sky_level(img, args)
    assert new is not None and args.preview_black_sigma == new < 0.1


@pytest.mark.parametrize('flags', [('--preview-black-sigma', '2'), ('--preview-sky-level', '0'),
                                   ('--config', 'preview_black_sigma=2')])
def test_a_black_point_the_user_set_or_level_zero_is_kept(flags):
    img, _r, _s = _galaxy_scene()
    args = _run_args(*flags)
    before = args.preview_black_sigma
    assert iof.apply_preview_sky_level(img, args) is None
    assert args.preview_black_sigma == before


def _bulge_scene():
    """A galaxy whose bright bulge has a dust lane across it: (image, lane, the bulge beside it)."""
    from tests.test_bright_core_white import XX, YY, _galaxy
    img, lane = _galaxy()
    near = np.abs(XX - 500) < 8
    return img, lane & near, (np.abs(YY - 351) < 2) & near


def _lane_depth(img, lane, beside, args):
    d = iof.render_preview_rgb_float(img, **iof.preview_stretch_kw(args)) @ W
    return float(d[beside].mean() - d[lane].mean()), float(np.median(d))


def test_the_grey_sky_keeps_the_core_of_a_small_target():
    # the stretch shows a small target's core when the preset's black point is above 0, and the
    # sky level moves it below: M51's core went from 0.4% burnt to 9.9%, M64 lost its dust lane
    img, lane, beside = _bulge_scene()
    args = _run_args()
    args.preview_black_sigma = 0.1
    black_sky, _ = _lane_depth(img, lane, beside, args)
    assert iof.apply_preview_sky_level(img, args) < 0
    assert args.preview_small_target is True
    grey_sky, sky = _lane_depth(img, lane, beside, args)
    assert sky == pytest.approx(LEVEL, abs=2.0 / 255.0)
    args.preview_small_target = None                    # what it did before
    lost, _ = _lane_depth(img, lane, beside, args)
    assert grey_sky > 0.8 * black_sky and grey_sky > 2.0 * lost


def test_a_nebula_is_not_called_a_small_target():
    img, _lane, _beside = _bulge_scene()
    args = _run_args()
    args.preview_black_sigma = -0.25
    assert iof.apply_preview_sky_level(img, args) < -0.25
    assert args.preview_small_target is None and 'small_target' not in iof.preview_stretch_kw(args)


def test_the_core_rule_is_kept_by_a_look_and_a_saved_config(tmp_path):
    from src.cli import save_effective_config
    from src.stretch_editor import read_look, write_look
    img, _lane, _beside = _bulge_scene()
    args = _run_args()
    args.preview_black_sigma = 0.1
    iof.apply_preview_sky_level(img, args)
    want = iof.render_preview_rgb_float(img, **iof.preview_stretch_kw(args))
    look = str(tmp_path / 'a_look.json')
    write_look(look, iof.preview_stretch_kw(args))
    assert read_look(look)['small_target'] is True
    save_effective_config(args, str(tmp_path / 'a.fits'))
    again = parse_args(['-d', 'x', '-o', 'y.fits', '--config', str(tmp_path / 'a_config.toml')])
    apply_post_parse_setup(again)
    np.testing.assert_array_equal(iof.render_preview_rgb_float(img, **iof.preview_stretch_kw(again)), want)
    typed = _run_args('--preview-black-sigma', '-2')      # a typed black point goes by its own sign
    typed.preview_small_target = True
    assert 'small_target' not in iof.preview_stretch_kw(typed)


def test_wide_field_preset_has_no_sky_level():
    rows = dict(a._TARGET_SETTINGS['wide_field'])
    assert rows['preview_sky_level'] == 0.0


# ── galaxy arms ──────────────────────────────────────────────────────


def test_object_weight_is_the_disc_away_from_stars():
    img, r, stars = _galaxy_scene()
    w, discs = ga.object_weight(img @ W, _sources(stars), 3.0)
    assert w.dtype == np.float32 and w.min() >= 0.0 and w.max() <= 1.0
    assert float(np.median(w[r < 20])) > 0.9          # the disc
    assert float(np.max(w[r > 160])) == 0.0           # empty sky
    for y, x in stars:
        assert w[y, x] == 0.0 and discs[y, x] == 1.0


def test_soften_changes_only_the_galaxy_light():
    truth, r, stars = _galaxy_scene(sky_noise=0.0)
    rng = np.random.default_rng(5)
    den = truth + rng.normal(0, 0.5, truth.shape).astype(np.float32)
    deconv = truth + rng.normal(0, 3.0, truth.shape).astype(np.float32)
    plain = (0.35 * deconv + 0.65 * den).astype(np.float32)
    out, info = ga.soften(deconv, den, 0.35, 0.15, _sources(stars), 3.0, chroma=True)
    assert info is not None and 0.0 < info['object_px'] < 0.5
    w, _ = ga.object_weight(den @ W, _sources(stars), 3.0)
    off = w == 0
    np.testing.assert_array_equal(out[off], plain[off])          # sky and stars as before
    disc = (r > 10) & (r < 40) & (w > 0.99)
    # less of the deconvolver's noise, and less colour noise, on the disc
    lum = lambda im: im[disc] @ W                                  # noqa: E731
    assert np.std(lum(out) - lum(truth)) < 0.6 * np.std(lum(plain) - lum(truth))
    chroma = lambda im: (im[..., 0] - im[..., 1])[disc]          # noqa: E731
    assert np.std(chroma(out) - chroma(truth)) < 0.5 * np.std(chroma(plain) - chroma(truth))


def test_soften_without_settings_is_the_plain_blend():
    img, _r, stars = _galaxy_scene()
    out, info = ga.soften(img + 1.0, img, 0.35, None, _sources(stars), 3.0, chroma=False)
    assert info is None
    np.testing.assert_allclose(out, 0.35 * (img + 1.0) + 0.65 * img, rtol=1e-6)


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(nd, 'model_available', lambda path=None: True)


def _nn_args(*flags):
    args = parse_args(['-d', 'x', '-o', 'y.fits', *flags])
    apply_post_parse_setup(args)
    args.denoise_curvelet = True
    args._camera = {'model': 'Origin178', 'unit': '1'}
    return args


def test_auto_turns_the_arms_down_on_galaxies_only(model):
    args = _nn_args()
    a._apply_nn_deconvolution(args, {'galaxy': 0.8, 'star_field': 0.2})
    assert args.nn_deconv_object_blend == a.NN_DECONV_GALAXY_OBJECT_BLEND
    assert args.nn_object_chroma_nr is True
    other = _nn_args()
    a._apply_nn_deconvolution(other, {'emission_nebula': 1.0})
    assert other.nn_deconv_object_blend is None and other.nn_object_chroma_nr is False


def test_a_typed_object_blend_wins(model):
    args = _nn_args('--config', 'nn_deconv_object_blend=0.3', '--config', 'nn_object_chroma_nr=false')
    a._apply_nn_deconvolution(args, {'galaxy': 1.0})
    assert args.nn_deconv_object_blend == 0.3 and args.nn_object_chroma_nr is False
