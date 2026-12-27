"""The sky fits after background extraction keep the survey reference's light too: the sky
residual meshes and the final flatten (postprocess.py, dbe_halpha_reference / dbe_dust_reference)."""
import numpy as np
import pytest

import src.postprocess as pp
from src import cli, io_fits
from src.models import ProcessingStats

OFF = ('background', 'sky_floor', 'chroma_nr', 'local_contrast', 'star_reduce', 'edge_bands')


def _scene(H=512, W=768):
    """A broad glow far fainter than one pixel's noise, on a flat sky with a few stars."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    neb = 9.0 * np.exp(-(((xx - 0.35 * W) / 130.0) ** 2 + ((yy - 0.55 * H) / 110.0) ** 2))
    img = 600.0 + neb[..., None] + rng.normal(0, 12, (H, W, 3))
    for _ in range(25):
        cy, cx = rng.uniform(20, H - 20), rng.uniform(20, W - 20)
        img += (3000 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0))[..., None]
    return img.astype(np.float32), np.repeat(neb[..., None], 3, axis=2).astype(np.float32)


def _kept(monkeypatch, img, neb, skip, on):
    args = cli.parse_args(['-d', '.'])
    args._diagnostic_dir = None
    args.denoise_curvelet = False
    args.scnr = False
    args.skip_step = list(skip)
    args.dbe_dust_reference = on
    steps = []

    def model(stacked, args, step='background fit'):
        steps.append(step)
        return neb.copy()
    monkeypatch.setattr(pp, '_halpha_reference_model', model)
    monkeypatch.setattr(pp, 'dynamic_background_extraction', lambda rgb, **kw: rgb)
    out = pp.postprocess_stack(img.copy(), args, [], ProcessingStats())

    def blocks(a):
        return np.median(a[..., 1].reshape(16, 32, 24, 32).transpose(0, 2, 1, 3).reshape(384, -1), axis=1)

    A = np.stack([blocks(neb), np.ones(384)], 1)
    return np.linalg.lstsq(A, blocks(out), rcond=None)[0][0], steps


def _without(*steps):
    return [s for s in OFF if s not in steps]


def test_final_flatten_keeps_the_reference_light(monkeypatch):
    img, neb = _scene()
    skip = [*OFF, 'sky_residual']
    off, steps = _kept(monkeypatch, img, neb, skip, False)
    assert steps == []
    on, steps = _kept(monkeypatch, img, neb, skip, True)
    assert steps == ['final sky flatten']
    assert on > 0.9 and on > off + 0.1, (off, on)


def test_sky_residual_keeps_the_reference_light(monkeypatch):
    img, neb = _scene()
    skip = [*_without('background'), 'sky_neutralize']
    off, _ = _kept(monkeypatch, img, neb, skip, False)
    on, steps = _kept(monkeypatch, img, neb, skip, True)
    assert steps == ['background fit']
    assert on > 0.9 and on > off + 0.1, (off, on)


def test_a_declined_reference_changes_nothing(monkeypatch):
    img, _ = _scene()
    outs = []
    for on in (False, True):
        args = cli.parse_args(['-d', '.'])
        args._diagnostic_dir = None
        args.denoise_curvelet = False
        args.dbe_dust_reference = on
        monkeypatch.setattr(pp, '_halpha_reference_model', lambda *a, **k: None)
        outs.append(pp.postprocess_stack(img.copy(), args, [], ProcessingStats()))
    assert np.array_equal(*outs)


def _nebula_frame():
    """A smooth nebula over the whole frame, much wider in level than the noise."""
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:256, :384].astype(np.float32)
    neb = 300.0 + 200.0 * np.sin(xx / 70.0) * np.cos(yy / 60.0)
    model = np.repeat(neb[..., None], 3, axis=2).astype(np.float32)
    return (1000.0 + model + rng.normal(0, 20, model.shape)).astype(np.float32), model


def test_survey_sky_ref_measures_the_sky_without_the_nebula():
    img, model = _nebula_frame()
    ref = io_fits.survey_sky_ref(img, model)
    lum = io_fits.luminance(img)
    med, sigma = io_fits._sky_stats(lum, 2.0, ref)
    raw_sigma = io_fits._sky_stats(lum)[1]
    clean = io_fits._sky_stats(lum - io_fits.luminance(model))
    assert abs(med - clean[0]) < 0.01
    assert np.isclose(sigma, 2.0 * np.sqrt(raw_sigma * clean[1]), rtol=1e-4)
    # nothing to correct, and never a correction that darkens the picture
    assert io_fits.survey_sky_ref(img, np.zeros_like(img)) is None
    assert io_fits.survey_sky_ref(img, -model) is None


@pytest.mark.parametrize('stretch', ['ghs', 'arcsinh', 'masked', 'seti', 'noisefloor'])
def test_the_stretch_shows_the_light_the_reference_kept(stretch):
    img, model = _nebula_frame()
    kw = dict(stretch=stretch, black_sigma=1.0)
    plain = io_fits.render_preview_rgb_float(img, **kw)
    kept = io_fits.render_preview_rgb_float(img, sky_ref=io_fits.survey_sky_ref(img, model), **kw)
    assert kept.mean() > plain.mean()


def test_phase4_hands_the_sky_ref_to_the_preview_and_resets_it(monkeypatch):
    img, neb = _scene()
    monkeypatch.setattr(pp, '_halpha_reference_model', lambda *a, **k: 20 * neb)
    args = cli.parse_args(['-d', '.'])
    args._diagnostic_dir = None
    args.denoise_curvelet = False
    args.skip_step = [*OFF, 'sky_residual']
    args.dbe_dust_reference = True
    pp.postprocess_stack(img + 20 * neb, args, [], ProcessingStats())
    ref = io_fits.preview_stretch_kw(args)['sky_ref']
    assert ref is not None and ref[0] >= 0 and 0 < ref[1] <= 1
    # a second run on the same args without the reference must not keep the old value
    args.dbe_dust_reference = False
    pp.postprocess_stack(img.copy(), args, [], ProcessingStats())
    assert io_fits.preview_stretch_kw(args)['sky_ref'] is None


def test_edge_bands_do_not_eat_the_reference(monkeypatch):
    """Seen on the Horsehead: a coloured band along the top, where the edge step had taken the
    nebula's own rise toward the edge for a stacking strip."""
    img, _ = _scene()
    seen = []
    ramp = np.zeros_like(img)
    ramp[:60] = 40.0

    def bands(image, mask, **kw):
        seen.append(float(np.median(image[:60]) - np.median(image[100:160])))
        return image
    monkeypatch.setattr(pp, 'remove_edge_bands', bands)
    monkeypatch.setattr(pp, '_halpha_reference_model', lambda *a, **k: ramp.copy())
    args = cli.parse_args(['-d', '.'])
    args._diagnostic_dir = None
    args.denoise_curvelet = False
    args.skip_step = [s for s in (*OFF, 'sky_residual') if s != 'edge_bands']
    args.dbe_dust_reference = True
    pp.postprocess_stack(img + ramp, args, [], ProcessingStats())
    assert len(seen) == 1 and abs(seen[0]) < 5.0


@pytest.mark.parametrize('method', ['dbe', 'plane'])
@pytest.mark.parametrize('found', [True, False])
def test_a_survey_map_gives_a_curved_sky_and_switches_the_diffuse_rule_off(monkeypatch, method, found):
    """The rule that spares large faint light as possible nebula: off in both sky fits once a map's
    light is out, as set when no map was used."""
    img, neb = _scene()
    seen = {}

    def background(rgb, diffuse_threshold_sigma=None, curved=False, **kw):
        seen['background'] = diffuse_threshold_sigma
        assert curved is found
        return rgb
    real = pp._dbe_prepare_emission_mask

    def mask(*a, diffuse_threshold_sigma=1.0, **kw):
        seen['flatten'] = diffuse_threshold_sigma
        return real(*a, diffuse_threshold_sigma=diffuse_threshold_sigma, **kw)
    monkeypatch.setattr(pp, '_halpha_reference_model',
                        lambda *a, **k: neb.copy() if found else None)
    monkeypatch.setattr(pp, 'dynamic_background_extraction', background)
    monkeypatch.setattr(pp, 'plane_background_extraction', background)
    monkeypatch.setattr(pp, '_dbe_prepare_emission_mask', mask)
    args = cli.parse_args(['-d', '.', '--bg-method', method])
    args._diagnostic_dir = None
    args.denoise_curvelet = False
    args.dbe_diffuse_threshold_sigma = 0.25
    args.dbe_dust_reference = True
    args.skip_step = [s for s in (*OFF, 'sky_residual') if s != 'background']
    pp.postprocess_stack(img.copy(), args, [], ProcessingStats())
    assert seen == ({'background': np.inf, 'flatten': np.inf} if found else {'background': 0.25, 'flatten': 1.0})


@pytest.mark.parametrize('method, setting', [
    ('dbe', 'dbe_narrowband_reference'), ('dbe', 'dbe_halpha_reference'), ('plane', 'dbe_dust_reference')])
def test_the_glow_in_the_result_is_the_pictures_own(monkeypatch, method, setting):
    """With a survey map in use, a glow only the picture has stays, and one only the map has does
    not appear: through every sky step, not just the first. Glows as faint as one pixel's noise and
    wider than DBE's patches: with any one of the three steps as it was, 0.3-0.95 of the map's shows."""
    H, W = 768, 1152
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)

    def glow(cy, cx, r, peak):
        return (peak * np.exp(-((yy - cy * H) ** 2 + (xx - cx * W) ** 2) / (2.0 * r * r)))[..., None]
    both = glow(0.5, 0.5, 150.0, 40.0)                     # the nebula, in the picture and the survey
    mine, theirs = glow(0.3, 0.2, 60.0, 12.0), glow(0.7, 0.8, 60.0, 12.0)
    noise = rng.normal(0, 12, (H, W, 3)).astype(np.float32)
    sky = 600.0 + (60.0 * xx / W + 40.0 * (yy / H) ** 2)[..., None]

    def run(picture, survey):
        monkeypatch.setattr(pp, '_halpha_reference_model',
                            lambda *a, **k: np.repeat(survey, 3, axis=2).astype(np.float32))
        args = cli.parse_args(['-d', '.', '--bg-method', method])
        args._diagnostic_dir = None
        args.denoise_curvelet = False
        args.dbe_patch_size = 24
        setattr(args, setting, True)
        args.skip_step = [s for s in OFF if s not in ('background', 'sky_floor')]
        return pp.postprocess_stack((sky + picture + noise).astype(np.float32), args, [], ProcessingStats())

    def share(out, base, g):
        """How much of the glow ``g`` the result gained over ``base``, against its surroundings."""
        d, at = (out - base).mean(axis=2), g[..., 0] > 0.6 * g.max()
        return float((d[at].mean() - np.median(d)) / g[..., 0][at].mean())
    base = run(both, both)
    assert share(run(both + mine, both), base, mine) > 0.85
    assert abs(share(run(both, both + theirs), base, theirs)) < 0.15
