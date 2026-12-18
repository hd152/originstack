"""--deconvolve survey (src/survey_fusion.py): the CLI choice, the Phase 4 wiring and its
fallback to the learned deconvolver, the Pan-STARRS prior's geometry (with a fake survey, no
network), the fusion's refill of the prior's gaps, and the disclosure cards."""
import argparse

import numpy as np
import pytest
from astropy.wcs import WCS

from src import nn_denoise as nd
from src import survey_fusion as sf
from src.cli import parse_args


def _tan(ra, dec, scale_arcsec, shape, rot_deg=0.0):
    """A TAN WCS centred on (ra, dec) for an image of ``shape``, RA increasing with +x
    (as Origin stacks), rotated by ``rot_deg``."""
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [(shape[1] + 1) / 2.0, (shape[0] + 1) / 2.0]
    s = scale_arcsec / 3600.0
    c, n = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    w.wcs.cd = np.array([[s * c, -s * n], [s * n, s * c]])
    return w


# ── CLI ─────────────────────────────────────────────────────────────────────────

def test_cli_deconvolve_survey_is_nn_plus_the_fusion():
    a = parse_args(['-d', 'x', '-o', 'y.fits', '--deconvolve', 'survey'])
    assert a.deconvolve_nn is True and a.deconvolve_survey is True
    assert a.deconvolve is False
    assert not (a.denoise_curvelet or a.denoise_nn)
    assert {'deconvolve_nn', 'deconvolve_survey'} <= a._explicit_cli_dests
    b = parse_args(['-d', 'x', '-o', 'y.fits', '--deconvolve', 'nn'])
    assert b.deconvolve_nn is True and b.deconvolve_survey is False
    assert parse_args(['-d', 'x', '-o', 'y.fits']).deconvolve_survey is False


def test_uncertainty_realizations_drop_the_download():
    from src.uncertainty import _QUIET_OFF
    assert 'deconvolve_survey' in _QUIET_OFF


# ── Phase 4 wiring ──────────────────────────────────────────────────────────────

def _phase4(monkeypatch, run_result, blend=None):
    import src.nn_denoise as ndm
    import src.postprocess as pp
    from src.models import ProcessingStats
    calls, seen, prefetched = [], {}, []

    def fake_nn(img, strength=1.0, model_path=None, restore_sigma=4.0, fwhm_range=None,
                star_restore_frac=0.0, restore_gate_on=False):
        calls.append(model_path)
        return np.full_like(img, 10.0 if model_path == ndm.DECONV_MODEL_PATH else 20.0)
    monkeypatch.setattr(ndm, 'nn_denoise', fake_nn)
    monkeypatch.setattr(ndm, 'model_available', lambda path=None: True)
    monkeypatch.setattr(sf, 'prefetch', lambda args, shape: prefetched.append(shape))

    def fake_run(A, V, args):
        assert np.all(V == 10.0)                    # it gets the deconvolver's output
        out, note = run_result
        if out is not None:
            args._survey_fusion = {'weights': sf.WEIGHTS_NAME, 'frac': 0.97, 'stars': 40}
        return out, note
    monkeypatch.setattr(sf, 'run', fake_run)
    real_sanitize = pp._sanitize

    def spy(a, what):
        seen.setdefault(what, a.copy())
        return real_sanitize(a, what)
    monkeypatch.setattr(pp, '_sanitize', spy)
    img = np.full((64, 80, 3), 500, np.float32)
    args = parse_args(['-d', '.', '--deconvolve', 'survey', '--skip-step', 'background'])
    args._diagnostic_dir = None
    if blend is not None:
        args.nn_deconv_blend = blend
    pp.postprocess_stack(img, args, [], ProcessingStats())
    return args, calls, seen['nn deconvolution'], prefetched


def test_phase4_survey_output_replaces_the_deconvolver_and_is_not_blended(monkeypatch, capsys):
    import src.nn_denoise as ndm
    args, calls, out, prefetched = _phase4(monkeypatch, (np.full((64, 80, 3), 7.0, np.float32), 'fused'))
    assert prefetched == [(64, 80)]                 # download started at the start of Phase 4
    assert calls == [ndm.DECONV_MODEL_PATH]         # no denoiser pass for the blend
    assert np.allclose(out, 7.0)
    assert args._survey_fusion['frac'] == 0.97
    assert 'Survey fusion (Pan-STARRS prior)' in capsys.readouterr().out


def test_phase4_survey_falls_back_to_the_blended_deconvolver(monkeypatch, capsys):
    import src.nn_denoise as ndm
    args, calls, out, _ = _phase4(monkeypatch, (None, 'south of the survey'), blend=0.25)
    assert sorted(calls, key=str) == sorted([ndm.DECONV_MODEL_PATH, None], key=str)
    assert np.allclose(out, 0.25 * 10 + 0.75 * 20)  # exactly what --deconvolve nn gives
    assert args._survey_fusion is None
    assert 'Survey fusion not applied: south of the survey' in capsys.readouterr().out


# ── run(): reasons to fall back ─────────────────────────────────────────────────

def test_run_declines_a_mono_stack(monkeypatch):
    monkeypatch.setattr(sf, 'available', lambda: True)
    monkeypatch.setattr(sf, 'stack_wcs', lambda args, shape: pytest.fail('looked for a WCS'))
    img = np.repeat(np.random.default_rng(0).normal(500, 5, (32, 32, 1)), 3, -1).astype(np.float32)
    out, note = sf.run(img, img, argparse.Namespace())
    assert out is None and 'mono' in note


def test_run_falls_back_without_a_plate_solution(monkeypatch):
    monkeypatch.setattr(sf, 'available', lambda: True)
    monkeypatch.setattr(sf, 'stack_wcs', lambda args, shape: None)
    img = np.random.default_rng(0).normal(500, 5, (32, 32, 3)).astype(np.float32)
    out, note = sf.run(img, img, argparse.Namespace())
    assert out is None and 'plate solution' in note


def test_run_falls_back_offline_when_the_field_is_not_cached(monkeypatch, tmp_path):
    from src import net_query
    monkeypatch.setattr(sf, 'available', lambda: True)
    monkeypatch.setattr(sf, 'cache_dir', lambda: str(tmp_path))
    monkeypatch.setattr(sf, 'stack_wcs', lambda args, shape: _tan(150.0, 20.0, 1.47, shape))
    net_query.set_offline(True)
    try:
        img = np.random.default_rng(0).normal(500, 5, (32, 32, 3)).astype(np.float32)
        out, note = sf.run(img, img, argparse.Namespace())
    finally:
        net_query.set_offline(False)
    assert out is None and '--offline' in note
    assert not list(tmp_path.iterdir())


def test_fetch_prior_declines_south_of_pan_starrs(monkeypatch):
    monkeypatch.setattr(sf, '_skycell_files', lambda ra, dec: pytest.fail('looked up'))
    prior, note = sf.fetch_prior(_tan(80.0, -50.0, 1.47, (100, 120)), (100, 120))
    assert prior is None and 'south' in note


# ── fetch_prior geometry, with a fake survey ────────────────────────────────────

def _sky(ra, dec, band):
    """A smooth fake sky (~3 arcmin waves), different per band."""
    return 1000.0 * (band + 1) + 300.0 * np.sin(ra * 120.0 + band) * np.cos(dec * 90.0)


def test_fetch_prior_puts_the_survey_on_the_stack_grid(monkeypatch):
    """Two fake skycells split at RA 150 (with a small overlap), a rotated stack WCS: every
    stack pixel gets the survey's value at its own sky position, from the cell holding it."""
    shape = (240, 320)
    stack = _tan(150.0, 20.0, 1.47, shape, rot_deg=30.0)
    cells = {'west': lambda ra: ra < 150.003, 'east': lambda ra: ra > 149.997}

    def files(ra, dec):
        name = 'west' if ra < 150.0 else 'east'
        return {b: f'{name}.{b}' for b in 'gri'}

    def cutout(ra, dec, size, out_size, filename):
        name, band = filename.split('.')
        w = WCS(naxis=2)
        w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        w.wcs.crval = [ra, dec]
        w.wcs.crpix = [(out_size + 1) / 2.0, (out_size + 1) / 2.0]
        s = size * sf.PS1_SCALE / out_size / 3600.0
        w.wcs.cdelt = [-s, s]                           # north up, east left (as fitscut)
        yy, xx = np.mgrid[0:out_size, 0:out_size].astype(float)
        sra, sdec = w.pixel_to_world_values(xx, yy)
        img = _sky(sra, sdec, 'gri'.index(band)).astype(np.float32)
        img[~cells[name](sra)] = np.nan
        return img, w
    monkeypatch.setattr(sf, '_skycell_files', files)
    monkeypatch.setattr(sf, '_cutout', cutout)
    prior, note = sf.fetch_prior(stack, shape)
    assert prior.shape == (*shape, 3) and '2 skycell(s)' in note
    assert np.isfinite(prior).all(-1).mean() > 0.995
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    ra, dec = stack.pixel_to_world_values(xx, yy)
    for k in range(3):
        truth = _sky(ra, dec, k)
        ok = np.isfinite(prior[..., k])
        assert np.abs(prior[..., k][ok] - truth[ok]).max() < 0.01 * 300.0


def test_pixel_map_matches_the_exact_transform():
    stack = _tan(150.0, 20.0, 1.47, (500, 700), rot_deg=17.0)
    cut = _tan(150.05, 20.02, 1.5, (900, 900))
    f = sf._pixel_map(stack, cut, 0, 500, 0, 700)
    yy, xx = np.mgrid[0:500:7, 0:700:11].astype(float)
    px, py = f(yy, xx)
    ex, ey = cut.world_to_pixel_values(*stack.pixel_to_world_values(xx, yy))
    assert max(np.abs(px - ex).max(), np.abs(py - ey).max()) < 0.01


# ── fuse(): the network and the refill ──────────────────────────────────────────

def _scene(rng, shape=(192, 224), n=40):
    from tests._helpers import star_field
    stars = [(rng.uniform(12, shape[0] - 12), rng.uniform(12, shape[1] - 12), rng.uniform(2000, 15000))
             for _ in range(n)]
    lum = star_field(shape, stars, 1.5, bg=600.0, noise=20.0, rng=rng, dtype=np.float64)
    A = np.stack([lum] * 3, -1).astype(np.float32)
    sharp = star_field(shape, [(y, x, a * 3.0) for y, x, a in stars], 0.7, bg=50.0, noise=1.0,
                       rng=rng, dtype=np.float64)
    P = np.stack([sharp * f for f in (0.8, 1.0, 1.1)], -1).astype(np.float32)   # g, r, i
    return A, P


@pytest.mark.skipif(not sf.available() or not nd.model_available(nd.DECONV_MODEL_PATH),
                    reason="fusion or deconvolution weights not present")
def test_fuse_fills_the_priors_gaps_from_the_deconvolver():
    rng = np.random.default_rng(5)
    A, P = _scene(rng)
    P[60:120, 80:150] = np.nan                       # a gap in the survey
    V = nd.nn_denoise(A, model_path=nd.DECONV_MODEL_PATH)
    out, info = sf.fuse(A, P, V)
    assert out is not None and out.shape == A.shape and out.dtype == np.float32
    assert np.isfinite(out).all()
    assert info['stars'] >= 3 and 0.0 < info['fused_frac'] < 1.0
    # well inside the gap: the deconvolver's fine detail, moved by a smooth offset only
    from scipy import ndimage as ndi
    sigma = float(nd.noise_sigma(A).mean())
    d = (out - V).astype(np.float64).mean(-1)
    fine = d - ndi.gaussian_filter(d, 3.0)
    assert np.abs(fine[72:108, 92:138]).max() < sigma
    assert np.abs(fine[:40, :40]).max() > sigma         # outside it, the fusion does change detail


@pytest.mark.skipif(not sf.available(), reason="fusion weights not present")
def test_fuse_declines_without_matched_stars():
    rng = np.random.default_rng(1)
    A = (600 + rng.normal(0, 20, (96, 96, 3))).astype(np.float32)
    P = np.full((96, 96, 3), 50.0, np.float32)
    out, info = sf.fuse(A, P, A)
    assert out is None and 'star' in info['reason']


# ── disclosure ──────────────────────────────────────────────────────────────────

def test_header_cards_only_when_the_fusion_ran():
    assert sf.header_cards(argparse.Namespace()) == []
    assert sf.header_cards(argparse.Namespace(_survey_fusion=None)) == []
    cards = sf.header_cards(argparse.Namespace(
        _survey_fusion={'weights': sf.WEIGHTS_NAME, 'frac': 0.9612, 'stars': 50}))
    d = {k: v for k, v, _c in cards}
    assert d == {'SURVFUSE': True, 'SURVSRC': sf.SURVEY_NAME, 'SURVMODL': sf.WEIGHTS_NAME, 'SURVFRAC': 0.961}
    assert all(len(k) <= 8 and len(c) <= 47 for k, _v, c in cards)


def test_exports_carry_the_disclosure(tmp_path):
    from astropy.io import fits

    from src.pipeline import _save_tiff, _save_xisf
    args = argparse.Namespace(_survey_fusion={'weights': sf.WEIGHTS_NAME, 'frac': 0.9, 'stars': 9})
    img = np.random.default_rng(0).uniform(0, 1, (16, 20, 3)).astype(np.float32)
    out = str(tmp_path / 'x.fits')
    _save_xisf(img, out, fits.Header(), args)
    assert b'SURVFUSE' in (tmp_path / 'x.xisf').read_bytes()
    tifffile = pytest.importorskip('tifffile')
    _save_tiff(img, out, args)
    with tifffile.TiffFile(str(tmp_path / 'x.tiff')) as t:
        assert 'SURVFUSE=True' in t.pages[0].description
    _save_tiff(img, out, argparse.Namespace())       # no fusion: no description
    with tifffile.TiffFile(str(tmp_path / 'x.tiff')) as t:
        assert 'SURVFUSE' not in (t.pages[0].description or '')


def test_linear_fits_header_discloses_the_fusion():
    from astropy.io import fits

    from src.io_fits import populate_fits_header
    from src.models import ProcessingStats
    args = parse_args(['-d', 'x', '-o', 'y.fits', '--deconvolve', 'survey'])
    args._survey_fusion = {'weights': sf.WEIGHTS_NAME, 'frac': 0.9, 'stars': 9}
    h = fits.Header()
    populate_fits_header(h, [], ProcessingStats(), args, (10, 12, 3), [], {}, None)
    assert h['SURVFUSE'] is True and h['SURVSRC'] == sf.SURVEY_NAME
