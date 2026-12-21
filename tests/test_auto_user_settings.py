"""--auto and what the user chose (2026-12 review of the auto-advisor):

* a ``--preset`` or ``--config`` file value is the user's, so --auto leaves it alone;
* dual-band filters other than the Origin's 'Nebula' slot keep their colour (no SCNR, no gray locus);
* the preview black-point cap goes by the stack's exposure, not its frame count;
* no Richardson-Lucy on poor-seeing star fields;
* the per-frame sky level is the sky, not the frame median.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src import auto_settings as a
from src import nn_denoise as nd
from src.cli import apply_preset, load_config_file, parse_args
from src.frame_discovery import is_nebula_filter
from src.quality import _block_sky_level
from tests._helpers import named_target_weights, neutral_signals


def _args(*flags):
    return parse_args(['-d', 'x', '-o', 'y.fits', *flags])


# --- presets and config files ----------------------------------------------------------------

def test_preset_values_survive_the_blend():
    args = _args('--preset', 'narrowband')
    apply_preset(args)
    assert args.ghs_b == 12.0
    sig = neutral_signals('emission_nebula', fwhm=3.0)
    a._apply_dynamic_settings(sig, named_target_weights(sig['_type']), args)
    assert args.ghs_b == 12.0 and args.ghs_sp == 0.10
    assert args.star_reduce is True                       # emission's own preset row says False


def test_config_file_values_survive_the_blend(tmp_path):
    cfg = tmp_path / 'my.toml'
    cfg.write_text('ghs_b = 3.5\npreview_black_sigma = 0.4\n', encoding='utf-8')
    args = _args('--config', str(cfg))
    load_config_file(str(cfg), args)
    assert {'ghs_b', 'preview_black_sigma'} <= a.user_set_dests(args)
    sig = neutral_signals('globular_cluster', fwhm=3.0)
    a._apply_dynamic_settings(sig, named_target_weights(sig['_type']), args)
    assert args.ghs_b == 3.5 and args.preview_black_sigma == 0.4
    # a value the file does not give is still --auto's to set
    assert args.ghs_sp != 0.0


def test_values_from_neither_are_still_tuned():
    args = _args()
    sig = neutral_signals('globular_cluster', fwhm=3.0)
    before = args.ghs_b
    a._apply_dynamic_settings(sig, named_target_weights(sig['_type']), args)
    assert args.ghs_b != before


def test_preset_denoiser_keeps_the_learned_rules_out(monkeypatch):
    monkeypatch.setattr(nd, 'model_available', lambda path=None: True)
    args = _args('--preset', 'nebula')
    apply_preset(args)
    args._camera = {'model': 'Origin178'}
    assert a._apply_nn_deconvolution(args, {'emission_nebula': 1.0}) == []
    assert a._apply_nn_denoiser(args, {'emission_nebula': 1.0}) == []
    assert args.deconvolve_nn is False and args.denoise_curvelet is True


# --- dual-band filters ---------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['Nebula', 'LP', 'Duo-Band', 'L-eXtreme', 'L-eNhance', 'dual band'])
def test_dual_band_filters_are_nebula_filters(name):
    assert is_nebula_filter(name)


@pytest.mark.parametrize('name', ['IRCUT', 'Astro', 'VIS', 'L-Pro', 'CLS', 'Clear', '', None])
def test_broadband_and_clear_are_not(name):
    assert not is_nebula_filter(name)


def test_seestar_lp_session_keeps_its_colour():
    args = _args()
    args.scnr = args.photometric_calibration = True
    final = [SimpleNamespace(header={'FILTER': 'LP'}) for _ in range(5)]
    a._apply_nebula_filter(final, args)
    assert args.scnr is False and args.photometric_calibration is False


# --- depth in exposure, not frames ----------------------------------------------------------------

def _frames(n, exptime):
    return [SimpleNamespace(header={'EXPTIME': exptime} if exptime else {}) for _ in range(n)]


def test_depth_is_exposure_in_ten_second_subs():
    assert a.stack_depth_frames(_frames(20, 60.0)) == 120.0
    assert a.stack_depth_frames(_frames(20, 10.0)) == 20.0
    assert a.stack_depth_frames(_frames(20, None)) == 20.0       # no EXPTIME: the frame count


@pytest.mark.parametrize('depth, expected', [(10, 1.0), (30, 2.0), (120, 3.0)])
def test_preview_black_cap_by_depth(depth, expected):
    assert a.cap_preview_black_sigma(3.0, depth) == expected


def test_long_subs_keep_the_preset_black_point():
    sig = {'n_frames': 20, 'depth_frames': 120.0, 'snr': 10.0, 'fwhm': 3.0}
    args = _args()
    args.preview_black_sigma = 3.0
    a._apply_quality_settings(sig, args)
    assert args.preview_black_sigma == 3.0
    sig['depth_frames'] = 20.0
    a._apply_quality_settings(sig, args)
    assert args.preview_black_sigma == 2.0
    assert args._preview_black_sigma_precap == 3.0


# --- no Richardson-Lucy on star fields ------------------------------------------------------------

def test_poor_seeing_star_field_does_not_turn_on_richardson_lucy():
    args = _args('--denoiser', 'acdnr')
    sig = neutral_signals('star_field', fwhm=6.0)
    a._apply_dynamic_settings(sig, {'star_field': 1.0}, args)
    assert args.deconvolve is False


# --- the sky level --------------------------------------------------------------------------------

def test_sky_level_is_below_a_frame_filling_glow():
    rng = np.random.default_rng(3)
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]
    glow = 400.0 * np.exp(-(((xx - w / 2) / (w * 0.4)) ** 2 + ((yy - h / 2) / (h * 0.4)) ** 2))
    img = (1000.0 + glow + rng.normal(0, 20, (h, w))).astype(np.float32)
    sky, pcts = _block_sky_level(img)
    assert sky < 1000.0 + 0.25 * 400.0 < float(np.median(img))
    assert pcts is not None and pcts[0] <= pcts[1] <= pcts[2] <= pcts[3]


def test_sky_level_of_empty_sky_is_the_median():
    rng = np.random.default_rng(4)
    img = (1000.0 + rng.normal(0, 20, (480, 640))).astype(np.float32)
    sky, _ = _block_sky_level(img)
    assert abs(sky - float(np.median(img))) < 2.0
