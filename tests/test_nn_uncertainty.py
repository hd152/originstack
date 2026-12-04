"""--nn-uncertainty: the calibrated half-width map of the learned deconvolution."""
import argparse
import os

import numpy as np
import pytest
from astropy.io import fits

from src import nn_uncertainty as U


def _scene(seed=0, n=128):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    img = np.full((n, n), 100.0)
    for y, x, f in rng.uniform([8, 8, 50], [n - 8, n - 8, 400], (12, 3)):
        img += f * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.5 ** 2))
    noisy = img + rng.normal(0, 2.0, img.shape)
    return np.repeat(noisy[..., None], 3, -1).astype(np.float32), img


@pytest.fixture
def cal(monkeypatch):
    monkeypatch.setattr(U, "CALIBRATION", {0.35: (1.5, 0.0, 1.0), 0.75: (2.0, 0.1, 0.5)})
    return U.CALIBRATION


def test_shipped_calibration_is_filled():
    for blend in (0.35, 0.75):
        lam, a, b = U.CALIBRATION[blend]
        assert lam is not None and lam > 0 and a >= 0 and b >= 0
    assert U.CALIBRATION_SET != "TBD"


def test_calibration_for_exact_and_other_blends(cal):
    cals, exact = U.calibration_for(0.75)
    assert exact and cals == [cal[0.75]]
    cals, exact = U.calibration_for(0.5)
    assert not exact and len(cals) == 2


def test_unchanged_sky_gets_lambda_sigma(cal):
    """No change and no signal: the half-width is lambda x the input's fine-scale sky sigma."""
    rng = np.random.default_rng(1)
    sky = (100 + rng.normal(0, 2.0, (128, 128))).astype(np.float32)
    h, info = U.half_width_map(sky, sky, 0.35)
    assert info["exact"] and info["b"] == 1.0
    np.testing.assert_allclose(np.nanmedian(h), 1.5 * info["sigma"], rtol=1e-5)
    assert 1.8 < info["sigma"] < 2.2


def test_wider_where_the_network_changed_the_image(cal):
    before, _ = _scene()
    after = before.copy()
    after[40:60, 40:60] += 30.0 * np.random.default_rng(2).standard_normal((20, 20, 1)).astype(np.float32)
    h, _ = U.half_width_map(before, after, 0.35)
    assert np.nanmedian(h[45:55, 45:55]) > 3 * np.nanmedian(h[90:120, 90:120])


def test_map_scales_with_the_image_units(cal):
    before, truth = _scene()
    after = np.repeat(truth[..., None], 3, -1).astype(np.float32)
    h1, _ = U.half_width_map(before, after, 0.75)
    h2, _ = U.half_width_map(before * 4, after * 4, 0.75)
    np.testing.assert_allclose(h2, 4 * h1, rtol=1e-4, equal_nan=True)


def test_uncalibrated_blend_is_the_widest_map(cal):
    before, truth = _scene()
    after = np.repeat(truth[..., None], 3, -1).astype(np.float32)
    h35, _ = U.half_width_map(before, after, 0.35)
    h75, _ = U.half_width_map(before, after, 0.75)
    h50, info = U.half_width_map(before, after, 0.5)
    assert not info["exact"]
    np.testing.assert_allclose(h50, np.maximum(h35, h75), rtol=1e-6, equal_nan=True)


def test_saturated_cores_are_blank(cal):
    before, _ = _scene()
    before[60:63, 60:63] = 1e5
    h, info = U.half_width_map(before, before, 0.75)
    assert np.isnan(h[61, 61]) and np.isnan(h[61, 65])     # grown by SATURATED_GROW
    assert np.isfinite(h[10, 10])
    assert 0 < info["saturated_frac"] < 0.01


def test_save_map_header(cal, tmp_path):
    before, _ = _scene()
    h, info = U.half_width_map(before, before, 0.5)
    p = str(tmp_path / "x_nn_uncertainty.fits")
    U.save_map(h, info, p, camera="Origin178")
    with fits.open(p) as f:
        hd = f[0].header
        assert f[0].data.shape == h.shape
        assert hd["NNUALPHA"] == U.ALPHA and hd["NNUEXACT"] is False and "NNUB" not in hd
        assert hd["CAMERA"] == "Origin178"


def test_postprocess_hook_writes_the_map(cal, tmp_path):
    from src.postprocess import _write_nn_uncertainty
    before, truth = _scene()
    after = np.repeat(truth[..., None], 3, -1).astype(np.float32)
    args = argparse.Namespace(output=str(tmp_path / "stack.fits"), _camera={"model": "Origin178"})
    rel = np.full(before.shape[:2], 2.0, np.float32)
    _write_nn_uncertainty(args, before, after, 0.75, rel)
    p = tmp_path / "stack_nn_uncertainty.fits"
    assert p.exists()
    h, _ = U.half_width_map(before, after, 0.75)
    np.testing.assert_allclose(fits.getdata(p), 2 * h, rtol=1e-6, equal_nan=True)


@pytest.mark.parametrize("camera, note", [({"model": "Origin178"}, None),
                                           (None, "(calibrated on Origin stacks)"),
                                           ({"model": "S50"}, "not a guarantee for S50")])
def test_camera_note(cal, tmp_path, capsys, camera, note):
    from src.postprocess import _write_nn_uncertainty
    before, _ = _scene()
    _write_nn_uncertainty(argparse.Namespace(output=str(tmp_path / "s.fits"), _camera=camera),
                          before, before, 0.75, None)
    out = capsys.readouterr().out
    assert "NN uncertainty: median" in out
    if note is None:
        assert "calibrated on Origin" not in out
    else:
        assert note in out


def test_hook_never_fails_the_run(cal, tmp_path, capsys):
    from src.postprocess import _write_nn_uncertainty
    flat = np.zeros((64, 64, 3), np.float32)                # no sky noise: the map is declined
    _write_nn_uncertainty(argparse.Namespace(output=str(tmp_path / "s.fits")), flat, flat, 0.75, None)
    assert "skipped" in capsys.readouterr().out
    assert not os.path.exists(tmp_path / "s_nn_uncertainty.fits")


def test_flag_and_quiet_off():
    from src.cli import parse_args
    from src.uncertainty import _QUIET_OFF
    assert parse_args(["-d", ".", "--deconvolve", "nn", "--nn-uncertainty"]).nn_uncertainty
    assert "nn_uncertainty" in _QUIET_OFF
