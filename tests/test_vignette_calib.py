"""Tests for src/vignette_calib.py -- the apply-side of the per-instrument
vignetting calibration map (see tools/build_vignette_map.py for the offline
builder)."""
from __future__ import annotations

import os

import numpy as np
import pytest

import src.vignette_calib as vc
from src.vignette_calib import SplineMap, apply_vignette_correction, load_vignette_map
from src.vignette_learn import apply_fraction


class TestApplyVignetteCorrection:
    def test_subtracts_matching_shape_map(self):
        rgb = np.full((20, 30, 3), 100.0, dtype=np.float32)
        vmap = np.full((20, 30, 3), 5.0, dtype=np.float32)
        out = apply_vignette_correction(rgb, vmap)
        assert np.allclose(out, 95.0)

    def test_output_dtype_is_float32(self):
        rgb = np.full((20, 30, 3), 100.0, dtype=np.float32)
        vmap = np.zeros((20, 30, 3), dtype=np.float32)
        out = apply_vignette_correction(rgb, vmap)
        assert out.dtype == np.float32

    def test_resizes_mismatched_map(self):
        rgb = np.full((64, 96, 3), 100.0, dtype=np.float32)
        vmap = np.full((8, 12, 3), 5.0, dtype=np.float32)   # coarse, needs upsampling
        out = apply_vignette_correction(rgb, vmap)
        assert out.shape == rgb.shape
        # smooth constant map should resize to ~constant too
        assert abs(float(out.mean()) - 95.0) < 0.5

    def test_does_not_mutate_input(self):
        rgb = np.full((10, 10, 3), 100.0, dtype=np.float32)
        vmap = np.full((10, 10, 3), 5.0, dtype=np.float32)
        rgb_copy = rgb.copy()
        apply_vignette_correction(rgb, vmap)
        assert np.array_equal(rgb, rgb_copy)

    def test_2d_input_passthrough(self):
        rgb = np.zeros((10, 10), dtype=np.float32)
        vmap = np.zeros((10, 10, 3), dtype=np.float32)
        out = apply_vignette_correction(rgb, vmap)
        assert out.shape == rgb.shape

    def test_preserves_spatial_pattern_not_just_pedestal(self):
        rgb = np.zeros((20, 20, 3), dtype=np.float32)
        vmap = np.zeros((20, 20, 3), dtype=np.float32)
        vmap[:10, :, :] = 10.0   # top half brighter vignette estimate
        out = apply_vignette_correction(rgb, vmap)
        assert out[0, 0, 0] < out[19, 0, 0]   # top got subtracted more -> darker


class TestLoadVignetteMap:
    def test_missing_file_returns_none(self, tmp_path):
        assert load_vignette_map(str(tmp_path / "nope.fits")) is None

    def test_empty_path_returns_none(self):
        assert load_vignette_map("") is None
        assert load_vignette_map(None) is None

    def test_roundtrip_chw_to_hwc(self, tmp_path):
        from astropy.io import fits
        data_chw = np.random.default_rng(0).normal(size=(3, 12, 16)).astype(np.float32)
        path = tmp_path / "vmap.fits"
        fits.PrimaryHDU(data_chw).writeto(str(path))
        loaded = load_vignette_map(str(path))
        assert loaded.shape == (12, 16, 3)
        assert np.allclose(loaded[..., 0], data_chw[0])
        assert np.allclose(loaded[..., 2], data_chw[2])

    def test_wrong_shape_returns_none(self, tmp_path):
        from astropy.io import fits
        path = tmp_path / "bad.fits"
        fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32)).writeto(str(path))
        assert load_vignette_map(str(path)) is None


class TestBuildMastersVignetteWiring:
    def test_build_masters_sets_none_without_flag(self):
        from src.cli import _build_masters
        masters = _build_masters({'light': [], 'dark': [], 'flat': [], 'bias': []})
        assert masters['vignette'] is None

    def test_build_masters_loads_map_from_args(self, tmp_path):
        from types import SimpleNamespace

        from astropy.io import fits

        from src.cli import _build_masters
        path = tmp_path / "vmap.fits"
        fits.PrimaryHDU(np.zeros((3, 8, 8), dtype=np.float32)).writeto(str(path))
        args = SimpleNamespace(vignette_map=str(path))
        masters = _build_masters({'light': [], 'dark': [], 'flat': [], 'bias': []}, args=args)
        assert masters['vignette'] is not None
        assert masters['vignette'].shape == (8, 8, 3)

    def test_build_masters_missing_map_path_stays_none(self, tmp_path):
        from types import SimpleNamespace

        from src.cli import _build_masters
        args = SimpleNamespace(vignette_map=str(tmp_path / "missing.fits"))
        masters = _build_masters({'light': [], 'dark': [], 'flat': [], 'bias': []}, args=args)
        assert masters['vignette'] is None


class TestSplineMap:
    def _coarse(self, gh=14, gw=24):
        rng = np.random.default_rng(3)
        yy, xx = np.mgrid[0:gh, 0:gw]
        base = 0.03 * np.cos(xx / 7.0) * np.sin(yy / 5.0)
        return (base[..., None] + rng.normal(0, 0.004, (gh, gw, 3))).astype(np.float32)

    @pytest.mark.parametrize('shape', [(140, 240), (135, 241), (14, 24), (15, 97)])
    def test_is_scipys_cubic_zoom(self, shape):
        from scipy.ndimage import zoom
        c = self._coarse()
        z = zoom(c.astype(np.float64), (shape[0] / 14, shape[1] / 24, 1.0), order=3)
        assert z.shape[:2] == shape
        np.testing.assert_allclose(SplineMap(c, shape).full(), z, rtol=0, atol=1e-8)

    def test_a_single_row_or_column_map(self):
        c = np.full((1, 1, 3), 0.25, np.float32)
        np.testing.assert_allclose(SplineMap(c, (9, 7)).full(), 0.25, rtol=1e-6)

    def test_native_subtraction_is_bit_identical_to_numpy(self, monkeypatch):
        if vc._native is None or not hasattr(vc._native, 'vignette_apply_inplace'):
            pytest.skip('astro_native without vignette_apply_inplace')
        rgb = np.random.default_rng(1).normal(1000, 30, (150, 243, 3)).astype(np.float32)
        rgb[3, 4] = np.nan
        sm = SplineMap(self._coarse(), rgb.shape[:2])
        gain = (812.3, 0.0, 2047.9)
        a, b = rgb.copy(), rgb.copy()
        sm.subtract_from(a, gain)
        monkeypatch.setattr(vc, '_native', None)
        sm.subtract_from(b, gain)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, rgb - sm.full() * np.array(gain, np.float32))

    def test_inplace_keeps_the_frames_own_buffer(self):
        rgb = np.random.default_rng(1).normal(1000, 30, (64, 96, 3)).astype(np.float32)
        for fn in (apply_vignette_correction, apply_fraction):
            work = rgb.copy()
            copy = fn(work, self._coarse())
            np.testing.assert_array_equal(work, rgb)             # default: input untouched
            assert fn(work, self._coarse(), inplace=True) is work
            np.testing.assert_array_equal(work, copy)
