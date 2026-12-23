"""Tests for elastic (non-rigid, per-patch) local registration.

fit_displacement_field reuses DBE's Gaussian-weighted local-linear-regression
+ Tukey-biweight IRLS kernel (repurposed for a 2-channel displacement field
instead of a scalar brightness surface) -- these tests check the fit recovers
a known field from sparse correspondences, degrades safely below the star
floor, and clamps oversized displacement. apply_transform's composed-warp
round trip checks the affine+local-field sign/rotation composition is
correct empirically, not just derived on paper.
"""
from __future__ import annotations

import unittest

import numpy as np

from src.models import Config
from src.registration import (
    apply_transform,
    calc_common_crop,
    elastic_residual,
    fit_displacement_field,
    sample_displacement_field,
)


class TestFitDisplacementField(unittest.TestCase):
    """fit_displacement_field: recovery, star-count floor, clamping."""

    def test_fit_recovers_linear_gradient(self):
        H, W = 512, 512
        rng = np.random.default_rng(0)
        n = 60
        ref_xy = np.column_stack([
            rng.uniform(20, W - 20, n), rng.uniform(20, H - 20, n),
        ])  # (x, y)
        A, B = 3.0, -2.0  # px amplitude of the ground-truth gradient
        gt_dy = A * (ref_xy[:, 0] / W - 0.5)
        gt_dx = B * (ref_xy[:, 1] / H - 0.5)
        frame_xy = np.column_stack([ref_xy[:, 0] - gt_dx, ref_xy[:, 1] - gt_dy])

        field = fit_displacement_field(ref_xy, frame_xy, H, W)
        self.assertIsNotNone(field)
        self.assertEqual(field.shape, (Config.LOCAL_WARP_GRID_SIZE,
                                       Config.LOCAL_WARP_GRID_SIZE, 2))

        dy, dx = sample_displacement_field(field, H, W, ref_xy[:, 1], ref_xy[:, 0])
        np.testing.assert_allclose(dy, gt_dy, atol=0.5)
        np.testing.assert_allclose(dx, gt_dx, atol=0.5)

    def test_returns_none_below_star_floor(self):
        H, W = 256, 256
        n = Config.LOCAL_WARP_MIN_STARS - 1
        rng = np.random.default_rng(2)
        ref_xy = np.column_stack([
            rng.uniform(20, W - 20, n), rng.uniform(20, H - 20, n),
        ])
        frame_xy = ref_xy + 1.0
        field = fit_displacement_field(ref_xy, frame_xy, H, W)
        self.assertIsNone(field)

    def test_clamps_oversized_displacement(self):
        H, W = 256, 256
        n = 30
        rng = np.random.default_rng(1)
        ref_xy = np.column_stack([
            rng.uniform(20, W - 20, n), rng.uniform(20, H - 20, n),
        ])
        frame_xy = ref_xy.copy()
        frame_xy[:, 1] -= 50.0  # huge uniform y-displacement everywhere

        field = fit_displacement_field(ref_xy, frame_xy, H, W)
        self.assertIsNotNone(field)
        mag = np.hypot(field[..., 0], field[..., 1])
        self.assertLessEqual(float(mag.max()),
                             Config.LOCAL_WARP_MAX_DISPLACEMENT_PX + 1e-6)


class TestElasticResidual(unittest.TestCase):
    """elastic_residual: the residual-gate score of a frame after its displacement field,
    on stars the field was not fit to."""

    H = W = 1024

    def _pairs(self, n=80, seed=0):
        rng = np.random.default_rng(seed)
        ref = np.column_stack([rng.uniform(30, self.W - 30, n), rng.uniform(30, self.H - 30, n)])
        return ref, rng

    @staticmethod
    def _rms(ref, frame):
        return float(np.sqrt(np.mean(np.sum((ref - frame) ** 2, axis=1))))

    def test_a_smooth_distortion_is_corrected(self):
        ref, rng = self._pairs()
        # a field-varying offset, up to ~2.5 px at the bottom: fails a 1.5 px rigid gate
        dy = 2.5 * (ref[:, 1] / self.H) ** 2
        dx = 1.2 * (ref[:, 0] / self.W - 0.5)
        frame = ref - np.column_stack([dx, dy]) + rng.normal(0, 0.15, ref.shape)
        self.assertGreater(self._rms(ref, frame), 1.0)
        el = elastic_residual(ref, frame, self.H, self.W)
        self.assertIsNotNone(el)
        self.assertLess(el, 0.4)

    def test_pure_centroid_noise_is_not_flattered(self):
        ref, rng = self._pairs(seed=1)
        frame = ref + rng.normal(0, 1.2, ref.shape)      # no smooth structure to fit
        el = elastic_residual(ref, frame, self.H, self.W)
        self.assertIsNotNone(el)
        self.assertGreater(el, 0.9 * self._rms(ref, frame))

    def test_a_misregistered_frame_still_fails(self):
        ref, rng = self._pairs(seed=2)
        frame = ref.copy()
        frame[:, 0] -= 20.0                               # beyond the field's clamp
        el = elastic_residual(ref, frame, self.H, self.W)
        self.assertGreater(el, 20.0 - Config.LOCAL_WARP_MAX_DISPLACEMENT_PX - 0.5)

    def test_too_few_stars_gives_none(self):
        ref, _ = self._pairs(n=Config.LOCAL_WARP_MIN_STARS)
        self.assertIsNone(elastic_residual(ref, ref + 1.0, self.H, self.W))


class TestApplyTransformLocalField(unittest.TestCase):
    """Composed affine+local-field warp: verifies the sign/rotation
    composition (src(o) = R @ (o - D(o)) + t) empirically, not just on paper.
    """

    def test_composed_warp_samples_expected_source_point(self):
        from tests._rigid_helpers import rigid_transform

        H, W = 128, 128
        rng = np.random.default_rng(3)
        centers = rng.uniform(20, H - 20, size=(6, 2))
        amps = rng.uniform(0.5, 1.0, size=6)

        def f(y, x):
            val = np.zeros_like(np.asarray(y, dtype=np.float64))
            for (cy, cx), a in zip(centers, amps):
                val += a * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * 6.0 ** 2))
            return val

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        raw = f(yy, xx).astype(np.float32)[:, :, np.newaxis]

        angle = np.deg2rad(4.0)
        tx, ty = 5.0, -3.0
        transform = rigid_transform(angle, (tx, ty))

        dy0, dx0 = 2.5, -1.5  # constant local field applied everywhere
        field = np.zeros((Config.LOCAL_WARP_GRID_SIZE,
                          Config.LOCAL_WARP_GRID_SIZE, 2), dtype=np.float32)
        field[..., 0] = dy0
        field[..., 1] = dx0

        result = apply_transform(raw, transform=transform, local_field=field)

        R = transform.params[:2, :2]
        t_xy = transform.params[:2, 2]
        t_rowcol = np.array([t_xy[1], t_xy[0]])
        D = np.array([dy0, dx0])

        for oy, ox in [(64, 64), (40, 90), (90, 40)]:
            o = np.array([float(oy), float(ox)])
            # Matches apply_transform's pre-existing affine convention
            # (offset = -R @ t_rowcol, i.e. aligned[o] = raw[R @ (o -
            # t_rowcol)]) with the local field subtracted the same way the
            # translation already is: aligned[o] = raw[R @ (o - t_rowcol - D)].
            expected_src = R @ (o - t_rowcol - D)
            expected_val = float(f(np.array([expected_src[0]]),
                                   np.array([expected_src[1]]))[0])
            got_val = float(result[oy, ox, 0])
            self.assertAlmostEqual(
                got_val, expected_val, delta=0.05,
                msg=f"composed warp sign/rotation mismatch at o=({oy},{ox})")


class TestNativeFieldWarp(unittest.TestCase):
    """apply_transform with a field takes the native Lanczos-3 kernel: scored on a scene
    known at every coordinate, beside the scipy path used without the native module."""

    H, W = 160, 200

    def setUp(self):
        from src import registration
        if not registration.native_field_warp():
            self.skipTest("astro_native lacks warp_field_lanczos3_into")
        rng = np.random.default_rng(5)
        self.stars = list(zip(rng.uniform(15, self.H - 15, 25), rng.uniform(15, self.W - 15, 25),
                              rng.uniform(300, 3000, 25)))
        self.img = self._scene(*np.mgrid[0:self.H, 0:self.W].astype(np.float64)).astype(np.float32)
        g = np.linspace(-1, 1, Config.LOCAL_WARP_GRID_SIZE)
        gy, gx = np.meshgrid(g, g, indexing='ij')
        self.field = np.stack([1.7 * gy * gx, -2.1 * gx ** 2], axis=-1).astype(np.float32)
        self.crop = (12, self.H - 9, 10, self.W - 14)

    def _scene(self, y, x):
        lum = np.full(y.shape, 100.0)
        for cy, cx, a in self.stars:
            lum += a * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * 2.0 ** 2))
        return np.stack([lum, 0.7 * lum, 0.4 * lum], axis=-1)

    def _cases(self):
        from tests._rigid_helpers import rigid_transform
        return ({'transform': rigid_transform(np.deg2rad(3.0), (4.4, -2.7))},
                {'shift': (2.6, -1.4)}, {})

    def test_puts_the_light_where_the_field_says(self):
        from src.registration import _apply_transform_impl
        top, b, le, r = self.crop
        oy, ox = np.mgrid[0:self.H, 0:self.W].astype(np.float64)
        dy, dx = sample_displacement_field(self.field, self.H, self.W, oy, ox)
        for kw in self._cases():
            # aligned[o] = raw[R @ (o - t - D(o))]
            R, t_row, t_col = np.eye(2), 0.0, 0.0
            if 'transform' in kw:
                R = kw['transform'].params[:2, :2]
                t_col, t_row = kw['transform'].params[:2, 2]
            elif 'shift' in kw:
                t_row, t_col = kw['shift']
            y, x = oy - t_row - dy, ox - t_col - dx
            truth = self._scene(R[0, 0] * y + R[0, 1] * x, R[1, 0] * y + R[1, 1] * x)[top:b, le:r]
            got = apply_transform(self.img, local_field=self.field, crop=self.crop, **kw)
            slow = _apply_transform_impl(self.img, local_field=self.field, **kw)[top:b, le:r]
            for name, res in (('native', got), ('scipy', slow)):
                # stars 4.7 px wide, peaks to 3000: interpolation error below 1% of a peak
                self.assertLess(float(np.abs(res - truth).max()), 30.0, (name, list(kw)))
                self.assertLess(float(np.sqrt(np.mean((res - truth) ** 2))), 2.0, (name, list(kw)))

    def test_crop_out_and_full_frame_agree(self):
        t, b, le, r = self.crop
        for kw in self._cases():
            full = apply_transform(self.img, local_field=self.field, **kw)
            self.assertEqual(full.shape, self.img.shape)
            np.testing.assert_array_equal(
                apply_transform(self.img, local_field=self.field, crop=self.crop, **kw),
                full[t:b, le:r])
            for dtype in (np.float32, np.float64):          # written in place / copied in
                out = np.empty((b - t, r - le, 3), dtype)
                self.assertIs(apply_transform(self.img, local_field=self.field, crop=self.crop,
                                              out=out, **kw), out)
                np.testing.assert_array_equal(out, full[t:b, le:r])


class TestCalcCommonCropMargin(unittest.TestCase):
    """calc_common_crop's extra_margin_px shrinks the rectangle exactly."""

    def test_extra_margin_shrinks_by_exact_amount(self):
        shifts = [(0.0, 0.0), (2.0, -3.0), (-1.0, 4.0)]
        shape = (200, 300)
        no_margin = calc_common_crop(shifts, shape, extra_margin_px=0.0)
        with_margin = calc_common_crop(shifts, shape, extra_margin_px=5.0)
        top0, bottom0, left0, right0 = no_margin
        top1, bottom1, left1, right1 = with_margin
        self.assertEqual(top1, top0 + 5)
        self.assertEqual(bottom1, bottom0 - 5)
        self.assertEqual(left1, left0 + 5)
        self.assertEqual(right1, right0 - 5)


if __name__ == '__main__':
    unittest.main()


# ── deciding on its own (neither flag) ─────────────────────────────────────


def _pairs(rng, n, H, W, distort, noise=0.15):
    ref = np.column_stack([rng.uniform(0, W, n), rng.uniform(0, H, n)])
    x = (ref[:, 0] - W / 2) / (W / 2)
    y = (ref[:, 1] - H / 2) / (H / 2)
    r2 = x * x + y * y
    frame = ref.copy()
    frame[:, 0] += distort * r2 * x + rng.normal(0, noise, n)   # a radial distortion, in px
    frame[:, 1] += distort * r2 * y + rng.normal(0, noise, n)
    rms = float(np.sqrt(np.mean(np.sum((ref - frame) ** 2, axis=1))))
    return (ref, frame), rms


def test_elastic_would_help_on_a_distorted_field_only():
    from src.registration import elastic_would_help
    rng = np.random.default_rng(3)
    H, W = 1000, 1500
    for distort, want in ((2.0, True), (0.0, False)):
        corr, res = [], []
        for _ in range(8):
            c, r = _pairs(rng, 150, H, W, distort)
            corr.append(c)
            res.append(r)
        use, why = elastic_would_help(res, corr, H, W)
        assert use is want, why
        assert 'held-out' in why


def test_elastic_would_help_needs_enough_frames():
    from src.registration import elastic_would_help
    rng = np.random.default_rng(4)
    c, r = _pairs(rng, 150, 800, 800, 2.0)
    use, _ = elastic_would_help([r, 0.0, r], [c, None, c], 800, 800)
    assert use is None


def test_neither_flag_leaves_the_choice_to_the_run():
    from src.cli import parse_args
    base = ['-d', 'x', '-o', 'y.fits']
    assert parse_args(base).elastic_registration is None
    assert parse_args(base + ['--elastic-registration']).elastic_registration is True
    assert parse_args(base + ['--no-elastic-registration']).elastic_registration is False
    assert parse_args(base).local_normalize is None
    assert parse_args(base + ['--local-normalize']).local_normalize is True
    assert parse_args(base + ['--no-local-normalize']).local_normalize is False
