"""Tests for incremental stacking (--merge): registration, weighting,
validation, and header aggregation."""
import os
import tempfile
import unittest
import unittest.mock

import numpy as np
from astropy.io import fits

from src.merge import (
    apply_merge_header,
    load_merge_stack,
    merge_previous_stacks,
    read_merge_meta,
    seed_reference_header,
)
from tests._helpers import near


def _star_field(shift=(0.0, 0.0), rot_deg=0.0, seed=0, H=256, W=320, noise=5.0):
    """Synthetic RGB star field; optionally shifted/rotated (same sky)."""
    rng = np.random.default_rng(seed)
    star_rng = np.random.default_rng(99)  # same stars every call
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    # rotate/shift the sampling grid about the image centre
    th = np.deg2rad(rot_deg)
    cy, cx = H / 2.0, W / 2.0
    ry = (yy - cy) * np.cos(th) - (xx - cx) * np.sin(th) + cy - shift[0]
    rx = (yy - cy) * np.sin(th) + (xx - cx) * np.cos(th) + cx - shift[1]
    img = np.full((H, W), 1000.0)
    for _ in range(40):
        sy, sx = star_rng.uniform(20, H - 20), star_rng.uniform(20, W - 20)
        amp = star_rng.uniform(2000, 9000)
        a, b = sy - cy + shift[0], sx - cx + shift[1]              # where the star lands in this picture
        s = near((H, W), a * np.cos(th) + b * np.sin(th) + cy, b * np.cos(th) - a * np.sin(th) + cx, 1.8)
        img[s] += amp * np.exp(-((ry[s] - sy) ** 2 + (rx[s] - sx) ** 2) / (2 * 1.8 ** 2))
    img = img + rng.normal(0, noise, (H, W))
    return np.stack([img, img, img], axis=2).astype(np.float32)


def _write_stack(path, rgb, nframes=None, rawstack=True, intgtime=None):
    hdu = fits.PrimaryHDU(data=np.transpose(rgb, (2, 0, 1)).astype(np.float32))
    if rawstack:
        hdu.header['RAWSTACK'] = (True, 'linear stack')
    if nframes is not None:
        hdu.header['NFRAMES'] = nframes
    if intgtime is not None:
        hdu.header['INTGTIME'] = intgtime
    hdu.writeto(path, overwrite=True)


class TestLoadMergeStack(unittest.TestCase):

    def test_rejects_processed(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'proc.fits')
            _write_stack(p, _star_field(), nframes=10, rawstack=False)
            with self.assertRaises(ValueError):
                load_merge_stack(p)

    def test_loads_linear(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'lin.fits')
            _write_stack(p, _star_field(), nframes=42, intgtime=420.0)
            data, meta = load_merge_stack(p)
            self.assertEqual(data.shape, (256, 320, 3))
            self.assertEqual(meta['nframes'], 42)
            self.assertEqual(meta['intgtime'], 420.0)


class TestMergePreviousStacks(unittest.TestCase):

    def test_weighted_mean_identity_alignment(self):
        """Same sky, zero offset: merged = (w1*a + w2*b) / (w1+w2)."""
        with tempfile.TemporaryDirectory() as td:
            # Stack noise falls as 1/sqrt(N), as it does for real stacks, so
            # the inverse-variance weights come out at the frame-count ratio.
            a = _star_field(seed=1, noise=5.0 * np.sqrt(3.0))
            b = _star_field(seed=2, noise=5.0)
            p = os.path.join(td, 'prev.fits')
            _write_stack(p, b, nframes=30)
            merged, info = merge_previous_stacks(a, 10, [p])
            expected = (10.0 * a.astype(np.float64)
                        + 30.0 * b.astype(np.float64)) / 40.0
            # interior only: warp of a zero-offset transform is near-exact
            m = 8
            diff = np.abs(merged[m:-m, m:-m].astype(np.float64)
                          - expected[m:-m, m:-m])
            self.assertLess(float(diff.max()), 3.0)
            self.assertEqual(info['total_frames'], 40)

    def test_rotated_shifted_stack_aligns(self):
        """A shifted + rotated previous stack must land on the new grid."""
        with tempfile.TemporaryDirectory() as td:
            new = _star_field(seed=3)
            prev = _star_field(shift=(6.4, -9.2), rot_deg=1.2, seed=4)
            p = os.path.join(td, 'prev.fits')
            _write_stack(p, prev, nframes=10)
            merged, info = merge_previous_stacks(new, 10, [p])
            # equal weights: merged = (new + aligned_prev) / 2. If alignment
            # worked, merged stars sit where new's stars sit -> the merged
            # image correlates much better with new than the raw prev did.
            m = 30
            lum = lambda x: x[m:-m, m:-m, 1].astype(np.float64).ravel()
            c_prev = np.corrcoef(lum(new), lum(prev))[0, 1]
            c_merged = np.corrcoef(lum(new), lum(merged))[0, 1]
            self.assertGreater(c_merged, 0.98)
            self.assertGreater(c_merged, c_prev + 0.05)

    def test_previous_stack_is_mapped_onto_the_current_flux_scale(self):
        """A stack captured at another exposure/gain must not be averaged in
        raw ADU: 2.5x the signal plus a different sky pedestal lands back on
        the current stack's scale."""
        with tempfile.TemporaryDirectory() as td:
            new = _star_field(seed=1, noise=5.0)
            base = _star_field(seed=2, noise=0.0)
            prev = (base - 1000.0) * 2.5 + 400.0
            prev = prev + np.random.default_rng(7).normal(0, 12.5, prev.shape[:2])[:, :, None]
            p = os.path.join(td, 'prev.fits')
            _write_stack(p, prev.astype(np.float32), nframes=30)
            merged, info = merge_previous_stacks(new, 30, [p])
            m = 8
            a = merged[m:-m, m:-m, 1].astype(np.float64).ravel()
            b = new[m:-m, m:-m, 1].astype(np.float64).ravel()
            slope = np.polyfit(b, a, 1)[0]
            self.assertAlmostEqual(slope, 1.0, delta=0.03)
            self.assertAlmostEqual(float(np.median(a)), float(np.median(b)), delta=3.0)
            self.assertEqual(info['weighting'], 'inverse-variance')

    def test_same_settings_stack_is_not_rescaled(self):
        with tempfile.TemporaryDirectory() as td:
            new = _star_field(seed=1)
            p = os.path.join(td, 'prev.fits')
            _write_stack(p, _star_field(seed=2), nframes=10)
            from src.merge import _match_flux_scale
            gains, offsets, _ = _match_flux_scale(
                new, _star_field(seed=2), np.ones(new.shape[:2], dtype=bool))
            np.testing.assert_array_equal(gains, np.ones(3))
            np.testing.assert_allclose(offsets, 0.0, atol=1.0)

    def test_weights_follow_measured_noise_not_frame_count(self):
        """Equal frame counts but 3x the noise in one stack: the merge must
        beat a plain mean and approach the inverse-variance optimum."""
        with tempfile.TemporaryDirectory() as td:
            truth = _star_field(seed=1, noise=0.0)
            good = _star_field(seed=1, noise=5.0) - truth
            noisy = _star_field(seed=1, noise=15.0) - truth
            rng = np.random.default_rng(3)
            good = rng.normal(0, 5.0, truth.shape[:2])[:, :, None] + truth
            noisy = rng.normal(0, 15.0, truth.shape[:2])[:, :, None] + truth
            p = os.path.join(td, 'prev.fits')
            _write_stack(p, noisy.astype(np.float32), nframes=10)
            merged, _ = merge_previous_stacks(good.astype(np.float32), 10, [p])
            m = 8
            err = (merged - truth)[m:-m, m:-m, 1].std()
            plain = np.sqrt(5.0 ** 2 + 15.0 ** 2) / 2.0      # 7.9
            optimum = 1.0 / np.sqrt(1 / 25.0 + 1 / 225.0)    # 4.74
            self.assertLess(err, plain - 1.5)
            self.assertLess(err, optimum + 0.8)

    def test_low_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            new = _star_field(seed=5)
            # different sky entirely -> registration garbage or low overlap
            rng = np.random.default_rng(6)
            junk = np.clip(rng.normal(1000, 5, (256, 320, 3)), 0,
                           None).astype(np.float32)
            p = os.path.join(td, 'junk.fits')
            _write_stack(p, junk, nframes=10)
            with self.assertRaises(ValueError):
                merge_previous_stacks(new, 10, [p])


    def test_skip_unusable_leaves_out_a_bad_session(self):
        # The hierarchical combine (skip_unusable=True): one junk session among good
        # ones is left out, not fatal; --merge (default) still refuses.
        with tempfile.TemporaryDirectory() as td:
            new = _star_field(seed=5)
            good = os.path.join(td, 'good.fits')
            _write_stack(good, _star_field(shift=(3.0, -2.0), seed=7), nframes=20)
            rng = np.random.default_rng(6)
            bad = os.path.join(td, 'junk.fits')
            _write_stack(bad, np.clip(rng.normal(1000, 5, (256, 320, 3)), 0,
                                      None).astype(np.float32), nframes=9)
            merged, info = merge_previous_stacks(new, 10, [good, bad], skip_unusable=True)
            self.assertEqual(info['sources'], ['good.fits'])
            self.assertEqual(info['skipped'], ['junk.fits'])
            self.assertEqual(info['total_frames'], 30)
            self.assertTrue(np.all(np.isfinite(merged)))
            with self.assertRaises(ValueError):
                merge_previous_stacks(new, 10, [good, bad])

    def test_zero_padding_edge_is_not_detected_as_stars(self):
        # A previous stack smaller than the current one is zero-padded (top-left);
        # the sky-to-zero edge read as a row of bright "stars" that crowded the real
        # ones out of the blind match (a real 1840x2902 Whirlpool session padded to
        # 1992x2949 was refused for it). Stars must come from its own pixels only.
        import src.merge as merge_mod
        from src.blind_match import _extract_xy
        seen = []
        real = merge_mod._detect_stars

        def spy(lum):
            out = real(lum)
            seen.append((lum.shape, out))
            return out
        with tempfile.TemporaryDirectory() as td:
            # Origin stacks sit on a ~12k ADU sky, brighter than most stars' peaks
            new = _star_field(seed=5) + 11000.0
            prev = _star_field(rot_deg=9.0, shift=(4.0, -6.0), seed=8)[:220, :280] + 11000.0
            p = os.path.join(td, 'small.fits')
            _write_stack(p, np.ascontiguousarray(prev), nframes=20)
            with unittest.mock.patch.object(merge_mod, '_detect_stars', spy):
                _, info = merge_previous_stacks(new, 10, [p])
        self.assertEqual(info['sources'], ['small.fits'])
        prev_xy = _extract_xy(seen[1][1], 40)          # [0] is the current stack
        on_edge = (np.abs(prev_xy[:, 0] - 279) < 6) | (np.abs(prev_xy[:, 1] - 219) < 6)
        self.assertEqual(int(on_edge.sum()), 0)


def _sky_view(y0, x0, H, W, rot_deg, seed, size=1100, noise=6.0, n_stars=420):
    """An (H, W) view, cut at (y0, x0) and turned about its centre, of one fixed starry sky."""
    star_rng = np.random.default_rng(99)
    sy, sx = star_rng.uniform(5, size - 5, (2, n_stars))
    amp = 10 ** star_rng.uniform(2.5, 4.0, n_stars)
    cy, cx = y0 + H / 2.0, x0 + W / 2.0
    c, s = np.cos(np.deg2rad(rot_deg)), np.sin(np.deg2rad(rot_deg))
    vy = c * (sy - cy) - s * (sx - cx) + H / 2.0
    vx = s * (sy - cy) + c * (sx - cx) + W / 2.0
    img = np.full((H, W), 1000.0)
    for y, x, f in zip(vy, vx, amp):
        i, j = int(round(y)), int(round(x))
        i0, i1, j0, j1 = max(i - 9, 0), min(i + 10, H), max(j - 9, 0), min(j + 10, W)
        if i0 < i1 and j0 < j1:
            yy, xx = np.mgrid[i0:i1, j0:j1]
            img[i0:i1, j0:j1] += f * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.8 ** 2))
    rgb = img[..., None] + np.random.default_rng(seed).normal(0, noise, (H, W, 3))
    return rgb.astype(np.float32)


class TestLargerPreviousStack(unittest.TestCase):
    """An earlier stack that covers more sky than this one was cut to its top-left corner
    at this one's size before it was matched: a field at its centre used a third of the
    overlap, and one at the bottom right was refused as the wrong target."""

    SIZE = 420

    def _merge(self, y0, x0, rot):
        n = self.SIZE
        new = _sky_view(y0, x0, n, n, rot, seed=1)
        truth = _sky_view(y0, x0, n, n, rot, seed=0, noise=0.0)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'wide.fits')
            _write_stack(p, _sky_view(0, 0, 1100, 1100, 0.0, seed=2), nframes=10)
            merged, info = merge_previous_stacks(new, 10, [p])
        self.assertEqual(merged.shape, new.shape)
        return new - truth, merged - truth, info

    def _check(self, y0, x0, rot):
        before, after, info = self._merge(y0, x0, rot)
        self.assertEqual(info['sources'], ['wide.fits'])
        self.assertGreater(float((info['coverage'] > 0.9).mean()), 0.95)
        sigma = lambda d: 1.4826 * np.median(np.abs(d - np.median(d)))
        n = self.SIZE // 2          # the noise falls in every quarter of the picture
        for q in ((slice(0, n), slice(0, n)), (slice(0, n), slice(n, None)),
                  (slice(n, None), slice(0, n)), (slice(n, None), slice(n, None))):
            self.assertLess(sigma(after[q]), 0.8 * sigma(before[q]))
        # the stars land on each other: no dipoles where the sky is bright
        self.assertLess(float(np.percentile(np.abs(after), 99.9)), 60.0)

    def test_field_at_its_centre(self):
        self._check(340, 340, 0.0)

    def test_turned_field_at_its_centre(self):
        self._check(340, 340, 11.0)

    def test_turned_field_at_its_bottom_right(self):
        self._check(610, 600, -7.0)

    def test_larger_on_one_axis_only(self):
        new = _sky_view(300, 100, 420, 500, 3.0, seed=1)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'tall.fits')
            _write_stack(p, _sky_view(0, 120, 900, 460, 0.0, seed=2), nframes=10)
            _, info = merge_previous_stacks(new, 10, [p])
        self.assertGreater(float((info['coverage'] > 0.9).mean()), 0.8)

    def test_translation_fallback_without_stars(self):
        import src.merge as merge_mod
        new = _sky_view(610, 600, 420, 420, 0.0, seed=1)[..., 1]
        wide = _sky_view(0, 0, 1100, 1100, 0.0, seed=2)[..., 1]
        with unittest.mock.patch.object(merge_mod, '_detect_stars', return_value=None):
            tf, shift = merge_mod._register_stack(new, wide, None)
        self.assertIsNone(tf)
        np.testing.assert_allclose(shift, (-610.0, -600.0), atol=0.5)


class TestCopyCelestialWcs(unittest.TestCase):

    def test_copies_the_reference_wcs(self):
        from astropy.wcs import WCS

        from src.merge import copy_celestial_wcs
        w = WCS(naxis=2)
        w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        w.wcs.crval = [283.4, 33.03]
        w.wcs.crpix = [1492.0, 970.0]
        w.wcs.cd = [[-4.1e-4, 1.3e-5], [1.3e-5, 4.1e-4]]
        ref = w.to_header()
        ref['NAXIS'] = 3
        out = fits.Header()
        self.assertTrue(copy_celestial_wcs(out, ref))
        got = WCS(out, naxis=2)
        self.assertTrue(got.has_celestial)
        np.testing.assert_allclose(got.wcs_pix2world([[100.0, 200.0]], 0),
                                   w.wcs_pix2world([[100.0, 200.0]], 0))

    def test_no_reference_wcs_copies_nothing(self):
        from src.merge import copy_celestial_wcs
        out = fits.Header()
        self.assertFalse(copy_celestial_wcs(out, fits.Header({'NAXIS': 3})))
        self.assertNotIn('CTYPE1', out)

class TestApplyMergeHeader(unittest.TestCase):

    def test_header_sums(self):
        hdr = fits.Header()
        hdr['NFRAMES'] = 35
        hdr['INTGTIME'] = 350.0
        hdr['INTGMIN'] = 350.0 / 60
        hdr['TOTEXP'] = 350.0
        hdr['DATEFRST'] = '2026-07-01T21:18:43'
        hdr['DATELAST'] = '2026-07-01T22:20:00'
        info = {'n_sources': 1, 'sources': ['old.fits'],
                'total_frames': 268, 'total_intgtime': 2330.0,
                'total_totexp': 2330.0,
                'datefrst': '2026-06-20T20:00:00',
                'datelast': '2026-06-20T21:00:00'}
        apply_merge_header(hdr, info)
        self.assertEqual(hdr['NFRAMES'], 268)
        self.assertEqual(hdr['MERGED'], 1)
        self.assertEqual(hdr['MRGSRC1'], 'old.fits')
        self.assertAlmostEqual(hdr['INTGTIME'], 2680.0)
        self.assertAlmostEqual(hdr['TOTEXP'], 2680.0)
        self.assertEqual(hdr['DATEFRST'], '2026-06-20T20:00:00')
        self.assertEqual(hdr['DATELAST'], '2026-07-01T22:20:00')


class TestReadMergeMeta(unittest.TestCase):
    def test_matches_load_merge_stack_without_touching_pixels(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'lin.fits')
            _write_stack(p, _star_field(), nframes=42, intgtime=420.0)
            _, full = load_merge_stack(p)
            self.assertEqual(read_merge_meta(p), full)

    def test_does_not_validate_rawstack(self):
        """Choosing a reference by depth must not fail on a stack that
        load_merge_stack would refuse -- that check runs on the chosen one."""
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'proc.fits')
            _write_stack(p, _star_field(), nframes=10, rawstack=False)
            self.assertEqual(read_merge_meta(p)['nframes'], 10)


class TestHierarchicalHeaderChains(unittest.TestCase):
    """A hierarchical combine builds its header from scratch.

    ``apply_merge_header`` was written for ``--merge``, where the header already
    holds this session's totals and it only adds previous stacks -- so it guards
    every aggregate with "already present". On a fresh header every guard
    skipped, silently: the combined output lost its integration time and dates,
    and, never marked RAWSTACK, could not be fed back into ``--merge`` or
    ``--transient-detect``.
    """

    REF = {'nframes': 100, 'intgtime': 1000.0, 'totexp': 1000.0,
           'datefrst': '2026-06-01T21:00:00', 'datelast': '2026-06-01T23:00:00'}
    INFO = {'n_sources': 1, 'sources': ['other.fits'], 'total_frames': 160,
            'total_intgtime': 600.0, 'total_totexp': 600.0,
            'datefrst': '2026-05-20T20:00:00', 'datelast': '2026-05-20T21:00:00'}

    def _combined_header(self):
        hdr = fits.Header()
        seed_reference_header(hdr, self.REF)
        apply_merge_header(hdr, self.INFO)
        return hdr

    def test_totals_include_the_reference_and_the_others(self):
        hdr = self._combined_header()
        self.assertEqual(hdr['NFRAMES'], 160)
        self.assertAlmostEqual(hdr['INTGTIME'], 1600.0)
        self.assertAlmostEqual(hdr['INTGMIN'], 1600.0 / 60.0)
        self.assertAlmostEqual(hdr['TOTEXP'], 1600.0)

    def test_dates_span_every_stack(self):
        hdr = self._combined_header()
        self.assertEqual(hdr['DATEFRST'], '2026-05-20T20:00:00')
        self.assertEqual(hdr['DATELAST'], '2026-06-01T23:00:00')

    def test_the_result_is_marked_a_linear_stack(self):
        self.assertTrue(self._combined_header()['RAWSTACK'])

    def test_without_seeding_the_aggregates_are_silently_lost(self):
        """The bug, reproduced: apply_merge_header alone on a fresh header."""
        hdr = fits.Header()
        apply_merge_header(hdr, self.INFO)
        self.assertNotIn('INTGTIME', hdr)
        self.assertNotIn('RAWSTACK', hdr)

    def test_the_combined_output_can_be_merged_again(self):
        """The property that matters: write it, and load_merge_stack accepts it
        with the right totals."""
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'combined.fits')
            hdu = fits.PrimaryHDU(data=np.transpose(_star_field(), (2, 0, 1)))
            seed_reference_header(hdu.header, self.REF)
            apply_merge_header(hdu.header, self.INFO)
            hdu.writeto(p)

            _, meta = load_merge_stack(p)          # raises without RAWSTACK

            self.assertEqual(meta['nframes'], 160)
            self.assertAlmostEqual(meta['intgtime'], 1600.0)

    def test_a_reference_with_no_totals_leaves_them_absent_not_zero(self):
        hdr = fits.Header()
        seed_reference_header(hdr, {'nframes': 0, 'intgtime': 0.0, 'totexp': 0.0,
                                    'datefrst': None, 'datelast': None})
        self.assertNotIn('INTGTIME', hdr)
        self.assertNotIn('DATEFRST', hdr)
        self.assertTrue(hdr['RAWSTACK'])


if __name__ == '__main__':
    unittest.main()


class TestFootprintRimIsTrimmed(unittest.TestCase):

    def _merge_with_bright_rim(self, trim):
        import src.merge as m
        old = m._FOOTPRINT_TRIM_PX
        m._FOOTPRINT_TRIM_PX = trim
        try:
            with tempfile.TemporaryDirectory() as td:
                new = _star_field(seed=3, noise=1.0)
                base = _star_field(shift=(-6.0, 0.0), seed=4, noise=1.0)   # sits 6 px lower
                prev = base.copy()
                prev[:2, :, :] += 500.0            # the rim of the previous stack
                p = os.path.join(td, 'prev.fits')
                _write_stack(p, prev, nframes=10)
                merged, _ = m.merge_previous_stacks(new, 10, [p])
            return merged
        finally:
            m._FOOTPRINT_TRIM_PX = old

    def test_bright_rim_of_a_warped_stack_does_not_leak(self):
        # rim lands on rows ~6-7 of the new grid; sky there is ~1000
        leak_off = float(np.median(self._merge_with_bright_rim(0)[6:8, 40:280, 1])) - 1000.0
        leak_on = float(np.median(self._merge_with_bright_rim(3)[6:8, 40:280, 1])) - 1000.0
        self.assertGreater(leak_off, 100.0)      # the artifact is real without the trim
        self.assertLess(abs(leak_on), 10.0)      # and gone with it


def _scene(shift=(0.0, 0.0), H=256, W=320, seed=0, clip=None):
    """Star field plus a large nebula (so the overlap's median is not sky);
    sky-free. ``clip``: saturate star cores at this level (neutral)."""
    f = _star_field(shift=shift, seed=seed, H=H, W=W, noise=1.0)[:, :, 0].astype(np.float64) - 1000.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    neb = 1500.0 * np.exp(-((yy - H / 2 - shift[0]) ** 2 + (xx - W / 2 - shift[1]) ** 2) / (2 * 70.0 ** 2))
    img = np.stack([f + 1.6 * neb, f + neb, f + 0.6 * neb], axis=2)   # red nebula
    if clip is not None:
        img = np.minimum(img, clip)
    return img


class TestSkyOffsetSurface(unittest.TestCase):
    """Sessions with different sky gradients and colours must not step at the
    previous stack's footprint edge (real five-session Lagoon combine: diagonal
    seams and a red rim)."""

    def _merge(self, use_surface):
        import src.merge as m
        real = m._sky_offset_surface
        if not use_surface:
            m._sky_offset_surface = lambda *a, **k: None
        try:
            H, W = 512, 640          # >= 30 whole 48-px blocks in the overlap
            new = (_scene(H=H, W=W) + np.array([1000.0, 900.0, 800.0])).astype(np.float32)
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
            grad = (xx / W)[..., None] * np.array([400.0, 60.0, 30.0])  # red LP gradient
            prev = (_scene(shift=(40.0, 0.0), H=H, W=W) * np.array([0.8, 1.0, 1.25])
                    + np.array([300.0, 500.0, 700.0]) + grad).astype(np.float32)
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, 'prev.fits')
                _write_stack(p, prev, nframes=40)
                merged, _ = m.merge_previous_stacks(new, 10, [p])
            return merged.astype(np.float64), new.astype(np.float64)
        finally:
            m._sky_offset_surface = real

    def _step(self, merged, new):
        # the previous stack covers rows < ~470 of the new grid; sky far from the
        # nebula, on both sides of its footprint edge and at both ends of the gradient
        d = merged - new
        inside_l = np.median(d[440:460, 10:80], axis=(0, 1))
        inside_r = np.median(d[440:460, 560:630], axis=(0, 1))
        outside = np.median(d[480:505, 10:80], axis=(0, 1))     # new stack alone: 0
        return np.abs(inside_l - outside), np.abs(inside_r - outside)

    def test_no_step_at_the_footprint_edge(self):
        step, step_right = self._step(*self._merge(True))
        self.assertLess(step.max(), 15.0)
        self.assertLess(step_right.max(), 15.0)

    def test_a_constant_offset_left_one(self):
        step, step_right = self._step(*self._merge(False))
        self.assertGreater(max(step.max(), step_right.max()), 50.0)


class TestSkyLevelMismatch(unittest.TestCase):
    """A stack calibrated with a wrong dark carries a ~100,000 ADU pedestal (a Whirlpool
    combine whose reference had one came out at sky 200k / 121k / 167k against 4-5k for
    healthy stacks). The merge's offset absorbs it silently; it must say so."""

    def _arrays(self, pedestal):
        a = np.full((64, 64, 3), 4000.0, np.float32)
        b = a * 1.0 + np.array(pedestal, np.float32)
        return a, b, np.ones((64, 64), bool)

    def test_healthy_gradient_is_silent(self):
        from src.merge import sky_level_mismatch
        a, b, v = self._arrays([900.0, 600.0, 300.0])
        self.assertIsNone(sky_level_mismatch(b, a, v, np.ones(3)))

    def test_pedestal_in_the_reference_is_named(self):
        from src.merge import sky_level_mismatch
        a, b, v = self._arrays([196000.0, 117000.0, 163000.0])
        why = sky_level_mismatch(b, a, v, np.array([3.1, 4.6, 3.95]))
        self.assertIn('R ', why)
        self.assertIn('pedestal', why)

    def test_pedestal_in_the_input_is_named(self):
        from src.merge import sky_level_mismatch
        a, b, v = self._arrays([100000.0, 0.0, 0.0])
        why = sky_level_mismatch(a, b, v, np.ones(3))
        self.assertIn('R ', why)
        self.assertNotIn('G ', why)

    def test_merge_warns_and_records_the_stack(self):
        import contextlib
        import io

        import src.merge as m
        H, W = 256, 320
        new = (_scene(H=H, W=W) + 200000.0).astype(np.float32)   # reference with a pedestal
        prev = (_scene(shift=(20.0, 0.0), H=H, W=W) + 800.0).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'prev.fits')
            _write_stack(p, prev, nframes=40)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                _, info = m.merge_previous_stacks(new, 10, [p])
        self.assertIn('pedestal', buf.getvalue())
        self.assertEqual(info.get('sky_mismatch'), ['prev.fits'])


class TestClippedCoresStayNeutral(unittest.TestCase):
    """Neutral saturated cores must stay neutral through per-channel merge gains."""

    def _merge(self, neutralise):
        import src.merge as m
        real = m._near_clipped
        if not neutralise:
            m._near_clipped = lambda img: (*(np.zeros(img.shape[:2], np.float32),) * 2, False)
        try:
            new = (_scene(clip=6000.0) + 1000.0).astype(np.float32)
            gains = np.array([1.0, 0.8, 0.5])                         # B needs x2
            prev = _scene(shift=(5.0, 3.0))
            cores = (prev >= 6000.0).any(axis=2)
            prev = (prev + 1000.0) * gains
            prev[cores] = 7000.0                  # grey in its own stack, before the merge's gains
            prev = prev.astype(np.float32)
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, 'prev.fits')
                _write_stack(p, prev, nframes=40)
                merged, _ = m.merge_previous_stacks(new, 10, [p])
            return merged
        finally:
            m._near_clipped = real

    def _core_ratio(self, merged):
        lum = merged.sum(axis=2)
        cores = lum >= np.percentile(lum, 99.95)
        return float(np.median(merged[cores][:, 2] / merged[cores][:, 0]))

    def test_cores_neutral(self):
        self.assertLess(abs(self._core_ratio(self._merge(True)) - 1.0), 0.05)

    def test_cores_coloured_without_it(self):
        self.assertGreater(abs(self._core_ratio(self._merge(False)) - 1.0), 0.15)


class TestNightsClippingAtDifferentLevels(unittest.TestCase):
    """Seven Orion Nebula nights of different exposure and gain, each clipped at its own level
    on the common flux scale: the mean took the clipped samples too, and made every pixel any
    night had clipped grey, a flat hard-edged patch around the white core (issue #645)."""

    CEILING = 65000.0
    H, W = 320, 400

    @classmethod
    def _truth(cls, bright=8):
        """A red nebula (55,000 / 33,000 / 27,000 at its peak) among stars."""
        yy, xx = np.mgrid[0:cls.H, 0:cls.W].astype(np.float64)
        neb = np.exp(-((yy - 160) ** 2 + (xx - 200) ** 2) / (2 * 45.0 ** 2))
        img = neb[..., None] * np.array([55000.0, 33000.0, 27000.0]) + 1000.0
        rng = np.random.default_rng(5)
        cls.stars = []
        for k in range(36):
            sy, sx = rng.uniform(15, cls.H - 15), rng.uniform(15, cls.W - 15)
            if np.hypot(sy - 160, sx - 200) < 90:
                continue
            amp = 400000.0 if len(cls.stars) < bright else rng.uniform(3000, 10000)
            cls.stars.append((sy, sx, amp))
            s = near((cls.H, cls.W), sy, sx, 2.0)
            img[s] += (amp * np.exp(-((yy[s] - sy) ** 2 + (xx[s] - sx) ** 2) / 8.0))[..., None] * [1.0, 0.9, 0.8]
        return img

    def _night(self, truth, exposure, seed, clip=True):
        img = truth * exposure
        img += np.random.default_rng(seed).normal(0, 15.0, img.shape)
        if clip:
            over = img.max(axis=2) >= self.CEILING
            img = np.minimum(img, self.CEILING)
            img[over] = self.CEILING            # as debayer.neutralise_clipped leaves it
        return img.astype(np.float32)

    def _merge(self, exposures, clip=True, **kw):
        truth = self._truth()
        nights = [self._night(truth, e, i, clip) for i, e in enumerate(exposures)]
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for i, n in enumerate(nights[1:]):
                paths.append(os.path.join(td, f'n{i}.fits'))
                _write_stack(paths[-1], n, nframes=40)
            merged, info = merge_previous_stacks(nights[0], 40, paths, **kw)
        return truth, nights, merged, info

    def _check_nebula(self, truth, nights, merged):
        # the exposure-2.5 night clipped here (at 26,000 on the reference's scale)
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        neb = np.hypot(yy - 160, xx - 200) < 75
        self.assertGreater(int((nights[1][neb].min(axis=1) >= self.CEILING).sum()), 5000)
        rel = merged[neb] / truth[neb] - 1.0
        self.assertLess(float(np.abs(rel).max()), 0.05)         # level and colour both

    def test_the_night_that_did_not_clip_decides(self):
        for kw in ({}, {'proper': True}, {'consistency': True}):
            with self.subTest(**kw):
                truth, nights, merged, _ = self._merge([1.0, 2.5, 0.5], **kw)
                self._check_nebula(truth, nights, merged)

    def test_cores_grey_above_each_channels_own_sky_are_recognised(self):
        """The colour scales leave a clipped core as grey light on top of the scaled sky (#656), so
        its R, G and B differ by as much as the skies do."""
        from src.color_calibrate import _neutral_core_weight, _SkySurface
        from src.merge import _grey_cores
        sky = np.array([12000.0, 16500.0, 18000.0])
        img = (sky + np.random.default_rng(1).normal(0, 40, (200, 240, 3))).astype(np.float32)
        cores = np.zeros((200, 240), bool)
        for (y, x), light in zip(((30, 40), (40, 180), (150, 60), (160, 200)), (90000, 60000, 50000, 45000)):
            img[y - 2:y + 3, x - 2:x + 3] = sky + light
            cores[y - 2:y + 3, x - 2:x + 3] = True
        img[98:103, 118:123] = sky + np.array([60000, 45000, 30000])        # a coloured star
        self.assertIsNone(_neutral_core_weight(img, _SkySurface(img)))      # equal values: finds none
        np.testing.assert_array_equal(_grey_cores(img) > 0, cores)
        level = img.copy()                                                  # and the older kind
        level[cores] = level[cores].max(axis=1, keepdims=True)
        np.testing.assert_array_equal(_grey_cores(level) > 0, cores)

    def test_frame_count_weights_too(self):
        with unittest.mock.patch('src.merge._pixel_noise', return_value=float('nan')):
            truth, nights, merged, info = self._merge([1.0, 2.5, 0.5])
        self.assertEqual(info['weighting'], 'frame-count')
        self._check_nebula(truth, nights, merged)

    def test_the_reference_can_be_the_clipped_one(self):
        truth, nights, merged, _ = self._merge([2.5, 1.0, 0.6])
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        neb = np.hypot(yy - 160, xx - 200) < 75
        rel = merged[neb] / (2.5 * truth[neb]) - 1.0
        self.assertLess(float(np.abs(rel).max()), 0.06)

    def test_where_every_night_clips_the_highest_ceiling_stays_and_is_neutral(self):
        _, _, merged, _ = self._merge([1.0, 2.5, 0.5])
        cores = np.array([merged[round(y), round(x)] for y, x, amp in self.stars if amp > 1e5])
        self.assertLess(float(np.ptp(cores, axis=1).max()), 1.0)
        # exposure 0.5: its ceiling is 130,000 on the reference's scale, never above it
        np.testing.assert_allclose(cores, 2 * self.CEILING, rtol=0.05)

    def test_nights_that_do_not_clip_are_the_plain_mean(self):
        """And with clipped nights, pixels away from every plateau do not change at all."""
        import src.merge as m
        _, _, merged, _ = self._merge([1.0, 2.5, 0.5])
        with unittest.mock.patch.object(m, '_clipped_samples', return_value=None):
            _, _, plain, _ = self._merge([1.0, 2.5, 0.5])
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        far = np.hypot(yy - 160, xx - 200) > 95
        for y, x, amp in self.stars:
            if amp > 1e5:
                far &= np.hypot(yy - y, xx - x) > 24
        self.assertGreater(float(far.mean()), 0.4)
        np.testing.assert_array_equal(merged[far], plain[far])

    def test_a_night_with_too_few_clipped_stars_does_not_pass_for_unclipped(self):
        """Two flat grey cores are too few to call it clipping for sure; where the other night
        clipped too, that night's lower ceiling must not take the place of the higher one."""
        few = self._night(self._truth(bright=2), 1.6, 1)
        both = [(round(y), round(x)) for y, x, amp in self.stars if amp > 1e5]
        ref = self._night(self._truth(), 1.0, 0)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'few.fits')
            _write_stack(p, few, nframes=40)
            merged, _ = merge_previous_stacks(ref, 40, [p])
        for y, x in both:
            self.assertTrue((few[y, x] == self.CEILING).all())
            np.testing.assert_allclose(merged[y, x], self.CEILING, rtol=0.03)

    def test_a_large_plateau_counts_below_the_nights_brightest_star(self):
        """The plateau of one of the seven nights sat at 95% of its top, with red 2% lower: it was
        not seen, and the night with the lowest ceiling decided the whole core."""
        from src.merge import _near_clipped
        img = self._night(self._truth(bright=0), 2.5, 1)
        flat = img.min(axis=2) >= self.CEILING
        img[flat] *= np.array([0.98, 1.0, 1.0], np.float32)
        img[20:23, 20:23] = 1.06 * self.CEILING
        near, white, sure = _near_clipped(img)
        self.assertTrue(sure)
        self.assertGreater(int(flat.sum()), 5000)
        self.assertEqual(float(near[flat].min()), 1.0)
        self.assertEqual(float(white[flat].min()), 1.0)

    def test_an_unclipped_coloured_core_is_not_taken_for_a_clipped_one(self):
        from src.merge import _near_clipped
        near, white, sure = _near_clipped(self._night(self._truth(bright=0), 1.0, 0))
        self.assertFalse(sure)
        self.assertEqual(float(near.max()), 0.0)
        self.assertEqual(float(white.max()), 0.0)

    def test_same_settings_average_their_clipped_cores(self):
        _, nights, merged, _ = self._merge([1.0, 1.0])
        cores = [(round(y), round(x)) for y, x, amp in self.stars if amp > 1e5]
        for y, x in cores:
            np.testing.assert_allclose(merged[y, x], self.CEILING, rtol=0.02)


def _galaxy_night(gains, gradient=0.0, sky=1000.0, noise=6.0, seed=0, H=512, W=640):
    """A small galaxy and stars, each channel divided by ``gains``, under a graded sky."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = _star_field(H=H, W=W, seed=seed, noise=0.0)[:, :, 0].astype(np.float64) - 1000.0
    img += 4000.0 * np.exp(-((yy - 250) ** 2 + (xx - 300) ** 2) / (2 * 11.0 ** 2))
    rgb = img[..., None] / np.asarray(gains) + sky + (gradient * (xx / W - 0.5))[..., None]
    return (rgb + np.random.default_rng(seed).normal(0, noise, rgb.shape)).astype(np.float32)


def test_flux_scale_of_a_much_shorter_night_is_kept_in_every_channel():
    """A 10 s Sculptor night against a 30 s one measured 6.0 / 4.1 / 6.3; bounds of 0.2-5 set
    its red and blue back to 1, so they weighed 36 times too much: a green galaxy."""
    from src.merge import _match_flux_scale
    ref, img = _galaxy_night((1, 1, 1), seed=1), _galaxy_night((6.0, 4.0, 6.3), noise=1.0, seed=2)
    gains, offsets, _ = _match_flux_scale(ref, img, np.ones(ref.shape[:2], bool))
    np.testing.assert_allclose(gains, (6.0, 4.0, 6.3), rtol=0.03)
    np.testing.assert_allclose(offsets, 1000.0 - gains * 1000.0, atol=20.0)


def test_flux_scale_is_measured_under_a_steep_sky_gradient():
    """The gradient passes for noise and hides the galaxy; the channels it hid got gain 1."""
    from src.merge import _match_flux_scale
    ref = _galaxy_night((1, 1, 1), seed=1)
    img = _galaxy_night((2.5, 2.0, 2.6), gradient=3000.0, sky=6000.0, noise=2.0, seed=2)
    gains, _, n = _match_flux_scale(ref, img, np.ones(ref.shape[:2], bool))
    np.testing.assert_allclose(gains, (2.5, 2.0, 2.6), rtol=0.05)
    assert n >= 500


def test_a_channel_without_sources_takes_the_other_channels_gain():
    from src.merge import _match_flux_scale
    ref, img = _galaxy_night((1, 1, 1), seed=1), _galaxy_night((3.0, 3.0, 3.0), noise=2.0, seed=2)
    img[:, :, 2] = 1000.0 + np.random.default_rng(3).normal(0, 2.0, img.shape[:2])
    gains, _, _ = _match_flux_scale(ref, img, np.ones(ref.shape[:2], bool))
    np.testing.assert_allclose(gains, 3.0, rtol=0.03)


def test_coverage_crop_drops_the_partly_covered_rim():
    from src.merge import coverage_crop, crop_to_coverage, shift_crpix
    cov = np.ones((200, 300), np.float32)
    cov[:30] = 0.4                      # a strip only the reference covers
    cov[150:, 260:] = 0.3               # a corner wedge
    t, b, left, r = coverage_crop(cov, 0.5)
    assert t >= 30 and (b <= 150 or r <= 260)
    assert (cov[t:b, left:r] >= 0.5).all()
    img = np.zeros((200, 300, 3), np.float32)
    out, cut = crop_to_coverage(img, {'coverage': cov})
    assert out.shape[:2] == (b - t, r - left) and cut == (t, left)
    assert crop_to_coverage(img, {'coverage': np.ones((200, 300))}) == (img, None)
    assert crop_to_coverage(img, None)[1] is None
    cards = {'CRPIX1': (1500.0, ''), 'CRPIX2': (1000.0, '')}
    shift_crpix(cards, 30, 8)
    assert cards['CRPIX1'][0] == 1492.0 and cards['CRPIX2'][0] == 970.0


def test_coverage_crop_keeps_the_largest_rectangle_of_turned_nights():
    """Three nights turned 0, 12 and 16 deg, the first with 45% of the weight: its corners fall
    below half. Growing from the centre side by side kept 48% of the frame."""
    from src.merge import coverage_crop
    H, W = 1000, 1504
    yy, xx = np.mgrid[:H, :W].astype(float)
    cov = np.zeros((H, W))
    for weight, deg in ((111, 0.0), (73, 11.55), (63, 15.7)):
        a = np.radians(deg)
        y, x = yy - H / 2, xx - W / 2
        cov += weight * ((abs(np.cos(a) * x + np.sin(a) * y) < W / 2)
                         & (abs(np.cos(a) * y - np.sin(a) * x) < H / 2))
    cov /= cov.max()
    t, b, left, r = coverage_crop(cov, 0.5)
    assert (b - t) * (r - left) > 0.63 * H * W
    assert (cov[t:b:8, left:r:8] >= 0.5).all()
