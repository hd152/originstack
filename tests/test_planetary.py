"""Tests for the opt-in planetary lucky-imaging stacker (src/planetary.py)."""
from __future__ import annotations

import argparse
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

from src import planetary
from src.io_ser import open_ser

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'simulate_planetary_ser', ROOT / 'tools' / 'simulate_planetary_ser.py')
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)


def _write_sim(path, n=40, size=160, radius=40, seed=3, distortion=1.0, depth=8):
    truth, frames = sim.simulate(n_frames=n, size=size, radius=radius, seed=seed,
                                 depth=depth, distortion=distortion)
    sim.write_ser(path, frames, size, size, depth=depth)
    return truth


class TestOpenSer(unittest.TestCase):
    def test_bayer_8bit_and_16bit(self):
        with tempfile.TemporaryDirectory() as d:
            for depth, dtype in ((8, np.uint8), (16, np.uint16)):
                p = os.path.join(d, f's{depth}.ser')
                _write_sim(p, n=3, size=64, radius=16, depth=depth)
                frames, _info, pattern = open_ser(p)
                self.assertEqual(frames.shape, (3, 64, 64))
                self.assertEqual(frames.dtype, np.dtype(dtype))
                self.assertEqual(pattern, 'RGGB')
                del frames  # Windows cannot delete a file a memmap still holds open

    def test_truncated_file_uses_whole_frames_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 't.ser')
            _write_sim(p, n=4, size=64, radius=16)
            with open(p, 'r+b') as fh:
                fh.truncate(178 + 64 * 64 * 2 + 100)
            frames, _info, _pattern = open_ser(p)
            self.assertEqual(frames.shape[0], 2)
            del frames  # Windows cannot delete a file a memmap still holds open


class TestPieces(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.img = ndimage.gaussian_filter(rng.normal(size=(96, 96)), 2).astype(np.float32)

    def test_estimate_shift_subpixel(self):
        win = planetary._hann(96)
        lp = planetary._lowpass((96, 96))
        for true in ((1.3, -2.6), (-0.4, 0.7)):
            moved = ndimage.shift(self.img, true, order=3, mode='wrap')
            s = planetary.refine_shift(self.img, moved, win, lp)
            # the returned shift brings ``moved`` back onto the reference
            np.testing.assert_allclose(s, [-true[0], -true[1]], atol=0.1)

    def test_batched_measurement_matches_one_at_a_time(self):
        # the multipoint pass measures every AP of a frame in one batch
        rng = np.random.default_rng(11)
        base = ndimage.gaussian_filter(rng.random((160, 160)).astype(np.float32), 3) * 1000
        refs, imgs, want_s, want_q = [], [], [], []
        win, lp = planetary._hann(48), planetary._lowpass((48, 48))
        for k in range(6):
            img = ndimage.shift(base, rng.uniform(-3, 3, 2), order=3, mode='nearest')
            img = img + rng.normal(0, 0.5, img.shape).astype(np.float32)
            y, x = 20 + 15 * k, 30 + 10 * k
            refs.append(base[y:y + 48, x:x + 48])
            imgs.append(img[y:y + 48, x:x + 48])
            want_s.append(planetary.refine_shift(refs[-1], imgs[-1], win, lp))
            want_q.append(planetary.sharpness(imgs[-1]))
        got_s = planetary.refine_shift_batch(np.stack(refs), np.stack(imgs), win, lp)
        np.testing.assert_allclose(got_s, np.array(want_s), atol=1e-4)
        np.testing.assert_allclose(planetary.sharpness_batch(np.stack(imgs)), want_q, rtol=1e-5)

    def test_shift_field_matches_map_coordinates(self):
        centers = np.array([[40, 40], [40, 64], [64, 40], [88, 88]])
        for roi in (120, (120, 168)):
            sf = planetary._ShiftField(centers, 48, roi)
            rh, rw = planetary._roi_shape(roi)
            g = np.random.default_rng(5).random((sf.ngy, sf.ngx)).astype(np.float32)
            piy = (np.arange(rh, dtype=np.float32) - 24) / 24
            pix = (np.arange(rw, dtype=np.float32) - 24) / 24
            py, px = np.meshgrid(piy, pix, indexing='ij')
            want = ndimage.map_coordinates(g, [py, px], order=1, mode='nearest')
            np.testing.assert_allclose(sf._to_pixels(g), want, rtol=0, atol=1e-6)

    def test_warp_numpy_mirror_reproduces_shift(self):
        # a whole-pixel offset resamples exactly; a half-pixel one lands between the samples
        img = np.random.default_rng(6).random((30, 34, 3)).astype(np.float32)
        yy, xx = np.mgrid[0:20, 0:22].astype(np.float32)
        out = planetary._warp_coords_lanczos3_numpy(img, yy + 3, xx + 5)
        np.testing.assert_allclose(out, img[3:23, 5:27], rtol=0, atol=1e-6)
        out = planetary.warp_coords_lanczos3(img, yy + 3, xx + 5)
        np.testing.assert_allclose(out, img[3:23, 5:27], rtol=0, atol=1e-5)

    def test_find_planet_and_none_on_empty_sky(self):
        yy, xx = np.mgrid[:120, :120]
        disk = ((yy - 50) ** 2 + (xx - 70) ** 2 <= 20 ** 2).astype(np.float32) * 100
        rng = np.random.default_rng(1)
        p = planetary.find_planet(disk + rng.normal(5, 1, disk.shape))
        self.assertIsNotNone(p)
        cy, cx, h, w = p
        self.assertAlmostEqual(cy, 50, delta=1.5)
        self.assertAlmostEqual(cx, 70, delta=1.5)
        self.assertTrue(35 <= h <= 45 and 35 <= w <= 45)
        self.assertIsNone(planetary.find_planet(rng.normal(5, 1, (120, 120))))

    def test_find_planet_when_the_disk_covers_half_the_frame(self):
        yy, xx = np.mgrid[:240, :240]
        rng = np.random.default_rng(1)
        for radius in (50, 80, 90, 95, 100, 107):
            disk = 200 / (1 + np.exp((np.hypot(yy - 118, xx - 121) - radius) / 3)) + 10
            found = planetary.find_planet((disk + rng.normal(0, 3, disk.shape)).astype(np.float32))
            self.assertIsNotNone(found, radius)
            self.assertAlmostEqual(found[0], 118, delta=1)
            self.assertAlmostEqual(found[1], 121, delta=1)
        # neither noise, nor a gradient, nor a bright field cut by the frame's edge is one
        self.assertIsNone(planetary.find_planet(rng.normal(100, 5, (240, 240)).astype(np.float32)))
        self.assertIsNone(planetary.find_planet((yy * 0.8 + rng.normal(0, 3, yy.shape)).astype(np.float32)))
        half = np.where(yy > 120, 200.0, 10.0) + rng.normal(0, 3, yy.shape)
        self.assertIsNone(planetary.find_planet(half.astype(np.float32)))

    def test_aps_stay_on_the_disk(self):
        yy, xx = np.mgrid[:160, :160]
        r2 = (yy - 80) ** 2 + (xx - 80) ** 2
        ref = np.where(r2 <= 50 ** 2, 100.0, 3.0).astype(np.float32)
        centers = planetary.place_aps(ref, 24)
        self.assertGreater(len(centers), 5)
        d = np.hypot(centers[:, 0] - 80, centers[:, 1] - 80)
        self.assertTrue(np.all(d < 50 + 12))   # every box mostly on the disk

    def test_auto_ap_size(self):
        self.assertEqual(planetary.auto_ap_size(40), 24)
        self.assertEqual(planetary.auto_ap_size(168), 42)
        self.assertEqual(planetary.auto_ap_size(2000), 112)


class TestBadPixels(unittest.TestCase):
    """Weak and hot sensor pixels are found from a drifting target and filled in."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        scene = ndimage.gaussian_filter(sim.truth_surface(200, 240, seed=2), (1, 1, 0))
        scene *= 180.0 / scene.max()
        cls.gain = np.ones((160, 200), np.float32)
        where = rng.choice(160 * 200, 120, replace=False)
        cls.gain.ravel()[where] = np.where(rng.random(120) < 0.8, 0.75, 1.3)
        cls.planted = cls.gain != 1
        cls.places, cls.clean, cls.frames = {}, {}, {}
        for pattern in (None, 'RGGB'):
            frames, clean, places = [], [], {}
            for i in range(60):
                dy, dx = 2 * int(rng.integers(0, 6)), 2 * int(rng.integers(0, 10))
                part = scene[20 - dy:180 - dy, 20 - dx:220 - dx]
                sky = sim.mosaic_of(part, pattern) if pattern else part.mean(axis=2)
                clean.append(sky)
                frames.append(np.clip(np.round(sky * cls.gain + rng.normal(0, 3, sky.shape)), 0, 255))
                places[i] = (dy, dx)
            cls.frames[pattern] = np.array(frames, np.uint8)
            cls.clean[pattern], cls.places[pattern] = clean, places

    def test_finds_the_planted_ones_and_few_others(self):
        for pattern in (None, 'RGGB'):
            with self.subTest(pattern=pattern):
                rows, cols = planetary.find_bad_pixels(self.frames[pattern], self.places[pattern], pattern)
                hit = np.zeros(self.gain.shape, bool)
                hit[rows, cols] = True
                lit = np.mean(self.clean[pattern], axis=0) > 60       # a gain error does not show in the dark
                self.assertGreater((hit & self.planted & lit).sum(), 0.8 * (self.planted & lit).sum())
                self.assertLess((hit & ~self.planted).sum(), 10)

    def test_nothing_without_drift_or_in_colour_video(self):
        still = {i: (0.0, 0.0) for i in range(60)}
        self.assertEqual(len(planetary.find_bad_pixels(self.frames[None], still, None)[0]), 0)
        rgb = np.repeat(self.frames[None][..., None], 3, axis=3)
        self.assertEqual(len(planetary.find_bad_pixels(rgb, self.places[None], 'RGB')[0]), 0)

    def test_repair_brings_back_the_picture_and_leaves_good_pixels(self):
        for pattern, step in ((None, 1), ('RGGB', 2)):
            with self.subTest(pattern=pattern):
                clean = self.clean[pattern][0]
                broken = (clean * self.gain).astype(np.float32)
                fixed = planetary.repair_pixels(broken, self.planted, step)
                good = ~self.planted
                np.testing.assert_array_equal(fixed[good], broken[good])
                before = np.abs(broken - clean)[self.planted].mean()
                self.assertLess(np.abs(fixed - clean)[self.planted].mean(), 0.35 * before)

    def test_bad_neighbours_are_not_used(self):
        a = np.full((9, 9), 100.0, np.float32)
        bad = np.zeros((9, 9), bool)
        for y, x in ((4, 4), (4, 5), (0, 0)):
            a[y, x], bad[y, x] = 0.0, True
        out = planetary.repair_pixels(a, bad, 1)
        self.assertEqual((out[4, 4], out[4, 5]), (100.0, 100.0))
        self.assertEqual(out[0, 0], 0.0)                 # a corner has no pair of neighbours


class TestStackSer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ser = os.path.join(cls.tmp.name, 'sim.ser')
        cls.truth = _write_sim(cls.ser, n=48, size=160, radius=40)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _residual(self, stack):
        """RMS difference from the truth after a per-channel gain and offset fit,
        over the planet's bounding box."""
        h = stack.shape[0]
        t = self.truth
        best = np.inf
        # the stack is an ROI around the planet: find where it sits in the truth
        lum_s = stack.mean(axis=2)
        lum_t = t.mean(axis=2)
        for oy in range(0, t.shape[0] - h + 1, 2):
            for ox in range(0, t.shape[1] - h + 1, 2):
                tt = lum_t[oy:oy + h, ox:ox + h]
                a = np.polyfit(tt.ravel(), lum_s.ravel(), 1)
                r = float(np.sqrt(np.mean((np.polyval(a, tt) - lum_s) ** 2)))
                best = min(best, r)
        return best

    def test_both_modes_run_and_multipoint_is_not_worse(self):
        fr = planetary.stack_ser(self.ser, mode='frame', workers=1)
        mp = planetary.stack_ser(self.ser, mode='multipoint', workers=1)
        self.assertEqual(fr.mode, 'frame')
        self.assertEqual(mp.mode, 'multipoint')
        self.assertEqual(fr.n_frames, 48)
        self.assertGreater(len(mp.ap_centers), 4)
        self.assertEqual(fr.stack.shape, mp.stack.shape)
        self.assertEqual(fr.stack.shape[2], 3)
        self.assertTrue(np.all(np.isfinite(mp.stack)))
        r_fr, r_mp = self._residual(fr.stack), self._residual(mp.stack)
        self.assertLessEqual(r_mp, r_fr * 1.02)

    def test_process_pool_matches_single_process(self):
        a = planetary.stack_ser(self.ser, mode='multipoint', workers=1)
        b = planetary.stack_ser(self.ser, mode='multipoint', workers=2)
        np.testing.assert_array_equal(a.stack, b.stack)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            planetary.stack_ser(self.ser, mode='lucky')
        with self.assertRaises(ValueError):
            planetary.stack_ser(self.ser, keep=0)

    def test_no_planet_is_a_clear_error(self):
        p = os.path.join(self.tmp.name, 'sky.ser')
        rng = np.random.default_rng(2)
        sim.write_ser(p, (rng.integers(0, 10, (64, 64), dtype=np.uint8) for _ in range(5)),
                      64, 64)
        with self.assertRaisesRegex(ValueError, 'No planet found'):
            planetary.stack_ser(p, workers=1)


class TestAviInput(unittest.TestCase):
    """Uncompressed AVI goes through the same stacker as SER."""

    def test_mono_and_colour_avi(self):
        from src.debayer import debayer
        from src.io_avi import write_avi
        _truth, frames = sim.simulate(n_frames=24, size=128, radius=30, seed=5)
        mosaics = list(frames)
        with tempfile.TemporaryDirectory() as d:
            mono = os.path.join(d, 'mono.avi')
            write_avi(mono, mosaics, 128, 128, 'mono8')
            colour = os.path.join(d, 'colour.avi')
            rgb = [np.clip(debayer(m.astype(np.float32), 'RGGB', 'bilinear'), 0, 255)
                   .astype(np.uint8) for m in mosaics]
            write_avi(colour, rgb, 128, 128, 'rgb24')
            for path in (mono, colour):
                r = planetary.stack_ser(path, mode='multipoint', workers=1)
                self.assertEqual(r.n_frames, 24)
                self.assertEqual(r.stack.shape[2], 3)
                self.assertTrue(np.all(np.isfinite(r.stack)))
            self.assertEqual(planetary.video_files_in(d), [colour, mono])


class TestCli(unittest.TestCase):
    def test_flags_parse_with_off_default(self):
        from src.cli import build_parser
        p = build_parser()
        a = p.parse_args(['-d', 'x', '-o', 'y.fits'])
        self.assertEqual(a.planetary_align, 'off')
        self.assertEqual(a.planetary_keep, 0.25)
        self.assertEqual(a.planetary_ap_size, 0)
        a = p.parse_args(['-d', 'x', '-o', 'y.fits', '--planetary-align', 'multipoint',
                          '--planetary-keep', '0.1', '--planetary-ap-size', '40'])
        self.assertEqual((a.planetary_align, a.planetary_keep, a.planetary_ap_size),
                         ('multipoint', 0.1, 40))

    def test_run_writes_fits_and_preview(self):
        from astropy.io import fits
        with tempfile.TemporaryDirectory() as d:
            src_dir = os.path.join(d, 'video')
            os.makedirs(src_dir)
            _write_sim(os.path.join(src_dir, 'jup.ser'), n=30, size=128, radius=30)
            out = os.path.join(d, 'jup.fits')
            args = argparse.Namespace(planetary_align='multipoint', planetary_keep=0.3,
                                      planetary_ap_size=0, debayer_method='bilinear',
                                      parallel=1, export=None)
            written = planetary.run_planetary_directory(src_dir, out, args)
            self.assertEqual(written, [out])
            self.assertTrue(os.path.exists(os.path.join(d, 'jup.jpg')))
            with fits.open(out) as hdul:
                h = hdul[0].header
                self.assertEqual(hdul[0].data.shape[0], 3)
                self.assertTrue(h['RAWSTACK'])
                self.assertEqual(h['PLANALGN'], 'multipoint')
                self.assertEqual(h['VIDNFRM'], 30)

    def test_folder_without_ser_exits(self):
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(planetary_align='frame', planetary_keep=0.25,
                                      planetary_ap_size=0, debayer_method='rcd',
                                      parallel=1, export=None)
            with self.assertRaises(SystemExit):
                planetary.run_planetary_directory(d, os.path.join(d, 'o.fits'), args)


if __name__ == '__main__':
    unittest.main()


def _star_frames(n=6, size=128, seed=1):
    """A drifting field of small stars on a sky level: video that is not of a planet."""
    rng = np.random.default_rng(seed)
    ys, xs = rng.uniform(8, size - 8, 40), rng.uniform(8, size - 8, 40)
    flux = rng.uniform(20, 200, 40)
    yy, xx = np.mgrid[:size, :size]
    out = []
    for _ in range(n):
        dy, dx = rng.normal(0, 1.0, 2)
        img = np.full((size, size), 20.0)
        for y, x, f in zip(ys, xs, flux):
            img += f * np.exp(-((yy - y - dy) ** 2 + (xx - x - dx) ** 2) / (2 * 1.5 ** 2))
        out.append(np.clip(rng.poisson(img), 0, 255).astype(np.uint8))
    return out


class TestVideoOnlyFolder(unittest.TestCase):
    """A folder holding only video, with --planetary-align left off."""

    def test_looks_planetary(self):
        with tempfile.TemporaryDirectory() as d:
            planet = os.path.join(d, 'jup.ser')
            _write_sim(planet, n=12, size=128, radius=30)
            stars = os.path.join(d, 'field.ser')
            sim.write_ser(stars, _star_frames(), 128, 128, color_id=0)
            self.assertTrue(planetary.looks_planetary(planet))
            self.assertFalse(planetary.looks_planetary(stars))

    def test_routes(self):
        from src.cli import _route_root_video
        from src.io_avi import write_avi
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(_route_root_video(d))
            write_avi(os.path.join(d, 'field.avi'), _star_frames(), 128, 128, 'mono8')
            self.assertEqual(_route_root_video(d), 'video')
            sim.write_ser(os.path.join(d, 'field.ser'), _star_frames(), 128, 128, color_id=0)
            self.assertEqual(_route_root_video(d), 'lights')
        with tempfile.TemporaryDirectory() as d:
            _write_sim(os.path.join(d, 'jup.ser'), n=12, size=128, radius=30)
            self.assertEqual(_route_root_video(d), 'planetary')

    def test_planet_folder_runs_the_planetary_stacker(self):
        from src.cli import parse_args, process_directory
        with tempfile.TemporaryDirectory() as d:
            src_dir = os.path.join(d, 'video')
            os.makedirs(src_dir)
            _write_sim(os.path.join(src_dir, 'jup.ser'), n=30, size=128, radius=30)
            out = os.path.join(d, 'jup.fits')
            args = parse_args(['-d', src_dir, '-o', out])
            self.assertEqual(args.planetary_align, 'off')
            process_directory(src_dir, out, args)
            self.assertTrue(os.path.exists(out))
            self.assertEqual(args.planetary_align, 'multipoint')


def _render_spinning(size, radius, rot, pole_deg, cy, cx):
    """An orthographic planet with belts and spots, turned ``rot`` radians (features move
    toward +e, the right of the pole, as rot grows)."""
    import math
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    e, n = planetary.axes_from_pole_angle(pole_deg)
    dx, dy = xx - cx, yy - cy
    a = (dx * e[0] + dy * e[1]) / radius
    b = (dx * n[0] + dy * n[1]) / radius
    r2 = a * a + b * b
    c = np.sqrt(np.clip(1 - r2, 0, None))
    lat = np.arcsin(np.clip(b, -1, 1))
    lon = np.arctan2(a, c) - rot
    tex = 1.0 + 0.35 * np.cos(6 * lat)
    for lo, la, s in ((0.0, 0.3, 0.12), (0.5, -0.25, 0.09), (-0.6, 0.05, 0.1),
                      (1.2, 0.4, 0.1), (-1.3, -0.4, 0.12)):
        d = np.arccos(np.clip(np.sin(lat) * math.sin(la)
                              + np.cos(lat) * math.cos(la) * np.cos(lon - lo), -1, 1))
        tex += 0.8 * np.exp(-0.5 * (d / s) ** 2)
    return np.where(r2 < 1, 120 * tex * (0.4 + 0.6 * c), 0.0)


def _write_spinning_ser(path, n=120, size=160, radius=45, period_h=0.5, span=60.0,
                        pole=20.0, mirrored=False, timestamps=True, seed=0):
    import math
    import struct
    rng = np.random.default_rng(seed)
    omega = 2 * math.pi / (period_h * 3600)
    times = np.linspace(0, span, n)
    sign = -1.0 if mirrored else 1.0
    with open(path, 'wb') as fh:
        fh.write(b'\0' * 178)
        for t in times:
            img = _render_spinning(size, radius, sign * omega * (t - span / 2), pole,
                                   size / 2 + rng.normal(0, 2), size / 2 + rng.normal(0, 2))
            img = ndimage.gaussian_filter(img, rng.uniform(0.6, 1.6))
            img = img + rng.normal(0, 2, img.shape) + 10
            fh.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
        if timestamps:
            ticks = 638_000_000_000_000_000 + (times * 1e7).astype(np.int64)
            fh.write(ticks.astype('<i8').tobytes())
        fh.seek(0)
        fh.write(struct.pack('<14s7i40s40s40sqq', b'LUCAM-RECORDER', 0, 0, 1, size, size, 8,
                             n, b''.ljust(40), b''.ljust(40), b''.ljust(40), 0, 0))


class TestDerotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ser = os.path.join(cls.tmp.name, 'spin.ser')
        _write_spinning_ser(cls.ser)
        cls.plain = planetary.stack_ser(cls.ser, mode='frame', keep=0.5, workers=1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_timestamps_and_periods(self):
        t = planetary.ser_timestamps(self.ser)
        self.assertEqual(len(t), 120)
        self.assertAlmostEqual(t[-1], 60.0, places=3)
        self.assertAlmostEqual(planetary.rotation_period_hours('Jupiter'), 9.927944)
        self.assertEqual(planetary.rotation_period_hours('10.5'), 10.5)
        self.assertIsNone(planetary.rotation_period_hours('off'))
        with self.assertRaises(ValueError):
            planetary.rotation_period_hours('pluto')

    def test_derotation_shift_moves_centre_along_equator(self):
        import math
        e, n = planetary.axes_from_pole_angle(0.0)
        dy, dx, w = planetary.derotation_shift(np.array([50.0]), np.array([50.0]), 50.0,
                                               50.0, 40.0, e, n, 0.0, math.radians(5))
        self.assertAlmostEqual(float(dx[0]), 40 * math.sin(math.radians(5)), places=4)
        self.assertAlmostEqual(float(dy[0]), 0.0, places=5)
        # off the disk nothing moves
        dy, dx, w = planetary.derotation_shift(np.array([0.0]), np.array([0.0]), 50.0, 50.0,
                                               40.0, e, n, 0.0, 0.1)
        self.assertEqual((float(dy[0]), float(dx[0]), float(w[0])), (0.0, 0.0, 1.0))

    def test_derotation_sharpens_and_measures_the_axis(self):
        res = planetary.stack_ser(self.ser, mode='frame', keep=0.5, workers=1,
                                  derotate=0.5)
        self.assertIsNotNone(res.derotation, res.notes)
        pa = res.derotation['pole_angle_deg']
        self.assertLess(abs((pa - 20.0 + 180) % 360 - 180), 10.0)
        self.assertGreater(planetary.sharpness_report(res.stack),
                           1.05 * planetary.sharpness_report(self.plain.stack))

    def test_mirrored_video_gets_the_other_direction(self):
        p = os.path.join(self.tmp.name, 'mirrored.ser')
        _write_spinning_ser(p, mirrored=True, seed=1)
        plain = planetary.stack_ser(p, mode='frame', keep=0.5, workers=1)
        res = planetary.stack_ser(p, mode='frame', keep=0.5, workers=1, derotate=0.5,
                                  pole_angle=20.0)
        self.assertIsNotNone(res.derotation)
        self.assertEqual(res.notes, [])
        self.assertGreater(planetary.sharpness_report(res.stack),
                           1.05 * planetary.sharpness_report(plain.stack))

    def test_process_pool_matches_single_process(self):
        a = planetary.stack_ser(self.ser, mode='multipoint', keep=0.5, workers=1, derotate=0.5)
        b = planetary.stack_ser(self.ser, mode='multipoint', keep=0.5, workers=2, derotate=0.5)
        np.testing.assert_allclose(a.stack, b.stack, rtol=1e-5, atol=1e-3)

    def test_skipped_without_timestamps_or_when_too_short(self):
        p = os.path.join(self.tmp.name, 'nots.ser')
        _write_spinning_ser(p, n=50, timestamps=False, seed=2)
        res = planetary.stack_ser(p, mode='frame', keep=0.5, workers=1, derotate='jupiter')
        self.assertIsNone(res.derotation)
        self.assertTrue(any('timestamps' in s for s in res.notes))
        p2 = os.path.join(self.tmp.name, 'short.ser')
        _write_spinning_ser(p2, n=50, span=2.0, period_h=9.9, seed=3)
        res = planetary.stack_ser(p2, mode='frame', keep=0.5, workers=1, derotate='jupiter')
        self.assertIsNone(res.derotation)
        self.assertTrue(any('half a pixel' in s for s in res.notes))


def _surface_avi(path, pattern='GRBG', n=36, height=120, width=168, seed=4, **kw):
    """A drifting, frame-filling Moon-like surface as an unlabelled 8-bit mosaic AVI
    (the form a smart telescope's RAW video takes)."""
    from src.io_avi import write_avi
    truth, frames = sim.simulate_surface(n_frames=n, height=height, width=width, seed=seed,
                                         pattern=pattern, **kw)
    write_avi(path, list(frames), width, height, 'mono8')
    return truth


class TestUnlabelledColourAvi(unittest.TestCase):
    """An 8-bit AVI cannot say it holds a Bayer mosaic; the frames show it."""

    def test_detects_both_diagonals(self):
        with tempfile.TemporaryDirectory() as d:
            for pattern in ('GRBG', 'RGGB'):
                p = os.path.join(d, f'{pattern}.avi')
                _surface_avi(p, pattern=pattern, n=6)
                frames, _info, label = planetary.open_video(p)
                self.assertIsNone(label)
                found, note = planetary.detect_mosaic(frames)
                del frames
                self.assertEqual(found, pattern)
                self.assertIn('--video-bayer', note)

    def test_mono_camera_is_left_mono(self):
        from src.io_avi import write_avi
        truth = sim.truth_surface(120, 168, seed=2)
        rng = np.random.default_rng(0)
        grey = [np.clip(truth.mean(axis=2) * 200 + rng.normal(0, 2, truth.shape[:2]), 0, 255)
                .astype(np.uint8) for _ in range(6)]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'mono.avi')
            write_avi(p, grey, 168, 120, 'mono8')
            frames, _info, _label = planetary.open_video(p)
            self.assertEqual(planetary.detect_mosaic(frames), (None, None))
            del frames

    def test_choose_pattern_overrides(self):
        notes = []
        frames = np.zeros((2, 32, 32), np.uint8)
        self.assertEqual(planetary._choose_pattern(frames, None, 'GBRG', 'x.avi', notes), 'GBRG')
        self.assertIsNone(planetary._choose_pattern(frames, 'RGGB', 'none', 'x.ser', notes))
        rgb = np.zeros((2, 32, 32, 3), np.uint8)
        self.assertEqual(planetary._choose_pattern(rgb, 'RGB', 'RGGB', 'x.avi', notes), 'RGB')
        self.assertIn('ignored', notes[-1])
        # a SER keeps its own label: only AVI is checked
        self.assertEqual(planetary._choose_pattern(frames, 'RGGB', 'auto', 'x.ser', []), 'RGGB')
        with self.assertRaises(ValueError):
            planetary._choose_pattern(frames, None, 'XYZW', 'x.avi', [])


class TestSurface(unittest.TestCase):
    """The Moon or the Sun filling the frame: no disk on a dark sky to find."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, 'moon.avi')
        cls.truth = _surface_avi(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _error(self, stack):
        # luminance against the truth after a shift and a linear fit, central part
        t = self.truth.mean(axis=2)
        s = stack.mean(axis=2)
        h, w = min(t.shape[0], s.shape[0]) - 30, min(t.shape[1], s.shape[1]) - 30

        def centre(a):
            y, x = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
            return a[y:y + h, x:x + w]
        a, b = centre(t), centre(s)
        b = ndimage.shift(b, planetary.estimate_shift(a, b), order=1)[8:-8, 8:-8]
        a = a[8:-8, 8:-8]
        coef = np.polyfit(a.ravel(), b.ravel(), 1)
        return float((b - np.polyval(coef, a)).std() / b.std())

    def test_detection(self):
        self.assertTrue(planetary.looks_surface(self.path))
        self.assertFalse(planetary.looks_planetary(self.path))

    def test_stacks_the_whole_frame_in_colour(self):
        frame = planetary.stack_ser(self.path, mode='frame', workers=1)
        multi = planetary.stack_ser(self.path, mode='multipoint', workers=1)
        for r in (frame, multi):
            self.assertTrue(r.surface)
            self.assertEqual(r.pattern, 'GRBG')
            self.assertEqual(r.n_usable, 36)
            # nearly the whole 168 x 120 frame survives the coverage crop
            self.assertGreater(r.stack.shape[0], 100)
            self.assertGreater(r.stack.shape[1], 140)
            self.assertTrue(np.all(np.isfinite(r.stack)))
        self.assertEqual(multi.mode, 'multipoint')
        self.assertGreater(len(multi.ap_centers), 10)
        self.assertLessEqual(self._error(multi.stack), self._error(frame.stack) * 1.02)
        # colour: the simulated sensor sees green brightest, then blue, then red
        m = multi.stack[20:-20, 20:-20].reshape(-1, 3).mean(axis=0)
        self.assertGreater(m[1], m[2])
        self.assertGreater(m[2], m[0])

    def test_surface_off_and_derotation(self):
        r = planetary.stack_ser(self.path, mode='frame', workers=1, derotate='jupiter')
        self.assertTrue(any('derotation skipped' in n for n in r.notes))
        forced = planetary.stack_ser(self.path, mode='frame', workers=1, surface='on',
                                     bayer='none')
        self.assertTrue(forced.surface)
        self.assertIsNone(forced.pattern)
        with self.assertRaises(ValueError):
            planetary.stack_ser(self.path, workers=1, surface='maybe')

    def test_disk_video_is_not_a_surface(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'jup.ser')
            _write_sim(p, n=12, size=128, radius=30)
            self.assertFalse(planetary.looks_surface(p))
            r = planetary.stack_ser(p, mode='frame', workers=1)
            self.assertFalse(r.surface)

    def test_shift_field_rectangular(self):
        centers = np.array([[16, 16], [16, 48], [48, 80]])
        f = planetary._ShiftField(centers, 32, (64, 112))
        dy, dx = f.shifts(np.array([1.0, 1.0, 1.0], np.float32),
                          np.zeros(3, np.float32), np.ones(3, bool))
        self.assertEqual(dy.shape, (64, 112))
        self.assertEqual(f.weight(np.ones(3, bool), True).shape, (64, 112))

    def test_folder_of_surface_avi_routes_and_runs(self):
        from src.cli import _route_root_video
        self.assertEqual(_route_root_video(self.tmp.name), 'surface')
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'moon.fits')
            args = argparse.Namespace(planetary_align='multipoint', planetary_keep=0.3,
                                      planetary_ap_size=0, debayer_method='rcd', parallel=1,
                                      share_card=True)
            planetary.run_planetary_directory(self.tmp.name, out, args)
            from src import fits_file as fits
            hdr = fits.getheader(out)
            self.assertTrue(hdr['PLANSURF'])
            self.assertEqual(hdr['BAYERIN'], 'GRBG')
            self.assertTrue(os.path.isfile(os.path.join(d, 'moon.jpg')))
            self.assertTrue(os.path.isfile(os.path.join(d, 'moon_share.jpg')))
