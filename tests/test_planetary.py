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
