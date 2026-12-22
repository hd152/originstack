"""Tests for --share-card (src/share_card.py)."""
from __future__ import annotations

import argparse
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from src import share_card
from src.cli import parse_args


class TestShareCard(unittest.TestCase):
    def test_format_exposure(self):
        self.assertEqual(share_card.format_exposure(45), '45 s')
        self.assertEqual(share_card.format_exposure(41 * 60), '41 min')
        self.assertEqual(share_card.format_exposure(2 * 3600 + 5 * 60), '2 h 05 min')
        self.assertIsNone(share_card.format_exposure(None))
        self.assertIsNone(share_card.format_exposure(0))
        self.assertIsNone(share_card.format_exposure('n/a'))

    def test_lines_from_header(self):
        hdr = {'OBJECT': 'M 51', 'DATE-OBS': '2026-05-03T22:10:00', 'TOTEXP': 410.0,
               'NFRAMES': 41, 'TELESCOP': 'Celestron Origin'}
        title, details = share_card.lines_from_header(hdr)
        self.assertEqual(title, 'M 51')
        self.assertEqual(details, ['2026-05-03', '7 min (41 frames)', 'Celestron Origin',
                                   share_card.CREDIT])
        # nothing known: only the credit, and the run's inferred name as the title
        args = argparse.Namespace(_inferred_target='Whirlpool Galaxy')
        title, details = share_card.lines_from_header({'DATE-OBS': '0-00-00T00:00:00'}, args)
        self.assertEqual(title, 'Whirlpool Galaxy')
        self.assertEqual(details, [share_card.CREDIT])
        self.assertEqual(share_card.lines_from_header(None), (None, [share_card.CREDIT]))

    def test_caption_strip_below_unchanged_picture(self):
        rng = np.random.default_rng(1)
        pic = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
        out = share_card.add_caption(Image.fromarray(pic), 'A very long target name ' * 6,
                                     ['2026-05-03', share_card.CREDIT])
        self.assertEqual(out.size[0], 400)
        self.assertGreater(out.size[1], 300)
        arr = np.asarray(out)
        self.assertTrue(np.array_equal(arr[:300], pic))
        strip = arr[300:]
        self.assertGreater(int(strip.max()), 120)          # text was drawn
        no_title = share_card.add_caption(Image.fromarray(pic), None, [share_card.CREDIT])
        self.assertEqual(no_title.size, out.size)

    def test_write_beside_the_preview_from_the_fits_header(self):
        from src import fits_file as fits
        from src.utils import write_fits
        with tempfile.TemporaryDirectory() as d:
            stem = os.path.join(d, 'stack')
            Image.fromarray(np.full((120, 160, 3), 40, np.uint8)).save(stem + '.jpg')
            hdr = fits.Header()
            hdr['OBJECT'] = 'NGC 7000'
            hdr['TOTEXP'] = 3600.0
            write_fits(fits.PrimaryHDU(np.zeros((3, 8, 8), np.float32), header=hdr),
                       stem + '.fits')
            path = share_card.share_card_for_stack(stem + '.jpg', argparse.Namespace())
            self.assertEqual(path, stem + '_share.jpg')
            with Image.open(path) as im:
                self.assertEqual(im.size[0], 160)
                self.assertGreater(im.size[1], 120)
            # the plain preview is untouched
            with Image.open(stem + '.jpg') as im:
                self.assertEqual(im.size, (160, 120))
            self.assertIsNone(share_card.write_share_card(os.path.join(d, 'none.jpg'), 'x', []))

    def test_flag_off_by_default(self):
        self.assertFalse(parse_args(['-d', '.', '-o', 'x.fits']).share_card)
        self.assertTrue(parse_args(['-d', '.', '-o', 'x.fits', '--share-card']).share_card)

    def test_save_final_preview_writes_it(self):
        from src import pipeline
        with tempfile.TemporaryDirectory() as d:
            args = parse_args(['-d', d, '-o', os.path.join(d, 'out.fits'), '--share-card'])
            rgb = np.random.default_rng(0).normal(1000, 30, (64, 80, 3)).astype(np.float32)
            pipeline.save_final_preview(rgb, os.path.join(d, 'out.jpg'), args)
            self.assertTrue(os.path.isfile(os.path.join(d, 'out_share.jpg')))
