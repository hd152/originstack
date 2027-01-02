"""Tests for --share-card (src/share_card.py)."""
from __future__ import annotations

import argparse
import os
import tempfile
import unittest
from unittest import mock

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

    def test_details_from_header(self):
        hdr = {'OBJECT': 'M 51', 'DATE-OBS': '2026-05-03T22:10:00', 'TOTEXP': 410.0,
               'NFRAMES': 41, 'TELESCOP': 'Celestron Origin'}
        title, fields = share_card.details_from_header(hdr)
        self.assertEqual(title, 'M 51')
        self.assertEqual([text for _label, text in fields],
                         ['2026-05-03', '7 min (41 frames)', 'Celestron Origin'])
        # nothing known: no details, and the run's inferred name as the title
        args = argparse.Namespace(_inferred_target='Whirlpool Galaxy')
        title, fields = share_card.details_from_header({'DATE-OBS': '0-00-00T00:00:00'}, args)
        self.assertEqual(title, 'Whirlpool Galaxy')
        self.assertEqual(list(fields), [])
        title, fields = share_card.details_from_header(None)
        self.assertEqual((title, list(fields)), (None, []))

    def test_serial_number_is_not_on_the_card(self):
        _title, fields = share_card.details_from_header({'TELESCOP': 'S50_0ec34802'})
        self.assertEqual([t for _l, t in fields], ['S50'])

    def test_details_of_an_origin_stack(self):
        hdr = {'OBJECT': 'Messier 101', 'DATE-OBS': '2026-04-27T20:50:55',
               'DATEFRST': '2026-04-27T20:50:55', 'DATELAST': '2026-04-28T01:04:27',
               'TOTEXP': 680.0, 'NFRAMES': 34, 'EXPTIME': 20.0, 'TELESCOP': 'RASA6',
               'FOCALLEN': 335.0, 'ISO': 200, 'FILTER': 'Clear',
               'SITELAT': 12.345, 'SITELONG': -67.891}
        title, fields = share_card.details_from_header(hdr)
        self.assertEqual([t for _l, t in fields],
                         ['2026-04-27', '34 x 20 s (11 min)', 'Celestron Origin', '335 mm',
                          'ISO 200', 'Clear filter'])
        post = share_card.post_text(title, fields, 'Jane, Bortle 5')
        self.assertTrue(post.startswith('Messier 101\nDate: 2026-04-27\n'))
        self.assertIn('\nJane, Bortle 5\n', post)
        # where the user lives is never printed
        self.assertNotIn('12.3', post)
        self.assertNotIn('67.8', post)

    def test_pillows_own_font_has_the_strips_characters(self):
        font = share_card.ImageFont.load_default(size=20)
        self.assertFalse(share_card._lacks(font, '34 x 20 s (11 min) \u00b7 ' + share_card.CREDIT))
        self.assertTrue(share_card._lacks(font, '\u661f'))

    def test_merged_sessions(self):
        hdr = {'DATEFRST': '2026-04-20T20:00:00', 'DATELAST': '2026-04-27T21:00:00',
               'TOTEXP': 900.0, 'NFRAMES': 40, 'EXPTIME': 20.0}
        _title, fields = share_card.details_from_header(hdr)
        self.assertEqual([t for _l, t in fields],
                         ['2026-04-20 to 2026-04-27', '15 min (40 frames)'])

    def test_own_line_and_wrapping_make_the_strip_taller(self):
        pic = Image.new('RGB', (300, 300))
        details = ['a detail of the shot'] * 6
        plain = share_card.add_caption(pic, 'M 51', ['short'])
        wrapped = share_card.add_caption(pic, 'M 51', details)
        own = share_card.add_caption(pic, 'M 51', details, 'my name')
        self.assertLess(plain.height, wrapped.height)
        self.assertLess(wrapped.height, own.height)

    def test_from_stack_uses_the_input_header(self):
        with tempfile.TemporaryDirectory() as d:      # no FITS beside the preview
            args = argparse.Namespace(_stack_header={'OBJECT': 'M 13'})
            self.assertEqual(share_card.details_for_stack(os.path.join(d, 'o.jpg'), args),
                             ('M 13', []))

    def test_switched_on_after_the_run_and_follows_a_restretch(self):
        from src import pipeline
        from src.ui_events import UIEvents
        ui = UIEvents()              # not the shared one: other tests read its run state
        ui.attach()
        with mock.patch('src.ui_events.get_ui_events', return_value=ui):
            with tempfile.TemporaryDirectory() as d:
                args = parse_args(['-d', d, '-o', os.path.join(d, 'out.fits')])
                args._stack_header = {'OBJECT': 'M 13'}
                rgb = np.random.default_rng(0).normal(1000, 30, (64, 80, 3)).astype(np.float32)
                rgb[20:40, 20:40] += 3000
                pipeline.save_final_preview(rgb, os.path.join(d, 'out.jpg'), args)
                card = os.path.join(d, 'out_share.jpg')
                self.assertFalse(os.path.exists(card))
                self.assertEqual(ui.share_state()['title'], 'M 13')
                ui.restretch('ghs', 'preserve')
                self.assertFalse(os.path.exists(card))         # off: a re-stretch writes none
                self.assertEqual(os.path.normcase(ui.set_share(True, 'me')),
                                 os.path.normcase(os.path.abspath(card)))
                self.assertIsNotNone(ui.named_jpeg('share'))
                with open(card, 'rb') as f:
                    before = f.read()
                ui.restretch('linear', 'channel')
                with open(card, 'rb') as f:
                    self.assertNotEqual(before, f.read())
                self.assertEqual(ui.snapshot()['latest_slug'], 'final')
                self.assertIsNone(ui.set_share(False))
                self.assertIsNone(ui.named_jpeg('share'))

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
