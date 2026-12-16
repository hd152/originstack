"""Tests for the uncompressed AVI reader (src/io_avi.py)."""
from __future__ import annotations

import os
import struct
import tempfile
import unittest

import numpy as np

from src.io_avi import AviError, open_avi, write_avi


class TestOpenAvi(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rng = np.random.default_rng(0)

    def tearDown(self):
        self.tmp.cleanup()

    def _path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_mono8_round_trip_and_slicing(self):
        frames = [self.rng.integers(0, 256, (21, 30), dtype=np.uint8) for _ in range(5)]
        p = self._path('m8.avi')
        write_avi(p, frames, 30, 21, 'mono8')
        got, info, pattern = open_avi(p)
        self.assertIsNone(pattern)
        self.assertEqual(got.shape, (5, 21, 30))
        self.assertEqual(info['FrameCount'], 5)
        for i in range(5):
            np.testing.assert_array_equal(got[i], frames[i])
        np.testing.assert_array_equal(got[3, 2:9, 4:17], frames[3][2:9, 4:17])
        np.testing.assert_array_equal(got[-1], frames[-1])
        with self.assertRaises(IndexError):
            got[5]

    def test_rgb24_bottom_up_padded_rows(self):
        # width 13: 39 bytes per row, padded to 40 in the file
        frames = [self.rng.integers(0, 256, (9, 13, 3), dtype=np.uint8) for _ in range(3)]
        p = self._path('c.avi')
        write_avi(p, frames, 13, 9, 'rgb24')
        got, info, pattern = open_avi(p)
        self.assertEqual(pattern, 'RGB')
        self.assertTrue(info['Colour'])
        self.assertEqual(got.shape, (3, 9, 13, 3))
        for i in range(3):
            np.testing.assert_array_equal(got[i], frames[i])

    def test_mono16(self):
        frames = [self.rng.integers(0, 65536, (8, 10), dtype=np.uint16) for _ in range(2)]
        p = self._path('m16.avi')
        write_avi(p, frames, 10, 8, 'mono16')
        got, info, _ = open_avi(p)
        self.assertEqual(got.dtype, np.dtype('<u2'))
        self.assertEqual(info['PixelDepthPerPlane'], 16)
        np.testing.assert_array_equal(got[1], frames[1])

    def test_truncated_file_keeps_complete_frames(self):
        frames = [np.full((10, 10), i, np.uint8) for i in range(4)]
        p = self._path('t.avi')
        write_avi(p, frames, 10, 10, 'mono8')
        size = os.path.getsize(p)
        with open(p, 'r+b') as fh:
            fh.truncate(size - 150)
        got, _, _ = open_avi(p)
        self.assertEqual(got.shape[0], 2)
        np.testing.assert_array_equal(got[1], frames[1])

    def test_compressed_is_refused(self):
        p = self._path('mjpg.avi')
        write_avi(p, [np.zeros((8, 8), np.uint8)], 8, 8, 'mono8')
        data = bytearray(open(p, 'rb').read())
        i = data.index(b'strf') + 8
        data[i + 16:i + 20] = b'MJPG'
        data[i + 14:i + 16] = struct.pack('<H', 24)
        open(p, 'wb').write(bytes(data))
        with self.assertRaisesRegex(AviError, 'compressed .MJPG'):
            open_avi(p)

    def test_not_an_avi(self):
        p = self._path('x.avi')
        open(p, 'wb').write(b'RIFF\x04\x00\x00\x00WAVE')
        with self.assertRaisesRegex(AviError, 'not an AVI'):
            open_avi(p)


if __name__ == '__main__':
    unittest.main()
