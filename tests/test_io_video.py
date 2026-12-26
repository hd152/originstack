"""Compressed video for the planetary stacker (src/io_video.py), on clips encoded here."""
from __future__ import annotations

import glob
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src import io_video, planetary

av = io_video._av
ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'simulate_planetary_ser', ROOT / 'tools' / 'simulate_planetary_ser.py')
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)


def write_video(path, frames, codec='libx264', pix='yuv420p', rotation=0, fps=30, matrix=5, crf='4'):
    """uint8 RGB frames, encoded. ``matrix``: 1 = BT.709, 5 = BT.601."""
    c = av.open(path, 'w')
    s = c.add_stream(codec, rate=fps, options={'crf': crf} if codec == 'libx264' else {})
    ctx = s.codec_context
    ctx.height, ctx.width = frames[0].shape[:2]
    ctx.pix_fmt = pix
    ctx.colorspace = matrix
    if rotation:
        s.set_display_rotation(rotation)
    for a in frames:
        f = av.VideoFrame.from_ndarray(np.ascontiguousarray(a), format='rgb24')
        if pix != 'rgb24':
            f = f.reformat(format=pix, dst_colorspace=matrix, dst_color_range=1)
        for k in s.encode(f):
            c.mux(k)
    for k in s.encode():
        c.mux(k)
    c.close()


def _blobs(n=12, h=120, w=160):
    yy, xx = np.mgrid[:h, :w]
    img = np.stack([200 * np.exp(-((yy - 45) ** 2 + (xx - 60) ** 2) / 800.0) * g + 20
                    for g in (1, .7, .4)], -1)
    return [np.roll(img, 2 * k, 1).astype(np.uint8) for k in range(n)]


def _planet_frames(n=60, size=192, radius=45):
    """Colour frames of the simulated planet through its atmosphere."""
    from src.debayer import debayer
    truth, gen = sim.simulate(n_frames=n, size=size, radius=radius, seed=3)
    out = [np.clip(debayer(f.astype(np.float32), 'RGGB', 'malvar'), 0, 255).astype(np.uint8)
           for f in gen]
    return truth, out


class TestWithoutTheDecoder(unittest.TestCase):
    def test_message_and_route_say_what_is_missing(self):
        from src.cli import _route_root_video
        with tempfile.TemporaryDirectory() as d, mock.patch.object(io_video, '_av', None):
            p = os.path.join(d, 'moon.mp4')
            Path(p).write_bytes(b'\0' * 100)
            self.assertEqual(planetary.video_files_in(d), [p])
            self.assertEqual(_route_root_video(d), 'no-decoder')
            with self.assertRaisesRegex(io_video.VideoError, 'pip install av'):
                planetary.stack_ser(p)

    def test_uncompressed_avi_needs_no_decoder(self):
        from src.io_avi import write_avi
        with tempfile.TemporaryDirectory() as d, mock.patch.object(io_video, '_av', None):
            p = os.path.join(d, 'a.avi')
            write_avi(p, [np.zeros((8, 8), np.uint8)] * 2, 8, 8, 'mono8')
            self.assertFalse(io_video.is_compressed(p))
            self.assertEqual(planetary.open_video(p)[0].shape, (2, 8, 8))


@unittest.skipIf(av is None, 'PyAV not installed')
class TestReader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        before = set(self._raws())
        # the first one added runs last: nothing may be left in the temp folder
        self.addCleanup(lambda: self.assertEqual(set(self._raws()) - before, set()))
        self.addCleanup(self.tmp.cleanup)

    @staticmethod
    def _raws():
        return glob.glob(os.path.join(glob.escape(tempfile.gettempdir()),
                                      f'originstack_video_{os.getpid()}_*'))

    def _path(self, name):
        return os.path.join(self.tmp.name, name)

    def _read(self, path):
        raw, notes = io_video.unpack(path)
        self.addCleanup(io_video.discard, raw)
        return io_video.RawVideo(raw), notes, raw

    def test_formats_come_back_as_they_went_in(self):
        frames = _blobs()
        for name, kw in {'h264.mp4': {}, 'ten_bit.mov': {'pix': 'yuv422p10le'},
                         'full_colour.mp4': {'pix': 'yuv444p'}, 'bt709.mp4': {'matrix': 1},
                         'lossless.mov': {'codec': 'qtrle', 'pix': 'rgb24'}}.items():
            with self.subTest(name):
                write_video(self._path(name), frames, **kw)
                r, _notes, raw = self._read(self._path(name))
                self.assertEqual(r.shape, (12, 120, 160, 3))
                for i in (0, 7):
                    diff = r[i] / 257 - frames[i]
                    self.assertLess(np.abs(diff).mean(), 0.8)
                    self.assertLess(np.abs(diff.mean(axis=(0, 1))).max(), 0.5)   # no colour cast
                del r
                io_video.discard(raw)

    def test_part_of_a_frame_and_the_phones_turn(self):
        frames = _blobs()
        for turn, k in ((0, 0), (90, 1), (180, 2), (-90, 3)):
            with self.subTest(turn):
                p = self._path(f'r{k}.mp4')
                write_video(p, frames, rotation=turn)
                r, _notes, raw = self._read(p)
                whole = r[3]
                # FFmpeg's angle: how far to turn the stored picture counter-clockwise to see it upright
                np.testing.assert_allclose(whole / 257, np.rot90(frames[3], k), atol=8)
                self.assertEqual(whole.shape, r.shape[1:])
                grey = r.brightness(3).astype(float)
                self.assertEqual(grey.shape, r.shape[1:3])
                self.assertGreater(np.corrcoef(grey.ravel(), whole.mean(axis=2).ravel())[0, 1], 0.99)
                for y0, y1, x0, x1 in ((31, 77, 45, 102), (0, 5, 0, 7), (100, 119, 60, 119)):
                    np.testing.assert_array_equal(r[3, y0:y1, x0:x1], whole[y0:y1, x0:x1])
                self.assertEqual(r[0, 50:90, 100:500].shape[1], r.shape[2] - 100)
                del r
                io_video.discard(raw)

    def test_times_and_probe(self):
        p = self._path('t.mp4')
        write_video(p, _blobs(25), fps=25)
        r, _notes, raw = self._read(p)
        t = planetary.ser_timestamps(raw)
        np.testing.assert_allclose(t, np.arange(25) / 25, atol=1e-3)
        del r
        self.assertEqual(io_video.probe(p).shape[1:], (120, 160, 3))
        self.assertGreaterEqual(len(io_video.probe(p)), 3)

    def test_cut_off_file(self):
        # Matroska can be read as far as it goes; an MP4 without its index cannot
        p = self._path('cut.mkv')
        write_video(p, _blobs(40))
        with open(p, 'r+b') as f:
            f.truncate(os.path.getsize(p) * 2 // 3)
        r, _notes, raw = self._read(p)
        self.assertTrue(3 < len(r) < 40)
        del r
        p = self._path('cut.mp4')
        write_video(p, _blobs(40))
        with open(p, 'r+b') as f:
            f.truncate(os.path.getsize(p) // 2)
        with self.assertRaises(io_video.VideoError):
            io_video.unpack(p)
        self.assertFalse(planetary.looks_planetary(p))

    def test_not_a_video(self):
        for name, data in (('a.mp4', b'not a video at all' * 50), ('b.mov', b'')):
            Path(self._path(name)).write_bytes(data)
            with self.assertRaisesRegex(io_video.VideoError, name):
                io_video.unpack(self._path(name))

    def test_full_disk_and_cancel_leave_nothing(self):
        from src.models import RunCancelled
        p = self._path('v.mp4')
        write_video(p, _blobs(40))
        usage = mock.Mock(free=io_video._KEEP_FREE + 1000)
        with mock.patch.object(io_video.shutil, 'disk_usage', return_value=usage), \
                self.assertRaisesRegex(io_video.VideoError, '--temp-dir'):
            io_video.unpack(p)

        def stop(_label, done, total):
            self.assertLessEqual(done, total)
            if done >= 16:
                raise RunCancelled('stop')
        with self.assertRaises(RunCancelled):
            io_video.unpack(p, stop)

    def test_compressed_avi(self):
        p = self._path('m.avi')
        write_video(p, _blobs(), codec='mjpeg', pix='yuvj420p')
        self.assertTrue(io_video.is_compressed(p))
        r, _notes, raw = self._read(p)
        self.assertEqual(r.shape, (12, 120, 160, 3))
        del r


@unittest.skipIf(av is None, 'PyAV not installed')
class TestStacking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.truth, cls.frames = _planet_frames()
        cls.dir = os.path.join(cls.tmp.name, 'video')
        os.makedirs(cls.dir)
        cls.path = os.path.join(cls.dir, 'jupiter.mp4')
        write_video(cls.path, cls.frames, crf='12')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_nearly_as_sharp_as_the_uncompressed_video(self):
        from src.io_avi import write_avi
        avi = os.path.join(self.tmp.name, 'j.avi')
        write_avi(avi, self.frames, 192, 192, 'rgb24')
        a = planetary.stack_ser(avi, workers=1)
        b = planetary.stack_ser(self.path, workers=2)
        self.assertEqual((a.compressed, b.compressed), (False, True))
        self.assertEqual(b.n_frames, 60)
        ratio = planetary.sharpness_report(b.stack) / planetary.sharpness_report(a.stack)
        self.assertGreater(ratio, 0.85)
        self.assertTrue(any('not proportional to light' in n for n in b.notes))

    def test_a_folder_with_one_mp4(self):
        from src import fits_file as fits
        from src.cli import parse_args, process_directory
        out = os.path.join(self.tmp.name, 'jup.fits')
        args = parse_args(['-d', self.dir, '-o', out])
        process_directory(self.dir, out, args)
        hdr = fits.getheader(out)
        self.assertFalse(hdr['RAWSTACK'])            # --merge and photometry refuse it
        self.assertTrue(hdr['VIDCOMPR'])
        self.assertEqual(hdr['VIDFILE'], 'jupiter.mp4')
        self.assertTrue(os.path.exists(os.path.splitext(out)[0] + '.jpg'))

    def test_no_planet_names_the_users_file(self):
        p = os.path.join(self.tmp.name, 'dark.mp4')
        write_video(p, [np.full((64, 64, 3), 20, np.uint8)] * 8)
        with self.assertRaisesRegex(ValueError, r'No planet found in dark\.mp4'):
            planetary.stack_ser(p, workers=1)


if __name__ == '__main__':
    unittest.main()


def test_unpacked_size_is_known_beforehand(tmp_path):
    p = str(tmp_path / 'v.mp4')
    write_video(p, _blobs(n=12, h=120, w=160))
    raw, _notes = io_video.unpack(p)
    try:
        need = io_video.unpacked_bytes(p)
        assert need == 12 * 120 * 160 * 3 // 2
        assert need <= os.path.getsize(raw) < need + 4096
    finally:
        io_video.discard(raw)
    (tmp_path / 'bad.mp4').write_bytes(b'x')
    assert io_video.unpacked_bytes(str(tmp_path / 'bad.mp4')) == 0
