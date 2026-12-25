"""Tests for src/io_raw.py -- camera RAW (rawpy-based) loading.

No real CR2/NEF fixture files are used; rawpy itself is mocked throughout,
since the module's job is just orchestrating rawpy's API + doing black-level/
white-level normalization math -- both fully testable without real RAW bytes.
"""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from src import io_raw


class TestBayerPatternStr(unittest.TestCase):
    def test_standard_rggb(self):
        raw = mock.Mock()
        raw.color_desc = b'RGBG'
        raw.raw_pattern = np.array([[0, 1], [3, 2]])
        self.assertEqual(io_raw._bayer_pattern_str(raw), 'RGGB')

    def test_falls_back_on_error(self):
        raw = mock.Mock()
        type(raw).color_desc = mock.PropertyMock(side_effect=RuntimeError('no exif'))
        self.assertEqual(io_raw._bayer_pattern_str(raw), 'RGGB')


def _make_mock_raw(width=4, height=4, black_level=(100, 100, 100, 100),
                   white_level=1000, color_desc=b'RGBG',
                   pattern=((0, 1), (3, 2))):
    """A rawpy.imread(...) context-manager mock with a small synthetic mosaic."""
    raw = mock.MagicMock()
    raw.__enter__.return_value = raw
    raw.__exit__.return_value = False
    raw.sizes = mock.Mock(width=width, height=height)
    raw.color_desc = color_desc
    raw.raw_pattern = np.array(pattern)
    raw.black_level_per_channel = list(black_level)
    raw.white_level = white_level
    # Deterministic mosaic: value = row*width + col + 200 (well above black level)
    yy, xx = np.indices((height, width))
    raw.raw_image_visible = (yy * width + xx + 200).astype(np.uint16)
    return raw


class TestReadRaw(unittest.TestCase):
    def setUp(self):
        self._had_rawpy = io_raw.HAS_RAWPY
        io_raw.HAS_RAWPY = True

    def tearDown(self):
        io_raw.HAS_RAWPY = self._had_rawpy

    def test_camera_units_and_shape(self):
        mock_raw = _make_mock_raw()
        with mock.patch.object(io_raw, '_rawpy') as _rawpy_mod:
            _rawpy_mod.imread.return_value = mock_raw
            with mock.patch.object(io_raw, '_exif_from_pillow', return_value={}):
                data, hdr = io_raw.read_raw('fake.cr2')

        self.assertEqual(data.dtype, np.float32)
        self.assertEqual(data.shape, (4, 4))
        # camera units, black level kept (the bias/dark frames take it out), no rescale
        np.testing.assert_array_equal(data, mock_raw.raw_image_visible.astype(np.float32))
        self.assertEqual(hdr['BLKLEVEL'], 100.0)
        self.assertEqual(hdr['SATURATE'], 1000.0)

        self.assertEqual(hdr['NAXIS1'], 4)
        self.assertEqual(hdr['NAXIS2'], 4)
        self.assertEqual(hdr['BAYERPAT'], 'RGGB')
        self.assertEqual(hdr['COLORTYP'], 'RGGB')
        self.assertEqual(hdr['IMAGETYP'], 'Light Frame')
        self.assertTrue(hdr['_RAW_FILE'])

    def test_header_only_never_touches_pixel_data(self):
        class _NoPixelAccessRaw:
            """Explicit test double: raises if pixel data is ever read, so the
            header-only fast path's "never decodes pixels" contract is a real,
            enforced assertion rather than an unverifiable MagicMock stand-in."""
            sizes = mock.Mock(width=4, height=4)
            color_desc = b'RGBG'
            raw_pattern = np.array([[0, 1], [3, 2]])

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            @property
            def raw_image_visible(self):
                raise AssertionError('header-only path must not read pixel data')

        with mock.patch.object(io_raw, '_rawpy') as _rawpy_mod:
            _rawpy_mod.imread.return_value = _NoPixelAccessRaw()
            with mock.patch.object(io_raw, '_exif_from_pillow', return_value={}):
                hdr = io_raw.read_raw_header('fake.cr2')

        self.assertEqual(hdr['NAXIS1'], 4)
        self.assertEqual(hdr['NAXIS2'], 4)
        self.assertEqual(hdr['BAYERPAT'], 'RGGB')


class _CountingRaw:
    """rawpy stand-in that counts how often its CFA pattern (a pixel decode) is asked for."""
    color_desc = b'RGBG'
    num_colors = 3

    def __init__(self, pattern=((2, 3), (1, 0)), width=4, broken=False):
        self.pattern, self.broken, self.decoded = np.array(pattern), broken, 0
        self.sizes = mock.Mock(raw_height=4, raw_width=width, height=4, width=width,
                               top_margin=0, left_margin=0)

    @property
    def raw_pattern(self):
        self.decoded += 1
        if self.broken:
            raise RuntimeError('unexpected end of file')
        return self.pattern

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestHeaderScanDecodesOncePerCamera(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.object(io_raw, 'HAS_RAWPY', True),
                  mock.patch.dict(io_raw._PATTERNS, clear=True)):
            p.start()
            self.addCleanup(p.stop)

    def _scan(self, raw, model='Canon EOS 40D'):
        exif = {'INSTRUME': model} if model else {}
        with mock.patch.object(io_raw, '_rawpy') as mod, \
                mock.patch.object(io_raw, '_exif_from_pillow', return_value=exif):
            mod.imread.return_value = raw
            return io_raw.read_raw_header('fake.cr2')

    def test_second_frame_of_a_camera_is_not_decoded(self):
        first, second = _CountingRaw(), _CountingRaw()
        self.assertEqual(self._scan(first)['BAYERPAT'], 'BGGR')
        self.assertEqual(self._scan(second)['BAYERPAT'], 'BGGR')
        self.assertGreater(first.decoded, 0)
        self.assertEqual(second.decoded, 0)

    def test_another_camera_or_frame_size_has_its_own_pattern(self):
        self._scan(_CountingRaw())
        rggb = ((0, 1), (3, 2))
        self.assertEqual(self._scan(_CountingRaw(rggb), model='Nikon D90')['BAYERPAT'], 'RGGB')
        self.assertEqual(self._scan(_CountingRaw(rggb, width=8))['BAYERPAT'], 'RGGB')

    def test_unknown_camera_is_decoded_every_time(self):
        self._scan(_CountingRaw(), model=None)
        other = _CountingRaw(((0, 1), (3, 2)))
        self.assertEqual(self._scan(other, model=None)['BAYERPAT'], 'RGGB')
        self.assertGreater(other.decoded, 0)

    def test_a_damaged_first_frame_is_kept_and_not_remembered(self):
        self.assertEqual(self._scan(_CountingRaw(broken=True))['NAXIS1'], 4)
        self.assertEqual(self._scan(_CountingRaw())['BAYERPAT'], 'BGGR')


class TestExif(unittest.TestCase):
    def test_exposure_iso_and_camera_from_a_tiff_container(self):
        """CR2/NEF/ARW are TIFF containers: exposure and ISO sit in the Exif sub-IFD
        (``_getexif()`` exists on JPEG images only, so a CR2 came without them)."""
        import tempfile

        from PIL import ExifTags, Image
        img = Image.new('L', (4, 4))
        exif = Image.Exif()
        exif[0x010F] = 'Canon'
        exif[0x0110] = 'Canon EOS 40D'
        sub = exif.get_ifd(ExifTags.IFD.Exif)
        sub[0x829A] = 75.0
        sub[0x8827] = 640
        with tempfile.TemporaryDirectory() as d:
            # Pillow writes no Exif sub-IFD into a TIFF it saves (it reads a camera's);
            # a JPEG keeps it, through the same getexif() path
            path = d + '/IMG_0001.jpg'
            img.save(path, exif=exif.tobytes())
            out = io_raw._exif_from_pillow(path)
        self.assertEqual(out['EXPTIME'], 75.0)
        self.assertEqual((out['ISO'], out['ISOSPEED']), (640, 640))
        self.assertEqual((out['INSTRUME'], out['TELESCOP']), ('Canon EOS 40D', 'Canon'))

    def test_unreadable_file_gives_nothing(self):
        self.assertEqual(io_raw._exif_from_pillow('no-such-file.cr2'), {})


class TestHasRawpyFalse(unittest.TestCase):
    def setUp(self):
        self._had_rawpy = io_raw.HAS_RAWPY
        io_raw.HAS_RAWPY = False

    def tearDown(self):
        io_raw.HAS_RAWPY = self._had_rawpy

    def test_read_raw_header_returns_minimal_dict(self):
        hdr = io_raw.read_raw_header('fake.cr2')
        self.assertEqual(hdr, {'_RAW_FILE': True, 'IMAGETYP': 'Light Frame'})

    def test_read_raw_raises_runtime_error(self):
        with self.assertRaises(RuntimeError) as ctx:
            io_raw.read_raw('fake.cr2')
        self.assertIn('rawpy is not installed', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
