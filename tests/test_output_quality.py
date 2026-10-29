"""Display-output quality: unbiased dithered 8-bit quantisation, full-chroma JPEG,
16-bit stretched TIFF export."""
import io

import numpy as np
import pytest

from src import io_fits


def test_quantize_u8_unbiased_and_exact_ends():
    ramp = np.linspace(0, 1, 1 << 20, dtype=np.float32).reshape(1024, 1024, 1)
    q = io_fits.quantize_u8(np.repeat(ramp, 3, axis=2))
    assert q.dtype == np.uint8
    # Truncation would sit 0.5 level low; stochastic rounding is unbiased.
    assert abs(float((q.astype(np.float64) - ramp * 255).mean())) < 0.01
    z = io_fits.quantize_u8(np.zeros((8, 8, 3), np.float32))
    o = io_fits.quantize_u8(np.ones((8, 8, 3), np.float32))
    assert z.max() == 0 and o.min() == 255


def test_quantize_u8_breaks_up_bands_and_is_deterministic():
    flat = np.full((256, 256, 3), 100.4 / 255, np.float32)       # between two levels
    a = io_fits.quantize_u8(flat)
    assert set(np.unique(a)) == {100, 101}
    assert abs(float(a.mean()) - 100.4) < 0.05
    assert np.array_equal(a, io_fits.quantize_u8(flat))


def test_quantize_u16():
    q = io_fits.quantize_u16(np.array([[[0.0, 0.5, 1.0]]], np.float32))
    assert q.dtype == np.uint16 and list(q.ravel()) == [0, 32768, 65535]


def test_preview_jpeg_keeps_full_chroma(tmp_path):
    from PIL import Image, JpegImagePlugin
    a = np.zeros((64, 64, 3), np.uint8)
    a[:, :32] = (255, 0, 0)
    a[:, 32:] = (0, 0, 255)
    p = str(tmp_path / "p.jpg")
    io_fits.write_preview_jpeg(a, p)
    assert JpegImagePlugin.get_sampling(Image.open(p)) == 0
    assert JpegImagePlugin.get_sampling(
        Image.open(io.BytesIO(io_fits.preview_jpeg_from_uint8(a)))) == 0


def test_save_stretched_tiff16(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    rng = np.random.default_rng(0)
    rgb = (rng.normal(100, 5, (64, 64, 3)) + 0).astype(np.float32)
    rgb[30:34, 30:34] += 5000
    p = str(tmp_path / "s.tiff")
    assert io_fits.save_stretched_tiff16(rgb, p, stretch='ghs', color='channel')
    t = tifffile.imread(p)
    assert t.dtype == np.uint16 and t.shape == (64, 64, 3)
    assert t.max() > 255          # more than 8 bits of range in use


def test_export_tiff16_flag():
    from src.cli import parse_args
    args = parse_args(['-d', '.', '-o', 'x.fits', '--export', 'tiff16'])
    assert args.output_tiff16 and not args.output_tiff
