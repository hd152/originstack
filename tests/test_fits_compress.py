"""Writing tile-compressed FITS (``fits_tiles.compress``), read back with astropy and with our own reader."""
import io

import numpy as np
import pytest

from src import fits_file as fits
from src import fits_tiles

afits = pytest.importorskip('astropy.io.fits')


def _written(data, steps=16.0, header=None):
    out = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), fits.CompressedImageHDU(data, header, steps)]).writeto(out)
    raw = out.getvalue()
    assert len(raw) % 2880 == 0
    with afits.open(io.BytesIO(raw)) as f:
        f.verify('exception')
        theirs = np.array(f[1].data)
    ours = fits.open(io.BytesIO(raw))[1].data
    np.testing.assert_array_equal(ours, theirs)
    assert theirs.shape == data.shape and theirs.dtype.newbyteorder('=') == data.dtype.newbyteorder('=')
    return theirs, raw


def _stack(dtype='f4', sigma=3.0):
    rng = np.random.default_rng(4)
    a = (1000 + np.arange(700) * 0.5 + rng.normal(0, sigma, (3, 90, 700))).astype(dtype)
    a[:, 20:30, :300] = 0
    a[:, 40:44] = 0                              # no frame reached these rows
    a[:, 60:64] = 512.5                          # no noise: kept exactly
    a[:, 80:90, 400:] = np.nan
    a[:, 50, ::50] += 60000                      # stars
    return a


@pytest.mark.parametrize('dtype', ['f4', 'f8'])
@pytest.mark.parametrize('steps', [8, 16])
def test_decimal_pixels_are_rounded_far_below_the_noise(dtype, steps):
    a = _stack(dtype)
    got, raw = _written(a, steps)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(a))
    np.testing.assert_array_equal(got == 0, a == 0)
    np.testing.assert_array_equal(got[:, 60:64], a[:, 60:64])
    error = (got - a)[:, 1:20] / 3.0
    assert error.std() == pytest.approx(1 / steps / np.sqrt(12), rel=0.15)
    assert abs(error.mean()) < 2e-3
    assert len(raw) < a.nbytes / (3 if dtype == 'f4' else 6)


def test_the_rounding_of_two_stacks_does_not_line_up():
    a = _stack()
    b = a + np.float32(0.25)
    ea, eb = (_written(x)[0][:, :20] - x[:, :20] for x in (a, b))
    assert abs(np.corrcoef(ea.ravel(), eb.ravel())[0, 1]) < 0.05


def test_the_same_pixels_give_the_same_file():
    assert _written(_stack())[1] == _written(_stack().astype('>f4'))[1]


@pytest.mark.parametrize('dtype', ['f4', 'f8'])
def test_no_steps_keeps_every_bit(dtype):
    a = _stack(dtype)
    got, raw = _written(a, None)
    assert got.astype(dtype).tobytes() == a.tobytes()
    assert len(raw) < a.nbytes


@pytest.mark.parametrize('dtype', ['i2', 'u2', 'i4', 'u4'])
def test_whole_numbers_are_exact(dtype):
    rng = np.random.default_rng(5)
    a = rng.normal(9000, 40, (3, 40, 500)).astype(dtype)
    top = np.iinfo(dtype)
    a[0, 5, ::2], a[0, 5, 1::2] = top.min, top.max              # raw blocks
    a[1, 7:9] = 77                                              # flat blocks
    a[2, 3, 100] = 32000                                        # a long run of zeros
    np.testing.assert_array_equal(_written(a)[0], a)


@pytest.mark.parametrize('n', [1, 2, 31, 32, 33, 65])
def test_short_rows(n):
    a = np.random.default_rng(n).normal(500, 9, (5, n)).astype('f4')
    np.testing.assert_allclose(_written(a)[0], a, atol=3)
    b = a.astype('i2')
    np.testing.assert_array_equal(_written(b)[0], b)


def test_the_header_goes_with_it(tmp_path):
    from src.utils import write_fits
    h = fits.Header()
    h['OBJECT'], h['INTGTIME'], h['BZERO'], h['ZNAXIS1'] = 'M 42', 1200.0, 5, 3
    path = str(tmp_path / 'a.fits.fz')
    write_fits(fits.HDUList([fits.PrimaryHDU(), fits.CompressedImageHDU(_stack(), h, 8)]), path)
    for lib in (fits, afits):
        with lib.open(path) as f:
            got = f[1].header
            assert got['OBJECT'] == 'M 42' and got['INTGTIME'] == 1200.0
            assert got['NAXIS1'] == 700 and got['NAXIS3'] == 3
            assert not got.get('BZERO')


def test_a_file_that_was_read_is_written_as_an_ordinary_image():
    a = _stack()
    hdu = fits.open(io.BytesIO(_written(a)[1]))[1]
    out = io.BytesIO()
    fits.HDUList([hdu]).writeto(out)
    with afits.open(io.BytesIO(out.getvalue())) as f:
        np.testing.assert_array_equal(f[0].data, hdu.data)


def test_infinite_pixels_keep_their_row_exact():
    a = _stack()
    a[0, 3, 7] = np.inf
    got, _ = _written(a)
    np.testing.assert_array_equal(got[0, 3], a[0, 3])


def test_what_it_cannot_write_is_refused():
    for bad in (np.zeros((3, 3), 'i8'), np.zeros((0, 3), 'f4')):
        with pytest.raises(ValueError, match='cannot compress'):
            fits_tiles.compress(bad)
    with pytest.raises(ValueError, match='noise steps'):
        fits_tiles.compress(np.zeros((3, 3), 'f4'), 0)
