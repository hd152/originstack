"""``src/fits_file.py`` against astropy: files come out byte for byte the same, and either library
reads what the other wrote."""
import io
import os
import warnings

import numpy as np
import pytest

from src import fits_file as fits

afits = pytest.importorskip('astropy.io.fits')
pytestmark = pytest.mark.filterwarnings('ignore')

CARDS = [
    ('OBJECT', 'M 31', 'Target'), ('EXPTIME', 10.0, 'seconds'), ('NFRAMES', 123), ('RAWSTACK', True, 'Linear'),
    ('EMPTY', ''), ('QUOTE', "Barnard's star", "it's a comment"), ('TINY', 1.2345678901234567e-12),
    ('PI', 3.141592653589793238, 'x' * 60), ('NEG', -5), ('F32', np.float32(1.1)), ('I16', np.int16(-7)),
    ('BOOL', np.bool_(False)), ('LONGTEXT', 'word ' * 30, 'a comment'), ('LONGWORD', 'x' * 150),
    ('LONGCOMM', 'y' * 70, 'comment ' * 12), ('EXACT', 'z' * 68), ('OVER', 'z' * 69), ('S18', 'q' * 18, 'c'),
    ('HIERARCH ESO DET GAIN', 1.5, 'long key'), ('ESO INS NAME', 'abc'), ('a longer keyword', 5),
    ('NOVALUE', None, 'nothing'), ('1.5E3', 1500.0), ('BIG', 12345678901234567890), ('ZERO', 0.0),
]
DTYPES = ['uint8', 'int8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64', 'float32', 'float64', '>f4', '>i2']


def _bytes(hdu) -> bytes:
    out = io.BytesIO()
    hdu.writeto(out)
    return out.getvalue()


def _pixels(dtype, shape=(7, 11), seed=0):
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    if dt.kind == 'f':
        return rng.normal(100, 30, shape).astype(dt)
    info = np.iinfo(dt)
    return rng.integers(info.min, info.max, shape, dtype=dt.newbyteorder('='), endpoint=True).astype(dt)


def _both(build):
    """``build(library)`` for ours and astropy's; the same bytes expected."""
    ours, theirs = _bytes(build(fits)), _bytes(build(afits))
    n = next((i for i in range(0, len(theirs), 80) if ours[i:i + 80] != theirs[i:i + 80]), None)
    assert n is None, f'card {n // 80}:\n{ours[n:n + 80]}\n{theirs[n:n + 80]}'
    assert ours == theirs
    return ours


# --------------------------------------------------------------------- writing

@pytest.mark.parametrize('dtype', DTYPES)
def test_images_are_written_alike(dtype):
    for shape in ((11,), (7, 11), (3, 7, 11)):
        _both(lambda lib, s=shape: lib.PrimaryHDU(_pixels(dtype, s)))


@pytest.mark.parametrize('card', CARDS, ids=lambda c: str(c[0]))
def test_cards_are_written_alike(card):
    def build(lib):
        hdu = lib.PrimaryHDU(_pixels('float32'))
        hdu.header[card[0]] = card[1:] if len(card) > 2 else card[1]
        return hdu
    _both(build)


def test_header_editing_is_alike():
    def build(lib):
        hdu = lib.PrimaryHDU()
        h = hdu.header
        for k, *v in CARDS:
            h[k] = tuple(v) if len(v) > 1 else v[0]
        h['COMMENT'] = 'first note'
        h['HISTORY'] = 'made ' * 40
        h['AFTER'] = (1, 'goes before the notes')
        h['COMMENT'] = 'second note'
        h['EXPTIME'] = 20.0                         # keeps its comment
        h['NFRAMES'] = (124, 'now with a comment')
        h['OBJECT'] = 'M 31'
        h.comments['NEG'] = 'changed'
        h.remove('ZERO')
        h.remove('NOTHERE', ignore_missing=True)
        del h['S18']
        h.set('PLACED', 7, 'here', after='OBJECT')
        h.set('BIG', before='PLACED')
        hdu.data = _pixels('uint16', (3, 5, 9))
        return hdu
    _both(build)


def test_header_of_another_file_is_carried_alike():
    text = _bytes(afits.PrimaryHDU(_pixels('uint16', (3, 7, 11)), afits.Header([
        ('OBJECT', 'M 31'), ('EXPTIME', 1.50), ('BLANKY', None), ('LONGTEXT', 'word ' * 30, 'note'), ('COMMENT', 'c1'),
        ('COMMENT', 'c2')])))
    text = text.replace(b'EXPTIME =                  1.5', b'EXPTIME =              1.500D0')

    def build(lib):
        h = lib.open(io.BytesIO(text))[0].header.copy()
        h['EXPTIME'] = (1.5, 'only the comment changes')
        h['NEW'] = 1
        return lib.PrimaryHDU(_pixels('float32', (4, 6)), header=h)
    _both(build)


def test_extensions_are_written_alike():
    def build(lib):
        hdus = [lib.PrimaryHDU()]
        for i, dtype in enumerate(('float32', 'uint16')):
            ext = lib.ImageHDU(data=_pixels(dtype, seed=i), name=f'frame_{i}.fits')
            ext.header['FRAMEIDX'] = (i, 'Frame index in stack')
            hdus.append(ext)
        return lib.HDUList(hdus)
    _both(build)
    _both(lambda lib: lib.HDUList([lib.PrimaryHDU(_pixels('float32'), lib.Header([('A', 1)])), lib.ImageHDU()]))


def test_replacing_the_pixels():
    hdu = fits.PrimaryHDU(_pixels('uint16', (3, 7, 11)))
    hdu.data = _pixels('float32')
    assert 'BZERO' not in hdu.header and 'NAXIS3' not in hdu.header
    np.testing.assert_array_equal(afits.open(io.BytesIO(_bytes(hdu)))[0].data, _pixels('float32'))


def test_a_view_is_written_in_order_and_left_alone(tmp_path):
    rgb = _pixels('float32', (500, 700, 3))
    before = rgb.copy()
    path = str(tmp_path / 'a.fits')
    fits.PrimaryHDU(np.transpose(rgb, (2, 0, 1))).writeto(path)
    np.testing.assert_array_equal(rgb, before)
    np.testing.assert_array_equal(afits.getdata(path), np.transpose(rgb, (2, 0, 1)))
    with pytest.raises(OSError):
        fits.PrimaryHDU(rgb).writeto(path)
    big = _pixels('uint16', (3, 2100, 3000))                    # more than one chunk per plane
    assert _bytes(fits.PrimaryHDU(big)) == _bytes(afits.PrimaryHDU(big))


@pytest.mark.parametrize('value', [np.nan, float('inf'), np.float32('nan'), 'caf\u00e9', 'two\nlines', [1], object()])
def test_values_a_header_cannot_hold(value):
    for lib in (fits, afits):
        with pytest.raises(ValueError):
            lib.Header()['X'] = value


# --------------------------------------------------------------------- reading

@pytest.mark.parametrize('memmap', [False, True])
@pytest.mark.parametrize('dtype', DTYPES)
def test_images_read_back(tmp_path, dtype, memmap):
    path = str(tmp_path / 'a.fits')
    data = _pixels(dtype, (3, 7, 11))
    afits.PrimaryHDU(data).writeto(path)
    with fits.open(path, memmap=memmap) as hdul, afits.open(path, memmap=False) as ref:
        got, want = hdul[0].data, ref[0].data
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)
        assert hdul[0].header.items() == list(ref[0].header.items())


@pytest.mark.parametrize('bitpix', ['u1', 'i2', 'i4', 'i8', 'f4', 'f8'])
@pytest.mark.parametrize('scaling', [{'BSCALE': 0.5, 'BZERO': 3.25}, {'BZERO': 100}, {'BSCALE': 1.0, 'BZERO': 0.0},
                                     {'BLANK': 5}, {'BSCALE': 2, 'BLANK': 5}, {'BZERO': 32768, 'BLANK': 5}])
def test_scaled_images(bitpix, scaling):
    raw = np.arange(12, dtype=bitpix).reshape(3, 4)
    text = _bytes(afits.PrimaryHDU(raw))
    cards = b''.join(str(afits.Card(k, v)).encode() for k, v in scaling.items())
    at = text.index(b'END     ')
    text = text[:at] + cards + text[at:at + 80] + b' ' * (2880 - at - 80 - len(cards)) + text[2880:]
    ours, ref = fits.open(io.BytesIO(text))[0], afits.open(io.BytesIO(text))[0]
    if bitpix[0] == 'f' and 'BLANK' in scaling:
        assert np.isfinite(ours.data).all()             # BLANK means nothing for floats
        return
    assert ours.data.dtype == ref.data.dtype
    np.testing.assert_array_equal(ours.data, ref.data)
    assert ours.header.items() == list(ref.header.items())


def test_every_card_reads_back():
    hdu = afits.PrimaryHDU()
    for k, *v in CARDS:
        hdu.header[k] = tuple(v) if len(v) > 1 else v[0]
    hdu.header['COMMENT'] = 'first note'
    hdu.header['COMMENT'] = 'second note'
    text = _bytes(hdu)
    ours, ref = fits.open(io.BytesIO(text))[0].header, afits.open(io.BytesIO(text))[0].header
    assert ours.keys() == list(ref.keys())
    for card, want in zip(ours.cards, ref.cards):
        value = None if isinstance(want.value, afits.card.Undefined) else want.value
        assert card.value == value and type(card.value) is type(value), card
        assert card.comment == want.comment, card
    assert list(ours['COMMENT']) == ['first note', 'second note'] and str(ours['COMMENT']) == str(ref['COMMENT'])
    assert ours['eso det gain'] == 1.5 and 'object' in ours and ours.get('NOTHERE', 3) == 3
    assert _bytes(fits.PrimaryHDU(None, ours)) == _bytes(afits.PrimaryHDU(None, ref))


@pytest.mark.parametrize('image,value,comment', [
    ('EXPTIME =1.5', 1.5, ''), ('EXPTIME = 1.5 / s', 1.5, 's'), ('GAIN    =                    3', 3, ''),
    ("FILTER  = 'L''s' / a / b", "L's", 'a / b'), ("PATH    = 'a/b'", 'a/b', ''), ('X       = 1.0D+02', 100.0, ''),
    ('FLAG    =                    T / yes', True, 'yes'), ('N       =', None, ''), ('ODD     = hello / c', 'hello', 'c'),
])
def test_cards_written_by_others(image, value, comment):
    card = fits.Card.parse(image.ljust(80))
    assert (card.value, card.comment) == (value, comment) and type(card.value) is type(value)


def test_headers_mix_with_astropys():
    ref = afits.Header([('A', 1, 'one'), ('B', None), ('COMMENT', 'note')])
    ours = fits.Header(ref)
    assert ours.items() == [('A', 1), ('B', None), ('COMMENT', 'note')] and ours.comments['A'] == 'one'
    assert fits.PrimaryHDU(_pixels('float32'), ref).header['A'] == 1
    assert fits.Header({'X': 2}).items() == [('X', 2)] and dict(ours)['A'] == 1


@pytest.mark.parametrize('ext', ['.gz', '.bz2', '.xz', '.zip'])
def test_compressed_files(tmp_path, ext):
    data = _pixels('uint16')
    mine, theirs = str(tmp_path / f'mine.fits{ext}'), str(tmp_path / f'theirs.fits{ext}')
    fits.PrimaryHDU(data).writeto(mine)
    if ext != '.zip':                                           # astropy writes a zip under another name
        afits.PrimaryHDU(data).writeto(theirs)
    assert os.path.getsize(mine) < 2880
    for path in (mine, theirs) if ext != '.zip' else (mine,):
        np.testing.assert_array_equal(fits.getdata(path), data)
        np.testing.assert_array_equal(afits.getdata(path), data)
    with fits.open(mine) as hdul:
        assert hdul[0].data_offset is None


def test_damaged_files(tmp_path):
    good = _bytes(afits.PrimaryHDU(_pixels('float32', (100, 100))))
    path = tmp_path / 'bad.fits'
    path.write_bytes(good[:-20000])
    with fits.open(str(path)) as hdul:                          # the header is still there
        assert hdul[0].header['NAXIS1'] == 100
        with pytest.raises(OSError, match='cut off'):
            _ = hdul[0].data
    for content in (b'', b'not a fits file' * 300, good[:400], good[:400] + b'\0' * 100):
        path.write_bytes(content)
        with pytest.raises(OSError):
            fits.open(str(path))
    path.write_bytes(good + b'rubbish' * 1000)
    assert len(fits.open(str(path))) == 1
    with pytest.raises(FileNotFoundError):
        fits.open(str(tmp_path / 'missing.fits'))


def test_an_open_file_can_be_replaced(tmp_path):
    path = str(tmp_path / 'a.fits')
    fits.PrimaryHDU(_pixels('float32')).writeto(path)
    with fits.open(path) as hdul:
        os.replace(path, path + '2')                            # Windows refuses it with a handle open
    assert hdul[0].header['NAXIS'] == 2


def test_rewrite_header(tmp_path):
    path = str(tmp_path / 'a.fits')
    data = _pixels('float32', (3, 50, 60))
    fits.PrimaryHDU(data).writeto(path)
    header = fits.getheader(path)
    for i in range(60):
        header[f'KEY{i}'] = (i, 'more than one block')
    fits.rewrite_header(path, header)
    with afits.open(path) as hdul:
        hdul.verify('exception')
        assert hdul[0].header['KEY59'] == 59
        np.testing.assert_array_equal(hdul[0].data, data)


def test_table_columns(tmp_path):
    n = 5
    cols = [afits.Column('MAP', '4E', array=np.arange(4 * n, dtype='f4').reshape(n, 4)),
            afits.Column('ID', 'K', array=np.arange(n)), afits.Column('NAME', '6A', array=['a', 'bb', 'c', 'd', 'e']),
            afits.Column('SC', 'I', array=np.arange(n, dtype='i2'))]
    path = str(tmp_path / 't.fits')
    hdu = afits.BinTableHDU.from_columns(cols, name='MAPS')
    hdu.header['TSCAL4'] = 0.5
    hdu.writeto(path)
    with fits.open(path) as hdul:
        t = hdul['maps'].data
        assert len(t) == n and t.names == ['MAP', 'ID', 'NAME', 'SC']
        np.testing.assert_array_equal(t.field(0), np.arange(4 * n).reshape(n, 4))
        np.testing.assert_array_equal(t['id'], np.arange(n))
        np.testing.assert_array_equal(t.field('SC'), np.arange(n) * 0.5)
        assert t['NAME'][1] == b'bb'


# --------------------------------------------------------------------- tiles

def _compressed(data, **kw):
    kw.setdefault('compression_type', 'RICE_1')
    text = _bytes(afits.HDUList([afits.PrimaryHDU(), afits.CompImageHDU(data, **kw)]))
    ours, ref = fits.open(io.BytesIO(text))[1], afits.open(io.BytesIO(text))[1]
    assert type(ours).__name__ == 'CompressedImageHDU'
    np.testing.assert_array_equal(ours.data, ref.data)
    assert ours.data.dtype.newbyteorder('=') == ref.data.dtype.newbyteorder('=')
    return ours, ref


def _image(dtype, shape=(60, 130), seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(1000, 20, shape)
    a[5:9, 20:40] = 1000                        # flat blocks
    a.flat[::97] += rng.uniform(0, 60000, a.flat[::97].shape)       # stars: raw blocks, long zero runs
    if np.dtype(dtype).kind != 'f':
        info = np.iinfo(dtype)
        a = np.clip(a if info.max > 255 else a / 8, info.min, info.max)
    return a.astype(dtype)


@pytest.mark.parametrize('method', ['RICE_1', 'GZIP_1', 'GZIP_2'])
@pytest.mark.parametrize('dtype', ['uint8', 'int16', 'uint16', 'int32', 'float32', 'float64'])
def test_compressed_images(method, dtype):
    for seed in range(2):
        _compressed(_image(dtype, seed=seed), compression_type=method)


@pytest.mark.parametrize('tile', [(1, 130), (16, 16), (60, 130), (7, 50)])
def test_tile_shapes(tile):
    _compressed(_image('uint16'), tile_shape=tile)
    _compressed(_image('float32'), tile_shape=tile)


@pytest.mark.parametrize('dither', [-1, 1, 2])
def test_quantised_floats(dither):
    a = _image('float32')
    a[10, 10:20] = 0.0
    a[12, 5] = np.nan
    a[20] = 7.0                                 # a constant row does not quantise
    _compressed(a, quantize_method=dither, dither_seed=9990)
    _compressed(a, quantize_level=0.0, compression_type='GZIP_2')


def test_noise_and_wide_steps():
    rng = np.random.default_rng(3)
    _compressed(rng.integers(0, 65536, (20, 100)).astype('uint16'))
    a = np.zeros((20, 100), 'int32')
    a[:, ::13] = rng.integers(-2 ** 30, 2 ** 30, a[:, ::13].shape)
    _compressed(a)
    a = np.zeros((4, 64), 'int32')
    a[:, 40] = 3000                             # one far value in a quiet block: a long run of zeros
    _compressed(a)


def test_compressed_header(tmp_path):
    hdu = afits.CompImageHDU(_image('uint16'), name='SCI')
    hdu.header['FILTER'] = ('rp', 'filter')
    hdu.header['EXPTIME'] = 30.0
    path = str(tmp_path / 'a.fits.fz')
    afits.HDUList([afits.PrimaryHDU(), hdu]).writeto(path)
    with fits.open(path) as ours, afits.open(path) as ref:
        assert dict(ours[1].header) == dict(ref[1].header) and ours[1].name == 'SCI'


def test_unsupported_compression_says_so():
    text = _bytes(afits.HDUList([afits.PrimaryHDU(), afits.CompImageHDU(_image('int16'),
                                                                       compression_type='HCOMPRESS_1',
                                                                       tile_shape=(20, 130))]))
    with pytest.raises(ValueError, match='HCOMPRESS_1 is not supported'):
        _ = fits.open(io.BytesIO(text))[1].data


def test_no_warnings_from_ours(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        path = str(tmp_path / 'a.fits')
        fits.PrimaryHDU(_pixels('uint16')).writeto(path)
        assert fits.getdata(path).shape == (7, 11)


def test_memmap_falls_back_to_reading_where_files_cannot_be_mapped(tmp_path, monkeypatch):
    """A browser's folder of the person's files (and some network shares) refuses mmap with
    ENODEV: the pixels are read instead."""
    import errno
    data = np.arange(24, dtype=np.int16).reshape(4, 6)
    path = str(tmp_path / 'a.fits')
    fits.PrimaryHDU(data).writeto(path)

    def no_map(*a, **k):
        raise OSError(errno.ENODEV, 'No such device')
    monkeypatch.setattr(np, 'memmap', no_map)
    with fits.open(path, memmap=True) as hd:
        np.testing.assert_array_equal(hd[0].data, data)
