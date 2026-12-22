"""Frames as other programs write them. The readers used to be tested only on files this
project's own writers made, and misread the real ones: the layouts here copy a PixInsight 1.9
XISF header, the SER byte order Siril and the capture programs use, planar TIFFs, and 0..1
floats."""
import os
import struct

import numpy as np
import pytest
from astropy.io import fits

from src import io_ser
from src.frame_discovery import classify_frame, discover_frames
from src.io_fits import load_frame, make_master
from src.io_tiff import read_tiff, read_tiff_header
from src.io_xisf import read_xisf, read_xisf_header
from src.models import FrameInfo
from src.stack_input import load_stack_any
from src.xisf_writer import write_xisf


def _rgb(h=40, w=60):
    """(H, W, 3) with a different gradient in each channel, 0..1."""
    yy, xx = np.mgrid[:h, :w]
    return np.stack([xx / w, yy / h, (xx + yy) / (h + w)], axis=2).astype(np.float32)


# --------------------------------------------------------------------------- XISF

def _pixinsight_xisf(path, planes, keywords=(), image_attrs='', image_children='', root_children='',
                     fmt='Float32', dtype='<f4'):
    """The layout of PixInsight 1.9.4: no pixelStorage, FITSKeyword directly under Image,
    the metadata after the images, attachments aligned to 4096."""
    planes = np.asarray(planes)
    c, h, w = planes.shape
    payload = planes.astype(dtype).tobytes()
    kws = ''.join(f'<FITSKeyword name="{n}" value="{v}" comment="{m}"/>' for n, v, m in keywords)
    space = 'RGB' if c >= 3 else 'Gray'

    def xml(offset):
        return ('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
                f'<Image id="integration" geometry="{w}:{h}:{c}" sampleFormat="{fmt}" bounds="0:1" '
                f'{image_attrs} colorSpace="{space}" location="attachment:{offset}:{len(payload)}">'
                f'{kws}{image_children}</Image>'
                '<Image id="crop_mask" geometry="2:2:1" sampleFormat="UInt8" colorSpace="Gray" '
                f'location="attachment:{offset}:4"/>{root_children}'
                '<Metadata><Property id="XISF:CreatorApplication" type="String">PixInsight 1.9.4'
                '</Property></Metadata></xisf>').encode()
    head = xml(4096)
    with open(path, 'wb') as fh:
        fh.write((b'XISF0100' + struct.pack('<II', len(head), 0) + head).ljust(4096, b'\0'))
        fh.write(payload)


KEYWORDS = [('COMMENT', '', 'PixInsight image preprocessing pipeline'),
            ('IMAGETYP', "'Light Frame'", 'Type of image'),
            ('FILTER', "'Duo-Band'", 'Filter used when taking image'),
            ('EXPTIME', '45.000', 'Exposure time in seconds'),
            ('XBINNING', '1', ''), ('OBJECT', "'Barnard''s star'", ''),
            ('DATE-OBS', "'2026'", ''), ('PLTSOLVD', 'T', '')]


def test_pixinsight_rgb_planes_and_keywords(tmp_path):
    img = _rgb()
    path = str(tmp_path / 'a.xisf')
    _pixinsight_xisf(path, img.transpose(2, 0, 1), KEYWORDS + [('BAYERPAT', "'RGGB'", '')])
    data, hdr = read_xisf(path)
    np.testing.assert_array_equal(data, img)
    for h in (hdr, read_xisf_header(path)):
        assert h['FILTER'] == 'Duo-Band' and h['OBJECT'] == "Barnard's star"
        assert h['EXPTIME'] == 45.0 and h['XBINNING'] == 1 and h['PLTSOLVD'] is True
        assert h['DATE-OBS'] == '2026'                      # quoted: text, not a number
        assert (h['NAXIS'], h['NAXIS1'], h['NAXIS2'], h['NAXIS3']) == (3, 60, 40, 3)
        assert 'COMMENT' not in h


def test_xisf_normal_storage_big_endian_and_root_keywords(tmp_path):
    img = _rgb()
    path = str(tmp_path / 'n.xisf')
    # Normal storage: the "planes" the helper writes are only the byte order of the block
    block = img.reshape(3, 40, 60)
    _pixinsight_xisf(path, block, image_attrs='pixelStorage="Normal" byteOrder="big"', dtype='>f4',
                     root_children='<FITSKeyword name="FILTER" value="\'Ha\'" comment=""/>')
    data, hdr = read_xisf(path)
    np.testing.assert_array_equal(data, img)
    assert hdr['FILTER'] == 'Ha'


def _bayer_plane(h=40, w=60):
    a = np.empty((h, w), np.float32)
    a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2] = .3, .2, .2, .1
    return a


@pytest.mark.parametrize('kw,child,want', [
    ([], '', 'MONO'),
    ([('BAYERPAT', "'GRBG'", '')], '', 'GRBG'),                     # calibrated, not debayered
    ([], '<ColorFilterArray pattern="GBRG" width="2" height="2"/>', 'GBRG'),
    ([('BAYERPAT', "'RGGB'", '')],                                   # a channel of a debayered one
     '<Property id="PCL:CFASourcePattern" type="String">RGGB</Property>', 'MONO'),
])
def test_one_channel_xisf_is_a_mosaic_only_when_the_file_says_so(tmp_path, kw, child, want):
    path = str(tmp_path / 'c.xisf')
    plane = _bayer_plane()
    _pixinsight_xisf(path, plane[None], kw, image_children=child)
    assert read_xisf_header(path)['BAYERPAT'] == want
    data, hdr = load_frame(path)
    assert hdr['BAYERPAT'] == want
    assert data.shape == ((40, 60, 3) if want == 'MONO' else (40, 60))
    np.testing.assert_allclose(data if data.ndim == 2 else data[..., 1], plane * 65535, rtol=1e-6)


def test_cut_short_xisf_says_so(tmp_path):
    path = str(tmp_path / 'a.xisf')
    _pixinsight_xisf(path, _rgb().transpose(2, 0, 1))
    with open(path, 'r+b') as fh:
        fh.truncate(6000)
    with pytest.raises(ValueError, match='cut short'):
        read_xisf(path)


def test_master_light_is_left_out_and_masters_are_sorted():
    assert classify_frame('a.xisf', {'IMAGETYP': 'Master Light'}) == 'skip'
    assert classify_frame('a.xisf', {'IMAGETYP': 'Light Frame'}) == 'light'
    assert classify_frame('a.xisf', {'IMAGETYP': 'Master Dark'}) == 'dark'
    assert classify_frame('a.xisf', {'IMAGETYP': 'Master Flat'}) == 'flat'
    assert classify_frame('a.xisf', {'IMAGETYP': 'Master Bias'}) == 'bias'


def test_written_xisf_follows_the_specification(tmp_path):
    import xml.etree.ElementTree as ET
    path = str(tmp_path / 'o.xisf')
    img = _rgb() * 70000 - 50                                       # beyond 0..65535 at both ends
    write_xisf(img, path, {'OBJECT': "Barnard's star", 'EXPTIME': 30.0, 'NCOMBINE': 12,
                           'DATE-OBS': '2026-12-22', 'RAWSTACK': False})
    with open(path, 'rb') as fh:
        n = struct.unpack('<8sII', fh.read(16))[1]
        root = ET.fromstring(fh.read(n))
    ns = '{http://www.pixinsight.com/xisf}'
    image = root.find(ns + 'Image')
    assert set(image.attrib) == {'geometry', 'sampleFormat', 'bounds', 'colorSpace', 'pixelStorage',
                                 'location'}
    lo, hi = map(float, image.get('bounds').split(':'))
    assert lo <= img.min() and hi >= img.max() and hi > 65535
    kws = {k.get('name'): k.get('value') for k in image.findall(ns + 'FITSKeyword')}
    assert kws == {'OBJECT': "'Barnard''s star'", 'EXPTIME': '30.0', 'NCOMBINE': '12',
                   'DATE-OBS': "'2026-12-22'", 'RAWSTACK': 'F'}
    ids = {p.get('id') for p in root.find(ns + 'Metadata')}
    assert {'XISF:CreationTime', 'XISF:CreatorApplication'} <= ids
    data, hdr = read_xisf(path)
    np.testing.assert_array_equal(data, img)
    assert hdr['OBJECT'] == "Barnard's star" and hdr['RAWSTACK'] is False


@pytest.mark.parametrize('scale,bounds', [(1.0, '0:1'), (60000.0, '0:65535')])
def test_written_bounds(tmp_path, scale, bounds):
    path = str(tmp_path / 'o.xisf')
    write_xisf(_rgb() * scale, path)
    assert f'bounds="{bounds}"'.encode() in open(path, 'rb').read(4096)


def test_xisf_of_version_2_32_still_reads(tmp_path):
    """Keywords under a FITSKeywords wrapper, with Planar spelled out."""
    img = _rgb()
    payload = img.transpose(2, 0, 1).astype('<f4').tobytes()
    head = ('<xisf version="1.0" xmlns="http://www.pixinsight.com/xisf"><Metadata/>'
            '<Image type="Float32" geometry="60:40:3" sampleFormat="Float32" colorSpace="RGB" '
            f'pixelStorage="Planar" location="attachment:4096:{len(payload)}"><FITSKeywords>'
            '<Keyword name="OBJECT" value="M51" comment=""/>'
            '<Keyword name="EXPTIME" value="30.0" comment=""/></FITSKeywords></Image></xisf>').encode()
    path = str(tmp_path / 'old.xisf')
    with open(path, 'wb') as fh:
        fh.write((b'XISF0100' + struct.pack('<II', len(head), 0) + head).ljust(4096, b'\0') + payload)
    data, hdr = read_xisf(path)
    np.testing.assert_array_equal(data, img)
    assert hdr['OBJECT'] == 'M51' and hdr['EXPTIME'] == 30.0


# --------------------------------------------------------------------------- SER

def _ser(path, frames, flag, order='<', color_id=0, count=None, depth=16):
    frames = np.asarray(frames)
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<14s7i40s40s40sqq', b'LUCAM-RECORDER', 0, color_id, flag,
                             frames.shape[2], frames.shape[1], depth,
                             len(frames) if count is None else count, b'', b'', b'', 0, 0))
        fh.write(frames.astype(order + 'u2').tobytes())
    io_ser._parse_ser_header.cache_clear()


def _sky(n=3, h=48, w=64, level=1000, noise=12, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    star = 20000 * np.exp(-((yy - 20) ** 2 + (xx - 30) ** 2) / 8.0)
    return np.clip(level + star + rng.normal(0, noise, (n, h, w)), 0, 65535).astype(np.uint16)


@pytest.mark.parametrize('flag', [0, 1])
@pytest.mark.parametrize('order', ['<', '>'])
@pytest.mark.parametrize('level,noise', [(1000, 12), (300, 1), (30000, 900)])
def test_ser_byte_order_comes_from_the_pixels(tmp_path, flag, order, level, noise):
    path = str(tmp_path / 'v.ser')
    frames = _sky(level=level, noise=noise)
    _ser(path, frames, flag, order)
    got, _info, _pattern = io_ser.open_ser(path)
    np.testing.assert_array_equal(np.asarray(got), frames)
    np.testing.assert_array_equal(io_ser.read_ser_frame(f'{path}::1')[0][..., 0], frames[1])


@pytest.mark.parametrize('flag,order', [(0, '<'), (1, '>')])
@pytest.mark.parametrize('frame', ['flat', '8-bit in the upper byte', 'below 256'])
def test_ser_flag_decides_when_the_pixels_cannot(tmp_path, flag, order, frame):
    """The convention Siril 1.4.5 reads by: 0 little-endian, 1 big-endian."""
    frames = {'flat': np.full((2, 16, 16), 1000),
              '8-bit in the upper byte': (_sky(2) >> 8) << 8,
              'below 256': _sky(2) >> 8}[frame]
    path = str(tmp_path / 'v.ser')
    _ser(path, frames, flag, order)
    np.testing.assert_array_equal(np.asarray(io_ser.open_ser(path)[0]), frames)


def test_ser_lists_only_the_frames_it_holds(tmp_path, capsys):
    path = str(tmp_path / 'v.ser')
    _ser(path, _sky(2), 0, count=2_000_000_000)
    assert len(io_ser.expand_ser_files(str(tmp_path))) == 2
    assert 'cut short' in capsys.readouterr().out
    _ser(path, _sky(2), 0, count=0)                     # the count was never filled in
    assert len(io_ser.expand_ser_files(str(tmp_path))) == 2


def test_ser_with_an_impossible_size_is_named_and_left_out(tmp_path, capsys):
    path = tmp_path / 'v.ser'
    path.write_bytes(struct.pack('<14s7i40s40s40sqq', b'LUCAM-RECORDER', 0, 0, 0, 0, -5, 16, 9,
                                 b'', b'', b'', 0, 0))
    assert io_ser.expand_ser_files(str(tmp_path)) == []
    assert 'v.ser left out' in capsys.readouterr().out


# --------------------------------------------------------------------------- TIFF

tifffile = pytest.importorskip('tifffile')


@pytest.mark.parametrize('kind', ['interleaved', 'planar', 'pages', 'alpha', 'planar alpha'])
def test_colour_tiff_layouts(tmp_path, kind):
    img = (_rgb() * 60000).astype(np.uint16)
    four = np.concatenate([img, np.full_like(img[..., :1], 65535)], axis=2)
    path = str(tmp_path / 'a.tif')
    if kind == 'interleaved':
        tifffile.imwrite(path, img, photometric='rgb')
    elif kind == 'planar':
        tifffile.imwrite(path, img.transpose(2, 0, 1), photometric='rgb', planarconfig='separate')
    elif kind == 'pages':
        tifffile.imwrite(path, img.transpose(2, 0, 1), photometric='minisblack')
    elif kind == 'alpha':
        tifffile.imwrite(path, four, photometric='rgb', extrasamples=['unassalpha'])
    else:
        tifffile.imwrite(path, four.transpose(2, 0, 1), photometric='rgb', planarconfig='separate',
                         extrasamples=['unassalpha'])
    data, hdr = read_tiff(path)
    np.testing.assert_array_equal(data, img)
    quick = read_tiff_header(path)
    for k in ('NAXIS', 'NAXIS1', 'NAXIS2', 'NAXIS3'):
        assert quick[k] == hdr[k], k
    assert (hdr['NAXIS1'], hdr['NAXIS2'], hdr['NAXIS3']) == (60, 40, 3)


def test_tiff_with_many_images_is_refused(tmp_path):
    path = str(tmp_path / 'a.tif')
    tifffile.imwrite(path, np.zeros((9, 40, 60), np.uint16), photometric='minisblack')
    with pytest.raises(ValueError, match='9 images'):
        read_tiff(path)


# --------------------------------------------------------------------------- 0..1 floats

def _write(path, img01, kind):
    """One mono/Bayer or colour frame of 0..1 values in each format."""
    if kind == 'fits':
        a = img01 if img01.ndim == 2 else img01.transpose(2, 0, 1)
        fits.PrimaryHDU(a.astype(np.float32)).writeto(path)
    elif kind == 'tif':
        tifffile.imwrite(path, img01.astype(np.float32),
                         photometric='rgb' if img01.ndim == 3 else 'minisblack')
    else:
        a = img01[None] if img01.ndim == 2 else img01.transpose(2, 0, 1)
        _pixinsight_xisf(path, a, [('BAYERPAT', "'RGGB'", '')])


@pytest.mark.parametrize('kind', ['fits', 'tif', 'xisf'])
@pytest.mark.parametrize('colour', [False, True])
def test_unit_range_frames_come_back_in_camera_units(tmp_path, kind, colour):
    adu = _sky(1)[0].astype(np.float64)
    if colour:
        adu = np.stack([adu, adu * 0.9, adu * 1.05], axis=2)
    path = str(tmp_path / f'Light.{kind}')
    _write(path, adu / 65535, kind)
    data, hdr = load_frame(path, replicate_mono=False)
    np.testing.assert_allclose(data, adu, rtol=1e-5, atol=0.01)
    assert hdr['_ADU_SCALE'] == 65535.0


def test_other_frames_keep_their_values(tmp_path):
    p = str(tmp_path / 'a.fits')
    fits.PrimaryHDU(_sky(1)[0].astype(np.float32)).writeto(p)         # floats in camera units
    data, hdr = load_frame(p, replicate_mono=False)
    np.testing.assert_array_equal(data, _sky(1)[0])
    assert '_ADU_SCALE' not in hdr
    r = str(tmp_path / 'dark.fits')         # a dark with its bias removed: around zero, max ~4
    near_zero = np.random.default_rng(1).normal(0, 1, (40, 60)).astype(np.float32)
    fits.PrimaryHDU(near_zero).writeto(r)
    np.testing.assert_array_equal(load_frame(r, replicate_mono=False)[0], near_zero)
    for dtype in (np.uint16, np.int16):                                # an empty bias: 0s and 1s
        q = str(tmp_path / f'{dtype.__name__}.fits')
        fits.PrimaryHDU((np.arange(2400).reshape(40, 60) % 2).astype(dtype)).writeto(q)
        assert load_frame(q, replicate_mono=False)[0].max() == 1.0


def test_unit_range_masters_match_raw_frames(tmp_path):
    """A PixInsight or Siril master dark (0..1) beside the camera's 16-bit darks."""
    dark = _sky(1, level=512, noise=3)[0]
    a, b = str(tmp_path / 'a.fits'), str(tmp_path / 'b.xisf')
    fits.PrimaryHDU(dark).writeto(a)
    _write(b, dark / 65535.0, 'xisf')
    masters = [np.asarray(make_master([FrameInfo(path=p, type='dark', header={})])) for p in (a, b)]
    np.testing.assert_allclose(masters[1], masters[0], rtol=1e-5, atol=0.01)


def test_from_stack_still_scales_a_foreign_stack_once(tmp_path):
    img = np.repeat(_sky(1)[0][..., None], 3, axis=2) / 65535.0
    for kind in ('fits', 'tif', 'xisf'):
        path = str(tmp_path / f's.{kind}')
        _write(path, img, kind)
        rgb, _hdr, notes = load_stack_any(path)
        assert notes['scaled'] == 65535.0
        np.testing.assert_allclose(rgb[..., 0], _sky(1)[0], rtol=1e-5, atol=0.01)
        os.remove(path)


def test_unit_range_lights_are_stacked(tmp_path, capsys, monkeypatch):
    """End to end: every one of these lights used to be rejected as a "flat image"."""
    from src import cli, net_query
    monkeypatch.setattr(net_query, '_OFFLINE', net_query._OFFLINE)      # --offline is process-wide
    rng = np.random.default_rng(4)
    h, w = 220, 260
    yy, xx = np.mgrid[:h, :w]
    stars = [(rng.uniform(15, h - 15), rng.uniform(15, w - 15), rng.uniform(4000, 30000))
             for _ in range(35)]
    d = tmp_path / 'lights'
    d.mkdir()
    for i in range(5):
        img = np.full((h, w), 1200.0)
        for y, x, f in stars:
            img += f * np.exp(-((yy - y - i * 0.7) ** 2 + (xx - x - i * 0.4) ** 2) / 4.5)
        img = np.stack([img * k + rng.normal(0, 15, (h, w)) for k in (0.9, 1.0, 1.1)], axis=2)
        _write(str(d / f'Light_{i:03d}.xisf'), np.clip(img, 0, 65535) / 65535, 'xisf')
    out = str(tmp_path / 'o.fits')
    args = cli.parse_args(['-d', str(d), '-o', out, '-j', '1', '--offline', '--no-learned-vignette'])
    cli.apply_post_parse_setup(args)
    cli.process_directory(str(d), out, args)
    text = capsys.readouterr().out
    assert os.path.exists(out), text[-3000:]
    assert 'put on the 0..65535 scale' in text
    assert fits.getheader(out)['NFRAMES'] == 5
    assert len(discover_frames(str(d))['light']) == 5
