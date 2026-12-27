"""Clipped star cores stay grey: Phase 1 finds them on the raw mosaic (before the flat
spreads each channel's clip level apart) and the colour scales leave them grey at any
level. On a real DWARF mini NGC 869 stack the saturated stars came out at R/G 1.21,
B/G 1.25 against 1.05 / 0.98 for the unsaturated ones, and the stretch drew them as
purple rings around white centres."""
import numpy as np

from src.color_calibrate import _clipped_weight, apply_scales_inplace
from src.debayer import debayer, neutralise_clipped, raw_clip_mask
from src.frame_processor import _process_single_frame


def _mosaic(clip=4095, flat=None):
    """An RGGB mosaic with three stars clipped at ``clip`` on a 200 ADU sky."""
    rng = np.random.default_rng(1)
    img = rng.normal(200.0, 3.0, (96, 96))
    yy, xx = np.mgrid[:96, :96]
    for y, x in ((24, 24), (48, 70), (72, 30)):
        img += 20000.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 2.0 ** 2))
    img = np.minimum(img, clip)
    return img.astype(np.uint16)


def test_raw_clip_mask_needs_a_plateau():
    raw = _mosaic()
    m = raw_clip_mask(raw)
    assert m is not None and m.sum() >= 3 * 4
    assert raw_clip_mask(np.full((32, 32), 200, np.uint16)) is None      # no stars at all
    one_star = _mosaic(clip=60000)          # nothing reached a ceiling
    assert raw_clip_mask(one_star) is None or raw_clip_mask(one_star).sum() < 4


def test_raw_clip_mask_reads_big_endian_blocks():
    raw = _mosaic()
    # as io_fits.read_fits_be16 hands it over: the file's bytes, BZERO not yet added
    block = (raw.astype(np.int32) - 32768).astype('>i2').view(np.int16)
    a, b = raw_clip_mask(raw), raw_clip_mask(block, be16_bzero=32768)
    assert a is not None and b is not None and (a == b).all()


def test_flat_fielded_clipped_cores_come_out_grey():
    raw = _mosaic()
    # a flat whose red and blue sites respond less than green, as a real flat does
    flat = np.ones(raw.shape, np.float32)
    flat[0::2, 0::2] = 0.8
    flat[1::2, 1::2] = 0.7
    rgb = debayer(raw.astype(np.float32) / flat, 'RGGB', method='rcd')
    y, x = 48, 70
    before = rgb[y, x] / rgb[y, x, 1]
    assert before[0] > 1.1 and before[2] > 1.2                 # magenta
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    assert neutralise_clipped(rgb, raw_clip_mask(raw), lum=lum) > 0
    core = rgb[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3)
    assert np.allclose(core, core[:, 1:2])
    assert np.isclose(lum[y, x], rgb[y, x, 1])
    # the sky is untouched
    assert np.array_equal(rgb[5, 5], debayer(raw.astype(np.float32) / flat, 'RGGB', method='rcd')[5, 5])


def test_phase_1_neutralises_clipped_cores_without_white_balance(tmp_path):
    from astropy.io import fits
    raw = _mosaic()
    path = tmp_path / 'light.fits'
    hdu = fits.PrimaryHDU(raw)
    hdu.header['BAYERPAT'] = 'RGGB'
    hdu.header['FILTER'] = 'LP'          # dual-band: white balance is skipped
    hdu.header['EXPTIME'] = 10.0
    hdu.writeto(path)
    flat = np.ones(raw.shape, np.float32)
    flat[0::2, 0::2] = 0.8
    flat[1::2, 1::2] = 0.7
    res = _process_single_frame(str(path), dict(hdu.header), {'_flat_norm': flat}, 'rcd',
                                'grayworld', skip_quality=True)
    assert not res.get('error'), res.get('error')
    px = res['rgb'][48, 70]
    assert np.allclose(px, px[1])
    assert np.isclose(res['lum'][48, 70], px[1], rtol=1e-5)


def test_colour_scales_leave_grey_cores_grey_at_any_level():
    img = np.full((80, 80, 3), 100.0, np.float32)
    rng = np.random.default_rng(2)
    img += rng.normal(0, 2, img.shape).astype(np.float32)
    # four clipped cores at different levels (the flat put them there), one coloured star
    for (y, x), level in zip(((10, 10), (10, 60), (60, 10), (60, 60)), (5000, 3800, 3000, 2600)):
        img[y - 1:y + 2, x - 1:x + 2] = level
    img[40, 40] = (2000, 2400, 2600)
    w = _clipped_weight(img, grey_cores=True)
    assert w is not None and w[60, 60] == 1.0 and w[40, 40] == 0.0
    out = apply_scales_inplace(img.copy(), (0.8, 1.0, 1.2))
    for y, x in ((10, 10), (10, 60), (60, 10), (60, 60)):
        assert np.allclose(out[y, x], out[y, x, 2])          # grey (at the brightest scaled)
    assert np.allclose(out[40, 40], (1600, 2400, 3120))      # a real colour is still scaled
    # the merges keep the top-only rule
    assert _clipped_weight(img) is None or _clipped_weight(img)[60, 60] < 1.0


def test_a_bright_grey_sky_is_not_a_clipped_core():
    """Twilight: the white-balanced sky is nearly grey and over 30% of the brightest value.
    It was kept grey in patches while the rest was scaled (Comet Lemmon, issue #644)."""
    rng = np.random.default_rng(5)
    # noisy enough that the grey pixels form many small patches, as on the real stack
    img = (37000.0 + rng.normal(0, 200, (120, 120, 3))).astype(np.float32)
    cores = ((20, 20), (20, 90), (90, 20), (90, 90))
    for y, x in cores:
        img[y - 1:y + 2, x - 1:x + 2] = 90000.0
    scales = (0.737, 1.0, 1.275)
    out = apply_scales_inplace(img.copy(), scales)
    sky = np.ones(img.shape[:2], bool)
    for y, x in cores:
        sky[y - 1:y + 2, x - 1:x + 2] = False
        assert np.allclose(out[y, x], out[y, x, 2])          # the real cores stay grey
    np.testing.assert_allclose(out[sky], img[sky] * np.float32(scales), rtol=1e-6)
