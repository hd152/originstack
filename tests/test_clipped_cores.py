"""Clipped star cores stay grey: Phase 1 finds them on the raw mosaic (before the flat
spreads each channel's clip level apart) and the colour scales leave them grey at any
level. On a real DWARF mini NGC 869 stack the saturated stars came out at R/G 1.21,
B/G 1.25 against 1.05 / 0.98 for the unsaturated ones, and the stretch drew them as
purple rings around white centres."""
import numpy as np
import pytest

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


def _bright_sky(level, clip=65535, stars=True, sigma=600.0):
    """A bright-sky mosaic: the brightest value is under four times the median."""
    rng = np.random.default_rng(5)
    img = rng.normal(level, sigma, (300, 300))
    if stars:
        yy, xx = np.mgrid[:300, :300]
        for y, x in ((60, 60), (150, 220), (240, 90)):
            img += 400000.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 2.0 ** 2))
    return np.clip(img, 0, clip).astype(np.uint16)


@pytest.mark.parametrize("be", [False, True])
@pytest.mark.parametrize("level", [18000, 30000, 45000])
def test_raw_clip_mask_finds_clipped_stars_under_a_bright_sky(level, be):
    raw = _bright_sky(level)
    assert raw.max() < 4 * np.median(raw)
    block = (raw.astype(np.int32) - 32768).astype('>i2').view(np.int16)
    m = raw_clip_mask(block, be16_bzero=32768) if be else raw_clip_mask(raw)
    assert m is not None
    assert m[60, 60] and m[150, 220] and m[240, 90]
    assert np.array_equal(m, raw >= 0.99 * 65535)           # the stars, none of the sky


@pytest.mark.parametrize("be", [False, True])
@pytest.mark.parametrize("raw", [
    _bright_sky(18000, stars=False), _bright_sky(45000, stars=False),
    _bright_sky(61500, stars=False, sigma=2000.0),          # the sky's own noise at the ceiling
    np.full((32, 32), 40000, np.uint16),
], ids=["bright", "very-bright", "sky-at-ceiling", "flat"])
def test_raw_clip_mask_leaves_a_bright_sky_without_clipped_stars(raw, be):
    block = (raw.astype(np.int32) - 32768).astype('>i2').view(np.int16)
    assert (raw_clip_mask(block, be16_bzero=32768) if be else raw_clip_mask(raw)) is None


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
    sky = 100.0 * np.array([0.8, 1.0, 1.2])
    for y, x in ((10, 10), (10, 60), (60, 10), (60, 60)):
        light = out[y, x] - sky                             # grey light on the scaled sky
        assert np.allclose(light, light[2], atol=2.0)       # (at the brightest scaled)
    assert np.allclose(out[40, 40], (1600, 2400, 3120))      # a real colour is still scaled
    # the merges keep the top-only rule
    assert _clipped_weight(img) is None or _clipped_weight(img)[60, 60] < 1.0


SCALES = np.array([0.72, 1.0, 1.09], np.float32)


def _bright_sky_stack(level=1.0, h=400, w=600):
    """A comet stack under a very bright sky (issue #644): grey at 46,800 on the left, falling
    to 27,300 / 37,200 / 36,000 on the right, with stars clipped at 65,535 and a green coma.
    Returns the stack, its sky and the clipped pixels."""
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    t = np.clip((xx / w - 0.45) / 0.55, 0, 1)
    sky = level * np.stack([46800 - 19500 * t, 46800 - 9600 * t, 46800 - 10800 * t], -1)
    img = sky + (9000 * np.exp(-np.hypot(yy - 200, xx - 180) / 30))[..., None] * np.array([0.55, 1, 0.8])
    for _ in range(25):
        y, x = rng.uniform(10, h - 10), rng.uniform(10, w - 10)
        colour = np.array([rng.uniform(0.7, 1.3), 1.0, rng.uniform(0.7, 1.3)])
        img += (80000 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.8 ** 2)))[..., None] * colour
    clipped = (img >= 65535).any(-1)
    img[clipped] = 65535
    return (img + rng.normal(0, 60, img.shape)).astype(np.float32), sky, clipped


def test_a_bright_grey_sky_is_not_a_clipped_core():
    img, sky, clipped = _bright_sky_stack()
    out = apply_scales_inplace(img.copy(), SCALES)
    faint = np.abs(img - sky).max(-1) < 400
    assert faint.mean() > 0.8
    np.testing.assert_array_equal(out[faint], (img * SCALES)[faint])
    np.testing.assert_array_equal(out[195:206, 175:186], (img * SCALES)[195:206, 175:186])     # the coma
    w = _clipped_weight(img, grey_cores=True)
    assert (w[clipped] > 0.9).all() and (w > 0).mean() < 2 * clipped.mean()


def test_clipped_cores_are_grey_once_a_bright_sky_is_subtracted():
    img, sky, clipped = _bright_sky_stack()
    light = np.median((apply_scales_inplace(img, SCALES) - sky * SCALES)[clipped], axis=0)
    np.testing.assert_allclose(light, light.mean(), rtol=0.03)


def test_a_sky_close_to_the_top_is_scaled_too():
    # the plateau rule's ramp starts at 80% of the top: here the sky itself is above that
    img, sky, _ = _bright_sky_stack(level=1.25)
    faint = np.abs(img - sky).max(-1) < 400
    assert sky.max() > 0.88 * img.max()
    out = apply_scales_inplace(img.copy(), SCALES)
    np.testing.assert_array_equal(out[faint], (img * SCALES)[faint])


@pytest.mark.parametrize('sky', (300.0, 30000.0))
def test_a_large_clipped_nebula_core_and_flat_lowered_stars_are_found(sky):
    h, w = 400, 600
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    flat = 1 - 0.5 * np.hypot((yy - h / 2) / h, (xx - w / 2) / w)
    d = np.hypot(yy - 180, xx - 300)
    img = sky + (20000 * np.exp(-d / 100) + 160000 * np.exp(-(d / 40) ** 2))[..., None] * np.array([1.2, 1, 0.8])
    stars = ((40, 40), (40, 550), (360, 60), (350, 560))
    for y, x in stars:
        img += (3e5 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 8))[..., None]
    clipped = (img * flat[..., None] >= 65535).any(-1)
    img[clipped] = (65535 / flat)[clipped][:, None]             # the flat raises them outwards
    img = (img + rng.normal(0, 20, img.shape)).astype(np.float32)
    weight = _clipped_weight(img, grey_cores=True)
    assert clipped[180, 300] and clipped.sum() > 5000
    assert (weight[clipped] > 0.9).mean() > 0.99
    assert all(weight[y, x] > 0.9 for y, x in stars)
