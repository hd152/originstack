"""A stack that grows and shrinks one finished stack at a time, on small synthetic skies."""
import math

import numpy as np
import pytest

from src import mosaic
from src import running_stack as rs
from src.wcs import WCS

H, W = 420, 520
_SKY = np.random.default_rng(5)
_STARS = np.column_stack([_SKY.uniform(-20, H + 20, 420), _SKY.uniform(-20, W + 20, 420), 10 ** _SKY.uniform(3.0, 4.6, 420)])


def _wcs(scale=1.5, crpix=(W / 2, H / 2), rot=0.0, crval=(202.47, 47.2)):
    w, a, s = WCS(naxis=2), math.radians(rot), scale / 3600
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ['RA---TAN', 'DEC--TAN'], list(crval), list(crpix)
    w.wcs.cd = np.array([[-s * math.cos(a), s * math.sin(a)], [s * math.sin(a), s * math.cos(a)]])
    return w


def _stars(img, ys, xs, flux, sigma):
    for y, x, f in zip(ys, xs, flux):
        r = int(5 * sigma) + 2
        i, j = int(round(y)), int(round(x))
        y0, y1, x0, x1 = max(i - r, 0), min(i + r + 1, img.shape[0]), max(j - r, 0), min(j + r + 1, img.shape[1])
        if y0 < y1 and x0 < x1:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            img[y0:y1, x0:x1] += (f * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2)) / (2 * math.pi * sigma ** 2))[..., None]


def _placed(seed, sigma=10.0, width=1.6, gain=1.0, level=1000.0, slope=0.0, box=(0, H, 0, W), trail=None):
    y0, y1, x0, x1 = box
    img = np.zeros((H, W, 3))
    _stars(img, *_STARS.T, width)
    img += np.random.default_rng(seed).normal(0, sigma, img.shape)
    if trail:
        img[trail[0]:trail[0] + 3] += trail[1]
    img = (gain * img + level + slope * np.linspace(-1, 1, W)[None, :, None]).astype(np.float32)[y0:y1, x0:x1]
    s = rs.Placed(img, np.ones(img.shape[:2], bool), y0, x0, np.full(3, sigma * gain), width=width)
    return s


def _run(stacks, seed=None):
    r = rs.RunningStack((H, W))
    seed = len(stacks) if seed is None else seed
    r.seed(stacks[:seed])
    for s in stacks[seed:]:
        r.add(s)
    return r


@pytest.fixture(scope='module')
def six():
    return [_placed(k, 10 + k / 10, (1.6, 2.4, 1.3, 1.9, 3.0, 1.6)[k]) for k in range(6)]


def _sky(img, block=1):
    """Noise of the empty sky."""
    clean = np.zeros((H, W, 3))
    _stars(clean, *_STARS.T, 3.0)
    m = clean[..., 0] < 0.02
    d = (img[:, 4:] - img[:, :-4])[m[:, 4:] & m[:, :-4]]
    return float(np.std(d) / math.sqrt(2))


def test_one_at_a_time_gives_the_same_stack_as_all_at_once(six):
    a, b = _run(six), _run(six, 3)
    noise = _sky(a.image())
    assert noise == pytest.approx(10.25 / math.sqrt(6), rel=0.12)
    assert np.std(a.mean - b.mean) < 0.02 * noise
    assert np.std(a.image() - b.image()) < 0.05 * noise
    # a star stands further above the noise than in the plain mean
    y, x = (int(round(v)) for v in next(s for s in _STARS[np.argsort(-_STARS[:, 2])] if 60 < s[0] < H - 60 and 60 < s[1] < W - 60)[:2])
    peak = [(img[y - 1:y + 2, x - 1:x + 2].max() - 1000) / _sky(img) for img in (a.image(), a.mean)]
    assert peak[0] > 1.02 * peak[1]


def test_a_stack_taken_out_leaves_no_trace(six):
    r = _run(six[:5])
    before, sharp = r.mean, r.image()
    part = _placed(77, 5.0, 1.4, box=(60, 300, 100, 500), trail=(150, 400.0))
    entry = r.add(part)
    assert len(entry.values) > 1000                                 # its trail was left out
    assert np.std(r.mean - before) > 0.1
    r.remove(part, entry)
    noise = _sky(before)
    assert np.abs(r.mean - before).max() < 0.01 * noise
    assert np.abs(r.image() - sharp).max() < 0.01 * noise
    with pytest.raises(ValueError, match='not in this one'):
        r.remove(part, entry)


def test_the_first_can_be_taken_out_too_and_nothing_is_left_behind(six):
    r = _run(six[:3])
    for s, e in zip(six[:3], list(r.entries)):
        r.remove(s, e)
    assert not r.valid.any() and not r.mean.any()


@pytest.mark.parametrize('late', [False, True])
def test_a_trail_is_left_out_and_stars_are_not(six, late):
    k = 5 if late else 1
    stacks = [_placed(j, 10 + j / 10, (1.6, 2.4, 1.3, 1.9, 3.0, 1.6)[j], trail=(200, 200.0) if j == k else None) for j in range(6)]
    r, clean = _run(stacks, 4), _run(six, 4)
    noise = _sky(clean.mean)
    # between the stars: near one, a stack may differ by as much as a sharper star would
    near = np.abs(_STARS[:, 0] - 201) < 25
    dark = np.min(np.abs(np.arange(W)[:, None] - _STARS[near, 1]), axis=1) > 22
    assert dark.sum() > 20
    for a, b in ((r.mean, clean.mean), (r.image(), clean.image())):
        assert abs(np.median((a - b)[200:203][:, dark])) < 0.6 * noise
    off = np.abs(np.arange(H) - 201) > 8
    assert np.mean(np.abs(r.mean - clean.mean)[off] > noise) < 1e-4
    assert sum(np.count_nonzero(off[e.hits[0]]) for e in r.entries) < 1e-4 * 18 * H * W


def test_a_sharp_stack_keeps_its_star_centres_beside_wide_deep_ones():
    stacks = [_placed(1, 1.0, 4.2), _placed(2, 2.0, 1.1), _placed(3, 5.0, 2.0), _placed(4, 2.0, 1.2)]
    on, off = _run(stacks, 3), rs.RunningStack((H, W))
    off.seed(stacks, reject=0)
    bright = off.mean[..., 1] > 1030
    assert bright.sum() > 500
    assert np.mean(np.abs(on.mean[bright] - off.mean[bright]) > 0.5) < 0.002


def test_star_shapes_come_from_each_stacks_own_stars():
    wide, sharp = _placed(1, 1.0, 4.0), _placed(2, 2.0, 1.2)
    r = _run([wide, sharp])
    assert [rs.psf_fwhm(e.psf) / rs.FWHM for e in r.entries] == pytest.approx([4.0, 1.2], rel=0.1)


def test_where_a_stack_ends_no_edge_shows_and_brightness_is_right():
    stacks = [_placed(1, 10, 2.0), _placed(2, 10, 1.4), _placed(3, 6, 1.6, box=(0, H, 0, 300)), _placed(4, 10, 1.8, box=(100, H, 0, W))]
    r = _run(stacks, 3)
    img, noise = r.image(), 6.0
    lum = img.mean(-1)
    clean = np.zeros((H, W, 3))
    _stars(clean, *_STARS.T, 3.0)
    empty = clean[..., 0] < 0.02
    columns = [np.median(lum[:, x:x + 20][empty[:, x:x + 20]]) for x in range(20, W - 40, 20)]
    assert np.ptp(columns) < 0.35 * noise
    # a star's light, inside every stack and beyond the edge of one
    for left, right in ((40, 200), (330, 480)):
        got = []
        for y, x, f in _STARS:
            if 130 < y < H - 30 and left < x < right and f > 8000:
                near = np.hypot(_STARS[:, 0] - y, _STARS[:, 1] - x)
                if _STARS[(near < 30) & (near > 0), 2].sum() < 0.1 * f:
                    q = lum[int(y) - 14:int(y) + 15, int(x) - 14:int(x) + 15]
                    yy, xx = np.mgrid[-14:15, -14:15]
                    got.append((q - np.median(q[np.hypot(yy, xx) > 11]))[np.hypot(yy, xx) <= 11].sum() / f)
        assert got and np.median(got) == pytest.approx(1.0, abs=0.06)


def test_match_finds_scale_background_and_a_stretch():
    r = _run([_placed(1, 10, 1.6)])
    s = _placed(2, 8, 2.4, gain=150.0, level=9000.0, slope=600.0, box=(20, H, 0, W - 30))
    got = rs.match(s, r.mean, r.valid, r.sigma, r.widest)
    assert got.stars >= 20 and got.gain == pytest.approx(np.full(3, 1 / 150), rel=0.02)
    assert s.sigma == pytest.approx(np.full(3, 8.0), rel=0.03)
    assert got.widths == pytest.approx((1.6, 2.4), rel=0.1)
    assert np.all(np.abs(got.linear - 1) < 0.02 + 3 * got.linear_error)
    left = (s.data - r.mean[s.box]).mean(-1)
    assert abs(np.median(left[:, :60])) < 1.0 and abs(np.median(left[:, -60:])) < 1.0
    bent = _placed(3, 8, 1.6)
    bent.data = (3000 * np.arcsinh(bent.data / 1000)).astype(np.float32)
    assert np.all(rs.match(bent, r.mean, r.valid, r.sigma, r.widest).linear < 0.98)


def test_match_does_not_touch_the_stack_so_far():
    r = _run([_placed(1), _placed(2)])
    before = r.mean
    rs.match(_placed(3, gain=2.0), r.mean, r.valid, r.sigma, r.widest)
    np.testing.assert_array_equal(r.mean, before)


def test_too_few_stars_match_on_the_nebula_instead():
    yy, xx = np.mgrid[:H, :W]
    cloud = 800 * np.exp(-((yy - 200) ** 2 + (xx - 260) ** 2) / (2 * 70.0 ** 2))

    def one(seed, gain):
        img = (gain * (cloud[..., None] + np.random.default_rng(seed).normal(0, 5, (H, W, 3))) + 500).astype(np.float32)
        return rs.Placed(img, np.ones((H, W), bool), 0, 0)
    a, b = one(1, 1.0), one(2, 1.7)
    got = rs.match(b, a.data, a.valid, a.sigma)
    assert got.stars == 0 and np.all(np.isnan(got.linear))
    assert got.gain == pytest.approx(np.full(3, 1 / 1.7), rel=0.03)


def test_saved_sums_carry_on_exactly(six, tmp_path):
    part = _placed(9, 12, 1.7, box=(0, 300, 0, W), trail=(100, 300.0))
    r = _run([*six[:3], part], 4)
    path = str(tmp_path / 'sums.fits')
    r.save(path)
    s = rs.RunningStack.load(path)
    for name in ('num', 'den', 'count', 'spec', 'cover', 'sky'):
        np.testing.assert_array_equal(getattr(s, name), getattr(r, name))
    np.testing.assert_allclose(s.image(), r.image(), atol=1e-3)
    s.remove(part, r.entries[3])
    np.testing.assert_allclose(s.mean, _run(six[:3]).mean, atol=0.02)
    bad = tmp_path / 'bad.fits'
    from src import fits_file as fits
    fits.PrimaryHDU(np.zeros((3, 3), np.float32)).writeto(str(bad))
    with pytest.raises(ValueError, match='does not hold'):
        rs.RunningStack.load(str(bad))


# ---- mosaic.reproject

def _picture(w, shape, sigma=0.0, width=2.0, seed=0):
    img = np.random.default_rng(seed).normal(500, sigma, (*shape, 3)) if sigma else np.full((*shape, 3), 500.0)
    ra, dec = _wcs().pixel_to_world_values(_STARS[:, 1], _STARS[:, 0])
    x, y = w.world_to_pixel_values(ra, dec)
    _stars(img, y, x, _STARS[:, 2], width)
    return img.astype(np.float32)


@pytest.mark.parametrize('native', [True, False])
def test_reproject_puts_stars_where_they_belong(monkeypatch, native):
    if not native:
        monkeypatch.setattr(mosaic, '_native', None)
    w_in, w_out = _wcs(rot=25.0, crpix=(200, 180)), _wcs()
    img = _picture(w_in, (360, 400))
    img[100:120, 50:80] = np.nan
    data, valid, y0, x0 = mosaic.reproject(img, w_in, w_out, (H, W))
    want = _picture(w_out, (H, W))[y0:y0 + data.shape[0], x0:x0 + data.shape[1]]
    assert 0.5 < valid.mean() < 0.9 and not data[~valid].any()
    err = np.abs(data - want)[valid]
    assert np.percentile(err, 99.5) < 4 and err.max() < 0.03 * want.max()
    xs, ys = w_out.world_to_pixel_values(*w_in.pixel_to_world_values(65.0, 110.0))
    assert not valid[int(round(float(ys))) - y0, int(round(float(xs))) - x0]
    assert mosaic.reproject(img, _wcs(crval=(20.0, -10.0)), w_out, (H, W)) is None


def test_reproject_agrees_with_the_spline():
    w_in, w_out = _wcs(rot=-8.0, crpix=(250, 200)), _wcs()
    img = _picture(w_in, (400, 500), sigma=5.0)
    a, b = mosaic.reproject(img, w_in, w_out, (H, W)), mosaic._reproject(img, w_in, w_out, (H, W))
    assert a[2:] == b[2:] and np.mean(a[1] != b[1]) < 1e-3
    both = a[1] & b[1]
    assert np.std((a[0] - b[0])[both]) < 0.15 * 5.0


def test_a_coarser_grid_averages_the_picture_instead_of_dropping_pixels():
    w_in, w_out = _wcs(0.75, (300, 300)), _wcs(3.0, (75.4, 75.4))
    img = np.random.default_rng(1).normal(500, 10, (600, 600, 3)).astype(np.float32)
    data, valid, *_ = mosaic.reproject(img, w_in, w_out, (150, 150))
    assert np.std(data[valid]) < 10 / 3.2                            # 16 pixels in one: 4 times less noise
    assert np.mean(data[valid]) == pytest.approx(500, abs=0.5)
