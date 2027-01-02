"""--gas-layers (src/gas_layers.py, cli._make_gas_picture) on a made-up sky: known hydrogen, oxygen and starlight, seen
without and with a dual-band filter."""
import argparse
import copy
import os
import zlib
from unittest import mock

import numpy as np
import pytest
import scipy.ndimage as ndi

from src import cli
from src import fits_file as fits
from src import gas_layers as g
from src.models import RunCancelled
from src.utils import write_fits
from src.wcs import WCS

H, W = 600, 760
SCALE = 1.48 / 3600
HYDROGEN, OXYGEN, STARLIGHT = (190, 180), (560, 430), (190, 430)        # x, y of three round glows in the first stack
RED, GREEN, WHITE = 60.0, 50.0, 150.0                                   # their peaks, ADU in the first stack
BASE_CURVE = np.log([1.05, 1.0, 1.0]), np.array([0.75, 0.0, -1.0])      # ln(F_c / F_G) at t = 0, and its slope in t
DUAL_CURVE = np.log([0.14, 0.16, 0.17]), np.array([0.70, -0.55, -0.68])


def _header(angle, dx, dy, iso=200):
    c, s = np.cos(np.radians(angle)) * SCALE, np.sin(np.radians(angle)) * SCALE
    h = fits.Header()
    for k, v in {'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN', 'CRVAL1': 60.0, 'CRVAL2': 36.0, 'CRPIX1': W / 2 + dx,
                 'CRPIX2': H / 2 + dy, 'CD1_1': c, 'CD1_2': -s, 'CD2_1': s, 'CD2_2': c, 'RAWSTACK': True,
                 'EXPTIME': 10.0, 'ISO': iso, 'FILTER': 'Clear', 'NFRAMES': 30, 'INTGTIME': 300.0, 'COLCAL': True,
                 'OBJECT': 'Test Nebula'}.items():
        h[k] = v
    return h


def _stars(n=170):
    rng = np.random.default_rng(4)
    xy = []
    while len(xy) < n:
        p = rng.uniform((25, 25), (W - 25, H - 25))
        if all(np.hypot(*(p - q)) > 26 for q in xy):
            xy.append(p)
    return np.array(xy), np.exp(rng.uniform(np.log(4e3), np.log(1.2e5), n)), rng.uniform(-0.35, 0.75, n)


def _write(path, header, sky, tilt, noise, curve, line_h, line_o, width):
    """One stack: every light source placed through the header's WCS, stars *width* = (sigma x, sigma y) wide."""
    base, own = WCS(_header(0, 0, 0), naxis=2), WCS(header, naxis=2)

    def here(p):
        p = np.atleast_2d(np.asarray(p, float))
        return np.stack(own.all_world2pix(*base.all_pix2world(p[:, 0], p[:, 1], 0), 0), -1)

    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    img = np.array(sky, float) + (tilt * (xx / W - 0.5))[..., None]
    for p, sigma, light in ((HYDROGEN, 28, RED * line_h), (OXYGEN, 28, GREEN * line_o),
                            (STARLIGHT, 30, WHITE * np.exp(curve[0] + curve[1] * 0.3))):
        x, y = here(p)[0]
        img += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))[..., None] * light
    xy, flux, t = _stars()
    for (x, y), f, ti in zip(here(xy), flux, t):
        x0, y0 = max(int(x) - 14, 0), max(int(y) - 14, 0)
        if x0 >= W or y0 >= H:
            continue
        s = np.s_[y0:max(int(y) + 15, 0), x0:max(int(x) + 15, 0)]
        q = np.exp(-(xx[s] - x) ** 2 / (2 * width[0] ** 2) - (yy[s] - y) ** 2 / (2 * width[1] ** 2)) / (2 * np.pi * width[0] * width[1])
        img[s] += q[..., None] * f * np.exp(curve[0] + curve[1] * ti)
    # from the file's name, not its path: the noise, and with it the result, changed with the temp folder's length
    img += np.random.default_rng(zlib.crc32(os.path.basename(path).encode())).normal(0, noise, img.shape)
    write_fits(fits.PrimaryHDU(np.moveaxis(img, -1, 0).astype(np.float32), header=header), path)
    return path


@pytest.fixture(scope='module')
def stacks(tmp_path_factory):
    d = tmp_path_factory.mktemp('gas')
    clear, dual = g.CHANNEL_SCALE['none'], g.CHANNEL_SCALE['narrowband']
    h, o = g.RAW_HYDROGEN / (g.RAW_HYDROGEN * clear)[0], g.RAW_OXYGEN / (g.RAW_OXYGEN * clear)[1]
    through = g.THROUGHPUT['narrowband']
    base = _write(str(d / 'base.fits'), _header(0, 0, 0), (5200, 5000, 5100), 60, 6.0, BASE_CURVE, h * clear, o * clear, (1.9, 1.5))
    other = _write(str(d / 'dual.fits'), _header(2.0, 12, -9), (800, 900, 850), 15, 2.5, DUAL_CURVE,
                   h * dual * through[0], o * dual * through[1], (1.5, 2.1))
    (d / 'dual_config.toml').write_text('stretch = "ghs"\nbackground_extraction = true\nscnr = true\nphotometric_calibration = true\nlog_file = "x.log"\n', encoding='utf-8')
    return base, other, d


@pytest.fixture(scope='module')
def result(stacks):
    return g.make_layers(stacks[:2])


def _at(img, p, r=9):
    yy, xx = np.mgrid[0:H, 0:W]
    return float(np.median(img[np.hypot(xx - p[0], yy - p[1]) < r]))


def test_filters_are_told_from_the_stars(result):
    assert result['kinds'] == ['none', 'narrowband']
    np.testing.assert_allclose(result['curve']['beta'], np.r_[BASE_CURVE[1], DUAL_CURVE[1]], atol=0.05)


def test_each_gas_lands_in_its_own_map(result):
    red, green = result['h'], result['o']
    assert _at(red, HYDROGEN) == pytest.approx(RED, rel=0.12)
    assert _at(green, OXYGEN) == pytest.approx(GREEN, rel=0.12)
    assert abs(_at(red, OXYGEN)) < 0.06 * RED
    assert abs(_at(green, HYDROGEN)) < 0.06 * GREEN


def test_starlight_leaves_both_maps(result):
    red, green = result['H'] * result['hv'][0], result['O'] * result['ov'][1]
    assert abs(_at(red, STARLIGHT)) < 0.03 * WHITE
    assert abs(_at(green, STARLIGHT)) < 0.03 * WHITE
    for m, vec, c in ((result['H'], result['hv'], 3), (result['O'], result['ov'], 4)):
        share = g.gas_share(result, m, vec, c)
        bright = result['f'][:, 1] > 15 * np.sqrt(result['C'][1, 1])
        assert abs(np.median(share[bright])) < 0.02
        assert np.percentile(np.abs(share[bright]), 80) < 0.08


def _one_line(stacks, gas, shift):
    """A stack through a filter for one line only: the other colours hold next to no starlight and no gas."""
    dual, through = g.CHANNEL_SCALE['narrowband'], g.THROUGHPUT['narrowband']
    clear = g.CHANNEL_SCALE['none']
    h, o = g.RAW_HYDROGEN / (g.RAW_HYDROGEN * clear)[0], g.RAW_OXYGEN / (g.RAW_OXYGEN * clear)[1]
    level = [0.14, 0.003, 0.002] if gas == 'hydrogen' else [0.002, 0.16, 0.17]
    lines = (h * dual * through[0], 0 * o) if gas == 'hydrogen' else (0 * h, o * dual * through[1])
    return _write(str(stacks[2] / f'{gas}_only.fits'), _header(-1.5, *shift), (800, 900, 850), 15, 2.5,
                  (np.log(level), DUAL_CURVE[1]), *lines, (1.7, 1.7))


@pytest.mark.parametrize('passes', [['oxygen'], ['hydrogen'], ['hydrogen', 'oxygen']])
def test_filters_for_one_line(stacks, passes, capsys):
    """The gas such a filter blocks comes from the other stacks. Taken for a dual-band filter it would say 'none there'."""
    others = [_one_line(stacks, gas, (6, 4 * i - 5)) for i, gas in enumerate(passes)]
    assert [g.stack_kind(p)[0] for p in others] == passes
    r = g.make_layers([stacks[0], *others])
    red, green = r['h'], r['o']
    assert _at(red, HYDROGEN) == pytest.approx(RED, rel=0.15)
    assert _at(green, OXYGEN) == pytest.approx(GREEN, rel=0.15)
    assert abs(_at(red, OXYGEN)) < 0.08 * RED and abs(_at(green, HYDROGEN)) < 0.08 * GREEN
    assert abs(_at(red, STARLIGHT)) < 0.05 * WHITE and abs(_at(green, STARLIGHT)) < 0.05 * WHITE
    dark = {'hydrogen': [False, True, True], 'oxygen': [True, False, False]}
    assert r['closed'].tolist() == [False] * 3 + sum((dark[gas] for gas in passes), [])
    said = capsys.readouterr().out
    for i, gas in enumerate(passes):
        assert f"the filter of stack {i + 2} passes no {'oxygen' if gas == 'hydrogen' else 'hydrogen'}" in said


def test_narrowband_stack_first_is_refused(stacks):
    for first in (stacks[1], _one_line(stacks, 'oxygen', (6, -5))):
        with pytest.raises(ValueError, match='narrowband filter'):
            g.make_layers([first, stacks[0]])


def test_not_a_linear_stack_is_refused(tmp_path):
    p = str(tmp_path / 'done.fits')
    write_fits(fits.PrimaryHDU(np.zeros((3, 60, 60), np.float32)), p)
    with pytest.raises(ValueError, match='RAWSTACK'):
        g.stack_kind(p)


def test_two_regular_stacks_have_no_gas_to_tell_apart(stacks):
    clear, zero = g.CHANNEL_SCALE['none'], np.zeros(3)
    twin = _write(str(stacks[2] / 'twin.fits'), _header(1.0, 5, 5), (5200, 5000, 5100), 40, 6.0, BASE_CURVE, zero * clear, zero, (1.6, 1.6))
    with pytest.raises(ValueError, match='no dual-band filter'):
        g.make_layers([stacks[0], twin])


def test_without_a_sky_position_the_star_pattern_aligns_them(stacks, result, tmp_path):
    """Offline with no star catalogue the stacks have no WCS."""
    bare = []
    for i, p in enumerate(stacks[:2]):
        img, hd = g.load_stack(p)
        for card in ('CTYPE1', 'CTYPE2'):
            del hd[card]
        bare.append(str(tmp_path / f'{i}.fits'))
        write_fits(fits.PrimaryHDU(np.moveaxis(img, -1, 0), header=hd), bare[-1])
    r = g.make_layers(bare)
    for line in 'ho':
        inside = ~(r['edge'] | result['edge'])
        assert np.abs(r[line] - result[line])[inside].max() < 0.05 * RED


def test_a_cancelled_run_stops(stacks):
    def cancelled():
        raise RunCancelled('stop')
    with pytest.raises(RunCancelled):
        g.make_layers(stacks[:2], check=cancelled)


# ── the glow round bright stars ──────────────────────────────────────────────

BIG_H, BIG_W = 1000, 1500
BRIGHT = [((260, 240), 1.0), ((1240, 250), 0.6), ((760, 520), 0.45), ((250, 760), 0.4), ((1220, 760), 0.25)]
BESIDE = (1240 - 95, 250 + 20)              # an oxygen cloud next to the second star
GLOW = 60.0                                 # light it adds to the dual-band stack's green, at the brightest star


def _glow(r):
    return np.clip(1 - r / 330, 0, 1) ** 1.3


@pytest.fixture(scope='module')
def hazy(tmp_path_factory):
    """Thin cloud during the dual-band session: round every bright star the same glow, in proportion to its light."""
    d = tmp_path_factory.mktemp('hazy')
    clear, dual, through = g.CHANNEL_SCALE['none'], g.CHANNEL_SCALE['narrowband'], g.THROUGHPUT['narrowband']
    h, o = g.RAW_HYDROGEN / (g.RAW_HYDROGEN * clear)[0], g.RAW_OXYGEN / (g.RAW_OXYGEN * clear)[1]
    made = []
    with mock.patch.dict(globals(), H=BIG_H, W=BIG_W):
        yy, xx = np.mgrid[0:H, 0:W]
        base_wcs = WCS(_header(0, 0, 0), naxis=2)
        for name, header, sky, curve, lines, width, glow in (
                ('base', _header(0, 0, 0), (5200, 5000, 5100), BASE_CURVE, (h * clear, o * clear), (1.9, 1.5), 0),
                ('dual', _header(2.0, 12, -9), (800, 900, 850), DUAL_CURVE, (h * dual * through[0], o * dual * through[1]),
                 (1.5, 2.1), GLOW)):
            p = _write(str(d / f'{name}.fits'), header, sky, 0, 2.5, curve, *lines, width)
            img, hd = g.load_stack(p)
            own = WCS(header, naxis=2)

            def here(q):
                return [float(v[0]) for v in own.all_world2pix(*base_wcs.all_pix2world([q[0]], [q[1]], 0), 0)]

            for q, f in BRIGHT:
                x, y = here(q)
                r2 = (xx - x) ** 2 + (yy - y) ** 2
                star = 3e8 * f * (0.9 * np.exp(-r2 / 7.2) / 22.6 + 0.1 * (1 + r2 / 64) ** -1.5 / 402)
                img += (star[..., None] * np.exp(curve[0]) + glow * f * _glow(np.sqrt(r2))[..., None] * np.array([0.2, 1.0, 0.9])).astype(np.float32)
            x, y = here(BESIDE)
            img += (np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 22 ** 2))[..., None] * GREEN * lines[1]).astype(np.float32)
            write_fits(fits.PrimaryHDU(np.moveaxis(np.minimum(img, 65535), -1, 0), header=hd), p)
            made.append(p)
        r = g.make_layers(made)
    return r


def _round(m, p, lo, hi):
    yy, xx = np.mgrid[0:BIG_H, 0:BIG_W]
    r = np.hypot(xx - p[0], yy - p[1])
    return float(np.median(m[(r > lo) & (r < hi)]))


def test_the_glow_of_bright_stars_is_not_gas(hazy):
    in_oxygen = GLOW / (hazy['ov'][4] / hazy['ov'][1])                  # what it looked like before
    for p, f in BRIGHT:
        assert abs(_round(hazy['o'], p, 50, 90)) < 0.1 * in_oxygen * f * _glow(70)
        assert abs(_round(hazy['h'], p, 50, 90)) < 0.1 * in_oxygen * f * _glow(70)


def test_gas_in_that_glow_stays(hazy):
    with mock.patch.dict(globals(), H=BIG_H, W=BIG_W):
        assert _at(hazy['o'], BESIDE) == pytest.approx(GREEN, rel=0.15)
        assert _at(hazy['o'], OXYGEN) == pytest.approx(GREEN, rel=0.15)
        assert _at(hazy['h'], HYDROGEN) == pytest.approx(RED, rel=0.15)


@pytest.mark.parametrize('light, taken', [
    (lambda f, r: 60 * f * _glow(r), 5),                                    # the same for every star but for its brightness
    (lambda f, r: 60 * (0.3 / f) * _glow(r), 0),                            # clouds that do not follow the brightness
    (lambda f, r: 60 * f * np.exp(-(r / 60) ** 2) * (f in (1.0, 0.6)), 0),  # two nebulae with a star in the middle
    (lambda f, r: 60 * f * (r > 150) * (r < 250), 0),                       # shells
    (lambda f, r: 9000 * f * _glow(r), 0),                                  # brighter than the star itself could make
])
def test_only_what_follows_the_brightness_is_glow(light, taken):
    yy, xx = np.mgrid[0:BIG_H, 0:BIG_W]
    rng = np.random.default_rng(2)
    green, m = rng.normal(0, 5, (BIG_H, BIG_W)), rng.normal(0, 3, (BIG_H, BIG_W))
    truth = np.zeros_like(m)
    for (x, y), f in BRIGHT:
        r = np.hypot(xx - x, yy - y)
        green += 3e7 * f * (1 + (r / 8) ** 2) ** -1.5 / 402
        truth += light(f, r)
    bright = green > 40000 * 0.25
    none = np.zeros(m.shape, bool)
    r = dict(z=np.repeat(green[..., None], 3, -1), keep=~none, edge=none, bright=bright, fwhm=4.0, sky0=np.full(6, 900.0),
             curve=dict(alpha=np.log([[1], [1], [1], [.15], [.16], [.17]]), beta=np.zeros(6), t0=0.0))
    stars = g._bright_stars(r)
    assert len(stars) == len(BRIGHT)
    np.testing.assert_allclose(stars[:, 2] / stars[0, 2], [f for _, f in BRIGHT], rtol=0.1)
    model, n = g.star_glow(r, (m + truth).astype(np.float32), np.array([0, 1, .6, 0, 1, .9]), stars)
    assert n == taken
    if taken:
        far = np.min([np.hypot(xx - x, yy - y) for (x, y), _ in BRIGHT], axis=0) > 45
        assert np.abs(model - truth)[far].max() < 0.2 * truth[far].max() and np.abs((model - truth)[far]).mean() < 0.35 * truth[far].mean()
    else:
        assert not model.any()


# ── which filter a stack was taken through ───────────────────────────────────

def test_a_stack_says_which_filter_it_had(stacks, tmp_path):
    """The header says 'Clear' for both, as the Origin's do."""
    assert g.stack_kind(stacks[0])[0] == 'none'
    kind, spread = g.stack_kind(stacks[1])
    assert kind == 'narrowband' and spread < g.MIN_COLOUR_SPREAD
    named = str(tmp_path / 'named.fits')
    img, hd = g.load_stack(stacks[0])
    hd['FILTER'] = 'Duo-Band'
    write_fits(fits.PrimaryHDU(np.moveaxis(img, -1, 0), header=hd), named)
    assert g.stack_kind(named)[0] == 'narrowband'                   # a header that names one is believed


def test_nebula_filling_the_frame_is_not_sky():
    yy, xx = np.mgrid[0:720, 0:960]
    glow = 300 * np.exp(-((xx - 480) ** 2 + (yy - 360) ** 2) / (2 * 210 ** 2))
    a = (1000 + glow + np.random.default_rng(1).normal(0, 5, glow.shape)).astype(np.float32)
    keep = np.ones(a.shape, bool)
    assert np.median(g.sky_surface(a, keep, 1)[0]) > 1030               # a plain fit takes the nebula for sky
    assert np.median(g.sky_level(a, keep, 1)) == pytest.approx(1000, abs=15)


@pytest.mark.parametrize('gas, ripple', [(0.007, 0.0), (0.0, 0.007)])
def test_faint_smooth_gas_needs_a_flat_sky(gas, ripple):
    """A glow of 0.7% of the sky is gas over a flat sky (the Rosette's oxygen came out in hard-edged patches);
    a sky uneven by as much is not."""
    h, w, sky = 900, 1200, 1000.0
    yy, xx = np.mgrid[0:h, 0:w]
    glow = gas * sky * np.exp(-((xx - 350) ** 2 + (yy - 450) ** 2) / (2 * 130 ** 2))
    m = glow + ripple * sky * np.sin(xx / 60) * np.sin(yy / 60) + np.random.default_rng(1).normal(0, 1.5, (h, w))
    none = np.zeros((h, w), bool)
    r = dict(keep=~none, bad=none, edge=none, S=np.zeros((h, w), np.float32), fwhm=3.0, x=np.array([900.0]), y=np.array([700.0]),
             f=np.zeros((1, 6)), unsat=np.array([True]), sky0=np.full(6, sky))
    out = g.clean_layer(r, m.astype(np.float32), np.ones(6), 4, False)[0]
    if gas:
        assert np.corrcoef(out[::8, ::8].ravel(), glow[::8, ::8].ravel())[0, 1] > 0.95
        half = (glow > 0.45 * glow.max()) & (glow < 0.55 * glow.max())
        assert np.median(out[half]) > 0.8 * np.median(glow[half])
    else:
        assert np.abs(ndi.gaussian_filter(out, 40)).max() < 0.1 * ripple * sky


def test_sensitivity_from_the_header():
    beta = np.r_[BASE_CURVE[1], DUAL_CURVE[1]]
    a, b, c = ({'EXPTIME': 20.0, 'ISO': 200}, {'EXPTIME': 20.0, 'ISOVALUS': '500'}, {'EXPTIME': 20.0})
    want = 2.5 * g.CHANNEL_SCALE['narrowband'][1] * g.THROUGHPUT['narrowband'][1]
    assert g.line_vectors([{'hd': a}, {'hd': b}], beta)[1][4] == pytest.approx(want)
    assert g.line_vectors([{'hd': a}, {'hd': c}], beta)[1][4] == pytest.approx(want / 2.5)      # unknown: the same is assumed
    assert g.sensitivity({'ISOVALUS': '200,500'}) == 350                                       # a stack of both
    dwarf = [g.sensitivity({'ORIGIN': 'DWARFLAB', 'INSTRUME': 'DWARF mini', 'GAIN': v, 'ISOVALUS': str(v)}) for v in (0, 60)]
    assert dwarf[1] / dwarf[0] == pytest.approx(8.35, rel=0.06)                                # the camera profile's own ratio
    seestar = [g.sensitivity({'CREATOR': 'ZWO Seestar S50', 'GAIN': v}) for v in (80, 140)]
    assert seestar[1] / seestar[0] == pytest.approx(10 ** 0.3)


def test_common_shape_covers_every_star_image():
    yy, xx = np.mgrid[-14:15, -14:15]
    p = [np.exp(-xx ** 2 / (2 * a * a) - yy ** 2 / (2 * b * b)) for a, b in ((2.2, 1.4), (1.3, 1.9))]
    k, wider = g.common_shape([q / q.sum() for q in p])
    assert k == 0
    np.testing.assert_allclose(np.diag(wider), [0.0, 1.9 ** 2 - 1.4 ** 2], atol=0.05)


# ── the files, and Phase 4 ───────────────────────────────────────────────────

@pytest.fixture(scope='module')
def picture(stacks):
    """``--gas-with regular dual``: everything a run leaves."""
    base, dual, d = stacks
    out = str(d / 'both.fits')
    args = cli.parse_args(['--gas-with', base, dual, '-o', out, '--offline', '--denoiser', 'none'])
    cli.apply_post_parse_setup(args)
    assert cli._make_gas_picture([], out, args, {}) is True
    return out


def test_the_output_is_the_regular_stack_untouched(picture, stacks):
    np.testing.assert_array_equal(fits.getdata(picture), fits.getdata(stacks[0]))
    hd = fits.getheader(picture)
    assert hd['RAWSTACK'] is True and hd['GASLAYER'] is True and hd['OBJECT'] == 'Test Nebula' and hd['NFRAMES'] == 30


def test_what_lies_beside_it(picture):
    stem = picture[:-5]
    for name in ('.jpg', '_gas.jpg', '_dualband.fits', '_hydrogen.fits', '_oxygen.fits', '_config.toml'):
        assert os.path.isfile(stem + name), name
    for name in ('_hydrogen.fits', '_oxygen.fits'):          # must not pass for a stack to merge or measure
        hd = fits.getheader(stem + name)
        assert hd['RAWSTACK'] is False and fits.getdata(stem + name).shape == (H, W)
    assert _at(fits.getdata(stem + '_hydrogen.fits'), HYDROGEN) == pytest.approx(RED, rel=0.12)
    with open(stem + '_config.toml', encoding='utf-8') as f:
        settings = f.read()
    # the dual-band stack's finishing settings; background extraction comes back when the gas is switched off
    assert 'stretch = "ghs"' in settings and 'background_extraction = true' in settings
    # removing green takes the oxygen, and the gray locus turned an uncalibrated Veil blue
    assert 'scnr = false' in settings and 'photometric_calibration = false' in settings
    assert 'gas_strength = 5.0' in settings and 'x.log' not in settings and 'gas_with' not in settings


def test_the_other_half_is_not_offered_for_merging(picture, tmp_path):
    import shutil

    from src.previous_stacks import find_previous_stacks
    for name in ('.fits', '_dualband.fits'):
        shutil.copyfile(picture[:-5] + name, str(tmp_path / f'n_stacked{name}'))
    assert [os.path.basename(s['path']) for s in find_previous_stacks('Test Nebula', [str(tmp_path)])] == ['n_stacked.fits']


def _gas_args(picture, *more):
    img, hd = g.load_stack(picture)
    args = cli.parse_args(['--from-stack', picture, *more])
    args._gas = g.load_layers(picture, hd, img.shape)
    return img, args


def test_phase_4_gets_the_gas_on_a_flat_sky(picture):
    img, args = _gas_args(picture)
    before = img.copy()
    with g.finished_with_gas(img, args) as added:
        assert args.background_extraction is False           # it would take the gas for sky
        red = added[..., 0]
        assert _at(red, HYDROGEN) - np.median(red) == pytest.approx(6 * RED, rel=0.12)      # its own light plus five times that
        assert _at(red, STARLIGHT) - np.median(red) == pytest.approx(WHITE * np.exp(0.05 + 0.75 * 0.3), rel=0.15)    # unchanged
        assert abs(np.median(added[:, :60, 1]) - np.median(added[:, -60:, 1])) < 6           # the tilt of 60 is gone
    assert args.background_extraction is True
    np.testing.assert_array_equal(img, before)
    for off in (['--gas-strength', '0'], ['--skip-step', 'gas']):
        img, args = _gas_args(picture, *off)
        with g.finished_with_gas(img, args) as added:
            assert added is img and args.background_extraction is True


def test_background_extraction_comes_back_after_an_error(picture):
    img, args = _gas_args(picture)
    with pytest.raises(RuntimeError):
        with g.finished_with_gas(img, args):
            raise RuntimeError
    assert args.background_extraction is True


def test_a_galaxy_keeps_background_extraction(stacks, tmp_path):
    """Only compact gas is added to a galaxy, so the ordinary background steps finish it."""
    import shutil
    p = str(tmp_path / 'galaxy.fits')
    shutil.copyfile(stacks[0], p)
    g.save_layers(p, g.make_layers(stacks[:2], galaxy=True))
    img, hd = g.load_stack(p)
    args = cli.parse_args(['--from-stack', p])
    args._gas = g.load_layers(p, {'GASLAYER': True}, img.shape)
    with g.finished_with_gas(img, args) as added:
        assert args.background_extraction is True
        np.testing.assert_allclose(added, img + 5 * args._gas['light'])
    from src.postprocess import phase4_toggles
    assert {'gas', 'background'} <= {t['id'] for t in phase4_toggles(args)}


def test_the_unfiltered_stack_is_the_base_of_three(stacks, tmp_path):
    """A stack through a light-pollution filter joins the measurement, but the picture keeps the natural star colours."""
    kinds = {'a': 'broadband', 'b': 'narrowband', 'c': 'none'}
    for deep, base in ((3000, 'c'), (90000, 'a')):
        seconds, order = {'a': deep, 'b': 1000, 'c': 1000}, []

        def merge(paths, out, args):
            order.append(paths[0])
            raise RuntimeError
        with mock.patch.object(g, 'stack_kind', side_effect=lambda p: (kinds[p], 0.1)), \
             mock.patch('src.merge.read_merge_meta', side_effect=lambda p: {'intgtime': seconds[p], 'nframes': 9}), \
             mock.patch.object(cli, '_merge_stacks', side_effect=merge), pytest.raises(RuntimeError):
            cli._make_gas_picture(list(kinds), str(tmp_path / 'o.fits'), argparse.Namespace(gas_with=None), {})
        assert order == [base]


def test_missing_or_foreign_maps_are_left_out(picture, tmp_path, capsys):
    import shutil
    img, hd = g.load_stack(picture)
    alone = str(tmp_path / 'alone.fits')
    shutil.copyfile(picture, alone)
    assert g.load_layers(alone, hd, img.shape) is None
    assert 'cannot be used' in capsys.readouterr().out
    assert g.load_layers(picture, hd, (H, W - 1, 3)) is None
    del hd['GASLAYER']
    assert g.load_layers(picture, hd, img.shape) is None          # another run's maps under the same name


def test_colour_calibration_after_loading_reaches_the_gas(picture):
    img, hd = g.load_stack(picture)
    a, b = g.load_layers(picture, hd, img.shape), g.load_layers(picture, hd, img.shape, (2.0, 1.0, 0.5))
    for k in ('light', 'sky'):
        np.testing.assert_allclose(b[k], a[k] * np.array([2.0, 1.0, 0.5]), rtol=1e-5)


def test_strength_and_step_can_be_changed_afterwards(picture, tmp_path):
    """What the slider and the box under the finished picture do."""
    from src import postprocess as pp
    from src.models import ProcessingStats
    from src.ui_events import UIEvents
    img, args = _gas_args(picture, '--denoiser', 'none', '--skip-step', 'sky_residual')
    args._diagnostic_dir = None
    snaps = args._pp_snaps = pp.StepSnapshots()
    first = pp.postprocess_stack(img.copy(), args, [], ProcessingStats())
    kept = copy.copy(args)
    ui = UIEvents()
    ui.attach()
    ui.remember_final_preview(first, str(tmp_path / 'p.jpg'), kept)
    ui.remember_postprocess(img.copy(), kept, [], ProcessingStats(), snaps)
    steps = {s['id']: s for s in ui.postprocess_steps()}
    assert steps['gas']['strength'] == 5.0 and 'background' not in steps
    assert ui.rerun_postprocess([], 5.0) is None                                 # nothing changed
    assert kept.skip_step == ['sky_residual']
    ui.rerun_postprocess([], 10.0)
    more = ui._final_src['rgb']
    glow = [_at(im[..., 0], HYDROGEN, 5) - np.median(im[..., 0]) for im in (first, more)]
    assert glow[1] / glow[0] == pytest.approx(11 / 6, rel=0.05)                  # its own light plus 10 or 5 times that
    ui.rerun_postprocess(['gas'], 10.0)
    steps = {s['id']: s['on'] for s in ui.postprocess_steps()}
    assert steps['gas'] is False and steps['background'] is True and steps['sky_residual'] is False
    plain = cli.parse_args(['--from-stack', picture, '--denoiser', 'none', '--skip-step', 'sky_residual'])
    np.testing.assert_array_equal(ui._final_src['rgb'], pp.postprocess_stack(img.copy(), plain, [], ProcessingStats()))


# ── a folder of sessions ─────────────────────────────────────────────────────

def _folder(tmp_path, made, monkeypatch, *flags, filters=None):
    """A run over one session folder per stack in *made*, with the stacking itself replaced by a copy."""
    import shutil
    monkeypatch.setattr(cli.tempfile, 'tempdir', str(tmp_path))
    root = tmp_path / 'target'
    for i in range(len(made)):
        (root / f'night{i}').mkdir(parents=True)
    todo, out = iter(made), str(tmp_path / 'out' / 'n.fits')

    def stack_target(frames, output, args, masters, stats):
        assert args._defer_phase4                                # linear: finished once, at the end
        args.stretch, args.skip_step = 'arcsinh', ['sky_residual']      # what --auto does to the shared settings
        shutil.copyfile(next(todo), output)
        return output
    light = argparse.Namespace(header={'NAXIS1': 8, 'NAXIS2': 8, 'FILTER': 'Clear'})
    args = cli.parse_args(['-d', str(root), '-o', out, '--offline', '--denoiser', 'none', *flags])
    with mock.patch.object(cli, 'discover_frames', return_value={'light': [light] * 5, 'dark': [], 'flat': [], 'bias': []}), \
         mock.patch.object(cli, '_split_off_calibration_dirs', side_effect=lambda subdirs, *a, **k: subdirs), \
         mock.patch.object(cli, '_root_has_input_fits', return_value=False), \
         mock.patch.object(cli, 'differing_settings', return_value=[]), \
         mock.patch.object(cli, 'group_lights_by_filter', side_effect=lambda lights: {'clear': lights}), \
         mock.patch.object(cli, '_build_masters', return_value={}), \
         mock.patch.object(cli, 'stack_target', side_effect=stack_target):
        cli.process_directory(str(root), out, args)
    return out


def test_sessions_of_both_kinds_make_the_picture(stacks, tmp_path, monkeypatch):
    out = _folder(tmp_path, [stacks[1], stacks[0], stacks[0]], monkeypatch, '--gas-layers')
    hd = fits.getheader(out)
    assert hd['GASLAYER'] is True and hd['NFRAMES'] == 60                # the two regular nights, combined
    assert hd['EXPTIME'] == 10.0 and hd['ISO'] == 200 and hd['COLCAL'] is True and hd['RAWSTACK'] is True
    assert fits.getheader(out[:-5] + '_dualband.fits')['GASPART'] == 'dualband'
    with open(out[:-5] + '_config.toml', encoding='utf-8') as f:
        settings = f.read()
    assert 'stretch = "arcsinh"' in settings and 'sky_residual' in settings
    assert _at(fits.getdata(out[:-5] + '_oxygen.fits'), OXYGEN) == pytest.approx(GREEN, rel=0.12)
    left = [f for _, _, files in os.walk(str(tmp_path / 'originstack_sessions')) for f in files if f.endswith('.fits')]
    assert left == []                                                    # the per-session stacks are temporary


@pytest.mark.parametrize('which', [0, 1])
def test_without_both_kinds_the_sessions_are_combined_as_usual(stacks, tmp_path, monkeypatch, capsys, which):
    out = _folder(tmp_path, [stacks[which]] * 2, monkeypatch, '--gas-layers')
    said = capsys.readouterr().out
    assert 'No gas layers: they need a session taken ' + ('through a dual-band', 'without a narrowband')[which] in said
    assert fits.getheader(out)['NFRAMES'] == 60 and not fits.getheader(out).get('GASLAYER', False)
    assert not os.path.exists(out[:-5] + '_hydrogen.fits') and os.path.isfile(out[:-5] + '.jpg')


def test_a_finished_stack_is_the_other_half(stacks, tmp_path, monkeypatch):
    out = _folder(tmp_path, [stacks[0]], monkeypatch, '--gas-with', stacks[1])
    assert fits.getheader(out)['GASLAYER'] is True


def test_one_session_alone_is_stacked_as_usual(capsys):
    args = argparse.Namespace(gas_layers=True, gas_with=None, mosaic=False)
    with mock.patch.object(cli, '_discover', return_value={'light': []}):
        assert cli._gas_layers_apply(args, ['a'], 'o.fits') is False
    assert 'needs a second session' in capsys.readouterr().out
    assert cli._gas_layers_apply(args, ['a', 'b'], 'o.fits') is True
    assert cli._gas_layers_apply(argparse.Namespace(gas_layers=False, gas_with=None), ['a', 'b'], 'o.fits') is False


def test_given_stacks_are_checked_before_the_stacking(stacks, tmp_path):
    for given, out in (([str(tmp_path / 'gone.fits')], 'o.fits'), ([stacks[0]], stacks[0])):
        args = argparse.Namespace(gas_layers=False, gas_with=given, mosaic=False)
        with pytest.raises(SystemExit):
            cli._gas_layers_apply(args, ['a'], out)
