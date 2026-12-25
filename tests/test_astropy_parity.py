"""The app's own statistics, times, angles and period searches against astropy, which only the
tests need."""
import math

import numpy as np
import pytest

from src import astro_math, periodogram

pytest.importorskip('astropy')


# --------------------------------------------------------------------- clipped statistics

def _sky(shape, dtype, seed=0, stars=0.02, scale=30.0, level=1000.0):
    rng = np.random.default_rng(seed)
    a = rng.normal(level, scale, shape)
    hit = rng.random(shape) < stars
    a[hit] += rng.exponential(20 * scale, int(hit.sum()))
    return a.astype(dtype)


def _same(data, **kw):
    import warnings

    from astropy.stats import sigma_clipped_stats
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, median, std = sigma_clipped_stats(data, **kw)
    got = astro_math.clipped_median_std(data, **kw)
    np.testing.assert_array_equal(np.array(got), np.array([median, std]))
    assert [np.asarray(v).dtype for v in got] == [np.asarray(v).dtype for v in (median, std)]


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.uint16, np.int32, '>f4'])
@pytest.mark.parametrize('shape', [(5,), (6,), (257,), (64, 65), (301, 200), (40, 50, 3)])
def test_clipped_stats_are_bit_identical(dtype, shape):
    for seed in range(4):
        _same(_sky(shape, dtype, seed), sigma=3.0, maxiters=5)
        _same(_sky(shape, dtype, seed), sigma=2.0, maxiters=3)


def test_clipped_stats_with_missing_values():
    for seed in range(4):
        a = _sky((120, 90), np.float32, seed)
        a[::7, ::3] = np.nan
        a[3, 5], a[4, 6] = np.inf, -np.inf
        _same(a, sigma=3.0, maxiters=5)
        _same(a[:, ::2], sigma=2.5, maxiters=10)             # a view with strides


def test_clipped_stats_edge_cases():
    _same(np.full((9, 9), 3.25, np.float32))
    _same(np.array([1.0]))
    _same(np.array([1.0, 2.0], np.float32))
    _same(np.zeros((8, 8), np.float32))
    assert all(math.isnan(v) for v in astro_math.clipped_median_std(np.array([], np.float32)))
    assert all(math.isnan(v) for v in astro_math.clipped_median_std(np.full(5, np.nan)))


def test_clipped_stats_leave_the_input_alone():
    a = _sky((50, 50), np.float32)
    a[0, 0] = np.nan
    before = a.copy()
    astro_math.clipped_median_std(a)
    np.testing.assert_array_equal(a, before)


# --------------------------------------------------------------------- times

STAMPS = ['2026-12-22T04:05:06.789', '2025-10-18T00:00:00', '1999-12-31T23:59:59.5', '2050-06-01T12:00:00']


@pytest.mark.parametrize('when', STAMPS)
def test_mjd_and_besselian_year(when):
    from astropy.time import Time
    t = Time(when, scale='utc')
    assert astro_math.mjd(when) == pytest.approx(t.mjd, abs=1e-9)
    assert astro_math.besselian_year(astro_math.mjd(when)) == pytest.approx(t.byear, abs=1e-6)


def test_mjd_converts_an_offset_and_refuses_nonsense():
    assert astro_math.mjd('2026-08-31T20:40:32-0700') == astro_math.mjd('2026-09-01T03:40:32')
    assert math.isnan(astro_math.mjd('soon')) and math.isnan(astro_math.mjd(None))


def test_add_seconds():
    from astropy.time import Time, TimeDelta
    for when, s in zip(STAMPS, (0.0, 10.0, 86399.25, -3600.5)):
        want = (Time(when, scale='utc') + TimeDelta(s, format='sec')).isot
        # astropy counts the leap seconds a day boundary may hold; none was added since 2017
        assert astro_math.add_seconds(when, s) == want
    assert astro_math.add_seconds('soon', 1.0) is None


# --------------------------------------------------------------------- angles

@pytest.mark.parametrize('text', ['-05:23:28.1', '5:35:17.3', '-00:30:00', '12 30 45', '+41 16 09',
                                  '83.822', '-0.5', '10h 5m 3.2s', '10d05m03.2s', '5h35m', "-5\u00b023'28\""])
def test_parse_angle(text):
    import astropy.units as u
    from astropy.coordinates import Angle
    unit = u.hourangle if 'h' in text else u.deg
    assert astro_math.parse_angle(text) == pytest.approx(Angle(text, unit=unit).value, abs=1e-12)


@pytest.mark.parametrize('text', ['', 'north', '1:2:3:4', '5:75:00', '5.5:30:00', '5:-3:00', 'nan'])
def test_parse_angle_refuses(text):
    with pytest.raises(ValueError):
        astro_math.parse_angle(text)


def test_separation_and_angle():
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    rng = np.random.default_rng(1)
    for _ in range(50):
        ra1, dec1 = rng.uniform(0, 360), rng.uniform(-89, 89)
        ra2, dec2 = ra1 + rng.normal(0, 0.01), float(np.clip(dec1 + rng.normal(0, 0.01), -90, 90))
        a, b = SkyCoord(ra1 * u.deg, dec1 * u.deg), SkyCoord(ra2 * u.deg, dec2 * u.deg)
        sep, pa = astro_math.separation_and_angle(ra1, dec1, ra2, dec2)
        assert sep == pytest.approx(a.separation(b).deg, rel=1e-6, abs=1e-12)
        assert math.cos(math.radians(pa - a.position_angle(b).deg)) == pytest.approx(1.0, abs=1e-9)


def test_precession_is_good_to_an_arcsecond():
    import astropy.units as u
    from astropy.coordinates import FK5, SkyCoord
    from astropy.time import Time
    for jd in (2451545.0, 2461396.5, 2469807.5):
        ra, dec = np.array([0.0, 83.8, 201.3, 310.0]), np.array([-60.0, -5.4, 47.2, 88.0])
        want = SkyCoord(ra * u.deg, dec * u.deg, frame=FK5(equinox='J2000')).transform_to(
            FK5(equinox=Time(jd, format='jd')))
        got_ra, got_dec = astro_math.precess_from_j2000(ra, dec, jd)
        off = [astro_math.separation_and_angle(a, b, c, d)[0] * 3600 for a, b, c, d in
               zip(got_ra, got_dec, want.ra.deg, want.dec.deg)]
        assert max(off) < 1.0


# --------------------------------------------------------------------- period searches

def _series(n=180, period=0.21, amp=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = 61000.0 + np.sort(rng.uniform(0, 0.9, n))
    err = rng.uniform(0.01, 0.03, n)
    return t, 12.0 + amp * np.sin(2 * np.pi * t / period) + rng.normal(0, err), err


@pytest.mark.parametrize('weighted', [True, False])
def test_lomb_scargle(weighted):
    from astropy.timeseries import LombScargle
    for seed, amp in enumerate((0.05, 0.01, 0.0)):
        t, y, err = _series(amp=amp, seed=seed)
        args = (t, y, err) if weighted else (t, y)
        ours, ref = periodogram.LombScargle(*args), LombScargle(*args)
        f, p = ours.autopower(2.0, 60.0)
        rf, rp = ref.autopower(minimum_frequency=2.0, maximum_frequency=60.0, samples_per_peak=10, method='cython')
        np.testing.assert_allclose(f, rf, rtol=1e-12)
        np.testing.assert_allclose(p, rp, rtol=1e-6, atol=1e-9)
        k = int(np.argmax(p))
        np.testing.assert_allclose(ours.model_parameters(f[k]), ref.model_parameters(f[k]), atol=1e-6)
        # astropy's own method first rounds the top frequency to a grid; the formula is the same
        near = LombScargle(t - t.min(), *args[1:])
        top = near.autofrequency(minimum_frequency=2.0, maximum_frequency=60.0).max()
        for z in (p[k], 0.05, 0.3):
            assert ours.false_alarm_probability(z, top) == pytest.approx(
                float(near.false_alarm_probability(z, minimum_frequency=2.0, maximum_frequency=60.0)),
                rel=1e-6, abs=1e-12)


def test_box_least_squares():
    from astropy.timeseries import BoxLeastSquares
    for seed in range(4):
        t, _, err = _series(amp=0.0, seed=seed)
        rng = np.random.default_rng(seed + 50)
        y = 1.0 + rng.normal(0, err)
        y[np.abs((t - 61000.3) % 0.37) < 0.02] -= 0.05
        span = float(np.ptp(t))
        periods, durations = np.linspace(span / 2, span * 3, 300), np.linspace(span / 40, span / 4, 8)
        res = BoxLeastSquares(t, y, dy=err).power(periods, durations, objective='snr')
        got = periodogram.box_least_squares(t, y, err, periods, durations)
        # several periods can hold the same dip equally well: any of them will do
        assert got['depth_snr'] == pytest.approx(float(res.depth_snr.max()), rel=1e-12)
        k = int(np.flatnonzero(res.period == got['period'])[0])
        for name in ('transit_time', 'duration', 'depth', 'depth_snr'):
            assert got[name] == pytest.approx(float(getattr(res, name)[k]), rel=1e-9), name


# --------------------------------------------------------------------- catalogues

def test_catalog_reads_like_a_table():
    cat = astro_math.Catalog({'ra': [1.0, 2.0, 3.0], 'name': ['a', 'b', 'c']})
    assert cat.colnames == ['ra', 'name'] and len(cat) == 3 and 'ra' in cat and 'dec' not in cat
    assert cat['name'][0] == 'a' and [r['ra'] for r in cat] == [1.0, 2.0, 3.0]
    part = cat[np.array([True, False, True])]
    assert len(part) == 2 and list(part['name']) == ['a', 'c']
    part['mag'] = [5, 6]
    assert part[1]['mag'] == 6 and len(astro_math.Catalog({})) == 0
    with pytest.raises(ValueError):
        astro_math.Catalog({'a': [1], 'b': [1, 2]})
