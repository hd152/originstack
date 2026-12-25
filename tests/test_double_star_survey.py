"""Every catalogued pair of the field (--double-star all): catalogue, identification, the run."""
import csv
import math
import os
import types

import numpy as np
import pytest

from src import double_star_survey as dss
from tests.test_double_star import _wcs, _wcs_cards

SHAPE = (420, 420)
EPOCH_ISO = "2026-03-01T04:{:02d}:00"

WDS_TEXT = """\
<pre>
    WDS   Discovr Comp  EPOCH      #  THETA       RHO     Magnitudes Spectral
00012+1357LSC   2Aa,Ab 2014 2025    7 185  69   0.2   0.1 10.7  13.1  M0.5      +019+135          +13 5195      000113.19+135830.3
00012+1357WNO  12AB    1906 2021   34 204 204  12.7  11.5 10.66 11.12 M0.5+M1   +019+135 +018+148 +13 5195  V   000113.19+135830.3
00000-0530OCC 622      1982 1982    0  -1  -1   0.1   0.1  9.5   9.7  G5        -024-012          -06 6337      000000.08-052939.7
03485+2421HL   26AB    1885 1885    1 217 217  71.6  71.6  6.96 15.0            +018-043                    X
"""


def test_parse_wds_fixed_columns():
    c = dss.parse_wds(WDS_TEXT)
    assert list(c['comp']) == ['Aa,Ab', 'AB', '']          # the one without a precise position is out
    assert c['disc'][1] == 'WNO  12' and c['last'][1] == 2021 and c['nobs'][1] == 34
    assert (c['pa'][1], c['sep'][1], c['m2'][1]) == (204, 11.5, 11.12)
    assert (c['pmra'][1], c['pmdec'][1]) == (19, 135) and c['pmra'][2] == -24
    assert c['ra'][1] == pytest.approx(15 * (1 / 60 + 13.19 / 3600))
    assert c['dec'][2] == pytest.approx(-(5 + 29 / 60 + 39.7 / 3600))
    assert math.isnan(c['pa'][2])                           # -1: no angle


def test_catalogue_is_downloaded_once_and_an_old_copy_survives_a_failure(tmp_path, monkeypatch):
    from src import net_query
    monkeypatch.setenv('ORIGINSTACK_STAR_INDEX', str(tmp_path))
    monkeypatch.setattr(dss, '_MIN_CATALOGUE_ROWS', 2)
    calls = []
    monkeypatch.setattr(net_query, 'fetch_wds_summary', lambda **k: calls.append(1) or WDS_TEXT)
    assert len(dss.load_catalogue()['ra']) == 3 and len(dss.load_catalogue()['ra']) == 3
    assert len(calls) == 1
    os.utime(dss.cache_path(), (1, 1))

    def down(**k):
        raise OSError('no network')
    monkeypatch.setattr(net_query, 'fetch_wds_summary', down)
    assert len(dss.load_catalogue()['ra']) == 3             # stale, but better than nothing
    os.remove(dss.cache_path())
    assert dss.load_catalogue() is None
    monkeypatch.setattr(net_query, 'fetch_wds_summary', lambda **k: WDS_TEXT.splitlines()[2])
    assert dss.load_catalogue() is None                     # a cut-off file is not a catalogue


def test_identify_follows_proper_motion_and_refuses_a_missing_companion():
    pair = {'ra': 84.0, 'dec': 20.0, 'pmra': 400.0, 'pmdec': -300.0, 'pa': 90.0, 'sep': 10.0,
            'm1': 9.0, 'm2': 11.0}
    cosd = math.cos(math.radians(20.0))
    ra1, dec1 = 84.0 + 400 * 26 / 3.6e6 / cosd, 20.0 - 300 * 26 / 3.6e6
    # the primary where it is in 2026, a star left behind at the old place, the companion
    ra = np.array([84.0 - 4.5 / 3600 / cosd, ra1, ra1 + 10.2 / 3600 / cosd])
    dec = np.array([20.0, dec1, dec1])
    g = np.array([8.0, 9.0, 11.0])
    assert dss.identify(pair, ra, dec, g, 2026.0) == (1, 2)
    assert dss.identify(dict(pair, pa=0.0), ra, dec, g, 2026.0) is None


def _field(rng, wcs, pairs, n_single=70):
    """Star list (x, y, flux) of WDS pairs, well separated ordinary pairs and singles."""
    from src.astro_math import separation_and_angle  # noqa: F401  (same convention as the module)
    grid = [(x, y) for y in range(45, SHAPE[0] - 40, 42) for x in range(45, SHAPE[1] - 40, 42)]
    rng.shuffle(grid)
    stars = []
    for (pa, sep, f1, f2) in pairs:
        x, y = grid.pop()
        ra, dec = (float(v[0]) for v in wcs.all_pix2world([x], [y], 0))
        t = math.radians(pa)
        ra2 = ra + sep * math.sin(t) / 3600 / math.cos(math.radians(dec))
        x2, y2 = wcs.all_world2pix([ra2], [dec + sep * math.cos(t) / 3600], 0)
        stars += [(x, y, f1), (float(x2[0]), float(y2[0]), f2)]
    for k, (x, y) in enumerate(grid[:n_single]):
        f = float(10 ** rng.uniform(3.9, 4.7))
        stars.append((x + rng.uniform(-1, 1), y + rng.uniform(-1, 1), f))
        if k % 3 == 0:                                      # the control pairs
            a = rng.uniform(0, 2 * math.pi)
            stars.append((x + 13 * math.cos(a), y + 13 * math.sin(a), 0.5 * f))
    return stars


def _render(stars, rng, noise=4.0, ceiling=None, sigma=1.6):
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]].astype(np.float32)
    img = np.full(SHAPE, 200.0, np.float32)
    for x, y, f in stars:
        a, b = max(0, int(y) - 12), max(0, int(x) - 12)
        s = np.s_[a:int(y) + 13, b:int(x) + 13]
        img[s] += f / (2 * math.pi * sigma ** 2) * np.exp(
            -((xx[s] - x) ** 2 + (yy[s] - y) ** 2) / (2 * sigma ** 2))
    if ceiling:
        img = np.minimum(img, ceiling)
    return img + rng.normal(0, noise, SHAPE).astype(np.float32)


@pytest.fixture
def survey(tmp_path, monkeypatch):
    rng = np.random.default_rng(11)
    wcs = _wcs(SHAPE, 20.0)
    pairs = [(30.0, 9.0, 60000, 30000), (200.0, 14.0, 40000, 12000), (310.0, 20.0, 50000, 25000),
             (75.0, 9.0, 4.0e6, 30000), (120.0, 4.0, 40000, 20000)]
    stars = _field(rng, wcs, pairs)
    # enough other bright stars at the ceiling for the clipping level to show
    stars += [(x, 20.0, 4.0e6) for x in (60.0, 150.0, 240.0, 330.0, 390.0)]
    xy = np.array([s[:2] for s in stars])
    ra, dec = (np.asarray(v, float) for v in wcs.all_pix2world(xy[:, 0], xy[:, 1], 0))
    g = 25.0 - 2.5 * np.log10([s[2] for s in stars])
    cat = {'wds': np.array([f'0536{k}+2000' for k in range(6)]),
           'disc': np.array(['STF   1'] * 6), 'comp': np.array(['AB'] * 6),
           'last': np.array([1998., 2020., 2015., 2020., 2020., 1901.]), 'nobs': np.full(6, 3.),
           'pa': np.array([31., 200., 309., 75., 120., 45.]),
           'sep': np.array([9.2, 14.0, 19.8, 9.0, 4.0, 12.0]),
           'm1': np.full(6, 10.), 'm2': np.full(6, 12.), 'pmra': np.zeros(6), 'pmdec': np.zeros(6),
           'ra': np.append(ra[[0, 2, 4, 6, 8]], ra[-1] + 0.02),
           'dec': np.append(dec[[0, 2, 4, 6, 8]], dec[-1] + 0.02)}
    monkeypatch.setattr(dss, 'load_catalogue', lambda: cat)
    monkeypatch.setattr(dss, '_gaia', lambda *a: (ra, dec, g))
    frames = [np.repeat(_render(stars, rng, ceiling=30000)[..., None], 3, axis=2) for _ in range(9)]
    final = [types.SimpleNamespace(path=f"l{i}.fits", header={"DATE-OBS": EPOCH_ISO.format(i)})
             for i in range(9)]
    args = types.SimpleNamespace(double_star='all', double_star_max_sep=30.0,
                                 _stack_wcs=_wcs_cards(SHAPE, 20.0))
    out = str(tmp_path / 'field.fits')
    s = dss.run_survey(final, list(range(9)), frames, [(0.0, 0.0)] * 9, [None] * 9, None,
                       (0, SHAPE[0], 0, SHAPE[1]), np.mean(frames, axis=0), None, args, out)
    return s, tmp_path / 'field_double_stars.csv'


def test_survey_measures_the_pairs_and_says_why_not(survey):
    s, path = survey
    rows = {r['wds']: r for r in csv.DictReader(open(path, encoding='utf-8'))}
    for k, (pa, sep, dm) in {0: (30.0, 9.0, 0.753), 1: (200.0, 14.0, 1.307), 2: (310.0, 20.0, 0.753)}.items():
        r = rows[f'0536{k}+2000']
        assert r['status'] == 'measured', r
        assert float(r['sep_arcsec']) == pytest.approx(sep, abs=0.05)
        assert float(r['pa_deg']) == pytest.approx(pa, abs=0.4)
        assert float(r['delta_mag']) == pytest.approx(dm, abs=0.03)
        assert abs(float(r['sep_arcsec']) - sep) < 4 * float(r['sep_err_arcsec'])
    assert rows['05363+2000']['status'] == 'overexposed'
    assert '05364+2000' not in rows and s['n_close'] == 1
    assert rows.get('05365+2000', {'status': 'not found in Gaia'})['status'] == 'not found in Gaia'
    assert s['measured_systematic'] and s['systematic_arcsec'] < 0.05
    text = dss.format_summary(s)
    assert '3 measured' in text and 'not measured for 10 years' in text and '1 overexposed' in text


def test_a_third_star_is_left_out_of_the_fit_or_refuses_the_pair():
    from scipy.spatial import cKDTree
    xy = np.array([[50., 50.], [60., 50.], [55., 62.], [200., 200.], [210., 200.], [213., 203.]])
    g = np.array([10., 11., 11., 10., 11., 12.])
    tree = cKDTree(xy)
    discs, blend = dss._others(0, 1, xy, g, tree, 3.5)
    assert len(discs) == 1 and not blend
    assert dss._others(3, 4, xy, g, tree, 3.5)[1]


def test_without_a_time_nothing_is_measured(capsys):
    args = types.SimpleNamespace(double_star='all', _stack_wcs=_wcs_cards((60, 60)))
    f = [types.SimpleNamespace(path='a.fits', header={})]
    assert dss.run_survey(f, [0], [None], [None], [None], None, (0, 60, 0, 60),
                          np.zeros((60, 60, 3), np.float32), None, args, 'x.fits') is None
    assert 'no time' in capsys.readouterr().out


def test_star_width_is_the_width_at_half_maximum_despite_wings():
    yy, xx = np.indices((400, 400)).astype(float)
    img = np.full((400, 400), 100.0)
    x, y = (v.ravel() for v in np.meshgrid(np.arange(40.0, 380, 60) + 0.3, np.arange(40.0, 380, 60) - 0.2))
    for a, b in zip(x, y):                           # Moffat, beta 2: wide wings; FWHM 4
        img += 1000.0 * (1 + ((xx - a) ** 2 + (yy - b) ** 2) / (4.0 / (2 * np.sqrt(np.sqrt(2) - 1))) ** 2) ** -2
    assert dss.star_width(img, x, y, np.ones(len(x))) == pytest.approx(4.0, abs=0.5)
    assert dss.star_width(img, x[:5], y[:5], np.ones(5)) is None
