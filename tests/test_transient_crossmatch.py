"""Catalogue labels for --transient-detect candidates (src/transient_crossmatch.py).

The catalogues are mocked (the suite never reaches the network); what is asserted is the
logic that decides a label: which catalogue wins, which epoch an asteroid is looked up in,
when 'none' may be claimed, and that the labels reach the CSV without costing it.
"""
import csv
import math
from datetime import datetime

import numpy as np
import pytest

from src import transient_crossmatch as tx
from src.difference_imaging import Transient

SCALE = 1.5  # arcsec/px


def _wcs(shape=(220, 240), ra=120.0, dec=30.0, scale=SCALE):
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [shape[1] / 2 + 1, shape[0] / 2 + 1]
    w.wcs.cdelt = [-scale / 3600.0, scale / 3600.0]
    return w


def _radec(wcs, x, y):
    ra, dec = wcs.all_pix2world(x, y, 0)
    return float(ra), float(dec)


# ---------------------------------------------------------------------------
# Epoch times
# ---------------------------------------------------------------------------

class TestEpochTimes:
    def test_span_is_first_start_to_last_end_in_utc(self):
        h = {'DATEFRST': '2026-03-14T21:00:00', 'DATELAST': '2026-03-14T23:00:00',
             'TIMEZONE': '-0700', 'EXPTIME': 10.0}
        start, end = tx.epoch_span_utc(h)
        assert start == datetime(2026, 3, 15, 4, 0, 0)
        assert end == datetime(2026, 3, 15, 6, 0, 10)

    def test_mid_time_and_half_span(self):
        from src.field_check import julian_date
        h = {'DATEFRST': '2026-03-15T04:00:00', 'DATELAST': '2026-03-15T06:00:00'}
        jd, half_h, why = tx.epoch_mid_jd(h)
        assert why == ''
        assert jd == pytest.approx(julian_date(datetime(2026, 3, 15, 5, 0, 0)))
        assert half_h == pytest.approx(1.0)

    def test_date_obs_alone_is_one_exposure(self):
        start, end = tx.epoch_span_utc({'DATE-OBS': '2026-03-15T04:00:00', 'EXPTIME': 30})
        assert (end - start).total_seconds() == 30

    def test_a_merged_many_night_stack_has_no_one_time(self):
        h = {'DATEFRST': '2026-03-01T04:00:00', 'DATELAST': '2026-03-15T06:00:00'}
        jd, _, why = tx.epoch_mid_jd(h)
        assert jd is None and 'merged' in why

    def test_no_date_no_time(self):
        assert tx.epoch_mid_jd({})[0] is None
        assert tx.epoch_mid_jd(None)[0] is None


# ---------------------------------------------------------------------------
# classify
# ---------------------------------------------------------------------------

def _gaia(*stars):
    return (np.array([[x, y] for x, y, _ in stars], float), np.array([g for *_, g in stars]))


class TestClassify:
    def test_without_gaia_nothing_can_be_called_none(self):
        m = tx.classify(np.array([[10.0, 10.0]]), ['brightening'], SCALE, gaia=None,
                        vsx=(np.zeros((0, 2)), []))
        assert m[0]['label'] == 'unchecked'

    def test_no_counterpart_is_none(self):
        m = tx.classify(np.array([[10.0, 10.0]]), ['brightening'], SCALE,
                        gaia=_gaia((100.0, 100.0, 16.0)))
        assert m[0]['label'] == 'none'
        assert m[0]['sep_arcsec'] is None

    def test_a_gaia_star_under_the_candidate(self):
        m = tx.classify(np.array([[50.0, 50.0]]), ['fading'], SCALE,
                        gaia=_gaia((51.0, 50.5, 17.2)))
        assert m[0]['label'] == 'star'
        assert m[0]['gaia_g'] == pytest.approx(17.2)
        assert m[0]['sep_arcsec'] == pytest.approx(math.hypot(1.0, 0.5) * SCALE, abs=0.01)

    def test_star_radius_is_pixels_or_arcsec_whichever_is_wider(self):
        # 2.5 px at 1.5"/px (3.75") beats the 2" floor: 3 px off is not on the star
        m = tx.classify(np.array([[50.0, 50.0]]), ['fading'], SCALE,
                        gaia=_gaia((53.0, 50.0, 17.0)))
        assert m[0]['label'] == 'none'
        # at 0.5"/px the 2" floor is 4 px
        m = tx.classify(np.array([[50.0, 50.0]]), ['fading'], 0.5,
                        gaia=_gaia((53.0, 50.0, 17.0)))
        assert m[0]['label'] == 'star'

    def test_bright_star_reach_grows_with_brightness(self):
        assert tx.bright_reach_px(np.array([12.0]))[0] == pytest.approx(tx.BRIGHT_REACH_PX)
        assert tx.bright_reach_px(np.array([10.0]))[0] > tx.bright_reach_px(np.array([11.0]))[0]
        assert tx.bright_reach_px(np.array([0.0]))[0] == tx.BRIGHT_REACH_MAX_PX
        g = _gaia((100.0, 100.0, 9.0))
        near = tx.classify(np.array([[130.0, 100.0]]), ['brightening'], SCALE, gaia=g)
        far = tx.classify(np.array([[100.0, 160.0]]), ['brightening'], SCALE, gaia=g)
        assert near[0]['label'] == 'bright_star' and near[0]['gaia_g'] == pytest.approx(9.0)
        assert far[0]['label'] == 'none'

    def test_a_faint_neighbour_is_not_a_halo(self):
        m = tx.classify(np.array([[110.0, 100.0]]), ['brightening'], SCALE,
                        gaia=_gaia((100.0, 100.0, 14.0)))
        assert m[0]['label'] == 'none'

    def test_on_a_star_beats_by_a_bright_star(self):
        m = tx.classify(np.array([[130.0, 100.0]]), ['brightening'], SCALE,
                        gaia=_gaia((100.0, 100.0, 8.0), (130.5, 100.0, 15.0)))
        assert m[0]['label'] == 'star' and m[0]['gaia_g'] == pytest.approx(15.0)

    def test_a_vsx_variable_beats_a_plain_star(self):
        m = tx.classify(np.array([[50.0, 50.0]]), ['brightening'], SCALE,
                        gaia=_gaia((50.5, 50.0, 13.1)),
                        vsx=(np.array([[50.4, 50.1]]), ['V0123 Her (EA)']))
        assert m[0]['label'] == 'variable'
        assert m[0]['name'] == 'V0123 Her (EA)'
        assert m[0]['gaia_g'] == pytest.approx(13.1)

    def test_an_asteroid_is_matched_in_the_epoch_the_change_points_to(self):
        obj = [{'x': 80.0, 'y': 80.0, 'name': '(433) Eros', 'reach_px': 10.0}]
        xy = np.array([[82.0, 81.0], [82.0, 81.0]])
        kinds = ['brightening', 'fading']
        new_only = tx.classify(xy, kinds, SCALE, gaia=_gaia(), sso_new=obj)
        assert [m['label'] for m in new_only] == ['asteroid', 'none']
        ref_only = tx.classify(xy, kinds, SCALE, gaia=_gaia(), sso_ref=obj)
        assert [m['label'] for m in ref_only] == ['none', 'asteroid']
        assert ref_only[1]['name'] == '(433) Eros'

    def test_an_asteroid_beats_the_star_it_passes(self):
        obj = [{'x': 80.0, 'y': 80.0, 'name': 'Ceres', 'reach_px': 10.0}]
        m = tx.classify(np.array([[80.0, 80.0]]), ['brightening'], SCALE,
                        gaia=_gaia((80.5, 80.0, 18.0)), sso_new=obj)
        assert m[0]['label'] == 'asteroid'

    def test_asteroid_reach_is_per_object(self):
        objs = [{'x': 50.0, 'y': 50.0, 'name': 'slow', 'reach_px': 5.0},
                {'x': 150.0, 'y': 50.0, 'name': 'fast', 'reach_px': 40.0}]
        m = tx.classify(np.array([[60.0, 50.0], [180.0, 50.0]]), ['brightening'] * 2, SCALE,
                        gaia=_gaia(), sso_new=objs)
        assert [x['label'] for x in m] == ['none', 'asteroid']

    def test_no_candidates(self):
        assert tx.classify(np.zeros((0, 2)), [], SCALE, gaia=_gaia()) == []

    def test_summary_line_counts(self):
        ms = [{'label': 'star'}, {'label': 'star'}, {'label': 'none'}, {'label': 'asteroid'}]
        line = tx.summary_line(ms)
        assert line == '1 known asteroid, 2 on a Gaia star, 1 no catalogue counterpart'


# ---------------------------------------------------------------------------
# crossmatch (catalogues mocked)
# ---------------------------------------------------------------------------

def _Table(**cols):
    from astropy.table import Table
    return Table(cols)


@pytest.fixture
def catalogues(monkeypatch):
    """Mock Gaia, VSX and SkyBoT; returns a dict the test fills and a log of SkyBoT epochs."""
    from src import field_check, net_query
    state = {'gaia': None, 'gaia_complete': 20.7, 'vsx': None, 'skybot': {}, 'epochs': []}

    def _gaia_deep(ra0, dec0, radius):
        return None if state['gaia'] is None else (state['gaia'], state['gaia_complete'])

    def _vsx(ra0, dec0, radius):
        return state['vsx']

    def _skybot(ra, dec, radius, jd, timeout=60.0):
        state['epochs'].append(round(jd, 4))
        if state['skybot'] is None:      # the query failed
            return None
        return state['skybot'].get(round(jd, 4), [])

    monkeypatch.setattr(field_check, '_gaia_deep', _gaia_deep)
    monkeypatch.setattr(field_check, '_vsx', _vsx)
    monkeypatch.setattr(net_query, 'skybot_cone_search', _skybot)
    return state


NEW_H = {'DATEFRST': '2026-03-15T04:00:00', 'DATELAST': '2026-03-15T06:00:00'}
REF_H = {'DATEFRST': '2026-02-10T04:00:00', 'DATELAST': '2026-02-10T06:00:00'}


def _jd(h):
    return round(tx.epoch_mid_jd(h)[0], 4)


class TestCrossmatch:
    def test_labels_from_every_catalogue(self, catalogues):
        w = _wcs()
        s_ra, s_dec = _radec(w, 40.0, 40.0)
        v_ra, v_dec = _radec(w, 100.0, 100.0)
        a_ra, a_dec = _radec(w, 200.0, 150.0)
        catalogues['gaia'] = _Table(ra=np.array([s_ra, v_ra]), dec=np.array([s_dec, v_dec]),
                                    phot_g_mean_mag=np.array([16.0, 13.0]))
        catalogues['vsx'] = _Table(RAJ2000=np.array([v_ra]), DEJ2000=np.array([v_dec]),
                                   Name=np.array(['RR Lyr']), Type=np.array(['RRAB']))
        catalogues['skybot'] = {_jd(NEW_H): [{'ra': a_ra, 'dec': a_dec, 'name': 'Vesta',
                                              'number': '4', 'dra_arcsec_h': 30.0,
                                              'ddec_arcsec_h': 0.0}]}
        ts = [Transient(40.0, 40.0, 9.0, 'fading'), Transient(100.0, 100.0, 8.0, 'brightening'),
              Transient(150.0, 200.0, 12.0, 'brightening'), Transient(10.0, 10.0, 6.0, 'brightening')]
        matches, notes = tx.crossmatch(ts, w, (220, 240), NEW_H, REF_H)
        assert [m['label'] for m in matches] == ['star', 'variable', 'asteroid', 'none']
        assert matches[1]['name'] == 'RR Lyr (RRAB)'
        assert matches[2]['name'] == '(4) Vesta'
        assert notes == []
        assert sorted(catalogues['epochs']) == sorted([_jd(NEW_H), _jd(REF_H)])

    def test_a_trail_widens_the_asteroid_match(self, catalogues):
        """30"/h over a 2 h session at 1.5"/px: (15 + 30) / 1.5 = 30 px of reach."""
        w = _wcs()
        catalogues['gaia'] = _Table(ra=np.array([]), dec=np.array([]), phot_g_mean_mag=np.array([]))
        ra, dec = _radec(w, 100.0, 100.0)
        catalogues['skybot'] = {_jd(NEW_H): [{'ra': ra, 'dec': dec, 'name': 'Pallas',
                                              'number': None, 'dra_arcsec_h': 30.0,
                                              'ddec_arcsec_h': 0.0}]}
        ts = [Transient(100.0, 125.0, 9.0, 'brightening'), Transient(100.0, 135.0, 9.0, 'brightening')]
        matches, _ = tx.crossmatch(ts, w, (220, 240), NEW_H, REF_H)
        assert [m['label'] for m in matches] == ['asteroid', 'none']
        assert matches[0]['name'] == 'Pallas'

    def test_offline_everything_is_unchecked_and_said(self, catalogues):
        catalogues['skybot'] = None
        matches, notes = tx.crossmatch([Transient(50.0, 50.0, 9.0, 'brightening')], _wcs(),
                                       (220, 240), NEW_H, REF_H)
        assert matches[0]['label'] == 'unchecked'
        joined = ' | '.join(notes)
        assert 'Gaia could not be queried' in joined
        assert 'VSX' in joined
        assert 'known asteroids in this stack not checked' in joined
        assert 'known asteroids in the reference not checked' in joined

    def test_a_merged_reference_skips_its_asteroids_only(self, catalogues):
        catalogues['gaia'] = _Table(ra=np.array([]), dec=np.array([]), phot_g_mean_mag=np.array([]))
        merged = {'DATEFRST': '2026-01-01T04:00:00', 'DATELAST': '2026-02-10T06:00:00'}
        _, notes = tx.crossmatch([Transient(50.0, 50.0, 9.0, 'fading')], _wcs(), (220, 240),
                                 NEW_H, merged)
        assert catalogues['epochs'] == [_jd(NEW_H)]
        assert any('reference not checked' in n and 'merged' in n for n in notes)

    def test_a_shallow_gaia_list_is_disclosed(self, catalogues):
        catalogues['gaia'] = _Table(ra=np.array([]), dec=np.array([]), phot_g_mean_mag=np.array([]))
        catalogues['gaia_complete'] = 18.4
        _, notes = tx.crossmatch([Transient(50.0, 50.0, 9.0, 'fading')], _wcs(), (220, 240),
                                 NEW_H, REF_H)
        assert any('G 18.4' in n for n in notes)

    def test_no_wcs(self, catalogues):
        matches, notes = tx.crossmatch([Transient(1.0, 1.0, 9.0, 'fading')], None, (10, 10),
                                       NEW_H, REF_H)
        assert matches is None and notes


# ---------------------------------------------------------------------------
# Through run_transient_detection
# ---------------------------------------------------------------------------

def _field(stars, shape, fwhm, seed):
    from scipy.ndimage import gaussian_filter
    img = np.zeros(shape)
    for y, x, f in stars:
        img[int(y), int(x)] += f
    img = gaussian_filter(img, fwhm / 2.355)
    return img + np.random.default_rng(seed).normal(0.0, 1.0, shape)


def _pair(tmp_path, transient):
    from astropy.io import fits
    rng = np.random.default_rng(7)
    shape = (220, 240)
    stars = []
    while len(stars) < 40:
        y, x = rng.uniform(25, 195), rng.uniform(25, 215)
        if all(math.hypot(y - a, x - b) > 20 for a, b, _ in stars):
            stars.append((y, x, float(rng.uniform(3000, 12000))))
    ref = _field(stars, shape, 3.4, 50)
    new = _field(stars + [transient], shape, 2.8, 51)
    ref_path = tmp_path / 'ref.fits'
    hdu = fits.PrimaryHDU(np.repeat(ref[None].astype(np.float32), 3, axis=0))
    hdu.header['RAWSTACK'] = True
    for k, v in REF_H.items():
        hdu.header[k] = v
    hdu.writeto(ref_path)
    return np.repeat(new[:, :, None].astype(np.float32), 3, axis=2), str(ref_path), stars


def _rows(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


class TestThroughTransientDetection:
    def test_catalogue_columns_in_the_csv(self, tmp_path, catalogues):
        from src.difference_imaging import run_transient_detection
        ty, tx_ = 110.0, 120.0
        new, ref_path, _stars = _pair(tmp_path, (ty, tx_, 14000.0))
        w = _wcs()
        ra, dec = _radec(w, tx_, ty)
        catalogues['gaia'] = _Table(ra=np.array([]), dec=np.array([]), phot_g_mean_mag=np.array([]))
        catalogues['skybot'] = {_jd(NEW_H): [{'ra': ra, 'dec': dec, 'name': 'Juno', 'number': '3',
                                              'dra_arcsec_h': 0.0, 'ddec_arcsec_h': 0.0}]}
        out = str(tmp_path / 'new.fits')
        summary = run_transient_detection(new, ref_path, out, wcs=w, header=NEW_H)
        best = max(summary['transients'], key=lambda t: t.significance)
        assert best.catalog['label'] == 'asteroid' and best.catalog['name'] == '(3) Juno'
        rows = _rows(out.replace('.fits', '_transients.csv'))
        assert {'catalog_match', 'catalog_name', 'catalog_sep_arcsec', 'gaia_g'} <= set(rows[0])
        assert '(3) Juno' in [r['catalog_name'] for r in rows]

    def test_crossmatch_off_or_no_wcs_keeps_the_old_csv(self, tmp_path, catalogues):
        from src.difference_imaging import run_transient_detection
        new, ref_path, _ = _pair(tmp_path, (110.0, 120.0, 14000.0))
        out = str(tmp_path / 'new.fits')
        run_transient_detection(new, ref_path, out, wcs=_wcs(), header=NEW_H, crossmatch=False)
        assert 'catalog_match' not in _rows(out.replace('.fits', '_transients.csv'))[0]
        run_transient_detection(new, ref_path, out)
        assert 'catalog_match' not in _rows(out.replace('.fits', '_transients.csv'))[0]
        assert catalogues['epochs'] == []

    def test_a_failing_crossmatch_does_not_cost_the_catalogue(self, tmp_path, monkeypatch, capsys):
        from src.difference_imaging import run_transient_detection

        def _boom(*a, **k):
            raise RuntimeError('catalogue service fell over')
        monkeypatch.setattr(tx, 'crossmatch', _boom)
        new, ref_path, _ = _pair(tmp_path, (110.0, 120.0, 14000.0))
        out = str(tmp_path / 'new.fits')
        summary = run_transient_detection(new, ref_path, out, wcs=_wcs(), header=NEW_H)
        assert summary is not None and summary['transients']
        assert 'cross-match failed' in capsys.readouterr().out
        assert _rows(out.replace('.fits', '_transients.csv'))
