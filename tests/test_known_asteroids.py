"""Known asteroids measured along their predicted paths (src/known_asteroids.py)."""
import argparse
import json
import math
import threading
from datetime import datetime, timedelta

import numpy as np
import pytest

from src import field_check as fc
from src import known_asteroids as ka
from src import net_query
from src.models import RunCancelled
from src.photometry_core import _celestial_wcs
from src.session_info import SessionInfo
from tests.test_field_check import _star, _synthetic_field

EPOCH = datetime(2026, 3, 20, 4, 30)
SCALE = 1.5


def _obj(ra=180.0, dec=30.0, v=15.0, dra=-32.0, ddec=17.0, dist=None, **k):
    return dict({'number': '1658', 'name': 'Innes', 'class': 'MB>Middle', 'ra': ra, 'dec': dec,
                 'v_mag': v, 'err_arcsec': 0.01, 'dra_arcsec_h': dra, 'ddec_arcsec_h': ddec,
                 'dist_au': dist}, **k)


# -- positions ---------------------------------------------------------------

def test_position_moves_at_the_catalogue_rates():
    ra, dec = ka.position(_obj(dec=60.0, dra=36.0, ddec=-18.0), EPOCH, EPOCH + timedelta(hours=2), None)
    assert (ra - 180.0) * math.cos(math.radians(dec)) * 3600 == pytest.approx(72.0, abs=0.02)
    assert (dec - 60.0) * 3600 == pytest.approx(-36.0, abs=1e-6)


def test_parallax_is_zero_overhead_and_8_8_arcsec_at_the_horizon():
    from src.observing_geometry import gmst_deg
    lst = gmst_deg(fc.julian_date(EPOCH)) % 360.0          # at longitude 0
    up = _obj(ra=lst, dec=40.0, dist=1.0)
    ra, dec = ka.position(up, EPOCH, EPOCH, (40.0, 0.0))
    assert abs(ra - up['ra']) * 3600 < 1e-3 and abs(dec - 40.0) * 3600 < 1e-3
    west = _obj(ra=(lst - 90.0) % 360.0, dec=0.0, dist=0.5)    # setting, seen from the equator
    ra, dec = ka.position(west, EPOCH, EPOCH, (0.0, 0.0))
    shift = ((ra - west['ra'] + 180) % 360 - 180) * 3600
    assert shift == pytest.approx(-2 * 8.794, abs=0.02)       # pushed down, towards the west
    # no site or no distance: the geocentric position
    assert ka.position(west, EPOCH, EPOCH, None)[0] == pytest.approx(west['ra'])


def test_parallax_matches_astropy():
    coord = pytest.importorskip('astropy.coordinates')
    import astropy.units as u
    from astropy.time import Time
    from astropy.utils import iers
    with iers.conf.set_temp('auto_download', False), iers.conf.set_temp('iers_degraded_accuracy', 'ignore'):
        t = Time(EPOCH)
        loc = coord.EarthLocation.from_geodetic(11.6 * u.deg, 48.1 * u.deg)
        o = _obj(ra=190.0, dec=-11.6, dist=1.255)
        sc = coord.SkyCoord(190.0 * u.deg, -11.6 * u.deg, distance=1.255 * u.au)
        site = loc.get_gcrs(t).cartesian.xyz.to(u.au).value
    v = sc.cartesian.xyz.to(u.au).value - site
    ra = math.degrees(math.atan2(v[1], v[0])) % 360
    dec = math.degrees(math.asin(v[2] / np.linalg.norm(v)))
    got = ka.position(o, EPOCH, EPOCH, (48.1, 11.6))
    # one Earth radius and a round Earth in the frame of date: good to a few hundredths of an arcsec
    assert abs(got[0] - ra) * 3600 < 0.06 and abs(got[1] - dec) * 3600 < 0.06


def test_observing_site_ignores_an_unset_position():
    def site(**k):
        return ka.observing_site(argparse.Namespace(_session_info=SessionInfo(**k)))
    assert site(latitude=48.1, longitude=11.6) == (48.1, 11.6)
    assert site(latitude=0.0, longitude=0.0) is None and site() is None
    assert ka.observing_site(argparse.Namespace()) is None


# -- the background query ----------------------------------------------------

class _Light:
    def __init__(self, t):
        self.header, self.path, self.metrics = {'DATE-OBS': t, 'EXPTIME': 20.0}, 'x', {}


def test_query_is_made_in_the_background_and_read_later(monkeypatch):
    asked = {}

    def cone(ra, dec, radius, jd, timeout=60.0):
        asked.update(ra=ra, dec=dec, radius=radius, jd=jd)
        return [_obj()]
    monkeypatch.setattr(net_query, 'skybot_cone_search', cone)
    monkeypatch.setattr('src.prefetch.field_from_session', lambda a, f: (180.0, 30.0, 0.7))
    monkeypatch.setattr(net_query, 'is_offline', lambda: False)
    args = argparse.Namespace()
    ka.start(args, [_Light('2026-03-20T04:00:00'), _Light('2026-03-20T05:00:00')])
    epoch, objs = ka.result(args, 10.0)
    assert epoch == EPOCH and objs[0]['name'] == 'Innes'
    assert asked['jd'] == pytest.approx(fc.julian_date(EPOCH)) and asked['radius'] > 0.7


def test_no_query_offline_and_no_endless_wait(monkeypatch):
    args = argparse.Namespace(offline=True)
    ka.start(args, [_Light('2026-03-20T04:00:00')])
    assert args._asteroid_query is None and ka.result(args, 5.0) is None
    slow = argparse.Namespace(_asteroid_query={'epoch': EPOCH, 'objects': None,
                                               'done': threading.Event()})
    assert ka.result(slow, 0.6) is None
    slow._cancel_event = threading.Event()
    slow._cancel_event.set()
    with pytest.raises(RunCancelled):
        ka.result(slow, 30.0)


# -- measuring ---------------------------------------------------------------

N, SPAN_H = 45, 0.75


def _session(monkeypatch, objs, moving=True, amp=1.0, seed=1):
    """A synthetic session on ``_synthetic_field``'s stars with one asteroid (V 15) on, or fixed
    at the middle of, the path of objs[0]: (stack, header, args, final, prediction x, y)."""
    img, hdr, args, _f, _faded, _nx, _ny = _synthetic_field(monkeypatch)
    wcs = _celestial_wcs(hdr)
    rng = np.random.default_rng(seed)
    H, W = img.shape[:2]
    t0 = EPOCH - timedelta(hours=SPAN_H / 2)
    final = [_Light((t0 + timedelta(hours=SPAN_H * j / (N - 1))).isoformat()) for j in range(N)]
    clean = np.asarray(img[..., 0], np.float32)
    frames = np.empty((N, H, W, 3), np.float32)
    flux = amp * 10 ** (-0.4 * (objs[0]['v_mag'] - 25.0))
    for j in range(N):
        when = t0 + timedelta(hours=SPAN_H * j / (N - 1), seconds=10)
        ra, dec = ka.position(objs[0], EPOCH, when if moving else EPOCH, None)
        x, y = (float(v[0]) for v in wcs.all_world2pix([ra], [dec], 0))
        add = np.zeros((H, W))
        _star(add, x, y, flux)
        frames[j] = (clean + add + rng.normal(0, 40.0, (H, W)))[..., None]
    q = {'epoch': EPOCH, 'objects': objs, 'done': threading.Event()}
    q['done'].set()
    args._asteroid_query, args._cancel_event = q, None
    args._known_tracks = ka.cut_tracks(args, frames, final, hdr)
    return frames.mean(axis=0), hdr, args, final



def _free_sky(monkeypatch):
    """RA, Dec of a place in the synthetic field at least 35 px from any star."""
    img, hdr, *_ = _synthetic_field(monkeypatch)
    from scipy import ndimage
    d = ndimage.distance_transform_edt(img[..., 0] < 130)
    d[:80] = d[-80:] = 0
    d[:, :80] = d[:, -80:] = 0
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    assert d[y, x] > 20
    ra, dec = _celestial_wcs(hdr).all_pix2world([float(x)], [float(y)], 0)
    return float(ra[0]), float(dec[0])


def test_a_faint_asteroid_is_measured_named_and_not_called_new(tmp_path, monkeypatch):
    ra, dec = _free_sky(monkeypatch)
    obj = _obj(ra, dec)
    img, hdr, args, final = _session(monkeypatch, [obj])
    args.mpc_observer = 'J. Smith'
    res = fc.run_field_check(img, hdr, args, str(tmp_path / 's.fits'), final)
    m, = res['movers']
    assert m['identified'] == '1658 Innes' and m['guided']
    data = json.loads((tmp_path / 's_field_check.json').read_text())
    obs = data['movers'][0]['observations']
    assert len(obs) == 3
    for ob in obs:
        pr, pd = ka.position(obj, EPOCH, datetime.fromisoformat(ob['time']), None)
        assert abs(ob['ra'] - pr) * math.cos(math.radians(pd)) * 3600 < 0.6
        assert abs(ob['dec'] - pd) * 3600 < 0.6
    assert next(o for o in res['solar_system'])['seen'] == 'track'
    # the field's one real new source is still there, and is the only one
    assert res['summary']['new'] == 1 and res['summary']['unidentified_movers'] == 0


def test_a_source_that_stands_still_is_not_the_asteroid(monkeypatch, tmp_path):
    ra, dec = _free_sky(monkeypatch)
    img, hdr, args, final = _session(monkeypatch, [_obj(ra, dec)], moving=False)
    res = fc.run_field_check(img, hdr, args, str(tmp_path / 's.fits'), final)
    assert res['movers'] == []
    assert res['solar_system'][0]['why']


def test_empty_sky_at_the_prediction_is_not_the_asteroid(monkeypatch, tmp_path):
    ra, dec = _free_sky(monkeypatch)
    img, hdr, args, final = _session(monkeypatch, [_obj(ra, dec)], amp=0.0)
    res = fc.run_field_check(img, hdr, args, str(tmp_path / 's.fits'), final)
    assert res['movers'] == [] and 'faint' in res['solar_system'][0]['why']


def _cut(obj, vx, vy, span=45.0):
    return {'epoch': EPOCH, 'site': None, 't0': EPOCH, 'span_min': span, 'n_frames': 45,
            'tracks': [{'object': obj, 'track': {'x0': 100.0, 'y0': 100.0, 'vx': vx, 'vy': vy,
                                                 't_mid': span / 2}, 'whole': [], 'thirds': [],
                        'halves': []}]}


def test_measure_refuses_a_slow_object_and_a_star_beside_the_path():
    def never(_segments, _min_snr):
        raise AssertionError("must be refused before measuring")
    none = np.zeros((0, 2)), np.zeros(0)
    r, = ka.measure(_cut(_obj(), 0.01, 0.0), never, (0, 0), 4.0, SCALE, *none)
    assert 'moved too little' in r['why'] and not r['observations']
    star = np.array([[103.0, 102.0]])
    r, = ka.measure(_cut(_obj(), 0.4, 0.0), never, (0, 0), 4.0, SCALE, star, np.array([15.0]))
    assert 'star' in r['why']
    # a star three magnitudes fainter does not matter
    r, = ka.measure(_cut(_obj(), 0.4, 0.0), lambda s, m: [], (0, 0), 4.0, SCALE, star, np.array([18.0]))
    assert 'star' not in r['why']


def test_explained_by_needs_the_place_and_the_brightness():
    o = _obj(v=15.3)
    cosd = math.cos(math.radians(30.0))
    src = {'ra': 180.0 + 5.0 / 3600 / cosd, 'dec': 30.0 - 2.7 / 3600, 'mag': 14.9}
    assert ka.explained_by(src, [o], 0.45, SCALE, 3.0) is o
    assert ka.explained_by(dict(src, mag=float('nan')), [o], 0.45, SCALE, 3.0) is o
    # a V 21 asteroid does not hide a bright new star, nor does one 30" away
    assert ka.explained_by(src, [dict(o, v_mag=21.0)], 0.45, SCALE, 3.0) is None
    assert ka.explained_by(dict(src, dec=30.0 + 30 / 3600), [o], 0.45, SCALE, 3.0) is None


def test_skybot_distance_is_read():
    text = ("# Num | Name | RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec) | dRA(arcsec/h) | "
            "dDEC(arcsec/h) | Dg(ua) | Dh(ua)\n"
            " 4039 | Souseki | 03 46 44.5837 | +24 04 21.488 | MB>Inner | 15.6 | 0.003 | 1.522 | "
            "-29.5785 | -14.603 | 1.32728324884 | 2.28219578351\n")
    assert net_query.parse_skybot_text(text)[0]['dist_au'] == pytest.approx(1.32728324884)


def test_segment_apertures_do_not_follow_a_width_measured_on_nebulosity():
    def frames(fwhm):
        f = _Light('2026-03-20T04:00:00')
        f.metrics = {'fwhm': fwhm}
        return [f] * 3
    gm = argparse.Namespace(fwhm=18.5, ap_radius=30, r_in=41.0, r_out=78.0)
    fwhm, (ap, r_in, r_out), same = fc.segment_apertures(gm, frames(6.6))
    assert fwhm == 6.6 and not same and ap == 11 and r_in < r_out < 38       # fits the 81 px window
    ok = argparse.Namespace(fwhm=5.5, ap_radius=9, r_in=12.0, r_out=23.0)
    assert fc.segment_apertures(ok, frames(5.6)) == (5.5, (9.0, 12.0, 23.0), True)
    assert fc.segment_apertures(gm, [_Light('2026-03-20T04:00:00')])[2] is True   # nothing to compare


def test_a_skybot_error_is_a_failure_not_an_empty_field(monkeypatch):
    def says(text):
        monkeypatch.setattr(net_query, '_http_get', lambda url, timeout=60.0: text.encode())
        return net_query.skybot_cone_search(10.0, 10.0, 0.5, 2461000.5)
    assert says("# Flag: 0\n# Ticket: 1\nNo solar system object was found\n") == []
    assert says("# Flag: -1\n# Ticket: 1\nThe service is busy\n") is None
    assert says("") is None


def test_the_query_is_made_again_after_an_empty_or_failed_answer(monkeypatch):
    monkeypatch.setattr('src.prefetch.field_from_session', lambda a, f: (180.0, 30.0, 0.7))
    monkeypatch.setattr(net_query, 'is_offline', lambda: False)
    for first in ([], None):
        answers = [first, [_obj()]]
        monkeypatch.setattr(net_query, 'skybot_cone_search', lambda *a, _q=answers, **k: _q.pop(0))
        args = argparse.Namespace()
        ka.start(args, [_Light('2026-03-20T04:00:00')])
        assert len(ka.result(args, 10.0)[1]) == 1
    answers = [[], None]
    monkeypatch.setattr(net_query, 'skybot_cone_search', lambda *a, **k: answers.pop(0))
    args = argparse.Namespace()
    ka.start(args, [_Light('2026-03-20T04:00:00')])
    assert ka.result(args, 10.0)[1] == []


def test_a_faint_star_beside_the_path_adds_to_the_uncertainty():
    obj = _obj(dra=-32.0, ddec=0.0)
    cut = _cut(obj, 0.4, 0.0)
    cut['tracks'][0].update(whole=['w'], thirds=['t'] * 3)

    def observe(parts, _min_snr):
        when = [0.0] if len(parts) == 1 else [-15.0, 0.0, 15.0]
        out = []
        for m in when:
            t = EPOCH + timedelta(minutes=m)
            ra, dec = ka.position(obj, EPOCH, t, None)
            out.append({'time': t, 'ra': ra, 'dec': dec, 'rms_arcsec': 0.4})
        return out
    alone, = ka.measure(cut, observe, (0, 0), 4.0, SCALE, np.zeros((0, 2)), np.zeros(0))
    beside, = ka.measure(cut, observe, (0, 0), 4.0, SCALE, np.array([[103.0, 102.0]]), np.array([16.5]))
    assert [o['rms_arcsec'] for o in alone['observations']] == pytest.approx([0.4] * 3)
    assert len(beside['observations']) == 3 and beside['observations'][0]['rms_arcsec'] > 0.41
