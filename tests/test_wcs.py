"""``src/wcs.py`` against astropy's WCS (wcslib)."""
import numpy as np
import pytest

from src import fits_file
from src.wcs import WCS, proj_plane_pixel_scales

awcs = pytest.importorskip('astropy.wcs')
pytestmark = pytest.mark.filterwarnings('ignore')

BASE = {'NAXIS': 2, 'NAXIS1': 3000, 'NAXIS2': 2000, 'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN', 'CRVAL1': 83.8,
        'CRVAL2': -5.4, 'CRPIX1': 1500.5, 'CRPIX2': 1000.5}
CD = {'CD1_1': -3e-4, 'CD1_2': 4e-5, 'CD2_1': 3e-5, 'CD2_2': 3e-4}
SIP = {**CD, 'CTYPE1': 'RA---TAN-SIP', 'CTYPE2': 'DEC--TAN-SIP', 'A_ORDER': 3, 'B_ORDER': 3, 'A_2_0': 3e-6,
       'A_1_1': -1e-6, 'A_0_3': 2e-10, 'A_3_0': -4e-10, 'B_0_2': 2e-6, 'B_1_1': 1e-6, 'B_2_1': 3e-10}
HEADERS = {
    'cd': CD,
    'cdelt': {'CDELT1': -3e-4, 'CDELT2': 3e-4},
    'crota': {'CDELT1': -3e-4, 'CDELT2': 3.3e-4, 'CROTA2': 37.0},
    'pc': {'CDELT1': -3e-4, 'CDELT2': 3e-4, 'PC1_1': 0.8, 'PC1_2': -0.6, 'PC2_1': 0.6, 'PC2_2': 0.8},
    'pc partly': {'CDELT1': -3e-4, 'CDELT2': 3e-4, 'PC1_2': -0.1},
    'north pole': {**CD, 'CRVAL2': 89.9}, 'at the pole': {**CD, 'CRVAL2': 90.0}, 'south': {**CD, 'CRVAL2': -89.99},
    'ra zero': {**CD, 'CRVAL1': 0.01, 'CRVAL2': 41.0},
    'lonpole': {**CD, 'LONPOLE': 150.0, 'CRVAL2': 30.0},
    'cube': {**CD, 'NAXIS': 3, 'NAXIS3': 3},
    'sip': SIP,
    'sin': {**CD, 'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN'}, 'stg': {**CD, 'CTYPE1': 'RA---STG', 'CTYPE2': 'DEC--STG'},
    'arc': {**CD, 'CTYPE1': 'RA---ARC', 'CTYPE2': 'DEC--ARC'}, 'zea': {**CD, 'CTYPE1': 'RA---ZEA', 'CTYPE2': 'DEC--ZEA'},
    'wide': {'CDELT1': -0.03, 'CDELT2': 0.03, 'CRVAL2': 60.0},
    'arcsec': {'CDELT1': -1.08, 'CDELT2': 1.08, 'CRVAL1': 83.8 * 3600, 'CRVAL2': -5.4 * 3600, 'CUNIT1': 'arcsec',
               'CUNIT2': 'arcsec'},
    'fk5': {**CD, 'EQUINOX': 2000.0, 'RADESYS': 'FK5'},
}


def _pair(cards):
    from astropy.io import fits as afits
    h = afits.Header()
    for k, v in {**BASE, **cards}.items():
        h[k] = v
    return WCS(fits_file.Header(h)), awcs.WCS(h).celestial


def _grid():
    y, x = np.mgrid[-200:2300:9j, -300:3400:11j]
    return x, y


def _off_arcsec(a, b):
    """Largest distance between two sets of sky positions."""
    (r1, d1), (r2, d2) = ((np.radians(p[0]), np.radians(p[1])) for p in (a, b))
    v1, v2 = (np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]) for r, d in ((r1, d1), (r2, d2)))
    return np.degrees(np.linalg.norm(v1 - v2, axis=0).max()) * 3600


@pytest.mark.parametrize('name', HEADERS)
def test_matches_astropy(name):
    ours, ref = _pair(HEADERS[name])
    x, y = _grid()
    sky = ref.all_pix2world(x, y, 0)
    assert ours.has_celestial
    assert _off_arcsec(ours.all_pix2world(x, y, 0), sky) < 1e-7
    px, py = ours.all_world2pix(*sky, 0)
    np.testing.assert_allclose(px, x, atol=1e-6)
    np.testing.assert_allclose(py, y, atol=1e-6)
    np.testing.assert_allclose(ours.pixel_scale_matrix, ref.pixel_scale_matrix, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(proj_plane_pixel_scales(ours), awcs.utils.proj_plane_pixel_scales(ref), rtol=1e-12)


def test_call_forms():
    ours, ref = _pair(CD)
    pts = np.array([[1.0, 2.0], [300.0, 400.0]])
    np.testing.assert_allclose(ours.all_pix2world(pts, 0), ref.all_pix2world(pts, 0), rtol=1e-12)
    np.testing.assert_allclose(ours.all_pix2world(pts, 1), ref.all_pix2world(pts, 1), rtol=1e-12)
    sky = ref.all_pix2world(pts, 0)
    np.testing.assert_allclose(ours.all_world2pix(sky, 1), ref.all_world2pix(sky, 1), rtol=1e-9)
    ra, dec = ours.all_pix2world(5, 6, 0)
    assert (float(ra), float(dec)) == pytest.approx(tuple(float(v) for v in ref.all_pix2world(5, 6, 0)), abs=1e-11)
    assert [float(v) for v in ours.world_to_pixel_values(ra, dec)] == pytest.approx([5, 6], abs=1e-8)


@pytest.mark.parametrize('name', ['cd', 'crota', 'pc', 'sip', 'lonpole', 'fk5'])
def test_header_round_trip(name):
    ours, ref = _pair(HEADERS[name])
    h = ours.to_header(relax=True)
    x, y = _grid()
    from astropy.io import fits as afits
    theirs = afits.Header([tuple(c) for c in h.cards])
    for back in (WCS(h), awcs.WCS(theirs)):
        assert _off_arcsec(back.all_pix2world(x, y, 0), ref.all_pix2world(x, y, 0)) < 1e-6
    want = ref.to_header(relax=True)
    assert set(h) <= set(want) | {'DATE-OBS'}
    assert h['CTYPE1'] == want['CTYPE1'] and h['RADESYS'] == want['RADESYS']
    assert ours.to_header_string() == WCS(h).to_header_string()


def test_filled_in_by_hand():
    from src.wcs import WCS as Own
    w, ref = Own(naxis=2), awcs.WCS(naxis=2)
    for o in (w, ref):
        o.wcs.ctype, o.wcs.crval, o.wcs.crpix = ['RA---TAN', 'DEC--TAN'], [10.0, 41.0], [50.0, 60.0]
        o.wcs.cd = np.array([[-1e-3, 0.0], [0.0, 1e-3]])
    np.testing.assert_allclose(w.all_pix2world([3.0], [4.0], 0), ref.all_pix2world([3.0], [4.0], 0), rtol=1e-12)
    w = Own(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.cdelt = ['RA---TAN', 'DEC--TAN'], [10.0, 41.0], [-1e-3, 1e-3]
    np.testing.assert_allclose(w.pixel_scale_matrix, [[-1e-3, 0], [0, 1e-3]])


def test_dec_axis_first():
    """RA, Dec come back in that order whichever axis is which."""
    swapped = {'CTYPE1': 'DEC--TAN', 'CTYPE2': 'RA---TAN', 'CRVAL1': -5.4, 'CRVAL2': 83.8, 'CD1_1': 3e-4, 'CD1_2': 2e-5,
               'CD2_1': 1e-5, 'CD2_2': -3e-4}
    ours, _ = _pair(swapped)
    ref = awcs.WCS({**BASE, **swapped})
    x, y = _grid()
    dec, ra = ref.all_pix2world(x, y, 0)
    assert _off_arcsec(ours.all_pix2world(x, y, 0), (ra, dec)) < 1e-7


def test_values_with_comments():
    w = WCS({k: (v, 'comment') for k, v in {**BASE, **CD}.items()})
    assert w.has_celestial and w.wcs.crval == [83.8, -5.4]


@pytest.mark.parametrize('cards', [{}, {'CTYPE1': 'RA---TPV', 'CTYPE2': 'DEC--TPV'}, {'CTYPE1': 'GLON-TAN', 'CTYPE2': 'GLAT-TAN'},
                                   {'CTYPE1': 'LINEAR', 'CTYPE2': 'LINEAR'}])
def test_no_usable_sky(cards):
    w = WCS(cards)
    assert not w.has_celestial and not w.celestial.has_celestial
    with pytest.raises(ValueError):
        w.all_pix2world(0, 0, 0)
    with pytest.raises(ValueError):
        w.all_world2pix(0, 0, 0)


def test_the_far_side_is_nan():
    ours, _ = _pair(SIP)
    x, y = ours.all_world2pix([263.8, 83.8], [5.4, -5.4], 0)
    assert np.isnan(x[0]) and x[1] == pytest.approx(1499.5)


def test_distortion_without_a_solution_is_nan():
    ours, _ = _pair({**SIP, 'A_2_0': 1e-4})
    assert np.isnan(ours.all_world2pix([120.0], [30.0], 0)[0]).all()


def test_observation_dates_are_carried():
    ours, _ = _pair({**CD, 'DATE-OBS': '2026-08-31T20:40:32'})
    h = ours.to_header()
    assert h['DATE-OBS'] == '2026-08-31T20:40:32' and 'MJD-OBS' not in h
