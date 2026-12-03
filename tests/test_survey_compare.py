"""Field check's survey-image comparison (src/survey_compare.py), no network."""
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from src import survey_compare as sc


def _header(h, w, cd=None, dec=30.0):
    hdr = fits.Header()
    hdr.update({'NAXIS': 2, 'NAXIS1': w, 'NAXIS2': h, 'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN',
                'CRVAL1': 180.0, 'CRVAL2': dec, 'CRPIX1': w / 2 + 0.5, 'CRPIX2': h / 2 + 0.5})
    if cd is None:
        hdr.update({'CDELT1': -1.5 / 3600, 'CDELT2': 1.5 / 3600})
    else:
        hdr.update({'CD1_1': cd[0][0], 'CD1_2': cd[0][1], 'CD2_1': cd[1][0], 'CD2_2': cd[1][1]})
    return hdr


@pytest.mark.parametrize('cd', [None, [[4.07e-4, -4.9e-5], [4.9e-5, 4.07e-4]]])
def test_binned_wcs_puts_each_bin_on_the_centre_of_its_pixels(cd):
    """An Origin stack header carries a CD matrix, which WCS.slice with a step does not rescale:
    the survey image came back at the wrong scale (a field half the size)."""
    hdr = _header(1000, 1500, cd)
    full = WCS(hdr)
    wb, hw = sc.binned_wcs(hdr, (1000, 1500))
    assert hw == (500, 750)
    i = np.array([0.0, 100.0, 749.0])
    j = np.array([0.0, 333.0, 499.0])
    ra_b, dec_b = wb.all_pix2world(i, j, 0)
    ra_f, dec_f = full.all_pix2world(2 * i + 0.5, 2 * j + 0.5, 0)
    assert np.allclose(ra_b, ra_f, atol=1e-9) and np.allclose(dec_b, dec_f, atol=1e-9)


def test_wcs_json_round_trips_with_the_image_size():
    hdr = _header(1000, 1500, [[4.07e-4, -4.9e-5], [4.9e-5, 4.07e-4]])
    wb, hw = sc.binned_wcs(hdr, (1000, 1500))
    d = json.loads(sc.wcs_json(wb, hw))
    assert d['NAXIS1'] == 750 and d['NAXIS2'] == 500
    back = WCS(fits.Header(d))
    assert np.allclose(back.pixel_scale_matrix, 2 * WCS(hdr).pixel_scale_matrix)


def test_fetch_survey_declines_south_and_fails_soft_offline():
    img, why = sc.fetch_survey(_header(200, 300), (200, 300), -45.0)
    assert img is None and 'south' in why
    img, why = sc.fetch_survey(_header(200, 300), (200, 300), 30.0)     # no network in tests
    assert img is None and 'could not be fetched' in why


def test_noise_correction_measures_correlated_noise():
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(3)
    white = rng.normal(0, 1, (300, 300))
    # white noise: only the annulus' own sky error, which the per-pixel estimate leaves out
    plain = sc.noise_correction(white, 1.5)
    assert 1.0 <= plain < 1.3
    assert sc.noise_correction(gaussian_filter(white, 1.0), 1.5) > 1.3 * plain


def test_fit_curve_ignores_a_few_outliers():
    rng = np.random.default_rng(4)
    lr = rng.uniform(1, 4, 200)
    lo = 0.8 * lr + 0.5 + rng.normal(0, 0.03, 200)
    lo[:10] += 1.0                                    # ten sources that changed
    p, scatter, n = sc.fit_curve(lr, lo)
    assert p[0] == pytest.approx(0.8, abs=0.03) and scatter < 0.05 and n <= 190
    assert sc.fit_curve(lr[:10], lo[:10]) is None


def _gauss(img, x, y, flux, sigma):
    r = int(5 * sigma) + 2
    y0, y1, x0, x1 = max(0, int(y) - r), int(y) + r + 1, max(0, int(x) - r), int(x) + r + 1
    yy, xx = np.mgrid[y0:y1, x0:x1]
    img[y0:y1, x0:x1] += flux / (2 * np.pi * sigma ** 2) * np.exp(
        -((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))


def _field(seed=5):
    """A 600 px stack and its 300 px "survey": 160 stars and a galaxy with 12 knots in both (the
    survey's response compressed, flux^0.8, and its stars sharper); a supernova on the galaxy and
    a Gaia star 5x brighter tonight in the stack only."""
    rng = np.random.default_rng(seed)
    H = W = 600
    own = np.zeros((H, W))
    sur = np.zeros((H // 2, W // 2))
    xs, ys = rng.uniform(40, W - 40, 160), rng.uniform(40, H - 40, 160)
    flux = 10 ** rng.uniform(3.2, 5.5, 160)
    gal = (300.0, 300.0)
    away = np.hypot(xs - gal[0], ys - gal[1]) > 90
    xs, ys, flux = xs[away], ys[away], flux[away]
    for x, y, f in zip(xs, ys, flux):
        _gauss(own, x, y, f, 2.0)
        _gauss(sur, x / 2 - 0.25, y / 2 - 0.25, f ** 0.8, 0.6)
    yy, xx = np.mgrid[0:H, 0:W]
    own += 400 * np.exp(-((xx - gal[0]) ** 2 + (yy - gal[1]) ** 2) / (2 * 45.0 ** 2))
    yb, xb = np.mgrid[0:H // 2, 0:W // 2]
    sur += 400 ** 0.8 * np.exp(-((xb - gal[0] / 2) ** 2 + (yb - gal[1] / 2) ** 2) / (2 * 22.5 ** 2))
    ang = rng.uniform(0, 2 * np.pi, 12)
    rad = rng.uniform(15, 60, 12)
    for a, r in zip(ang, rad):
        kx, ky, kf = gal[0] + r * np.cos(a), gal[1] + r * np.sin(a), 10 ** rng.uniform(3.8, 4.4)
        _gauss(own, kx, ky, kf, 2.6)
        _gauss(sur, kx / 2 - 0.25, ky / 2 - 0.25, kf ** 0.8, 1.0)
    # the supernova: on the galaxy, clear of the knots
    sn = (gal[0] + 35.0, gal[1] - 30.0)
    while min(np.hypot(gal[0] + rad * np.cos(ang) - sn[0], gal[1] + rad * np.sin(ang) - sn[1])) < 12:
        sn = (sn[0] - 7.0, sn[1])
    _gauss(own, sn[0], sn[1], 2.5e4, 2.0)
    # Gaia: the 40 brightest stars; one of them brighter tonight
    order = np.argsort(-flux)[:40]
    g = 25.0 - 2.5 * np.log10(flux[order])
    _gauss(own, xs[order[5]], ys[order[5]], 4 * flux[order[5]], 2.0)
    own += rng.normal(0, 3.0, own.shape) + 100
    sur += rng.normal(0, 0.5, sur.shape) + 5
    return own, sur, np.column_stack([xs[order], ys[order]]), g, sn


def test_survey_candidates_finds_a_supernova_on_a_galaxy_and_nothing_else():
    own, sur, gaia_xy, gaia_g, sn = _field()
    res = sc.survey_candidates(own, sur, gaia_xy, gaia_g, fwhm=4.7, edge=20)
    assert res['curve'] is not None and res['curve']['sources'] >= sc.CAL_MIN_SOURCES
    assert len(res['x']) == 1, res['counts']
    assert abs(res['x'][0] - sn[0]) < 1.5 and abs(res['y'][0] - sn[1]) < 1.5
    assert res['ratio'][0] >= sc.MIN_RATIO and res['survey_snr'][0] < 3
    assert 'not in the' in sc.note_for(res['ratio'][0], res['survey_snr'][0])


def test_survey_candidates_skip_places_the_survey_does_not_cover():
    own, sur, gaia_xy, gaia_g, sn = _field()
    sur[int(sn[1] / 2) - 6:int(sn[1] / 2) + 6, int(sn[0] / 2) - 6:int(sn[0] / 2) + 6] = np.nan
    res = sc.survey_candidates(own, sur, gaia_xy, gaia_g, fwhm=4.7, edge=20)
    assert len(res['x']) == 0


def test_survey_candidates_need_enough_sources_to_compare():
    rng = np.random.default_rng(6)
    own = rng.normal(100, 3, (200, 200))
    sur = rng.normal(5, 0.5, (100, 100))
    res = sc.survey_candidates(own, sur, np.zeros((0, 2)), np.zeros(0), fwhm=4.0, edge=10)
    assert res['curve'] is None and len(res['x']) == 0 and res.get('reason')


def test_note_for_says_what_the_survey_shows():
    assert sc.note_for(12.0, 1.0).startswith('not in the Pan-STARRS1 g image')
    assert sc.note_for(4.2, 25.0) == 'Pan-STARRS1 g shows a source 4x fainter at this position'
