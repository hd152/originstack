"""Gaia DR4 field flags (src/gaia_dr4.py): galaxies kept out of star removal, large-amplitude
variables kept out of reference-star fits. No network: the TAP layer is replaced."""
import argparse
import json
import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from src import gaia_dr4, net_query


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(gaia_dr4, '_memo', {})
    monkeypatch.setattr(gaia_dr4, '_failed', {})
    monkeypatch.delenv('ORIGINSTACK_NO_GAIA_DR4', raising=False)


def _fake_tap(monkeypatch, galaxies, variables, calls=None):
    """gaia_tap_query answering the galaxy and the variable query from fixed rows."""
    def fake(adql, timeout=60.0):
        if calls is not None:
            calls.append(adql)
        if 'galaxy_candidates' in adql:
            g = np.asarray(galaxies, float).reshape(-1, 3)
            return Table({'ra': g[:, 0], 'dec': g[:, 1], 'phot_g_mean_mag': g[:, 2]})
        v = np.asarray(variables, float).reshape(-1, 4)
        return Table({'ra': v[:, 0], 'dec': v[:, 1], 'phot_g_mean_mag': v[:, 2],
                      'std_dev_mag_g_fov': v[:, 3]})
    monkeypatch.setattr(net_query, 'gaia_tap_query', fake)


# ---------------------------------------------------------------------------
# queries
# ---------------------------------------------------------------------------

def test_galaxy_query_keeps_only_still_red_galaxies():
    q = gaia_dr4.galaxy_adql(194.18, 21.68, 0.5)
    assert 'gaiadr4.galaxy_candidates' in q and 'JOIN gaiadr4.gaia_source' in q
    assert "classlabel_dsc = 'galaxy'" in q
    assert f'classprob_dsc_combmod_galaxy > {gaia_dr4.GALAXY_PROB_MIN}' in q
    # one-sided parallax cut: M104's nucleus has a parallax of -6.2 sigma
    assert f'g.parallax_over_error < {gaia_dr4.STILL_PARALLAX_SIGMA}' in q
    assert '> -' not in q
    assert f'< {gaia_dr4.STILL_PM_SIGMA ** 2}' in q
    assert f'g.bp_rp > {gaia_dr4.GALAXY_BP_RP_MIN}' in q
    assert f'g.phot_g_mean_mag > {gaia_dr4.GALAXY_NO_ASTROMETRY_G_MIN}' in q


def test_variable_query_cuts_on_amplitude_not_the_flag_alone():
    q = gaia_dr4.variable_adql(56.75, 24.12, 0.5)
    assert "phot_variable_flag = 'VARIABLE'" in q
    assert f'std_dev_mag_g_fov > {gaia_dr4.VARI_SD_MIN}' in q
    assert 'gaiadr4.vari_summary' in q


# ---------------------------------------------------------------------------
# field_flags: cache, offline, failures
# ---------------------------------------------------------------------------

def test_field_flags_are_cached_and_a_smaller_cone_is_answered_locally(monkeypatch):
    calls = []
    _fake_tap(monkeypatch, [[10.0, 20.0, 18.0], [10.4, 20.0, 19.0]],
              [[10.05, 20.0, 12.0, 0.1]], calls)
    f = gaia_dr4.field_flags(10.0, 20.0, 0.5)
    assert len(f.galaxies) == 2 and len(f.variables) == 1 and len(calls) == 2
    monkeypatch.setattr(gaia_dr4, '_memo', {})                 # a new process: the disk answers
    small = gaia_dr4.field_flags(10.0, 20.0, 0.2)
    assert len(calls) == 2
    assert len(small.galaxies) == 1 and len(small.variables) == 1


def test_cache_entry_from_other_cuts_is_not_used(monkeypatch):
    calls = []
    _fake_tap(monkeypatch, [[10.0, 20.0, 18.0]], [], calls)
    gaia_dr4.field_flags(10.0, 20.0, 0.5)
    path = next(p for p in os.scandir(gaia_dr4.cache_dir()) if p.name.endswith('.json')).path
    with open(path, encoding='utf-8') as fh:
        d = json.load(fh)
    d['definition'] = 'older'
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(d, fh)
    monkeypatch.setattr(gaia_dr4, '_memo', {})
    gaia_dr4.field_flags(10.0, 20.0, 0.5)
    assert len(calls) == 4


def test_offline_or_switched_off_asks_nothing(monkeypatch):
    calls = []
    _fake_tap(monkeypatch, [], [], calls)
    monkeypatch.setattr(net_query, 'is_offline', lambda: True)
    assert gaia_dr4.field_flags(10.0, 20.0, 0.5) is None
    monkeypatch.setattr(net_query, 'is_offline', lambda: False)
    monkeypatch.setenv('ORIGINSTACK_NO_GAIA_DR4', '1')
    assert gaia_dr4.field_flags(10.0, 20.0, 0.5) is None
    assert calls == []


def test_a_failed_field_is_not_asked_again_at_once(monkeypatch):
    calls = []

    def down(adql, timeout=60.0):
        calls.append(adql)
        return None
    monkeypatch.setattr(net_query, 'gaia_tap_query', down)
    assert gaia_dr4.field_flags(10.0, 20.0, 0.5) is None
    assert gaia_dr4.field_flags(10.0, 20.0, 0.4) is None     # colour calibration asks again
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# reference stars
# ---------------------------------------------------------------------------

def test_known_variable_matches_position_and_magnitude():
    flags = gaia_dr4.FieldFlags(10, 20, 1, np.zeros((0, 3)),
                                np.array([[10.0, 20.0, 12.0, 0.1], [10.1, 20.0, 15.0, 0.2]]))
    ra = np.array([10.0 + 1.0 / 3600, 10.1, 10.2, 10.0])
    dec = np.array([20.0, 20.0, 20.0, 20.0 + 5.0 / 3600])
    g = np.array([12.2, 17.0, 12.0, 12.0])
    # within 1" and 0.2 mag | right place, 2 mag off (a neighbour) | no variable | 5" away
    assert gaia_dr4.known_variable(ra, dec, g, flags).tolist() == [True, False, False, False]
    assert not gaia_dr4.known_variable(ra, dec, g, None).any()


def _match(n, variable):
    from src.photometry import GaiaMatch
    rng = np.random.default_rng(1)
    g = rng.uniform(10, 14, n)
    x = 30 + 40 * (np.arange(n) % 10)
    y = 30 + 40 * (np.arange(n) // 10)
    return GaiaMatch(source_id=np.arange(n), ra=np.zeros(n), dec=np.zeros(n), x=x.astype(float),
                     y=y.astype(float), g=g, bp=g + 0.4, rp=g - 0.4, det_peak=np.full(n, 100.0),
                     fwhm=3.0, ap_radius=5, r_in=8.0, r_out=13.0, field_ra=0.0, field_dec=0.0,
                     plate_scale=1.5, variable=variable)


def _image_for(gm, zp=25.0, off=None):
    img = np.full((440, 440, 3), 100.0, np.float32)
    yy, xx = np.mgrid[:440, :440]
    for i in range(len(gm.x)):
        m = gm.g[i] + (off[i] if off is not None else 0.0)
        flux = 10 ** (-0.4 * (m - zp))
        psf = np.exp(-((xx - gm.x[i]) ** 2 + (yy - gm.y[i]) ** 2) / (2 * 1.3 ** 2))
        img += (flux * psf / psf.sum())[:, :, None].astype(np.float32)
    return img


def test_zero_point_leaves_out_variables_but_reports_them():
    from src.photometry import _photometer_matched
    n = 40
    var = np.zeros(n, bool)
    var[:8] = True
    gm = _match(n, var)
    hdr = fits.Header()
    args = argparse.Namespace(photometry_extinction_k=0.0)
    out = _photometer_matched(gm, _image_for(gm, off=np.where(var, -0.5, 0.0)), hdr, args, None)
    saturated = sum(r['saturated'] for r in out['rows'] if not r['gaia_dr4_variable'])
    assert out['fit']['G']['n'] == n - 8 - saturated
    assert out['fit']['G']['zp'] == pytest.approx(25.0, abs=0.01)
    assert [r['gaia_dr4_variable'] for r in out['rows']][:9] == [1] * 8 + [0]
    assert out['rows'][0]['mag_g'] != ''          # still measured and written out


def test_zero_point_uses_variables_when_too_few_constant_stars_remain():
    from src.photometry import _MIN_CONSTANT_REFS, _photometer_matched
    n = 20
    var = np.zeros(n, bool)
    var[:n - _MIN_CONSTANT_REFS + 1] = True
    gm = _match(n, var)
    out = _photometer_matched(gm, _image_for(gm), fits.Header(),
                              argparse.Namespace(photometry_extinction_k=0.0), None)
    assert out['fit']['G']['n'] > _MIN_CONSTANT_REFS    # the variables were used after all


# ---------------------------------------------------------------------------
# star removal
# ---------------------------------------------------------------------------

def _tan_header(h, w, scale_arcsec=1.5):
    hdr = fits.Header()
    hdr.update(NAXIS=2, NAXIS1=w, NAXIS2=h, CTYPE1='RA---TAN', CTYPE2='DEC--TAN',
               CRVAL1=194.18, CRVAL2=21.68, CRPIX1=w / 2 + 0.5, CRPIX2=h / 2 + 0.5,
               CDELT1=-scale_arcsec / 3600, CDELT2=scale_arcsec / 3600)
    return hdr


def _blob(h, w, x, y, amp, sigma):
    yy, xx = np.mgrid[:h, :w]
    return amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))


def test_protect_galaxies_puts_back_the_nucleus_and_leaves_stars_removed():
    from astropy.wcs import WCS
    h, w = 200, 240
    rng = np.random.default_rng(0)
    sky = 100.0 + rng.normal(0, 1.0, (h, w))
    nucleus = _blob(h, w, 80.0, 90.0, 300.0, 3.0)
    star = _blob(h, w, 170.0, 60.0, 500.0, 1.5)
    near = _blob(h, w, 120.0, 150.0, 400.0, 1.5)           # a star 6 px from a faint galaxy
    img = np.repeat((sky + nucleus + star + near)[:, :, None], 3, axis=2).astype(np.float32)
    starless = np.repeat(sky[:, :, None], 3, axis=2).astype(np.float32)   # the remover took all three
    hdr = _tan_header(h, w)
    wcs = WCS(hdr)
    sky_pos = wcs.all_pix2world([80.0, 126.0], [90.0, 150.0], 0)
    flags = gaia_dr4.FieldFlags(194.18, 21.68, 1.0,
                                np.column_stack([sky_pos[0], sky_pos[1], [16.7, 20.5]]),
                                np.zeros((0, 4)))
    out, kept = gaia_dr4.protect_galaxies(img, starless, hdr, flags)
    assert kept.tolist() == [0]
    lum = out.mean(-1) - sky
    assert lum[85:96, 75:86].sum() == pytest.approx(nucleus[85:96, 75:86].sum(), rel=0.02)
    assert abs(lum[55:66, 165:176]).max() < 1e-3           # the star stays removed
    assert abs(lum[145:156, 115:126]).max() < 1e-3         # so does the star next to the galaxy


def test_protect_galaxies_without_flags_or_wcs_changes_nothing():
    img = np.ones((50, 50, 3), np.float32)
    starless = np.zeros_like(img)
    out, kept = gaia_dr4.protect_galaxies(img, starless, fits.Header(),
                                          gaia_dr4.FieldFlags(0, 0, 1, np.zeros((0, 3)), np.zeros((0, 4))))
    assert out is starless and len(kept) == 0
