"""Built-in plate solver (src/local_solve.py) against a synthetic Gaia index.

The index is written to a temp directory by hand (no network), a star field is
rendered through a known TAN WCS -- rotated, and in both parities -- and the
solver must recover that WCS from a hint that is off in position and scale.
"""
import math

import numpy as np
import pytest

from src import local_solve as ls


def _write_index(root, ra0, dec0, radius, n_per_deg2=150, seed=0):
    rng = np.random.default_rng(seed)
    for b, r in ls.tiles_for_cone(ra0, dec0, radius):
        ra_lo, ra_hi, dec_lo, dec_hi = ls.tile_bounds(b, r)
        # uniform on the sphere inside the tile
        area = (math.radians(ra_hi - ra_lo)
                * (math.sin(math.radians(dec_hi)) - math.sin(math.radians(dec_lo))))
        n = int(n_per_deg2 * area * (180 / math.pi) ** 2)
        ra = rng.uniform(ra_lo, ra_hi, n)
        dec = np.degrees(np.arcsin(rng.uniform(math.sin(math.radians(dec_lo)),
                                                math.sin(math.radians(dec_hi)), n)))
        mag = rng.uniform(8.0, 15.0, n)
        arr = np.column_stack([ra, dec, mag])
        np.save(ls._tile_path(b, r, str(root)), arr[np.argsort(mag)])


def _render(cat, crval, cd, shape, fwhm=4.0, seed=1):
    """Stars through a TAN WCS (CRPIX = image centre), Gaussian PSF + noise."""
    h, w = shape
    xi, eta = ls.project_tan(cat[:, 0], cat[:, 1], *crval)
    inv = np.linalg.inv(cd)
    pix = (np.column_stack([xi, eta]) @ inv.T) + [(w - 1) / 2.0, (h - 1) / 2.0]
    img = np.zeros(shape, np.float32)
    s = fwhm / 2.3548
    yy, xx = np.mgrid[-8:9, -8:9]
    for (x, y), m in zip(pix, cat[:, 2]):
        if not (8 <= x < w - 9 and 8 <= y < h - 9):
            continue
        xi0, yi0 = int(x), int(y)
        amp = 10 ** (-0.4 * (m - 15.0)) * 400.0
        img[yi0 - 8:yi0 + 9, xi0 - 8:xi0 + 9] += amp * np.exp(
            -((xx - (x - xi0)) ** 2 + (yy - (y - yi0)) ** 2) / (2 * s * s))
    rng = np.random.default_rng(seed)
    return img + 1000.0 + rng.normal(0, 8.0, shape).astype(np.float32)


def _cd(scale_arcsec, rot_deg, parity):
    s = scale_arcsec / 3600.0
    c, n = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    return np.array([[-s * c * parity, s * n], [-s * n * parity, -s * c]])


@pytest.mark.parametrize('rot,parity', [(0.0, 1), (37.0, 1), (-120.0, -1), (7.0, -1)])
def test_recovers_rotated_and_mirrored_wcs(tmp_path, rot, parity):
    ra0, dec0 = 198.95, 42.03
    _write_index(tmp_path, ra0, dec0, 3.0)
    cat, cov = ls.cone_catalog(ra0, dec0, 1.2, fetch=False, root=str(tmp_path))
    assert cov == 1.0
    cd = _cd(1.48, rot, parity)
    img = _render(cat, (ra0, dec0), cd, (900, 1300))
    # hint 0.25 deg off, scale 3% off
    hint = ls.SolveHint(ra0 + 0.25 / math.cos(math.radians(dec0)), dec0 - 0.1,
                        search_radius=0.5, scale=1.48 * 1.03, scale_tol=0.05)
    sol = ls.solve_local(img, hint, fetch=False, root=str(tmp_path))
    assert sol is not None
    assert ls.angular_sep_deg(sol.crval[0], sol.crval[1], ra0, dec0) * 3600 < 1.0
    np.testing.assert_allclose(sol.cd, cd, atol=2e-3 * 1.48 / 3600)
    assert sol.rms_px < 0.5 and sol.n_match >= 12
    assert np.sign(np.linalg.det(sol.cd)) == np.sign(np.linalg.det(cd))


def test_narrow_field_retries_with_a_deeper_gaia_cone(tmp_path, monkeypatch):
    # a 0.3 deg field: the index (bright stars only) holds too few of its stars to solve;
    # a failed solve with fetch on retries with a deeper brightest-first Gaia cone
    from astropy.table import Table

    from src import net_query
    ra0, dec0 = 315.05, 68.14
    rng = np.random.default_rng(5)
    n = 6000                                      # ~1500/deg^2 over a 1.1 deg cone
    r = 1.1 * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * math.pi, n)
    ra, dec = ls.deproject_tan(r * np.cos(a), r * np.sin(a), ra0, dec0)
    deep = np.column_stack([ra, dec, rng.uniform(9.0, 17.0, n)])
    deep = deep[np.argsort(deep[:, 2])]
    for b, rr in ls.tiles_for_cone(ra0, dec0, 3.0):
        lo_ra, hi_ra, lo_dec, hi_dec = ls.tile_bounds(b, rr)
        keep = ((deep[:, 0] >= lo_ra) & (deep[:, 0] < hi_ra) & (deep[:, 1] >= lo_dec)
                & (deep[:, 1] < hi_dec) & (deep[:, 2] < 9.3))
        np.save(ls._tile_path(b, rr, str(tmp_path)), deep[keep])
    cd = _cd(1.0, 20.0, 1)
    img = _render(deep[deep[:, 2] < 15.0], (ra0, dec0), cd, (1100, 1100), fwhm=3.0)
    calls = []

    def fake_cone(ra, dec, radius, columns, max_rows=500, **kw):
        calls.append(max_rows)
        sep = ls.angular_sep_deg(deep[:, 0], deep[:, 1], ra, dec)
        rows = deep[sep <= radius][:max_rows]
        return Table({'ra': rows[:, 0], 'dec': rows[:, 1], 'phot_g_mean_mag': rows[:, 2]})

    monkeypatch.setattr(net_query, 'gaia_cone_search', fake_cone)
    hint = ls.SolveHint(ra0, dec0, search_radius=0.3, scale=1.0, scale_tol=0.03)
    assert ls.solve_local(img, hint, fetch=False, root=str(tmp_path)) is None
    assert not calls
    sol = ls.solve_local(img, hint, fetch=True, root=str(tmp_path))
    assert calls and sol is not None
    assert ls.angular_sep_deg(sol.crval[0], sol.crval[1], ra0, dec0) * 3600 < 1.0
    np.testing.assert_allclose(sol.cd, cd, atol=2e-3 / 3600)


def test_no_match_on_the_wrong_patch_of_sky(tmp_path):
    ra0, dec0 = 120.0, -10.0
    _write_index(tmp_path, ra0, dec0, 6.0, seed=3)
    cat, _ = ls.cone_catalog(ra0, dec0, 1.2, fetch=False, root=str(tmp_path))
    img = _render(cat, (ra0, dec0), _cd(1.5, 10, 1), (800, 1200))
    # a hint 4 deg away with a tight search radius never sees the true field
    hint = ls.SolveHint(ra0 + 4.0, dec0, search_radius=0.3, scale=1.5, scale_tol=0.02)
    assert ls.solve_local(img, hint, fetch=False, root=str(tmp_path)) is None


def test_solve_header_writes_a_consistent_wcs(tmp_path, monkeypatch):
    from astropy.io import fits
    from astropy.wcs import WCS
    ra0, dec0 = 83.63, 22.01
    _write_index(tmp_path, ra0, dec0, 3.0, seed=5)
    monkeypatch.setenv('ORIGINSTACK_STAR_INDEX', str(tmp_path))
    cat, _ = ls.cone_catalog(ra0, dec0, 1.2, fetch=False)
    cd = _cd(1.476, 25.0, 1)
    img = _render(cat, (ra0, dec0), cd, (800, 1200))
    hdr = fits.Header()
    hdr['RA'], hdr['DEC'] = ra0 + 0.2, dec0 - 0.2      # pointing keywords only
    hdr['FOCALLEN'], hdr['XPIXSZ'] = 335.0, 2.4
    hdr['CROTA2'] = 99.0                                 # stale keyword must go
    assert ls.solve_header(img, hdr, fetch=False)
    assert 'CROTA2' not in hdr and hdr['PLTSOLVR'] == 'local'
    w = WCS(hdr, naxis=2)
    ra, dec = w.all_pix2world([[599.5, 399.5]], 0)[0]
    assert ls.angular_sep_deg(ra, dec, ra0, dec0) * 3600 < 1.0


def test_scale_hint_takes_xpixsz_as_the_binned_pixel():
    # TheSkyX header of a 2x2-binned 9 um CCD at 3550 mm: XPIXSZ already holds the binning
    from astropy.io import fits
    hdr = fits.Header()
    hdr['OBJCTRA'], hdr['OBJCTDEC'] = '21 00 12.5', '+68 08 12'
    hdr['FOCALLEN'], hdr['XPIXSZ'], hdr['XBINNING'] = 3550.0, 18.0, 2
    hint = ls.hint_from_header(hdr, (2048, 2048))
    assert hint is not None
    assert hint.scale == pytest.approx(18e-3 / 3550.0 * 206264.806, rel=1e-6)   # 1.046"/px


@pytest.mark.parametrize('ra', ['21 00 12.5', '21:00:12.5', 315.052083, '315.052083'])
def test_ra_keyword_sexagesimal_is_hours_number_is_degrees(ra):
    # TheSkyX writes RA/DEC as sexagesimal strings (hours) next to OBJCTRA/OBJCTDEC;
    # RA is read first, so reading it as degrees put the hint at RA 21 deg
    from astropy.io import fits
    hdr = fits.Header()
    hdr['RA'], hdr['DEC'] = ra, '+68 08 12'
    hdr['OBJCTRA'], hdr['OBJCTDEC'] = '21 00 12.5', '+68 08 12'
    hint = ls.hint_from_header(hdr, (2048, 2048))
    assert hint.ra == pytest.approx(315.052083, abs=1e-5)
    assert hint.dec == pytest.approx(68.136667, abs=1e-5)


def test_no_hint_no_solve():
    from astropy.io import fits
    assert ls.solve_header(np.zeros((50, 50), np.float32), fits.Header()) is False


@pytest.mark.parametrize('ra,dec,r', [(359.5, 10.0, 2.0), (0.3, -40.0, 3.0),
                                     (10.0, 88.5, 3.0), (200.0, -89.0, 2.0),
                                     (180.0, 0.0, 0.5)])
def test_tiles_for_cone_cover_every_nearby_point(ra, dec, r):
    """Every point within the cone falls in one of the returned tiles (RA wrap, poles)."""
    tiles = set(ls.tiles_for_cone(ra, dec, r))
    rng = np.random.default_rng(0)
    for _ in range(2000):
        rr = r * math.sqrt(rng.uniform())
        a = rng.uniform(0, 2 * math.pi)
        pra, pdec = ls.deproject_tan(math.degrees(math.tan(math.radians(rr))) * math.cos(a),
                                     math.degrees(math.tan(math.radians(rr))) * math.sin(a),
                                     ra, dec)
        b = min(ls._N_BANDS - 1, int((float(pdec) + 90.0) // ls.BAND_DEG))
        n = ls._n_ra(b)
        t = (b, min(n - 1, int((float(pra) % 360.0) // (360.0 / n))))
        assert t in tiles, (pra, pdec, t)


def test_tan_projection_round_trip():
    ra = np.array([10.0, 10.5, 9.2, 359.9])
    dec = np.array([-30.0, -29.1, -31.4, -30.2])
    xi, eta = ls.project_tan(ra, dec, 10.0, -30.0)
    r2, d2 = ls.deproject_tan(xi, eta, 10.0, -30.0)
    np.testing.assert_allclose(ls.angular_sep_deg(r2, d2, ra, dec), 0, atol=1e-9)


@pytest.mark.parametrize('val,hours,expect', [
    ('13 15 49.3', True, 198.95541666), ('-05:23:28', False, -5.39111111),
    ('+42 01 45', False, 42.02916667), (198.9, True, 198.9), ('12h30m00s', True, 187.5),
    ('-00 30 00', False, -0.5), ('junk', False, None)])
def test_sexagesimal(val, hours, expect):
    got = ls._sexagesimal(val, hours)
    if expect is None:
        assert got is None
    else:
        assert got == pytest.approx(expect, abs=1e-6)


def test_fetch_is_skipped_offline(tmp_path, monkeypatch):
    from src import net_query
    calls = []
    monkeypatch.setattr(ls, 'fetch_tile', ls.fetch_tile.__wrapped__)   # the real one
    monkeypatch.setattr(net_query, 'tap_query', lambda *a, **k: calls.append(a))
    net_query.set_offline(True)
    try:
        cat, cov = ls.cone_catalog(10.0, 10.0, 0.5, fetch=True, root=str(tmp_path))
    finally:
        net_query.set_offline(False)
    assert calls == [] and len(cat) == 0 and cov == 0.0


def _tan_header(crval, cd, shape):
    from astropy.io import fits
    h, w = shape
    hdr = fits.Header()
    hdr['CTYPE1'], hdr['CTYPE2'] = 'RA---TAN', 'DEC--TAN'
    hdr['CRVAL1'], hdr['CRVAL2'] = crval
    hdr['CRPIX1'], hdr['CRPIX2'] = (w - 1) / 2.0 + 1.0, (h - 1) / 2.0 + 1.0
    hdr['CD1_1'], hdr['CD1_2'], hdr['CD2_1'], hdr['CD2_2'] = cd.ravel()
    return hdr


def test_header_wcs_agreement_tolerates_a_shift_but_not_another_field(tmp_path):
    """An unrefined Origin session solve is tens of px off but right up to that shift; a
    scope pointed 5 deg off its target (Stephan's Quintet 2025-10-30) matches nothing."""
    ra0, dec0 = 339.0, 33.96
    _write_index(tmp_path, ra0, dec0, 8.0, seed=7)
    cat, _ = ls.cone_catalog(ra0, dec0, 1.2, fetch=False, root=str(tmp_path))
    shape = (800, 1200)
    cd = _cd(1.48, 98.0, 1)
    img = _render(cat, (ra0, dec0), cd, shape)
    root = str(tmp_path)
    assert ls.header_wcs_agreement(img, _tan_header((ra0, dec0), cd, shape), root=root) > 0.8
    # 48 px off, as on a real unrefined Pleiades night
    off = cd @ np.array([5.0, 48.0])
    shifted = _tan_header((ra0 + off[0] / math.cos(math.radians(dec0)), dec0 + off[1]), cd, shape)
    assert ls.header_wcs_agreement(img, shifted, root=root) > 0.6
    elsewhere = _tan_header((ra0 + 6.0, dec0 - 1.6), cd, shape)
    from src.pipeline import SESSION_WCS_MIN_AGREEMENT
    assert ls.header_wcs_agreement(img, elsewhere, root=root) < SESSION_WCS_MIN_AGREEMENT


def test_header_wcs_agreement_undecided_without_index(tmp_path):
    ra0, dec0 = 339.0, 33.96
    _write_index(tmp_path, ra0, dec0, 2.0, seed=7)
    cat, _ = ls.cone_catalog(ra0, dec0, 1.2, fetch=False, root=str(tmp_path))
    cd = _cd(1.48, 98.0, 1)
    img = _render(cat, (ra0, dec0), cd, (800, 1200))
    empty = tmp_path / 'empty'
    empty.mkdir()
    assert ls.header_wcs_agreement(img, _tan_header((ra0, dec0), cd, (800, 1200)),
                                   root=str(empty)) is None


def test_settle_rejects_a_session_wcs_for_another_field(tmp_path, monkeypatch):
    """pipeline._session_wcs_misses_stars marks the session WCS unusable everywhere."""
    from src import pipeline
    from src.session_info import SessionInfo
    ra0, dec0 = 339.0, 33.96
    _write_index(tmp_path, ra0, dec0, 8.0, seed=7)
    monkeypatch.setenv('ORIGINSTACK_STAR_INDEX', str(tmp_path))
    cat, _ = ls.cone_catalog(ra0, dec0, 1.2, fetch=False)
    cd = _cd(1.48, 98.0, 1)
    img = _render(cat, (ra0, dec0), cd, (800, 1200))
    si = SessionInfo(ra_rad=1.0, dec_rad=0.5, fov_x_rad=0.02, fov_y_rad=0.01,
                     image_width=1200, image_height=800)
    assert si.has_wcs
    assert not pipeline._session_wcs_misses_stars(img, _tan_header((ra0, dec0), cd, img.shape), si)
    assert si.has_wcs
    assert pipeline._session_wcs_misses_stars(
        img, _tan_header((ra0 + 6.0, dec0 - 1.6), cd, img.shape), si)
    assert si.wcs_rejected and not si.has_wcs
