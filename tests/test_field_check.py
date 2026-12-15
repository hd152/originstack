"""--field-check (src/field_check.py) and its two network helpers, with every service mocked."""
import argparse
import io
import json
from datetime import datetime

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from src import field_check as fc
from src import net_query

# A real SkyBoT answer (-mime=text -output=all, 2026-12-01), trimmed to three objects.
SKYBOT_TEXT = """# Flag: 1
# Ticket: 188340399215271308
# Num | Name | RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec) | dRA(arcsec/h) | dDEC(arcsec/h) | Dg(ua) | Dh(ua) | Phase(deg) | SunElong(deg) | x(au) | y(au) | z(au) | vx(au/d) | vy(au/d) | vz(au/d) | Ref. Epoch(JD)
 408153 | 2013 CQ126 | 01 59 33.3979 | +11 55 43.545 | MB>Inner | 21.6 | 0.081 | 467.068 | -38.3205 | -12.896 | 1.34 | 2.33 | 3.50 | 8.21 | 2.05 | 1.01 | 0.43 | -0.005 | 0.008 | 0.003 | 2460600
 - | 2024 RT202 | 02 00 29.9620 | +12 03 37.768 | MB>Outer | 21.1 | 0.031 | 490.547 | -25.4155 | -20.909 | 2.09 | 3.08 | 2.73 | 8.47 | 2.68 | 1.39 | 0.5 | 0 | 0 | 0 | 2460600
 821 | Fanny | 02 00 29.2467 | -02 16 57.623 | MB>Middle | 16.4 | 0.012 | 900.0 | -30.0 | 1.0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 2460600
"""


def test_parse_skybot_text():
    rows = net_query.parse_skybot_text(SKYBOT_TEXT)
    assert [r['name'] for r in rows] == ['2013 CQ126', '2024 RT202', 'Fanny']
    assert rows[0]['number'] == '408153' and rows[1]['number'] is None
    assert rows[0]['ra'] == pytest.approx((1 + 59 / 60 + 33.3979 / 3600) * 15)
    assert rows[0]['dec'] == pytest.approx(11 + 55 / 60 + 43.545 / 3600)
    assert rows[2]['dec'] == pytest.approx(-(2 + 16 / 60 + 57.623 / 3600))
    assert rows[0]['v_mag'] == 21.6 and rows[0]['dra_arcsec_h'] == pytest.approx(-38.3205)


def test_parse_skybot_text_no_objects():
    assert net_query.parse_skybot_text("# Flag: 0\n# Ticket: 1\nNo solar system object was found\n") == []


def test_network_helpers_fail_soft_offline():
    net_query.set_offline(True)
    try:
        assert net_query.skybot_cone_search(10, 10, 0.5, 2460600.5) is None
        assert net_query.hips2fits_cutout('CDS/P/DSS2/red', 10, 10, 0.01, 32) is None
    finally:
        net_query.set_offline(False)


def _rows(n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        g = 11 + 0.1 * i
        off = rng.normal(0, 0.02)
        rows.append({'source_id': i, 'x': 10.0 * i, 'y': 5.0, 'ra_deg': 1.0, 'dec_deg': 2.0,
                     'gaia_g': g, 'gaia_bp': g + 0.3, 'gaia_rp': g - 0.4, 'saturated': 0,
                     'mag_g': g + off, 'mag_r': g - 0.4 + off, 'mag_b': g + 0.3 + off,
                     'magerr_g': 0.01, 'snr_g': 100.0})
    return rows


def test_brightness_changes_flag_a_star_that_faded_in_every_channel():
    rows = _rows()
    for ch, d in (('g', 0.6), ('r', 0.55), ('b', 0.65)):
        rows[7][f'mag_{ch}'] += d
    rows[12]['mag_g'] -= 0.8               # one channel only: not a brightness change
    out, stats = fc.find_brightness_changes(rows, np.zeros(len(rows), bool))
    assert [c['source_id'] for c in out] == [7]
    assert out[0]['direction'] == 'fainter' and out[0]['delta_mag'] == pytest.approx(0.6, abs=0.05)
    assert stats['n_checked'] == 40


def test_brightness_changes_skip_blends_and_saturated_stars():
    rows = _rows()
    for ch in 'grb':
        rows[7][f'mag_{ch}'] += 0.6
        rows[8][f'mag_{ch}'] += 0.6
    rows[8]['saturated'] = 1
    blended = np.zeros(len(rows), bool)
    blended[7] = True
    out, _ = fc.find_brightness_changes(rows, blended)
    assert out == []


def test_blended_mask():
    match_xy = np.array([[10.0, 10.0], [50.0, 50.0]])
    gaia_xy = np.array([[10.0, 10.0], [13.0, 10.0], [50.0, 50.0], [53.0, 50.0]])
    gaia_g = np.array([12.0, 13.0, 12.0, 17.0])          # second neighbour too faint to matter
    np.testing.assert_array_equal(fc.blended_mask(match_xy, np.array([12.0, 12.0]), gaia_xy,
                                                  gaia_g, 5.0), [True, False])


def test_unmatched_sources_drops_matched_halo_edge_and_odd_shapes():
    gaia_xy = np.array([[100.0, 100.0], [300.0, 300.0]] + [[50.0 + 7 * i, 400.0] for i in range(30)])
    gaia_g = np.array([8.0, 15.0] + [15.0] * 30)
    det = [[100.5, 100.0], [300.0, 300.5], [120.0, 100.0],          # matched, matched, halo of the G=8 star
           [250.0, 150.0], [251.0, 400.0 - 200], [3.0, 3.0], [400.0, 60.0]]
    det += [[50.0 + 7 * i, 400.2] for i in range(30)]
    det_xy = np.array(det)
    snr = np.full(len(det), 50.0)
    shape = np.tile([0.6, 0.0], (len(det), 1)) + np.random.default_rng(0).normal(0, 0.02, (len(det), 2))
    shape[6] = [0.2, 0.9]                                            # a hot-pixel-like shape
    idx, counts = fc.unmatched_sources(det_xy, snr, shape, gaia_xy, gaia_g, (500, 500), fwhm=3.0,
                                       edge=10, complete_mask=np.ones(len(det), bool))
    assert sorted(idx.tolist()) == [3, 4]
    assert counts['unmatched'] == 4        # the halo, the two real ones, the odd shape (edge excluded)


def test_flattened_cores_finds_saturated_stars_without_a_keyword():
    g = np.linspace(9, 16, 40)
    peak = 1000 * 10 ** (-0.4 * (g - 12))
    clipped = np.minimum(peak, 3000.0) * np.random.default_rng(0).uniform(0.97, 1.0, 40)
    flat = fc.flattened_cores(clipped)               # cores clip at ~3000 for G < ~10.8
    assert flat[g < 10.8].all() and not flat[g > 11.5].any()
    assert not fc.flattened_cores(peak).any()        # no pile-up at the top: nothing clipped


def test_on_extended_light():
    rng = np.random.default_rng(3)
    sky = rng.normal(0, 1.0, 50)
    sky[5] = 40.0                                     # a star on a galaxy's disk
    out = fc.on_extended_light(sky, np.full(50, 1.0))
    assert out.tolist() == [i == 5 for i in range(50)]


def test_stack_depth():
    snr = np.array([50, 30, 20, 12, 9, 8, 6.5, 6, 5.5, 5.2, 5.1, 6.8])
    mag = 20 - 2.5 * np.log10(snr / 5)
    assert fc.stack_depth(mag, snr) == pytest.approx(20 - 2.5 * np.log10(6.0 / 5), abs=0.1)
    assert fc.stack_depth(np.full(3, np.nan), np.full(3, 6.0)) is None


def _fits_bytes(img):
    buf = io.BytesIO()
    fits.PrimaryHDU(img.astype(np.float32)).writeto(buf)
    return buf.getvalue()


def test_survey_shows_source():
    rng = np.random.default_rng(1)
    sky = rng.normal(100, 2, (64, 64))
    yy, xx = np.mgrid[0:64, 0:64]
    star = sky + 80 * np.exp(-((yy - 31.5) ** 2 + (xx - 31.5) ** 2) / 4.0)
    assert fc.survey_shows_source(_fits_bytes(star), core_arcsec=3.0, fov_arcsec=64.0) is True
    assert fc.survey_shows_source(_fits_bytes(sky), core_arcsec=3.0, fov_arcsec=64.0) is False
    assert fc.survey_shows_source(None, 3.0, 64.0) is None
    assert fc.survey_shows_source(b"not fits", 3.0, 64.0) is None


@pytest.mark.parametrize("args, expect", [
    ((True, None, None, None), "known"),
    ((False, 1, ("", ""), False), "known"),
    ((False, 0, ("SN 2026abc", "SN"), False), "known_transient"),
    ((False, 0, ("NGC 1", "G"), True), "uncatalogued"),
    ((False, 0, ("", ""), False), "new"),
    ((False, None, ("", ""), False), "new"),            # south of PS1: survey image decides
    ((False, None, None, None), "unchecked"),
])
def test_classify_candidate(args, expect):
    assert fc.classify_candidate(*args)[0] == expect


def _wcs_header(h, w, ra=180.0, dec=30.0, scale_arcsec=1.5):
    hdr = fits.Header()
    hdr.update({'NAXIS': 2, 'NAXIS1': w, 'NAXIS2': h, 'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN',
                'CRVAL1': ra, 'CRVAL2': dec, 'CRPIX1': w / 2 + 0.5, 'CRPIX2': h / 2 + 0.5,
                'CDELT1': -scale_arcsec / 3600, 'CDELT2': scale_arcsec / 3600})
    return hdr


def test_track_observations_and_ades(tmp_path):
    from src.photometry_core import _celestial_wcs
    wcs = _celestial_wcs(_wcs_header(400, 400))
    det = np.array([[0, 0.0, 0, 0, 9], [1, 60.0, 0, 0, 9]])
    track = {'x0': 100.0, 'y0': 120.0, 'vx': 0.5, 'vy': 0.0, 't_mid': 30.0, 'detections': det,
             'rms_px': 0.3}
    obs = fc.track_observations(track, (10, 20), wcs, datetime(2026, 11, 2, 21, 0, 0))
    assert len(obs) == 3
    assert obs[0]['x'] == pytest.approx(100 - 15 + 20) and obs[2]['x'] == pytest.approx(100 + 15 + 20)
    assert obs[1]['time'] == datetime(2026, 11, 2, 21, 30)
    assert obs[0]['ra'] > obs[2]['ra']                       # +x is west on this north-up header
    path = tmp_path / "a.psv"
    fc.write_ades_psv(str(path), [{'trk_sub': 'OS310101', 'observations': obs, 'rms_px': 0.3,
                                   'number': None, 'designation': None, 'remark': 'unidentified'},
                                  {'trk_sub': 'x', 'observations': obs[:1], 'rms_px': 0.3,
                                   'number': '821', 'designation': None}], 'k88', 1.5)
    lines = path.read_text().splitlines()
    assert lines[0] == "# version=2017" and "! mpcCode K88" in lines
    head = next(i for i, ln in enumerate(lines) if ln.startswith("permID"))
    data = lines[head + 1:]
    assert len(data) == 4
    assert all(ln.count('|') == lines[head].count('|') for ln in data)
    assert data[0].split('|')[2].strip() == 'OS310101' and data[3].split('|')[0].strip() == '821'
    assert data[1].split('|')[5].strip() == '2026-11-02T21:30:00.000Z'


def _star(img, x, y, flux, sigma=1.4):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    img += (flux / (2 * np.pi * sigma ** 2)) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))


class _Frame:
    def __init__(self, t):
        self.header = {'DATE-OBS': t}


def _synthetic_field(monkeypatch, wcs_shift_px=0.0):
    """A synthetic field: 70 Gaia stars, one of which is 0.7 mag fainter tonight (and in VSX),
    plus one star Gaia does not list (and the survey image does not show). The returned
    header's WCS is ``wcs_shift_px`` off in x."""
    from src.photometry_core import _celestial_wcs
    H = W = 420
    hdr = _wcs_header(H, W)
    wcs = _celestial_wcs(hdr)
    rng = np.random.default_rng(7)
    xs = rng.uniform(30, W - 30, 70)
    ys = rng.uniform(30, H - 30, 70)
    # keep the stars apart so none is a blend
    keep = [0]
    for i in range(1, 70):
        if np.min(np.hypot(xs[keep] - xs[i], ys[keep] - ys[i])) > 25:
            keep.append(i)
    xs, ys = xs[keep], ys[keep]
    g = rng.uniform(12.5, 16.0, len(xs))
    lum = np.zeros((H, W))
    faded = 3
    for i, (x, y, m) in enumerate(zip(xs, ys, g)):
        _star(lum, x, y, 10 ** (-0.4 * (m - 25.0)) * (10 ** (-0.4 * 0.7) if i == faded else 1.0))
    new_x, new_y = 200.0, 210.0
    while np.min(np.hypot(xs - new_x, ys - new_y)) < 30:
        new_x += 17
    _star(lum, new_x, new_y, 10 ** (-0.4 * (14.0 - 25.0)))
    img = np.repeat((lum + 100 + rng.normal(0, 2.0, lum.shape))[..., None], 3, axis=2)
    ra, dec = wcs.all_pix2world(xs, ys, 0)
    gaia = Table({'source_id': np.arange(len(xs)), 'ra': ra, 'dec': dec, 'phot_g_mean_mag': g,
                  'phot_bp_mean_mag': g, 'phot_rp_mean_mag': g})

    def gaia_cone(ra0, dec0, radius, columns, max_rows=500, require_not_null=None,
                  order_by="phot_g_mean_mag", min_mag=None):
        return gaia[list(columns)]

    vra, vdec = wcs.all_pix2world([xs[faded]], [ys[faded]], 0)
    vsx = Table({'Name': ['V0001 Test'], 'Type': ['M'], 'max': [12.0], 'min': [16.0],
                 'Period': [300.0], 'RAJ2000': vra, 'DEJ2000': vdec})

    def vizier(ra0, dec0, radius, catalog, columns, max_rows=500, order_by=None):
        return vsx if catalog == 'B/vsx/vsx' else Table({c: [] for c in columns})

    blank = _fits_bytes(np.random.default_rng(2).normal(100, 2, (64, 64)))
    monkeypatch.setattr(net_query, 'gaia_cone_search', gaia_cone)
    monkeypatch.setattr(net_query, 'vizier_cone_search', vizier)
    monkeypatch.setattr(net_query, 'simbad_cone_search',
                        lambda *a, **k: Table({'main_id': [], 'otype': []}))
    monkeypatch.setattr(net_query, 'hips2fits_cutout',
                        lambda hips, r, d, fov, size, fmt='jpg', timeout=30: blank if fmt == 'fits' else None)
    monkeypatch.setattr(net_query, 'skybot_cone_search', lambda *a, **k: [])
    args = argparse.Namespace(_halves=None, _moving_result=None, _session_info=None,
                              _inferred_target='Test field')
    final = [_Frame('2026-11-02T21:00:00'), _Frame('2026-11-02T22:00:00')]
    hdr = hdr.copy()
    hdr['CRPIX1'] += wcs_shift_px
    return img, hdr, args, final, faded, new_x, new_y


def test_run_field_check_end_to_end(tmp_path, monkeypatch):
    img, hdr, args, final, faded, new_x, new_y = _synthetic_field(monkeypatch)
    H, W = img.shape[:2]
    out = tmp_path / 'stack.fits'
    res = fc.run_field_check(img, hdr, args, str(out), final,
                             preview=np.zeros((H, W, 3), np.uint8))
    assert res is not None
    assert res['mid_utc'] == '2026-11-02T21:30:00'
    news = [c for c in res['new_sources'] if c['class'] == 'new']
    assert len(news) == 1 and abs(news[0]['x'] - new_x) < 2 and abs(news[0]['y'] - new_y) < 2
    assert [c['source_id'] for c in res['brightness_changes']] == [faded]
    assert res['brightness_changes'][0]['vsx'] == 'V0001 Test (M)'
    assert any(v['name'] == 'V0001 Test' for v in res['known_variables'])
    assert any('half-stacks' in n for n in res['notes'])
    data = json.loads((tmp_path / 'stack_field_check.json').read_text())
    assert data['summary']['new'] == 1 and '_stamp_own' not in data['new_sources'][0]
    html_text = (tmp_path / 'stack_field_check.html').read_text(encoding='utf-8')
    assert 'Sources no catalogue explains' in html_text and 'data:image/jpeg;base64' in html_text
    assert (tmp_path / 'stack_field_check.jpg').exists()
    assert not (tmp_path / 'stack_mpc_ades.psv').exists()       # no movers


def test_wcs_agreement():
    rng = np.random.default_rng(3)
    stars = rng.uniform(0, 1000, (150, 2))
    snr = rng.uniform(20, 500, 150)
    assert fc.wcs_agreement(stars + 0.3, snr, stars, 4.0) == 1.0
    assert fc.wcs_agreement(stars + [10.0, 0.0], snr, stars, 4.0) < 0.1
    assert fc.wcs_agreement(stars[:10], snr[:10], stars, 4.0) is None     # too few to judge
    assert fc.wcs_match_radius(2.0) == 2.0 and fc.wcs_match_radius(6.0) == 3.0


def test_run_field_check_refuses_a_wcs_that_misses_the_stars(tmp_path, monkeypatch, capsys):
    """5 px off: Gaia still matches the stars for photometry (radius 2 FWHM), but every star
    would be a "new source". The check skips itself and writes nothing."""
    img, hdr, args, final, *_ = _synthetic_field(monkeypatch, wcs_shift_px=5.0)
    H, W = img.shape[:2]
    res = fc.run_field_check(img, hdr, args, str(tmp_path / 'stack.fits'), final,
                             preview=np.zeros((H, W, 3), np.uint8))
    assert res is None
    assert 'does not put Gaia stars on' in capsys.readouterr().out
    assert not (tmp_path / 'stack_field_check.json').exists()


def test_run_field_check_uses_the_survey_image_when_there_is_one(tmp_path, monkeypatch):
    """With a survey image of the field the new-source search compares against it, not the
    catalogues: a source on a galaxy (the catalogue route's blind spot) is found, and the deep
    Gaia list is not needed (here it fails, as ESA's archive does under load)."""
    from src import survey_compare
    from src.photometry_core import _celestial_wcs
    H = W = 480
    hdr = _wcs_header(H, W)
    wcs = _celestial_wcs(hdr)
    rng = np.random.default_rng(11)
    xs, ys = rng.uniform(30, W - 30, 400), rng.uniform(30, H - 30, 400)
    keep = [0]
    for i in range(1, len(xs)):
        if np.min(np.hypot(xs[keep] - xs[i], ys[keep] - ys[i])) > 18:
            keep.append(i)
    xs, ys = xs[keep], ys[keep]
    g = rng.uniform(12.5, 17.5, len(xs))
    gal = (240.0, 240.0)
    far = np.hypot(xs - gal[0], ys - gal[1]) > 70
    xs, ys, g = xs[far], ys[far], g[far]
    own = np.zeros((H, W))
    sur = np.zeros((H // 2, W // 2))
    for x, y, m in zip(xs, ys, g):
        f = 10 ** (-0.4 * (m - 25.0))
        _star(own, x, y, f)
        _star(sur, x / 2 - 0.25, y / 2 - 0.25, f ** 0.85, sigma=0.6)
    yy, xx = np.mgrid[0:H, 0:W]
    own += 300 * np.exp(-((xx - gal[0]) ** 2 + (yy - gal[1]) ** 2) / (2 * 35.0 ** 2))
    yb, xb = np.mgrid[0:H // 2, 0:W // 2]
    sur += 300 ** 0.85 * np.exp(-((xb - gal[0] / 2) ** 2 + (yb - gal[1] / 2) ** 2) / (2 * 17.5 ** 2))
    sn = (gal[0] + 25.0, gal[1] - 20.0)
    _star(own, sn[0], sn[1], 10 ** (-0.4 * (14.5 - 25.0)))
    img = np.repeat((own + 100 + rng.normal(0, 2.0, own.shape))[..., None], 3, axis=2)
    sur = sur + 5 + rng.normal(0, 0.3, sur.shape)
    bright = g < 16.0                                     # the photometry match's Gaia stars
    ra, dec = wcs.all_pix2world(xs[bright], ys[bright], 0)
    gaia = Table({'source_id': np.arange(bright.sum()), 'ra': ra, 'dec': dec,
                  'phot_g_mean_mag': g[bright], 'phot_bp_mean_mag': g[bright],
                  'phot_rp_mean_mag': g[bright]})

    def gaia_cone(ra0, dec0, radius, columns, max_rows=500, require_not_null=None,
                  order_by="phot_g_mean_mag", min_mag=None):
        return None if max_rows >= fc.GAIA_DEEP_ROWS else gaia[list(columns)]

    asked = []

    def vizier(ra0, dec0, radius, catalog, columns, max_rows=500, order_by=None):
        asked.append(catalog)
        return Table({c: [] for c in columns})

    monkeypatch.setattr(net_query, 'gaia_cone_search', gaia_cone)
    monkeypatch.setattr(net_query, 'vizier_cone_search', vizier)
    monkeypatch.setattr(net_query, 'simbad_cone_search',
                        lambda *a, **k: Table({'main_id': ['NGC 9999'], 'otype': ['G']}))
    monkeypatch.setattr(net_query, 'hips2fits_cutout', lambda *a, **k: None)
    monkeypatch.setattr(net_query, 'skybot_cone_search', lambda *a, **k: [])
    monkeypatch.setattr(survey_compare, 'fetch_survey', lambda header, shape, dec0: (sur, ''))
    args = argparse.Namespace(_halves=None, _moving_result=None, _session_info=None,
                              _inferred_target='Test galaxy')
    res = fc.run_field_check(img, hdr, args, str(tmp_path / 'stack.fits'),
                             [_Frame('2026-11-02T21:00:00')], preview=None)
    assert res is not None and res['survey_image'] == 'Pan-STARRS1 g'
    news = [c for c in res['new_sources'] if c['class'] == 'new']
    assert len(news) == 1, (res['new_source_counts'], res['method'][-300:])
    assert abs(news[0]['x'] - sn[0]) < 2 and abs(news[0]['y'] - sn[1]) < 2
    assert 'Pan-STARRS1 g' in news[0]['note'] and 'NGC 9999' in news[0]['note']
    assert 'II/349/ps1' not in asked                      # no per-candidate catalogue lookup
    assert not any('no new-source check' in n for n in res['notes'])
    assert 'Pan-STARRS1 g' in res['method']


def test_markers_for_lists_every_finding_with_its_details():
    res = {
        'new_sources': [
            {'x': 1.0, 'y': 2.0, 'ra': 10.0, 'dec': 20.0, 'snr': 14.0, 'mag': 17.2, 'class': 'new',
             'note': 'in no catalogue checked and not in the survey image'},
            {'x': 3.0, 'y': 4.0, 'ra': 10.0, 'dec': 20.0, 'snr': 9.0, 'mag': float('nan'),
             'class': 'known', 'note': 'in Pan-STARRS'}],
        'brightness_changes': [{'x': 5.0, 'y': 6.0, 'ra': 1.0, 'dec': 2.0, 'source_id': 7,
                                'gaia_g': 12.0, 'measured_g': 12.7, 'delta_mag': 0.7,
                                'significance': 14.0, 'direction': 'fainter', 'vsx': 'V1 Test (M)'}],
        'solar_system': [{'name': 'Fanny', 'number': '821', 'v_mag': 16.4, 'class': 'MB', 'x': 9.0,
                          'y': 9.0, 'seen': 'track', 'track': 1},
                         {'name': '2010 OQ46', 'number': None, 'v_mag': 21.6, 'class': 'MB',
                          'x': 20.0, 'y': 30.0, 'seen': 'too faint'}],
    }
    movers = [{'track': 1, 'x': 9.0, 'y': 9.0, 'ra': 1.0, 'dec': 2.0, 'speed_arcsec_min': 0.5,
               'n_frames': 12, 'identified': '821 Fanny',
               'observations': [{'x': 8.0, 'y': 8.0}, {'x': 10.0, 'y': 10.0}]}]
    m = fc.markers_for(res, movers)
    kinds = [x['kind'] for x in m]
    assert kinds == ['new', 'fainter', 'mover', 'asteroid']        # the catalogued source is not marked
    assert 'G 17.2' in m[0]['detail'] and 'survey image' in m[0]['detail']
    assert m[1]['label'] == '+0.7 mag' and 'V1 Test' in m[1]['detail']
    assert m[2]['label'] == '821 Fanny' and m[2]['track'] == [(8.0, 8.0), (10.0, 10.0)]
    assert m[3]['label'] == '2010 OQ46 V21.6 (too faint)' and 'too faint' in m[3]['detail']


def test_a_candidate_wider_than_the_stars_is_taken_as_extended():
    # a small background galaxy: Gaia measures its core, the aperture all of it -> "brighter"
    from src.field_check import broader_than_stars
    from tests._helpers import star_field
    rng = np.random.default_rng(7)
    stars = [(rng.uniform(20, 280), rng.uniform(20, 380), 800.0) for _ in range(40)]
    img = star_field((300, 400), stars, 1.5, bg=100.0, noise=2.0, rng=rng, dtype=np.float64)
    yy, xx = np.mgrid[:300, :400]
    img += 600.0 * np.exp(-((yy - 150) ** 2 + (xx - 200) ** 2) / (2 * 2.6 ** 2))   # wide source
    star_xy = np.array([[x, y] for y, x, _a in stars])
    cand = np.array([[200.0, 150.0], star_xy[0]])
    wide = broader_than_stars(img, cand, star_xy)
    assert wide.tolist() == [True, False]
    assert not broader_than_stars(img, cand, star_xy[:5]).any()      # too few stars to judge
