"""The survey H-alpha reference for DBE (src/halpha_reference.py): HEALPix lookup, the scale
fit and its three ways of declining, and the Phase 4 hook."""
import argparse

import numpy as np
import pytest
from astropy.io import fits

from src import halpha_reference as hr

NSIDE = 64


def test_ang2pix_nest_base_faces():
    """nside 1: the pixel is the base face (Gorski et al. 2005, fig. 4)."""
    theta = np.array([0.2, 0.2, np.pi / 2, np.pi / 2, np.pi - 0.2, np.pi - 0.2])
    phi = np.array([np.pi / 4, 3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4, 7 * np.pi / 4])
    assert hr.ang2pix_nest(1, theta, phi).tolist() == [0, 1, 4, 5, 8, 11]


def test_ang2pix_nest_equal_area_and_nesting():
    """Every pixel is hit about equally often by uniform points, and a pixel's four
    children at twice the resolution are ``4 p .. 4 p + 3`` (the NESTED property)."""
    rng = np.random.default_rng(1)
    z = rng.uniform(-1, 1, 400_000)
    theta, phi = np.arccos(z), rng.uniform(0, 2 * np.pi, z.size)
    p8 = hr.ang2pix_nest(8, theta, phi)
    counts = np.bincount(p8, minlength=12 * 64)
    assert counts.size == 12 * 64 and counts.min() > 0
    assert counts.std() / counts.mean() < 0.08          # Poisson: 1/sqrt(520) = 0.044
    assert np.array_equal(hr.ang2pix_nest(16, theta, phi) // 4, p8)


def test_icrs_to_galactic_matches_astropy():
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    rng = np.random.default_rng(2)
    ra, dec = rng.uniform(0, 360, 200), np.degrees(np.arcsin(rng.uniform(-1, 1, 200)))
    lon, lat = hr.icrs_to_galactic(ra, dec)
    g = SkyCoord(ra * u.deg, dec * u.deg, frame='icrs').galactic
    assert np.max(np.abs(lat - g.b.rad)) < 1e-7
    assert np.max(np.abs(np.angle(np.exp(1j * (lon - g.l.rad))))) < 1e-6


def _write_map(path, value_of_lb):
    """A NESTED HEALPix table whose pixels hold ``value_of_lb(l, b)`` (mean over the points
    that fall in each)."""
    rng = np.random.default_rng(3)
    z = rng.uniform(-1, 1, 2_000_000)
    lon = rng.uniform(0, 2 * np.pi, z.size)
    pix = hr.ang2pix_nest(NSIDE, np.arccos(z), lon)
    n = 12 * NSIDE * NSIDE
    s = np.bincount(pix, weights=value_of_lb(lon, np.arcsin(z)), minlength=n)
    c = np.bincount(pix, minlength=n)
    m = (s / np.maximum(c, 1)).astype(np.float32)
    col = fits.Column(name='TEMPERATURE', format='E', array=m)
    hdu = fits.BinTableHDU.from_columns([col])
    hdu.header['ORDERING'] = 'NESTED'
    hdu.header['NSIDE'] = NSIDE
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    return m


def test_load_map_and_lookup(tmp_path, monkeypatch):
    p = str(tmp_path / 'map.fits')
    _write_map(p, lambda lon, lat: 100.0 * np.cos(lat) * (1.5 + np.cos(lon)))
    monkeypatch.setenv('ORIGINSTACK_HALPHA_MAP', p)
    hr._map_cache.clear()
    m = hr.load_map(download=False)
    assert m is not None and m.size == 12 * NSIDE * NSIDE
    ra, dec = np.array([10.0, 83.8, 250.0]), np.array([41.0, -5.4, -30.0])
    lon, lat = hr.icrs_to_galactic(ra, dec)
    want = 100.0 * np.cos(lat) * (1.5 + np.cos(lon))
    assert np.allclose(hr.halpha_at(m, ra, dec), want, atol=4.0)      # one pixel is ~0.9 deg


def test_missing_map_declines_without_network(tmp_path, monkeypatch):
    """No map on disk: the download is attempted through net_query (blocked in tests) and
    the reference is declined, not raised."""
    monkeypatch.setenv('ORIGINSTACK_HALPHA_MAP', str(tmp_path / 'absent.fits'))
    hr._map_cache.clear()
    rgb = np.zeros((512, 640, 3), np.float32)
    model, note = hr.reference_model(rgb, fits.Header())
    assert model is None and 'map' in note


def _scene(seed=0, H=1024, W=1536):
    """(nebula shape in Rayleigh, gradient) on an H x W frame: a blob the quadratic cannot
    follow, on a tilted sky."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    neb = 300.0 * np.exp(-(((xx - 0.3 * W) / 260.0) ** 2 + ((yy - 0.6 * H) / 200.0) ** 2))
    neb += 150.0 * np.exp(-(((xx - 0.75 * W) / 180.0) ** 2 + ((yy - 0.3 * H) / 150.0) ** 2))
    grad = 400.0 + 0.2 * xx - 0.15 * yy + 1e-4 * (xx - W / 2) ** 2
    return neb.astype(np.float32), grad.astype(np.float32)


def test_fit_scales_recovers_the_scale():
    neb, grad = _scene()
    rng = np.random.default_rng(4)
    true = np.array([0.8, 0.35, 0.3], np.float32)
    rgb = neb[:, :, None] * true + grad[:, :, None] + rng.normal(0, 20.0, neb.shape + (3,)).astype(np.float32)
    scales, note = hr.fit_scales(rgb, neb)
    assert scales is not None, note
    assert np.allclose(scales, true, rtol=0.08)


def test_fit_scales_declines():
    neb, grad = _scene()
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 20.0, neb.shape + (3,)).astype(np.float32)
    # no emission in the field
    s, note = hr.fit_scales(grad[:, :, None] + noise, neb * 0.01)
    assert s is None and 'no H-alpha structure' in note
    # the map is itself a smooth gradient over the field: scale not measurable
    s, note = hr.fit_scales(grad[:, :, None] * np.ones(3, np.float32) + noise, grad)
    assert s is None and 'smooth gradient' in note
    # the image does not contain the map's shape
    s, note = hr.fit_scales(grad[:, :, None] + noise, neb)
    assert s is None and 'does not follow' in note


def test_phase4_hook_never_raises():
    from src.postprocess import _halpha_reference_model
    rgb = np.zeros((256, 256, 3), np.float32)
    args = argparse.Namespace(_stack_header=None, _stack_wcs=None)
    assert _halpha_reference_model(rgb, args) == (None, False)


def test_setting_is_off_by_default_and_quiet_in_monte_carlo():
    from src import cli
    from src.uncertainty import _QUIET_OFF
    args = cli.parse_args(['-d', 'x', '-o', 'y.fits'])
    assert args.dbe_halpha_reference is False
    assert 'dbe_halpha_reference' in _QUIET_OFF
    assert args.dbe_dust_reference is False
    assert 'dbe_dust_reference' in _QUIET_OFF
    assert args.dbe_narrowband_reference is False
    assert 'dbe_narrowband_reference' in _QUIET_OFF


@pytest.mark.parametrize('shape', [(64, 64, 3)])
def test_small_frame_declines(shape):
    s, note = hr.fit_scales(np.zeros(shape, np.float32), np.zeros(shape[:2], np.float32))
    assert s is None


# ------------------------------------------------------------------ the dust map
def _ring_centres(nside):
    """(theta, phi) of every RING pixel's centre, from the ring formulas (Gorski et al. 2005,
    eqs. 4-9), independent of ``ang2pix_ring``."""
    th, ph = [], []
    for i in range(1, 4 * nside):
        if i < nside:
            z, n, s = 1 - i * i / (3.0 * nside ** 2), 4 * i, 0.5
        elif i <= 3 * nside:
            z, n, s = 4.0 / 3 - 2.0 * i / (3 * nside), 4 * nside, 0.5 * ((i - nside + 1) % 2)
        else:
            k = 4 * nside - i
            z, n, s = -(1 - k * k / (3.0 * nside ** 2)), 4 * k, 0.5
        th.append(np.full(n, np.arccos(z)))
        ph.append((np.arange(n) + s) * 2 * np.pi / n)
    return np.concatenate(th), np.concatenate(ph)


@pytest.mark.parametrize('nside', [1, 2, 8, 64])
def test_ang2pix_ring_finds_every_pixel_centre(nside):
    theta, phi = _ring_centres(nside)
    assert np.array_equal(hr.ang2pix_ring(nside, theta, phi), np.arange(12 * nside * nside))


def _write_ring_map(path, value_of_lb):
    theta, phi = _ring_centres(NSIDE)
    m = value_of_lb(phi, np.pi / 2 - theta).astype(np.float32)
    # rows of 1024 values in an unnamed column, as the IRIS file has them
    hdu = fits.BinTableHDU.from_columns([fits.Column(name='T', format='1024E', array=m.reshape(-1, 1024))])
    del hdu.header['TTYPE1']
    hdu.header['ORDERING'] = 'RING'
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)


def test_dust_map_is_read_and_looked_up(tmp_path, monkeypatch):
    p = str(tmp_path / 'dust.fits')
    _write_ring_map(p, lambda lon, lat: 100.0 * np.cos(lat) * (1.5 + np.cos(lon)))
    monkeypatch.setenv('ORIGINSTACK_DUST_MAP', p)
    hr._map_cache.clear()
    m = hr.load_dust_map(download=False)
    assert m is not None and m.size == 12 * NSIDE * NSIDE
    ra, dec = np.array([10.0, 83.8, 250.0]), np.array([41.0, -5.4, -30.0])
    lon, lat = hr.icrs_to_galactic(ra, dec)
    assert np.allclose(hr.dust_at(m, ra, dec), 100.0 * np.cos(lat) * (1.5 + np.cos(lon)), atol=4.0)


def _two_maps():
    neb, grad = _scene()
    H, W = neb.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dust = 80.0 * np.exp(-(((xx - 0.6 * W) / 250.0) ** 2 + ((yy - 0.7 * H) / 170.0) ** 2))
    return neb, dust.astype(np.float32), grad


def _image(neb, dust, grad, a, d, seed=6):
    noise = np.random.default_rng(seed).normal(0, 20.0, neb.shape + (3,)).astype(np.float32)
    return (neb[:, :, None] * np.array(a, np.float32) + dust[:, :, None] * np.array(d, np.float32)
            + grad[:, :, None] + noise)


def test_fit_maps_separates_two_maps():
    neb, dust, grad = _two_maps()
    a, d = [0.8, 0.5, 0.5], [1.5, 2.0, 2.5]
    scales, note = hr.fit_maps(_image(neb, dust, grad, a, d), {'dust': (dust, 3.0), 'H-alpha': (neb, 20.0)})
    assert set(scales) == {'dust', 'H-alpha'}, note
    assert np.allclose(scales['dust'], d, rtol=0.1)
    assert np.allclose(scales['H-alpha'], a, rtol=0.1)


def test_fit_maps_leaves_out_what_the_image_does_not_follow():
    neb, dust, grad = _two_maps()
    rgb = _image(neb, dust, grad, [0, 0, 0], [1.5, 2.0, 2.5])
    scales, note = hr.fit_maps(rgb, {'dust': (dust, 3.0), 'H-alpha': (neb, 20.0)})
    assert set(scales) == {'dust'} and 'H-alpha: ' in note
    assert np.allclose(scales['dust'], [1.5, 2.0, 2.5], rtol=0.1)
    # a plain sky, a faint map, a map that is itself a gradient
    sky = _image(neb, dust, grad, [0, 0, 0], [0, 0, 0])
    assert hr.fit_maps(sky, {'dust': (dust, 3.0)})[0] == {}
    assert 'no structure' in hr.fit_maps(rgb, {'dust': (dust * 0.01, 3.0)})[1]
    assert 'smooth gradient' in hr.fit_maps(rgb, {'dust': (grad, 3.0)})[1]
    # no signal in red (an OIII-only filter): declined
    assert hr.fit_maps(_image(neb, dust, grad, [0, 0, 0], [0, 2.0, 2.0]), {'dust': (dust, 3.0)})[0] == {}


def test_missing_dust_map_declines(tmp_path, monkeypatch):
    monkeypatch.setenv('ORIGINSTACK_DUST_MAP', str(tmp_path / 'absent.fits'))
    hr._map_cache.clear()
    model, note = hr.dust_reference_model(np.zeros((512, 640, 3), np.float32), fits.Header())
    assert model is None and 'map' in note


@pytest.mark.parametrize('halpha, dust, survey, want', [
    (True, False, False, 'reference_model'), (False, True, False, 'dust'), (True, True, False, 'dust+H-alpha'),
    (False, False, True, 'survey'), (True, True, True, 'survey+H-alpha+dust')])
def test_phase4_hook_picks_the_maps_asked_for(monkeypatch, capsys, halpha, dust, survey, want):
    from src import pipeline
    from src.postprocess import _halpha_reference_model
    monkeypatch.setattr(pipeline, 'stack_header_for_phase4', lambda args: fits.Header())
    called = []
    model = np.ones((4, 4, 3), np.float32)
    monkeypatch.setattr(hr, 'reference_model', lambda rgb, h: called.append('reference_model') or (model, 'x'))
    monkeypatch.setattr(hr, 'dust_reference_model', lambda rgb, h, halpha: called.append(
        'dust+H-alpha' if halpha else 'dust') or (model, 'x'))
    monkeypatch.setattr(hr, 'narrowband_reference_model', lambda rgb, h, halpha, dust: called.append(
        'survey' + '+H-alpha' * halpha + '+dust' * dust) or (model, 'x', True))
    args = argparse.Namespace(dbe_halpha_reference=halpha, dbe_dust_reference=dust,
                              dbe_narrowband_reference=survey)
    got, from_survey = _halpha_reference_model(np.zeros((4, 4, 3), np.float32), args)
    assert got is model and from_survey is survey
    assert called == [want]


def test_reference_settings_are_in_the_phase4_cache_key():
    from src.postprocess import _early_args_read
    assert {'dbe_halpha_reference', 'dbe_dust_reference', 'dbe_narrowband_reference'} <= set(_early_args_read())


# ------------------------------------------------------------------ the narrowband survey
@pytest.fixture
def survey(tmp_path, monkeypatch):
    """An empty tile folder, and no memory of earlier tiles or failures."""
    monkeypatch.setenv('ORIGINSTACK_NSNS_DIR', str(tmp_path / 'nsns'))
    hr._map_cache.clear()
    monkeypatch.setattr(hr, '_nsns_failed', [0.0, ''])
    return tmp_path / 'nsns'


def _tile_bytes(tile):
    import io
    buf = io.BytesIO()
    fits.PrimaryHDU(np.asarray(tile, '>f4')).writeto(buf)
    return buf.getvalue()


def _put_tile(folder, line, pix, tile):
    (folder / line).mkdir(parents=True, exist_ok=True)
    (folder / line / f'Npix{pix}.fits').write_bytes(_tile_bytes(tile))


@pytest.mark.parametrize('ra, dec, pix, row, col', [
    (299.90158, 22.72115, 811, 24, 163),        # M27
    (168.69880, 55.01902, 374, 245, 358),       # M97
    (11.76385, -11.87198, 1055, 193, 225),      # NGC 246
    (62.32083, 30.77597, 75, 399, 31),          # NGC 1514
])
def test_nsns_tile_layout(survey, ra, dec, pix, row, col):
    """Catalogue positions of planetary nebulae fall on their light: tile, row and column were read
    off the real H-alpha tiles (centroid of the bright part)."""
    tile = np.zeros((512, 512), np.float32)
    tile[row - 1:row + 2, col - 1:col + 2] = 1.0
    _put_tile(survey, 'halpha', pix, tile)
    ra, dec = np.array([ra, ra]), np.array([dec, dec + 0.05])
    assert hr.nsns_at('halpha', ra, dec, download=False).tolist() == [1.0, 0.0]


def _field_header(ra=62.32, dec=30.78, shape=(1024, 1536), scale=1.5 / 3600):
    h = fits.Header()
    h['NAXIS'], h['NAXIS1'], h['NAXIS2'] = 2, shape[1], shape[0]
    h['CTYPE1'], h['CTYPE2'] = 'RA---TAN', 'DEC--TAN'
    h['CRVAL1'], h['CRVAL2'] = ra, dec
    h['CRPIX1'], h['CRPIX2'] = shape[1] / 2, shape[0] / 2
    h['CD1_1'], h['CD1_2'], h['CD2_1'], h['CD2_2'] = scale, 0.0, 0.0, scale
    return h


def _http(monkeypatch, answer):
    """Every request goes to ``answer(url)``; returns the list of the URLs asked for."""
    from src import net_query
    asked = []

    def get(url, timeout=0):
        asked.append(url)
        return answer(url)
    monkeypatch.setattr(net_query, '_http_get', get)
    return asked


def _http_error(code):
    def answer(url):
        import urllib.error
        raise urllib.error.HTTPError(url, code, 'no', None, None)
    return answer


def test_nsns_tiles_are_fetched_once_and_then_work_offline(survey, monkeypatch):
    tile = np.tile(np.arange(512, dtype=np.float32), (512, 1))
    asked = _http(monkeypatch, lambda url: _tile_bytes(tile))
    fields, why = hr.nsns_fields(_field_header(), (1024, 1536))
    assert why == '' and set(fields) == {'H-alpha', '[O III]', 'continuum'}
    assert fields['H-alpha'][0].shape == (1024, 1536) and np.isfinite(fields['H-alpha'][0]).all()
    assert asked and len(asked) == len(set(asked))
    assert all('/Norder4/Dir0/Npix' in u and u.startswith('https://alasky.cds.unistra.fr/') for u in asked)
    n = len(asked)
    hr._map_cache.clear()                       # a new run finds them on disk
    again, _ = hr.nsns_fields(_field_header(), (1024, 1536), download=False)
    assert len(asked) == n
    assert np.array_equal(again['continuum'][0], fields['continuum'][0])


def test_nsns_field_outside_the_survey_is_declined(survey, monkeypatch):
    asked = _http(monkeypatch, _http_error(404))
    fields, why = hr.nsns_fields(_field_header(dec=-40.0), (1024, 1536))
    assert fields is None and 'not covered' in why
    n = len(asked)
    assert hr.nsns_fields(_field_header(dec=-40.0), (1024, 1536))[0] is None
    assert len(asked) == n                      # not asked again in this run
    # half the field without data: declined too, a small gap filled from its surroundings
    ra, dec = np.meshgrid(np.linspace(62.0, 62.6, 80), np.linspace(30.5, 31.0, 80))
    monkeypatch.setattr(hr, 'nsns_at', lambda *a: np.where(ra < 62.3, np.nan, 7.0).astype(np.float32))
    with pytest.raises(hr._NotUsable, match='covers only 50%'):
        hr._nsns_grid('halpha', ra, dec)
    monkeypatch.setattr(hr, 'nsns_at', lambda *a: np.where(ra < 62.02, np.nan, 7.0).astype(np.float32))
    assert np.array_equal(hr._nsns_grid('halpha', ra, dec), np.full(ra.shape, 7.0, np.float32))


def test_nsns_very_wide_field_is_not_downloaded(survey, monkeypatch):
    asked = _http(monkeypatch, _http_error(404))
    fields, why = hr.nsns_fields(_field_header(scale=60.0 / 3600), (1024, 1536))        # 26 degrees
    assert fields is None and 'too wide' in why and not asked


def test_nsns_server_failure_is_not_waited_for_twice(survey, monkeypatch):
    asked = _http(monkeypatch, _http_error(503))
    fields, why = hr.nsns_fields(_field_header(), (1024, 1536))
    assert fields is None and '503' in why
    n = len(asked)
    assert 1 <= n <= 3                          # the three maps are fetched side by side
    assert '503' in hr.nsns_fields(_field_header(), (1024, 1536))[1]
    assert len(asked) == n
    assert not list(survey.rglob('*.fits*'))
    # five minutes later it is
    monkeypatch.setattr(hr, '_nsns_failed', [hr._nsns_failed[0] - 301.0, hr._nsns_failed[1]])
    hr.nsns_fields(_field_header(), (1024, 1536))
    assert len(asked) > n


def test_nsns_offline_without_tiles_is_declined(survey, monkeypatch):
    from src import net_query
    monkeypatch.setattr(net_query, '_OFFLINE', True)
    model, note, used = hr.narrowband_reference_model(np.zeros((1024, 1536, 3), np.float32), _field_header())
    assert model is None and 'offline' in note and not used


def test_nsns_damaged_tile_is_declined_by_name(survey):
    _put_tile(survey, 'oiii', 75, np.zeros((4, 4)))
    with pytest.raises(hr._NotUsable, match='Npix75'):
        hr._nsns_tile('oiii', 75)


def _three_maps():
    """H-alpha (R), [O III] (R) and continuum (R/nm) that differ in shape, and a sky gradient."""
    neb, grad = _scene()
    H, W = neb.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    oiii = 60.0 * np.exp(-(((xx - 0.45 * W) / 200.0) ** 2 + ((yy - 0.25 * H) / 180.0) ** 2))
    cont = 9.0 * np.exp(-(((xx - 0.65 * W) / 230.0) ** 2 + ((yy - 0.75 * H) / 160.0) ** 2))
    return {'H-alpha': (neb, 20.0), '[O III]': (oiii.astype(np.float32), 10.0),
            'continuum': (cont.astype(np.float32), 1.0)}, grad


def _picture(fields, grad, scales, seed=7):
    out = np.random.default_rng(seed).normal(0, 20.0, grad.shape + (3,)).astype(np.float32) + grad[:, :, None]
    for name, s in scales.items():
        out += fields[name][0][:, :, None] * np.array(s, np.float32)
    return out


def test_oiii_and_continuum_need_no_red_light():
    fields, grad = _three_maps()
    true = {'H-alpha': [0.8, 0.0, 0.0], '[O III]': [0.0, 1.5, 1.2], 'continuum': [0.0, 9.0, 14.0]}
    scales, note = hr.fit_maps(_picture(fields, grad, true), fields)
    assert set(scales) == set(true), note
    for name, s in true.items():
        assert np.allclose(scales[name], s, atol=0.1 * max(s)), (name, scales[name])
    # none of the three in the picture: none used, each said why
    scales, note = hr.fit_maps(_picture(fields, grad, {}), fields)
    assert scales == {} and note.count('does not follow the map') == 3


def test_narrowband_model_is_the_light_in_the_picture(survey, monkeypatch):
    fields, grad = _three_maps()
    true = {'H-alpha': [0.8, 0.2, 0.2], '[O III]': [0.0, 1.5, 1.2], 'continuum': [12.0, 12.0, 14.0]}
    rgb = _picture(fields, grad, true)
    monkeypatch.setattr(hr, 'nsns_fields', lambda *a: (dict(fields), ''))
    model, note, used = hr.narrowband_reference_model(rgb, _field_header())
    want = sum(fields[n][0][:, :, None] * np.array(s, np.float32) for n, s in true.items())
    assert model.dtype == np.float32 and model.shape == rgb.shape
    assert np.abs(model - want).max() < 0.1 * want.max()
    assert used and 'Stefan Ziegenbalg' in note         # the licence asks for the credit


def test_dust_alone_does_not_count_as_the_survey(monkeypatch):
    """Fitted beside the survey, only the dust map matches the picture: no credit, and the sky fits
    keep their rule for faint nebula."""
    fields, grad = _three_maps()
    dust = 6.0 * fields['continuum'][0][::-1]
    rgb = _picture({**fields, 'dust': (dust, 3.0)}, grad, {'dust': [4.0, 4.0, 5.0]})
    monkeypatch.setattr(hr, 'nsns_fields', lambda *a: (dict(fields), ''))
    monkeypatch.setattr(hr, 'load_dust_map', lambda download=True: 'map')
    monkeypatch.setattr(hr, 'field_map', lambda *a, **k: dust)
    model, note, used = hr.narrowband_reference_model(rgb, _field_header(), dust=True)
    assert model is not None and used is False and 'Ziegenbalg' not in note, note


@pytest.mark.parametrize('halpha, dust, want', [
    (False, False, None), (True, False, 'halpha'), (False, True, 'dust'), (True, True, 'dust+halpha')])
def test_other_maps_stand_in_outside_the_survey(monkeypatch, halpha, dust, want):
    monkeypatch.setattr(hr, 'nsns_fields', lambda *a: (None, 'the field is not covered by the survey'))
    monkeypatch.setattr(hr, 'reference_model', lambda rgb, h, download: ('halpha', 'x'))
    monkeypatch.setattr(hr, 'dust_reference_model', lambda rgb, h, halpha, download: (
        'dust+halpha' if halpha else 'dust', 'x'))
    model, note, used = hr.narrowband_reference_model(np.zeros((8, 8, 3), np.float32), _field_header(), halpha, dust)
    assert model == want and 'not covered' in note and used is False
