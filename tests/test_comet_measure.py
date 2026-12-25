"""Comet measurements (--comet-measure): pieces with known answers, then a synthetic session."""
import csv
import json
import math
import types

import numpy as np
import pytest

from src import comet_measure as cm

SCALE = 3.0                       # arcsec per pixel
SHAPE = (420, 520)
ZP = 20.0


def test_profile_fill_and_aperture_on_a_known_coma():
    yy, xx = np.indices((201, 201)).astype(float)
    r = np.maximum(np.hypot(xx - 100.0, yy - 100.0), 0.5)
    coma = 100.0 / r
    # F(<R) = 2 pi k R for k / r
    assert cm.aperture_sum(coma, 100.0, 100.0, 40.0) == pytest.approx(2 * math.pi * 100 * 40, rel=0.02)
    holed = coma.copy()
    holed[95:106, 118:130] = np.nan
    full = cm.fill_holes(holed, 100.0, 100.0)
    assert np.isfinite(full).all()
    assert cm.aperture_sum(full, 100, 100, 40) == pytest.approx(cm.aperture_sum(coma, 100, 100, 40), rel=0.003)
    prof = cm.radial_profile(holed, 100.0, 100.0, 80.0)
    assert prof[50] == pytest.approx(2.0, rel=0.02)
    assert cm.profile_slope(np.arange(81.0), prof, 5, 60) == pytest.approx(-1.0, abs=0.02)


def test_ring_sky_ignores_a_missing_side():
    img = np.full((201, 201), 7.0)
    img[:, 150:] = np.nan
    assert cm.ring_sky(img, 100, 100, 60, 90) == 7.0
    img[:, 60:] = np.nan
    assert math.isnan(cm.ring_sky(img, 160, 100, 20, 40))


def test_afrho_of_a_worked_example():
    # C/1995 O1 style numbers: r = 1 au, delta = 1 au, rho = 10^4 km, m = 10 on the solar scale
    want = (2 * 1.495978707e13) ** 2 / 1e9 * 10 ** (0.4 * (-26.90 - 10.0))
    assert cm.afrho_cm(10.0, 1.0, 1.0, 1e4) == pytest.approx(want) == pytest.approx(1552, rel=0.01)
    # a steady 1/rho coma has the same value in every aperture: twice the radius, twice the light
    assert cm.afrho_cm(10.0 - 2.5 * math.log10(2), 1.0, 1.0, 2e4) == pytest.approx(want)


def test_horizons_geometry_reads_the_row_and_retries_a_periodic_comet(monkeypatch):
    from src import net_query
    row = ("$$SOE\n 2025-Oct-18 02:00, , ,   0.937750659216, 29.4571936,  0.26472313660127, "
           "-6.0215565,   95.0111,\n$$EOE")
    asked = []

    def get(url, timeout=0):
        asked.append(url)
        return json.dumps({'result': row if len(asked) > 1 else 'Matching small-bodies: ...'}).encode()
    monkeypatch.setattr(net_query, '_http_get', get)
    g = net_query.horizons_geometry('12P', '2025-10-18T02:00:20')
    assert g == {'r_au': 0.937750659216, 'delta_au': 0.26472313660127, 'phase_deg': 95.0111}
    assert 'DES%3D12P' in asked[1] and 'SITE_COORD' not in ''.join(asked)


# ── a whole session ───────────────────────────────────────────────────

def _session(rng, mags=(11.0,) * 24, colour=(1.25, 1.0, 0.8), drift=(2.0, 1.2)):
    """Frames with stars of G 9-14 (zero point ZP in every channel for the Sun's colour) and a 1/r
    coma holding ``mags[j]`` within 30" in green; ``colour``: its R, G, B light against sunlight."""
    from tests.test_double_star import _wcs_cards
    h, w = SHAPE
    cards = _wcs_cards(SHAPE, 15.0)
    for k in ('CD1_1', 'CD1_2', 'CD2_1', 'CD2_2'):
        cards[k] = (cards[k][0] * SCALE, '')
    n_star = 260
    sx, sy = rng.uniform(5, w - 5, n_star), rng.uniform(5, h - 5, n_star)
    g = rng.uniform(9.0, 14.0, n_star)
    bp_rp = rng.uniform(0.4, 1.6, n_star)
    # none of them over the nucleus itself: that case has its own test
    way = np.stack([230.0 + drift[0] * np.arange(len(mags)), 190.0 + drift[1] * np.arange(len(mags))], 1)
    near = np.array([np.hypot(*(way - (x, y)).T).min() for x, y in zip(sx, sy)])
    g[near < 22] += 6.0
    sig = 1.3
    star = np.zeros((h, w, 3), np.float32)
    yy, xx = np.indices((h, w)).astype(np.float32)
    for x, y, m, c in zip(sx, sy, g, bp_rp):
        a, b = max(0, int(y) - 9), max(0, int(x) - 9)
        s = np.s_[a:int(y) + 10, b:int(x) + 10]
        psf = np.exp(-((xx[s] - x) ** 2 + (yy[s] - y) ** 2) / (2 * sig * sig)) / (2 * math.pi * sig * sig)
        for ch, ct in enumerate((0.5, 0.0, -0.6)):              # redder stars are brighter in red
            star[s + (ch,)] += psf * 10 ** (0.4 * (ZP - m + ct * (c - cm.SOLAR_BP_RP)))
    frames, final, track = [], [], []
    for j, m in enumerate(mags):
        cx, cy = 230.0 + drift[0] * j, 190.0 + drift[1] * j
        r = np.maximum(np.hypot(xx - cx, yy - cy), 0.6)
        coma = np.where(r < 55, 1.0 / r, 0.0).astype(np.float64)  # gone before the sky ring
        coma *= 10 ** (0.4 * (ZP - m)) / cm.aperture_sum(coma, cx, cy, 30.0 / SCALE)
        img = star + (coma[..., None] * np.array(colour)) + np.array([300.0, 260.0, 240.0])
        frames.append((img + rng.normal(0, 0.25, img.shape)).astype(np.float32))
        final.append(types.SimpleNamespace(path=f'l{j}.fits', metrics={}, header={
            'DATE-OBS': f'2025-10-18T02:{2 * j:02d}:00', 'EXPTIME': 10.0}))
        track.append((cy, cx))
    track = np.array(track)
    info = {'nucleus_aligned': tuple(track[0] + 0.7), 'track': track - track[0]}   # a little off
    gm = types.SimpleNamespace(x=sx, y=sy, g=g, bp=bp_rp, rp=np.zeros(n_star), variable=None,
                               fwhm=2.355 * sig)
    keep = (sx > 30) & (sx < w - 30) & (sy > 30) & (sy < h - 30)
    for f in ('x', 'y', 'g', 'bp', 'rp'):
        setattr(gm, f, getattr(gm, f)[keep])
    return frames, final, info, gm, cards, (sx, sy, g), track


def _run(monkeypatch, tmp_path, session, **over):
    from src import net_query, photometry
    from src.photometry_timeseries import _cropped_session_wcs_header
    from src.wcs import WCS
    frames, final, info, gm, cards, (sx, sy, g), _t = session
    w = WCS(_cropped_session_wcs_header(None, SHAPE, 0, 0, stack_wcs=cards)).celestial
    ra, dec = (np.asarray(v, float) for v in w.all_pix2world(sx, sy, 0))
    monkeypatch.setattr(photometry, 'match_gaia_field', lambda *a, **k: gm)
    monkeypatch.setattr(cm, '_gaia_field', lambda *a: (ra, dec, g))
    monkeypatch.setattr(net_query, 'is_offline', lambda: False)
    monkeypatch.setattr(net_query, 'horizons_geometry',
                        lambda *a, **k: {'r_au': 1.0, 'delta_au': 0.5, 'phase_deg': 60.0})
    args = types.SimpleNamespace(comet_designation='C/2025 R2', _stack_wcs=cards, **over)
    n = len(frames)
    out = cm.run_comet_measure(final, list(range(n)), frames, [(0.0, 0.0)] * n, [None] * n, None,
                               (0, SHAPE[0], 0, SHAPE[1]), np.mean(frames, axis=0), None, args,
                               str(tmp_path / 'c.fits'), info)
    return out, w


def test_a_comet_of_known_brightness_colour_and_place(monkeypatch, tmp_path, capsys):
    ses = _session(np.random.default_rng(4))
    r, w = _run(monkeypatch, tmp_path, ses)
    q = r['session']
    assert q['mag_30'] == pytest.approx(11.0, abs=0.05)
    assert q['mag_60'] == pytest.approx(11.0 - 2.5 * math.log10(2), abs=0.06)       # 1/r: twice the light
    assert q['g_minus_r'] == pytest.approx(2.5 * math.log10(1.25), abs=0.04)
    assert q['b_minus_g'] == pytest.approx(2.5 * math.log10(1 / 0.8), abs=0.04)
    assert r['slope'] == pytest.approx(-1.0, abs=0.08)
    assert q['mag_dist_corr'] == pytest.approx(q['mag_30'] - 5 * math.log10(0.5))
    assert abs(q['mag_30'] - 11.0) < 3 * q['mag_err'] + 0.02
    # the place: where the coma was at the mean time, not where the track said (0.7 px off)
    cy, cx = ses[-1].mean(axis=0)
    x, y = (float(v) for v in w.all_world2pix(q['ra_deg'], q['dec_deg'], 0))
    assert math.hypot(x - cx, y - cy) * SCALE < 0.6
    assert q['date_obs'] == '2025-10-18T02:23:05'                                    # mid-exposure
    # A f rho by hand from the red light within 10^4 km (27.6")
    red = 11.0 - 2.5 * math.log10(1.25) - 2.5 * math.log10(r['rho_arcsec'] / 30.0)
    assert q['afrho_cm'] == pytest.approx(cm.afrho_cm(red, 1.0, 0.5, 1e4), rel=0.06)
    rows = list(csv.DictReader(open(tmp_path / 'c_comet_photometry.csv', encoding='utf-8')))
    assert rows[0]['span'] == 'session' and len(rows) == 1 + len(r['spans']) == 5
    assert (tmp_path / 'c_comet_profile.csv').exists() and json.load(open(tmp_path / 'c_comet_measure.json'))
    text = cm.format_summary(r)
    assert 'C/2025 R2' in text and 'f-rho' in text and r['mpc'] is None


def test_an_outburst_shows_in_the_steps(monkeypatch, tmp_path):
    mags = (11.0,) * 12 + (10.6,) * 12
    r, _w = _run(monkeypatch, tmp_path, _session(np.random.default_rng(8), mags))
    v = [s['mag_30'] for s in r['spans']]
    assert np.mean(v[:2]) - np.mean(v[2:]) == pytest.approx(0.4, abs=0.04)


def test_passing_haze_does_not_change_the_magnitude(monkeypatch, tmp_path):
    ses = _session(np.random.default_rng(9))
    for j, f in enumerate(ses[0]):
        f *= 1.0 - 0.02 * j                                   # down to 54%, sky and all
    r, _w = _run(monkeypatch, tmp_path, ses)
    v = [s['mag_30'] for s in r['spans']]
    assert np.ptp(v) < 0.05 and len(v) + r['n_hidden'] == 4 and r['session']['mag_30'] == pytest.approx(11.0, abs=0.06)


def test_a_crowded_field_is_masked_only_as_deep_as_it_allows():
    rng = np.random.default_rng(2)
    n = 6000
    xy, g = rng.uniform(0, 400, (n, 2)), rng.uniform(9, 18, n)
    m, faintest = cm.star_mask((400, 400), xy, g, 3.0)
    assert m.mean() <= cm.MAX_MASKED and 9.0 < faintest < 15.0
    m, faintest = cm.star_mask((400, 400), xy[:40], g[:40], 3.0)
    assert faintest == cm.MASK_G and 0 < m.mean() < 0.1


def test_a_bright_star_over_the_nucleus_is_not_a_fainter_comet():
    seen = np.ones((61, 61))
    assert cm.hidden_share(seen, 30, 10.0, 3.0) == 0.0
    seen[30, 38:41] = 0
    assert 0 < cm.hidden_share(seen, 30, 10.0, 3.0) < 0.05
    seen[30, 31] = 0
    assert cm.hidden_share(seen, 30, 10.0, 3.0) == 1.0


def test_mpc_report_holds_positions_and_no_magnitude(monkeypatch, tmp_path):
    from src import field_check
    monkeypatch.setattr(field_check, 'mpc_telescope', lambda a: {
        'design': 'Schmidt', 'aperture_m': 0.15, 'detector': 'CMO', 'f_ratio': 2.2})
    r, _w = _run(monkeypatch, tmp_path, _session(np.random.default_rng(5)), mpc_observer='J. Smith')
    lines = open(r['mpc'], encoding='utf-8').read().splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.startswith('permID'))
    cols = [c.strip() for c in lines[head].split('|')]
    body = [dict(zip(cols, (c.strip() for c in ln.split('|')))) for ln in lines[head + 1:]]
    assert len(body) == 3
    assert all(b['provID'] == 'C/2025 R2' and b['mag'] == '' and b['permID'] == '' for b in body)


def test_without_a_track_it_says_so(capsys):
    assert cm.run_comet_measure([], [], [], [], [], None, (0, 9, 0, 9), np.zeros((9, 9, 3)), None,
                                types.SimpleNamespace(), 'x.fits', {'found': False}) is None
    assert 'not found by its motion' in capsys.readouterr().out


# ── calibration in a crowded, reddened field ──────────────────────────

def _field(rng, n, g, colour, extra=None, curve=(0.0, 0.0), sig=1.4, sky=50.0, shape=(700, 700)):
    """Isolated stars on a grid (and ``extra`` = [(dx, dy, dmag)] neighbours round each)."""
    side = int(math.ceil(math.sqrt(n)))
    step = shape[0] // (side + 1)
    xy = np.array([(step * (1 + k % side), step * (1 + k // side)) for k in range(n)], float)
    xy += rng.uniform(-0.5, 0.5, xy.shape)
    img = np.full(shape + (3,), sky, np.float32)
    yy, xx = np.indices(shape).astype(np.float32)
    all_xy, all_g = [], []
    for (x, y), m, c in zip(xy, g, colour):
        for dx, dy, dm in [(0.0, 0.0, 0.0)] + list(extra or []):
            px, py = x + dx, y + dy
            all_xy.append((px, py))
            all_g.append(m + dm)
            s = np.s_[int(py) - 9:int(py) + 10, int(px) - 9:int(px) + 10]
            f = 10 ** (0.4 * (ZP + curve[0] * (c - 0.82) + curve[1] * (c - 0.82) ** 2 - m - dm))
            img[s] += (f * np.exp(-((xx[s] - px) ** 2 + (yy[s] - py) ** 2) / (2 * sig * sig))
                       / (2 * math.pi * sig * sig))[..., None]
    gm = types.SimpleNamespace(x=xy[:, 0], y=xy[:, 1], g=np.asarray(g, float), bp=np.asarray(colour, float),
                               rp=np.zeros(n), variable=None, fwhm=2.355 * sig)
    return img, gm, np.array(all_xy), np.array(all_g)


def test_the_zero_point_comes_from_stars_like_the_sun():
    """A camera's colour term bends. On a Milky Way field (the brightest stars red) the straight
    line put C/2025 R2 0.1 mag off and its B-G 0.2 mag off."""
    rng = np.random.default_rng(1)
    colour = np.r_[rng.uniform(1.5, 3.0, 70), rng.uniform(0.5, 1.2, 30)]
    g = np.r_[rng.uniform(9.5, 10.5, 70), rng.uniform(10.6, 11.2, 30)]
    img, gm, dxy, dg = _field(rng, 100, g, colour, curve=(-0.35, -0.15))
    far, peak = np.array([[-900.0, -900.0]]), np.geomspace(1, 1e4, 100)  # none clipped
    refs, bright = cm.reference_stars(gm, dxy, dg, far, SCALE, peak)
    assert len(refs) == 30 and len(bright) == 100
    near, red = cm.zero_points(img, gm, refs, SCALE)[1][0], cm.zero_points(img, gm, np.arange(70), SCALE)[1][0]
    lost = 2.5 * math.log10(1 - math.exp(-4.0 ** 2 / (2 * 1.4 ** 2)))   # beyond 12 arcsec
    assert near == pytest.approx(ZP + lost, abs=0.02)
    assert abs(red - ZP) > 0.1                          # what the test is about
    gm.bp[70:90] = 2.0                                  # ten left: too few, so all are used
    assert len(cm.reference_stars(gm, dxy, dg, far, SCALE, peak)[0]) == 100


def test_the_aperture_correction_leaves_the_neighbours_out():
    rng = np.random.default_rng(2)
    n = 25
    args = dict(g=np.full(n, 10.0), colour=np.full(n, 0.8), sig=2.0)
    for extra in (None, [(3.0, 0.0, 3.0)]):            # 9 arcsec away, 6% of the star's light
        img, gm, dxy, dg = _field(rng, n, extra=extra, **args)
        v = cm.aperture_correction(img, gm, np.arange(n), dxy, dg, SCALE)
        # a Gaussian of 6 arcsec holds 13.5% of its light beyond 12 arcsec, 0.4% beyond 20
        assert v == pytest.approx(2.5 * math.log10(0.996 / 0.865), abs=0.03), extra
    assert cm.aperture_correction(img, gm, np.arange(5), dxy, dg, SCALE) is None


def test_the_light_of_unseen_stars_is_measured_on_empty_places():
    rng = np.random.default_rng(3)
    img = rng.normal(100, 0.3, (700, 700, 3)).astype(np.float32)
    x, y = rng.integers(0, 700, (2, 24500))             # one star in twenty pixels, each of 4 units
    np.add.at(img, (y, x), np.float32(4.0))
    mid, sd = cm.blank_flux(img, np.zeros((700, 700), bool), np.array([[-900.0, -900.0]]), SCALE, [10.0])
    # the aperture holds their light, the sky ring's median hardly any
    assert mid[0, 1] == pytest.approx(math.pi * 100 * 0.05 * 4.0, rel=0.25)
    assert 0 < sd[0, 1] < mid[0, 1]


# ── a burnt-out core ──────────────────────────────────────────────────

def test_a_burnt_out_core_is_told_from_a_bright_or_diffuse_one():
    yy, xx = np.indices((161, 161)).astype(float)
    r = np.maximum(np.hypot(xx - 80.3, yy - 79.8), 0.7)
    use, sky = np.ones((161, 161), bool), np.full(3, 500.0)
    noise = np.random.default_rng(0).normal(0, 15, (161, 161, 3))

    def frame(coma, clip=65000.0):
        return np.minimum(500.0 + coma[..., None] * np.array([0.8, 1.0, 0.9]) + noise, clip)
    steep, diffuse = 40000.0 / r, 9000.0 * np.exp(-r ** 2 / (2 * 14.0 ** 2))
    for coma in (steep, diffuse, diffuse / 100):
        assert not cm.burnt_out(frame(coma), use, sky, 20.0, None)
    assert cm.burnt_out(frame(steep * 20), use, sky, 20.0, None)            # a plateau
    assert cm.burnt_out(frame(steep, clip=24000.0), use, sky, 20.0, 23500.0)  # a few pixels at the stars' ceiling
    assert not cm.burnt_out(frame(steep), use, sky, 20.0, 90000.0)


def test_overexposed_frames_are_left_out_or_the_measurement_refused(monkeypatch, tmp_path, capsys):
    ses = _session(np.random.default_rng(6))
    for j in range(24):
        if j % 3 == 0:                                   # every third frame: the middle a flat disc
            yy, xx = np.indices(SHAPE)
            cy, cx = ses[6][j]
            ses[0][j][np.hypot(xx - cx, yy - cy) < 5] = 4000.0
    r, _w = _run(monkeypatch, tmp_path, ses)
    assert r['n_overexposed'] == 8 and r['session']['n_frames'] == 16
    assert r['session']['mag_30'] == pytest.approx(11.0, abs=0.05)
    assert '8 frames left out' in cm.format_summary(r)
    for j in range(24):
        yy, xx = np.indices(SHAPE)
        cy, cx = ses[6][j]
        ses[0][j][np.hypot(xx - cx, yy - cy) < 5] = 4000.0
    assert _run(monkeypatch, tmp_path, ses)[0] is None
    assert 'overexposed: take shorter exposures' in capsys.readouterr().out
