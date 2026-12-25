"""Double-star measurement (--double-star): pair fit, sky angles, summary, pipeline hook."""
import csv
import math
import types

import numpy as np
import pytest

from src import double_star as ds

SCALE = 1.0  # arcsec per pixel
RA0, DEC0 = 84.0, 20.0


def _wcs_cards(shape, rot_deg=0.0):
    """A TAN WCS (north up, east left when rot_deg=0) as pipeline._stack_wcs cards."""
    h, w = shape
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    d = SCALE / 3600.0
    return {
        "CTYPE1": ("RA---TAN", ""), "CTYPE2": ("DEC--TAN", ""),
        "CRVAL1": (RA0, ""), "CRVAL2": (DEC0, ""),
        "CRPIX1": (w / 2.0 + 0.5, ""), "CRPIX2": (h / 2.0 + 0.5, ""),
        "CD1_1": (-d * c, ""), "CD1_2": (d * s, ""),
        "CD2_1": (d * s, ""), "CD2_2": (d * c, ""),
    }


def _wcs(shape, rot_deg=0.0):
    from astropy.wcs import WCS

    from src.photometry_timeseries import _cropped_session_wcs_header
    return WCS(_cropped_session_wcs_header(None, shape, 0, 0,
                                           stack_wcs=_wcs_cards(shape, rot_deg))).celestial


def _pair_image(shape, wcs, pa_deg, sep_arcsec, dm, primary_xy=(40.0, 42.0), sigma=1.6,
                flux1=40000.0, noise=3.0, rng=None):
    """Two Gaussian stars with the secondary placed at (pa, sep) on the sky."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    rng = rng or np.random.default_rng(0)
    ra, dec = wcs.all_pix2world([primary_xy[0]], [primary_xy[1]], 0)
    c1 = SkyCoord(ra[0] * u.deg, dec[0] * u.deg)
    c2 = c1.directional_offset_by(pa_deg * u.deg, sep_arcsec * u.arcsec)
    x2, y2 = wcs.all_world2pix(c2.ra.deg, c2.dec.deg, 0)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    flux2 = flux1 * 10 ** (-0.4 * dm)
    img = 100.0 + rng.normal(0, noise, shape)
    for (x, y, f) in ((primary_xy[0], primary_xy[1], flux1), (float(x2), float(y2), flux2)):
        img += f / (2 * math.pi * sigma ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    return img.astype(np.float32)


@pytest.mark.parametrize("pa,sep,rot", [(30.0, 6.0, 0.0), (250.0, 4.0, 17.0), (359.0, 9.0, -40.0)])
def test_fit_recovers_angle_separation_and_delta_mag(pa, sep, rot):
    shape = (90, 90)
    w = _wcs(shape, rot)
    img = _pair_image(shape, w, pa, sep, 1.2)
    pair = ds.find_pair(img, max_sep_px=20)
    assert pair is not None
    fit = ds.fit_pair(img, *pair)
    assert fit.ok
    got_pa, got_sep, got_dm = ds.sky_measure(fit, w)
    dpa = (got_pa - pa + 180) % 360 - 180
    assert abs(dpa) < 0.5
    assert got_sep == pytest.approx(sep, abs=0.05)
    assert got_dm == pytest.approx(1.2, abs=0.03)


def test_close_overlapping_pair_is_split():
    shape = (80, 80)
    w = _wcs(shape)
    # 2.5 sigma apart: the images run together, but the joint fit still splits them
    img = _pair_image(shape, w, 120.0, 4.0, 0.3, sigma=1.6)
    pair = ds.find_pair(img, max_sep_px=10)
    assert pair is not None
    fit = ds.fit_pair(img, *pair)
    assert fit.ok
    pa, sep, _ = ds.sky_measure(fit, w)
    assert sep == pytest.approx(4.0, abs=0.1)
    assert abs((pa - 120 + 180) % 360 - 180) < 1.5


def test_find_pair_near_a_given_position_ignores_other_stars():
    shape = (120, 120)
    w = _wcs(shape)
    img = _pair_image(shape, w, 60.0, 5.0, 0.5, primary_xy=(30.0, 30.0), flux1=20000.0)
    # a brighter lone star elsewhere
    img += _pair_image(shape, w, 0.0, 50.0, 8.0, primary_xy=(90.0, 90.0), flux1=90000.0, noise=0.0) - 100.0
    auto = ds.find_pair(img, max_sep_px=10)   # the brighter lone star has no companion
    assert auto is not None
    assert math.hypot(auto[0][0] - 30, auto[0][1] - 30) < 1.5
    near = ds.find_pair(img, near=(31.0, 29.0), max_sep_px=10)
    assert near is not None
    assert math.hypot(near[0][0] - 30, near[0][1] - 30) < 1.5


@pytest.mark.parametrize("beta", [1.8, 2.5, 4.0])
@pytest.mark.parametrize("amp", [2000.0, 60000.0])
def test_lone_star_with_broad_wings_is_no_pair(beta, amp):
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:100, 0:100].astype(float)
    r2 = ((xx - 50.3) ** 2 + (yy - 49.6) ** 2) / 2.2 ** 2
    img = 100 + amp * (1 + r2) ** (-beta) + rng.normal(0, 3, (100, 100))
    assert ds.find_pair(img, max_sep_px=25) is None


def test_summary_wraps_position_angle_through_north():
    s = ds.summarize([359.0, 1.0, 359.5, 0.5], [5.0, 5.1, 4.9, 5.0], [1.0, 1.1, 0.9, 1.0])
    assert min(s["pa"], 360 - s["pa"]) < 0.2
    assert s["sep"] == pytest.approx(5.0)
    assert s["pa_n"] == 4 and s["sep_err"] > 0


def test_summary_clips_a_bad_frame():
    s = ds.summarize([45.0] * 9 + [120.0], [6.0] * 9 + [12.0], [1.0] * 10)
    assert s["pa"] == pytest.approx(45.0) and s["pa_n"] == 9
    assert s["sep"] == pytest.approx(6.0)


def test_parse_spec_degrees_and_sexagesimal():
    shape = (60, 60)
    w = _wcs(shape)
    assert ds.parse_spec("auto", w) is None
    x, y = ds.parse_spec(f"{RA0},{DEC0}", w)
    assert x == pytest.approx(29.5, abs=0.01) and y == pytest.approx(29.5, abs=0.01)
    x2, y2 = ds.parse_spec("05:36:00 +20:00:00", w)
    assert x2 == pytest.approx(x, abs=0.01) and y2 == pytest.approx(y, abs=0.01)


def test_besselian_epoch():
    assert ds.besselian_epoch(["2026-01-01T00:00:00", None]) == pytest.approx(2026.0, abs=0.01)
    assert math.isnan(ds.besselian_epoch([None]))


def test_run_double_star_on_registered_frames(tmp_path):
    shape = (80, 80)
    w = _wcs(shape, 25.0)
    rng = np.random.default_rng(3)
    frames = [_pair_image(shape, w, 210.0, 5.0, 0.8, rng=rng) for _ in range(8)]
    stack = np.mean(frames, axis=0)
    mem = [np.repeat(f[..., None], 3, axis=2) for f in frames]
    final = [types.SimpleNamespace(path=f"light_{i:03d}.fits",
                                   header={"DATE-OBS": f"2026-03-01T04:{i:02d}:00"})
             for i in range(8)]
    args = types.SimpleNamespace(double_star="auto", double_star_max_sep=20.0,
                                 _stack_wcs=_wcs_cards(shape, 25.0))
    out = str(tmp_path / "pair.fits")
    s = ds.run_double_star(final, list(range(8)), mem, [(0.0, 0.0)] * 8, [None] * 8, None,
                           (0, shape[0], 0, shape[1]), np.repeat(stack[..., None], 3, axis=2),
                           None, args, out)
    assert s is not None
    assert s["n_fitted"] == 8
    assert abs((s["pa"] - 210 + 180) % 360 - 180) < 0.5
    assert s["sep"] == pytest.approx(5.0, abs=0.05)
    assert s["dm"] == pytest.approx(0.8, abs=0.03)
    assert s["epoch"] == pytest.approx(2026.16, abs=0.01)
    rows = list(csv.DictReader(open(tmp_path / "pair_double_star.csv")))
    assert len(rows) == 8 and rows[0]["frame"] == "light_000.fits"
    text = ds.format_summary(s)
    assert "position angle" in text and "B2026.1" in text


def test_equal_stars_keep_their_places_in_every_frame(tmp_path):
    """The brighter of two near-equal stars differs from frame to frame; the primary must not."""
    shape = (80, 80)
    w = _wcs(shape, 25.0)
    rng = np.random.default_rng(5)
    dms = [0.15, -0.09] * 5                                     # seen brighter in turns
    frames = [_pair_image(shape, w, 60.0, 5.0, dm, rng=rng) for dm in dms]
    stack = np.mean(frames, axis=0)
    final = [types.SimpleNamespace(path=f"light_{i:03d}.fits", header={}) for i in range(10)]
    args = types.SimpleNamespace(double_star="auto", double_star_max_sep=20.0,
                                 _stack_wcs=_wcs_cards(shape, 25.0))
    s = ds.run_double_star(final, list(range(10)), [np.repeat(f[..., None], 3, axis=2) for f in frames],
                           [(0.0, 0.0)] * 10, [None] * 10, None, (0, 80, 0, 80),
                           np.repeat(stack[..., None], 3, axis=2), None, args, str(tmp_path / "eq.fits"))
    rows = list(csv.DictReader(open(tmp_path / "eq_double_star.csv")))
    assert all(abs(float(r["pa_deg"]) - 60.0) < 2.0 for r in rows)
    assert min(float(r["delta_mag"]) for r in rows) < 0 < max(float(r["delta_mag"]) for r in rows)
    assert s["pa"] == pytest.approx(60.0, abs=0.5) and s["dm"] == pytest.approx(0.03, abs=0.03)


def test_run_double_star_without_wcs_skips(capsys):
    img = np.zeros((40, 40, 3), np.float32)
    args = types.SimpleNamespace(double_star="auto", double_star_max_sep=30.0)
    assert ds.run_double_star([], [], [], [], [], None, (0, 40, 0, 40), img, None, args,
                              "/tmp/x.fits") is None
    assert "no WCS" in capsys.readouterr().out


def test_cli_flags():
    from src.cli import build_parser
    a = build_parser().parse_args(["-d", "x", "--double-star", "auto"])
    assert a.double_star == "auto" and ds._max_sep(a) == 30.0
    a = build_parser().parse_args(["-d", "x", "--double-star", "all", "--double-star-max-sep", "45"])
    assert ds._max_sep(a, 120.0) == 45.0
    a = build_parser().parse_args(["-d", "x"])
    assert a.double_star is None


@pytest.mark.parametrize("sep,dm", [(3.5, 0.2), (8.0, 2.5), (20.0, 4.5)])
def test_moffat_stars_measure_without_bias(sep, dm):
    """Real stars have Moffat wings; the fit's model has them too."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    shape = (100, 100)
    w = _wcs(shape, 10.0)
    yy, xx = np.mgrid[0:100, 0:100].astype(float)
    ra, dec = w.all_pix2world([50.2], [49.7], 0)
    c2 = SkyCoord(ra[0] * u.deg, dec[0] * u.deg).directional_offset_by(75 * u.deg, sep * u.arcsec)
    x2, y2 = w.all_world2pix(c2.ra.deg, c2.dec.deg, 0)

    def moffat(x, y, a):
        return a * (1 + ((xx - x) ** 2 + (yy - y) ** 2) / 2.5 ** 2) ** -2.5
    img = (100 + moffat(50.2, 49.7, 30000) + moffat(float(x2), float(y2), 30000 * 10 ** (-0.4 * dm))
           + np.random.default_rng(2).normal(0, 3, shape))
    fit = ds.fit_pair(img, *ds.find_pair(img, max_sep_px=30))
    pa, got_sep, got_dm = ds.sky_measure(fit, w)
    assert pa == pytest.approx(75.0, abs=0.1)
    assert got_sep == pytest.approx(sep, abs=0.02)
    assert got_dm == pytest.approx(dm, abs=0.02)
