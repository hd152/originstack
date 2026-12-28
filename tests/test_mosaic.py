"""Mosaic detection (``predict_mosaic``) and stitching (``stitch_mosaic_panels``) on
synthetic panels with known truth."""
import json
import math
import types

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from src import mosaic
from tests._helpers import near

FOV_X, FOV_Y = 0.02189, 0.01467          # radians, the Origin's field (info.json fovX/fovY)


def _session(tmp_path, name, ra_deg, dec_deg, extra=None):
    d = tmp_path / name
    d.mkdir()
    si = {"celestial": {"first": math.radians(ra_deg), "second": math.radians(dec_deg)},
          "fovX": FOV_X, "fovY": FOV_Y, "objectName": "M31 mosaic"}
    if extra:
        si.update(extra)
    (d / "info.json").write_text(json.dumps({"StackedInfo": si}))
    return str(d)


def test_tiles_at_overlapping_pointings_are_a_mosaic(tmp_path):
    step = math.degrees(FOV_Y) * 0.8                  # 20% overlap in the short direction
    dirs = [_session(tmp_path, f"t{i}", 10.0, 41.0 + i * step) for i in range(3)]
    got = mosaic.predict_mosaic(dirs)
    assert got is not None and len(got["clusters"]) == 3


def test_several_nights_of_one_tile_stay_one_panel(tmp_path):
    step = math.degrees(FOV_Y) * 0.8
    dirs = [_session(tmp_path, "a1", 10.0, 41.0), _session(tmp_path, "a2", 10.003, 41.002),
            _session(tmp_path, "b1", 10.0, 41.0 + step)]
    got = mosaic.predict_mosaic(dirs)
    assert got is not None
    assert sorted(len(c) for c in got["clusters"]) == [1, 2]


def test_nights_of_the_same_target_are_not_a_mosaic(tmp_path):
    # real nights of one target differ by 7-70 px of a 2048 px field
    dirs = [_session(tmp_path, f"n{i}", 202.47 + 0.004 * i, 47.19 - 0.003 * i) for i in range(4)]
    assert mosaic.predict_mosaic(dirs) is None


def test_one_off_centre_night_is_not_a_mosaic(tmp_path):
    # Whirlpool, nine nights: eight within 0.1 field, one mis-aimed 0.32 field off
    step = math.degrees(FOV_Y) * 0.32
    dirs = [_session(tmp_path, f"n{i}", 202.47 + 0.004 * i, 47.19) for i in range(8)]
    dirs.append(_session(tmp_path, "off", 202.47, 47.19 + step))
    assert mosaic.predict_mosaic(dirs) is None


def test_unrelated_targets_are_not_a_mosaic(tmp_path):
    dirs = [_session(tmp_path, "m51", 202.47, 47.19), _session(tmp_path, "m101", 210.8, 54.35)]
    assert mosaic.predict_mosaic(dirs) is None


def test_missing_metadata_is_not_a_guess(tmp_path):
    d1 = _session(tmp_path, "t0", 10.0, 41.0)
    d2 = tmp_path / "t1"
    d2.mkdir()
    assert mosaic.predict_mosaic([d1, str(d2)]) is None


def test_origin_tile_keys_are_reported(tmp_path):
    step = math.degrees(FOV_Y) * 0.8
    dirs = [_session(tmp_path, f"t{i}", 10.0, 41.0 + i * step,
                     {"MosaicUuid": "abc", "TileRow": i, "TileCol": 0}) for i in range(2)]
    got = mosaic.predict_mosaic(dirs)
    # a shared MosaicUuid groups them exactly, by tile position
    assert got is not None and got["exact"] and "Origin mosaic" in got["reason"]
    assert sorted(got["manifest"]["tiles"].values()) == [(0, 0), (1, 0)]
    assert mosaic.session_pointing(dirs[1])["tile"]["tilerow"] == 1


# ── stitching ──────────────────────────────────────────────────────────────────

def _sky(H, W, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    img = np.full((H, W, 3), 100.0, np.float32)
    img += (300.0 * np.exp(-(((yy - H * 0.55) / 90.0) ** 2 + ((xx - W * 0.45) / 160.0) ** 2)))[..., None] \
        * np.array([1.0, 0.8, 0.6], np.float32)
    for _ in range(400):
        cy, cx = rng.uniform(0, H), rng.uniform(0, W)
        f = rng.uniform(50, 2000)
        s = near((H, W), cy, cx, 1.6)
        r2 = (yy[s] - cy) ** 2 + (xx[s] - cx) ** 2
        img[s] += (f * np.exp(-r2 / (2 * 1.6 ** 2)))[..., None] * rng.uniform(0.7, 1.3, 3).astype(np.float32)
    return img


def _wcs(ra, dec, scale_deg, crpix, rot_deg=0.0):
    """TAN WCS with RA increasing with +x (as real Origin frames), rotated by rot_deg."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    w.wcs.cd = scale_deg * np.array([[c, -s], [s, c]])
    w.wcs.crpix = list(crpix)
    return w


def _write_panels(tmp_path, truth, w_truth, boxes, gains, planes, sigma, rng):
    paths = []
    H, W = truth.shape[:2]
    for k, ((y0, y1, x0, x1), g, (a, b, c)) in enumerate(zip(boxes, gains, planes)):
        sub = truth[y0:y1, x0:x1].copy()
        h, w = sub.shape[:2]
        v, u = np.mgrid[:h, :w].astype(np.float32)
        grad = a + b * (u / w - 0.5) + c * (v / h - 0.5)
        data = (sub / g) + grad[..., None] + rng.normal(0, sigma, sub.shape).astype(np.float32)
        w = w_truth.deepcopy()
        w.wcs.crpix = [w_truth.wcs.crpix[0] - x0, w_truth.wcs.crpix[1] - y0]
        hdr = w.to_header()
        hdr["RAWSTACK"] = True
        hdr["NFRAMES"] = 100 + k
        hdr["INTGTIME"] = float(2000 + 100 * k)
        p = tmp_path / f"panel{k}.fits"
        fits.PrimaryHDU(np.transpose(data, (2, 0, 1)).astype(np.float32), hdr).writeto(p)
        paths.append(str(p))
    return paths


# 7 deg: field rotation as on real Origin stacks (their CD is rotated ~6.9 deg)
@pytest.mark.parametrize("rot", [0.0, 7.0])
def test_stitch_recovers_the_sky_without_seams(tmp_path, rot):
    rng = np.random.default_rng(3)
    H, W = 700, 1000
    truth = _sky(H, W)
    w_truth = _wcs(10.0, 41.0, 1.476 / 3600, (W / 2, H / 2), rot)
    boxes = [(0, 420, 0, 600), (0, 420, 400, 1000), (280, 700, 0, 600), (280, 700, 400, 1000)]
    gains = [1.0, 1.08, 0.93, 1.03]
    planes = [(0, 0, 0), (12.0, 8.0, -5.0), (-7.0, -6.0, 10.0), (4.0, 10.0, 6.0)]
    sigma = 2.0
    paths = _write_panels(tmp_path, truth, w_truth, boxes, gains, planes, sigma, rng)
    out = tmp_path / "mosaic.fits"
    assert mosaic.stitch_mosaic_panels(paths, str(out), types.SimpleNamespace(verbose=False))

    with fits.open(out) as hd:
        m = np.moveaxis(hd[0].data, 0, -1)
        hdr = hd[0].header
    assert hdr["RAWSTACK"] and hdr["MOSAIC"] and hdr["NPANELS"] == 4
    # the four panels tile the whole field: nothing may fall off the grid
    assert hdr["COVERAGE"] > 0.95, hdr["COVERAGE"]
    assert abs(m.shape[0] - H) <= 2 and abs(m.shape[1] - W) <= 2
    w_m = WCS(hdr, naxis=2)
    # sample the truth at the mosaic's pixels (exact: same scale, axis-aligned, integer shift)
    ra, dec = w_m.pixel_to_world_values(0, 0)
    tx, ty = w_truth.world_to_pixel_values(ra, dec)
    ox, oy = int(round(float(tx))), int(round(float(ty)))
    my, mx = max(0, -oy), max(0, -ox)                       # mosaic rows/cols before the truth's
    ty0, tx0 = oy + my, ox + mx
    hh, ww = min(m.shape[0] - my, H - ty0), min(m.shape[1] - mx, W - tx0)
    got = m[my:my + hh, mx:mx + ww]
    ref = truth[ty0:ty0 + hh, tx0:tx0 + ww] / gains[3]      # deepest panel (k=3) is the scale
    inner = np.zeros((hh, ww), bool)
    inner[10:-10, 10:-10] = True
    # residual vs truth: an offset/plane from the reference panel is allowed; remove it
    res = (got - ref)[inner]
    res -= np.median(res, axis=0)
    rms = np.sqrt(np.mean(np.clip(res, -50, 50) ** 2, axis=0))
    assert np.all(rms < 3.0 * sigma), rms
    # no seams: after one global plane (the deepest panel's own gradient, which the
    # stitch keeps by design), every 16 px block of the residual is ~0 -- including the
    # overlap strips, where an unmatched gain or gradient would show
    for c in range(3):
        d = (got - ref)[:hh - hh % 16, :ww - ww % 16, c]
        blk = np.median(d.reshape(hh // 16, 16, ww // 16, 16).transpose(0, 2, 1, 3).reshape(hh // 16, ww // 16, -1), -1)
        by, bx = np.mgrid[:blk.shape[0], :blk.shape[1]]
        A = np.column_stack([np.ones(blk.size), bx.ravel(), by.ravel()])
        coef, *_ = np.linalg.lstsq(A, blk.ravel(), rcond=None)
        left = (blk.ravel() - A @ coef)[1:-1]
        assert np.percentile(np.abs(left), 99) < 1.0 * sigma, (c, np.percentile(np.abs(left), 99))


def test_panels_that_do_not_overlap_are_refused(tmp_path):
    rng = np.random.default_rng(4)
    H, W = 400, 1200
    truth = _sky(H, W, seed=1)
    w_truth = _wcs(10.0, 41.0, 1.476 / 3600, (W / 2, H / 2))
    boxes = [(0, 400, 0, 500), (0, 400, 700, 1200)]
    paths = _write_panels(tmp_path, truth, w_truth, boxes, [1.0, 1.0], [(0, 0, 0)] * 2, 2.0, rng)
    assert not mosaic.stitch_mosaic_panels(paths, str(tmp_path / "m.fits"),
                                           types.SimpleNamespace(verbose=False))


def test_a_clouded_tile_is_reported(tmp_path, capsys):
    # One tile ~12x fainter (cloud/dew, as three M24 Mosaic Mode tiles): its gain is
    # outside what the match accepts, so the stitch must say why its outline shows.
    rng = np.random.default_rng(5)
    H, W = 420, 1000
    truth = _sky(H, W, seed=2)
    w_truth = _wcs(10.0, 41.0, 1.476 / 3600, (W / 2, H / 2))
    boxes = [(0, 420, 0, 600), (0, 420, 400, 1000)]
    paths = _write_panels(tmp_path, truth, w_truth, boxes, [12.0, 1.0], [(0, 0, 0)] * 2, 2.0, rng)
    assert mosaic.stitch_mosaic_panels(paths, str(tmp_path / "m.fits"),
                                       types.SimpleNamespace(verbose=False))
    out = capsys.readouterr().out
    assert "panel0 is ~12x fainter than panel1" in out, out


def test_matched_tiles_are_not_reported(tmp_path, capsys):
    rng = np.random.default_rng(5)
    H, W = 420, 1000
    truth = _sky(H, W, seed=2)
    w_truth = _wcs(10.0, 41.0, 1.476 / 3600, (W / 2, H / 2))
    boxes = [(0, 420, 0, 600), (0, 420, 400, 1000)]
    paths = _write_panels(tmp_path, truth, w_truth, boxes, [1.1, 1.0], [(0, 0, 0)] * 2, 2.0, rng)
    assert mosaic.stitch_mosaic_panels(paths, str(tmp_path / "m.fits"),
                                       types.SimpleNamespace(verbose=False))
    assert "fainter than" not in capsys.readouterr().out


def test_sparse_star_field_gain_is_matched(tmp_path, capsys, monkeypatch):
    # A star field with no extended signal and different seeing in each panel (M45, 4x4
    # Origin mosaic: ~20 of ~9500 overlap blocks above the sky). The gain fitted over
    # every block came out 0.06-0.18 and was reported as a clouded tile; block medians
    # followed the star profile, not its flux.
    rng = np.random.default_rng(11)
    H, W = 420, 1000
    w_truth = _wcs(10.0, 41.0, 1.476 / 3600, (W / 2, H / 2))
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    stars = [(rng.uniform(0, H), rng.uniform(0, W), rng.uniform(3e3, 6e4)) for _ in range(300)]

    def render(fwhm):
        s = fwhm / 2.3548
        img = np.full((H, W, 3), 500.0, np.float32)
        for cy, cx, f in stars:
            p = near((H, W), cy, cx, s)
            img[p] += (f / (2 * math.pi * s * s) * np.exp(-((yy[p] - cy) ** 2 + (xx[p] - cx) ** 2) / (2 * s * s)))[..., None]
        return img

    gains = [1.0, 1.06]
    boxes = [(0, 420, 0, 600), (0, 420, 400, 1000)]
    paths = []
    for k, ((y0, y1, x0, x1), g, fwhm) in enumerate(zip(boxes, gains, (3.0, 4.5))):
        sub = render(fwhm)[y0:y1, x0:x1]
        data = sub / g + rng.normal(0, 8.0, sub.shape).astype(np.float32)
        w = w_truth.deepcopy()
        w.wcs.crpix = [w_truth.wcs.crpix[0] - x0, w_truth.wcs.crpix[1] - y0]
        hdr = w.to_header()
        hdr["RAWSTACK"] = True
        hdr["INTGTIME"] = float(2000 + 100 * k)
        p = tmp_path / f"panel{k}.fits"
        fits.PrimaryHDU(np.transpose(data, (2, 0, 1)).astype(np.float32), hdr).writeto(p)
        paths.append(str(p))

    seen = {}
    real_match = mosaic._match

    def spy(panels, *a, **kw):
        real_match(panels, *a, **kw)
        seen["gains"] = [p.gain.copy() for p in panels]
    monkeypatch.setattr(mosaic, "_match", spy)
    assert mosaic.stitch_mosaic_panels(paths, str(tmp_path / "m.fits"),
                                       types.SimpleNamespace(verbose=False))
    assert "fainter than" not in capsys.readouterr().out
    # panel1 (deepest, the reference) keeps gain 1; panel0 must come out at 1 / 1.06
    g0 = seen["gains"][0]
    assert np.all(np.abs(g0 * gains[1] - 1.0) < 0.02), g0


def test_a_panel_without_wcs_is_refused(tmp_path):
    p = tmp_path / "nowcs.fits"
    fits.PrimaryHDU(np.zeros((3, 64, 64), np.float32)).writeto(p)
    assert not mosaic.stitch_mosaic_panels([str(p), str(p)], str(tmp_path / "m.fits"),
                                           types.SimpleNamespace(verbose=False))


@pytest.mark.parametrize("flag", ["combine_sessions", "hierarchical"])
def test_explicit_session_flags_override_detection(tmp_path, flag):
    from src.cli import _want_combine_sessions
    step = math.degrees(FOV_Y) * 0.8
    dirs = [_session(tmp_path, f"t{i}", 10.0, 41.0 + i * step) for i in range(2)]
    args = types.SimpleNamespace(mosaic=False, combine_sessions=False, hierarchical=False)
    setattr(args, flag, True)
    _want_combine_sessions(args, dirs)
    assert args.mosaic is False


def test_detected_mosaic_switches_to_panels(tmp_path):
    from src.cli import _want_combine_sessions
    step = math.degrees(FOV_Y) * 0.8
    dirs = [_session(tmp_path, f"t{i}", 10.0, 41.0 + i * step) for i in range(2)]
    args = types.SimpleNamespace(mosaic=False, combine_sessions=False, hierarchical=False)
    assert _want_combine_sessions(args, dirs) is False
    assert args.mosaic is True


# ── the Origin's own mosaic description (schema from the firmware) ──────────────

def _uuid_session(tmp_path, name, ra, dec, uuid, extra=None):
    d = _session(tmp_path, name, ra, dec, extra)
    info = json.loads((tmp_path / name / "info.json").read_text())
    info["StackedInfo"]["uuid"] = uuid
    (tmp_path / name / "info.json").write_text(json.dumps(info))
    return d


def test_shared_mosaic_uuid_groups_tiles_exactly(tmp_path):
    # identical pointings: the pointing test alone would say "not a mosaic"
    dirs = [_uuid_session(tmp_path, f"t{i}", 10.0, 41.0, f"u{i}",
                          {"MosaicUuid": "M-1", "TileRow": i // 2, "TileCol": i % 2,
                           "GridWidth": 2, "GridHeight": 2}) for i in range(3)]
    got = mosaic.predict_mosaic(dirs)
    assert got is not None and got["exact"]
    man = got["manifest"]
    assert man["grid"] == (2, 2) and man["missing"] == [(1, 1)]
    assert sorted(man["tiles"].values()) == [(0, 0), (0, 1), (1, 0)]
    assert "missing tile(s) [1,1]" in got["reason"]


def test_a_tile_list_file_maps_tiles_to_sessions_by_uuid(tmp_path):
    step = math.degrees(FOV_Y) * 0.8
    dirs = [_uuid_session(tmp_path, f"s{i}", 10.0, 41.0 + i * step, f"abc-{i}") for i in range(2)]
    other = _uuid_session(tmp_path, "unrelated", 210.0, 54.0, "zzz")
    (tmp_path / "mosaic.json").write_text(json.dumps({
        "MosaicUuid": "MOS-9", "GridWidth": 1, "GridHeight": 3, "TilesTotal": 3,
        "MosaicTiles": [{"TileRow": 0, "TileCol": 0, "StackedMasterUuid": "ABC-0"},
                        {"TileRow": 1, "TileCol": 0, "StackedMasterUuid": "abc-1"},
                        {"TileRow": 2, "TileCol": 0, "StackedMasterUuid": "not-captured"}]}))
    got = mosaic.predict_mosaic(dirs + [other])
    assert got is not None and got["exact"]
    man = got["manifest"]
    assert man["mosaic"] == "mos-9" and man["total"] == 3
    assert man["tiles"] == {dirs[0]: (0, 0), dirs[1]: (1, 0)}
    assert man["missing"] == [(2, 0)] and man["others"] == [other]


def test_one_mosaic_uuid_per_session_falls_back_to_pointing(tmp_path):
    dirs = [_uuid_session(tmp_path, f"n{i}", 202.47 + 0.004 * i, 47.19, f"u{i}",
                          {"MosaicUuid": f"M-{i}", "TileRow": 0, "TileCol": 0}) for i in range(2)]
    assert mosaic.mosaic_manifest(dirs) is None
    assert mosaic.predict_mosaic(dirs) is None        # same pointing, not a mosaic


def test_uncovered_mosaic_area_is_filled_with_sky_and_restored():
    # Phase 4 has no "no data": zeros outside the panels' footprint made DBE paint
    # coloured smears along the outline. The fill continues the nearby sky, with its noise.
    rng = np.random.default_rng(7)
    H, W = 300, 400
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    sky = (800.0 + 0.5 * xx + 0.2 * yy)[..., None] * np.array([1.0, 1.2, 0.9], np.float32)
    img = (sky + rng.normal(0, 10.0, (H, W, 3))).astype(np.float32)
    covered = np.ones((H, W), bool)
    covered[:60, :150] = False                 # a missing corner, as at a mosaic's ragged edge
    covered[-40:, :] = False
    img[~covered] = 0.0
    filled, got = mosaic.fill_uncovered(img)
    assert np.array_equal(got, covered)
    assert np.array_equal(filled[covered], img[covered])
    from scipy import ndimage as ndi
    hole = ~covered
    inside = hole & ~ndi.binary_erosion(hole, iterations=16)       # 16 px into the hole
    deep = ndi.binary_erosion(hole, iterations=8)
    for c in range(3):
        # continuous across the footprint edge: no step for DBE to fit
        step = np.median((filled[..., c] - sky[..., c])[inside])
        assert abs(step) < 0.02 * sky[..., c].mean(), (c, step)
        # the sky's own noise, not a flat patch that would shrink Phase 4's sigma
        hp = filled[..., c] - ndi.uniform_filter(filled[..., c], 9)
        assert 0.7 < np.std(hp[deep]) / np.std(hp[ndi.binary_erosion(covered, iterations=8)]) < 1.3
    # nothing to fill: the image comes back unchanged
    full, cov = mosaic.fill_uncovered(sky.copy())
    assert cov.all() and full is not None


@pytest.mark.parametrize("auto_value, used", [(0.25, 1.0), (0.6, 0.6)])
def test_finish_mosaic_fills_gaps_and_uses_the_normal_diffuse_threshold(tmp_path, monkeypatch, auto_value, used):
    # --auto's 0.25 is for a nebula filling one frame; on a mosaic it kept a gradient as nebula.
    from src import cli
    img = np.full((96, 128, 3), 500.0, np.float32)
    img[:40, :40] = 0.0                                  # no tile reached this corner
    seen = {}

    def phase4(stack, eff, output):
        seen["zeros"], seen["thr"] = int((stack == 0).sum()), eff.dbe_diffuse_threshold_sigma
        return stack + 10.0
    monkeypatch.setattr("src.merge.load_merge_stack", lambda p: (img.copy(), {}))
    monkeypatch.setattr("src.merge.read_merge_meta", lambda p: {"nframes": 3})
    monkeypatch.setattr(cli, "_postprocess_combined", phase4)
    monkeypatch.setattr(cli, "save_final_preview", lambda im, *a: seen.update(final=im))
    monkeypatch.setattr(cli, "save_effective_config", lambda *a: None)
    eff = types.SimpleNamespace(dbe_diffuse_threshold_sigma=auto_value)
    cli._finish_mosaic(str(tmp_path / "m.fits"), ["p"], types.SimpleNamespace(), {"p": eff})
    assert seen["zeros"] == 0 and seen["thr"] == used
    assert np.all(seen["final"][:40, :40] == 0) and np.all(seen["final"][40:, 40:] > 500)


def test_an_earlier_mosaic_joins_as_a_panel(tmp_path):
    """--mosaic --merge: an earlier L-shaped mosaic (one corner no tile reached) under two new
    tiles. Its light lowers the noise where they overlap, and its empty corner adds nothing."""
    rng = np.random.default_rng(3)
    H, W = 700, 1000
    truth = _sky(H, W)
    w_truth = _wcs(10.0, 41.0, 1.476 / 3600, (W / 2, H / 2), 7.0)
    boxes = [(0, 420, 0, 600), (0, 420, 400, 1000), (280, 700, 0, 600)]
    flat = [(0, 0, 0)] * 3
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    old = str(tmp_path / "old.fits")
    args = types.SimpleNamespace(verbose=False)
    assert mosaic.stitch_mosaic_panels(
        _write_panels(tmp_path / "a", truth, w_truth, boxes, [1.0] * 3, flat, 4.0, rng), old, args)
    # tonight: the tile the old mosaic lacks, and one it has
    new = _write_panels(tmp_path / "b", truth, w_truth, [(280, 700, 400, 1000), boxes[1]],
                        [1.0] * 2, flat, 4.0, rng)
    noise = {}
    for name, panels in (("alone", new), ("both", new + [old])):
        out = str(tmp_path / f"{name}.fits")
        assert mosaic.stitch_mosaic_panels(panels, out, args)
        with fits.open(out) as hd:
            m, hdr = np.moveaxis(hd[0].data, 0, -1), hd[0].header
        px, py = WCS(hdr, naxis=2).world_to_pixel_values(*w_truth.pixel_to_world_values(0, 0))
        ox, oy = int(round(float(px))), int(round(float(py)))
        res = m[oy + 60:oy + 240, ox + 650:ox + 950, 1] - truth[60:240, 650:950, 1]
        noise[name] = float(np.std(res))
        if name == "both":
            assert hdr["NFRAMES"] == 100 + 101 + 303
            corner = m[oy + 450:oy + 680, ox + 650:ox + 980, 1] - truth[450:680, 650:980, 1]
            assert abs(np.median(corner)) < 2.0 and np.std(corner) < 6.0
            # where the empty corner begins: no step
            edge = m[oy + 425:oy + 440, ox + 650:ox + 980, 1] - truth[425:440, 650:980, 1]
            assert abs(np.median(edge) - np.median(corner)) < 1.0
    assert noise["both"] < 0.8 * noise["alone"]


def test_the_mosaic_keeps_the_reference_panels_colour_mark(tmp_path):
    """Every panel is put on the deepest one's scale: --from-stack must not calibrate again."""
    rng = np.random.default_rng(3)
    H, W = 700, 1000
    w_truth = _wcs(10.0, 41.0, 1.476 / 3600, (W / 2, H / 2))
    paths = _write_panels(tmp_path, _sky(H, W), w_truth, [(0, 700, 0, 600), (0, 700, 400, 1000)],
                          [1.0, 1.0], [(0, 0, 0)] * 2, 2.0, rng)
    args, out = types.SimpleNamespace(verbose=False), str(tmp_path / "m.fits")
    for marked, expected in ((0, None), (1, 0.7)):        # the second panel is the deepest
        with fits.open(paths[marked], mode="update") as h:
            h[0].header.update({"COLCAL": True, "COLCAL_R": 0.7, "COLCAL_G": 1.0, "COLCAL_B": 1.1})
        assert mosaic.stitch_mosaic_panels(paths, out, args)
        assert fits.getheader(out).get("COLCAL_R") == expected
