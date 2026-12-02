"""src/origin_compare.py: matching the Celestron Origin's own stack (FinalStackedMaster.tiff)
to a run's linear stack and comparing them, on synthetic fields with known differences."""
import json
import math
import os
import types

import numpy as np
import pytest

from src import origin_compare as oc
from tests._helpers import star_field

tifffile = pytest.importorskip("tifffile")

H, W = 600, 800
SKY = 1000.0
GALAXY = (300.0, 450.0)
# Origin counts = GAIN * (OriginStack counts above sky) + its pedestal, per channel
GAIN = (2.0, 1.2, 0.8)
PEDESTAL = (6000.0, 14000.0, 16000.0)
ANGLE = math.radians(185.0)            # the Origin stacks in its own field orientation


def _stars(n=160, seed=3):
    rng = np.random.default_rng(seed)
    ys = rng.uniform(30, H - 30, n)
    xs = rng.uniform(30, W - 30, n)
    amps = np.exp(rng.uniform(np.log(80), np.log(4000), n))
    return list(zip(ys, xs, amps))


def _galaxy(shape, centre, amp=300.0, sigma=25.0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return amp * np.exp(-((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) / (2 * sigma ** 2))


def _rotate(points, angle):
    cy, cx = (H - 1) / 2, (W - 1) / 2
    c, s = math.cos(angle), math.sin(angle)
    out = []
    for y, x, a in points:
        dy, dx = y - cy, x - cx
        out.append((cy + s * dx + c * dy, cx + c * dx - s * dy, a))
    return out


def _ours(stars, sigma=1.3, noise=4.0):
    rng = np.random.default_rng(10)
    gal = _galaxy((H, W), GALAXY)
    return np.stack([star_field((H, W), stars, sigma, bg=SKY, noise=noise, rng=rng,
                                dtype=np.float64) + gal for _ in range(3)])


def _origin(stars, sigma=1.7, noise=4.0):
    """The same sky as the Origin would save it: rotated, softer stars, per-channel gain and
    pedestal, 16-bit, (H, W, 3)."""
    rng = np.random.default_rng(20)
    # same flux in wider stars: the peak falls with the square of the width
    rot = [(y, x, a * (1.3 / sigma) ** 2) for y, x, a in _rotate(stars, ANGLE)]
    gy, gx, _ = _rotate([(GALAXY[0], GALAXY[1], 0)], ANGLE)[0]
    gal = _galaxy((H, W), (gy, gx))
    chans = []
    for g, p in zip(GAIN, PEDESTAL):
        above = star_field((H, W), rot, sigma, noise=noise, rng=rng, dtype=np.float64) + gal
        chans.append(np.clip(g * above + p, 0, 65535))
    return np.stack(chans, -1).astype(np.uint16)


@pytest.fixture(scope="module")
def scene():
    stars = _stars()
    return _ours(stars), _origin(stars)


def _session(tmp_path, origin, name="FinalStackedMaster.tiff"):
    d = tmp_path / "session"
    d.mkdir()
    tifffile.imwrite(str(d / name), origin, photometric="rgb")
    return str(d)


def test_find_origin_stack_any_case(tmp_path, scene):
    d = _session(tmp_path, scene[1], name="finalstackedmaster.TIFF")
    assert oc.find_origin_stack(d).endswith("finalstackedmaster.TIFF")
    assert oc.find_origin_stack(str(tmp_path)) is None
    assert oc.find_origin_stack(None) is None


def test_load_keeps_16_bits(tmp_path, scene):
    d = _session(tmp_path, scene[1])
    org = oc.load_origin_stack(oc.find_origin_stack(d))
    assert org.shape == (3, H, W)
    assert org[1].max() > 14000                     # not reduced to 8 bits


def test_register_and_gain_recover_the_known_scale(scene):
    ours, origin = scene
    org = np.moveaxis(origin.astype(np.float64), -1, 0)
    reg = oc.register(ours, org)
    assert reg is not None
    _, on = reg
    assert np.isfinite(on).all(0).mean() > 0.6
    gains = oc.channel_gains(ours, on)
    for (g, nonlin, sa, sb), true_g, ped in zip(gains, GAIN, PEDESTAL):
        assert g == pytest.approx(1.0 / true_g, rel=0.08)
        assert sa == pytest.approx(ped, abs=20)
        assert sb == pytest.approx(SKY, abs=5)


def test_width_on_shared_stars_finds_the_softer_stack(scene):
    ours, origin = scene
    org = np.moveaxis(origin.astype(np.float64), -1, 0)
    org, on = oc.register(ours, org)
    res = oc.measure(ours, org, oc.channel_gains(ours, on))
    w = res["width"]
    assert w is not None and w["n"] >= 20
    assert w["ratio_a_over_b"] == pytest.approx(1.3 / 1.7, rel=0.1)
    assert all(0.5 < r < 2.0 for r in res["star_noise_ratio"])


def test_same_stretch_uses_one_mapping_for_both(scene):
    ours, _ = scene
    valid = np.ones((H, W), bool)
    a, b = oc.render_same_stretch(ours, ours.copy(), valid)
    assert a.shape == (H, W, 3) and a.dtype == np.uint8
    np.testing.assert_array_equal(a, b)            # identical data -> identical picture
    brighter = ours.copy()
    brighter[:, 200:260, 200:260] += 50.0          # a real difference shows as one
    _, c = oc.render_same_stretch(ours, brighter, valid)
    assert c[200:260, 200:260].mean() > a[200:260, 200:260].mean() + 5


def test_auto_stretch_puts_the_sky_near_quarter_grey(scene):
    _, origin = scene
    org = np.moveaxis(origin.astype(np.float64), -1, 0)
    u8 = oc.render_auto_stretch(org, np.ones((H, W), bool))
    sky = np.median(u8.reshape(-1, 3), axis=0)
    assert np.all(np.abs(sky - 0.25 * 255) < 12)   # the teal cast is gone: channels alike


def test_target_centre_finds_the_galaxy(scene):
    ours, _ = scene
    y, x = oc.target_centre(ours.mean(0))
    assert abs(y - GALAXY[0]) < 15 and abs(x - GALAXY[1]) < 15
    flat = np.random.default_rng(0).normal(0, 1, (H, W))
    assert oc.target_centre(flat) == (H // 2, W // 2)


class _UI:
    active = True

    def __init__(self):
        self.slots = {}

    def publish_image(self, rgb8, slug, caption, max_dim=1024):
        self.slots[slug] = (rgb8.shape, caption, max_dim)


def test_run_writes_files_and_publishes_the_compare_pictures(tmp_path, scene, monkeypatch):
    ours, origin = scene
    d = _session(tmp_path, origin)
    ui = _UI()
    monkeypatch.setattr("src.ui_events.get_ui_events", lambda: ui)
    from PIL import Image
    finished = tmp_path / "out.jpg"
    Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(finished)
    args = types.SimpleNamespace(_session_info=types.SimpleNamespace(stacked_depth=42))
    out = str(tmp_path / "out.fits")
    res = oc.run_origin_compare(np.moveaxis(ours, 0, -1), str(finished), args, out, d,
                                n_frames=40)
    assert res is not None
    assert res["frames"] == {"originstack": 40, "origin": 42}
    assert os.path.isfile(tmp_path / "out_vs_origin.jpg")
    saved = json.loads((tmp_path / "out_vs_origin.json").read_text())
    assert saved["width"]["ratio_a_over_b"] < 0.9
    assert set(ui.slots) == {oc.SLUG_OWN, oc.SLUG_SAME_ORIGIN, oc.SLUG_SAME_OURS}
    assert all(shape == (H, W, 3) and dim >= W for shape, _, dim in ui.slots.values())
    assert "sharper" in ui.slots[oc.SLUG_OWN][1]
    text = oc.format_summary(res)
    assert "sharper" in text and "the Origin 42" in text


def test_nothing_without_a_tiff_or_a_match(tmp_path, scene, capsys):
    ours, _ = scene
    lin = np.moveaxis(ours, 0, -1)
    args = types.SimpleNamespace()
    assert oc.run_origin_compare(lin, None, args, str(tmp_path / "o.fits"), str(tmp_path)) is None
    other = _origin(_stars(seed=99))               # a different field
    d = _session(tmp_path, other)
    assert oc.run_origin_compare(lin, None, args, str(tmp_path / "o.fits"), d) is None
    assert "do not match" in capsys.readouterr().out
    assert not os.path.exists(tmp_path / "o_vs_origin.jpg")
