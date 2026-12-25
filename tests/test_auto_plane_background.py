"""--auto takes --bg-method plane for a galaxy that runs off the frame, and only then."""
import types

import numpy as np
import pytest

import src.auto_settings as auto
import src.postprocess as pp
from src.background import galaxy_runs_off_frame

H, W = 640, 960


def _galaxy(length, peak, seed=0, gradient=60.0):
    """Sky + tilt + noise (sigma 10) with a tilted exponential disc, scale length ``length`` px."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    dy, dx = yy - H / 2, xx - W / 2
    r = np.hypot(0.9 * dx + 0.44 * dy, 2.5 * (0.9 * dy - 0.44 * dx))
    lum = 1000 + gradient * (xx / W - 0.5) + peak * np.exp(-r / length)
    img = np.repeat(lum[:, :, None], 3, axis=2) + rng.normal(0, 10 * np.sqrt(3), (H, W, 3))
    return img.astype(np.float32)


def test_galaxy_past_the_edge_is_found():
    yes, border, peak = galaxy_runs_off_frame(_galaxy(110, 2000))
    assert yes, (border, peak)


@pytest.mark.parametrize('length, peak', [(20, 2000), (40, 150), (1, 0)])
def test_galaxy_with_sky_around_it_is_not(length, peak):
    yes, border, peak = galaxy_runs_off_frame(_galaxy(length, peak))
    assert not yes, (border, peak)


def test_steep_gradient_alone_is_not():
    assert not galaxy_runs_off_frame(_galaxy(1, 0, gradient=2000.0))[0]


def test_degenerate_images():
    assert galaxy_runs_off_frame(np.zeros((640, 960, 3), np.float32)) == (False, 0.0, 0.0)
    assert galaxy_runs_off_frame(np.zeros((40, 40, 3), np.float32)) == (False, 0.0, 0.0)


def _args(**kw):
    return types.SimpleNamespace(**{'bg_method': 'dbe', **kw})


def test_offered_for_galaxies_only():
    a = _args()
    auto._offer_plane_background(a, {'galaxy': 0.9})
    assert a._auto_plane_background is True and a.bg_method == 'dbe'
    b = _args()
    auto._offer_plane_background(b, {'galaxy': 0.2, 'emission_nebula': 0.8})
    assert not hasattr(b, '_auto_plane_background')


def test_users_choice_wins():
    a = _args(_explicit_cli_dests={'bg_method'})
    auto._offer_plane_background(a, {'galaxy': 1.0})
    assert not hasattr(a, '_auto_plane_background')
    b = _args(bg_method='mesh')
    auto._offer_plane_background(b, {'galaxy': 1.0})
    assert not hasattr(b, '_auto_plane_background')


@pytest.mark.parametrize('length, method', [(110, 'plane'), (20, 'dbe')])
def test_phase4_switches_on_the_stack(length, method, capsys):
    a = _args(_auto_plane_background=True)
    pp._apply_auto_plane_background(_galaxy(length, 2000), a)
    assert a.bg_method == method and a._auto_plane_background is False
    assert ('runs off the frame' in capsys.readouterr().out) == (method == 'plane')


def test_phase4_leaves_other_runs_alone(monkeypatch):
    monkeypatch.setattr('src.background.galaxy_runs_off_frame', lambda img: 1 / 0)
    a = _args()
    pp._apply_auto_plane_background(np.zeros((8, 8, 3), np.float32), a)
    b = _args(_auto_plane_background=True)              # a failed measurement keeps DBE
    pp._apply_auto_plane_background(np.zeros((8, 8, 3), np.float32), b)
    assert a.bg_method == b.bg_method == 'dbe'
