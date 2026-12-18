"""tools/bench_phase4.py: the display-lightness figures (faint_dL, sky_spots) that see a
stretch crushing faint light toward black, which faint_cnr cannot."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import bench_phase4 as bp  # noqa: E402


def test_lstar_reference_values():
    d = np.array([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]]])
    L = bp._lstar(d)[0]
    assert abs(L[0]) < 1e-9 and abs(L[1] - 100.0) < 1e-6
    assert abs(L[2] - 53.39) < 0.05                     # sRGB 0.5 grey


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    h, w = 200, 300
    sky = np.zeros((h, w), bool)
    sky[:, :150] = True
    faint = ~sky
    lin = 0.012 + np.where(faint, 0.02, 0.0) + rng.normal(0, 0.004, (h, w))   # faint light 5 sigma up
    return lin, faint, sky


def _display(lin, white):
    """A plain linear-to-white stretch, sRGB-encoded."""
    x = np.clip(lin / white, 0, 1)
    enc = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.repeat(enc[..., None], 3, axis=2)


def test_a_too_high_white_point_shows_in_faint_dL_not_in_the_contrast_ratio():
    lin, faint, sky = _scene()
    good, crushed = _display(lin, 0.1), _display(lin, 0.7)         # white 7x too high
    dl_good, _ = bp.display_faint(good, faint, sky)
    dl_bad, _ = bp.display_faint(crushed, faint, sky)
    assert dl_bad < 0.6 * dl_good

    def cnr(D):
        lum = D @ bp.LUMA
        return (lum[faint].mean() - lum[sky].mean()) / bp._robust_sigma(lum[sky])
    assert abs(cnr(good) / cnr(crushed) - 1) < 0.35              # the old figure barely moves


def test_sky_spots_sees_sparse_texture_a_robust_sigma_ignores():
    lin, faint, sky = _scene(1)
    D = _display(lin, 0.1)
    _, clean = bp.display_faint(D, faint, sky)
    spotted = D.copy()
    ys, xs = np.nonzero(sky)
    pick = np.random.default_rng(2).choice(ys.size, ys.size // 50, replace=False)   # 2% of the sky
    spotted[ys[pick], xs[pick]] = 0.6
    _, worms = bp.display_faint(spotted, faint, sky)
    assert worms > clean + 8                             # 12 -> 22 L* here
    lum = spotted @ bp.LUMA
    assert bp._robust_sigma(lum[sky]) < 1.2 * bp._robust_sigma((D @ bp.LUMA)[sky])


def test_variant_override_parses_bools():
    # bool("false") is True: an @flag=false variant used to change nothing
    assert bp._override_value(True, 'nn_restore_gate', 'false') is False
    assert bp._override_value(False, 'deconvolve_nn', 'True') is True
    assert bp._override_value(True, 'x', '0') is False
    assert bp._override_value(0.75, 'nn_deconv_blend', '0.35') == 0.35
    assert bp._override_value(None, 'nn_deconv_blend', '1.0') == 1.0
    with pytest.raises(SystemExit):
        bp._override_value(True, 'nn_restore_gate', 'off')
