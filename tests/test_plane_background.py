"""--bg-method plane: one robust plane per channel on DBE's own sky patches."""
import numpy as np
import pytest

import src.background as bg

H, W = 480, 720


def _scene(glow_peak=0.0, seed=0):
    """Sky + a planar gradient per channel + noise, optionally a broad faint glow that
    fills the middle of the frame (the case DBE's local fit takes away)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    img = np.empty((H, W, 3))
    for c, (gy, gx) in enumerate([(60.0, -40.0), (45.0, -30.0), (30.0, -20.0)]):
        img[:, :, c] = 1000.0 + gy * (yy / H - 0.5) + gx * (xx / W - 0.5)
    glow = glow_peak * np.exp(-0.5 * ((yy - H / 2) ** 2 + (xx - W / 2) ** 2) / 220.0 ** 2)
    img += glow[:, :, None]
    img += rng.normal(0, 10, img.shape)
    return img.astype(np.float32), glow


def _kept(method):
    """Share of the glow's centre-to-corner contrast that survives ``method``."""
    with_glow, glow = _scene(glow_peak=25.0)
    without, _ = _scene(glow_peak=0.0)
    d = method(with_glow) - method(without)            # same noise: only the glow's effect
    lum = d.mean(axis=2)
    centre = np.median(lum[H // 2 - 40:H // 2 + 40, W // 2 - 60:W // 2 + 60])
    corner = np.median(lum[:60, :90])
    true = np.median(glow[H // 2 - 40:H // 2 + 40, W // 2 - 60:W // 2 + 60]) - np.median(glow[:60, :90])
    return (centre - corner) / true


def test_robust_plane_fit_recovers_the_plane_through_outliers():
    rng = np.random.default_rng(1)
    coords = rng.uniform(0, 1, (400, 2))
    values = 500.0 + 80.0 * (coords[:, 0] - 0.5) - 30.0 * (coords[:, 1] - 0.5) + rng.normal(0, 1, 400)
    values[:40] += 200.0                                   # 10% of the patches on a nebula
    a, b, c = bg._robust_plane_fit(coords, values, outlier_sigma=2.5, max_iter=3)
    assert abs(a - 500.0) < 1.0 and abs(b - 80.0) < 2.0 and abs(c + 30.0) < 2.0


def test_plane_removes_a_planar_gradient():
    img, _ = _scene()
    out = bg.plane_background_extraction(img, patch_size=32)
    for c in range(3):
        blocks = out[:, :, c][:H // 60 * 60, :W // 60 * 60].reshape(H // 60, 60, W // 60, 60)
        med = np.median(blocks, axis=(1, 3))
        assert np.ptp(med) < 4.0                          # gradient was 30-60 ADU across


def test_plane_keeps_a_broad_glow_that_dbe_takes():
    kept_plane = _kept(lambda im: bg.plane_background_extraction(im, patch_size=32))
    kept_dbe = _kept(lambda im: bg.dynamic_background_extraction(im, patch_size=32))
    assert kept_plane > 0.8
    assert kept_plane > kept_dbe + 0.2


def test_curved_sky_removes_a_curve_and_keeps_a_nebula():
    """``curved`` (the narrowband survey's sky): a quadratic gradient goes, a glow narrower than the
    frame stays; the plane leaves the curve in."""
    img, _ = _scene()
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    bent = img + (80.0 * (yy / H - 0.5) ** 2 - 60.0 * (xx / W - 0.5) * (yy / H - 0.5))[:, :, None].astype(np.float32)

    def left(out):
        return np.ptp(np.median(out.mean(axis=2).reshape(H // 60, 60, W // 60, 60), axis=(1, 3)))
    assert left(bg.plane_background_extraction(bent, patch_size=32, curved=True)) < 2.5
    assert left(bg.plane_background_extraction(bent, patch_size=32)) > 10.0
    glow = (25.0 * np.exp(-0.5 * ((yy - 0.4 * H) ** 2 + (xx - 0.3 * W) ** 2) / 45.0 ** 2))[:, :, None]
    kept = (bg.plane_background_extraction((img + glow).astype(np.float32), patch_size=32, curved=True)
            - bg.plane_background_extraction(img, patch_size=32, curved=True)).mean(axis=2)
    at = glow[:, :, 0] > 15.0
    assert (kept[at].mean() - np.median(kept)) / glow[:, :, 0][at].mean() > 0.85


def test_cli_accepts_bg_method_plane():
    from src.cli import build_parser
    args = build_parser().parse_args(['-d', 'lights', '--bg-method', 'plane'])
    assert args.bg_method == 'plane'


def test_no_vignette_map_note_uses_the_stack_header():
    """--from-stack runs no Phase 1: the note must not claim that a corrected stack has no map."""
    from types import SimpleNamespace as NS

    from src.postprocess import _no_vignette_map
    assert _no_vignette_map(NS())                                          # full run, no map
    assert not _no_vignette_map(NS(vignette_map='map.fits'))
    assert not _no_vignette_map(NS(_learned_vignette_digest='abc'))
    assert _no_vignette_map(NS(_stack_header={'VIGNMAP': 'none'}))
    assert not _no_vignette_map(NS(_stack_header={'VIGNMAP': 'learned'}))
    assert not _no_vignette_map(NS(_stack_header={'VIGNMAP': 'file'}))
    assert not _no_vignette_map(NS(_stack_header={}))                      # older stack: not known


@pytest.mark.parametrize('masters, expected', [
    ({}, 'none'), ({'vignette_frac': H}, 'learned'), ({'vignette': H}, 'file')])
def test_stack_header_records_the_vignette_map(masters, expected):
    from src import fits_file as fits
    from src.cli import build_parser
    from src.io_fits import populate_fits_header
    from src.models import ProcessingStats
    args = build_parser().parse_args(['-d', 'lights'])
    header = fits.Header()
    populate_fits_header(header, [], ProcessingStats(), args, (H, W, 3), [], masters)
    assert header['VIGNMAP'] == expected
