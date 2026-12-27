"""multiscale_local_contrast must not carve a dark moat round a saturated star, and must leave
frames without such a star exactly as they were (src/denoising.py, _LC_TOWER)."""
import numpy as np
import pytest

from src import denoising as dn


def _scene(peak, n=400, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    sky = 20.0 + rng.normal(0, 2.0, (n, n))
    neb = (60.0 * np.exp(-((yy - 120) ** 2 + (xx - 300) ** 2) / (2 * 60.0 ** 2))
           + 40.0 * np.exp(-((yy - 300) ** 2 + (xx - 120) ** 2) / (2 * 70.0 ** 2)))
    r = np.hypot(yy - 200, xx - 200)
    star = peak / (1 + (r / 2.2) ** 2) ** 1.6                  # Moffat with extended wings
    lum = sky + neb + star
    return np.stack([lum, lum * 0.95, lum * 0.9], -1).astype(np.float32), r


def _ratios(img, out, r, bands):
    return [float(out[..., 1][(r >= a) & (r < b)].mean() / img[..., 1][(r >= a) & (r < b)].mean())
            for a, b in bands]


def test_saturated_star_leaves_no_moat():
    img, r = _scene(60000.0)
    out = dn.multiscale_local_contrast(img, strength=0.7, scale_fwhm=2.8)
    rat = _ratios(img, out, r, [(12, 16), (16, 22), (22, 30), (30, 45)])
    assert min(rat[:3]) > 0.99          # the wings are not eaten (0.89-0.95 before the fix)
    assert rat[3] > 0.95


def test_the_scene_does_reproduce_the_moat_without_the_fade(monkeypatch):
    monkeypatch.setattr(dn, '_LC_TOWER', 1e30)
    img, r = _scene(60000.0)
    out = dn.multiscale_local_contrast(img, strength=0.7, scale_fwhm=2.8)
    assert _ratios(img, out, r, [(22, 30)])[0] < 0.95


def test_frame_without_a_towering_core_is_bit_identical(monkeypatch):
    img, _ = _scene(300.0)              # a bright star, but nothing 4x the above-sky 99th percentile
    on = dn.multiscale_local_contrast(img, strength=0.7, scale_fwhm=2.8)
    monkeypatch.setattr(dn, '_LC_TOWER', 1e30)
    off = dn.multiscale_local_contrast(img, strength=0.7, scale_fwhm=2.8)
    np.testing.assert_array_equal(on, off)


def test_fade_is_local_far_field_keeps_its_enhancement(monkeypatch):
    img, r = _scene(60000.0)
    on = dn.multiscale_local_contrast(img, strength=0.7, scale_fwhm=2.8)
    monkeypatch.setattr(dn, '_LC_TOWER', 1e30)
    off = dn.multiscale_local_contrast(img, strength=0.7, scale_fwhm=2.8)
    far = r > 120                        # the two nebula blobs sit out there
    assert np.abs(on[far] - off[far]).max() < 0.02 * np.abs(off[far]).max()


def _star_field_beside_a_bright_core(n=600, seed=2):
    """Six stars on faint nebulosity in a frame that also holds an Orion-like core: the core puts
    the frame-wide cap at tens of thousands of ADU, so no star is 4x above it."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    from_core = np.hypot(yy - n / 2, xx - n / 2)
    lum = 150.0 * np.exp(-from_core ** 2 / (2 * 250.0 ** 2)) + rng.normal(0, 3.0, (n, n))
    lum += 60000.0 / (1 + (from_core / 60.0) ** 2) ** 2.2
    wide = 3.8 / (2 * np.sqrt(2 ** (1 / 2.5) - 1))
    stars = []
    for k, peak in enumerate((5000.0, 15000.0, 40000.0, 80000.0, 40000.0, 15000.0)):
        angle = 2 * np.pi * k / 6
        cy, cx = n / 2 + 235 * np.sin(angle), n / 2 + 235 * np.cos(angle)
        r = np.hypot(yy - cy, xx - cx)
        lum += peak * (1 + (r / wide) ** 2) ** -2.5
        stars.append((peak, r))
    return np.stack([lum, lum * 0.95, lum * 0.9], -1).astype(np.float32), stars, from_core


def _worst_ring(img, out, r):
    """Largest loss of a ring round the star, in units of the signal it sits on."""
    before, after = img[..., 1].astype(np.float64), out[..., 1].astype(np.float64)
    around = np.median(before[(r > 40) & (r < 55)])
    return min(float((after - before)[(r >= a) & (r < a + 3)].mean() / around) for a in range(5, 38, 3))


def test_bright_nebula_core_does_not_switch_the_guard_off(monkeypatch):
    """Issue #646: black holes round the bright stars of an Orion stack."""
    img, stars, _ = _star_field_beside_a_bright_core()
    out = dn.multiscale_local_contrast(img, strength=0.7, scale_fwhm=3.8)
    for peak, r in stars:
        assert _worst_ring(img, out, r) > -0.05, peak
    # with the frame-wide level alone, the rings of the brighter stars go black
    monkeypatch.setattr(dn, '_tower_level', lambda lum_m, med, s_m, cap, fwhm: dn._LC_TOWER * cap)
    old = dn.multiscale_local_contrast(img, strength=0.7, scale_fwhm=3.8)
    assert _worst_ring(img, old, stars[3][1]) < -1.0


def test_local_guard_leaves_filaments_alone(monkeypatch):
    """A bright filament thinner than a star's line length is structure, not a star."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:400, :400].astype(np.float64)
    lum = 100.0 * np.exp(-((yy - 200) ** 2 + (xx - 200) ** 2) / (2 * 110.0 ** 2)) + rng.normal(0, 2.0, (400, 400))
    lum += 1500.0 * np.exp(-(yy - 200) ** 2 / (2 * 3.0 ** 2)) * np.exp(-(xx - 200) ** 2 / (2 * 80.0 ** 2))
    img = np.stack([lum] * 3, -1).astype(np.float32)
    new = dn.multiscale_local_contrast(img, strength=0.7, scale_fwhm=3.8)
    monkeypatch.setattr(dn, '_tower_level', lambda lum_m, med, s_m, cap, fwhm: dn._LC_TOWER * cap)
    old = dn.multiscale_local_contrast(img, strength=0.7, scale_fwhm=3.8)
    assert np.abs(old - img).max() > 20.0
    np.testing.assert_allclose(new, old, atol=1.0)
