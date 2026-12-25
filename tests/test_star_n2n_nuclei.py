"""Galaxy nuclei are kept by --remove-stars-method nn (star_n2n.keep_nuclei).

The network removed Black Eye's nucleus as a star (0.14 / 0.38 / 0.62 of its light left
within 3 / 12 / 25 px); under --galaxy-mode the nucleus at the centre of the fitted galaxy
ellipse is now restored. Real stack: 1.00 within 25 px, 0.97 within 50 px."""
import argparse

import numpy as np

from src import star_n2n as sn


def _galaxy(h=300, w=400, cy=150.0, cx=210.0, star=(60, 330)):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r = np.hypot((yy - cy) / 0.7, xx - cx)
    disc = 400.0 * np.exp(-r / 40.0)
    nucleus = 3000.0 * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / 2.0 ** 2)
    st = 2500.0 * np.exp(-0.5 * ((yy - star[0]) ** 2 + (xx - star[1]) ** 2) / 1.5 ** 2)
    sky = 1000.0 + rng.normal(0, 5, (h, w))
    lum = (sky + disc + nucleus + st).astype(np.float32)
    img = np.repeat(lum[..., None], 3, axis=2)
    starless = np.repeat((sky + disc).astype(np.float32)[..., None], 3, axis=2)
    return img, starless


def test_the_nucleus_is_found_at_the_galaxy_centre():
    img, _ = _galaxy()
    n = sn.galaxy_nucleus(img)
    assert n is not None
    assert abs(n[0] - 150) <= 1 and abs(n[1] - 210) <= 1


def test_keep_nuclei_restores_the_nucleus_and_leaves_stars_removed():
    img, starless = _galaxy()
    kept = sn.keep_nuclei(img, starless, [(150, 210)])
    np.testing.assert_allclose(kept[150, 210], img[150, 210])
    # the field star stays removed
    np.testing.assert_allclose(kept[60, 330], starless[60, 330])
    # far from the nucleus nothing changes
    np.testing.assert_array_equal(kept[:, :100], starless[:, :100])


def test_only_under_galaxy_mode():
    img, _ = _galaxy()
    assert sn.nuclei_for(img, argparse.Namespace(galaxy_mode=False)) == []
    assert sn.nuclei_for(img, None) == []
    got = sn.nuclei_for(img, argparse.Namespace(galaxy_mode=True, galaxy_center=None))
    assert len(got) == 1


def test_galaxy_center_override_is_used():
    img, _ = _galaxy()
    args = argparse.Namespace(galaxy_mode=True, galaxy_center='210,150', galaxy_mask_radius=40)
    (y, x), = sn.nuclei_for(img, args)
    assert abs(y - 150) <= 1 and abs(x - 210) <= 1


def test_no_nuclei_changes_nothing():
    img, starless = _galaxy()
    assert sn.keep_nuclei(img, starless, []) is starless
