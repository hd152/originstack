"""Hours on an alt-az mount turn the field by tens of degrees: such frames are kept, and
the stack is cropped to what the frames really cover."""
import argparse
import os

import numpy as np
import pytest

from src import full_field as ff
from src.frame_processor import quality_gate
from src.models import Config, FrameInfo, ProcessingStats
from src.registration import calc_common_crop, centre_shift, credible_fit, fit_support
from tests._rigid_helpers import rigid_transform

H, W = 1080, 1920


def _turn(deg, dx=0.0, dy=0.0, h=H, w=W):
    """Rotation about the frame's centre, then a small move."""
    c = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return rigid_transform(a, c - R @ c + np.array([dx, dy]))


def _catalog(xy):
    out = np.zeros(len(xy), dtype=[('xcentroid', 'f8'), ('ycentroid', 'f8'), ('flux', 'f8')])
    out['xcentroid'], out['ycentroid'] = xy[:, 0], xy[:, 1]
    out['flux'] = np.linspace(5000, 500, len(xy))
    return out


def _star_lists(tf, n=80, seed=0):
    """(reference list, image list): one sky, the image seen through the inverse of ``tf``."""
    rng = np.random.default_rng(seed)
    ref = np.column_stack([rng.uniform(0, W, n), rng.uniform(0, H, n)])
    img = (ref - tf.params[:2, 2]) @ tf.params[:2, :2]
    img = img + rng.normal(0, 0.3, img.shape)
    seen = (img[:, 0] > 0) & (img[:, 0] < W) & (img[:, 1] > 0) & (img[:, 1] < H)
    return _catalog(ref), _catalog(img[seen])


@pytest.mark.parametrize('deg', [-70.0, -31.0, 23.0, 40.0, 180.0])
def test_a_turned_field_with_matching_stars_is_credible(deg):
    tf = _turn(deg, 40, -25)
    assert credible_fit(tf, *_star_lists(tf), H, W) is tf


def test_star_lists_that_run_down_the_frame():
    """As the detector returns them: the first 80 of each list are different sky at 38 deg."""
    tf = _turn(-38.0, 12, 30)
    ref, img = (s[np.argsort(s['ycentroid'])] for s in _star_lists(tf, n=600))
    assert credible_fit(tf, ref, img, H, W) is tf
    assert fit_support(tf, ref, img)[1] > 0.95


def test_a_chance_match_is_not_credible():
    ref, _ = _star_lists(_turn(0.0))
    _, other = _star_lists(_turn(0.0), seed=1)            # another sky
    assert credible_fit(_turn(35.0), ref, other, H, W) is None


def test_few_matching_stars_are_not_enough():
    tf = _turn(35.0)
    assert credible_fit(tf, *_star_lists(tf, n=6), H, W) is None


def test_a_centre_far_away_is_not_credible():
    tf = _turn(35.0, dx=0.5 * W)
    assert credible_fit(tf, *_star_lists(tf, n=400), H, W) is None


def test_small_moves_need_no_star_support():
    ref, _ = _star_lists(_turn(0.0))
    tf = _turn(2.0, 30, 10)
    assert credible_fit(tf, ref, ref[:3], H, W) is tf


def test_a_chance_match_gives_way_to_the_one_many_stars_agree_with():
    true = _turn(28.0, 15, 5)
    ref, img = _star_lists(true)
    found = credible_fit(_turn(1.2, 60, -40), ref, img, H, W)
    np.testing.assert_allclose(found.params, true.params, atol=1.0)


def test_centre_shift_ignores_the_turn():
    dy, dx = centre_shift((0.0, 0.0), _turn(40.0, 12.0, -7.0), H, W)
    assert (dx, dy) == pytest.approx((12.0, -7.0))
    assert centre_shift((3.0, 4.0), None, H, W) == (3.0, 4.0)


@pytest.mark.parametrize('angles', [np.linspace(-40, 30, 15), [0.0, 90.0], [0.0, 180.0, 3.0]])
def test_common_crop_of_a_turning_field_is_covered_by_every_frame(angles):
    tfs = [_turn(a, 10 * np.sin(i), 8 * np.cos(i)) for i, a in enumerate(angles)]
    shifts = [(t.params[1, 2], t.params[0, 2]) for t in tfs]
    top, bottom, left, right = calc_common_crop(shifts, (H, W), transforms=tfs)
    # the circle of half the frame's height is always covered: at least its square
    assert (bottom - top) * (right - left) > 0.9 * (0.69 * H) ** 2
    cnt = ff.coverage_count(shifts, tfs, np.arange(top, bottom), np.arange(left, right), H, W)
    assert (cnt == len(tfs)).all()


def test_extra_margin_shrinks_the_turned_crop():
    tfs = [_turn(-30.0), _turn(30.0)]
    a = calc_common_crop([(0, 0)] * 2, (H, W), transforms=tfs)
    b = calc_common_crop([(0, 0)] * 2, (H, W), transforms=tfs, extra_margin_px=40)
    assert (b[1] - b[0]) * (b[3] - b[2]) < (a[1] - a[0]) * (a[3] - a[2])


def test_largest_rectangle_finds_what_growing_misses():
    ok = np.zeros((40, 60), bool)
    ok[5:35, 25:35] = True
    ok[15:25, 2:58] = True
    core = (18, 21, 28, 31)
    i0, i1, j0, j1 = ff.largest_rectangle(ok, core)
    assert (i0, i1, j0, j1) == (15, 24, 2, 57)
    assert ff.largest_rectangle(np.zeros_like(ok), core) == core


def test_full_field_of_a_turned_session_holds_the_core_and_its_coverage():
    tfs = [_turn(a) for a in np.linspace(-38, 32, 25)]
    shifts = [(0, 0)] * len(tfs)
    core = calc_common_crop(shifts, (H, W), transforms=tfs)
    t, b, le, r = ff.choose_rectangle(shifts, tfs, H, W, core, frac=0.5)
    assert t <= core[0] and b >= core[1] and le <= core[2] and r >= core[3]
    cnt = ff.coverage_count(shifts, tfs, np.arange(t, b), np.arange(le, r), H, W)
    assert np.percentile(cnt, 0.5) >= 0.5 * len(tfs) - 1


def _gate(stars, dynamic_range):
    m = dict(score=60.0, snr=1.7, contrast=6.7, dynamic_range=dynamic_range, fwhm=3.5,
             star_count=stars, background=30.0, ellipticity=0.1)
    f = FrameInfo(path='/x/light.fits', type='light', header={}, metrics=m)
    args = argparse.Namespace(verbose=False, quality_filter=False, quality_threshold=0.0,
                              max_ellipticity=0.5)
    reasons = {}
    kept = quality_gate([f], args, reasons, ProcessingStats(total_frames=1), stages=('hard_limit',))
    return bool(kept), reasons


def test_a_quiet_dark_frame_with_stars_is_kept():
    """12-bit camera, dual-band filter, dark sky: 19 ADU between p1 and p99, 40 stars."""
    assert _gate(40, 19.0)[0]


def test_a_blank_frame_is_still_rejected():
    kept, reasons = _gate(Config.REG_MIN_STARS - 1, 19.0)
    assert not kept and 'dynamic range' in reasons['/x/light.fits']


def _write_turning_session(folder, angles, h=300, w=440):
    from src import fits_file as fits
    rng = np.random.default_rng(3)
    stars = np.column_stack([rng.uniform(-60, w + 60, 150), rng.uniform(-60, h + 60, 150)])
    flux = rng.uniform(1500, 9000, 150)
    yy, xx = np.mgrid[0:h, 0:w]
    paths = []
    for i, a in enumerate(angles):
        tf = _turn(a, 3 * np.sin(i), 2 * np.cos(i), h, w)
        img = 1000.0 + rng.normal(0, 8.0, (h, w))
        for (x, y), f in zip((stars - tf.params[:2, 2]) @ tf.params[:2, :2], flux):
            if -8 < x < w + 8 and -8 < y < h + 8:
                x0, x1 = max(int(x) - 8, 0), min(int(x) + 9, w)
                y0, y1 = max(int(y) - 8, 0), min(int(y) + 9, h)
                s = np.s_[y0:y1, x0:x1]
                img[s] += f * np.exp(-((xx[s] - x) ** 2 + (yy[s] - y) ** 2) / (2 * 1.6 ** 2))
        hdr = fits.Header()
        hdr['BAYERPAT'], hdr['EXPTIME'], hdr['IMAGETYP'] = 'RGGB', 10.0, 'LIGHT'
        p = os.path.join(folder, f'light_{i:02d}.fits')
        fits.PrimaryHDU(np.clip(img, 0, 65535).astype(np.uint16), header=hdr).writeto(p)
        paths.append(p)
    return paths


def test_a_session_turning_seventy_degrees_is_stacked_whole(tmp_path):
    from src import fits_file as fits
    from tests.test_e2e import _load_hwc, _stack
    lights = _write_turning_session(str(tmp_path), np.linspace(-35, 35, 9))
    _, out, _ = _stack(str(tmp_path), {'light': lights, 'W': 440, 'H': 300}, 'turned.fits',
                       calibrate=False, no_affine=False, reg_residual_reject=True)
    assert fits.getheader(out)['NFRAMES'] == 9
    img = _load_hwc(out).mean(axis=2)
    # stars are round points, not arcs, right to the crop's edge; no empty corner pulls the sky down
    assert min(img.shape) > 150
    sky = np.median(img)
    corners = [img[:20, :20], img[:20, -20:], img[-20:, :20], img[-20:, -20:]]
    assert all(abs(np.median(c) - sky) < 0.05 * sky for c in corners)
