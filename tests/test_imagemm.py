"""Joint multi-frame restoration (src/imagemm.py, --imagemm N)."""
import argparse
import threading

import numpy as np
import pytest

from src import imagemm as im
from src import proper_coadd as pc
from src.models import RunCancelled


def _moffat_kernel(fwhm):
    s = fwhm
    return pc.psf_kernel(pc.moffat_params(s, s, 0.0, 3.0))


def _render(H, W, ys, xs, fl, fwhm):
    p = pc.moffat_params(fwhm, fwhm, 0.0, 3.0)
    yy, xx = np.mgrid[:H, :W].astype(float)
    norm = pc._moffat_grid(*np.mgrid[-60:61, -60:61].astype(float), p).sum()
    img = np.zeros((H, W))
    for y, x, f in zip(ys, xs, fl):
        sl = (slice(max(int(y) - 25, 0), int(y) + 26), slice(max(int(x) - 25, 0), int(x) + 26))
        img[sl] += f * pc._moffat_grid(yy[sl] - y, xx[sl] - x, p) / norm
    return img


@pytest.fixture(scope='module')
def field():
    """Frames whose seeing changes a lot (FWHM 2.5-6.5 px), a cosmic ray and a satellite trail."""
    rng = np.random.default_rng(11)
    H, W, N = 240, 300, 18
    gy, gx = np.mgrid[30:H - 20:36, 30:W - 20:36]                 # isolated: PSF stars
    ys = gy.ravel() + rng.uniform(-4, 4, gy.size)
    xs = gx.ravel() + rng.uniform(-4, 4, gx.size)
    fl = rng.lognormal(9, 0.8, gy.size)
    fwhms = np.linspace(2.5, 6.5, N)
    rng.shuffle(fwhms)
    Fs = rng.uniform(0.85, 1.1, N)
    frames = np.stack([F * _render(H, W, ys, xs, fl, s) + 200 + rng.normal(0, 6.0, (H, W))
                       for s, F in zip(fwhms, Fs)])
    A = np.ascontiguousarray(frames.astype(np.float32)[..., None].repeat(3, -1))
    A[4, 120, 90, :] += 6000.0                                   # a cosmic ray
    A[7, 45, :, :] += 400.0                                     # a satellite trail
    ref = A.mean(0)
    ref[120, 90] = np.median(A[:, 120, 90], 0)
    ref[45] = np.median(A[:, 45], 0)
    stats = {}
    coadd = pc.proper_coadd(A, ref, fwhm=4.5, verbose=False, stats=stats)
    assert coadd is not None and 'frames_psf' in stats
    return A, coadd, stats


def _fwhm(img):
    stars = pc.select_psf_stars(img[..., 1], 5.0)
    p, _ = pc.fit_psf(img[..., 1], stars)
    return pc.psf_fwhm(p)


def test_group_frames_sorts_by_seeing_and_keeps_three_per_group():
    fw = [5.0, 2.0, 4.0, 3.0, 6.0, 2.5, 3.5]
    parts = im.group_frames(fw, 8)
    assert len(parts) == 2 and all(len(p) >= 3 for p in parts)
    assert sorted(sum(parts, [])) == list(range(7))
    assert max(fw[i] for i in parts[0]) <= min(fw[i] for i in parts[1])
    assert im.group_frames([3.0, 4.0], 8) == [[0, 1]]
    assert len(im.group_frames(np.arange(100.0), 8)) == 8


def test_mm_restore_sharpens_keeps_flux_and_loss_falls():
    rng = np.random.default_rng(5)
    H, W = 96, 112
    ys, xs = rng.uniform(12, H - 12, 15), rng.uniform(12, W - 12, 15)
    fl = rng.lognormal(8, 0.5, 15)
    widths = (2.5, 4.0, 6.0)
    data = np.stack([_render(H, W, ys, xs, fl, w) + rng.normal(0, 1.0, (H, W)) for w in widths])
    wts = np.ones_like(data)
    kernels = [_moffat_kernel(w) for w in widths]
    hist = []
    x0 = data.mean(0)
    out = im.mm_restore(data, wts, kernels, x0, 60, pad=pc._PSF_R + 8, pedestal=20.0,
                        history=hist)
    assert out.shape == (H, W) and np.all(np.isfinite(out))
    assert abs(out.sum() / x0.sum() - 1.0) < 0.02
    assert hist[-1] < 0.2 * hist[0]
    assert all(b <= a * 1.001 for a, b in zip(hist, hist[1:]))
    i = int(np.argmax(fl))
    y, x = int(round(ys[i])), int(round(xs[i]))
    assert out[y - 1:y + 2, x - 1:x + 2].max() > 1.5 * x0[y - 1:y + 2, x - 1:x + 2].max()


def _aperture_fluxes(img, H, W):
    """Flux of each grid star in a 15 px aperture, above the median of the star-free sky. (A
    local annulus would read the restoration's dip round each star, which shrinks with the
    iterations, as extra star flux: 4% at 10 iterations, 1% at 40.)"""
    yy, xx = np.mgrid[:H, :W]
    centres = list(zip(*[a.ravel() for a in np.mgrid[30:H - 20:36, 30:W - 20:36]]))
    free = np.ones((H, W), bool)
    for y, x in centres:
        free &= np.hypot(yy - y, xx - x) > 17
    sky = np.median(img[free])
    return np.array([(img[np.hypot(yy - y, xx - x) < 15] - sky).sum() for y, x in centres])


def test_imagemm_is_sharper_than_the_coadd_keeps_flux_and_drops_outliers(field):
    A, coadd, stats = field
    st = {}
    out = im.imagemm(A, stats['frames_psf'], coadd, iterations=60, verbose=False, stats=st)
    assert out is not None and out.shape == coadd.shape and out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert st['groups'] >= 2 and st['frames'] == len(stats['frames_psf'])
    assert _fwhm(out) < 0.7 * _fwhm(coadd)
    # flux: on the frames' transparency-normalised mean's scale (F = 1 at the median frame)
    F = np.array([stats['frames_psf'][j][1] for j in range(len(A))])
    ref = (A[..., 1] / F[:, None, None]).mean(0)
    H, W = ref.shape
    ratio = _aperture_fluxes(out[..., 1], H, W) / _aperture_fluxes(ref, H, W)
    assert abs(np.median(ratio) - 1.0) < 0.02, (np.median(ratio), len(st['loss'][1]))
    sky = np.median(out[..., 1])
    assert out[120, 90, 1] < sky + 40                           # cosmic ray gone
    assert np.median(out[45, 20:280, 1]) < sky + 15             # trail gone


def test_too_few_frames_or_nothing_to_do(field):
    A, coadd, stats = field
    two = dict(list(stats['frames_psf'].items())[:2])
    assert im.imagemm(A, two, coadd, iterations=5, verbose=False) is None
    assert im.imagemm(A, stats['frames_psf'], coadd, iterations=0, verbose=False) is None


def test_cancel(field):
    A, coadd, stats = field
    ev = threading.Event()
    ev.set()
    with pytest.raises(RunCancelled):
        im.imagemm(A, stats['frames_psf'], coadd, iterations=5, verbose=False, cancel_event=ev)


def test_off_by_default_and_fingerprinted():
    from src.checkpoint import _P23_GROUPS
    from src.cli import build_parser
    p = build_parser()
    assert p.parse_args(['-d', 'x']).imagemm == 0
    assert p.parse_args(['-d', 'x', '--imagemm', '40']).imagemm == 40
    assert p.parse_args(['-d', 'x']).imagemm_scale == 1
    assert p.parse_args(['-d', 'x', '--imagemm-scale', '2']).imagemm_scale == 2
    with pytest.raises(SystemExit):
        p.parse_args(['-d', 'x', '--imagemm-scale', '3'])
    for dest in ('imagemm', 'imagemm_scale'):
        grp = next(g for g in p._action_groups
                   if any(a.dest == dest for a in g._group_actions))
        assert grp.title in _P23_GROUPS


def test_side_file_written_and_stack_untouched(field, tmp_path):
    from astropy.io import fits

    from src.stacking import _imagemm_side_file
    A, coadd, stats = field
    before = coadd.copy()
    args = argparse.Namespace(imagemm=10, output=str(tmp_path / 'm42.fits'))
    _imagemm_side_file(args, A, stats, coadd)
    assert np.array_equal(coadd, before)
    with fits.open(tmp_path / 'm42_imagemm.fits') as hd:
        h = hd[0].header
        assert h['IMAGEMM'] is True and h['IMMITER'] == 10
        assert 'CREATOR' not in h                          # --from-stack takes it as a linear image
        assert hd[0].data.shape == (3,) + coadd.shape[:2]
    args.imagemm = 0
    (tmp_path / 'm42_imagemm.fits').unlink()
    _imagemm_side_file(args, A, stats, coadd)
    assert not (tmp_path / 'm42_imagemm.fits').exists()


def test_each_session_of_a_multi_session_run_gets_its_own_file(field, tmp_path):
    """Hierarchical runs stack each session to <temp>/<session>_stack.fits (deleted after the
    combine) while args.output stays the run's: named after it alone, every session overwrote
    the one before."""
    import os

    from src.stacking import _imagemm_path, _imagemm_side_file
    out = str(tmp_path / 'Whirlpool Galaxy_stacked.fits')
    args = argparse.Namespace(imagemm=3, output=out)
    base = str(tmp_path / 'Whirlpool Galaxy_stacked')
    assert _imagemm_path(args, None) == base + '_imagemm.fits'
    assert _imagemm_path(args, out) == base + '_imagemm.fits'
    tmp = os.path.join(str(tmp_path / 'temp'), 'Whirlpool_Galaxy_2026-07-01_21-09-40_stack.fits')
    assert _imagemm_path(args, tmp) == base + '_Whirlpool_Galaxy_2026-07-01_21-09-40_imagemm.fits'
    assert _imagemm_path(argparse.Namespace(output=None), tmp) is None

    A, coadd, stats = field
    args.output = str(tmp_path / 'new' / 'Whirlpool Galaxy_stacked.fits')   # not made yet
    for sess in ('night1', 'night2'):
        _imagemm_side_file(args, A, stats, coadd, str(tmp_path / f'{sess}_stack.fits'))
    assert sorted(p.name for p in (tmp_path / 'new').glob('*_imagemm.fits')) == [
        'Whirlpool Galaxy_stacked_night1_imagemm.fits', 'Whirlpool Galaxy_stacked_night2_imagemm.fits']


def test_half_float_stack_matches_float32(field):
    """The pipeline's default aligned stack is float16 (frame_store.HalfFloatStack)."""
    from src.frame_store import HalfFloatStack
    A, coadd, stats = field
    hs = HalfFloatStack(np.zeros(A.shape, np.float16))
    for j in range(len(A)):
        hs.write_frame(j, A[j].copy())
    a = im.imagemm(A, stats['frames_psf'], coadd, iterations=15, verbose=False)
    b = im.imagemm(hs, stats['frames_psf'], coadd, iterations=15, verbose=False)
    peak = float(a[..., 1].max() - np.median(a[..., 1]))
    assert np.max(np.abs(a - b)) < 0.01 * peak


def test_block_mean_and_spread_are_adjoint():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(12, 18))
    b = rng.normal(size=(6, 9))
    assert np.isclose((im._block_mean(a, 2) * b).sum(), (a * im._block_spread(b, 2)).sum())
    assert np.allclose(im._block_mean(im._block_spread(b, 2), 2), b / 4)
    k = im.fine_kernel(pc.moffat_params(2.0, 2.0, 0.0, 3.0), 2)
    assert k.shape == (4 * pc._PSF_R + 1,) * 2 and np.isclose(k.sum(), 1.0)


@pytest.fixture(scope='module')
def undersampled():
    """Small stars (FWHM 1.6-2.4 px) rendered on a grid twice as fine, then binned 2x2."""
    rng = np.random.default_rng(21)
    H, W, N = 170, 204, 14
    gy, gx = np.mgrid[24:H - 18:34, 24:W - 18:34]                 # isolated: PSF stars
    ys = gy.ravel() + rng.uniform(-2, 2, gy.size)
    xs = gx.ravel() + rng.uniform(-2, 2, gx.size)
    fl = rng.lognormal(10.0, 0.6, gy.size)
    fwhms = rng.uniform(1.6, 2.4, N)
    Fs = rng.uniform(0.9, 1.1, N)
    frames = []
    for s, F in zip(fwhms, Fs):
        fine = _render(2 * H, 2 * W, 2 * ys + 0.5, 2 * xs + 0.5, fl, 2 * s)   # fine-grid flux
        frames.append(F * fine.reshape(H, 2, W, 2).sum(axis=(1, 3)) + 200 + rng.normal(0, 5.0, (H, W)))
    A = np.ascontiguousarray(np.stack(frames).astype(np.float32)[..., None].repeat(3, -1))
    stats = {}
    coadd = pc.proper_coadd(A, A.mean(0), fwhm=2.0, verbose=False, stats=stats)
    assert coadd is not None and 'frames_psf' in stats
    F = np.array([stats['frames_psf'][j][1] for j in range(N)])
    truth = np.zeros((2 * H, 2 * W))                    # point sources, flux per native pixel
    for y, x, f in zip(2 * ys + 0.5, 2 * xs + 0.5, fl * np.median(Fs / F)):
        iy, ix = int(np.floor(y)), int(np.floor(x))
        fy, fx = y - iy, x - ix
        truth[iy:iy + 2, ix:ix + 2] += 4 * f * np.outer([1 - fy, fy], [1 - fx, fx])
    return A, coadd, stats, truth


def test_super_resolution_is_closer_to_the_truth_and_keeps_flux(undersampled):
    from scipy import ndimage as ndi
    A, coadd, stats, truth = undersampled
    H, W = A.shape[1:3]
    one = im.imagemm(A, stats['frames_psf'], coadd, iterations=60, verbose=False)
    st = {}
    two = im.imagemm(A, stats['frames_psf'], coadd, iterations=60, verbose=False, stats=st, scale=2)
    assert two.shape == (2 * H, 2 * W, 3) and st['scale'] == 2
    up = ndi.zoom(one[..., 1], 2, order=3, grid_mode=True, mode='nearest')
    tb = ndi.gaussian_filter(truth, 1.0)               # detail below the native pixel
    m = tb > 1

    def err(img):
        e = ndi.gaussian_filter(img - np.median(img), 1.0) - tb
        return np.sqrt((e[m] ** 2).mean())
    assert err(two[..., 1]) < 0.8 * err(up)
    # same flux (pixel values keep the stack's scale, so a sum over 4x the pixels is 4x) and sky
    sky1, sky2 = np.median(one[..., 1]), np.median(two[..., 1])
    assert abs(sky2 - sky1) < 0.5
    f1 = (one[..., 1] - sky1).sum()
    f2 = (two[..., 1] - sky2).sum() / 4
    assert abs(f2 / f1 - 1) < 0.01
    # no fine-grid pattern in the sky: its noise is not above the scale-1 result's
    far = ndi.gaussian_filter(truth, 6.0) < 0.05
    assert np.std(two[..., 1][far]) < 1.2 * np.std(up[far])


def test_side_file_at_twice_the_resolution(field, tmp_path):
    from astropy.io import fits

    from src.stacking import _imagemm_side_file
    A, coadd, stats = field
    args = argparse.Namespace(imagemm=4, imagemm_scale=2, output=str(tmp_path / 'm42.fits'))
    _imagemm_side_file(args, A, stats, coadd)
    with fits.open(tmp_path / 'm42_imagemm.fits') as hd:
        assert hd[0].header['IMMSCALE'] == 2
        assert hd[0].data.shape == (3, 2 * coadd.shape[0], 2 * coadd.shape[1])
