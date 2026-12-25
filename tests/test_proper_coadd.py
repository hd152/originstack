"""Proper image coaddition (src/proper_coadd.py, --proper-coadd)."""
import numpy as np
import pytest

from src import proper_coadd as pc

_NATIVE = pc._native is not None and hasattr(pc._native, 'proper_coadd_prep')




@pytest.fixture(scope='module')
def field():
    rng = np.random.default_rng(1)
    H, W, N = 240, 300, 24
    yy, xx = np.mgrid[:H, :W].astype(float)
    ys, xs = rng.uniform(20, H - 20, 70), rng.uniform(20, W - 20, 70)
    fl = rng.lognormal(9, 0.8, 70)

    def render(sig):
        p = pc.moffat_params(sig, sig, 0.0, 3.0)
        norm = pc._moffat_grid(*np.mgrid[-60:61, -60:61].astype(float), p).sum()
        img = np.zeros((H, W))
        for y, x, f in zip(ys, xs, fl):
            sl = (slice(int(y) - 25, int(y) + 26), slice(int(x) - 25, int(x) + 26))
            img[sl] += f * pc._moffat_grid(yy[sl] - y, xx[sl] - x, p) / norm
        return img
    sigmas = rng.uniform(2.5, 5.0, N)          # per-frame FWHM, px
    Fs = rng.uniform(0.8, 1.1, N)
    frames = np.stack([F * render(s) + 200 + rng.normal(0, 6.0, (H, W)) for s, F in zip(sigmas, Fs)])
    A = np.ascontiguousarray(frames.astype(np.float32)[..., None].repeat(3, -1))
    A[5, 100, 100, :] += 5000.0                                     # a cosmic ray
    return A, Fs


def _fwhm(img):
    stars = pc.select_psf_stars(img[..., 1], 5.0)
    p, _ = pc.fit_psf(img[..., 1], stars)
    return pc.psf_fwhm(p)


def test_sharper_than_the_weighted_mean_and_flux_preserved(field):
    A, Fs = field
    w = Fs ** 2
    wmean = (A / Fs[:, None, None, None] * w[:, None, None, None]).sum(0) / w.sum()
    # a mean, like the pipeline's sigma-clip stack (a median of star profiles of
    # different widths is not flux-preserving, so it cannot be the flux yardstick)
    ref = A.mean(0)
    ref[100, 100] = np.median(A[:, 100, 100], 0)       # clipped there, as sigma-clip would be
    out = pc.proper_coadd(A, ref, fwhm=5.0, verbose=False)
    assert out is not None and out.shape == ref.shape and out.dtype == np.float32
    assert _fwhm(out) < _fwhm(wmean)              # MTF = weighted RMS >= weighted mean
    # flux: the zero-frequency term is the w-weighted mean of M_j / F_j whatever the PSF
    # model; F_j is relative to the median frame, so the total equals the truth (wmean,
    # F = 1) times the median transparency
    def total(img):
        g = img[..., 1].astype(np.float64)
        return (g - np.median(g)).sum()
    assert abs(total(out) / (total(wmean) * np.median(Fs)) - 1.0) < 0.01
    # the cosmic ray in one frame is gone
    assert out[100, 100, 1] < np.median(out[..., 1]) + 30


def test_no_stars_falls_back():
    rng = np.random.default_rng(2)
    A = rng.normal(100, 5, (5, 64, 80, 3)).astype(np.float32)
    assert pc.proper_coadd(A, A.mean(0), verbose=False) is None


@pytest.mark.skipif(not _NATIVE, reason='astro_native lacks proper_coadd kernels')
def test_native_prep_bit_identical_to_numpy():
    rng = np.random.default_rng(3)
    H, W, C, pad = 50, 70, 3, 8
    fr = rng.normal(500, 40, (H, W, C)).astype(np.float32)
    fr[10, 10] += 9000
    ref_sig = rng.normal(0, 30, (C, H, W)).astype(np.float32)
    ref_sig[:, 20:23, 30:33] += 4000
    sky, sig = [480.0, 510.5, 495.25], [35.0, 41.0, 38.5]
    a = np.zeros((C, H + 2 * pad, W + 2 * pad + 3), np.float32)
    b = a.copy()
    na = pc._native.proper_coadd_prep(fr, ref_sig, a, float(np.float32(0.93)),
                                      [float(np.float32(v)) for v in sky],
                                      [float(np.float32(v ** 2)) for v in sig],
                                      pc._REJECT_K, pc._SIGNAL_FRAC, pad)
    nb = pc._prep_numpy(fr, ref_sig, b, np.float32(0.93), sky, sig, H, W) if pad == pc._PAD else None
    if nb is None:                                  # the numpy mirror uses the module pad
        b2 = np.zeros((C, H + 2 * pc._PAD, W + 2 * pc._PAD), np.float32)
        nb = pc._prep_numpy(fr, ref_sig, b2, np.float32(0.93), sky, sig, H, W)
        b[:, pad:pad + H, pad:pad + W] = b2[:, pc._PAD:pc._PAD + H, pc._PAD:pc._PAD + W]
    assert na == nb >= C                               # at least the spike in every channel
    np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(not _NATIVE, reason='astro_native lacks proper_coadd kernels')
def test_native_accum_matches_numpy():
    """One accumulate step from zero: f64 arithmetic, then a single f32 rounding."""
    rng = np.random.default_rng(4)
    fm = (rng.normal(size=(20, 17)) + 1j * rng.normal(size=(20, 17))).astype(np.complex64)
    ph = (rng.normal(size=(20, 17)) + 1j * rng.normal(size=(20, 17))).astype(np.complex64)
    num = np.zeros((20, 17), np.complex64)
    den = np.zeros((20, 17), np.float32)
    pc._native.proper_coadd_accum32(num.view(np.float32), den, fm.view(np.float32), ph.view(np.float32), 0.7, 1.3)
    want = 0.7 * fm.astype(np.complex128) * np.conj(ph.astype(np.complex128))
    np.testing.assert_array_equal(num, want.astype(np.complex64))
    np.testing.assert_array_equal(den, (1.3 * np.abs(ph.astype(np.complex128)) ** 2).astype(np.float32))


@pytest.mark.skipif(not _NATIVE, reason='astro_native lacks proper_coadd kernels')
def test_native_and_numpy_paths_agree(field, monkeypatch):
    A, _ = field
    ref = np.median(A, 0)
    a = pc.proper_coadd(A, ref, fwhm=5.0, verbose=False)
    monkeypatch.setattr(pc, '_native', None)
    b = pc.proper_coadd(A, ref, fwhm=5.0, verbose=False)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-3 * float(np.std(a)))


def test_on_by_default_with_a_single_opt_out():
    """One store_false action (the desktop form keys on dest; two actions sharing it break that)."""
    from src.cli import build_parser
    p = build_parser()
    assert p.parse_args(['-d', 'x']).proper_coadd is True
    assert p.parse_args(['-d', 'x', '--no-proper-coadd']).proper_coadd is False
    acts = [a for a in p._actions if a.dest == 'proper_coadd']
    assert len(acts) == 1 and acts[0].option_strings == ['--no-proper-coadd']


@pytest.mark.skipif(not _NATIVE, reason='astro_native lacks proper_coadd kernels')
def test_accum32_matches_numpy_f64_accumulation():
    """Several frames into float32 accumulators vs the numpy fallback's float64 sums."""
    rng = np.random.default_rng(5)
    n64, d64 = np.zeros((20, 17), np.complex128), np.zeros((20, 17))
    n32, d32 = np.zeros((20, 17), np.complex64), np.zeros((20, 17), np.float32)
    for i in range(3):
        fm = (rng.normal(size=(20, 17)) + 1j * rng.normal(size=(20, 17))).astype(np.complex64)
        ph = (rng.normal(size=(20, 17)) + 1j * rng.normal(size=(20, 17))).astype(np.complex64)
        wn, wf = 0.7 + i, 1.3
        n64 += wn * (fm * np.conj(ph))
        d64 += wf * (ph.real.astype(np.float64) ** 2 + ph.imag.astype(np.float64) ** 2)
        pc._native.proper_coadd_accum32(n32.view(np.float32), d32, fm.view(np.float32), ph.view(np.float32), wn, wf)
    np.testing.assert_allclose(n32, n64, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(d32, d64, rtol=1e-6)


def test_combine_is_deterministic(field):
    """Per-thread accumulators summed in a fixed order: identical output run to run."""
    A, _ = field
    ref = A.mean(0)
    a = pc.proper_coadd(A, ref, fwhm=5.0, verbose=False)
    b = pc.proper_coadd(A, ref, fwhm=5.0, verbose=False)
    np.testing.assert_array_equal(a, b)


def test_frame_sky_noise_native_matches_numpy():
    """astro_native.frame_sky_noise == _sky / _noise per channel, bit for bit."""
    an = pytest.importorskip("astro_native")
    if not hasattr(an, "frame_sky_noise"):
        pytest.skip("astro_native without frame_sky_noise")
    from src import proper_coadd as pc
    rng = np.random.default_rng(3)
    cases = [rng.normal(1000, 30, (203, 417, 3)).astype(np.float32),
             np.round(rng.normal(50, 4, (64, 90, 3))).astype(np.float32),     # ties
             rng.normal(0, 1, (40, 50, 3)).astype(np.float32)]                # < 1000 diffs
    fr = rng.normal(500, 10, (120, 160, 3)).astype(np.float32)
    fr[rng.random(fr.shape) < 0.05] = np.nan
    fr[:8, :, 1] = np.inf
    cases.append(fr)
    for fr in cases:
        sky, sig = an.frame_sky_noise(fr)
        for c in range(3):
            ref_sky, ref_sig = pc._sky(fr[..., c]), pc._noise(fr[..., c])
            assert sky[c] == ref_sky
            assert (sig[c] == ref_sig) or (np.isnan(sig[c]) and np.isnan(ref_sig))


_TILED = _NATIVE and pc._tiled_ok(np.zeros((1, 1, 1, 3), np.float32))


@pytest.mark.skipif(not _TILED, reason='astro_native lacks the tiled proper_coadd kernels')
def test_prep_rows_bit_identical_to_prep():
    """proper_coadd_prep_rows (bands of rows, batches of frames) == proper_coadd_prep."""
    rng = np.random.default_rng(6)
    H, W, C, pad = 37, 70, 3, 8
    frs = [rng.normal(500, 40, (H, W, C)).astype(np.float32) for _ in range(2)]
    frs[1][10, 10] += 9000
    ref_sig = rng.normal(0, 30, (C, H, W)).astype(np.float32)
    ref_sig[:, 20:23, 30:33] += 4000
    Fs, skies, sig2s = [1.0, 0.9], [[480.0, 510.5, 495.25], [470.0, 505.0, 490.5]], [[1225.0, 1681.0, 1482.25]] * 2
    PW = W + 2 * pad + 3
    full = [np.zeros((C, H + 2 * pad, PW), np.float32) for _ in frs]
    n_full = sum(pc._native.proper_coadd_prep(fr, ref_sig, b, F, sk, s2, 5.0, 0.15, pad)
                 for fr, b, F, sk, s2 in zip(frs, full, Fs, skies, sig2s))
    n_rows = 0
    for y0 in range(0, H, 5):
        nb = min(5, H - y0)
        band = np.full((2, C, nb, PW), np.nan, np.float32)            # every element is written
        n_rows += pc._native.proper_coadd_prep_rows(frs, ref_sig, band, y0, Fs, sum(skies, []),
                                                    sum(sig2s, []), 5.0, 0.15, pad)
        for b in range(2):
            np.testing.assert_array_equal(band[b], full[b][:, pad + y0:pad + y0 + nb])
    assert n_rows == n_full > 0


@pytest.mark.skipif(not _TILED, reason='astro_native lacks the tiled proper_coadd kernels')
def test_scatter_tiles_and_accum32_tile_match_accum32():
    """proper_coadd_scatter_tiles is a pure copy into (tile, row, column) blocks, and
    proper_coadd_accum32_tile on those blocks == proper_coadd_accum32 frame by frame."""
    rng = np.random.default_rng(7)
    C, PH, NF, CB, B = 3, 11, 37, 8, 2
    NT = -(-NF // CB)
    spec = (rng.normal(size=(B, C + 1, PH, NF)) + 1j * rng.normal(size=(B, C + 1, PH, NF))).astype(np.complex64)
    tiles = np.zeros((B * (C + 1), NT, PH, CB), np.complex64)
    for r0 in range(0, PH, 4):                                    # scattered in row bands
        rows = np.ascontiguousarray(spec[:, :, r0:r0 + 4].reshape(B * (C + 1), -1, NF))
        pc._native.proper_coadd_scatter_tiles(rows.view(np.float32), tiles.view(np.float32),
                                              list(range(B * (C + 1))), r0)
    flat = tiles.transpose(0, 2, 1, 3).reshape(B, C + 1, PH, NT * CB)
    np.testing.assert_array_equal(flat[..., :NF], spec)
    wn, wf = rng.uniform(0.5, 2, B * C), rng.uniform(0.5, 2, B * C)
    n_ref = np.zeros((C, PH, NF), np.complex64)
    d_ref = np.zeros((C, PH, NF), np.float32)
    for b in range(B):
        for c in range(C):
            pc._native.proper_coadd_accum32(n_ref[c].view(np.float32), d_ref[c], spec[b, c].view(np.float32),
                                            spec[b, C].view(np.float32), wn[b * C + c], wf[b * C + c])
    num = np.zeros((C, NT, PH, CB), np.complex64)
    den = np.zeros((C, NT, PH, CB), np.float32)
    t5 = tiles.reshape(B, C + 1, NT, PH, CB)
    for t in range(NT):
        nb = min(CB, NF - t * CB)
        blk = np.ascontiguousarray(t5[:, :, t, :, :nb])
        pc._native.proper_coadd_accum32_tile(num.view(np.float32), den, blk.view(np.float32), t,
                                             list(wn), list(wf))
    np.testing.assert_array_equal(num.transpose(0, 2, 1, 3).reshape(C, PH, -1)[..., :NF], n_ref)
    np.testing.assert_array_equal(den.transpose(0, 2, 1, 3).reshape(C, PH, -1)[..., :NF], d_ref)


@pytest.mark.skipif(not (_NATIVE and hasattr(pc._native, 'proper_coadd_accum32_tile')),
                    reason='astro_native lacks the tiled proper_coadd kernels')
def test_the_fast_combine_runs_with_the_installed_scipy():
    """scipy 1.18 moved the FFT binding the tiled combine needs; the import failed quietly and
    every stack took the slower path, while the test below skipped itself."""
    assert pc._pfft is not None
    assert pc._tiled_ok(np.zeros((1, 1, 1, 3), np.float32))


@pytest.mark.skipif(not _TILED, reason='astro_native lacks the tiled proper_coadd kernels')
@pytest.mark.parametrize('batch', [1, 2])
def test_tiled_combine_matches_the_per_frame_path(field, monkeypatch, tmp_path, batch):
    """The tiled combine (_combine_tiled) gives the per-frame path's output to float32 rounding
    (ducc0's last bit depends on the batch's shape; with pocketfft it was exact), the same bits
    from RAM and from a memmap, including a frame skipped for unusable noise."""
    A, _ = field
    ref = A.mean(0)
    real_sky_noise = pc._sky_noise

    def sky_noise(fr):                                     # frame 3's noise is unusable
        sky, sig = real_sky_noise(fr)
        if np.array_equal(fr, A[3]):
            sig = np.array([np.nan] * len(sig))
        return sky, sig
    monkeypatch.setattr(pc, '_sky_noise', sky_noise)
    monkeypatch.setattr(pc, '_BATCH', batch)
    real_ok = pc._tiled_ok

    def run(arr, tiled):
        monkeypatch.setattr(pc, '_tiled_ok', real_ok if tiled else (lambda a: False))
        st = {}
        return pc.proper_coadd(arr, ref, fwhm=5.0, verbose=False, stats=st), st
    want, st_want = run(A, False)
    assert st_want['frames'] == A.shape[0] - 1
    got, st_got = run(A, True)
    noise = 1.4826 * np.median(np.abs(want - np.median(want)))
    np.testing.assert_allclose(got, want, rtol=2e-6, atol=1e-4 * noise)
    assert st_got.keys() == st_want.keys()
    for key, value in st_want.items():
        np.testing.assert_equal(st_got[key], value, err_msg=key)
    mm = np.memmap(tmp_path / 'aligned.dat', np.float32, 'w+', shape=A.shape)
    mm[:] = A
    got_mm, _ = run(mm, True)
    np.testing.assert_array_equal(got_mm, got)
    del mm


@pytest.mark.parametrize('path', ['tiled', 'per frame', 'numpy'])
def test_fewer_lanes_at_once_give_the_same_bits(field, monkeypatch, capsys, path):
    """Short of memory, fewer of the combine's partial sums run at the same time. Which frames go
    into which sum does not change, so neither does any bit of the stack."""
    if path == 'tiled' and not _TILED:
        pytest.skip('astro_native lacks the tiled proper_coadd kernels')
    if path == 'per frame':
        monkeypatch.setattr(pc, '_tiled_ok', lambda a: False)
    if path == 'numpy':
        monkeypatch.setattr(pc, '_native', None)
    monkeypatch.setattr(pc.os, 'cpu_count', lambda: 12)             # six lanes on any machine
    A = field[0][:9]
    ref = A.mean(0)
    out, stats = {}, {}
    for n in (6, 3, 1):
        monkeypatch.setattr(pc, '_combine_threads', lambda lanes, lane_bytes, n=n: min(n, lanes))
        out[n] = pc.proper_coadd(A, ref, fwhm=5.0, stats=stats.setdefault(n, {}))
        said = 'instead of 6, memory is short' in capsys.readouterr().out
        assert said == (n < 6)
    for n in (3, 1):
        np.testing.assert_array_equal(out[n], out[6])
        np.testing.assert_equal(stats[n], stats[6])


@pytest.mark.parametrize('fit, threads', [(0, 1), (1, 1), (2, 2), (3, 3), (4, 3), (5, 3), (6, 6), (50, 6)])
def test_combine_threads_by_free_memory(monkeypatch, fit, threads):
    """Half the free memory holds ``fit`` lanes of six; four or five at once would take as long
    as three."""
    monkeypatch.setattr('src.frame_store.free_memory', lambda: fit * 2 * 1000 + 500)
    assert pc._combine_threads(6, 1000) == threads


def test_combine_threads_without_psutil(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'psutil', None)
    assert pc._combine_threads(6, 1e15) == 6


@pytest.mark.skipif(not _TILED, reason='astro_native lacks the tiled proper_coadd kernels')
def test_a_lane_needs_the_memory_it_is_counted_with(monkeypatch):
    """The number of lanes at once follows from an estimate of what one takes: hold it to what
    numpy really allocates, for a float16 stack (the largest: every frame is decoded)."""
    import tracemalloc

    from src.frame_store import HalfFloatStack
    H, W = 700, 900
    rng = np.random.default_rng(5)
    hs = HalfFloatStack(np.empty((2, H, W, 3), np.float16))
    for j in range(2):
        hs.write_frame(j, rng.normal(200, 6, (H, W, 3)).astype(np.float32))
    PH, PW = (pc.sfft.next_fast_len(n + 2 * pc._PAD, real=True) for n in (H, W))
    spec = PH * (PW // 2 + 1)
    counted = 3 * spec * 20 + H * W * 3 * 4
    meas = [(pc.moffat_params(3.0, 3.0, 0.0, 3.0), 1.0)] * 2
    ref_sig = np.zeros((3, H, W), np.float32)
    pc._combine_tiled(hs, [0], meas, ref_sig, PH, PW)           # one-time allocations
    tracemalloc.start()
    try:
        pc._combine_tiled(hs, [0, 1], meas, ref_sig, PH, PW)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert 0.9 * counted < peak < 1.15 * counted


# --- bright cores: the filter rings around them, so they keep the normal stack's profile ---

def _ref_with_core(size=200, sky=100.0, noise=5.0, peak=2000.0, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    star = peak * np.exp(-((yy - 100) ** 2 + (xx - 100) ** 2) / (2 * 3.0 ** 2))
    img = sky + star + rng.normal(0, noise, (size, size))
    return np.ascontiguousarray(np.repeat(img.astype(np.float32)[..., None], 3, -1))


def test_bright_core_weight_ramps_from_the_core_and_ignores_faint_stars():
    ref = _ref_with_core()
    w = pc.bright_core_weight(ref, fwhm=6.0)
    assert w is not None and w.shape == ref.shape[:2]
    assert w[100, 100] == 1.0
    assert w[100, 100 + 6] == 1.0                           # inside half the reach (13.5 px)
    reach = 6.0 * pc._RING_REACH_FWHM
    assert 0.0 < w[100, 100 + int(0.75 * reach) + 8] < 1.0  # on the ramp
    assert w[100, 100 + int(reach) + 12] == 0.0 and w[0, 0] == 0.0
    # a star well under the trigger leaves the proper coadd alone
    assert pc.bright_core_weight(_ref_with_core(peak=40.0), fwhm=6.0) is None


def test_reach_scales_with_the_psf_width():
    ref = _ref_with_core()
    narrow = (pc.bright_core_weight(ref, 3.0) > 0).sum()
    wide = (pc.bright_core_weight(ref, 9.0) > 0).sum()
    assert wide > 2 * narrow


def test_suppress_ringing_leaves_the_far_field_and_matches_the_scale():
    ref = _ref_with_core()
    # a proper coadd on a different flux scale and sky (3%, +20 ADU) with ripples near the core
    out = (20.0 + 1.03 * ref).astype(np.float32)
    yy, xx = np.mgrid[:200, :200]
    ripple = (60.0 * np.cos(0.9 * np.hypot(yy - 100, xx - 100)) * np.exp(-np.hypot(yy - 100, xx - 100) / 25.0))
    out = out + ripple[..., None].astype(np.float32)
    res, frac = pc.suppress_core_ringing(out, ref, 6.0)
    w = pc.bright_core_weight(ref, 6.0)
    assert 0.0 < frac < 1.0
    assert np.array_equal(res[w <= 0], out[w <= 0])        # untouched where the weight is 0
    core = (w == 1.0)
    # no step: the blended core sits on the proper coadd's scale (within the noise), and the
    # ripple is gone from it
    assert abs(float(np.mean(res[core] - 1.03 * ref[core] - 20.0))) < 15.0
    assert np.abs(res[core] - out[core]).max() > 20.0       # it is not the ripple-laden output


def test_proper_coadd_blends_around_a_very_bright_star(field):
    A, _ = field
    yy, xx = np.mgrid[:240, :300]
    star = (3.0e5 * np.exp(-((yy - 120) ** 2 + (xx - 150) ** 2) / (2 * 3.5 ** 2)) / (2 * np.pi * 3.5 ** 2))
    B = (A + star.astype(np.float32)[None, ..., None]).astype(np.float32)
    stats = {}
    out = pc.proper_coadd(B, B.mean(0), fwhm=5.0, verbose=False, stats=stats)
    assert out is not None and np.isfinite(out).all()
    assert stats['ring_blend_frac'] > 0.0
    # and the blend is what keeps the star's surroundings on the normal stack's profile
    w = pc.bright_core_weight(B.mean(0), 5.0)
    assert w[120, 150] == 1.0


def test_psf_stars_ranked_by_height_above_the_local_sky():
    """On a strong sky gradient the PSF stars are the brightest stars, not the faint ones on
    the brightest sky (the raw peak, sky included, ranked by sky level)."""
    rng = np.random.default_rng(3)
    H, W = 400, 600
    yy, xx = np.mgrid[:H, :W].astype(float)
    img = 40000.0 + 3000.0 * xx / W + rng.normal(0, 20.0, (H, W))
    p = pc.moffat_params(4.0, 4.0, 0.0, 3.0)
    bright, faint = [], []
    for k in range(8):                                  # bright stars on the low-sky (left) side
        y, x = 40 + 45 * k, 60 + (k % 2) * 60
        bright.append((y, x))
    for k in range(8):                                  # faint stars on the high-sky (right) side
        y, x = 40 + 45 * k, 480 + (k % 2) * 60
        faint.append((y, x))
    for (y, x), a in [(s, 1500.0) for s in bright] + [(s, 1000.0) for s in faint]:
        sl = (slice(y - 25, y + 26), slice(x - 25, x + 26))
        img[sl] += a * pc._moffat_grid(yy[sl] - y, xx[sl] - x, p)
    img[5:15, 300:310] = 120000.0                       # saturated cores set the top end
    stars = pc.select_psf_stars(img.astype(np.float32), 4.0)
    assert len(stars) >= 8
    top = stars[:8]
    assert all(min(np.hypot(y - by, x - bx) for by, bx in bright) < 2 for y, x in top)


def _star_field(sky, amps, top, seed=4):
    """Isolated stars of the given heights on ``sky``, and saturated cores at ``top``."""
    rng = np.random.default_rng(seed)
    H, W = 400, 600
    yy, xx = np.mgrid[:H, :W].astype(float)
    img = sky + rng.normal(0, 20.0, (H, W))
    p = pc.moffat_params(4.0, 4.0, 0.0, 3.0)
    pos = [(40 + 45 * (k % 8), 50 + 65 * (k // 8)) for k in range(len(amps))]
    for (y, x), a in zip(pos, amps):
        sl = (slice(y - 25, y + 26), slice(x - 25, x + 26))
        img[sl] += a * pc._moffat_grid(yy[sl] - y, xx[sl] - x, p)
    img[5:15, 560:570] = top
    return img.astype(np.float32), pos


@pytest.mark.parametrize('sky, top', [(11000.0, 24000.0), (12400.0, 18500.0), (37700.0, 75800.0)])
def test_psf_stars_found_on_a_bright_sky(sky, top):
    """Half of the top level is at or below these skies (Black Eye 2026-07-19, Whirlpool
    2026-09-15, comet Lemmon 2025-10-30): no star passed and the coadd was skipped."""
    span = top - sky
    amps = [0.15 * span] * 10 + [0.9 * span] * 6         # usable stars, and ones near clipping
    img, pos = _star_field(sky, amps, top)
    stars = pc.select_psf_stars(img, 4.0)
    assert len(stars) == 10
    assert all(min(np.hypot(y - py, x - px) for py, px in pos[:10]) < 2 for y, x in stars)
    p, _ = pc.fit_psf(img, stars)
    assert abs(pc.psf_fwhm(p) - 4.0) < 0.1


def test_psf_star_limit_on_a_bright_sky_ignores_one_wild_star():
    """The limit follows the third brightest star, so a single artefact does not raise it."""
    img, pos = _star_field(20000.0, [4000.0] * 10 + [12000.0] * 4 + [30000.0] * 3, 50000.0)
    clean = pc.select_psf_stars(img, 4.0)
    assert len(clean) == 10
    wild, _ = _star_field(20000.0, [4000.0] * 10 + [12000.0] * 4 + [30000.0] * 2 + [90000.0], 50000.0)
    assert np.allclose(pc.select_psf_stars(wild, 4.0), clean, atol=0.5)


def test_psf_star_limit_unchanged_on_a_dark_sky():
    """With the sky low against the top level the limit stays half of the top level."""
    img, pos = _star_field(1000.0, [8500.0] * 6 + [9500.0] * 6, 20000.0)
    stars = pc.select_psf_stars(img, 4.0)
    assert len(stars) == 6
    assert all(min(np.hypot(y - py, x - px) for py, px in pos[:6]) < 2 for y, x in stars)


def test_frame_fits_do_not_inherit_the_blended_reference_beta():
    """The reference stack blends seeings, so its wings are heavier than any frame's. Frame fits
    started at its beta ran the widest frame onto the beta floor and read its transparency 1.40
    instead of 1.05 (seed and field of tests/test_imagemm.py's fixture)."""
    rng = np.random.default_rng(11)
    H, W, N = 240, 300, 18
    gy, gx = np.mgrid[30:H - 20:36, 30:W - 20:36]
    ys = gy.ravel() + rng.uniform(-4, 4, gy.size)
    xs = gx.ravel() + rng.uniform(-4, 4, gx.size)
    fl = rng.lognormal(9, 0.8, gy.size)
    fwhms = np.linspace(2.5, 6.5, N)
    rng.shuffle(fwhms)
    Fs = rng.uniform(0.85, 1.1, N)
    yy, xx = np.mgrid[:H, :W].astype(float)
    frames = []
    for s, F in zip(fwhms, Fs):
        p = pc.moffat_params(s, s, 0.0, 3.0)
        norm = pc._moffat_grid(*np.mgrid[-60:61, -60:61].astype(float), p).sum()
        img = np.zeros((H, W))
        for y, x, f in zip(ys, xs, fl):
            sl = (slice(max(int(y) - 25, 0), int(y) + 26), slice(max(int(x) - 25, 0), int(x) + 26))
            img[sl] += f * pc._moffat_grid(yy[sl] - y, xx[sl] - x, p) / norm
        frames.append(F * img + 200 + rng.normal(0, 6.0, (H, W)))
    A = np.ascontiguousarray(np.stack(frames).astype(np.float32)[..., None].repeat(3, -1))
    stats = {}
    assert pc.proper_coadd(A, A.mean(0), fwhm=4.5, verbose=False, stats=stats) is not None
    meas = np.array([stats['frames_psf'][j][1] for j in range(N)])
    true = Fs / np.median(Fs)
    assert np.max(np.abs(meas / true - 1.0)) < 0.05, np.round(meas / true, 3)
    start = pc._frame_start(pc.moffat_params(4.0, 4.0, 0.0, 1.6))
    assert abs(pc._beta(start) - 3.0) < 1e-9 and abs(pc.psf_fwhm(start) - 4.0) < 1e-9
