"""Tests for src/local_normalize.py — per-frame additive background matching."""
from __future__ import annotations

import numpy as np
import pytest

from src.local_normalize import _HAS_SCIPY, _coarse_background, _upsample, local_normalize_stack

pytestmark = pytest.mark.skipif(not _HAS_SCIPY, reason="scipy not installed")


def _plane(H, W, gx, gy, c0):
    """Linear gradient plane."""
    yy, xx = np.mgrid[0:H, 0:W]
    return (c0 + gx * (xx / W) + gy * (yy / H)).astype(np.float32)


def test_coarse_background_rejects_stars():
    H, W = 120, 120
    frame = np.full((H, W, 1), 100.0, np.float32)
    # add bright stars — must NOT pull the low-percentile background up
    frame[30, 30, 0] = 5000
    frame[60, 90, 0] = 8000
    bg = _coarse_background(frame, grid=8, pct=30.0)
    assert np.allclose(bg, 100.0, atol=1.0)


def test_upsample_shape():
    g = np.random.default_rng(0).uniform(0, 1, (6, 6, 3)).astype(np.float32)
    up = _upsample(g, 100, 80)
    assert up.shape == (100, 80, 3)
    assert up.dtype == np.float32


@pytest.mark.parametrize("g,h,w", [(24, 2025, 3024), (6, 100, 80), (16, 120, 160),
                                   (3, 7, 5), (2, 1, 9), (1, 4, 4)])
def test_upsample_matches_scipy_zoom(g, h, w):
    """The matrix upsample is scipy.ndimage.zoom(order=1) (the implementation it
    replaced, ~16x slower) to float32 rounding. Compared with mode='nearest': the old
    call's default mode='constant' read a rounded-past-the-end sample as 0 on some
    sizes (16 -> 160 columns), leaving that edge column uncorrected."""
    from scipy.ndimage import zoom
    grid = np.random.default_rng(g).normal(0, 300, (g, g, 3)).astype(np.float32)
    ref = zoom(grid, (h / g, w / g, 1), order=1, mode='nearest')[:h, :w, :]
    up = _upsample(grid, h, w)
    assert up.shape == ref.shape == (h, w, 3)
    np.testing.assert_allclose(up, ref, rtol=0, atol=1e-6 * np.abs(grid).max() * 4)


def test_upsample_edges_are_the_grid_corners():
    grid = np.random.default_rng(5).normal(0, 300, (16, 16, 3)).astype(np.float32)
    up = _upsample(grid, 120, 160)
    for (y, x), (gy, gx) in {(0, 0): (0, 0), (0, -1): (0, -1), (-1, 0): (-1, 0),
                             (-1, -1): (-1, -1)}.items():
        np.testing.assert_allclose(up[y, x], grid[gy, gx], atol=1e-3)


def test_removes_per_frame_gradient_preserves_common_signal():
    N, H, W, C = 6, 120, 160, 3
    rng = np.random.default_rng(3)
    # Common signal: a fixed nebulosity bump present in EVERY frame.
    yy, xx = np.mgrid[0:H, 0:W]
    nebula = (400.0 * np.exp(-(((xx - 80) / 40) ** 2 + ((yy - 60) / 30) ** 2))).astype(np.float32)

    stack = np.empty((N, H, W, C), np.float32)
    for i in range(N):
        # Each frame: constant sky + a DIFFERENT gradient + common nebula + noise
        gx, gy = rng.uniform(-300, 300), rng.uniform(-300, 300)
        base = _plane(H, W, gx, gy, 100.0)
        for c in range(C):
            stack[i, :, :, c] = base + nebula + rng.standard_normal((H, W)) * 2.0

    # Sample a high-lever background point (far from the gradient origin) where
    # the per-frame gradient genuinely differs frame-to-frame.
    py, px = 100, 140
    spread_before = stack[:, py, px, 0].std()
    assert spread_before > 100.0  # the per-frame gradients really do differ here

    n = local_normalize_stack(stack, grid=16)
    assert n == N

    spread_after = stack[:, py, px, 0].std()
    # Per-frame background spread should collapse dramatically.
    assert spread_after < spread_before * 0.1

    # Common nebula signal must survive: the bump still stands well above sky.
    center = stack[:, 60, 80, 0].mean()
    corner = stack[:, 5, 5, 0].mean()
    assert center - corner > 250.0  # nebula (~400) largely preserved


def test_noop_single_frame():
    stack = np.random.default_rng(0).uniform(90, 110, (1, 40, 40, 3)).astype(np.float32)
    before = stack.copy()
    assert local_normalize_stack(stack) == 0
    assert np.allclose(stack, before)


def test_flat_frames_unchanged():
    # Identical flat frames -> deviations are ~0 -> no meaningful change.
    stack = np.full((4, 60, 60, 3), 100.0, np.float32)
    local_normalize_stack(stack, grid=12)
    assert np.allclose(stack, 100.0, atol=0.5)


# --- measured during alignment, applied while decoding (src/stacking.py) -------------

_KEYS = [(), (slice(10, 40), slice(5, 90)), (7,), (slice(None), slice(150, None)),
         (5, 7), (slice(10, 40), slice(5, 90), 1), (-1, -1, 2), (slice(None, None, 3),),
         (Ellipsis, 0)]


def _bg(n=3, h=120, w=160, seed=1):
    from src.local_normalize import SmoothBackground
    devs = np.random.default_rng(seed).normal(0, 300, (n, 24, 24, 3)).astype(np.float32)
    return SmoothBackground(devs, h, w)


def test_smooth_background_read_paths_are_bit_identical():
    """The proper coadd reads star stamps and whole frames of the same stack: a pixel's
    correction must be the same bits whichever region it is read in."""
    bg = _bg()
    full = bg.frame(1)
    assert full.shape == (120, 160, 3) and full.dtype == np.float32
    for key in _KEYS:
        np.testing.assert_array_equal(bg.region(1, key), full[key], err_msg=str(key))
    np.testing.assert_array_equal(bg.rows(1, 33, 77), full[33:77])


def test_half_stack_subtracts_the_background_on_every_read_path():
    from src.frame_store import FrameStore, HalfFloatStack
    rng = np.random.default_rng(2)
    frames = [(12000 + rng.normal(0, 500, (120, 160, 3))).astype(np.float32) for _ in range(3)]
    st = FrameStore('ram')
    raw, _ = st.create('test_ln_half_', 'float16', (3, 120, 160, 3))
    hs = HalfFloatStack(raw)
    try:
        for j, f in enumerate(frames):
            hs.write_frame(j, f.copy())
        plain = np.stack([hs[j] for j in range(3)])
        bg = _bg()
        hs.background = bg
        want = plain - np.stack([bg.frame(j) for j in range(3)])
        full = np.stack([hs[j] for j in range(3)])
        np.testing.assert_array_equal(full, want)
        np.testing.assert_array_equal(hs.read_band(7, 33), full[:, 7:33])
        np.testing.assert_array_equal(hs.read_band(7, 33, workers=1), full[:, 7:33])
        np.testing.assert_array_equal(hs[1:3], full[1:3])
        for key in _KEYS:
            np.testing.assert_array_equal(hs[(2,) + key], full[2][key], err_msg=str(key))
            np.testing.assert_array_equal(hs.lazy_frame(2)[key], full[2][key], err_msg=str(key))
        np.testing.assert_array_equal(np.asarray(hs.lazy_frame(0)), full[0])
        np.testing.assert_array_equal(np.asarray(hs.to_float32(st)), full)
    finally:
        st.cleanup()


def _session(n=12, h=96, w=128, seed=4):
    """Frames with a common nebula, a different sky gradient each, one cosmic ray."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    neb = 300.0 * np.exp(-(((xx - 64) / 30) ** 2 + ((yy - 48) / 20) ** 2))
    mem = np.empty((n, h, w, 3), np.float32)
    for i in range(n):
        sky = 1000.0 + rng.uniform(-200, 200) * xx / w + rng.uniform(-200, 200) * yy / h
        mem[i] = (sky + neb)[..., None] + rng.normal(0, 5.0, (h, w, 3))
    mem[3, 40, 40, :] = 30000.0
    return mem


def _run(argv, mem):
    from src import stacking as st
    from src.cli import parse_args
    from src.models import FrameInfo, ProcessingStats
    n, h, w, c = mem.shape
    args = parse_args(['-d', 'x', '-o', 'y.fits', '--stack-method', 'sigma_clip', '--no-auto',
                       '--no-proper-coadd'] + argv)
    final = [FrameInfo(path=f'f{i}.fits', type='light', header={},
                       metrics={'score': 1.0, 'noise': 1.0, 'fwhm': 3.0}) for i in range(n)]
    qmaps = [np.ones((4, 4), np.float32) for _ in range(n)]
    _, stacked, top, bottom, left, right = st.run_stacking_phase(
        final, list(range(n)), mem.copy(), [(0.0, 0.0)] * n, [None] * n, h, w, c, args,
        ProcessingStats(), quality_maps=qmaps)
    return np.asarray(stacked, np.float64)


def test_pipeline_float16_and_float32_paths_agree():
    """--local-normalize on the default float16 aligned stack (correction subtracted while
    decoding) gives the float32 stack's result (corrected in place) to float16 precision:
    typically a few thousandths of an ADU; rarely, float16 rounding flips a borderline
    sigma-clip decision (as on the float16 path without local normalization), far below
    the stack's noise (5 / sqrt(12) = 1.4 ADU here)."""
    mem = _session()
    half = _run(['--local-normalize'], mem)
    full = _run(['--local-normalize', '--aligned-stack', 'full'], mem)
    plain = _run(['--no-local-normalize'], mem)
    assert half.shape == full.shape
    d = np.abs(half - full)
    assert np.median(d) < 0.01
    assert np.percentile(d, 99) < 0.5
    assert np.median(np.abs(half - plain)) > 1.0       # the correction was applied


def test_pipeline_local_normalize_matches_the_measure_then_apply_reference(monkeypatch):
    """The grids the alignment workers measure give the correction the two-pass
    ``local_normalize_stack`` gives on the same aligned frames (float32 path). The reference
    run combines the pre-normalized frames as they are (no sky match on top)."""
    from src.models import Config
    monkeypatch.setattr(Config, 'STACK_SKY_MATCH', False)
    mem = _session(seed=6)
    via_pipeline = _run(['--local-normalize', '--aligned-stack', 'full'], mem)
    b = 2                                   # the aligned crop: a 2 px Lanczos border
    assert via_pipeline.shape[:2] == (mem.shape[1] - 2 * b, mem.shape[2] - 2 * b)
    ref = mem.copy()
    inner = np.ascontiguousarray(ref[:, b:-b, b:-b])
    local_normalize_stack(inner)
    ref[:, b:-b, b:-b] = inner
    via_reference = _run(['--no-local-normalize', '--aligned-stack', 'full'], ref)
    np.testing.assert_allclose(via_pipeline, via_reference, rtol=0, atol=1e-3)


def test_worth_it_only_when_the_shapes_differ():
    from src.local_normalize import constant_part, worth_it
    n, g, c = 10, 8, 3
    yy = np.linspace(-1, 1, g)[:, None, None]
    levels = np.arange(n, dtype=np.float32)[:, None, None, None] * 50.0   # sky level drifts
    flat = np.broadcast_to(levels, (n, g, g, c)).astype(np.float32)
    use, why = worth_it(flat, [100.0] * n)
    assert use is False and '0.00 sky sigma' in why                      # a level change only
    tilt = flat + (np.arange(n)[:, None, None, None] - n / 2) * 10.0 * yy[None]   # a moving gradient
    use, why = worth_it(tilt.astype(np.float32), [100.0] * n)
    assert use is True, why
    assert worth_it(tilt.astype(np.float32), [])[0] is True              # no noise measured
    k = constant_part(tilt.astype(np.float32))
    assert k.shape == (n, 1, 1, c)
    np.testing.assert_allclose(k[:, 0, 0, 0], tilt.mean(axis=(1, 2))[:, 0], rtol=1e-5)
