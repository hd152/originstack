"""--outlier-masks: contiguous outlier regions are replaced by the per-pixel median."""
import numpy as np

from src import outlier_masks as om
from src.frame_store import HalfFloatStack
from src.local_normalize import SmoothBackground


def _stack(n=12, h=64, w=80, c=3, seed=0):
    rng = np.random.default_rng(seed)
    return (1000.0 + rng.normal(0, 10, (n, h, w, c))).astype(np.float32)


def _trail(frame, row=30, peak=400.0, sigma_px=1.5):
    """A horizontal trail with Gaussian wings across the whole frame."""
    h = frame.shape[0]
    prof = peak * np.exp(-0.5 * ((np.arange(h) - row) / sigma_px) ** 2)
    frame += prof[:, None, None].astype(np.float32)


def test_trail_and_wings_masked_in_float32_stack():
    st = _stack()
    clean = st.copy()
    _trail(st[3])
    stats = om.apply_outlier_masks(st, k=4.0, max_fraction=0.5)   # a small test frame
    assert stats['frames_masked'] == 1
    # the centre and the wings (rows 27-33 are >= ~35 ADU, >3 sigma above the sky) are gone
    resid = st[3, 26:35] - clean[3, 26:35]
    assert np.abs(resid).max() < 60.0
    # the other frames are untouched
    others = [j for j in range(len(st)) if j != 3]
    assert np.array_equal(st[others], clean[others])


def test_isolated_noise_pixels_are_not_masked():
    st = _stack(seed=1)
    clean = st.copy()
    st[5, 10, 10, :] += 500.0           # a single hot pixel: left to the rejection combine
    stats = om.apply_outlier_masks(st, k=4.0)
    assert stats['pixels'] == 0
    assert st[5, 10, 10, 0] > clean[5, 10, 10, 0] + 400


def test_frame_mask_fills_holes():
    ref = np.zeros((40, 40, 1), np.float32)
    sig = np.ones((40, 40, 1), np.float32)
    f = np.zeros((40, 40, 1), np.float32)
    f[10:20, 10:20] = 10.0
    f[14:16, 14:16] = 0.0                # a hole inside a bright blob
    m = om.frame_mask(f, ref, sig, 4.0)
    assert m[14, 14] and m[15, 15]
    assert m[9, 15] and not m[5, 5]       # grown by one pixel, nothing far away


def test_large_mask_frame_left_alone():
    st = _stack(seed=2)
    st[4, :40] += 300.0                  # most of a frame: cloud, not an artefact
    before = st[4].copy()
    stats = om.apply_outlier_masks(st, k=4.0, max_fraction=0.05)
    assert stats['frames_skipped'] == 1
    assert np.array_equal(st[4], before)


def test_half_float_stack_with_background():
    st = _stack(seed=3)
    _trail(st[6], row=20)
    raw = np.zeros(st.shape, np.float16)
    hs = HalfFloatStack(raw)
    rng = np.random.default_rng(4)
    devs = rng.normal(0, 5, (st.shape[0], 4, 4, 3)).astype(np.float32)
    bg = SmoothBackground(devs, st.shape[1], st.shape[2])
    for j in range(st.shape[0]):
        hs.write_frame(j, (st[j] + bg.rows(j, 0, st.shape[1])).astype(np.float32))
    hs.background = bg
    others_before = [hs[j].copy() for j in range(st.shape[0]) if j != 6]
    stats = om.apply_outlier_masks(hs, k=4.0, max_fraction=0.5)
    assert stats['frames_masked'] == 1
    after = hs[6]
    assert np.abs(after[17:24] - 1000.0).max() < 60.0
    others_after = [hs[j] for j in range(st.shape[0]) if j != 6]
    for a, b in zip(others_before, others_after):
        assert np.array_equal(a, b)


def test_run_if_enabled_respects_flag_and_frame_count():
    class A:
        outlier_masks = False
    st = _stack(n=6)
    assert om.run_if_enabled(A(), st, 6) is None
    A.outlier_masks = True
    assert om.run_if_enabled(A(), st[:4], 4) is None
    assert om.run_if_enabled(A(), st, 6) is not None
