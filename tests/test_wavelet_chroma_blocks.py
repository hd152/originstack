"""The directional wavelet denoiser must not rebuild a small coloured source's colour as 16 px
blocks (bior1.3 synthesises with a box filter; blue squares around nn-starless leftovers)."""
import numpy as np
import pytest

from src import denoising, wavelet


def _blue_blob_scene(seed=3):
    rng = np.random.default_rng(seed)
    img = rng.normal(0.0, 1.0, (256, 256, 3)).astype(np.float32)
    yy, xx = np.mgrid[:256, :256]
    blob = 200.0 * np.exp(-((yy - 101.3) ** 2 + (xx - 99.6) ** 2) / (2 * 1.5 ** 2))
    img[:, :, 2] += blob.astype(np.float32)
    img[:, :, 1] += 0.4 * blob.astype(np.float32)
    return img


def _max_chroma_step(out):
    """Largest step in Cb between neighbouring pixels 16-40 px from the blob (block edges)."""
    cb = -0.16875 * out[:, :, 0] - 0.33126 * out[:, :, 1] + 0.5 * out[:, :, 2]
    yy, xx = np.mgrid[:256, :256]
    r = np.hypot(yy - 101.3, xx - 99.6)
    ring = (r > 16) & (r < 40)
    dx = np.abs(np.diff(cb, axis=1))[ring[:, 1:] & ring[:, :-1]]
    dy = np.abs(np.diff(cb, axis=0))[ring[1:, :] & ring[:-1, :]]
    return float(max(dx.max(), dy.max()))


def test_no_chroma_blocks_around_a_small_coloured_source(monkeypatch):
    spun = _max_chroma_step(denoising.directional_wavelet_denoise(_blue_blob_scene()))
    monkeypatch.setattr(denoising, '_CHROMA_SPINS', 1)
    single = _max_chroma_step(denoising.directional_wavelet_denoise(_blue_blob_scene()))
    assert spun < 0.6 * single      # 0.24 vs 0.44 (block edges 16-40 px out)


def test_chroma_shifts_cover_distinct_offsets():
    shifts = denoising._CHROMA_SHIFTS[:denoising._CHROMA_SPINS]
    for axis in (0, 1):
        offs = [s[axis] % 16 for s in shifts]
        assert len(set(offs)) == len(offs)
        assert any(o % 2 for o in offs)     # not all on the 2/4 px grid of the fine bands


@pytest.mark.parametrize('t', [0.0, 0.7, 2.5, np.inf])
def test_soft_threshold_matches_its_definition(t):
    x = np.random.default_rng(0).normal(0, 2, 5000)
    ref = np.sign(x) * np.maximum(np.abs(x) - t, 0.0)
    np.testing.assert_array_equal(wavelet.soft_threshold(x, t), ref)
    tt = np.random.default_rng(1).random(5000) * 2
    np.testing.assert_array_equal(wavelet.soft_threshold(x, tt),
                                  np.sign(x) * np.maximum(np.abs(x) - tt, 0.0))
