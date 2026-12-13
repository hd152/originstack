"""Per-frame sky matching before the combine (stacking.run_stacking_phase, Config.STACK_SKY_MATCH).

A twilight session's frames differ in sky by many times their noise: most near the night's
level, a few early ones far above. The clip's robust spread comes from the many, so the
bright-sky frames sit at the rejection threshold and are kept or dropped pixel by pixel by
their noise, which roughened the stack (Omega 2025-11-06: 3x the noise). Matching each
frame's sky first removes that."""
import numpy as np
import pytest

from src.models import Config


def _session(offsets, n=16, h=96, w=128, seed=11, noise=5.0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    neb = 300.0 * np.exp(-(((xx - 64) / 30) ** 2 + ((yy - 48) / 20) ** 2))
    mem = np.empty((n, h, w, 3), np.float32)
    for i in range(n):
        mem[i] = (1000.0 + neb)[..., None] + offsets[i] + rng.normal(0, noise, (h, w, 3))
    return mem


def _run(argv, mem):
    from src import stacking as st
    from src.cli import parse_args
    from src.models import FrameInfo, ProcessingStats
    n, h, w, c = mem.shape
    # the sky match alone: local normalization (on by default) would level the skies too
    args = parse_args(['-d', 'x', '-o', 'y.fits', '--stack-method', 'sigma_clip', '--no-auto',
                       '--no-proper-coadd', '--no-local-normalize'] + argv)
    final = [FrameInfo(path=f'f{i}.fits', type='light', header={},
                       metrics={'score': 1.0, 'noise': 1.0, 'fwhm': 3.0}) for i in range(n)]
    qmaps = [np.ones((4, 4), np.float32) for _ in range(n)]
    _, stacked, *_ = st.run_stacking_phase(
        final, list(range(n)), mem.copy(), [(0.0, 0.0)] * n, [None] * n, h, w, c, args,
        ProcessingStats(), quality_maps=qmaps)
    return np.asarray(stacked, np.float64)


def _pixel_noise(img):
    d = img[:, 2:] - img[:, :-2]
    return 1.4826 * np.median(np.abs(d - np.median(d, axis=(0, 1))), axis=(0, 1)) / np.sqrt(2)


# a twilight sky decaying towards the night's level, a different colour in each channel: most
# frames near the final sky, the first few up to 60x the frame noise above it. (An evenly
# spread ramp does no harm unmatched: it widens the clip until nothing is rejected.)
_OFFSETS = 300.0 * np.exp(-np.arange(16) / 6.0)[:, None] * np.array([1.0, 0.8, 0.6])[None]


@pytest.mark.parametrize('store', [[], ['--aligned-stack', 'full']])
def test_frames_at_different_skies_stack_like_frames_at_one(store):
    flat = _run(store, _session(np.zeros((16, 3))))
    twilight = _run(store, _session(_OFFSETS))
    # the same noise as a session at one sky, and the same picture up to a constant: the
    # session's mean sky offset
    np.testing.assert_allclose(_pixel_noise(twilight), _pixel_noise(flat), rtol=0.05)
    diff = twilight - flat
    np.testing.assert_allclose(np.median(diff, axis=(0, 1)), _OFFSETS.mean(0), atol=0.5)
    assert np.percentile(np.abs(diff - np.median(diff, axis=(0, 1))), 99) < 1.0


def test_without_matching_the_twilight_stack_is_rougher(monkeypatch):
    """What the matching fixes: the same frames without it are much noisier."""
    flat = _run([], _session(np.zeros((16, 3))))
    monkeypatch.setattr(Config, 'STACK_SKY_MATCH', False)
    rough = _run([], _session(_OFFSETS))
    assert (_pixel_noise(rough) > 1.5 * _pixel_noise(flat)).all()     # 1.9-2.6x
