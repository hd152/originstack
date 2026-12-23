"""Damping the sky blotches the learned networks leave (src/sky_mottle.py)."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from src.debayer import luminance
from src.sky_mottle import CHROMA_GROWTH, KEEP_MIN, LUM_GROWTH, scale_gains, smooth_sky

SHAPE = (512, 640)


def _band(p, lo=4.0, hi=16.0):
    return gaussian_filter(p, lo) - gaussian_filter(p, hi)


def _network_like(before):
    """Pixel noise gone, the wider noise halved: what the networks do to empty sky."""
    return np.stack([0.5 * gaussian_filter(before[..., c], 2.0) for c in range(3)], -1).astype(np.float32)


@pytest.fixture(scope='module')
def noise():
    return np.random.default_rng(3).normal(0.0, 100.0, SHAPE + (3,)).astype(np.float32)


def test_blotches_of_pure_noise_are_flattened_in_brightness_and_colour(noise):
    after = _network_like(noise)
    out, gains = smooth_sky(noise, after)
    assert out.dtype == np.float32
    assert max(gains['luminance'][:4]) < 0.3
    assert np.std(_band(luminance(out))) < 0.45 * np.std(_band(luminance(after)))
    assert np.std(_band(out[..., 0] - out[..., 1])) < 0.45 * np.std(_band(after[..., 0] - after[..., 1]))


def test_texture_the_stack_really_holds_is_kept(noise):
    rng = np.random.default_rng(4)
    light = _band(rng.normal(0.0, 1.0, SHAPE), 6.0, 14.0)
    light = (light / light.std() * 12.0).astype(np.float32)[..., None]     # well above the noise at that scale
    after = _network_like(noise) + light
    out, gains = smooth_sky(noise + light, after)
    assert max(gains['luminance'][2:4]) > 0.7
    kept = np.vdot(_band(luminance(out)), light[..., 0]) / np.vdot(_band(luminance(after)), light[..., 0])
    assert kept > 0.6                       # pure noise keeps under 0.45 (above)


def test_stars_and_a_faint_disc_keep_their_light(noise):
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    add = 5000.0 * np.exp(-((yy - 150) ** 2 + (xx - 150) ** 2) / (2 * 1.5 ** 2))      # a star
    add = add + 60.0 * np.exp(-((yy - 330) ** 2 + (xx - 430) ** 2) / (2 * 20.0 ** 2))  # 0.6 pixel sigma
    add = add.astype(np.float32)[..., None]
    base = _network_like(noise)
    empty, _ = smooth_sky(noise, base)
    out, _ = smooth_sky(noise + add, base + add)
    for (y, x), r, least in (((150, 150), 6, 0.99), ((330, 430), 40, 0.9)):
        w = np.s_[y - r:y + r + 1, x - r:x + r + 1]
        assert (out[w] - empty[w]).sum() > least * 3 * add[w].sum()
    assert np.allclose(out[150, 150], (base + add)[150, 150])


def test_wide_structure_is_not_touched(noise):
    ramp = np.linspace(0, 400, SHAPE[1], dtype=np.float32)[None, :, None]
    after = _network_like(noise) + ramp
    out, _ = smooth_sky(noise + ramp, after)
    a, b = (gaussian_filter(luminance(v), 40.0) for v in (after, out))
    assert np.abs(a - b)[60:-60, 60:-60].max() < 2.0


def test_mono_stays_grey(noise):
    mono = np.repeat(noise[..., :1], 3, axis=2)
    out, _ = smooth_sky(mono, _network_like(mono))
    assert np.abs(out - out.mean(axis=2, keepdims=True)).max() < 1e-2


def test_missing_pixels_stay_missing_and_do_not_spread(noise):
    before, after = noise.copy(), _network_like(noise)
    before[:40] = np.nan
    after[:40] = np.nan
    out, gains = smooth_sky(before, after)
    assert gains is not None
    assert np.isnan(out[:40]).all() and np.isfinite(out[40:]).all()


def test_too_little_to_measure_returns_the_image_itself(noise):
    small = noise[:100, :100]
    out, gains = smooth_sky(small, small)
    assert out is small and gains is None
    gone = np.full_like(noise, np.nan)
    assert smooth_sky(gone, gone)[1] is None


def test_gain_is_the_share_of_light_in_each_band():
    white = [300.0, 100.0, 50.0, 25.0, 12.5]
    after = [5.0, 20.0, 20.0, 15.0, 10.0]
    assert scale_gains(white, after, LUM_GROWTH) == [KEEP_MIN] * 5
    demosaic = [100.0 * g / 2.0 ** (i - 1) for i, g in enumerate(CHROMA_GROWTH)]
    assert scale_gains(demosaic, after, CHROMA_GROWTH) == [KEEP_MIN] * 5
    rich = list(white)
    rich[4] = 40.0                          # far more than noise can hold at 16-32 px
    gains = scale_gains(rich, after[:4] + [40.0], LUM_GROWTH)
    assert gains[:4] == [KEEP_MIN] * 4 and gains[4] == pytest.approx(1 - (13.125 / 40) ** 2)
    assert scale_gains([0.0] * 5, [0.0] * 5, LUM_GROWTH) == [1.0] * 5


def _phase4_smooths(monkeypatch, argv, **extra):
    import src.nn_denoise as ndm
    import src.postprocess as pp
    import src.sky_mottle as sm
    from src.cli import parse_args
    from src.models import ProcessingStats
    calls = []
    monkeypatch.setattr(ndm, 'nn_denoise', lambda img, **k: img * 1.0)
    monkeypatch.setattr(ndm, 'model_available', lambda path=None: True)
    monkeypatch.setattr(pp, '_write_nn_uncertainty', lambda *a, **k: None)
    monkeypatch.setattr(sm, 'smooth_sky', lambda before, after: (calls.append(1), (after, None))[1])
    img = (500 + np.random.default_rng(3).normal(0, 5, (64, 80, 3))).astype(np.float32)
    args = parse_args(['-d', '.', '--skip-step', 'background'] + argv)
    args._diagnostic_dir = None
    for k, v in extra.items():
        setattr(args, k, v)
    pp.postprocess_stack(img, args, [], ProcessingStats())
    return len(calls)


def test_phase4_smooths_after_either_network_only(monkeypatch):
    assert _phase4_smooths(monkeypatch, ['--deconvolve', 'nn']) == 1
    assert _phase4_smooths(monkeypatch, ['--denoiser', 'nn']) == 1
    assert _phase4_smooths(monkeypatch, ['--denoiser', 'nn'], nn_sky_smooth=False) == 0
    assert _phase4_smooths(monkeypatch, []) == 0
    # its map is calibrated on the network's own output
    assert _phase4_smooths(monkeypatch, ['--deconvolve', 'nn'], nn_uncertainty=True) == 0
