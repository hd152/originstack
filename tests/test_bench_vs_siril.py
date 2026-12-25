"""tools/bench_vs_siril.py: the noise figure and the like-for-like settings of the Siril comparison."""
import os
import sys

import numpy as np
import pytest

from tests._helpers import star_field

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

H, W = 640, 860
SKY = 1000.0
CLIP = 30000.0                          # where a star core saturates
GAIN = (0.7, 1.3, 0.9)                  # the other tool's flux scale, per channel
OURS, THEIRS = 1.3, 1.7                 # star widths (Gaussian sigma)
NOISE_OURS, NOISE_THEIRS = 5.0, 4.0


@pytest.fixture(scope="module")
def pair():
    """(ours, theirs): one sky in two stacks. Ours has narrower stars and more noise; theirs has its
    own flux scale. The bright stars are clipped, as in every real stack."""
    rng = np.random.default_rng(4)
    n = 220
    amps = np.exp(rng.uniform(np.log(150), np.log(6000), n))
    amps[:14] = 120000.0
    stars = list(zip(rng.uniform(25, H - 25, n), rng.uniform(25, W - 25, n), amps))
    wide = [(y, x, a * (OURS / THEIRS) ** 2) for y, x, a in stars]      # same flux, wider star
    ours = np.stack([np.minimum(star_field((H, W), stars, OURS, bg=SKY, dtype=np.float64), CLIP)
                     + rng.normal(0, NOISE_OURS, (H, W)) for _ in range(3)])
    theirs = np.stack([g * (np.minimum(star_field((H, W), wide, THEIRS, bg=SKY, dtype=np.float64), CLIP)
                            + rng.normal(0, NOISE_THEIRS, (H, W))) for g in GAIN])
    return ours, theirs


def _unmatched(ours, theirs):
    import bench_vs_siril as b
    on = b.on_grid_of(theirs, ours)
    return np.array(b.noise_ratios(on, theirs, b.star_gains(on, theirs), blur_sigmas=(0.0,))[0.0][1])


def test_noise_ratio_is_the_true_one(pair):
    # resampling onto the other grid takes a little noise off, hence the tolerance
    np.testing.assert_allclose(_unmatched(*pair), NOISE_OURS / NOISE_THEIRS, rtol=0.05)


def test_colour_calibration_does_not_change_the_noise_ratio(pair):
    """Scaling a channel scales its noise and its stars alike. The colour step keeps clipped star
    cores neutral instead of scaling them, and a gain fitted on the brightest pixels followed those:
    on real sessions it made OriginStack look up to 31% quieter than it was."""
    from src.color_calibrate import apply_scales_inplace
    ours, theirs = pair
    calibrated = np.moveaxis(ours, 0, -1).astype(np.float32).copy()
    apply_scales_inplace(calibrated, (0.7, 1.0, 1.1))
    core = calibrated[ours.min(0) > 0.99 * CLIP]
    assert len(core) and np.ptp(core, axis=1).max() < 0.05 * core.max()     # the cores were kept neutral
    np.testing.assert_allclose(_unmatched(np.moveaxis(calibrated, -1, 0).astype(np.float64), theirs),
                               _unmatched(ours, theirs), rtol=0.02)


def test_same_work_leaves_out_what_siril_does_not_do():
    from bench_vs_siril import SAME_WORK

    from src.cli import parse_args
    args = parse_args(["-d", "lights", "-o", "out.fits", *SAME_WORK])
    assert args.linear_only
    assert not (args.full_field or args.color_calibrate or args.origin_compare)
