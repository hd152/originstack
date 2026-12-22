"""Calibrated per-pixel uncertainty of the learned deconvolution (``--nn-uncertainty``).

A conformal interval in the sense of Angelopoulos et al. (ICML 2022, "Image-to-image regression with
distribution-free uncertainty quantification"): for the ``--deconvolve nn`` output, the half-width map

    h = lam * sigma * sqrt(1 + b * G(((out - inp) / sigma)^2) + (a * max(G(out / sigma), 0))^2)

on the fine-scale luminance (``x - Gaussian_16px(x)``; the larger scales come from the stack
unchanged), with ``sigma`` the stack's fine-scale sky noise and ``G`` a 3 px Gaussian. ``a``, ``b``
and ``lam`` were fitted on survey truth (``tools/eval_uncertainty.py``: SDSS / Legacy Surveys cut to
the same resolution, on crops of Origin stacks never used to fit them) so that for at least 90% of
images like the calibration set, at least 90% of the pixels satisfy
``|true - output| <= h``. Saturated star cores were left out of the calibration and are NaN here.

The guarantee holds for stacks like the calibration set: Origin (IMX178) stacks with the default
Phase 4 call at the calibrated blends. It is not a promise for other cameras or settings, which
the log line and the FITS header say.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage as ndi

from src.utils import write_fits

logger = logging.getLogger("originstack")

ALPHA = 0.1          # share of a picture's pixels allowed outside the interval
BETA = 0.1           # share of pictures allowed to miss that
KEEP_SIGMA = 16.0    # px: scales above this are the stack's own, not the network's
SMOOTH = 3.0         # px: the scale map's local averaging
SATURATED_FRAC = 0.95  # input luminance above this share of the maximum: not calibrated (NaN)
SATURATED_GROW = 3     # px grown around those pixels

# Calibrated per --nn-deconv-blend: blend -> (lam, a, b). Other blends use the nearest
# calibrated one's weights and a lambda interpolated linearly between the two (marked in the header).
#
# Calibration 2026-12-04 (tools/eval_uncertainty.py on the research branch): weights chosen on 89
# crops of 15 targets, lambda on 93 crops of 12 targets (the learned deconvolver's own training
# sessions; truth SDSS DR9 / Legacy Surveys DR10, never used to train it), tested on 43 crops of five
# held-out targets (Sunflower, Sculptor, Sombrero, Antennae, Cetus A):
#   blend 0.75: 93% of test images reach 90% pixel coverage; mean half-width 1.02 sky sigma
#               (a constant width needs 1.13); worst crop 0.876 (Sculptor).
#   blend 0.35: 95%; 1.10 sky sigma (constant 1.14); worst crop 0.880 (Sculptor).
# Re-checked 2026-12-05 with the v4.1 weights (fine-tuned on the 2026-12 survey crops, i.e. on the
# sessions above that set the weights and lambda, so those could not be reused): on the same 43
# held-out crops this calibration gives 95% at both blends (worst 0.875 / 0.880), so it is kept.
# Recalibrate on sessions the next weights never trained on.
CALIBRATION = {
    0.35: (1.0905, 0.3, 0.0),
    0.75: (0.5073, 0.0, 3.0),
}
CALIBRATION_SET = "Origin178 stacks, SDSS DR9 / Legacy DR10 truth, 2026-12-04"


def _luma(img: np.ndarray) -> np.ndarray:
    from src.debayer import luminance
    return luminance(img).astype(np.float64) if img.ndim == 3 else img.astype(np.float64)


def _fine(x: np.ndarray) -> np.ndarray:
    return x - ndi.gaussian_filter(x, KEEP_SIGMA)


def fine_sky_sigma(lum: np.ndarray) -> float:
    """Fine-scale noise sigma (MAD) over the faintest 40% of the smoothed luminance: the same
    estimate the calibration used."""
    sm = ndi.gaussian_filter(lum, 3.0)
    f = _fine(lum)[sm <= np.quantile(sm, 0.4)]
    return float(1.4826 * np.median(np.abs(f - np.median(f))))


def calibration_for(blend: float) -> Tuple[list, bool]:
    """``([(lam, a, b), ...], exact)``: the blend's own calibration, or, for a blend that was not
    calibrated, every calibrated one (the map is then their pointwise maximum: wider, with no
    guarantee of its own)."""
    keys = sorted(k for k, v in CALIBRATION.items() if v[0] is not None)
    if not keys:
        raise RuntimeError("nn_uncertainty: no calibration")
    for k in keys:
        if abs(blend - k) < 1e-6:
            return [CALIBRATION[k]], True
    return [CALIBRATION[k] for k in keys], False


def half_width_map(before: np.ndarray, after: np.ndarray, blend: float,
                   sigma: Optional[float] = None) -> Tuple[np.ndarray, dict]:
    """The calibrated half-width (H, W) of ``after``'s fine-scale luminance, in its units.

    ``before`` / ``after``: the image going into and coming out of the ``--deconvolve nn`` step
    ((H, W, 3) or (H, W), the same units). Returns ``(map, info)``; the map is float32 and NaN on
    saturated cores."""
    cals, exact = calibration_for(blend)
    li, lo = _luma(before), _luma(after)
    sig = float(sigma) if sigma is not None else fine_sky_sigma(li)
    if not np.isfinite(sig) or sig <= 0:
        raise ValueError("nn_uncertainty: the input has no measurable sky noise")
    zi, zo = _fine(li) / sig, _fine(lo) / sig
    g = lambda x: ndi.gaussian_filter(x, SMOOTH)  # noqa: E731
    change, signal = g((zo - zi) ** 2), np.maximum(g(zo), 0.0)
    del zi, zo
    h = None
    for lam, a, b in cals:
        hk = lam * sig * np.sqrt(1.0 + b * change + (a * signal) ** 2)
        h = hk if h is None else np.maximum(h, hk)
    h = h.astype(np.float32)
    lam, a, b = cals[0] if exact else (max(c[0] for c in cals), float("nan"), float("nan"))
    sat = li >= SATURATED_FRAC * float(np.nanmax(li))
    if sat.any():
        sat = ndi.binary_dilation(sat, iterations=SATURATED_GROW)
        h[sat] = np.nan
    info = {"lambda": float(lam), "a": float(a), "b": float(b), "sigma": sig, "exact": exact,
            "blend": float(blend), "median": float(np.nanmedian(h)),
            "median_sigma": float(np.nanmedian(h) / sig), "saturated_frac": float(np.mean(sat))}
    return h, info


def save_map(h: np.ndarray, info: dict, path: str, camera: Optional[str] = None) -> None:
    from src import fits_file as fits
    hdu = fits.PrimaryHDU(data=h.astype(np.float32))
    hd = hdu.header
    hd["CREATOR"] = "originstack.py --nn-uncertainty"
    hd["BUNIT"] = ("same as image", "half-width of the fine-scale luminance")
    hd["NNUALPHA"] = (ALPHA, "share of pixels allowed outside")
    hd["NNUBETA"] = (BETA, "share of images allowed to miss 1-ALPHA")
    hd["NNULAMB"] = (info["lambda"], "conformal lambda (largest, if not exact)")
    if info["exact"]:
        hd["NNUA"] = (info["a"], "signal weight")
        hd["NNUB"] = (info["b"], "change-from-stack weight")
    hd["NNUSIG"] = (info["sigma"], "fine-scale sky sigma of the input")
    hd["NNUBLEND"] = (info["blend"], "--nn-deconv-blend")
    hd["NNUEXACT"] = (info["exact"], "blend calibrated (F: widest calibrated map)")
    hd["NNUKEEP"] = (KEEP_SIGMA, "px: scales above are the stack's own")
    hd["NNUCAL"] = CALIBRATION_SET[:68]
    if camera:
        hd["CAMERA"] = camera
    hd["COMMENT"] = ("|true - output| <= value on >= 1-NNUALPHA of the pixels, for >= 1-NNUBETA of "
                     "images like the calibration set; fine scales (< NNUKEEP px) of the luminance "
                     "after --deconvolve nn. NaN: saturated cores, not calibrated.")
    write_fits(hdu, path)
