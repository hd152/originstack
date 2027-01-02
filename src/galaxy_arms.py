"""Gentler learned sharpening on a galaxy's own light (``nn_deconv_object_blend``,
``nn_object_chroma_nr``; both set by ``--auto`` on galaxies).

The learned deconvolver (``--deconvolve nn``) is blended with the learned denoiser by one share,
``nn_deconv_blend`` (0.35 on galaxies), chosen for the stars: lowering it everywhere widens them
(Whirlpool sample, 2026-12-28: star FWHM 0.56 -> 0.76 of the linear stack at 0.15). Inside the
arms the deconvolver's share adds little detail but keeps a fine mottle, and the colour noise of a
short colour stack, which neither network was trained to take out, comes through as blue, green
and magenta speckle. Smoothing the colour before the networks (``nn_chroma_nr``) halved that
speckle but tripled the sky noise and pulled the star colours toward grey. So both changes here
work after the networks, and only on extended light away from stars:

``object_weight`` is 1 on a galaxy's arms and disc, 0 on empty sky and on stars (a flat-topped
disc around each detected star, feathered), and ramps in between. ``soften`` uses it to blend the
two networks' outputs with ``nn_deconv_object_blend`` there instead of ``nn_deconv_blend``, and to
put a star-masked colour smoothing (``denoising.reduce_chroma_noise``) on the same pixels.
Brightness is left to the networks; only its share between them changes. Sky and stars come out
exactly as before.
"""
from typing import Optional, Tuple

import numpy as np

from src.astro_math import clipped_median_std
from src.background import gaussian_filter_ds

# Width (px) of the blur that finds extended light: wide enough that a star's core is diluted to
# little above the sky, narrow enough to follow an arm.
EXTENDED_SIGMA = 6.0
# Light narrower than this many star FWHM is not extended (the grey opening's width).
OPEN_FWHM = 6.0
# The weight ramps from this many sigmas of the blurred sky's own noise to the second.
EXTENDED_Z = (3.0, 8.0)
# Radius of the flat-topped disc kept off around each star, in star FWHM, and its feather.
STAR_RADIUS_FWHM = 1.5
STAR_FEATHER_FWHM = 1.0
# Colour smoothing on the extended light (``reduce_chroma_noise``'s Gaussian width, px).
CHROMA_SIGMA = 4.0


def _star_discs(shape: Tuple[int, int], sources, fwhm: float) -> np.ndarray:
    """1 within ``STAR_RADIUS_FWHM`` x ``fwhm`` of every source, feathered to 0 over
    ``STAR_FEATHER_FWHM`` x ``fwhm``. A brightness-normalised Gaussian mask
    (``generate_star_mask``) barely covers faint stars; this covers each the same."""
    from scipy import ndimage
    h, w = shape
    pts = np.zeros(shape, dtype=bool)
    if sources is not None and len(sources) > 0:
        ys = np.round(np.asarray(sources['ycentroid'], dtype=np.float64)).astype(int)
        xs = np.round(np.asarray(sources['xcentroid'], dtype=np.float64)).astype(int)
        ok = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
        pts[ys[ok], xs[ok]] = True
    if not pts.any():
        return np.zeros(shape, dtype=np.float32)
    dist = ndimage.distance_transform_edt(~pts)
    r0 = STAR_RADIUS_FWHM * fwhm
    r1 = r0 + max(STAR_FEATHER_FWHM * fwhm, 1.0)
    return np.clip((r1 - dist) / (r1 - r0), 0.0, 1.0).astype(np.float32)


def _extended_light(lum: np.ndarray, fwhm: float) -> np.ndarray:
    """``lum`` with what is narrower than ``OPEN_FWHM`` star widths taken out (a grey opening, at
    half resolution) and blurred by ``EXTENDED_SIGMA``: a galaxy's disc and arms stay, stars and
    their inner halos go. The blur alone left a bright star's halo looking like extended light."""
    from scipy import ndimage
    h, w = lum.shape
    h2, w2 = h // 2 * 2, w // 2 * 2
    half = lum[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3))
    size = max(3, int(round(OPEN_FWHM * fwhm / 2.0)) * 2 + 1)
    opened = ndimage.grey_opening(half, size=(size, size))
    opened = gaussian_filter_ds(opened, sigma=EXTENDED_SIGMA / 2.0)
    full = ndimage.zoom(opened, (h / opened.shape[0], w / opened.shape[1]), order=1)
    return full[:h, :w].astype(np.float32)


def object_weight(lum: np.ndarray, sources, fwhm: float) -> Tuple[np.ndarray, np.ndarray]:
    """(weight, stars): ``weight`` is the share of each pixel that is extended light away from
    stars, in [0, 1]; ``stars`` the star discs (``_star_discs``). ``lum`` should be clean (the
    denoiser's output): the ramp is set by the noise of the blurred sky."""
    lum = np.asarray(lum, dtype=np.float32)
    fwhm = float(fwhm) if np.isfinite(fwhm) and fwhm > 0 else 4.0
    stars = _star_discs(lum.shape, sources, fwhm)
    smooth = _extended_light(lum, fwhm)
    step = max(1, int(np.sqrt(smooth.size / 2.0e5)))
    sky, sd = clipped_median_std(smooth[::step, ::step].ravel(), sigma=2.5, maxiters=5)
    sd = float(sd) if np.isfinite(sd) and sd > 0 else 0.0
    if sd <= 0:
        return np.zeros_like(lum), stars
    z = (smooth - float(sky)) / sd
    lo, hi = EXTENDED_Z
    ext = np.clip((z - lo) / (hi - lo), 0.0, 1.0)
    return (ext * (1.0 - stars)).astype(np.float32), stars


def soften(deconv: np.ndarray, den: np.ndarray, blend: float, object_blend: Optional[float],
           sources, fwhm: float, chroma: bool) -> Tuple[np.ndarray, Optional[dict]]:
    """The two networks' outputs blended by ``blend`` (the deconvolver's share), with
    ``object_blend`` in its place on extended light away from stars, and that light's colour
    smoothed when ``chroma``. Returns (image, info) with info = {'object_px': share of the
    frame weighted in, 'object_blend', 'chroma'}, or info None when no extended light was
    found (then the plain blend)."""
    b = np.float32(blend)
    plain = (b * deconv + (np.float32(1.0) - b) * den).astype(np.float32)
    if object_blend is None and not chroma:
        return plain, None
    from src.debayer import luminance
    w, stars = object_weight(luminance(den), sources, fwhm)
    share = float(w.mean())
    if share <= 0:
        return plain, None
    out = plain
    if object_blend is not None and float(object_blend) != float(blend):
        # plain + the change of share where w > 0: exactly the plain blend where w is 0
        out = (plain + ((np.float32(object_blend) - b) * w)[..., None] * (deconv - den)).astype(np.float32)
    if chroma:
        from src.denoising import reduce_chroma_noise
        smoothed = reduce_chroma_noise(out, sigma=CHROMA_SIGMA, star_mask=stars).astype(np.float32)
        out = (out + w[..., None] * (smoothed - out)).astype(np.float32)
    return out, {'object_px': share, 'object_blend': object_blend, 'chroma': bool(chroma)}

