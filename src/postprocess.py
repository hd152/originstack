"""Post-processing pipeline: hot pixel removal, background extraction, denoising, deconvolution."""
from __future__ import annotations

import argparse
import logging
import os
import time
from functools import partial
from typing import List, Optional

import numpy as np
from scipy import ndimage

from src.astro_math import clipped_median_std
from src.background import (
    _border_pixels,
    _dbe_prepare_emission_mask,
    _estimate_sky_sigma,
    _gaussian_blur,
    apply_background_extraction,
    dynamic_background_extraction,
    gaussian_filter_ds,
    plane_background_extraction,
    remove_edge_bands,
    remove_sky_residual,
    sky_floor_normalize,
    wavelet_background_extraction,
    wing_aware_star_mask,
)
from src.debayer import luminance
from src.denoising import (
    acdnr_denoise,
    anisotropic_diffusion,
    bilateral_denoise,
    directional_wavelet_denoise,
    larson_sekanina,
    multiscale_local_contrast,
    noise_flatten,
    noise_restore,
    radial_renormalize,
    reduce_chroma_noise,
    remove_star_halos,
    scnr,
    shrink_stars,
)
from src.models import Config, FrameInfo, ProcessingStats, RunCancelled, check_cancel
from src.photometric_calibration import photometric_color_calibrate
from src.psf_deconvolution import (
    clipped_core_mask,
    deconvolution_residual,
    estimate_psf,
    estimate_psf_blind,
    make_synthetic_psf,
    relative_kernel,
    richardson_lucy_deconvolve,
    sparse_wavelet_deconvolve,
    tv_regularized_deconvolve,
)
from src.quality import detect_stars_auto, generate_star_mask
from src.utils import format_time, load_arrays, safe_print, save_arrays, write_fits

_log = logging.getLogger('originstack')

try:
    import astro_native as _native
    _HAS_NATIVE_MEDIAN = True
except Exception:
    _native = None
    _HAS_NATIVE_MEDIAN = False


def _halpha_reference_model(stacked: np.ndarray, args, step: str = "background fit") -> Optional[np.ndarray]:
    """The survey light the sky fits must not remove (``dbe_halpha_reference``,
    ``dbe_dust_reference``, ``dbe_narrowband_reference``, or several fitted together), or None with a
    note in the log; never fails the run. ``step`` names the fit in the log."""
    halpha = getattr(args, 'dbe_halpha_reference', False)
    dust = getattr(args, 'dbe_dust_reference', False)
    label = 'H-alpha'
    try:
        from src.halpha_reference import dust_reference_model, narrowband_reference_model, reference_model
        from src.pipeline import stack_header_for_phase4
        header = stack_header_for_phase4(args)
        if getattr(args, 'dbe_narrowband_reference', False):
            label = 'Narrowband survey'
            model, note = narrowband_reference_model(stacked, header, halpha=halpha, dust=dust)
        elif dust:
            label = 'H-alpha and dust' if halpha else 'Dust'
            model, note = dust_reference_model(stacked, header, halpha=halpha)
        else:
            model, note = reference_model(stacked, header)
    except Exception as e:
        _log.debug("background reference failed", exc_info=True)
        model, note = None, f"failed ({e})"
    if model is None:
        safe_print(f"    {label} reference not used in the {step}: {note}")
    else:
        safe_print(f"    {label} reference kept out of the {step}: {note}")
    return model


def _diffuse_rule(reference: Optional[np.ndarray], threshold: float = 1.0) -> float:
    """The threshold (sky sigmas) above which a sky fit leaves large faint light alone as possible
    nebula. Off (inf) once a survey map's light (``reference``) is taken out: the map says where the
    nebula is, so what is left is sky, and at ``--auto``'s 0.25 sigma the rule left the brighter
    half of it out of the fit. Two nights then agreed better on three of three pairs with the
    narrowband survey (Horsehead 0.39 -> 0.32 sky sigmas) and on two of three nebulae with the
    coarser maps (dev-notes/research-2026-12.md #20)."""
    return threshold if reference is None else float('inf')


def _median_filter_per_channel(stacked: np.ndarray, size: int) -> np.ndarray:
    """``scipy.ndimage.median_filter(stacked, size=(size, size, 1))`` --
    independent per-channel 2D median, not a 3D one -- routed through the
    native ``median_filter_native`` kernel per channel when available.

    Found by profiling a real stack: the direct combined-axis
    ``ndimage.median_filter(stacked, size=(5,5,1))`` call (post-process's
    hot-pixel-removal step, the very first thing Phase 4 does) was 5.1s on a
    2033x3041x3 frame -- scipy's generic N-D rank-filter machinery has no
    fast path for a size-1 axis, so it does real (if wasted) work along it.
    3 independent native 2D calls are both algorithmically correct for this
    exact shape and match this project's existing per-channel native median
    filter (`_median_filter3` in `src/debayer.py`; validated at size 5
    against scipy in `tests/test_native.py::test_median_filter_native_matches_scipy`).
    """
    out = np.empty_like(stacked)
    for c in range(stacked.shape[2]):
        ch = stacked[:, :, c]
        med = None
        if _HAS_NATIVE_MEDIAN and ch.dtype == np.float32:
            try:
                med = np.asarray(_native.median_filter_native(np.ascontiguousarray(ch), size))
            except Exception:
                med = None
        if med is None:
            med = ndimage.median_filter(ch, size=size)
        out[:, :, c] = med
    return out


def _diag_save(img: np.ndarray, diag_dir: Optional[str], counter: list, slug: str) -> None:
    """Save a float32 FITS snapshot to diag_dir if diagnostic mode is active.

    counter is a one-element list [int] so the caller can mutate it across calls
    without a nonlocal statement. Only called when the step actually runs.

    Also publishes a live preview to the desktop app (independent of
    diagnostic mode; a no-op unless attached, and throttled internally).
    """
    try:
        from src.ui_events import get_ui_events
        wv = get_ui_events()
        if wv.active:
            wv.preview(img, f"Post-processing: {slug.replace('_', ' ')}",
                       args=None)
    except Exception:
        _log.debug("_diag_save: ignored error", exc_info=True)
    if not diag_dir:
        return
    try:
        from src import fits_file as _fits
        fname = f"{counter[0]:02d}_{slug}.fits"
        path = os.path.join(diag_dir, fname)
        data_out = np.transpose(img, (2, 0, 1)).astype(np.float32)
        hdu = _fits.PrimaryHDU(data=data_out)
        hdu.header['DIAGSTEP'] = (slug, 'Diagnostic step name')
        hdu.header['DIAGIDX'] = (counter[0], 'Diagnostic step index')
        write_fits(hdu, path)
        safe_print(f"  [diagnostic] saved {fname}")
    except Exception as e:
        safe_print(f"  [diagnostic] WARNING: could not save {slug}: {e}")
    finally:
        counter[0] += 1


# ---------------------------------------------------------------------------
# External tool helpers
# ---------------------------------------------------------------------------

def _save_sidecar_fits(img: np.ndarray, output_path: str, suffix: str, header=None) -> str:
    """Save a (H, W, 3) or (H, W) float32 array as a sidecar FITS file; returns its path.
    ``header`` (optional) supplies the cards; the data's own structure cards win."""
    from src import fits_file as _fits
    path = os.path.splitext(output_path)[0] + suffix + ".fits"
    if img.ndim == 3:
        data_out = np.transpose(img.astype(np.float32), (2, 0, 1))
    else:
        data_out = img.astype(np.float32)
    hdu = _fits.PrimaryHDU(data=data_out, header=header)
    if header is None:
        hdu.header["CREATOR"] = "originstack.py postprocess"
        hdu.header["COMBINED"] = (True, "Sidecar output")
    write_fits(hdu, path)
    safe_print(f"  Saved: {os.path.basename(path)}")
    return path


# Cards a copied header must not carry onto new float32 data (PrimaryHDU writes the structure)
_STRUCTURE_CARDS = ('SIMPLE', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'NAXIS3', 'EXTEND',
                    'BZERO', 'BSCALE', 'BLANK', 'DATAMIN', 'DATAMAX', 'CHECKSUM', 'DATASUM')


def starless_linear_header(args, base=None):
    """Header of the nn starless sidecar. That file is the linear stack with the stars taken
    out, so it is written as one: ``RAWSTACK`` (``--from-stack`` opens it), ``STARLESS``, the
    stack's WCS and its colour-calibration scales (``--from-stack`` must not calibrate a
    starless image again: it has no stars to calibrate on). ``base`` is the stack's own
    header when known (``--from-stack``'s input; a full run completes the file from its main
    FITS header afterwards, ``complete_starless_header``)."""
    from src import fits_file as _fits
    if base is None:
        try:
            from src.pipeline import stack_header_for_phase4
            base = stack_header_for_phase4(args)
        except Exception:
            _log.debug("starless sidecar: no stack header", exc_info=True)
            base = None
    hdr = base.copy() if base is not None else _fits.Header()
    for key in _STRUCTURE_CARDS:
        hdr.remove(key, ignore_missing=True, remove_all=True)
    hdr['CREATOR'] = ('originstack.py starless', 'Software that created this file')
    hdr['RAWSTACK'] = (True, 'Linear stack (before post-processing)')
    hdr['STARLESS'] = (True, 'Stars removed (--remove-stars-method nn)')
    scales = getattr(args, '_colcal_scales', None)
    if scales and not hdr.get('COLCAL', False):
        from src.pipeline import _colcal_header
        _colcal_header(hdr, scales)
    return hdr


def complete_starless_header(path: str, main_header) -> None:
    """Add the main FITS's cards (frames, exposure, camera, ...) that ``path``'s header lacks:
    a full run writes the nn starless sidecar in Phase 4, before its main header exists. Its
    own cards (``CREATOR``, ``STARLESS``) are kept. Never fails the run."""
    try:
        from src import fits_file as _fits
        hdr = _fits.getheader(path)
        for card in main_header.cards:
            key = card.keyword
            if (not key or key in _STRUCTURE_CARDS or key in ('COMMENT', 'HISTORY')
                    or key in hdr):
                continue
            hdr[key] = (card.value, card.comment)
        _fits.rewrite_header(path, hdr)
    except Exception:
        _log.debug("starless sidecar: header not completed", exc_info=True)


def _postprocess_starless(starless: np.ndarray, args, final, stats) -> np.ndarray:
    """Phase 4 on the nn starless linear stack, with this run's settings, so a starless
    *picture* exists (``<stem>_starless.jpg``), not only linear data. Side-effect-free like the
    Monte Carlo uncertainty's re-runs (``uncertainty._quiet_args``): no files, no network, its
    log swallowed, its live previews muted, no desktop step snapshots, no early-step cache."""
    import copy
    import io
    from contextlib import redirect_stdout

    from src.ui_events import get_ui_events
    from src.uncertainty import _quiet_args
    quiet = _quiet_args(args)
    quiet.starless_process = False      # nothing left to split off
    quiet._pp_snaps = None
    quiet._pp_early_cache = None
    with get_ui_events().muted_previews(), redirect_stdout(io.StringIO()):
        out = postprocess_stack(np.array(starless, dtype=np.float32, copy=True), quiet,
                                final, copy.copy(stats))
    return np.asarray(out, dtype=np.float32)


def _write_nn_uncertainty(args, before: np.ndarray, after: np.ndarray, blend: float,
                          rel: Optional[np.ndarray]) -> None:
    """``--nn-uncertainty``: write ``<output>_nn_uncertainty.fits``, the calibrated half-width of
    the learned deconvolution's fine-scale luminance (src/nn_uncertainty.py). ``before`` /
    ``after`` are the noise-flattened step input and output; ``rel`` scales the map back to the
    image's own noise. Never fails the run."""
    output_path = getattr(args, 'output', None)
    if not output_path:
        return
    if getattr(args, 'nn_tilt_equalise', False):
        safe_print("    NN uncertainty map: not calibrated with nn_tilt_equalise -- it describes the "
                   "output before the tilt pass")
    try:
        from src.nn_uncertainty import half_width_map, save_map
        h, info = half_width_map(before, after, blend)
        if rel is not None:
            h = (h * rel.astype(np.float32)).astype(np.float32)
        path = os.path.splitext(output_path)[0] + '_nn_uncertainty.fits'
        cam = (getattr(args, '_camera', None) or {}).get('model')
        save_map(h, info, path, camera=cam)
        note = "" if info['exact'] else (f" (blend {blend:.2f} not calibrated: widest of the "
                                         f"calibrated maps, no guarantee of its own)")
        if cam is None:
            note += " (calibrated on Origin stacks)"
        elif cam != 'Origin178':
            note += f" (calibrated on Origin stacks only: not a guarantee for {cam})"
        safe_print(f"    NN uncertainty: median half-width {info['median_sigma']:.2f} sky sigma "
                   f"(90% of pixels within it on 90% of calibration-like images){note}; "
                   f"saved {os.path.basename(path)}")
    except RunCancelled:
        raise
    except Exception as e:  # a side file must never end a run
        safe_print(f"    NN uncertainty map: skipped ({e})")


def _aniso_kappa(img: np.ndarray, kappa_sigma: Optional[float]) -> float:
    """Perona-Malik edge threshold in ADU: ``kappa_sigma`` (default
    ``Config.ANISO_KAPPA_SIGMA``) times the image's sky sigma, so the filter
    does the same thing on a quiet stack as on a noisy one."""
    k = Config.ANISO_KAPPA_SIGMA if kappa_sigma is None else float(kappa_sigma)
    return k * max(float(_estimate_sky_sigma(img)), 1e-6)


def _stack_fwhm(stacked: np.ndarray, sources, final) -> float:
    """FWHM measured on the stack itself (``--from-stack`` has no frames), else
    the frames' median, else 4 px."""
    if sources is not None and len(sources) > 0:
        try:
            from src.quality import measure_fwhm
            lum = luminance(stacked)
            f = float(measure_fwhm(lum, sources))
            if 1.0 <= f <= 20.0:
                return f
        except Exception as exc:
            _log.debug("stack FWHM measurement failed: %s", exc)
    return _median_fwhm(final)


def _median_fwhm(final, default: float = 4.0) -> float:
    """Median measured FWHM (px) over ``final``, or ``default`` when no frame
    has one. ``float(np.median([]) or default)`` never used its default:
    np.median of an empty list is NaN, and NaN is truthy."""
    vals = [f.metrics.get('fwhm', 0) for f in (final or [])
            if getattr(f, 'metrics', None) and f.metrics.get('fwhm', 0) > 0]
    return float(np.median(vals)) if vals else float(default)


def _split_starless(stacked: np.ndarray, sources, final, args, nn_sky=None):
    """Split ``stacked`` into (starless, stars) with ``starless + stars == stacked``.

    Returns (None, None) when the split is off, unavailable, or unsafe (no
    detections, mask tripped star_removal's area cap), in which case callers
    process the whole image exactly as before. Because the layers sum back to
    the input exactly, a step run only on ``starless`` can never lose star
    flux; anything the inpaint wrongly took (a galaxy's bright core mistaken
    for a star) simply rides along untouched in ``stars``.
    """
    if (not getattr(args, 'starless_process', False)
            or 'starless_process' in set(getattr(args, 'skip_step', []) or [])
            or sources is None or len(sources) == 0):
        return None, None
    try:
        if nn_sky is not None:
            # --remove-stars-method nn: the network keeps the sky noise and the nebula
            # under each star, where the inpaint leaves smooth discs for the denoisers.
            # Only the split before the denoisers passes nn_sky: deconvolution and local
            # contrast split the denoised image, outside what the network was trained on
            from src import star_n2n
            starless, _ = star_n2n.remove_stars_nn(stacked, sky_level=nn_sky,
                                                   nuclei=star_n2n.nuclei_for(stacked, args))
            return starless, stacked - starless
        from src.star_removal import remove_stars
        starless, n = remove_stars(stacked, sources, _median_fwhm(final))
        if n <= 0:
            return None, None
        return starless, stacked - starless
    except Exception as exc:
        safe_print(f"  ⚠ Starless split failed ({exc}) — processing with stars in place")
        return None, None


def _protect_galaxies(img: np.ndarray, starless: np.ndarray, args) -> np.ndarray:
    """``starless`` with the Gaia DR4 galaxies (nuclei, small background galaxies) the nn star
    remover took put back (``gaia_dr4.protect_galaxies``); unchanged without a WCS or the
    catalogue. Never fails the run."""
    try:
        from src import gaia_dr4
        from src.pipeline import stack_header_for_phase4
        hdr = stack_header_for_phase4(args)
        if hdr is None or not gaia_dr4.enabled():
            return starless
        out, kept = gaia_dr4.protect_galaxies(img, starless, hdr)
        if len(kept):
            safe_print(f"  ✓ Kept {len(kept)} Gaia DR4 galax{'y' if len(kept) == 1 else 'ies'} "
                       f"in the starless image")
        return out
    except Exception:
        _log.debug("galaxy protection failed", exc_info=True)
        return starless


def _sanitize(img: np.ndarray, step_name: str = "") -> np.ndarray:
    """Replace NaN/Inf with zero and clip negatives."""
    if not np.isfinite(img).all():
        n_bad = int(np.sum(~np.isfinite(img)))
        safe_print(f"    ⚠ Sanitized {n_bad} non-finite pixels after {step_name}")
        np.nan_to_num(img, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return img


def _noise_rel_map(args, stacked: np.ndarray) -> Optional[np.ndarray]:
    """Relative noise sigma map for the denoisers, or None when the noise is uniform.

    ``args._noise_rel`` comes from ``--full-field``'s coverage count (``pipeline``), or from
    the ``<stem>_coverage.fits`` beside a ``--from-stack`` input. Used only when it matches the
    image and the depth really varies (the deepest pixel at least 5% quieter than the
    shallowest): a plain run is then bit-identical to before. ``--config
    noise_map_denoise=false`` turns it off."""
    rel = getattr(args, '_noise_rel', None)
    if rel is None or not getattr(args, 'noise_map_denoise', True):
        return None
    if rel.shape != stacked.shape[:2] or float(rel.max()) < 1.05:
        return None
    return rel


def _no_vignette_map(args) -> bool:
    """True when the stack is known to hold no vignette map correction. ``--from-stack`` runs no
    Phase 1, so there the input's ``VIGNMAP`` card decides; a stack without the card is not known."""
    if getattr(args, 'vignette_map', None) or getattr(args, '_learned_vignette_digest', None):
        return False
    header = getattr(args, '_stack_header', None)
    return header is None or str(header.get('VIGNMAP', '')).strip().lower() == 'none'


def _postprocess_early(stacked: np.ndarray, args: argparse.Namespace,
                      final: List[FrameInfo], skip_steps: set,
                      _diag_dir, _diag_counter: list):
    """Phase 4 up to and including the sky pedestal: hot pixels, star
    detection, background extraction, chroma noise, sky floor/residual.
    Returns (stacked, pp_star_mask, _pp_sources, _bg_excl_mask) -- the only
    state the rest of postprocess_stack reads -- so --from-stack can cache
    it (``_EARLY_CACHE``). Keep it that way: a new local this section sets
    and a later step reads must be added to the return value."""
    _cancel_event = getattr(args, '_cancel_event', None)

    def _check_cancel() -> None:
        check_cancel(_cancel_event, "cancelled during Phase 4")

    # Per-channel hot pixel removal
    _check_cancel()
    if 'hot_pixel' not in skip_steps:
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_hot_pixel')
        print("\n  Removing residual hot pixels (per-channel)...")
        _hp_start = time.time()
        _hp_fixed = 0
        _hp_meds = _median_filter_per_channel(stacked, 5)
        _hp_diffs = stacked - _hp_meds
        _hp_mads = np.median(np.abs(_hp_diffs), axis=(0, 1))
        _hp_sigmas = np.maximum(_hp_mads * 1.4826, 1e-6)
        ch_spikes = _hp_diffs / _hp_sigmas[np.newaxis, np.newaxis, :]
        for c in range(3):
            others = [i for i in range(3) if i != c]
            other_normal = np.all(ch_spikes[:, :, others] < 4.0, axis=2)
            hot = (ch_spikes[:, :, c] > 12.0) & other_normal
            n_hot = int(np.sum(hot))
            if n_hot > 0:
                stacked[:, :, c][hot] = _hp_meds[:, :, c][hot]
                _hp_fixed += n_hot
        safe_print(f"  ✓ Per-channel hot pixel removal: {_hp_fixed} pixels fixed "
                   f"({format_time(time.time() - _hp_start)})")
        stacked = _sanitize(stacked, "hot pixel removal")

    # Detect stars once — reused by background extraction, wavelet, NLM, and deconvolution
    pp_star_mask = None
    _pp_sources = None
    _bg_star_mask = None   # star mask for background *sampling* only (wing-aware)
    _check_cancel()
    try:
        _pp_lum = luminance(stacked)
        _pp_sources = detect_stars_auto(_pp_lum)
        if _pp_sources is not None and len(_pp_sources) > 0:
            pp_star_mask = generate_star_mask(_pp_lum.shape, _pp_sources, fwhm=4.0)
            if args.verbose:
                safe_print(f"    Post-processing star mask: {len(_pp_sources)} stars")
            if getattr(args, 'bg_wing_mask', False):
                _bg_star_mask = wing_aware_star_mask(
                    _pp_lum, _pp_sources, pp_star_mask, verbose=args.verbose)
    except Exception:
        _log.debug("_postprocess_early: ignored error", exc_info=True)
    if _bg_star_mask is None:
        _bg_star_mask = pp_star_mask

    # Field aberration / optical-tilt inspector (on the linear stack, before any
    # denoise/deconvolution reshapes the stars). Runs on the shared _pp_sources.
    _check_cancel()
    if (getattr(args, 'aberration_report', False) or getattr(args, 'diagnostic', False)) \
            and _pp_sources is not None and len(_pp_sources) > 0:
        try:
            from src.aberration import analyze_field_aberration
            _ab_out = getattr(args, 'output', None)
            _ab_png = (os.path.splitext(_ab_out)[0] + '_aberration.png') if _ab_out else None
            _ab = analyze_field_aberration(_pp_lum, _pp_sources, output_png=_ab_png)
            if _ab is not None:
                args._aberration = _ab  # picked up by the FITS header writer
        except Exception as _abe:
            safe_print(f"  WARNING: aberration report failed: {_abe}")

    # Saturated star core repair (before background/denoise reshape the stars)
    _check_cancel()
    if getattr(args, 'repair_stars', False) and 'repair_stars' not in skip_steps:
        _sr_start = time.time()
        from src.star_repair import repair_saturated_stars
        stacked = repair_saturated_stars(stacked, verbose=args.verbose)
        stacked = _sanitize(stacked, "saturated star repair")
        if args.verbose:
            safe_print(f"    ({format_time(time.time() - _sr_start)})")

    # Star halo removal (before background extraction)
    _check_cancel()
    if getattr(args, 'halo_removal', False) and _pp_sources is not None and len(_pp_sources) > 0:
        _halo_fwhm = _stack_fwhm(stacked, _pp_sources, final)     # NaN on --from-stack before
        _halo_start = time.time()
        _halo_done = False
        if getattr(args, 'halo_removal_method', 'gaussian') == 'psf':
            safe_print(f"\n  Removing star halos (Gaia-anchored extended PSF, fwhm={_halo_fwhm:.1f}px)...")
            from src.halo_model import subtract_halos
            from src.pipeline import stack_header_for_phase4
            _halo_hdr = stack_header_for_phase4(args)
            if _halo_hdr is None:
                safe_print("    no stack WCS -- using the Gaussian halo model instead")
            else:
                stacked, _halo_info = subtract_halos(stacked, _halo_hdr, _halo_fwhm)
                if _halo_info is not None and 'declined' in _halo_info:
                    safe_print(f"    PSF halo model not used ({_halo_info['declined']}) -- "
                               f"using the Gaussian halo model instead")
                else:
                    _halo_done = True
                    if args.verbose and _halo_info:
                        for _c, _v in _halo_info['channels'].items():
                            safe_print(f"    {'RGB'[_c]}: {_v['stars']} halo-bearing stars, flux scale "
                                       f"scatter {_v['scatter_dex']:.2f} dex")
        else:
            safe_print(f"\n  Removing star halos (fwhm={_halo_fwhm:.1f}px)...")
        if not _halo_done:
            stacked = remove_star_halos(stacked, _pp_sources, fwhm=_halo_fwhm)
        safe_print(f"  Star halo removal ({format_time(time.time() - _halo_start)})")
        stacked = _sanitize(stacked, "halo removal")

    # Export star/galaxy masks (before any post-processing modifies them)
    if getattr(args, 'export_masks', False) and pp_star_mask is not None:
        _output_path = getattr(args, 'output', None)
        if _output_path:
            _save_sidecar_fits(pp_star_mask.astype(np.float32), _output_path, "_star_mask")

    # 1. Background extraction (DBE / wavelet / legacy mesh)
    _pre_bg = None
    # Set inside the block below when background extraction runs; carried
    # forward (still None otherwise) so the final sky-neutralise step -- which
    # rebuilds its own emission mask independently, much later in this
    # function -- reuses the same comet/galaxy exclusion instead of silently
    # re-flattening the object it was built to protect.
    _bg_excl_mask = None
    _ha_model = None                  # survey light the sky fits below must not remove
    _check_cancel()
    if getattr(args, 'keep_intermediates', False) and args.background_extraction:
        _pre_bg = stacked.copy()
    if args.background_extraction and 'background' not in skip_steps:
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_background')
        bg_start = time.time()

        bg_method = getattr(args, 'bg_method', 'dbe')

        # Build comet coma exclusion mask to prevent background sampler from
        # subtracting the comet itself as "background".
        _coma_excl_mask = None
        if getattr(args, 'comet_mode', False):
            try:
                from src.registration import find_comet_centroid
                _pp_lum_comet = luminance(stacked)
                _coma_cy, _coma_cx = find_comet_centroid(_pp_lum_comet)
                _coma_radius = float(getattr(args, 'coma_mask_radius', 150))
                _H_c, _W_c = stacked.shape[:2]
                _yy_c, _xx_c = np.mgrid[:_H_c, :_W_c]
                _coma_dist2 = (_yy_c - _coma_cy) ** 2 + (_xx_c - _coma_cx) ** 2
                _coma_excl_mask = (_coma_dist2 <= _coma_radius ** 2).astype(np.float32)
                if getattr(args, 'verbose', False):
                    safe_print(f"    Coma exclusion mask: nucleus=({_coma_cx:.1f},{_coma_cy:.1f}), "
                               f"radius={_coma_radius:.0f}px")
            except Exception as _cme:
                safe_print(f"  WARNING: coma exclusion mask failed: {_cme}")

        # Extended-source (galaxy) exclusion mask: the DBE emission mask's
        # per-pixel significance test can't reliably separate a galaxy's own
        # broad, smooth halo (no hard edge -- it tapers asymptotically into
        # sky) from residual gradient at the object's edge, so the smooth
        # background surface still tracks and subtracts much of it. A
        # generous exclusion ellipse (fit to the object's own second-moment
        # shape, so it tracks real galaxies' elongation instead of assuming a
        # circle) around the detected nucleus keeps the fit's boundary out in
        # real sky instead -- same underlying mechanism as --comet-mode's
        # coma exclusion mask, sized to the object rather than a fixed radius.
        _galaxy_excl_mask = None
        if getattr(args, 'galaxy_mode', False):
            try:
                _gal_center_override = getattr(args, 'galaxy_center', None)
                if _gal_center_override:
                    # Skip detection entirely -- see
                    # parse_galaxy_center_override's docstring for why.
                    from src.registration import parse_galaxy_center_override
                    _gal_fit = parse_galaxy_center_override(
                        _gal_center_override, getattr(args, 'galaxy_mask_radius', None))
                else:
                    from src.registration import find_extended_source_ellipse
                    _pp_lum_gal = luminance(stacked)
                    _gal_fit = find_extended_source_ellipse(_pp_lum_gal)
                if _gal_fit is not None:
                    _gal_cy, _gal_cx, _gal_a, _gal_b, _gal_axes = _gal_fit
                    _radius_override = getattr(args, 'galaxy_mask_radius', None)
                    if _radius_override:
                        # Explicit override: scale the fitted ellipse uniformly
                        # so it still tracks the object's orientation/aspect
                        # ratio, but its major axis matches the requested size.
                        _scale = float(_radius_override) / max(_gal_a, 1e-6)
                        _gal_a *= _scale
                        _gal_b *= _scale
                    _H_g, _W_g = stacked.shape[:2]
                    _yy_g, _xx_g = np.mgrid[:_H_g, :_W_g]
                    _dy_g = _yy_g - _gal_cy
                    _dx_g = _xx_g - _gal_cx
                    _proj_major = _dy_g * _gal_axes[0, 0] + _dx_g * _gal_axes[1, 0]
                    _proj_minor = _dy_g * _gal_axes[0, 1] + _dx_g * _gal_axes[1, 1]
                    _ellipse = ((_proj_major / max(_gal_a, 1e-6)) ** 2
                               + (_proj_minor / max(_gal_b, 1e-6)) ** 2) <= 1.0
                    _galaxy_excl_mask = _ellipse.astype(np.float32)
                    if getattr(args, 'verbose', False):
                        safe_print(f"    Galaxy exclusion mask: center=({_gal_cx:.1f},{_gal_cy:.1f}), "
                                   f"semi-axes={_gal_a:.0f}x{_gal_b:.0f}px")
                else:
                    # Galaxy mode without a detected ellipse still means a glow anchored
                    # on the frame edge is not the target. An empty mask keeps DBE's
                    # galaxy-mode handling (edge glow flattened, no diffuse-emission
                    # rule); with none, the diffuse rule at 0.25 sigma kept a real
                    # Whirlpool night's bright corners (a flat over-correcting the
                    # vignetting, +2.7%) out of the fit, and they came out of the
                    # stretch pink: +4.5 / +8.5 sigma at r = 1.3 / 1.4 of the
                    # half-diagonal, +0.7 / +2.4 with it, the galaxy core unchanged.
                    # (M51 was too faint against that night's sky for the detector.)
                    _galaxy_excl_mask = np.zeros(stacked.shape[:2], dtype=np.float32)
                    if getattr(args, 'verbose', False):
                        safe_print("    Galaxy exclusion mask: no extended source detected "
                                   "(edge glow still treated as background)")
            except Exception as _ge:
                safe_print(f"  WARNING: galaxy exclusion mask failed: {_ge}")

        if _coma_excl_mask is not None and _galaxy_excl_mask is not None:
            _bg_excl_mask = np.clip(_coma_excl_mask + _galaxy_excl_mask, 0.0, 1.0).astype(np.float32)
        else:
            _bg_excl_mask = _coma_excl_mask if _coma_excl_mask is not None else _galaxy_excl_mask

        if bg_method in ('dbe', 'plane'):
            dbe_patch = getattr(args, 'dbe_patch_size', Config.DBE_PATCH_SIZE)
            if bg_method == 'dbe':
                _extract, _bg_name = dynamic_background_extraction, "Dynamic Background Extraction"
                safe_print(f"\n  Applying Dynamic Background Extraction "
                           f"(patch={dbe_patch}px, robust local regression, sigma={args.bg_clip_sigma})...")
            else:
                _extract, _bg_name = plane_background_extraction, "Plane background extraction"
                safe_print(f"\n  Applying plane background extraction "
                           f"(patch={dbe_patch}px, one robust plane per channel, sigma={args.bg_clip_sigma})...")
            if (getattr(args, 'dbe_halpha_reference', False) or getattr(args, 'dbe_dust_reference', False)
                    or getattr(args, 'dbe_narrowband_reference', False)):
                _ha_model = _halpha_reference_model(stacked, args)
            if _ha_model is not None:
                # Not DBE's surface: it would put the map's broad light in place of the picture's
                # own (see plane_background_extraction).
                _extract = partial(plane_background_extraction, curved=True)
                stacked = stacked - _ha_model
                safe_print("    Only a tilt and a simple curve are taken for sky, so the glow that stays "
                           "is the picture's own; the map only helps to find that curve")
            elif bg_method == 'plane' and _no_vignette_map(args):
                safe_print("    Note: no vignette map (--vignette-map or a learned one from --learned-vignette); "
                           "any curvature in the gradient stays in the image")
            stacked = _extract(
                stacked, patch_size=dbe_patch, clip_sigma=args.bg_clip_sigma,
                verbose=args.verbose, star_mask=_bg_star_mask,
                use_entropy_weights=getattr(args, 'entropy_bg', False),
                exclusion_mask=_bg_excl_mask,
                diffuse_threshold_sigma=_diffuse_rule(
                    _ha_model, getattr(args, 'dbe_diffuse_threshold_sigma', 1.0)),
                halpha_sigma=(Config.DBE_HALPHA_SIGMA
                              if getattr(args, 'dbe_halpha_mask', False) else 0.0))
            if _ha_model is not None:
                stacked += _ha_model
            safe_print(f"  ✓ {_bg_name} ({format_time(time.time() - bg_start)})")
        elif bg_method == 'wavelet':
            dbe_patch = getattr(args, 'dbe_patch_size', Config.DBE_PATCH_SIZE)
            wavelet_scales = getattr(args, 'bg_wavelet_scales', 6)
            print(f"\n  Applying starlet wavelet-band background extraction "
                  f"(patch={dbe_patch}px, scales={wavelet_scales}, sigma={args.bg_clip_sigma})...")
            _entropy_bg = getattr(args, 'entropy_bg', False)
            _diffuse_threshold = getattr(args, 'dbe_diffuse_threshold_sigma', 1.0)
            stacked = wavelet_background_extraction(
                stacked, patch_size=dbe_patch, clip_sigma=args.bg_clip_sigma,
                n_scales=wavelet_scales, verbose=args.verbose, star_mask=_bg_star_mask,
                use_entropy_weights=_entropy_bg,
                exclusion_mask=_bg_excl_mask,
                diffuse_threshold_sigma=_diffuse_threshold)
            safe_print(f"  ✓ Wavelet-band background extraction ({format_time(time.time() - bg_start)})")
        else:
            print(f"\n  Applying background extraction "
                  f"(mesh={args.bg_mesh_size}, sigma={args.bg_clip_sigma})...")
            stacked = apply_background_extraction(
                stacked, mesh_size=args.bg_mesh_size, filter_size=args.bg_filter_size,
                clip_sigma=args.bg_clip_sigma, verbose=args.verbose, star_mask=_bg_star_mask,
                exclusion_mask=_bg_excl_mask)
            safe_print(f"  ✓ Background extraction ({format_time(time.time() - bg_start)})")
        stacked = _sanitize(stacked, "background extraction")
        # Save background map as diagnostic
        if _pre_bg is not None:
            try:
                output_path = getattr(args, 'output', None)
                if output_path:
                    bg_map = np.clip(_pre_bg - stacked, 0, None)
                    bg_path = os.path.splitext(output_path)[0] + '_background.jpg'
                    from src.io_fits import save_preview_rgb
                    save_preview_rgb(bg_map, bg_path, stretch='linear')
                    safe_print(f"    Saved background map: {os.path.basename(bg_path)}")
            except Exception as e:
                safe_print(f"    WARNING: could not save background map: {e}")
            del _pre_bg

    # 2. Chroma noise reduction. Not before --denoiser nn / --deconvolve nn unless
    # --config nn_chroma_nr=true: the networks were trained on stacks without it.
    _check_cancel()
    if (getattr(args, 'chroma_nr', True) and 'chroma_nr' not in skip_steps
            and (not (getattr(args, 'denoise_nn', False) or getattr(args, 'deconvolve_nn', False))
                 or getattr(args, 'nn_chroma_nr', False))):
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_chroma_nr')
        cnr_sigma = getattr(args, 'chroma_nr_sigma', 2.0)
        cnr_large = float(getattr(args, 'chroma_nr_large_sigma', 0.0))
        cnr_large_str = float(getattr(args, 'chroma_nr_large_strength', 0.7))
        _large_msg = f", large={cnr_large:.0f}" if cnr_large > 0 else ""
        print(f"\n  Applying chroma noise reduction (sigma={cnr_sigma}{_large_msg})...")
        cnr_start = time.time()
        stacked = reduce_chroma_noise(stacked, sigma=cnr_sigma,
                                      sigma_large=cnr_large,
                                      large_strength=cnr_large_str,
                                      star_mask=pp_star_mask)
        safe_print(f"  ✓ Chroma noise reduction ({format_time(time.time() - cnr_start)})")
        stacked = _sanitize(stacked, "chroma noise reduction")

    # Sky floor correction (per-channel pedestal removal after background extraction)
    _check_cancel()
    if args.background_extraction and 'sky_floor' not in skip_steps:
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_sky_floor')
        try:
            H_s, W_s = stacked.shape[:2]
            lum_s = luminance(stacked)
            sky_mask = np.ones((H_s, W_s), dtype=bool)
            try:
                smooth_sigma = max(20.0, min(H_s, W_s) / 50.0)
                lum_smooth = gaussian_filter_ds(lum_s, sigma=smooth_sigma)
                _bp = _border_pixels(lum_smooth)
                sky_med_lum = float(np.median(_bp))
                sky_std_lum = float(np.std(_bp))
                peak_y, peak_x = np.unravel_index(int(np.argmax(lum_smooth)), (H_s, W_s))
                peak_val = float(lum_smooth[peak_y, peak_x])
                detect_thresh = sky_med_lum + max(
                    2.0 * max(sky_std_lum, 1.0), 0.05 * (peak_val - sky_med_lum))
                if peak_val > detect_thresh and float(np.mean(lum_smooth > detect_thresh)) > 0.001:
                    excl_radius = int(min(H_s, W_s) * 0.30)
                    yy, xx = np.mgrid[:H_s, :W_s]
                    remaining_lum = lum_smooth.copy()
                    primary_peak = peak_val
                    for _src_i in range(3):
                        py, px = np.unravel_index(int(np.argmax(remaining_lum)), (H_s, W_s))
                        pv = float(remaining_lum[py, px])
                        if pv <= detect_thresh:
                            break
                        if _src_i > 0:
                            primary_excess = primary_peak - sky_med_lum
                            if primary_excess > 0 and (pv - sky_med_lum) < 0.5 * primary_excess:
                                break
                        dist = np.sqrt((yy - py) ** 2 + (xx - px) ** 2)
                        sky_mask &= (dist >= excl_radius)
                        remaining_lum[dist < excl_radius] = float(np.min(remaining_lum))
            except Exception:
                _log.debug("_postprocess_early: ignored error", exc_info=True)
            try:
                sample = lum_s[sky_mask].ravel() if sky_mask.any() else lum_s.ravel()
                lum_med, lum_std = clipped_median_std(sample, sigma=3.0, maxiters=5)
                sky_mask &= (lum_s < float(lum_med) + 3.0 * float(lum_std))
            except Exception:
                _log.debug("_postprocess_early: ignored error", exc_info=True)
            if sky_mask.sum() > 1000:
                for c in range(3):
                    col = stacked[:, :, c][sky_mask].ravel()
                    sky_floor = float(clipped_median_std(col, sigma=3.0, maxiters=5)[0])
                    if sky_floor > 0:
                        stacked[:, :, c] -= sky_floor
                        if args.verbose:
                            safe_print(f"    Sky floor correction ch{c}: -{sky_floor:.2f}")
        except Exception:
            _log.debug("_postprocess_early: ignored error", exc_info=True)

    # 4.5. Sky residual correction (always after background extraction)
    _check_cancel()
    if args.background_extraction and 'sky_residual' not in skip_steps:
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_sky_residual')
        _sr_mesh = max(32, args.bg_mesh_size // 2)
        _H_pp, _W_pp = stacked.shape[:2]
        _sr_broad_mesh = max(args.bg_mesh_size, min(_H_pp, _W_pp) // 6)
        if _ha_model is None:
            print(f"\n  Correcting sky residuals (broad={_sr_broad_mesh}px, fine={_sr_mesh}px)...")
            _sr_start = time.time()
            stacked = remove_sky_residual(stacked, mesh_size=_sr_broad_mesh, filter_size=1,
                                          star_mask=pp_star_mask, verbose=args.verbose,
                                          exclusion_mask=_bg_excl_mask)
            for _sr_pass in range(2):
                stacked = remove_sky_residual(stacked, mesh_size=_sr_mesh, filter_size=1,
                                              star_mask=pp_star_mask,
                                              verbose=(args.verbose and _sr_pass == 0),
                                              exclusion_mask=_bg_excl_mask)
            safe_print(f"  ✓ Sky residual correction ({format_time(time.time() - _sr_start)})")
            stacked = sky_floor_normalize(stacked, star_mask=pp_star_mask, verbose=args.verbose)
        else:
            # With a survey map in use the background step took all it may. These meshes take a
            # frame-filling nebula for sky as DBE does; on the image without the map's light they
            # would put the map's broad light in place of the picture's own.
            safe_print("\n  Sky residual correction left out: with a survey map only the simple curve above is sky")
            stacked = sky_floor_normalize(stacked - _ha_model, star_mask=pp_star_mask,
                                          verbose=args.verbose) + _ha_model
    del _ha_model

    # Sky pedestal — lift the background off zero before the downstream
    # non-negativity clips (Richardson-Lucy, star reduction) crush every
    # below-zero sky pixel to a hard zero, which would leave ~half the sky as
    # black holes (unusable linear FITS, mottled autostretch). A scalar lift
    # preserves the noise distribution; colour neutralisation happens at the end
    # (after photometric calibration, which re-scales the channels).
    _check_cancel()
    if args.background_extraction and 'sky_pedestal' not in skip_steps:
        _ped_lum = luminance(stacked)
        _ped_med = float(np.median(_ped_lum))
        _ped_sigma = float(np.median(np.abs(_ped_lum - _ped_med)) * 1.4826)
        pedestal = max(8.0 * _ped_sigma - _ped_med, 0.0)
        if pedestal > 0:
            stacked = stacked + np.float32(pedestal)
            safe_print(f"  ✓ Sky pedestal: +{pedestal:.2f} "
                       f"(sky sigma={_ped_sigma:.2f})")

    return stacked, pp_star_mask, _pp_sources, _bg_excl_mask


# ---------------------------------------------------------------------------
# Step snapshots: toggling a Phase 4 step in the desktop app without redoing all of it
# ---------------------------------------------------------------------------
# The steps after the early (background / sky) block each take the previous one's output,
# so switching one off means redoing it and everything after it, but nothing before it.
# ``args._pp_snaps`` (a StepSnapshots, set by the desktop app when it keeps a finished
# run) records the image as each enabled step starts; a re-run with ``snaps.resume`` set
# to a step name loads that snapshot and skips straight there, bit-identical to a full run
# with the same skip list (tests/test_phase4_snapshots.py).

def _copy_state(x):
    """A copy of an early-block result (mask array, source table or None)."""
    return x.copy() if x is not None and hasattr(x, 'copy') else x


def _restore_noise_scale(args, value) -> None:
    """Put back ``args._preview_noise_scale`` as it was when a snapshot was taken (the
    nn step sets it; None means it was unset)."""
    if value is None:
        if hasattr(args, '_preview_noise_scale'):
            delattr(args, '_preview_noise_scale')
    else:
        args._preview_noise_scale = value


# the steps that can be resumed at, in run order; the skip_step names are the same
SNAP_STEPS = ('bilateral', 'acdnr', 'wavelet', 'nn', 'aniso', 'scnr', 'photo_cal',
              'deconvolve', 'star_reduce', 'local_contrast', 'sky_neutralize')
_SNAP_BUDGET_BYTES = 1_500_000_000

# The steps the desktop app lets the user switch on and off after a run:
# (skip_step name, label, enabled in this run?, where a re-run resumes). 'early' redoes the
# background/sky block and everything after it; a step name resumes at that step's snapshot.
def _extracts_background(a) -> bool:
    """The background steps run: on, and not replaced by the sky the gas layers measured."""
    from src.gas_layers import gas_sets_the_sky
    return bool(a.background_extraction) and not gas_sets_the_sky(a)


PHASE4_TOGGLES = (
    ('gas', 'Gas layers', lambda a: getattr(a, '_gas', None) is not None, 'early'),
    ('hot_pixel', 'Hot pixels', lambda a: True, 'early'),
    ('background', 'Background extraction', _extracts_background, 'early'),
    ('chroma_nr', 'Chroma noise reduction', lambda a: bool(getattr(a, 'chroma_nr', True)), 'early'),
    # --auto skips it on nebulae and galaxies (it can fit faint nebulosity away as sky), so a
    # gradient DBE left behind stays too: switching it back on is the user's call, per image.
    ('sky_residual', 'Sky residual correction', _extracts_background, 'early'),
    ('bilateral', 'Bilateral denoise', lambda a: bool(getattr(a, 'denoise_bilateral', False)), 'bilateral'),
    ('acdnr', 'ACDNR denoise', lambda a: bool(getattr(a, 'denoise_acdnr', False)), 'acdnr'),
    ('wavelet', 'Wavelet denoise', lambda a: bool(getattr(a, 'denoise_curvelet', False)), 'wavelet'),
    ('nn', 'Neural-network denoise / deconvolution',
     lambda a: bool(getattr(a, 'denoise_nn', False) or getattr(a, 'deconvolve_nn', False)), 'nn'),
    ('aniso', 'Anisotropic diffusion', lambda a: bool(getattr(a, 'denoise_aniso', False)), 'aniso'),
    ('scnr', 'SCNR', lambda a: bool(getattr(a, 'scnr', False)), 'scnr'),
    ('photo_cal', 'Gray-locus colour calibration',
     lambda a: bool(getattr(a, 'photometric_calibration', False)
                    and not getattr(a, '_colcal_scales', None)), 'photo_cal'),
    ('deconvolve', 'Deconvolution', lambda a: bool(getattr(a, 'deconvolve', False)), 'deconvolve'),
    ('star_reduce', 'Star reduction', lambda a: bool(getattr(a, 'star_reduce', False)), 'star_reduce'),
    ('local_contrast', 'Local contrast', lambda a: bool(getattr(a, 'local_contrast', False)),
     'local_contrast'),
    ('sky_neutralize', 'Final sky flatten', _extracts_background, 'sky_neutralize'),
    ('edge_bands', 'Edge bands', _extracts_background, 'sky_neutralize'),
)


def phase4_toggles(args) -> list:
    """The steps ``args`` ran, in run order, as dicts {id, label, on} (``on``: not in skip_step);
    the gas layers' also holds their ``strength``."""
    skip = set(getattr(args, 'skip_step', None) or [])
    steps = [{'id': i, 'label': label, 'on': i not in skip}
             for i, label, enabled, _ in PHASE4_TOGGLES if enabled(args)]
    for st in steps:
        if st['id'] == 'gas':
            st['strength'] = float(getattr(args, 'gas_strength', 0) or 0)
    return steps


def phase4_resume_step(changed: set) -> str:
    """Where a re-run starts after the steps in ``changed`` were switched: 'early' (redo the
    background block too) or the earliest affected step in SNAP_STEPS."""
    where = {i: r for i, _, _, r in PHASE4_TOGGLES}
    steps = {where[i] for i in changed if i in where}
    if not steps or 'early' in steps:
        return 'early'
    return min(steps, key=SNAP_STEPS.index)


class StepSnapshots:
    """The Phase 4 image as each enabled step began, plus the early block's output.

    ``resume``: None for a full run, else the step to start at (the nearest earlier
    snapshot is used when that step's was not kept) or ``'start'`` (after the early block).
    """

    def __init__(self, budget_bytes: int = _SNAP_BUDGET_BYTES):
        self.budget = int(budget_bytes)
        self.used = 0
        self.early = None        # (star_mask, sources, excl_mask): read-only after the early block
        self.snaps: dict = {}    # name -> (image, starless-split stars layer or None, noise scale)
        self.resume: Optional[str] = None

    def fork(self) -> 'StepSnapshots':
        """A copy that shares the stored images (never changed in place: ``record`` swaps an
        entry for a fresh copy, ``load`` returns copies) but has its own table, so a
        comparison run can record and reset without touching this one."""
        other = StepSnapshots(self.budget)
        other.used = self.used
        other.early = self.early
        other.snaps = dict(self.snaps)
        return other

    def reset(self) -> None:
        self.used = 0
        self.early = None
        self.snaps.clear()
        self.resume = None

    def record(self, name: str, image, dn_stars, noise_scale, force: bool = False) -> None:
        old = self.snaps.pop(name, None)
        if old is not None:
            self.used -= old[0].nbytes + (0 if old[1] is None else old[1].nbytes)
        need = image.nbytes + (0 if dn_stars is None else dn_stars.nbytes)
        if not force and self.used + need > self.budget:
            return
        self.snaps[name] = (image.copy(), None if dn_stars is None else dn_stars.copy(), noise_scale)
        self.used += need

    def start_at(self, name: str) -> Optional[str]:
        """The snapshot a re-run wanting to resume at ``name`` actually starts from."""
        if name == 'start':
            return 'start' if 'start' in self.snaps else None
        order = SNAP_STEPS[:SNAP_STEPS.index(name) + 1] if name in SNAP_STEPS else ()
        for n in reversed(order):
            if n in self.snaps:
                return n
        return 'start' if 'start' in self.snaps else None

    def load(self, name: str):
        img, dn_stars, noise_scale = self.snaps[name]
        return img.copy(), None if dn_stars is None else dn_stars.copy(), noise_scale



def _apply_auto_nn_guard(stacked: np.ndarray, args: argparse.Namespace) -> None:
    """--auto chose --deconvolve nn off Origin before any stack existed
    (``auto_settings._apply_nn_deconvolution``): check the stack now and, when a guard trips,
    put the settings --auto replaced back. Runs once per run."""
    fb = getattr(args, '_auto_nn_fallback', None)
    if not fb:
        return
    args._auto_nn_fallback = None
    from src.auto_settings import nn_stack_guard
    try:
        reason = nn_stack_guard(stacked)
    except Exception as exc:
        reason = f"star measurement failed ({exc.__class__.__name__})"
    if reason:
        for attr, val in fb.items():
            setattr(args, attr, val)
        safe_print(f"  --auto: not using the neural-network deconvolver ({reason}); "
                   "back to the default denoising")


def _apply_auto_plane_background(stacked: np.ndarray, args: argparse.Namespace) -> None:
    """--auto found a galaxy (``auto_settings._offer_plane_background``): when it runs off the
    frame there is no sky on that side for DBE, so take the plane instead. Runs once per run."""
    if not getattr(args, '_auto_plane_background', False):
        return
    args._auto_plane_background = False
    from src.background import galaxy_runs_off_frame
    try:
        off_frame, border, _peak = galaxy_runs_off_frame(stacked)
    except Exception:
        _log.debug("galaxy extent not measured, keeping DBE", exc_info=True)
        return
    if off_frame:
        args.bg_method = 'plane'
        safe_print(f"  --auto: the galaxy runs off the frame (its light covers {border:.0%} of the "
                   "border): background removed as a plane, so its outer disc is kept "
                   "(--bg-method dbe for the usual method)")


def postprocess_stack(
    stacked: np.ndarray,
    args: argparse.Namespace,
    final: List[FrameInfo],
    stats: ProcessingStats,
) -> np.ndarray:
    """Apply all post-processing steps to the stacked image and return it."""
    from src.gas_layers import finished_with_gas
    with finished_with_gas(stacked, args) as image:
        out = _postprocess_stack(image, args, final, stats)
    # the preview's black point, from the finished image: no darker than a dark grey sky
    from src.io_fits import apply_preview_sky_level
    _prev = getattr(args, 'preview_black_sigma', None)
    _new = apply_preview_sky_level(out, args)
    if _new is not None:
        safe_print(f"  Preview sky level {255 * float(args.preview_sky_level):.0f}/255: "
                   f"black point {_prev:+.2f} -> {_new:+.2f} sky sigma")
    return out


def _postprocess_stack(stacked: np.ndarray, args: argparse.Namespace, final: List[FrameInfo],
                       stats: ProcessingStats) -> np.ndarray:
    from src.utils import is_mono_rgb
    # a mono stack (replicated planes): SCNR and gray-locus calibration have nothing to do on it
    _mono = is_mono_rgb(stacked)
    _cancel_event = getattr(args, '_cancel_event', None)
    check_cancel(_cancel_event, "cancelled during Phase 4")
    args._starless_final = None          # set by --remove-stars below
    args._starless_linear_path = None
    _apply_auto_nn_guard(stacked, args)
    _apply_auto_plane_background(stacked, args)
    skip_steps = set(getattr(args, 'skip_step', []) or [])
    if (getattr(args, 'deconvolve_nn', False) and getattr(args, 'deconvolve_survey', False)
            and not {'nn', 'deconvolve'} & skip_steps):
        # --deconvolve survey: start the Pan-STARRS download now, so it overlaps the steps
        # before the nn step (src/survey_fusion.py)
        from src import survey_fusion
        survey_fusion.prefetch(args, stacked.shape[:2])
    _diag_dir = getattr(args, '_diagnostic_dir', None)
    _diag_counter = [1]
    snaps: Optional[StepSnapshots] = getattr(args, '_pp_snaps', None)
    # a step toggled in the desktop app: the starless sidecar is not redone for it
    _replay = snaps is not None and snaps.resume is not None
    # The preview's sky correction for survey light: set by the final sky flatten, which every
    # run and resumed re-run passes, so no snapshot carries it.
    args._preview_sky_ref = None
    # --remove-stars-method nn works on the linear stack (what its network was trained on),
    # so keep Phase 4's input; the later steps may change the array in place
    _rs_linear = (stacked.copy() if getattr(args, 'remove_stars', False)
                  and getattr(args, 'remove_stars_method', 'inpaint') == 'nn'
                  and 'remove_stars' not in skip_steps and not _replay else None)
    # and --starless-process with nn needs the linear sky level: background extraction
    # removes it before the split
    _split_sky = None
    if (getattr(args, 'starless_process', False) and 'starless_process' not in skip_steps
            and getattr(args, 'remove_stars_method', 'inpaint') == 'nn'):
        from src import star_n2n
        if star_n2n.model_available():
            _split_sky = star_n2n.linear_sky_level(stacked)

    # Fast-forward target (see StepSnapshots): the steps before it are skipped and the
    # image comes from its snapshot when `_at` reaches it.
    _ff = snaps.start_at(snaps.resume) if _replay and snaps.early is not None else None
    if _ff is not None:
        pp_star_mask, _pp_sources, _bg_excl_mask = (_copy_state(x) for x in snaps.early)
    else:
        _cache_key = (_early_cache_key(stacked, args, skip_steps)
                      if _early_cache_usable(args, _diag_dir) else None)
        _cached = _early_cache_load(_cache_key, args, _diag_dir)
        if _cached is not None:
            stacked, pp_star_mask, _pp_sources, _bg_excl_mask = _cached
        else:
            stacked, pp_star_mask, _pp_sources, _bg_excl_mask = _postprocess_early(
                stacked, args, final, skip_steps, _diag_dir, _diag_counter)
            _early_cache_save(_cache_key, stacked, pp_star_mask, _pp_sources, _bg_excl_mask,
                              args, _diag_dir)
        if snaps is not None:
            snaps.reset()
            snaps.early = tuple(_copy_state(x) for x in (pp_star_mask, _pp_sources, _bg_excl_mask))
            snaps.record('start', stacked, None, None, force=True)

    # Denoisers below see only the starless layer when --starless-process is on:
    # with no stars in it they need no star mask (nothing to protect, no halo
    # to leak into a background estimate), and the stars layer is added back
    # untouched after the last denoiser.
    if _ff == 'start':
        stacked, _, _ns = snaps.load('start')
        _restore_noise_scale(args, _ns)
        _ff = None
    _dn_starless, _dn_stars = _split_starless(stacked, _pp_sources, final, args, _split_sky)
    if _dn_starless is not None:
        safe_print("\n  Starless processing: denoising the starless layer only")
        stacked = _dn_starless
        _dn_mask = None
    else:
        _dn_mask = pp_star_mask

    def _at(name: str, enabled: bool) -> bool:
        """Called at the top of every resumable step, before its own test: False while
        fast-forwarding to a snapshot; at the target, loads it; otherwise records the
        state the step starts from (when the step is enabled, so it can be toggled)."""
        nonlocal stacked, _dn_stars, _ff
        check_cancel(_cancel_event, "cancelled during Phase 4")
        if _ff is not None:
            if name != _ff:
                return False
            stacked, _dn_stars, _ns2 = snaps.load(name)
            _restore_noise_scale(args, _ns2)
            _ff = None
        elif snaps is not None and enabled:
            snaps.record(name, stacked, _dn_stars, getattr(args, '_preview_noise_scale', None))
        return True

    # 6. Bilateral denoising
    if (_at('bilateral', bool(getattr(args, 'denoise_bilateral', False)))
            and getattr(args, 'denoise_bilateral', False) and 'bilateral' not in skip_steps):
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_bilateral_denoise')
        bil_sigma_color = getattr(args, 'denoise_bilateral_sigma_color', None)
        bil_sigma_space = getattr(args, 'denoise_bilateral_sigma_space', 3.0)
        sc_str = f"{bil_sigma_color:.2f}" if bil_sigma_color is not None else "auto"
        print(f"\n  Applying bilateral denoising "
              f"(sigma_color={sc_str}, sigma_space={bil_sigma_space:.1f})...")
        bil_start = time.time()
        stacked = bilateral_denoise(stacked, sigma_color=bil_sigma_color,
                                    sigma_space=bil_sigma_space)
        safe_print(f"  ✓ Bilateral denoise ({format_time(time.time() - bil_start)})")
        stacked = _sanitize(stacked, "bilateral denoising")

    # 6.6. ACDNR denoising
    if (_at('acdnr', bool(getattr(args, 'denoise_acdnr', False)))
            and getattr(args, 'denoise_acdnr', False) and 'acdnr' not in skip_steps):
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_acdnr_denoise')
        acdnr_sigma = getattr(args, 'denoise_acdnr_sigma', 1.5)
        acdnr_k = getattr(args, 'denoise_acdnr_k', 3.0)
        acdnr_chroma = getattr(args, 'denoise_chroma_boost', 2.0)
        print(f"\n  Applying ACDNR denoising "
              f"(sigma={acdnr_sigma:.1f}, k={acdnr_k:.1f}, chroma={acdnr_chroma:.1f})...")
        acdnr_start = time.time()
        stacked = acdnr_denoise(stacked, smoothing_sigma=acdnr_sigma, contrast_k=acdnr_k,
                                chroma_factor=acdnr_chroma, star_mask=_dn_mask)
        safe_print(f"  ✓ ACDNR denoise ({format_time(time.time() - acdnr_start)})")

    # 6.7b. Directional (curvelet/shearlet-inspired) adaptive wavelet denoising
    if (_at('wavelet', bool(getattr(args, 'denoise_curvelet', False)))
            and getattr(args, 'denoise_curvelet', False)
            and not ({'wavelet', 'curvelet'} & skip_steps)):
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_curvelet_denoise')
        curv_chroma = getattr(args, 'denoise_chroma_boost', 2.0)
        curv_protect = getattr(args, 'directional_protect_strength', 0.6)
        print(f"\n  Applying directional (curvelet-inspired) wavelet denoising "
              f"(protect_strength={curv_protect:.2f}, chroma={curv_chroma:.1f})...")
        curv_start = time.time()
        _rel = _noise_rel_map(args, stacked)
        if _rel is not None:
            stacked, _ped = noise_flatten(stacked, _rel)
        stacked = directional_wavelet_denoise(
            stacked, chroma_factor=curv_chroma, star_mask=_dn_mask,
            protect_strength=curv_protect,
            variance_stabilize=getattr(args, 'variance_stabilize', False),
            cycle_spins=int(getattr(args, 'wavelet_cycle_spins', 1)))
        if _rel is not None:
            stacked = noise_restore(stacked, _rel, _ped)
        safe_print(f"  ✓ Directional wavelet denoise ({format_time(time.time() - curv_start)})")

    # 6.7c. Learned Noise2Noise denoiser, or the learned deconvolver (--deconvolve nn: the
    # same network trained on seeing pairs, so it also denoises; src/nn_denoise.py)
    _nn_deconv = getattr(args, 'deconvolve_nn', False) and 'deconvolve' not in skip_steps
    _survey = _nn_deconv and bool(getattr(args, 'deconvolve_survey', False))
    if (_at('nn', bool(getattr(args, 'deconvolve_nn', False) or getattr(args, 'denoise_nn', False)))
            and (_nn_deconv or getattr(args, 'denoise_nn', False)) and 'nn' not in skip_steps):
        from src.nn_denoise import DECONV_MODEL_PATH, TRAIN_FWHM_RANGE, model_available, nn_denoise
        _nn_path = DECONV_MODEL_PATH if _nn_deconv else None
        _nn_flag = '--deconvolve nn' if _nn_deconv else '--denoiser nn'
        if not model_available(_nn_path):
            safe_print(f"\n  WARNING: {_nn_flag}: model file "
                       f"src/data/{'nn_deconv' if _nn_deconv else 'nn_denoise'}.npz is missing; skipping")
        else:
            _diag_save(stacked, _diag_dir, _diag_counter,
                       'before_nn_deconvolve' if _nn_deconv else 'before_nn_denoise')
            _rel = _noise_rel_map(args, stacked)     # shallow rims: flatten the noise first
            if _rel is not None:
                stacked, _ped = noise_flatten(stacked, _rel)
            # the restore's significance gate (nn_denoise.restore_gate). Not under the survey
            # fusion (trained on the ungated deconvolver) or --nn-uncertainty (calibrated on it).
            _gate_cfg = bool(getattr(args, 'nn_restore_gate', True))
            if _gate_cfg and _nn_deconv and getattr(args, 'nn_uncertainty', False):
                _gate_cfg = False
                safe_print("    nn_restore_gate off: --nn-uncertainty is calibrated on the ungated restore")
            _gate = _gate_cfg and not _survey
            nn_strength = float(getattr(args, 'nn_denoise_strength', 1.0))
            nn_restore = float(getattr(args, 'nn_deconv_restore_sigma' if _nn_deconv
                                       else 'nn_restore_sigma', 4.0))
            # nn_deconv_blend < 1 mixes in the nn denoiser's output: the deconvolver leaves
            # more sky noise than the denoiser, which costs faint contrast on galaxies.
            from src.auto_settings import NN_DECONV_DEFAULT_BLEND
            _blend_arg = getattr(args, 'nn_deconv_blend', None)
            _blend = float(np.clip(_blend_arg if _blend_arg is not None else NN_DECONV_DEFAULT_BLEND, 0.0, 1.0)) if _nn_deconv else 1.0
            # (the survey fusion is not blended; the blend applies only if it falls back)
            _blend_msg = (f", blend={_blend:.2f}{' if the survey fusion falls back' if _survey else ''}"
                          if _blend < 1.0 else "")
            safe_print(f"\n  Applying neural-network {'deconvolution' if _nn_deconv else 'denoising'} "
                       f"(strength={nn_strength:.2f}{_blend_msg})...")
            nn_start = time.time()
            from src.io_fits import _sky_stats
            _sig_before = _sky_stats(luminance(stacked))[1]
            _pre_nn = stacked
            # the deconvolver was trained on one pixel scale: resample stars outside its
            # trained FWHM range (the denoiser is scale-tolerant and is left alone)
            _fwhm_range = (TRAIN_FWHM_RANGE if _nn_deconv
                           and getattr(args, 'nn_scale_normalise', True) else None)
            # The blend's denoiser pass reads the same input and shares nothing with the
            # deconvolver, so the two run side by side: each has single-threaded stretches
            # (normalise, resample, tile glue) the other fills. Same arrays, bit-identical
            # to running them one after the other.
            _den_pool = _den_fut = None
            args._survey_fusion = None
            if _blend < 1.0 and not _survey:
                from concurrent.futures import ThreadPoolExecutor
                _den_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='nn-denoise')
                _den_fut = _den_pool.submit(
                    nn_denoise, _pre_nn, strength=nn_strength,
                    restore_sigma=float(getattr(args, 'nn_restore_sigma', 4.0)),
                    restore_gate_on=_gate)
            try:
                stacked = nn_denoise(stacked, strength=nn_strength, model_path=_nn_path,
                                     restore_sigma=nn_restore, fwhm_range=_fwhm_range,
                                     star_restore_frac=float(getattr(args, 'nn_deconv_star_restore_frac', 0.4))
                                     if _nn_deconv else 0.0, restore_gate_on=_gate)
                _den = _den_fut.result() if _den_fut is not None else None
            finally:
                if _den_pool is not None:
                    _den_pool.shutdown(wait=True)
            _fused = False
            if _survey:
                # --deconvolve survey: the field's Pan-STARRS image as a prior, the deconvolver's
                # output for its gaps and saturated cores; not blended with the denoiser
                from src import survey_fusion
                _sv_start = time.time()
                _sv_out, _sv_note = survey_fusion.run(_pre_nn, stacked, args)
                if _sv_out is not None:
                    stacked, _fused = _sv_out, True
                    safe_print(f"    Survey fusion (Pan-STARRS prior): {_sv_note} "
                               f"({format_time(time.time() - _sv_start)})")
                else:
                    safe_print(f"    Survey fusion not applied: {_sv_note}; "
                               "kept the learned deconvolver's output")
                    if _blend < 1.0:
                        _den = nn_denoise(_pre_nn, strength=nn_strength,
                                          restore_sigma=float(getattr(args, 'nn_restore_sigma', 4.0)),
                                          restore_gate_on=_gate_cfg)
            if _den is not None:
                # on a galaxy's own light away from stars a smaller share of the deconvolver
                # and its colour smoothed (src/galaxy_arms.py); stars and sky as blended
                _obj_blend = getattr(args, 'nn_deconv_object_blend', None)
                _obj_chroma = bool(getattr(args, 'nn_object_chroma_nr', False))
                if _obj_blend is not None:
                    _obj_blend = float(np.clip(_obj_blend, 0.0, 1.0))
                if _obj_blend is not None or _obj_chroma:
                    from src.galaxy_arms import soften
                    stacked, _arms = soften(stacked, _den, _blend, _obj_blend, _pp_sources,
                                            _stack_fwhm(_pre_nn, _pp_sources, final), _obj_chroma)
                    if _arms is None:
                        safe_print("    Galaxy light: none found away from the stars -- plain blend")
                    else:
                        safe_print(f"    Galaxy light ({100 * _arms['object_px']:.1f}% of the frame): "
                                   + (f"blend={_obj_blend:.2f}" if _obj_blend is not None else "same blend")
                                   + (", colour smoothed" if _obj_chroma else ""))
                else:
                    stacked = (np.float32(_blend) * stacked + np.float32(1.0 - _blend) * _den).astype(np.float32)
                del _den
            if _nn_deconv and getattr(args, 'nn_uncertainty', False):
                if _fused:
                    safe_print("    --nn-uncertainty: calibrated for the learned deconvolver, "
                               "not the survey fusion -- skipped")
                else:
                    _write_nn_uncertainty(args, _pre_nn, stacked, _blend, _rel)
            # what the network leaves of the noise is mostly 4-32 px blotches (src/sky_mottle.py).
            # Not under --nn-uncertainty (its map is calibrated on the network's own output) or
            # the survey fusion (not measured there).
            if (getattr(args, 'nn_sky_smooth', True) and nn_strength > 0 and not _fused
                    and not (_nn_deconv and getattr(args, 'nn_uncertainty', False))):
                from src.sky_mottle import smooth_sky
                _sm_start = time.time()
                stacked, _sm = smooth_sky(_pre_nn, stacked)
                if _sm is None:
                    safe_print("    Sky smoothing: too little empty sky to measure -- skipped")
                else:
                    safe_print("    Sky smoothing: kept "
                               + "/".join(f"{100 * g:.0f}" for g in _sm['luminance'])
                               + "% of the brightness and "
                               + "/".join(f"{50 * (r + b):.0f}" for r, b in zip(_sm['red'], _sm['blue']))
                               + "% of the colour fluctuations at 1/2/4/8/16 px and up "
                               f"({format_time(time.time() - _sm_start)})")
            del _pre_nn
            if _nn_deconv and getattr(args, 'nn_tilt_equalise', False) and _fused:
                safe_print("    --nn-local-optics: not applied over the survey fusion")
            elif _nn_deconv and getattr(args, 'nn_tilt_equalise', False):
                # The stars are wider along one sensor axis (a tilted PSF, 12-55% on every Origin
                # stack measured); the deconvolver flattens part of it. A second pass per strip,
                # stronger where the stars are wider (src/psf_field.py).
                from src.background import _pixel_noise_sigma
                from src.psf_field import equalise_tilt

                def _second_pass(seg, strength):
                    return nn_denoise(seg, strength=strength, model_path=_nn_path,
                                      restore_sigma=nn_restore, fwhm_range=_fwhm_range,
                                      star_restore_frac=float(getattr(args, 'nn_deconv_star_restore_frac', 0.4)),
                                      restore_gate_on=_gate)
                _eq_start = time.time()
                stacked, _eq = equalise_tilt(stacked, _second_pass,
                                             float(_pixel_noise_sigma(luminance(stacked).astype(np.float32))))
                if _eq is None:
                    safe_print("    PSF tilt equalisation: stars not tilted enough (or too few measured) -- skipped")
                else:
                    safe_print(f"    PSF tilt equalisation along {_eq['axis']}: strip FWHM {_eq['strip_fwhm']} "
                               f"-> {_eq['target']} px, blends {_eq['blends']} "
                               f"({format_time(time.time() - _eq_start)})")
            if _rel is not None:
                stacked = noise_restore(stacked, _rel, _ped)
            # The preview stretch is solved from the sky noise; keep it at the noise the
            # image had before this step, or it would stretch ~10x harder.
            _sig_after = _sky_stats(luminance(stacked))[1]
            args._preview_noise_scale = (_sig_before / _sig_after
                                         if _sig_after > 0 and _sig_before > _sig_after else 1.0)
            safe_print(f"  ✓ NN {'deconvolution' if _nn_deconv else 'denoise'} "
                       f"({format_time(time.time() - nn_start)})")
            stacked = _sanitize(stacked, "nn deconvolution" if _nn_deconv else "nn denoising")

    # 6.8. Anisotropic diffusion (Perona-Malik)
    if (_at('aniso', bool(getattr(args, 'denoise_aniso', False)))
            and getattr(args, 'denoise_aniso', False) and 'aniso' not in skip_steps):
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_aniso_denoise')
        aniso_iters = getattr(args, 'aniso_iterations', 20)
        aniso_kappa = _aniso_kappa(stacked, getattr(args, 'aniso_kappa_sigma', None))
        aniso_gamma = getattr(args, 'aniso_gamma', 0.1)
        aniso_opt = getattr(args, 'aniso_option', 1)
        safe_print(f"\n  Applying anisotropic diffusion "
                  f"(iters={aniso_iters}, κ={aniso_kappa:.1f}, γ={aniso_gamma:.2f})...")
        aniso_start = time.time()
        stacked = anisotropic_diffusion(stacked, iterations=aniso_iters,
                                        kappa=aniso_kappa, gamma=aniso_gamma,
                                        option=aniso_opt, star_mask=_dn_mask)
        safe_print(f"  ✓ Anisotropic diffusion ({format_time(time.time() - aniso_start)})")
        stacked = _sanitize(stacked, "anisotropic diffusion")

    if _dn_stars is not None and _ff is None:
        stacked = _sanitize(stacked + _dn_stars, "starless recombine (denoise)")
        _dn_stars = None

    # 6.9. SCNR (Subtractive Chromatic Noise Reduction)
    _scnr_on = bool(getattr(args, 'scnr', False)) and not _mono
    if _mono and getattr(args, 'scnr', False):
        safe_print("\n  SCNR: mono stack -- skipped")
    if (_at('scnr', _scnr_on)
            and _scnr_on and 'scnr' not in skip_steps):
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_scnr')
        scnr_amount = getattr(args, 'scnr_amount', 1.0)
        scnr_target = getattr(args, 'scnr_target', 'green')
        print(f"\n  Applying SCNR ({scnr_target} channel, amount={scnr_amount:.2f})...")
        scnr_start = time.time()
        stacked = scnr(stacked, amount=scnr_amount, target=scnr_target)
        safe_print(f"  ✓ SCNR ({format_time(time.time() - scnr_start)})")

    # 6.95. Photometric color calibration
    # The gray-locus step makes the *median* star neutral; once the linear
    # stack was calibrated against Gaia (a G2V star white), it would only
    # pull that back toward the field's median colour.
    _pc_ok = _at('photo_cal', bool(getattr(args, 'photometric_calibration', False)) and not _mono)
    if _mono and getattr(args, 'photometric_calibration', False):
        safe_print("\n  Gray-locus colour calibration: mono stack -- skipped")
    elif _pc_ok and getattr(args, '_colcal_scales', None) and getattr(args, 'photometric_calibration', False):
        safe_print("\n  Gray-locus colour calibration skipped: colour already "
                   "calibrated against Gaia")
    elif _pc_ok and getattr(args, 'photometric_calibration', False) and 'photo_cal' not in skip_steps:
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_photo_cal')
        print("\n  Applying photometric color calibration (gray-locus method)...")
        pc_start = time.time()
        _pc_info: dict = {}
        stacked, _pc_scales = photometric_color_calibrate(
            stacked, _pp_sources, verbose=args.verbose, info=_pc_info)
        if _pc_scales is not None:
            safe_print(f"  ✓ Photometric calibration "
                       f"(R×{_pc_scales[0]:.3f} G×{_pc_scales[1]:.3f} B×{_pc_scales[2]:.3f}, "
                       f"{format_time(time.time() - pc_start)})")
            if _pc_info.get('clamp_note'):
                safe_print(f"  ⚠ Photometric calibration: {_pc_info['clamp_note']}")
        else:
            safe_print("  ⚠ Photometric calibration skipped (insufficient stars)")
        stacked = _sanitize(stacked, "photometric calibration")

    # 7. Deconvolution (RL, blind PSF, or TV)
    if (_at('deconvolve', bool(getattr(args, 'deconvolve', False)))
            and getattr(args, 'deconvolve', False) and 'deconvolve' not in skip_steps):
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_deconvolve')
        rl_iters = getattr(args, 'deconvolve_iterations', Config.RL_DEFAULT_ITERATIONS)
        rl_fwhm_override = getattr(args, 'deconvolve_fwhm', None)
        rl_model = getattr(args, 'deconvolve_psf_model', 'moffat')
        use_blind_psf = getattr(args, 'deconvolve_blind_psf', False)
        use_tv = getattr(args, 'deconvolve_tv', False)
        tv_lambda = getattr(args, 'tv_lambda', None) or Config.TV_LAMBDA
        tv_iters = getattr(args, 'tv_iterations', None) or Config.TV_ITERATIONS
        use_sparse = getattr(args, 'deconvolve_sparse', False)
        sparse_lambda = getattr(args, 'deconvolve_sparse_lambda', None) or 0.01
        psf = None
        psf_fwhm = 0.0

        if rl_fwhm_override is not None:
            psf = make_synthetic_psf(rl_fwhm_override, model=rl_model)
            psf_fwhm = float(rl_fwhm_override)
            safe_print(f"\n  Deconvolution: synthetic PSF FWHM={rl_fwhm_override:.2f}px...")
        elif use_blind_psf and _pp_sources is not None and len(_pp_sources) > 0:
            safe_print("\n  Estimating PSF (blind star-stacking, no model fitting)...")
            psf, psf_fwhm = estimate_psf_blind(stacked, _pp_sources)
            if psf is not None:
                safe_print(f"    Blind PSF FWHM ≈ {psf_fwhm:.2f} px")
            else:
                safe_print("    Blind PSF estimation failed — skipping deconvolution")
        elif _pp_sources is not None and len(_pp_sources) > 0:
            safe_print(f"\n  Estimating PSF from star profiles ({rl_model} model)...")
            psf, psf_fwhm = estimate_psf(stacked, _pp_sources, model=rl_model)
            if psf is not None:
                safe_print(f"    PSF FWHM: {psf_fwhm:.2f} px")
            else:
                safe_print("    PSF estimation failed — skipping deconvolution")
        else:
            safe_print("\n  No star detections for PSF — use --deconvolve-fwhm to specify")

        if psf is not None:
            # pp_star_mask (fwhm=4.0) only protects star cores from denoising.
            # Deconvolution ringing/staircasing extends out to ~PSF half-size,
            # so bright compact sources (saturated stars, galaxy nuclei) need a
            # wider protection radius here to avoid visible box/ring artefacts.
            # Richardson-Lucy rings a dark moat around every bright point source.
            # A brightness-normalised Gaussian mask (generate_star_mask) barely
            # protects faint stars — their normalised peak is far below 1 — so
            # they ring. Build a flat-topped protection mask instead: mark every
            # star centroid AND every saturated/flat-topped pixel the finder
            # misses, dilate over the whole ringing zone (~PSF radius) so the
            # protection is 1.0 across each star's core and moat regardless of
            # brightness, then feather the outer edge so the blend has no seam.
            _H_dm, _W_dm = stacked.shape[:2]
            _pts = np.zeros((_H_dm, _W_dm), dtype=bool)
            if _pp_sources is not None and len(_pp_sources) > 0:
                _ys = np.round(np.asarray(_pp_sources['ycentroid'],
                                          dtype=np.float64)).astype(int)
                _xs = np.round(np.asarray(_pp_sources['xcentroid'],
                                          dtype=np.float64)).astype(int)
                _ok = ((_ys >= 0) & (_ys < _H_dm) & (_xs >= 0) & (_xs < _W_dm))
                _pts[_ys[_ok], _xs[_ok]] = True
            _dl = luminance(stacked)
            _hi = float(np.percentile(_dl, 99.7))
            if _hi > 0:
                _pts |= (_dl >= _hi)
            if _pts.any():
                # Ring radius scales with source brightness (brighter stars push
                # flux further out), so protect generously — out to a full PSF
                # box — and feather well beyond. Deconvolution then only sharpens
                # the star-free extended structure (galaxy arms), which is where
                # it helps and where it does not ring.
                #
                # Sized off psf_fwhm (not just the PSF array's fixed side length):
                # a parametric Moffat/Gaussian fit and an empirical blind-stacked
                # PSF both come back as the same Config.RL_PSF_SIZE array, but the
                # blind estimate can have much broader wings (real seeing/tracking
                # spread, not an idealised model) -- its ringing extends well past
                # a radius sized only for the narrower parametric case, leaving a
                # visible dark moat around every star. 5x FWHM covers the ringing
                # zone for both; the array-size floor keeps prior behaviour as a
                # minimum.
                _ring_r = max(4, int(float(psf.shape[0])), int(np.ceil(psf_fwhm * 5.0)))
                _core = ndimage.binary_dilation(_pts, iterations=_ring_r)
                deconv_mask = _gaussian_blur(
                    _core.astype(np.float32),
                    max(3.0, float(_ring_r) * 0.45))
                _dmx = float(deconv_mask.max())
                if _dmx > 0:
                    deconv_mask /= _dmx
                np.clip(deconv_mask, 0.0, 1.0, out=deconv_mask)
            else:
                deconv_mask = pp_star_mask

            # --starless-process: deconvolve only the starless layer. The
            # protection mask above exists because RL rings a dark moat around
            # every star, and it dilates ~5x FWHM around each one -- on a
            # galaxy in a rich star field that covers much of the galaxy, so
            # exactly the structure deconvolution is for goes unsharpened. With
            # the stars taken out there is nothing to ring, so no mask is
            # needed and the whole layer is sharpened. (The spatially-variant
            # path needs star positions in the image, so it keeps the old way.)
            _dc_stars = None
            if (getattr(args, 'starless_process', False)
                    and not getattr(args, 'deconvolve_svpsf', False)):
                _dc_starless, _dc_stars = _split_starless(stacked, _pp_sources, final, args)
                if _dc_starless is not None:
                    safe_print("  Starless processing: deconvolving the starless layer "
                               "(no star-ringing mask needed)")
                    stacked = _dc_starless
                    deconv_mask = None

            deconv_start = time.time()
            if getattr(args, 'deconvolve_svpsf', False) and _pp_sources is not None:
                from src.psf_deconvolution import richardson_lucy_svpsf
                _svn = int(getattr(args, 'deconvolve_sv_tiles', 3))
                safe_print(f"  Spatially-variant Richardson-Lucy "
                           f"({_svn}x{_svn} field tiles, iters={rl_iters})...")
                stacked = richardson_lucy_svpsf(stacked, _pp_sources,
                                                iterations=rl_iters, n_tiles=_svn,
                                                model=rl_model, star_mask=deconv_mask,
                                                verbose=args.verbose)
                safe_print(f"  ✓ SV-PSF deconvolution "
                           f"({format_time(time.time() - deconv_start)})")
            elif use_tv:
                safe_print(f"  Total Variation deconvolution "
                           f"(λ={tv_lambda:.4f}, iters={tv_iters})...")
                stacked = tv_regularized_deconvolve(stacked, psf,
                                                     iterations=tv_iters,
                                                     lambda_tv=tv_lambda,
                                                     star_mask=deconv_mask)
                safe_print(f"  ✓ TV deconvolution ({format_time(time.time() - deconv_start)})")
            elif use_sparse:
                safe_print(f"  Sparse wavelet-domain (FISTA) deconvolution "
                           f"(λ={sparse_lambda:.4f}, iters={tv_iters})...")
                stacked = sparse_wavelet_deconvolve(stacked, psf,
                                                    iterations=tv_iters,
                                                    lam=sparse_lambda,
                                                    star_mask=deconv_mask)
                safe_print(f"  ✓ Sparse deconvolution ({format_time(time.time() - deconv_start)})")
            else:
                _kernel, _rl_mask = psf, deconv_mask
                _ratio = getattr(args, 'deconvolve_target_ratio', None)
                if _ratio and psf_fwhm > 0:
                    # deconvolve to a narrower PSF, not to a point: no ringing to mask out, so only
                    # clipped cores are protected (psf_deconvolution.relative_kernel)
                    try:
                        _tfwhm = float(_ratio) * psf_fwhm
                        _kernel = relative_kernel(psf, _tfwhm)
                        _rl_mask = clipped_core_mask(luminance(stacked), 2.0 * psf_fwhm)
                        safe_print(f"  Relative-kernel Richardson-Lucy (iters={rl_iters}, "
                                   f"{psf_fwhm:.2f} -> {_tfwhm:.2f} px target PSF)...")
                    except ValueError as _rke:
                        safe_print(f"  Relative kernel not used ({_rke}); plain Richardson-Lucy")
                        _kernel, _rl_mask = psf, deconv_mask
                else:
                    safe_print(f"  Richardson-Lucy deconvolution (iters={rl_iters})...")
                _rl_before = stacked if args.verbose else None
                stacked = richardson_lucy_deconvolve(stacked, _kernel, iterations=rl_iters,
                                                      star_mask=_rl_mask)
                if _rl_before is not None:
                    _res = deconvolution_residual(_rl_before, stacked, _kernel,
                                                  _sky_stats(luminance(_rl_before))[1])
                    safe_print(f"    consistency (kernel * result vs input, chi-square per pixel): "
                               f"sky {_res['chi2_sky']:.2f}, stars {_res['chi2_bright']:.2f}")
                    del _rl_before
                safe_print(f"  ✓ Richardson-Lucy deconvolution "
                           f"({format_time(time.time() - deconv_start)})")
            if _dc_stars is not None:
                stacked = stacked + _dc_stars
            stacked = _sanitize(stacked, "deconvolution")

    # 8. Star reduction: narrow each star's profile (shrink_stars). This used
    # to blend star cores toward a blurred copy (reduce_stars), which lowers
    # the peak but widens the star -- the opposite of reducing it.
    if (_at('star_reduce', bool(getattr(args, 'star_reduce', False)))
            and getattr(args, 'star_reduce', False) and 'star_reduce' not in skip_steps):
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_star_reduce')
        sr_factor = float(getattr(args, 'star_reduce_factor', 0.4))
        sr_fwhm = _stack_fwhm(stacked, _pp_sources, final)
        print(f"\n  Applying star reduction (amount={sr_factor:.2f}, "
              f"FWHM {sr_fwhm:.1f} px -> ~{sr_fwhm / np.sqrt(1.0 + sr_factor):.1f})...")
        sr_start = time.time()
        stacked = shrink_stars(stacked, _pp_sources, sr_fwhm, amount=sr_factor)
        safe_print(f"  ✓ Star reduction ({format_time(time.time() - sr_start)})")

    # 9. Multiscale local contrast enhancement
    if (_at('local_contrast', bool(getattr(args, 'local_contrast', False)))
            and getattr(args, 'local_contrast', False) and 'local_contrast' not in skip_steps):
        _diag_save(stacked, _diag_dir, _diag_counter, 'before_local_contrast')
        lc_strength = float(getattr(args, 'local_contrast_strength', 0.7))
        lc_fwhm = _stack_fwhm(stacked, _pp_sources, final)
        print(f"\n  Applying multiscale local contrast enhancement "
              f"(strength={lc_strength:.2f}, FWHM={lc_fwhm:.1f} px, "
              f"base scales=2/12/40 px)...")
        lc_start = time.time()
        _lc_starless, _lc_stars = _split_starless(stacked, _pp_sources, final, args)
        if _lc_starless is not None:
            # No stars in the layer: no core protection needed and no stellar
            # flux to clip out of the detail source, so the collar guard is off.
            stacked = multiscale_local_contrast(_lc_starless, strength=lc_strength,
                                                star_mask=None,
                                                detail_clip_percentile=None,
                                                scale_fwhm=lc_fwhm)
            stacked = stacked + _lc_stars
        else:
            stacked = multiscale_local_contrast(stacked, strength=lc_strength,
                                                star_mask=pp_star_mask,
                                                scale_fwhm=lc_fwhm)
        safe_print(f"  ✓ Local contrast enhancement ({format_time(time.time() - lc_start)})")

    # 11. Comet: radial renormalization (reveals jets by flattening coma gradient)
    if (_ff is None and getattr(args, 'comet_mode', False)
            and getattr(args, 'comet_radial_renorm', False)
            and 'comet_radial_renorm' not in skip_steps):
        print("\n  Applying comet radial renormalization...")
        _rr_start = time.time()
        try:
            from src.registration import find_comet_centroid
            _rr_lum = luminance(stacked)
            _rr_cy, _rr_cx = find_comet_centroid(_rr_lum)
            renormed = radial_renormalize(stacked, _rr_cy, _rr_cx)
            # Save as sidecar FITS
            _output_path_rr = getattr(args, 'output', None)
            if _output_path_rr:
                _save_sidecar_fits(renormed, _output_path_rr, '_comet_renorm')
            safe_print(f"  ✓ Comet radial renormalization ({format_time(time.time() - _rr_start)})")
        except Exception as _rre:
            safe_print(f"  WARNING: radial renormalization failed: {_rre}")

    # 12. Comet: Larson-Sekanina rotational difference filter (reveals jet structure)
    if (_ff is None and getattr(args, 'comet_mode', False)
            and getattr(args, 'comet_larson_sekanina', False)
            and 'comet_larson_sekanina' not in skip_steps):
        ls_rot = float(getattr(args, 'comet_ls_rotation', 15.0))
        print(f"\n  Applying Larson-Sekanina filter (rotation={ls_rot:.1f} deg)...")
        _ls_start = time.time()
        try:
            from src.registration import find_comet_centroid
            _ls_lum = luminance(stacked)
            _ls_cy, _ls_cx = find_comet_centroid(_ls_lum)
            ls_img = larson_sekanina(stacked, _ls_cy, _ls_cx, rotation_deg=ls_rot)
            # Save as sidecar FITS
            _output_path_ls = getattr(args, 'output', None)
            if _output_path_ls:
                _save_sidecar_fits(ls_img, _output_path_ls, '_comet_ls')
            safe_print(f"  ✓ Larson-Sekanina filter ({format_time(time.time() - _ls_start)})")
        except Exception as _lse:
            safe_print(f"  WARNING: Larson-Sekanina filter failed: {_lse}")

    # Final sky flattening + neutralisation. Runs last so nothing (photometric
    # calibration, deconvolution) can re-introduce a cast afterwards. Two parts:
    #   1. Per-channel large-scale background flattening over MASKED sky —
    #      removes residual low-frequency luminance gradient AND the colour
    #      blotches (walking chroma noise) that a global offset cannot touch.
    #      Only the smooth sky model is subtracted, so stars/galaxy structure
    #      (high frequency) is untouched; bright objects are masked out of the
    #      model and interpolated across, exactly like background extraction.
    #   2. Equalise the per-channel floors to a common target (neutral grey).
    # Add-only final lift keeps every pixel non-negative (no new clipped holes).
    if (_at('sky_neutralize', bool(args.background_extraction))
            and args.background_extraction and 'sky_neutralize' not in skip_steps):
        # Sky mask: exclude stars AND extended emission from the model, via
        # the same emission-mask logic DBE uses (src/background.py) --
        # not a fixed brightness percentile. A percentile-only mask (e.g.
        # "anything below the 80th percentile is sky") misclassifies large,
        # only-modestly-brighter-than-sky diffuse nebulosity as background
        # once it covers much more than ~20% of the frame, and this step
        # would then flatten the nebula's own glow away as if it were a
        # gradient -- this being the *last* step in the chain, with nothing
        # after it to restore what got subtracted. Reusing DBE's emission
        # mask (already fixed for exactly this failure mode) keeps this
        # step consistent with it instead of re-introducing the same bug
        # through an independent, cruder mask.
        # With a survey reference (dbe_halpha_reference and its siblings) only the channels' levels
        # are matched, measured without that light: a sky surface here removed what background
        # extraction had kept (up to all of it on the Horsehead). Fitted anew on this image: the
        # steps between scale the channels, and a resumed or cached run needs no model carried along.
        _sn_ref = (_halpha_reference_model(stacked, args, "final sky flatten")
                   if (getattr(args, 'dbe_halpha_reference', False)
                       or getattr(args, 'dbe_dust_reference', False)
                       or getattr(args, 'dbe_narrowband_reference', False))
                   else None)
        _skym, _, _, _ = _dbe_prepare_emission_mask(
            stacked if _sn_ref is None else stacked - _sn_ref,
            pp_star_mask, _bg_excl_mask, False, "Sky neutralize",
            diffuse_threshold_sigma=_diffuse_rule(_sn_ref))
        _skym = 1.0 - _skym
        if 'edge_bands' not in skip_steps:
            # Localised edge strips are far narrower than the smoothing below.
            if _sn_ref is None:
                stacked = remove_edge_bands(stacked, _skym, verbose=args.verbose)
            else:
                stacked = remove_edge_bands(stacked - _sn_ref, _skym,
                                            verbose=args.verbose) + _sn_ref
        _sig_sn = max(64.0, float(min(stacked.shape[:2])) / 8.0)
        _den = gaussian_filter_ds(_skym, sigma=_sig_sn) if _sn_ref is None else None
        _gm = []
        for c in range(3):
            _ch = stacked[:, :, c]
            _cmed = float(np.median(_ch if _sn_ref is None else _ch - _sn_ref[:, :, c]))
            _gm.append(_cmed)
            if _sn_ref is not None:    # only the levels below: the broad light stays the picture's own
                continue
            _num = gaussian_filter_ds(_ch * _skym, sigma=_sig_sn)
            _model = _num / (_den + 1e-6)          # smooth sky level per pixel
            stacked[:, :, c] = _ch - (_model - _cmed)   # subtract deviation only
        # Equalise floors to a common neutral target (add-only).
        _target = max(_gm)
        for c in range(3):
            _add = _target - _gm[c]
            if _add > 0:
                stacked[:, :, c] += np.float32(_add)
        np.clip(stacked, 0.0, None, out=stacked)
        if _sn_ref is not None:
            from src.io_fits import survey_sky_ref
            args._preview_sky_ref = survey_sky_ref(stacked, _sn_ref)
            del _sn_ref
        safe_print(f"  ✓ Sky flattened + neutralised to grey (floor={_target:.1f}, "
                   f"was R{_gm[0]:.1f} G{_gm[1]:.1f} B{_gm[2]:.1f})")

    # Star removal (starless sidecar) — computed last, on the fully
    # post-processed image, so it reflects the actual final look. Saved as a
    # sidecar rather than replacing the main output: this pipeline's
    # deliverable keeps stars, the starless image is for downstream
    # nebula/background work. Wrapped so a failure here (inpaint blow-up,
    # sidecar write error) can never cost the caller the main stack.
    # The starless picture (``args._starless_final``, post-processed like the main image):
    # save_final_preview writes it as <stem>_starless.jpg and the desktop shows it.
    if _rs_linear is not None:
        try:
            from src import star_n2n
            if star_n2n.model_available():
                safe_print("\n  Removing stars (nn, linear stack)...")
                _rs_start = time.time()
                _nuclei = star_n2n.nuclei_for(_rs_linear, args)
                if _nuclei:
                    safe_print(f"    galaxy nucleus kept at x={_nuclei[0][1]}, y={_nuclei[0][0]}")
                starless, _ = star_n2n.remove_stars_nn(_rs_linear, nuclei=_nuclei)
                starless = _protect_galaxies(_rs_linear, starless, args)
                _rs_linear = starless      # still not None (nn ran); drops the input copy
                _output_path_rs = getattr(args, 'output', None)
                if _output_path_rs:
                    args._starless_linear_path = _save_sidecar_fits(
                        starless, _output_path_rs, '_starless', header=starless_linear_header(args))
                safe_print(f"  ✓ Star removal, nn ({format_time(time.time() - _rs_start)})")
                _rs_start = time.time()
                check_cancel(_cancel_event, "cancelled during Phase 4")
                safe_print("  Post-processing the starless stack for its picture...")
                try:
                    args._starless_final = _postprocess_starless(starless, args, final, stats)
                    safe_print(f"  ✓ Starless picture ({format_time(time.time() - _rs_start)})")
                except RunCancelled:
                    raise
                except Exception as _sp_exc:
                    _log.debug("starless post-processing failed", exc_info=True)
                    safe_print(f"  ⚠ Starless picture failed ({_sp_exc}); the starless FITS "
                               f"is saved -- open it with --from-stack")
            else:
                safe_print("  ⚠ Star removal: nn model not found — falling back to inpaint")
                _rs_linear = None
        except RunCancelled:
            raise
        except Exception as _rs_exc:
            safe_print(f"  ⚠ Star removal (nn) failed ({_rs_exc}) — falling back to inpaint")
            _rs_linear = None
    if (_rs_linear is None and not _replay and getattr(args, 'remove_stars', False)
            and 'remove_stars' not in skip_steps):
        try:
            if _pp_sources is not None and len(_pp_sources) > 0:
                _rs_fwhm = _median_fwhm(final)
                safe_print(f"\n  Removing stars (fwhm={_rs_fwhm:.1f}px)...")
                _rs_start = time.time()
                from src.star_removal import remove_stars
                starless, n_removed = remove_stars(stacked, _pp_sources, _rs_fwhm,
                                                   verbose=args.verbose)
                if n_removed > 0:
                    _output_path_rs = getattr(args, 'output', None)
                    if _output_path_rs:
                        _save_sidecar_fits(starless, _output_path_rs, '_starless')
                    args._starless_final = starless     # already post-processed
                    safe_print(f"  ✓ Star removal ({format_time(time.time() - _rs_start)})")
                else:
                    safe_print("  ⚠ Star removal: no stars removed (mask empty or tripped safety cap)")
            else:
                safe_print("\n  No star detections for star removal — skipping")
        except Exception as _rs_exc:
            safe_print(f"  ⚠ Star removal failed ({_rs_exc}) — main output unaffected")

    if _ff is not None:
        raise RuntimeError(f"Phase 4 snapshot step '{_ff}' was not reached")
    stacked = _sanitize(stacked, "final post-processing")
    return stacked


# ---------------------------------------------------------------------------
# --from-stack: cache of the early Phase 4 steps
# ---------------------------------------------------------------------------
# Background extraction, chroma noise and the sky steps are the slow half of
# Phase 4 and the half a user tweaking denoise/contrast/stretch never changes.
# postprocess_from_stack sets ``args._pp_early_cache`` (a file next to the input
# stack); the result of _postprocess_early is reused when the input stack and
# every args attribute that section reads are unchanged. That attribute list is
# read from _postprocess_early's own source, so it cannot drift as steps change.

def _early_args_read() -> tuple:
    import ast
    import inspect
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(_postprocess_early)))
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'args':
            names.add(n.attr)
        if (isinstance(n, ast.Call) and getattr(n.func, 'id', None) in ('getattr', 'hasattr')
                and len(n.args) >= 2 and isinstance(n.args[0], ast.Name)
                and n.args[0].id == 'args' and isinstance(n.args[1], ast.Constant)):
            names.add(n.args[1].value)
    return tuple(sorted(names))


_EARLY_ARGS: Optional[tuple] = None

# Read by _postprocess_early only to name side files (star-mask sidecar,
# background map, aberration PNG), never for the pixels; the runs that write
# those files do not use the cache (_early_cache_usable). Keyed, every
# --from-stack to a new -o missed the cache (27 s instead of 9 s, Sunflower).
_EARLY_KEY_IGNORE = frozenset({'output'})


def _early_cache_key(stacked: np.ndarray, args, skip_steps: set) -> Optional[str]:
    import hashlib
    global _EARLY_ARGS
    if _EARLY_ARGS is None:
        _EARLY_ARGS = _early_args_read()
    src = getattr(args, 'from_stack', None)
    try:
        st = os.stat(src)
    except (OSError, TypeError):
        return None
    h = hashlib.sha256()
    h.update(f"{os.path.abspath(src)}|{st.st_size}|{st.st_mtime_ns}|{stacked.shape}".encode())
    h.update(repr(sorted(skip_steps)).encode())
    # The pixels as handed to Phase 4, not just the file: --from-stack may
    # change them first (colour calibration of an uncalibrated stack), and a
    # key on the file alone returned the uncalibrated early steps.
    h.update(np.ascontiguousarray(stacked[::7, ::7]).tobytes())
    for name in _EARLY_ARGS:
        if name in _EARLY_KEY_IGNORE:
            continue
        h.update(f"|{name}={getattr(args, name, None)!r}".encode())
    try:
        from src.utils import read_version
        h.update(str(read_version()).encode())
    except Exception:
        _log.debug("_early_cache_key: ignored error", exc_info=True)
    return h.hexdigest()


def _early_cache_usable(args, _diag_dir) -> bool:
    # these write files from inside the early steps, which a cache hit would skip
    return (bool(getattr(args, '_pp_early_cache', None)) and _diag_dir is None
            and not getattr(args, 'aberration_report', False)
            and not getattr(args, 'diagnostic', False)
            and not getattr(args, 'export_masks', False)
            and not getattr(args, 'keep_intermediates', False))


def _early_cache_load(key, args, _diag_dir):
    if key is None or not _early_cache_usable(args, _diag_dir):
        return None
    path = args._pp_early_cache
    if not os.path.exists(path):
        return None
    try:
        blob = load_arrays(path)
        if str(blob['key']) != key:
            return None
        safe_print(f"  Phase 4: background/sky steps reused from {os.path.basename(path)} "
                   f"(settings unchanged)")
        return (blob['stacked'], blob.get('star_mask'), blob.get('sources'),
                blob.get('excl_mask'))
    except Exception as e:
        _log.debug("phase-4 early cache unreadable: %s", e)
        return None


def _early_cache_save(key, stacked, star_mask, sources, excl_mask, args, _diag_dir):
    # ``key`` is computed from the *input* pixels, before the early steps
    # change them in place.
    if key is None or not _early_cache_usable(args, _diag_dir):
        return
    try:
        save_arrays(args._pp_early_cache, key=key, stacked=stacked, star_mask=star_mask,
                    sources=sources, excl_mask=excl_mask)
        # up to 2.32 the cache was a pickle; it is never read now, and as large as the stack
        old = os.path.splitext(args._pp_early_cache)[0] + '.pkl'
        if os.path.exists(old):
            os.remove(old)
    except Exception as e:
        _log.debug("phase-4 early cache not written: %s", e)
