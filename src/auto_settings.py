"""Pure-heuristic auto parameter advisor.

No API calls required.  Runs after Phase 1 quality analysis, classifies the
likely target type from per-frame metrics (for display), and applies
processing settings to the args namespace in-place -- continuously blended
across 8 target-type presets by signal-space proximity (_blend_weights /
_apply_dynamic_settings), not a single bucket lookup. See the comment block
above _TYPE_ANCHORS for the design.

Public API
----------
apply_auto_settings(final, args) -> (target_type, label, signals, changes, weights)
    final   : list[FrameInfo]  — accepted frames with .metrics populated
    args    : argparse.Namespace  — modified in-place
    returns : (str, str, dict, list[str], dict[str, float])
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

from src.models import Config
from src.sky_model import _MIN_FIELD_OF_VIEW_DEG
from src.utils import safe_print

if TYPE_CHECKING:
    pass

# ---------------------------------------------------------------------------
# Target type labels
# ---------------------------------------------------------------------------

TARGET_LABELS: Dict[str, str] = {
    'emission_nebula':   'Emission Nebula',
    'galaxy':            'Galaxy',
    'globular_cluster':  'Globular Cluster',
    'planetary_nebula':  'Planetary Nebula',
    'reflection_nebula': 'Reflection Nebula',
    'star_field':        'Star Field',
    'wide_field':        'Wide Field / Milky Way',
    'unknown':           'Unknown / Generic Deep Sky',
}


# ---------------------------------------------------------------------------
# Metric aggregation
# ---------------------------------------------------------------------------

def _aggregate(final: list) -> dict:
    """Compute aggregate statistics across accepted frames."""
    def _med(key: str, default: float = 0.0) -> float:
        vals = [f.metrics.get(key, default) for f in final if f.metrics]
        return float(np.median(vals)) if vals else default

    def _mean(key: str, default: float = 0.0) -> float:
        vals = [f.metrics.get(key, default) for f in final if f.metrics]
        return float(np.mean(vals)) if vals else default

    # Exclude zeros for metrics that are only valid when measured successfully
    def _nz(key: str) -> list:
        return [f.metrics[key] for f in final if f.metrics and f.metrics.get(key, 0.0) > 0]

    fwhm_vals   = _nz('fwhm')
    strehl_vals = _nz('strehl')
    ellip_vals  = _nz('ellipticity')
    return {
        'median_background':  _med('background'),
        'median_noise':       _med('noise'),
        'median_p50':         _med('p50', _med('brightness')),
        'median_p75':         _med('p75'),
        'median_p95':         _med('p95'),
        'mean_star_count':    _mean('star_count'),
        'mean_dynamic_range': _mean('dynamic_range'),
        'mean_snr':           _mean('snr'),
        'mean_fwhm':          float(np.mean(fwhm_vals)) if fwhm_vals else 0.0,
        'mean_strehl':        float(np.mean(strehl_vals)) if strehl_vals else 0.0,
        'mean_dispersion':    _mean('dispersion_px'),
        'n_frames':           len(final),
        'median_ellipticity': float(np.median(ellip_vals)) if ellip_vals else 0.0,
    }


# ---------------------------------------------------------------------------
# Classification signals
# ---------------------------------------------------------------------------

def _compute_signals(agg: dict) -> dict:
    bg    = agg['median_background']
    noise = max(agg['median_noise'], 1e-6)
    p50   = agg['median_p50']
    p75   = agg['median_p75']
    p95   = agg['median_p95']

    # How much of the frame is filled with emission at the median pixel.
    # High (>1) → extended object covers >50% of the FOV.
    median_filling = (p50 - bg) / noise

    # Signal present in the upper quartile above sky background.
    diffuse_excess = (p75 - bg) / noise

    # How concentrated the brightest signal is (≈ frame SNR).
    peak_excess = (p95 - bg) / noise

    # Ratio of peak brightness to diffuse brightness: high for compact objects
    # (globular cores, planetary nebula disks, galaxy nuclei), low for extended
    # emission that fills the frame uniformly.
    concentration = peak_excess / max(diffuse_excess, 0.1)

    return {
        'median_filling':    round(median_filling, 2),
        'diffuse_excess':    round(diffuse_excess, 2),
        'peak_excess':       round(peak_excess, 2),
        'concentration':     round(concentration, 2),
        'star_count':        agg['mean_star_count'],
        'dynamic_range':     agg['mean_dynamic_range'],
        'snr':               agg['mean_snr'],
        'fwhm':              agg['mean_fwhm'],
        'strehl':            round(agg['mean_strehl'], 3),
        'dispersion':        round(agg['mean_dispersion'], 3),
        'n_frames':          agg['n_frames'],
        'median_ellipticity': round(agg['median_ellipticity'], 3),
    }


# ---------------------------------------------------------------------------
# Target classification
# ---------------------------------------------------------------------------

def _classify(sig: dict) -> str:
    mf   = sig['median_filling']
    de   = sig['diffuse_excess']
    pe   = sig['peak_excess']
    sc   = sig['star_count']
    dr   = sig['dynamic_range']
    conc = sig['concentration']

    # Globular cluster: many stars with a strongly concentrated, very bright
    # core.  Checked before wide_field because rich globulars have sc > 200.
    # High dynamic range separates them from flat star fields.
    if sc > 60 and pe > 15 and conc > 2.5 and dr > 150:
        return 'globular_cluster'

    # Wide field (Milky Way): very dense star field, but not a concentrated blob
    if sc > 200:
        return 'wide_field'

    # Planetary nebula: compact bright extended source with few background stars.
    # High concentration distinguishes it from a galaxy (which also has low mf
    # and high pe but typically more foreground stars and lower concentration).
    if pe > 10 and mf < 0.3 and sc < 30 and conc > 2.0 and dr > 60:
        return 'planetary_nebula'

    # Star field: many stars, sky fills most pixels
    if sc > 80 and mf < 1:
        return 'star_field'

    # Emission nebula: emission fills >50% of the frame
    if mf > 1 and sc < 100:
        return 'emission_nebula'

    # Galaxy: compact bright source, but frame is mostly sky
    if pe > 8 and mf < 0.5 and dr > 100:
        return 'galaxy'

    # Reflection / bright nebula: moderate extended emission
    if de > 2 and sc < 100:
        return 'reflection_nebula'

    return 'unknown'


# ---------------------------------------------------------------------------
# Per-target settings table
# ---------------------------------------------------------------------------
#
# Each list holds (attr_name, value) pairs applied unconditionally for that
# target type.  Conditional logic (SNR gates, Strehl gates, frame-count
# thresholds) is handled in _apply_quality_settings.
#
# No Phase 1 setting belongs here: --auto runs after Phase 1, so one would
# never take effect on the run itself, only in its saved _config.toml, and
# re-running from that config would then process the frames differently
# (pre_gradient_removal sat in three presets that way, never running under
# --auto; tests/test_auto_settings_blend.py checks the table).

_TARGET_SETTINGS: Dict[str, List[Tuple[str, object]]] = {
    'emission_nebula': [
        ('masked_correlation',      True),
        # Deconvolution OFF by default. Same RL-ringing problem documented
        # for galaxy/globular_cluster below, confirmed on a real Trifid
        # Nebula session: unregularized RL with a blind-PSF estimate rings
        # every star and most nebula edges (iteration count gets pushed
        # well past this list's default 20 by the FWHM-based bump in
        # _apply_quality_settings on soft-seeing data, making it worse).
        # Star-core blending only protects the tight core, not the
        # extended ring radius. Re-enable with --deconvolve for
        # well-sampled data / a target that tolerates the tradeoff.
        ('deconvolve',              False),
        ('deconvolve_iterations',   20),
        # Empirical PSF captures asymmetric shapes from atmospheric turbulence
        # better than a parametric Gaussian/Moffat for filamentary nebulae.
        ('deconvolve_blind_psf',    True),
        ('star_reduce',             False),
        ('galaxy_mode',             False),
        ('local_contrast_strength', 0.35),
        # Toned down from (7.0, 0.18): a real Trifid Nebula render at the old
        # values looked oversaturated/punchy (deep magenta emission region,
        # not hard-clipped -- only ~0.4% of nebula pixels hit 255 -- just a
        # much more vivid curve than the source data needs). (5.0, 0.10)
        # verified side-by-side on the same stack: visibly softer/more
        # natural color, nebula structure and star field equally clear.
        ('ghs_b',                   5.0),
        ('ghs_sp',                  0.10),
        # Emission nebula fills the frame — keep the black point below the sky
        # so faint outer nebulosity is not clipped to black.
        ('preview_black_sigma',    -0.5),
        ('dbe_patch_size',          48),
        # Emission patches have high entropy; rejecting them gives a cleaner
        # background model on narrowband data.
        ('entropy_bg',              True),
        # OSC sensors have 2:1 green-to-R/B Bayer ratio; SCNR removes the
        # residual green cast that survives flat-field correction.
        ('scnr',                    True),
        ('photometric_calibration', True),
        # Denoising: directional (curvelet-inspired) wavelet denoising as
        # primary -- its structure-tensor coherence map is a targeted
        # mechanism for exactly what this target has a lot of (elongated
        # Ha filaments). ACDNR for residual sky noise, then a gentle Perona-Malik
        # pass with option=2 (soft roll-off) to further protect filament
        # edges.
        ('denoise_curvelet',        True),
        ('denoise_acdnr',           True),
        ('denoise_aniso',           True),
        ('aniso_option',            2),
        ('aniso_iterations',        15),
    ],
    'galaxy': [
        # Deconvolution OFF by default. On wide-field OSC data (undersampled
        # stars, small galaxy) Richardson-Lucy redistributes flux and lowers the
        # local background, so every bright star gets a dark ring/moat — and any
        # star-protection blend just moves the ring to the mask seam. The
        # marginal sharpening is not worth ringing every star. The galaxy is
        # already sharp from stacking. Re-enable with --deconvolve for
        # well-sampled data. (Apodized-PSF + wide-mask paths in postprocess still
        # apply when explicitly enabled.)
        ('deconvolve',              False),
        ('deconvolve_iterations',   15),
        ('deconvolve_blind_psf',    True),
        ('deconvolve_tv',           False),
        ('star_reduce',             True),
        ('star_reduce_factor',      0.5),
        # The galaxy's own broad, smooth halo tapers with no hard edge, so a
        # per-pixel significance mask can't reliably tell it apart from
        # residual gradient at the object's edge -- the smooth background fit
        # still tracks (and subtracts) much of it. A generous fixed exclusion
        # disk around the detected nucleus (same mechanism --comet-mode uses
        # for the coma) keeps the fit's boundary out in real sky instead.
        ('galaxy_mode',             True),
        ('local_contrast_strength', 0.85),
        ('ghs_b',                   10.0),
        ('ghs_sp',                  0.12),
        # Keep the black point low. It used to be 3.0 (clip to median + 3*sigma)
        # on the reasoning that faint arms sit well above that -- they do not:
        # on a real Fireworks Galaxy stack (NGC 6946, low surface brightness)
        # the linear output held the outer disk and arms intact, and the
        # preview at ~2.6 sigma (3.0 blended down by the depth rule) rendered
        # them black, leaving only the core. Rendering the same pixels at 1.0
        # brought them back. Shallow-stack splotching is handled separately by
        # the depth cap in _apply_quality_settings.
        # 1.0 still rendered 51-57% of the faint galaxy pixels (bench_phase4's
        # faint-signal region) pure black on Sunflower and Sculptor and 27-29% on
        # Whirlpool and M101 -- the learned deconvolver leaves so little sky noise
        # that 1 sigma of it sits just above the sky. 0.0 (black at the sky
        # median): 12-23%, half the sky still black; chosen by eye over -1 and -2,
        # whose grey sky showed grain and background-residual blotches.
        ('preview_black_sigma',     0.0),
        # Smooth medium-scale colour blotches in the empty sky around the small
        # galaxy (object-masked, so galaxy/star colour is preserved).
        ('chroma_nr_large_sigma',   50.0),
        ('chroma_nr_large_strength', 0.7),
        ('dbe_patch_size',          48),
        # Outer globular cluster halos and H-II regions push patch entropy up,
        # biasing the background model toward the galaxy — reject them.
        ('entropy_bg',              True),
        ('scnr',                    True),
        ('photometric_calibration', True),
        # Denoising: curvelet-style wavelet as primary; ACDNR cleans sky
        # between arms.
        ('denoise_curvelet',             True),
        ('denoise_acdnr',           True),
    ],
    'globular_cluster': [
        # Deconvolution OFF: a dense star field is the worst case for RL
        # ringing — every one of hundreds of stars gets a dark moat. Not worth
        # it. Re-enable with --deconvolve for well-sampled data.
        ('deconvolve',              False),
        ('deconvolve_iterations',   20),
        ('deconvolve_blind_psf',    True),
        ('deconvolve_tv',           False),
        # Stars are the target — never soften them. (Star removal is opt-in
        # globally now via --remove-stars, so nothing to disable here.)
        ('star_reduce',             False),
        ('galaxy_mode',             False),
        ('local_contrast',          True),
        ('local_contrast_strength', 0.80),
        # Higher SP lifts faint outer halo stars relative to the saturated core.
        ('ghs_b',                   7.0),
        ('ghs_sp',                  0.25),
        # Cluster on empty sky — clip sky noise tail to black (stars sit above).
        ('preview_black_sigma',     3.0),
        ('dbe_patch_size',          48),
        ('entropy_bg',              True),
        ('scnr',                    True),
        ('photometric_calibration', True),
        ('denoise_curvelet',             True),
        ('denoise_acdnr',           True),
    ],
    'planetary_nebula': [
        # No deconvolution and no SCNR (measured on a real two-night M27 stack, each
        # removed in turn): RL turned the shell mottled and blocky at Origin SNR, and
        # SCNR -- a green-cast remover -- took out the [O III] teal that is most of
        # a planetary nebula's colour, leaving it blue-white.
        # Reduce background stars so the compact nebula is not dominated by halos.
        ('star_reduce',             True),
        ('star_reduce_factor',      0.5),
        ('galaxy_mode',             False),
        ('local_contrast',          True),
        ('local_contrast_strength', 0.80),
        # Aggressive stretch to lift the faint outer halo and jets.
        ('ghs_b',                   9.0),
        ('ghs_sp',                  0.10),
        # Protect the bright central star from blowout.
        ('ghs_hp',                  0.92),
        # The masked preview stretch: the per-channel GHS clipped a bright compact
        # shell to white (the Ring, M57) and M27's core with it; the masked one
        # keeps the shell's colour and structure and lifts the faint outer lobes
        # (chosen over GHS and oklab on a real M27 stack).
        ('stretch',                 'masked'),
        # Compact nebula on empty sky, but keep the faint outer halo — mild clip.
        ('preview_black_sigma',     1.0),
        # Smaller patches → denser background sampling around the compact disk.
        ('dbe_patch_size',          32),
        ('entropy_bg',              True),
        ('photometric_calibration', True),
        ('denoise_curvelet',             True),
        ('denoise_acdnr',           True),
        ('denoise_aniso',           True),
        ('aniso_option',            2),
        ('aniso_iterations',        15),
    ],
    'reflection_nebula': [
        ('masked_correlation',      True),
        # Deconvolution OFF by default -- see emission_nebula above (same
        # RL-ringing issue, confirmed on a real Trifid Nebula session,
        # which has a strong reflection component).
        ('deconvolve',              False),
        ('deconvolve_iterations',   15),
        ('deconvolve_blind_psf',    True),
        ('star_reduce',             False),
        ('galaxy_mode',             False),
        ('local_contrast_strength', 0.70),
        ('ghs_b',                   8.0),
        ('ghs_sp',                  0.15),
        # Reflection nebula fills the frame — keep faint dust visible.
        ('preview_black_sigma',    -0.5),
        ('entropy_bg',              True),
        ('scnr',                    True),
        ('photometric_calibration', True),
        # Same directional (curvelet-inspired) + ACDNR + anisotropic
        # diffusion combination as emission nebulae; dust structure in
        # reflection nebulae is elongated/filamentary too and responds
        # well to both the coherence-protected thresholding and the PDE
        # edge preservation.
        ('denoise_curvelet',        True),
        ('denoise_acdnr',           True),
        ('denoise_aniso',           True),
        ('aniso_option',            2),
        ('aniso_iterations',        15),
    ],
    'star_field': [
        # deconvolve is conditional — set in _apply_dynamic_settings
        ('star_reduce',             False),
        ('galaxy_mode',             False),
        ('local_contrast_strength', 0.5),
        ('ghs_b',                   6.0),
        # Stars on empty sky — clip sky noise tail to black (stars sit above).
        ('preview_black_sigma',     3.0),
        ('scnr',                    True),
        ('photometric_calibration', True),
        ('denoise_acdnr',           True),
        ('denoise_acdnr_k',         4.0),   # conservative: only flat-sky pixels
    ],
    'wide_field': [
        ('deconvolve',              False),
        ('star_reduce',             False),
        ('galaxy_mode',             False),
        ('local_contrast_strength', 0.6),
        ('ghs_b',                   5.0),
        ('ghs_sp',                  0.20),
        # Below the frame median, not above it: a Milky Way field has no empty sky,
        # its median *is* the unresolved star cloud. At +0.5 sigma the black point
        # sat on that glow and erased it (M24, 8 nights: between-star preview level
        # 0-0.2 of 255) along with the dark nebulae it shows up -- Barnard 92 was
        # gone. -2 renders the glow (~5/255) with B92 a clear dark cloud, -3 greys;
        # -3 here because the blend dilutes it (M24 is ~75% wide field: -2 landed
        # at -1.24, still clipping most of the glow).
        ('preview_black_sigma',     -3.0),
        ('scnr',                    True),
        ('photometric_calibration', True),
        ('denoise_acdnr',           True),
        ('denoise_acdnr_k',         4.0),
    ],
    'unknown': [
        ('scnr',                    True),
        ('photometric_calibration', True),
    ],
}


# ---------------------------------------------------------------------------
# Continuous blend: replaces _classify()-then-lookup with an inverse-distance
# blend across the 8 preset rows above, so a target that's genuinely between
# two types (e.g. a nebula mixing emission and reflection character) gets a
# smooth mix of both types' tuning instead of being forced into one bucket
# with a hard jump in every parameter at the classification boundary.
# ---------------------------------------------------------------------------

# One representative interior point per type, in the same signal space
# _classify() partitions. Not arbitrary: each point satisfies that type's
# own _classify() inequality while failing every higher-priority type's
# inequality too (_classify() is a sequential if/elif chain, so a type's
# true region excludes any earlier type's overlap) -- these are literal
# points inside _classify()'s partition for that type, not threshold edges.
_TYPE_ANCHORS: Dict[str, Dict[str, float]] = {
    # sc>60, pe>15, conc>2.5, dr>150
    'globular_cluster':  {'median_filling': 0.05, 'diffuse_excess': 7.1,
                          'peak_excess': 25.0, 'concentration': 3.5,
                          'star_count': 120.0, 'dynamic_range': 220.0},
    # sc>200 (and not globular: pe kept low)
    'wide_field':        {'median_filling': 0.8, 'diffuse_excess': 5.0,
                          'peak_excess': 5.0, 'concentration': 1.0,
                          'star_count': 350.0, 'dynamic_range': 80.0},
    # pe>10, mf<0.3, sc<30, conc>2.0, dr>60
    'planetary_nebula':  {'median_filling': 0.1, 'diffuse_excess': 5.0,
                          'peak_excess': 15.0, 'concentration': 3.0,
                          'star_count': 10.0, 'dynamic_range': 100.0},
    # sc>80, mf<1 (and not globular: dr/pe kept below its thresholds)
    'star_field':        {'median_filling': 0.5, 'diffuse_excess': 5.3,
                          'peak_excess': 8.0, 'concentration': 1.5,
                          'star_count': 120.0, 'dynamic_range': 100.0},
    # mf>1, sc<100
    'emission_nebula':   {'median_filling': 1.5, 'diffuse_excess': 3.0,
                          'peak_excess': 3.5, 'concentration': 1.17,
                          'star_count': 50.0, 'dynamic_range': 80.0},
    # pe>8, mf<0.5, dr>100 (and not planetary: mf kept >=0.3)
    'galaxy':            {'median_filling': 0.35, 'diffuse_excess': 6.7,
                          'peak_excess': 12.0, 'concentration': 1.8,
                          'star_count': 15.0, 'dynamic_range': 140.0},
    # de>2, sc<100 (and not galaxy/planetary: pe/conc kept at their edges)
    'reflection_nebula': {'median_filling': 0.5, 'diffuse_excess': 3.0,
                          'peak_excess': 6.0, 'concentration': 2.0,
                          'star_count': 40.0, 'dynamic_range': 90.0},
    # fails every rule above -- genuinely weak/ambiguous signal
    'unknown':           {'median_filling': 0.1, 'diffuse_excess': 1.0,
                          'peak_excess': 3.0, 'concentration': 3.0,
                          'star_count': 5.0, 'dynamic_range': 40.0},
}

_BLEND_AXES = ('median_filling', 'diffuse_excess', 'peak_excess',
              'concentration', 'star_count', 'dynamic_range')

# Per-axis normalization so star_count (0-hundreds) doesn't dominate
# concentration/median_filling (0-20ish) in the distance metric purely by
# units -- scaled by each axis's spread across the 8 anchors above.
_AXIS_SCALES: Dict[str, float] = {
    axis: max(
        max(a[axis] for a in _TYPE_ANCHORS.values())
        - min(a[axis] for a in _TYPE_ANCHORS.values()),
        1e-6,
    )
    for axis in _BLEND_AXES
}


def _blend_weights(sig: dict, prior_type: Optional[str] = None,
                   prior_confidence: float = 0.0) -> Dict[str, float]:
    """Continuous replacement for _classify(): an inverse-distance weight
    per type based on how close the measured signals are to that type's
    anchor point, instead of picking exactly one bucket. Normalized to sum
    to 1. A high-confidence prior_type (SIMBAD/header, via
    infer_target_from_metadata) boosts that type's raw weight before
    normalizing -- same "prior wins when confident" behavior
    apply_auto_settings already had (>=0.85 hard override), applied
    continuously instead of a hard switch.
    """
    raw: Dict[str, float] = {}
    for t, anchor in _TYPE_ANCHORS.items():
        d2 = 0.0
        for axis in _BLEND_AXES:
            diff = (sig.get(axis, 0.0) - anchor[axis]) / _AXIS_SCALES[axis]
            d2 += diff * diff
        dist = d2 ** 0.5
        # eps=0.05 caps the weight at a near-exact anchor match instead of
        # diverging to infinity.
        raw[t] = 1.0 / (dist + 0.05) ** 2

    if prior_type in raw and prior_confidence > 0:
        boost = 1.0 + 20.0 * max(prior_confidence, 0.0) ** 2
        raw[prior_type] *= boost

    total = sum(raw.values()) or 1.0
    return {t: w / total for t, w in raw.items()}


def _auto_setter(args, changes: List[str]):
    """``_set(attr, val)``: apply an --auto choice to ``args`` and log it in
    ``changes``, unless the user set ``attr`` explicitly on the CLI."""
    explicit = getattr(args, '_explicit_cli_dests', set())

    def _set(attr: str, val: object) -> None:
        if attr in explicit:
            return  # user set this flag explicitly on the CLI — it wins over auto
        old = getattr(args, attr, None)
        if old != val:
            setattr(args, attr, val)
            changes.append(f"{attr}  {old!r} -> {val!r}")
    return _set


def _apply_dynamic_settings(
    sig: dict, weights: Dict[str, float], args
) -> List[str]:
    """Continuous replacement for _apply_target_settings(): every parameter
    is blended across all 8 presets weighted by _blend_weights, instead of
    looking up one bucket's fixed table. A preset that does not list a
    parameter contributes the baseline value args already holds. Numeric
    parameters get a weighted average; boolean/string parameters -- which
    can't be fractionally blended -- take the value with the largest total
    weight, so the decision still shifts continuously with the signals even
    though the final choice at any instant is binary.
    """
    changes: List[str] = []
    _explicit = getattr(args, '_explicit_cli_dests', set())
    _set = _auto_setter(args, changes)

    # Union of every attr any preset defines, first-seen order for a stable,
    # readable change-list.
    all_attrs: List[str] = []
    seen = set()
    for rows in _TARGET_SETTINGS.values():
        for attr, _ in rows:
            if attr not in seen:
                seen.add(attr)
                all_attrs.append(attr)

    # A preset that does not list an attr means "leave it at the baseline",
    # not "abstain": it votes for the value args held before this blend, with
    # its own weight. Renormalizing over only the listing presets applied a
    # one-preset value at full strength to every target -- galaxy's coarse
    # chroma pass (chroma_nr_large_sigma 0 -> 50) on a 97%-star-field blend.
    # A baseline of None (attr absent from args) has nothing to vote for, so
    # that attr falls back to the listing presets alone.
    for attr in all_attrs:
        listed = {t: val for t, rows in _TARGET_SETTINGS.items()
                  for a, val in rows if a == attr}
        sample_val = next(iter(listed.values()))
        baseline = getattr(args, attr, None)
        votes = [(weights.get(t, 0.0), listed[t] if t in listed else baseline)
                 for t in _TARGET_SETTINGS
                 if t in listed or baseline is not None]
        w_sum = sum(w for w, _ in votes)
        if w_sum <= 0:
            continue
        if isinstance(sample_val, (bool, str)):
            # Largest total weight per value, not the single heaviest preset:
            # six presets that leave a flag off outweigh one that turns it on.
            totals: Dict[object, float] = {}
            for w, val in votes:
                totals[val] = totals.get(val, 0.0) + w
            _set(attr, max(totals, key=totals.get))
        else:
            blended = sum(w * float(val) for w, val in votes) / w_sum
            if isinstance(sample_val, int):
                blended = int(round(blended))
            else:
                blended = round(float(blended), 4)
            _set(attr, blended)

    # star_field's poor-seeing deconvolve exception: previously gated on
    # target_type == 'star_field'; now a direct threshold on how
    # star-field-like the blend is, weighted rather than a bucket check.
    if weights.get('star_field', 0.0) > 0.3 and sig['fwhm'] > 4.0:
        _set('deconvolve', True)
        _set('deconvolve_iterations', 10)

    # Extended-source targets skip the sky-residual correction passes
    # entirely (--skip-step sky_residual): unlike DBE (which honors
    # --galaxy-mode's fitted exclusion ellipse), remove_sky_residual's own
    # extended-source detection is a much stricter, cruder fallback -- even
    # with the ellipse now also threaded through to it, real (patchy,
    # irregular) galaxy arms extending past a symmetric ellipse fit, or a
    # frame-filling emission/reflection nebula with no hard edge, still get
    # partially fit away as "background" across 3 residual passes. Confirmed
    # on real data for a galaxy (skipping measurably improves output) and on
    # a real Lagoon Nebula session (the residual passes removed over half
    # the nebulosity). DBE's own single protected pass already does the main
    # background-flattening job for these types. The galaxy/emission/
    # reflection blend weights are only high when the object actually fills
    # the frame -- a small nebula on empty sky keeps the step. `skip_step`
    # is a plain list (not blendable/settable via _set() above), and
    # explicit-dest opt-out is honored manually since a straight append
    # can't reuse _set()'s overwrite-if-different equality check.
    current_skip = list(getattr(args, 'skip_step', None) or [])
    _extended_w = (weights.get('galaxy', 0.0)
                   + weights.get('emission_nebula', 0.0)
                   + weights.get('reflection_nebula', 0.0))
    if _extended_w > 0.3:
        # Avoid fitting faint outer nebulosity as sky on extended targets.
        _set('dbe_diffuse_threshold_sigma', 0.25)
    if weights.get('emission_nebula', 0.0) >= 0.5:
        # Tell frame-filling H-alpha from sky gradient by colour: the brightness
        # mask measures from the border, which on the Horsehead is IC 434 itself,
        # and DBE subtracted the nebula the horse stands against.
        _set('dbe_halpha_mask', True)
    if (_extended_w > 0.3
            and 'skip_step' not in _explicit
            and 'sky_residual' not in current_skip):
        current_skip.append('sky_residual')
        setattr(args, 'skip_step', current_skip)
        changes.append("skip_step  += 'sky_residual' (extended-source target)")

    return changes


# ---------------------------------------------------------------------------
# Quality-based adjustments (always applied, independent of target type)
# ---------------------------------------------------------------------------

def _apply_quality_settings(
    sig: dict, args, target_type: str = 'unknown',
    weights: Optional[Dict[str, float]] = None,
) -> List[str]:
    """Apply frame-count, SNR, FWHM, Strehl, and dispersion adjustments."""
    changes: List[str] = []
    _set = _auto_setter(args, changes)

    def _disable_deconvolve() -> None:
        if getattr(args, 'deconvolve', False):
            _set('deconvolve', False)
        if getattr(args, 'deconvolve_tv', False):
            _set('deconvolve_tv', False)

    n           = int(sig['n_frames'])
    snr         = sig['snr']
    fwhm        = sig['fwhm']
    strehl      = sig.get('strehl', 0.0)
    dispersion  = sig.get('dispersion', 0.0)
    med_ellip   = sig.get('median_ellipticity', 0.0)

    # 1. Frame-count-based stacking method (only when still at default 'auto')
    if getattr(args, 'stack_method', 'auto') == 'auto':
        if n < 15:
            # percentile: simple, robust for small-to-moderate N (also
            # subsumes what used to be a separate 'trimmed_mean' method --
            # same reject-tails-then-average operation).
            _set('stack_method', 'percentile')
        else:
            # 3.0 sigma / 3 iterations for every N >= 15. The tighter 2.8 / 4 that
            # used to apply from 20 frames was 4-7% noisier at equal star width
            # with proper coadd off (Sunflower) -- and coadd falls back to this
            # stack when it cannot measure a PSF -- and with coadd on it made no
            # difference (<= 0.1% on 6 of 7 sessions; Markarian's Chain 0.7%
            # wider, 0.9% noisier).
            _set('stack_method', 'sigma_clip')
            _set('rejection_sigma', 3.0)
            _set('rejection_iters', 3)

    # Consensus reference frame: enable for large frame counts (≥20)
    if n >= 20 and not getattr(args, 'consensus_ref', False):
        _set('consensus_ref', True)

    # Ellipticity warning: poor tracking produces elongated stars
    if fwhm > 4.0 and med_ellip > 0.3:
        safe_print(f"  NOTE: median star ellipticity={med_ellip:.3f} > 0.3 with FWHM={fwhm:.1f}px "
                   f"— possible tracking error or optical issue")

    # 3. FWHM-scaled deconvolution iterations (applied after target type sets them)
    if getattr(args, 'deconvolve', False) and fwhm > 4.0:
        current_iters = getattr(args, 'deconvolve_iterations', 15)
        extra = int((fwhm - 3.0) * 3)
        new_iters = min(current_iters + extra, 30)
        if new_iters != current_iters:
            _set('deconvolve_iterations', new_iters)

    # 6. Baseline ACDNR for unknown/noisy targets with no other luma denoiser
    #    (rule 14 enforces a single primary; don't add one just to remove it).
    if (snr < 5 and snr > 0
            and not getattr(args, 'denoise_acdnr', False)
            and not getattr(args, 'denoise_curvelet', False)):
        _set('denoise_acdnr', True)

    # 8. TV deconvolution iteration count scaled to stack SNR.
    #    Low SNR: fewer iterations to avoid converging toward noise.
    #    High SNR: more iterations converge to a sharper solution.
    if getattr(args, 'deconvolve_tv', False):
        base = Config.TV_ITERATIONS
        if snr > 0 and snr < 8:
            _set('tv_iterations', max(30, base - 10))
        elif snr > 20:
            _set('tv_iterations', min(80, base + 20))

    # 10. Strehl-based deconvolution gate.
    #     Very low Strehl means PSF varies significantly across frames after
    #     stacking; deconvolution amplifies mis-modelled PSF artefacts.
    #     - Strehl < 0.15: PSF too variable — disable deconvolution entirely.
    #     - Strehl 0.15–0.25: cut iterations in half as a safety margin.
    if strehl > 0:
        if strehl < 0.15:
            _disable_deconvolve()
        elif strehl < 0.25:
            current_iters = getattr(args, 'deconvolve_iterations', 15)
            _set('deconvolve_iterations', max(8, current_iters // 2))

    # 11. Atmospheric dispersion gate.
    #     High dispersion makes the PSF strongly chromatic — a single PSF
    #     estimate will fit R/G/B channels poorly, producing colour fringes.
    #     - Dispersion > 3.0 px: disable deconvolution.
    #     - Dispersion 1.5–3.0 px: reduce iterations by 40%.
    if dispersion > 0:
        if dispersion > 3.0:
            _disable_deconvolve()
        elif dispersion > 1.5:
            current_iters = getattr(args, 'deconvolve_iterations', 15)
            _set('deconvolve_iterations', max(5, int(current_iters * 0.6)))

    # 12. Patch-weighted stacking: enable when there are enough frames for the
    #     quality-weighted mean to be statistically robust and quality maps will
    #     have signal.  Requires fwhm > 0 (stars/structure detected) so that
    #     Brenner sharpness has something to discriminate against.
    #     With ≥15 frames each contributes ≤6.7% at full weight, so a single
    #     bad-seeing patch is diluted sufficiently without hard rejection.
    #     Only activates when the user has not already set --patch-weighted.
    if (n >= 15
            and fwhm > 0.0
            and not getattr(args, 'patch_registration', False)):
        _set('patch_registration', True)

    # 13. Preview black point vs integration depth.
    #     preview_black_sigma clips the sky-noise tail to black in the preview
    #     JPEG. On deep stacks the sky noise is well averaged and the clip
    #     yields clean black sky; on shallow stacks, residual mid-scale
    #     structure (a few ADU at 20-60px scales) modulates which pixels cross
    #     the clip threshold and renders as soft black splotches. Soften the
    #     clip when the stack is shallow — only ever reducing the preset value,
    #     so lower user/preset choices pass through untouched.
    pbs = float(getattr(args, 'preview_black_sigma', 0.0) or 0.0)
    if pbs > 1.0:
        if n < 20:
            setattr(args, '_preview_black_sigma_precap', pbs)
            _set('preview_black_sigma', 1.0)
        elif n < 60 and pbs > 2.0:
            # Stash the preset value so --merge can restore it when the
            # merged frame count justifies the deeper-stack clip again.
            setattr(args, '_preview_black_sigma_precap', pbs)
            _set('preview_black_sigma', 2.0)

    # 14. Single primary luma denoiser. Target presets and the SNR rules
    #     above can each enable a denoiser; layering several full-frame
    #     smoothers compounds smoothing -- each pass erodes the faint
    #     structure the previous one preserved -- without adding
    #     selectivity, and pays for every pass. The curvelet-style wavelet
    #     is the primary; ACDNR is only the fallback sky smoother when it is
    #     off. Chroma-only cleanup (chroma_nr, SCNR) is orthogonal and
    #     unaffected; explicit extras like --denoiser aniso/bilateral are
    #     user intent and also left alone.
    if getattr(args, 'denoise_curvelet', False):
        if getattr(args, 'denoise_acdnr', False):
            _set('denoise_acdnr', False)

    # 15. Variance-stabilize the luma plane (generalized Anscombe transform)
    #     ahead of the curvelet-style wavelet denoiser --
    #     it thresholds via a single per-subband
    #     noise estimate that's only strictly valid under uniform Gaussian
    #     noise; the transform makes that assumption closer to true
    #     everywhere in the frame, not just near the sky background level.
    #     A closer match to the true noise model, not a target-type
    #     tradeoff, so applied whenever that denoiser is
    #     active rather than blended per preset.
    if getattr(args, 'denoise_curvelet', False):
        if not getattr(args, 'variance_stabilize', False):
            _set('variance_stabilize', True)

    # 16. (removed 2026-10-27) --auto used to switch drizzle to the Magic Kernel for
    #     fear of Lanczos-3 ringing on bright stars. Measured on two dithered Origin
    #     sessions at --drizzle-scale 2: Magic made stars 10% wider than the 1x stack
    #     (same stars, arcsec) and no sharper at equal noise, while Lanczos-3 kept 1x
    #     width with 9-22% less noise; the 40 brightest stars' dark-ring dip was the same
    #     for both kernels and for 1x (within 0.05 sigma). The resample stays Lanczos-3.

    # 17. Prefer Mertens exposure fusion over the original sigmoid-threshold
    #     HDR blend once the user has supplied a short-exposure stack to
    #     blend in -- avoids the seam a hard/sigmoid threshold can leave at
    #     the transition band. --auto can't conjure the short stack itself
    #     (--hdr-combine still needs an explicit path), only upgrade the
    #     blend method once one's been given.
    if (getattr(args, 'hdr_combine', None)
            and getattr(args, 'hdr_blend_mode', 'threshold') == 'threshold'):
        _set('hdr_blend_mode', 'fusion')

    # 18. Prefer spectrophotometric (blackbody-Teff) colour calibration over
    #     the fixed colour-index formula once the user has enabled
    #     --color-calibrate -- same "auto can upgrade a method, not turn on
    #     a feature that needs its own prerequisite (--plate-solve)" shape
    #     as rule 17.
    if (getattr(args, 'color_calibrate', False)
            and getattr(args, 'color_calibrate_method', 'colorindex') == 'colorindex'):
        _set('color_calibrate_method', 'spcc')

    return changes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def apply_auto_settings(
    final: list,
    args,
    prior_type: Optional[str] = None,
    prior_confidence: float = 0.0,
) -> Tuple[str, str, dict, List[str], Dict[str, float]]:
    """Classify the target (for display) and apply continuously-blended
    heuristic settings to args in-place (see _blend_weights /
    _apply_dynamic_settings module docs above _TYPE_ANCHORS).

    Parameters
    ----------
    final : list[FrameInfo]
        Accepted frames after Phase 1, each with .metrics populated.
    args : argparse.Namespace
        Modified in-place.
    prior_type : str or None
        Object type inferred from metadata (folder/header/Simbad). Used both
        for the displayed label (>=0.85 confidence overrides the
        pixel-signal classifier outright, >=0.70 wins when the heuristic
        returns 'unknown' -- unchanged from before) and to boost that type's
        weight in the continuous blend that actually drives settings.
    prior_confidence : float
        Confidence of *prior_type* in the range 0-1.

    Returns
    -------
    target_type : str
        Internal type key (e.g. ``'emission_nebula'``) -- the single
        best-match label for display; NOT what drives settings anymore
        (see ``weights``).
    label : str
        Human-readable label (e.g. ``'Emission Nebula'``).
    signals : dict
        Classification signals, useful for diagnostics.
    changes : list[str]
        Every setting that was changed, as ``"attr  old -> new"`` strings.
    weights : dict[str, float]
        The continuous blend weight per type (sums to 1) that actually
        produced ``changes`` -- e.g. ``{'emission_nebula': 0.72,
        'reflection_nebula': 0.21, ...}``. Useful for a "72% Emission
        Nebula, 21% Reflection Nebula" style diagnostic print.
    """
    if not final:
        return 'unknown', TARGET_LABELS['unknown'], {}, [], {}

    agg = _aggregate(final)
    sig = _compute_signals(agg)
    heuristic_type = _classify(sig)

    # Resolve the DISPLAYED classification (unchanged from before this
    # module went continuous -- this is a label, not a settings lookup key).
    valid_prior = (prior_type and prior_type in TARGET_LABELS
                   and prior_type != 'unknown')
    if valid_prior and prior_confidence >= 0.85:
        target_type = prior_type
    elif valid_prior and prior_confidence >= 0.70 and heuristic_type == 'unknown':
        target_type = prior_type
    else:
        target_type = heuristic_type

    label = TARGET_LABELS[target_type]

    weights = _blend_weights(sig, prior_type=prior_type, prior_confidence=prior_confidence)

    changes: List[str] = []
    changes.extend(_apply_dynamic_settings(sig, weights, args))
    changes.extend(_apply_quality_settings(sig, args, target_type=target_type, weights=weights))
    changes.extend(_apply_nn_deconvolution(args, weights, agg.get('n_frames')))
    changes.extend(_apply_nn_denoiser(args, weights))
    changes.extend(_apply_free_diagnostics(args))
    changes.extend(_apply_comet_mode(args))
    changes.extend(_apply_nebula_filter(final, args))

    return target_type, label, sig, changes, weights


# The learned deconvolver (--deconvolve nn). Trained on Origin data (it learned that
# instrument's seeing blur and narrows ideal Gaussian stars by just 2-5%); other cameras take it
# too since 2026-10-31, behind guards (below).
# Galaxies (weight >= NN_DECONV_MIN_GALAXY_WEIGHT) since v3: the narrowest stars of default / RL /
# --denoiser nn / --deconvolve nn on the five held-out targets (runbook, step 6).
# Everything else where the wavelet denoiser would run since the survey-truth model (2026-10-25),
# in place of --denoiser nn: at 0.75 stars 0.70 / 0.73 / 0.91 of linear (Orion / Pleiades / Omega)
# against 1.07 / 1.08 / 1.06, faint contrast +13% / +10% / +20%, and better star colour on the
# Phase 4 output (rank correlation with the linear stack 0.978 / 0.993 / 0.990 vs 0.959 / 0.968
# / 0.987). The default per-channel stretch whitens the sharper, brighter cores, so colour read
# off the JPEG drops on Pleiades / Omega; with --stretch-color preserve it is better there too
# (runbook, "Survey truth: v4").
NN_DECONV_MIN_GALAXY_WEIGHT = 0.5
# Share of the deconvolver's output kept on galaxies; the rest is the nn denoiser's
# (postprocess, nn_deconv_blend). The survey-truth model (2026-10-24) on its own left 30-36%
# more sky noise than v3 on the two held-out galaxies and lost 24-31% faint contrast; at 0.35
# stars are 0.64 / 0.64 of linear against v3's 0.75 / 0.75, faint contrast +1% / +6%, sky
# noise -4% / -7%, Gaia colour agreement within 0.02 (dev-notes/nn-deconv-runbook.md,
# "Survey truth").
NN_DECONV_GALAXY_BLEND = 0.35
NN_DECONV_DEFAULT_BLEND = 0.75        # used for an explicit --deconvolve nn when --nn-deconv-blend is unset
NN_DECONV_OTHER_BLEND = 0.75          # nebulae, clusters, star fields
# Cameras whose data the learned deconvolution was trained on: --auto takes it without the
# guards below. Other cameras (the Mark II's Origin678C, Seestar, ...) get it only past them.
NN_TRAINED_CAMERAS = ('Origin178',)


# Off Origin, --auto also takes --deconvolve nn, behind guards (2026-10-31). Evidence (runbook,
# "Other cameras"): Seestar S50 stacks (2.6 px stars, six targets plus IC1805 narrowband), an
# LCO 0.4 m mono stack (4 px stars, 0.74"/px): no artefacts from the network, flux and linear
# star colour kept, pixel scale handled by resampling outside nn_denoise.TRAIN_FWHM_RANGE.
# The guards that need the stack are checked in Phase 4 (``nn_stack_guard``, called by
# postprocess.postprocess_stack), because --auto runs before the stack exists: when one trips,
# the settings --auto replaced are put back (``args._auto_nn_fallback``).
NN_OFFORIGIN_MIN_FRAMES = 3           # a lone frame is not a stack: its noise is not what the net saw
NN_MIN_STARS = 30                     # usable (fitted, isolated) stars to trust the width / shape
NN_FWHM_LIMITS = (1.1, 14.0)          # px; below ~1.1 the resampler's 2.5x upsampling cap stops
                                      # reaching the trained range, above ~14 stars are not stars
NN_MAX_ELLIPTICITY = 0.35             # median 1 - b/a of the stars (see star_shape_stats)


def star_shape_stats(img, max_stars: int = 80) -> Optional[dict]:
    """``{'n', 'fwhm', 'ellipticity'}`` of the bright, isolated, unsaturated stars of an
    (H, W, C) or (H, W) linear image, from 2-D elliptical Gaussian fits (``fwhm`` =
    2.3548 sqrt(sx sy), ``ellipticity`` = 1 - min(s)/max(s)), or None when none could be fitted.
    ``n`` is the number of fits kept."""
    from scipy.optimize import least_squares

    from src.star_detect import detect_stars_matched_filter
    a = np.nan_to_num(np.asarray(img, np.float32))
    lum = a.mean(axis=2) if a.ndim == 3 else a
    lum = lum - np.float32(np.median(lum))
    try:
        src = detect_stars_matched_filter(lum)
    except Exception:
        return None
    if src is None or len(src) < 8:
        return None
    src = src[np.argsort(-np.asarray(src['flux']))]
    xs, ys = np.asarray(src['xcentroid'], float), np.asarray(src['ycentroid'], float)
    half = 8
    sat = np.percentile(lum, 99.99) * 0.6
    d = (lum[::2, 4:] - lum[::2, :-4]).ravel()
    min_amp = 8.0 * 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2.0)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    h, w = lum.shape
    fw, el = [], []
    for i in range(min(len(xs), 800)):
        xi, yi = int(round(xs[i])), int(round(ys[i]))
        if not (half + 1 <= xi < w - half - 1 and half + 1 <= yi < h - half - 1):
            continue
        d2 = (xs - xs[i]) ** 2 + (ys - ys[i]) ** 2
        d2[i] = np.inf
        if d2.min() < 12 ** 2:
            continue
        cut = lum[yi - half:yi + half + 1, xi - half:xi + half + 1].astype(np.float64)
        edge = np.concatenate([cut[0], cut[-1], cut[1:-1, 0], cut[1:-1, -1]])
        bg0 = float(np.median(edge))
        amp0 = float(cut.max()) - bg0
        if amp0 <= min_amp or cut.max() >= sat:
            continue

        def resid(p):
            amp, dx, dy, sx, sy, th, bg = p
            c, s_ = np.cos(th), np.sin(th)
            u = (xx - dx) * c + (yy - dy) * s_
            v = -(xx - dx) * s_ + (yy - dy) * c
            return (bg + amp * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2)) - cut).ravel()
        try:
            sol = least_squares(resid, [amp0, 0.0, 0.0, 1.8, 1.8, 0.0, bg0], max_nfev=80,
                                bounds=([0, -3, -3, 0.5, 0.5, -np.pi, -np.inf],
                                        [np.inf, 3, 3, 8.0, 8.0, np.pi, np.inf]))
        except Exception:
            continue
        sx, sy = sol.x[3], sol.x[4]
        if min(sx, sy) < 0.5 + 1e-3 or max(sx, sy) > 8.0 - 1e-3:
            continue                       # ran into a bound: not a usable fit
        fw.append(2.3548 * float(np.sqrt(sx * sy)))
        el.append(1.0 - min(sx, sy) / max(sx, sy))
        if len(fw) >= max_stars:
            break
    if not fw:
        return None
    return {'n': len(fw), 'fwhm': float(np.median(fw)), 'ellipticity': float(np.median(el))}


def nn_stack_guard(img) -> Optional[str]:
    """Why ``--deconvolve nn`` should not run on this linear stack, or None when it may: stars
    could not be measured, too few usable ones, a width outside ``NN_FWHM_LIMITS``, or stars
    too elliptical (the network is trained on round-ish PSFs; trailing or tilt is not seeing)."""
    st = star_shape_stats(img)
    if st is None:
        return "no stars could be fitted"
    if st['n'] < NN_MIN_STARS:
        return f"only {st['n']} usable stars (need {NN_MIN_STARS})"
    lo, hi = NN_FWHM_LIMITS
    if not lo <= st['fwhm'] <= hi:
        return f"star FWHM {st['fwhm']:.1f} px is outside {lo}-{hi} px"
    if st['ellipticity'] > NN_MAX_ELLIPTICITY:
        return f"stars are elliptical (median {st['ellipticity']:.2f} > {NN_MAX_ELLIPTICITY})"
    return None


def _apply_nn_deconvolution(args, weights: Dict[str, float], n_frames: Optional[int] = None) -> List[str]:
    changes: List[str] = []
    explicit = getattr(args, '_explicit_cli_dests', set())
    if {'denoiser', 'deconvolve_mode'} & explicit or getattr(args, 'deconvolve_nn', False):
        return changes                       # the user chose denoising/deconvolution
    galaxy = (weights or {}).get('galaxy', 0.0) >= NN_DECONV_MIN_GALAXY_WEIGHT
    if not galaxy and not getattr(args, 'denoise_curvelet', False):
        return changes                       # only where the wavelet denoiser would run
    trained = str((getattr(args, '_camera', None) or {}).get('model', '')) in NN_TRAINED_CAMERAS
    if not trained and n_frames is not None and n_frames < NN_OFFORIGIN_MIN_FRAMES:
        return changes
    from src.nn_denoise import DECONV_MODEL_PATH, model_available
    if not model_available(DECONV_MODEL_PATH):
        return changes
    _attrs = ('deconvolve_mode', 'deconvolve_nn', 'deconvolve_survey', 'deconvolve', 'nn_deconv_blend', 'denoise_curvelet',
              'denoise_acdnr', 'denoise_bilateral', 'denoise_aniso', 'denoise_nn')
    _before = {a: getattr(args, a, None) for a in _attrs}
    _set = _auto_setter(args, changes)
    _set('deconvolve_mode', 'nn')
    _set('deconvolve_nn', True)
    _set('deconvolve', False)                # not Richardson-Lucy as well
    if getattr(args, 'nn_deconv_blend', None) is None:   # an explicit --nn-deconv-blend / --config value wins
        _set('nn_deconv_blend', NN_DECONV_GALAXY_BLEND if galaxy else NN_DECONV_OTHER_BLEND)
    for attr in ('denoise_curvelet', 'denoise_acdnr', 'denoise_bilateral', 'denoise_aniso', 'denoise_nn'):
        _set(attr, False)                    # the network denoises as it sharpens
    if not trained:
        args._auto_nn_fallback = _before     # Phase 4 puts these back if a stack guard trips
    return changes


# The learned denoiser (--denoiser nn) in place of the wavelet denoiser for everything else on
# Origin data, with chroma noise reduction before it (nn_chroma_nr); since 2026-10-25 only when
# the deconvolver's weights are missing (the rule above takes these targets). bench_phase4 on the five
# held-out targets (2026-10-22): without chroma NR first it widened stars 1-2% on the nebula
# and cluster fields and added 1-2 deg of hue error; with it, star widths within 0.3% and hue
# error equal to the wavelet chain's, at 3.5-27x lower sky noise and 3-40x the faint-structure
# contrast (Gaia star-colour agreement equal or better). The low-frequency restore and star
# reduction played no part. Bright-star halos are smaller in absolute terms but stand out more
# against the cleaner sky. Galaxies take --deconvolve nn instead (above).
def _apply_nn_denoiser(args, weights: Dict[str, float]) -> List[str]:
    changes: List[str] = []
    explicit = getattr(args, '_explicit_cli_dests', set())
    if {'denoiser', 'deconvolve_mode'} & explicit or getattr(args, 'deconvolve_nn', False):
        return changes                       # the user chose, or the galaxy rule took over
    if not getattr(args, 'denoise_curvelet', False):
        return changes                       # only replaces the wavelet denoiser where it would run
    if str((getattr(args, '_camera', None) or {}).get('model', '')) not in NN_TRAINED_CAMERAS:
        return changes
    from src.nn_denoise import model_available
    if not model_available():
        return changes
    _set = _auto_setter(args, changes)
    _set('denoise_nn', True)
    _set('denoise_curvelet', False)
    _set('nn_chroma_nr', True)
    return changes


def _apply_nebula_filter(final: list, args) -> List[str]:
    """No SCNR and no gray-locus colour calibration when the lights were shot through the
    Origin's "Nebula" filter slot (FITS FILTER 'Nebula': an OIII, dual-band or other
    narrowband filter). SCNR removes green, where OIII lands, and the gray locus assumes
    neutral stars: on an OIII-filter Lagoon (raw R/G 0.04 against 0.63 unfiltered) it
    scaled red x2 (noise) and SCNR took most of the nebula; without both the nebula came
    out brighter, in its own teal-green. Grayworld white balance is already skipped for
    these frames, and Gaia colour calibration declines on its own."""
    from src.frame_discovery import is_nebula_filter
    changes: List[str] = []
    filters = [str((getattr(f, 'header', None) or {}).get('FILTER', '') or '') for f in final]
    if not filters or not all(is_nebula_filter(x) for x in filters):
        return changes
    _set = _auto_setter(args, changes)
    _set('scnr', False)
    _set('photometric_calibration', False)
    if changes:
        changes[-1] += " (nebula filter: SCNR and the gray locus would remove the filtered colour)"
    return changes


def _apply_comet_mode(args) -> List[str]:
    """``--comet-mode`` when the target is a comet designation (``args._inferred_comet``,
    from the OBJECT header, info.json or the folder name). Without it a comet session
    is stacked on the stars only and the comet smears along its track (C/2025 R2 (SWAN)
    came out as a 'Wide Field' star stack). Comet mode keeps that star stack as the main
    output and adds the nucleus-aligned and blended stacks (<stem>_comet.fits,
    <stem>_comet_blended.fits); --no-comet-mode opts out."""
    changes: List[str] = []
    comet = getattr(args, '_inferred_comet', None)
    if comet and not getattr(args, 'comet_mode', False):
        _auto_setter(args, changes)('comet_mode', True)
        if changes:
            changes[-1] += f" (comet target {comet!r}: adds <stem>_comet.fits and _comet_blended.fits)"
    # the designation lets comet mode ask JPL Horizons where the comet is (unless --offline):
    # on 3I/ATLAS the motion search alone locked onto a satellite
    if getattr(args, 'comet_mode', False) and comet and not getattr(args, 'comet_designation', None):
        from src.target_inference import horizons_designation
        desig = horizons_designation(comet)
        if desig and not getattr(args, 'offline', False):
            _auto_setter(args, changes)('comet_designation', desig)
    return changes


def _apply_free_diagnostics(args) -> List[str]:
    """Turn on diagnostics that cost effectively nothing.

    ``--auto`` is on by default, so anything switched on here runs for every
    user on every run. The bar is therefore "free and harmless", not merely
    "useful" -- features with real runtime cost stay opt-in and are only
    *suggested* (see ``suggest_optional_features``).

    ``--uncertainty-map`` qualifies, with two honest caveats. It is cheap, not
    free: the sigma-emitting native kernel measured ~0.135 s against 0.049 s
    for the plain combine at N=20, 1200x1600x3 (it is a sibling kernel that
    also accumulates the per-pixel weight sum) -- small in absolute terms, and
    only on ``--stack-method ivw``. And it is not silent: it writes a new
    ``<output>_sigma.fits`` into the user's output directory, which the change
    line below says. It is meaningless for every other combine (only ivw has
    an exact analytic per-pixel variance), so this does nothing elsewhere.
    """
    changes: List[str] = []
    _explicit = getattr(args, '_explicit_cli_dests', set())

    if (getattr(args, 'stack_method', None) == 'ivw'
            and 'uncertainty_map' not in _explicit
            and not getattr(args, 'uncertainty_map', False)):
        args.uncertainty_map = True
        changes.append("uncertainty_map  False -> True (cheap with --stack-method ivw; writes <output>_sigma.fits)")

    return changes


def _session_fov_deg(session_info) -> Optional[float]:
    """Longest field-of-view axis, in degrees, from a session's own solve."""
    try:
        axes = [float(v) for v in (getattr(session_info, 'fov_x_rad', None),
                                   getattr(session_info, 'fov_y_rad', None))
                if v is not None]
        return math.degrees(max(axes)) if axes else None
    except (TypeError, ValueError):
        return None


def suggest_optional_features(args, weights: Optional[Dict[str, float]] = None,
                              session_info=None) -> List[str]:
    """Opt-in features this run looks like it would benefit from.

    Advice only -- nothing here is switched on. These all carry a real cost
    (extra runtime, extra output files) or need input the pipeline cannot
    invent, so the user decides. Returned as ready-to-paste flag text.
    """
    suggestions: List[str] = []
    weights = weights or {}
    _explicit = getattr(args, '_explicit_cli_dests', set())

    # The physical sky model needs a session solve + GPS + timestamp, AND a
    # wide enough field. Below _MIN_FIELD_OF_VIEW_DEG it declines outright
    # (the components are too collinear to separate), so suggesting it on a
    # typical ~1 degree telescope field -- exactly where it is most likely to
    # be suggested, since that is where extended targets get imaged -- would
    # send the user to try a flag that falls straight back to DBE.
    extended = (weights.get('galaxy', 0.0)
                + weights.get('emission_nebula', 0.0)
                + weights.get('reflection_nebula', 0.0))
    has_geometry = bool(session_info is not None
                        and getattr(session_info, 'has_gps', False)
                        and getattr(session_info, 'has_wcs', False))
    fov = _session_fov_deg(session_info) if has_geometry else None
    if (extended > 0.3 and has_geometry
            and fov is not None and fov >= _MIN_FIELD_OF_VIEW_DEG
            and getattr(args, 'bg_method', 'dbe') != 'physical'
            and 'bg_method' not in _explicit):
        suggestions.append(
            f"--bg-method physical   (extended target, {fov:.0f} deg field, with a "
            "session solve + GPS: fits a geometry-constrained sky model that cannot "
            "absorb nebulosity, instead of skipping the sky-residual passes to "
            "avoid that)")

    # --merge already supplies a prior epoch of this exact field, which is
    # precisely what difference imaging needs.
    merge_refs = getattr(args, 'merge', None)
    if merge_refs and not getattr(args, 'transient_detect', None):
        first = merge_refs[0] if isinstance(merge_refs, (list, tuple)) else merge_refs
        suggestions.append(
            f"--transient-detect {first}   (--merge already provides an earlier epoch "
            "of this field: compare them to find novae, outbursts and asteroids)")

    if (getattr(args, 'uncertainty_map', False)
            and not getattr(args, 'uncertainty_propagate', False)):
        suggestions.append(
            "--uncertainty-propagate   (carry the error bars through post-processing "
            "for a real per-pixel confidence map; costs one extra Phase 4 pass per "
            "realization, default 8)")

    return suggestions
