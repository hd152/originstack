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

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

from src.models import Config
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
    # The sky under each frame (quality._block_sky_level); a frame measured before that metric
    # existed (an old checkpoint) falls back to its median.
    measured = [f.metrics for f in final if f.metrics]
    sky_vals = [float(m.get('sky_level', m.get('background', 0.0))) for m in measured]
    # p99 - p01 in noise sigmas: in ADU it was thousands on Origin frames (tens on a 12-bit DWARF)
    # against anchors of 40-220, and outweighed every other signal in the blend distance.
    dr_sigma = [(float(m.get('p99', 0.0)) - float(m.get('p01', 0.0)))
                / max(float(m.get('noise', 0.0) or 0.0), 1e-6) for m in measured]
    return {
        'median_sky':         float(np.median(sky_vals)) if sky_vals else 0.0,
        'median_dr_sigma':    float(np.median(dr_sigma)) if dr_sigma else 0.0,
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
        'depth_frames':       stack_depth_frames(final),
        'median_ellipticity': float(np.median(ellip_vals)) if ellip_vals else 0.0,
    }


# The depth rules below were set on Origin sessions of 10 s subs, so their frame counts stand for
# that much light: 20 frames = 200 s. A session of 60 s DSLR subs reaches them in a sixth of the
# frames (stack_depth_frames).
DEPTH_SUB_S = 10.0


def stack_depth_frames(final: list) -> float:
    """How deep the stack of *final* is, in 10 s subs (``DEPTH_SUB_S``): its total exposure over
    10 s when every frame has an EXPTIME, else the frame count."""
    exps = []
    for f in final:
        try:
            e = float((getattr(f, 'header', None) or {}).get('EXPTIME') or 0)
        except (TypeError, ValueError):
            e = 0.0
        if not e > 0:
            return float(len(final))
        exps.append(e)
    return float(sum(exps)) / DEPTH_SUB_S if exps else 0.0


def cap_preview_black_sigma(pbs: float, depth_frames: float) -> float:
    """The preview black point a stack ``depth_frames`` deep (``stack_depth_frames``) may use:
    softened to 1 sigma below 20 and to 2 below 60, never raised (rule 13 below)."""
    if pbs > 1.0 and depth_frames < 20:
        return 1.0
    if pbs > 2.0 and depth_frames < 60:
        return 2.0
    return pbs


# ---------------------------------------------------------------------------
# Classification signals
# ---------------------------------------------------------------------------

def _compute_signals(agg: dict) -> dict:
    # Excesses are measured above the sky (quality._block_sky_level), not above the frame median:
    # until 2026-12 ``bg`` was the median itself, so median_filling (p50 - median) was always 0.
    bg    = agg.get('median_sky', agg['median_background'])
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
        # in noise sigmas (``median_dr_sigma``), not ADU
        'dynamic_range':     round(agg.get('median_dr_sigma', agg['mean_dynamic_range']), 2),
        'snr':               agg['mean_snr'],
        'fwhm':              agg['mean_fwhm'],
        'strehl':            round(agg['mean_strehl'], 3),
        'dispersion':        round(agg['mean_dispersion'], 3),
        'n_frames':          agg['n_frames'],
        'depth_frames':      round(float(agg.get('depth_frames', agg['n_frames'])), 1),
        'median_ellipticity': round(agg['median_ellipticity'], 3),
    }


# ---------------------------------------------------------------------------
# Target classification
# ---------------------------------------------------------------------------

def _classify(sig: dict) -> str:
    """The target type the frames' pixels alone point to: always ``'unknown'``, since a sub's
    signals cannot tell one type from another (see the comment above ``_blend_weights``). The
    displayed label comes from the metadata. Until 2026-12 this was a chain of thresholds on
    those signals, which on the sample sessions read Stephan's Quintet as a Wide Field and M27 as
    a Star Field (their names won, so the label was right there)."""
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
        # No sky level: the frame's median is the star cloud, already lifted by the -3 above;
        # a floor on it would grey the dark nebulae it shows up.
        ('preview_sky_level',       0.0),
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
# Blend weights: every parameter is blended across the 8 preset rows above
# (_apply_dynamic_settings), each type weighted by how likely the target is
# to be that type.
#
# The likelihood comes from the target's metadata (session name, OBJECT
# header, folder, catalogue, SIMBAD: target_inference), not from the frames'
# pixels. Until 2026-12 an inverse-distance blend over the per-frame signals
# above (_compute_signals) was meant to supply it, with the metadata as a
# boost on top. Those signals were mis-measured (median_filling was always
# 0; dynamic_range was in ADU and outweighed the rest), so that blend came
# out flat, 12-15% per type on every session, and the boost alone decided:
# 75% for a target named with confidence 1, the rest shared out evenly.
# Measured correctly on the 14 sample sessions they still cannot tell one
# type from another: on a 10 s Origin sub, p75 sits 0.68-0.93 sigma and p95
# 1.7-1.9 sigma above the sky on every target, against 0.674 and 1.645 for
# pure Gaussian noise -- a sub is too shallow for its percentiles to see the
# target. So the weights now say plainly what they amounted to: an even base
# share per type, the inferred type's raised by its confidence. The preset
# values above were all tuned by eye under that 75/25 mix, which this keeps.
# Telling types apart from pixels would need the stack, not the subs.
# ---------------------------------------------------------------------------

# The inferred type's share is raised by 1 + PRIOR_BOOST * confidence^2 before
# normalizing: confidence 1 -> 75%, 0.85 -> 69%, 0.4 -> 37% of the blend.
PRIOR_BOOST = 20.0


def _blend_weights(prior_type: Optional[str] = None,
                   prior_confidence: float = 0.0) -> Dict[str, float]:
    """Weight per target type (sums to 1): an even share each, the metadata's
    ``prior_type`` raised by ``prior_confidence`` (``PRIOR_BOOST``). The
    per-frame signals are not an input: they cannot tell types apart (see
    above). With no prior every type weighs 1/8, so each blended parameter is
    the presets' average and each on/off choice the presets' majority."""
    raw: Dict[str, float] = {t: 1.0 for t in TARGET_LABELS}
    if prior_type in raw and prior_confidence > 0:
        raw[prior_type] *= 1.0 + PRIOR_BOOST * max(prior_confidence, 0.0) ** 2
    total = sum(raw.values()) or 1.0
    return {t: w / total for t, w in raw.items()}


def user_set_dests(args) -> set:
    """Settings the user chose, which --auto must leave alone: flags typed on the command line
    (and ``--config KEY=VALUE``), and every value a ``--preset`` or a ``--config`` file set
    (``cli._mark_user_set``). Before 2026-12 only the first counted, so --auto overwrote a preset's
    stretch and denoiser, and a saved ``_config.toml`` replayed with ``--config`` came out
    different from the run that wrote it."""
    return (set(getattr(args, '_explicit_cli_dests', None) or ())
            | set(getattr(args, '_preset_config_dests', None) or ()))


def _auto_setter(args, changes: List[str]):
    """``_set(attr, val)``: apply an --auto choice to ``args`` and log it in
    ``changes``, unless the user set ``attr`` (``user_set_dests``)."""
    explicit = user_set_dests(args)

    def _set(attr: str, val: object) -> None:
        if attr in explicit:
            return  # user set this flag explicitly on the CLI — it wins over auto
        old = getattr(args, attr, None)
        if old != val:
            setattr(args, attr, val)
            changes.append(f"{attr}  {old!r} -> {val!r}")
    return _set


def _apply_dynamic_settings(
    weights: Dict[str, float], args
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
    _explicit = user_set_dests(args)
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

    # (removed 2026-12) A star-field blend with FWHM > 4 px used to switch Richardson-Lucy
    # on. A field of many stars is where RL rings worst (every star gets a dark moat: the
    # globular cluster and galaxy presets keep it off for that reason), and the learned
    # deconvolver takes these fields anyway; it was reached only with an explicit --denoiser
    # or without the network's weights. --deconvolve rl still asks for it.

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

def _apply_quality_settings(sig: dict, args) -> List[str]:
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
    #     Depth is the stack's exposure in 10 s subs (stack_depth_frames), not its
    #     frame count: 20 one-minute subs are as deep as 120 Origin subs.
    pbs = float(getattr(args, 'preview_black_sigma', 0.0) or 0.0)
    depth = float(sig.get('depth_frames', n) or n)
    capped = cap_preview_black_sigma(pbs, depth)
    if capped != pbs:
        # Stash the preset value so --merge can restore it when the
        # merged depth justifies the deeper-stack clip again.
        setattr(args, '_preview_black_sigma_precap', pbs)
        setattr(args, '_auto_depth_frames', depth)
        _set('preview_black_sigma', capped)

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

    weights = _blend_weights(prior_type=prior_type, prior_confidence=prior_confidence)

    changes: List[str] = []
    changes.extend(_apply_dynamic_settings(weights, args))
    changes.extend(_apply_quality_settings(sig, args))
    changes.extend(_apply_nn_deconvolution(args, weights, agg.get('n_frames')))
    changes.extend(_apply_nn_denoiser(args))
    _offer_plane_background(args, weights)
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
# On a galaxy's own light away from stars (src/galaxy_arms.py): a smaller share of the
# deconvolver, and the colour smoothed after both networks. The share above is chosen for the
# stars; in the arms it left a fine mottle and the colour noise came through as speckle (the
# Whirlpool sample, 2026-12-28: arm colour speckle -45%, star widths and sky unchanged;
# dev-notes/phase4-quality.md, "Softer default look").
NN_DECONV_GALAXY_OBJECT_BLEND = 0.15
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


# A preset or config file names the denoiser by these attributes, the command line by --denoiser /
# --deconvolve: any of them set by the user keeps the learned rules below out.
_DENOISE_DESTS = frozenset({'denoiser', 'deconvolve_mode', 'denoise_curvelet', 'denoise_acdnr',
                            'denoise_bilateral', 'denoise_aniso', 'denoise_nn', 'deconvolve',
                            'deconvolve_nn'})


def _user_chose_denoising(args) -> bool:
    return bool(_DENOISE_DESTS & user_set_dests(args))


def _apply_nn_deconvolution(args, weights: Dict[str, float], n_frames: Optional[int] = None) -> List[str]:
    changes: List[str] = []
    if _user_chose_denoising(args) or getattr(args, 'deconvolve_nn', False):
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
              'denoise_acdnr', 'denoise_bilateral', 'denoise_aniso', 'denoise_nn', 'nn_deconv_object_blend',
              'nn_object_chroma_nr')
    _before = {a: getattr(args, a, None) for a in _attrs}
    _set = _auto_setter(args, changes)
    _set('deconvolve_mode', 'nn')
    _set('deconvolve_nn', True)
    _set('deconvolve', False)                # not Richardson-Lucy as well
    if getattr(args, 'nn_deconv_blend', None) is None:   # an explicit --nn-deconv-blend / --config value wins
        _set('nn_deconv_blend', NN_DECONV_GALAXY_BLEND if galaxy else NN_DECONV_OTHER_BLEND)
    if galaxy:
        if getattr(args, 'nn_deconv_object_blend', None) is None:
            _set('nn_deconv_object_blend', NN_DECONV_GALAXY_OBJECT_BLEND)
        _set('nn_object_chroma_nr', True)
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
def _apply_nn_denoiser(args) -> List[str]:
    changes: List[str] = []
    if _user_chose_denoising(args) or getattr(args, 'deconvolve_nn', False):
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


def _offer_plane_background(args, weights: Dict[str, float]) -> None:
    """Let Phase 4 take ``--bg-method plane`` for a galaxy that runs off the frame
    (``postprocess._apply_auto_plane_background``; the stack that decides does not exist yet).
    A background method the user chose stays. Andromeda, 9 nights, 36 pairs: DBE kept a median
    73% of the galaxy's large-scale light, the plane all of it, and two nights agreed twice as
    well (dev-notes/research-2026-12.md #15)."""
    if ((weights or {}).get('galaxy', 0.0) >= 0.5 and getattr(args, 'bg_method', 'dbe') == 'dbe'
            and 'bg_method' not in user_set_dests(args)):
        args._auto_plane_background = True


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
    _explicit = user_set_dests(args)

    if (getattr(args, 'stack_method', None) == 'ivw'
            and 'uncertainty_map' not in _explicit
            and not getattr(args, 'uncertainty_map', False)):
        args.uncertainty_map = True
        changes.append("uncertainty_map  False -> True (cheap with --stack-method ivw; writes <output>_sigma.fits)")

    return changes


def suggest_optional_features(args, weights: Optional[Dict[str, float]] = None) -> List[str]:
    """Opt-in features this run looks like it would benefit from.

    Advice only -- nothing here is switched on. These all carry a real cost
    (extra runtime, extra output files) or need input the pipeline cannot
    invent, so the user decides. Returned as ready-to-paste flag text.
    """
    suggestions: List[str] = []
    weights = weights or {}
    _explicit = user_set_dests(args)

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
