"""Data models and configuration constants."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


class RunCancelled(Exception):
    """Raised at a cooperative checkpoint (``args._cancel_event`` set) to
    unwind a run cleanly -- not a failure. Long-running phases check at safe
    work boundaries; an individual native or numerical operation is not
    preempted."""


def check_cancel(event, message: str = "run cancelled") -> None:
    """Raise ``RunCancelled`` when a run's cooperative cancellation event is set."""
    if event is not None and event.is_set():
        raise RunCancelled(message)


class Config:
    """Central configuration for magic numbers and thresholds."""
    HOT_PIXEL_THRESHOLD = 12.0
    HOT_PIXEL_BAYER_THRESHOLD = 5.0  # Lower for Bayer detection (MAD-based, robust)
    HOT_PIXEL_STAR_SUPPORT = 3.0     # Bayer hot-pixel test: keep a flagged pixel whose neighbours are > this many sigma high (it is a star)
    SPIKE_REJECT_SIGMA = 5.0         # --spike-reject: excess over the 8 same-plane neighbours' median, in plane sigma
    SPIKE_REJECT_CONTRAST = 5.0      # --spike-reject: excess must also be this many times the neighbours' own lift (sharpness)
    SPIKE_REJECT_SUPPORT_FRAC = 0.15 # --spike-reject: a 1-px mosaic neighbour above this fraction of the peak 'supports' it; 3+ of 4 = star
    OVEREXPOSED_FRACTION = 0.10      # Reject a sub with more raw pixels than this at full scale (measured: every normal session on the dev machine <= 2.1%, NGC 2244; overexposed SWAN subs 52% and 99.8%)
    CA_MIN_SHIFT_PX = 0.25           # Session CA below this: skip the correction warp entirely
    SESSION_CFA_MIN_FRAMES = 12      # Fewer lights than this: per-frame CFA equalisation, not one session estimate
    SESSION_CFA_PROBE_FRAMES = 8     # Frames spread through the session that the estimate is taken from
    MERGE_MIN_OVERLAP = 0.25        # --merge: min warped-footprint overlap before refusing
    MERGE_MIN_CORRELATION = 0.15     # --merge: min aligned-vs-new luminance correlation
    WHITE_PATCH_PERCENTILE = 99.5
    CROP_MARGIN = 2
    CENTROID_PERCENTILES = [95, 90, 85, 80]
    LARGE_SHIFT_WARNING_FRAC = 0.1   # x the frame's shorter side
    MIN_RECOMMENDED_FRAMES = 10
    PREVIEW_JPEG_QUALITY = 95
    PREVIEW_STRETCH_PERCENTILES = (1, 99)
    # Lowest preview white point, in sky sigma above the sky median. The white
    # point is the 99.5th luminance percentile, which on a small target in an
    # empty field (a galaxy covering ~0.5% of the frame) falls on barely-above-sky
    # pixels: measured 5.3 sigma (Black Eye) and 6.8 sigma (Sunflower), so sky
    # noise spanned the whole display range (a field of white speckles) and the
    # galaxy core clipped flat. 50 sigma shows their rings/arms on a clean sky;
    # frames where the percentile is already higher (Crab +70 sigma) are
    # unchanged, Hercules (+37) nearly so. 100 sigma started to dim the galaxies.
    PREVIEW_WHITE_MIN_SIGMA = 50.0
    # Display level (0-1) the preview puts the sky at, at least: the black point is lowered until
    # the frame's median renders this bright (io_fits.sky_level_black_sigma), never raised. The
    # presets' black points (0 to +3 sky sigma) clipped the empty sky to black: after the learned
    # deconvolver the sky noise left is so small that 92% of the Whirlpool sample's picture sat at
    # 0-2 of 255, and the galaxy's faint outer light with it. 10/255 reads as near-black and still
    # shows the halo (under 1% of the Whirlpool at 0-2); 20/255, the first default, was judged too grey
    # beside the old black sky, and 6 left 4% black (2026-12-28, dev-notes/phase4-quality.md).
    # --preview-sky-level 0 turns it off.
    PREVIEW_SKY_LEVEL = 10.0 / 255.0
    # After the learned denoiser the floor above is taken on the pre-denoise sigma /
    # sqrt(noise_scale), but never below this fraction of it (io_fits._preview_white).
    # Five stacks (2026-12-02, galaxies noise_scale 2.0-7.1): at 0.5 Black Eye's halo
    # 8-16 sigma above sky went from 3 to ~8 L* over the sky and Sculptor's outer disk
    # from 6 to 16; at 0.3 both cores turned white.
    PREVIEW_WHITE_FLOOR_DENOISED_MIN = 0.5
    # Highlight roll-off above the preview white point, for an *extended* bright
    # region (a nebula core) rather than star cores: on a real Orion stack the
    # 99.5th-percentile white point sat at 68k ADU against a core reaching 166k,
    # so the whole Trapezium region (25.6k connected pixels, 0.44% of the frame)
    # clipped flat white while the FITS showed its structure. Applied when the
    # largest connected region above white covers at least
    # PREVIEW_ROLLOFF_MIN_AREA of the frame (Orion 0.44%, the Ring Nebula M57
    # 0.037%; star cores only on Black Eye / Whirlpool / a dense Flaming Star
    # field: 0.003-0.012%; 0.1% left all of M57 flat white; 0.02% missed a
    # 250 s dual-band M57 combine at 0.0199% by two pixels, its whole ring a
    # flat green disc). A saturated bright star can pass too (Mizar 0.078%):
    # harmless, its core rolls off instead of clipping. Below white the
    # usual curve is scaled into [0, KNEE]; above it a log curve of STRENGTH
    # maps white..p99.99 into [KNEE, 1].
    PREVIEW_ROLLOFF_MIN_AREA = 0.00015
    # ...and at least this many pixels: on a small frame 0.1% is one bright star
    # (largest star region on the real stacks above: 701 px; Orion's core 25.6k).
    PREVIEW_ROLLOFF_MIN_PIXELS = 1000
    PREVIEW_ROLLOFF_KNEE = 0.85
    # `preserve` stretch: chroma fades to white as the displayed luminance goes
    # from this level to 1 (flat saturated blue discs on Orion's stars/Trapezium
    # otherwise).
    PREVIEW_PRESERVE_WHITE_START = 0.7
    PREVIEW_ROLLOFF_STRENGTH = 8.0
    # When the region above white is most of the object (a small bright planetary
    # nebula on empty sky), the band [KNEE, 1] is all of it: the dual-band M57
    # (ring 2.4-3.6x white, centre 1.1-1.4x) rendered as one flat teal disc, its
    # [O III] green at 1.34x luminance clipping the band to one value. Measured
    # as the fraction of the object (pixels > sky + 10 sigma connected to the
    # region) above white -- M57 0.80 / 0.88 (dual-band / Clear), Orion and
    # omega Cen 0.10, the Pleiades 0.27 -- the knee moves from KNEE to
    # TARGET_KNEE between the two fractions, and in the colour-preserving
    # stretch the band's top drops to 1 / (the region's median largest-channel
    # to luminance ratio) so the brightest colour reaches 1 without clipping.
    PREVIEW_ROLLOFF_TARGET_KNEE = 0.45
    PREVIEW_ROLLOFF_TARGET_FRACTION = (0.4, 0.75)
    # In that same case (a frame-filling bright nebula) the GHS curve is made
    # strong enough that the lower quartile of the clearly-above-sky pixels
    # displays at this level (galaxy and star-field presets land at 0.13-0.17
    # with their own settings; Orion's outer wings needed ~0.25), with b capped.
    PREVIEW_NEBULA_FAINT_LEVEL = 0.25
    PREVIEW_NEBULA_MAX_B = 500.0
    # The same lift for a diffuse nebula that fills the frame without rising above the white
    # point (no roll-off: the brightest pixels are stars, as in 10 h of Soul Nebula H-alpha that
    # rendered dim): used when at least this share of the frame, star-filtered, is clearly above
    # the sky (io_fits._diffuse_extent). Nebula presets only (black_sigma <= 0). Measured
    # 2026-12-06 on 14 stacks: Soul Ha 0.33, California 0.063, Eastern Veil 0.054, Crab 0.026 (a
    # compact nebula, left alone); faint-region L* Soul 7.3 -> 10.6, California 5.9 -> 7.0, for
    # 17-55% more visible sky noise. Galaxy, cluster and star-field presets never reach it.
    PREVIEW_DIFFUSE_NEBULA_FRAC = 0.05
    # The automatic white point (white_pct None): this luminance percentile, and in that diffuse
    # nebula case a higher one. There the brightest pixels are stars, no roll-off holds their
    # cores back, and the lift's strength is solved again for the new white point, so the nebula
    # keeps its level. Measured 2026-12-23, 99.5 -> 99.97: star centres shown pure white 57 -> 8%
    # (DWARF mini Rosette) and 35 -> 10% (one California Nebula field), their colour (max - min) /
    # max 0.00 -> 0.17 and 0.06 -> 0.14, the brightest nebula 47 -> 40 and 35 -> 34 L*, the faint
    # half no darker. The case is decided at PREVIEW_WHITE_PCT: a flat 99.97 took fields of the
    # California, the Eastern Veil and the Pleiades out of the nebula cases and rendered them
    # nearly black. The first of these the curve can follow within PREVIEW_NEBULA_MAX_B is used
    # (very bright stars over a faint nebula need more than that at 99.97).
    PREVIEW_WHITE_PCT = 99.5
    PREVIEW_NEBULA_WHITE_PCT = (99.97, 99.95, 99.9, 99.8)
    # The automatic white point of a galaxy, a globular cluster or a planetary nebula (black_sigma >
    # 0) whose core is above it (io_fits._raised_core_white). The roll-off's top is the 99.99th
    # percentile, which stars set (13-21x white on M64, M27, M31) where the cores reach 2-4x: each
    # core got 0.85-0.90 of the display, M15's one flat grey. White goes up until the core's bright
    # end (the 95th percentile of the region above white) shows at LEVEL, but no further than
    # MAX_RAISE times that end, and the curve is made stronger so the outer parts keep their level.
    # The region must cover MIN_AREA of the frame and MIN_PIXELS (M77 486 px, 0.008%; M51 889 px), and
    # its bright end be at most MAX_PEAK times its median: 1.6-5.5 on thirteen cores, 6.6-39 on the
    # largest bright star of galaxy and cluster fields (Mirach 9.7; measured 2026-12-27).
    PREVIEW_CORE_WHITE_MIN_AREA = 0.000065
    PREVIEW_CORE_WHITE_MIN_PIXELS = 400
    PREVIEW_CORE_WHITE_MAX_PEAK = 6.0
    PREVIEW_CORE_WHITE_LEVEL = 0.88
    PREVIEW_CORE_WHITE_MAX_RAISE = 2.0
    # A core of a strong colour (median (max - min) / max of the region above MAX_COLOR) needs white
    # at least HEADROOM times its bright end, or it is left to the roll-off, which keeps the colour:
    # the Ring Nebula (0.49, 1.06x) came out white. M27 0.40, 1.7x; M31 0.34, 1.4x; clusters 0.08-0.20.
    PREVIEW_CORE_WHITE_MAX_COLOR = 0.3
    PREVIEW_CORE_WHITE_HEADROOM = 1.2
    # Extended clipped core (io_fits._feather_clipped_core): the largest connected
    # region at >= LEVEL of the image's peak luminance, when it has at least
    # MIN_PIXELS (Orion's Trapezium plateau ~15k px; saturated star cores a few
    # hundred), has its outline feathered over SCALE x its equivalent radius.
    PREVIEW_CORE_FEATHER_LEVEL = 0.9
    PREVIEW_CORE_FEATHER_MIN_PIXELS = 2000
    PREVIEW_CORE_FEATHER_SCALE = 0.11
    # --stretch noisefloor: the GHS strength is solved so one sky sigma spans
    # this many display levels (of 255) at the sky, the black point sitting
    # BLACK_SIGMA sky sigmas below the sky median. Starting values (2026-10,
    # synthetic data only, not yet tuned on real stacks): ~4 levels keeps the
    # grain visible but quiet, and 2.5 sigma clips almost no sky to black.
    PREVIEW_NOISE_LEVELS = 4.0
    PREVIEW_NOISE_BLACK_SIGMA = 2.5
    # --stretch oklab: chroma is compressed toward white over display lightness
    # KNEE..1 by up to MAX_DESAT (the rest of an out-of-gamut colour is fitted
    # by dimming, which keeps star colour), and capped at MAX_SATURATION x L.
    PREVIEW_OKLAB_KNEE = 0.75
    PREVIEW_OKLAB_MAX_DESAT = 0.5
    PREVIEW_OKLAB_MAX_SATURATION = 1.0
    # --stretch clahe: contrast-limited adaptive histogram equalisation of the
    # GHS preview's luminance, TILES x TILES tiles, CLIP x the uniform bin
    # count, blended in at STRENGTH where there is signal and no star.
    PREVIEW_CLAHE_TILES = 8
    PREVIEW_CLAHE_CLIP = 2.0
    PREVIEW_CLAHE_STRENGTH = 0.5
    # Colour calibration of a stack with clipped star cores: a channel has a
    # clipped plateau when at least this many separate regions (stars) sit within
    # 2% of its maximum. Saturated cores stack to nearly one level (six on a real
    # Sunflower stack within 1.7%); a smooth unclipped galaxy core near the
    # maximum is one region, and unclipped star peaks rarely agree to 2%.
    CLIP_PLATEAU_MIN_STARS = 3
    # Raw clipped samples (debayer.raw_clip_mask): at least this many within 0.2% of the
    # frame's raw maximum make it a sensor ceiling; samples within RAW_CLIP_MARGIN of it
    # count as clipped (the Seestar writes G's ceiling 65520 and R/B's 65535); the
    # neutralised area grows by RAW_CLIP_GROW px, the debayer's reach (RCD reads 5x5).
    # Under a bright sky (maximum below four times the median) the samples within 0.2% of the
    # maximum must outnumber those 0.2-2% below it RAW_CLIP_PILEUP times. On 430 such Origin
    # lights 418 gave 4 or more and 12, whose sky itself reaches the ceiling (median above
    # 43000; a mask would grey its noise peaks), 2 or less; a smooth tail gives about 0.1.
    RAW_CLIP_MIN_SAMPLES = 4
    RAW_CLIP_PILEUP = 3.0
    RAW_CLIP_MARGIN = 0.01
    RAW_CLIP_GROW = 2
    PREVIEW_MAX_DIMENSION = 8192
    TILE_SIZE = 256  # Tile size for tiled sigma-clip (pixels)
    # Match every aligned frame's sky (per channel, a constant) to the session mean before
    # the combine: a rejection combine over frames whose sky differs by more than their noise
    # (twilight, moonrise) is otherwise up to 3x noisier. Off only for experiments and tests.
    STACK_SKY_MATCH = True
    FWHM_CUTOUT_RADIUS = 10  # Cutout radius for FWHM measurement
    FWHM_MAX_STARS = 50  # Max stars to measure for FWHM
    ARCSINH_STRETCH_FACTOR = 5.0  # Default arcsinh stretch factor
    STAR_MASK_MAX_STARS = 500  # Max stars for mask generation
    AFFINE_MAX_STARS = 80  # Max stars for affine matching
    REG_MIN_STARS = 12  # Registration catalog thinner than this is re-detected at lower thresholds (noisy/hazy subs)
    AFFINE_MATCH_RADIUS = 10.0  # Max pixel distance for star matching
    AFFINE_MAX_ROTATION_DEG = 20.0  # A fit rotating more than this needs many matched stars (registration.credible_fit)
    AFFINE_SUPPORT_MIN_STARS = 8     # ... at least this many,
    AFFINE_SUPPORT_MIN_FRAC = 0.25   # ... and this share of the shorter star list (real frames 40 deg apart: 0.7-0.8)
    MAX_REALISTIC_SHIFT_FRAC = 0.3  # Reject a shift/affine translation exceeding this fraction of frame W/H (bad match, not real drift)
    GPU_PHASE1_WORKER_MB = 450.0   # VRAM per thread: raw+cal+green_eq+debayer+hotpix+wb peak
    GPU_FFT_WORKER_MB = 800.0      # VRAM per thread for padded complex128 FFT
    GPU_ALIGN_WORKER_MB = 250.0    # VRAM per thread for ndimage.shift on 3-ch image
    GPU_VRAM_RESERVE_MB = 768.0    # Reserved for CuPy kernel cache / driver / masters
    GPU_POOL_FREE_INTERVAL = 32    # Free CuPy memory pool every N completed GPU frames
    RL_PSF_CUTOUT_RADIUS = 15      # Radius for star cutouts used in PSF estimation
    RL_PSF_MAX_STARS = 30          # Max stars to sample for PSF building
    RL_PSF_MIN_STARS = 5           # Min successful fits for reliable PSF
    RL_PSF_SIZE = 31               # Output PSF kernel size (odd)
    RL_DEFAULT_ITERATIONS = 15     # Default Richardson-Lucy iterations
    # Anisotropic diffusion edge threshold, in units of the image's sky sigma
    # (postprocess._aniso_kappa). It was a fixed 30 ADU, which against stack
    # sky sigmas of ~35-100+ ADU meant a different filter on every session.
    # 1.0 trades noise against detail. tools/bench_denoise_quality.py's
    # curvelet+aniso chain (option 2, 15 iterations, six synthetic scenes):
    # fine structure kept 0.95-1.0 at 0.5, 0.80-0.93 at 1.0 (0.80 on the noisy
    # nebula), 0.62-0.84 at 2.0. tools/bench_phase4.py on real nebula stacks:
    # display sky noise roughly halves per doubling (Veil 6.1 / 3.0 / 1.5,
    # Crab 2.7 / 1.4 / 0.6 at 0.5 / 1 / 2). The old fixed 30 ADU was 3 sigma on
    # Veil, 0.65 on Crab and 0.3 on Trifid -- three different filters.
    ANISO_KAPPA_SIGMA = 1.0
    BORDER_FRAC = 0.12             # Fraction of image border used for sky reference

    # Dynamic Background Extraction (DBE)
    DBE_PATCH_SIZE = 64            # Candidate background patch size in pixels
    DBE_MASKED_FRAC_THRESH = 0.30 # Max allowed emission-masked fraction per patch
    DBE_OUTLIER_SIGMA = 2.5       # Robust-fit outlier tolerance (scales the Tukey biweight cutoff)
    DBE_OUTLIER_ITERS = 3         # IRLS reweighting passes in the surface fit
    DBE_MIN_SAMPLES = 20          # Min accepted patches before falling back to mesh
    DBE_MAX_SAMPLES = 4000        # Sample cap (local regression is O(N) per eval point)
    DARK_SCALE_PROBE_FRAMES = 12     # dark_scale.py: lights calibrated to fit the session's dark glow scale
    DARK_SCALE_MIN_FRAMES = 6        # shorter sessions keep the exposure-ratio scale
    DARK_SCALE_MIN_PROBES = 4        # fits that must succeed before a verdict
    DARK_SCALE_BLOCK = 64            # px: block medians (stars and noise fall out)
    DARK_SCALE_MAX_DELTA = 0.8       # a correction above +0.8 is not glow, it is a bad fit
    DARK_SCALE_MIN_DELTA = -1.15     # below -1 the dark would be added back: refuse (a scale of 0 is -1)
    DARK_SCALE_ISO_MIN_DELTA = -0.5  # dark at another ISO: at least half the scale the two gains predict
    DARK_SCALE_MAX_SE = 0.1          # median standard error of the fit
    DARK_SCALE_MAX_SPREAD = 0.1      # std of the per-probe fits
    DARK_SCALE_PRIOR_SD = 1.0        # shrinkage prior: delta * tau^2 / (tau^2 + se^2); weak, since a cold
                                     # session's delta is near -1 (Markarian 19-21 C: -0.93 +/- 0.08)
    DARK_SCALE_MIN_APPLY = 0.02      # smaller corrections are left out (warm sessions: unchanged)
    WING_MASK_K = 0.5            # Star-wing mask for background sampling: a star is masked out
                                 # to where its radial profile falls below K x the pixel noise
                                 # (background._star_wing_radius). A bright star's r^-2.5 wing
                                 # (Infante-Sainz+ 2020) stays well above the 0.01 sigma a
                                 # background patch median resolves long after the fixed
                                 # 4 px FWHM mask has ended
    WING_MASK_MAX_RADIUS = 120   # px: profile window / mask radius cap
    WING_MASK_MAX_STARS = 120    # brightest stars profiled (cost ~10 ms each)
    WING_MASK_MIN_PEAK_SIGMA = 15.0  # skip stars whose core is below this x pixel noise
    WING_MASK_MAX_AREA_FRAC = 0.20   # stop widening masks once their summed disc area passes this
    DBE_DENSE_FIELD_THRESH = 0.70 # Emission-mask coverage above which dense-field fallback is used
    DBE_FIT_SIGMA_PATCHES = 1.25  # Local-regression Gaussian bandwidth, in units of patch_size
    DBE_HALPHA_SIGMA = 3.0        # H-alpha excess mask threshold (dbe_halpha_mask; --auto, emission nebulae)
                                  # (swept 1.0-2.0 on real data: 1.0-1.25 matches the old RBF's
                                  # large-scale flatness; larger trades flatness for smoothness)

    # Total Variation deconvolution
    TV_LAMBDA = 0.02                # TV regularisation weight
    TV_ITERATIONS = 50              # Gradient descent steps

    # Strehl / atmospheric dispersion
    STREHL_CUTOUT_RADIUS = 20       # Cutout half-size for Strehl measurement
    DISP_CUTOUT_RADIUS = 10         # Cutout half-size for dispersion centroid

    # Brenner / wavelet entropy quality metrics
    WAVELET_ENTROPY_LEVELS = 4      # Wavelet decomposition levels for entropy ratio

    # Zernike PSF decomposition
    ZERNIKE_CUTOUT_RADIUS = 15      # Half-size for Zernike PSF cutout extraction
    ZERNIKE_MAX_ORDER = 4           # Max radial order (covers 15 modes: piston through spherical)
    ZERNIKE_MAX_STARS = 15          # Stars to sample for Zernike decomposition

    # Registration enhancements
    SHIFT_OUTLIER_SIGMA = 3.5       # MAD-sigma threshold for pre-registration outlier rejection
    REG_RESIDUAL_MAX_PX = 1.5       # Floor for the post-registration centroid RMS reject threshold (px)
    REG_RESIDUAL_SIGMA_MULT = 3.0   # Threshold = max(floor, this * expected centroid noise sigma)
    REG_RESIDUAL_MAX_PX_CAP = 6.0   # Ceiling: never waive the check past this, even on very noisy subs
    ALIGNMENT_CENTRALITY_WEIGHT = 0.3   # Blend weight: 0=pure quality score, 1=pure centrality

    # Patch-based local registration (lucky imaging mode)
    PATCH_GRID_SIZE = 8             # NxN grid for patch quality map (8x8 = 64 patches)
    PATCH_MIN_SIZE = 64             # Minimum patch dimension in pixels

    # Elastic (non-rigid, per-patch) local registration -- corrects spatially-varying
    # distortion (differential atmospheric refraction, field rotation, tube flexure) a
    # single global affine per frame can't fix. Provisional/unvalidated against real
    # data (unlike DBE_FIT_SIGMA_PATCHES's real-data sweep) -- revisit after testing.
    LOCAL_WARP_MIN_STARS = 12           # Min matched stars to attempt a per-frame fit;
                                         # below this, fall back to affine-only unchanged
    LOCAL_WARP_MAX_DISPLACEMENT_PX = 8.0  # Clamp on fitted displacement magnitude (px);
                                           # also drives calc_common_crop's safety margin
    LOCAL_WARP_GRID_SIZE = 24           # Coarse (Gc,Gc) field grid, sampled on demand by
                                         # consumers -- never materialised at full res
    LOCAL_WARP_BANDWIDTH_FRAC = 0.35    # Gaussian local-regression bandwidth as a fraction
                                         # of min(H,W) -- displacement varies on far larger
                                         # spatial scales than DBE's background patches,
                                         # from far sparser samples (dozens of stars vs
                                         # thousands of patches)
    LOCAL_WARP_OUTLIER_SIGMA = 2.5      # Tukey-biweight IRLS outlier tolerance
    LOCAL_WARP_OUTLIER_ITERS = 3        # IRLS reweighting passes

    # Comet tracking / nucleus detection
    COMET_DOG_SIGMA_SMALL = 2.0     # DoG small sigma (suppresses point sources)
    COMET_DOG_SIGMA_LARGE = 10.0    # DoG large sigma (enhances diffuse coma core)

    # Robust-PCA (Principal Component Pursuit) master calibration frames
    ROBUST_PCA_MIN_FRAMES = 5       # Below this, the low-rank/sparse split is
                                     # underdetermined -- make_master falls back to median
    ROBUST_PCA_AUTO_MAX_FRAMES = 25 # --auto only auto-upgrades median->robust_pca for a
                                     # calibration type at or below this frame count.
                                     # History: originally set to 10 after an N=20 real-
                                     # shape (2048x3056 mono) measurement of 1264s/~21min
                                     # was judged too slow for a silent --auto default, and
                                     # N=15's ~717s/~12min (extrapolated then, from a
                                     # measured N^1.42 exponent) was judged not worth
                                     # widening for. Both those costs were dominated by
                                     # robust_pca_decompose's per-iteration plain-numpy
                                     # elementwise arithmetic -- once that got fused into
                                     # native kernels (robust_pca_pre_svd_input/_iterate,
                                     # the L-update matmul routed through small_times_wide;
                                     # see CHANGELOG "Several real perf fixes"), the SVD
                                     # step dominates more and the real N-exponent measured
                                     # steeper (~N^1.91, tools/bench_robust_pca_scale.py) --
                                     # but the *absolute* cost dropped enough that it no
                                     # longer matters: direct real-shape measurements
                                     # (same 2048x3056 mono frames, tested up to N=30 for
                                     # a fit, not just extrapolated) gave N=10 45s, N=15
                                     # 89s, N=20 164s, N=25 258s, N=30 377s/~6.3min --
                                     # i.e. today's N=25 costs less than half of what N=10
                                     # cost when this threshold was first judged tolerable.
                                     # Widened to 25 on that basis; N=30's ~6.3min sits
                                     # right at the old N=10 tolerance bar, so left as the
                                     # next candidate rather than taken now. Opt-in via
                                     # --master-method robust_pca above this frame count
                                     # regardless
    ROBUST_PCA_MAX_ITERS = 50       # IALM iterations (each is one economy SVD of an
                                     # (N, H*W*C) matrix, via src.robust_pca's
                                     # Gram-matrix-trick + native gram_matrix_wide/
                                     # small_times_wide kernels -- ~9x over a direct
                                     # np.linalg.svd call on a realistic problem shape
                                     # (N=20, P=18M), ~2.3x end-to-end after the
                                     # non-SVD per-iteration ops that don't benefit;
                                     # measured 1264s/~21min full run, down from
                                     # 2910s/~48.5min pre-optimization. Bounded, not
                                     # adaptive-early-exit beyond the tolerance below)
    ROBUST_PCA_TOL = 1e-7           # Relative Frobenius-norm residual convergence tolerance
    FLAT_SINGLE_MASTER_SIGMA = 4    # Gaussian sigma (px, per Bayer plane) for a flat that is ONE
                                     # file (a pre-averaged library master, n_flat == 1). The
                                     # n-frame rule max(1, 15 // int(sqrt(n))) gives 15 at
                                     # n == 1, blurring an already-clean master like one raw
                                     # frame and erasing its real pixel-response pattern
                                     # (r = 0.22-0.37 with the lights' sensor-locked pattern).
                                     # 158-frame Sunflower A/B: 1.8-3.7% less 16 px sky
                                     # structure at 4, all 36 ratios < 1
    FLAT_FROM_LIGHTS_DOWNSAMPLE = 4 # --flat-from-lights only (never real bias/dark/flat
                                     # robust_pca): block-averages each of the 4 Bayer
                                     # sub-planes by this factor before decomposition,
                                     # cutting P (and the O(N^2 x P) cost) by ~16x -- the
                                     # low-rank content this path actually wants (flat-field
                                     # vignetting, dust motes) is smooth well above a 4-pixel
                                     # scale, unlike a real dark/bias master's per-pixel hot
                                     # pixels, which is why this knob doesn't exist for those.
                                     # Not yet measured end-to-end against a real vignetted
                                     # session (only against a flat synthetic frame with no
                                     # vignetting to recover) -- see robust_pca_master's
                                     # bayer_block_downsample/_upsample for the mechanism.


    # PSF-kernel drizzle resampling
    DRIZZLE_PSF_KERNEL_SIZE = 9     # Tap radius for the drizzle resample kernel when
                                     # --drizzle-kernel psf is set -- deliberately much
                                     # smaller than RL_PSF_SIZE (31): this is a per-pixel
                                     # resample tap count, not a deconvolution kernel
    DRIZZLE_PSF_PHASES = 16         # Subpixel phase quantization per axis for the
                                     # precomputed tap-weight table

    # Iterative back-projection (IBP, Irani & Peleg 1991) super-resolution refinement
    IBP_RELAX = 0.15                # Step-size / damping factor on the per-iteration
                                     # back-projected update. Swept on synthetic
                                     # known-ground-truth super-res data (see
                                     # tests/test_ibp_super_res.py): 0.5 (the original
                                     # guess) reliably makes RMSE *worse*, not better --
                                     # the direction of the update is correct (verified:
                                     # RMSE drops monotonically with relax at a single
                                     # iteration) but 0.5 overshoots. 0.15 consistently
                                     # improved RMSE across 5 synthetic seeds; combined
                                     # with ~5 iterations (RMSE bottoms out there, then
                                     # rises again -- classic IBP noise amplification).
    DRIZZLE_PSF_WIENER_K = 0.02     # Wiener regularization constant for the PSF inverse
                                     # filter the tap table is built from (see
                                     # build_drizzle_psf_table). Using the raw PSF shape
                                     # as the resample kernel measurably BROADENS stars
                                     # (convolving a sigma~2px star with a sigma~2px
                                     # kernel gives sigma*sqrt(2) -- verified empirically,
                                     # not just theory). This value was swept on a
                                     # synthetic Gaussian-PSF star: ~0.03 is close to
                                     # neutral (no broadening), ~0.01 gives ~9% FWHM
                                     # sharpening; noise response stays well-behaved
                                     # (suppressed, not amplified) across that whole
                                     # range, so 0.02 is a conservative middle default,
                                     # not a hard optimum


@dataclass
class FrameInfo:
    path: str
    type: str  # 'light','dark','flat','bias'
    header: dict
    accepted: bool = True
    metrics: Optional[Dict] = None
    shift: Tuple[float, float] = (0.0, 0.0)


@dataclass
class ProcessingStats:
    """Track timing and statistics during processing."""
    start_time: float = field(default_factory=time.time)
    calibration_time: float = 0.0
    quality_time: float = 0.0
    registration_time: float = 0.0
    stacking_time: float = 0.0
    post_processing_time: float = 0.0
    total_frames: int = 0
    accepted_frames: int = 0
    rejected_frames: int = 0
    errors: List[Tuple[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    output_shape: Optional[Tuple[int, int]] = None
    cropped_pixels: Optional[Tuple[int, int]] = None
    peak_memory_mb: float = 0.0

    def total_time(self) -> float:
        return time.time() - self.start_time

    def add_error(self, path: str, error: str):
        self.errors.append((path, error))

    def add_warning(self, warning: str):
        self.warnings.append(warning)
