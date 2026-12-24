<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo.png" alt="OriginStack" width="460">
  </picture>
</p>

<p align="center"><b>Free one-click stacking and processing for the Celestron Origin, the ZWO Seestar S50 and S50 Pro, and any colour camera.</b><br>
From a night of raw frames to a finished image on your own computer: no account, no subscription.</p>

<p align="center">
  <a href="https://github.com/hd152/originstack/releases/latest"><b>⬇ Download for Windows, Mac or Linux</b></a> ·
  <a href="https://apps.microsoft.com/detail/9p7j005gdttn">Microsoft Store</a> ·
  <a href="https://originstack.site/">Website</a> ·
  <a href="https://originstack.site/origin-vs-originstack.html">Ten before/afters</a> ·
  <a href="https://github.com/hd152/originstack/discussions">Questions</a>
</p>

[![CI](https://github.com/hd152/originstack/actions/workflows/ci.yml/badge.svg)](https://github.com/hd152/originstack/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/hd152/originstack)](https://github.com/hd152/originstack/releases/latest)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)](LICENSE)

![Trifid Nebula: the Celestron Origin's own stack on the left, OriginStack's on the right, from the same frames](docs/img/before-after-trifid.jpg)

*Trifid Nebula (M20) from one Origin session. Left: the stack the Origin saves itself (`FinalStackedMaster.tiff`, shown with PixInsight's standard automatic stretch, because the file itself is mid-grey). Right: OriginStack on the same session folder with default settings and no edits afterwards.*

## Get started

1. **Download** the [latest release](https://github.com/hd152/originstack/releases/latest): `OriginStack-<version>-setup.exe` for Windows, the `macos-arm64` (Apple silicon) or `macos-x86_64` (Intel) zip for a Mac, or the Linux tarball. No Python needed. On Windows you can instead install it from the [Microsoft Store](https://apps.microsoft.com/detail/9p7j005gdttn).
2. **Copy a session folder off the Origin** to your computer: the folder the telescope saved for one target, with its FITS frames, kept as it is ([what's in a session folder](https://originstack.site/stack-celestron-origin.html)).
3. **Open OriginStack, pick that folder, press Start.** It calibrates, aligns and stacks, then removes gradients, sets colour from Gaia stars, reduces noise and stretches the result, with settings chosen for your target.

No Origin session to hand? [Try the free sample](https://originstack.site/try-sample-data.html): 41 frames of the Whirlpool Galaxy, with the steps and the result to expect. Want more to practise on or test with? [Fourteen free raw sample sessions](https://originstack.site/sample-sessions.html), one of each kind of target (galaxies, nebulae, two comets, clusters, a narrowband OIII session), 42 to 45 frames each, plus a longer 130-frame Orion Nebula session, on Zenodo under CC BY 4.0.

![The OriginStack window during a run: session folder and settings on the left, the live preview and recent frames on the right](docs/img/app-running-v232-1200.webp)

*The desktop app mid-run: the live log and phase bar on the left, the stack as it builds on the right. [More about the app](#desktop-app)*

**Stuck, or the result looks wrong?** Ask in [Discussions](https://github.com/hd152/originstack/discussions), or use **Report a problem** in the app: it fills in the version, system and log for you, as a GitHub issue or as text to paste into an email or a forum post. Nothing is sent until you send it.

[Changelog](CHANGELOG.md) · [Code signing policy](CODE_SIGNING_POLICY.md) · [Support on Ko-fi](https://ko-fi.com/originstack)

## About

OriginStack is a full-featured Python pipeline for stacking and processing astronomical images, built from scratch: no Astropy, OpenCV, scikit-image, PyWavelets, astroalign, astroquery or ONNX runtime — just NumPy, SciPy and Pillow (plus Qt, through PySide6, for the desktop window). The hot paths run in **Rust**: 80+ multi-threaded native kernels, ~5–150× faster than NumPy/SciPy, about 1.5–1.8× faster end to end on real sessions (see [Performance](#performance)), with a pure-NumPy fallback wherever the module isn't built. It was designed for the Celestron Origin smart telescope, is tested on the ZWO Seestar S50 and S50 Pro, reads DWARF mini and DWARF 3 sessions as the scope saves them, and works with any OSC/DSLR/mirrorless camera. Mono cameras with a filter set (LRGB, Ha/OIII/SII) are stacked per filter and combined into a colour picture. Reads FITS, camera RAW (CR2/CR3/NEF/ARW/DNG/ORF/RW2/RAF/PEF/3FR/MRW/X3F/IIQ — needs `rawpy`), TIFF (needs `tifffile`), XISF, and SER (planetary/lucky-imaging video) — mix and match formats freely within one input directory. The core design principle is a **streaming architecture**: raw frames are loaded, processed and freed a few at a time, and the aligned frames are kept in memory only when there is room for them, otherwise in temporary files, so a long session does not run the computer out of memory.

---

## Sample Results

| Galaxy | Emission Nebula |
|:---:|:---:|
| ![Whirlpool Galaxy (M51)](docs/img/whirlpool-galaxy-m51-celestron-origin.jpg) | ![Omega Nebula (M17)](docs/img/omega-nebula-m17-stacked-celestron-origin.jpg) |
| *Whirlpool Galaxy (M51), eight nights combined* | *Omega Nebula (M17), 114 x 30 s* |

| Emission / Reflection Nebula | Star Cloud |
|:---:|:---:|
| ![Orion Nebula (M42)](docs/img/orion-nebula-m42-celestron-origin.jpg) | ![Sagittarius Star Cloud (M24)](docs/img/sagittarius-star-cloud-m24-celestron-origin.jpg) |
| *Orion Nebula (M42), seven sessions combined* | *Sagittarius Star Cloud (M24), 138 x 10 s* |

All stacked and processed entirely with OriginStack from raw Celestron Origin FITS frames. The Whirlpool and the Orion Nebula were made with version 2.13's default settings from every night of them on hand (8 and 7); `--preset nebula` for the Omega Nebula and `--preset starfield` for the star cloud -- see [Usage Examples](#usage-examples). A multi-night folder is a hierarchical combine: each night is stacked separately, registered onto the deepest one, merged, and post-processed once.

**Sky conditions.** These are backyard/rooftop sessions under **Bortle 7-9** skies (heavy light pollution, urban/suburban), not a dark site -- measured per session with `estimate_bortle()` (`src/quality.py`, a rough same-equipment sky-glow bucket from calibrated background level vs. exposure/gain; not survey-grade photometry, see the function's docstring for what it isn't). None of the samples above -- or the two added for the [Andromeda Galaxy and Horsehead/Flame Nebula](https://originstack.site/#gallery) gallery entries on the website -- were shot from a dark site. The pipeline's background extraction, sky-floor correction and gradient removal are what make these usable at all under that much sky glow.

---

## Desktop App

A native window for anyone who'd rather not memorize CLI flags:

```bash
python desktop_app.py
```

On Windows, the packaged build needs no Python install at all: download `OriginStack-<version>-setup.exe` from the [latest release](https://github.com/hd152/originstack/releases/latest) and run it (per-user install, Start Menu entry, uninstaller). Prefer no install? `OriginStack-<version>-windows-x64-portable.exe` is a single file that runs from any folder (it unpacks itself on each start, so it opens a few seconds slower). Prefer the zip? **Extract all of it** first and run `OriginStack.exe` from the extracted folder — running the exe from inside the zip preview fails with "Failed to load Python DLL". On Linux, download `OriginStack-<version>-linux-x64.tar.gz` (and its `.sha256`) from the same page, extract it and run `./install.sh` (per-user install, application-menu entry, `./install.sh --uninstall` to remove); it needs glibc 2.35 or newer and has had less real-world use than the Windows build. See [Packaging](packaging/README.md).

The window has two columns:
- **Left — Setup + Log**
  - Pick the light-frames folder; the app counts the frames and suggests the target from the session's `info.json`, FITS header or folder name.
  - **Stacking / Science**, at the top. Stacking makes a finished picture. Science measures: tick one or more of star brightnesses, variable star, asteroids, what changed, double star, or give an earlier stack to compare with. It stops at the linear stack unless you tick **Finish the picture too**, and what you set in one mode does not run in the other.
  - **Target** (Stacking) names what was recognised, above the picture cards (Auto-detect, Galaxy, Nebula, Star cluster, Star field, Comet). **Close** folds the cards away and **Change** brings them back. **How should it run?** offers Full quality, or Quick look for a faster check.
  - **Output** folds away the output and temp folders and the extra PNG files; the temp folder also shows when its drive is short of space. **Live stacking** shows for a folder that may still be filling.
  - **Additional options** holds every other CLI flag, grouped and searchable, with a **?** that explains a setting; the form is generated from the same argument parser the CLI uses, so it never drifts out of sync. A dot and a **reset** link mark anything changed from its default. Diagnostics and experimental options stay hidden until you tick **Expert options**.
  - Below, in a pane you can resize: Start, the pipeline phase bar and the live log — the same output you'd see on the command line.
- **Right — Preview + frames**
  - Before a run: an example result for the chosen target. Once a run starts, the **This run** tab lists its frames, target, mode, changed settings and output file.
  - During and after a run: the stacked result, updated live at each milestone. Scroll to zoom, drag to pan, toggle **Compare** to wipe between two milestones (e.g. the linear pre-post-processing stack vs. the final result). Below it, a running table of per-frame quality (score, SNR, star count, FWHM); click a row to see that frame in the preview.
  - Under the picture, five tabs: **Stretch and levels** (after a run: every `--stretch` and `--stretch-color` choice, sliders and a histogram with draggable markers, shown live; **Apply and save** overwrites the run's `.jpg` without re-processing, and the FITS outputs are unchanged), **Finish** (detail at three sizes, curves for brightness and for each colour, saturation and single colours; live, and at real pixels when you zoom in), **Post-processing steps** (switch a step on or off and re-run from there, or compare the picture with and without it), **Frames** (the quality graph, with the reason for each rejected frame) and **This run**.
  - After a Science run, the **Measurements** tab lists what was measured in a sortable table. Choose a star to ring it on the picture and plot its light curve.
  - Tick **Review frames before stacking** to pause after the quality check and choose which frames to leave out. While the folder is still being written to, the app stacks live; **Stop and finish** then runs the full pipeline.
  - With the optional checks: **Real detail** (key D) outlines detail the odd and even half-stacks do not confirm; **Findings** (key M) rings what the field check found; **Play animation** loops a comet's or asteroid's motion. When the session holds the Origin's `FinalStackedMaster.tiff`, **Compare** can show it beside your result.
- **File > My camera…** changes the answer to the first-launch question (which camera took the frames); it picks the tips and options the form shows, not the settings of a run.
- **File > Open a stacked image** (Ctrl+Shift+O, or drop one stack file): run only the post-processing on a stack you already have, OriginStack's own or another program's (see [Iterating on the same data](#iterating-on-the-same-data)).
- **File > Star spectrum…** (experimental): measure a star's spectrum from a folder of raw frames taken through a grating (see [Star spectra](#star-spectra-a-grating-or-prism-in-front-of-the-telescope)).

Leave **Output file** blank and the stack is saved next to the light-frames folder, never overwriting an earlier one.

Closing the window while a run is in progress cancels it and waits up to 15 seconds for it to clean up (close again to quit at once); a native OS notification fires when a run finishes, so you don't have to keep the window in view.

**Languages.** The app follows your system language: English, Deutsch, Español, Français, Italiano, Nederlands, Português (Brasil), 日本語 or 简体中文. Pick another from the menu in the header (it applies from the next start), or set `ORIGINSTACK_LANG` (e.g. `ORIGINSTACK_LANG=fr`). The log and the command line stay in English, so a log attached to a problem report reads the same for everyone. The translations are machine-drafted; corrections are welcome as issues or pull requests (`src/locales/<code>.json`, keyed by the English text).

---

## Sample Output

<details>
<summary>Click to expand — a default run on 81 Black Eye Galaxy frames (excerpts from an earlier version; current versions run the learned deconvolver in place of the wavelet denoise step on Origin galaxies)</summary>

```
Input:  C:/source/Astrophotography/Black_Eye_Galaxy_2026-03-14_21-20-36
Native accel: astro_native ACTIVE - Rust kernels (stacking combine, Lanczos warp, aniso diffusion)

Discovering frames...
  Mode: Single folder
  Found 84 FITS files: 81 lights, 1 darks, 1 flats, 1 bias

Creating master calibration frames...
  [OK] Master bias:  1 frames -> 2048x3056
  [OK] Master dark:  1 frames -> 2048x3056
  [OK] Master flat:  1 frames -> 2048x3056
  [OK] Hot pixel map: 214576 pixels from dark frame
    Bias:  pedestal=4990.7 ADU  noise=0.8 ADU  -> Good (low read noise)
    Dark:  median=4917.1 ADU  (163.9030 ADU/s)  temp=31.3°C/88.3°F  exp=30.0s  ISO=200  -> Poor (warm sensor — cool camera or use shorter darks)
    Flat:  R=0.819/G1=1.192/G2=1.201/B=0.987  vignetting=3.4%  -> Good (low vignetting)
  Session info (info.json):  object='Black Eye Galaxy'  bayer=RGGB  WCS=yes  GPS=yes

======================================================================
PHASE 1: PROCESSING & QUALITY ANALYSIS
======================================================================
  Processing 81 frames in parallel (5 workers x 2 native threads)...
  CFA equalisation: session-constant from 8 frames (G2 gain 1.00142, 2x2 green offsets -0.66, +0.85, +0.85, -1.05 ADU)
  [OK] Accepted: 80/81 (98.8%)
  [X] Rejected: 1 (Statistical outlier: 1)

  Target: Black Eye Galaxy [Galaxy]  conf=100%  source=session

  Auto Advisor: detected 'Galaxy'
    Blend: 75% Galaxy, 4% Globular Cluster, 4% Planetary Nebula
  Applied auto settings:
    * galaxy_mode  False -> True
    * stack_method  'auto' -> 'sigma_clip'
    * rejection_sigma  3.0 -> 2.8
    ...

======================================================================
PHASE 2: REGISTRATION
======================================================================
  Reference frame: Light0055.fits (score=45.4)
  Consensus reference: Light0045.fits (best quality in the middle of the session)
  Residual RMS threshold: 6.0px (adaptive: ref FWHM=7.1px, SNR=1.7)
  Transparency (relative flux of a fixed star ensemble, session median = 1.00): min 0.96  p10 0.98  max 1.03

======================================================================
PHASE 3: STACKING
======================================================================
  Method: sigma_clip
    [rust] fused patch-weighted + sigma-clip combine (4.4s)
    proper coadd: 80/80 frames, PSF FWHM 6.97-8.55 px (median 7.94), transparency 0.90-1.11
  WCS: session info.json solve refined against Gaia (94 stars, rms 0.422 px)

  Colour calibration: R x0.739 G x1.000 B x1.114 (48 Gaia stars, white = G2V, B-R scatter 0.074 mag)

======================================================================
PHASE 4: POST-PROCESSING
======================================================================
  [OK] Per-channel hot pixel removal: 34 pixels fixed (1.2s)
  [OK] Dynamic Background Extraction (8.7s)
  [OK] Chroma noise reduction (1.6s)
  [OK] Sky pedestal: +702.11 (sky sigma=87.70)
  [OK] Directional wavelet denoise (2.3s)
  [OK] Star reduction (0.6s)
  [OK] Local contrast enhancement (1.6s)
  [OK] Sky flattened + neutralised to grey

======================================================================
SUMMARY
======================================================================
  Frames stacked:   80 (98.8%)
  Integration time: 26.7 minutes
  Output:           Black_Eye_Galaxy_2026-03-14_21-20-36_stacked.fits (2034x2989x3)
  Avg FWHM:         8.17 px (best: 6.95)
  Avg SNR:          1.7 (best: 1.8)
  Processing time:  2m 43.2s
```

</details>

---

## Features at a Glance

### Core Pipeline
- **Four-phase pipeline**: quality analysis → registration → stacking → post-processing
- **Bounded memory**: raw frames are streamed a few at a time; the aligned frames stay in RAM only when they fit with a fifth of the memory left free, and go to temporary files otherwise (`--frame-store`)
- **Automatic calibration**: bias, dark, and flat master frames built and applied automatically
- **Parallel processing**: multi-core via `ProcessPoolExecutor`; GPU acceleration via CuPy (`--use-gpu`)

### Input Formats
- **FITS** — always supported, no extra dependencies. RGB FITS cubes in the standard channel-first `(3, H, W)` layout are converted to the pipeline's channel-last `(H, W, 3)` layout during Phase 1.
- **Camera RAW** (CR2, CR3, NEF, ARW, DNG, ORF, RW2, RAF, PEF, 3FR, MRW, X3F, IIQ) — needs `pip install rawpy`; reads the undemosaiced sensor mosaic, so RAW lights go through the same debayer step as OSC FITS
- **TIFF** (16/32-bit) — needs `pip install tifffile`; common intermediate/export format from N.I.N.A., SharpCap, PixInsight, DeepSkyStacker; one image per file, colours interleaved or planar
- **XISF** (PixInsight's native format, uncompressed) — no extra dependency; colour, mono, and calibrated frames that are still a Bayer mosaic; OriginStack can also write XISF (`--export xisf`)
- **SER** (FireCapture/SharpCap planetary/lucky-imaging video) — no extra dependency; each `.ser` file's frames are treated as individual lights, or stacked by the lucky-imaging stacker with `--planetary-align` (a folder holding only video of a planet goes there by itself)
- **AVI** (uncompressed only: Y800, 8/24-bit RGB, Y16) — planets, the Moon and the Sun only, through the lucky-imaging stacker; the colour mosaic of the ZWO Seestar's RAW video is recognised from the frames (`--video-bayer`); no extra dependency
- **Mono cameras** — a frame is read as greyscale when its header says MONO, when it has a `FILTER` but no `BAYERPAT`, when its folder is named after the filter (`Ha/`, `OIII/lights/`), or when the camera is a mono model; `--mono` covers frames that say none of these
- Frames stored as 0..1 floats (PixInsight, Siril) are put on the 0..65535 scale of the camera's own frames; `XBAYROFF`/`YBAYROFF`/`ROWORDER` are followed when present
- Formats can be freely mixed within one input directory — calibration matching, quality filtering, and stacking don't care what format a frame came from

### Registration & Alignment
- Coarse-to-fine pyramid seed + sub-pixel FFT residual correlation (~0.05 px accuracy)
- **Affine registration** via star matching + RANSAC — corrects rotation, scale, and translation
- Crops to the region every frame covers, then adds back the area around it that at least half the frames cover (`--full-field FRAC`, default 0.5; `--full-field 0` keeps the common region only)
- Sampled post-registration residual verification, escalating to all frames on failure; frames whose measured alignment error still exceeds threshold are dropped by default (`--no-reg-residual-reject` to keep them)
- Every star match is checked before use: a large rotation or shift needs many stars agreeing with it, so hours on an alt-az mount are kept at any field rotation while a chance match falls back to translation-only registration
- **Frames a rotating field breaks are rescued, not dropped**: on an alt-az mount the pyramid shift (translation only) returns garbage for a rotated frame; flagged frames are now registered by a blind rigid star match (a real session had 34 of 148 frames stacked at the wrong position before this)
- **The residual gate cannot reject a whole session**: if the absolute threshold would fail most frames, frames are judged against the session's own residual spread instead
- **Per-frame transparency** — the median flux of a fixed star ensemble relative to the session median, measured after registration; `--transparency-min 0.8` drops frames thinned by cloud/haze that the FWHM/SNR gates miss
- **Session-wide distortion model** (on by default, `--no-distortion-model`; not run where elastic registration fits a field per frame) — one radial distortion (two coefficients) fitted from every frame's star matches and applied as per-frame corrections in the same single resample pass; only applied if it clearly helps on frames the fit did not see
- **Elastic (non-rigid) local registration** (used where it helps, `--no-elastic-registration` / `--elastic-registration`: on when the residual check's sample shows the stars at least 15% closer after a local field, scored on held-out stars) — fits a smooth per-frame local displacement field from matched-star residuals, correcting spatially-varying distortion (differential atmospheric refraction, field rotation, tube flexure) a single global affine can't. Composed into the same single resample pass as the affine warp (no extra blur pass), and works under `--drizzle-scale` too. The registration residual gate judges a frame after its displacement field (on stars the field was not fit to), so frames the field aligns are kept

### Stacking Methods
| Method | Best For |
|--------|----------|
| `auto` *(default)* | Percentile rejection under 15 frames, sigma-clip from 15 up (with `--no-auto`: the switch is at 8 frames) |
| `sigma_clip` | Most sessions (MAD-based iterative rejection) |
| `winsorized` | Like sigma_clip but clips to the boundary instead of rejecting |
| `percentile` | Small sessions: reject outside a percentile range |
| `esd` | Small sessions (generalized ESD / Grubbs test) |
| `linear_fit` | Linear Fit Clipping (robust to non-Gaussian tails) |
| `ivw` | Inverse-variance weighting by each frame's measured noise, no rejection (`--uncertainty-map` writes the per-pixel error) |
| `wavelet` | Wavelet-subband combine |
| `median` | Robust, no tuning required |
| `mean` | Fastest, no rejection |

After the combine, **proper image coaddition** (Zackay & Ofek 2017, on by default, `--no-proper-coadd` to turn off) recombines the frames weighting each spatial frequency by that frame's measured PSF, transparency and noise: sharper stars at no noise cost on the benchmark sessions.

Drizzle super-resolution (`--drizzle-scale 2.0`) uses Lanczos-3 sub-pixel accumulation by default; `--drizzle-kernel {psf,magic}` swaps in a PSF-matched or ringing-free Magic-Kernel footprint, and `--super-res-iters N` adds iterative back-projection refinement. `--drizzle-method splat` uses true area-overlap drops instead of a Lanczos gather (~6x faster, softer, no ringing); the default resample path accumulates in one native pass (1.4x, 3.9x with `--drizzle-pixfrac < 1`, same output).

### Quality Filtering
- Per-frame metrics: brightness, contrast, star count, FWHM, SNR, composite score
- Score-based rejection: frames scoring below 50% of the session's 90th-percentile reference are dropped (`--quality-threshold`)
- Hard rejection: blank, corrupt, or severely underexposed frames
- Quality-weighted stacking (SNR, FWHM, star count weighting)

### Post-Processing Chain
Applied in order after stacking. Steps marked ✅ are on by default; ❌ must be explicitly enabled:

1. ✅ Hot pixel removal on stacked image
2. ✅ Star mask generation (protects structure in subsequent steps)
3. ✅ Background extraction (DBE via Gaussian-weighted local-linear regression with Tukey-biweight IRLS, bounded by construction; or legacy mesh/wavelet; or `--bg-method plane`, one robust plane per channel for frame-filling nebulae, with `--vignette-map` or `--learned-vignette`)
4. ✅ Chroma noise reduction (fine pass; optional coarse pass for medium-scale colour blotches, auto-set for galaxy targets)
5. ✅ Sky floor normalisation (per-channel pedestal removal)
6. ✅ Sky residual correction (second pass after background extraction)
7. ✅ Sky pedestal — lift the background off zero before the non-negativity clips (prevents black-hole clipping)
8. ✅ Wavelet denoising — curvelet-inspired directional BayesShrink (`--denoiser wavelet`; `--wavelet-protect 0` turns the structure protection off; `--denoiser curvelet` is an alias). Under `--auto` (the default) the learned deconvolver (`--deconvolve nn`) takes its place on Origin data and on galaxies; on other cameras it does so only when the stack passes its star checks
9. ❌ Bilateral filter — `--denoiser bilateral`
10. ❌ ACDNR adaptive contrast denoising — `--denoiser acdnr`
11. ❌ Perona-Malik anisotropic diffusion — `--denoiser aniso` (native/Rust accelerated)
12. ❌ Subtractive Chromatic Noise Reduction — `--scnr`
13. ❌ Photometric colour calibration — `--photometric-calibration` (gray-locus; skipped when the stack was already calibrated against Gaia, see below)
14. ❌ Deconvolution — `--deconvolve rl|tv|rl-sv|sparse|nn|survey` (RL is GPU-accelerated with `--use-gpu`; `rl-sv` is spatially-variant, `sparse` is FISTA in this project's wavelet basis; `nn` is the learned deconvolver, which `--auto` turns on as described in step 8; `survey` is opt-in)
15. ✅ Star reduction (narrows each star's profile, keeping its peak, colour and the surrounding noise) — `--no-star-reduce` to disable
16. ✅ Multiscale local contrast enhancement (MLCE) — `--no-local-contrast` to disable
17. ✅ Edge-band correction (`--skip-step edge_bands`) — removes the sky excess that rises toward the frame edges, then the final sky flattening + neutralisation (masked large-scale per-channel background → neutral grey)

Opt-in variants of the chain: `--starless-process` runs the denoisers and local contrast (and deconvolution, if enabled) on a starless copy and adds the stars back untouched; `--layered-stretch` takes the preview's black/white points from a starless copy so a faint galaxy or nebula owns the tonal range instead of being squeezed under the stars' white point. `--stretch masked` blends a stronger shadow stretch into faint, above-sky structure using a smoothed luminance mask, while tapering the boost out toward bright highlights. `--stretch multiscale` uses separate broad and fine-scale luminance masks to enhance diffuse emission and filament ridges with different strengths. Both are preview-only; neither changes the FITS.

> The auto-advisor enforces a **single primary luma denoiser** (the curvelet
> wavelet, or the learned deconvolver in its place as described in step 8, with
> ACDNR only as the fallback sky smoother) — layering several
> full-frame smoothers erodes faint structure without adding selectivity. Pick
> explicitly with `--denoiser`. NLM, BM3D and MMT were removed after a
> ground-truth benchmark (`tools/bench_denoise_quality.py`): NLM damaged star
> cores, MMT erased fine structure, BM3D was slow and licence-encumbered.

### Presets
Eight built-in presets set a group of parameters at once (any flag you pass still wins). `--auto` (on by default) then tunes the rest for the detected target, so a preset is rarely needed:

```bash
--preset galaxy       # sigma-clip, deconvolution, star reduction, stronger GHS stretch
--preset nebula       # sigma-clip 2.5, wavelet + ACDNR denoising, stronger GHS stretch
--preset narrowband   # tuned for Ha/OIII/SII: tighter rejection, no chroma NR
--preset starfield    # no star reduction or local contrast, gentle stretch
--preset planetary    # mean stack, no background extraction, deconvolution
--preset lunar        # mean stack, no background extraction, linear stretch
--preset quick        # mean stack (no outlier rejection), lighter processing (fastest)
--preset quality      # sigma-clip 2.5, per-frame cosmic-ray rejection, deconvolution (slower)
```

`--preset quality` is not "the best": the defaults are the settings measured to help. Its per-frame cosmic-ray pass costs minutes for well under 1% change on deep rejection stacks, and deconvolution did not help at typical Celestron Origin signal-to-noise.

### Advanced Features
- **Plate solving** built in, against a local Gaia DR3 index (no API key, works offline once the index covers the field), or via ASTAP / nova.astrometry.net — writes WCS to FITS header, identifies objects via SIMBAD
- **Re-run post-processing only** (`--from-stack STACK.fits`) — Phase 4 on an earlier run's linear stack, with that run's saved settings; no light frames needed. Also takes a linear stack from elsewhere (the Origin's `FinalStackedMaster.tiff`, Siril, DeepSkyStacker, Seestar, StackingWizard: FITS, 16/32-bit TIFF, XISF), plate solved and tuned by `--auto` from the image itself
- **Real-detail check** (`--detail-check`) — the odd and even half-stacks run through the same Phase 4; detail they do not reproduce is outlined (`<output>_detail_check.jpg`, and over the picture in the desktop app)
- **Image check-up** (`python originstack.py checkup FILE`, or `--checkup` on a run) — reads a linear stack from any program, a finished JPEG or PNG, or a folder of raw frames, and writes a one-page report: the three things most worth fixing, each with a marked crop and one fix, then what is already good. No score. The image stays on your computer. Also [in the browser](https://originstack.site/check-picture.html), one picture at a time (beta). In the desktop app: *File > Check a picture…*, or *Check this picture* under a finished one
- **Field check** (`--field-check`, needs the network) — brightness changes against Gaia (VSX names), sources that are new or far brighter than a Pan-STARRS image of the field shows, on a galaxy too (a supernova), known asteroids from SkyBoT matched to the stack's movers, and an MPC ADES report of their positions, measured on stacks along each track with Gaia G magnitudes (written when you give `--mpc-observer "J. Smith"`; check it before sending; not for DWARF frames, whose headers hold local time). No observatory code yet? In the desktop app, **Help > Reporting asteroids: how to start** gathers your sessions into the one file the MPC asks for: ten numbered near-Earth asteroids fainter than magnitude 16, each on two nights. You send it yourself; `<output>_field_check.html`
- **Comparison with the Origin's own stack** (on by default when the session holds `FinalStackedMaster.tiff`; `--no-origin-compare`) — star width on the same stars and noise at star scale, `<output>_vs_origin.jpg`, and Compare entries in the desktop app
- **Animation** (`--animate`) — a comet or asteroid moving past the stars, ~30 frames each averaging several subs, one stretch for all frames; `<output>_animation.webp` and `.gif`
- **Share card** (`--share-card`) — also writes `<output>_share.jpg`, the finished picture with a caption strip: target, date, exposure, telescope, focal length, ISO or gain and filter, each only when the header holds it, and a line of your own (`--share-text`). In the desktop app, tick *Caption for sharing* under the finished picture
- **Colour calibration against Gaia DR3** — on by default when the stack has a sky position (the session solve, refined against Gaia) and the run is online: each star's measured colour is fitted against its Gaia BP-RP on the linear stack, and the channels scaled so a Sun-like (G2V) star is white. `--no-color-calibrate` turns it off; the gray-locus method (`--photometric-calibration`) is the fallback
- **Colour-preserving stretch** (`--stretch-color preserve`, the default) — the preview curve is applied to brightness only, so stars and galaxy cores keep their colour instead of washing out to white; `--stretch-color channel` applies the curve to each channel separately, the look of earlier versions
- **Masked preview stretch** (`--stretch masked`) — softly boosts faint above-sky detail while tapering back toward sky noise and bright highlights; preview JPEG only
- **Multi-scale masked stretch** (`--stretch multiscale`) — separately weights broad diffuse emission and fine positive filament ridges; preview JPEG only
- **SETI Astro statistical stretch** (`--stretch seti`) — maps the normalized image median to a target display median of 0.20, with a sigma-based black point; `--stretch-color preserve` (the default) keeps pixel colour ratios, while `channel` applies it independently per channel
- **Noise-limited stretch** (`--stretch noisefloor`) — solves the GHS strength so the sky noise shows at a fixed size (about 4 of 255 display levels), so a short and a long integration get a curve suited to each instead of the preset's fixed one; preview JPEG only
- **Perceptual stretch** (`--stretch oklab`) — the GHS curve applied to OKLab lightness: mid-tones keep the usual preview colour, while saturated star cores render bright and still coloured instead of being dimmed to fit; preview JPEG only
- **Local-contrast stretch** (`--stretch clahe`) — the GHS preview plus contrast-limited adaptive histogram equalisation, blended in only on extended signal (not sky, not stars) to bring out dust lanes and arms; preview JPEG only
- **Finishing after the stretch** (the *Finish* tab of the desktop app, `--look FILE` on the command line) — detail at three sizes, curves for brightness, red, green and blue, saturation and six single colours. Works without masks: stars get no dark rings, and each part of the picture is sharpened only as far as its own noise allows. *Apply and save* keeps the settings in `<output>_look.json`, which `--look` applies to another picture; JPEG and PNG only
- **Aperture photometry** (`--photometry`) — calibrates the stack against Gaia DR3: per-channel zero points (optional colour terms), airmass from the `info.json` GPS + time, a Poisson error term from raw bias/flat pairs, and a `<output>_photometry.csv` star catalogue with magnitudes + uncertainties
- **Differential light curves** (`--photometry-timeseries`) — aperture-photometers a fixed Gaia star list on every registered sub and ensemble-calibrates, writing per-frame + per-star CSVs with a variability flag; `--photometry-target "RA,DEC"` reports one star. `--photometry-bayer` also measures every star on the raw Bayer samples (R, G1, G2, B; no interpolation, no warp), and `--lightcurve-detrend` adds detrended magnitudes beside the originals
- **Double stars** (`--double-star auto|RA,DEC`) — fits both stars of a pair on every registered sub and reports position angle, separation and magnitude difference with their errors (`<output>_double_star.csv`)
- **Star spectra** (`originstack.py spectrum`, *File > Star spectrum…* in the desktop app; experimental) — turns raw frames taken through a grating such as a Star Analyser into one spectrum with its lines labelled: chart, CSV and 1-D FITS. Wavelengths come from a hot star's hydrogen lines, and other stars of the same night take them from it (`--reference`) ([how to use it](#star-spectra-a-grating-or-prism-in-front-of-the-telescope))
- **Transient detection** (`--transient-detect REF.fits`) — compares the stack with an earlier epoch of the same field by ZOGY image subtraction and lists what changed, labelled from the asteroid, variable-star and Gaia catalogues; `--transient-triage` adds a small neural network's real/bogus score
- **Banding removal** (`--banding-removal`) — per-row/column offsets removed from each calibrated Bayer frame before debayering, per colour plane, only where significant; a clean frame is left essentially untouched
- **Session diagnostics report** (`--session-report`) — `<output>_session.png` + `.csv`: FWHM, transparency, SNR, background, drift, field rotation, ellipticity, residual and temperature against time, with the drift rate, any periodic tracking error, the rotation rate and any focus-vs-temperature drift printed
- **Trail and outlier masks** (`--trail-reject`, `--outlier-masks`) — satellite and aircraft trails found per frame and inpainted before stacking, or whole outlier regions (faint wings included) masked just before the combine
- **Joint restoration** (`--imagemm N`) — after the stack, restores the aligned frames together into one sharper image (ImageMM), written beside the stack as `<output>_imagemm.fits`; the stack itself is untouched. `--imagemm-scale 2` uses a pixel grid twice as fine
- **Planetary video** (`--planetary-align frame|multipoint`) — a lucky-imaging stacker for SER or uncompressed AVI: keeps the sharpest frames, or the sharpest frames around each alignment point; `--planetary-derotate` takes out the planet's spin in a long capture, and a Moon or Sun that fills the frame is stacked over the whole frame (`--planetary-surface`). Tested on simulated video only
- **Learned vignette** (`--learned-vignette`, on with `--auto`) — learns your camera's fixed background shape from each session you stack and takes it out of later ones, once five earlier sessions are stored
- **Noise validation** (`--noise-validate`) — stacks the odd and even frames separately (and prints the finest detail the halves repeatably agree on, by Fourier ring correlation); their difference is an empirical noise map (`<output>_noise.fits`) and their local correlation shows which structure is repeatable (`<output>_consistency.fits`)
- **Moving objects** (`--moving-objects`, `--moving-objects-stack`) — links per-frame residuals into asteroid-like tracks by voting in velocity space; optionally stacks a window along each track so a mover too faint for any one frame comes up out of the noise
- **Light-curve analysis** (`--lightcurve-analysis`, with `--photometry-timeseries`) — Lomb-Scargle period search with a false-alarm probability and a box-least-squares + trapezoid transit fit with errors and a BIC test
- **AAVSO reports** (`--aavso-report`, with `--photometry-timeseries`) — writes `<output>_aavso.txt` in the AAVSO Extended Format for WebObs upload: comparison stars from the AAVSO VSP chart (outliers such as saturated stars rejected), a per-frame ensemble zero point on the green channel (TG band), a check star, mid-exposure JD and optional time bins (`--aavso-bin MINUTES`). Name the star with `--aavso-star "SS Cyg"` (or `--photometry-target RA,DEC`) and set `--aavso-obscode`. On an Orion Nebula session (130 × 20 s), AAVSO comparison stars of V 10–13.6, each measured against the others, came out at TG − V +0.004 ± 0.035 mag; in 5-minute bins the errors were 0.015–0.04 mag at V 11–13. `tools/aavso_report.py` writes the report afterwards from an existing run
- **Halo subtraction anchored on Gaia** (`--halo-removal` with `--config halo_removal_method=psf`, opt-in) — bright stars' wings (100 sigma at 20 px on the Pleiades) are modelled from an empirical PSF scaled by each star's Gaia magnitude and subtracted beyond the core, capped sector by sector at the light actually present; a nebula behind a star is not mistaken for halo. Needs the stack WCS and a Gaia query (cached, so `--from-stack` works offline); otherwise it says so and uses the Gaussian remover
- **PSF tilt equalisation** (`--deconvolve nn` with `--config nn_tilt_equalise=true`, opt-in) — Origin stacks have star width falling along one sensor axis (left edge 12-55% wider); a second network pass per strip brings each strip to the sharpest strip's width without going beyond it. About 15-35 s
- **Survey-assisted deconvolution** (`--deconvolve survey`, opt-in) — the learned deconvolver, then a second network that fuses the result with the field's own Pan-STARRS DR1 g, r, i image, matched to the stack by its stars. Against independent survey images (SDSS / Legacy Surveys) it is much closer than the learned deconvolver alone (median error 0.89 of it on 47 held-out crops; less where Pan-STARRS is shallow, as on Sculptor), but an odd/even split of the stack shows it agrees with *your data* less: part of the detail comes from the survey. So it is off by default, never changes the linear FITS, and the outputs say so in their headers (`SURVFUSE`, `SURVSRC`, `SURVMODL`, `SURVFRAC`; the TIFF description, the XISF keywords). Pan-STARRS' saturated star cores and gaps are filled from the learned deconvolver; a soft halo around bright stars stays. Needs a plate solution and the network, north of Dec -30; the first run on a field downloads about 100-170 MB (one to three minutes, started at the beginning of Phase 4), later runs read the cache. Where it cannot run it says why and keeps `--deconvolve nn`'s result
- **Per-session dark glow scale** (on by default; `--config session_dark_scale=false`) — fits the dark's amp-glow scale on a few lights when the session's sensor temperature differs from the dark's, and applies it on top of the exposure ratio; it triggers on cold sessions only
- **Measuring tools** (`tools/`) — `bench_lsb_injection.py` injects faint extended light and reports how much survives Phase 4 (plus blank-sky aperture curves), `eval_frc.py` and `--noise-validate` give Fourier-ring-correlation resolution from two half-stacks, `psf_census.py` and `stack_optics_census.py` measure PSF variation, colour widths and lateral CA
- **Bayer-aware drizzle** (`--cfa-drizzle`, opt-in) — recombines each frame's *measured* colour samples instead of debayer-interpolated ones (native kernel, 15.7× the numpy path). On well-sampled data it trades 13% lower luma noise for 2× colour noise and no sharpness gain, so it is meant for undersampled data
- **Comet nucleus tracking** — dual-registered stacks (`_comet.fits`)
- **HDR combining** — blends short/long exposure stacks for high-dynamic-range targets
- **Mosaic stitching** (`--mosaic`, or detected from the sessions' pointing) — panels matched to each other in their overlaps (gain + gradient, one global solve), blended, and finished once as one image; no extra dependency
- **Incremental stacking** — fold previous nights' saved stacks into tonight's run in seconds (`--merge`); output chains into future merges. Stacks from different exposure/ISO are mapped onto one flux scale first and weighted by measured noise, not frame count
- **Gas layers** (`--gas-layers`, opt-in) — combines a session taken without a narrowband filter with one through a dual-band filter (SV240, L-eNhance, the one built into a Seestar or DWARF) into one picture: natural star colours, with glowing hydrogen and oxygen standing out. The field's own stars tell the sessions apart and calibrate the split, so nights, exposures and orientation may differ. Also writes `_hydrogen.fits` and `_oxygen.fits` maps; the strength can be changed afterwards (`--gas-strength`, a slider in the app). Tested on Origin sessions with an SV240; other filters and cameras should work but are untested
- **Multi-session (hierarchical) runs post-process the combined stack** — the combined output goes through Phase 4 with the reference session's settings, and the reference grid is the session with the most integration time
- **Desktop app** — a native window (`python desktop_app.py`, or the packaged `OriginStack.exe`): pick the target from picture cards and a run mode, see what the run will do before you start, then follow phase progress, the log, per-frame quality and an interactive preview (zoom/pan, before/after wipe compare); once a run is done, tune the result live: stretch sliders and a draggable histogram, Phase 4 steps switched on and off — see [Desktop App](#desktop-app) above
- **Collection quality sweep** — recursively score every light in a folder tree and rename poor frames to `*.fits.rejected` (`--quality-sweep`, dry-run by default, reversible with `--sweep-undo`)
- **Checkpointing** — save raw pre-post stack for iterative post-processing (`--keep-checkpoint`); coalesces with `--merge` for fast tuning of merged stacks
- **Diagnostic snapshots** — FITS snapshots before each post-processing step (`--debug diagnostic`)
- **Quality CSV** — per-frame metrics exported for external analysis (`--quality-report`)
- **Galaxy/extended-source exclusion masking** (`--galaxy-mode`, `--galaxy-center X,Y`) — protects a galaxy's broad halo from background extraction, so it isn't fit and subtracted as gradient; auto-enabled for galaxy targets by `--auto`
- **Robust-PCA master calibration** (`--master-method robust_pca`, `--flat-from-lights`) — separates true shared calibration pattern from session-specific outliers (dust motes, transient hot pixels) instead of a per-pixel median
- **Real-time and streaming stacking** — `--live` folds new subs into a running stack as they land (on by default in the desktop app while the folder is still being written to; *Stop and finish* then stacks every frame with the full pipeline); `--stream` two-pass streams an already-complete large directory at O(1) full-resolution memory
- **Object annotation** (`--annotate`) — labels bright stars and named deep-sky objects on a copy of the preview, using a WCS solution

---

## Use it from Siril

Siril 1.4 users can run OriginStack from Siril's *Scripts > Python Scripts* menu: the **OriginStack** script stacks
the folder open in Siril and loads the result. It downloads the OriginStack engine (the
command-line stacker, no window) into Siril on first use. How to install and use it:
[OriginStack in Siril](https://originstack.site/siril.html). For developers:
[packaging/siril/README.md](packaging/siril/README.md).

## Install from source (command line)

*Using the downloaded app? Skip this section: the installer already has everything.*

Requires Python 3.12+ (the version the installers ship and CI tests; older versions may work but are untested. The optional native extension targets the CPython 3.10 ABI).

```bash
# 1. Clone the repo
git clone https://github.com/hd152/originstack.git
cd originstack

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
.venv\Scripts\activate          # Windows

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Optional but recommended: native (Rust) acceleration of the hot paths
#    (otherwise they run in NumPy). Needs a Rust toolchain + maturin.
#    See "Native (Rust) acceleration" below.
pip install maturin
cd ext/astro_native && maturin develop --release   # into a venv

# 5. Optional: GPU support (NVIDIA + CUDA) -- pick the CuPy wheel for your CUDA version
pip install cupy-cuda12x
```

Plate solving needs nothing extra: the built-in solver uses a local Gaia star index (see [Plate Solving](#plate-solving)).

**Optional dependencies** — all gracefully degraded when absent:

| Package | Feature |
|---------|---------|
| `psutil` | Memory-adaptive worker/memmap sizing (guarded with a fixed fallback everywhere) |
| `rawpy` | Camera RAW input (CR2/CR3/NEF/ARW/DNG/…) |
| `tifffile` | TIFF input and `--export tiff` output |
| `certifi` | Up-to-date CA certificates for the HTTPS lookups (Gaia, SIMBAD, astrometry.net), on systems whose own store is missing or stale |
| `cupy-cuda*` | GPU acceleration (`--use-gpu`; see [GPU Acceleration](#gpu-acceleration)) |
| `astro_native` (Rust) | 80+ native kernels: stacking combines (incl. Linear Fit Clipping, inverse-variance-weighted, proper coaddition), Lanczos warp (alignment + drizzle), RCD / Malvar / Menon2007 debayer, calibration and hot-pixel passes, L.A.Cosmic, median filters, DBE, anisotropic diffusion, bilateral filter, matched-filter star detection, rigid-transform RANSAC, 2D wavelet transform, blind star-pattern match, 1D + 2D Moffat/Gaussian PSF fits, and aperture photometry |

`opencv-python`, `astroalign`, `scikit-image`, `PyWavelets`, `astroquery` and `tqdm` are not used anywhere in this codebase, and `astropy` only by the tests, which check the FITS, sky-coordinate and time code (`src/fits_file.py`, `src/wcs.py`, `src/astro_math.py`) against it — the debayers and the bilateral filter are native Rust kernels (numpy fallback if `astro_native` isn't built); `--merge`'s cross-night registration (arbitrary field rotation between nights) is `src/blind_match.py`, also native; Richardson-Lucy's CPU fallback and satellite-trail detection are native/numpy; the wavelet denoiser and multiscale-entropy seeing metric's transform are native (`src/wavelet.py`); every network catalogue lookup (astrometry.net, Gaia, VizieR, SIMBAD, JPL Horizons) is direct HTTP via `src/net_query.py` (stdlib urllib) — no dependency for any of them.

---

## Command-line quick start

*The app does all of this from its window; these are the same runs as terminal commands.*

### Single folder of lights

```bash
python originstack.py -d lights/ -o stacked.fits
```

OriginStack will automatically detect any calibration frames (`dark_*.fit`, `flat_*.fit`, `bias_*.fit`) in the same directory, build master frames, stack the lights, and write a FITS file and a preview JPEG.

### Verbose output with quality metrics

```bash
python originstack.py -d lights/ -o stacked.fits -v
```

Shows per-frame brightness, contrast, star count, SNR, and shift magnitude as each frame is processed.

### Auto target detection

`--auto` is **on by default**: after Phase 1 it recognises the target (from the session `info.json`, the FITS `OBJECT` header, the folder name and SIMBAD, then the frames themselves) and tunes the settings for it. Tell it what you imaged with `--target-type` when it guesses wrong, or turn it off with `--no-auto`:

```bash
python originstack.py -d lights/ -o stacked.fits --target-type globular_cluster
```

Explicit flags always win over what `--auto` picks.

For extended targets (galaxies and emission/reflection nebulae), `--auto`
also makes DBE's diffuse-emission mask more sensitive so faint outer structure
is less likely to be fitted as sky and subtracted. Other target types retain
the standard DBE threshold. The effective threshold is saved in the run config
and reused by `--from-stack`.

Without `--auto`, the baseline DBE patch size is 47 px and the preview GHS
settings are `b=5.5613`, `SP=0.1125`, `HP=0.92`, with a black point of
`-0.0868` sky sigma. `--auto` can tune these settings for the detected target;
explicit command-line or config values remain available for deliberate overrides.

### Several sessions of the same target

```bash
python originstack.py -d m51_sessions/ -o m51.fits -v
```

Where `m51_sessions/` contains one subfolder per night. The sessions are pooled into one stack, or, when field rotation between them would crop the corners, stacked separately and merged onto one grid. See [Folder Organization Modes](#folder-organization-modes).

Nights add up: five Whirlpool Galaxy nights (680 frames, 3.8 h) against the best single night (295 frames, 1.6 h) gave 30% lower sky noise on the same pixels and 12% narrower stars on the same 400 stars (`tools/common_star_fwhm.py`); the merge weights each night by its measured noise, so the nights with steadier air count for more, and maps every night onto one brightness scale first, so different ISO, exposure or sky brightness combine cleanly. To add a new night without keeping the old frames, stack it with `--merge previous.fits`; the output chains into the next merge.

---

## Usage Examples

### Galaxy (e.g., M51, M81)

```bash
python originstack.py -d lights/ -o galaxy.fits --target-type galaxy -v
```

`--target-type galaxy` tells `--auto` what it is (it would usually work it out from the session anyway): the galaxy's halo is kept out of background extraction, and stars are trimmed. `--deconvolve rl` can sharpen spiral arms on bright, high signal-to-noise data; on typical Celestron Origin sessions it was measured not to help.

### Emission nebula (e.g., Orion, Rosette)

```bash
python originstack.py -d lights/ -o nebula.fits --target-type emission_nebula -v
```

### Narrow-band (Ha/OIII/SII)

```bash
python originstack.py -d ha_lights/ -o ha_stack.fits \
  --preset narrowband \
  --white-balance none \
  --scnr \
  --stack-method sigma_clip --rejection-sigma 3.0 \
  -v
```

### Planetary / lunar

```bash
python originstack.py -d frames/ -o jupiter.fits \
  --preset planetary \
  --deconvolve rl \
  --no-background-extraction \
  --no-star-reduce \
  -v
```

### Star spectra (a grating or prism in front of the telescope)

```bash
# A hot white star first (Vega, Sirius, Altair): its hydrogen lines set the wavelengths
python originstack.py spectrum -d vega_frames/ -o vega.fits

# Then any other star, same night, grating not touched
python originstack.py spectrum -d arcturus_frames/ -o arcturus.fits --reference vega.fits
```

Experimental. In the desktop app: *File > Star spectrum…*. For raw frames taken with a Star Analyser or similar grating. The star itself need not be in the frame. Use
the raw frames, not the telescope's own stack: a stack follows the turning field stars, while the spectrum keeps
its direction on the sensor. Writes a chart with the lines labelled (`.png`), a table (`.csv`) and a 1-D FITS
spectrum. If the wavelengths cannot be settled it says so and shows a rough scale from the sensor's colours.

- Keep exposures short enough that the spectrum is not overexposed; the program warns when it is.
- For a prism, or lines you recognise yourself (command line only), give their positions from the `.csv`: `--line H-alpha=1203`, at least
  twice, or three times with `--prism`.
- A narrow bright spike with no label is usually a field star lying on the spectrum.
- The brightness is what the sensor recorded, not flux calibrated, and flats are not applied.
- Tested on simulated frames and one published Seestar S30 Pro picture of Vega, not yet on raw frames from a real grating.
  If you have such frames, please [open an issue](https://github.com/hd152/originstack/issues).

All options: `python originstack.py spectrum --help` or the [command-line page](https://originstack.site/command-line.html#spectrum).

### Star field / open cluster (e.g., Pleiades, double cluster)

```bash
python originstack.py -d lights/ -o starfield.fits \
  --preset starfield \
  --stack-method sigma_clip \
  -v
```

The `starfield` preset skips star reduction (the whole point of the target)
and keeps post-processing minimal so points stay sharp and colour-true.

### Globular cluster (e.g., M13, M4) / reflection nebula (e.g., M78)

```bash
python originstack.py -d lights/ -o cluster.fits --target-type globular_cluster -v
python originstack.py -d lights/ -o m78.fits --target-type reflection_nebula -v
```

Neither has a preset; `--target-type` gives `--auto` the type, and it blends in matching denoise/stretch settings.

### Incremental stacking — add tonight's frames to a saved stack

```bash
# First night: normal run; the output FITS is a mergeable linear stack
python originstack.py -d night1/ -o m51.fits --auto -v

# Later nights: process only the new frames, fold in the saved stack (seconds)
python originstack.py -d night2/ -o m51_v2.fits --auto --merge m51.fits -v
```

Each previous stack is registered onto the new session's grid (handles
cross-night field rotation via a blind rigid star-pattern match, no
assumption about the angle), mapped onto the new stack's flux scale (so
sessions with different exposure or ISO combine correctly), and combined as a
per-pixel mean weighted by each stack's measured noise. The output chains into
future merges.

### Super-resolution drizzle (requires dithered frames)

```bash
python originstack.py -d lights/ -o drizzled.fits \
  --drizzle-scale 2.0 \
  --drizzle-pixfrac 0.7 \
  -v
```

### Plate solving

Colour calibration against Gaia needs no flag: it is on by default whenever the stack has a sky position (a Celestron Origin session always does) and the run is online.

```bash
# Built-in solver: no API key needed (see "Plate Solving" below)
python originstack.py -d lights/ -o stacked.fits \
  --plate-solve \
  -v
```

### Session diagnostics and the optional analyses

```bash
# What is most worth fixing in this picture? (FITS, TIFF, XISF, JPEG or PNG from any program)
python originstack.py checkup picture.jpg
python originstack.py checkup lights/          # raw frames: stacks them, then also checks the night

# How did the night go? Drift, rotation, focus trend, transparency
python originstack.py -d lights/ -o stacked.fits --session-report

# Drop frames thinned by cloud (relative flux < 0.8), remove sensor banding
python originstack.py -d lights/ -o stacked.fits --transparency-min 0.8 --banding-removal

# Look for asteroids and stack along the first tracks
python originstack.py -d lights/ -o stacked.fits --moving-objects-stack

# Measured noise + which structure is repeatable, session-wide distortion fit
python originstack.py -d lights/ -o stacked.fits --noise-validate --no-elastic-registration

# Period/transit search on the light curves (needs a session WCS)
python originstack.py -d lights/ -o stacked.fits --photometry-timeseries --lightcurve-analysis

# AAVSO report for a variable star, 5-minute bins
python originstack.py -d lights/ -o stacked.fits --photometry-timeseries --aavso-report --aavso-star "SS Cyg" --aavso-obscode ABC --aavso-bin 5
```

### Debug registration problems

```bash
python originstack.py -d lights/ -o stacked.fits --debug registration
```

Writes PNG overlay images and shift statistics to `_registration_debug/`. Use this when frames aren't aligning correctly.

### Clean up a collection — flag poor lights

```bash
# Dry run: walk the whole tree, score every light, report what would be flagged
python originstack.py --quality-sweep -d "G:\astro\Astrophotography"

# Apply: rename flagged frames to *.fits.rejected (invisible to stacking)
python originstack.py --quality-sweep -d "G:\astro\Astrophotography" --apply

# Change your mind: restore every flagged file
python originstack.py --sweep-undo -d "G:\astro\Astrophotography"
```

Uses the exact same quality gate as stacking: hard failures (no stars, SNR < 0.5,
near-zero contrast), statistical outliers vs each folder, and scores below
`--quality-threshold`% of the folder's 90th-percentile reference.

### Health check without stacking

```bash
python originstack.py -d lights/ --health-check
```

Analyses calibration quality (bias noise, dark thermal current, flat vignetting) and reports any ISO or dimension mismatches — without actually stacking anything.

A calibration master larger than the lights is cropped to them when that is safe (same binning, an even offset from `XORGSUBF`/`YORGSUBF` or a small symmetric centred difference); a binning mismatch or unknown offset still disables that master, with the reason in the log. Lights in one folder that differ in binning, frame size, gain/ISO or camera are stacked as separate groups (`<output>_<filter>_<setting>.fits`) instead of mixed; a homogeneous folder is unchanged.

### Reuse a run's settings

Every run saves its effective settings next to the output as `<output>_config.toml` (including what `--auto` chose):

```bash
# See the resolved parameters without processing anything
python originstack.py -d lights/ -o stacked.fits --target-type galaxy --dry-run

# Reapply an earlier run's settings to new data
python originstack.py -d lights2/ -o stacked2.fits --config stacked_config.toml
```

A saved config fixes `--auto`'s choices for the session it came from; re-running with `--auto` on different data is not the same thing.

---

## Folder Organization Modes

OriginStack supports three ways of organizing your input files. All three are detected automatically (`--mosaic` forces mosaic mode). Different targets go in separate runs.

---

### Mode 1 — Single folder

Put all your FITS files (lights and optional calibration frames) in one directory and point `-d` at it.

```
lights/
├── bias_001.fit          (optional)
├── dark_001.fit          (optional)
├── flat_001.fit          (optional)
├── light_001.fit
├── light_002.fit
└── ...
```

```bash
python originstack.py -d lights/ -o stacked.fits
```

OriginStack builds master calibration frames from any bias/dark/flat files it finds, then processes and stacks all light frames into a single output FITS.

---

### Mode 2 — Several sessions of one target (auto-detected)

Use this for the **same target across several nights**. Create one subfolder per session.

```
m51_sessions/
├── 2024-04-01/
│   ├── info.json          (optional — Celestron Origin metadata)
│   └── light_001.fit ... light_NNN.fit
├── 2024-04-03/
│   ├── dark_001.fit
│   ├── info.json
│   └── light_001.fit ... light_NNN.fit
└── 2024-04-07/
    ├── flat_001.fit
    ├── info.json
    └── light_001.fit ... light_NNN.fit
```

```bash
python originstack.py -d m51_sessions/ -o m51_deep.fits -v
```

OriginStack predicts from each session's metadata how far the field rotates between sessions (an alt-az mount rotates the field as the target tracks) and picks one of two ways to stack:

- **Pooled** (`--combine-sessions` to force): every light from every session is quality-analysed, registered and stacked together, with all calibration frames merged into shared masters. Used when the sessions line up.
- **Stacked separately, then merged** (`--hierarchical` to force): used when the sessions differ by more than 3° of field rotation beyond what any one session spans, because pooling would crop the output to the small region every frame covers. Each session is stacked on its own (its own calibration, quality analysis and registration), the stacks are registered onto the one with the most integration time by a rotation-agnostic star match, and post-processing runs once on the combined stack.

If the metadata can't be read, the sessions are pooled and the log says so.

**Calibration library beside the sessions:** a subfolder named `calibration` (or holding only `bias/`, `dark(s)/` and `flat(s)/` folders) is not a session. Its frames are used for every session, for the kinds of calibration frame a session has none of; a session's own darks or flats are not mixed with another night's. When only one session sits beside it, that session is stacked as a single folder. This is how a DWARF mini session works:

```
NGC869_2026-09-03/
├── raw/                      (the scope's DWARF_RAW_TELE_... folder)
│   └── NGC 869_30s60_Astro_....fits ...
├── onboard_stack/            (the scope's own stack: left out)
└── calibration/
    ├── bias/   bias_gain_2_bin_1.fits
    ├── dark/   dark_exp_30.000000_gain_60_bin_1_31C_stack_20.fits ...
    └── flat/   flat_gain_2_bin_1_ir_1.fits ...
```

The scope's own library layout, `CALI_FRAME/{Bias,Dark,Flat}/cam_0` (with `cam_1` for the wide camera, left out) and `DWARF_DARK/`, is found the same way. The DWARF calibration headers are nearly empty, so exposure, gain, temperature, filter position and the number of frames each master averages are read from the file names. See [Other cameras](https://originstack.site/other-cameras.html#dwarf).

**`info.json` support:** If a subfolder contains an `info.json` from the Celestron Origin app, OriginStack reads the target name, Bayer pattern, GPS position and WCS (RA/Dec/FOV/orientation) from it automatically. If the sessions report different Bayer patterns (e.g. mixing cameras), a warning is printed before stacking; per-frame FITS headers always take priority over `info.json` defaults.

---

### Mode 3 — Mosaic (`--mosaic`)

Use this when your subfolders are **adjacent sky panels** of the same large target (for example the tiles of the Celestron Origin's Mosaic Mode), and you want them stitched into a single wide-field image. You usually do not need the flag: when the sessions' `info.json` pointings are more than a quarter of a field apart and their fields overlap, the run switches to mosaic mode by itself (`--combine-sessions` or `--hierarchical` override it).

```
panels/
├── panel_1/
│   ├── info.json          (provides WCS — or use --plate-solve)
│   └── light_001.fit ... light_NNN.fit
├── panel_2/
│   ├── info.json
│   └── light_001.fit ... light_NNN.fit
└── panel_3/
    ├── info.json
    └── light_001.fit ... light_NNN.fit
```

```bash
python originstack.py -d panels/ -o mosaic.fits --mosaic -v
```

Each subfolder is stacked on its own (Phases 1–3), then the panels are resampled onto one grid (the deepest panel's own projection, so it is not resampled), matched to each other in their overlaps with one least-squares solve for all of them (a gain per panel and channel for transparency, then a plane per panel and channel for residual gradient), and blended with feathered, inverse-noise-variance weights. Post-processing runs once, on the whole mosaic, so background extraction and the stretch see one image.

**Requirements:**
- Every panel must have a valid WCS: either from `info.json` (Celestron Origin, refined against Gaia) or from plate solving (`--mosaic` turns `--plate-solve` on)
- The panels must overlap; if any panel is missing a WCS or the panels do not form one connected area, the mosaic step is skipped with a warning and the stacks are combined as usual

---

### Auto-detection summary

| What's in `-d` | Mode selected |
|---|---|
| FITS files directly in the directory | **Single folder** |
| Subdirectories containing FITS files | **Several sessions**: pooled, or stacked separately and merged when field rotation would crop the corners |
| One session subdirectory + a `calibration/` library (the DWARF mini layout) | **Single folder** on the session, calibrated from the library |
| Subdirectories pointed at overlapping but different sky (mosaic tiles) | **Mosaic**: each panel stacked, then stitched |
| Subdirectories + `--combine-sessions` / `--hierarchical` | **Several sessions**, forced pooled / forced separate-then-merge |
| Subdirectories + `--mosaic` | **Mosaic** |

---

## Post-Processing Default Flags

Most post-processing is **on by default**. Here are the disable flags:

| Feature | Default | Disable with |
|---------|---------|-------------|
| Background extraction (DBE) | ✅ on | `--no-background-extraction` |
| Proper image coaddition | ✅ on | `--no-proper-coadd` |
| Luma denoising (wavelet, or the learned deconvolver under `--auto`, see below) | ✅ on | `--denoiser none` |
| Chroma noise reduction | ✅ on | `--no-chroma-nr` |
| Star reduction | ✅ on | `--no-star-reduce` |
| Colour calibration against Gaia (online, needs a sky position) | ✅ on | `--no-color-calibrate` |
| Colour-preserving stretch | ✅ on | `--stretch-color channel` |
| Star removal (writes a `_starless.fits` sidecar and a `_starless.jpg` picture; main output keeps stars) | ❌ off | `--remove-stars` |
| ↳ learned star removal instead of the inpaint (sidecar = starless linear stack; galaxy nuclei are removed as stars) | ❌ off | `--remove-stars-method nn` |
| Local contrast enhancement | ✅ on | `--no-local-contrast` |
| Chromatic aberration correction | ✅ on | `--no-ca-correction` |
| Cosmic ray rejection | auto | `--cosmic-ray-rejection` / `--no-cosmic-ray-rejection` (auto-skipped on deep rejection stacks) |
| Quality filtering | ✅ on | `--no-quality-filter` |
| Affine registration | ✅ on | `--no-affine` |
| Elastic local registration (keeps the common crop: no full-field extension where a field is fitted) | ✅ where it helps | `--no-elastic-registration`, `--elastic-registration` (always) |
| Session distortion model (runs where elastic registration does not) | ✅ on | `--no-distortion-model` |
| Local normalization (per-frame background match before the rejection combine) | ✅ where frame gradients differ | `--no-local-normalize`, `--local-normalize` (always) |
| Primary denoiser choice | auto (wavelet) | `--denoiser {wavelet,acdnr,bilateral,aniso,nn,none}` |
| Learned deconvolution in place of the wavelet denoiser (under `--auto`: Origin data and galaxies; other cameras only when the stack passes its star checks) | ✅ on | `--deconvolve off`, or pick a `--denoiser` |
| Other deconvolution | ❌ off | `--deconvolve {rl,rl-sv,tv,sparse,survey}` |

---

## CLI Reference (Abridged)

```
python originstack.py -d <dir> -o <output.fits> [options]
```

| Flag | Description |
|------|-------------|
| `-d, --directory` | Input directory (required unless `--from-stack`) |
| `-o, --output` | Output FITS path, or a folder to write `<session>_stacked.fits` into (default: `<session>_stacked.fits` in the current folder) |
| `--preset NAME` | Apply named preset (quick, quality, galaxy, nebula, narrowband, starfield, planetary, lunar) |
| `--config PATH` | Load parameters from TOML file |
| `--no-auto` | Disable the auto advisor (on by default; tunes settings for the target the session, header or folder names) |
| `--target-type TYPE` | Tell `--auto` what you imaged: galaxy, emission_nebula, reflection_nebula, planetary_nebula, globular_cluster, star_field, wide_field |
| `--stack-method METHOD` | Stacking algorithm (auto, mean, median, sigma_clip, percentile, esd, winsorized, linear_fit, ivw, wavelet) |
| `--debayer-method METHOD` | Debayer algorithm: rcd (default), malvar, menon2007 |
| `--white-balance METHOD` | White balance (grayworld, whitepatch, none) |
| `--bg-method METHOD` | Background extraction (dbe, mesh, wavelet, plane) |
| `--drizzle-scale N` | Super-resolution scale (1.0 = off, 2.0 = 2×) |
| `--no-elastic-registration` | Never use the local (non-rigid) displacement correction on top of the global affine (by default used where it helps) |
| `--no-distortion-model` | Turn off the session-wide radial distortion model (on by default; not run where elastic registration fits a field) |
| `--no-local-normalize` | Never use the per-frame background match before the rejection combine (by default used where the frames' gradients differ) |
| `--transparency-min 0-1` | Drop frames whose relative transparency is below this (0 = report only) |
| `--banding-removal` | Remove row/column banding from each calibrated frame (off by default) |
| `--cfa-drizzle` | Bayer-aware drizzle of the measured samples (opt-in; for undersampled data) |
| `--full-field FRAC` | Keep the area at least this share of the frames cover (default 0.5; 0 = only what every frame covers) |
| `--trail-reject` / `--outlier-masks` | Remove satellite and aircraft trails per frame / mask whole outlier regions before the combine |
| `--imagemm N` | Joint multi-frame restoration beside the stack (`--imagemm-scale 2`: finer pixel grid) |
| `--planetary-align {off,frame,multipoint}` | Lucky-imaging stacker for SER / uncompressed AVI video (`--planetary-keep`, `--planetary-derotate`, `--planetary-surface`, `--video-bayer`) |
| `--mono` / `--no-filter-combine` | Read single-channel frames as greyscale whatever their headers say / keep only the per-filter stacks |
| `--exclude-frames NAMES` | Leave these light frames out (comma-separated file names) |
| `--noise-validate` | Odd/even half-stacks: measured noise map + repeatable-structure map |
| `--moving-objects[-stack]` | Find asteroid-like movers; optionally stack along each track |
| `--checkup` | Write `<output>_checkup.html`: the three things most worth fixing (turns on `--session-report` and `--detail-check`) |
| `--session-report` | Write `<output>_session.png` / `.csv` diagnostics |
| `--photometry` / `--photometry-timeseries` | Calibrated star catalogue of the stack / light curves from every sub (`--photometry-bayer`, `--lightcurve-detrend`) |
| `--lightcurve-analysis` | Period + transit analysis of `--photometry-timeseries` light curves |
| `--double-star auto\|RA,DEC` | Position angle, separation and magnitude difference of a double star |
| `--transient-detect REF.fits` | Compare with an earlier stack of the same field and list what changed |
| `--aavso-report` | AAVSO Extended Format report of the target's light curve (`--aavso-star`, `--aavso-obscode`, `--aavso-bin`) |
| `--denoiser NAME` | Primary luma denoiser (auto — wavelet unless overridden; under `--auto` the learned deconvolver often takes its place —, wavelet, acdnr, bilateral, aniso, nn, none; `curvelet` is an alias for `wavelet`) |
| `--wavelet-protect 0-1` | Structure protection for the wavelet denoiser (default 0.6; 0 = plain BayesShrink) |
| `--starless-process` | Denoise / local-contrast / deconvolve a starless copy, add the stars back untouched |
| `--layered-stretch` | Preview stretch points taken from a starless copy (preview JPEG only) |
| `--deconvolve {off,rl,rl-sv,tv,sparse,nn,survey}` | Richardson-Lucy (global or spatially-variant), TV, sparse-wavelet, the learned deconvolver (`nn`), or `survey`: `nn` fused with the field's Pan-STARRS image (opt-in, downloads; part of the detail comes from the survey) |
| `--nn-deconv-blend FRAC` | With `--deconvolve nn`: share (0-1) of the deconvolver kept, the rest the neural denoiser (default automatic: 0.75, galaxies 0.35 under `--auto`) |
| `--plate-solve` | Plate solve (built-in local Gaia solver by default; `--plate-solver` picks ASTAP/astrometry.net) |
| `--from-stack STACK.fits` | Re-run post-processing only, on an earlier run's linear stack |
| `--look FILE` | Make the picture with a look saved in the desktop app: its stretch, detail, curves and colour |
| `--linear-only` | Stop at the linear stack, for finishing in Siril or PixInsight: no post-processing (the output FITS is the same either way) and a plain preview. `--from-stack` can post-process it later |
| `--spike-reject` | Remove cosmic-ray / hot-pixel spikes on the raw mosaic before debayering (cheap; `--auto` turns it on for < 20 frames, mean stacking or drizzle) |
| `--frame-store {auto,ram,disk}` | Keep per-session frame arrays in RAM when there is room (auto), always (ram), or in temp files (disk) |
| `--aligned-stack {half,full}` | How the aligned frames are held before the combine: `half` (default) as 16-bit floats relative to each frame's sky level -- half the memory and half the disk traffic, rounding thousands of times below the noise; `full` as 32-bit floats, as in earlier releases. Other stack methods, `--local-normalize`, `--moving-objects` and `--gpu-coadd` always use 32-bit |
| `--compress-phase1` / `--no-compress-phase1` | Phase 1 frames that do not fit the safe RAM budget go to temp files; they are compressed automatically only when they exceed 1.5x the available RAM (uncompressed temp files would thrash the page cache) or the temp disk cannot hold them uncompressed. Either flag forces compression on or off |
| `--no-wcs-refine` | Keep the session `info.json` WCS as mapped onto the stack, without the Gaia refinement |
| `--gpu-phase1 {auto,on,off}` | With `--use-gpu`: run Phase 1 on the GPU or the CPU pool (auto picks) |
| `--comet-mode` | Also stack on the comet nucleus (`<output>_comet.fits`, `<output>_comet_blended.fits`); on automatically when the target is a comet designation (`C/2025 R2`, `12P/...`, `3I/ATLAS`), `--no-comet-mode` turns it off |
| `--offline` | Make no network requests at all |
| `--no-proper-coadd` | Plain combine only, without proper image coaddition |
| `--hdr-combine PATH` | Blend short-exposure stack for HDR |
| `--mosaic` | Stitch per-subfolder panel stacks into one mosaic (also detected automatically) |
| `--merge STACK.fits [...]` | Incremental stacking: fold previous linear stacks into this run |
| `--gas-layers` | Regular and dual-band sessions of one target into one picture with hydrogen and oxygen brought out |
| `--gas-with STACK.fits [...]` | The same with stacks that are already finished, alone or together with `-d` |
| `--gas-strength K` | How much of the gas light is added (default 5; also with `--from-stack`) |
| `--quality-sweep [--apply]` | Recursively flag poor lights across a collection (dry-run by default) |
| `--keep-checkpoint` | Save raw pre-post-processing stack for re-processing |
| `--quality-report PATH` | Write per-frame quality metrics to CSV |
| `--frame-report` | Write `<output>_frames.csv` / `.json`: per light, kept or rejected, the gate and plain reason, notes for outliers, key metrics incl. effective exposure `t_eff` (changes no result) |
| `--dry-run` | Discover frames, show parameters, estimate resources — no processing |
| `--health-check` | Analyse calibration and frames without stacking |
| `--debug KIND[,..]` | Debug artefacts: registration, diagnostic, intermediates, masks |
| `--use-gpu` | Enable CuPy GPU acceleration (bit-identical stack; RL deconvolution ~4x faster) |
| `-j N, --parallel N` | Worker count (0 = auto-detect) |
| `-v, --verbose` | Detailed per-frame output |

Every flag with its full help text is on the [command-line page](https://originstack.site/command-line.html) (generated from the program, also printed by `--help`); [PROJECT_SPEC.md](PROJECT_SPEC.md) explains the features behind them.

---

## Settings without a flag (`--config KEY=VALUE`)

These are read from a `--config` file or `--config KEY=VALUE` (repeatable); `--auto` and the
desktop app's saved `<stem>_config.toml` carry them too.

| Key | Default | Effect |
|-----|---------|--------|
| `halo_removal_method` | `gaussian` | With `--halo-removal`: `psf` = Gaia-anchored extended-PSF subtraction |
| `dbe_halpha_reference` | `false` | Background extraction keeps the nebula's large-scale light as the all-sky H-alpha survey map (Finkbeiner 2003) shows it: the map, scaled to the image, is taken out before DBE and put back after. The later sky steps and the preview stretch leave that light alone too. Used only on fields with H-alpha structure the image follows; needs a stack position. Downloads the 12.6 MB map once |
| `dbe_dust_reference` | `false` | The same with the IRIS 100 µm all-sky dust map, for reflection nebulae (Pleiades) and dusty fields. With both settings on, the two maps are fitted together (Horsehead). Used only where the image follows the map; needs a stack position. Downloads the 50 MB map once. With `--from-stack`, add the line to the stack's `<stem>_config.toml`: a `--config` file replaces those saved settings |
| `nn_tilt_equalise` | `false` | With `--deconvolve nn`: second network pass per strip along a star-width gradient |
| `deconvolve_target_ratio` | unset | With `--deconvolve rl`: deconvolve to this fraction of the measured PSF width (e.g. `0.8`) instead of to a point |
| `session_dark_scale` | `true` | Fit the dark's glow scale per session (Phase 1) |
| `noise_map_denoise` | `true` | Flatten the noise by the `--full-field` coverage map before the wavelet / learned denoiser |
| `bg_wing_mask` | `false` | Mask bright stars' wings, not just their cores, when sampling the background |
| `wavelet_cycle_spins` | `1` | `--denoiser wavelet` averaged over this many grid shifts (1-8; costs that many times the time) |

## Performance

Measured end to end on real Celestron Origin data (2048×3056 frames, Windows 11, an 8-core / 16-thread CPU with 16 workers), comparing this release against the development build just before its optimisation work (same data, same config, same machine, run back to back):

| Session | Before | Now |
|---------|--------|-----|
| Fireworks Galaxy, 148 × 10 s frames, single session | 3 min 50 s | 2 min 27 s – 2 min 40 s (**~1.5×**) |
| Orion Nebula, 7 sessions (456 frames) combined hierarchically | 15 min 12 s | 8 min 16 s (**~1.8×**) |

Where the time went on the Fireworks run:

| Phase | Before | Now |
|-------|--------|-----|
| Phase 1 — load, calibrate, debayer, quality | 98 s | 51–52 s |
| Phase 2 — registration | 41 s | 31–40 s |
| Phase 3 — align + stack | 51 s | 26–33 s |
| ↳ per-frame alignment (141 frames) | 30 s | 12–15 s |

Drizzle (2×, 29 frames of the same session, Lanczos-3 kernel, just the accumulation loop):

| Mode | Before | Now |
|------|--------|-----|
| Resample, `--drizzle-pixfrac 1.0` | 12 s | 11 s |
| Resample, `--drizzle-pixfrac 0.7` | 49 s | 12 s (**~4×**) |
| `--drizzle-method splat` (area-overlap drops, opt-in) | — | 2 s (**~6×** the resample loop) |

Notes on reading these numbers:

- The multi-session (hierarchical) win is mostly structural: Phase 4 used to run on every session's stack and then again on the combined one; it now runs once, on the combined stack.
- Phase 4 on a 2× drizzle output (a 3780×5952 image) still takes roughly 10 minutes and dominates a drizzle run; it was not sped up.
- Registration timing varies from run to run (31 s and 40 s on identical code), so treat it as unchanged.
- The final stacks are not bit-for-bit reproducible between two runs of the same code (registration is not deterministic), so speed comparisons were made on timings, with each optimisation separately checked against the code it replaced.
- Two later changes are not in the table above: debayer's G1/G2 gain and 2×2 green offsets are now measured once per session instead of on every frame (`--no-session-cfa-eq` restores the per-frame path), taking Debayer from ~1.26 s to ~0.45 s per frame under 16 workers; and the temporary frame memmaps are no longer flushed to disk just before being deleted. Together they cut a 158-frame run from 135 s to 126 s with a bit-identical stack.
- Memory stays bounded: raw frames are loaded a few at a time, and the aligned frames move to temporary files when they would not fit in RAM with a fifth of it left free, so 500+ frame sessions run on the same machine (peak figures for three sessions are in the next section).

### Compared with Siril and DeepSkyStacker

Same lights, same bias/dark/flat, one machine (Windows 11, 8-core / 16-thread CPU, 64 GB RAM), each tool at default-style settings. Three Celestron Origin sessions: Omega Nebula (114 × 30 s), Sunflower Galaxy (158 × 20 s) and Sculptor Galaxy (532 × 10 s). Reproduce on your own data with [`tools/bench_vs_siril.py`](tools/bench_vs_siril.py). To compare a tool that has no command line (Astro Pixel Processor, PixInsight), stack the same lights in it, save the linear result as a colour FITS and pass it with `--external STACK.fits --external-seconds <your time>`; it is scored with the same star-width and noise measurements.

OriginStack first, Siril second. "Stack only" is OriginStack doing just the steps Siril's script does (`--same-work` in the tool: no finishing steps, no extension beyond the area all frames share, no Gaia colours, no comparison with the Origin's own stack), timed from start to finish. The other columns are OriginStack's default run:

| Session | Stack only | OriginStack, finished image | Peak memory | Star width |
|---------|-----------|-----------------------------|-------------|------------|
| Omega, 114 frames | 53 s / 52 s | 114 s | 6.0 / 8.1 GB | 4.46 / 4.56 px |
| Sunflower, 158 frames | 65 s / 67 s | 102 s | 7.1 / 7.9 GB | 3.51 / 3.60 px |
| Sculptor, 532 frames | 137 s / 140 s | 261 s | 8.3 / 11.2 GB | 2.68 / 3.00 px |

- **Sharpness: sharper than Siril on all three.** On the same stars OriginStack is 3% narrower on Omega, 2% on Sunflower and 10% on Sculptor -- from proper image coaddition (on by default; Zackay & Ofek 2017) and a fix to a hot-pixel step that had been flattening the peaks of undersampled stars. It used 114/114, 158/158 and 532/532 frames; Siril used 111, 157 and 525.
- **Noise: level with Siril's, or slightly lower, once sharpness is matched.** Blurring each OriginStack channel until its stars are exactly as wide as Siril's, its noise (R/G/B) is 0.88/0.92/0.92x Siril's on Omega, 0.98/0.93/0.97x on Sunflower and 0.98/0.97/0.93x on Sculptor. Each ratio rests on a gain fitted to the same stars in both stacks, so read it as ±5-10%. Unmatched, per pixel, a sharper stack reads noisier (up to 1.29x on Sculptor's blue). Until December 2026 this section gave 0.66-0.93x: that gain came from the brightest pixels, where the two programs treat clipped star cores differently, and it flattered OriginStack.
- **Speed: as fast as Siril for the same steps.** The differences in the table are smaller than those between identical runs. By default OriginStack does more, and takes 1.6 to 2.2 times as long. On Omega, Sunflower and Sculptor the finishing steps take 24, 26 and 21 s, the comparison with the Origin's own stack 9, 9 and 8 s, the extension beyond the shared area 2, 4 and 60 s (it more than doubles Sculptor's field), and the colours from Gaia 27, 1 and 30 s, nearly all of it waiting for the archive.
- **Memory and disk.** OriginStack needs less memory than Siril on all three, although it keeps the aligned frames in memory when there is room, as on the two shorter sessions; on Sculptor they go to temp files. The figures are the most each program's processes reserved for themselves, the larger of two runs. Windows also keeps OriginStack's temp files in otherwise free memory, so the Task Manager can show more. Peak temporary disk: 11 / 15 / 56 GB against Siril's 17 / 23 / 57 GB.
- **DeepSkyStacker** took 14 min 8 s on Omega (defaults: plain average, no rejection), gave stars softer than both others (4.83 px against 4.56 for Siril on the same stars), and its stack showed horizontal hot-pixel streaks and a few misregistered frames. A tuned run would look better; it was not repeated.
- **Where OriginStack fits.** It finishes the image in the same run with no setup, explains the night ([diagnostics](docs/advanced.html)), runs fully offline on request (`--offline`) and does much that the other tools leave to you.

All three sessions were re-measured on 2026-12-23 with the development version after 2.33.0, against Siril 1.4.4, on an otherwise idle 8-core laptop (i9-10885H). Three sessions from one camera are a small sample.

How star width is measured matters more than it looks. It is a Gaussian fit to each of up to 400 bright, unsaturated, isolated stars, **at the same positions in both stacks and on each stack's own pixel grid** (no resampling), and the median is reported. An earlier version of this section compared each stack's FWHM over its own detected star list and concluded OriginStack's stars were tighter; that came from which stars were picked and was withdrawn. Measured properly, OriginStack's stars were then genuinely 13% wider than Siril's on Omega, until a hot-pixel filter that was clipping the cores of bright stars was found, by switching Phase 1 steps off one at a time, and fixed (see the changelog). Registration accuracy (about 0.1 px between frames), the warp kernel, rejection, weighting and normalisation were all checked and are not the cause of anything above.

Things these numbers do not show: three sessions from one camera are a small sample; Siril and DeepSkyStacker have many settings that were left alone; and DeepSkyStacker was not re-run after the fix.

### Compared with the Celestron Origin's own stack (and Siril)

Every Celestron Origin session folder also holds the telescope's own result, `FinalStackedMaster.tiff`. OriginStack compares itself with it after every run where the file is there (the desktop app's Compare shows the two side by side; `--no-origin-compare` turns it off). Same lights, four sessions from one Origin; OriginStack at its defaults, Siril with the settings of the comparison above (winsorized sigma clip 3/3, same bias/dark/flat). Reproduce with [`tools/bench_vs_origin.py`](tools/bench_vs_origin.py) (`--siril-stack` adds Siril).

| Session | Star width, OriginStack vs Origin | Noise at star scale R/G/B, OriginStack / Origin | Star width, OriginStack vs Siril | Noise at star scale R/G/B, OriginStack / Siril |
|---------|------|------|------|------|
| Black Eye Galaxy, 81 × 20 s | 8.15 vs 8.38 px (4% sharper) | 1.00 / 1.04 / 1.06 | 8.21 vs 8.26 px (0.7% sharper) | 0.94 / 1.09 / 0.97 |
| Sunflower Galaxy, 158 × 20 s | 3.54 vs 4.25 px (17% sharper) | 0.96 / 0.93 / 0.95 | 3.50 vs 3.58 px (1.5% sharper) | 1.02 / 1.03 / 1.02 |
| Crab Nebula, 133 frames | 2.54 vs 3.50 px (27% sharper) | 1.00 / 0.92 / 0.95 | 2.54 vs 2.77 px (8% sharper) | 1.04 / 0.99 / 1.01 |
| Hercules Cluster, 56 frames | 5.67 vs 5.98 px (5% sharper) | 0.99 / 0.96 / 1.01 | 5.68 vs 5.74 px (1% sharper) | 1.00 / 1.04 / 1.01 |

- **Sharpness ranks the same way on every session: OriginStack, then Siril, then the Origin**, which is softest of the three by a wide margin on Sunflower and the Crab (most in blue: up to 40% wider than OriginStack's on the Crab). **Noise at star scale is a tie** across all three, within the method's precision. Frames used: OriginStack 80/158/133/56, Siril 81/157/129/56.
- **How it was measured.** The Origin's TIFF is linear but sits on a large pedestal (sky about 30000 of 65535 in green and blue), so bright cores clip. Each other stack is put on OriginStack's flux scale with one gain per channel, measured where it is linear, and the Origin's clipped stars are left out. Widths are fitted on the same stars in each pair, each image on its own pixel grid, so OriginStack's width differs slightly between the two columns. Noise is measured at the scale of a star (high-passed, then smoothed with a star-sized kernel): with stars this oversampled, per-pixel noise mostly reflects how much a stack smooths, not what you can see. Each noise ratio rests on a fitted gain, so read it as ±5-10%. Those gains came from pixel brightness, which the width difference biases (4-7% on M64 2026-07-19); the tool now fits star flux in a wide aperture, and the noise ratios in this table have not been re-measured that way.
- **Not shown in the table:** the Origin removes background gradients before saving its TIFF; OriginStack does that in post-processing (its linear stack still shows them), and Siril's script here does no post-processing. The finished images differ in rendering too: this comparison found two faults in OriginStack's (a speckled sky on small targets and blue saturated stars), fixed and re-measured. Four sessions from one telescope are a small sample.

### Native (Rust) acceleration

[`ext/astro_native/`](ext/astro_native/) is an optional PyO3/maturin crate of 80+ hot-path kernels, each with a numpy fallback (absent module → pure-Python path). It covers the Phase-1 calibration/cosmic-ray/debayer hot paths, the Phase-2/3 warp + combine hot path, drizzle, background extraction, star detection, RANSAC, several denoisers, the photometry aperture loop, and PSF profile fitting. A representative sample:

| Kernel | Speedup vs numpy/scipy |
|--------|------------------------|
| `sigma_clip_combine` (default stack method) | ~37× |
| `esd_combine` / `percentile_clip_combine` / `median_combine` | ~24× / ~13× / ~6× |
| Fused patch-weighted + sigma-clip combine | ~100× |
| Per-frame Lanczos-3 warp (alignment + drizzle resample) | ~5× / ~26× |
| Malvar debayer | ~2× |
| Phase 1 calibration (bias/dark/flat/finite check/clip, one pass) | ~4× single-thread (40 → 9 ms) |
| Bayer hot-pixel repair / hot-pixel map replacement | ~25× / ~55× single-thread (715 → 29 ms / 666 → 12 ms) |
| RGB hot-pixel repair (luma + median + MAD + replace, fused) | ~22× single-thread (1174 → 52 ms) |
| Per-frame pre-gradient removal | ~40× (349 → 8 ms) |
| Debayer stage as a whole (medians, G1/G2 + grid equalisation in place) | ~2.2× under 16 workers (2207 → 1002 ms/frame) |
| L.A.Cosmic cosmic-ray rejection | ~2× under real parallel load |
| Median filter (3×3 network / larger windows) | ~13× / ~26×; the 3×3 picks an AVX2 version at run time (a further ~1.7×) |
| DBE surface fit + patch sampler | ~2.4× / ~31× |
| Anisotropic diffusion | ~37× |
| Batch aperture photometry (`--photometry` / `--photometry-timeseries`) | ~150× |
| CFA drizzle frame splat (`--cfa-drizzle`) | ~15.7× (407 s → 26 s, 148 frames) |
| White balance (default Phase 1 step, bit-identical to numpy) | ~6.9× single-thread |
| Lanczos-3 warp of a rotated frame (alignment, drizzle) | ~5× vs the previous kernel (2187 → ~415 ms/frame), and Phase 3 now warps only the common crop |
| Fused drizzle accumulate / area-overlap splat | ~1.4× (3.9× with pixfrac < 1) / ~6× |

Most Phase 1 kernels are bit-identical to the numpy code they replace; the rotated Lanczos warp takes its weights from an interpolated table (99.985% of output values identical, the rest one ulp off). Speedups were measured single-threaded unless noted; under a full worker pool memory bandwidth, not arithmetic, is the limit, which is why the whole-stage figures are smaller than the single-kernel ones.

See [dev-notes/native-kernels.md](dev-notes/native-kernels.md) for the full kernel-by-kernel notes.

Build (needs a Rust toolchain + `pip install maturin`):

```bash
# into a virtualenv:
cd ext/astro_native && maturin develop --release
# system Python (no venv): build a wheel and install it
cd ext/astro_native && python -m maturin build --release
pip install --force-reinstall target/wheels/astro_native-*.whl
```

At runtime the startup banner reports `Native accel: astro_native vX ACTIVE …`, and each accelerated step logs a `[rust] …` line. The aligned stack is held as 16-bit floats by default (`--aligned-stack full` for 32-bit) and decoded block by block as the kernels read it. GPU (`--use-gpu`) additionally accelerates Richardson-Lucy deconvolution via cupy (see [GPU Acceleration](#gpu-acceleration)).

### Iterating on the same data

`--from-stack STACK.fits` re-runs only post-processing (Phase 4) on an earlier run's linear output, with that run's saved settings; flags you pass override them. No light frames are needed, and the slow early steps are cached next to the stack, so a re-run takes seconds to tens of seconds:

```bash
python originstack.py --from-stack stacked.fits -o tweak.fits --stretch arcsinh
python originstack.py --from-stack stacked.fits -o m31_v2.fits --look m31_look.json   # a look saved in the desktop app
```

It also takes a linear stack OriginStack did not make: the Celestron Origin's own `FinalStackedMaster.tiff`, or a FITS / 16-32-bit TIFF / XISF from Siril, DeepSkyStacker, a Seestar or StackingWizard. Such a stack is plate solved from its RA/Dec keywords (for the Origin's TIFF, from the session's `info.json` beside it), its camera is identified from a light in the same folder, and `--auto` tunes from the image itself. 8-bit pictures (JPEG, PNG) and OriginStack's own post-processed exports are refused with a reason; an image that may already be stretched gets a warning, because no statistic tells linear and stretched apart reliably enough to refuse on.

```bash
python originstack.py --from-stack "Black_Eye_Galaxy_2026-07-19_21-40-29/FinalStackedMaster.tiff" -o m64_from_origin.fits
```

An interrupted run resumes from its last checkpoint. With `--keep-checkpoint` the checkpoint also survives a successful run, so a re-run with different stacking settings reuses Phase 1 and one with different post-processing settings reuses Phases 1-3.

---

## Architecture Overview

The main modules (the full list is in [PROJECT_SPEC.md](PROJECT_SPEC.md#module-inventory)):

```
originstack.py                  ← thin backward-compatibility entry point
└── src/
    ├── cli.py                  ← argument parsing, process_directory(), main()
    ├── pipeline.py             ← four-phase orchestrator (stack_target)
    ├── frame_processor.py      ← Phase 1: parallel per-frame load/calibrate/quality
    ├── registration.py         ← Phase 2: shift calculation, affine/RANSAC
    ├── stacking.py             ← Phase 3: alignment, cropping, combine
    ├── proper_coadd.py         ← Phase 3: proper image coaddition (default)
    ├── full_field.py           ← Phase 3: the area outside the common crop
    ├── frame_store.py          ← where the frame arrays live: RAM or temp files
    ├── postprocess.py          ← Phase 4: up to 20-step post-processing chain
    ├── debayer.py              ← Bayer demosaicing, hot pixels, white balance
    ├── quality.py              ← star detection, FWHM, quality metrics
    ├── background.py           ← DBE, mesh sky extraction, floor normalisation
    ├── denoising.py            ← curvelet wavelet, bilateral, ACDNR, aniso, stretch
    ├── nn_denoise.py           ← learned denoiser and deconvolver (--denoiser nn, --deconvolve nn)
    ├── survey_fusion.py        ← survey-assisted deconvolution (--deconvolve survey, opt-in)
    ├── psf_deconvolution.py    ← PSF estimation, Richardson-Lucy
    ├── color_calibrate.py      ← colour calibration against Gaia
    ├── photometry.py           ← aperture photometry (with photometry_timeseries.py)
    ├── planetary.py            ← lucky-imaging stacker (--planetary-align)
    ├── spectrum.py             ← star spectra from grating frames (with spectrum_cli.py)
    ├── fits_file.py, wcs.py    ← FITS reader/writer and sky coordinates
    ├── io_fits.py              ← frame loading (all formats), master frames, previews
    ├── frame_discovery.py      ← automatic frame classification
    ├── filter_sets.py          ← mono cameras and filter sets
    ├── auto_settings.py        ← auto advisor: per-target settings (--auto)
    ├── plate_solve.py          ← built-in Gaia solver, ASTAP, astrometry.net
    ├── qt_app/                 ← the desktop app window (Qt / PySide6)
    ├── desktop_app.py          ← the desktop launcher (starts `qt_app`)
    ├── run_process.py          ← runs a desktop job in a process of its own
    ├── stretch_editor.py       ← the stretch editor's numbers (histogram, tone curve, markers), look files
    ├── finish.py               ← detail, curves and colour after the stretch (*Finish* tab, --look)
    ├── desktop_control.py      ← desktop app: form schema, form → CLI args, run manager
    ├── gpu_context.py          ← CPU/GPU abstraction (numpy ↔ cupy)
    ├── models.py               ← Config, FrameInfo, ProcessingStats
    ├── health_check.py         ← calibration analysis
    └── utils.py                ← print helpers, formatting
```

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for a detailed architecture and feature reference.

---

## Testing

```bash
pip install -r requirements-dev.txt   # pytest, pytest-xdist, ruff
pytest -q
pytest -q -n auto                     # parallel, ~3x faster

# Lint (both gated in CI)
python -m ruff check .
python tools/lint_conventions.py

# Run a specific test
pytest tests/test_core.py::test_calculate_shift_recovery -v

# CI smoke test (generates synthetic data, then stacks it)
python tools/create_synthetic.py
python originstack.py -d synthetic_data -o ci_synthetic_stack.fits \
  --debayer-method malvar --white-balance grayworld --stack-method median
```

### Profiling

For development builds, `tools/profile_stack.py` runs the same stack command under an
optional profiler and saves the exact command and environment metadata beside the
profile. Install Scalene with `pip install -r requirements-dev.txt`. NVIDIA Nsight
Systems is installed separately from NVIDIA and is useful for CUDA runs:

```powershell
python tools\profile_stack.py --profiler scalene -- -d lights -o profiled.fits -j 4
python tools\profile_stack.py --profiler nsight -- -d lights -o profiled.fits --gpu-coadd
python tools\profile_stack.py --profiler both --output-dir profiling -- -d lights -o profiled.fits
```

Scalene reports Python CPU time and allocations in `profiling\scalene.html`.
Nsight Systems writes a `.nsys-rep` capture with the `cuda` and `osrt` traces and
includes child worker processes. These tools are optional and are not used by normal
runs or CI.

---

## Diagnostics & Troubleshooting

**Frames not aligning?** Use `--debug registration`:
```bash
python originstack.py -d lights/ -o out.fits --debug registration
# Diagnostics written to _registration_debug/
```

**Want shift and quality data per frame?** Run with `-v`:
```bash
python originstack.py -d lights/ -o out.fits -v 2>&1 | tee run.log
```

**Not sure what's happening?** Run with `--dry-run` first:
```bash
python originstack.py -d lights/ -o out.fits --dry-run
```

See [QUICK_REFERENCE.md](QUICK_REFERENCE.md) for guidance on interpreting shift patterns and quality metrics.

---

## Network use and `--offline`

OriginStack works entirely on your machine. It goes online in these cases only, and never uploads your frames except to astrometry.net when you choose that plate solver:

| What | When | What is sent |
|------|------|--------------|
| SIMBAD lookup of the target | On a normal run, when the object name (from the session file, the FITS `OBJECT` header, or the folder name) is not in the built-in table. SIMBAD's TAP service first, then CDS Sesame (SIMBAD's name resolver), which also takes loose spellings such as `IC4756`. Sesame also gives the target's position when the frames have none and the instrument's plate scale is known (Vaonis Stellina), to plate-solve the first frame | The name string only |
| Gaia star index tiles | `--plate-solve` (built-in solver), and on a normal run with a session `info.json` solve (to correct that WCS on the stack; `--no-wcs-refine` turns it off), for sky areas not yet in the local index; and, when a narrow field (under ~0.7°, e.g. a long-focus telescope) does not solve from the index, one deeper brightest-first Gaia cone around it | Sky coordinates of a 5°×5° tile, or of the field centre for the deeper cone; tiles and cones are cached, so each area is fetched once |
| astrometry.net | `--plate-solve --plate-solver astrometry` (or `auto` when the built-in solver fails) | The image, to solve its position (needs your API key) |
| Gaia / VizieR / SIMBAD catalogues | Colour calibration on a normal run with a sky position (`--no-color-calibrate` turns it off); `checkup` on a linear stack (star colours); `--photometry`, `--photometry-timeseries`, `--annotate`; `--halo-removal` with `halo_removal_method=psf` | Sky coordinates of the field. Gaia results are cached next to the star index (`gaia_cones/`), so the same field on another night or a `--from-stack` rerun is answered locally, also under `--offline`; `ORIGINSTACK_NO_GAIA_CACHE=1` turns that off |
| Gaia DR4 galaxies and variable stars | Colour calibration, `--photometry`, `--photometry-timeseries` (known large-amplitude variables are not used as reference stars) and `--remove-stars-method nn` (catalogued galaxies are left in the starless image) | Sky coordinates of the field, two queries to Gaia's archive. Cached next to the star index (`gaia_dr4/`), also answered under `--offline` once cached; `ORIGINSTACK_NO_GAIA_DR4=1` turns them off |
| H-alpha survey map (NASA LAMBDA) | `--config dbe_halpha_reference=true`, the first time only | Nothing — a plain download of one 12.6 MB all-sky file, kept next to the star index (`halpha/`); `ORIGINSTACK_HALPHA_MAP` points at a copy instead |
| Dust survey map (NASA LAMBDA) | `--config dbe_dust_reference=true`, the first time only | Nothing — a plain download of one 50 MB all-sky file, kept next to the star index (`dust/`); `ORIGINSTACK_DUST_MAP` points at a copy instead |
| Field check catalogues and images | `--field-check` | Sky coordinates only: the field centre to Gaia, VSX (VizieR) and IMCCE SkyBoT (with the session's mid-time, for known asteroids); the stack's sky footprint (its WCS) to CDS hips2fits for one Pan-STARRS g image of the whole field (~6 MB); for each of at most 12 candidate sources, its position to SIMBAD and CDS hips2fits (a small survey cutout), and south of Dec -30 to Pan-STARRS (VizieR) |
| Pan-STARRS DR1 images (STScI) | `--deconvolve survey` | The stack's sky footprint: a few skycell lookups by position and block-averaged g, r, i cutouts of the field, about 100-170 MB the first time; kept next to the star index (`ps1_cutouts/`), so a rerun of the same field is answered locally, also under `--offline`; an uncached field under `--offline` falls back to `--deconvolve nn` |
| Transient catalogue check | `--transient-detect`, when the stack has a WCS | Sky coordinates only: the field centre to Gaia (cached locally) and VSX (VizieR), and to IMCCE SkyBoT once with each epoch's mid-time, to label each candidate as a known asteroid, a known variable, a star or none of these |
| AAVSO VSP | `--aavso-report` | The variable star's name or the target's sky coordinates, to fetch the comparison-star chart |
| JPL Horizons | Comet mode with a designation: on a normal run when the target is a comet (`C/2025 R2`, `3I/ATLAS`, ... from the `OBJECT` header, session or folder name), or `--comet-designation` | The comet designation, three observation times and the session's GPS position rounded to 0.1° (about 10 km), or the `--observer-site` you give, as you typed it; three requests per run |
| Self-update check | Once per CLI run or desktop-app launch | Nothing — an anonymous GET of GitHub's public releases API, no request parameters, no identifying data |

Pass **`--offline`** (a checkbox in the desktop app's Core options) to make no network requests at all: the target lookup is skipped, and the features in the table that need the network are turned off with a note in the log. Everything else is computed locally; colour falls back to the field's own star colours (white balance and, where a preset enables it, the gray-locus calibration). This is enforced where the requests are made rather than caller by caller, and a test counts real connection attempts.

**The self-update check** is skipped on the command line whenever the run is offline, by the flag or by `offline = true` in a `--config` file. The desktop app checks when it starts, before a run's settings exist, so there only `ORIGINSTACK_NO_UPDATE_CHECK` stops it. It never blocks anything and fails silently: a background thread checks GitHub once, and if a newer release exists, the CLI prints one line at the end of the run and the desktop app shows a small clickable "Update available" note in the header (not a system notification). The desktop app passes the result to its window through a Qt signal, so the check can finish without touching UI widgets from the worker thread. Set `ORIGINSTACK_NO_UPDATE_CHECK` (to anything) to disable it outright; the Microsoft Store version never checks.

---

## Plate Solving

```bash
python originstack.py -d lights/ -o stacked.fits --plate-solve
```

The default solver (`--plate-solver auto`) is built in: it matches the stack's stars against a
local Gaia DR3 star index near a position hint — the session `info.json` solve on Celestron Origin
data, or the `RA`/`DEC`/`OBJCTRA` header keywords — in about a second. Index tiles it doesn't have
yet are downloaded once from Gaia and cached (`%LOCALAPPDATA%\OriginStack\star_index` on Windows,
`~/.cache/originstack/star_index` elsewhere, or `$ORIGINSTACK_STAR_INDEX`). The index holds about
120 stars per square degree, enough for an Origin-sized field; a narrow field it cannot solve is
retried once against a deeper Gaia cone, which needs the network the first time. For a machine that is
never online, fill the index ahead of time:

```bash
python tools/build_star_index.py --all                      # whole sky, ~1650 tiles, ~80 MB
python tools/build_star_index.py --ra 83.6 --dec 22 --radius 10
python tools/build_star_index.py --status
```

With `--offline`, the built-in solver still runs from the cached tiles. If it fails and an
astrometry.net key is set (`ASTROMETRY_API_KEY`, free from
[nova.astrometry.net](https://nova.astrometry.net/api_help)), `auto` falls back to
astrometry.net; `--plate-solver local` never goes online for the image.

When plate solving succeeds, WCS keywords (CRVAL, CRPIX, CD matrix) are written to the FITS header and the field's primary object is identified via the SIMBAD database. The output FITS will then display coordinate grids in DS9, AstroImageJ, PixInsight, and similar tools.

Alternatively, use the ASTAP solver:
```bash
python originstack.py -d lights/ -o stacked.fits --plate-solve --plate-solver astap
```
It needs [ASTAP](https://www.hnsky.org/astap.htm) and one of its star databases (D05 is enough for
an Origin-sized field). If ASTAP cannot solve the image, the built-in solver tries; the image is not
uploaded. ASTAP works entirely on your computer, so it also runs under `--offline`.

## GPU Acceleration

GPU acceleration uses CuPy and is opt-in (`--use-gpu`).

1. Install the CuPy wheel for your CUDA version, e.g.:
   ```bash
   pip install "cupy-cuda12x[ctk]"   # [ctk] brings the CUDA libraries as wheels; or cupy-cuda11x
   ```
2. Ensure your system has a compatible NVIDIA GPU and an NVIDIA driver installed.

```bash
python originstack.py -d lights/ -o stacked.fits --use-gpu
```

What it does, measured on an RTX 3050 laptop GPU (4 GB) with a 26-frame Origin session:
- The stack is bit-identical to a CPU-only run, with Phase 1 on the CPU pool (the default on cards
  this size) or on the GPU (`--gpu-phase1 on`: only the bias/dark/flat calibration runs on the card;
  Phase 1 8.6 s against 9.3 s).
- `--deconvolve rl`: the Richardson-Lucy step 8.5 s -> 2.2 s. Its result differs from the CPU one
  by floating-point rounding (FFT convolution on the card), not bit-identical.
- Little else runs on the GPU by default: alignment and stacking use the native warps, which are
  faster. The whole run took about as long as without `--use-gpu` (1m08s against 1m02s).
- The first run compiles CuPy's kernels (up to a minute or two); later runs use its cache.
- Installing CuPy does not slow down a run without `--use-gpu`: it is only imported when asked for.
- Not available in the packaged desktop app (it would need your own CUDA install).
- Falls back to CPU automatically if no GPU is available.

### `--gpu-coadd` (experimental, any GPU vendor)

A separate, opt-in GPU path for the combine pass of the proper coadd (on by default), through wgpu
(Vulkan, DX12 or Metal; no CUDA needed). It needs the native extension (`astro_native` 0.66.0 or later, which
includes the GPU code). On a 4 GB GTX 1650 Ti it took a real 206-frame session's combine pass from 17 s to 9 s,
with results within about 1e-5 of the noise of the CPU result (not bit-identical). If the GPU is missing
or fails, the run uses the CPU pass and says so. See [dev-notes/gpu-coadd.md](dev-notes/gpu-coadd.md).

## Support

OriginStack is free. If it saves you time, you can leave a tip on
[Ko-fi](https://ko-fi.com/originstack); the desktop app links there too ("Support
OriginStack" in its header). Bug reports and sample sessions that show a problem help
just as much: [open an issue](https://github.com/hd152/originstack/issues). For anything that does not fit an issue, write to
[originstack@originstack.site](mailto:originstack@originstack.site).

## License

Copyright (C) 2026 Tom Davenport

OriginStack is free software: you can redistribute it and/or modify it under the terms of
the GNU General Public License as published by the Free Software Foundation, either
version 3 of the License, or (at your option) any later version. It is distributed in the
hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full
text.

Releases up to and including 2.10.1 were published under the MIT License, and those
releases stay available under it. Third-party dependency licenses are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
