# OriginStack — Quick Reference

## One-Line Commands

```bash
# Basic stack with all defaults
python originstack.py -d lights/ -o stacked.fits

# With verbose per-frame output
python originstack.py -d lights/ -o stacked.fits -v

# Auto target detection is on by default (no API key needed); --no-auto turns it off
python originstack.py -d lights/ -o stacked.fits -v --no-auto

# Specific target preset
python originstack.py -d lights/ -o stacked.fits --preset galaxy

# Keep all frames (disable quality filter)
python originstack.py -d lights/ -o stacked.fits --no-quality-filter

# Debug registration problems
python originstack.py -d lights/ -o stacked.fits --debug registration

# Health check without stacking
python originstack.py -d lights/ --health-check

# Dry run — see resolved parameters without processing
python originstack.py -d lights/ -o stacked.fits --dry-run

# Iterate fast on the SAME output — re-runs skip Phases 1-3 (redo post only)
python originstack.py -d lights/ -o stacked.fits --keep-checkpoint

# Redo post-processing on an earlier run's linear stack (no light frames needed)
python originstack.py --from-stack stacked.fits -o restyled.fits --stretch-color channel

# The same with a look saved in the desktop app (stretch, detail, curves, colour)
python originstack.py --from-stack stacked.fits -o restyled.fits --look stacked_look.json

# Incremental stacking — fold a previous night's saved stack into this run
python originstack.py -d tonight/ -o m51_v2.fits --merge m51.fits

# Prefer a GUI? python desktop_app.py opens a native window with live
# progress, log, and an interactive preview instead of the command line.

# Star spectrum from raw frames taken through a grating (experimental):
# a hot white star first, then others of the same night calibrated from it
python originstack.py spectrum -d vega_frames/ -o vega.fits
python originstack.py spectrum -d arcturus_frames/ -o arcturus.fits --reference vega.fits

# Clean up a collection: flag poor lights (dry run, then apply)
python originstack.py --quality-sweep -d collection/
python originstack.py --quality-sweep -d collection/ --apply     # renames to *.fits.rejected
python originstack.py --sweep-undo -d collection/                # restore everything
```

### Optional native (Rust) acceleration
80+ hot-path kernels run in Rust when the `astro_native` module is built
(stacking combines ~4–100×, Lanczos warp for alignment and drizzle ~5–26×,
L.A.Cosmic, median filters, DBE sampling+fit,
anisotropic diffusion ~37×); otherwise a numpy fallback is used. Build once:

```bash
cd ext/astro_native && maturin develop --release           # into a venv
# or (system Python): python -m maturin build --release && pip install --force-reinstall target/wheels/astro_native-*.whl
```

The startup banner shows `Native accel: … ACTIVE`; accelerated steps log `[rust] …`.

---

## Understanding Verbose Output

### Quality Metrics

With `-v`, each frame gets two lines:

```
    light_001.fit: score=87  SNR=42.1  stars=156  FWHM=3.4  sharpness=120
      bg=512.3  noise=8.41  brightness=18.2  contrast=12.1  dynamic_range=4200
```

| Metric | Meaning |
|--------|---------|
| score | Composite quality; the quality filter compares it with the session's reference score (the 90th percentile) |
| SNR | Signal to noise |
| stars | Detected star count (drops with cloud, haze or bad focus) |
| FWHM | Median star width in pixels (rises with bad seeing, focus or tracking) |
| sharpness | Fine-detail measure |
| bg / noise | Sky background level and its noise |
| brightness / contrast / dynamic_range | Exposure level and tonal spread |

Compare a frame with its neighbours rather than with fixed values: the numbers depend on the camera, the target and the exposure. By default a frame is rejected when its score falls more than 50% below the reference (`--quality-threshold`).

### Shift Output

```
light_001.fit: shift=(+0.1, +2.1) px, magnitude=2.10 px
               ↑                       ↑
        X and Y pixel offsets     Total displacement
        (+ = right/down)          (Pythagorean distance)
```

**Shift magnitudes:**
| Magnitude | Meaning |
|-----------|---------|
| < 0.5 px | Excellent tracking |
| 0.5–5 px | Normal for unguided or lightly guided |
| 5–15 px | Check guiding; will be corrected by registration |
| > 15 px | Possible guide star loss or mount problem |

---

## Shift Pattern Guide

| Pattern | Likely Cause | Action |
|---------|-------------|--------|
| Small stable scatter ≤ 0.5 px | Perfect tracking | Nothing |
| Steady linear drift | Polar alignment or RA tracking rate | Tune mount |
| Oscillation (1–3 px repeating) | Wind, vibration, or periodic error | Check mount stability |
| Sudden large jump then return | Guide star loss, auto-guider correction | Review those frames |
| Increasing magnitude over time | Slow PE or Dec drift | Check alignment |
| High random scatter | Atmospheric seeing | Normal at high magnification |

---

## Diagnosing Problem Frames

**Scenario: One frame has low contrast AND a large shift**
```
light_001.fit: score=88  stars=156  contrast=12.1  shift=0.22 px  ← normal
light_002.fit: score=87  stars=163  contrast=11.9  shift=0.22 px  ← normal
light_003.fit: score=41  stars= 87  contrast= 8.3  shift=6.60 px  ← PROBLEM
light_004.fit: score=86  stars=161  contrast=12.0  shift=0.30 px  ← normal
```

Frame 003 likely had a focus adjustment or brief cloud. The quality filter rejects it automatically. (The quality and shift values come from separate log lines; they are lined up here for comparison.)

---

## Post-Processing Default Flags

| Feature | On by default | Disable |
|---------|:---:|---------|
| Background extraction (DBE) | ✅ | `--no-background-extraction` |
| Proper image coaddition | ✅ | `--no-proper-coadd` |
| Luma denoising (wavelet, or the learned deconvolver, next row) | ✅ | `--denoiser none` |
| Learned deconvolution in place of the wavelet denoiser (under `--auto`: Origin data and galaxies; other cameras only when the stack passes its star checks) | ✅ | `--deconvolve off`, or pick a `--denoiser` |
| Colour calibration against Gaia (online, needs a sky position) | ✅ | `--no-color-calibrate` |
| Colour-preserving stretch | ✅ | `--stretch-color channel` |
| Chroma noise reduction | ✅ | `--no-chroma-nr` |
| Star reduction | ✅ | `--no-star-reduce` |
| Local contrast enhancement | ✅ | `--no-local-contrast` |
| CA correction | ✅ | `--no-ca-correction` |
| Cosmic ray rejection | auto | `--no-cosmic-ray-rejection` (auto-skipped on deep rejection stacks) |
| Quality filtering | ✅ | `--no-quality-filter` |
| Affine registration | ✅ | `--no-affine` |
| Elastic (non-rigid) local registration | where it helps | `--no-elastic-registration` (`--elastic-registration` = always) |
| Session-wide radial distortion model | ✅ (not where elastic registration fits a field) | `--no-distortion-model` |
| Local normalization before the rejection combine | where frame gradients differ | `--no-local-normalize` (`--local-normalize` = always) |

| Feature | Off by default | Enable |
|---------|:---:|---------|
| Alternative primary denoiser | ❌ | `--denoiser {acdnr,bilateral,aniso,nn}` (default `auto` = wavelet; `--wavelet-protect 0-1` tunes it, `curvelet` is an alias) |
| Other deconvolution | ❌ | `--deconvolve {rl,rl-sv,tv,sparse,survey}` (RL on GPU with `--use-gpu`; `survey` uses the field's Pan-STARRS image) |
| Star removal (`<output>_starless.fits` sidecar) | ❌ | `--remove-stars` (`--remove-stars-method nn` for the learned method) |
| Coarse chroma-NR (colour blotches) | auto | config key `chroma_nr_large_sigma` |
| Preview black point (sky-σ) | -0.0868, set per target by `--auto` | `--preview-black-sigma 2` |
| Drizzle super-resolution | ❌ | `--drizzle-scale 2.0` |
| Frame transparency gate (cloud/haze) | ❌ (measured always) | `--transparency-min 0.8` |
| Row/column banding removal | ❌ | `--banding-removal` |
| Session diagnostics plots + CSV | ❌ | `--session-report` |
| Noise validation (odd/even halves) | ❌ | `--noise-validate` |
| Moving-object (asteroid) search | ❌ | `--moving-objects` / `--moving-objects-stack` |
| Light-curve period/transit analysis | ❌ | `--photometry-timeseries --lightcurve-analysis` |
| Bayer-aware drizzle (undersampled data) | ❌ | `--cfa-drizzle` |
| Satellite and aircraft trails | ❌ | `--trail-reject` (per frame) / `--outlier-masks` (before the combine) |
| Joint multi-frame restoration (`<output>_imagemm.fits`) | ❌ | `--imagemm 50` |
| Planet, Moon and Sun video stacker (SER, uncompressed AVI) | auto for a folder of only planet video | `--planetary-align multipoint` |
| Picture with a caption strip, to post | ❌ | `--share-card` |
| Detail, curves and colour after the stretch | ❌ | *Finish* tab in the desktop app, then `--look <output>_look.json` |
| Star catalogue / light curves | ❌ | `--photometry` / `--photometry-timeseries` |
| Double-star measurement | ❌ | `--double-star auto` |
| What changed in the field | ❌ | `--field-check`, or `--transient-detect REF.fits` against an earlier stack |
| Greyscale frames whose headers do not say so | auto | `--mono` |
| Denoise/contrast a starless layer | ❌ | `--starless-process` |
| Layered preview stretch | ❌ | `--layered-stretch` |
| Plate solving | ❌ | `--plate-solve` |
| Galaxy exclusion masking | auto for galaxy targets | `--galaxy-mode` / `--galaxy-center X,Y` |

---

## Presets

```bash
--preset quick        # Fastest: mean stack, minimal post-processing
--preset quality      # sigma_clip 2.5, wavelet + ACDNR, deconvolution, cosmic-ray rejection (slower, not better than the defaults)
--preset galaxy       # GHS stretch, deconvolution, star reduction, wavelet + bilateral
--preset nebula       # GHS stretch, curvelet + ACDNR
--preset narrowband   # Tuned for Ha/OIII/SII data
--preset starfield    # No star reduction, minimal processing
--preset planetary    # No background, with deconvolution
--preset lunar        # Linear stretch, no star reduction
```

`--auto` (on by default) tunes the rest for the detected target, so a preset is rarely needed.

---

## Collecting a Diagnostic Log

```bash
python originstack.py -d lights/ -o out.fits -v 2>&1 | tee diagnostic.log
```

The `diagnostic.log` file contains:
- Per-frame quality metrics and shift values
- Reference frame selection
- Frame rejection reasons
- Stacking configuration
- Phase timing

---

## Common Questions

**Q: How do I know which frames were rejected?**  
Each rejected frame is logged as `REJECT <frame>: <reason>`. `--frame-report` also writes the reasons per frame.

**Q: Can I re-run post-processing without re-stacking?**  
Yes. `--from-stack STACK.fits` runs Phase 4 on an earlier run's linear stack with that run's saved settings; any flag you add changes just that setting. Or use `--keep-checkpoint` on the first run, and later runs with the same output load the raw stack from the checkpoint automatically.

**Q: My shifts are all > 10 px — is that a problem?**  
Not necessarily. Registration will correct them. Large shifts only matter if they exceed the image border (> ~50 px for typical setups), which would cause the valid crop to cut off too much. Use `--debug registration` to inspect.

**Q: Why does the preview JPEG look different from the FITS?**  
The FITS is stored as linear float32 data. The JPEG has a stretch applied (GHS by default). Load the FITS in PixInsight, Siril, or AstroImageJ and apply your own stretch.

**Q: Frames look OK but post-processing is too aggressive?**  
Try `--no-star-reduce --no-local-contrast` first to isolate which step is causing issues. Then use `--debug diagnostic` to get a FITS snapshot before each step.

---

## Further Documentation

- [README.md](README.md) — Installation, quick start, examples
- [Command-line page](https://originstack.site/command-line.html) — Every option with its full help text
- [PROJECT_SPEC.md](PROJECT_SPEC.md) — Features and architecture in detail
