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

Optional native (Rust) acceleration of 80+ hot-path kernels: see the README's [build steps](README.md#native-rust-acceleration). The startup banner shows `Native accel: … ACTIVE` when it is in use.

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
| Cosmic ray rejection | auto | `--cosmic-ray-rejection` / `--no-cosmic-ray-rejection` (auto-skipped on deep rejection stacks) |
| Quality filtering | ✅ | `--no-quality-filter` |
| Affine registration | ✅ | `--no-affine` |
| Elastic (non-rigid) local registration (keeps the common crop: no full-field extension where a field is fitted) | where it helps | `--no-elastic-registration` (`--elastic-registration` = always) |
| Session-wide radial distortion model | ✅ (not where elastic registration fits a field) | `--no-distortion-model` |
| Local normalization before the rejection combine | where frame gradients differ | `--no-local-normalize` (`--local-normalize` = always) |

| Feature | Off by default | Enable |
|---------|:---:|---------|
| Alternative primary denoiser | ❌ | `--denoiser {acdnr,bilateral,aniso,nn}` (default `auto` = wavelet; `--wavelet-protect 0-1` tunes it, `curvelet` is an alias) |
| Other deconvolution | ❌ | `--deconvolve {rl,rl-sv,tv,sparse,survey}` (RL on GPU with `--use-gpu`; `survey` uses the field's Pan-STARRS image) |
| Star removal (`<output>_starless.fits` sidecar and `_starless.jpg` picture; the main output keeps its stars) | ❌ | `--remove-stars`; `--remove-stars-method nn` for the learned method (its sidecar is the starless linear stack; the nucleus of a galaxy target and galaxies in the Gaia DR4 catalogue are kept) |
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
| Planet, Moon and Sun video stacker (SER, AVI, MP4 or MOV; from source, MP4, MOV and compressed AVI need `pip install av`) | auto for a folder of only planet video | `--planetary-align multipoint` |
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

`--preset quick|quality|galaxy|nebula|narrowband|starfield|planetary|lunar` sets a group of parameters at once; what each one sets is in the [README](README.md#presets). `--auto` (on by default) tunes the rest for the detected target, so a preset is rarely needed.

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
