# Camera profile (Origin178) — measurements and decisions

Measured 2026-10-07/08 on one Origin (unit `932f562381e97ce70`), every session on
disk: 32 at ISO 200, 10 at ISO 500, firmware 1.2.5282 / 1.3.5343 / 1.4.6084, sensor
20.9-35.2 °C. Tool: `tools/measure_camera_profile.py` (gain + CFA). The colour and
library numbers came from scratch scripts on linear (Phase 1-3) stacks of every
session with >= 20 lights and on 6 calibrated frames per session.

## 1. Gain — shipped

* **Estimator.** Two-point photon transfer on *consecutive raw lights*:
  `gain = (signal - pedestal) / (var(F1 - F2)/2 - floor)`, sky-end signal bins,
  sigma-clipped variance (`camera_profile.raw_pair_gain`).
  * The variance-vs-signal **slope** (noise_model.py's method) does not work on raw
    Origin data: values come in coarse steps, a MAD of stepped data takes only a few
    discrete values, and over one frame's narrow sky range the slope was mostly
    quantisation (session-to-session scatter 10-16%, R/G/B in one session up to 30%
    apart). Temporal differencing alone did not fix that; the two-point ratio did.
* **Result.** ISO 200: 0.0161 e-/ADU raw two-point, **±1.4% between 31 sessions**,
  no dependence on firmware or temperature (corr -0.03); the remaining correlation
  with sky level (+0.64) is the read + dark noise left in the variance. Fitting
  `1/g_meas = 1/g + floor/S` across sessions: **ISO 200 g = 0.0164-0.0166**
  (floor 7.5-20k ADU², residual 0.7-1.2% R/G, 2.9% B), **ISO 500 g = 0.0063-0.0066**
  (8 sessions). Shipped 0.0165 / 0.0064 with per-channel floors.
  Header `EGAIN`: 0.0742 / 0.0297 — 4.5x / 4.6x too high.
* **Read noise not shipped.** The Origin reuses library calibration frames (every
  session's `bias0009.fits` is the same file); their pair noise (31.45 ADU at ISO 200,
  identical to the digit in every ISO 200 bias = 0.5 e-) implies averaged masters.
  Nothing in the pipeline consumes read noise.
* **Check per run** (`verify_gain`, photometry runs only): the middle two lights;
  dim-sky sessions with the floor: Whirlpool 2026-04-06 0.0164, Sagittarius (2800 ADU
  sky) 0.0157, Needle (ISO 500) 0.0063 — all within the 15% tolerance.

## 2. CFA equalisation prior — not shipped

`cfa_frame_stats` through the real Phase 1 calibration, 8 frames per session:

| | within a session | between sessions |
|---|---|---|
| G2/G1 gain | ±0.00008 | ±0.0018 (ISO 200), ±0.003 (ISO 500) |
| 2x2 green offsets (rcd) | 0.35-0.6 ADU | 5-11 ADU std |
| 2x2 green offsets (malvar) | 0.4-0.8 ADU | 4-15 ADU std |

Sky level does not explain the between-session part (a linear sky model leaves the
std unchanged). A camera-wide value would be worse than the per-session
measurement, which `_measure_session_cfa` already does. Open lead: the session's
flat or sky colour.

## 3. Per-unit library — not built

* **Bad pixels.** Persistent outliers (> 6 sigma against the same-plane 3x3 median in
  >= 5 of 6 frames) over 33 sessions: every pixel hot in >= 16 sessions is already in
  the session dark's hot map, all recurring cold pixels are too; at most 8 recurring
  hot pixels would be added. (The dark map itself flags 214,576 pixels = 3.4% of the
  sensor — probably over-flagging; not investigated.)
* **Vignetting.** Fractional background shape after flat calibration (block median
  of 6 debayered frames, 30 fields without frame-filling nebulosity): pairwise
  correlation between sessions ~0.3, a common 0.5-0.7% rms pattern. Leave-one-out
  (map from the other sessions) after removing a quadratic — DBE removes at least
  that — improves the residual by **3% (R), 5% (G), 0% (B)**. Pinwheel's 1.5-2.8%
  R-G residual is not shared with other nights. `--vignette-map` stays for manual use.

## 4. Colour response — slopes shipped, curves not

* No usable published QE curve was available, and inventing one was not an option.
* Instrumental colour vs Gaia BP-RP on the linear stacks (the solar fit's star
  selection, SNR > 20): **B-R slope median 0.828, ±0.06 between nights** (bootstrap
  per session ±0.02-0.10); **G-R slope 0.27-0.77, median 0.40 — night-dependent**
  well beyond its bootstrap error (Crab 0.27±0.01, Needle 0.61±0.04; ISO 500 nights
  0.45-0.61; some April ISO 200 nights high). Unexplained.
* **Decision test.** Sessions with >= 40 stars, 6-14-star random subsamples, white
  point against the session's full free fit, prior from the *other* sessions:

  | stars | B-R free / prior (median, p90 mag) | G-R free / prior |
  |---|---|---|
  | 6 | 0.043 / 0.029, 0.113 / 0.073 | 0.028 / 0.024 |
  | 10 | 0.034 / 0.024, 0.091 / 0.059 | 0.021 / 0.020 |
  | 14 | 0.030 / 0.022, 0.077 / 0.054 | 0.018 / 0.019 |

  So `fit_channel_scales_solar(slope_prior=)` keeps the profile's slopes and fits
  only intercepts with 6-14 good stars (a free fit is unchanged at >= 15).
* **Saturation guard fallback.** On a sparse field the 99.99th percentile is the sky,
  so `0.6 x p99.99` sat below every star's sky-inclusive peak and rejected them all;
  when that leaves too few stars, saturation is judged at `sky + 0.7 (max - sky)`.
* **Effect on the 28 real stacks** (scales with/without the prior, COLCAL undone):
  25 unchanged to the last digit; Duck and NGC 2244 2026-03-12 now calibrate by a
  normal free fit (70 / 23 stars, rescued by the guard fallback; R 0.709, B 1.06,
  in line with the other nights); the 21-frame RA 12h27 field calibrates through the
  prior (10 stars) where it had none; M37 still declines (below).
* Rich clusters (M37) declined because `match_gaia_field` keeps the brightest few
  hundred Gaia stars (G 10.8-12.9), all saturated in 20 s subs -- fixed in section 6.

## 5. Photometry noise model — rebuilt on the raw gain (2026-10-08)

`noise_model.measure_noise_model` was the variance-vs-signal *slope* on the processed
frames. Against raw gain x processing scale (processed own-channel sample / raw above
the pedestal, same pixels; 12 frames per session) it read R/G/B 0.72/0.88/0.89
(Sunflower), 0.68/0.86/0.68 (Whirlpool 05-10), 1.33/1.07/0.93 (Pinwheel 01-18),
0.46/0.40/0.60 (Needle) and **negative** on Crab (-0.53/-0.51/-0.88) and M101 04-27.
A clipped variance instead of the MAD did not fix it (0.3-1.35x): the cause is the
flat, not quantisation -- after flat division a uniform sky has one signal level and
more noise in the vignetted corners, so within a frame variance no longer follows
signal. It is now `k_c = s_c / g` (raw gain from the profile or the session's own
two-point estimate, master-bias pedestal).

**Effect: none measurable on Origin data.** `--photometry-timeseries` on Sunflower
2026-03-12, 338 Gaia stars, old vs new: median reduced chi^2 1.41 / 1.41 overall,
G 13-14 1.15 / 1.15, G 14-15 1.19 / 1.19, G 9-12 6.36 / 6.35 -- with ~11,000 ADU of sky
per pixel the sky term dominates every aperture, and the bright-star excess is
not Poisson. The fix is for correctness (a negative k failed the `k > 0` check and
photometry fell back to a header gain 4.5x off).

## 6. Colour calibration on rich fields (2026-10-08)

`fit_channel_scales_solar` re-queries Gaia from just fainter than the faintest
saturated matched star (`match_gaia_field(min_g=)`, `gaia_cone_search(min_mag=)`)
when too few unsaturated stars remain and at least half of the candidates were
saturated. M37: 105 of the matched stars saturated, re-queried from G > 13.0, 75 good
stars, scales R 0.715 B 1.042 (other nights R 0.71-0.76, B 1.05-1.13), B-R slope 0.72.

### Firmware facts and ISO-mismatched darks (2026-10)

**What the firmware says (Origin 1.4.6084, read as data, not run).** The core software drives `Origin178`, `Origin678C` (own camera firmware file `Origin678C.img`; IMX678, most likely the Mark II's), `QHY183C`, `ASI183MC` and `ASI294MC` (`camera_profile.ORIGIN_PLATFORM_CAMERAS`); only the Origin178 has a profile here. It converts the app's ISO to camera gain with a quadratic (coefficients A/B/C in `Camera-Settings.json` on the data partition, not recoverable from the image we have), scales darks by exposure, gain and temperature, and keeps darks per gain/exposure/bit depth plus factory darks/flats/biases. A profile for the other cameras needs one session from each (`tools/measure_camera_profile.py`).

**ISO 500 lights with an ISO 200 dark.** 3 of 33 local sessions (Eyes Galaxies 2026-03-19, Messier 37 2026-03-19, Pinwheel 2026-01-18) pair ISO 500 lights with the Origin's ISO 200 dark; OriginStack scales the dark's (dark - bias) part by exposure only. The Origin's dark and bias files are not a clean pair: their smoothed difference is -70 to -170 ADU on most sessions and +1600 ADU on Pinwheel, with 150-280 ADU of spatial structure. Stacked three ways each (default settings; quadratic-removed residual of star-masked 32 px block medians, edge-minus-centre, outliers):
- *x2.58 (the ISO gain ratio, 0.0165/0.0064 e-/ADU) on top of the exposure ratio:* edge glow fell in R and G on Messier 37 and Eyes (R +17.8 -> +0.5, +14.6 -> +2.5 ADU) but overshot in B (-7.9, -6.5); whole-frame residual 0-10% worse; on Pinwheel R residual 276 -> 440 ADU and pixel noise +57% (G/B 13-16% better). The ratio multiplies the dark/bias offset error too.
- *No dark:* worse than either on Messier 37 and Eyes (outliers 2-4x on Messier 37); on Pinwheel R better than the scaled dark, G/B worse.
Not changed then: the dark was used as before, scaled by exposure, and the run says when its ISO differs from the lights' (`cli._warn_dark_iso_mismatch`).

**Fixed where the lights confirm it (2026-12-27, issue #647).** The Whirlpool's July 2026 sessions (ISO 500, ISO 200 dark) left a magenta glow in the corner of the combine: the glow is equal in raw R, G and B and white balance colours it. `dark_scale.py` already fitted a scale of 2.8-3.1 there and refused it (`DARK_SCALE_MAX_DELTA`). `dark_gain_ratio` now takes the ratio of the two profile gains (2.58), and `decide_iso_dark_scale` accepts a fit that agrees with it (0.5-1.8 times the ratio, scatter and error under 0.1 of it); the ratio is never applied on its own. This path fits each CFA plane by itself: the mosaic's block median came out 0.1-0.3 too high and left 12-22 ADU of overshoot, against 5-6 ADU on the three Whirlpool sessions. 45 of 278 local sessions have no dark at the lights' ISO, 36 of them with an ISO 200 dark. Of those 36, 10 are now corrected (corner against a quadratic sky, rms of the CFA planes: 107-177 -> 5-33 ADU; Whirlpool 107/143/137 -> 6/5/5), none got worse, and 26 keep the scale they had. Of these, 8 have the dark 1600 ADU above its bias; the others are nebula fields, fits too loose for the limits (Messier 37, Eyes Galaxies) or have one bad probe frame (NGC 891 2026-11-02, which would fit 2.56). Not covered: ISO 2000 darks (no profile gain).

### Origin Mark II (Origin678C): what a profile needs (2026-12-18)

**Status (2026-12-21).** Measured profile at ISO 200, 500 and 1000 (ISO 200 added 2026-12-21, below) (`src/data/camera_profiles/Origin678C.json`, no longer provisional), from 11 sessions of one unit that roelb (Cloudy Nights; Belgium, Bortle 4 per roelb) shared: firmware 1.2.5282 to 1.5.6286, sensor 8.5-23.4 C, 64-302 lights each. `tools/measure_camera_profile.py` ran on the owner's side (80 GB of sessions stay off the repo); its output, one JSON line per session, is the only data used here. The Mark II uses a Sony IMX678-AAQR1 (colour, back-illuminated, 3856 x 2180, 2.0 um pixels, GBRG; [Celestron's Mark II page](https://www.celestron.com/products/used-celestron-origin-mark-ii-intelligent-home-observatory)) and its frames carry `CAMERA = 'Origin678C-<unit>'`.

- **Gain, ISO 1000:** two-point photon transfer on consecutive lights, pedestal from each session's master bias, 9 of 10 sessions usable (one had 1,008 ADU of sky, under the tool's 1,500). Raw medians 0.01023/0.01010/0.01009 e-/ADU (R/G/B), 2.3% session scatter, rising with sky (corr +0.90), so the floor fit `1/g = 1/g0 + floor/sky` gives 0.01064 +- 0.00005, 0.01037 +- 0.00009, 0.01063 +- 0.00014; the profile uses the all-channel 0.01055. That is 0.944 x EGAIN/25 (0.2793 / 25 = 0.01117): the camera stores each ADC count as 25 ADU (99.96% of light pixels are multiples of 25) and the header's gain is about 6% high. astro-analyzer's 0.0091-0.0101 agrees with the raw, uncorrected values. The bright twilight session (38,500 ADU of sky) alone read 0.01052.
- **Noise floor, ISO 1000:** 46,338 / 23,163 / 56,418 ADU^2 (R/G/B, +- 8/31/20%). It holds read noise, dark current and any pedestal error, as the Origin178's does; the earlier 7540 ADU^2 bound from bias masters alone was too low for real lights.
- **ISO 500:** one session (NGC 2174, 8.5 C), raw two-point gain 0.0203, a lower bound with no floor fit. The entry is EGAIN/25 x 0.944 = 0.02109 (header EGAIN 0.5586), and the floor the ISO 1000 floor scaled by the gain ratio squared. Measure it from more sessions when they come.
- **Pedestal:** 4989-4992 ADU from the session biases (4991 at ISO 1000, 4989 at ISO 500). The Mark II's darks sit 100-400 ADU below the bias, as the Origin178's do.
- **CFA:** session CFA equalisation measured G2/G1 gain 0.980 (std 0.073, 24 frames) at ISO 1000 and 0.908 at ISO 500, and a 2x2 green grid of about +-4 ADU (rcd) that grows with sky (0.3 ADU per 1000 ADU). Nothing shipped from this yet.
- **Not done:** colour slopes against Gaia (needs a star field run with network access), flats/vignetting, ISOs other than 200/500/1000, and the learned steps (`NN_TRAINED_CAMERAS` stays Origin178 only).

**Whole set on the maintainer's drive (2026-12-21).** roelb's full archive is now local (`D:/astro/OtherCameras/OriginMk2`, 65 GB, not redistributable): 19 targets, 21 session folders with lights, bias, dark and flat (one folder, "NGC 5465", is a byte-identical copy of the NGC 4565 2026-04-07 session without calibration; five targets and 12 lights in two others are 0-byte files from an interrupted copy). Two sites (latitude 51.15 and 50.02), firmware 1.2.5282-1.5.6286, sensor 8-26 C, ISO 1000 (18 folders), 500 (NGC 2174, NGC 7380), 200 (NGC 7635).
- **Re-measured with the tool** (now skips 0-byte lights): ISO 1000, 16 sessions with sky >= 1,500 ADU, floor-corrected 0.01063/0.01036/0.01043 (R/G/B; floors 48,421/25,163/36,360 ADU^2), within 1% of the entry except B (-1.9%); raw medians 0.01018/0.01007/0.01004. ISO 500, two sessions, raw 0.0203-0.0205; with the entry's floor 0.0205 (G) to 0.0211 (R, B), against 0.02109. Entries kept.
- **Twilight series: only one usable.** NGC 6946 starts at sun -13 deg, but the city sky swamps the twilight (G 11,900 -> 10,600 ADU over 307 frames), and the frames are flat inside (about 3% vignetting), so no fit within one session at ISO 1000. NGC 7635 (ISO 200, sun -11 -> -25) falls 4,500 -> 3,000 ADU over its first 80 frames: 60 consecutive pairs (dense over the first 90 frames), per CFA plane, block-median background removed from the difference, stars masked (same-site correlation of the masked difference 0.01-0.05), `var/2 = S/g + C`: R 0.0511, G1 0.0507, G2 0.0513, B 0.0525 e-/ADU (bootstrap +-0.0002-0.0005, residual 0.5-0.8% rms), C 2664/891/1311/3050 ADU^2. G's C matches the ISO 1000 floor scaled by the gain ratio squared (927); R/B sit 40% above theirs. Shipped as ISO 200: 0.0515 (0.922 x EGAIN/25, against 0.944 at ISO 500/1000; one session, so the 2% gap may not be real), floors from C, pedestal 4989 (the session bias).
- **CFA (GBRG probe):** G2/G1 gain 1.000 (std 0.003, 144 frames at ISO 1000; 1.000 at ISO 500 and 200), against 0.980 (std 0.073) and 0.908 reported from the owner-side run: those were probably taken before the probe used the session's Bayer pattern. 2x2 green grid +-3 ADU (rcd), growing with sky at ISO 500 only (0.8 ADU per 1000 ADU, corr 0.98).
- **Test stack (Sh 2-86, 121 x 15 s, ISO 1000, 26 C, default settings + `--photometry`):** 120/121 frames, 9.7 min; tracking drift of 570 px over 30 min (26% of the frame), all registered (20 by blind match); WCS refined against Gaia, 75 stars, rms 0.53 px; colour calibration on 60 Gaia stars, B-R scatter 0.033 mag; photometry 458 Gaia matches, ZP +-0.004-0.013 mag. The gain check could not run (sky 1,183 ADU, under 1,500). `--auto` took the target from `info.json` ('NGC 6823', the cluster) and treated the field as a star field, with a 2.2 sigma black point: the faint Sh 2-86 emission (tens of ADU on a 1,200 ADU sky) is in the linear stack and gone from the preview. Not a Mark II problem: target inference prefers `info.json` over a folder name naming the nebula.

The tool now finds an Origin session's bias in its `Calibration` folder (inside the session, beside it or one level up; `--bias` overrides) and runs the CFA probe with the session's own Bayer pattern (it was always RGGB).

**Checked on real Mark II frames (2026-12-19).** roelb (Cloudy Nights) shared Mark II frames from his site in Belgium (Bortle 4, per roelb; OriginStack's background-level estimate read ~7, but that estimate is tuned to the Origin178 and is not valid for the Mark II's 25 ADU steps): two 20 s ISO 1000 lights of M33 (firmware 1.5.6286, 12.7 C, 2026-11-15), the session's `info.json`, and the scope's 9-frame bias and 30 s dark masters (firmware 1.2.5282, 26 C, 2025-12-03) and 30-frame ISO 100 flat (1.4.6084). Kept outside the repo (not cleared for sharing). Findings:
- The run recognises the camera (`Origin678C`, provisional profile line), debayers GBRG with natural colour, and registers and stacks both lights (FWHM 6.4-7.0 px, ~195 stars per sub).
- The 25 ADU step is real: 99.96% of light pixels are multiples of 25 (the rest are 65535).
- Gain: two-point photon transfer on the two lights (2040 blocks of 32 px per colour plane, master bias as the pedestal) gives 0.0100-0.0102 e-/ADU in all four planes, about 10% under EGAIN/25 = 0.01117, the same gap astro-analyzer found. The profile keeps 0.01117 (the bias is not the true zero: the dark sits 314 ADU below it).
- The warm dark (26 C for 12.7 C lights) fits the lights' pixel pattern at about 0.43x its 30 s level (least squares on 5 px high-passed planes, 0.34-0.48 across warm-to-very-hot pixels) against the 0.67x exposure ratio. This does not matter as things stand: the master dark is smoothed (`_smooth_master`), so only its smooth level, a flat ~-314 ADU, is subtracted.
- The 5-sigma hot pixel map flags 584,394 pixels (7%). Capping it at the hottest 0.5% made the two-frame stack's sky 6.6% noisier (sigma 594 -> 633) with the same FWHM, so the map stays as it is. Subtracting the dark's pixel pattern at 0.43x before a 0.5% map lowered single-frame noise 3% against no correction, but replacing 7% lowers the measured noise more (partly because a neighbour median is smoother than a pixel). Worth testing on a whole session before changing anything.
- The calibration report misread these frames (flat channels named as RGGB, dark rated "Poor" from its raw median, bias noise taken after smoothing); fixed in the report only.
Still needed for a measured profile: a whole session folder, ideally into dawn (list below).

**What to ask a Mark II owner for** (enough for an S50-style profile, section 8):
1. Two or three whole session folders copied off the scope (FTP since firmware 1.2.5094, or USB): every `Light*.fits`, the session's `info.json`, and the `Calibration` folder (bias, dark, flat; on the FTP share since 1.2.5171). Not the finished TIFF: the raw subs.
2. One session that runs into dawn or starts at dusk, so the sky climbs from dark to bright over a few hundred frames. That twilight series gives the gain per channel (variance against signal), as the m17 series did for the S50.
3. At least one rich star field (an open cluster such as M37 or M35) for the colour slopes against Gaia.
4. The firmware version and the ISO used; a second ISO if they can spare a night.
5. Permission: whether the frames may ship as a public sample session (CC BY 4.0) or stay private.

**Then:** run `tools/measure_camera_profile.py` on the sessions, fit the twilight series as in section 8, write `src/data/camera_profiles/Origin678C.json` (shape 3856 x 2180, 2.0 um, Bayer from `info.json`), and check the learned denoiser and deconvolver on one stack before adding `Origin678C` to `auto_settings.NN_TRAINED_CAMERAS` (the network was trained on Origin178 stars; the rescale handles the width, not the noise).

## 7. DWARF mini tele (2026-12-11)

**Data.** From the public dataset GitHub `tepliyk/dwarf-mini-aavso` (data CC BY 4.0): the gain
series are its release v2026.10.26, the NGC 869 session below its release v2026.10.27. One evening-twilight series: DWARF mini
firmware 1.1.4.19, tele camera (IMX662 OSC, RGGB, 2.9 um, 150 mm), GAIN 0, 725 x 0.25 s
RAW FITS in 13 folders over 32 min, blank static sky, 1280x720 (planetary RAW mode),
12-bit values in a 16-bit container, sky from ~3200 ADU down to ~15 ADU above a
pedestal of ~200. Kept outside the repo (USB drive `astro/OtherCameras`). No bias,
dark or flat. No hot pixels at all in the darkest frames (203-226 ADU): the firmware
seems to correct them.

**Header.** `ORIGIN = 'DWARFLAB'`, `INSTRUME = TELESCOP = 'DWARF mini'`, `CAMERA =
'TELE'` (the lens, not the model), `GAIN` = the scope's gain setting (not e-/ADU),
`FIRMWARE`, `DET-TEMP`. `camera_profile.identify` names the model `DWARFminiTele`
(instrument + lens; `WIDE` is another sensor) and keys the profile by `GAIN`
(`CameraId.setting = 'gain'`). `DATE-OBS` is the **end** of the exposure in the phone's
local time (UTC+2 here) with no `TIMEZONE` keyword -- not handled: times from these
headers are off by the zone offset plus half an exposure.

**Gain.** Slope of var(F1 - F2)/2 against signal over all folders (`raw_pair_gain`'s
binning and clipped variance; the slope does not depend on the pedestal): R 9.51,
G 9.70, B 9.58 e-/ADU; fitted below 1500 ADU 9.39-9.44, above 400 ADU 9.58-9.78
(a small curvature, not chased). The dataset's own photon transfer (MAD on 25x25
tiles, below 1500 ADU; `gain/ptc_gain_gain0_2026-10-26.json`) gave 9.79 / 10.05 / 9.67 -- 1-4% higher; its README table lists 9.50 / 10.05 / 9.41. Shipped **9.6 e-/ADU at
GAIN 0**, floor 1.0 / 1.5 / 1.2 ADU^2 (intercept + 200/g), pedestal 200.

**Pedestal and `min_signal_adu`.** Without bias frames the pedestal is 200 +- ~10 ADU
(the intercept gives 200-210 for a read noise of 1-1.5 ADU, the darkest frames'
lower tail fits both). A 10 ADU pedestal error moves a two-point gain by 7% at 150
ADU of sky, so the profile sets `min_signal_adu: 150` (the Origin's default of 1500
would reject every 12-bit night sky). `verify_gain` on the real folders: 9.38-9.72
where the sky is >= 150 ADU, unchecked below.

**Frame size.** Astro-mode lights are 1920x1080 (a PixInsight master of a DWARF mini
NGC 7380 session in the same folder). The profile accepts both shapes (`shapes`);
that the gain is the same in astro mode is an assumption, checked per run only by
`verify_gain` (photometry runs).

**Not changed.** The learned steps stay Origin-only (`NN_TRAINED_CAMERAS`), and the
desktop's "trained on Origin data" note now names any camera outside that list,
profiled or not (`desktop_control.unprofiled_camera`).

### DWARF mini astro session: NGC 869, 2026-09-03 (layout and GAIN 60)

**Layout** (as the files came): `raw/` (45 x 30 s, GAIN 60, 1920x1080, `DET-TEMP` 31),
`onboard_stack/` (the scope's `stacked-16_*.fits`: an RGB cube, 1350 s, with a solved
TAN-SIP WCS, no `NCOMBINE`; plus `shotsInfo.json`), `calibration/{bias,dark,flat}/`.
The calibration headers hold only the frame size and `BAYERPAT`; exposure, gain,
temperature and the scope's stack count are in the names
(`dark_exp_30.000000_gain_60_bin_1_31C_stack_20.fits`, `bias_gain_2_bin_1.fits`,
`flat_gain_2_bin_1_ir_1.fits`). Before: the run found no calibration (discovery is not
recursive), pooled `raw`/`onboard_stack`/`calibration` as three sessions, and took the
onboard stack as a 46th light (rejected only as a statistical outlier). Now:
`classify_frame` skips a DWARFLAB `stacked*` file or cube; `process_directory` takes a
calibration folder (`frame_discovery.is_calibration_dir`) or a light-less subfolder
with calibration frames as a library for every target (`args._auto_cal_dirs`, in the
fingerprint), leaves a folder with nothing to stack out, and runs a lone remaining
session as a single folder; `_merge_dwarf_calibration_name` backfills `EXPTIME`, `GAIN`,
`CCD-TEMP`, `NCOMBINE` from the names; `CCD-TEMP` is backfilled from `DET-TEMP`.
Result: bias pedestal 199.5, dark from the temperature model (14 darks, 30-32 C, at
31 C), flat from 2; sky sigma 1.58 -> 1.31, colour scales R x1.04 B x1.54 -> R x0.89
B x1.10 (the flat now carries the channel response). The merged core of NGC 884 in
the preview is there with and without calibration (not investigated).

**Flats of two filters.** `flat_..._ir_1` and `..._ir_2` differ in colour (B/R 0.91 and
1.31, G/R 1.63 and 1.78 above the pedestal). The position is kept as `DWARFIR`, and
`FILTER` is set from `frame_discovery._DWARF_IR_FILTER` (1 Astro, 2 Duo-Band, as
DWARFLAB's help page for the DWARF mini names them, https://help.dwarflab.com/en/docs/help-doc,
consistent with the colours: ir_2 is the narrowband one; 0 = VIS is an assumption, not documented there).
The value is the name the lights write: `Astro` and `HO` (firmware 1.1.5.19). Until 2026-12-21
ir_2 was named `Duo-Band`, which no light matched, so a Duo-Band session got no flat, and `HO`
was not a nebula filter (`is_nebula_filter`), so those lights were white-balanced as broadband. Flats of several filters none of which matches
the lights are never averaged (`select_matching_flats` uses none and says so). On
NGC 869 the Astro flat alone: sky sigma 1.31 -> 1.27, Gaia stars 105 -> 128, B-R
scatter 0.060 -> 0.056.

**Library masters and the rest of the second review.** `NCOMBINE` from the names now
weights the masters (`make_master`: weighted mean when the counts differ; the dark
temperature model: weighted least squares) and sets the master blur from the frames
they stand for (`cli._effective_count`; Origin calibration headers carry no NCOMBINE,
checked on 944 files: unchanged). `select_matching_bias` keeps the lights' frame size,
binning and one camera setting. Calibration lists are deduplicated by real path
(`unique_frames`). A folder with lights of its own is never a library. The session
scan is shared with the desktop folder summary (`scan_session_tree`), cancellable and
reported per subfolder. 1920x1080 is an `unverified_shapes` entry of the profile: its
GAIN 0 gain is used only when the run's own check agrees. Checkpoints written before
`_auto_cal_dirs` joined the fingerprint still match (`checkpoint._ADDED_KEYS`).

**Third review.** Darks are cut to the lights' camera setting before the temperature
model sees them (`select_by_setting`; the model groups by exposure only, and
`select_matching_darks` runs only without it). Settings compare as numbers, and a
frame with none recorded is kept. `make_master` weights by NCOMBINE only when every
file is a master (a raw frame among them keeps the median's rejection). In a type
folder a neutral-named master with NCOMBINE is that type (`discover_frames(masters_ok=)`),
and `darks/`/`flats/` beside lights in the root are calibration. Only the scope's own
cube (`ORIGIN = 'DWARFLAB'`) or a `stacked*` file is skipped. A profiled model at another
unbinned frame size is a crop (`crop_mode`): the noise model takes the profile's
pedestal, not its gain. The Bortle estimate ignores a DWARF GAIN (not on its ISO
scale). Discovery runs once per folder per run (`cli._discover`, `_DISCOVERY_CACHE`;
the calibration library once per run), and once per folder in the desktop scan, which
looks up info.json and the target in a lone session's own folder.

**Fourth review.** A library found beside the sessions fills only the calibration types
a session has none of (`cli._add_calibration`; `--cal-dir` still supplements). Darks
keep one setting even when the lights' is not in the library (the commonest). Masters
are weighted when every file has NCOMBINE >= 1 (a DWARF `_stack_1` is a one-frame
master; raw frames have none). Left open: a `flats/` folder of unnamed files beside
session folders is still taken as a session, a root with only calibration files is
still a single folder, an unmapped `ir_N` flat outscores a known mismatched one, the
desktop summary does not count libraries beside root lights, and the library log lines
print for the first target only.

**GAIN 60 first try (NGC 869, not shipped).** Two-point gain on consecutive lights with the read + dark
floor from same-stack-count dark pairs (~30 ADU^2 per frame, 29-39 between pairs):
1.24 / 1.25 / 1.29 e-/ADU (without the floor 0.60-0.78, channels apart). Agrees with
the dataset's GAIN 60 values (README table 1.16-1.23; its PTC json 1.147-1.187) and with 0.3 dB per GAIN step from
GAIN 0 (9.6 / 10^0.9 = 1.21). The sky is only 36-64 ADU above the pedestal, so the
floor dominates the error (+-15%), and a run could not check it (`min_signal_adu`
150): needs a brighter GAIN 60 sky. Photometry no longer reads a DWARFLAB `GAIN` as
e-/ADU (`camera_profile.setting_is_not_gain`).

**GAIN 60 shipped (dawn series).** `tepliyk/dwarf-mini-aavso` release v2026.10.26,
`DWARFmini_dawn_2026-10-07_gain60_raw`: 101 of its 109 Astro-mode lights (the 8 `failed_*` frames, ordinary raws, were left out) (1920x1080, 5 and 10 s,
firmware 1.1.4.7, 22 C) on five bright-star fields at dawn, sky 20-1550 ADU above the
pedestal. Whole-frame signal bins are useless here (stars, drift and a brightening sky:
residual rms in the hundreds), so per consecutive pair: star mask (5 sigma about a
24 px block-median background in either frame, dilated 4 px), the difference's
block-median background removed, clipped variance / 2 against the sky median. A
slope over all 96 pairs gives 1.07-1.17 (the faint pairs, 20-60 ADU above the
pedestal, pull it down); on the two bright pointings (Pollux, Procyon; floor < 2% of
the variance) the two-point gain with the dataset's read floor is R 1.13, G 1.15,
B 1.15. The dataset's own photon transfer: 1.147 / 1.18 / 1.187, read noise
2.5 / 2.5 / 3.06 ADU. NGC 869 gave 1.24-1.29 +- 15%, and 0.3 dB per step from GAIN 0
predicts 1.21. Shipped **1.15 e-/ADU at GAIN 60**, floor 6.5 / 6.3 / 9.4 ADU^2 (the
dataset's read noise), pedestal 200. It was measured in Astro mode itself, so the entry
lists `measured_shapes: [[1080, 1920]]` and `resolve_camera` uses it without the run's
check (GAIN 0 still needs one in that mode). `verify_gain` on the dawn folders: 1.145 on
HD 39801, but 0.73 on Procyon (a 0.4 mag star and a brightening sky in unmasked bins),
so the profile is refused there -- cautious, and not a night-sky case; not changed.

**The scope's own calibration layout.** DWARFLAB's help documents put the library in
`CALI_FRAME/{Bias,Dark,Flat}/{cam_0,cam_1}` (tele, wide) and the user's single darks in
`DWARF_DARK`. A type folder with `cam_0` is read with `cam_0` only (`frame_discovery.
_camera_subfolders`; only the tele camera is profiled), a type folder holding only the
camera folders counts as a library, and `DWARF_DARK` is a dark type folder.

**Seen on real data (2026-12-21).** The maintainer's own DWARF mini (firmware 1.1.5.19,
GAIN 60, 15 s): M 31 (62 lights, Astro), M 42 (100, HO), M 45 (18, Astro), NGC 2237 (15, HO),
2026-12-19/21, beside the scope's `CALI_FRAME`. The real folders are lower case
(`CALI_FRAME/{bias,dark,flat}/{cam_0,cam_1}`); `dark/` has `cam_0` only, the darks at five
temperatures (19, 20, 24, 25, 28 C; 2-16 frames each); `flat/cam_0` holds `ir_1` and `ir_2`,
`flat/cam_1` one wide-camera flat (`flat_gain_200_bin_1.fits`). Lights write `FILTER` (`Astro`,
`HO`) and `DET-TEMP`; the M 42 folder also has 3 `failed_*` lights. A run on the root holding
`CALI_FRAME`, M 31 and NGC 2237: the library is found and used for both targets, `cam_1` left
out, the sessions split by filter, the dark built by the temperature model (5 temperatures,
degree 2) at the session's temperature, the Astro flat for M 31 and the `ir_2` flat
for NGC 2237 (before the `HO` fix: none), whose lights now skip grayworld white balance. M 31:
61/62 frames, hot-pixel map 7429 pixels from the dark (the GAIN 0 twilight series showed none).
NGC 2237 lost all 15 frames, on main too: `quality_gate`'s hard limit `dynamic_range < 20`
(17.7-17.8; SNR 1.7, 56-67 stars, FWHM ~7 px, scores 55-58 and all alike). Not changed here;
the same limit may be why OriginStack kept 30 and 19 of the M 42 session's 100 lights (the scope's
own stack: 97).
Opening a session folder alone does not see a library beside it: choose the folder that holds
both (the user's first M 31 run had no calibration for that reason).

## 8. ZWO Seestar S50 (2026-12-16)

**Identification.** A Seestar writes no `CAMERA`: `CREATOR = 'ZWO Seestar S50'` (and
`INSTRUME = 'Seestar S50'`; the S50 Pro writes only `CREATOR` and `TELESCOP`), the unit in
`TELESCOP` ('S50_cf12e54d'), the firmware in `PROGRAM` ('4.70'), and `GAIN` (80; 200 on the
S50 Pro) is the scope's setting. Before this, every Seestar was an unknown camera, and
photometry took `GAIN = 80` as 80 e-/ADU (~1000x the real value) when no noise model ran
(`setting_is_not_gain`). The Pro's wide camera (`WIDECAM = 1`) is its own model.

**Data.** The volunteer sessions under `D:/astro/S50` (not redistributable): two S50 units,
`cf12e54d` (M 101, M 13 x2 nights, M 27 on 4.70; M 63 on 4.43) and `0ec34802` (m17 x2 nights,
Omega OIII on 7.75; IC 1396 on 8.46), plus two S50 Pro units (GAIN 200, 3840x2160). No darks or
bias anywhere. m17's first night runs into dawn: sky 560 -> 54000 ADU over frames 0-300.

**Method.** Per consecutive pair, per CFA plane: 32 px block-median background removed from the
difference, stars and structure masked (> 5 sigma above the local smooth level), signal bins of the
pair mean against clipped var / 2. The Seestar's field drifts between subs, so static structure does
not always cancel: a pair is used only when its masked difference's same-site correlation is
< 0.05 (M 31, IC 1396, m17 night 2 read 0.3-0.5 in whole frames before the mask). The subs carry no
vignetting (corner/centre 0.98-1.02 through the dawn): the firmware flat-fields them, so a pedestal
cannot come from vignetting.

**Result (GAIN 80).** Dawn, 94 of 108 pairs, 500-20000 ADU (the curve bends above ~20000):

| | gain (e-/ADU) | C = floor - pedestal / g |
|---|---|---|
| R | 0.0497 | -7720 |
| G | **0.0813 +- 0.0001** (bootstrap over pairs) | -5113 |
| B | 0.0508 | -7587 |

A sensor has one gain: **firmware 7.75 multiplies R by 1.635 and B by 1.600** before writing the
"raw" FITS. With one pedestal for all channels and the read noise scaled with them, R+G give pedestal
465.6 +- 1.1 ADU and G read variance 616 ADU^2 (24.8 ADU, 2.0 e-); B alone gives 465.5. That model
predicts the night pairs' R/B variance at 1.87-1.97x G's (measured 1.78-2.05 on m17 night 2 and
IC 1396). On 4.43/4.70 the three channels share G's gain (R/B 0.92-1.14 of G's model). **Confound:**
each unit ran one firmware generation only, so the R/B scale may belong to the unit, not the
firmware; the profile keys it by firmware (`channel_scale`), unknown between 4.70 and 7.75.

Shipped `SeestarS50.json`: GAIN 80, **0.0813 e-/ADU for G** (`gain_channel`), pedestal 466, floor
616 ADU^2 per unscaled channel (times the scale squared), `min_signal_adu` 60 (night skies are
80-1000 ADU above the pedestal). `verify_gain` checks G alone; with the firmware's scale known
`resolve_camera` sets `gain_rgb` and the noise model uses a raw gain per channel (one gain would
put R/B shot noise 1.6x off on 7.75+).

**Check on every night** (`resolve_camera(verify=True)`, middle pair): G 0.0757 (IC 1396),
0.0840 (M 101), 0.0838 / 0.0746 (M 13), 0.0765 (M 27), 0.0704 (M 63, -13%: closest to the 15%
limit), 0.0811 / 0.0850 (m17): all accepted. Omega OIII (sky 20-70 ADU above the pedestal)
cannot be measured and uses the profile unchecked. R/B on 7.75+ measured 0.044-0.051 against
0.0497 / 0.0508.

**Noise model on 12-bit skies.** `noise_model.processing_scale` read only pixels >= 500 raw ADU
over the pedestal (the Origin's sky is thousands); an S50 night sky is 100-300, so no pixel
passed and photometry silently fell back to one gain. It now takes the profile's
`min_signal_adu` (`pipeline._noise_model_min_signal`; DWARF mini 150, S50 60, Origin 500 as
before). The ratio it reads is processed / (raw - pedestal) of the same pixel, so a low
threshold costs no precision. End to end on m17 night 2 (160 subs, firmware 7.75,
`--photometry --plate-solve`): gain check G 0.0849, noise model per channel, 415 Gaia matches,
ZP +-0.003-0.013 mag. Without `--plate-solve` photometry skips non-Origin sessions even
though `_settle_stack_wcs` solved the first sub (roadmap).

**Colour slopes — not shipped.** On IRCUT stacks (the S50's 'LP' filter is dual-band, so its
sessions cannot give a broadband slope): M 101 (102 stars) B-R 0.517 +- 0.030, G-R 0.223 +-
0.016; M 63 (38 stars) B-R 0.766 +- 0.073, G-R 0.328 +- 0.051 (bootstrap over stars); M 13 has
no WCS. Two nights 3 sigma apart cannot carry the prior (the Origin's needed 31 nights and a
held-out test). `colour_slopes` honours a profile's `colour.filters` list, ready for more IRCUT
sessions.

**S50 Pro — not shipped.** No twilight series; its night skies sit 70-300 ADU above
`BIAS = 2064`, too narrow a range for photon transfer. Named, no gain.
