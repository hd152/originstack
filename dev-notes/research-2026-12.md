# Research round, 2026-12-03

Four candidates from a literature pass on what is new in image quality for one-shot-colour
smart-telescope stacks. One was measured and dropped (sensor-curve / reddening-aware colour
calibration), one is blocked on data (reference-survey gradient correction), two need training
work that was not started (SURE fine-tuning, diffusion-prior deconvolution). No pipeline code
changed. Tools kept: [tools/eval_colour_reddening.py](../tools/eval_colour_reddening.py),
[tools/synth_sensor_colours.py](../tools/synth_sensor_colours.py).

## 1. Spectrophotometric colour calibration with real sensor curves -- dropped

**Idea.** Siril's SPCC predicts each star's flux per channel from its spectrum and the sensor's
measured R/G/B curves, instead of fitting a colour relation. The hope was that it would fix the
reddened fields: the shipped `solar` fit reads the instrumental colour at observed BP-RP 0.82,
and on a dusty field the stars there are hotter stars reddened by dust.

**Data.** The [Siril SPCC database](https://gitlab.com/free-astro/siril-spcc-database) is
GPLv3 (same as OriginStack). It has `osc_sensors/Sony_IMX178.json` (Lucid Phoenix data,
320-720 nm, quality marker 3), Seestar S30/S50/S50 Pro curves, and 130+ stellar template
spectra in `wb_refs/`. Gaia DR3 BP/RP passbands from the SVO filter service.

**Synthetic photometry** (`tools/synth_sensor_colours.py`): templates through the passbands
and the IMX178 curves, photon counting, Vega scale from the A0V template.

- The G2V template comes out at BP-RP 0.811 (Sun 0.82): the passbands and spectra are right.
- Dwarf-sequence slopes: B-R 0.723, G-R 0.290 per mag of BP-RP. The Origin178 profile measured
  0.828 and 0.40 on 23 stacks. The curve is ~13% shallow in B-R. A near-infrared leak does not
  explain it (a 10% NIR tail on all channels takes the slope to 0.41, the wrong way); the cause
  is unknown (optics, the curve's source camera, or the Origin's unit).
- Reddening slopes (CCM89, R_V 3.1): B-R 0.67 (A0V) to 0.76 (G2V), against 0.72 for
  temperature. **On this sensor dust moves a star almost along the temperature sequence.**
- Simulated fields of reddened templates (150 stars, 0.05 mag noise) predicted a solar-fit
  error of up to -0.075 mag B-R at A_V 2. The real data below did not show it: the simulation's
  template mix overstates it.

**Real stacks** (`tools/eval_colour_reddening.py`): COLCAL divided out, stars matched and
measured as the solar fit does, GSP-Phot `ebpminrp_gspphot` fetched per source_id. Instrumental
B-R of a solar star by four estimators: shipped fit on all stars, the same fit on only the stars
with GSP-Phot values, the fit on E(BP-RP) < 0.10 stars, and a robust plane
ci = a + b (BP-RP - E) + c E read at (0.82, E = 0).

| Stack | Stars | With E | Median E(BP-RP) | Shipped | Same stars | Low-E | Plane | Slopes T / E |
|---|---|---|---|---|---|---|---|---|
| Pinwheel 2026-02-07 | 144 | 127 | 0.057 | 0.272 | -- | 0.281 | 0.279 | 0.91 / 0.85 |
| Pinwheel (combined) | 132 | 118 | 0.055 | 0.283 | 0.276 | 0.273 | 0.243 | 0.96 / 0.83 |
| Andromeda 2026-01-13 | 209 | 178 | 0.052 | 0.380 | -- | 0.387 | 0.391 | 0.85 / 0.65 |
| California 2026-11-02 | 198 | 157 | 0.507 | 0.183 | 0.200 | -- | 0.180 | 0.66 / 0.65 |
| Eastern Veil 2025-11-24 | 236 | 81 | 0.151 | 0.312 | 0.285 | 0.360 | 0.355 | 0.84 / 0.86 |
| Omega 2026-08-02 | 125 | 15 | 0.400 | 0.153 | | | | |
| Lagoon 2026-08-31 | 103 | 17 | 0.349 | 0.250 | | | | |
| Crab 2026-03-12 | 56 | 17 | 0.450 | 0.284 | | | | |
| Orion 2026-02-04 | 24 | 4 | 0.735 | 0.229 | | | | |
| Pleiades 2026-11-02 | 27 | 24 | 0.299 | 0.194 | | | | |

- Where the plane can be fitted, the measured reddening and temperature slopes agree
  (California 0.65 / 0.66, Veil 0.86 / 0.84), as the curves predicted. With b = c the plane
  is the shipped line, so it cannot remove a bias the line does not have.
- The estimators still differ by 0.03-0.07 mag, and they differ as much on dust-free Pinwheel
  (plane 0.243 vs shipped 0.283) as on the Veil: estimator noise at 80-240 stars, not dust.
- GSP-Phot is missing for most stars exactly on the dusty Galactic-plane fields (Omega 15 of
  125, Lagoon 17 of 103, Crab 17 of 56, Orion 4 of 24), so a reddening-aware fit could not run
  where it was meant to help.

**Decision.** Not shipped. The Crab's residual (-0.113 displayed G2V) is not reddening along a
different vector; [phase4-quality](phase4-quality.md) already found a blue halo in the wings.
A curve-based prediction would also carry the curve's 13% slope error (~0.02-0.05 mag over a
field's colour range). Revisit only for a sensor whose reddening and temperature slopes differ
clearly (run `tools/synth_sensor_colours.py --sensor ...`; the Seestar curves extend to 1000 nm
and need the instrument's own filter curve folded in first).

## 2. Gradient correction against an all-sky reference (MARS-style) -- blocked on data

**Idea.** PixInsight's MultiscaleGradientCorrection models the gradient as the large-scale
difference between the image and a gradient-free survey (its MARS database). It would extend
`dbe_halpha_reference` from H-alpha to every target and fix the open roadmap item (the sky
floor and the stretch's black point remove nebulosity DBE kept).

**Probe.** A reference must hold an image's large-scale light linearly. Candidates reachable
from here: Pan-STARRS is sky-subtracted on arcminute scales ([nn-deconv-runbook](nn-deconv-runbook.md));
Mellinger's all-sky mosaic is served as JPEG only (non-linear); MARS DR2 ships inside PixInsight
and no terms for third-party use were found. DSS2 Red has FITS tiles: resampled by hips2fits
onto three stacks, 64 px blocks, stack R = quadratic surface + gain x survey:

| Stack | Residual after quadratic | With DSS2 term | Explained | Correlation |
|---|---|---|---|---|
| Lagoon 2026-08-31 | 856 ADU | 603 ADU | 50% | 0.39 |
| Andromeda 2026-01-13 | 1789 ADU | 1421 ADU | 37% | 0.44 |
| California 2026-11-02 | -- | -- | -- | hips2fits returned zeros |

Half the large-scale structure or less: photographic plates saturate (M31's core) and their
backgrounds were flattened per plate. Not usable as a gradient reference. **Needs:** a linear,
background-preserving broadband all-sky survey with a licence that allows redistribution or
on-demand use. Until then the H-alpha reference stays the only one.

## 3. SURE-based denoiser training (AstroSURE, arXiv 2604.16793) -- dropped (2026-12-05)

Stein's unbiased risk estimate trains a denoiser from noisy data and the noise parameters,
without pairs; it would allow per-session fine-tuning of the nn denoiser. Plain SURE assumes
white noise; these stacks are correlated (aperture factor R ~3 in G, ~5 in R/B,
`noise_model.py`), so it needs the generalised (covariance) form, and the paper reports
brittleness to a mis-set noise level. **Needs:** torch training runs ([nn-deconv-runbook](nn-deconv-runbook.md)
setup), a correlated-noise SURE loss, and a per-session time budget (CPU-only users).

**Ceiling measured 2026-12-05, before building it.** SURE is an unbiased stand-in for training on
the session's own data, so its upper bound is fine-tuning on the session's real Noise2Noise pairs:
the shipped denoiser, 2000 steps at lr 1e-4 on quarters q0 <-> q1 only (600 patches, `--inject`),
applied to (q0+q1)/2 and scored against the independent (q2+q3)/2 (`eval_nn_denoise.score`) on the
five benchmark sessions. Tuned / shipped: all pixels median 0.964 (0.890-0.997), sky 0.970, bright
signal 0.946 (Orion 0.809). The shipped denoiser leaves 3-9% of the input noise variance; the
oracle takes ~3-5% of that away (a ~2% change in the residual error, not visible), and SURE would get
less, at minutes per run on a GPU and about an hour on a CPU. Not worth building.

## 4. Diffusion-posterior deconvolution (arXiv 2411.19158) -- dropped (2026-12-05)

Diffusion posterior sampling gave Hubble-like resolution on HSC data with a measure of which
features come from the prior. Far too slow to ship on a CPU; useful as an evaluation reference
next to the invented-peaks count. **Needs:** a diffusion prior trained on survey images at
Origin sampling (the Pan-STARRS crops of the v4 bank are a start) and GPU time.

**Dropped 2026-12-05:** its only role would be an evaluation reference where survey truth is
missing, and the learned steps are already scored against Pan-STARRS / SDSS / Legacy truth
directly. 304 of the 306 solved sessions on the archive drive (99%) are north of Pan-STARRS' Dec -30
limit; the southernmost is -37.2 deg.

## 4b. Learned multi-frame merging (Deep Burst SR) -- dropped (2026-12-05)

Burst networks recover detail that aliases in each raw frame. Per channel a Bayer frame samples
R and B every 2 px (Nyquist 0.25 cycles/px). For a Gaussian PSF the share of a channel's signal
power above that limit is 16.8% at FWHM 2.0 px, 6.2% at 2.5, 1.8% at 3.0, 0.4% at 3.5 and ~0 from
4.5 px; Origin frames measured 2.6-6.5 px FWHM this week (seeing pairs of the benchmark sessions).
So there is almost nothing to recover, as the classical burst merge (Wronski et al. 2019) and
`--cfa-drizzle` already showed by losing to RCD + proper coadd.

# Second pass, 2026-12-03

Three more candidates, each with a cheap test of whether it can pay before anything is built.
None changed the pipeline; one leaves a small candidate (an OIII-aware luminance).

## 5. Flickering pixels (random telegraph noise) -- dropped

CMOS pixels that jump between levels frame to frame are not in Origin's averaged library darks,
and jumps of 2-4 sigma pass the coadd's 5-sigma outlier cleaning. `tools/eval_pixel_flicker.py`:
raw lights, central 768 px crop, sensor coordinates; each pixel's residual against a 9-frame
running temporal median (removes sky, transparency and drifting objects), robust temporal sigma
divided by its same-colour neighbours' median (ratio 1 = ordinary pixel), 120 frames:

| Session | ISO, exposure, sensor | Frame sigma | Ratio > 1.5 | > 2 | Extra variance, pixels > 1.5 (MAD / 4-sigma-clipped) |
|---|---|---|---|---|---|
| Stephan's Quintet 2025-10-11 | 200, 10 s, 25.5 C | 370 ADU | 0.11% | 0.008% | 0.20% / 0.09% |
| Needle Galaxy 2026-03-19 | 500, 20 s, 30.9 C | 1325 ADU | 0.15% | 0.014% | 0.28% / 0.16% |
| Whirlpool 2026-09-15 | 500, 15 s, 26.6 C | 1214 ADU | 0.12% | 0.005% | 0.21% / 0.10% |
| Pleiades 2025-12-27 | 200, 20 s, 19.1 C | 569 ADU | 0.16% | 0.009% | 0.29% / 0.11% |

At most 0.3% of a frame's variance, an upper bound on what per-pixel weights could take out of
the stack: sky noise (370-1325 ADU per frame) swamps the telegraph pixels. 36-61% of the hot
pixels also flicker; the dark already handles their level.

## 6. Transparency that varies across the frame -- dropped

Proper coadd gives each frame one transparency. `tools/eval_local_transparency.py`: raw lights
as 2 x 2 superpixels, the reference frame's brightest stars tracked frame to frame (similarity
transform), aperture fluxes over each star's session median, a robust plane per frame; the
per-tile SNR of tile weights (T_tile^2) against frame weights (T^2), and the same with the stars
shuffled within each frame (the noise floor of the fit):

| Session | Frames, stars | Frame T 5-95% | Across-field spread median / max (null) | Per-tile SNR gain best tile (null) |
|---|---|---|---|---|
| Stephan's Quintet 2025-10-11 | 120, 369 | 0.978-1.022 | 0.4% / 1.1% (0.4% / 1.3%) | 0.00% (0.00%) |
| Sunflower 2026-03-12 | 158, 66 | 0.944-1.041 | 1.0% / 3.8% (0.9% / 3.8%) | 0.02% (0.02%) |
| Messier 101 2026-02-14 | 173, 72 | 0.982-1.020 | 0.6% / 1.9% (0.6% / 1.9%) | 0.01% (0.01%) |
| Pleiades 2025-11-10 | 200, 351 | 0.930-1.046 | 1.1% / 7.2% (0.8% / 6.7%) | 0.03% (0.02%) |
| Horsehead 2025-11-07 | 200, 58 | 0.863-1.091 | 1.3% / 4.4% (1.1% / 4.3%) | 0.04% (0.02%) |
| Trifid 2025-10-11 | 200, 382 | 0.953-1.059 | 0.9% / 2.1% (0.4% / 2.0%) | 0.01% (0.00%) |

(Whirlpool 2026-09-15: tracking lost.) The measured gradients are the null's: no session had a
cloud edge across the field, and a tile weight cannot gain where there is none. Frames whose
stars could not be tracked (a thick cloud) were left out here; the quality gate and the
per-frame transparency already reject or down-weight those.

## 7. The Origin 'Nebula' filter passes OIII, not H-alpha -- dual-band unmixing does not apply

Eleven sessions on disk have FITS FILTER = 'Nebula' (Eagle x3, Lagoon, Flaming Star, Andromeda,
Ring, C/2025 R2). The plan was to unmix H-alpha and OIII with the sensor curve's ratios at the two
lines (IMX178: H-alpha G/R 0.185, B/R 0.07; OIII R/G 0.035, B/G 0.56). Lagoon 2026-08-25 (71 x 25 s)
stacked with `--white-balance none --no-color-calibrate --offline`, the flat's colour undone
(OriginStack divides by the flat over its global median: R 0.660, G 1.054, B 0.960),
`tools/eval_nebula_filter.py`:

- bright nebula (top 10% of the large-scale G, stars masked): R/G 0.038, B/G 0.541; the same in
  the brightest-R regions (R/G 0.041). That is the OIII line (curve 0.035 / 0.56); there is no
  H-alpha in R even on the Lagoon. Sky R/G 0.031-0.033 on Lagoon, Eagle and Flaming Star raw frames.
- stars R/G 0.085, B/G 0.69: a little continuum outside the line.

So the filter (on this unit; sample session 12 is labelled OIII too) is OIII-only. Nothing to unmix.

**What follows instead: an OIII-aware luminance.** R carries ~4% of the signal and all of its own
noise, and the luminance Phase 4 uses (0.299 / 0.587 / 0.114) gives it 30%. Signal-to-noise of
weightings against that luminance, on the same stack:

| Scale | G only | (G + B) / 2 | G + 0.3 B |
|---|---|---|---|
| 1 px | +25% | +12% | +21% |
| 4 px | +3% | +6% | +8% |
| 8 px | 0% | +2% | +5% |

Adding B helps less than its photon count suggests: after the debayer its noise is partly G's.
At the scales a nebula is seen at, the gain is 5-8%; at pixel scale 21%. **Candidate (small):**
for FILTER = 'Nebula' with a sky R/G under ~0.06, use G + 0.3 B as the luminance (denoiser
guidance, stretch, star detection) and render the picture as OIII teal or mono. One session
measured; check on Eagle and Ring before building.

**Checked 2026-12-10** (same tool, `--white-balance none --no-color-calibrate --offline`):

| Session | Bright nebula R/G, B/G | G + 0.3 B at 1 / 4 / 8 px |
|---|---|---|
| Lagoon 2026-08-25, 71 frames (above) | 0.038, 0.541 | +21% / +8% / +5% |
| Eagle 2026-08-25_21-02-36, 37 frames | 0.032, 0.517 | +16% / +8% / +4% |
| Ring 2025-09-15_20-42-56, 10 frames | 0.138, 1.109 | +8% / +1% / -1% |

Eagle repeats Lagoon. Ring does not: R/G 0.138 is four times the OIII line's, the flat's colour
differs (R 0.917, B 1.239 against 0.660 / 0.960 on both 2026 sessions), so the 2025 'Nebula'
filter (or its flat) is not the OIII-only one; a sky R/G < 0.06 gate would leave it alone. The
gain where it applies is 4-8% at nebula scales (8-17% less integration time for the same SNR).
**Not built:** the weights are spread over ~20 modules (`luminance()`, the denoisers' own YCbCr
at 0.299/0.587/0.114, the native luminance kernel, Phase 1 star detection in worker processes),
so it is an M-sized change for a modest gain on the OIII sessions only.

## 8. Survey-anchored restoration (the field's own Pan-STARRS image as a prior) -- promising, not built

**Idea.** v4 learned from Pan-STARRS generically. Here the PS1 image of the *same field* is the
prior at run time: result = prior + whatever the stack says that the prior does not, so detail
comes from a survey ~8x deeper and ~6x sharper wherever the two agree, and the stack wins where
they differ (transients, variables, comets, a star the survey lacks). `tools/eval_survey_prior.py`;
crops from `tools/fetch_ps1_truth.py` (600 px, 3 per stack). Scoring needs a truth that is not the
prior: **SDSS DR9** (CDS hips2fits; Legacy DR10's g/r/i are DECam-only and NaN at these fields),
both surveys mapped to Origin colour and the v4 target (2 px FWHM) by `gen_survey_pairs.make_target`.
Fine-scale error in the stack's noise units, as `eval_ps1_truth.py`.

**Sunflower 2026-03-12 (held out of v4's training), medians of 3 crops:**

| Method | Error | Star width / truth | Invented peaks / Mpx | Sky noise / input | Injected point source recovered (5 / 8 / 15 sigma) | Star erased from prior recovered |
|---|---|---|---|---|---|---|
| Stack (input) | 3.14 | 2.04 | 829 | 1.00 | 0.99 / 0.99 / 0.99 | 1.21 |
| v4 | 2.41 | 1.42 | 575 | 0.15 | 0.89 / 0.84 / 0.77 | 1.00 |
| PS1 prior alone | **1.04** | **1.01** | **280** | 0.07 | 0 / 0 / 0 | 0 |
| Anchored v2 (prior + gated residual) | 4.19 | 1.29 | 1429 | 0.07 | 0.90 / 0.93 / 0.96 | 1.20 |

- The prior is the closest to an independent truth by a wide margin: 2.3x lower error than v4,
  stars at the truth's width. Away from the brightest 0.5% of pixels, prior vs stack error on six
  crops (Sunflower x3, M33 x3): 0.74 vs 2.53, 3.50 vs 1.70, 0.10 vs 1.03, 0.71 vs 1.60, 0.36 vs
  1.40, 1.44 vs 2.65 -- 2-10x better in five of six.
- The exception (Sunflower c1) and most of the remaining error sit in a few 75 px blocks around
  bright stars (block RMS 4-19 against ~0.1 elsewhere), where SDSS saturates (r ~ 14, brighter than
  PS1's limit): there the *truth* is unreliable, and so is any score.
- Honesty is reachable: a change gate (residual of stack - forward(prior), difference of Gaussians
  at the PSF scale, > 5 robust sigma, grown 2 PSF widths) brings back 90-96% of point sources
  injected at 5-15 sigma and stars erased from the prior.
- **What failed:** the combination. v1 (Fourier Wiener on the whole residual) amplified the
  stack's correlated noise 3.4x. v2 gated the residual and v3 fitted a 15 x 15 prior -> stack
  kernel per channel; both pasted the stack's own version of bright stars and galaxy cores back in
  (gate 1-10% of the crop; the threshold from 5 to 20 sigma hardly changes the error). The
  survey -> Origin forward model (saturation, PSF wings, colour of a galaxy core) is not good
  enough at bright objects, and that is where the error is.

**Verdict.** The prior's quality is real and large, and compact changes can be kept honestly. The
missing piece is a forward model / fusion that is right at bright objects and that also catches
the survey's own artifacts. That is a learned fusion (inputs: stack + survey prior; target: a third
survey, bright stars masked in both), weeks of work with GPU training, plus a product decision:
the picture is then largely survey photons, which must be opt-in and disclosed. PS1 covers
dec > -30 only.

# Third pass, 2026-12-14

Three ideas, each given a measurement on real Origin sessions before anything was built. All
three were dropped; no pipeline code changed. The scripts (`haze_census.py`, `core_census.py`,
`trail_psf.py`, each with a synthetic self-test) are not in the repository.

## 9. Per-scale frame weights against haze -- dropped

**Idea.** The proper coadd gives each frame one weight. Thin cloud, moonrise or airglow add glow
at large spatial scales that differs from frame to frame; weights per spatial scale
(`--scale-weights`) would down-weight a hazy frame only where it is hazy.

**Test.** A census run inside the pipeline at the start of the proper coadd (calibrated,
registered frames and the normal stack): per frame and channel, the residual
`(frame - sky) / F - (stack - stack sky)` with stars masked, binned 4x4 and Fourier transformed;
power above the 8-16 px white-noise floor is glow. From it, the predicted SNR^2 gain of per-scale
over scalar weights per band. Stopping rule: build only if the gain reaches 1.1 at 32-128 px.
17 sessions, quality gate off, origin/main 6c7b6f9.

- Gain at 32-128 px: 1.000-1.019 everywhere but Orion 2025-12-11 (1.3-2.1x). That excess
  follows the size of the frame's transparency error in both directions (correlation 0.94):
  M42 leaking through a mismatched `F`, not haze.
- One-sided haze shows only at 128-512 px (1.17-1.26x on Andromeda 2025-09-30, Lagoon 09-23,
  Pleiades 11-10, Trifid 09-29, Omega 2026-08-02): the scale DBE and `--local-normalize` already
  handle.
- Lessons for a rerun: the glow percentage has a correlated-noise floor on debayered, warped data,
  so judge by the predicted gain; the census's transparency falls back to 1.0 on sparse galaxy
  fields (its star cut is p99.9-based); bright nebulae leak in through transparency error.

**Verdict.** Not built. Revisit only with a cirrus-heavy session.

## 10. PSF-aware core rule in the proper coadd's outlier cleaning -- dropped

**Idea.** The proper coadd cleans a pixel where
`|M - sky - F*ref| > 5*sqrt(s^2 + (0.15*F*ref)^2)`. In a frame sharper than the stack, a star's
real core exceeds the stack's and could be cleaned away, losing exactly the frames that carry
the most detail. A rule that knows each frame's PSF would keep those cores.

**Test.** A core census inside the pipeline (gate on, origin/main 6c7b6f9) measuring, per frame,
its sharpness against the stack and the share of star-core pixels the rule replaces, then an
A/B of the stack with `_SIGNAL_FRAC` 3.0 against 0.15. Sculptor 2025-10-20, Stephan's Quintet
2025-10-11, Pinwheel 2025-10-17, Pleiades 2025-11-10, Horsehead 2025-11-07.

- No frame was more than ~1.33x sharper than the stack: the stack sits near the sharp end of its
  frames. Those frames lost 0.1-1% of core pixels; the simulation's 1.3-1.5x frames lost 11%.
- The cores that are replaced are mostly in frames *blurrier* than the stack, which carry little
  high-frequency weight.
- A/B: coadd FWHM changed by <= 0.1% and noise by <= 0.13% in all four sessions with an A/B.
  Trifid, Flame and Iris were not run.

**Verdict.** Not built. The failure needs frames well beyond 1.3x sharper than their stack,
which these nights do not produce.

## 11. Satellite trails as a PSF probe -- dropped

**Idea.** A satellite trail is a line source: the profile across it is the PSF projected at the
trail's angle. A low-orbit satellite crosses a pixel in about a millisecond, so after tracking the
trail's centre the profile is the telescope's PSF without the slow image motion, and averaging
along hundreds of pixels should reach the PSF's far wings more deeply than the stars of a frame.
Trails at three or more angles give the PSF ellipse. Green pixels of the raw mosaic only, binned
at 0.25 px across the trail (the slanted-edge method).

**Test.** The synthetic self-test passed: tracked width within 1.8%, star width within 5.8%,
ellipse within 4% and 0 deg. It already showed two weaknesses: the untracked width came out low
(2.29 against ~2.66 px; the median over segments hides the wobble), and the bright trail reached
no deeper into the wings than the stars (error 6.5e-5 against 7.3e-5 at 20 px). On real data, a
scan of 1,550 of the 21,821 local lights (sessions in random order) stopped at 40 frames with a
line:

- 29 were not satellites. All 27 frames of Orion 2025-12-18 repeat the same horizontal and
  vertical lines at the same pixel positions, artifacts of M42's saturated core. Dumbbell
  2026-09-01 Light0034/0039 have every star trailed (a tracking failure; see the ellipticity-guard
  item in the [ROADMAP](ROADMAP.md)).
- About 11 real trails remained (Whirlpool 2026-07-01, Barnard's Galaxy 2025-10-24, Crab
  2026-03-12, Andromeda 2025-09-30, Pinwheel 2026-01-14, Flaming Star 2026-04-10): roughly one
  frame in 150.
- The star comparison never ran: its SNR >= 30 test integrates over the whole 30 px profile
  radius, where Origin stars reach a median SNR of ~1.3. In a 5 px aperture 13 of 229 isolated
  stars pass (Andromeda 2025-09-30 Light00002).
- The trail widths were not physical: 0.3-5.4 px tracked, untracked narrower than tracked on
  several trails. Wing levels carried errors of 1e-2-5e-2 of the peak, far worse than stars.
  Origin trails are faint; the premise of a bright line reaching deep wings does not hold here.

**Verdict.** Dropped. Fixing the star aperture and adding a trail-SNR floor would make the
numbers usable, but at one trail per ~150 frames, most of them faint, the trails cannot measure
the PSF better than the stars of the same frames.

# Fourth pass, 2026-12-15

Three questions about what the archive itself can say: does the field rotate (so the sky and the
sensor can be told apart), what the background gradient is made of, and whether finished stacks
can be shared and combined without loss. No pipeline code changed. The scripts
(`diversity_census.py`, `zenith_swing.py`, `extract_blocks.py`, `analyse_gradient.py`,
`measure_federation.py`, `cross_observer.py`, `noise_closure.py`) are not in the repository.

## 12. Field rotation as a lever: Origin firmware derotates -- no lever on 2026 data

**Idea.** On an alt-az mount the sky turns against the sensor during a session, so sensor-fixed
effects (flat residuals, PSF tilt) and sky-fixed ones separate, as in angular differential
imaging or an ubercal flat.

**Test.** A header census of 267 sessions (21,496 lights), with rotation checked on pixels by
star matching. Firmware 1.2.x and 1.3.5317 rotate with the parallactic angle (Sculptor
2025-10-20: 20.25 deg from stars, CROTA1 20.24, prediction 20.34; 64 of 65 decided sessions).
From 1.3.5330 on, 121 of 128 decided sessions are derotated: Sunflower 2026-03-12 turned
0.13 deg in 53 min where the geometry predicts 7.06. The CFA sites keep distinct levels, so the
raw is not rotated digitally; per-frame CROTA1 matches the pixels in both regimes. Instead the
zenith direction swings across the frame by the parallactic change (median 1.9 deg, p90 10, max
59 deg on California 2026-01-26). Pointing drift is 81 px median, 284 px at p90. This also
explains why `cli._predict_rotation_spread` "over-predicted by an order of magnitude": the model
is right for the old firmware.

**Verdict.** Rotation-diversity methods have nothing to work with on 2026 data; sensor-fixed
effects now land at the same sky position every night. Only drift and old-firmware sessions give
diversity.

## 13. What the background gradient is made of, and a temporal flat -- nothing to correct

**Idea.** With the sky fixed on the sensor and the zenith swinging, a light-pollution gradient
should turn with the horizon while a flat error stays put. Separately, regressing each block's
level on the frame's sky level over a session gives the flat as the slope (the static target goes
into the intercept): a flat measured from the lights.

**Test.** Whirlpool 2026-07-01 (209 x 15 s, zenith swing 23.5 deg), calibrated at superpixel
level, 32x32-superpixel block medians, galaxy masked. The in-frame gradient is ~1% of the sky
(R 28 / G 100 / B 63 ADU on 2762 / 6899 / 4202) and steady for 70 minutes; then city-lit haze
raised the sky from 7,800 to 10,000 ADU and the gradients grew up to ~15x in random directions.
Frame-to-frame gradient scatter is ~50x the photon floor, all of it haze. The steady part points
like a sensor-fixed pattern; whether it turns with the horizon could not be shown. The temporal
flat reached 0.45% (G) to 0.9% (R) per block. After a quadratic it held no structure above
noise (odd/even halves correlate 0.02-0.08), and galaxy leakage was -1.2% against +1.7-2.9% for
a median-based flat.

**Verdict.** The Origin's flat has no error at the 0.5% level, and the gradient that matters
under a Bortle 9 sky is haze, which changes faster than any per-session model. The temporal flat
works mechanically: it is the candidate for flat-less cameras (Seestar, DWARF). Validate it
first by recovering `flat.fits` from un-flattened Origin lights (not done).

## 14. Federated stacks: is merging finished stacks as good as pooling the frames? -- yes, with two gaps

**Idea.** The proper coadd's numerator and denominator are additive, so a stack plus its PSF and
noise is a sufficient statistic: observers could share finished stacks (another night, another
telescope) and lose nothing against stacking all their frames together. `--merge` already
proper-merges by default (`merge.proper_merge`).

**Measure.** Everything goes onto night A's grid with the merge module's own registration, warp,
flux match and sky surface. For each image, an empirical PSF (median of isolated stars below the
coadd's 100-sigma core rule) is the matched filter. Depth D = response at stars / robust std of
the filtered image over all source-free pixels: scale-free, so flux-match errors cancel, and no
faint-star sample (so no Eddington bias). Lossless means D^2(merge) = D^2(A) + D^2(B). A
noise-closure check guards the metric: for independent stacks var(K*(A-B)) = var(K*A) +
var(K*B) only if the measured "noise" is noise, not faint sky both share.

**Same camera, two nights** (`--offline --no-color-calibrate --no-auto --no-origin-compare`;
pooled = `--combine-sessions`):

| Pair (frames, FWHM) | closure diff/sum | proper merge / ideal | inverse-variance merge / ideal | pooled / ideal |
|---|---|---|---|---|
| Markarian's Chain 2026-03-07 + 04-27 (59, 4.8 px + 83, 3.3 px) | 0.995-1.03 | **0.998** (pooled x1.014) | 0.963 | 0.984 |
| Crab 2026-01-26 + 03-12 (52, 4.4 px + 127, 2.5 px) | 0.89-0.96 | **0.983** (pooled x1.010) | 0.931 | 0.973 |
| Trifid 2026-08-31 + 09-29 (23, 3.4 px + 18, 7.3 px, hazy) | -- | **0.984** | 0.835 | not valid |

The proper merge of two stacks is lossless within ~2% (0.2% on the clean, high-latitude field)
and matches or beats pooling the frames. The inverse-variance mean loses 4-16% of depth when the
nights' seeing differs (30% of the exposure-equivalent with the hazy Trifid night); stars came out
5% wider on Crab. The Trifid pair cannot be pooled at all: ISO 200 and ISO 500 lights
(`ISOSPEED`; the pipeline warns), so a merge is the only way to combine those nights.

**Two findings from the same data.**
- *Haze scales stars and nebulae differently.* On the hazy Trifid night, matching flux on bright
  (nebula) pixels left star fluxes at ~36% of the clear night's. Forward scattering moves starlight
  into wide halos while the surface brightness of extended emission is conserved, so one gain per
  channel cannot calibrate both. It costs little here (the night carries 0.7% of the information),
  but a federated merge needs a point-source transmission as well as an extended-source gain.
- *The noise is strongly correlated.* Matched-filter variance is 2.4-2.8x the white-noise
  prediction (kappa = sigma_pix^2 / (sigma_mf^2 sum K^2) = 0.30-0.43). Same camera, the kappas
  of two nights are close (Crab 0.354 / 0.369), so the per-pixel weights are nearly right; scaling
  each stack's weights by its kappa moved the merge from 0.997 to 1.000 (Markarian) and 0.983 to
  0.985 (Crab).

**Second observer, second instrument.** A 2020 ZWO ASI2600MC / 388 mm stack of M20 (15 x 180 s,
another site, 1.999"/px) merged into the five-night Origin Trifid stack (572 frames, 1.76 h,
1.476"/px). `--merge`'s registration does not model a scale change, so it was mapped by hand:
blind star match with the scale from the headers (found 1.3541, rotation 116.77 deg), then a
cubic polynomial on 4,175 stars (0.29 Origin px RMS) and spline resampling. Here the depth metric
failed its own check: closure diff/sum 0.33-0.61, so at the ZWO's depth half or more of the
empty-sky "noise" is real faint stars and nebula shared by both images. Splitting the variances,
the pure noise at star scale is ~41-43 (Origin) against ~1.5-3 (ZWO): the 45-minute dark-site
stack holds ~15-30x the point-source information of 1.76 h at Bortle 9, consistent with a sky
~40x brighter. Every merge came out at the ZWO's depth plus a few percent, which is what that
ratio predicts. Losslessness across instruments could not be confirmed on this field.

What the cross-instrument case does show: resampling to a finer grid makes the per-pixel sigma
lie. The ZWO stack's kappa was 0.066 against the Origin's 0.202, so the white-noise weights give it
~3x its due. Harmless here (it dominates), but for two contributions of equal depth a 3:1
misweight costs ~10% of D. Kappa measured on these images did not fix it: the shared faint sky
inflates the ZWO's matched-filter variance, and the kappa-weighted merge came out lower (1.321 vs
1.353 x D_Origin). A full per-frequency version (weights 1/S_j(k) from source-free 64 px
patches) failed for the same reason: below ~0.2 cycles/px the patches hold sky structure, and the
whitening amplified high frequencies (D 0.45 of pooled on Crab).

**Verdict.** Sharing finished stacks works: two nights of one telescope merge within 0.2-2% of
the ideal and at or above frame pooling, so a federation of stacks needs no raw frames. Missing
before it works across telescopes:
1. Each stack's noise from a signal-free realization (the odd/even halves of `--noise-validate`),
   not from its own pixels, to set kappa or S_j(k).
2. Scale-aware registration in `--merge` (a polynomial star map, as above).
3. A point-source transmission alongside the per-channel gain, for hazy contributions.
