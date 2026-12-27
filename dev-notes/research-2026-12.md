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

(Unblocked 2026-12-26: a survey with usable terms was found and built in, see #20.)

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

# 2026-12-16

## 12. Co-addition of undersampled images (LUTRA, arXiv 2607.18054) -- dropped

**Idea.** Schlanger & Zackay extend the proper coadd and ZOGY to undersampled frames: each frame
is modelled in Fourier space with its own PSF and sub-pixel shift, and the aliased frequencies
are unfolded instead of smeared. They report x1.25 detection SNR over drizzle on ZTF frames
(FWHM < 2 px), x1.43 for faint transients. Requirements: no rotation between frames, a
sub-pixel PSF per frame, and shifts known to ~0.1 px. The paper does not treat colour (CFA)
sensors. Reference code: github.com/Zackay-Lab/LUTRA.

**Test 1: how undersampled are single frames?** Bright isolated stars fitted directly on the raw
mosaic (no debayer, no calibration): a pixel-integrated circular Gaussian/Moffat with one centre
and width shared by all four CFA sites, and a free amplitude and background per site. Eight frames
per session, median per frame, then median per session (Gaussian FWHM):

| Camera | Sessions | FWHM per frame |
|---|---|---|
| Seestar S50 | M13, M101, M27, M63, m17, Omega OIII, IC1396, NGC7000 | 2.3-3.6 px (most 2.5-2.9) |
| Seestar S50 Pro | M31, NGC7000 heart (OIII) | 3.1 |
| DWARF mini | NGC869 2026-09-03 | 2.35 |
| Origin | Sculptor 2025-09-19, Crab 2026-03-12 | 2.6, 2.5 (Hercules 2026-05-10: 5.6) |

On the raw mosaic Origin frames are as near the 2 px limit as the S50 (the 2.6-6.5 px in 4b were
measured on debayered frames). Two results are unreliable. On Black Eye 2026-07-19 the Gaussian
read 1.0-1.4 px while the Moffat read 2.2 (probably hot pixels in a sparse, uncalibrated field).
Double Double 2026-07-24 had 2 usable lights.

**Test 2: what does undersampling cost the current stack?** A simulation: 16 frames, random
sub-pixel shifts, white noise, one Gaussian or Moffat (beta 3) PSF, each frame resampled onto
the reference grid and averaged, then the ideal matched filter for that stack (noise-free
template; exact variance for the linear warps, 200 noise realisations for RCD). The result is
divided by the optimal bound sqrt(sum over frames and pixels of psf^2 / sigma^2), which is what
LUTRA reaches for a point source with known PSF and shifts.

| FWHM (px) | Mono, Lanczos-3 | Bayer + RCD + `luminance()`, Lanczos-3 | same, bilinear |
|---|---|---|---|
| 1.5 | 0.99-1.00 | 0.82-0.84 | 0.82-0.86 |
| 2.0 | 1.00 | 0.87-0.89 | 0.90-0.92 |
| 2.6 | 1.00 | 0.90-0.91 | 0.94 |
| 5.0 | 1.00 | 0.95-0.96 | 0.95 |

(Ranges: Gaussian and Moffat.) On mono data, shift-and-add with a correct matched filter loses
nothing from 1.5 px up, so the paper's x1.25 at FWHM < 2 px is not aliasing alone. The paper's
drizzle baseline used a PSF measured on the drizzled image itself and says nothing of its
correlated noise; the gain is not split between those effects and aliasing. On Bayer data the
stack loses ~5% even at 5 px (demosaic plus luminance weights, not sampling). Undersampling adds
another ~6-8% at 2-2.6 px.

**Verdict.** Dropped. Mono/luminance: nothing to gain over the proper coadd. Colour: at most
~6-8% detection SNR on the sharpest S50, DWARF and Origin nights, and only through a CFA-aware
extension of LUTRA that does not exist. Not tested further: bilinear warping beat Lanczos-3 by
~3% in detection SNR on RCD output at 2-3 px. That is a resolution trade, not a free gain, and
real stacks were not checked. The scripts (`alias_census.py`, `snr_sim.py`) are not in the
repository.

## 13. Joint multi-frame restoration (ImageMM, Sukurdeep et al. 2025, AJ) -- shipped opt-in (2026-12-17)

**Idea.** Restore all frames together into one latent image, each frame with its own PSF,
instead of deconvolving the proper coadd with its single effective PSF. research-2026-11 dropped
it unmeasured: with one weight per frame and Gaussian noise the proper coadd is a sufficient
statistic. That holds for the linear coadd. The shipped proper coadd is not linear (outliers
replaced against the normal stack, bright cores blended back), and Richardson-Lucy on it uses
one PSF for frames whose seeing differs.

**Implementation** (`src/imagemm.py`). The multiplicative MM update with the update clipped to
[1/2, 2], started from the proper coadd. To keep a 300-frame session affordable, frames are
merged into at most 8 groups of similar FWHM by their inverse-variance mean; each group's PSF is
the same weighted mean of its frames' Moffat kernels, which is exact for a linear mean
(Mandelbaum et al. 2023). Outliers are rejected inside each group (5 sigma plus a 15% signal
term, as the proper coadd), against frames of the same seeing. A pedestal of 20 noise sigmas
keeps the latent image positive on sky-subtracted data. Stops when no pixel's clipped update
changes by more than 1e-4. The paper's super-resolution was added later as `--imagemm-scale 2`
(below); its per-frame PSF refinement was measured and not built.

**Simulation** (Moffat stars, sky 200, noise 6, green channel; mean absolute error against the
truth blurred by 1.5 px):

| Frame FWHM (px) | Frames | Coadd | RL on coadd, 50 it | ImageMM, 50 it | RL, 100 it | ImageMM, 100 it |
|---|---|---|---|---|---|---|
| 3.4-4.6 | 60 | 636 | 233 | 210 | 205 | 191 |
| 3.0-6.0 | 60 | 580 | 249 | 204 | 229 | 193 |
| 2.9-8.1 | 30 | 747 | 369 | 253 | 329 | 231 |

ImageMM ends 7-31% closer to the truth, more the wider the seeing spread; its sky noise is
5-15% higher at equal iterations. Star flux within 0.5% after 100 iterations. The paper's robust
variant (Huber weights, delta 2 sigma) took 3-15% of the flux off bright stars, whose residuals
the Moffat model cannot fit to 2 sigma, so it is kept but off. RL with the coadd's analytic PSF
(sqrt(sum w|P|^2 / sum w)) instead of the measured one: no gain (255 vs 259) at a narrow spread,
worse (399 vs 347) at a wide one, because the cleaning makes the coadd non-linear; dropped.

**Cost.** About 7 s per iteration on a 6-megapixel colour stack with 4 cores (8 groups), and
~3 GB of memory. Not measured on real sessions.

**Verdict.** Shipped opt-in as `--imagemm N`, written to `<stem>_imagemm.fits`: a deconvolution
amplifies noise, so it never replaces the stack or feeds photometry. Next: run it on real Origin
sessions with changing seeing before suggesting it in the desktop form.

**PSF refinement (not built, 2026-12-17).** The paper also refines each PSF from the residuals.
Tried on each group kernel: projected gradient (zero-sum, exact line search, kept non-negative
and unit-sum), every 5 iterations from iteration 10. Simulated frames whose PSF is not a Moffat
(a core plus a 12-25% halo three times as wide, up to 12% elongation, FWHM 2.8-6 px, 40 frames),
error against the truth blurred by 1.5 px, 100 iterations:

| Case | Fixed Moffat | Refined | Radial-only | Refined late, damped |
|---|---|---|---|---|
| FWHM 2.8-4.0, halo 12% | 124 | 138 | 138 | 122 |
| FWHM 2.8-6.0, halo 25% | 184 | 211 | 218 | 185 |

Never better than keeping the measured Moffat PSFs: a blind fit to noisy group means trades the
PSF against the image. Dropped.

**Super-resolution (`--imagemm-scale 2`, 2026-12-17).** The latent image on a grid twice as fine;
each native pixel of a group mean is the mean of its 2 x 2 block of h * x, the PSFs are the same
Moffats sampled on the fine grid, the start is the proper coadd zoomed by 2 (linear, pixel
edges aligned). Frames rendered on a fine grid and binned 2 x 2 (undersampled when FWHM < ~3
native px), 40 frames, registered back with a cubic shift where dithered; error against the
fine-grid truth blurred by 1 native px, 100 iterations, against the scale-1 ImageMM result zoomed
by 2 (cubic):

| Frame FWHM (native px) | Coadd x2 | ImageMM x2 | ImageMM 2x | Gain |
|---|---|---|---|---|
| 1.6-2.6, dithered | 528 | 183 | 157 | 14% |
| 1.6-2.6, no dither | 651 | 197 | 164 | 17% |
| 2.0-3.2, dithered | 632 | 194 | 177 | 9% |
| 2.8-5.0, dithered | 857 | 293 | 282 | 4% |

Dither does not matter: the aligned frames are already resampled onto one grid, so this is a
deconvolution onto smaller pixels, not drizzle, and it helps most on undersampled stars. Below the
native pixel the gain is larger (35-60% with the truth blurred by half a native pixel, in the
unit test's bright undersampled field). Star flux within 1%, sky noise not higher (3.7 vs 3.8).
The existing drizzle super-resolution (`--super-res-iters`, IBP) on the same frames: 360-465,
about twice as far from the truth. Cost: ~4.5x the time (11 s per iteration and channel at
6 Mpx with 4 cores, 8 groups), ~1.7 GB more memory per channel.

Precision: the block mean leaves fine-grid patterns the data never see, so rounding grows. With
float32 FFT inputs (scipy.fft transforms float32 in single precision) and complex64 PSF spectra the
sky came out ~20x noisier after 100 iterations; every FFT input is now float64 (the PSF spectra
stay complex64 at scale 2, which measured the same). The scale-1 path's numerator transform was
float32 as well; it is float64 now too, and its data term is computed once instead of every
iteration.

## 14. Light-pollution gradients: sky-level regression and a dust-map term (2026-12-19)

Checked on the 14 Zenodo sample sessions in a GitHub Actions job (45 raw frames per sample, each
calibrated with its own dark or bias and flat). No pipeline code changed.

**Sky-level regression -- dropped.** Idea: a light-pollution gradient and a flat error on a bright
sky both scale with the sky level, the nebula does not, so per sensor block fit
`B_t(b) = c(b) + s(b) * m_t` over a session (m_t = frame t's sky level) and read the gradient's shape
from s(b). Where the sky changed a lot, the background's change does follow the sky level, but the
gradient is not proportional to the sky:

| Sample | Sky change | Shape change that follows the sky | Odd vs even frames | Predicted vs actual shape (ADU/s) |
|---|---|---|---|---|
| M13 | 35% | 0.64 | 1.00 | 372 vs 95 |
| 3I/ATLAS | 45% | 0.74 | 0.99 | 50 vs 26 |
| M37 | 32% | 0.62 | 0.99 | 113 vs 12 |
| Iris (NGC 7023) | 22% | 0.23 | 0.90 | 36 vs 25 |
| M51 | 50% | 0.13 | 0.71 | 16 vs 6 |

The other 9 samples changed sky by 3-18%, too little to judge. Much of the sky's change (airglow,
an even brightening) carries no gradient, and the part that does track the sky changes from frame to
frame, which local normalization already removes.

**Dust-map term in `halpha_reference` -- promising, not built.** Dragonfly fits its sky as a
quadratic plus a free scale times the Planck dust map (Liu et al. 2023, arXiv 2306.07922): optical
cirrus and reflection nebulae are starlight scattered by the dust that glows in the far infrared.
Proposed: `channel = a * H-alpha + d * dust + quadratic`, the dust term held out of DBE like the
H-alpha term. Map: IRIS 100 um (4.3', HEALPix nside 1024, NASA LAMBDA; read with a raw table reader,
astropy refuses its columns). On Origin-sized fields (1.26 x 0.84 deg) the share of the dust map a
quadratic cannot follow is 0.63-0.84 on every nebula target (Pleiades 0.72, where the H-alpha map
spans only 2-4.5 R; Flaming Star 0.68, H-alpha 0.11; Horsehead 0.81; NGC 2244 0.63; Eagle 0.71;
Lagoon 0.84). Red rank correlation of each sample's image with the map, quadratic removed (unregistered
45-frame means as stand-in stacks; the reference wants >= 0.30): Lagoon OIII 0.47, Sculptor 0.42,
Horsehead 0.38 (H-alpha map -0.04), M37 0.21, M27 0.20, Flame 0.18, Iris 0.01, the rest -0.35 to
+0.10. The infrared map also sees galaxies and warm dust in HII regions (Sculptor, Lagoon), where it
acts as a target mask rather than a cirrus map. Next: the real Pleiades and Flaming Star stacks
(neither is a sample) with `tools/check_dust_reference.py --stack`. WISE 12 um (Meisner & Finkbeiner
2014) reaches 15" in its tiles if IRIS proves too coarse; the LAMBDA HEALPix copy is smoothed to 12'.

**One raw sub of each field (2026-12-20).** The real stacks were too big to share, so one 20 s
uncalibrated sub each (Pleiades 2026-11-02, Flaming Star 2026-04-10, Origin178, RGGB) stood in,
plate-solved against Gaia (their header WCS carries no rotation), Bayer planes at half resolution,
64 native-px blocks, quadratic removed from image and maps as `check_dust_reference` does:

| Field | Dust beyond a quadratic | H-alpha beyond a quadratic | Image vs dust, R / G / B |
|---|---|---|---|
| Flaming Star | 0.71 (usable) | 0.13 (too close to a quadratic) | +0.28 / +0.23 / +0.18 |
| Pleiades | 0.70 (usable) | 0.83 (usable) | +0.11 / +0.24 / +0.15 |

Flaming Star's red and green glow sits on the dust peak, and there the H-alpha map cannot hold the
nebula out, so the dust map is the only outside reference that sees it. Pleiades is weaker: bright
stars fill many blocks and the dust peak sits a few arcminutes (about the map's 4.3') from the
brightest glow. Both fall short of the 0.30 red gate, but one sub's block noise is about 18 times a
339-frame stack's, and the subs carry uncorrected vignetting: an added r^4 term lowered every
correlation (Flaming Star R 0.28 -> 0.18), so part of the single-sub signal may be vignetting. Not a
verdict; the stacks still decide it.

**The real stacks (2026-12-23): gate passed.** `tools/check_dust_reference.py` on four linear stacks made
with the learned vignette map (the same stacks without the map agree within 0.02 in red):

| Stack | Frames, ISO, filter | Image vs dust, R / G / B | Joint dust scale, R / G / B |
|---|---|---|---|
| Pleiades 2025-12-15 | 85 x 20 s, 200, Clear | +0.54 / +0.61 / +0.59 | 0.62 / 0.71 / 0.75 |
| Pleiades 2026-01-18 | 101 x 20 s, 500, Clear | +0.29 / +0.53 / +0.54 | 2.00 / 1.68 / 1.92 |
| Flaming Star 2025-11-05 | 76 x 15 s, 200, Nebula | +0.03 / +0.25 / +0.26 | 0.01 / 0.21 / 0.12 |
| Flaming Star 2026-01-13 | 99 x 20 s, 500, Clear | +0.61 / +0.60 / +0.58 | 11.0 / 2.76 / 2.47 |

Scaling the first Pleiades night by the ISO gain ratio (x2.58) gives 1.59 / 1.83 / 1.94 against 2.00 /
1.68 / 1.92: the two nights measure the same dust scale (red within ~25%, blue within 1%), which a
gradient would not do. Flaming Star's November night used the 'Nebula' filter, which passes OIII only
(#7), so no red signal is expected there; its other night is the only broadband one, so its scale has
no second night to confirm it. The H-alpha map is no substitute: unusable on Flaming Star (0.11-0.14 beyond
a quadratic) and +0.18 to +0.28 in red on Pleiades. 

**Built and scored (2026-12-23): `dbe_dust_reference`, opt-in.** `halpha_reference.fit_maps` fits the maps
together with the quadratic; each map needs its own contrast (dust: 3 MJy/sr), a shape a quadratic cannot follow
and a red correlation of 0.30, as it is or with the other map taken out (a strong nebula in one map otherwise hid
the other). `tools/eval_background_nights.py` on the learned-vignette stacks, mismatch (kept):

| Target | DBE | DBE + H-alpha | DBE + dust | DBE + both |
|---|---|---|---|---|
| Pleiades | 0.997 (0.99) | declined | 0.716 (0.99) | as dust |
| Horsehead | 0.544 (0.86) | 0.485 (0.98) | declined | 0.207 (0.97) |
| NGC 2244 | 0.331 (0.41) | 0.413 (0.83) | not scored | 0.422 (0.80) |
| Andromeda | 1.805 (0.77) | not scored | 0.802 (0.95) | not scored |
| Pinwheel | 0.091 (0.83) | not scored | 0.096 (0.83) | not scored |
| M101 | 0.140 (0.02) | not scored | 0.181 (0.03) | not scored |

It declines on Hercules, NGC 891, Sunflower and Trifid. A plane is still better on Pleiades (0.466) and
Andromeda (0.181). Eagle, Flaming Star and Lagoon each pair an OIII-only night with a broadband one, so they
cannot score a reference that treats the filters differently. In the finished pictures the Pleiades' nebula reaches
slightly further and the Horsehead's ridge is clearly brighter, but faint brown patches appear at the
bottom left, not checked against a deeper image. One pair of nights per target.

**Read these tables with #20 in mind (2026-12-26).** They were made with DBE's flexible surface, which put part of the
map's own glow into the result, on both nights alike. Both maps now come with a quadratic sky.

A trap in such comparisons: with `--from-stack`, a `--config` file replaces the stack's saved
`_config.toml`, so the two pictures differ in every `--auto` choice. Add the setting to the saved file.

**The steps after DBE (2026-12-23).** Tracing how much of the fitted map light survives each Phase 4 step:
the scalar sky floor takes none; the sky residual meshes took nearly all of it on NGC 2244 (nebula presets
skip them); the steps from local contrast to the final flatten took 23-53% on Pleiades, 42-168% on the
Horsehead and 5-17% on Eagle. Now the residual meshes, the edge-band step and the final flatten work on the image
minus the model. Without the edge-band part the Horsehead got a brown band along its top edge: the step took
the nebula's rise toward the edge for a stacking strip. Finished image, learned denoiser off, mismatch (kept):

| Target | No reference | Reference in DBE only | Reference in every sky fit |
|---|---|---|---|
| Horsehead (both maps) | 0.341 (0.64) | 0.282 (0.47) | 0.212 (0.87) |
| Pleiades (dust) | 0.334 (0.73) | 0.243 (0.71) | 0.265 (0.87) |
| NGC 2244 (both) | 0.199 (0.02) | 0.203 (0.02) | 0.273 (0.59) |
| Andromeda (dust) | 1.500 (0.72) | 0.525 (0.72) | 0.837 (0.94) |
| Pinwheel (dust) | 0.086 (0.77) | 0.086 (0.78) | 0.098 (0.78) |
| Trifid (both) | 0.143 (0.02) | 0.279 (0.05) | 0.266 (0.09) |

More light is kept on every target with a frame-filling glow, but only the Horsehead also agrees better between
nights than with the reference in DBE alone. Both nights use the same map, so part of any agreement is built in,
and there is one pair per target.

The stretch hid the rest: a nebula over the whole frame is most of its pixels, so its median became the
black point and its spread the noise. `io_fits.survey_sky_ref` measures both with the model taken out. Tried on the
Horsehead, NGC 2244, Pleiades and Andromeda: the level alone leaves the Rosette nearly invisible, the full
sigma over-stretches the Horsehead, the geometric mean of the two sigmas is used. By eye, one night each:
the Rosette with its central hole appears where there were only stars (with dark specks in it, not explained), the
Horsehead's glow is wider and greyer, the Pleiades gain a little; Trifid and M101, not used for the choice, look the same.

**Multi-night merge against the median gradient -- not tested.** `merge._sky_offset_surface` maps
every stack's sky onto the deepest one, so the merged image keeps that night's gradient in full;
fitting each night's quadratic to the median of all gain-matched nights would let gradients from
different hour angles partly cancel. Check the parallactic-angle spread between nights first
(`_predict_rotation_spread`).

## 15. Background extraction beyond DBE (2026-12-19)

A survey of other background methods, then measurements of the two that looked new and cheap. No
pipeline code changed. Tools: [tools/sim_background_fits.py](../tools/sim_background_fits.py),
[tools/eval_background_curvature.py](../tools/eval_background_curvature.py).

**Survey.** Polynomial (ABE, Siril, SASpro ADBE), RBF and splines, kriging and Gaussian processes,
box statistics (SExtractor, photutils, HSC), lower envelopes (morphological opening, StarTools Wipe,
GradientXTerminator), wavelet layers, learned models (GraXpert AI, BGRem) and detect-and-grow masks
(NoiseChisel, ProFound) all fit a surface to pixels they believe are sky, and all lose a nebula that
fills the frame; OriginStack has or has tried each kind (the DBE sweeps of 2026-10-23 already showed
the interpolator is not the limit). Four ideas were new:

- **A sharper survey reference.** Seti Astro Suite Pro's SRGC (GPL v3; its `docs/srgc.html` documents
  the method) fits each channel's background as `a + b * reference background`, both modelled on the
  *same* sample points, the reference (not the target's brightness) deciding where sky is, and reports
  the reference's share of the correction. Its references include the Northern Sky Narrowband Survey
  (S. Ziegenbalg; ~10", H-alpha, OIII, SII and a star-subtracted continuum, dec >= -16 deg, HiPS),
  SHASSA, VTSS, DSS2, Finkbeiner and HI4PI. NSNS's continuum is the first candidate for the
  "linear, background-preserving survey" the broadband reference item in [ROADMAP](ROADMAP.md) is
  blocked on. Caveats: SRGC's docs say every NSNS layer is CC BY-NC-SA (not confirmed on the author's
  page), so it can only be an optional run-time download; its depth against a long Origin stack is
  unknown. Not tested here (CDS is not reachable from the research sandbox); **tested and built since, see #20**.
  The survey's record at CDS confirms the licence.
- **A stiff, low-order model** (robust plane or quadratic per channel on DBE's own patches): measured
  below.
- **A one-sided robust fit** (patches above the surface weighted less, as Siril's automatic mode clips
  and as asymmetric least squares does): measured below, dropped.
- **Off-target sky frames**: near-infrared practice for targets larger than ~40% of the field
  (Vaduvescu & McCall 2004, PASP 116, 640). On an alt-az mount the light-pollution gradient and the
  instrument pattern stay fixed on the sensor, so a few minutes on blank sky at the same altitude
  measure them with no nebula in them. Needs a capture step the Origin app may not offer; not tested.

DES-style PCA sky templates (Bernstein et al. 2017, arXiv 1706.09928: K <= 4 components from ~1000
exposures, fitted on 128 px medians) are the multi-component form of the vignette map; see the
template result below.

**Synthetic test** (`tools/sim_background_fits.py`): OriginStack's DBE sampler and masks with nebula
settings (patch 48, entropy weights, diffuse 0.25), only the surface fit changed; 2000 x 3000 RGB,
8 ADU noise, 2,500 stars, gradient = plane + horizon curvature + r^2/r^4 flat residual + a corner
glow; each scene with and without the nebula. `left` = gradient left without the nebula (rms of 64 px
block medians, pixel sigma); `kept` = share of the nebula's large-scale shape that survives.

| Scene (seeds) | DBE | Plane | Quadratic | One-sided DBE (k 0.15) |
|---|---|---|---|---|
| No nebula (3): left | 0.23 | 2.00 | 0.54 | 0.23 |
| Broad faint glow, 2 sigma peak (2): left / kept | 0.33 / 0.42 | 1.99 / 0.90 | 0.87 / 0.44 | 0.33 / 0.43 |

The glow reproduces the real loss (DBE kept 0.21-0.44 on the two-night nebula targets). One-sided
weights did nothing measurable even at k = 0.05 (kept 0.50 vs 0.49): the patch sampler already drops
bright patches, and the local surface follows the faint ones so closely that they are never outliers.
A quadratic eats a broad glow as DBE does and leaves more gradient. Both dropped. A plane keeps 90%,
if real gradients are flat enough.

**Real curvature** (`tools/eval_background_curvature.py measure`, GitHub Actions on the samples): DBE
with galaxy settings on an unregistered 45-frame mean of each galaxy, cluster and comet sample;
robust plane and quadratic fitted to DBE's surface. Green channel, pixel sigma of a 1-hour stack of
that session's subs (DBE's own two-night error: median 0.34):

| Sample | Subs | Surface span | Left by a plane | Left by a quadratic |
|---|---|---|---|---|
| M51 | 20 s | 1.9% of sky | 0.32 | 0.21 |
| NGC 253 | 10 s | 2.4% | 1.44 | 0.33 |
| Stephan's Quintet | 10 s | 2.1% | 1.70 | 0.32 |
| M13 | 15 s | 19.5% (the cluster's halo) | 0.32 | 0.21 |
| M37 | 30 s | 2.0% | 0.21 | 0.14 |
| C/2025 R2 SWAN | 10 s | 5.0% | 0.54 | 0.56 |
| 3I/ATLAS | 25 s | 4.4% | 0.13 | 0.07 |

Upper limits: DBE's surface also holds target light it took and its own fitting error.

**Is the rest one shape?** (`compare`): the plane residuals of NGC 253 and Stephan's Quintet, the two
curved sessions and the only two whose frames read as GBRG, correlate 0.98 in sensor coordinates, so
the curvature belongs to the instrument or its flats, not the sky. A template from one leaves about a
fifth of the other's (~0.3 sigma). A template averaged over all six other sessions helps less
(1.46 -> 1.14, 1.71 -> 1.38) because the RGGB sessions carry little of the shape; M13's residual is
anti-correlated (-0.79), its halo being in DBE's surface, so templates must come from sessions without
large targets.

**Verdict.** One-sided fit and quadratic: dropped. Plane plus a per-instrument template (the vignette
map, built from galaxy and cluster sessions) for nebula targets: promising; it is where the vignette
map earns more than the 0-5% it measured beside DBE. Limits so far: two sessions from the GBRG
instrument, unregistered means, no nebula session scored this way.

**Built opt-in (2026-12-20)** as `--bg-method plane` (`background.plane_background_extraction`):
DBE's patch sampler, masks, gradient admission and H-alpha reference hold-out, with one Tukey-IRLS
plane per channel in place of the local fit. The template is not a Phase 4 step: the vignette map
lives in sensor coordinates and `--vignette-map` already subtracts it per frame in Phase 1, before
registration (a plane stays a plane under the registration's rotation and crop). The run notes when
no vignette map was given. `tools/eval_background_nights.py --method dbe plane` scores it; the bank's
inputs were stacked without a vignette map, so there any instrument curvature counts against the
plane. Next: that bench on the eight weak nebula targets and six controls, then again on stacks made
with `--vignette-map`.

**Learned template (2026-12-20)**, `--learned-vignette` (`src/vignette_learn.py`). Few users would
build a vignette map, so the template is learned as a side effect of stacking. Per session: up to 12
lights spread over it, calibrated with its masters, as half-resolution Bayer planes block-averaged
to a 96-wide grid; each plane's background (`extract_background`, bright-source mask only: the
diffuse rule takes a vignetted centre for emission) as a fraction of its own sky; the median over
the frames, less its plane (each night's light-pollution tilt is as large as the sensor's and
differs per session). A per-camera store keeps up to 60 sessions; the map is the median of the
*other* sessions, applied once there are 5, as fraction x the frame's sky (30th percentile) right
where `--vignette-map` is. A session where diffuse light stands more than 2% of the sky above a
quadratic over more than 20% of the frame is not stored. Fractions, not ADU: vignetting and flat
residuals scale with the sky, so an ADU map built under one sky is wrong under another. Simulated
(6 sessions, skies 300-2500 ADU, random light-pollution tilts, stars, one frame-filling nebula):
the nebula session was refused; beyond a plane the learned map matched the truth at r = 0.99
without a flat and 0.99 with a flat that leaves a 2% residual, and cut the curvature rms from 0.0077
to 0.0015 of the sky (0.054 to 0.009 without a flat). The extraction mesh (4 grid cells) under-reads
the corners by about a quarter. Limits: simulated only; targets that are mostly centred, bright and
round in most of a camera's sessions could still leak in through the median. On by default through
the auto advisor (2026-12-20, `--no-learned-vignette` to turn off): it learns from every Bayer session
with a dark or bias, and stays silent for sessions that cannot take part.

**Real sessions (2026-12-22): the learned map works, the plane stays opt-in.** One Origin178, 123 past
sessions put through `tools/learn_vignette.py` (at most three per target, 20 or more lights): 22 stored for the GBRG
read-out, 60 (the cap) for RGGB, two refused as nebula-filled (Eagle 38%, Lagoon 29%), one without a dark.
Each stored session against the median of the *other targets'* sessions, rms beyond a plane, median:

| Read-out | rms, % of sky, R/G/B | Left after the map, galaxies and clusters | Left after the map, nebulae |
|---|---|---|---|
| GBRG | 0.31 / 0.17 / 0.31 | 0.39 / 0.72 / 0.38 | 0.58 / 0.92 / 0.57 |
| RGGB | 0.33 / 0.16 / 0.15 | 0.66 / 0.59 / 0.76 | 0.69 / 0.74 / 0.76 |

69-100% of sessions get flatter. The gain is smaller than simulated (0.2 left). Maps from nebula and from
other sessions agree (r 0.92-0.97; GBRG green 0.50, where the shape is weakest), and leaving nebulae out
moves the result by a few points: the refusal rule stays as it is.

Then `tools/eval_background_nights.py --method dbe plane` on the eight weak targets and six controls, one
pair of nights each, restacked without and with the map (the map built without the target's own sessions).
`mismatch` (pixel sigma) / `kept`:

| Target | DBE | DBE + map | Plane | Plane + map |
|---|---|---|---|---|
| Pleiades | 1.00 / 0.99 | 1.00 / 0.99 | 0.75 / 1.00 | 0.47 / 1.00 |
| Eagle | 1.16 / 0.91 | 1.08 / 0.89 | 1.09 / 0.93 | 1.04 / 0.92 |
| Lagoon | 1.91 / 0.92 | 1.96 / 0.93 | 1.93 / 0.98 | 1.93 / 0.98 |
| Horsehead | 0.57 / 0.82 | 0.54 / 0.86 | 0.61 / 0.89 | 0.48 / 0.86 |
| Flaming Star | 2.23 / 0.36 | 2.29 / 0.24 | 2.34 / 0.59 | 2.44 / 0.36 |
| NGC 2244 | 0.34 / 0.38 | 0.33 / 0.41 | 0.67 / 0.71 | 0.72 / 0.68 |
| Hercules | 0.20 / 0.07 | 0.13 / 0.01 | 0.33 / 0.22 | 0.21 / 0.10 |
| NGC 891 | 0.11 / 0.00 | 0.11 / 0.00 | 0.35 / 0.18 | 0.27 / 0.07 |
| Andromeda | 1.38 / 0.72 | 1.81 / 0.77 | 0.19 / 1.00 | 0.18 / 1.00 |
| Crab | 0.09 / 0.13 | 0.10 / 0.17 | 0.33 / 0.99 | 0.47 / 0.98 |
| M101 | 0.14 / 0.00 | 0.14 / 0.02 | 0.34 / 0.44 | 0.63 / 0.27 |
| Pinwheel | 0.17 / 0.68 | 0.09 / 0.83 | 0.26 / 0.92 | 0.28 / 0.90 |
| Sunflower | 0.11 / 0.06 | 0.07 / 0.00 | 0.35 / 0.31 | 0.52 / 0.15 |
| Trifid | 0.28 / 0.16 | 0.23 / 0.03 | 0.31 / 0.26 | 0.22 / 0.07 |

- With DBE the map lowers the mismatch by 10% (geometric mean); Andromeda gets worse.
- Plane + map against plain DBE on the six nebulae: better on Pleiades, Horsehead and Eagle, level on
  Lagoon, worse on Flaming Star and twice as bad on NGC 2244. On the controls it is 1.6x worse
  overall. Not a nebula default.
- On Andromeda the plane is 7x better: the disk fills the frame and DBE takes different amounts of it
  each night. One pair.
- `mismatch` rises with the map on M101, Sunflower and Crab although each night is flatter: the curvature of
  the plane-subtracted stack fell on all 16 nights checked (eight targets; median 0.43 -> 0.31 sigma). The likely
  reason is that the score fits out a scaled copy of the raw stack's shape, which hides curvature both nights share.
  `kept` counts leftover gradient as light for the same reason. Read both with that in mind.

**Andromeda, nine nights (2026-12-22).** Same score on all 36 pairs of nine nights (43-183 frames, learned
map), each night's extraction done once. Median over the pairs, DBE / plane:

| | DBE | Plane |
|---|---|---|
| `mismatch` (pixel sigma) | 0.83 | 0.41 |
| `kept` | 0.73 | 1.00 |

The plane is better on 32 of 36 pairs. The 7x of the first pair was a lucky one; twice is typical. In the
finished pictures DBE cuts the outer disc, on 2025-11-04 down to the bulge; the plane shows the whole
disc on the three nights rendered, with a little more corner glow on that night. Three pairs (2026-01-13
with 2025-09-23, 2025-11-04 and 2025-12-01) score 2-27 with either method, for a reason not looked into.

When does DBE have no sky? `background.galaxy_runs_off_frame`: share of the blocks along the border more
than one pixel sigma above a plane through the darkest blocks, and the peak in the same units. Andromeda
0.16-0.35 / 94-267 (11 stacks); M101, NGC 891, Pinwheel and Sunflower up to 0.15 / 24 (16 stacks). `--auto`
takes the plane above 0.12 and 50, for galaxies only, unless a background method was chosen. Limits: one
galaxy and one camera on the "yes" side.

**Triangulum and Sculptor (2026-12-23): DBE is right there.** Consecutive nights, five of each, stacked and
scored as above. `mismatch` / `kept`:

| Pair | DBE | Plane |
|---|---|---|
| Triangulum 1 | 0.11 / 0.82 | 0.15 / 0.90 |
| Triangulum 2 | 0.12 / 0.67 | 0.09 / 0.96 |
| Triangulum 3 | 0.10 / 0.76 | 0.17 / 0.96 |
| Triangulum 4 | 0.27 / 0.66 | 0.32 / 0.97 |
| Sculptor 1 | 0.17 / 0.00 | 0.66 / 0.02 |
| Sculptor 2 | 0.76 / 0.00 | 1.15 / 0.42 |
| Sculptor 3 | 0.10 / 0.00 | 0.57 / 0.07 |
| Sculptor 4 | 0.04 / 0.00 | 0.29 / 0.10 |

- Plane mismatch over DBE's, geometric mean: Triangulum 1.18, Sculptor 3.9 (Andromeda's eight consecutive pairs
  0.38). Consecutive pairs share a night, so these are not independent tests.
- `galaxy_runs_off_frame` decides all 19 nights as the scores do: plane on nine of nine Andromeda nights, DBE on
  the ten others (border up to 0.13, peak up to 23). Two Sculptor nights pass the border limit (0.13 against 0.12);
  the peak limit keeps them on DBE. The peak is in sky sigmas, so it grows with exposure: a much deeper stack of a
  smaller galaxy could pass it, and then only the border limit is left. Not seen in these stacks.
- Why DBE takes Andromeda's disc: `find_extended_source_ellipse` measures down to 10% of the peak, and the core is
  so bright that the ellipse covers 6-7% of the frame on all nine nights, so the disc is sampled as sky. A mask over
  the whole disc (`--galaxy-mask-radius 1450`) removes most of the damage but showed its own oval edge on
  2026-01-13.
- In finished pictures of 2025-12-27 and 2026-01-13 with the black point lifted (`--preview-black-sigma=-3`) the
  plane leaves a slightly less even sky than DBE.

Sources: Siril background extraction docs (siril.readthedocs.io), Seti Astro Suite Pro `docs/srgc.html`
and `docs/abe.html` (github.com/setiastro/setiastrosuitepro), NSNS HiPS record (dc.g-vo.org),
StarTools Wipe docs, stdpipe `photometry_background` (GP, morphology, percentile backgrounds),
pybaselines asymmetric least squares, ProFound (arXiv 1802.00937), Bernstein et al. 2017, Vaduvescu &
McCall 2004, WISE 12 um and HI4PI pages at NASA LAMBDA.

## 16. Where the blotch-scale noise comes from (2026-12-22)

The question was why a short stack holds more noise at 8-16 px than white noise would. Block-mean std over
the white expectation, sky only, large scales taken out. Baseline: white noise through RCD alone.

| | 4 px | 8 px | 16 px |
|---|---|---|---|
| White noise through RCD, luminance | 1.40 | 1.46 | 1.48 |
| White noise through RCD, R-G | 2.60 | 3.11 | 3.37 |
| M51 stack (45 x 20 s), luminance / R-G | 1.40 / 2.35 | 1.51 / 2.86 | 1.63 / 3.23 |
| M27 stack (40 frames), luminance / R-G | 1.60 / 2.46 | 1.99 / 3.22 | 2.41 / 3.76 |

- **The sensor is white**: the difference of two raw frames reads 1.00-1.05 at every scale within one Bayer
  plane (M27, M51).
- **The proper coadd is not the cause**: `--no-proper-coadd` gives the same ratios within 0.07.
- **Odd/even half stacks**: the difference of the halves (random noise only) reads 1.5-1.7 in luminance and
  2.9-3.1 in R-G at 16 px on M51, M27 and M37, about the demosaic baseline. What both halves share is 6% of
  the 16 px luminance variance on M51 but 64% on M27 and 68% on M37, both in the Milky Way.
- **The shared part is faint stars**: its 8 px blocks are skewed to the bright side (0.70 on M27, 1.30 on M37;
  0.03 on M51, and 0.06 or less in every half difference). A calibration pattern would show on M51 too.

So there is no calibration or coadd fault to repair. Colour blotches are the demosaic's own correlation,
three times white noise at 8-16 px; the place to act is chroma noise reduction before the network, or
the network's pass-through. Not measured: Black Eye 2026-07-19, where the item began (luminance 1.99 at
16 px at high galactic latitude, more than M51's 1.63).

## 17. Sky blotches after the networks: `nn_sky_smooth` (2026-12-23)

`src/sky_mottle.py`, after the network and its blend. Difference-of-Gaussian bands (under 2, 2-4, 4-8,
8-16, 16-32 px) of the luminance and of R-L and B-L; each is multiplied by the share of its variance that is
light, measured on the network's input. What stands out by itself (2.5-4.5 sigma ramp, any width) is kept.

**How the noise is known.** The 2-4 px band of the linear stack is noise (0-2% shared with another night on
all five fields), and white noise through RCD gives the wider bands in proportion (width x sigma, 2-4 px = 1):

| | 4-8 | 8-16 | 16-32 |
|---|---|---|---|
| White noise through RCD, luminance (white-balance gains) | 1.03 | 1.04 | 1.05 |
| M101 2026-04-27 (34 frames), luminance | 1.01 | 1.02 | 1.23 |
| White noise through RCD, R-L | 1.18 | 1.26 | 1.26 |
| M101 2026-04-27, R-L | 1.18 | 1.25 | 1.31 |

Taking the 2-4 px level itself as the noise, the excess predicts the light the other night confirms at
16-32 px: M101 27% (28% seen), Hercules 53 (62), Horsehead 76 (92), NGC 891 97 (96), Sunflower 58 (36).

**Checked against a second night** (sky pixels; rms difference between the network's output and the other
night's linear stack, before -> after, ADU; "light" = share of what was removed that the other night shows):

| | luminance 8-16 px | light | R-G 8-16 px | light |
|---|---|---|---|---|
| M101 (34 frames) | 2.50 -> 1.53 | 7% | 6.03 -> 3.69 | 0% |
| Hercules (45) | 2.33 -> 1.74 | 21% | 5.79 -> 4.01 | 1% |
| Horsehead (44) | 3.06 -> 2.56 | 47% | 6.95 -> 5.01 | 4% |
| Sunflower (39) | 10.60 -> 10.25 | 12% | 27.95 -> 27.41 | 12% |
| NGC 891 (50) | 8.47 -> 8.34 | 98% (little removed) | 19.75 -> 17.54 | 17% |

Of 40 band/stack pairs 39 moved closer; NGC 891's 16-32 px luminance did not change (13.40 -> 13.41).

**Finished picture** (`bench_phase4`, off -> on): sky noise M101 0.192 -> 0.045, Horsehead 0.299 -> 0.124,
Trifid (198 frames) 0.499 -> 0.266, Pleiades 0.507 -> 0.293; faint contrast x4.1 / x2.5 / x1.9 / x1.8.
Andromeda and Hercules show no sky noise either way (black point above it). On all six: star width within 1%,
Gaia colour agreement within 2%, linear star colour slope 0 to -3%, hue error equal or lower. `ring` rises because it is
divided by the sky noise; in 8-bit units it goes 0.77 -> 0.60 (M101), 0.50 -> 0.41 (Horsehead), 0.19 -> 0.33
(Trifid). `blotch` and `flatness` measure wider scales and barely move.

**Cost.** Stars at 5-7 sigma on the other night keep 96-100% of their light, brighter ones 99-100%. Injected
Gaussian smudges (sigma 4 / 10 / 20 px, luminance kept, M101): peak 1.0 pixel sigma 0.86 -> 0.82, 0.95 -> 0.93,
0.98 -> 0.98; 0.5 sigma 0.62 -> 0.31, 0.88 -> 0.81, 0.93 -> 0.91; 0.2 sigma 0.56 -> 0.16, 0.84 -> 0.55,
0.90 -> 0.76. The ones that fade most are below ~2.5 sigma as a detection. Blotches inside a galaxy's disc stay:
the ramp treats the whole disc as light. Origin data only; the growth factors are RCD's.

# 2026-12-23

## 18. Darks of another exposure on a DSLR -- no code needed

The roadmap held that the Canon EOS 40D Pleiades set (PR #397) scales 45 s darks to 75 s lights and gets
dark streaks. The EXIF says otherwise: 73 lights are 45 s at ISO 1600, 38 are 75 s at ISO 640; the darks are
18 x 45 s and 19 x 30 s, all ISO 1600. The ISO 1600 lights have matching darks, and the ISO 640 ones have
used none since PR #424.

Measured on 12 of the 45 s lights: their median in sensor coordinates, minus the bias and the scaled
master dark as `_build_masters` makes it (no flat). `Leftover` is the fit of what remains on the dark's
own 2-20 px structure (0 is right, negative is over-subtracted); `ring` is the level 3-6 px around the
master's hot pixels against the sky far from them, less the same number with no dark.

| Master dark | Leftover | Ring (ADU) |
|---|---|---|
| 45 s | -0.08 | 0.00 |
| 30 s, scaled x1.5 | -0.41 | 0.00 |
| 45 s, hot pixels not filled before the blur (the code before fda8d95) | -1.58 | -0.28 |

The dark rings that drift into streaks belong to the old blur and are gone. A real 1.5x exposure
mismatch does over-subtract the dark's pattern, but the pattern is 0.5 ADU, so about 0.2 ADU is left. One
camera with little dark current, and nothing beyond 1.5x was measured.

# 2026-12-25

## 19. Synthetic tracking for the blind asteroid search -- prototype, opt-in (`--synthetic-tracking`)

**Why.** The per-frame search (`moving_objects.py`) needs 5 sigma in single frames: on real Origin sessions it
linked none of seven V 15-16 asteroids, while stacking along their known paths recovered four (module-notes,
2026-12-24). Synthetic tracking adds the star-subtracted frames along every trial velocity and detects in each
sum (Zhai et al., PASP 136, 034401, 2024; Zhai & Zhai, arXiv 2610.37594, 2026; Stetzler et al., arXiv
2509.26279, 2025 for the catalogue version), so a mover of s sigma per frame reaches ~s sqrt(N).

**Implementation** (`src/synthetic_tracking.py`, numpy only). Binned so the PSF is ~2.5 px; frames close in
time summed into groups (fastest trial mover drifts <= 0.35 binned px in a group); integer shifts, Gaussian
matched filter, one robust noise level for the grid; velocity step 0.6 binned px of drift at the session's ends;
candidates merged by position, refined on a 3x finer local grid, and kept only if each half shows them (>= 0.45
of the full SNR and >= 3), the v = 0 sum stays below 0.7 of their SNR, and they are not sharper than the stars
(`sharper_than_stars`, needs scipy). Tracks the linker already has are dropped (`merge_new`); new ones go into
the CSV (method column), the tracked stacks and the field check's SkyBoT match and MPC report.

**Reference.** Each frame's reference is the median of the frames at least a quarter of the span away (8 time
blocks), not the session stack: a 1-2 sigma mover is not rejected by the stack, so subtracting the stack took
~40% of its light at 2.4 FWHM of motion (simulated: SNR 6.9 against 11.8 with the true sky). The leave-out
reference gives 7.6, the rest of the loss is its own noise. Sessions too big to hold binned in memory (2.5 GB)
fall back to the stack.

**Simulated test** (scratch scripts, not kept): 80 frames over 30 min, 600 x 800 px, FWHM 5 px, 200 stars with
6% seeing wobble, stars masked as in the pipeline, mover at (0.35, 0.2) px/min. Found: 0 of 6 at 0.8 sigma
per frame, 2 of 6 at 1.0, 4 of 6 at 1.2, 1 of 1 at 1.5 (SNR 7-9 in the sum); 4 of 4 at (1.0, -0.6) px/min;
0 of 4 at (0.15, 0.1) px/min (1.1 FWHM of motion, below the 1.5 FWHM floor). Empty sky: 0 false tracks in 12
sessions. 8 s per session (1414 velocities x 40 groups at 300 x 400 binned px). The per-frame search cannot
reach these: at 1.5 sigma a 5 sigma frame is a 3.5 sigma fluctuation.

**Not done.** Not run on real frames (the sample sessions are on Zenodo, not reachable from where this was
written): first check on Eyes Galaxies 2026-03-19 (1658 Innes, V 15.3), the two Pleiades nights and Sombrero
2026-03-14 (5481 Kiuchi, V 16.4, which the known-path stack called too faint). Cost grows as span^3 (grid ~
span^2, groups ~ span): a 300-frame, 100-minute session would bin coarsely; the hierarchical partial sums of
Zhai & Zhai 2026 are the fix. No Rust kernel. Velocity is good to ~0.1 px/min; positions for the MPC report
still come from `segment_stacks`.

## 20. The Northern Sky Narrowband Survey as background reference -- built, opt-in (2026-12-26)

`--config dbe_narrowband_reference=true` (`halpha_reference.narrowband_reference_model`): the item #2 was blocked on and
#15 found a candidate for. NSNS DR0.2 (S. Ziegenbalg, HiPS at CDS) has H-alpha tied to WHAM, [O III] and a
star-subtracted continuum at ~10", for 65% of the sky (north of about Dec -17; M24 at -18.5 is not covered). Order 4
tiles, 26" pixels, smoothed to 90". `fit_maps` fits the three with the quadratic; [O III] may be led by green or blue
and the continuum by any channel, the others by red as before.

**Tile layout.** `T[511 - x, y]` with x, y from the 18 low bits of the nside 8192 NESTED pixel. Correlation 0.9990 with
hips2fits cutouts on two fields; M27, M97, NGC 246 and NGC 1514 fall within a pixel of their catalogue place (pinned in
the tests). Compact planetary nebulae (M57, NGC 7027) are missing from the survey: its star removal took them.

**The first version showed the survey's glow, not the picture's.** It did what the older maps did: scaled maps out, DBE, maps
back in. DBE's surface follows every broad difference between picture and maps, so the result is the picture's detail plus
the *maps'* broad light. A faint blob put only into the maps reached the DBE result by 0.60-0.88 (5' radius) and 0.73-0.96
(10'), one put only into the picture by 0.24-0.69 and 0.11-0.38; the sky-residual meshes and the final flatten did it again. The
two-night test did not see it, it rewarded it: both nights got the same maps' light.

**As built: a quadratic sky.** With the survey in use the background step takes a robust quadratic per channel off
(`plane_background_extraction(curved=True)`, the sky `fit_maps` assumes too), the sky-residual meshes are skipped and the final
flatten only levels the channels. DBE's rule that spares large faint light as possible nebula is off
(`postprocess._diffuse_rule`; with it on the nights agreed less on three of three pairs, e.g. Horsehead 0.387 against 0.320).
The result is the picture minus six numbers per channel. The same blobs, only in the survey /
only in the picture: 2' 0.01 / 0.97-1.00, 5' 0.04-0.13 / 0.83-0.96, 10' 0.19-0.67 / 0.41-0.81: at a quarter of the frame and more a nebula
and a curved sky look the same, and there the survey decides. Another field's maps get through by chance (4 of 16
tries). In the two of those run to the end they added nothing beyond a quadratic: the result follows them as much as the raw
stack does. Pinned by
`test_the_glow_in_the_result_is_the_pictures_own`.

**Two nights,** background step, `mismatch` in sky sigmas. Only the last column is a fair test of the survey:

| Pair | No reference | First version | As built |
|---|---|---|---|
| NGC 2244 | 0.296 | 0.192 | 0.191 |
| Horsehead | 0.502 | 0.251 | 0.320 |
| Andromeda | 1.187 (plane, `--auto`'s choice: 0.296) | 0.144 | 0.211 |
| Triangulum | 0.431 | 0.360 | 0.357 |
| Flaming Star | 0.128 | 0.074 | 0.127 |
| M101 | 0.178 | 0.184 | 0.220 |
| Hercules | 0.195 | 0.115 | 0.231 |
| California | 0.888 | 0.742 | 0.948 |
| Pleiades | 0.985 | 2.376 | 2.380 |

Better on four, equal on one, a little worse on the two without a nebula. California's nights probably used two filters, and the
Pleiades' second night was hazy: a glow around Alcyone that no map has. Whirlpool and Sunflower decline all maps. So the gain is
not agreement but light: finished pictures (`--from-stack`, learned step on) show the whole Rosette from 18 minutes where there
were stars and wisps, the curtain behind the Horsehead, all of California, the Pleiades' glow joined up and a wider Andromeda.

**The survey is right about the sky.** The fitted scales against what the field's Gaia stars predict from the survey's units
(1 R/nm = 24.3 mag per square arcsec, nothing tuned): Andromeda 11.6 / 9.6 / 7.7 ADU per R/nm fitted, 10.8 / 11.1 / 11.3
predicted, Orion 19.6 / 23.2 / 18.6 against 24.4 / 23.5 / 20.2, most within ~30%. The pictures' own broad light follows the
survey's by 0.91-0.95 (NGC 2244, Horsehead, Flaming Star).

**Limits.** A gradient that is not a quadratic stays in: a grey corner on the Flaming Star, a corner glow on California. Where H-alpha and
continuum look alike the split between them is arbitrary (Horsehead night 1, California, Christmas Tree); their sum is what
counts. [O III] and continuum lack structure wider than ~3 degrees. A thin olive fringe along California's edge is in the stack.

**The two older maps, the same change (2026-12-26).** `dbe_halpha_reference` and `dbe_dust_reference` (#14) worked as the first
version did. They now go through the same code: quadratic sky, no residual meshes, no rule for diffuse light, levels only in
the final flatten. Both settings on, background step (`--method dbe_both`); blobs 1 pixel sigma high, share that reaches the result:

| Stack | Map used | 5' blob only in the map, before -> now | only in the picture | 10' only in the map | only in the picture |
|---|---|---|---|---|---|
| NGC 2244 | H-alpha | 0.41 -> 0.05 | 0.91 -> 0.96 | 0.40 -> 0.25 | 0.83 -> 0.82 |
| Horsehead | H-alpha | 0.38 -> 0.03 | 0.60 -> 0.93 | 0.71 -> 0.31 | 0.23 -> 0.64 |
| Andromeda | H-alpha | 0.86 -> 0.13 | 0.13 -> 0.81 | 0.97 -> 0.42 | 0.08 -> 0.75 |
| Pleiades | dust | 0.00 -> 0.09 | 1.01 -> 0.91 | 0.02 -> 0.32 | 1.06 -> 0.69 |

On the Pleiades the blob stood where DBE's mask kept it out of the fit, so nothing was wrong there and 10' got worse.

| Pair, mismatch in sky sigmas | No map | Before | Quadratic, rule on | Now (rule off) |
|---|---|---|---|---|
| NGC 2244 (stacked again, so not the numbers above) | 0.253 | 0.261 | 0.177 | 0.202 |
| Horsehead | 0.502 | 0.341 | 0.381 | 0.351 |
| Lagoon (nights probably with two filters) | 0.583 | 0.476 | 0.515 | 0.442 |
| Andromeda | 1.187 | 0.304 | 0.220 | 0.220 |
| Triangulum | 0.431 | 0.366 | 0.353 | 0.353 |
| M101 | 0.178 | 0.181 | 0.219 | 0.219 |

Orion and Omega are left out: their nights differ by 80 and 4 sigmas whatever is done. The Pleiades' second night follows no map.
Finished pictures, one night each: the glow left of the Horsehead is a little fainter and less red (51/35/32 -> 45/34/29 of
255), the gaps around the Rosette are darker (26 -> 17), a grey haze in one corner of the Pleiades is gone (15 -> 0) and their
faint glow is a little fainter, Andromeda looks the same. Without a map Phase 4 gives the same pixels as before (Triangulum with
DBE, Andromeda with the plane).

**Open.** The licence is CC BY-NC-SA: ask the author before it becomes a switch in the app or part of `--auto` (the
Android app shows ads). Fixing the continuum's scale from the stars instead of fitting it would settle the split and hazy
nights.
