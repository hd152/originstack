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

## 3. SURE-based denoiser training (AstroSURE, arXiv 2604.16793) -- not started

Stein's unbiased risk estimate trains a denoiser from noisy data and the noise parameters,
without pairs; it would allow per-session fine-tuning of the nn denoiser. Plain SURE assumes
white noise; these stacks are correlated (aperture factor R ~3 in G, ~5 in R/B,
`noise_model.py`), so it needs the generalised (covariance) form, and the paper reports
brittleness to a mis-set noise level. **Needs:** torch training runs ([nn-deconv-runbook](nn-deconv-runbook.md)
setup), a correlated-noise SURE loss, and a per-session time budget (CPU-only users).

## 4. Diffusion-posterior deconvolution (arXiv 2411.19158) -- not started

Diffusion posterior sampling gave Hubble-like resolution on HSC data with a measure of which
features come from the prior. Far too slow to ship on a CPU; useful as an evaluation reference
next to the invented-peaks count. **Needs:** a diffusion prior trained on survey images at
Origin sampling (the Pan-STARRS crops of the v4 bank are a start) and GPU time.
