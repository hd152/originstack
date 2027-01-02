# Roadmap

Working list of what could make OriginStack better. Not a promise. Each item says what it needs
(**data** = a stack or session we do not have; **train** = needs torch and hours of GPU/CPU;
**code** = can start now; **users** = needs outreach to users or other sites) and a rough size (S: a day or less, M: a few days, L: a week or more).
"Tried and reverted" in CLAUDE.md lists what not to retry blind.

Planned items, and the test data and help wanted most from users, are GitHub issues; their
[milestone](https://github.com/hd152/originstack/milestones) says which release they are meant for (*Later*: none yet). Here they
are one line with the issue's number: what is left to do and its state live in the issue, measurements and reasons
stay in this file. Items without a number are not planned ([maintenance](maintenance.md#tracking-the-work)).

Last reviewed 2026-12-15 (docs pass 2026-12-16; background, trailing and mottle items 2026-12-22; gaps against other stackers, section 8, 2026-12-23; the open items of the 2026-12-15 outside feature review folded into section 8, 2026-12-24). Done items are listed at the bottom so they are not proposed again.

**Status 2026-12-15: paused for Origin-only work.** On Origin data the pipeline is at a plateau: the
2026-11 and 2026-12 research rounds measured most remaining ideas and dropped them (a third pass on
2026-12-14 dropped three more). Since 2026-12-10 the work has gone into other cameras (DSLR RAW,
DWARF mini / DWARF 3, Stellina; 2.32.0) and science outputs (MPC ADES). What is open below is mostly
blocked on data from other cameras (section 1) or on users (section 7), or it is M/L-sized for a
modest gain. Unmerged experiments are kept as `archive/*` tags (no branches).

## 1. Other cameras

The learned deconvolver rescales to the trained star width and loads mono / `.fits.fz` / cube FITS.
It is verified on Origin, Seestar S50 and LCO mono only. Stacking, solving and colour calibration
are verified on a Canon EOS 40D (CR2, Pleiades and Rosette, PR #397/#399), a DWARF mini (PR #383/#384),
a DWARF 3 (Rosette, 651 frames, no darks; PR #399/#403) and a Vaonis Stellina (IC 4756, PR #396).

| Item | Needs | Size |
|---|---|---|
| [#705](https://github.com/hd152/originstack/issues/705): a raw ZWO/QHY mono session (not Siril stacks) and a mirrorless RAW one. ~~DSLR~~: done 2026-12-13 on the Canon 40D sets above | data | S each |
| ~~DSLR darks at another ISO or exposure~~: ISO done 2026-12-15 (PR #424); exposure measured 2026-12-23, no code needed ([research-2026-12](research-2026-12.md) #18). The 40D set's 45 s ISO 1600 darks match its 73 ISO 1600 lights (also 45 s); only the 38 ISO 640 lights are 75 s, and those no longer use the darks. The streaks came from hot pixels smoothed into the master dark, fixed the same day they were reported (fda8d95) | code | S |
| ~~RAW frame discovery decodes every file in full~~: done 2026-12-23. rawpy unpacks the pixels before it gives any CFA information, so the header scan decodes the first file of each camera and frame geometry and remembers its pattern (90 CR2 files, threaded scan: 5.8 s -> 1 s). CR3 files are still decoded each (Pillow cannot read their camera name) | code | S |
| ~~ZWO colour camera~~: done 2026-12-04 on 15 x 180 s of M8/M20 from an ASI2600MC Pro (26 MP, 2.0"/px, no calibration frames; not redistributable). Default run 4.5 min: solved from the header pointing, Gaia colour calibration (374 stars), `--deconvolve nn` ran (stack PSF 2.7 px). The residual gate dropped the last 2 frames (1.61 / 1.68 px against a 1.5 px floor, residuals rising steadily from 1.1 px through the night); stacking all 15 widened stars 2-4.6% (most at the bottom of the field), so the gate was right. `--elastic-registration` made the 13-frame stack 0.5% narrower (2.7% in the bottom corner). Since 2026-12-10, with `--elastic-registration` a frame failing the gate is re-scored after its displacement field on held-out stars (`registration.elastic_residual`): both frames are kept, stars 0.9-1.0% wider than the 13-frame elastic stack (uniform across the field; the two frames' own FWHM is the session median) and sky noise 4.9% lower | code | S |
| [#702](https://github.com/hd152/originstack/issues/702): star removal on other cameras (section 2) | code | M |
| Ellipticity guard (0.35) against a real trailed-star *stack*: needs a session trailed throughout (Stephan's Quintet 2025-09-15; the drive with it was unreadable on 2026-12-22). Single trailed frames are settled (2026-12-22, Dumbbell 2026-09-01, also the public M27 sample): Light0034, 0035, 0039, 0040 and 0041 have jumped or streaked stars; the gates drop 0035 and 0040, and stacking the other three changes nothing (star width 0.04% apart, equal noise, no ghost above 0.6 noise sigma in 5x5 means), so no rejection rule was added. The per-frame warning could never fire (threshold 0.5, the detector's own cut); it now uses twice the session's median | data | S |
| Faint-source flux vs Pan-STARRS truth on S50 data (only Origin has it) | code | S |
| ~~Narrowband workflow end to end~~: done 2026-12-05 on Soul Nebula Ha / OIII / SII (3 x 120 x 300 s, ZWO ASI294MM Pro, 416 mm, 1.15"/px; Siril stacks, not redistributable): `--from-stack FILTER --export tiff` per filter (solved, learned deconvolver ran, ~3 min Phase 4 each at 44 MP), then `combine --mode sho --scnr 1` / `--mode hoo`. Both follow-ups done: `combine --mode sho` applies SCNR by default (a4f3b74, 2026-12-05); the stretch lifts a frame-filling diffuse nebula under a nebula preset (b0e2592, 2026-12-06: Soul faint L* 7.3 -> 10.6) | data | M |
| Camera profiles for S50 / S30 / common DSLRs (gain per ISO, colour slopes) like Origin178 (`src/data/camera_profiles/`). ~~DWARF mini~~: done (GAIN 0 9.6 e-/ADU, GAIN 60 1.15 e-/ADU; PR #383/#384). DWARF layout leftovers (unnamed `flats/` beside sessions, a calibration-only root, unmapped `ir_N` flats): [camera-profile](camera-profile.md). ~~S50 gain~~: done 2026-12-16 (GAIN 80, 0.0813 e-/ADU for G; firmware 7.75+ scales R/B; camera-profile section 8). Open: S50 colour slopes (two IRCUT nights disagree), S50 Pro (needs a twilight series), S30, DSLRs (darktable noise profiles as a start, checked on the Canon 40D set): [#709](https://github.com/hd152/originstack/issues/709) | data | M |
| Wider-PSF fine-tuning of the network (decided not warranted; revisit only if a camera shows the rescale failing) | train | L |

## 2. Star removal and star handling

- ~~Brightest unsaturated stars keep a small core~~: fixed at inference 2026-11-01 (`remove_residual_cores`):
  bright `real_left` 0.12-0.20 -> 0.00-0.02 on the five held-out stacks, no retraining
  ([star-n2n runbook](star-n2n-runbook.md)).
- ~~Galaxy nuclei removed as stars; dark holes and discs, close pairs, blue squares in the starless
  picture~~: fixed at inference 2026-12-16 ([star-n2n runbook](star-n2n-runbook.md)).
- [#702](https://github.com/hd152/originstack/issues/702), star removal on other cameras: `--remove-stars-method nn` does not rescale to the trained star width
  as the NN denoiser does (`nn_denoise.scale_factor`). Stacks outside 2.3-5.2 px to score with
  `tools/eval_star_n2n.py`: a 4784x3194 Ha/RGB (1.7 px), a 1920x1080 duo-band (1.2 px), result_26400s
  (5.6 px), all under OtherCameras. Not measured yet. **code**, M.
- ~~Spikes and reflection rings of removed saturated stars~~: done 2026-12-16 (ring/lopsided-halo
  harmonics, crescent, fill noise; [star-n2n runbook](star-n2n-runbook.md)). Saturated stars in
  bright emission are still kept whole, rings and all.
- Stars below detection are not injected in training, so they stay. **train**, M. Not started: a star under the
  detection limit cannot be a donor (no clean stamp), and removing them risks eating faint real structure;
  the faint-kept check (0.93-0.96) is the guard against that.
- Star recolouring / per-star colour correction on the stretched image (Gaia colour is known).
  **code**, M.
- Galaxy nuclei removed as stars by `--remove-stars-method nn`: **done for catalogued galaxies**
  (2026-12-16, `src/gaia_dr4.py`). The Gaia DR4 galaxy candidates (filtered: still, not blue) are put back
  into `<stem>_starless.fits` from the star layer; Black Eye keeps 1.00 / 1.00 / 1.00 of its nucleus light
  within 3 / 12 / 25 px (was 0.12 / 0.34 / 0.57). The target's own nucleus is also kept by shape
  under `--galaxy-mode` (`star_n2n.keep_nuclei`: no catalogue needed, `--starless-process` included). Left open:
  other galaxies in the field that DR4 does not list. **code** / **train**, S.

## 3. Calibration and robustness

- Flat-less sessions: gradient + vignetting from a per-instrument map exists; extend the
  vignette-map library beyond Origin. **data**, M.
- [#713](https://github.com/hd152/originstack/issues/713): meridian-flip and field-rotation aware session splitting on non-Origin mounts. **code**, M.
- ~~The Gaia WCS refine failed on Stephan's Quintet 2025-10-30~~: done 2026-12-16. The scope was
  pointed 5.4 deg off its info.json solve (the stack solves at RA 345.13 Dec +32.32 with a 5 deg
  search; neither the Quintet nor NGC 7331 is in the frame, also in the Origin's own stack), so the
  0.6 deg refine could not match. An unrefined session solve is now checked against Gaia
  (`local_solve.header_wcs_agreement`, shift-tolerant) and dropped below 0.2
  (`pipeline._session_wcs_misses_stars`): 0.06 there, 0.40-1.00 on six correctly pointed stacks with
  the refine disabled. RGGB is not a clue: every session from firmware 1.2.5282 on reports RGGB, the
  Quintet's other 2025 nights predate it.
- Stephan's Quintet 2025-09-15 (26 frames) has every star trailed ~2:1 and stacks anyway; the local
  solver cannot match it even at 5 deg (its info.json solve is kept). Another real case for the
  ellipticity guard in section 1.

## 4. Quality and speed

- Phase 3 combine for very large sessions: measured on the 8-core laptop and, since 2026-11-09, on a
  16 GB laptop (300 lights: frame store compressed in Phase 1, aligned stack on disk, no out-of-memory;
  Phase 1 dropped to 2 workers when only 0.8 GB was free). What dominated the 380-430 s there (measured
  2026-11-10, 425 s run): the full-field extension (124 s, now 24 s: each frame read once) and the 21 GB
  aligned stack on disk, now held as 16-bit floats (10.5 GB: combine 82 -> 40 s; run 425 -> 300 s with
  both changes). Open: the remaining time is spread over Phase 1 (~60 s), alignment (~53 s), proper
  coadd (~47 s) and the combine (~40 s). **code**, S.
- ~~Elastic registration's warp penalty~~: done 2026-12-22 (`warp_field_lanczos3_into`, crate 0.73.0;
  [native-kernels](native-kernels.md)). Left on the slow path: `--drizzle-scale > 1` with a
  displacement field (`stacking._drizzle_one`: scipy quintic spline on full coordinate grids); the
  field could go into `drizzle_accumulate_lanczos3` the same way. **code**, S.
- Mottled sky after the learned denoiser / deconvolver on short stacks (found 2026-12-15, Black Eye
  2026-07-19, 25 x 25 s, Bortle 9). Switching Phase 4 steps off one at a time: only `nn` / `deconvolve`
  (either alone) turn the grain into 8-16 px blotches (blotch score, block-8 std over the white-noise
  expectation, in the JPEG's sky: 5.7 with the step, 1.5 without; every other step 5.5-5.8). Not the
  stretch: rendering with `noise_scale` 1 is blotchier. The stack already holds the blotch-scale noise:
  on the linear stack the block-mean std is 1.45 / 1.68 / 1.99 x white at 4 / 8 / 16 px; the network cuts
  the sky sigma 7.5x (224 -> 30 ADU) but the 8 px noise only ~2x, so what is left is mostly blotches.
  **Partly fixed 2026-12-18** (`nn_restore_gate`, default on): the 4 px low-frequency restore put most of
  the remaining 8 px noise back. On simulated stacks with the measured block ratios (scratch sims, not
  kept): plain denoiser 8 px sky error 2.35 ADU, without the restore 1.42, with the gated restore 1.64;
  preview 8 px mottle -34% (`--denoiser nn`), -28% (`--auto` galaxy blend 0.35), -18% (blend 0.75); deep
  stacks also smoother; star aperture flux and concentration unchanged; faint discs of 0.2-1.2 sigma peak keep
  80-119% of their light (98-120% before; 65-97% with no restore). The blotch *score* barely moves
  (the pixel noise drops with the blotches); it is the mottle's amplitude that falls. Still open:
  (a) where the excess at 16 px comes from -- more than debayer + warp correlation; candidates are
  calibration pattern not dithered out over 25 frames, and the proper coadd's weighting (compare the
  block ratios per frame, on the plain mean stack and with `--no-proper-coadd`); (b) the networks'
  own pass-through of 8-16 px noise (the deconvolver's is the larger: its gated output keeps 2.5 ADU at
  8 px against the denoiser's 1.6). A sky-adaptive deconvolver blend (denoiser only where the denoised
  image shows no light above the sky) cut blend 0.75's 8 px sky noise a further 22% in simulation, but
  took ~10% from a 0.2-sigma disc: not built. Re-check both on the real Black Eye session. **code**, M.
  **(a) answered 2026-12-22** ([research-2026-12](research-2026-12.md) #16): the random part of the blotch
  noise is demosaic correlation, the rest is faint stars; not calibration pattern, not the proper coadd.
  **(b) done 2026-12-23** (`nn_sky_smooth`, [research-2026-12](research-2026-12.md) #17). Left: the Black
  Eye re-check (its session is on the drive that failed 2026-12-22).
  **Real data 2026-12-18** (Black Eye unreadable on the USB drive; two 30-frame M45 mosaic tiles, 01 and
  16, 2026-12-13, `--auto` = reflection nebula, deconvolver blend 0.75; `bench_phase4` gate on vs
  `@nn_restore_gate=false`, plus an 8 px band-pass (8-32 px) mottle on the preview sky): mottle
  -37% / -25% (`--denoiser nn`), -28% / -21% (blend 0.35), -14% / -12% (blend 0.75), as simulated.
  Chroma blotch -30 to -66%, sky noise -16 to -23%, faint CNR +8 to +20%, star FWHM unchanged.
  Costs: faint star colour paler (`colour_slope_lin` -6 to -16% with the plain denoiser, -5% at 0.75)
  while Gaia agreement rises (`gaia_rho_lin` 0.855 -> 0.879, 0.757 -> 0.793): the restore was putting
  the stack's colour noise back; faint_dL -5 to -12%; `flatness` +10 to +14% with the plain denoiser
  only (not at 0.75): the next thing to look at if the gate is tuned. Before this, every `@flag=false`
  bench variant was a no-op (`bool("false")`), so earlier bool A/Bs measured nothing.
- `--gpu-coadd`: solved the mystery of the slow laptop GPU, not yet the speed. The RTX 3050 laptop ran its
  compute clock at 210 MHz of 2100 under the Windows "Balanced" plan; on Ultimate Performance it ran at
  800-1700 MHz and every stage dropped to GTX 1650 Ti speed (synthetic 48 frames: GPU 4.7 s vs CPU 8.3 s;
  Whirlpool combine 28.6 s vs ~32 s on the CPU). On the real session the GPU is now waiting for the host
  (device 14.8 s of the 28.6 s; 8.9 s waiting on frame reads and sky/noise, upload 30 ms per frame), so
  the gain is limited by reading the 21 GB disk-backed stack. Open: hide the read behind the GPU, and
  say in the docs/help that a laptop needs a high-performance power plan (done in the help text); a
  start-up self-check that falls back to the CPU when the GPU is clearly slow. See
  [gpu-coadd.md](gpu-coadd.md). **code**, M.
- Re-bench the whole pipeline against current Siril and PixInsight WBPP on the same data once per
  release; keep `bench_vs_siril.py` results in the compare page. **code**, S per release.
- GPU stays opt-in; revisit only if VRAM-bound workers go away. Low priority.
- ~~Nebula-filled frames: let the later sky steps and the stretch read the survey reference~~: **built
  2026-12-23** for `dbe_halpha_reference` / `dbe_dust_reference` ([research-2026-12](research-2026-12.md) #14).
  The scalar sky floor named here was innocent; the residual meshes, the final flatten, the edge-band
  step and the stretch's sky level and noise took the light. **2026-12-26:** part of the kept light was the
  map's; both now take only a quadratic for sky ([research-2026-12](research-2026-12.md) #20). Open: a deep
  reference image of each field would settle which of the kept light is real. **data**, S.
- ~~Eagle Nebula, 2026-08-25 ('Nebula' filter): green slab over the bottom third of the default picture~~: fixed
  2026-12-23. The sky climbs ~25% down the frame (the frames' gradients differ by 2300 ADU, so it is
  sky), and DBE's diffuse-emission mask kept the bright half as nebula. `background._steep_sky_ramp`
  switches that mask off when a plane explains the frame and spans over 15% of the sky level. Of 68 linear
  stacks on disk (some are the same field) it acts on that one and on M24, whose picture hardly changes. Limits:
  a nebula about as bright as the sky hides the ramp, and faint light filling such a frame is protected only
  by its red colour (`dbe_halpha_mask`). That colour mask leaves a faint dark patch at the Eagle's right edge:
  the 'Nebula' filter passes OIII only, so its red channel says nothing there. **code**, S.
- The colour-mask version of the first item (rejected):
  Measured 2026-12-04 on eight nebula stacks (Eagle, Horsehead, NGC 2244, Flaming Star, Rosette, Lagoon,
  Orion, Omega; `tools/bench_phase4.py`, each with its own settings and with `dbe_halpha_mask` on): a
  sky floor that leaves out the H-alpha excess mask, and a final neutralise that uses the same mask and
  DBE's diffuse threshold (commit 12608dd, tag `archive/cursor-preview-hdr-and-halpha-sky`, not merged), did not help: Lagoon, Eagle, Rosette and Orion
  look the same or a little dimmer, Horsehead lost much of IC 434's red, and sky flatness / blotch got
  worse on Rosette (+16% / +38%) and NGC 2244. Only the mask path was measured; the survey reference
  path (`dbe_halpha_reference`) was not.
- Broadband reference-survey gradient correction (PixInsight MARS / MultiscaleGradientCorrection style):
  extends the H-alpha reference to every target. Blocked on a linear, background-preserving all-sky
  survey we may use: DSS2 Red explains only 37-50% of a stack's large-scale light, Mellinger is JPEG,
  Pan-STARRS is sky-subtracted, MARS DR2 is PixInsight-only ([research-2026-12](research-2026-12.md)).
  2026-12-19: candidate found, not tested: the Northern Sky Narrowband Survey (~10", H-alpha, OIII,
  SII and a star-subtracted continuum, dec >= -16 deg, HiPS), which Seti Astro Suite Pro's SRGC
  already uses the same way. Reported CC BY-NC-SA, so only as an optional run-time download; copy
  SRGC's shared sample points and "reference share" report ([research-2026-12](research-2026-12.md) #15).
  **Built 2026-12-26** as the opt-in `dbe_narrowband_reference` ([research-2026-12](research-2026-12.md) #20), with only
  a quadratic taken for sky, so the glow stays the picture's own: the whole Rosette from 18 minutes. Open: the
  author's permission before the app offers it as a switch or `--auto` uses it; the continuum's scale from the
  field's stars. **code**, S.
- Dust-map term in the H-alpha reference fit (`channel = a * H-alpha + d * dust + quadratic`, IRIS
  100 um) for reflection nebulae and cirrus. The map carries usable shape on every nebula sample
  (0.63-0.84 beyond a quadratic, Pleiades and Flaming Star included) and the Horsehead sample follows it
  where the H-alpha map fails ([research-2026-12](research-2026-12.md) #14). 2026-12-20: one raw sub of
  each fell short of the 0.30 red gate (Flaming Star R +0.28, its glow on the dust peak where the
  H-alpha map is too smooth to help; Pleiades R +0.11), too noisy and unflattened to decide.
  **Gate passed 2026-12-23** ([research-2026-12](research-2026-12.md) #14): red +0.54 / +0.29 on two
  Pleiades nights and +0.61 on Flaming Star, all with a positive scale; the two Pleiades nights give the
  same dust scale within ~25% once their ISO is taken out. **Built 2026-12-23** as the opt-in
  `dbe_dust_reference`: two-night mismatch 1.00 -> 0.72 (Pleiades), 0.54 -> 0.21 (Horsehead, both maps),
  no gain on NGC 2244. Open: a second broadband Flaming Star night, and whether the faint brown
  patches it leaves in the Horsehead picture are real, before `--auto` uses it. **data**, S.
- ~~Plane plus a per-instrument template instead of DBE on nebula targets~~: measured 2026-12-22 on 14 two-night
  targets with a map learned from 123 real sessions ([research-2026-12](research-2026-12.md) #15). The learned
  vignette map works (every night checked is flatter) and stays on by default. `--bg-method plane` stays opt-in:
  better than DBE on Pleiades, Horsehead and Eagle, twice as bad on NGC 2244, worse on most small targets.
  Andromeda (9 nights, 36 pairs, 2026-12-22): the plane agrees twice as well as DBE and keeps the disc DBE
  takes, so `--auto` now uses it for a galaxy that runs off the frame (`background.galaxy_runs_off_frame`).
  Checked 2026-12-23 on Origin nights of Triangulum (5) and Sculptor (5): it stays on DBE there, which
  scores better than the plane on 7 of 8 pairs. Open: one galaxy on the "yes" side and one camera; check it
  on a Seestar or DWARF session of Andromeda, Triangulum or NGC 253 ([#705](https://github.com/hd152/originstack/issues/705)). **data**, S.
- Multi-night merge against the median gradient (`merge._sky_offset_surface` maps every night onto the
  deepest one, keeping its gradient). Check the parallactic-angle spread between nights first.
  **code**, S.
- Off-target sky frames for frame-filling targets: a few minutes on blank sky at the same altitude
  measure the sensor-fixed gradient with no nebula in it. Needs a capture step and a session to test.
  **data**, M.
- ~~Per-session SURE fine-tuning~~: dropped 2026-12-05; even fine-tuning on the session's own N2N pairs
  takes only 3-5% of the denoiser's residual error ([research-2026-12](research-2026-12.md) section 3).
- ~~Diffusion-posterior deconvolution as an evaluation reference~~: dropped 2026-12-05; survey truth
  covers 99% of the sessions directly ([research-2026-12](research-2026-12.md) section 4).
- Survey-anchored restoration: the field's own Pan-STARRS image as a run-time prior, kept consistent with
  the stack by a change gate. Measured: the prior is 2.3x closer to SDSS truth than v4 on held-out Sunflower
  (stars at truth width), and the gate keeps 90-96% of injected 5-15 sigma transients; the simple fusions
  failed at bright stars and cores. Learned fusion v2 beats v4 on four of five held-out fields but follows
  the prior's per-field quality (Spearman 0.95) and loses where the prior is poor (Sculptor); no run-time
  measure of that quality found yet ([survey-fusion-runbook](survey-fusion-runbook.md), 2026-12-04).
  2026-12-15: an odd/even split-stack test found none either (Spearman -0.28), and showed the survey
  truth itself disagrees with Origin data beyond noise on galaxies (chi^2 up to 2.4 vs v4.1's 1.04),
  so part of the fusion's wins is a survey look. Decision 2026-12-15 (owner): ship it as an opt-in,
  disclosed option, v4.1 stays the default. **code**, L.
- OIII-aware luminance for FILTER = 'Nebula' sessions (the filter passes OIII only): G + 0.3 B instead of
  0.299/0.587/0.114, +5-8% SNR at 4-8 px on Lagoon. Checked 2026-12-10: Eagle repeats it (+8% / +4%
  at 4 / 8 px); Ring 2025 is not OIII-only (R/G 0.138) and gains nothing, a sky R/G < 0.06 gate leaves
  it alone. Not started: the weights live in ~20 modules plus the denoisers' YCbCr and the native
  kernel ([research-2026-12](research-2026-12.md) section 7). **code**, M.
- ~~Spatially varying deconvolution (MultiWienerNet, Yanny et al., Optica 2022)~~: not worth building. The
  width-conditioned deconvolver (2026-12-05) gave the network the measured local star width and did not
  flatten the left-right gradient any more than its control; MultiWienerNet would get the same
  information. What is left is a look decision (sharpen the wide side less), not missing information
  ([nn-deconv-runbook](nn-deconv-runbook.md)).
- ~~Training pairs from a physical IMX178 noise model~~: measured 2026-12-04, not worth it. Stack noise is
  Gaussian, uniform and free of fixed pattern; the sensor's own structure averages away
  ([stack-noise](stack-noise.md)). The denoiser's sigma-clipped training pairs do not match the proper
  coadd it runs on, but the cost is ~1% of the input noise variance on five held-out sessions: no retrain.
- ~~Deconvolution conditioned on the measured PSF (unrolled plug-and-play ADMM, Li & Alexander, MNRAS
  Letters 2023)~~: dropped 2026-12-15; ties v4.1 on error, wider stars, 5x slower, and the measured
  PSF does not help at changed pixel scales ([nn-deconv-runbook](nn-deconv-runbook.md)).
- ~~Learned multi-frame merging (Deep Burst SR)~~: dropped 2026-12-05; at the measured 2.6-6.5 px frame
  FWHM almost no signal aliases ([research-2026-12](research-2026-12.md) section 4b).

## 5. Desktop app and ease of use

- [#670](https://github.com/hd152/originstack/issues/670): verify the Linux and macOS desktop builds on real machines, each release. **users**, S.
- ~~`--from-stack` drops `--export` when the stack's saved `_config.toml` is present~~: fixed 2026-12-15 (PR #423).

## 6. Science outputs

- Photometry gain: the Origin178, the Seestar S50 (GAIN 80) and the Origin Mark II (`Origin678C`, ISO 1000
  from 16 sessions, ISO 500 from two, ISO 200 from one twilight series; 2026-12-21) have measured profiles;
  other cameras use the gain measured on the session's own lights (needs a bias) or the header's. Still open:
  S50 Pro, S30, the Mark II's colour slopes (star fields are on the maintainer's drive), and DSLRs ([#709](https://github.com/hd152/originstack/issues/709)).
  **data**, M.
- ~~Transient detection against a catalogue~~: done 2026-12-15 (`transient_crossmatch.py`: SkyBoT, VSX and
  Gaia labels per candidate; advisory, nothing is dropped).
- Astrometric report for asteroid / comet sessions: `--field-check` writes an MPC ADES (PSV) file with
  `--mpc-observer` (PR #409, merged 2026-12-15): per track up to three positions measured on stacks
  along its motion (note K), mid-exposure times, per-position uncertainties (centroid + the field's
  Gaia scatter), Gaia G magnitudes, telescope from the camera profile. Passes the IAU ADES tools
  (`psvtoxml` + `valsubmit`). Checked on real asteroids 2026-12-24: the blind search
  linked none of seven (V 15-16), so known ones are now stacked along SkyBoT's paths (`known_asteroids.py`,
  [module-notes](module-notes.md#known-asteroids-along-their-predicted-paths-2026-12-24)): four of seven,
  0.3-0.8" from JPL. Not yet tried on the MPC (needs an observatory code: 10 numbered NEOs > mag 16 on two
  nights), and no near-Earth asteroid measured yet. The observatory-code request (`mpc_report.py`, desktop
  guide `mpc_dialog.py`, 2026-12-24) gathers both nights of ten numbered NEAs into one `XXX`
  submission with the site line; its file passes the ADES tools, tried on made-up positions only.
  Open: DWARF's end-of-exposure `DATE-OBS`. **code**, M.
- Synthetic tracking (`--synthetic-tracking`, opt-in, 2026-12-25, [research-2026-12](research-2026-12.md) #19): a
  blind search that adds frames along trial velocities, for movers below single-frame detection. Simulated only:
  half found at ~1.1 sigma a frame, none falsely on 12 empty sessions. Open ([#712](https://github.com/hd152/originstack/issues/712)): run it on the asteroid sessions of
  module-notes (Eyes Galaxies, Pleiades x2, Sombrero), hierarchical sums for long sessions, a Rust kernel.
  **data**, S; **code**, M.
- Comet measurements (`--comet-measure`, with an MPC position report) and every double star of the field
  (`--double-star all`): built 2026-12-25 ([comet-and-double-stars](comet-and-double-stars.md)). Open: a faint comet and
  one outside the Milky Way, the report on real data, a pair-rich field with short exposures. **data**, S.

- Star spectra from grating frames (PR #574, experimental, [star-spectrum](star-spectrum.md)): raw frames from a
  real grating are needed before the label can go ([#708](https://github.com/hd152/originstack/issues/708); **users**, S). Then: naming lines by clicking in the window,
  flats, flux calibration. **code**, M.

## 7. Project and community

- Pin the sample session and the website's "other cameras" page as the first thing a new user sees; track
  downloads (`tools/download_stats.py`) per release. 14-day traffic was ~230 unique visitors and ~14
  downloads per release, so the funnel, not features, is the bottleneck.
- Ask on Cloudy Nights / Seestar groups for volunteer test stacks (DSLR, ZWO, trailed) -- this unblocks most
  of section 1 and is the highest-value, lowest-effort item. What is wanted: [#705](https://github.com/hd152/originstack/issues/705), [#706](https://github.com/hd152/originstack/issues/706), [#707](https://github.com/hd152/originstack/issues/707), [#708](https://github.com/hd152/originstack/issues/708).
- [#671](https://github.com/hd152/originstack/issues/671): native speakers to review the 8 machine-drafted translations. **users**, S each.
- Code-signing for the Windows installer to remove the SmartScreen warning: not pursued. SignPath was
  dropped on 2026-12-16 and its steps removed from `release.yml`; releases ship unsigned
  (`CODE_SIGNING_POLICY.md`).

## 8. Gaps against other stackers

From a survey of about 120 stacking programs on 2026-12-23 (deep-sky, planetary, smart-scope apps,
phone and browser tools, GitHub projects). Only PhotonForge (GitHub `pietini69/photonforge`, 5 stars)
also claims Celestron Origin raw sessions ("Origin RASA"); Astro Pixel Processor reads only the
Origin's `FinalStackedMaster.tiff`. The gaps below are where other tools are ahead. Competitor facts
come from each project's own page that day and were not re-tested here.

| Item | Needs | Size |
|---|---|---|
| ~~**MP4 / MOV input for the lucky-imaging stacker**~~: done 2026-12-25 (`src/io_video.py`, PyAV as an optional dependency). Open ([#707](https://github.com/hd152/originstack/issues/707)): try it on a real phone clip and a real Seestar MP4 | data | S |
| **Test the planetary stacker on real video.** Done 2026-12-25 for multi-point alignment and the Moon as a surface ([planetary-test-data](planetary-test-data.md)). Open ([#707](https://github.com/hd152/originstack/issues/707)): derotation, the Sun, and a Seestar RAW AVI (`--video-bayer`) | data | S each |
| ~~**Sharpening sliders for planetary, lunar and solar stacks**~~: done 2026-12-25 ([finish-editor](finish-editor.md)): the *Finish* tab opens on a planetary stack, with a *Sharpening* slider over the three detail sizes. Open: compare them with RegiStax's six layers on real video | data | S |
| [#710](https://github.com/hd152/originstack/issues/710): **crop, rotate and masks in the editor.** Together with arithmetic between images, the reasons left to open a finished picture in another program | code | M |
| **Drizzle in the lucky-imaging stacker** (AutoStakkert! and Eise.app offer 1.5x/2x for undersampled planetary video). Measure on real video first: it helps only when the image scale is undersampled | code | M |
| [#706](https://github.com/hd152/originstack/issues/706): **Vaonis Vespera and Unistellar raw frames.** Stellina is tested (PR #396); StackingWizard reads both of the others | data | S each |
| **Celestron Origin as the headline.** No other stacker found treats Origin raw sessions as a first-class input (PhotonForge's claim is untested). Say so plainly on the home and compare pages, and keep `docs/compare.html` current against StackingWizard, COSMO and Seti Astro Suite Pro, the closest rivals in Dec 2026 | code | S |
| **Be where smart-scope owners are pointed.** Forums and vendor help pages send Seestar owners to Siril's Seestar script or StackingWizard, and DWARFLAB recommends PixInsight or Siril; OriginStack has 3 GitHub stars against 131 for Seti Astro Suite Pro and 1,152 for DeepSkyStacker. Ask for listings (AlternativeTo, Siril's smart-telescope tutorial list, vendor help pages) and reuse section 7's sample-session funnel | users | S |
| ~~**Phone or browser version.**~~ Browser version done 2026-12-23 (PR #559, `docs/stack-in-browser.html`, [browser](browser.md)); an Android app on the same engine was first built 2026-12-23 and released with 2.40.0, as an APK attached to the GitHub release by hand; it is not on Google Play yet ([android](android.md)). PixAstro (Android), AstroStacker (iOS), Eise.app and Star Trail Stacker were the comparison | done | - |
| **Camera and mount control.** Live stacking works on a folder another program fills (PR #401); SharpCap, KStars/Ekos, N.I.N.A., OpenLiveStacker and ASIAIR drive the camera. Out of scope unless users ask: an INDI/ASCOM/Alpaca client is its own project. A cheaper step is a documented N.I.N.A./SharpCap/Ekos output-folder setup for live stacking: [#704](https://github.com/hd152/originstack/issues/704) | code | S (docs) / L (control) |
| **Import straight from the telescope.** OriginStack has no network import (no FTP or SMB client); the phone apps need no computer. Let the user pick the telescope as the input and copy new frames read-only, never deleting anything on the scope; start with a docs page on pointing the input folder at the scope's share ([#703](https://github.com/hd152/originstack/issues/703)). Seestar's tutorial describes Wi-Fi transfer in Station Mode; Celestron firmware 1.2.5171 added the Calibration directory to the Origin's FTP server. Vendors change firmware without notice (from the 2026-12-15 outside review) | code | M-L |
| [#711](https://github.com/hd152/originstack/issues/711): **publish a colour comparison against SPCC.** A measurement on the compare page, not a feature: SPCC-style calibration inside OriginStack is on the tried-and-reverted list (from the 2026-12-15 outside review) | data | S-M |

## 9. Total solar eclipse of 2027-08-02

`originstack.py eclipse` merges, aligns and finishes photos of totality ([eclipse](eclipse.md), issue [#650](https://github.com/hd152/originstack/issues/650)). Aim: tested by
May 2027.

| Item | Needs | Size |
|---|---|---|
| More real bracket sets, above all with exposures of 1/1000 s and less and from other cameras, with the photographers' permission. Prominences, the innermost and the outer corona are untested on real photos | data, users | M |
| The whole real session with the filters, compared with LASCO C2 | code | S |
| The Sun's centre when the photos cover one end of totality: 0.03 of a radius off, seen as one lighter side; from the time and side of the diamond ring | code | S |
| Change the look without merging again | code | S |

## Done (do not propose again)

- Release 2.20 and later (VERSION is 2.40.0); the changelog entry is kept per release.
- `samples.yml` run by hand (2026-12-13) and re-baselined (PR #394); the weekly run passes.
- Other cameras (merged 2026-12-11 to 12-14): DSLR RAW in camera units with EXIF exposure/ISO and Siril-style
  `lights/` folders (PR #397); bright sensor-edge rows kept out of the master blur, plate-scale search
  when frames carry no optics (PR #399); hot pixels removed from star matching, per session (PR
  #399/#403); Stellina pointing from the target name via Sesame (PR #396); DWARF mini profile and
  calibration library (PR #383/#384).
- Elastic registration and local normalization decided per run (PR #400/#402).
- Desktop app: live stacking at the telescope (PR #401).
- `--photometry`, `--field-check` and `--annotate` run on a non-Origin session without `--plate-solve`,
  on the first sub's solve mapped to the stack (`pipeline._stack_wcs_in_header`, 2026-12-18).
- `--field-check` skips itself when the WCS misses the stars (PR #410).
- Calibrated per-pixel uncertainty of the learned deconvolution (`--nn-uncertainty`, PR #350, conformal
  intervals calibrated on SDSS / Legacy Surveys truth).
- Narrowband SHO/HOO end to end, the SHO green cast and the dim frame-filling Ha (2026-12-05/06).
- `--elastic-registration` judges the residual gate after the displacement field (2026-12-10).
- Stretch editor temperature slider (2026-12-09, PR #380).
- Desktop app: copy diagnostics (Help > Report a problem), drag-and-drop a folder, recent folders, a camera
  note for unprofiled cameras, per-frame rejection reasons in the frame graph (`--frame-report`),
  before/after of one Phase 4 step, the learned-sharpening strength field (`--nn-deconv-blend`), a one-click
  "add earlier stacks of this target" checkbox (`previous_stacks.py`), the first-run camera question
  (`camera_choice.py`, 2026-12-13: Setup tips and Origin-only options only, never a run setting).
- Mixed binning / frame shape / gain / camera in one folder: split into groups
  (`frame_discovery.differing_settings`); a mismatched master is cropped or dropped with a message
  (`cli._plan_master_crop`, `_drop_mismatched_masters`).
- Stars within ~30 px of the frame edge: the learned deconvolver reflect-pads before detection.
- AAVSO export of the photometry time series (`aavso_report.py`).
- Performance budget in CI (`tools/perf_budget.py`); weekly sample-session regression workflow.
- Catalogue prefetch during Phases 1-3 (`prefetch.py`).
- Tried and dropped: Lanczos warp two-pixel interleave, CPU/GPU frame split of the proper coadd.
- Research round 2026-11-10 ([research-2026-11.md](research-2026-11.md)): full-field reads each frame once;
  16-bit aligned stack; proper coadd PSF-spectrum floor (reproducible with wide stars);
  survey H-alpha reference for DBE (opt-in); dropped after measuring: NN U-Net on wgpu, more of the dark's
  pixel pattern, a multi-exposure denoiser, `--stream` for low memory, 3 x 2^k GPU FFT planes (joint
  multi-frame restoration (ImageMM) was dropped here on an argument, then measured and shipped as
  the opt-in `--imagemm`: research-2026-12.md #13).
- Background research 2026-12-19 ([research-2026-12.md](research-2026-12.md) #14-15): dropped after
  measuring: gradient from sky-level regression (the gradient does not scale with the sky), one-sided
  (asymmetric) weights in DBE's fit (no measurable effect), a global quadratic background (eats a broad
  nebula as DBE does). Interpolator swaps (RBF, splines, kriging, GP) not retried: the 2026-10-23 sweeps
  already showed the interpolator is not the limit.
- Research round 2026-12-03 ([research-2026-12.md](research-2026-12.md)): dropped after measuring:
  sensor-curve (SPCC-style) and reddening-aware colour calibration (dust reddens IMX178 colours along
  the temperature sequence; real stacks agree within estimator noise); flickering-pixel (telegraph)
  weights (<= 0.3% of frame variance); per-tile transparency weights (gradients at the noise floor on six
  sessions); dual-band H-alpha/OIII unmixing (the 'Nebula' filter passes OIII only).
- Proper coadd ripples around bright stars (2026-12-08, PR #373): the matched filter has about unit gain
  where the fitted Moffat has no power, so very bright cores rang (cross-shaped streaks 50-60 px out at
  12 px FWHM; none at 6 px), and merged stacks inherited them. Cores above 100 noise sigmas now keep the
  normal stack's profile (`proper_coadd.suppress_core_ringing`). Tried and dropped: a hard or tapered
  PSF-kernel edge (a taper made concentric rings), `proper_merge`, local contrast, DBE as the cause.
  Open: not run through `tools/check_samples.py` (sample sessions not on the laptop); an old many-night
  stack must be re-stacked night by night to lose the ripples.
