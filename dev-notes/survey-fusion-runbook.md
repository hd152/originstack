# Survey fusion: a network that restores a stack with the field's own survey image (2026-12)

Started 2026-12-03 from research-2026-12.md section 8: the Pan-STARRS image of the same field,
used alone as a prior, was 2.3x closer to an independent truth (SDSS) than v4 on held-out Sunflower,
with stars at the truth's width; hand-built fusions failed at bright stars and galaxy cores. This
trains the fusion instead. Opt-in, disclosed in the output, PS1 sky only (dec > -30).

## Data

- **Stacks**: linear `RAWSTACK` stacks with a refined WCS, high galactic latitude (|b| > 20 deg:
  SDSS and Legacy avoid the plane, so nebula fields cannot be scored; v1 is for galaxies and
  clusters). Held out (never trained on): Sunflower, Sculptor and the five v4 hold-outs.
- **Prior**: PS1 DR1 g, r, i stacks through STScI fitscut with server-side binning
  (`output_size`, an exact block mean: 4 x 4 -> 1"/px, checked against the full-resolution cutout,
  correlation 1.000, sums equal). 5-9 s per band and skycell instead of 124 s at full resolution;
  this is also what makes a run-time fetch possible.
- **Target**: SDSS DR9 g, r, i (CDS hips2fits); Legacy DR10 (DECam) where SDSS is empty and
  dec < +32. Independent of the prior. Both mapped to Origin colour and the v4 target (FWHM 2 px,
  scales above 16 px from the stack) by `gen_survey_pairs.make_target`.
- **Masks**: target pixels near stars saturated in either survey or in the stack are left out of
  the loss (SDSS saturates near r 14, PS1 near 13; section 8's errors sat there).

## Training (torch, RTX 3050 4 GB)

- Input: stack (3) + prior (3), each in the stack's noise units after removing scales above 16 px.
- Output: correction added to the prior.
- Augmentation that teaches honesty: point sources injected into stack and target but not the prior
  (transients, 3-20 sigma); stars erased from the prior but kept in stack and target; prior colour
  and scale jitter (5%), sub-pixel prior offsets (0.2 px).
- Loss: target-noise-weighted L2, masks above.

## Gates (eval_survey_prior.py on held-out crops, SDSS truth)

1. Away from bright stars: error within 20% of the prior alone.
2. At bright stars and cores: error below the prior alone and below v4.
3. Injected point sources (8 sigma) recovered >= 0.9 of their flux; stars erased from the prior >= 0.9.
4. Invented peaks per Mpx <= v4's.

Pilot first (existing stacks, ~50 crops, ~1 h training); the full set only if the pilot passes 3 and
moves toward 1-2.

## Log

- 2026-12-03: plan; fitscut binning measured. Binned PS1 prior on a held-out Sunflower crop against
  SDSS: error 0.15 (stack 1.0) away from the brightest pixels, stars 0.97x the truth's width.
  `tools/gen_fusion_pairs.py` ~150 s per 512 px crop. 86 sessions at |b| > 20, dec > -29, Clear
  filter; at most 3 per target -> 38 training and 8 held-out sessions (Sunflower, Sculptor,
  Pleiades), `tools/run_fusion_data.py` into `C:/nn_work/fusion` (~15 h: stacking + crops).
  `tools/train_survey_fusion.py`: bank, train (torch), export; smoke test on 3 M33 crops: 500 steps
  in 1.6 min on the RTX 3050, torch vs `nn_denoise.forward` max relative difference 3.6e-7.
- 2026-12-03 (afternoon): 42 sessions stacked in 2 h 45 min (2-5 min each, Sculptor's 532 frames
  20 min); cropping waits on the survey servers (15-27 min per session), so four croppers run in
  parallel. **Pilot**: 192 patches from 12 crops of two stacks (3IATLAS, Andromeda), 3000 steps
  (6 min), scored on 27 held-out crops (`eval_survey_prior.py eval --fusion`, medians):

  | field (truth) | method | error | sky | signal | width | invented/Mpx | 8-sigma transient | erased star |
  |---|---|---|---|---|---|---|---|---|
  | Sunflower (SDSS9), 12 crops | v4 | 1.06 | 0.20 | 1.35 | 1.28 | 739 | 0.83 | 0.89 |
  | | prior | 0.63 | 0.11 | 0.81 | 0.97 | 249 | 0 | 0 |
  | | fusion | **0.54** | 0.09 | 0.69 | 1.01 | 279 | 1.00 | 0.95 |
  | Sculptor (Legacy DR10), 15 crops | v4 | **1.22** | 0.27 | 1.46 | 1.10 | 425 | 0.88 | 1.01 |
  | | prior | 1.95 | 0.36 | 2.46 | 0.88 | 195 | 0 | 0 |
  | | fusion | 1.50 | 0.37 | 1.80 | 0.91 | 187 | 1.10 | 0.63 |

  On the SDSS field the pilot passes all four gates (better than the prior everywhere, transients
  and erased stars recovered, fewer invented peaks than v4). At dec -25 against Legacy (DECam) the
  prior itself is worse than v4 on 14 of 15 crops (its sky error 3x Sunflower's: PS1 is shallower
  that far south, and the truth is a different survey), and the fusion inherits it: it beats the
  prior but not v4, and recovers erased stars at 0.63. Changes for the full run: stars erased from
  the prior in 50% of patches, 1-3 at a time, down to 5 sigma (was one star > 10 sigma in 30%);
  `eval_survey_prior.py` scores a declined fusion (too few stars to scale the prior) as the
  unchanged stack. Open question for v1: the network has no direct measure of how good the prior is
  where it is; a per-field prior-noise input, or a dec limit, if Sculptor stays behind v4.
- 2026-12-03 (evening): **v1** (`C:/nn_work/fusion/model_v1.npz`): 211 crops from 35 training
  stacks (M75 has no truth; 11 crops skipped), 2685 train / 479 validation patches (5 validation
  stacks), 15000 steps in 100 min; validation 0.0252 against 0.0399 for the prior alone (flat from
  step ~13000). Held out, medians:

  | field (truth) | method | error | sky | signal | width | invented/Mpx | transient 5/8/15 sigma | erased star |
  |---|---|---|---|---|---|---|---|---|
  | Sunflower (SDSS9), 12 crops | v4 | 1.06 | 0.20 | 1.35 | 1.28 | 739 | 0.88/0.83/0.77 | 0.89 |
  | | prior | 0.63 | 0.11 | 0.81 | 0.97 | 249 | 0 | 0 |
  | | pilot | 0.54 | 0.09 | 0.69 | 1.01 | 279 | 1.02/1.00/1.00 | 0.95 |
  | | **v1** | 0.58 | 0.10 | 0.75 | 0.96 | 291 | 0.87/0.91/0.93 | 0.92 |
  | Sculptor (Legacy DR10), 15 crops | v4 | **1.22** | 0.27 | 1.46 | 1.10 | 425 | 0.93/0.88/0.82 | 1.01 |
  | | prior | 1.95 | 0.36 | 2.46 | 0.88 | 195 | 0 | 0 |
  | | pilot | 1.50 | 0.37 | 1.80 | 0.91 | 187 | 1.12/1.10/1.02 | 0.63 |
  | | **v1** | 1.74 | 0.37 | 2.15 | 0.87 | 218 | 0.92/0.90/0.89 | 0.71 |

  Gates on Sunflower: all four pass (error 0.58 within 20% of the prior and 45% below v4, beats v4
  on 10 of 12 crops and the prior on 12; 8-sigma transients 0.91, erased stars 0.92; 291 invented
  peaks per Mpx against v4's 739). On Sculptor it beats the prior on every crop but v4 on 1 of 15,
  and erased stars come back at 0.71: gates 2 and 3 fail. The fusion is as good as its prior, and
  at dec -25 the PS1 prior is worse than v4. v1 against the pilot: the pilot's transients overshot
  (1.10 on Sculptor), v1's are unbiased; its error is slightly higher, the cost of trusting the
  prior less. Next: tell the network how good the prior is (PS1 depth / noise per field as an
  input), or limit the feature by declination; a third held-out field between dec -25 and +42 is
  needed to place such a limit, and an SDSS-scored southern field to separate PS1 depth from the
  truth-survey change.
- 2026-12-03 (night): **v2** (`model_v2.npz`): prior-noise input channel (`prior_quality`, 7 inputs)
  and degraded-prior augmentation (noise 0-0.6 stack sigma in half the patches), stars erased from the
  prior in 50% of patches (1-3, > 5 sigma); Sombrero, Antennae and Cetus A moved to held out
  (`heldout2`), 195 training crops, 15000 steps in 57 min. Held out, medians:

  | field (dec, truth) | v4 | prior | v1 | **v2** | v2 beats v4 | v2 8-sigma transient | v2 erased star | v2 / v4 invented per Mpx |
  |---|---|---|---|---|---|---|---|---|
  | Sunflower (+42, SDSS9), 12 | 1.06 | 0.63 | 0.58 | **0.50** | 10/12 | 0.91 | 1.00 | 237 / 739 |
  | Cetus A (-1, SDSS9), 5 | 1.01 | 0.54 | - | **0.47** | 5/5 | 0.89 | 1.09 | 190 / 1063 |
  | Sombrero (-12, mostly Legacy), 5 | 2.33 | 0.66 | - | 0.67 | 4/5 | 0.82 | 1.41 | 127 / 688 |
  | Antennae (-19, Legacy), 6 | 2.12 | 1.82 | - | **1.32** | 5/6 | 0.82 | 1.13 | 471 / 388 |
  | Sculptor (-25, Legacy), 15 | **1.22** | 1.95 | 1.74 | 1.45 | 6/15 | 0.93 | 0.76 | 187 / 425 |

  (v1 trained on the three new fields, so it is not scored there.) Declination is not the cause of
  Sculptor's failure: Antennae at -19 against the same truth survey is 38% below v4. Sculptor's sky
  error is lower than Antennae's; its error sits in the galaxy, a large dusty edge-on disk filling most
  crops, so the likely limit is the kind of field, not the sky position (one such galaxy held out: a
  hypothesis). Gate 3 on the southern fields: transients 0.82-0.89 (v4 0.68-0.85 on the same fields,
  so part of it is the measurement); Sombrero's erased stars overshoot (1.41; v4 1.53). Gate 4 fails
  on Antennae only.
- 2026-12-03 (night): **calibrated uncertainty** (`tools/eval_uncertainty.py`; conformal, Angelopoulos
  et al. 2022): interval `out +- lambda * s` on the fine-scale luminance, `s` from run-time quantities
  (smoothed squared change from the stack, departure from the prior, signal); per-image guarantee:
  with probability >= 90%, >= 90% of a new image's pixels covered. v4: weights tuned on 89 training
  crops, lambda on 93 others (16 stacks each), tested on the 43 held-out crops: 93% of images reach
  90% coverage with either map; the adaptive map (change from the stack only) is 13% narrower
  (half-width 0.95 vs 1.09 sigma); every field holds (worst crop 0.87, Sculptor). Fusion v2: weights
  tuned on its 29 validation crops. Calibrated on the three new fields, tested on Sunflower +
  Sculptor: 85% of images reach 90% (below target): the misses are Sculptor crops (worst 0.75), a
  field the calibration set does not represent, so the map does not flag the failure there.
  Calibrated on Sunflower + Sculptor, tested on the new fields: 100%, with a constant half-width of
  5.57 sigma (set by Sculptor's core crop) against 1.63 sigma adaptive: the fusion needs the adaptive
  map. Its best weights sit at the grid's edge (change and prior departure 3.0): widen the grid.
- 2026-12-04: **why Sculptor fails, and whether a run can tell.** Per crop over the 43 held-out crops,
  the fusion's error relative to v4 follows the Pan-STARRS prior's own error relative to v4 (Spearman
  0.95): the fusion wins on all 22 crops where the prior beats v4 and on 8 of the other 21. Sculptor's
  prior is worse than v4 (median ratio 1.35; the other fields 0.35-0.89), so the fusion trusts a bad
  prior. The "galaxy fills the crop" hypothesis is wrong: extended light above 3 sigma covers <= 2%
  of every held-out crop, and the light's level does not predict the loss (Spearman -0.09). Nothing a
  run has predicts the prior's quality either: the stack-prior disagreement at matched resolution
  (Gaussian 1-3 px) is dominated by the stack's noise (Spearman -0.13 to -0.16; a gate on it keeps the
  same 8 losses and drops 8-16 wins), and the prior's sky noise is the same on Antennae (fusion wins)
  and Sculptor (0.06 stack sigma). So the fusion is limited by a per-field prior quality that a run
  cannot measure; until one is found (a second survey to cross-check, PS1 per-field seeing/depth
  metadata), it cannot ship as a default, and its uncertainty map under-covers on exactly those fields.
  Widened uncertainty grid (signal weight up to 3, change and prior-departure up to 30): the tune set
  picks prior departure 30, and calibrated on Sunflower + Sculptor the half-width becomes 5.36 sigma
  (1.63 with the old grid); the reverse direction stays at 85%. Kept the old grid: the edge optimum was
  the tune set's, not a real one.
- 2026-12-04 (later): **PS1 metadata as the prior-quality measure.** The r-band stack-cutout header has no
  seeing keyword but lists each input's airmass (`AIR_nnnn`), zero point and scale (`SCL_nnnn`, 0 = not
  used). Over the 43 held-out crops: mean input airmass vs prior/v4 Spearman +0.53 (vs fusion/v4 +0.51);
  inputs used -0.18; PS1 star FWHM measured in the cutout -0.08; PS1/Origin FWHM ratio +0.41. Per
  field (median): Sculptor airmass 1.48, the others 1.14-1.32, and Sculptor is the only field whose
  prior is worse than v4. Every training field is northern (low-airmass PS1), so the network never saw
  a prior taken low in Hawaii's sky. Consistent, but it rests on one field: the other southern stacks
  (Messier 75, dec -22) have no truth survey, and Messier 22 is not stacked. A guard "decline when the
  PS1 inputs' mean airmass > 1.4" (about dec < -20) is the candidate rule; it would need a second
  low-elevation field with truth to confirm before the fusion ships.
- 2026-12-08 (airmass guard rejected): two more low-elevation fields with Legacy truth, fusion v2
  unchanged (`run_fusion_data.py` + `eval_survey_prior.py eval --fusion`, 11 crops). Helix (dec -21,
  PS1 mean airmass 1.41, 3 scorable crops) and Messier 79 (dec -25, 1.45, 8 crops; a crowded globular
  cluster). Both exceed the 1.4 rule, yet the fusion beats v4 on 10 of 11 crops (Helix 1.34/3.80/1.60
  vs 1.41/3.81/1.71; Messier 79 better on 7 of 8, worse on one: 1.39 vs 1.34). Median error: fusion
  1.54, v4 1.70, prior 1.72; invented peaks 155 vs 374 per Mpx. So the rule would switch the fusion off
  where it helps; Sculptor is a one-off, not an airmass effect. No guard built; the prior-quality
  input channel already covers a poor prior. Caveat: Helix has few crops, and only these two fields
  were added. Logs: `C:/nn_work/fusion_hx/eval.log`.
- 2026-12-09 (v3 with southern fields: not adopted): v2's recipe (15000 steps, 43 min) with the 11
  Helix and Messier 79 crops added to the ~195 training crops (`bank_v3`, `model_v3.npz`). Held-out
  fusion error, v2 -> v3 (medians): Sculptor 1.45 -> 1.39 (beats v4 on 5/15, was 6/15), Antennae
  1.33 -> 1.42, Sombrero 0.67 -> 0.70, Cetus A 0.47 -> 0.47, Sunflower 0.50 -> 0.50. No real change,
  and Sculptor stays worse than v4: its weakness is the poor PS1 prior, not missing southern training
  data. 11 crops in ~206 is a small share; upweighting them was not tried (little expected). The v4
  column differs between the v2 and v3 logs for the same fields (Sculptor 1.22 vs 1.02), so the eval
  crop sets may not match; the fusion numbers barely moved either way. Pleiades was not parsed in
  this comparison. Logs: `C:/nn_work/fusion/eval_v3_heldout*.log`, `train_v3.log`.
- 2026-12-09 (black dots and halos at bright stars: documented trade-off, no fix shipped): the fusion
  (v2) leaves black dots in bright-star cores and a soft halo the stack does not have. Cause of the
  dots: PS1 cores saturate and are NaN-masked (and Legacy truth has core artifacts), and the fusion
  follows the prior, so a core reads ~6,400 against ~155,000 in the stack (Messier 79 crop, r < 3 px).
  Fixes tried (scratch `fixrun.py`, not in the repo): refill the NaN cores and any bright pixel where
  the fusion is under half the deconvolved stack from the v4 output, with a feathered mask (`core`);
  also take scales above 8 or 16 px from the stack (`core+low8`, `core+low16`); and carry the
  fusion-minus-stack offset from outside the hole across it (`core+match`, normalised convolution,
  sigma 6). Core flux is restored (157,000 vs 155,000), and `core+match` also removes the dark patches
  that a plain refill leaves inside the halo around saturated stars (the prior's halo is brighter than
  the stack's, so sky-level stack values read as a hole). Held-out median fusion error (27 crops, same
  crops in every run; lower is better): unfixed **0.952**, `core` 1.193, `core+low8` 1.202,
  `core+low16` 1.197, `core+match` 1.194; Messier 79 + Helix (11 crops): unfixed 1.541, `core` 1.504,
  `core+low8` 1.592, `core+low16` 1.546, `core+match` 1.510. Sky error and invented peaks fall (held-out
  invented peaks per Mpx 210 -> 157 for `core`), signal error rises (1.23 -> 1.33). So every fix costs
  about 25% error on the held-out set while removing the visible dots. Probable reason, untested:
  the truth has its own bad cores, so refilling cores with real flux scores as a loss (scoring only
  away from cores would show it). The halo is **not** fixed: `core` and `core+match` leave it 16%
  above the stack at 12-24 px; `core+low16` shrinks it but makes arcs and smears around saturated
  stars. Only one crop was inspected by eye. Decision: leave the fusion as it is (it is not in the
  pipeline) and treat the dots and halo as a known property of following the survey; a future build
  should refill cores (`core+match`) and judge it on a score that ignores core pixels. An earlier
  note in this session quoted the unfixed baseline from another log (1.19); the like-for-like
  value is 0.952. Logs: `C:/nn_work/tta/{base_fusion_hold,fix_*}.log`, panels `m79match*.png`.
- 2026-12-15 (run-time measure of the prior's quality: none found; the survey truth is biased):
  split-stack test (`tools/stack_with_halves.py` saves the odd/even half-means of a `--noise-validate`
  run; `tools/prior_quality.py`). Run a method on half a, fit a 15x15 kernel (least squares) mapping
  it onto half b, and take chi^2 in b's noise units (var(b) = smoothed (a-b)^2 / 2), stars excluded.
  1.0 = agrees with the data to within noise; unprocessed half a scores ~2.0. 47 held-out crops
  (4 Sculptor 10-20 crops skipped: the halves cover < 60%; 3 Sunflower 04-27 crops: the fusion
  declines on the half; Helix c0: too few stars). The fusion beats v4.1 against survey truth on 33.
  Medians (all-region split chi^2; truth ratio = fusion/v4.1 truth error):

  | Field | Truth ratio | Fusion | v4.1 | Prior | Truth itself |
  |---|---|---|---|---|---|
  | Antennae | 0.83 | 2.85 | 1.04 | 2.81 | 2.40 |
  | Cetus A | 0.70 | 1.29 | 1.06 | 1.30 | 1.37 |
  | Helix | 0.95 | 1.02 | 1.04 | 1.02 | 1.06 |
  | Messier 79 | 0.83 | 1.70 | 1.05 | 1.59 | 1.48 |
  | Sculptor (11) | 1.09 | 1.25 | 1.04 | 1.25 | 1.13 |
  | Sombrero | 0.21 | 2.06 | 1.05 | 1.75 | 1.27 |
  | Sunflower 03-12 | 0.60 | 1.14 | 1.03 | 1.10 | 1.06 |
  | Sunflower 04-27 | 0.53 | 1.20 | 1.06 | 1.19 | 1.09 |

  v4.1 agrees with the data everywhere (1.02-1.11). The survey truth itself does not (up to 2.4 on
  Antennae): gri through the same colour model as the prior departs from Origin data beyond noise,
  so part of the fusion's "wins" is a survey look, not recovered detail. As a run-time measure,
  Spearman against the truth ratio is -0.28 for the fusion's split excess and -0.41 for the truth's;
  a median-threshold rule keeps 16 of 33 wins and avoids 7 of 14 losses, and does not flag Sculptor.
  Not a band mix: re-weighting the truth's three channels to fit the stack (`fit_bands`: one shared
  kernel, then NNLS channel weights on half a) moves its split chi^2 by <= 0.07 on every crop and the
  fusion / v4.1 truth ratio from 0.890 to 0.902 (better on 33 -> 34 of 47); the fusion's split
  chi^2 is above v4.1's on 43 of 47 (median +0.38). The NNLS mostly lands on one channel (the
  channels are nearly collinear), which is fine for this question. The difference lies in the survey
  image's structure (resolution, depth or processing), not its colour model.
  Decision: not shipped; the open item is now the scoring (a truth that passes the split test), not
  only a quality measure. Logs: `C:/nn_work/prior_quality/split_v{2,3}.{log,json}`.
- 2026-12-15 (shipped as an option, `--deconvolve survey`; owner's decision: v4.1 stays the default):
  `src/survey_fusion.py`, weights `src/data/nn_fusion.npz` (= `model_v2.npz`), the `core+match`
  refill of 2026-12-09 included (removes the black dots; the halo stays), not blended with the
  denoiser, disclosed by header cards (linear FITS, TIFF description, XISF keywords). Run-time prior
  over the whole field from server-binned PS1 cutouts (module-notes). End to end on the 8 held-out
  stacks (the module called on the whole linear stack as Phase 4 does, scored on their 43 crops
  against survey truth; scratch `e2e_fullframe.py`): fusion / v4.1 median **0.943**, better on 31/43,
  vs 0.968 (30/43) for the crop-level fusion with the same refill -- the whole-field path loses
  nothing. Per field (whole / crop): Antennae 0.90 / 0.77, Cetus A 0.81 / 0.77, Sculptor (15) 1.01 /
  1.04, Sombrero 0.88 / 0.91, Sunflower 03-12 0.89 / 0.68, Sunflower 04-27 0.77 / 0.84. The refill
  is why these are nearer 1 than the unfixed 0.89 (the truth's own cores score refilled flux as a
  loss). First download 156-287 MB and 3-4 min per field (12-13 skycells, ~4 s per PS1 request);
  cached ~15 s; v4.1 itself 3-7 s. CLI check (`--from-stack` Sombrero): fusion 16 s cached, cards in
  the XISF and TIFF. Found on the way, also on main: `--from-stack` with the stack's saved
  `_config.toml` drops `--export` (the config's derived `output_xisf = false` wins). Logs:
  `C:/nn_work/fusion/e2e_fullframe.{log,json}`.
- 2026-12-04 (calibration for the app): `eval_uncertainty.py collect --method shipped [--blend]` runs
  the default Phase 4 `--deconvolve nn` call (star rescaling, star-aware restore, blend with the nn
  denoiser); same split (tune 89 / cal 93 / test 43 held-out crops), change weight grid extended to 30
  before looking at the test set. Blend 0.75: weights (a, b) = (0, 3), lambda 0.507; 93% of test images
  reach 90% coverage; half-width 1.02 sigma vs 1.13 constant; worst crop 0.876 (Sculptor). Blend 0.35
  (`--auto` galaxies): (0.3, 0), lambda 1.090; 95%; 1.10 vs 1.14 sigma; worst 0.880. Shipped as
  `src/nn_uncertainty.CALIBRATION` (`--nn-uncertainty`).
