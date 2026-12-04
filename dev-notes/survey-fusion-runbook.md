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
