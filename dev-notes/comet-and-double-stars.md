# Comet measurements and the double star survey

Two Science-mode measurements added 2026-12-25: `--comet-measure` (`src/comet_measure.py`) and `--double-star all`
(`src/double_star_survey.py`). Tests: `tests/test_comet_measure.py`, `tests/test_double_star_survey.py`.

## Comet: what went wrong first, and why the code is as it is

Checked on C/2025 R2 (SWAN), October 2025, Celestron Origin, in the Milky Way. The reference is an independent
reduction of the raw green pixels (the prototype for the comet note).

- **Zero point from stars like the Sun.** The camera's colour term bends. Green zero points on one session: 25.87 at
  BP-RP 0.83, 25.55 at 1.63, 24.92 at 2.7. The brightest stars of a Milky Way field are mostly reddened (median
  BP-RP 1.7), and a straight line through them ends at 25.92 to 26.0 for the Sun's colour. So stars of BP-RP 0.45-1.25
  are used when there are 25 of them.
- **Masks only as deep as the field allows.** Masking every star to G 18 hid the comet in 58 of 63 frames. The depth
  now stops at 20% of the picture (G 15 here).
- **The light of unseen stars.** The aperture holds it, the sky ring's median does not. On empty places of the stack it
  was 0.45% of this comet's light; for a comet of G 13 it would be 17%.
- **Aperture correction to 20", not 30".** Within 30" the neighbours of a bright star here add 9% to it, more than the
  1-5% looked for.
- **A bright star over the nucleus** cannot be filled in from the profile (0.3 mag off in a test): that group is left out.

### Results on SWAN

About 25-60 frames per session; magnitude within 30", at 1 au from Earth, Gaia G for a star like the Sun.

| Session | m30 | m10 | G-R | B-G | raw frames: m30 | G-R | B-G |
|---|---|---|---|---|---|---|---|
| 2025-10-15 19:12 | 11.90 | 13.65 | -0.60 | +0.03 | 11.90 | -0.63 | -0.01 |
| 2025-10-15 19:31 | 11.86 | 13.62 | -0.65 | +0.18 | 11.90 | -0.63 | +0.02 |
| 2025-10-17 19:18 | 12.21 | 13.99 | -0.58 | +0.13 | 12.22 | -0.58 | +0.02 |
| 2025-10-20 20:04 | 11.89 | 13.56 | -0.56 | +0.09 | 11.88 | -0.56 | -0.01 |
| 2025-10-20 20:47 | 11.89 | 13.55 | -0.59 | +0.17 | 11.91 | -0.55 | -0.01 |

"Raw frames" is the prototype repeated on every single raw exposure with stars near the Sun's colour. (The 2025-10-16
session was not measured here: Gaia's archive and its mirror were down.)

- Magnitudes agree to 0.04, and so does the brightening from the 17th to the 20th (local dates): 0.32 mag within 30",
  0.43-0.44 within 10".
- With its first zero point (a straight colour term over all colours, its slope held near -0.65, plus an aperture
  correction of 0.02-0.05 mag that single frames do not support) the prototype was 0.24-0.32 mag too faint and its
  B-G 0.3 too blue. The brightening was the same.
- B-G of the stack is up to 0.18 too red against the raw frames. Cause not found.
- Runs of one night agree to 0.04 and 0.001 mag; steps within a run scatter by 0.01-0.02. The quoted error holds a floor
  of 0.03 mag (`CAL_ERROR`).

### A burnt-out middle

C/2025 A6 (Lemmon), 2025-10-23, 65 frames of 10 s: over 1300 flat pixels at the clip level in every frame. The first
version gave numbers without a warning (6.76 to 7.09 between steps, the position jumping). `burnt_out` now leaves such
frames out, by the plateau's shape or the level at which the session's stars clip, and the measurement is refused
when none remain, as here (checked on every fourth frame).

Not tried yet: a faint comet, a comet outside the Milky Way, another camera, the MPC report on real data.

## Double stars

- Tested end to end on two SWAN fields with 33 ordinary Gaia neighbours 9-60" apart handed in as if they were catalogue
  pairs: separation off by 0.15" and 0.09" (scatter), across it by 0.19" and 0.13", quoted 0.13" and 0.09". On average 94% fall
  within two quoted errors, 55% within one, so the quoted errors are slightly small.
- **Star width.** `quality.measure_fwhm` came out 1.4-2.1 times too wide on stacks (it follows the wings), which left
  out good pairs as too close. The survey uses the width at half maximum (`star_width`).
- **What limits it is brightness.** On the Origin a star of G 11.7 is near clipping in a 10 s frame, and most catalogued
  pairs are brighter. On SWAN all four pairs in range were refused for that; shorter exposures are the way.
- DWARF mini: two real pairs near the Pleiades (18 frames, stars 33" wide): 69.55 +/- 0.41" and 79.74 +/- 0.50" against
  Gaia's 70.09" and 80.70", 1.3 and 1.9 errors short. The Rosette's 13 pairs in range sit in its dense cluster: none measurable.
- The catalogue file comes from the US Naval Observatory; VizieR's copy was unreachable when this was written.

- **M37, 2025-12-15** (25 frames of 20 s, slightly out of focus, stars 8.3" wide): 89 pairs on the stack, 52 too close,
  20 blended, 6 overexposed, 1 too faint, 10 measured, all last measured in 2015. Against Gaia 0.08" rms in separation
  (0.15" at most) and 0.13" across it, quoted 0.11".
- **M37, 2026-03-19** (51 frames of 20 s at ISO 500, stars 3.7" wide): 22 too close, the other 67 overexposed, none
  measured. That is right: every pair has a star above 60% of the clipping level, down to G 13.7. Sharp stars need
  much shorter exposures.

Not tried yet: a rich field with short exposures and sharp stars.
