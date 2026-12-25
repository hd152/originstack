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

| Session | m30 | m10 | G-R | B-G | prototype m30 |
|---|---|---|---|---|---|
| 2025-10-15 19:12 | 11.90 | 13.65 | -0.60 | +0.03 | 12.15 |
| 2025-10-15 19:31 | 11.86 | 13.62 | -0.65 | +0.18 | 12.19 |
| 2025-10-17 19:18 | 12.21 | 13.99 | -0.58 | +0.13 | 12.47 |
| 2025-10-20 20:04 | 11.89 | 13.56 | -0.56 | +0.09 | 12.14 |
| 2025-10-20 20:47 | 11.89 | 13.55 | -0.59 | +0.17 | 12.16 |

(Prototype with its aperture correction. The 2025-10-16 session was not measured: Gaia's archive and its mirror were down.)

- The changes agree: 0.32 mag brighter from the 17th to the 20th (local dates) within 30", 0.43 within 10".
- The absolute scale differs by 0.25-0.33 mag, and B-G by 0.3-0.5. The prototype fitted the straight colour term
  described above with its slope held near -0.65, and added an aperture correction of 0.02-0.05 mag that is not seen here.
  The direct check is the zero point of the stars that have the Sun's colour.
- Runs of one night agree to 0.04 and 0.001 mag; steps within a run scatter by 0.01-0.02. The quoted error holds a floor
  of 0.03 mag (`CAL_ERROR`). B-G is good to about 0.1 only.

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

Not tried yet: a rich field with short exposures (M37 was the prototype's; it is on the USB drive).
