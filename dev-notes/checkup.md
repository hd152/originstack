# Image check-up (`checkup`, `--checkup`)

Goal: someone drops in a picture from any program, or a raw session, and gets the three things most
worth fixing, each with its measurement and one plain fix. No score. Plan of 2026-12-24, in four steps:

1. Command line, raw sessions and linear stacks: built.
2. JPEG/PNG path, wording, fault-injection tests: built.
3. Desktop window (`qt_app/checkup_dialog.py`, 2026-12-24): built. Findings and report page in all eight
   languages: built, wording approved 2026-12-24, translations machine-drafted. Browser page
   (`docs/check-picture.html`, [browser](browser.md)): built 2026-12-24, beta.
4. Comparing the advice with what experienced imagers said on real posts (only pictures whose owners
   agree): not started.

## How it is put together

- `checkup_measure.py`: numbers. Star shapes are adaptive moments with the full 2x2 matrix
  (`star_shapes`), fitted over the field as middle + tilt + corner growth (`field_shape`); the sky is
  32 block medians along the long side with the object clipped out (`sky_blocks`).
- `checkup.py`: `LIMITS`, `FAMILY_LIMITS`, one `check_*` per check, each returning a `Result`
  (`problem`, `good`, or `unknown` with the reason). `level` is 1 at the limit and +1 per doubling.
- `checkup_report.py`: the page (self-contained, no scripts) and the JSON.
- Desktop: *File > Check a picture…*, *Check this picture* in the share bar (`load_run_picture`: the JPEG
  plus the linear stack beside it, without the detail and night checks, which need the run), and the
  report a run with `checkup` on wrote (`MainWindow._open_run_checkup`). The window writes nothing until
  *Save report…*. With the linear stack of a solved field the Gaia lookup is the slow part: 12 and 35 s
  measured on Dumbbell, against 2-3 s for a picture alone.
- Languages: every sentence is a whole template in `T_()` (`src/i18n.py`). The result is a `str` that reads
  English, so the log, the command line and the `.json` stay English; `shown()` gives the app's language
  and its decimal comma. A direction or colour that goes into a sentence is a phrase of its own ("toward
  the top left", "tinted red"), because its article and ending differ per language. Nothing is written
  into the pictures: Pillow's built-in font has no Japanese or Chinese. A run in a process of its own
  gets the window's language from `run_process.child_main`. The measurement names in the fold stay English.
- `checkup._network` puts the offline setting back afterwards: the desktop window's process also checks
  for updates.
- From a run with both a stack and a picture, star shape and colour are read from the linear stack;
  background, clipping, tint and bloat from the picture.
- Directions are those of the picture in the report. Files that store the bottom row first (Siril:
  `ROWORDER = BOTTOM-UP`, or a Siril file without the keyword) are turned over for display; the WCS
  check works on the unturned rows.

## What the limits rest on (132 files, 2026-12-24)

54 linear stacks and 78 finished pictures from the sample drive. Many are repeats of the same fields,
and nearly all Origin files come from **one telescope**.

| Measurement | Origin-sized linear stacks (median, max) | Other linear stacks (median, max) | Limit |
|---|---|---|---|
| width change side to side | 0.46, 0.64 | 0.07, 0.68 (0.68 = an M101 multi-session stack) | 0.25; Origin 0.65 |
| extra width at the corners | 0.06, 0.25 | 0.01, 0.39 | 0.25 |
| shared elongation | 0.16, 0.26 | 0.05, 0.13 | 0.13 |
| sky slope / pixel noise | 0.9, 19 | 3.4, 178 | 5 |

By eye, with the numbers: gradients of 22 and 55 levels (Bode's, Pleiades) are obvious; the DSLR
Rosette's corners (1.2-1.6 wider) are plainly drawn out toward the middle.

Thin spots:
- Seestar: one stack. DWARF: a few stacks from one mini. Both use the general limits, and the report says so.
- `unreproduced`, `lost`, `haze`, `focus`, `sky_change`: chosen by judgement, not calibrated.
- Shared elongation on this Origin sits near the limit on many nights (median 0.16), so it is reported often.

## Things that did not work

- **Telling a stretched file from a linear one by star width against brightness** (a stretch should
  widen bright stars): finished pictures gave 0.6-1.8, linear ones 0.93-1.1; star reduction undoes the
  effect. The brightest star over the sky noise is used instead (`stack_input.linear_dynamic`), and the
  report says when it is a guess (`--kind` settles it).
- **The session report's drift rate as "drift during every frame"**: it is a straight line through the
  positions, so a re-pointing reads as drift. Dumbbell 2026-09-01 (jumps of about 400 and 270 px) gave 8.9 px per
  frame with stars only 1.2 times as long as wide. The check-up uses the median step between frames, and
  drops the finding when the stars are not trailed to match.
- **Star shapes at full size on trailed stars in a finished picture**: a stretch leaves long stars with flat tops,
  and the detector then finds pieces of them. M31 (2026) read 27% longer than wide as a JPEG and 270% as
  the linear stack. `measure_stars` now also measures at half size and uses that when the shared elongation
  is more than 0.2 higher there (`_MORE_STRETCHED`): 251%. The 79 finished pictures and 36 linear stacks
  compared before and after gave the same numbers.
- **Sky tint and grain on a picture whose sky is clipped to zero**: a blue-sided Rosette came out as
  "neutral grey". Both checks now say they cannot tell.
