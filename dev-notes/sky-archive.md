# Sky archive (`archive` subcommand)

Goal: measure every finished stack once, keep the stars in one local database, and find what changed between
nights. Command line since 2026-12-24, desktop window (*File > Sky archive…*) since 2026-12-25. It takes linear stacks from any program (the user's request),
through `stack_input.load_stack_any`.

## How it is put together

- `sky_archive.py`: `find_stacks` / `looks_like_stack` (which files in a folder are stacks), `measure_stack` (one
  file to stars, unexplained detections and a WCS), `add_all`, the SQLite schema (`images`, `stars`, `extras`,
  `asteroids`; `PRAGMA user_version`). Every stack is solved again, whatever its header says.
- `archive_search.py`: works from the database alone, except `check_pictures` (for `new`). `fields` groups by image scale (5%) and place, `epochs` keeps one stack
  per observation, `level` puts the nights on a common scale (quadratic surface + colour term per night and colour,
  fitted on the stars' own medians), `changes`, `new_sources`, `asteroids`, and the catalogue labels.
- `archive_cli.py`: the command. Its `changes_table`, `new_table`, `asteroid_table` and `write_csv` also serve the window.
- `qt_app/archive_dialog.py`: `ArchiveDialog`, one window kept by `MainWindow` (closing hides it and cancels its work).
  Everything runs on a daemon thread of this process. Looking at an archive that does not exist does not create it.
  Labels leave `archive_search.py` as `T_()` text, shown with `i18n.shown`.
- `field_stars` keeps each field's Gaia list (`archive_fields/` beside the star index) and reads the shared Gaia cache
  first. ESA's server answered 503 or held connections for up to 120 s on 2026-12-24, and TAPVizieR was unreachable:
  hence `net_query.vizier_mirror_cone` (Harvard). The mirror needs over 25 s for a dense 1.1 deg field.
- A failure that passes (`TryAgain`: no catalogue, no solver tiles) is not written to the database; a verdict on the
  file (`CannotUse`) is.
- Gaia ids are keys only, rounded through float64: ESA's JSON answer is read as floats, the mirror's text is exact.

## What the rules rest on

First look, 49 of the Origin's own `FinalStackedMaster.tiff` files of five targets, 1200 Gaia stars per field:

- Constant stars of G 12-14 repeat to 0.013-0.04 mag from night to night (Stephan's Quintet 0.013-0.020, M33
  0.029-0.031, Sculptor 0.030-0.039).
- M33: nine stars with 0.1-0.7 mag of scatter were false. Their residuals follow the night's star width (Spearman
  -0.85 to -0.99): nebulae, clusters and blends inside the galaxy. Hence `WIDTH_RANK`.
- A star 24" from one 20 times brighter changed by 0.85 mag the same way without reaching that correlation. Hence the
  second `blended_mask` call (5 times brighter, out to the sky annulus).
- Most variables the AAVSO index lists in these fields change by 0.02-0.05 mag (type ROT, from Gaia and TESS). They
  cannot be found at this precision and should not be counted as misses.

## Whole drive, 2026-12-24 (433 stacks, cached catalogues only)

354 measured, 79 left out: 52 for want of a Gaia list or solver tiles (can be added when the server answers), 17 not
solved, 7 without a position, 3 unreadable or unmeasurable.

- `changes`: 19 fields, 140 stacks, 3567 stars. 22 changed on two or more nights; 7 of them are in the AAVSO index
  (YZ Tau, V0811 Tau, CSS_J223447.1+333237, ZTF J063101.31+045610.6, NSVS J2058140+305919, NSVS J2055513+305503, one Gaia
  long-period variable). The other 15 are unexplained and unchecked; 10 lie in crowded Milky Way fields. 117 stars
  changed on one night only, 27 only follow the star width.
- `new`: see below.
- `asteroids`: run on 10 stacks only (3 found, none in 24 shifted trials); SkyBoT takes about 10 s per stack.

## The 15 unexplained stars, 2026-12-25

Looked at one by one before the window was built. Most were false, and one label was wrong:

- 11 of the 22 follow the night's star width with a blend's sign, but had too few nights to reach `WIDTH_RANK`. With
  fewer than 6 nights a rank correlation beyond `WIDTH_RANK_SHORT` (-0.9) now counts as "follows star width". That
  leaves 11, of which 6 are known variables. The rule costs one real one: the Gaia long-period variable, seen on 4
  nights only, is now among the doubtful changes.
- **The Harvard mirror answers status 200 with an empty body, or `#INFO Error=`, while its database is down.** That
  was read as an empty catalogue, so known variables were labelled as not in the AAVSO index.
  `net_query.vizier_mirror_cone` now needs a `#RESOURCE=` line, tries three times and returns None when it got no
  real answer; the star's label then stays empty and a line says that known variables may not be named.
- Five stay unexplained: M33 23.483+30.758 (mostly red: perhaps a hydrogen region and a change of filter), Stephan's
  Quintet 338.662+34.179 (near the edge of the frame, mostly green), Pleiades 56.338+23.727 and 56.490+24.377,
  Lagoon 271.309-24.511. None is claimed as a new variable.

## New sources (`new`)

The database alone gave 153 sources on the whole drive, nearly all false, for three reasons seen in the pictures:

- **Not detected is not the same as absent.** On a wide or crowded night the detector misses stars that are plainly
  there. No threshold in the database can fix that.
- Knots of nebulosity look like stars on some nights.
- Ten stacks of the same frames counted as ten witnesses. Now a witness is a night (0.4 days): 153 became 45.

`check_pictures` measures the place on its own night and on up to four others, with one aperture on the sky, and
compares the gain with the same difference at 16 spots around it: what seeing does to a nebula or a neighbour's wings
it does there too. The source must be as concentrated as the picture's own stars, no night may show it, and no trail
may run through it (`on_a_trail`: a satellite's flash). About 70 s for 65 pictures on a USB drive.

Whole drive after it: 45 candidates, 29 refused, 15 that could not be judged (too few good stars to
compare with on the other nights), and one source left. It is real:

- **V866 Tau** (AAVSO type BY+UV, a flare star; Gaia G 16.65, 1.3" away) at mag 13.5 in the Pleiades stack of
  2025-10-18. In the 29 single exposures of 10 s it is there from the first one and fades in green from about 13.5 to
  14.0 in five minutes; a constant star of G 13.44 beside it stays at 13.4. Its red and blue magnitudes are nearly
  equal, as in a flare and unlike a quiet M dwarf. A deep stack shows a faint detection (SNR 2) of mag 17.3 there.

A satellite's flash on its trail (Trifid, a one-minute stack) was the last false one. Its trail is only 3 and 5 sigma
at the two spots beside it, so `on_a_trail` judges the pair.

What it finds, from 60 stars planted in each of five real stacks (Gaussian, at the stack's FWHM):

| Above the stack's limit | Stephan's Quintet | M33 | Orion | Omega | Pleiades |
|---|---|---|---|---|---|
| 2.5-3.5 mag | 27 of 29 | 18 of 21 | 11 of 17 | 19 of 26 | 10 of 23 |
| 1.5-2.5 mag | 22 of 22 | 17 of 27 | 16 of 27 | 7 of 18 | 5 of 18 |
| 0.7-1.5 mag | 3 of 9 | 3 of 12 | 3 of 16 | 0 of 16 | 1 of 19 |

No unplanted source was listed in those five stacks. Losses come mostly from the shape test and from nights that are
not deep enough. A field with fewer than two other nights gives nothing. A source that stays for many nights is only
listed while the nights without it are at least twice as many.
