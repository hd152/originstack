# Sky archive (`archive` subcommand)

Goal: measure every finished stack once, keep the stars in one local database, and find what changed between
nights. Prototype of 2026-12-24: command line only. It takes linear stacks from any program (the user's request),
through `stack_input.load_stack_any`.

## How it is put together

- `sky_archive.py`: `find_stacks` / `looks_like_stack` (which files in a folder are stacks), `measure_stack` (one
  file to stars, unexplained detections and a WCS), `add_all`, the SQLite schema (`images`, `stars`, `extras`,
  `asteroids`; `PRAGMA user_version`). Every stack is solved again, whatever its header says.
- `archive_search.py`: never opens a picture. `fields` groups by image scale (5%) and place, `epochs` keeps one stack
  per observation, `level` puts the nights on a common scale (quadratic surface + colour term per night and colour,
  fitted on the stars' own medians), `changes`, `asteroids`, and the catalogue labels.
- `archive_cli.py`: the command.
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
- A search for new sources (left out of the command): 153 sources (offline, before the catalogue labels), 117 of them in the Omega, NGC 6995 and
  Orion fields: knots of nebulosity, most likely. It needs a rule for extended light before anyone sees it.
- `asteroids`: run on 10 stacks only (3 found, none in 24 shifted trials); SkyBoT takes about 10 s per stack.
