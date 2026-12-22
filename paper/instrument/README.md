# Instrument manuscript (PASP, AASTeX 7.0.1)

Published on Zenodo as a preprint: version 2 on 2026-12-22, DOI 10.5281/zenodo.25530346 (record 25530346, CC BY 4.0), with `gain_census.csv` and `derotation_census.csv` (the Mark II tables are only here); version 1 on 2026-12-16, DOI 10.5281/zenodo.25306455. The concept DOI 10.5281/zenodo.25306454 resolves to the latest. The PDF there is fixed; a corrected PDF needs a new Zenodo version (`tools/upload_zenodo.py --new-version`, dev-notes/maintenance.md).

Target journal: *Experimental Astronomy* (Springer), chosen by the author 2026-12-17 in place of PASP
(decided 2026-12-16). The Springer version is in [../experimental-astronomy/](../experimental-astronomy/); this
folder stays the AASTeX version, which the Zenodo preprint and the arXiv bundle use.

"The Celestron Origin as a measuring instrument": gain, calibration frames, colour response, the
'Nebula' filter, optics, field derotation and stacked noise of one Origin unit, plus the same checks
on the DWARF mini. It draws on [dev-notes/camera-profile.md](../../dev-notes/camera-profile.md),
[stack-optics.md](../../dev-notes/stack-optics.md), [psf-census.md](../../dev-notes/psf-census.md),
[stack-noise.md](../../dev-notes/stack-noise.md), [research-2026-12.md](../../dev-notes/research-2026-12.md) §7
and the 2026-12-15 derotation census; every number in the text comes from one of them or from the
data files here (checked 2026-12-16).

| File | What it is |
|------|------------|
| `manuscript.tex` | The manuscript (`aastex701`, two-column, 250-word abstract, UAT keywords) |
| `aastex701.cls`, `aasjournalv7.bst` | AASTeX 7.0.1 from github.com/AASJournals/AASTeX7, unmodified (LPPL 1.3c); not in Tectonic's bundle |
| `references.bib` | Entries copied from [../references.bib](../references.bib) |
| `data/derotation_census.csv` | Per session: firmware, lights, parallactic swing, CROTA1 span, derotated (= steady field), drift, period (`before` = until 2025-12-06, `after` = from 2025-12-09). No names, dates or site |
| `data/derotation_census_mark2.csv`, `data/gain_census_mark2.csv` | The same for 21 sessions of roelb's Origin Mark II, with the rotation measured from the stars. The raw data is not public and must not be released |
| `data/gain_census.csv` | Per session: ISO, firmware, sensor temperature, exposure, sky above pedestal, two-point gain R/G/B, header EGAIN |
| `figures/make_figures.py` | Figures 1-3 |

## Build

```bash
cd paper/instrument && tectonic -X compile manuscript.tex
```

## Figures

- **Gain** (`gain.pdf`): `tools/measure_camera_profile.py --root <archive> --out gain.jsonl --no-cfa` over every
  session of the archive drive (2026-12-16), then
  `python make_figures.py gain gain.jsonl --out gain.pdf --csv ../data/gain_census.csv`.
- **Derotation** (`derotation.pdf`): `python make_figures.py derotation ../data/derotation_census.csv --mark2 ../data/derotation_census_mark2.csv --out derotation.pdf`.
  The CSV was cut from `zenith_swing.csv` of the 2026-12-15 census (`zenith_swing.py`, outside the repository),
  keeping only firmware and angles.
- **Tilt** (`tilt.pdf`): `python make_figures.py tilt --out tilt.pdf`; the numbers are typed in from
  dev-notes/stack-optics.md.

## Privacy

The public sample sessions have location and serial number removed, so the manuscript gives neither the
unit identifier nor the site, and the CSVs carry no session names, dates or coordinates.

## arXiv

```bash
python paper/make_arxiv.py instrument --out <dir>   # <dir>/instrument_arxiv.zip + instrument_abstract.txt
```
Upload the zip as the source (arXiv uses the shipped `.bbl`; it does not run BibTeX) and paste the
abstract file into the form. Category `astro-ph.IM`. A first-time submitter needs an arXiv endorsement.
Tectonic cannot check the zip on its own (it reruns BibTeX and finds no `.bib`): unzip it beside
`references.bib` and `aasjournalv7.bst` and compile; the `.bbl` it writes must equal the shipped one.

## Submitting to PASP

Upload `manuscript.tex`, `references.bib` (or the `.bbl` from `tectonic --keep-intermediates`), the three
figure PDFs and the two `.cls`/`.bst` files through the submission link on PASP's author page. The
manuscript states every author's email, UAT keywords, the software
DOI (OriginStack 2.30.0, 10.5281/zenodo.25176340, which contains every tool named) and the AI-use statement
in the acknowledgements.

Left for the author:
- Add `\submitjournal{PASP}` after `\shortauthors` (taken out for the arXiv version).
- PASP's publication charges: not checked; see the journal's author page.
- The data-availability URL points at `paper/instrument/data/` on `main` of github.com/hd152/originstack:
  merge this branch first. AAS prefers a DOI for data; a Zenodo deposit of `data/` (with the figure script)
  can replace the URL at the proofs stage.
- Two quirks come from AAS's v7 `.bst` and are reset in production: a doubled comma after `@misc` titles,
  and a leading space in citations of single-name authors ("( tepliyk 2026)").
- A referee may ask for a second unit; the limitations section already says the results are one unit's.

## History

- Revision of 2026-12-22 (after submission to Experimental Astronomy and after Zenodo version 1): the steady field was
  wrongly put down to firmware 1.3.5330. Sessions of 2025-12-05/06 on that firmware rotate; the steady ones follow the
  mount's set-up (an equatorial wedge; confirmed by the observers of both units). A Mark II section was added.
  `measure_stack_noise.py`'s proper-coadd halves share the reference stack in bright cores since 2026-12-08, so its
  signal-dependent rows are only valid for the `mean` and `clip` kinds.

- Seestar S50 results (gain 0.0813 e-/ADU in G; firmware 7.75 scaling R by 1.635 and B by 1.600) were
  taken out on 2026-12-16: the sessions were downloaded publicly but their terms are unknown. They can go
  back as a short section (dev-notes/camera-profile.md section 8) once the terms allow it. The deconvolution
  paper's Seestar M101 check was taken out for the same reason.
