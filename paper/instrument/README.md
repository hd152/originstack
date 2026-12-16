# Instrument manuscript (PASP, AASTeX 6.31)

Target journal: *Publications of the Astronomical Society of the Pacific* (decided by the author 2026-12-16).

"The Celestron Origin as a measuring instrument": gain, calibration frames, colour response, the
'Nebula' filter, optics, field derotation and stacked noise of one Origin unit, plus the same checks
on the DWARF mini. It draws on [dev-notes/camera-profile.md](../../dev-notes/camera-profile.md),
[stack-optics.md](../../dev-notes/stack-optics.md), [psf-census.md](../../dev-notes/psf-census.md),
[stack-noise.md](../../dev-notes/stack-noise.md), [research-2026-12.md](../../dev-notes/research-2026-12.md) §7
and the 2026-12-15 derotation census; every number in the text comes from one of them or from the
data files here (checked 2026-12-16).

| File | What it is |
|------|------------|
| `manuscript.tex` | The manuscript (`aastex631`, two-column) |
| `references.bib` | Entries copied from [../references.bib](../references.bib) |
| `data/derotation_census.csv` | Per session: firmware, lights, parallactic swing, CROTA1 span, derotated, drift. No names, dates or site |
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
- **Derotation** (`derotation.pdf`): `python make_figures.py derotation ../data/derotation_census.csv --out derotation.pdf`.
  The CSV was cut from `zenith_swing.csv` of the 2026-12-15 census (`zenith_swing.py`, outside the repository),
  keeping only firmware and angles.
- **Tilt** (`tilt.pdf`): `python make_figures.py tilt --out tilt.pdf`; the numbers are typed in from
  dev-notes/stack-optics.md.

## Privacy

The public sample sessions have location and serial number removed, so the manuscript gives neither the
unit identifier nor the site, and the CSVs carry no session names, dates or coordinates.

## Before submission

- Seestar S50 results (gain 0.0813 e-/ADU in G; firmware 7.75 scaling R by 1.635 and B by 1.600) were
  taken out on 2026-12-16: the sessions were downloaded publicly but their terms are unknown. They can go
  back as a short section (dev-notes/camera-profile.md section 8) once the terms allow it. The deconvolution
  paper's Seestar M101 check was taken out for the same reason.
- Unified Astronomy Thesaurus identifiers for the keywords.
- PASP's current author instructions: publication charges, data-availability statement and the AASTeX
  version they ask for (the draft uses 6.31).
- `\fillin`: the software version and DOI the tools are cited from.
- Everything is one unit; the paper asks for data from other units.
