# OriginStack manuscript for Astronomy and Computing

The journal version of the OriginStack paper, as a Software Release Paper. It describes release
v2.30.0, the same version as the Zenodo technical note
([10.5281/zenodo.25110573](https://doi.org/10.5281/zenodo.25110573)) and
[docs/whitepaper.html](../docs/whitepaper.html), from which it was converted.

| File | What it is |
|------|------------|
| `manuscript.tex` | The manuscript (Elsevier `elsarticle`, author-year references) |
| `references.bib` | References. DOIs checked against Crossref, arXiv IDs against arXiv, web pages opened on 2026-12-13 |
| `figures/pipeline.tex`, `figures/pipeline.pdf` | Figure 1, as TikZ source and the vector PDF the journal asks for |
| `figures/lightcurve.pdf`, `figures/siril_crop.pdf`, `figures/frc.pdf` | Figures 2 to 4: a light curve with error bars and reduced chi-squared by magnitude; the same crop from Siril's and OriginStack's linear stacks; the split-half FRC curve |
| `figures/graphical_abstract.png`, `.pdf` | Graphical abstract (2091 x 836 px), uploaded as a separate file |
| `figures/make_figures.py` | Makes Figures 2 to 4 and the graphical abstract from the run outputs listed below |
| `highlights.txt` | Five highlights of at most 85 characters each, uploaded as a separate file |

## Build

Any TeX distribution with `elsarticle` works. With [Tectonic](https://tectonic-typesetting.github.io/), which
fetches the packages it needs:

```bash
cd paper/figures && tectonic -X compile pipeline.tex     # only after changing the figure
cd paper && tectonic -X compile manuscript.tex           # -> manuscript.pdf (not committed)
```

## Result figures

All from the Sunflower galaxy (M63) session, 158 x 20 s, with OriginStack 2.32.0 (the figure captions
say so, and note where a number differs from the v2.30.0 text). Needs numpy, scipy, astropy and
matplotlib, and the repository on the path.

- **Half-stacks** (`frc`): one run of `originstack.py` with `src.noise_validation.half_means` wrapped
  to save its two means to an `.npz`; `python make_figures.py frc HALVES.npz`.
- **Light curve** (`lightcurve`): the same run with `--photometry-timeseries`; its `_lightcurves.csv`,
  `_lc_stats.csv` and one constant star outside the comparison ensemble (Gaia DR3 1525859772687726848).
- **Siril crop** (`siril`): `tools/bench_vs_siril.py` on the same session, then
  `python make_figures.py siril originstack.fits siril_stack.fit 1512 1060 400 3.51 3.60 24 36`.
  The last two numbers are the whole-pixel offset of OriginStack's grid from Siril's, found by
  cross-correlation, so neither crop is resampled. 3.51 and 3.60 px are the benchmark's shared-star widths.
- **Graphical abstract** (`graphical`): `Light0001` of the session, the run's preview JPEG and the same
  light curve.

## Before submission

Settled: Tom Davenport, Independent Researcher, United States, is the only author (corresponding email
in the manuscript); no funding; no competing interests; internal sessions withheld for privacy; Claude
was used (generative-AI declaration); acknowledgements use the official texts of Gaia DR3, Pan-STARRS1,
hips2fits (CDS), SDSS-III, the Legacy Surveys, AAVSO VSX, SkyBoT, SIMBAD (with Wenger et al. 2000) and
Astropy, copied from their pages on 2026-12-13. Moffat (1969) and Watson et al. (2006) were checked
against their ADS scans.

The v2.30.0 source is archived on Zenodo as [10.5281/zenodo.25176340](https://doi.org/10.5281/zenodo.25176340); nothing is marked in red any more.

Left for the author:

- Complete Elsevier's declarations tool (it needs your Elsevier account) and upload its Word file with
  the submission.
- The AAVSO comparison-star sentence is plain and factual: aavso.org refuses automated reading, so
  AAVSO's requested wording for VSP sequences, if it has one, could not be checked.
- The 2.32.0 benchmark run for Figure 3 took 182.6 s to the linear stack against Siril's 163.5 s, while
  Table 2 (v2.30.0) has OriginStack faster on the same session (83.6 s against 106.3 s). The two runs
  differ in machine load and version; rerun the timing before relying on the "faster than Siril" claim.
- Limitations said bright stars keep a reduced chi-squared "near 2"; Figure 2 shows 4 to 10 for stars
  brighter than G = 12, so the sentence now cites the figure.
