# OriginStack manuscript for Astronomy and Computing

The journal version of the OriginStack paper, as a Software Release Paper. It describes release
v2.30.0, the same version as the Zenodo technical note
([10.5281/zenodo.25110573](https://doi.org/10.5281/zenodo.25110573)) and
[docs/whitepaper.html](../docs/whitepaper.html), from which it was converted.

| File | What it is |
|------|------------|
| `manuscript.tex` | The manuscript (Elsevier `elsarticle`, author-year references). Red `[...]` marks text the authors must complete |
| `references.bib` | References. DOIs checked against Crossref, arXiv IDs against arXiv, web pages opened on 2026-12-13 |
| `figures/pipeline.tex`, `figures/pipeline.pdf` | Figure 1, as TikZ source and the vector PDF the journal asks for |
| `highlights.txt` | Five highlights of at most 85 characters each, uploaded as a separate file |

## Build

Any TeX distribution with `elsarticle` works. With [Tectonic](https://tectonic-typesetting.github.io/), which
fetches the packages it needs:

```bash
cd paper/figures && tectonic -X compile pipeline.tex     # only after changing the figure
cd paper && tectonic -X compile manuscript.tex           # -> manuscript.pdf (not committed)
```

## Before submission

Settled: Tom Davenport is the only author; no funding; Claude was used (generative-AI declaration);
acknowledgements use the official texts of Gaia DR3, Pan-STARRS1, hips2fits (CDS), SDSS-III, the Legacy
Surveys, AAVSO VSX, SkyBoT and Astropy, copied from their pages on 2026-12-13.

Still open, marked in red in the PDF:

1. The affiliation (or "Independent researcher"), city, country and the email to publish.
2. The competing-interest statement.
3. Archive release v2.30.0 on Zenodo (the GitHub integration does this) and put its DOI in Code availability.
4. The reason the larger internal sessions are not shared, in Data availability.

Also to check: the SIMBAD sentence (CDS's own pages were down on 2026-12-13, so the usual wording is
used), the AAVSO comparison-star sentence (aavso.org refuses automated reading), and two references
known only by ADS bibcode: Moffat (1969) and Watson et al. (2006). Then complete Elsevier's declarations
tool and upload its Word file with the submission.

Optional, and likely to be asked for by reviewers: figures that show results (an OriginStack and Siril
crop at matched star width, an FRC curve, one light curve with error bars) and a graphical abstract
(at least 1,328 pixels wide).
