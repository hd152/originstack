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

These need the authors and are marked in red in the PDF:

1. Settle the author list, affiliations and the corresponding author's email; no changes are allowed after acceptance.
2. Fill in the CRediT roles for each author.
3. Write the competing-interest statement, and confirm the funding sentence and the generative-AI declaration.
4. Archive release v2.30.0 on Zenodo (the GitHub integration does this) and put its DOI in Code availability.
5. Give the reason the larger internal sessions are not shared, in Data availability.
6. Paste the acknowledgement texts Pan-STARRS1, SDSS, the Legacy Surveys and the AAVSO ask for.
7. Confirm three references that only have an ADS bibcode on ADS: Moffat (1969), Watson et al. (2006), Berthier et al. (2006).
8. Complete Elsevier's declarations tool and upload its Word file with the submission.

Optional, and likely to be asked for by reviewers: figures that show results (an OriginStack and Siril
crop at matched star width, an FRC curve, one light curve with error bars) and a graphical abstract
(at least 1,328 pixels wide).
