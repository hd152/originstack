# Instrument manuscript for Experimental Astronomy (Springer Nature sn-jnl)

The author chose *Experimental Astronomy* (Springer) for "The Celestron Origin as a measuring instrument" on
2026-12-17, in place of PASP. This folder is the same paper in Springer Nature's LaTeX template. The text,
numbers, tables and figures are those of [../instrument/](../instrument/) (the AASTeX/PASP version, kept as it
was); only the layout and the end matter changed.

| File | What it is |
|------|------------|
| `manuscript.tex` | The manuscript (`sn-jnl`, options `pdflatex,sn-basic`: single column, author-year citations) |
| `sn-jnl.cls`, `sn-basic.bst` | Springer Nature LaTeX template, unmodified, copied from github.com/DanySK/template-latex-springer-nature-sn-jnl (template "Version 3 October 2023"; CTAN was not reachable) |
| `references.bib` | Copy of `../instrument/references.bib`; the two arXiv ids are `note` fields because `sn-basic.bst` does not print `eprint` |
| `figures/*.pdf` | Copies of `../instrument/figures/` (made by `../instrument/figures/make_figures.py`) |

## Build

```bash
cd paper/experimental-astronomy && latexmk -pdf manuscript.tex     # TeX Live 2023; 13 pages
```
Tectonic builds it too (2026-12-22).

## What changed from the PASP version

- AASTeX `deluxetable*` tables became `table` + `booktabs` with `\footnotetext` notes; `\plotone` became `\includegraphics`.
- Keywords: the same six UAT concepts, as plain words (Springer's astronomy journals encourage UAT terms).
- The AI-use statement moved from the acknowledgements to the end of Section 2 ("Instrument and data"):
  Springer asks for LLM use to be documented in the methods.
- "Data and software availability" became the Springer "Declarations" after the acknowledgements: Funding,
  Competing interests, Ethics, Consent for publication, Data, Materials and Code availability, Author contributions.
  The Data availability statement names the Zenodo record as the paper's preprint.
- The abstract is unchanged (249 words; Springer's limit is 250).

## Left for the author

- Check the **Funding** ("no funding") and **Competing interests** (develops OriginStack; no others) statements:
  both are drafts.
- Add an ORCID to `\author*` if you have one (optional).
- The journal's own submission-guidelines page could not be read from here; the rules above come from Springer's
  page for its sister journal *Astrophysics and Space Science* (same publisher, same template). Check
  Experimental Astronomy's page before submitting, and whether Springer's site offers a newer template than
  October 2023 (swap the `.cls`/`.bst` if so; the source needs no change).
- In the submission system: choose the subscription route (no charge to the author), not Open Choice (paid);
  upload `manuscript.tex`, `references.bib` (or the `.bbl`), `sn-jnl.cls`, `sn-basic.bst`, the three figures and
  the built PDF; mention the Zenodo preprint (doi:10.5281/zenodo.25306455) in the cover letter.

## Revision of 2026-12-22 (after submission, not sent to the journal yet)

Same changes as in [../instrument/](../instrument/README.md) (its History section): the steady field comes from an
equatorial wedge, not from firmware 1.3.5330; a Mark II section was added; title "field rotation". The abstract is
about 241 words. Builds with Tectonic.
