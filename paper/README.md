# OriginStack paper for Astronomy and Computing

This folder holds `docs/whitepaper.html` converted to Elsevier's els-cas LaTeX template
(single column, `cas-sc`), as the journal's Guide for Authors encourages. The text, numbers,
equations and tables are the whitepaper's; only the layout, citations and cross-references changed.

## Files

- `main.tex`: title page, abstract, keywords, back matter and declarations
- `sections/body.tex`: Sections 1 to 13, converted from the HTML
- `references.bib`: the whitepaper's 23 references, the 15 Zenodo sample sessions and the Zenodo technical note
- `figures/Figure_1.pdf`: the pipeline diagram, from `figures/Figure_1.svg`; its title is now in the caption, as the journal asks
- `highlights.txt`: 5 highlights, each under 85 characters, to upload as a separate file
- `main.pdf`: the built PDF, for review and to upload alongside the LaTeX source

## Build

Needs TeX Live with the `els-cas-templates` package (in Debian and Ubuntu: `texlive-publishers`).

    latexmk -pdf main.tex

To redraw the figure after editing the SVG:

    rsvg-convert -f pdf -o figures/Figure_1.pdf figures/Figure_1.svg

## Still to fill in before submission

Placeholders show in red in the PDF (`\fillin{...}`). Once they are all filled in, delete the `\fillin` definition's colour, or remove each use.

1. Author list and order. The whitepaper names Tom Davenport only.
2. Optionally an ORCID. The affiliation is "Independent researcher, United States" with no postal address, by choice; the Guide for Authors asks for an address, so the editor may ask.
3. Declaration of competing interest: generate it with Elsevier's declarations tool and upload the Word file it produces.
4. Funding statement, or the journal's no-funding sentence.
5. Generative AI declaration: name the tool and what it was used for.
6. CRediT roles.
7. Software DOI for the v2.30.0 release (for example a Zenodo release of the GitHub tag).
8. Keywords: seven are proposed in `main.tex`; the journal allows 1 to 7.

## Changes from the HTML to check

- First mentions now cite their reference: Siril, PixInsight, RCD, Noise2Noise, Pan-STARRS, Gaia DR3, RANSAC, Kasten and Young, L.A.Cosmic, Malvar and Menon. Malvar is 2004 and Menon 2007, so "Malvar and Menon (2007)" became two citations.
- Each table and the figure is now referred to in the text, which the journal requires. Short phrases were added for this, for example "Table 6 lists the sessions and their baselines." Search `sections/body.tex` for `\ref{tab:` and `\ref{fig:` to see them.
- Table captions are new and need a read.
- The web page's header, navigation and closing note with links are left out; the links are in Data and code availability.

## Not cited yet

These tools and methods are named without a reference. Add references for the ones a reviewer would expect, or leave them as names: Astro Pixel Processor, DeepSkyStacker, Lomb-Scargle, box least squares (BLS), Fourier ring correlation (FRC), drizzle, U-Net, Moffat profile, SURE, BIC, ASTERIS, SDSS, AAVSO, VSX, SIMBAD.

`references.bib` also marks one entry to finish: the Spagnoletti et al. (2024) authors.
