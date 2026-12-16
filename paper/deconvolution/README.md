# Learned deconvolution manuscript (Astronomy and Computing)

Published on Zenodo as a preprint on 2026-12-16: DOI 10.5281/zenodo.25306457 (record 25306457, version 1, CC BY 4.0). The PDF there is fixed; a corrected PDF needs a new Zenodo version (`tools/upload_zenodo.py --new-version`, dev-notes/maintenance.md).

A research paper on the `--deconvolve nn` step: seeing pairs, the width-noise curve, survey truth,
the invented-detail checks, the conformal uncertainty map and the opt-in survey fusion. It draws on
[dev-notes/nn-deconv-runbook.md](../../dev-notes/nn-deconv-runbook.md),
[survey-fusion-runbook.md](../../dev-notes/survey-fusion-runbook.md),
[psf-tilt-equalise.md](../../dev-notes/psf-tilt-equalise.md) and `src/nn_uncertainty.py`; every number
in the text comes from one of them (checked 2026-12-16).

| File | What it is |
|------|------------|
| `manuscript.tex` | The manuscript (Elsevier `elsarticle`, author-year references) |
| `references.bib` | Entries copied from [../references.bib](../references.bib), plus the companion instrument paper |
| `highlights.txt` | Highlights (at most 85 characters each) |
| `figures/make_figures.py` | Figure 1 (`curve`: numbers typed in from the runbook tables) and Figure 2 (`crops`: run on held-out crops) |

## Build

```bash
cd paper/deconvolution && tectonic -X compile manuscript.tex
```

## Figures

- **Figure 1** (`width_noise.pdf`): `python make_figures.py curve --out width_noise.pdf`. Equal-noise widths from
  the runbook's "Matched noise", "Capacity sweep" (2026-10-23) and "Survey truth: v4" (2026-10-24)
  sections, all from `tools/eval_nn_matched_noise.py` on the nine held-out seeing inputs.
- **Figure 2** (`crops.pdf`): three held-out survey-truth crops of the fusion work (`C:/nn_work/fusion/heldout*`,
  written by `tools/gen_fusion_pairs.py`):
  ```bash
  H=C:/nn_work/fusion
  python make_figures.py crops $H/heldout/Sunflower_Galaxy_2026-03-12_21-52-00_c2.npz \
      $H/heldout/Sculptor_Galaxy_2025-10-20_21-26-20_c4.npz $H/heldout2/Sombrero_Galaxy_2026-03-14_22-13-47_c5.npz \
      --zoom 156 156 200 --out crops.pdf
  ```
  It runs the shipped weights of the checkout (v4.1, `nn_fusion.npz`). Needs matplotlib.

## arXiv

```bash
python paper/make_arxiv.py deconvolution --out <dir>   # <dir>/deconvolution_arxiv.zip + deconvolution_abstract.txt
```
Upload the zip as the source (arXiv uses the shipped `.bbl`; it does not run BibTeX) and paste the
abstract file into the form. Category `astro-ph.IM`. A first-time submitter needs an arXiv endorsement.
Tectonic cannot check the zip on its own (it reruns BibTeX and finds no `.bib`): unzip it beside
`references.bib` and compile; the `.bbl` it writes must equal the shipped one.

## Before submission

- Software is cited as release 2.32.0 by its GitHub tag (the first release with `survey_fusion.py`; its
  weights equal `main`'s on 2026-12-16). Swap in the Zenodo DOI once 2.32.0 is archived.
- The footer reads "Preprint" (a `\ps@pprintTitle` override after `\journal`); delete the override when
  submitting to Astronomy and Computing, whose footer names the journal.
- The companion instrument paper is cited as "in preparation"; update once it has a DOI.
- Naming BlurXTerminator: approved by the author (2026-12-16). The sentence about it ("no peer-reviewed
  description of its training data") should still be true at submission.
- The uncertainty map was calibrated on v4 and re-checked, not refitted, on v4.1 (said in the text).
- Not verified against a second training run: most model-to-model differences under 1.5% are within the
  measured run-to-run spread (said in Limitations).
- The v4.1 bank's session count differs between two runbook entries (37 and 33 sessions); the text gives
  only its patch count (4,340).
