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

## Submitting to Astronomy and Computing

The manuscript is in the journal's form (elsarticle, author-year, 250-word abstract, `highlights.txt`
with five lines under 85 characters), with the Elsevier statements: CRediT, competing interest, funding,
code and data availability, and the generative-AI declaration. The journal's own Guide for Authors could
not be fetched (ScienceDirect refuses automated access): check it at submission. Declare the Zenodo
preprint (10.5281/zenodo.25306457) in the submission form; a preprint is allowed under Elsevier's policy.
The subscription route is free; open access carries an article charge.

Left for the author:
- Software is cited as release 2.32.0 by its GitHub tag (the first release with `survey_fusion.py`; its
  weights equal `main`'s on 2026-12-16). Archive 2.32.0 on Zenodo and cite its DOI if the journal asks.
- Naming BlurXTerminator: approved by the author (2026-12-16). The sentence about it ("no peer-reviewed
  description of its training data") should still be true at submission.
- After acceptance, publish the accepted text as version 2 of the Zenodo record.

## Checks settled (2026-12-16)

- **Figure 1 mixes runs?** No. `tools/eval_nn_matched_noise.py` measures at the noise of whatever
  `src/data/nn_deconv.npz` holds. All seven bars were measured while v3 was shipped (x1 and the capacity
  sweep on 2026-10-23, v1 and v4 in the run committed with v4 on 2026-10-24, which listed v3 as a model),
  so all are at v3's noise, as the axis says. The runbook's later v4 = 0.506 (v5 entry, 2026-10-26) was
  measured after v4 had replaced v3, at v4's own noise; it is not in the paper.
- **Held-out targets kept out of training?** Yes. `gen_survey_pairs.py` skips `is_holdout` targets
  (Omega, Sunflower, Sculptor, Orion, Pleiades) and `--exclude` crops since v4's commit (2026-10-24);
  the fusion crops are split into `train`, `heldout` and `heldout2` folders, and `train` holds no
  held-out target.
- **v4.1 bank sessions: 37 or 33?** 33: `C:/nn_work/fusion/train` holds 195 crops of 33 sessions, none
  written after the bank was built (2026-12-05), and `heldout2` was split off on 2026-12-03. The runbook's
  "37" is corrected; the paper now gives 33.
- The uncertainty map was calibrated on v4 and re-checked, not refitted, on v4.1 (said in the text).
- Not verified against a second training run: most model-to-model differences under 1.5% are within the
  measured run-to-run spread (said in Limitations).
