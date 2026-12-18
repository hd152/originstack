# Invented-detail manuscript

Preprint on Zenodo: DOI 10.5281/zenodo.25353396 (version 1, CC BY 4.0, 2026-12-17). The PDF there is fixed; a corrected PDF needs a new Zenodo version (`tools/upload_zenodo.py --new-version`).

A research paper on a cross-half audit of denoisers and deconvolvers: a tool processes the odd-frame
half-stack of a session, and the even-frame half, which it never saw, judges the result (and the other
way round). Ten held-out Celestron Origin sessions; OriginStack, Siril and GraXpert.

Prepared for Astronomy and Computing (abstract cut from 284 to 241 words on 2026-12-18, claims unchanged);
not yet submitted. The deconvolution paper is under review there too, and the two overlap: the cover letter
names it, the software paper and the instrument paper (Experimental Astronomy) as related manuscripts. The
cover letter is kept outside the repository.

| File | What it is |
|------|------------|
| `manuscript.tex` | The manuscript (Elsevier `elsarticle`, author-year references) |
| `references.bib` | References |
| `highlights.txt` | Highlights (at most 85 characters each) |
| `data/results.json` | Per-session results of all fifteen methods, both directions (`tools/eval_invented_detail.py summary`) |
| `figures/make_figures.py` | Figures 1-3 |

## Provenance

Every number in the text comes from `data/results.json` (medians and interquartile ranges over the ten
sessions, both directions averaged) or from the `process` outputs it was scored from, and was checked
against it on 2026-12-17. The pasted-star recovery is `2 * inventor_negative_at_pasted / inventor_pasted`
per direction (median 0.81, range 0.56-1.08 over 20 directions).

## Reproducing

Half-stacks (one per session, OriginStack 2.32.0 defaults):

```bash
python tools/stack_with_halves.py -d SESSION_DIR -o C:/nn_work/invented/KEY.fits --offline --no-origin-compare
```

Tools on both halves (needs Siril 1.4.4 at `C:\Program Files\Siril\bin\siril-cli.exe`, GraXpert 3.0.2
installed for the user, GraXpert 3.1.0rc2 unpacked at `C:\nn_work\gx31`; paths are constants at the top
of the tool), then scoring and the summary:

```bash
python tools/eval_invented_detail.py process C:/nn_work/invented/KEY_halves.npz --out C:/nn_work/invented/p_KEY
python tools/eval_invented_detail.py score C:/nn_work/invented/p_KEY --json C:/nn_work/invented/p_KEY/score.json
python tools/eval_invented_detail.py summary C:/nn_work/invented/p_*/score.json --json paper/invented-detail/data/results.json
```

Processing took 7-15 minutes per session (both halves; GraXpert's AI denoising is the slowest step)
and scoring 4-9 minutes, on a laptop. Score sessions one at a time: three in parallel ran out of memory.

GraXpert's deconvolvers clip at 1.0, so the tool gives them the half scaled to a quarter of the range
(`_graxpert`); results from before that fix were discarded.

## Figures

Needs matplotlib (not a pipeline dependency).

```bash
cd paper/invented-detail
python figures/make_figures.py plane data/results.json --out figures/plane.pdf
python figures/make_figures.py bands data/results.json --out figures/bands.pdf
python figures/make_figures.py crops C:/nn_work/invented/p_PerseusA --out figures/crops.pdf \
    --names os_nn_deconv gx_deconv_star10 siril_rl_mul inventor --box 800 1650 200
```

## Build

```bash
cd paper/invented-detail && tectonic -X compile manuscript.tex
```
