# What noise the networks see: measured on real stacks (2026-12-04)

Question: would training pairs from a physical IMX178 noise model (Wei et al., CVPR 2020: row noise,
quantisation, read-noise shape) give the learned steps something the real-data pairs do not? It
would only help if the stack's noise has structure the current pairs miss. This note measures that.

Tool: `tools/measure_stack_noise.py`. `stack` runs the normal stacker and, on the stack's own grid,
writes odd/even half-stacks three ways: proper coadd (`pc`, the input the networks get at run time),
sigma-clipped mean (`clip`, what the denoiser's quarter-stacks and the deconvolver's seeing pairs
were made of) and plain mean. `analyze` treats (a - b) / 2 as the full stack's noise.

Sessions (default settings, `--offline`): Whirlpool 2026-07-09 (35 frames), Omega 2026-08-02
(114), Orion 2025-12-27 (130), Pleiades 2025-11-10 (272), Sculptor 2025-10-15 (111),
Sunflower 2026-03-12 (158). About 5 min per session, 0.5 GB of arrays each in `C:\nn_work\noise`.

## Results (proper coadd unless noted)

| property | measured | consequence |
|---|---|---|
| Sky noise shape | kurtosis -0.00 to +0.02; > 5 sigma 0-7e-6 | Gaussian |
| Across the field | 3x3 grid within 1% of the centre | uniform after flat division |
| Spatial correlation | lag-1 0.39-0.57 (Orion R highest), lag-2 <= 0.13; power at Nyquist ~0.1 of white | strongly coloured, varies by session and channel |
| Cross-channel correlation | RG 0.41-0.65, GB 0.56-0.65, RB 0.16-0.43 | debayer couples channels |
| Fixed pattern (rows/cols in the stack beyond the noise) | galaxies and Pleiades: stack 1.03-1.10x the noise-only value | none worth modelling; the nebula fields read higher (Omega 1.7-2.2x) but there the sky mask holds faint nebulosity |
| Extended signal vs `sigma_sky * sqrt(1 + S/B)` | 0.95-1.05 up to S/B 4 on Orion and Omega | photon noise, as modelled |
| Compact (star) signal | 1.2-1.5x at S/B 0.6, 1.5-5x at S/B 1.5-4; an extra term of 0.4-2% of the signal itself | frame-to-frame seeing / registration, not sensor noise |
| Pleiades halos ("extended" at S/B 1.5-4) | 1.07-1.42x | the same term on bright star wings |

Sigma-clipped half-stacks (the training pairs' combine) differ from the proper coadd the networks
are run on:
- sky sigma 3-40% higher (Pleiades G 34.5 vs 24.7);
- lag-1 correlation lower (0.33-0.44 vs 0.39-0.57) and channels less coupled;
- heavier tails: kurtosis +0.1 to +0.97, > 5 sigma up to 4.3e-4 (Sunflower G; Gaussian 5.7e-7).

The plain mean matches the proper coadd on the sky to within 2%.

## Conclusion

**A sensor-level noise model would add nothing.** A sky-limited, dithered Origin stack has Gaussian
noise, uniform across the field, with no fixed pattern above its own noise on clean fields. Row
noise, quantisation and the read-noise shape average away before the networks see anything. Every
property that remains (correlation, channel coupling, Poisson scaling) is already carried by
real-noise patches. Not worth training on; the roadmap item is closed.

Two gaps did turn up, neither a sensor property:
1. **Train/run mismatch, measured and small.** The denoiser (quarters) and the deconvolver's seeing
   pairs were built from sigma-clipped means; at run time the input is the proper coadd. v4's
   survey pairs used the real default stack as input, so they match. The Noise2Noise score
   (`tools/eval_nn_denoise.score`: error against the clean sky / input noise variance) of the
   shipped denoiser on the five held-out sessions' half-stacks:

   | | clip input | pc input |
   |---|---|---|
   | nn denoiser, all / sky / signal | 0.046 / 0.038 / 0.317 | 0.058 / 0.049 / 0.348 |
   | wavelet (untrained, for scale) | 0.535 / 0.495 / 4.65 | 0.576 / 0.534 / 4.64 |

   Per session the nn's all-pixel score rises by 0.006-0.021 (Sunflower the most, 0.014 -> 0.035).
   A retrain on proper-coadd pairs could win back at most ~1% of the input noise variance
   (~0.5% of its sigma), with ~7 h of pair generation and a GPU run. **Not worth doing.**

   Pitfall found on the way: proper-coadd half-stacks carry a sky offset between them of up to
   0.6 sigma of their difference (Sculptor, Sunflower; plain means up to 0.3), from each half's own
   sky estimate. Unmatched, it read as a 4-6x worse denoiser on those two sessions. Any pair
   generator or N2N score built on proper-coadd halves must match the halves' sky levels first.
2. **Star noise.** Synthetic pairs that scale sky noise by sqrt(1 + S/B) under-state the noise on
   stars 1.5-5x. Any future synthetic recipe needs a term proportional to the signal (eps 0.004-0.02
   of S, larger in short sessions: Whirlpool 35 frames 0.02-0.04).
