# Learned star removal by Noisier2Noise: runbook (started 2026-10-19)

Status (2026-10-26): **shipped as `--remove-stars-method nn` (experimental, v7 weights + inference
fixes); passes every check on the five held-out stacks.** History: v1-v4 (modelled injected
stars) failed; v5 (copies of the image's own stars) passed star removal; v6/v7 fixed the
brightest stars; inference fixes and the CLI option are in the last sections. Saturated stars'
diffraction spikes are subtracted (#147); saturated stars in bright nebula are left alone
(8d2ce4f). The colour blobs around stars were fixed at inference (2026-10-26, last section).

## Idea

On linear data stars are additive: `y = x + s1`. Inject a second star layer `s2` drawn like
the real one, train the `nn_denoise` U-Net to predict `y` from `z = y + s2` (L2 -> E[y|z]).
If stars are a marked Poisson process independent of the sky and `s2` is the real process
thinned by `alpha`, each star in z is injected with probability alpha / (1 + alpha), so

    E[x|z] = z - (1 + alpha) / alpha * (z - E[y|z])      (alpha = 1: 2 E[y|z] - z)

(Noisier2Noise, Moran et al., CVPR 2020, with the star layer as the additive "noise"). No
starless ground truth: every session trains on itself, with its own PSF, debayer and noise.

## Files

- `src/star_n2n.py`: `StarField` (injection model from the image itself: per-channel stamps
  of bright isolated unsaturated stars, nearest stamp used so a position-dependent PSF carries
  over; donor fluxes/colours = the detected stars' luminosity function, capped at the brightest
  stamp; injection density = smoothed detection density; photon noise s / B), `starless_z`,
  `remove_stars_nn`.
- `tools/gen_starless_bank.py`: bank from the seeing pairs (`input.npy` + `target.npy` =
  full stack), output readable by `tools/train_nn_denoise.py train` unchanged.
- `tools/eval_star_n2n.py`: metrics needing no ground truth (real/injected flux left,
  faint-disc flux kept, sky shift, holes), crops.
- `tests/test_star_n2n.py`: injection model, oracle check of the formula, identity network,
  bank, eval metrics on an identity model.

## Steps

```powershell
pytest -q tests/test_star_n2n.py                      # first: never run yet
# pairs: the 83 seeing pairs already on the first machine (C:\nn_work\nn_deconv\pairs),
# or rebuild them: dev-notes/nn-deconv-runbook.md steps 1-2
python tools/gen_starless_bank.py --pairs C:/nn_work/nn_deconv/pairs --bank C:/nn/bank_starless.npz --limit 5 --per-session 40   # smoke
python tools/gen_starless_bank.py --pairs C:/nn_work/nn_deconv/pairs --bank C:/nn/bank_starless.npz --alpha 1.0
python tools/train_nn_denoise.py train --bank C:/nn/bank_starless.npz --steps 10000 --out C:/nn/model_starless_v1.npz --resume
python tools/eval_star_n2n.py C:/nn_work/heldout_stacks/*.fits --model C:/nn/model_starless_v1.npz --alpha 1.0 --json C:/nn/eval_starless_v1.json --crops C:/nn/crops_starless_v1
```

Do not pass `--inject` to training. The bank's `<bank>.json` records alpha; eval and
inference must use the same value. Feasibility first: ~10k steps (~1 h on the RTX 3050).

## Go / no-go

Go if, on the held-out stacks: `inject_left` and `real_left` well below 0.2 in every tertile,
`faint_kept` >= 0.8, `|sky_shift|` < 0.05 sigma, `hole` > -1 sigma, and the crops show no
blotches. The identity model scores ~1 / ~1 / 1 / 0 / 0 (see the test).

## Known gaps / assumptions to watch

- Saturated stars are not injected, so the network never learns to remove them (not
  additive anyway). Pair with an extended-PSF subtraction for those.
- Stars below detection are not injected: they stay in the output.
- Injected photon noise is white; real stack noise is correlated (debayer, warp). If the
  network keys on that, `inject_left` will look better than `real_left`.
- Run-time inputs have 1 / (1 + alpha) the training star density. Try alpha 0.5 vs 1.
- The U-Net's receptive field (~24 px radius) limits removal of large halos.
- Star positions are not independent of the sky (dark nebulae); the density map only
  approximates that.

## v1 results (2026-10-19): no-go -- the network tells injected stars from real ones

Bank: 74 sessions (holdouts excluded), 17,760 patches, alpha 1, ~6 s/session. 10k steps
in 15.5 min (RTX 3050, ~93 s / 1000 steps); val 9.04 at step 1000, best **2.53 at step
9000** (identity 26.80), still falling. numpy vs torch 6e-7. Files in `C:\nn_work\starless`
(`bank_starless.npz`, `model_starless_v1.npz`, `train_v1.log`, `eval_v1.json`, `crops_v1`).

| stack | real_left faint / mid / bright | inject_left faint / mid / bright | faint_kept | sky_shift | hole |
|---|---|---|---|---|---|
| Omega | 0.47 / 0.25 / -0.28 | -0.06 / -0.53 / -0.94 | 0.87 | -0.009 | 0.05 |
| Orion | 0.35 / 0.27 / 0.87 | 0.00 / -0.91 / -0.92 | 0.87 | -0.010 | 6.05 |
| Pleiades | 0.61 / 0.49 / 0.63 | -0.21 / -0.61 / -0.92 | 0.86 | -0.019 | 1.32 |
| Sculptor | 0.07 / 0.02 / 0.05 | -0.14 / -0.52 / -1.08 | 0.85 | -0.025 | -0.21 |
| Sunflower | 0.52 / 0.61 / 0.77 | -0.41 / -0.34 / -0.92 | 0.84 | -0.021 | 0.19 |

`faint_kept` and `sky_shift` pass; star removal fails. The raw network output f(z) keeps
(1 + left) / 2 of a star: ~0.04 of a bright *injected* star but 0.6-0.9 of a real one on
four of five stacks. Noisier2Noise needs f to be unable to tell them apart (then it keeps
1 / (1 + alpha) = 0.5 of both); this one recognises the injected stars, removes them fully,
and the 2x extrapolation turns that into an over-subtraction of the injected (-0.9) and an
under-removal of the real stars. Sculptor (sparse, clean) is the exception: real 0.02-0.07,
crops mostly cleared, a few dark pits. Orion's `hole` +6 is unremoved bright stars, not holes.

Likely tells, in the order to test them:
- **Integer-pixel placement of 60 fixed stamps per session**: every injected star is an
  exact copy of one of the 3 nearest stamps, same sub-pixel phase; real stars vary.
  Fix: sub-pixel shift (Lanczos) each stamp to a random phase.
- **Stamps carry their own sky noise** (cutouts of real stars, scaled by flux / stamp flux):
  a tapered 25 px disc of extra noise around each injected star, plus the stamp's own
  photon noise, on top of the white photon noise added afterwards. Fix: stamps from a
  stack of several stars or a fitted PSF model, noise added once.
- **White photon noise vs correlated real noise** (debayer, warp) -- see "Known gaps" above.
Diagnostic before retraining: score f on injected stars with each tell removed in turn.

## v2 / v3 (2026-10-19): clean PSFs; the network still told injected stars apart by shape

**Diagnostic** (scratch scripts, on v1): the raw network keep fraction of injected stars with
one tell removed at a time. Clean PSF (median of centroid-aligned stamps) lifted bright
injected keep 0.04 -> 0.74 (Sunflower), -0.01 -> 0.37 (Sculptor); photon noise off,
correlated photon noise and sub-pixel phase: no change. PSF radius 24 instead of 12: Orion
bright 0.21 -> 0.86 (wings). So the stamps' own sky noise was the main tell.

**v2** (one clean r=24 PSF per session, 4x4 sub-pixel phases, bank patches centred on real
and injected stars alike), 10k steps: gap narrowed (Sculptor bright real 0.31 / injected
0.06, was 0.05 / -1.08) but real stars mostly stayed (0.2-0.64 left). Injected stars were
rounder than real ones at the edges (ellipticity 0.11 vs 0.17) -> per-zone cores.

**v3** (core from the 15 nearest stars of each of 4x4 zones), 30k steps (46 min, val 2.75
vs identity 23.2): *worse* -- real 0.63-0.92 left, injected -0.8 on Omega/Orion/Pleiades.

**The validation loss measures discriminability.** If injected and real stars cannot be
told apart, f(z) = z - s/2 on every star and the loss cannot go below ~half of identity
(alpha 1, equal counts): ~11.6 here. v1 (2.53) and v3 (2.75) were far below: the network
was recognising the injected stars. Watch this number in training.

Which tell (on v3): photon noise white / none / correlated -- no change (faint injected
kept 0.45 vs real 0.87). **Pasted real cutouts** (copied as they are into empty sky) were
kept like real stars (0.78-0.94 vs real in place 0.81-0.96): the tell is the PSF shape.
The sigma-clipped stack makes bright stars narrower than faint ones, and every injected
star had the bright stamps' shape. Second-moment widths measured on white noise suggested
a 0.1-0.18 px gap at mid flux; measured on the real stack's (correlated) noise, after the
fix below, injected and real agree to +-0.1 px either way.

**v4**: a PSF per donor-flux quartile and zone (cores from that bin's isolated stars, scaled
by a template fit inside 4 px, wings from the bright stamps).

v4 result (30k steps): val 3.04 (identity 25.2) -- still recognised. Real left 0.03-0.91,
injected -0.70 to 0.04; pasted real cutouts again kept like real stars (0.64-0.76 vs
0.65-0.78). Modelling the PSF was abandoned.

## v5 (2026-10-20): copies of the image's own stars -- removal works

Injected stars are copies of uniformly drawn unsaturated donors, plane-subtracted (robust:
a neighbour on the border raised the plane and cost copies a third of their flux), out to
where the wing drops below 0.05 sigma (+3 px taper, 6-24 px). A copy brings a disc of its
donor's surroundings; every real donor gets one in the training input too (cutout from a
star-free point 2-3 copy radii from a random donor -- star-free points anywhere were mostly
bright nebula on the Pleiades, disc sigma 15.7 vs 0.9), and `starless_z` adds them at run
time (mean of `tta` = 2 realisations; the known discs stay out of the formula's z).

Training: **val flat at 10.8-12.5 from step 2000 to 30,000** (identity 25.0) -- at the
~half-of-identity floor, no slide. Eval (`--tta 2`):

| stack | real_left faint / mid / bright | inject_left | faint_kept | sky_shift | hole |
|---|---|---|---|---|---|
| Omega | 0.02 / 0.04 / -0.01 | -0.09 / -0.10 / -0.11 | 0.95 | +0.028 | -3.6 |
| Orion | -0.02 / 0.15 / 0.08 | 0.07 / 0.09 / 0.03 | 0.97 | +0.055 | -33.6 |
| Pleiades | -0.06 / 0.03 / 0.01 | -0.08 / -0.05 / 0.00 | 0.92 | +0.007 | -585 |
| Sculptor | -0.22 / 0.02 / 0.06 | -0.08 / -0.06 / -0.01 | 0.90 | -0.014 | -0.20 |
| Sunflower | -0.23 / -0.01 / 0.03 | -0.21 / -0.09 / 0.03 | 0.91 | -0.010 | -0.11 |

Crops: Pleiades and Sunflower starless panels clean, a few faint blotches. Fails:
- **The brightest ~1%** (peak 0.8-1.0 of the saturation level): left -0.6 (inverted, cores
  down to -1765 sigma on the Pleiades) or +1.0 (kept, Orion's Trapezium); 99% of stars left
  -0.01 to +0.10. Their halos reach past the 24 px copy radius (a truncated-halo tell for
  exactly those) and uniform patch centring left them rare. **v6**: copies out to 40 px,
  patch centres ~ sqrt(copy flux) from real and injected alike (exchangeability holds:
  selection depends on flux only).
- Orion: colour "beach-ball" artefacts around a bright star; nebula edges in the stars layer.

## v6 / v7 (2026-10-20)

**v6** (copies out to 40 px; patch centres ~ sqrt(copy flux), real and injected alike):
Pleiades brightest left -0.6 -> -0.22..+0.02, Omega hole -3.6 -> +0.15. But Orion kept
every bright star (left +1.0): they all sit in nebula, while copies landed by the overall
star density mostly on dark sky. Crops: coloured blobs at a few bright stars -- the 9
brightest Pleiades donors had **red pinned at 0.79-0.85 of the red maximum** (soft
saturation; G/B 0.6-0.7), not additive.

**v7**: a copy lands 64-192 px from its own donor (same background and PSF zone, outside
the network's view of its twin); saturation tested per channel at 0.7 of each channel's
maximum (Pleiades 34 -> 46 saturated, Orion 21 -> 46). Val 8.63 (identity 19.5, the same
~0.44 ratio as v5/v6).

| stack | real_left faint / mid / bright | inject_left | faint_kept | sky_shift | hole |
|---|---|---|---|---|---|
| Omega | 0.03 / 0.06 / 0.05 | -0.03 / -0.04 / -0.04 | 0.96 | +0.014 | -0.27 |
| Orion | 0.04 / 0.11 / 0.22 | 0.16 / 0.08 / 0.13 | 0.95 | +0.012 | +0.24 |
| Pleiades | -0.02 / 0.08 / 0.03 | -0.12 / -0.02 / -0.00 | 0.94 | +0.001 | -34.5 |
| Sculptor | -0.09 / 0.10 / 0.12 | -0.07 / 0.02 / 0.13 | 0.94 | -0.003 | -0.22 |
| Sunflower | -0.14 / 0.02 / 0.02 | -0.15 / 0.01 / -0.00 | 0.93 | -0.001 | -5.07 |

Every stack passes real/injected (within +-0.22), faint sources and sky shift (Orion's
0.052 -> 0.012). Open:
- Saturated stars (now ~5% of detections on the nebula/cluster fields) stay, by design.
- Orion's brightest unsaturated stars are still partly kept (top 5: left 0.48; 9.4k-37k
  flux: 0.37), Pleiades' brightest still dip in the core (down to -529 sigma), Sunflower
  hole -5. Whole-image views (`show_v7_*.jpg`): faint and mid stars gone, galaxy arms,
  small background galaxies and nebula kept; bright stars remain.

## Hole guard and the comparison with `--remove-stars` (2026-10-20)

`guard_holes` (on by default): inside each donor's footprint the starless estimate is floored
at the ring's 10th percentile - 1 sigma. v7 holes: Pleiades -34.5 -> -0.50, Sunflower
-5.07 -> -1.67, the others within +-0.22.

`eval_star_n2n.py --method inpaint` scores the existing remover
(`star_removal.starless_from_image`, normalised-convolution inpaint of brightness-scaled
disks; FWHM 5.2-6.1 px from the stamps' second moments, 4.4 px for the crops):

| | inpaint | v7 + guard |
|---|---|---|
| real / injected left | 0.00-0.05 / 0.00-0.13 | -0.12..0.23 / -0.15..0.16 |
| faint_kept, sky_shift | 1.00, 0.000 | 0.93-0.96, <= 0.014 |
| saturated stars left | 0.00 | 0.98-1.00 |
| fill_noise (ideal 1) | 0.07-0.39 | 0.94-1.09 |

The flux metrics favour the inpaint by construction (it replaces each disk, so the aperture
flux there is ~0). The crops (`C:\nn_work\starless\compare_*.jpg`, input | inpaint | v7) show
what they miss: the inpaint leaves smooth, noise-free disks up to 38 px (2% of the image)
everywhere, erasing the nebula structure under them; v7 keeps the sky texture and the
nebula structure and leaves no disks, but leaves saturated stars and puts magenta / blue /
green blotches on the brightest nebula (Omega's core).

## Inference fixes and `--remove-stars-method nn` (2026-10-20)

On v7, without retraining:
- `constrain_star_layer`: outside every detection's footprint the star layer is clipped to
  -1..+5 local-noise sigma; inside a donor's footprint its colour fades to the donor's own as
  the layer's S/N rises through 3..8. Omega's bright nebula between stars: colour deviation
  median 6.5 -> 2.8 sigma, share > 5 sigma 56% -> 9%.
- `fill_saturated` (hybrid): per saturated star, subtract the per-channel radial halo (ring
  medians to 150 px, cut where < 0.3 sigma), fill the core above 20 sigma by normalised
  convolution + sky noise. Filling to where the halo stops falling (<= 60 px) left flat discs
  inside bright halo rings. Spikes and reflection rings (not symmetric) remain.
- Eval: the remover now builds the star field of its own input (as `remove_stars_nn` does);
  with the clean image's field, injected test stars had no footprint and the constraint kept
  them (inject_left 0.45-0.75, an eval artefact).

Final, shipped weights (`src/data/nn_starless.npz` = v7), `--tta 2`, all post steps:

| stack | real_left | inject_left | faint_kept | sky_shift | hole | fill_noise | sat_left |
|---|---|---|---|---|---|---|---|
| Omega | 0.07 / 0.09 / 0.06 | 0.09 / -0.01 / -0.03 | 0.96 | +0.013 | -0.23 | 1.05 | 0.01 |
| Orion | 0.07 / 0.13 / 0.22 | 0.26 / 0.03 / 0.05 | 0.94 | +0.010 | +0.10 | 1.10 | 0.00 |
| Pleiades | -0.01 / 0.09 / 0.05 | -0.00 / -0.08 / -0.02 | 0.94 | -0.001 | -0.35 | 0.98 | 0.00 |
| Sculptor | -0.06 / 0.11 / 0.13 | 0.02 / -0.04 / 0.04 | 0.94 | -0.003 | -0.19 | 0.95 | 0.00 |
| Sunflower | -0.11 / 0.04 / 0.03 | -0.19 / -0.02 / -0.01 | 0.93 | -0.001 | -0.60 | 0.94 | 0.00 |

Every check passes on every stack except Orion's faint injected tertile (0.26 vs 0.2) and
real bright (0.22). Integrated as `--remove-stars --remove-stars-method nn` (default
`inpaint`): the sidecar is the starless linear stack (Phase 4's input), 25.5 s on Sunflower.

Open: diffraction spikes / reflection rings of saturated stars; Orion's brightest unsaturated
stars partly kept; residual colour patches on the brightest nebula.

## Colour blobs around stars (2026-10-26): two inference fixes, no retraining

The crops still showed coloured discs and rims at stars: red and green discs up to 80 px
across around mid-bright Orion stars on dark sky, blue rims and red-yellow cores on the
Pleiades' bright stars, red / cyan pairs on Omega. `tools/diag_star_blobs.py` ranks every
detected star by the starless output's colour deviation inside its footprint against the ring
outside it (95th percentile, local noise units). Two causes, both in inference:

- **One colour per star.** `constrain_star_layer` forced each footprint's star layer to the
  copy's integrated colour. Origin's PSF is chromatic (bluer core, redder halo), so the forced
  layer took too much blue from the core and too little red from the halo. Without the forcing,
  the Pleiades stars scoring above 8 went from 28 to 4. Now the colour is the star's own
  per 2 px ring (`_radial_colour`, background from the ring outside the footprint), falling
  back to the integrated colour where a ring is under 1 sigma or has a negative channel. With no
  forcing at all, more bright stars sat at the hole guard's floor (Sunflower hole -1.7).
- **Sky discs cut from nebula.** The disc every real star gets (`real_discs`) came from any
  clear point 2-3 copy radii away; on Orion that is often bright nebula. The network removes
  most of a disc, not all, and the (1 + alpha) / alpha extrapolation doubles what is left. The
  disc sources are now restricted to structure-free sky (`_sky_structure`: band-pass of 8 px
  block medians, so stars drop out; at most the 30% quantile or 1.5x the 5th percentile,
  whichever is higher). The quantile alone kept only the lowest-noise points on plain sky.
  More TTA realisations also shrink the discs (8: Orion 29 -> 11 stars above 8), but smooth
  the fill (fill_noise 0.62-0.77) and cost 2-4x the time; rejected.

Stars scoring above 8 (`diag_star_blobs.py --tta 2`): Orion 34 -> 10 (what is left is
saturated stars in the nebula, left alone by design), Pleiades 28 -> 5, Omega 19 -> 6,
Sculptor 0, Sunflower 1. `eval_star_n2n.py --tta 2`, before -> after:

| stack | real_left faint / mid / bright | inject_left faint / mid / bright | hole |
|---|---|---|---|
| Omega | 0.06 / 0.09 / 0.06 -> 0.07 / 0.09 / 0.06 | 0.09 / -0.01 / -0.03 -> 0.10 / 0.00 / -0.02 | -0.23 -> -0.17 |
| Orion | 0.07 / 0.14 / 0.22 -> 0.04 / 0.14 / 0.20 | **0.26** / 0.03 / 0.05 -> **0.15** / 0.03 / 0.06 | +0.11 -> +0.06 |
| Pleiades | -0.01 / 0.09 / 0.04 -> -0.04 / 0.10 / 0.05 | -0.00 / -0.08 / -0.02 -> -0.03 / -0.11 / -0.02 | -0.35 -> -0.29 |
| Sculptor | -0.06 / 0.11 / 0.13 -> -0.08 / 0.10 / 0.12 | 0.02 / -0.04 / 0.04 -> 0.01 / -0.05 / 0.02 | -0.19 -> -0.20 |
| Sunflower | -0.11 / 0.04 / 0.03 -> -0.13 / 0.05 / 0.03 | -0.19 / -0.02 / -0.01 -> -0.16 / 0.03 / -0.02 | -0.60 -> -1.11 |

faint_kept 0.93-0.95, sky_shift, fill_noise 0.94-1.08 and sat_left unchanged; same run time.
Orion's faint injected tertile now passes. The hole median is bimodal: each of the 20
brightest stars sits either at the guard's floor (about -2) or near -0.2, so the median of 20
moves by a few stars (Sunflower: -0.60, -0.87 and -1.11 between variants that differ at 3 of
them). The synthetic test's bright-star share also depends on the disc draw (0.20-0.40
between seeds on that small image); it now averages four.

Still open: the brightest unsaturated stars keep a small core (real_left bright up to 0.20 on
Orion); the network under-removes them. (Fixed at inference, next section.)

## Residual cores of the brightest unsaturated stars (2026-11-01): inference fix

`remove_residual_cores` (after `guard_holes`, `starless_z(cores=True)`, `eval_star_n2n.py
--no-cores` scores without it). The leftover at a bright donor is a lopsided crescent of the
PSF core (single stars keep 0.5-1.1 of their flux on Orion, the median of the top tertile
0.20), a few px across, brighter than the sky by hundreds of sigma.

Tried, scored on a cached starless output (`real_left` bright / `hole`):
- **Radial excess profile** over the ring outside the footprint (centroid of the excess,
  monotone, soft-thresholded): bright 0.00-0.04 on all five, but the Pleiades' hole -0.29 ->
  -1.8 (Sunflower -1.1 -> -1.8). The residual is off-centre, so a radial subtraction digs a
  hole at the star's true centre; the guard floors it at -2.
- **Gaussian-smoothed positive excess** (sigma 1-1.5 px): same failure, the smoothed crescent
  is subtracted from the dark centre too (holes -1 to -2.1 on four stacks).
- **Replace the hot pixels** (kept): per donor, ring = 5 px outside min(footprint, 12 px);
  pixels > 3 ring sigma above it in any channel, grown 1 px, are refilled by normalised
  convolution (sigma 3) + noise with the ring's per-channel sigma, channel correlation and
  lag-1 correlation (`_ring_noise`; independent white noise per channel gave a speckled colour
  disc in grey, smooth surroundings). Only stars whose 1.5 px-smoothed luminance peak is >= 8
  ring sigma up (the gate): without it faint stars' noise tails are replaced too and faint
  `real_left` goes to -0.2..-0.3, `faint_kept` 0.86-0.92.
- Not built: a second network pass on the footprints (the first pass's residual is what
  the extrapolation left; the gate-and-fill reaches 0 without a model run) and a spike /
  reflection-ring model for saturated stars (needs the optics' orientation per star, not
  cheap; they stay).

The fill is floored at the ring's level: the network's over-subtracted annulus around a core
(dips of -1 to -5 sigma) otherwise pulled the filled core into a dip (Pleiades hole -1.19,
Sunflower -1.08).

`eval_star_n2n.py --tta 2`, before (`--no-cores`) -> after:

| stack | real_left faint / mid / bright | inject_left faint / mid / bright | hole | blobs > 8 |
|---|---|---|---|---|
| Omega | 0.07 / 0.09 / 0.06 -> 0.05 / 0.06 / 0.00 | 0.10 / 0.00 / -0.02 -> 0.10 / 0.01 / -0.03 | -0.17 -> -0.42 | 6 -> 2 |
| Orion | 0.04 / 0.14 / 0.20 -> 0.03 / 0.09 / 0.02 | 0.15 / 0.03 / 0.06 -> 0.15 / 0.04 / 0.00 | +0.06 -> -0.27 | 10 -> 10 |
| Pleiades | -0.04 / 0.10 / 0.05 -> -0.04 / 0.07 / 0.00 | -0.03 / -0.11 / -0.02 -> -0.01 / -0.10 / -0.02 | -0.29 -> -0.70 | 5 -> 1 |
| Sculptor | -0.08 / 0.10 / 0.12 -> -0.09 / 0.02 / 0.00 | 0.01 / -0.05 / 0.02 -> 0.01 / -0.07 / -0.01 | -0.20 -> -0.36 | 0 -> 0 |
| Sunflower | -0.13 / 0.05 / 0.03 -> -0.14 / 0.02 / -0.01 | -0.16 / 0.03 / -0.02 -> -0.16 / 0.03 / -0.02 | -1.11 -> -0.66 | 1 -> 0 |

faint_kept 0.93-0.96 (was 0.93-0.95), sky_shift <= 0.012, fill_noise 0.92-1.08, sat_left <= 0.008:
all as before. Crops (input / network / after, brightest donors): the refilled cores read as sky. One thing to watch: a star sitting
in a saturated star's bright halo (Orion) leaves a slightly lumpy patch of about 25 px. Saturated
stars' diffraction spikes and reflection rings are still not removed.

## Mono input (2026-11-01): inference fix, no retraining

LCO M51 (`C:\nn_work\lco\m51_rp3.fits`, mono replicated to 3 channels, 4.1 px stars) scored
faint_kept 0.59-0.63, hole -1.5, fill_noise 1.18 against 0.93-0.96 on Origin/S50 stacks, with
faint-looking dark blotches in the galaxy arms and colour fringes in the output.

Isolated on a 1300 px crop (raw network keep of added discs, ideal 0.96 as on Sunflower):
- Not disc size (scales 2-8 px all 0.76-0.79; Sunflower 0.96-0.97), not chroma of the test
  discs (grey discs 0.75), not the noise-unit normalisation (MAD 1.0 after it).
- **Noise correlation.** LCO noise is whiter than debayered Origin noise (lag-1 difference MAD
  0.91 vs 0.69-0.75). Blurring the input 0.5 / 0.8 px: raw keep 0.89 / 0.965. Adding independent
  noise per channel also helps (0.86-0.94) but the noise leaks into the output (sky_mad 0.5-1).
- Also an eval artefact: `faint_discs` carried colour, so on a mono stack the disc run was not
  grey and took another code path than the disc-free run; the eval now makes them grey for
  grey input.

Fix (`starless_z`, only when every channel is identical, `is_grey`): the network sees the input
blurred by `MONO_BLUR_SIGMA` = 0.6 px (noise rescaled to unit by `_blur_gain`, discs blurred
with it), the formula runs on the blurred z, and the input's high-pass (z - blurred z) is added
back; the result is replicated from channel 0 (the fills' per-channel noise made chroma on a
mono image). Colour stacks take the old path unchanged (bit-identical output on Sunflower and
Orion crops).

`eval_star_n2n.py --tta 2`, LCO M51 full stack, before -> after: faint_kept 0.59 -> 0.92,
hole -1.54 -> -0.30, fill_noise 1.19 -> 0.94, sky_shift -0.027 -> +0.015, sky_mad 0.108 ->
0.037, real_left 0.01 -> 0.01 (faint/mid/bright -0.01 / 0.03 / 0.00), inject_left all -0.07 ->
-0.08, sat_left 0.0006. Crops: arms kept, no dark blotches or fringes; the bright cores of M51
and its companion keep a small speckled patch. sigma 0.5 gives faint_kept 0.90 / hole -1.7,
0.7 gives 0.92 / -0.41 but real_left faint 0.11.

## Learned saturated-core reconstruction (2026-12-08): passes a synthetic gate, fails on real stars -- not built

Question: can a network rebuild clipped star cores better than `star_repair` (Moffat wing fit per channel)?
Truth for a real saturated core does not exist, so: bright stars that did *not* saturate (3271 patches of
49 px from 85 sessions' `input.npy`, `tools/gen_sat_core_bank.py`), clipped at a random per-channel ceiling
(0.25-0.8 x the star's peak); a small U-Net (`tools/train_sat_core.py`, 6000 steps, ~10 min on the RTX 3050)
sees the clipped patch and the clip mask and replaces only clipped pixels. Held-out targets (the five
`HOLDOUT`), clip at 0.5 x peak, median error of the 6 px aperture flux / spread (MAD) of log B/R against
truth: clipped 0.157 / 0.089, **classical 0.102 / 0.193**, network 0.021 / 0.041 (at 0.3 x peak 0.227 / 0.367
for the classical repair, 0.032 / 0.054 for the network). The classical repair often makes the colour worse
than the clipped star.

**Real saturated stars, Gaia as truth** (`tools/eval_sat_core_gaia.py`, Pleiades stack): the flux-vs-G
relation with a BP-RP term is fitted per channel on the same image's 417 unsaturated stars (scatter
0.047 / 0.047 / 0.068 mag R/G/B), then each isolated clipped Gaia star's aperture flux is compared with it.
Median G-band flux error in magnitudes (too faint), for a clip mask of >= 0.9 / 0.7 / 0.5 x the channel
maximum: stack 1.95 / 1.23 / 0.66, classical 1.88 / 1.14 / 0.63, network 1.89 / 1.10 / 0.54. The network
is 0.04-0.1 mag better than the classical repair and its colour is no better (B-R error MAD 0.34 against
0.27 at 0.5). **No-go.**

Why the synthetic gate did not carry over: the training clip loses at most a factor of ~4 of the peak, real
saturated stars are 10-1000x above the ceiling; Origin's stack saturates softly (red pins at 0.79-0.85 of
its maximum, see v6/v7 above), so the depressed region is far larger than the hard-clip mask the network
saw. The sample of "saturated" stars also holds some faint stars inside bright halos (G up to 15.5), so the
medians are rough; the direction is not in doubt. A retry would need much heavier and soft clipping
modelled from real saturated stars, and the information is in the wings that the classical fit already
uses. Do not retry with hard clips of a few times the peak.

Also tried, without a network (same Gaia check, Pleiades, the 17 clipped stars brighter than G 11; median G-band
flux error in magnitudes, too faint; `SAT_FRAC` / `CORE_FRAC` in `tools/eval_sat_core_gaia.py`): the classical
repair with a lower saturation threshold (`sat_frac` 0.92 / 0.8 / 0.6 / 0.4 against a stack error of 2.13 at
mask 0.9): 2.08 / 2.04 / 1.93 / 1.84, with the colour spread getting worse (B-R MAD 0.18 -> 0.25); at mask 0.6
(28 stars, stack 1.29): 1.25 / 1.22 / 1.14 / 1.01. An outer-wing-only Moffat fit (soft-saturated pixels
excluded from the fit, everything inside the soft-saturated radius replaced), wing limit 0.1 / 0.2 / 0.3 / 0.45
/ 0.6 x the channel maximum: 1.96 / 1.08 / 1.10 / 1.70 / 1.91, colour not fixed (B-R MAD 0.23-0.69). Nothing
recovers more than about half the lost flux, so a wider mask or a different wing fit is not the missing piece
for stars brighter than G ~8 on the Pleiades; `--repair-stars` stays a cosmetic core fill, not photometry.

## A starless picture, not only data (2026-12-15)

`--remove-stars` wrote only a FITS: with nn the starless *linear* stack, which `--from-stack` refused
(no `RAWSTACK`), so no starless picture could be made from it. Now:
- The nn sidecar is written as a linear stack (`postprocess.starless_linear_header`: `RAWSTACK`,
  `STARLESS`, the stack's WCS and `COLCAL` scales; a full run adds the main FITS's cards afterwards,
  `complete_starless_header`), so `--from-stack <stem>_starless.fits` opens it.
- Phase 4 runs a second time, quietly (`uncertainty._quiet_args`, previews muted, no step snapshots,
  no early cache), on the starless linear stack (`postprocess._postprocess_starless`), and
  `save_final_preview` writes `<stem>_starless.jpg` with the run's stretch. Inpaint's sidecar is
  already post-processed and is only stretched. Eagle: +22 s; Black Eye (full run): +31 s.
- The desktop *Show without stars* shows that image (`starless_img` on `remember_final_preview`)
  instead of inpainting the finished picture and overwriting the JPEG.

Seen in the pictures (Eagle, Black Eye): the starless output's known defects are much more visible
once stretched -- dark discs and blue-rimmed crescents at bright stars on nebula, a blue square at a
cluster star, faint stars left. **Galaxy nuclei are removed as stars**: Black Eye keeps 0.13 / 0.38 /
0.62 of its light within 3 / 12 / 25 px of the nucleus (a dark, speckled core in the JPEG).

No per-detection test separates a nucleus from a star (unsaturated detections, peak >= 30 sigma):
- *Extendedness* (median of a 15 px box minus the 30-40 px ring, over the peak excess): nuclei
  0.13-0.29 (Black Eye, Whirlpool, M51b, Sunflower), but faint detections reach 0.1-0.5 and
  Orion's Trapezium stars on the bright nebula 0.9.
- *Core width* (area above half the peak, ring at 11-15 px, x the field median): nuclei x1.22-1.63,
  bright unsaturated Eagle stars x1.8-2.2, Andromeda field stars x1.6, nebula knots on Orion / Omega
  x3-7.
A fix needs another signal (the target's catalogue position and size, or training with galaxies'
nuclei as non-stars), not a threshold on one of these.

**Catalogue fix (2026-12-16, `src/gaia_dr4.py`).** After `remove_stars_nn`, `postprocess._protect_galaxies`
puts back each blob of the star layer (`img - starless`, above 1 sky sigma) whose peak lies within 3 px of
a Gaia DR4 galaxy candidate, grown 2 px and feathered. Black Eye: 1.00 / 1.00 / 1.00 kept within 3 / 12 /
25 px (was 0.12 / 0.34 / 0.57); 8 candidates restored, 0.07% of the frame changed; the bright star below
the galaxy stays removed. The catalogue needs filtering first: unfiltered, Orion's cone holds 3192
"galaxies" including G 9.5 nebula stars (DSC galaxy probability 0.9998) and the Pleiades a G 13.4 one
(BP-RP -0.1, position only), which was restored as a 2489-sigma star before the colour cut. The kept
candidates are DSC-labelled galaxies, probability > 0.5, parallax < 10 sigma (one-sided: M104's nucleus
reads -6.2 sigma), proper motion < 20 sigma (nuclei read up to 8.4), BP-RP > 0.5, and not position-only
brighter than G 15. Nuclei kept: M33, M51, M63, M64, M81, M87, M101, M104, M106; not in the table: M31's
nucleus, M82 (all its sources classified stars). Orion stack: 1 faint candidate restored (G 16.8, 0.004% of
the frame), Pleiades: 1 (G 20.6). Peak test: a star 4.4 px from a G 19.5 candidate on the Black Eye frame
stayed removed (WCS residual 0.2 px median against DR3). `--starless-process`'s split is unchanged.

## Galaxy nuclei, saturated holes and nebula defects (2026-12-16)

Inference fixes, no retraining. Scored with `tools/eval_star_n2n.py` on Eagle, Lagoon and Black Eye
(new metrics: `sat_hole` / `sat_hole_worst`, the hole depth at saturated stars, r = 24) and on the
stretched starless pictures.
- **Galaxy nuclei** (`galaxy_nucleus`, `keep_nuclei`, `nuclei_for`; only under `--galaxy-mode`,
  `--galaxy-center` honoured): the nucleus is the brightest smoothed peak near the fitted galaxy
  ellipse's centre; the removal is undone out to where the removed layer's radial mean falls below
  1% of its centre (feathered to 1.5 r). Black Eye keeps 1.0 / 1.0 / 1.0 / 0.97 of its light
  within 3 / 12 / 25 / 50 px (was 0.14 / 0.38 / 0.62 / 0.77).
- **Holes at saturated stars** (`_restore_saturated`, first in `fill_saturated`): the network
  over-subtracts a clipped star and the extrapolation doubles it; the data is put back where the
  removal's radial mean is >= 1 sigma, except inside a neighbouring donor's footprint. Eagle
  `sat_hole_worst` -23.7 -> -0.4.
- **Blue squares in the starless picture**: not in the linear data. The wavelet denoiser's chroma
  planes (bior1.3 synthesises with a box filter; the doubled chroma threshold left the coarse bands
  little but the approximation) rebuilt a small, strongly coloured leftover's colour as 16 px blocks.
  The chroma planes are now cycle-spun over 8 shifts with every row/column offset different
  (`denoising._CHROMA_SHIFTS`; shifts of a few px and all-multiples-of-4 sets did not remove
  them; a change clamp and a garrote threshold did not either). Sky chroma noise 10.2 -> 8.7,
  +1.7 s on a 5.4 MP frame. Applies to every image, not only starless ones.
- **Close pairs** (`nd_detect`): each star of a pair 11-18 px apart is pulled out of round by its
  neighbour (0.55 / 0.57) and the detector's 0.5 cut dropped both: the network left half of each
  and the star-layer guard put one's red core back. Elongated detections up to 0.75 are kept when
  another lies within `PAIR_R` (20 px); a lone elongated source (a galaxy) is not. A close partner of
  a saturated star peaking above 0.9 x the saturation level is saturated too
  (`SAT_PARTNER_FRAC`): as a donor it was over-subtracted into a dark blob and stopped the
  neighbour's restore. Lagoon's partners at 0.7-0.86 were removed well by the network and came
  back as blobs when made saturated at 0.5.
- **Dark discs at over-subtracted bright stars** (`fill_holes`): `guard_holes` floors an
  over-subtraction at ~2.3 sigma under the sky, a smooth disc after the denoiser. Within 16 px of a
  donor, a dip of the smoothed luminance 4 smoothed ring sigmas deep, >= 20 px, reaching the
  centre, is refilled like a residual core. The ring is 16-21 px out: the footprint's own edge
  (up to 40 px) on nebula hid a -3 sigma hole. An absolute depth gate (1 noise unit) filled dark
  lanes on Lagoon's bright nebula with speckle: dropped.
- Tried and dropped: a peak/flux test for stars clipped below 0.7 x the maximum (an Eagle stack
  clips at 90950, 60000 and 45205): it found them, but on Lagoon it made stars the network removed
  well saturated, and in bright nebula those are kept by design.

| | Eagle | Lagoon | Black Eye |
|---|---|---|---|
| hole (before -> after) | -1.88 -> -0.25 | -1.19 -> -0.74 | -0.30 -> -0.30 |
| sat_hole_worst | -0.38 -> -0.27 | -1.66 -> -1.09 | -0.74 -> -0.74 |
| faint_kept | 0.945 -> 0.945 | 0.911 -> 0.903 | 0.926 -> 0.926 |
| real_left faint | -0.08 -> -0.08 | 0.09 -> 0.13 | -0.09 -> -0.09 |

(before = with the saturated-hole restore already in.) Left: one Eagle disc whose depth sits right
at the gate (-4.0 smoothed sigma); saturated stars in bright nebula are still kept whole; spikes and
reflection rings.


## Reflection rings and the saturated-star fill (2026-12-16)

On the Pleiades (Origin, 339 frames) each removed saturated star left a darker disc with a bright
crescent on one side: the radial halo model cannot describe an off-centre reflection ring or a
lopsided halo, and the fill's edge showed. Inference only; in `fill_saturated`:
- **Ring / lopsided halo** (`_subtract_asymmetry`): in polar coordinates, after a 15 deg angular
  median (drops stars and spikes), each radius is fitted with harmonics 1-2, smoothed along the
  radius, out to the lit halo's radius. A nebula gradient is also a first harmonic but grows with
  radius: its slope is taken from 1.0-1.3 x that radius and only the excess subtracted. Skipped with
  another saturated star inside the fit (beside Alcyone it subtracted a 250 px arc).
- **Halo at each pixel's own radius** (`_subtract_halo`): one value per 2 px ring left a
  +40 / 0 ADU sawtooth 40-70 px out. Interpolated between ring centres, each ring then shifted back
  to its own median: plain interpolation of a convex halo over-subtracted (Lagoon `sat_hole`
  -0.05 -> -0.32).
- **Crescent** (`_crescent_radius`): a sharp bright residual touching the core grows the fill over
  it (at most 60 px); not beside another saturated star (Lagoon's 26 px pair became a -3 sigma disc).
- **Band**: the feather band takes the fill's level but keeps its own texture (a smooth band halved
  the noise and outlined the disc). Its level is a 3 px blur of the pixels outside the core only;
  with the core in the blur the star's leftover pushed the band dark (Lagoon worst -3.0).
- **Fill noise**: the statistics of a 10 px ring outside the band (sigma, lag-1 and channel
  correlation, `_ring_noise`), high-passed at 3 px and capped at the fill's photon noise. White
  noise was denoised smoother than the sky (a dark disc after the black point); unfiltered halo
  residue read as correlation (coarse blotches the denoiser kept).

`tools/eval_star_n2n.py`'s hole profile now uses 3 px annuli: with 1 px bins the innermost (1-8
pixels) measured the fill's noise, and the old fill, raised +0.5-0.7 sigma above the sky over its
inner 8 px (median of 70 Lagoon stars), scored better than a level one. Before -> after, both with
3 px annuli:

| | Eagle | Lagoon | Black Eye | Pleiades |
|---|---|---|---|---|
| sat_hole | 0.05 -> -0.04 | -0.05 -> -0.08 | -0.08 -> -0.08 | -0.08 -> -0.12 |
| sat_hole_worst | -0.22 -> -0.13 | -0.92 -> -0.99 | -0.31 -> -0.50 | -0.47 -> -0.53 |
| hole | -0.03 -> -0.03 | -0.10 -> -0.08 | -0.09 -> -0.09 | -0.18 -> -0.13 |
| faint_kept | 0.945 -> 0.945 | 0.903 -> 0.899 | 0.926 -> 0.926 | 0.927 -> 0.926 |

Angular non-uniformity of the halo region (33 isolated saturated Pleiades stars, median) 0.32 ->
0.27. Fill noise / sky noise within 6 px of Lagoon's saturated cores: median 0.88 -> 0.77, 90th
percentile 3.5 -> 1.2. Diffraction spikes were already subtracted (`_subtract_spikes`). Left:
saturated stars in bright emission (`SAT_SKIP_BG`) are kept whole, rings and all.

**Re-scored 2026-12-25 on the way to main** (the two sections above sat in side branches: PRs #438 and #440 never
reached main). Same tool, main -> merged: Black Eye 2026-03-14 `hole` -1.70 -> 0.00, bright `inject_left` -0.072 ->
0.002, `sat_hole_worst` -0.13 -> -0.15; Pleiades 2025-10-11 `hole` -0.46 -> -0.23, `sat_hole_worst` -0.60 -> -0.72,
`faint_kept` 0.944 -> 0.942. Black Eye's nucleus without the catalogue: 0.51 / 0.71 / 0.82 -> 1.00 / 1.00 / 1.00 within
3 / 12 / 25 px. With both on, `keep_nuclei` runs first and `_protect_galaxies` handles the field's other galaxies.
