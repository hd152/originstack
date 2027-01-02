# Gas layers: hydrogen and oxygen maps from the stars' own colours

`--gas-layers` (`src/gas_layers.py`, 2026-12-22, opt-in) takes stacks of one target made without a narrowband filter and
through a dual-band one, and splits every pixel into starlight, hydrogen and oxygen. No learned model, no star removal,
nothing drawn in: each map is a linear combination of the stacks' own channels, then cleaned.

```bash
python originstack.py -d TARGET/ -o NAME.fits --gas-layers                  # TARGET/ holds the sessions, a folder each
python originstack.py --gas-with REGULAR.fits DUALBAND.fits -o NAME.fits    # stacks that are finished already
python originstack.py --from-stack NAME.fits -o NAME_soft.fits --gas-strength 2
```

About 35 s and 1.3 GB for two 6 Mpx stacks, besides stacking and Phase 4.

## How it runs

1. Every session (and every FILTER within one) is stacked on its own, linear (`cli._process_directory`, `gas`).
2. `stack_kind` tells the filter from the stack's own stars, because the Origin heads every filter 'Clear': a colour without
   stars is blocked; stars that differ little in colour (`MIN_COLOUR_SPREAD`, 0.06 mag) are behind a dual-band filter
   (16 real regular stacks 0.068-0.157, 6 dual-band ones 0.032-0.052); the rest by the slope of red. A FILTER header is
   believed only when it names a dual-band filter (DWARF 'HO', Seestar 'LP'). A stack made since issue #653 says it itself:
   `FILTKIND` in its header, from the same test, and that is believed.
3. Sessions of one kind are combined (`cli._merge_stacks`, what a hierarchical run uses). The picture is built on the
   unfiltered stack; one through a light-pollution filter is the base only when more than four times deeper. M33 on its
   broadband stack had duller star colours and false gas at an edge.
4. `make_layers`, `save_layers`: the maps go beside the base stack, which is not changed (`GASLAYER = T` in its header).
5. Phase 4 adds `--gas-strength` times the gas (`finished_with_gas`), so `--from-stack` and the slider in the window change
   it later. The settings are the dual-band session's. For a nebula the sky measured here (on every 8th pixel in
   `NAME_hydrogen.fits`, extension SKY) comes off instead of background extraction, which takes faint gas for sky; SCNR
   and the gray locus are off: SCNR turned the Veil's oxygen from teal to dull blue, and the gray locus on a sky pedestal
   turned a stack without Gaia calibration blue all over. A galaxy gets compact gas only and keeps the normal steps
   (with the sky surface instead, M33 had a red glow in a corner).

Without both kinds the sessions are combined as usual, and the log says what is missing.

## Method

A star of any temperature behind any dust lies on one curve in log-colour space,
`ln F_c = ln F_G + alpha_c + beta_c t` with `t = ln(F_G / F_B)`. The field's own stars give `alpha_c` and `beta_c` for
every channel of every stack, so filter, sensor, white balance and air are calibrated by the picture itself. Then per
pixel, with the noise covariance measured in empty apertures:

    y = S rho(t) + D rho'(t) + H h + O o

`S` starlight, `D` its first-order colour error (prior `|D| < 0.12 S`), `H` hydrogen, `O` oxygen. Solving for `D`
makes the line maps blind to a small error in the star colour, the trick used to null foregrounds in microwave
background maps. One stack has three channels, enough for one gas map with H-alpha positive and [OIII] negative; the
prototype made it and it was not worth finishing (below), so the app wants two stacks. Behind a dual-band filter H-beta falls in the [OIII] band: "oxygen" is [OIII] + H-beta.

Relatives, none of which does this: continuum subtraction with one factor per image (Siril, PixInsight), the
reddening-free Q index, stellar locus regression, constrained ILC.

## Measured, not assumed

- **The header does not say which filter was used.** The SV240 and a broadband filter are both headed `FILTER = 'Clear'`, and
  3 of the 11 sessions headed `Nebula` have the sky colour of the broadband one. By colour and brightness of the raw sky,
  217 of 308 sessions fall in three groups: none (84), broadband (87), SV240 (46). Among stacks solved together the stars tell them apart:
  the slope of red against blue-green is 0.57-0.81 without a filter and 1.21-1.47 behind the broadband one, and behind the
  SV240 green and blue follow each other (`filter_of`).
- **White balance depends on the filter**: stack / raw for red is 1.46 without one, 1.81 broadband, 1.85 behind the SV240
  (`CHANNEL_SCALE`). One set of numbers for all was wrong.
- **The SV240 stack gets 0.70 of the hydrogen light and 1.0 of the oxygen light** of the other stack per exposure
  (`THROUGHPUT`; fitted on five targets, leftover within 5-20% of each one's own best). Without the filter red also catches
  [SII] at 672 nm. With 1.0 for both, California showed "starlight" where there is only gas.
- **No place can be darker than the sky.** Slightly over-subtracted corners came out as negative starlight, made up for with
  false oxygen (the teal corners of the first California map). `sky_level` puts that back.
- **A nebula that fills the frame passes for uneven sky.** Where sky blocks differ from a plane by more than 5 times what they
  differ from their neighbours (7-8 for California and Orion, below 4 elsewhere) the darkest part is the sky.

## Results

Against the Northern Sky Narrowband Survey (NSNS DR0.2, read through CDS hips2fits; its HiPS record says CC BY-NC-SA 4.0) in
4x4 px bins, stars masked; correlation with the line's own map:

| Target | Stacks | Hydrogen | Oxygen |
|---|---|---|---|
| Veil, eastern | 8 min broadband + 20 min SV240 | 0.89 | 0.94 |
| California | 25 min broadband + 14 min SV240 | 0.97 | none there |
| Dumbbell | 2.7 min broadband + 7 min SV240 | 0.99 | 1.00 |
| M33, galaxy | 59 min none + 126 min SV240 + 94 min broadband | 0.52 | 0.53 |
| Trifid (against VPHAS+ H-alpha and r) | 22 min none + 12 min SV240 | 0.997 | no reference |
| Orion, Horsehead, Rosette: one stack | 17 / 43 / 21 min none | 0.90 / 0.70 / 0.68 | - |

Bright stars leave a median of 0.5% of their light in the Veil's hydrogen map and 0.2% in the oxygen map (scatter 5% and 3%).
M33's number is low because most of the frame holds knots at the noise level; the bright ones match one to one.

**Is the finished picture better than the SV240 stack alone?** Judged by eye against the user's own finished pictures, with
the same saved settings: Veil and M33 clearly better (faint gas, natural star and galaxy colours), California a little
(brighter, the same structure), Trifid about equal, Dumbbell worse (its other stack is under 3 minutes and noisy).
A first comparison against plain default finishing looked far better for the combination and was unfair: the defaults
subtract nebulosity that `--auto` keeps.

## A real raw pair: DWARF mini, Rosette (2026-12-23)

NGC 2237, one evening, 15 s at gain 60, alt-az: 757 `Astro` subs (3 h 9 min, thin cloud after 00:20) and 230 `HO` subs
(57 min), with the scope's own `CALI_FRAME` library. Folder run, flats per filter, `stack_kind` right on both. Correlation with
NSNS DR0.2 as above, maps smoothed by 2 px, on the sky all four `Astro` stacks share:

| `Astro` stack | Hydrogen | Oxygen |
|---|---|---|
| 446 subs: the field turned 70 deg and frames beyond 20 deg were dropped | 0.98 | 0.61 |
| 715 subs, large turns accepted (`registration.credible_fit`), 1681x889 px | 0.97 | 0.70 |
| the same 715 subs, cropped to 1049x961 px | 0.97 | 0.86 |
| 743 subs in four blocks of 47 min, merged (cropped to 833x809) | 0.97 | 0.90 |
| 688 subs with the limits only raised, no covered crop: false bands in the corners | 0.93 | 0.70 |

The oxygen score followed the crop more than the depth (0.70 or 0.86 from the same subs), and the map was cut into
hard-edged patches. The separation was right, the cleaning was not: `clean_layer` dropped smooth glow under 1% of the sky
(`SKY_LEFT`, set on Origin stacks), and this nebula's oxygen is about that bright. The limit is now 3 sigma of the
unevenness measured in the map itself (`UNEVEN`), never above the 1%. Correlation with the survey's [OIII], star-free,
both smoothed by 8 px (not the scale of the table above):

| Oxygen map | as separated | 1% limit | 3 sigma | 2 sigma | 1 sigma |
|---|---|---|---|---|---|
| Rosette, 1681x889 px | 0.93 | 0.65 | 0.95 | 0.94 | 0.93 |
| Rosette, cropped to 1100x889 px | 0.91 | 0.75 | 0.90 | 0.90 | 0.90 |

At 1 and 2 sigma the crop fills with false glow. The Veil, California and Dumbbell skies are uneven enough that the 1%
still decides. The green light still follows hydrogen a little more than [OIII] alone would: H-beta is in the band.

## The glow round bright stars (2026-12-27, issue #653)

The Pleiades null test (no gas; 2026-11-02 stack through the SV240 against an unfiltered one) had a teal disc round
Alcyone and smaller ones round the other bright stars. These notes used to guess at a reflection in the filter. It is
**thin cloud**: in the raw frames Alcyone's glow at 150 px was 0.2e-3 of the star's light at 20:37, 1.7e-3 at 21:36, when
all stars had also lost about 30% of their light, and 0.2e-3 again at 22:34. The glow is round, centred on the star, falls
smoothly to nothing at 300-350 px, is strong in green and blue and weak in red, and holds about 4% of the star's
dual-band light. Divided by the star's brightness it is the same for Alcyone, Electra, Maia and Merope within 1.3 times.

A real reflection exists too: a disc of about 260 px radius with a sharp edge round Vega and Arcturus. It is too faint to
matter for stars of magnitude 3, and it is not modelled.

So `star_glow` measures one profile per line map from the picture itself (the glow changes from night to night, so no table
can hold it) and takes it off each star in proportion to its brightness. It does so only when it cannot be gas:

- at least three bright stars, the brightest among them, whose glow over brightness agrees within 1.6 times (`HALO_ALIKE`);
- the glow falls outwards, is round in eight sectors, and is at most half of the star's own light there (`HALO_SHARE`);
- a star whose own glow is under a third or over 1.6 times the usual is left alone. Merope is one: the frame's edge
  cuts it in half, so its brightness cannot be measured.

| Pleiades, oxygen map (there is none) | before | after |
|---|---|---|
| frame over 5 ADU | 6.29% | 0.60% |
| over 20 ADU | 5.20% | 0.22% |
| over 100 ADU | 0.37% | 0.01% |
| mean light | 3.19 ADU | 0.17 ADU |
| mean light over 400 px from the bright stars | 0.05 ADU | 0.05 ADU |

Hydrogen hardly changed (0.86% to 0.84% over 5 ADU). In the other eight pairs (Veil, California, Lagoon, Omega, Dumbbell, Trifid,
M33, Rosette) the bright stars do not agree on a glow: nothing is taken off and both finished maps are the same bit for bit, so
the survey numbers above hold. What is left in the Pleiades: spokes within 45 px of the clipped cores, a few red specks near Alcyone, Merope's glow.
The zero level of a profile is the lowest place in its outer half, not its end, where the next star's glow comes in.

**Checked again from raw frames (2027-01-02), and less good.** The table above is one pair of finished stacks, with the glow
looked for out to 400 px. Every fifth sub of the same dual-band night (67 stacked) against 68 unfiltered subs of 2025-10-11 had far
more glow, and it fell until about 600 px. At 400 px a wide plateau round Alcyone stayed, so `HALO_REACH` is now 550. Share
of the oxygen map over 5 ADU (over 20 ADU):

| Pleiades, dual-band subs | before | 400 px | 550 px |
|---|---|---|---|
| whole night | 37.8% (21.0%) | 24.2% (8.2%) | 8.1% (1.7%) |
| hazy part, 21:10 to 22:00, 30 subs | 43.9% (25.9%) | 32.4% (12.8%) | 15.0% (2.7%) |
| clear part, to 20:50 and from 22:20, 16 subs | 1.8% (0.4%) | nothing found | not run |

The last two rows are the same night and the same base, so cloud it is.
700 px was a little worse than 550 and 850 about the same. With a base through a light-pollution filter (2025-12-27) 21.9% stays (37.8%
before) and hydrogen is wrong over 38.9%, glow or not: there the reflection nebula passes for gas.

At 550 px nothing is taken off in Trifid, California (the same hazy night as the Pleiades), Dumbbell and eastern Veil, each
stacked again from raw (the Trifid's regular stack was a finished one). Lagoon, Omega, M33 and Rosette were tried at 400 px only.

## White balance and filter in the header (issue #653)

Every stack now carries `WBGAIN_R/G/B` (what white balance multiplied each colour by, median of the frames), `WBSPREAD` (scatter
of R/G and B/G over the frames, as a share) and `FILTKIND` (none, broadband, narrowband, hydrogen, oxygen; not for mono and
comet stacks or too few stars). A merge has the gains of its reference, whose scale it is on, and no `FILTKIND` when
another stack names a different one (when sessions are combined, also when one names none). `make_layers` uses `FILTKIND`; stacks without it are judged by their stars as before.

**The gains are saved but not used for the line colours.** Gain times colour calibration gave a worse fit than `CHANNEL_SCALE` in
all six pairs tried (left over with the best throughput for each; the last column with 0.70 / 1.0):

| | Table | Gains | Table, 0.70 / 1.0 | Gains, 0.70 / 1.0 |
|---|---|---|---|---|
| Veil | 8.6% | 9.9% | 8.8% | 10.3% |
| California | 6.2% | 6.6% | 7.3% | 8.0% |
| Dumbbell | 7.4% | 9.4% | 8.8% | 11.7% |
| Trifid | 7.1% | 8.7% | 9.1% | 10.4% |
| Lagoon | 5.1% | 10.2% | 9.6% | 16.2% |
| Omega | 6.3% | 11.4% | 8.3% | 13.7% |

Red over green comes out as 1.05-1.17 behind the SV240, where the table has 1.85. The likely reason is the flat, which has a
colour of its own and divides it into every frame. That was not tested: the raw sessions were not at hand.

**The learned vignette store is not split by filter.** It is read before the first frame is processed, and the filter is known only
from the finished stack's stars. Existing stores do not say which filter a session had, and splitting would bring many
cameras back under the five sessions a map needs. Nobody has measured that the shape differs between filters.

## Does it need the SV240?

No, as far as this can be tested without frames through another filter. The Veil and Dumbbell pairs were solved again with the
numbers of filters and cameras they were *not* taken with; correlation with the survey, and strength of the gas light against
the default run:

| Numbers used behind the dual-band filter | Veil H / O | Dumbbell H / O | Strength, H and O |
|---|---|---|---|
| as measured: throughput 0.70 / 1.0 | 0.893 / 0.940 | 0.987 / 0.999 | 1 |
| 1.0 / 1.0 | 0.889 / 0.944 | 0.988 / 0.999 | 0.66-0.69, 0.91-0.94 |
| 0.9 / 0.9 | 0.892 / 0.942 | 0.989 / 0.999 | 0.76-0.81, 1.05-1.10 |
| 0.5 / 1.0 | 0.893 / 0.936 | 0.985 / 0.998 | 1.38-1.45, 1.06-1.11 |
| 0.7 / 0.7 | 0.896 / 0.938 | 0.992 / 0.998 | 1.10-1.25, 1.53-1.64 |
| white balance of an unfiltered stack | 0.894 / 0.941 | 0.987 / 0.999 | 1.27-1.30, 1.02-1.03 |
| a sensor whose colours overlap more (both stacks) | 0.879 / 0.938 | 0.978 / 0.999 | 0.96-0.99, 0.94-1.00 |

The pattern stays within 0.993 of the default run's in every case. The starlight is calibrated by the field's stars anyway; the
line numbers mostly set how strong the gas comes out, which `--gas-strength` changes too. So no table of filters is needed, at most
one strength per picture. This says nothing yet about faint gas in a galaxy (M33), where the lines are near the noise.

## Limits

- Needs a decent stack without the narrowband filter: 20-30 minutes, not 3.
- With fewer than three bright stars, or with gas round them, a glow from thin cloud stays in the maps as false gas. After
  thick haze part of it stays in any case (8% of the frame in the Pleiades): leave hazy subs out of the dual-band session.
- Clusters, reflection nebulae and gas-poor galaxies gain nothing. In a galaxy only compact gas is kept: blended starlight is
  not quite the mix of the foreground stars and leaves a few per cent of itself as false diffuse gas.
- Smooth glow under 1% of the sky (less over a flat sky, `UNEVEN`) or 4% of the local starlight is not claimed, so the
  faintest gas can end in hard-edged holes. An over-exposed nebula core is filled smoothly from its surroundings.
- The sharper stack is blurred to the softer one: a star shape that covers both in every direction. Matching mean widths only
  left a double dot at every bright star when the two were stretched in different directions (Trifid).
- Line colours, scales and throughput are for the IMX178 and the SV240. With another camera or dual-band filter the gas map should
  keep its pattern and only its strength be off (see above); the DWARF mini's Duo-Band filter bears this out (below), others are untried.
- A filter for one line only is recognised by the colours in which the stars are missing (`CLOSED`), and the other gas comes from
  the remaining stacks, so it is only as good as they are. Tried on imitations made from the Veil's SV240 stack, not on real
  frames, against the dual-band result: [OIII] only, hydrogen 0.88 and oxygen 0.98; H-alpha only, hydrogen 0.95 but oxygen
  0.56 with a quarter of the light. Before this the blocked gas came out as "none there".
- One stack without any narrowband filter is not worth finishing into a picture: Orion, Horsehead, Rosette and California at
  strength 5 and 1.5, against the normal `--auto` picture of the same stack, were no better by eye (red cast, fewer faint
  stars), except that the Rosette showed more at 5, and at 1.5 it came out blue.
- The app's folder run was tested from raw frames only on frames made from the Veil's two stacks (12 each, dithered, new noise);
  the pairs above went in as finished stacks.
- Without a WCS (offline, no star catalogue cached) the stacks are aligned by their star pattern, which needs one pixel scale.

## Tried and dropped

- A quadratic surface through the finished line maps as their zero: took real hydrogen (California fell from 0.88 to 0.50).
- A floor of 2-3% of the sky for smooth glow: also cut real oxygen in the Veil (0.94 to 0.91 and 0.88).
- Fitting the filter's throughput anew for each picture: starlight and gas trade off, M33 went to negative starlight.
- Threshold denoising alone: blobs and rings. Part of the measured texture stays where gas is found.
- Finishing a nebula with the normal background removal: it takes one that fills the frame for sky.
- `--bg-method plane` on the SV240 stack alone: next to no difference to the default.
- Adding the gas at the sharper stack's own sharpness (2026-12-27, measured, not built). Both stacks are brought to 3.7-5.5 px, the
  sharper one has 2.7-4.4. Detail that both stacks show at the same place, although their noise is independent, is real: in the
  Veil's hydrogen 3-5% of the gas, in the Trifid's bright parts 1-4%, in California and the Lagoon under 1%, in the Veil's oxygen
  none. Three quarters or more of the fine detail in the dual-band stack there is noise. The numbers are somewhat too low, since the
  other stack is itself softer.

## Next, if it goes further

1. The flat's colour in the header beside `WBGAIN_*`, and then the comparison with `CHANNEL_SCALE` once more.
2. The spokes round clipped star cores, the largest false signal left.
