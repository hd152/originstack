# Finishing after the stretch: the *Finish* tab and `--look`

Until 2.33 OriginStack ended at the stretch; curves, sharpening and saturation were left to another
program (PixInsight's CurvesTransformation, ColorSaturation and MultiscaleLinearTransform, GIMP,
Photoshop). `src/finish.py` does that part without leaving the app: *Finish* tab (live), *Apply and
save* (full size), `--look FILE` (command line).

## Rules of the design

- **Settings, never pixels.** An edit is a small dict (`finish.clean`), one key (`finish`) of the
  stretch kwargs that already travel everywhere (`fs['kw']`, `preview_stretch_kw`,
  `render_preview_rgb_float`). Undo, *Saved looks*, hold-B, a Phase 4 re-run and the before/after of a
  step came with it. A neutral state returns the same array.
- **One fixed chain**: detail (fine, medium, large) -> brightness curve -> red, green, blue curves ->
  saturation -> single colours. The order is not a setting.
- **No masks to make.** Stars and noise are handled inside (`protect`, on by default). Off gives the
  plain layers, for the Moon, the Sun and planets.
- **Display only.** The FITS and everything measured on it never see it.
- Pictures along the way (Phase 1 thumbnails, the raw stack, step previews, `--export-frames`) take a
  look's stretch and not its finishing: a curve is made for one picture. The slots `final` and
  `live-stack` take both, as their files do.

## Detail without rings: line openings

A layer is the difference of two blurs (sigma 1.5, 4, 11 real pixels). Lifted as it is, a star gets a
dark ring. So the layers come from a copy whose stars are cut down to their surroundings: the highest
of four grey openings along lines of 15 px (across, down, both diagonals). A star is short in every
direction and goes; a filament is long in one and stays. Synthetic scene, gain 1.5:

| Source of the layers | structure | filaments | dark ring | star core |
|---|---|---|---|---|
| the picture itself | 1.57x | 2.20x | 2.82 | +144 |
| guided filter | 1.54x | 2.06x | 0.54 | +133 |
| opening with a square | 1.18x | 1.08x | 0.17 | +2 |
| **four line openings** | 1.54x | 2.07x | 0.39 | +9 |

## Detail without noise: two measures

A layer is lifted by `max(0, 1 - k * noise^2 / local energy)`, `k` = 2 (`_NOISE_SHARE`). The noise of a
place is that of the linear picture times the slope of the stretch there (`_Stretch`, read off the
pixels). Measured on the display itself it is wrong at both ends: the sky's is half clipped away
(M101: 1.7x too low), and in the highlights the slope is down to 0.06 of the sky's (Trifid), where the
sky's figure would hide real detail.

**The sky's noise is not the noise of the picture.** The first version scaled only the sky's. On the
M31 stack after `--deconvolve nn` the bright parts hold 3 to 28 times the sky's fine noise (photon
noise, and a network that cleans the sky more), and *Fine* turned the dust lanes into black speckle.
`_Noise.rise` measures it place by place: the scatter at the scale of single pixels (`_grain`, the
kernel [1 -2 1] both ways) in 12 px squares, against the sky's. Noise is there and in the fine layer in
much the same ratio all over a picture (sky against the noisier places: M31 1.7 and 2.1, Veil 3.3 and
2.7, Trifid 5.0 and 3.7, M101 2.2 and 1.7), while light that came through a telescope is hardly there
at all. Details that mattered:

- The ratio is taken where the grain is well above the sky's, when there are such places: a denoised
  sky can have another kind of noise, and in the scene below its ratio (8.9 instead of 1.6) shut the
  bright parts completely.
- The scatter is a median one. Energies averaged over a window counted stars as noise, and in the
  crowded Veil field *Medium* did less than it should between them; masking the stars instead took
  the noise peaks of bright parts for stars.
- The coarser layers take part in the growth by 0.6 of the fine ratio (white noise 0.16, M101's
  noisier places 0.5). Their own ratio cannot be read off a picture: on M31 it is twice the fine one,
  and that is the galaxy.

Scene with known truth, slider at 60 (noise in a smooth bright patch; signal to noise of the
structure, both against the unfinished picture):

| Noise | Layer | sky's noise only | with `rise` |
|---|---|---|---|
| grows with the light | fine | noise 2.36x, S/N 0.75x | 1.00x, 1.15x |
| | medium | 1.74x, 0.95x | 1.00x, 1.09x |
| the same, sky denoised | fine | 2.33x, 0.72x | 1.00x, 1.04x |
| | medium | 1.74x, 0.94x | 1.00x, 1.07x |
| the same everywhere | fine | 1.00x, 1.25x | 1.00x, 1.27x |
| | medium | 1.12x, 0.80x | 1.05x, 0.81x |

Where the noise is even over the picture, *Medium* still lifts it along with the structure it sits on
(true detail 1.7x, its noise 2.1x).

M31's dust lane at *Fine* 80: pixel-to-pixel scatter 1.9 of 255 before, 6.7 with the sky's noise only,
3.1 now. `k` 1.5 left 3.8 and 2.5 leaves 2.6, for 1.19x, 1.13x (`k` 2) and 1.10x of true detail in the
scene whose noise grows with the light.

## Colour

Saturation scales what differs from grey of the same brightness, so brightness and hue stay, and a
pixel stops at the edge of the range instead of clipping one channel. With `protect` colour is lifted
only where it stands 2 to 5 sigma out of the sky's colour noise. The six bands are 60 degrees apart
with straight lines between them.

There is **no highlights slider**. Pulled down, a core the stretch has already faded to white turns
grey (M31). *White point* and *Highlight protection* do it on the linear data and keep the colour.

## The live preview

The editor renders every n-th pixel (see [qt-ui](qt-ui.md)). Detail layers made from those pixels
alone were wrong: *Medium* 0.40 to 1.36 of the saved effect, *Large* 0.45 to 1.00, and *Fine* next to
nothing at every 5th pixel (M31, M101, Veil, Trifid). So the full picture goes through the stretch's
own curve, is blurred at its own size and only then sampled (`FullPicture`; openings and noise do not
depend on the stretch and are worked out once, when the tab opens). Effect on the copy against the
full render at the same pixels, slider at 60:

| | M31 1/3 | M31 1/5 | Veil 1/3 | Veil 1/5 |
|---|---|---|---|---|
| Fine | 1.07x | 1.16x | 1.16x | 1.25x |
| Medium | 1.00x | 1.01x | 1.00x | 1.06x |
| Large | 1.00x | 1.00x | 1.03x | 1.07x |
| Saturation | 1.00x | 1.00x | 1.01x | 1.04x |

A stretch that is no curve (CLAHE, `_MAX_MISFIT`) falls back to the copy's own pixels.

*Fine* can only be judged at real pixels. Zoomed in, the part in view is rendered at full size and laid
over the copy (`finish_part`, `ImageView.set_part`), at most 1.6 Mpx. `Whole` holds what the cut-out
must know of the rest: noise, the curve, some quiet sky. Against the full render: the same for detail;
for colour 99.9% of the pixels within 0.5 of 255 and single ones up to 4 (Trifid).

Times on a 16-thread laptop, 5.3 Mpx (M101):

| | full size | every 3rd pixel | every 5th pixel (drag) |
|---|---|---|---|
| stretch | 2.1 s | 228 ms | 81 ms |
| detail, all three | 1.4 s | 226 ms | 106 ms |
| brightness curve | 0.26 s | 34 ms | 17 ms |
| colour, with a single colour | 0.44 s | 52 ms | 24 ms |

The stretched copy and the detail layers are kept between edits, so dragging a slider or a curve
point takes 45 to 75 ms in the app (M31). The blurs use the native kernel; the openings (scipy) and the
per-pixel arithmetic (numpy, up to six threads) have none yet.

## Look files

*Apply and save* writes `<stem>_look.json` beside the picture: `STRETCH_KEYS` of the settings used, not
the run's own noise scale, sky reference or object position. `--look FILE` reads it (checked while the
command line is parsed, so a wrong file does not cost a run) and goes over the stretch flags and over
`--auto`. A file may name only some settings; an unknown one is reported and left out. It is not in the
stack fingerprint: a checkpoint stays valid.

## Planetary, lunar and solar stacks (2026-12-25)

`planetary.save_result` keeps its picture for the editor with the "stretch" `stretch_editor.PLANET`
(`planetary.display`: two-layer unsharp mask on the linear stack, black and white points from the stack
before sharpening, gamma 1/1.2). It is not in the stretch list: it goes with the picture, and
`kw_for_render` neither takes it for a star field nor leaves it on a planet. Its settings are
`PLANET_KEYS`: `sharpen` (the mask's strength, 0-6, 1.5 as before) and `finish`.

- The window shows the *Finish* tab alone, with the sharpening and the saved looks on it
  (`StretchEditor._set_planet`); *Protect stars and sky* starts off, so the layers are the plain ones.
- `UIEvents._live_planet` renders at full size and reduces only the JPEG. Every n-th pixel of a sharpened
  picture shows neither its detail nor its noise.
- A look saved from a planet holds no stretch; on a star field only its finishing is used, and the other
  way round.
- Not compared with RegiStax's six layers yet: that needs real video (`planetary-test-data.md`).

## Not done

- Crop and rotate, hand-made masks, arithmetic between images (PixelMath).
- Opening a planetary FITS again in the editor: only the run that made it keeps the picture. With several
  videos in one folder that is the last one.
- `--starless`: the finishing works on the picture with its stars. *Without stars* in the viewer shows
  the same finishing on the starless picture, not edited live.
