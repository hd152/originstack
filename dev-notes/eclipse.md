# Total solar eclipse mode (`originstack.py eclipse`)

Goal: someone drops in the photos of totality and gets a finished corona picture, tested by May
2027, for the eclipse of 2027-08-02. Milestone 1 (simulator, and a command that imports, aligns
and merges) built 2026-12-24: a **linear** picture. The corona filters (milestone 2, issue #650)
followed on 2026-12-27: the JPEG beside the FITS is a finished picture.

    python tools/simulate_eclipse.py sim/ --contact
    python originstack.py eclipse sim/ -o corona.fits -v

| Piece | What it does |
|-------|--------------|
| `src/eclipse_frames.py` | Reads RAW/TIFF/JPEG with exposure, ISO, f-number and time to a fraction of a second; finds the Moon (`find_moon`); keeps a crop in the file's own samples; `linear_rgb`; `group_brackets` |
| `src/eclipse.py` | `align` (Sun from the corona itself, `match_corona`), `merge`, `save`, the command |
| `src/eclipse_filters.py` | The finished picture: `plain_rgb` (the logarithmic view), `finished_rgb` (`PRESETS`, strength 0 to 100) |
| `tools/simulate_eclipse.py` | Brackets with a known true corona, as DNG, TIFF or JPEG files |

## In the desktop app

*File > Merge solar eclipse photos…*, also a button on the empty picture: choose a folder, then a look and
its strength (`qt_app/eclipse_dialog.py`, remembered as `eclipse_preset` and `eclipse_strength`), and
`RunManager.start_eclipse` runs `['eclipse', ...]` in the run's own process like any stack
(`run_eclipse_desktop`). The picture is written beside the photos' folder and never replaces an
earlier one (`default_output`). None of the Setup form applies. The result is published as a plain
picture (`publish_image`), not `remember_final_preview`: the stretch editor, Phase 4 switches and
share card are for star fields. `_track` reports progress and checks Cancel between two photos.

## Where it departs from the plan, and why

- **Prominences are aligned on the Sun, not on the Moon.** They stand on the Sun. The Moon only
  covers and uncovers them. What belongs to the Moon is its own disk (earthshine).
- **The Moon's limb does not give the Sun's position.** The offset between the two changes during
  totality. The corona is matched directly instead: the logarithm of two exposures differs by a
  constant, so shift, rotation and brightness ratio come from one least-squares fit. No location,
  clock setting or ephemeris is needed. The limb places only the shortest exposures, which show
  next to no corona, using the Moon's path measured on the others (or, in a lone bracket, a photo
  taken within 4 s).
- **No noise-floor cut in the merge.** Keeping only values above 2 sigma makes a signal of 1 sigma
  read 2.5 x too bright (0.5 sigma: 4.9 x), so the outer corona would glow. Inverse-variance
  weights do the job without the bias.
- **The crop keeps 4 Moon radii each way** (a square 8 wide), as the file's 16-bit mosaic. As float
  RGB, 30 such crops of a 400 px Moon would need 4 GB; as they are, 0.7 GB.
- **Not the engine's usual demosaic.** On a signal below the noise (true 5, 9, 3 at noise 20) RCD
  gave 10.5, 20.9, 12.1 and `debayer_malvar`'s green equalisation 12.4 for the 9. The bare Malvar
  filter is linear and keeps the mean.

## Measured on simulations (2026-12-24)

True values are known, so these are errors, not scatter against ourselves. Moon radius 62 to 103 px,
14 to 21 photos, 1/1000 to 4 s:

| | Result |
|---|---|
| Sun's position per photo | 0.004 to 0.010 px rms, worst 0.025 px |
| Rotation (tripod) | 0.003 to 0.005 degrees rms |
| The Moon's slide | 0.49 to 0.50 arcsec/s (true 0.50) |
| Brightness, 1.1 to 3.9 Moon radii | within 0.5% in every channel (DNG), 0.1% (TIFF, JPEG) |

- A diamond-ring photo left in the reference while the others were aligned pulled its neighbours
  0.10 px aside; `align` drops such frames, then aligns again (0.02 px).
- Seven 16 MP DNGs with a 405 px Moon: 28 s, peak 1.2 GB over the start, 23 MB kept per photo (on a
  busy 16-thread PC; the merge is most of it).

**The simulator is kinder than an eclipse.** It has no atmospheric blur, lens glare, thin cloud,
smearing within an exposure or curved field, its sky is flat, and its JPEGs follow sRGB exactly,
which cameras do not.

## First real session (2026-12-24)

8 April 2024, a Nikon D7100 at 600 mm f/8, ISO 100, tracked but nudged by hundreds of pixels: 409 NEFs, of which 53
cover 155 s of totality at 1/25, 1/13 and 1/6 s only. The Moon is 718 px in radius, so the frame
ends about 2.2 radii out. They stay off the
repository. **Data: Reid Piercey, NASA Eclipse Megamovie 2024**
([eclipse-test-data](eclipse-test-data.md)).

| | Result |
|---|---|
| Whole folder | the 356 partial phases and other shots refused, all 53 of totality kept |
| The Moon's slide | 0.50 arcsec/s, as it should be; nothing in the code presumes it |
| Brightness against exposure | 0.91 to 1.09 over 48 photos |
| Left out | 4 shaken photos and the diamond ring at third contact; four of the five checked by eye |
| Scatter about the Moon's path | 2.0 px (0.3% of a radius), from the limb in overexposed photos |

What it broke, none of it seen in simulation, now fixed (each with a test, except the speed):
- **A crash** when several photos share the exposure the alignment starts from (any session with
  repeated brackets): the start was not always taken first.
- **The burnt-out inner corona** was filled with one flat value, darker than its surroundings, and
  the fill also painted an arc outside the photo. It now gets the least brightness the shortest
  exposure allows, in the corona's colour (`_fill_burnt_out`), and the picture ends where the photos
  do (`EclipseResult.sun_at` is the Sun; it is no longer always the middle).
- **Shaken photos** were merged: `MAX_LIMB_SCATTER`. **The diamond ring** was matched on its glare,
  36 px and 0.8 degrees off, with a gain (1.49) just inside `MAX_GAIN`: `MAX_OFF_PATH`.
- Hundreds of lines about left-out photos: `left_out_summary`.
- 11 minutes for the whole folder, now 6 (peak 4.7 GB, other work running): photos are read up to four
  at a time as free memory allows, only the part of the field the photos reach is computed, and the
  merge works in bands of rows on threads (bit-identical).

Still visible: empty corners where the photos' frames do not overlap, small flat patches beside the limb where every photo is burnt out, and a blue fringe on
the limb that is in the photos themselves (not corrected). It is one camera, one lens and
no short exposures: prominences and the innermost corona remain untested on real photos.

## The finished picture (2026-12-27)

`--preset natural|streamers|detail` and `--strength 0-100` (default: streamers, 60). The FITS does not know
of them: three simulated sets gave byte-identical FITS files before and after, and strength 0 gives the old
preview exactly (`tests/test_eclipse_filters.py` holds a frozen copy of its formula).

- **Everything is averaged on a log-polar grid about the Sun** (`_Polar`; cells are squares at every distance).
  Cells hold sums, so what is masked (Moon, burnt out, no photo) takes no part in an average.
- **Radial filter:** division by the radial profile. The profile adds up the median change from ring to ring where
  both rings are seen; a median per ring would jump where a streamer leaves the frame. It is a ratio, not a
  division by the ring's scatter as in NRGF: in a corona without structure that scatter is the noise.
- **Rotational filter:** at six widths (0.2 to 6.4 degrees) an average over one twice as wide along the circle.
  Compared along the circle only, so it cannot make a ring.
- **Noise:** `EclipseResult.noise` comes from the merge's own weights. `_noise_scales` corrects it from the picture,
  because the camera's true noise is not known. A layer counts only as far as its local power is over 4 x the noise's.
- **Compact bright cells** (prominences, stars, planets) are left out of the averages, or each would cast a
  dark wedge outwards. The pixels keep their own light.
- **Edges:** the Moon's rim (0.90 to 1.0 R) is painted in the disk's own tone, which also removes the coloured fringe of the
  merge. Corners no photo covers fade out over a third of a radius from the averages beside them: that glow is
  not measured. The FITS has zeros there.
- **Colour:** LibRaw's matrix (`eclipse_frames.colour_matrix`; for a DNG its ready-made one), then the inner corona set to white,
  because it is sunlight scattered by electrons: the real D7100 set was salmon with the daylight balance. No matrix
  (TIFF, JPEG, unknown camera): the colours as they are, also set to white. The matrix multiplies colour noise, so a
  pixel keeps its own colour only where that stands out from the average.

Streamers against the truth: correlation of the picture with the true corona's logarithm along circles, structure narrower than 40
degrees, and its scatter in levels of 255. Simulated, 21 DNGs, Moon 103 px:

| Distance (Moon radii) | 1.15 | 1.5 | 2 | 3 | 3.7 |
|---|---|---|---|---|---|
| Plain | 0.991 (3.4) | 0.998 (4.3) | 0.999 (4.9) | 0.999 (4.6) | 0.998 (4.0) |
| natural 100 | 0.991 (6.8) | 0.990 (7.9) | 0.991 (8.4) | 0.994 (7.7) | 0.995 (6.8) |
| streamers 60 | 0.982 (10.1) | 0.980 (11.2) | 0.981 (11.9) | 0.984 (11.0) | 0.987 (9.9) |
| streamers 100 | 0.976 (14.5) | 0.972 (15.8) | 0.973 (16.7) | 0.978 (15.3) | 0.982 (13.8) |
| detail 100 | 0.946 (15.9) | 0.921 (16.3) | 0.917 (16.1) | 0.934 (13.4) | 0.943 (11.5) |

The correlation falls because the widths are weighted differently, on purpose. In three noisy JPEGs the plain view
drops to 0.914 at 3.7 radii and `streamers` keeps 0.976.

**A corona without structure stays smooth.** The same measure on a purely radial corona: at most 0.8 levels for any
preset and distance, in the clean set, in three noisy JPEGs (plain: up to 1.7) and in three ISO 1600 DNGs (plain: up to 1.9).

A 10 MP picture takes about 20 s and 0.4 GB on a busy PC; the 2300 x 2300 real one 13 to 15 s.

**Real photos:** six of Reid Piercey's photos (1/25 to 1/13 s) out to 1.6 Moon radii. The streamers and the dark lane
at the lower left show, the salmon cast and the blue fringe on the limb are gone, and the prominences are pink. Not
tried on real photos: the outer corona, the whole session, short exposures. There is no truth to compare with
yet; the LASCO C2 picture of the same hour would be one for 2 radii and beyond. Data: Reid Piercey, NASA Eclipse
Megamovie 2024.

### The Sun's centre when the photos cover one end of totality: measured, not corrected

The centre is the Moon's at mid-sequence. Simulated, one bracket of three, 75 s before mid-totality:

| | Photos all through | One end only |
|---|---|---|
| Sun's centre off by | 0.010 R | 0.033 R |
| One side brighter than the mean at 1.1 / 1.5 / 2 R (`streamers` 100, structureless corona, levels of 255) | not measured | 15.7 / 7.1 / 3.8 |
| The same with the true centre | not measured | 0.1 / 0.0 / 0.0 |

So it shows as one side of the limb being lighter, not as false streamers: their correlation with the truth is
0.970 to 0.981 (`streamers` 100, 1.15 to 3.7 R), the same as with photos all through. It grows with the length of totality; the limit is the difference of the two radii.

Finding the centre from the corona itself was tried: a shift changes the brightness by the profile's slope, steep at the limb
and gentle further out. On 60 random coronas with streamers and bright low regions the error was 0.011 to 0.015 R in the
median and 0.029 to 0.038 R in the worst tenth, even along the Moon's known direction (0.023 to 0.026 and 0.043 to 0.047 R
in two dimensions). That is no better than the assumption it would replace, and it would harm the usual case, so nothing is
corrected. Two better ways, untried: the time and side of a diamond-ring photo, which `align` finds and drops, or
the contact times from the place and date.

## RAW in the browser: works

Tested 2026-12-24 in headless Chrome on a page served without isolation headers (as GitHub Pages
does): npm `libraw-wasm` 1.6.0 (1.4 MB of WebAssembly), `rawImageData()`, 0.1 to 0.5 s per file.
The sensor data was bit-identical to rawpy 0.28's for seven files: CR3 (EOS R6), NEF, ARW, DNG, ORF,
RAF, RW2. It is built with threads, but none were needed.

Open:
- Two files (a CR2 from rawpy's own tests, a Nikon Z50 II NEF) were refused by rawpy as corrupt
  while the browser build returned data without an error. Which is right is not settled; the page
  needs a damaged-file check of its own.
- The short metadata has no black level, white level, CFA pattern or daylight balance. Look at
  `metadata(true)`, or build LibRaw with our own wrapper.
- Whole seconds only for the capture time; read the Exif block for the fraction.
- X-Trans sensors (most Fujifilm) are refused with advice to export TIFFs.

## Next

1. More real bracket sets, above all with short exposures (1/1000 s and less) and from other
   cameras, before the filters are tuned: each needs the photographer's permission. First set:
   Reid Piercey's 2024 photos from NASA Eclipse Megamovie, with the credit they need, in
   [eclipse-test-data](eclipse-test-data.md).
2. Change the look without merging again: the merge of a long session takes minutes, the filters
   seconds. The FITS holds the Sun's and Moon's places but not the noise or what was burnt out.
3. The whole real session with the filters, compared with LASCO C2.
4. The Sun's centre from the diamond ring (above).
5. Beads strip, earthshine picture, 16-bit TIFF, share card; the web page (`docs/solar-eclipse.html` still
   says that the filters are to come: change it with the release).
