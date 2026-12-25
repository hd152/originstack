# Total solar eclipse mode (`originstack.py eclipse`)

Goal: someone drops in the photos of totality and gets a finished corona picture, tested by May
2027, for the eclipse of 2027-08-02. Milestone 1 (simulator, and a command that imports, aligns
and merges) built 2026-12-24. It writes a **linear** picture and a plain logarithmic preview;
the corona filters are milestone 2.

    python tools/simulate_eclipse.py sim/ --contact
    python originstack.py eclipse sim/ -o corona.fits -v

| Piece | What it does |
|-------|--------------|
| `src/eclipse_frames.py` | Reads RAW/TIFF/JPEG with exposure, ISO, f-number and time to a fraction of a second; finds the Moon (`find_moon`); keeps a crop in the file's own samples; `linear_rgb`; `group_brackets` |
| `src/eclipse.py` | `align` (Sun from the corona itself, `match_corona`), `merge`, `save`, the command |
| `tools/simulate_eclipse.py` | Brackets with a known true corona, as DNG, TIFF or JPEG files |

## In the desktop app

*File > Merge solar eclipse photos…*, also a button on the empty picture: choose a folder, and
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
2. Corona filters: radial gradient, rotational gradient, presets, one strength slider.
3. Camera colour (the matrix in the RAW file) for the finished picture; the merge is in camera
   colour with the daylight balance.
4. The Sun's centre is taken as the Moon's at mid-sequence: up to a few percent of a radius off when
   the photos cover only one end of totality. The radial filter will show whether that matters.
5. Beads strip, earthshine picture, 16-bit TIFF, share card; the presets in the desktop app; the page.
