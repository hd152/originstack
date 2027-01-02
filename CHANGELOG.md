# Changelog

All notable user-facing changes to OriginStack are documented here. Format
loosely follows [Keep a Changelog](https://keepachangelog.com/); versions
match the `VERSION` file and `v*` git tags.

## [Unreleased]

### Added
- `--config dbe_narrowband_reference=true` (opt-in): shows nebulae that fill the frame. Background extraction took
  much of such a nebula for light pollution; this setting looks up where the nebula is in the
  [Northern Sky Narrowband Survey](https://www.simg.de/nebulae3/dr0_2/) by Stefan Ziegenbalg. The Rosette around
  NGC 2244, the whole California Nebula and the glow between the Pleiades now show in the finished picture. The light
  is your own: nothing of the survey is added, and only a tilt and a simple curve are taken off as sky, which the
  survey helps to find. A gradient of a more complicated shape therefore stays in the picture, for instance a glow in
  one corner. Works north of about Dec -17 and downloads 3 to 12 MB per field, once. The survey is free for
  non-commercial use only.
- Stacks say in their header what white balance did to the colours (`WBGAIN_R`, `WBGAIN_G`, `WBGAIN_B`, `WBSPREAD`) and which
  kind of filter was in front of the camera, told from the colours of the stars (`FILTKIND`). The Origin itself writes "Clear" for
  every filter. Gas layers use the filter from the header; older stacks work as before.
- **Solar eclipse photos: a finished picture of the corona.** The JPEG beside the merged FITS now shows the streamers.
  The steep fall in brightness away from the Sun is evened out, and what stands out along the circle round the Sun is
  strengthened. Noise is not: the faint outer corona turns smooth, not grainy, and a corona without streamers gets
  none. Choose a look with `--preset natural`, `streamers` (the default) or `detail`, and how strong it is with
  `--strength 0` to `100`; 0 gives the plain picture of earlier versions. The desktop app asks for both after you
  choose the folder. Colours go through the camera's own colour matrix where the RAW file has one, and the corona is
  set to white, the colour of sunlight. The linear FITS file is the same as before. Tried on simulated photos and on
  the inner corona of one real set.
- For scripts and other programs that import OriginStack (nothing changes in the app): `mosaic.reproject` places a
  picture on a given sky grid, `running_stack.RunningStack` keeps a combined stack that finished stacks are added to and
  taken out of one at a time, and `fits_file.CompressedImageHDU` writes Rice-compressed `.fits.fz` files.

### Changed
- Cameras and telescopes are named by their type only, without the serial number: "Origin178", not "Origin178 #1a2b3c",
  and "S50", not "S50_1a2b3c4d". This goes for the run's log, the desktop app, the browser version, the Android app, share
  cards and the sky archive. When two cameras of one type are stacked in one go, the file names still hold the serial
  number, which is all that tells them apart. What is learned about your own camera stays its own.
- **A softer default look.** The empty sky is now a near-black grey instead of pure black, so a galaxy's faint
  outer light, which the black sky took with it, shows. On the Whirlpool sample 92% of the picture sat at 0 to 2
  of 255; now under 1% does, and the sky is at 10. Inside a galaxy's arms the learned sharpening is turned down and
  the colour noise is smoothed, so the arms lose most of their blue, green and magenta speckle; stars stay as
  sharp as before and the sky and stars come out unchanged by this step. `--preview-sky-level` sets how bright
  the sky is (0 for the old black); a black point you set yourself, in the stretch editor, with
  `--preview-black-sigma` or in a saved look, is kept. Milky Way fields keep their own black point. Measured
  on the Whirlpool only so far; `tools/compare_look.py` makes before and after pictures of every sample session
  for people to compare.
- Stacking is faster with the same result, bit for bit: a 114-frame Origin session went from about 69 to 55
  seconds on an 8-core laptop. Aligning the frames takes about half the time, and the step that keeps clipped
  star cores grey no longer slows down frame loading.
- Finding where a picture points is several times faster in the browser and wherever OriginStack runs without its Rust
  module: 28 to 6 seconds for a 74 MB stack in Chrome, with the same result.
- **Website gallery**: every picture stacked again from its raw frames with version 2.40. The Horsehead Nebula is from a
  longer night and the Flame Nebula has its own entry. Captions name every setting that was changed from the defaults.

### Fixed
- **Gas layers: no teal disc around bright stars after thin cloud.** Cloud during the dual-band session puts a glow round
  bright stars, which was taken for oxygen. It is now measured on the picture's bright stars and mostly taken off. In the
  Pleiades, which have no such gas, false oxygen went from 38% to 8% of the frame on a hazy night. Real gas stays: nothing
  was taken from the Trifid, the California Nebula, the Dumbbell or the Veil. It needs at least three bright stars, and small
  spokes close to the very brightest stars remain.
- **Burnt-out star centres stay white under a bright sky.** With a bright sky, OriginStack did not notice which
  pixels were burnt out in the raw frames, and the centres of bright stars and of the Orion Nebula could come out
  reddish or magenta. They are now made neutral, as they already were under a dark sky. Stack such sessions again
  from the raw frames to get the correction ([#682](https://github.com/hd152/originstack/issues/682)).
- **Combining stacks from very different telescopes works better.** When one stack has much wider stars than another,
  for instance a DWARF mini's with an Origin's, those stars are now measured over their full width. A Rosette from
  both telescopes shows slightly fainter stars and no longer has striped crosses around the brightest ones. Nights from
  one telescope come out as before.
- **Bright centres keep their detail in the finished picture.** The core of a galaxy, a globular cluster or a
  planetary nebula often came out burnt white or as one flat grey disc: the brightness range was set by the
  brightest stars, not by the target. The white point now goes up to the core, and the outer light keeps its
  brightness. The dust lanes of the Black Eye and the Sombrero, the arms of the Whirlpool and NGC 2903 and the middle of
  M13, M15, M22 and M92 show without touching a slider. The very faintest stars of a globular cluster are dimmer than
  before. Nebulae that fill the frame look as they did, and so does the Ring Nebula. To go back to the old rule,
  switch off *Auto-lift faint nebula* in the stretch editor or set the white point yourself.
- Desktop app: the *Strength* slider goes up to 500, as far as the automatic does. Switching *Auto-lift* off on a
  bright target cut the strength to 25 and the picture jumped.
- The Christmas Tree Cluster (NGC 2264) and the Rosette's cluster (NGC 2244) are processed as the nebulae they sit in.
  As star clusters they had the nebula's faint light taken out with the background. The same for NGC 281,
  NGC 1893, NGC 6530 and NGC 6611. Bright stars in these pictures now get a smaller white centre and a wider coloured
  rim, as in every nebula picture.
- The opt-in settings `dbe_halpha_reference` and `dbe_dust_reference` now show only your own light. Part of the broad
  glow they kept was the survey map's: where your picture and the map differed, the map won. The map now only helps to
  tell sky from nebula, and only a tilt and a simple curve are taken off as sky, as with `dbe_narrowband_reference`. The
  glow left of the Horsehead is a little fainter and less red than before. Nothing changes with these settings off.

## [2.40.1] - 2026-12-27

### Added
- Desktop app: a *Moon, Sun, planets* target card. A folder with such a video needs no choice; the card is for a
  close-up saved as SER, which looks like any other bright picture.

### Fixed
- **A very bright sky no longer spoils the colour calibration.** Under strong moonlight or city light the sky itself was
  taken for burnt-out star centres and kept grey, and the finished picture came out almost black with orange noise.
  This was in the linear stack too: stack such a session again.
- **Several nights combined: no more flat grey patch around a burnt-out centre.** Nights with different exposures or
  gain burn out at different brightness, and one burnt-out night was enough to turn the spot grey in the combined
  picture (the Orion Nebula from seven nights). Now the nights that did not burn out there decide, so the nebula keeps
  its colour closer to the centre, and the burnt-out part is as small as in the night with the shortest exposure. The
  combined FITS changes as well: combine the nights again to get it. (#645)
- **No more magenta glow in the corner of some Origin pictures.** The sensor glows a little in one corner, and the dark
  frame takes that out. The Origin sometimes saves an ISO 200 dark with an ISO 500 session, and such a dark holds 2.6
  times too little of the glow, so more than half of it stayed in the picture. The Whirlpool from several nights showed
  it in the lower right. OriginStack now measures in your own frames how much glow there is, and removes it when that
  agrees with the two ISO values. A session whose frames do not show it clearly, for instance one filled with nebula,
  is processed as before. Stack an affected session again from its raw frames to get rid of the glow (#647).
- **Combined nights have the right weight in every colour.** A night much fainter than the others, or one with a strong
  sky gradient, could be combined without matching its brightness in one or two colours, which tinted the target and added
  that night's noise.
- **Several nights combined, and mosaics, are no longer overexposed.** After the learned sharpening the preview did not
  know how much noise that step had removed, and its white point came out several times too low. The Whirlpool from
  three nights was burnt out; processing the same stack again with `--from-stack` was fine. The linear stacks were
  never affected: run `--from-stack` on an older one for a better picture.
- **Several nights combined, and mosaics, keep their colours when you finish them again.** The combined FITS did not say
  that its colours were calibrated already, so *Open a stacked image* or `--from-stack` calibrated them a second time.
  Mostly that was a shift of a few percent; with few usable stars in the field, the picture could turn blue. A combined
  FITS from an earlier version still lacks the mark: combine the nights again, or finish it with
  `--no-color-calibrate --skip-step photo_cal`.
- **No black holes around bright stars when the target has a bright core.** The local contrast step took the light
  around a bright star for a dark place and darkened it further when a bright nebula core or galaxy filled part of the
  frame, as on Andromeda or the Trifid. The linear stacks were never affected: run `--from-stack` on an older
  one for a better picture.
- Desktop app: a folder with a video of the Moon, the Sun or a planet is now simply stacked when you press *Start*.
  With *Live stacking* on, which is the default, the app waited for frames that never came (MP4, MOV, AVI) or stacked a
  new SER recording as deep-sky frames, and the form said "no frames found". The form now says it found a video and
  what it will do with it, and no longer asks for calibration frames.
- Siril script on Linux: the window opens, or a message says which packages to install. On systems without a few
  small libraries that Qt needs, the script ended with an error about a Qt plugin. *Cancel* now also deletes the
  temporary files, on macOS too.

## [2.40.0] - 2026-12-25

### Added
- **Simple and Advanced mode** in the desktop app. Simple shows the folder, the target, where the result goes and
  Start; after a run the picture with four sliders (strength, black point, white point, temperature) and *Apply and
  save*. Advanced is the whole window as before. Switch with the link at the top right of the form or *View > Simple
  mode*. Only what is shown changes: settings made in Advanced still apply, and Simple says how many there are. A new
  installation starts in Simple; an existing one stays as it was until you switch.

### Fixed
- The Setup form starts at its top. With *Additional options* left open it started scrolled down to them.

## [2.35.0] - 2026-12-25

### Added
- **Measure a comet** (`--comet-measure`; a *Comet* card in Science mode): its brightness within 10 to 60 arcseconds
  against Gaia stars, its colour compared with sunlight, how the coma fades outwards and its position, for the
  session and in up to 12 steps through it. With the comet's name also its brightness corrected for distance and
  the dust measure A(θ)fρ, and with `--mpc-observer` an MPC report of the positions. Frames in which the comet's
  middle is overexposed are left out, and when that is all of them it says so instead of giving a number.
- **Every double star in the field** (`--double-star all`; type `all` in the *Double star* field): measures each pair
  of the Washington Double Star Catalog that the picture can split, and says why the others were left out and when
  each was last measured. The errors include what the same fit gets wrong on ordinary neighbouring stars, whose
  places Gaia knows.
- **MP4 and MOV video** of planets, the Moon and the Sun: what phones, DSLRs and smart telescopes save by default.
  Drop the clip in a folder of its own and stack it, as with SER and AVI; M4V, MKV and compressed AVI work too. Phone
  clips come out the right way up. The clip is unpacked to the temp folder first (about 6 GB per minute of full-HD
  video) and deleted afterwards. SER or uncompressed AVI is still better when you have the choice: compression has
  already removed fine detail, and the brightness is not proportional to light, so such a stack is for pictures only
  and `--merge` refuses it. The installers include the decoder, FFmpeg through PyAV, and are about 25 MB larger for it;
  from source it needs `pip install av`. Tested on clips made from simulated video, not yet on a real capture.
- **Sharpen planets, the Moon and the Sun live.** After stacking a planetary video the desktop app opens the
  *Finish* tab on the picture: a *Sharpening* slider, detail at three sizes, curves and colour, shown as you move
  them and at full size when you zoom in. *Apply and save* rewrites the JPEG, and a saved look can be used on the
  next video (also `--look`). Before, the picture was sharpened by a fixed amount and could not be changed.
  `--export png` now works for planetary stacks too.
- **Sky archive** (experimental; *File > Sky archive…* in the desktop app, `python originstack.py archive` on the
  command line): add a folder, and it measures every finished stack in it once and keeps the stars in a database
  on your computer. It takes linear stacks from any program: OriginStack, Siril, PixInsight, the Origin's own
  `FinalStackedMaster.tiff` (FITS, TIFF, XISF). Then it lists stars that changed brightness between nights, points of light that other nights do not show (checked in
  the pictures themselves) and known asteroids the stacks caught by chance, and draws one star's brightness night
  by night. Changed stars need four or more nights of the same field.
- **Search for asteroids too faint for a single frame** (`--synthetic-tracking`; experimental, off by default):
  adds the frames up along every possible motion instead of only along known paths. Tested on simulated frames only:
  it found every asteroid at 1.5 times the noise of a frame, 4 of 6 at 1.2 times, and none that was not there.
- Website: [Science with your telescope](https://originstack.site/science.html), one page with everything OriginStack
  can measure, how to start each measurement, how well it did in tests, and its limits.

### Changed
- **The field check finds known asteroids by itself** (`--field-check`). It now stacks the frames along the path
  each known asteroid down to magnitude 18 is predicted to take and measures it there, so one too faint for a
  single frame counts too. On six Origin sessions it measured four of seven asteroids of magnitude 15-16, each
  position 0.3-0.8" from JPL's prediction; two others passed too close to a star and one was too faint. For an
  asteroid it could not measure, the *Findings* mark says why. The site the session records is used on your
  computer only and is not sent.
- Every page of the website links to the list of open-source software OriginStack uses
  ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The list now also names Python itself, PyInstaller, Inno Setup,
  Pyodide, Chaquopy, AndroidX and Kotlin, and the desktop apps carry it together with the licence.

### Fixed
- When Gaia's archive does not answer, its stars now come from VizieR's mirror at Harvard. An outage used to skip the
  colour calibration and every measurement that needs Gaia.
- Light curves and double stars failed on a computer short of memory, where the frames are kept compressed on disk.
- Planetary video: weak and hot pixels of the camera no longer leave dark or bright specks across the planet. They
  are found from the video itself, since they stay put while the target drifts, and filled in from their neighbours.
  Works on SER and uncompressed AVI that is mono or raw colour, when the target moves by a few pixels.
- Planetary video: a planet or Moon covering about half of the picture was missed in some or all frames.
- Nights at different field rotations, combined or added with `--merge`, keep more of the frame: three Sculptor nights
  turned 12-16 degrees came out at 47% of it. The kept area still has at least half of the nights' weight everywhere.
- Colour calibration says why it was skipped. With enough stars but colours that do not agree (a crowded field, a
  narrowband filter) it blamed a lack of Gaia stars.
- The update check works in beta versions (such as 2.35.0-beta.1): they offer the stable release once it is out.
- Learned star removal (`--remove-stars-method nn`), no longer marked experimental:
  - A galaxy's nucleus is also kept when the Gaia DR4 catalogue does not list it or cannot be reached, with
    `--galaxy-mode` (which `--auto` sets for galaxies).
  - Dark holes at saturated stars and dark discs at some bright stars on nebula are refilled.
  - A removed saturated star no longer leaves a dark disc with a bright crescent (the Origin's off-centre
    reflection rings and lopsided halos).
  - Both stars of a close pair were missed by the detector and left half-removed.
- Wavelet denoiser: no more blue 16 px squares around small, strongly coloured sources. Its colour planes are
  averaged over 8 grid shifts: sky colour noise about 15% lower, about 1.7 s more on a 5 MP stack.
- Amplifier glow in a master dark is no longer taken for hot pixels. Glow is bright but smooth; on a ZWO ASI183MM
  it had marked 3.4% of the sensor, and each of those pixels was replaced by its neighbours in every light.
- The neural-network step of the finishing phase reports its progress (desktop app, browser version and the
  Android app). It is the longest single step, and on a phone the run looked hung for most of a minute.
- Mosaics: the tiles' brightness is matched on the stars they share. On a sparse star field the old match failed: on
  a 16-tile Pleiades mosaic it scaled tiles by 0.5 to 2.1 times and wrongly warned of cloud. Checked against Gaia,
  star brightness now varies across that mosaic by 0.08 magnitudes in red and 0.25 in green and blue, instead of
  1.0 to 1.25.
- Mosaics: no more coloured smears or white areas along the outline and in the corners no tile reached.
- Adding an earlier stack (`--merge`) counts it once. When nights were stacked separately it was added to every
  night, so it got too much weight and the output reported too many frames and too much exposure time. When a run
  made one stack per filter it went into all of them; now it joins the stack with the same filter in its header,
  and is left out with a warning when there is none. In a mosaic it is used as one more tile. A missing or
  already-processed file stops the run before the stacking, not after it.
- An earlier stack that covers more sky than tonight's is matched as a whole. Only its top-left corner was used,
  so it added little or was refused as a wrong target. The same goes for `combine` and `--transient-detect`.
- `--keep-checkpoint`: adding, removing or changing darks, flats or bias frames makes the next run stack again; it
  returned the old stack. A checkpoint of an earlier version made with calibration frames is not reused.
- Colour camera: session folders named `S2`, `O3`, `L`, `R`, `G` or `B` are no longer taken for filters, which
  split the nights into separate stacks. Clear names such as `Ha` or `OIII` still are.
- Shortened flags (`--stack-meth median`, `-oout.fits`) count as your choice: `--auto` could replace them.
- Two runs on the same folder at the same time no longer delete each other's temporary stacks.
- RAW files: the lenses of one phone can have different colour patterns; they are told apart now. A guessed pattern
  is no longer kept for a camera's other files, and a folder of unreadable files is scanned several times faster.
- Aligning a frame by a tiny negative offset could stop with an internal error or leave a row or column of empty
  pixels (native module 0.74.1).
- Field check: a known asteroid is no longer listed as a "possible new source".
- Field check and `--moving-objects`: a hot pixel that drifts through the aligned frames, and leftovers at the
  frame's edge, are no longer reported as moving objects.
- Field check: where nebulosity made the stars look several times wider than they are, no moving object could be
  measured. The frames' own star width is used there, and the report leaves the magnitude out.
- Field check: an error from the SkyBoT asteroid service was read as "no asteroids in the field". It is asked
  again, and the check says so when it stays unreachable.

## [2.34.0] - 2026-12-24

### Added
- **Star spectra** (experimental; *File > Star spectrum…* in the desktop app, or
  `python originstack.py spectrum -d FOLDER -o star.fits`): for raw frames taken with a
  grating such as a Star Analyser, or a prism, in front of a smart telescope. It finds the spectrum in every
  frame, measures it from the raw colour samples, combines the frames along the spectrum (a normal stack
  follows the turning field stars and smears it) and finds the wavelengths from a hot star's hydrogen
  lines, also when the star itself is outside the frame. Other stars take their wavelengths from a hot
  star measured the same night (`--reference`). Writes a labelled chart, a CSV table and a 1-D FITS
  spectrum. When the lines do not settle the wavelengths it says so and shows a rough scale from the
  sensor's colours. Not flux calibrated. Tested on simulated frames and on one published Seestar S30 Pro
  picture of Vega, not yet on raw frames from a real grating.
- **Solar eclipse photos** (an early version, for 2 August 2027): `python originstack.py eclipse PHOTOS -o
  corona.fits`, or *File > Merge solar eclipse photos…* in the desktop app, turns bracketed photos of totality
  (RAW, TIFF or JPEG) into one linear HDR picture of the corona and a preview JPEG. The photos are aligned on the
  corona, the Moon's disk on the Moon. Photos outside totality, shaken ones, the diamond ring and photos with a
  filter left on are left out, with the reason. Tried on simulated brackets and on one real set (48 of 53 photos
  of totality from 8 April 2024 merged); prominences and the innermost corona are untested on real photos.
  X-Trans RAW files are refused (export TIFFs). The corona filters come later.
- Desktop app: **Help > Reporting asteroids: how to start…**, a first-time guide to sending asteroid positions to
  the Minor Planet Center. With an observatory code it checks the code and switches the field check on; without
  one it reads the `*_field_check.json` files under a folder, shows what each asteroid still lacks and writes the
  request file for a code. Nothing is sent. The field check now keeps the measured positions (sessions stacked
  earlier must be stacked again to count), leaves an object with a single position out of the report, and makes
  no report from DWARF frames, whose headers give local time at the end of the exposure. Early: in a
  first test on four real asteroids (magnitude 15-16) the field check linked none of them by itself, so do not
  count on it for faint ones yet, and check a "possible new source" against known asteroids. The guide is in
  English only.
- **Image check-up**: `python originstack.py checkup FILE` measures a picture from any program and writes a
  one-page report with the three things most worth fixing, each with a marked crop and one fix, then what is
  already good. It takes a linear stack (FITS, TIFF, XISF), a finished JPEG or PNG, or a folder of raw
  frames, which it stacks first. It checks star shape across the field, background gradient and tint, noise,
  clipping, star colours against Gaia (linear stacks) and swollen stars. On raw frames it also checks how the
  night went and whether the fine detail is real. `--checkup` adds the report to a normal run. The
  measurements are behind a fold and in `<name>_checkup.json`. Nothing is uploaded. In the desktop app: *File > Check a picture…* takes a picture
  from any program, *Check this picture* under a finished picture checks that one, and a run with the
  *Image check-up* box on opens its report at the end. In the app the findings and the report are in the
  app's language (machine-drafted translations); the command line and the `.json` stay English.
- **Check a picture in your browser** (originstack.site/check-picture.html, beta): the same check-up on one
  JPEG, PNG, FITS, TIFF or XISF file, with nothing to install, in all nine site languages. The picture is read from
  your disk and never uploaded. It does not compare star colours with Gaia; the desktop app does.
- Desktop app: a **Finish** tab under the picture, for the last touches that used to need another program:
  detail at three sizes, a curve for brightness and one each for red, green and blue, saturation, and
  six single colours. The picture follows live; zoomed in, the part in view is shown at its real pixels.
  Stars get no dark rings and noise is left mostly as it is, with no masks to make; a check box turns that off, for
  the Moon, the Sun and planets. Every change can be undone, *Apply and save* writes the JPEG, and the
  FITS files do not change.
- *Apply and save* also keeps the settings, in `<output>_look.json`. `--look FILE` makes another picture
  with them: the same stretch, detail, curves and colours.
- **Stack in your browser** (originstack.site/stack-in-browser.html): choose a session folder and
  OriginStack's own stacker runs in the browser tab, with nothing to install and nothing uploaded.
  The frames are read from your disk as they are needed; during the run working copies sit in the
  browser's private storage for the site and are deleted at the end. It runs offline (no Gaia
  colour, no SIMBAD) on one core: a simulated 200-frame Seestar session took about 5 minutes in
  headless Chromium. The engine is built by `tools/build_web_engine.py`, with the Rust kernels
  compiled for WebAssembly (`tools/build_wasm_native.sh`; crate 0.74.0: rayon on one thread under
  Emscripten, a WebAssembly SIMD kernel for the learned sharpening, 3x faster there, same bits).
- `--config dbe_dust_reference=true` (opt-in): background extraction keeps the light of reflection
  nebulae and dusty fields as the all-sky IRIS dust map shows it, and can be combined with
  `dbe_halpha_reference`. Between two nights the leftover background error fell from 1.00 to 0.72 sky
  sigma on the Pleiades, and from 0.54 to 0.21 on the Horsehead with both maps. Not for NGC 2244,
  where neither map lowered it. Downloads a 50 MB map once.
- With `dbe_halpha_reference` or `dbe_dust_reference` on, the sky residual correction, the final sky
  flatten, the edge-band correction and the preview stretch also leave the mapped nebula light alone.
  They used to remove or blacken much of what background extraction had kept. The Rosette around
  NGC 2244 now shows in the finished picture, and the glow around the Horsehead is wider; the Pleiades
  gain a little. Nothing changes with both settings off.
- Desktop app: *Caption for sharing*, a check box under the finished picture, saves the copy with
  a caption strip (`<output>_share.jpg`) after the run, without `--share-card`. A line of your own
  can be added, *Copy details* copies the same details as text for a forum post, and the
  copy follows the picture when *Apply and save* or a post-processing step changes it.
- `--share-text` adds a line of your own to the `--share-card` strip. The strip also says the
  number and length of the exposures, focal length, ISO or gain and filter, names the
  Celestron Origin instead of its header's `RASA6`, and gives the first and last date of a stack
  of several nights. The observing site is never printed.
- Gas layers (`--gas-layers`, `--gas-with`, `--gas-strength`, opt-in; in the app a tick box under the
  folder and a slider under the finished picture): sessions of a nebula or galaxy taken without and
  with a dual-band filter become one picture with natural star colours in which hydrogen and oxygen
  stand out. Tested on Origin sessions with an SV240 filter and on a DWARF mini pair (Astro and Duo-Band).
- Desktop app: a **Stacking / Science** switch at the top of the form. Stacking makes the finished
  picture, as before. Science asks what to measure (star brightnesses, a variable star, asteroids,
  what changed in the field, a double star, or a comparison with an earlier stack), stops at the
  linear stack, and can finish the picture too. Each choice is a card with a small drawing. Settings made in one mode wait, unused, while
  the other is on; *Field check* moved from the main form to Science. Saved settings that hold a
  measurement open in Science with the picture finished, so they run as they did.
- Desktop app: a **Measurements** tab under the picture after a Science run. A sortable table of
  each measurement; choosing a star rings it on the picture and plots its light curve (red, green
  or blue, detrended when asked for). Double stars are plotted frame by frame. *Open the CSV*
  opens the file itself.
- Website: a guide to using OriginStack in Siril (`docs/siril.html`).
- Website: the desktop app guide covers the Stacking and Science modes and how to read the measurements.
- Website: step-by-step guides with screenshots for the Finish tab, the picture check-up, gas layers, reporting
  asteroids, star spectra, solar eclipse photos and stacking in the browser. The desktop app guide shows the
  shorter Setup form, and the command-line reference lists the `checkup` and `eclipse` commands.
- Website: drawings on the home page (the download section too), the documentation cards, the telescope
  guides and the new guides (`tools/build_site_art.py`; no words in them, so every language uses the same
  files).

### Changed
- Pictures of faint nebulae that fill the frame: far fewer stars turn into flat white dots, and
  more of them show their colour. The white point is now set automatically, at up to the
  99.97th brightness percentile there instead of the 99.5th, and the nebula itself keeps its brightness (its
  brightest part is slightly darker). On a DWARF mini Rosette the star centres shown pure white fell
  from 57% to 8%, on a California Nebula field from 35% to 10%. Nebulae with a bright core (Orion, the
  Pleiades), galaxies, clusters and star fields render as before. In the desktop app the *White
  point* slider shows the value in use, and one you set yourself is used as given.
- The app's Setup form is much shorter. A line above the target cards names the detected target, and the
  cards can be folded to that line; output folder, temp folder and PNG files are under **Output**; stack method, denoiser, deconvolution, drizzle and the other settings that
  were on the form are now in their groups under **Additional options** (the search finds them). *This run*
  appears when a run starts. No setting was removed and saved settings still load.
- Command line: the measuring options (photometry, light curves, AAVSO, double stars, transients,
  moving objects, field check) are listed in a `Science` group of `--help`. No flag was renamed.
- Smoother sky on short stacks. The learned denoiser and deconvolver left the sky mottled with soft
  blotches, many of them coloured. These are now damped, by as much as each stack's own noise explains, so
  faint stars and nebulosity stay. On four stacks the sky noise in the finished picture fell by 42-76%;
  star widths and colours did not change. The faintest smudges, at the limit of what a stack can show, get
  dimmer. `--config nn_sky_smooth=false` gives the old sky. Adds about 5 s per picture.
- Andromeda keeps its outer disc. When a galaxy runs off the frame there is no sky on that side to measure,
  and the usual background step took part of the galaxy away, on some nights all but the core. The auto
  advisor now removes the background of such a picture as a plane (`--bg-method dbe` for the usual method).
  Tested on nine Andromeda nights from one Origin; smaller galaxies are processed as before.
- Elastic registration and the session distortion model are much faster. Frames corrected by a
  local field are now warped by the same native Lanczos-3 kernel as all others, instead of
  SciPy's cubic spline, and held as 16-bit floats before the combine like any other session. On a
  laptop with 15 GB of RAM, stacking 120 Andromeda frames with `--elastic-registration` (without
  post-processing) went from 5 min 16 s to 1 min 27 s; aligning 25 Black Eye frames from 29 s to
  5 s. These stacks change slightly: on both sessions stars are 0.7-0.8% narrower, the
  pixel-to-pixel noise is 2-3% higher (the spline smoothed it a little; the noise at 8 px is the
  same) and star brightness agrees within 0.2%. Stacks where no field is used are unchanged
  (native module 0.73.0).
- Finding the frames in a folder of camera RAW files is faster: a frame's pixels are decoded only for the
  first file of each camera, not for every file (90 Canon CR2 files: 5.8 s to 1 s).
- Needs less memory on Windows. Every process of a run reserved memory it never used, 1 GB each on a PC
  with 16 CPU threads. On such a PC the most a 55-frame session reserves fell from 9.0 to 5.0 GB; the
  picture and the run time are the same. Computers with little memory are less likely to run out.
- The step that sharpens the stack from its single frames (proper coadd) needs less memory. The most the
  same session reserves fell further, from 5.1 to 4.3 GB, or from 3.0 to 2.5 GB when the aligned frames
  are kept on disk. The picture and the run time are the same. When little memory is free, the step now
  works on fewer frames at a time, which takes longer but gives the same picture.

### Fixed
- Gaia lookups no longer fail when only the second of their two queries works. OriginStack asks for a
  slightly wider field first and, when the archive refuses that or its row limit cuts it off, for exactly
  the field. The second answer ended in an error, so the run went on without Gaia colour calibration
  ("colour calibration failed: only integers, slices..."), and photometry, light curves and the field
  check were skipped the same way. Running again worked, from the stored answer. Broken since 2.33.0.
- Bright stars in front of a galaxy no longer sit in a dark disc with a hard edge. The star reduction step
  took away galaxy or nebula light along with the star. Checked on five stacks (Andromeda, Bode's Galaxy,
  the Pinwheel, the Pleiades, the Lagoon): the step no longer adds rings, and star widths are the same to
  within 3%.
- Saturated star cores no longer come out magenta. Their raw values clip at the sensor's ceiling,
  but a flat (or a Seestar's own R and B scaling) moves each channel's clipped value apart, so the
  white balance step's check against the frame's peak missed most of them, and under a dual-band
  filter white balance is skipped altogether. Clipped pixels are now found on the raw frame and made
  grey after white balance, and the Gaia colour scales leave grey cores grey at any level. On a real
  DWARF mini NGC 869 session the saturated stars were R/G 1.21, B/G 1.25 against 1.05 / 0.98 for the
  others; now 1.01 / 1.02. The blue fringe that stays around bright stars is in the light itself (the
  blue star images are about 10% wider). Not yet checked on Seestar frames.
- Several DWARF nights in one folder: a night copied as a `raw` folder beside its `calibration`
  folder (as in the DWARF guide) is found, where the folder of nights used to give "no frames found".
  Each night goes by its own folder's name in messages and per-night stacks, not `raw`. Sessions
  without an Origin `info.json` (Seestar, DWARF) no longer get a message about a missing `info.json`
  when they are pooled. The Seestar and DWARF guides now say that the nights are pooled and aligned
  together (`--hierarchical` stacks each on its own), which is what happens.
- README and website: the comparison with Siril was measured again and three statements changed. For the
  same steps the two programs take the same time (the pages said OriginStack was faster). At equal
  sharpness OriginStack's noise is 2-12% below Siril's, not up to 34%: the old figure compared the two
  stacks' brightness on clipped star cores. And OriginStack now needs less memory than Siril on all three
  sessions. The noise figures against Astro Pixel Processor and StackingWizard, measured the old way, are
  gone. `tools/bench_vs_siril.py` takes the brightness from the same stars and has `--same-work`.
- Stacks under a bright sky get the proper coadd's sharpness again. The stars it measures had to stay
  below half of the picture's brightest level, and a bright sky alone can reach that: no star was left and the
  run kept the normal stack ("PSF could not be measured"), or only very faint stars were used. The limit is now
  set above the sky, from the brightest stars. On three nights that lost the coadd, stars are 4 to 11% narrower
  at the same signal-to-noise. Stacks with a dark sky are unchanged.
- Long sessions on an alt-az mount keep their frames. The field turns through the night, and a frame turned
  more than 20 degrees from the reference was taken for a bad match and dropped. A large turn now counts when
  many stars agree with it, also in `--live` and `--stream`. On a DWARF mini's Rosette Nebula that turned 70
  degrees in 3 h 44 min, 715 of 757 frames are stacked instead of 446. The picture is the largest
  rectangle that at least half the frames cover (`--full-field 0.3` keeps more). Sessions that turn less are stacked as before.
- Before and after of a post-processing step: both pictures now use the settings of the stretch editor. The one
  worked out again was drawn with the run's own, so changed sliders showed up as a difference.
- Good frames of a 12-bit camera under a dark sky, above all through a dual-band filter, are no longer
  rejected for "extremely low dynamic range" when they show stars.
- A FITS frame on a file system that refuses memory mapping (a browser's folder of your files;
  errno ENODEV) is read instead of failing with "No such device".
- A strong brightness gradient across the whole frame (thin cloud, a lamp, twilight) is no longer kept as
  if it were a nebula. It showed as a coloured slab with a sharp edge over part of the picture.
- Light curves: a star near the edge of the picture is left out of the frames where it, or the sky
  ring around it, was off the sensor. Such frames gave it a wrong brightness (by up to 5 mag on one
  session), and it was then reported as variable.
- Double stars: which star is the primary is decided once, on the stack. With two equally bright
  stars it changed from frame to frame, which turned the angle by 180 degrees, spoiled its average and
  made the brightness difference too large.
- `--share-card` with `--from-stack` captioned the picture with the credit alone; it now reads the
  input stack's header.
- The app's disk space check looked at the drive with the light frames. It now looks at the drive the
  temporary files go to.
- The warning about a frame with trailed stars could never appear. A frame is now compared with the rest
  of its session (log and `--frame-report`); it is still stacked, which does no harm.
- Website: the search box on the documentation page works again (a stray quote stopped its script).

## [2.33.0] - 2026-12-22

### Added
- OriginStack for Siril: a Siril 1.4 script (`packaging/siril/OriginStack.py`) that stacks the
  folder open in Siril with OriginStack and loads the linear stack (or OriginStack's finished
  picture) into Siril. Its first run downloads the OriginStack engine, the command-line stacker
  without the desktop window, from the GitHub release into Siril's user data folder and installs
  numpy, scipy and Pillow into Siril's Python; it runs as a separate process, with its log and
  progress in Siril's. Window in PyQt6, and a command-line mode (`pyscript OriginStack.py -d
  <folder>`). Its finished picture opens stretched, as a 16-bit PNG. The window and the
  command-line mode were tested in Siril 1.4.5 on Windows; not yet in Siril on Linux or macOS.
- Releases carry the engine for it: `originstack-engine-<version>-<platform>.zip` for Windows x64,
  Linux x86_64 and macOS (arm64, x86_64) with the Rust kernels, a pure-Python
  `originstack-engine-<version>.zip`, their `.sha256` files and `OriginStack.py`.
  `tools/build_engine.py` builds an engine archive.
- Moon and Sun video that fills the frame: the planetary stacker used to need a disk on a
  dark sky. When the target runs off the frame edge or nearly fills it
  (`--planetary-surface auto`, the default; `on` / `off` to force), the whole frame is the
  region, the whole-frame shift follows the drift, alignment points cover everything lit
  (dark maria included), and a pixel a drifting frame did not see gets no weight. A
  folder holding only such an AVI goes to the planetary stacker by itself. On one
  simulated drifting surface, multi-point alignment left 14% less error than whole-frame
  alignment. Simulated video only so far.
- The colour of an unlabelled AVI: an 8- or 16-bit AVI cannot record a Bayer pattern, and
  the ZWO Seestar's RAW video saves its colour mosaic that way, so it was stacked grey. The
  mosaic is now recognised from the frames (the four sites of a colour sensor's 2x2 cell
  differ in brightness, a mono sensor's agree) and the green sites found; red and blue are
  assumed as on the usual sensor (GRBG, the Seestar S50's, or RGGB), and the log says
  which to give if they look swapped. `--video-bayer auto|none|RGGB|BGGR|GRBG|GBRG` sets it
  by hand. Simulated video only so far; no real Seestar AVI was on hand.
- `--share-card` (off by default) also writes `<output>_share.jpg`: the finished picture
  with a caption strip under it (target, date, total exposure, telescope and "Processed
  with OriginStack", each only when the output header holds it), ready to post. Planetary
  runs caption it with the video's name and the frames used. The plain preview JPEG is
  unchanged.
- `--linear-only` (off by default) stops at the linear stack and leaves out post-processing, for a
  stack that will be finished in Siril or PixInsight. The output FITS holds the same pixels as a full
  run's, and the preview JPEG is a plain stretch of it. Options built on post-processing
  (`--remove-stars`, `--detail-check`, `--uncertainty-propagate`, `--hdr-combine`, the comparison with
  the Origin's own stack) are left out; `--from-stack` can still post-process the stack later. The
  Siril script uses it when the linear stack is what opens in Siril.
- Website: the Seestar guide covers Moon, Sun and planet video.
- Windows downloads get a `.sha256` checksum file each, like the Linux and macOS ones.
- New icon and logo: a galaxy that goes from coarse blocks to a clear picture. `tools/make_icon.py`
  now also writes the website's and the Microsoft Store's copies.
- Website: a Papers page (`papers.html`) lists all four papers with their abstracts and Zenodo DOIs:
  the software paper (also on the site as the whitepaper), the Celestron Origin as a measuring
  instrument, learned deconvolution, and the invented-detail audit. Linked from the Documentation page
  and the whitepaper.
- Website: step-by-step guides for the ZWO Seestar (`stack-seestar.html`: saving every frame, the
  `_sub` folder, several nights) and the DWARF mini and DWARF 3 (`stack-dwarf.html`: session folders,
  the scope's own darks, flats and bias), like the Celestron Origin guide. English only for now. The
  desktop app's Seestar and DWARF tips link to them, and the Documentation page lists them.
- Website: a "Pick your telescope" row near the top of the home page links each camera's guide
  (Origin, Seestar, DWARF, DSLR, astronomy camera), every page has the same menu (Home, Guides,
  Documentation, Download), and on Windows the Microsoft Store button comes first, since the Store
  version installs without a SmartScreen warning. Translated into the site's eight languages
  (machine-drafted, unreviewed).
- `--learned-vignette` (on with the auto advisor, see Changed): OriginStack learns your camera's
  fixed background shape (vignetting and flat residuals) from every session you stack with it, and subtracts it
  from each frame once five earlier sessions of the same camera are stored, so `--bg-method
  plane` gets its vignette map without building one by hand. The shape is stored as a fraction
  of the sky, so it fits bright and dark skies alike; a session never corrects itself, and a
  session whose target fills the frame is not learned from. `tools/learn_vignette.py --root
  <folder>` learns from sessions you have already stacked. Each camera (by its name, frame size,
  Bayer pattern and optics) has its own map. Tested on simulated sessions only: the learned shape
  matched the true one (correlation 0.99) and removed about 80% of the curvature a plane leaves.
- `--bg-method plane` (off by default): background extraction with one robust plane per
  channel, on the same sky patches DBE samples. A plane cannot bend around a nebula that fills
  the frame, so it keeps far more of it: on a simulated broad faint glow it kept 90% of the
  glow against DBE's 42%. It leaves whatever curvature the gradient has; on 5 of 7 sample
  sessions that was about as much as DBE's own night-to-night error, and on the other two it
  was one fixed shape per instrument, which `--vignette-map` removes. Use it with a vignette
  map on frame-filling nebulae. Not yet scored on real two-night nebula targets; galaxy and
  cluster runs are unchanged (DBE stays the default).
- Mono cameras and filter sets: a folder of L, R, G, B or Ha, OIII, SII lights from a mono
  camera is stacked once per filter, and the stacks are combined into a colour picture
  (`<output>_lrgb`, `_rgb`, `_sho` or `_hoo`, .fits and .jpg) after the per-filter stacks.
  A frame is read as greyscale when its header says MONO, when it has a `FILTER` but no
  `BAYERPAT`, when its folder is named after the filter (`Ha/`, `OIII/lights/`), or when its
  camera name is a mono model's (ZWO ...MM, QHY ...M); `--mono` covers frames that say none
  of these. Mono RAW (DNG) and mono TIFF frames are now read as greyscale too, and the per-filter
  stacks carry a `FILTER` header. The colour picture is made also when L and RGB differ in
  binning or size (L at 1x1, RGB at 2x2); two stacks of one filter (two gains) make none, and
  the run says so. `--no-filter-combine` keeps only the per-filter stacks.
  `combine --mode rgb` joins R, G and B stacks with no luminance. Tested on simulated mono
  sessions only; colour-camera runs are unchanged (bit-identical on the CI synthetic sets).
- `tools/simulate_mono_session.py` writes a simulated mono LRGB or narrowband session for testing.
- `--imagemm N` (off by default) restores the aligned frames jointly into one sharper image
  after the proper coadd (ImageMM, Sukurdeep et al. 2025): frames of similar seeing are merged
  into up to 8 groups, each fitted with its own PSF, with cosmic rays and trails rejected inside
  each group. On simulated sessions it ended 7-31% closer to the truth than deconvolving the
  proper coadd, most when the seeing changed during the session; not yet tried on real
  sessions. It is a deconvolution, so it is written beside the stack as
  `<output>_imagemm.fits` and never replaces the stack or feeds photometry. About 7 s per
  iteration on a 6-megapixel colour stack with 4 CPU cores.
- `--imagemm-scale 2` (with `--imagemm`) restores onto a pixel grid twice as fine. It is a
  deconvolution onto smaller pixels, fitted through each seeing group's PSF, and gains most on
  small, undersampled stars: on simulated frames it ended 4-17% closer to the truth than the
  normal `--imagemm` result scaled up, with the same star flux and sky noise, and about twice as
  close as `--drizzle-scale 2 --super-res-iters`. About 35 s per iteration and 5 GB of memory on
  a 6-megapixel colour stack with 4 CPU cores. The side file's `IMMSCALE` header gives the scale.
- `--double-star auto|RA,DEC` measures one double star on every registered sub: both stars
  are fitted together (two Moffat profiles with one shared shape, so a close pair whose
  images overlap is still split), and the position angle, separation and magnitude
  difference are reported as a clipped mean with its standard error, with the Besselian
  epoch and the same fit on the stack. Per-frame values go to `<output>_double_star.csv`.
  Needs a WCS on the stack. `--double-star-max-sep` (default 30 arcsec) sets how far to
  look for the companion.
- `--outlier-masks` (off by default) masks whole outlier regions in each aligned frame before the
  combine, so the faint edges of a satellite or plane trail go too, not only its bright centre.
  `--outlier-mask-sigma` (default 4) sets how far from the median of all frames a pixel must be.
  Needs 5 or more frames.
- `--planetary-align` also reads uncompressed AVI video (Y800, 8/24-bit RGB, Y16); compressed AVI is
  refused. `--planetary-derotate jupiter|saturn|mars|HOURS` turns every frame to the middle of the
  capture first, so the planet's spin does not smear a long one. It needs a SER file with a time for
  each frame, and measures the spin axis unless `--planetary-pole-angle` gives it.
- `--photometry-bayer` (with `--photometry-timeseries`) also measures every star on the raw Bayer
  samples of each sub, the two greens kept apart, with no interpolation:
  `<output>_lightcurves_bayer.csv`.
- `--lightcurve-detrend` (with `--photometry-timeseries`) adds detrended magnitudes to the light
  curves, beside the originals. It can flatten a real slow change that lasts the whole session.
- A measured camera profile for the ZWO Seestar S50 at its usual GAIN 80: 0.0813 e-/ADU,
  from a dawn twilight series and checked on nine nights from two units. Photometry runs use
  it after checking it on the session's own frames, as for the Origin and DWARF mini.
  Seestar firmware 7.75 and later scale red and blue by about 1.6 before writing the raw
  subs; the noise model now takes that into account. The S50 Pro is recognised but not yet
  profiled.

### Changed
- The README, the reference documents and the website were checked against the program and corrected:
  among others the quality and alignment limits, the default plate solver and colour calibration,
  the memory use, and how much wider the telescope's own stars are (20% on the Sunflower and 36% on
  the Crab, where the home page's text said 17% and 27%).
  The help for `--frame-store` now gives the real reserve, 20% of the memory (it said 30%).
- `--transient-triage` now also works in the packaged apps: its small model file (97 KB) is
  included. They used to skip the scoring with a warning.
- The built-in plate solver tries sky positions and scales in parallel: 2-3 times faster when the
  telescope's pointing is off or the field does not solve (a solve at the right position took
  0.1 s and still does). The clean-up step after the learned denoiser and sharpening takes a
  third less time. Master darks, flats and biases from many frames are combined several times faster.
  Results are identical.
- Stacking is faster, with the same result to the last pixel (native module 0.70.0). On a 120-frame
  Origin session the combine took 5 s instead of 12 s. Where a learned or built vignette map is
  applied, that step takes about 50 ms per frame instead of 1.7 s: a 60-frame session with a
  learned map took 1m30s instead of 1m53s. The alignment's resampling, star detection and wide
  blurs are faster too (1.2-3x each), which shows less in a whole run.
- The clean-up step after the learned denoiser and sharpening is faster again (1.3 s -> 0.5 s on an
  Origin frame), and background extraction around a galaxy or nebula takes about 15% less time, with
  identical results (native module 0.72.0).
- The default star-sharpening stack (proper coadd) uses its fast path again with scipy 1.18 and
  later, where it had silently fallen back to a slower one: its combining pass took 5.8 s instead
  of 7.9 s on 60 Origin frames. Pixels are the same or differ by less than 0.01% of the noise. If a future scipy breaks the
  fast path again, the run says so.
- Installing from source takes about 460 MB less disk space: `requirements.txt` asks for
  `PySide6_Essentials` instead of the full `PySide6`, whose web engine, PDF and add-on modules the
  app never used. An environment that already has `PySide6` keeps working. The packaged downloads
  never held those modules, so they do not change.
- Planetary video stacking (`--planetary-align`) is about 3.4x faster: a simulated 1500-frame,
  400 px Jupiter video took 11 s on 4 workers instead of 38 s (32 s instead of 133 s on one).
  The alignment points of each frame are now measured in one batch, and each frame is resampled
  by a new native (Rust) Lanczos-3 warp in place of scipy's cubic spline. Stacks of two
  simulated videos with a known true image were as sharp as before (equivalent blur 1.45 and
  1.50 px against 1.45 and 1.55 px). Without the native module the same warp runs in numpy.
- The auto advisor (on by default) now turns on `--learned-vignette`: every stacked Bayer session
  with a dark or bias teaches OriginStack its camera's fixed background shape (about 12 frames
  read again, a few seconds), and from the sixth session of a camera on, the shape learned from the
  others is subtracted from each frame. The store lives in your user data folder (one small file
  per camera). `--no-learned-vignette` turns it off; `--vignette-map` still wins when given.
  Simulated sessions only so far.
- `--auto` now says where its per-target settings come from: the target the session name, OBJECT
  header, folder or catalogue names, with an even share for every other type (75% for a target named
  with full confidence). Its own reading of the frames never told targets apart: two of its six
  measurements were wrong (the "how much of the frame is filled" one was always 0, and the brightness
  range was in raw units, which swamped the rest), and measured correctly on the 14 sample sessions
  they still look the same on every target, because a single 10 s sub is too shallow. The settings
  on the sample sessions are unchanged apart from the black point below. A session with no name now
  shows as Unknown instead of a guess (the SWAN comet session showed as Wide Field).
- `--auto` leaves values from `--preset` and from a `--config` file as they are, as it already did
  for flags typed on the command line: `--preset narrowband` no longer loses its stretch and
  denoiser, and a saved `_config.toml` given to `--config` repeats the run that wrote it.
- The preview black point's shallow-stack limit goes by total exposure, not frame count: 45 subs of
  15 s or 30 s (the M13 and M37 sample sessions) count as deep and keep their 3 sigma black point,
  shown at about 2.25 sigma after the blend, instead of being held at 2.
- `--auto` no longer turns Richardson-Lucy deconvolution on for star fields with stars wider than
  4 px (it only did with an explicit `--denoiser` or without the network's weights); RL rings every
  star of a crowded field. `--deconvolve rl` still asks for it.
- The Setup tip for astronomy cameras no longer says mono cameras come out wrong.
- The Origin Mark II camera profile is measured, no longer provisional: 0.01055 e-/ADU at ISO 1000
  (from 9 sessions) and 0.02109 at ISO 500 (one session), with per-channel noise floors and the bias
  pedestal, about 6% under the header's EGAIN / 25. The sessions came from roelb on Cloudy Nights
  (Belgium, Bortle 4 by his account), thank you. Photometry error bars and gain checks on Mark II
  runs use them; a run no longer prints "provisional profile".
- The Origin Mark II profile also covers ISO 200 (0.0515 e-/ADU, from the twilight start of one
  session), so ISO 200 Mark II runs get a gain from the table instead of the session's own estimate.
  ISO 500 and 1000 were re-measured on all 21 of roelb's sessions and agree within 1.5%.
- `tools/measure_camera_profile.py` finds an Origin session's bias in its `Calibration` folder
  (or takes `--bias`) and measures the session's colour layout with its own Bayer pattern. It skips
  0-byte light files that an interrupted copy leaves behind.

### Fixed
- Security: the files OriginStack keeps beside a stack to save time (`<stem>_phase4cache` and the
  arrays in `<stem>_checkpoint`) are plain number arrays now. They were stored in a format that can
  carry code, so opening a stack from someone else together with such a file could have run it. A
  cache or an unfinished run's checkpoint from an earlier version is not read; it is made again.
- A winsorized combine no longer crashes on a pixel that holds infinite samples.
- Files of yours in the temp folder are no longer deleted. The clean-up of files left by a crashed
  run went by name, and `--temp-dir` can be a folder with your own images in it: an `M31_stack.fits`
  there (with its `.jpg`, `_config.toml` and `_coverage.fits`) or a `master_*.dat` older than a few
  hours was removed at the next start, and a stack named after one of the session folders was
  overwritten. The per-session stacks of a multi-session run now go into a subfolder of their own,
  `originstack_sessions`, and the clean-up looks for them only there. Session stacks kept after a
  failed combine stay until you delete them. Session stacks that a crashed earlier version left in
  the temp folder are not cleaned up any more; delete them by hand.
- Files from other programs that were misread:
  - XISF from PixInsight: colour images came out scrambled (the file leaves out that its colours are
    stored one after the other) and the header keywords (filter, exposure, camera) were not found.
    A calibrated frame that is not debayered yet is debayered now. Checked on files from PixInsight
    1.9.3 to 1.9.5. A `Master Light` in a session folder is left out, like other programs' stacks.
  - 16-bit SER video: the two bytes of each value were swapped in files from most capture programs.
    The order is found from the pixels now. A video that was cut short gives the frames it holds.
  - Lights stored as 0..1 values (calibrated in PixInsight or Siril; FITS, TIFF or XISF) were all
    rejected as a "flat image". They are put on the camera's 0..65535 scale.
  - Colour TIFFs with the colours stored one after the other were cut to three columns. A TIFF that
    holds many images is refused with a reason.
  - `XBAYROFF`, `YBAYROFF` and `ROWORDER` are followed, as Siril does. Frames with an odd offset
    (a subframe) or stored bottom row first had wrong colours. Origin, Seestar and DWARF frames do
    not have these keywords and are unchanged.
- XISF export (`--export xisf`) follows the XISF specification: keywords are written where other
  programs look for them, and the range of the values is given. Checked in Siril 1.4.5; not yet in
  PixInsight.
- A damaged file (a copy that was cut short, or an empty file) costs that file, not the run. A
  damaged first light ended the run before anything was stacked. A damaged first dark, flat or bias
  left the session without that calibration, and nothing said so. An empty light among frames with
  a filter name was stacked as a filter of its own, which also changed the name of your output.
  Damaged files are now left out by name, and a calibration frame of another size is left out too
  (it ended the run). When no light at all can be read, the error says why.
- Dual-band filters other than the Origin's Nebula slot are recognised: the Seestar's LP position,
  the DWARF's Duo-Band, and L-eXtreme, L-eNhance, L-Ultimate, ALP-T, NBZ, UHC and dual-, tri- and
  quad-band names. Their sessions skip grayworld white balance, SCNR and the gray-locus colour
  calibration, which took the OIII colour out of an OIII-filter Lagoon. Not yet checked on a real
  Seestar LP session.
- Several sessions stacked separately, of which only one gave a stack (the other nights were
  clouded out): that stack is now finished and written to your output, and the sessions left out
  are named. It used to be deleted with the temporary files while the run said "All processing
  complete". The same happened with `--hierarchical` on a folder holding a single session.
- `--plate-solver astap` works. ASTAP was given its options in the wrong units (the right ascension in
  degrees instead of hours, the pixel scale in place of its star count), so it stopped on an error for
  every stack with a known focal length, and only `--verbose` said so. Tested with ASTAP 2026.03.05 on
  an Origin stack: the solution agrees with the built-in solver's within 0.1 pixel. When ASTAP cannot
  solve an image, the reason is printed and the built-in solver tries. The image is no longer uploaded
  to astrometry.net in that case (it was, with an `ASTROMETRY_API_KEY` set). It also runs under
  `--offline` now.
- A run that makes no stack at all, because every frame was rejected, now ends with an error (exit
  code 1 on the command line) instead of "All processing complete".
- Resuming an interrupted run: a frame that cannot be read again is tried once more and then left
  out of the stack, with a warning; it used to go in as an all-black frame.
- Changing a registration or stacking setting and running again reuses Phase 1 with every frame it
  had accepted. Frames that the earlier registration had dropped were missing from the new stack,
  whatever the new settings. A checkpoint written by an earlier version cannot tell which those
  were, so with changed settings it starts over once.
- AAVSO reports and light curves: each frame's time now uses its own exposure. Half the first
  frame's exposure was added to every time, so in a session that mixes exposure lengths the other
  frames' times were wrong by half the difference. `_lightcurves.csv` has a new `exptime` column.
- Light curves and double stars, for frames without `DATE-OBS`: the estimated time no longer
  shifts when earlier frames were rejected.
- `--spike-reject` and `--banding-removal`: when the step fails on a frame the run now says so,
  with the number of frames, instead of using those frames uncorrected without a word.
- `offline = true` in a `--config` file now also stops the command line's update check, which used
  to start before the file was read.
- Privacy statements (website, `SECURITY.md`, `CODE_SIGNING_POLICY.md`): they now say, as the
  README did, that a comet run sends JPL Horizons the observation times and the session's GPS
  position rounded to 0.1° (about 10 km), and they name every service the app can contact.
- A worker process that dies (out of memory, or a crash in native code on one frame) no longer ends
  the run. The frames left are done again with fewer workers, and a frame that ends its worker
  every time is rejected by name. When workers keep dying the run stops and says why.
- Worker processes no longer stay behind, holding memory, when OriginStack is killed or crashes.
- An error that ends Phase 1 shows at once instead of after the remaining frames were processed.
- Cancel works while a resumed run reloads its frames, and `--matched-filter` and `--drizzle-kernel
  psf` work when a run resumes after registration (they were skipped).
- A stack made from the only session of its filter keeps its frame count and the rest of its header,
  so `--merge` accepts it.
- The calibration report reads Origin Mark II calibration frames correctly (checked on frames
  that roelb on Cloudy Nights shared from his site in Belgium, Bortle 4 by his account, thank
  you): the flat's colour channels are named by the session's Bayer pattern instead of always
  RGGB (a GBRG flat's blue plane was printed as G1), the dark is rated by its level above the
  bias (every Origin dark sits below its bias and was called "Poor, warm sensor"), and the bias
  noise is measured before the master is smoothed (a Mark II bias master with 31 ADU of noise
  read 1.0 ADU). Report only: calibration and the stack are unchanged.
- A crash in post-processing (out of memory, for example) no longer costs the stack. The linear
  stack is saved before that phase starts, and when the run fails it becomes the output FITS, so
  `--from-stack` can finish it without stacking again. It used to be written only at the end. A run
  you cancel still leaves an earlier output as it was.
- A full disk, a crash or a power cut while a FITS file is written no longer destroys the earlier
  file of that name: the new one replaces it only once it is complete. The same goes for
  checkpoints.
- The window no longer stops responding on long runs (reported on a 16-panel mosaic). The
  frames table rebuilt every row for each new frame and the frame graph redrew in time that
  grew with the square of the frame count; the table now adds only the new rows and the graph
  works out its scale once. On a simulated 16-panel run with the frames tab open, each update
  took about 0.5 s by 1,300 frames and now takes about 30 ms at 1,500. The log pane also kept
  showing new lines only for the first 500 of a run; it now follows the whole run.
- `--imagemm` in a run that stacks several sessions separately: every session wrote the same
  `<output>_imagemm.fits`, each overwriting the one before, so only the last session's
  restoration was left. Each session now writes `<output>_<session>_imagemm.fits`. The run also
  says when ImageMM is skipped because the proper coadd could not measure the PSF.
- A run over several session folders (one stack per session) left a session whose frames
  were shot through more than one filter out of the final picture: its per-filter stacks were
  made in the temp folder and never combined. Each filter's stacks are now combined across
  sessions. The combine also makes the output folder when it does not exist yet.
- A multi-session run that pools every session's frames into one stack (sessions whose
  rotation cannot be predicted) averaged frames shot through different filters together; it
  now stacks each filter separately, as the per-session path already did.
- Short stacks (around 25 frames) no longer come out of the learned noise reduction and the
  learned deconvolver with a blotchy sky. Both put back the large-scale part of what the network
  removed, so that faint extended light it flattened returns; on a short stack that also put
  back the sky's 8-16 px noise, which the network leaves and the stretch then shows as blotches.
  That part is now put back only where it stands out of the noise (galaxies, nebulae, faint
  discs, stars), and left out of empty sky. On simulated 25-frame stacks the 8 px sky mottle in
  the preview dropped 34% with `--denoiser nn`, 28% with the automatic settings' galaxy mix and
  18% with the default deconvolver mix, with star flux and sharpness unchanged; on deep stacks
  the sky got a little smoother too. Faint discs of 0.2-1.2 sky sigma peak kept 80-119% of their
  light, against 98-120% before. `--config nn_restore_gate=false` restores the old behaviour.
  Not applied with `--deconvolve survey` or `--nn-uncertainty`, which were trained or calibrated
  on the old output.
- Proper coadd: a frame's PSF fit no longer starts from the reference stack's Moffat beta.
  The reference blends frames of different seeing, so its wings are heavier than any one
  frame's; started there, the widest-seeing frame's fit could stick at the beta floor and read
  its transparency up to 1.4x too high, which weighted that frame up to 2x in the stack. The
  fit now starts from the reference's width with the default beta. Depending on the platform's
  optimiser, this made `tests/test_imagemm.py`'s flux check fail (3% off).
- A folder holding only camera RAW, TIFF or XISF lights, with no FITS files and no
  session subfolders, no longer stops with "No FITS files found"; it is stacked as a
  single folder like a folder of FITS lights.
- A folder holding only planetary video (SER or AVI) no longer stops with "No FITS files
  found": a video that shows a planet goes to the planetary stacker (multipoint) without
  `--planetary-align`, and SER video of anything else is stacked frame by frame as lights.
- Seestar photometry no longer reads the header's `GAIN = 80` (a camera setting) as
  80 electrons per ADU.
- Photometry's noise model now runs on cameras with faint raw skies (Seestar, DWARF mini);
  it needed more sky than their 12-bit data has, and the error bars fell back to a single
  gain without saying so.
- A session whose own plate solve (Origin `info.json`) is for another part of the sky is
  detected and its position dropped, with a warning, instead of being written to the output and
  used by colour calibration and the other sky-position steps. On Stephan's Quintet
  2025-10-30 the scope was pointed 5.4 degrees off its solve; colour calibration had fitted
  8 chance matches.
- `--use-gpu` no longer marked experimental. On a real session its stack is bit-identical to a CPU
  run. Fixed on the way:
  - With CuPy installed, every Phase 1 worker imported it (and printed a CUDA warning), with or
    without `--use-gpu`: Phase 1 of a 26-frame session took 28.5 s instead of 19.0 s. CuPy is now
    imported only for `--use-gpu`.
  - The GPU Phase 1 path (`--gpu-phase1 on`, or `-j 1`) skipped the hot-pixel pass on the mosaic,
    the session CFA equalisation and the native white balance: star FWHM 4.0 px instead of 3.8, a
    stack that differed from the CPU one, and Phase 1 in 2m09s instead of 9.3 s (part of that CuPy
    compiling its kernels on a first run). Now 8.6 s, bit-identical.
    Frames now return to the host right after the GPU calibration.

### Removed
- The `astropy` dependency, and with it `pyerfa`, `astropy-iers-data`, `PyYAML` and `packaging`
  (about 58 MB). OriginStack now has its own FITS reader and writer, sky coordinates, period
  searches and sigma-clipped statistics, each checked against astropy in the tests. What changes:
  the packaged app's target altitude now counts precession, as a source install's always did; FITS
  files compressed with HCOMPRESS or PLIO are refused with a message (Rice and gzip `.fz` files
  still open); a stack whose sky coordinates use a projection other than TAN, SIN, STG, ARC or ZEA
  (TPV, for one) counts as not plate-solved; Rice-compressed files open more slowly (1.2 s
  instead of 0.25 s for a 12-megapixel frame).
- The native module's optional `triage` build feature and its `tract-onnx` dependency (78 Rust
  crates). `--transient-triage` always scores with the numpy version, as every normal build already
  did. A `--transient-triage-model` must have the bundled model's architecture.
- The `tqdm` dependency. The command line draws its own progress line, with the same count, elapsed
  and remaining time and speed; the remaining time now comes from the average speed so far.
- The `tomli` fallback for `--config` files on Python 3.10: the required numpy already
  needs Python 3.11 or later, which reads TOML by itself.
- The SignPath signing steps in the release workflow: the project does not use SignPath, and
  releases ship unsigned. `CODE_SIGNING_POLICY.md` now says so.
- `--bg-method physical` (the physical sky model). It declined on every field narrower than 5
  degrees, which is every Origin field, and fell back to DBE. A saved config that asks for it
  now runs DBE and says so. `--light-pollution-azimuth` went with it.
- `--fix-atmospheric-dispersion` (with `--plate-scale`, `--zenith-angle`, `--parallactic-angle`).
  The chromatic aberration correction in Phase 1, on by default, already moves R and B onto G
  using the session's own stars, which takes out the mean atmospheric dispersion too, so this
  post-stack shift corrected it a second time. The drift during a session is a fraction of a
  pixel at Origin's 1.48"/px. The old flags are still accepted and ignored, with a notice.

## [2.32.0] - 2026-12-15

### Changed
- Elastic registration, the session distortion model and local normalization are used by
  default where they help, and the log says which ran and why:
  - Elastic registration runs when the residual check's sample of frames shows the stars at
    least 15% (and 0.1 px) closer after a local field, scored on stars the field was not fit
    to. It costs a star match on every frame and the 32-bit aligned stack, and it found
    nothing on five real sessions (Origin, DWARF mini and another colour camera): Black Eye
    0.43 -> 0.44 px, so that run took 1m48s instead of 4m09s with it always on.
  - The distortion model runs whenever elastic registration does not, and is applied only
    if it beats the noise on held-out frames, as before.
  - Local normalization runs when the frames' background gradients differ by at least a
    quarter of a frame's sky noise; otherwise only their sky levels are matched, as before.
    On a DWARF mini twilight session (9.3 sky sigma) it lowered red noise 8%; on steady
    nights (0.11-0.13 sky sigma) it stays off.
  `--no-elastic-registration`, `--no-distortion-model` and `--no-local-normalize` turn them
  off; `--elastic-registration` and `--local-normalize` use them on every session.

### Fixed
- Frames without darks no longer register onto their own hot pixels. A source at the same
  sensor pixel in most frames is the sensor's, not the sky's; star matching now leaves such
  sources out (unless the field itself never moved). On a DWARF 3 Rosette (three sessions,
  no darks) ~125 of ~390 sources per frame were hot pixels, the match locked onto them for
  157 of 651 frames, and the residual check rejected those frames.
  Such sources are now found per session folder and need to recur in only 30% of a
  session's frames (was 60% of a sample over the whole run): a warm pixel in 15 s frames is
  detected in only some of them, and the largest session dominated the sample. On that
  Rosette the filter now finds 181 positions instead of 10, and 2 of 651 frames fail the
  residual check instead of 44. Origin sessions with darks are unchanged.
- A run resumed from its Phase 1 checkpoint registers as the uninterrupted run does. The
  checkpoint did not keep the frames' star catalogues, so a resumed run matched stars
  without them: on the DWARF 3 Rosette 279 of 651 frames failed the residual check instead
  of 44.
- A target folder named in one camel-case word (`RosetteNebula`) is read as `Rosette Nebula`;
  it matched no known name and could not be resolved, so the run had no target type.
- A bright sensor edge no longer darkens the rows beside it. The master bias and dark are
  smoothed before calibration, and a row or column that stands out from its neighbours in every
  frame was smoothed with the rest: a Canon EOS 40D's last four rows (up to ~15,000 ADU) were
  spread ~20 rows up the master dark, which took up to 2,000 ADU too much out of the bottom of
  each light. Such rows and columns are now kept sharp; the rest is smoothed as before.
- Hot pixels in the master dark no longer leave dark streaks in the stack. The master dark is
  smoothed before calibration, and it was smoothed with its hot pixels still in: each one spread
  into a faint disc that was subtracted from every light and, as the frames drifted, walked into
  curved dark trails (Canon EOS 40D, Pleiades: ~1,000 hot pixels near 14,700 ADU, 18 darks).
  The hot pixels are now filled from their neighbours first; they are still repaired in the
  lights from the hot-pixel map as before.
- DSLR and mirrorless RAW frames stack. They were read black-subtracted, clipped at zero and
  scaled to 0-1, so a Canon's master bias read 0.0 +- 0.0 and every light failed the flat-image
  check; they are now read in the camera's own units with its offset, as a FITS camera delivers
  them, and the bias and dark frames take it out. Exposure time and ISO are read from the EXIF
  again (`_getexif()` exists on JPEG images only, so every CR2 came without them, and darks
  could be neither matched nor scaled). On 111 Canon EOS 40D lights with darks, flats and bias:
  0 accepted before, 110 now, stacked per ISO.
- A project folder laid out the Siril / DeepSkyStacker way (`lights/`, `darks/`, `flats/`,
  `biases/`, and that program's results beside them) stacks `lights/` with the type folders as
  its calibration. The results in the folder itself (a Siril 0.99 stack carries no frame count)
  were taken as the only two lights. The target name comes from the project folder, not `lights`.
- A folder of camera RAW files without `rawpy` installed (a source install) says so, instead
  of looking empty.
- Frames without pointing keywords (Vaonis Stellina) now get a sky position, and with it Gaia
  colour calibration. The target is read from a folder name with a compact date
  (`IC4756-20220715`), resolved through CDS Sesame when SIMBAD has no exact match or does not
  answer, and the first frame is plate-solved around the target with the instrument's known plate
  scale (Stellina: 400 mm, 2.4 um, 1.24"/px). On a 72-frame Stellina session of IC 4756 the
  stars went from uniformly blue-white to their real colours (247 Gaia stars).
- A frame's `EXPOSURE` keyword stands in for a missing `EXPTIME`, in seconds, except on a
  Stellina, which writes milliseconds. The stack's `INTGTIME`/`TOTEXP` were empty on such data.
- The Microsoft Store version no longer shows the update notice or offers to download the
  GitHub installer. The Store updates its own copies, so the check is skipped when the app runs
  from a Store (MSIX) package.
- `--transient-detect` removes each epoch's sky gradient, not just its level. When the two
  nights' gradients differed, the leftover slope was read as change along one edge of the
  frame: on M33 (2026-02-07 against 2025-09-19), 466 of the 500 candidates were "fading"
  along the right edge, and the significance image ran from +9 to -27 sigma across the
  frame. It now stays within about +/-3 sigma.
- `--from-stack` keeps the formats given with `--export`. The earlier run's saved
  `_config.toml` records which formats that run wrote, and it overrode the command line, so
  `--from-stack stack.fits --export xisf` wrote no XISF file.
- DSLR and mirrorless RAW sessions no longer use darks taken at another ISO than the lights.
  The dark is scaled by exposure only, so an ISO 1600 dark on ISO 640 lights left dark streaks
  (a Canon EOS 40D set). Such darks are now dropped with a warning, and the lights are
  calibrated without a dark if none match. FITS cameras, the Origin included, keep their darks
  as before: leaving the Origin's ISO 200 dark out of ISO 500 sessions measured worse.
- `--field-check` skips itself when the stack's WCS misses the stars (fewer than half of the
  100 brightest detections have a Gaia star within max(2, FWHM/2) px), instead of reporting
  bright "new sources": a Stephan's Quintet night with an unrefined WCS listed 12 of G 9-10.

### Added
- Frames with neither pointing nor optics in their headers (a DSLR on a telescope records a
  focal length of 0) get a sky position, and with it Gaia colour calibration, when the
  target is known: the first sub is solved around the target's position with the plate
  scale searched (0.5-8 "/px, at most 45 s). A Canon EOS 40D Rosette solves in ~6 s at
  2.72 "/px.
- Desktop app: on first launch it asks which camera took your pictures (Celestron Origin, Seestar,
  DWARF, DSLR or mirrorless, astronomy camera, something else); *File > My camera* changes the
  answer. Until a folder is chosen, Setup shows a tip for that camera (which folder to choose, what
  to turn on) with a link to its guide, and an Origin-only option (comparison with the Origin's own
  stack) is hidden for other cameras. Runs still identify the camera from the frames' headers.
- Desktop app: live stacking at the telescope, on by default (*Live stacking* in Setup). Press
  Start while a session is still being captured and the app watches the folder, stacking each new
  frame as it lands (calibrated, aligned with field rotation followed) and showing the growing
  stack and its signal-to-noise; the picture keeps its zoom as it updates. *Stop and finish* then
  stacks every frame in the folder with the full pipeline, so the result is the same as a normal
  run; pressing the button again cancels that. A folder with no new frame for 10 minutes, or one
  holding several sessions, is stacked as usual straight away, and Setup says so before Start
  (for example "no new frame for 3 days, so the session looks finished"). The command line
  keeps `--live` off by default, and a saved `_config.toml` never turns it on.
- `--transient-detect` labels each candidate with the catalogue that explains it, in new
  `catalog_match` / `catalog_name` / `catalog_sep_arcsec` / `gaia_g` columns of
  `<output>_transients.csv`: `asteroid` (a known solar-system object from SkyBoT, looked up
  in the epoch the change points to: a brightening in this stack, a fading in the
  reference), `variable` (VSX), `star` (Gaia DR3), `bright_star` (within a bright star's
  halo), or `none`. The log prints the counts. Like the triage score it is advisory and
  never drops a candidate. It needs a WCS and the network (Gaia cones are cached); with
  `--offline` and no cached cone the candidates read `unchecked`. On two M33 nights, 491 of
  500 candidates were on Gaia stars and 9 had no counterpart, 8 of them in the galaxy's
  core.
- `--deconvolve survey` (opt-in): the learned deconvolver, then a fusion network that uses the
  field's own Pan-STARRS DR1 g, r, i image as a prior. On 8 held-out stacks (43 crops scored
  against SDSS/Legacy) its error was 0.94 of `--deconvolve nn`'s, better on 31 of 43, about even
  on Sculptor where Pan-STARRS is shallow. It stays opt-in because part of the detail comes from
  the survey, not your data: an odd/even split-stack test agreed with the stack's own data less
  than `nn` does on 43 of 47 crops. The outputs say so (`SURVFUSE`/`SURVSRC`/`SURVMODL`/`SURVFRAC`
  in the FITS header, TIFF description and XISF keywords); the linear data is never changed. The
  first run on a field downloads 160-290 MB (3-4 min, cached in `ps1_cutouts/`, then ~15 s). It
  falls back to `nn` with a log note without a WCS, south of Dec -30, offline and uncached, on a
  failed download, with too few matched stars, or on a mono stack.
- `--field-check` measures each moving object for its MPC ADES report instead of listing points
  on its fitted track: windows along the track are stacked in up to 3 time segments (at least 5
  frames each), centroided, and measured in G with Gaia-based astrometric and photometric errors;
  segments below SNR 8 or blended with a star are left out. The report follows ADES 2022 PSV
  (mid-exposure UTC times, decimals by the ADES rule, comment lines of at most 100 characters)
  and passes the IAU ADES validator. New `--mpc-observer` (required for a report) and
  `--mpc-measurer`; the telescope block comes from the camera profile (Origin, DWARF mini).
- `--planetary-align multipoint|frame` (opt-in, default `off`): a lucky-imaging stacker for
  planetary SER video. `multipoint` covers the disk with alignment points, each with its own
  shift and its own sharpest frames (`--planetary-keep`, default 0.25; `--planetary-ap-size`,
  default about a quarter of the disk); `frame` uses one shift per frame. On simulated 400-frame
  videos the equivalent blur went from 2.50 px (`--preset planetary`) to 1.45 px, and from 3.10
  to 1.75 px under strong distortion. Not yet tried on real Jupiter or Saturn video; no
  derotation, drizzle or dispersion correction.

## [2.31.0] - 2026-12-12

DWARF mini support, cleaner stacks from nights whose sky changed (twilight, moonrise), a steadier
brightness scale from the proper coadd, faster stacking reads, and a much cheaper `--local-normalize`.

### Added
- DWARF mini (telephoto camera) support: the camera is recognised from its headers (its `GAIN`
  is the scope's setting, not e-/ADU), with a measured gain profile at GAIN 0 (9.6 e-/ADU) and
  GAIN 60 (1.15). The scope's session folders work as saved: its own stacked file is left out, and
  its calibration library (`calibration/{bias,dark,flat}`, or the scope's `CALI_FRAME/<type>/cam_0`
  and `DWARF_DARK`) is found beside the session, with exposure, gain, temperature, filter and frame
  count read from the file names. Flats of a filter other than the lights' are not averaged in.
  Gain and test data: GitHub tepliyk/dwarf-mini-aavso (data CC BY 4.0).

### Changed
- **`--local-normalize` adds a few seconds at most to a run instead of about 2 minutes, and no
  longer doubles the aligned stack's disk space.** Each frame's background is measured while it is
  aligned, and the correction is applied as frames are read instead of rewriting them, so the
  aligned frames stay in the default half-precision store (a 128-frame session: 4.5 GB instead
  of 9.1 GB; the whole run 2m29 against 2m30 without local normalization, was 4m39). Stack
  noise and star sizes are unchanged against the old full-precision path (within 0.2%). On some
  frame sizes the old code left the frame's last row or column uncorrected; it no longer does.
- `--local-normalize` matches backgrounds on an 8x8 grid instead of 24x24. The finer grid printed
  a mottle of cell-sized blobs into the stack (up to +-27 ADU), measured on six sessions; at 8x8
  the mottle is gone. Measured at a matched flux scale it gains little: signal-to-noise unchanged
  on Pinwheel and on a session with a rising Moon, 2-3% higher on a twilight session. Leave it off
  unless the sky changed visibly during the session.
- Reading the aligned stack is faster in every run: the combine and the proper coadd decode
  frames (and subtract the local-normalization correction) in one native pass, 4-9x faster per
  frame with the same result (combine 12 -> 9.5 s on a 128-frame session). Needs `astro_native`
  0.68.0, which also stops the background-grid kernel from blocking the other alignment threads.

### Fixed
- **Sessions whose sky changed during capture (twilight, moonrise) stack without extra noise.**
  Each frame's sky level is now matched to the session's mean before frames are combined. Without
  that, the frames from the bright part of the night were kept at some pixels and rejected at
  their neighbours, which made the plain sigma-clipped stack (`--no-proper-coadd` and the other
  stack methods) up to 3x noisier and its stars 5% wider on a twilight session; the default
  output gains 1-2% signal-to-noise there. Steady-sky sessions are unchanged (eight sample
  sessions: within 2% per channel, +0.1% on average). This is also all that `--local-normalize`
  gained on that session.
- The proper coadd (the default combine) picks its PSF stars by how far they stand above the
  sky around them. It ranked them by their raw peak, sky included, so on a bright sky it used
  faint stars on the brightest part of the frame, below a single frame's noise, and the stack's
  brightness scale shifted by up to 7% with which stars were picked. Star sizes and
  signal-to-noise are unchanged on eight sample sessions (within 2% per channel, +0.4% on
  average); the brightness scale moves by at most 1%.

## [2.30.0] - 2026-12-10

A colour temperature slider in the stretch editor, `--elastic-registration` keeping the frames its
displacement field aligns, desktop runs in a process of their own, cancel that reaches every phase,
and no more ripples around bright stars in a proper-coadded stack.

### Added
- **A temperature slider in the stretch editor.** Makes the finished picture warmer or cooler
  than the calibrated colour (-100 to +100 mireds). The sky stays neutral and the linear stack is
  not changed; saved stretches and undo include it.

### Changed
- **`--elastic-registration` keeps frames its displacement field aligns.** The registration
  residual gate judged frames by their rigid alignment, before the elastic field that corrects
  them. A frame that fails is now scored again after its field, on stars the field was not fit
  to, and kept if it passes. On a 15-frame ZWO session the two frames dropped at the end of the
  night are kept: stars 1% wider, sky noise 5% lower. The frame report notes the residual.
- **Desktop runs happen in a process of their own.** A crash or an out-of-memory kill in a run is
  now reported as an error and the window stays open (before, it took the window with it). Switching
  the Phase 4 steps afterwards works as before. `ORIGINSTACK_RUN_IN_PROCESS=1` brings back the old
  in-window run.
- **Closing the window during a run cancels it and waits for the clean-up** (at most 15 seconds;
  closing again quits at once) instead of asking for confirmation.
- **The comparison with the Origin's own stack is faster**, about 15 s to 10 s on a 6 MP stack, with the
  same results.

### Fixed
- **A window that could not be used after a bad saved layout.** A saved Setup pane of width 0 or a
  window position past the screen edge is reset to the defaults when the window is restored, and the
  preflight and status labels wrap so they no longer widen the left pane.
- **A run that did not stop.** Cancelling now reaches registration, stacking and Phase 4 (not only
  Phase 1), and a cancelled Phase 1 no longer holds every raw frame in memory.
- **Ripples and dark rings around bright stars in a proper-coadded stack.** The proper coadd's
  matched filter passes, at the frequencies where its fitted Moffat has no power, whatever a very
  bright star holds there (a clipped core's edges, the wings of a wide PSF), so every star above
  ~100 sky-noise sigmas drew axis-aligned streaks 50-60 px out (a 31-frame Pleiades night at 12 px
  FWHM: 5-10x the noise; a 6 px night: none). Merged into a many-night stack they showed as a dark
  moat and, through `--deconvolve nn`, as black rims on the smaller stars. Around such cores the
  result now goes back to the normal stack of the same frames (reach 4.5 PSF FWHM, level and gain
  matched from the data, no step), so stars lose the proper coadd's sharpening only there: mid-
  brightness star widths and noise are unchanged on a clean night. Stacks made before this
  carry the ripples (re-stack the affected nights; `--merge` of old stacks inherits them).

## [2.29.0] - 2026-12-06

### Added
- **How far to trust the learned sharpening, pixel by pixel.** `--nn-uncertainty` (with
  `--deconvolve nn`) writes `<output>_nn_uncertainty.fits`: for each pixel, how far the sharpened
  fine detail may be from the truth. It was calibrated against SDSS and Legacy Surveys images of
  Origin stacks the network never trained on, and tested on five other targets: on 93-95% of
  those pictures at least 90% of the pixels were within it. Typical width is about one sky-noise
  sigma; it widens where the network changed the stack most, the place to look for made-up
  detail. Saturated star cores are left blank. The guarantee is for Origin stacks at the two
  default sharpening blends (0.75, and 0.35 under `--auto` for galaxies); other blends get the
  wider of the two maps, and other cameras get a note in the log.
- **`combine` reads TIFF and XISF channels**, not only FITS, so each filter can be post-processed
  first (`--from-stack FILTER.fits --export tiff`: background, denoising and the learned
  deconvolver per filter) and the results combined. Tried on 3 x 10 h of Soul Nebula Ha / OIII /
  SII from a ZWO ASI294MM Pro: each filter solved (1.15"/px), the learned deconvolver ran, and SHO
  (with `--scnr 1`) and HOO came out as expected.

### Changed
- **Sharper learned deconvolution (v4.1).** `--deconvolve nn`, which `--auto` uses for galaxies,
  nebulae and star fields, has new weights: v4 fine-tuned on stacks made by the current pipeline.
  Against SDSS/Legacy Surveys images of five targets it never saw, the result is closer to the
  truth (error -2 to -3%) with stars 2-4% narrower and 3-13% fewer peaks that are not in the
  survey. In the finished picture of five test stacks, stars are 4-30% narrower on four (Pleiades
  most) and unchanged on the fifth, sky noise moves by under 2%, and star colour, faint-source
  flux and ringing are unchanged. The extra faint peaks on the Pleiades are real: a deeper second
  night shows every one of them.
- **Faint nebulae that fill the frame come out brighter.** The automatic stretch lifts a nebula's
  faint outer parts when part of it is brighter than the white point (Orion's core), but not when
  the brightest pixels are stars: 10 hours of Soul Nebula H-alpha rendered dim. It now also lifts
  a nebula whose extended light, with the stars filtered out, covers at least 5% of the frame.
  Faint-region lightness: Soul Nebula 7.3 -> 10.6 L*, California Nebula 5.9 -> 7.0 L*, with the
  sky noise more visible (17-55%). Galaxies, clusters and star fields, and nebulae that were
  already lifted, render exactly as before.
- **`combine --mode sho` removes the green cast by default** (SCNR 1). The Hubble palette puts
  H-alpha, the strongest line, in green, and without it the whole field came out green; with it
  the usual gold/blue palette. `--scnr 0` turns it off; other palettes are unchanged.

### Fixed
- **Mono stacks no longer run the colour steps.** A single-filter or mono-camera stack (one
  narrowband filter, a mono SER/XISF, a foreign mono stack in `--from-stack`) used to get a Gaia
  colour calibration -- a 30 s query that ends in scales of exactly 1.000 and a log line claiming
  a calibration -- plus SCNR and the gray-locus step, all with nothing to do. They are skipped with
  a note when the three channels are identical.

## [2.28.0] - 2026-12-02

### Added
- **The field check sees a supernova.** New sources are now found by comparing the stack with
  one Pan-STARRS g image of the whole field, fetched on the stack's own pixel grid (CDS
  hips2fits, ~30 s): the smooth light of the sky and of a galaxy's disk is removed from both,
  and a source at least 3x brighter than the survey shows there is a candidate. The catalogue
  route it replaces could not see a new source on a galaxy (Pan-STARRS lists knots all over a
  disk, and the cutout test saw the galaxy's own light), and needed Gaia's deep query, which
  ESA's archive refuses under load -- then there was no new-source check at all. Fake
  supernovae added to real stacks: Sunflower Galaxy found down to G 16.5 on the disk, M33 to
  14.5, Eastern Veil to 15, with no false candidates on those or on a second M33 session. South
  of Dec -30 the catalogue route is kept.

## [2.27.0] - 2026-12-02

### Added
- **Post-process a stack made anywhere.** `--from-stack` and the desktop app's new **Open a
  stacked image** (File menu, Ctrl+Shift+O, or drop one stack on the window) take a linear stack
  from Siril, DeepSkyStacker, a Seestar, StackingWizard or the Celestron Origin's own
  `FinalStackedMaster.tiff` -- FITS, 16/32-bit TIFF or XISF -- as well as OriginStack's own, and
  run the post-processing alone, with the step switches and the stretch editor afterwards. A
  foreign stack is plate solved from its pointing (for the Origin's TIFF, the session's
  `info.json`), and `--auto` tunes from the image itself: on the Origin's TIFF of the Black Eye
  galaxy it chose the same galaxy preset as a full run on the subs. JPEG/PNG pictures are refused
  (already stretched); an image that may be stretched gets a warning; OriginStack's own
  post-processed exports are refused with the name of the linear stack to open instead.

### Added
- **Compared with the Origin's own stack, automatically.** When the session folder holds the
  telescope's `FinalStackedMaster.tiff`, it is matched to the run's stack (rotation found from
  the stars, put on the same flux scale) and compared: star width on the same stars and noise at
  star scale are printed, and `<stem>_vs_origin.jpg` shows the target from both side by side. In
  the desktop app, **Compare** can show the Origin's stack auto-stretched beside the finished
  picture, or both linear stacks given one identical stretch. About 20 s; `--no-origin-compare`
  turns it off. M64 2026-07-19: stars 18% narrower (3.04 vs 3.72 px on 112 stars), noise at star
  scale 0.89-0.95 of the Origin's.
- **`--animate`: an animation of what moved** -- a comet against the stars (with `--comet-mode`)
  or an asteroid the moving-object search finds -- as `<stem>_animation.webp` (~300 KB, for
  sharing) and `.gif` (640 px). About 30 frames, each the average of several subs in time order,
  cut around the comet's or the mover's track, one stretch for every frame (no flicker), the UTC
  time on each. A checkbox on the desktop app's Setup page; after the run a **Play animation**
  button above the picture opens a player (pause/play, show in folder). Costs ~20 s and a few hundred MB
  during the stack; skipped with a note when nothing moves. It shows the comet where comet mode
  put it: reliable with the ephemeris (online), possibly a star on a faint comet offline.

### Fixed
- **Field check: false "brighter" stars when the deep Gaia query failed.** Without it the
  blend check was skipped entirely, so a star beside a much brighter one (whose light spills into
  the aperture) and small galaxies (which Gaia measures at their core) were reported as
  brightened: five false candidates on a Sunflower Galaxy session. The blend check now falls back
  to the Gaia stars of the photometry match, and a candidate wider than the field's stars is
  left out as extended: two candidates remain there.
- **Translations: 171 strings had lost their accented and CJK characters.** Since the
  2026-10 translation pass, 139 desktop-app strings and 32 on the translated web pages (the home
  page's download chooser among them) showed every such character as "?" -- whole Japanese and
  Chinese labels were question marks. All are retranslated, and `tools/check_translations.py`
  now refuses a translation with more "?" than its English text. The 60 strings added since
  2.26 are translated too: every language is complete again.
- **`tools/bench_vs_origin.py` matched the two stacks' brightness on pixels**, which the
  difference in star width biases (10-23% on a synthetic pair, 4-7% on M64): the gain is now
  the ratio of total star flux in a wide aperture. The README's noise ratios against the Origin
  were measured the old way.
- **Faint galaxy light was hidden after the learned sharpening/denoiser** (`--deconvolve nn`,
  `--denoiser nn`, which `--auto` picks for galaxies). The preview's white point is never set
  closer than 50 sky-noise units to the sky; after those steps the noise it counted was the
  noise *before* them (2-7x larger), so the white point sat far above the whole galaxy and the
  outer disk rendered barely above a black sky -- dimmer than the Celestron Origin's own stack
  given a plain auto-stretch. The floor now counts that noise divided by the square root of the
  reduction, never less than half the old floor. Faint zones 8-16 sky sigma above the sky, in
  L* over the sky: Black Eye (M64) 3.1 -> 7.6, Sculptor 6.2 -> 16.1, Iris 8.8 -> 14.7; the sky
  stays black. Runs without the learned denoiser are unchanged. The stretch editor's white
  marker used the noise after the step and now follows the same rule.

## [2.26.0] - 2026-12-01

### Added
- **Real-detail check** (`--detail-check`, a checkbox on the Setup page): the odd and even frames
  are stacked and run through the same Phase 4 processing, and the two results are compared at
  three detail scales. Detail the halves do not reproduce is outlined in orange in the desktop
  viewer (**Real detail**, key D; **Confirmed too** adds reproduced detail in blue) and in
  `<stem>_detail_check.jpg`, with a map (`.fits`) and per-scale numbers (`.json`). Adds about two
  minutes; skipped with comet mode, drizzle, `--merge` and a checkpoint resume.
- **Field check** (`--field-check`, a checkbox on the Setup page; needs the network): stars brighter
  or fainter than Gaia (blends, saturated stars and stars on a galaxy or nebula left out; names
  from VSX), sources Gaia does not list (checked against Pan-STARRS, SIMBAD and a survey cutout),
  known asteroids from SkyBoT matched to the stack's moving objects, and a draft MPC ADES report
  (`--mpc-code`). Shown as marks in the desktop viewer (**Findings**, key M) and written as
  `<stem>_field_check.html/.json/.jpg`. A mark is where to look, not a confirmed discovery.

## [2.25.0] - 2026-11-24

### Changed
- **The aligned stack is held as 16-bit floats** (`--aligned-stack half`, the default with the
  default combine): each frame relative to its own sky level, with a per-frame scale, so a sample
  is rounded by at most 1/4096 of its distance from the sky -- 0.1 ADU rms on 500 ADU of sky
  noise. Half the memory, so more sessions keep it in RAM, and half the disk traffic when it does
  not fit: on a 300-frame session on a 16 GB laptop (aligned stack on disk, 21 -> 10.5 GB) the stacking phase went from 3 min 49 s to 2 min 46 s and the whole run from 5 min 48 s to 5 min 0 s. The stack is not bit-identical to earlier releases, at equal quality
  (same noise, star fluxes within 0.002% median): the pixels move by 0.1-0.7% of the noise (rms;
  56-frame Rosette, 60-frame Whirlpool). `--aligned-stack full` keeps 32-bit floats. Other stack methods, `--local-normalize`,
  `--moving-objects` and `--gpu-coadd` always use 32-bit.
- **The full-field extension reads each frame once** instead of six to eight times: on a 300-frame
  session on a 16 GB laptop (frames compressed in Phase 1) it took 2 min 4 s, now 24 s. Output
  unchanged, bit for bit; it now shows progress and stops on Cancel.

- **Proper coadd is reproducible on sessions with wide stars.** Above ~0.4 cycles/px a 5-6 px star's
  PSF spectrum is below float32 rounding, and the coadd weighted its frames there by that rounding:
  any sub-noise change in the input (0.2 ADU) moved a Whirlpool stack by a fifth of its noise. Each
  frame's PSF spectrum now has a floor of 1e-5, so those frequencies -- which carry no signal --
  combine as an inverse-variance mean. Stacks with stars wider than ~4 px change at pixel scale
  (a different noise realization, 0.4-0.8% lower pixel noise; star widths and fluxes unchanged).

### Fixed
- **Per-frame star width (FWHM) is measured, not stepped.** Phase 1 counted the pixels above half
  maximum on the 2x-reduced detection image, so on a full-size frame every value was 2.26, 3.19 or
  3.91 px (a 2.0-2.2 px star flipped between the first two at random) and read 0.3-0.7 px wide; and
  finishing an accepted frame's metrics then halved it. Everything after Phase 1 read the halved
  value: the registration residual gate, the frame report and its effective exposure, the quality
  weights, `--auto`'s star-width rules. It is now measured from adaptive second moments on the
  full-resolution frame (true width to 0.05 px on synthetic stars, ~4 ms per frame), and kept
  through completion. Frame scores, the frame report and `--auto` choices change, and the default
  stack slightly: proper coadd picks its PSF stars with a detector sized to the frames' median
  FWHM, which now gets the real width (Whirlpool: 2.3 px instead of 1.6, clamped to 2.0).
- On Windows, the catalogue prefetch thread and the main thread fetching the same Gaia index tile
  at once could fail one of them with "Access is denied" (two renames onto one file); the second
  writer now retries and keeps the first one's identical tile.

### Added
- `--config dbe_halpha_reference=true` (opt-in): background extraction keeps a nebula's large-scale
  light as the all-sky H-alpha survey map (Finkbeiner 2003) shows it, so a nebula that fills the
  frame is not fitted away as gradient. Downloads a 12.6 MB map once (see "Network use").
- `--nn-local-optics` (with `--deconvolve nn`, opt-in): a local optical correction for a star-width
  gradient across the field. Star widths are measured in overlapping strips and the learned
  deconvolver sharpens only the softer strips, feathered, never past the sharpest strip's
  measured width. A second network pass over those strips; not a model of coma, astigmatism or
  colour-dependent PSFs.

## [2.24.0] - 2026-11-09

### Added
- **`--gpu-coadd`: the proper coadd's combine pass on the GPU** (opt-in; Vulkan, DX12 or Metal through wgpu, any vendor). On a real 206-frame session on a GTX 1650 Ti (stack in RAM) the pass took 9 s instead of 17 s (on a laptop with an RTX 3050 the combine was 2.5x *slower* than the CPU while Windows ran the "Balanced" power plan, because the GPU idled at a 210 MHz compute clock; on the Ultimate Performance plan it took 28.6 s against about 32 s on the CPU, and 4.7 s against 8.3 s on 48 RAM-backed frames; a Radeon iGPU was 3x slower and is declined) and the stack differed from the CPU stack by about 1e-5 of its noise (float32 on the GPU: close, not bit-identical). The GPU code is in every `astro_native` build (the `gpu` Cargo feature is on by default, crate 0.66.0: wheel 1.0 -> 3.2 MB, import +3-4 ms); the run falls back to the CPU pass, with a note, when the GPU is missing, too small or fails. Details, numbers and limits: [dev-notes/gpu-coadd.md](dev-notes/gpu-coadd.md); `tools/ab_gpu_coadd.py` compares the two paths.
- **One-click "add earlier stacks"** (desktop app): after choosing a folder, a checkbox under it offers the earlier stacks of the same target found next to the folder, in the output folder or in the last output folder (`previous_stacks.py`: a `RAWSTACK` stack whose `OBJECT` matches) and fills `--merge` with them.

### Changed
- **`--gpu-coadd` checks itself**: when the device takes over 100 ms per frame it times the CPU and falls back to it (with a note naming the power plan) if the GPU is slower; a healthy GPU is not delayed.
- **Catalogue prefetch**: the Gaia index tiles under the field and the first Gaia cone query of the colour calibration are fetched in a background thread from the start of Phase 1 (the field is known from `info.json` or the pointing keywords), instead of after stacking. The run waits at most 10 s, and only for the tiles; the deeper colour-calibration queries (their magnitude cut comes from the stack) are not prefetched. A cold index tile took 2-14 s (64 s once) on the archive, so this hides a few seconds to tens of seconds of network wait, bounded by the stacking time; a warm cache saves nothing and the result does not change. `src/prefetch.py`.
- **`--gpu-coadd` declines an integrated GPU**: on an AMD Radeon iGPU the combine pass took 92.6 s against 30.8 s on the CPU (output identical to 1.3e-5 of the noise), so the run uses the CPU, with a note. Name the adapter (`ORIGINSTACK_GPU_ADAPTER`) or set `ORIGINSTACK_GPU_ALLOW_INTEGRATED=1` to use it anyway.
- `--merge` and the hierarchical combine now warn when a stack's sky, after its flux scale, is more than 4x and 5,000 ADU away from the current stack's in any channel (`merge.sky_level_mismatch`; the stack is listed in `merge_info['sky_mismatch']`). The sky offset used to absorb it silently: a Whirlpool combine whose reference session had been calibrated with a mixed-exposure dark library (the pre-2.23 dark-temperature-model bug, +~100,000 ADU) came out at sky 200k / 121k / 167k ADU against 4-5k for healthy stacks, the other sessions rescaled onto it. Re-running that session with 2.23 or later gives a normal stack (sky 3.9k / 5.2k / 4.7k on the same lights).
- Colour calibration no longer hides a clamp: when a fit wants a channel scale outside 0.5-2 (colour-index/SPCC fits, the Phase 4 gray-locus step) the log now says which channels and what the fit wanted (a Whirlpool combine reported "R x0.500 B x0.500" as a plain success while the fit wanted R x0.33, B x0.34 -- the stack's channels were on different scales), and the solar fit's "implausible scales" message gives the star count and scatter and says the fit is not noisy. Values applied are unchanged.
- The NN deconvolution step measures the stars' FWHM several times faster (about 1.7 s -> 0.2-0.3 s for its two measurements on a 2000 x 3000 stack): the ~60 star fits run as one batched Levenberg-Marquardt solve instead of one scipy fit each, and the second measurement of the same image is no longer repeated. Same stars, same accept/reject decisions, FWHM identical to ~1e-6 on five real stacks.
- Linux and macOS bundles drop the same unused Qt payload as the Windows one (QML, Quick, PDF, Network, Qt translations, unused image plugins); the path tokens now match the Linux/macOS wheel layout.
- The `--nn-deconv-blend` field in the desktop app is labelled "Learned sharpening strength" (it was "Nn deconv blend"), with translations.
- Project: 125 silent `except Exception: pass` handlers in `src/` now log at debug level on the `originstack` logger and the convention linter (OS006) rejects new ones; `tests/test_fingerprint_coverage.py` fails when a Phase 1-3 setting is missing from the checkpoint fingerprint; `tools/perf_budget.py` and a CI step check time and peak memory of a synthetic stack; `.github/workflows/samples.yml` stacks two public sample sessions weekly; `astro_native` 0.67.0 (the GPU coadd is built in by default; `ORIGINSTACK_GPU_PROFILE=1` prints a per-stage GPU timing).

### Fixed
- A red (and green) strip along the bottom edge of a Whirlpool stack: the Phase 4 edge-band step smoothed its depth profile with a kernel as wide as a tenth of the 400-row band, which smeared the ~35 row strip (R +390, G +120 ADU) into its surroundings. At the edge it removed only 60% (R +95 left), and 40-100 rows deep it over-subtracted (R -60). The smoothing is now 2-3 rows; the edge medians match the interior (R 164 / G 326 / B 162 against 160 / 324 / 164) on that stack, and the Black Eye and Sagittarius stacks are unchanged to a few ADU.

## [2.23.0] - 2026-11-06

### Changed
- The desktop app is now a Qt (PySide6) window. Same pipeline, same settings and the same "Setup, run, preview" flow, with a smoother image viewer (zoom about the pointer, pan, before/after wipe) and the tools under the picture in tabs. The old tkinter window is gone (no `--tk`); without PySide6 the launcher shows an error dialog. The taskbar button shows the run's progress on Windows (yellow while the frame review waits, red after a failure) and flashes when a run finishes or needs you while the window is in the background.

### Added
- **Stretch and levels** (desktop app, after a run): a live editor for the preview stretch. Choose the stretch and colour mode, move strength, symmetry point, highlight protection, black point and white point with sliders, or drag the black and white markers on the histogram of the linear stack (in sky sigmas, with the stretch's tone curve drawn over it). The picture follows within about 0.4 s on a 6 Mpx stack; *Apply and save* renders at full size and rewrites the JPEG and PNG exports. Controls a stretch does not read are greyed out. *Auto-lift faint nebula* shows what the frame-filling-nebula rule chose and, switched off, hands strength and symmetry point over unchanged.
- Post-processing steps: *Update as I tick* can be turned off to change several steps and press *Apply* once. A Phase 4 re-run keeps the stretch you set.
- `render_preview_float` / `render_preview_rgb_float` take `white_pct` (the percentile that becomes white, default 99.5 as before), `nebula_auto` and `pixel_scale`.

- Desktop app polish:
  - Light and dark themes (View > Theme: follow the system, dark, light; applies at the next start). Every text colour now clears WCAG AA (the faint hint text was 2.4:1). Dropdown arrows, check marks, tab bar, focus outlines and sliders are styled.
  - Menu bar (File: choose folder, recent folders; View: tools, maximise the picture, histogram, theme; Help: keyboard shortcuts, report a problem, about). Window size, splitters, the open tool tab and the folded target cards are remembered between launches.
  - The tools under the picture collapse to their tab bar (Ctrl+T) or hide entirely to maximise the picture (Ctrl+M). The target cards fold to one line.
  - Stretch editor: double-click a slider or its label to go back to the run's value (a reset mark shows while it differs), undo and redo (Ctrl+Z / Ctrl+Y), saved stretches by name, a symmetry-point marker and value labels on the histogram, a read-out of the level under the pointer, a Log/Linear histogram toggle, and a smaller render while a slider or marker is held (full size on release). Hold **B** over the picture to see the stretch the run used.
  - Picture: a pixel inspector (I), a minimap while zoomed in, pinch zoom, a wipe line that can be dragged on the picture, a "Without stars" switch next to Compare, and a hint on the empty picture.
  - After a run, the summary lists the time spent in each phase; on macOS and Linux a tray message announces a finished run when the window is not in front (Windows already had one).

- **Frame-quality graph** (desktop app, Frames tab): one measure per frame (quality score, star width, signal to noise, stars found) in capture order, so a bad stretch of the night shows at once. Hover for the numbers and the rejection reason, click a frame to look at it, drag a box to pick several (Shift adds), then *Exclude picked*. Tick **Review frames before stacking** and the run pauses after the quality analysis, with the graph and a *Continue stacking* button; it continues by itself after 5 seconds unless you touch the graph, pick a frame or press *Stay paused*: frames you leave out are dropped before registration, nothing is recomputed. After a run, *Stack again without them* starts a new run with those frames excluded.
- `--exclude-frames NAMES`: leave named light frames (by file name, comma separated) out of a stack. The desktop app fills it from the graph; it is part of the checkpoint fingerprint like any Phase 1 setting.
- **True 1:1 viewing** (desktop app): the preview JPEG is capped at 1024 px, so zooming used to magnify a thumbnail. The picture is now measured in real image pixels: 100% means one screen pixel per image pixel, and once you zoom past the pixels shown a full-size stretch of the final image loads in the background (over 60 Mpx a point-sampled reduction) and replaces it without moving the view. The pixel inspector shows the real position and the linear value of the data (and sigmas above the sky), not only the displayed colour. The app keeps previews of up to 300 frames (was 32) so frames picked on the graph have a picture.

### Fixed
- **A session with a mixed set of darks came out with a huge sky offset, a red cast and coloured mottling.** One real Origin session (221 frames, the largest of nine, so the reference of a hierarchical merge) had a 1 s dark whose bias pedestal was already removed (median 16 ADU against a bias of 4,989), 10 s and 15 s darks, and 20 s lights. Three things combined: the dark choice ranked temperature above exposure and picked the 1 s dark (scaled x20); under `--auto` the dark temperature model (opt-in, but switched on by `--auto` with three or more dark temperatures) was fitted to all of them as if they were one exposure and evaluated 4-6 C outside the darks' temperatures (a master dark of 0 ADU, or 18,000 ADU once the 1 s dark was removed); and calibration's `+ scale * bias` term assumes the dark holds the bias, so a dark without it added `scale x bias` (+100,000 ADU) to every pixel. White balance turned that into R/G 1.65 sky and the flat's 0.75% error into coloured blotches, and the merge copied it from the reference session into the final stack.
  - The temperature model is fitted to darks of **one exposure** (the group nearest the lights'), refuses to be evaluated more than 2 C outside the fitted temperatures, refuses a dark whose level is far from the darks it was fitted to, and the master dark's exposure comes from that group, not from the first dark in the list.
  - Dark selection no longer picks a dark that must be scaled up more than 2x when others are close.
  - A master dark without the bias pedestal gets the bias added ("treated as already bias-subtracted").
  - A dark that would remove, or add, more than a typical light holds is dropped with a warning instead of producing an all-zero or hundred-thousand-ADU stack.
- Desktop app: the status line could stay on "Running..." after a run finished when the run thread was still winding down as the finished state arrived.

## [2.22.2] - 2026-11-05

### Fixed
- The colour-preserving preview (the 2.22.1 default) rendered saturated star cores and clipped nebula cores as flat blue discs: on Orion every bright star was a light-blue dot and the Trapezium region a featureless blue blob. Chroma now fades to white as the displayed luminance approaches white (`Config.PREVIEW_PRESERVE_WHITE_START`, 0.7), as in a camera's highlights; stars below that level keep their colour (Pinwheel's red stars stay red). Preview JPEG only; linear FITS, colour calibration and photometry unchanged.

## [2.22.1] - 2026-11-04

### Changed
- The preview stretch keeps colour by default: `--stretch-color` now defaults to `preserve` (the curve is applied to luminance and each pixel keeps its RGB ratios) instead of `channel`. Measured on a Pinwheel (M33) stack, star colour in the linear data followed Gaia BP-RP closely (r = 0.95) and solar-type stars sat at neutral; the per-channel stretch made the reddest stars read as saturated red in the JPEG. `--stretch-color channel` restores the previous look. Linear FITS output, colour calibration and photometry are unchanged; only the preview JPEG (and the desktop app's preview) differ.

## [2.22.0] - 2026-11-03

Speed and the desktop app. The learned deconvolution/denoising step runs about 3x faster per tile and a Phase 4 run on the Whirlpool stack went from 25 s to 16 s; the app gains a quick look preview, in-app updates, drag and drop, saved settings and a tidier layout. Twelve free sample sessions are published on Zenodo (linked from the website).

- Star reduction is about 25% faster (one colour-aware smoothing call per star instead of three).
- Faster NN deconvolution / denoising: the whole network now runs in one native call with recycled activation buffers and fused multiply-add convolutions (about 3x per tile; NN deconvolution on the Whirlpool stack 19.3 s -> 10.2 s, Phase 4 25 s -> 16 s). The result differs from before in the last bits (preview JPEG by up to 8 levels in a few pixels) and, on a CPU without FMA, from the same run on one with it; `ORIGINSTACK_NN_FMA=0` turns the fused kernel off.
- Desktop app: a **Quick look** preview of the stack appears right after registration (the 8 sharpest frames, warped, binned and averaged), instead of an empty preview until Phase 3's combine ends. On a 41-frame session it showed 12 s before the first real stack preview; longer sessions gain more. Nothing changes in the stack or on CLI runs.

### Desktop app
- Desktop app (installed Windows copy): clicking "Update available" downloads the new installer in the app, checks its size and SHA-256 against the release (GitHub hosts only), then closes the app and runs it. Portable, zip, Mac and Linux copies still open the release page.
- Sharp on scaled Windows displays: the app now opts in to DPI awareness (it was drawn at 96 DPI and stretched), and its window and sidebar sizes follow the scale.
- Preview toolbar on two rows (the Full screen button was cut off); the Compare box stays greyed out until Compare is ticked.
- A ready session shows one preflight line instead of five rows; the stale "Ready to start" text is gone while a run goes, and the log gets the height then.
- The empty Recent frames table is hidden until frames arrive, which gives the preview the room; the table's headings sort.
- Preview **Histogram** (per-channel, under the image) and the image caption no longer squeezed out of a short pane.
- Additional options: **Only changed** filter, a wider search box, and the full help as a tooltip on each description line.
- **My settings**: save the current options under a name and load them for another session (folders are not part of it).
- Desktop app: hooking one window for drops twice no longer frees the first hook's callback (only reachable from tests that build several apps on one window; it crashed them).
- Desktop app (Windows): drop a session folder, or a file from it, on the window to set the light frames. Uses the Windows shell's own drop message through ctypes: no new dependency.
- Website and tools: a sample-sessions page (twelve raw Origin sessions on Zenodo, CC BY 4.0), `tools/upload_zenodo.py` / `tools/zenodo_stats.py`, a sample regression check (`tools/check_samples.py`), and a contact address (originstack@originstack.site).

## [2.21.0] - 2026-11-02

Image-quality work from a research survey of the whole pipeline: two calibration/denoising repairs
and a per-session dark correction that change results by default, an opt-in Gaia-anchored halo
remover and a PSF-tilt equaliser, and measuring tools. Most gains are modest on sky-noise-limited
Origin data; the numbers below are what was measured.

### Changed (results differ from 2.20.0)
- **A single pre-averaged flat is blurred 4 px, not 15.** The Origin ships one library flat; the
  n-frame rule treated it as one noisy frame and erased its real pixel-response pattern. On the
  158-frame Sunflower stack 1.8-3.7% less sky structure at 16 px (all 36 comparisons lower).
  Flats of two or more frames are smoothed as before.
- **`--denoiser wavelet` estimates the noise per band.** It used the finest diagonal band's value
  for every band, which is right only for white noise; Origin stacks have correlated noise
  (lag-1 about 0.4), so most of it was left. The default Origin path (the learned denoiser) is
  unaffected.
- **Per-session dark glow scale.** A few lights are calibrated and the dark's glow scale is fitted
  on top of the exposure ratio, applied only when it is well determined (it triggers on 3 of 11
  local sessions). Markarian's Chain (19-21 C against a 31 C dark): 10-13% less 32-64 px sky
  structure in the linear stack; the final preview changes by about 2% because background
  extraction absorbs it. `--config session_dark_scale=false` turns it off. A checkpoint made
  before this version is rebuilt (a Phase 1 setting changed).
- **The wavelet and learned denoisers flatten the noise by the `--full-field` coverage map**
  first (shallow rims are about 1.4x noisier than the one sigma they assume). `--from-stack` reads
  `<stem>_coverage.fits`. Stacks of uniform depth are unchanged. `--config noise_map_denoise=false`
  turns it off.
- **The preview JPEG is dithered** (seeded triangular noise, clipped black and white untouched) so
  smooth denoised regions do not band. The PNG exports are unchanged.

### Added
- **`--halo-removal` with `--config halo_removal_method=psf`**: Gaia-anchored extended-PSF halo
  subtraction (flux scale from unsaturated Gaia stars, empirical radial PSF, per-sector cap).
  Pleiades wings at 40 px 16-23 sigma -> 4-8; star cores and a nebula behind a star are untouched.
  Falls back to the Gaussian remover with a note without a WCS or catalogue. Opt-in.
- **`--config nn_tilt_equalise=true`** (with `--deconvolve nn`): every Origin stack measured has
  star width falling along one sensor axis (left edge 12-55% wider); the network is run once more
  per strip, blended to the sharpest strip's width. Column max/min Omega 1.33 -> 1.07, Pleiades
  1.59 -> 1.08. 15-35 s. Opt-in.
- **`--config deconvolve_target_ratio=0.8`** (with `--deconvolve rl`): deconvolve to a narrower
  target PSF instead of a point, so there is nothing to ring; `-v` prints a consistency check.
- **Frame report and FITS header:** a `t_eff` column (seeing, sky and transparency combined; a
  note under 0.25) and `TEFFTIME` / `TEFFRATIO` keys: the integration time in median-quality
  seconds.
- **`--noise-validate`** also prints the finest detail the stack repeatably holds (Fourier ring
  correlation of the odd/even halves) and the SNR by spatial period.
- **Tools:** `tools/bench_lsb_injection.py` (inject faint extended light, report how much survives
  Phase 4, plus blank-sky aperture curves), `tools/eval_frc.py`, `tools/psf_census.py`,
  `tools/stack_optics_census.py`.
- Off by default, kept for experiments: `--config bg_wing_mask=true` (brightness-scaled star masks
  for background sampling; changed the preview by 0.1/255 on three real stacks) and
  `--config wavelet_cycle_spins=4` (4-7% less noise on synthetic scenes, 0.3% on real data).

### Fixed
- `--halo-removal` ran with a NaN star width on `--from-stack`.

## [2.20.0] - 2026-11-01

The learned deconvolver now works on other cameras: it rescales to the star width it was trained
on, reads monochrome and tile-compressed FITS, and `--auto` picks it when it can measure the stars.
The desktop app compares any Phase 4 step before and after, and there is a per-frame report of why
each frame was kept or rejected.

### Added
- **Learned deconvolver on other cameras.** `--deconvolve nn` measures the star width in your
  stack and, when it is outside the 2.3-5.2 px it was trained on, resamples the image to the
  nearest bound, runs the network and resamples back, so a different pixel scale no longer
  matters (checked on Seestar S50 and Las Cumbres Observatory stacks, against Pan-STARRS). Narrow
  stars (under about 4 px) keep their flux through a star-aware restore. Stacks in the trained
  range, such as Origin, are unchanged. `--auto` now chooses it off Origin too (at least 3
  accepted frames), and Phase 4 puts the previous settings back, with one log line, when the
  stack has no fitted star, fewer than 30 usable stars, a median width outside 1.1-14 px or a
  median ellipticity above 0.35.
- **Monochrome, tile-compressed and cube FITS.** Mono FITS (header says no Bayer pattern, or has a
  filter) is calibrated on its single plane and replicated to three channels, as mono SER/XISF
  already were; `.fits.fz` frames (Las Cumbres) and 3-plane FITS cubes load.
- **`--nn-deconv-blend FRAC`** sets how much of the deconvolver is kept against the learned
  denoiser (default automatic: 0.75, galaxies 0.35 under `--auto`). An explicit value now wins
  over `--auto`, including 0.75.
- **`--frame-report`** writes `<stem>_frames.csv` and `.json`: each light's verdict, the stage that
  decided it, a plain reason ("registration residual 4.93 px RMS > 1.50 px") and its metrics.
- **Calibration masters and mixed folders.** A larger master is cropped to the lights when the
  binning matches and the offset is known; other mismatches are dropped with a warning that says
  why, on every path (it was silent on some). Lights that differ in binning, frame size, gain/ISO
  or camera are split into separate stacks instead of mixed.
- **Desktop app:** a before/after window for any Phase 4 step (wipe slider, zoom, pan, hold to show
  "on"); a Copy diagnostics entry in the report-a-problem menu; the last input and output folders
  are remembered; a note under the light frames field when the camera is not an Origin.
- **Star removal (`--remove-stars-method nn`, experimental):** refills the cores left at the
  brightest unsaturated stars (bright-star leftover 0.20 -> 0.02 on Orion), and handles mono
  stacks (Las Cumbres M51 kept 0.92 of its faint structure, was 0.59).

### Fixed
- Local contrast no longer leaves a dark ring round saturated stars.
- Stars within about 30 px of the frame edge now get the same star-aware restore as the rest.

### Changed
- Heavy scipy and astropy modules load on first use, and CI gates clippy and a new lint rule.
- Python 3.12 or newer is the supported version (the installers ship 3.12, CI tests 3.12).
- `astro_native` 0.63.2: constants only, no behaviour change.

## [2.19.0] - 2026-10-30

The desktop app can switch Phase 4 steps off and on after a run, lets you pick any frame in the
recent-frames table to view it, and runs Phase 1 faster; the Gaussian blur and bilateral kernels
are quicker too.

### Added
- The desktop app can switch the post-processing steps of a finished run off and on. A
  "Post-processing steps" panel under the preview has a box per step the run used (denoisers,
  deconvolution, star reduction, local contrast, final sky flatten and others); ticking or
  clearing one redoes only that step and the ones after it and updates the preview and the
  files the run wrote. On a full Sunflower-size frame a late step takes 3-8 s instead of the
  22 s a whole Phase 4 takes. Background and chroma steps redo the whole of Phase 4. The
  starless sidecar of `--remove-stars` is not rewritten by a toggle. A "Show without stars"
  box in the same panel previews the image without its stars (the inpaint remover, run on the
  finished image) and saves `<stem>_starless.jpg` next to the preview; the stars-in files are
  left as they are. Not offered for runs with
  `--uncertainty-propagate`, `--error-aware-stretch`, `--hdr-combine`, `--annotate` or a
  multi-session combine.

### Fixed
- Re-running a session from the `_config.toml` an `--auto` run saved now processes the frames
  the same way. `--auto` asked for per-frame gradient removal on nebulae and galaxies, but it
  decides after the frames are already processed, so the step never ran on the `--auto` run
  itself; only the saved config switched it on, which made the re-run slower and changed which
  frames passed the quality gates. `--auto` no longer asks for it.

### Changed
- **Faster Gaussian blur and bilateral filter** (`astro_native` 0.63.1). The Gaussian blur behind the
  background, sky and star-detection steps now runs tap by tap with a run-time AVX2 path: on a
  2033x3041 frame at sigma 1 / 3 / 8, 24 / 63 / 177 ms became 14 / 18 / 40 ms, with bit-identical
  output. The colour bilateral filter is about 1.5x faster, also bit-identical. The crate's source is
  split into one module per domain; no behaviour changes. Kernel timings only: the effect on a whole
  run was not measured.
- The desktop app's per-frame thumbnail strip is gone; the RECENT FRAMES table does its job. Click a
  row, or step through the rows with the arrow keys, to see that frame in the preview. The frame stays
  up while the run continues; picking a stage from the drop-down goes back to following the run. Every
  processed frame now gets a thumbnail (`--ui-frame-every` defaults to 1, was 5), made from a copy
  averaged down to thumbnail size first, which costs about a tenth per thumbnail of stretching the full frame
  did. Through the app, Phase 1 of a 158-frame Sunflower session took 44 s, against 64 s before
  (three runs each, alternating, spread under 1 s). A frame rejected before it was rendered
  has no thumbnail and says so. Previously a frame picked from the strip was replaced by the latest
  stage at the next update during a run.
- A mosaic tile much fainter than its neighbours (shot through cloud, haze or dew) is now
  named in a warning. Its brightness cannot be matched to the others, so its outline shows in
  the mosaic; before, that happened without explanation.

## [2.18.0] - 2026-10-28

ZWO Seestar S50 and S50 Pro sessions get a plate solve, Gaia colour and their full galaxy
halos; Andromeda, Orion and the Horsehead look right at the defaults; and a problem report
can be copied into an email or a forum post.

### Added
- **Seestar, Dwarf and other cameras that record their pointing get a plate solve and
  Gaia colour calibration.** Without the Origin's session file the stack had no WCS, so
  colour calibration was skipped. The first sub is now solved from the RA/DEC, focal
  length and pixel size in its header and its solution carried onto the stack. Tested
  on a Seestar S50 (M101) and an S50 Pro (M31) session.
- Desktop app: **Report a problem** now offers *Copy report* as well as opening a GitHub
  issue, so a report (version, system, the error and the end of the log, with your home
  folder hidden) can go into an email or a forum post without a GitHub account. A failed
  run turns the link to the accent colour and says what it does; a finished run has a
  *Result not right? Report it* link next to its result buttons.

### Changed
- README and website name the ZWO Seestar S50 and S50 Pro next to the Celestron Origin,
  and the *Other cameras* page has a Seestar section: where its frames are saved, which
  folder to choose, and what was tested.
- README opens with a before/after from one Origin session and three steps to get started.
- Bug report form: version placeholder, the Mac and Windows installer/portable builds, and
  the Mac log folder.

### Fixed
- **Galaxies no longer lose their outer disk when a session has no flats.** The
  automatic settings built a flat from the lights themselves whenever flats were missing
  (every Seestar session). The target leaks into such a flat unless it moves well across
  the sensor, and dividing by it removed most of a galaxy's faint light: about 95% of
  M31's disk on an S50 Pro, 64-90% of M101's outer arms on an S50. `--flat-from-lights`
  is now only used when you ask for it, as its help always said.
- **Frames copied from a Mac.** A Finder zip holds a `._Light_….fit` file (resource-fork
  metadata) beside every frame and a `__MACOSX` folder; each was taken as a light (or a
  session folder). They are now ignored.
- **No more 20 s stall when a catalogue server can't be reached.** Where a server
  (SIMBAD, often) dropped connections silently, each lookup waited for Windows' ~21 s
  TCP connect timeout. A server is now checked with a 5 s handshake first; one that
  doesn't answer is skipped for 5 minutes. Behind an HTTP proxy the check is skipped.
- **Dark discs around stars on galaxies.** Star reduction treated whatever light sat
  above the background ring inside a star's radius as the star's wing, so on a galaxy
  disk (Andromeda) each reduced star left a disc darker than the disk around it. It now
  removes only the star's own radial profile, cut off where the profile no longer
  stands out of the light at that radius.
- **Orion's core no longer renders as a jagged white cut-out.** The Trapezium region
  clips in every sub, and the stack holds a flat plateau ending in a cliff; its outline
  is now feathered in the preview over a width that follows its size. Star cores are
  untouched.
- **The Horsehead stands out against IC 434 again.** When a faint nebula fills most of
  the frame, the background step measured "sky" on the nebula itself and subtracted it,
  leaving the horse against black. For emission nebulae, `--auto` now also masks
  H-alpha by colour (red light in excess of the frame's own sky colour), so the glow
  stays and a neutral gradient, such as a bright star's glare, is still removed
  (`dbe_halpha_mask`, saved in the run's config).

## [2.17.0] - 2026-10-27

Comets stacked on the comet automatically, more of the frame kept, cleaner multi-night
edges, true colour through a nebula filter, and sharper drizzle.

### Added

- **Comets are stacked on the comet automatically.** When the target is a comet (the FITS
  OBJECT, the session name or the folder is a designation such as `C/2025 R2 (SWAN)`,
  `12P/Pons-Brooks` or `3I/ATLAS`), the automatic settings turn on `--comet-mode`: besides the
  usual star-aligned stack you get `<stem>_comet.fits`, aligned on the nucleus, and
  `<stem>_comet_blended.fits`, sharp comet on sharp stars. Before, a comet session came out as
  a star stack with the comet smeared along its track. `--no-comet-mode` turns it off.
  The comet is located with its JPL Horizons ephemeris (three requests per run; not with
  `--offline`): on 3I/ATLAS the motion search alone had locked onto a passing satellite.

### Changed

- **Multi-night combines lose their ragged edges.** Nights shot at different field rotations
  only partly overlap, and the combined image kept the reference night's whole frame: wedges
  and rims covered by one or two nights, at a different depth and colour (rainbow edges and
  corner wedges on a nine-night Whirlpool). The combined stack (and `--merge`) is now cut to the
  largest rectangle that at least half of the nights' total weight covers; on that Whirlpool,
  96% of the frame. The WCS moves with the crop.

- **`--stream` gets the same treatment as a normal stack.** Its output kept the whole sensor
  frame, with thin rims made of the one or two frames that drifted over them (a dark strip and
  a dashed bottom row on M66); it is now cut to the area at least half the frames cover. And
  the automatic settings never chose the learned deconvolver in stream mode (the camera was
  not identified there), so streamed stacks were processed with the older wavelet chain.

- **Nebula-filter sessions keep their colour.** Under the Origin's Nebula filter slot (an OIII,
  dual-band or other narrowband filter), the automatic settings no longer apply SCNR, which
  removes green -- where OIII lands -- or the gray-locus colour calibration, which assumes
  neutral stars and scaled up noise in the near-empty red channel. On an OIII Lagoon the nebula
  comes out brighter, with more of its faint structure, in its own teal-green.

- **"Large shifts detected" only when they are large for the frame** (over 10% of its shorter
  side). It used a fixed 20 px and appeared on nearly every session from 2026 firmware, whose
  drift and dithering move the field 40-150 px -- which registration handles.

- **The stack keeps more of the frame** (`--full-field`, now on by default). The edges that
  dithering, drift or field rotation leave uncovered by some frames used to be cropped off;
  they are now kept wherever at least half the frames cover them, combined from those frames,
  with a little more noise at the very edge (`<output>_coverage.fits` maps the frame count).
  On a drifting Fireworks Galaxy session: 2996x1986 -> 3017x2024 px, about 19 s more.
  `--no-full-field` restores the old crop. Skipped quietly with drizzle, comet mode, elastic
  registration and the uncertainty map.

### Fixed

- **`--comet-designation` used the wrong time.** The Origin stamps `DATE-OBS` in local time
  with the offset in `TIMEZONE`; the ephemeris was asked for that time as UTC, eight hours
  out (3I/ATLAS predicted 0.38 deg from where the telescope pointed). It also made one Horizons
  request per frame and then used the positions only for a trailing warning; the predicted
  track now steers the nucleus search.
- The AAVSO report closed its lightcurve file late, which could keep it locked on Windows.
- **`--config KEY=VALUE` now works**, as the 2.15 and 2.16 notes already said it did (for
  example `--config nn_deconv_blend=0.5` or `--config preview_black_sigma=1.0`). `--config`
  took only a file, so such a setting was read as the name of a missing file and silently
  ignored; with `--from-stack` it also kept the earlier run's saved settings from loading,
  so the re-run used defaults. `--config` can be repeated; a `KEY=VALUE` setting wins over
  the config file and over the automatic settings.

- **Sharper drizzled stacks** (`--drizzle-scale 2`). The automatic settings switched drizzle to
  the soft Magic Kernel to avoid ringing around bright stars; on two Origin sessions that made
  stars about 10% wider than the normal stack, with no less ringing than the default Lanczos-3
  kernel. Drizzle now keeps Lanczos-3: stars as narrow as the normal stack, with 9-22% less noise
  when viewed at the same scale. `--drizzle-kernel magic` still selects the soft kernel.

## [2.16.0] - 2026-10-26

Sharper stars in every image from an Origin, and cleaner learned star removal.

### Changed

- **Sharper stars in every image from an Origin.** The learned deconvolver (`--deconvolve nn`)
  was retrained against Pan-STARRS survey images of the same sky, which are far sharper and
  deeper than any Origin stack. The automatic settings now use it for every target, mixed with
  the learned noise reduction:
  - galaxies: 35% deconvolver, stars about 15% narrower than before, with the same or better
    faint detail and star colour;
  - nebulae, clusters and star fields, which used the learned noise reduction alone until now:
    75% deconvolver, stars 10-35% narrower and 10-20% more faint detail.

  `--deconvolve nn` on its own uses 75%, and `--config nn_deconv_blend=...` sets the mix. The
  step takes about twice as long as the noise reduction alone. With the default per-channel
  stretch the sharper star cores render whiter; `--stretch-color preserve` keeps their colour.

- **Three more steps run in the native (Rust) module** when it is installed, as in the
  released app: the background's fill under masked regions, the satellite-trail detector's
  Hough transform and the moving-object velocity vote. Results are the same as before.

### Fixed

- **Learned star removal (`--remove-stars-method nn`, experimental): no more coloured discs
  and rims where stars were.** Bright stars on the Pleiades left blue rings with red-yellow
  centres, and stars near Orion's nebula left red and green discs up to 80 px across. The
  removal now follows each star's own colour from core to halo and fills with plain sky only.

## [2.15.0] - 2026-10-24

Sharper multi-night combines, truer star colours in the JPEG, galaxies that keep their faint
outskirts, and lossless PNG copies of the final image.

### Added

- **Lossless copies of the final image: `--export png` and `png16`** (also "Also save" in the
  app, remembered between launches). `png` is the JPEG's own image without compression (8-bit,
  about 1.8x the JPEG's size); `png16` is the same render in 16 bits per channel, for further
  editing in another program without banding (about 6x). Both are made from the same render as
  the JPEG and are rewritten when you pick another stretch after the run.

- **Multi-night combines keep a sharp night's detail** (`--merge` and the multi-session
  combine, on by default; `--no-merge-proper` restores the plain weighted mean). Each night
  is weighted per spatial frequency by its own measured star profile (proper coaddition, as already done for the
  frames within a night) instead of by one noise weight, so a long night of poor seeing no
  longer dilutes a short sharp one. Same noise and star flux as the plain weighted mean. On a
  real two-night Pleiades merge (2.8 and 6.2 px nights) stars came out 22% narrower (2.99 to
  2.36 px, 400 stars) with no rings; over 24 two-night targets a median 2.6% narrower, 15% at
  the 10th percentile, and unchanged where the nights' seeing matched. With
  `--merge-consistency` the consistency combine is used instead.

### Changed

- **Galaxies keep their faint outskirts in the preview.** The galaxy preset put the preview's
  black point one noise sigma above the sky; after the learned deconvolver has removed most of
  the sky noise, that line sits just above the sky and took the faint outer disk and arms with
  it: 51-57% of the faint galaxy pixels came out pure black on Sunflower and Sculptor, 27-29% on
  Whirlpool and M101. The black point is now the sky median (12-23% black, half the sky still
  black). `--config preview_black_sigma=1.0` restores the old, blacker sky.

### Fixed

- **Star colours in the JPEG.** Preview JPEGs stored colour at half resolution (the JPEG
  encoder's default 4:2:0), so a small star's colour was averaged with the black sky around it:
  on the Sunflower, Omega and Pleiades previews stars kept 61-78% of their colour saturation and
  their colour error was 3x what full-resolution colour gives. All preview, viewer and
  annotated JPEGs now keep colour at full resolution (stars keep 96-99%), for files 15-32%
  larger. The 8-bit conversion also rounds instead of truncating, which made every pixel up to
  one step darker.

- **One dark-scaling note per run.** When the lights' exposures differ from the dark's, the log
  now says so once, listing each exposure with its scale factor and frame count. Each Phase 1
  worker used to print it for every exposure it met: 18 identical lines on a session of 20, 25
  and 30 s lights with a 10 s dark.

## [2.14.0] - 2026-10-23

Learned noise reduction by default for nebulae and star fields, a stretch that finds the
target itself, cleaner multi-night combines, AAVSO light-curve reports, and a way to support
the project.

### Changed

- **Learned noise reduction is now the automatic choice for nebulae and star fields** on
  Celestron Origin data (`--auto`, the default): `--denoiser nn`, with colour-noise reduction
  run before it. On five held-out targets this kept star widths within 0.3% and colour
  accuracy equal to the wavelet denoiser's, at 3.5-27x lower sky noise and 3-40x the
  faint-structure contrast. Galaxies keep the learned deconvolver; `--denoiser wavelet`
  restores the previous behaviour. Without the colour-noise step first, the network had
  widened stars 1-2% on nebula fields.

### Added

- **Support OriginStack**: a link to the project's Ko-fi page in the desktop app's header and
  beside the finished run's buttons, on the website and on GitHub (the Sponsor button). It
  opens in your browser; the app sends nothing.
- **`--stretch object`** (also in the app's re-stretch menu): takes the stretch from the target
  itself rather than the whole frame. It finds the object around where the telescope pointed;
  when that object is fainter than the field's white point, the white point comes down to just
  above its core and the curve's contrast moves up to its typical level. A brighter rendering
  of a small or faint galaxy at the cost of a grainier sky (Sculptor, Black Eye); exactly the
  plain `ghs` stretch on nebulae, clusters and anything that fills the frame.
- **`--merge-consistency`** (with `--merge` or a multi-session combine, opt-in): leaves a night
  out wherever it shows a significant feature the other nights show nothing of, such as a
  satellite glint, an unrejected hot-pixel cluster or a transient; structure every night
  shows keeps the plain weighted mean. On held-out two-night pairs it removed one-night
  100-sigma artefacts in every case, kept faint sources both nights show in full, cut sky
  error by 20% on average and never made the image itself worse; on real merges star widths
  and colour calibration were unchanged.
- **AAVSO reports: `--aavso-report`** (with `--photometry-timeseries`) writes the target's light
  curve in the AAVSO Extended Format for WebObs upload, calibrated on AAVSO's own comparison
  stars (VSP chart) with a check star and optional time bins; `tools/aavso_report.py` makes
  one from an earlier run. On an Orion Nebula session, comparison stars of V 10-13.6 measured
  against the others came out at TG - V +0.004 +- 0.035 mag.
- **`tools/bench_vs_siril.py --external STACK.fits`** scores another stacker's linear colour
  stack (Astro Pixel Processor, DeepSkyStacker, PixInsight, ...) against OriginStack with the
  same shared-star width and matched-noise measurements as the Siril comparison;
  `--external-seconds` records the time you measured, `--reuse-originstack` scores several
  stacks against one OriginStack run.

## [2.13.0] - 2026-10-22

Mosaics from the Origin's Mosaic Mode, learned star removal, a reworked comet mode, a faster
first phase, a redesigned app, and fixes to multi-night combines and to how bright cores,
planetary nebulae, Milky Way fields and galaxies on bright-sky nights are rendered.

### Added

- **Report a problem** (desktop app header): opens a new GitHub issue in the browser with the
  version, system, native-module status, the last run's error and the end of the log filled in
  (home folder shown as `~`, repeated progress lines collapsed). Nothing is sent by the app; the
  user reviews and submits the issue on GitHub.
- **Learned star removal (experimental): `--remove-stars-method nn`.** A Noisier2Noise
  network trained on the Origin's own stacks removes stars from the linear stack; saturated
  stars have their halo and diffraction spikes subtracted and their cores filled, and are
  left in place when they sit in bright nebulosity. Also behind `--starless-process`.
- **Redesigned desktop app and website**: pick what you imaged from picture cards, Full
  quality or Quick look, a summary of the run before it starts, and a gallery with one image
  per kind of target, all translated.
- **Mosaics (`--mosaic`, detected automatically).** A folder of tile sessions from the Origin's
  Mosaic Mode is recognised and stitched into one image: from the Origin's own mosaic
  description (tile row and column, matched to each session by its stack UUID) when present,
  otherwise from the sessions' pointings. Panels are reprojected without the `reproject`
  package (the packaged app now stitches instead of silently combining), brightness and
  gradient are matched across all overlaps at once, and post-processing runs once on the
  result. Missing tiles and sessions that are not part of the mosaic are reported. Not yet
  tested on a real Mosaic Mode capture.
- **Dither detection.** The registration log reports whether a session was dithered and by
  how much, and the stack's header records it (`DITHSTEP`). The `--drizzle-scale 2.0` tip now
  appears only when stars are undersampled.
- **Portable Windows exe**: `OriginStack-<version>-windows-x64-portable.exe`, one file that
  runs from any folder without installing. It unpacks itself on every start, so it opens a few
  seconds slower than the installed app or the zip.
- **Other Origin-platform cameras are recognised** (Origin678C, QHY183C, ASI183MC, ASI294MC
  besides the Origin178) and named in the log; a camera without a measured profile is
  recorded as such instead of being ignored.
- A note when the dark was taken at another ISO than the lights (it is scaled by exposure
  time only; scaling by the ISO gain ratio was measured and is not a reliable improvement).
- Documentation: what stacking several nights gains, with measurements.

### Changed

- **Comet mode finds the comet by its motion** against the stars (early and late frames
  differenced in star-aligned coordinates) instead of the brightest blob, which was a bright
  star on a real SWAN session; each comet frame keeps its own field-rotation correction (star
  trails used to arc round the nucleus); and the comet + stars image subtracts the comet's
  modelled smear from the star stack instead of pasting a window over it (a fast comet came
  out with two heads). `--comet-blend-sigma` is accepted and ignored.
- **Planetary nebulae**: the masked preview stretch, no SCNR (it removed the [O III] teal) and
  no deconvolution (it mottled the shell) by default.
- **Milky Way fields** (wide field): the preview black point sits below the frame median, so
  the star cloud's glow and its dark nebulae stay visible.
- **Faster first phase**: the residual check maps each frame's own stars instead of warping
  and re-detecting, temporary frames are compressed only when the disk needs it, and the
  post-gate quality diagnostics run in parallel.

- **Faster processing of the frames (Phase 1): about 35-40%.** On a 158-frame session on an
  8-core laptop, Phase 1 went from ~45 s to ~28 s and the whole run from 2m26 to 2m06, with
  an identical stack. The compressed frame store no longer decodes every frame for a preview
  thumbnail that is not shown, writes frames to disk without extra copies, and Phase 1 now
  runs single-threaded workers on three quarters of the physical cores (it is limited by
  memory speed, not cores; it also holds fewer frames in memory). `-j N` is unchanged.
- **Smoother background extraction in frame-filling nebulae.** Where large areas have no sky
  samples, the background model now blends into wider fits instead of forming flat polygons
  with edges printed into the sky. Background extraction is also faster (10.8 s to 4.2 s on
  one stack). Expect slightly different backgrounds where samples are sparse.
- Learned deconvolution is chosen automatically only for the camera it was trained on
  (Origin178); other cameras keep the wavelet denoiser under `--auto`.
- Installing from source now needs NumPy 2.4.6 or later. `astro_native` 0.60.0.

### Fixed

- **Multi-night combines**: one off-centre night no longer turns a folder into a two-panel
  "mosaic"; a night that cannot be registered is left out with a warning instead of aborting
  the whole combine; a smaller night's zero padding is no longer detected as stars (a good
  48-minute night was refused for it); and the combined stack keeps the reference night's
  WCS, so photometry and annotation work on it.
- **Bright extended cores in the preview** (Orion's core, the Ring Nebula, globular cluster
  cores) are rolled off instead of clipped to flat white in the default per-channel stretch.
- **Galaxies on bright-sky nights**: corners brightened by a flat that over-corrects the
  vignetting are treated as background even when the galaxy is too faint to detect; they came
  out pink.

- **Other programs' stacks found among a session's lights are skipped.** A stacked file with
  `NCOMBINE` or `STACKCNT` above 1 was taken as a light and stopped the run.
- **Calibration frames are recognised from more capture programs.** An `IMAGETYP` header of
  `Dark Frame`, `Flat Field`, `Bias Frame`, `Offset` or `Zero` was not understood, so such
  frames were stacked as lights unless their file name said what they were. Dark flats were
  taken as darks for the lights; they are now left out with a note (the flats are
  bias-corrected instead). (This entry was missing from 2.12.1's notes; the fix shipped now.)
- **Bright blue previews between nights.** In a multi-night run each night's stack is
  previewed before the combine, linear and unprocessed; a light-polluted sky that sits
  higher in one channel tinted the whole preview, bright blue at the end of every night.
  Each channel's sky level is now evened out for that preview (display only; the stacks
  and the final image are unchanged).
- **Dark holes and bars next to bright stars.** The sky-residual pass took a saturated
  star's halo for sky: on Mizar a dark bar ran from Mizar to Alcor. Mesh cells that stand
  far above their neighbours are now treated as sources, and gaps are bridged smoothly
  instead of copying one cell across them.
- **Coloured blobs around nebulae.** Where background extraction protects faint nebulosity,
  the sky under it was left with the vignetting dome still in: a maroon blob over the
  Pleiades (Maia Nebula), a hard-edged red patch around the Crab Nebula. The protected area
  now gets the same vignetting-shaped model as a galaxy's, when the samples around it show one.
- **A bright column through faint-galaxy images.** On a faint galaxy (Antennae) the galaxy
  protection grew into the sky gradient and covered most of the frame; background
  extraction then left a bright column. It now measures the galaxy itself.
- **Targets the app did not recognise.** Origin's names such as Duck Nebula, Cone Nebula,
  Pacman Nebula, Medusa Nebula, Fornax A, Markarian's Chain and "Messier 101" were not
  recognised, so the target-specific settings were not used; Thor's Helmet (Duck Nebula)
  was flattened into the sky. Catalogue answers for galaxies in pairs or groups and for
  planetary nebulae are now understood too.
- **`--from-stack` on a multi-night or mosaic result** now uses the settings the run chose:
  the combined stack gets its own `_config.toml`.
- **The Ring Nebula keeps its ring** through the dual-band filter and on short stacks. When
  most of a small bright object sits above the preview's white point, its whole range was
  squeezed into the top of the display and a strong colour clipped it to one level. The
  highlight curve now gives such an object more of the display, on the object only (the rest
  of the image is unchanged): the ring and its darker centre show in both filters. The
  highlight roll-off also missed a short stack by two pixels; its threshold is a little lower.
- **Galaxy protection on a bright star.** Background extraction's galaxy protection could
  centre on a saturated star instead of the galaxy (Black Eye, Fornax A). Candidates are now
  compared with the stars removed.
- **Comet mode on a comet it cannot find.** When the comet was too faint to find by its
  motion (C/2024 J3), comet mode aligned on the brightest object instead, a star, and wrote a
  "comet" stack built around it. It now says no comet was found, writes no comet stack (the
  star-aligned stack also holds a slow comet), and points to `--comet-xy`.

## [2.12.1] - 2026-10-16

### Fixed

- **Large sessions no longer appear hung after proper coadd completes.** Frame-store cleanup
  now finishes before post-processing begins and reports its progress, instead of competing
  with Phase 4 on a background thread without visible output.

- **Configs saved by versions before 2.1 load again.** They wrote Windows paths without
  escaping their backslashes, which is not valid TOML, so `--config` and `--from-stack`
  ignored the whole file after a one-line warning and ran with defaults (35 of 89 real saved
  configs). Such paths are now read as they were meant, and a config that still cannot be
  read says plainly that none of its settings were applied.

## [2.12.0] - 2026-10-16

Learned noise reduction and deconvolution trained on real Origin sessions, sharper galaxies
by default, separate stacks per filter, and a much larger website.

### Added

- **Learned noise reduction (`--denoiser nn`).** A small neural network trained on real
  Origin sessions (pairs of stacks of the same sky with independent noise), run on your own
  computer with no extra software. On five targets it was never trained on, it left a tenth of
  the wavelet denoiser's error with star widths unchanged, and faint sources keep 86-99% of
  their light.
- **Learned deconvolution (`--deconvolve nn`).** The same network trained to turn a stack of a
  session's softer frames into the stack of its sharpest 30%: stars come out 8-18% narrower
  and the noise is removed too, so it replaces the denoiser and chroma noise reduction. On the
  held-out targets it gave the narrowest stars of every option, with no dark rings round stars
  and no invented faint sources (checked against independent stacks). It learned the Origin's
  own seeing, so on other instruments it sharpens much less. Both networks ship with the
  program (about 1 MB each) and run in plain NumPy with a new native kernel; neither sends
  anything anywhere.
- **Website** ([originstack.site](https://originstack.site/)): "How it works" pages on every
  stage of the pipeline, a background page for newcomers (noise, the Bayer pattern, the PSF,
  deconvolution, stretching), a stretch gallery comparing all ten stretches on one stack, a
  desktop app guide, a page for other cameras, an image gallery, a "What's new" page, a
  command-line reference generated from the program itself, a documentation hub, and a clear
  statement of what OriginStack does and does not use: no generative AI, no cloud service.
- For developers: the training and evaluation tools behind the networks
  (`tools/gen_n2n_pairs.py`, `tools/train_nn_denoise.py`, `tools/eval_nn_denoise.py`,
  `tools/eval_nn_deconv.py`, `tools/eval_nn_faint.py`) and `tools/build_cli_reference.py`.
  `astro_native` 0.57.0 adds the `nn_conv3x3` kernel.

### Changed

- **Galaxies from an Origin get learned deconvolution automatically.** When the target is
  mostly galaxy, the camera is an Origin and you have not chosen `--denoiser` or
  `--deconvolve` yourself, `--auto` now uses `--deconvolve nn` instead of the wavelet
  denoiser: on the two held-out galaxies, stars 14-16% narrower than before and a far cleaner
  sky, for about 12 s more. `--deconvolve off` keeps the previous result. Nebulae and star
  fields are unchanged for now. **Expect different output for galaxies.**
- The release packages are about 2 MB larger (the two network files).

### Fixed

- **Nights shot through different filters are no longer averaged together.** A folder of
  sessions taken partly with the Origin's Clear setting and partly with its Nebula filter was
  combined into one stack; the two respond to different light (a Nebula-filtered sky is about
  ten times darker, with almost no red continuum), so the result showed each session's outline
  and lost the nebula. Each filter is now combined separately (`<output>_clear.fits`,
  `<output>_nebula.fits`), as a single folder mixing filters already was.
- **Re-finishing an older galaxy stack keeps the galaxy.** Configs saved before 2.11.9 did not
  record the sky-residual skip that `--auto` uses for galaxies and nebulae, so `--from-stack`
  ran that step and could fit a faint galaxy away as sky. Such configs now get the skip back.
- **No dark moat around bright stars after star reduction.** Star reduction measured the local
  background where a bright star's halo still fell, so it cut the light just inside down too
  far and left a dark ring: 1-5 sky sigma on a normal stack, far more on a denoised one. It now
  takes the background at the edge of the reduced area: on the same stars, at most about
  4 sky sigma instead of up to 47.
- `--debug diagnostic` now works with `--from-stack`, and `--from-stack` creates the output
  folder if it does not exist.

## [2.11.9] - 2026-10-14

Background extraction works on every colour channel again, faster `--from-stack`
re-runs, and faster compressed Phase 1 storage on large sessions.

### Changed

- **Faster compressed Phase 1 frame storage.** When a large session's frames
  are stored compressed (`--compress-phase1`, or automatically when they do not
  fit in RAM), reading a frame back is about 2.5x faster and writing one about
  1.7x faster, with half the temporary memory per frame. The compressed store
  now also checks temp-folder space before Phase 1 starts instead of failing
  part-way through.

### Fixed

- **Background extraction (DBE) models every colour channel again.** Each
  channel's sky patches were compared against the luminance sky level, so on a
  colour-calibrated stack whose green and blue skies sit well above it (Sunflower:
  every G and B patch) those channels fell back to the coarser mesh extraction.
  Now each channel is sampled against its own sky: the background comes out
  flatter (sky spread 8.9/8.0/9.8 -> 7.7/6.5/8.8 ADU on Sunflower) and DBE takes
  4 s instead of 8.
- **`--from-stack` reuses the background steps when you write to a new file.**
  The Phase 4 cache was keyed on the output name, so every re-run with a new
  `-o` redid them (Sunflower: 27 s -> 10 s per re-run).
- **Saved configs keep `--skip-step`.** List settings were left out of
  `<output>_config.toml`, so `--from-stack` and `--config` re-runs ran the steps
  the original run had skipped (for galaxies, `--auto` skips the sky residual
  step) and gave a different result.
- **Every preview JPEG follows `--stretch-color` and `--preview-black-sigma`.** The
  previews written by `--live`, `--stream`, `--mosaic`, comet mode (comet and
  blended stacks), `--export-frames-dir` and `--annotate` always rendered
  `preserve` colour, and the mosaic, comet and per-frame previews also ignored
  `--preview-black-sigma`. The `--combine-sessions` preview written when
  post-processing the combined stack fails now uses the run's GHS settings too.

## [2.11.8] - 2026-10-13

Pick a different preview stretch after a run, three new stretches, and the
preview stretch is per-channel by default again.

### Added

- **Re-stretch the preview after a run (desktop app).** Once a run finishes, a
  bar above the preview offers every `--stretch` and `--stretch-color` choice;
  *Apply to JPEG* re-renders the preview and overwrites the run's `.jpg`. No
  re-processing: the FITS outputs are unchanged.
- **Noise-limited preview stretch** (`--stretch noisefloor`) sets the curve
  strength from the sky noise, so a short and a long integration each get a
  suitable curve instead of the preset's fixed one.
- **Perceptual preview stretch** (`--stretch oklab`) applies the curve to OKLab
  lightness: mid-tones look as with `ghs`, while saturated star cores render
  brighter and still coloured.
- **Local-contrast preview stretch** (`--stretch clahe`) adds contrast-limited
  adaptive histogram equalisation on extended signal (not sky, not stars) to bring
  out dust lanes and spiral arms. All three affect the preview JPEG only.

### Changed

- **`--stretch-color` defaults to `channel`**: the preview curve is applied to each
  colour channel separately. `--stretch-color preserve` keeps each pixel's colour
  ratios (stars keep their colour instead of whitening). Saved configs that name a
  value keep it.

### Fixed

- **`--stretch seti --stretch-color channel`** no longer fails.
- **The desktop app's live previews follow `--stretch-color`**; they always used
  `preserve` before.

## [2.11.7] - 2026-10-13

Preview stretches now offer more control over faint nebula detail, and automatic
local contrast is gentler for emission nebulae.

### Added

- **Masked preview stretch** (`--stretch masked`) softly boosts faint, above-sky
  detail while tapering the boost toward sky noise and bright highlights.
- **Multi-scale preview stretch** (`--stretch multiscale`) separately enhances
  diffuse emission and fine filament ridges.
- **SETI Astro preview stretch** (`--stretch seti`) maps the normalized image
  median to a target display median of 0.20. These stretch options affect the
  preview JPEG only; the FITS data is unchanged.

### Improved

- **Emission-nebula local contrast is more conservative by default** under
  `--auto`, reducing the risk of an overly aggressive Phase 4 rendering.

## [2.11.6] - 2026-10-12

### Fixed

- **The desktop app reliably shows a release update in its header.** The background
  release check now hands its result to Tkinter's main-thread poll instead of
  scheduling a Tk callback from the worker thread.
- **Already-debayered RGB FITS frames no longer fail in Phase 1.** FITS stores color
  planes in channel-first order, while the processing pipeline expects channel-last
  RGB; Phase 1 now converts the layout before writing the frame store.

## [2.11.5] - 2026-10-12

Large sessions can automatically use lossless compressed Phase 1 storage when RAM
is constrained, while nebula detail is better protected during background
extraction and denoising.

### Added

- **Adaptive Phase 1 frame compression.** Lossless compression is selected automatically when the estimated frame arrays and worker reserve exceed the safe RAM budget; explicit settings remain available to force compression on or off.

### Improved

- **Nebula detail is better preserved.** Background extraction, denoising, and local contrast better retain faint extended structure while reducing artifacts.
- **Expanded architecture and behavior documentation**, with updated translations and regression coverage.

## [2.11.4] - 2026-10-10

### Fixed

- **The preview JPG of a large bright nebula shows its faint outer parts.** The JPG stretch
  lifts faint signal only about three times, which suits a galaxy but left everything outside
  the bright centre of the Orion Nebula black, though the FITS holds it. When a bright nebula
  fills the frame, the stretch is now made strong enough to show its outer nebulosity.
  Galaxies and star fields are stretched as before.

## [2.11.3] - 2026-10-10

Bright nebula cores keep their structure in the preview JPG, and re-running a multi-session folder stacks its sessions again.

### Fixed

- **Bright nebula cores keep their structure in the preview JPG.** The preview's white point
  clips star cores, but it also clipped any large bright region above it: the core of the Orion
  Nebula came out as a flat white blob while the FITS showed its structure. When a large
  connected region sits above the white point, the brightest part of the range is now rolled
  off gradually instead of clipped. Star fields and galaxies are unaffected.
- **Local contrast could produce absurd pixel values** (up to 1e18 on a real Orion stack) in dark
  lanes beside bright nebulosity, where the luminance is near zero after background removal.
  The step now adds the change to each channel there instead of dividing by the luminance.
- **Re-running a multi-session folder stacked the previous result instead of the sessions.**
  The combined stack is written into the folder that holds the session subfolders, and it was
  not marked as OriginStack output, so the next run on that folder saw a FITS file at the top
  level, stacked that one file as a light and ignored every session. Earlier stacks are now
  recognised and skipped, and new combined stacks are marked as OriginStack output.
- **Background extraction no longer fails on an image less than one mesh cell high or wide**
  ("ky=0 failed for 6th keyword ky").

## [2.11.2] - 2026-10-09

The app closes cleanly, and a failed multi-session combine keeps its per-session stacks.

### Fixed

- **Closing the app always ends it.** Closing the window during a run let Python shut down
  around a stacking thread that was still inside native code, which could crash the app on exit
  (a "stopped working" message, or a process that did not go away). Closing now cancels the run,
  stops its worker processes, removes the run's temporary files when they are free, and exits.
- **A failed multi-session combine really keeps the per-session stacks** it says it keeps (and
  lists where they are), instead of the end-of-run cleanup deleting them.

## [2.11.1] - 2026-10-09

A choice of temp folder, temporary files cleaned up after every run, and an Output that can
be a folder.

### Added

- **Choose the temp folder** (Temp folder in the app, `--temp-dir` on the command line). A long
  session needs a lot of room for temporary files -- about 170 MB per light frame, ~145 GB for 850
  lights -- and they used to go to the system drive only. The app remembers the folder.

### Fixed

- **Temporary files are removed after every run**, including one that failed or was cancelled. The
  app keeps running between stacks, and the files of a failed run (tens of GB) stayed until it was
  closed -- or for good if it was closed by force. Files a crashed run left behind are removed when
  the next run starts.
- **Output can be a folder.** The Output picker chooses a folder; the stack is named after the
  session and never overwrites an earlier one. A full `.fits` path can still be typed in.
- **Open Folder works with a blank Output.** It opens the folder the run wrote to, with the stack
  selected. A blank Output saves beside the light-frames folder (in the folder that contains it);
  the field's help now says so.

## [2.11.0] - 2026-10-09

The app and website in Dutch, and large sessions (hundreds of lights) that show their
progress instead of appearing to hang.

### Added

- **Dutch (Nederlands).** The desktop app and the website (`originstack.site/nl/`) are now also in
  Dutch; the app picks it up from a Dutch system language, or choose it from the language menu. Like
  the other translations it is machine-drafted, and corrections are welcome.

### Fixed

- **Large sessions no longer look hung while stacking.** With ~850 lights the aligned frames (60 GB)
  no longer fit in memory, and the combine and proper-coadd steps then ran for minutes with no
  output while the computer paged; on a smaller machine that could take far longer and looked like
  a hang. Both steps now report progress and honour Cancel, and the combine reads the frames band
  by band from disk: 5.5 -> 2.3 min on an 849-frame session (64 GB RAM), identical result.
- **A run that cannot fit on the temp disk stops at once with a clear message** (how much space is
  needed and free, and what to do), instead of failing when the disk fills mid-run.

## [2.10.2] - 2026-10-09

OriginStack is now free software under the GNU GPL v3.

### Changed

- **OriginStack is now licensed under the GNU General Public License v3.0 or later** (was MIT).
  You can still use, study, share and modify it freely; anyone who distributes a modified version
  must publish its source under the same license. Releases up to and including 2.10.1 remain
  available under the MIT License.

## [2.10.1] - 2026-10-08

Multi-session combines without seams, rims or blue saturated stars.

### Fixed

- **Multi-session combines no longer show the sessions' edges.** Each session's sky was matched to
  the reference with one constant per channel, measured over an overlap that on a nebula is mostly
  nebula; its own sky gradient stayed. On a five-session Lagoon combine that left diagonal seams
  where a rotated session's footprint ended and a red rim along the frame edges (the red sky was
  ~1200 ADU off). The sky difference is now fitted as a smooth surface per channel.
- **Saturated stars in multi-session combines are white again.** Clipped star cores are neutral in
  each session, but the per-channel scaling that matches sessions to each other turned them blue
  or cyan, with a blue ring where the core was clipped in some sessions only. They are now made
  neutral after the combine.

## [2.10.0] - 2026-10-08

`--use-gpu` and `--transient-triage` that work in the shipped app, Gaia queries answered from a
local cache, and steadier colour calibration on dense star fields.

### Added

- **Gaia queries are cached locally.** Colour calibration, `--photometry` and
  `--photometry-timeseries` ask Gaia for the field's stars, 6-12 s each over the network. Results
  are now kept next to the star index and reused whenever they are exactly what Gaia would
  return: a `--from-stack` rerun or the next night of the same target answers in milliseconds,
  and also works offline. `ORIGINSTACK_NO_GAIA_CACHE=1` turns it off.

### Changed

- **`--transient-triage` works in every build, with a retrained model.** It used to need a native
  build with an optional feature that release builds leave out, so it never ran in the app; it now
  runs in plain numpy from the same model file. The model is retrained on real two-night pairs
  (sources injected with each night's own PSF) as well as synthetic ones: on a target left out of
  training it separates injected sources from real subtraction artefacts with ROC AUC 0.95-0.999,
  where the old synthetic-only model scored 0.59-0.77. `tools/gen_transient_triage_real.py` builds
  that training data from your own night pairs.
- **`--auto` rejects at 3.0 sigma / 3 iterations from 20 frames up** (was 2.8 / 4). With proper
  coadd on, the difference was within 0.1% on 6 of 7 sessions; when proper coadd is off or falls
  back, 2.8 / 4 was 4-7% noisier at the same star width.

### Fixed

- **`--use-gpu` was ~4x slower than CPU-only** (Sunflower: 344-368 s against 90-100 s on a 4 GB
  card). The session chromatic-aberration probe lost its samples on the GPU, so every frame was
  measured separately, and alignment used a GPU spline warp with only as many workers as VRAM
  allowed. Both now run as without the GPU: 92-93 s, and a bit-identical stack.
- **Colour calibration on dense, reddened fields.** The brightest-first Gaia query can return a
  thin magnitude slice (Crab: G 13.1-13.8, 32 usable stars), and the fit then extrapolated a noisy
  slope to the solar colour. When the usable stars span less than 1.5 mag it queries once more,
  deeper (Crab: 65 stars; a solar-colour star renders -0.11 instead of -0.19). Calibration is now
  skipped when star colours scatter by more than 0.2 mag about the fit (a crowded star cloud such
  as M24), rather than applied.

- **Colour calibration on rich star fields.** In a dense cluster like M37 the brightest Gaia stars
  are all saturated in 20 s subs, so the calibration found nothing usable and was skipped. It now
  queries Gaia again from just fainter than the saturated stars (M37: 75 good stars).
- **Photometry's noise model.** Its shot-noise coefficient came from a variance-vs-signal slope
  that flat-fielding breaks (it even came out negative on some sessions). It is now the camera's
  raw gain times how much Phase 1 scaled each channel. On the sessions tested this did not change
  the error bars measurably, because sky noise dominates.

## [2.9.0] - 2026-10-08

The app in seven more languages, a measured profile of the Origin's camera, and comet
sessions that blend, resume and reject washed-out subs.

### Added

- **The desktop app and website in seven more languages:** Deutsch, Español, Français, Italiano,
  Português (Brasil), 日本語 and 简体中文. The app follows the system language, with a language menu in
  the header and `ORIGINSTACK_LANG` to override; every label, card, setting description and tooltip
  is translated, while the log and the command line stay English. The website's home page, guide
  and privacy policy have translated versions at `originstack.site/<language>/` with a language
  switcher. The translations are machine-drafted; corrections are welcome.
- **A camera profile for the Origin's built-in camera.** OriginStack recognises the Origin camera
  from its FITS headers and uses its measured gain: 0.0165 e-/ADU at ISO 200 and 0.0064 at ISO 500,
  where the header's `EGAIN` is about 4.5x too high. Photometry error bars use it whenever the
  session's own frames can't provide one, after checking it against two of the session's lights.
  `tools/measure_camera_profile.py` re-measures it from your own sessions.
- **Colour calibration on sparse fields.** A field with only 6-14 good Gaia stars, which used to get
  no colour calibration, is now calibrated using the camera's measured colour response.
- **Overexposed subs are rejected.** A sub with more than 10% of its pixels at the sensor's maximum
  (bright twilight or a moonlit sky) is dropped and reported as "Overexposed". Clipped star cores in
  such subs came out magenta or green.

### Fixed

- **Comet mode's star/comet blend no longer fails on mismatched stack sizes.** The star- and
  comet-aligned stacks each have their own crop; both are now cut to the area they share.
- **Resuming a comet session from a checkpoint no longer crashes.**
- **Colour calibration on fields with few stars no longer rejects every star as saturated.** Fields
  like the Duck Nebula and NGC 2244 that skipped colour calibration now get it.

### Changed

- The desktop app's Comet card shows a real example image (C/2025 R2 SWAN).

## [2.8.0] - 2026-10-07

A leaner release: a native module a tenth the size, a pile of dead code gone, and a website at
[originstack.site](https://originstack.site/).

### Changed

- **Much smaller native module.** `astro_native` shrank from 26.6 MB to 2.7 MB (and from 129 Rust
  dependencies to about 30) by dropping the `tract` ONNX runtime from the default build; every
  kernel's output is bit-identical to 2.7.0.
- **`--transient-triage` now needs a native build with the `triage` feature.** The `tract` ONNX
  runtime behind it moved behind a Cargo feature that is off by default, so release builds and a
  plain `maturin build --release` no longer include it (smaller binary, faster first build). Build
  with `cd ext/astro_native && python -m maturin build --release --features triage` to use it;
  without it `--transient-triage` disables itself with a warning and `--transient-detect` runs as
  before.

### Fixed

- **Mosaic panels no longer hit a rare WCS failure.** Reading each panel's sky position could
  fail when astropy's header-fix warning raced with an import in another thread, and the panel
  was then treated as having no position; the warning is now silenced there as it already was
  for photometry.

### Removed

- Unused internal code, no change to results: Python `stacking.drizzle_combine` and
  `_lanczos_resample_frame`; `registration.compute_patch_quality_map`, `patch_scores_to_map`,
  `apply_shift`; `denoising.reduce_stars` (`shrink_stars` is the star-reduction step);
  `debayer.remove_hot_pixels_rgb`; `color_calibrate.synthetic_channel_flux`;
  `banding.banding_strength`; `sky_model.remove_physical_sky` (use
  `remove_physical_sky_with_reason`) and `moon_illuminated_fraction`; `ui_events.restretch`,
  `preview_jpeg` and the retained preview source; the desktop preview's `replace_pixels`; the
  `io_*.is_*_file` helpers; `frame_store` `release()`. Native: `online_sigma_clip_combine`,
  `white_balance_apply_inplace`, the older `patch_weighted_sigma_combine`, the float64
  `proper_coadd_accum`, and the `ORIGINSTACK_LANCZOS_EXACT` switch.
- `tools/benchmark.py` and `tools/reprocess_bg.py`.
- The `sample/` folder; the README's example images now come from `docs/img/`.
- Developer notes (measurement history, per-kernel details, Siril and Phase 4 investigations)
  moved out of `CLAUDE.md` into `dev-notes/`.

## [2.7.0] - 2026-10-07

### Fixed

- **Local contrast no longer adds grain to the sky, and now actually enhances small galaxies.**
  The step decided where to enhance from noisy per-pixel brightness, so it switched on wherever
  sky noise spiked; and on a galaxy covering a few percent of the frame its highlight cutoff sat
  below the galaxy, so the galaxy itself got nothing. Measured on real stacks (display, against
  local contrast off): sky noise 1.77x / 1.79x / 1.18x -> 1.06x / 1.02x / 0.72x (Sunflower /
  Whirlpool / Crab), galaxy structure 0.96x / 0.97x -> 1.30x / 1.29x. **Expect cleaner skies
  and crisper arms on galaxies.**
- **Multi-night folders pool when they should.** Deciding whether to stack nights together or
  separately used a textbook prediction of field rotation that, on every Origin session tested,
  predicted far more rotation than the frames show (27 degrees predicted, ~1 measured, for two
  Whirlpool nights). It now uses the orientation the Origin plate-solved for each frame
  (`CROTA2`) when every session has it. **Some multi-night folders that were stacked
  separately will now be pooled into one deeper stack.**
- **Live stacking follows field rotation.** It registered by translation only, so over a long
  session stars toward the edges turned into arcs; it now matches stars for rotation as well.

### Added

- **`--full-field [FRAC]`** keeps the edges the normal stack crops away: the output grows to the
  largest rectangle covered by at least FRAC (default 0.5) of the frames, each added pixel
  combined from the frames that cover it, with a `<output>_coverage.fits` map of how many frames
  each pixel used. +5-10% of the frame on the sessions tested; edge stars are ~5% softer than the
  centre. Opt-in.
- **macOS app** (Apple Silicon and Intel), unsigned: on first launch, right-click the app and
  choose Open.

## [2.6.0] - 2026-10-06

### Fixed

- **Faint targets no longer render as a field of white speckles.** The preview's white point was
  the 99.5th brightness percentile, which on a small galaxy in an empty field sits only 5-7 sky
  sigmas above the sky (measured on Black Eye and Sunflower), so sky noise was stretched across the
  whole display range and the galaxy core clipped to a flat blob. The white point is now at least
  50 sky sigmas above the sky, and the stretch's focus point follows it down (at most 3x), so
  galaxy disks, rings and arms show on a clean sky. Frames where the percentile was already higher
  (frame-filling nebulae) are unchanged. **Expect darker, cleaner previews of small targets.**
- **Bright stars are no longer blue discs.** Gaia colour calibration scaled each channel of
  saturated star cores, which are clipped equally in R/G/B, so every bright star turned the colour
  of the gain ratio (blue, with the gains these sessions get). Cores near a clipped plateau now stay
  neutral, in the post-processed image and in the saved linear FITS.
- Desktop app: Deconvolution was missing from the main form (it was listed under the wrong
  option name), and of the two "Cosmic ray rejection" checkboxes the visible one did nothing.
- Desktop app: a blank Output file saved the stack in the folder the app was started from (the
  install folder, for the packaged app); it now goes next to the light-frames folder, never
  overwriting an earlier stack.
- The packaged app now includes the `--transient-triage` model; without it the feature switched
  itself off.

### Added

- **Desktop app: "What did you image?" and "How should it run?"** Picture cards for Auto-detect,
  Galaxy, Nebula, Star cluster, Star field and Comet (choosing a folder marks the card its session
  file or header suggests), and Full quality or Quick look. Before a run the preview shows an
  example result for the target and a **This run** panel says what Start will do.
- **Desktop app: easier settings.** A one-line description under every setting, a marker and a
  reset link on anything changed from its default, a count of changed hidden settings, and a search
  box across all of them. The settings scroll in their own pane, so Start and the log stay visible.
- **`--target-type`** (galaxy, emission_nebula, reflection_nebula, planetary_nebula,
  globular_cluster, star_field, wide_field): tell `--auto` what you imaged instead of letting it
  infer the type; it still tunes from the frames.

- **`tools/bench_vs_origin.py`**: compares a stack with the Celestron Origin's own
  `FinalStackedMaster.tiff` (star width on the same stars, noise at star scale, side-by-side PNG);
  `--siril-stack` adds a Siril stack of the same lights.

### Removed

- **originvision scoring** (`--originvision`, `--originvision-score-all`, `--originvision-model`,
  `--originvision-workers`): the bundled defect/quality/category classifier, its 11 MB model and
  its native inference kernel. The flags are still accepted and ignored with a one-line notice,
  so old command lines and saved configs keep working.

## [2.5.0] - 2026-10-05

### Changed

- **Colour-preserving stretch, on by default** (`--stretch-color channel` restores the old
  per-channel curve): hue error on bright pixels drops from 3-7.5 degrees to ~0.05 degrees, and
  star colours track the linear stack more closely on all six benchmark stacks.
  **Expect different output.**
- **Star reduction now narrows stars** instead of blurring them: stars come out at 0.84-0.87x their
  linear width, where the old halo blur widened them 6-18%.
- **Gaia colour calibration runs by default** on the linear stack before post-processing
  (`--no-color-calibrate` to turn off): a G2V star renders within +-0.03 mag of white on 4 of 5
  test stacks (the Crab is still off). **Expect different colour balance.**
- **Anisotropic diffusion's threshold is 1.0x the measured sky sigma** instead of a fixed 30 ADU,
  which ranged from 0.3 to 3 sigma depending on the session.
- **originvision scoring is now opt-in** (`--originvision`); it was on by default. Old command
  lines with `--no-originvision` and saved configs with `originvision = true` keep working.

### Fixed

- **Galaxies covering a large part of the frame no longer come out as a saturated red slab with
  dark holes beside it.** With `--galaxy-mode`'s exclusion over a centre-peaked, colour-dependent
  vignetting, background extraction could only extend the rim's trend inward. When the exclusion
  covers 10% or more of the frame, the background under it is now a vignetting-shaped radial fit
  (a real M33 stack: large-scale chroma mottle 26.4 -> 4.9).
- The old `--color-calibrate` wrote the post-processed image into the linear (`RAWSTACK`) FITS.
- `--from-stack`'s early-step cache ignored changes to the stack's pixels.
- An astropy warning race could report "no usable WCS" on a stack that had one.

## [2.4.0] - 2026-10-02

### Added

- **Proper image coaddition, on by default** (`--no-proper-coadd` to turn off): after the normal
  stack, the same aligned frames are recombined weighting each spatial frequency by that frame's own
  measured PSF, transparency and noise (Zackay & Ofek 2017). Sharper stars at no noise cost on the
  three benchmark sessions (shared-star width 0.97-0.99x the plain stack). **Expect different output.**
- **Photometry error bars from a measured noise model**: gain measured from the session's own frames
  (the Origin's header `EGAIN` is ~5x off), plus the correlated noise debayering and registration
  add to an aperture sum. Light-curve reduced chi-squared on constant stars 3.97 -> 1.49.
- **Built-in plate solver** (`--plate-solver local`, and the new default `auto`): matches the stack
  against a local Gaia DR3 star index near the session/header position hint — no API key, about a
  second per solve, and offline once the index covers the field. Tiles are fetched on first use
  and cached; `tools/build_star_index.py` pre-fills a region or the whole sky.
- **`--from-stack STACK.fits`**: re-run post-processing (Phase 4) alone on an earlier run's linear
  stack, with that run's saved `_config.toml`; command-line flags override it.
- **`--spike-reject`**: removes 1–2 pixel cosmic-ray/hot-pixel spikes on the raw mosaic before
  debayering, with noise measured from each frame (native kernel, ~0.17 s/frame single-threaded).
- **`--gpu-phase1 {auto,on,off}`**: where Phase 1 runs under `--use-gpu`.
- **`--debayer-method rcd`**: Ratio Corrected Demosaicing (Siril's default) -- now the default; see
  Changed.

### Changed

- **Faster than Siril on all three benchmark sessions, with the same stacks.** Back to back on one
  machine: Omega 68 vs 86 s, Sunflower 84 vs 106 s, Sculptor (532 frames) 169 vs 195 s (Sculptor took
  240 s before this release). The second round of this work changed no output: every native kernel
  is bit-identical to the code it replaced, checked on whole stacks. Highlights: calibration, Bayer
  hot pixels, debayer, white balance and quality metrics each do fewer full-frame passes; scratch
  temp files are no longer force-flushed (~29 s of a 58 s alignment); the proper-coadd and
  sigma-clip combines and the registration residual check's warp are native and cache-friendly.
- **Half the memory on big sessions**: Phase 1 runs one process per physical core, with the native
  kernels using the remaining logical cores, instead of one single-threaded process per logical
  core (Sculptor peak 16.8 -> 9.2 GB). `-j N` keeps N single-threaded workers.
- **`--auto`'s consensus reference frame is the best one in the middle 20% of the session by time**,
  instead of the frame nearest the median pyramid shift (meaningless under field rotation), which
  could leave the reference at the end of the session and shrink the output crop (18% on one
  session). **Expect a different crop on some sessions.**
- **Gaia/VizieR cone searches are ordered brightest-first**: without `ORDER BY`, `TOP n` returned an
  arbitrary subset, so the same stack matched 72-78 stars on different runs; now 342 every time.
- **Registration is reproducible run to run**: the affine RANSAC is seeded.
- **The default debayer is now RCD** (`--debayer-method rcd`, Siril's default) instead of Malvar.
  On two real sessions the stacked R/G/B noise dropped 7-15% for 1.6-2.6% wider stars, and the
  stack's noise is now at or below Siril's on G/B. Phase 1 is slower (about 1.9 s per frame in the
  debayer step vs 0.5; a 133-frame run took 1m43s instead of 1m35s). `--debayer-method malvar`
  restores the previous behaviour. **Expect different output.**
- **`--from-stack` re-runs are faster**: background extraction and the sky steps are cached
  next to the input stack and reused while their settings are unchanged.
- **Faster post-processing**: two background-surface blurs run on a downsampled grid.
- **Less temp disk use**: the aligned frames are kept in RAM when they fit, leaving 20% of memory
  free (`--frame-store`, default `auto`; ~10.6 GB less temp disk on a 158-frame session), and
  Phase 1's frames move to RAM too if the temp disk would otherwise be left nearly full.
  `--frame-store ram` writes no temp files at all; `disk` restores the old behaviour.
- **Faster runs overall**: the RCD kernel works in cache-sized tiles (2x faster under Phase 1's
  parallel load), originvision's image preprocessing only computes the pixels it uses (6x faster
  per scored frame, identical scores), and frame validation samples its statistics. A real
  158-frame session went from 2m03s to 1m35s.
- **`--plate-solve` defaults to the built-in solver**, falling back to astrometry.net only when it
  fails and an API key is set; `--offline` no longer turns plate solving off.
- **`--use-gpu` runs Phase 1 on the CPU process pool** unless the card fits one GPU worker per CPU
  core (`--gpu-phase1 on` to force the old path). On a 4 GB card the VRAM-limited GPU path measured
  54 s against ~37 s CPU-only on the same session; the GPU is still used for later phases.
- **Checkpoints are tied to their settings and input files.** Changing a Phase 1 setting or an
  input file starts fresh; changing only a registration/stacking setting reuses Phase 1. Before,
  a checkpoint was reused whenever the file names matched, even after `--stack-method` changed.
  Verified checkpoints no longer expire after 72 hours.

- **`--auto` no longer applies one preset's settings to every target.** A setting only some target
  presets define was blended over those presets alone, so e.g. the galaxy-only coarse chroma pass,
  the nebula anisotropic diffusion and `pre_gradient_removal` ran on star fields and clusters too.
  Presets that don't list a setting now vote for its default. **Expect different `--auto` output**
  on most targets, and re-save any `_config.toml` you rely on.

### Fixed

- **Star peaks are no longer flattened in every frame.** The luminance-based RGB hot-pixel pass
  flagged the centre of every undersampled star (82% of the pixels it replaced on a real frame were
  within 3 px of a star). It is now skipped once hot pixels were fixed on the mosaic, where a
  star-support rule protects stars. This was most of an apparent red/blue noise gap against Siril.
  **Expect sharper, brighter star cores.**
- **Large coloured blobs in the background of galaxy images.** `--galaxy-mode`'s target finder
  picked the biggest region above the sky, which on fields with a residual gradient was the
  gradient (69% of the frame on one session, 74% on another) instead of the galaxy; background
  extraction then left that gradient in and the stretch turned it into blotches. It now starts from
  the galaxy's bright core. With a galaxy exclusion in place, the "faint diffuse emission" rule no
  longer protects sky gradient either. **Expect different `--auto` output on galaxy targets.**
- **The output WCS from a Celestron Origin session is now correct.** The `info.json` solve was
  written mirrored and at the raw frame's centre onto a registered, cropped stack (~60 px off;
  photometry, annotation and time-series photometry read it). It is now mapped through the
  registration and the crop and refined against Gaia (0.24 px median on a real stack).
- **`--cosmic-ray-rejection` (L.A.Cosmic) now removes cosmic rays instead of smoothing the frame.**
  Its fixed noise model underestimated real noise ~7x and median-replaced ~22% of all pixels; it
  now measures the noise per frame and replaces only the hits (~550 px per frame). `--auto` no
  longer keeps it on for subs of 25 s or longer, and where it does want per-frame cosmic-ray removal
  (fewer than 20 frames, mean stacking, drizzle) it uses the much cheaper `--spike-reject`.
- Darks whose exposure differs from the lights are now scaled on the default parallel path (pool
  workers never received `dark_exptime` and subtracted the dark unscaled, silently).
- Hierarchical runs: sessions with darks no longer lose their `info.json` metadata (Bayer pattern,
  WCS, GPS, target name) to a variable-shadowing bug.
- `--photometry` and `--color-calibrate` work again: the stacked cube's 3-axis WCS made Gaia
  projection fail silently, and the colour-calibration scale was always exactly 1.
- With `--auto` on 15+ frames, `--stack-method median`/`linear_fit`/`ivw`/`wavelet` are honoured
  instead of silently becoming an unrejected patch-weighted mean.
- Seeded affine star matching failed for any shift over ~5 px (sign error), leaving frames on
  translation-only registration whenever the blind matcher also failed.
- Resuming from a phase-1 or phase-2 checkpoint now runs target inference and the `--auto` advisor.
- Blind PSF estimation (used by `--deconvolve` under `--auto`) no longer flattens the PSF; the
  broken "blind RL refinement" was removed.
- `--transient-detect`: S_corr has unit variance when the two epochs' flux scales differ (the ZOGY
  kernel flux powers were swapped), so thresholds mean what they say.
- Origin `DATE-OBS` is local time: the `TIMEZONE` keyword is now applied (and kept in the stacked
  header), fixing the `--fix-atmospheric-dispersion` zenith angle and light-curve MJD/airmass.
  A below-horizon zenith angle now declines instead of correcting the wrong way.
- `--stream`: a pixel seeded by a single frame no longer freezes on that frame's value.
- `--use-gpu`: the next target in the same process no longer reuses the previous target's GPU-side
  calibration masters.

## [2.3.0] - 2026-09-23

### Added

- **`--transient-triage`**: scores each `--transient-detect` candidate with a small CNN (new/ref/diff
  stamp triplet, native `tract` inference) for a `real_probability` -- the same real/bogus triage role
  ZTF's BTSbot / Rubin's DIA play downstream of classical image differencing, and the first amateur
  stacking tool to do it. Advisory only, never drops a candidate. The bundled model is trained entirely
  on synthetic data (`tools/gen_transient_triage_data.py` + `tools/train_transient_triage.py`); a
  companion `tools/mine_real_transient_data.py` mines real cross-session negatives and real-epoch
  injection positives from a user's own multi-night sessions for future retraining. Native-only for now
  (no numpy/onnxruntime fallback yet).
- **Cancel button** in the desktop app. Cooperative (a shared `threading.Event`, not a thread kill):
  noticed between Phase 1 frames -- usually the longest phase -- and between targets in a multi-session
  run. Phases 2-4 of a single target aren't interruptible yet.

### Changed

- **`--originvision` is on by default now** (`--no-originvision` to disable -- a single action, same
  shape as `--auto`/`--no-auto`). A bare `--originvision` on an old command line now errors instead of
  being a no-op, deliberately: the desktop app's auto-generated form keys purely on argparse dest with
  no dest-collision handling, so a redundant positive flag alongside the new negative one would have
  silently duplicated or dropped that field.
- **`--originvision-workers` default raised 2 -> 8**, measured (not guessed): near-linear scaling on a
  real full-resolution frame, 2751 ms/frame at 1 worker down to 473 ms at 8 -- the previous default left
  most of the free GIL-released parallelism the code already claimed on the table.

### Fixed

- **`--transient-detect` no longer hard-refuses two epochs with different pixel dimensions.** Two
  independently-stacked sessions of the same target routinely differ in shape (different dither pattern,
  different Phase 3 crop) even though they cover the same field; `_align_reference` now reconciles them
  onto a common grid first (`src.utils.embed_to_shape`, the same trick `--merge` already used for its own
  differently-shaped previous stacks), carrying a real valid-data mask through the warp so the padded
  border reads as uncovered, not real reference data.

## [2.2.6] - 2026-09-22

### Changed

- **`--use-gpu` real-hardware finding: currently a net loss on a 4GB card for real sessions, not just a
  hypothesis.** Measured head-to-head on the same real session, same machine: 54.4s with `--use-gpu` vs
  ~37s CPU-only. Root cause is mostly architectural, not a quick fix: Phase 1's GPU-mode worker count is
  capped by VRAM (~7 workers on a 4GB card vs 16 CPU-mode workers), while most of Phase 1's actual
  work (lacosmic, debayer, star detection) stays CPU-native regardless of `--use-gpu` -- only
  calibration/hot-pixel/white-balance dispatch to GPU, so the lost worker parallelism isn't compensated.
  A smaller, real, *fixed* contributor: the GPU-mode quality-metrics thread pool ran uncapped
  (`os.cpu_count()` threads) concurrently with the GPU worker threads, neither pinned to a single
  rayon/BLAS thread the way CPU mode's process-pool workers are -- real oversubscription, now capped
  (`_gpu_quality_pool_size`) so the two pools' thread counts stay near the physical core budget together.
  Recovered ~0.7s of the ~17s gap -- real, but confirms the worker-count architecture is the dominant
  cause, not thread pinning. Widening GPU coverage further (e.g. to warp/drizzle) was considered and set
  aside: it would add more per-worker VRAM demand, shrinking the already-constraining worker count
  further rather than fixing it. `--use-gpu` stays opt-in; this is documented in CLAUDE.md for anyone
  picking the architectural question back up.

- **The native Gaussian blur kernel now covers per-channel `(H, W, C)` blurs, not just single 2-D planes.**
  New `gaussian_blur_spatial` (`src/background.py`) blurs each channel independently by looping the
  existing native kernel per channel -- the same per-channel-native-call pattern this project's
  `_median_filter_per_channel` already uses. Wired into `denoising.py::reduce_stars` (the default Phase 4
  star-reduction step, `--no-star-reduce` to disable) and `exposure_fusion.py`'s Laplacian-pyramid blur
  (`--hdr-blend-mode fusion`), neither of which the earlier 2-D-only kernel could reach. Measured ~2.8x at
  a real full-resolution shape. `originvision_infer.py`'s resize prefilter uses the same tuple-sigma
  pattern but was left on scipy -- it has its own tight numeric tolerances already validated against a
  reference implementation, and swapping its blur would add unvalidated drift for no clear benefit.

- **DBE's regression-surface upsample switched cubic -> bilinear interpolation.** `_fit_background_surface`
  (the standard, non-dense-field DBE path) blurs its coarse-grid upsample again immediately afterward
  (`sigma=patch_size*0.5`, typically >=32px), which absorbs whatever cubic's extra curvature term would
  have added -- same reasoning already applied to `gaussian_filter_ds`'s own upsample. Validated directly
  against real regression-grid output (post-blur mean diff <0.1, max <1.0 ADU), not assumed. A sibling call
  in `wavelet_background_extraction` (no follow-up blur there) was left alone -- it has no real quality
  test to validate a change against, only a mocked one, and a synthetic check was inconclusive.

- **DBE's entropy filter runs a native kernel instead of a Python loop of ~4000 `np.histogram` calls.**
  Profiling a real `--auto` run (which sets `entropy_bg=True` for most target types) found this filter --
  documented as "cheap" in the code it lives next to -- costing 4.2s on its own, because it runs on every
  DBE pass regardless of session size. Fused into one native pass (`patch_entropy_batch`); not bit-exact
  (numpy's histogram has a floating-point edge-correction step this doesn't replicate, so entropy values
  agree to ~3e-4 absolute, immaterial for the median+MAD threshold this feeds). Cut a real profiled run's
  Post-process time by ~2.6s.

- **`--auto`'s robust_pca auto-upgrade now applies to calibration libraries up to 25 frames, not 10.** The
  threshold was set from a 2026-09-22 benchmark on a synthetic RGB-shaped (2000x3000x3) array that
  overstated real cost -- this camera's actual calibration frames are raw mono FITS (2048x3056, no x3).
  Direct measurement on real frames of that real shape, after 2.2.5's robust_pca native-kernel fusion, gave
  N=10 45s, N=15 89s, N=20 164s, N=25 258s, N=30 377s/~6.3min -- today's N=25 costs less than half of what
  N=10 cost when 10 was first judged tolerable. Widened to 25 on that basis. `--master-method robust_pca`
  still applies above this ceiling regardless. See `Config.ROBUST_PCA_AUTO_MAX_FRAMES`'s comment in
  `src/models.py` for the full measurement.

## [2.2.5] - 2026-09-22

### Changed

- **A native Gaussian blur kernel, swept across essentially every 2-D scalar-sigma call site.** `correlate1d`
  (the C function behind `scipy.ndimage.gaussian_filter`) was the single largest self-time item in every
  full-pipeline profile taken this session, spread across ~30 call sites project-wide. Added
  `gaussian_filter_native` (from-scratch separable reimplementation, `mode='reflect'`, verified against scipy
  to double-precision rounding) behind a `_gaussian_blur` wrapper (`src/background.py`) that preserves the
  caller's dtype (float32 stays float32 -- a first version of the wrapper silently upcast to float64, caught
  by a new dtype-parity test before it could inflate memory on every caller) and falls back to scipy for
  anything the kernel doesn't cover. ~4x faster at small sigma, ~1.3-1.5x at large. Wired into every direct
  `gaussian_filter` call site that uses a plain scalar sigma on a 2-D array: `background.py`,
  `denoising.py`, `cli.py` (master bias/dark/flat smoothing), `exposure_fusion.py`, `merge.py`,
  `moving_objects.py`, `noise_validation.py`, `postprocess.py`, `quality.py`, `registration.py`,
  `star_removal.py`, `trail_reject.py`. Deliberately left alone: the handful of call sites that pass a
  per-axis sigma tuple (e.g. `(sigma, sigma, 0)` to blur spatial axes only, or `--fix-atmospheric-dispersion`
  -adjacent inference preprocessing with its own tight numeric tolerances against a reference implementation)
  -- the kernel only supports a scalar sigma on a 2-D plane, and those calls already fall back to scipy
  safely on their own (a tuple sigma raises inside the wrapper's `float(sigma)` cast, caught and handled).

- **Several real perf fixes, found by profiling a full run rather than guessing.** A synthetic-flat build
  (`--flat-from-lights`, auto-triggered whenever no flat frames exist) was silently the single biggest cost
  on a real profiled session -- 126.9s of a 187.8s total, hidden inside an unlabeled "Other (I/O)" bucket in
  the timing summary. Fixed in stages, each measured before moving to the next:
  - `robust_pca_decompose`'s per-iteration numpy arithmetic (soft-threshold, residual, `Y` update, norm) was
    ~12 full-array passes/iteration outside the (already-native) SVD step; fused into two native kernels
    (`robust_pca_pre_svd_input`, `robust_pca_iterate`), plus routing the L-update's matrix reconstruction
    through the existing `small_times_wide` kernel instead of a `np.matmul` call that hit this machine's
    unoptimized reference BLAS. 126.9s -> 45.4s.
  - The timing summary's "Other (I/O)" bucket was hiding master-calibration building specifically because its
    timer was gated on real bias/dark/flat frames existing -- `--flat-from-lights` runs precisely when they
    don't, so it was never timed at all. Now timed unconditionally as its own "Calibration" line.
  - `--flat-from-lights` now block-averages each of the mosaic's 4 CFA sub-planes independently (never across
    colours) by 4x before decomposition, upsampling the recovered flat back to full resolution after --
    a flat's vignetting/dust signal is smooth well above the pixel scale this removes, unlike a real dark or
    bias master's per-pixel hot pixels, which is why this is `--flat-from-lights`-only. 45.2s -> 3.6s.
  - DBE's compact-source mask dilation (`_build_emission_mask`) called `scipy.ndimage.binary_dilation` with a
    large disk structuring element, pathologically slow on one large contiguous bright source (a real galaxy
    or comet core): 16.2s on a synthetic case matching that shape. Replaced with a distance-transform
    threshold -- the exact same result (verified bit-exact), computed in near-linear time instead.
  - Post-processing's first step (per-channel hot-pixel removal) called `scipy.ndimage.median_filter` directly
    instead of this project's own native per-channel median kernel -- the same class of miss already fixed
    once elsewhere in the codebase, just never caught here. 5.1s -> ~0.1s (3 native calls, one per channel).
  - `gaussian_filter_ds`'s large-sigma upsample (used throughout Phase 4: chroma denoising, local contrast,
    DBE, and more) used cubic interpolation on a grid that had just come out of the function's own huge
    Gaussian blur, where cubic's extra curvature term recovers nothing real; switched to bilinear, ~3x
    faster per call, measured difference negligible.

  End to end, the same profiled real session: 3m 7.8s -> 36.9s (~5x). Every change is either bit-exact,
  measured-equivalent (documented tolerance), or covered by a new native-vs-fallback parity test; one
  attempted optimisation (finer-grained parallelism in `small_times_wide`) was measured, found to make no
  difference, and reverted rather than shipped. Full detail, including what was tried and didn't help, in
  [CLAUDE.md](CLAUDE.md).

- **A separate, unrelated fix from the same session moved the Omega benchmark numbers too.** The first change
  of the session made per-frame cosmic-ray rejection's >=20-frame auto-skip sub-length-aware (see below) --
  Omega's real 30s subs cross that new threshold, so a `tools/bench_vs_siril.py` re-run on the real session
  found the README/website comparison table stale: total time 113s -> 132s (per-frame detection now runs,
  same documented 39-75% cost), noise 0.99-1.19x Siril's -> 0.87-1.03x (same documented 11-16% quieter
  benefit). Sunflower and Sculptor's subs (20s, 10s) are under the threshold and unaffected by it, but their
  Phase 4 time should improve too from the fixes above -- not yet re-measured, flagged as such on both pages
  rather than left silently stale. README.md and docs/index.html updated with the real Omega numbers.

- **Per-frame cosmic-ray rejection's auto-skip is now sub-length-aware, not just frame-count-aware.**
  Previously any >=20-frame session with a rejection-based stack method skipped per-frame L.A.Cosmic
  entirely, on the theory that stack-level sigma-clip catches cosmic rays just as well. True on average, but
  the noise-vs-softening tradeoff of forcing it back on (documented in the 2.2.4 entry below) tracks sub
  length: ~0% star softening at 30s subs, +6.8% at 20s, +11.8% at 10s, while the noise win (11-16%) holds
  across all three. `Config.LACOSMIC_LONG_SUB_EXPTIME_S` (25s) now keeps per-frame detection on even at
  >=20 frames when the session's median sub exposure is long enough that the softening cost is negligible,
  instead of always deferring to the frame-count skip. Only three real sessions inform the exact threshold,
  so it's a starting heuristic, not a calibrated cutoff.

### Added

- **Self-update check.** The CLI prints one line at the end of a run, and the desktop app shows a small
  clickable "Update available" note in the header, when a newer release exists on GitHub. One
  unauthenticated GET of the public releases API, on a background thread that runs alongside the real
  work (so it costs nothing on any run longer than the request itself), fails silently on any error, and
  is skipped automatically under `--offline` or `$ORIGINSTACK_NO_UPDATE_CHECK`.

### Changed

- **The rest of the Siril noise gap is explained, not fixed.** 2.2.3 found stack-level noise in red/blue up to
  1.3x Siril's with the remainder unexplained; it traces to per-frame cosmic-ray/hot-pixel spikes. Malvar
  debayering smears a single-pixel spike over more pixels in red/blue than in green (synthetic test: >5-sigma
  footprint 9 px vs 5 px, plus heavier red<->blue cross-leakage than green's), and sessions with 20+ frames
  using a rejection stack method skip per-frame `lacosmic` detection by default, relying on stack-level
  sigma-clip alone -- which runs after debayering, on the already-smeared pixels, and doesn't fully make up
  for it. Forcing `--cosmic-ray-rejection` on cuts noise 11-16% across all three benchmark sessions, but is a
  real tradeoff, not a free win: star width vs Siril softens (unchanged on 30s subs, +6.8% on 20s, +11.8% on
  10s -- worse on shorter subs) and stacking slows 39-75% (worst on the largest session, where Siril already
  wins on time). The default is unchanged; this is documented in [CLAUDE.md](CLAUDE.md) as an available
  opt-in rather than shipped as a new default.

## [2.2.4] - 2026-09-22

### Fixed

- **4 Dependabot security alerts.** pyo3 0.23.5 -> 0.29.2 (numpy crate alongside it, since the two track each
  other): fixed a high-severity out-of-bounds read in `PyList`/`PyTuple` iterators' `nth`/`nth_back`, a
  missing `Sync` bound on `PyCFunction::new_closure` closures, and an older `PyString::from_object` buffer-
  overflow risk. `Python::allow_threads` was renamed to `Python::detach` in the new pyo3 (45 call sites,
  mechanical); the removed `PyObject` type alias is now `Py<PyAny>`. Crate bumped to 0.32.0. The 4th alert
  (`time`, stack-exhaustion DoS) is a transitive *build-time-only* dependency of `tract-linalg`'s build
  script, never linked into the compiled binary or fed untrusted input; dismissed with a documented reason
  rather than destabilizing a working dependency tree over a build-time-only risk.
- **CodeQL's Rust analysis failed on every run** ("Rust does not support the manual build mode"): switched
  the whole matrix to `build-mode: none`, which both Python and Rust actually support.

### Added

- **CodeQL security scanning** (Python + Rust) on push, PRs into `main`, and weekly for query updates.
- **Branch protection on `main`**: required status checks (lint, native, both Python test legs) must pass
  before any push lands, direct pushes still work once they do. CI now also runs on push to `develop`, since
  `main` only ever receives fast-forwarded commits from `develop` with no PR.
- **Dependabot**: alerts and automated security fixes enabled; weekly update checks for pip, the
  `ext/astro_native` Rust crate, and GitHub Actions (`.github/dependabot.yml`).
- **Issue templates** (bug report, feature request) and **Discussions**, enabled as the place for "how do
  I..." questions instead of Issues.
- **CONTRIBUTING.md**, **CODE_OF_CONDUCT.md** (Contributor Covenant 2.1), **CODEOWNERS**, and CI/release/
  license badges on the README.
- **Website: Andromeda Galaxy and Horsehead/Flame Nebula** added to the gallery, stacked with plain
  `--auto` defaults like the existing samples. (Pleiades and a Ring Nebula session were also stacked but
  left out -- one was too faint to be worth showing, the other had visible dust-mote artifacts.)
- **Sky conditions documented**: the README, website and CLAUDE.md now state the real measured Bortle
  rating (7-9, heavy light pollution, backyard/rooftop) of the sessions behind every sample image, measured
  with the pipeline's own `estimate_bortle()` rather than assumed.

### Changed

- Routine dependency floor bumps: tqdm >=4.70.1, astropy >=8.0.1, Pillow >=12.3.0, ruff (dev) 0.16.8.
  actions/checkout, actions/cache, actions/setup-python, actions/upload-artifact, and the SignPath signing
  action all bumped to their current major versions in the release workflow.
  (numpy >=2.5.3 and scipy >=1.18.1 were proposed by Dependabot too but declined: both require Python
  >=3.12, which would silently drop the 3.11 support this project's own CI still tests.)

## [2.2.3] - 2026-09-22

### Fixed

- **The statistical Bayer hot-pixel step clipped the cores of bright stars, in every frame.** Each colour plane is half
  resolution, so a star ~4 px wide is ~2 px wide there, and its peak pixel stands far above its 3x3 plane median; the detector
  replaced that peak with the median as if it were a hot pixel. A flagged pixel is now kept when any adjacent mosaic pixel (one
  pixel away, in another colour plane) is itself more than 3 sigma above its own plane's median (`Config.HOT_PIXEL_STAR_SUPPORT`;
  a hot pixel is a single-sensor-pixel event and leaves its neighbours normal, a star lifts them). Found by switching Phase 1
  steps off one at a time: with the step off, Omega's stars went from 13% wider than Siril's to 3% sharper. With the fix, on the
  same three sessions (stars on the same stars in both stacks): Omega 5.12 -> 4.40 px against Siril's 4.56, Sunflower 3.75 -> 3.56
  against 3.60, Sculptor 3.05 -> 2.78 against 2.95; noise against Siril's, per pixel and channel, fell from 1.01/1.15/1.30 to
  0.99/1.10/1.19 (Omega), 1.28/1.18/1.32 to 1.15/1.09/1.20 (Sunflower) and 1.49/1.24/1.59 to 1.22/1.05/1.33 (Sculptor). Native
  kernel `hot_pixel_bayer` gains a `star_support` argument (crate 0.31.0) and the numpy mirror matches it bit for bit.

### Changed

- **Softening and noise gap investigated; README corrected.** The 2.2.2 note that OriginStack's stack is wider than its own
  single frames (so registration is to blame) was a measurement artifact: Siril's stack measures the same 13% wider than
  its own registered frames, because Gaussian fits to single low-signal frames are biased narrow by noise. Ruled out as
  causes of the extra width (Omega only) and the noise gap: registration accuracy (~0.1 px translation, 0.003 degrees of
  rotation, scale 4e-5 between frames), the warp kernel (Lanczos-3 against cubic spline: identical to two decimals),
  rejection method and strength, patch and inverse-variance weighting, local normalisation, and debayer method. Found:
  a single frame after calibration and debayering is ~9-10% noisier than Siril's in green and blue and ~11% quieter in
  red (Malvar-He-Cutler against RCD). The rest of the stack-level gap is still unexplained.

## [2.2.2] - 2026-09-21

### Added

- **Advanced features page** on the website (`docs/advanced.html`): what each advanced feature does and its flag, real
  session-report, aberration and dither figures from the Omega run, and an honest list of what was tried and did not work.
- **Linux build.** `packaging/build_linux.sh` produces `OriginStack-<version>-linux-x64.tar.gz` (+ `.sha256`): the desktop
  app as a PyInstaller bundle with `install.sh` (per-user install into `~/.local/share`, an application-menu entry, and
  `--uninstall`). `packaging/verify_build.sh` runs it under a display and checks that it starts, that the native Rust
  kernels loaded rather than the numpy fallback, and that a real multi-worker stack completes. The release workflow builds
  it on `ubuntu-22.04` (glibc 2.35) and attaches it to the release; it can also be run by hand from the Actions tab.

### Changed

- **The Siril comparison was wrong about sharpness, and is corrected.** It reported OriginStack's stars as tighter than
  Siril's, from comparing each stack's FWHM over its *own* detected star list; which stars were picked moved the number
  by more than the claimed difference. Measured on the same stars in both stacks, each on its own pixel grid
  (`tools/common_star_fwhm.py`, tested on synthetic fields of known width), OriginStack's stars are 13% wider on Omega and
  about equal on Sunflower and Sculptor. (An earlier version of this note said the stack was wider than its own single
  frames, so registration was to blame; that was a measurement artifact, withdrawn under Unreleased below. Registration checks out:
  ~0.1 px translation and 0.003 degrees of rotation error between frames.) Three
  sessions (Omega 114, Sunflower 158, Sculptor 532 frames) now also report memory and disk: OriginStack's peak memory is
  flat at ~17 GB from 114 to 532 frames while Siril's grows from 6.6 to 11.2 GB, Siril is as fast on Omega and 1.2-1.8x
  faster on the larger sessions, and OriginStack's stack is 1.0-1.6x noisier per pixel. README and website say so.
  `tools/bench_vs_siril.py` measures memory and disk and uses the shared-star metric.

### Fixed

- **Linux: Phase 1 hung forever with the native extension built.** Process pools used the platform default start method,
  which is `fork` on Linux before Python 3.14. The workers were copied after the Rust kernels' thread pool had started, so
  each inherited that pool's state without its threads and waited forever on its first parallel call (a packaged build sat
  for two hours with four idle workers). Every pool now uses `spawn`, as Windows always did (`src.utils.mp_context`), with a
  test that fails if a pool is added without it.
- **Desktop app off Windows:** logs went to the current directory; they now go to `$XDG_STATE_HOME/OriginStack/logs`
  (`~/Library/Logs` on macOS). Error and confirm-on-close dialogs did nothing on Linux; they now use Tk's message boxes. The
  window icon and fonts are set per platform.

## [2.2.1] - 2026-09-21

### Added

- **`--offline`: no network requests at all.** A normal run may look up a target name on SIMBAD when the built-in table
  does not know it -- the session name, the FITS `OBJECT` header, and the name derived from the folder -- and the optional
  features (plate solving, annotation, photometry, catalogue colour calibration, comet ephemerides) go online when enabled.
  `--offline` (also a checkbox in the desktop app's Core options) switches all of it off, with a note in the log for any
  enabled feature it skips. The guard sits in the low-level HTTP helpers, so every service is covered, and a test counts
  real connection attempts. The README has a new "Network use" table.
- **Project website** at https://hd152.github.io/originstack/ (GitHub Pages, from `docs/`).

### Fixed

- **`originstack.py --help` crashed** with `ValueError: unsupported format character` since 2026-09-19: the
  `--cfa-drizzle` help text contained a bare `%`. Escaped, and a test now formats every help string.
- **Desktop app:** the "Show expert options" checkbox was clipped in its sidebar; it now reads "Expert options".

### Changed

- **Release workflow:** each SignPath signing step waits up to 2 hours for the manual approval the Foundation requires
  (the default was 10 minutes). Signing stays off until the project is approved.

## [2.2.0] - 2026-09-21

### Changed

- **Debayer is ~2.8x faster; a 158-frame run goes from 135 s to 126 s.** The G1/G2 gain and the four 2x2 green
  offsets that the per-frame equalisation re-measured on every frame (six sigma-clipped medians over ~100 MB of
  strided reads, memory-bandwidth bound) are now measured once per session from eight frames spread through it and
  applied to every frame. Debayer drops from ~1.26 s to ~0.45 s per frame under 16 workers. The stack differs from
  the per-frame path by ~0.1 ADU against 95-164 ADU of noise; FWHM and noise are identical. Falls back to the
  per-frame path for short sessions (< 12 lights), GPU, non-Malvar debayer, or when the sampled frames disagree.
  `--no-session-cfa-eq` restores the old behaviour.
- **Temporary frame memmaps are no longer flushed to disk** just before being deleted (12+ GB of pointless serial
  writes on a 158-frame session). The final stack is bit-identical; checked on Windows and on Linux (WSL2).
- **Desktop app: expert options are hidden by default.** Diagnostics, fine-tuning and experimental options appear
  only after ticking "Show expert options". The CLI is unchanged.
- **README:** a "Compared with Siril and DeepSkyStacker" section with timings, star sharpness and matched-sharpness
  noise from two Origin sessions, including what the numbers do not show.

### Added

- **`tools/bench_vs_siril.py`** reproduces the Siril comparison on any folder of Bayer FITS lights.
- **Optional code signing in the release workflow** (SignPath Foundation): signs the exe and installer when the
  `SIGNPATH_ORGANIZATION_ID` variable is set; releases stay unsigned until then. See `packaging/README.md`.

## [2.1.1] - 2026-09-20

### Added

- **Windows installer.** Releases now include `OriginStack-<version>-setup.exe` (Inno Setup): a per-user install with a Start Menu entry and an uninstaller, so the app and its `_internal` folder always arrive together. Running `OriginStack.exe` from inside the zip preview failed with "Failed to load Python DLL" because only the exe was extracted. The release workflow installs the built setup silently and runs the packaging verification against the installed app before attaching it.

### Changed

- **README refresh.** New sample images (Whirlpool, Omega Nebula, Orion Nebula, Sagittarius Star Cloud), a rewritten Performance section with the current end-to-end benchmarks, and a shorter introduction.

## [2.1.0] - 2026-09-20

### Added

- **`-o` accepts a folder.** Give an existing folder, a path ending in a separator, or a name with no
  extension and the FITS (and its matching JPG) are named `<session>_stacked` inside it, creating the
  folder if needed and adding `_2`, `_3`... rather than overwriting an existing pair. Also applies to the
  desktop app's output field.
- **`--drizzle-method splat`**: the original area-overlap drizzle. Every input pixel is a square drop of
  side `--drizzle-pixfrac` x scale, deposited into the output by exact overlap. About 6x faster than the
  default resample path (22x with a small pixfrac), no Lanczos ringing, but softer -- on a synthetic
  dithered scene its error against truth was 40-44 against 35 for resample, so it is opt-in, and best with
  many dithered frames and a pixfrac below 1. Ignored (with a message) for `--drizzle-kernel psf/magic`
  and `--elastic-registration`.

### Removed

- **Denoisers that did not earn their place.** A ground-truth benchmark
  (`tools/bench_denoise_quality.py`: synthetic nebula/galaxy/star-field
  scenes with a known clean image, noise correlated like real stacks) found:
  - **NLM** cut star peaks to 50% of their true brightness and gave ~11x the
    input error inside star cores, at 17 s/MP. Removed.
  - **MMT** erased ~93% of fine structure at its default strength (a median
    cascade deletes thin filaments by construction) and had been the
    `--auto` primary for galaxy, globular-cluster and planetary-nebula
    targets. Removed; those targets now use the curvelet wavelet.
  - **BM3D** was the best quality but slow (14 s/MP) and needs a
    non-commercial-licensed package; its pure-scipy fallback was measurably
    worse than the package. Removed with its Rust DCT/block-matching kernels
    (`astro_native` 0.23.0) and the `bm3d` entry in `THIRD_PARTY_NOTICES.md`.
  - **Plain (non-adaptive) wavelet** and `adaptive_wavelet_denoise` are
    merged into the curvelet denoiser, which is numerically identical to
    plain BayesShrink at `directional_protect_strength=0`. (See *Changed*
    below: `--denoiser wavelet` is now the one canonical name and
    protection is `--wavelet-protect`.)
    `--denoise-strength`, `--denoise-strength-calibrate` and the Noise2Self
    calibration module (`self_supervised_calibration.py`) only served the
    removed non-adaptive path and are gone too.
  `--denoiser nlm|mmt|bm3d` are now rejected. Presets and config files that
  named them fall back to the curvelet default (unknown config keys are
  ignored).

### Changed

- **Multi-session (hierarchical) runs post-process once.** Each session's stack used to go through the whole of Phase 4 and then the combined stack went through it again, although the combine only reads the linear per-session FITS. Sessions that will be combined now skip Phase 4 (and their throwaway preview stays linear); it runs once on the combined stack. Single sessions, filter-split groups and the combined stack are unchanged.
- **Faster Phase 1, identical output** (`astro_native` 0.27.0). Calibration (bias, scaled dark, flat, finite
  check, clip) and both hot-pixel passes (Bayer mosaic and RGB) each run as one native call instead of
  ~6-20 full-frame numpy passes: per 2048x3056 frame calibrate 40 -> 9 ms, Bayer hot-pixel fix 715 -> 29 ms,
  hot-pixel map replacement 666 -> 12 ms, RGB hot-pixel fix 1174 -> 52 ms (single thread). These were about a
  third of Phase 1's worker time under 16 workers, where memory bandwidth is the limit. Bit-identical results.
  Per-frame pre-gradient removal (on in saved `--auto` configs) is fused too: 349 -> 8 ms per frame.
- **AVX2 median, one portable build** (`astro_native` 0.30.0). The 3x3 median (and through it the hot-pixel repair) picks an AVX2 version at run time on CPUs that have it: median 1.7x, hot-pixel repair ~15-20%. Same results, and the wheel still runs on any x86-64 CPU. Release symbols are stripped.
- **Faster alignment** (`astro_native` 0.29.0). Phase 3 now warps only the common crop of each frame instead of the whole frame (identical pixels), and the rotated Lanczos-3 warp takes its weights from an interpolated table (1.5x; 99.985% of output values identical, the rest one ulp off). Fireworks session (141 frames, 16 workers) alignment: 17.8 s -> 13.6 s (crop) -> 10.9 s (table).
- **Faster debayer stage** (`astro_native` 0.28.0). The sigma-clipped medians, G1/G2 equalisation and Bayer-grid equalisation no longer copy strided views or the 75 MB RGB frame, and hot-pixel removal, gray-world white balance and the luminance recompute work in place / in one pass. Real session (148 frames, 16 workers), ms per frame: debayer 2207 -> 1002, hot-pixel removal 489 -> 310, white balance 255 -> 187, luminance 259 -> 68. Same output as before.
- **Faster drizzle, identical output** (`astro_native` 0.26.0). The default resample path now warps,
  weights and accumulates each frame in one native pass instead of building a temporary image and adding
  it under a lock: 385 to 269 ms per 2x frame, and 1193 to 305 ms with `--drizzle-pixfrac < 1` (which
  built seven full-size temporaries per frame). Bit-identical to the previous result.

- **`--denoiser wavelet` and `curvelet` are one denoiser.** They already ran
  the same function; `wavelet` just forced structure protection to 0. `wavelet`
  is now the canonical name (`curvelet` stays as an alias), and protection is its
  own option, `--wavelet-protect 0-1` (default 0.6; 0 = plain BayesShrink).
  **Behaviour change:** an old command line using `--denoiser wavelet` now gets
  0.6 protection; `--denoiser wavelet --wavelet-protect 0` is the old behaviour.
  `--skip-step` accepts `wavelet` or `curvelet`.
- **`--merge` and hierarchical combines weight by measured noise, and match flux
  scale first.** Stacks from different exposure/ISO were averaged in raw ADU and
  weighted by frame count. Each previous stack is now mapped onto the current
  stack's flux scale (robust per-channel gain and sky offset) and weighted by
  inverse noise variance; 3 px of each warped footprint's rim is trimmed so it
  no longer draws an outline. On five real Fireworks Galaxy sessions (10 s ISO 200,
  25 s ISO 500, 30 s ISO 200) the fitted scales matched what exposure and ISO
  predict, and pixel noise fell 37% (38.0 to 24.1) with 376 frames.
- **Hierarchical (multi-session) runs post-process the combined stack.** It used
  to be only a linear stack with a linear preview. It now goes through Phase 4
  with the reference target's own effective settings, and the reference grid is
  the stack with the most integration time (was: most frames).
- **The galaxy preset's preview black point is 1.0, not 3.0.** At 3.0 (2.6 after
  the depth rule) a low-surface-brightness disk rendered black and only the core
  survived, though the linear data held the whole galaxy.
- **DBE re-admits gradient patches.** The sampler rejected any patch brighter
  than a luminance-based `sky + 2 sigma`, so in the strongest channel most patches
  (R: 165 accepted vs ~715 for G/B) and all the edge ones were dropped; the edge
  glow survived DBE (R +114 ADU) while G/B were removed completely. A polynomial
  fitted to the accepted patches now re-admits candidates it explains, growing
  outward. Every edge is within +-3 ADU afterwards and the galaxy disk is
  unchanged or slightly brighter over sky. This, not a narrow strip, was the
  coloured band along the bottom of the preview.

- **Faster default path, identical output** (`astro_native` 0.25.0). Two kernels that run on every
  stack got faster without changing a single output value: **white balance** is now one
  native pass instead of ~8 numpy temporaries (543 to 78 ms per frame single-thread), and the
  **Lanczos-3 warp** used for alignment and drizzle computes its tap weights with three trig
  calls per axis instead of twelve and reads each RGB tap row once (2187 to 625 ms for a rotated
  frame). Both are bit-identical to what they replace, checked on a real frame. Alignment,
  the largest single block of a real run, was compute-bound in that warp, not disk-bound as first
  suspected.

### Fixed

- **Gray-world white balance is more accurate.** Channel means were accumulated in float32 over
  ~6M pixels, which drifted up to ~1.5% on a real frame's red channel and skewed the gains; they
  are now accumulated in float64 (native and numpy paths identical). Colour balance shifts very
  slightly.
- **Frames a rotating field breaks are registered, not stacked at the wrong
  position.** The pyramid shift is translation-only, so on an alt-az mount it
  returns garbage for a rotated frame: 34 of 148 frames (40 of 117 in another
  session) were flagged as outliers and stacked at zero or a coarse shift. They are
  now registered by the blind rigid star match. Real session: pixel noise 39.7 to
  38.0, star sharpness +17%.
- **The registration residual gate could reject a whole session.** A saved config
  that enabled `pre_gradient_removal` raised the measured SNR from 1.7 to 5.0,
  which shrank the adaptive threshold to its 1.5 px floor against a true median
  residual of 1.83 px: 144 of 145 frames were rejected and one frame was stacked,
  with only a log line. When the absolute gate would fail most of a session, frames
  are now judged against the session's own median + 4 robust sigma (still capped).
- **Saved configs could not be loaded on Windows.** `save_effective_config` wrote
  `log_file = "C:\Users\..."` unescaped, which TOML rejects ("Invalid hex
  value"); the run then fell back to defaults with only a warning. Strings are
  now escaped and round-trip through `tomllib`. Note that a saved config also
  bakes in `--auto`'s derived choices (`pre_gradient_removal`, `galaxy_mode`, ...)
  as if set by hand, which changes Phase 1 metrics: it is not equivalent to
  re-running with `--auto`.
- **Fireworks Galaxy (NGC 6946) was not recognised**, so `--auto` never skipped
  `sky_residual` and the galaxy was fit away as background. Added, and any unknown
  target name containing "galaxy" now infers the galaxy type.
- `remove_stars`' FWHM fallback returned NaN when no frame had a measured FWHM
  (`np.median([]) or 4.0` never used its default).
- `tools/lint_conventions.py --git` crashed on Windows decoding git output as
  cp1252; it now decodes UTF-8.

- **`--variance-stabilize` (and `--auto`'s rule enabling it) had no effect on
  the default denoiser.** It was only wired into the wavelet paths;
  `--denoiser curvelet`, the default, silently ignored it. It is now applied
  by the curvelet denoiser, so `--auto` runs on curvelet targets now really
  use it (benchmark: faint-region error 0.87 → 0.85 at unchanged detail retention).

### Added

- **`--banding-removal`: row/column banding removal per calibrated Bayer frame.**
  Per colour plane against its own trend, highlight-protected against the *local*
  level, significance-gated so a clean frame is left essentially untouched. Noise
  is measured from neighbour differences (vignetting inflates a plane MAD: 786 vs a
  true 455 ADU on a real frame). Real Origin frames carry ~12 ADU of genuine
  per-frame row banding, about 3% of pixel noise -- negligible after stacking.
- **Per-frame transparency and `--transparency-min`.** The median flux of a fixed
  star ensemble against the reference, normalised to the session median, measured
  after registration (real session: 0.86 to 1.23). Thin cloud dims stars without
  changing FWHM or SNR much, so the quality gate can pass it.
- **`--session-report`**: `<output>_session.png` and `.csv` plotting FWHM,
  transparency, SNR, background, drift, field rotation, ellipticity, residual and
  temperature against time, with drift rate, periodic tracking error, rotation rate
  and focus-vs-temperature drift reported. Drift is referenced to the frame
  *centre*: a transform's raw translation is the displacement of the (0, 0) corner,
  which under 0.5 deg/min of field rotation swept an arc that read as 23 px/min of
  "drift" on the first real run. Frames the residual check skipped (it samples
  ~20% of a large session) plot as gaps, not as a residual of zero.
- **`--distortion-model`**: one radial distortion for the whole session, fitted
  from every frame's star matches and applied as per-frame displacement fields in
  the same resample pass elastic registration uses. Applied only when it reduces
  the residual on held-out frames. On the Fireworks session it found a1 = +0.0007
  (no measurable distortion in the Origin's optics) and correctly declined to apply
  anything.
- **`--noise-validate`**: odd/even half-stacks give the full stack's measured
  noise map (`<output>_noise.fits`) and a local-correlation map of which structure
  is repeatable (`<output>_consistency.fits`). Real session: stack noise R 43.2 /
  G 36.5 / B 36.9 ADU, 1.16x what per-frame noise / sqrt(N) predicts, with 61% of
  the frame showing repeatable structure.
- **`--moving-objects` / `--moving-objects-stack`**: asteroid-like movers found by
  linking per-frame residuals in velocity space, with an optional stack along each
  track. Real session: 1497 candidate detections, 0 linked tracks -- no false tracks
  from the clutter.
- **`--lightcurve-analysis`**: Lomb-Scargle period search (with FAP) and a
  box-least-squares + trapezoid transit fit on `--photometry-timeseries` output.
- **`--cfa-drizzle`** and the native `cfa_drizzle_frame` kernel (`astro_native`
  0.24.0): recombine each frame's measured Bayer samples. 407 s to 26 s on 148
  frames. On a well-sampled real stack (FWHM 4.9 px) it does not help: luma noise
  -13% but colour noise 2x and no sharpness gain, so it stays opt-in for
  undersampled data.
- **`--starless-process`** (denoisers, local contrast and deconvolution on a
  starless layer, stars added back) and **`--layered-stretch`** (preview black and
  white points from a starless copy). Measured on a real stack: the starless
  denoise gained ~7% lower noise; deconvolving the starless layer did *not* help at
  this SNR (RL fragmented the disk, sparse rang); the layered stretch reveals the
  full galaxy disk that the plain stretch leaves near-black.
- **Edge-band correction** (`--skip-step edge_bands`) before the final sky
  flattening, as a backstop for sky excess that rises toward the frame edges.
- **`--transient-detect REF.fits`: find what changed between two epochs.**
  Stacking software answers "what does my target look like?"; this answers
  "did anything *appear*?" — novae, dwarf-nova outbursts, supernovae,
  asteroids crossing the field, variable stars. Uses ZOGY proper image
  subtraction (Zackay, Ofek & Gal-Yam 2016), which cross-convolves each epoch
  with the *other's* PSF so stellar residuals cancel even when the two nights
  had different seeing. A plain `new - ref` leaves a bright dipole at every
  star, scaling with stellar brightness — the artefacts land exactly where
  the interesting objects are. The reference is registered with the same
  blind, rotation-agnostic star match `--merge` uses. Writes
  `<output>_difference.fits`, `<output>_scorr.fits` (significance in sigma)
  and `<output>_transients.csv`, with sky coordinates when a WCS is present.
  `--transient-threshold` sets the cut (default 5σ); the score is properly
  calibrated, so that is a real significance rather than an arbitrary number.
  Diagnostic only — it never alters the stack, and a failure can't cost you
  the output. The reference must be a **linear** stack (the main output FITS,
  `RAWSTACK=True`), exactly as for `--merge`: a post-processed one mismatches
  the flux scale and every star in the field would report as a transient, so
  it is refused with a message rather than compared. Where the warped
  reference has no coverage (a cross-night pair on an alt-az mount differs by
  field rotation, leaving empty corners) results are masked out and the log
  says what fraction of the frame the comparison covers — without that, stars
  in those corners came out as confident "brightenings" (6 false candidates
  on a synthetic 9° rotation, 0 with the mask). The registration residual fed
  to the astrometric term is now *measured* from the matched stars, with 0.3 px
  as a floor; it used to be a hard-coded 0.3 reported as a measurement.
- **Astrometric noise is propagated, not ignored.** `S_corr` includes source
  (Poisson) *and* astrometric noise. The latter is what makes this usable on
  real data: registration is never perfect, and a sub-pixel slip leaves a
  residual proportional to the local image gradient — largest at bright
  stars. Without that term every bright star in the frame reports as a
  high-significance transient.
- **`--bg-method physical`: an experimental sky background model from first
  principles.** Models the sky as a sum of components whose *spatial shapes
  are fixed by geometry* — scattered moonlight (Krisciunas & Schaefer 1991),
  van Rhijn airglow, zodiacal light, ground-source skyglow — leaving one
  **non-negative** amplitude per component free, so unlike a free-form
  surface it has nowhere to put a nebula. `--light-pollution-azimuth` aims
  the skyglow term. Ephemerides are closed-form rather than astropy, whose
  `AltAz` path needs the IERS tables the packaged app excludes; validated
  against astropy at **0.009° for the sun and 0.05° for the moon**.

  **Read this before using it.** On a real 1° deep-sky field the model does
  not work, and it now detects that and declines. Measured on a real Lagoon
  session: the zenith angle varies by only 0.94° across the whole frame and
  the azimuth by 1.5°, so every component map is essentially flat, the fit
  has nothing to grip, and subtracting it made the corner-to-corner gradient
  **worse** (67 → 111 ADU) where DBE removed 68% of it. Sweeping
  `--light-pollution-azimuth` through all 360° moved the residual by under
  0.01 ADU. This is structural, not a tuning problem: physical sky components
  vary on ten-degree scales, so a narrow field's gradient is dominated by
  *instrumental* effects — vignetting, amp glow, filter gradients — that a
  model of the sky cannot represent by construction. `remove_physical_sky`
  therefore measures whether it actually flattened the background and falls
  back to DBE when it did not. Expect it to earn its place only on wide
  fields; on typical deep-sky framing it will stand aside. The field-size
  gate runs *before* any geometry is built, so a telescope field is declined
  in effectively no time (it used to cost ~1 s and ~580 MB first), and the
  reason reported is the real one — too narrow a field, a failed fit, or a fit
  that did not help — rather than one sentence for all of them. Azimuth and
  helio-ecliptic longitude are interpolated on the circle, so a field
  straddling due north no longer gets a bogus 360° ramp; and a failed
  non-negative fit declines to DBE instead of silently substituting the
  unbounded fit described below as harmful.

  Two earlier claims are corrected by that testing. **DBE does not eat
  nebulosity** — it retained 99.5% of the Lagoon's signal; the session that
  motivated this work was damaged by the `sky_residual` *residual passes*, a
  different step, which `--auto` already skips for extended targets. And the
  "98% of a synthetic nebula preserved vs a blind surface that eats it" result
  holds only for a synthetic gradient *built from the model's own basis*; it
  does not generalise to real data.
- **Non-negativity is load-bearing.** Across a real field the component maps
  are nearly collinear, so an *unbounded* fit synthesises a bump from large
  cancelling coefficients and inverts a nebula (measured at −25% preservation,
  worse than doing nothing). Constraining every coefficient to ≥ 0 removes
  that freedom: a non-negative sum of monotonic ramps stays monotonic and
  cannot have an interior maximum.
- **Honest attribution.** The fitted coefficients would let the model report
  what a gradient was *made of*, but over a typical field the component maps
  differ by a few percent and the split between them is not identifiable
  (design-matrix condition number ~1e5–1e7) even though the removal is valid.
  Rather than print a confident-looking breakdown that means nothing, it says
  so and reports the condition number.
- **`--uncertainty-propagate`: error bars that survive post-processing.**
  Phase 3 already computes an exact per-pixel standard error for the linear
  stack (`--uncertainty-map`, the Gauss-Markov estimator's own
  `1/sqrt(sum 1/var)`), and Phase 4 then discarded it — every background
  extraction, denoise and deconvolution reshapes the noise field, so that map
  no longer describes the image you actually look at. This carries it through
  by pushing `K` noise realizations (`--uncertainty-realizations`, default 8)
  through the **unmodified** post-processing chain and measuring the per-pixel
  spread. Monte Carlo rather than analytic propagation deliberately: nine of
  the Phase 4 steps are nonlinear denoisers and four are iterative
  deconvolvers, several spatially adaptive, so no closed-form Jacobian exists
  for most of the chain — and this stays correct automatically when a new
  denoiser is added. Writes `<output>_sigma_final.fits` (propagated standard
  error) and `<output>_snr.fits` (per-pixel signal-to-noise above sky), and
  logs what fraction of the frame clears 3σ and 5σ. **Accuracy:** each
  realization carries √2× the real noise (the stack already holds ~σ; the
  realization adds another σ), so steps that estimate their parameters from
  the data denoise it slightly harder than the real image and the spread comes
  back a little low. Measured against this project's own `wavelet_denoise`
  across σ ∈ {1, 4, 12} and thresholds ∈ {2, 3, 5}: 0.93–1.03× the true
  output noise — a few percent, well inside the ~25% Monte Carlo error at the
  default K. A probe at half amplitude reports how noise-scale-dependent the
  chain actually was, and the log warns if it is strongly so. Holds a copy of
  the linear stack plus two float64 accumulators (~1.1 GB at 24 MP).
- **Clamped-pixel detection.** Pixels the chain pins to a constant (the sky
  pedestal lift and the non-negativity clips both do this) come back with
  exactly zero propagated sigma. Those are reported as *undefined* confidence
  (`NaN`), not near-infinite confidence, and the clamped fraction is logged
  separately — a large one means the chain is flattening the image rather
  than measuring it.
- **`--error-aware-stretch SIGMA`.** Sets the preview JPEG black point at the
  SIGMA-confidence contour, so anything the propagated error bars cannot
  separate from sky clips to black instead of being lifted into apparent
  structure — the classic over-stretch failure where amplified correlated
  noise reads as nebulosity. Requires `--uncertainty-propagate`.
- **`--auto` suggests optional features instead of silently skipping them.**
  After classifying a target it prints a "Suggested for this target (not
  enabled)" block for features that carry a real cost or need input it cannot
  invent: `--bg-method physical` (only for extended targets with a session
  solve + GPS **and** a field of at least 5°, since below that it declines),
  `--transient-detect` when `--merge` already supplies an earlier epoch, and
  `--uncertainty-propagate` when an uncertainty map exists. It only acts on
  things that are cheap and harmless: `--stack-method ivw` now also writes
  `<output>_sigma.fits` (cheap, not free — the sigma kernel measured ~0.135 s
  against 0.049 s for the plain combine — and it does add a file to the output
  directory, which the log line says).
- **A project icon and logo**, generated from code by `tools/make_icon.py`
  rather than committed as opaque binaries. `packaging/icon.ico` now carries
  six sizes (it lacked 64 and 128, which Windows uses for Alt-Tab), and the
  packaged app now bundles it so the *window* icon shows, not just the
  taskbar/Explorer one.

### Changed

- **Multi-night directories are no longer pooled into one stack by default.**
  Pooling every subfolder's lights was unconditional, on the reasoning that a
  multi-night session directory is the common case. It is — and that is
  exactly the case where pooling costs the most. On an alt-az mount the field
  rotates as the target tracks, so sessions at different hour angles are
  rotated relative to each other, and the common crop keeps only what *every*
  frame covers. Measured across five real Lagoon sessions: 26.8° of rotation,
  42% of the frame discarded. OriginStack now predicts that rotation from
  metadata alone (each session's `info.json` plus the first and last light
  header — free, and decided before any stacking starts) and stacks the
  sessions separately when it exceeds 3°, merging them with rotation
  awareness afterwards. The prediction reports *avoidable* rotation — the
  total spread minus the most any single session covers — because a session
  merely 15 minutes long already sweeps ~3.6° and would otherwise be advised
  to split away from itself. Explicit `--combine-sessions`, `--hierarchical`
  and `--mosaic` still win — including when they come from a saved `--config`
  file, which the first version silently overrode — and unreadable metadata
  keeps the old pooling behaviour rather than guessing, now *saying so*
  instead of pooling without a word. The prediction no longer depends on
  astropy's IERS tables (see Fixed), so a source checkout and the packaged
  app choose the same way. The `--combine-sessions` / `--hierarchical` help
  text, which the GUI shows, describes this instead of "the default".
- **Per-subfolder stacks are combined with rotation-aware registration.** The
  hierarchical combine registered each stack against the first with a pure
  (dy, dx) translation, which cannot represent rotation at all — so on the
  same alt-az data above it left stars smeared toward the corners, silently,
  since the shift search returns a plausible-looking number either way. It
  now routes through the same blind, rotation-agnostic star match `--merge`
  uses, weighting each session by its own `NFRAMES` so a deep session is not
  diluted by a shallow one, and taking the deepest stack as the reference
  grid rather than whichever subfolder sorted first. A failure now stops with
  the per-target stacks kept on disk and a pointer at `--merge`, instead of
  falling back to producing the smeared composite this replaces. The combined
  output now carries the *reference* stack's own integration time and dates
  plus `RAWSTACK=True`, so it can be fed into `--merge` or `--transient-detect`
  — previously it lost every aggregate and was not marked linear, silently.
  Choosing the reference grid reads header metadata rather than loading every
  stack's pixels to read one integer.
- **`--uncertainty-realizations` and `--transient-threshold` reject nonsense.**
  Fewer than 2 realizations has no spread to measure (it used to be clamped to
  2 without a word), and a threshold of 0 or below admits every pixel and
  reports the 500 noisiest as detections.
- **ZOGY is ~3.4× faster on the Origin's frame size.** The 1096-px axis is
  8 × 137, which drops pocketfft onto its slow Bluestein path; frames are now
  padded to an FFT-friendly size (which also moves the FFT's circular
  wraparound out into cropped padding) and intermediates are released as soon
  as they are consumed. `S_corr` is unchanged to 2e-5σ in the interior, and
  detection is a single pass rather than one full-frame scan per candidate.

### Fixed

- **`--auto` no longer carries one target's tuning into the next.** In a
  multi-target run every target shared one settings object. Most settings
  were unaffected, because the advisor recomputes each one per target — but
  `--skip-step` is *appended* to, guarded by "not already present", so once a
  nebula target added `sky_residual` every later target saw it there and left
  it alone. A globular cluster stacked from the same directory silently
  skipped its sky-residual correction because a different object wanted that,
  with no log line to say so. Each target is now advised from the settings
  you actually passed. The reset also removes attributes a target *created*
  (a measured photon-transfer gain, an originvision defect flag) — the same
  leak one layer further out, which would have handed a calibration-less
  target the previous target's gain.
- **The packaged app and a source checkout no longer stack the same directory
  differently.** `packaging/originstack.spec` strips astropy's IERS tables, but
  the new rotation prediction called `Time.sidereal_time("apparent")`, which
  needs them. In the exe it raised `FileNotFoundError`, a fail-soft `except`
  turned that into `None`, and the exe silently always pooled while a checkout
  split. Sidereal time is now closed-form (agrees with astropy to 0.0024°
  against a 3° threshold), and `altaz` falls back to it when astropy or its
  tables are missing — which is also why `--photometry`'s airmass term and
  `--fix-atmospheric-dispersion`'s zenith angle silently vanished in the exe.
  astropy is also told never to reach for the network mid-run.
- **`observing_geometry` handles Celestron Origin timestamps.** `astropy`'s
  `Time` rejects `2026-08-31T20:40:35-0700`, which is exactly what an Origin
  writes to `DATE-OBS` and `info.json`, so airmass, zenith angle and
  parallactic angle all returned `None`. `--photometry` silently lost its
  airmass extinction term (absorbed into the zero point — a real photometric
  error, not a missing nicety), so zero points may shift once it is applied.
  Offsets are converted to UTC, not stripped: discarding `-0700` is seven hours
  of Earth rotation.
- **Local contrast no longer carves a dark collar around bright stars.**
  Blurring at the enhancement scales smears a star's core outward, so just
  beyond the protected core the blurred luminance far exceeds the original and
  the enhancement subtracted real nebulosity: 6.1% mean darkening in an
  r = 8–22 px annulus on a real stack (14.2% worst). The detail source is now
  clipped at the 99th percentile — 0.5% / 1.8% — keeping ~81% of the contrast
  gain away from stars. **This changes every default output** (local contrast
  is on by default), so a re-stack will differ visibly around bright stars
  from an earlier one.
- **`--uncertainty-propagate` no longer overwrites real sidecars with noise.**
  The quieted realizations left `--aberration-report`, `--export-masks`,
  `--keep-intermediates` and the comet sidecars enabled, so each was rewritten
  once per realization under a swallowed stdout and the file left on disk was
  the *last noise realization*. `--denoise-strength-calibrate` is also now off
  during realizations (it was K × 9 extra full-image denoises).
- **`--transient-detect` catalogues get RA/Dec.** A bare `WCS(header)` on the
  `(3, H, W)` cube is 3-axis, still passes `has_celestial`, then fails on 2-D
  pixels — blanking every row of the one column that makes a candidate
  checkable against MPC/TNS/VSX. It is built with `naxis=2`, and a failed
  conversion is now announced instead of swallowed.

## [2.0.1] - 2026-09-15

### Changed

- **`--originvision` comet class is suppressed, not shape-gated.** The
  hand-tuned 8-connected-component blob shape gate (two val-set-tuned
  constants, maintained in both Rust and numpy) is gone; a top `comet`
  prediction is now simply demoted to the runner-up class, since the
  current checkpoint's comet head isn't trusted. `category_shape_gated`
  stays in the result dict (now meaning "comet was demoted").
- **`--originvision-timeout` / `--originvision-python` / `--originvision-script`
  removed.** They were inert no-ops left from the old subprocess scorer and
  guarded a flag spelling that only ever shipped in-process; passing them
  now errors instead of being silently ignored. `--originvision-model`,
  `--originvision-dir`, `--originvision-checkpoint` are unchanged.
- **`quality.compute_quality_metrics`** takes one `level={'full','quick','gate'}`
  argument instead of the `quick` / `gate_only` bool pair.
- **Smaller Windows bundle.** The PyInstaller spec now excludes two payloads
  nothing in the app reaches: `PIL.AvifImagePlugin` (the AVIF codec, ~7.5 MB
  `_avif.pyd` + libavif — previews are JPEG/PNG only) and `scipy.io`
  (MATLAB/WAV/NetCDF readers, ~2 MB). ~10 MB off the onedir, ~4 MiB off the
  distributed zip.

### Fixed

- **`--originvision` native inference releases the GIL** (`py.allow_threads`)
  around preprocessing + the `tract` forward pass, so `--originvision-workers`
  / `--originvision-score-all` actually parallelise on the native backend.
- **A malformed `--originvision-model` can no longer abort a run.** A panic
  inside `tract`'s parser is caught in the kernel and re-raised as a normal
  `RuntimeError` (previously a `pyo3_runtime.PanicException`, a
  `BaseException` that slipped past the advisory-path error handling), and a
  zero-dimension input array is rejected cleanly.
- **`--originvision` native and onnxruntime backends now agree** on a model
  whose graph-output count doesn't match its `head_order` metadata — both
  reject it (the native path previously truncated silently).
- **Collection quality sweep (`--quality-sweep`)** drops `quality_gate`'s
  absolute `hard_limit` stage for OSC frames scored via the half-resolution
  Bayer proxy (2×2 averaging shifts SNR/contrast/dynamic-range off the
  cutoff scale); the folder-relative stages still run, and unreadable frames
  are flagged directly.
- The native `astro_native` crate now commits its `Cargo.lock`, and CI's new
  `native` job builds the crate so the native-kernel parity suites
  (`tests/test_native.py`, native-vs-onnxruntime originvision parity) run on
  every push instead of only on a developer machine.

## [2.0.0] - 2026-09-07

### Breaking

- **`--astrollm*` → `--originvision*`.** The upstream model project renamed
  itself (`astrollm` → `originvision`), and OriginStack follows: every
  `--astrollm`, `--astrollm-score-all`, `--astrollm-model` etc. is now
  `--originvision*`, the `ASTROLLM_DIR` env var is `ORIGINVISION_DIR`, and
  `FrameInfo.metrics['astrollm']` is `['originvision']`. **No aliases** —
  a command line still passing `--astrollm` will error. `--astrollm-python`
  / `--astrollm-script` / `--astrollm-timeout` were already inert after the
  scorer moved in-process and are removed entirely.
- **Star removal is opt-in.** The `<output>_starless.fits` sidecar
  surprised users who never asked for it. It is **off by default** now;
  `--remove-stars` enables it. `--no-remove-stars` is kept as a hidden
  no-op so existing command lines don't error. `--auto` no longer turns it
  on for any target type. The main output (with stars) is unaffected
  either way.

### Added

- **`--originvision` inference runs fully in-process in Rust.** The new
  `astro_native.originvision_score` kernel does the whole path —
  preprocessing (percentile stretch, resize/centre-crop, comet shape-gate)
  plus the ONNX forward pass, via the pure-Rust `tract` runtime — with **no
  Python ONNX dependency and no extra DLL**. A source checkout without
  `ext/astro_native/` built falls back to a Python `onnxruntime` path;
  `onnxruntime` is no longer bundled in the packaged app. The exported
  model ships inside the package at `src/data/originvision.onnx`.
- **`--originvision-model PATH`** overrides the bundled model (e.g. to test
  a newer checkpoint). The bundled model is now "v4" — a from-scratch,
  no-SSL 7-task run (best-by-category checkpoint, epoch 15). vs the
  previous model it matches or beats on category, reject-recall and
  quality; it is ~0.07 lower on exposure-class accuracy.
- **`--photometry`: absolute aperture photometry on the linear stack.**
  Detects stars, cone-searches Gaia DR3 around the field (via the header
  WCS — a Celestron Origin `info.json` session solve or `--plate-solve`),
  cross-matches, and does per-channel **partial-pixel** circular-aperture
  photometry (supersampled aperture edge + robust sky annulus). Fits a
  robust per-channel photometric zero point
  `m_cal = m_inst - k·X + ZP + CT·(BP-RP - ref)` against Gaia G/BP/RP
  (RP→R, G→G, BP→B — a coarse OSC mapping, not a filter-matched
  transform), with an airmass term `X` from the site GPS + observation
  time in `info.json` when present (otherwise extinction folds into the
  zero point). Writes `<output>_photometry.csv` (per-star RA/Dec,
  flux/mag/mag-err/SNR per channel, saturation flag) and
  `MAGZP_R/G/B` / `MAGZPE_R/G/B` / `MAGCT_R/G/B` / `PHOTGAIN` header
  keywords. Flags: `--photometry-color-terms` (fit the per-channel colour
  term instead of a plain median), `--photometry-extinction-k` (override
  the nominal `k` = R 0.09 / G 0.15 / B 0.23 mag/airmass),
  `--photometry-gain` (electrons/ADU for the Poisson error term).
- **`--photometry-timeseries`: per-frame differential light curves.**
  Runs a separate pass over the registered subs (right after Phase 3),
  aperture-photometering a fixed Gaia star list on every frame and
  ensemble-differential-calibrating a per-frame zero point (removes
  transparency / airmass drift). Writes `<output>_lightcurves.csv` (one
  row per frame × star — MJD, airmass, per-channel mag/mag-err) and
  `<output>_lightcurve_stats.csv` (per star — mean, rms, MAD, reduced χ²
  vs a constant, and a `variable` flag). `--photometry-target "RA,DEC"` or
  `"px:X,Y"` marks and reports one star. Needs a session `info.json` WCS
  (`--plate-solve` runs too late for per-frame work); differential only,
  no absolute zero point.
- **Photon-transfer gain / read-noise from raw calibration frames.** When
  `--photometry`/`--photometry-timeseries` is set and no `--photometry-gain`
  is given, a Janesick two-frame difference over ≥2 bias + ≥2 flat frames
  estimates the sensor gain (e-/ADU) and read noise (e-), feeding a real
  Poisson term into the per-star photometric errors.
- **Quality-sweep score cache.** `--quality-sweep` writes a versioned
  `.sweepcache.json` at the sweep root, keyed by each frame's mtime+size,
  so re-sweeps of a mostly-unchanged collection only re-score new or
  changed frames. `--sweep-no-cache` ignores and does not write it.

### Changed

- **`--auto` now skips the sky-residual correction passes for emission and
  reflection nebulae too, not just galaxies.** `remove_sky_residual`'s
  mesh background fit reads a frame-filling nebula as elevated background
  and subtracts through it (confirmed on a real Lagoon Nebula session —
  the passes removed over half the nebulosity). DBE's own protected pass
  already does the main background-flattening job for these targets. Small
  nebulae on empty sky (low emission/reflection blend weight) keep the
  step. Override either way with an explicit `--skip-step`.
- **`--fix-atmospheric-dispersion` now auto-derives `--plate-scale` and
  `--zenith-angle`** (from the header WCS, and from the `info.json` GPS +
  observation time) when they are not given. `--parallactic-angle` stays
  required — a wrong value shifts colour channels the wrong way and
  mapping it onto the detector needs the image north angle.
- **Desktop app layout.** The GHS-slider **STRETCH** panel is removed
  (`ui_events.restretch` / the preview's `replace_pixels` stay as
  API). RECENT FRAMES moves next to the preview on the right, so the whole
  left column below the pipeline bar is the log. Form field labels are now
  human ("Light frames", "Stack method", …) instead of the raw `--flag`
  text, with the flag name in the hover tooltip. Previews and the
  thumbnail ring clear at the start of each new run.
- **`psutil` is an optional dependency now, not a core one.** Every use is
  already `try/except`-guarded with a fixed fallback; installing it lets
  the pipeline size workers and memmaps to real free RAM.

### Internal

- **`astro_native` 0.18.0 → 0.21.0.** New kernels: `originvision_score`
  (full `--originvision` inference via `tract`), `fit_psf_moffat2d_native`
  / `fit_psf_gauss2d_native` (2D star-profile PSF fits — removes scipy
  `curve_fit`'s per-iteration Python callback, ~4× on a 30-star PSF
  estimate), `aperture_photometry_batch` (partial-pixel aperture
  photometry for N centres at once, ~150× at time-series scale). Release
  profile `panic = "abort"` → `"unwind"` so a malformed
  `--originvision-model` raises a Python exception instead of aborting the
  process; `lto` `true` → `"thin"` (tract's ~120-crate dep tree made fat
  LTO builds punishing).
- **`vendor/astrollm/` → `vendor/originvision/`** — an upstream provenance
  snapshot only, not on the runtime path.
- **Refactor: shared photometry primitives.** New `src/photometry_core.py`
  (aperture-photometry kernel + dispatcher, WCS→pixel projection, field
  centre/radius) and `src/observing_geometry.py` (alt/az, airmass, zenith
  & parallactic angle from lat/long + RA/Dec + UTC). `color_calibrate` and
  `photometric_calibration`'s per-star aperture loops are now thin
  wrappers over the shared native kernel.
- **`postprocess_stack` hardening.** A failure in the star-removal /
  starless-sidecar block can no longer abort the output stage and leave an
  orphan `_starless.fits` with no main output — it is now a warning.
- **Dependency trim.** `onnxruntime` is no longer installed by
  `build_windows.ps1` or collected into the packaged app.

## [1.0.0] - 2026-08-21

### Changed

- **Desktop app rewritten as a native window.** `python desktop_app.py` (and
  the packaged `OriginStack.exe`) is now a genuine `tkinter` window (stdlib)
  instead of a `pywebview`-wrapped local HTTP dashboard. No more Microsoft
  Edge WebView2 Runtime dependency — one fewer thing that can be missing on
  an end user's machine. The Setup form, live progress/log, and preview
  panel (zoom/pan, live re-stretch, before/after wipe-slider compare,
  per-frame thumbnail ring) all carry over with the same functionality.
- The standalone `--web-view` CLI flag (browser-tab dashboard) is removed;
  the desktop app is now the only GUI surface. The CLI itself is unchanged.
- **`--originvision` no longer scores every accepted light frame by default.**
  It now samples 3 frames (fast, ~8s each) to feed the target-classification
  prior and a defect-nudge, same as before but bounded in time regardless of
  session size. Full per-frame scoring is still available, opt-in, via the
  new `--originvision-score-all` flag. `--originvision-score-all` alone (without
  `--originvision`) is a no-op and now warns at startup.

### Internal

- `src/webview.py`'s HTTP/SSE transport is gone. Its state/data logic (log
  buffer, phase/progress, named preview slots, per-frame thumbnail ring,
  on-demand re-stretch) moved to `src/ui_events.py`, polled in-process by
  the tkinter window instead of pushed over a socket.
- `src/webview_control.py` renamed to `src/desktop_control.py` (schema
  introspection + `RunManager` are unchanged; only the name, since
  "webview" no longer describes anything in this codebase).
- `packaging/originstack.spec` bundles `tkinter` instead of excluding it;
  drops the `pywebview`/`pythonnet`/`clr_loader` PyInstaller hooks.
  `packaging/verify_build.ps1` proves the packaged build works via a window
  appearing + a startup log line (native-kernel check) and a new
  `--verify-headless` desktop-app flag (multiprocessing regression check),
  replacing the old HTTP-endpoint polling.
- **Six new native (Rust) kernels** (`ext/astro_native` 0.17.0 → 0.18.0),
  closing out the remaining Python-loop hot paths identified by a full
  profiling pass: `fit_moffat_native` (saturated-star repair's Moffat wing
  fit — removes scipy `curve_fit`'s per-iteration Python callback, 39x on a
  single fit), `mesh_median_grid` (background-extraction mesh median, on
  the default pipeline, 34x), `local_normalize_grid`
  (`--local-normalize`'s per-frame coarse background grid, 8x),
  `stamp_star_disks` (star-removal mask, on by default, 50x on a
  4000-star field), `bresenham_line_native` (`--trail-reject`'s line
  rasterization, 163x), and `radial_bin_median` (`--comet-mode`'s radial
  profile, 39x). Every kernel keeps its original numpy/scipy path as an
  automatic fallback when the native extension isn't built; see
  `CLAUDE.md`'s "Native (Rust) acceleration" section for kernel-by-kernel
  detail and `tests/test_native.py` for parity tests.

## Earlier development

Versions prior to 1.0.0 (`v0.1.0` – `v0.9.0`) predate this changelog; see
the [GitHub Releases](https://github.com/hd152/originstack/releases) page
and `git log` for that history.
