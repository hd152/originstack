# Planetary test data

Real lucky-imaging captures used to test `planetary.py` (`--planetary-align`, `--planetary-surface`,
`--video-bayer`). The files stay off the repository: none of them is cleared for redistribution.

## BiggSky Quick Start sample pack (David Richards)

**Credit:** data courtesy of David Richards ([AstroBin: turfpit](https://www.astrobin.com/users/turfpit/)),
from the BiggSky Quick Start sample pack
([BiggSky quick start page](https://biggsky.com/learn/quick-start-lunar-planetary-processing/)).
The page's only condition is credit "in any use of the images or of derivative work". So every image,
stack, comparison, figure or test result published from these files (docs, gallery, release notes,
papers, forum posts, share cards) carries the line **"Data: David Richards"**. No other licence is
stated: don't commit the files, upload them to Zenodo or bundle them with a release.

Downloaded by the maintainer on 2026-12-23. Contents as the page lists them (all Celestron C8 SCT, SER):

| Folder | Target | Camera | Format, frames |
|---|---|---|---|
| `Lunar_Single` | Moon, Plato region | QHY5LII-M, IR685 | MONO8 1024x768, 2000 |
| `Lunar_multiple` | Moon, Aristoteles and Eudoxus (2 overlapping files) | Altair 183M, IR685 | MONO8 1920x1200, 500 each |
| `Lunar_One-Shot-Colour` | Moon, Endymion, Atlas, Hercules (cropped) | Altair 183C | RAW8 1024x768, 2000 |
| `Planetary_single` | Jupiter, 2x Barlow | ZWO ASI120MC | RAW8 640x480, 2000 |
| `Planetary_multiple` | Jupiter (2 files) | ZWO ASI120MC | RAW8 640x480, 2000 each |
| `Planetary_Saturn` | Saturn | Skyris 236M, UV/IR cut | MONO8 640x480, 5000 |

The page says the files were cut from longer captures and are of lower quality than the originals. The files as
downloaded hold 500 frames each (Saturn and the colour Moon 1000), and `Planetary_single` is cropped to 370x358.

### First run, 2026-12-25

All eight files stack without errors (multi-point, 25% kept), Moon files as a surface without being told.

- **Specks on `Planetary_single`.** The ASI120MC has hundreds of weak pixels (685 of the 26,000 on the disk read more
  than 5% low) and Jupiter drifted too little to average them out. `planetary.find_bad_pixels` splits the frames
  by where the target sat and keeps the pixels that are off the same way in both halves. Specks darker than 1.5% on
  the disk went from 391 to 127, and detail of 1.5-5 px kept 99.5% of its strength.
- Judging a pixel only against others of its brightness gave false hits on the Moon: 863 on one file of
  `Lunar_multiple`, 1556 on the colour one, from craters that landed on one pixel in both halves. Judged against its
  9x9 surroundings too, both give 0. `Lunar_single` gives 329: the ones looked at lie evenly over the frame, black sky
  included, and read equally low wherever the Moon was. The two `Planetary_multiple` files, one camera, give 623
  and 615, of which 493 are the same pixels.
- **`find_planet` lost disks over 44-55% of the frame**: the median spread it took for noise was then the disk's own.
  It dropped 86 of 500 frames of the clip below.
- **MP4.** `Planetary_single` and 400 frames of the colour Moon were encoded as H.264 4:2:0 (gamma 1/2.2, CRF 20) and
  stacked. The Moon's detail at 0.7-1.4 / 1.4-2.8 / 2.8-5.6 px correlates 0.95 / 0.98 / 0.99 with the SER stack,
  Jupiter's 0.38 / 0.92 / 0.99. Still no file recorded as MP4 by a camera.
- The *Sharpening* slider from 0 to 4 was looked at on `Lunar_single`: 1.5 looks natural, 4 is strong but clips only
  0.8% to white. Not compared with RegiStax.
