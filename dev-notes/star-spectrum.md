# Star spectra from grating frames

`originstack.py spectrum` (`src/spectrum.py`, `src/spectrum_cli.py`) and *File > Star spectrum…* in the desktop app
(`src/qt_app/spectrum_dialog.py`), merged 2026-12-24 (PR #574). Experimental: no raw frames from a real grating yet.

```bash
python originstack.py spectrum -d vega_frames/ -o vega.fits
python originstack.py spectrum -d arcturus_frames/ -o arcturus.fits --reference vega.fits
python tools/simulate_spectrum.py OUT_DIR --star A|K      # frames with the truth known
```

## Why it is not a phase of the stacker

- The grating sits in front of the whole lens, so the dispersion is large and the star itself (the zero order, which
  other programs measure wavelengths from) is usually outside the frame.
- The grating turns with the tube and the sky does not, so on an alt-az scope the spectrum keeps its direction on the
  sensor while the field stars turn. A stack aligned on the stars smears it.

So each frame is measured by itself, from the raw Bayer samples (no debayer, no warp), and the measured curves are
aligned in one dimension along the streak and averaged.

## Wavelengths

`spectrum_cli.choose_calibration`, first that applies: `--line` (by hand; Hartmann's formula with `--prism`),
`--reference` (a calibration star of the same night, matched by B/G and R/G, which depend on the sensor and not on the
star), the hydrogen lines of a hot star, else a rough scale from the colour crossovers, labelled as rough.

`calibrate_lines` refuses rather than guesses: a wrong scale looks as good as a right one. Measure again before
changing any of its rules.

| Simulated stars | Result |
|---|---|
| Cool stars, first version | wrong scale accepted for 106 of 300 |
| Cool stars, with the veto rules | 2 of 1,200 |
| Hot stars, with the veto rules | 233 of 300 right, 6 off by 1.0-1.3 nm, 61 refused |

One unexplained deep dip is allowed when all four strong lines are in place: without that exception the real Vega
picture was refused.

## What was measured

- Simulated frames: mean wavelength error below 0.1 nm, flux ratio 1.00, error bars right to about 10% (z 1.0-1.1),
  frame shifts within 0.08 px.
- The only real data: Robert Vanderbei's published picture of Vega (Seestar S30 Pro, Star Analyser 200), a processed
  JPEG. Four hydrogen lines agree to 0.05 nm; it warns that 54% of the spectrum is overexposed.
- The rough scale was up to 23 nm off, at the red end of one simulation.

## Mistakes that cost time

- A field star on the streak can take over the frame alignment (seen at 36 degrees). Spikes are masked, the search
  stays near the shift the colours give, and stretches that disagree are masked iteratively.
- Error bars were 4x too large for a streak along the pixel rows until the sandwich variance.
- The frame scale is a median ratio: least squares let one crossing star set it.
- An earlier result saved among the frames was read as a frame; files with `NAXIS = 1` are skipped.

## Open

- Raw frames from a real grating, from any camera. Until then the window, the command's help and the website say
  experimental. The colour crossovers (`CROSS_BG`, `CROSS_GR`) come from the one Vega picture (IMX585).
- Naming lines by clicking on the chart, which prisms need; now `--line` on the command line only.
- Flats and flux calibration.
