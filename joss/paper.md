---
title: 'OriginStack: automatic, flux-preserving stacking of smart-telescope sessions'
tags:
  - Python
  - Rust
  - astronomy
  - astrophotography
  - image stacking
  - photometry
  - smart telescopes
authors:
  - name: Tom Davenport
    affiliation: 1
affiliations:
  - name: Independent Researcher, United States
    index: 1
date: 13 December 2026
bibliography: paper.bib
---

# Summary

Smart telescopes are small, fully automatic telescopes that point themselves, take hundreds of short
exposures of one target and combine ("stack") them into a picture on board. Their raw exposures hold
more than the on-board picture shows, but getting it out takes calibration, alignment and combination
choices that most owners are not equipped to make. OriginStack is a pipeline that does this without
user input. Given a folder of raw sub-exposures and calibration frames, it produces a calibrated linear
stack for measurement and a finished colour image for viewing, and from the same run it can measure
star brightnesses against Gaia, build light curves and write reports in formats that variable-star and
minor-planet observers submit to. It was written for the Celestron Origin and also reads ZWO Seestar
and DWARF mini sessions and data from any one-shot colour camera. It runs as a command-line tool and as
a desktop application on Windows, macOS and Linux.

# Statement of need

Smart telescopes are used for public engagement and citizen science [@marchis2020], exoplanet transit
timing [@peluso2023], and published raw-image datasets [@parisot2023]. Each of these uses needs a stack
whose flux and noise can be trusted, and the on-board result does not provide one: the Origin, for
example, saves a stretched, mid-grey TIFF beside its raw FITS frames. Re-stacking the raw frames
recovers depth and sharpness, but the instruments have quirks that a general tool cannot know about.
On the Origin, the header gain is about 4.5 times too high, so photometric errors computed from it are
wrong by a factor of about two; the flat field is a single pre-averaged library master; and
firmware-scaled darks added up to 100,000 ADU of spurious signal to some sessions.

OriginStack is for owners of these telescopes who want either a better picture or a measurement,
and for researchers and teachers who use smart-telescope data and need a reproducible reduction. It
reads each instrument's own metadata, replaces what is known to be wrong with values measured from the
data (gain by photon transfer [@janesick2007] on consecutive frames, dark scale per session), and
chooses every setting from the session itself. Its central product is the linear stack, written as a
FITS file that records the frames and exposure it holds; photometry, colour calibration and difference
imaging run only on that file, and never on the processed picture.

# State of the field

Amateur deep-sky data are usually stacked with Siril [@siril2024], DeepSkyStacker [@dss], PixInsight
[@pixinsight] or Astro Pixel Processor [@app]. All four are general tools: they leave instrument-specific
choices (which dark to use, how to treat a single master flat, which gain to trust) to the user and
combine frames with one scalar weight each. Professional survey pipelines such as that of the Dark
Energy Survey [@morganson2018] follow the pattern OriginStack adopts, calibrating against measured
detector properties and keeping a linear product for measurement, but they are built around one
survey's cameras and infrastructure.

OriginStack was built as a separate program rather than as a contribution to an existing one because
its defining choices cut across the whole chain. Automatic settings depend on instrument metadata read
at load time; the default combine, proper coaddition [@zackay2017], weights each frame in Fourier space
by its point-spread function and noise rather than by one scalar, and so changes the stacking step's
inputs and outputs; and every scientific product assumes a linear stack with a measured noise model.
Siril, the closest open-source tool, serves as the reference for comparisons: on three benchmark
sessions, stars measured in both stacks were 2 to 11% narrower in OriginStack's (version 2.30.0).

# Software design

The pipeline runs in four phases: per-frame calibration, demosaicing and quality measurement;
registration; combination; and post-processing of the picture. The linear stack sits between the third
and fourth phases, and the fourth never writes to it, so the picture can be redone from the stack in
seconds while measurements keep seeing unprocessed flux.

Smart-telescope frames are short, unguided and rotate in the field on an alt-azimuth mount.
Registration matches stars with seeded RANSAC, rejects implausible transforms, and rescues frames a
translation-only seed misaligns with a blind star-pattern match [@lang2010]. Drizzle
[@fruchter2002] is available for undersampled data.

Sessions of several hundred 6-megapixel colour frames do not fit in a laptop's memory. A frame store
decides per session whether the frames fit in RAM and otherwise keeps them in memory-mapped temporary
files; the aligned frames are stored as 16-bit floats with a per-frame offset and scale. Output is
bit-identical whichever placement is chosen, which a test enforces through a real multi-process run. A
531-frame session peaks at about 9 GB, and a 300-frame session completes on a 16 GB laptop.

The code is Python on NumPy [@harris2020], SciPy [@virtanen2020] and Astropy
[@astropy2013; @astropy2018; @astropy2022]. Performance-critical kernels are written in Rust and
exposed through PyO3 [@pyo3]; the Rust module is optional, and each of its roughly one hundred
functions has a NumPy implementation and a test requiring the two to agree bit for bit (or within a
stated tolerance where identity is impossible). Post-processing includes a Noise2Noise [@lehtinen2018]
denoiser and a deconvolution network trained against Pan-STARRS images [@chambers2016; @flewelling2020].
A run's settings, including those chosen automatically, are saved beside the output so it can be
repeated.

Development is driven by measurement. Fifteen sample sessions, one per target class, are published on
Zenodo under CC BY 4.0 and serve as a regression corpus; quality is scored on stars measured in both
of two stacks, and by Fourier ring correlation [@nieuwenhuizen2013] between independent half-stacks.
Approaches that measured worse are recorded with their numbers in the repository's development notes.

# Research impact statement

OriginStack turns smart-telescope sessions into data that can be used for measurement. It calibrates
aperture photometry against Gaia DR3 [@gaia2016; @gaia2023], builds differential light curves whose
error bars come from a noise model measured on the session (with it, the median reduced $\chi^2$ of
constant stars on one session fell from 3.97 to 1.49), runs proper image subtraction [@zackay2016] to
find transients, and writes variable-star reports in the AAVSO Extended File Format [@aavsoext] and
draft minor-planet astrometry in the Minor Planet Center's ADES format [@ades]. The fifteen-session
sample corpus gives other developers and researchers real, calibrated smart-telescope data to test
against. The software has had 21 public releases, each with builds for Windows, macOS and Linux, and its
documentation site (https://originstack.site) explains the processing steps for users. A longer technical description, with the
measurements behind each design decision and the approaches that were rejected, is available as a
technical note [@originstack_preprint].

# AI usage disclosure

Generative AI was used throughout this project. Claude models from Anthropic (Claude Opus 4.6, 4.8, 5
and 5.5; Claude Sonnet 4.6, 5 and 5.5; and Claude Fable 5), working through Claude Code, wrote much of
the source code, tests and documentation under the author's direction: 849 of the 977 non-merge commits
on the main branch, as of 13 December 2026, list a Claude model as co-author. Claude also drafted this
paper from the project's technical note and checked its references against Crossref and arXiv. The
author directed the work, chose and reviewed the changes, and validated them through the test suite,
the sample-session corpus and comparisons with Siril; the author reviewed and edited this paper and
takes responsibility for its content.

# Acknowledgements

No funding was received for this work, and the author has no competing interests. This work has made
use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia),
processed by the Gaia Data Processing and Analysis Consortium (DPAC,
https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by
national institutions, in particular the institutions participating in the Gaia Multilateral
Agreement. The Pan-STARRS1 Surveys (PS1) and the PS1 public science archive have been made possible
through contributions by the Institute for Astronomy, the University of Hawaii, the Pan-STARRS Project
Office, the Max-Planck Society and its participating institutes, the Max Planck Institute for
Astronomy, Heidelberg and the Max Planck Institute for Extraterrestrial Physics, Garching, The Johns
Hopkins University, Durham University, the University of Edinburgh, the Queen's University Belfast, the
Harvard-Smithsonian Center for Astrophysics, the Las Cumbres Observatory Global Telescope Network
Incorporated, the National Central University of Taiwan, the Space Telescope Science Institute, the
National Aeronautics and Space Administration under Grant No. NNX08AR22G issued through the Planetary
Science Division of the NASA Science Mission Directorate, the National Science Foundation Grant No.
AST-1238877, the University of Maryland, Eotvos Lorand University (ELTE), the Los Alamos National
Laboratory, and the Gordon and Betty Moore Foundation. This research has made use of the SIMBAD
database, operated at CDS, Strasbourg, France [@wenger2000]. The software also queries online services
at run time, among them CDS hips2fits and SkyBoT; results that rely on them should acknowledge them as
their providers request.

# References
