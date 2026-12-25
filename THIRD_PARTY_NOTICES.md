# Third-Party Notices

OriginStack itself is licensed under the GNU General Public License v3.0 or later (see
[LICENSE](LICENSE)); every dependency below is under a license compatible with it, except the
ad libraries of the [Android app](#android-app--ads). This
file lists the third-party software it depends on, so users and redistributors know
what else they're pulling in and under what terms. It's generated from the packages
declared in [requirements.txt](requirements.txt), [requirements-gpu.txt](requirements-gpu.txt),
and [ext/astro_native/Cargo.toml](ext/astro_native/Cargo.toml) as of 2026-12 — consult
each project's own distribution for the authoritative license text; this is a summary,
not a substitute for it.

## Python — required runtime dependencies

| Package | License |
|---|---|
| [NumPy](https://numpy.org/) | BSD-3-Clause |
| [SciPy](https://scipy.org/) | BSD-3-Clause |
| [Pillow](https://python-pillow.github.io/) | MIT-CMU (the historical "PIL Software License") |
| [PySide6_Essentials and shiboken6](https://doc.qt.io/qtforpython-6/) (Qt for Python; the desktop app's window, not needed by the command line) | LGPL-3.0-only, GPL-2.0-only or GPL-3.0-only (also sold under a commercial license) |

## Python — optional runtime dependencies

Each is only imported if installed; every feature that uses one degrades gracefully
without it (see `CLAUDE.md`'s "Optional dependencies" section).

| Package | Used for | License |
|---|---|---|
| [psutil](https://github.com/giampaolo/psutil) | Sizing workers and arrays to the free memory | BSD-3-Clause |
| [certifi](https://github.com/certifi/python-certifi) | CA certificates for the catalogue lookups | MPL-2.0 |
| [rawpy](https://github.com/letmaik/rawpy) | Camera RAW input (`src/io_raw.py`) | MIT (wraps [LibRaw](https://www.libraw.org/), dual LGPL-2.1 / CDDL-1.0 — rawpy's own docs note its GPL2/GPL3 demosaic packs are deliberately excluded as GPL-incompatible with MIT) |
| [tifffile](https://www.cgohlke.com/) | TIFF input/output (`src/io_tiff.py`, `--export tiff`) | BSD-3-Clause |
| [PyAV](https://github.com/PyAV-Org/PyAV) (`av`) | MP4, MOV and compressed AVI video (`src/io_video.py`) | BSD-3-Clause. Its wheels carry [FFmpeg](https://ffmpeg.org/) built as GPL-3.0-or-later, with libx264 and libx265 (GPL-2.0-or-later), dav1d, libvpx, SVT-AV1, Opus and other libraries under permissive or LGPL licenses. Source and build recipe: [pyav-ffmpeg](https://github.com/PyAV-Org/pyav-ffmpeg) |
| [CuPy](https://cupy.dev/) | GPU acceleration (`--use-gpu`) | MIT |

## Android app — ads

| Package | Used for | License |
|---|---|---|
| [Google Mobile Ads SDK and User Messaging Platform](https://developers.google.com/admob/android/quick-start) | The banner in the Android app and its consent form (`android/app/src/main/java/site/originstack/app/Ads.kt`) | Proprietary ([Android SDK licence](https://developer.android.com/studio/terms), [AdMob terms](https://support.google.com/admob/answer/2753860)): not free software and not GPL-compatible. The [README](https://github.com/hd152/originstack#license) gives the additional permission (GPL section 7) that lets the app be passed on with them. No other version of OriginStack contains them |

## Rust — native extension build dependencies

[ext/astro_native/](ext/astro_native/) (the optional `astro_native` PyO3 module — see
CLAUDE.md's "Native (Rust) build") is built from a transitive closure of
**about 125 crates** over all platforms (`cargo metadata`, 2026-12), most of them behind the
default `gpu` feature; **about 35** without it. Every one is permissive — no copyleft,
nothing non-commercial. License breakdown:

| License class | Count |
|---|---|
| `MIT OR Apache-2.0` (and spelling variants like `MIT/Apache-2.0`) | 94 |
| `MIT` only | 12 |
| triple-licensed with `Zlib` or `BSD-2-Clause` as one option (always also MIT or Apache-2.0) | 11 |
| `Apache-2.0` only, or `Apache-2.0 WITH LLVM-exception` | 3 |
| `BSD-2-Clause` (the Rust `numpy` bridge) | 1 |
| `(MIT OR Apache-2.0) AND Unicode-3.0` (`unicode-ident`) | 1 |
| `MIT AND (MIT OR Apache-2.0)` (`libm`) | 1 |
| `Zlib` (`foldhash`) | 1 |
| `ISC` (`libloading`) | 1 |

Notable families in that closure:

- **pyo3 / pyo3-ffi / pyo3-macros / numpy / ndarray / rayon / crossbeam** — the
  Python-binding and array/parallelism layer. MIT OR Apache-2.0 (numpy: BSD-2-Clause).
- **wgpu / wgpu-core / wgpu-hal / naga** — GPU compute for `--gpu-coadd`. MIT OR Apache-2.0.

The packaged apps contain the compiled `astro_native` module. The Python source does not: build
it yourself (`maturin develop --release` or `maturin build --release`, see CLAUDE.md), or run
the numpy fallbacks, which have no Rust dependency.

## Website fonts (served with the project website, `docs/fonts/`)

| Font | Used for | License |
|---|---|---|
| [Bricolage Grotesque](https://github.com/ateliertriay/bricolage) | Headings and labels on the website | SIL Open Font License 1.1 ([docs/fonts/OFL-bricolagegrotesque.txt](docs/fonts/OFL-bricolagegrotesque.txt)) |
| [Source Serif 4](https://github.com/adobe-fonts/source-serif) | Body text on the website | SIL Open Font License 1.1 ([docs/fonts/OFL-sourceserif4.txt](docs/fonts/OFL-sourceserif4.txt)) |

Self-hosted copies of the Latin and Latin Extended subsets Google Fonts serves; not part of the application.

## Validation-only (not distributed, not a runtime dependency)

| Package | Used for | License |
|---|---|---|
| [colour-demosaicing](https://github.com/colour-science/colour-demosaicing) | Reference implementation cross-checked in `tests/test_debayer_malvar.py` and `tests/test_debayer_menon2007.py` (bit-exact parity tests, skipped if not installed) | BSD-3-Clause |
| [Astropy](https://www.astropy.org/) | Reference for the FITS, sky-coordinate, period-search and time code (`requirements-dev.txt`) | BSD-3-Clause |

These packages are never imported by any code path a user actually runs — they exist
only so the test suite can validate this codebase's own implementations against an
independent reference. They are not required to install or run OriginStack.
