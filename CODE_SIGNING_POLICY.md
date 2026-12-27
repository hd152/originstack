# Code signing policy

OriginStack's releases are **not code-signed** with a publicly trusted certificate. The project
does not use SignPath or any other signing service.

What this means for each download on the
[GitHub releases](https://github.com/hd152/originstack/releases) page, all built by
[`.github/workflows/release.yml`](.github/workflows/release.yml) from the tagged source:

- **Windows** (`OriginStack-*-setup.exe`, the portable exe and the zip): unsigned. Windows
  SmartScreen and some antivirus engines may warn on first run. A `.sha256` checksum is attached
  to each file in releases after 2.32.0.
- **macOS** (`.app` zip): ad-hoc signed by PyInstaller only, not signed with a Developer ID or
  notarized, so Gatekeeper blocks the first launch. A `.sha256` checksum is attached.
- **Linux** (tarball): unsigned; a `.sha256` checksum is attached.
- **Microsoft Store** (MSIX), where offered: signed by Microsoft when the Store publishes it.

Download OriginStack only from this repository's releases page (or the Microsoft Store); every
release is built from its tag by CI. See [`packaging/README.md`](packaging/README.md) for how the
packages are built.

## Privacy

OriginStack is a local command-line/desktop pipeline. It does not run as a server and does not
collect telemetry. It makes outbound network requests **only** in the specific cases below, each
of which can be turned off entirely with `--offline` (a checkbox in the desktop app; the app's
update check at launch is turned off with `ORIGINSTACK_NO_UPDATE_CHECK`):

| What | When | What is sent |
|------|------|--------------|
| SIMBAD / CDS Sesame lookup of the target | Normal run, when the object name isn't in the built-in table | The name string only |
| astrometry.net | `--plate-solve` (astrometry.net mode) | The stacked image, to solve its position (needs your own API key) |
| Gaia (DR3 and DR4) / VizieR / SIMBAD catalogues | Colour calibration and correcting the stack's sky position on a normal run; `--plate-solve` (built-in solver), `--photometry`, `--photometry-timeseries`, `--annotate`, `--remove-stars-method nn` | Sky coordinates of the field only |
| IMCCE SkyBoT, CDS hips2fits, Pan-STARRS (STScI) | `--field-check`, `--transient-detect`, `--deconvolve survey` | Sky coordinates of the field or of a candidate; to SkyBoT also the session's mid-time |
| AAVSO VSP | `--aavso-report` | The variable star's name or the target's sky coordinates |
| NASA LAMBDA | `dbe_halpha_reference=true` or `dbe_dust_reference=true`, first time only | Nothing: a plain download of one map each |
| CDS (narrowband survey tiles) | `dbe_narrowband_reference=true`, first time per field | Which 3.7° wide tiles of the survey the field falls on |
| JPL Horizons | Comet targets, `--comet-designation` | The comet designation, three observation times and the session's GPS position rounded to 0.1° (about 10 km), or the `--observer-site` you give, as typed |
| GitHub releases API | Once per CLI run or desktop-app launch (self-update check) | Nothing — anonymous GET, no parameters, no identifying data |

No frame data is ever uploaded except the astrometry.net case above, which is opt-in per run via
an explicit flag. Full detail, including how to disable each case individually, is in the
README's [Network use and `--offline`](README.md#network-use-and---offline) section and in
[`SECURITY.md`](SECURITY.md).

Third-party services this project can talk to, and their own privacy policies:
[astrometry.net](https://astrometry.net) (no published policy; treat uploaded images as sent to
a third party), [CDS](https://cds.unistra.fr) (SIMBAD/VizieR/Sesame/hips2fits/survey tiles — no formal privacy policy
published; queries carry only coordinates, names or designations, never image data),
[Gaia / ESA](https://www.cosmos.esa.int/web/gaia/privacy) (via the CDS/VizieR mirror above),
[JPL/NASA](https://www.jpl.nasa.gov/jpl-privacy-policy),
[NASA LAMBDA](https://lambda.gsfc.nasa.gov), [IMCCE](https://www.imcce.fr) (SkyBoT),
[STScI](https://www.stsci.edu) (Pan-STARRS), [AAVSO](https://www.aavso.org), and
[GitHub](https://docs.github.com/en/site-policy/privacy-policies/github-privacy-statement) (the
self-update check's public releases API).

## Roles

OriginStack is solo-maintained. [Tom Davenport](https://github.com/hd152) (one GitHub
account, `hd152`) is the only person who can merge changes, tag releases and publish release
artifacts. There is no separate reviewer or release team at this time; this page will be updated
if that changes.
