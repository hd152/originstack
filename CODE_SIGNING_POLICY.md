# Code signing policy

OriginStack's releases are **not code-signed** with a publicly trusted certificate. The project
does not use SignPath or any other signing service.

What this means for each download on the
[GitHub releases](https://github.com/hd152/originstack/releases) page, all built by
[`.github/workflows/release.yml`](.github/workflows/release.yml) from the tagged source:

- **Windows** (`OriginStack-*-setup.exe`, the portable exe and the zip): unsigned. Windows
  SmartScreen and some antivirus engines may warn on first run.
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
of which can be turned off entirely with `--offline` (a checkbox in the desktop app):

| What | When | What is sent |
|------|------|--------------|
| SIMBAD lookup of the target | Normal run, when the object name isn't in the built-in table | The name string only |
| astrometry.net | `--plate-solve` (astrometry.net mode) | The stacked image, to solve its position (needs your own API key) |
| Gaia / VizieR / SIMBAD catalogues | `--photometry`, `--photometry-timeseries`, `--annotate`, colour calibration | Sky coordinates of the field only |
| JPL Horizons | Comet ephemerides | The comet designation and time only |
| GitHub releases API | Once per CLI run or desktop-app launch (self-update check) | Nothing — anonymous GET, no parameters, no identifying data |

No frame data is ever uploaded except the astrometry.net case above, which is opt-in per run via
an explicit flag. Full detail, including how to disable each case individually, is in the
README's [Network use and `--offline`](README.md#network-use-and---offline) section and in
[`SECURITY.md`](SECURITY.md).

Third-party services this project can talk to, and their own privacy policies:
[astrometry.net](https://astrometry.net) (no published policy; treat uploaded images as sent to
a third party), [CDS](https://cds.unistra.fr) (SIMBAD/VizieR — no formal privacy policy
published; queries carry only coordinates, names or designations, never image data),
[Gaia / ESA](https://www.cosmos.esa.int/web/gaia/privacy) (via the CDS/VizieR mirror above),
[JPL/NASA](https://www.jpl.nasa.gov/jpl-privacy-policy), and
[GitHub](https://docs.github.com/en/site-policy/privacy-policies/github-privacy-statement) (the
self-update check's public releases API).

## Roles

OriginStack is solo-maintained. [Tom Davenport](https://github.com/hd152) (one GitHub
account, `hd152`) is the only person who can merge changes, tag releases and publish release
artifacts. There is no separate reviewer or release team at this time; this page will be updated
if that changes.
