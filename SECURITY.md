# Security Policy

## Scope

OriginStack is a local image-processing pipeline. It reads FITS files from disk and writes output files. It does not run as a server, does not accept network connections, and does not expose a public API surface. The main security-relevant concerns are:

- **External subprocess execution**: `--plate-solver astap` (ASTAP) invokes an external binary. Only a binary discovered on your `PATH` or specified via an explicit path flag is used.
- **Network access**: all network calls are direct HTTP via the standard library (`src/net_query.py`, no third-party client). `--plate-solve` (astrometry.net mode) sends your stacked FITS image to [nova.astrometry.net](https://nova.astrometry.net) for solving — do not use this flag if your data is sensitive. Colour calibration, on by default (`--no-color-calibrate` turns it off), queries the Gaia DR3 and VizieR catalogues (RA/Dec + field radius only, no image data sent); plate-solve object identification and `--auto` target-name inference query SIMBAD (RA/Dec or object name only); comet mode (a comet target, or `--comet-designation`) queries JPL Horizons for ephemeris data: the designation, three observation times and the session's GPS position rounded to 0.1° (about 10 km), or the `--observer-site` you give, as typed. Optional features send sky coordinates, some with the time of the session, to CDS (Sesame, hips2fits, survey tiles), IMCCE SkyBoT, STScI (Pan-STARRS) and AAVSO, and one downloads a map from NASA LAMBDA. The README's [Network use table](README.md#network-use-and---offline) lists every request and what it sends. None of these send image pixel data except the astrometry.net solve itself.
- **API keys**: `ASTROMETRY_API_KEY` is read from environment variables. Do not commit this to version control or include it in config TOML files that are checked in.
- **FITS file parsing**: FITS files from untrusted sources are parsed by OriginStack's own reader (`src/fits_file.py`, `src/fits_tiles.py`). Malformed FITS files could trigger issues in the parser. Only process files from trusted telescopes and cameras.
- **JSON sidecar parsing**: per-frame `*.json` sidecars and session `info.json` files co-located with the data are read with the standard-library `json` parser to backfill missing metadata (ISO, gain, temperature, WCS). No code is executed from them; only known keys are used. Still, only process metadata from trusted capture apps.
- **Files kept beside your images**: the Phase 4 cache (`<stem>_phase4cache.npz`) and the checkpoint folder (`<stem>_checkpoint/`) hold plain numeric arrays and JSON, and are read with NumPy's `allow_pickle=False`, so a stack folder from someone else cannot run code through them. Versions up to 2.32.0 used Python pickles here: with those, do not open a stack folder that came with a `_phase4cache.pkl` or `_checkpoint` from someone you do not trust.
- **Native (Rust) extension**: the optional `astro_native` module (`ext/astro_native/`) is compiled from the source in this repository via PyO3/maturin. It performs numeric work on in-memory float32 arrays only — no file, network, or subprocess access — and every kernel has a pure-Python fallback. Build it yourself from source; do not install prebuilt `astro_native` wheels from untrusted third parties.

## Reporting a Vulnerability

If you discover a security issue in OriginStack, please report it by opening a [GitHub Issue](../../issues) with the label `security`. For sensitive disclosures, email [originstack@originstack.site](mailto:originstack@originstack.site) before filing a public issue.

Please include:
- A clear description of the vulnerability
- Steps to reproduce
- Potential impact
- Any suggested fixes if you have them

We aim to respond to security reports within 5 business days.
