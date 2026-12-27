# OriginStack for Siril

`OriginStack.py` is a Siril 1.4 script that stacks a folder of light frames with OriginStack and
opens the result in Siril. It is one file, as Siril's script repository asks, with a PyQt6 window
(Siril's choice for new scripts) and a command-line mode for `pyscript` and `.ssf` scripts.

## For users

The full guide, with examples and fixes for common problems, is
[OriginStack in Siril](https://originstack.site/siril.html) (`docs/siril.html`). In short:

**Install, until the script is in Siril's repository:** download `OriginStack.py` from the latest
[release](https://github.com/hd152/originstack/releases/latest), put it in a folder listed under
Siril's *Preferences > Scripts > Script storage directories*, and click *Refresh* there (or restart
Siril). It appears as *Scripts > Python Scripts > (name of that folder) > **OriginStack.py***: Siril
groups Python scripts by the folder they are in.

**Install, once it is in Siril's repository:** *Scripts > Get Scripts*, tick **OriginStack**, *Apply*. It
then appears under *Scripts > Python Scripts > Preprocessing*.

**Use:** open the session folder in Siril (`cd`, or the home button), then start the
script from the *Scripts* menu.
The window shows the folder, where the stack goes (an `OriginStack` folder beside the session
folder, never inside it), and what to open in Siril afterwards: the linear stack, to process in
Siril, or OriginStack's finished picture, already stretched (a 16-bit PNG). For the linear stack OriginStack leaves out its own
post-processing (`--linear-only`), which saves time; options that need
it, such as `--remove-stars`, switch it back on. *Stack* runs it; the log and the progress bar are
Siril's own, and *Cancel* stops it.

The first run downloads the OriginStack engine from this project's GitHub releases (6-9 MB)
into Siril's user data folder (`<user data>/originstack/`) and asks Siril's Python for numpy,
scipy and Pillow (and psutil, tifffile, rawpy where they install). *Update* fetches a newer
release. Nothing else is installed, and the desktop app is not needed.

From Siril's command line, with no window:

```
pyscript OriginStack.py -d "/path/to/session" [-o "/path/to/out.fits"] [--processed] [--no-auto] [--update] [-- OriginStack options]
```

Siril runs the rest of a `.ssf` file whatever a Python script returns. When a run fails under
`siril-cli`, the script therefore closes the open image, so the next command that needs an image
stops the file; a `load` after it still goes ahead. In Siril's window the open image is left alone.

**Needs** Siril 1.4 or later and Python 3.11 or later in Siril's environment (Siril's Windows and
macOS builds bring their own; on Linux it is the system Python). On a Linux desktop with X11 the window also needs
a few system libraries that neither Siril nor PyQt6 installs; on Ubuntu, Debian and Mint:
`sudo apt install libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxkbcommon-x11-0`. The script names those
that are missing, and opens through Wayland where it can. The engine has OriginStack's Rust
kernels for Windows x64, Linux x86_64 and macOS (Apple silicon and Intel); elsewhere it runs on
numpy only, which gives the same result more slowly.

## How it fits together

- **The engine** is the command-line stacker without the Qt window: `originstack.py`, `src/`
  without `src/qt_app/`, `VERSION`, the licences and `engine.json` (its version and the packages it
  needs, read from `requirements.txt` with PySide6 left out). `tools/build_engine.py` builds it;
  with `--wheel` it unpacks the abi3 `astro_native` wheel beside `originstack.py`, so one archive per
  platform serves every Python from 3.10. `release.yml`'s `build-engine` job builds the four
  platform archives and a pure-Python one on each tag, runs each on a synthetic session in a clean
  environment without PySide6, and attaches them, their `.sha256` files and `OriginStack.py` to the
  release.
- **The script** asks GitHub for the latest release, takes this platform's engine archive (else
  the pure-Python one; for releases before 2.33, GitHub's source archive of the tag, from which it
  keeps only the engine's files), checks the archive against the SHA-256 GitHub gives for it,
  unpacks it into a new folder and switches to it. It runs the engine as a separate process with
  Siril's own Python (`sys.executable`), so Siril stays responsive and Cancel can stop it, streams
  its log into Siril's log and its progress lines into Siril's progress bar, then `load`s the
  result.
- OriginStack is not a pip package (its code imports itself as `src`), so nothing goes to PyPI.

## Siril script repository submission

Sent 2026-12-22 as
[merge request 368](https://gitlab.com/free-astro/siril-scripts/-/merge_requests/368), in review.

Siril's rules for listed scripts (Siril documentation, *Python Script Key Information for
Authors*, and the siril-scripts README) and how this script meets them:

| Rule | Here |
|------|------|
| Open source, author named and reachable | GPL-3.0-or-later (SPDX line), author and the issues page in the header |
| One file | `OriginStack.py` only; it downloads the engine, a wrapper as the rules allow |
| Python >= 3.9 | The script parses under 3.9 grammar (a test checks); it tells a Python older than 3.11 why the engine cannot run |
| GUI in PyQt6, no tkinter or GTK | PyQt6, installed with `sirilpy.ensure_installed` before import |
| `ensure_installed` before non-core imports, `>=` constraints only | All packages through `ensure_installed`, constraints from `requirements.txt` (all `>=`) |
| No packages that need system packages | numpy, scipy, Pillow, psutil, tifffile, rawpy: wheels on all three systems |

The merge request adds `OriginStack.py` to `preprocessing/` with the text below. A new version of the
script goes there the same way.

> **Add OriginStack.py: stack a folder with OriginStack**
>
> ### Description
> Adds `preprocessing/OriginStack.py`, a wrapper for [OriginStack](https://github.com/hd152/originstack) (GPL-3.0), an open-source stacker written for the Celestron Origin that also reads Seestar, DWARF, DSLR and astronomy-camera sessions. The script stacks the session folder open in Siril and loads the result: the linear stack, to process in Siril, or OriginStack's finished picture, already stretched.
>
> ### Changes Made
> One new file, `preprocessing/OriginStack.py`. It has a PyQt6 window and a command-line mode:
>
> `pyscript OriginStack.py -d <folder> [-o out.fits] [--processed] [-- OriginStack options]`
>
> ### Related Issues
> None.
>
> ### Additional Notes
> - **What it downloads:** on first use, the OriginStack engine (the command-line stacker, 6-9 MB, checked against the release's SHA-256) from the project's GitHub releases into Siril's user data folder. It contains compiled Rust kernels for Windows x64, Linux x86_64 and macOS; elsewhere a pure-Python engine is used.
> - **Python packages:** numpy, scipy, Pillow and PyQt6, plus psutil, tifffile, rawpy and certifi where they install, all through `ensure_installed` with `>=` constraints only. Needs Python 3.11 or later.
> - **How it runs:** the engine is a separate process using Siril's Python. Its log and progress go to Siril's log and progress bar, and Cancel stops it.
> - **Network use:** GitHub for the engine; OriginStack itself looks up the target on SIMBAD and Gaia stars for colour calibration.
> - **Tested:** both the window and `siril-cli`, in Siril 1.4.5 on Windows and Siril 1.4.6 on Ubuntu 24.04 (WSL, X11). The engine is run on each platform in the project's CI, but the script has not been tried inside Siril on macOS.

The rest of their template is a checklist.
