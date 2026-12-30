# The browser version (stack-in-browser.html)

OriginStack's command-line stacker running in a browser tab: Pyodide (CPython compiled to
WebAssembly) in a module Web Worker, the engine zip from this repository, and the Rust kernels
compiled for WebAssembly. Nothing is uploaded; the page reads the chosen folder from the
visitor's disk. First built 2026-12-23.

## Pieces

| Piece | What it does |
|-------|--------------|
| `docs/stack-in-browser.html`, `docs/browser/app.js`, `stack.css` | The page: folder picker (`webkitdirectory`, a file list for phones, drag and drop), the session card, settings (target type, quick look, share card), phases, progress, live preview, downloads, log. Stop terminates the worker. |
| `docs/browser/worker.js` | Loads Pyodide `314.0.8` from `cdn.jsdelivr.net/pyodide/v314.0.8/full/`, numpy/scipy/pillow, then `engine/engine.json` and the zip (cache-busted by its sha256). Mounts the folder at `/session` with `WORKERFS` (reads each `File` lazily, read-only). Opens the scratch file on the Origin Private File System (`createSyncAccessHandle`) for the run and deletes it afterwards. |
| `src/browser_run.py` | `install_shims`, `summarize`, `build_argv`, `make_sink`, `Scratch`, `run`. |
| `tools/build_web_engine.py` | `docs/browser/engine/originstack-web.zip` + `engine.json`: the Siril engine's file list minus `src/locales/`, plus the `astro_native` package from a WebAssembly wheel (`--wheel`, or `--keep-native` to reuse the committed one). Reproducible (fixed zip times). |
| `tools/build_wasm_native.sh` | pyodide-build 0.39.4's cross-build environment and Emscripten, Rust 1.93.0 + `wasm32-unknown-emscripten`, `maturin build --no-default-features`, `RUSTFLAGS=-C link-arg=-sSIDE_MODULE=2 -C target-feature=+simd128`. `XBUILDENV_URL` for a mirror. |
| `tools/browser_smoke.mjs` | Serves `docs/`, drives the page in headless Chromium (puppeteer), reports times and memory, saves the downloads (`--out`). `--pyodide-dir` serves a local Pyodide where the CDN is unreachable; `--firefox PATH` drives an installed Firefox. |
| `.github/workflows/web-engine.yml` | On PRs touching the above: builds the wheel and the engine, stacks `tools/create_synthetic.py`'s session through the page with Pyodide from the CDN. Artifacts only; nothing is committed. |

The committed engine follows releases, like the desktop downloads: rebuild it on the release branch
(`dev-notes/maintenance.md`, step 1). Between releases the site runs the last release's engine.

## Check a picture (check-picture.html)

The [check-up](checkup.md) on one picture, built 2026-12-24. `docs/browser/checkup.js` is the page,
`checkup-worker.js` loads the same Pyodide and calls `browser_run.check_picture`, which returns plain
values in the page's language (the `lang` of `<html>`) and the saveable report.

- Its own engine, `originstack-checkup.zip` + `checkup.json` (`tools/build_web_engine.py --checkup`, 1.5 MB),
  so that it does not wait for a release and does not load the network weights. The translations are cut
  down to the check-up's sentences. `tifffile` is bundled (Pyodide has none) at the version in
  `packaging/constraints.txt`. `--checkup --check`, also a test, reports when it is older than the
  check-up's own files.
- No Gaia comparison: Python has no sockets in Pyodide. The page says the desktop app does it.
- First visit: about 26 MB, summed 2026-12-24 over the files it asks jsDelivr for (compressed) plus the engine.
- Chrome 2026-12-24 on a Windows desktop, Pyodide from the CDN, a 3025x1713 picture: 13-28 s for the first
  picture with everything to load, 4-13 s for the next. JPEG, 16-bit and compressed TIFF, XISF and
  FITS with and without a sky position gave a report; a damaged file gives a sentence. Not tried: Safari, phones.

## Which browsers

The pages name only the browsers that were run: Chrome, Edge and Firefox. Nothing is blocked by name; `app.js` and
`checkup.js` only ask for WebAssembly and workers. Change the pages when another browser has been run.

`tools/browser_smoke.mjs` with Pyodide from the CDN, 2026-12-27, on a Windows 11 PC that was busy with other work, so
the times say little:

| | Firefox 162.0.2, headless | Edge 159, headless |
|---|---|---|
| Synthetic session (6 frames of 256 x 256) | FITS, JPEG and share card, 10 s, frames on OPFS | the same, 23 s; the FITS data are bit-identical |
| Whirlpool sample session (41 Origin lights, 1 dark, flat and bias) | FITS, JPEG and share card, 18 min 39 s (the neural network over 5 min of it), tab memory 2.5 GB, 5.6 GB on OPFS | not run |
| Check-up of `docs/img/vs-m101-origin-full.jpg` | 23 s with everything to load, 3 pictures | 34 s, the same findings |

The page had estimated 1.4 GB for the Whirlpool session (`estimate_memory_mb`, fitted to Seestar frames): too low for
this one, so its limit of about 150 Origin frames is not confirmed.

Chrome: the stacker headless on Linux (below, and in `web-engine.yml` on every PR that touches it), the check-up on
Windows (above). Not run in a window by hand: Firefox and Edge's folder picker and drag and drop.

## What a tab lacks, and what stands in

- **Threads and processes.** `install_shims` replaces `ThreadPoolExecutor`/`ProcessPoolExecutor`
  with `InlineExecutor` (each job runs at once in the caller), runs `Thread.start`'s target inline,
  and puts stand-ins for `_posixshmem`/`_multiprocessing` in `sys.modules` so `multiprocessing`
  imports. It must run before any `src` module binds the pool classes (`worker.js` calls it first).
  The run uses `-j 1`. In the Rust module, `lib.rs` builds rayon's global pool with one thread on
  the caller under `target_os = "emscripten"`.
- **Memory.** 32-bit WebAssembly: 4 GB for Python, numpy and everything in arrays. A memory-mapped
  file is copied whole into that heap (Emscripten's `mmap` on MEMFS), so `frame_store.CAN_MAP_FILES`
  is false there: arrays created with `frames_ok=True` (Phase 1's RGB/luminance, the float16
  aligned stack) are `_FrameFileArray`s, stored in `frame_store.SCRATCH` (the OPFS file,
  `browser_run.Scratch`), or one MEMFS file per frame when the browser has no sync access handles
  (then they sit in the tab's JavaScript memory: fine for a short session). The banded combine
  uses 160 MB bands (`BAND_BYTES`).
- **mmap of the visitor's files.** `WORKERFS` refuses `mmap` (`ENODEV`); `fits_file._Source.read`
  falls back to `np.fromfile`.
- **Network.** No sockets: the run is `--offline` (no SIMBAD, no Gaia colour calibration; colour is
  the grey-world white balance and the sky neutralisation).

## Measurements (headless Chromium via @sparticuz/chromium 158, 4-core cloud machine)

Simulated Seestar sessions (`make_session.py`-style: 1920 x 1080 RGGB uint16, a galaxy, shifts and
small rotations), Rust kernels 0.74.0 with SIMD:

| Session | Time | WebAssembly memory | Scratch on disk | Chrome, all processes |
|---------|------|--------------------|-----------------|-----------------------|
| 41 frames, frames in the heap (memmap) | 1 min 44 s | 3.0 GB | - | - |
| 41 frames, frame files in MEMFS | 1 min 46 s | 986 MB | (in JS memory) | - |
| 41 frames, frame files on OPFS | 1 min 44 s | 895 MB | 1.8 GB | - |
| 200 frames, frame files in MEMFS | 4 min 55 s | 1885 MB | (~9 GB in JS memory) | - |
| 200 frames, frame files on OPFS | 4 min 49 s | 1885 MB | 8.9 GB | 2.85 GB peak RSS |

- The three 41-frame stacks are bit-identical; the browser's stack matched the desktop numpy run to
  1e-4 ADU and the desktop Rust run to 1e-6 mean (largest 1.1 ADU, the desktop's AVX2/FMA paths),
  in the first runs under Node the same day.
- `estimate_memory_mb`: 640 MB + 3.0 bytes per frame pixel fits both points; with the 3.6 GB
  planning limit that is ~475 Seestar frames, ~150 Origin, ~120 DWARF 3. What grows with the frame
  count is not the frame arrays (they are on disk); not yet looked into (per-frame pyramids,
  quality maps and star lists are the suspects). Lowering it raises the limit directly.
- Loading the stacker: ~4-5 s from a local server (Pyodide ~1 s, packages, engine unzip); about
  38 MB downloaded on a first visit.

## Not done yet

- Safari (16.4 or later has the OPFS sync access handles) and phones, for both pages. Firefox and Edge only ran
  headless ([Which browsers](#which-browsers)); a session chosen by hand in a window is still to do.
- Real Seestar and DWARF sessions, and Origin sessions of more than 41 frames; `estimate_memory_mb` for Origin frames.
- Gaia colour and SIMBAD: Python's `urllib` has no sockets in Pyodide; a fetch shim (synchronous
  XHR in the worker) would need the catalogue services to send CORS headers.
- Saving straight into the chosen folder (File System Access API) instead of downloads.
- Cancelling cooperatively (needs `SharedArrayBuffer`, so cross-origin isolation: possible on Cloudflare
  with a `docs/_headers` file, not set up): Stop terminates the worker, which loses the loaded stacker (reloads in seconds).
