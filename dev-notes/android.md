# The Android app (android/)

OriginStack stacking on the phone itself: a Kotlin/Compose window around the same engine the
desktop, the Siril script and the browser version run, inside CPython through
[Chaquopy](https://chaquo.com/chaquopy/). First built 2026-12-23; not released.

## Pieces

| Piece | What it does |
|-------|--------------|
| `android/app/src/main/java/site/originstack/app/` | `MainViewModel` (all state), `Screens` (home, session, run, result), `Importer` (copies the picked folder into the app's storage), `EngineClient`/`EngineService` (the engine's process), `Storage` (results on disk) |
| `src/android_run.py` | What the service calls: `setup`, `summarize`, `run`, `cancel`, `snapshot` (polled), `live_stretch`/`save_stretch`, `share_card`. JSON text in and out, pictures through files |
| `utils.processes_available` | False on Android (and with `ORIGINSTACK_NO_PROCESSES=1`, for tests): Phase 1 takes its thread path |
| `tools/build_android_native.py` | The Rust kernels as one wheel per ABI into `android/app/wheels` (git-ignored), without wgpu |
| `android/app/build.gradle.kts` | `stageEngine` copies `src/` minus `qt_app/` and `locales/`; the version comes from `VERSION` |

The engine runs in a process of its own (`:engine`), as a foreground service during a run: it goes
on with the screen off or the window swiped away, and when the system ends it the window stays and
says why (`getHistoricalProcessExitReasons`). A run's folder holds `result.json`, whose status is
`running` until the service writes the end; that is how a reopened window finds a run.

## Building

Needs JDK 17+, the Android SDK (platform 36) and NDK, rustup, and a **Python 3.10** on the build
machine (Chaquopy wants the app's own minor version; `buildPython=` in `android/local.properties`
when it is not on the PATH).

```bash
rustup target add aarch64-linux-android x86_64-linux-android
python tools/build_android_native.py
cd android && ./gradlew :app:assembleDebug        # -Pabis=arm64-v8a for a phone-only APK
```

## Python 3.10, NumPy 1.23.3, SciPy 1.8.1

SciPy publishes no Android wheels; the newest ready-made ones are Chaquopy's 1.8.1 for Python 3.10
(NumPy publishes its own from 2.x on, for 3.14). The engine runs on this old set unchanged but for
`tomllib` (`tomli` there), and the stack is bit-identical to the desktop's (below). New engine code
must keep running on it: `tests/test_android_run.py` covers the app's calls, not the old versions.

**Before a Play Store release** SciPy has to be cross-built for a newer Python: the NumPy and SciPy
libraries in Chaquopy's wheels have 4 KB segments, so they do not load on phones with 16 KB pages,
which the store requires apps to support. The Rust wheel is already built for 16 KB.

## Measurements

Black Eye Galaxy, 26 lights of 3056 x 2048 from a Celestron Origin, `--offline`:

| Where | Time | Linear stack |
|-------|------|--------------|
| Desktop, Python 3.14, process pool | 1 min 22 s | reference |
| Desktop, Python 3.10 set, 4 threads, frames on disk | 1 min 24 s | bit-identical |
| Android 16 emulator, x86_64, 6 cores, 8 GB | 5 min 2 s | bit-identical |
| The same with the arm64 build, through the emulator's ARM translation | 22 min (says nothing about a phone) | bit-identical |

In the emulator the engine's own (anonymous) memory peaked near 2 GB, in Phase 4; the frame arrays
(2.7 GB) are mapped files, which count in its resident size but can be written back.

## Not done yet

- A real phone: speed, heat, and how much memory each vendor's Android allows. No NEON kernels.
- Long sessions (only 26 frames were run).
- RAW camera files (no rawpy wheel), and planetary, photometry and mosaic runs.
- Translations: the texts are in `res/values/strings.xml`, English only.
- Signing, a release build, CI.
