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
| `tools/build_android_wheels.sh` | SciPy and Pillow wheels for the same folder; Linux or WSL |
| `android/app/src/main/python/psutil.py` | Stand-in for psutil (no Android wheels for this Python): memory and cores from `/proc` |
| `android/app/build.gradle.kts` | `stageEngine` copies `src/` minus `qt_app/` and `locales/`; the version comes from `VERSION` |

The engine runs in a process of its own (`:engine`), as a foreground service during a run: it goes
on with the screen off or the window swiped away, and when the system ends it the window stays and
says why (`getHistoricalProcessExitReasons`). A run's folder holds `result.json`, whose status is
`running` until the service writes the end; that is how a reopened window finds a run.

## Building

Needs JDK 17+, the Android SDK (platform 36) and NDK, rustup, and a **Python 3.14** on the build
machine (Chaquopy wants the app's own minor version; `buildPython=` in `android/local.properties`
when it is not on the PATH). SciPy and Pillow need Linux: WSL on Windows, about 10 minutes.

```bash
rustup target add aarch64-linux-android x86_64-linux-android
python tools/build_android_native.py
tools/build_android_wheels.sh OUT_DIR             # in WSL; then copy OUT_DIR/*.whl to android/app/wheels
cd android && ./gradlew :app:assembleDebug        # -Pabis=arm64-v8a for a phone-only APK
```

## Python 3.14 and our own SciPy

NumPy publishes Android wheels from 2.6.0rc1 on, for Python 3.14; SciPy and Pillow publish none,
so `tools/build_android_wheels.sh` cross-builds them with cibuildwheel. The first version of the app
used Chaquopy's ready-made NumPy 1.23 and SciPy 1.8 for Python 3.10: their libraries have 4 KB
segments and do not load on phones with 16 KB pages, which the Play Store requires apps to support.
Every library in the wheels is now aligned to 16 KB.

What SciPy 1.18.1 needed (each is a commented line in the script; drop one when upstream fixes it):

- `-D_without-fortran=true` and OpenBLAS with its C LAPACK: there is no Fortran compiler for
  Android. Only `scipy.odr` is missing.
- `-lpython3.14` for every module: Android resolves no symbols from the program that loads a library.
- ducc (`scipy.fft`) pins threads with `pthread_setaffinity_np`, which Android has from API 36 only.
- Boost takes x86_64's `long double` for 80 bits; Android's has 128.
- Meson 1.13.0 and 1.13.1 write an empty `-Wl,-rpath,` when cross-compiling, and the linker takes
  the static library after it for the path ("undefined symbol" in 14 modules). Pinned to 1.12.0.

## Measurements

Black Eye Galaxy, 26 lights of 3056 x 2048 from a Celestron Origin, `--offline`:

| Where | Time | Linear stack |
|-------|------|--------------|
| Desktop, Python 3.14, process pool | 1 min 22 s | reference |
| Android 16 emulator with 16 KB pages, x86_64, 6 cores, 8 GB | 3 min 8 s | bit-identical |
| The arm64 build on a 4 KB emulator, through its ARM translation | 13 min 46 s (says nothing about a phone) | bit-identical |

The preview JPEG differs from the desktop's by 0.016 of 255 on average. Every 64-bit library in the
APK was checked for 16 KB alignment. The arm64 build has not run on 16 KB pages.

With the first version (Python 3.10, NumPy 1.23) the engine's own (anonymous) memory peaked near
2 GB, in Phase 4; the frame arrays (2.7 GB) are mapped files, which count in its resident size but
can be written back.

## Not done yet

- NumPy is a release candidate (2.6.0rc1): move to 2.6.0 when it has Android wheels.
- A real phone: speed, heat, and how much memory each vendor's Android allows. No NEON kernels.
- Long sessions (only 26 frames were run).
- RAW camera files (no rawpy wheel), and planetary, photometry and mosaic runs.
- Translations: the texts are in `res/values/strings.xml`, English only.
- Signing, a release build, CI.
