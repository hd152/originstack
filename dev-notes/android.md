# The Android app (android/)

OriginStack stacking on the phone itself: a Kotlin/Compose window around the same engine the
desktop, the Siril script and the browser version run, inside CPython through
[Chaquopy](https://chaquo.com/chaquopy/). First built 2026-12-23; released with 2.40.0 as `OriginStack-android.apk` on the GitHub release (attached by hand),
not on Google Play yet.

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

The app's package name (`applicationId`, its identity on Google Play and on a phone) is
`site.originstack.originstack`; its code stays in `site.originstack.app` (`namespace`), so `adb` needs
full class names: `site.originstack.originstack/site.originstack.app.MainActivity`.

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

## CI and signing

`.github/workflows/android.yml` runs on PRs that touch the app, on `v*` tags and by hand. It builds the
wheels (one job per package and ABI, cached until `build_android_wheels.sh` changes), the kernels and the
APK, and stacks the synthetic session with that APK in an Android 16 emulator with 16 KB pages
(`tools/android_smoke.sh`). The unsigned APK is the workflow artifact `android-unsigned`.

The `sign` job runs on tags and on manual runs from `main` only, apart from Gradle and pip, so that
their code never sees the key. Without a key it warns and leaves the APK unsigned.

**The key.** Android installs an update only when it is signed with the same key as the installed app. If
the key is lost, everyone has to uninstall (which deletes their pictures in the app) to get the next version;
if it leaks, others can sign "updates". Make it once, on your own computer, and keep the file and its password
in two safe places outside the repository:

```powershell
& "C:\Program Files\Android\Android Studio\jbr\bin\keytool.exe" -genkeypair -storetype PKCS12 `
  -keystore originstack-android.p12 -alias originstack -keyalg RSA -keysize 4096 -validity 10950 `
  -dname "CN=OriginStack"
```

Make the environment `android-signing` first (Settings > Environments) and limit its deployment branches and
tags to `main` and `v*`: without that limit, a workflow edited on any branch of this repository could read the
key. Then, in PowerShell:

```powershell
[Convert]::ToBase64String([IO.File]::ReadAllBytes("originstack-android.p12")) |
  gh secret set ANDROID_KEYSTORE_B64 --env android-signing
gh secret set ANDROID_KEYSTORE_PASSWORD --env android-signing      # asks for it
```

**Publishing.** A tag attaches the signed APK to the release (`OriginStack-X.Y.Z-android.apk`, its `.sha256`,
and `OriginStack-android.apk` for the website) only while the repository variable `ANDROID_PUBLISH` is `true`:
`gh variable set ANDROID_PUBLISH --body true`. Until then it is the workflow artifact `android-signed`.

**By hand** (since 2.40.0: the key is not on GitHub). When the tag's *Android app* run is done, take its
`android-unsigned` artifact, sign it on the computer that holds the key and attach the three files:

```bash
gh run download RUN_ID -n android-unsigned -D in
java -jar "$ANDROID_HOME/build-tools/35.0.0/lib/apksigner.jar" sign --ks KEY.p12 --ks-type PKCS12 \
  --ks-pass file:PASSWORD.txt --v4-signing-enabled false --out OriginStack-X.Y.Z-android.apk in/*-unsigned.apk
java -jar .../apksigner.jar verify --print-certs OriginStack-X.Y.Z-android.apk
sha256sum OriginStack-X.Y.Z-android.apk > OriginStack-X.Y.Z-android.apk.sha256
cp OriginStack-X.Y.Z-android.apk OriginStack-android.apk
gh release upload vX.Y.Z OriginStack-X.Y.Z-android.apk OriginStack-X.Y.Z-android.apk.sha256 OriginStack-android.apk
```

The certificate's SHA-256 must be `6e98aea7b3ff3d2ab77f7e05bdd0f199aa866c9b398d4fb348cdaffbe33263f9`, or nobody can
update. Then start the *Release files* workflow by hand (`gh workflow run release-assets.yml`), or run
`python tools/check_release_assets.py`: it must find every file.

**A release without the APK.** `.github/workflows/release-assets.yml` runs that check every day and fails, naming the
missing files, once the latest release is 24 hours old. The website needs no edit either way: its two links to the
APK are hidden (`data-when-released` in `docs/index.html`), and the page's script shows them when GitHub's list of the
latest release's files has an `-android.apk`. Without JavaScript, or when GitHub does not answer, the links stay hidden
and the text under *Android app* leads to the release page.

Someone with this APK cannot switch to a Google Play version signed by Google without
uninstalling first.

## Ads

One AdMob banner at the bottom of every screen (`Ads.kt`, placed in `Frame`), 50-90 dp high. It lives in the
window's process and pauses while the window is not in front; the engine's process knows nothing of it.

- **The ad unit** is `admobBanner` in `android/gradle.properties`. Empty, a release build shows no ads and asks
  Google nothing. It is the ID with the `/`; the one with the `~` is the app's, in the manifest.
- **Debug builds** always show Google's test banner. Never tap real ads on your own phone: register it as a test
  device in AdMob first, or the account can be closed.
- **Consent** (EEA, UK, Switzerland, some US states) is Google's UMP form, asked at the start of the window. The
  form itself is made in AdMob (Privacy & messaging); until one is published UMP reports "no form(s) configured".
  Where the law asks for it, the home screen has *Ad privacy choices*.
- **Privacy policy in the app**: Google Play's User Data policy wants a link in the Play Console *and* inside the
  app, so the home screen always has *Privacy policy* (`privacy_policy_url` in `strings.xml`, the website's page).
- `docs/app-ads.txt` tells ad buyers that the account may sell this app's ads. AdMob looks for it at the root of
  the developer website named in the Play listing.
- *Look up online catalogues* does not switch the ads off: the privacy policy may not say that the app then
  sends nothing.
- The ad libraries are proprietary, which the GPL does not allow by itself: the README's License section gives an
  additional permission (GPL section 7). GPL code from anyone else in the app would need the same from its author.
- `play-services-ads` 25.6 needs Kotlin 2.3: move both together.

## Version codes

Google Play takes each version code once, even from a deleted draft. The code is `VERSION` as MMmmpp, times 10,
plus `androidBuild` (`android/gradle.properties`): 2.34.0 with build 1 is 234001. Raise `androidBuild` to upload
the same `VERSION` again; set it to 0 when `VERSION` changes.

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

A real phone, 2026-12-24: Galaxy S24 Ultra (12 GB, Android 17, 4 KB pages), the CI-built APK, two Andromeda
sessions from a Celestron Origin, plugged in, online lookups on:

| | 22 lights | 120 lights |
|---|---|---|
| Time | 2 min 33 s, 2 min 43 s | 5 min 0 s |
| of it the neural network | 48-50 s | 1 min 17 s |
| Engine's memory (PSS, with mapped files), peak | 3.1 GB | 6.2 GB |
| Memory left free, least | 3.2 GB | 2.9 GB |
| Battery temperature, highest | 35 C | 37 C (thermal status 1, light) |
| Linear stack against the desktop's | bit-identical | within 0.016 ADU (median level 925) |

The 22-light session's proper coadd declined (PSF not measurable); the 120-light one ran it. Its FFTs are the
likely source of the 0.016, not checked further.

With the first version (Python 3.10, NumPy 1.23) the engine's own (anonymous) memory peaked near
2 GB, in Phase 4; the frame arrays (2.7 GB) are mapped files, which count in its resident size but
can be written back.

## Not done yet

- NumPy is a release candidate (2.6.0rc1): move to 2.6.0 when it has Android wheels.
- Phones with less than 12 GB, and other makers': how much memory each vendor's Android allows. No NEON kernels.
- Sessions of more than 120 frames, a run on battery, and frames from other cameras than the Origin.
- RAW camera files (no rawpy wheel), and planetary, photometry and mosaic runs.
- Translations: the texts are in `res/values/strings.xml`, English only.
- The signing key itself, and the decision to publish (below).
