# Maintenance runbook

State when the project went into maintenance (2026-11-02): version 2.21.0, CI, CodeQL and the Pages
build green on `main`, 2481 tests, release assets for Windows, macOS (Apple silicon and Intel) and
Linux. (CodeQL was removed on 2026-12-21; releases have continued since, `VERSION` has the current one.)
This note is what to do to keep it that way, and where the knowledge lives.

## Routine

| Look at | Where | Why |
|---|---|---|
| CI on `main` | GitHub Actions | a red `main` blocks everything else |
| The website's deploy | Cloudflare, Worker `originstack-site` | [website-hosting](website-hosting.md); GitHub Pages stays on as the fallback |
| Issues | https://github.com/hd152/originstack/issues | first route for users (the sample page and README point there) |
| The contact mailbox | `originstack@originstack.site` | listed on the sample-sessions page, README and `SECURITY.md`; a security report arrives here |
| Dependency updates | `requirements*.txt`, `ext/astro_native/Cargo.toml` | Python 3.12+ is the supported version; the installers ship 3.12 |
| The Zenodo records | the seventeen DOIs on `docs/sample-sessions.html` | they must keep resolving; metadata (not files) can still be edited after publishing |

## Tracking the work

- **Milestones** ([list](https://github.com/hd152/originstack/milestones)): one per stable release, with its target date, and *Later*. After a
  release's first beta only fixes go into its milestone.
- **Issues** hold what is left to do. `needs: data`, `needs: users` and `needs: training` say what an issue waits for (the
  roadmap's **data**, **users** and **train**); `help wanted` marks what a user can help with. A pull request that finishes
  one says `Closes #N`, which also moves the milestone's progress bar.
- **[ROADMAP](ROADMAP.md)** keeps measurements, reasons and what was dropped. A roadmap item that gets planned becomes an
  issue, and its roadmap entry one line with the number.
- **The release's pull request** carries the checklist from `.github/PULL_REQUEST_TEMPLATE/release.md`. When a step
  below changes, change it there too.

## Release policy

Decided 2026-12-25, after 24 releases in nine weeks. There is one release line, not a stable and an unstable one:
too few people download a release to test a second line, and every fix would have to go into both.

| Kind | When | Version | Where it goes |
|---|---|---|---|
| Stable | every 3-4 weeks | `2.35.0` | everywhere: website, Microsoft Store, winget, Siril, the Android APK on the GitHub release (Google Play once the app is listed there) |
| Beta | about a week before a stable release | `2.35.0-beta.1` | a GitHub pre-release only |
| Hotfix | at any time, for a crash or a wrong result | `2.34.1` | everywhere, with nothing but the fix |

- After the first beta only fixes go into that release; new features wait on `main` for the next one.
- An unfinished feature ships labelled "experimental" (as `spectrum` and `archive` do), not in a separate line.
- GitHub's "latest" release skips pre-releases. The website's download links, the in-app update check and the Siril
  script all use it, so nobody is offered a beta. A beta's own update check offers the stable release once it is out
  (`net_query._parse_version`), but not the next beta: tell the testers.

### Cutting a beta

The website deploys from `main`, so a beta stays on its own branch until the stable release.

1. `git push origin origin/main:refs/heads/release/2.35`, and work on that branch in a worktree. Set `VERSION` to
   `2.35.0-beta.1` and run `python tools/build_cli_reference.py` (the page prints the version). Leave
   `[Unreleased]`, `docs/whats-new.html`, `codemeta.json` and the browser engine for the stable release.
2. Open a **draft** PR from the branch to `main`, with the release checklist (`gh pr create --draft --body-file
   .github/PULL_REQUEST_TEMPLATE/release.md`, `X.Y` filled in) and the release's milestone: CI runs on pull requests, not on pushes to this branch. Do not merge it yet.
3. Run `python tools/check_samples.py SAMPLES_DIR` on the sample sessions.
4. `gh release create v2.35.0-beta.1 --prerelease --target release/2.35 --title "OriginStack 2.35.0 beta 1" --notes-file notes.md`.
   Without `--prerelease` it becomes "latest" and every user is offered it. The tag starts the same builds as a stable one.
5. A fix goes to `main` first, then `git cherry-pick -x` onto the branch; cut `-beta.2` if it needs testing.
6. For the stable release follow the steps below on this branch, in the same PR.

Not for a beta: the Store package (`build_msix.ps1` refuses the version), winget, the Siril repository, Zenodo, and
Google Play (a beta gets the same `versionCode` as its stable release, and Play takes each code once).

### Cutting a hotfix

Branch `release/2.34` from the tag `v2.34.0`, cherry-pick the fix from `main`, then follow the steps below on that
branch with `VERSION` 2.34.1.

## Cutting a release

The 2.21.0 release followed these steps; `6395855` (2.20.0) has the same shape.

1. On the release branch (after a beta or for a hotfix), else on a branch from `origin/main`: set `VERSION`; turn `## [Unreleased]` of `CHANGELOG.md` into
   `## [X.Y.Z] - date` (leave a fresh empty `[Unreleased]`); add a block to `docs/whats-new.html`
   (plain language, one `<section id="vX-Y">`); run `python tools/build_cli_reference.py` (the
   command-line page prints the version); set `version`, `softwareVersion` and `dateModified` in
   `codemeta.json`; run `python tools/build_site_i18n.py --check`; rebuild the browser version's
   engine with `python tools/build_web_engine.py --keep-native` (after a crate change, with
   `--wheel` and the wheel from the `browser version` workflow; [browser](browser.md)) and the
   check-up page's with `python tools/build_web_engine.py --checkup`.
2. Full suite (`pytest -q -n auto`, ~2 minutes) and `python -m ruff check .`, then a PR "Release
   X.Y.Z" with the release checklist (the beta's PR, if there was one) and merge it.
3. `gh release create vX.Y.Z --target <commit> --title "OriginStack X.Y.Z" --notes-file notes.md`. The commit is the
   PR's merge commit, or the release branch's last commit when `main` has moved on since the branch was made (the
   merge commit would carry the untested newer work).
   The notes are the "Which download?" table (see an earlier release) plus the changelog entry.
   Creating the release pushes the tag, which starts `.github/workflows/release.yml`: it checks
   `VERSION` equals the tag, builds Windows (installer, portable exe, zip), macOS arm64 and x86_64
   and Linux, and uploads each download under its versioned name and a fixed name (the website's
   links), plus the checksum files. It also builds the engine archives for the Siril script
   (`originstack-engine-*.zip`) and attaches them with `OriginStack.py`. Compare the list with the previous release's.
   **Attach the Android app by hand**: when the tag's *Android app* run is done, sign its APK and upload the three
   files ([android](android.md), "By hand"). Then `python tools/check_release_assets.py` must report that the release
   has every file. The *Release files* workflow runs the same check daily and fails while a file is missing from a
   latest release older than 24 hours; until the APK is there, the website does not offer it.
   `androidBuild` in `android/gradle.properties` goes back to 0 with the new `VERSION`.
4. A native-kernel change also needs `ext/astro_native/Cargo.toml` bumped (lint rule OS005). There is no
   native-wheel tag and no PyPI upload: the crate is not published (decided 2026-11-09), the downloads bundle
   their own build, and `.github/workflows/native-wheels.yml` only builds and smoke-tests the wheels on PRs.
5. Add the winget manifest folder for the version ([packaging/winget](../packaging/winget/README.md)).
6. Close the release's milestone, move what is still open to the next one, and create the one after that.

Do not tag a release without deciding to: the tag triggers builds and public downloads.

## The sample sessions (Zenodo)

Fifteen sessions (the first twelve 2026-11-02, 13 and 14 added 2026-12-04, 15 on 2026-12-09), 14 of them one per target type with 42-45 frames each; the fifteenth is a longer one (Orion Nebula 2025-12-11, 130 lights, all of the session's lights, 1.8 GB, record 25019600, built with `make_sample_session.py --max-lights 150`, hosted under its own "A longer session" card). CC BY 4.0, creator "Davenport, Tom" (Independent Researcher, ORCID 0009-0004-5561-1965; "OriginStack" until 2026-12-17, changed by metadata edit, same DOIs): see
`docs/sample-sessions.html` for the list, DOIs and checksums. Procedure, so it can be repeated or
extended (a new version of a record, another session):

A sixteenth record (25611533, 2026-12-24) is not an Origin session: the Rosette Nebula from a DWARF mini, 230 subs through
its dual-band filter and 757 without, plus a 45 + 45 starter zip; its own "With and without a dual-band filter" section.
It is not in `check_samples.py`.

A seventeenth record (25639504, 2026-12-25) is a long comet session: C/2025 R2 (SWAN) 2025-10-17, all 355 lights over
62 minutes, 4.1 GB, built with `make_sample_session.py --max-lights 400`, in the "Longer sessions" section beside Orion.
Not in `check_samples.py`. Its expected result is the comet-aligned picture, because the blended one of 2.34.0 has a
hard-edged coma on this session (the record's description says so: edit it once that is fixed). Zip with deflate level 6:
level 1 made the raw frames larger.

Considered on 2026-12-04 and dropped: a mosaic sample (M24, four tiles from 2026-09-30). Tiles 2 and 3 kept
7 of 23 and 11 of 30 frames (1-18 stars per frame, SNR ~2) and the stitched result showed tile seams and
blotchy panels; no other complete mosaic was on the drive.

1. **Choose.** Score candidate sessions with the `--quality-sweep` metric (`quality_sweep._score_one`,
   8 evenly spaced lights per session) and rank within a target type by median FWHM, its spread,
   the share rejected and the star count; settle close calls by looking at the Origin's own
   `FinalStackedMaster.tiff`.
2. **Build.** `python tools/make_sample_session.py SESSION OUT --max-lights 45 --select best`
   copies the best-scoring light of each of 45 time bins, with the session's dark, flat, bias and
   `info.json`, and removes the location, airmass, session id and camera serial (it re-reads its
   output and fails if anything is left).
   A DWARF session: add `--calibration CALI_FRAME` (copied beside OUT, telephoto files only); the
   telescope's network address (`MACADDR`, in every DWARF header) is removed too. `--first N` /
   `--last N` choose from one end of the session, so a with/without-filter pair lies close in time.
3. **Check.** `python tools/check_samples.py SAMPLES_DIR` stacks every session and compares it with
   `tools/data/samples_baseline.json` (frames accepted, target type, light time, star width, noise).
   A difference needs a look, not necessarily a fix; `--update` accepts new values.
   The combined cases are described below.
4. **Upload.** Zip each session (a README inside), write a manifest (`records`: name, Zenodo metadata,
   files; each creator `{"name": "Davenport, Tom", "affiliation": "Independent Researcher",
   "orcid": "0009-0004-5561-1965"}`), then `python tools/upload_zenodo.py MANIFEST.json`. It creates private drafts, uploads,
   verifies size and MD5 and stops. `--drafts-only` creates drafts and reserved DOIs without files;
   `--status` shows them; `--check` validates the manifest offline. The token is the user
   environment variable `ZENODO_TOKEN` (create it on zenodo.org under Account > Applications with the
   scopes `deposit:write` and `deposit:actions`); never put it in a file or a commit. An upload of
   6 GB took about 4 hours on a 0.4 MB/s link and resumes after an interruption.
5. **Publish** only after reading each draft: `upload_zenodo.py MANIFEST.json --publish`
   (all) or `--publish NAME`. It refuses a record whose draft differs from the local files.
   **A published record cannot be deleted and its files cannot change**; metadata can be edited on
   the Zenodo site, and a new version is the way to change files. `--refresh-metadata` resends the
   manifest's metadata to published records (same DOI and files).
6. **Page.** `docs/sample-sessions.html` is plain HTML (cards, schema.org Dataset markup for Google
   Dataset Search, thumbnails in `docs/img/samples/`). Edit it by hand for a new record; it is listed
   in `tools/build_site_i18n.py` (`ENGLISH_ONLY`) and in the sitemap, so `build_site_i18n.py` must
   be re-run after a change to either. It also writes every page's navigation bar and the site
   search index (`tools/site_nav.py`), so re-run it after editing any page in `docs/`.
7. **New version** (changed files: a corrected PDF, a rebuilt zip). Set the record's new `version`
   and `publication_date` in the manifest and point `files` at the new files, then
   `upload_zenodo.py MANIFEST.json --new-version NAME`. It opens Zenodo's version draft (new DOI,
   same concept DOI), removes the copied-over files that are not in the manifest or differ, uploads
   the rest and stops; read the draft, then `--publish NAME`. A rerun reuses the open draft. Without
   the manifest's state file add `--from-record ID` (the published deposition id). The earlier ids
   and DOIs stay in the state under `versions`. The whitepaper's latest version is record
   25227368 (2.31.0; concept 25110572); see below.

### Two nights combined (`c01`, `c15`)

Faults that only combining nights causes pass every single session (issues #645, #646, #647). No two
published sessions can stand in for two nights of one target: the only repeated target is the comet
(records 11 and 17), which had moved to other stars, and the Flame and Horsehead sessions share about
20% of their field, under the merge's 25% minimum. So `tools/make_combined_session.py` builds the
second night from one session, the same on every computer: the first lights unchanged, the last
lights with other settings and another sky. `check_samples.py` stacks both with `--hierarchical`.

| Case | From | Second night | Must hold |
|---|---|---|---|
| `c01_whirlpool_bright_sky` | 01, 20 + 20 of 45 lights | sky several times brighter, sloping | corner colour, flux scale between the nights |
| `c15_orion_two_exposures` | 15, 12 + 12 of 130 lights | twice the counts, cut at 65535 (the core burns out over a larger area), slightly brighter sky | no grey patch, no dark holes around stars |

Besides the usual comparison with the baseline, `tools/stack_faults.py` measures the faults, in the
linear stack and in the finished picture. Its limits are fixed: a baseline cannot accept a fault, and
`--update` leaves out a case that has one. Measured on the unfixed code at b37d3ab (2026-12-27):

| Measure | Limit | Sound | With the fault |
|---|---|---|---|
| Colourless area within 60 px of the white core, linear stack | 300 px | 0 (night 1 of `c15` alone) | 42,420 px (`c15`) |
| Bright stars in a dark hole in the picture but not in the stack | 10% | 0% (`c15` without local contrast) | 37% (`c15`), 31% (its night 1 alone) |
| Corner colour, linear stack | 1.1 x the pixel noise | 0.71 (night 1 of `c01` alone) | 1.40 (`c01`) |
| Corner colour, picture | 0.5 grey levels | 0.10 (the same night) | 3.02 (`c01`) |
| Green flux scale between the nights | within 1.25x of the built one | | 1.44 instead of 1 (`c01`) |

The flux scale was wrong in `c01` because the merge fitted it on the pixels bright in both nights, and there
most of those are burnt-out star cores: the brighter sky leaves them less room below the top count. On
another Whirlpool session changed the same way, 42 unsaturated stars gave 0.90 where the fit gave 1.58.

With the fixes (#656, #657, #660, #661) both cases hold: no grey patch in `c15`, and in `c01` a sound corner and
flux scale. Only grey beside the core counts: in the top rows of `c15`, which one night alone covers, stars burn
out at that night's own level, 376 px of grey that is no fault.

What they cannot catch: the two nights are one evening's, so seeing, pointing, field rotation (0.1
degrees) and the star positions on the sensor hardly differ, and there are two nights, not seven. The
multiplied exposure is noisier than a real one. The corner figures with the fault were measured with a
magenta glow added to `c01`'s second night, before the cause of #647 was known (an ISO 200 dark on ISO 500
lights, not the merge). The case has no such glow any more: a real one is in the raw frames, where the
merge cannot take it out. A sound result here does not show that the sessions of the issues are sound.

Run them with `python tools/make_combined_session.py SAMPLES_DIR --fetch` (only for a session that is
not in SAMPLES_DIR; it takes the needed files out of the Zenodo zip into `SAMPLES_DIR/_parts`) and
`python tools/check_samples.py SAMPLES_DIR --only c01,c15`.

**They are in the weekly run.** `c01` uses session 01, which that run downloads already; `c15` reads
445 MB of the 1.8 GB record. Measured on a GitHub runner on 2026-12-27: 111 s for that download, and 134 s
(`c01`) and 149 s (`c15`) for the runs, so 7 minutes more a week, in a job limited to 90 and on no pull
request. Zenodo's speed varies.

The flux scale of `c15` (green 2.43) is right although the case was built with 2: Orion was rising, and
the same unsaturated stars in the raw frames are about 1.2 times brighter in the last lights than in the
first.

## The whitepaper (Zenodo)

`docs/whitepaper.html` is the source; the PDF on Zenodo (concept DOI 10.5281/zenodo.25110572,
which resolves to the latest version) is printed from it. For a new version:

1. **Check it.** Every figure added or changed since the last published version, and every
   statement the code changes since that release touch, against dev-notes, code and the site's own
   tables. Point it at the new release (title block, Cite-as, abstract, Figure 1, code availability).
2. **Draft.** Build a first PDF, `python tools/build_whitepaper_pdf.py -o originstack-whitepaper.pdf`
   (headless Chrome or Edge; KaTeX comes from jsdelivr, so it needs the network), and open a new
   Zenodo version of the published record with `upload_zenodo.py --new-version` (step 7 above; the
   manifest and token as in step 4). Zenodo reserves the new version's DOI on the draft.
3. **DOI.** Put that DOI in the page's Cite-as line (the PDF header takes it from there, or from
   `--doi`), rebuild, replace the draft's file, read the draft, then publish it (irreversible).
4. Commit the page with the new DOI, so the site cites the version that is on Zenodo.

## What to check after a change

- Any change to Phase 1-3 settings: the checkpoint fingerprint (`_P1_EXTRA`/`_P23_EXTRA`, see
  `CLAUDE.md`).
- Any change to a Phase 4 step: `tests/test_phase4_snapshots.py`, and the early-step cache key.
- Any change to option help in `cli.py`: `tools/build_cli_reference.py` and the translations
  (`tools/check_translations.py`); to a website page: `tools/build_site_i18n.py`.
- Output-affecting changes: `tools/bench_phase4.py` on the held-out stacks, and
  `tools/check_samples.py` on the sample sessions.

## Known limits (so they are not mistaken for bugs)

- Everything was measured on one Origin camera unit and a few dozen sessions; other units, and other
  cameras, are less tested. Gains of the 2.21 changes: `CHANGELOG.md` and the notes below.
- Opt-in, checked on five stacks only, no comparison with truth data: `halo_removal_method=psf`
  ([halo-model](halo-model.md)), `nn_tilt_equalise` ([psf-tilt-equalise](psf-tilt-equalise.md)),
  `deconvolve_target_ratio`. The noise-map flattening of `--full-field` rims was tested on synthetic
  data only.
- Origin stacks have a clean star-width gradient along one sensor axis (12-55%, see
  [stack-optics](stack-optics.md)); `--deconvolve nn` flattens most of it.
- The research that led to 2.21, with 66 cited sources and what was tried and dropped:
  `reports/Astrophotography image quality techniques.md` and `research_notes/`. Ideas not built:
  a sensor-frame ghost and ring diagnostic, guided-filter tone mapping of bright cores, XP-based
  colour calibration, Ha/OIII extraction from the Bayer data (needs a real dual-band session).

## Where things are

`CLAUDE.md` (architecture, rules that must hold, what was tried and reverted), `dev-notes/` (per-topic
measurements), `tools/` (benchmarks, sample tools, the Zenodo uploader), `tests/`.
