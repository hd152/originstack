# Feature roadmap and parity check (2026-12-15)

An outside review of what to build next, written for the maintainer on 2026-12-15 and kept here as a snapshot. It complements [ROADMAP](ROADMAP.md), which stays the working list; where the two disagree, ROADMAP wins.

## The 8 most important items

Ranked by what each does for users now. **Verified** means checked on 2026-12-15 against this repository (main at c523f2c) or the page named; **maintainer** means the maintainer reported it on 2026-12-15 and it was not re-run for this review; **judgment** is the reviewer's reasoning. Sizes use the maintainer's scale in `dev-notes/ROADMAP.md`: S is a day or less, M a few days, L a week or more. Competitor facts come from the parity table further down.

### 1. Ship 2.32.0, Store package included

- **What:** tag v2.32.0 so the release workflow builds it, and install the Store package on a clean PC before submitting it.
- **Why (verified):** `VERSION`, `CHANGELOG.md` and the what's-new page say 2.32.0 (December 13), but the newest git tag is still v2.31.0. 2.32.0 is the release that turns on distortion correction, local normalization and desktop live stacking by default, three gaps the December 13 review found against the main desktop stackers, so shipping it closes parity gaps that are already built. The Store app's update check was fixed on December 15 (PR #422), so Store users are no longer offered the GitHub installer.
- **Effort:** S. **Risk:** Low.

### 2. Test on more cameras and on Mac and Linux

- **What:** get real sessions from S30 and S30 Pro owners, a raw mono session (not stacks made elsewhere) and a mirrorless RAW stack, smoke-test the Mac and Linux builds each release, and fix the DWARF report times while there.
- **Why (verified):** the app offers the S30 and S30 Pro at first launch (`src/camera_choice.py`). The maintainer's roadmap, reviewed December 15, now counts a Canon EOS 40D, a DWARF mini, a DWARF 3 and a Vaonis Stellina as verified, and leaves a mono set and a mirrorless RAW stack as the open camera tests. `ROADMAP.md` calls volunteer test stacks "the highest-value, lowest-effort item" and lists the Mac and Linux checks as open. DWARF mini report times are off by the time zone (`docs/other-cameras.html`). No GitHub issue has ever been filed. StackingWizard already reads Seestar, DWARF, Vaonis, Unistellar, ASIAIR and NINA frames.
- **Judgment:** a raw mono session is what item 4 needs first.
- **Effort:** S per camera and per platform, plus waiting for data. **Risk:** Low.

### 3. Fix the last bug the December 15 review found

- **What:** ~~find why the Gaia position refinement missed by about 10 px on Stephan's Quintet from October 30, 2025~~ (done 2026-12-16: the scope was pointed 5.4 deg away from its own solve; such a solve is now detected and dropped. The Bayer difference is a firmware change, not a clue).
- **Why (verified):** `ROADMAP.md` still lists it as code, S. The other two bugs from that review were fixed on December 15: RAW sessions now drop darks taken at another ISO (PR #424), and `--from-stack` keeps the formats given with `--export` (PR #423).
- **Judgment:** it gives a wrong result rather than a slow one, so it comes before new features.
- **Effort:** S. **Risk:** Low.

### 4. Stack mono cameras and filter sets

- **What:** read single-channel FITS, TIFF and RAW as greyscale, group by filter, and stack each filter into the existing `combine` step.
- **Why (verified):** OriginStack's own guide says mono frames come out wrong. Siril, PixInsight and StackingWizard handle mono, and StackingWizard stacks LRGB, Ha, OIII and SII sets per filter. Half the path exists: `ROADMAP.md` says the learned deconvolver loads mono FITS, and an SHO combine from Siril stacks was done end to end on December 5.
- **Judgment:** the biggest gap against desktop stackers, but it serves dedicated-camera owners more than smart-telescope owners.
- **Effort:** L (reviewer's estimate). **Risk:** Medium, because frame discovery decides Bayer handling for every run.

### 5. Sign the Windows and Mac downloads

> **Update 2026-12-16:** the maintainer is not using SignPath; its steps were removed from `release.yml`
> and releases ship unsigned (`CODE_SIGNING_POLICY.md`). The text below is the original review.

- **What:** the SignPath Foundation application for free signing of the Windows installer and exe was sent on 2026-12-15; once it is approved, set the repo variable and secret that `release.yml` already waits for. A Developer ID signature for the Mac app can come later.
- **Why (verified):** `packaging/README.md` says releases are unsigned until SignPath is set up, so "Windows SmartScreen and some antivirus engines flag them on first run", and that the Mac app has no Developer ID signature, so Gatekeeper blocks the first launch. The repo is already prepared: `CODE_SIGNING_POLICY.md` is linked from the README, and `release.yml` has the signing step. [SignPath Foundation's terms](https://signpath.org/terms) make signing free for projects with an OSI licence and no proprietary components, with multi-factor sign-in for the team and a manual approval for every release. [Microsoft's SmartScreen page](https://learn.microsoft.com/windows/apps/package-and-deploy/smartscreen-reputation) says a newly signed file can still show a warning until it builds reputation, which "can take several weeks and hundreds of clean installs", while unsigned files start over with every update.
- **Judgment:** `ROADMAP.md` says the funnel, not features, is the bottleneck. Signing won't remove the warning at once, but it lets reputation carry over from one release to the next.
- **Effort:** S once approved, plus two approvals per release. **Risk:** Low.

### 6. Import straight from the telescope

- **What:** let the user pick the telescope as the input and copy new frames read-only, never deleting anything on the scope. Start with a docs page on pointing the input folder at the scope's share.
- **Why (verified):** OriginStack has no network import code (no FTP or SMB client in `src/`), while the phone apps need no computer at all. Seestar's tutorial describes Wi-Fi file transfer in Station Mode, and Celestron's firmware 1.2.5171 added the Calibration directory to the Origin's FTP server.
- **Effort:** M to L. **Risk:** Medium, because vendors change firmware without notice.

### 7. Publish a colour comparison against SPCC

- **What:** on the compare page, show OriginStack's Gaia DR3 colour against Siril's SPCC on the same stacks.
- **Why (verified):** Siril, PixInsight and Seti Astro Suite Pro all offer SPCC, and Siril's own Seestar tutorial walks users through it. An SPCC-style calibration inside OriginStack is on the "tried and reverted" list, so this is a measurement, not a feature. `ROADMAP.md` already asks for a re-bench against Siril and PixInsight each release.
- **Effort:** S to M. **Risk:** Low.

### 8. Make the docs, and other people's tables, match the code

- **What:** ~~stop calling learned star removal experimental in the README~~ (done 2026-12-16, with the stale SER line), then ask comparison sites to update once 2.32.0 ships.
- **Why (verified):** the December 15 docs refresh (PR #421) fixed the stretch default, the denoiser row and the camera guide. The README's defaults table still calls learned star removal EXPERIMENTAL, though the maintainer reports it is fixed, and `docs/other-cameras.html` still says SER has no multi-point alignment. SkyStacker's comparison table (edited November 22, 2026) lists OriginStack with no distortion correction, no bad-pixel map and FITS or JPG output only, which is out of date (December 13 review).
- **Judgment:** people judge parity from those tables, so a correct one is worth as much as a feature.
- **Effort:** S. **Risk:** Low.

## Feature parity with other stackers

OriginStack as of 2.32.0 on main. Other cells come from a 2026-12-13 competitor review that checked each rival's own site or docs; the versions and the learned tools were re-checked on 2026-12-15. "Not stated" means the rival's own page does not say.

| Feature | OriginStack | Siril 1.4.5 | PixInsight 1.9.6 | Seti Astro Suite Pro 2.2.3 | StackingWizard + AstroWizard | Phone apps (Seestar, DWARF, Origin) |
| --- | --- | --- | --- | --- | --- | --- |
| Price | Free, GPL-3 | Free, GPL-3 | EUR 300 | Free, GPL-3; AI models proprietary | Free for personal use, closed, beta | Part of each scope's app |
| Platforms | Windows (incl. Store), macOS, Linux | Windows, macOS, Linux | Windows, macOS, Linux | Windows, macOS, Linux, pip | Windows, macOS, Linux | Phone or tablet |
| Smart-telescope files (**ahead**) | Reads Origin, Seestar, DWARF and Stellina folders as saved | Generic FITS; Seestar preprocessing script | Generic FITS | Generic FITS and camera raw | Seestar, DWARF, Vaonis, Unistellar, ASIAIR, NINA; not Origin | Own scope only |
| One-click finish (**ahead**) | Yes, tuned to the target | Scripts | No | No | Guided, nine steps | Yes, on the scope |
| Comets (**ahead**) | Ephemeris lookup, Larson-Sekanina, animation | Two-point motion | CometAlignment | Not checked | No | Not stated |
| Distortion and local normalization (**even once 2.32.0 ships**) | On by default in 2.32.0 | SIP distortion; overlap normalization | Yes | Not stated | Not stated | Not stated |
| Live stacking (**even once 2.32.0 ships**) | Desktop app, on by default in 2.32.0 | Yes | No | Yes | Not stated | On the scope |
| Drizzle (even) | Yes; Bayer drizzle opt-in | Yes, incl. CFA | Yes, incl. CFA | Yes, incl. CFA | 2x | Not stated |
| Colour calibration (**even on paper only**) | Gaia DR3 star colours, automatic | SPCC | SPCC | SPCC | Gaia-based star colour | Not stated |
| Gradient removal (even) | Automatic | Separate tool | MARS and gradient tools | ABE and DBE | Own or GraXpert | Not stated |
| Mosaics (**even**) | Yes, panels matched in their overlaps; tested on real captures (maintainer) | Astrometric stitching | Yes | Mosaic Master | Panels and framing walks | Mosaic mode in all three |
| Mono and filter sets (**behind**) | No; mono frames come out wrong | Yes | Yes | Not stated | Yes, per filter | Not applicable |
| AI denoise (**even**) | Learned denoiser, automatic on Origin data since 2.14.0 | GraXpert and others via scripts | MLDenoise; RC Astro tools paid extra | Cosmic Clarity | GraXpert AI | Built into all three |
| Star removal (**even**) | Learned method, opt-in; fixed (maintainer) | StarNet, separate install | RC Astro StarXTerminator, paid extra | Remove Stars | StarNet2 | Seestar AI Enhance; DWARF 3 Stellar Studio |
| Planetary (**even**) | SER, multi-point opt-in since December 15; tested on simulated video so far | Multi-point only in development docs | No | Planetary stacker for SER and AVI | No, deep sky only | Not stated |
| Straight from the telescope (**behind the phone apps**) | No; copy folders off the scope | Not checked | Not checked | Not checked | Not checked | Yes |

**Where OriginStack already leads:** raw smart-telescope frames to a finished picture in one run, native Origin support that no desktop rival has, comets, and science outputs (photometry, AAVSO and MPC reports) in the same app.

**Gaps left out of the 8:** none beyond the table. Multi-point planetary stacking landed on December 15 as an opt-in mode (`--planetary-align multipoint`, PR #426); the pull request says it has not yet been tried on real Jupiter or Saturn video, and derotation and AVI are not covered. Astro Pixel Processor, DeepSkyStacker and ASTAP are in the December 13 review; they would add no gap that this table misses.

## Not checked

- **Reddit, Stargazers Lounge, Facebook groups and Discord** were not reachable from here, so user demand comes from Cloudy Nights, AstroBin, vendor pages and the Astro Pixel Processor forum only.
- **GitHub Releases:** the releases page came back as an old stored copy and the API was not open to me, so release state was judged from git tags. Download counts were not visible, so the per-release numbers are the maintainer's own from ROADMAP.md.
- **Signing and the Store:** not visible: whether the SignPath variable is set, whether the installers are actually signed, or which version the Microsoft Store currently serves.
- **Real behaviour:** nothing was run for this review. Whether the macOS and Linux builds start and whether S30 frames work are untested here. Mosaics and star removal are shown as working on the maintainer's word (2026-12-15).
- **Undated vendor pages:** Celestron's Origin release notes and Seestar's Wi-Fi transfer tutorial carry no dates, and the Seestar tutorial does not name the protocol it uses.
- **Competitor details** in the parity table were checked on December 13. On 2026-12-15 only these were re-checked: Siril's version, Seestar tutorial and StarNet docs, Seti Astro Suite Pro's PyPI page, and an AstroBin thread showing PixInsight 1.9.6 with MLDenoise; PixInsight's own site was not re-opened. Whether the desktop rivals import straight from a telescope was not checked. ZWO's own forum threads redirected to empty pages, and a ScopeTrader article on a new DeepSkyStacker release returned a missing-page error.

## Sources

**This repository** (main at c523f2c, read 2026-12-15):

- [README.md](../README.md), [CHANGELOG.md](../CHANGELOG.md), [VERSION](../VERSION), [CLAUDE.md](../CLAUDE.md)
- [dev-notes/ROADMAP.md](ROADMAP.md), [dev-notes/maintenance.md](maintenance.md)
- [docs/other-cameras.html](../docs/other-cameras.html), [docs/whats-new.html](../docs/whats-new.html)
- [src/camera_choice.py](../src/camera_choice.py), [src/cli.py](../src/cli.py), [src/utils.py](../src/utils.py), [src/qt_app/main_window.py](../src/qt_app/main_window.py), [src/frame_discovery.py](../src/frame_discovery.py)
- [.github/workflows/release.yml](../.github/workflows/release.yml), [packaging/README.md](../packaging/README.md)
- Git tags (newest v2.31.0) and the GitHub search API for issues (none) and pull requests (#413, #414, #415 open), checked December 15.

**Pages opened for this roadmap (December 15):**

- [Celestron Origin release notes](https://www.celestron.com/pages/origin-release-notes) (undated; latest listed 1.6.6344)
- [Astro Pixel Processor forum: has anyone successfully stacked files from Celestron Origin](https://www.astropixelprocessor.com/community/camerasupport/has-anyone-successfully-stacked-files-from-celestron-origin/) (posts April to June 2025)
- [Seestar: transfer files using Wi-Fi](https://www.seestar.com/blogs/tutorial/transfer-files-using-wi-fi-on-seestar) (undated)
- [ZWO Seestar S50 FAQ](https://us.seestar.com/blogs/faq/s50)
- [Siril: processing ZWO Seestar images](https://siril.org/tutorials/seestar/) (undated stored copy)
- [AstroBin: seam lines when stacking Seestar mosaics in PixInsight](https://app.astrobin.com/forum/topic/256348/pleiades-astrophoto-pixinsight/how-to-eliminate-visible-seam-lines-when-stacking-seestar-mosaics-in-pixinsight) (September 2026)
- [AstroBin: Seestar S30 Pro stacking versus manual processing in Siril](https://ssr.app.astrobin.com/forum/topic/228562/zwo-seestar-s30/seestar-s30-pro-stacking-versus-manual-processing-in-siril) (April 2026)

**Pages opened for the parity check (December 15):**

- [Siril downloads](https://siril.org/download) (1.4.5, October 28, 2026)
- [Siril docs: StarNet star removal](https://siril.readthedocs.io/en/latest/processing/stars/starnet.html)
- [Seti Astro Suite Pro on PyPI](https://pypi.org/project/setiastrosuitepro/) (2.2.3, December 10, 2026)
- [AstroBin: PixInsight 1.9.6 on Windows, GPU acceleration](https://app.astrobin.com/forum/topic/264037/pleiades-astrophoto-pixinsight/pixinsight-196-lockhart-windows-once-again-gpu-acceleration-broken) (from November 8, 2026; mentions MLDenoise)
