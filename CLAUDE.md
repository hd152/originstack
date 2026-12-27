# CLAUDE.md

Guidance for Claude Code in this repository. History, measurements and the full module notes live in
[dev-notes/](dev-notes/); read the relevant note before re-investigating a module.

## Commands

```bash
pip install -r requirements.txt -r requirements-dev.txt     # + pytest, ruff
pip install cupy-cuda12x                                     # optional GPU (requirements-gpu.txt)
pip install maturin && (cd ext/astro_native && maturin develop --release)   # optional native module

pytest -q                       # -n auto: ~1.5 min locally; CI runs two halves (--shard 1/2, 2/2); never reaches the network
pytest tests/test_core.py::test_calculate_shift_recovery -v
python -m ruff check [--fix] .
python tools/lint_conventions.py [--git origin/main]

python originstack.py -d lights/ -o stacked.fits [-v] [--debug intermediates|registration]
python originstack.py --from-stack stacked.fits -o tweak.fits --stretch arcsinh   # Phase 4 only
python desktop_app.py                                        # Qt window (PySide6)
QT_QPA_PLATFORM=offscreen pytest -q tests/test_qt_app.py tests/test_stretch_editor.py

python tools/create_synthetic.py && python originstack.py -d synthetic_data -o ci.fits \
  --debayer-method malvar --white-balance grayworld --stack-method median   # CI smoke test
python tools/perf_budget.py [--record] [-d lights/ --label X --log perf.jsonl]
python tools/check_samples.py SAMPLES_DIR [--only 01,11] [--update]   # Zenodo sample sessions
```
- `-n auto` is not the default: xdist breaks `--pdb`/`breakpoint()` and interleaves `-s`. CI uses it.
- Lint is gated in CI and by `tests/test_lint_conventions.py`. Ruff config in [pyproject.toml](pyproject.toml), kept narrow.
  Convention linter: **OS001** `logging.getLogger("originstack")`; **OS002** optional imports in `src/` (`Pillow`, `psutil`, `cupy`, `rawpy`, `tifffile`, `av`, `astro_native`) `try/except`-guarded so they degrade gracefully;
  **OS003** (warn) no bare `print()` in library code, use `safe_print`; **OS004** (warn) every native `#[pyfunction]`
  has a test reference; **OS005** (warn, `--git`) bump `ext/astro_native/Cargo.toml` when the crate changes;
  **OS006** no `except Exception: pass` (log at debug); **OS007** no pickle in `src/` (`utils.save_arrays`/`load_arrays`).
- The pipeline's "Peak memory" counts the main process only; use `perf_budget.py` for the process tree: RSS (also
  counts mapped temp files) and private bytes (on Windows the commit charge, which RSS does not show).
- Sample sessions, `samples.yml` (weekly, never on PRs), Zenodo uploads (`--publish` is irreversible), releases:
  [maintenance](dev-notes/maintenance.md).

### Working in parallel sessions
Several agent sessions share this machine; a branch switch in `C:\source\originstack` moves everyone's tree.
- Do multi-step work in your own worktree and remove it after the PR:
  `git fetch origin && git worktree add -b <branch> ../originstack-<topic> origin/main` (same `.venv`).
- Never leave uncommitted changes in the shared checkout; `git status -sb` before any commit, reset or branch
  switch; stage files by name.
- Benchmarks and training write tens of GB (`bench_vs_siril.py` work dirs, banks under `C:\nn_work`): keep the
  logs, delete the rest once results are recorded. A nearly full temp disk changes results (Phase 1 compression).

## Architecture

[originstack.py](originstack.py) and [desktop_app.py](desktop_app.py) are thin shims over `src/` (tests import
from `originstack`). Notes: [module-notes](dev-notes/module-notes.md) (per-module history, and the full
text of table rows trimmed below), [pipeline-notes](dev-notes/pipeline-notes.md), [native-kernels](dev-notes/native-kernels.md),
[siril-comparison](dev-notes/siril-comparison.md), [phase4-quality](dev-notes/phase4-quality.md),
[research-2026-11](dev-notes/research-2026-11.md), [research-2026-12](dev-notes/research-2026-12.md).

### Modules (`src/`)

| Module | Contents |
|--------|----------|
| `gpu_context.py` | `GpuContext` (`xp` = numpy/cupy), `get_gpu()`; `--use-gpu` |
| `models.py` | `Config` (all magic numbers), `FrameInfo`, `ProcessingStats`, `RunCancelled` |
| `utils.py` | `write_fits`/`atomic_path` (every FITS output), `safe_print`, `header_get_first`, `parse_timestamp` (the one home for Origin's `-0700` offset), `embed_to_shape`, `native_status`, `progress_bar` (no `tqdm`) |
| `fits_file.py` / `fits_tiles.py` | FITS reader and writer (`from src import fits_file as fits`: `open` is read-only, change a header on disk with `rewrite_header`); Rice/gzip `.fz` tiles |
| `wcs.py` | `WCS`: TAN/SIN/STG/ARC/ZEA + SIP; anything else gives `has_celestial` False |
| `astro_math.py` / `periodogram.py` | `clipped_median_std` (bit-identical to astropy's), `mjd`, angles, precession, `Catalog`; Lomb-Scargle, BLS |
| `io_fits.py` | FITS I/O, `load_frame` (the format dispatcher), `make_master`, `populate_fits_header`, preview rendering (`render_preview_float`; stretches linear/arcsinh/ghs/masked/multiscale/seti/noisefloor/oklab/clahe), `preview_stretch_kw(args)` |
| `io_raw.py` / `io_tiff.py` / `io_xisf.py` / `io_ser.py` / `xisf_writer.py` | RAW (rawpy), TIFF, XISF read/write, SER video (virtual frames `path::index`; `open_ser` memmaps a whole file) |
| `io_avi.py` | Uncompressed AVI reader (`open_avi`: Y800/8-bit/24-bit BI_RGB/Y16, no video library; compressed AVI raises `CompressedAvi`), used by `planetary.py` |
| `io_video.py` | MP4/MOV/MKV and compressed AVI for `planetary.py` (optional PyAV): `unpack` decodes once into a temp `.osvid` (the video's own YUV planes, JSON trailer) that `RawVideo` maps; `probe` reads a few frames for the routing. Values stay gamma-encoded, so the stack is `RAWSTACK` False |
| `planetary.py` | `--planetary-align frame/multipoint` (opt-in, default off): lucky-imaging stacker for planetary SER or uncompressed AVI video, run per SER file outside Phases 1-4; multi-point alignment points with per-AP frame selection. Surface mode (`--planetary-surface`, auto when the target runs off or fills the frame): ROI is the whole frame (`roi` may be a `(h, w)` pair; `_roi_shape`), unseen pixels weight 0, coverage crop. Unlabelled 8/16-bit AVI checked for a Bayer mosaic (`detect_mosaic`; R/B order assumed, `--video-bayer`). Tools: `tools/simulate_planetary_ser.py` (`simulate_surface`), `tools/compare_planetary_modes.py`. Real test data and the credit it needs: [planetary-test-data](dev-notes/planetary-test-data.md) |
| `eclipse.py` / `eclipse_frames.py` | `eclipse` subcommand (milestone 1): brackets of a total solar eclipse to one linear HDR corona. Aligned on the corona itself (the Sun), the Moon's disk on the Moon; no noise-floor cut; bare Malvar demosaic (the usual ones bias faint signal). Simulator with a true corona: `tools/simulate_eclipse.py`. Desktop: *File > Merge solar eclipse photos…* (`RunManager.start_eclipse`). [eclipse](dev-notes/eclipse.md); real test data and the credit it needs: [eclipse-test-data](dev-notes/eclipse-test-data.md) |
| `browser_run.py` | The browser version (`docs/stack-in-browser.html`, [browser](dev-notes/browser.md)): Pyodide in a Web Worker runs `run(options, post, scratch=...)`; `install_shims` (pools and threads inline, `_posixshmem`/`_multiprocessing` stand-ins), `summarize` (the folder card, memory estimate), `build_argv` (`--offline -j 1`), `make_sink` (`UIEvents._sink` to the page); `check_picture` (`check-picture.html`: the check-up on one file as plain values, offline) |
| `android_run.py` | The Android app's Python side (`android/`, [android](dev-notes/android.md)): called by name from `EngineService.kt`, JSON in and out. No processes there (`utils.processes_available`): Phase 1 runs on threads. Its SciPy and Pillow wheels are our own builds (`tools/build_android_wheels.sh`) |
| `share_card.py` | `--share-card`: `<stem>_share.jpg`, the preview with a caption strip from the stack's FITS header (`save_final_preview`, planetary `save_result`), `--share-text`; never the observing site. After a run: `UIEvents.set_share` (`qt_app/share_bar.py`), rewritten by `restretch` |
| `planetary.py` | `--planetary-align frame/multipoint` (opt-in): lucky-imaging stacker for SER or uncompressed AVI video, per file, outside Phases 1-4; `--planetary-surface` (Moon/Sun), `--video-bayer`; weak and hot sensor pixels found from the drift (`find_bad_pixels`: check it on the Moon, craters look alike). Simulator `tools/simulate_planetary_ser.py`. Real test data and the credit it must carry: [planetary-test-data](dev-notes/planetary-test-data.md) |
| `eclipse.py` / `eclipse_frames.py` | `eclipse` subcommand: brackets of a total solar eclipse to one linear HDR corona (no noise-floor cut, bare Malvar demosaic). Simulator `tools/simulate_eclipse.py`; desktop *File > Merge solar eclipse photos…*. [eclipse](dev-notes/eclipse.md) |
| `browser_run.py` | The browser version's Python side (Pyodide in a Web Worker; `install_shims` runs pools and threads inline, `build_argv` adds `--offline -j 1`); `check_picture` runs the check-up for `check-picture.html`. See *Browser version* below |
| `android_run.py` | The Android app's Python side (`android/`, [android](dev-notes/android.md)), called by name from `EngineService.kt`, JSON in and out; no processes there, so Phase 1 runs on threads |
| `share_card.py` | `--share-card`: `<stem>_share.jpg`, the preview with a caption from the stack's FITS header; never the observing site |
| `frame_discovery.py` | `discover_frames`, `classify_frame`, `select_matching_darks`; calibration libraries beside the sessions (`discover_calibration_tree`, `cli._split_off_calibration_dirs`); DWARF calibration names |
| `robust_pca.py` | `--master-method robust_pca`, `--flat-from-lights` |
| `dark_scale.py` | Per-session dark glow scale (`--config session_dark_scale`) |
| `dark_temp_model.py` | Per-pixel dark-vs-temperature polynomial (`--dark-temp-model`) |
| `vignette_calib.py` | `--vignette-map` (built by `tools/build_vignette_map.py`) |
| `vignette_learn.py` | `--learned-vignette` (on with auto; `--no-learned-vignette`): per-camera store of session background shapes (fraction of sky), median applied per frame; `tools/learn_vignette.py` fills it from past sessions |
| `debayer.py` | Calibration, hot pixels, RCD (default) / Malvar / Menon, white balance, session CFA equalisation, `--spike-reject`, `luminance()` (use it, don't write 0.299/0.587/0.114 out) |
| `halpha_reference.py` | Survey H-alpha and IRIS dust references for DBE (`--config dbe_halpha_reference=true`, `dbe_dust_reference=true`; opt-in). Every later sky fit in Phase 4 works on `stacked - model`; the final flatten sets the stretch's `sky_ref` (`args._preview_sky_ref`) |
| `banding.py` / `trail_reject.py` / `local_normalize.py` | `--banding-removal`; `--trail-reject` (Phase 1); `--local-normalize` |
| `effective_exposure.py` | DES-style per-frame `t_eff` (`TEFFTIME`/`TEFFRATIO`); diagnostic only |
| `quality.py` / `star_detect.py` / `matched_filter.py` / `quality_sweep.py` | Quality metrics, FWHM, `estimate_bortle`; `detect_stars_matched_filter`; `--matched-filter`; `--quality-sweep` |
| `frame_processor.py` | Phase 1 workers, `quality_gate`, `phase1_uses_gpu`, `phase1_layout`, pre-gradient removal |
| `worker_pool.py` | `pool_results` (use it for a process pool over frames: survives a dying worker), `exit_with_parent` (call it in every pool initializer) |
| `frame_store.py` | Frame arrays in shared RAM or temp memmap (`--frame-store`), `HalfFloatStack`; `free_memory` (psutil's `available` counts this process's mapped temp files as used on Windows) |
| `registration.py` / `affine_fit.py` / `phase_correlate.py` / `blind_match.py` | Phase 2: shifts, affine/RANSAC, residual gate, `--elastic-registration` |
| `transparency.py` / `distortion.py` | `--transparency-min` (`to_aligned_yx` inverts `apply_transform`); `--distortion-model` (null result on Origin) |
| `stacking.py` | Combines, drizzle, lacosmic, `run_stacking_phase`; numpy combines share `_tile_grid`/`_combine_tiles` |
| `outlier_masks.py` | `--outlier-masks` (opt-in): whole outlier regions per aligned frame replaced by the median of all frames, before the combine |
| `quick_look.py` | Desktop only: quick-look preview after registration; failures logged and swallowed (not a cancel) |
| `proper_coadd.py` | Zackay-Ofek proper coadd, default (`--no-proper-coadd`); `_PSF_FLOOR` in every PSF kernel; needs scipy's private FFT binding (`_fft_with_out`, renamed in scipy 1.18); partial sums (lanes) give the same bits however many run at once; `suppress_core_ringing` puts bright cores back from the normal stack. `--gpu-coadd` (opt-in, wgpu) is not bit-identical and not a general speed-up: [gpu-coadd](dev-notes/gpu-coadd.md) |
| `imagemm.py` | `--imagemm N` (opt-in): ImageMM joint restoration after the proper coadd, in <= 8 seeing groups; writes `<stem>_imagemm.fits` beside the stack, never the stack or photometry. Keep FFT inputs float64 and Huber weights off (measured). [research-2026-12 #13](dev-notes/research-2026-12.md) |
| `cfa_drizzle.py` | `--cfa-drizzle` (opt-in, not recommended on Origin) |
| `full_field.py` | Stack beyond the common crop (default, FRAC 0.5; skipped with drizzle, comet, elastic, uncertainty map); reads each frame once per pass |
| `merge.py` / `mosaic.py` | `--merge` and hierarchical combine (`merge_previous_stacks`); `--mosaic` |
| `stream_stack.py` / `live_stack.py` | `--stream`; `--live` |
| `frc.py` / `noise_validation.py` / `noise_model.py` | FRC, SSNR, per-scale risk; odd/even maps (`--noise-validate`); measured gain + correlated noise for photometry |
| `moving_objects.py` | `--moving-objects[-stack]` |
| `synthetic_tracking.py` | `--synthetic-tracking`: shift-and-add search for movers below single-frame detection (experimental) |
| `detail_check.py` | `--detail-check`: Phase 4 on the odd/even halves (`args._halves`, `args._want_halves`), per-band agreement map -> viewer overlay. Skipped after checkpoint resume, `--merge`, drizzle, comet |
| `checkup.py` / `checkup_measure.py` / `checkup_report.py` | `checkup FILE\|FOLDER` subcommand and `--checkup`: measurements, then `LIMITS` (per telescope family) and wording, then one HTML page + JSON; desktop `qt_app/checkup_dialog.py`. A new check returns a `Result` and gets a fault-injection test in `tests/test_checkup.py`. Findings are `i18n.T_()` templates, whole sentences only. [checkup](dev-notes/checkup.md) |
| `known_asteroids.py` | `--field-check`: known asteroids to V 18 measured on stacks cut along SkyBoT's predicted paths at the end of Phase 3 (`run_stacking_phase(track_known=)`, `args._known_tracks`), because the blind search needs 5 sigma per frame. Seen = whole-session SNR >= 8 within 3" of the prediction and two parts of the session moving with it (a fixed source fails). Site parallax applied locally: never send the site |
| `field_check.py` / `survey_compare.py` | `--field-check`: Gaia brightness changes, new sources (Pan-STARRS), known asteroids and mover tracks, MPC ADES report (needs `--mpc-observer` and a camera profile `telescope`; no single-position objects, none from DWARF times); viewer "Findings" marks |
| `mpc_report.py` | The MPC observatory-code request over several sessions, from the positions in `*_field_check.json` (`progress`, `write_request`; the MPC's rules in its docstring); guide in `qt_app/mpc_dialog.py`. Nothing is sent |
| `origin_compare.py` / `shared_stars.py` | Compare with the Origin's own `FinalStackedMaster.tiff` (default, `--no-origin-compare`): gain from aperture star flux, `common_star_fwhm` |
| `animation.py` | `--animate`: binned frame groups (`args._anim`) -> `<stem>_animation.webp/.gif` around the comet or first mover |
| `stack_input.py` | Reading a stacked image for `--from-stack` / desktop *Open a stacked image* |
| `frame_report.py` / `aavso_report.py` | `--frame-report`; `--aavso-report` |
| `previous_stacks.py` / `drop_files.py` / `self_update.py` | Desktop helpers (toolkit-free): earlier stacks for `--merge`, drop handling, in-app update |
| `session_report.py` / `session_info.py` / `dither_report.py` / `aberration.py` | `--session-report`; `info.json`, stack WCS; `--dither-report`; `--aberration-report` |
| `postprocess.py` | Phase 4 `postprocess_stack`, `_postprocess_early` (cached), `StepSnapshots`, `PHASE4_TOGGLES` |
| `background.py` | Mesh/DBE/wavelet/plane background, sky residual, edge bands, blurs. `--bg-method plane` is chosen by `--auto` for a galaxy that runs off the frame (`postprocess._apply_auto_plane_background`), else opt-in |
| `denoising.py` / `wavelet.py` | Directional wavelet (default), ACDNR, bilateral, aniso, `shrink_stars`, local contrast, chroma NR; native `wavedec2` |
| `nn_denoise.py` | `--denoiser nn` and `--deconvolve nn` (U-Net on native `nn_conv3x3`; `nn_deconv_blend` 0.75, galaxies 0.35 under `--auto`; off-Origin guard `nn_stack_guard`). Score star colour on the linear output (`*_lin`). [nn-deconv-runbook](dev-notes/nn-deconv-runbook.md) |
| `survey_fusion.py` | `--deconvolve survey` (opt-in): `--deconvolve nn`, then a fusion U-Net with the field's Pan-STARRS image as prior (cached in `ps1_cutouts/`); discloses itself in the output headers; falls back to nn with a note. Never the default (agrees with the data less than v4.1). [survey-fusion-runbook](dev-notes/survey-fusion-runbook.md) |
| `sky_mottle.py` | `nn_sky_smooth` (config, default on): damps the 4-32 px sky blotches both networks leave, after the blend; off for `--nn-uncertainty` and the survey fusion. [research-2026-12 #17](dev-notes/research-2026-12.md) |
| `nn_uncertainty.py` | `--nn-uncertainty`: conformal per-pixel half-width map of `--deconvolve nn`; `CALIBRATION` per blend. Recalibrate when the NN weights or the Phase 4 call change |
| `psf_field.py` / `psf_deconvolution.py` | PSF across the field, `equalise_tilt` ([psf-tilt-equalise](dev-notes/psf-tilt-equalise.md)); RL / RL-SV / TV / FISTA |
| `star_removal.py` / `star_repair.py` / `star_n2n.py` | `--remove-stars` (`<stem>_starless.fits` + `.jpg`; `--remove-stars-method nn` runs a quiet second Phase 4 on the starless stack and keeps the nucleus under `--galaxy-mode`, and Gaia DR4 galaxies), `--starless-process`, `--layered-stretch`, `--repair-stars` ([star-n2n runbook](dev-notes/star-n2n-runbook.md)) |
| `gas_layers.py` | `--gas-layers` / `--gas-with` (opt-in): stacks without and with a dual-band filter split into starlight, hydrogen and oxygen by the field's star colours. The main FITS stays the regular stack; Phase 4 adds `args._gas`. [gas-layers](dev-notes/gas-layers.md) |
| `spectrum.py` / `spectrum_cli.py` | `spectrum` subcommand (experimental until tried on real grating frames): star spectra from raw grating frames, outside Phases 1-4, no debayer or warp. `calibrate_lines` must refuse rather than guess: re-measure on `tools/simulate_spectrum.py` before changing a veto rule. Desktop `qt_app/spectrum_dialog.py`. [star-spectrum](dev-notes/star-spectrum.md) |
| `source_separation.py` / `exposure_fusion.py` | `--nmf-separate`; `--hdr-blend-mode fusion` |
| `uncertainty.py` | Monte Carlo Phase 4 uncertainty, confidence map, `--error-aware-stretch` |
| `color_calibrate.py` / `photometric_calibration.py` | Gaia colour calibration on the linear stack (default, `--no-color-calibrate`) |
| `channel_combine.py` | `combine` subcommand: LRGB/RGB/SHO/HOO, SCNR, `--continuum` |
| `filter_sets.py` | Mono cameras and filter sets: filter names, folder filters, mono camera names, `--mono`, which colour pictures per-filter stacks make |
| `difference_imaging.py` / `transient_triage.py` / `transient_crossmatch.py` | ZOGY (`--transient-detect`; each epoch's sky surface removed, `_sky_surface`); CNN triage (numpy ONNX reader); catalogue labels per candidate (SkyBoT in the epoch the change points to, VSX, Gaia), advisory |
| `photometry_core.py` | `aperture_photometry_batch`, shared WCS helpers |
| `gaia_dr4.py` | Gaia DR4 per field (cached in `gaia_dr4/`, `ORIGINSTACK_NO_GAIA_DR4`): galaxy candidates for the nn starless image (`protect_galaxies`), variables (G scatter > 0.03 mag) left out of calibrations. DR4 `source_id`s differ from DR3's: match by position |
| `camera_profile.py` | Camera from the headers; `src/data/camera_profiles/<model>.json` (Origin178, Origin678C = Mark II, DWARFminiTele, SeestarS50); `resolve_camera`, `verify_gain` ([camera-profile](dev-notes/camera-profile.md)) |
| `halo_model.py` | Gaia-anchored halo subtraction ([halo-model](dev-notes/halo-model.md)) |
| `photometry.py` / `photometry_timeseries.py` / `lightcurve_analysis.py` / `gain_ptc.py` | Photometry, time series, light curves, PTC gain |
| `bayer_photometry.py` / `lightcurve_detrend.py` | `--photometry-bayer` (raw Bayer samples, R/G1/G2/B, no warp); `--lightcurve-detrend` (EPD, then TFA; written beside the originals) |
| `double_star.py` | `--double-star auto\|RA,DEC`: joint two-star fit on every registered sub (`<stem>_double_star.csv`) |
| `double_star_survey.py` | `--double-star all`: every WDS pair in the field (catalogue file from the USNO, cached beside the star index), identified in Gaia at tonight's date, fitted on up to 15 time groups; error = scatter + what the same fit gets wrong on ordinary Gaia neighbours (`control_pairs`). [comet-and-double-stars](dev-notes/comet-and-double-stars.md) |
| `comet_measure.py` | `--comet-measure`: comet magnitudes, colour, coma profile, A(theta)f-rho and positions from the registered frames (the track comes from `run_comet_registration_phase`, with or without comet mode). Gaia stars are masked, only as deep as a crowded field allows. [comet-and-double-stars](dev-notes/comet-and-double-stars.md) |
| `observing_geometry.py` | Alt/az, airmass, parallactic angle (closed forms, no IERS) |
| `plate_solve.py` / `local_solve.py` / `annotation.py` | Solver dispatch; built-in Gaia-tile solver; `--annotate` (SIMBAD) |
| `prefetch.py` | Background Gaia tile + first colour-calibration cone fetch; `_settle_stack_wcs` waits at most 10 s. Gaia TAP can take a minute: never wait long on it |
| `net_query.py` / `gaia_cache.py` | All HTTP (`--offline` guard); local cache of brightest-first Gaia cones |
| `target_inference.py` / `auto_settings.py` | Target from headers/folder/SIMBAD; `--auto` advisor |
| `checkpoint.py` / `cleanup.py` | Checkpoint/resume + `stack_fingerprint`; temp-file registry |
| `pipeline.py` | `stack_target`, `postprocess_from_stack`, `save_final_preview` |
| `cli.py` / `health_check.py` | `process_directory`, `parse_args`, `main`, `_build_masters` (removed flags are hidden `_RemovedFlag`s); `run_health_check` |
| `run_process.py` | The desktop app's runs in a spawned process (default; `ORIGINSTACK_RUN_IN_PROCESS=1` for the old thread); state changes go over a pipe to the window's `UIEvents`, and the finished Phase 4 session stays there (`CALLS`). A new `UIEvents` publish method must be `@_forwarded` or use `_deliver`, and be listed in `run_process.EVENTS` |
| `ui_events.py` / `desktop_control.py` / `native_dialog.py` / `notify.py` / `desktop_common.py` / `desktop_startup.py` | Desktop event sink (`restretch`, `live_stretch`), form-from-argparse + `RunManager`, dialogs, notifications, shared labels, `_fatal`, `_run_headless` |
| `qt_app/` | The PySide6 window: `form_model.py` (all Setup state), `setup_form.py`, `viewer.py`, `stretch_panel.py`, `finish_panel.py`, `main_window.py` and dialogs; `animation_dialog.py` uses Pillow frames (no `QMovie` in the packaged app) ([qt-ui](dev-notes/qt-ui.md)) |
| `sky_archive.py` / `archive_search.py` / `archive_cli.py` | `archive` subcommand and *File > Sky archive…* (`qt_app/archive_dialog.py`): SQLite database of the stars of finished stacks from any program (`measure_stack`), searched for brightness changes, new sources (`check_pictures` looks at the pixels: a star the detector missed is not absent) and known asteroids. Fields grouped by image scale, not telescope name. `TryAgain` (a server is down) is never remembered; `CannotUse` is. [sky-archive](dev-notes/sky-archive.md) |
| `measurements.py` | Reads the science CSVs back for the desktop *Measurements* tab (`qt_app/results_panel.py`): `COLUMNS` per kind; a renamed CSV column must be renamed there |
| `stretch_editor.py` | Stretch editor numbers (plain numpy): `controls_for`, histogram, markers, `subsample`; look files (`--look`, `<stem>_look.json`); `PLANET`: the display of a planetary stack (`planetary.display`, settings `PLANET_KEYS`; [finish-editor](dev-notes/finish-editor.md)) |
| `finish.py` | After the stretch: detail at three sizes, curves, saturation, six hue bands (*Finish* tab, `--look`); star-safe (line openings) and noise-safe (`_Noise`: the linear noise place by place, not the sky's alone) without masks ([finish-editor](dev-notes/finish-editor.md)) |
| `i18n.py` | `_()`/`N_()`, `src/locales/<code>.json` keyed by English |

### Pipeline
1. **Phase 1** (`frame_processor.py`): load, calibrate, hot pixels, debayer, white balance, quality metrics, gates; parallel.
2. **Phase 2** (`registration.py`): pyramid + FFT subpixel shift, optional affine (`credible_fit`: any field rotation when many stars agree and the frame's centre stayed near, else only small moves: `AFFINE_SUPPORT_*`, `MAX_REALISTIC_SHIFT_FRAC`, `AFFINE_MAX_ROTATION_DEG`; past that angle `calc_common_crop` takes the largest rectangle inside every footprint), blind-match rescue, residual gate (relative fallback; with `--elastic-registration` a failing frame is re-scored after its field on held-out stars, `elastic_residual`), optional elastic field.
3. **Phase 3** (`stacking.py`): warp into the common crop and combine; proper coadd by default.
4. **Phase 4** (`postprocess.py`): hot pixels, star mask, DBE/mesh, chroma NR, sky floor, sky residual, pedestal, denoiser (wavelet default; under `--auto` the learned `--deconvolve nn` replaces it on Origin data and galaxies, behind `nn_stack_guard` on other cameras), `--deconvolve`, star reduction, local contrast, edge bands, final flatten + neutralise. `--skip-step NAME`; `--linear-only` leaves the phase out (the Siril script's default; never saved to `_config.toml`, which `--from-stack` reads). Preview stretch default `--stretch-color preserve` (curve on luminance; `channel` whitens cores).

## Rules that must hold

**Settings, checkpoints, `--from-stack`**
- `stack_fingerprint` hashes lights, calibration files and Phase 1 (`p1`) and Phase 2-3 (`p23`) settings, before `--auto` mutates `args`. A new Phase 1-3 attribute outside those CLI groups goes in `_P1_EXTRA`/`_P23_EXTRA` (Phase-4-only members of the groups in `_P23_IGNORE`), or a stale checkpoint is reused. `tests/test_fingerprint_coverage.py` enforces it (`NOT_PIXEL_AFFECTING` for settings that cannot change the stack).
- Changed Phase 2-3 settings resume from `phase1.json` (all frames Phase 1 accepted), never from a later phase's
  `final_indices`. `reload_accepted_frames` returns the frames it lost; the caller drops them.
- `--from-stack` never writes its input. The early-step cache key comes from `_postprocess_early`'s source (`_early_args_read`): a new local crossing that boundary joins its return value; names read only for side-file paths go in `_EARLY_KEY_IGNORE`; a step writing a side file there makes `_early_cache_usable` false. `save_effective_config` writes lists too (`skip_step`) and strings through `_toml_str`.
- `--from-stack` accepts foreign linear stacks (`stack_input.load_stack_any`: FITS/TIFF/XISF, 0..1 floats scaled to 65535, 8-bit refused) but refuses OriginStack's own post-processed output (`_refuse_own_processed`); a possibly-stretched image is only warned about. `pipeline._settle_external_stack` finds camera, WCS and runs `--auto` on N copies of one pseudo-frame.
- Saved configs bake in `--auto`'s choices as if user-set. `--auto` runs after Phase 1, so its presets must not set a Phase 1 attribute (`TestNoPhase1Settings`).
- `--auto` mutates the shared `args`; `cli._snapshot_args`/`_restore_args` reset it per target (copying mutable containers, deleting created attributes; `tests/test_auto_state_isolation.py`).
- `_want_combine_sessions` honours a `combine_sessions=True` value from a saved config, not only argv.

**Linear data**
- The main output FITS is the linear pre-Phase-4 stack (`RAWSTACK=True`, `NFRAMES`/`INTGTIME`/`TOTEXP`); `--merge` and `--transient-detect` refuse inputs without it. Photometry, colour calibration and difference imaging run on the linear stack only.
- `--merge` stacks go in once: `stack_target` skips them under `args._defer_phase4`, and the final combine takes them
  (`cli._merge_stacks(earlier=...)`, never as the reference), by FILTER in a filter-split run
  (`_earlier_stacks_by_filter`), as a panel in a mosaic, by kind in gas layers (`tests/test_merge_once.py`).
- `--merge`: gain from pixels bright in both (never 1 for one failed channel: its weight is judged after the gain), sky offset as a robust quadratic surface (`_sky_offset_surface`; a constant left seams), clipped samples left out where another night did not clip (`_leave_out_clipped`; the night with the highest ceiling stays, made neutral, where all did), inverse-variance mean per footprint, `embed_on_canvas` before registration and `warp_onto` after (never cut a larger stack first), headers summed, no `--drizzle-scale > 1`. Hierarchical combine uses the same code, reference = most `INTGTIME`, Phase 4 once on the result (`args._defer_phase4`).
- Pooling vs splitting sessions follows predicted field rotation (`_predict_rotation_spread`, 3 deg); lights come from `discover_frames`, never a glob.

- `stack_target` saves the linear stack to `<stem>_checkpoint/linear_stack.fits` before Phase 4 and makes it the output
  when the run fails later (`_rescue_linear`); a cancelled run drops it and leaves an earlier output alone. Write FITS
  outputs with `utils.write_fits`, never `hdu.writeto(path, overwrite=True)`.

**Phase 4**
- A Phase 4 step that writes a file or uses the network goes in `uncertainty._QUIET_OFF`.
- A new resumable step after the early block needs `_at('name', enabled)` first in its `if`, entries in `SNAP_STEPS` (run order) and `PHASE4_TOGGLES`, and a label in `desktop_app._PP_STEP_LABELS` (+ catalogs). `tests/test_phase4_snapshots.py` requires resumed == full run; state outside `stacked`/`_dn_stars`/`args._preview_noise_scale` is not snapshotted.
- Nothing right after DBE (e.g. `reduce_chroma_noise`) may clip negatives: the sky is centred on zero.
- DBE samples each channel against its own sky (`background._channel_sky`).
- Stretch one image; never recombine separately stretched layers.
- Never rebuild RGB as `img * new_lum / lum` on sky-centred data (lum ~ 0 gave 1e18); fade to an additive change near zero.
- The preview white point (p99.5) clips star cores by design; an extended region above it (connected area >= `Config.PREVIEW_ROLLOFF_MIN_AREA`, 0.02% of the frame; gate on connected area, not blurred fraction) is rolled off (`io_fits._preserving_preview`) on every `--stretch-color` path. The faint-wing lift is for nebulae only (`black_sigma <= 0`).
- Preview JPEGs take their settings from `io_fits.preview_stretch_kw(args)`; never hand-build the kwargs.

**Memory and streaming**
- `src/__init__.py` sets `OPENBLAS_NUM_THREADS=1` before numpy loads, or every process reserves 1 GB on a 16-thread
  CPU: no numpy import there, nor in an entry point above its first `src` import (`tests/test_memory_use.py`).
- Never hold all frames in memory unless `frame_store` decided they fit (available RAM minus 20% of total minus the worker reserve); Phase 1's threaded loader keeps only a bounded window of raw frames ahead of its workers (`_FramePrefetcher`). Output is bit-identical across RAM/disk placement (`tests/test_frame_store.py`).
- The aligned stack is float16 by default (`HalfFloatStack`, `--aligned-stack full` off); every read decodes into a fresh float32 array. A new consumer of `mem_aligned` reads by frame/band or joins the exclusions in `stacking._half_stack_wanted` (`tests/test_half_aligned_stack.py`).
- Where temp files cannot be memory-mapped (`frame_store.CAN_MAP_FILES`, false in a browser, where a mapped file is copied into the 4 GB WebAssembly heap), an array created with `frames_ok=True` (Phase 1's RGB/luminance, the float16 aligned stack) is a `_FrameFileArray` (one file per frame, or regions of `frame_store.SCRATCH`, the tab's private-disk file) and every other array goes to RAM. A new frame-indexed consumer reads and writes whole frames or row ranges (`a[j]`, `a[j, r0:r1]`), never relies on writing through a view. `fits_file` falls back from `np.memmap` to reading on `OSError`.
- `--temp-dir` can be a folder of the user's own images: `cleanup._ORPHAN_PATTERNS` holds only names no person would
  use, and per-session stacks live in `cleanup.session_stack_dir(directory)` (locked for one process; a second
  run of that folder gets its own), never straight in the temp folder.
- Shared-memory arrays open in workers with `track=False`. A combine over a disk-backed stack goes through `stacking._combine_in_bands`. `frame_store` refuses an array the temp disk cannot hold (`FrameStoreSpaceError`).
- Long per-frame loops report through `ui_events.progress` and check `args._cancel_event`; an `except Exception` around them re-raises `RunCancelled`. Pools shut down with `cancel_futures=True`.

**Native (Rust) kernels** ([ext/astro_native/](ext/astro_native/), [native-kernels](dev-notes/native-kernels.md))
- One module per domain under `src/`, items `pub(crate)` re-exported from `lib.rs`, each module `use crate::*;`, new `#[pyfunction]`s registered in the `#[pymodule]`. Shared helpers: `stats` (add order statistics there), `lanes` (sort and clip 8 pixels at once), `parallel::par_rows`, `avx2_twin!` (a conditional stored back in place can become `vmaskmovps`, ~10x slower on AMD: use `_mm256_min_ps`/`_max_ps`). Every `unsafe` has a `// SAFETY:` comment, every `unsafe fn` a `# Safety` doc.
- Every kernel has a numpy fallback and a parity test in `tests/test_native.py`.
- Default is bit-identity with numpy: same f32 ops and order, no FMA (round Python scalars to f32 first; even-count median is `(a+b)/2` in f32). Where impossible, say so and test with a tolerance. Exception: `nn_forward` uses FMA by default (`ORIGINSTACK_NN_FMA=0` off).
- Measure numpy's real baseline before porting; ports win only where numpy is wasteful.
- Release builds target baseline x86-64 (never `target-cpu=native`); SIMD via run-time `is_x86_feature_detected!`.
- `panic = "unwind"` stays: pyo3 turns a Rust panic into a Python exception instead of ending the process.
- Bump `Cargo.toml`'s version (the only place it lives) on crate changes; after swapping a wheel confirm `astro_native.__version__`. In Git Bash `$TEMP` is a backslash path: use a POSIX path for `pip install`.
- When shimming `_native` in a test, capture the real module first (a self-delegating wrapper recursed silently).

**Experiments and profiling**
- Spawned pool workers don't inherit monkeypatches: load hooks via `sitecustomize.py` on `PYTHONPATH`.
- `--from-stack` and `tools/bench_phase4.py` reuse `<stem>_phase4cache.npz` while settings match: delete it between runs that patch an early-step `Config` constant.
- Profile with nothing else running (timings move up to ~40%).
- Compare with Siril by shared-star widths, per channel, at matched resolution (`tools/bench_vs_siril.py`, `--os-args=...`); never single-frame FWHM against stack FWHM. Noise needs a gain from star flux (`origin_compare.channel_gains`), never from smoothed pixels; time to the stack needs `--same-work`.

**Packaged app / network**
- `src/` never imports astropy (`tests/test_no_astropy.py`; the packaged app does not hold it). It is a test tool (`requirements-dev.txt`): new FITS, WCS or time code is checked against it in `tests/`.
- All HTTP goes through `net_query`'s `_http_*` helpers. The default run queries SIMBAD; keep README "Network use" accurate.
- Every desktop failure path goes through `_fatal()` (no console in the windowed exe).

**Desktop app (Qt)**
- One value per `dest` lives in `qt_app.form_model.FormModel`; widgets mirror it. `read_form` submits only changed-from-default dests (submitted = explicit, `--auto` stops tuning it). A dest shared by two flags takes its last action's field.
- Stacking / Science (`FormModel.app_mode`): a setting the mode does not use is neither shown nor submitted (`in_use`), and keeps its value. Measuring flags live in `cli.py`'s `Science` group, outside the fingerprinted groups. [qt-ui](dev-notes/qt-ui.md)
- Simple / Advanced (`FormModel.simple`) only hides: it never changes `in_use`, `read_form` or a value, and Simple says
  when settings it does not show are changed (`changed_out_of_sight`). Decide for each new widget whether Simple shows it.
- Single-letter shortcuts are scoped to the picture widget.
- Background work emits Qt signals from a `threading.Thread`; only the GUI thread touches widgets. Only the newest live-stretch request is shown; Phase 4 re-run, `restretch` and the live editor share `fs['kw']`.
- The live stretch renders a point-sampled reduction (`stretch_editor.subsample`), never an average, with its area ratio passed as `pixel_scale` (pixel-count rules); `tests/test_stretch_editor.py`.
- The finishing is one key, `finish`, of the stretch kwargs (`fs['kw']`): settings only, a neutral state returns the same array. Only the slots `final` and `live-stack` take it. The reduced copy takes its detail layers from the full picture (`finish.FullPicture`); layers made from sampled pixels were off by up to 2.5x.
- `ghs_b`/`ghs_sp` are inert on a frame-filling nebula while `nebula_auto` is on (*Auto-lift* switch): a bright one (the roll-off case) or, under a nebula preset (`black_sigma <= 0`), a diffuse one whose star-filtered emission covers >= `PREVIEW_DIFFUSE_NEBULA_FRAC` (5%) of the frame (`io_fits._diffuse_extent`, 8x8 block medians). The white point stays >= `PREVIEW_WHITE_MIN_SIGMA` (50) sky sigmas above the sky; after the nn denoiser/deconvolver that sigma is pre-denoise sigma / sqrt(`noise_scale`), floored at `PREVIEW_WHITE_FLOOR_DENOISED_MIN` (0.5); `stretch_editor.white_value` passes `noise_scale` the same way.
- `white_pct` None is automatic: 99.5, raised to `PREVIEW_NEBULA_WHITE_PCT` (99.97, or the highest of its steps the curve can follow) only in the diffuse nebula case, which is decided at 99.5 first (deciding at 99.97 rendered nebulae black). Keep the None in `fs['kw']`; never store the resolved number.
- Frames left out: `--exclude-frames` (Phase 1 group) or the desktop review pause (`args._review_hook` after `quality_gate`, `frame_processor.apply_frame_review`).
- Don't name a QWidget attribute `metric`, `size`, `width` etc. (shadows Qt methods).
- The viewer works in real-image (scene) coordinates (`ImageView.set_image(img, logical_size)`; `UIEvents.full_view()` when zoomed).
- Qt tests: `QT_QPA_PLATFORM=offscreen` (Windows screenshots also `QT_QPA_FONTDIR=C:/Windows/Fonts`); CI installs `libegl1 libgl1 libxkbcommon0 libdbus-1-3 libfontconfig1`.

**Translations**
- Every user-visible desktop string goes through `_()` (`N_()` in module-level tables). Keys stay English; never translate submitted/compared values (group titles, dests, choices). Log, progress and CLI stay English.
- Setup-form text is looked up by its English: changing help in `cli.py` makes translations stale. `python tools/i18n_strings.py [--missing <code>]`; `python tools/check_translations.py` must pass.
- After editing any page in `docs/`, run `python tools/build_site_i18n.py` (a test checks staleness): it writes the navigation bar and `docs/search-index.json` (both from `tools/site_nav.py`; a new page goes in its `MENUS` and in `ENGLISH_ONLY`) and the translated pages. Never edit between the `<!-- i18n:nav -->` markers. On the translated pages, new paragraphs need `i18n/site/<code>.json` entries. Never edit `docs/<lang>/` by hand.
- Translations are machine-drafted and unreviewed.

**Domain conventions**
- Any input file can be damaged. `discover_frames` drops one whose header cannot be read; one with a readable
  header but cut-off pixels stays in the lists, so never load `lights[0]` or `frames[0]` unguarded
  (`pipeline._first_readable_light`, `io_fits.make_master(left_out=...)`; `tests/test_unreadable_files.py`).
- A single-file calibration master is pre-averaged: `cli._flat_smooth_sigma` blurs it `Config.FLAT_SINGLE_MASTER_SIGMA` (4 px); `15 // sqrt(n)` only from n = 2.
- Calibration is `light - bias - scale * dark + scale * bias` (dark holds the bias; `cli._reconcile_dark_pedestal`). `--dark-temp-model` fits darks of one exposure, refuses beyond `MAX_EXTRAPOLATION_C`; `cli._guard_dark_calibration` drops a dark that would change a light by more than it holds ([tests/test_dark_calibration.py](tests/test_dark_calibration.py)).
- Wavelet and NN denoisers assume one noise sigma: with `--full-field` they flatten by `args._noise_rel` (`--from-stack` reads `<stem>_coverage.fits`). The wavelet denoiser uses each band's own sigma.
- Phase 4 steps needing sky position read `pipeline.stack_header_for_phase4(args)` and fall back with a note.
- Origin FITS have RA increasing with +x; `info.json`'s solve is the *first* sub's. `pipeline._settle_stack_wcs` maps and refines it (`local_solve`, `--no-wcs-refine`) into `args._stack_wcs`; one the refine cannot fix is checked against Gaia and, when for another field, rejected (`SessionInfo.wcs_rejected` makes `has_wcs` false everywhere). A WCS on the `(3, H, W)` cube uses `naxis=2`.
- Catalogue TAP queries need `ORDER BY phot_g_mean_mag` (`TOP n` alone is arbitrary).
- Origin `EGAIN` is ~5x too high; photometry uses the measured gain (`noise_model` / PTC / camera profile).
- Registration RANSAC is seeded (`_RANSAC_SEED`); session reports use the frame centre's displacement.
- A flat's `DATE-OBS` is `'0-00-00T00:00:00'`: take light headers from `discover_frames`. Validate `TIMEZONE` as `+/-HHMM`.
- Test a reader against files as *other* programs write them, not only this project's writers (`tests/test_foreign_formats.py`; `siril-cli` is a good referee). `load_frame` puts 0..1 float frames on the 0..65535 scale (`to_adu_scale`, `hdr['_ADU_SCALE']`); `filter_sets._settle_bayer_origin` rewrites `BAYERPAT` to the first stored pixel's pattern (`XBAYROFF`/`YBAYROFF`/`ROWORDER`), so nothing else may read those keywords.
- Mono SER/XISF become 3 channels at load. Other 2-D frames are mono only when `io_fits.mono_reason` says so (BAYERPAT MONO, a FILTER with no BAYERPAT, a mono camera name); `filter_sets.annotate_header` adds `--mono` and a filter-named folder to the header first, in every loader and in frame discovery. Otherwise a 2-D frame is a Bayer mosaic.
- `--use-gpu` stays opt-in; GPU arrays go through `to_host` before numpy-only calls. cupy is imported only for `--use-gpu` (`gpu_context._import_cupy`); host-array steps pick their module from the array (`debayer._array_module`), not from `gpu.active`: the stack must stay bit-identical to a CPU run.
- Comet mode (`run_comet_registration_phase`, `blend_comet_star_stacks`): [module-notes](dev-notes/module-notes.md#detail-moved-out-of-claudemd).
- Cancel is cooperative (`args._cancel_event`, checked at frame and phase boundaries through registration, stacking and Phase 4, and between targets; a running native/numerical operation is not preempted). Desktop close cancels and waits up to `MainWindow.CLOSE_GRACE_MS` (15 s; a second close quits at once), then leaves through `_shutdown_and_exit`. An `except Exception` around a cancellable loop (uncertainty realizations) re-raises `RunCancelled`.

### Tried and reverted: don't retry blind
Full entries: [module-notes](dev-notes/module-notes.md) (end of file) and the linked notes. Unmerged experiment
branches are kept as `archive/*` tags (`git tag -l 'archive/*'`), not branches.
- **Native/speed:** fused one-sort quality stats; scalar sort-based MAD clip / u32 keys (sorting 8 pixels at once works: `lanes.rs`); neighbour-predicted selection, radix median; rustfft `rfft2_batch`, Moffat closed-form spectrum, batched/AVX2 coadd accumulate; `FILE_ATTRIBUTE_TEMPORARY`; Phase 1 arrays in RAM, write-behind, reused slots, faster compressed writes (memory-bandwidth bound), float16 frame files instead of LZ4 (no gain over a whole run); pre-touching frame-store pages; PSFs inside the alignment loop; auto-vectorised or two-pixel Lanczos warp (intrinsics work); planar white balance; RCD per-site stages or without a buffer pool; subsampled medians for CFA equalisation; CPU/GPU split of the proper coadd; NN forward pass on wgpu; widening `--use-gpu`; `--stream` as the low-memory path.
- **Calibration/optics:** `--cfa-drizzle` default, kernel-regression Bayer merge, demosaic-free luminance, ubercal flat; PSF-matched demosaic; more of the master dark's pattern; camera-wide CFA prior; per-unit bad-pixel/vignetting library; radial lateral-CA model; tile-aware proper coadd; per-tile transparency weights; flickering-pixel weights; `--flat-from-lights` under `--auto`; variance-vs-signal slope for raw gain (use `camera_profile.raw_pair_gain`); per-scale frame weights against haze; PSF-aware core rule in the proper coadd's cleaning; satellite trails as a PSF probe; LUTRA undersampled coadd (mono gain ~0, Bayer only via a non-existent CFA extension) ([research-2026-12](dev-notes/research-2026-12.md) 9-12).
- **Colour/background:** SPCC-style or reddening-aware colour calibration; DSS2 Red as a gradient reference; gradient from sky-level regression, one-sided DBE weights, a global quadratic background ([research-2026-12](dev-notes/research-2026-12.md) 14-15); H-alpha/OIII unmixing (the 'Nebula' filter passes OIII only); physical sky model on ~1 deg fields (removed); post-stack atmospheric dispersion correction (removed: Phase 1 CA correction already takes out the mean dispersion, the drift within a session is sub-pixel).
- **Denoise/deconvolution:** wavelet cycle spinning (kept as `wavelet_cycle_spins`, default 1); per-frame lacosmic as a denoiser; proper coadd outside the core in `--full-field`; removed NLM/BM3D/MMT/Noise2Self; starless-layer deconvolution and separate-layer stretch; multi-exposure (ASTERIS-style) denoiser; sharper learned deconvolution from more of the same data (stricter cut, cross-night pairs, wider U-Net); column-adaptive RL after the NN (rang).

## Native (Rust) build
```bash
cd ext/astro_native && python -m maturin build --release && pip install --force-reinstall target/wheels/astro_native-*.whl  # no venv
python -m maturin build --release --no-default-features     # without the GPU proper coadd (wgpu)
```
`native-wheels.yml` builds and smoke-tests wheels on PRs touching `ext/astro_native/`; they are not published (no PyPI, no `native-v*` tags). The startup banner reports `native_status()`; accelerated steps log `[rust] ...`. Benchmark with [tools/bench_native.py](tools/bench_native.py).

Parallelism: `-j N`; `0` = auto (single-threaded processes on 3/4 of the physical cores, `phase1_layout`), `1` sequential. `ProcessPoolExecutor` for CPU, `ThreadPoolExecutor` for GPU/thread paths.

## Siril script and engine
`packaging/siril/OriginStack.py` (one file, Python 3.9 grammar, PyQt6 window, `sirilpy` only) downloads the
engine (`tools/build_engine.py`: originstack.py + `src/` minus `qt_app/`, `engine.json` from `requirements.txt`
minus PySide6, optional abi3 `astro_native` unpacked beside it) from the latest release and runs it as a
subprocess of Siril's Python. `release.yml` `build-engine` builds and smoke-tests the archives;
`tests/test_siril_script.py` stands in for `sirilpy` (CI job `siril-script`: Python 3.11, no PySide6). Keep the
CLI importable without PySide6. [packaging/siril/README.md](packaging/siril/README.md).

## Browser version
`docs/stack-in-browser.html` + `docs/browser/` (`app.js` page, `worker.js` Pyodide from jsDelivr, `engine/originstack-web.zip`
from `tools/build_web_engine.py`: originstack.py + `src/` minus `qt_app/` and `locales/`, plus `astro_native` built for
WebAssembly by `tools/build_wasm_native.sh`). The committed engine follows releases (`--keep-native` on the release branch).
`web-engine.yml` builds both and stacks a synthetic session in headless Chrome (`tools/browser_smoke.mjs`). Keep the CLI
importable and runnable with no threads, processes, sockets or mmap. [browser](dev-notes/browser.md).

`docs/check-picture.html` (`checkup.js`, `checkup-worker.js`) has its own small engine (`originstack-checkup.zip`: no
kernels or weights, `tifffile` bundled) that does **not** wait for a release: after changing `src/checkup*.py`,
`src/browser_run.py` or their translations run `python tools/build_web_engine.py --checkup` (a test checks staleness).

## Packaging (Windows)
```powershell
.\packaging\build_windows.ps1
.\packaging\verify_build.ps1
```
PyInstaller onedir in `packaging\dist\OriginStack\` + `OriginStack-<VERSION>-windows-x64.zip`. Bump `VERSION` with each release tag. Betas are GitHub pre-releases (`X.Y.0-beta.N`) cut from a `release/X.Y` branch, never from `main` ([release policy](dev-notes/maintenance.md#release-policy)). `astro_native` must be a real wheel (not `maturin develop`). `release.yml` attaches the zip to an existing `v*` release. Release dependencies are pinned in
[packaging/constraints.txt](packaging/constraints.txt), workflow actions to commit SHAs (Dependabot updates both). [packaging/README.md](packaging/README.md).
