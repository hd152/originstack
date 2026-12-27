# Qt desktop window and the stretch editor

Why, how it is laid out, and what was measured while building it (2026-11).

## Why Qt

The tkinter window had no smooth image viewer (every zoom re-made a `PhotoImage`), no real
slider or drag-handle widgets, and its ~3000 lines mixed form logic with widget calls. The move
to Qt (PySide6) was done as a rewrite of the window only: `desktop_control.RunManager`,
`ui_events.UIEvents`, the pipeline and the translation catalogs are the ones the tkinter
window used. The tkinter window was removed (it had been kept as `--tk` for one release); `src/desktop_app.py` is now only the launcher.

## Layout (`src/qt_app/`)

| File | Role |
|------|------|
| `form_model.py` | `FormModel(QObject)`: one value per argparse `dest`, the defaults, `read_form`, target cards / run mode as views over `target_type` / `comet_mode` / `preset`, folder scan, presets, "This run" text. No widgets: testable headless. |
| `setup_form.py` | `SetupForm`, `GoalPicker`/`Card`, `FieldView` (one field = dot, label, input, Browse, reset, hint). Additional options: sidebar of groups, search, only-changed, expert toggle. Pages are shown/hidden, not stacked (a `QStackedWidget` is as tall as its tallest page). |
| `viewer.py` | `ImageView` (`QGraphicsView`: wheel zoom about the pointer, drag pan, wipe painted in `paintEvent` over the second image), `HistogramView` (the displayed picture's 8-bit histogram), `PreviewPane`. |
| `stretch_panel.py`, `levels.py` | The stretch editor (below). `StretchPanel` also owns the *Finish* tab's panel and its render thread, undo steps and *Saved looks*. |
| `finish_panel.py`, `param_row.py` | The *Finish* tab: `CurveView` (curves over a histogram; mouse and keyboard), `FinishPanel` (detail, curves, colour). `ParamRow` and `ActionRow` are the slider row and the Undo / Reset / *Apply and save* row both tabs use. |
| `post_panel.py` | Phase 4 step boxes (debounced re-run, or *Update as I tick* off + *Apply*), starless view, before/after of one step in a dialog. |
| `results_panel.py` | *Measurements* tab: `ResultsPanel` (stack and measurement choice, sortable `ResultTable`, `CurvePlot`). Reads the CSVs the run wrote (`src/measurements.py`, no toolkit) on a thread after a successful run; only files newer than the run's start. A row rings its star on the picture (`ImageView.set_pick`). |
| `spectrum_dialog.py` | *File > Star spectrum…*: `SpectrumDialog`, one window kept by `MainWindow` (closing hides it and cancels a run; its result stays). Runs `spectrum_cli.run` on a daemon thread of this process, not through `RunManager`; will not start during a stacking run. Naming lines by clicking (needed for prisms) is not built: command line `--line`. |
| `archive_dialog.py` | *File > Sky archive…*: `ArchiveDialog`, one window kept by `MainWindow` ([sky-archive](sky-archive.md)). Work runs on a daemon thread of this process; closing cancels it and keeps what was measured. |
| `checkup_dialog.py` | *File > Check a picture…* and the share bar's *Check this picture*: `CheckupDialog`, one window kept by `MainWindow` (closing hides it). Measures on a daemon thread of this process; a picture asked for while another is being checked follows it (`_next`); will not start during a stacking run. Writes files only on *Save report…*. The findings come from `src/checkup.py` as `T_()` text, shown with `i18n.shown`. |
| `camera_dialog.py` | The first-run camera question (`qt_app.main` opens it when `camera_choice.asked()` is false; *File > My camera*). Closing or skipping it on first run stores `''`, so it is not asked again. The table, tips and `ORIGIN_ONLY_DESTS` live in toolkit-free `src/camera_choice.py` (scanned by `tools/i18n_strings.py`). The answer only changes Setup: `SetupForm.refresh_camera_label` (tip + guide link while no folder is chosen; the scan's camera note wins) and `refresh_visibility` (Origin-only fields hidden unless changed or searched for). It is never passed to a run: runs identify the camera from headers. |
| `main_window.py` | Header in the menu bar's corners, left column (Setup form; the run's activity -- pipeline, diagnostics, log -- from a run's start; the fixed run bar with Start), right column (picture over tabbed tools, *This run* among them), poll timer, drag and drop, update download, report menu. |

Worker threads (`threading.Thread`) emit Qt signals; widgets are only touched on the GUI thread.

Gotchas met:

- A window-wide `QShortcut('F')` swallows the letter in every line edit. The picture shortcuts
  (F, 1, C) are scoped to the picture widget.
- A scroll area with sliders and combo boxes: the wheel must scroll, not change a setting
  (`NoWheelComboBox`).
- Card thumbnails set the minimum width of the Setup column unless they are a width-flexible
  widget (`PixmapLabel`).
- The finished snapshot can arrive while the run thread still counts as running (the same
  latent bug was in the tkinter window): apply the last snapshot's status on every poll.
- Closing during a run requests cooperative cancellation and defers closing until the run
  thread has completed cleanup, but only for `CLOSE_GRACE_MS` (15 s; a second close quits
  at once): proper coadd and native combines are not preempted, so an unbounded wait left a
  wedged run with no way to close the window. Both end in `_shutdown_and_exit`. The run
  thread is non-daemon so interpreter shutdown cannot abandon its cleanup.
- `QPushButton` text `&&`: avoid ampersands in labels, write "and".

## Stacking and Science

One pipeline, two front ends (`FormModel.app_mode`, `ModeSwitch`, `SciencePicker`). Both make the
same linear stack; Science submits `linear_only` unless `science_picture` is on. No setting is
changed by switching: `FormModel.in_use(dest)` decides what is shown and submitted, from
`SCIENCE_GROUP` (the argparse group), `_STACKING_ONLY_DESTS` and `_PICTURE_DESTS` in
`desktop_common.py`. A new measuring flag goes in `cli.py`'s `g_science` group; one that Phase 1-3
reads also goes in `checkpoint._P1_EXTRA`/`_P23_EXTRA`. A new option only Phase 4 reads and that
sits on the main form goes in `_PICTURE_DESTS`. Opening a stacked image switches to Stacking.

## Stretch editor

`UIEvents.live_stretch(params, stretch, color)` renders the remembered final image (`fs['rgb']`)
with the editor's settings and returns a JPEG, the linear histogram, the tone curve and the
marker positions. Nothing is written; `restretch(stretch, color, params)` is *Apply and save*.
`fs['kw']` holds the current settings (`fs['kw0']` the run's, for *Reset*), so a Phase 4 re-run
keeps them.

Settings: `ghs_b` (strength), `ghs_sp` (symmetry point), `ghs_hp` (highlight protection),
`black_sigma`, `white_pct` (new: the percentile that becomes white, default 99.5, was hard-coded
in four places in `render_preview_float`), `nebula_auto`. `stretch_editor.controls_for(stretch)`
lists what each stretch reads (checked by a test that renders each setting changed).

### Fidelity of the live preview

A 3033 x 2017 stack renders at 1400 px in 0.36 s. To make that preview equal what *Apply* writes:

1. **Point-sample, do not average.** The stretch takes its black point from the sky sigma and its
   white point from percentiles. Averaging f x f pixels shrinks sigma (by f for white noise) and
   dims the bright tail. Every f-th pixel keeps both. Measured on the Eagle stack: float render of
   the sampled image vs the full render sampled at the same pixels, mean abs difference 0.00004
   (99th percentile 0.0002). A JPEG of a very dark image differs from the float by ~0.3 of an
   8-bit level, which looked like a statistics mismatch until the float comparison.
2. **Scale the pixel-count rules.** `_extended_highlight_top` (roll-off) needs the largest region
   above white to be >= max(0.015% of the frame, `PREVIEW_ROLLOFF_MIN_PIXELS` = 1000 px), the
   star-core feather has a 2000 px floor, and the feather itself is a few pixels wide. On the
   reduction these counts are 1/f^2 too large. `pixel_scale` (area ratio) is passed as a context
   variable; a synthetic compact nebula (M57-like, ~2.6k px above white) came out 4.7x further
   from the full render without it (mean error 0.0135 vs 0.0028).
3. **Auto-lift.** On a frame-filling bright nebula with `black_sigma <= 0`,
   `_extended_nebula_ghs` raises b (and sets SP to 0) to whatever lifts the faint wings, never
   below the given values. Moving the strength slider below that level changes nothing, so the
   editor exposes it as *Auto-lift faint nebula*; unticking it copies the effective b and SP into
   the sliders so nothing jumps.
4. **White floor.** White is never closer than `PREVIEW_WHITE_MIN_SIGMA` (50) sky sigmas to the
   sky: on an empty field `white_pct` does nothing (the marker simply does not move).
5. **Automatic white point.** `white_pct` None is automatic: 99.5, or up to 99.97 on a diffuse nebula
   (`Config.PREVIEW_NEBULA_WHITE_PCT`). `fs['kw']` keeps the None, never the resolved number, because
   99.97 carried into another stretch or with *Auto-lift* off renders dark. The slider shows the
   percentile the last render reported (`effective['white_pct']`) until the user moves it; from then
   on their value is sent, 99.5 included. Stretches saved before this hold a number and look as saved.

6. **A bright core sets white, strength and SP together** (`effective['core_white']`, `io_fits._raised_core_white`).
   It is not `lifted`: Simple writes a lifted strength back into the slider, and here every redraw would start
   from the raised one and raise it again. Moving the white point hands all three over
   (`StretchEditor._take_over_core`), so the strength slider reaches 500 (`ParamRow(fine=...)`).

Local stretches (`masked`, `multiscale`, `clahe`) work on pixel neighbourhoods, so the live
preview approximates them; *Apply and save* is exact.

### The Finish tab

What it computes, and why, is in [finish-editor](finish-editor.md). In the window:

- Both tabs edit one state (`fs['kw']`, the finishing under `finish`), so Undo, Reset, hold-B, *Saved
  looks* and *Apply and save* work on both at once and it does not matter which one is open.
- Zoomed in past the reduced copy, `live_stretch(box=...)` also returns the visible part at full size
  and `ImageView.set_part` lays it over the copy. It needs the full-size stretch, which the picture's own
  full-size view leaves behind; until then the copy is shown.
- What the detail sliders must know of the full picture takes about a second; it is worked out when the
  tab is opened (`prepare_finish`).
- Widest row sets the window's narrowest size: the channel buttons say R, G, B, and the check box has
  a row of its own (617 px in English, 628 in German; 619 px are there in a 1300 px window).

### Polish batch (same week)

- **Theme**: `theme.py` holds two palettes; `apply_mode` rebinds the module-level colour names
  before the window is built, so widgets read `theme.ACCENT` at construction. The combo arrow and
  the check mark are drawn with `QPainter` into PNGs in the temp folder at start-up (a style sheet
  can only point at image files; this avoids shipping data files). The faint-text colour was
  2.4:1 on the panel; both palettes now pass 4.5:1 for every text colour
  (`TestTheme`).
- **Remembered state** (`window_state.py`): geometry, the three splitters, the open tool tab,
  collapsed tools, Additional options and the target cards, under `qt_window` in the app
  settings; recent folders under `recent_folders`.
- **Editor**: `live_stretch(max_dim, persist)`; the per-size cache is keyed by `max_dim` (a
  small drag copy and the full one). While a slider or marker is held (`_set_dragging`) the
  render is 700 px, on release 1400 px. Undo steps are committed after 450 ms of quiet, so a
  drag is one step. The saved/failed message is sticky until the next edit: a render that
  finishes after *Apply* otherwise overwrote it.
- **Viewer**: `ImageView` handles the wipe drag, the minimap click, pinch (touch gesture and
  macOS native zoom) and the hold-B key itself; the pane re-emits `hold_original` and
  `wipe_dragged`. The symmetry marker is placed from the effective `ghs_sp` between the black
  and white markers (an approximation: the real curve rescales SP by up to 3x on faint
  targets).
- **Phase times**: `UIEvents.run_finished` closes the phase the run ended in so the last
  phase has an `elapsed`.

### 1:1 viewing and the frame graph

- **Real-pixel scene.** `ImageView` sets the scene rect to the *real* image size and scales the
  pixmap item by `logical / shown` (`set_image(img, logical_size)`), so a 1024 px preview, a
  1400 px live render and the full-size array are interchangeable: the zoom and position stay,
  `one_to_one()` is 1 screen pixel per real pixel, the zoom label is native percent, and the
  inspector reports real coordinates. `needs_detail()` is `scale * item_scale > 1.05`: the shown
  pixels are being magnified. The main window waits 250 ms after a zoom, then asks
  `UIEvents.full_view()` (a full-size `render_preview_rgb_float`, 2.5 s on a 6 Mpx stack; over
  60 Mpx a point-sampled reduction with `pixel_scale`, like the live stretch) on a worker thread
  and swaps it in with `load_array`. A generation counter drops a result when another picture
  was shown meanwhile. A logical size is only used when the aspect matches (2%).
- **Linear values.** `UIEvents.sample_linear(x, y)` indexes the linear stack; the sky is measured
  once on an 800 px sample and kept.
- **Excluding frames.** `--exclude-frames` (Phase 1 group, so it is in the fingerprint) is applied
  where the lights are discovered (`cli`, one target): a new list is a full Phase 1 again, there
  is no per-frame cache to reuse. The *review* is the cheap path: `args._review_hook` is called
  right after `quality_gate` (`frame_processor.apply_frame_review`), before registration or any
  file is touched; the app's hook (`RunManager._review_hook`) publishes every light's metrics
  and the rejection reasons through `UIEvents.review_request`, waits on an event (polling the
  cancel flag every 0.2 s) and returns the dropped names, which become rejected with the reason
  "excluded by you (frame review)". Hook and `--exclude-frames` names match on file name only.
- **Graph.** `FrameGraph` paints (a single scatter, median of the kept frames dashed; rejected =
  red ring, excluded = grey cross), hit-tests only the frames near the pointer, and reports a click
  or a box selection. The excluded set lives in the Setup form's `exclude_frames` setting, so the
  graph, the Additional options field and a CLI command always agree. `UIEvents` keeps up to 1500
  frame rows (`_MAX_FRAME_ROWS`, was 60). A QWidget attribute called `metric` shadows
  `QPaintDevice.metric()` and breaks painting: the graph's is `measure`.

### Live stacking (2026-12-13)

On by default in the window only: `desktop_common._DESKTOP_DEFAULTS` gives the form its start
value, and `FormModel.read_form` always submits those dests (the command line's default stays
off; a value equal to the form's start would otherwise not be sent). `save_effective_config`
skips `live*`, so a `--config` re-run stacks, it never watches.

`RunManager.start` asks `live_stack.live_watch_folder` (no header reads: file names and mtimes)
whether to watch: one session's folder (or its `lights/`) with an image newer than
`LIVE_RECENT_S` (10 min), or a folder with no images yet. Otherwise `rm.live` is False and the
button cancels as for any run; the run (`run_live_desktop`) asks again and goes straight to
`process_directory`.

Watching: `LiveStacker.run` waits on `args._cancel_event` between polls and checks it between
frames, so Stop ends the watching without a `RunCancelled`. The run renews the flag
(`RunManager._renew_cancel`), clears the frame table (`UIEvents.clear_frames`, forwarded) and
runs `process_directory` on the folder: the finished result is a normal run's (rejection,
proper coadd, `--auto`, Phase 4); the live weighted mean is a preview only, never saved. A
second press cancels that run. In the window the first press calls `RunManager.stop_live` (in
the run's own process only the message; the window's flag stays clear, so it does not say
"Cancelling"). The live stack publishes slot `live-stack` (`live` is the stretch editor's);
`_refresh` reloads the shown named slot when its `ver` changes, but only for a picture
`_load_named` showed (`_shown_named_ver`), never over the stretch editor's render.
Cost: the full run reads every frame again after the live pass (~2.7 s a frame live on an
Origin frame, so the live pass keeps up with 10 s subs).

### Layout redesign (2026-12-15)

What each state of the window shows, and why:

- **Before a run** the left column is the Setup form alone, over a fixed *run bar*: the readiness
  line, the preflight checks (only once there is a folder to check; one line when all pass), the
  run options, then a large Start. Start never scrolls out of view. Pipeline, diagnostics and the
  log (`activity`) appear when a run starts and stay until *Start another run*; before that they
  were three empty boxes taking 60% of the column.
- **Picture area**: with no picture an empty state offers the two ways to begin (folder, stacked
  image); the zoom toolbar and the Milestone/Compare rows (`view_bar`) appear only with something
  to act on. While a run goes the empty state is off and the painted "waiting" hint shows.
- ***This run*** is a tab of the tools (always present, the only one before a run), not a box under
  them: the box squeezed the picture to ~220 px once the stretch editor opened. The plan stays
  during the run until the run's summary replaces it. The result actions (open folder, copy CLI,
  start another) sit in the run bar under the status, shown after any successful run -- they used
  to need a summary, which a `--from-stack` run does not publish, so they never appeared there.
- **Header**: brand and status in `QMenuBar` corner widgets (one bar, not two; macOS keeps a
  strip, its menu bar is the system's). PySide does not take ownership of corner widgets: keep a
  reference (`_brand`, `_header_right`) or they are collected. The bar lays its corners out once,
  so the status pill is as wide as its longest text from the start. Language moved to
  *View > Language*.
- **Theme**: layered surfaces BG < PANEL < RAISED (+ WELL for inputs and the picture),
  `ACCENT_SOFT`/`SUCCESS_SOFT`/`BAD_SOFT` tints for selection and status; 4 px spacing grid, radii
  4/6/8 px; group boxes are rounded sections with an eyebrow title; underline tabs. Plain
  containers are transparent (no global `QWidget { background }`: it painted dark bands behind
  every row inside a panel), and `theme.palette()` covers what the stylesheet does not reach.
  Inline `setStyleSheet` calls became roles (`cardTitle`, `cardText`, `pill`, `status`, `check`,
  `link[alert]`).

### Setup form cut to essentials (2026-12-23)

The form was 1264 px tall in a 536 px viewport at 1280x720; it is now about 430 px with
the target cards folded. Supersedes the
points above on the run options and on *This run* before a run.

- **Rule**: `_COMMON_DESTS` is `directory`, `live`, `output`, `temp_dir` and a test holds it there. A
  new setting goes in its group under Additional options.
- **Target**: a line names it (`FormModel.target_text`) above the cards. The cards show by default and
  fold to that line (`goals_open`). Folding them by default was tried and undone on user request.
- **Output** folds `output`, `temp_dir` and the window's own export boxes (`add_output_option`). The
  temp folder shows by itself when its drive is short (`_temp_free`, `set_space_low`).
- **Live stacking** shows for a folder still filling, empty, or with a frame in the last 12 h
  (`_LIVE_OFFER_S`: a session paused by cloud), and always when switched off.
- **Help**: a "?" per field in Additional options toggles its line; checkbox text stays beside the
  box, where it takes no extra row.
- ***This run*** shows from a run's start until *Start another run*.

### Simple and Advanced (2026-12-25)

`FormModel.simple` (`set_simple`, `detail_changed`), saved as `simple` in the window state; the first start
(no saved window) is Simple, a window saved without the key stays Advanced. It is separate from Stacking /
Science, and unlike that switch it never touches `in_use` or `read_form`: it hides, nothing else.

- **A hidden setting that is changed must be announced.** `changed_out_of_sight` counts them for the form's note
  (*Advanced settings in use*); a changed option with a widget of its own (*Quick look*, *Review frames*,
  *Without stars*, *Pixel*) stays on show while it is on, so there is a way to turn it off.
- `SetupForm.refresh_detail` does the form, `MainWindow._apply_detail` / `_sync_tabs` / `_sync_log` the rest. A new
  tool or row is on show in Simple unless one of these hides it: decide which.
- The log shows in Simple after a failed run only. The review pause brings its *Frames* tab; a planet has only
  *Finish*.
- *Strength* has no effect while the nebula lift is on, and Simple has no *Auto-lift* box: the slider then
  shows the lifted strength, and moving it turns the lift off (`StretchEditor._show_lifted`, `_on_param`).
- A `QTabWidget` is as tall as its tallest page, hidden ones included: `_sync_tabs` sets those pages'
  vertical size policy to Ignored in Simple, or the picture gets none of the room.

### Not done

- Per-step parameters for Phase 4 (denoise strength, star-reduction amount) with live feedback:
  `StepSnapshots` is keyed by step name, so parameters would have to join the key, and the
  expensive steps (wavelet, NN) take seconds to minutes. The step boxes re-run from the earliest
  changed step's snapshot, which is what keeps cheap late steps fast.
- Taskbar/dock progress: Qt 6 dropped `QWinTaskbarButton`; it would need `ITaskbarList3` through ctypes (Windows) and a dock badge on macOS.
- The starless view is not edited live (the editor stretches the stars-in image, or the layered
  stretch when the run has a starless layer).
