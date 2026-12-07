# OriginStack Project Guidelines

## Repository guidance

- Read [CLAUDE.md](../CLAUDE.md) before making non-trivial changes. It is the source of truth for architecture, pipeline invariants, native-extension rules, packaging, networking, and translation workflows.
- Read the relevant [dev-notes/](../dev-notes/) note before revisiting behavior or performance decisions documented there.
- Keep `originstack.py` and `desktop_app.py` as thin compatibility shims; implementation belongs under `src/`.

## Setup and commands

Use Python 3.12 or newer. Install runtime and development dependencies with:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Run the app with `python desktop_app.py`, or stack frames from the CLI:

```bash
python originstack.py -d lights/ -o stacked.fits
```

Tests and lint:

```bash
python -m pytest -q
python -m pytest tests/test_core.py::test_calculate_shift_recovery -v
python -m pytest -q -n auto
python -m ruff check .
python tools/lint_conventions.py
python tools/lint_conventions.py --git origin/main
```

Use `-n auto` for a faster full suite when debugging interactively is not needed. Tests block network access; HTTP-layer tests mock the transport.

For Qt UI tests, run `python -m pytest -q tests/test_qt_app.py tests/test_stretch_editor.py`. For a synthetic end-to-end smoke test:

```bash
python tools/create_synthetic.py
python originstack.py -d synthetic_data -o ci_synthetic_stack.fits --debayer-method malvar --white-balance grayworld --stack-method median
```

The Rust extension is optional; Python implementations provide fallbacks. To build/install it into the active virtual environment, install Rust and `maturin`, then run `cd ext/astro_native && maturin develop --release`. Native source changes also require the parity test and crate-version update described below. Windows desktop packaging commands are in [packaging/README.md](../packaging/README.md).

## Architecture

- The root entry points are compatibility shims. The CLI lives in `src/cli.py`; `src/pipeline.py` coordinates the stack run.
- A run flows through four phases: `frame_processor.py` loads/calibrates/quality-gates frames; `registration.py` aligns them; `stacking.py` builds the linear stack; `postprocess.py` applies the Phase 4 image-processing chain. `frame_store.py` manages RAM/shared-memory or disk-backed frame storage so processing can scale to large sessions.
- The main FITS output is the linear pre-Phase-4 stack. The processed preview/output is separate; merge, photometry, colour calibration, difference imaging, and `--from-stack` must use the linear data as specified in `CLAUDE.md`.
- `checkpoint.py` fingerprints Phase 1–3 inputs/settings. `--from-stack` restores the saved config and may reuse Phase 4 early-step cache, so settings and pipeline-boundary changes must preserve those keys and cache semantics.
- The Qt desktop UI lives in `src/qt_app/`; `src/desktop_control.py` connects its form to CLI arguments, while `src/ui_events.py` carries run progress and previews. Background work must report through Qt signals/events, not mutate widgets from worker threads.
- `ext/astro_native/` accelerates numeric hot paths. Keep the NumPy fallback and native path equivalent where required; the GPU coadd is an explicit exception with its own tolerance/behavior.
- All HTTP is routed through `src/net_query.py` to preserve `--offline`. FITS/RAW/TIFF/XISF/SER loading is dispatched through the `src/io_*` modules and `src/io_fits.py`.

## Validation

- Run the smallest relevant test selection while iterating; run `pytest -q` when changes span multiple pipeline components.
- For lint-related changes, run:
  - `python -m ruff check .`
  - `python tools/lint_conventions.py`
- Use the repository's documented commands for synthetic-stack smoke tests and packaging validation when those areas change.
- Do not add or require optional dependencies without preserving the guarded fallback behavior described in `CLAUDE.md`.

## Implementation conventions

- Preserve bit-identical NumPy/native behavior where the repository requires it. Any native kernel needs a NumPy fallback and a parity test in `tests/test_native.py`; bump `ext/astro_native/Cargo.toml` when native source changes.
- Use `logging.getLogger("originstack")` and `safe_print` in library code. Guard optional imports in `src/`.
- Route HTTP through `src/net_query.py` so `--offline` remains effective.
- Keep Phase 1–3 settings in checkpoint fingerprints and preserve `--from-stack` cache/config semantics when adding options or changing pipeline boundaries. Resumable Phase 4 steps must preserve the snapshot/toggle contract described in `CLAUDE.md`.
- Preserve bounded-memory processing and check progress/cancellation in long-running loops; re-raise `RunCancelled` through fallback/error handling. Disk-backed and RAM-backed results must remain equivalent where the pipeline promises bit identity.
- Keep user-visible desktop strings translatable with `_()`/`N_()`; update the English source and regenerate derived website translations rather than editing generated language pages directly.

## Scope discipline

- Make surgical changes, follow existing helpers and naming, and avoid unrelated cleanup.
- Add or update tests for changed behavior and update directly related documentation.
- Never commit secrets or generated artifacts unless the repository workflow explicitly requires them.
