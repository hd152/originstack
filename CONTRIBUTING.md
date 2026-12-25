# Contributing to OriginStack

Thanks for taking a look. This is a small solo-maintained project, so keep it simple: open an issue
before a large PR so effort isn't wasted, and small fixes/PRs are welcome directly.

## Before you start

- **Bug?** Use the [bug report template](https://github.com/hd152/originstack/issues/new/choose) —
  it asks for the version, OS, and a log, which is usually what's needed to reproduce a real-session
  issue.
- **Feature idea or "how do I...":** [Discussions](https://github.com/hd152/originstack/discussions)
  is a better fit than an issue for anything that isn't a concrete bug.
- **Larger change:** open an issue first describing what you want to do and why, so the approach can
  be discussed before you write code.

## Setup

```bash
git clone https://github.com/hd152/originstack
cd originstack
python -m venv .venv && .venv\Scripts\activate    # or: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt    # ruff, pytest and other dev tooling
```

The native (Rust) extension is optional for development — everything has a NumPy fallback. If you're
touching `ext/astro_native/`, see "Native (Rust) acceleration" in the README for the build steps.

## Before opening a PR

```bash
python -m pytest -q                            # tests must pass
python -m ruff check .                         # style
python tools/lint_conventions.py               # project-specific conventions
python tools/lint_conventions.py --git origin/main   # diff-scoped checks (print noise, Cargo bump)

python -m pytest -q -n auto                    # parallel, ~3x faster (breaks --pdb and -s)
python -m pytest tests/test_core.py::test_calculate_shift_recovery -v   # one test

# CI smoke test (generates synthetic data, then stacks it)
python tools/create_synthetic.py
python originstack.py -d synthetic_data -o ci_synthetic_stack.fits \
  --debayer-method malvar --white-balance grayworld --stack-method median
```

All four are gated in CI. `tools/lint_conventions.py` explains each rule (OS001–OS007) when it fires —
read the message rather than working around it.

## Profiling

`tools/profile_stack.py` runs a stack command under an optional profiler and saves the exact command and
environment beside the profile. Scalene comes with `requirements-dev.txt`; NVIDIA Nsight Systems is
installed separately and is useful for CUDA runs:

```powershell
python tools\profile_stack.py --profiler scalene -- -d lights -o profiled.fits -j 4
python tools\profile_stack.py --profiler nsight -- -d lights -o profiled.fits --gpu-coadd
python tools\profile_stack.py --profiler both --output-dir profiling -- -d lights -o profiled.fits
```

Scalene reports Python CPU time and allocations in `profiling\scalene.html`. Nsight Systems writes a
`.nsys-rep` capture with the `cuda` and `osrt` traces, child worker processes included. Neither is
used by normal runs or CI. Profile with nothing else running: timings move by up to 40%.

## Conventions

- **Branch:** open pull requests against `main` from a branch of your own (`fix/...`, `feat/...`,
  `docs/...`); releases are tagged from `main`.
- **Commit messages:** a one-line summary, then (for anything non-trivial) a paragraph explaining
  *why*, not just what changed — see recent commits in `git log` for the house style. Include
  measurements for anything performance-related (this repo cares a lot about "measured, not assumed").
- **New native (Rust) kernel:** bump `ext/astro_native/Cargo.toml`'s version, add a parity test against
  the NumPy fallback, and reference the new `#[pyfunction]` from a test (`tools/lint_conventions.py`'s
  OS004/OS005 check for both).
- **Logging:** use `logging.getLogger("originstack")`, never a bare `__name__` or the root logger
  (OS001).
- **Optional dependencies:** any module-level import of an optional third-party package in `src/` must
  be `try/except`-guarded (OS002) — the pipeline should degrade gracefully, not crash, when e.g.
  `rawpy` isn't installed.
- **No bare `print()`** in library code under `src/` — use `safe_print` (OS003, warning-level).
- **Claims need a measurement.** If a change is described as faster, more accurate, or fixing a real
  bug, say what was measured and how (synthetic test, real session, before/after numbers). See
  [dev-notes/](dev-notes/) for the level of detail expected — it's the project's own memory of what's
  been tried, measured, and sometimes reverted.

## CLAUDE.md and dev-notes/

`CLAUDE.md` is a compact guide for AI coding assistance: commands, module map, and the rules that
must hold. The detailed "why is it built this way" record -- measurements, investigations, what was
tried and reverted -- lives in [dev-notes/](dev-notes/), worth reading before a non-trivial change,
especially in `src/background.py`, `src/registration.py`, or the native kernels
(`dev-notes/native-kernels.md`).

## License

By contributing, you agree your contribution is licensed under this project's license, the [GNU General Public License v3.0 or later](LICENSE), with the additional permission for the Android app's ad libraries in the [README](README.md#license).
