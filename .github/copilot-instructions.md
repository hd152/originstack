# OriginStack Project Guidelines

## Repository guidance

- Read [CLAUDE.md](../CLAUDE.md) before making non-trivial changes. It is the source of truth for commands, architecture, pipeline invariants, native-extension rules, packaging, networking and translation workflows; this file only points there.
- Read the relevant [dev-notes/](../dev-notes/) note before revisiting behavior or performance decisions documented there.
- Use Python 3.12 or newer: `pip install -r requirements.txt -r requirements-dev.txt`.
- Before a pull request: `python -m pytest -q`, `python -m ruff check .`, `python tools/lint_conventions.py --git origin/main` (all gated in CI; tests never reach the network).

## Scope discipline

- Make surgical changes, follow existing helpers and naming, and avoid unrelated cleanup.
- Add or update tests for changed behavior and update directly related documentation.
- Never commit secrets or generated artifacts unless the repository workflow explicitly requires them.
