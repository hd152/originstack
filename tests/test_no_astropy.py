"""The app and the tools that users and CI run do without astropy: it is a test-only reference."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ('aavso_report', 'bench_phase4', 'bench_vs_origin', 'bench_vs_siril', 'build_vignette_map', 'check_samples',
         'compare_planetary_modes', 'create_synthetic', 'learn_vignette', 'measure_camera_profile', 'perf_budget',
         'simulate_mono_session', 'simulate_planetary_ser')


def _imports(path: Path):
    text = path.read_text(encoding='utf-8')
    if 'astropy' not in text:                       # most files: nothing to parse for
        return
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            yield node.module


@pytest.mark.parametrize('folder', ['src', 'tools'])
def test_no_astropy_import(folder):
    files = (ROOT / 'src').rglob('*.py') if folder == 'src' else [ROOT / 'tools' / f'{t}.py' for t in TOOLS]
    found = [f'{p.relative_to(ROOT)}: {name}' for p in files for name in _imports(p) if name.split('.')[0] == 'astropy']
    assert not found
