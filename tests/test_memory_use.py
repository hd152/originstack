"""Memory a process reserves without using it, and the tool that measures a run's memory."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VAR = 'OPENBLAS_NUM_THREADS'

# prints the variable as it is at the moment numpy is first imported
_PROBE = f'''
import os, sys
class Probe:
    def find_spec(self, name, path=None, target=None):
        if name == 'numpy':
            sys.meta_path.remove(self)
            print(os.environ.get('{VAR}'), flush=True)
sys.meta_path.insert(0, Probe())
'''


def _run(code, **env):
    env = {k: v for k, v in os.environ.items() if k != VAR} | env
    r = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


@pytest.mark.parametrize('modules', ['originstack', 'desktop_app, src.frame_processor'])
def test_openblas_gets_one_thread_before_numpy_loads(modules):
    """Later is too late: the pool initializer set it after numpy had loaded, to no effect. A
    spawned worker imports the entry module too."""
    assert _run(_PROBE + f'import {modules}') == ['1']


def test_a_thread_count_the_user_set_stays():
    assert _run(f'import os, src\nprint(os.environ["{VAR}"])', **{VAR: '4'}) == ['4']


@pytest.mark.skipif(sys.platform != 'win32', reason='only Windows counts untouched memory as used')
def test_a_worker_reserves_little_before_its_first_frame():
    """It was 1.1 GB per process on a 16-thread CPU, now under 0.1."""
    pytest.importorskip('psutil')
    assert int(_run('import psutil, src.frame_processor\n'
                    'print(psutil.Process().memory_info().private >> 20)')[0]) < 300


def test_perf_budget_measures_the_process_tree():
    pytest.importorskip('psutil')
    spec = importlib.util.spec_from_file_location('perf_budget', ROOT / 'tools' / 'perf_budget.py')
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    hold = "import time; b = b'x' * (300 << 20); time.sleep(1.5)"
    rc, secs, rss, private = tool.run_measured(
        [sys.executable, '-c', f'import subprocess, sys; subprocess.run([sys.executable, "-c", {hold!r}])'],
        ROOT)
    assert rc == 0 and secs >= 1.5
    for peak in (rss, private):
        assert 300 <= peak >> 20 < 600
