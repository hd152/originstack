"""cupy is imported only for --use-gpu. A module-level import put ~1.5 s (and a
CUDA-path warning) into every CPU Phase 1 worker once cupy was installed: a real
26-frame session's Phase 1 went 19.0 s -> 28.5 s."""
import subprocess
import sys
import textwrap


def test_a_cpu_run_never_imports_cupy():
    code = textwrap.dedent("""
        import sys
        import numpy as np
        import originstack  # noqa: F401
        from src.debayer import autodetect_bayer_orientation, green_equalize
        from src.gpu_context import GpuContext, get_gpu
        raw = np.random.default_rng(0).random((64, 64)).astype(np.float32)
        green_equalize(raw, pattern='RGGB')
        autodetect_bayer_orientation(raw, 'RGGB')
        assert not get_gpu().active
        GpuContext(use_gpu=False)
        print('cupy' in sys.modules)
    """)
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip().splitlines()[-1] == 'False'
