"""Stack a session as ``originstack.py`` does and also save its odd/even half-stacks.

Research tool (dev-notes/survey-fusion-runbook.md, 2026-12-15: run-time prior-quality measure).
Runs the normal CLI in this process with ``--noise-validate`` and keeps what
``noise_validation.half_means`` returns as ``<out stem>_halves.npz`` (``a``, ``b``: float32
(H, W, 3) plain means of the odd and even aligned frames, in the common crop before colour
calibration; ``na``, ``nb``: frame counts). The stack itself is unchanged by the option.

Usage: python tools/stack_with_halves.py -d SESSION_DIR -o OUT.fits [more originstack.py arguments]
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    argv = sys.argv[1:]
    out = argv[argv.index("-o") + 1]
    dest = os.path.splitext(out)[0] + "_halves.npz"

    import src.noise_validation as nv
    real = nv.half_means

    def saving(frames, *a, **k):
        res = real(frames, *a, **k)
        ha, hb, na, nb = res
        np.savez(dest, a=np.asarray(ha, np.float32), b=np.asarray(hb, np.float32), na=na, nb=nb)
        print(f"  [halves] saved {dest} ({na} + {nb} frames)", flush=True)
        return res

    nv.half_means = saving        # stacking.py imports it from the module at call time
    from src.cli import main as cli_main
    sys.argv = ["originstack.py", *argv, "--noise-validate"]
    return cli_main()


if __name__ == "__main__":
    sys.exit(main())
