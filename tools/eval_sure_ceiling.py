"""Upper bound for per-session SURE fine-tuning of the nn denoiser: fine-tune the shipped weights on
the session's own Noise2Noise pairs (q0 <-> q1, a real noisy target, which SURE only approximates),
then score input (q0+q1)/2 against the independent (q2+q3)/2 (tools/eval_nn_denoise.score)."""
import glob
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/tools")
from eval_nn_denoise import score
from train_nn_denoise import PATCH, normalised_pair

from src import nn_denoise as nd

OUT = "C:/nn_work/research/oracle"; os.makedirs(OUT, exist_ok=True)
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
res = {}
for d in sorted(glob.glob("C:/nn_work/research/quarters/*/")):
    name = os.path.basename(os.path.normpath(d))
    q = [np.load(d + f"q{i}.npy") for i in range(4)]
    rng = np.random.default_rng(0)
    za_l, zb_l, w_l = [], [], []
    for a, b in ((q[0], q[1]), (q[1], q[0])):
        za, zb, w = normalised_pair(a, b)
        h, wd, _ = za.shape
        for _ in range(300):
            y, x = rng.integers(16, h - PATCH - 16), rng.integers(16, wd - PATCH - 16)
            za_l.append(za[y:y + PATCH, x:x + PATCH].astype(np.float16))
            zb_l.append(zb[y:y + PATCH, x:x + PATCH].astype(np.float16))
            w_l.append(w[y:y + PATCH, x:x + PATCH].astype(np.float16))
    bank = f"{OUT}/{name}_bank.npz"
    np.savez(bank, za=np.stack(za_l), zb=np.stack(zb_l), w=np.stack(w_l), sess=np.arange(len(za_l)) % 20)
    model = f"{OUT}/{name}_s{STEPS}.npz"
    if not os.path.exists(model):
        r = subprocess.run(["python", ROOT + "/tools/train_nn_denoise.py", "train", "--bank", bank, "--init",
                            ROOT + "/src/data/nn_denoise.npz", "--inject", "--steps", str(STEPS), "--lr", "1e-4",
                            "--out", model], capture_output=True, text=True, cwd=ROOT)
        print("   ", (r.stdout.strip().splitlines() or ["?"])[-2:], flush=True)
    A, B = (q[0] + q[1]) / 2, (q[2] + q[3]) / 2
    s0 = score(A, B, nd.nn_denoise(A))
    s1 = score(A, B, nd.nn_denoise(A, model_path=model))
    res[name] = (s0, s1)
    print(f"{name[:34]:34s} shipped all {s0['all']:.4f} sky {s0['sky']:.4f} sig {s0['signal']:.4f} | "
          f"session-tuned all {s1['all']:.4f} sky {s1['sky']:.4f} sig {s1['signal']:.4f}", flush=True)
for k in ("all", "sky", "signal"):
    r = np.array([v[1][k] / v[0][k] for v in res.values()])
    print(f"{k:6s} session-tuned / shipped: median {np.median(r):.3f}  range {r.min():.3f}-{r.max():.3f}")
