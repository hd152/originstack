"""Scratch: do the curvatures a plane leaves share one shape across sessions?

For each session, its plane residual (24 x 36 grid, sensor coordinates) is compared with the mean
shape of the other sessions (leave-one-out), scaled by one fitted amplitude per channel. Reports what a
plane alone leaves and what a plane plus that one template leaves, in 1-hour-stack pixel sigma.
"""
import glob
import os
import sys

import numpy as np

files = sorted(glob.glob(os.path.join(sys.argv[1], '**', '*.npz'), recursive=True))
S = {os.path.basename(f)[:-4]: np.load(f) for f in files}
names = list(S)
print(f"{len(names)} sessions: " + ", ".join(f"{n[:2]} ({str(S[n]['bayer'])})" for n in names))


def unit(g):
    g = g - g.mean(); n = np.sqrt((g * g).sum()); return g / n if n > 0 else g


for orient in ('as stored', 'GBRG frames rotated 180 deg'):
    print(f"\n=== orientation: {orient}")
    R = {}
    for n in names:
        r = S[n]['resid'].astype(float)                     # (3, 24, 36) ADU
        if orient != 'as stored' and str(S[n]['bayer']).upper().startswith('GB'):
            r = r[:, ::-1, ::-1]
        R[n] = r
    print("pairwise correlation of green plane residuals:")
    print("      " + " ".join(f"{n[:2]:>5s}" for n in names))
    for a in names:
        print(f"  {a[:2]}  " + " ".join(f"{np.sum(unit(R[a][1]) * unit(R[b][1])):5.2f}" for b in names))
    print("leave-one-out, green (1-h px sigma): plane alone -> plane + shared template [amp, corr]")
    for c, cn in ((1, 'G'), (0, 'R'), (2, 'B')):
        line = []
        for n in names:
            t = np.mean([unit(R[m][c]) for m in names if m != n], axis=0); t = unit(t)
            r = R[n][c] - R[n][c].mean(); sig = float(S[n]['sig1h'][c])
            amp = float((r * t).sum()); left = r - amp * t
            line.append(f"{n[:2]} {np.sqrt((r * r).mean()) / sig:4.2f}->{np.sqrt((left * left).mean()) / sig:4.2f} [{np.sum(unit(r) * t):+.2f}]")
        print(f"  {cn}: " + " | ".join(line))
