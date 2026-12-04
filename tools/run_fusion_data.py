"""Build the survey-fusion dataset from a session list (dev-notes/survey-fusion-runbook.md).

``SESSIONS.tsv`` rows: session_dir, target, n_lights, dec, galactic_b. At most ``--per-target``
sessions per target (most lights first); targets in ``HOLDOUT`` go to ``<out>/heldout``, the rest
to ``<out>/train``. Each session is stacked with the default settings (once; the stack is kept in
``<out>/stacks`` so crops can be cut again) and cut by ``gen_fusion_pairs.py``. Resumable.

Usage: python tools/run_fusion_data.py SESSIONS.tsv --out DIR [--per-target 3] [--max-crops 6] [--mode both]
       (two processes: --mode stack and --mode crop, same arguments)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOLDOUT = ("Sunflower Galaxy", "Sculptor Galaxy", "Pleiades", "Omega Nebula", "Orion Nebula")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sessions")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-target", type=int, default=3)
    ap.add_argument("--max-crops", type=int, default=6)
    ap.add_argument("--mode", choices=("both", "stack", "crop"), default="both",
                    help="stack and crop in turn, or run a stacker and a cropper side by side "
                         "(stacking is CPU-bound, cropping waits on the survey servers)")
    a = ap.parse_args()
    by_target = defaultdict(list)
    for line in open(a.sessions, encoding="utf-8"):
        d, target, n, _dec, _b = line.rstrip("\n").split("\t")
        by_target[target].append((int(n), d))
    jobs = []
    for target, ss in sorted(by_target.items()):
        for n, d in sorted(ss, reverse=True)[:a.per_target]:
            jobs.append((target, d))
    # held-out first: the pilot evaluation needs them early
    jobs.sort(key=lambda j: j[0] not in HOLDOUT)
    stacks = os.path.join(a.out, "stacks")
    os.makedirs(stacks, exist_ok=True)
    all_done = os.path.join(stacks, "ALL_STACKED")
    if a.mode in ("stack", "both") and os.path.exists(all_done):
        os.remove(all_done)

    def stack_one(i, target, d, name, fits_path):
        if os.path.exists(fits_path + ".done"):
            return True
        t = time.time()
        log = open(os.path.join(stacks, name + ".log"), "w")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "originstack.py"), "-d", d, "-o", fits_path],
                           stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        if r.returncode != 0 or not os.path.exists(fits_path):
            print(f"[{i + 1}/{len(jobs)}] {name}: stacking failed (see its log)", flush=True)
            return False
        open(fits_path + ".done", "w").close()       # the cropper reads only finished stacks
        print(f"[{i + 1}/{len(jobs)}] {name}: stacked in {time.time() - t:.0f} s", flush=True)
        return True

    def crop_one(i, target, name, fits_path):
        split = "heldout" if target in HOLDOUT else "train"
        marker = fits_path + ".cropped"
        if os.path.exists(marker):
            return
        t = time.time()
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "gen_fusion_pairs.py"), fits_path,
                        "--out", os.path.join(a.out, split), "--max-crops", str(a.max_crops)],
                       stdout=open(os.path.join(stacks, name + ".crops.log"), "a"), stderr=subprocess.STDOUT, cwd=ROOT)
        open(marker, "w").close()
        n_crops = len([f for f in os.listdir(os.path.join(a.out, split)) if f.startswith(name) and f.endswith(".npz")])
        print(f"[{i + 1}/{len(jobs)}] {name} ({split}): {n_crops} crops, {time.time() - t:.0f} s", flush=True)

    named = [(i, target, d, os.path.basename(d).replace(" ", "_")) for i, (target, d) in enumerate(jobs)]
    if a.mode == "crop":
        # follow the stacker: crop each stack as it finishes, until the stacker says it is done
        while True:
            finished = os.path.exists(all_done)
            for i, target, d, name in named:
                fp = os.path.join(stacks, name + ".fits")
                if os.path.exists(fp + ".done"):
                    crop_one(i, target, name, fp)
            if finished:
                break
            time.sleep(60)
        return
    for i, target, d, name in named:
        fp = os.path.join(stacks, name + ".fits")
        if stack_one(i, target, d, name, fp) and a.mode == "both":
            crop_one(i, target, name, fp)
    open(all_done, "w").close()

if __name__ == "__main__":
    main()
