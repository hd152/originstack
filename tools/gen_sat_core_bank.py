"""Unsaturated bright stars as ground truth for saturated-core reconstruction (research, 2026-12).

A real saturated core has no truth. A bright star that did NOT saturate does: clip it at an
artificial ceiling and the original is the target. Cuts 49 x 49 patches around isolated bright
unsaturated stars of each seeing pair's ``input.npy`` (the stack of the slower 70% of frames,
the lower-noise one), sky-subtracted by the patch border, and writes one .npz.

Usage: python tools/gen_sat_core_bank.py --pairs C:/nn_work/nn_deconv/pairs --out C:/nn_work/satcore/bank.npz
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy import ndimage as ndi

R = 24            # patch half-size (49 x 49)
SAT_FRAC = 0.6    # a star counts as unsaturated below this fraction of every channel's session maximum


def stars_of(img: np.ndarray, per_session: int, rng) -> list:
    lum = img.mean(2)
    sm = ndi.gaussian_filter(lum, 1.0)
    sky = float(np.median(sm[::8, ::8]))
    mad = float(np.median(np.abs(sm[::8, ::8] - sky))) * 1.4826
    chmax = np.percentile(img.reshape(-1, 3)[::7], 99.999, axis=0)
    mx = ndi.maximum_filter(sm, size=2 * R + 1)
    ys, xs = np.nonzero((sm == mx) & (sm - sky > 60 * mad))
    H, W = lum.shape
    out = []
    for y, x in zip(ys, xs):
        if not (R + 2 <= y < H - R - 2 and R + 2 <= x < W - R - 2):
            continue
        p = img[y - R:y + R + 1, x - R:x + R + 1]
        if (p.max(axis=(0, 1)) > SAT_FRAC * chmax).any():
            continue
        # isolation: nothing else above 5% of this star's peak between 7 px and the patch edge
        sp = sm[y - R:y + R + 1, x - R:x + R + 1]
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        far = np.hypot(yy, xx) > 7
        if (sp[far] - sky).max() > 0.05 * (sm[y, x] - sky):
            continue
        border = np.concatenate([p[0], p[-1], p[:, 0], p[:, -1]])
        bg = np.median(border, axis=0)
        out.append((p - bg).astype(np.float32))
    rng.shuffle(out)
    return out[:per_session]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-session', type=int, default=150)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    patches, sess, targets = [], [], []
    for d in sorted(glob.glob(os.path.join(a.pairs, '*'))):
        mp = os.path.join(d, 'meta.json')
        if not os.path.exists(mp):
            continue
        meta = json.load(open(mp))
        name = os.path.basename(meta['session'].replace(chr(92), '/').rstrip('/'))
        target = name.rsplit('_', 2)[0]
        img = np.load(os.path.join(d, 'input.npy'), mmap_mode='r')
        got = stars_of(np.asarray(img), a.per_session, rng)
        patches += got
        sess += [name] * len(got)
        targets += [target] * len(got)
        print(f'{name}: {len(got)}')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, patches=np.stack(patches), session=np.array(sess), target=np.array(targets))
    print(len(patches), 'patches ->', a.out)


if __name__ == '__main__':
    main()
