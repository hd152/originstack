#!/usr/bin/env python3
"""Before and after pictures of the default look on the sample sessions, for people to judge.

    python tools/compare_look.py SAMPLES_DIR OUT_DIR [--only 01,05] [--seed 7]

Each session folder in ``SAMPLES_DIR`` (the unzipped sample sessions, as for ``check_samples.py``;
a folder of light frames such as the GitHub ``sample_whirlpool`` works too) is stacked once with
``--linear-only`` (the comet session with ``--comet-mode``), and its picture is made twice from that
one stack with ``--from-stack``:

  * **before**: the look before the softer default, ``--preview-sky-level 0`` and, where --auto
    turned the galaxy settings on, ``nn_deconv_object_blend`` equal to ``nn_deconv_blend`` and
    ``nn_object_chroma_nr`` off. The same picture the earlier version makes from that stack.
  * **after**: the defaults.

``OUT_DIR/index.html`` shows each pair side by side as A and B, the order drawn at random per
session (``--seed``), so a judge cannot tell which is new; the key is in ``OUT_DIR/key.json`` and
``OUT_DIR/measurements.html`` (open it after the judging). The pictures in the page are JPEGs: the
whole frame 1600 px wide and the middle at full size, 800 px square. The page and its ``img``
folder can be zipped and shared as they are.

Measured on each picture: the share of pixels at 0-2 of 255 (black), the brightness of the sky
(the picture's median, of 255) and how much lighter the faint light 2-10 sky sigma above the sky
looks than the sky (CIE L*, ``bench_phase4.display_faint``; 1-2 is just visible). Measurements
cannot say which picture looks better; that is what the judges are for.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import random
import subprocess
import sys
import time
from typing import Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, 'tools'), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

WHOLE_W = 1600
CROP = 800


def _run(cmd: List[str], log: str) -> bool:
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    with open(log, 'w', encoding='utf-8') as fh:
        fh.write(' '.join(cmd) + '\n\n' + r.stdout + r.stderr)
    print(f"    {os.path.basename(log)}: exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    return r.returncode == 0


def _config(path: str) -> Dict[str, object]:
    try:
        import tomllib
    except ImportError:                       # Python < 3.11
        import tomli as tomllib
    try:
        with open(path, 'rb') as fh:
            data = tomllib.load(fh)
    except (OSError, ValueError):
        return {}
    flat: Dict[str, object] = {}
    for k, v in data.items():
        if isinstance(v, dict):
            flat.update({f"{k}_{kk}": vv for kk, vv in v.items()})
        else:
            flat[k] = v
    return flat


def before_flags(cfg: Dict[str, object]) -> List[str]:
    """The flags that make the earlier look from a stack whose saved settings are ``cfg``."""
    flags = ['--preview-sky-level', '0']
    if cfg.get('nn_deconv_object_blend') not in (None, '') or cfg.get('nn_object_chroma_nr'):
        blend = cfg.get('nn_deconv_blend')
        if blend is not None:
            flags += ['--config', f'nn_deconv_object_blend={float(blend)}']
        flags += ['--config', 'nn_object_chroma_nr=false']
    return flags


def measure(jpg: str, stack: str) -> Dict[str, float]:
    import bench_phase4 as bench
    from PIL import Image

    from src.merge import load_merge_stack
    d = np.asarray(Image.open(jpg).convert('RGB'), dtype=np.float64) / 255.0
    lum8 = (d @ bench.LUMA) * 255.0
    out = {'black_pct': round(100.0 * float(np.mean(lum8 <= 2.0)), 1),
           'sky_level': round(float(np.median(lum8)), 1)}
    try:
        lin = load_merge_stack(stack)[0].astype(np.float64)
        if lin.shape[:2] == d.shape[:2]:
            reg = bench.regions(lin)
            dl, _spots = bench.display_faint(d, reg['faint'], reg['sky'])
            out['faint_dL'] = round(float(dl), 1)
    except Exception as exc:                 # a measurement is not worth losing the pictures for
        print(f"    (faint light not measured: {exc})")
    return out


def _pictures(jpg: str, img_dir: str, stem: str) -> Dict[str, str]:
    from PIL import Image
    im = Image.open(jpg).convert('RGB')
    w, h = im.size
    whole = im.resize((WHOLE_W, round(h * WHOLE_W / w)), Image.LANCZOS) if w > WHOLE_W else im
    c = min(CROP, w, h)
    crop = im.crop(((w - c) // 2, (h - c) // 2, (w - c) // 2 + c, (h - c) // 2 + c))
    names = {'whole': f'{stem}_whole.jpg', 'crop': f'{stem}_crop.jpg'}
    whole.save(os.path.join(img_dir, names['whole']), quality=92)
    crop.save(os.path.join(img_dir, names['crop']), quality=95)
    return names


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1700px;padding:16px;background:#777;color:#111}}
h1{{font-size:1.4em}} h2{{font-size:1.1em;margin-top:2em}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:8px}} .pair figure{{margin:0}}
img{{width:100%;height:auto;display:block;background:#000}} figcaption{{font-weight:600;padding:4px 0}}
table{{border-collapse:collapse}} td,th{{border:1px solid #444;padding:4px 8px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
</style></head><body>
{body}
</body></html>
"""


def write_pages(out_dir: str, rows: List[dict], seed: int) -> None:
    rng = random.Random(seed)
    key, parts = {}, [
        "<h1>Which picture would you rather post?</h1>",
        "<p>Each target was processed twice from the same stack, with two versions of the default "
        "settings and nothing touched by hand. For each pair, say which you prefer, A or B, and in a "
        "word or two why: the sky, the faint outer light, the detail and colour in the object, anything "
        "else you notice. Click a picture to open it at full size. The order of A and B is random for "
        "each target.</p>"]
    for row in rows:
        flip = rng.random() < 0.5
        a, b = ('after', 'before') if flip else ('before', 'after')
        key[row['name']] = {'A': a, 'B': b}
        parts.append(f"<h2>{html.escape(row['label'])}</h2>")
        for kind, what in (('whole', 'Whole frame'), ('crop', 'Middle of the frame at full size')):
            parts.append(f"<p>{what}</p><div class='pair'>")
            for letter, side in (('A', a), ('B', b)):
                src = 'img/' + row['pics'][side][kind]
                parts.append(f"<figure><figcaption>{letter}</figcaption><a href='{src}'>"
                             f"<img src='{src}' alt='{letter}: {html.escape(row['label'])}' loading='lazy'></a></figure>")
            parts.append("</div>")
    with open(os.path.join(out_dir, 'index.html'), 'w', encoding='utf-8') as fh:
        fh.write(PAGE.format(title='Which picture would you rather post?', body='\n'.join(parts)))
    with open(os.path.join(out_dir, 'key.json'), 'w', encoding='utf-8') as fh:
        json.dump(key, fh, indent=1)
    t = ["<h1>Measurements (before / after)</h1>",
         "<p>Black: share of pixels at 0-2 of 255. Sky: the picture's median, of 255. Faint light: how "
         "much lighter the light 2-10 sky sigma above the sky looks than the sky, in CIE L* (1-2 is "
         "just visible).</p>",
         "<table><tr><th>Session</th><th>A is</th><th>Black %</th><th>Sky /255</th><th>Faint light L*</th></tr>"]
    for row in rows:
        m0, m1 = row['m']['before'], row['m']['after']
        cell = lambda k: f"{m0.get(k, '-')} / {m1.get(k, '-')}"   # noqa: E731
        t.append(f"<tr><td>{html.escape(row['label'])}</td><td>{key[row['name']]['A']}</td>"
                 f"<td>{cell('black_pct')}</td><td>{cell('sky_level')}</td><td>{cell('faint_dL')}</td></tr>")
    t.append("</table>")
    with open(os.path.join(out_dir, 'measurements.html'), 'w', encoding='utf-8') as fh:
        fh.write(PAGE.format(title='Measurements', body='\n'.join(t)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('samples')
    ap.add_argument('out')
    ap.add_argument('--only', help='comma-separated folder-name prefixes')
    ap.add_argument('--seed', type=int, default=7, help='draws the A/B order')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'img'), exist_ok=True)
    names = sorted(d for d in os.listdir(a.samples)
                   if os.path.isdir(os.path.join(a.samples, d)) and not d.startswith('_'))
    if a.only:
        pre = tuple(p.strip() for p in a.only.split(',') if p.strip())
        names = [n for n in names if n.startswith(pre)]
    exe = [sys.executable, os.path.join(ROOT, 'originstack.py')]
    rows = []
    for name in names:
        print(f"{name}", flush=True)
        stack = os.path.join(a.out, name + '.fits')
        cmd = exe + ['-d', os.path.join(a.samples, name), '-o', stack, '--linear-only']
        if name.startswith('11') or 'comet' in name.lower():
            cmd.append('--comet-mode')
        if not os.path.isfile(stack) and not _run(cmd, os.path.join(a.out, name + '_stack.log')):
            continue
        cfg = _config(os.path.splitext(stack)[0] + '_config.toml')
        row = {'name': name, 'label': name.replace('_', ' '), 'pics': {}, 'm': {}}
        for side, extra in (('before', before_flags(cfg)), ('after', [])):
            out = os.path.join(a.out, f'{name}_{side}.fits')
            if not _run(exe + ['--from-stack', stack, '-o', out, *extra],
                        os.path.join(a.out, f'{name}_{side}.log')):
                break
            jpg = os.path.splitext(out)[0] + '.jpg'
            row['pics'][side] = _pictures(jpg, os.path.join(a.out, 'img'), f'{name}_{side}')
            row['m'][side] = measure(jpg, stack)
            print(f"    {side}: {row['m'][side]}", flush=True)
        if len(row['pics']) == 2:
            rows.append(row)
    if not rows:
        print("No session made both pictures.")
        return 1
    write_pages(a.out, rows, a.seed)
    print(f"Wrote {os.path.join(a.out, 'index.html')} ({len(rows)} sessions), key.json, measurements.html")
    return 0


if __name__ == '__main__':
    sys.exit(main())
