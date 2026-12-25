#!/usr/bin/env python
"""Fill the ``--learned-vignette`` store from sessions you have already stacked.

``--learned-vignette`` learns one session at a time and applies the map once a camera has
five other sessions stored. This runs the same learning step over a folder of past sessions
(or a list of them) without stacking anything, so the map is ready for the next stack.

Each session is read as OriginStack reads it: its own darks, flats and bias, else --cal-dir,
else a calibration folder beside the sessions. Sessions whose target fills the frame are
skipped, as they are in a stack. Store: $ORIGINSTACK_VIGNETTE_DIR or the per-user default
(src/vignette_learn.store_dir()).

    python tools/learn_vignette.py --root D:\\Origin
    python tools/learn_vignette.py --sessions D:\\Origin\\M51_2026-05-02 D:\\Origin\\M13_2026-06-11
    python tools/learn_vignette.py --list
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import vignette_learn  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('--root', help='folder whose subfolders are sessions')
    ap.add_argument('--sessions', nargs='*', default=[], help='session folders')
    ap.add_argument('--cal-dir', default=None, help='calibration frames for sessions without their own')
    ap.add_argument('--list', action='store_true', help='show what is stored per camera and exit')
    a = ap.parse_args(argv)
    if a.list:
        rows = vignette_learn.summary()
        print(f"Store: {vignette_learn.store_dir()}")
        for key, n in rows.items():
            print(f"  {key}: {n} session(s){'' if n >= vignette_learn.MIN_SESSIONS else ' (map not applied yet)'}")
        if not rows:
            print("  (empty)")
        return 0
    dirs = list(a.sessions)
    if a.root:
        dirs += sorted(os.path.join(a.root, d) for d in os.listdir(a.root)
                       if os.path.isdir(os.path.join(a.root, d)))
    if not dirs:
        ap.error('give --root or --sessions')
    from src.cli import _add_calibration, _build_masters, build_parser
    from src.frame_discovery import discover_frames, is_calibration_dir
    cal_dirs = [d for d in dirs if is_calibration_dir(d)]
    for d in dirs:
        if d in cal_dirs:
            continue
        frames = discover_frames(d)
        if not frames.get('light'):
            continue
        print(f"\n{os.path.basename(os.path.normpath(d))}: {len(frames['light'])} lights")
        cli = ['-d', d, '--learned-vignette'] + (['--cal-dir', a.cal_dir] if a.cal_dir else [])
        args = build_parser().parse_args(cli)
        args._auto_cal_dirs = cal_dirs
        _add_calibration(frames, args)
        _build_masters(frames, None, args)
    print()
    return main(['--list'])


if __name__ == '__main__':
    sys.exit(main())
