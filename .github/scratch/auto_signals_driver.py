"""Scratch (not for main): what --auto's classification signals are on a real session.

    python auto_signals_driver.py SESSION_DIR OUT.json

Runs the normal pipeline through Phase 1 and target inference, then writes the accepted frames'
metrics, the inferred target and the camera to OUT.json and stops before the auto-advisor.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, REPO)
import src.pipeline as P  # noqa: E402

SESSION = OUT = None
KEYS = ('background', 'sky_level', '_sky_block_pcts', 'noise', 'p01', 'p50', 'p75', 'p95', 'p99',
        'dynamic_range', 'star_count', 'snr', 'fwhm', 'strehl', 'dispersion_px', 'ellipticity')
_orig = P._infer_target_and_advise


def hook(final, args, directory, use_simbad, prefetched=None):
    keep = P._run_auto_advisor
    P._run_auto_advisor = lambda *a, **k: None
    try:
        _orig(final, args, directory, use_simbad, prefetched)
    finally:
        P._run_auto_advisor = keep
    frames = []
    for f in final:
        m = f.metrics or {}
        h = f.header or {}
        d = {k: m.get(k) for k in KEYS}
        d['exptime'] = h.get('EXPTIME') or h.get('EXPOSURE')
        d['filter'] = h.get('FILTER')
        frames.append(d)
    cam = getattr(args, '_camera', None) or {}
    out = {'session': os.path.basename(os.path.normpath(SESSION)),
           'inferred_target': getattr(args, '_inferred_target', None),
           'inferred_type': getattr(args, '_inferred_type', None),
           'inferred_confidence': getattr(args, '_inferred_confidence', None),
           'inferred_source': getattr(args, '_inferred_source', None),
           'inferred_comet': getattr(args, '_inferred_comet', None),
           'camera': str(cam.get('model', '')) if isinstance(cam, dict) else str(cam),
           'frames': frames}
    with open(OUT, 'w') as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"wrote {OUT}: {len(frames)} accepted frames, type {out['inferred_type']} "
          f"conf {out['inferred_confidence']}")
    raise SystemExit(0)


if __name__ == '__main__':   # Phase 1's spawned workers import this file again
    SESSION, OUT = sys.argv[1], sys.argv[2]
    P._infer_target_and_advise = hook
    from src.cli import main

    sys.argv = ['originstack.py', '-d', SESSION, '-o',
                os.path.join(os.path.dirname(OUT) or '.', 'scratch.fits'), '-v']
    main()
