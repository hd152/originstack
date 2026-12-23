"""Reproduce the OriginStack-vs-Siril comparison in the README on your own data.

Stacks one folder of lights (plus any bias/dark/flat files in it) with OriginStack and
with Siril's command-line build, then reports per-stage wall time, star sharpness
(FWHM, fitted on the same stars in both stacks) and noise.

    python tools/bench_vs_siril.py "D:/astro/Omega/session1" --workdir bench_out
    python tools/bench_vs_siril.py lights/ --siril "C:/Program Files/Siril/bin/siril-cli.exe"

Needs a Siril 1.2+ install (``siril-cli``). Colour (Bayer) FITS lights only. Everything is
written under ``--workdir``; the input folder is never modified.

Any other stacker (Astro Pixel Processor, DeepSkyStacker, PixInsight WBPP, ...) is scored the
same way from a stack you made with it: ``--external STACK.fits`` takes its *linear* colour
output in place of running Siril, ``--external-seconds`` the run time you measured (tools
without a command line cannot be timed here) and ``--external-name`` the label.
``--reuse-originstack`` scores several such stacks against one OriginStack run:

    python tools/bench_vs_siril.py lights/ --external app_stack.fits --external-name APP \
        --external-seconds 412 --workdir bench_out --reuse-originstack

How the numbers are made comparable (and where they are not):
  * Both tools get the same lights and the same bias/dark/flat, with default-style settings.
    Siril: winsorized sigma clip 3/3, additive+scaling normalisation, 2-pass registration.
    OriginStack: its defaults (``--auto``).
  * OriginStack's default run does more than Siril's script: it finishes the image, extends the
    stack beyond the common crop, calibrates the colours against Gaia and compares the result with
    the Origin's own stack. ``--same-work`` leaves all of that out (``SAME_WORK``); use it for the
    time to the stack, and the default run for what a user gets (time to the finished image,
    memory, star width, noise). Leaving out Phase 4 alone, as this tool did until 2026-12, still
    counts the other extras.
  * Noise is a lag-4 pixel-difference MAD on the linear stacks after registering
    OriginStack's onto Siril's grid and matching the flux scale per channel on the same stars
    (``star_gains``). It depends on resolution (a blurrier stack is smoother per pixel), so read
    it together with the star widths; the blurred rows are for reference only.
  * Star width is fitted on ONE shared set of stars, at the same positions in both stacks and
    on each stack's own pixel grid (see common_star_fwhm.py). Comparing each stack's FWHM over
    its own detected star list is not valid: which stars get picked changes the number by more
    than the differences being claimed (an earlier version of this tool did exactly that).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

# leaves out the default steps that Siril's script does not have
SAME_WORK = ("--linear-only", "--no-full-field", "--no-color-calibrate", "--no-origin-compare")

SIRIL_CANDIDATES = (
    r"C:\Program Files\Siril\bin\siril-cli.exe",
    "/usr/bin/siril-cli",
    "/usr/local/bin/siril-cli",
    "/Applications/Siril.app/Contents/MacOS/siril-cli",
)


def find_siril(explicit):
    for cand in ([explicit] if explicit else []) + [shutil.which("siril-cli")] + list(SIRIL_CANDIDATES):
        if cand and os.path.exists(cand):
            return cand
    sys.exit("siril-cli not found: install Siril 1.2+ or pass --siril PATH")


def split_inputs(folder):
    # case-insensitive filesystems return the same file for both patterns
    found = {os.path.normcase(p): p for pat in ("Light*.fits", "light*.fits")
             for p in glob.glob(os.path.join(folder, pat))}
    lights = sorted(found.values())
    if not lights:
        sys.exit(f"no Light*.fits frames in {folder}")
    cal = {}
    for kind in ("bias", "dark", "flat"):
        found = sorted(glob.glob(os.path.join(folder, f"{kind}*.fits")))
        cal[kind] = found[0] if found else None
    return lights, cal


def run_sampled(cmd, disk_path, **kw):
    """Run *cmd* and sample, every 0.25 s, the private memory of the whole process tree
    (workers included) and how far free space on *disk_path*'s drive has fallen. Private
    bytes, not RSS: memory-mapped temp files and shared pages would otherwise be counted once
    per process. Returns (returncode, stdout, seconds, peak_private_mb, peak_disk_gb)."""
    import threading

    import psutil

    base_free = shutil.disk_usage(disk_path).free
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            errors="replace", **kw)
    chunks = []
    reader = threading.Thread(target=lambda: chunks.append(proc.stdout.read()), daemon=True)
    reader.start()
    root = psutil.Process(proc.pid)
    peak_mem = peak_disk = 0
    t0 = time.time()
    while proc.poll() is None:
        total = 0
        for p in [root] + root.children(recursive=True):
            try:
                mi = p.memory_info()
                total += getattr(mi, "private", mi.rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        peak_mem = max(peak_mem, total)
        peak_disk = max(peak_disk, base_free - shutil.disk_usage(disk_path).free)
        time.sleep(0.25)
    reader.join(timeout=10)
    return proc.returncode, "".join(chunks), time.time() - t0, peak_mem / 2**20, peak_disk / 2**30


def save_log(workdir, name, text):
    with open(os.path.join(workdir, name), "w", encoding="utf-8") as fh:
        fh.write(text)


def run_originstack(folder, workdir, extra=()):
    out = os.path.join(workdir, "originstack.fits")
    rc, text, wall, mem, disk = run_sampled(
        [sys.executable, os.path.join(ROOT, "originstack.py"), "-d", folder, "-o", out, *extra], workdir)
    save_log(workdir, "originstack.log", text)
    if rc != 0 or not os.path.exists(out):
        sys.exit("OriginStack failed:\n" + text[-3000:])
    phases = {}
    for name in ("Quality+Load", "Registration", "Stacking", "Post-process", "Other (I/O)"):
        m = re.search(re.escape(name) + r":\s+(?:(\d+)m )?([\d.]+)s", text)
        if m:
            phases[name] = int(m.group(1) or 0) * 60 + float(m.group(2))
    m = re.search(r"Frames stacked:\s+(\d+)", text)
    return out, wall, phases, {"peak_private_mb": mem, "peak_disk_gb": disk,
                               "frames_stacked": int(m.group(1)) if m else None}


def run_siril(siril, lights, cal, workdir):
    root = os.path.join(workdir, "siril")
    shutil.rmtree(root, ignore_errors=True)
    for sub in ("raw", "cal", "process"):
        os.makedirs(os.path.join(root, sub))
    for f in lights:
        shutil.copy(f, os.path.join(root, "raw"))
    flags = []
    for kind, path in cal.items():
        if path:
            shutil.copy(path, os.path.join(root, "cal"))
            flags.append(f"-{kind}=../cal/{os.path.basename(path)}")
    script = "\n".join([
        "requires 1.2.0", "cd raw", "convert light -out=../process", "cd ../process",
        "calibrate light " + " ".join(flags) + " -cfa -equalize_cfa -debayer",
        "register pp_light -2pass", "seqapplyreg pp_light -framing=min",
        "stack r_pp_light rej 3 3 -norm=addscale -output_norm -rgb_equal -out=../siril_stack", "close", ""])
    with open(os.path.join(root, "run.ssf"), "w") as fh:
        fh.write(script)
    rc, text, wall, mem, disk = run_sampled([siril, "-d", root, "-s", "run.ssf"], root)
    save_log(workdir, "siril.log", text)
    out = os.path.join(root, "siril_stack.fit")
    if not os.path.exists(out):
        sys.exit("Siril failed:\n" + text[-3000:])
    # one "Execution time" line per command, in script order (register logs two: its two passes)
    secs = []
    for m in re.finditer(r"Execution time: ([\d.]+) (ms|s)\b", text):
        secs.append(float(m.group(1)) / (1000 if m.group(2) == "ms" else 1))
    stages = {}
    if len(secs) >= 6:
        stages = {"Load+calibrate+debayer": secs[0] + secs[1], "Registration": secs[2] + secs[3],
                  "Warp": secs[4], "Combine": secs[5]}
    m = re.search(r"(\d+) images have been stacked", text)
    return out, wall, stages, {"peak_private_mb": mem, "peak_disk_gb": disk,
                               "frames_stacked": int(m.group(1)) if m else None}


def load_linear(path, siril=False):
    from src import fits_file as fits
    data = fits.getdata(path).astype(np.float64)
    return data * 65535.0 if siril else data


def load_external(path):
    """Another stacker's linear colour stack as (3, H, W) float64 on a 16-bit ADU scale.
    Takes the first HDU with 3-D data, channel-first or channel-last; data normalised to
    [0, 1] (32-bit float output of Siril, APP and others) is scaled by 65535. The scale does
    not change any reported figure -- star widths are scale-free and every noise ratio fits
    a gain -- it only keeps the numbers readable."""
    from src import fits_file as fits
    with fits.open(path) as hdul:
        data = next((h.data for h in hdul if h.data is not None and h.data.ndim == 3), None)
    if data is None:
        sys.exit(f"{path}: no 3-D (colour) image found; the comparison needs a colour stack")
    data = np.asarray(data, dtype=np.float64)
    if data.shape[0] != 3 and data.shape[-1] == 3:
        data = np.moveaxis(data, -1, 0)
    if data.shape[0] != 3:
        sys.exit(f"{path}: expected 3 colour channels, got shape {data.shape}")
    finite = data[np.isfinite(data)]
    if finite.size and np.percentile(finite, 99.9) <= 2.0:
        data = data * 65535.0
    return data


def fwhm_and_stars(cube):
    from src.quality import detect_stars_auto, measure_fwhm
    lum = cube.mean(0).astype(np.float32)
    lum -= np.median(lum)
    d = lum[:, 4:] - lum[:, :-4]
    noise = float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))
    stars = detect_stars_auto(lum, noise)
    return float(measure_fwhm(lum, stars)), 0 if stars is None else len(stars)


def lag4_noise(x):
    d = x[:, 4:] - x[:, :-4]
    return 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d))) / np.sqrt(2)


def on_grid_of(other_cube, os_cube):
    """OriginStack's stack resampled (cubic) onto the other stack's pixel grid, or None when the
    star patterns do not match."""
    from scipy import ndimage as ndi

    from src.blind_match import match_rigid_unknown_rotation
    from src.star_detect import detect_stars_matched_filter as detect

    def stars(c):
        s = detect(c.mean(0) - np.median(c.mean(0)))
        return s[np.argsort(-s["flux"])]

    m = match_rigid_unknown_rotation(stars(other_cube), stars(os_cube), max_stars=60, pixel_tol=2.0)
    if m is None:
        return None
    p = m.params
    matrix = np.array([[p[1, 1], p[1, 0]], [p[0, 1], p[0, 0]]])
    offset = [p[1, 2], p[0, 2]]
    return np.stack([ndi.affine_transform(os_cube[i], matrix, offset=offset, output_shape=other_cube.shape[1:],
                                          order=3, mode="nearest") for i in range(3)])


def star_gains(on, other_cube):
    """Per channel: OriginStack counts per count of the other stack, from the flux of the same
    unclipped stars in a wide aperture (``origin_compare.channel_gains``).

    Until 2026-12 this was a straight line through all smoothed pixels, which hangs on the few
    brightest ones: the two programs treat clipped star cores differently (OriginStack's colour
    calibration keeps them neutral instead of scaling them), and the stack with the wider stars
    reads lower there. It gave OriginStack up to 31% too little noise (Sunflower's green), and the
    result changed with ``--no-color-calibrate``, which only scales a channel."""
    from src.origin_compare import channel_gains
    return [g[0] for g in channel_gains(on, other_cube)]


def noise_ratios(on, other_cube, gains, blur_sigmas=(0.0, 0.5, 0.75, 1.0)):
    """OriginStack noise / the other stack's noise per channel at each blur; ``on`` is
    OriginStack's stack on the other's grid (``on_grid_of``)."""
    from scipy import ndimage as ndi

    sl = (slice(200, -200), slice(200, -200))
    rows = {}
    for sigma in blur_sigmas:
        blurred = np.stack([ndi.gaussian_filter(c, sigma) if sigma else c for c in on])
        rows[sigma] = (fwhm_and_stars(blurred)[0],
                       [lag4_noise(blurred[i][sl]) / (gains[i] * lag4_noise(other_cube[i][sl])) for i in range(3)])
    return rows


def matched_noise(on, other_cube, gains, sigmas=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)):
    """Per channel: OriginStack's noise / the other stack's after blurring OriginStack's channel
    until its stars are exactly as wide as the other's (shared-star width ratio interpolated to
    1.0). A sharper stack is noisier per pixel, so this -- not the raw per-pixel ratio -- says
    which stack is quieter at the same resolution. ``on`` is OriginStack's stack on the other's
    grid. Returns [(width ratio, noise ratio at matched width), ...] for R, G, B."""
    from common_star_fwhm import common_star_fwhm
    from scipy import ndimage as ndi

    sl = (slice(200, -200), slice(200, -200))
    out = []
    for c in range(3):
        theirs = gains[c] * lag4_noise(other_cube[c][sl])
        rows = []
        for sg in sigmas:
            bl = ndi.gaussian_filter(on[c], sg) if sg else on[c]
            r = common_star_fwhm(np.repeat(bl[None], 3, 0), np.repeat(other_cube[c][None], 3, 0))
            if r is None:
                continue
            rows.append((r["ratio_a_over_b"], lag4_noise(bl[sl]) / theirs))
        if not rows:
            out.append((float("nan"), float("nan")))
            continue
        w = np.array([r[0] for r in rows]); nz = np.array([r[1] for r in rows])
        if w[0] >= 1.0:
            at1 = float(nz[0])          # already as wide as the other's: nothing to blur
        else:
            at1 = float(np.interp(1.0, w, nz)) if w.min() <= 1.0 <= w.max() else float("nan")
        out.append((float(w[0]), at1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="folder with Light*.fits and optional bias*/dark*/flat* FITS files")
    ap.add_argument("--workdir", default="bench_out")
    ap.add_argument("--siril", help="path to siril-cli")
    ap.add_argument("--os-args", default="",
                    help='extra OriginStack flags, one quoted string (e.g. "--proper-coadd")')
    ap.add_argument("--same-work", action="store_true",
                    help="run OriginStack with only the steps Siril's script has: no finishing steps, no "
                         "extension beyond the common crop, no Gaia colours, no comparison with the Origin's "
                         "own stack. For the time to the stack; the default run is what a user gets")
    ap.add_argument("--reuse-siril", action="store_true",
                    help="reuse the Siril stack (and its timings) already in --workdir instead of "
                         "re-running Siril -- for comparing several OriginStack settings to one Siril run")
    ap.add_argument("--external", metavar="STACK.fits",
                    help="score this linear colour stack from another tool instead of running Siril")
    ap.add_argument("--external-name", default="External", help="label for --external (e.g. APP, DSS)")
    ap.add_argument("--external-seconds", type=float,
                    help="run time you measured for --external (it cannot be timed here)")
    ap.add_argument("--reuse-originstack", action="store_true",
                    help="reuse the OriginStack stack (and its timings) already in --workdir -- for "
                         "scoring several other tools' stacks against one OriginStack run")
    args = ap.parse_args()

    lights, cal = split_inputs(args.folder)
    os.makedirs(args.workdir, exist_ok=True)
    external = args.external is not None
    if external and not os.path.exists(args.external):
        sys.exit(f"--external: {args.external} not found")
    siril = None if (args.reuse_siril or external) else find_siril(args.siril)
    other = args.external_name if external else "Siril"
    print(f"{len(lights)} lights; calibration: " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in cal.items()))

    import shlex
    extra = (list(SAME_WORK) if args.same_work else []) + shlex.split(args.os_args)
    os_meta = os.path.join(args.workdir, "originstack_run.json")
    os_saved = os.path.join(args.workdir, "originstack.fits")
    if args.reuse_originstack and os.path.exists(os_saved) and os.path.exists(os_meta):
        print("Reusing the OriginStack stack in --workdir ...")
        with open(os_meta) as fh:
            m = json.load(fh)
        os_path, os_wall, os_phases, os_res = os_saved, m["wall"], m["phases"], m["res"]
        extra = m.get("os_args", [])
    else:
        print("Running OriginStack" + (f" ({' '.join(extra)})" if extra else "") + " ...")
        os_path, os_wall, os_phases, os_res = run_originstack(args.folder, args.workdir, extra)
        with open(os_meta, "w") as fh:
            json.dump({"wall": os_wall, "phases": os_phases, "res": os_res, "os_args": extra}, fh)
    si_meta = os.path.join(args.workdir, "siril_run.json")
    si_saved = os.path.join(args.workdir, "siril", "siril_stack.fit")
    if external:
        print(f"Scoring {other}'s stack {args.external} ...")
        si_path, si_wall, si_stages = args.external, args.external_seconds, {}
        si_res = {"peak_private_mb": None, "peak_disk_gb": None, "frames_stacked": None}
    elif args.reuse_siril and os.path.exists(si_saved) and os.path.exists(si_meta):
        print("Reusing the Siril stack in --workdir ...")
        with open(si_meta) as fh:
            m = json.load(fh)
        si_path, si_wall, si_stages, si_res = si_saved, m["wall"], m["stages"], m["res"]
    else:
        print("Running Siril ...")
        si_path, si_wall, si_stages, si_res = run_siril(siril or find_siril(args.siril), lights, cal,
                                                        args.workdir)
        with open(si_meta, "w") as fh:
            json.dump({"wall": si_wall, "stages": si_stages, "res": si_res}, fh)

    os_cube = load_linear(os_path)
    si_cube = load_external(si_path) if external else load_linear(si_path, siril=True)
    os_fwhm, os_stars = fwhm_and_stars(os_cube)
    si_fwhm, si_stars = fwhm_and_stars(si_cube)
    on = on_grid_of(si_cube, os_cube)
    gains = star_gains(on, si_cube) if on is not None else None
    rows = noise_ratios(on, si_cube, gains) if on is not None else None

    same_work = set(SAME_WORK) <= set(extra)
    print("\n=== Timing (seconds, whole program) ===")
    what = "the steps Siril's script has" if same_work else "raw files to the finished image"
    print(f"OriginStack, {what}: {os_wall:.1f}  {os_phases}")
    if not same_work:
        print("  (does more than Siril's script; --same-work times the stack alone)")
    if not external:
        print(f"Siril script: {si_wall:.1f}  {si_stages}")
    elif si_wall is not None:
        print(f"{other} (measured by you, not timed here): {si_wall:.1f}")
    else:
        print(f"{other}: no time given (--external-seconds)")
    print("\n=== Resources (private memory summed over all processes; disk = fall in free space) ===")
    for name, r in (("OriginStack", os_res), (other, si_res)):
        if r["peak_private_mb"] is None:
            print(f"{name:<12} not measured (stacked outside this tool)")
            continue
        print(f"{name:<12} peak memory {r['peak_private_mb'] / 1024:6.1f} GB   peak disk {r['peak_disk_gb']:6.1f} GB   "
              f"frames stacked {r['frames_stacked']} of {len(lights)}")
    from common_star_fwhm import common_star_fwhm
    shared = common_star_fwhm(os_cube, si_cube)
    print("\n=== Star width on the same stars in both linear stacks (smaller is sharper) ===")
    if shared:
        print(f"OriginStack {shared['a']:.2f} px (IQR {shared['a_iqr'][0]:.2f}-{shared['a_iqr'][1]:.2f})   "
              f"{other} {shared['b']:.2f} px (IQR {shared['b_iqr'][0]:.2f}-{shared['b_iqr'][1]:.2f})   "
              f"median per-star ratio {shared['ratio_a_over_b']:.3f}   n={shared['n']}")
    else:
        print("too few matched, unsaturated, isolated stars to compare")
    print(f"(stars detected: OriginStack {os_stars}, {other} {si_stars}; not comparable as a sharpness figure)")
    if rows:
        print(f"\nOriginStack noise / {other} noise (R, G, B); rows after 0 blur OriginStack's stack, "
              "for reference only:")
        for sigma, (fw, r) in rows.items():
            print(f"  blur sigma {sigma:<4} FWHM {fw:5.2f}   {r[0]:.2f} {r[1]:.2f} {r[2]:.2f}")
    mn = matched_noise(on, si_cube, gains) if on is not None else None
    if mn:
        print()
        print(f"Per channel (R, G, B): OriginStack's star width / {other}'s, and its noise / {other}'s after "
              f"blurring each channel to {other}'s star width (the like-for-like noise figure):")
        for name, (w, nz) in zip("RGB", mn):
            print(f"  {name}: width ratio {w:.3f}   noise at matched width {nz:.2f}")
    key = other.lower().replace(" ", "_") if external else "siril"
    with open(os.path.join(args.workdir, f"results_{key}.json" if external else "results.json"), "w") as fh:
        json.dump({"lights": len(lights), "originstack": {"wall": os_wall, "phases": os_phases, "fwhm": os_fwhm,
                                                          "stars": os_stars, **os_res},
                   key: {"wall": si_wall, "stages": si_stages, "fwhm": si_fwhm, "stars": si_stars, **si_res,
                         **({"path": os.path.abspath(args.external), "shared_star": shared} if external else {})},
                   "noise": {str(k): v[1] for k, v in (rows or {}).items()},
                   "matched_noise": mn}, fh, indent=2)


if __name__ == "__main__":
    main()
