"""Compare OriginStack's stack with the Celestron Origin's own on-board stack.

Every Origin session folder holds the telescope's result, ``FinalStackedMaster.tiff``. This
stacks the same lights with OriginStack (or takes an existing stack) and reports image quality
side by side: star sharpness on the same stars, noise per channel, and noise at matched
sharpness. It also writes a PNG of identical crops given the same stretch. ``--siril-stack``
adds a Siril stack of the same lights to both.

    python tools/bench_vs_origin.py "D:/astro/Black_Eye_Galaxy_2026-03-14_21-20-36"
    python tools/bench_vs_origin.py SESSION --stack existing_stacked.fits --png compare.png

How the two are made comparable:
  * The Origin TIFF is linear but sits on a large pedestal (sky ~30000 of 65535 in G/B), so
    bright stars and cores clip. Its channels are put into OriginStack's flux units with one
    gain per channel, the median ratio of total star flux in a wide aperture on the same
    unclipped stars (the report says how far faint and bright stars disagree). Clipped stars
    are left out of the width fits.
  * OriginStack's figures are for its linear stack (the main FITS, before post-processing),
    the like-for-like product. Its finished JPG is shown in the PNG for reference only.
  * Star width: one shared set of stars, fitted on each image's own pixel grid
    (common_star_fwhm.py), never resampled.
  * Noise: lag-4 pixel-difference MAD on each image's own grid. A sharper image is noisier per
    pixel, so the matched figure blurs whichever is sharper, per channel, until the shared
    stars are equally wide, then compares noise.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

_CLIP = 65000          # Origin TIFF values at or above this are treated as clipped


def load_origin(session):
    import tifffile
    path = os.path.join(session, "FinalStackedMaster.tiff")
    if not os.path.isfile(path):
        sys.exit(f"no FinalStackedMaster.tiff in {session}")
    return np.moveaxis(tifffile.imread(path).astype(np.float64), -1, 0)


def run_originstack(session, out):
    cmd = [sys.executable, os.path.join(ROOT, "originstack.py"), "-d", session, "-o", out]
    print("  running:", " ".join(cmd))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


# Registration, flux scale and noise figures are shared with the desktop app's comparison
# (src/origin_compare.py). The gain is matched on total star flux in a wide aperture; until
# 2026-12 this tool matched smoothed pixel brightness, which the width difference itself biases
# (10-23% on a synthetic 1.3 vs 1.7 px pair; 4-7% on M64 2026-07-19), so README figures made
# before then carry that error in their noise ratios.
from src.origin_compare import channel_gains as _channel_gains  # noqa: E402
from src.origin_compare import lag4_noise, star_scale_noise, to_os_units  # noqa: E402,F401
from src.origin_compare import register as _register  # noqa: E402


def register(os_cube, org):
    reg = _register(os_cube, org)
    if reg is None:
        sys.exit("could not match stars between the two stacks")
    return reg


def channel_gains(os_cube, org_on):
    return _channel_gains(os_cube, org_on)


def comparison_png(os_cube, others, jpg_path, png_path, crop=600):
    """The whole frame (1/4 size) and a 1:1 centre crop of each linear stack -- ``others`` is
    [(title, cube on OriginStack's grid), ...], shown before OriginStack's -- each given one
    asinh stretch with the same black and white points relative to its own sky, then
    OriginStack's finished JPG."""
    from PIL import Image

    h, w = os_cube.shape[1:]
    # The Origin centres its target; crop there (1:1), and show the whole frame at 1/4.
    ys, xs = slice(h // 2 - crop // 2, h // 2 + crop // 2), slice(w // 2 - crop // 2, w // 2 + crop // 2)

    def stretch(cube, ys=slice(None), xs=slice(None)):
        out = []
        for c in range(3):
            ch = cube[c][ys, xs]
            sky = np.nanmedian(cube[c][200:-200, 200:-200])
            noise = lag4_noise(cube[c][200:-200, 200:-200])
            v = np.arcsinh(np.clip(ch - sky + 2 * noise, 0, None) / (3 * noise))
            out.append(v)
        v = np.stack(out, -1)
        top = np.nanpercentile(v, 99.8)
        return (np.clip(np.nan_to_num(v) / top, 0, 1) * 255).astype(np.uint8)

    full = [stretch(cube) for _, cube in others] + [stretch(os_cube)]
    titles = [f"{t} (same stretch)" for t, _ in others] + ["OriginStack linear (same stretch)"]
    if jpg_path and os.path.isfile(jpg_path):
        jpg = np.asarray(Image.open(jpg_path).convert("RGB"))
        if jpg.shape[:2] == os_cube.shape[1:]:
            full.append(jpg)
            titles.append("OriginStack finished JPG")
    rows = [[Image.fromarray(f).resize((w // 4, h // 4), Image.LANCZOS) for f in full],
            [Image.fromarray(f[ys, xs]) for f in full]]
    gap, head = 8, 24
    width = max(sum(im.width for im in r) + gap * (len(r) - 1) for r in rows)
    height = head + sum(r[0].height for r in rows) + gap
    canvas = Image.new("RGB", (width, height), (8, 9, 12))
    from PIL import ImageDraw
    d = ImageDraw.Draw(canvas)
    y0 = head
    for r in rows:
        x0 = 0
        for i, im in enumerate(r):
            canvas.paste(im, (x0, y0))
            if y0 == head:
                d.text((x0 + 6, 5), titles[i], fill=(232, 230, 223))
            x0 += im.width + gap
        y0 += r[0].height + gap
    canvas.save(png_path)


def compare(os_cube, other, exclude=None):
    """Star widths (luma and per channel, OriginStack / other on the same stars) and noise
    ratios for ``other`` already in OriginStack's flux units, on its own grid."""
    from common_star_fwhm import common_star_fwhm
    luma = common_star_fwhm(os_cube, other, exclude_b=exclude)
    width = []
    for c in range(3):
        r = common_star_fwhm(np.repeat(os_cube[c][None], 3, 0), np.repeat(other[c][None], 3, 0),
                             exclude_b=exclude)
        width.append(float("nan") if r is None else r["ratio_a_over_b"])
    sl = (slice(200, -200), slice(200, -200))
    pix = [lag4_noise(os_cube[c][sl]) / lag4_noise(other[c][sl]) for c in range(3)]
    fwhm = luma["a"] if luma else 4.0
    s_os, s_o = star_scale_noise(os_cube, fwhm), star_scale_noise(other, fwhm)
    return luma, width, pix, [a / b for a, b in zip(s_os, s_o)]


def report(label, luma, width, pix, star):
    if luma:
        print(f"  star width vs {label} (same {luma['n']} stars): OriginStack {luma['a']:.2f} px, "
              f"{label} {luma['b']:.2f} px, ratio {luma['ratio_a_over_b']:.3f}")
    print(f"  per channel, OriginStack / {label} (below 1 = OriginStack sharper / quieter):")
    for c in range(3):
        print(f"    {'RGB'[c]}: star width {width[c]:.3f}   pixel noise {pix[c]:.2f}   "
              f"star-scale noise {star[c]:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session", help="Origin session folder (lights + FinalStackedMaster.tiff)")
    ap.add_argument("--stack", help="existing OriginStack linear FITS for this session")
    ap.add_argument("--siril-stack", help="also compare a Siril stack of the same lights "
                    "(e.g. made by tools/bench_vs_siril.py)")
    ap.add_argument("--workdir", default="bench_origin_out")
    ap.add_argument("--png", help="write a side-by-side crop PNG here")
    args = ap.parse_args()

    from scipy import ndimage as ndi

    from src import fits_file as fits
    name = os.path.basename(os.path.normpath(args.session))
    stack = args.stack
    if not stack:
        os.makedirs(args.workdir, exist_ok=True)
        stack = os.path.join(args.workdir, f"{name}_stacked.fits")
        if not os.path.isfile(stack):
            run_originstack(args.session, stack)
    os_cube = fits.getdata(stack).astype(np.float64)

    org, org_on = register(os_cube, load_origin(args.session))
    gains = channel_gains(os_cube, org_on)
    org_lin = to_os_units(org, gains)
    clip_mask = ndi.binary_dilation((org >= _CLIP).any(0), iterations=3)
    panels = [("Celestron Origin", org_on)]

    print(f"\n{name}")
    print(f"  sizes: OriginStack {os_cube.shape[2]}x{os_cube.shape[1]}, Origin {org.shape[2]}x{org.shape[1]}")
    for c, (g, dev, sa, _sb) in zip("RGB", gains):
        print(f"  Origin {c}: gain {g:.4f}, faint and bright stars within {dev * 100:.1f}% of it; "
              f"sky {sa:.0f}, headroom to clip {65535 - sa:.0f}")
    print(f"  clipped Origin pixels: {(org >= _CLIP).any(0).mean() * 100:.3f}% of the frame")
    report("Origin", *compare(os_cube, org_lin, clip_mask))

    if args.siril_stack:
        # Siril writes float32 in 0..1; same scale as OriginStack's ADU before the gain fit.
        sir, sir_on = register(os_cube, fits.getdata(args.siril_stack).astype(np.float64) * 65535.0)
        sir_lin = to_os_units(sir, channel_gains(os_cube, sir_on))
        print(f"  sizes: Siril {sir.shape[2]}x{sir.shape[1]}")
        report("Siril", *compare(os_cube, sir_lin))
        panels.append(("Siril", sir_on))

    if args.png:
        jpg = os.path.splitext(stack)[0] + ".jpg"
        comparison_png(os_cube, panels, jpg, args.png)
        print(f"  wrote {args.png}")


if __name__ == "__main__":
    main()
