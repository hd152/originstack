"""Make the result figures and the graphical abstract of the manuscript.

Needs numpy, scipy, astropy and matplotlib, and the repository on the path (it imports src.frc and
src.debayer). The inputs come from one OriginStack run and one tools/bench_vs_siril.py run on the
same session (see README.md in paper/):

    python make_figures.py frc HALVES.npz
    python make_figures.py lightcurve LIGHTCURVES.csv STATS.csv SOURCE_ID
    python make_figures.py siril ORIGINSTACK.fits SIRIL.fits X Y SIZE OS_FWHM SIRIL_FWHM [DX DY]
    python make_figures.py graphical RAW_LIGHT.fits PROCESSED.jpg LIGHTCURVES.csv SOURCE_ID

Each writes its PDF (and the graphical abstract a PNG) beside this script.
"""
from __future__ import annotations

import csv
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))

from src.debayer import luminance  # noqa: E402
from src.frc import FRC_THRESHOLD, fourier_ring_correlation, resolution_period  # noqa: E402

INK = '#14213a'
LINE = '#56667c'
ACCENT = '#1d7f86'
WARM = '#b5563a'
COL_W = 3.54   # inches, one journal column (90 mm)
FULL_W = 7.48  # inches, full page width (190 mm)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.edgecolor': LINE,
    'axes.labelcolor': INK, 'xtick.color': LINE, 'ytick.color': LINE, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
})


def _out(name):
    return os.path.join(HERE, name)


# --------------------------------------------------------------------------- FRC
def fig_frc(halves_path, crop=1536):
    d = np.load(halves_path)
    a, b = luminance(np.ascontiguousarray(d['a'])), luminance(np.ascontiguousarray(d['b']))
    h, w = a.shape
    y0, x0 = (h - crop) // 2, (w - crop) // 2
    a, b = a[y0:y0 + crop, x0:x0 + crop], b[y0:y0 + crop, x0:x0 + crop]
    freq, frc = fourier_ring_correlation(a, b)
    period = resolution_period(freq, frc)
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    ax.plot(freq, frc, color=ACCENT, lw=1.2)
    ax.axhline(FRC_THRESHOLD, color=LINE, lw=0.8, ls='--')
    ax.text(0.495, FRC_THRESHOLD + 0.03, '1/7 threshold', ha='right', va='bottom', color=LINE, fontsize=7)
    if period:
        ax.axvline(1 / period, color=WARM, lw=0.8)
        ax.text(1 / period + 0.006, 0.62, f'{period:.1f} px period', color=WARM, fontsize=7)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(-0.05, 1.02)
    ax.set_xlabel('Spatial frequency (cycles per pixel)')
    ax.set_ylabel('Fourier ring correlation')
    ax.text(0.36, 0.93, f"Odd / even half-stacks\n({int(d['na'])} + {int(d['nb'])} frames)",
            color=ACCENT, fontsize=7, va='top')
    fig.tight_layout()
    fig.savefig(_out('frc.pdf'))
    print(f'frc.pdf: crossing at {period:.2f} px' if period else 'frc.pdf: no crossing')


# --------------------------------------------------------------------------- light curve
def _read_lc(lc_path, source_id):
    t, m, e = [], [], []
    with open(lc_path, newline='') as fh:
        for r in csv.DictReader(fh):
            if r['source_id'] == source_id and r['mag_g'] and not r['flag']:
                t.append(float(r['mjd']))
                m.append(float(r['mag_g']))
                e.append(float(r['magerr_g']))
    return np.array(t), np.array(m), np.array(e)


def fig_lightcurve(lc_path, stats_path, source_id):
    t, m, e = _read_lc(lc_path, source_id)
    with open(stats_path, newline='') as fh:
        stats = list(csv.DictReader(fh))
    star = next(s for s in stats if s['source_id'] == source_id)
    rows = [s for s in stats if s['chi2red_g'] not in ('', 'nan') and s['n_saturated'] == '0']
    g = np.array([float(s['gaia_g']) for s in rows])
    c = np.array([float(s['chi2red_g']) for s in rows])
    ens = np.array([s['is_ensemble'] == '1' for s in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_W, 2.4), gridspec_kw={'width_ratios': [1.5, 1]})
    minutes = (t - t.min()) * 24 * 60
    ax1.errorbar(minutes, m, yerr=e, fmt='o', ms=2.2, color=ACCENT, ecolor='#9fc6c9', elinewidth=0.7, capsize=0)
    ax1.axhline(np.average(m, weights=1 / e ** 2), color=LINE, lw=0.8, ls='--')
    ax1.invert_yaxis()
    ax1.set_xlabel('Time since first frame (min)')
    ax1.set_ylabel('Green-channel magnitude')
    ax1.set_title(f"(a) Gaia DR3 {source_id}, G = {float(star['gaia_g']):.2f}: "
                  f"reduced $\\chi^2$ = {float(star['chi2red_g']):.2f}", loc='left')
    ax2.scatter(g[~ens], c[~ens], s=5, color=LINE, alpha=0.6, lw=0, label='Other stars')
    ax2.scatter(g[ens], c[ens], s=5, color=ACCENT, alpha=0.8, lw=0, label='Comparison ensemble')
    ax2.axhline(1, color=INK, lw=0.6)
    med = float(np.median(c))
    ax2.axhline(med, color=WARM, lw=0.8, ls='--')
    ax2.text(g.min(), med * 1.12, f'median {med:.2f}', color=WARM, fontsize=7)
    ax2.set_yscale('log')
    ax2.set_xlabel('Gaia G (mag)')
    ax2.set_ylabel('Reduced $\\chi^2$ against a constant')
    ax2.set_title(f'(b) All {len(rows)} unsaturated stars', loc='left')
    ax2.legend(loc='upper right', frameon=False, markerscale=2)
    fig.tight_layout()
    fig.savefig(_out('lightcurve.pdf'))
    print(f'lightcurve.pdf: {len(t)} points, median chi2 {med:.2f} over {len(rows)} stars')


# --------------------------------------------------------------------------- Siril comparison
def _asinh_display(img, black, white, soft=0.02):
    x = np.clip((img - black) / (white - black), 0, None)
    return np.clip(np.arcsinh(x / soft) / np.arcsinh(1 / soft), 0, 1)


def fig_siril(os_path, siril_path, x, y, size, os_fwhm, siril_fwhm, dx=0, dy=0):
    """Same field from both stacks. (x, y) is the crop centre in Siril's image; (dx, dy) the whole-pixel
    offset of OriginStack's grid (found by cross-correlation), so neither crop is resampled."""
    from astropy.io import fits
    imgs = []
    for p in (siril_path, os_path):
        d = fits.getdata(p).astype(np.float32)
        if d.ndim == 3 and d.shape[0] == 3:
            d = np.transpose(d, (1, 2, 0))
        imgs.append(luminance(np.ascontiguousarray(d)))
    s = size // 2
    crops = [im[cy - s:cy + s, cx - s:cx + s] for im, (cx, cy) in zip(imgs, ((x, y), (x + dx, y + dy)))]
    # Same display for both: black at each crop's sky median, white at the OriginStack crop's
    # 99.7th percentile, after scaling Siril's crop to OriginStack's flux by a least-squares fit.
    sky = [float(np.median(c)) for c in crops]
    a = np.polyfit(crops[0].ravel() - sky[0], crops[1].ravel() - sky[1], 1)[0]
    shown = [(crops[0] - sky[0]) * a, crops[1] - sky[1]]
    white = float(np.percentile(shown[1], 99.7))
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, FULL_W / 2 + 0.25))
    for ax, im, title in zip(axes, shown, (f'(a) Siril: shared-star FWHM {siril_fwhm:.2f} px',
                                            f'(b) OriginStack: shared-star FWHM {os_fwhm:.2f} px')):
        ax.imshow(_asinh_display(im, 0.0, white), cmap='gray', origin='lower', interpolation='nearest')
        ax.set_title(title, loc='left')
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
    fig.tight_layout()
    fig.savefig(_out('siril_crop.pdf'), dpi=300)
    print('siril_crop.pdf')


# --------------------------------------------------------------------------- graphical abstract
def _raw_preview(path):
    """A Bayer light as a 2x2-binned colour image, stretched for display."""
    from astropy.io import fits
    raw = fits.getdata(path).astype(np.float32)
    r, g1, g2, b = raw[0::2, 0::2], raw[0::2, 1::2], raw[1::2, 0::2], raw[1::2, 1::2]
    rgb = np.dstack([r, (g1 + g2) / 2, b])
    lo = np.percentile(rgb, 25, axis=(0, 1))
    hi = np.percentile(rgb, 99.8, axis=(0, 1))
    return np.dstack([_asinh_display(rgb[..., i], lo[i], hi[i], soft=0.05) for i in range(3)])


def fig_graphical(raw_path, jpg_path, lc_path, source_id):
    from PIL import Image
    raw = _raw_preview(raw_path)
    done = np.asarray(Image.open(jpg_path).convert('RGB')) / 255.0
    t, m, e = _read_lc(lc_path, source_id)
    w_in, h_in = 13.28 / 2.54 * 2, 5.31 / 2.54 * 2   # 1328 x 531 px at 200 dpi, Elsevier's minimum
    fig = plt.figure(figsize=(w_in, h_in))
    fig.patch.set_facecolor('white')
    ax_raw = fig.add_axes([0.02, 0.17, 0.27, 0.64])
    ax_done = fig.add_axes([0.37, 0.17, 0.27, 0.64])
    ax_lc = fig.add_axes([0.765, 0.27, 0.215, 0.50])
    for ax, im, title in ((ax_raw, raw, 'One 20 s sub-exposure'), (ax_done, done, 'OriginStack: 158 frames')):
        ax.imshow(im, origin='upper')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=11, loc='left')
    minutes = (t - t.min()) * 24 * 60
    ax_lc.errorbar(minutes, m, yerr=e, fmt='o', ms=2, color=ACCENT, ecolor='#9fc6c9', elinewidth=0.6)
    ax_lc.invert_yaxis()
    ax_lc.set_title('Photometry with error bars', fontsize=11, loc='left')
    ax_lc.set_xlabel('Minutes', fontsize=9)
    ax_lc.set_ylabel('Magnitude', fontsize=9)
    ax_lc.tick_params(labelsize=8)
    for x0 in (0.305, 0.66):
        fig.patches.append(matplotlib.patches.FancyArrow(x0, 0.49, 0.04, 0, width=0.012, head_width=0.05,
                                                         head_length=0.015, color=LINE, transform=fig.transFigure))
    fig.text(0.02, 0.06, 'Raw smart-telescope frames  →  calibrated, flux-preserving linear stack '
             '(proper coaddition)  →  picture and photometry from the same data',
             fontsize=10.5, color=INK)
    fig.text(0.02, 0.89, 'OriginStack', fontsize=15, weight='bold', color=INK)
    fig.savefig(_out('graphical_abstract.png'), dpi=200)
    fig.savefig(_out('graphical_abstract.pdf'))
    print('graphical_abstract.png / .pdf')


if __name__ == '__main__':
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == 'frc':
        fig_frc(rest[0])
    elif cmd == 'lightcurve':
        fig_lightcurve(rest[0], rest[1], rest[2])
    elif cmd == 'siril':
        fig_siril(rest[0], rest[1], int(rest[2]), int(rest[3]), int(rest[4]), float(rest[5]), float(rest[6]),
                  *(int(v) for v in rest[7:9]))
    elif cmd == 'graphical':
        fig_graphical(rest[0], rest[1], rest[2], rest[3])
    else:
        sys.exit(__doc__)
