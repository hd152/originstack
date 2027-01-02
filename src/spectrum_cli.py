"""The ``spectrum`` subcommand: a folder of grating or prism frames to a labelled star spectrum.

The numbers come from ``src/spectrum.py``; this module reads the frames, picks the wavelength
scale and writes the results: ``<stem>.fits`` (a 1-D spectrum other spectroscopy programs open),
``<stem>.csv`` and ``<stem>.png``.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from src import spectrum as sx
from src.camera_profile import without_serial
from src.models import RunCancelled
from src.utils import atomic_path, progress_bar, read_version, safe_print, write_fits

_log = logging.getLogger("originstack")


def build_spectrum_parser() -> argparse.ArgumentParser:
    """The ``spectrum`` subcommand's parser (also read by tools/build_cli_reference.py)."""
    p = argparse.ArgumentParser(
        prog="originstack.py spectrum",
        description="Star spectrum from frames taken through a grating or prism: finds the "
                    "spectrum in every raw frame, combines them, and labels the lines. "
                    "Experimental: not yet tested on raw frames from a real grating.")
    p.add_argument("-d", "--directory", required=True, metavar="DIR",
                   help="Folder with the raw frames (not the telescope's own stack: it is aligned "
                        "on the field stars, which smears the spectrum). Darks in it are used.")
    p.add_argument("-o", "--output", required=True, metavar="FILE.fits",
                   help="Output spectrum; the .csv table and .png chart go beside it")
    p.add_argument("--near", metavar="X,Y",
                   help="Measure the spectrum closest to this pixel of the first frame instead of the brightest")
    p.add_argument("--reference", metavar="FILE.fits",
                   help="Take the wavelengths from this earlier result: a hot white star (Vega, Sirius, "
                        "Altair...) taken with the same telescope and the grating not touched since. "
                        "For stars without strong hydrogen lines. Colour cameras only")
    p.add_argument("--line", action="append", default=[], metavar="NAME=POSITION",
                   help="A line you recognise: its name (H-alpha, H-beta, Na I D, ...) or wavelength in nm, "
                        "and its position_px from the .csv of an earlier run. Give it two or more times")
    p.add_argument("--prism", action="store_true",
                   help="The spectrum was made by a prism, which spreads blue far more than red. Needs "
                        "--line three times, or --reference")
    p.add_argument("--lines-per-mm", type=float, default=None, metavar="N",
                   help="Grooves per mm of a grating in front of the lens (Star Analyser 100: 100, 200: "
                        "200). Optional; narrows the search for the hydrogen lines")
    p.add_argument("--focal-length", type=float, default=None, metavar="MM",
                   help="Focal length for --lines-per-mm, when the frames do not say")
    p.add_argument("--pixel-size", type=float, default=None, metavar="UM",
                   help="Pixel size for --lines-per-mm, when the frames do not say")
    p.add_argument("--mono", action="store_true", help="The frames are from a monochrome camera")
    p.add_argument("-j", "--jobs", type=int, default=0, metavar="N",
                   help="Frames measured at once (default: 0, automatic)")
    return p


# --------------------------------------------------------------------- reading

def _pair(text: str) -> Tuple[float, float]:
    try:
        x, y = (float(v) for v in text.split(','))
        return x, y
    except ValueError:
        raise sx.SpectrumError(f"--near needs X,Y, not {text!r}") from None


def _nm_per_px(args, header) -> Optional[float]:
    if not args.lines_per_mm:
        return None

    def number(value):
        try:
            return float(value or 0)
        except (TypeError, ValueError):
            return 0.0
    focal = args.focal_length or number(header.get('FOCALLEN'))
    pixel = args.pixel_size or number(header.get('XPIXSZ'))
    if focal <= 0 or pixel <= 0:
        raise sx.SpectrumError("--lines-per-mm needs --focal-length and --pixel-size: the frames do not hold them")
    return pixel * 1e-3 / (focal * args.lines_per_mm) * 1e6


def _choose(traces: List[sx.Trace], last: Optional[sx.Trace], near) -> sx.Trace:
    if last is not None:
        # the same star as in the frame before: close to where it was, and about as bright
        cx, cy = last.x0, last.y0
        return min(traces, key=lambda t: abs(float(t.st(cx, cy)[1])) / 40.0
                   + abs(math.log(max(t.flux, 1.0) / max(last.flux, 1.0))))
    return min(traces, key=lambda t: t.distance(*near)) if near else traces[0]


def _check(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise RunCancelled("cancelled while measuring the spectrum")


def _master_dark(frames: dict, say=safe_print) -> Optional[np.ndarray]:
    from src.frame_discovery import _frame_exptime, select_matching_darks
    from src.io_fits import make_master
    darks = select_matching_darks(frames['light'], frames['dark']) if frames['dark'] else []
    exp = _frame_exptime(frames['light'][0])
    darks = [d for d in darks if exp is None or _frame_exptime(d) in (None, exp)]
    if not darks:
        if frames['dark']:
            say("  The darks do not match the frames' exposure and are not used")
        return None
    say(f"  Darks: {len(darks)}")
    return make_master(darks)


def measure_frames(frames: dict, near=None, jobs: int = 0, say=safe_print,
                   progress: Optional[Callable[[int, int], None]] = None, cancel=None):
    """Every frame's spectrum. Returns (list of (frame, Extracted), list of (name, why not)).
    ``progress(done, total)`` replaces the console line; ``cancel``: an event that stops the work
    between two frames (``RunCancelled``)."""
    from src.io_fits import load_frame, mono_reason
    lights = frames['light']
    dark = _master_dark(frames, say)
    jobs = jobs if jobs > 0 else min(6, max((os.cpu_count() or 2) // 2, 1))
    good, failed, pending = [], [], []
    last: Optional[sx.Trace] = None
    first: Optional[sx.Trace] = None

    def settle():
        _check(cancel)
        f, job = pending.pop(0)
        try:
            good.append((f, job.result()))
        except sx.SpectrumError as e:
            failed.append((os.path.basename(f.path), str(e)))

    pool = ThreadPoolExecutor(jobs)
    try:
        for i, f in enumerate(progress_bar(lights, desc='Spectra', unit='frame', disable=progress is not None)):
            _check(cancel)
            if progress is not None:
                progress(i, len(lights))
            name = os.path.basename(f.path)
            try:
                img, hdr = load_frame(f.path, replicate_mono=False)
            except Exception as e:
                _log.debug("spectrum: cannot read %s", f.path, exc_info=True)
                failed.append((name, f"cannot be read ({e})"))
                continue
            if dark is not None and dark.shape == img.shape:
                clipped = sx.saturation_level(img)
                flat = np.where(img >= clipped, np.nanmax(img), img - dark) if clipped is not None else img - dark
                img = flat.astype(np.float32)
            pattern = None
            if img.ndim == 2 and not mono_reason(hdr):
                pattern = str(hdr.get('BAYERPAT') or hdr.get('COLORTYP') or 'RGGB').strip().upper()
            traces = sx.find_traces(img, angle=None if first is None else first.angle)
            if not traces:
                failed.append((name, "no spectrum found"))
                continue
            tr = _choose(traces, last, near)
            try:
                if first is None:
                    first = tr = sx._orient(img, pattern, tr)
                elif math.cos(math.radians(tr.angle - first.angle)) < 0:
                    tr = tr.reversed()
            except sx.SpectrumError as e:
                failed.append((name, str(e)))
                continue
            last = tr
            pending.append((f, pool.submit(sx.extract, img, pattern, tr)))
            while len(pending) >= 2 * jobs:
                settle()
        while pending:
            settle()
    finally:
        pool.shutdown(cancel_futures=True)
    if progress is not None:
        progress(len(lights), len(lights))
    return good, failed


# --------------------------------------------------------------------- the wavelength scale

def _line_points(specs: List[str], sp: sx.Spectrum) -> List[Tuple[str, float, float]]:
    known = {n.lower(): (n, v) for n, v, _ in sx.LINES}
    known.update({'ha': known['h-alpha'], 'hb': known['h-beta'], 'hg': known['h-gamma'], 'hd': known['h-delta'],
                  'na': known['na i d'], 'mg': known['mg i b']})
    out = []
    for spec in specs:
        name, sep, at = spec.rpartition('=')
        try:
            pos = float(at)
            hit = known.get(name.strip().lower())
            label, nm = hit if hit else (name.strip(), float(name))
        except ValueError:
            raise sx.SpectrumError(f"--line {spec!r}: give NAME=POSITION, with a wavelength in nm or one of: "
                                   + ', '.join(n for n, _, _ in sx.LINES)) from None
        if not sep or not 0 <= pos < sp.s.size:
            raise sx.SpectrumError(f"--line {spec!r}: the position runs from 0 to {sp.s.size - 1}")
        out.append((label, nm, sx.refine_centre(sp, float(sp.s[0]) + pos)))
    return out


def choose_calibration(sp: sx.Spectrum, args, header) -> Tuple[Optional[sx.Calibration], str]:
    """The best scale the options and the star allow, and why there is no better one."""
    if args.line:
        return sx.calibrate_manual(_line_points(args.line, sp), prism=args.prism), ''
    if args.reference:
        ref, ref_cal = load_result(args.reference)
        if ref_cal is None or ref_cal.rough:
            raise sx.SpectrumError(f"{args.reference} has no exact wavelength scale to take over")
        return sx.calibrate_reference(sp, ref, ref_cal), ''
    if args.prism:
        return None, "a prism's scale needs --line three times, or --reference"
    why = ''
    try:
        return sx.calibrate_lines(sp, _nm_per_px(args, header)), ''
    except sx.SpectrumError as e:
        if args.lines_per_mm and 'needs' in str(e):
            raise
        why = str(e)
    try:
        return sx.calibrate_colour(sp), why
    except sx.SpectrumError:
        return None, why


# --------------------------------------------------------------------- writing and reading results

def save_fits(path: str, sp: sx.Spectrum, cal: Optional[sx.Calibration], header, exposure: float) -> None:
    """A 1-D spectrum on an even wavelength step (Angstrom, the convention of spectroscopy
    programs), and extension SAMPLES with what was measured on the sensor: R, G, B (or one row)
    and their errors, from which ``load_result`` restores everything."""
    from src import fits_file as fits
    lo, hi = sx.usable_range(sp)
    y = np.nan_to_num(sp.total[lo:hi])
    if cal is not None:
        nm = cal.nm(sp.s[lo:hi])
        order = np.argsort(nm)
        step = float(np.median(np.abs(np.diff(nm))))
        grid = np.arange(nm.min(), nm.max(), step)
        # light per px becomes light per step of the even grid
        data = np.interp(grid, nm[order], (y / np.abs(cal.dispersion(sp.s[lo:hi])) * step)[order])
        start, delta, kind, unit = grid[0] * 10, step * 10, 'Wavelength', 'Angstrom'
    else:
        data, start, delta, kind, unit = y, float(lo), 1.0, 'PIXEL', 'pixel'
    hdu = fits.PrimaryHDU(data.astype(np.float32))
    h = hdu.header
    for k, v, c in (('CRPIX1', 1.0, ''), ('CRVAL1', float(start), 'first sample'), ('CDELT1', float(delta), 'step'),
                    ('CTYPE1', kind, ''), ('CUNIT1', unit, ''), ('BUNIT', 'ADU', 'light per step, not flux calibrated')):
        h[k] = (v, c)
    for k in ('OBJECT', 'DATE-OBS', 'TELESCOP', 'INSTRUME', 'CAMERA', 'EXPTIME'):
        if header.get(k) not in (None, ''):
            h[k] = header[k]
    h['NFRAMES'] = (sp.n_frames, 'frames combined')
    h['TOTEXP'] = (float(exposure), 's, all frames')
    h['SPCAL'] = (cal.mode if cal else 'none', 'where the wavelengths come from')
    if cal is not None and math.isfinite(cal.rms):
        h['SPRMS'] = (cal.rms * 10, 'Angstrom, scatter of the lines used')
    h['CREATOR'] = f'OriginStack {read_version()}'
    ext = fits.ImageHDU(np.concatenate([sp.flux, sp.error]).astype(np.float32))
    x = ext.header
    x['EXTNAME'] = 'SAMPLES'
    x['S0'] = (float(sp.s[0]), 'px along the streak of the first sample')
    x['NCOLOUR'] = (int(sp.flux.shape[0]), 'rows of light, then as many of errors')
    x['SPFWHM'] = (sp.fwhm, 'px, width across the streak')
    x['SPCAL'] = cal.mode if cal else 'none'
    if cal is not None:
        x['SREF'] = cal.s_ref
        for i, v in enumerate(cal.hartmann or cal.coef):
            x[f'SPC{i}'] = float(v)
        x['SPHART'] = (cal.hartmann is not None, 'prism: nm = SPC0 + SPC1/(s - SPC2)')
        x['SPRMSNM'] = cal.rms if math.isfinite(cal.rms) else -1.0
    write_fits(fits.HDUList([hdu, ext]), path)


def load_result(path: str) -> Tuple[sx.Spectrum, Optional[sx.Calibration]]:
    from src import fits_file as fits
    try:
        with fits.open(path) as hd:
            ext = next(h for h in hd if h.name == 'SAMPLES')
            data, x = np.asarray(ext.data, float), ext.header
            n = int(x['NCOLOUR'])
            sp = sx.Spectrum(x['S0'] + np.arange(data.shape[1], dtype=float), data[:n], data[n:], 1,
                             float(x['SPFWHM']), 0.0)
            if x['SPCAL'] == 'none':
                return sp, None
            c = tuple(float(x[f'SPC{i}']) for i in range(4) if f'SPC{i}' in x)
            hart = bool(x['SPHART'])
            rms = float(x['SPRMSNM'])
            return sp, sx.Calibration(x['SPCAL'], float(x['SREF']), () if hart else c,
                                      rms if rms >= 0 else math.nan, [], c if hart else None)  # type: ignore[arg-type]
    except (OSError, StopIteration, KeyError, ValueError) as e:
        raise sx.SpectrumError(f"{path} is not a result of 'originstack.py spectrum' ({e})") from None


def save_csv(path: str, sp: sx.Spectrum, cal: Optional[sx.Calibration]) -> None:
    norm = sx.normalised(sp, cal)
    nm = cal.nm(sp.s) if cal is not None else np.full(sp.s.size, np.nan)
    names = ('red', 'green', 'blue') if sp.flux.shape[0] == 3 else ('mono',)
    with atomic_path(path) as tmp, open(tmp, 'w', encoding='utf-8', newline='') as f:
        f.write(','.join(('position_px', 'wavelength_nm', 'light', 'light_error', *names, 'continuum_normalised')) + '\n')
        for i in range(sp.s.size):
            if not np.isfinite(sp.total[i]):
                continue
            row = [f'{i}', f'{nm[i]:.4f}' if cal else '', f'{sp.total[i]:.5g}', f'{sp.total_error[i]:.3g}']
            row += [f'{v:.5g}' for v in sp.flux[:, i]]
            row.append(f'{norm[i]:.5f}' if np.isfinite(norm[i]) else '')
            f.write(','.join(row) + '\n')


# --------------------------------------------------------------------- the chart

SURFACE, INK, INK2, GRID, SERIES = '#191919', '#efefef', '#9c9c9c', '#333333', '#338ced'
_W, _H, _SS = 1600, 1000, 2             # drawn at twice the size, then reduced


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                   # Pillow < 10.1: fixed-size bitmap font
        return ImageFont.load_default()


def _ticks(lo: float, hi: float, n: int = 8) -> List[float]:
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [step * k for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


def draw_chart(sp: sx.Spectrum, cal: Optional[sx.Calibration], lines: List[sx.Line], title: str,
               subtitle: str, footer: str):
    """The spectrum as a picture strip in the sensor's own colours, as recorded, and divided by
    its smooth course, where the lines are named. Returns a PIL image."""
    from PIL import Image, ImageDraw
    k = _SS
    im = Image.new('RGB', (_W * k, _H * k), SURFACE)
    dr = ImageDraw.Draw(im)
    lo, hi = sx.usable_range(sp)
    norm = sx.normalised(sp, cal)[lo:hi]
    y = sp.total[lo:hi]
    x = cal.nm(sp.s[lo:hi]) if cal else np.arange(lo, hi, dtype=float)
    if x[-1] < x[0]:
        x, y, norm = x[::-1], y[::-1], norm[::-1]
        rgb = sp.flux[:, lo:hi][:, ::-1]
    else:
        rgb = sp.flux[:, lo:hi]
    left, right = 90, _W - 40
    x_lo, x_hi = float(x[0]), float(x[-1])

    def px(v):
        return left + (np.asarray(v) - x_lo) / (x_hi - x_lo) * (right - left)

    def text(xy, s, size, fill=INK, anchor='la'):
        dr.text((xy[0] * k, xy[1] * k), s, font=_font(size * k), fill=fill, anchor=anchor)

    def curve(values, top, bottom, v_lo, v_hi):
        ok = np.isfinite(values)
        ys = bottom - (np.clip(values[ok], v_lo, v_hi) - v_lo) / (v_hi - v_lo) * (bottom - top)
        dr.line([(float(a) * k, float(b) * k) for a, b in zip(px(x[ok]), ys)], fill=SERIES, width=2 * k,
                joint='curve')

    text((left, 24), title, 30)
    text((left, 64), subtitle, 18, INK2)

    # the strip
    top, bottom = 104, 184
    cols = np.arange(left * k, right * k)
    at = x_lo + (cols / k - left) / (right - left) * (x_hi - x_lo)
    strip = np.stack([np.interp(at, x, np.nan_to_num(np.maximum(c, 0))) for c in rgb])
    strip = np.clip(strip / max(float(np.percentile(strip, 99.7)), 1e-9), 0, 1) ** (1 / 1.8)
    if strip.shape[0] == 1:
        strip = np.repeat(strip, 3, axis=0)
    im.paste(Image.fromarray(np.broadcast_to((strip.T[None] * 255).astype(np.uint8),
                                             ((bottom - top) * k, cols.size, 3)).copy()), (left * k, top * k))

    ticks = _ticks(x_lo, x_hi)

    def frame(top, bottom, name, y_ticks, v_lo, v_hi, fmt):
        for v in y_ticks:
            yy = bottom - (v - v_lo) / (v_hi - v_lo) * (bottom - top)
            dr.line([(left * k, yy * k), (right * k, yy * k)], fill=GRID, width=k)
            text((left - 10, yy), fmt(v), 15, INK2, 'rm')
        for v in ticks:
            dr.line([(float(px(v)) * k, bottom * k), (float(px(v)) * k, (bottom + 6) * k)], fill=INK2, width=k)
            text((float(px(v)), bottom + 10), f'{v:g}', 15, INK2, 'ma')
        text((left, top - 28), name, 17)

    # as recorded
    top, bottom = 236, 480
    peak = float(np.nanpercentile(y, 99.9)) * 1.05
    frame(top, bottom, 'Light recorded, all colours added (per cent of the brightest part)',
          [0, 25, 50, 75, 100], 0, 105, lambda v: f'{v:g}')
    curve(y / peak * 105, top, bottom, 0, 105)

    # lines named, on the flattened curve
    rows: List[float] = []
    placed = []
    for ln in lines:
        name = ln.name + (' (emission)' if ln.depth < 0 else '')
        half = dr.textlength(name, font=_font(15 * k)) / k / 2
        c = min(max(float(px(ln.measured)), left + half), right - half)
        row = next((i for i, end in enumerate(rows) if c - half > end + 14), None)
        if row is None:
            row = len(rows)
            rows.append(0.0)
        rows[row] = c + half
        placed.append((ln, name, c, row))
    label_top = 556
    top = label_top + 24 * max(len(rows), 1) + 12
    bottom = _H - 96
    ok = norm[np.isfinite(norm)]
    v_lo = max(math.floor(float(np.percentile(ok, 0.1)) * 10 - 0.3) / 10, 0.0)
    v_hi = max(math.ceil(float(np.percentile(ok, 99.9)) * 10 + 0.2) / 10, 1.1)
    for ln, name, c, row in placed:
        yy = label_top + 24 * row
        lx = float(px(ln.measured))
        i = int(np.argmin(np.abs(x - ln.measured)))
        end = bottom - (float(np.clip(np.nan_to_num(norm[i], nan=1.0), v_lo, v_hi)) - v_lo) / (v_hi - v_lo) * (bottom - top)
        dr.line([(lx * k, (yy + 20) * k), (lx * k, (end - 6) * k)], fill='#666666', width=k)
    for ln, name, c, row in placed:
        yy = label_top + 24 * row
        w = dr.textlength(name, font=_font(15 * k)) / k / 2 + 3
        dr.rectangle([(c - w) * k, (yy - 1) * k, (c + w) * k, (yy + 19) * k], fill=SURFACE)
        text((c, yy), name, 15, INK, 'ma')
    step = 0.1 if v_hi - v_lo <= 0.6 else 0.2
    y_ticks = [round(step * i, 2) for i in range(math.ceil(v_lo / step - 1e-9), math.floor(v_hi / step + 1e-9) + 1)]
    top_name = label_top
    text((left, top_name - 32), 'Divided by its smooth course: dips are light absorbed in the star or in our air', 17)
    for v in y_ticks:
        yy = bottom - (v - v_lo) / (v_hi - v_lo) * (bottom - top)
        dr.line([(left * k, yy * k), (right * k, yy * k)], fill=GRID, width=k)
        text((left - 10, yy), f'{v:.1f}', 15, INK2, 'rm')
    for v in ticks:
        dr.line([(float(px(v)) * k, bottom * k), (float(px(v)) * k, (bottom + 6) * k)], fill=INK2, width=k)
        text((float(px(v)), bottom + 10), f'{v:g}', 15, INK2, 'ma')
    curve(norm, top, bottom, v_lo, v_hi)
    unit = 'Wavelength (nm)' if cal and not cal.rough else 'Wavelength (nm), ROUGH: from the colours alone' \
        if cal else 'Position along the spectrum (px); no wavelength scale'
    text(((left + right) / 2, bottom + 34), unit, 16, INK, 'ma')
    text((left, _H - 30), footer, 15, INK2)
    return im.resize((_W, _H), Image.LANCZOS)


# --------------------------------------------------------------------- the run

def _frames(n: int) -> str:
    return f"{n} frame" + ('' if n == 1 else 's')


def _scale_text(sp: sx.Spectrum, cal: Optional[sx.Calibration], why: str) -> List[str]:
    if cal is None:
        return [f"No wavelength scale: {why or 'nothing to measure it from'}"]
    lo, hi = sx.usable_range(sp)
    mid = float(sp.s[(lo + hi) // 2])
    disp = abs(float(cal.dispersion(mid)))
    out = []
    if cal.mode == 'lines':
        out.append(f"Wavelengths from {len(cal.lines)} hydrogen lines, which agree to {cal.rms:.2f} nm"
                   + (f" ({cal.note})" if cal.note else ''))
    elif cal.mode == 'manual':
        exact = 3 if cal.hartmann else 2
        out.append(f"Wavelengths from {len(cal.lines)} given lines" + (
            f", which agree to {cal.rms:.2f} nm" if len(cal.lines) > exact else ' (too few to check each other)'))
    elif cal.mode == 'reference':
        out.append("Wavelengths from the calibration star, matched by the sensor's colours")
    else:
        out.append(f"ROUGH wavelengths, up to about 25 nm off: {why}. For exact ones take a hot white star (Vega, "
                   "Sirius, Altair) with the same setup and pass its result with --reference")
    if not cal.rough:
        res = disp * math.hypot(sp.fwhm, 1.4)
        out.append(f"{disp:.3f} nm per pixel; details finer than about {res:.1f} nm blend "
                   f"(R about {float(cal.nm(mid)) / res:.0f})")
    return out


@dataclass
class Result:
    """What a run found and where it was saved."""
    spectrum: sx.Spectrum
    calibration: Optional[sx.Calibration]
    lines: List[sx.Line]
    n_total: int                                    # frames in the folder
    left_out: List[Tuple[str, str]] = field(default_factory=list)       # name, why
    fits_path: str = ''
    csv_path: str = ''
    chart_path: str = ''


def output_paths(output: str) -> Tuple[str, str, str]:
    """The FITS, CSV and PNG a run with this output writes."""
    stem, ext = os.path.splitext(output)
    if ext.lower() not in ('.fits', '.fit'):
        stem, output = output, output + '.fits'
    return output, stem + '.csv', stem + '.png'


def run(args, say=safe_print, progress=None, cancel=None) -> Result:
    """The whole run (also the desktop app's *Star spectrum* window). ``say`` takes the report's
    lines. Nothing is written when it is cancelled."""
    from src.filter_sets import forced_mono
    from src.frame_discovery import _frame_exptime, discover_frames
    if not os.path.isdir(args.directory):
        raise sx.SpectrumError(f"{args.directory} is not a folder")
    near = _pair(args.near) if args.near else None
    with forced_mono(args.mono):
        frames = discover_frames(args.directory)
        # an earlier result saved among the frames is a 1-D image, not a frame
        frames['light'] = [f for f in frames['light'] if str(f.header.get('NAXIS', 2)) != '1']
        if not frames['light']:
            raise sx.SpectrumError(f"no raw frames in {args.directory}")
        say(f"  Frames: {len(frames['light'])}")
        good, failed = measure_frames(frames, near, args.jobs, say, progress, cancel)
    if not good:
        raise sx.SpectrumError(f"no spectrum in any of the {len(failed)} frames; the first: {failed[0][1]}")
    sp = sx.combine([e for _, e in good])
    failed += [(os.path.basename(good[i][0].path), why) for i, why in sp.rejected]
    for name, why in failed[:8]:
        say(f"  Left out {name}: {why}")
    if len(failed) > 8:
        say(f"  ... and {len(failed) - 8} more")
    header = good[0][0].header
    out_of = {i for i, _ in sp.rejected}
    exposure = sum(_frame_exptime(f) or 0.0 for i, (f, _) in enumerate(good) if i not in out_of)
    say(f"  Combined {_frames(sp.n_frames)}; the spectrum is {sp.fwhm:.1f} px wide")
    if sp.saturated > 0.03:
        say(f"  Warning: {100 * sp.saturated:.0f}% of the spectrum is overexposed, so its brightness and "
                   f"line depths there are wrong. Use shorter exposures")
    cal, why = choose_calibration(sp, args, header)
    lines = sx.identify(sp, cal) if cal is not None and not cal.rough else []
    notes = _scale_text(sp, cal, why)
    for n in notes:
        say(f"  {n}")
    for ln in lines:
        say(f"    {ln.name:<24} {ln.nm:7.2f} nm, measured {ln.measured:7.2f}, "
                   f"{abs(ln.depth) * 100:3.0f}% {'emission' if ln.depth < 0 else 'deep'}")
    fits_path, csv_path, chart_path = output_paths(args.output)
    _check(cancel)
    os.makedirs(os.path.dirname(os.path.abspath(fits_path)), exist_ok=True)
    save_fits(fits_path, sp, cal, header, exposure)
    save_csv(csv_path, sp, cal)
    date = str(header.get('DATE-OBS') or '')[:10]
    parts = [p for p in (date, _frames(sp.n_frames), f"{exposure:g} s in all" if exposure else '',
                         without_serial(header.get('TELESCOP') or header.get('INSTRUME'))) if p]
    img = draw_chart(sp, cal, lines, f"Spectrum of {header.get('OBJECT') or 'a star'}", ', '.join(parts),
                     '. '.join(n.split(': ')[0] if n.startswith('ROUGH') else n for n in notes))
    with atomic_path(chart_path) as tmp:
        img.save(tmp, format='PNG')
    for p in (fits_path, csv_path, chart_path):
        say(f"  Saved {p}")
    return Result(sp, cal, lines, len(frames['light']), failed, fits_path, csv_path, chart_path)


def run_spectrum_cli(argv=None) -> int:
    p = build_spectrum_parser()
    args = p.parse_args(argv)
    safe_print("Star spectrum")
    try:
        run(args)
        return 0
    except sx.SpectrumError as e:
        safe_print(f"  Error: {e}")
        return 1
