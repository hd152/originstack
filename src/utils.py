"""Utility functions for printing and formatting."""
from __future__ import annotations

import logging
import os
import re
import sys
import time
import unicodedata
from contextlib import contextmanager
from operator import length_hint
from typing import Optional

try:
    import psutil
    HAS_PSUTIL = True
except Exception:
    HAS_PSUTIL = False

_log = logging.getLogger("originstack")


def setup_logging(level: str = 'WARNING', log_file: Optional[str] = None) -> logging.Logger:
    """Configure the 'originstack' logger hierarchy.

    Sets up a named logger so all modules can emit structured log records
    through a single hierarchy rather than using bare ``logging.warning()``.
    The console handler only emits WARNING+ by default; the optional file
    handler captures everything at DEBUG level for post-run diagnostics.

    Args:
        level: Minimum severity shown on the console ('DEBUG', 'INFO',
               'WARNING', 'ERROR').  Does not affect the file handler.
        log_file: Optional path to write a full DEBUG-level log.  Created
                  (or appended to) each run.
    """
    log_level = getattr(logging, level.upper(), logging.WARNING)
    logger = logging.getLogger('originstack')
    logger.setLevel(logging.DEBUG)  # capture everything; handlers filter

    if not logger.handlers:
        ch = logging.StreamHandler(sys.stderr)
        ch.setLevel(log_level)
        ch.setFormatter(logging.Formatter('%(levelname)s [%(module)s]: %(message)s'))
        logger.addHandler(ch)

    if log_file:
        # Remove any existing file handler before adding a new one
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler):
                logger.removeHandler(h)
                h.close()
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            '%(asctime)s %(levelname)-8s [%(name)s.%(module)s]: %(message)s'))
        logger.addHandler(fh)

    return logger


def get_logger() -> logging.Logger:
    """Return the package-level 'originstack' logger."""
    return logging.getLogger('originstack')


def progress_disabled(verbose: bool = False) -> bool:
    """Whether :func:`progress_bar` should draw nothing.

    The desktop app runs under ``pythonw`` with ``sys.stderr is None`` and
    publishes progress through UI events instead.
    """
    stream = sys.stderr
    return bool(verbose or stream is None
                or not callable(getattr(stream, 'write', None))
                or getattr(stream, 'closed', False))


def _progress_line(desc: str, unit: str, n: int, total: int, elapsed: float, width: int,
                   block: str = '█') -> str:
    """One progress line, padded to exactly ``width`` terminal cells so that it covers the last one."""
    width -= sum(unicodedata.east_asian_width(c) in 'WF' for c in desc)   # these take two cells
    rate = n / elapsed if elapsed > 0 else 0.0
    speed = '' if not rate else f', {rate:.1f} {unit}/s' if rate >= 1 else f', {1 / rate:.1f} s/{unit}'
    if not total:
        return f'{desc}: {n} {unit} [{format_time(elapsed)}{speed}]'[:width].ljust(width)
    left = format_time(max(total - n, 0) / rate) if rate else '?'
    head = f'{desc}: {100 * n // total:3d}%|'
    tail = f'| {n}/{total} [{format_time(elapsed)}<{left}{speed}]'
    cells = max(0, min(40, width - len(head) - len(tail)))
    bar = (block * (cells * min(n, total) // total)).ljust(cells)
    return (head + bar + tail)[:width].ljust(width)


def _draw_progress(iterable, total: int, desc: str, unit: str):
    stream = sys.stderr
    block = '█' if 'utf' in (getattr(stream, 'encoding', None) or '').lower() else '#'
    width = 0

    def write(text: str) -> None:
        nonlocal stream
        try:
            if stream is not None:
                stream.write(text)
                stream.flush()
        except (OSError, ValueError):           # the console went away: carry on without a bar
            stream = None

    def draw(n: int, now: float) -> None:
        nonlocal width
        try:
            columns = os.get_terminal_size(stream.fileno()).columns
        except (OSError, ValueError, AttributeError):
            columns = 0                         # redirected to a file or pipe
        width = (columns or 80) - 1             # a full last column would wrap
        write('\r' + _progress_line(desc, unit, n, total, now - start, width, block))

    start = drawn = time.monotonic()
    draw(0, start)
    try:
        for n, item in enumerate(iterable, 1):
            yield item
            now = time.monotonic()
            if now - drawn >= 0.1:
                draw(n, now)
                drawn = now
    finally:
        write('\r' + ' ' * width + '\r')


def progress_bar(iterable, total: Optional[int] = None, desc: str = '', unit: str = 'it',
                 disable: bool = False):
    """Iterate over ``iterable`` while redrawing one progress line on stderr, cleared at the end
    (also when the loop is cancelled). Pass ``disable=progress_disabled(verbose)``."""
    if disable:
        return iter(iterable)
    return _draw_progress(iterable, length_hint(iterable) if total is None else total, desc, unit)


def safe_print(text: str):
    """Print text with fallback for unicode characters on Windows."""
    # Tee into the desktop app's log pane (no-op unless attached).
    try:
        from src.ui_events import get_ui_events
        get_ui_events().log(text)
    except Exception:
        _log.debug("safe_print: ignored error", exc_info=True)
    try:
        print(text)
    except UnicodeEncodeError:
        # Fallback: replace unicode symbols with ASCII
        text = text.replace('✓', '[OK]')
        text = text.replace('✗', '[X]')
        text = text.replace('⚠', '[!]')
        text = text.replace('ℹ', '[i]')
        text = text.replace('─', '-')
        text = text.replace('→', '->')
        text = text.replace('×', 'x')
        text = text.replace('Δ', 'd')
        text = text.replace('≠', '!=')
        text = text.replace('–', '-')
        text = text.replace('—', '--')
        text = text.replace('σ', 'sigma')
        text = text.replace('κ', 'kappa')
        text = text.replace('γ', 'gamma')
        try:
            print(text)
        except UnicodeEncodeError:
            print(text.encode('ascii', errors='replace').decode('ascii'))


def print_header(text: str, char: str = "="):
    """Print a formatted header."""
    safe_print(f"\n{char * 70}")
    safe_print(text)
    safe_print(f"{char * 70}")


def print_quality_table(frames, show_all: bool = False):
    """Print a formatted table of frame quality metrics."""
    if not frames:
        return

    # Filter to only frames with metrics
    frames_with_metrics = [f for f in frames if f.metrics and 'score' in f.metrics]
    if not frames_with_metrics:
        return

    # Header
    safe_print("\n  Frame Quality Details:")
    safe_print("  " + "─" * 110)
    safe_print(f"  {'Frame':<30} {'Bright':>8} {'Bg':>8} {'Noise':>7} {'SNR':>5} "
               f"{'Stars':>6} {'FWHM':>6} {'Sharp':>8} {'Score':>10} {'St':>3}")
    safe_print("  " + "─" * 110)

    for i, f in enumerate(frames_with_metrics):
        if not show_all and len(frames_with_metrics) > 20 and i == 10:
            safe_print(f"  {'...':<30} {'...':>8} {'...':>8} {'...':>7} {'...':>5} "
                       f"{'...':>6} {'...':>6} {'...':>8} {'...':>10} {'...':>3}")
            continue
        elif not show_all and len(frames_with_metrics) > 20 and 10 < i < len(frames_with_metrics) - 10:
            continue

        name = os.path.basename(f.path)
        if len(name) > 30:
            name = name[:27] + "..."

        m = f.metrics
        brightness  = m.get('brightness', 0)
        background  = m.get('background', 0)
        noise       = m.get('noise', 0)
        snr         = m.get('snr', 0)
        stars       = m.get('star_count', 0)
        fwhm        = m.get('fwhm', 0)
        sharpness   = m.get('sharpness', 0)
        score       = m.get('score', 0)
        status      = "✓" if f.accepted else "✗"

        safe_print(f"  {name:<30} {brightness:8.1f} {background:8.1f} {noise:7.2f} {snr:5.1f} "
                   f"{stars:6} {fwhm:6.1f} {sharpness:8.0f} {score:10.1f} {status:>3}")

    safe_print("  " + "─" * 110)


def print_phase(phase_num: int, title: str):
    """Print a phase header."""
    try:
        from src.ui_events import get_ui_events
        wv = get_ui_events()
        wv.phase(phase_num, title)
        wv.log(f"PHASE {phase_num}: {title.upper()}")
    except Exception:
        _log.debug("print_phase: ignored error", exc_info=True)
    print(f"\n{'=' * 70}")
    print(f"PHASE {phase_num}: {title.upper()}")
    print(f"{'=' * 70}")


def read_version() -> str:
    """Reads the app VERSION file. Checks sys._MEIPASS first (PyInstaller's
    onedir frozen-bundle root, where the spec copies VERSION alongside the
    exe), then the repo root, for a source checkout / `python desktop_app.py`
    dev run. Returns 'dev' if neither exists, so a plain checkout with no
    VERSION file (the pre-packaging state) keeps working unchanged."""
    import sys
    from pathlib import Path
    candidates = []
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        candidates.append(Path(meipass) / 'VERSION')
    candidates.append(Path(__file__).resolve().parent.parent / 'VERSION')
    for p in candidates:
        try:
            return p.read_text(encoding='utf-8').strip()
        except OSError:
            continue
    return 'dev'


def native_status() -> str:
    """One-line status of the optional native (Rust) acceleration."""
    try:
        import astro_native
        ver = getattr(astro_native, '__version__', '?')
        # dir() on the compiled extension module includes non-kernel noise
        # (a self-referential 'astro_native' entry among them) -- count only
        # actual callables, not every non-underscore attribute name.
        n_fns = len([f for f in dir(astro_native)
                    if not f.startswith('_') and callable(getattr(astro_native, f, None))])
        return (f"Native accel: astro_native v{ver} ACTIVE - {n_fns} Rust kernels "
                f"(stacking combine, Lanczos warp, aniso diffusion)")
    except Exception:
        return ("Native accel: not installed - using numpy fallback "
                "(build ext/astro_native for ~5-37x on stacking/registration)")


def running_from_store_package() -> bool:
    """True when this copy runs from an MSIX package (the Microsoft Store install). The Store
    updates those copies itself, so the GitHub update notice stays off there."""
    if sys.platform != 'win32':
        return False
    try:
        import ctypes
        length = ctypes.c_uint32(0)
        # APPMODEL_ERROR_NO_PACKAGE (15700) means an ordinary, unpackaged process.
        return ctypes.windll.kernel32.GetCurrentPackageFullName(ctypes.byref(length), None) != 15700
    except Exception:
        return '\\WindowsApps\\' in sys.executable


def should_check_for_update() -> bool:
    """Gate for the self-update check (CLI at startup, desktop app on launch): off
    if $ORIGINSTACK_NO_UPDATE_CHECK is set (any value), or if --offline already put
    net_query into its no-network mode for this process. The check itself
    (src.net_query.check_for_update) is a single unauthenticated GET to GitHub's
    public releases API and fails silent on any error -- this only decides whether
    it's attempted at all, so a truly offline run never even tries the socket."""
    if os.environ.get('ORIGINSTACK_NO_UPDATE_CHECK'):
        return False
    if running_from_store_package():
        return False
    try:
        from src.net_query import is_offline
        return not is_offline()
    except Exception:
        return True


def format_time(seconds: float) -> str:
    """Format seconds as human-readable time."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h {mins}m"


def is_mono_rgb(img, step: int = 16) -> bool:
    """True when an (H, W, 3) image's three channels are the same picture: a mono stack replicated
    to RGB (a foreign mono stack, mono SER/XISF, one narrowband filter). Checked exactly on a
    strided sample: replicated planes are bit-identical, while a real colour image differs almost
    everywhere. Colour steps (Gaia and gray-locus calibration, SCNR) have nothing to do on it."""
    import numpy as np
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[2] != 3:
        return False
    s = a[::step, ::step]
    return bool(np.array_equal(s[..., 0], s[..., 1]) and np.array_equal(s[..., 0], s[..., 2]))


def embed_to_shape(arr, H: int, W: int):
    """Place ``arr`` in the top-left of an ``(H, W[, C])`` zero canvas (crop
    if larger). Pixel coordinates are preserved, so a transform computed on
    the embedded array applies directly to it.

    Shared by ``merge.py`` (a previous stack's own shape rarely matches the
    current run's) and ``difference_imaging.py`` (two independently-stacked
    sessions of the same target routinely differ in pixel dimensions --
    different dither pattern, different Phase 3 common-crop -- even though
    they're the same field). A no-op (identity, no copy) when the shape
    already matches.
    """
    import numpy as np
    if arr.shape[0] == H and arr.shape[1] == W:
        return arr
    if arr.ndim == 3:
        out = np.zeros((H, W, arr.shape[2]), dtype=arr.dtype)
    else:
        out = np.zeros((H, W), dtype=arr.dtype)
    h = min(H, arr.shape[0])
    w = min(W, arr.shape[1])
    out[:h, :w] = arr[:h, :w]
    return out


def embed_on_canvas(arr, H: int, W: int):
    """``embed_to_shape`` that never cuts ``arr``: its canvas is at least ``(H, W)`` and
    grows to hold all of a larger ``arr``. ``registration.warp_onto`` brings it back to
    ``(H, W)`` once the transform is known. Cutting first kept the top-left corner of a
    larger earlier stack, whatever part of it the current field lies in: a third of the
    overlap was left for a field at its centre, none for one at the bottom right."""
    return embed_to_shape(arr, max(H, arr.shape[0]), max(W, arr.shape[1]))


def get_memory_usage_mb() -> float:
    """Get current process memory usage in MB."""
    if HAS_PSUTIL:
        return psutil.Process().memory_info().rss / 1024**2
    return 0.0


def parse_timestamp(when: str):
    """Parse an ISO-8601-ish timestamp to a naive UTC ``datetime``, or None.

    **Offsets are converted, never stripped.** A Celestron Origin
    ``info.json`` and its FITS headers stamp local time with a numeric offset
    (``2026-08-31T20:40:32-0700``). Failing to parse that at all silently
    disables every feature keyed on observation time; merely discarding the
    ``-0700`` puts the timestamp seven hours out, which moves the moon most of
    the way across the sky. A naive timestamp is assumed to already be UTC.

    Serves ``observing_geometry.julian_date`` and the rest of
    ``observing_geometry``, which each carried their own copy of this
    normalisation.
    """
    import datetime as _dt

    if not when:
        return None
    text = str(when).strip()

    dt = None
    # fromisoformat covers 'Z', '+HH:MM' and (3.11+) '+HHMM' in one shot.
    try:
        dt = _dt.datetime.fromisoformat(text.replace('Z', '+00:00'))
    except ValueError:
        naive = text.replace('Z', '').replace('T', ' ')
        for fmt in ('%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%d %H:%M:%S',
                    '%Y-%m-%d %H:%M', '%Y-%m-%d'):
            try:
                dt = _dt.datetime.strptime(naive, fmt)
                break
            except ValueError:
                continue
    if dt is None:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    return dt


# A FITS TIMEZONE value that can be appended to DATE-OBS: '-0700', '+05:30'.
# Anything else ('PDT', 'US/Pacific') would make an unparseable timestamp.
TZ_OFFSET_RE = re.compile(r'[+-]\d{2}:?\d{2}')

_DATE_OBS_KEYS = ('DATE-OBS', 'DATE_OBS', 'DATEOBS')


def obs_time_utc_iso(header=None, fallback=None) -> Optional[str]:
    """Observation time as a naive-UTC ISO string, or None.

    Celestron Origin lights stamp ``DATE-OBS`` in *local* time with the
    offset in a separate ``TIMEZONE`` keyword; ``parse_timestamp`` treats an
    offset-less timestamp as UTC, so reading DATE-OBS alone put every
    time-dependent result seven hours out (a zenith angle of 150 deg -- below
    the horizon -- for a target at 72 deg). A valid TIMEZONE is appended when
    DATE-OBS carries no offset of its own. ``fallback`` (e.g. an info.json
    ``dateTime`` like ``2026-08-31T20:40:32-0700``) is used when the header
    has no DATE-OBS. The result has no offset, so any reader parses it
    too (it rejects ``-0700``).
    """
    when = header_get_first(header, _DATE_OBS_KEYS, cast=str) if header is not None else None
    if when:
        when = when.strip()
        tz = str(header.get('TIMEZONE', '') or '').strip()
        has_time = len(when) > 10          # a bare date takes no offset
        if (has_time and tz and TZ_OFFSET_RE.fullmatch(tz)
                and not TZ_OFFSET_RE.search(when[10:]) and not when.endswith('Z')):
            when += tz
    else:
        when = fallback
    dt = parse_timestamp(when) if when else None
    return dt.isoformat() if dt is not None else None


def diff_mad_sigma(d) -> float:
    """Per-pixel Gaussian sigma from a 1-D array of pixel-pair differences
    (e.g. pixels a few columns apart): 1.4826 * MAD(d) / sqrt(2). Stars and
    nebulosity are a small tail the MAD ignores."""
    import numpy as np
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


# The camera setting a frame was taken at (ISO for DSLRs and the Origin, GAIN for
# most astro cameras). Read with ``header_get_first``: ``a or b or c`` took GAIN 0 --
# a real setting (DWARF mini) -- for "no setting".
CAMERA_SETTING_KEYS = ('ISOSPEED', 'ISO', 'GAIN')


def header_get_first(header, keys, cast=None, default=None):
    """First present, non-None value among ``keys`` in a FITS-header-like
    mapping (anything with ``.get``). With ``cast`` given, the value is run
    through it and a failing cast is treated as absent. Returns ``default``
    when nothing matches.

    Folds the recurring "try each of these header spellings" pattern
    (``DATE-OBS``/``DATE_OBS``/``DATEOBS``, ``EGAIN``/``GAIN``,
    ``SATURATE``/``DATAMAX``, the ``CCD-TEMP`` family, ...).
    """
    if header is None or not hasattr(header, "get"):
        return default
    for key in keys:
        val = header.get(key)
        if val is None:
            continue
        if cast is None:
            return val
        try:
            return cast(val)
        except (TypeError, ValueError):
            continue
    return default


def is_android() -> bool:
    """Running in the Android app (``sys.platform`` says 'linux' there before Python 3.13)."""
    return hasattr(sys, 'getandroidapilevel')


def processes_available() -> bool:
    """Whether a run may start worker processes. An Android app cannot (no POSIX semaphores or
    shared memory): Phase 1 then uses its thread pool, with the same result.
    ``ORIGINSTACK_NO_PROCESSES=1`` turns them off elsewhere, for a test."""
    return not (is_android() or os.environ.get('ORIGINSTACK_NO_PROCESSES') == '1')


def mp_context():
    """The multiprocessing context every process pool here must use: ``spawn``.

    Linux's default start method (``fork`` before Python 3.14) copies the parent after
    it has already started native threads -- the Rust kernels' rayon pool, OpenBLAS --
    into children that inherit that pool's state but none of its threads, so the first
    parallel call in a worker waits forever (seen: a packaged Linux build hung in Phase 1
    with four idle workers). Windows only ever had ``spawn``; using it everywhere makes the
    platforms behave alike, at the cost of each worker importing the stack once."""
    import multiprocessing
    return multiprocessing.get_context("spawn")


_COMPRESSED_EXTS = ('.gz', '.bz2', '.xz', '.zip', '.z')     # fits_file compresses by the name's ending


@contextmanager
def atomic_path(path: str):
    """Yield a temporary name beside ``path`` to write to; it becomes ``path`` only when the
    block ends without an error. Written in place, a full disk or a crash cut the file off and
    the good one it replaced was already gone."""
    path = os.fspath(path)
    ext = os.path.splitext(path)[1]
    tmp = f"{path}.{os.getpid()}.tmp{ext if ext.lower() in _COMPRESSED_EXTS else ''}"
    complete = False
    try:
        yield tmp
        complete = True
        _replace_file(tmp, path)
    except BaseException:
        if not complete or os.path.exists(path):      # else tmp is the only copy left
            try:
                os.remove(tmp)
            except OSError:
                pass            # never made
        raise


def _replace_file(tmp: str, path: str, tries: int = 6) -> None:
    """``os.replace``, tried again for about a second: Windows refuses while a virus scanner
    or a viewer has ``path`` open. A viewer that allows deletion still blocks the replace but
    not a delete and rename, which is safe here: ``tmp`` is complete."""
    for attempt in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt < tries - 1:
                time.sleep(0.07 * (attempt + 1))
    os.remove(path)         # still refused when the file is really locked: path stays as it was
    os.rename(tmp, path)


def save_arrays(path: str, **arrays) -> None:
    """Write named arrays (None is left out) to an uncompressed .npz under exactly ``path``.
    Files that sit beside a user's images go through this and ``load_arrays``, never pickle:
    such a folder can be someone else's, and unpickling runs whatever code the file holds."""
    import numpy as np
    out = {k: np.asarray(v) for k, v in arrays.items() if v is not None}
    for k, v in out.items():
        if v.dtype.hasobject:           # np.savez would pickle it
            raise TypeError(f"save_arrays: {k!r} holds Python objects")
    with atomic_path(path) as tmp, open(tmp, 'wb') as fh:
        np.savez(fh, **out)


def load_arrays(path: str) -> dict:
    """The arrays ``save_arrays`` wrote; a file holding pickled objects raises ValueError."""
    import numpy as np
    with open(path, 'rb') as fh:
        if fh.read(4) != b'PK\x03\x04':          # np.load would try other formats
            raise ValueError(f"not an array file: {path}")
        fh.seek(0)
        with np.load(fh, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def write_fits(hdu, path: str) -> None:
    """Write an HDU or HDUList (``src/fits_file.py``) to ``path``, replacing what is there only once the new
    file is complete. Every FITS output goes through here."""
    with atomic_path(path) as tmp:
        hdu.writeto(tmp, overwrite=True)
