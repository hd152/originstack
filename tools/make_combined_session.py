#!/usr/bin/env python3
"""Build a two-night session out of one published sample session, for tools/check_samples.py.

    python tools/make_combined_session.py SAMPLES_DIR OUT_DIR [--only c15]          # build
    python tools/make_combined_session.py SAMPLES_DIR --fetch [--only c15]          # download the lights it needs

No two of the published sessions show the same field on different nights, so a case is made from
one of them: its first lights stay as they are (``night1``), its last lights are changed into a
second night (``night2``) with other settings and another sky:

* **exposure**: every count above the bias is multiplied and cut at the sensor's top count, in the
  lights and in the dark. Whatever the longer exposure would have burnt out is burnt out here;
* **sky**: a brighter sky is added per colour, with a slope across the frame and a glow in one
  corner, vignetted by the session's own flat and with the shot noise of that light.

The result is the same on every computer (fixed lights, seeded noise). It is not a real second
night: the field turned only as far as it did during the session, the seeing and the pointing are
one evening's, and a multiplied exposure is noisier than a real one (twice the counts with the
photons of one). dev-notes/maintenance.md says what the cases can and cannot catch.

``--fetch`` reads only the needed files out of the Zenodo zip (HTTP range requests; the CRC of every
file is checked) into ``SAMPLES_DIR/_parts/SESSION``. A complete session in SAMPLES_DIR is used first.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PARTS = '_parts'                 # check_samples.py takes folders starting with '_' for no session
TOP_COUNT = 65535
E_PER_ADU = {200: 0.0165, 500: 0.0064}     # measured on the Origin178 (camera_profiles/Origin178.json)


class Case(NamedTuple):
    source: str                  # the published session
    record: int                  # its Zenodo record
    lights: int                  # lights per night: the session's first and its last
    exposure: float              # night2's exposure over night1's
    sky: Tuple[float, float, float]        # added sky, R G B, in ADU of the lights before the exposure factor
    slope: float                 # the added sky changes by this share from one side to the other
    corner: Tuple[float, float, float]     # the lower right corner's glow on top, R G B, ADU
    checks: Tuple[str, ...]      # what must hold: stack_faults.problems, check_samples.fault_problems


CASES: Dict[str, Case] = {
    'c01_whirlpool_bright_sky': Case(
        '01_face-on_spiral_galaxy_M51_Whirlpool', 23895652, 20, 1.0,
        (14000.0, 20000.0, 12000.0), 0.10, (1500.0, 900.0, 1500.0), ('corner', 'flux_scale')),
    'c15_orion_two_exposures': Case(
        '15_emission_nebula_Orion', 25019600, 12, 2.0,
        (300.0, 400.0, 300.0), 0.20, (0.0, 0.0, 0.0), ('grey_patch', 'dark_ring')),
}


def select_cases(only: Optional[str]) -> List[str]:
    """The case names a comma-separated list of prefixes picks (None or '': all)."""
    pre = [p.strip() for p in (only or '').split(',') if p.strip()]
    return [n for n in CASES if not pre or any(n.startswith(p) for p in pre)]


def source_folder(samples: str, case: Case) -> Optional[str]:
    """Where the case's session is: the complete one, or the part ``--fetch`` downloaded."""
    for d in (os.path.join(samples, case.source), os.path.join(samples, PARTS, case.source)):
        if os.path.isfile(os.path.join(d, 'flat.fits')):
            return d
    return None


def pick_lights(names: List[str], n: int) -> Tuple[List[str], List[str]]:
    """The first ``n`` and the last ``n`` lights by name (the Origin numbers them in order)."""
    lights = sorted(x for x in names if os.path.basename(x).lower().startswith('light'))
    if len(lights) < 2 * n:
        raise ValueError(f'{len(lights)} lights, the case needs {2 * n}')
    return lights[:n], lights[-n:]


# --- changing a frame -----------------------------------------------------------------------

def added_sky(shape: Tuple[int, int], case: Case, flat: Optional[np.ndarray] = None) -> np.ndarray:
    """The second night's extra sky on the RGGB mosaic, in ADU of the unchanged lights."""
    h, w = shape
    y = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
    x = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
    slope = 1.0 + case.slope * (x + 0.5 * y)
    # distance from the lower right corner, in frame widths
    glow = np.exp(-0.5 * (((0.5 - x) ** 2 + ((0.5 - y) * h / w) ** 2) / 0.12 ** 2))
    out = np.empty(shape, np.float32)
    for (i, j), c in {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}.items():
        out[i::2, j::2] = (case.sky[c] * slope + case.corner[c] * glow)[i::2, j::2]
    if flat is not None:
        # per colour: the flat lamp's colour is not the sky's
        for i in (0, 1):
            for j in (0, 1):
                f = flat[i::2, j::2]
                out[i::2, j::2] *= f / np.median(f)
    return out


def second_night(frame: np.ndarray, bias: np.ndarray, exposure: float, sky: Optional[np.ndarray] = None,
                 e_per_adu: float = 0.0165, seed: int = 0) -> np.ndarray:
    """A raw frame as the second night's settings and sky would have recorded it (uint16).

    A pixel at the top count stays there: how much light it lost is not known, and the longer
    exposure would have lost it too."""
    v = frame.astype(np.float32) - bias
    if sky is not None:
        rng = np.random.default_rng(seed)
        v += sky + rng.standard_normal(v.shape, dtype=np.float32) * np.sqrt(sky / e_per_adu)
    v = bias + exposure * v
    v[frame >= TOP_COUNT] = TOP_COUNT
    return np.clip(np.rint(v), 0, TOP_COUNT).astype(np.uint16)


def _later(date: str, days: int) -> str:
    """An ISO time moved by whole days; anything else (a flat's '0-00-00...') as it is."""
    from datetime import datetime, timedelta
    try:
        return (datetime.fromisoformat(date) + timedelta(days=days)).isoformat()
    except ValueError:
        return date


def _write_night2(src: str, dst: str, lights: List[str], case: Case) -> None:
    from src import fits_file as fits
    files = sorted(os.listdir(src))
    frames = [f for f in files if f.endswith('.fits') and not f.lower().startswith('light')]
    darks = [f for f in frames if f.lower().startswith('dark')]
    biases = [f for f in frames if f.lower().startswith('bias')]
    b = np.mean([np.asarray(fits.getdata(os.path.join(src, f))).astype(np.float32) for f in biases], axis=0)
    flat = np.asarray(fits.getdata(os.path.join(src, 'flat.fits'))).astype(np.float32) - b
    sky = added_sky(b.shape, case, flat)

    def change(name: str, seed: Optional[int]) -> None:
        with fits.open(os.path.join(src, name)) as h:
            hdr, data = h[0].header.copy(), np.asarray(h[0].data)
        e = E_PER_ADU.get(int(hdr.get('ISOSPEED', 200) or 200), 0.0165)
        out = second_night(data, b, case.exposure, None if seed is None else sky, e, seed or 0)
        for k in ('BZERO', 'BSCALE'):
            hdr.remove(k, ignore_missing=True)
        if hdr.get('EXPTIME'):
            hdr['EXPTIME'] = float(hdr['EXPTIME']) * case.exposure
        if hdr.get('DATE-OBS'):
            hdr['DATE-OBS'] = _later(str(hdr['DATE-OBS']), 7)
        fits.PrimaryHDU(out, hdr).writeto(os.path.join(dst, name), overwrite=True)

    for i, name in enumerate(lights):
        change(name, i + 1)
    for f in darks:
        change(f, None)
    for f in [f for f in frames if f not in darks]:
        shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
    for f in files:
        if not f.endswith('.json'):
            continue
        with open(os.path.join(src, f), encoding='utf-8') as fh:
            doc = json.load(fh)
        info = doc.get('StackedInfo')
        if info:
            info['captureParams']['exposure'] *= case.exposure
            info['stackedDepth'] = len(lights)
            info['dateTime'] = _later(info['dateTime'], 7)
        elif 'exposureTimeMS' in doc:
            doc['exposureTimeMS'] *= case.exposure
        with open(os.path.join(dst, f), 'w', encoding='utf-8') as fh:
            json.dump(doc, fh, indent=1)


def build(name: str, samples: str, out_dir: str) -> str:
    """Write ``OUT_DIR/NAME/night1`` and ``night2``; returns ``OUT_DIR/NAME``."""
    case = CASES[name]
    src = source_folder(samples, case)
    if src is None:
        raise FileNotFoundError(f'{case.source} is not in {samples}; '
                                f'run tools/make_combined_session.py {samples} --fetch --only {name}')
    files = [f for f in os.listdir(src) if os.path.isfile(os.path.join(src, f))]
    first, last = pick_lights(files, case.lights)
    dst = os.path.join(out_dir, name)
    for night in ('night1', 'night2'):
        shutil.rmtree(os.path.join(dst, night), ignore_errors=True)
        os.makedirs(os.path.join(dst, night))
    for f in first + [f for f in files if f.endswith(('.fits', '.json')) and not f.lower().startswith('light')]:
        shutil.copyfile(os.path.join(src, f), os.path.join(dst, 'night1', f))
    _write_night2(src, os.path.join(dst, 'night2'), last, case)
    return dst


# --- downloading only what a case needs -----------------------------------------------------

class _RangeFile(io.RawIOBase):
    """A file on a web server that answers range requests, seekable for ``zipfile``."""

    def __init__(self, url: str):
        self.url, self.pos, self.count = url, 0, 0
        total = self._get('bytes=0-0')[0]
        if '/' not in total:
            raise OSError(f'{url}: the server does not answer range requests')
        self.size = int(total.rsplit('/', 1)[1])

    def _get(self, rng: str) -> Tuple[str, bytes]:
        """The answer's Content-Range ('' when the server ignored the range) and its bytes."""
        for wait in (5, 20, 60, None):
            try:
                with urllib.request.urlopen(
                        urllib.request.Request(self.url, headers={'Range': rng}), timeout=120) as r:
                    if r.status != 206:
                        return '', b''
                    return r.headers.get('Content-Range', ''), r.read()
            except (OSError, HTTPException):
                if wait is None:
                    raise
                time.sleep(wait)
        raise AssertionError('unreachable')

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        data = self._get(f'bytes={self.pos}-{self.pos + n - 1}')[1]
        buf[:len(data)] = data
        self.pos += len(data)
        self.count += len(data)
        return len(data)


def fetch(name: str, samples: str, connections: int = 4) -> int:
    """Download the case's lights and calibration frames; returns the bytes read."""
    case = CASES[name]
    if source_folder(samples, case) == os.path.join(samples, case.source):
        return 0
    url = f'https://zenodo.org/records/{case.record}/files/{case.source}.zip?download=1'
    dst = os.path.join(samples, PARTS, case.source)
    os.makedirs(dst, exist_ok=True)
    index = _RangeFile(url)
    with zipfile.ZipFile(io.BufferedReader(index, 1 << 16)) as z:
        members = {os.path.basename(i.filename): i for i in z.infolist() if not i.is_dir()}
    first, last = pick_lights(list(members), case.lights)
    want = first + last + [n for n in members
                           if n.endswith(('.fits', '.json')) and not n.lower().startswith('light')]
    want = [n for n in want if not (os.path.exists(os.path.join(dst, n))
                                    and os.path.getsize(os.path.join(dst, n)) == members[n].file_size)]

    def some(names: List[str]) -> int:
        f = _RangeFile(url)
        with zipfile.ZipFile(io.BufferedReader(f, 1 << 22)) as z:
            for n in names:
                tmp = os.path.join(dst, n + '.part')
                with z.open(members[n]) as r, open(tmp, 'wb') as w:      # zipfile checks the CRC
                    shutil.copyfileobj(r, w, 1 << 22)
                os.replace(tmp, os.path.join(dst, n))
        return f.count

    with ThreadPoolExecutor(connections) as ex:
        return index.count + sum(ex.map(some, [want[i::connections] for i in range(connections)]))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('samples', help='folder holding the unzipped sample sessions')
    ap.add_argument('out', nargs='?', help='where the built sessions go')
    ap.add_argument('--only', help='comma-separated case name prefixes (e.g. c15)')
    ap.add_argument('--fetch', action='store_true', help='download the files the cases need, and build nothing')
    a = ap.parse_args(argv)
    names = select_cases(a.only)
    if not names and a.fetch:
        print('no combined case asked for, nothing to download')
        return 0
    if not names:
        sys.exit(f'no such case; there are {", ".join(CASES)}')
    if not a.fetch and not a.out:
        ap.error('OUT_DIR is required')
    for n in names:
        t = time.time()
        if a.fetch:
            print(f'{n}: {fetch(n, a.samples) / 1e6:.0f} MB downloaded, {time.time() - t:.0f} s')
        else:
            print(f'{n}: {build(n, a.samples, a.out)}, {time.time() - t:.0f} s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
