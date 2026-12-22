"""Small astronomy helpers with no dependency beyond numpy: sigma-clipped statistics, times,
angles on the sky and the table a catalogue query returns.

``tests/test_astropy_parity.py`` checks each against astropy, which the app no longer needs.
"""
from __future__ import annotations

import math
from datetime import timedelta
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from src.utils import parse_timestamp

# --------------------------------------------------------------------- statistics


def clipped_median_std(data, sigma: float = 3.0, maxiters: int = 5) -> Tuple[float, float]:
    """(median, standard deviation) of the finite values within ``sigma`` standard deviations of
    the median, clipped up to ``maxiters`` times. ``(nan, nan)`` without a finite value.

    The same operations in the same order as ``astropy.stats.sigma_clipped_stats``, so the same
    numbers to the last bit (and numpy scalars of the data's type, which round what is computed
    from them the same way): Phase 4 sets its sky levels from them.
    """
    kept = np.asarray(data).ravel()
    finite = np.isfinite(kept)
    if not finite.all():
        kept = kept[finite]
    if kept.size == 0:
        return math.nan, math.nan
    median, std = np.median(kept), np.nanstd(kept)
    for _ in range(maxiters):
        inside = kept[(kept >= median - std * sigma) & (kept <= median + std * sigma)]
        if inside.size == kept.size:
            break
        kept = inside
        if kept.size == 0:
            return math.nan, math.nan
        median, std = np.median(kept), np.nanstd(kept)
    return median, std


# --------------------------------------------------------------------- times

_MJD_EPOCH = 2400000.5


def mjd(when: Optional[str]) -> float:
    """Modified Julian Date (UTC) of an ISO timestamp, NaN when it cannot be read."""
    dt = parse_timestamp(when) if when else None
    if dt is None:
        return math.nan
    seconds = dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond * 1e-6
    return float(dt.toordinal() - 678576) + seconds / 86400.0       # 678576: 1858-11-17


def add_seconds(when: str, seconds: float) -> Optional[str]:
    """``when`` plus ``seconds`` as ISO UTC with milliseconds, None when it cannot be read."""
    dt = parse_timestamp(when)
    if dt is None:
        return None
    return (dt + timedelta(seconds=float(seconds))).isoformat(timespec='milliseconds')


def besselian_year(mjd_utc: float) -> float:
    """Besselian epoch (e.g. 2026.97) of a date."""
    return 1900.0 + (mjd_utc + _MJD_EPOCH - 2415020.31352) / 365.242198781


# --------------------------------------------------------------------- angles

def parse_angle(text: str) -> float:
    """``'-05:23:28.1'``, ``'5h 35m 17s'``, ``'12 30'`` or a plain number, in the units of its first
    field. ``ValueError`` when it is none of these."""
    s = str(text).strip()
    negative = s.startswith(('-', '\u2212'))
    body = s.lstrip('+-\u2212').strip().lower()
    for mark in ('h', 'd', 'm', 's', '\u00b0', "'", '"', '\u2032', '\u2033', ':'):
        body = body.replace(mark, ' ')
    parts = [float(p) for p in body.split()]
    if not 1 <= len(parts) <= 3 or any(p < 0 or not math.isfinite(p) for p in parts):
        raise ValueError(f'not an angle: {text!r}')
    if any(p >= 60.0 for p in parts[1:]) or any(p != int(p) for p in parts[:-1]):
        raise ValueError(f'not an angle: {text!r}')
    value = sum(p / 60.0 ** i for i, p in enumerate(parts))
    return -value if negative else value


def parse_ra_dec(ra: str, dec: str) -> Tuple[float, float]:
    """Degrees from sexagesimal hours and degrees."""
    r, d = parse_angle(ra) * 15.0, parse_angle(dec)
    if not -90.0 <= d <= 90.0:
        raise ValueError(f'declination out of range: {dec!r}')
    return r, d


def separation_and_angle(ra1: float, dec1: float, ra2: float, dec2: float) -> Tuple[float, float]:
    """Great-circle distance and position angle (east of north, 0-360) of point 2 seen from
    point 1, all in degrees."""
    d1, d2, dra = math.radians(dec1), math.radians(dec2), math.radians(ra2 - ra1)
    east = math.cos(d2) * math.sin(dra)
    north = math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(dra)
    along = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(dra)
    return (math.degrees(math.atan2(math.hypot(east, north), along)),
            math.degrees(math.atan2(east, north)) % 360.0)


def precess_from_j2000(ra_deg, dec_deg, jd: float):
    """Mean place of date from J2000 (degrees; IAU 1976 angles, good to an arcsecond for
    centuries around 2000)."""
    t = (jd - 2451545.0) / 36525.0
    zeta = math.radians((2306.2181 * t + 0.30188 * t ** 2 + 0.017998 * t ** 3) / 3600.0)
    z = math.radians((2306.2181 * t + 1.09468 * t ** 2 + 0.018203 * t ** 3) / 3600.0)
    theta = math.radians((2004.3109 * t - 0.42665 * t ** 2 - 0.041833 * t ** 3) / 3600.0)
    ra, dec = np.radians(ra_deg) + zeta, np.radians(dec_deg)
    a = np.cos(dec) * np.sin(ra)
    b = math.cos(theta) * np.cos(dec) * np.cos(ra) - math.sin(theta) * np.sin(dec)
    c = math.sin(theta) * np.cos(dec) * np.cos(ra) + math.cos(theta) * np.sin(dec)
    return np.degrees(np.arctan2(a, b) + z) % 360.0, np.degrees(np.arctan2(c, np.hypot(a, b)))


# --------------------------------------------------------------------- catalogues

class Catalog:
    """Named, equally long columns: what a catalogue query returns.

    ``cat['ra']`` is a column (an array), ``cat[3]`` a row (a dict), ``cat[mask]`` a smaller
    catalogue; iterating gives the rows."""

    def __init__(self, columns: Dict[str, np.ndarray]):
        self._columns = {name: np.asarray(col) for name, col in columns.items()}
        if len({len(c) for c in self._columns.values()}) > 1:
            raise ValueError('columns differ in length')

    @property
    def colnames(self) -> List[str]:
        return list(self._columns)

    def __len__(self) -> int:
        return len(next(iter(self._columns.values()))) if self._columns else 0

    def __contains__(self, name) -> bool:
        return name in self._columns

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._columns[key]
        if isinstance(key, (int, np.integer)):
            return {name: col[key] for name, col in self._columns.items()}
        return Catalog({name: col[key] for name, col in self._columns.items()})

    def __setitem__(self, name: str, column) -> None:
        column = np.asarray(column)
        if self._columns and len(column) != len(self):
            raise ValueError('columns differ in length')
        self._columns[name] = column

    def __iter__(self) -> Iterator[dict]:
        return (self[i] for i in range(len(self)))
