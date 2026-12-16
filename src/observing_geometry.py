"""Site + target -> sky-position geometry (alt/az, airmass, parallactic
angle) from an observation time.

One place for the "lat/long + RA/Dec + UTC -> where is it on the sky" math
that the photometry airmass term and the field-rotation prediction need.
The closed forms (``julian_date``, ``gmst_deg``, ``altaz_from_equatorial``)
need no IERS tables, which the packaged app does not ship. astropy is
imported lazily; every function
returns None rather than raising when inputs are missing or unparseable,
so callers can fall back cleanly.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from src.utils import parse_timestamp

_DEG = math.pi / 180.0
_J2000 = 2451545.0


def julian_date(when: str) -> Optional[float]:
    """Julian Date from an ISO-8601 timestamp, or None if unparseable.

    Timezone offsets are honoured, not stripped: a Celestron Origin
    ``info.json`` records local time with an offset
    (``2026-08-31T20:40:32-0700``), and dropping the ``-0700`` puts the
    timestamp seven hours out. Offsets are converted to UTC; a naive
    timestamp is assumed to already be UTC.
    """
    dt = parse_timestamp(when)
    if dt is None:
        return None

    y, m = dt.year, dt.month
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4          # Gregorian calendar correction
    day_frac = (dt.hour + dt.minute / 60.0
                + (dt.second + dt.microsecond * 1e-6) / 3600.0) / 24.0
    return (math.floor(365.25 * (y + 4716))
            + math.floor(30.6001 * (m + 1))
            + dt.day + day_frac + b - 1524.5)


def gmst_deg(jd: float) -> float:
    """Greenwich mean sidereal time in degrees."""
    return (280.46061837 + 360.98564736629 * (jd - _J2000)) % 360.0


def altaz_from_equatorial(ra_deg, dec_deg, lat_deg: float, lst_deg: float):
    """Equatorial -> (altitude, azimuth) in degrees. Array-safe.

    Azimuth is measured from north through east, matching ``altaz``. The
    RA/Dec are taken as of date: J2000 input carries the ~0.35 deg
    precession offset (irrelevant to airmass and field rotation).
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64) * _DEG
    ha = (lst_deg - ra) * _DEG
    phi = lat_deg * _DEG

    sin_alt = np.sin(dec) * np.sin(phi) + np.cos(dec) * np.cos(phi) * np.cos(ha)
    alt = np.arcsin(np.clip(sin_alt, -1.0, 1.0))
    az = np.arctan2(-np.sin(ha) * np.cos(dec),
                    np.sin(dec) * np.cos(phi) - np.cos(dec) * np.sin(phi) * np.cos(ha))
    return np.degrees(alt), np.degrees(az) % 360.0



def _as_utc_iso(when_iso: str) -> Optional[str]:
    """Normalise a timestamp to a UTC string astropy's Time will accept.

    ``astropy.time.Time`` rejects an ISO string carrying a numeric UTC offset
    (``2026-08-31T20:40:35-0700``), which is exactly the format a Celestron
    Origin ``info.json`` and its FITS headers use. Every function in this
    module then returned None on that data, silently dropping the airmass
    extinction term from --photometry. Because they all fail soft by design,
    nothing errored -- the pipeline just quietly did less on the one camera
    this project was written for.
    """
    if not when_iso:
        return None
    dt = parse_timestamp(when_iso)
    if dt is None:
        return str(when_iso).strip()   # let astropy try it unchanged
    return dt.isoformat()


def _altaz_closed_form(ra_deg: float, dec_deg: float, lat_deg: float,
                       lon_deg: float,
                       when_iso: str) -> Optional[Tuple[float, float]]:
    """(alt, az) with no astropy and no IERS tables -- see ``altaz``."""
    jd = julian_date(when_iso)
    if jd is None:
        return None
    lst = (gmst_deg(jd) + float(lon_deg)) % 360.0
    alt, az = altaz_from_equatorial(ra_deg, dec_deg, lat_deg, lst)
    return float(alt), float(az)


def altaz(ra_deg: float, dec_deg: float, lat_deg: float, lon_deg: float,
          height_m: float, when_iso: str) -> Optional[Tuple[float, float]]:
    """(altitude_deg, azimuth_deg) of the target at ``when_iso`` (UTC ISO),
    or None.

    astropy is tried first (it carries the target from J2000 to the equinox of
    date properly), but a closed-form fallback runs when astropy is absent or
    its IERS tables are -- which is the case inside the packaged app, where
    ``packaging/originstack.spec`` strips ``astropy_iers_data``. Without the
    fallback every caller here returned None in the frozen build: --photometry
    silently dropped its airmass extinction term. The fallback works in mean
    equinox of date against J2000 input, so it carries a ~0.35 deg precession
    offset -- irrelevant to airmass, which varies on degree scales.
    """
    try:
        import astropy.units as u
        from astropy.coordinates import AltAz, EarthLocation, SkyCoord
        from astropy.time import Time
    except Exception:
        return _altaz_closed_form(ra_deg, dec_deg, lat_deg, lon_deg, when_iso)
    try:
        loc = EarthLocation(lat=lat_deg * u.deg, lon=lon_deg * u.deg,
                            height=(height_m or 0.0) * u.m)
        when = _as_utc_iso(when_iso)
        if when is None:
            return None
        frame = AltAz(obstime=Time(when), location=loc)
        aa = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg).transform_to(frame)
        return float(aa.alt.deg), float(aa.az.deg)
    except Exception:
        return _altaz_closed_form(ra_deg, dec_deg, lat_deg, lon_deg, when_iso)


def airmass_kasten_young(alt_deg: float) -> Optional[float]:
    """Airmass from altitude via Kasten & Young (1989) -- finite and
    accurate toward the horizon, unlike a plain ``sec z``. None below ~3deg
    altitude (refraction model breaks down)."""
    if alt_deg is None or alt_deg <= 3.0:
        return None
    z = 90.0 - float(alt_deg)
    X = 1.0 / (math.cos(math.radians(z))
               + 0.50572 * (96.07995 - z) ** (-1.6364))
    if not math.isfinite(X) or X <= 0.9:
        return None
    # The additive term makes the formula bottom out a hair below 1.0 at the
    # exact zenith; clamp rather than reject.
    return max(float(X), 1.0)


def airmass(ra_deg: float, dec_deg: float, lat_deg: float, lon_deg: float,
            height_m: float, when_iso: str) -> Optional[float]:
    """Airmass of the target at the field centre for ``when_iso``, or None."""
    aa = altaz(ra_deg, dec_deg, lat_deg, lon_deg, height_m, when_iso)
    if aa is None:
        return None
    return airmass_kasten_young(aa[0])


def zenith_angle_deg(ra_deg: float, dec_deg: float, lat_deg: float,
                     lon_deg: float, height_m: float,
                     when_iso: str) -> Optional[float]:
    """Zenith angle (90 - altitude), or None -- also None when the target is
    at or below the horizon, which only happens with a wrong time or site."""
    aa = altaz(ra_deg, dec_deg, lat_deg, lon_deg, height_m, when_iso)
    if aa is None or aa[0] <= 0.0:
        return None
    return 90.0 - aa[0]


def parallactic_angle_deg(ra_deg: float, dec_deg: float, lat_deg: float,
                          lon_deg: float, when_iso: str) -> Optional[float]:
    """Astronomical parallactic angle q (degrees, measured from north
    towards east) -- the angle between the hour circle and the vertical
    circle through the target. NOTE: this is *not* yet the on-detector
    "toward zenith" direction; the caller must still add the image's
    north position angle. None on failure.

    Local sidereal time comes from ``gmst_deg`` (closed form), not
    ``astropy.time.Time.sidereal_time``. That is deliberate and load-bearing:
    apparent sidereal time needs UT1-UTC from the IERS earth-orientation
    tables, which ``packaging/originstack.spec`` strips from the frozen build
    -- so the astropy path raised FileNotFoundError inside the packaged app,
    was swallowed by the ``except`` below, and returned None. Since
    ``cli._predict_rotation_spread`` calls this on the *default* path, the exe
    and a source checkout silently produced different stacks from the same
    directory. The closed form has no such dependency.

    Mean rather than apparent sidereal time costs at most the equation of the
    equinoxes (~18 arcsec), far below anything either caller resolves.
    """
    try:
        jd = julian_date(when_iso)
        if jd is None:
            return None
        lst = (gmst_deg(jd) + float(lon_deg)) % 360.0
        ha = math.radians((lst - ra_deg + 180.0) % 360.0 - 180.0)  # [-pi, pi]
        dec = math.radians(dec_deg)
        phi = math.radians(lat_deg)
        q = math.atan2(math.sin(ha),
                       math.tan(phi) * math.cos(dec) - math.sin(dec) * math.cos(ha))
        return float(math.degrees(q))
    except Exception:
        return None
