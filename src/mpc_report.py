"""Getting asteroid positions to the Minor Planet Center (MPC), toolkit-free.

``field_check`` measures one session and writes its ADES report. A first-time observer needs more
than one session: the MPC gives an observatory code only for a single submission, under the
placeholder code ``XXX``, that holds (docs.minorplanetcenter.net, "Observatory Codes", read
2026-12-24):

* at least ten *numbered near-Earth* asteroids, each fainter than magnitude 16 -- no comets,
  no main-belt asteroids counted, nothing unnumbered;
* each on two nights, three to five positions a night (one single position rejects the whole
  file), at least one of them with a magnitude;
* a comment line with the site: ``Long. 123 45 67.8 E, Lat. 12 34 56.7 N, Alt. 123m, Google Earth``.

``collect`` gathers the measured movers from the ``*_field_check.json`` files under a folder,
``progress`` says what each still lacks, ``write_request`` writes the one file. Nothing here uses
the network and nothing is sent: the observer uploads the file.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

_log = logging.getLogger("originstack")

NEEDED_OBJECTS = 10
NEEDED_NIGHTS = 2
MIN_PER_NIGHT = 3
MAX_PER_NIGHT = 5
BRIGHT_LIMIT = 16.0         # every object must be fainter than this
MIN_REPORTED = 2            # an object with one position rejects the whole submission
NIGHT_GAP_H = 8.0           # a longer gap between two positions of an object: another night

URL_CODE_RULES = ('https://docs.minorplanetcenter.net/mpc-ops-docs/observatory-and-program-codes/'
                  'observatory-codes/')
URL_CODE_FORM = 'https://minorplanetcenter.net/new_obscode_request'
URL_TARGETS = 'https://minorplanetcenter.net/whatsup/index'
URL_TEST = 'https://minorplanetcenter.net/submit_psv_test'
URL_SUBMIT = 'https://minorplanetcenter.net/submit_psv'

SUFFIX = '_field_check.json'
REQUEST_NAME = 'mpc_code_request.psv'
SOURCES = ('Google Earth', 'Google Maps', 'GPS')

_NAME = re.compile(r'(?:[^\W\d_]\.(?:-[^\W\d_]\.)? )+[^\W\d_][^|\r\n]*')
_CODE = re.compile(r'[A-Za-z0-9]{3,4}')
_DECIMAL_PAIR = re.compile(r'\s*([+-]?\d{1,2}\.\d{5,})\s*[,;\s]\s*([+-]?\d{1,3}\.\d{5,})\s*')
_DMS = re.compile(r'(\d{1,3})\s*[°\s]\s*(\d{1,2})\s*[\'′’\s]\s*(\d{1,2}\.\d+)\s*(?:["″”]|\'\')?\s*([NSEW])',
                  re.IGNORECASE)


def valid_name(name: str) -> bool:
    """The MPC's form: initials, each with a point and a space, then the surname ('J. R. Smith')."""
    return bool(_NAME.fullmatch(str(name or '').strip()))


def valid_code(code: str) -> bool:
    """Looks like an assigned observatory code (``XXX`` is the placeholder for having none)."""
    code = str(code or '').strip()
    return bool(_CODE.fullmatch(code)) and code.upper() != 'XXX'


# ---------------------------------------------------------------------------
# The site
# ---------------------------------------------------------------------------

def parse_site(text: str) -> Optional[Tuple[float, float]]:
    """(latitude, longitude) in degrees, north and east positive, from what a map's "copy
    coordinates" gives: ``40.712345, -74.012345`` or ``40°42'44.4"N 74°00'44.4"W``. None when it
    is neither, out of range, or coarser than the 0.1 arcsec the MPC asks for."""
    text = str(text or '')
    m = _DECIMAL_PAIR.fullmatch(text)
    if m:
        lat, lon = float(m[1]), float(m[2])
    else:
        found: Dict[str, float] = {}
        for d, mi, s, h in _DMS.findall(text):
            if int(mi) >= 60 or float(s) >= 60:
                return None
            h = h.upper()
            axis = 'lat' if h in 'NS' else 'lon'
            if axis in found:
                return None
            value = int(d) + int(mi) / 60 + float(s) / 3600
            found[axis] = -value if h in 'SW' else value
        if len(found) != 2:
            return None
        lat, lon = found['lat'], found['lon']
        if lon > 180:                        # degrees east of Greenwich, past 180
            lon -= 360
    return (lat, lon) if abs(lat) <= 90 and abs(lon) <= 180 else None


def _dms(value: float) -> str:
    tenths = int(round(abs(value) * 36000))              # carries 59.96" over to the next minute
    d, rest = divmod(tenths, 36000)
    m, s = divmod(rest, 600)
    return f"{d} {m:02d} {s / 10:04.1f}"


def site_line(lat: float, lon: float, altitude_m: float, source: str) -> str:
    """The site comment, in the words the MPC's example uses."""
    return (f"Long. {_dms(lon)} {'W' if lon < 0 else 'E'}, Lat. {_dms(lat)} {'S' if lat < 0 else 'N'}, "
            f"Alt. {altitude_m:.0f}m, {source}")


# ---------------------------------------------------------------------------
# What the field checks measured
# ---------------------------------------------------------------------------

class Session(NamedTuple):
    path: str
    mtime: float
    telescope: Optional[Dict[str, Any]]
    movers: List[Dict[str, Any]]


class Progress(NamedTuple):
    """One asteroid's standing. ``nights``: the usable nights' observations; ``state``: ``ready``,
    ``nights`` (a second night is missing), ``positions`` (no night has three positions),
    ``magnitude``, ``bright``, ``not_nea`` or ``unnumbered``."""
    number: str
    name: str
    mag: Optional[float]
    nights: List[List[Dict[str, Any]]]
    state: str


def load_session(path: str) -> Optional[Session]:
    """The measured movers of one field check, or None: unreadable, written before the positions
    were kept, or from frames whose times cannot be trusted."""
    try:
        with open(path, encoding='utf-8') as fh:
            data = json.load(fh)
        if not data.get('mpc_times_ok'):
            return None
        movers = []
        for m in data.get('movers') or []:
            obs = [dict(o, time=datetime.fromisoformat(o['time']), ra=float(o['ra']),
                        dec=float(o['dec']), rms_arcsec=float(o['rms_arcsec']))
                   for o in m.get('observations') or []]
            if obs:
                movers.append(dict(m, observations=sorted(obs, key=lambda o: o['time'])))
        return Session(path, os.path.getmtime(path), data.get('telescope'), movers)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        _log.debug("field check result %s not used: %s", path, exc)
        return None


def collect(folder: str, stop: Optional[Callable[[], bool]] = None) -> List[Session]:
    """Every usable field check under ``folder``. ``stop`` is asked once per folder."""
    out = []
    for root, dirs, files in os.walk(folder):
        if stop is not None and stop():
            break
        dirs[:] = [d for d in dirs if not d.endswith('_checkpoint')]
        for f in files:
            if f.endswith(SUFFIX):
                s = load_session(os.path.join(root, f))
                if s is not None:
                    out.append(s)
    return out


def _span(obs: Sequence[Dict[str, Any]]) -> Tuple[datetime, datetime]:
    half = [timedelta(seconds=float(o.get('exp_s') or 0.0) / 2) for o in obs]
    return min(o['time'] - h for o, h in zip(obs, half)), max(o['time'] + h for o, h in zip(obs, half))


def _distinct(runs: List[Tuple[float, List[Dict[str, Any]]]]) -> List[Dict[str, Any]]:
    """The observations of ``(file time, observations)`` runs, without a session stacked twice:
    of runs that overlap in time, the one with more positions (then the newer) is kept."""
    kept: List[List[Dict[str, Any]]] = []
    for _mtime, obs in sorted(runs, key=lambda r: (-len(r[1]), -r[0])):
        lo, hi = _span(obs)
        if all(hi <= a or lo >= b for a, b in map(_span, kept)):
            kept.append(obs)
    return sorted((o for obs in kept for o in obs), key=lambda o: o['time'])


def _nights(obs: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    out: List[List[Dict[str, Any]]] = []
    for o in obs:
        if out and (o['time'] - out[-1][-1]['time']).total_seconds() <= NIGHT_GAP_H * 3600:
            out[-1].append(o)
        else:
            out.append([o])
    return out


def _has_mag(o: Dict[str, Any]) -> bool:
    return o.get('mag') is not None and math.isfinite(o['mag'])


def _thin(night: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """At most ``MAX_PER_NIGHT`` positions, spread over the night, one with a magnitude."""
    n = len(night)
    if n <= MAX_PER_NIGHT:
        return night
    pick = [round(i * (n - 1) / (MAX_PER_NIGHT - 1)) for i in range(MAX_PER_NIGHT)]
    if not any(_has_mag(night[i]) for i in pick):
        with_mag = next((i for i in range(n) if _has_mag(night[i])), None)
        if with_mag is not None:
            pick[min(range(MAX_PER_NIGHT), key=lambda k: abs(pick[k] - with_mag))] = with_mag
    return [night[i] for i in sorted(pick)]


def progress(sessions: Sequence[Session]) -> List[Progress]:
    """Every identified asteroid measured so far, the ones ready for the request first."""
    runs: Dict[str, List[Tuple[float, List[Dict[str, Any]]]]] = {}
    about: Dict[str, Dict[str, Any]] = {}
    for s in sessions:
        for m in s.movers:
            key = m.get('number') or m.get('designation')
            if key:
                runs.setdefault(str(key), []).append((s.mtime, m['observations']))
                about.setdefault(str(key), m)
    out = []
    for key, r in runs.items():
        m = about[key]
        obs = _distinct(r)
        full = [n for n in _nights(obs) if len(n) >= MIN_PER_NIGHT]
        nights = [_thin(n) for n in full if any(_has_mag(o) for o in n)]
        mags = [o['mag'] for o in obs if _has_mag(o)]
        if m.get('v_mag') is not None:
            mags.append(float(m['v_mag']))
        if not m.get('number'):
            state = 'unnumbered'
        elif not str(m.get('class') or '').upper().startswith('NEA'):
            state = 'not_nea'
        elif mags and min(mags) <= BRIGHT_LIMIT:
            state = 'bright'
        elif len(nights) >= NEEDED_NIGHTS:
            state = 'ready'
        elif not full:
            state = 'positions'
        elif len(nights) < len(full):
            state = 'magnitude'
        else:
            state = 'nights'
        out.append(Progress(str(m.get('number') or ''), str(m.get('identified') or key),
                            min(mags) if mags else None, nights, state))
    order = ('ready', 'nights', 'magnitude', 'positions', 'bright', 'not_nea', 'unnumbered')
    return sorted(out, key=lambda p: (order.index(p.state), p.name))


def one_telescope(sessions: Sequence[Session]) -> List[Session]:
    """The sessions of the telescope with the most ready asteroids: a report names one."""
    groups: Dict[str, List[Session]] = {}
    for s in sessions:
        if s.telescope:
            groups.setdefault(json.dumps(s.telescope, sort_keys=True), []).append(s)
    return max(groups.values(), default=[], key=lambda g: (
        sum(p.state == 'ready' for p in progress(g)), sum(len(s.movers) for s in g)))


def write_request(path: str, sessions: Sequence[Session], observer: str, site: str) -> int:
    """The observatory-code request: every ready asteroid, both (or more) nights, code ``XXX``,
    the ``site_line`` comment. ``sessions`` share a telescope (``one_telescope``). Returns the
    number of asteroids. ValueError when the MPC would turn the file down."""
    from src.field_check import write_ades_psv
    ready = [p for p in progress(sessions) if p.state == 'ready']
    if len(ready) < NEEDED_OBJECTS:
        raise ValueError(f"{len(ready)} of {NEEDED_OBJECTS} asteroids are ready")
    if not valid_name(observer):
        raise ValueError("the observer's name must be initials and surname, e.g. J. Smith")
    movers = []
    for p in ready:
        for night in p.nights:               # a tracklet per object and night, each its own name
            movers.append({'trk_sub': f"OSR{len(movers) + 1:04d}", 'number': p.number,
                           'designation': None, 'observations': night})
    write_ades_psv(path, movers, None, observer.strip(), None, sessions[0].telescope, site=site)
    return len(ready)
