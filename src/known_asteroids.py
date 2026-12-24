"""Known asteroids measured along their predicted paths (``--field-check``).

The blind mover search (``src/moving_objects.py``) needs a detection in single frames and at
least two star widths of motion. A smart telescope's 20-30 s frames rarely give either: of four
asteroids of V 15.1-16.2 in three Origin sessions (2026-12-24) it linked none, while stacks cut
along the paths JPL predicts gave three of them at SNR 17-35, 0.3-0.6" from JPL's positions.

So the known ones are looked for where they must be:

  1. ``start`` asks IMCCE SkyBoT for the field's known objects in the background as the run
     begins (the answer takes ~40 s);
  2. ``cut_tracks`` runs at the end of Phase 3, while the aligned frames still exist: it stacks
     small windows along each bright object's predicted path, over the whole session and over
     its thirds and halves;
  3. ``measure`` runs in the field check, which has the zero point, the apertures and Gaia. An
     object counts as seen only when it is measured on the whole-session stack near its
     prediction *and* on two or more parts of the session moving with it. A fixed source (a
     star Gaia lacks, a galaxy's knot) stays behind the moving window and fails that.

The position is the measured centroid; the prediction only says where to look. SkyBoT is asked
for geocentric positions, and the shift to the observing site (up to 8.8" at 1 au) is applied
here, so the site's coordinates are never sent anywhere.
"""
from __future__ import annotations

import logging
import math
import threading
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_log = logging.getLogger("originstack")

MAX_V = 18.0                # fainter ones are beyond a session's stack on these telescopes
MAX_OBJECTS = 30            # brightest first; bounds the time spent cutting windows
MIN_MOTION_FWHM = 1.0       # over the session; with less a star cannot be told from the asteroid
POSITION_TOL_ARCSEC = 3.0   # whole-session position against the prediction, at a known site
SEGMENT_TOL_ARCSEC = 2.5    # each part's offset against the whole session's, at most
STAR_PULL_ARCSEC = 1.0      # refused above this pull of the Gaia stars beside the path; below,
                            # the pull is added to the position's uncertainty
WHOLE_MIN_SNR = 8.0         # on the whole-session stack
PART_MIN_SNR = 5.0          # on its parts, whose positions must then agree with the whole's
SOLAR_PARALLAX_ARCSEC = 8.794
_QUERY_TIMEOUT_S = 120.0
_CONE_MARGIN = 1.1

Site = Tuple[float, float]


# ---------------------------------------------------------------------------
# The SkyBoT query, in the background
# ---------------------------------------------------------------------------

def start(args, lights: Sequence[Any]) -> None:
    """Ask for the field's known objects at the lights' mid-session time, in a daemon thread.
    Sets ``args._asteroid_query`` (None when it cannot be asked: offline, no times, field
    unknown)."""
    args._asteroid_query = None
    try:
        from src import net_query
        from src.field_check import julian_date, session_times_utc
        from src.prefetch import field_from_session
        if getattr(args, 'offline', False) or net_query.is_offline():
            return
        times = session_times_utc(lights)
        field = field_from_session(args, lights)
        if not times or field is None:
            return
        mid = min(times) + (max(times) - min(times)) / 2
        q: Dict[str, Any] = {'epoch': mid, 'objects': None, 'done': threading.Event()}

        def body():
            try:
                for _ in range(2):
                    # again after a failure, and after an empty answer too: one real field with
                    # ~100 known objects came back empty (2026-12-24) and full an hour later
                    got = net_query.skybot_cone_search(
                        field[0], field[1], field[2] * _CONE_MARGIN, julian_date(mid),
                        timeout=_QUERY_TIMEOUT_S)
                    if got is not None:
                        q['objects'] = got
                    if got:
                        break
            except Exception:
                _log.debug("known-asteroid query failed", exc_info=True)
            finally:
                q['done'].set()
        threading.Thread(target=body, name='skybot-prefetch', daemon=True).start()
        args._asteroid_query = q
    except Exception:
        _log.debug("known_asteroids.start failed", exc_info=True)


def result(args, timeout: float) -> Optional[Tuple[datetime, List[Dict[str, Any]]]]:
    """``(epoch, objects)`` of the background query, waiting at most ``timeout`` s; None when it
    was not made, failed or has not answered. A cancelled run stops the wait."""
    q = getattr(args, '_asteroid_query', None)
    if q is None:
        return None
    cancel = getattr(args, '_cancel_event', None)
    left = float(timeout)
    while not q['done'].wait(min(max(left, 0.0), 0.5)):
        left -= 0.5
        if left <= 0:
            return None
        if cancel is not None and cancel.is_set():
            from src.models import RunCancelled
            raise RunCancelled("Cancelled by user")
    return (q['epoch'], q['objects']) if q['objects'] is not None else None


# ---------------------------------------------------------------------------
# Where an object is
# ---------------------------------------------------------------------------

def observing_site(args) -> Optional[Site]:
    """(latitude, east longitude) in degrees from the session's info.json, or None."""
    si = getattr(args, '_session_info', None)
    if si is None or not si.has_gps:
        return None
    lat, lon = float(si.latitude), float(si.longitude)
    if (lat == 0.0 and lon == 0.0) or abs(lat) > 90 or abs(lon) > 360:
        return None                                   # an unset position, not the Gulf of Guinea
    return lat, lon


def position(obj: Dict[str, Any], epoch: datetime, when: datetime,
             site: Optional[Site]) -> Tuple[float, float]:
    """RA, Dec (deg) of a SkyBoT object at ``when``: its position at ``epoch`` moved at its
    rates (``dra_arcsec_h`` holds the cos Dec factor), seen from ``site`` when that and the
    object's distance are known."""
    hours = (when - epoch).total_seconds() / 3600.0
    dec = obj['dec'] + (obj.get('ddec_arcsec_h') or 0.0) * hours / 3600.0
    cosd = max(math.cos(math.radians(dec)), 1e-6)
    ra = obj['ra'] + (obj.get('dra_arcsec_h') or 0.0) * hours / 3600.0 / cosd
    dist = obj.get('dist_au')
    if site is not None and dist:
        from src.field_check import julian_date
        from src.observing_geometry import gmst_deg
        lst = math.radians(gmst_deg(julian_date(when)) + site[1])
        lat = math.radians(site[0])
        p = math.radians(SOLAR_PARALLAX_ARCSEC / 3600.0) / float(dist)    # Earth radii -> object
        r, d = math.radians(ra), math.radians(dec)
        v = np.array([math.cos(d) * math.cos(r) - p * math.cos(lat) * math.cos(lst),
                      math.cos(d) * math.sin(r) - p * math.cos(lat) * math.sin(lst),
                      math.sin(d) - p * math.sin(lat)])
        ra = math.degrees(math.atan2(v[1], v[0]))
        dec = math.degrees(math.asin(v[2] / float(np.linalg.norm(v))))
    return ra % 360.0, dec


def at_time(objs: Sequence[Dict[str, Any]], epoch: datetime, when: datetime,
            site: Optional[Site]) -> List[Dict[str, Any]]:
    """Copies of ``objs`` with ``ra``/``dec`` as seen from ``site`` at ``when``."""
    out = []
    for o in objs:
        ra, dec = position(o, epoch, when, site)
        out.append(dict(o, ra=ra, dec=dec))
    return out


# ---------------------------------------------------------------------------
# Phase 3: stacks along the predicted paths
# ---------------------------------------------------------------------------

def cut_tracks(args, frames: np.ndarray, final: Sequence[Any], header,
               wait_s: float = 45.0) -> Optional[Dict[str, Any]]:
    """Stack windows of the aligned ``frames`` along the path of every bright known object.

    ``header`` holds the WCS of the aligned frames' grid (the common crop). Returns
    ``{'epoch', 'site', 't0', 'span_min', 'n_frames', 'tracks': [{'object', 'track',
    'whole', 'thirds', 'halves'}]}``, or None without an answer from SkyBoT, a WCS or times."""
    from src import moving_objects as mo
    from src.photometry_core import _celestial_wcs
    from src.utils import parse_timestamp
    iso = mo.frame_time0_utc(final)
    t0 = parse_timestamp(iso) if iso else None
    wcs = _celestial_wcs(header) if header is not None else None
    if t0 is None or wcs is None:
        return None
    got = result(args, wait_s)
    if got is None:
        return None
    epoch, objs = got
    site = observing_site(args)
    times = np.asarray(mo.frame_times_min(final), dtype=float)
    exps = mo.frame_exptimes_s(final)
    known = [e for e in exps if e]
    half_exp_s = float(np.median(known)) / 2.0 if known else 0.0
    H, W = frames.shape[1:3]
    t_mid = float(times.min() + times.max()) / 2.0
    ends = np.array([times.min(), t_mid, times.max()])
    bright = sorted((o for o in objs if o.get('v_mag') is not None and o['v_mag'] <= MAX_V
                     and o.get('dra_arcsec_h') is not None and o.get('ddec_arcsec_h') is not None),
                    key=lambda o: o['v_mag'])
    tracks: List[Dict[str, Any]] = []
    for o in bright:
        if len(tracks) >= MAX_OBJECTS:
            break
        sky = [position(o, epoch, t0 + timedelta(minutes=float(t), seconds=half_exp_s), site)
               for t in ends]
        x, y = wcs.all_world2pix([s[0] for s in sky], [s[1] for s in sky], 0)
        x, y = np.asarray(x, float), np.asarray(y, float)
        if not (np.isfinite(x).all() and np.isfinite(y).all()
                and x.min() >= 0 and y.min() >= 0 and x.max() < W and y.max() < H):
            continue
        span = max(float(ends[2] - ends[0]), 1e-9)
        trk = {'x0': float(x[1]), 'y0': float(y[1]), 't_mid': t_mid,
               'vx': float(x[2] - x[0]) / span, 'vy': float(y[2] - y[0]) / span}
        whole = mo.segment_stacks(frames, times, trk, n_segments=1, exptime_s=exps)
        if not whole:
            continue
        tracks.append({'object': dict(o), 'track': trk, 'whole': whole,
                       'thirds': mo.segment_stacks(frames, times, trk, n_segments=3, exptime_s=exps),
                       'halves': mo.segment_stacks(frames, times, trk, n_segments=2, exptime_s=exps)})
    return {'epoch': epoch, 'site': site, 't0': t0, 'span_min': float(np.ptp(times)),
            'n_frames': int(len(times)), 'tracks': tracks}


# ---------------------------------------------------------------------------
# Field check: is it there, and where
# ---------------------------------------------------------------------------

def _star_pull(p0, p1, v_mag: float, gaia_xy: np.ndarray, gaia_g: np.ndarray,
               fwhm: float) -> float:
    """How far (px) the Gaia stars beside the path p0-p1 can pull the object's centroid, in the
    third of the session where they pull most.

    A star of flux ratio f at distance d adds about f d exp(-d^2 / 4 sigma^2) to a centroid
    weighted with the stars' own profile. "Any star within 1.5 FWHM" refused two asteroids
    that were then measured within 0.2-0.7" of their predictions (2026-12-24)."""
    if len(gaia_xy) == 0:
        return 0.0
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    sig = fwhm / 2.3548
    xy = np.asarray(gaia_xy, float)
    near = np.hypot(*(xy - (a + b) / 2.0).T) < float(np.hypot(*(b - a))) / 2.0 + 3.0 * fwhm
    f = 10.0 ** (-0.4 * (np.asarray(gaia_g, float)[near] - v_mag))
    if not len(f):
        return 0.0
    path = a + np.linspace(0.0, 1.0, 30)[:, None] * (b - a)
    d = xy[near][None, :, :] - path[:, None, :]
    pull = (f[None, :] * np.exp(-(d ** 2).sum(axis=2) / (4.0 * sig * sig)))[..., None] * d
    thirds = pull.sum(axis=1).reshape(3, 10, 2).mean(axis=1)
    return float(np.hypot(*thirds.T).max())


def _offset_arcsec(ob: Dict[str, Any], obj, epoch, site) -> np.ndarray:
    ra, dec = position(obj, epoch, ob['time'], site)
    dra = (ob['ra'] - ra + 180.0) % 360.0 - 180.0
    return np.array([dra * math.cos(math.radians(dec)), ob['dec'] - dec]) * 3600.0


def measure(cut: Dict[str, Any], observe, core: Tuple[int, int], fwhm: float,
            scale_arcsec: float, gaia_xy: np.ndarray, gaia_g: np.ndarray) -> List[Dict[str, Any]]:
    """Decide for every cut track whether the object is there, and where.

    ``observe(segments, min_snr)`` gives MPC observations of segment
    stacks (``field_check.segment_observations``). Each result: ``object``, ``track``, ``why`` ('' when
    seen) and ``observations`` (two or three, empty when not seen)."""
    out = []
    for c in cut['tracks']:
        o, t = c['object'], c['track']
        rec = {'object': o, 'track': t, 'observations': [], 'why': ''}
        out.append(rec)
        half = cut['span_min'] / 2.0
        mid = np.array([t['x0'] + core[1], t['y0'] + core[0]])
        step = np.array([t['vx'], t['vy']]) * half
        motion = 2.0 * float(np.hypot(*step))
        if motion < MIN_MOTION_FWHM * fwhm:
            rec['why'] = 'moved too little to tell it from a star'
            continue
        pull = _star_pull(mid - step, mid + step, o['v_mag'], gaia_xy, gaia_g, fwhm) * scale_arcsec
        rec['star_pull_arcsec'] = pull
        if pull > STAR_PULL_ARCSEC:
            rec['why'] = 'a star lies too close to its path'
            continue
        whole = observe(c['whole'], WHOLE_MIN_SNR)
        if not whole:
            rec['why'] = 'too faint, or blended with something'
            continue
        tol = POSITION_TOL_ARCSEC + float(o.get('err_arcsec') or 0.0)
        if cut['site'] is None:
            tol += SOLAR_PARALLAX_ARCSEC / max(float(o.get('dist_au') or 1.0), 0.05)
        base = _offset_arcsec(whole[0], o, cut['epoch'], cut['site'])
        if float(np.hypot(*base)) > tol:
            rec['why'] = 'the source there is not at its predicted position'
            continue
        rec['why'] = 'not clear enough on parts of the session'
        for parts, share in ((c['thirds'], 1.0 / 3.0), (c['halves'], 1.0 / 4.0)):
            # a source that stands still sits motion x share off in the outermost parts: a part
            # counts only when it fits the moving object better than that
            near = min(SEGMENT_TOL_ARCSEC, motion * scale_arcsec * share / 2.0)
            obs = [ob for ob in observe(parts, PART_MIN_SNR)
                   if float(np.hypot(*(_offset_arcsec(ob, o, cut['epoch'], cut['site']) - base)))
                   <= near]
            if len(obs) >= 2:
                rec['observations'] = [dict(ob, rms_arcsec=math.hypot(ob['rms_arcsec'], pull))
                                       for ob in obs]
                rec['why'] = ''
                break
    return out


def explained_by(src: Dict[str, Any], sso: Sequence[Dict[str, Any]], span_h: float,
                 scale_arcsec: float, fwhm: float, max_dmag: float = 1.5
                 ) -> Optional[Dict[str, Any]]:
    """The known object that is the new-source candidate ``src``, or None: its path over the
    session passes within a star width (at least 5") of the candidate, and it is about as
    bright as it (a faint asteroid must not hide a bright new star)."""
    reach = max(5.0, fwhm * scale_arcsec)
    best = None
    for o in sso:
        v = o.get('v_mag')
        if v is None:
            continue
        mag = src.get('mag')
        if (abs(v - mag) > max_dmag) if mag is not None and np.isfinite(mag) else v > MAX_V:
            continue
        d = np.array([((src['ra'] - o['ra'] + 180.0) % 360.0 - 180.0)
                      * math.cos(math.radians(o['dec'])), src['dec'] - o['dec']]) * 3600.0
        rate = np.array([o.get('dra_arcsec_h') or 0.0, o.get('ddec_arcsec_h') or 0.0])
        rr = float(rate @ rate)
        along = float(np.clip((d @ rate) / rr, -span_h / 2.0, span_h / 2.0)) if rr > 0 else 0.0
        dist = float(np.hypot(*(d - along * rate)))
        if dist <= reach and (best is None or dist < best[0]):
            best = (dist, o)
    return best[1] if best else None
