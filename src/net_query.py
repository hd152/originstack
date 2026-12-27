"""Direct-HTTP replacements for every astroquery service this codebase used:
Gaia DR3 (TAP), VizieR (TAP), SIMBAD (TAP), astrometry.net (upload/solve
REST API), and JPL Horizons (REST ephemeris API). stdlib-only (urllib +
json), no astroquery dependency.

Every query function here returns None (or an empty/failure sentinel) on
any network, HTTP, or parse error -- the same best-effort, non-fatal
contract the astroquery-backed code already had throughout this codebase:
these are all optional enrichment features (plate-solve object ID,
photometric calibration catalogues, target-name inference, comet
ephemeris) that already degraded gracefully to a non-networked fallback
path when astroquery/network was unavailable. That contract is unchanged.

Gaia, VizieR, and SIMBAD are all standard IVOA TAP (Table Access Protocol)
services, so they share one query path (``tap_query``) that POSTs an ADQL
query to the service's ``/sync`` endpoint and parses the standard
TAP-JSON response (``{"metadata": [...], "data": [[...], ...]}``) into an
``astro_math.Catalog`` -- the same column-access interface
(``table["colname"]``, ``len(table)``, boolean-mask indexing) astroquery's
results already had, so call sites needed no changes beyond the query
call itself.

Every endpoint/schema here (Gaia TAP, VizieR TAP, SIMBAD TAP, JPL Horizons,
astrometry.net login) was validated against the real, live services
(2026-07-30) -- not just documentation. tests/test_net_query.py covers
response-parsing logic against mocked payloads for fast, offline CI; the
live check is a one-off, not part of the automated suite (no network
access assumed at test time).
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.astro_math import Catalog

_log = logging.getLogger("originstack")

_USER_AGENT = "originstack-net_query/1.0"
_DEFAULT_TIMEOUT = 30.0


def _ssl_context() -> ssl.SSLContext:
    """Default SSL context, with certifi's CA bundle layered on top when
    available. Some Python installs (seen firsthand on Windows: the default
    OpenSSL cafile points at a path that doesn't exist) ship with no usable
    default trust store, which would otherwise make every query in this
    module fail with CERTIFICATE_VERIFY_FAILED -- indistinguishable from a
    genuine network-down condition. certifi is not a hard dependency (it's
    a very common transitive one); this only uses it if already installed,
    same as every other optional-dependency pattern in this codebase."""
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        _log.debug("_ssl_context: ignored error", exc_info=True)
    return ctx


# ---------------------------------------------------------------------------
# Low-level HTTP
# ---------------------------------------------------------------------------

class OfflineError(RuntimeError):
    """Network use was attempted while ``--offline`` is on."""


_OFFLINE = False


def set_offline(flag: bool) -> None:
    """Switch every request in this module off (``--offline``). All HTTP in the
    project goes through the three ``_http_*`` helpers below, so guarding those
    covers SIMBAD, Gaia, VizieR, astrometry.net and Horizons alike."""
    global _OFFLINE
    _OFFLINE = bool(flag)


def is_offline() -> bool:
    return _OFFLINE


def _require_online(url: str) -> None:
    if _OFFLINE:
        raise OfflineError(f"network disabled by --offline (would have contacted {url.split('/')[2]})")
    _require_reachable(url)


# Seconds to wait for a server's TCP handshake before calling it unreachable. The
# request's own timeout (30 s) covers a slow answer; a server that never answers
# the handshake instead held each request for the OS connect timeout -- 21 s on
# Windows -- and SIMBAD down cost every run that much per lookup.
_CONNECT_TIMEOUT = 5.0
# A server that did not answer is not tried again for this long (the desktop app is
# one long-lived process: a blip must not switch a server off for the session).
_UNREACHABLE_TTL = 300.0
# host -> (True, when) once it answered, (the error it gave, when) if it did not
_HOST_STATE: Dict[str, Tuple[Any, float]] = {}


def _require_reachable(url: str) -> None:
    """Raise ``URLError`` at once for a server that did not answer a TCP handshake
    within ``_CONNECT_TIMEOUT``, remembered for ``_UNREACHABLE_TTL`` so the run's
    later requests to it fail immediately too. A server that answered is not
    checked again. Behind a proxy the server is not contacted directly, so
    nothing is checked."""
    import socket

    parts = urllib.parse.urlsplit(url)
    host = parts.hostname
    if not host or urllib.request.getproxies().get(parts.scheme):
        return
    state, when = _HOST_STATE.get(host, (None, 0.0))
    if state is True:
        return
    if state is None or time.monotonic() - when > _UNREACHABLE_TTL:
        port = parts.port or (443 if parts.scheme == 'https' else 80)
        try:
            socket.create_connection((host, port), timeout=_CONNECT_TIMEOUT).close()
            state = True
        except OSError as exc:
            state = exc
        _HOST_STATE[host] = (state, time.monotonic())
    if state is not True:
        raise urllib.error.URLError(f"{host} unreachable ({state})")


def _http_get(url: str, timeout: float = _DEFAULT_TIMEOUT) -> bytes:
    _require_online(url)
    # Every caller in this module passes a hardcoded https:// constant (or
    # one with only a server-assigned numeric id interpolated into the
    # path, e.g. a job id this module itself received from the service's
    # own JSON response) -- never a user-supplied URL/scheme, so the
    # file:/custom-scheme risk bandit's blanket urlopen audit warns about
    # doesn't apply here.
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:  # nosec B310
        return resp.read()


_WDS_SUMMARY = "https://crf.usno.navy.mil/data_products/WDS/wdsweb_summ2.txt"


def fetch_wds_summary(timeout: float = 120.0) -> str:
    """The Washington Double Star Catalog's summary file (about 20 MB of text) from the US Naval
    Observatory: a plain GET, nothing about the user's field is sent. Raises on failure."""
    return _http_get(_WDS_SUMMARY, timeout=timeout).decode('latin-1')


def fetch_sky_map(url: str, dest: str, size: int, timeout: float = 120.0) -> None:
    """Download a reference map (``halpha_reference``: the all-sky H-alpha or dust map from NASA
    LAMBDA, or a tile of the narrowband survey from CDS; a plain GET with no parameters) to ``dest``.
    Written under a temporary name and renamed, so neither an interrupted download nor a second run
    fetching the same file leaves a short one; a wrong size is an error."""
    from src.utils import atomic_path
    data = _http_get(url, timeout=timeout)
    if len(data) != size:
        raise ValueError(f"map download is {len(data)} bytes, expected {size}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with atomic_path(dest) as tmp, open(tmp, 'wb') as fh:
        fh.write(data)


def _http_post_form(url: str, fields: Dict[str, str],
                    timeout: float = _DEFAULT_TIMEOUT) -> bytes:
    _require_online(url)
    body = urllib.parse.urlencode(fields).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:  # nosec B310
        return resp.read()


def _http_post_multipart(url: str, fields: Dict[str, str], file_field: str,
                         file_name: str, file_bytes: bytes,
                         timeout: float = _DEFAULT_TIMEOUT) -> bytes:
    _require_online(url)
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(
            (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
             f'\r\n\r\n{value}\r\n').encode("utf-8")
        )
    parts.append(
        (f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
         f'filename="{file_name}"\r\nContent-Type: application/octet-stream'
         f'\r\n\r\n').encode("utf-8")
        + file_bytes + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    req = urllib.request.Request(url, data=body, headers={
        "User-Agent": _USER_AGENT,
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    })
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:  # nosec B310
        return resp.read()


# ---------------------------------------------------------------------------
# TAP (IVOA Table Access Protocol) -- shared by Gaia, VizieR, SIMBAD
# ---------------------------------------------------------------------------

def tap_query(sync_url: str, adql: str, timeout: float = 60.0):
    """Run a synchronous ADQL query against a TAP ``/sync`` endpoint.

    Returns an ``astro_math.Catalog`` or ``None`` on any failure.
    """
    try:
        raw = _http_post_form(sync_url, {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "json",
            "QUERY": adql,
        }, timeout=timeout)
        payload = json.loads(raw.decode("utf-8"))
        colnames = [c["name"] for c in payload["metadata"]]
        rows = payload["data"]
        columns: Dict[str, list] = {name: [] for name in colnames}
        for row in rows:
            for name, val in zip(colnames, row):
                columns[name].append(val)
        arrays: Dict[str, np.ndarray] = {}
        for name in colnames:
            vals = columns[name]
            try:
                cleaned = [np.nan if v is None else v for v in vals]
                arrays[name] = np.array(cleaned, dtype=float)
            except (TypeError, ValueError):
                arrays[name] = np.array(
                    ["" if v is None else v for v in vals], dtype=object)
        return Catalog(arrays)
    except Exception as exc:
        # a 429 from ESA's archive ("maximum number of jobs allowed per user in the queue")
        # and an unreachable TAPVizieR looked the same as an empty answer without this
        _log.debug("TAP query to %s failed: %s", sync_url.split('/')[2], exc)
        return None


_GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
_VIZIER_TAP = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
_SIMBAD_TAP = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"


def gaia_tap_query(adql: str, timeout: float = 60.0):
    """Any ADQL query to Gaia's TAP service (e.g. the DR4 tables, ``src/gaia_dr4.py``); a
    Catalog or None. Not cached here."""
    return tap_query(_GAIA_TAP, adql, timeout=timeout)


def gaia_cone_search(ra_deg: float, dec_deg: float, radius_deg: float,
                     columns: List[str], max_rows: int = 500,
                     require_not_null: Optional[List[str]] = None,
                     order_by: Optional[str] = "phot_g_mean_mag",
                     min_mag: Optional[float] = None):
    """Gaia DR3 cone search, brightest first. Returns a Catalog or None.

    ``order_by`` matters: ``TOP n`` without an ``ORDER BY`` lets the server return any
    n rows of a cone that holds more, a different subset on each call -- the same stack
    matched 72 to 78 Gaia stars on four runs of identical code. Brightest-first is also
    what every caller wants (the detected stars are the bright ones). ``None`` keeps
    the server's order. ``min_mag``: only stars fainter than this G magnitude.

    Brightest-first results are cached locally and reused when provably identical
    (``src/gaia_cache.py``)."""
    if order_by and not order_by.replace("_", "").isalnum():
        raise ValueError(f"bad order_by column: {order_by!r}")
    from src import gaia_cache
    if order_by != gaia_cache.ORDER_COLUMN or not gaia_cache.enabled():
        return tap_query(_GAIA_TAP, _gaia_adql(ra_deg, dec_deg, radius_deg, columns, max_rows,
                                               require_not_null, order_by, min_mag))
    hit = gaia_cache.lookup(ra_deg, dec_deg, radius_deg, columns, max_rows,
                            require_not_null, min_mag)
    if hit is not None:
        return hit
    fetch_cols = list(columns) + [c for c in gaia_cache.KEY_COLUMNS if c not in columns]
    # Fetch a slightly larger cone and more rows than asked, so that the next
    # night of the same target (pointed a few arcmin off) is still inside this
    # entry; the answer is then read from it exactly like any later hit.
    pr, pn = gaia_cache.padded(radius_deg, max_rows)
    table = tap_query(_GAIA_TAP, _gaia_adql(ra_deg, dec_deg, pr, fetch_cols, pn,
                                           require_not_null, order_by, min_mag))
    if table is not None:
        gaia_cache.store(table, ra_deg, dec_deg, pr, pn, require_not_null, min_mag)
        hit = gaia_cache.lookup(ra_deg, dec_deg, radius_deg, columns, max_rows,
                                require_not_null, min_mag, entry_table=table, entry_rows=pn,
                                entry_radius=pr, entry_centre=(ra_deg, dec_deg))
        if hit is not None:
            return hit
    # the padded fetch did not settle it (or failed): ask for exactly the request
    table = tap_query(_GAIA_TAP, _gaia_adql(ra_deg, dec_deg, radius_deg, fetch_cols, max_rows,
                                           require_not_null, order_by, min_mag))
    if table is None:
        return _gaia_from_mirror(ra_deg, dec_deg, radius_deg, columns, max_rows, require_not_null, min_mag)
    gaia_cache.store(table, ra_deg, dec_deg, radius_deg, max_rows, require_not_null, min_mag)
    return Catalog({c: table[c] for c in columns})


def _gaia_adql(ra_deg, dec_deg, radius_deg, columns, max_rows, require_not_null,
               order_by, min_mag) -> str:
    cols = ", ".join(columns)
    where_extra = ""
    if require_not_null:
        conds = " AND ".join(f"{c} IS NOT NULL" for c in require_not_null)
        where_extra = f" AND {conds}"
    if min_mag is not None:
        where_extra += f" AND phot_g_mean_mag > {float(min_mag)}"
    # ADQL sent to Gaia's TAP HTTP service, not a local SQL database (bandit's
    # generic SELECT/FROM heuristic doesn't distinguish the two). The only
    # interpolated values here are float()-cast coordinates/radius (can
    # never carry a string payload) and `cols`/`catalog`, which come from
    # this codebase's own call sites, not external input.
    adql = (
        f"SELECT TOP {int(max_rows)} {cols} FROM gaiadr3.gaia_source "  # nosec B608
        f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),"
        f"CIRCLE('ICRS',{float(ra_deg)},{float(dec_deg)},{float(radius_deg)})){where_extra}"
    )
    if order_by:
        adql += f" ORDER BY {order_by} ASC"
    return adql


def vizier_cone_search(ra_deg: float, dec_deg: float, radius_deg: float,
                       catalog: str, columns: List[str], max_rows: int = 500,
                       order_by: Optional[str] = None):
    """VizieR catalogue cone search (e.g. catalog='II/246/out' for 2MASS PSC).
    Returns a Catalog or None. Pass ``order_by`` (a magnitude column) whenever
    ``max_rows`` can truncate the cone -- see ``gaia_cone_search``."""
    cols = ", ".join(columns)
    # See gaia_cone_search: ADQL over HTTP, not local SQL; coordinates are
    # float()-cast, catalog/cols come from this codebase's own call sites.
    adql = (
        f'SELECT TOP {int(max_rows)} {cols} FROM "{catalog}" '  # nosec B608
        f"WHERE 1=CONTAINS(POINT('ICRS',RAJ2000,DEJ2000),"
        f"CIRCLE('ICRS',{float(ra_deg)},{float(dec_deg)},{float(radius_deg)}))"
    )
    if order_by:
        if not order_by.replace("_", "").isalnum():
            raise ValueError(f"bad order_by column: {order_by!r}")
        adql += f' ORDER BY "{order_by}" ASC'
    return tap_query(_VIZIER_TAP, adql)


_VIZIER_MIRROR = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
_MIRROR_WAITS = (0.0, 2.0, 4.0)      # seconds before each try: its database comes and goes


def parse_asu_tsv(text: str) -> Catalog:
    """A VizieR ``asu-tsv`` answer (one table): numbers where a column holds only numbers and
    blanks (a blank is NaN), text otherwise. The first column stays text when it is an identifier
    too long for a float."""
    rows = [ln.split('\t') for ln in text.splitlines() if ln.strip() and not ln.startswith('#')]
    if len(rows) < 3:
        return Catalog({})
    names, body = [c.strip() for c in rows[0]], [r for r in rows[3:] if len(r) == len(rows[0])]
    out: Dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        vals = [r[i].strip() for r in body]
        try:
            out[name] = np.array([float(v) if v else np.nan for v in vals], dtype=float)
        except ValueError:
            out[name] = np.array(vals, dtype=object)
    return Catalog(out)


def vizier_mirror_cone(ra_deg: float, dec_deg: float, radius_deg: float, catalog: str, columns: List[str],
                       max_rows: int = 500, sort: Optional[str] = None, timeout: float = 45.0,
                       limits: Optional[Dict[str, str]] = None):
    """A cone search on VizieR's Harvard mirror, which answers when the two servers in Europe
    (Gaia's own and ``vizier_cone_search``'s) do not. A Catalog (possibly empty) or None.

    When the mirror's own database is down it still answers with status 200 and no rows
    (2026-12-25), which must not read as "nothing there". A real answer, also an empty one,
    names the catalogue it searched (``#RESOURCE=yCat_...``)."""
    fields = {'-source': catalog, '-c': f"{float(ra_deg):.6f}{float(dec_deg):+.6f}",
              '-c.rd': f"{float(radius_deg):.6f}", '-out': ','.join(columns), '-out.max': str(int(max_rows))}
    if sort:
        fields['-sort'] = sort
    fields.update(limits or {})
    for wait in _MIRROR_WAITS:
        time.sleep(wait)
        try:
            text = _http_get(f"{_VIZIER_MIRROR}?{urllib.parse.urlencode(fields)}", timeout=timeout).decode('utf-8', 'replace')
            if re.search(r'^#RESOURCE=\S', text, re.MULTILINE):
                return parse_asu_tsv(text)
            _log.debug("VizieR mirror: its database is down")
        except Exception as exc:
            _log.debug("VizieR mirror query failed: %s", exc)
            return None
    return None


_MIRROR_GAIA = {'Source': 'source_id', 'RA_ICRS': 'ra', 'DE_ICRS': 'dec', 'Gmag': 'phot_g_mean_mag',
                'BPmag': 'phot_bp_mean_mag', 'RPmag': 'phot_rp_mean_mag', 'pmRA': 'pmra', 'pmDE': 'pmdec'}


def _gaia_from_mirror(ra_deg: float, dec_deg: float, radius_deg: float, columns: List[str], max_rows: int,
                      require_not_null: Optional[List[str]], min_mag: Optional[float]):
    """``gaia_cone_search``'s answer from the mirror, for when Gaia's archive gives none (it was down
    for hours on 2026-12-25). None for columns the mirror query does not know. Never cached: the cache
    promises the archive's own answer."""
    ask = {k: v for k, v in _MIRROR_GAIA.items()
           if v in columns or v == 'phot_g_mean_mag' or v in (require_not_null or ())}
    if not set(columns) | set(require_not_null or ()) <= set(ask.values()):
        return None
    limits = {'Gmag': f'>{float(min_mag)}'} if min_mag is not None else None
    t = vizier_mirror_cone(ra_deg, dec_deg, radius_deg, 'I/355/gaiadr3', list(ask), max_rows, sort='Gmag',
                           limits=limits, timeout=75.0)            # 34 s for 7000 stars on a bad day
    if t is None or len(t) == 0 or any(n not in t for n in ask):
        return None
    _log.info("Gaia's archive did not answer; the field's stars came from VizieR's mirror")
    t = Catalog({new: t[old] for old, new in ask.items()})
    keep = np.isfinite(t['phot_g_mean_mag'])
    for c in require_not_null or ():
        keep &= np.isfinite(t[c])
    return Catalog({c: t[c][keep] for c in columns})


def gaia_mirror_cone(ra_deg: float, dec_deg: float, radius_deg: float, max_rows: int):
    """``gaia_cone_search`` for the stars with G, BP and RP, from the mirror: brightest first,
    under Gaia's own column names. None when it could not be asked."""
    names = {k: v for k, v in _MIRROR_GAIA.items() if v not in ('pmra', 'pmdec')}
    t = vizier_mirror_cone(ra_deg, dec_deg, radius_deg, 'I/355/gaiadr3', list(names), max_rows, sort='Gmag')
    if t is None or any(n not in t for n in names):
        return None
    t = Catalog({new: t[old] for old, new in names.items()})
    return t[np.isfinite(t['phot_g_mean_mag']) & np.isfinite(t['phot_bp_mean_mag']) & np.isfinite(t['phot_rp_mean_mag'])]


def simbad_cone_search(ra_deg: float, dec_deg: float, radius_deg: float = 0.5):
    """SIMBAD cone search for the nearest catalogued object. Returns a
    Catalog with (main_id, otype) columns, or None."""
    # See gaia_cone_search: ADQL over HTTP, not local SQL; coordinates are
    # float()-cast.
    adql = (
        "SELECT main_id, otype FROM basic "  # nosec B608
        f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),"
        f"CIRCLE('ICRS',{float(ra_deg)},{float(dec_deg)},{float(radius_deg)}))"
    )
    return tap_query(_SIMBAD_TAP, adql)


_SKYBOT_CONE = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
_HIPS2FITS = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"


def _sexagesimal(text: str, hours: bool) -> float:
    parts = text.strip().split()
    if len(parts) == 1:
        v = float(parts[0])
        return v * 15.0 if hours else v
    sign = -1.0 if parts[0].startswith('-') else 1.0
    d, m, s = (abs(float(parts[0])), float(parts[1]), float(parts[2]) if len(parts) > 2 else 0.0)
    v = sign * (d + m / 60.0 + s / 3600.0)
    return v * 15.0 if hours else v


def parse_skybot_text(text: str) -> List[Dict[str, Any]]:
    """Rows of a SkyBoT ``-mime=text`` cone search: name, number, class, ra/dec (deg), V
    magnitude, position error (arcsec), motion (arcsec/h) and distance (au) when ``-output=all``/``basic``.

    The answer is a ``#``-commented header naming the ``|``-separated columns (``# Num | Name |
    RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec) | dRA(arcsec/h) | ...``, checked
    against the live service 2026-12-01) and one object per line; ``# Flag: 0`` means none."""
    cols: Optional[List[str]] = None
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        if line.startswith('#'):
            body = line[1:].strip()
            if '|' in body and 'Name' in body:
                cols = [c.strip() for c in body.split('|')]
            continue
        if not line.strip() or cols is None:
            continue
        vals = [v.strip() for v in line.split('|')]
        rec = dict(zip(cols, vals))
        try:
            ra = _sexagesimal(rec['RA(h)'], hours=True)
            dec = _sexagesimal(rec['DE(deg)'], hours=False)
        except (KeyError, ValueError, IndexError):
            continue

        def num(key):
            try:
                return float(rec[key])
            except (KeyError, ValueError):
                return None
        number = rec.get('Num', '-')
        rows.append({
            'number': None if number in ('', '-') else number,
            'name': rec.get('Name', ''),
            'class': rec.get('Class', ''),
            'ra': ra, 'dec': dec,
            'v_mag': num('Mv'),
            'err_arcsec': num('Err(arcsec)'),
            'dra_arcsec_h': num('dRA(arcsec/h)'),
            'ddec_arcsec_h': num('dDEC(arcsec/h)'),
            'dist_au': num('Dg(ua)'),
        })
    return rows


def skybot_cone_search(ra_deg: float, dec_deg: float, radius_deg: float, epoch_jd: float,
                       timeout: float = 60.0) -> Optional[List[Dict[str, Any]]]:
    """Known solar-system objects inside a cone at an epoch (IMCCE SkyBoT), geocentric
    positions. Returns a list (empty: none there) or None on failure, which includes an answer
    that holds no objects and does not say so (``# Flag: 0``): the service reports its own
    errors with HTTP 200."""
    q = urllib.parse.urlencode({
        '-ep': f"{float(epoch_jd):.6f}", '-ra': f"{float(ra_deg):.6f}",
        '-dec': f"{float(dec_deg):.6f}", '-rd': f"{float(radius_deg):.5f}",
        '-mime': 'text', '-output': 'all', '-loc': '500', '-filter': '0',
        '-objFilter': '111', '-from': 'originstack'})
    try:
        text = _http_get(f"{_SKYBOT_CONE}?{q}", timeout=timeout).decode('utf-8', 'replace')
        rows = parse_skybot_text(text)
        if not rows and not re.search(r'^#\s*Flag:\s*0\b', text, re.MULTILINE):
            _log.debug("SkyBoT gave no usable answer: %s", text[:200])
            return None
        return rows
    except Exception as exc:
        _log.debug("SkyBoT query failed: %s", exc)
        return None


def hips2fits_cutout(hips: str, ra_deg: float, dec_deg: float, fov_deg: float, size_px: int,
                     fmt: str = 'jpg', timeout: float = 30.0) -> Optional[bytes]:
    """A ``size_px`` square survey cutout (CDS hips2fits, TAN projection, north up) as JPEG
    or FITS bytes, or None. ``hips`` is a HiPS id such as ``CDS/P/PanSTARRS/DR1/g``."""
    if fmt not in ('jpg', 'png', 'fits'):
        raise ValueError(f"bad hips2fits format {fmt!r}")
    q = urllib.parse.urlencode({
        'hips': hips, 'width': int(size_px), 'height': int(size_px),
        'fov': f"{float(fov_deg):.6f}", 'projection': 'TAN',
        'ra': f"{float(ra_deg):.6f}", 'dec': f"{float(dec_deg):.6f}", 'format': fmt})
    try:
        return _http_get(f"{_HIPS2FITS}?{q}", timeout=timeout)
    except Exception as exc:
        _log.debug("hips2fits cutout failed: %s", exc)
        return None


def hips2fits_wcs(hips: str, wcs_json: str, timeout: float = 120.0) -> Optional[bytes]:
    """A survey image (FITS bytes) resampled by CDS hips2fits onto the grid ``wcs_json``
    describes (a FITS WCS header as JSON, with NAXIS1/NAXIS2), or None. Used for the whole
    stack at once, so it is slower than a cutout: ~30 s for 1500 x 1000 px."""
    q = urllib.parse.urlencode({'hips': hips, 'wcs': wcs_json, 'format': 'fits'})
    try:
        return _http_get(f"{_HIPS2FITS}?{q}", timeout=timeout)
    except Exception as exc:
        _log.debug("hips2fits image failed: %s", exc)
        return None


def simbad_name_lookup(name: str):
    """Resolve a SIMBAD identifier/alias to its (main_id, otype). Returns a
    Catalog with (main_id, otype) columns, or None."""
    # See gaia_cone_search: ADQL over HTTP, not local SQL. `name` is the
    # one free-text value in this module and IS externally-influenced (a
    # target/object name), so it gets real ADQL string-literal escaping
    # (doubling embedded single quotes -- the standard SQL/ADQL escape)
    # rather than just a float() cast.
    escaped = name.replace("'", "''")
    adql = (
        "SELECT basic.main_id, basic.otype FROM ident "  # nosec B608
        "JOIN basic ON ident.oidref = basic.oid "
        f"WHERE ident.id = '{escaped}'"
    )
    return tap_query(_SIMBAD_TAP, adql)


# CDS Sesame, SIMBAD's name resolver: one GET for the main identifier, the object type
# and the position. It answers loose spellings ('IC4756') that an exact ``ident.id``
# match misses, and it kept answering on 2026-12-13 while SIMBAD's TAP service and site
# returned 404.
_SESAME = "https://cdsweb.u-strasbg.fr/cgi-bin/nph-sesame/-oI/S?"


def parse_sesame(text: str) -> Optional[Dict[str, Any]]:
    """``{'main_id', 'otype', 'ra', 'dec'}`` (degrees) from a Sesame ``-oI`` reply, or None
    when it found nothing or had no position."""
    out: Dict[str, Any] = {}
    for line in text.splitlines():
        if line.startswith('%C.0 ') and 'otype' not in out:
            out['otype'] = line[5:].strip()
        elif line.startswith('%I.0 ') and 'main_id' not in out:
            out['main_id'] = ' '.join(line[5:].split())
        elif line.startswith('%J ') and 'ra' not in out:
            try:
                ra, dec = (float(v) for v in line[3:].split()[:2])
            except ValueError:
                continue
            out['ra'], out['dec'] = ra % 360.0, dec
    if 'ra' not in out:
        return None
    out.setdefault('otype', '')
    out.setdefault('main_id', '')
    return out


def sesame_lookup(name: str, timeout: float = 20.0) -> Optional[Dict[str, Any]]:
    """Resolve an object name through CDS Sesame (SIMBAD only): ``{'main_id', 'otype',
    'ra', 'dec'}`` or None (not found, offline, unreachable)."""
    name = str(name or '').strip()
    if not name:
        return None
    try:
        raw = _http_get(_SESAME + urllib.parse.quote(name), timeout=timeout)
        return parse_sesame(raw.decode('utf-8', 'replace'))
    except Exception as exc:
        _log.debug("Sesame lookup of %r failed: %s", name, exc)
        return None


# ---------------------------------------------------------------------------
# AAVSO Variable Star Plotter (comparison-star sequences)
# ---------------------------------------------------------------------------

_AAVSO_VSP = "https://apps.aavso.org/vsp/api/chart/"


def aavso_vsp_chart(star: Optional[str] = None, ra_deg: Optional[float] = None,
                    dec_deg: Optional[float] = None, fov_arcmin: float = 60.0,
                    maglimit: float = 16.0, timeout: float = 60.0,
                    attempts: int = 2) -> Optional[Dict[str, Any]]:
    """An AAVSO VSP chart as JSON: ``chartid``, the star's ``auid``/``ra``/``dec`` (sexagesimal)
    when asked by name, and ``photometry`` -- the comparison stars, each with ``auid``,
    ``label``, ``ra``, ``dec`` and ``bands`` [{band, mag, error}]. By star name, or by
    position (degrees). None on any failure. The service answered intermittently in the
    live check (2026-10-22: two empty replies before a 200), so it is tried ``attempts``
    times."""
    params: Dict[str, str] = {"fov": f"{float(fov_arcmin):g}", "maglimit": f"{float(maglimit):g}",
                              "format": "json"}
    if star:
        params["star"] = str(star)
    elif ra_deg is not None and dec_deg is not None:
        params["ra"] = f"{float(ra_deg):.6f}"
        params["dec"] = f"{float(dec_deg):.6f}"
    else:
        return None
    url = _AAVSO_VSP + "?" + urllib.parse.urlencode(params)
    for i in range(max(1, attempts)):
        try:
            data = json.loads(_http_get(url, timeout=timeout).decode("utf-8"))
            if isinstance(data, dict) and isinstance(data.get("photometry"), list):
                return data
            return None
        except OfflineError:
            raise
        except Exception:
            if i + 1 < attempts:
                time.sleep(2.0)
    return None


# ---------------------------------------------------------------------------
# astrometry.net (nova.astrometry.net) upload/solve REST API
# ---------------------------------------------------------------------------

_ASTROMETRY_API = "https://nova.astrometry.net/api/"


def astrometry_net_login(api_key: str, timeout: float = 30.0) -> Optional[str]:
    """Return a session key, or None on failure."""
    try:
        raw = _http_post_form(
            _ASTROMETRY_API + "login",
            {"request-json": json.dumps({"apikey": api_key})},
            timeout=timeout)
        r = json.loads(raw.decode("utf-8"))
        if r.get("status") == "success":
            return r["session"]
    except Exception:
        _log.debug("astrometry_net_login: ignored error", exc_info=True)
    return None


def astrometry_net_upload(session: str, fits_path: str,
                          timeout: float = 120.0, **solve_params) -> Optional[str]:
    """Upload a FITS file for solving. Returns a submission id, or None."""
    payload: Dict[str, Any] = {
        "session": session,
        "publicly_visible": "n",
        "allow_modifications": "n",
        "allow_commercial_use": "n",
    }
    payload.update({k: v for k, v in solve_params.items() if v is not None})
    try:
        with open(fits_path, "rb") as f:
            file_bytes = f.read()
        raw = _http_post_multipart(
            _ASTROMETRY_API + "upload", {"request-json": json.dumps(payload)},
            "file", "image.fits", file_bytes, timeout=timeout)
        r = json.loads(raw.decode("utf-8"))
        if r.get("status") == "success":
            return str(r["subid"])
    except Exception:
        _log.debug("astrometry_net_upload: ignored error", exc_info=True)
    return None


def astrometry_net_poll_submission(subid: str, deadline: float,
                                   poll_interval: float = 5.0) -> Optional[str]:
    """Poll a submission until it has a job id. Returns the job id, or
    None on timeout/failure."""
    while time.time() < deadline:
        try:
            raw = _http_get(_ASTROMETRY_API + f"submissions/{subid}", timeout=30)
            r = json.loads(raw.decode("utf-8"))
            jobs = r.get("jobs") or []
            if jobs and jobs[0] is not None:
                return str(jobs[0])
        except Exception:
            _log.debug("astrometry_net_poll_submission: ignored error", exc_info=True)
        time.sleep(poll_interval)
    return None


def astrometry_net_poll_job(job_id: str, deadline: float,
                            poll_interval: float = 5.0) -> Optional[bool]:
    """Poll a job until it succeeds or fails. Returns True/False, or None
    on timeout."""
    while time.time() < deadline:
        try:
            raw = _http_get(_ASTROMETRY_API + f"jobs/{job_id}", timeout=30)
            r = json.loads(raw.decode("utf-8"))
            status = r.get("status")
            if status == "success":
                return True
            if status == "failure":
                return False
        except Exception:
            _log.debug("astrometry_net_poll_job: ignored error", exc_info=True)
        time.sleep(poll_interval)
    return None


def astrometry_net_fetch_wcs(job_id: str, timeout: float = 30.0):
    """Fetch the solved WCS as a Header, or None."""
    from src import fits_file as fits
    try:
        raw = _http_get(f"https://nova.astrometry.net/wcs_file/{job_id}", timeout=timeout)
        with fits.open(io.BytesIO(raw)) as hdul:
            return hdul[0].header.copy()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# JPL Horizons REST ephemeris API
# ---------------------------------------------------------------------------

_HORIZONS_API = "https://ssd.jpl.nasa.gov/api/horizons.api"


def horizons_ephemeris(designation: str, iso_time: str,
                       location: Optional[Any] = None,
                       timeout: float = 30.0) -> Optional[Tuple[float, float]]:
    """Single-instant astrometric (RA, Dec) in degrees for a small body
    (comet/asteroid designation) at ``iso_time`` (UTC, 'YYYY-MM-DDTHH:MM:SS').

    ``location``: None for geocentric, a dict {'lon','lat','elevation'}
    (deg, deg, km -- same convention astroquery.jplhorizons.Horizons used)
    for a topocentric site, or an MPC observatory code string.

    Returns None on any failure (unparseable response, network error,
    object not found).
    """
    try:
        try:
            t0 = datetime.strptime(iso_time, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            t0 = datetime.fromisoformat(iso_time)
    except Exception:
        return None
    t1 = t0 + timedelta(minutes=1)

    params: Dict[str, str] = {
        "format": "json",
        "COMMAND": f"'{designation}'",
        "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "OBSERVER",
        "START_TIME": f"'{t0.strftime('%Y-%m-%d %H:%M')}'",
        "STOP_TIME": f"'{t1.strftime('%Y-%m-%d %H:%M')}'",
        "STEP_SIZE": "'1m'",
        "QUANTITIES": "'1'",
        "ANG_FORMAT": "'DEG'",
        "CSV_FORMAT": "YES",
    }
    if isinstance(location, dict):
        params["CENTER"] = "'coord@399'"
        params["COORD_TYPE"] = "'GEODETIC'"
        params["SITE_COORD"] = (
            f"'{location['lon']},{location['lat']},{location['elevation']}'")
    elif isinstance(location, str) and location:
        params["CENTER"] = f"'{location}@399'"
    else:
        params["CENTER"] = "'500@399'"

    url = _HORIZONS_API + "?" + urllib.parse.urlencode(params)
    try:
        raw = _http_get(url, timeout=timeout)
        payload = json.loads(raw.decode("utf-8"))
        text = payload.get("result", "") or ""
        if "$$SOE" not in text or "$$EOE" not in text:
            return None
        block = text.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip()
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            return None
        # CSV row: "Date_UT,  , R.A._(ICRF), DEC_(ICRF)" (QUANTITIES=1,
        # ANG_FORMAT=DEG gives decimal-degree RA/Dec directly; the blank
        # field is Horizons' solar/lunar-presence flag column).
        fields = [p.strip() for p in lines[0].split(",")]
        nums = []
        for p in fields[1:]:
            try:
                nums.append(float(p))
            except ValueError:
                continue
        if len(nums) < 2:
            return None
        return nums[0], nums[1]
    except Exception:
        return None


def horizons_geometry(designation: str, iso_time: str, timeout: float = 30.0) -> Optional[Dict[str, float]]:
    """A comet's distances from the Sun and the Earth's centre (``r_au``, ``delta_au``) and its phase
    angle (``phase_deg``) at ``iso_time`` (UTC). No observing site is sent. None on failure.

    A periodic comet's plain name matches one record per apparition, which Horizons answers with a
    list; the second form asks for the apparition closest to the date."""
    t0 = datetime.fromisoformat(iso_time)
    for command in (f"'{designation}'", f"'DES={designation};CAP;NOFRAG'"):
        params = {
            "format": "json", "COMMAND": command, "OBJ_DATA": "NO", "MAKE_EPHEM": "YES",
            "EPHEM_TYPE": "OBSERVER", "CENTER": "'500@399'",
            "START_TIME": f"'{t0.strftime('%Y-%m-%d %H:%M')}'",
            "STOP_TIME": f"'{(t0 + timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M')}'",
            "STEP_SIZE": "'1m'", "QUANTITIES": "'19,20,24'", "CSV_FORMAT": "YES",
        }
        try:
            raw = _http_get(_HORIZONS_API + "?" + urllib.parse.urlencode(params), timeout=timeout)
            text = json.loads(raw.decode("utf-8")).get("result", "") or ""
            if "$$SOE" not in text or "$$EOE" not in text:
                continue
            line = text.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip().splitlines()[0]
            # Date, two flag columns, r, rdot, delta, deldot, S-T-O
            v = [float(p) for p in (q.strip() for q in line.split(",")[3:]) if p]
            return {"r_au": v[0], "delta_au": v[2], "phase_deg": v[4]}
        except Exception as exc:
            _log.debug("Horizons geometry query failed: %s", exc)
            return None
    return None


# ---------------------------------------------------------------------------
# GitHub Releases API (self-update check)
# ---------------------------------------------------------------------------

_GITHUB_API = "https://api.github.com/repos/{repo}/releases/latest"


_VERSION_RE = re.compile(r"(\d+(?:\.\d+)*)(?:-(alpha|beta|rc)\.?(\d+))?", re.ASCII)


def _parse_version(v: str) -> Optional[Tuple[Tuple[int, ...], Tuple[int, str, int]]]:
    """'v2.10.3' / '2.10.3' / '2.11.0-beta.1' -> a value that sorts in release order, a
    pre-release before the release it leads to; None for anything that doesn't parse
    (a 'dev' checkout, a malformed tag) so callers skip the comparison rather
    than guess."""
    m = _VERSION_RE.fullmatch(v.strip().lstrip("vV"))
    if m is None:
        return None
    numbers = tuple(int(p) for p in m[1].split("."))
    # alpha < beta < rc is also their alphabetical order
    return numbers, ((0, m[2], int(m[3])) if m[2] else (1, "", 0))


def check_for_update(current_version: str, repo: str = "hd152/originstack",
                     timeout: float = 8.0) -> Optional[Dict[str, str]]:
    """Newer release available on GitHub, or None (up to date, offline, rate-limited,
    a 'dev'/unparseable current version, or any other failure -- this must never be
    the reason a run fails or a window doesn't open, so every path back is silent).

    One unauthenticated GET to the public releases API; GitHub requires a
    User-Agent, which every request in this module already sends. Respects
    ``set_offline()`` like every other query here.
    """
    current = _parse_version(current_version)
    if current is None:
        return None
    try:
        raw = _http_get(_GITHUB_API.format(repo=repo), timeout=timeout)
        payload = json.loads(raw.decode("utf-8"))
        tag = payload.get("tag_name", "")
        latest = _parse_version(tag)
        if latest is None or latest <= current:
            return None
        info = {"version": tag.lstrip("vV"), "url": payload.get("html_url") or
                f"https://github.com/{repo}/releases/latest"}
        info.update(_installer_asset(payload.get("assets") or [], repo))
        return info
    except Exception:
        return None


# Where an update installer may come from: GitHub's release downloads, which redirect to its
# asset hosts. Anything else (a redirect elsewhere, a different repo) is refused.
_UPDATE_HOSTS = ("github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com")


def _installer_asset(assets: list, repo: str) -> Dict[str, object]:
    """``installer_url/name/size/sha256`` of the release's ``*-setup.exe``, or {} when it is missing
    or lacks what verifying it needs (GitHub's per-asset ``sha256:`` digest and a size)."""
    for a in assets:
        name = str(a.get("name", ""))
        url = str(a.get("browser_download_url", ""))
        digest = str(a.get("digest") or "")
        size = a.get("size")
        if not name.endswith("-setup.exe"):
            continue
        if not url.startswith(f"https://github.com/{repo}/releases/download/"):
            continue
        sha = digest[len("sha256:"):].lower() if digest.startswith("sha256:") else ""
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            continue
        if not isinstance(size, int) or size <= 0:
            continue
        return {"installer_url": url, "installer_name": name, "installer_size": size,
                "installer_sha256": sha}
    return {}


class _HostCheckedRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to https on an allowed update host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parts = urllib.parse.urlsplit(newurl)
        if parts.scheme != "https" or parts.hostname not in _UPDATE_HOSTS:
            raise urllib.error.URLError(f"update download redirected to a disallowed host: {parts.hostname}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_update(url: str, dest, size: int, sha256: str, progress=None, cancel=None,
                    timeout: float = 30.0):
    """Download an update installer to ``dest`` and keep it only if it is exactly ``size`` bytes
    with the given SHA-256. ``progress(done, total)`` is called per chunk; ``cancel`` is a
    ``threading.Event``. Raises ``ValueError`` on a bad host, size or hash (nothing is left
    behind), ``InterruptedError`` when cancelled. Respects ``set_offline()``."""
    import hashlib
    from pathlib import Path
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in _UPDATE_HOSTS:
        raise ValueError(f"not an update download host: {parts.hostname}")
    _require_online(url)
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(_HostCheckedRedirect, urllib.request.HTTPSHandler(context=_ssl_context()))
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    h = hashlib.sha256()
    done = 0
    try:
        with opener.open(req, timeout=timeout) as resp, open(part, "wb") as out:  # nosec B310
            while True:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("update download cancelled")
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                done += len(chunk)
                if done > size:
                    raise ValueError("update download is larger than announced")
                h.update(chunk)
                out.write(chunk)
                if progress is not None:
                    progress(done, size)
        if done != size:
            raise ValueError(f"update download incomplete: {done} of {size} bytes")
        if h.hexdigest() != sha256.lower():
            raise ValueError("update download does not match its published SHA-256")
        os.replace(part, dest)
    except BaseException:
        try:
            part.unlink()
        except OSError:
            pass
        raise
    return dest
