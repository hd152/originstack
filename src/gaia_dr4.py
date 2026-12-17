"""Gaia DR4 flags for a field: galaxies that star removal must leave in place, and stars too
variable to serve as photometric references.

DR4 (released 2026-12-02) is on ESA's TAP service as ``gaiadr4.*``. Two small cone queries:

* **Galaxies.** ``gaiadr4.galaxy_candidates`` has no positions of its own; it is joined to
  ``gaiadr4.gaia_source``. Taken as published it would keep stars: in a 0.5 deg cone on Orion
  it lists 3192 candidates, among them G 9.5-12.6 stars of the nebula with a DSC galaxy
  probability of 0.9998, and a G 13.4 one in the Pleiades. A candidate is used here only when
  DSC labels it a galaxy (``classlabel_dsc``), its combined galaxy probability is above
  ``GALAXY_PROB_MIN``, it does not move (parallax and proper motion, see ``STILL_*``) and it is
  not blue (``GALAXY_BP_RP_MIN``). That removes every bright Orion candidate and the Pleiades'
  G 13.4 one (BP-RP -0.1, position only), and keeps the nuclei of M51, M63, M64, M81, M87,
  M101, M104, M106 and M33 (G 15.1-18.5, BP-RP 1.0-1.6; checked 2026-12-16). M82's sources are
  all classified stars: it is not protected.
* **Variables.** DR4 flags 30-40% of G < 15 stars ``VARIABLE`` (85% on Orion), most of them
  ``SOLARLIKE`` at a few millimagnitudes, far below what a colour or zero-point fit resolves.
  Dropping every flagged star would cost a third of the references for nothing, so a star is a
  known variable here when its G-band scatter (``vari_summary.std_dev_mag_g_fov``) exceeds
  ``VARI_SD_MIN``: 2-4 of ~110 G < 15 stars on M51 and M64, ~40 of 420 on the (young, spotted)
  Pleiades.

Results are cached on disk next to the star index (``gaia_dr4/``), so ``--from-stack`` reruns
and later nights of the same field are answered locally, also under ``--offline``. Every
failure gives ``None``, and callers then go on exactly as without DR4.
``ORIGINSTACK_NO_GAIA_DR4=1`` turns the whole module off.
"""
from __future__ import annotations

import glob
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

_log = logging.getLogger("originstack")

GALAXY_PROB_MIN = 0.5      # gaia_source.classprob_dsc_combmod_galaxy
# A candidate that moves is a star. Galaxy nuclei show spurious astrometry, small but formally
# significant (M87 8.4, M106 7.8, M33 6.6 sigma proper motion; M104 a parallax of -6.2 sigma), so
# the cuts sit well above that and well below the stars they must catch (Orion's nebula stars:
# parallax 44-272 sigma, proper motion 60-530 sigma). The parallax cut is one-sided.
STILL_PARALLAX_SIGMA = 10.0
STILL_PM_SIGMA = 20.0
GALAXY_BP_RP_MIN = 0.5     # nuclei measured 1.0-1.6; a blue "galaxy" is a star in a reflection nebula
# Position-only (2-parameter) solutions brighter than this are not taken: the nuclei checked that
# are this bright have full astrometry (M33 G 15.1, M81 15.2, M63 15.3); Orion's survivors of the
# other cuts were position-only sources of G 13.6 and 15.0 in the Trapezium's nebula.
GALAXY_NO_ASTROMETRY_G_MIN = 15.0
VARI_SD_MIN = 0.03         # mag; G scatter above which a star is no photometric reference
VARI_G_MAX = 18.0          # variables fainter than this are never references here
MATCH_ARCSEC = 2.0         # DR3 <-> DR4 position match (DR4's epoch is 2017.5, DR3's 2016.0)
MATCH_DMAG = 0.75          # ...and G within this
MAX_ROWS = 20000           # per query; a full answer is cached as complete
MAX_RADIUS_DEG = 2.0
QUERY_TIMEOUT_S = 15.0     # the prefetch fills the cache; a slow archive must not hold a run up
RETRY_AFTER_S = 600.0      # a cone that failed is not asked again in this process for this long
CACHE_ENTRIES = 300

# Galaxy protection in a starless image (``protect_galaxies``)
PROTECT_MATCH_PX = 3.0     # the star layer's peak must lie this close to the catalogue position (WCS: ~0.2 px)
PROTECT_LEVEL = 1.0        # star-layer luminance above this many sky sigmas is the blob restored
PROTECT_GROW_PX = 2        # the blob is grown by this much...
PROTECT_FEATHER_PX = 1.5   # ...and its edge feathered over this (Gaussian sigma)
PROTECT_MAX_R_PX = 80      # a blob is cut to this radius around its galaxy (a chain of merged stars)

_lock = threading.Lock()
_memo: dict = {}
_failed: dict = {}        # (ra, dec, radius) -> time.monotonic() of the failure


def enabled() -> bool:
    return not os.environ.get('ORIGINSTACK_NO_GAIA_DR4')


@dataclass
class FieldFlags:
    ra: float
    dec: float
    radius: float
    galaxies: np.ndarray     # (N, 3): ra, dec, G
    variables: np.ndarray    # (M, 4): ra, dec, G, std_dev_mag_g_fov

    def within(self, ra: float, dec: float, radius: float) -> 'FieldFlags':
        """The flags inside a smaller cone this one contains."""
        def cut(a):
            if not len(a):
                return a
            return a[_sep_deg(a[:, 0], a[:, 1], ra, dec) <= radius]
        return FieldFlags(ra, dec, radius, cut(self.galaxies), cut(self.variables))


def _sep_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = (np.radians(np.asarray(v, float)) for v in (ra1, dec1, ra2, dec2))
    s = (np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0.0, 1.0))))


def _cone(ra, dec, radius, alias='g'):
    return (f"1=CONTAINS(POINT('ICRS',{alias}.ra,{alias}.dec),"
            f"CIRCLE('ICRS',{float(ra)},{float(dec)},{float(radius)}))")


def galaxy_adql(ra: float, dec: float, radius: float) -> str:
    # ADQL over HTTP to Gaia's TAP service, not a local database: only float()-cast numbers
    # are interpolated (see net_query.gaia_cone_search)
    still = (f"((g.parallax_over_error IS NULL AND g.phot_g_mean_mag > {GALAXY_NO_ASTROMETRY_G_MIN}) "
             f"OR g.parallax_over_error < {STILL_PARALLAX_SIGMA})")
    pm = (f"(g.pmra IS NULL OR (g.pmra * g.pmra / (g.pmra_error * g.pmra_error) "
          f"+ g.pmdec * g.pmdec / (g.pmdec_error * g.pmdec_error) < {STILL_PM_SIGMA ** 2}))")
    red = f"(g.bp_rp IS NULL OR g.bp_rp > {GALAXY_BP_RP_MIN})"
    return (f"SELECT TOP {MAX_ROWS} g.ra, g.dec, g.phot_g_mean_mag "  # nosec B608
            f"FROM gaiadr4.galaxy_candidates AS gc JOIN gaiadr4.gaia_source AS g "
            f"ON gc.source_id = g.source_id "
            f"WHERE {_cone(ra, dec, radius)} AND gc.classlabel_dsc = 'galaxy' "
            f"AND g.classprob_dsc_combmod_galaxy > {GALAXY_PROB_MIN} AND {still} AND {pm} AND {red}")


def variable_adql(ra: float, dec: float, radius: float) -> str:
    return (f"SELECT TOP {MAX_ROWS} g.ra, g.dec, g.phot_g_mean_mag, v.std_dev_mag_g_fov "  # nosec B608
            f"FROM gaiadr4.gaia_source AS g JOIN gaiadr4.vari_summary AS v "
            f"ON v.source_id = g.source_id "
            f"WHERE {_cone(ra, dec, radius)} AND g.phot_variable_flag = 'VARIABLE' "
            f"AND g.phot_g_mean_mag < {VARI_G_MAX} AND v.std_dev_mag_g_fov > {VARI_SD_MIN}")


# ---------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------

def cache_dir() -> str:
    from src.local_solve import star_index_dir
    return os.path.join(star_index_dir(), 'gaia_dr4')


def _key(ra, dec, radius) -> str:
    return f"{ra:.4f}_{dec:+.4f}_{radius:.4f}"


def _definition() -> str:
    """Hash of both queries: a cache entry written under other cuts is not used."""
    import hashlib
    q = galaxy_adql(0.0, 0.0, 1.0) + variable_adql(0.0, 0.0, 1.0)
    return hashlib.sha1(q.encode('utf-8'), usedforsecurity=False).hexdigest()[:12]


def _cached(ra: float, dec: float, radius: float) -> Optional[FieldFlags]:
    """A stored cone that contains this one, cut down to it."""
    for (cra, cdec, crad), flags in list(_memo.items()):
        if float(_sep_deg(cra, cdec, ra, dec)) + radius <= crad + 1e-9:
            return flags.within(ra, dec, radius)
    try:
        paths = glob.glob(os.path.join(cache_dir(), '*.json'))
    except Exception:
        return None
    for p in paths:
        try:
            with open(p, encoding='utf-8') as fh:
                d = json.load(fh)
            if d.get('definition') != _definition():
                continue
            if float(_sep_deg(d['ra'], d['dec'], ra, dec)) + radius > d['radius'] + 1e-9:
                continue
            flags = FieldFlags(d['ra'], d['dec'], d['radius'],
                               np.asarray(d['galaxies'], float).reshape(-1, 3),
                               np.asarray(d['variables'], float).reshape(-1, 4))
            _memo[(flags.ra, flags.dec, flags.radius)] = flags
            return flags.within(ra, dec, radius)
        except Exception:
            _log.debug("gaia_dr4: unreadable cache entry %s", p, exc_info=True)
    return None


def _store(flags: FieldFlags) -> None:
    _memo[(flags.ra, flags.dec, flags.radius)] = flags
    try:
        d = cache_dir()
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, _key(flags.ra, flags.dec, flags.radius) + '.json')
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump({'definition': _definition(),
                       'ra': flags.ra, 'dec': flags.dec, 'radius': flags.radius,
                       'galaxies': np.round(flags.galaxies, 7).tolist(),
                       'variables': np.round(flags.variables, 7).tolist()}, fh)
        os.replace(tmp, path)
        files = sorted(glob.glob(os.path.join(d, '*.json')), key=os.path.getmtime)
        for p in files[:max(0, len(files) - CACHE_ENTRIES)]:
            try:
                os.remove(p)
            except OSError:
                pass
    except Exception:
        _log.debug("gaia_dr4: could not cache a field", exc_info=True)


def _rows(table, cols) -> Optional[np.ndarray]:
    if table is None:
        return None
    try:
        a = np.column_stack([np.asarray(table[c], float) for c in cols]) if len(table) else \
            np.zeros((0, len(cols)))
    except Exception:
        return None
    return a[np.all(np.isfinite(a[:, :2]), axis=1)]


def field_flags(ra: float, dec: float, radius: float,
                timeout: float = QUERY_TIMEOUT_S) -> Optional[FieldFlags]:
    """DR4 galaxies and large-amplitude variables in a cone (degrees), or None (off, offline
    and not cached, or the archive did not answer)."""
    if not enabled():
        return None
    try:
        ra, dec = float(ra) % 360.0, float(dec)
        radius = min(float(radius), MAX_RADIUS_DEG)
        if not (math.isfinite(ra) and math.isfinite(dec) and radius > 0):
            return None
    except (TypeError, ValueError):
        return None
    with _lock:
        hit = _cached(ra, dec, radius)
    if hit is not None:
        return hit
    from src import net_query
    if net_query.is_offline():
        return None
    now = time.monotonic()
    for (fra, fdec, frad), t in list(_failed.items()):
        if now - t < RETRY_AFTER_S and float(_sep_deg(fra, fdec, ra, dec)) + radius <= frad + 0.05:
            return None
    flags = _fetch(ra, dec, radius, timeout)
    if flags is None:
        _failed[(ra, dec, radius)] = time.monotonic()
        _log.info("Gaia DR4: no answer for the field -- reference stars and star removal go on "
                  "without it")
    return flags


def _fetch(ra: float, dec: float, radius: float, timeout: float) -> Optional[FieldFlags]:
    from src import net_query
    gal = _rows(net_query.gaia_tap_query(galaxy_adql(ra, dec, radius), timeout),
                ('ra', 'dec', 'phot_g_mean_mag'))
    if gal is None:
        return None
    var = _rows(net_query.gaia_tap_query(variable_adql(ra, dec, radius), timeout),
                ('ra', 'dec', 'phot_g_mean_mag', 'std_dev_mag_g_fov'))
    if var is None:
        return None
    flags = FieldFlags(ra, dec, radius, gal, var)
    if len(gal) < MAX_ROWS and len(var) < MAX_ROWS:
        with _lock:
            _store(flags)
    _log.info("Gaia DR4: %d galaxies, %d variables (G scatter > %.2f mag) within %.2f deg",
              len(gal), len(var), VARI_SD_MIN, radius)
    return flags


# ---------------------------------------------------------------------------
# reference stars
# ---------------------------------------------------------------------------

def known_variable(ra, dec, g, flags: Optional[FieldFlags]) -> np.ndarray:
    """Boolean per catalogue star (DR3 ``ra``/``dec``/``g``): a DR4 variable within
    ``MATCH_ARCSEC`` and ``MATCH_DMAG``. All False without flags."""
    ra, dec, g = (np.atleast_1d(np.asarray(v, float)) for v in (ra, dec, g))
    out = np.zeros(ra.shape, bool)
    if flags is None or not len(flags.variables) or not len(ra):
        return out
    from scipy.spatial import cKDTree

    def unit(r, d):
        r, d = np.radians(r), np.radians(d)
        return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])
    v = flags.variables
    chord = 2.0 * math.sin(math.radians(MATCH_ARCSEC / 3600.0) / 2.0)
    tree = cKDTree(unit(v[:, 0], v[:, 1]))
    for i, near in enumerate(tree.query_ball_point(unit(ra, dec), chord)):
        if near and (not np.isfinite(g[i]) or np.any(np.abs(v[near, 2] - g[i]) <= MATCH_DMAG)):
            out[i] = True
    return out


def flags_for_header(header, shape) -> Optional[FieldFlags]:
    """``field_flags`` for the cone an image with this WCS header covers."""
    if not enabled() or header is None:
        return None
    from src.photometry_core import _field_centre_and_radius
    c = _field_centre_and_radius(header, shape)
    if c is None:
        return None
    return field_flags(c[0], c[1], c[2])


# ---------------------------------------------------------------------------
# star removal
# ---------------------------------------------------------------------------

def _sky_sigma(lum: np.ndarray) -> float:
    """Pixel noise of a luminance image from neighbour differences (structure cancels)."""
    d = (lum[1:, 1:] - lum[:-1, 1:])[::2, ::2]
    d = d[np.isfinite(d)]
    if not d.size:
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2.0))


def protect_galaxies(img: np.ndarray, starless: np.ndarray, header,
                     flags: Optional[FieldFlags] = None):
    """``starless`` with the galaxies the remover took put back from ``img``.

    The star layer ``img - starless`` is cut at ``PROTECT_LEVEL`` sky sigmas; each connected blob
    whose peak lies within ``PROTECT_MATCH_PX`` of a DR4 galaxy (``flags``, else fetched for the
    header's field) is restored, grown and feathered. A blob that peaks elsewhere is a star whose
    wing reaches the galaxy and stays removed. Returns ``(starless, restored)``, ``restored`` the
    indices into ``flags.galaxies`` that were put back; the input unchanged (none) without a WCS,
    flags or a match."""
    none = np.zeros(0, int)
    if img.ndim != 3 or starless.shape != img.shape:
        return starless, none
    if flags is None:
        flags = flags_for_header(header, img.shape)
    if flags is None or not len(flags.galaxies):
        return starless, none
    try:
        from scipy import ndimage as ndi

        from src.photometry_core import _celestial_wcs
        wcs = _celestial_wcs(header)
        x, y = wcs.all_world2pix(flags.galaxies[:, 0], flags.galaxies[:, 1], 0)
    except Exception:
        _log.debug("gaia_dr4.protect_galaxies: no usable WCS", exc_info=True)
        return starless, none
    H, W = img.shape[:2]
    inb = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    if not inb.any():
        return starless, none
    layer = np.where(np.isfinite(img) & np.isfinite(starless), img - starless, 0.0).astype(np.float32)
    lum = layer.mean(axis=2)
    sig = _sky_sigma(np.where(np.isfinite(img), img, 0.0).mean(axis=2))
    if not sig > 0:
        return starless, none
    labels, n = ndi.label(lum > PROTECT_LEVEL * sig)
    if n == 0:
        return starless, none
    slices = ndi.find_objects(labels)
    keep = np.zeros((H, W), bool)
    restored = []
    r = int(math.ceil(PROTECT_MATCH_PX))
    for i in np.flatnonzero(inb):
        gx, gy = float(x[i]), float(y[i])
        cx, cy = int(round(gx)), int(round(gy))
        y0, y1, x0, x1 = max(0, cy - r), min(H, cy + r + 1), max(0, cx - r), min(W, cx + r + 1)
        ids = np.unique(labels[y0:y1, x0:x1])
        for lab in ids[ids > 0]:
            sl = slices[lab - 1]
            blob = labels[sl] == lab
            vals = np.where(blob, lum[sl], -np.inf)
            py, px = np.unravel_index(int(np.argmax(vals)), vals.shape)
            if math.hypot(sl[1].start + px - gx, sl[0].start + py - gy) > PROTECT_MATCH_PX:
                continue
            yy, xx = np.mgrid[sl[0], sl[1]]
            blob &= (yy - gy) ** 2 + (xx - gx) ** 2 <= PROTECT_MAX_R_PX ** 2
            keep[sl] |= blob
            if not restored or restored[-1] != i:
                restored.append(int(i))
    if not keep.any():
        return starless, none
    keep = ndi.binary_dilation(keep, iterations=PROTECT_GROW_PX)
    w = np.maximum(ndi.gaussian_filter(keep.astype(np.float32), PROTECT_FEATHER_PX), keep * 1.0)
    w = np.clip(w, 0.0, 1.0).astype(np.float32)[:, :, None]
    out = np.where(np.isfinite(starless), starless + w * layer, starless).astype(starless.dtype)
    return out, np.asarray(restored, int)
