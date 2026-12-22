"""World coordinates of an image: pixel <-> RA/Dec from its FITS header.

Covers what plate solvers and cameras write: the zenithal projections (TAN, SIN, STG, ARC, ZEA) with
a CD matrix, PC + CDELT or CDELT + CROTA2, and SIP distortion. ``WCS`` has the names of astropy's
class that the code uses; ``tests/test_wcs.py`` checks it against astropy.

A header without RA/Dec axes, or with a projection not listed above, has ``has_celestial`` False, and
its transforms raise ``ValueError``.
"""
from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np

_log = logging.getLogger('originstack')

PROJECTIONS = {'TAN': 'gnomonic', 'SIN': 'orthographic', 'STG': 'stereographic', 'ARC': 'zenithal equidistant',
               'ZEA': 'zenithal equal area'}
_DEGREES = {'': 1.0, 'deg': 1.0, 'degree': 1.0, 'degrees': 1.0, 'rad': math.degrees(1.0), 'arcmin': 1 / 60.0,
            'arcsec': 1 / 3600.0, 'mas': 1 / 3.6e6}
_R = math.degrees(1.0)


class _Params(SimpleNamespace):
    """The header values: ``ctype``, ``crval``, ``crpix``, ``cd`` (or ``pc`` and ``cdelt``), ..."""

    def has_cd(self) -> bool:
        return self.cd is not None

    def get_pc(self) -> np.ndarray:
        return np.asarray(self.pc, float)

    def set(self) -> None:
        """Nothing to prepare; the transforms read the values as they are."""


class WCS:
    """``WCS(header)`` finds the RA and Dec axes itself, so the ``(3, H, W)`` cube of a stack needs
    no special care. ``WCS()`` is a blank one to fill in through ``.wcs``."""

    def __init__(self, header=None, naxis: Optional[int] = None):
        self.wcs = _Params(ctype=['', ''], crval=[0.0, 0.0], crpix=[0.0, 0.0], cd=None, pc=np.eye(2),
                           cdelt=np.ones(2), cunit=['deg', 'deg'], radesys='', equinox=None, lonpole=None)
        self.sip: Optional[Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], float]]] = None
        self._dates: Dict[str, object] = {}
        if header is not None:
            self._read(header)

    def _read(self, header) -> None:
        def get(key, default=None):
            value = header.get(key, default)
            if isinstance(value, tuple):            # {key: (value, comment)}
                value = value[0]
            return default if value is None else value

        axes = [i for i in range(1, 10) if get(f'CTYPE{i}')]
        lng = next((i for i in axes if str(get(f'CTYPE{i}')).upper().startswith('RA')), None)
        lat = next((i for i in axes if str(get(f'CTYPE{i}')).upper().startswith('DEC')), None)
        if lng is None or lat is None:
            return
        p, world = self.wcs, (lng, lat)
        pixel = sorted(world)                       # the pixel axes are the image's own two
        p.ctype = [str(get(f'CTYPE{i}')).strip().upper() for i in world]
        p.crval = [float(get(f'CRVAL{i}', 0.0)) for i in world]
        p.crpix = [float(get(f'CRPIX{i}', 0.0)) for i in pixel]
        p.cunit = [str(get(f'CUNIT{i}', 'deg')).strip() or 'deg' for i in world]
        p.radesys = str(get('RADESYS', get('RADECSYS', ''))).strip()
        p.equinox, p.lonpole = get('EQUINOX'), get('LONPOLE')
        cdelt = [float(get(f'CDELT{i}', 1.0)) for i in world]

        def matrix(name, diagonal):
            return np.array([[float(get(f'{name}{w}_{x}', diagonal if w == x else 0.0)) for x in pixel] for w in world])
        if any(get(f'CD{w}_{x}') is not None for w in world for x in pixel):
            p.cd = matrix('CD', 0.0)
        else:
            p.cdelt = np.array(cdelt)
            turn = math.radians(float(get(f'CROTA{lat}', get(f'CROTA{lng}', 0.0))))
            if any(get(f'PC{w}_{x}') is not None for w in world for x in pixel) or not turn:
                p.pc = matrix('PC', 1.0)
            else:
                skew = cdelt[1] / cdelt[0]
                pc = np.array([[math.cos(turn), -math.sin(turn) * skew], [math.sin(turn) / skew, math.cos(turn)]])
                p.pc = pc if lng < lat else pc[:, ::-1]
        for i, unit in enumerate(p.cunit):          # degrees from here on
            to_deg = _DEGREES.get(unit)
            if to_deg is not None:
                p.cunit[i], p.crval[i] = 'deg', p.crval[i] * to_deg
                if p.cd is not None:
                    p.cd[i] *= to_deg
                else:
                    p.cdelt[i] *= to_deg
        if get('A_ORDER') or get('B_ORDER'):
            self.sip = tuple(
                {(i, j): float(get(f'{name}_{i}_{j}')) for i in range(10) for j in range(10)
                 if get(f'{name}_{i}_{j}')} for name in 'AB')
        self._dates = {k: get(k) for k in ('DATE-OBS', 'MJD-OBS') if get(k) not in (None, '')}
        if not self.has_celestial:
            _log.info('WCS: projection %s is not supported (%s are); the image is treated as unsolved',
                      p.ctype[0], ', '.join(PROJECTIONS))

    # ---- what it is
    @property
    def projection(self) -> str:
        return self.wcs.ctype[0][5:8]

    @property
    def has_celestial(self) -> bool:
        a, b = (str(c).upper() for c in self.wcs.ctype)
        return (a.startswith('RA') and b.startswith('DEC') and a[5:8] == b[5:8] and a[5:8] in PROJECTIONS
                and all(u == 'deg' for u in self.wcs.cunit))

    @property
    def celestial(self) -> 'WCS':
        return self

    @property
    def pixel_scale_matrix(self) -> np.ndarray:
        """Degrees on the sky (RA, Dec directions) per pixel (x, y) at the reference point."""
        p = self.wcs
        if p.cd is not None:
            return np.array(p.cd, float)
        return np.asarray(p.pc, float) * np.asarray(p.cdelt, float)[:, None]

    # ---- transforms
    def _pole(self) -> Tuple[float, float, float, float]:
        """RA (rad), sin and cos of the Dec of the reference point, and LONPOLE (rad)."""
        if not self.has_celestial:
            raise ValueError('the header has no usable sky coordinates')
        ra, dec = (float(v) for v in self.wcs.crval)
        lonpole = self.wcs.lonpole
        if lonpole is None:
            lonpole = 0.0 if dec >= 90.0 else 180.0
        return math.radians(ra), math.sin(math.radians(dec)), math.cos(math.radians(dec)), math.radians(float(lonpole))

    def pixel_to_world_values(self, x, y):
        """(RA, Dec) in degrees of 0-based pixels."""
        ra0, sin0, cos0, pole = self._pole()
        u = np.asarray(x, float) + 1.0 - self.wcs.crpix[0]
        v = np.asarray(y, float) + 1.0 - self.wcs.crpix[1]
        if self.sip:
            u, v = u + _poly(self.sip[0], u, v), v + _poly(self.sip[1], u, v)
        m = self.pixel_scale_matrix
        px, py = (m[0, 0] * u + m[0, 1] * v) / _R, (m[1, 0] * u + m[1, 1] * v) / _R
        r = np.hypot(px, py)
        # sine of the distance from the reference point, over r, and its cosine
        with np.errstate(invalid='ignore', divide='ignore'):
            if self.projection == 'TAN':
                c = 1.0 / np.sqrt(1.0 + r * r)
                k = c
            elif self.projection == 'SIN':
                c, k = np.sqrt(1.0 - r * r), np.ones_like(r)
            elif self.projection == 'STG':
                k = 1.0 / (1.0 + r * r / 4.0)
                c = (1.0 - r * r / 4.0) * k
            elif self.projection == 'ARC':
                c, k = np.cos(r), np.sinc(r / np.pi)
            else:
                c, k = 1.0 - r * r / 2.0, np.sqrt(1.0 - r * r / 4.0)
        cp, sp = math.cos(pole), math.sin(pole)
        east, north = -k * (px * cp + py * sp), k * (px * sp - py * cp)     # north: towards the native pole
        a = c * cos0 - north * sin0
        ra = np.degrees(ra0 + np.arctan2(east, a)) % 360.0
        dec = np.degrees(np.arctan2(c * sin0 + north * cos0, np.hypot(a, east)))
        return ra, dec

    def world_to_pixel_values(self, ra, dec):
        """0-based (x, y) of sky positions in degrees; NaN where the projection does not reach."""
        ra0, sin0, cos0, pole = self._pole()
        dra, dec = np.radians(np.asarray(ra, float)) - ra0, np.radians(np.asarray(dec, float))
        cd, sd = np.cos(dec), np.sin(dec)
        east, north = -cd * np.sin(dra), sd * cos0 - cd * sin0 * np.cos(dra)
        c = sd * sin0 + cd * cos0 * np.cos(dra)
        with np.errstate(invalid='ignore', divide='ignore'):
            if self.projection == 'TAN':
                k = np.where(c > 0, 1.0 / c, np.nan)
            elif self.projection == 'SIN':
                k = np.where(c >= 0, 1.0, np.nan)
            elif self.projection == 'STG':
                k = 2.0 / (1.0 + c)
            elif self.projection == 'ARC':
                s = np.hypot(east, north)
                k = np.where(s > 0, np.arctan2(s, c) / s, 1.0)
            else:
                k = np.sqrt(2.0 / (1.0 + c))
        cp, sp = math.cos(pole), math.sin(pole)
        px, py = _R * k * (east * cp + north * sp), _R * k * (east * sp - north * cp)
        m = np.linalg.inv(self.pixel_scale_matrix)
        u, v = m[0, 0] * px + m[0, 1] * py, m[1, 0] * px + m[1, 1] * py
        if self.sip:
            u, v = self._undistort(u, v)
        return u - 1.0 + self.wcs.crpix[0], v - 1.0 + self.wcs.crpix[1]

    def _undistort(self, u1, v1):
        """The pixel offsets SIP moves to ``(u1, v1)`` (Newton's method); NaN where there is none."""
        a, b = self.sip
        u, v = np.array(u1, float), np.array(v1, float)
        with np.errstate(all='ignore'):
            for _ in range(30):
                fu, fv = u + _poly(a, u, v) - u1, v + _poly(b, u, v) - v1
                j11, j12 = 1.0 + _poly(a, u, v, 'u'), _poly(a, u, v, 'v')
                j21, j22 = _poly(b, u, v, 'u'), 1.0 + _poly(b, u, v, 'v')
                det = j11 * j22 - j12 * j21
                du, dv = (j22 * fu - j12 * fv) / det, (j11 * fv - j21 * fu) / det
                u, v = u - du, v - dv
                if not np.any(np.hypot(du, dv) > 1e-9):
                    break
            miss = np.hypot(u + _poly(a, u, v) - u1, v + _poly(b, u, v) - v1)
        found = miss < 1e-4
        return np.where(found, u, np.nan), np.where(found, v, np.nan)

    def all_pix2world(self, *args):
        """``(x, y, origin)`` -> ``[ra, dec]``, or ``(N x 2, origin)`` -> ``N x 2``."""
        return self._call(self.pixel_to_world_values, args, -args[-1], 0)

    def all_world2pix(self, *args):
        """``(ra, dec, origin)`` -> ``[x, y]``, or ``(N x 2, origin)`` -> ``N x 2``."""
        return self._call(self.world_to_pixel_values, args, 0, args[-1])

    @staticmethod
    def _call(transform, args, before, after):
        if len(args) == 2:
            pairs = np.asarray(args[0], float)
            if pairs.ndim != 2 or pairs.shape[1] != 2:
                raise ValueError('expected an N x 2 array')
            a, b = transform(pairs[:, 0] + before, pairs[:, 1] + before)
            return np.column_stack([a, b]) + after
        a, b = transform(np.asarray(args[0], float) + before, np.asarray(args[1], float) + before)
        return [np.asarray(a + after), np.asarray(b + after)]

    # ---- back to a header
    def to_header(self, relax: bool = True):
        """The cards that describe it, SIP terms included."""
        from src.fits_file import Header
        p = self.wcs
        cards: List[tuple] = [('WCSAXES', 2, 'Number of coordinate axes')]
        cards += [(f'CRPIX{i + 1}', float(p.crpix[i]), 'Pixel coordinate of reference point') for i in (0, 1)]
        # like wcslib: a CD matrix is written as PC with unit CDELT
        pc = np.asarray(p.cd if p.cd is not None else p.pc, float)
        cdelt = (1.0, 1.0) if p.cd is not None else p.cdelt
        cards += [(f'PC{i + 1}_{j + 1}', float(pc[i, j]), 'Coordinate transformation matrix element')
                  for i in (0, 1) for j in (0, 1) if pc[i, j] != (i == j)]
        cards += [(f'CDELT{i + 1}', float(cdelt[i]), '[deg] Coordinate increment at reference point') for i in (0, 1)]
        cards += [(f'CUNIT{i + 1}', str(p.cunit[i]), 'Units of coordinate increment and value') for i in (0, 1)]
        kind = PROJECTIONS.get(self.projection, 'unknown') + ' projection' + (' + SIP distortions' if self.sip else '')
        for i, name in enumerate(('Right ascension', 'Declination')):
            ctype = str(p.ctype[i])[:8] + ('-SIP' if self.sip else '')
            cards.append((f'CTYPE{i + 1}', ctype, f'{name}, {kind}'))
        cards += [(f'CRVAL{i + 1}', float(p.crval[i]), '[deg] Coordinate value at reference point') for i in (0, 1)]
        if p.lonpole is not None:
            cards.append(('LONPOLE', float(p.lonpole), '[deg] Native longitude of celestial pole'))
        cards += [(k, v, 'Time of observation') for k, v in self._dates.items()]
        old = p.equinox is not None and float(p.equinox) < 1984.0
        frame = p.radesys or ('ICRS' if p.equinox is None else 'FK4' if old else 'FK5')
        cards.append(('RADESYS', frame, 'Equatorial coordinate system'))
        if p.equinox is not None:
            cards.append(('EQUINOX', float(p.equinox), '[yr] Equinox of equatorial coordinates'))
        for name, terms in zip('AB', self.sip or ()):
            cards.append((f'{name}_ORDER', max([2] + [i + j for i, j in terms]), 'SIP polynomial order'))
            cards += [(f'{name}_{i}_{j}', c, 'SIP distortion coefficient') for (i, j), c in terms.items()]
        return Header(cards)

    def to_header_string(self, relax: bool = True) -> str:
        return self.to_header(relax).tostring()


def _poly(terms: Dict[Tuple[int, int], float], u, v, slope: str = ''):
    """Sum of ``c * u^i * v^j``, or its derivative along ``u`` or ``v``."""
    out = np.zeros(np.broadcast(u, v).shape)
    for (i, j), c in terms.items():
        if slope == 'u':
            c, i = c * i, i - 1
        elif slope == 'v':
            c, j = c * j, j - 1
        if c:
            out = out + c * u ** i * v ** j
    return out


def proj_plane_pixel_scales(wcs) -> np.ndarray:
    """Pixel size along x and y, in degrees."""
    return np.sqrt((np.asarray(wcs.pixel_scale_matrix, float) ** 2).sum(axis=0))
