#!/usr/bin/env python3
"""Quick check: would a far-infrared dust map help OriginStack's background extraction?

Idea 2 of the gradient research doc: add a dust-map term to halpha_reference's fit
(channel = a * H-alpha + d * dust + quadratic), so reflection nebulae and dusty fields are
held out of DBE the way IC 434 is. Before building it, two things must hold:

  1. Over the field, the dust map must carry shape a quadratic surface cannot follow.
     halpha_reference declines when less than 0.25 of the map's spread is left after a
     quadratic (MIN_INDEPENDENT); Flaming Star's H-alpha map failed at 0.12.
  2. On a real stack, the image must follow the dust map once the quadratic is fitted out
     (halpha_reference asks for a rank correlation >= 0.30 in red).

Mode A (no data needed): built-in Origin-sized fields (1.26 x 0.84 deg) on the targets of
the two-night test. Prints check 1 for the dust map and, if given, the H-alpha map.
Mode B (--stack): your own linear stacks with a WCS (OriginStack's stack FITS). Prints
check 1 on the stack's own footprint and check 2 per channel, for dust alone, H-alpha
alone, and both together.

Maps (downloaded once by you; nothing is fetched by this script):
  --dust-map    IRIS 100 um, IRIS_nohole_4_1024.fits (49 MB), from the IRIS page at NASA
                LAMBDA: https://gs66-vdclambda.ndc.nasa.gov/product/iras/iras_iris_get.html
                Any HEALPix map in Galactic coordinates works (RING or NESTED), e.g. a
                Planck GNILC dust radiance map.
  --halpha-map  optional: the Finkbeiner map OriginStack already downloads for
                dbe_halpha_reference (lambda_halpha_fwhm06_0512.fits in the star index
                folder, or $ORIGINSTACK_HALPHA_MAP).

Needs numpy, scipy, astropy (all in OriginStack's environment). Read-only: writes nothing.

    python dust_reference_check.py --dust-map IRIS_nohole_4_1024.fits --halpha-map PATH
    python dust_reference_check.py --dust-map ... --stack Pleiades_stack.fits Flaming_stack.fits
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

BLOCK = 64                    # px, as halpha_reference
MIN_INDEPENDENT = 0.25        # halpha_reference.MIN_INDEPENDENT
MIN_PARTIAL_CORR = 0.30       # halpha_reference.MIN_PARTIAL_CORR
ORIGIN_W, ORIGIN_H, ORIGIN_SCALE = 3056, 2048, 1.48 / 3600.0   # px, px, deg/px

FIELDS = [  # name, RA, Dec (deg, J2000); targets of the two-night test plus controls
    ("Pleiades (M45)", 56.75, 24.12),
    ("Flaming Star (IC 405)", 79.07, 34.27),
    ("Horsehead (B33)", 85.25, -2.46),
    ("NGC 2244 (Rosette core)", 97.98, 4.94),
    ("Eagle (M16)", 274.70, -13.81),
    ("Lagoon (M8)", 270.90, -24.38),
    ("M81 (IFN control)", 148.89, 69.07),
    ("M33 (galaxy control)", 23.46, 30.66),
]


# ----------------------------------------------------------------------------- HEALPix
def _spread_bits(v):
    v = v.astype(np.int64) & 0xFFFFFFFF
    v = (v | (v << 16)) & 0x0000FFFF0000FFFF
    v = (v | (v << 8)) & 0x00FF00FF00FF00FF
    v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0F
    v = (v | (v << 2)) & 0x3333333333333333
    v = (v | (v << 1)) & 0x5555555555555555
    return v


def ang2pix_nest(nside, theta, phi):
    """Gorski et al. 2005, as healpy.ang2pix(nest=True)."""
    z = np.cos(theta)
    za = np.abs(z)
    tt = np.mod(phi, 2 * np.pi) / (0.5 * np.pi)
    face = np.empty(z.shape, dtype=np.int64)
    ix = np.empty(z.shape, dtype=np.int64)
    iy = np.empty(z.shape, dtype=np.int64)
    eq = za <= 2.0 / 3.0
    if np.any(eq):
        t, zz = tt[eq], z[eq]
        temp1 = nside * (0.5 + t)
        temp2 = nside * (zz * 0.75)
        jp = (temp1 - temp2).astype(np.int64)
        jm = (temp1 + temp2).astype(np.int64)
        ifp, ifm = jp // nside, jm // nside
        f = np.where(ifp == ifm, ifp | 4, np.where(ifp < ifm, ifp, ifm + 8))
        face[eq] = f
        ix[eq] = jm & (nside - 1)
        iy[eq] = nside - (jp & (nside - 1)) - 1
    po = ~eq
    if np.any(po):
        t, zz, a = tt[po], z[po], za[po]
        ntt = np.minimum(t.astype(np.int64), 3)
        tp = t - ntt
        tmp = nside * np.sqrt(3.0 * (1.0 - a))
        jp = np.minimum((tp * tmp).astype(np.int64), nside - 1)
        jm = np.minimum(((1.0 - tp) * tmp).astype(np.int64), nside - 1)
        face[po] = np.where(zz > 0, ntt, ntt + 8)
        ix[po] = np.where(zz > 0, nside - jm - 1, jp)
        iy[po] = np.where(zz > 0, nside - jp - 1, jm)
    return face * nside * nside + (_spread_bits(ix) | (_spread_bits(iy) << 1))


def ang2pix_ring(nside, theta, phi):
    """Gorski et al. 2005, as healpy.ang2pix(nest=False)."""
    z = np.cos(theta)
    za = np.abs(z)
    tt = np.mod(phi, 2 * np.pi) / (0.5 * np.pi)
    npix = 12 * nside * nside
    ncap = 2 * nside * (nside - 1)
    pix = np.empty(z.shape, dtype=np.int64)
    eq = za <= 2.0 / 3.0
    if np.any(eq):
        t, zz = tt[eq], z[eq]
        temp1 = nside * (0.5 + t)
        temp2 = nside * zz * 0.75
        jp = (temp1 - temp2).astype(np.int64)
        jm = (temp1 + temp2).astype(np.int64)
        ir = nside + 1 + jp - jm
        kshift = 1 - (ir & 1)
        ip = (jp + jm - nside + kshift + 1) // 2
        ip = np.mod(ip, 4 * nside)
        pix[eq] = ncap + (ir - 1) * 4 * nside + ip
    po = ~eq
    if np.any(po):
        t, zz, a = tt[po], z[po], za[po]
        tp = t - np.floor(t)
        tmp = nside * np.sqrt(3.0 * (1.0 - a))
        jp = (tp * tmp).astype(np.int64)
        jm = ((1.0 - tp) * tmp).astype(np.int64)
        ir = jp + jm + 1
        ip = np.mod((t * ir).astype(np.int64), 4 * ir)
        pix[po] = np.where(zz > 0, 2 * ir * (ir - 1) + ip, npix - 2 * ir * (ir + 1) + ip)
    return pix


def _raw_table_column(path, hdu_index, hdr):
    """First column of a binary table read straight from the file, for tables whose column
    definitions astropy refuses (the IRIS maps' do)."""
    import re as _re
    from astropy.io import fits
    codes = {'E': ('>f4', 4), 'D': ('>f8', 8), 'J': ('>i4', 4), 'I': ('>i2', 2), 'K': ('>i8', 8), 'B': ('u1', 1)}
    cols = []
    for i in range(1, int(hdr.get('TFIELDS', 1)) + 1):
        m = _re.match(r'\s*(\d*)([A-Z])', str(hdr.get(f'TFORM{i}', '1E')))
        rep = int(m.group(1) or 1)
        cols.append((rep, m.group(2)))
    row_bytes = int(hdr['NAXIS1'])
    nrows = int(hdr['NAXIS2'])
    with fits.open(path, memmap=False) as hdul:
        loc = hdul.fileinfo(hdu_index)['datLoc']
    raw = np.fromfile(path, dtype='u1', count=row_bytes * nrows, offset=loc).reshape(nrows, row_bytes)
    rep, code = cols[0]
    dt, size = codes[code]
    vals = raw[:, :rep * size].copy().view(dt).astype(np.float64).ravel()
    scale = float(hdr.get('TSCAL1', 1.0))
    zero = float(hdr.get('TZERO1', 0.0))
    return vals * scale + zero


def load_healpix(path):
    from astropy.io import fits
    with fits.open(path, memmap=False) as hdul:
        m = None
        for i, h in enumerate(hdul):
            hdr = h.header
            if hdr.get('NAXIS', 0) == 0:
                continue
            try:
                d = h.data
                if d is None:
                    continue
                m = (np.asarray(d.field(0), dtype=np.float64) if hasattr(d, 'field')
                     else np.asarray(d, dtype=np.float64)).ravel()
            except Exception as e:
                print(f"  note: astropy could not read HDU {i} ({e}); reading the table directly")
                m = _raw_table_column(path, i, hdr)
            break
        if m is None:
            raise ValueError(f"{path}: no data")
        ordering = str(hdr.get('ORDERING', 'RING')).strip().upper()
        coords = str(hdr.get('COORDSYS', 'G')).strip().upper()
    nside = int(round(math.sqrt(m.size / 12.0)))
    if 12 * nside * nside != m.size:
        raise ValueError(f"{path}: {m.size} values is not a HEALPix map")
    if coords and coords[0] not in ('G',):
        print(f"  warning: {os.path.basename(path)} says COORDSYS={coords}; treated as Galactic")
    m[(m < -1e30) | (m == -32768) | ~np.isfinite(m)] = np.nan
    return m, nside, ordering.startswith('NEST')


def sample_map(hmap, radec_deg):
    m, nside, nested = hmap
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    ra, dec = radec_deg
    g = SkyCoord(ra=ra.ravel() * u.deg, dec=dec.ravel() * u.deg, frame='icrs').galactic
    theta = 0.5 * np.pi - g.b.radian
    phi = g.l.radian
    pix = ang2pix_nest(nside, theta, phi) if nested else ang2pix_ring(nside, theta, phi)
    return m[pix].reshape(ra.shape)


# ----------------------------------------------------------------------------- fields
def origin_wcs(ra, dec):
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [ORIGIN_W / 2 + 0.5, ORIGIN_H / 2 + 0.5]
    w.wcs.cdelt = [ORIGIN_SCALE, ORIGIN_SCALE]    # Origin FITS: RA increases with +x
    return w, (ORIGIN_H, ORIGIN_W)


def block_map(hmap, wcs, shape):
    """The map at block centres, smoothed by about half a map pixel (nearest-pixel lookup)."""
    from scipy import ndimage
    H, W = shape
    nby, nbx = H // BLOCK, W // BLOCK
    yc = (np.arange(nby) + 0.5) * BLOCK - 0.5
    xc = (np.arange(nbx) + 0.5) * BLOCK - 0.5
    X, Y = np.meshgrid(xc, yc)
    ra, dec = wcs.all_pix2world(X, Y, 0)
    v = sample_map(hmap, (np.asarray(ra), np.asarray(dec)))
    nside = hmap[1]
    map_px_deg = math.sqrt(4 * math.pi / (12 * nside * nside)) * 180 / math.pi
    try:
        from astropy.wcs.utils import proj_plane_pixel_scales
        scale = float(np.mean(np.abs(proj_plane_pixel_scales(wcs.celestial))))
    except Exception:
        scale = ORIGIN_SCALE
    sig = 0.45 * map_px_deg / scale / BLOCK
    if np.isnan(v).any():
        v = np.where(np.isnan(v), np.nanmedian(v), v)
    return ndimage.gaussian_filter(v, sig, mode='nearest')


def quad_design(nby, nbx):
    yy, xx = np.mgrid[0:nby, 0:nbx]
    yy = (yy / nby - 0.5).ravel()
    xx = (xx / nbx - 0.5).ravel()
    return np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], axis=1)


def residual(P, y):
    return y - P @ np.linalg.lstsq(P, y, rcond=None)[0]


def independent_share(Mb):
    h = Mb.ravel()
    P = quad_design(*Mb.shape)
    r = residual(P, h)
    return float(np.std(r) / (np.std(h) + 1e-12)), r


def rank_corr(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def robust_fit(A, y):
    w = np.ones_like(y)
    co = np.zeros(A.shape[1])
    for _ in range(10):
        sw = np.sqrt(w)
        co = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        r = y - A @ co
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        u = r / (4.685 * s)
        w = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
    return co


def block_medians(a):
    nby, nbx = a.shape[0] // BLOCK, a.shape[1] // BLOCK
    v = a[:nby * BLOCK, :nbx * BLOCK].reshape(nby, BLOCK, nbx, BLOCK)
    return np.nanmedian(v[:, ::2, :, ::2].transpose(0, 2, 1, 3).reshape(nby, nbx, -1), axis=2)


# ----------------------------------------------------------------------------- report
def map_line(name, Mb, unit):
    lo, hi = np.percentile(Mb, [5, 95])
    ind, _ = independent_share(Mb)
    if hi - lo <= 1e-4 * max(1.0, abs(float(np.median(Mb)))):
        verdict = "no structure"
    else:
        verdict = "usable" if ind >= MIN_INDEPENDENT else "too close to a quadratic"
    return f"    {name:<8} {lo:9.2f} to {hi:9.2f} {unit:<7} non-quadratic share {ind:4.2f}  ({verdict})"


def check_field(label, wcs, shape, dust, halpha):
    print(f"\n{label}")
    Db = block_map(dust, wcs, shape)
    print(map_line("dust", Db, "MJy/sr"))
    if halpha is not None:
        Hb = block_map(halpha, wcs, shape)
        print(map_line("H-alpha", Hb, "R"))
        _, dr = independent_share(Db)
        _, hr = independent_share(Hb)
        print(f"    dust vs H-alpha, quadratic removed: rank correlation {rank_corr(dr, hr):+.2f}"
              "  (near +1: the dust map adds little the H-alpha map lacks)")
        return Db, Hb
    return Db, None


def check_stack(path, dust, halpha):
    from astropy.io import fits
    from astropy.wcs import WCS
    with fits.open(path, memmap=True) as hdul:
        hdu = next(h for h in hdul if h.data is not None and h.data.ndim >= 2)
        data = np.asarray(hdu.data, dtype=np.float64)
        hdr = hdu.header
    if data.ndim == 3 and data.shape[0] in (3, 4):
        data = np.moveaxis(data, 0, -1)[..., :3]
    if data.ndim == 2:
        data = data[..., None]
    w = WCS(hdr).celestial
    if not w.has_celestial:
        print(f"\n{os.path.basename(path)}: no celestial WCS, skipped")
        return
    shape = data.shape[:2]
    Db, Hb = check_field(f"{os.path.basename(path)}  ({shape[1]} x {shape[0]} px)", w, shape, dust, halpha)
    nby, nbx = Db.shape
    P = quad_design(nby, nbx)
    _, d_res = independent_share(Db)
    if Hb is not None and np.ptp(Hb) <= 1e-4 * max(1.0, abs(float(np.median(Hb)))):
        Hb = None          # no H-alpha structure: leave it out of the fit
    h_res = independent_share(Hb)[1] if Hb is not None else None
    names = "RGB" if data.shape[2] == 3 else "L"
    for c in range(data.shape[2]):
        y = block_medians(data[:, :, c]).ravel()
        ok = np.isfinite(y)
        if ok.sum() < 30:
            continue
        y_res = residual(P[ok], y[ok])
        parts = [f"dust corr {rank_corr(y_res, d_res[ok]):+.2f}"]
        cols = [Db.ravel()]
        if h_res is not None:
            parts.append(f"H-alpha corr {rank_corr(y_res, h_res[ok]):+.2f}")
            cols.append(Hb.ravel())
        co = robust_fit(np.column_stack(cols + [P])[ok], y[ok])
        sc = f"joint scales dust {co[0]:.3g}" + (f", H-alpha {co[1]:.3g}" if h_res is not None else "")
        print(f"    {names[c]}: " + ", ".join(parts) + f"; {sc}")
    print(f"    (halpha_reference needs red correlation >= {MIN_PARTIAL_CORR:.2f} and a positive scale)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('--dust-map', required=True, help='HEALPix dust map (IRIS 100 um or Planck)')
    ap.add_argument('--halpha-map', help="OriginStack's Finkbeiner H-alpha map (optional)")
    ap.add_argument('--stack', nargs='*', default=[], help='linear stack FITS with WCS (mode B)')
    args = ap.parse_args(argv)
    print(f"Reading {args.dust_map} ...")
    dust = load_healpix(args.dust_map)
    halpha = None
    hpath = args.halpha_map or os.environ.get('ORIGINSTACK_HALPHA_MAP')
    if hpath:
        halpha = load_healpix(hpath)
    if args.stack:
        for p in args.stack:
            check_stack(p, dust, halpha)
    else:
        print(f"Origin-sized fields ({ORIGIN_W} x {ORIGIN_H} px, 1.48\"/px), {BLOCK} px blocks; "
              f"a map is usable when its non-quadratic share is >= {MIN_INDEPENDENT}")
        for name, ra, dec in FIELDS:
            w, shape = origin_wcs(ra, dec)
            check_field(f"{name}  RA {ra:.2f}  Dec {dec:+.2f}", w, shape, dust, halpha)
    return 0


if __name__ == '__main__':
    sys.exit(main())
