"""Scratch: dump what a local dust-map check of two raw subs needs, as base64 in the log.

For each field centre (public target coordinates only, no image data): the HEALPix pixels
of the IRIS 100 um and Finkbeiner H-alpha maps within RADIUS deg, and the star-index tiles
the local solver needs. The image work happens elsewhere.
"""
import base64
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), '.github', 'scratch'))
import check_dust_reference as cdr  # noqa: E402

from src import local_solve  # noqa: E402

FIELDS = {"pleiades": (56.7588, 24.1249), "flaming": (79.1142, 34.3608)}
RADIUS = 1.6


def pix_within(hmap, ra, dec):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    m, nside, nested = hmap
    step = 0.4 * np.sqrt(4 * np.pi / m.size) * 180 / np.pi
    g = np.arange(-RADIUS, RADIUS + step, step)
    dd, rr = np.meshgrid(dec + g, ra + g / np.cos(np.radians(dec)))
    c = SkyCoord(ra=rr.ravel() * u.deg, dec=dd.ravel() * u.deg).galactic
    theta, phi = 0.5 * np.pi - c.b.radian, c.l.radian
    pix = cdr.ang2pix_nest(nside, theta, phi) if nested else cdr.ang2pix_ring(nside, theta, phi)
    pix = np.unique(pix)
    return pix.astype(np.int64), m[pix].astype(np.float32)


def main():
    out = {}
    maps = {}
    for key, path in (("dust", "maps/iris100.fits"), ("ha", "maps/halpha.fits")):
        if os.path.exists(path) and os.path.getsize(path) > 0:
            maps[key] = cdr.load_healpix(path)
            out[f"{key}_meta"] = np.array([maps[key][1], int(maps[key][2])])
    for name, (ra, dec) in FIELDS.items():
        for key, hm in maps.items():
            p, v = pix_within(hm, ra, dec)
            out[f"{name}_{key}_pix"], out[f"{name}_{key}_val"] = p, v
            print(name, key, len(p), "pixels", np.nanpercentile(v, [5, 50, 95]))
        root = "index"
        tiles = local_solve.tiles_for_cone(ra, dec, 1.2)
        print(name, "tiles", tiles, local_solve.build_index(tiles, root=root))
        for b, r in tiles:
            t = local_solve.load_tile(b, r, root)
            if t is not None:
                out[f"tile_b{b:02d}_r{r:03d}"] = t
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    s = base64.b64encode(buf.getvalue()).decode()
    print("PAYLOAD_LEN", len(s))
    for i in range(0, len(s), 4000):
        print("PAYLOAD", i // 4000, s[i:i + 4000])
    print("PAYLOAD_END")


if __name__ == "__main__":
    main()
