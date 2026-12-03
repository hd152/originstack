"""Synthetic instrumental colours of a one-shot-colour sensor from published curves.

Research tool (2026-12, dev-notes/research-2026-12.md). Integrates the stellar template
spectra of Siril's SPCC database (``wb_refs/Star_*.json``, Pickles-style O-M, all luminosity
classes) through the Gaia DR3 BP/RP passbands (SVO filter service, VOTable) and an OSC
sensor's R/G/B curves (``osc_sensors/<sensor>.json``), counting photons. Prints:

* the instrumental colour slopes -2.5 log10(B/R) and -2.5 log10(G/R) per magnitude of
  BP-RP along the dwarf sequence (compare ``camera_profiles/<model>.json`` ``colour``),
* the slope along a CCM89 (R_V 3.1) reddening vector,
* the white-point error of the shipped solar fit (Theil-Sen at BP-RP 0.82) on simulated
  fields of reddened template stars.

The database is GPLv3: ``git clone https://gitlab.com/free-astro/siril-spcc-database``.
Passbands: ``https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=GAIA/GAIA3.Gbp`` (and Grp).

Usage: python tools/synth_sensor_colours.py DB_DIR BP.xml RP.xml [--sensor Sony_IMX178.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

WL = np.arange(330.0, 1050.0, 1.0)  # nm
SOLAR_BP_RP = 0.82
_TRAPZ = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def load_curves(path):
    """[(channel or name, curve on WL)] from one SPCC database JSON file."""
    d = json.load(open(path))
    out = []
    for it in (d if isinstance(d, list) else [d]):
        w = np.asarray(it['wavelength']['value'], float)
        if it['wavelength'].get('units', 'nm').lower().startswith('ang'):
            w = w / 10.0
        v = np.asarray(it['values']['value'], float)
        o = np.argsort(w)
        out.append((it.get('channel', it.get('name')), np.interp(WL, w[o], v[o], left=0.0, right=0.0)))
    return out


def load_svo(path):
    rows = re.findall(r'<TR>\s*<TD>([^<]+)</TD>\s*<TD>([^<]+)</TD>', open(path).read())
    w = np.array([float(a) for a, _ in rows]) / 10.0
    return np.interp(WL, w, np.array([float(b) for _, b in rows]), left=0.0, right=0.0)


def ccm89(wl_nm, rv=3.1):
    """Cardelli, Clayton & Mathis (1989) A(lambda)/A(V), infrared and optical branches."""
    x = 1000.0 / wl_nm
    a = np.zeros_like(x)
    b = np.zeros_like(x)
    ir = x < 1.1
    a[ir], b[ir] = 0.574 * x[ir] ** 1.61, -0.527 * x[ir] ** 1.61
    y = x[~ir] - 1.82
    a[~ir] = np.polyval([0.32999, -0.77530, 0.01979, 0.72085, -0.02427, -0.50447, 0.17699, 1.0], y)
    b[~ir] = np.polyval([-2.09002, 5.30260, -0.62251, -5.38434, 1.07233, 2.28305, 1.41338, 0.0], y)
    return a + b / rv


class Model:
    def __init__(self, db, bp_xml, rp_xml, sensor):
        self.sensor = dict(load_curves(os.path.join(db, 'osc_sensors', sensor)))
        self.bp, self.rp = load_svo(bp_xml), load_svo(rp_xml)
        self.templ = {}
        for f in sorted(os.listdir(os.path.join(db, 'wb_refs'))):
            if f.startswith('Star_'):
                (_, s), = load_curves(os.path.join(db, 'wb_refs', f))
                self.templ[f[5:-5].lower()] = s
        self.a_rel = ccm89(WL)

    def counts(self, spec, band):
        return _TRAPZ(spec * band * WL, WL)

    def colours(self, spec):
        """(BP-RP on the Vega scale via the A0V template, ci_br, ci_gr)."""
        vega = self.templ['a0v']

        def m(band):
            return -2.5 * np.log10(self.counts(spec, band) / self.counts(vega, band))
        r, g, b = (self.counts(spec, self.sensor[c]) for c in ('RED', 'GREEN', 'BLUE'))
        return m(self.bp) - m(self.rp), -2.5 * np.log10(b / r), -2.5 * np.log10(g / r)

    def redden(self, spec, av):
        return spec * 10 ** (-0.4 * av * self.a_rel)


def main():
    from scipy import stats
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('db')
    ap.add_argument('bp_xml')
    ap.add_argument('rp_xml')
    ap.add_argument('--sensor', default='Sony_IMX178.json')
    a = ap.parse_args()
    M = Model(a.db, a.bp_xml, a.rp_xml, a.sensor)
    dw = [k for k in M.templ if k.endswith('v') and not k.endswith('iv')]
    cs = np.array([M.colours(M.templ[k]) for k in dw])
    m = (cs[:, 0] > 0) & (cs[:, 0] < 2.5)
    print(f"{a.sensor}: {m.sum()} dwarf templates, 0 < BP-RP < 2.5")
    print(f"  temperature slopes  B-R {np.polyfit(cs[m, 0], cs[m, 1], 1)[0]:.3f}  "
          f"G-R {np.polyfit(cs[m, 0], cs[m, 2], 1)[0]:.3f}")
    sun = M.colours(M.templ['g2v'])
    print(f"  G2V template: BP-RP {sun[0]:.3f}")
    for k in ('a0v', 'g2v'):
        d = np.subtract(M.colours(M.redden(M.templ[k], 1.0)), M.colours(M.templ[k]))
        print(f"  reddening slopes on {k}: B-R {d[1] / d[0]:.3f}  G-R {d[2] / d[0]:.3f}")
    keys = [k for k in M.templ if (k.endswith('v') and not k.endswith('iv')) or k.endswith('iii')]
    pool = [k for k in keys if 0.45 < M.colours(M.templ[k])[0] < 1.7]
    rng = np.random.default_rng(1)
    for av_mean in (0.0, 0.5, 1.0, 2.0, 3.0):
        errs = []
        for _ in range(40):
            ks = rng.choice(pool, 150)
            av = np.clip(rng.normal(av_mean, 0.3 * max(av_mean, 0.1), 150), 0, None)
            c = np.array([M.colours(M.redden(M.templ[k], x)) for k, x in zip(ks, av)])
            c[:, 1:] += rng.normal(0, 0.05, (150, 2))
            e = []
            for j in (1, 2):
                s, i = stats.theilslopes(c[:, j], c[:, 0])[:2]
                e.append(i + s * SOLAR_BP_RP - sun[j])
            errs.append(e)
        e = np.array(errs)
        print(f"  simulated field A_V {av_mean:.1f}: solar-fit white point error B-R "
              f"{e[:, 0].mean():+.3f} +- {e[:, 0].std():.3f}, G-R {e[:, 1].mean():+.3f} +- {e[:, 1].std():.3f} mag")


if __name__ == '__main__':
    main()
