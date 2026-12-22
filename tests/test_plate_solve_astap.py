"""--plate-solver astap: the arguments ASTAP is given, what is read back, and that a failure
never sends the image anywhere. The .wcs/.ini contents are ASTAP CLI-2026.03.05's own, for an
Origin stack of M33 (2026-12-22)."""
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from src import plate_solve as ps

LUM = np.zeros((2025, 2992), np.float32)
SCALE = 2.4 / 1000 / 335 * 206264.806
WCS_CARDS = {
    'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN', 'CUNIT1': 'deg', 'EQUINOX': 2000.0,
    'CRPIX1': 1496.5, 'CRPIX2': 1013.0, 'CRVAL1': 23.50535561339, 'CRVAL2': 30.64675829274,
    'CDELT1': 4.101034470951e-4, 'CDELT2': 4.100537263171e-4,
    'CROTA1': 5.735512526815, 'CROTA2': 5.734628536876,
    'CD1_1': 4.080503951770e-4, 'CD1_2': -4.098429351772e-5,
    'CD2_1': 4.097302973696e-5, 'CD2_2': 4.080015555126e-4}


class FakeAstap:
    """Stands in for the binary: records the command, writes what ASTAP would."""

    def __init__(self, solves=True, ini='', stdout='', exc=None):
        self.solves, self.ini, self.stdout, self.exc = solves, ini, stdout, exc
        self.opts = {}

    def __call__(self, cmd, **kw):
        if self.exc:
            raise self.exc
        it = iter(cmd[1:])
        for a in it:
            assert a.startswith('-'), cmd
            self.opts[a] = None if a in ('-wcs', '-update', '-log') else next(it)
        stem = self.opts['-f'][:-len('.fits')]
        assert fits.getdata(self.opts['-f']).shape == LUM.shape
        if self.ini:
            with open(stem + '.ini', 'w') as fh:
                fh.write(self.ini)
        if self.solves:
            h = fits.Header()
            for k, v in WCS_CARDS.items():
                h[k] = v
            fits.PrimaryHDU(header=h).writeto(stem + '.wcs')
        return SimpleNamespace(returncode=0, stdout=self.stdout, stderr='')


@pytest.fixture
def no_network(monkeypatch):
    def _refuse(*a, **k):
        raise AssertionError('the image or its position went online')
    for name in ('astrometry_net_login', 'astrometry_net_upload'):
        monkeypatch.setattr(ps.net_query, name, _refuse)
    monkeypatch.setattr(ps, '_try_simbad_identification', lambda *a, **k: None)
    monkeypatch.setenv('ASTROMETRY_API_KEY', 'key')


def _run(monkeypatch, fake, header):
    monkeypatch.setattr(ps.subprocess, 'run', fake)
    return ps._solve_astap(LUM, header, astap_path='astap_cli')


def _header(**kw):
    h = fits.Header()
    for k, v in {'FOCALLEN': 335.0, 'XPIXSZ': 2.4, **kw}.items():
        h[k] = v
    return h


@pytest.mark.parametrize('pointing', [
    {'OBJCTRA': '01 33 51', 'OBJCTDEC': '+30 39 36'},
    {'OBJCTRA': '01:33:51', 'OBJCTDEC': '30:39:36'},
    {'RA': 23.4625, 'DEC': 30.66},
])
def test_units_of_the_arguments(monkeypatch, pointing):
    fake = FakeAstap()
    assert _run(monkeypatch, fake, _header(**pointing))
    o = fake.opts
    assert float(o['-ra']) == pytest.approx(23.4625 / 15, abs=1e-4)            # hours
    assert float(o['-spd']) == pytest.approx(120.66, abs=1e-3)                 # from the south pole
    assert float(o['-fov']) == pytest.approx(2025 * SCALE / 3600, abs=1e-3)    # image height, deg
    assert '-wcs' in o and not {'-s', '-t'} & set(o)                           # not a pixel scale


def test_southern_pointing(monkeypatch):
    fake = FakeAstap()
    _run(monkeypatch, fake, _header(OBJCTRA='05 38 42', OBJCTDEC='-00 30 00'))
    assert float(fake.opts['-spd']) == pytest.approx(89.5, abs=1e-3)


def test_existing_wcs_gives_the_image_centre(monkeypatch):
    fake = FakeAstap()
    h = _header(**{k: v for k, v in WCS_CARDS.items() if k[:5] not in ('CDELT', 'CROTA')})
    h['CRPIX1'], h['CRPIX2'] = 1.0, 1.0                     # the reference pixel in a corner
    centre = WCS(h, naxis=2).pixel_to_world((2992 - 1) / 2, (2025 - 1) / 2)
    _run(monkeypatch, fake, h)
    assert float(fake.opts['-ra']) == pytest.approx(centre.ra.hour, abs=1e-4)
    assert float(fake.opts['-spd']) == pytest.approx(centre.dec.deg + 90, abs=1e-3)


def test_nothing_known_searches_the_whole_sky(monkeypatch):
    fake = FakeAstap()
    assert _run(monkeypatch, fake, fits.Header())
    assert fake.opts['-r'] == '180' and fake.opts['-fov'] == '0'
    assert '-ra' not in fake.opts and '-spd' not in fake.opts


def test_solution_replaces_the_old_one(monkeypatch):
    h = _header(RA=23.46, DEC=30.66, CDELT1=1.0, CROTA2=45.0, PC1_1=0.5, WCSORIG='info.json',
                PLTNSTAR=12, CRVAL1=1.0)
    assert _run(monkeypatch, FakeAstap(), h)
    got = WCS(h, naxis=2)
    sky = got.pixel_to_world(1495.5, 1012.0)
    assert (sky.ra.deg, sky.dec.deg) == pytest.approx((23.50535561, 30.64675829), abs=1e-7)
    assert got.wcs.cd == pytest.approx(np.array([[WCS_CARDS['CD1_1'], WCS_CARDS['CD1_2']],
                                                 [WCS_CARDS['CD2_1'], WCS_CARDS['CD2_2']]]))
    for k in ('CDELT1', 'CROTA2', 'PC1_1', 'WCSORIG', 'PLTNSTAR'):
        assert k not in h
    assert h['PLTSOLVR'] == 'ASTAP' and h['PLTSOLVD'] is True


@pytest.mark.parametrize('fake,want', [
    (FakeAstap(False, ini='PLTSOLVD=F\nERROR=No star database found.\n'), 'No star database found.'),
    (FakeAstap(False, stdout='x\n"1.330" is an invalid integer.\n'), 'invalid integer'),
    (FakeAstap(False), 'no solution (exit code 0)'),
    (FakeAstap(exc=subprocess.TimeoutExpired('astap', 1)), 'timed out'),
    (FakeAstap(exc=FileNotFoundError('gone')), 'could not be started'),
])
def test_a_failure_says_why_without_verbose(monkeypatch, capsys, fake, want):
    h = _header(RA=23.46, DEC=30.66)
    before = h.copy()
    assert not _run(monkeypatch, fake, h)
    assert want in capsys.readouterr().out
    assert h == before


def test_failure_goes_to_the_local_solver_never_online(monkeypatch, no_network, capsys):
    import src.local_solve as ls
    monkeypatch.setattr(ps, '_solve_astap', lambda *a, **k: False)
    tried = []
    monkeypatch.setattr(ls, 'solve_header', lambda *a, **k: tried.append(1) or False)
    h = fits.Header()
    assert not ps.solve_plate(LUM, h, 'o.fits', solver='astap')
    assert tried and h['PLTSOLVD'] is False


def test_missing_binary_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(ps, '_find_astap_binary', lambda: None)
    assert not ps._solve_astap(LUM, fits.Header())
    assert 'ASTAP not found' in capsys.readouterr().out


def test_the_command_line_build_is_preferred(monkeypatch):
    monkeypatch.setattr(ps.shutil, 'which', lambda n: f'/x/{n}' if n in ('astap', 'astap_cli') else None)
    assert ps._find_astap_binary() == '/x/astap_cli'
