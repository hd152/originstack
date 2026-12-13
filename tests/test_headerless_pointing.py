"""Frames without pointing or exposure keywords (Vaonis Stellina): the target from a
compact-dated folder name, its position from CDS Sesame, the instrument's plate scale,
and the exposure in milliseconds. No network: Sesame is mocked."""
import pytest

from src import local_solve, net_query, target_inference
from src.frame_discovery import _backfill_exposure

SESAME_IC4756 = """# IC4756	#Q1973978
#=Sca=Simbad (CfA, via client/server):    1    60ms
%@ @2671846
%C.0 OpC
%J 279.64916667 +5.43500000 = 18 38 35.8    +05 26 06
%I.0 IC 4756
%I IC 4756
"""
SESAME_NONE = "# notanobject123\n#! *** NNNothing found *** \n"
STELLINA = {'INSTRUME': 'stellina-7ba7ce', 'NAXIS1': 3072, 'NAXIS2': 2080,
            'EXPOSURE': 10000, 'BAYERPAT': 'RGGB'}


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    monkeypatch.setattr(target_inference, '_SESAME_CACHE', {})


def test_parse_sesame():
    r = net_query.parse_sesame(SESAME_IC4756)
    assert r == {'otype': 'OpC', 'main_id': 'IC 4756', 'ra': pytest.approx(279.64916667),
                 'dec': pytest.approx(5.435)}
    assert net_query.parse_sesame(SESAME_NONE) is None
    # the main identifier's doubled space collapses ('NGC  2246')
    assert net_query.parse_sesame('%I.0 NGC  2246\n%J 97.66 +4.98 = x\n')['main_id'] == 'NGC 2246'


@pytest.mark.parametrize('folder, label', [
    ('IC4756-20220715', 'IC4756'),
    ('NGC_7000_20230101T221500', 'NGC 7000'),
    ('Black_Eye_Galaxy_2026-03-14_21-20-36', 'Black Eye Galaxy'),
    ('M101 2024', 'M101 2024'),                  # a year alone is not a date stamp
    ('Sh2-132', 'Sh2 132'),
    ('RosetteNebula', 'Rosette Nebula'),         # one camel-case word is split
    ('NGC2246', 'NGC2246'),
    ('Rosette_NGC2246', 'Rosette NGC2246'),      # several words are left as they are
])
def test_compact_date_suffix_is_stripped(folder, label):
    assert target_inference._folder_to_label(folder) == label


def test_folder_name_resolves_through_sesame_when_simbad_does_not(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(net_query, 'simbad_name_lookup', lambda name: None)   # TAP down

    def fake(name, timeout=20.0):
        calls.append(name)
        return net_query.parse_sesame(SESAME_IC4756 if name == 'IC4756' else SESAME_NONE)
    monkeypatch.setattr(net_query, 'sesame_lookup', fake)
    d = tmp_path / 'IC4756-20220715'
    d.mkdir()
    name, ttype, _conf, src = target_inference.infer_target_from_metadata(str(d), [])
    assert (name, ttype, src) == ('IC 4756', 'star_field', 'simbad')
    assert target_inference.target_position('IC4756') == (pytest.approx(279.649), pytest.approx(5.435))
    assert calls.count('IC4756') == 1             # cached per name
    assert target_inference.target_position(None) is None
    assert target_inference.target_position('unknown') is None


def test_instrument_scale_and_header_hint():
    assert local_solve.instrument_scale(STELLINA) == pytest.approx(1.2376, abs=1e-3)
    assert local_solve.instrument_scale({'INSTRUME': 'ZWO ASI2600MC'}) is None
    assert local_solve.hint_from_header(STELLINA, (2080, 3072)) is None      # no position
    hint = local_solve.hint_from_header({**STELLINA, 'RA': 279.6, 'DEC': 5.4}, (2080, 3072))
    assert hint.scale == pytest.approx(1.2376, abs=1e-3)


def test_target_solve_hint(monkeypatch):
    from types import SimpleNamespace

    from src.pipeline import _target_solve_hint
    monkeypatch.setattr(target_inference, 'target_position', lambda name: (279.65, 5.435))
    hint = _target_solve_hint(STELLINA, SimpleNamespace(_inferred_target='IC 4756'))
    assert (hint.ra, hint.dec) == (279.65, 5.435)
    assert hint.scale == pytest.approx(1.2376, abs=1e-3)
    assert 0.5 < hint.search_radius < 1.0       # most of the 1.06 deg field width
    assert _target_solve_hint(STELLINA, SimpleNamespace(_inferred_target=None)) is None
    # an unknown instrument (a DSLR on a telescope): the position alone, the scale is searched
    other = _target_solve_hint({'INSTRUME': 'Canon EOS 40D'}, SimpleNamespace(_inferred_target='IC 4756'))
    assert (other.ra, other.dec, other.scale, other.search_radius) == (279.65, 5.435, None, 0.0)


def test_scale_search_dispatch(monkeypatch):
    """Without a scale the first-sub solve searches it and says what it found."""
    from types import SimpleNamespace

    import numpy as np

    import src.io_fits as io_fits
    from src.models import FrameInfo
    from src.pipeline import _solve_first_sub
    monkeypatch.setattr(target_inference, 'target_position', lambda name: (98.11, 4.79))
    monkeypatch.setattr(io_fits, 'load_frame', lambda path: (np.zeros((64, 64), np.float32), {}))
    seen = {}

    def fake_search(data, ra, dec, **kw):
        seen['pos'] = (ra, dec)
        s = 2.72 / 3600.0
        return {'CD1_1': (0.0, ''), 'CD1_2': (-s, ''), 'CD2_1': (s, ''), 'CD2_2': (0.0, '')}
    monkeypatch.setattr(local_solve, 'solve_raw_frame_scale_search', fake_search)
    monkeypatch.setattr(local_solve, 'solve_raw_frame',
                        lambda *a, **k: pytest.fail('the fixed-scale solve needs a scale'))
    cards = _solve_first_sub(FrameInfo('x.cr2', 'light', {'INSTRUME': 'Canon EOS 40D'}),
                             SimpleNamespace(_inferred_target='Rosette Nebula'))
    assert seen['pos'] == (98.11, 4.79)
    assert cards['_HINT'] == "Rosette Nebula's position (plate scale found: 2.72\"/px)"


def test_exposure_backfill():
    h = dict(STELLINA)
    _backfill_exposure(h)
    assert h['EXPTIME'] == 10.0                 # Stellina: milliseconds
    h = {'EXPOSURE': 30.0}
    _backfill_exposure(h)
    assert h['EXPTIME'] == 30.0                 # elsewhere: seconds
    h = {'EXPOSURE': 10000, 'EXPTIME': 5.0, 'INSTRUME': 'stellina-1'}
    _backfill_exposure(h)
    assert h['EXPTIME'] == 5.0                  # EXPTIME wins
    h = {'EXPOSURE': 'n/a'}
    _backfill_exposure(h)
    assert 'EXPTIME' not in h
