"""Asteroid positions to the Minor Planet Center: the observatory-code request over several
sessions (src.mpc_report), what the field check hands it, and the desktop guide."""
import argparse
import json
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pytest

from src import field_check as fc
from src import mpc_report as mr

TEL = {'design': 'Schmidt', 'aperture_m': 0.15, 'f_ratio': 2.2, 'detector': 'CMOS'}
SITE = 'Long. 74 00 44.4 W, Lat. 40 42 44.4 N, Alt. 12m, Google Maps'


def _obs(t0, n=3, step_min=20.0, mag=17.2):
    return [{'time': (t0 + timedelta(minutes=step_min * i)).isoformat(), 'ra': 30.0 + 0.001 * i,
             'dec': 12.0, 'rms_arcsec': 0.4, 'mag': mag, 'rms_mag': 0.07, 'exp_s': 300.0}
            for i in range(n)]


def _session(folder, name, movers, telescope=TEL, times_ok=True):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(str(folder), name + mr.SUFFIX)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump({'telescope': telescope, 'mpc_times_ok': times_ok, 'movers': movers}, fh)
    return path


def _mover(number='4179', obs=(), cls='NEA>Apollo', v=17.0, designation=None):
    return {'number': number, 'designation': designation, 'identified': f'{number} X', 'class': cls,
            'v_mag': v, 'observations': list(obs)}


N1, N2 = datetime(2026, 11, 2, 23, 30), datetime(2026, 11, 5, 21, 0)


def _states(folder):
    return {p.number or p.name: p.state for p in mr.progress(mr.collect(str(folder)))}


def test_names_and_codes():
    for good in ('J. Smith', 'J. R. R. Tolkien', 'J.-P. Müller', 'A. van der Berg'):
        assert mr.valid_name(good), good
    for bad in ('', 'John Smith', 'J.Smith', 'J.M. Jarre', 'J. ', 'J. Smith|x', 'J. Smith\n# x'):
        assert not mr.valid_name(bad), bad
    assert mr.valid_code('K88') and mr.valid_code(' g37 ')
    assert not any(map(mr.valid_code, ('', 'XXX', 'xxx', 'K8', 'K-8', 'ABCDE')))


def test_site_from_what_a_map_copies():
    lat, lon = mr.parse_site('40.712345, -74.012345')
    assert (lat, lon) == (40.712345, -74.012345)
    lat, lon = mr.parse_site('40°42\'44.4"N 74°00\'44.4"W')
    assert lat == pytest.approx(40.712333, abs=1e-6) and lon == pytest.approx(-74.012333, abs=1e-6)
    assert mr.parse_site('33 51 25.1 S, 288 52 17.8 E')[1] == pytest.approx(-71.128389, abs=1e-6)
    for bad in ('', '40.7, -74.0', '40°42\'44"N 74°00\'44"W', '95.123456, 10.123456',
                '40°42\'44.4"N 41°42\'44.4"N', '40°72\'44.4"N 74°00\'44.4"W', 'New York'):
        assert mr.parse_site(bad) is None, bad
    assert mr.site_line(40.712345, -74.012345, 12, 'Google Maps') == SITE
    # 59.99" goes over to the next minute, never "60.0"
    assert 'Lat. 13 00 00.0 S' in mr.site_line(-12.999999, 1.0, 0, 'GPS')


def test_progress_says_what_each_asteroid_lacks(tmp_path):
    _session(tmp_path / 'a', 's1', [
        _mover('1', _obs(N1)), _mover('2', _obs(N1)), _mover('3', _obs(N1, 2)),
        _mover('4', _obs(N1), cls='MB>Outer'), _mover('5', _obs(N1), v=15.9),
        _mover('6', _obs(N1, mag=15.8)), _mover('7', _obs(N1, mag=None)),
        _mover(None, _obs(N1), designation='2024 RT202'), _mover('8', _obs(N1), cls='Comet')])
    _session(tmp_path / 'b', 's2', [_mover('1', _obs(N2)), _mover('7', _obs(N2, mag=None))])
    st = _states(tmp_path)
    assert st == {'1': 'ready', '2': 'nights', '3': 'positions', '4': 'not_nea', '5': 'bright',
                  '6': 'bright', '7': 'magnitude', '8': 'not_nea', 'None X': 'unnumbered'}
    assert mr.progress(mr.collect(str(tmp_path)))[0].number == '1'       # ready first


def test_a_night_runs_over_midnight_and_a_session_stacked_twice_counts_once(tmp_path):
    _session(tmp_path, 'first', [_mover('1', _obs(N1, 3, 30))])          # 23:30 to 00:30
    _session(tmp_path, 'again', [_mover('1', _obs(N1 + timedelta(minutes=1), 3, 30))])
    p, = mr.progress(mr.collect(str(tmp_path)))
    assert p.state == 'nights' and [len(n) for n in p.nights] == [3]


def test_five_positions_a_night_at_most_with_a_magnitude(tmp_path):
    late = _obs(N1 + timedelta(hours=3), 3, mag=None)
    late[1]['mag'] = 17.0
    _session(tmp_path, 'a', [_mover('1', _obs(N1, 3, mag=None))])
    _session(tmp_path, 'b', [_mover('1', late)])
    night, = mr.progress(mr.collect(str(tmp_path)))[0].nights
    assert len(night) == 5 and sum(o['mag'] is not None for o in night) == 1
    times = [o['time'] for o in night]
    assert times == sorted(set(times))


def test_unusable_results_are_left_out(tmp_path):
    _session(tmp_path, 'dwarf', [_mover('1', _obs(N1))], times_ok=False)
    _session(tmp_path / 'x_checkpoint', 's', [_mover('1', _obs(N1))])
    (tmp_path / ('bad' + mr.SUFFIX)).write_text('{', encoding='utf-8')
    (tmp_path / ('list' + mr.SUFFIX)).write_text('[]', encoding='utf-8')
    (tmp_path / ('old' + mr.SUFFIX)).write_text('{"movers": [{"number": "1"}]}', encoding='utf-8')
    assert mr.collect(str(tmp_path)) == []


def _ten(folder, n=10):
    _session(folder / 'n1', 's', [_mover(str(100 + i), _obs(N1)) for i in range(n)]
             + [_mover('4', _obs(N1), cls='MB>Outer')])
    _session(folder / 'n2', 's', [_mover(str(100 + i), _obs(N2, 4)) for i in range(n)])


def test_the_request_holds_only_what_counts(tmp_path):
    _ten(tmp_path)
    _session(tmp_path / 'other', 's', [_mover('999', _obs(N1))], telescope=dict(TEL, aperture_m=0.05))
    sessions = mr.one_telescope(mr.collect(str(tmp_path)))
    path = tmp_path / 'request.psv'
    assert mr.write_request(str(path), sessions, 'J. Smith', SITE) == 10
    lines = path.read_text(encoding='utf-8').splitlines()
    assert '! mpcCode XXX' in lines and f'! line {SITE}' in lines and '! aperture 0.15' in lines
    assert not any('observatory-code request' in ln for ln in lines)     # the hint is not sent
    assert all(len(ln) <= 107 for ln in lines if ln.startswith('! line '))
    rows = [[c.strip() for c in ln.split('|')] for ln in lines if re.match(r'\d+ *\|', ln)]
    assert len(rows) == 10 * (3 + 4) and {r[0] for r in rows} == {str(100 + i) for i in range(10)}
    per_tracklet = {}
    for r in rows:
        per_tracklet.setdefault(r[2], set()).add((r[0], r[5][:10]))
    assert len(per_tracklet) == 20 and all(len(k) <= 8 for k in per_tracklet)
    assert len({(r[0], r[5]) for r in rows}) == len(rows)                # no time twice


def test_no_request_the_mpc_would_turn_down(tmp_path):
    _ten(tmp_path, 9)
    sessions = mr.collect(str(tmp_path))
    path = tmp_path / 'request.psv'
    with pytest.raises(ValueError, match='9 of 10'):
        mr.write_request(str(path), sessions, 'J. Smith', SITE)
    with pytest.raises(ValueError):
        mr.write_request(str(path), [], 'J. Smith', SITE)
    assert not path.exists()


# ── what the field check writes ───────────────────────────────────────

def _check(tmp_path, monkeypatch, n_segments=3, model='Origin178'):
    from tests.test_field_check import _segment, _synthetic_field
    img, hdr, _, final, *_ = _synthetic_field(monkeypatch)
    track = {'x0': 300.0, 'y0': 80.0, 'speed_px_per_min': 1.0, 'n_frames': 36, 'rms_px': 0.3}
    segs = [_segment(t=2.0 + 10 * i, x=290.0 + 10 * i, y=80.0) for i in range(n_segments)]
    args = argparse.Namespace(
        _halves=None, _session_info=None, _inferred_target='Test field', _halves_core=(0, 0),
        _moving_result={'result': {'tracks': [track]}, 't0_utc': '2026-11-02T21:00:00',
                        'segments': [segs]},
        _camera={'model': model}, mpc_code='K88', mpc_observer='J. Smith')
    return fc.run_field_check(np.asarray(img), hdr, args, str(tmp_path / 'stack.fits'), final)


def test_the_field_check_result_feeds_the_request(tmp_path, monkeypatch):
    _check(tmp_path, monkeypatch)
    s, = mr.collect(str(tmp_path))
    assert s.telescope['design'] == 'Schmidt' and len(s.movers[0]['observations']) == 3
    assert s.movers[0]['observations'][0]['time'] == datetime(2026, 11, 2, 21, 2, 5)
    assert {'class', 'v_mag', 'number', 'designation'} <= set(s.movers[0])


def test_a_single_position_is_never_reported(tmp_path, monkeypatch):
    res = _check(tmp_path, monkeypatch, n_segments=1)
    assert not (tmp_path / 'stack_mpc_ades.psv').exists()
    assert any('single position' in n for n in res['notes'])


def test_no_report_from_dwarf_times(tmp_path, monkeypatch):
    res = _check(tmp_path, monkeypatch, model='DWARFminiTele')
    assert not (tmp_path / 'stack_mpc_ades.psv').exists()
    assert any('UTC' in n for n in res['notes'])
    assert mr.collect(str(tmp_path)) == []


# ── Qt ────────────────────────────────────────────────────────────────

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


@pytest.fixture(scope='module')
def qapp():
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def _dialog(qapp, model=None):
    from src.qt_app.form_model import FormModel
    from src.qt_app.mpc_dialog import MpcDialog
    return MpcDialog(model or FormModel())


def _scan(qapp, dlg, folder):
    import time
    dlg.folder.setText(str(folder))
    dlg.scan()
    end = time.monotonic() + 10
    while not dlg.rows and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)


def test_guide_sets_up_the_field_check(qapp):
    from src.qt_app.form_model import FormModel
    model = FormModel()
    dlg = _dialog(qapp, model)
    assert not dlg.apply_btn.isEnabled()
    dlg.observer.setText('John Smith')
    assert not dlg.apply_btn.isEnabled() and dlg.hint.text()
    dlg.observer.setText('J. Smith')
    assert dlg.apply_btn.isEnabled()                 # without a code: the request route
    dlg.has_code.setChecked(True)
    assert not dlg.apply_btn.isEnabled() and dlg.request_page.isHidden()
    dlg.code.setText('k88')
    dlg.apply_btn.click()
    form = model.read_form()
    assert model.app_mode == 'science' and form['field_check'] is True
    assert form['mpc_observer'] == 'J. Smith' and form['mpc_code'] == 'K88'
    again = _dialog(qapp)                            # and it is remembered
    assert again.observer.text() == 'J. Smith' and again.has_code.isChecked()
    again.reject()


def test_guide_counts_and_writes_the_request(qapp, tmp_path):
    from src.qt_app.mpc_dialog import STATES
    _ten(tmp_path)
    dlg = _dialog(qapp)
    _scan(qapp, dlg, tmp_path)
    assert dlg.ready() == 10 and dlg.table.rowCount() == 11
    assert {p.state for p in dlg.rows} <= set(STATES)
    dlg.observer.setText('J. Smith')
    assert not dlg.save_btn.isEnabled()              # no site yet
    dlg.site.setText('40.712345, -74.012345')
    assert not dlg.save_btn.isEnabled()              # a height nobody typed is not sent as 0 m
    dlg.altitude.setText('12')
    assert dlg.save_btn.isEnabled()
    dlg.source.setCurrentText('Google Maps')
    dlg.write_request(str(tmp_path / 'r.psv'))
    assert f'! line {SITE}\n' in (tmp_path / 'r.psv').read_text(encoding='utf-8')
    dlg.reject()


def test_setup_form_offers_the_guide_with_the_field_check(qapp):
    from src.qt_app.form_model import FormModel
    from src.qt_app.setup_form import SetupForm
    form = SetupForm(FormModel())
    form.model.set_app_mode('science')
    assert form.mpc_guide.isHidden()
    form.model.toggle_science('changes')
    assert not form.mpc_guide.isHidden()
