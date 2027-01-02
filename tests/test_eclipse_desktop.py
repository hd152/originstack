"""Eclipse photos merged from the desktop app: the run manager's side (a process of its own,
progress, cancel, errors) and the window's."""
import io
import os
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import simulate_eclipse as sim  # noqa: E402

from src import eclipse as ec  # noqa: E402
from src.desktop_control import RunManager  # noqa: E402
from src.models import RunCancelled  # noqa: E402
from tests._helpers import wait_until  # noqa: E402


@pytest.fixture(scope='module')
def photos(tmp_path_factory):
    pytest.importorskip('PIL')
    d = tmp_path_factory.mktemp('session') / 'Luxor 2027'
    # one bracket; its first photo shows too little corona to match and goes by the Moon's limb
    sim.write_session(str(d), 45.0, 'jpeg', workers=1, runs=1, shape=(450, 490), only=(1, 2, 3, 4))
    return str(d)


def test_a_run_shows_the_corona_and_what_was_left_out(ui, photos):
    from PIL import Image
    bad = os.path.join(photos, 'test shot.jpg')
    Image.new('RGB', (300, 300)).save(bad)
    rm = RunManager(isolated=True)
    try:
        assert rm.start_eclipse(photos, 'detail', 80)['ok']
        assert not rm.start_eclipse(photos)['ok']            # one run at a time
        assert wait_until(lambda: not rm.is_running())
        snap = ui.snapshot()
        assert rm.status == snap['run_status'] == 'ok', snap['run_error']
        # beside the photos' folder, never among the photos
        assert rm.last_output == os.path.join(os.path.dirname(photos), 'Luxor 2027_corona.fits')
        assert os.path.isfile(rm.last_output)
        assert [n['slug'] for n in snap['named']] == ['corona']
        shown = ui.named_jpeg('corona')
        assert shown[:2] == b'\xff\xd8'
        # the picture on show is the saved one, with the look that was asked for
        saved = Image.open(os.path.splitext(rm.last_output)[0] + '.jpg')
        res = ec.process([photos])
        for name, img in (('saved', saved), ('shown', Image.open(io.BytesIO(shown)))):
            off = {look: np.abs(np.asarray(img).astype(int) - ec.finished_rgb(res, *look)).mean()
                   for look in (('detail', 80), ('streamers', 60), ('detail', 0))}
            assert min(off, key=off.get) == ('detail', 80), (name, off)
        assert snap['summary']['Photos merged'].startswith('4 in 1')
        assert 'test shot.jpg (the file does not hold the exposure time)' in snap['summary']['Left out']
        assert set(snap['phases']) == {1, 2, 3}
        # the star-field stretch editor and Phase 4 switches have nothing to work on
        assert snap['restretch'] is None and not snap['postprocess']
    finally:
        rm.shutdown()
        os.remove(bad)


def test_a_folder_without_totality_fails_with_the_reason(ui, tmp_path):
    from PIL import Image
    for n in 'ab':
        Image.new('RGB', (300, 300)).save(tmp_path / f'{n}.jpg')
    rm = RunManager()
    assert rm.start_eclipse(str(tmp_path))['ok']
    assert wait_until(lambda: not rm.is_running())
    assert rm.status == 'error' and 'fewer than two usable photos' in rm.last_error


def test_cancel_stops_between_photos_and_writes_nothing(ui, photos, monkeypatch):
    rm = RunManager()
    load = ec.load_frame

    def load_then_cancel(*a):
        rm.cancel()
        return load(*a)
    monkeypatch.setattr(ec, 'load_frame', load_then_cancel)
    before = set(os.listdir(os.path.dirname(photos)))
    assert rm.start_eclipse(photos)['ok']
    assert wait_until(lambda: not rm.is_running())
    assert rm.status == 'cancelled'
    assert set(os.listdir(os.path.dirname(photos))) == before


def test_every_stage_can_be_cancelled(photos):
    frames = [ec.load_frame(os.path.join(photos, n)) for n in sorted(os.listdir(photos)) if n.endswith('.jpg')]
    stop = threading.Event()
    used, poses, radius, _out = ec.align(frames, stop)
    stop.set()
    with pytest.raises(RunCancelled):
        ec.align(frames, stop)
    with pytest.raises(RunCancelled):
        ec.merge(used, poses, radius, 2.0, stop)


def test_output_never_replaces_an_earlier_picture(tmp_path):
    folder = tmp_path / 'eclipse'
    folder.mkdir()
    assert ec.default_output(str(folder)) == str(tmp_path / 'eclipse_corona.fits')
    (tmp_path / 'eclipse_corona.fits').write_bytes(b'')
    (tmp_path / 'eclipse_corona_2.jpg').write_bytes(b'')
    assert ec.default_output(str(folder)) == str(tmp_path / 'eclipse_corona_3.fits')
    root = os.path.abspath(os.sep)
    assert ec.default_output(root) == os.path.join(root, 'corona.fits')


@pytest.fixture
def win(ui, monkeypatch):
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication

    from src.qt_app.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    yield w
    w.deleteLater()
    app.processEvents()


def test_the_window_starts_a_run_for_a_folder_of_photos(win, photos, monkeypatch):
    from PySide6.QtWidgets import QApplication
    started = []
    argv = ['eclipse', '-o', 'x.fits', '--', photos]
    monkeypatch.setattr(win.rm, 'start_eclipse', lambda *a: started.append(a) or {'ok': True, 'argv': argv})
    monkeypatch.setattr(win, '_ask_eclipse_look', lambda: ('natural', 45))
    monkeypatch.setattr(win, '_say', lambda text: None)
    win.merge_eclipse(photos)
    assert started == [(photos, 'natural', 45)]
    assert win.cancel_btn.isEnabled() and not win.start_btn.isEnabled()
    assert win.summary_text.text() == photos                 # not the star-stacking plan
    win._copy_cli_command()
    assert ' eclipse -o x.fits -- ' in QApplication.clipboard().text()
    win._reset_run_view()
    win._copy_cli_command()
    assert ' eclipse ' not in QApplication.clipboard().text()


def test_the_window_explains_a_folder_without_photos(win, tmp_path, monkeypatch):
    from src.qt_app import main_window
    told = []
    monkeypatch.setattr(main_window.QMessageBox, 'information', lambda *a: told.append(a[-1]))
    monkeypatch.setattr(win.rm, 'start_eclipse', lambda *a: pytest.fail('started'))
    win.merge_eclipse(str(tmp_path))
    assert len(told) == 1 and 'fewer than two' in told[0]


def test_the_look_is_asked_for_and_remembered(win, photos, monkeypatch):
    from src import desktop_control
    from src.eclipse_filters import DEFAULT_PRESET, DEFAULT_STRENGTH, PRESETS
    from src.qt_app import eclipse_dialog
    kept, started = {}, []
    monkeypatch.setattr(desktop_control, 'save_app_setting', kept.__setitem__)
    monkeypatch.setattr(desktop_control, 'load_app_setting', lambda key, default=None: kept.get(key, default))
    monkeypatch.setattr(win.rm, 'start_eclipse', lambda *a: started.append(a) or {'ok': False, 'error': 'stop here'})
    monkeypatch.setattr(win, '_show_run_started', lambda result: None)
    seen = []

    def answer(accept):
        def exec_(dialog):
            seen.append(dialog.choice())
            dialog.looks.button(2).setChecked(True)
            dialog.strength.setValue(80)
            assert dialog.number.text() == '80'
            return dialog.DialogCode.Accepted if accept else dialog.DialogCode.Rejected
        monkeypatch.setattr(eclipse_dialog.EclipseDialog, 'exec', exec_)
    answer(accept=False)
    win.merge_eclipse(photos)
    assert not started and not kept                          # cancelled: nothing runs, nothing is kept
    answer(accept=True)
    win.merge_eclipse(photos)
    win.merge_eclipse(photos)
    assert started == [(photos, 'detail', 80)] * 2
    assert seen == [(DEFAULT_PRESET, DEFAULT_STRENGTH)] * 2 + [('detail', 80)]
    assert [key for key, _label, _text in eclipse_dialog.LOOKS] == list(PRESETS)
    kept.update(eclipse_preset='gone', eclipse_strength='x')   # settings of another version
    win.merge_eclipse(photos)
    assert seen[-1] == (DEFAULT_PRESET, DEFAULT_STRENGTH)
