"""Eclipse photos merged from the desktop app: the run manager's side (a process of its own,
progress, cancel, errors) and the window's."""
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import simulate_eclipse as sim  # noqa: E402

from src import eclipse as ec  # noqa: E402
from src.desktop_control import RunManager  # noqa: E402
from src.models import RunCancelled  # noqa: E402
from src.ui_events import get_ui_events  # noqa: E402


def _wait(cond, seconds=180.0):
    end = time.time() + seconds
    while time.time() < end and not cond():
        time.sleep(0.05)
    return cond()


@pytest.fixture(scope='module')
def photos(tmp_path_factory):
    pytest.importorskip('PIL')
    d = tmp_path_factory.mktemp('session') / 'Luxor 2027'
    # one bracket; its first photo shows too little corona to match and goes by the Moon's limb
    sim.write_session(str(d), 45.0, 'jpeg', workers=1, runs=1, shape=(450, 490), only=(1, 2, 3, 4))
    return str(d)


@pytest.fixture
def ui():
    u = get_ui_events()
    u.attach()
    u._state['run_status'] = 'idle'
    yield u
    u._remote = None
    u.detach()


def test_a_run_shows_the_corona_and_what_was_left_out(ui, photos):
    from PIL import Image
    bad = os.path.join(photos, 'test shot.jpg')
    Image.new('RGB', (300, 300)).save(bad)
    rm = RunManager(isolated=True)
    try:
        assert rm.start_eclipse(photos)['ok']
        assert not rm.start_eclipse(photos)['ok']            # one run at a time
        assert _wait(lambda: not rm.is_running())
        snap = ui.snapshot()
        assert rm.status == snap['run_status'] == 'ok', snap['run_error']
        # beside the photos' folder, never among the photos
        assert rm.last_output == os.path.join(os.path.dirname(photos), 'Luxor 2027_corona.fits')
        assert os.path.isfile(rm.last_output)
        assert [n['slug'] for n in snap['named']] == ['corona']
        assert ui.named_jpeg('corona')[:2] == b'\xff\xd8'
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
    assert _wait(lambda: not rm.is_running())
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
    assert _wait(lambda: not rm.is_running())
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
    monkeypatch.setattr(win.rm, 'start_eclipse', lambda f: started.append(f) or {'ok': True, 'argv': argv})
    monkeypatch.setattr(win, '_say', lambda text: None)
    win.merge_eclipse(photos)
    assert started == [photos]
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
    monkeypatch.setattr(win.rm, 'start_eclipse', lambda f: pytest.fail('started'))
    win.merge_eclipse(str(tmp_path))
    assert len(told) == 1 and 'fewer than two' in told[0]
