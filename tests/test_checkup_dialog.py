"""The desktop app's Check a picture window (src/qt_app/checkup_dialog.py), the button that opens it
for a finished run, and the report a run opens."""
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('PySide6')
Image = pytest.importorskip('PIL.Image')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_checkup import _save, field, stretched  # noqa: E402

from src import checkup as ck  # noqa: E402
from src.qt_app import checkup_dialog as cd  # noqa: E402


@pytest.fixture(scope='module')
def qapp():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def dlg(qapp):
    d = cd.CheckupDialog(offline=lambda: True)
    d.show()
    yield d
    finish(qapp, d)
    d.close()
    qapp.processEvents()


@pytest.fixture(scope='module')
def tilted():
    return field(lambda x, y: (1.6 * (1 + 0.3 * x),) * 2 + (0.0,))


@pytest.fixture(scope='module')
def jpeg(tmp_path_factory, tilted):
    p = tmp_path_factory.mktemp('pics') / 'M31.png'
    Image.fromarray((stretched(tilted) / 257).astype(np.uint8)).save(p)
    return p


def finish(qapp, d, seconds=60):
    end = time.monotonic() + seconds
    while d.running() and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert not d.running()


def words(d):
    return '\n'.join(w.text() for w in d.scroll.widget().findChildren(QLabel))


def test_shows_the_findings_and_writes_nothing(qapp, dlg, jpeg):
    before = sorted(jpeg.parent.iterdir())
    assert not dlg.again_btn.isEnabled() and not dlg.save_btn.isEnabled()
    dlg.check(str(jpeg))
    assert dlg.running() and not dlg.browse_btn.isEnabled()
    finish(qapp, dlg)
    text = words(dlg)
    assert '1. Stars get wider toward the right' in text and 'Fix: Check for tilt' in text
    assert 'Already good' in text and 'Not checked' in text
    pics = [w for w in dlg.scroll.widget().findChildren(QLabel) if not w.pixmap().isNull()]
    assert len(pics) >= 2 and all(w.pixmap().deviceIndependentSize().width() <= cd._COLUMN for w in pics)
    assert sorted(jpeg.parent.iterdir()) == before


def test_findings_in_the_apps_language(qapp, jpeg):
    from src import i18n
    i18n.set_language('de')
    try:
        d = cd.CheckupDialog(offline=lambda: True)
        d.check(str(jpeg))
        finish(qapp, d)
        text = words(d)
        assert '1. Die Sterne werden nach rechts hin breiter' in text and 'Abhilfe: Prüfen Sie auf Verkippung' in text
        assert 'Stars' not in text and d.message.text() == '' and '<html lang="de">' in d.result_.page
        d.close()
    finally:
        i18n.set_language('en')


def test_save_writes_the_page_and_opens_it(qapp, dlg, jpeg, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(cd.QDesktopServices, 'openUrl', lambda u: opened.append(u.toLocalFile()))
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(tmp_path / 'r'), ''))
    dlg.check(str(jpeg))
    finish(qapp, dlg)
    dlg.save_btn.click()
    assert 'Stars get wider' in (tmp_path / 'r.html').read_text(encoding='utf-8')
    assert (tmp_path / 'r.json').exists() and [Path(p) for p in opened] == [tmp_path / 'r.html']


def test_telescope_chosen_here_counts_until_another_picture(qapp, dlg, jpeg, tmp_path):
    dlg.check(str(jpeg))
    finish(qapp, dlg)
    dlg.telescope.setCurrentIndex(dlg.telescope.findData('seestar'))
    dlg.again_btn.click()
    finish(qapp, dlg)
    assert 'sealed' in words(dlg)
    other = tmp_path / 'other.png'
    other.write_bytes(jpeg.read_bytes())
    dlg.check(str(other))
    assert dlg.telescope.currentData() == 'auto'


def test_damaged_file_says_so(qapp, dlg, tmp_path):
    p = tmp_path / 'x.jpg'
    p.write_bytes(b'not a picture')
    dlg.check(str(p))
    finish(qapp, dlg)
    assert 'could not be checked' in dlg.message.text() and dlg.result_ is None
    assert not dlg.save_btn.isEnabled() and dlg.again_btn.isEnabled()


def test_a_newer_picture_replaces_a_running_check(qapp, dlg, jpeg, monkeypatch):
    held, real, seen = threading.Event(), cd.run_check, []

    def slow(path, *a):
        seen.append(Path(path).name)
        held.wait(20)
        return real(str(jpeg), *a)
    monkeypatch.setattr(cd, 'run_check', slow)
    dlg.check(str(jpeg.parent / 'first.png'))
    dlg.check(str(jpeg.parent / 'second.png'))
    assert seen == ['first.png'] or seen == []
    held.set()
    finish(qapp, dlg)
    assert seen == ['first.png', 'second.png'] and dlg.path.text().endswith('second.png')
    assert dlg.result_ is not None


def test_not_during_a_stacking_run(qapp, jpeg):
    d = cd.CheckupDialog(busy=lambda: True)
    d.check(str(jpeg))
    assert not d.running() and 'Wait until' in d.message.text()


def test_drop_one_picture(qapp, dlg, jpeg, monkeypatch):
    got = []
    monkeypatch.setattr(dlg, 'check', got.append)

    def drop(*paths):
        m = QMimeData()
        m.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
        dlg.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, m, Qt.MouseButton.LeftButton,
                                 Qt.KeyboardModifier.NoModifier))
    drop(jpeg)
    drop(jpeg, jpeg)
    drop(jpeg.parent)
    drop(__file__)
    assert [Path(p) for p in got] == [jpeg]


def test_run_picture_is_read_with_its_stack(tmp_path, tilted):
    jpg = tmp_path / 'a.jpg'
    Image.fromarray((stretched(tilted) / 257).astype(np.uint8)).save(jpg, quality=95)
    pic, _ = ck.load_run_picture(str(jpg), offline=True)
    assert pic.linear is None and pic.finished is not None              # no stack beside it
    _save(tmp_path / 'a.fits', tilted, RAWSTACK=True, CAMERA='Origin178-932f562381e97ce70')
    pic, _ = ck.load_run_picture(str(jpg), offline=True)
    assert pic.linear is not None and pic.finished is not None and pic.telescope == 'origin'
    _save(tmp_path / 'a.fits', tilted[:-50], RAWSTACK=True, CAMERA='Origin178-932f562381e97ce70')
    pic, _ = ck.load_run_picture(str(jpg), offline=True)
    assert pic.linear is None and pic.telescope == 'origin'             # another size


def test_offline_holds_during_the_colour_check_only(monkeypatch, tilted):
    from src import net_query
    seen = []
    monkeypatch.setattr(ck, 'check_star_colour', lambda pic: seen.append(net_query.is_offline()) or
                        ck.Result('colour', 'x', 'unknown', ''))
    before = net_query.is_offline()
    net_query.set_offline(False)
    try:
        for off in (True, False):
            ck.run_checks(ck.Picture(linear=tilted, offline=off))
            assert net_query.is_offline() is False
    finally:
        net_query.set_offline(before)
    assert seen == [True, False]


def test_main_window_menu_button_and_report(qapp, jpeg, tmp_path, monkeypatch):
    from src.qt_app import main_window as mw
    from src.ui_events import get_ui_events
    ui = get_ui_events()
    with ui._lock:
        ui._state['run_status'] = 'idle'
    win = mw.MainWindow()
    win.show()
    try:
        got = []
        monkeypatch.setattr(cd.CheckupDialog, 'check', lambda self, p, own_run=False: got.append((p, own_run)))
        win.open_checkup()
        assert win._checkup.isVisible() and got == []
        win.share._shown_path = str(jpeg)
        win.share.check_btn.click()
        assert got == [(str(jpeg), True)]
        opened = []
        monkeypatch.setattr(mw.QDesktopServices, 'openUrl', lambda u: opened.append(Path(u.toLocalFile())))
        win.rm.last_output = str(tmp_path / 's.fits')
        report = tmp_path / 's_checkup.html'
        report.write_text('x')
        win._open_run_checkup()                                         # this run did not ask for one
        win._checkup_since = time.time() + 60
        win._open_run_checkup()                                         # left by an earlier run
        assert opened == []
        win._checkup_since = time.time() - 60
        win._open_run_checkup()
        win._open_run_checkup()
        assert opened == [report]                                       # once
    finally:
        if win._checkup:
            win._checkup.close()
        win._timer.stop()
        win.ui.detach()
        win.hide()
