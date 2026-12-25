"""The desktop app's Sky archive window (src/qt_app/archive_dialog.py)."""
import csv
import math
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip('PySide6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QFileDialog  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sky_archive import _nights  # noqa: E402

from src import archive_search as search  # noqa: E402
from src import sky_archive as sa  # noqa: E402
from src.i18n import T_  # noqa: E402
from src.qt_app import archive_dialog as ad  # noqa: E402


@pytest.fixture(scope='module')
def qapp():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def path(tmp_path):
    """An archive of nine nights in which one star changes."""
    p = str(tmp_path / 'a.sqlite')
    db = sa.open_archive(p)
    _nights(db, change=lambda i, k: 0.3 * math.sin(2.1 * k) if i == 40 else 0.0)
    db.execute("INSERT INTO images(path, size, mtime, problem) VALUES('/bad.fits', 0, 0, 'it is not linear')")
    db.commit()
    db.close()
    return p


@pytest.fixture
def make(qapp):
    made = []

    def build(path, **kw):
        d = ad.ArchiveDialog(path=path, **kw)
        d.show()
        made.append(d)
        return d
    yield build
    for d in made:
        d.stop(wait=20)
        d.close()
    qapp.processEvents()


def finish(qapp, d, seconds=60):
    end = time.monotonic() + seconds
    while d.running() and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert not d.running()


def test_an_empty_archive_is_not_created_by_looking(make, tmp_path):
    p = tmp_path / 'sub' / 'none.sqlite'
    d = make(str(p))
    assert 'empty' in d.message.text() and not p.parent.exists()
    assert d.folder_btn.isEnabled() and not d.changes_btn.isEnabled() and not d.left_btn.isEnabled()
    assert not d.save_btn.isEnabled() and not d.cancel_btn.isVisible()


def test_changed_star_with_its_curve_and_table(qapp, make, path, tmp_path, monkeypatch):
    asked = []

    def label(found):
        asked.append(len(found))
        for c in found:
            c.label = T_('not in the AAVSO variable star index')
        return True
    monkeypatch.setattr(search, 'label_changes', label)
    d = make(path)
    assert 'Stacks in the archive: 9. Fields: 1. Files left out: 1.' in d.message.text() and d.model.rowCount() == 1
    d.changes_btn.click()
    assert d.running() and not d.changes_btn.isEnabled() and d.cancel_btn.isVisible()
    finish(qapp, d)
    assert asked == [1] and d.message.text().startswith('Stars that changed on two or more nights: 1 ')
    assert d.model.rowCount() == 1 and d.plot.isVisible() and len(d.plot.x) == 9 and d.plot.inverted
    assert d._thing().g == pytest.approx(d._found.rows[0][3]) and not d.show_btn.isEnabled()
    d.copy_btn.click()
    text = QApplication.clipboard().text().split()
    assert [float(v) for v in text] == pytest.approx([d._thing().ra, d._thing().dec], abs=1e-5)
    out = tmp_path / 'out.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(out), ''))
    d.save_btn.click()
    rows = list(csv.DictReader(out.open(encoding='utf-8')))
    assert len(rows) == 1 and rows[0]['known_as'] == 'not in the AAVSO variable star index'
    assert not d.grab().isNull()
    d.left_btn.click()
    assert d.model.rowCount() == 1 and d._found.rows == [('/bad.fits', 'it is not linear')] and not d.plot.isVisible()


def test_sorting_keeps_the_row_and_its_star_together(qapp, make, path):
    d = make(path, offline=lambda: True)
    things = [search.Change(10.0 + i, 5.0, 12.0, a, 5, 2, 6.0, 'x', 'changes', [(2461000.5, 0.1, 0.1), (2461002.5, -0.1, 0.1)])
              for i, a in enumerate((0.3, 0.9, 0.5))]
    d._show(ad.Found('changes', 't', ('ra_deg', 'amplitude'), [(t.ra, t.amplitude) for t in things], things))
    d.table.sortByColumn(1, ad.Qt.SortOrder.DescendingOrder)
    for row, amplitude in enumerate((0.9, 0.5, 0.3)):
        d.table.selectRow(row)
        assert d._thing().amplitude == amplitude


def test_offline_asks_nobody(qapp, make, path, monkeypatch):
    monkeypatch.setattr('src.net_query._http_get', lambda *a, **k: pytest.fail('asked the network'))
    d = make(path, offline=lambda: True)
    for button in (d.changes_btn, d.new_btn, d.asteroids_btn):
        button.click()
        finish(qapp, d)
        assert 'did not work' not in d.message.text()
    assert 'without a prediction yet' in d.message.text()
    assert d._found.kind == 'asteroids'


def test_adding_reports_and_can_be_cancelled(qapp, make, path, tmp_path, monkeypatch):
    (tmp_path / 'x.fits').write_bytes(b'')
    monkeypatch.setattr(sa, 'find_stacks', lambda places, check=None: [str(tmp_path / f'{i}.fits') for i in range(4)])
    held, measured = threading.Event(), []

    def add_all(db, paths, jobs, position, offline, tell):
        for n, p in enumerate(paths, 1):
            if n == 2:
                held.wait(20)
            measured.append(p)
            tell(n, len(paths), p, None, '')
        return {'added': 4, 'left_out': 0, 'known': 0}
    monkeypatch.setattr(sa, 'add_all', add_all)
    d = make(path)
    d.add([str(tmp_path)])
    while not measured:
        qapp.processEvents()
    d.cancel_btn.click()
    assert not d.cancel_btn.isEnabled()
    held.set()
    finish(qapp, d)
    assert d.message.text().startswith('Cancelled.') and len(measured) == 2 and d.changes_btn.isEnabled()
    d.add([str(tmp_path)])
    finish(qapp, d)
    assert d.message.text().startswith('Added 4, left out 0, already there 0.')


def test_waits_for_a_stacking_run_and_says_what_went_wrong(qapp, make, path, tmp_path):
    d = make(path, busy=lambda: True)
    d.add([str(tmp_path)])
    assert not d.running() and 'stacking run' in d.message.text()
    d._busy = lambda: False
    d.add([str(tmp_path / 'gone')])
    finish(qapp, d)
    assert 'no such file or folder' in d.message.text()
    other = tmp_path / 'other.sqlite'
    with sqlite3.connect(other) as db:
        db.execute('PRAGMA user_version = 99')
    db.close()
    d = make(str(other))
    assert 'cannot be read' in d.message.text() and not d.changes_btn.isEnabled()


def test_the_menu_opens_one_window(qapp, monkeypatch, tmp_path):
    from src.qt_app.main_window import MainWindow
    monkeypatch.setenv('ORIGINSTACK_ARCHIVE', str(tmp_path / 'a.sqlite'))
    w = MainWindow()
    try:
        w.open_archive()
        first = w._archive
        w.open_archive()
        assert w._archive is first and first.isVisible() and first.path == str(tmp_path / 'a.sqlite')
        first.close()
    finally:
        w._timer.stop()
        w.ui.detach()
        w.close()
