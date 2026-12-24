"""The desktop app's Star spectrum window (src/qt_app/spectrum_dialog.py)."""
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('PySide6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import simulate_spectrum as sim  # noqa: E402

from src import spectrum_cli  # noqa: E402
from src.models import RunCancelled  # noqa: E402
from src.qt_app import spectrum_dialog as sd  # noqa: E402


@pytest.fixture(scope='module')
def qapp():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def dlg(qapp):
    d = sd.SpectrumDialog()
    d.show()
    yield d
    d.stop(wait=20)
    d.close()
    qapp.processEvents()


@pytest.fixture(scope='module')
def session(tmp_path_factory):
    folder = tmp_path_factory.mktemp('spectra') / 'vega'
    sim.write_session(folder, 3, shape=(560, 1200), nm_per_px=0.28, angle=20.0, n_stars=20)
    return folder


def finish(qapp, d, seconds=60):
    end = time.monotonic() + seconds
    while d.running() and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert not d.running()


def test_measures_and_shows_the_chart(qapp, dlg, session):
    assert not dlg.start_btn.isEnabled()
    dlg.suggest_folder(str(session))
    assert dlg.output.text() == str(session) + '_spectrum.fits'      # beside the frames, not among them
    dlg.start_btn.click()
    assert dlg.running() and not dlg.start_btn.isEnabled() and dlg.cancel_btn.isEnabled()
    finish(qapp, dlg)
    assert '3 of 3 frames' in dlg.message.text() and 'hydrogen lines' in dlg.message.text()
    assert not dlg.chart.pixmap.isNull() and dlg.show_btn.isEnabled() and dlg.start_btn.isEnabled()
    for ext in ('.fits', '.csv', '.png'):
        assert Path(str(session) + '_spectrum' + ext).exists()
    assert not dlg.chart.grab().isNull()


def test_cancel_writes_nothing(qapp, dlg, session, tmp_path, monkeypatch):
    held = threading.Event()
    real = spectrum_cli.sx.find_traces

    def slow(*a, **k):
        held.wait(20)
        return real(*a, **k)
    monkeypatch.setattr(spectrum_cli.sx, 'find_traces', slow)
    dlg.folder.setText(str(session))
    dlg.output.setText(str(tmp_path / 'x.fits'))
    dlg.start()
    dlg.cancel_btn.click()
    assert not dlg.cancel_btn.isEnabled()
    held.set()
    finish(qapp, dlg)
    assert 'Nothing was saved' in dlg.message.text()
    assert list(tmp_path.iterdir()) == [] and dlg.start_btn.isEnabled()


def test_asks_before_replacing(qapp, dlg, session, tmp_path, monkeypatch):
    kept = tmp_path / 'x.csv'
    kept.write_text('mine')
    asked = []
    monkeypatch.setattr(QMessageBox, 'question',
                        lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No)
    dlg.folder.setText(str(session))
    dlg.output.setText(str(tmp_path / 'x.fits'))
    dlg.start()
    assert asked and not dlg.running() and kept.read_text() == 'mine'


def test_refuses_what_cannot_work(qapp, dlg, session, tmp_path):
    dlg.folder.setText(str(session))
    dlg.output.setText(str(tmp_path / 'x.fits'))
    dlg.reference.setText(str(tmp_path / 'x.fits'))
    dlg.start()
    assert not dlg.running() and 'calibration star' in dlg.message.text()
    dlg.reference.setText('')
    dlg._busy = lambda: True
    dlg.start()
    assert not dlg.running() and 'stacking' in dlg.message.text()


def test_says_why_it_failed(qapp, dlg, tmp_path):
    (tmp_path / 'empty').mkdir()
    dlg.folder.setText(str(tmp_path / 'empty'))
    dlg.start()
    finish(qapp, dlg)
    assert 'no raw frames' in dlg.message.text() and not dlg.show_btn.isEnabled()


def test_says_it_is_experimental(dlg):
    assert dlg.experimental.text().startswith('Experimental')
    assert not dlg.experimental.isHidden()


def test_typed_output_name_is_kept(dlg, tmp_path):
    dlg.folder.setText(str(tmp_path / 'a'))
    dlg.output.setText(str(tmp_path / 'mine.fits'))
    dlg.folder.setText(str(tmp_path / 'b'))
    assert dlg.output.text() == str(tmp_path / 'mine.fits')


def test_menu_opens_it(qapp):
    from src.qt_app.main_window import MainWindow
    w = MainWindow()
    try:
        w.open_spectrum()
        assert w._spectrum.isVisible()
        first = w._spectrum
        first.close()
        w.open_spectrum()
        assert w._spectrum is first and first.isVisible()
        first.close()
    finally:
        w.timer.stop() if hasattr(w, 'timer') else None
        w.hide()


def test_run_stops_between_frames_and_skips_earlier_results(session, tmp_path):
    import shutil
    folder = tmp_path / 'raw'
    shutil.copytree(session, folder)
    parse = spectrum_cli.build_spectrum_parser().parse_args
    args = parse(['-d', str(folder), '-o', str(folder / 'result.fits')])      # among the frames
    seen = []
    first = spectrum_cli.run(args, progress=lambda n, total: seen.append((n, total)))
    assert seen[0] == (0, 3) and seen[-1] == (3, 3)
    again = spectrum_cli.run(args, progress=lambda n, total: None)
    assert again.n_total == first.n_total == 3 and not again.left_out
    np.testing.assert_allclose(again.spectrum.total, first.spectrum.total)
    stop = threading.Event()
    stop.set()
    with pytest.raises(RunCancelled):
        spectrum_cli.run(args, progress=lambda n, total: None, cancel=stop)
