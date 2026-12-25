"""Reading a run's measurement CSVs (src/measurements.py) and the Measurements tab."""
import csv
import math
import os
import time

import numpy as np
import pytest

from src import measurements as ms

BIG_ID = '1234567890123456789'          # a Gaia id: rounded if it ever passes through a float


def _write(path, fields, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def run(tmp_path):
    """A stack with light curves of three stars (12 frames) and their statistics."""
    from src import fits_file as fits
    from src.utils import write_fits
    out = tmp_path / 'm81.fits'
    write_fits(fits.PrimaryHDU(data=np.zeros((3, 40, 60), np.float32)), str(out))
    stars = ['11', BIG_ID, '33']
    _write(tmp_path / 'm81_lightcurve_stats.csv',
           ['source_id', 'x', 'y', 'is_target', 'n_points', 'mean_mag_g', 'rms_g', 'chi2red_g', 'variable'],
           [dict(source_id=s, x=10 + k, y=20, is_target=int(k == 2), n_points=12, mean_mag_g=12 + k,
                 rms_g='' if k == 0 else 0.1 * k, chi2red_g='' if k == 0 else k, variable=int(k == 1))
            for k, s in enumerate(stars)])
    rows = []
    for f in range(12):
        for k, s in enumerate(stars):
            rows.append(dict(frame=f, mjd=61000 + f / 1440, source_id=s, mag_r='', magerr_r='',
                             mag_g='' if (f, k) == (3, 1) else 12 + k + f / 100, magerr_g=0.01,
                             mag_b=13, magerr_b=0.02))
    _write(tmp_path / 'm81_lightcurves.csv', list(rows[0]), rows)
    return out


def test_finds_this_runs_files_only(run, tmp_path):
    for name in ('m81_night1_photometry.csv', 'm811_photometry.csv', 'm81_double_star.csv'):
        (tmp_path / name).write_text('source_id\n', encoding='utf-8')
    old = time.time() - 1000
    os.utime(tmp_path / 'm81_double_star.csv', (old, old))
    found = ms.find_results(str(run), since=old + 500)
    assert [os.path.basename(k) for k in found] == ['m81', 'm81_night1']
    assert list(found[str(run)[:-5]]) == ['lightcurve']
    assert ms.find_results(str(tmp_path / 'missing' / 'x.fits')) == {}


def test_table_puts_the_target_then_variables_first(run):
    res = ms.load_result('lightcurve', str(run)[:-5] + '_lightcurve_stats.csv')
    assert [r[0] for r in res.rows] == ['33', BIG_ID, '11'] and res.target == 0
    assert res.xy[0] == (12.0, 20.0)
    assert res.rows[1][res.columns.index('variable')] is True
    assert math.isnan(res.rows[2][res.columns.index('rms_g')])


def test_curves_keep_gaps_and_ids(run):
    c = ms.load_curves(str(run)[:-5] + '_lightcurves.csv')
    k = c.ids.index(BIG_ID)
    assert c.mag['g'].shape == (12, 3) and set(c.mag) == {'r', 'g', 'b'}
    assert math.isnan(c.mag['g'][3, k]) and c.mag['g'][4, k] == pytest.approx(13.04)
    assert c.err['b'][0, k] == 0.02 and c.mjd[1] - c.mjd[0] == pytest.approx(1 / 1440)


def test_the_columns_are_those_the_writers_use():
    """A renamed CSV column would silently vanish from the table."""
    from pathlib import Path

    from src.comet_measure import FIELDS as comet_fields
    from src.lightcurve_analysis import _FIELDS
    from src.moving_objects import _TRACK_FIELDS
    from src.photometry import _PHOT_FIELDNAMES
    src = Path(ms.__file__).parent
    assert set(ms.COLUMNS['brightness']) <= set(_PHOT_FIELDNAMES)
    assert set(ms.COLUMNS['movers']) <= set(_TRACK_FIELDS)
    text = {'lightcurve': (src / 'photometry_timeseries.py').read_text(encoding='utf-8'),
            'double': (src / 'double_star.py').read_text(encoding='utf-8'),
            'doubles': (src / 'double_star_survey.py').read_text(encoding='utf-8'),
            'comet': ' '.join(repr(f) for f in comet_fields),
            'transients': (src / 'difference_imaging.py').read_text(encoding='utf-8'),
            'changes': (src / 'field_check.py').read_text(encoding='utf-8')}
    for kind, body in text.items():
        for col in set(ms.COLUMNS[kind]) - set(_FIELDS):
            assert f"'{col}'" in body or f'"{col}"' in body, (kind, col)


def test_a_damaged_file_is_left_out(run, tmp_path):
    (tmp_path / 'm81_photometry.csv').write_bytes(b'source_id\n\xff\xfe\n')
    stacks = ms.load_all(str(run))
    assert [r.kind for r in stacks[0]['results']] == ['lightcurve'] and stacks[0]['size'] == (60, 40)


# ── the tab ───────────────────────────────────────────────────────────

@pytest.fixture(scope='module')
def qapp():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _wait(qapp, ready):
    end = time.time() + 10
    while not ready() and time.time() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert ready()


@pytest.fixture
def panel(qapp, run):
    from src.qt_app.results_panel import ResultsPanel
    p = ResultsPanel()
    p.picks = []
    p.star_picked.connect(p.picks.append)
    p.resize(900, 300)
    p.load(str(run))
    _wait(qapp, lambda: len(p.plot.x) > 0)
    return p


def test_every_column_has_a_heading():
    pytest.importorskip('PySide6')
    from src.qt_app.results_panel import HEADINGS, KIND_LABELS
    assert set(KIND_LABELS) == set(ms.SUFFIXES) == set(ms.COLUMNS)
    assert {c for cols in ms.COLUMNS.values() for c in cols} <= set(HEADINGS)


def test_round_ticks():
    pytest.importorskip('PySide6')
    from src.qt_app.results_panel import nice_ticks
    ticks, digits = nice_ticks(9.2, 16.7)
    assert ticks == [10, 12, 14, 16] and digits == 0
    ticks, digits = nice_ticks(12.301, 12.349)
    assert digits == 2 and ticks[0] == pytest.approx(12.31) and len(ticks) <= 7
    assert nice_ticks(5.0, 5.0)[0] == [5.0]


def test_a_row_plots_and_rings_its_star(panel):
    assert panel.picks[-1] == (12.0, 20.0, (60, 40), '33')
    assert '33' in panel.plot.title and len(panel.plot.x) == 12 and panel.plot.inverted
    panel.table.selectRow(1)
    assert BIG_ID in panel.plot.title and len(panel.plot.x) == 11      # one frame has no value
    pts = panel.plot.points()
    assert pts[0].y() < pts[-1].y()                                    # it fades: the curve goes down
    panel.plot.grab()


def test_sorting_keeps_missing_values_last_and_the_right_star(panel):
    from PySide6.QtCore import Qt
    col = panel.result().columns.index('rms_g')
    for order, first in ((Qt.SortOrder.AscendingOrder, BIG_ID), (Qt.SortOrder.DescendingOrder, '33')):
        panel.table.sortByColumn(col, order)
        shown = [panel.model.index(r, 0).data() for r in range(3)]
        assert shown[0] == first and shown[-1] == '11'
        panel.table.selectRow(0)
        panel._picked()
        assert first in panel.plot.title


def test_series_choice_and_clear(panel):
    panel.series_combo.setCurrentIndex(panel.series_combo.findData('r'))
    assert len(panel.plot.x) == 0 and panel.plot.message                # red was never measured
    panel.clear()
    assert not panel.available and panel.picks[-1] is None and panel.model.rowCount() == 0


def test_the_ring_only_shows_on_a_picture_of_its_stack(qapp):
    from PySide6.QtGui import QImage

    from src.qt_app.viewer import ImageView
    v = ImageView()
    v.set_image(QImage(30, 20, QImage.Format.Format_RGB888), (60, 40))
    v.set_pick((12.0, 20.0, (60, 40), 'star'))
    assert v.pick_shown()
    v.set_image(QImage(50, 50, QImage.Format.Format_RGB888))
    assert not v.pick_shown()
    v.set_pick(None)
    v.clear()
