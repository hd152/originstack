"""The first-run camera question: what it stores and what the Setup form does with it."""
import os

import pytest

from src import camera_choice


def test_unasked_until_answered_or_skipped():
    assert not camera_choice.asked() and camera_choice.chosen() is None
    camera_choice.choose('')                     # skipped
    assert camera_choice.asked() and camera_choice.chosen() is None
    camera_choice.choose('seestar')
    assert camera_choice.chosen().key == 'seestar'
    camera_choice.choose('no-such-camera')       # an unknown key counts as a skip
    assert camera_choice.asked() and camera_choice.chosen() is None


def test_origin_options_hidden_only_for_another_camera():
    assert camera_choice.shows_origin_options(None)
    assert camera_choice.shows_origin_options(camera_choice.BY_KEY['origin'])
    assert not camera_choice.shows_origin_options(camera_choice.BY_KEY['dslr'])


def test_origin_only_dests_exist_in_the_cli():
    from src.cli import parse_args
    args = parse_args(['-d', '.'])
    for dest in camera_choice.ORIGIN_ONLY_DESTS:
        assert hasattr(args, dest)


def test_every_page_exists_on_the_site():
    docs = os.path.join(os.path.dirname(__file__), '..', 'docs')
    for cam in camera_choice.CAMERAS:
        page, _, anchor = cam.page.partition('#')
        text = open(os.path.join(docs, page), encoding='utf-8').read()
        if anchor:
            assert f'id="{anchor}"' in text, cam.page


# ── Qt ────────────────────────────────────────────────────────────────

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


@pytest.fixture(scope='module')
def qapp():
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def test_dialog_stores_the_pick_and_closing_counts_as_a_skip(qapp):
    from src.qt_app.camera_dialog import CameraDialog
    dlg = CameraDialog(first_run=True)
    assert not dlg.ok.isEnabled()
    dlg.reject()
    assert camera_choice.asked() and camera_choice.chosen() is None
    dlg = CameraDialog()
    dlg.buttons['dwarf'].setChecked(True)
    assert dlg.ok.isEnabled()
    dlg.ok.click()
    assert camera_choice.chosen().key == 'dwarf'
    dlg = CameraDialog()
    assert dlg.buttons['dwarf'].isChecked()     # opens on the current answer
    dlg.reject()                                 # not first run: cancel keeps it
    assert camera_choice.chosen().key == 'dwarf'


def test_setup_form_follows_the_camera(qapp):
    from src.qt_app.form_model import FormModel
    from src.qt_app.setup_form import SetupForm
    form = SetupForm(FormModel())
    form.expert.setChecked(True)
    fv = form.fields['origin_compare']
    assert not fv.label.isHidden()               # nothing picked: shown
    assert form.camera_label.isHidden()

    camera_choice.choose('seestar')
    form.apply_camera()
    assert fv.label.isHidden()
    assert '_sub' in form.camera_label.text() and 'other-cameras.html#seestar' in form.camera_label.text()
    assert not form.camera_label.isHidden()

    form.search.setText('origin')                # a search still finds it
    assert not fv.label.isHidden()
    form.search.setText('')
    form.model.set('origin_compare', False)      # and a changed value stays in view
    form.refresh_visibility()
    assert not fv.label.isHidden()

    camera_choice.choose('origin')
    form.model.reset('origin_compare')
    form.apply_camera()
    assert not fv.label.isHidden()
    assert 'stack-celestron-origin.html' in form.camera_label.text()
