"""The *Finish* tab on a planetary stack: the display ``planetary.display`` as the "stretch" the
live editor renders, saves and keeps in a look file."""
import json
import os
import types

import numpy as np
import pytest
from scipy import ndimage

from src import planetary
from src import stretch_editor as se
from src.io_fits import render_preview_rgb_float
from src.ui_events import UIEvents


def _planet(h=300, w=360, seed=2):
    yy, xx = np.mgrid[:h, :w]
    disk = np.clip((90 - np.hypot(yy - h / 2, xx - w / 2)) / 3, 0, 1)
    rng = np.random.default_rng(seed)
    bands = 1 + 0.15 * np.sin(yy / 6.0) + 0.1 * ndimage.gaussian_filter(rng.normal(size=(h, w)), 2) * 5
    lum = ndimage.gaussian_filter(disk * bands, 1.5) * 20000 + 500 + rng.normal(0, 5, (h, w))
    return (lum[..., None] * np.array([1.0, 0.9, 0.7])).astype(np.float32)


def _detail(jpeg):
    import io

    from PIL import Image
    g = np.asarray(Image.open(io.BytesIO(jpeg)).convert('L'), np.float32)
    c = g[110:190, 140:220]
    return float(np.std(c - ndimage.gaussian_filter(c, 3)))


@pytest.fixture
def ui(tmp_path):
    u = UIEvents()
    u.attach()
    u.remember_final_preview(_planet(), str(tmp_path / 'jup.jpg'), None, kw=planetary.preview_kw(False),
                             share={'title': 'jup', 'fields': [('Frames', 'best 9 of 40')], 'text': None, 'on': False})
    return u


def test_the_display_is_the_one_the_stacker_always_wrote():
    rgb = _planet()
    lum = rgb.mean(axis=2)
    black, white = np.percentile(lum, 10), np.percentile(lum, 99.9)
    want = np.clip((planetary.sharpen_preview(rgb) - black) / (white - black), 0, 1) ** (1 / 1.2)
    np.testing.assert_allclose(planetary.display(rgb), want, atol=2e-5)
    kw = planetary.preview_kw(False)
    np.testing.assert_array_equal(render_preview_rgb_float(rgb, **kw), planetary.display(rgb))


def test_surface_keeps_its_own_black_point():
    rgb = _planet()
    assert planetary.display(rgb, surface=True).mean() >= planetary.display(rgb).mean()
    assert planetary.preview_kw(True)['surface'] is True


def test_the_editor_offers_the_sharpening_and_the_finishing_only(ui):
    state = ui.stretch_state()
    assert state['stretch'] == se.PLANET and state['sharpen'] == planetary.SHARPEN
    assert 'ghs_b' not in state


def test_sharpening_and_detail_follow_the_sliders(ui):
    soft, run = _detail(ui.live_stretch({'sharpen': 0.0})['jpeg']), _detail(ui.live_stretch({'sharpen': 1.5})['jpeg'])
    hard = _detail(ui.live_stretch({'sharpen': 4.0})['jpeg'])
    assert soft < run < hard
    more = ui.live_stretch({'sharpen': 1.5, 'finish': {'medium': 60, 'protect': False}})
    assert _detail(more['jpeg']) > run and more['curve_hist'] is not None
    assert ui.stretch_state()['finish'] == {'medium': 60.0, 'protect': False}


def test_a_stretch_for_the_deep_sky_is_not_taken(ui):
    assert ui.live_stretch({'sharpen': 1.0}, 'ghs', 'channel')['kw']['stretch'] == se.PLANET
    assert se.kw_for_render({'stretch': 'ghs'}, None, se.PLANET)['stretch'] == 'ghs'


def test_live_and_saved_pictures_agree_and_the_look_comes_back(ui, tmp_path):
    from PIL import Image
    params = {'sharpen': 3.0, 'finish': {'fine': 40, 'saturation': 30, 'protect': False}}
    ui.live_stretch(params)
    full = ui.full_view()['rgb8']
    ui.restretch(se.PLANET, 'preserve', params)
    saved = np.asarray(Image.open(tmp_path / 'jup.jpg').convert('RGB'), np.int16)
    assert np.abs(saved - full).mean() < 2.0
    look = json.loads((tmp_path / 'jup_look.json').read_text())
    assert 'stretch' not in look and look['sharpen'] == 3.0
    kw = planetary.preview_kw(False, types.SimpleNamespace(look=str(tmp_path / 'jup_look.json')))
    assert kw['sharpen'] == 3.0 and kw['finish']['fine'] == 40


def test_a_planetary_look_leaves_a_deep_sky_stretch_alone(ui, tmp_path):
    from src.io_fits import preview_stretch_kw, save_preview_rgb
    ui.restretch(se.PLANET, 'preserve', {'sharpen': 3.0, 'finish': {'saturation': 30}})
    kw = preview_stretch_kw(types.SimpleNamespace(look=str(tmp_path / 'jup_look.json'), stretch='ghs'))
    assert kw['stretch'] == 'ghs' and 'sharpen' not in kw and kw['finish'] == {'saturation': 30.0}
    save_preview_rgb(_planet(), str(tmp_path / 'sky.jpg'), **kw)
    assert (tmp_path / 'sky.jpg').exists()


def test_reset_goes_back_to_the_run(ui):
    ui.live_stretch({'sharpen': 5.0, 'finish': {'fine': 40}})
    state = ui.reset_stretch()
    assert state['sharpen'] == planetary.SHARPEN and not state.get('finish')


def test_the_part_on_screen_is_cut_from_the_full_picture(ui):
    r = ui.live_stretch({'sharpen': 2.0}, box=(100, 50, 180, 120))
    x, y, px = r['part']
    assert (x, y) == (100, 50) and px.shape == (70, 80, 3)
    np.testing.assert_array_equal(px, ui.full_view()['rgb8'][50:120, 100:180])


def test_save_result_hands_the_picture_to_the_window(tmp_path, monkeypatch):
    import src.ui_events as ue
    u = UIEvents()
    u.attach()
    monkeypatch.setattr(ue, 'get_ui_events', lambda: u)
    res = planetary.PlanetaryResult.__new__(planetary.PlanetaryResult)
    res.__dict__.update(stack=_planet(), n_frames=40, n_usable=38, n_keep=9, mode='multipoint',
                        ap_centers=np.zeros((3, 2)), ap_size=32, surface=False, pattern=None,
                        derotation=None)
    out = str(tmp_path / 'jup.fits')
    planetary.save_result(res, 'C:/video/jupiter_one.ser', out)
    assert os.path.exists(out) and os.path.exists(tmp_path / 'jup.jpg')
    assert u.named_jpeg('final') and u.stretch_state()['stretch'] == se.PLANET
    share = u.share_state()
    assert share['title'] == 'jupiter one' and share['fields'][0][1] == 'best 9 of 40 video frames'


def test_the_android_sliders_are_for_the_deep_sky(ui, monkeypatch):
    import src.ui_events as ue
    from src import android_run
    monkeypatch.setattr(ue, 'get_ui_events', lambda: ui)
    assert android_run.stretch_state() == 'null'
