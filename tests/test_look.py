"""Look files (``--look``, the ``<stem>_look.json`` that *Apply and save* writes) and the finishing
behind the live preview: UIEvents.live_stretch / full_view / restretch."""
import argparse
import json
import logging
import os

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from src import finish as fin
from src import stretch_editor as se
from src.cli import parse_args
from src.io_fits import preview_stretch_kw, render_preview_rgb_float, save_preview_rgb, to_uint8
from src.ui_events import UIEvents
from tests._helpers import near

KW = {'stretch': 'ghs', 'ghs_b': 8.0, 'ghs_sp': 0.15, 'ghs_hp': 0.95, 'black_sigma': 0.0,
      'color': 'preserve', 'noise_scale': 1.0, 'anchor': None}
FINISH = {'medium': 45.0, 'saturation': 30.0, 'curves': {'lum': [[0.0, 0.0], [0.3, 0.2], [1.0, 1.0]]}}


def _picture(h=420, w=600, seed=3):
    """Linear RGB: sky, a mottled nebula, a few stars."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    light = 900 * np.exp(-(((yy - h / 2) / 90) ** 2 + ((xx - w / 2) / 130) ** 2))
    light = light * (1 + 0.6 * np.clip(gaussian_filter(rng.normal(size=(h, w)), 4) * 14, -1, 1))
    for y, x in rng.integers(20, min(h, w) - 20, (40, 2)):
        s = near((h, w), y, x, 1.42)
        light[s] += rng.uniform(300, 6000) * np.exp(-((yy[s] - y) ** 2 + (xx[s] - x) ** 2) / 4.0)
    img = 500 + light[..., None] * np.array([1.0, 0.7, 0.5]) + rng.normal(0, 12, (h, w, 3))
    return img.astype(np.float32)


@pytest.fixture
def ui(tmp_path):
    u = UIEvents()
    u.attach()
    with u._lock:
        u._final_src = {'rgb': _picture(), 'starless': None, 'path': str(tmp_path / 'final.jpg'),
                        'kw': dict(KW), 'kw0': dict(KW), 'exports': ()}
    return u


def _count_stretches(monkeypatch):
    """How often the picture is stretched anew from here on (a list that grows)."""
    from src import io_fits
    calls, real = [], io_fits.render_preview_rgb_float

    def counted(rgb, *a, **kw):
        calls.append(np.shape(rgb)[:2])
        return real(rgb, *a, **kw)
    monkeypatch.setattr(io_fits, 'render_preview_rgb_float', counted)
    return calls


# ── the file ──────────────────────────────────────────────────────────


class TestLookFile:
    def test_what_is_written_reads_back_the_same(self, tmp_path):
        path = str(tmp_path / 'a_look.json')
        kw = {**KW, 'white_pct': None, 'temperature': 12.0, 'nebula_auto': False, 'small_target': True,
              'finish': fin.clean(FINISH)}
        se.write_look(path, kw)
        look = se.read_look(path)
        # the run's own noise and anchor stay out, and so does a planet's sharpening
        assert look == {k: kw[k] for k in se.STRETCH_KEYS if k != 'sharpen'}
        assert not os.path.exists(path + '.tmp')

    def test_a_file_may_name_only_some_settings(self, tmp_path):
        path = tmp_path / 'part.json'
        path.write_text(json.dumps({'finish': {'saturation': 30}}))
        assert se.read_look(str(path)) == {'finish': {'saturation': 30.0}}
        path.write_text(json.dumps({'ghs_b': 999, 'white_pct': None}))
        assert se.read_look(str(path)) == {'ghs_b': 500.0, 'white_pct': None}

    @pytest.mark.parametrize('text, why', [
        ('', 'not a look file'), ('[1, 2]', 'not a look file'), ('{"stretch": "warp"}', 'stretch'),
        ('{"color": 3}', 'color'), ('{"ghs_b": "strong"}', 'ghs_b'), ('{"ghs_b": true}', 'ghs_b'),
        ('{"look": 1}', 'no stretch or finishing'), ('{"title": "x"}', 'no stretch or finishing')])
    def test_a_wrong_file_says_what_is_wrong(self, tmp_path, text, why):
        path = tmp_path / 'bad.json'
        path.write_text(text)
        with pytest.raises(ValueError, match=why):
            se.read_look(str(path))

    def test_a_misspelt_setting_is_reported(self, tmp_path, caplog):
        path = tmp_path / 'odd.json'
        path.write_text(json.dumps({'ghs_b': 9, 'blak_sigma': 1, 'finish': {'fien': 20, 'curves': {'grey': []}}}))
        with caplog.at_level(logging.WARNING, logger='originstack'):
            assert se.read_look(str(path)) == {'ghs_b': 9.0, 'finish': None}
        assert all(word in caplog.text for word in ('blak_sigma', 'fien', 'grey'))

    def test_a_run_goes_on_without_a_file_it_cannot_use(self, tmp_path, capsys):
        path = tmp_path / 'late.json'
        assert se.look_settings(str(path)) == {} and se.look_settings(str(path)) == {}
        assert capsys.readouterr().out.count('not used') == 1               # said once, not per preview
        path.write_text(json.dumps({'ghs_b': 5}))
        assert se.look_settings(str(path)) == {'ghs_b': 5.0}                # and read when it is there
        path.write_text(json.dumps({'ghs_b': 6}))
        os.utime(path, ns=(1, 1))
        assert se.look_settings(str(path)) == {'ghs_b': 6.0}


class TestLookOption:
    def test_a_wrong_file_stops_the_run_before_it_starts(self, tmp_path, capsys):
        path = tmp_path / 'bad.json'
        path.write_text('{"stretch": "warp"}')
        for bad, why in ((str(path), 'warp'), (str(tmp_path / 'none.json'), 'none.json')):
            with pytest.raises(SystemExit):
                parse_args(['-d', str(tmp_path), '-o', 'x.fits', '--look', bad])
            assert why in capsys.readouterr().err

    def test_it_goes_over_the_stretch_flags_and_keeps_what_belongs_to_the_run(self, tmp_path):
        path = tmp_path / 'a.json'
        se.write_look(str(path), {'stretch': 'arcsinh', 'black_sigma': 1.5, 'finish': FINISH})
        args = parse_args(['-d', str(tmp_path), '-o', 'x.fits', '--stretch', 'ghs', '--look', str(path)])
        args._preview_noise_scale, args._preview_sky_ref = 0.25, (400.0, 3.0)
        kw = preview_stretch_kw(args)
        assert (kw['stretch'], kw['black_sigma'], kw['finish']) == ('arcsinh', 1.5, fin.clean(FINISH))
        assert kw['noise_scale'] == 0.25 and kw['sky_ref'] == (400.0, 3.0)
        args.look = None
        assert 'finish' not in preview_stretch_kw(args) and preview_stretch_kw(args)['stretch'] == 'ghs'

    def test_a_flag_goes_over_the_look_an_earlier_run_was_saved_with(self, tmp_path):
        """``--from-stack`` reads that run's settings; what is typed now is newer."""
        from src.cli import load_config_file
        look, config = tmp_path / 'a.json', tmp_path / 'a_config.toml'
        se.write_look(str(look), {'stretch': 'arcsinh', 'black_sigma': 1.5, 'finish': FINISH})
        config.write_text(f'look = {json.dumps(str(look))}\n')
        args = parse_args(['-d', str(tmp_path), '-o', 'x.fits', '--stretch', 'seti'])
        load_config_file(str(config), args)
        kw = preview_stretch_kw(args)
        assert (kw['stretch'], kw['black_sigma'], kw['finish']) == ('seti', 1.5, fin.clean(FINISH))

    def test_the_saved_settings_find_the_file_from_any_folder(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        se.write_look('a.json', {'stretch': 'arcsinh'})
        look = parse_args(['-d', '.', '-o', 'x.fits', '--look', 'a.json']).look
        assert os.path.isabs(look) and os.path.samefile(look, tmp_path / 'a.json')

    def test_it_changes_the_picture_and_not_the_stack(self):
        from src.checkpoint import stack_fingerprint
        a = parse_args(['-d', 'x', '-o', 'x.fits'])
        b = argparse.Namespace(**{**vars(a), 'look': 'some.json'})
        assert stack_fingerprint(a, []) == stack_fingerprint(b, [])

    def test_a_planetary_picture_takes_the_finishing(self, tmp_path):
        from src.planetary import render_preview
        disk = np.zeros((90, 90, 3), np.float32)
        yy, xx = np.mgrid[:90, :90]
        disk[np.hypot(yy - 45, xx - 45) < 30] = (3000, 2400, 1500)
        plain = render_preview(disk)
        assert np.array_equal(plain, render_preview(disk, finish=None))
        grey = render_preview(disk, finish={'saturation': -100})
        assert np.ptp(plain[45, 45]) > 60 and np.ptp(grey[45, 45]) <= 1


# ── the live preview ──────────────────────────────────────────────────


class TestLiveFinishing:
    def test_a_finishing_edit_does_not_stretch_again(self, ui, monkeypatch):
        calls = _count_stretches(monkeypatch)
        plain = ui.live_stretch()
        edited = ui.live_stretch({'finish': {'saturation': 60}})
        assert len(calls) == 1 and edited['jpeg'] != plain['jpeg']
        assert edited['kw']['finish'] == {'saturation': 60.0} and ui.stretch_state()['finish'] == {'saturation': 60.0}
        ui.live_stretch({'ghs_b': 4.0})
        assert len(calls) == 2
        again = ui.live_stretch({'ghs_b': 8.0, 'finish': None})
        assert again['jpeg'] == plain['jpeg']

    def test_the_levels_show_the_stretch_and_the_curve_what_it_acts_on(self, ui):
        plain, bent = ui.live_stretch(), ui.live_stretch({'finish': {'curves': FINISH['curves']}})
        assert plain['curve_hist'].shape == (4, fin.HIST_BINS)
        assert np.array_equal(plain['curve_hist'], bent['curve_hist'])
        for a, b in zip(plain['curve'], bent['curve']):
            assert np.array_equal(a, b)

    def test_only_the_visible_part_at_full_size_once_the_full_view_is_there(self, ui):
        box = (200, 120, 420, 300)
        assert ui.live_stretch(max_dim=300, box=box)['part'] is None     # nothing at full size yet
        ui.full_view()
        x, y, pixels = ui.live_stretch({'finish': FINISH}, max_dim=300, box=box)['part']
        assert (x, y) == box[:2] and pixels.shape == (180, 220, 3) and pixels.dtype == np.uint8
        full = ui.full_view()['rgb8'][120:300, 200:420]
        assert np.abs(pixels.astype(int) - full).max() <= 2
        assert ui.live_stretch({'ghs_b': 3.0}, max_dim=300, box=box)['part'] is None      # another stretch

    def test_the_full_view_is_what_saving_writes(self, ui):
        ui.live_stretch({'finish': FINISH})
        want = render_preview_rgb_float(ui._final_src['rgb'], **{**KW, 'finish': FINISH})
        assert np.array_equal(ui.full_view()['rgb8'], to_uint8(want))

    def test_a_very_large_picture_keeps_no_full_size_stretch(self, ui, monkeypatch):
        monkeypatch.setattr(UIEvents, '_KEEP_STRETCHED_PIXELS', 1000)
        a = ui.live_stretch({'finish': FINISH}) and ui.full_view()['rgb8']
        assert '_stretched' not in ui._final_src
        assert np.array_equal(a, to_uint8(render_preview_rgb_float(ui._final_src['rgb'], **{**KW, 'finish': FINISH})))

    def test_a_saved_picture_can_be_made_again_from_its_look_file(self, ui, tmp_path):
        ui.restretch('ghs', 'preserve', {'finish': FINISH, 'ghs_b': 10.0})
        look = tmp_path / 'final_look.json'
        args = parse_args(['-d', str(tmp_path), '-o', 'x.fits', '--look', str(look)])
        again = tmp_path / 'again.jpg'
        save_preview_rgb(ui._final_src['rgb'], str(again), **preview_stretch_kw(args))
        assert again.read_bytes() == (tmp_path / 'final.jpg').read_bytes()

    def test_changing_the_stretch_from_the_menu_keeps_the_finishing_and_writes_no_file(self, ui, tmp_path):
        ui.live_stretch({'finish': {'saturation': 60}})
        ui.restretch('arcsinh', 'preserve')
        assert ui._final_src['kw']['finish'] == {'saturation': 60.0}
        assert not (tmp_path / 'final_look.json').exists()

    def test_a_saved_look_file_follows_the_picture(self, ui, tmp_path):
        """A post-processing step switched off writes the picture again with what the editor has now."""
        ui.restretch('ghs', 'preserve', {'finish': FINISH})
        ui.live_stretch({'finish': {'saturation': 60}})
        ui.restretch('ghs', 'preserve')
        assert se.read_look(str(tmp_path / 'final_look.json'))['finish'] == {'saturation': 60.0}

    def test_pictures_along_the_way_are_not_finished(self, ui, tmp_path, monkeypatch):
        """A look's curves are for the final picture; a single frame or the raw stack is another."""
        from src import io_fits
        seen, real = [], io_fits.preview_jpeg_bytes
        monkeypatch.setattr(io_fits, 'preview_jpeg_bytes', lambda rgb, **kw: seen.append(kw) or real(rgb, **kw))
        se.write_look(str(tmp_path / 'a.json'), {**KW, 'ghs_b': 5.0, 'finish': FINISH})
        args = parse_args(['-d', str(tmp_path), '-o', 'x.fits', '--look', str(tmp_path / 'a.json')])
        ui.frame_preview('a.fits', _picture(80, 100), args)
        ui.preview(_picture(80, 100), 'Raw stack', args)
        assert len(seen) == 2 and all('finish' not in kw and kw['ghs_b'] == 5.0 for kw in seen)
        from src.live_stack import LIVE_SLOT
        for slot in ('final', LIVE_SLOT):                    # the result, as the file has it
            ui.preview(_picture(80, 100), 'Result', args, slot=slot, min_interval=0.0)
            assert seen.pop()['finish'] == fin.clean(FINISH)
