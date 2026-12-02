"""Opening a stack OriginStack did not make for Phase 4 alone: src/stack_input.py (reading,
scaling, the stretched-picture checks, the Origin session hint), drop_files.stack_from_drop, and
--from-stack end to end on a synthetic foreign TIFF."""
import json
import os

import numpy as np
import pytest

from src import stack_input as si
from src.drop_files import folder_from_drop, stack_from_drop
from tests._helpers import star_field

H, W = 240, 320


def _sky(seed=0, sky=1000.0, noise=8.0, peak=30000.0):
    """(H, W, 3) linear sky with stars up to ``peak`` above it."""
    rng = np.random.default_rng(seed)
    stars = [(rng.uniform(10, H - 10), rng.uniform(10, W - 10), a)
             for a in np.geomspace(200, peak, 60)]
    lum = star_field((H, W), stars, 1.5, bg=sky, noise=noise, rng=rng, dtype=np.float64)
    return np.stack([lum * f for f in (1.0, 0.9, 0.8)], -1).astype(np.float32)


def _fits(path, data, **hdr):
    from astropy.io import fits
    h = fits.Header()
    for k, v in hdr.items():
        h[k] = v
    fits.writeto(str(path), data, h, overwrite=True)
    return str(path)


def test_reads_a_foreign_fits_and_scales_0_to_1_floats(tmp_path):
    img = _sky() / 65535.0                                      # Siril-style 0..1 float
    p = _fits(tmp_path / 'm31.fits', np.moveaxis(img, -1, 0).astype(np.float32), STACKCNT=40)
    rgb, hdr, notes = si.load_stack_any(p)
    assert rgb.shape == (H, W, 3) and rgb.dtype == np.float32
    assert notes['external'] and notes['scaled'] == si.FULL_SCALE
    assert np.allclose(rgb, img * 65535.0, rtol=1e-4, atol=0.05)
    assert hdr['STACKCNT'] == 40 and 'warning' not in notes


def test_reads_a_uint16_tiff_and_a_mono_fits(tmp_path):
    tifffile = pytest.importorskip('tifffile')
    img = np.clip(_sky(1), 0, 65535).astype(np.uint16)
    p = tmp_path / 'stack.tif'
    tifffile.imwrite(str(p), img, photometric='rgb')
    rgb, _, notes = si.load_stack_any(str(p))
    assert rgb.shape == (H, W, 3) and notes['scaled'] == 1.0 and not notes['mono']
    assert np.array_equal(rgb, img.astype(np.float32))
    mono = _fits(tmp_path / 'mono.fits', _sky(2)[..., 0])
    rgb, _, notes = si.load_stack_any(mono)
    assert notes['mono'] and np.array_equal(rgb[..., 0], rgb[..., 2])


def test_eight_bit_pictures_are_refused(tmp_path):
    from PIL import Image
    p = tmp_path / 'final.jpg'
    Image.fromarray(np.zeros((20, 20, 3), np.uint8)).save(p)
    with pytest.raises(si.NotAStackError, match='already stretched'):
        si.load_stack_any(str(p))
    tifffile = pytest.importorskip('tifffile')
    q = tmp_path / 'final8.tif'
    tifffile.imwrite(str(q), np.zeros((20, 20, 3), np.uint8), photometric='rgb')
    with pytest.raises(si.NotAStackError, match='8-bit'):
        si.load_stack_any(str(q))


def test_a_stretched_looking_image_gets_a_warning_not_a_refusal(tmp_path):
    # a heavily stretched picture saved as 16 bits: the sky lifted, the stars squashed
    lin = _sky(3)
    x = np.clip((lin - 900) / 30000, 0, 1)
    stretched = (np.arcsinh(x * 2000) / np.arcsinh(2000) * 65535).astype(np.float32)
    p = _fits(tmp_path / 'done.fits', np.moveaxis(stretched, -1, 0))
    _, _, notes = si.load_stack_any(p)
    assert 'warning' in notes and 'stretched' in notes['warning']
    _, _, ok = si.load_stack_any(_fits(tmp_path / 'lin.fits', np.moveaxis(lin, -1, 0)))
    assert 'warning' not in ok


def test_originstack_stacks_keep_their_own_loader(tmp_path):
    p = _fits(tmp_path / 'own.fits', np.moveaxis(_sky(4), -1, 0), RAWSTACK=True, NFRAMES=12)
    rgb, hdr, notes = si.load_stack_any(p)
    assert notes == {'external': False} and hdr['NFRAMES'] == 12 and rgb.shape == (H, W, 3)


def test_origin_session_gives_pointing_scale_and_name(tmp_path):
    info = {'StackedInfo': {'objectName': 'Black Eye Galaxy', 'imageWidth': 3056,
                            'imageHeight': 2048, 'fovX': 0.0218, 'fovY': 0.0146,
                            'celestial': {'first': 3.3898, 'second': 0.3790},
                            'stackedDepth': 28}}
    (tmp_path / 'info.json').write_text(json.dumps(info))
    from astropy.io import fits
    hdr = fits.Header()
    added = si.position_hint(str(tmp_path / 'FinalStackedMaster.tiff'), hdr)
    assert set(added) >= {'RA', 'DEC', 'CDELT1', 'OBJECT'}
    assert hdr['OBJECT'] == 'Black Eye Galaxy'
    assert abs(hdr['RA'] - np.degrees(3.3898)) < 1e-6 and abs(hdr['DEC'] - np.degrees(0.3790)) < 1e-6
    assert abs(hdr['CDELT1'] * 3600 - np.degrees(0.0218) / 3056 * 3600) < 1e-6
    from src.local_solve import hint_from_header
    hint = hint_from_header(hdr, (2048, 3056))
    assert hint is not None and hint.scale and abs(hint.scale - hdr['CDELT1'] * 3600) < 1e-6


# ── what a drop means ───────────────────────────────────────────────────

def test_drop_of_a_stack_opens_it_a_light_names_its_folder(tmp_path):
    tifffile = pytest.importorskip('tifffile')
    sess = tmp_path / 'session'
    sess.mkdir()
    light = _fits(sess / 'Light00001.fits', np.zeros((8, 8), np.float32))
    origin = sess / 'FinalStackedMaster.tiff'
    tifffile.imwrite(str(origin), np.zeros((8, 8, 3), np.uint16), photometric='rgb')
    dark = _fits(sess / 'master_dark.fits', np.zeros((8, 8), np.float32), NCOMBINE=20)
    own = _fits(tmp_path / 'run.fits', np.zeros((3, 8, 8), np.float32), RAWSTACK=True)
    counted = _fits(tmp_path / 'm42.fits', np.zeros((3, 8, 8), np.float32), STACKCNT=55)
    loose = tmp_path / 'export.tif'
    tifffile.imwrite(str(loose), np.zeros((8, 8, 3), np.uint16), photometric='rgb')
    among = sess / 'Light00002.tif'
    tifffile.imwrite(str(among), np.zeros((8, 8), np.uint16))
    assert stack_from_drop([str(origin)]) == str(origin)
    assert stack_from_drop([own]) == own and stack_from_drop([counted]) == counted
    assert stack_from_drop([str(loose)]) == str(loose)
    for not_a_stack in ([light], [dark], [str(among)], [str(sess)], [str(origin), light]):
        assert stack_from_drop(not_a_stack) is None
    assert folder_from_drop([light]) == str(sess)


# ── --from-stack end to end on a foreign stack ──────────────────────────

def test_from_stack_runs_phase4_on_a_foreign_tiff(tmp_path):
    tifffile = pytest.importorskip('tifffile')
    from src import cli
    from src.pipeline import _stack_frame_count, postprocess_from_stack
    img = np.clip(_sky(5) + 3000, 0, 65535).astype(np.uint16)   # on a pedestal, as the Origin's
    p = tmp_path / 'foreign_stack.tif'
    tifffile.imwrite(str(p), img, photometric='rgb')
    out = str(tmp_path / 'out.fits')
    args = cli.parse_args(['--from-stack', str(p), '-o', out, '--offline'])
    cli.apply_post_parse_setup(args)
    result = postprocess_from_stack(str(p), out, args)
    assert result.shape == (H, W, 3) and np.isfinite(result).all()
    assert os.path.isfile(str(tmp_path / 'out.jpg'))
    assert os.path.isfile(str(p)) and tifffile.imread(str(p)).dtype == np.uint16   # untouched
    from astropy.io import fits
    assert _stack_frame_count(fits.Header({'NCOMBINE': 7}), None) == 7
    assert _stack_frame_count(fits.Header(), type('S', (), {'stacked_depth': 28})()) == 28
    assert _stack_frame_count(fits.Header(), None) == 1


def test_phase4_steps_can_be_switched_after_a_from_stack_run(tmp_path):
    """The desktop app's step switches: registered by --from-stack as after a full run."""
    tifffile = pytest.importorskip('tifffile')
    from src import cli
    from src.pipeline import postprocess_from_stack
    from src.ui_events import get_ui_events
    img = np.clip(_sky(6) + 2000, 0, 65535).astype(np.uint16)
    p = tmp_path / 'other_stack.tif'
    tifffile.imwrite(str(p), img, photometric='rgb')
    out = str(tmp_path / 'o.fits')
    args = cli.parse_args(['--from-stack', str(p), '-o', out, '--offline'])
    cli.apply_post_parse_setup(args)
    ui = get_ui_events()
    was = ui.active
    ui.active = True
    try:
        ui.run_started()
        postprocess_from_stack(str(p), out, args)
        assert ui.snapshot()['postprocess']                  # a session to redo is kept
        jpeg = ui.rerun_postprocess({'background'})          # background extraction off
        assert jpeg is not None and jpeg[:2] == b'\xff\xd8'
    finally:
        ui.active = was


def test_originstack_post_processed_exports_are_refused_with_the_file_to_open(tmp_path):
    tifffile = pytest.importorskip('tifffile')
    _fits(tmp_path / 'm42.fits', np.moveaxis(_sky(7), -1, 0), RAWSTACK=True)
    export = tmp_path / 'm42.tiff'                       # what --export tiff writes beside it
    tifffile.imwrite(str(export), np.clip(_sky(7), 0, 65535).astype(np.uint16), photometric='rgb')
    with pytest.raises(si.NotAStackError, match='open m42.fits'):
        si.load_stack_any(str(export))
    old = _fits(tmp_path / 'old_run.fits', np.moveaxis(_sky(8), -1, 0), CREATOR='originstack.py')
    with pytest.raises(si.NotAStackError, match='not its linear stack'):
        si.load_stack_any(old)
    comet = _fits(tmp_path / 'c_comet.fits', np.moveaxis(_sky(9), -1, 0),
                  CREATOR='originstack.py comet_mode')
    assert si.load_stack_any(comet)[2]['external']        # linear: accepted
