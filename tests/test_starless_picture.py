"""--remove-stars gives a starless *picture*, not only data: the nn starless FITS is a linear
stack --from-stack opens, Phase 4 runs on it for <stem>_starless.jpg, and the desktop's
"Show without stars" shows the run's own starless image."""
import os

import numpy as np
import pytest
from astropy.io import fits

from src import postprocess as pp
from src import star_n2n as sn
from src.cli import parse_args
from src.models import ProcessingStats


def _image(seed=0, h=160, w=224):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.empty((h, w, 3), np.float32)
    for c in range(3):
        img[..., c] = 200 + 0.02 * xx + 40 * np.exp(-((yy - 80) ** 2 + (xx - 90) ** 2) / 3000.0)
    for _ in range(40):
        y, x = rng.uniform(10, h - 10), rng.uniform(10, w - 10)
        img += (rng.uniform(200, 3000) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 4.5))[..., None]
    return img + rng.normal(0, 5, img.shape).astype(np.float32)


def _args(tmp_path, method, *extra):
    args = parse_args(['-d', '.', '-o', str(tmp_path / 's.fits'), '--remove-stars',
                       '--remove-stars-method', method, '--skip-step', 'background', *extra])
    args._diagnostic_dir = None
    return args


def test_nn_run_post_processes_the_starless_stack(tmp_path, monkeypatch):
    calls = []

    def fake_nn(img, *a, **k):
        calls.append(1)
        return img * 0.5, img * 0.5
    monkeypatch.setattr(sn, 'remove_stars_nn', fake_nn)
    monkeypatch.setattr(sn, 'model_available', lambda path=None: True)
    args = _args(tmp_path, 'nn')
    img = _image()
    out = pp.postprocess_stack(img.copy(), args, [], ProcessingStats())
    assert len(calls) == 1                       # the second pass does not remove stars again
    sl = args._starless_final
    assert sl is not None and sl.shape == out.shape and np.isfinite(sl).all()
    assert not np.allclose(sl, img * 0.5)        # post-processed, not the linear starless
    path = args._starless_linear_path
    assert path == str(tmp_path / 's_starless.fits')
    hdr = fits.getheader(path)
    assert hdr['RAWSTACK'] and hdr['STARLESS'] and hdr['CREATOR'].startswith('originstack')
    assert [p for p in os.listdir(tmp_path) if p != 's_starless.fits'] == []   # nothing else written


def test_inpaint_run_keeps_its_starless_picture(tmp_path, monkeypatch):
    monkeypatch.setattr('src.star_removal.remove_stars', lambda img, s, f, **k: (img * 0.9, 3))
    args = _args(tmp_path, 'inpaint')
    out = pp.postprocess_stack(_image(1), args, [], ProcessingStats())
    assert args._starless_final is not None and args._starless_final.shape == out.shape
    assert args._starless_linear_path is None    # inpaint's sidecar is not a linear stack


def test_starless_fits_opens_with_from_stack_and_keeps_colour(tmp_path):
    from src.stack_input import _refuse_own_processed
    args = _args(tmp_path, 'nn')
    args._colcal_scales = (1.1, 1.0, 0.9)
    path = pp._save_sidecar_fits(_image(2), args.output, '_starless',
                                 header=pp.starless_linear_header(args))
    _refuse_own_processed(path)                  # raises NotAStackError if refused
    hdr = fits.getheader(path)
    assert hdr['COLCAL'] and hdr['COLCAL_R'] == pytest.approx(1.1)
    main = fits.Header()
    main['NFRAMES'] = 42
    main['CREATOR'] = 'originstack.py'
    main['NAXIS1'] = 9999
    pp.complete_starless_header(path, main)
    hdr = fits.getheader(path)
    assert hdr['NFRAMES'] == 42 and hdr['CREATOR'] == 'originstack.py starless'
    assert hdr['NAXIS1'] == 224
    assert fits.getdata(path).shape == (3, 160, 224)


def test_starless_header_drops_the_input_scaling(tmp_path):
    base = fits.Header()
    base['BZERO'] = 32768
    base['BSCALE'] = 1
    base['RAWSTACK'] = True
    base['CTYPE1'] = 'RA---TAN'
    args = _args(tmp_path, 'nn')
    hdr = pp.starless_linear_header(args, base=base)
    assert 'BZERO' not in hdr and hdr['CTYPE1'] == 'RA---TAN'
    path = pp._save_sidecar_fits(_image(3), args.output, '_starless', header=hdr)
    np.testing.assert_allclose(fits.getdata(path)[0], _image(3)[..., 0], rtol=1e-6)


def test_save_final_preview_writes_the_starless_picture(tmp_path):
    from src.pipeline import save_final_preview
    args = _args(tmp_path, 'nn')
    img = _image(4)
    args._starless_final = img * 0.5
    save_final_preview(img, str(tmp_path / 's.jpg'), args)
    assert (tmp_path / 's.jpg').is_file() and (tmp_path / 's_starless.jpg').is_file()


def test_save_final_preview_skips_a_mismatched_starless_image(tmp_path):
    from src.pipeline import save_final_preview
    args = _args(tmp_path, 'nn')
    img = _image(5)
    args._starless_final = img[:10]
    save_final_preview(img, str(tmp_path / 's.jpg'), args)
    assert not (tmp_path / 's_starless.jpg').exists()


def test_desktop_toggle_shows_the_runs_starless_image(tmp_path, monkeypatch):
    from src.ui_events import UIEvents
    ui = UIEvents()
    ui.active = True
    img = _image(6)
    sl = img * 0.5
    calls = []
    monkeypatch.setattr('src.star_removal.starless_from_image',
                        lambda rgb, *a, **k: calls.append(1) or rgb)
    ui.remember_final_preview(img, str(tmp_path / 's.jpg'), _args(tmp_path, 'nn'), starless_img=sl)
    assert ui._final_src['starless_img'] is sl
    data = ui.starless_view(True)
    assert data[:2] == b'\xff\xd8' and calls == []          # no inpaint on the finished image
