"""A project folder laid out the Siril / DeepSkyStacker way: lights/, darks/, flats/,
biases/, and that program's results (a Siril 0.99 stack carries no frame count) in the
folder itself. The lights come from lights/, the type folders are its calibration."""
import argparse

import numpy as np
from astropy.io import fits

from src import frame_discovery as fd
from src.cli import _load_calibration_dir, _root_has_input_fits, _split_off_calibration_dirs


def _write(path, shape=(8, 8), **keys):
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(np.full(shape, 200, np.uint16))
    for k, v in keys.items():
        hdu.header[k] = v
    hdu.writeto(path)


def _project(root):
    # files that name no type, as a DSLR's IMG_1234 frames do
    for i in range(3):
        _write(root / 'lights' / f'IMG_{7100 + i}.fits', EXPTIME=60.0)
    for kind in ('darks', 'flats', 'biases'):
        _write(root / kind / 'IMG_0001.fits', EXPTIME=60.0)
    # Siril's result in the folder itself: an RGB cube with no NCOMBINE/STACKCNT
    _write(root / 'result.fit', shape=(3, 8, 8), PROGRAM='Siril v0.99.8.1', EXPTIME=6135.0)


def test_lights_subfolder_is_found_only_with_lights(tmp_path):
    _project(tmp_path)
    assert fd.lights_subfolder(str(tmp_path)) == str(tmp_path / 'lights')
    empty = tmp_path / 'other'
    (empty / 'lights').mkdir(parents=True)
    assert fd.lights_subfolder(str(empty)) is None
    assert fd.lights_subfolder(str(tmp_path / 'nope')) is None


def test_type_folders_beside_lights_are_calibration(tmp_path, capsys):
    _project(tmp_path)
    assert _root_has_input_fits(str(tmp_path))      # the Siril result looks like a light
    subdirs = [str(tmp_path / d) for d in ('biases', 'darks', 'flats', 'lights')]
    args = argparse.Namespace(cal_dir=None)
    assert _split_off_calibration_dirs(subdirs, args, root_has_lights=False) == [str(tmp_path / 'lights')]
    assert args._auto_cal_dirs == [str(tmp_path / d) for d in ('biases', 'darks', 'flats')]
    cal = _load_calibration_dir(args)
    assert (len(cal['dark']), len(cal['flat']), len(cal['bias'])) == (1, 1, 1)


def test_without_a_lights_folder_nothing_changes(tmp_path):
    # no lights/ beside it: as before, a folder of untyped files counts as a session
    _write(tmp_path / 'night1' / 'IMG_1.fits', EXPTIME=60.0)
    _write(tmp_path / 'darks' / 'IMG_2.fits', EXPTIME=60.0)
    sessions, cal, _ = fd.scan_session_tree([str(tmp_path / 'night1'), str(tmp_path / 'darks')],
                                            root_has_lights=False)
    assert sessions == [str(tmp_path / 'darks'), str(tmp_path / 'night1')] and cal == []


def test_target_name_comes_from_the_project_folder(tmp_path):
    from src.target_inference import _folder_to_label
    assert _folder_to_label(str(tmp_path / 'Pleiades' / 'lights')) == 'Pleiades'
    assert _folder_to_label(str(tmp_path / 'M45_2022-03-02' / 'Light')) == 'M45'


def test_raw_files_without_rawpy_are_named(tmp_path, monkeypatch, capsys):
    (tmp_path / 'IMG_1.CR2').write_bytes(b'x')
    (tmp_path / 'IMG_2.cr2').write_bytes(b'x')
    monkeypatch.setattr(fd, '_RAW_NOTED', set())
    fd._note_raw_without_rawpy(str(tmp_path), ('.cr2',))
    fd._note_raw_without_rawpy(str(tmp_path), ('.cr2',))       # once per folder
    out = capsys.readouterr().out
    assert out.count('2 camera RAW file(s)') == 1 and 'pip install rawpy' in out
