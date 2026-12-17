"""A folder holding only camera RAW, TIFF or XISF lights (no FITS, no session
subfolders) is a single-folder run, not "No FITS files found"."""
import numpy as np
from astropy.io import fits

from src.cli import _root_has_other_images, parse_args, process_directory


def test_raw_tiff_xisf_count(tmp_path):
    assert not _root_has_other_images(str(tmp_path))
    for name in ('IMG_0001.CR2', 'light.tif', 'light.xisf', 'DSC0001.ARW'):
        d = tmp_path / name.split('.')[-1]
        d.mkdir()
        (d / name).write_bytes(b'\0' * 16)
        assert _root_has_other_images(str(d)), name


def test_fits_metadata_and_folders_do_not_count(tmp_path):
    hdu = fits.PrimaryHDU(np.zeros((4, 4), np.float32))
    hdu.writeto(tmp_path / 'light.fits')
    (tmp_path / '._IMG_0001.CR2').write_bytes(b'\0' * 16)   # macOS resource fork
    (tmp_path / 'stack.tif').mkdir()                        # a folder, not a file
    assert not _root_has_other_images(str(tmp_path))


def test_raw_folder_reaches_discovery(tmp_path, capsys):
    """Without rawpy the run says what is missing instead of 'No FITS files found'."""
    src = tmp_path / 'lights'
    src.mkdir()
    for i in range(3):
        (src / f'IMG_{i:04d}.CR2').write_bytes(b'\0' * 64)
    out = tmp_path / 'o.fits'
    args = parse_args(['-d', str(src), '-o', str(out)])
    try:
        process_directory(str(src), str(out), args)
    except SystemExit as e:
        assert 'No FITS files found' not in str(e)
    printed = capsys.readouterr().out
    assert 'Mode: Single folder' in printed
    assert 'No FITS files found' not in printed
