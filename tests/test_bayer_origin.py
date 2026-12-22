"""XBAYROFF / YBAYROFF / ROWORDER: the pattern the pipeline debayers with, against what Siril
1.4.5 did with the same files (siril-cli ``calibrate_single -debayer``, 2026-12-22): an RGGB
mosaic stored from row 0, R 20000, G 10000, B 4000, with every combination in its header."""
import numpy as np
import pytest
from astropy.io import fits

from src.filter_sets import annotate_header
from src.frame_discovery import discover_frames
from src.io_fits import load_frame, read_fits_be16

LEVEL = {'R': 20000, 'G': 10000, 'B': 4000}
# (dx, dy) -> the medians Siril's R and B planes had, for a pattern taken from stored row 0
RGGB, SHIFTED, BGGR = (20000, 4000), (10000, 10000), (4000, 20000)
SIRIL = {
    # (height even?, ROWORDER): {(XBAYROFF, YBAYROFF): (R, B)}
    (True, None): {(0, 0): RGGB, (1, 0): SHIFTED, (0, 1): SHIFTED, (1, 1): BGGR},
    (True, 'TOP-DOWN'): {(0, 0): RGGB, (1, 0): SHIFTED, (0, 1): SHIFTED, (1, 1): BGGR},
    (True, 'BOTTOM-UP'): {(0, 0): SHIFTED, (1, 0): BGGR, (0, 1): RGGB, (1, 1): SHIFTED},
    (False, None): {(0, 0): RGGB, (1, 0): SHIFTED, (0, 1): SHIFTED, (1, 1): BGGR},
    (False, 'TOP-DOWN'): {(0, 0): RGGB, (1, 0): SHIFTED, (0, 1): SHIFTED, (1, 1): BGGR},
    (False, 'BOTTOM-UP'): {(0, 0): RGGB, (1, 0): SHIFTED, (0, 1): SHIFTED, (1, 1): BGGR},
}


def _mosaic(pattern, h, w=96):
    a = np.empty((h, w), np.uint16)
    for r in (0, 1):
        for c in (0, 1):
            a[r::2, c::2] = LEVEL[pattern[2 * r + c]]
    return a


def _header(roworder, off, h, pattern='RGGB'):
    hdr = {'BAYERPAT': pattern, 'NAXIS2': h}
    if roworder:
        hdr['ROWORDER'] = roworder
    if off is not None:
        hdr['XBAYROFF'], hdr['YBAYROFF'] = off
    return hdr


@pytest.mark.parametrize('even,roworder', list(SIRIL))
def test_pattern_agrees_with_siril(even, roworder):
    h = 64 if even else 65
    data = _mosaic('RGGB', h)
    for off, want in [(None, SIRIL[even, roworder][0, 0]), *SIRIL[even, roworder].items()]:
        hdr = _header(roworder, off, h)
        annotate_header('x.fits', hdr)
        got = hdr['BAYERPAT']
        site = {k: divmod(got.index(k), 2) for k in 'RB'}
        planes = tuple(int(np.median(data[r::2, c::2])) for r, c in (site['R'], site['B']))
        assert planes == want, (h, roworder, off, got)


def test_a_second_pass_changes_nothing():
    hdr = _header('BOTTOM-UP', (1, 0), 64)
    annotate_header('x.fits', hdr)
    once = dict(hdr)
    annotate_header('x.fits', hdr)
    assert hdr == once and hdr['_BAYERPAT_FILE'] == 'RGGB'


@pytest.mark.parametrize('extra', [{}, {'XBAYROFF': 0, 'YBAYROFF': 0}, {'ROWORDER': 'TOP-DOWN'},
                                   {'XBAYROFF': 2}, {'XBAYROFF': ''}])
def test_headers_without_a_shift_are_untouched(extra):
    for pattern in ('RGGB', 'GBRG', 'MONO', ''):
        hdr = {'BAYERPAT': pattern, 'NAXIS2': 64, **extra}
        before = dict(hdr)
        annotate_header('x.fits', hdr)
        assert hdr == before


@pytest.mark.parametrize('compressed', [False, True])
def test_every_loader_and_discovery_agree(tmp_path, compressed):
    """A subframe that starts on an odd column: stored GRBG, named RGGB with XBAYROFF 1."""
    data = _mosaic('GRBG', 64)
    hdr = fits.Header()
    hdr['BAYERPAT'], hdr['XBAYROFF'], hdr['YBAYROFF'] = 'RGGB', 1, 1
    hdr['ROWORDER'] = 'BOTTOM-UP'               # flips the rows back: only the column shifts
    if compressed:
        path = str(tmp_path / 'Light_001.fits.fz')
        fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data, hdr)]).writeto(path)
    else:
        path = str(tmp_path / 'Light_001.fits')
        fits.PrimaryHDU(data, hdr).writeto(path)
        assert read_fits_be16(path)[2]['BAYERPAT'] == 'GRBG'
    assert load_frame(path)[1]['BAYERPAT'] == 'GRBG'
    assert discover_frames(str(tmp_path))['light'][0].header['BAYERPAT'] == 'GRBG'
