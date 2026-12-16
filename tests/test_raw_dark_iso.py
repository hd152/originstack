"""With DSLR / mirrorless RAW lights, darks from another ISO are dropped (they left dark
streaks on the Canon EOS 40D set, PR #397); FITS cameras such as the Origin keep theirs,
because leaving the Origin's ISO 200 dark out of ISO 500 sessions was measured worse."""
import argparse

import numpy as np
from astropy.io import fits

from src.cli import _build_masters
from src.frame_discovery import drop_raw_darks_of_another_setting
from src.models import FrameInfo

SHAPE = (16, 16)


def _info(name, iso=None, exptime=75.0, kind='dark'):
    hdr = {'EXPTIME': exptime, 'NAXIS1': SHAPE[1], 'NAXIS2': SHAPE[0]}
    if iso is not None:
        hdr['ISOSPEED'] = iso
    return FrameInfo(path=name, type=kind, header=hdr)


def _raw_lights(iso=640, n=5):
    return [_info(f'IMG_{i:04d}.CR2', iso=iso, kind='light') for i in range(n)]


def _fits_dark(tmp_path, name, iso, level=500.0, exptime=45.0, seed=0):
    data = (level + np.random.default_rng(seed).normal(0, 1.0, SHAPE)).astype(np.float32)
    path = str(tmp_path / name)
    fits.writeto(path, data, header=fits.Header({'EXPTIME': exptime}), overwrite=True)
    return FrameInfo(path=path, type='dark',
                     header={'EXPTIME': exptime, 'ISO': iso, 'NAXIS1': SHAPE[1], 'NAXIS2': SHAPE[0]})


class TestDropRawDarksOfAnotherSetting:
    def test_raw_lights_drop_darks_of_another_iso(self, capsys):
        darks = [_info(f'IMG_9{i:03d}.CR2', iso=1600, exptime=45.0) for i in range(4)]
        assert drop_raw_darks_of_another_setting(_raw_lights(640), darks) == []
        out = capsys.readouterr().out
        assert 'calibrated without a dark' in out and 'ISO 1600' in out and 'ISO 640' in out

    def test_raw_lights_keep_darks_at_their_iso(self, capsys):
        same = [_info(f'IMG_8{i:03d}.CR2', iso=640.0, exptime=45.0) for i in range(3)]   # 640.0 == 640
        other = [_info(f'IMG_9{i:03d}.CR2', iso=1600, exptime=45.0) for i in range(2)]
        assert drop_raw_darks_of_another_setting(_raw_lights(640), same + other) == same
        assert 'dropped 2/5 darks' in capsys.readouterr().out

    def test_all_darks_at_the_lights_iso_are_left_alone(self, capsys):
        darks = [_info(f'IMG_8{i:03d}.CR2', iso=1600, exptime=45.0) for i in range(3)]
        assert drop_raw_darks_of_another_setting(_raw_lights(1600), darks) == darks
        assert capsys.readouterr().out == ''

    def test_darks_without_a_recorded_iso_are_kept(self):
        darks = [_info('dark1.fits'), _info('dark2.fits', iso=1600)]
        assert drop_raw_darks_of_another_setting(_raw_lights(640), darks) == darks[:1]

    def test_lights_without_a_recorded_iso_keep_every_dark(self):
        lights = [_info(f'IMG_{i:04d}.NEF', kind='light') for i in range(3)]
        darks = [_info('d.NEF', iso=1600)]
        assert drop_raw_darks_of_another_setting(lights, darks) == darks

    def test_fits_lights_keep_darks_of_another_iso(self, capsys):
        """The Origin: ISO 500 lights with the scope's ISO 200 dark."""
        lights = [_info(f'Light_{i:04d}.fits', iso=500, kind='light') for i in range(5)]
        darks = [_info('dark.fits', iso=200)]
        assert drop_raw_darks_of_another_setting(lights, darks) == darks
        assert capsys.readouterr().out == ''

    def test_mostly_fits_lights_count_as_fits(self):
        lights = [_info(f'Light_{i}.fits', iso=500, kind='light') for i in range(3)] + _raw_lights(500, n=1)
        darks = [_info('dark.fits', iso=200)]
        assert drop_raw_darks_of_another_setting(lights, darks) == darks

    def test_empty_inputs(self):
        assert drop_raw_darks_of_another_setting([], [_info('d.CR2', iso=1)]) == [_info('d.CR2', iso=1)]
        assert drop_raw_darks_of_another_setting(_raw_lights(), []) == []


class TestBuildMasters:
    def _args(self):
        return argparse.Namespace(auto=False, master_method='median', dark_temp_model=False,
                                  flat_from_lights=False, _explicit_cli_dests=set())

    def test_raw_session_with_darks_of_another_iso_runs_without_a_dark(self, tmp_path):
        darks = [_fits_dark(tmp_path, f'dark{i}.fits', iso=1600, seed=i) for i in range(3)]
        frames = {'light': _raw_lights(640), 'bias': [], 'dark': darks, 'flat': []}
        masters = _build_masters(frames, args=self._args())
        assert masters['dark'] is None

    def test_raw_session_with_matching_darks_keeps_them(self, tmp_path):
        darks = [_fits_dark(tmp_path, f'dark{i}.fits', iso=640, seed=i) for i in range(3)]
        frames = {'light': _raw_lights(640), 'bias': [], 'dark': darks, 'flat': []}
        masters = _build_masters(frames, args=self._args())
        assert masters['dark'] is not None

    def test_fits_session_keeps_its_dark_of_another_iso(self, tmp_path):
        lights = [_info(f'Light_{i:04d}.fits', iso=500, kind='light') for i in range(5)]
        darks = [_fits_dark(tmp_path, 'dark.fits', iso=200)]
        frames = {'light': lights, 'bias': [], 'dark': darks, 'flat': []}
        masters = _build_masters(frames, args=self._args())
        assert masters['dark'] is not None
