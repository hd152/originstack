"""Camera profiles (src/camera_profile.py): identification, the raw-gain estimator,
the per-session check of the shipped gain, and its place in photometry's gain order."""
import argparse

import numpy as np
import pytest

from src import camera_profile as cp
from src.photometry import _read_gain, poisson_coefficients


def _hdr(**kw):
    h = {'CAMERA': 'Origin178-932f562381e97ce70', 'ISOSPEED': 200, 'CREATOR': 'Origin 1.4.6084',
         'NAXIS1': 3056, 'NAXIS2': 2048, 'BAYERPAT': 'RGGB', 'EGAIN': 0.07417014}
    h.update(kw)
    return h


def test_identify_origin_header():
    cam = cp.identify(_hdr())
    assert cam.model == 'Origin178' and cam.unit == '932f562381e97ce70'
    assert cam.iso == 200 and cam.firmware == 'Origin 1.4.6084'


def test_serial_number_is_never_shown():
    assert cp.identify(_hdr()).label == 'Origin178'
    assert cp.identify(_seestar_hdr()).label == 'SeestarS50'
    for name, shown in (('Origin178-932f562381e97ce70', 'Origin178'), ('S50_0ec34802', 'S50'),
                        ('S50 Pro_b884f566', 'S50 Pro'), ('S50_0ec34802 / Seestar S50, 2.39"/px',
                                                          'S50 / Seestar S50, 2.39"/px'),
                        ('ZWO ASI2600MC Pro', 'ZWO ASI2600MC Pro'), ('QHY-268M', 'QHY-268M'),
                        ('Canon EOS 40D', 'Canon EOS 40D'), ('', ''), (None, '')):
        assert cp.without_serial(name) == shown


def test_identify_unknown_and_missing():
    assert cp.identify({}) is None
    assert cp.identify(None) is None
    cam = cp.identify({'CAMERA': 'ZWO ASI2600MC'})
    assert cam.unit is None and cp.load_profile(cam.model) is None


def test_shipped_profile_and_geometry_check():
    cam = cp.identify(_hdr())
    prof = cp.profile_for(cam, (2048, 3056))
    assert prof is not None
    assert cp.table_gain(prof, 200) == pytest.approx(0.0165)
    assert cp.table_gain(prof, 500) == pytest.approx(0.0064)
    assert cp.table_gain(prof, 2000) is None          # not measured: no guess
    assert cp.profile_for(cam, (1080, 1920)) is None  # binned/cropped frames: not this mode


def _poisson_pair(gain, sky_e, pedestal=4990.0, step=16.0, floor_sd=0.0, shape=(400, 600), seed=1):
    """Two raw frames: photons ~ Poisson(sky_e * vignetting), ADU = e/gain + pedestal +
    read noise, quantised to ``step`` ADU like the Origin's stepped values."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    vig = 1.0 - 0.3 * (((yy - shape[0] / 2) / shape[0]) ** 2 + ((xx - shape[1] / 2) / shape[1]) ** 2)
    out = []
    for _ in range(2):
        e = rng.poisson(sky_e * vig)
        adu = e / gain + pedestal + rng.normal(0, floor_sd, shape)
        out.append((np.round(adu / step) * step).astype(np.float32))
    return out


def test_raw_pair_gain_recovers_gain_through_quantisation():
    a, b = _poisson_pair(0.0165, sky_e=150.0)    # ~9000 ADU over the pedestal
    g = cp.raw_pair_gain(a, b, 'RGGB', 4990.0)
    assert np.allclose(g, 0.0165, rtol=0.03), g


def test_floor_correction_on_a_dim_sky():
    # read + dark noise in the variance makes a dim sky read low; the floor removes it
    sd = 120.0
    a, b = _poisson_pair(0.0165, sky_e=45.0, floor_sd=sd, seed=3)    # ~2700 ADU of sky
    raw = np.nanmedian(cp.raw_pair_gain(a, b, 'RGGB', 4990.0))
    fixed = np.nanmedian(cp.raw_pair_gain(a, b, 'RGGB', 4990.0, floor_var=[sd * sd] * 3))
    assert raw < 0.0165 * 0.95
    assert fixed == pytest.approx(0.0165, rel=0.04)


def test_verify_gain_flags_a_mismatch(monkeypatch):
    prof = cp.load_profile('Origin178')
    monkeypatch.setattr(cp, 'measure_raw_gain', lambda *a, **k: np.array([0.030, 0.031, 0.030]))
    g_tab, g_meas, ok = cp.verify_gain(prof, 200, ['a', 'b', 'c'], 'RGGB')
    assert g_tab == pytest.approx(0.0165) and g_meas == pytest.approx(0.030) and not ok
    monkeypatch.setattr(cp, 'measure_raw_gain', lambda *a, **k: np.array([0.0163, 0.0166, 0.0164]))
    assert cp.verify_gain(prof, 200, ['a', 'b', 'c'], 'RGGB')[2]


class _F:
    def __init__(self, header, path='x.fits'):
        self.header, self.path = header, path


def test_resolve_camera(monkeypatch):
    args = argparse.Namespace()
    info = cp.resolve_camera([_F(_hdr())], args)
    assert info['gain'] == pytest.approx(0.0165) and args._camera is info
    monkeypatch.setattr(cp, 'verify_gain', lambda *a, **k: (0.0165, 0.031, False))
    info = cp.resolve_camera([_F(_hdr())], args, verify=True)
    assert info['gain'] is None and info['gain_measured'] == pytest.approx(0.031)
    # a camera without a profile is recorded, without a gain, so profile-specific steps
    # know to stay off (it used to leave no record at all)
    other = cp.resolve_camera([_F({'CAMERA': 'Other-12345678', 'ISOSPEED': 200})], args)
    assert other['model'] == 'Other' and other['gain'] is None and not other['profiled']
    assert args._camera is other
    # no CAMERA keyword: nothing to record
    assert cp.resolve_camera([_F({'ISOSPEED': 200})], args) is None
    assert args._camera is None


def test_other_origin_platform_cameras_are_named(capsys):
    args = argparse.Namespace()
    info = cp.resolve_camera([_F({'CAMERA': 'ASI294MC-0123456789abcdef', 'ISOSPEED': 200,
                                  'NAXIS1': 4144, 'NAXIS2': 2822})], args)
    out = capsys.readouterr().out
    assert info['model'] == 'ASI294MC' and info['gain'] is None
    assert 'Origin platform supports' in out and 'no measured profile yet' in out


def test_origin_mark2_measured_profile(capsys):
    """The Mark II (Origin678C) profile is measured (one unit, ISO 200, 500 and 1000): the gain
    per stored ADU sits about 6% under EGAIN / 25, since EGAIN is per ADC count and each
    count is stored as 25 ADU."""
    prof = cp.load_profile('Origin678C')
    assert not prof.get('provisional') and prof['bayer'] == 'GBRG'
    for iso in ('500', '1000'):
        entry = prof['iso'][iso]
        assert entry['gain_e_per_adu'] == pytest.approx(entry['header_egain'] / 25 * 0.944, rel=0.01)
        assert len(entry['noise_floor_var_adu2']) == 3 and 4900 < entry['pedestal_adu'] < 5100
    args = argparse.Namespace()
    hdr = {'CAMERA': 'Origin678C-0123456789abcdef', 'ISOSPEED': 1000,
           'NAXIS1': 3856, 'NAXIS2': 2180, 'EGAIN': 0.2793}
    info = cp.resolve_camera([_F(hdr)], args)
    out = capsys.readouterr().out
    assert info['profiled'] and not info.get('provisional')
    assert info['gain'] == pytest.approx(0.01055)
    assert 'provisional profile' not in out and 'header EGAIN 0.2793 ignored' in out
    info = cp.resolve_camera([_F(dict(hdr, ISOSPEED=500, EGAIN=0.5586))], args)
    assert info['gain'] == pytest.approx(0.02109)
    # ISO 200 from a twilight fit: about 8% under EGAIN / 25
    entry = prof['iso']['200']
    assert entry['gain_e_per_adu'] == pytest.approx(entry['header_egain'] / 25 * 0.922, rel=0.01)
    info = cp.resolve_camera([_F(dict(hdr, ISOSPEED=200, EGAIN=1.3965))], args)
    assert info['gain'] == pytest.approx(0.0515)
    # an ISO with no entry: no gain from the table
    info = cp.resolve_camera([_F(dict(hdr, ISOSPEED=100))], args)
    assert info['profiled'] and info['gain'] is None
    # another frame size is not this profile's
    info = cp.resolve_camera([_F(dict(hdr, NAXIS1=3840, NAXIS2=2160))], args)
    assert not info['profiled'] and info['gain'] is None


def _dwarf_hdr(**kw):
    """A DWARF mini tele RAW FITS header as the scope writes it (firmware 1.1.4.19)."""
    h = {'ORIGIN': 'DWARFLAB', 'TELESCOP': 'DWARF mini', 'INSTRUME': 'DWARF mini',
         'CAMERA': 'TELE    ', 'GAIN': 0, 'FIRMWARE': '1.1.4.19', 'BAYERPAT': 'RGGB',
         'NAXIS1': 1920, 'NAXIS2': 1080}
    h.update(kw)
    return h


def test_identify_dwarf_mini():
    cam = cp.identify(_dwarf_hdr())
    assert cam.model == 'DWARFminiTele' and cam.unit is None
    assert cam.iso == 0 and cam.setting == 'gain' and cam.firmware == 'DWARF 1.1.4.19'
    # the wide lens is another sensor: named, not given the tele's profile
    wide = cp.identify(_dwarf_hdr(CAMERA='WIDE'))
    assert wide.model == 'DWARFminiWide' and cp.profile_for(wide) is None
    # an Origin header keeps its ISO
    assert cp.identify(_hdr()).setting == 'ISO'


def test_dwarf_profile_modes_and_settings():
    cam = cp.identify(_dwarf_hdr())
    for shape in ((1080, 1920), (720, 1280)):            # astro mode, planetary RAW crop
        assert cp.profile_for(cam, shape) is not None
    assert cp.profile_for(cam, (540, 960)) is None          # binned: another gain
    prof = cp.profile_for(cam, (1080, 1920))
    assert cp.table_gain(prof, 0) == pytest.approx(9.6)
    assert cp.table_gain(prof, 60) == pytest.approx(1.15)   # dawn series, astro mode
    assert cp.table_gain(prof, 30) is None                  # not measured: no guess
    assert cp.table_pedestal(prof, 0) == pytest.approx(200.0)
    assert cp.table_min_signal(prof) == pytest.approx(150.0)
    assert cp.table_min_signal(cp.load_profile('Origin178')) == pytest.approx(1500.0)
    assert cp.table_min_signal(None) == pytest.approx(1500.0)


def test_twelve_bit_sky_needs_the_profile_min_signal():
    # a 12-bit night sky (~300 ADU over a 200 ADU pedestal, 1 ADU steps) never reaches
    # the Origin's 1500 ADU threshold; the profile's 150 ADU measures it
    a, b = _poisson_pair(9.6, sky_e=2900.0, pedestal=200.0, step=1.0, floor_sd=1.2, seed=5)
    assert cp.raw_pair_gain(a, b, 'RGGB', 200.0) is None
    prof = cp.load_profile('DWARFminiTele')
    g = cp.raw_pair_gain(a, b, 'RGGB', 200.0, floor_var=cp.table_floor(prof, 0),
                         min_signal=cp.table_min_signal(prof))
    assert np.allclose(g, 9.6, rtol=0.05), g


def test_resolve_dwarf_camera_names_the_gain_setting(monkeypatch, capsys):
    args = argparse.Namespace()
    # the planetary RAW mode the gain was measured in: used as is
    info = cp.resolve_camera([_F(_dwarf_hdr(NAXIS1=1280, NAXIS2=720))], args)
    assert info['profiled'] and info['gain'] == pytest.approx(9.6) and info['setting'] == 'gain'
    assert 'DWARFminiTele, gain 0' in capsys.readouterr().out
    # astro mode (1920x1080) was not measured: no gain until a session agrees
    info = cp.resolve_camera([_F(_dwarf_hdr())], args)
    assert info['profiled'] and info['gain'] is None
    assert 'another read-out mode' in capsys.readouterr().out
    # GAIN 60 was measured in astro mode itself: used without a check
    info = cp.resolve_camera([_F(_dwarf_hdr(GAIN=60))], args)
    assert info['gain'] == pytest.approx(1.15)
    assert 'gain 1.1500 e-/ADU (profile)' in capsys.readouterr().out
    cp.resolve_camera([_F(_dwarf_hdr(GAIN=30))], args)
    assert args._camera['gain'] is None
    assert 'no profiled gain at this gain' in capsys.readouterr().out
    # verify_gain hands the profile's threshold to the measurement
    seen = {}
    monkeypatch.setattr(cp, 'measure_raw_gain',
                        lambda *a, **k: seen.update(k) or np.array([9.5, 9.7, 9.6]))
    info = cp.resolve_camera([_F(_dwarf_hdr()), _F(_dwarf_hdr())], args, verify=True)
    assert info['gain'] == pytest.approx(9.6) and seen['min_signal'] == pytest.approx(150.0)


def test_read_gain_order():
    hdr = _hdr()
    args = argparse.Namespace(photometry_gain=None, _ptc_gain_e_per_adu=0.5,
                              _camera={'gain': 0.0165, 'label': 'Origin178', 'iso': 200})
    assert _read_gain(hdr, args) == pytest.approx(0.0165)          # profile before PTC
    args.photometry_gain = 0.02
    assert _read_gain(hdr, args) == pytest.approx(0.02)            # explicit override first
    args.photometry_gain, args._camera = None, {'gain': None}
    assert _read_gain(hdr, args) == pytest.approx(0.5)             # contradicted profile: PTC
    args._ptc_gain_e_per_adu = None
    assert _read_gain(hdr, args) == pytest.approx(0.07417014)      # then the header


def test_poisson_label_names_the_profile():
    args = argparse.Namespace(photometry_gain=None, _noise_model_k=None,
                              _camera={'gain': 0.0165, 'label': 'Origin178', 'iso': 200},
                              _stack_poisson_factor=None)
    c, src = poisson_coefficients({'NFRAMES': 1}, args, stacked=False)
    assert np.allclose(c, 1 / 0.0165) and 'camera profile' in src


def test_dark_at_another_iso_is_reported(capsys):
    from src.cli import _warn_dark_iso_mismatch
    lights = [_F({'ISOSPEED': 500}) for _ in range(3)]
    _warn_dark_iso_mismatch({'light': lights, 'dark': [_F({'ISOSPEED': 200})]})
    assert 'ISO 200 but the lights at ISO 500' in capsys.readouterr().out
    _warn_dark_iso_mismatch({'light': lights, 'dark': [_F({'ISOSPEED': 500})]})
    assert capsys.readouterr().out == ''


def test_dark_iso_note_ignores_frames_without_headers(capsys):
    # _build_masters is tested with placeholder frames; a note must never break it
    from src.cli import _warn_dark_iso_mismatch
    _warn_dark_iso_mismatch({'light': [object()], 'dark': [object()]})
    assert capsys.readouterr().out == ''


def _seestar_hdr(**kw):
    """A ZWO Seestar S50 raw sub's header as the scope writes it (firmware 7.75)."""
    h = {'CREATOR': 'ZWO Seestar S50', 'INSTRUME': 'Seestar S50', 'TELESCOP': 'S50_0ec34802',
         'PROGRAM': '7.75    ', 'GAIN': 80, 'BAYERPAT': 'GRBG', 'FILTER': 'IRCUT',
         'NAXIS1': 1080, 'NAXIS2': 1920, 'XBINNING': 1, 'YBINNING': 1}
    h.update(kw)
    return h


def test_identify_seestar():
    cam = cp.identify(_seestar_hdr())
    assert cam.model == 'SeestarS50' and cam.unit == '0ec34802'
    assert cam.iso == 80 and cam.setting == 'gain' and cam.firmware == 'Seestar 7.75'
    # the S50 Pro writes no INSTRUME; its wide camera is another sensor
    pro = cp.identify({'CREATOR': 'ZWO Seestar S50 Pro', 'TELESCOP': 'S50 Pro_b884f566',
                       'PROGRAM': '9.31', 'GAIN': 200, 'WIDECAM': 0})
    assert pro.model == 'SeestarS50Pro' and pro.unit == 'b884f566' and pro.iso == 200
    assert cp.identify({'CREATOR': 'ZWO Seestar S50 Pro', 'WIDECAM': 1}).model == 'SeestarS50ProWide'
    assert cp.identify({'TELESCOP': 'S30_12ab34cd', 'GAIN': 80}).model == 'SeestarS30'
    assert cp.identify(_seestar_hdr(PROGRAM='')).firmware is None
    # GAIN is the setting, never e-/ADU (photometry read 80 e-/ADU from it)
    assert cp.setting_is_not_gain(_seestar_hdr())
    args = argparse.Namespace(photometry_gain=None, _ptc_gain_e_per_adu=None, _camera=None)
    assert _read_gain(_seestar_hdr(), args) is None
    assert not cp.setting_is_not_gain(_hdr())


def test_seestar_channel_scale_by_firmware():
    prof = cp.load_profile('SeestarS50')
    assert cp.gain_channel(prof) == 1
    np.testing.assert_allclose(cp.channel_scale(prof, 'Seestar 7.75'), [1.635, 1.0, 1.6])
    np.testing.assert_allclose(cp.channel_scale(prof, 'Seestar 8.46'), [1.635, 1.0, 1.6])
    np.testing.assert_allclose(cp.channel_scale(prof, 'Seestar 4.43'), [1.0, 1.0, 1.0])
    assert cp.channel_scale(prof, 'Seestar 6.10') is None        # between: not measured
    assert cp.channel_scale(prof, None) is None
    assert cp.channel_scale(cp.load_profile('Origin178'), 'Origin 1.4.6084') is None
    np.testing.assert_allclose(cp.table_gain_rgb(prof, 80, 'Seestar 7.75'),
                               [0.0813 / 1.635, 0.0813, 0.0813 / 1.6])
    assert cp.table_gain_rgb(prof, 80, 'Seestar 6.10') is None
    assert cp.table_gain_rgb(prof, 100, 'Seestar 7.75') is None   # no gain at GAIN 100
    np.testing.assert_allclose(cp.table_floor(prof, 80, 'Seestar 7.75'),
                               [616 * 1.635 ** 2, 616, 616 * 1.6 ** 2])
    np.testing.assert_allclose(cp.table_floor(prof, 80), [616, 616, 616])


def test_seestar_gain_is_checked_on_green(monkeypatch):
    prof = cp.load_profile('SeestarS50')
    # firmware 7.75: R and B read 1.6x lower per ADU; the median of the three would fail
    monkeypatch.setattr(cp, 'measure_raw_gain', lambda *a, **k: np.array([0.0504, 0.0811, 0.0508]))
    g_tab, g_meas, ok = cp.verify_gain(prof, 80, ['a', 'b'], 'GRBG', firmware='Seestar 7.75')
    assert g_meas == pytest.approx(0.0811) and ok
    monkeypatch.setattr(cp, 'measure_raw_gain', lambda *a, **k: np.array([0.0504, np.nan, 0.0508]))
    assert cp.verify_gain(prof, 80, ['a', 'b'], 'GRBG')[1:] == (None, True)
    # the floor handed to the measurement carries the firmware's scale
    seen = {}
    monkeypatch.setattr(cp, 'measure_raw_gain',
                        lambda *a, **k: seen.update(k) or np.array([0.05, 0.08, 0.05]))
    cp.verify_gain(prof, 80, ['a', 'b'], 'GRBG', firmware='Seestar 7.75')
    assert seen['floor_var'][0] == pytest.approx(616 * 1.635 ** 2)
    assert seen['min_signal'] == pytest.approx(60.0)


def test_resolve_seestar(monkeypatch, capsys):
    args = argparse.Namespace()
    info = cp.resolve_camera([_F(_seestar_hdr())], args)
    assert info['profiled'] and info['gain'] == pytest.approx(0.0813)
    np.testing.assert_allclose(info['gain_rgb'], [0.0813 / 1.635, 0.0813, 0.0813 / 1.6])
    assert info['filter'] == 'IRCUT' and info['firmware'] == 'Seestar 7.75'
    assert 'SeestarS50, gain 80' in capsys.readouterr().out
    info = cp.resolve_camera([_F(_seestar_hdr(PROGRAM='6.10'))], args)
    assert info['gain'] == pytest.approx(0.0813) and info['gain_rgb'] is None
    assert 'G only' in capsys.readouterr().out
    # the Pro has no profile: named, no gain
    pro = cp.resolve_camera([_F({'CREATOR': 'ZWO Seestar S50 Pro', 'TELESCOP': 'S50 Pro_b884f566',
                                 'GAIN': 200, 'NAXIS1': 2160, 'NAXIS2': 3840})], args)
    assert pro['model'] == 'SeestarS50Pro' and pro['gain'] is None and not pro['profiled']
    # a contradicted check leaves no per-channel gains either
    monkeypatch.setattr(cp, 'verify_gain', lambda *a, **k: (0.0813, 0.060, False))
    info = cp.resolve_camera([_F(_seestar_hdr()), _F(_seestar_hdr())], args, verify=True)
    assert info['gain'] is None and info['gain_rgb'] is None


def test_colour_slopes_only_through_their_filter(monkeypatch):
    prof = {'colour': {'slope_br': 0.8, 'slope_gr': 0.4, 'filters': ['IRCUT']}}
    monkeypatch.setitem(cp._PROFILE_CACHE, 'TestCam', prof)
    assert cp.colour_slopes({'model': 'TestCam', 'filter': 'IRCUT'}) == (0.8, 0.4)
    assert cp.colour_slopes({'model': 'TestCam', 'filter': 'LP'}) is None      # dual-band
    assert cp.colour_slopes({'model': 'TestCam'}) is None
    # a profile without a filter list keeps its slopes for every session (Origin178)
    monkeypatch.setitem(cp._PROFILE_CACHE, 'TestCam2', {'colour': {'slope_br': 0.8, 'slope_gr': 0.4}})
    assert cp.colour_slopes({'model': 'TestCam2', 'filter': 'LP'}) == (0.8, 0.4)
