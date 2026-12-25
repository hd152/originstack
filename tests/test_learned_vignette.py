"""--learned-vignette: the per-camera store, the measured shape and how it is applied."""
import types

import numpy as np
from astropy.io import fits

from src import vignette_learn as vl

H, W = 256, 384
PED = 2000.0


def _grid():
    yy, xx = np.mgrid[0:H, 0:W]
    return (xx - W / 2) / (W / 2), (yy - H / 2) / (W / 2)


def _vignette():
    xn, yn = _grid()
    r2 = xn ** 2 + yn ** 2
    return (1 - 0.10 * r2 - 0.05 * r2 ** 2) * (1 + 0.03 * xn)


def _frame(sky, ang, nebula=0.0, seed=0):
    rng = np.random.default_rng(seed)
    xn, yn = _grid()
    img = sky * (1 + 0.06 * (np.cos(ang) * xn + np.sin(ang) * yn))
    if nebula:
        img = img + nebula * sky * np.exp(-((xn - 0.1) ** 2 + yn ** 2) / (2 * 0.35 ** 2))
    for _ in range(60):
        sy, sx = rng.integers(2, H - 2), rng.integers(2, W - 2)
        img[sy - 1:sy + 2, sx - 1:sx + 2] += rng.uniform(50, 2000)
    img = rng.poisson(np.clip(img * _vignette(), 0, None)) + PED
    return np.clip(img, 0, 65535).astype(np.uint16)


def _session(tmp_path, i, sky, nebula=0.0, n=8):
    d = tmp_path / f"s{i}"
    d.mkdir()
    ang = 1.3 * i
    out = []
    for k in range(n):
        h = fits.Header()
        h['BAYERPAT'] = 'RGGB'
        h['CAMERA'] = 'Origin178-test'
        h['FOCALLEN'] = 335.0
        h['XPIXSZ'] = 2.4
        h['DATE-OBS'] = f'2026-05-{10 + i:02d}T21:{k:02d}:00'
        p = d / f'Light{k:04d}.fits'
        fits.PrimaryHDU(_frame(sky, ang + 0.1 * k, nebula, seed=100 * i + k), header=h).writeto(p)
        out.append(types.SimpleNamespace(path=str(p), header=fits.getheader(p)))
    return out


def _masters():
    return {'dark': np.full((H, W), PED, np.float32), 'bias': None, 'flat': None, 'vignette': None}


def test_bayer_planes_follow_the_pattern():
    cfa = np.zeros((4, 4), np.float32)
    cfa[0::2, 0::2], cfa[0::2, 1::2], cfa[1::2, 0::2], cfa[1::2, 1::2] = 1, 2, 3, 4
    np.testing.assert_allclose(vl.bayer_planes(cfa, 'RGGB')[0, 0], [1, 2.5, 4])
    np.testing.assert_allclose(vl.bayer_planes(cfa, 'BGGR')[0, 0], [4, 2.5, 1])
    np.testing.assert_allclose(vl.bayer_planes(cfa, 'GRBG')[0, 0], [2, 2.5, 3])
    np.testing.assert_allclose(vl.bayer_planes(cfa, 'GBRG')[0, 0], [3, 2.5, 2])
    assert vl.bayer_planes(cfa, 'XTRANS') is None


def test_store_replaces_a_session_and_excludes_it_from_its_own_map(tmp_path):
    root = str(tmp_path)
    shapes = [np.full((4, 6, 3), v, np.float32) for v in range(6)]
    for i, s in enumerate(shapes):
        vl.save_session('cam', f'id{i}', f'T{i}', s, root=root)
    assert vl.summary(root) == {'cam': 6}
    vl.save_session('cam', 'id0', 'again', shapes[0] + 1, root=root)   # stacked again
    assert vl.summary(root) == {'cam': 6}
    m, n = vl.learned_map('cam', exclude_id='id5', root=root)
    assert n == 5 and m is not None
    m, n = vl.learned_map('cam', exclude_id='id5', root=root)
    assert m.shape == (4, 6, 3)
    vl.MIN_SESSIONS, old = 10, vl.MIN_SESSIONS
    try:
        assert vl.learned_map('cam', root=root)[0] is None
    finally:
        vl.MIN_SESSIONS = old


def test_store_keeps_at_most_max_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(vl, 'MAX_SESSIONS', 3)
    for i in range(5):
        vl.save_session('cam', f'id{i}', '', np.zeros((2, 2, 3), np.float32), root=str(tmp_path))
    assert vl.load_store('cam', str(tmp_path))[0] == ['id2', 'id3', 'id4']


def test_correction_scales_with_each_frames_sky():
    frac = np.zeros((8, 12, 3), np.float32)
    frac[:, :6] = 0.05
    frac[:, 6:] = -0.05
    for sky in (200.0, 3000.0):
        rgb = np.full((64, 96, 3), sky, np.float32) * (1 + np.repeat(np.repeat(frac, 8, 0), 8, 1))
        out = vl.apply_fraction(rgb, frac)
        left, right = out[:, :40].mean(), out[:, 56:].mean()
        assert abs(left - right) / sky < 0.01            # ~10% step removed at both sky levels


def test_learns_the_sensor_shape_and_skips_a_frame_filling_nebula(tmp_path):
    root = str(tmp_path / 'store')
    args = types.SimpleNamespace(dry_run=False, health_check=False)
    for i, sky in enumerate((300, 900, 1600, 500, 2400, 700)):
        vl.prepare({'light': _session(tmp_path, i, sky)}, _masters(), args, root=root)
    vl.prepare({'light': _session(tmp_path, 9, 700, nebula=1.5)}, _masters(), args, root=root)
    (key, n), = vl.summary(root).items()
    assert n == 6                                         # the nebula session was not stored
    m, _ = vl.learned_map(key, root=root)
    xn, yn = _grid()
    v = _vignette()
    truth = vl.remove_plane(vl._block(np.dstack([(v / np.median(v) - 1)[::2, ::2]] * 3), *m.shape[:2]))
    corr = np.corrcoef(m[..., 1].ravel(), truth[..., 1].ravel())[0, 1]
    assert corr > 0.95
    assert np.std(m[..., 1] - truth[..., 1]) < 0.4 * np.std(truth[..., 1])
    masters = _masters()
    vl.prepare({'light': _session(tmp_path, 20, 1000)}, masters, args, root=root)
    assert masters['vignette_frac'] is not None and args._learned_vignette_digest


def test_dry_run_learns_nothing(tmp_path):
    root = str(tmp_path / 'store')
    args = types.SimpleNamespace(dry_run=True, health_check=False)
    vl.prepare({'light': _session(tmp_path, 0, 800)}, _masters(), args, root=root)
    assert vl.summary(root) == {}


def test_needs_a_pedestal_and_bayer_frames(tmp_path):
    root = str(tmp_path / 'store')
    args = types.SimpleNamespace(dry_run=False, health_check=False)
    m = _masters()
    m['dark'] = None
    vl.prepare({'light': _session(tmp_path, 0, 800)}, m, args, root=root)
    assert vl.summary(root) == {} and m['vignette_frac'] is None


def _flags(*argv):
    from src.cli import build_parser
    return build_parser().parse_args(list(argv))


def test_flag_is_on_with_auto_and_can_be_turned_off(tmp_path, monkeypatch):
    from src import cli
    calls = []
    monkeypatch.setattr(vl, 'prepare', lambda frames, masters, args, quiet=False: calls.append(quiet))
    light = types.SimpleNamespace(path=str(tmp_path / 'Light0000.fits'),
                                  header=fits.Header({'NAXIS1': 64, 'NAXIS2': 64}))
    frames = lambda: {'light': [light], 'dark': [], 'flat': [], 'bias': []}  # noqa: E731
    assert _flags().learned_vignette is None
    cli._build_masters(frames(), None, _flags())                        # auto on: learns, quietly
    cli._build_masters(frames(), None, _flags('--learned-vignette'))    # asked for: not quiet
    cli._build_masters(frames(), None, _flags('--no-learned-vignette'))
    cli._build_masters(frames(), None, _flags('--no-auto'))
    cli._build_masters(frames(), None, _flags('--no-auto', '--learned-vignette'))
    assert calls == [True, False, False]
