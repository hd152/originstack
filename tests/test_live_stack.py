"""Tests for src/live_stack.py — real-time incremental stacking."""
from __future__ import annotations

import argparse
import os
import threading

import numpy as np
import pytest

from src.live_stack import _HAS_SCIPY, LiveStacker, _stack_snr
from tests._helpers import write_rgb_star_frame

pytestmark = pytest.mark.skipif(not _HAS_SCIPY, reason="scipy not installed")


def _args():
    return argparse.Namespace(
        debayer_method='bilinear', white_balance='none',
        ca_correction=False, pre_gradient_removal=False, trail_reject=False,
        _session_bayer=None, stretch='ghs', ghs_b=8.0, ghs_sp=0.15, ghs_hp=0.95,
        preview_black_sigma=0.0)


def _write_star_frame(path, shift=(0, 0), seed=0):
    write_rgb_star_frame(path, shift=shift, seed=seed, bg=100.0)


def test_stack_snr_increases_with_signal():
    lum = np.full((50, 50), 100.0, np.float32)
    lum[20:30, 20:30] = 5000.0   # a bright block moves the 99.5th percentile
    assert _stack_snr(lum) > 0


def test_first_frame_seeds_reference(tmp_path):
    p = str(tmp_path / 'L0.fits')
    _write_star_frame(p)
    st = LiveStacker(_args(), masters={'bias': None, 'dark': None, 'flat': None})
    assert st.add_frame(p, header={}) is True
    assert st.n == 1
    assert st.ref_lum is not None
    stack = st.current_stack()
    assert stack is not None and stack.shape[2] == 3


def test_accumulates_and_registers_shifted_frames(tmp_path):
    st = LiveStacker(_args(), masters={'bias': None, 'dark': None, 'flat': None})
    shifts = [(0, 0), (3, -2), (-4, 5), (2, 6), (-3, -5)]
    for i, s in enumerate(shifts):
        p = str(tmp_path / f'L{i}.fits')
        _write_star_frame(p, shift=s, seed=i)
        st.add_frame(p, header={'EXPTIME': 30.0})
    assert st.n == len(shifts)
    # Integration time accumulated from headers.
    assert st.total_exposure == pytest.approx(len(shifts) * 30.0)
    # Registration coherence: after aligning, the stacked stars should be as
    # sharp as a single frame (a mis-stack would smear them → lower peak).
    stack = st.current_stack()
    lum = 0.299 * stack[:, :, 0] + 0.587 * stack[:, :, 1] + 0.114 * stack[:, :, 2]
    # brightest star peak well above background => stars aligned, not smeared
    assert lum.max() > 100.0 + 1500.0


def test_snr_improves_over_frames(tmp_path):
    st = LiveStacker(_args(), masters={'bias': None, 'dark': None, 'flat': None})
    for i in range(6):
        p = str(tmp_path / f'S{i}.fits')
        _write_star_frame(p, shift=(0, 0), seed=100 + i)
        st.add_frame(p, header={})
    ns = [n for n, _ in st.snr_history]
    snrs = [s for _, s in st.snr_history]
    assert ns == [1, 2, 3, 4, 5, 6]
    # Averaging down the noise: later SNR should exceed the first-frame SNR.
    assert snrs[-1] > snrs[0]


def test_rejects_bad_shift(tmp_path):
    st = LiveStacker(_args(), masters={'bias': None, 'dark': None, 'flat': None})
    p0 = str(tmp_path / 'R0.fits')
    _write_star_frame(p0, shift=(0, 0))
    st.add_frame(p0, header={})
    # A wildly different-size frame is rejected (shape mismatch guard).
    from astropy.io import fits
    p1 = str(tmp_path / 'R1.fits')
    fits.PrimaryHDU(data=np.full((80, 80, 3), 100.0, np.float32)).writeto(p1, overwrite=True)
    assert st.add_frame(p1, header={}) is False
    assert st.n == 1
    assert st.n_rejected >= 1


def test_discover_dedups_and_age_gates(tmp_path):
    st = LiveStacker(_args(), masters={'bias': None, 'dark': None, 'flat': None})
    p = str(tmp_path / 'light_001.fits')
    _write_star_frame(p)
    # Fresh file (age 0) with min_age high -> skipped as "still writing".
    got = st._discover_new_lights(str(tmp_path), seen=set(), min_age=1e6)
    assert got == []
    # min_age 0 -> discovered.
    got = st._discover_new_lights(str(tmp_path), seen=set(), min_age=0.0)
    assert len(got) == 1 and got[0][0] == p
    # Already-seen path is not returned again.
    got = st._discover_new_lights(str(tmp_path), seen={p}, min_age=0.0)
    assert got == []


def test_save_writes_fits_and_preview(tmp_path):
    st = LiveStacker(_args(), masters={'bias': None, 'dark': None, 'flat': None})
    for i in range(3):
        pth = str(tmp_path / f'L{i}.fits')
        _write_star_frame(pth, seed=i)
        st.add_frame(pth, header={'EXPTIME': 60.0})
    out = str(tmp_path / 'live_out.fits')
    st.save(out)
    assert os.path.exists(out)
    from astropy.io import fits
    with fits.open(out) as h:
        assert h[0].header['NFRAMES'] == 3
        assert h[0].header['RAWSTACK'] is True
        assert h[0].data.shape[0] == 3


def _write_rotated_star_frame(path, angle_deg, H=200, W=200, seed=0):
    """Same sky as every other call, rotated about the frame centre (field
    rotation on an alt-az mount)."""
    from astropy.io import fits
    rng = np.random.default_rng(seed)
    star_rng = np.random.default_rng(999)
    a = np.deg2rad(angle_deg)
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.full((H, W), 100.0)
    for _ in range(60):
        y0, x0 = star_rng.uniform(15, H - 15), star_rng.uniform(15, W - 15)
        dy, dx = y0 - H / 2, x0 - W / 2
        yr = H / 2 + np.cos(a) * dy + np.sin(a) * dx
        xr = W / 2 - np.sin(a) * dy + np.cos(a) * dx
        img += 4000.0 * np.exp(-((yy - yr) ** 2 + (xx - xr) ** 2) / (2 * 1.4 ** 2))
    img += rng.standard_normal((H, W)) * 5.0
    cube = np.stack([img, img, img], axis=2).astype(np.float32)
    fits.PrimaryHDU(data=cube).writeto(path, overwrite=True)


def test_rotated_frames_stack_sharp(tmp_path):
    """Field rotation between subs is registered (not just translation): stars
    near the corners stay as sharp as in a single frame instead of arcing."""
    st = LiveStacker(_args(), masters={'bias': None, 'dark': None, 'flat': None})
    angles = [0.0, 0.8, 1.6, 2.4, 3.2]
    for i, ang in enumerate(angles):
        p = str(tmp_path / f'R{i}.fits')
        _write_rotated_star_frame(p, ang, seed=i)
        assert st.add_frame(p, header={})
    assert st.n_rotated == len(angles) - 1
    stack = st.current_stack()[..., 1]
    one = st.ref_lum
    # peak of the brightest star in each outer quadrant: a translation-only stack
    # keeps 72-83% of a corner star's peak here (measured), rigid 100%
    H, W = stack.shape
    for sl in ((slice(0, H // 3), slice(0, W // 3)), (slice(2 * H // 3, H), slice(2 * W // 3, W))):
        assert stack[sl].max() - 100 > 0.9 * (one[sl].max() - 100)


def _old_frames(tmp_path, n):
    paths = []
    for i in range(n):
        p = str(tmp_path / f'L{i}.fits')
        _write_star_frame(p, shift=(i, -i), seed=i)
        os.utime(p, (1e9, 1e9))                   # long finished writing
        paths.append(p)
    return paths


class _StopWhenWaiting:
    """A UI that presses Stop as soon as the stacker waits for the next frame."""
    def __init__(self, event):
        self.event, self.previews = event, []

    def progress(self, label, done, total):
        if 'waiting' in label:
            self.event.set()

    def preview(self, rgb, caption, args=None, slot=None, min_interval=2.0):
        self.previews.append((slot, caption, min_interval))

    def set_run_info(self, **kw):
        pass

    def frame_metrics(self, *a, **kw):
        pass


def test_run_stops_on_the_cancel_event(tmp_path):
    import threading

    from src.live_stack import LIVE_SLOT
    args = _args()
    args._cancel_event = threading.Event()
    wv = _StopWhenWaiting(args._cancel_event)
    st = LiveStacker(args, masters={'bias': None, 'dark': None, 'flat': None}, webview=wv)
    _old_frames(tmp_path, 2)
    st.run(str(tmp_path), interval=0.05)
    assert st.n == 2 and st.stop_reason == 'stopped'
    # the newest frame is always shown at the end of the poll, unthrottled
    assert wv.previews[-1][0] == LIVE_SLOT and wv.previews[-1][2] == 0.0
    assert 'Live stack: 2 frames' in wv.previews[-1][1]


def test_stop_before_any_frame_reads_nothing(tmp_path):
    import threading
    args = _args()
    args._cancel_event = threading.Event()
    args._cancel_event.set()
    st = LiveStacker(args, masters={'bias': None, 'dark': None, 'flat': None})
    _old_frames(tmp_path, 1)
    st.run(str(tmp_path), interval=0.05)
    assert st.n == 0 and st.stop_reason == 'stopped'


def test_save_carries_the_reference_frame_cards(tmp_path):
    from astropy.io import fits
    st = LiveStacker(_args(), masters={'bias': None, 'dark': None, 'flat': None})
    p = _old_frames(tmp_path, 1)[0]
    st.add_frame(p, header={'OBJECT': 'M42', 'DATE-OBS': '2026-12-13T20:00:00',
                            'BAYERPAT': 'RGGB', 'NAXIS1': 5, 'EXPTIME': 10.0,
                            'A_VERY_LONG_KEY': 1})
    out = str(tmp_path / 'live.fits')
    st.save(out)
    h = fits.getheader(out)
    assert h['OBJECT'] == 'M42' and h['DATE-OBS'].startswith('2026-12-13')
    assert 'BAYERPAT' not in h and h['NAXIS1'] != 5
    assert h['RAWSTACK'] is True and h['NFRAMES'] == 1
    assert h['INTGTIME'] == pytest.approx(10.0)


def _live_args(tmp_path, stop_now=False):
    import threading
    args = _args()
    args.directory = str(tmp_path)
    args.output = str(tmp_path / 'out' / 'stack.fits')
    args.live_interval, args.live_duration = 0.05, None
    args._cancel_event = threading.Event()
    if stop_now:
        args._cancel_event.set()
    return args


def _fake_full_run(monkeypatch, args):
    import src.cli as cli
    runs = []
    monkeypatch.setattr(cli, 'process_directory',
                        lambda d, out, a: runs.append((d, out, a._cancel_event.is_set())))
    return runs


def test_live_watch_folder_choices(tmp_path):
    import time

    from src.live_stack import LIVE_RECENT_S, live_watch_folder
    empty = tmp_path / 'empty'
    empty.mkdir()
    assert live_watch_folder(str(empty))[0] == str(empty)          # a capture about to start
    fresh = tmp_path / 'fresh'
    fresh.mkdir()
    (fresh / 'L1.fits').write_bytes(b'x')
    assert live_watch_folder(str(fresh))[0] == str(fresh)
    old = time.time() - LIVE_RECENT_S - 60
    os.utime(fresh / 'L1.fits', (old, old))
    folder, why = live_watch_folder(str(fresh))
    assert folder is None and 'finished' in why
    parent = tmp_path / 'parent'
    (parent / 's1').mkdir(parents=True)
    (parent / 's1' / 'L1.fits').write_bytes(b'x')
    folder, why = live_watch_folder(str(parent))
    assert folder is None and 'subfolders' in why
    siril = tmp_path / 'siril'
    (siril / 'lights').mkdir(parents=True)
    (siril / 'lights' / 'L1.cr2').write_bytes(b'x')
    (siril / 'result.fits').write_bytes(b'x')
    assert live_watch_folder(str(siril))[0] == str(siril / 'lights')
    assert live_watch_folder(str(tmp_path / 'missing'))[0] is None


def test_live_folder_state_kinds_and_age(tmp_path):
    from src.live_stack import LIVE_RECENT_S, live_folder_state
    d = tmp_path / 's'
    d.mkdir()
    assert live_folder_state(str(d))[0] == 'empty'
    (d / 'L1.fits').write_bytes(b'x')
    (d / 'L2.fits').write_bytes(b'x')
    now = (d / 'L2.fits').stat().st_mtime
    assert live_folder_state(str(d), now=now + 5)[::2] == ('watch', 5.0)
    kind, folder, age, n = live_folder_state(str(d), now=now + LIVE_RECENT_S + 100)
    assert (kind, folder, n) == ('finished', str(d), 2) and age == LIVE_RECENT_S + 100
    assert live_folder_state(str(tmp_path / 'gone'))[0] == 'missing'


@pytest.mark.parametrize('name', ['moon.mp4', 'moon.MOV', 'moon.avi', 'moon.ser'])
def test_a_folder_of_video_is_never_watched(tmp_path, name):
    from src.live_stack import live_folder_state, live_watch_folder
    (tmp_path / name).write_bytes(b'x')                       # just recorded
    assert live_folder_state(str(tmp_path))[0] == 'video'
    folder, why = live_watch_folder(str(tmp_path))
    assert folder is None and 'video' in why
    (tmp_path / 'L1.fits').write_bytes(b'x')                  # frames too: a session
    assert live_watch_folder(str(tmp_path))[0] == str(tmp_path)


def test_planetary_align_is_never_live(tmp_path, monkeypatch):
    import src.live_stack as ls
    (tmp_path / 'L1.fits').write_bytes(b'x')
    args = argparse.Namespace(directory=str(tmp_path), output='o.fits',
                              planetary_align='multipoint', _cancel_event=threading.Event())
    runs = _fake_full_run(monkeypatch, args)
    ls.run_live_desktop(args, lambda: pytest.fail('watched the folder'))
    assert runs == [(str(tmp_path), 'o.fits', False)]


def test_finished_folder_is_stacked_as_usual(tmp_path, monkeypatch):
    import src.live_stack as ls
    args = _live_args(tmp_path)
    _old_frames(tmp_path, 2)                       # mtime 2001: long finished
    runs = _fake_full_run(monkeypatch, args)
    monkeypatch.setattr(ls, 'build_session_masters',
                        lambda a, d: pytest.fail('a finished folder is not watched'))
    ls.run_live_desktop(args, lambda: pytest.fail('nothing to renew'))
    assert runs == [(str(tmp_path), args.output, False)]


def test_live_then_full_pipeline_on_every_frame(tmp_path, monkeypatch):
    import threading

    import src.live_stack as ls
    import src.ui_events as ui_events
    args = _live_args(tmp_path)
    for p in _old_frames(tmp_path, 2):
        os.utime(p, None)                          # just written: a session in progress
        st = os.stat(p)
        os.utime(p, (st.st_atime, st.st_mtime - 1))   # but done writing for the age gate
    monkeypatch.setattr(ls, 'build_session_masters',
                        lambda a, d: ({'bias': None, 'dark': None, 'flat': None}, {}))
    wv = _StopWhenWaiting(args._cancel_event)
    cleared = []
    wv.clear_frames = lambda: cleared.append(True)
    wv.summary = lambda **kw: None
    monkeypatch.setattr(ui_events, 'get_ui_events', lambda: wv)
    runs = _fake_full_run(monkeypatch, args)
    renewed = []

    def renew():
        renewed.append(True)
        args._cancel_event = threading.Event()
    ls.run_live_desktop(args, renew)
    assert renewed == [True] and cleared == [True]
    assert any('Live stack: 2 frames' in c for _s, c, _i in wv.previews)
    assert runs == [(str(tmp_path), args.output, False)]   # the renewed flag is clear
    assert not os.path.exists(args.output)                  # the live mean is not saved


def test_run_live_desktop_with_no_frames_is_a_cancel(tmp_path, monkeypatch):
    import src.live_stack as ls
    from src.models import RunCancelled
    args = _live_args(tmp_path, stop_now=True)
    monkeypatch.setattr(ls, 'build_session_masters',
                        lambda a, d: ({'bias': None, 'dark': None, 'flat': None}, {}))
    runs = _fake_full_run(monkeypatch, args)
    with pytest.raises(RunCancelled):
        ls.run_live_desktop(args, lambda: None)
    assert runs == []


def test_run_manager_stop_live_and_renew():
    import threading

    from src.desktop_control import RunManager
    rm = RunManager()
    rm.stop_live()                                 # idle: nothing happens
    assert not rm._cancel_event.is_set()
    rm.status = 'running'
    rm.stop_live()
    assert rm._cancel_event.is_set()
    args = argparse.Namespace(_cancel_event=rm._cancel_event)
    rm._renew_cancel(args)
    assert not rm._cancel_event.is_set() and args._cancel_event is rm._cancel_event

    class Proc:
        def __init__(self):
            self.cancels = 0

        def cancel(self):
            self.cancels += 1
    rm._proc = Proc()
    rm._cancel_event = threading.Event()
    rm.stop_live()                                 # in its own process: only the message
    assert rm._proc.cancels == 1 and not rm._cancel_event.is_set()
    rm._proc = None
    rm.status = 'idle'


def test_live_is_not_saved_into_the_config(tmp_path):
    from src.cli import parse_args, save_effective_config
    args = parse_args(['-d', str(tmp_path), '-o', str(tmp_path / 's.fits'), '--live',
                       '--live-interval', '9'])
    save_effective_config(args, str(tmp_path / 's.fits'))
    text = (tmp_path / 's_config.toml').read_text(encoding='utf-8')
    assert 'live' not in text


def test_start_on_a_finished_folder_is_not_a_live_run(tmp_path, monkeypatch):
    from src.desktop_control import RunManager
    _old_frames(tmp_path, 1)
    rm = RunManager()
    monkeypatch.setattr(rm, '_run', lambda argv: None)
    assert rm.start({'directory': str(tmp_path), 'output': str(tmp_path / 'o.fits'),
                     'live': True})['ok']
    rm.thread.join()
    assert rm.live is False
    rm.status = 'idle'
    empty = tmp_path / 'capture'
    empty.mkdir()
    assert rm.start({'directory': str(empty), 'output': str(tmp_path / 'o.fits'),
                     'live': True})['ok']
    rm.thread.join()
    assert rm.live is True
    rm.status = 'idle'
