"""The browser version's Python side (src/browser_run.py) and the engine it ships in.

The browser itself is not here (``tools/browser_smoke.mjs`` drives a real Chromium); these
tests cover what runs the same on the desktop: the command line, the folder summary, the
event forwarding, and a whole run with the browser's inline threads and per-frame files.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src import browser_run as br

ROOT = Path(__file__).resolve().parent.parent


def _write_lights(d: Path, n: int = 6, size: int = 256, exptime: float = 10.0) -> None:
    sys.path.insert(0, str(ROOT / 'tools'))
    from create_synthetic import make_star_image

    from src import fits_file as fits
    d.mkdir(parents=True, exist_ok=True)
    for i, (dy, dx) in enumerate([(0, 0), (2, -2), (-3, 3), (1, 4), (4, 1), (-2, -3)][:n]):
        img = np.roll(np.roll(make_star_image((size, size), n_stars=30, seed=42 + i, bg=1000.0),
                              dy, 0), dx, 1)
        hdr = fits.Header()
        for k, v in {'BAYERPAT': 'RGGB', 'EXPTIME': exptime, 'OBJECT': 'M 51',
                     'INSTRUME': 'Seestar S50'}.items():
            hdr[k] = v
        fits.PrimaryHDU(img.astype(np.float32), header=hdr).writeto(
            str(d / f'light_{i:03d}.fit'), overwrite=True)


class TestCommandLine:
    def test_defaults_are_offline_and_sequential(self):
        argv = br.build_argv({})
        assert argv[:4] == ['-d', br.SESSION_DIR, '-o', f'{br.OUTPUT_DIR}/stack.fits']
        assert '--offline' in argv and argv[argv.index('-j') + 1] == '1'
        assert '--preset' not in argv and '--share-card' not in argv

    def test_choices_become_flags(self):
        argv = br.build_argv({'target_type': 'galaxy', 'quick': True, 'share_card': True,
                              'name': 'M 51'})
        assert argv[3] == f'{br.OUTPUT_DIR}/M 51.fits'
        assert argv[argv.index('--target-type') + 1] == 'galaxy'
        assert argv[argv.index('--preset') + 1] == 'quick' and '--share-card' in argv

    def test_unknown_target_type_and_odd_names_are_ignored(self):
        argv = br.build_argv({'target_type': 'nonsense', 'name': '../../etc/passwd'})
        assert '--target-type' not in argv
        out = argv[3]
        assert out.startswith(br.OUTPUT_DIR + '/') and '/' not in out[len(br.OUTPUT_DIR) + 1:]

    def test_the_command_line_parses(self):
        from src.cli import parse_args
        args = parse_args(br.build_argv({'target_type': 'emission_nebula', 'quick': True,
                                         'share_card': True}))
        assert args.offline and args.parallel == 1 and args.share_card


class TestMemoryEstimate:
    def test_grows_with_frames_and_size(self):
        small = br.estimate_memory_mb(50, 1920, 1080)
        assert br.estimate_memory_mb(100, 1920, 1080) > small > br.BASE_MB
        assert br.estimate_memory_mb(50, 3840, 2160) > small

    def test_max_frames_is_where_the_estimate_meets_the_limit(self):
        n = br.max_frames(1920, 1080)
        assert br.estimate_memory_mb(n, 1920, 1080) <= br.PLANNED_LIMIT_MB
        assert br.estimate_memory_mb(n + 1, 1920, 1080) > br.PLANNED_LIMIT_MB


class TestSummary:

    def test_camera_without_its_serial_number(self, tmp_path):
        from src import fits_file as fits
        _write_lights(tmp_path / 's', n=2)
        for p in (tmp_path / 's').glob('*.fit'):
            with fits.open(str(p)) as hdul:
                data, hdr = np.array(hdul[0].data), hdul[0].header.copy()
            del hdr['INSTRUME']
            hdr['CAMERA'] = 'Origin178-932f562381e97ce70'
            fits.PrimaryHDU(data, header=hdr).writeto(str(p), overwrite=True)
        assert br.summarize(str(tmp_path / 's'))['camera'] == 'Origin178'
    def test_describes_a_session_folder(self, tmp_path):
        _write_lights(tmp_path / 's')
        s = br.summarize(str(tmp_path / 's'))
        assert s['lights'] == 6 and s['counts']['light'] == 6
        assert s['camera'] == 'Seestar S50' and s['target'] == 'M 51'
        assert s['exposure_s'] == 10.0 and s['total_exposure_s'] == 60.0
        assert (s['width'], s['height']) == (256, 256)
        assert s['fits'] is True and s['memory_mb'] > 0 and s['max_frames'] > 6

    def test_looks_one_level_down_for_sessions(self, tmp_path):
        _write_lights(tmp_path / 'top' / 'night1', n=3)
        assert br.summarize(str(tmp_path / 'top'))['lights'] == 3

    def test_an_empty_folder_has_no_lights(self, tmp_path):
        (tmp_path / 'empty').mkdir()
        s = br.summarize(str(tmp_path / 'empty'))
        assert s['lights'] == 0 and s['fits'] is None


class TestEvents:
    def test_sink_forwards_what_the_page_draws(self):
        sent = []
        sink = br.make_sink(lambda kind, data: sent.append((kind, data)))
        sink('phase', (2, 'REGISTRATION'), {})
        sink('progress', ('Aligning', 3, 10), {})
        sink('log', ('a line',), {})
        sink('_apply_preview', ('stack', 'Stacked', b'\xff\xd8jpeg', 1.0), {})
        sink('frame_metrics', ('x', {}), {})          # not drawn: dropped
        sink('summary', (), {'frames': np.int64(5), 'fwhm': np.float32(2.5)})
        kinds = [k for k, _ in sent]
        assert kinds == ['phase', 'progress', 'log', 'preview', 'summary']
        assert sent[0][1] == {'num': 2, 'title': 'REGISTRATION'}
        assert sent[1][1] == {'label': 'Aligning', 'done': 3, 'total': 10}
        assert sent[3][1]['jpeg'] == b'\xff\xd8jpeg'
        assert sent[4][1] == {'frames': 5.0, 'fwhm': 2.5}
        json.dumps([d for k, d in sent if k != 'preview'])   # plain values only

    def test_a_failing_post_does_not_stop_the_run(self):
        def post(kind, data):
            raise RuntimeError('page gone')
        br.make_sink(post)('log', ('x',), {})

    def test_output_files_in_download_order(self, tmp_path):
        for n in ('M51_share.jpg', 'M51.jpg', 'M51_coverage.fits', 'M51.fits', 'M51_config.toml'):
            (tmp_path / n).write_bytes(b'x')
        files = br.output_files(str(tmp_path))
        assert [f['name'] for f in files][:3] == ['M51.fits', 'M51.jpg', 'M51_share.jpg']
        assert [f['kind'] for f in files][:3] == ['fits', 'jpeg', 'share']


class TestInlineExecutor:
    def test_runs_jobs_in_order_and_hands_back_errors(self):
        ex = br.InlineExecutor(max_workers=4)
        order = []
        f1 = ex.submit(lambda: order.append(1) or 'a')
        f2 = ex.submit(lambda: 1 / 0)
        assert f1.result() == 'a' and order == [1]
        with pytest.raises(ZeroDivisionError):
            f2.result()
        assert ex.map(lambda a, b: a + b, [1, 2], [10, 20]) == [11, 22]

    def test_shims_only_in_the_browser(self):
        assert br.install_shims() is False      # not emscripten, not forced


_RUN = textwrap.dedent('''
    import json, os, sys
    sys.path.insert(0, {root!r})
    import numpy as np
    from src import browser_run as br, frame_store
    from src import fits_file as fits
    assert br.install_shims(force=True)
    frame_store.CAN_MAP_FILES = False           # as in a browser: frame files
    import threading
    ran = []
    t = threading.Thread(target=lambda: ran.append(1)); t.start(); t.join()
    assert ran == [1] and not t.is_alive()

    class FakeDisk:                             # what worker.js hands in: the private disk
        def __init__(self):
            self.data = bytearray()
        def read(self, offset, buf):
            b = memoryview(buf).cast('B')
            chunk = self.data[offset:offset + len(b)]
            b[:len(chunk)] = chunk
        def write(self, offset, buf):
            b = bytes(memoryview(buf).cast('B'))
            end = offset + len(b)
            if len(self.data) < end:
                self.data.extend(bytes(end - len(self.data)))
            self.data[offset:end] = b

    out = {{}}
    for name, scratch in (('files', None), ('scratch', FakeDisk())):
        events = []
        res = br.run({{'name': 'M 51', 'share_card': True}},
                     lambda kind, data: events.append(kind),
                     directory={session!r}, output_dir=os.path.join({out!r}, name),
                     scratch=scratch)
        fitsfile = [f['path'] for f in res['files'] if f['kind'] == 'fits']
        out[name] = {{'status': res['status'], 'error': res['error'],
                     'kinds': [f['kind'] for f in res['files']],
                     'events': sorted(set(events)), 'scratch_mb': res['scratch_mb'],
                     'used': len(scratch.data) if scratch else 0}}
        if fitsfile:
            with fits.open(fitsfile[0]) as hd:
                out[name]['data'] = np.asarray(hd[0].data, np.float64)
    same = bool(np.array_equal(out['files'].pop('data'), out['scratch'].pop('data')))
    print('RESULT', json.dumps({{'runs': out, 'same': same}}))
''')


def test_a_whole_run_with_inline_threads_and_frame_files(tmp_path):
    """What the browser runs, on the desktop: pools and threads inline, the frame arrays in
    frame files (and in a scratch store standing in for the tab's private disk), the result
    written to the output folder and reported through the page's events."""
    session = tmp_path / 'session'
    _write_lights(session)
    out = tmp_path / 'output'
    script = _RUN.format(root=str(ROOT), session=str(session), out=str(out))
    proc = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True,
                          timeout=600, cwd=str(tmp_path))
    line = [x for x in proc.stdout.splitlines() if x.startswith('RESULT ')]
    assert line, proc.stdout[-3000:] + proc.stderr[-3000:]
    res = json.loads(line[-1][len('RESULT '):])
    for name, r in res['runs'].items():
        assert r['status'] == 'ok', (name, r['error'])
        assert r['kinds'][:3] == ['fits', 'jpeg', 'share']
        assert {'phase', 'progress', 'log'} <= set(r['events'])
    assert res['runs']['files']['scratch_mb'] is None
    assert res['runs']['scratch']['used'] > 0
    assert res['same']                                   # the same stack either way
    assert 'frame files, scratch disk' in proc.stdout and 'frame files (' in proc.stdout


class TestWebEngine:
    """The engine committed for originstack.site (tools/build_web_engine.py)."""

    ENGINE = ROOT / 'docs' / 'browser' / 'engine'

    def test_manifest_describes_the_zip(self):
        m = json.loads((self.ENGINE / 'engine.json').read_text(encoding='utf-8'))
        data = (self.ENGINE / m['file']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == m['sha256'] and len(data) == m['size']

    def test_zip_holds_the_stacker_and_the_kernels(self):
        m = json.loads((self.ENGINE / 'engine.json').read_text(encoding='utf-8'))
        with zipfile.ZipFile(self.ENGINE / m['file']) as zf:
            names = set(zf.namelist())
        assert {'originstack.py', 'src/browser_run.py', 'src/cli.py', 'VERSION'} <= names
        assert not any(n.startswith(('src/qt_app/', 'src/locales/')) for n in names)
        assert any(n.startswith('astro_native/') and n.endswith('.so') for n in names)
        assert m['native']

    def test_the_build_is_reproducible(self, tmp_path):
        sys.path.insert(0, str(ROOT / 'tools'))
        import build_web_engine as bwe
        a = bwe.build_bytes(None)
        b = bwe.build_bytes(None)
        assert a == b and bwe.python_digest(a) == bwe.python_digest(b)

    def test_worker_and_build_script_name_the_same_pyodide(self):
        worker = (ROOT / 'docs' / 'browser' / 'worker.js').read_text(encoding='utf-8')
        script = (ROOT / 'tools' / 'build_wasm_native.sh').read_text(encoding='utf-8')
        v1 = re.search(r"PYODIDE_VERSION = '([^']+)'", worker).group(1)
        v2 = re.search(r'PYODIDE_VERSION:-([0-9.]+)', script).group(1)
        assert v1 == v2

    def test_the_page_finds_its_files(self):
        html = (ROOT / 'docs' / 'stack-in-browser.html').read_text(encoding='utf-8')
        for ref in ('browser/app.js', 'browser/stack.css'):
            assert ref in html and (ROOT / 'docs' / ref).exists()
        for el in ('pick-folder', 'pick-files', 'start', 'cancel', 'facts', 'downloads',
                   'preview-img', 'phases', 'bar', 'log'):
            assert f'id="{el}"' in html, el
        app = (ROOT / 'docs' / 'browser' / 'app.js').read_text(encoding='utf-8')
        for el in set(re.findall(r"\$\('([\w-]+)'\)", app)):
            assert f'id="{el}"' in html, el


def test_engine_files_skip_nothing_a_run_reads():
    """The engine leaves out the desktop window's translations; the command line never
    reads them (its text stays English)."""
    sys.path.insert(0, str(ROOT / 'tools'))
    import build_web_engine as bwe
    names = {n for _, n in bwe.python_files()}
    assert 'src/i18n.py' in names
    assert not any(n.startswith('src/locales/') for n in names)
    assert os.path.exists(ROOT / 'src' / 'locales')


class TestPictureCheck:
    """check-picture.html: its own small engine and ``check_picture``."""

    @staticmethod
    def _tools():
        sys.path.insert(0, str(ROOT / 'tools'))
        import build_web_engine
        return build_web_engine

    @staticmethod
    def _picture(path: Path) -> Path:
        from PIL import Image
        rng = np.random.default_rng(3)
        yy, xx = np.mgrid[:400, :600]
        img = rng.normal(40, 4, (400, 600, 3)) + (xx / 12)[..., None]     # a sky gradient to find
        for y, x in rng.uniform(20, 380, (60, 2)) * [1, 1.5]:
            img += 180 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 4.5)[..., None]
        Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(path)
        return path

    def test_the_committed_engine_holds_todays_check_up(self):
        assert self._tools().check_checkup() == []

    def test_the_engine_checks_a_picture_on_its_own(self, tmp_path):
        """Unpacked elsewhere, as the page's worker does: nothing it needs may be left out."""
        with zipfile.ZipFile(ROOT / 'docs' / 'browser' / 'engine' / 'originstack-checkup.zip') as zf:
            zf.extractall(tmp_path / 'engine')
        self._picture(tmp_path / 'sky.png')
        code = textwrap.dedent('''
            import json, sys
            sys.path.insert(0, 'engine')
            from src import browser_run
            assert 'engine' in browser_run.__file__
            print(json.dumps(browser_run.check_picture('sky.png', sys.argv[1])))''')
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        env['PYTHONIOENCODING'] = 'utf-8'
        out = {}
        for lang in ('en', 'de'):
            r = subprocess.run([sys.executable, '-c', code, lang], cwd=tmp_path, env=env,
                               capture_output=True, encoding='utf-8', timeout=120)
            assert r.returncode == 0, r.stderr
            out[lang] = json.loads(r.stdout.splitlines()[-1])
        en, de = out['en'], out['de']
        assert en['findings'] and en['picture']['src'].startswith('data:image/')
        assert en['page_name'] == 'sky_checkup.html' and en['page'].startswith('<!DOCTYPE html>')
        assert [f['text'] for f in de['findings']] != [f['text'] for f in en['findings']]
        assert '<html lang="de"' in de['page']

    def test_a_damaged_picture_says_so(self, tmp_path):
        from src import i18n
        (tmp_path / 'bad.jpg').write_bytes(b'not a picture')
        before = i18n.current_language()
        try:
            answer = br.check_picture(str(tmp_path / 'bad.jpg'))
        finally:
            i18n.set_language(before)
        assert set(answer) == {'error'} and answer['error']

    def test_star_colours_are_not_called_measured(self, tmp_path):
        from src import fits_file as fits
        from src import i18n
        rng = np.random.default_rng(5)
        yy, xx = np.mgrid[:300, :400]
        img = rng.normal(1000, 15, (3, 300, 400))
        for y, x in rng.uniform(20, 280, (50, 2)) * [1, 1.3]:
            img += np.array([1.2, 1.0, .8])[:, None, None] * 6000 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 4.5)
        fits.PrimaryHDU(img.astype(np.float32)).writeto(str(tmp_path / 's.fits'))
        before = i18n.current_language()
        try:
            answer = br.check_picture(str(tmp_path / 's.fits'), kind='linear')
        finally:
            i18n.set_language(before)
        items = [i for part in answer['lists'] if part['kind'] == 'dim' for i in part['items']]
        assert any('Only the desktop app compares them' in i for i in items)

    def test_the_page_finds_its_files_and_parts(self):
        html = (ROOT / 'docs' / 'check-picture.html').read_text(encoding='utf-8')
        js = (ROOT / 'docs' / 'browser' / 'checkup.js').read_text(encoding='utf-8')
        for ref in ('browser/checkup.js', 'browser/checkup.css'):
            assert ref in html and (ROOT / 'docs' / ref).exists()
        for el in set(re.findall(r"\$\('([\w-]+)'\)", js)):
            assert f'id="{el}"' in html, el

    def test_both_workers_load_the_same_pyodide(self):
        found = {re.search(r"PYODIDE_VERSION = '([\d.]+)'",
                           (ROOT / 'docs' / 'browser' / f).read_text(encoding='utf-8'))[1]
                 for f in ('worker.js', 'checkup-worker.js')}
        assert len(found) == 1
