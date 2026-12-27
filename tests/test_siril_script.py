"""The Siril script (packaging/siril/OriginStack.py) and the engine archive it installs
(tools/build_engine.py), tested without Siril: a stand-in `sirilpy` records what the script
asks of Siril. The end-to-end test builds an engine from this checkout, installs it the way
the script does and stacks a small synthetic session through the script, in a separate Python
process, as in Siril. The Qt-free CI job runs this file with PySide6 not installed."""
from __future__ import annotations

import ast
import enum
import hashlib
import importlib.util
import json
import os
import sys
import types
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / 'packaging' / 'siril' / 'OriginStack.py'


# ---------------------------------------------------------------------------------------------
# A stand-in for sirilpy
# ---------------------------------------------------------------------------------------------

class _LogColor(enum.Enum):
    # exactly sirilpy's members (1.0.26, Siril 1.4.5): one more here hides a crash in Siril
    DEFAULT = 0
    RED = 1
    SALMON = 2
    GREEN = 3
    BLUE = 4


class FakeSiril:
    def __init__(self, wd: str, userdata: str, headless: bool = True):
        self.wd = wd
        self.userdata = userdata
        self.headless = headless
        self.logs: list[tuple[str, object]] = []
        self.progress: list[tuple[str, float]] = []
        self.commands: list[tuple[str, ...]] = []

    def connect(self):
        return True

    def disconnect(self):
        pass

    def log(self, text, color=None):
        self.logs.append((text, color))
        return True

    def update_progress(self, text, fraction):
        self.progress.append((text, fraction))
        return True

    def reset_progress(self):
        return True

    def cmd(self, *args):
        self.commands.append(tuple(args))

    def get_siril_wd(self):
        return self.wd

    def get_siril_userdatadir(self):
        return self.userdata

    def is_headless(self):
        return self.headless


def _fake_sirilpy(ensured: list):
    m = types.ModuleType('sirilpy')
    m.LogColor = _LogColor
    m.SirilInterface = None   # tests make FakeSiril themselves

    def ensure_installed(*packages, version_constraints=None, reinstall=False):
        ensured.append((packages, version_constraints))
        return True

    m.ensure_installed = ensure_installed
    m.check_module_version = lambda requires=None: True
    return m


@pytest.fixture
def script(monkeypatch):
    """The script module, imported with the stand-in sirilpy."""
    ensured: list = []
    monkeypatch.setitem(sys.modules, 'sirilpy', _fake_sirilpy(ensured))
    spec = importlib.util.spec_from_file_location('originstack_siril_script', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._ensured = ensured
    return mod


def _build_engine(tmp_path, **kw) -> Path:
    spec = importlib.util.spec_from_file_location('build_engine', ROOT / 'tools' / 'build_engine.py')
    be = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(be)
    return be.build(tmp_path / 'dist', **kw), be


# ---------------------------------------------------------------------------------------------
# The script itself: Siril's rules for listed scripts
# ---------------------------------------------------------------------------------------------

def test_script_follows_siril_repository_rules():
    text = SCRIPT.read_text(encoding='utf-8')
    head = text[:600]
    assert 'SPDX-License-Identifier: GPL-3.0-or-later' in head      # open source, licence stated
    assert 'Author:' in head and 'Contact:' in head                  # name and a way to reach them
    # one file in Python 3.9 grammar (Siril's floor), so an older Python can still say why
    # OriginStack needs 3.11 rather than fail to parse the script
    ast.parse(text, filename=str(SCRIPT), feature_version=(3, 9))
    # no GTK or tkinter GUI; PyQt6 only, installed through ensure_installed before import
    assert 'tkinter' not in text and 'import gi' not in text
    assert text.index('ensure_installed("PyQt6")') < text.index('from PyQt6')
    # pins only with >= (all scripts share one venv)
    for spec in ('==', '<=', '"<'):
        assert f'version_constraints="{spec}' not in text


def test_script_imports_without_qt(script):
    # Qt is imported inside run_gui only: importing the module (and the command-line path)
    # needs no Qt
    assert hasattr(script, 'main')
    assert not any(isinstance(v, types.ModuleType) and v.__name__.startswith(('PySide6', 'PyQt6'))
                   for v in vars(script).values())


_LDD = """\tlinux-vdso.so.1 (0x00007ffd)
\tlibxcb-cursor.so.0 => not found
\tlibxcb.so.1 => /lib/x86_64-linux-gnu/libxcb.so.1 (0x00007f)
\tlibxkbcommon-x11.so.0 => not found
\tlibxcb-cursor.so.0 => not found
"""


def test_missing_qt_libraries_are_named_before_qt_aborts(script, monkeypatch):
    monkeypatch.setattr(script.subprocess, 'run', lambda *a, **k: types.SimpleNamespace(stdout=_LDD))
    env = {'DISPLAY': ':0'}
    text = script.qt_display_problem('libqxcb.so', env)
    assert 'libxcb-cursor.so.0, libxkbcommon-x11.so.0' in text
    assert 'sudo apt install libxcb-cursor0 libxkbcommon-x11-0\n' in text
    assert env == {'DISPLAY': ':0'}
    # sirilpy cuts a message box off at 1022 bytes
    assert len(text.encode()) < 1022

    # a Wayland desktop needs none of them; the user's own choice of plugin stays
    env = {'DISPLAY': ':0', 'WAYLAND_DISPLAY': 'wayland-0'}
    assert script.qt_display_problem('libqxcb.so', env) is None
    assert env['QT_QPA_PLATFORM'] == 'wayland'
    env = {'QT_QPA_PLATFORM': 'xcb', 'WAYLAND_DISPLAY': 'wayland-0'}
    assert script.qt_display_problem('libqxcb.so', env) is None
    assert env['QT_QPA_PLATFORM'] == 'xcb'


def test_complete_qt_or_no_ldd_changes_nothing(script, monkeypatch):
    env = {'WAYLAND_DISPLAY': 'wayland-0'}
    monkeypatch.setattr(script.subprocess, 'run',
                        lambda *a, **k: types.SimpleNamespace(stdout='\tlibc.so.6 => /lib/libc.so.6 (0x7f)\n'))
    assert script.qt_display_problem('libqxcb.so', env) is None

    def no_ldd(*a, **k):
        raise FileNotFoundError('ldd')
    monkeypatch.setattr(script.subprocess, 'run', no_ldd)
    assert script.qt_display_problem('libqxcb.so', env) is None
    assert 'QT_QPA_PLATFORM' not in env


@pytest.mark.skipif(sys.platform.startswith('win'), reason='Windows ends the process outright')
@pytest.mark.parametrize('stubborn', [False, True])
def test_cancel_lets_the_engine_clean_up(script, tmp_path, stubborn):
    import threading
    done = tmp_path / 'cleaned_up'
    code = ('import atexit, signal, sys, time\n'
            'atexit.register(lambda: open(sys.argv[1], "w").close())\n'
            + ('signal.signal(signal.SIGINT, signal.SIG_IGN)\n' if stubborn else '')
            + 'print("ready", flush=True)\ntime.sleep(60)\n')
    ready = threading.Event()
    runner = script.Runner([sys.executable, '-c', code, str(done)], str(tmp_path),
                           lambda line: line == 'ready' and ready.set(), lambda *a: None)
    runner.CANCEL_GRACE = 0.5
    t = threading.Thread(target=runner.run, daemon=True)
    t.start()
    assert ready.wait(30)
    runner.cancel()
    t.join(20)
    assert not t.is_alive()
    # one that ignores the interrupt is still stopped, without the clean-up
    assert done.exists() != stubborn


# ---------------------------------------------------------------------------------------------
# Engine archive
# ---------------------------------------------------------------------------------------------

def test_engine_archive_is_the_cli_without_qt(tmp_path):
    zip_path, be = _build_engine(tmp_path)
    version = (ROOT / 'VERSION').read_text().strip()
    assert zip_path.name == f'originstack-engine-{version}.zip'
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read(f'originstack-engine-{version}/engine.json'))
    top = f'originstack-engine-{version}/'
    assert all(n.startswith(top) for n in names)
    assert top + 'originstack.py' in names and top + 'src/cli.py' in names
    assert top + 'VERSION' in names and top + 'LICENSE' in names
    assert not any('/src/qt_app/' in n or n.endswith('/src/desktop_app.py') for n in names)
    assert not any(n.endswith('.pyc') for n in names)
    assert manifest['version'] == version and manifest['platform'] == 'any'
    assert manifest['native'] is None
    assert not any(r.lower().startswith('pyside6') for r in manifest['requires'])
    assert any(r.startswith('numpy') for r in manifest['requires'])
    sha = (zip_path.parent / (zip_path.name + '.sha256')).read_text().split()[0]
    assert sha == hashlib.sha256(zip_path.read_bytes()).hexdigest()


def test_engine_archive_with_native_wheel(tmp_path):
    wheel = tmp_path / 'astro_native-9.9.9-cp310-abi3-manylinux_2_28_x86_64.whl'
    with zipfile.ZipFile(wheel, 'w') as zf:
        zf.writestr('astro_native/__init__.py', 'from .astro_native import *\n')
        zf.writestr('astro_native/astro_native.abi3.so', b'\x7fELF')
        zf.writestr('astro_native-9.9.9.dist-info/METADATA', 'Name: astro_native\n')
    zip_path, _ = _build_engine(tmp_path, wheel=wheel, platform='linux-x86_64')
    version = (ROOT / 'VERSION').read_text().strip()
    assert zip_path.name == f'originstack-engine-{version}-linux-x86_64.zip'
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read(f'originstack-engine-{version}/engine.json'))
    top = f'originstack-engine-{version}/'
    assert top + 'astro_native/astro_native.abi3.so' in names
    assert not any('dist-info' in n for n in names)
    assert manifest['native'] == '9.9.9' and manifest['platform'] == 'linux-x86_64'


def test_engine_requirements_match_requirements_txt(script):
    text = (ROOT / 'requirements.txt').read_text(encoding='utf-8')
    # the script's own parser (for source archives) and the builder's agree
    spec = importlib.util.spec_from_file_location('build_engine', ROOT / 'tools' / 'build_engine.py')
    be = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(be)
    assert script.requirements_from_text(text) == be.core_requirements()
    assert script.OPTIONAL_PACKAGES == be.OPTIONAL


# ---------------------------------------------------------------------------------------------
# Choosing and installing a download
# ---------------------------------------------------------------------------------------------

def _release(version='3.0.0', names=()):
    return {
        'tag_name': f'v{version}',
        'zipball_url': f'https://api.github.com/repos/hd152/originstack/zipball/v{version}',
        'assets': [{'name': n, 'browser_download_url': 'https://example.invalid/' + n,
                    'size': 1000, 'digest': 'sha256:' + 'ab' * 32} for n in names],
    }


def test_pick_download_prefers_platform_then_generic_then_source(script):
    rel = _release(names=['originstack-engine-3.0.0.zip', 'originstack-engine-3.0.0-windows-x64.zip',
                          'OriginStack-3.0.0-setup.exe'])
    got = script.pick_download(rel, 'windows-x64')
    assert got['kind'] == 'engine' and got['name'].endswith('-windows-x64.zip')
    assert got['sha256'] == 'ab' * 32
    assert script.pick_download(rel, 'macos-arm64')['name'] == 'originstack-engine-3.0.0.zip'
    assert script.pick_download(rel, None)['name'] == 'originstack-engine-3.0.0.zip'
    old = _release('2.33.0', names=['OriginStack-2.33.0-setup.exe'])
    got = script.pick_download(old, 'windows-x64')
    assert got['kind'] == 'source' and got['url'].endswith('/zipball/v2.33.0')


def test_platform_name_is_one_the_release_builds(script):
    spec = importlib.util.spec_from_file_location('build_engine', ROOT / 'tools' / 'build_engine.py')
    be = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(be)
    assert script.platform_name() in set(be.PLATFORMS) | {None}


def test_install_engine_archive_and_replace(script, tmp_path):
    zip_path, _ = _build_engine(tmp_path)
    store = script.EngineStore(str(tmp_path / 'store'))
    assert store.current() is None
    eng = store.install_zip(str(zip_path), 'test', 'engine')
    assert os.path.isfile(eng.entry)
    assert store.current().path == eng.path
    assert not os.path.isdir(os.path.join(eng.path, 'src', 'qt_app'))
    # a second install of the same version replaces it and leaves one engine folder
    store.install_zip(str(zip_path), 'test', 'engine')
    assert [n for n in os.listdir(store.root) if n.startswith('engine-')] == [os.path.basename(eng.path)]


def test_install_from_source_archive(script, tmp_path):
    """Releases before the engine archives: GitHub's source zip of the tag."""
    src_zip = tmp_path / 'source.zip'
    top = 'hd152-originstack-abc1234/'
    with zipfile.ZipFile(src_zip, 'w') as zf:
        for name in ('originstack.py', 'VERSION', 'LICENSE', 'requirements.txt', 'README.md'):
            zf.write(ROOT / name, top + name)
        zf.write(ROOT / 'src' / 'cli.py', top + 'src/cli.py')
        zf.writestr(top + 'src/qt_app/main_window.py', 'import PySide6\n')
        zf.writestr(top + 'tests/test_x.py', '')
    store = script.EngineStore(str(tmp_path / 'store'))
    eng = store.install_zip(str(src_zip), 'test', 'source')
    assert os.path.isfile(os.path.join(eng.path, 'src', 'cli.py'))
    assert not os.path.exists(os.path.join(eng.path, 'src', 'qt_app'))
    assert not os.path.exists(os.path.join(eng.path, 'tests'))
    assert not os.path.exists(os.path.join(eng.path, 'README.md'))
    assert eng.version == (ROOT / 'VERSION').read_text().strip()
    assert not any(r.lower().startswith('pyside6') for r in eng.manifest['requires'])


@pytest.mark.parametrize('bad', ['top/../../evil.py', 'top//etc/passwd', 'top/C:/evil.py'])
def test_unsafe_archive_names_are_refused(script, tmp_path, bad):
    z = tmp_path / 'bad.zip'
    with zipfile.ZipFile(z, 'w') as zf:
        zf.writestr('top/engine.json', '{"version": "1"}')
        zf.writestr(bad, 'x')
    store = script.EngineStore(str(tmp_path / 'store'))
    with pytest.raises(script.EngineError):
        store.install_zip(str(z), 'test', 'engine')
    assert store.current() is None
    assert not (tmp_path / 'evil.py').exists()


def test_checksum_mismatch_installs_nothing(script, tmp_path, monkeypatch):
    zip_path, _ = _build_engine(tmp_path)
    version = (ROOT / 'VERSION').read_text().strip()
    rel = _release(version, names=[zip_path.name])    # digest 'abab...' does not match

    def download(url, path):
        Path(path).write_bytes(zip_path.read_bytes())
        return True
    store = script.EngineStore(str(tmp_path / 'store'))
    with pytest.raises(script.EngineError, match='checksum'):
        script.download_and_install(store, rel, download, lambda t: None)
    assert store.current() is None
    # with the right digest it installs
    rel['assets'][0]['digest'] = 'sha256:' + hashlib.sha256(zip_path.read_bytes()).hexdigest()
    monkeypatch.setattr(script, 'platform_name', lambda: None)
    eng = script.download_and_install(store, rel, download, lambda t: None)
    assert store.current().path == eng.path


def test_requirements_go_through_ensure_installed(script, tmp_path):
    zip_path, _ = _build_engine(tmp_path)
    eng = script.EngineStore(str(tmp_path / 's')).install_zip(str(zip_path), 't', 'engine')
    calls = []

    def ensure(name, version_constraints=None):
        calls.append((name, version_constraints))
        if name == 'rawpy':
            raise RuntimeError('no wheel')
    missing = script.install_requirements(eng, lambda t: None, ensure=ensure)
    assert missing == ['rawpy']
    names = [c[0] for c in calls]
    assert names[:len(eng.manifest['requires'])] == [script.parse_requirement(r)[0]
                                                     for r in eng.manifest['requires']]
    assert 'PySide6_Essentials' not in names and 'PySide6' not in names
    assert all(c[1] is None or c[1].startswith('>=') for c in calls)


def test_required_package_failure_is_reported(script, tmp_path):
    zip_path, _ = _build_engine(tmp_path)
    eng = script.EngineStore(str(tmp_path / 's')).install_zip(str(zip_path), 't', 'engine')

    def ensure(name, version_constraints=None):
        raise RuntimeError('pip failed')
    with pytest.raises(script.EngineError, match='could not install'):
        script.install_requirements(eng, lambda t: None, ensure=ensure)


# ---------------------------------------------------------------------------------------------
# Output place, command, streamed output
# ---------------------------------------------------------------------------------------------

def test_default_output_is_never_inside_the_session(script, tmp_path):
    session = tmp_path / 'nights' / 'M42_2026-12-20'
    session.mkdir(parents=True)
    # Siril's working folder is the session itself, or inside it (Siril's process/ folder)
    for wd in (session, session / 'process'):
        out = Path(script.default_output(str(session), str(wd)))
        assert out == tmp_path / 'nights' / 'OriginStack' / 'M42_2026-12-20.fits'
    # elsewhere: the results go to Siril's working folder
    elsewhere = tmp_path / 'work'
    out = Path(script.default_output(str(session), str(elsewhere)))
    assert out == elsewhere / 'OriginStack' / 'M42_2026-12-20.fits'
    assert Path(script.default_output(str(session) + os.sep, None)).name == 'M42_2026-12-20.fits'


def test_log_colours_exist_in_sirilpy():
    used = {n.attr for n in ast.walk(ast.parse(SCRIPT.read_text(encoding='utf-8')))
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute)
            and n.value.attr == 'LogColor'}
    assert used and used <= set(_LogColor.__members__)


def test_default_output_with_siril_on_another_drive(script, tmp_path, monkeypatch):
    def commonpath(paths):   # what Windows does for C: and D:
        raise ValueError("Paths don't have the same drive")
    monkeypatch.setattr(script.os.path, 'commonpath', commonpath)
    out = Path(script.default_output(str(tmp_path / 'M42'), str(tmp_path / 'work')))
    assert out == tmp_path / 'work' / 'OriginStack' / 'M42.fits'


def test_build_command(script, tmp_path):
    zip_path, _ = _build_engine(tmp_path)
    eng = script.EngineStore(str(tmp_path / 's')).install_zip(str(zip_path), 't', 'engine')
    cmd = script.build_command(eng, '/data/s', '/data/out.fits', auto=False, processed=True,
                               extra=['--stack-method', 'median'])
    assert cmd[0] == sys.executable and cmd[2] == eng.entry
    assert cmd[3:7] == ['-d', '/data/s', '-o', '/data/out.fits']
    assert '--no-auto' in cmd and cmd[cmd.index('--export') + 1] == 'png16'
    assert cmd[-2:] == ['--stack-method', 'median']
    assert script.result_file('/x/a.fits', True) == '/x/a_16bit.png'
    assert script.result_file('/x/a.fits', False) == '/x/a.fits'
    assert '--linear-only' not in cmd       # the finished picture needs post-processing
    # the user's own --export is joined with it (OriginStack takes only the last --export)
    for extra in (['--export', 'tiff,png16', '-v'], ['--export=tiff', '-v']):
        cmd = script.build_command(eng, '/d', '/o.fits', processed=True, extra=extra)
        assert cmd.count('--export') == 1 and cmd[cmd.index('--export') + 1] == 'png16,tiff'
        assert cmd[-1] == '-v' and '--export=tiff' not in cmd


def test_result_file_is_the_name_the_engine_writes(script):
    from src.io_fits import export_paths
    assert script.result_file('/x/a.fits', True) == export_paths('/x/a.jpg')['png16']


def test_linear_stack_leaves_out_post_processing(script, tmp_path):
    zip_path, _ = _build_engine(tmp_path)
    eng = script.EngineStore(str(tmp_path / 's')).install_zip(str(zip_path), 't', 'engine')

    def cmd(*extra):
        return script.build_command(eng, '/d', '/o.fits', extra=list(extra))
    assert '--linear-only' in cmd()
    assert '--linear-only' in cmd('--stack-method', 'median')
    assert cmd('--linear-only').count('--linear-only') == 1
    for extra in (['--remove-stars'], ['--export=tiff'], ['--export', 'xisf']):
        assert '--linear-only' not in cmd(*extra)
    # a release from before the option would stop on it
    cli = Path(eng.path) / 'src' / 'cli.py'
    cli.write_text(cli.read_text(encoding='utf-8').replace("'--linear-only'", "'--gone'"),
                   encoding='utf-8')
    assert '--linear-only' not in cmd()


def test_post_options_exist(script):
    from src.cli import build_parser
    known = {o for a in build_parser()._actions for o in a.option_strings}
    assert set(script.POST_OPTIONS) <= known


def test_window_icon_is_the_originstack_mark(script):
    import base64
    import io

    import numpy as np
    from PIL import Image
    img = Image.open(io.BytesIO(base64.b64decode(script.ICON_PNG)))
    assert img.format == 'PNG' and img.size == (64, 64)
    mark = Image.open(ROOT / 'docs' / 'img' / 'favicon.png')      # the same 64 px rendering
    assert np.array_equal(np.asarray(img.convert('RGBA')), np.asarray(mark.convert('RGBA')))


def test_split_output_and_progress(script):
    lines, carry = script.split_output('PHASE 1\n  Processing:  16%|███  | 1/6 [0.9s]\r  Proc', '')
    assert lines == ['PHASE 1', '  Processing:  16%|███  | 1/6 [0.9s]'] and carry == '  Proc'
    m = script._PROGRESS_RE.match('  Residual check:  83%|█████     | 5/6 [3.0s<0.6s]')
    assert m and m.group(1) == 'Residual check' and m.group(2) == '83'
    assert script._PROGRESS_RE.match('  Avg FWHM:         5.77 px') is None


def test_runner_streams_lines_and_progress(script, tmp_path):
    code = ("import sys,time\n"
            "print('PHASE 1: PROCESSING', flush=True)\n"
            "for i in (0, 50, 100):\n"
            "    sys.stderr.write('\\r  Processing: %3d%%|##| %d/2' % (i, i//50)); sys.stderr.flush()\n"
            "    time.sleep(0.3)\n"
            "sys.stderr.write('\\r' + ' '*40 + '\\r')\n"
            "print('  WARNING: few frames')\n"
            "sys.exit(3)\n")
    lines, prog = [], []
    r = script.Runner([sys.executable, '-c', code], str(tmp_path), lines.append,
                      lambda d, f: prog.append((d, f)))
    assert r.run() == 3
    assert lines == ['PHASE 1: PROCESSING', '  WARNING: few frames']
    assert prog and prog[-1] == ('Processing', 1.0)


# ---------------------------------------------------------------------------------------------
# End to end: install the engine, stack a session, open the result in "Siril"
# ---------------------------------------------------------------------------------------------

def test_headless_run_stacks_and_loads(script, tmp_path, monkeypatch):
    from tests.test_e2e import _create_synthetic_dataset
    session = tmp_path / 'session'
    session.mkdir()
    _create_synthetic_dataset(str(session))

    zip_path, _ = _build_engine(tmp_path)
    version = (ROOT / 'VERSION').read_text().strip()
    rel = _release(version, names=[zip_path.name])
    rel['assets'][0]['digest'] = 'sha256:' + hashlib.sha256(zip_path.read_bytes()).hexdigest()
    monkeypatch.setattr(script, 'release_info', lambda version=None: rel)
    monkeypatch.setattr(script, 'platform_name', lambda: None)
    script.s.download_with_progress = (
        lambda siril, url, path: Path(path).write_bytes(zip_path.read_bytes()) > 0)

    siril = FakeSiril(wd=str(session), userdata=str(tmp_path / 'userdata'))
    a = script.parse_args(['-d', str(session), '--', '--offline', '--no-auto',
                           '--stack-method', 'median', '-j', '1'])
    assert script.run_headless(siril, a) == 0, '\n'.join(t for t, _ in siril.logs[-30:])

    out = tmp_path / 'OriginStack' / 'session.fits'
    assert out.is_file()
    assert siril.commands == [('load', f'"{out}"')]
    log = '\n'.join(t for t, _ in siril.logs)
    assert 'Installed OriginStack' in log and 'PHASE 3' in log
    assert '--linear-only' in log and 'PHASE 4' not in log
    # OriginStack's bar lines reached Siril's progress bar. A fast run (native kernels) may draw
    # only each bar's 0% line (it redraws every 0.1 s), so any parsed bar line counts here;
    # test_runner_streams_lines_and_progress checks fractions with a run paced to draw them.
    assert any(0.0 <= f <= 1.0 for _, f in siril.progress)
    # the engine folder under Siril's user data, and the run never needed the Qt window
    eng_dir = next((tmp_path / 'userdata' / 'originstack').glob('engine-*'))
    assert not (eng_dir / 'src' / 'qt_app').exists()
    # requirements went through ensure_installed (the stand-in records them)
    asked = [p[0] for p, _ in script._ensured]
    assert 'numpy' in asked and not any(n.lower().startswith('pyside6') for n in asked)

    # a second run uses the installed engine (no download) and stacks again
    script.s.download_with_progress = lambda *a, **k: pytest.fail('downloaded again')
    siril2 = FakeSiril(wd=str(session), userdata=str(tmp_path / 'userdata'))
    assert script.run_headless(siril2, a) == 0


def test_headless_run_reports_missing_folder(script, tmp_path):
    siril = FakeSiril(wd=str(tmp_path), userdata=str(tmp_path / 'u'))
    a = script.parse_args(['-d', str(tmp_path / 'nope')])
    assert script.run_headless(siril, a) == 1
    assert 'does not exist' in siril.logs[-1][0]
    # Siril goes on with a .ssf file after a failed script: no image may be left open for it
    assert siril.commands == [('close',)]
    # in Siril's window the open image is the user's and stays
    siril = FakeSiril(wd=str(tmp_path), userdata=str(tmp_path / 'u'), headless=False)
    assert script.run_headless(siril, a) == 1
    assert siril.commands == []
