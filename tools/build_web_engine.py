"""Build the engine the browser version runs: docs/browser/engine/originstack-web.zip.

originstack.site/stack-in-browser.html runs OriginStack in Pyodide (Python compiled to
WebAssembly) inside the visitor's tab. Its worker (docs/browser/worker.js) downloads this
zip and unpacks it onto Python's path. It holds:

* the stacker's Python: originstack.py, VERSION, the licence files and src/ without the Qt
  window, the same files as the Siril engine (``tools/build_engine.py``'s ``engine_files``),
  minus the desktop app's translations;
* optionally the Rust kernels compiled for WebAssembly (``--wheel``: an
  ``astro_native-*-emscripten_*_wasm32.whl`` from ``tools/build_wasm_native.sh``), unpacked
  beside originstack.py. Without it every step runs its numpy fallback: the same picture,
  about six times slower in a tab.

and writes engine.json beside it (version, native version, sha256, size), which the worker
reads first so a browser never keeps a stale zip.

    python tools/build_web_engine.py --wheel dist-wasm/astro_native-0.74.0-cp310-abi3-emscripten_5_0_3_wasm32.whl
    python tools/build_web_engine.py --check      # the committed engine still matches src/
    python tools/build_web_engine.py --checkup    # the picture check-up's own engine, see below

originstack.site/check-picture.html has a smaller engine, originstack-checkup.zip + checkup.json:
the Python files without the network weights and example pictures, and of the translations only the
check-up's sentences, plus tifffile. No Rust kernels. It does not wait for a release: rebuild it whenever
src/checkup*.py or its sentences change.

The committed engine follows releases, as the desktop downloads do: rebuild it on the release
branch after bumping VERSION (``--keep-native`` reuses the Rust kernels in the committed zip;
after a crate change take the wheel from CI's ``web-engine`` workflow). ``--check`` says
whether the committed engine still matches src/ and VERSION; between releases it usually
does not, and that is expected.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
from build_engine import engine_files  # noqa: E402

OUT_DIR = ROOT / 'docs' / 'browser' / 'engine'
ZIP_NAME = 'originstack-web.zip'
# Parts of the engine a browser run never reads (the desktop window's translations).
SKIP_PREFIXES = ('src/locales/',)
CHECKUP_ZIP = 'originstack-checkup.zip'
CHECKUP_MANIFEST = 'checkup.json'
_CHECKUP_SKIP = re.compile(r'src/data/(?!camera_profiles/)|src/locales/')
_TEXT = ('.py', '.json', '.md', '.txt', '.toml')
# A fixed time on every entry, so the same files give the same zip.
_ZIP_TIME = (2020, 1, 1, 0, 0, 0)


def python_files(root: Path = ROOT):
    """(path on disk, name in the zip) for the engine's Python side."""
    for path, name in engine_files(root):
        if name.startswith(SKIP_PREFIXES):
            continue
        yield path, name


def _content(path: Path) -> bytes:
    """The file as committed: a Windows checkout may have CRLF line ends in text files."""
    data = path.read_bytes()
    return data.replace(b'\r\n', b'\n') if path.suffix in _TEXT or not path.suffix else data


def tifffile_members(root: Path = ROOT):
    """(name, bytes) of the installed ``tifffile`` (BSD, pure Python), which Pyodide does not carry.
    Only the version the releases are built with (packaging/constraints.txt), so the zip is the same
    wherever it is built."""
    from importlib.metadata import distribution
    want = re.search(r'^tifffile==(\S+)', (root / 'packaging' / 'constraints.txt').read_text(encoding='utf-8'), re.M)[1]
    dist = distribution('tifffile')
    if dist.version != want:
        raise SystemExit(f'tifffile {dist.version} is installed; the engine needs {want}')
    names = {'tifffile/__init__.py', 'tifffile/tifffile.py', 'tifffile/_imagecodecs.py'}
    for f in dist.files:
        name = f.as_posix()
        if name in names:
            yield name, _content(Path(f.locate()))
        elif name.endswith('/LICENSE'):
            yield 'tifffile/LICENSE', _content(Path(f.locate()))


def checkup_catalogs(root: Path = ROOT):
    """(name, bytes) of the translations, cut down to the check-up's own sentences."""
    from i18n_strings import _literal_calls
    keys = {k for f in ('checkup.py', 'checkup_report.py', 'browser_run.py')
            for k in _literal_calls(root / 'src' / f)}
    for path in sorted((root / 'src' / 'locales').glob('*.json')):
        catalog = json.loads(path.read_text(encoding='utf-8'))
        kept = {k: v for k, v in catalog.items() if k in keys}
        yield f'src/locales/{path.name}', json.dumps(kept, ensure_ascii=False).encode('utf-8')


def checkup_members(root: Path = ROOT):
    """(name, bytes) of the picture check-up's engine."""
    for path, name in engine_files(root):
        if not _CHECKUP_SKIP.match(name):
            yield name, _content(path)
    yield from tifffile_members(root)
    yield from checkup_catalogs(root)


def _zip(members) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name, data in members:
            info = zipfile.ZipInfo(name, _ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)
    return buf.getvalue()


def build_checkup(out_dir: Path = OUT_DIR, root: Path = ROOT) -> dict:
    data = _zip(sorted(checkup_members(root)))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / CHECKUP_ZIP).write_bytes(data)
    manifest = {'name': 'originstack-checkup', 'version': (root / 'VERSION').read_text(encoding='utf-8').strip(),
                'file': CHECKUP_ZIP, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    (out_dir / CHECKUP_MANIFEST).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n')
    return manifest


def check_checkup(out_dir: Path = OUT_DIR, root: Path = ROOT) -> list:
    """Problems with the committed check-up engine: empty when it holds today's check-up. The rest
    of ``src/`` may be newer; contents are compared, since zlib versions pack them differently."""
    data = (out_dir / CHECKUP_ZIP).read_bytes()
    manifest = json.loads((out_dir / CHECKUP_MANIFEST).read_text(encoding='utf-8'))
    problems = []
    if hashlib.sha256(data).hexdigest() != manifest.get('sha256'):
        problems.append(f'{CHECKUP_MANIFEST} does not describe the committed zip')
    own = [(f'src/{p.name}', _content(p)) for p in
           [*sorted((root / 'src').glob('checkup*.py')), root / 'src' / 'browser_run.py']]
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = set(zf.namelist())
        problems += [f'{name} is out of date in {CHECKUP_ZIP}: run python tools/build_web_engine.py --checkup'
                     for name, want in [*own, *checkup_catalogs(root)]
                     if name not in names or zf.read(name) != want]
    return problems


def native_members_from_zip(zf: zipfile.ZipFile):
    """(name, bytes) of the astro_native package inside a wheel or an earlier engine zip."""
    for name in zf.namelist():
        if name.startswith('astro_native/') and not name.endswith('/'):
            yield name, zf.read(name)


def _wheel_version(wheel: Path) -> str | None:
    m = re.match(r'astro_native-([^-]+)-', wheel.name)
    return m.group(1) if m else None


def _committed_manifest(out_dir: Path) -> dict:
    try:
        return json.loads((out_dir / 'engine.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def build_bytes(native: list | None, root: Path = ROOT) -> bytes:
    files = [(name, path.read_bytes()) for path, name in sorted(python_files(root), key=lambda t: t[1])]
    return _zip(files + sorted(native or []))


def committed_native(out_dir: Path = OUT_DIR) -> list | None:
    p = out_dir / ZIP_NAME
    if not p.exists():
        return None
    with zipfile.ZipFile(p) as zf:
        members = list(native_members_from_zip(zf))
    return members or None


def python_digest(data: bytes) -> str:
    """sha256 over the zip's Python entries only (names and contents), so --check does not
    depend on the native build."""
    h = hashlib.sha256()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in sorted(zf.namelist()):
            if name.startswith('astro_native/'):
                continue
            h.update(name.encode() + b'\0' + zf.read(name) + b'\0')
    return h.hexdigest()


def build(wheel: Path | None = None, keep_native: bool = False, out_dir: Path = OUT_DIR,
          root: Path = ROOT) -> dict:
    native, native_version = None, None
    if wheel is not None:
        if 'emscripten' not in wheel.name or 'wasm32' not in wheel.name:
            raise SystemExit(f'{wheel.name} is not a WebAssembly (emscripten wasm32) wheel')
        with zipfile.ZipFile(wheel) as zf:
            native = list(native_members_from_zip(zf))
        if not native:
            raise SystemExit(f'{wheel} holds no astro_native module')
        native_version = _wheel_version(wheel)
    elif keep_native:
        native = committed_native(out_dir)
        native_version = _committed_manifest(out_dir).get('native') if native else None
    data = build_bytes(native, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ZIP_NAME).write_bytes(data)
    manifest = {
        'name': 'originstack-web',
        'version': (root / 'VERSION').read_text(encoding='utf-8').strip(),
        'native': native_version,
        'file': ZIP_NAME,
        'size': len(data),
        'sha256': hashlib.sha256(data).hexdigest(),
        'python_sha256': python_digest(data),
    }
    (out_dir / 'engine.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def check(out_dir: Path = OUT_DIR, root: Path = ROOT) -> list:
    """Problems with the committed engine: empty when it matches src/ and VERSION."""
    problems = []
    mpath = out_dir / 'engine.json'
    zpath = out_dir / ZIP_NAME
    if not (mpath.exists() and zpath.exists()):
        return [f'{zpath.relative_to(root)} or engine.json is missing']
    manifest = json.loads(mpath.read_text(encoding='utf-8'))
    data = zpath.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest.get('sha256'):
        problems.append('engine.json does not describe the committed zip')
    if python_digest(data) != python_digest(build_bytes(None, root)):
        problems.append('the engine is older than src/: run python tools/build_web_engine.py '
                        '--keep-native')
    version = (root / 'VERSION').read_text(encoding='utf-8').strip()
    if manifest.get('version') != version:
        problems.append(f"engine.json says {manifest.get('version')}, VERSION says {version}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--wheel', type=Path, default=None,
                    help='astro_native wheel built for Pyodide (emscripten wasm32)')
    ap.add_argument('--keep-native', action='store_true',
                    help='reuse the Rust kernels in the committed engine')
    ap.add_argument('--check', action='store_true',
                    help='only check that the committed engine matches src/ '
                         "(with --checkup: the check-up's own files)")
    ap.add_argument('--checkup', action='store_true',
                    help="build only the picture check-up's engine")
    ap.add_argument('--out', type=Path, default=OUT_DIR, help='output folder')
    a = ap.parse_args(argv)
    if a.check:
        problems = check_checkup(a.out) if a.checkup else check(a.out)
        for p in problems:
            print(p)
        return 1 if problems else 0
    if a.checkup:
        m = build_checkup(a.out)
        print(f"{a.out / CHECKUP_ZIP}: {m['size'] / 1e6:.1f} MB, OriginStack {m['version']}")
        return 0
    m = build(a.wheel, a.keep_native, a.out)
    print(f"{a.out / ZIP_NAME}: {m['size'] / 1e6:.1f} MB, OriginStack {m['version']}, "
          f"native {m['native'] or 'none (numpy only)'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
