"""Build the OriginStack *engine* archive: the command-line stacker without the Qt window.

The engine is what the Siril script (packaging/siril/OriginStack.py) downloads and runs in
Siril's own Python. It is the same code as the desktop app, minus the window: originstack.py,
src/ without src/qt_app/, VERSION, the licence files, and engine.json, which lists the Python
packages the engine needs (read from requirements.txt, PySide6 left out).

    python tools/build_engine.py --out dist/                       # pure Python, any platform
    python tools/build_engine.py --out dist/ --wheel astro_native-0.72.0-cp310-abi3-win_amd64.whl \
        --platform windows-x64                                     # with the Rust kernels

With --wheel, the native module is unpacked from the wheel into the archive's top folder, next
to originstack.py, where `import astro_native` finds it. The wheel is abi3 (CPython >= 3.10), so
one archive per platform serves every Python that Siril brings. Without it the engine runs every
step on its numpy fallback: the same results, slower.

Writes originstack-engine-<VERSION>[-<platform>].zip and a .sha256 beside it, and prints the
zip's path. The archive's entries all sit under one folder, originstack-engine-<VERSION>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Top-level files copied into the engine as they are.
TOP_FILES = ('originstack.py', 'VERSION', 'LICENSE', 'THIRD_PARTY_NOTICES.md')
# Parts of src/ the command line never uses (the Qt window).
SRC_EXCLUDE_DIRS = {'qt_app', '__pycache__'}
SRC_EXCLUDE_FILES = {'desktop_app.py'}
# requirements.txt names the engine leaves out: the window toolkit.
NOT_FOR_ENGINE = re.compile(r'^pyside6', re.IGNORECASE)
# Optional packages the engine uses when present (requirements.txt lists them in comments).
OPTIONAL = ['psutil>=5.9', 'tifffile>=2023.1', 'rawpy>=0.19', 'certifi']

PLATFORMS = ('windows-x64', 'linux-x86_64', 'macos-arm64', 'macos-x86_64')


def core_requirements(req_path: Path = ROOT / 'requirements.txt') -> list[str]:
    """The uncommented requirement lines of requirements.txt, without PySide6."""
    reqs = []
    for line in req_path.read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip()
        if not line or line.startswith('-'):
            continue
        if NOT_FOR_ENGINE.match(line):
            continue
        reqs.append(line)
    return reqs


def engine_files(root: Path = ROOT):
    """(path on disk, name inside the engine folder) for every file of the engine."""
    for name in TOP_FILES:
        p = root / name
        if p.exists():
            yield p, name
    src = root / 'src'
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = sorted(d for d in dirnames if d not in SRC_EXCLUDE_DIRS)
        rel_dir = Path(dirpath).relative_to(root)
        for fn in sorted(filenames):
            if fn in SRC_EXCLUDE_FILES or fn.endswith(('.pyc', '.pyo')):
                continue
            yield Path(dirpath) / fn, (rel_dir / fn).as_posix()


def native_members(wheel: Path):
    """(name in the wheel, name inside the engine) for the native module's files."""
    with zipfile.ZipFile(wheel) as zf:
        for name in zf.namelist():
            first = name.split('/', 1)[0]
            if first.endswith('.dist-info') or name.endswith('/'):
                continue
            if first.startswith('astro_native'):
                yield name, name


def build(out_dir: Path, wheel: Path | None = None, platform: str | None = None,
          root: Path = ROOT) -> Path:
    version = (root / 'VERSION').read_text(encoding='utf-8').strip()
    if wheel is not None and not platform:
        raise SystemExit('--wheel needs --platform')
    if platform and platform not in PLATFORMS:
        raise SystemExit(f'--platform must be one of {", ".join(PLATFORMS)}')
    stem = f'originstack-engine-{version}' + (f'-{platform}' if platform else '')
    top = f'originstack-engine-{version}'
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f'{stem}.zip'

    native_version = None
    manifest = {
        'name': 'originstack-engine',
        'version': version,
        'platform': platform or 'any',
        'python_requires': '>=3.11',
        'requires': core_requirements(root / 'requirements.txt'),
        'optional': OPTIONAL,
        'entry': 'originstack.py',
    }
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path, name in engine_files(root):
            zf.write(path, f'{top}/{name}')
        if wheel is not None:
            m = re.match(r'astro_native-([^-]+)-', wheel.name)
            native_version = m.group(1) if m else 'unknown'
            with zipfile.ZipFile(wheel) as wz:
                found = False
                for src_name, dst_name in native_members(wheel):
                    zf.writestr(f'{top}/{dst_name}', wz.read(src_name))
                    found = True
            if not found:
                raise SystemExit(f'{wheel} holds no astro_native module')
        manifest['native'] = native_version
        zf.writestr(f'{top}/engine.json', json.dumps(manifest, indent=2) + '\n')

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    (out_dir / f'{zip_path.name}.sha256').write_text(f'{digest}  {zip_path.name}\n', encoding='utf-8')
    return zip_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', type=Path, default=ROOT / 'packaging' / 'dist', help='output folder')
    ap.add_argument('--wheel', type=Path, default=None, help='astro_native wheel to include')
    ap.add_argument('--platform', choices=PLATFORMS, default=None,
                    help='platform name for the archive (needed with --wheel)')
    a = ap.parse_args(argv)
    path = build(a.out, a.wheel, a.platform)
    print(path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
