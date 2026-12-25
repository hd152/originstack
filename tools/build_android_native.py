"""Build ext/astro_native (the Rust kernels) for the Android app: one wheel per ABI.

    python tools/build_android_native.py [--abi arm64-v8a x86_64] [--out android/app/wheels]

The app's Gradle build (android/app/build.gradle.kts) installs the wheels it finds in
android/app/wheels. Needs rustup with the Android targets
(``rustup target add aarch64-linux-android x86_64-linux-android``) and an NDK: ``--ndk``,
``ANDROID_NDK_HOME``, or the newest one in the Android SDK.

An Android extension module must name libpython among its libraries (Linux ones leave it out),
so the script fetches the headers-and-libraries package of the Python the app carries
(Chaquopy's, from Maven Central; the same file the Gradle plugin downloads) and links against
it. Built without the wgpu proper coadd, and with 16 KB segments, which newer devices need.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / 'ext' / 'astro_native'
PYTHON_VERSION = '3.14'
PYTHON_BUILD = '3.14.8-0'           # com.chaquo.python:target
# Maven Central, which turns shared CI addresses away at times (HTTP 429), and Google's mirror of it
PYTHON_HOSTS = ('https://repo.maven.apache.org/maven2',
                'https://maven-central.storage-download.googleapis.com/maven2')
PYTHON_PATH = '/com/chaquo/python/target/{b}/target-{b}-{abi}.zip'
PYTHON_SHA256 = {       # of PYTHON_BUILD
    'arm64-v8a': '13e1b17b2bd52983e13bf830a47317109f51a00ed23ecd91e8bc7d007c3f9033',
    'x86_64': '1708385fd325d69efd95b97c2c0006840d2f6a756426e6c20b0dd6fa1bdcfe0f'}
MIN_API = 26                        # android/app/build.gradle.kts minSdk
TRIPLES = {'arm64-v8a': 'aarch64-linux-android', 'x86_64': 'x86_64-linux-android'}


def find_ndk(given: str | None) -> Path:
    if given or os.environ.get('ANDROID_NDK_HOME'):
        return Path(given or os.environ['ANDROID_NDK_HOME'])
    sdks = [os.environ.get('ANDROID_HOME'), os.environ.get('ANDROID_SDK_ROOT'),
            os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Android', 'Sdk'),
            os.path.expanduser('~/Android/Sdk'), os.path.expanduser('~/Library/Android/sdk')]
    for sdk in filter(None, sdks):
        found = [p for p in Path(sdk, 'ndk').glob('*') if (p / 'source.properties').exists()]
        if found:
            return max(found, key=lambda p: [int(n) for n in re.findall(r'\d+', p.name)])
    raise SystemExit('No Android NDK found: install one with sdkmanager or pass --ndk')


def fetch_python(abi: str, waits=(0, 10, 30)) -> bytes:
    """Chaquopy's Python package for ``abi``, checked; every host in turn, then again after a wait."""
    for wait in waits:
        time.sleep(wait)
        for host in PYTHON_HOSTS:
            url = host + PYTHON_PATH.format(b=PYTHON_BUILD, abi=abi)
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
            except OSError as e:            # HTTPError and URLError included
                print(f'{url}: {e}', file=sys.stderr)
                continue
            if hashlib.sha256(data).hexdigest() == PYTHON_SHA256[abi]:
                return data
            print(f'{url}: not the expected file', file=sys.stderr)
    raise SystemExit(f'Could not download Python {PYTHON_BUILD} for {abi}')


def python_lib_dir(abi: str, cache: Path) -> Path:
    """The folder with libpython for ``abi``, downloaded once."""
    lib = cache / f'python-{PYTHON_BUILD}-{abi}'
    so = lib / f'libpython{PYTHON_VERSION}.so'
    if not so.exists():
        lib.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(fetch_python(abi))) as zf:
            for name in zf.namelist():
                if name.startswith(f'jniLibs/{abi}/libpython'):
                    (lib / Path(name).name).write_bytes(zf.read(name))
    return lib


def cargo_build(abi: str, ndk: Path, cache: Path) -> Path:
    triple = TRIPLES[abi]
    host = next((ndk / 'toolchains' / 'llvm' / 'prebuilt').iterdir())
    suffix = '.cmd' if os.name == 'nt' else ''
    clang = host / 'bin' / f'{triple}{MIN_API}-clang{suffix}'
    target = CRATE / 'target' / 'android'
    env_triple = triple.upper().replace('-', '_')
    env = dict(os.environ,
               PYO3_CROSS_PYTHON_VERSION=PYTHON_VERSION,
               CARGO_TARGET_DIR=str(target))
    env[f'CARGO_TARGET_{env_triple}_LINKER'] = str(clang)
    # -L, not PYO3_CROSS_LIB_DIR: PyO3 wants a _sysconfigdata file there, which the package lacks
    # remap: panic messages name the crates' source files, under the builder's home folder
    env[f'CARGO_TARGET_{env_triple}_RUSTFLAGS'] = (
        f'-L native={python_lib_dir(abi, cache).as_posix()} -C link-arg=-Wl,-z,max-page-size=16384'
        f' --remap-path-prefix={Path.home()}=~')
    subprocess.run(['cargo', 'build', '--release', '--lib', '--target', triple,
                    '--no-default-features'], cwd=CRATE, env=env, check=True)
    return target / triple / 'release' / 'libastro_native.so'


def crate_version() -> str:
    return re.search(r'^version = "([^"]+)"', (CRATE / 'Cargo.toml').read_text(encoding='utf-8'),
                     re.M).group(1)


def write_wheel(so: Path, abi: str, out: Path) -> Path:
    version = crate_version()
    tag = f'cp310-abi3-android_{MIN_API}_{abi.replace("-", "_")}'
    info = f'astro_native-{version}.dist-info'
    files = {
        'astro_native/__init__.py': (
            b'from .astro_native import *\n'
            b'from .astro_native import __doc__, __version__  # noqa: F401\n'),
        'astro_native/astro_native.abi3.so': so.read_bytes(),
        f'{info}/METADATA': (f'Metadata-Version: 2.1\nName: astro_native\nVersion: {version}\n'
                             'License: GPL-3.0-or-later\n').encode(),
        f'{info}/WHEEL': ('Wheel-Version: 1.0\nGenerator: build_android_native\n'
                          f'Root-Is-Purelib: false\nTag: {tag}\n').encode(),
    }
    record = ''
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
        record += f'{name},sha256={digest},{len(data)}\n'
    files[f'{info}/RECORD'] = (record + f'{info}/RECORD,,\n').encode()
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f'astro_native-*_{abi.replace("-", "_")}.whl'):
        old.unlink()
    wheel = out / f'astro_native-{version}-{tag}.whl'
    with zipfile.ZipFile(wheel, 'w', zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return wheel


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--abi', nargs='+', choices=list(TRIPLES), default=list(TRIPLES))
    ap.add_argument('--ndk', default=None)
    ap.add_argument('--out', type=Path, default=ROOT / 'android' / 'app' / 'wheels')
    a = ap.parse_args(argv)
    ndk = find_ndk(a.ndk)
    cache = CRATE / 'target' / 'android-python'
    for abi in a.abi:
        wheel = write_wheel(cargo_build(abi, ndk, cache), abi, a.out)
        print(f'{wheel} ({wheel.stat().st_size / 1e6:.1f} MB)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
