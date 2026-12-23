#!/usr/bin/env bash
# Build ext/astro_native (the Rust kernels) for the browser version: a wheel for Pyodide
# (Python compiled to WebAssembly), which tools/build_web_engine.py puts into the engine
# the page downloads (docs/browser/engine/originstack-web.zip).
#
#   tools/build_wasm_native.sh [OUT_DIR]     (default: ext/astro_native/target/wheels-wasm)
#
# Needs the Python minor version Pyodide is built with (3.14 for 314.x; pyodide-build refuses
# another, unless XBUILDENV_URL is given), rustup, and a network that reaches GitHub and crates.io. It installs
# pyodide-build and maturin with pip, the cross-build environment and Emscripten that this
# Pyodide version was built with, and the Rust toolchain that environment names, with the
# wasm32-unknown-emscripten target. Then it builds with:
#   - no default features (no wgpu GPU path: a tab has no GPU access from Python),
#   - +simd128 (WebAssembly SIMD, in every current browser; nn.rs's learned-sharpening
#     kernel uses it), and
#   - SIDE_MODULE=2, how Pyodide loads extension modules.
# A tab has no threads: lib.rs starts rayon with one thread on the caller under Emscripten.
set -euo pipefail

PYODIDE_VERSION="${PYODIDE_VERSION:-314.0.8}"   # keep in step with docs/browser/worker.js
PYODIDE_BUILD_VERSION="${PYODIDE_BUILD_VERSION:-0.39.4}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(realpath -m "${1:-${ROOT}/ext/astro_native/target/wheels-wasm}")"

python -m pip install --quiet "pyodide-build==${PYODIDE_BUILD_VERSION}" "maturin>=1.7,<2"
if [ -n "${XBUILDENV_URL:-}" ]; then          # a mirror, for machines that cannot reach GitHub Pages
  pyodide xbuildenv install --url "${XBUILDENV_URL}"
else
  pyodide xbuildenv install "${PYODIDE_VERSION}"
fi
pyodide xbuildenv install-emscripten

cfg() { pyodide config get "$1"; }
RUST_TOOLCHAIN="$(cfg rust_toolchain)"
PY_VERSION="$(cfg python_version)"
EMSDK_DIR="$(cfg emsdk_dir)"
rustup toolchain install "${RUST_TOOLCHAIN}" --profile minimal --target wasm32-unknown-emscripten

# shellcheck disable=SC1091
source "${EMSDK_DIR}/emsdk_env.sh" >/dev/null
export RUSTUP_TOOLCHAIN="${RUST_TOOLCHAIN}"
export RUSTFLAGS="$(cfg rustflags) -C target-feature=+simd128"
export PYO3_CROSS_PYTHON_VERSION="${PY_VERSION%.*}"
export CARGO_TARGET_DIR="${ROOT}/ext/astro_native/target/wasm"

cd "${ROOT}/ext/astro_native"
maturin build --release --target wasm32-unknown-emscripten --no-default-features --out "${OUT}"
ls "${OUT}"/astro_native-*emscripten*wasm32.whl
