#!/usr/bin/env bash
# Build the wheels the Android app needs and PyPI does not have: SciPy and Pillow for
# CPython 3.14, arm64-v8a and x86_64. Run on Linux x86_64 (WSL will do); about 2 GB of
# downloads and 15 GB of disk.
#
#   tools/build_android_wheels.sh OUT_DIR [scipy] [pillow]      (default: both)
#   ABIS=arm64_v8a tools/build_android_wheels.sh ...            (default: arm64_v8a x86_64)
#
# Copy the wheels into android/app/wheels, beside tools/build_android_native.py's.
#
# - SciPy is built without Fortran (its `_without-fortran` option: only the deprecated
#   scipy.odr is missing) on OpenBLAS with its C LAPACK, single-threaded: the engine runs its
#   own threads. OpenBLAS ends up inside the wheel.
# - Pillow has JPEG, PNG and FreeType only: what the engine writes and draws.
# - Every library has 16 KB segments (phones with 16 KB pages, the Play Store).
#
# Needs git-free basics (gcc, make, curl, tar), uv, and accepted Android SDK licences:
# put your SDK's licenses/android-sdk-license into $WORK/sdk/licenses first. WORK (default
# /var/tmp/originstack-android) keeps the downloads and OpenBLAS between runs. Its path ends up
# in the libraries, so not a folder with a user name in it.
set -euo pipefail

OUT="$(realpath -m "${1:?usage: build_android_wheels.sh OUT_DIR [scipy] [pillow]}")"; shift
WHAT="${*:-scipy pillow}"
WORK="${WORK:-/var/tmp/originstack-android}"
ABIS="${ABIS:-arm64_v8a x86_64}"
JOBS="${JOBS:-$(($(nproc) / 2))}"           # per ABI; they are built at once
API=26                                      # android/app/build.gradle.kts minSdk
NUMPY=2.6.0rc1                              # android/app/build.gradle.kts
MESON=1.12.0
NDK=28.2.13676358                           # for OpenBLAS and the image libraries
NDK_PYTHON=27.3.13750724                    # the one CPython 3.14's own Android build names

mkdir -p "$WORK"/{dl,src,sdk/cmdline-tools,sdk/licenses} "$OUT"
cd "$WORK"

get() {                                     # get NAME SHA256 URL [URL...]: into dl/, checked
  local name=$1 sum=$2 url; shift 2
  for url in "$@"; do
    [ -f "dl/$name" ] && break
    curl -fsSL --retry 2 -o "dl/$name.part" "$url" && mv "dl/$name.part" "dl/$name" || echo "refused: $url"
  done
  echo "$sum  dl/$name" | sha256sum --check --quiet
}
sdist() { python3 - "$1" "$2" <<'P'
import json, sys, urllib.request
d = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/{sys.argv[1]}/{sys.argv[2]}/json'))
print(next(u['url'] for u in d['urls'] if u['packagetype'] == 'sdist'))
P
}
get openblas.tgz cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed \
  https://github.com/OpenMathLib/OpenBLAS/archive/refs/tags/v0.3.34.tar.gz
get jpeg.tgz 6d47c2b56790451c118a7a5d6a905c7a0f0ca51ba7adeaf5321f576d95ed385a \
  https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.2.2/libjpeg-turbo-3.2.2.tar.gz
get ft.tgz 174d9e53402e1bf9ec7277e22ec199ba3e55a6be2c0740cb18c0ee9850fc8c34 \
  https://download.savannah.gnu.org/releases/freetype/freetype-2.14.1.tar.gz \
  https://downloads.sourceforge.net/project/freetype/freetype2/2.14.1/freetype-2.14.1.tar.gz
get scipy.tgz 52c4b7422442aba924d03ad4019852b08a92e64ea187b933135687bfe2747307 "$(sdist scipy 1.18.1)"
get pillow.tgz cdcd1ba258178f7356d74170c9a81ba4eab6a5d55748bc402a5a2a6fe6be3510 "$(sdist pillow 13.0.0)"
for f in openblas jpeg ft scipy pillow; do
  [ -d "src/$f" ] || { mkdir "src/$f"; tar xzf "dl/$f.tgz" -C "src/$f" --strip 1; }
done

if [ ! -d jdk ]; then
  curl -fsSL -o dl/jdk.tgz https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jdk/hotspot/normal/eclipse
  mkdir jdk; tar xzf dl/jdk.tgz -C jdk --strip 1
fi
export JAVA_HOME="$WORK/jdk" ANDROID_HOME="$WORK/sdk"
if [ ! -d sdk/cmdline-tools/latest ]; then
  curl -fsSL -o dl/tools.zip https://dl.google.com/android/repository/commandlinetools-linux-17093898_latest.zip
  python3 -m zipfile -e dl/tools.zip sdk/cmdline-tools
  mv sdk/cmdline-tools/cmdline-tools sdk/cmdline-tools/latest
  chmod +x sdk/cmdline-tools/latest/bin/*
fi
for v in $NDK $NDK_PYTHON; do
  [ -d "sdk/ndk/$v" ] || sdk/cmdline-tools/latest/bin/sdkmanager "ndk;$v" </dev/null >/dev/null
  [ -d "sdk/ndk/$v" ] || { echo "NDK $v not installed: is the licence in $WORK/sdk/licenses?"; exit 1; }
done
[ -d venv ] || uv venv -q --python 3.14 venv
uv pip install -q --python venv/bin/python cibuildwheel==4.4.0 cmake ninja
export PATH="$WORK/venv/bin:$PATH"
LLVM="$ANDROID_HOME/ndk/$NDK/toolchains/llvm/prebuilt/linux-x86_64"

triple() { case "$1" in arm64_v8a) echo aarch64-linux-android ;; *) echo x86_64-linux-android ;; esac; }

cibw() {                                    # cibw ABI PROJECT ENVIRONMENT CONFIG_SETTINGS
  ( cd "$2"
    env TMPDIR="$WORK" CIBW_PLATFORM=android CIBW_ARCHS="$1" CIBW_BUILD='cp314-*' \
      CIBW_BUILD_FRONTEND=build CIBW_BEFORE_ALL= CIBW_BEFORE_BUILD= CIBW_TEST_COMMAND= \
      CIBW_TEST_EXTRAS= CIBW_TEST_REQUIRES= CIBW_ENVIRONMENT="ANDROID_API_LEVEL=$API $3" \
      CIBW_CONFIG_SETTINGS="$4" cibuildwheel --output-dir "$OUT" . )
}

openblas() {
  local abi=$1 target=ARMV8 bin="$LLVM/bin" t; t=$(triple "$1")
  [ -f "blas/$abi/lib/libopenblas.so" ] && return
  [ "$abi" = x86_64 ] && target=NEHALEM
  rm -rf "b-blas-$abi"; cp -r src/openblas "b-blas-$abi"
  local flags=(TARGET=$target BINARY=64 OSNAME=Android CROSS=1 HOSTCC=gcc CC="$bin/${t}24-clang"
    AR="$bin/llvm-ar" RANLIB="$bin/llvm-ranlib" NOFORTRAN=1 USE_THREAD=0 USE_LOCKING=1
    NO_AFFINITY=1 DYNAMIC_ARCH=0)
  make -C "b-blas-$abi" -j"$JOBS" "${flags[@]}" LDFLAGS="-Wl,-z,max-page-size=16384 -lm" libs netlib shared
  make -C "b-blas-$abi" "${flags[@]}" PREFIX="$WORK/blas/$abi" install
}

scipy() {
  local abi=$1; openblas "$abi"
  rm -rf "b-scipy-$abi"; cp -r src/scipy "b-scipy-$abi"
  # the NumPy it is built against has to have Android wheels; Meson 1.13.0 and 1.13.1 write
  # an empty `-Wl,-rpath,` when cross-compiling, which eats the static library after it
  sed -i "s/\"numpy>=2.0.0,<2.8\"/\"numpy==$NUMPY\", \"meson==$MESON\"/" "b-scipy-$abi/pyproject.toml"
  grep -q "meson==$MESON" "b-scipy-$abi/pyproject.toml"
  # Android: an extension module names libpython among its libraries; Meson leaves it out
  sed -i "0,/^if not get_option('_without-fortran')/s//add_project_link_arguments('-lpython3.14', language: ['c', 'cpp'])\n&/" \
    "b-scipy-$abi/meson.build"
  grep -q lpython3.14 "b-scipy-$abi/meson.build"
  # Android's C library has no pthread_*affinity_np below API 36: no thread pinning
  local f="b-scipy-$abi/subprojects/duccfft/ducc0/infra/threading.cc"
  sed -i '/^#if __has_include(<pthread.h>) && defined(__linux__)/s/$/ \&\& !defined(__ANDROID__)/' "$f"
  [ "$(grep -c '!defined(__ANDROID__)' "$f")" = 3 ]
  # its long double on x86_64 is 128-bit, not the 80-bit one Boost takes for granted there
  f="b-scipy-$abi/subprojects/boost_math/math/include/boost/math/special_functions/detail/fp_traits.hpp"
  sed -i -e 's/^#elif defined(__i386) .*_M_IX86) \\$/#elif (LDBL_MANT_DIG != 113) \&\& (defined(__i386) || defined(__i386__) || defined(_M_IX86) \\/' \
    -e 's/^    || defined(__x86_64) || defined(__x86_64__) || defined(_M_X64)$/&)/' "$f"
  [ "$(grep -c 'LDBL_MANT_DIG != 113\|_M_X64))$' "$f")" = 2 ]
  local b="$WORK/blas/$abi/lib"
  cibw "$abi" "b-scipy-$abi" "PKG_CONFIG_PATH=$b/pkgconfig LD_LIBRARY_PATH=$b" \
    "setup-args=-D_without-fortran=true setup-args=-Dblas=openblas setup-args=-Dlapack=openblas compile-args=-j$JOBS compile-args=-k0"
}

pillow() {
  local abi=$1 d="$WORK/imgdeps/$1" usr="$LLVM/sysroot/usr" simd=ON
  [ "$abi" = x86_64 ] && simd=OFF           # its SIMD needs nasm
  local c=(-GNinja -DCMAKE_TOOLCHAIN_FILE="$ANDROID_HOME/ndk/$NDK/build/cmake/android.toolchain.cmake"
    -DANDROID_ABI="${abi/arm64_v8a/arm64-v8a}" -DANDROID_PLATFORM=android-$API
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$d" -DCMAKE_POSITION_INDEPENDENT_CODE=ON)
  cmake -S src/jpeg -B "b-jpeg-$abi" "${c[@]}" -DENABLE_SHARED=OFF -DWITH_TURBOJPEG=OFF -DWITH_SIMD=$simd
  cmake --build "b-jpeg-$abi" --target install
  cmake -S src/ft -B "b-ft-$abi" "${c[@]}" -DBUILD_SHARED_LIBS=OFF -DFT_DISABLE_ZLIB=ON \
    -DFT_DISABLE_BZIP2=ON -DFT_DISABLE_PNG=ON -DFT_DISABLE_HARFBUZZ=ON -DFT_DISABLE_BROTLI=ON
  cmake --build "b-ft-$abi" --target install
  cp "$usr"/include/{zlib,zconf}.h "$d/include/"              # Android's own libz.so
  cp "$usr/lib/$(triple "$abi")/$API/libz.so" "$d/lib/"
  rm -rf "b-pillow-$abi"; cp -r src/pillow "b-pillow-$abi"
  local off=; for f in raqm imagequant lcms webp tiff avif jpeg2000 xcb; do off+=" $f=disable"; done
  cibw "$abi" "b-pillow-$abi" \
    "PKG_CONFIG_PATH=$d/lib/pkgconfig JPEG_ROOT=$d FREETYPE_ROOT=$d ZLIB_ROOT=$d" \
    "platform-guessing=disable jpeg=enable zlib=enable freetype=enable$off"
}

failed=0
for what in $WHAT; do
  pids=()
  for abi in $ABIS; do
    # a fresh shell: `set -e` is off inside a function whose status is tested
    ( set -e; "$what" "$abi" ) > "$what-$abi.log" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || failed=1; done
done
[ $failed = 0 ] || { echo "failed; the logs are in $WORK/*.log"; exit 1; }
ls -l "$OUT"
