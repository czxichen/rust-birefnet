#!/usr/bin/env bash
# Fetch and build the native MLX runtime this crate links against.
#
#   ./scripts/fetch_mlx.sh
#
# What it does
#   1. downloads the prebuilt `mlx-metal` wheel from PyPI (contains
#      libmlx.dylib, mlx.metallib and the C++ headers) — no Xcode/Metal
#      toolchain required, the kernels are already compiled;
#   2. clones mlx-c and builds `libmlxc.a` against those headers;
#   3. stages everything into .native/install/{lib,include}.
#
# Override versions with MLX_VERSION / MLXC_REF (see below).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NATIVE="$ROOT/.native"
INSTALL="$NATIVE/install"
MLX_VERSION="${MLX_VERSION:-0.32.4}"
MLXC_REF="${MLXC_REF:-a26f2d584a14}"
PY="${PYTHON:-python3}"

mkdir -p "$NATIVE/dl" "$INSTALL/lib" "$INSTALL/include"

echo "==> downloading mlx-metal==$MLX_VERSION (macOS arm64 wheel)"
"$PY" - "$MLX_VERSION" "$NATIVE/dl" <<'PY'
import json, sys, urllib.request, os, re
ver, out = sys.argv[1], sys.argv[2]
url = f"https://pypi.org/pypi/mlx-metal/{ver}/json"
data = json.load(urllib.request.urlopen(url, timeout=60))
cands = [u for u in data["urls"] if u["filename"].endswith(".whl") and "macosx" in u["filename"] and "arm64" in u["filename"]]
if not cands:
    sys.exit("no arm64 macOS wheel found for mlx-metal " + ver)
whl = cands[0]
dest = os.path.join(out, whl["filename"])
if not os.path.exists(dest):
    print("   ", whl["url"])
    urllib.request.urlretrieve(whl["url"], dest)
print(dest)
PY

WHEEL=$(ls -t "$NATIVE"/dl/mlx_metal-*.whl | head -1)
echo "==> extracting $(basename "$WHEEL")"
rm -rf "$NATIVE/mlx-wheel"
mkdir -p "$NATIVE/mlx-wheel"
unzip -q -o "$WHEEL" -d "$NATIVE/mlx-wheel"
WROOT="$NATIVE/mlx-wheel/mlx"

cp "$WROOT/lib/libmlx.dylib" "$INSTALL/lib/"
cp "$WROOT/lib/mlx.metallib" "$INSTALL/lib/"
cp -R "$WROOT/include/mlx" "$INSTALL/include/"

if [ ! -d "$NATIVE/mlx-c/.git" ]; then
  echo "==> cloning mlx-c @ $MLXC_REF"
  git clone https://github.com/ml-explore/mlx-c.git "$NATIVE/mlx-c"
fi
git -C "$NATIVE/mlx-c" fetch --all --quiet
git -C "$NATIVE/mlx-c" checkout --quiet "$MLXC_REF"

# cmake/ninja: use the caller's, else a local venv
if ! command -v cmake >/dev/null 2>&1; then
  if [ -x "$ROOT/.venv-build/bin/cmake" ]; then
    export PATH="$ROOT/.venv-build/bin:$PATH"
  else
    echo "==> installing cmake+ninja into .venv-build"
    "$PY" -m venv "$ROOT/.venv-build"
    "$ROOT/.venv-build/bin/python" -m pip install --quiet --upgrade pip
    "$ROOT/.venv-build/bin/pip" install --quiet cmake ninja
    export PATH="$ROOT/.venv-build/bin:$PATH"
  fi
fi

echo "==> building mlx-c (static)"
cmake -S "$NATIVE/mlx-c" -B "$NATIVE/b-mlxc" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMLX_C_BUILD_EXAMPLES=OFF \
  -DMLX_C_USE_SYSTEM_MLX=ON \
  -DCMAKE_PREFIX_PATH="$WROOT" \
  -DCMAKE_INSTALL_PREFIX="$INSTALL" >/dev/null
cmake --build "$NATIVE/b-mlxc" -j "$(sysctl -n hw.ncpu)" >/dev/null
cmake --install "$NATIVE/b-mlxc" >/dev/null

echo "==> done"
ls -lh "$INSTALL/lib" | sed 's/^/    /'
echo
echo "libmlx.dylib and mlx.metallib are what a shipped bundle needs;"
echo "libmlxc.a is linked into the Rust binary at build time."
