#!/usr/bin/env bash
# Build a self-contained, relocatable directory with the CLI plus the MLX
# runtime it needs:
#
#   dist/
#     birefnet          (the binary; rpath = @loader_path/lib)
#     lib/libmlx.dylib
#     lib/mlx.metallib
#
#   ./scripts/bundle.sh && ./dist/birefnet --model ... --input ...
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export CARGO_HOME="${CARGO_HOME:-$ROOT/.cargohome}"

cargo build --release

DIST="$ROOT/dist"
rm -rf "$DIST"
mkdir -p "$DIST/lib"

cp target/release/birefnet "$DIST/"
cp .native/install/lib/libmlx.dylib "$DIST/lib/"
cp .native/install/lib/mlx.metallib "$DIST/lib/"

# Rewrite the absolute dev rpath away so the bundle works from any location.
if command -v install_name_tool >/dev/null 2>&1; then
  install_name_tool -delete_rpath "$ROOT/.native/install/lib" "$DIST/birefnet" 2>/dev/null || true
  codesign --force --sign - "$DIST/birefnet" 2>/dev/null || true
fi

echo "==> bundle:"
du -sh "$DIST"/lib/* "$DIST/birefnet" | sed 's/^/    /'
echo
echo "==> smoke test (no model needed):"
"$DIST/birefnet" --help >/dev/null 2>&1 && echo "    ok: $DIST/birefnet --help"
echo "    run: $DIST/birefnet --model /path/to/BiRefNet-portrait --input photo.jpg --output cutout.png"
