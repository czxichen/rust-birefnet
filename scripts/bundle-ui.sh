#!/usr/bin/env bash
# Build the GPUI app and wrap it in a self-contained .app bundle:
#
#   dist/BiRefNet Studio.app
#     Contents/Info.plist          (includes NSCameraUsageDescription)
#     Contents/MacOS/birefnet-ui   (rpath: @loader_path/lib)
#     Contents/MacOS/lib/libmlx.dylib
#     Contents/MacOS/lib/mlx.metallib
#
#   ./scripts/bundle-ui.sh && open "dist/BiRefNet Studio.app"
#
# The UI crate uses the user's normal CARGO_HOME (unlike the root crate, which
# builds against the vendored .cargohome), because gpui and its dependencies
# live in the default registry cache.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/ui"

cargo build --release --offline

APP="$ROOT/dist/BiRefNet Studio.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS/lib"

cp "$ROOT/ui/Info.plist" "$APP/Contents/Info.plist"
cp "$ROOT/ui/target/release/birefnet-ui" "$APP/Contents/MacOS/"
cp "$ROOT/.native/install/lib/libmlx.dylib" "$APP/Contents/MacOS/lib/"
cp "$ROOT/.native/install/lib/mlx.metallib" "$APP/Contents/MacOS/lib/"

# The dev rpath points at the checkout; a distributed bundle should only rely
# on its own lib directory.
if command -v install_name_tool >/dev/null 2>&1; then
  install_name_tool -delete_rpath "$ROOT/.native/install/lib" \
    "$APP/Contents/MacOS/birefnet-ui" 2>/dev/null || true
fi

# Ad-hoc signature: required for a stable TCC identity (camera permission).
codesign --force --deep --sign - "$APP" 2>/dev/null \
  || echo "warning: codesign failed; camera access may be denied" >&2

echo "==> bundle:"
du -sh "$APP" | sed 's/^/    /'
otool -l "$APP/Contents/MacOS/birefnet-ui" | grep -A1 LC_RPATH | grep path | sed 's/^/    rpath:/'
echo
echo "    run: open \"$APP\""
