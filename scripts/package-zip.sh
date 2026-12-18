#!/usr/bin/env bash
#
# Package a portable zip for the given target triple.
#
# Layout:
#   dist/akagi-<version>-<os>-<arch>.zip
#     akagi-<version>-<os>-<arch>/
#       akagi[.exe]
#       runtime/python/<triple>/...
#       runtime/uv/<triple>/...
#       LICENSE.txt
#       NOTICE
#       README.txt
#
# Usage:
#   scripts/package-zip.sh <target-triple>
#
# Prerequisites:
#   1. Binary built into target/<triple>/release/akagi[.exe]
#      (e.g. via `cargo tauri build --no-bundle --target <triple>`)
#   2. Runtime fetched into runtime/{python,uv}/<triple>/
#      (e.g. via `scripts/fetch-runtime.sh <triple>`)
#
# Reads the package version from the first `version = "..."` line in
# Cargo.toml — that's the [package] version because [package] is the
# first table.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <target-triple>" >&2
  exit 2
fi

TARGET="$1"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="$(grep -m1 '^version = ' "$ROOT/Cargo.toml" | cut -d'"' -f2)"

case "$TARGET" in
  x86_64-unknown-linux-gnu) OS=linux;   ARCH=x64;   EXE=akagi ;;
  aarch64-apple-darwin)     OS=macos;   ARCH=arm64; EXE=akagi ;;
  x86_64-pc-windows-msvc)   OS=windows; ARCH=x64;   EXE=akagi.exe ;;
  *)
    echo "unknown target triple: $TARGET" >&2
    exit 2
    ;;
esac

PKG="akagi-${VERSION}-${OS}-${ARCH}"
STAGE_ROOT="$ROOT/dist/staging"
STAGE="$STAGE_ROOT/$PKG"
ARCHIVE="$ROOT/dist/${PKG}.zip"

BIN_SRC="$ROOT/target/$TARGET/release/$EXE"
PY_SRC="$ROOT/runtime/python/$TARGET"
UV_SRC="$ROOT/runtime/uv/$TARGET"

if [[ ! -f "$BIN_SRC" ]]; then
  echo "binary not found at $BIN_SRC — run cargo build / tauri build first" >&2
  exit 1
fi
if [[ ! -d "$PY_SRC" ]] || [[ ! -d "$UV_SRC" ]]; then
  echo "runtime tree missing — run scripts/fetch-runtime.sh $TARGET first" >&2
  exit 1
fi

rm -rf "$STAGE"
mkdir -p "$STAGE/runtime/python" "$STAGE/runtime/uv"

cp "$BIN_SRC" "$STAGE/$EXE"
if [[ "$OS" != "windows" ]]; then
  chmod +x "$STAGE/$EXE"
fi

# -RP preserves symlinks (python-build-standalone uses internal symlinks
# like bin/python3.12 -> bin/python on linux/mac; without -P they get
# duplicated and the zip nearly doubles).
cp -RP "$PY_SRC" "$STAGE/runtime/python/$TARGET"
cp -RP "$UV_SRC" "$STAGE/runtime/uv/$TARGET"

cp "$ROOT/LICENSE.txt" "$STAGE/LICENSE.txt"
cp "$ROOT/NOTICE"      "$STAGE/NOTICE"

BUNDLE_TORCH=0
if [[ -n "${JANRI_BUNDLE_TORCH_LIB_DIR:-}" && -d "${JANRI_BUNDLE_TORCH_LIB_DIR}" ]]; then
  BUNDLE_TORCH=1
  if [[ "$OS" == "windows" ]]; then
    shopt -s nullglob
    dlls=("${JANRI_BUNDLE_TORCH_LIB_DIR}"/*.dll)
    shopt -u nullglob
    if [[ ${#dlls[@]} -gt 0 ]]; then
      cp "${dlls[@]}" "$STAGE/"
    fi
  elif [[ "$OS" == "linux" ]]; then
    mkdir -p "$STAGE/lib"
    shopt -s nullglob
    sos=("${JANRI_BUNDLE_TORCH_LIB_DIR}"/*.so*)
    shopt -u nullglob
    if [[ ${#sos[@]} -gt 0 ]]; then
      cp -RP "${sos[@]}" "$STAGE/lib/"
    fi
  fi
fi

cat > "$STAGE/README.txt" <<EOF
Akagi $VERSION — portable build ($OS-$ARCH)

Quick start
-----------
1. Move this folder anywhere you have write permission (e.g. ~/Apps/, Desktop, etc.).
2. Run the binary:
     Linux/macOS:  ./akagi
     Windows:      akagi.exe
3. On first launch, Akagi creates these directories alongside the binary:
     config.toml   logs/   history/   ca/   mjai_bot/

Platform notes
--------------
EOF

case "$OS" in
  windows)
    cat >> "$STAGE/README.txt" <<'EOF'
- WebView2 runtime is required. Windows 10 1803+ and Windows 11 ship it
  by default; older systems can install it from
  https://developer.microsoft.com/microsoft-edge/webview2/
- The binary is unsigned, so SmartScreen will warn on first launch.
  Click "More info" then "Run anyway".
EOF
    ;;
  macos)
    cat >> "$STAGE/README.txt" <<EOF
- The binary is unsigned. macOS Gatekeeper will block the first launch.
  Either run once with the quarantine bit removed:
    xattr -cr "\$(pwd)/$PKG"
  or right-click the binary and choose "Open" the first time.
- Apple Silicon only — no Intel build.
EOF
    ;;
  linux)
    cat >> "$STAGE/README.txt" <<'EOF'
- Built on ubuntu-22.04, requires glibc 2.35 or newer.
- Requires WebKit2GTK 4.1:
    Debian/Ubuntu:  apt install libwebkit2gtk-4.1-0
    Fedora:         dnf install webkit2gtk4.1
    Arch:           pacman -S webkit2gtk-4.1
EOF
    ;;
esac

cat >> "$STAGE/README.txt" <<EOF

Janri CUDA BF16 notes
---------------------
EOF

if [[ "$BUNDLE_TORCH" -eq 1 ]]; then
  cat >> "$STAGE/README.txt" <<'EOF'
- PyTorch LibTorch 2.9.1+cu130 runtime libraries are bundled in this archive.
  No separate LibTorch/CUDA Toolkit install is needed (only an up-to-date
  NVIDIA GPU driver for CUDA BF16 inference; Pure-CPU works without a GPU).
EOF
else
  if [[ "$OS" == "windows" ]]; then
    cat >> "$STAGE/README.txt" <<'EOF'
- This is the lightweight archive without bundled LibTorch DLLs.
- To run this CUDA-enabled build on Windows, download the official matching
  PyTorch LibTorch 2.9.1+cu130 Release zip once:
    https://download.pytorch.org/libtorch/cu130/libtorch-win-shared-with-deps-2.9.1%2Bcu130.zip
  Extract it and either copy all files from `libtorch\lib\*.dll` into this
  folder next to `akagi.exe`, OR add `libtorch\lib` to your Windows PATH.
  (If you already have Python `torch==2.9.1+cu130` on Windows, you can point
  PATH to its `Lib\site-packages\torch\lib` folder instead.)
EOF
  elif [[ "$OS" == "linux" ]]; then
    cat >> "$STAGE/README.txt" <<'EOF'
- This is the lightweight archive without bundled LibTorch .so libraries.
- Download the official matching PyTorch LibTorch 2.9.1+cu130 archive once:
    https://download.pytorch.org/libtorch/cu130/libtorch-shared-with-deps-2.9.1%2Bcu130.zip
  Copy `libtorch/lib/*.so*` into `./lib/` next to `./akagi` (or export
  LD_LIBRARY_PATH to your existing PyTorch 2.9.1+cu130 `torch/lib`).
EOF
  fi
fi

cat >> "$STAGE/README.txt" <<'EOF'

Full documentation: https://github.com/shinkuan/AkagiV3
EOF

# Pick a zip tool. windows-latest GHA runners ship 7z but not zip;
# linux/macos runners (and most user shells) ship the `zip` command.
mkdir -p "$ROOT/dist"
rm -f "$ARCHIVE"

if [[ "$OS" == "windows" ]]; then
  # Use fast compression when bundling multi-GB CUDA DLLs to keep CI runtime short.
  MX=5
  if [[ "$BUNDLE_TORCH" -eq 1 ]]; then
    MX=1
  fi
  (cd "$STAGE_ROOT" && 7z a -tzip "-mx=${MX}" "$ARCHIVE" "$PKG/" >/dev/null)
else
  ZLEVEL=-9
  if [[ "$BUNDLE_TORCH" -eq 1 ]]; then
    ZLEVEL=-1
  fi
  (cd "$STAGE_ROOT" && zip -r -y "${ZLEVEL}" "$ARCHIVE" "$PKG/" >/dev/null)
fi

echo "wrote $ARCHIVE"
