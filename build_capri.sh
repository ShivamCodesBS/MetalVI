#!/usr/bin/env bash
# Automated end-to-end builder for Capri.app (Apple Silicon macOS).
#
# Builds the native Metal host (xhost) with Rust, builds the SwiftUI launcher
# (CapriLauncher), bundles runtime assets and Metal shaders, scrubs machine-local
# paths, ad-hoc signs Capri.app, and verifies the code signature.
#
# Usage:
#   ./build_capri.sh [options]
#
# Options:
#   --profile <fast|release|debug>  Cargo profile for xhost (default: fast)
#   --skip-xhost                    Reuse an existing xhost binary instead of rebuilding
#   --clean                         Clean SwiftPM Launcher/.build before building
#   --out <path>                    Copy the built Capri.app to <path>
#   --install                       Install the built Capri.app into /Applications/Capri.app
#   --zip [path]                    Create a distributable .zip of Capri.app
#   -h, --help                      Show this help message
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
XHOST_MANIFEST="$ROOT_DIR/wt/native/host/Cargo.toml"
LAUNCHER_DIR="$ROOT_DIR/Launcher"
BUILD_APP_SH="$LAUNCHER_DIR/build_app.sh"
TARGET_TRIPLE="aarch64-apple-darwin"

PROFILE="fast"
SKIP_XHOST=0
CLEAN_SWIFT=0
INSTALL_APP=0
OUT_PATH=""
MAKE_ZIP=0
ZIP_PATH=""

usage() {
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --profile)
      shift
      PROFILE="${1:-}"
      case "$PROFILE" in
        fast|release|debug) ;;
        *)
          echo "ERROR: unsupported --profile '$PROFILE' (expected: fast, release, or debug)" >&2
          exit 1
          ;;
      esac
      ;;
    --skip-xhost)
      SKIP_XHOST=1
      ;;
    --clean)
      CLEAN_SWIFT=1
      ;;
    --out)
      shift
      OUT_PATH="${1:-}"
      if [ -z "$OUT_PATH" ]; then
        echo "ERROR: --out requires a destination path" >&2
        exit 1
      fi
      ;;
    --install)
      INSTALL_APP=1
      ;;
    --zip)
      MAKE_ZIP=1
      if [ "${2:-}" != "" ] && [[ "${2:-}" != -* ]]; then
        shift
        ZIP_PATH="$1"
      fi
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
  shift
done

# Prefer rustup's ARM64 toolchain over Homebrew rustc if available.
select_rust_toolchain() {
  if [ -d "$HOME/.rustup/toolchains" ]; then
    local tc=""
    if [ -d "$HOME/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin" ]; then
      tc="$HOME/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin"
    else
      tc="$(find "$HOME/.rustup/toolchains" -maxdepth 2 -type d -name "*-aarch64-apple-darwin" 2>/dev/null | sort -r | head -n 1)/bin"
    fi
    if [ -n "$tc" ] && [ -x "$tc/cargo" ] && [ -x "$tc/rustc" ]; then
      export PATH="$tc:$PATH"
      return
    fi
  fi
  if [ -d "$HOME/.cargo/bin" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
}

select_rust_toolchain

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "WARNING: Capri.app targets Apple Silicon macOS (arm64); current host is $(uname -s)/$(uname -m)." >&2
fi

if ! command -v swift >/dev/null 2>&1; then
  echo "ERROR: swift not found. Install Xcode or Xcode Command Line Tools (xcode-select --install)." >&2
  exit 1
fi

if [ "$SKIP_XHOST" -eq 0 ]; then
  if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
    echo "ERROR: cargo/rustc not found. Install Rust via https://rustup.rs and add target $TARGET_TRIPLE." >&2
    exit 1
  fi
  if [ ! -f "$XHOST_MANIFEST" ]; then
    echo "ERROR: Cargo manifest not found at $XHOST_MANIFEST" >&2
    exit 1
  fi

  if [ -z "${FEX_SPIKE_DIR:-}" ] && [ -d "$ROOT_DIR/.fexcore" ]; then
    export FEX_SPIKE_DIR="$ROOT_DIR/.fexcore"
  fi

  echo "==> [1/3] Building xhost ($TARGET_TRIPLE, profile=$PROFILE) with $(rustc --version)..."
  if [ "$PROFILE" = "debug" ]; then
    cargo build --manifest-path "$XHOST_MANIFEST" --target "$TARGET_TRIPLE" --bin xhost
  else
    cargo build --manifest-path "$XHOST_MANIFEST" --profile "$PROFILE" --target "$TARGET_TRIPLE" --bin xhost
  fi
else
  echo "==> [1/3] Skipping xhost build (--skip-xhost)..."
fi

XHOST_BIN="$ROOT_DIR/wt/native/host/target/$TARGET_TRIPLE/$PROFILE/xhost"
if [ -n "${XH_BIN:-}" ] && [ -f "$XH_BIN" ]; then
  XHOST_BIN="$XH_BIN"
elif [ ! -f "$XHOST_BIN" ]; then
  echo "ERROR: xhost binary not found at $XHOST_BIN (run without --skip-xhost to build it)." >&2
  exit 1
fi

if [ "$CLEAN_SWIFT" -eq 1 ]; then
  echo "==> Cleaning SwiftPM build cache ($LAUNCHER_DIR/.build)..."
  rm -rf "$LAUNCHER_DIR/.build"
fi

echo "==> [2/3] Packaging Capri.app via Launcher/build_app.sh..."
XH_BIN="$XHOST_BIN" bash "$BUILD_APP_SH"

APP_BUNDLE="$ROOT_DIR/Capri.app"
echo "==> [3/3] Verifying code signature (codesign --verify --deep --strict)..."
codesign --verify --deep --strict "$APP_BUNDLE"
echo "    Signature verified: $APP_BUNDLE"

if [ -n "$OUT_PATH" ]; then
  OUT_ABS="$(mkdir -p "$(dirname "$OUT_PATH")" && cd "$(dirname "$OUT_PATH")" && pwd)/$(basename "$OUT_PATH")"
  if [ "$OUT_ABS" != "$APP_BUNDLE" ]; then
    echo "==> Copying Capri.app -> $OUT_ABS..."
    rm -rf "$OUT_ABS"
    cp -R "$APP_BUNDLE" "$OUT_ABS"
    codesign --verify --deep --strict "$OUT_ABS"
  fi
fi

if [ "$INSTALL_APP" -eq 1 ]; then
  echo "==> Installing Capri.app -> /Applications/Capri.app..."
  rm -rf /Applications/Capri.app
  cp -R "$APP_BUNDLE" /Applications/Capri.app
  codesign --verify --deep --strict /Applications/Capri.app
fi

if [ "$MAKE_ZIP" -eq 1 ]; then
  if [ -z "$ZIP_PATH" ]; then
    ZIP_PATH="$ROOT_DIR/Capri.app.zip"
  fi
  echo "==> Archiving Capri.app -> $ZIP_PATH..."
  rm -f "$ZIP_PATH"
  ditto -c -k --sequesterRsrc --keepParent "$APP_BUNDLE" "$ZIP_PATH"
  echo "    Archive created ($(du -sh "$ZIP_PATH" | awk '{print $1}')): $ZIP_PATH"
fi

echo "==> All done! Launch with: open \"$APP_BUNDLE\""
