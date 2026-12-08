#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_NAME="MetalVI (Capri)"
APP_BUNDLE="$ROOT_DIR/$APP_NAME.app"
EXECUTABLE_NAME="MetalVI"
SWIFT_PRODUCT_NAME="GTALauncher"

# What this bundle must not carry: anything that names the machine it was built on or its
# user. The executables hold absolute build paths (the home folder in every dependency's
# panic location, the workspace's volume in debug records and in a few fallback paths), so
# each one shipped goes through scrub_binary before it is signed, and audit_bundle refuses
# a bundle in which any such path is left, in any file.
# CAPRI_AUDIT_EXTRA="text,text": more strings the audit refuses (a name, a mail address).
PRIVATE_PY='
import os, re, socket, subprocess, sys
home, root = os.path.expanduser("~").rstrip("/"), sys.argv[2]
pairs = []
user = os.path.basename(home)
if home.startswith("/Users/") and user:
    pairs.append((home.encode(), ("/Users/" + "x" * len(user)).encode(), False))
m = re.match(r"/Volumes/([^/]+)", root)
if m:
    pairs.append((m.group(0).encode(), ("/Volumes/" + "x" * len(m.group(1))).encode(), False))

# Also scrub & audit hostnames, corporate/local domains, and configured git/GitHub handles
def cmd_out(args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""

host_candidates = set()
for h in [socket.gethostname(), cmd_out(["scutil", "--get", "HostName"]), cmd_out(["scutil", "--get", "LocalHostName"]), cmd_out(["scutil", "--get", "ComputerName"])]:
    if not h:
        continue
    host_candidates.add(h)
    parts = [p for p in h.split(".") if p]
    if parts:
        host_candidates.add(parts[0])
    if len(parts) >= 2:
        dom = ".".join(parts[1:])
        if dom.lower() != "local":
            host_candidates.add(dom)
        for p in parts[1:]:
            if p.lower() != "local":
                host_candidates.add(p)

for gkey in ["user.name", "user.email", "github.user"]:
    v = cmd_out(["git", "config", "--get", gkey])
    if v and v.lower() not in ("capri", "capri@local", "dev", "dev@local"):
        host_candidates.add(v)

# Extract any GitHub owner handle from local git remotes (without hardcoding it in this script)
for repo_dir in [root, os.path.join(root, "wt", "native"), os.path.join(root, "xenora")]:
    remotes = cmd_out(["git", "-C", repo_dir, "config", "--get-regexp", r"^remote\..*\.url$"])
    for gh_owner in re.findall(r"github\.com[:/]([A-Za-z0-9_.-]+)", remotes, re.I):
        if gh_owner.lower() not in ("apple", "rust-lang", "microsoft"):
            host_candidates.add(gh_owner)
            base_handle = re.sub(r"\d+$", "", gh_owner)
            if len(base_handle) >= 5:
                host_candidates.add(base_handle)

# Only scrub standalone tokens >= 4 chars (short OS usernames like "ant" are scrubbed via /Users/<user> and <user>@<host>)
if user:
    for h in list(host_candidates):
        if "." in h or len(h) >= 4:
            host_candidates.add(f"{user}@{h}")

for tok in sorted(host_candidates, key=len, reverse=True):
    if len(tok) >= 4 and tok.lower() not in ("local", "capri", "localhost"):
        b = tok.encode()
        pairs.append((b, b"x" * len(b), True))

patterns = []
for a, b, ci in pairs:
    flags = re.IGNORECASE if ci else 0
    patterns.append((re.compile(rb"(?<![A-Za-z0-9._-])" + re.escape(a) + rb"(?![A-Za-z0-9._-])" if ci else re.escape(a) + rb"(?![A-Za-z0-9._-])", flags), b))
'
scrub_binary() {
  strip -S "$1"
  /usr/bin/python3 -c "$PRIVATE_PY"'
path = sys.argv[1]
data = open(path, "rb").read()
total = 0
for pattern, same_length in patterns:
    data, n = pattern.subn(same_length, data)
    total += n
open(path, "wb").write(data)
print("    scrubbed %d build paths in %s" % (total, os.path.basename(path)))
' "$1" "$ROOT_DIR"
}
audit_bundle() {
  /usr/bin/python3 -c "$PRIVATE_PY"'
extra = [t.strip().encode() for t in os.environ.get("CAPRI_AUDIT_EXTRA", "").split(",") if t.strip()]
bad = 0
for folder, _, names in os.walk(sys.argv[1]):
    for name in names:
        path = os.path.join(folder, name)
        data = open(path, "rb").read()
        # (The same text as 16-bit characters, at either alignment.)
        wide = b"".join(d.decode("utf-16-le", "ignore").encode("utf-8", "ignore") + b" " for d in (data, data[1:])) if b"/\0" in data else b""
        hits = sum(len(p.findall(data)) + len(p.findall(wide)) for p, _ in patterns)
        hits += sum(data.lower().count(t.lower()) for t in extra)
        if hits:
            bad += 1
            print("    PRIVATE: %d places in %s" % (hits, os.path.relpath(path, sys.argv[1])))
sys.exit(1 if bad else 0)
' "$1" "$ROOT_DIR"
}

echo "==> Building $APP_NAME (ARM64 Release)..."
cd "$SCRIPT_DIR"
swift build -c release --arch arm64

BIN_PATH="$(swift build -c release --arch arm64 --show-bin-path)/$SWIFT_PRODUCT_NAME"
if [ ! -f "$BIN_PATH" ]; then
  echo "ERROR: Built binary not found at $BIN_PATH" >&2
  exit 1
fi

echo "==> Packaging $APP_BUNDLE..."
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS"
mkdir -p "$APP_BUNDLE/Contents/Resources"

cp "$BIN_PATH" "$APP_BUNDLE/Contents/MacOS/$EXECUTABLE_NAME"
chmod +x "$APP_BUNDLE/Contents/MacOS/$EXECUTABLE_NAME"
scrub_binary "$APP_BUNDLE/Contents/MacOS/$EXECUTABLE_NAME"

# Bundle self-contained runtime (xhost + libmetalirconverter.dylib + 81 native metallibs (direct + mirror ABI) + seed save)
# so this .app runs on any Apple Silicon Mac with ZERO Rust, Xcode, or CLI tools installed!
RUNTIME_DIR="$APP_BUNDLE/Contents/Resources/Runtime"
mkdir -p "$RUNTIME_DIR"

# Always embed the main native/metal xhost build
XHOST_WT_DIR="$ROOT_DIR/wt/native"
XHOST_SRC="${XH_BIN:-$XHOST_WT_DIR/host/target/aarch64-apple-darwin/fast/xhost}"

if [ ! -f "$XHOST_SRC" ]; then
  echo "ERROR: native/metal xhost binary not found at $XHOST_SRC" >&2
  exit 1
fi

echo "==> Embedding native/metal ARM64 xhost binary ($XHOST_SRC)..."
cp "$XHOST_SRC" "$RUNTIME_DIR/xhost"
chmod +x "$RUNTIME_DIR/xhost"
scrub_binary "$RUNTIME_DIR/xhost"
codesign --force --sign - "$RUNTIME_DIR/xhost"

CONVERTER_SRC="${XH_METALIRCONVERTER:-/usr/local/lib/libmetalirconverter.dylib}"
if [ -f "$CONVERTER_SRC" ]; then
  echo "==> Embedding Apple Metal Shader Converter (libmetalirconverter.dylib)..."
  cp -p "$CONVERTER_SRC" "$RUNTIME_DIR/libmetalirconverter.dylib"
fi

# Embed BOTH 81-kernel sets so XH_GPU_DIRECT_BIND=stage3 loads native-metallib-81-direct
# and XH_GPU_DIRECT_BIND=0 falls back cleanly to native-metallib-81
METALLIB_DIRECT_SRC="$ROOT_DIR/analysis/shaders/native-metallib-81-direct"
if [ -d "$METALLIB_DIRECT_SRC" ]; then
  DIRECT_COUNT="$(ls -1 "$METALLIB_DIRECT_SRC"/*.metallib 2>/dev/null | wc -l | tr -d ' ')"
  echo "==> Embedding $DIRECT_COUNT direct-bind Metal kernels (native-metallib-81-direct)..."
  cp -R "$METALLIB_DIRECT_SRC" "$RUNTIME_DIR/native-metallib-81-direct"
fi

METALLIB_MIRROR_SRC="$ROOT_DIR/analysis/shaders/native-metallib-81"
if [ -d "$METALLIB_MIRROR_SRC" ]; then
  MIRROR_COUNT="$(ls -1 "$METALLIB_MIRROR_SRC"/*.metallib 2>/dev/null | wc -l | tr -d ' ')"
  echo "==> Embedding $MIRROR_COUNT mirror-ABI fallback Metal kernels (native-metallib-81)..."
  cp -R "$METALLIB_MIRROR_SRC" "$RUNTIME_DIR/native-metallib-81"
fi

SEED_STATE_SRC="$ROOT_DIR/analysis/host/draw_run/state_backup/state_after_y2"
if [ -d "$SEED_STATE_SRC" ]; then
  echo "==> Embedding initial seed save state (state_after_y2)..."
  cp -R "$SEED_STATE_SRC" "$RUNTIME_DIR/state_after_y2"
fi

GIT_REV="$(git -C "$XHOST_WT_DIR" rev-parse --short HEAD 2>/dev/null || echo 'local')"
# (A runtime built from a tree with changes not committed yet says so.)
git -C "$XHOST_WT_DIR" diff --quiet HEAD -- host 2>/dev/null || GIT_REV="${GIT_REV}+uncommitted"
GIT_BRANCH="$(git -C "$XHOST_WT_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'native/metal')"
echo "${GIT_BRANCH}@${GIT_REV} ($(date '+%Y-%m-%d'))" > "$RUNTIME_DIR/build_info.txt"

# Generate AppIcon.icns from Capri Sunset Arch logo (and embed CapriLogo.png for in-app sidebar/onboarding)
LOGO_SRC="$SCRIPT_DIR/Assets/MetalVILogo.png"
[ -f "$LOGO_SRC" ] || LOGO_SRC="$ROOT_DIR/xbs_logo_480.png"
ICON_PLIST_ENTRY=""
if [ -f "$LOGO_SRC" ]; then
  echo "==> Embedding CapriLogo.png and generating AppIcon.icns..."
  cp "$LOGO_SRC" "$APP_BUNDLE/Contents/Resources/CapriLogo.png"
  TMP_ICONSET="$(mktemp -d)/AppIcon.iconset"
  mkdir -p "$TMP_ICONSET"

  # Render a sleek macOS squircle-masked icon using Swift/AppKit so it looks native in Dock & Finder
  swift - "$LOGO_SRC" "$TMP_ICONSET" <<'SWIFT_EOF'
import AppKit

let args = CommandLine.arguments
let srcPath = args[1]
let outDir = args[2]
guard let srcImg = NSImage(contentsOfFile: srcPath) else { exit(1) }

func renderIcon(px: Int, outName: String) {
    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: px,
        pixelsHigh: px,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    ) else { return }

    NSGraphicsContext.saveGraphicsState()
    if let ctx = NSGraphicsContext(bitmapImageRep: rep) {
        NSGraphicsContext.current = ctx
        ctx.imageInterpolation = .high
        let full = NSRect(x: 0, y: 0, width: px, height: px)
        let inset = CGFloat(px) * 0.08
        let rect = full.insetBy(dx: inset, dy: inset)
        let radius = rect.width * 0.225

        let clipPath = NSBezierPath(roundedRect: rect, xRadius: radius, yRadius: radius)
        clipPath.addClip()
        srcImg.draw(in: rect, from: .zero, operation: .sourceOver, fraction: 1.0)

        // Subtle liquid-glass rim highlight
        let rim = NSBezierPath(roundedRect: rect.insetBy(dx: 0.5, dy: 0.5), xRadius: radius, yRadius: radius)
        rim.lineWidth = max(1.0, CGFloat(px) * 0.014)
        NSColor.white.withAlphaComponent(0.35).setStroke()
        rim.stroke()
    }
    NSGraphicsContext.restoreGraphicsState()

    if let png = rep.representation(using: .png, properties: [:]) {
        let outURL = URL(fileURLWithPath: outDir).appendingPathComponent(outName)
        try? png.write(to: outURL)
    }
}

let specs: [(Int, String)] = [
    (16, "icon_16x16.png"),
    (32, "icon_16x16@2x.png"),
    (32, "icon_32x32.png"),
    (64, "icon_32x32@2x.png"),
    (128, "icon_128x128.png"),
    (256, "icon_128x128@2x.png"),
    (256, "icon_256x256.png"),
    (512, "icon_256x256@2x.png"),
    (512, "icon_512x512.png"),
    (1024, "icon_512x512@2x.png")
]
for (px, name) in specs {
    renderIcon(px: px, outName: name)
}
SWIFT_EOF

  if iconutil -c icns "$TMP_ICONSET" -o "$APP_BUNDLE/Contents/Resources/AppIcon.icns"; then
    ICON_PLIST_ENTRY="    <key>CFBundleIconFile</key>
    <string>AppIcon</string>"
  fi
  rm -rf "$(dirname "$TMP_ICONSET")"
fi

cat > "$APP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>$EXECUTABLE_NAME</string>
    <key>CFBundleIdentifier</key>
    <string>com.shivamcodesbs.metalvi</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>$APP_NAME</string>
    <key>CFBundleDisplayName</key>
    <string>$APP_NAME</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
$ICON_PLIST_ENTRY
</dict>
</plist>
EOF

echo "==> Ad-hoc signing app bundle (preserving Apple signature on libmetalirconverter.dylib)..."
codesign --force --sign - "$APP_BUNDLE/Contents/MacOS/$EXECUTABLE_NAME"
codesign --force --sign - "$APP_BUNDLE"

echo "==> Auditing the bundle for paths and names of this machine..."
if ! audit_bundle "$APP_BUNDLE"; then
  echo "ERROR: the bundle carries private paths or names (above); not to be shared." >&2
  exit 1
fi
echo "    none found"

BUNDLE_SIZE="$(du -sh "$APP_BUNDLE" | awk '{print $1}')"
echo "==> Done! Standalone app bundle created ($BUNDLE_SIZE):"
echo "    $APP_BUNDLE"
