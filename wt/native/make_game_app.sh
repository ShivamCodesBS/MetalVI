#!/bin/sh
# Wraps a built xhost in a minimal application bundle of the games category, so that a run
# started from it, in the foreground and full screen, is one macOS turns Game Mode on for
# (the game policy daemon then keeps its threads on the performance cores and lowers
# background work). A bare xhost, or the one a launcher starts as a child from its
# Resources folder, has no bundle of its own and is never treated as a game.
#
#   ./make_game_app.sh [xhost binary] [bundle to make]
#   XH_BIN="$PWD/CapriGame.app/Contents/MacOS/xhost" <the play script>
#
# Game Mode needs the window in front and full screen: a scripted run whose window does not
# take the keyboard (XH_WINDOW_NO_FOCUS=1) never gets it. To see whether it is on while the
# game runs: `xcrun gamepolicyctl game-mode status` (with Xcode installed).
# Nothing here names a user, a machine or a volume: every path comes from the arguments or
# from where this script lies.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${1:-$HERE/host/target/aarch64-apple-darwin/fast/xhost}
APP=${2:-$HERE/CapriGame.app}
[ -x "$BIN" ] || { echo "no xhost binary at the given path (build it first)" >&2; exit 1; }
case "$APP" in *.app) ;; *) echo "the bundle's name must end in .app" >&2; exit 1 ;; esac

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS"
cp "$BIN" "$APP/Contents/MacOS/xhost"
chmod +x "$APP/Contents/MacOS/xhost"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>xhost</string>
    <key>CFBundleIdentifier</key>
    <string>com.local.capri.game</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>CapriGame</string>
    <key>CFBundleDisplayName</key>
    <string>CapriGame</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.games</string>
    <key>LSSupportsGameMode</key>
    <true/>
    <key>GCSupportsGameMode</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
</dict>
</plist>
PLIST
plutil -lint "$APP/Contents/Info.plist" > /dev/null
codesign --force --sign - "$APP/Contents/MacOS/xhost" 2> /dev/null
codesign --force --sign - "$APP" 2> /dev/null
codesign --verify --strict "$APP"
echo "made $(basename "$APP") (games category, Game Mode supported) from $(basename "$BIN")"
