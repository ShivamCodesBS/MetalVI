#!/bin/bash
set -euo pipefail

# Deterministic graphics capture harness for Capri (xbox-gdk).
# Starts from a fresh copy of a known save snapshot, locks camera/viewpoint with
# deterministic scripted input (XH_KEYS) and paced clock, waits for streaming/LODs
# to settle, captures N consecutive full-res uncompressed frames + consecutive
# intermediate pass dumps (XH_GPU_DUMP_RUN / XH_GPU_DUMP_RAW) + optional Metal
# .gputrace and Metal API/Shader Validation, then runs analyze_temporal.py.

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
CAPRI_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
XBOX_ROOT="$(CDPATH= cd -- "$CAPRI_ROOT/.." && pwd)"
GAME_EXE="$XBOX_ROOT/america-game-files/game_scarlett_master.exe"
XHOST_BIN="${XH_BIN:-$CAPRI_ROOT/wt/native/host/target/aarch64-apple-darwin/fast/xhost}"
DEFAULT_SAVE="$HOME/Library/Application Support/Capri/Saves/user_state"

RUN_NAME="run_$(date +%Y%m%d_%H%M%S)"
SAVE_SRC="$DEFAULT_SAVE"
VIEWPOINT=1
START_FRAME=80
NUM_FRAMES=35
DUMP_WORLD_FRAMES="85,86,87"
DUMP_RAW="6_targets,3_targets,2_targets,TAA,Temporal,Water,Motion"
TELEPORT=""
TIME_OF_DAY="12:00"
WEATHER="0"
ENABLE_GPUTRACE=0
ENABLE_MTL_VAL=0
KEEP_ALIVE=0
TIMEOUT_S=360
OUT_BASE="$CAPRI_ROOT/analysis/temporal_runs"

usage() {
  cat <<EOF
Usage: $0 [options] [-- EXTRA_ENV=VAL ...]
  --name <name>           Run name (default: $RUN_NAME)
  --save <dir>            Save-state snapshot directory (default: $DEFAULT_SAVE)
  --viewpoint <1|2>       1 = locked save viewpoint; 2 = deterministic pan to second viewpoint
  --teleport <x,y,z[,h]>  Teleport coordinates once player spawns in world
  --time <HH:MM>          Freeze time-of-day (default: $TIME_OF_DAY)
  --weather <0..14>       Lock weather index (default: $WEATHER = ExtraSunny)
  --start-frame <n>       First 3D world frame to capture after settle (default: $START_FRAME)
  --frames <n>            Number of consecutive full-res world frames (default: $NUM_FRAMES)
  --dump-world <k1,k2..>  World frame indices for XH_GPU_DUMP (default: $DUMP_WORLD_FRAMES)
  --dump-raw <filter>     Comma-separated pass label substrings for raw dumps (default: $DUMP_RAW)
  --gputrace              Enable programmatic Metal .gputrace capture (METAL_CAPTURE_ENABLED=1)
  --metal-validation      Enable MTL_DEBUG_LAYER=1 and MTL_SHADER_VALIDATION=1
  --timeout <s>           Max wall-clock seconds before stopping xhost (default: $TIMEOUT_S)
EOF
}

EXTRA_ENV=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) RUN_NAME="$2"; shift 2 ;;
    --save) SAVE_SRC="$2"; shift 2 ;;
    --viewpoint) VIEWPOINT="$2"; shift 2 ;;
    --teleport) TELEPORT="$2"; shift 2 ;;
    --time) TIME_OF_DAY="$2"; shift 2 ;;
    --weather) WEATHER="$2"; shift 2 ;;
    --start-frame) START_FRAME="$2"; shift 2 ;;
    --frames) NUM_FRAMES="$2"; shift 2 ;;
    --dump-world) DUMP_WORLD_FRAMES="$2"; shift 2 ;;
    --dump-raw) DUMP_RAW="$2"; shift 2 ;;
    --gputrace) ENABLE_GPUTRACE=1; shift ;;
    --metal-validation) ENABLE_MTL_VAL=1; shift ;;
    --keep-alive) KEEP_ALIVE=1; shift ;;
    --timeout) TIMEOUT_S="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ENV=("$@"); break ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

if pgrep -x xhost >/dev/null 2>&1; then
  echo "ERROR: another xhost process is already running (GPU RAM limit: 1 GPU job at a time)." >&2
  echo "Stop the running Capri/xhost instance first, then re-run." >&2
  exit 1
fi

if [[ ! -x "$XHOST_BIN" ]]; then
  echo "ERROR: xhost binary not found or not executable: $XHOST_BIN" >&2
  exit 1
fi

if [[ ! -d "$SAVE_SRC" ]]; then
  echo "ERROR: save snapshot directory not found: $SAVE_SRC" >&2
  exit 1
fi

OUT_DIR="$OUT_BASE/$RUN_NAME"
STATE_DIR="$OUT_DIR/state"
mkdir -p "$OUT_DIR"
rm -rf "$STATE_DIR"
cp -cR "$SAVE_SRC" "$STATE_DIR" 2>/dev/null || cp -R "$SAVE_SRC" "$STATE_DIR"

END_FRAME=$((START_FRAME + NUM_FRAMES - 1))

# Deterministic scripted input: pass title menus, then either stay locked (VP1) or pan right (VP2)
if [[ "$VIEWPOINT" == "2" ]]; then
  KEYS="15:Enter,19:Enter,23:Enter,28:Enter,36:L:1200"
else
  KEYS="15:Enter,19:Enter,23:Enter,28:Enter"
fi

# Load the exact normal Capri settings from ~/Library/Application Support/Capri/config.json
CAPRI_CONFIG="${CAPRI_CONFIG:-$HOME/Library/Application Support/Capri/config.json}"
if [[ -f "$CAPRI_CONFIG" ]]; then
  eval "$(/opt/homebrew/bin/python3.11 - "$CAPRI_CONFIG" <<'PY'
import json, shlex, sys
with open(sys.argv[1]) as f:
    cfg = json.load(f)
for k, v in sorted(cfg.get("envValues", {}).items()):
    if v is not None:
        print(f"export {k}={shlex.quote(str(v))}")
PY
)"
fi

# Runtime paths & deterministic input overrides on top of normal Capri settings
export XH_STATE_DIR="$STATE_DIR"
export XH_KEYS="$KEYS"
export XH_SHADER_METAL_CACHE="${XH_SHADER_METAL_CACHE:-$HOME/Library/Application Support/Capri/ShaderCache}"
export XH_GPU_METALLIB_DIR="${XH_GPU_METALLIB_DIR:-$CAPRI_ROOT/analysis/shaders/native-metallib-81-direct}"
export XH_TITLE_HUD=1
export XH_MOUSE_LOOK=0
export NO_COLOR=1

# Deterministic world environment: freeze time-of-day, lock weather, optional teleport
export XH_TIME_OF_DAY="$TIME_OF_DAY"
export XH_LOCK_TIME=1
export XH_WEATHER="$WEATHER"
if [[ -n "$TELEPORT" ]]; then
  export XH_TELEPORT="$TELEPORT"
fi

# Capture switches (world-frame relative so loading/menus are NEVER captured)
export XH_GPU_SCREENSHOT="$OUT_DIR"
export XH_GPU_SCREENSHOT_FROM_S=35
export XH_GPU_SCREENSHOT_WORLD_FRAMES="${START_FRAME}-${END_FRAME}"
export XH_GPU_SCREENSHOT_FULL=1
export XH_GPU_DUMP="$DUMP_WORLD_FRAMES"
export XH_GPU_DUMP_RAW="$DUMP_RAW"
export XH_GPU_DUMP_WIDTH=960

if [[ "$ENABLE_GPUTRACE" == "1" ]]; then
  export METAL_CAPTURE_ENABLED=1
  export XH_GPU_MTL_CAPTURE="$OUT_DIR/capture.gputrace"
  export XH_GPU_MTL_CAPTURE_WORLD_FRAME="$((START_FRAME + 2))-$((START_FRAME + 4))"
fi

if [[ "$ENABLE_MTL_VAL" == "1" ]]; then
  export MTL_DEBUG_LAYER=1
  export MTL_SHADER_VALIDATION=1
fi

for kv in "${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"}"; do
  export "$kv"
done

echo "=== Starting Capri deterministic capture: $RUN_NAME ==="
echo "  Out dir:      $OUT_DIR"
echo "  Viewpoint:    $VIEWPOINT (XH_KEYS=$XH_KEYS, TP=${TELEPORT:-save}, time=$TIME_OF_DAY locked, weather=$WEATHER)"
echo "  World frames: $START_FRAME..$END_FRAME ($NUM_FRAMES full-res BMPs)"
echo "  Pass dump:    world frames $DUMP_WORLD_FRAMES"
echo "  GPU trace:    $ENABLE_GPUTRACE | Metal validation: $ENABLE_MTL_VAL"

"$XHOST_BIN" "$GAME_EXE" >"$OUT_DIR/run.log" 2>&1 &
XPID=$!

cleanup() {
  if kill -0 "$XPID" 2>/dev/null; then
    kill -TERM "$XPID" 2>/dev/null || true
    sleep 2
    kill -KILL "$XPID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

START_TS=$(date +%s)
while kill -0 "$XPID" 2>/dev/null; do
  # Verify we actually entered the 3D world AND captured all NUM_FRAMES consecutive world BMPs
  # (and .gputrace finished if enabled) BEFORE stopping xhost.
  WORLD_N=$(grep -oE 'world\[n=[0-9]+' "$OUT_DIR/run.log" 2>/dev/null | tail -n 1 | cut -d= -f2 || echo 0)
  BMP_COUNT=$(find "$OUT_DIR" -maxdepth 1 -name 'present-*.bmp' 2>/dev/null | wc -l | tr -d ' ')
  TRACE_DONE=1
  if [[ "$ENABLE_GPUTRACE" == "1" ]]; then
    grep -q "XH_GPU_MTL_CAPTURE: stopped and wrote .gputrace" "$OUT_DIR/run.log" 2>/dev/null || TRACE_DONE=0
  fi
  if [[ "${WORLD_N:-0}" -gt "$((END_FRAME + 2))" && "$BMP_COUNT" -ge "$NUM_FRAMES" && "$TRACE_DONE" == "1" ]]; then
    echo "Verified world_n=$WORLD_N (> $END_FRAME), $BMP_COUNT BMPs, trace_done=$TRACE_DONE; stopping xhost cleanly..."
    sleep 1
    break
  fi
  NOW_TS=$(date +%s)
  if (( NOW_TS - START_TS >= TIMEOUT_S )); then
    echo "Timeout (${TIMEOUT_S}s) reached (world_n=${WORLD_N:-0}, bmps=$BMP_COUNT, trace_done=$TRACE_DONE)." >&2
    break
  fi
  sleep 2
done

if [[ "$KEEP_ALIVE" == "1" ]]; then
  echo "Keeping xhost running in background (PID $XPID) as requested (--keep-alive)."
  trap - EXIT
else
  cleanup
  trap - EXIT
fi

echo "=== Running analyze_temporal.py on $OUT_DIR ==="
"$SCRIPT_DIR/analyze_temporal.py" "$OUT_DIR"
