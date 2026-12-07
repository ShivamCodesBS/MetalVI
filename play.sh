#!/bin/sh
# Run the game with the native ARM64 Metal build of xhost (wt/native, branch native/metal),
# configured with the M4 Air 16GB preset:
#   ./play.sh              full console-look lit view (854x480 -> 1080p MetalFX + Metal RT + QoS split + async overlap)
#   ./play.sh lit          same as default (full lit view)
#   ./play.sh wire         fast wireframe-only mode (skips shading/RT/post compute & pixel shaders)
#   ./play.sh solid        solid untextured view of the world (plain grey surfaces; starts with the world)
#   ./play.sh null         no renderer (audio and game logic only)
# Extra XH_* variables can be set in front, e.g.  XH_GPU_FRAMEGEN=metalfx ./play.sh
# Keys: Enter or Space = A, arrow keys = d-pad, WASD = left stick, IJKL = right stick, Q/E = bumpers, Z/C or Ctrl/Shift = triggers,
# R = X, F = Y, P = Menu. A paired controller (Xbox, PlayStation) is used if there is one. The window must stay in front for keyboard input.
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
STATE="$ROOT/analysis/host/user_state"
# First run: start from the save that is already past Legal Notices / Terms / setup.
[ -d "$STATE" ] || cp -R "$ROOT/analysis/host/draw_run/state_backup/state_after_y2" "$STATE"
export XH_STATE_DIR="$STATE"
: "${XH_BIN:=$ROOT/wt/native/host/target/aarch64-apple-darwin/fast/xhost}"

# Display & Console Profile (M4 Air 16GB: 854x480 internal render -> 1920x1080 MetalFX Temporal, Series S memory tier)
: "${VICTORY_DISPLAY_MODE:=1920x1080}"; export VICTORY_DISPLAY_MODE
: "${XH_CONSOLE_MODE:=0x60}"; export XH_CONSOLE_MODE
: "${XH_TITLE_RENDER_SCALE:=0.4448}"; export XH_TITLE_RENDER_SCALE

# Shader Compiler & Cache (reboot-persistent Metal compiler version key + automatic hard-link carry-over)
: "${XH_SHADER_BACKEND:=air}"; export XH_SHADER_BACKEND
: "${XH_SHADER_METAL_CACHE:=$ROOT/analysis/shaders/shader-metal-cache}"; export XH_SHADER_METAL_CACHE
: "${XH_SHADER_CLAMP_LOADS=all,-CS_RaytracingResolve,-CS_DummyResolve}"; export XH_SHADER_CLAMP_LOADS
: "${XH_SHADER_SQUARE_PLAIN:=1}"; export XH_SHADER_SQUARE_PLAIN

# Unified Memory & Pacing (16 GB budget: zero-copy 2 MiB slab arena, free-list + file-backed reclaim, short R/W VM lock, 7.5 GB pin cap)
: "${XH_MEM_ARENA:=1}"; export XH_MEM_ARENA
: "${XH_MEM_SPILL:=1}"; export XH_MEM_SPILL
: "${XH_MEM_DROP_ZERO_TARGETS:=0}"; export XH_MEM_DROP_ZERO_TARGETS
: "${XH_MEM_DROP_FREE_PAGES:=1}"; export XH_MEM_DROP_FREE_PAGES
: "${XH_MEM_FILE_BACKED:=1}"; export XH_MEM_FILE_BACKED
: "${XH_MEM_VM_SHORT_LOCK:=1}"; export XH_MEM_VM_SHORT_LOCK
: "${XH_MEM_PIN:=1}"; export XH_MEM_PIN
: "${XH_MEM_PIN_MAX_MB:=7500}"; export XH_MEM_PIN_MAX_MB
# (2026-12-05, the user's word after playing it: "make that rate the default, it runs almost realtime and audio doesn't
# glitch as often". A frame may advance the title's clock by up to 100 ms, not 33: at 8-14 fps the world then runs at
# 0.94-1.06x real time instead of 0.5-0.75x (runs ps_1/ps_2), for about 2 fps. As before: XH_CLOCK_PACE_MS=33 ./play.sh)
: "${XH_CLOCK_PACE_MS:=100}"; export XH_CLOCK_PACE_MS

# Apple Silicon P/E-Core QoS Split (pins GPU replay thread to P-cores, moves 60 guest threads & helpers to E-cores)
: "${XH_QOS_SPLIT:=1}"; export XH_QOS_SPLIT

# Async GPU Overlap, Fast Zero-Copy Texture Looks & Batching (M4 Air 16GB)
# (2026-12-05, the user's word after watching city walks fl_g and fl_h: every present waits for the GPU again. With 0
# the GPU runs up to two frames behind while the title rewrites the memory those frames read in place: textures go
# black and objects come and go. No frame time lost in the city. To play as before: XH_GPU_PRESENT_DRAIN=0 ./play.sh)
: "${XH_GPU_PRESENT_DRAIN:=1}"; export XH_GPU_PRESENT_DRAIN
: "${XH_GPU_ASYNC:=24}"; export XH_GPU_ASYNC
: "${XH_GPU_RETIRE_SEQ:=1}"; export XH_GPU_RETIRE_SEQ
: "${XH_GPU_FINGERPRINT_FAST:=1}"; export XH_GPU_FINGERPRINT_FAST
: "${XH_GPU_FINGERPRINT_LOCKED:=1}"; export XH_GPU_FINGERPRINT_LOCKED
: "${XH_GPU_KEPT_SLICE:=1}"; export XH_GPU_KEPT_SLICE
: "${XH_GPU_CONSERVATIVE_MSAA:=all}"; export XH_GPU_CONSERVATIVE_MSAA
: "${XH_GPU_COPY_IN_COMPUTE:=1}"; export XH_GPU_COPY_IN_COMPUTE
: "${XH_GPU_PIPELINE_ARCHIVE:=0}"; export XH_GPU_PIPELINE_ARCHIVE
: "${XH_GPU_WORKERS:=4}"; export XH_GPU_WORKERS
: "${XH_GPU_ROOT_MAP:=1}"; export XH_GPU_ROOT_MAP

# Textures & Stage 3 Direct Bind + 81 Hand-Written Metal Kernels
: "${XH_GPU_HEAP_TEXTURE_MB:=2400}"; export XH_GPU_HEAP_TEXTURE_MB
: "${XH_GPU_HEAP_MAKE_TEXTURES:=1}"; export XH_GPU_HEAP_MAKE_TEXTURES
: "${XH_GPU_HEAP_SCAN_CONSTANTS:=0}"; export XH_GPU_HEAP_SCAN_CONSTANTS
: "${XH_GPU_HEAP_PIECES_LAZY:=1}"; export XH_GPU_HEAP_PIECES_LAZY
: "${XH_GPU_HEAP_TABLES_OWN:=1}"; export XH_GPU_HEAP_TABLES_OWN
: "${XH_GPU_HEAP_REGIONS:=1}"; export XH_GPU_HEAP_REGIONS
: "${XH_GPU_TEXTURE_MAX:=256}"; export XH_GPU_TEXTURE_MAX
: "${XH_GPU_TEXTURE_BY_USE:=1}"; export XH_GPU_TEXTURE_BY_USE
: "${XH_GPU_LABELS:=0}"; export XH_GPU_LABELS
: "${XH_GPU_ENCODER_STATUS:=0}"; export XH_GPU_ENCODER_STATUS
: "${XH_TITLE_HUD:=1}"; export XH_TITLE_HUD
: "${XH_TITLE_GI=p3,p4}"; export XH_TITLE_GI
: "${XH_GPU_SKIP_SHADERS:=17af85f170e66f30,477b52e73ddeb6f2,8b437ab61d8008fe}"; export XH_GPU_SKIP_SHADERS
# (2026-12-05, water: stage3 draws no water surface (open fault, CHAT.md entry 270); "all" has it, and with the
# texture copy-back the player swims: the user saw both. XH_GPU_DIRECT_BIND=stage3 is the setting before.)
: "${XH_GPU_DIRECT_BIND:=all}"; export XH_GPU_DIRECT_BIND
: "${XH_GPU_TEXTURE_BACK:=1}"; export XH_GPU_TEXTURE_BACK
# (2026-12-06: one of the water maps lies in the console's XOR tiling mode and was never copied back; with the
# switch it is. The user was on the water with it: "seems to work fine". CHAT.md entry 277. 0 is the state before.)
: "${XH_GPU_TEXTURE_BACK_XOR:=1}"; export XH_GPU_TEXTURE_BACK_XOR

case "$XH_GPU_DIRECT_BIND" in
  ""|0|off|false|no) : "${XH_GPU_METALLIB_DIR=$ROOT/analysis/shaders/native-metallib-81}" ;;
  *)                 : "${XH_GPU_METALLIB_DIR=$ROOT/analysis/shaders/native-metallib-81-direct}" ;;
esac
export XH_GPU_METALLIB_DIR

case "$1" in
  wire)
    : "${XH_GPU_WIREFRAME:=1}"; export XH_GPU_WIREFRAME
    : "${XH_GPU_RT:=off}"; export XH_GPU_RT
    : "${XH_GPU_UPSCALER:=off}"; export XH_GPU_UPSCALER
    : "${XH_GPU_FRAMEGEN:=off}"; export XH_GPU_FRAMEGEN
    ;;
  solid|clay)
    export XH_GPU_VIEW=solid
    ;;
  null)
    export XH_GPU=null
    ;;
  ""|lit)
    : "${XH_GPU_WIREFRAME:=0}"; export XH_GPU_WIREFRAME
    : "${XH_GPU_RT:=metal}"; export XH_GPU_RT
    : "${XH_GPU_EMPTY_BVH:=1}"; export XH_GPU_EMPTY_BVH
    : "${XH_GPU_AMBIENT_SKIPPED:=0}"; export XH_GPU_AMBIENT_SKIPPED
    : "${XH_GPU_UPSCALER:=metalfx}"; export XH_GPU_UPSCALER
    # Optional Apple MetalFX 2x Frame Generation (off by default; toggle in MetalVI or pass XH_GPU_FRAMEGEN=metalfx ./play.sh):
    : "${XH_GPU_FRAMEGEN:=off}"; export XH_GPU_FRAMEGEN
    : "${XH_GPU_LIT:=1}"; export XH_GPU_LIT
    : "${XH_GPU_LIT_SHOW:=title}"; export XH_GPU_LIT_SHOW
    : "${XH_GPU_LIT_OVER:=24}"; export XH_GPU_LIT_OVER
    : "${XH_GPU_LIT_DESTIPPLE:=2}"; export XH_GPU_LIT_DESTIPPLE
    : "${XH_GPU_DRAW_WAIT_MS:=200}"; export XH_GPU_DRAW_WAIT_MS
    # First draws of materials (native/camera, CHAT.md 242 to 244): the pipelines drawn with are remembered in a file
    # and made while loading at the next start; a material of an every-frame program seen for the first time in the
    # world is made off the frame's thread (it may appear a few frames late). To play as before:
    #   XH_GPU_DRAWN_LIST= XH_GPU_FIRST_DRAW_ASYNC=0 XH_GPU_DRAW_WAIT_FRAME_MS= XH_GPU_URGENT_BOOST=0 ./play.sh
    : "${XH_GPU_DRAWN_LIST=$ROOT/analysis/shaders/drawn-pipelines/play.list}"; export XH_GPU_DRAWN_LIST
    : "${XH_GPU_FIRST_DRAW_ASYNC:=1}"; export XH_GPU_FIRST_DRAW_ASYNC
    : "${XH_GPU_DRAW_WAIT_FRAME_MS=50}"; export XH_GPU_DRAW_WAIT_FRAME_MS
    : "${XH_GPU_URGENT_BOOST:=1}"; export XH_GPU_URGENT_BOOST
    # The loading artwork's black one-frame flickers (native/loadart, CHAT.md 259 to 263): a bind that finds no
    # page-table entry for its constants' page has the arena publish it, and a new arena slab is dropped only if an
    # invalidation overlaps it. To play as before: XH_GPU_PAGE_SERVE_AT_BIND=0 XH_MEM_ARENA_RACE_BY_RANGE=0 ./play.sh
    : "${XH_GPU_PAGE_SERVE_AT_BIND:=1}"; export XH_GPU_PAGE_SERVE_AT_BIND
    : "${XH_MEM_ARENA_RACE_BY_RANGE:=1}"; export XH_MEM_ARENA_RACE_BY_RANGE
    ;;
  *)
    echo "Usage: $0 [lit|wire|solid|null]" >&2
    exit 2
    ;;
esac

exec "$XH_BIN" "$ROOT/game_scarlett_master.exe" > "$ROOT/analysis/host/user_run.log" 2>&1
