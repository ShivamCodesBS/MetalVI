#!/bin/sh
# Presets on top of play.sh (presets session, 2026-12-05; runs pr_1..pr_8, analysis/host/agents/presets/PREDICTIONS.md,
# CHAT.md entry 265). play.sh itself is not changed: this script only sets values in front of it.
#   ./play_presets.sh flow       1280x720 inside -> 1080p MetalFX, no frame generation   (run pr_6 at pace 33: 11.9 fps standing, 8.0 walking)
#   ./play_presets.sh fast       854x480 inside -> 1080p MetalFX + frame generation            (rendered 14.4 standing / 9.1 walking in pr_5; with frame generation NOT run)
#   ./play_presets.sh quality    1344x756 inside -> 1080p MetalFX, the title's full indirect light, no frame generation   (run pr_10: 10.8 fps standing, 8.5 walking. 1440x810 traps 9 s after start, run pr_9, the title's size check in fn +0x2473e20; 1920x1080 ends in its out-of-memory handler, run pr_8)
# All three: ray tracing on, every present waits for the GPU (stable textures), pin cap 8000 MB (the user's choice; 7500 and 9000 were run, 8000 was not).
# The world's speed: play.sh's XH_CLOCK_PACE_MS=33 runs the world at 0.5-0.75x real time at these frame rates (slow motion,
# sound at full speed). Here it is 100 (the user, 2026-12-05: "can you raise the pace, i want to see it"): a frame under
# 100 ms gets all its real time (runs ps_1/ps_2 at 854x480: 0.65x -> 1.06x standing, 0.54x -> 0.94x walking, for about
# 2 fps). To compare:  XH_CLOCK_PACE_MS=33 ./play_presets.sh flow     (or 50, 66 for a middle)
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
: "${XH_MEM_PIN_MAX_MB:=8000}"; export XH_MEM_PIN_MAX_MB
: "${XH_CLOCK_PACE_MS:=100}"; export XH_CLOCK_PACE_MS
case "$1" in
  flow)
    # (Frame generation is OFF here since the user's drive of 2026-12-05: at 9 rendered fps the in-between frame splits the
    # picture at speed. To have it anyway: XH_GPU_FRAMEGEN=metalfx ./play_presets.sh flow)
    : "${XH_TITLE_RENDER_SCALE:=0.6667}"; : "${XH_GPU_FRAMEGEN:=off}" ;;
  fast)
    : "${XH_TITLE_RENDER_SCALE:=0.4448}"; : "${XH_GPU_FRAMEGEN:=metalfx}" ;;
  quality)
    : "${XH_TITLE_RENDER_SCALE:=0.70}"; : "${XH_GPU_FRAMEGEN:=off}"; : "${XH_TITLE_GI=}"; export XH_TITLE_GI ;;
  *) echo "Usage: $0 flow|fast|quality" >&2; exit 2 ;;
esac
export XH_TITLE_RENDER_SCALE XH_GPU_FRAMEGEN
exec "$ROOT/play.sh" lit
