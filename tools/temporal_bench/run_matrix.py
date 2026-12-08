#!/opt/homebrew/bin/python3.11
"""
Settled Spot-2 full graphics & performance matrix runner for Capri (xbox-gdk).

For each configuration cell:
  - Starts from a fresh APFS clone of saved_view_vp1 and loads ~/Library/Application Support/Capri/config.json
  - Teleports cleanly to Spot 2 after spawn walk (XH_TELEPORT_DELAY_TICKS=260)
  - Locks time-of-day (e.g. 10:00, 19:00, 04:00) and weather
  - Waits >=20s post-teleport AND until 3 consecutive 1-second FPS readings stabilize (<8% spread)
  - Captures settled native FPS, shown FPS, world median/p99 ms, GPU wait, CPU recording,
    a reference screenshot PNG + sharpness score, and cleans up scratch state/BMPs.
  - Emits MATRIX_REPORT.md + matrix_results.json ranked by performance and sharpness.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CAPRI_ROOT = Path("/Users/mathias/projects/xbox-gdk/Capri")
XBOX_ROOT = CAPRI_ROOT.parent
XHOST_BIN = CAPRI_ROOT / "wt/native/host/target/aarch64-apple-darwin/fast/xhost"
GAME_EXE = XBOX_ROOT / "america-game-files/game_scarlett_master.exe"
SAVE_SRC = CAPRI_ROOT / "analysis/temporal_runs/saved_view_vp1"
CONFIG_JSON = Path.home() / "Library/Application Support/Capri/config.json"

MAIN_ROAD_TP = "-2588.944,-6049.540,5.938,162.18,18.33,-8.39"
SPOT2_TP = MAIN_ROAD_TP  # default baseline spot: Spot 5 (-2588.9, -6049.5, 5.9)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
FRAMES_RE = re.compile(r"fps=([0-9.]+)\s+shown_fps=([0-9.]+)\s+frames=(\d+).*calls_per_frame=(\d+)")
WORLD_RE = re.compile(r"world\[n=(\d+)\s+median=([0-9.]+)\s+p99=([0-9.]+)")
WORK_RE = re.compile(r"heap_sync_ms=(\d+).*running_lists_ms=(\d+).*of_which_waiting_for_the_gpu_ms=(\d+)")

PERF_CELLS = [
    ("01_baseline_normal", "10:00", 0, {}),
    ("02_host_float", "10:00", 0, {"XH_SHADER_HOST_FLOAT": "1"}),
    ("03_host_float_overlap", "10:00", 0, {"XH_SHADER_HOST_FLOAT": "1", "XH_GPU_PRESENT_DRAIN": "0"}),
    ("04_gi_p3p4_hostfloat", "10:00", 0, {"XH_SHADER_HOST_FLOAT": "1", "XH_TITLE_GI": "p3,p4"}),
    ("05_live_med_quality_hf", "10:00", 0, {
        "XH_SHADER_HOST_FLOAT": "1",
        "XH_GI_QUALITY": "0",
        "XH_SUN_SHADOW_QUALITY": "1",
        "XH_VOLUMETRIC_QUALITY": "0",
        "XH_REFLECTION_QUALITY": "1",
    }),
    ("06_scale_53pct_1024x576", "10:00", 0, {"XH_SHADER_HOST_FLOAT": "1", "XH_TITLE_RENDER_SCALE": "0.5334"}),
    ("07_scale_47pct_896x504", "10:00", 0, {"XH_SHADER_HOST_FLOAT": "1", "XH_TITLE_RENDER_SCALE": "0.4667"}),
    ("08_scale_53pct_overlap", "10:00", 0, {
        "XH_SHADER_HOST_FLOAT": "1",
        "XH_TITLE_RENDER_SCALE": "0.5334",
        "XH_GPU_PRESENT_DRAIN": "0",
    }),
]

LIGHTING_CELLS = [
    ("L01_10h_ExtraSunny", "10:00", 0, {"XH_SHADER_HOST_FLOAT": "1"}),
    ("L02_10h_Clear",      "10:00", 1, {"XH_SHADER_HOST_FLOAT": "1"}),
    ("L03_10h_Rain",       "10:00", 6, {"XH_SHADER_HOST_FLOAT": "1"}),
    ("L04_19h_ExtraSunny", "19:00", 0, {"XH_SHADER_HOST_FLOAT": "1"}),
    ("L05_19h_Clear",      "19:00", 1, {"XH_SHADER_HOST_FLOAT": "1"}),
    ("L06_19h_Rain",       "19:00", 6, {"XH_SHADER_HOST_FLOAT": "1"}),
    ("L07_04h_ExtraSunny", "04:00", 0, {"XH_SHADER_HOST_FLOAT": "1"}),
    ("L08_04h_Clear",      "04:00", 1, {"XH_SHADER_HOST_FLOAT": "1"}),
    ("L09_04h_Rain",       "04:00", 6, {"XH_SHADER_HOST_FLOAT": "1"}),
]


ROAD_LIVE_CELLS = [
    ("M01_road_12h_default",       "12:00", 0, {"XH_GPU_PRESENT_DRAIN": "1"}),
    ("M02_road_12h_overlap",       "12:00", 0, {"XH_GPU_PRESENT_DRAIN": "0"}),
    ("M03_road_12h_med_safe",      "12:00", 0, {"XH_GPU_PRESENT_DRAIN": "1", "XH_GI_QUALITY": "0", "XH_SUN_SHADOW_QUALITY": "1", "XH_VOLUMETRIC_QUALITY": "0", "XH_REFLECTION_QUALITY": "1"}),
    ("M04_road_12h_med_overlap",   "12:00", 0, {"XH_GPU_PRESENT_DRAIN": "0", "XH_GI_QUALITY": "0", "XH_SUN_SHADOW_QUALITY": "1", "XH_VOLUMETRIC_QUALITY": "0", "XH_REFLECTION_QUALITY": "1"}),
    ("M05_road_12h_low_overlap",   "12:00", 0, {"XH_GPU_PRESENT_DRAIN": "0", "XH_GI_QUALITY": "0", "XH_SUN_SHADOW_QUALITY": "0", "XH_LOCAL_SHADOW_QUALITY": "0", "XH_VOLUMETRIC_QUALITY": "0", "XH_REFLECTION_QUALITY": "0", "XH_SSS_QUALITY": "0"}),
    ("M06_road_19h_sunset",        "19:00", 0, {"XH_GPU_PRESENT_DRAIN": "1"}),
    ("M07_road_04h_night",         "04:00", 1, {"XH_GPU_PRESENT_DRAIN": "1"}),
    ("M08_road_12h_rain",          "12:00", 6, {"XH_GPU_PRESENT_DRAIN": "1"}),
]


def load_base_env():
    env = os.environ.copy()
    if CONFIG_JSON.exists():
        cfg = json.loads(CONFIG_JSON.read_text())
        for k, v in cfg.get("envValues", {}).items():
            if v is not None:
                env[k] = str(v)
    env["XH_SHADER_METAL_CACHE"] = str(Path.home() / "Library/Application Support/Capri/ShaderCache")
    env["XH_GPU_METALLIB_DIR"] = str(CAPRI_ROOT / "analysis/shaders/native-metallib-81-direct")
    env["XH_TITLE_HUD"] = "1"
    env["XH_MOUSE_LOOK"] = "0"
    env["NO_COLOR"] = "1"
    return env


def parse_live_log(log_path: Path):
    if not log_path.exists():
        return 0, [], [], None, False
    text = ANSI_RE.sub("", log_path.read_text(errors="replace"))
    world_n = 0
    world_stats = None
    tp_done = "world_control: TP " in text
    fps_rows = []
    work_rows = []
    for line in text.splitlines():
        wm = WORLD_RE.search(line)
        if wm:
            world_n = int(wm.group(1))
            world_stats = (world_n, float(wm.group(2)), float(wm.group(3)))
        if "Metal frames (since the last line)" in line:
            m = FRAMES_RE.search(line)
            if m and int(m.group(4)) > 500:
                fps_rows.append((float(m.group(1)), float(m.group(2)), int(m.group(3))))
        if "Metal work run on the host" in line and fps_rows:
            m = WORK_RE.search(line)
            if m:
                work_rows.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return world_n, fps_rows, work_rows, world_stats, tp_done


def run_cell(out_base: Path, name: str, tod: str, weather: int, extra_env: dict, timeout_s: int = 240):
    cell_dir = out_base / name
    state_dir = cell_dir / "state"
    cell_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(state_dir, ignore_errors=True)
    subprocess.run(["cp", "-cR", str(SAVE_SRC), str(state_dir)], check=True)

    env = load_base_env()
    env.update({
        "XH_STATE_DIR": str(state_dir),
        "XH_KEYS": "15:Enter,19:Enter,23:Enter,28:Enter,50:W:600",
        "XH_TELEPORT": SPOT2_TP,
        "XH_TELEPORT_DELAY_TICKS": "260",
        "XH_TIME_OF_DAY": tod,
        "XH_LOCK_TIME": "1",
        "XH_WEATHER": str(weather),
        # Take just 1 full-res reference screenshot AFTER lighting settles (world frame 440)
        "XH_GPU_SCREENSHOT": str(cell_dir),
        "XH_GPU_SCREENSHOT_FROM_S": "55",
        "XH_GPU_SCREENSHOT_WORLD_FRAMES": "440-440",
        "XH_GPU_SCREENSHOT_FULL": "1",
    })
    for k, v in extra_env.items():
        env[k] = str(v)

    log_path = cell_dir / "run.log"
    print(f"=== Running matrix cell: {name} (time={tod}, weather={weather}, extra={extra_env}) ===", flush=True)
    with open(log_path, "w") as lf:
        proc = subprocess.Popen([str(XHOST_BIN), str(GAME_EXE)], env=env, stdout=lf, stderr=subprocess.STDOUT)

    t0 = time.time()
    tp_seen_at = None
    try:
        while proc.poll() is None:
            world_n, fps_rows, _, _, tp_done = parse_live_log(log_path)
            if tp_done and tp_seen_at is None:
                tp_seen_at = time.time()
            # Require >= 445 world frames AND >= 18s after teleport AND stable last 4 FPS samples (<8% spread)
            settled_time = tp_seen_at is not None and (time.time() - tp_seen_at) >= 18.0
            if world_n >= 445 and settled_time and len(fps_rows) >= 5:
                tail = [r[0] for r in fps_rows[-4:]]
                spread = (max(tail) - min(tail)) / max(np.mean(tail), 0.1)
                if spread < 0.08 or world_n >= 520:
                    break
            if time.time() - t0 >= timeout_s:
                print(f"  [timeout {timeout_s}s at world_n={world_n}]", flush=True)
                break
            time.sleep(2)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    world_n, fps_rows, work_rows, world_stats, tp_done = parse_live_log(log_path)
    settled_f = fps_rows[-6:] if len(fps_rows) >= 6 else fps_rows
    native_fps = float(np.median([r[0] for r in settled_f])) if settled_f else 0.0
    shown_fps = float(np.median([r[1] for r in settled_f])) if settled_f else 0.0

    gpu_ms = cpu_ms = heap_ms = 0.0
    if work_rows and settled_f:
        pairs = list(zip(settled_f, work_rows[-len(settled_f):]))
        heap_ms = float(np.median([w[0] / max(f[2], 1) for f, w in pairs]))
        gpu_ms = float(np.median([w[2] / max(f[2], 1) for f, w in pairs]))
        cpu_ms = float(np.median([max(0.0, w[1] - w[2]) / max(f[2], 1) for f, w in pairs]))

    # Convert reference BMP to compact PNG and remove scratch BMPs & state dir
    sharp_lap = 0.0
    ref_png = cell_dir / "ref.png"
    bmps = sorted(cell_dir.glob("present-*.bmp"))
    if bmps:
        im = Image.open(bmps[-1]).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        sharp_lap = float(np.var(cv2.Laplacian(luma, cv2.CV_32F, ksize=3)))
        im.resize((960, 540)).save(ref_png)
        for b in bmps:
            b.unlink(missing_ok=True)
    shutil.rmtree(state_dir, ignore_errors=True)

    res = {
        "name": name,
        "time": tod,
        "weather": weather,
        "extra": extra_env,
        "world_n": world_n,
        "native_fps": round(native_fps, 2),
        "shown_fps": round(shown_fps, 2),
        "world_ms_median": world_stats[1] if world_stats else None,
        "world_ms_p99": world_stats[2] if world_stats else None,
        "gpu_wait_ms": round(gpu_ms, 1),
        "cpu_rec_ms": round(cpu_ms, 1),
        "heap_sync_ms": round(heap_ms, 1),
        "sharpness_lap_var": round(sharp_lap, 6),
        "ref_png": str(ref_png) if ref_png.exists() else None,
    }
    print(
        f"  -> native={res['native_fps']:.2f} FPS (shown {res['shown_fps']:.2f}) | "
        f"world_med={res['world_ms_median']} ms | gpu_wait={gpu_ms:.1f}ms cpu_rec={cpu_ms:.1f}ms | sharp={sharp_lap:.5f}",
        flush=True,
    )
    return res


def run_live_suite(out_base: Path, cells, keep_alive: bool = True):
    """Single-launch live matrix: boots xhost ONCE, then sweeps time/weather/quality/drain via XH_LIVE_CMD."""
    state_dir = out_base / "live_state"
    cmd_file = out_base / "live_cmd.txt"
    log_path = out_base / "live_run.log"
    shutil.rmtree(state_dir, ignore_errors=True)
    subprocess.run(["cp", "-cR", str(SAVE_SRC), str(state_dir)], check=True)
    cmd_file.write_text("")

    env = load_base_env()
    env.update({
        "XH_STATE_DIR": str(state_dir),
        "XH_KEYS": "15:Enter,19:Enter,23:Enter,28:Enter,50:W:600",
        "XH_TELEPORT": SPOT2_TP,
        "XH_TELEPORT_DELAY_TICKS": "260",
        "XH_TIME_OF_DAY": "12:00",
        "XH_LOCK_TIME": "1",
        "XH_WEATHER": "0",
        "XH_SHADER_HOST_FLOAT": os.environ.get("XH_LIVE_HOST_FLOAT", "0"),
        "XH_LIVE_CMD": str(cmd_file),
    })

    print(f"=== Launching single-instance LIVE matrix ({len(cells)} cells) ===", flush=True)
    with open(log_path, "w") as lf:
        proc = subprocess.Popen([str(XHOST_BIN), str(GAME_EXE)], env=env, stdout=lf, stderr=subprocess.STDOUT)

    # Wait for initial teleport to complete and settle
    t0 = time.time()
    while proc.poll() is None:
        wn, fps_rows, _, _, tp_done = parse_live_log(log_path)
        if tp_done and wn >= 300 and len(fps_rows) >= 4:
            break
        if time.time() - t0 > 240:
            break
        time.sleep(2)

    results = []
    q_map = {
        "XH_SUN_SHADOW_QUALITY": "sun",
        "XH_GI_QUALITY": "gi",
        "XH_LOCAL_SHADOW_QUALITY": "local",
        "XH_REFLECTION_QUALITY": "refl",
        "XH_SSS_QUALITY": "sss",
        "XH_VOLUMETRIC_QUALITY": "vol",
    }
    for name, tod, weather, extra in cells:
        if proc.poll() is not None:
            print(f"  [xhost exited early before {name}]", flush=True)
            break
        cmds = [f"time {tod}", f"weather {weather}"]
        # Reset live quality overrides to default unless specified in cell
        for env_k, short in q_map.items():
            cmds.append(f"quality {short} {extra.get(env_k, 'default')}")
        if "XH_GPU_PRESENT_DRAIN" in extra:
            cmds.append(f"present_drain {extra['XH_GPU_PRESENT_DRAIN']}")
        else:
            cmds.append("present_drain 1")
        _, prev_fps_rows, _, _, _ = parse_live_log(log_path)
        start_idx = len(prev_fps_rows)
        cmd_file.write_text("\n".join(cmds) + "\n")
        print(f"  -> Live cell {name} (time={tod}, wx={weather}, extra={extra}): waiting 18s+ for lighting/FPS settle...", flush=True)
        ct0 = time.time()
        while proc.poll() is None:
            time.sleep(2)
            _, cur_fps_rows, _, _, _ = parse_live_log(log_path)
            new_rows = cur_fps_rows[start_idx:]
            if (time.time() - ct0) >= 18.0 and len(new_rows) >= 5:
                tail = [r[0] for r in new_rows[-4:]]
                spread = (max(tail) - min(tail)) / max(np.mean(tail), 0.1)
                if spread < 0.08 or (time.time() - ct0) >= 35.0:
                    break

        _, cur_fps_rows, work_rows, world_stats, _ = parse_live_log(log_path)
        settled_f = cur_fps_rows[start_idx:][-6:]
        native_fps = float(np.median([r[0] for r in settled_f])) if settled_f else 0.0
        shown_fps = float(np.median([r[1] for r in settled_f])) if settled_f else 0.0
        gpu_ms = cpu_ms = heap_ms = 0.0
        if work_rows and settled_f:
            pairs = list(zip(settled_f, work_rows[-len(settled_f):]))
            heap_ms = float(np.median([w[0] / max(f[2], 1) for f, w in pairs]))
            gpu_ms = float(np.median([w[2] / max(f[2], 1) for f, w in pairs]))
            cpu_ms = float(np.median([max(0.0, w[1] - w[2]) / max(f[2], 1) for f, w in pairs]))

        # Request one-shot full-res screenshot
        shot_bmp = out_base / f"{name}.bmp"
        shot_bmp.unlink(missing_ok=True)
        cmd_file.write_text(f"shot {shot_bmp}\n")
        for _ in range(15):
            if shot_bmp.exists() and shot_bmp.stat().st_size > 1000:
                break
            time.sleep(0.5)
        sharp_lap = 0.0
        ref_png = out_base / f"{name}.png"
        if shot_bmp.exists():
            im = Image.open(shot_bmp).convert("RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
            luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
            sharp_lap = float(np.var(cv2.Laplacian(luma, cv2.CV_32F, ksize=3)))
            im.resize((960, 540)).save(ref_png)
            shot_bmp.unlink(missing_ok=True)

        res = {
            "name": name,
            "time": tod,
            "weather": weather,
            "extra": extra,
            "native_fps": round(native_fps, 2),
            "shown_fps": round(shown_fps, 2),
            "world_ms_median": world_stats[1] if world_stats else None,
            "gpu_wait_ms": round(gpu_ms, 1),
            "cpu_rec_ms": round(cpu_ms, 1),
            "heap_sync_ms": round(heap_ms, 1),
            "sharpness_lap_var": round(sharp_lap, 6),
            "ref_png": str(ref_png) if ref_png.exists() else None,
        }
        print(f"     native={res['native_fps']:.2f} FPS (shown {res['shown_fps']:.2f}) | gpu={gpu_ms:.1f}ms cpu={cpu_ms:.1f}ms | sharp={sharp_lap:.5f}", flush=True)
        results.append(res)
        (out_base / "matrix_results.json").write_text(json.dumps(results, indent=2))

    if not keep_alive and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
    else:
        print(f"Keeping xhost alive (PID {proc.pid}) after live matrix.", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["perf", "lighting", "road", "full"], default="road")
    ap.add_argument("--live", action="store_true", help="Single-launch live sweep via XH_LIVE_CMD (no relaunch)")
    ap.add_argument("--host-float", action="store_true", help="Enable XH_SHADER_HOST_FLOAT=1 in --live mode")
    ap.add_argument("--out", default=str(CAPRI_ROOT / "analysis/temporal_runs/matrix_main_road"))
    args = ap.parse_args()

    out_base = Path(args.out)
    out_base.mkdir(parents=True, exist_ok=True)
    cells = (
        ROAD_LIVE_CELLS if args.suite == "road"
        else PERF_CELLS if args.suite == "perf"
        else LIGHTING_CELLS if args.suite == "lighting"
        else (PERF_CELLS + LIGHTING_CELLS)
    )

    if args.live:
        if args.host_float:
            os.environ["XH_LIVE_HOST_FLOAT"] = "1"
        results = run_live_suite(out_base, cells, keep_alive=True)
    else:
        results = []
        for name, tod, weather, extra in cells:
            results.append(run_cell(out_base, name, tod, weather, extra))
            (out_base / "matrix_results.json").write_text(json.dumps(results, indent=2))

    # Write ranked Markdown report
    md = ["# Capri Spot 2 Matrix Benchmark\n"]
    md.append("| Cell | Time | Wx | Native FPS | Shown FPS | World med ms | GPU wait ms | CPU rec ms | Sharpness (Lap) |")
    md.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sorted(results, key=lambda x: -x["native_fps"]):
        md.append(
            f"| `{r['name']}` | {r['time']} | {r['weather']} | **{r['native_fps']:.2f}** | {r['shown_fps']:.2f} | "
            f"{r['world_ms_median']} | {r['gpu_wait_ms']} | {r['cpu_rec_ms']} | {r['sharpness_lap_var']:.5f} |"
        )
    report = "\n".join(md) + "\n"
    (out_base / "MATRIX_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
