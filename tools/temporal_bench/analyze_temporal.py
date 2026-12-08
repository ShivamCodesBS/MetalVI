#!/opt/homebrew/bin/python3.11
"""
Quantitative temporal stability & render-pass bisection analyzer for Capri (xbox-gdk).

Usage:
  # Analyze a capture run directory (full-res present-*.bmp + optional dump-*.raw + run.log):
  ./analyze_temporal.py <capture_dir> [--roi bridge:0.50,0.40,0.78,0.52] [--roi fence:0.84,0.50,1.00,0.62]

  # Compare before vs after runs:
  ./analyze_temporal.py --compare <baseline_dir> <candidate_dir>
"""

import argparse
import glob
import json
import os
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Raw .raw decoder matching Capri's victory-gpu/src/metal/dump.rs
# ---------------------------------------------------------------------------

def _decode_rg11b10f(u32_arr: np.ndarray) -> np.ndarray:
    """Decode packed RG11B10Float uint32 array into float32 (..., 3)."""
    def _small_float(bits: np.ndarray, mant_bits: int) -> np.ndarray:
        exp = bits >> mant_bits
        mant = bits & ((1 << mant_bits) - 1)
        out = np.zeros(bits.shape, dtype=np.float32)
        sub = exp == 0
        inf_nan = exp == 31
        norm = ~(sub | inf_nan)
        out[sub] = (mant[sub].astype(np.float32) / float(1 << mant_bits)) * (2.0 ** -14)
        out[norm] = (1.0 + mant[norm].astype(np.float32) / float(1 << mant_bits)) * np.ldexp(
            np.ones(np.count_nonzero(norm), dtype=np.float32), exp[norm].astype(np.int32) - 15
        )
        out[inf_nan & (mant == 0)] = np.inf
        out[inf_nan & (mant != 0)] = np.nan
        return out

    r = _small_float(u32_arr & 0x7FF, 6)
    g = _small_float((u32_arr >> 11) & 0x7FF, 6)
    b = _small_float((u32_arr >> 22) & 0x3FF, 5)
    return np.stack([r, g, b], axis=-1)


MTL_PIXEL_FORMATS = {
    "MTLPixelFormat(10)": "R8Unorm",
    "MTLPixelFormat(23)": "R16Uint",
    "MTLPixelFormat(25)": "R16Float",
    "MTLPixelFormat(30)": "RG8Unorm",
    "MTLPixelFormat(53)": "R32Uint",
    "MTLPixelFormat(55)": "R32Float",
    "MTLPixelFormat(65)": "RG16Float",
    "MTLPixelFormat(70)": "RGBA8Unorm",
    "MTLPixelFormat(71)": "RGBA8Unorm_sRGB",
    "MTLPixelFormat(80)": "BGRA8Unorm",
    "MTLPixelFormat(81)": "BGRA8Unorm_sRGB",
    "MTLPixelFormat(90)": "RGB10A2Unorm",
    "MTLPixelFormat(92)": "RG11B10Float",
    "MTLPixelFormat(93)": "RGB9E5Float",
    "MTLPixelFormat(103)": "RG32Uint",
    "MTLPixelFormat(105)": "RG32Float",
    "MTLPixelFormat(115)": "RGBA16Float",
    "MTLPixelFormat(125)": "RGBA32Float",
    "MTLPixelFormat(250)": "R16Uint",
    "MTLPixelFormat(252)": "R32Float",
    "MTLPixelFormat(260)": "R32Float",
}


def load_raw_target(path: Path):
    """Load Capri dump-<pass>-<target>.raw -> (float32 array [H, W, C], meta dict)."""
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        payload = f.read()
    parts = header.split()
    w, h, bpp, raw_fmt = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
    fmt = MTL_PIXEL_FORMATS.get(raw_fmt, raw_fmt)
    expected = w * h * bpp
    if len(payload) < expected:
        raise ValueError(f"{path}: truncated raw ({len(payload)} < {expected})")
    buf = payload[:expected]

    if fmt == "RGBA32Float":
        arr = np.frombuffer(buf, dtype="<f4").reshape(h, w, 4)
    elif fmt == "RG32Float":
        arr = np.frombuffer(buf, dtype="<f4").reshape(h, w, 2)
    elif fmt == "R32Float":
        arr = np.frombuffer(buf, dtype="<f4").reshape(h, w, 1)
    elif fmt == "RGBA16Float":
        arr = np.frombuffer(buf, dtype="<f2").reshape(h, w, 4).astype(np.float32)
    elif fmt == "RG16Float":
        arr = np.frombuffer(buf, dtype="<f2").reshape(h, w, 2).astype(np.float32)
    elif fmt == "R16Float":
        arr = np.frombuffer(buf, dtype="<f2").reshape(h, w, 1).astype(np.float32)
    elif fmt in ("RGBA8Unorm", "RGBA8Unorm_sRGB"):
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4).astype(np.float32) / 255.0
    elif fmt in ("BGRA8Unorm", "BGRA8Unorm_sRGB"):
        bgra = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4).astype(np.float32) / 255.0
        arr = bgra[..., [2, 1, 0, 3]]
    elif fmt == "RG8Unorm":
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 2).astype(np.float32) / 255.0
    elif fmt == "R8Unorm":
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 1).astype(np.float32) / 255.0
    elif fmt == "RGB10A2Unorm":
        u = np.frombuffer(buf, dtype="<u4").reshape(h, w)
        r = (u & 0x3FF).astype(np.float32) / 1023.0
        g = ((u >> 10) & 0x3FF).astype(np.float32) / 1023.0
        b = ((u >> 20) & 0x3FF).astype(np.float32) / 1023.0
        a = ((u >> 30) & 0x3).astype(np.float32) / 3.0
        arr = np.stack([r, g, b, a], axis=-1)
    elif fmt == "RG11B10Float":
        u = np.frombuffer(buf, dtype="<u4").reshape(h, w)
        arr = _decode_rg11b10f(u)
    elif fmt == "R16Uint":
        arr = np.frombuffer(buf, dtype="<u2").reshape(h, w, 1).astype(np.float32)
    elif fmt == "R32Uint":
        arr = np.frombuffer(buf, dtype="<u4").reshape(h, w, 1).astype(np.float32)
    elif fmt == "RGB9E5Float":
        u = np.frombuffer(buf, dtype="<u4").reshape(h, w)
        scale = np.ldexp(np.ones(u.shape, dtype=np.float32), ((u >> 27).astype(np.int32) - 24))
        r = (u & 0x1FF).astype(np.float32) * scale
        g = ((u >> 9) & 0x1FF).astype(np.float32) * scale
        b = ((u >> 18) & 0x1FF).astype(np.float32) * scale
        arr = np.stack([r, g, b], axis=-1)
    elif fmt == "RG32Uint":
        arr = np.frombuffer(buf, dtype="<u4").reshape(h, w, 2).astype(np.float32)
    else:
        return None, {"width": w, "height": h, "bpp": bpp, "format": fmt}

    return arr, {"width": w, "height": h, "bpp": bpp, "format": fmt}


# ---------------------------------------------------------------------------
# ROI helpers & spatial/temporal metrics
# ---------------------------------------------------------------------------

def parse_rois(roi_specs, w: int, h: int):
    """Parse normalized ROI specs name:x0,y0,x1,y1 into pixel slices."""
    rois = {
        "full": (0, 0, w, h),
        "horizon_band": (0, int(h * 0.36), w, int(h * 0.56)),
        "upper_half": (0, 0, w, int(h * 0.50)),
        "lower_half": (0, int(h * 0.50), w, h),
    }
    for spec in roi_specs or []:
        name, coords = spec.split(":", 1)
        x0, y0, x1, y1 = [float(v) for v in coords.split(",")]
        rois[name] = (
            max(0, min(w - 1, int(round(x0 * w)))),
            max(0, min(h - 1, int(round(y0 * h)))),
            max(1, min(w, int(round(x1 * w)))),
            max(1, min(h, int(round(y1 * h)))),
        )
    return rois


def compute_sharpness(img_rgb_f32: np.ndarray) -> dict:
    """Spatial sharpness metrics (Laplacian variance + Sobel energy) on luma."""
    luma = 0.2126 * img_rgb_f32[..., 0] + 0.7152 * img_rgb_f32[..., 1] + 0.0722 * img_rgb_f32[..., 2]
    lap = cv2.Laplacian(luma, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(gx * gx + gy * gy)
    return {
        "laplacian_var": float(np.var(lap)),
        "sobel_mean": float(np.mean(sobel_mag)),
    }


def _select_consecutive_frames(frame_paths):
    """Pick the longest contiguous run of present-NNNNNN.bmp frames (ignoring sparse 1Hz shots)."""
    num_re = re.compile(r"present-(\d+)\.bmp$")
    numbered = []
    for p in frame_paths:
        m = num_re.search(p.name)
        if m:
            numbered.append((int(m.group(1)), p))
    numbered.sort(key=lambda x: x[0])
    if not numbered:
        return frame_paths
    best = []
    cur = [numbered[0]]
    for item in numbered[1:]:
        if item[0] == cur[-1][0] + 1:
            cur.append(item)
        else:
            if len(cur) >= len(best):
                best = cur
            cur = [item]
    if len(cur) >= len(best):
        best = cur
    return [p for _, p in best]


def analyze_frame_sequence(capture_dir: Path, roi_specs, flicker_thresh: float = 2.0 / 255.0):
    """Compute temporal stability & spatial sharpness over consecutive present-*.bmp frames."""
    all_paths = sorted(capture_dir.glob("present-*.bmp"))
    frame_paths = _select_consecutive_frames(all_paths)
    if len(frame_paths) < 3:
        return None

    frames = []
    for p in frame_paths:
        img = Image.open(p).convert("RGB")
        frames.append(np.asarray(img, dtype=np.float32) / 255.0)
    stack = np.stack(frames, axis=0)  # [N, H, W, 3]
    n, h, w, _ = stack.shape

    # Per-pixel temporal stats across all N frames
    temporal_std_rgb = np.std(stack, axis=0)  # [H, W, 3]
    temporal_std = np.mean(temporal_std_rgb, axis=-1)  # [H, W]

    diffs = np.diff(stack, axis=0)  # [N-1, H, W, 3]
    abs_diffs = np.abs(diffs)
    mean_l1 = np.mean(abs_diffs, axis=(0, 3))  # [H, W]

    # Alternating-frame flicker: sign flips between consecutive diffs exceeding threshold
    luma_diffs = 0.2126 * diffs[..., 0] + 0.7152 * diffs[..., 1] + 0.0722 * diffs[..., 2]  # [N-1, H, W]
    prod = luma_diffs[:-1] * luma_diffs[1:]  # [N-2, H, W]
    alt_events = prod < -(flicker_thresh ** 2)  # [N-2, H, W]
    alt_rate_map = np.mean(alt_events, axis=0)  # [H, W] fraction of triples that ping-ponged
    persistent_flicker_mask = alt_rate_map >= 0.20  # ping-pongs on >=20% of frame triples

    # Spatial sharpness on middle frame and temporal mean frame
    mid_frame = stack[n // 2]
    mean_frame = np.mean(stack, axis=0)

    rois = parse_rois(roi_specs, w, h)
    roi_metrics = {}
    for name, (x0, y0, x1, y1) in rois.items():
        std_r = temporal_std[y0:y1, x0:x1]
        l1_r = mean_l1[y0:y1, x0:x1]
        alt_r = alt_events[:, y0:y1, x0:x1]
        pf_r = persistent_flicker_mask[y0:y1, x0:x1]
        sharp_mid = compute_sharpness(mid_frame[y0:y1, x0:x1])
        sharp_mean = compute_sharpness(mean_frame[y0:y1, x0:x1])
        roi_metrics[name] = {
            "box_px": [x0, y0, x1, y1],
            "temporal_std_mean": float(np.mean(std_r)),
            "temporal_std_p95": float(np.percentile(std_r, 95)),
            "temporal_std_p99": float(np.percentile(std_r, 99)),
            "l1_diff_mean": float(np.mean(l1_r)),
            "alt_flicker_event_pct": float(np.mean(alt_r) * 100.0),
            "persistent_flicker_px": int(np.sum(pf_r)),
            "persistent_flicker_pct": float(np.mean(pf_r) * 100.0),
            "sharpness_mid_lap_var": sharp_mid["laplacian_var"],
            "sharpness_mid_sobel": sharp_mid["sobel_mean"],
            "sharpness_mean_lap_var": sharp_mean["laplacian_var"],
        }

    # --- Visual 1: Temporal std heatmap + alternating flicker overlay ---
    std_norm = np.clip(temporal_std * 12.0, 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((std_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    overlay = (mid_frame * 255).astype(np.uint8).copy()
    overlay[persistent_flicker_mask] = [255, 0, 255]
    combined = np.concatenate([heat_rgb, overlay], axis=1)
    Image.fromarray(combined).save(capture_dir / "temporal_heatmap.png")

    # --- Visual 2: 4-band horizon diff strip (matching reference Image #4) ---
    hx0, hy0, hx1, hy1 = rois["horizon_band"]
    mid_crop = mid_frame[hy0:hy1, hx0:hx1]
    luma_crop = (0.2126 * mid_crop[..., 0] + 0.7152 * mid_crop[..., 1] + 0.0722 * mid_crop[..., 2])
    band1 = np.repeat((np.clip(luma_crop, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=-1)

    d_rgb = diffs[n // 2 - 1, hy0:hy1, hx0:hx1]
    band2 = (np.clip(0.5 + 8.0 * d_rgb, 0.0, 1.0) * 255).astype(np.uint8)

    d_luma = luma_diffs[n // 2 - 1, hy0:hy1, hx0:hx1]
    band3_g = (np.clip(0.5 + 8.0 * d_luma, 0.0, 1.0) * 255).astype(np.uint8)
    band3 = np.repeat(band3_g[..., None], 3, axis=-1)

    # Band 4: purple/red temporal instability + alternating flicker mask
    std_crop = np.clip(temporal_std[hy0:hy1, hx0:hx1] * 10.0, 0.0, 1.0)
    alt_crop = persistent_flicker_mask[hy0:hy1, hx0:hx1]
    band4 = np.zeros_like(band1)
    band4[..., 0] = (std_crop * 200).astype(np.uint8)
    band4[..., 2] = (std_crop * 255).astype(np.uint8)
    band4[alt_crop] = [255, 30, 30]

    sep_m = np.full((3, hx1 - hx0, 3), [255, 0, 255], dtype=np.uint8)
    sep_g = np.full((3, hx1 - hx0, 3), [0, 255, 0], dtype=np.uint8)
    strip = np.concatenate([band1, sep_m, band2, sep_g, band3, sep_m, band4], axis=0)
    Image.fromarray(strip).save(capture_dir / "horizon_diff_strip.png")

    return {
        "frame_count": n,
        "resolution": [w, h],
        "first_frame": frame_paths[0].name,
        "last_frame": frame_paths[-1].name,
        "flicker_thresh": flicker_thresh,
        "rois": roi_metrics,
    }


# ---------------------------------------------------------------------------
# Log + Raw Pass Bisection (XH_GPU_DUMP_RUN + XH_GPU_DUMP_RAW)
# ---------------------------------------------------------------------------

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
PASS_RE = re.compile(
    r"pass=(\d+)\s+target=(\d+)\s+id=([0-9a-f]+)\s+label=(.*?)\s+format=(\S+)\s+"
    r"width=(\d+)\s+height=(\d+)\s+mean=(\S+)\s+min_max=(\S+)\s+"
    r"nan_pct=(\S+)\s+inf_pct=(\S+)\s+zero_pct=(\S+)"
)
FPS_RE = re.compile(r"\bfps=([0-9.]+)\b")
WORLD_MS_RE = re.compile(r"world\[n=(\d+)\s+median=([0-9.]+)\s+p99=([0-9.]+)\s+max=([0-9.]+)")
FRAME_DUMP_RE = re.compile(r"frame=(\d+).*XH_GPU_DUMP_SECONDS: this frame is dumped")


def parse_run_log(log_path: Path):
    """Extract per-pass dump metadata, Metal validation errors, and FPS/world ms samples from run.log."""
    passes = []
    validation_lines = []
    fps_samples = []
    world_ms_last = None
    if not log_path.exists():
        return passes, validation_lines, fps_samples, world_ms_last

    with open(log_path, "r", errors="replace") as f:
        for raw_line in f:
            line = ANSI_RE.sub("", raw_line)
            if "XH_GPU_DUMP: a colour target at the end of a pass" in line:
                m = PASS_RE.search(line)
                if m:
                    passes.append({
                        "pass": int(m.group(1)),
                        "target": int(m.group(2)),
                        "id": m.group(3),
                        "label": m.group(4).strip('"'),
                        "format": m.group(5),
                        "width": int(m.group(6)),
                        "height": int(m.group(7)),
                        "nan_pct": float(m.group(10).strip('"')),
                        "inf_pct": float(m.group(11).strip('"')),
                        "zero_pct": float(m.group(12).strip('"')),
                    })
            if any(tok in line for tok in ("MTLDebug", "ShaderValidation", "Metal validation", "AGX", "hazard")):
                validation_lines.append(line.strip())
            wm = WORLD_MS_RE.search(line)
            if wm:
                world_ms_last = {
                    "world_frames": int(wm.group(1)),
                    "world_ms_median": float(wm.group(2)),
                    "world_ms_p99": float(wm.group(3)),
                    "world_ms_max": float(wm.group(4)),
                }
            if "Metal frames (since the last line)" in line and "calls_per_frame=" in line:
                m = FPS_RE.search(line)
                if m:
                    fps_samples.append(float(m.group(1)))
    return passes, validation_lines, fps_samples, world_ms_last


FRAME_PREFIX_RE = re.compile(r"^frame\s+\d+\s+")


def bisect_raw_passes(capture_dir: Path, passes_meta):
    """Pair consecutive dumped frames' raw targets by (normalized_label, target, w, h, fmt) in pass order."""
    by_key = defaultdict(list)
    for p in passes_meta:
        raw_path = capture_dir / f"dump-{p['pass']:03d}-{p['target']}.raw"
        bmp_path = capture_dir / f"dump-{p['pass']:03d}-{p['target']}.bmp"
        entry = dict(p)
        entry["raw_path"] = raw_path if raw_path.exists() else None
        entry["bmp_path"] = bmp_path if bmp_path.exists() else None
        norm_label = FRAME_PREFIX_RE.sub("", p["label"])
        entry["norm_label"] = norm_label
        key = (norm_label, p["target"], p["width"], p["height"], p["format"])
        by_key[key].append(entry)

    bisection = []
    first_nan_pass = None
    first_unstable_pass = None

    # Sort keys by their earliest pass index (submission order within the frame)
    ordered_keys = sorted(by_key.keys(), key=lambda k: by_key[k][0]["pass"])
    for key in ordered_keys:
        entries = by_key[key]
        e0 = entries[0]
        rec = {
            "first_pass": e0["pass"],
            "target": e0["target"],
            "label": e0["norm_label"],
            "format": e0["format"],
            "size": [e0["width"], e0["height"]],
            "occurrences": len(entries),
            "max_nan_pct": max(e["nan_pct"] for e in entries),
            "max_inf_pct": max(e["inf_pct"] for e in entries),
        }
        if (rec["max_nan_pct"] > 0.0 or rec["max_inf_pct"] > 0.0) and first_nan_pass is None:
            first_nan_pass = rec

        # If we have >=2 raw dumps for this pass across consecutive frames, compute raw diff
        raw_entries = [e for e in entries if e["raw_path"] is not None]
        if len(raw_entries) >= 2:
            arrs = []
            for re_item in raw_entries[:4]:
                arr, _ = load_raw_target(re_item["raw_path"])
                if arr is not None:
                    arrs.append(arr)
            if len(arrs) >= 2:
                stack = np.stack(arrs, axis=0)
                nan_count = int(np.sum(np.isnan(stack)))
                inf_count = int(np.sum(np.isinf(stack)))
                finite = np.nan_to_num(stack, nan=0.0, posinf=0.0, neginf=0.0)
                diff01 = np.abs(finite[1] - finite[0])
                rec["raw_nan_count"] = nan_count
                rec["raw_inf_count"] = inf_count
                rec["raw_l1_mean"] = float(np.mean(diff01))
                rec["raw_l1_p99"] = float(np.percentile(diff01, 99))
                rec["raw_changed_pct"] = float(np.mean(np.max(diff01, axis=-1) > 1e-3) * 100.0)
                if first_unstable_pass is None and rec["raw_changed_pct"] > 0.5:
                    first_unstable_pass = rec
        elif len(entries) >= 2:
            # Fallback to BMP comparison if raw wasn't enabled for this pass
            bmp_entries = [e for e in entries if e["bmp_path"] is not None]
            if len(bmp_entries) >= 2:
                b0 = np.asarray(Image.open(bmp_entries[0]["bmp_path"]).convert("RGB"), dtype=np.float32) / 255.0
                b1 = np.asarray(Image.open(bmp_entries[1]["bmp_path"]).convert("RGB"), dtype=np.float32) / 255.0
                if b0.shape == b1.shape:
                    diff01 = np.abs(b1 - b0)
                    rec["bmp_l1_mean"] = float(np.mean(diff01))
                    rec["bmp_changed_pct"] = float(np.mean(np.max(diff01, axis=-1) > 2.0 / 255.0) * 100.0)
                    if first_unstable_pass is None and rec["bmp_changed_pct"] > 0.5:
                        first_unstable_pass = rec

        bisection.append(rec)

    # Build a 3x2 contact sheet of the 6-target G-buffer pass (matching Image #1) if present
    bmp_candidates = [e for e in passes_meta if (capture_dir / f"dump-{e['pass']:03d}-{e['target']}.bmp").exists()]
    if bmp_candidates:
        gbuf = [e for e in bmp_candidates if "6 targets" in e["label"] and e["width"] >= 640]
        if len(gbuf) >= 6:
            picked = gbuf[:6]
        else:
            large = [e for e in bmp_candidates if e["width"] >= 640 and e["height"] >= 360]
            picked = (large[:6] if len(large) >= 6 else bmp_candidates[:6])
        tiles = []
        tw, th = 480, 270
        for e in picked:
            im = Image.open(capture_dir / f"dump-{e['pass']:03d}-{e['target']}.bmp").convert("RGB").resize((tw, th))
            arr = np.asarray(im).copy()
            txt = f"p{e['pass']:03d} t{e['target']} {e['format']} {e['width']}x{e['height']}"
            cv2.rectangle(arr, (0, 0), (tw, 22), (0, 0, 0), -1)
            cv2.putText(arr, txt[:58], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
            tiles.append(arr)
        while len(tiles) < 6:
            tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
        row1 = np.concatenate(tiles[:3], axis=1)
        row2 = np.concatenate(tiles[3:6], axis=1)
        Image.fromarray(np.concatenate([row1, row2], axis=0)).save(capture_dir / "gbuffer_contact_sheet.png")

    return {
        "total_logged_passes": len(passes_meta),
        "unique_pass_targets": len(bisection),
        "first_nan_or_inf_pass": first_nan_pass,
        "first_diverging_pass": first_unstable_pass,
        "passes": bisection,
    }


def analyze_dir(capture_dir: Path, roi_specs):
    frame_res = analyze_frame_sequence(capture_dir, roi_specs)
    passes_meta, validation_lines, fps_samples, world_ms_last = parse_run_log(capture_dir / "run.log")
    bisect_res = bisect_raw_passes(capture_dir, passes_meta) if passes_meta else None

    fps_summary = None
    if fps_samples or world_ms_last:
        settled = fps_samples[len(fps_samples) // 2 :] if fps_samples else []
        fps_summary = {
            "samples": len(settled),
            "fps_median": float(np.median(settled)) if settled else None,
            **(world_ms_last or {}),
        }

    summary = {
        "capture_dir": str(capture_dir),
        "frames": frame_res,
        "bisection": bisect_res,
        "metal_validation_warning_count": len(validation_lines),
        "metal_validation_sample": validation_lines[:10],
        "settled_perf": fps_summary,
    }
    out_json = capture_dir / "temporal_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"=== Temporal Analysis: {capture_dir} ===")
    if frame_res:
        print(f"Frames: {frame_res['frame_count']} ({frame_res['resolution'][0]}x{frame_res['resolution'][1]})")
        print(f"{'ROI':<16} {'std_mean':>10} {'std_p95':>10} {'L1_mean':>10} {'alt_ev%':>9} {'flicker_px':>11} {'lap_var':>12}")
        for name, m in frame_res["rois"].items():
            print(
                f"{name:<16} {m['temporal_std_mean']:10.5f} {m['temporal_std_p95']:10.5f} "
                f"{m['l1_diff_mean']:10.5f} {m['alt_flicker_event_pct']:8.3f}% "
                f"{m['persistent_flicker_px']:11d} {m['sharpness_mid_lap_var']:12.6f}"
            )
    else:
        print("No full-res present-*.bmp sequence found (>=3 frames required).")

    if bisect_res:
        print(f"\nPass bisection: {bisect_res['total_logged_passes']} logged target dumps, {bisect_res['unique_pass_targets']} unique pass targets")
        if bisect_res["first_nan_or_inf_pass"]:
            p = bisect_res["first_nan_or_inf_pass"]
            print(f"  FIRST NaN/Inf pass: pass={p['first_pass']} target={p['target']} {p['format']} nan={p['max_nan_pct']}% inf={p['max_inf_pct']}% ({p['label']})")
        if bisect_res["first_diverging_pass"]:
            p = bisect_res["first_diverging_pass"]
            chg = p.get("raw_changed_pct", p.get("bmp_changed_pct", 0.0))
            print(f"  FIRST diverging pass: pass={p['first_pass']} target={p['target']} {p['format']} changed={chg:.2f}% ({p['label']})")

    if fps_summary:
        fps_str = f"{fps_summary['fps_median']:.2f} FPS" if fps_summary.get("fps_median") is not None else "n/a"
        ms_str = (
            f"world median {fps_summary['world_ms_median']:.2f} ms, p99 {fps_summary['world_ms_p99']:.2f} ms (n={fps_summary['world_frames']})"
            if "world_ms_median" in fps_summary
            else "world timing n/a"
        )
        print(f"\nSettled perf: {fps_str} | {ms_str}")
    print(f"Metal validation warnings: {len(validation_lines)}")
    print(f"Wrote {out_json}")
    return summary


def compare_runs(base_dir: Path, cand_dir: Path):
    with open(base_dir / "temporal_summary.json") as f:
        b = json.load(f)
    with open(cand_dir / "temporal_summary.json") as f:
        c = json.load(f)

    print(f"=== A/B Comparison: {base_dir.name} -> {cand_dir.name} ===")
    if b.get("frames") and c.get("frames"):
        print(f"{'ROI':<16} {'std_mean (B->C)':>24} {'flicker_px (B->C)':>24} {'sharp_lap (B->C)':>24}")
        for name in b["frames"]["rois"]:
            if name not in c["frames"]["rois"]:
                continue
            bm = b["frames"]["rois"][name]
            cm = c["frames"]["rois"][name]
            std_pct = (cm["temporal_std_mean"] - bm["temporal_std_mean"]) / max(bm["temporal_std_mean"], 1e-9) * 100.0
            flk_pct = (cm["persistent_flicker_px"] - bm["persistent_flicker_px"]) / max(bm["persistent_flicker_px"], 1) * 100.0
            shp_pct = (cm["sharpness_mid_lap_var"] - bm["sharpness_mid_lap_var"]) / max(bm["sharpness_mid_lap_var"], 1e-9) * 100.0
            print(
                f"{name:<16} {bm['temporal_std_mean']:.5f}->{cm['temporal_std_mean']:.5f} ({std_pct:+.1f}%)  "
                f"{bm['persistent_flicker_px']:>6d}->{cm['persistent_flicker_px']:<6d} ({flk_pct:+.1f}%)  "
                f"{bm['sharpness_mid_lap_var']:.5f}->{cm['sharpness_mid_lap_var']:.5f} ({shp_pct:+.1f}%)"
            )
    if b.get("settled_perf") and c.get("settled_perf"):
        bp, cp = b["settled_perf"], c["settled_perf"]
        print(
            f"Settled FPS: {bp.get('fps_median')} -> {cp.get('fps_median')} | "
            f"world median ms: {bp.get('world_ms_median')} -> {cp.get('world_ms_median')}"
        )


def main():
    ap = argparse.ArgumentParser(description="Capri temporal stability & render-pass bisection analyzer")
    ap.add_argument("capture_dir", nargs="?", help="Capture run directory")
    ap.add_argument("--roi", action="append", help="Normalized ROI name:x0,y0,x1,y1")
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "CAND"), help="Compare two analyzed capture directories")
    args = ap.parse_args()

    if args.compare:
        compare_runs(Path(args.compare[0]), Path(args.compare[1]))
    elif args.capture_dir:
        analyze_dir(Path(args.capture_dir), args.roi)
    else:
        ap.error("Provide <capture_dir> or --compare BASE CAND")


if __name__ == "__main__":
    main()
