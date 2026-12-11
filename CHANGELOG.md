# Capri Changelog

## [Unreleased]

### Added
- Recorded runs collect bounded shader/pipeline failures, frame-time/FPS windows, and run-end fault samples from their selected log, with synthetic parser and archive tests.

### Changed
- Collector exports only bounded, allowlisted log and sidecar diagnostic fields, redacts environment values, limits screenshots, preserves existing archives with the same run name, and excludes machine-wide crash reports that cannot be tied to the selected run. Recorded launches enable two-second stats and per-pass timing without per-program GPU timing.

All notable changes ported from `larp-amd-main` and `larpcity/larp` into Capri (`xhost` / `victory-gpu` + `Capri.app` SwiftUI Launcher) for Apple Silicon (M4 16 GB).

## [2026-12-08] — MVFG Artifact Fixes & Gun-Aim / Mission Shader Glitch Fixes

### Fixed
- **MVFG Async Capture Race (Frame-Mismatch Ghosting & Warping):** Replaced the 2-slot `depth_pair`/`motion_pair` + single `captured` state in `metal/framegen.rs` with a **4-slot FIFO capture ring (`CAPTURE_RING = 4`)** so `XH_GPU_ASYNC=24` replay frames can never overwrite the previous or active frame's depth/motion textures before `PresentX` reads them.
- **MVFG Dynamic Resolution Subrect (`up.render`) & Display-Size Motion Vectors:** Updated `metal/mvfg.rs` (`effective_render_size`, `effective_vscale`) to use the active render subrect `up.render` instead of raw backing texture dimensions, scale display-space motion vectors (`context_flags & (1 << 1)`) into render pixels, and clamp extreme outlier/NaN motion vectors (`0.35 * max(rsz)`).
- **ADS / Weapon-Aim FOV Snap & Stall Discontinuity Guard:** Added `is_discontinuity` in `metal/framegen.rs` to automatically suppress interpolation and reset history on explicit resets, sudden FOV snaps (`|Δfov| > 0.12 rad`, e.g., aiming down sights), and long stalls (`dt > 350 ms`).
- **Gun-Pull / Mission Depth-Prepass Shader Glitching:** Removed `lineardepth` / `depthprepass` from `every_frame_name` async skipping in `metal/pipeline.rs` so `PS_LinearDepth*` prepasses always compile synchronously (<3 ms from cache) instead of leaving depth-buffer holes that break opaque `Equal`/`GreaterEqual` depth tests and MVFG/MetalFX reprojection.

### Verification
- **Unit & Metal GPU Tests (`victory-gpu`):** 24/24 passed on Apple M4, including new tests for DRS subrect & display-motion scaling (`metal::mvfg::tests::drs_render_subrect_and_display_motion_scale_are_handled`) and ADS FOV-snap / stall discontinuity detection (`metal::framegen::tests::discontinuity_detects_reset_fov_snap_and_long_stalls`).

## [2026-12-07] — FPS, Multi-Frame Generation, Shader Prewarming & Memory Management

### Added
- **Native Metal 2× / 3× / 4× Motion-Vector Frame Generation (`LARP MVFG`)**
  - Ported `larpcity/larp`'s `mvfg.hlsl` to native Metal Shading Language in `wt/native/host/victory/victory-gpu/src/metal/mvfg.rs` (all 7 compute passes: nearest-depth dilation + 17-tap edge disambiguation, atomic log-depth scatter, 7-level hole-filling motion pyramid, and bidirectional motion-compensated resolve with shadow/subtitle protection).
  - Extended `XH_GPU_FRAMEGEN` in `metal/framegen.rs` and `metal/present.rs` to support `metalfx` (Apple 2×), `mvfg2x` (`t = 1/2`), `mvfg3x` (`t = 1/3, 2/3`), and `mvfg4x` (`t = 1/4, 2/4, 3/4`) with ping-pong depth/motion capture, HUD-clean 4K Plane 1 compositing on every generated frame, and a multi-frame `xh-fg-pacer` queue (`VecDeque`) that drops stale intermediate frames if the next real frame arrives early.
- **Zero-Overhead FidelityFX RCAS Sharpening & Exposure EV**
  - Added 5-tap contrast-adaptive sharpening (`XH_GPU_SHARPEN`, `0.0–1.0`) and Exposure EV offset (`XH_GPU_EXPOSURE_EV`, `-2.0` to `+2.0`) directly inside `metal/present.rs::xh_present_plane` (applies to the 3D scene only, never the 4K HUD, with zero extra render pass).
- **Unified GPU Memory Budget Controller (`cardmem`)**
  - Ported `cardmem` (`Figures`, `target = budget - max(budget/16, 256 MiB)`, `reserve`, `Pressure::{Normal, High, Critical}`, 50 ms load hold, `scaled_idle_frames`, `spare_empty_heaps_per_bucket`) into `metal/budget.rs` with `XH_GPU_CARD_BUDGET_MB`.
  - Wired pressure-scaled idle purging and proactive LRU texture eviction (`evict_textures_under_pressure`) into `metal/stats.rs` and `metal/heaps.rs`.
- **Bounded Background Metal Object Reaper (`XH_GPU_REAPER`)**
  - Added an E-core background reaper thread (`xh-reaper`, `sync_channel(64)`) in `metal/exec.rs` that notifies `BEHIND_CHANGED` before dropping retired Metal buffers, textures, and heaps off the main submission/present path.
- **Capri.app SwiftUI Launcher Controls & Presets**
  - Updated `Launcher/Sources/CapriLauncher/Models/EnvCatalog.swift` and `Views/PlayHubView.swift` with UI controls for:
    - **Frame Gen** picker (`Off`, `MetalFX 2x`, `MVFG 2x`, `MVFG 3x`, `MVFG 4x`) and live Play-button badges (`• FG 2x`, `• MVFG 3x`, `• MVFG 4x`)
    - **RCAS Sharpening** (`XH_GPU_SHARPEN`) and **Exposure EV** (`XH_GPU_EXPOSURE_EV`) sliders
    - **GPU Card Budget (MB)** (`XH_GPU_CARD_BUDGET_MB`), **P-Core Load Boost** (`XH_GPU_PREWARM_BOOST`), **Background Metal Reaper** (`XH_GPU_REAPER`), and **Title GI** (`XH_TITLE_GI`)
  - Added **30+ FPS Mission Mode (RCAS + LARP MVFG 3x)** and **M4 16GB RT Fast (256x + RCAS + 2x FG)** presets.

### Changed & Improved
- **Persistent Shader Prewarmer (`drawn-pipelines.list`) Enabled by Default**
  - Updated `metal/drawn.rs::resolve_list_path` so unset or `XH_GPU_DRAWN_LIST=1` automatically resolves to `<XH_SHADER_METAL_CACHE>/drawn-pipelines.list` (`0` disables), and raised `XH_GPU_DRAWN_PREBUILD_MAX` default from `6,000` to `10,000`.
- **P-Core Loading Boost & Urgent Mission Shader Boost**
  - Added `XH_GPU_PREWARM_BOOST=1` (default on when `XH_QOS_SPLIT=1`) in `metal/pipeline.rs` to boost shader prewarm workers to P-cores during loading screens (`!world_started()`).
  - Flipped `XH_GPU_URGENT_BOOST` default to ON (when `XH_QOS_SPLIT=1`) so brand-new mid-mission shaders compile immediately on P-cores instead of E-cores.
- **Memory-Pressure-Aware Prebuild Pacing**
  - Ported `larpcity/larp`'s headroom pause (`drawn_commit_headroom_low`) into `metal/pipeline.rs::allow_prebuild_pop` and `metal/budget.rs`: once gameplay starts, background `drawn-pipelines.list` prebuilds pause automatically under `Pressure::Critical` and resume via `wake_workers()` when pressure drops.
- **Expanded Async Mission Shader Classification (`every_frame_name`)**
  - Expanded `metal/pipeline.rs::every_frame_name` (weapons, vehicles, foliage, water, glass, cloth, hair, eye, terrain, forward, transparent, gbuffer) to eliminate mid-mission main-thread shader compilation hitches while keeping `BAKES` and character decoration shaders strictly synchronous.
- **Empty `MTLHeap` Hysteresis**
  - Added 1-spare-empty-heap-per-bucket retention under `Pressure::Normal` (`0` spares under `High`/`Critical`) in `metal/textures.rs::trim_empty_heaps` (`select_empty_heaps_to_retire`) to prevent heap create/destroy thrashing.

### Fixed
- **Black Characters / Missing Shaders & Pipeline Queue Starvation**
  - Kept `XH_GPU_PREWARM_COMPUTE=0` and `XH_GPU_PIPELINE_ARCHIVE=0` by default (preventing ~600 unused `CS_RaytracingResolve*` variants from clogging `jobs.3`, overflowing `MTLBinaryArchive`, and starving character/material shaders).
- **Mid-Mission Stutters**
  - Eliminated main-thread first-draw shader stalls during gameplay (verified 100% cache hit rate `3900/3900` and `first_draw_made_on_the_replay=0` in `2026-12-07_19-30_lit-nort-512x_solar-falcon`).

### Verification
- **Unit & Metal GPU Tests (`victory-gpu`):** 22/22 passed on Apple M4 (`metal::mvfg`, `metal::framegen`, `metal::pipeline`, `metal::budget`, `metal::present`, `metal::drawn`, `metal::textures`), including real-GPU centroid verification for MetalFX 2× (`t = 0.5`) and LARP MVFG 3× (`t = 1/3, 2/3`).
- **Build & Codesign:** Rebuilt `arm64` `xhost` (`--profile fast`, zero Homebrew dylib dependencies) and `CapriLauncher` (`release`), packaged `Capri.app`, and verified with `codesign --verify --verbose`.
