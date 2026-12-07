# MetalVI

**Native Apple Silicon runtime research and Metal graphics tooling.**

MetalVI is an experimental macOS launcher and ARM64 runtime for investigating translated graphics workloads, shader compilation, resource handling, and game-session diagnostics. The launcher configures the runtime, manages shader warm-up and settings, and packages logs for review.

> **Status:** Experimental. Visual correctness, compatibility, and performance vary by scene, shader, and configuration. A shader compiling is not proof that it renders correctly. The project does not claim general game compatibility or visual completeness.

## Reported performance

The project owner reports visually observed runs in the **20–30 FPS** range on 16 GB Macs, including roughly **20–25 FPS and sometimes near 30 FPS on an M4 Air**, and around **30 FPS on an M5 in a boat scene**. These are developer-observed results; logs and exact measurement conditions are not yet published, and the figures have not been independently reproduced. FPS depends on scene, output resolution, shader cache, pacing, power, and thermal state.

Earlier checked-in run notes report lower results for some M4 Air presets. Those were different scenes/settings and are not controlled comparisons. Reproducible benchmarks should record the device and memory, OS/build, preset and resolution, scene/movement, measurement method, repeated samples, and power/thermal state.

## Repository layout

- `Launcher/` — SwiftUI macOS application, settings, data migration, shader warm-up, and diagnostic collection.
- `wt/native/` — Rust runtime, Metal backend, shader/texture paths, fixtures, and verification scripts.
- `analysis/` — local development material and captures; review privacy and licensing before redistribution.
- `play.sh`, `play_presets.sh` — local runtime configuration helpers.

The application targets native Apple Silicon and Metal. It does not use Rosetta, Vulkan/MoltenVK, Wine, CrossOver, or OpenGL fallback rendering.

## Build

Launcher builds require macOS 15 or later, Swift 6, and a native ARM64 environment. The runtime requires the Rust and Xcode/Metal toolchains listed in [`wt/native/docs/progress.md`](wt/native/docs/progress.md).

```sh
cd Launcher
swift build -c release --arch arm64
```

After building the native runtime and required resources, package the standalone launcher with:

```sh
./Launcher/build_app.sh
```

See [`wt/native/README.md`](wt/native/README.md) and [`wt/native/AGENTS.md`](wt/native/AGENTS.md) for runtime scope and engineering checks.

## Correctness-first verification

Prefer pixel comparisons with independent expected results over visual impressions alone. Run the documented Rust format, lint, workspace, fixture, and Metal tests on native Apple Silicon. A GPU test that skips because Metal is unavailable is not a GPU pass. The current synthetic benchmark corpus does not measure game-scene FPS.

For performance changes, compare repeated runs with the same device, build, workload, settings, and power conditions, and verify image correctness and memory behavior alongside timing.

## Data migration

MetalVI uses `~/Library/Application Support/MetalVI` for settings, saves, shader cache, and warm-up data. On first launch, data from the previous `~/Library/Application Support/Capri` folder is copied only when the corresponding MetalVI item does not already exist. Original data is retained, and configured external data folders remain supported.

## Contributing and attribution

Keep changes focused, add regression tests, and report exactly what ran, failed, or was skipped. Do not claim a scene is fixed or visually complete without an image-based check for the affected path.

MetalVI includes inherited runtime sources and retains their licenses and third-party notices. See [`DERIVATION.md`](DERIVATION.md), [`wt/native/LICENSE`](wt/native/LICENSE), [`wt/native/THIRD_PARTY_NOTICES.md`](wt/native/THIRD_PARTY_NOTICES.md), and [`wt/native/CONTRIBUTING.md`](wt/native/CONTRIBUTING.md). The repository snapshot does not claim sole authorship of inherited code. The inherited redistribution review records unresolved questions about packaged binaries; see [`wt/native/docs/licenses.md`](wt/native/docs/licenses.md) before distributing builds.
