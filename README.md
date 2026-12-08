# MetalVI (Capri)

**An experimental Apple Silicon launcher and native Metal runtime, based on Capri.**

![Platform: macOS](https://img.shields.io/badge/platform-macOS-000000?logo=apple)
![Architecture: ARM64](https://img.shields.io/badge/architecture-Apple%20Silicon-blue)
![Renderer: Metal](https://img.shields.io/badge/renderer-Metal-7b4de1)
![Status: Experimental](https://img.shields.io/badge/status-experimental-orange)

MetalVI (Capri) combines a SwiftUI launcher with the Capri native runtime. It provides a single place to configure a session, prepare shaders, launch the runtime, adjust controls, and collect diagnostics. It runs natively on Apple Silicon using Metal.

> **Compatibility:** Some game scenes have been reported playable by the project owner, but compatibility and image correctness are not guaranteed. The current build has not been verified through a full gameplay session. Expect unfinished features, visual issues, crashes, and performance variation.

## Performance

The project owner reports visually observed runs of approximately **20–25 FPS, sometimes approaching 30 FPS, on an M4 Air with 16 GB**, and around **30 FPS on an M5 in a boat scene**. These are anecdotal observations of earlier runs, not independently reproduced benchmarks or guarantees for this build. FPS varies with the scene, resolution, settings, shader cache, system load, and thermals.

For useful comparisons, record the device and memory, macOS version, build revision, resolution and preset, scene, measurement method, repeated samples, and power/thermal conditions. Verify image quality and frame pacing as well as average FPS.

## How it works

- **Launcher:** Configure the game folder, runtime settings, controls, and diagnostics in a SwiftUI interface.
- **Runtime:** The native ARM64 host executes the supported guest workload and translates graphics work to Metal.
- **Shader preparation:** The launcher can run a warm-up pass and maintain a local shader cache to reduce compilation during later sessions. Results depend on the workload and cache state.
- **Diagnostics:** Collect logs and configuration details to help investigate crashes and performance problems.

The application targets Apple Silicon and Metal; it does not use Rosetta, Vulkan/MoltenVK, Wine, CrossOver, or OpenGL fallback rendering.

## Requirements and setup

- Apple Silicon Mac running macOS 15 or later.
- A compatible, legally accessible game dump in the format expected by the launcher. No game content is included.
- For building: Swift 6, Rust with the `aarch64-apple-darwin` target, Xcode or command-line tools, and the FEXCore dependency described below.

Open **MetalVI (Capri)**, select the dump folder, review the settings, and follow the launcher prompts. Shader preparation is optional and can take time. The current Capri-based source uses `~/Library/Application Support/Capri` by default; it does **not** automatically migrate an existing MetalVI data folder.

## Build from source

Build the launcher:

```sh
cd Launcher
swift build -c release --arch arm64
cd ..
```

Build the native runtime with a compatible FEXCore source/build tree at `$FEX_SPIKE_DIR` (see `wt/native/host/fexbridge/build-fexcore.sh` for the pinned revision and setup), then package the app:

```sh
cd wt/native/host
FEX_SPIKE_DIR=/path/to/fexcore cargo build --locked --release --target aarch64-apple-darwin -p xhost
cd ../../..
XH_BIN="$PWD/wt/native/host/target/aarch64-apple-darwin/release/xhost" ./Launcher/build_app.sh
```

The packaging script creates `MetalVI (Capri).app`, replaces an existing bundle at that path, and ad-hoc signs it. An ad-hoc signature is not Apple notarization. The shader converter and precompiled Metal kernels are bundled only when present in the locations expected by the script; check the packaging output for what was included.

## Project layout

| Path | Purpose |
| --- | --- |
| `Launcher/` | SwiftUI app, configuration, shader warm-up, and diagnostic collection |
| `wt/native/host/` | ARM64 host runtime, Metal backend, and shader translation |
| `wt/native/` | Runtime source, documentation, tests, and notices |
| `analysis/` | Supporting shader assets and development material |
| `play.sh`, `play_presets.sh` | Runtime launch and preset helpers |

## Verification and contributions

See [`wt/native/README.md`](wt/native/README.md) and [`wt/native/AGENTS.md`](wt/native/AGENTS.md) for build requirements and project checks. Report exactly what was tested and what was skipped. A successful build or synthetic benchmark does not establish game compatibility, visual correctness, or gameplay FPS.

## Attribution and licensing

This branch is based on [Capri](https://codeberg.org/mathiash98/Capri), revision `5e82d4dcaab4e3b97d9445454522d495ef0e45d38f4441b7748f954e400f555b`, with MetalVI branding adjustments. The original Capri author wrote: “I will no longer work on this project due to personal reasons. Feel free to copy and modify.”

The inherited native runtime includes Xenora and other third-party material. Preserve the applicable notices in [`wt/native/LICENSE`](wt/native/LICENSE), [`wt/native/THIRD_PARTY_NOTICES.md`](wt/native/THIRD_PARTY_NOTICES.md), and component license files. The [runtime license review](wt/native/docs/licenses.md) records unresolved binary redistribution questions; review applicable terms before sharing packaged builds.
