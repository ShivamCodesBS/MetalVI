<div align="center">

<img src="Launcher/Assets/CapriLogo.png" alt="Capri launcher artwork used by the MetalVI (Capri) source build" width="112" />

# MetalVI (Capri)

**An Apple Silicon Metal runtime and macOS launcher — with its limits in plain view.**

[![Source branch](https://img.shields.io/badge/source-v0.3.1-2563eb)](https://github.com/ShivamCodesBS/MetalVI/tree/v0.3.1)
[![Platform](https://img.shields.io/badge/platform-macOS%2015%2B%20%7C%20Apple%20Silicon-111827)](#build-from-source)
[![Open issues](https://img.shields.io/github/issues/ShivamCodesBS/MetalVI?label=open%20issues)](https://github.com/ShivamCodesBS/MetalVI/issues)

[Build](#build-from-source) · [Architecture](#how-the-pieces-connect) · [Progress](#progress--evidence) · [Known issues](#known-issues) · [Licensing](#licensing--attribution)

</div>

> [!IMPORTANT]
> **Naming in this source snapshot:** MetalVI (Capri) is the name of this repository's current source project. The supplied v0.3.1 source still names its Swift package `CapriLauncher` and builds **`Capri.app`** via `build_capri.sh`; it has **not** been renamed to a `MetalVI.app` executable. The [published v0.3.1 app](https://github.com/ShivamCodesBS/MetalVI/releases/tag/v0.3.1) was reported to retain a prologue crash/hang. This branch does not claim to fix it.

## At a glance

| 🖥️ Host | 🎮 Front end | ⚙️ Runtime | 🧪 Evidence |
|:--|:--|:--|:--|
| Native Apple Silicon, macOS 15+ | SwiftUI launcher, settings, controls, run collection | Rust `xhost` with native Metal graphics components | Build/test evidence is **not** proof of reliable commercial gameplay |

## How the pieces connect

```text
                       MetalVI (Capri) source tree
┌───────────────────────────────────────────────────────────┐
│ Capri.app — SwiftUI launcher built from Launcher/         │
│   Play / Settings / Collect Data / Controls               │
└─────────────────────────────┬─────────────────────────────┘
                              │ launch settings + run logs
                              ▼
┌───────────────────────────────────────────────────────────┐
│ xhost — Rust runtime in wt/native/host/                    │
│   guest execution → shader translation → native Metal     │
└─────────────────────────────┬─────────────────────────────┘
                              │ bundled kernels and assets
                              ▼
                  analysis/shaders/ + Metal GPU
```

This diagram describes source components, **not** a verified end-to-end compatibility guarantee. The independent [native research progress record](wt/native/docs/progress.md) explicitly limits its accepted evidence to synthetic programs and shaders and does not certify commercial game execution.

## Build from source

**Prerequisites:** an Apple Silicon Mac running macOS 15 or later; Xcode or its command-line tools (`swift`, `codesign`, `iconutil`); Rust with the `aarch64-apple-darwin` target. If installed at `/usr/local/lib/libmetalirconverter.dylib`, Apple's Metal Shader Converter library is embedded by the packaging script. Review its distribution terms separately.

```bash
# From the repository root: build the runtime, launcher, and signed Capri.app
bash build_capri.sh

# Optional: choose the release Rust profile and create an archive
bash build_capri.sh --profile release --zip

# Inspect all build flags before choosing an output location
bash build_capri.sh --help
```

The ZIP records build scripts without executable file permissions, so invoke them with `bash` as shown above. The script outputs `Capri.app` at the repository root. `--out <path>` copies it elsewhere; `--install` replaces `/Applications/Capri.app`, so **inspect the destination first**. Building is not an endorsement to redistribute: inspect the [native redistribution review](wt/native/docs/licenses.md#runtime-redistribution-review) before sharing a packaged binary. The source ZIP and the published release asset are distinct artifacts; check the release's provenance rather than assuming a local build has the same binary.

### Repository map

| Path | What lives there |
|:--|:--|
| [`Launcher/`](Launcher/) | SwiftUI `CapriLauncher`, packaging script, artwork |
| [`wt/native/host/`](wt/native/host/) | Rust `xhost` and graphics/runtime crates |
| [`wt/native/docs/`](wt/native/docs/) | Research scope, test evidence, licensing review |
| [`analysis/shaders/`](analysis/shaders/) | Shader inputs and Metal kernel assets |
| [`build_capri.sh`](build_capri.sh) | End-to-end local build and signature check |
| [`CHANGELOG.md`](CHANGELOG.md) | Source snapshot's change history |

## Progress & evidence

**Progress is a measured scope, not a percentage of a game completed.** The native project maintains its own [feature registry and reproducible commands](wt/native/docs/progress.md). Its graphic below counts reviewed synthetic instruction forms and milestones; it does **not** measure gameplay compatibility, crash-free sessions, or native FPS.

<div align="center">
<img src="wt/native/docs/assets/xenora-progress.svg" alt="Native research fixture progress: decoded instruction forms, accepted Metal forms, and synthetic guest milestones; not game compatibility" width="530" />
</div>

| Area | Status for this branch | What remains to establish |
|:--|:--|:--|
| Supplied v0.3.1 source | Imported as the working baseline | File identity and build results are reported separately from gameplay |
| Launcher + runtime | Present in source | A successful local build does not validate arbitrary Macs or scenes |
| Native research fixtures | Documented in the [native progress record](wt/native/docs/progress.md) | Broader translation, resource binding, synchronization, independent review |
| Commercial gameplay | **Not independently verified here** | Reproducible runs, diagnostics, fixes and matched real-game measurements |

> [!NOTE]
> Frame-generation or displayed FPS must never be conflated with **native rendering FPS**. Shader compilation, synthetic tests, and a signed bundle cannot establish a native-FPS improvement. See the [issue tracker](https://github.com/ShivamCodesBS/MetalVI/issues) for run-specific reports.

## Known issues

These links track **reports**, not confirmed root causes or completed fixes. Investigate them one at a time against this baseline, using redacted run evidence and regression tests.

| Issue | Reported observation | Current assessment |
|:--|:--|:--|
| [#2 — Run diagnostics](https://github.com/ShivamCodesBS/MetalVI/issues/2) | Need bounded, run-specific shader, pipeline, timing and crash context | Open; collector work requires tests and privacy/size bounds |
| [#3 — Host SIGSEGV](https://github.com/ShivamCodesBS/MetalVI/issues/3) | Repeated fault near 57 seconds on the reporter's M4 Pro | Open; cause not established |
| [#4 — Low native FPS](https://github.com/ShivamCodesBS/MetalVI/issues/4) | Around 8 native FPS reported on an M2 Pro across three runs | Open; no matched before/after fix |
| [#5 — Prologue camera turn](https://github.com/ShivamCodesBS/MetalVI/issues/5) | Crash or hang when turning toward room interior on an M3 Pro | Open; reported still present in v0.3.1 |

When filing a report, include the **exact app and runtime build identity**, Mac model, macOS version, settings, reproduction steps, and bounded per-run logs. Do not attach game files, entire shader caches, personal paths, or secrets. Distinguish native FPS from interpolated/displayed FPS.

## Licensing & attribution

This repository carries inherited Capri and native Xenora sources. Preserve their notices and inspect the [native project license](wt/native/LICENSE), [third-party notices](wt/native/THIRD_PARTY_NOTICES.md), [component license review](wt/native/docs/licenses.md), and [the native license directory](wt/native/licenses/). The native redistribution review lists unresolved questions; this README does not grant binary release clearance or claim sole authorship of inherited code.
