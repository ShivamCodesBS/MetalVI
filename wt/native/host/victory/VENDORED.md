Vendored from https://github.com/avatarmanz/VIctory-7900XTX at commit
e2a28ec70632f5112be085abfa7d0a557b25e8d8 (2026-11-25), license GPL-3.0-or-later
(see LICENSE). Local changes port these crates from Windows to the macOS host
in this directory's parent. `victory-loader/src/console_insn*.rs` are reported
by their own header to derive from GPL-2.0-only code: do not use or adapt them.
`victory-formats/src/bcpack-tables.bin` is outside the repository licence.

## Local changes (xhost port)

The crates link into `xhost` (`host/xhost`) on `x86_64-apple-darwin`; `core`, `pe`,
`formats`, `pipeline`, `game` and `shader` are unchanged.

- **Guest convention**: every `extern "system"` in `victory-hle` and `victory-gpu` is
  spelled `extern "win64"` (the same thing on Windows x64, and the guest's convention
  here), including method tables and the callback types titles pass.
- **victory-gpu**: `null.rs` is the explicit "no host backend" mode and documents the
  seam for a Metal backend; fences set title events through `null::use_event_setter`;
  `root/serialize.rs` serializes root signatures natively (DXBC container, `RTS0`
  part) where no host `d3d12.dll` exists; the write-watch entry points are no-ops
  there.
- **victory-gpu, Metal backend** (`src/metal/`, `src/list/metal.rs`,
  `examples/metal_probe.rs`; macOS only, `XH_GPU=null` turns it off): plugs into that
  seam with `#[cfg(target_os = "macos")]` arms beside the Windows ones in
  `resource.rs` (creation and release), `list.rs` (every method records into the
  list), `queue.rs` (`execute`, `present`), `pipeline.rs` and `root.rs` (portable
  descriptions and the root signature layout), `null.rs` (the runtime's writes of
  title memory mark uploaded textures stale). It runs clears, copies, read-backs,
  bottom-of-pipe writes and presentation; draws are recorded with their whole state
  and skipped, because nothing translates the title's shaders for Metal yet
  (`metal/shader.rs`).
- **victory-hle**: `xhost.rs` registers the kept modules into
  `xenora_host::registry::Registry`, names the title and wires the GPU hooks.
  Kept: `xgameruntime`, `xasync`, `xuser`, `xgame`, `xgamesave`, `xstore`, `xpackage`,
  `xnetworking`, `xsystem` (runtime objects only), `xgameui`, `speech`, `storage`,
  `display`, `gameinput`, `d3d12x`, `xg`, `audio`, `dsp`, `apu`, `dstorage`.
  Windows-only (xenora-host's services answer instead): `kernel`, `files`, `net`,
  `media`, `lifecycle`, `xmem`, `rpcrt4`, the registry part of `xsystem`.
  `dstorage` reads with `pread` and writes page destinations through
  `xenora_host::services::memory::phys`; `apu` uses the title's events through
  `host/winshim`; threads this crate starts that run title callbacks call
  `title_thread()` first.
- **victory-loader**: only `resolve`, `prepare` and `publish` build off Windows (the
  loader is `xenora_host::module`). `console_insn*.rs` are not used.
