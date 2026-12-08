//! xhost port: where the ported console layer meets `xenora_host`.
//!
//! On Windows VIctory is the whole runtime (loader, import binding, host
//! pass-through). Here `xenora_host` loads the title and serves the Windows
//! and C-runtime imports; this crate adds the console-only DLLs. This module
//! registers them, names the title, and hands `victory-gpu` the host hooks
//! it needs (it does not depend on `xenora_host` itself).

use std::path::Path;

use xenora_host::registry::Registry;

/// Registers every export of the modules kept on this host (`modules::all`)
/// under the name the title imports; `#n` exports as ordinals of each DLL
/// their module answers for. `GetProcAddress` on a host-implemented DLL
/// (the runtime stub's `xgameruntime.dll`) finds them by name the same way.
pub fn register(r: &mut Registry) {
    for module in crate::registry() {
        for export in &module.exports {
            match export.name.strip_prefix('#').and_then(|n| n.parse::<u32>().ok()) {
                Some(ordinal) => {
                    for dll in module.dlls.iter().filter(|d| !d.ends_with('*')) {
                        r.add_ordinal(dll, ordinal, export.address);
                    }
                }
                None => r.add(export.name, export.address),
            }
        }
    }
}

/// Names the title to the runtime before its code runs: its manifest
/// (`MicrosoftGame.config` beside the executable) and the folder behind
/// persistent local storage (`D:\`, see `xenora_host::paths`), and gives
/// the graphics side its hooks into the host.
pub fn start(game_exe: &Path) {
    let manifest = game_exe.with_file_name("MicrosoftGame.config");
    let mut title = match std::fs::read_to_string(&manifest) {
        Ok(text) => crate::runtime::Title::from_manifest(&text),
        Err(e) => {
            tracing::warn!(manifest = %manifest.display(), error = %e, "no title manifest: title id 0, no storage quota");
            crate::runtime::Title::default()
        }
    };
    title.storage = xenora_host::paths::state_dir().join("D");
    tracing::info!(id = format_args!("{:#x}", title.id), store_id = title.store_id, storage = %title.storage.display(), storage_mb = title.storage_bytes >> 20, "title");
    crate::runtime::set_title(title);
    if crate::modules::dstorage::cache_on() {
        let dir = std::env::var_os("XH_DSTORAGE_CACHE_DIR")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| xenora_host::paths::state_dir().join("dstorage-cache"));
        crate::modules::dstorage::use_cache(dir);
    }
    victory_gpu::null::use_event_setter(set_event);
    match console_from_registry() {
        Some(console) => {
            tracing::info!(console = console.name(), "console model (the registry service's ConsoleMode)");
            victory_gpu::console::set(console);
        }
        None => tracing::warn!(
            console = victory_gpu::console::current().name(),
            "the registry service does not answer ConsoleMode as a known model; the runtime keeps its default"
        ),
    }
}

/// The console model the title's own code will read: the `ConsoleMode`
/// value the host's registry service answers with (read from the service's
/// own source, `sys_misc::console_mode`, which the registry query returns
/// verbatim), so that the runtime's answers (memory sizes, display mode,
/// device form) are of the same console.
fn console_from_registry() -> Option<victory_gpu::console::Console> {
    use victory_gpu::console::Console;
    match xenora_host::services::sys_misc::console_mode() {
        0x64 => Some(Console::SeriesX),
        0x60 => Some(Console::SeriesS),
        _ => None,
    }
}

/// A fence's event: the title's handle, set as the title's own `SetEvent`
/// would.
fn set_event(event: usize) {
    // SAFETY: a plain call on a handle value; an invalid one fails.
    if unsafe { xenora_host::services::sync::SetEvent(event as u64) } == 0 {
        tracing::warn!(event = format_args!("{event:#x}"), "a fence's event could not be set");
    }
}

/// A host service by the name the title would import it under.
pub(crate) fn service(name: &str) -> Option<usize> {
    xenora_host::registry::lookup(name)
}

/// Makes the calling thread one that may run title code (callbacks) and use
/// the title's handles: threads this crate starts itself are not the
/// runtime's, and title code reads its thread block through `gs`.
pub(crate) fn title_thread() {
    if xenora_host::teb::current().is_null() {
        // SAFETY: once per thread, before any title code runs on it.
        unsafe { xenora_host::teb::setup_thread() };
    }
}

#[cfg(test)]
mod tests {
    /// What the title's runtime stub looks up by name after loading
    /// `xgameruntime.dll`, and the ordinal import of `GameInput.dll`, are
    /// among the exports `register` hands to the host's registry.
    #[test]
    fn the_runtime_stubs_lookups_are_registered() {
        let exports = |dll: &str| -> Vec<&'static str> {
            crate::registry().iter().filter(|m| m.serves(dll)).flat_map(|m| m.exports.iter().map(|e| e.name)).collect()
        };
        let runtime = exports("xgameruntime.dll");
        for name in ["QueryApiImpl", "InitializeApiImpl", "InitializeApiImplEx", "InitializeApiImplEx2", "UninitializeApiImpl", "XErrorReport"] {
            assert!(runtime.contains(&name), "{name}");
        }
        assert!(exports("gameinput.dll").contains(&"#1"));
        assert!(exports("xcrdapi.dll").contains(&"DStorageGetFactory"));
        assert!(exports("d3d12_xs.dll").contains(&"D3D12XboxCreateDevice"));
        // Nothing the host's own services answer for is registered from here.
        for dll in ["kernel32.dll", "xmem.dll", "ws2_32.dll", "ucrtbase.dll"] {
            assert!(exports(dll).is_empty(), "{dll}");
        }
        let mut registry = xenora_host::registry::Registry::default();
        super::register(&mut registry);
        assert!(registry.len() >= 30);
    }
}
