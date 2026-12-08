//! `d3d12_xs.dll`: virtual memory setup, device creation, root signature
//! serialization. The device and everything it creates live in
//! `victory-gpu`.

use std::ffi::c_void;

use victory_gpu::device;
use victory_gpu::object::{HRESULT, Iid, Object};

use crate::{HleExport, HleModule};

/// Device creation; first hands the device the title's general allocator
/// (`XMemAlloc`, which honours the title's hooks) for resource memory.
#[xh_guest::guest]
extern "win64" fn create_device(
    adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    #[cfg(windows)]
    {
        victory_gpu::resource::use_allocator(super::xmem::XMemAlloc, super::xmem::XMemFree);
        victory_gpu::resource::use_page_mapper(super::xmem::map_alias);
        victory_gpu::resource::use_many_page_mapper(super::xmem::map_aliases);
        victory_gpu::on_failure(host_gpu_failed);
    }
    #[cfg(not(windows))]
    use_host_allocator();
    device::create(adapter, parameters, iid, out)
}

/// xhost: `xmem.dll` is `xenora_host`'s memory service there; the device
/// gets the same two functions the title imports, by name, and the
/// service's page aliasing for the queues' `CopyPageMappingsBatchX`.
#[cfg(not(windows))]
fn use_host_allocator() {
    victory_gpu::resource::use_page_mapper(host_map_alias);
    victory_gpu::resource::use_many_page_mapper(host_map_aliases);
    use victory_gpu::resource::{AllocRoutine, FreeRoutine};
    match (
        crate::xhost::service("XMemAlloc"),
        crate::xhost::service("XMemFree"),
    ) {
        (Some(alloc), Some(free)) => {
            // SAFETY: both are guest-convention functions with the
            // documented signatures (`XMemAlloc(size, attributes)`,
            // `XMemFree(address, attributes)`).
            let (alloc, free) = unsafe {
                (
                    std::mem::transmute::<usize, AllocRoutine>(alloc),
                    std::mem::transmute::<usize, FreeRoutine>(free),
                )
            };
            victory_gpu::resource::use_allocator(alloc, free);
        }
        _ => tracing::warn!(
            "no XMemAlloc/XMemFree service: committed resources come from our own allocator, not the title's hooks"
        ),
    }
}

/// The physical pages shown at `[from, from + len)` shown at `to` as well
/// (`from` 0 unmaps `to`): `xenora_host`'s page aliasing, in 64 KiB pages.
#[cfg(not(windows))]
fn host_map_alias(to: u64, from: u64, len: u64) -> bool {
    use xenora_host::services::memory::phys;
    match phys::alias(to as usize, from as usize, len as usize) {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!(
                to = format_args!("{to:#x}"),
                from = format_args!("{from:#x}"),
                len,
                error,
                "a page mapping was refused"
            );
            false
        }
    }
}

/// [`host_map_alias`] of many ranges, in order (all attempted).
#[cfg(not(windows))]
fn host_map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    ranges.iter().fold(true, |ok, &(to, from, len)| {
        host_map_alias(to, from, len) && ok
    })
}

/// A host GPU failure ends the run like a crash: reported to the crash log,
/// then the process ends as the console ends a title.
#[cfg(windows)]
fn host_gpu_failed(what: &str) -> ! {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    victory_loader::log_crash(&format!("VIctory: host GPU failure: {what}"));
    const DXGI_ERROR_DEVICE_REMOVED: u32 = 0x887A_0005;
    // SAFETY: ends our own process.
    unsafe { TerminateProcess(GetCurrentProcess(), DXGI_ERROR_DEVICE_REMOVED) };
    unreachable!("the process has ended")
}

/// Translates `container` into the cache ([`use_shader_cache`]) ahead of
/// any run: whether it was there already, or why it does not translate.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    #[cfg(windows)]
    {
        victory_gpu::shader_cache::precompile(container)
    }
    #[cfg(not(windows))]
    {
        let _ = container;
        Err("no host".into())
    }
}

/// The fork's offline warm-up (`victory translate --warm`), by
/// [`precompile`]: whether it was translated now.
pub fn warm_shader(container: &[u8]) -> Result<bool, String> {
    #[cfg(windows)]
    {
        victory_gpu::shader_cache::precompile(container).map(|was_there| !was_there)
    }
    #[cfg(not(windows))]
    {
        let _ = container;
        Err("no shader cache on this host".into())
    }
}

/// Keeps the host's translations of the title's shaders in `dir` (a
/// folder of the cache) across runs, and its compiled pipelines beside it
/// (`pipelines`).
pub fn use_shader_cache(dir: std::path::PathBuf) {
    #[cfg(windows)]
    {
        victory_gpu::pipeline::use_pipeline_cache(dir.with_file_name("pipelines"));
        victory_gpu::shader_cache::use_shader_cache(dir);
    }
    #[cfg(not(windows))]
    let _ = dir;
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "d3d12x",
        dlls: &["d3d12_xs.dll"],
        exports: vec![
            HleExport {
                name: "D3D12ConfigureVirtualMemoryX",
                address: xh_guest::addr!(device::configure_virtual_memory),
            },
            HleExport {
                name: "D3D12XboxCreateDevice",
                address: xh_guest::addr!(create_device),
            },
            HleExport {
                name: "D3D12SerializeRootSignature",
                address: xh_guest::addr!(victory_gpu::root::serialize),
            },
            HleExport {
                name: "D3D12SerializeVersionedRootSignature",
                address: xh_guest::addr!(victory_gpu::root::serialize_versioned),
            },
            // The AMD upscaler's (Series S).
            HleExport {
                name: "D3D12CreateRootSignatureDeserializer",
                address: xh_guest::addr!(victory_gpu::root::create_deserializer),
            },
            // A data import: the title reads the id at this address.
            HleExport {
                name: "IID_ID3D12Device",
                address: (&raw const device::IID) as usize,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HleResolver, HostPolicy};
    use victory_loader::ImportResolver;
    use victory_loader::Resolution;
    use victory_pe::ImportSymbol;

    #[test]
    fn the_interface_id_import_is_bound_to_data() {
        let symbol = ImportSymbol::Name {
            hint: 0,
            name: "IID_ID3D12Device".into(),
        };
        let r = HleResolver::new(HostPolicy::none());
        let Resolution::Found { address, .. } = r.resolve("d3d12_xs.dll", &symbol) else {
            panic!("not bound");
        };
        // SAFETY: the address is our static id.
        assert_eq!(unsafe { *(address as *const [u8; 16]) }, device::IID);
    }
}
