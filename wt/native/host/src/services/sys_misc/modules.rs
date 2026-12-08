//! GetModuleHandle*, LoadLibrary*, GetProcAddress, FreeLibrary.

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex};

use super::{ERROR_INVALID_PARAMETER, log_once};
use crate::module::{self, Sym};
use crate::registry::Registry;
use crate::teb::set_last_error;
use crate::util::{cstr, wstr};
use crate::{cpu, registry, thunk};

const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_PROC_NOT_FOUND: u32 = 127;
const FROM_ADDRESS: u32 = 4;

const HOST_DLLS: &[&str] = &[
    "kernel32.dll",
    "kernelbase.dll",
    "ntdll.dll",
    "advapi32.dll",
    "user32.dll",
    "ucrtbase.dll",
    "ole32.dll",
    "combase.dll",
    "bcrypt.dll",
    "ws2_32.dll",
    "winhttp.dll",
    "xgameruntime.dll",
    "d3d12_xs.dll",
    "xg_xs.dll",
    "xmem.dll",
    "gameinput.dll",
    "xaudio2_9.dll",
    "acphal.dll",
    "xapu.dll",
    "chad.dll",
    "xcrdapi.dll",
    "mfplat.dll",
    "mfreadwrite.dll",
    // The title loads both optionally (game+0x55e8858): MiniDumpWriteDump from dbghelp and
    // UuidCreate from rpcrt4 are looked up with GetProcAddress and each is skipped when
    // the module or the function is missing. Present as host modules; whatever the host
    // does not implement misses (NULL, logged).
    "dbghelp.dll",
    "rpcrt4.dll",
];

#[derive(Default)]
struct Pseudo {
    by_name: HashMap<String, usize>,
    by_addr: HashMap<usize, String>,
}
static PSEUDO: LazyLock<Mutex<Pseudo>> = LazyLock::new(Default::default);
static ATTACHED: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(Default::default);

/// Is this (already normalized) DLL name implemented by the host?
pub fn is_host_dll(norm: &str) -> bool {
    HOST_DLLS.contains(&norm) || norm.starts_with("api-ms-win-") || norm.starts_with("ext-ms-win-")
}

/// Stable pseudo-HMODULE for a host-implemented DLL (a unique non-NULL pointer to a zeroed block).
fn pseudo_handle(norm: &str) -> usize {
    let mut p = PSEUDO.lock().unwrap();
    if let Some(h) = p.by_name.get(norm) {
        return *h;
    }
    let h = unsafe { libc::calloc(1, 64) } as usize;
    p.by_name.insert(norm.to_string(), h);
    p.by_addr.insert(h, norm.to_string());
    h
}

/// Normalized DLL name for a pseudo-HMODULE handed out by this module.
pub fn host_module_name(h: usize) -> Option<String> {
    PSEUDO.lock().unwrap().by_addr.get(&h).cloned()
}

fn get_module_handle(name: Option<&str>) -> usize {
    let Some(name) = name else {
        return match module::main_module() {
            Some(m) => m.base,
            None => {
                set_last_error(ERROR_MOD_NOT_FOUND);
                0
            }
        };
    };
    let norm = module::normalize(name);
    if let Some(m) = module::find(&norm) {
        return m.base;
    }
    if is_host_dll(&norm) {
        return pseudo_handle(&norm);
    }
    set_last_error(ERROR_MOD_NOT_FOUND);
    0
}

fn load_library(name: &str) -> usize {
    let norm = module::normalize(name);
    let existed = module::find(&norm).is_some();
    if let Some(m) = module::load_bundled(&norm) {
        if !existed && m.is_dll && m.entry != 0 && ATTACHED.lock().unwrap().insert(m.base) {
            // The loader does not run DllMain for late loads.
            unsafe { cpu::call3(m.entry, m.base as u64, 1, 0) };
        }
        log_once(&format!("ll:{norm}"), || {
            format!("[xhost] LoadLibrary {name} -> guest module {:#x}", m.base)
        });
        return m.base;
    }
    if is_host_dll(&norm) {
        let h = pseudo_handle(&norm);
        log_once(&format!("ll:{norm}"), || {
            format!("[xhost] LoadLibrary {name} -> host module {h:#x}")
        });
        return h;
    }
    log_once(&format!("ll:{norm}"), || {
        format!("[xhost] LoadLibrary {name} -> NOT FOUND")
    });
    set_last_error(ERROR_MOD_NOT_FOUND);
    0
}

fn stub_wanted(dll: &str) -> bool {
    dll == "xgameruntime.dll" || std::env::var_os("XH_GPA_STUB").is_some()
}

fn miss(dll: &str, label: &str) -> usize {
    if stub_wanted(dll) {
        return thunk::unimplemented(dll, label);
    }
    log_once(&format!("gpa:{dll}!{label}"), || {
        format!("[xhost] GetProcAddress miss {dll}!{label}")
    });
    set_last_error(ERROR_PROC_NOT_FOUND);
    0
}

fn get_proc_address(h: usize, sym: Sym) -> usize {
    if h == 0 {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return 0;
    }
    let label = sym.label();
    if let Some(m) = module::all().into_iter().find(|m| m.base == h) {
        return match m.export(&sym) {
            Some(Ok(a)) => thunk::traced(&m.name, &label, a),
            Some(Err(fwd)) => match fwd.split_once('.') {
                Some((fdll, fname)) => {
                    let fsym = match fname.strip_prefix('#').and_then(|o| o.parse().ok()) {
                        Some(o) => Sym::Ordinal(o),
                        None => Sym::Name(fname.to_string()),
                    };
                    module::resolve(fdll, &fsym)
                }
                None => miss(&m.name, &label),
            },
            None => miss(&m.name, &label),
        };
    }
    if let Some(dll) = host_module_name(h) {
        let a = match &sym {
            Sym::Name(n) => registry::lookup(n),
            Sym::Ordinal(o) => registry::lookup_ordinal(&dll, *o),
        };
        return match a {
            Some(a) => thunk::traced(&dll, &label, a),
            None => miss(&dll, &label),
        };
    }
    set_last_error(ERROR_MOD_NOT_FOUND);
    0
}

unsafe fn opt_w(p: *const u16) -> Option<String> {
    if p.is_null() { None } else { Some(wstr(p)) }
}
unsafe fn opt_a(p: *const u8) -> Option<String> {
    if p.is_null() { None } else { Some(cstr(p)) }
}

guest_fn! { fn GetModuleHandleW(name: *const u16) -> usize { get_module_handle(opt_w(name).as_deref()) } }
guest_fn! { fn GetModuleHandleA(name: *const u8) -> usize { get_module_handle(opt_a(name).as_deref()) } }

guest_fn! {
    fn GetModuleHandleExW(flags: u32, name: *const u16, out: *mut usize) -> i32 {
        if out.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        out.write_unaligned(0);
        let h = if flags & FROM_ADDRESS != 0 {
            match module::find_by_addr(name as usize) {
                Some(m) => m.base,
                None => {
                    set_last_error(ERROR_MOD_NOT_FOUND);
                    0
                }
            }
        } else {
            get_module_handle(opt_w(name).as_deref())
        };
        out.write_unaligned(h);
        (h != 0) as i32
    }
}

guest_fn! { fn LoadLibraryW(name: *const u16) -> usize {
    if name.is_null() { set_last_error(ERROR_INVALID_PARAMETER); return 0; }
    load_library(&wstr(name))
} }
guest_fn! { fn LoadLibraryA(name: *const u8) -> usize {
    if name.is_null() { set_last_error(ERROR_INVALID_PARAMETER); return 0; }
    load_library(&cstr(name))
} }
guest_fn! { fn LoadLibraryExW(name: *const u16, _file: usize, _flags: u32) -> usize {
    if name.is_null() { set_last_error(ERROR_INVALID_PARAMETER); return 0; }
    load_library(&wstr(name))
} }
guest_fn! { fn LoadLibraryExA(name: *const u8, _file: usize, _flags: u32) -> usize {
    if name.is_null() { set_last_error(ERROR_INVALID_PARAMETER); return 0; }
    load_library(&cstr(name))
} }

guest_fn! { fn FreeLibrary(_h: usize) -> i32 { 1 } }

guest_fn! {
    fn GetProcAddress(h: usize, name: *const u8) -> usize {
        if (name as usize) < 0x10000 {
            if name.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            return get_proc_address(h, Sym::Ordinal(name as usize as u32));
        }
        get_proc_address(h, Sym::Name(cstr(name)))
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        GetModuleHandleW,
        GetModuleHandleA,
        GetModuleHandleExW,
        LoadLibraryW,
        LoadLibraryA,
        LoadLibraryExW,
        LoadLibraryExA,
        FreeLibrary,
        GetProcAddress
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::cstr;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn pseudo_handles_stable_and_distinct() {
        unsafe {
            crate::teb::setup_thread();
            let a = LoadLibraryW(w("KERNEL32.dll").as_ptr());
            let b = LoadLibraryW(w("kernel32").as_ptr());
            let c = LoadLibraryW(w("C:\\x\\ntdll.dll").as_ptr());
            let d = LoadLibraryW(w("api-ms-win-core-foo-l1-1-0.dll").as_ptr());
            assert_ne!(a, 0);
            assert_eq!(a, b);
            assert!(c != 0 && c != a && d != 0 && d != c);
            assert_eq!(GetModuleHandleW(w("kernel32.dll").as_ptr()), a);
            assert_eq!(host_module_name(a).as_deref(), Some("kernel32.dll"));
            // not a PE image
            assert_ne!((a as *const u16).read(), 0x5A4D);
            assert_eq!(FreeLibrary(a), 1);
        }
    }

    #[test]
    fn unknown_dll_fails() {
        unsafe {
            crate::teb::setup_thread();
            assert_eq!(
                LoadLibraryA(c"nonexistent_thing.dll".as_ptr() as *const u8),
                0
            );
            assert_eq!(crate::teb::last_error(), ERROR_MOD_NOT_FOUND);
            assert_eq!(
                GetModuleHandleA(c"nonexistent_thing.dll".as_ptr() as *const u8),
                0
            );
            assert_eq!(crate::teb::last_error(), ERROR_MOD_NOT_FOUND);
            assert_eq!(GetModuleHandleW(std::ptr::null()), 0); // no main module loaded
            let mut out = 7usize;
            assert_eq!(GetModuleHandleExW(0, w("zzz.dll").as_ptr(), &mut out), 0);
            assert_eq!(out, 0);
            assert_eq!(
                GetModuleHandleExW(FROM_ADDRESS, 0x1234 as *const u16, &mut out),
                0
            );
        }
    }

    #[test]
    fn get_proc_address_misses() {
        unsafe {
            crate::teb::setup_thread();
            let h = LoadLibraryA(c"kernel32.dll".as_ptr() as *const u8);
            assert_eq!(
                GetProcAddress(h, c"NoSuchFunctionAnywhere".as_ptr() as *const u8),
                0
            );
            assert_eq!(crate::teb::last_error(), ERROR_PROC_NOT_FOUND);
            crate::teb::set_last_error(0);
            assert_eq!(GetProcAddress(h, 12345usize as *const u8), 0);
            assert_eq!(crate::teb::last_error(), ERROR_PROC_NOT_FOUND);
            assert_eq!(GetProcAddress(0, c"x".as_ptr() as *const u8), 0);
            assert_eq!(crate::teb::last_error(), ERROR_MOD_NOT_FOUND);
            assert_eq!(cstr(c"ok".as_ptr() as *const u8), "ok");
        }
    }

    #[test]
    fn host_dll_names() {
        assert!(is_host_dll("xgameruntime.dll"));
        assert!(is_host_dll("ext-ms-win-rtcore-ntuser-window-l1-1-0.dll"));
        assert!(!is_host_dll("foo.dll"));
    }

    #[test]
    fn dbghelp_and_rpcrt4_load_as_host_modules() {
        unsafe {
            crate::teb::setup_thread();
            let d = LoadLibraryW(w("dbghelp.dll").as_ptr());
            let r = LoadLibraryW(w("rpcrt4.dll").as_ptr());
            assert!(d != 0 && r != 0 && d != r);
            assert_eq!(host_module_name(r).as_deref(), Some("rpcrt4.dll"));
            // What the host does not implement is NULL with ERROR_PROC_NOT_FOUND.
            assert_eq!(
                GetProcAddress(d, c"MiniDumpWriteDump".as_ptr() as *const u8),
                0
            );
            assert_eq!(crate::teb::last_error(), ERROR_PROC_NOT_FOUND);
        }
    }
}
