//! System info/time, debug output, command line, pointer encoding, BCrypt RNG, app-state notifications.

use std::collections::HashSet;
use std::ffi::CString;
use std::sync::{LazyLock, Mutex, OnceLock};

use super::{ERROR_INVALID_PARAMETER, log_once};
use crate::cpu;
use crate::registry::Registry;
use crate::teb::{self, set_last_error};
use crate::util::{cstr, wstr};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemTime {
    pub year: u16,
    pub month: u16,
    pub day_of_week: u16,
    pub day: u16,
    pub hour: u16,
    pub minute: u16,
    pub second: u16,
    pub millis: u16,
}

impl SystemTime {
    fn from_tm(tm: &libc::tm, ms: u16) -> Self {
        SystemTime {
            year: (tm.tm_year + 1900) as u16,
            month: (tm.tm_mon + 1) as u16,
            day_of_week: tm.tm_wday as u16,
            day: tm.tm_mday as u16,
            hour: tm.tm_hour as u16,
            minute: tm.tm_min as u16,
            second: tm.tm_sec as u16,
            millis: ms,
        }
    }
    fn now(local: bool) -> Self {
        unsafe {
            let mut tv: libc::timeval = std::mem::zeroed();
            libc::gettimeofday(&mut tv, std::ptr::null_mut());
            let t = tv.tv_sec;
            let mut tm: libc::tm = std::mem::zeroed();
            if local {
                libc::localtime_r(&t, &mut tm);
            } else {
                libc::gmtime_r(&t, &mut tm);
            }
            Self::from_tm(&tm, (tv.tv_usec / 1000) as u16)
        }
    }
    pub fn now_local() -> Self {
        Self::now(true)
    }
}

guest_fn! { fn GetLocalTime(out: *mut SystemTime) { if !out.is_null() { out.write_unaligned(SystemTime::now(true)) } } }
guest_fn! { fn GetSystemTime(out: *mut SystemTime) { if !out.is_null() { out.write_unaligned(SystemTime::now(false)) } } }

guest_fn! {
    fn GetTickCount64() -> u64 {
        // The same clock as `QueryPerformanceCounter` (paced with `XH_CLOCK_PACE_MS`).
        crate::services::basics::title_clock_100ns() as u64 / 10_000
    }
}

#[repr(C)]
pub struct SystemInfo {
    pub processor_architecture: u16,
    pub reserved: u16,
    pub page_size: u32,
    pub min_app_address: usize,
    pub max_app_address: usize,
    pub active_processor_mask: usize,
    pub number_of_processors: u32,
    pub processor_type: u32,
    pub allocation_granularity: u32,
    pub processor_level: u16,
    pub processor_revision: u16,
}

guest_fn! {
    fn GetNativeSystemInfo(out: *mut SystemInfo) {
        if out.is_null() {
            return;
        }
        let logical = teb::logical_processors();
        out.write_unaligned(SystemInfo {
            processor_architecture: 9,
            reserved: 0,
            page_size: 4096,
            min_app_address: 0x10000,
            max_app_address: 0x7FFF_FFFE_FFFF,
            active_processor_mask: ((1u64 << logical) - 1) as usize,
            number_of_processors: logical,
            processor_type: 8664,
            allocation_granularity: 65536,
            processor_level: 23,
            processor_revision: 0x3100,
        });
    }
}

#[repr(C)]
pub struct MemoryStatusEx {
    pub length: u32,
    pub memory_load: u32,
    pub total_phys: u64,
    pub avail_phys: u64,
    pub total_page_file: u64,
    pub avail_page_file: u64,
    pub total_virtual: u64,
    pub avail_virtual: u64,
    pub avail_extended_virtual: u64,
}

guest_fn! {
    /// Describes a Series S-like budget.
    fn GlobalMemoryStatusEx(out: *mut MemoryStatusEx) -> i32 {
        if out.is_null() || (out as *const u32).read_unaligned() != 64 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        const GIB: u64 = 1 << 30;
        out.write_unaligned(MemoryStatusEx {
            length: 64,
            memory_load: 25,
            total_phys: 8 * GIB,
            avail_phys: 6 * GIB,
            total_page_file: 8 * GIB,
            avail_page_file: 6 * GIB,
            total_virtual: 1 << 47,
            avail_virtual: 1 << 47,
            avail_extended_virtual: 0,
        });
        1
    }
}

guest_fn! { fn EncodePointer(p: usize) -> usize { p } }
guest_fn! { fn DecodePointer(p: usize) -> usize { p } }
guest_fn! { fn IsDebuggerPresent() -> i32 { 0 } }
guest_fn! { fn GetLastError() -> u32 { teb::last_error() } }
guest_fn! { fn SetLastError(e: u32) { teb::set_last_error(e) } }

fn debug_line(s: &str) {
    eprintln!("[guest-debug] {}", s.trim_end_matches(['\n', '\r']));
}
guest_fn! { fn OutputDebugStringA(s: *const u8) { if !s.is_null() { debug_line(&cstr(s)) } } }
guest_fn! { fn OutputDebugStringW(s: *const u16) { if !s.is_null() { debug_line(&wstr(s)) } } }

guest_fn! {
    fn GetCommandLineA() -> *const u8 {
        static CL: OnceLock<CString> = OnceLock::new();
        CL.get_or_init(|| {
            let mut s = String::from("G:\\game_scarlett_master.exe");
            if let Ok(a) = std::env::var("XH_GUEST_ARGS") {
                if !a.is_empty() {
                    s.push(' ');
                    s.push_str(&a);
                }
            }
            CString::new(s.replace('\0', "")).unwrap()
        })
        .as_ptr() as *const u8
    }
}

// ---- BCrypt (RNG only) ----

const STATUS_INVALID_HANDLE: u32 = 0xC000_0008;
const STATUS_INVALID_PARAMETER: u32 = 0xC000_000D;
const STATUS_NOT_FOUND: u32 = 0xC000_0225;
static RNG_HANDLES: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(Default::default);

guest_fn! {
    fn BCryptOpenAlgorithmProvider(out: *mut usize, alg: *const u16, _imp: *const u16, _flags: u32) -> u32 {
        if out.is_null() || alg.is_null() {
            return STATUS_INVALID_PARAMETER;
        }
        let name = wstr(alg);
        if !name.eq_ignore_ascii_case("RNG") {
            log_once(&format!("bcrypt:{name}"), || format!("[xhost] BCryptOpenAlgorithmProvider: algorithm {name} not supported"));
            out.write_unaligned(0);
            return STATUS_NOT_FOUND;
        }
        let h = libc::calloc(1, 16) as usize;
        RNG_HANDLES.lock().unwrap().insert(h);
        out.write_unaligned(h);
        0
    }
}

guest_fn! {
    fn BCryptGenRandom(h: usize, buf: *mut u8, cb: u32, flags: u32) -> u32 {
        if h == 0 {
            if flags & 0x2 == 0 {
                return STATUS_INVALID_HANDLE;
            }
        } else if !RNG_HANDLES.lock().unwrap().contains(&h) {
            return STATUS_INVALID_HANDLE;
        }
        if buf.is_null() {
            return if cb == 0 { 0 } else { STATUS_INVALID_PARAMETER };
        }
        libc::arc4random_buf(buf as *mut libc::c_void, cb as usize);
        0
    }
}

guest_fn! {
    fn BCryptCloseAlgorithmProvider(h: usize, _flags: u32) -> u32 {
        if RNG_HANDLES.lock().unwrap().remove(&h) {
            libc::free(h as *mut libc::c_void);
            0
        } else {
            STATUS_INVALID_HANDLE
        }
    }
}

// ---- App lifecycle notifications ----

struct Reg {
    reg: usize,
    routine: usize,
    context: usize,
    constrained: bool,
}
static NOTIFS: LazyLock<Mutex<Vec<Reg>>> = LazyLock::new(Default::default);

unsafe fn add_notif(routine: usize, context: usize, out: *mut usize, constrained: bool) -> u32 {
    if routine == 0 || out.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    let reg = libc::calloc(1, 16) as usize;
    NOTIFS.lock().unwrap().push(Reg {
        reg,
        routine,
        context,
        constrained,
    });
    out.write_unaligned(reg);
    0
}

fn remove_notif(reg: usize) {
    let mut n = NOTIFS.lock().unwrap();
    if let Some(i) = n.iter().position(|r| r.reg == reg) {
        n.remove(i);
        unsafe { libc::free(reg as *mut libc::c_void) };
    }
}

fn fire(constrained: bool, flag: bool) {
    let list: Vec<(usize, usize)> = NOTIFS
        .lock()
        .unwrap()
        .iter()
        .filter(|r| r.constrained == constrained)
        .map(|r| (r.routine, r.context))
        .collect();
    for (routine, ctx) in list {
        unsafe { cpu::call2(routine, flag as u64, ctx as u64) };
    }
}

/// Invoke every registered app-state callback (`quiesced` = entering suspended state). Must be called
/// on a thread that has run `teb::setup_thread`.
pub fn fire_app_state_change(quiesced: bool) {
    fire(false, quiesced)
}

/// Invoke every registered app-constrained callback.
pub fn fire_app_constrained_change(constrained: bool) {
    fire(true, constrained)
}

guest_fn! { fn RegisterAppStateChangeNotification(routine: usize, ctx: usize, out: *mut usize) -> u32 { add_notif(routine, ctx, out, false) } }
guest_fn! { fn RegisterAppConstrainedChangeNotification(routine: usize, ctx: usize, out: *mut usize) -> u32 { add_notif(routine, ctx, out, true) } }
guest_fn! { fn UnregisterAppStateChangeNotification(reg: usize) { remove_notif(reg) } }
guest_fn! { fn UnregisterAppConstrainedChangeNotification(reg: usize) { remove_notif(reg) } }

pub fn register(r: &mut Registry) {
    reg!(
        r,
        GetLocalTime,
        GetSystemTime,
        GetTickCount64,
        GetNativeSystemInfo,
        GlobalMemoryStatusEx,
        EncodePointer,
        DecodePointer,
        IsDebuggerPresent,
        GetLastError,
        SetLastError,
        OutputDebugStringA,
        OutputDebugStringW,
        GetCommandLineA,
        BCryptOpenAlgorithmProvider,
        BCryptGenRandom,
        BCryptCloseAlgorithmProvider,
        RegisterAppStateChangeNotification,
        RegisterAppConstrainedChangeNotification,
        UnregisterAppStateChangeNotification,
        UnregisterAppConstrainedChangeNotification
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn layouts() {
        assert_eq!(size_of::<SystemTime>(), 16);
        assert_eq!(size_of::<SystemInfo>(), 48);
        assert_eq!(offset_of!(SystemInfo, page_size), 4);
        assert_eq!(offset_of!(SystemInfo, min_app_address), 8);
        assert_eq!(offset_of!(SystemInfo, max_app_address), 16);
        assert_eq!(offset_of!(SystemInfo, active_processor_mask), 24);
        assert_eq!(offset_of!(SystemInfo, number_of_processors), 32);
        assert_eq!(offset_of!(SystemInfo, processor_type), 36);
        assert_eq!(offset_of!(SystemInfo, allocation_granularity), 40);
        assert_eq!(offset_of!(SystemInfo, processor_level), 44);
        assert_eq!(offset_of!(SystemInfo, processor_revision), 46);
        assert_eq!(size_of::<MemoryStatusEx>(), 64);
        assert_eq!(offset_of!(MemoryStatusEx, memory_load), 4);
        assert_eq!(offset_of!(MemoryStatusEx, total_phys), 8);
        assert_eq!(offset_of!(MemoryStatusEx, avail_page_file), 32);
        assert_eq!(offset_of!(MemoryStatusEx, total_virtual), 40);
        assert_eq!(offset_of!(MemoryStatusEx, avail_extended_virtual), 56);
    }

    #[test]
    fn system_info_values() {
        unsafe {
            let mut si: SystemInfo = std::mem::zeroed();
            GetNativeSystemInfo(&mut si);
            assert_eq!(
                (
                    si.processor_architecture,
                    si.page_size,
                    si.allocation_granularity
                ),
                (9, 4096, 65536)
            );
            assert_eq!(si.number_of_processors, teb::LOGICAL_PROCESSORS);
            assert_eq!(
                si.active_processor_mask.count_ones(),
                teb::LOGICAL_PROCESSORS
            );
            let mut ms: MemoryStatusEx = std::mem::zeroed();
            teb::setup_thread();
            assert_eq!(GlobalMemoryStatusEx(&mut ms), 0);
            assert_eq!(teb::last_error(), 87);
            ms.length = 64;
            assert_eq!(GlobalMemoryStatusEx(&mut ms), 1);
            assert_eq!(
                (ms.total_phys >> 30, ms.avail_phys >> 30, ms.memory_load),
                (8, 6, 25)
            );
        }
    }

    #[test]
    fn time_and_misc() {
        unsafe {
            let mut t = SystemTime::default();
            GetSystemTime(&mut t);
            assert!(t.year >= 2024 && (1..=12).contains(&t.month) && t.day_of_week < 7);
            assert_eq!(EncodePointer(0x1234), 0x1234);
            assert_eq!(DecodePointer(0x1234), 0x1234);
            let cl = GetCommandLineA();
            assert_eq!(cl, GetCommandLineA());
            assert!(cstr(cl).starts_with("G:\\game_scarlett_master.exe"));
            teb::setup_thread();
            SetLastError(77);
            assert_eq!(GetLastError(), 77);
            let a = GetTickCount64();
            assert!(GetTickCount64() >= a);
        }
    }

    #[test]
    fn bcrypt() {
        unsafe {
            let mut h = 0usize;
            let rng: Vec<u16> = "rng\0".encode_utf16().collect();
            assert_eq!(
                BCryptOpenAlgorithmProvider(&mut h, rng.as_ptr(), std::ptr::null(), 0),
                0
            );
            assert_ne!(h, 0);
            let mut b = [0u8; 64];
            assert_eq!(BCryptGenRandom(h, b.as_mut_ptr(), 64, 0), 0);
            assert!(b.iter().any(|&x| x != 0));
            let mut c = [0u8; 64];
            assert_eq!(BCryptGenRandom(0, c.as_mut_ptr(), 64, 2), 0);
            assert_ne!(b, c);
            assert_eq!(
                BCryptGenRandom(0, c.as_mut_ptr(), 64, 0),
                STATUS_INVALID_HANDLE
            );
            assert_eq!(BCryptCloseAlgorithmProvider(h, 0), 0);
            assert_eq!(
                BCryptGenRandom(h, c.as_mut_ptr(), 64, 0),
                STATUS_INVALID_HANDLE
            );
            let aes: Vec<u16> = "AES\0".encode_utf16().collect();
            assert_eq!(
                BCryptOpenAlgorithmProvider(&mut h, aes.as_ptr(), std::ptr::null(), 0),
                STATUS_NOT_FOUND
            );
        }
    }

    #[test]
    fn notifications_register() {
        unsafe {
            let mut reg = 0usize;
            assert_eq!(RegisterAppStateChangeNotification(0x1000, 5, &mut reg), 0);
            assert_ne!(reg, 0);
            assert_eq!(RegisterAppStateChangeNotification(0, 5, &mut reg), 87);
            assert!(
                NOTIFS
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|r| r.reg == reg && !r.constrained)
            );
            UnregisterAppStateChangeNotification(reg);
            assert!(!NOTIFS.lock().unwrap().iter().any(|r| r.reg == reg));
            let mut r2 = 0usize;
            assert_eq!(
                RegisterAppConstrainedChangeNotification(0x1000, 5, &mut r2),
                0
            );
            UnregisterAppConstrainedChangeNotification(r2);
        }
    }
}
