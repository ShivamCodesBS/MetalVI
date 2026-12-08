//! COM basics: apartment init counting, GUIDs, task allocator, PropVariantClear.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use super::{emit, log_once};
use crate::registry::Registry;
use crate::teb;

const S_OK: i32 = 0;
const S_FALSE: i32 = 1;
const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154_u32 as i32;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Guid {
    pub d1: u32,
    pub d2: u16,
    pub d3: u16,
    pub d4: [u8; 8],
}

pub fn format_guid(g: &Guid) -> String {
    format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        g.d1, g.d2, g.d3, g.d4[0], g.d4[1], g.d4[2], g.d4[3], g.d4[4], g.d4[5], g.d4[6], g.d4[7]
    )
}

static COM_INIT: LazyLock<Mutex<HashMap<u32, u32>>> = LazyLock::new(Default::default);

guest_fn! {
    fn CoInitializeEx(_reserved: usize, _coinit: u32) -> i32 {
        let mut m = COM_INIT.lock().unwrap();
        let c = m.entry(teb::current_thread_id()).or_insert(0);
        *c += 1;
        if *c == 1 { S_OK } else { S_FALSE }
    }
}

guest_fn! {
    fn CoUninitialize() {
        let mut m = COM_INIT.lock().unwrap();
        let t = teb::current_thread_id();
        if let Some(c) = m.get_mut(&t) {
            *c -= 1;
            if *c == 0 {
                m.remove(&t);
            }
        }
    }
}

guest_fn! {
    fn CoCreateInstance(clsid: *const Guid, _outer: usize, _ctx: u32, iid: *const Guid, ppv: *mut usize) -> i32 {
        if ppv.is_null() {
            return E_INVALIDARG;
        }
        ppv.write_unaligned(0);
        // The MMDevice enumerator: the audio render endpoint (mmdevice.rs).
        if !clsid.is_null() && !iid.is_null() {
            let (c, i) = (clsid.read_unaligned(), iid.read_unaligned());
            let same = |a: &Guid, b: &Guid| a.d1 == b.d1 && a.d2 == b.d2 && a.d3 == b.d3 && a.d4 == b.d4;
            if same(&c, &super::mmdevice::CLSID_MM_DEVICE_ENUMERATOR) {
                if !same(&i, &super::mmdevice::IID_IMM_DEVICE_ENUMERATOR) {
                    return E_NOINTERFACE;
                }
                ppv.write_unaligned(super::mmdevice::create_enumerator() as usize);
                return S_OK;
            }
        }
        let c = if clsid.is_null() { "NULL".to_string() } else { format_guid(&clsid.read_unaligned()) };
        let i = if iid.is_null() { "NULL".to_string() } else { format_guid(&iid.read_unaligned()) };
        log_once(&format!("cci:{c}:{i}"), || format!("[xhost] CoCreateInstance CLSID {c} IID {i} -> REGDB_E_CLASSNOTREG"));
        REGDB_E_CLASSNOTREG
    }
}

/// A random (version 4, variant 1) GUID.
fn new_guid() -> Guid {
    let mut b = [0u8; 16];
    unsafe { libc::arc4random_buf(b.as_mut_ptr() as *mut libc::c_void, 16) };
    let mut g = Guid {
        d1: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        d2: u16::from_le_bytes([b[4], b[5]]),
        d3: u16::from_le_bytes([b[6], b[7]]),
        d4: b[8..16].try_into().unwrap(),
    };
    g.d3 = (g.d3 & 0x0FFF) | 0x4000;
    g.d4[0] = (g.d4[0] & 0x3F) | 0x80;
    g
}

guest_fn! {
    fn CoCreateGuid(out: *mut Guid) -> i32 {
        if out.is_null() {
            return E_INVALIDARG;
        }
        out.write_unaligned(new_guid());
        S_OK
    }
}

guest_fn! {
    /// rpcrt4's `UuidCreate`: RPC_S_OK (0), a random GUID (the title looks it up in rpcrt4.dll).
    fn UuidCreate(out: *mut Guid) -> u32 {
        if out.is_null() {
            return 87; // ERROR_INVALID_PARAMETER (RPC_S_INVALID_ARG)
        }
        out.write_unaligned(new_guid());
        0
    }
}

guest_fn! { fn CoTaskMemAlloc(size: usize) -> usize { libc::malloc(size.max(1)) as usize } }
guest_fn! { fn CoTaskMemFree(p: usize) { if p != 0 { libc::free(p as *mut libc::c_void) } } }

guest_fn! {
    fn StringFromGUID2(g: *const Guid, buf: *mut u16, cch: i32) -> i32 {
        if g.is_null() || buf.is_null() {
            return 0;
        }
        let s: Vec<u16> = format_guid(&g.read_unaligned()).encode_utf16().chain([0]).collect();
        if (cch as usize) < s.len() || cch < 0 {
            return 0;
        }
        emit(&s, buf, cch)
    }
}

guest_fn! {
    fn PropVariantClear(pv: *mut u8) -> i32 {
        if pv.is_null() {
            return E_INVALIDARG;
        }
        let vt = (pv as *const u16).read_unaligned();
        let base = vt & 0x0FFF;
        let owns = vt & 0xF000 != 0 || matches!(base, 8 | 9 | 12 | 13 | 30 | 31 | 41 | 42 | 64 | 65 | 66 | 67 | 68 | 69 | 70 | 71 | 72 | 73 | 74);
        if owns {
            log_once(&format!("pvc:{vt:#x}"), || format!("[xhost] PropVariantClear vt={vt:#x} owns memory; not freed (leaked)"));
        }
        std::ptr::write_bytes(pv, 0, 24);
        S_OK
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        CoInitializeEx,
        CoUninitialize,
        CoCreateInstance,
        CoCreateGuid,
        UuidCreate,
        CoTaskMemAlloc,
        CoTaskMemFree,
        StringFromGUID2,
        PropVariantClear
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guid_format() {
        let g = Guid {
            d1: 0x1234ABCD,
            d2: 0xEF01,
            d3: 0x2345,
            d4: [0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x01, 0x23, 0x45],
        };
        assert_eq!(format_guid(&g), "{1234ABCD-EF01-2345-6789-ABCDEF012345}");
        let mut buf = [0u16; 39];
        unsafe {
            assert_eq!(StringFromGUID2(&g, buf.as_mut_ptr(), 39), 39);
            assert_eq!(buf[0], b'{' as u16);
            assert_eq!(buf[37], b'}' as u16);
            assert_eq!(buf[38], 0);
            assert_eq!(StringFromGUID2(&g, buf.as_mut_ptr(), 38), 0);
        }
    }

    #[test]
    fn create_guid_v4() {
        unsafe {
            let mut g = Guid::default();
            assert_eq!(CoCreateGuid(&mut g), 0);
            assert_eq!(g.d3 >> 12, 4);
            assert_eq!(g.d4[0] >> 6, 2);
            let mut h = Guid::default();
            CoCreateGuid(&mut h);
            assert_ne!((g.d1, g.d2, g.d4), (h.d1, h.d2, h.d4));
            assert_eq!(UuidCreate(&mut h), 0);
            assert_eq!((h.d3 >> 12, h.d4[0] >> 6), (4, 2));
            assert_eq!(UuidCreate(std::ptr::null_mut()), 87);
        }
    }

    #[test]
    fn init_counting() {
        unsafe {
            teb::setup_thread();
            assert_eq!(CoInitializeEx(0, 0), 0);
            assert_eq!(CoInitializeEx(0, 0), 1);
            CoUninitialize();
            CoUninitialize();
            assert_eq!(CoInitializeEx(0, 0), 0);
            CoUninitialize();
            let mut p = 9usize;
            let c = Guid::default();
            assert_eq!(CoCreateInstance(&c, 0, 1, &c, &mut p) as u32, 0x8004_0154);
            assert_eq!(p, 0);
            // The MMDevice enumerator exists; asking it for another interface does not work.
            let clsid = super::super::mmdevice::CLSID_MM_DEVICE_ENUMERATOR;
            assert_eq!(
                CoCreateInstance(&clsid, 0, 0x17, &c, &mut p) as u32,
                0x8000_4002
            );
            assert_eq!(p, 0);
            assert_eq!(
                CoCreateInstance(
                    &clsid,
                    0,
                    0x17,
                    &super::super::mmdevice::IID_IMM_DEVICE_ENUMERATOR,
                    &mut p
                ),
                0
            );
            assert_ne!(p, 0);
            let release: unsafe extern "win64" fn(usize) -> u32 =
                std::mem::transmute(*(*(p as *const *const usize)).add(2));
            assert_eq!(release(p), 0);
        }
    }

    #[test]
    fn propvariant_clear() {
        let mut pv = [0xFFu8; 24];
        pv[0] = 3;
        pv[1] = 0;
        unsafe { assert_eq!(PropVariantClear(pv.as_mut_ptr()), 0) };
        assert_eq!(pv, [0u8; 24]);
    }
}
