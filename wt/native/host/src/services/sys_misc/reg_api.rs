//! advapi32 registry: a tiny in-memory registry. The title reads
//! `HKLM\Software\Microsoft\Windows NT\CurrentVersion\OEM` value `ConsoleMode` (REG_DWORD) to
//! detect the console: 0x64 = Series X, 0x60 = Series S.
//! (Key path and meaning from the reference loader's xsystem.rs, GPL-3.0-or-later.)

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex, OnceLock};

use super::{ERROR_INVALID_PARAMETER, log_once};
use crate::registry::Registry;
use crate::util::wstr;

const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_MORE_DATA: u32 = 234;
const REG_DWORD: u32 = 4;

const KEYS: &[&str] = &[r"hklm\software\microsoft\windows nt\currentversion\oem"];

static OPEN: LazyLock<Mutex<HashMap<u64, String>>> = LazyLock::new(Default::default);
static NEXT: Mutex<u64> = Mutex::new(0x0000_00B0_0000_1000);

/// ConsoleMode value. Default Series S (0x60); override with host env XH_CONSOLE_MODE (hex).
pub fn console_mode() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("XH_CONSOLE_MODE")
            .ok()
            .and_then(|s| {
                u32::from_str_radix(
                    s.trim().trim_start_matches("0x").trim_start_matches("0X"),
                    16,
                )
                .ok()
            })
            .unwrap_or(0x60)
    })
}

fn hive_path(h: u64) -> Option<&'static str> {
    match h as u32 {
        0x8000_0000 if h >> 32 == 0xFFFF_FFFF || h >> 32 == 0 => Some("hkcr"),
        0x8000_0001 if h >> 32 == 0xFFFF_FFFF || h >> 32 == 0 => Some("hkcu"),
        0x8000_0002 if h >> 32 == 0xFFFF_FFFF || h >> 32 == 0 => Some("hklm"),
        0x8000_0003 if h >> 32 == 0xFFFF_FFFF || h >> 32 == 0 => Some("hku"),
        _ => None,
    }
}

fn key_path(h: u64) -> Option<String> {
    if let Some(p) = hive_path(h) {
        return Some(p.to_string());
    }
    OPEN.lock().unwrap().get(&h).cloned()
}

fn key_exists(path: &str) -> bool {
    if matches!(path, "hkcr" | "hkcu" | "hklm" | "hku") {
        return true;
    }
    KEYS.iter()
        .any(|k| *k == path || k.starts_with(&format!("{path}\\")))
}

fn open_key(hkey: u64, sub: Option<String>, out: *mut u64) -> u32 {
    if out.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    let Some(base) = key_path(hkey) else {
        return ERROR_INVALID_HANDLE;
    };
    let sub = sub.unwrap_or_default().to_lowercase();
    let sub = sub.trim_matches('\\');
    let full = if sub.is_empty() {
        base
    } else {
        format!("{base}\\{sub}")
    };
    if !key_exists(&full) {
        log_once(&format!("reg:{full}"), || {
            format!("[xhost] registry key not found: {full}")
        });
        unsafe { out.write_unaligned(0) };
        return ERROR_FILE_NOT_FOUND;
    }
    let mut n = NEXT.lock().unwrap();
    *n += 4;
    OPEN.lock().unwrap().insert(*n, full);
    unsafe { out.write_unaligned(*n) };
    0
}

guest_fn! {
    fn RegOpenKeyW(hkey: u64, sub: *const u16, out: *mut u64) -> u32 {
        open_key(hkey, if sub.is_null() { None } else { Some(wstr(sub)) }, out)
    }
}

guest_fn! {
    fn RegOpenKeyExW(hkey: u64, sub: *const u16, _options: u32, _sam: u32, out: *mut u64) -> u32 {
        open_key(hkey, if sub.is_null() { None } else { Some(wstr(sub)) }, out)
    }
}

guest_fn! {
    fn RegCloseKey(hkey: u64) -> u32 {
        if hive_path(hkey).is_some() || OPEN.lock().unwrap().remove(&hkey).is_some() { 0 } else { ERROR_INVALID_HANDLE }
    }
}

guest_fn! {
    fn RegQueryValueExW(hkey: u64, name: *const u16, _reserved: *mut u32, kind: *mut u32, data: *mut u8, size: *mut u32) -> u32 {
        let Some(path) = key_path(hkey) else { return ERROR_INVALID_HANDLE };
        let vname = if name.is_null() { String::new() } else { wstr(name).to_lowercase() };
        let value: Option<(u32, Vec<u8>)> = if path == KEYS[0] && vname == "consolemode" {
            // (Which console the title takes itself for decides its quality tier: its
            // settings file, written on the first run, keeps what it chose.)
            log_once("consolemode-read", || format!("[xhost] the title read ConsoleMode = {:#x} (0x60 Series S, 0x64 Series X; XH_CONSOLE_MODE)", console_mode()));
            Some((REG_DWORD, console_mode().to_le_bytes().to_vec()))
        } else {
            None
        };
        let Some((ty, bytes)) = value else {
            log_once(&format!("regv:{path}\\{vname}"), || format!("[xhost] registry value not found: {path}\\{vname}"));
            return ERROR_FILE_NOT_FOUND;
        };
        if !data.is_null() && size.is_null() {
            return ERROR_INVALID_PARAMETER;
        }
        if !kind.is_null() {
            kind.write_unaligned(ty);
        }
        if size.is_null() {
            return 0;
        }
        let room = size.read_unaligned() as usize;
        size.write_unaligned(bytes.len() as u32);
        if data.is_null() {
            return 0;
        }
        if room < bytes.len() {
            return ERROR_MORE_DATA;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len());
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, RegOpenKeyW, RegOpenKeyExW, RegCloseKey, RegQueryValueExW);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }
    const HKLM: u64 = 0xFFFF_FFFF_8000_0002;

    #[test]
    fn console_mode_query() {
        unsafe {
            let mut k = 0u64;
            let path = w(r"Software\Microsoft\Windows NT\CurrentVersion\OEM");
            assert_eq!(RegOpenKeyW(HKLM, path.as_ptr(), &mut k), 0);
            assert_ne!(k, 0);
            let name = w("ConsoleMode");
            let (mut ty, mut sz) = (0u32, 0u32);
            // size query
            assert_eq!(
                RegQueryValueExW(
                    k,
                    name.as_ptr(),
                    std::ptr::null_mut(),
                    &mut ty,
                    std::ptr::null_mut(),
                    &mut sz
                ),
                0
            );
            assert_eq!((ty, sz), (4, 4));
            // too small
            let mut buf = [0u8; 4];
            sz = 2;
            assert_eq!(
                RegQueryValueExW(
                    k,
                    name.as_ptr(),
                    std::ptr::null_mut(),
                    &mut ty,
                    buf.as_mut_ptr(),
                    &mut sz
                ),
                234
            );
            assert_eq!(sz, 4);
            sz = 4;
            assert_eq!(
                RegQueryValueExW(
                    k,
                    name.as_ptr(),
                    std::ptr::null_mut(),
                    &mut ty,
                    buf.as_mut_ptr(),
                    &mut sz
                ),
                0
            );
            assert_eq!(u32::from_le_bytes(buf), console_mode());
            // unknown value
            assert_eq!(
                RegQueryValueExW(
                    k,
                    w("Nope").as_ptr(),
                    std::ptr::null_mut(),
                    &mut ty,
                    buf.as_mut_ptr(),
                    &mut sz
                ),
                2
            );
            assert_eq!(RegCloseKey(k), 0);
            assert_eq!(RegCloseKey(k), 6);
        }
    }

    #[test]
    fn unknown_keys() {
        unsafe {
            let mut k = 5u64;
            assert_eq!(
                RegOpenKeyExW(HKLM, w(r"Software\Nothing").as_ptr(), 0, 0x20019, &mut k),
                2
            );
            assert_eq!(k, 0);
            // intermediate key exists, leaf subkey of OEM does not
            assert_eq!(
                RegOpenKeyExW(HKLM, w(r"Software\Microsoft").as_ptr(), 0, 0x20019, &mut k),
                0
            );
            assert_eq!(RegCloseKey(k), 0);
            assert_eq!(RegOpenKeyW(0x1234, w("x").as_ptr(), &mut k), 6);
        }
    }
}
