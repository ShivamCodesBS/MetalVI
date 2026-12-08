//! Code-page conversion, string comparison, case mapping, character types, CPINFO.

use super::{
    ERROR_INVALID_FLAGS, ERROR_INVALID_PARAMETER, ERROR_NO_UNICODE_TRANSLATION, clen, emit,
    log_once, wlen,
};
use crate::registry::Registry;
use crate::teb::set_last_error;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Cp {
    Utf8,
    Win1252,
    Latin1,
    Ascii,
}

fn classify(cp: u32) -> Option<Cp> {
    match cp {
        65001 => Some(Cp::Utf8),
        0 | 1 | 2 | 3 | 1252 => Some(Cp::Win1252),
        28591 => Some(Cp::Latin1),
        20127 => Some(Cp::Ascii),
        _ => None,
    }
}

const CP1252_HI: [u16; 32] = [
    0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039,
    0x0152, 0x008D, 0x017D, 0x008F, 0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
    0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
];

fn cp1252_decode(b: u8) -> u16 {
    if (0x80..0xA0).contains(&b) {
        CP1252_HI[(b - 0x80) as usize]
    } else {
        b as u16
    }
}

fn cp1252_encode(c: u32) -> Option<u8> {
    match c {
        0..0x80 | 0xA0..0x100 => Some(c as u8),
        _ => CP1252_HI
            .iter()
            .position(|&u| u as u32 == c)
            .map(|i| 0x80 + i as u8),
    }
}

/// MultiByteToWideChar core. `Err` carries the Win32 error code.
pub fn mb_to_wide(cp: u32, flags: u32, bytes: &[u8]) -> Result<Vec<u16>, u32> {
    let kind = classify(cp).ok_or(ERROR_INVALID_PARAMETER)?;
    match kind {
        Cp::Utf8 => {
            if flags & !0x8 != 0 {
                return Err(ERROR_INVALID_FLAGS);
            }
            let mut out = Vec::with_capacity(bytes.len());
            for chunk in bytes.utf8_chunks() {
                out.extend(chunk.valid().encode_utf16());
                if !chunk.invalid().is_empty() {
                    if flags & 0x8 != 0 {
                        return Err(ERROR_NO_UNICODE_TRANSLATION);
                    }
                    out.push(0xFFFD);
                }
            }
            Ok(out)
        }
        _ => {
            if flags & !0xF != 0 {
                return Err(ERROR_INVALID_FLAGS);
            }
            Ok(bytes
                .iter()
                .map(|&b| match kind {
                    Cp::Win1252 => cp1252_decode(b),
                    Cp::Ascii if b >= 0x80 => 0xFFFD,
                    _ => b as u16,
                })
                .collect())
        }
    }
}

/// WideCharToMultiByte core. Returns the bytes and whether the default char was used.
pub fn wide_to_mb(cp: u32, flags: u32, units: &[u16], default: u8) -> Result<(Vec<u8>, bool), u32> {
    let kind = classify(cp).ok_or(ERROR_INVALID_PARAMETER)?;
    if kind == Cp::Utf8 {
        if flags & !0x80 != 0 {
            return Err(ERROR_INVALID_FLAGS);
        }
        let mut out = Vec::with_capacity(units.len());
        let mut tmp = [0u8; 4];
        for r in char::decode_utf16(units.iter().copied()) {
            let c = match r {
                Ok(c) => c,
                Err(_) if flags & 0x80 != 0 => return Err(ERROR_NO_UNICODE_TRANSLATION),
                Err(_) => '\u{FFFD}',
            };
            out.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
        }
        return Ok((out, false));
    }
    let mut out = Vec::with_capacity(units.len());
    let mut used = false;
    for r in char::decode_utf16(units.iter().copied()) {
        let enc = match r {
            Ok(c) => match kind {
                Cp::Win1252 => cp1252_encode(c as u32),
                Cp::Latin1 => (c as u32 <= 0xFF).then_some(c as u8),
                _ => (c as u32 <= 0x7F).then_some(c as u8),
            },
            Err(_) => None,
        };
        match enc {
            Some(b) => out.push(b),
            None => {
                used = true;
                out.push(default);
            }
        }
    }
    Ok((out, used))
}

guest_fn! {
    fn MultiByteToWideChar(cp: u32, flags: u32, src: *const u8, cb: i32, dst: *mut u16, cch: i32) -> i32 {
        if src.is_null() || cb == 0 || cb < -1 || cch < 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let n = if cb == -1 { clen(src) + 1 } else { cb as usize };
        let bytes = std::slice::from_raw_parts(src, n);
        match mb_to_wide(cp, flags, bytes) {
            Ok(v) => emit(&v, dst, cch),
            Err(e) => {
                if e == ERROR_INVALID_PARAMETER {
                    log_once(&format!("mb2wc:{cp}"), || format!("[xhost] MultiByteToWideChar: unsupported code page {cp}"));
                }
                set_last_error(e);
                0
            }
        }
    }
}

guest_fn! {
    fn WideCharToMultiByte(cp: u32, flags: u32, src: *const u16, cch: i32, dst: *mut u8, cb: i32, def: *const u8, used: *mut i32) -> i32 {
        if src.is_null() || cch == 0 || cch < -1 || cb < 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if cp == 65001 && (!def.is_null() || !used.is_null()) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let n = if cch == -1 { wlen(src) + 1 } else { cch as usize };
        let units = std::slice::from_raw_parts(src, n);
        let d = if def.is_null() { b'?' } else { def.read() };
        match wide_to_mb(cp, flags, units, d) {
            Ok((v, u)) => {
                if !used.is_null() {
                    used.write_unaligned(u as i32);
                }
                emit(&v, dst, cb)
            }
            Err(e) => {
                if e == ERROR_INVALID_PARAMETER {
                    log_once(&format!("wc2mb:{cp}"), || format!("[xhost] WideCharToMultiByte: unsupported code page {cp}"));
                }
                set_last_error(e);
                0
            }
        }
    }
}

fn fold(u: u16) -> u16 {
    if u < 0x80 {
        return if u.wrapping_sub(b'a' as u16) < 26 {
            u - 32
        } else {
            u
        };
    }
    if let Some(c) = char::from_u32(u as u32) {
        let mut it = c.to_uppercase();
        if let (Some(x), None) = (it.next(), it.next()) {
            if (x as u32) <= 0xFFFF {
                return x as u16;
            }
        }
    }
    u
}

fn lower(u: u16) -> u16 {
    if u < 0x80 {
        return if u.wrapping_sub(b'A' as u16) < 26 {
            u + 32
        } else {
            u
        };
    }
    if let Some(c) = char::from_u32(u as u32) {
        let mut it = c.to_lowercase();
        if let (Some(x), None) = (it.next(), it.next()) {
            if (x as u32) <= 0xFFFF {
                return x as u16;
            }
        }
    }
    u
}

/// Code-unit comparison (ordinal), optionally case-folded. Returns -1, 0 or 1.
pub fn compare_units(a: &[u16], b: &[u16], ignore_case: bool) -> i32 {
    let n = a.len().min(b.len());
    for i in 0..n {
        let (x, y) = if ignore_case {
            (fold(a[i]), fold(b[i]))
        } else {
            (a[i], b[i])
        };
        if x != y {
            return if x < y { -1 } else { 1 };
        }
    }
    match a.len().cmp(&b.len()) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

guest_fn! {
    fn CompareStringEx(_locale: *const u16, flags: u32, s1: *const u16, c1: i32, s2: *const u16, c2: i32, _ver: usize, _res: usize, _lparam: usize) -> i32 {
        if s1.is_null() || s2.is_null() || c1 < -1 || c2 < -1 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let n1 = if c1 == -1 { wlen(s1) } else { c1 as usize };
        let n2 = if c2 == -1 { wlen(s2) } else { c2 as usize };
        let a = std::slice::from_raw_parts(s1, n1);
        let b = std::slice::from_raw_parts(s2, n2);
        (compare_units(a, b, flags & (0x1 | 0x10) != 0) + 2) as i32
    }
}

guest_fn! {
    fn lstrcmpW(a: *const u16, b: *const u16) -> i32 {
        match (a.is_null(), b.is_null()) {
            (true, true) => return 0,
            (true, false) => return -1,
            (false, true) => return 1,
            _ => {}
        }
        let x = std::slice::from_raw_parts(a, wlen(a));
        let y = std::slice::from_raw_parts(b, wlen(b));
        compare_units(x, y, false)
    }
}

guest_fn! {
    fn LCMapStringEx(_locale: *const u16, flags: u32, src: *const u16, cch: i32, dst: *mut u16, cchdst: i32, _ver: usize, _res: usize, _lparam: usize) -> i32 {
        const UPPER: u32 = 0x200;
        const LOWER: u32 = 0x100;
        if src.is_null() || cch == 0 || cch < -1 || cchdst < 0 || (flags & UPPER != 0 && flags & LOWER != 0) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if flags & !(UPPER | LOWER | 0x0100_0000 | 0x7 | 0x10 | 0x20 | 0x1_0000 | 0x2_0000 | 0x8_0000 | 0x1000_0000) != 0 {
            log_once(&format!("lcmap:{flags:#x}"), || format!("[xhost] STUB LCMapStringEx: flags {flags:#x} unsupported"));
            set_last_error(ERROR_INVALID_FLAGS);
            return 0;
        }
        let n = if cch == -1 { wlen(src) + 1 } else { cch as usize };
        let v: Vec<u16> = std::slice::from_raw_parts(src, n)
            .iter()
            .map(|&u| if flags & UPPER != 0 { fold(u) } else if flags & LOWER != 0 { lower(u) } else { u })
            .collect();
        emit(&v, dst, cchdst)
    }
}

fn ctype1(u: u16) -> u16 {
    let Some(c) = char::from_u32(u as u32) else {
        return 0;
    };
    let mut r = 0u16;
    if c.is_uppercase() {
        r |= 0x1 | 0x100;
    } else if c.is_lowercase() {
        r |= 0x2 | 0x100;
    } else if c.is_alphabetic() {
        r |= 0x100;
    }
    if c.is_ascii_digit() || (!c.is_ascii() && c.is_numeric() && c.to_digit(10).is_some()) {
        r |= 0x4;
    }
    if c.is_whitespace() {
        r |= 0x8;
        if matches!(c, ' ' | '\t' | '\u{A0}') {
            r |= 0x40;
        }
    }
    if c.is_control() {
        r |= 0x20;
    }
    if c.is_ascii_punctuation() {
        r |= 0x10;
    }
    if c.is_ascii_hexdigit() {
        r |= 0x80;
    }
    r
}

guest_fn! {
    fn GetStringTypeW(info: u32, src: *const u16, cch: i32, out: *mut u16) -> i32 {
        if src.is_null() || out.is_null() || cch == 0 || cch < -1 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if info != 1 {
            log_once(&format!("gst:{info}"), || format!("[xhost] STUB GetStringTypeW: info type {info} unsupported"));
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let n = if cch == -1 { wlen(src) + 1 } else { cch as usize };
        for i in 0..n {
            out.add(i).write_unaligned(ctype1(src.add(i).read_unaligned()));
        }
        1
    }
}

#[repr(C)]
pub struct CpInfo {
    max_char_size: u32,
    default_char: [u8; 2],
    lead_byte: [u8; 12],
}

guest_fn! {
    fn GetCPInfo(cp: u32, out: *mut CpInfo) -> i32 {
        if out.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(k) = classify(cp) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        out.write_unaligned(CpInfo { max_char_size: if k == Cp::Utf8 { 4 } else { 1 }, default_char: [b'?', 0], lead_byte: [0; 12] });
        1
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        MultiByteToWideChar,
        WideCharToMultiByte,
        CompareStringEx,
        lstrcmpW,
        LCMapStringEx,
        GetStringTypeW,
        GetCPInfo
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn mb2wc_sizes_and_truncation() {
        unsafe {
            teb_init();
            let src = b"h\xC3\xA9llo\0";
            assert_eq!(
                MultiByteToWideChar(65001, 0, src.as_ptr(), -1, std::ptr::null_mut(), 0),
                6
            );
            assert_eq!(
                MultiByteToWideChar(65001, 0, src.as_ptr(), 6, std::ptr::null_mut(), 0),
                5
            );
            let mut buf = [0u16; 8];
            assert_eq!(
                MultiByteToWideChar(65001, 0, src.as_ptr(), -1, buf.as_mut_ptr(), 8),
                6
            );
            assert_eq!(&buf[..6], &w("héllo")[..]);
            let mut small = [0u16; 3];
            assert_eq!(
                MultiByteToWideChar(65001, 0, src.as_ptr(), -1, small.as_mut_ptr(), 3),
                0
            );
            assert_eq!(crate::teb::last_error(), 122);
            assert_eq!(small[0], b'h' as u16);
            assert_eq!(
                MultiByteToWideChar(65001, 0, std::ptr::null(), 3, buf.as_mut_ptr(), 8),
                0
            );
            assert_eq!(crate::teb::last_error(), 87);
            assert_eq!(
                MultiByteToWideChar(1234, 0, src.as_ptr(), 3, buf.as_mut_ptr(), 8),
                0
            );
            assert_eq!(
                MultiByteToWideChar(65001, 0x4, src.as_ptr(), 3, buf.as_mut_ptr(), 8),
                0
            );
            assert_eq!(crate::teb::last_error(), 1004);
        }
    }

    #[test]
    fn invalid_utf8() {
        assert_eq!(
            mb_to_wide(65001, 0, b"a\xFFb"),
            Ok(vec![0x61, 0xFFFD, 0x62])
        );
        assert_eq!(mb_to_wide(65001, 8, b"a\xFFb"), Err(1113));
        assert_eq!(mb_to_wide(65001, 0, b"\xE2\x82"), Ok(vec![0xFFFD]));
    }

    #[test]
    fn cp1252() {
        assert_eq!(mb_to_wide(1252, 0, b"\x80\xE9"), Ok(vec![0x20AC, 0xE9]));
        assert_eq!(mb_to_wide(0, 0, b"A"), Ok(vec![0x41]));
        assert_eq!(
            wide_to_mb(1252, 0, &[0x20AC, 0xE9, 0x4E2D], b'?'),
            Ok((vec![0x80, 0xE9, b'?'], true))
        );
        assert_eq!(wide_to_mb(1252, 0, &[0x41], b'?'), Ok((vec![0x41], false)));
    }

    #[test]
    fn wc2mb() {
        unsafe {
            teb_init();
            let s = w("h\u{e9}\u{20ac}");
            assert_eq!(
                WideCharToMultiByte(
                    65001,
                    0,
                    s.as_ptr(),
                    -1,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut()
                ),
                7
            );
            let mut buf = [0u8; 16];
            assert_eq!(
                WideCharToMultiByte(
                    65001,
                    0,
                    s.as_ptr(),
                    -1,
                    buf.as_mut_ptr(),
                    16,
                    std::ptr::null(),
                    std::ptr::null_mut()
                ),
                7
            );
            assert_eq!(&buf[..7], b"h\xC3\xA9\xE2\x82\xAC\0");
            assert_eq!(
                WideCharToMultiByte(
                    65001,
                    0,
                    s.as_ptr(),
                    -1,
                    buf.as_mut_ptr(),
                    4,
                    std::ptr::null(),
                    std::ptr::null_mut()
                ),
                0
            );
            assert_eq!(crate::teb::last_error(), 122);
            let mut used = 0i32;
            assert_eq!(
                WideCharToMultiByte(
                    1252,
                    0,
                    s.as_ptr(),
                    3,
                    buf.as_mut_ptr(),
                    16,
                    std::ptr::null(),
                    &mut used
                ),
                3
            );
            assert_eq!((buf[1], buf[2], used), (0xE9, 0x80, 0));
            let cjk = [0x4E2Du16];
            WideCharToMultiByte(
                1252,
                0,
                cjk.as_ptr(),
                1,
                buf.as_mut_ptr(),
                16,
                std::ptr::null(),
                &mut used,
            );
            assert_eq!((buf[0], used), (b'?', 1));
            // UTF-8 with lone surrogate
            assert_eq!(
                wide_to_mb(65001, 0, &[0xD800], b'?'),
                Ok((vec![0xEF, 0xBF, 0xBD], false))
            );
            assert_eq!(wide_to_mb(65001, 0x80, &[0xD800], b'?'), Err(1113));
        }
    }

    #[test]
    fn compare_and_map() {
        unsafe {
            let a = w("Hello");
            let b = w("hello");
            assert_eq!(
                CompareStringEx(std::ptr::null(), 0, a.as_ptr(), -1, b.as_ptr(), -1, 0, 0, 0),
                1
            );
            assert_eq!(
                CompareStringEx(std::ptr::null(), 1, a.as_ptr(), -1, b.as_ptr(), -1, 0, 0, 0),
                2
            );
            assert_eq!(
                CompareStringEx(
                    std::ptr::null(),
                    0x10,
                    a.as_ptr(),
                    3,
                    b.as_ptr(),
                    4,
                    0,
                    0,
                    0
                ),
                1
            );
            let c = w("hellp");
            assert_eq!(
                CompareStringEx(std::ptr::null(), 1, c.as_ptr(), -1, b.as_ptr(), -1, 0, 0, 0),
                3
            );
            assert_eq!(lstrcmpW(a.as_ptr(), b.as_ptr()), -1);
            assert_eq!(lstrcmpW(a.as_ptr(), a.as_ptr()), 0);
            let mut out = [0u16; 6];
            assert_eq!(
                LCMapStringEx(
                    std::ptr::null(),
                    0x200,
                    b.as_ptr(),
                    -1,
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    0
                ),
                6
            );
            assert_eq!(
                LCMapStringEx(
                    std::ptr::null(),
                    0x200,
                    b.as_ptr(),
                    -1,
                    out.as_mut_ptr(),
                    6,
                    0,
                    0,
                    0
                ),
                6
            );
            assert_eq!(&out[..], &w("HELLO")[..]);
            assert_eq!(
                LCMapStringEx(
                    std::ptr::null(),
                    0x100,
                    a.as_ptr(),
                    -1,
                    out.as_mut_ptr(),
                    6,
                    0,
                    0,
                    0
                ),
                6
            );
            assert_eq!(&out[..], &w("hello")[..]);
        }
    }

    #[test]
    fn string_type_and_cpinfo() {
        unsafe {
            let s = w("aZ1 !");
            let mut t = [0u16; 6];
            assert_eq!(GetStringTypeW(1, s.as_ptr(), 5, t.as_mut_ptr()), 1);
            assert_eq!(t[0], 0x102 | 0x80);
            assert_eq!(t[1], 0x101);
            assert_eq!(t[2], 0x4 | 0x80);
            assert_eq!(t[3], 0x48);
            assert_eq!(t[4], 0x10);
            let mut ci = CpInfo {
                max_char_size: 0,
                default_char: [0; 2],
                lead_byte: [0; 12],
            };
            assert_eq!(GetCPInfo(65001, &mut ci), 1);
            assert_eq!(ci.max_char_size, 4);
            assert_eq!(GetCPInfo(0, &mut ci), 1);
            assert_eq!(ci.max_char_size, 1);
            assert_eq!(std::mem::size_of::<CpInfo>(), 20);
        }
    }

    fn teb_init() {
        unsafe { crate::teb::setup_thread() };
    }
}
