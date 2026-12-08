//! api-ms-win-crt-convert: number <-> text and multibyte <-> wide conversions ("C" locale, UTF-8 multibyte).

use super::{EILSEQ, EINVAL, ERANGE, set_errno};
use crate::registry::Registry;

// ---------------------------------------------------------------- integers

struct IntParse {
    neg: bool,
    mag: u64,
    overflow: bool,
    end: usize,
    ok: bool,
}

fn is_space(c: u32) -> bool {
    matches!(c, 9..=13 | 32)
}

fn digit_val(c: u32) -> u32 {
    match c {
        0x30..=0x39 => c - 0x30,
        0x41..=0x5A => c - 0x41 + 10,
        0x61..=0x7A => c - 0x61 + 10,
        _ => 99,
    }
}

/// Scan an integer the way strtol/strtoul/wcsto* do. `get(i)` returns code unit `i` (0 terminates).
fn parse_int(get: &dyn Fn(usize) -> u32, mut base: i32) -> IntParse {
    let mut r = IntParse {
        neg: false,
        mag: 0,
        overflow: false,
        end: 0,
        ok: false,
    };
    let mut i = 0;
    while is_space(get(i)) {
        i += 1;
    }
    match get(i) {
        0x2D => {
            r.neg = true;
            i += 1;
        }
        0x2B => i += 1,
        _ => {}
    }
    let has_hex_prefix =
        get(i) == 0x30 && matches!(get(i + 1), 0x78 | 0x58) && digit_val(get(i + 2)) < 16;
    if base == 0 {
        base = if has_hex_prefix {
            16
        } else if get(i) == 0x30 {
            8
        } else {
            10
        };
    }
    if base == 16 && has_hex_prefix {
        i += 2;
    }
    let b = base as u64;
    let start = i;
    loop {
        let d = digit_val(get(i)) as u64;
        if d >= b {
            break;
        }
        match r.mag.checked_mul(b).and_then(|m| m.checked_add(d)) {
            Some(m) => r.mag = m,
            None => r.overflow = true,
        }
        i += 1;
    }
    if i > start {
        r.ok = true;
        r.end = i;
    }
    r
}

/// Convert a scan to a value of `bits` width; returns the raw 64-bit pattern and whether it was out of range.
fn finish(p: &IntParse, bits: u32, signed: bool) -> (u64, bool) {
    if signed {
        let pos = (1u64 << (bits - 1)) - 1;
        let neg_lim = 1u64 << (bits - 1);
        if p.neg {
            if p.overflow || p.mag > neg_lim {
                ((neg_lim as i64).wrapping_neg() as u64, true)
            } else {
                ((p.mag as i64).wrapping_neg() as u64, false)
            }
        } else if p.overflow || p.mag > pos {
            (pos, true)
        } else {
            (p.mag, false)
        }
    } else {
        let max = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        if p.overflow || p.mag > max {
            (max, true)
        } else if p.neg {
            (p.mag.wrapping_neg() & max, false)
        } else {
            (p.mag, false)
        }
    }
}

unsafe fn int_common<T: Copy>(
    nptr: *const T,
    endptr: *mut *const T,
    base: i32,
    bits: u32,
    signed: bool,
    unit: impl Fn(T) -> u32,
) -> u64 {
    if !endptr.is_null() {
        unsafe { endptr.write_unaligned(nptr) };
    }
    if nptr.is_null() || base == 1 || !(0..=36).contains(&base) {
        set_errno(EINVAL);
        return 0;
    }
    let get = |i: usize| unit(unsafe { nptr.add(i).read_unaligned() });
    let p = parse_int(&get, base);
    if !p.ok {
        return 0;
    }
    if !endptr.is_null() {
        unsafe { endptr.write_unaligned(nptr.add(p.end)) };
    }
    let (v, range) = finish(&p, bits, signed);
    if range {
        set_errno(ERANGE);
    }
    v
}

unsafe fn narrow_int(
    nptr: *const u8,
    endptr: *mut *const u8,
    base: i32,
    bits: u32,
    signed: bool,
) -> u64 {
    unsafe { int_common(nptr, endptr, base, bits, signed, |c| c as u32) }
}

guest_fn! { fn strtol(n: *const u8, e: *mut *const u8, base: i32) -> i32 { unsafe { narrow_int(n, e, base, 32, true) as i32 } } }
guest_fn! { fn strtoul(n: *const u8, e: *mut *const u8, base: i32) -> u32 { unsafe { narrow_int(n, e, base, 32, false) as u32 } } }
guest_fn! { fn strtoll(n: *const u8, e: *mut *const u8, base: i32) -> i64 { unsafe { narrow_int(n, e, base, 64, true) as i64 } } }
guest_fn! { fn strtoull(n: *const u8, e: *mut *const u8, base: i32) -> u64 { unsafe { narrow_int(n, e, base, 64, false) } } }
guest_fn! { fn _strtoi64(n: *const u8, e: *mut *const u8, base: i32) -> i64 { unsafe { narrow_int(n, e, base, 64, true) as i64 } } }
guest_fn! { fn _strtoui64(n: *const u8, e: *mut *const u8, base: i32) -> u64 { unsafe { narrow_int(n, e, base, 64, false) } } }
guest_fn! {
    fn wcstoull(n: *const u16, e: *mut *const u16, base: i32) -> u64 {
        unsafe { int_common(n, e, base, 64, false, |c| c as u32) }
    }
}
guest_fn! { fn atoi(n: *const u8) -> i32 { unsafe { narrow_int(n, std::ptr::null_mut(), 10, 32, true) as i32 } } }
guest_fn! { fn atol(n: *const u8) -> i32 { unsafe { narrow_int(n, std::ptr::null_mut(), 10, 32, true) as i32 } } }
guest_fn! { fn atoll(n: *const u8) -> i64 { unsafe { narrow_int(n, std::ptr::null_mut(), 10, 64, true) as i64 } } }
guest_fn! {
    fn _wtoi(n: *const u16) -> i32 {
        unsafe { int_common(n, std::ptr::null_mut(), 10, 32, true, |c: u16| c as u32) as i32 }
    }
}

guest_fn! {
    /// Radix 2..=36; negative values print with a sign only in radix 10. The caller owns the buffer size.
    fn _itoa(value: i32, buf: *mut u8, radix: i32) -> *mut u8 {
        if buf.is_null() {
            set_errno(EINVAL);
            return std::ptr::null_mut();
        }
        if !(2..=36).contains(&radix) {
            unsafe { buf.write(0) };
            set_errno(EINVAL);
            return buf;
        }
        let (neg, mut v) = if radix == 10 && value < 0 { (true, (value as i64).unsigned_abs()) } else { (false, value as u32 as u64) };
        let mut tmp = [0u8; 40];
        let mut n = 0;
        loop {
            tmp[n] = b"0123456789abcdefghijklmnopqrstuvwxyz"[(v % radix as u64) as usize];
            n += 1;
            v /= radix as u64;
            if v == 0 {
                break;
            }
        }
        let mut o = 0;
        unsafe {
            if neg {
                buf.write(b'-');
                o = 1;
            }
            for k in 0..n {
                buf.add(o + k).write(tmp[n - 1 - k]);
            }
            buf.add(o + n).write(0);
        }
        buf
    }
}

// ---------------------------------------------------------------- floating point

enum Tok {
    Dec(String),
    Hex(f64),
    Inf(bool),
    Nan(bool),
}

fn lc(c: u32) -> u32 {
    if (0x41..=0x5A).contains(&c) {
        c + 32
    } else {
        c
    }
}

fn matches_word(get: &dyn Fn(usize) -> u32, i: usize, w: &str) -> bool {
    w.bytes()
        .enumerate()
        .all(|(k, b)| lc(get(i + k)) == b as u32)
}

fn scan_float(get: &dyn Fn(usize) -> u32) -> Option<(Tok, usize)> {
    let mut i = 0;
    while is_space(get(i)) {
        i += 1;
    }
    let mut neg = false;
    match get(i) {
        0x2D => {
            neg = true;
            i += 1;
        }
        0x2B => i += 1,
        _ => {}
    }
    if matches_word(get, i, "inf") {
        let n = if matches_word(get, i, "infinity") {
            8
        } else {
            3
        };
        return Some((Tok::Inf(neg), i + n));
    }
    if matches_word(get, i, "nan") {
        let mut e = i + 3;
        if get(e) == b'(' as u32 {
            let mut k = e + 1;
            while matches!(get(k), 0x30..=0x39 | 0x41..=0x5A | 0x61..=0x7A | 0x5F) {
                k += 1;
            }
            if get(k) == b')' as u32 {
                e = k + 1;
            }
        }
        return Some((Tok::Nan(neg), e));
    }
    if get(i) == 0x30 && lc(get(i + 1)) == b'x' as u32 {
        let mut k = i + 2;
        let (mut mant, mut exp, mut any, mut seen_dot) = (0u64, 0i64, false, false);
        loop {
            let c = get(k);
            if c == b'.' as u32 && !seen_dot {
                seen_dot = true;
            } else if digit_val(c) < 16 {
                any = true;
                if mant >> 60 == 0 {
                    mant = mant << 4 | digit_val(c) as u64;
                    if seen_dot {
                        exp -= 4;
                    }
                } else if !seen_dot {
                    exp += 4; // digit beyond precision: dropped
                }
            } else {
                break;
            }
            k += 1;
        }
        if any {
            if lc(get(k)) == b'p' as u32 {
                let mut j = k + 1;
                let mut eneg = false;
                match get(j) {
                    0x2D => {
                        eneg = true;
                        j += 1;
                    }
                    0x2B => j += 1,
                    _ => {}
                }
                if (0x30..=0x39).contains(&get(j)) {
                    let mut e = 0i64;
                    while (0x30..=0x39).contains(&get(j)) {
                        e = (e * 10 + (get(j) - 0x30) as i64).min(100_000);
                        j += 1;
                    }
                    exp += if eneg { -e } else { e };
                    k = j;
                }
            }
            let v = unsafe { ldexp_c(mant as f64, exp.clamp(-100_000, 100_000) as i32) };
            return Some((Tok::Hex(if neg { -v } else { v }), k));
        }
        // "0x" with no digits: just the "0"
        return Some((Tok::Dec(if neg { "-0".into() } else { "0".into() }), i + 1));
    }
    let mut s = String::new();
    if neg {
        s.push('-');
    }
    let mut digits = 0;
    while (0x30..=0x39).contains(&get(i)) {
        s.push(get(i) as u8 as char);
        i += 1;
        digits += 1;
    }
    if get(i) == b'.' as u32 {
        let mut k = i + 1;
        let mut frac = String::new();
        while (0x30..=0x39).contains(&get(k)) {
            frac.push(get(k) as u8 as char);
            k += 1;
        }
        if digits > 0 || !frac.is_empty() {
            s.push('.');
            s.push_str(&frac);
            digits += frac.len();
            i = k;
        }
    }
    if digits == 0 {
        return None;
    }
    if lc(get(i)) == b'e' as u32 {
        let mut j = i + 1;
        let mut es = String::from("e");
        if matches!(get(j), 0x2B | 0x2D) {
            es.push(get(j) as u8 as char);
            j += 1;
        }
        if (0x30..=0x39).contains(&get(j)) {
            while (0x30..=0x39).contains(&get(j)) {
                es.push(get(j) as u8 as char);
                j += 1;
            }
            s.push_str(&es);
            i = j;
        }
    }
    Some((Tok::Dec(s), i))
}

unsafe extern "C" {
    #[link_name = "ldexp"]
    fn ldexp_c(x: f64, e: i32) -> f64;
}

/// Parse to f64 or f32 (`single`); returns the value as f64 (an exact f32 widening when `single`).
unsafe fn float_common<T: Copy>(
    nptr: *const T,
    endptr: *mut *const T,
    single: bool,
    unit: impl Fn(T) -> u32,
) -> f64 {
    if !endptr.is_null() {
        unsafe { endptr.write_unaligned(nptr) };
    }
    if nptr.is_null() {
        set_errno(EINVAL);
        return 0.0;
    }
    let get = |i: usize| unit(unsafe { nptr.add(i).read_unaligned() });
    let Some((tok, end)) = scan_float(&get) else {
        return 0.0;
    };
    if !endptr.is_null() {
        unsafe { endptr.write_unaligned(nptr.add(end)) };
    }
    let (v, nonzero_mantissa, finite_text) = match tok {
        Tok::Inf(n) => return if n { f64::NEG_INFINITY } else { f64::INFINITY },
        Tok::Nan(n) => return if n { -f64::NAN } else { f64::NAN },
        Tok::Hex(v) => {
            let v = if single { v as f32 as f64 } else { v };
            (v, v != 0.0, true)
        }
        Tok::Dec(s) => {
            let mant_end = s.find('e').unwrap_or(s.len());
            let nz = s[..mant_end].bytes().any(|b| (b'1'..=b'9').contains(&b));
            let v = if single {
                s.parse::<f32>().map(|f| f as f64).unwrap_or(0.0)
            } else {
                s.parse::<f64>().unwrap_or(0.0)
            };
            (v, nz, true)
        }
    };
    if finite_text && (v.is_infinite() || (v == 0.0 && nonzero_mantissa)) {
        set_errno(ERANGE);
    }
    v
}

guest_fn! { fn strtod(n: *const u8, e: *mut *const u8) -> f64 { unsafe { float_common(n, e, false, |c| c as u32) } } }
guest_fn! { fn strtof(n: *const u8, e: *mut *const u8) -> f32 { unsafe { float_common(n, e, true, |c| c as u32) as f32 } } }
guest_fn! { fn atof(n: *const u8) -> f64 { unsafe { float_common(n, std::ptr::null_mut(), false, |c| c as u32) } } }

// ---------------------------------------------------------------- multibyte

guest_fn! {
    /// `wint_t` result; WEOF (0xFFFF) for EOF or a byte that is not a character on its own (UTF-8).
    fn btowc(c: i32) -> u32 {
        if (0..128).contains(&c) { c as u32 } else { 0xFFFF }
    }
}

guest_fn! {
    /// UTF-16 to UTF-8. With a NULL `dst` returns the byte count needed (excluding NUL). -1 (and EILSEQ) on
    /// an unpaired surrogate.
    fn wcstombs(dst: *mut u8, src: *const u16, count: usize) -> usize {
        if src.is_null() {
            set_errno(EINVAL);
            return usize::MAX;
        }
        let mut i = 0usize;
        let mut out = 0usize;
        loop {
            let u = unsafe { src.add(i).read_unaligned() };
            if u == 0 {
                break;
            }
            let (cp, used) = if (0xD800..0xDC00).contains(&u) {
                let lo = unsafe { src.add(i + 1).read_unaligned() };
                if !(0xDC00..0xE000).contains(&lo) {
                    set_errno(EILSEQ);
                    return usize::MAX;
                }
                (0x10000 + (((u as u32) - 0xD800) << 10) + (lo as u32 - 0xDC00), 2)
            } else if (0xDC00..0xE000).contains(&u) {
                set_errno(EILSEQ);
                return usize::MAX;
            } else {
                (u as u32, 1)
            };
            let mut enc = [0u8; 4];
            let bytes = char::from_u32(cp).unwrap().encode_utf8(&mut enc).as_bytes();
            if !dst.is_null() {
                if out + bytes.len() > count {
                    return out;
                }
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(out), bytes.len()) };
            }
            out += bytes.len();
            i += used;
        }
        if !dst.is_null() && out < count {
            unsafe { dst.add(out).write(0) };
        }
        out
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r, strtol, strtoul, strtoll, strtoull, _strtoi64, _strtoui64, wcstoull, atoi, atol, atoll,
        _wtoi, _itoa, strtod, strtof, atof, btowc, wcstombs
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::crt_core::get_errno;

    fn call_l(s: &[u8], base: i32) -> (i32, usize, i32) {
        set_errno(0);
        let mut end = std::ptr::null();
        let v = unsafe { strtol(s.as_ptr(), &mut end, base) };
        (v, end as usize - s.as_ptr() as usize, get_errno())
    }

    #[test]
    fn strtol_cases() {
        assert_eq!(call_l(b"  -123abc\0", 10), (-123, 6, 0));
        assert_eq!(call_l(b"0x1F\0", 0), (31, 4, 0));
        assert_eq!(call_l(b"0x\0", 16), (0, 1, 0));
        assert_eq!(call_l(b"017\0", 0), (15, 3, 0));
        assert_eq!(call_l(b"zz\0", 36), (36 * 35 + 35, 2, 0));
        assert_eq!(call_l(b"abc\0", 10), (0, 0, 0));
        assert_eq!(call_l(b"2147483647\0", 10), (0x7FFF_FFFF, 10, 0));
        assert_eq!(call_l(b"2147483648\0", 10), (0x7FFF_FFFF, 10, ERANGE));
        assert_eq!(call_l(b"-2147483649\0", 10), (i32::MIN, 11, ERANGE));
        assert_eq!(
            call_l(b"99999999999999999999999\0", 10),
            (0x7FFF_FFFF, 23, ERANGE)
        );
        assert_eq!(call_l(b"1\0", 1).2, EINVAL);
        assert_eq!(call_l(b"1\0", 37).2, EINVAL);
    }

    #[test]
    fn unsigned_and_64() {
        unsafe {
            set_errno(0);
            assert_eq!(
                strtoul(b"4294967295\0".as_ptr(), std::ptr::null_mut(), 10),
                u32::MAX
            );
            assert_eq!(get_errno(), 0);
            assert_eq!(
                strtoul(b"4294967296\0".as_ptr(), std::ptr::null_mut(), 10),
                u32::MAX
            );
            assert_eq!(get_errno(), ERANGE);
            set_errno(0);
            assert_eq!(
                strtoul(b"-1\0".as_ptr(), std::ptr::null_mut(), 10),
                u32::MAX
            );
            assert_eq!(get_errno(), 0);
            assert_eq!(
                strtoll(b"-9223372036854775808\0".as_ptr(), std::ptr::null_mut(), 10),
                i64::MIN
            );
            assert_eq!(get_errno(), 0);
            assert_eq!(
                strtoll(b"9223372036854775808\0".as_ptr(), std::ptr::null_mut(), 10),
                i64::MAX
            );
            assert_eq!(get_errno(), ERANGE);
            set_errno(0);
            assert_eq!(
                strtoull(b"18446744073709551615\0".as_ptr(), std::ptr::null_mut(), 10),
                u64::MAX
            );
            assert_eq!(get_errno(), 0);
            assert_eq!(_strtoui64(b"ff\0".as_ptr(), std::ptr::null_mut(), 16), 255);
            assert_eq!(atoi(b"  42xyz\0".as_ptr()), 42);
            assert_eq!(atol(b"-7\0".as_ptr()), -7);
            assert_eq!(atoll(b"123456789012\0".as_ptr()), 123456789012);
            let w: Vec<u16> = "0x10 ".encode_utf16().chain([0]).collect();
            let mut e = std::ptr::null();
            assert_eq!(wcstoull(w.as_ptr(), &mut e, 0), 16);
            assert_eq!(e.offset_from(w.as_ptr()), 4);
            let w: Vec<u16> = " -55".encode_utf16().chain([0]).collect();
            assert_eq!(_wtoi(w.as_ptr()), -55);
        }
    }

    #[test]
    fn itoa_cases() {
        unsafe {
            let mut b = [0u8; 40];
            _itoa(-255, b.as_mut_ptr(), 10);
            assert_eq!(crate::util::cstr(b.as_ptr()), "-255");
            _itoa(-1, b.as_mut_ptr(), 16);
            assert_eq!(crate::util::cstr(b.as_ptr()), "ffffffff");
            _itoa(0, b.as_mut_ptr(), 2);
            assert_eq!(crate::util::cstr(b.as_ptr()), "0");
            _itoa(i32::MIN, b.as_mut_ptr(), 10);
            assert_eq!(crate::util::cstr(b.as_ptr()), "-2147483648");
        }
    }

    #[test]
    fn floats() {
        unsafe {
            let mut e = std::ptr::null();
            let s = b"  -1.5e3xyz\0";
            assert_eq!(strtod(s.as_ptr(), &mut e), -1500.0);
            assert_eq!(e as usize - s.as_ptr() as usize, 8);
            assert_eq!(atof(b".5\0".as_ptr()), 0.5);
            assert_eq!(atof(b"3.\0".as_ptr()), 3.0);
            let s = b"1e\0";
            assert_eq!(strtod(s.as_ptr(), &mut e), 1.0);
            assert_eq!(e as usize - s.as_ptr() as usize, 1);
            assert_eq!(strtod(b"0x1.8p1\0".as_ptr(), std::ptr::null_mut()), 3.0);
            assert!(strtod(b"-inf\0".as_ptr(), std::ptr::null_mut()) == f64::NEG_INFINITY);
            assert!(strtod(b"NaN\0".as_ptr(), std::ptr::null_mut()).is_nan());
            set_errno(0);
            assert_eq!(
                strtod(b"1e999\0".as_ptr(), std::ptr::null_mut()),
                f64::INFINITY
            );
            assert_eq!(get_errno(), ERANGE);
            set_errno(0);
            assert_eq!(strtod(b"1e-999\0".as_ptr(), std::ptr::null_mut()), 0.0);
            assert_eq!(get_errno(), ERANGE);
            let s = b"abc\0";
            assert_eq!(strtod(s.as_ptr(), &mut e), 0.0);
            assert_eq!(e, s.as_ptr());
            assert_eq!(strtof(b"0.1\0".as_ptr(), std::ptr::null_mut()), 0.1f32);
        }
    }

    #[test]
    fn multibyte() {
        unsafe {
            assert_eq!(btowc(b'A' as i32), 65);
            assert_eq!(btowc(-1), 0xFFFF);
            let w: Vec<u16> = "a\u{e9}\u{1F600}".encode_utf16().chain([0]).collect();
            assert_eq!(wcstombs(std::ptr::null_mut(), w.as_ptr(), 0), 7);
            let mut b = [0xAAu8; 8];
            assert_eq!(wcstombs(b.as_mut_ptr(), w.as_ptr(), 8), 7);
            assert_eq!(&b[..8], "a\u{e9}\u{1F600}\0".as_bytes());
            let mut b = [0xAAu8; 8];
            assert_eq!(wcstombs(b.as_mut_ptr(), w.as_ptr(), 4), 3); // 4-byte emoji does not fit
            assert_eq!(b[3], 0xAA);
            let bad = [0xD800u16, 0];
            set_errno(0);
            assert_eq!(wcstombs(std::ptr::null_mut(), bad.as_ptr(), 0), usize::MAX);
            assert_eq!(get_errno(), EILSEQ);
        }
    }
}
