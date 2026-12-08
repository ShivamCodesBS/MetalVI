//! Microsoft-compatible printf engine (the UCRT `__stdio_common_v*printf` family).
//!
//! One formatter, generic over narrow/wide output: it works on 16-bit "units" (narrow output
//! only ever holds 0..=255 in them). The Windows x64 `va_list` is a pointer to consecutive
//! 8-byte slots: integers/pointers by value, doubles as raw bit patterns.
//!
//! Option bits (`options` argument), as in the UCRT headers:
//!   1 LEGACY_VSPRINTF_NULL_TERMINATION (documented `_vsnprintf`: NUL only if the text fits strictly, -1 if it does
//!   not fit), 2 STANDARD_SNPRINTF_BEHAVIOR (C99: would-be length, always terminated), neither: terminated + -1 on
//!   truncation; 4 LEGACY_WIDE_SPECIFIERS,
//!   8 LEGACY_MSVCRT_COMPATIBILITY, 16 LEGACY_THREE_DIGIT_EXPONENTS, 32 STANDARD_ROUNDING.
//! With bit 4 set (what the headers pass by default) `%s`/`%c` in wide functions are wide and
//! `%S`/`%C` narrow; with it clear (ISO behaviour) they are the other way round.
//! Bit 8 is accepted and ignored. Positional `%n$` parameters (the `_p` entry points) are not
//! supported. `%n` is rejected (the CRT's default) with EINVAL.

use super::{EINVAL, ERANGE, Unit, set_errno};
use crate::registry::Registry;

pub const OPT_LEGACY_NULL_TERM: u64 = 1;
pub const OPT_STD_SNPRINTF: u64 = 2;
pub const OPT_LEGACY_WIDE: u64 = 4;
#[allow(dead_code)]
pub const OPT_LEGACY_MSVCRT: u64 = 8;
pub const OPT_THREE_DIGIT_EXP: u64 = 16;
pub const OPT_STD_ROUNDING: u64 = 32;

pub struct Formatted {
    pub out: Vec<u16>,
    /// false when the format was invalid (output so far is still in `out`); errno is already set.
    pub ok: bool,
}

struct Va(*const u64);
impl Va {
    unsafe fn next(&mut self) -> u64 {
        let v = unsafe { self.0.read_unaligned() };
        self.0 = unsafe { self.0.add(1) };
        v
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Len {
    None,
    Hh,
    H,
    L,
    Ll,
    W,
    I32,
    I64,
    IPtr,
    Z,
}

fn push_str(out: &mut Vec<u16>, s: &str) {
    out.extend(s.bytes().map(u16::from));
}

fn push_utf8(out: &mut Vec<u16>, c: char) {
    let mut b = [0u8; 4];
    for x in c.encode_utf8(&mut b).bytes() {
        out.push(x as u16);
    }
}

/// Decode UTF-16 (lone surrogates -> U+FFFD) as chars.
fn utf16_chars(u: &[u16]) -> impl Iterator<Item = char> + '_ {
    char::decode_utf16(u.iter().copied()).map(|r| r.unwrap_or('\u{FFFD}'))
}

/// Narrow bytes -> wide units: UTF-8 where valid, Latin-1 otherwise.
fn narrow_to_wide(b: &[u8], out: &mut Vec<u16>) {
    match std::str::from_utf8(b) {
        Ok(s) => out.extend(s.encode_utf16()),
        Err(_) => out.extend(b.iter().map(|&x| x as u16)),
    }
}

fn pad_into(out: &mut Vec<u16>, body: &[u16], width: usize, left: bool) {
    let fill = width.saturating_sub(body.len());
    if !left {
        out.extend(std::iter::repeat(b' ' as u16).take(fill));
    }
    out.extend_from_slice(body);
    if left {
        out.extend(std::iter::repeat(b' ' as u16).take(fill));
    }
}

// ---------------------------------------------------------------------------------------------
// floating point

fn libc_float(conv: u8, v: f64, prec: Option<usize>, alt: bool) -> String {
    let mut spec = String::from("%");
    if alt {
        spec.push('#');
    }
    if prec.is_some() {
        spec.push_str(".*");
    }
    spec.push(conv as char);
    let cspec = std::ffi::CString::new(spec).unwrap();
    let mut size = 512 + prec.unwrap_or(0);
    loop {
        let mut buf = vec![0u8; size];
        let n = unsafe {
            match prec {
                Some(p) => libc::snprintf(
                    buf.as_mut_ptr() as *mut libc::c_char,
                    size,
                    cspec.as_ptr(),
                    p.min(i32::MAX as usize) as libc::c_int,
                    v,
                ),
                None => libc::snprintf(
                    buf.as_mut_ptr() as *mut libc::c_char,
                    size,
                    cspec.as_ptr(),
                    v,
                ),
            }
        };
        if n < 0 {
            return String::new();
        }
        if (n as usize) < size {
            buf.truncate(n as usize);
            return String::from_utf8_lossy(&buf).into_owned();
        }
        size = n as usize + 1;
    }
}

/// Pad a two-digit exponent ("e+05") to three digits ("e+005").
fn three_digit_exp(s: String) -> String {
    if let Some(pos) = s.rfind(['e', 'E']) {
        let tail = &s[pos + 2..];
        if tail.len() == 2 && tail.bytes().all(|b| b.is_ascii_digit()) {
            return format!("{}0{}", &s[..pos + 2], tail);
        }
    }
    s
}

/// 17 significant decimal digits of |v| (correctly rounded) and the decimal exponent of the first.
fn digits17(v: f64) -> ([u8; 17], i32) {
    if v == 0.0 {
        return ([0; 17], 0);
    }
    let s = libc_float(b'e', v, Some(16), false);
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let mut d = [0u8; 17];
    let mut n = 0;
    for b in m.bytes().filter(u8::is_ascii_digit) {
        if n < 17 {
            d[n] = b - b'0';
            n += 1;
        }
    }
    (d, e.parse().unwrap_or(0))
}

/// Round half-up (on the 17-digit decimal expansion, as the legacy CRT does) to `keep` significant digits.
fn round_sig(d: &[u8; 17], exp: i32, keep: i32) -> (Vec<u8>, i32) {
    if keep < 0 {
        return (Vec::new(), exp);
    }
    if keep == 0 {
        return if d[0] >= 5 {
            (vec![1], exp + 1)
        } else {
            (Vec::new(), exp)
        };
    }
    let keep = keep as usize;
    let mut v = d[..keep].to_vec();
    if d[keep] >= 5 {
        let mut i = keep;
        loop {
            if i == 0 {
                v.insert(0, 1);
                v.truncate(keep);
                return (v, exp + 1);
            }
            i -= 1;
            if v[i] == 9 {
                v[i] = 0;
            } else {
                v[i] += 1;
                break;
            }
        }
    }
    (v, exp)
}

fn dig(d: &[u8], i: i32) -> char {
    if i < 0 {
        '0'
    } else {
        (b'0' + d.get(i as usize).copied().unwrap_or(0)) as char
    }
}

fn fmt_e(d: &[u8], exp: i32, p: usize, alt: bool, upper: bool) -> String {
    let mut s = String::new();
    s.push(dig(d, 0));
    if p > 0 || alt {
        s.push('.');
    }
    for i in 1..=p as i32 {
        s.push(dig(d, i));
    }
    s.push(if upper { 'E' } else { 'e' });
    s.push(if exp < 0 { '-' } else { '+' });
    s.push_str(&format!("{:02}", exp.abs()));
    s
}

fn fmt_f(d: &[u8], exp: i32, p: usize, alt: bool) -> String {
    let mut s = String::new();
    if exp >= 0 {
        for k in 0..=exp {
            s.push(dig(d, k));
        }
    } else {
        s.push('0');
    }
    if p > 0 || alt {
        s.push('.');
    }
    for i in 1..=p as i32 {
        s.push(dig(d, exp + i));
    }
    s
}

fn strip_zeros(s: &str) -> String {
    let (m, e) = match s.find(['e', 'E']) {
        Some(p) => (&s[..p], &s[p..]),
        None => (s, ""),
    };
    let m = if m.contains('.') {
        m.trim_end_matches('0').trim_end_matches('.')
    } else {
        m
    };
    format!("{m}{e}")
}

/// Legacy-rounding e/f/g; None if more than 16 significant digits are wanted (use libc then).
fn legacy_float(conv: u8, v: f64, prec: Option<usize>, alt: bool) -> Option<String> {
    let upper = conv.is_ascii_uppercase();
    let (d, exp) = digits17(v);
    let p = prec.unwrap_or(6);
    match conv.to_ascii_lowercase() {
        b'e' => {
            if p + 1 >= 17 {
                return None;
            }
            let (r, x) = round_sig(&d, exp, p as i32 + 1);
            Some(fmt_e(&r, if v == 0.0 { 0 } else { x }, p, alt, upper))
        }
        b'f' => {
            let keep = exp + 1 + p as i32;
            if keep >= 17 || p > 340 {
                return None;
            }
            if v == 0.0 {
                return Some(fmt_f(&[], 0, p, alt));
            }
            let (r, x) = round_sig(&d, exp, keep);
            Some(fmt_f(&r, x, p, alt))
        }
        b'g' => {
            let pp = if p == 0 { 1 } else { p };
            if pp >= 17 {
                return None;
            }
            let (r, x) = round_sig(&d, exp, pp as i32);
            let x = if v == 0.0 { 0 } else { x };
            let s = if x < -4 || x >= pp as i32 {
                fmt_e(&r, x, pp - 1, alt, upper)
            } else {
                fmt_f(&r, x, (pp as i32 - 1 - x) as usize, alt)
            };
            Some(if alt { s } else { strip_zeros(&s) })
        }
        _ => None,
    }
}

/// Body (no sign, finite, `v` non-negative magnitude) of a floating conversion.
fn float_body(conv: u8, v: f64, prec: Option<usize>, alt: bool, options: u64) -> String {
    let lc = conv.to_ascii_lowercase();
    let prec = if lc == b'a' && prec.is_none() {
        Some(13)
    } else {
        prec
    };
    let s = if lc == b'a' || options & OPT_STD_ROUNDING != 0 {
        None
    } else {
        legacy_float(conv, v, prec, alt)
    };
    let s = s.unwrap_or_else(|| libc_float(conv, v, prec, alt));
    if options & OPT_THREE_DIGIT_EXP != 0 && (lc == b'e' || lc == b'g') {
        three_digit_exp(s)
    } else {
        s
    }
}

// ---------------------------------------------------------------------------------------------
// the engine

unsafe fn read_narrow(p: *const u8, max: Option<usize>) -> Vec<u8> {
    let mut v = Vec::new();
    let mut i = 0;
    while max.is_none_or(|m| i < m) {
        let b = unsafe { p.add(i).read_unaligned() };
        if b == 0 {
            break;
        }
        v.push(b);
        i += 1;
    }
    v
}

unsafe fn read_wide(p: *const u16, max: Option<usize>) -> Vec<u16> {
    let mut v = Vec::new();
    let mut i = 0;
    while max.is_none_or(|m| i < m) {
        let b = unsafe { p.add(i).read_unaligned() };
        if b == 0 {
            break;
        }
        v.push(b);
        i += 1;
    }
    v
}

/// Convert an argument string (narrow or wide) to output units.
fn to_units(wide_out: bool, wide_arg: bool, narrow: &[u8], wide: &[u16], out: &mut Vec<u16>) {
    match (wide_out, wide_arg) {
        (false, false) => out.extend(narrow.iter().map(|&b| b as u16)),
        (true, false) => narrow_to_wide(narrow, out),
        (true, true) => out.extend_from_slice(wide),
        (false, true) => {
            for c in utf16_chars(wide) {
                push_utf8(out, c);
            }
        }
    }
}

/// Format `fmt` (units) with the x64 va_list at `args`. `wide` says whether this is a wide-char entry point.
pub unsafe fn format(wide: bool, options: u64, fmt: &[u16], args: *const u64) -> Formatted {
    let mut out: Vec<u16> = Vec::with_capacity(fmt.len() + 32);
    let mut va = Va(args);
    let legacy_wide = options & OPT_LEGACY_WIDE != 0;
    // Is `%s` / `%c` a wide-argument conversion by default?
    let default_wide = wide && legacy_wide;
    let mut i = 0usize;
    let at = |i: usize| fmt.get(i).copied().unwrap_or(0);
    macro_rules! bad {
        () => {{
            set_errno(EINVAL);
            return Formatted { out, ok: false };
        }};
    }
    while i < fmt.len() {
        let ch = fmt[i];
        i += 1;
        if ch != b'%' as u16 {
            out.push(ch);
            continue;
        }
        let (mut left, mut plus, mut space, mut alt, mut zero) =
            (false, false, false, false, false);
        loop {
            match at(i) {
                0x2D => left = true,
                0x2B => plus = true,
                0x20 => space = true,
                0x23 => alt = true,
                0x30 => zero = true,
                _ => break,
            }
            i += 1;
        }
        let mut width = 0usize;
        if at(i) == b'*' as u16 {
            i += 1;
            let w = unsafe { va.next() } as i32;
            if w < 0 {
                left = true;
            }
            width = (w as i64).unsigned_abs() as usize;
        } else {
            while (0x30..=0x39).contains(&at(i)) {
                width = width
                    .saturating_mul(10)
                    .saturating_add((at(i) - 0x30) as usize);
                i += 1;
            }
        }
        if width > (1 << 26) {
            bad!();
        }
        let mut prec: Option<usize> = None;
        if at(i) == b'.' as u16 {
            i += 1;
            if at(i) == b'*' as u16 {
                i += 1;
                let p = unsafe { va.next() } as i32;
                if p >= 0 {
                    prec = Some(p as usize);
                }
            } else {
                let mut p = 0usize;
                while (0x30..=0x39).contains(&at(i)) {
                    p = p.saturating_mul(10).saturating_add((at(i) - 0x30) as usize);
                    i += 1;
                }
                prec = Some(p);
            }
        }
        if prec.is_some_and(|p| p > (1 << 26)) {
            bad!();
        }
        let len = match at(i) as u8 as char {
            'h' if at(i) < 128 => {
                if at(i + 1) == b'h' as u16 {
                    i += 2;
                    Len::Hh
                } else {
                    i += 1;
                    Len::H
                }
            }
            'l' if at(i) < 128 => {
                if at(i + 1) == b'l' as u16 {
                    i += 2;
                    Len::Ll
                } else {
                    i += 1;
                    Len::L
                }
            }
            'j' if at(i) < 128 => {
                i += 1;
                Len::Ll
            }
            'z' | 't' if at(i) < 128 => {
                i += 1;
                Len::Z
            }
            'L' if at(i) < 128 => {
                i += 1;
                Len::None
            }
            'w' if at(i) < 128 => {
                i += 1;
                Len::W
            }
            'I' if at(i) < 128 => {
                if at(i + 1) == b'3' as u16 && at(i + 2) == b'2' as u16 {
                    i += 3;
                    Len::I32
                } else if at(i + 1) == b'6' as u16 && at(i + 2) == b'4' as u16 {
                    i += 3;
                    Len::I64
                } else {
                    i += 1;
                    Len::IPtr
                }
            }
            _ => Len::None,
        };
        if i >= fmt.len() {
            // incomplete specification at the end of the format: stop
            break;
        }
        let conv = at(i);
        i += 1;
        if conv >= 128 {
            bad!();
        }
        let conv = conv as u8;
        match conv {
            b'%' => out.push(b'%' as u16),
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' => {
                let raw = unsafe { va.next() };
                let signed = matches!(conv, b'd' | b'i');
                let bits = match len {
                    Len::Hh => 8,
                    Len::H => 16,
                    Len::Ll | Len::I64 | Len::IPtr | Len::Z => 64,
                    _ => 32,
                };
                let (neg, mag) = if signed {
                    let sv: i64 = match bits {
                        8 => raw as i8 as i64,
                        16 => raw as i16 as i64,
                        32 => raw as i32 as i64,
                        _ => raw as i64,
                    };
                    (sv < 0, sv.unsigned_abs())
                } else {
                    (
                        false,
                        match bits {
                            8 => raw as u8 as u64,
                            16 => raw as u16 as u64,
                            32 => raw as u32 as u64,
                            _ => raw,
                        },
                    )
                };
                let mut digits = match conv {
                    b'o' => format!("{mag:o}"),
                    b'x' => format!("{mag:x}"),
                    b'X' => format!("{mag:X}"),
                    _ => format!("{mag}"),
                };
                if prec == Some(0) && mag == 0 {
                    digits.clear();
                }
                let mut prefix = String::new();
                if signed {
                    if neg {
                        prefix.push('-');
                    } else if plus {
                        prefix.push('+');
                    } else if space {
                        prefix.push(' ');
                    }
                } else if alt && mag != 0 && matches!(conv, b'x' | b'X') {
                    prefix.push_str(if conv == b'x' { "0x" } else { "0X" });
                }
                let mut zeros = prec.map_or(0, |p| p.saturating_sub(digits.len()));
                if conv == b'o' && alt && zeros == 0 && !digits.starts_with('0') {
                    zeros = 1;
                }
                let used = prefix.len() + zeros + digits.len();
                if !left && zero && prec.is_none() {
                    zeros += width.saturating_sub(used);
                }
                let mut body: Vec<u16> = Vec::new();
                push_str(&mut body, &prefix);
                body.extend(std::iter::repeat(b'0' as u16).take(zeros));
                push_str(&mut body, &digits);
                pad_into(&mut out, &body, width, left);
            }
            b'c' | b'C' => {
                let is_wide_arg = match len {
                    Len::L | Len::W => true,
                    Len::H => false,
                    _ => default_wide == (conv == b'c'),
                };
                let raw = unsafe { va.next() };
                let mut body = Vec::new();
                if is_wide_arg {
                    to_units(wide, true, &[], &[raw as u16], &mut body);
                } else {
                    to_units(wide, false, &[raw as u8], &[], &mut body);
                }
                pad_into(&mut out, &body, width, left);
            }
            b's' | b'S' => {
                let is_wide_arg = match len {
                    Len::L | Len::W => true,
                    Len::H => false,
                    _ => default_wide == (conv == b's'),
                };
                let p = unsafe { va.next() };
                let mut body = Vec::new();
                if p == 0 {
                    push_str(&mut body, "(null)");
                } else if is_wide_arg {
                    let w = unsafe { read_wide(p as *const u16, prec) };
                    to_units(wide, true, &[], &w, &mut body);
                } else {
                    let n = unsafe { read_narrow(p as *const u8, prec) };
                    to_units(wide, false, &n, &[], &mut body);
                }
                pad_into(&mut out, &body, width, left);
            }
            b'Z' => {
                // ANSI_STRING / UNICODE_STRING { u16 Length (bytes); u16 MaximumLength; PVOID Buffer at +8 }
                let p = unsafe { va.next() } as *const u8;
                let mut body = Vec::new();
                if p.is_null() {
                    push_str(&mut body, "(null)");
                } else {
                    let (l, buf) = unsafe {
                        (
                            p.cast::<u16>().read_unaligned() as usize,
                            p.add(8).cast::<usize>().read_unaligned(),
                        )
                    };
                    if buf == 0 || l == 0 {
                        push_str(&mut body, "(null)");
                    } else if len == Len::W {
                        let w = unsafe { std::slice::from_raw_parts(buf as *const u16, l / 2) }
                            .to_vec();
                        to_units(wide, true, &[], &w, &mut body);
                    } else {
                        let n = unsafe { std::slice::from_raw_parts(buf as *const u8, l) }.to_vec();
                        to_units(wide, false, &n, &[], &mut body);
                    }
                }
                pad_into(&mut out, &body, width, left);
            }
            b'p' => {
                let raw = unsafe { va.next() };
                let mut body = Vec::new();
                push_str(&mut body, &format!("{raw:016X}"));
                pad_into(&mut out, &body, width, left);
            }
            b'n' => bad!(),
            b'e' | b'E' | b'f' | b'F' | b'g' | b'G' | b'a' | b'A' => {
                let v = f64::from_bits(unsafe { va.next() });
                let neg = v.is_sign_negative();
                let mut prefix = String::new();
                if neg {
                    prefix.push('-');
                } else if plus {
                    prefix.push('+');
                } else if space {
                    prefix.push(' ');
                }
                let upper = conv.is_ascii_uppercase();
                let mut zero_ok = zero && !left;
                let mut body = if v.is_nan() {
                    zero_ok = false;
                    let bits = v.to_bits();
                    let s = if bits & 0x0007_FFFF_FFFF_FFFF == 0 && neg {
                        "nan(ind)"
                    } else if bits & 0x0008_0000_0000_0000 == 0 {
                        "nan(snan)"
                    } else {
                        "nan"
                    };
                    s.to_string()
                } else if v.is_infinite() {
                    zero_ok = false;
                    "inf".to_string()
                } else {
                    float_body(conv, v.abs(), prec, alt, options)
                };
                if upper && (v.is_nan() || v.is_infinite()) {
                    body = body.to_ascii_uppercase();
                }
                // "0x" of %a stays in front of zero padding
                let mut head = prefix;
                if conv.to_ascii_lowercase() == b'a'
                    && (body.starts_with("0x") || body.starts_with("0X"))
                {
                    head.push_str(&body[..2]);
                    body = body[2..].to_string();
                }
                let used = head.len() + body.len();
                let mut z = 0;
                if zero_ok {
                    z = width.saturating_sub(used);
                }
                let mut b: Vec<u16> = Vec::new();
                push_str(&mut b, &head);
                b.extend(std::iter::repeat(b'0' as u16).take(z));
                push_str(&mut b, &body);
                pad_into(&mut out, &b, width, left);
            }
            _ => bad!(),
        }
    }
    Formatted { out, ok: true }
}

// ---------------------------------------------------------------------------------------------
// public convenience wrappers for other families

unsafe fn units_of<T: Unit>(p: *const T) -> Vec<u16> {
    let mut v = Vec::new();
    if p.is_null() {
        return v;
    }
    let mut i = 0;
    loop {
        let u = unsafe { p.add(i).read_unaligned() }.to_u16();
        if u == 0 {
            return v;
        }
        v.push(u);
        i += 1;
    }
}

/// Narrow printf into a byte vector. `args` is a Windows x64 `va_list`. None on an invalid format.
#[allow(dead_code)]
pub unsafe fn format_narrow(options: u64, fmt: *const u8, args: *const u64) -> Option<Vec<u8>> {
    let f = unsafe { units_of(fmt) };
    let r = unsafe { format(false, options, &f, args) };
    r.ok.then(|| r.out.iter().map(|&u| u as u8).collect())
}

/// Wide printf into a UTF-16 vector.
#[allow(dead_code)]
pub unsafe fn format_wide(options: u64, fmt: *const u16, args: *const u64) -> Option<Vec<u16>> {
    let f = unsafe { units_of(fmt) };
    let r = unsafe { format(true, options, &f, args) };
    r.ok.then_some(r.out)
}

// ---------------------------------------------------------------------------------------------
// buffer entry points

const TRUNCATE: usize = usize::MAX;

unsafe fn put<T: Unit>(buf: *mut T, units: &[u16], n: usize) {
    for (i, &u) in units.iter().take(n).enumerate() {
        unsafe { buf.add(i).write_unaligned(T::from_u16(u)) };
    }
}

unsafe fn put_nul<T: Unit>(buf: *mut T, at: usize) {
    unsafe { buf.add(at).write_unaligned(T::from_u16(0)) };
}

/// `__stdio_common_v[s]printf`: legacy / standard-snprintf semantics.
unsafe fn sprintf_common<T: Unit>(
    options: u64,
    buf: *mut T,
    count: usize,
    fmt: *const T,
    args: *const u64,
) -> i32 {
    if fmt.is_null() || (buf.is_null() && count != 0) {
        set_errno(EINVAL);
        return -1;
    }
    let f = unsafe { units_of(fmt) };
    let r = unsafe { format(T::WIDE, options, &f, args) };
    if !r.ok {
        if !buf.is_null() && count > 0 {
            unsafe { put_nul(buf, 0) };
        }
        return -1;
    }
    let len = r.out.len();
    if len > i32::MAX as usize {
        set_errno(EINVAL);
        return -1;
    }
    if options & OPT_STD_SNPRINTF != 0 {
        if count > 0 {
            let n = len.min(count - 1);
            unsafe {
                put(buf, &r.out, n);
                put_nul(buf, n);
            }
        }
        return len as i32;
    }
    if buf.is_null() {
        return len as i32;
    }
    if options & OPT_LEGACY_NULL_TERM != 0 {
        // documented `_vsnprintf`: NUL only when the text fits strictly; -1 when it does not fit at all
        let n = len.min(count);
        unsafe { put(buf, &r.out, n) };
        if len < count {
            unsafe { put_nul(buf, len) };
        }
        return if len > count { -1 } else { len as i32 };
    }
    // neither bit: always terminated, truncating; -1 on truncation
    if count == 0 {
        return if len == 0 { 0 } else { -1 };
    }
    let n = len.min(count - 1);
    unsafe {
        put(buf, &r.out, n);
        put_nul(buf, n);
    }
    if len >= count { -1 } else { len as i32 }
}

/// `__stdio_common_v[s]printf_s`: bounds-checked; zeroes the buffer and fails with ERANGE on overflow.
unsafe fn sprintf_s_common<T: Unit>(
    options: u64,
    buf: *mut T,
    count: usize,
    fmt: *const T,
    args: *const u64,
) -> i32 {
    if buf.is_null() || count == 0 || fmt.is_null() {
        set_errno(EINVAL);
        return -1;
    }
    let f = unsafe { units_of(fmt) };
    let r = unsafe { format(T::WIDE, options, &f, args) };
    if !r.ok {
        unsafe { put_nul(buf, 0) };
        return -1;
    }
    let len = r.out.len();
    if len >= count || len > i32::MAX as usize {
        unsafe { put_nul(buf, 0) };
        set_errno(ERANGE);
        return -1;
    }
    unsafe {
        put(buf, &r.out, len);
        put_nul(buf, len);
    }
    len as i32
}

/// `__stdio_common_v[s]nprintf_s` (`_vsnprintf_s`, with `_TRUNCATE` support).
unsafe fn snprintf_s_common<T: Unit>(
    options: u64,
    buf: *mut T,
    count: usize,
    max: usize,
    fmt: *const T,
    args: *const u64,
) -> i32 {
    if buf.is_null() || count == 0 || fmt.is_null() {
        set_errno(EINVAL);
        return -1;
    }
    let f = unsafe { units_of(fmt) };
    let r = unsafe { format(T::WIDE, options, &f, args) };
    if !r.ok {
        unsafe { put_nul(buf, 0) };
        return -1;
    }
    let len = r.out.len();
    if max == TRUNCATE {
        if len < count {
            unsafe {
                put(buf, &r.out, len);
                put_nul(buf, len);
            }
            return len as i32;
        }
        unsafe {
            put(buf, &r.out, count - 1);
            put_nul(buf, count - 1);
        }
        return -1;
    }
    let n = len.min(max);
    if n >= count {
        unsafe { put_nul(buf, 0) };
        set_errno(ERANGE);
        return -1;
    }
    unsafe {
        put(buf, &r.out, n);
        put_nul(buf, n);
    }
    if len > max { -1 } else { len as i32 }
}

guest_fn! { fn __stdio_common_vsprintf(options: u64, buf: *mut u8, count: usize, fmt: *const u8, _locale: usize, args: *const u64) -> i32 {
    unsafe { sprintf_common::<u8>(options, buf, count, fmt, args) }
} }
guest_fn! { fn __stdio_common_vswprintf(options: u64, buf: *mut u16, count: usize, fmt: *const u16, _locale: usize, args: *const u64) -> i32 {
    unsafe { sprintf_common::<u16>(options, buf, count, fmt, args) }
} }
guest_fn! { fn __stdio_common_vsprintf_s(options: u64, buf: *mut u8, count: usize, fmt: *const u8, _locale: usize, args: *const u64) -> i32 {
    unsafe { sprintf_s_common::<u8>(options, buf, count, fmt, args) }
} }
guest_fn! { fn __stdio_common_vswprintf_s(options: u64, buf: *mut u16, count: usize, fmt: *const u16, _locale: usize, args: *const u64) -> i32 {
    unsafe { sprintf_s_common::<u16>(options, buf, count, fmt, args) }
} }
guest_fn! { fn __stdio_common_vsnprintf_s(options: u64, buf: *mut u8, count: usize, max: usize, fmt: *const u8, _locale: usize, args: *const u64) -> i32 {
    unsafe { snprintf_s_common::<u8>(options, buf, count, max, fmt, args) }
} }
guest_fn! { fn __stdio_common_vsnwprintf_s(options: u64, buf: *mut u16, count: usize, max: usize, fmt: *const u16, _locale: usize, args: *const u64) -> i32 {
    unsafe { snprintf_s_common::<u16>(options, buf, count, max, fmt, args) }
} }

pub fn register(r: &mut Registry) {
    reg!(
        r,
        __stdio_common_vsprintf,
        __stdio_common_vswprintf,
        __stdio_common_vsprintf_s,
        __stdio_common_vswprintf_s,
        __stdio_common_vsnprintf_s,
        __stdio_common_vsnwprintf_s
    );
}
