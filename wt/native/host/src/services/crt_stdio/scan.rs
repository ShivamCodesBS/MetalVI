//! scanf engine (`__stdio_common_vsscanf` / `__stdio_common_vswscanf`).
//!
//! Options: bit 1 `_CRT_INTERNAL_SCANF_SECURECRT` (each `%c`/`%s`/`%[` destination is followed by a
//! buffer size in the va_list), bit 2 `LEGACY_WIDE_SPECIFIERS` (`%s`/`%c` wide in wide functions),
//! bit 4 `LEGACY_MSVCRT_COMPATIBILITY` (ignored).

use super::{EINVAL, ERANGE, set_errno};
use crate::registry::Registry;

pub const SCANF_SECURECRT: u64 = 1;
pub const SCANF_LEGACY_WIDE: u64 = 2;
const EOF: i32 = -1;

#[derive(Clone, Copy, PartialEq)]
enum Sz {
    Default,
    Hh,
    H,
    L,
    Ll,
    Cap,
    W,
}

fn is_space(u: u16) -> bool {
    matches!(u, 9..=13 | 32)
}

struct Va(*const u64);
impl Va {
    unsafe fn next(&mut self) -> u64 {
        let v = unsafe { self.0.read_unaligned() };
        self.0 = unsafe { self.0.add(1) };
        v
    }
}

unsafe fn store_int(p: u64, sz: Sz, v: u64) {
    if p == 0 {
        return;
    }
    unsafe {
        match sz {
            Sz::Hh => (p as *mut u8).write_unaligned(v as u8),
            Sz::H => (p as *mut u16).write_unaligned(v as u16),
            Sz::Ll | Sz::W => (p as *mut u64).write_unaligned(v),
            _ => (p as *mut u32).write_unaligned(v as u32),
        }
    }
}

/// Write `units` to a narrow or wide destination (no terminator).
unsafe fn store_str(dst: u64, wide_dst: bool, units: &[u16], nul: bool) {
    if dst == 0 {
        return;
    }
    unsafe {
        if wide_dst {
            let d = dst as *mut u16;
            for (i, &u) in units.iter().enumerate() {
                d.add(i).write_unaligned(u);
            }
            if nul {
                d.add(units.len()).write_unaligned(0);
            }
        } else {
            let d = dst as *mut u8;
            let mut n = 0;
            for &u in units {
                if u < 0x80 {
                    d.add(n).write_unaligned(u as u8);
                    n += 1;
                } else {
                    let mut b = [0u8; 4];
                    let c = char::from_u32(u as u32).unwrap_or('?');
                    for x in c.encode_utf8(&mut b).bytes() {
                        d.add(n).write_unaligned(x);
                        n += 1;
                    }
                }
            }
            if nul {
                d.add(n).write_unaligned(0);
            }
        }
    }
}

fn dst_bytes_needed(wide_dst: bool, units: &[u16], nul: bool) -> usize {
    let n: usize = if wide_dst {
        units.len()
    } else {
        units
            .iter()
            .map(|&u| {
                if u < 0x80 {
                    1
                } else {
                    char::from_u32(u as u32).map_or(1, |c| c.len_utf8())
                }
            })
            .sum()
    };
    n + nul as usize
}

pub unsafe fn scan(wide: bool, options: u64, input: &[u16], fmt: &[u16], args: *const u64) -> i32 {
    let mut va = Va(args);
    let secure = options & SCANF_SECURECRT != 0;
    let default_wide = wide && options & SCANF_LEGACY_WIDE != 0;
    let mut pos = 0usize;
    let mut assigned = 0i32;
    let mut i = 0usize;
    let at = |i: usize| fmt.get(i).copied().unwrap_or(0);
    let peek = |pos: usize| input.get(pos).copied();
    // Returns on matching failure or input failure.
    macro_rules! finish {
        ($input_fail:expr) => {{
            return if $input_fail && assigned == 0 {
                EOF
            } else {
                assigned
            };
        }};
    }
    while i < fmt.len() {
        let fc = fmt[i];
        i += 1;
        if is_space(fc) {
            while peek(pos).is_some_and(is_space) {
                pos += 1;
            }
            continue;
        }
        if fc != b'%' as u16 {
            match peek(pos) {
                None => finish!(true),
                Some(c) if c == fc => pos += 1,
                Some(_) => finish!(false),
            }
            continue;
        }
        let mut suppress = false;
        if at(i) == b'*' as u16 {
            suppress = true;
            i += 1;
        }
        let mut width: Option<usize> = None;
        while (0x30..=0x39).contains(&at(i)) {
            width = Some(
                width
                    .unwrap_or(0)
                    .saturating_mul(10)
                    .saturating_add((at(i) - 0x30) as usize),
            );
            i += 1;
        }
        let mut sz = Sz::Default;
        loop {
            match at(i) as u8 as char {
                'h' if at(i) < 128 => {
                    if at(i + 1) == b'h' as u16 {
                        sz = Sz::Hh;
                        i += 2;
                    } else {
                        sz = Sz::H;
                        i += 1;
                    }
                }
                'l' if at(i) < 128 => {
                    if at(i + 1) == b'l' as u16 {
                        sz = Sz::Ll;
                        i += 2;
                    } else {
                        sz = Sz::L;
                        i += 1;
                    }
                }
                'j' | 'z' | 't' if at(i) < 128 => {
                    sz = Sz::Ll;
                    i += 1;
                }
                'L' if at(i) < 128 => {
                    sz = Sz::Cap;
                    i += 1;
                }
                'w' if at(i) < 128 => {
                    sz = Sz::W;
                    i += 1;
                }
                'I' if at(i) < 128 => {
                    if at(i + 1) == b'6' as u16 && at(i + 2) == b'4' as u16 {
                        sz = Sz::Ll;
                        i += 3;
                    } else if at(i + 1) == b'3' as u16 && at(i + 2) == b'2' as u16 {
                        sz = Sz::Default;
                        i += 3;
                    } else {
                        sz = Sz::Ll;
                        i += 1;
                    }
                }
                _ => break,
            }
        }
        if i >= fmt.len() {
            break;
        }
        let conv = at(i) as u8;
        if at(i) >= 128 {
            finish!(false);
        }
        i += 1;
        match conv {
            b'%' => {
                while peek(pos).is_some_and(is_space) {
                    pos += 1;
                }
                match peek(pos) {
                    None => finish!(true),
                    Some(c) if c == b'%' as u16 => pos += 1,
                    Some(_) => finish!(false),
                }
            }
            b'n' => {
                if !suppress {
                    let p = unsafe { va.next() };
                    unsafe { store_int(p, sz, pos as u64) };
                }
            }
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'p' => {
                while peek(pos).is_some_and(is_space) {
                    pos += 1;
                }
                if peek(pos).is_none() {
                    finish!(true);
                }
                let maxw = width.unwrap_or(usize::MAX);
                let mut used = 0usize;
                let mut neg = false;
                if used < maxw && matches!(peek(pos), Some(0x2B | 0x2D)) {
                    neg = peek(pos) == Some(0x2D);
                    pos += 1;
                    used += 1;
                }
                let mut base: u32 = match conv {
                    b'o' => 8,
                    b'x' | b'X' | b'p' => 16,
                    b'i' => 0,
                    _ => 10,
                };
                let mut ndig = 0usize;
                // optional 0x / leading 0
                if (base == 0 || base == 16) && used < maxw && peek(pos) == Some(b'0' as u16) {
                    if used + 1 < maxw
                        && matches!(peek(pos + 1), Some(0x78 | 0x58))
                        && peek(pos + 2)
                            .is_some_and(|c| (c as u8 as char).is_ascii_hexdigit() && c < 128)
                    {
                        pos += 2;
                        used += 2;
                        base = 16;
                    } else if base == 0 {
                        base = 8;
                    }
                }
                if base == 0 {
                    base = 10;
                }
                let mut val: u64 = 0;
                while used < maxw {
                    let d = match peek(pos) {
                        Some(c) if c < 128 => (c as u8 as char).to_digit(base),
                        _ => None,
                    };
                    match d {
                        Some(d) => {
                            val = val.wrapping_mul(base as u64).wrapping_add(d as u64);
                            pos += 1;
                            used += 1;
                            ndig += 1;
                        }
                        None => break,
                    }
                }
                if ndig == 0 {
                    finish!(peek(pos).is_none());
                }
                if neg {
                    val = val.wrapping_neg();
                }
                if !suppress {
                    let p = unsafe { va.next() };
                    let s = if conv == b'p' { Sz::Ll } else { sz };
                    unsafe { store_int(p, s, val) };
                    assigned += 1;
                }
            }
            b'e' | b'E' | b'f' | b'F' | b'g' | b'G' | b'a' | b'A' => {
                while peek(pos).is_some_and(is_space) {
                    pos += 1;
                }
                if peek(pos).is_none() {
                    finish!(true);
                }
                let maxw = width.unwrap_or(usize::MAX);
                let mut tok = String::new();
                let take =
                    |pos: &mut usize, tok: &mut String, f: &dyn Fn(char, &str) -> bool| -> bool {
                        if tok.len() < maxw {
                            if let Some(c) = input
                                .get(*pos)
                                .copied()
                                .filter(|&c| c < 128)
                                .map(|c| c as u8 as char)
                            {
                                if f(c, tok) {
                                    tok.push(c);
                                    *pos += 1;
                                    return true;
                                }
                            }
                        }
                        false
                    };
                take(&mut pos, &mut tok, &|c, _| c == '+' || c == '-');
                let lower = |pos: usize, s: &str| -> bool {
                    s.chars().enumerate().all(|(k, ch)| {
                        input.get(pos + k).is_some_and(|&c| {
                            c < 128 && (c as u8 as char).to_ascii_lowercase() == ch
                        })
                    })
                };
                let special = if lower(pos, "infinity") {
                    Some(8)
                } else if lower(pos, "inf") {
                    Some(3)
                } else if lower(pos, "nan") {
                    Some(3)
                } else {
                    None
                };
                let mut ok = false;
                if let Some(n) = special {
                    let n = n.min(maxw.saturating_sub(tok.len()));
                    for _ in 0..n {
                        let c = input[pos] as u8 as char;
                        tok.push(c);
                        pos += 1;
                    }
                    ok = true;
                } else {
                    let mut nd = 0;
                    while take(&mut pos, &mut tok, &|c, _| c.is_ascii_digit()) {
                        nd += 1;
                    }
                    if take(&mut pos, &mut tok, &|c, t| c == '.' && !t.contains('.')) {
                        while take(&mut pos, &mut tok, &|c, _| c.is_ascii_digit()) {
                            nd += 1;
                        }
                    }
                    if nd > 0 {
                        ok = true;
                        // exponent only if complete
                        if matches!(peek(pos), Some(0x65 | 0x45)) && tok.len() + 1 < maxw {
                            let save = (pos, tok.len());
                            take(&mut pos, &mut tok, &|c, _| c == 'e' || c == 'E');
                            take(&mut pos, &mut tok, &|c, _| c == '+' || c == '-');
                            let mut ed = 0;
                            while take(&mut pos, &mut tok, &|c, _| c.is_ascii_digit()) {
                                ed += 1;
                            }
                            if ed == 0 {
                                pos = save.0;
                                tok.truncate(save.1);
                            }
                        }
                    }
                }
                if !ok {
                    finish!(peek(pos).is_none());
                }
                let v: f64 = tok.parse().unwrap_or(0.0);
                if !suppress {
                    let p = unsafe { va.next() };
                    if p != 0 {
                        unsafe {
                            if sz == Sz::L || sz == Sz::Cap {
                                (p as *mut f64).write_unaligned(v);
                            } else {
                                (p as *mut f32).write_unaligned(v as f32);
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b'c' | b'C' | b's' | b'S' | b'[' => {
                let is_c = conv == b'c' || conv == b'C';
                let wide_dst = match sz {
                    Sz::L | Sz::W => true,
                    Sz::H => false,
                    _ => default_wide == matches!(conv, b'c' | b's' | b'['),
                };
                // character set for '['
                let mut set: Vec<(u16, u16)> = Vec::new();
                let mut negate = false;
                if conv == b'[' {
                    if at(i) == b'^' as u16 {
                        negate = true;
                        i += 1;
                    }
                    let mut first = true;
                    loop {
                        if i >= fmt.len() {
                            finish!(false);
                        }
                        let c = fmt[i];
                        if c == b']' as u16 && !first {
                            i += 1;
                            break;
                        }
                        first = false;
                        if at(i + 1) == b'-' as u16 && at(i + 2) != b']' as u16 && i + 2 < fmt.len()
                        {
                            set.push((c, fmt[i + 2]));
                            i += 3;
                        } else {
                            set.push((c, c));
                            i += 1;
                        }
                    }
                }
                if conv == b's' || conv == b'S' {
                    while peek(pos).is_some_and(is_space) {
                        pos += 1;
                    }
                }
                if peek(pos).is_none() {
                    finish!(true);
                }
                let maxw = if is_c {
                    width.unwrap_or(1)
                } else {
                    width.unwrap_or(usize::MAX)
                };
                let mut got: Vec<u16> = Vec::new();
                while got.len() < maxw {
                    let Some(c) = peek(pos) else { break };
                    let ok = if is_c {
                        true
                    } else if conv == b'[' {
                        set.iter().any(|&(lo, hi)| c >= lo && c <= hi) != negate
                    } else {
                        !is_space(c)
                    };
                    if !ok {
                        break;
                    }
                    got.push(c);
                    pos += 1;
                }
                if is_c && got.len() < maxw {
                    finish!(true);
                }
                if got.is_empty() {
                    finish!(false);
                }
                if !suppress {
                    let dst = unsafe { va.next() };
                    let nul = !is_c;
                    if secure {
                        let cap = unsafe { va.next() } as u32 as usize;
                        if dst_bytes_needed(wide_dst, &got, nul) > cap {
                            if dst != 0 && cap > 0 {
                                unsafe { store_str(dst, wide_dst, &[], true) };
                            }
                            set_errno(ERANGE);
                            return assigned;
                        }
                    }
                    unsafe { store_str(dst, wide_dst, &got, nul) };
                    assigned += 1;
                }
            }
            _ => {
                set_errno(EINVAL);
                return assigned;
            }
        }
    }
    assigned
}

unsafe fn narrow_input(p: *const u8, count: usize) -> Vec<u16> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < count {
        let b = unsafe { p.add(i).read_unaligned() };
        if b == 0 {
            break;
        }
        v.push(b as u16);
        i += 1;
    }
    v
}

unsafe fn wide_input(p: *const u16, count: usize) -> Vec<u16> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < count {
        let b = unsafe { p.add(i).read_unaligned() };
        if b == 0 {
            break;
        }
        v.push(b);
        i += 1;
    }
    v
}

pub(super) unsafe fn sscanf_narrow(
    options: u64,
    buf: *const u8,
    count: usize,
    fmt: *const u8,
    args: *const u64,
) -> i32 {
    if buf.is_null() || fmt.is_null() {
        set_errno(EINVAL);
        return EOF;
    }
    let input = unsafe { narrow_input(buf, count) };
    let f = unsafe { narrow_input(fmt, usize::MAX) };
    unsafe { scan(false, options, &input, &f, args) }
}

pub(super) unsafe fn sscanf_wide(
    options: u64,
    buf: *const u16,
    count: usize,
    fmt: *const u16,
    args: *const u64,
) -> i32 {
    if buf.is_null() || fmt.is_null() {
        set_errno(EINVAL);
        return EOF;
    }
    let input = unsafe { wide_input(buf, count) };
    let f = unsafe { wide_input(fmt, usize::MAX) };
    unsafe { scan(true, options, &input, &f, args) }
}

guest_fn! { fn __stdio_common_vsscanf(options: u64, buf: *const u8, count: usize, fmt: *const u8, _locale: usize, args: *const u64) -> i32 {
    unsafe { sscanf_narrow(options, buf, count, fmt, args) }
} }
guest_fn! { fn __stdio_common_vswscanf(options: u64, buf: *const u16, count: usize, fmt: *const u16, _locale: usize, args: *const u64) -> i32 {
    unsafe { sscanf_wide(options, buf, count, fmt, args) }
} }

pub fn register(r: &mut Registry) {
    reg!(r, __stdio_common_vsscanf, __stdio_common_vswscanf);
}
