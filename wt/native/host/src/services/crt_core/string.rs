//! api-ms-win-crt-string: narrow and UTF-16 string functions and ctype in the "C" locale.

use std::sync::OnceLock;

use super::{EINVAL, ENOMEM, ERANGE, STRUNCATE, set_errno};
use crate::registry::Registry;

const TRUNCATE: usize = usize::MAX;

unsafe fn slen(p: *const u8) -> usize {
    let mut n = 0;
    while unsafe { p.add(n).read() } != 0 {
        n += 1;
    }
    n
}

pub(super) unsafe fn wlen(p: *const u16) -> usize {
    let mut n = 0;
    while unsafe { p.add(n).read_unaligned() } != 0 {
        n += 1;
    }
    n
}

/// Length of `p` looking at no more than `max` units.
unsafe fn slen_max(p: *const u8, max: usize) -> usize {
    let mut n = 0;
    while n < max && unsafe { p.add(n).read() } != 0 {
        n += 1;
    }
    n
}

unsafe fn wlen_max(p: *const u16, max: usize) -> usize {
    let mut n = 0;
    while n < max && unsafe { p.add(n).read_unaligned() } != 0 {
        n += 1;
    }
    n
}

// ---------------------------------------------------------------- ctype ("C" locale)

pub(super) const UPPER: u16 = 0x1;
pub(super) const LOWER: u16 = 0x2;
pub(super) const DIGIT: u16 = 0x4;
pub(super) const SPACE: u16 = 0x8;
pub(super) const PUNCT: u16 = 0x10;
pub(super) const CONTROL: u16 = 0x20;
pub(super) const BLANK: u16 = 0x40;
pub(super) const HEX: u16 = 0x80;
pub(super) const ALPHA: u16 = 0x100;

/// `_pctype`-style table: 257 entries, index 0 is for EOF (-1); `ctype_table()` points at entry 1.
pub(super) fn ctype_table() -> *const u16 {
    static T: OnceLock<usize> = OnceLock::new();
    *T.get_or_init(|| {
        let mut t = vec![0u16; 257];
        for c in 0..128usize {
            let b = c as u8;
            let mut m = 0u16;
            if b.is_ascii_uppercase() {
                m |= UPPER | ALPHA;
            }
            if b.is_ascii_lowercase() {
                m |= LOWER | ALPHA;
            }
            if b.is_ascii_digit() {
                m |= DIGIT;
            }
            if matches!(b, 9..=13 | b' ') {
                m |= SPACE;
            }
            if b.is_ascii_punctuation() {
                m |= PUNCT;
            }
            if b < 32 || b == 127 {
                m |= CONTROL;
            }
            if b == b' ' || b == b'\t' {
                m |= BLANK;
            }
            if b.is_ascii_hexdigit() {
                m |= HEX;
            }
            t[c + 1] = m;
        }
        let p = Box::leak(t.into_boxed_slice()).as_ptr();
        unsafe { p.add(1) as usize }
    }) as *const u16
}

fn class(c: i32, mask: u16) -> i32 {
    if !(-1..=255).contains(&c) {
        return 0;
    }
    (unsafe { ctype_table().offset(c as isize).read() } & mask != 0) as i32
}

guest_fn! { fn isalnum(c: i32) -> i32 { class(c, ALPHA | DIGIT) } }
guest_fn! { fn isalpha(c: i32) -> i32 { class(c, ALPHA) } }
guest_fn! { fn isdigit(c: i32) -> i32 { class(c, DIGIT) } }
guest_fn! { fn islower(c: i32) -> i32 { class(c, LOWER) } }
guest_fn! { fn isspace(c: i32) -> i32 { class(c, SPACE) } }
guest_fn! { fn isupper(c: i32) -> i32 { class(c, UPPER) } }
guest_fn! { fn isxdigit(c: i32) -> i32 { class(c, HEX) } }

fn lower(c: i32) -> i32 {
    if (b'A' as i32..=b'Z' as i32).contains(&c) {
        c + 32
    } else {
        c
    }
}

guest_fn! { fn tolower(c: i32) -> i32 { lower(c) } }
guest_fn! { fn toupper(c: i32) -> i32 { if (b'a' as i32..=b'z' as i32).contains(&c) { c - 32 } else { c } } }

fn wch(c: u32) -> Option<char> {
    char::from_u32(c)
}

// Wide classification: Unicode-aware (the UCRT consults the OS tables for every wide character).
guest_fn! { fn iswalnum(c: u32) -> i32 { wch(c).is_some_and(|ch| ch.is_alphanumeric()) as i32 } }
guest_fn! { fn iswdigit(c: u32) -> i32 { ((c < 128 && (c as u8).is_ascii_digit()) || (c >= 256 && wch(c).is_some_and(|ch| ch.is_numeric()))) as i32 } }
guest_fn! { fn iswspace(c: u32) -> i32 { (matches!(c, 9..=13 | 32 | 0x85 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000)) as i32 } }
guest_fn! { fn iswxdigit(c: u32) -> i32 { (c < 128 && (c as u8).is_ascii_hexdigit() || (0xFF10..=0xFF19).contains(&c) || (0xFF21..=0xFF26).contains(&c) || (0xFF41..=0xFF46).contains(&c)) as i32 } }

fn wlower(c: u16) -> u16 {
    if c < 128 {
        return lower(c as i32) as u16;
    }
    match char::from_u32(c as u32).map(|ch| ch.to_lowercase()) {
        Some(mut it) => match (it.next(), it.next()) {
            (Some(l), None) if (l as u32) < 0x10000 => l as u32 as u16,
            _ => c,
        },
        None => c,
    }
}

// ---------------------------------------------------------------- narrow basics

guest_fn! {
    fn strlen(s: *const u8) -> usize { unsafe { slen(s) } }
}

guest_fn! {
    /// Length of `s` up to `count` bytes (internal helper exported by the UCRT).
    fn __strncnt(s: *const u8, count: usize) -> usize { unsafe { slen_max(s, count) } }
}

guest_fn! {
    fn strcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
        unsafe { std::ptr::copy(src, dst, slen(src) + 1) };
        dst
    }
}

guest_fn! {
    fn strcat(dst: *mut u8, src: *const u8) -> *mut u8 {
        unsafe { std::ptr::copy(src, dst.add(slen(dst)), slen(src) + 1) };
        dst
    }
}

guest_fn! {
    fn strncpy(dst: *mut u8, src: *const u8, count: usize) -> *mut u8 {
        unsafe {
            let n = slen_max(src, count);
            std::ptr::copy(src, dst, n);
            std::ptr::write_bytes(dst.add(n), 0, count - n);
        }
        dst
    }
}

guest_fn! {
    fn strncat(dst: *mut u8, src: *const u8, count: usize) -> *mut u8 {
        unsafe {
            let n = slen_max(src, count);
            let end = dst.add(slen(dst));
            std::ptr::copy(src, end, n);
            end.add(n).write(0);
        }
        dst
    }
}

fn sign(a: i32) -> i32 {
    a.signum()
}

guest_fn! {
    fn strcmp(a: *const u8, b: *const u8) -> i32 {
        let mut i = 0;
        loop {
            let (x, y) = unsafe { (a.add(i).read(), b.add(i).read()) };
            if x != y {
                return sign(x as i32 - y as i32);
            }
            if x == 0 {
                return 0;
            }
            i += 1;
        }
    }
}

guest_fn! {
    fn strncmp(a: *const u8, b: *const u8, count: usize) -> i32 {
        for i in 0..count {
            let (x, y) = unsafe { (a.add(i).read(), b.add(i).read()) };
            if x != y {
                return sign(x as i32 - y as i32);
            }
            if x == 0 {
                break;
            }
        }
        0
    }
}

guest_fn! {
    fn _stricmp(a: *const u8, b: *const u8) -> i32 {
        let mut i = 0;
        loop {
            let (x, y) = unsafe { (lower(a.add(i).read() as i32), lower(b.add(i).read() as i32)) };
            if x != y || x == 0 {
                return x - y;
            }
            i += 1;
        }
    }
}

guest_fn! {
    fn _strnicmp(a: *const u8, b: *const u8, count: usize) -> i32 {
        for i in 0..count {
            let (x, y) = unsafe { (lower(a.add(i).read() as i32), lower(b.add(i).read() as i32)) };
            if x != y || x == 0 {
                return x - y;
            }
        }
        0
    }
}

unsafe fn in_set(set: *const u8, c: u8) -> bool {
    let mut i = 0;
    loop {
        let s = unsafe { set.add(i).read() };
        if s == 0 {
            return false;
        }
        if s == c {
            return true;
        }
        i += 1;
    }
}

guest_fn! {
    fn strcspn(s: *const u8, set: *const u8) -> usize {
        let mut i = 0;
        loop {
            let c = unsafe { s.add(i).read() };
            if c == 0 || unsafe { in_set(set, c) } {
                return i;
            }
            i += 1;
        }
    }
}

guest_fn! {
    fn strpbrk(s: *const u8, set: *const u8) -> *const u8 {
        let mut i = 0;
        loop {
            let c = unsafe { s.add(i).read() };
            if c == 0 {
                return std::ptr::null();
            }
            if unsafe { in_set(set, c) } {
                return unsafe { s.add(i) };
            }
            i += 1;
        }
    }
}

/// Shared tokenizer: returns the next token (NUL-terminated in place) and updates `*ctx`.
unsafe fn tok_next(s: *mut u8, delim: *const u8, ctx: *mut *mut u8) -> *mut u8 {
    unsafe {
        let mut p = if s.is_null() { ctx.read() } else { s };
        if p.is_null() {
            return std::ptr::null_mut();
        }
        while p.read() != 0 && in_set(delim, p.read()) {
            p = p.add(1);
        }
        if p.read() == 0 {
            ctx.write(p);
            return std::ptr::null_mut();
        }
        let start = p;
        while p.read() != 0 && !in_set(delim, p.read()) {
            p = p.add(1);
        }
        if p.read() != 0 {
            p.write(0);
            p = p.add(1);
        }
        ctx.write(p);
        start
    }
}

thread_local! {
    static STRTOK_STATE: std::cell::Cell<*mut u8> = const { std::cell::Cell::new(std::ptr::null_mut()) };
}

guest_fn! {
    fn strtok(s: *mut u8, delim: *const u8) -> *mut u8 {
        if delim.is_null() || (s.is_null() && STRTOK_STATE.get().is_null()) {
            set_errno(EINVAL);
            return std::ptr::null_mut();
        }
        let mut ctx = STRTOK_STATE.get();
        let r = unsafe { tok_next(s, delim, &mut ctx) };
        STRTOK_STATE.set(ctx);
        r
    }
}

guest_fn! {
    fn strtok_s(s: *mut u8, delim: *const u8, ctx: *mut *mut u8) -> *mut u8 {
        if delim.is_null() || ctx.is_null() || (s.is_null() && unsafe { ctx.read().is_null() }) {
            set_errno(EINVAL);
            return std::ptr::null_mut();
        }
        unsafe { tok_next(s, delim, ctx) }
    }
}

// ---------------------------------------------------------------- narrow secure

guest_fn! {
    fn strcpy_s(dst: *mut u8, size: usize, src: *const u8) -> i32 {
        if dst.is_null() || size == 0 {
            return EINVAL;
        }
        if src.is_null() {
            unsafe { dst.write(0) };
            return EINVAL;
        }
        unsafe {
            let n = slen(src);
            if n + 1 > size {
                dst.write(0);
                return ERANGE;
            }
            std::ptr::copy(src, dst, n + 1);
        }
        0
    }
}

guest_fn! {
    fn strcat_s(dst: *mut u8, size: usize, src: *const u8) -> i32 {
        if dst.is_null() || size == 0 {
            return EINVAL;
        }
        unsafe {
            let d = slen_max(dst, size);
            if d == size {
                dst.write(0);
                return EINVAL; // destination not terminated within its size
            }
            if src.is_null() {
                dst.write(0);
                return EINVAL;
            }
            let n = slen(src);
            if d + n + 1 > size {
                dst.write(0);
                return ERANGE;
            }
            std::ptr::copy(src, dst.add(d), n + 1);
        }
        0
    }
}

guest_fn! {
    fn strncpy_s(dst: *mut u8, size: usize, src: *const u8, count: usize) -> i32 {
        if count == 0 && dst.is_null() && size == 0 {
            return 0;
        }
        if dst.is_null() || size == 0 {
            return EINVAL;
        }
        if count == 0 {
            unsafe { dst.write(0) };
            return 0;
        }
        if src.is_null() {
            unsafe { dst.write(0) };
            return EINVAL;
        }
        unsafe {
            let (n, truncated) = if count == TRUNCATE {
                let n = slen_max(src, size - 1);
                (n, slen_max(src, size) > size - 1)
            } else {
                let n = slen_max(src, count);
                if n + 1 > size {
                    dst.write(0);
                    return ERANGE;
                }
                (n, false)
            };
            std::ptr::copy(src, dst, n);
            dst.add(n).write(0);
            if truncated { STRUNCATE } else { 0 }
        }
    }
}

// ---------------------------------------------------------------- wide

guest_fn! { fn wcslen(s: *const u16) -> usize { unsafe { wlen(s) } } }

guest_fn! {
    fn wcsnlen(s: *const u16, max: usize) -> usize {
        if s.is_null() { 0 } else { unsafe { wlen_max(s, max) } }
    }
}

guest_fn! {
    fn wcsncpy(dst: *mut u16, src: *const u16, count: usize) -> *mut u16 {
        unsafe {
            let n = wlen_max(src, count);
            std::ptr::copy(src, dst, n);
            for i in n..count {
                dst.add(i).write_unaligned(0);
            }
        }
        dst
    }
}

fn wcmp(a: *const u16, b: *const u16, count: usize, fold: bool) -> i32 {
    let mut i = 0;
    while i < count {
        let (mut x, mut y) = unsafe { (a.add(i).read_unaligned(), b.add(i).read_unaligned()) };
        if fold {
            x = wlower(x);
            y = wlower(y);
        }
        if x != y {
            return if fold {
                x as i32 - y as i32
            } else if x > y {
                1
            } else {
                -1
            };
        }
        if x == 0 {
            break;
        }
        i += 1;
    }
    0
}

guest_fn! { fn wcscmp(a: *const u16, b: *const u16) -> i32 { wcmp(a, b, usize::MAX, false) } }
guest_fn! { fn wcscoll(a: *const u16, b: *const u16) -> i32 { wcmp(a, b, usize::MAX, false) } }
guest_fn! { fn _wcsicoll(a: *const u16, b: *const u16) -> i32 { wcmp(a, b, usize::MAX, true) } }
guest_fn! {
    fn _wcsnicmp(a: *const u16, b: *const u16, count: usize) -> i32 { wcmp(a, b, count, true) }
}

guest_fn! {
    fn _wcsdup(s: *const u16) -> *mut u16 {
        if s.is_null() {
            return std::ptr::null_mut();
        }
        unsafe {
            let bytes = (wlen(s) + 1) * 2;
            let p = libc::malloc(bytes) as *mut u16;
            if p.is_null() {
                set_errno(ENOMEM);
                return p;
            }
            std::ptr::copy_nonoverlapping(s as *const u8, p as *mut u8, bytes);
            p
        }
    }
}

guest_fn! {
    fn wcscpy_s(dst: *mut u16, size: usize, src: *const u16) -> i32 {
        if dst.is_null() || size == 0 {
            return EINVAL;
        }
        if src.is_null() {
            unsafe { dst.write_unaligned(0) };
            return EINVAL;
        }
        unsafe {
            let n = wlen(src);
            if n + 1 > size {
                dst.write_unaligned(0);
                return ERANGE;
            }
            std::ptr::copy(src, dst, n + 1);
        }
        0
    }
}

guest_fn! {
    fn wcscat_s(dst: *mut u16, size: usize, src: *const u16) -> i32 {
        if dst.is_null() || size == 0 {
            return EINVAL;
        }
        unsafe {
            let d = wlen_max(dst, size);
            if d == size {
                dst.write_unaligned(0);
                return EINVAL;
            }
            if src.is_null() {
                dst.write_unaligned(0);
                return EINVAL;
            }
            let n = wlen(src);
            if d + n + 1 > size {
                dst.write_unaligned(0);
                return ERANGE;
            }
            std::ptr::copy(src, dst.add(d), n + 1);
        }
        0
    }
}

guest_fn! {
    fn wcstok_s(s: *mut u16, delim: *const u16, ctx: *mut *mut u16) -> *mut u16 {
        unsafe {
            if delim.is_null() || ctx.is_null() || (s.is_null() && ctx.read().is_null()) {
                set_errno(EINVAL);
                return std::ptr::null_mut();
            }
            let in_wset = |c: u16| {
                let mut i = 0;
                loop {
                    let d = delim.add(i).read_unaligned();
                    if d == 0 {
                        return false;
                    }
                    if d == c {
                        return true;
                    }
                    i += 1;
                }
            };
            let mut p = if s.is_null() { ctx.read() } else { s };
            while p.read_unaligned() != 0 && in_wset(p.read_unaligned()) {
                p = p.add(1);
            }
            if p.read_unaligned() == 0 {
                ctx.write(p);
                return std::ptr::null_mut();
            }
            let start = p;
            while p.read_unaligned() != 0 && !in_wset(p.read_unaligned()) {
                p = p.add(1);
            }
            if p.read_unaligned() != 0 {
                p.write_unaligned(0);
                p = p.add(1);
            }
            ctx.write(p);
            start
        }
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r, isalnum, isalpha, isdigit, islower, isspace, isupper, isxdigit, tolower, toupper,
        iswalnum, iswdigit, iswspace, iswxdigit, strlen, __strncnt, strcpy, strcat, strncpy,
        strncat, strcmp, strncmp, _stricmp, _strnicmp, strcspn, strpbrk, strtok, strtok_s,
        strcpy_s, strcat_s, strncpy_s, wcslen, wcsnlen, wcsncpy, wcscmp, wcscoll, _wcsicoll,
        _wcsnicmp, _wcsdup, wcscpy_s, wcscat_s, wcstok_s
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn ctype_and_case() {
        unsafe {
            assert_eq!(
                (
                    isalpha(b'a' as i32),
                    isalpha(0xE9),
                    isdigit(b'7' as i32),
                    isspace(10),
                    isxdigit(b'F' as i32)
                ),
                (1, 0, 1, 1, 1)
            );
            assert_eq!(
                (
                    isalpha(-1),
                    isalpha(300),
                    isalnum(b'_' as i32),
                    isupper(b'Q' as i32),
                    islower(b'Q' as i32)
                ),
                (0, 0, 0, 1, 0)
            );
            assert_eq!(
                (
                    tolower(b'Q' as i32),
                    toupper(b'q' as i32),
                    toupper(0xE9),
                    tolower(-1)
                ),
                (b'q' as i32, b'Q' as i32, 0xE9, -1)
            );
            let t = ctype_table();
            assert_eq!(t.read() & 0, 0);
            assert_ne!(t.add(b'A' as usize).read() & UPPER, 0);
            assert_eq!(
                (
                    iswalnum(0x4E00),
                    iswdigit(b'5' as u32),
                    iswspace(0x3000),
                    iswxdigit(b'g' as u32),
                    iswalnum(b'-' as u32)
                ),
                (1, 1, 1, 0, 0)
            );
        }
    }

    #[test]
    fn narrow_basics() {
        unsafe {
            let mut buf = [0u8; 32];
            strcpy(buf.as_mut_ptr(), b"abc\0".as_ptr());
            strcat(buf.as_mut_ptr(), b"def\0".as_ptr());
            assert_eq!(&buf[..7], b"abcdef\0");
            strncat(buf.as_mut_ptr(), b"XYZ\0".as_ptr(), 2);
            assert_eq!(&buf[..9], b"abcdefXY\0");
            let mut b2 = [0xFFu8; 6];
            strncpy(b2.as_mut_ptr(), b"hi\0".as_ptr(), 5);
            assert_eq!(&b2, &[b'h', b'i', 0, 0, 0, 0xFF]);
            assert_eq!(strcmp(b"a\0".as_ptr(), b"b\0".as_ptr()), -1);
            assert_eq!(strcmp(b"\xFF\0".as_ptr(), b"a\0".as_ptr()), 1);
            assert_eq!(strncmp(b"abcX\0".as_ptr(), b"abcY\0".as_ptr(), 3), 0);
            assert_eq!(_stricmp(b"HeLLo\0".as_ptr(), b"hello\0".as_ptr()), 0);
            assert!(_stricmp(b"a\0".as_ptr(), b"B\0".as_ptr()) < 0);
            assert_eq!(_strnicmp(b"ABCD\0".as_ptr(), b"abxx\0".as_ptr(), 2), 0);
            assert_eq!(strcspn(b"hello world\0".as_ptr(), b" o\0".as_ptr()), 4);
            let s = b"hello\0";
            assert_eq!(strpbrk(s.as_ptr(), b"lo\0".as_ptr()), s.as_ptr().add(2));
            assert!(strpbrk(s.as_ptr(), b"z\0".as_ptr()).is_null());
            assert_eq!(__strncnt(b"abcdef\0".as_ptr(), 3), 3);
            assert_eq!(__strncnt(b"ab\0".as_ptr(), 9), 2);
        }
    }

    #[test]
    fn tokenizers() {
        unsafe {
            let mut s = *b",,a,b;;c\0";
            let mut ctx = std::ptr::null_mut();
            let mut out = vec![];
            let mut p = strtok_s(s.as_mut_ptr(), b",;\0".as_ptr(), &mut ctx);
            while !p.is_null() {
                out.push(crate::util::cstr(p));
                p = strtok_s(std::ptr::null_mut(), b",;\0".as_ptr(), &mut ctx);
            }
            assert_eq!(out, ["a", "b", "c"]);
            let mut s2 = *b"x y\0";
            let a = strtok(s2.as_mut_ptr(), b" \0".as_ptr());
            assert_eq!(crate::util::cstr(a), "x");
            let b = strtok(std::ptr::null_mut(), b" \0".as_ptr());
            assert_eq!(crate::util::cstr(b), "y");
            assert!(strtok(std::ptr::null_mut(), b" \0".as_ptr()).is_null());
            let mut ws = w("a b");
            let mut wctx = std::ptr::null_mut();
            let d = w(" ");
            let t1 = wcstok_s(ws.as_mut_ptr(), d.as_ptr(), &mut wctx);
            assert_eq!(crate::util::wstr(t1), "a");
            let t2 = wcstok_s(std::ptr::null_mut(), d.as_ptr(), &mut wctx);
            assert_eq!(crate::util::wstr(t2), "b");
            assert!(wcstok_s(std::ptr::null_mut(), d.as_ptr(), &mut wctx).is_null());
        }
    }

    #[test]
    fn secure_narrow() {
        unsafe {
            let mut d = [0x55u8; 8];
            assert_eq!(strcpy_s(d.as_mut_ptr(), 8, b"1234567\0".as_ptr()), 0);
            assert_eq!(strcpy_s(d.as_mut_ptr(), 4, b"1234\0".as_ptr()), ERANGE);
            assert_eq!(d[0], 0);
            assert_eq!(strcpy_s(std::ptr::null_mut(), 4, b"1\0".as_ptr()), EINVAL);
            assert_eq!(strcpy_s(d.as_mut_ptr(), 0, b"1\0".as_ptr()), EINVAL);
            d[0] = b'z';
            assert_eq!(strcpy_s(d.as_mut_ptr(), 8, std::ptr::null()), EINVAL);
            assert_eq!(d[0], 0);

            let mut c = [0u8; 8];
            strcpy(c.as_mut_ptr(), b"abc\0".as_ptr());
            assert_eq!(strcat_s(c.as_mut_ptr(), 8, b"def\0".as_ptr()), 0);
            assert_eq!(strcat_s(c.as_mut_ptr(), 8, b"gh\0".as_ptr()), ERANGE);
            assert_eq!(c[0], 0);
            let mut unt = [b'x'; 4];
            assert_eq!(strcat_s(unt.as_mut_ptr(), 4, b"a\0".as_ptr()), EINVAL);

            let mut n = [0x55u8; 8];
            assert_eq!(strncpy_s(n.as_mut_ptr(), 8, b"abcdef\0".as_ptr(), 3), 0);
            assert_eq!(&n[..4], b"abc\0");
            assert_eq!(
                strncpy_s(n.as_mut_ptr(), 4, b"abcdef\0".as_ptr(), TRUNCATE),
                STRUNCATE
            );
            assert_eq!(&n[..4], b"abc\0");
            assert_eq!(strncpy_s(n.as_mut_ptr(), 4, b"abc\0".as_ptr(), TRUNCATE), 0);
            assert_eq!(
                strncpy_s(n.as_mut_ptr(), 3, b"abcdef\0".as_ptr(), 5),
                ERANGE
            );
            assert_eq!(n[0], 0);
            assert_eq!(strncpy_s(n.as_mut_ptr(), 8, b"abc\0".as_ptr(), 0), 0);
            assert_eq!(strncpy_s(std::ptr::null_mut(), 0, b"abc\0".as_ptr(), 0), 0);
            assert_eq!(
                strncpy_s(std::ptr::null_mut(), 0, b"abc\0".as_ptr(), 1),
                EINVAL
            );
        }
    }

    #[test]
    fn wide_functions() {
        unsafe {
            let a = w("Hello");
            assert_eq!(wcslen(a.as_ptr()), 5);
            assert_eq!(wcsnlen(a.as_ptr(), 3), 3);
            assert_eq!(wcsnlen(std::ptr::null(), 3), 0);
            assert_eq!(wcscmp(a.as_ptr(), w("Hello").as_ptr()), 0);
            assert_eq!(wcscmp(a.as_ptr(), w("Help").as_ptr()), -1);
            assert_eq!(_wcsnicmp(a.as_ptr(), w("HELP").as_ptr(), 3), 0);
            assert_eq!(_wcsicoll(w("\u{c9}").as_ptr(), w("\u{e9}").as_ptr()), 0);
            let dup = _wcsdup(a.as_ptr());
            assert_eq!(crate::util::wstr(dup), "Hello");
            libc::free(dup as *mut c_void);
            let mut d = [0x7777u16; 6];
            assert_eq!(wcscpy_s(d.as_mut_ptr(), 6, a.as_ptr()), 0);
            assert_eq!(wcscat_s(d.as_mut_ptr(), 6, w("!").as_ptr()), ERANGE);
            assert_eq!(d[0], 0);
            assert_eq!(wcscpy_s(d.as_mut_ptr(), 5, a.as_ptr()), ERANGE);
            let mut e = [0x7777u16; 4];
            wcsncpy(e.as_mut_ptr(), w("a").as_ptr(), 3);
            assert_eq!(e, [b'a' as u16, 0, 0, 0x7777]);
        }
    }
}
