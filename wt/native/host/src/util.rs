//! Guest string helpers. Guest `wchar_t` is UTF-16 (16-bit); narrow strings are treated as UTF-8/Latin-1.

/// Read a NUL-terminated UTF-16 string.
pub unsafe fn wstr(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    let mut n = 0;
    while unsafe { p.add(n).read_unaligned() } != 0 {
        n += 1;
    }
    unsafe { wstr_n(p, n) }
}

pub unsafe fn wstr_n(p: *const u16, n: usize) -> String {
    let v: Vec<u16> = (0..n)
        .map(|i| unsafe { p.add(i).read_unaligned() })
        .collect();
    String::from_utf16_lossy(&v)
}

/// Read a NUL-terminated narrow string (lossy UTF-8).
pub unsafe fn cstr(p: *const u8) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe {
        std::ffi::CStr::from_ptr(p as *const libc::c_char)
            .to_string_lossy()
            .into_owned()
    }
}

/// Write `s` as NUL-terminated UTF-16 into a buffer of `cap` code units, truncating.
/// Returns the number of code units written, not counting the terminator.
pub unsafe fn write_wstr(dst: *mut u16, cap: usize, s: &str) -> usize {
    if dst.is_null() || cap == 0 {
        return 0;
    }
    let mut n = 0;
    for u in s.encode_utf16() {
        if n + 1 >= cap {
            break;
        }
        unsafe { dst.add(n).write_unaligned(u) };
        n += 1;
    }
    unsafe { dst.add(n).write_unaligned(0) };
    n
}

/// Write `s` as a NUL-terminated narrow string into a buffer of `cap` bytes, truncating.
pub unsafe fn write_cstr(dst: *mut u8, cap: usize, s: &str) -> usize {
    if dst.is_null() || cap == 0 {
        return 0;
    }
    let b = s.as_bytes();
    let n = b.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), dst, n);
        dst.add(n).write(0);
    }
    n
}
