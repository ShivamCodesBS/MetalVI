//! api-ms-win-crt-environment: current directory (the guest's cwd is always the game folder, `G:\`),
//! and the guest's one environment block, shared by the CRT (`getenv`, `_putenv_s`, ...) and
//! kernel32 (`GetEnvironmentVariable*`, `SetEnvironmentVariable*`): both sides read and write
//! the same table, so a variable set through one is seen through the other.
//!
//! The block starts with two variables a Windows process always has; the host's own
//! environment is deliberately not exposed. Names are case-insensitive, as on Windows.

use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex, MutexGuard};

use super::{EINVAL, ENOMEM, ERANGE, set_errno};
use crate::registry::Registry;
use crate::teb::set_last_error;
use crate::util::{cstr, wstr};

const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_ENVVAR_NOT_FOUND: u32 = 203;
/// `_MAX_ENV`: longest name=value the CRT accepts.
const MAX_ENV: usize = 32767;

struct Var {
    wide: Vec<u16>,
    narrow: Vec<u8>,
}

/// Upper-cased name -> variable. Entries are replaced, never edited, so the pointers `getenv`
/// returns stay valid until that variable is next set or removed (as on the CRT).
static ENV: LazyLock<Mutex<BTreeMap<String, Var>>> = LazyLock::new(|| {
    let mut m = BTreeMap::new();
    for (n, v) in [("OS", "Windows_NT"), ("PROCESSOR_ARCHITECTURE", "AMD64")] {
        m.insert(n.to_string(), var(v));
    }
    Mutex::new(m)
});

fn env() -> MutexGuard<'static, BTreeMap<String, Var>> {
    ENV.lock().unwrap_or_else(|e| e.into_inner())
}

fn var(value: &str) -> Var {
    let wide = value.encode_utf16().chain([0]).collect();
    let narrow = value.bytes().chain([0]).collect();
    Var { wide, narrow }
}

fn key(name: &str) -> String {
    name.to_uppercase()
}

/// A name the Win32 and CRT setters accept.
fn valid_name(name: &str) -> bool {
    !name.is_empty() && !name.contains('=')
}

/// Set (`Some`) or remove (`None`) a variable; the name must be valid. False only when a
/// removal found nothing to remove.
fn set(name: &str, value: Option<&str>) -> bool {
    let mut e = env();
    match value {
        Some(v) => {
            e.insert(key(name), var(v));
            true
        }
        None => e.remove(&key(name)).is_some(),
    }
}

/// GetEnvironmentVariable's output rule over a value of `n` units: stored when
/// `size > n`, returning `n`; else the size needed with the terminator, nothing stored.
fn win32_get<T: Copy>(value: Option<&[T]>, buf: *mut T, size: u32) -> u32 {
    let Some(v) = value else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let n = v.len() - 1;
    if (size as usize) <= n || buf.is_null() {
        return (n + 1) as u32;
    }
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), buf, n + 1) };
    n as u32
}

guest_fn! {
    fn GetEnvironmentVariableW(name: *const u16, buf: *mut u16, size: u32) -> u32 {
        if name.is_null() {
            set_last_error(ERROR_ENVVAR_NOT_FOUND);
            return 0;
        }
        let name = unsafe { wstr(name) };
        let e = env();
        win32_get(e.get(&key(&name)).map(|v| v.wide.as_slice()), buf, size)
    }
}

guest_fn! {
    fn GetEnvironmentVariableA(name: *const u8, buf: *mut u8, size: u32) -> u32 {
        if name.is_null() {
            set_last_error(ERROR_ENVVAR_NOT_FOUND);
            return 0;
        }
        let name = unsafe { cstr(name) };
        let e = env();
        win32_get(e.get(&key(&name)).map(|v| v.narrow.as_slice()), buf, size)
    }
}

fn win32_set(name: Option<String>, value: Option<String>) -> i32 {
    let Some(n) = name.filter(|n| valid_name(n)) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if !set(&n, value.as_deref()) {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    }
    1
}

guest_fn! {
    /// A NULL value removes the variable (failing with ERROR_ENVVAR_NOT_FOUND if unset).
    fn SetEnvironmentVariableW(name: *const u16, value: *const u16) -> i32 {
        let (n, v) = unsafe { ((!name.is_null()).then(|| wstr(name)), (!value.is_null()).then(|| wstr(value))) };
        win32_set(n, v)
    }
}

guest_fn! {
    fn SetEnvironmentVariableA(name: *const u8, value: *const u8) -> i32 {
        let (n, v) = unsafe { ((!name.is_null()).then(|| cstr(name)), (!value.is_null()).then(|| cstr(value))) };
        win32_set(n, v)
    }
}

/// The CRT setters: errno EINVAL for bad arguments; an empty value (or `NAME=`) removes the
/// variable, and removing an unset one is not an error.
fn crt_set(name: Option<String>, value: Option<String>) -> i32 {
    let (Some(n), Some(v)) = (name, value) else {
        set_errno(EINVAL);
        return EINVAL;
    };
    if !valid_name(&n) || n.len() + v.len() + 1 >= MAX_ENV {
        set_errno(EINVAL);
        return EINVAL;
    }
    set(&n, (!v.is_empty()).then_some(v.as_str()));
    0
}

/// `_putenv("NAME=value")`.
fn crt_put(arg: Option<String>) -> i32 {
    let Some(a) = arg else {
        set_errno(EINVAL);
        return -1;
    };
    match a.split_once('=') {
        Some((n, v)) if !n.is_empty() && n.len() + v.len() + 1 < MAX_ENV => {
            set(n, (!v.is_empty()).then_some(v));
            0
        }
        _ => {
            set_errno(EINVAL);
            -1
        }
    }
}

guest_fn! {
    fn _putenv_s(name: *const u8, value: *const u8) -> i32 {
        unsafe { crt_set((!name.is_null()).then(|| cstr(name)), (!value.is_null()).then(|| cstr(value))) }
    }
}

guest_fn! {
    fn _wputenv_s(name: *const u16, value: *const u16) -> i32 {
        unsafe { crt_set((!name.is_null()).then(|| wstr(name)), (!value.is_null()).then(|| wstr(value))) }
    }
}

guest_fn! {
    fn _putenv(arg: *const u8) -> i32 {
        crt_put((!arg.is_null()).then(|| unsafe { cstr(arg) }))
    }
}

guest_fn! {
    fn _wputenv(arg: *const u16) -> i32 {
        crt_put((!arg.is_null()).then(|| unsafe { wstr(arg) }))
    }
}

guest_fn! {
    /// Pointer to the value (valid until the variable is next changed), or NULL.
    fn getenv(name: *const u8) -> *const u8 {
        if name.is_null() {
            set_errno(EINVAL);
            return std::ptr::null();
        }
        let n = unsafe { cstr(name) };
        env().get(&key(&n)).map_or(std::ptr::null(), |v| v.narrow.as_ptr())
    }
}

guest_fn! {
    fn _wgetenv(name: *const u16) -> *const u16 {
        if name.is_null() {
            set_errno(EINVAL);
            return std::ptr::null();
        }
        let n = unsafe { wstr(name) };
        env().get(&key(&n)).map_or(std::ptr::null(), |v| v.wide.as_ptr())
    }
}

/// `getenv_s` over units of `T`: `*ret` gets the size needed (with the terminator, 0 if unset).
unsafe fn getenv_s_impl<T: Copy + Default>(
    ret: *mut usize,
    buf: *mut T,
    cap: usize,
    value: Option<&[T]>,
) -> i32 {
    if ret.is_null() || buf.is_null() && cap > 0 {
        set_errno(EINVAL);
        return EINVAL;
    }
    unsafe {
        let Some(v) = value else {
            ret.write_unaligned(0);
            if !buf.is_null() {
                buf.write_unaligned(T::default());
            }
            return 0;
        };
        ret.write_unaligned(v.len());
        if cap == 0 {
            return 0;
        }
        if v.len() > cap {
            buf.write_unaligned(T::default());
            set_errno(ERANGE);
            return ERANGE;
        }
        std::ptr::copy_nonoverlapping(v.as_ptr(), buf, v.len());
    }
    0
}

guest_fn! {
    fn getenv_s(ret: *mut usize, buf: *mut u8, cap: usize, name: *const u8) -> i32 {
        if name.is_null() {
            set_errno(EINVAL);
            return EINVAL;
        }
        let n = unsafe { cstr(name) };
        let e = env();
        unsafe { getenv_s_impl(ret, buf, cap, e.get(&key(&n)).map(|v| v.narrow.as_slice())) }
    }
}

guest_fn! {
    fn _wgetenv_s(ret: *mut usize, buf: *mut u16, cap: usize, name: *const u16) -> i32 {
        if name.is_null() {
            set_errno(EINVAL);
            return EINVAL;
        }
        let n = unsafe { wstr(name) };
        let e = env();
        unsafe { getenv_s_impl(ret, buf, cap, e.get(&key(&n)).map(|v| v.wide.as_slice())) }
    }
}

/// `_dupenv_s` over units of `T`: a `malloc` copy the guest `free`s; unset gives NULL and 0.
unsafe fn dupenv_s_impl<T: Copy>(out: *mut *mut T, count: *mut usize, value: Option<&[T]>) -> i32 {
    if out.is_null() {
        set_errno(EINVAL);
        return EINVAL;
    }
    unsafe {
        out.write_unaligned(std::ptr::null_mut());
        if !count.is_null() {
            count.write_unaligned(0);
        }
        let Some(v) = value else { return 0 };
        let p = libc::malloc(v.len() * size_of::<T>()) as *mut T;
        if p.is_null() {
            set_errno(ENOMEM);
            return ENOMEM;
        }
        std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len());
        out.write_unaligned(p);
        if !count.is_null() {
            count.write_unaligned(v.len());
        }
    }
    0
}

guest_fn! {
    fn _dupenv_s(out: *mut *mut u8, count: *mut usize, name: *const u8) -> i32 {
        if name.is_null() {
            set_errno(EINVAL);
            return EINVAL;
        }
        let n = unsafe { cstr(name) };
        let e = env();
        unsafe { dupenv_s_impl(out, count, e.get(&key(&n)).map(|v| v.narrow.as_slice())) }
    }
}

guest_fn! {
    fn _wdupenv_s(out: *mut *mut u16, count: *mut usize, name: *const u16) -> i32 {
        if name.is_null() {
            set_errno(EINVAL);
            return EINVAL;
        }
        let n = unsafe { wstr(name) };
        let e = env();
        unsafe { dupenv_s_impl(out, count, e.get(&key(&n)).map(|v| v.wide.as_slice())) }
    }
}

const CWD: &str = "G:\\";

guest_fn! {
    /// Wide `getcwd`. A NULL buffer is allocated with `malloc` (at least `maxlen` characters).
    fn _wgetcwd(buf: *mut u16, maxlen: i32) -> *mut u16 {
        let w: Vec<u16> = CWD.encode_utf16().chain([0]).collect();
        unsafe {
            let (dst, cap) = if buf.is_null() {
                let cap = w.len().max(maxlen.max(0) as usize);
                let p = libc::malloc(cap * 2) as *mut u16;
                if p.is_null() {
                    set_errno(ENOMEM);
                    return p;
                }
                (p, cap)
            } else {
                if maxlen <= 0 {
                    set_errno(EINVAL);
                    return std::ptr::null_mut();
                }
                (buf, maxlen as usize)
            };
            if w.len() > cap {
                set_errno(ERANGE);
                if buf.is_null() {
                    libc::free(dst as *mut libc::c_void);
                }
                return std::ptr::null_mut();
            }
            std::ptr::copy_nonoverlapping(w.as_ptr(), dst, w.len());
            dst
        }
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        _wgetcwd,
        GetEnvironmentVariableA,
        GetEnvironmentVariableW,
        SetEnvironmentVariableA,
        SetEnvironmentVariableW,
        _putenv_s,
        _wputenv_s,
        _putenv,
        _wputenv,
        getenv,
        _wgetenv,
        getenv_s,
        _wgetenv_s,
        _dupenv_s,
        _wdupenv_s,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    fn c(s: &str) -> Vec<u8> {
        s.bytes().chain([0]).collect()
    }

    #[test]
    fn one_block_for_crt_and_win32() {
        unsafe {
            crate::teb::setup_thread();
            let (n, v) = (c("XH_ENV_A"), c("hello"));
            // Not set: 0 and ERROR_ENVVAR_NOT_FOUND.
            let mut buf = [0xffu8; 16];
            assert_eq!(GetEnvironmentVariableA(n.as_ptr(), buf.as_mut_ptr(), 16), 0);
            assert_eq!(crate::teb::last_error(), 203);
            // Set through the CRT, read through Win32 (case-insensitively).
            assert_eq!(_putenv_s(n.as_ptr(), v.as_ptr()), 0);
            let lower = c("xh_env_a");
            assert_eq!(
                GetEnvironmentVariableA(lower.as_ptr(), buf.as_mut_ptr(), 16),
                5
            );
            assert_eq!(&buf[..6], b"hello\0");
            // Too small: the size needed, with the terminator, and nothing stored.
            let mut small = [0xffu8; 5];
            assert_eq!(
                GetEnvironmentVariableA(n.as_ptr(), small.as_mut_ptr(), 5),
                6
            );
            assert_eq!(small, [0xff; 5]);
            assert_eq!(
                GetEnvironmentVariableA(n.as_ptr(), std::ptr::null_mut(), 0),
                6
            );
            assert_eq!(
                GetEnvironmentVariableA(n.as_ptr(), small.as_mut_ptr(), 6),
                5
            );
            // Set through Win32, read through the CRT.
            let v2 = c("world!");
            assert_eq!(SetEnvironmentVariableA(n.as_ptr(), v2.as_ptr()), 1);
            let p = getenv(n.as_ptr());
            assert_eq!(cstr(p), "world!");
            let mut wbuf = [0u16; 8];
            assert_eq!(
                GetEnvironmentVariableW(w("Xh_Env_A").as_ptr(), wbuf.as_mut_ptr(), 8),
                6
            );
            assert_eq!(wstr(_wgetenv(w("XH_ENV_A").as_ptr())), "world!");
            // getenv_s / _dupenv_s.
            let (mut ret, mut out) = (0usize, [0u8; 4]);
            assert_eq!(getenv_s(&mut ret, out.as_mut_ptr(), 4, n.as_ptr()), ERANGE);
            assert_eq!((ret, out[0]), (7, 0));
            let mut big = [0u8; 8];
            assert_eq!(getenv_s(&mut ret, big.as_mut_ptr(), 8, n.as_ptr()), 0);
            assert_eq!((ret, &big[..7]), (7, &b"world!\0"[..]));
            let none = c("XH_ENV_NONE");
            assert_eq!(getenv_s(&mut ret, big.as_mut_ptr(), 8, none.as_ptr()), 0);
            assert_eq!((ret, big[0]), (0, 0));
            let (mut dup, mut count) = (std::ptr::null_mut::<u8>(), 0usize);
            assert_eq!(_dupenv_s(&mut dup, &mut count, n.as_ptr()), 0);
            assert_eq!((count, cstr(dup)), (7, "world!".to_string()));
            libc::free(dup as *mut libc::c_void);
            assert_eq!(_dupenv_s(&mut dup, &mut count, none.as_ptr()), 0);
            assert!(dup.is_null() && count == 0);
            // Removal: SetEnvironmentVariable(NULL) once; then it is not found (203).
            assert_eq!(SetEnvironmentVariableA(n.as_ptr(), std::ptr::null()), 1);
            assert!(getenv(n.as_ptr()).is_null());
            assert_eq!(SetEnvironmentVariableA(n.as_ptr(), std::ptr::null()), 0);
            assert_eq!(crate::teb::last_error(), 203);
            // An empty value is a value for Win32 but removes the variable for _putenv_s.
            assert_eq!(SetEnvironmentVariableA(n.as_ptr(), c("").as_ptr()), 1);
            assert_eq!(GetEnvironmentVariableA(n.as_ptr(), buf.as_mut_ptr(), 16), 0);
            assert_eq!(GetEnvironmentVariableA(n.as_ptr(), buf.as_mut_ptr(), 0), 1);
            assert_eq!(_putenv_s(n.as_ptr(), c("").as_ptr()), 0);
            assert!(getenv(n.as_ptr()).is_null());
            assert_eq!(
                _putenv_s(n.as_ptr(), c("").as_ptr()),
                0,
                "removing an unset variable is fine"
            );
        }
    }

    #[test]
    fn bad_names_and_putenv() {
        unsafe {
            crate::teb::setup_thread();
            let v = c("v");
            assert_eq!(_putenv_s(std::ptr::null(), v.as_ptr()), EINVAL);
            assert_eq!(_putenv_s(c("A=B").as_ptr(), v.as_ptr()), EINVAL);
            assert_eq!(_putenv_s(c("").as_ptr(), v.as_ptr()), EINVAL);
            assert_eq!(_putenv_s(c("XH_ENV_B").as_ptr(), std::ptr::null()), EINVAL);
            assert_eq!(SetEnvironmentVariableA(c("A=B").as_ptr(), v.as_ptr()), 0);
            assert_eq!(crate::teb::last_error(), 87);
            assert_eq!(
                SetEnvironmentVariableW(std::ptr::null(), w("v").as_ptr()),
                0
            );
            assert_eq!(crate::teb::last_error(), 87);
            assert_eq!(_putenv(c("XH_ENV_B=1").as_ptr()), 0);
            assert_eq!(cstr(getenv(c("xh_env_b").as_ptr())), "1");
            assert_eq!(_wputenv(w("XH_ENV_B=").as_ptr()), 0);
            assert!(getenv(c("XH_ENV_B").as_ptr()).is_null());
            assert_eq!(_putenv(c("noequals").as_ptr()), -1);
            assert_eq!(cstr(getenv(c("OS").as_ptr())), "Windows_NT");
        }
    }

    #[test]
    fn wgetcwd() {
        unsafe {
            let mut b = [0u16; 8];
            assert_eq!(_wgetcwd(b.as_mut_ptr(), 8), b.as_mut_ptr());
            assert_eq!(crate::util::wstr(b.as_ptr()), "G:\\");
            assert!(_wgetcwd(b.as_mut_ptr(), 3).is_null());
            let p = _wgetcwd(std::ptr::null_mut(), 0);
            assert_eq!(crate::util::wstr(p), "G:\\");
            libc::free(p as *mut libc::c_void);
        }
    }
}
