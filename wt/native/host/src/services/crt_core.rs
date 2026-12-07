//! Service family: crt_core — the UCRT (`ucrtbase.dll`) runtime, heap, string, convert, utility,
//! time, locale, environment and math sets. See services/mod.rs for conventions.
//!
//! Policy decisions shared by the submodules:
//!   * Only the "C" locale exists. Narrow multibyte text is treated as UTF-8 (code page 65001);
//!     `___mb_cur_max_func` still reports 1 so inline `isXXX` macros use the `__pctype_func` table.
//!   * Local time is UTC (no time-zone database is exposed to the guest).
//!   * Secure (`_s`) functions return the error code and reset the destination; they never call
//!     the invalid-parameter handler.

use std::cell::UnsafeCell;

use crate::registry::Registry;

mod convert;
mod env;
mod heap;
mod locale;
mod math;
mod runtime;
mod string;
mod time;
mod utility;

pub(crate) const EINVAL: i32 = 22;
pub(crate) const ERANGE: i32 = 34;
pub(crate) const ENOMEM: i32 = 12;
pub(crate) const EILSEQ: i32 = 42;
pub(crate) const STRUNCATE: i32 = 80;

thread_local! {
    static ERRNO: UnsafeCell<i32> = const { UnsafeCell::new(0) };
}

/// Address of the calling thread's `errno` (stable for the thread's lifetime).
pub(crate) fn errno_ptr() -> *mut i32 {
    ERRNO.with(|c| c.get())
}

pub(crate) fn set_errno(e: i32) {
    unsafe { errno_ptr().write(e) }
}

pub(crate) fn get_errno() -> i32 {
    unsafe { errno_ptr().read() }
}

pub fn register(r: &mut Registry) {
    runtime::register(r);
    heap::register(r);
    string::register(r);
    convert::register(r);
    utility::register(r);
    time::register(r);
    locale::register(r);
    env::register(r);
    math::register(r);
}

#[cfg(test)]
mod tests {
    #[test]
    fn registers_every_family_function() {
        let mut r = Registry::default();
        super::register(&mut r);
        assert_eq!(r.len(), 187);
    }

    use super::Registry;
}
