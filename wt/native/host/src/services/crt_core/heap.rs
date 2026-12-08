//! api-ms-win-crt-heap: malloc family on the host allocator (16-byte aligned, malloc(0) unique non-NULL).

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

use super::{EINVAL, ENOMEM, set_errno};
use crate::registry::Registry;

static NEW_MODE: AtomicI32 = AtomicI32::new(0);
static NEW_HANDLER: AtomicUsize = AtomicUsize::new(0);

/// Run `try_alloc`; on failure, when `_set_new_mode(1)` is active, give the new-handler a chance and retry.
unsafe fn alloc_with_handler(
    size: usize,
    mut try_alloc: impl FnMut() -> *mut c_void,
) -> *mut c_void {
    loop {
        let p = try_alloc();
        if !p.is_null() {
            return p;
        }
        if NEW_MODE.load(Ordering::Relaxed) == 0 || unsafe { _callnewh(size) } == 0 {
            set_errno(ENOMEM);
            return std::ptr::null_mut();
        }
    }
}

guest_fn! {
    fn malloc(size: usize) -> *mut c_void {
        if size > isize::MAX as usize {
            set_errno(ENOMEM);
            return std::ptr::null_mut();
        }
        unsafe { alloc_with_handler(size, || libc::malloc(size)) }
    }
}

guest_fn! {
    fn calloc(count: usize, size: usize) -> *mut c_void {
        let Some(total) = count.checked_mul(size).filter(|t| *t <= isize::MAX as usize) else {
            set_errno(ENOMEM);
            return std::ptr::null_mut();
        };
        unsafe { alloc_with_handler(total, || libc::calloc(count, size)) }
    }
}

guest_fn! {
    fn realloc(p: *mut c_void, size: usize) -> *mut c_void {
        if p.is_null() {
            return unsafe { malloc(size) };
        }
        if size == 0 {
            unsafe { libc::free(p) };
            return std::ptr::null_mut();
        }
        if size > isize::MAX as usize {
            set_errno(ENOMEM);
            return std::ptr::null_mut();
        }
        unsafe { alloc_with_handler(size, || libc::realloc(p, size)) }
    }
}

guest_fn! {
    fn free(p: *mut c_void) {
        if !p.is_null() {
            unsafe { libc::free(p) };
        }
    }
}

guest_fn! {
    /// Returns 1 if the installed new-handler ran and succeeded, 0 if there is none (or it declined).
    fn _callnewh(size: usize) -> i32 {
        let h = NEW_HANDLER.load(Ordering::Acquire);
        if h == 0 {
            return 0;
        }
        (unsafe { crate::cpu::call1(h, size as u64) } as u32 != 0) as i32
    }
}

guest_fn! {
    /// Returns the previous mode; only 0 and 1 are valid.
    fn _set_new_mode(mode: i32) -> i32 {
        if mode != 0 && mode != 1 {
            set_errno(EINVAL);
            return -1;
        }
        NEW_MODE.swap(mode, Ordering::SeqCst)
    }
}

guest_fn! {
    /// Installs the `operator new` failure handler; returns the previous one.
    fn _set_new_handler(h: usize) -> usize {
        NEW_HANDLER.swap(h, Ordering::SeqCst)
    }
}

pub fn register(r: &mut Registry) {
    reg!(
        r,
        malloc,
        calloc,
        realloc,
        free,
        _callnewh,
        _set_new_mode,
        _set_new_handler
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malloc_semantics() {
        unsafe {
            let a = malloc(0);
            let b = malloc(0);
            assert!(!a.is_null() && !b.is_null() && a != b);
            assert_eq!(a as usize % 16, 0);
            let c = calloc(4, 8) as *mut u8;
            assert!((0..32).all(|i| *c.add(i) == 0));
            let d = realloc(std::ptr::null_mut(), 10);
            assert!(!d.is_null());
            let d = realloc(d, 100);
            assert!(!d.is_null());
            assert!(realloc(d, 0).is_null());
            assert!(calloc(usize::MAX, 2).is_null());
            free(a);
            free(b);
            free(c as *mut c_void);
            free(std::ptr::null_mut());
        }
    }

    #[test]
    fn new_mode_and_handler() {
        unsafe {
            assert_eq!(_set_new_mode(2), -1);
            assert_eq!(_callnewh(8), 0);
        }
    }
}
