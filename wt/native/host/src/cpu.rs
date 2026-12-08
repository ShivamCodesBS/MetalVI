//! The CPU seam.
//!
//! Today the guest's x86-64 code runs directly in this process (translated by
//! Rosetta 2), so "entering the guest" is an ordinary indirect call using the
//! Microsoft x64 calling convention, and guest addresses are host addresses.
//!
//! Everything that depends on that fact is meant to live behind two things:
//!   * `guest_fn!` (services/mod.rs) — how the guest calls host services;
//!   * the `call*` functions here — how the host calls guest code
//!     (entry points, DllMain, TLS callbacks, thread starts, callbacks).
//! A native ARM64 backend (static recompiler or JIT) replaces these two and the
//! SIGILL emulation in `crash.rs`; the services, loader, memory layout and
//! graphics layers stay as they are because guest memory is identity-mapped.

#[cfg(target_arch = "x86_64")]
mod direct {
    use std::mem::transmute;

    pub unsafe fn call0(f: usize) -> u64 {
        let f: unsafe extern "win64" fn() -> u64 = unsafe { transmute(f) };
        unsafe { f() }
    }
    pub unsafe fn call1(f: usize, a: u64) -> u64 {
        let f: unsafe extern "win64" fn(u64) -> u64 = unsafe { transmute(f) };
        unsafe { f(a) }
    }
    pub unsafe fn call2(f: usize, a: u64, b: u64) -> u64 {
        let f: unsafe extern "win64" fn(u64, u64) -> u64 = unsafe { transmute(f) };
        unsafe { f(a, b) }
    }
    pub unsafe fn call3(f: usize, a: u64, b: u64, c: u64) -> u64 {
        let f: unsafe extern "win64" fn(u64, u64, u64) -> u64 = unsafe { transmute(f) };
        unsafe { f(a, b, c) }
    }
    pub unsafe fn call4(f: usize, a: u64, b: u64, c: u64, d: u64) -> u64 {
        let f: unsafe extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe { transmute(f) };
        unsafe { f(a, b, c, d) }
    }
    pub unsafe fn call5(f: usize, a: u64, b: u64, c: u64, d: u64, e: u64) -> u64 {
        let f: unsafe extern "win64" fn(u64, u64, u64, u64, u64) -> u64 = unsafe { transmute(f) };
        unsafe { f(a, b, c, d, e) }
    }
    pub unsafe fn call6(f: usize, a: u64, b: u64, c: u64, d: u64, e: u64, g: u64) -> u64 {
        let f: unsafe extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64 =
            unsafe { transmute(f) };
        unsafe { f(a, b, c, d, e, g) }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod direct {
    //! Through the translator (`guest.rs`, `host/fexbridge`): the arguments go into the
    //! guest's registers and stack, and the call returns when the guest function does.
    use crate::guest::call;

    pub unsafe fn call0(f: usize) -> u64 {
        unsafe { call(f, &[]) }
    }
    pub unsafe fn call1(f: usize, a: u64) -> u64 {
        unsafe { call(f, &[a]) }
    }
    pub unsafe fn call2(f: usize, a: u64, b: u64) -> u64 {
        unsafe { call(f, &[a, b]) }
    }
    pub unsafe fn call3(f: usize, a: u64, b: u64, c: u64) -> u64 {
        unsafe { call(f, &[a, b, c]) }
    }
    pub unsafe fn call4(f: usize, a: u64, b: u64, c: u64, d: u64) -> u64 {
        unsafe { call(f, &[a, b, c, d]) }
    }
    pub unsafe fn call5(f: usize, a: u64, b: u64, c: u64, d: u64, e: u64) -> u64 {
        unsafe { call(f, &[a, b, c, d, e]) }
    }
    pub unsafe fn call6(f: usize, a: u64, b: u64, c: u64, d: u64, e: u64, g: u64) -> u64 {
        unsafe { call(f, &[a, b, c, d, e, g]) }
    }
}

pub use direct::*;
