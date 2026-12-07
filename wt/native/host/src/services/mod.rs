//! Host implementations of functions the guest imports.
//!
//! Conventions (keep these so the CPU backend stays swappable — see cpu.rs):
//!   * Define guest-callable functions with `guest_fn!`; it applies the guest
//!     calling convention (Microsoft x64 today). Never write `extern "win64"`
//!     by hand in a service file.
//!   * Guest pointers are host pointers (identity mapping). Guest `wchar_t` is
//!     16 bits; guest `long` is 32 bits; `BOOL` is i32; `HANDLE`/`SIZE_T` are 64-bit.
//!   * Each family lives in its own file with `pub fn register(r: &mut Registry)`,
//!     listed in `register_all` below. Register with `reg!(r, FuncA, FuncB, ...)`,
//!     which uses the Rust function name as the import name.
//!   * Report Win32 errors with `teb::set_last_error`.

use crate::registry::Registry;

#[macro_export]
#[cfg(target_arch = "x86_64")]
macro_rules! guest_fn {
    ($(#[$m:meta])* fn $name:ident($($arg:ident : $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        $(#[$m])*
        #[allow(non_snake_case, clippy::missing_safety_doc, clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) $(-> $ret)? $body
    };
}

/// Where the guest's code is translated (`guest.rs`): the function itself is a native one,
/// and beside it, in a module of its own name, `marshal` takes its arguments out of the
/// guest's registers and puts its result back. `reg!` registers a stub for that.
#[cfg(not(target_arch = "x86_64"))]
#[macro_export]
macro_rules! guest_fn {
    ($(#[$m:meta])* fn $name:ident($($arg:ident : $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        $(#[$m])*
        #[allow(non_snake_case, clippy::missing_safety_doc, clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name($($arg: $ty),*) $(-> $ret)? $body
        #[allow(non_snake_case, unused_imports, clippy::missing_safety_doc)]
        pub mod $name {
            use super::*;
            pub static ENTRY: $crate::guest::Entry = $crate::guest::Entry::new(marshal, super::$name as *const ());
            pub unsafe fn marshal(frame: &mut $crate::guest::Frame) {
                #[allow(unused_mut, unused_variables)]
                let mut slot = 0usize;
                $( let $arg = unsafe { <$ty as $crate::guest::Arg>::take(frame, &mut slot) }; )*
                let result = unsafe { super::$name($($arg),*) };
                $crate::guest::Ret::put(result, frame);
            }
        }
    };
}

/// The address the guest calls for a host function: the function's own (x86-64), or its
/// record's (elsewhere).
#[macro_export]
macro_rules! guest_addr {
    ($name:ident) => {
        $crate::guest::addr!($name)
    };
}

#[macro_export]
macro_rules! reg {
    ($r:expr, $($name:ident),* $(,)?) => {
        $( $r.add(stringify!($name), $crate::guest_addr!($name)); )*
    };
}

mod basics;
pub mod crt_core;
pub mod crt_stdio;
pub mod file;
pub mod memory;
pub mod net_media;
pub mod seh;
pub mod sync;
pub mod sys_misc;
pub mod thread;

pub fn register_all(r: &mut Registry) {
    crate::handles::register(r);
    basics::register(r);
    crt_core::register(r);
    crt_stdio::register(r);
    file::register(r);
    memory::register(r);
    net_media::register(r);
    seh::register(r);
    sync::register(r);
    sys_misc::register(r);
    thread::register(r);
}

#[cfg(test)]
mod tests {
    /// Two families must never register the same name: the later silently replaces the earlier.
    #[test]
    fn register_all_has_no_duplicate_names() {
        let mut r = crate::registry::Registry::default();
        super::register_all(&mut r);
        assert!(r.len() > 500, "suspiciously few services: {}", r.len());
        assert_eq!(r.duplicates(), &[] as &[String], "registered twice");
    }
}
