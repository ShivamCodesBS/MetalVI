//! A stand-in for the `windows-sys` items the ported console layer uses.
//!
//! The vendored VIctory crates call a handful of Win32 functions on objects
//! the title also sees (events it waits on, handles it closes). On this host
//! those objects live in `xenora_host`'s handle table, so the same names are
//! provided here, with `windows-sys`' module layout and signatures, on top of
//! the services the title itself is bound to. The crates name this one
//! `windows_sys` where they are not built for Windows.
//!
//! Only what the kept modules use is here; add an item when a module needs it.
#![allow(non_snake_case, non_camel_case_types, clippy::missing_safety_doc)]

pub mod Win32 {
    pub mod Foundation {
        use std::ffi::c_void;

        pub type HANDLE = *mut c_void;
        pub type BOOL = i32;

        pub unsafe fn CloseHandle(handle: HANDLE) -> BOOL {
            unsafe { xenora_host::handles::CloseHandle(handle as u64) }
        }
    }

    pub mod System {
        pub mod Threading {
            use super::super::Foundation::{BOOL, HANDLE};
            use std::ffi::c_void;

            pub const INFINITE: u32 = u32::MAX;

            pub unsafe fn CreateEventW(
                attributes: *const c_void,
                manual_reset: BOOL,
                initial_state: BOOL,
                name: *const u16,
            ) -> HANDLE {
                unsafe {
                    xenora_host::services::sync::CreateEventW(
                        attributes as u64,
                        manual_reset,
                        initial_state,
                        name,
                    ) as HANDLE
                }
            }

            pub unsafe fn SetEvent(event: HANDLE) -> BOOL {
                unsafe { xenora_host::services::sync::SetEvent(event as u64) }
            }

            pub unsafe fn ResetEvent(event: HANDLE) -> BOOL {
                unsafe { xenora_host::services::sync::ResetEvent(event as u64) }
            }

            pub unsafe fn WaitForSingleObject(handle: HANDLE, milliseconds: u32) -> u32 {
                unsafe {
                    xenora_host::services::sync::WaitForSingleObject(handle as u64, milliseconds)
                }
            }
        }
    }
}
