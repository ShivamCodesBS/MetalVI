//! xenora-host runtime library: loader, guest services and their shared infrastructure.
//! The `xhost` binary (main.rs) is a thin driver; vendored console-API crates link against this.

#![allow(unsafe_op_in_unsafe_fn)]

pub mod bvh_hook;
pub mod cpu;
pub mod crash;
pub mod dbg;
/// The guest calling convention where the guest is translated (the `xh-guest` crate, shared
/// with the vendored crates).
pub use xh_guest as guest;
pub mod handles;
#[cfg(target_arch = "x86_64")]
pub mod insn;
pub mod module;
pub mod mouse_camera;
pub mod patch;
pub mod paths;
pub mod pe;
pub mod prof;
pub mod registry;
pub mod services;
pub mod teb;
pub mod thunk;
pub mod title_settings;
pub mod util;
pub mod world_control;
