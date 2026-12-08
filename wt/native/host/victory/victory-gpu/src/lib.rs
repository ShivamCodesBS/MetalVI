//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).
// xhost: what only the Windows half uses is unused off Windows; the vendored code keeps its shape.
#![cfg_attr(not(windows), allow(unused, deprecated))]

/// In the tests: the type of a method the tests call out of one of our
/// interface tables (`object::slot`): the guest's convention on x86-64, the
/// function's own (C) where the guest is translated, `slot` then handing
/// out the function behind the slot's stub.
#[cfg(all(test, target_arch = "x86_64"))]
macro_rules! test_fn {
    (fn($($t:ty),* $(,)?) $(-> $r:ty)?) => { extern "win64" fn($($t),*) $(-> $r)? };
}
#[cfg(all(test, not(target_arch = "x86_64")))]
macro_rules! test_fn {
    (fn($($t:ty),* $(,)?) $(-> $r:ty)?) => { extern "C" fn($($t),*) $(-> $r)? };
}

#[cfg(windows)]
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
pub mod fence;
pub mod frame;
#[cfg(windows)]
mod host;
// xhost: the "no host backend" mode; the seam a Metal backend plugs into is documented there.
#[cfg(not(windows))]
pub mod null;
// xhost: the Metal host backend, which plugs into that seam on macOS (`XH_GPU=null` turns it off).
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod land;
pub mod list;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod object;
#[cfg(windows)]
mod picked;
pub mod pipeline;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
// xhost: the rectangle expansion is the Metal backend's too.
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod memory;
#[cfg(any(windows, target_os = "macos"))]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod shadow;
pub mod signature;
mod switch;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texback;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod tiles;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;

#[cfg(windows)]
pub use host::on_failure;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}
#[cfg(windows)]
pub use inplace::{
    title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view,
};
#[cfg(not(windows))]
pub use null::{kernel_will_write, kernel_writing, title_memory_written};
#[cfg(windows)]
pub use watch::{
    kernel_writing, title_memory_allocated, title_memory_freed, title_memory_reading,
    title_memory_remapped, title_memory_remapping, title_memory_splitting, title_memory_unmapping,
    title_memory_written, writing as kernel_will_write,
};
