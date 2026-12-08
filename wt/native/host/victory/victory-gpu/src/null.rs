//! The "no host backend" mode: every host that is not Windows nor macOS, and
//! macOS with `XH_GPU=null` (otherwise the Metal backend in `metal/` plugs
//! into the seam described below).
//!
//! xhost port note. On Windows the console-side object model in this crate
//! (device, queues, lists, heaps, resources, descriptors, pipelines, fences)
//! is mirrored onto host D3D12 by `host.rs` and its helpers, all behind
//! `#[cfg(windows)]` and one global `host::Host`. Here that half is absent:
//!
//! * resources, heaps and descriptor heaps are plain title memory
//!   (`resource::Memory`), with their descriptions kept, and nothing is
//!   created on a GPU;
//! * list methods that only change state are accepted and dropped, draws and
//!   dispatches are counted (`list::take_counts`), bottom-of-pipe value
//!   writes and timestamps are written at once (`list::defer_write`), copies
//!   between resources are dropped;
//! * a submission runs nothing (`queue::execute` logs it once), fences move
//!   when the title signals them, `PresentX` counts the frame and returns,
//!   and frames are paced by the software clock in `frame`;
//! * the 64 KiB write-watch / page-guard tracking of title writes to
//!   GPU-visible memory (`watch`, `inplace`, `titlewrite`, `shadow`) is not
//!   compiled: nothing consumes the data.
//!
//! # The seam for a host backend
//!
//! A backend replaces the `#[cfg(windows)]` halves at these entry points
//! (each already has a `#[cfg(not(windows))]` arm or falls through to the
//! no-host path below it); the data it is handed is title memory, readable
//! in place because console memory is unified:
//!
//! | entry point | handed | must do |
//! |---|---|---|
//! | `resource::hand_out_resource` (committed, placed, at-address) | `ResourceDesc`, heap kind/flags, the backing address | make (or lazily make) the host texture/buffer; textures are tiled console layouts (`victory_formats::texture`) to detile on upload |
//! | `descriptor::create_{srv,uav,cbv,rtv,dsv,sampler}` and `copy*` | the descriptor record written at the handle's address in the title-visible heap (`descriptor::Record`) | mirror the record into a host descriptor/argument table |
//! | `pipeline::create_{graphics,compute,stream}` | the PC-shaped description with console shader containers | translate shaders (`victory-shader`) and build the host pipeline |
//! | `root::create` | the serialized root signature blob | parse the binding layout |
//! | `list::*` methods (`METHODS`, `MORE_METHODS`, `state::*`) | each call's arguments, in recording order, per list | record into a host command buffer |
//! | `queue::execute` | the lists of one submission, in order | run them; then perform the lists' deferred bottom-of-pipe writes and `fence::signal` |
//! | `queue::present` | `Plane { token, count, resources }` | show the first plane's first resource |
//! | `list::ValueWait` (`unmet_waits`) | address, comparison, reference | hold a queue until the value is there |
//! | `fence::set` | fence and value | nothing extra: it sets the title's events through [`use_event_setter`] |
//!
//! Everything a shader may write that the title reads on the CPU (query
//! results, read-backs, compute-written buffers and textures) must be
//! brought back to the title's address by the backend.

use std::sync::OnceLock;

/// Sets a title event (`SetEvent` on the title's handle).
pub type EventSetter = fn(usize);

static EVENT_SETTER: OnceLock<EventSetter> = OnceLock::new();

/// The runtime names how a title event handle is set (fences'
/// `SetEventOnCompletion`): handles are the runtime's, not ours.
pub fn use_event_setter(set: EventSetter) {
    let _ = EVENT_SETTER.set(set);
}

/// Sets the title's event; false if the runtime named no way to.
pub(crate) fn set_event(event: usize) -> bool {
    match EVENT_SETTER.get() {
        Some(set) => {
            set(event);
            true
        }
        None => false,
    }
}

/// Reads title memory at `src` into `dst` through the kernel; false if a
/// page of it is not readable (as `host::read_into` on Windows).
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    before_read(src, dst.len());
    kernel_read(src, dst)
}

/// What a host read of title memory asks first ([`read_into`]): the zero-page
/// watch is told, and memory given back is read again from its files.
pub(crate) fn before_read(src: *const u8, len: usize) {
    xenora_host::services::memory::zeros::touched(
        xenora_host::services::memory::zeros::T_KERNEL,
        src as usize,
        len,
    );
    xenora_host::services::memory::filed::ensure(3, src as usize, len);
}

/// The kernel's copy of [`read_into`] alone (its questions asked: [`before_read`]).
pub(crate) fn kernel_read(src: *const u8, dst: &mut [u8]) -> bool {
    // The Mach calls, declared here (two functions do not warrant a crate).
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_read_overwrite(
            task: u32,
            address: u64,
            size: u64,
            data: u64,
            out_size: *mut u64,
        ) -> i32;
    }
    let mut got = 0u64;
    // SAFETY: the kernel copies at most `dst.len()` bytes into `dst`, and
    // fails where there is nothing to read.
    let kr = unsafe {
        mach_vm_read_overwrite(
            mach_task_self_,
            src as u64,
            dst.len() as u64,
            dst.as_mut_ptr() as u64,
            &mut got,
        )
    };
    kr == 0 && got as usize == dst.len()
}

/// [`kernel_read`] in calls of at most `piece` bytes (what is asked first is the
/// caller's: [`before_read`]). The kernel copies a range of more than 32 KiB by way of a copy object
/// that costs some 30 microseconds a call whatever its size, a range of up to
/// 32 KiB straight (harness `agents/overlap` job 3: 64 KiB in one call 31 us,
/// in 16 KiB calls 4 us); the bytes read are the same.
pub(crate) fn read_into_pieces(src: *const u8, dst: &mut [u8], piece: usize) -> bool {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_read_overwrite(
            task: u32,
            address: u64,
            size: u64,
            data: u64,
            out_size: *mut u64,
        ) -> i32;
    }
    let piece = piece.max(1);
    dst.chunks_mut(piece).enumerate().all(|(i, part)| {
        let mut got = 0u64;
        // SAFETY: the kernel copies at most `part.len()` bytes into `part`, and
        // fails where there is nothing to read.
        let kr = unsafe {
            mach_vm_read_overwrite(
                mach_task_self_,
                src as u64 + (i * piece) as u64,
                part.len() as u64,
                part.as_mut_ptr() as u64,
                &mut got,
            )
        };
        kr == 0 && got as usize == part.len()
    })
}

/// Writes `src` into title memory at `dst` through the kernel; false if a
/// page of it is not writable (the counterpart of [`read_into`]).
pub(crate) fn write_from(dst: *mut u8, src: &[u8]) -> bool {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_write(task: u32, address: u64, data: usize, count: u32) -> i32;
    }
    note_write(dst as usize, src);
    xenora_host::services::memory::zeros::touched(
        xenora_host::services::memory::zeros::T_KERNEL,
        dst as usize,
        src.len(),
    );
    xenora_host::services::memory::filed::host_wrote(dst as usize, src.len());
    // The count is 32 bits: in pieces of at most 1 GiB.
    src.chunks(1 << 30).enumerate().all(|(i, piece)| {
        // SAFETY: the kernel copies `piece` to the address, and fails where
        // it cannot be written.
        let kr = unsafe {
            mach_vm_write(
                mach_task_self_,
                dst as u64 + ((i as u64) << 30),
                piece.as_ptr() as usize,
                piece.len() as u32,
            )
        };
        kr == 0
    })
}

/// One write of title memory through [`write_from`]: where, how long, whether it was all
/// zeros, and when (milliseconds since the first one).
type Noted = (usize, usize, bool, u64);

/// The latest writes a backend made into title memory through [`write_from`]
/// (`XH_GPU_WRITE_LOG=1`; a debugging aid for "who cleared this memory").
static NOTED: std::sync::Mutex<std::collections::VecDeque<Noted>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
const NOTED_KEPT: usize = 1 << 16;

fn note_write(dst: usize, src: &[u8]) {
    static ON: OnceLock<Option<std::time::Instant>> = OnceLock::new();
    let Some(start) =
        *ON.get_or_init(|| std::env::var_os("XH_GPU_WRITE_LOG").map(|_| std::time::Instant::now()))
    else {
        return;
    };
    keep_write(dst, src, start.elapsed().as_millis() as u64);
}

fn keep_write(dst: usize, src: &[u8], ms: u64) {
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    if noted.len() == NOTED_KEPT {
        noted.pop_front();
    }
    noted.push_back((dst, src.len(), src.iter().all(|&b| b == 0), ms));
}

/// For a fatal-fault report: the noted writes that cover, or end within 64 KiB below,
/// any of `addresses`, newest last, and how many writes are kept in all.
pub fn writes_report(addresses: &[u64]) -> String {
    use std::fmt::Write as _;
    // Where the bytes at these addresses were shown before (physical pages
    // mapped at one address and then another): what the GPU was given to
    // write there is reported for those addresses too.
    #[cfg(target_os = "macos")]
    let gpu = {
        let mut pages = String::new();
        let mut all: Vec<u64> = addresses.to_vec();
        for &a in addresses {
            let (text, former) = xenora_host::services::memory::vm::page_report(a as usize);
            pages.push_str(&text);
            for f in former {
                let _ = writeln!(pages, "[xhost]   the bytes at {a:#x} were at {f:#x} before");
                all.push(f as u64);
            }
        }
        pages
            + &crate::metal::buffers::writable_report(&all)
            + &crate::metal::buffers::physical_report(addresses)
    };
    #[cfg(not(target_os = "macos"))]
    let gpu = String::new();
    let Ok(noted) = NOTED.try_lock() else {
        return gpu;
    };
    if noted.is_empty() {
        return gpu;
    }
    let mut out = format!(
        "[xhost] backend writes into title memory kept: {} (latest at {} ms)\n",
        noted.len(),
        noted.back().map_or(0, |n| n.3)
    );
    for &a in addresses {
        let a = a as usize;
        let near: Vec<&Noted> = noted
            .iter()
            .filter(|n| a >= n.0 && a < n.0 + n.1 + (64 << 10))
            .collect();
        for n in near.iter().rev().take(6).rev() {
            let _ = writeln!(
                out,
                "[xhost]   {a:#x} is {} a write of {:#x} bytes at {:#x} ({}, at {} ms)",
                if a < n.0 + n.1 { "inside" } else { "just past" },
                n.1,
                n.0,
                if n.2 { "all zeros" } else { "data" },
                n.3
            );
        }
    }
    out.push_str(&gpu);
    out
}

// The write watch's entry points the runtime calls around its own writes of
// title memory (file reads, streaming). There is no write watch in this
// mode; the Metal backend takes them as the news that host copies of that
// memory (uploaded textures) are stale. Writes the title's own code makes
// are not seen by anything yet.

/// Held while the kernel writes title memory (see `watch::kernel_writing`):
/// the range counts as written when this is dropped.
pub struct KernelWrite(usize, usize);

impl Drop for KernelWrite {
    fn drop(&mut self) {
        written(self.0, self.1);
    }
}

fn written(at: usize, len: usize) {
    #[cfg(target_os = "macos")]
    crate::metal::textures::memory_written(at, len);
    #[cfg(not(target_os = "macos"))]
    let _ = (at, len);
}

/// The runtime is about to have the kernel write `[at, at + len)`.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    KernelWrite(at, len)
}

/// Before a write of ours into title memory `[at, at + len)`.
pub fn kernel_will_write(at: usize, len: usize) {
    written(at, len);
}

/// Title memory `[at, at + len)` was written behind the title's back.
pub fn title_memory_written(at: usize, len: usize, _pages: bool) {
    written(at, len);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unreadable_memory_is_not_read() {
        let value = 0x1122_3344_5566_7788_u64;
        let mut raw = [0u8; 8];
        assert!(read_into((&raw const value).cast(), &mut raw));
        assert_eq!(u64::from_le_bytes(raw), value);
        assert!(!read_into(8 as *const u8, &mut raw));
    }

    #[test]
    fn unwritable_memory_is_not_written() {
        let mut value = 0u64;
        assert!(write_from(
            (&raw mut value).cast(),
            &0x1122_3344_5566_7788_u64.to_le_bytes()
        ));
        assert_eq!(value, 0x1122_3344_5566_7788);
        assert!(!write_from(8 as *mut u8, &[1, 2, 3]));
        assert!(write_from((&raw mut value).cast(), &[]));
    }

    #[test]
    fn noted_writes_are_reported_for_addresses_they_cover_or_just_miss() {
        keep_write(0x7000_0000, &[0u8; 0x1000], 5);
        keep_write(0x7100_0000, &[1u8; 0x80], 9);
        let report = writes_report(&[0x7000_0800, 0x7100_0100, 0x7300_0000]);
        assert!(
            report.contains(
                "0x70000800 is inside a write of 0x1000 bytes at 0x70000000 (all zeros, at 5 ms)"
            ),
            "{report}"
        );
        assert!(
            report.contains(
                "0x71000100 is just past a write of 0x80 bytes at 0x71000000 (data, at 9 ms)"
            ),
            "{report}"
        );
        assert!(!report.contains("0x73000000 is"), "{report}");
    }
}
