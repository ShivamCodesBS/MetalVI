//! Title memory as Metal buffers.
//!
//! On the console, buffers are title memory the GPU reads and writes in
//! place: vertex, index and constant data, structured buffers, indirect
//! arguments, the destinations of read-backs. Any address the title can
//! name may be handed to the GPU, not only memory of a buffer resource
//! (root views and views of "placed" memory carry plain addresses).
//!
//! # What Metal can see of it (measured: `examples/metal_probe.rs`)
//!
//! This process is x86-64 under Rosetta 2: it has 4 KiB pages, the hardware
//! 16 KiB ones. On macOS 27 on an Apple M4:
//!
//! * `newBufferWithBytesNoCopy` took every pointer and length tried: 4 KiB
//!   aligned and not 16 KiB aligned, not page aligned at all, lengths of 100
//!   and 16385 bytes. Its `contents` is the pointer given.
//! * It is the memory, both ways: what the CPU writes after the buffer was
//!   made is what a later GPU read sees, and what the GPU writes is at the
//!   title's address when the command buffer has completed. Nothing is
//!   copied. Read-only memory, memory nothing touched yet, heap memory and
//!   a `mach_vm_remap` alias of other pages (the runtime's physical page
//!   pool) all work, the alias showing writes made at its other address.
//! * It is refused (`nil`) when a page of the range has no access
//!   (reserved, not committed).
//! * It names the pages that were there when it was made: after the
//!   mapping is replaced under it (decommit and commit again, as the
//!   runtime's `VirtualFree`/`VirtualAlloc` do with `MAP_FIXED`) the GPU
//!   still reads the old pages.
//! * Cost: making one takes 4-40 microseconds whatever its size (1 MiB to
//!   1 GiB; 20,000 of 64 KiB took 71 ms); the first GPU use wires its
//!   pages (about 10 microseconds for 64 KiB, 3 ms for 256 MiB, 16 ms for
//!   1 GiB). Copying instead costs 15 ms per 256 MiB every time, and the
//!   memory twice.
//!
//! # Strategy
//!
//! Zero-copy views. The title expects some 8 GiB as a Series S on a 16 GiB
//! machine: shadow copies of GPU-visible memory do not fit comfortably and
//! cost a copy per use, while a no-copy buffer costs neither.
//!
//! For now the simplest correct form of it: a submission wraps exactly the
//! ranges its commands use ([`Views::of`]), once per range, and lets the
//! buffers go when its command buffer has completed. Nothing is cached
//! across submissions, so a buffer never outlives a mapping (the stale-page
//! case above) and no notification from the memory manager is needed. A
//! range Metal refuses is copied through the kernel into a buffer of
//! Metal's instead (a shadow), and copied back after the submission if the
//! GPU wrote it ([`Views::finish`]).
//!
//! The next step, when draws make this hot (hundreds of ranges a frame at
//! 4-10 microseconds each is a few milliseconds): keep the buffers by
//! range across submissions and drop those a `VirtualFree`, decommit or
//! remap overlaps, which needs the memory manager's notifications
//! (`title_memory_freed` and friends, as the Windows half has).

use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use super::{Buffer, Host, Shared};

/// The process's page size (Rosetta: 4 KiB). Ranges are widened to it:
/// Metal documents page-aligned pointers and lengths, though it took less.
const PAGE: usize = 4096;

/// Where the readable memory mapped at `at` ends, looking no further than
/// `most` bytes on: one kernel query per mapping, instead of finding out
/// by having Metal refuse ranges.
pub(crate) fn readable_end(at: usize, most: usize) -> Option<usize> {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_region(
            task: u32,
            address: *mut u64,
            size: *mut u64,
            flavor: i32,
            info: *mut i32,
            count: *mut u32,
            object: *mut u32,
        ) -> i32;
    }
    const BASIC_INFO_64: i32 = 9;
    const READ: i32 = 1;
    let limit = at.checked_add(most)?;
    let mut end = at;
    while end < limit {
        let (mut address, mut size, mut info, mut count, mut object) =
            (end as u64, 0u64, [0i32; 9], 9u32, 0u32);
        // SAFETY: a query of this task's own address space into locals of
        // the sizes the flavour has.
        let kr = unsafe {
            mach_vm_region(
                mach_task_self_,
                &mut address,
                &mut size,
                BASIC_INFO_64,
                info.as_mut_ptr(),
                &mut count,
                &mut object,
            )
        };
        // (The kernel answers with the next mapping when there is none at
        // the address.)
        if kr != 0 || address as usize > end || info[0] & READ == 0 {
            break;
        }
        end = (address + size) as usize;
    }
    (end > at).then_some(end.min(limit))
}

/// Stretches of readable memory the kernel reported (`readable_region`),
/// by first byte: their end. Kept across frames and threads for memory the
/// memory service manages, whose every unmap, decommit, reset and physical
/// remap reaches [`replaced`] (`vm.rs`: `munmap`, `wipe`, `alias` call
/// `mapping_replaced`, the listener [`listen`] registers), which drops each
/// stretch it touches. shortcut: a change of protection alone is not
/// reported; a stretch made unreadable by `protect` stays known readable.
static STRETCHES: std::sync::Mutex<BTreeMap<usize, usize>> = std::sync::Mutex::new(BTreeMap::new());
/// Counts [`replaced`] calls: a stretch queried while one ran is not kept.
static REPLACED_SEQ: AtomicU64 = AtomicU64::new(0);
pub(crate) static STRETCHES_FORGOTTEN: AtomicU64 = AtomicU64::new(0);

fn forget_stretches(at: usize, len: usize) {
    REPLACED_SEQ.fetch_add(1, Relaxed);
    let end = at.saturating_add(len);
    let mut all = STRETCHES.lock().unwrap_or_else(|e| e.into_inner());
    let gone: Vec<usize> = all
        .range(..end)
        .rev()
        .filter(|(_, hi)| **hi > at)
        .map(|(lo, _)| *lo)
        .collect();
    for lo in gone {
        all.remove(&lo);
        STRETCHES_FORGOTTEN.fetch_add(1, Relaxed);
    }
}

/// A kept stretch holding `[at, at + need)`: its end.
pub(crate) fn stretch_end(at: usize, need: usize) -> Option<usize> {
    let all = STRETCHES.lock().unwrap_or_else(|e| e.into_inner());
    let (_, &hi) = all.range(..=at).next_back()?;
    (hi >= at.checked_add(need)?).then_some(hi)
}

/// The readable stretch around `at` as the kernel reports it: from the
/// first byte of the mapping that holds `at` (so addresses below `at` in
/// it are known too) to where readable memory stops, at most `most` past
/// `at`; kept (`stretch_end`) when the memory service manages all of it and
/// reports its replacements. Returns its end.
pub(crate) fn readable_stretch(at: usize, most: usize) -> Option<usize> {
    let seq = REPLACED_SEQ.load(Relaxed);
    let (lo, end) = readable_region(at, most)?;
    if listening() && xenora_host::services::memory::vm::manages(lo, end - lo) {
        let mut all = STRETCHES.lock().unwrap_or_else(|e| e.into_inner());
        if REPLACED_SEQ.load(Relaxed) == seq {
            let hi = all.entry(lo).or_insert(end);
            *hi = (*hi).max(end);
        }
    }
    Some(end)
}

/// [`readable_end`] with the first byte of the mapping holding `at`.
pub(crate) fn readable_region(at: usize, most: usize) -> Option<(usize, usize)> {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_region(
            task: u32,
            address: *mut u64,
            size: *mut u64,
            flavor: i32,
            info: *mut i32,
            count: *mut u32,
            object: *mut u32,
        ) -> i32;
    }
    const BASIC_INFO_64: i32 = 9;
    const READ: i32 = 1;
    let limit = at.checked_add(most)?;
    let (mut lo, mut end) = (at, at);
    while end < limit {
        let (mut address, mut size, mut info, mut count, mut object) =
            (end as u64, 0u64, [0i32; 9], 9u32, 0u32);
        // SAFETY: a query of this task's own address space into locals of
        // the sizes the flavour has.
        let kr = unsafe {
            mach_vm_region(
                mach_task_self_,
                &mut address,
                &mut size,
                BASIC_INFO_64,
                info.as_mut_ptr(),
                &mut count,
                &mut object,
            )
        };
        if kr != 0 || address as usize > end || info[0] & READ == 0 {
            break;
        }
        if end == at {
            lo = address as usize;
        }
        end = (address + size) as usize;
    }
    (end > at).then_some((lo, end.min(limit)))
}

/// A range of title memory as the GPU sees it for one submission.
#[derive(Clone)]
pub(crate) struct View {
    pub(crate) buffer: Buffer,
    /// Where the range starts in `buffer`.
    pub(crate) offset: usize,
    /// The buffer is a copy of the range made for this submission (memory
    /// Metal would not wrap), not the memory itself.
    pub(crate) copy: bool,
    /// The buffer is already resident in the arena's queue-level `MTLResidencySet`.
    pub(crate) arena_resident: bool,
}

struct Shadow {
    buffer: Buffer,
    /// The title address of the buffer's first byte, and its length.
    at: usize,
    len: usize,
    written: bool,
    /// Its bytes when copied: only what the GPU changed goes back, so that
    /// what the title's CPU wrote there meanwhile is not undone.
    before: Option<Vec<u8>>,
}

/// The views one submission made.
#[derive(Default)]
pub(crate) struct Views {
    /// Wrapped ranges by their first byte: end, buffer, and whether it is arena-resident.
    wrapped: BTreeMap<usize, (usize, Buffer, bool)>,
    shadows: Vec<Shadow>,
    /// Ranges asked for that are not there (asked once per submission).
    missing: std::collections::HashSet<(usize, usize)>,
    /// The wrapped range the last view was found in (start, end, buffer, arena_resident):
    /// consecutive draws mostly read the same vertex and index pools
    /// (`XH_GPU_VIEW_MEMO=0`: looked up every time).
    last: Option<(usize, usize, Buffer, bool)>,
    /// `XH_GPU_DIRECT_BIND`, the bind by page: the arena slabs this submission holds in the
    /// arena's residency set (by their first byte), let go when its command buffers have
    /// run; and the page-table entries whose slab is among them.
    pinned: std::collections::HashMap<usize, Buffer>,
    pinned_pages: std::collections::HashSet<u32>,
}

fn view_memo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_VIEW_MEMO").map_or(true, |v| v.trim() != "0"))
}

/// Ranges are wrapped in pieces of this size where the memory around them
/// allows (then of 64 KiB, then of their own pages): the title's constants
/// of a frame lie in a few rings, and one buffer over a piece of a ring
/// serves every view into it.
const PIECE: usize = 2 << 20;

/// Buffers over title memory kept from one submission to the next, by the
/// start of their memory (end, buffer): only while the memory service tells
/// of replaced mappings ([`listen`]), which is what makes keeping them
/// sound. A buffer names the pages that were mapped when it was made; when
/// the service says other pages are shown there, it is dropped here and
/// made again at its next use.
///
/// shortcut: memory the host's own allocator maps and unmaps behind the
/// service's back (large blocks of the title's C runtime heap) is not
/// reported: as a net under that, everything kept is dropped every 64
/// frames.
static KEPT: std::sync::Mutex<BTreeMap<usize, (usize, Buffer)>> =
    std::sync::Mutex::new(BTreeMap::new());
/// Ranges reported replaced since [`settle`] last looked.
static REPLACED: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
static LISTENING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Counts the times kept buffers were dropped: what was made under one
/// number is current while the number stands.
static GENERATION: AtomicU64 = AtomicU64::new(1);
/// Counts changes to [`KEPT`] (a buffer kept, replaced by a longer one, or
/// let go): while it stands, every buffer [`still_kept_each`] found kept
/// is still kept.
static KEPT_EDITS: AtomicU64 = AtomicU64::new(0);

/// Counts the times a kept buffer LEFT [`KEPT`] (let go by [`settle`], or
/// its place taken by a longer one): while it stands, whatever was found
/// kept is still kept, whatever else was kept or reported meanwhile (a
/// buffer kept at a new start and a report that touches no kept buffer
/// change [`KEPT_EDITS`] and take nothing away). Changed under [`KEPT`]'s
/// lock, before the entry goes.
static KEPT_LOST: AtomicU64 = AtomicU64::new(0);

/// See [`KEPT_LOST`].
pub(crate) fn kept_lost() -> u64 {
    KEPT_LOST.load(std::sync::atomic::Ordering::SeqCst)
}

/// Buffers kept across submissions now (view table census).
pub(crate) fn kept_count() -> usize {
    KEPT.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// See [`KEPT_EDITS`].
pub(crate) fn kept_edits() -> u64 {
    KEPT_EDITS.load(std::sync::atomic::Ordering::SeqCst)
}

/// Called by [`super::arena`] when a slab is inserted or coalesced.
pub(crate) fn note_kept_edit(lost: bool) {
    KEPT_EDITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if lost {
        KEPT_LOST.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}
pub(crate) static REPORTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DROPPED: AtomicU64 = AtomicU64::new(0);

/// The pages at `[at, at + len)` were exchanged for others or unmapped.
/// Called by the memory service with its lock held, and by this crate when
/// it frees memory it gave the title: only noted here.
pub(crate) fn replaced(at: usize, len: usize) {
    forget_stretches(at, len);
    super::arena::invalidate(at, len);
    super::readable::replaced(at, len);
    super::directory::mapping_replaced(at, len);
    super::rt_accel::mapping_replaced(at, len);
    if listening() && len != 0 {
        REPLACED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((at, len));
    }
    if len != 0 {
        let mut ring = REPLACED_RING.lock().unwrap_or_else(|e| e.into_inner());
        if ring.len() >= 256 {
            ring.pop_front();
        }
        ring.push_back((super::stats::C.frames.load(Relaxed), at, len));
    }
}

/// The latest replaced mappings (frame, start, length) and the latest
/// drops of kept buffers (frame, how many, all of them), for the report of
/// a failed command buffer.
static REPLACED_RING: std::sync::Mutex<std::collections::VecDeque<(u64, usize, usize)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
static DROPS_RING: std::sync::Mutex<std::collections::VecDeque<(u64, usize, bool, u64)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

pub(crate) fn replaced_report() -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    if let Ok(ring) = REPLACED_RING.try_lock() {
        let _ = writeln!(
            out,
            "mappings reported replaced: {} so far; the latest {}:",
            REPORTS.load(Relaxed),
            ring.len().min(32)
        );
        for (frame, at, len) in ring.iter().rev().take(32) {
            let _ = writeln!(
                out,
                "  frame {frame} {at:#x}..{:#x} ({len:#x} bytes)",
                at + len
            );
        }
    }
    if let Ok(ring) = DROPS_RING.try_lock() {
        let _ = writeln!(
            out,
            "kept buffers dropped: {} so far (generation now {}); the latest drops:",
            DROPPED.load(Relaxed),
            GENERATION.load(Relaxed)
        );
        for (frame, n, all, generation) in ring.iter().rev().take(16) {
            let _ = writeln!(
                out,
                "  frame {frame}: {n} dropped{} (generation {generation})",
                if *all { ", all of them" } else { "" }
            );
        }
    }
    out
}

/// Has the memory service report replaced mappings from now on: buffers
/// over title memory are kept across submissions.
pub(crate) fn listen() {
    LISTENING.store(true, Relaxed);
    if !xenora_host::services::memory::vm::on_mapping_replaced(replaced) {
        tracing::warn!(
            "the memory service already has a listener for replaced mappings: buffers over title memory are made per submission"
        );
        LISTENING.store(false, Relaxed);
    }
}

/// Whether `buffer` is still the buffer kept over the memory from `start`
/// on: no mapping under it was reported replaced since it was made.
pub(crate) fn still_kept(start: usize, buffer: &Buffer) -> bool {
    if !listening() {
        return false;
    }
    if super::arena::still_kept(start, buffer) {
        return true;
    }
    KEPT.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&start)
        .is_some_and(|(_, kept)| std::ptr::eq(&*kept.0, &*buffer.0))
}

/// [`still_kept`] for many at once, under one lock.
pub(crate) fn still_kept_each<'a>(buffers: impl Iterator<Item = (usize, &'a Buffer)>) -> Vec<bool> {
    if !listening() {
        return buffers.map(|_| false).collect();
    }
    let items: Vec<(usize, &'a Buffer)> = buffers.collect();
    let mut out = {
        let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        items
            .iter()
            .map(|&(start, buffer)| {
                kept.get(&start)
                    .is_some_and(|(_, kept)| std::ptr::eq(&*kept.0, &*buffer.0))
            })
            .collect::<Vec<bool>>()
    };
    super::arena::still_kept_each(&items, &mut out);
    out
}

fn shadow_writes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_NOCOPY_WRITES").is_ok_and(|v| v == "shadow");
        if on {
            tracing::warn!("XH_GPU_NOCOPY_WRITES=shadow: GPU-writable title buffers are copies, written back by range after each command buffer (an audit; root views of unknown extent are still written in place)");
        }
        on
    })
}

/// `XH_GPU_KEPT_NET_FRAMES`: see [`settle`].
fn kept_net_frames() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_KEPT_NET_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(64)
    })
}

/// What kept buffers are current under: grows whenever `settle` lets go
/// of buffers over replaced mappings.
pub(crate) fn kept_generation() -> u64 {
    GENERATION.load(Relaxed)
}

pub(crate) fn listening() -> bool {
    #[cfg(test)]
    if LISTENING_TEST.with(|t| t.get()) {
        return true;
    }
    LISTENING.load(Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test that keeps buffers across submissions on its own thread
    /// (and registers [`replaced`] with the memory service itself).
    pub(crate) static LISTENING_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Between command buffers: buffers over mappings reported replaced since
/// the last call are dropped (and textures uploaded from that memory are
/// stale). Returns the number what is made from now on is current under;
/// `None` when nothing is kept across submissions.
pub(crate) fn settle(frame: u64) -> Option<u64> {
    if !listening() {
        return None;
    }
    let (arena_evicted, arena_resident_evicted) = super::arena::settle();
    if arena_evicted != 0 {
        DROPPED.fetch_add(arena_evicted as u64, Relaxed);
    }
    if arena_resident_evicted != 0 {
        KEPT_EDITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        KEPT_LOST.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    static CLEARED_IN: AtomicU64 = AtomicU64::new(0);
    let mut replaced = std::mem::take(&mut *REPLACED.lock().unwrap_or_else(|e| e.into_inner()));
    // (`XH_GPU_KEPT_NET_FRAMES=<frames>`, default 64 as before; `0`: never.
    // Each time the net drops everything, every piece of the heap mirror is
    // made again and every typed view in it with it: thousands of Metal
    // objects in one frame, for memory nearly all of which is unchanged.)
    // With `XH_MEM_ARENA=1`, managed slabs live in the arena (never dropped
    // by the 64-frame net), so only `KEPT` (if any) is swept.
    let net = kept_net_frames();
    let everything = net != 0 && frame / net != CLEARED_IN.swap(frame / net, Relaxed);
    if replaced.is_empty() && !everything {
        return Some(if arena_resident_evicted != 0 {
            GENERATION.fetch_add(1, Relaxed) + 1
        } else {
            GENERATION.load(Relaxed)
        });
    }
    REPORTS.fetch_add(replaced.len() as u64, Relaxed);
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let before = kept.len();
    // (All of them let go at once only when there are very many: at 8,192
    // a scene that used some 9,900 had them all made again at every
    // submission, 25,000 a second, until the GPU was out of memory and the
    // title's watchdog ended it, runs g15, g17, g19.)
    if everything || kept.len() > 1 << 16 {
        if !kept.is_empty() {
            KEPT_LOST.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        super::exec::let_go_later(std::mem::take(&mut *kept));
    } else {
        // Each kept buffer against the reports, joined and in order.
        replaced.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::with_capacity(replaced.len());
        for &(at, len) in &replaced {
            match joined.last_mut() {
                Some((_, end)) if at <= *end => *end = (*end).max(at + len),
                _ => joined.push((at, at + len)),
            }
        }
        let mut gone = Vec::new();
        kept.retain(|&start, (end, buffer)| {
            let next = joined.partition_point(|&(_, stop)| stop <= start);
            let stays = joined.get(next).is_none_or(|&(at, _)| at >= *end);
            if !stays {
                if gone.is_empty() {
                    KEPT_LOST.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
                gone.push(buffer.clone());
            }
            stays
        });
        super::exec::let_go_later(gone);
    }
    let dropped_kept = before - kept.len();
    if dropped_kept != 0 {
        KEPT_EDITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        DROPPED.fetch_add(dropped_kept as u64, Relaxed);
        let mut ring = DROPS_RING.lock().unwrap_or_else(|e| e.into_inner());
        if ring.len() >= 64 {
            ring.pop_front();
        }
        ring.push_back((
            frame,
            dropped_kept,
            everything || before > 1 << 16,
            GENERATION.load(Relaxed) + 1,
        ));
    }
    drop(kept);
    for &(at, len) in &replaced {
        super::textures::memory_written(at, len);
    }
    if dropped_kept != 0 || arena_resident_evicted != 0 {
        Some(GENERATION.fetch_add(1, Relaxed) + 1)
    } else {
        Some(GENERATION.load(Relaxed))
    }
}

/// The ranges of title memory given to the GPU to write, as the title
/// described them (an unordered view's bytes, a read back's destination; a
/// root view's address with the extent guessed for it), by their start:
/// length, kind, the frame they were last noted in, and how often. For the
/// report of a fault in the title ([`writable_report`]): the Metal buffer
/// such a range lies in is wider than the range (a piece of two megabytes,
/// mostly), and a program that stores past its view writes whatever of the
/// title's lies beside it.
static WRITABLE: std::sync::Mutex<BTreeMap<usize, (usize, &'static str, u32, u32, u32)>> =
    std::sync::Mutex::new(BTreeMap::new());

pub(crate) fn note_writable(at: usize, len: usize, kind: &'static str, frame: u32) {
    xenora_host::services::memory::zeros::touched_as(
        xenora_host::services::memory::zeros::T_GPU_WRITE,
        at,
        len,
        kind,
    );
    xenora_host::services::memory::filed::host_wrote(at, len);
    let mut writable = WRITABLE.lock().unwrap_or_else(|e| e.into_inner());
    if writable.len() >= 1 << 18 && !writable.contains_key(&at) {
        return;
    }
    let ms = xenora_host::services::memory::vm::now_ms();
    let fresh = writable.get(&at).is_none_or(|e| e.2 != frame || e.0 < len);
    let entry = writable.entry(at).or_insert((len, kind, frame, 0, ms));
    *entry = (entry.0.max(len), kind, frame, entry.3 + 1, ms);
    drop(writable);
    if fresh {
        note_physical(at, len, kind, frame);
    }
}

/// The PHYSICAL pool pages (64 KiB) the GPU was given to write, whatever
/// title address they were shown at then: the address, the kind of range,
/// the first and the latest frame it was noted in, and how often. The title
/// maps its streaming chunks' pages itself and shows a freed page at another
/// address for its next owner; a Metal buffer made over the old address names
/// the page, not the address. A fault report asks by the page behind a
/// damaged address ([`physical_report`]): a hit under another address than
/// the page is shown at now is a write through a view of the old one.
/// Noted once a range and frame; at most [`PHYSICAL_PAGES`] pages of a range.
static PHYSICAL: std::sync::Mutex<
    Option<std::collections::HashMap<usize, (usize, &'static str, u32, u32, u32)>>,
> = std::sync::Mutex::new(None);
const PHYSICAL_PAGES: usize = 64;
const PAGE64K: usize = 1 << 16;

fn note_physical(at: usize, len: usize, kind: &'static str, frame: u32) {
    let first = at & !(PAGE64K - 1);
    let pages = ((at + len.max(1) - first).div_ceil(PAGE64K)).min(PHYSICAL_PAGES);
    let pools: Vec<(usize, usize)> = (0..pages)
        .filter_map(|i| {
            xenora_host::services::memory::vm::pool_of(first + i * PAGE64K)
                .map(|pool| (pool, first + i * PAGE64K))
        })
        .collect();
    if pools.is_empty() {
        return;
    }
    let mut physical = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
    let physical = physical.get_or_insert_with(Default::default);
    for (pool, shown) in pools {
        if physical.len() >= 1 << 18 && !physical.contains_key(&pool) {
            continue;
        }
        let entry = physical
            .entry(pool)
            .or_insert((shown, kind, frame, frame, 0));
        *entry = (shown, kind, entry.2, frame, entry.4 + 1);
    }
}

/// For a fatal-fault report: for the 64 KiB page of each of `addresses`, what
/// the GPU was given to write of the physical page behind it and under which
/// address, the buffers still kept over an address that page was shown at
/// before, and how far behind the title the GPU's completed work is.
pub(crate) fn physical_report(addresses: &[u64]) -> String {
    use std::fmt::Write as _;
    use xenora_host::services::memory::vm;
    let frame = super::stats::C.frames.load(Relaxed);
    let mut out = format!(
        "[xhost] the GPU against the title's frames: {}\n",
        super::exec::lag_report(frame)
    );
    let physical = PHYSICAL.try_lock().ok();
    let kept = KEPT.try_lock().ok();
    let mut seen = std::collections::HashSet::new();
    for &a in addresses {
        let page = a as usize & !(PAGE64K - 1);
        let Some(pool) = vm::pool_of(page) else {
            continue;
        };
        if !seen.insert(pool) {
            continue;
        }
        if let Some((shown, kind, first, last, times)) = physical
            .as_ref()
            .and_then(|p| p.as_ref())
            .and_then(|p| p.get(&pool))
            .copied()
        {
            let _ = writeln!(
                out,
                "[xhost]   the physical page behind {a:#x} (shown at {page:#x} now) was given to the GPU to write as {kind} when it was shown at {shown:#x}: frames {first} to {last} ({} frames ago), {times} times{}",
                frame.saturating_sub(u64::from(last)),
                if shown == page {
                    ""
                } else {
                    ": ANOTHER ADDRESS than now (a buffer made over the old one still writes this page)"
                }
            );
        }
        if let Some(kept) = kept.as_ref() {
            for former in vm::shown_at(pool)
                .into_iter()
                .filter(|&f| f & !(PAGE64K - 1) != page)
            {
                if let Some((&start, (end, _))) = kept
                    .range(..=former)
                    .next_back()
                    .filter(|(_, (end, _))| former < *end)
                {
                    let _ = writeln!(
                        out,
                        "[xhost]   the physical page behind {a:#x} was shown at {former:#x} before, and a buffer is STILL KEPT over {start:#x}..{end:#x}: it names this page"
                    );
                }
            }
        }
    }
    out
}

/// The latest bottom-of-pipe writes (what a list stores at an address of the
/// title's when it has run: 4 or 8 bytes, some hundred a frame): where, how
/// many bytes, in which frame. They are stores through plain pointers that
/// no other log sees; a fault report names those at or just after the
/// addresses its registers hold.
static BOTTOM_WRITES: std::sync::Mutex<std::collections::VecDeque<(u64, u8, u32)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

pub(crate) fn note_bottom_write(address: u64, bytes: usize, frame: u32) {
    let mut writes = BOTTOM_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    if writes.len() >= 1 << 17 {
        writes.pop_front();
    }
    writes.push_back((address, bytes as u8, frame));
}

/// For a fatal-fault report: which of `addresses` lie in a range the GPU was
/// given to write, or in the same two megabytes as one.
pub(crate) fn writable_report(addresses: &[u64]) -> String {
    use std::fmt::Write as _;
    let Ok(writable) = WRITABLE.try_lock() else {
        return String::new();
    };
    let mut out = format!(
        "[xhost] ranges of title memory the GPU was given to write: {} (frame now {})\n",
        writable.len(),
        super::stats::C.frames.load(Relaxed)
    );
    if let Ok(writes) = BOTTOM_WRITES.try_lock() {
        let _ = writeln!(out, "[xhost] bottom-of-pipe writes kept: {}", writes.len());
        for &a in addresses {
            let near: Vec<&(u64, u8, u32)> = writes
                .iter()
                .filter(|w| w.0 + 0x40 >= a && w.0 < a + 0x400)
                .collect();
            for (at, bytes, frame) in near.iter().rev().take(8).rev() {
                let _ = writeln!(
                    out,
                    "[xhost]   a bottom-of-pipe write of {bytes} bytes at {at:#x} (frame {frame}) lies at {:+#x} from the register value {a:#x}",
                    *at as i64 - a as i64
                );
            }
        }
    }
    for &a in addresses {
        let a = a as usize;
        let piece = a & !(PIECE - 1);
        let mut said = 0;
        for (&at, &(len, kind, frame, times, ms)) in
            writable.range(piece.saturating_sub(64 << 20)..piece + PIECE)
        {
            // The buffer over it: the pieces its bytes lie in.
            let (first, last) = (at & !(PIECE - 1), (at + len.max(1) - 1) & !(PIECE - 1));
            if piece < first || piece > last {
                continue;
            }
            let inside = a >= at && a < at + len;
            if said < 6 || inside {
                let _ = writeln!(
                    out,
                    "[xhost]   {a:#x} is {} a GPU-writable {kind} of {len:#x} bytes at {at:#x} (last noted in frame {frame} at {ms} ms, {times} times)",
                    if inside {
                        "INSIDE"
                    } else {
                        "in the Metal buffer of (but outside)"
                    }
                );
            }
            said += 1;
        }
        if said > 6 {
            let _ = writeln!(
                out,
                "[xhost]   ({said} GPU-writable ranges share the two megabytes around {a:#x})"
            );
        }
    }
    out
}

/// For the stores' watch: the buffers kept over title memory that cover one
/// of `addresses` (a buffer over an address these bytes were shown at
/// before names the pages that were there when it was made).
pub(crate) fn kept_covering(addresses: &[u64]) -> String {
    use std::fmt::Write as _;
    let Ok(kept) = KEPT.try_lock() else {
        return String::new();
    };
    let mut out = String::new();
    for &a in addresses {
        let a = a as usize;
        for (&start, (end, _)) in kept.range(..=a).rev().take(4) {
            if a < *end {
                let _ = writeln!(
                    out,
                    "[xhost]   {a:#x} is in a buffer kept over {start:#x}..{end:#x}"
                );
            }
        }
    }
    let _ = writeln!(
        out,
        "[xhost]   buffers kept over title memory: {}",
        kept.len()
    );
    out.push_str(&super::arena::covering(addresses));
    out
}

/// For the stores' watch: every GPU-writable range that holds one of
/// `addresses` wherever it starts, and the longest ranges noted in the last
/// `recent` frames.
pub(crate) fn writable_covering(addresses: &[u64], frame: u32, recent: u32) -> String {
    use std::fmt::Write as _;
    let Ok(writable) = WRITABLE.try_lock() else {
        return String::new();
    };
    let mut out = String::new();
    for (&at, &(len, kind, noted, times, ms)) in writable.iter() {
        for &a in addresses {
            let a = a as usize;
            if a >= at && a < at + len {
                let _ = writeln!(
                    out,
                    "[xhost]   {a:#x} is INSIDE a GPU-writable {kind} of {len:#x} bytes at {at:#x}, {:#x} from its start (last noted in frame {noted} at {ms} ms, {times} times)",
                    a - at
                );
            }
        }
    }
    let mut late: Vec<_> = writable
        .iter()
        .filter(|(_, v)| v.2 + recent >= frame)
        .map(|(&at, &v)| (v.0, at, v))
        .collect();
    late.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let _ = writeln!(
        out,
        "[xhost]   GPU-writable ranges noted in the last {recent} frames: {}; the longest:",
        late.len()
    );
    for (len, at, (_, kind, noted, times, _)) in late.into_iter().take(40) {
        let _ = writeln!(
            out,
            "[xhost]     {at:#x} +{len:#x} {kind} (frame {noted}, {times} times)"
        );
    }
    out
}

/// For the owner census: the title memory under every kept no-copy buffer.
pub(crate) fn kept_ranges() -> Vec<(usize, usize)> {
    KEPT.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(&at, (end, _))| (at, *end))
        .collect()
}

/// For the totals line: the buffers kept over title memory (how many, their
/// megabytes, the longest few as start+megabytes).
/// Bytes of the buffers kept across submissions (for the census).
pub(crate) fn kept_bytes() -> usize {
    KEPT.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(&start, (end, _))| end - start)
        .sum::<usize>()
        + super::arena::bytes()
}

pub(crate) fn kept_summary() -> String {
    let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let total: usize = kept.iter().map(|(&start, (end, _))| end - start).sum();
    let mut longest: Vec<(usize, usize)> = kept
        .iter()
        .map(|(&start, (end, _))| (end - start, start))
        .collect();
    longest.sort_unstable_by(|a, b| b.cmp(a));
    let top: Vec<String> = longest
        .iter()
        .take(8)
        .map(|(len, start)| format!("{start:#x}+{}", len >> 20))
        .collect();
    let over: usize = longest
        .iter()
        .filter(|(len, _)| *len >= 16 << 20)
        .map(|(len, _)| len)
        .sum();
    format!(
        "{} buffers {} MB ({} MB in those of 16 MB and more): {}{}",
        kept.len(),
        total >> 20,
        over >> 20,
        top.join(" "),
        super::arena::summary()
    )
}

pub(crate) static WRAPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static SHADOWED: AtomicU64 = AtomicU64::new(0);
pub(crate) static UNREADABLE: AtomicU64 = AtomicU64::new(0);

/// The runs `[start, end)` of bytes that differ between a shadow's copy made
/// before its command buffer ran (`before`) and the shadow after it (`after`):
/// what the GPU stored, and nothing else. Only these go back to the title's
/// memory. (Until 2026-11-28 runs less than 64 bytes apart went back as one,
/// with the unchanged bytes between them: those are the copy's OLD bytes, so a
/// store the title's CPU made into such a gap while the run was with the GPU
/// was undone, in memory the GPU never wrote. Run ww1 had six such shadows.)
/// What stays: a byte both the GPU and the CPU changed during the run takes
/// the GPU's value, as it would on the console's unified memory if the GPU's
/// store came second.
pub(crate) fn changed_runs(before: &[u8], after: &[u8]) -> Vec<(usize, usize)> {
    let n = before.len().min(after.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // (Equal stretches are skipped eight bytes at a time.)
        if i + 8 <= n && before[i..i + 8] == after[i..i + 8] {
            i += 8;
            continue;
        }
        if before[i] == after[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && before[i] != after[i] {
            i += 1;
        }
        runs.push((start, i));
    }
    runs
}

impl Views {
    /// Title memory `[at, at + len)` for the GPU; `writes` says the GPU
    /// will write it. `None` if the memory is not there.
    pub(crate) fn of(&mut self, host: &Host, at: usize, len: usize, writes: bool) -> Option<View> {
        self.view(host, at, len, writes, true)
    }

    /// As [`Self::of`], for a range whose extent is the backend's guess
    /// (what lies after a root view's address): the memory itself or
    /// nothing. A copy of such a range written back whole after the
    /// submission would put the bytes of before it over whatever the title
    /// wrote there meanwhile, in memory no shader was to write.
    /// Holds `buffer` (over title memory `start..stop`) for this
    /// submission as if it had been wrapped here: a view kept across
    /// submissions by the caller stays alive while this command buffer
    /// runs, and later views in it find it (`draw.rs` root view cache).
    pub(crate) fn hold(&mut self, start: usize, stop: usize, buffer: &Buffer) {
        self.wrapped
            .entry(start)
            .or_insert_with(|| (stop, buffer.clone(), false));
    }

    pub(crate) fn hold_arena(
        &mut self,
        start: usize,
        stop: usize,
        buffer: &Buffer,
        arena_resident: bool,
    ) {
        self.wrapped
            .entry(start)
            .or_insert_with(|| (stop, buffer.clone(), arena_resident));
    }

    pub(crate) fn in_place(&mut self, host: &Host, at: usize, len: usize) -> Option<View> {
        self.view(host, at, len, false, false)
    }

    fn view(
        &mut self,
        host: &Host,
        at: usize,
        len: usize,
        writes: bool,
        may_copy: bool,
    ) -> Option<View> {
        // `XH_GPU_NOCOPY_WRITES=shadow` (an audit): what the GPU may write
        // is never the title's memory itself. It writes a copy, and
        // exactly the range the title described is written back when the
        // command buffer has completed (and noted by `XH_GPU_WRITE_LOG`).
        // If faults in the title stop under it, a GPU write outside such a
        // range was their cause.
        if writes && may_copy && shadow_writes() {
            if let Some(shadow) = self.shadows.iter_mut().find(|s| s.at == at && s.len == len) {
                shadow.written = true;
                return Some(View {
                    buffer: shadow.buffer.clone(),
                    offset: 0,
                    copy: true,
                    arena_resident: false,
                });
            }
            if len > 256 << 20 {
                return None;
            }
            // (`XH_GPU_SHADOW_MAX_KB`, default 1024: longer ranges stay the
            // title's memory itself. With every range copied a 16 GiB
            // machine ran out of memory 40 frames into the world, run h1:
            // one unordered view is 174 MiB.)
            static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let max = *MAX.get_or_init(|| {
                std::env::var("XH_GPU_SHADOW_MAX_KB")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(1024)
                    << 10
            });
            if len > max {
                return self.view(host, at, len, writes, false);
            }
            let buffer = host
                .device
                .newBufferWithLength_options(len, super::shared_buffer_options())?;
            // SAFETY: a shared buffer of `len` bytes nothing else uses yet.
            let contents = unsafe {
                std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<u8>(), len)
            };
            if !crate::null::read_into(at as *const u8, contents) {
                UNREADABLE.fetch_add(1, Relaxed);
                return None;
            }
            super::heaps::cost::COPIED.fetch_add(len as u64, Relaxed);
            SHADOWED.fetch_add(1, Relaxed);
            let buffer = Shared(buffer);
            let before = Some(contents.to_vec());
            self.shadows.push(Shadow {
                buffer: buffer.clone(),
                at,
                len,
                written: true,
                before,
            });
            return Some(View {
                buffer,
                offset: 0,
                copy: true,
                arena_resident: false,
            });
        }
        if at == 0 || len == 0 {
            return None;
        }
        let end = at.checked_add(len)?;
        // (A very large range: said, the first times. Wrapping it wires
        // all of its pages, and on a machine that holds most of the title's
        // memory compressed that takes the GPU's queue tens of seconds.)
        if len >= 128 << 20 {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 24 {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    mb = len >> 20,
                    writes,
                    may_copy,
                    frame = super::stats::C.frames.load(Relaxed),
                    "a very large range of title memory for the GPU"
                );
            }
        }
        // A range wrapped before that holds this one (the last one found
        // first).
        if let Some((start, stop, buffer, arena_resident)) = &self.last
            && *start <= at
            && *stop >= end
        {
            return Some(View {
                buffer: buffer.clone(),
                offset: at - start,
                copy: false,
                arena_resident: *arena_resident,
            });
        }
        if let Some((&start, (stop, buffer, arena_resident))) = self
            .wrapped
            .range(..=at)
            .rev()
            .take(8)
            .find(|(_, (stop, _, _))| *stop >= end)
        {
            if view_memo() {
                self.last = Some((start, *stop, buffer.clone(), *arena_resident));
            }
            return Some(View {
                buffer: buffer.clone(),
                offset: at - start,
                copy: false,
                arena_resident: *arena_resident,
            });
        }
        if let Some(shadow) = self.shadows.iter_mut().find(|s| s.at == at && s.len == len) {
            shadow.written |= writes;
            return Some(View {
                buffer: shadow.buffer.clone(),
                offset: 0,
                copy: true,
                arena_resident: false,
            });
        }
        // Persistent slab arena (`XH_MEM_ARENA=1`): serves all VM-managed
        // committed memory in disjoint slabs with a queue-level residency set.
        if let Some(view) = super::arena::lookup_or_wrap(host, at, len) {
            let start = at - view.offset;
            let stop = start + view.buffer.length();
            self.wrapped
                .insert(start, (stop, view.buffer.clone(), view.arena_resident));
            if view_memo() {
                self.last = Some((start, stop, view.buffer.clone(), view.arena_resident));
            }
            return Some(view);
        }
        // One kept from an earlier submission.
        if listening() {
            let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
            // (The nearest few that begin at or before it: a small one may
            // lie between it and the larger one that holds it.)
            if let Some((&start, (stop, buffer))) = kept
                .range(..=at)
                .rev()
                .take(8)
                .find(|(_, (stop, _))| *stop >= end)
            {
                self.wrapped.insert(start, (*stop, buffer.clone(), false));
                return Some(View {
                    buffer: buffer.clone(),
                    offset: at - start,
                    copy: false,
                    arena_resident: false,
                });
            }
        }
        // (Memory that was not there a moment ago in this submission.)
        if self.missing.contains(&(at, len)) {
            return None;
        }
        // Buffers are kept across submissions only over memory whose
        // replaced mappings are reported (the memory service's): a piece
        // all of which is such memory is preferred to a larger one that
        // is not, which lives for this submission.
        let keep = listening();
        for (piece, kept) in [
            (PIECE, true),
            (64 << 10, true),
            (PAGE, true),
            (PIECE, false),
            (64 << 10, false),
            (PAGE, false),
        ] {
            let start = at & !(piece - 1);
            let span = end.checked_next_multiple_of(piece)? - start;
            if kept && !(keep && xenora_host::services::memory::vm::manages(start, span)) {
                continue;
            }
            xenora_host::services::memory::zeros::touched(
                xenora_host::services::memory::zeros::T_NOCOPY,
                start,
                span,
            );
            xenora_host::services::memory::filed::ensure(1, start, span);
            // SAFETY: Metal maps the pages itself and refuses a range it
            // cannot (probed); the title keeps the memory as it would for
            // the console's GPU while the buffer is in use.
            let made = unsafe {
                host.device
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        NonNull::new(start as *mut std::ffi::c_void)?,
                        span,
                        super::shared_buffer_options(),
                        None,
                    )
            };
            if let Some(buffer) = made {
                WRAPPED.fetch_add(1, Relaxed);
                let buffer = Shared(buffer);
                self.wrapped
                    .insert(start, (start + span, buffer.clone(), false));
                if kept {
                    // (One kept buffer per start: the longer stays.)
                    let mut all = KEPT.lock().unwrap_or_else(|e| e.into_inner());
                    if all.get(&start).is_none_or(|(stop, _)| *stop < start + span) {
                        KEPT_EDITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if all.contains_key(&start) {
                            KEPT_LOST.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        }
                        all.insert(start, (start + span, buffer.clone()));
                    }
                }
                return Some(View {
                    buffer,
                    offset: at - start,
                    copy: false,
                    arena_resident: false,
                });
            }
        }
        // Refused. A copy is made of ranges the title described (a view's,
        // a footprint's), up to 16 MiB: it is read and written back on the
        // thread that submits, which the title watches for hangs.
        if !may_copy || len > 16 << 20 {
            UNREADABLE.fetch_add(1, Relaxed);
            self.missing.insert((at, len));
            return None;
        }
        // The range itself (not its pages) through the kernel.
        let buffer = host
            .device
            .newBufferWithLength_options(len, super::shared_buffer_options())?;
        // SAFETY: a shared buffer of `len` bytes nothing else uses yet.
        let contents =
            unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<u8>(), len) };
        if !crate::null::read_into(at as *const u8, contents) {
            UNREADABLE.fetch_add(1, Relaxed);
            self.missing.insert((at, len));
            return None;
        }
        super::heaps::cost::COPIED.fetch_add(len as u64, Relaxed);
        let n = SHADOWED.fetch_add(1, Relaxed);
        if n < 24 || n.is_power_of_two() {
            // What Metal would not wrap, and how far the memory there
            // reads: the range's own pages, and the piece around it.
            let pages = at & !(PAGE - 1);
            tracing::info!(
                n,
                at = format_args!("{at:#x}"),
                len,
                writes,
                managed = xenora_host::services::memory::vm::manages(
                    pages,
                    end.next_multiple_of(PAGE) - pages
                ),
                readable_to =
                    format_args!("{:#x}", readable_end(pages, len + 2 * PAGE).unwrap_or(0)),
                "a range of title memory Metal would not wrap: copied for this command buffer (and written back after it if the GPU writes it)"
            );
        }
        let buffer = Shared(buffer);
        let before = writes.then(|| contents.to_vec());
        self.shadows.push(Shadow {
            buffer: buffer.clone(),
            at,
            len,
            written: writes,
            before,
        });
        Some(View {
            buffer,
            offset: 0,
            copy: true,
            arena_resident: false,
        })
    }

    /// The submission's command buffer has completed: what the GPU wrote
    /// into shadows goes to the title's addresses, and the views are let go.
    pub(crate) fn finish(&mut self) {
        for shadow in self.shadows.drain(..) {
            if shadow.written {
                // SAFETY: a shared buffer of `len` bytes the GPU is done with.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        shadow.buffer.contents().as_ptr().cast::<u8>(),
                        shadow.len,
                    )
                };
                match &shadow.before {
                    // Only the bytes the GPU changed ([`changed_runs`]).
                    Some(before) => {
                        for (start, end) in changed_runs(before, bytes) {
                            if !crate::null::write_from(
                                (shadow.at + start) as *mut u8,
                                &bytes[start..end],
                            ) {
                                UNREADABLE.fetch_add(1, Relaxed);
                            }
                        }
                    }
                    None => {
                        if !crate::null::write_from(shadow.at as *mut u8, bytes) {
                            UNREADABLE.fetch_add(1, Relaxed);
                        }
                    }
                }
            }
        }
        self.wrapped.clear();
        self.missing.clear();
        self.last = None;
        for (start, buffer) in self.pinned.drain() {
            super::arena::unpin_resident(start, &buffer);
        }
        self.pinned_pages.clear();
    }

    /// Whether this submission already holds the slab of page-table entry `page` resident.
    #[inline]
    pub(crate) fn page_pinned(&self, page: u32) -> bool {
        self.pinned_pages.contains(&page)
    }

    /// Holds the arena slab `view` lies in resident until this submission's command buffers
    /// have run (one count a submission and slab, as a heap piece holds it for the mirror);
    /// `page`: the page-table entry it was asked for. `false`: not a slab the arena has (the
    /// caller names the buffer to its encoder instead).
    pub(crate) fn pin(&mut self, host: &Host, view: &View, page: u32) -> bool {
        let start = view.buffer.contents().as_ptr() as usize;
        if !self.pinned.contains_key(&start) {
            if !super::arena::make_resident(host, start, &view.buffer) {
                return false;
            }
            self.pinned.insert(start, view.buffer.clone());
        }
        self.pinned_pages.insert(page);
        true
    }

    /// As [`Views::pin`] for a view that is of no page-table entry (a root view's memory):
    /// its arena slab is resident until this submission's command buffers have run.
    pub(crate) fn pin_view(&mut self, host: &Host, view: &View) -> bool {
        let start = view.buffer.contents().as_ptr() as usize;
        if !self.pinned.contains_key(&start) {
            if !super::arena::make_resident(host, start, &view.buffer) {
                return false;
            }
            self.pinned.insert(start, view.buffer.clone());
        }
        true
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.wrapped.is_empty() && self.shadows.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::test_host;
    use objc2_metal::{
        MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    };

    fn gpu_copy(host: &Host, from: &View, to: &View, len: usize) {
        objc2::rc::autoreleasepool(|_| {
            let commands = host.queue.commandBuffer().unwrap();
            let blit = commands.blitCommandEncoder().unwrap();
            // SAFETY: both ranges lie inside their buffers.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &from.buffer,
                    from.offset,
                    &to.buffer,
                    to.offset,
                    len,
                )
            };
            blit.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
        });
    }

    /// The GPU reads and writes memory of ours in place, at an odd address
    /// and length, and one range is wrapped once.
    #[test]
    fn title_memory_is_seen_and_written_in_place() {
        let Some(host) = test_host() else { return };
        let mut memory = vec![0u8; 3 * 65536];
        for (i, b) in memory.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let base = memory.as_mut_ptr() as usize;
        let (from, to, len) = (base + 4097 + 13, base + 2 * 65536 + 5, 9000);
        let mut views = Views::default();
        let source = views.of(host, from, len, false).unwrap();
        let target = views.of(host, to, len, true).unwrap();
        let again = views.of(host, from, len, false).unwrap();
        assert!(std::ptr::eq(&*again.buffer.0, &*source.buffer.0));
        assert!(
            (1..=2).contains(&views.wrapped.len()),
            "one buffer per piece of memory, not per range"
        );
        assert!(views.shadows.is_empty(), "plain memory needs no shadow");
        // Written after the view was made: still what the GPU reads.
        memory[4097 + 13] = 0xee;
        gpu_copy(host, &source, &target, len);
        views.finish();
        assert!(views.is_empty());
        assert_eq!(memory[2 * 65536 + 5], 0xee);
        assert_eq!(
            memory[2 * 65536 + 5 + 1..2 * 65536 + 5 + len],
            memory[4097 + 14..4097 + 13 + len]
        );
    }

    /// A range Metal refuses (its pages hold one without access) is copied
    /// instead, and what the GPU writes into the copy is written back.
    /// Whether a range that only shares a 16 KiB hardware page with the
    /// inaccessible 4 KiB page is refused is Metal's business: either way
    /// the GPU must read and write it.
    #[test]
    fn a_refused_range_is_shadowed_and_written_back() {
        let Some(host) = test_host() else { return };
        const K16: usize = 16 << 10;
        // Protection is per 4 KiB page only where the process has such
        // pages (x86-64 under Rosetta, which is where this runs).
        // SAFETY: a plain query.
        if unsafe { libc::sysconf(libc::_SC_PAGESIZE) } != PAGE as libc::c_long {
            return;
        }
        // SAFETY: a fresh anonymous mapping; one 4 KiB page of it loses access.
        let base = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                8 * K16,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            );
            assert_ne!(p, libc::MAP_FAILED);
            let base = (p as usize).next_multiple_of(K16);
            for i in 0..4 * K16 {
                (base as *mut u8).add(i).write(i as u8);
            }
            assert_eq!(
                libc::mprotect((base + K16 + PAGE) as *mut _, PAGE, libc::PROT_NONE),
                0
            );
            base
        };
        let mut views = Views::default();
        // A range that holds the hole: neither wrapped nor readable.
        assert!(views.of(host, base, 4 * K16, false).is_none());
        assert!(views.is_empty());
        // A range across two accessible 4 KiB pages after the hole, in the
        // hole's hardware page: asked for with an unaligned start, so that
        // a shadow of it is the range itself.
        let source = views.of(host, base + 100, 1000, false).unwrap();
        let target = views
            .of(host, base + K16 + 2 * PAGE + 100, 5000, true)
            .unwrap();
        eprintln!(
            "beside an inaccessible page: wrapped {} shadowed {}",
            views.wrapped.len(),
            views.shadows.len()
        );
        assert_eq!(views.wrapped.len() + views.shadows.len(), 2);
        gpu_copy(host, &source, &target, 1000);
        views.finish();
        // SAFETY: readable pages of our mapping.
        let (a, b) = unsafe {
            (
                std::slice::from_raw_parts((base + 100) as *const u8, 1000),
                std::slice::from_raw_parts((base + K16 + 2 * PAGE + 100) as *const u8, 1000),
            )
        };
        assert_eq!(a, b);
        // The forced case: a shadow made by hand is written back.
        let buffer = host
            .device
            .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)
            .unwrap();
        // SAFETY: a shared buffer of 64 bytes.
        unsafe {
            buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .write_bytes(0x5a, 64)
        };
        views.shadows.push(Shadow {
            buffer: Shared(buffer),
            at: base + 3 * K16,
            len: 64,
            written: true,
            before: None,
        });
        views.finish();
        // SAFETY: readable pages of our mapping.
        assert_eq!(
            unsafe { std::slice::from_raw_parts((base + 3 * K16) as *const u8, 64) },
            [0x5a; 64]
        );
        // SAFETY: our mapping.
        unsafe { libc::munmap(base as *mut _, 4 * K16) };
    }

    #[test]
    fn untracked_buffer_mode_sets_untracked_hazard_mode_and_copies() {
        use objc2_metal::{MTLHazardTrackingMode, MTLResource as _};
        let Some(host) = test_host() else { return };

        super::super::TEST_UNTRACKED_BUFFERS.with(|t| t.set(Some(false)));
        let tracked = host
            .device
            .newBufferWithLength_options(4096, super::super::shared_buffer_options())
            .unwrap();
        assert_eq!(tracked.hazardTrackingMode(), MTLHazardTrackingMode::Tracked);

        super::super::TEST_UNTRACKED_BUFFERS.with(|t| t.set(Some(true)));
        let untracked = host
            .device
            .newBufferWithLength_options(4096, super::super::shared_buffer_options())
            .unwrap();
        assert_eq!(
            untracked.hazardTrackingMode(),
            MTLHazardTrackingMode::Untracked
        );

        let src = vec![0x3cu8; 8192];
        let mut dst = vec![0u8; 8192];
        let mut views = Views::default();
        let a = views
            .of(host, src.as_ptr() as usize, src.len(), false)
            .unwrap();
        let b = views
            .of(host, dst.as_mut_ptr() as usize, dst.len(), true)
            .unwrap();
        assert_eq!(
            a.buffer.hazardTrackingMode(),
            MTLHazardTrackingMode::Untracked
        );
        assert_eq!(
            b.buffer.hazardTrackingMode(),
            MTLHazardTrackingMode::Untracked
        );
        gpu_copy(host, &a, &b, 4096);
        views.finish();
        assert_eq!(&dst[..4096], &src[..4096]);
        super::super::TEST_UNTRACKED_BUFFERS.with(|t| t.set(None));
    }
}

#[cfg(test)]
mod stretch_tests {
    use super::*;

    #[test]
    fn kept_stretches_answer_inside_and_below_and_are_forgotten_on_replacement() {
        let base = 0x7000_0000_0000usize;
        STRETCHES.lock().unwrap().insert(base, base + (8 << 20));
        // Inside, with room for a constant buffer; and an address below one
        // seen first (the stretch begins at its mapping's first byte).
        assert_eq!(
            stretch_end(base + (1 << 20), 64 << 10),
            Some(base + (8 << 20))
        );
        assert_eq!(stretch_end(base, 64 << 10), Some(base + (8 << 20)));
        // Too near the end, or before it.
        assert_eq!(stretch_end(base + (8 << 20) - 4096, 64 << 10), None);
        assert_eq!(stretch_end(base - 4096, 4096), None);
        // A replacement touching its last page forgets it; one beside it not.
        forget_stretches(base + (8 << 20), 4096);
        assert!(stretch_end(base, 4096).is_some());
        forget_stretches(base + (8 << 20) - 4096, 4096);
        assert_eq!(stretch_end(base, 4096), None);
    }

    #[test]
    fn readable_region_reports_the_mapping_start() {
        let v = vec![0u8; 1 << 20];
        let at = v.as_ptr() as usize + (512 << 10);
        let (lo, end) = readable_region(at, 64 << 10).unwrap();
        assert!(lo <= at && end == at + (64 << 10));
    }
}

#[cfg(test)]
mod write_back_tests {
    use super::changed_runs;

    #[test]
    fn only_bytes_the_gpu_changed_are_named() {
        let before = [0u8; 64];
        let mut after = before;
        after[3] = 1;
        after[4] = 2;
        after[40] = 9;
        after[63] = 7;
        assert_eq!(changed_runs(&before, &after), [(3, 5), (40, 41), (63, 64)]);
        assert!(changed_runs(&before, &before).is_empty());
        assert_eq!(changed_runs(&[1, 2, 3], &[9, 9, 9]), [(0, 3)]);
    }

    /// The title's memory while a run is with the GPU: the GPU stores two
    /// counters 32 bytes apart in its copy, the title's CPU stores a pointer
    /// between them in its memory. After the write-back the memory holds all
    /// three (the old code wrote the copy's stale bytes over the pointer).
    #[test]
    fn a_cpu_store_into_a_gap_made_during_the_run_survives_the_write_back() {
        let mut memory = [0u8; 96];
        memory[16..24].copy_from_slice(&0x1111_1111_1111_1111u64.to_le_bytes());
        let before = memory; // the shadow's copy when the run was encoded
        let mut shadow = before;
        shadow[8..12].copy_from_slice(&1u32.to_le_bytes()); // the GPU's stores
        shadow[40..44].copy_from_slice(&1u32.to_le_bytes());
        memory[16..24].copy_from_slice(&0x0000_007d_bd34_9fe0u64.to_le_bytes()); // the CPU's, meanwhile
        for (start, end) in changed_runs(&before, &shadow) {
            memory[start..end].copy_from_slice(&shadow[start..end]);
        }
        assert_eq!(u32::from_le_bytes(memory[8..12].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(memory[40..44].try_into().unwrap()), 1);
        assert_eq!(
            u64::from_le_bytes(memory[16..24].try_into().unwrap()),
            0x0000_007d_bd34_9fe0,
            "the CPU's store was undone"
        );
    }
}

#[cfg(test)]
mod physical_tests {
    use super::*;
    use xenora_host::services::memory::{phys, vm};

    /// The title's streaming allocator shows a freed physical page at another
    /// address for its next owner. What the GPU was given to write is found by
    /// the page, under the address it had then.
    #[test]
    fn a_page_the_gpu_was_given_to_write_is_found_under_its_next_address() {
        const P: usize = phys::PAGE64K;
        let pages = phys::allocate(2).expect("physical pages");
        let pool: Vec<usize> = pages
            .iter()
            .map(|&p| phys::resolve(p).expect("a pool slice"))
            .collect();
        let reserve = || {
            vm::reserve(None, 2 * P, vm::PAGE_READWRITE, &vm::ReserveOpts::default())
                .expect("a reservation")
        };
        let (old, new) = (reserve(), reserve());
        vm::map_physical(old, P, Some(pool[0])).expect("mapped");
        vm::map_physical(old + P, P, Some(pool[1])).expect("mapped");
        // A view of 0x300 bytes that begins in the first page and ends in the second.
        note_writable(old + P - 0x100, 0x300, "unordered view", 7);
        note_writable(old + P - 0x100, 0x300, "unordered view", 9);
        // Asked at the same address: found, not called another address.
        let same = physical_report(&[(old + 0x40) as u64]);
        assert!(
            same.contains("frames 7 to 9") && !same.contains("ANOTHER ADDRESS"),
            "{same}"
        );
        // The title unmaps the second page and shows it elsewhere: the next owner's chunk.
        vm::map_physical(old + P, P, None).expect("unmapped");
        vm::map_physical(new, P, Some(pool[1])).expect("mapped at its next address");
        let report = physical_report(&[(new + 0x18) as u64]);
        assert!(
            report.contains("ANOTHER ADDRESS")
                && report.contains(&format!("{:#x}", old + P))
                && report.contains("frames 7 to 9"),
            "{report}"
        );
        assert!(report.contains("frames behind the title"), "{report}");
        // A page the GPU was never given: nothing said of it.
        vm::map_physical(new + P, P, Some(pool[0])).ok();
        let other = reserve();
        let fresh = phys::allocate(1)
            .and_then(|p| phys::resolve(p[0]))
            .expect("a page");
        vm::map_physical(other, P, Some(fresh)).expect("mapped");
        assert!(!physical_report(&[other as u64]).contains("was given to the GPU"));
    }
}
