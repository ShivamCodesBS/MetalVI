//! `XH_MEM_ARENA=1`: persistent zero-copy Metal slab arena over VM-managed guest memory.
//!
//! Without the arena, `buffers.rs` wraps title memory in 64 KiB / 2 MiB pieces on demand
//! via trial-and-error `newBufferWithBytesNoCopy`, drops every kept buffer every 64 frames
//! (`XH_GPU_KEPT_NET_FRAMES`), and `heaps.rs` duplicates thousands of buffer pieces into
//! each heap mirror's `MTLResidencySet` while `draw.rs` queries `mach_vm_region` for root
//! views and names read-only buffers to encoders.
//!
//! With `XH_MEM_ARENA=1`:
//! * Committed, readable spans come directly from `vm::committed_run` / `vm::readable_run`
//!   (zero `mach_vm_region` syscalls for VM-managed memory).
//! * Managed memory is wrapped into strictly disjoint, persistent `MTLBuffer` slabs aligned
//!   to `XH_MEM_ARENA_SLAB_MB` (default 8 MiB) and clamped to the contiguous committed run.
//!   Overlapping slabs coalesce monotonically to their committed union so no two live arena
//!   `MTLBuffer`s ever alias the same physical page.
//! * All live arena slabs live in one queue-level `MTLResidencySet` attached once to
//!   `host.queue` and committed only when slabs are added or retired (deferred until
//!   in-flight command buffers finish).
//! * Invalidations arrive from `vm.rs` (`mapping_replaced` via `buffers::replaced`, and
//!   `protection_changed(..., false)` via `readable::protected`). Slabs are never dropped
//!   by the 64-frame global net; only slabs overlapping an invalidation are evicted.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Mutex, RwLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLAllocation, MTLBuffer, MTLCommandQueue, MTLDevice, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions,
};

use super::buffers::View;
use super::{Buffer, Host, Shared};

const PAGE: usize = 4096;
/// Root view scan window matching `draw.rs` (`WINDOW = 4 MiB`).
const ROOT_WINDOW: usize = 4 << 20;

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `XH_MEM_ARENA=1` is active.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ENABLED.with(|t| t.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_MEM_ARENA").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::warn!(
                slab_kb = slab_size() >> 10,
                "XH_MEM_ARENA=1: persistent zero-copy Metal slab arena enabled for VM-managed guest memory"
            );
        }
        on
    })
}

/// Target slab alignment/granularity in bytes (`XH_MEM_ARENA_SLAB_KB`, default 512 KiB;
/// also honors `XH_MEM_ARENA_SLAB_MB` if set). Kept at 512 KiB (8 Xbox 64 KiB pages)
/// so sparse CBVs/buffers inside large committed regions never over-wire 2 MiB of
/// untouched/compressed unified RAM into GPU residency sets.
fn slab_size() -> usize {
    static SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| {
        if let Some(kb) = std::env::var("XH_MEM_ARENA_SLAB_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            return kb.clamp(64, 65_536).next_power_of_two() << 10;
        }
        if let Some(mb) = std::env::var("XH_MEM_ARENA_SLAB_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            return mb.clamp(1, 64).next_power_of_two() << 20;
        }
        256 << 10
    })
}

/// Frames an unpinned non-resident slab may sit untouched before `trim_cold_slabs`
/// evicts it (`XH_MEM_ARENA_IDLE_FRAMES`, default 30; `0`: never).
fn idle_frames() -> u64 {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| {
        std::env::var("XH_MEM_ARENA_IDLE_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(30)
    })
}

#[inline]
fn current_frame() -> u64 {
    super::stats::C.frames.load(Relaxed)
}

#[inline]
fn touch_frame(slab: &Slab) {
    let frame = current_frame();
    if slab.last_used_frame.load(Relaxed) != frame {
        slab.last_used_frame.store(frame, Relaxed);
    }
}

/// One persistent, non-overlapping slab of VM-managed guest memory.
struct Slab {
    start: usize,
    end: usize,
    buffer: Buffer,
    resident: bool,
    pin_count: AtomicU32,
    last_used_frame: AtomicU64,
}

type Alloc = Retained<ProtocolObject<dyn MTLAllocation>>;

struct Leaving {
    until: u64,
    key: usize,
    allocation: Alloc,
    /// For the report of a failed command buffer ([`removed_report`]): why
    /// it left, how many heap pieces pinned it then, and the frame.
    why: &'static str,
    pins: u32,
    frame: u64,
}

struct Residency {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    queue_ptr: usize,
    members: HashMap<usize, Alloc>,
    leaving: VecDeque<Leaving>,
    /// Latest `(until, bytes)` for every allocation key queued in `leaving` and
    /// NOT currently re-pinned in `members`. Always disjoint from `members`.
    leaving_latest: HashMap<usize, (u64, u64)>,
    dirty: bool,
}

#[derive(Default)]
struct State {
    slabs: BTreeMap<usize, Slab>,
    residency: Option<Residency>,
    /// `XH_MEM_ARENA_HOLD_PINNED=1`: buffers of slabs that were replaced or evicted
    /// while heap pieces pinned them, by buffer address: they stay in the
    /// residency set until the last piece lets go (or [`HOLD_FRAMES`] pass).
    held: BTreeMap<usize, Held>,
}

/// A replaced slab's buffer that pieces still point into.
struct Held {
    buffer: Buffer,
    pins: u32,
    since: u64,
}

/// `XH_MEM_ARENA_HOLD_PINNED=1` (off by default): a resident slab that is merged
/// into a larger one, or evicted because its mapping was replaced, while heap
/// pieces pin it, keeps its buffer in the residency set until those pieces let go.
/// Without it the buffer leaves the set at once (after the command buffers in
/// flight), and a piece that is bound again before the heap's mirror has moved it
/// to the new slab reads an address the GPU no longer has: a GPU address fault
/// (`XH_GPU_ARENA_CHECK`, run um_fc6: 405,272 "live pieces not resident").
fn hold_pinned() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_MEM_ARENA_HOLD_PINNED").is_ok_and(|v| v.trim() == "1"))
}

/// Frames after which a held buffer is let go whatever its pins say (a piece that
/// was dropped without unpinning must not wire memory for good).
const HOLD_FRAMES: u64 = 1800;
static HELD_EVER: AtomicU64 = AtomicU64::new(0);
static HELD_LET_GO: AtomicU64 = AtomicU64::new(0);
static HELD_EXPIRED: AtomicU64 = AtomicU64::new(0);

fn buffer_key(buffer: &Buffer) -> usize {
    Retained::as_ptr(&buffer.0) as *const () as usize
}

/// A resident slab's buffer leaves the arena: out of the residency set, or held in
/// it while `pins` pieces point into it.
fn retire_or_hold(state: &mut State, buffer: &Buffer, why: &'static str, pins: u32) {
    if pins > 0 && hold_pinned() {
        HELD_EVER.fetch_add(1, Relaxed);
        state.held.insert(
            buffer_key(buffer),
            Held {
                buffer: buffer.clone(),
                pins,
                since: current_frame(),
            },
        );
        return;
    }
    retire_from_residency(&mut state.residency, buffer, why, pins);
}

/// A piece lets go of a buffer that is no live slab's: if it is held, one pin less,
/// and out of the residency set with the last.
fn unpin_held(buffer: &Buffer) {
    if !hold_pinned() {
        return;
    }
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    let key = buffer_key(buffer);
    let Some(held) = state.held.get_mut(&key) else {
        return;
    };
    held.pins = held.pins.saturating_sub(1);
    if held.pins == 0 {
        let held = state.held.remove(&key).expect("just found");
        HELD_LET_GO.fetch_add(1, Relaxed);
        retire_from_residency(
            &mut state.residency,
            &held.buffer,
            "unpinned after it was replaced (held till then)",
            0,
        );
    }
}

/// A piece attaches to a buffer that is no live slab's: resident still if it is held.
fn pin_held(buffer: &Buffer) -> bool {
    if !hold_pinned() {
        return false;
    }
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    match state.held.get_mut(&buffer_key(buffer)) {
        Some(held) => {
            held.pins += 1;
            true
        }
        None => false,
    }
}

/// Held buffers older than [`HOLD_FRAMES`] leave the residency set.
fn let_go_old_held(frame: u64) {
    if !hold_pinned() {
        return;
    }
    {
        let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
        if !state.held.values().any(|h| h.since + HOLD_FRAMES < frame) {
            return;
        }
    }
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    let old: Vec<usize> = state
        .held
        .iter()
        .filter(|(_, h)| h.since + HOLD_FRAMES < frame)
        .map(|(&k, _)| k)
        .collect();
    for key in old {
        if let Some(held) = state.held.remove(&key) {
            HELD_EXPIRED.fetch_add(1, Relaxed);
            retire_from_residency(
                &mut state.residency,
                &held.buffer,
                "held too long after it was replaced",
                held.pins,
            );
        }
    }
}

// SAFETY: `MTLResidencySet` and `MTLAllocation` / `MTLBuffer` are thread-safe Metal objects
// guarded here by `RwLock<State>`.
unsafe impl Send for State {}
unsafe impl Sync for State {}

static ARENA: RwLock<State> = RwLock::new(State {
    slabs: BTreeMap::new(),
    residency: None,
    held: BTreeMap::new(),
});
/// Pending invalidations reported by `vm.rs` under its lock; drained in `settle()`.
static INVALIDATED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// Bumped on every invalidation; prevents caching a slab created concurrently with an unmap/remap.
static SEQ: AtomicU64 = AtomicU64::new(0);
/// Wraps whose slab was not kept because an invalidation came between the miss and the
/// insert (the view they return is in no slab: nothing publishes its pages).
pub(crate) static RACED: AtomicU64 = AtomicU64::new(0);
/// `XH_MEM_ARENA_RACE_BY_RANGE=1`: of those, the ones kept after all: no invalidation
/// since the miss touched the slab's memory.
pub(crate) static RACED_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// The latest invalidations with the `SEQ` each made (`race_by_range`).
static RECENT: Mutex<std::collections::VecDeque<(u64, usize, usize)>> =
    Mutex::new(std::collections::VecDeque::new());
const RECENT_KEPT: usize = 4096;

/// `XH_MEM_ARENA_RACE_BY_RANGE=1` (off by default). `SEQ` counts every invalidation of
/// title memory anywhere, so while the world loads (tens of thousands of replaced
/// mappings) nearly every wrap "raced" and its slab was thrown away: the bind got a
/// buffer in no slab and the page table nothing (the loading artwork's black frames
/// that `XH_GPU_PAGE_SERVE_AT_BIND` could not serve, run `la_10`: 34 of 1010). With
/// the switch a wrap raced only with an invalidation that overlaps the slab it made.
fn race_by_range() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !cfg!(test) && std::env::var("XH_MEM_ARENA_RACE_BY_RANGE").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!("[xhost] XH_MEM_ARENA_RACE_BY_RANGE=1: a new arena slab is dropped only if an invalidation since its miss overlaps it");
        }
        on
    })
}

/// Whether an invalidation after `seq` overlaps `[lo, hi)`, or one may have (more of them
/// since than are kept).
fn raced_over(seq: u64, lo: usize, hi: usize) -> bool {
    let recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    match recent.front() {
        Some(&(first, _, _)) if first <= seq + 1 => {}
        _ => return true,
    }
    recent
        .iter()
        .rev()
        .take_while(|&&(n, _, _)| n > seq)
        .any(|&(_, at, end)| at < hi && end > lo)
}

pub(crate) static HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static MISSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static ROOT_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ROOT_UNREADABLE: AtomicU64 = AtomicU64::new(0);
pub(crate) static SLABS_MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static SLABS_COALESCED: AtomicU64 = AtomicU64::new(0);
pub(crate) static SLABS_EVICTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static SLABS_DEMOTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static SLABS_DEMOTED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static RESIDENCY_COMMITS: AtomicU64 = AtomicU64::new(0);

fn alloc_of(buffer: &Buffer) -> Alloc {
    use objc2::Message;
    let allocation: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*buffer.0);
    allocation.retain()
}

fn alloc_key(a: &Alloc) -> usize {
    Retained::as_ptr(a) as *const () as usize
}

fn arena_residency_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_RESIDENCY_SET").map_or(true, |v| v.trim() != "0"))
}

/// Re-attaches the arena's queue-level residency set to a renewed command queue (`Queue::renew`).
pub(crate) fn requeue(queue: &ProtocolObject<dyn MTLCommandQueue>) {
    if !enabled() {
        return;
    }
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    let Some(res) = state.residency.as_mut() else {
        return;
    };
    MTLCommandQueue::addResidencySet(queue, &res.set);
    res.queue_ptr = (queue as *const ProtocolObject<dyn MTLCommandQueue>) as *const () as usize;
    res.set.commit();
    res.dirty = false;
}

/// Ensures the queue-level residency set exists and is attached to `host.queue`.
fn ensure_residency<'a>(state: &'a mut State, host: &Host) -> Option<&'a mut Residency> {
    if !arena_residency_enabled() {
        return None;
    }
    let queue_ptr = (&*host.queue as *const ProtocolObject<dyn objc2_metal::MTLCommandQueue>)
        as *const () as usize;
    if let Some(res) = state.residency.as_mut() {
        if res.queue_ptr != queue_ptr {
            MTLCommandQueue::addResidencySet(&*host.queue, &res.set);
            res.queue_ptr = queue_ptr;
            res.dirty = true;
        }
        return state.residency.as_mut();
    }
    let desc = MTLResidencySetDescriptor::new();
    let set = host
        .device
        .newResidencySetWithDescriptor_error(&desc)
        .ok()?;
    MTLCommandQueue::addResidencySet(&*host.queue, &set);
    let mut members = HashMap::new();
    for slab in state.slabs.values().filter(|s| s.resident) {
        let alloc = alloc_of(&slab.buffer);
        set.addAllocation(&alloc);
        members.insert(alloc_key(&alloc), alloc);
    }
    let dirty = !members.is_empty();
    state.residency = Some(Residency {
        set,
        queue_ptr,
        members,
        leaving: VecDeque::new(),
        leaving_latest: HashMap::new(),
        dirty,
    });
    state.residency.as_mut()
}

fn add_to_residency(state: &mut State, host: &Host, buffer: &Buffer) -> bool {
    let Some(res) = ensure_residency(state, host) else {
        return false;
    };
    let alloc = alloc_of(buffer);
    let key = alloc_key(&alloc);
    if let std::collections::hash_map::Entry::Vacant(e) = res.members.entry(key) {
        // If this allocation was still queued in `leaving` (never removed from
        // `res.set` yet), reclaiming it from `leaving_latest` keeps it resident
        // without even triggering a redundant `MTLResidencySet::commit()`.
        if res.leaving_latest.remove(&key).is_none() {
            res.set.addAllocation(&alloc);
            res.dirty = true;
        }
        e.insert(alloc);
    }
    true
}

fn retire_from_residency(
    residency: &mut Option<Residency>,
    buffer: &Buffer,
    why: &'static str,
    pins: u32,
) {
    let Some(res) = residency.as_mut() else {
        return;
    };
    let key = Retained::as_ptr(&buffer.0) as *const () as usize;
    if let Some(alloc) = res.members.remove(&key) {
        // Defer removal until every in-flight AND currently-open command buffer
        // has finished (`barrier_serial()` = `last + 1` while a CB is open, else `last`).
        let (_done, _last, barrier, _unfinished) = super::exec::in_flight::snapshot();
        let bytes = MTLAllocation::allocatedSize(&*alloc) as u64;
        res.leaving_latest.insert(key, (barrier, bytes));
        res.leaving.push_back(Leaving {
            until: barrier,
            key,
            allocation: alloc,
            why,
            pins,
            frame: current_frame(),
        });
    }
}

/// `XH_MEM_ARENA_EAGER=1` (a testing aid): a slab that is to leave the
/// residency set leaves it at the first commit after its command buffers
/// have finished, not when 32 of them or 32 MiB wait or an addition commits
/// the set anyway. Whatever still holds such a slab's GPU address then
/// (see [`check_on`]) reads memory that is not resident much sooner.
fn eager() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_MEM_ARENA_EAGER").is_ok_and(|v| v.trim() == "1"))
}

/// `XH_GPU_ARENA_CHECK=1`: at every commit of a command buffer, whatever
/// reaches title memory by a GPU address WITHOUT being named to an encoder
/// (it counts on the arena's queue-level residency set) is looked up in
/// that set: the heap mirrors' pieces marked `arena_resident`
/// (`heaps::check_at_commit`) and the read-only root views whose naming was
/// skipped ([`relied`]). One that is not in the set is a GPU address fault
/// for the program that reads through it (`kIOGPUCommandBufferCallbackErrorPageFault`).
/// Counted, said (the first 32 and powers of two), and kept by command
/// buffer number for a failed one's report ([`check_report`]).
pub(crate) fn check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_ARENA_CHECK").is_ok_and(|v| v.trim() == "1"))
}

/// A slab taken out of the residency set: for the report of a failed
/// command buffer and for [`check_on`]'s findings.
#[derive(Clone, Copy)]
struct Removed {
    key: usize,
    start: usize,
    len: usize,
    gpu: u64,
    why: &'static str,
    pins: u32,
    retired_frame: u64,
    removed_frame: u64,
    /// The last command buffer committed when it was taken out.
    removed_at: u64,
}

static REMOVED: Mutex<VecDeque<Removed>> = Mutex::new(VecDeque::new());
pub(crate) static REMOVED_PINNED: AtomicU64 = AtomicU64::new(0);

fn note_removed(item: &Leaving, last: u64) {
    use objc2::runtime::NSObjectProtocol;
    // (Asked first: not every allocation answers these, and a message an
    // object does not answer raises an exception; see `heaps::note_removal`.)
    let buffer = item.allocation.respondsToSelector(objc2::sel!(gpuAddress))
        && item.allocation.respondsToSelector(objc2::sel!(contents))
        && item.allocation.respondsToSelector(objc2::sel!(length));
    // SAFETY: selectors of MTLBuffer, asked only of an object that answers them.
    let (start, gpu, len) = if buffer {
        unsafe {
            let contents: *mut std::ffi::c_void = objc2::msg_send![&*item.allocation, contents];
            let gpu: u64 = objc2::msg_send![&*item.allocation, gpuAddress];
            let len: usize = objc2::msg_send![&*item.allocation, length];
            (contents as usize, gpu, len)
        }
    } else {
        (0, 0, 0)
    };
    if item.pins != 0 {
        REMOVED_PINNED.fetch_add(1, Relaxed);
    }
    let mut ring = REMOVED.lock().unwrap_or_else(|e| e.into_inner());
    if ring.len() >= 1024 {
        ring.pop_front();
    }
    ring.push_back(Removed {
        key: item.key,
        start,
        len,
        gpu,
        why: item.why,
        pins: item.pins,
        retired_frame: item.frame,
        removed_frame: current_frame(),
        removed_at: last,
    });
}

fn removed_line(r: &Removed) -> String {
    format!(
        "slab title {:#x}..{:#x} gpu {:#x} left the set at command buffer {} (frame {}): {} in frame {} with {} pins",
        r.start,
        r.start + r.len,
        r.gpu,
        r.removed_at,
        r.removed_frame,
        r.why,
        r.retired_frame,
        r.pins
    )
}

/// Whether each allocation (by address) is in the arena's residency set
/// now: a member, or retired and not yet taken out.
pub(crate) fn in_set_each(keys: &[usize]) -> Vec<bool> {
    let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
    match state.residency.as_ref() {
        Some(res) => keys
            .iter()
            .map(|k| res.members.contains_key(k) || res.leaving_latest.contains_key(k))
            .collect(),
        None => vec![false; keys.len()],
    }
}

thread_local! {
    /// [`check_on`]: the buffers this thread's open command buffer reads
    /// through root views that were not named to an encoder (address, the
    /// title memory it begins at, its GPU address).
    static RELIED: std::cell::RefCell<Vec<(usize, usize, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`check_on`]: `buffer` is read by the command buffer being encoded and
/// was not named to its encoder, because its view said `arena_resident`.
pub(crate) fn relied(buffer: &Buffer) {
    if !check_on() {
        return;
    }
    let key = Retained::as_ptr(&buffer.0) as *const () as usize;
    RELIED.with(|r| {
        let mut r = r.borrow_mut();
        if r.len() < 1 << 16 && !r.iter().rev().take(8).any(|e| e.0 == key) {
            r.push((
                key,
                buffer.contents().as_ptr() as usize,
                buffer.gpuAddress(),
            ));
        }
    });
}

/// One finding of [`check_on`], by the number of the command buffer that
/// was about to be committed.
struct Finding {
    serial: u64,
    frame: u64,
    text: String,
}

static FINDINGS: Mutex<VecDeque<Finding>> = Mutex::new(VecDeque::new());
pub(crate) static CHECKS: AtomicU64 = AtomicU64::new(0);
pub(crate) static FOUND_PIECES: AtomicU64 = AtomicU64::new(0);
pub(crate) static FOUND_PIECES_DEAD: AtomicU64 = AtomicU64::new(0);
pub(crate) static FOUND_VIEWS: AtomicU64 = AtomicU64::new(0);
/// Textures a slot keeps that no residency set holds; and textures of a
/// Metal heap whose `heap_resident` flag is off (counted, not a finding).
pub(crate) static FOUND_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static FOUND_TEXTURES_FLAG: AtomicU64 = AtomicU64::new(0);
/// Textures a slot keeps that were emptied as idle and not restored (per commit).
pub(crate) static FOUND_TEXTURES_EMPTY: AtomicU64 = AtomicU64::new(0);
/// Empty textures found in a mirror's residency set (per commit).
pub(crate) static FOUND_EMPTY_IN_SET: AtomicU64 = AtomicU64::new(0);
/// Command buffers committed with at least one finding.
pub(crate) static FOUND_COMMITS: AtomicU64 = AtomicU64::new(0);

/// What is known of how the allocation at `key` left the set.
pub(crate) fn how_removed(key: usize) -> String {
    let ring = REMOVED.lock().unwrap_or_else(|e| e.into_inner());
    ring.iter().rev().find(|r| r.key == key).map_or_else(
        || "not among the last 1024 removals (never in the set, or long gone)".to_owned(),
        removed_line,
    )
}

/// [`check_on`]: a finding for command buffer `serial`.
pub(crate) fn found(serial: u64, frame: u64, text: String) {
    // (Texture findings are rare and said apart: the pieces' would drown them.)
    static SAID: AtomicU64 = AtomicU64::new(0);
    static SAID_TEXTURES: AtomicU64 = AtomicU64::new(0);
    let n = if text.starts_with("TEXTURE") {
        SAID_TEXTURES.fetch_add(1, Relaxed).min(255)
    } else {
        SAID.fetch_add(1, Relaxed)
    };
    if (text.starts_with("TEXTURE") && n < 255)
        || (!text.starts_with("TEXTURE") && (n < 32 || n.is_power_of_two()))
    {
        tracing::warn!(n, serial, frame, "XH_GPU_ARENA_CHECK: {text}");
    }
    let mut ring = FINDINGS.lock().unwrap_or_else(|e| e.into_inner());
    if ring.len() >= 4096 {
        ring.pop_front();
    }
    ring.push_back(Finding {
        serial,
        frame,
        text,
    });
}

/// [`check_on`], for the command buffer about to be committed as number
/// `serial`: the root views this thread did not name. Returns how many are
/// not in the set.
pub(crate) fn check_views(serial: u64, frame: u64) -> usize {
    let relied = RELIED.with(|r| std::mem::take(&mut *r.borrow_mut()));
    if relied.is_empty() {
        return 0;
    }
    let keys: Vec<usize> = relied.iter().map(|e| e.0).collect();
    let mut bad = 0;
    for ((key, start, gpu), in_set) in relied.into_iter().zip(in_set_each(&keys)) {
        if !in_set {
            bad += 1;
            FOUND_VIEWS.fetch_add(1, Relaxed);
            found(
                serial,
                frame,
                format!(
                    "ROOT VIEW not named and not resident: buffer title {start:#x} gpu {gpu:#x}; {}",
                    how_removed(key)
                ),
            );
        }
    }
    bad
}

/// For a failed command buffer (number `serial`): what [`check_on`] found
/// at its commit and lately, and the arena's latest removals.
pub(crate) fn check_report(serial: u64) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    if check_on() {
        let ring = FINDINGS.lock().unwrap_or_else(|e| e.into_inner());
        let own: Vec<&Finding> = ring.iter().filter(|f| f.serial == serial).collect();
        let _ = writeln!(
            out,
            "arena check (XH_GPU_ARENA_CHECK=1): {} commits checked, {} with findings; live pieces not resident {} (dead ones {}), root views not resident {}, kept textures not resident {}, kept textures EMPTY {}, EMPTY textures in a residency set {}; FOR THIS COMMAND BUFFER ({serial}): {} ({} of them textures)",
            CHECKS.load(Relaxed),
            FOUND_COMMITS.load(Relaxed),
            FOUND_PIECES.load(Relaxed),
            FOUND_PIECES_DEAD.load(Relaxed),
            FOUND_VIEWS.load(Relaxed),
            FOUND_TEXTURES.load(Relaxed),
            FOUND_TEXTURES_EMPTY.load(Relaxed),
            FOUND_EMPTY_IN_SET.load(Relaxed),
            own.len(),
            own.iter().filter(|f| f.text.starts_with("TEXTURE")).count()
        );
        for f in own
            .iter()
            .filter(|f| f.text.starts_with("TEXTURE"))
            .take(32)
            .chain(
                own.iter()
                    .filter(|f| !f.text.starts_with("TEXTURE"))
                    .take(24),
            )
        {
            let _ = writeln!(out, "  AT ITS COMMIT {}", f.text);
        }
        let _ = writeln!(
            out,
            "heap entries held back until their texture was resident (XH_GPU_HEAP_ENTRY_AFTER_RESIDENCY): {} ({} with command buffers in flight), written since {}",
            super::heaps::HELD_BACK.load(Relaxed),
            super::heaps::HELD_BACK_UNDER_WORK.load(Relaxed),
            super::heaps::HELD_BACK_WRITTEN.load(Relaxed)
        );
        let _ = writeln!(
            out,
            "arena check: the latest findings of other command buffers:"
        );
        for f in ring.iter().rev().filter(|f| f.serial != serial).take(16) {
            let _ = writeln!(
                out,
                "  command buffer {} frame {}: {}",
                f.serial, f.frame, f.text
            );
        }
    } else {
        out.push_str("arena check: off (XH_GPU_ARENA_CHECK=1 looks, at every commit, for heap pieces and root views that count on the arena's residency set and are not in it)\n");
    }
    let ring = REMOVED.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writeln!(
        out,
        "arena: slabs taken out of the residency set while heap pieces pinned them, so far: {}; the latest removals ({} kept):",
        REMOVED_PINNED.load(Relaxed),
        ring.len()
    );
    for r in ring.iter().rev().take(24) {
        let _ = writeln!(out, "  {}", removed_line(r));
    }
    out
}

/// Records an invalidation of `[at, at + len)` from `vm.rs` (`munmap`, `wipe`,
/// `alias`, or `host_protect` -> `PROT_NONE`). Never calls into `vm.rs`.
pub(crate) fn invalidate(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    if race_by_range() {
        // (The count and its range under one lock: a wrap that sees the count sees the range.)
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        let n = SEQ.fetch_add(1, SeqCst) + 1;
        if recent.len() == RECENT_KEPT {
            recent.pop_front();
        }
        recent.push_back((n, at, at.saturating_add(len)));
    } else {
        SEQ.fetch_add(1, SeqCst);
    }
    if enabled() {
        INVALIDATED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((at, len));
    }
}

/// Drains pending invalidations between command buffers and evicts overlapping slabs.
/// Returns `(total_evicted, resident_evicted)`.
pub(crate) fn settle() -> (usize, usize) {
    if !enabled() {
        return (0, 0);
    }
    let mut ranges = std::mem::take(&mut *INVALIDATED.lock().unwrap_or_else(|e| e.into_inner()));
    if ranges.is_empty() {
        return (0, 0);
    }
    ranges.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(at, len) in &ranges {
        let end = at.saturating_add(len);
        match joined.last_mut() {
            Some((_, stop)) if at <= *stop => *stop = (*stop).max(end),
            _ => joined.push((at, end)),
        }
    }
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    let mut evicted_keys = Vec::new();
    for (&start, slab) in &state.slabs {
        let next = joined.partition_point(|&(_, stop)| stop <= start);
        let overlaps = joined.get(next).is_some_and(|&(at, _)| at < slab.end);
        if overlaps {
            evicted_keys.push(start);
        }
    }
    if evicted_keys.is_empty() {
        return (0, 0);
    }
    let mut gone = Vec::with_capacity(evicted_keys.len());
    let mut resident_evicted = 0usize;
    let res_on = arena_residency_enabled();
    for start in evicted_keys {
        if let Some(slab) = state.slabs.remove(&start) {
            super::direct::slab_gone(slab.start, slab.end, slab.buffer.gpuAddress(), None);
            if slab.resident {
                retire_or_hold(
                    &mut state,
                    &slab.buffer,
                    "evicted (its mapping was replaced or protected)",
                    slab.pin_count.load(Relaxed),
                );
                resident_evicted += 1;
            } else if !res_on {
                resident_evicted += 1;
            }
            gone.push(slab.buffer);
        }
    }
    let n = gone.len();
    drop(state);
    SLABS_EVICTED.fetch_add(n as u64, Relaxed);
    super::exec::let_go_later(gone);
    (n, resident_evicted)
}

/// Commits any pending arena residency set additions or completed deferred removals.
/// Called right before `MTLCommandBuffer::commit()` alongside `heaps::commit_residency()`.
pub(crate) fn commit_residency() {
    if !enabled() {
        return;
    }
    // (`XH_GPU_PAGE_CLEAR_AFTER_WORK=1`: page-table entries whose readers have finished.)
    super::direct::page_clear::drain();
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    let Some(res) = state.residency.as_mut() else {
        return;
    };
    let (done, last, _barrier, _unfinished) = super::exec::in_flight::snapshot();
    // Piggyback deferred removals onto commits already dirty from additions,
    // or flush once >= 32 slabs or >= 32 MiB are waiting (avoids extra IOGPU
    // commit syscalls mid-frame while reclaiming wired RAM promptly).
    let leaving_bytes: u64 = if !res.dirty && res.leaving.len() < 32 && !cfg!(test) {
        res.leaving_latest.values().map(|&(_, b)| b).sum()
    } else {
        0
    };
    if res.dirty || res.leaving.len() >= 32 || leaving_bytes >= (32 << 20) || cfg!(test) || eager()
    {
        let mut removed = 0u64;
        let mut removed_bytes = 0u64;
        while let Some(front) = res.leaving.front() {
            if front.until <= done {
                let item = res.leaving.pop_front().unwrap();
                // Only remove from `res.set` if the buffer was NOT re-pinned into
                // `res.members` and no newer unpin supersedes this entry's serial.
                if !res.members.contains_key(&item.key)
                    && res
                        .leaving_latest
                        .get(&item.key)
                        .is_some_and(|&(u, _)| u <= done)
                    && let Some((_, bytes)) = res.leaving_latest.remove(&item.key)
                {
                    res.set.removeAllocation(&item.allocation);
                    note_removed(&item, last);
                    res.dirty = true;
                    removed += 1;
                    removed_bytes += bytes;
                }
            } else {
                break;
            }
        }
        if removed != 0 {
            SLABS_DEMOTED.fetch_add(removed, Relaxed);
            SLABS_DEMOTED_BYTES.fetch_add(removed_bytes, Relaxed);
        }
    }
    if std::mem::replace(&mut res.dirty, false) {
        let started = std::time::Instant::now();
        res.set.commit();
        RESIDENCY_COMMITS.fetch_add(1, Relaxed);
        super::stats::add(&super::stats::C.residency_commits, 1);
        super::stats::add(
            &super::stats::C.residency_commit_micros,
            started.elapsed().as_micros() as u64,
        );
    }
    drop(state);
    sweep_idle_non_resident();
}

/// Evicts unpinned, non-resident arena slabs untouched for more than
/// `XH_MEM_ARENA_IDLE_FRAMES` (default 120) frames, preventing the slab map
/// from growing unboundedly across districts. Safe to call from `present.rs`,
/// `arena::settle()`, or periodic sweeps; skips all pinned (`pin_count > 0`)
/// and recently used slabs.
pub(crate) fn trim_cold_slabs(current_frame: u64) {
    if !enabled() {
        return;
    }
    let_go_old_held(current_frame);
    let idle = idle_frames();
    if idle == 0 {
        return;
    }
    // Fast read-lock pre-scan so per-frame callers take no write lock when nothing is cold.
    {
        let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
        let any_cold = state.slabs.values().any(|slab| {
            slab.pin_count.load(Relaxed) == 0
                && slab.last_used_frame.load(Relaxed).saturating_add(idle) < current_frame
                && {
                    // (Stage 3 of direct bind: a slab a record's view begins in is in use
                    // whatever the frame it was last asked for: looked at again later.)
                    let held = super::direct::pinned_in(slab.start, slab.end);
                    if held {
                        slab.last_used_frame.store(current_frame, Relaxed);
                    }
                    !held
                }
        });
        if !any_cold {
            return;
        }
    }
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    let mut evict = Vec::new();
    let mut demote = Vec::new();
    for (&start, slab) in &state.slabs {
        if slab.pin_count.load(Relaxed) == 0
            && slab.last_used_frame.load(Relaxed).saturating_add(idle) < current_frame
            && !super::direct::pinned_in(slab.start, slab.end)
        {
            if !slab.resident {
                evict.push(start);
            } else {
                // Coalesced slab that inherited residency without ever being pinned again:
                // demote first so `res.leaving` drains safely on GPU completion.
                demote.push(start);
            }
        }
    }
    for start in demote {
        let demoted_buf = if let Some(slab) = state.slabs.get_mut(&start)
            && slab.pin_count.load(Relaxed) == 0
            && slab.resident
        {
            slab.resident = false;
            slab.last_used_frame.store(current_frame, Relaxed);
            Some(slab.buffer.clone())
        } else {
            None
        };
        if let Some(buf) = demoted_buf {
            retire_from_residency(&mut state.residency, &buf, "demoted (cold, no pins)", 0);
        }
    }
    if evict.is_empty() {
        return;
    }
    let mut gone = Vec::with_capacity(evict.len());
    for start in evict {
        if let Some(slab) = state.slabs.remove(&start) {
            super::direct::slab_gone(slab.start, slab.end, slab.buffer.gpuAddress(), None);
            gone.push(slab.buffer);
        }
    }
    let n = gone.len();
    drop(state);
    SLABS_EVICTED.fetch_add(n as u64, Relaxed);
    super::exec::let_go_later(gone);
}

/// Periodic cold-slab sweep piggybacked on `commit_residency()` every 30 frames.
fn sweep_idle_non_resident() {
    static LAST_SWEEP: AtomicU64 = AtomicU64::new(0);
    let frame = current_frame();
    let last = LAST_SWEEP.load(Relaxed);
    if frame < last + 30 {
        return;
    }
    if LAST_SWEEP
        .compare_exchange(last, frame, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    trim_cold_slabs(frame);
}

/// `XH_GPU_DIRECT_BIND`: whether a slab holds whole 64 KiB pages and takes the place of every
/// slab that reaches into them. `XH_GPU_DIRECT_ARENA=0`: not (a measurement: the page
/// table then has pages two slabs share).
fn page64_rule() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::direct::on()
        && *ON
            .get_or_init(|| std::env::var("XH_GPU_DIRECT_ARENA").map_or(true, |v| v.trim() != "0"))
}

/// Whether a slab made in place of another grows by a share of it ([`lookup_or_wrap`]).
/// `XH_MEM_ARENA_GROW=1|0`; by default with `XH_GPU_DIRECT_BIND` only.
fn grow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("XH_MEM_ARENA_GROW").as_deref().map(str::trim) {
            Ok("1") => true,
            Ok("0") => false,
            _ => super::direct::on(),
        },
    )
}

/// Slabs made larger than asked because they took another's place ([`grow_on`]).
pub(crate) static GROWN: AtomicU64 = AtomicU64::new(0);

/// Looks up `[at, at + len)` in the persistent arena, creating or coalescing a slab
/// over `vm::committed_run` on a miss. Returns `None` if arena is disabled, listeners
/// are off, or `[at, at + len)` is not in VM-managed committed memory.
pub(crate) fn lookup_or_wrap(host: &Host, at: usize, len: usize) -> Option<View> {
    if !enabled() || !super::buffers::listening() || at == 0 || len == 0 {
        return None;
    }
    let end = at.checked_add(len)?;
    // (`XH_GPU_DIRECT_BIND`: the page table is there before the first slab.)
    super::direct::init(host);
    // Fast path: read-locked O(log N) lookup in strictly disjoint slabs.
    {
        let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
        if let Some((_, slab)) = state.slabs.range(..=at).next_back()
            && slab.end >= end
        {
            touch_frame(slab);
            HITS.fetch_add(1, Relaxed);
            return Some(View {
                buffer: slab.buffer.clone(),
                offset: at - slab.start,
                copy: false,
                arena_resident: slab.resident,
            });
        }
    }

    MISSES.fetch_add(1, Relaxed);
    let seq = SEQ.load(SeqCst);
    let (run_lo, run_hi) = xenora_host::services::memory::vm::committed_run(at, end)?;
    let page_lo = at & !(PAGE - 1);
    let page_hi = end.checked_next_multiple_of(PAGE)?;
    if run_lo > page_lo || run_hi < page_hi {
        return None;
    }
    // `XH_GPU_DIRECT_BIND`: ONE SLAB A 64 KiB PAGE. A direct-bind program finds a view's
    // memory by the 64 KiB page its first byte is in (one page-table entry a page:
    // `direct::slab_made`), so every view that begins in one such page must lie in one
    // slab. What the slab must hold then is not the view's own pages but the 64 KiB
    // pages they are in (as far as the title's memory is committed around them) and
    // every slab that reaches into those: it takes their place. (Two other forms of the
    // rule, which kept slabs beside each other over the same memory, were tried and
    // withdrawn: runs `s1b_d2`, `s1b_c3`, 12.7 GiB of buffers.)
    let (view_lo, view_hi) = (page_lo, page_hi);
    let (page_lo, page_hi) = if page64_rule() {
        const PAGE64: usize = 1 << 16;
        let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
        let (mut lo, mut hi) = (page_lo, page_hi);
        for _ in 0..8 {
            let (mut l, mut h) = (
                (lo & !(PAGE64 - 1)).max(run_lo).min(lo),
                hi.checked_next_multiple_of(PAGE64)?.min(run_hi).max(hi),
            );
            let (reach_lo, reach_hi) = (lo & !(PAGE64 - 1), hi.checked_next_multiple_of(PAGE64)?);
            if let Some((&s, slab)) = state.slabs.range(..reach_lo).next_back()
                && slab.end > reach_lo
                && s >= run_lo
                && slab.end <= run_hi
            {
                l = l.min(s);
                h = h.max(slab.end);
            }
            for (&s, slab) in state.slabs.range(reach_lo..reach_hi) {
                if s >= run_lo && slab.end <= run_hi {
                    l = l.min(s);
                    h = h.max(slab.end);
                }
            }
            if (l, h) == (lo, hi) {
                break;
            }
            (lo, hi) = (l, h);
        }
        (lo, hi)
    } else {
        (page_lo, page_hi)
    };

    // Target window aligned to `slab_size` and clamped inside `[run_lo, run_hi)`.
    // Views straddling a slab boundary or exceeding `slab_size` wrap their exact
    // page-aligned range instead of widening across multiple cells (avoiding
    // cascading coalescing and over-wiring untouched pages on 16 GiB Macs).
    let s = slab_size();
    let (mut win_lo, mut win_hi) = if page_hi - page_lo <= s {
        let cell_lo = page_lo & !(s - 1);
        let cell_hi = cell_lo.saturating_add(s);
        if page_hi <= cell_hi {
            (cell_lo.max(run_lo), cell_hi.min(run_hi))
        } else {
            (page_lo, page_hi)
        }
    } else {
        (page_lo, page_hi)
    };
    win_lo = win_lo.min(page_lo).max(run_lo);
    win_hi = win_hi.max(page_hi).min(run_hi);

    // Avoid overlapping neighboring slabs without cascading merges: trim the
    // speculative expansion `[win_lo, win_hi)` against existing slabs outside
    // `[page_lo, page_hi)`. Only coalesce if an existing slab actually overlaps
    // the requested `[page_lo, page_hi)` itself.
    {
        let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
        if let Some((_, slab)) = state.slabs.range(..=at).next_back()
            && slab.end >= end
        {
            touch_frame(slab);
            HITS.fetch_add(1, Relaxed);
            return Some(View {
                buffer: slab.buffer.clone(),
                offset: at - slab.start,
                copy: false,
                arena_resident: slab.resident,
            });
        }
        // GROWTH BY A SHARE (`grow_on`): a slab made in place of one that the view only
        // reaches out of takes more than the view asks, on the side it grows to: half of
        // what it replaces (a cell at least, 32 MiB at most), in whole 64 KiB pages, as
        // far as the committed memory goes and no other slab is (the two trims below and
        // `filed::trim`). Without it a chain of small views packed one after another made
        // the whole slab again a cell longer for every view: 7.7 GiB wrapped again in the
        // frame the world comes in (run `s1b_b0`), all of it alive until that frame's
        // lists are settled.
        if grow_on() {
            let share = |len: usize| (len / 2).clamp(s, 32 << 20).next_multiple_of(1 << 16);
            let (mut up, mut down) = (0usize, 0usize);
            let before = state
                .slabs
                .range(..page_lo)
                .next_back()
                .filter(|(_, slab)| slab.end > page_lo);
            for (&lo, slab) in before
                .into_iter()
                .chain(state.slabs.range(page_lo..page_hi))
            {
                let len = slab.end - lo;
                if len < s || lo < run_lo || slab.end > run_hi {
                    continue;
                }
                if lo < view_lo {
                    up = up.max(len);
                }
                if slab.end > view_hi {
                    down = down.max(len);
                }
            }
            if up != 0 {
                win_hi = win_hi.max(page_hi.saturating_add(share(up))).min(run_hi);
                GROWN.fetch_add(1, Relaxed);
            }
            if down != 0 {
                win_lo = win_lo.min(page_lo.saturating_sub(share(down))).max(run_lo);
                GROWN.fetch_add(1, Relaxed);
            }
        }
        // Trim speculative left expansion against a neighbor ending before `page_lo`.
        if let Some((&lo, slab)) = state.slabs.range(..page_lo).next_back() {
            if slab.end > win_lo && slab.end <= page_lo {
                win_lo = slab.end;
            } else if slab.end > page_lo && lo >= run_lo && slab.end <= run_hi {
                // Actually overlaps `[page_lo, page_hi)`: absorb it.
                win_lo = win_lo.min(lo);
                win_hi = win_hi.max(slab.end);
            }
        }
        // Trim speculative right expansion against a neighbor starting at/after `page_hi`.
        if let Some((&lo, _)) = state.slabs.range(page_hi..win_hi).next() {
            win_hi = lo;
        }
        // Any slab starting inside `[page_lo, page_hi)` actually overlaps the request: absorb it.
        for (&lo, slab) in state.slabs.range(page_lo..page_hi) {
            if lo >= run_lo && slab.end <= run_hi {
                win_lo = win_lo.min(lo);
                win_hi = win_hi.max(slab.end);
            }
        }
    }

    // Wrap `[win_lo, win_hi)` via Metal without holding the arena lock.
    // (`XH_MEM_FILE_BACKED`: pages beside the view that were given back stay out of the slab.)
    let (win_lo, win_hi) =
        xenora_host::services::memory::filed::trim(win_lo, page_lo, page_hi, win_hi);
    // (`XH_GPU_DIRECT_BIND`: what the slab takes beyond what it must hold is whole 64 KiB
    // pages: it reaches into no page a neighbour is in.)
    let (win_lo, win_hi) = if page64_rule() {
        (
            win_lo.next_multiple_of(1 << 16).min(page_lo),
            (win_hi & !0xffff).max(page_hi),
        )
    } else {
        (win_lo, win_hi)
    };
    let mut wrap_lo = win_lo;
    let mut wrap_hi = win_hi;
    // (`XH_MEM_TOUCH`: a no-copy buffer wires what it is made over, the view asked
    // for and the rest of the slab alike; noted apart. If the wide wrap is refused
    // and the exact range is wrapped instead, the rounding was noted for nothing.)
    {
        use xenora_host::services::memory::zeros;
        zeros::touched(zeros::T_ARENA_ROUND, win_lo, view_lo.saturating_sub(win_lo));
        zeros::touched(
            if view_hi - view_lo > s {
                zeros::T_ARENA_LONG
            } else {
                zeros::T_ARENA_VIEW
            },
            view_lo,
            view_hi - view_lo,
        );
        zeros::touched(
            zeros::T_ARENA_ROUND,
            view_hi,
            win_hi.saturating_sub(view_hi),
        );
    }
    // (`XH_MEM_FILE_BACKED`: what was given back of the slab's memory is read again from
    // its files first; later views into the slab find it there.)
    xenora_host::services::memory::filed::ensure(0, wrap_lo, wrap_hi - wrap_lo);
    let buf_opts = super::shared_buffer_options();
    let made = unsafe {
        host.device
            .newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(wrap_lo as *mut std::ffi::c_void)?,
                wrap_hi - wrap_lo,
                buf_opts,
                None,
            )
    };
    let raw = match made {
        Some(buf) => buf,
        None => {
            // Rare fallback (e.g., 16 KiB hardware page edge): try exact page-aligned range.
            wrap_lo = page_lo;
            wrap_hi = page_hi;
            let exact = unsafe {
                host.device
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        NonNull::new(wrap_lo as *mut std::ffi::c_void)?,
                        wrap_hi - wrap_lo,
                        buf_opts,
                        None,
                    )
            };
            match exact {
                Some(buf) => buf,
                // (`XH_GPU_DIRECT_BIND`: not even the 64 KiB pages around the view: the
                // view's own pages, and the page table says whom it then shares a page with.)
                None if (view_lo, view_hi) != (page_lo, page_hi) => {
                    wrap_lo = view_lo;
                    wrap_hi = view_hi;
                    unsafe {
                        host.device
                            .newBufferWithBytesNoCopy_length_options_deallocator(
                                NonNull::new(wrap_lo as *mut std::ffi::c_void)?,
                                wrap_hi - wrap_lo,
                                buf_opts,
                                None,
                            )?
                    }
                }
                None => return None,
            }
        }
    };
    super::buffers::WRAPPED.fetch_add(1, Relaxed);
    let buffer = Shared(raw);

    // Re-acquire write lock and check for concurrent invalidation.
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    if SEQ.load(SeqCst) != seq && {
        RACED.fetch_add(1, Relaxed);
        let over = !race_by_range() || raced_over(seq, wrap_lo, wrap_hi);
        if !over {
            RACED_ELSEWHERE.fetch_add(1, Relaxed);
        }
        over
    } {
        // An invalidation raced with our creation: do not cache in the arena.
        return Some(View {
            buffer,
            offset: at - wrap_lo,
            copy: false,
            arena_resident: false,
        });
    }
    // If another thread already inserted a slab covering `[at, end)` while we were unlocked,
    // use theirs and discard ours.
    if let Some((_, slab)) = state.slabs.range(..=at).next_back()
        && slab.end >= end
    {
        touch_frame(slab);
        return Some(View {
            buffer: slab.buffer.clone(),
            offset: at - slab.start,
            copy: false,
            arena_resident: slab.resident,
        });
    }

    // Evict any existing slabs overlapping `[wrap_lo, wrap_hi)` so slabs stay strictly disjoint.
    let mut overlap_keys = Vec::new();
    if let Some((&lo, slab)) = state.slabs.range(..wrap_lo).next_back()
        && slab.end > wrap_lo
    {
        overlap_keys.push(lo);
    }
    for (&lo, _) in state.slabs.range(wrap_lo..wrap_hi) {
        overlap_keys.push(lo);
    }
    let mut replaced_old = Vec::new();
    let mut replaced_pages = Vec::new();
    let mut was_resident = false;
    for lo in overlap_keys {
        if let Some(old) = state.slabs.remove(&lo) {
            replaced_pages.push((old.start, old.end, old.buffer.gpuAddress()));
            was_resident |= old.resident;
            if old.resident {
                retire_or_hold(
                    &mut state,
                    &old.buffer,
                    "coalesced into a larger slab",
                    old.pin_count.load(Relaxed),
                );
            }
            replaced_old.push(old.buffer);
        }
    }

    // Slabs start non-resident (ephemeral root views never pin pages in the
    // queue-level `MTLResidencySet`); `make_resident()` promotes slabs actually
    // referenced by descriptor-heap entries (or inherits residency if replacing
    // an already-resident slab).
    // (`XH_GPU_DIRECT_BIND`: a slab that takes another's place is resident from the start:
    // a direct-bind program whose encoder named the old one reads this one through the
    // page table, and nothing names it there.)
    // (Stage 3: and a slab over a page some record's view begins in.)
    let resident = if was_resident
        || (super::direct::on() && !replaced_old.is_empty())
        || super::direct::pinned_in(wrap_lo, wrap_hi)
    {
        add_to_residency(&mut state, host, &buffer)
    } else {
        false
    };
    let now_frame = current_frame();
    state.slabs.insert(
        wrap_lo,
        Slab {
            start: wrap_lo,
            end: wrap_hi,
            buffer: buffer.clone(),
            resident,
            pin_count: AtomicU32::new(0),
            last_used_frame: AtomicU64::new(now_frame),
        },
    );
    // (`XH_GPU_DIRECT_BIND`: its pages read it from here on; what the replaced slabs
    // reached beyond it reads nothing.)
    if super::direct::on() {
        super::direct::slab_made(
            wrap_lo,
            buffer.gpuAddress(),
            wrap_lo,
            wrap_hi,
            &replaced_pages,
        );
        let again: u64 = replaced_pages.iter().map(|&(s, e, _)| (e - s) as u64).sum();
        super::direct::wrapped_again(again);
        // (The large ones, said: what asked, what was made, what it took the place of.)
        if again >= 16 << 20 {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 60 {
                let old: Vec<String> = replaced_pages
                    .iter()
                    .take(6)
                    .map(|&(s, e, _)| format!("{s:#x}..{e:#x}"))
                    .collect();
                tracing::warn!(frame = current_frame(), view = format_args!("{at:#x}..{end:#x}"), view_pages = format_args!("{view_lo:#x}..{view_hi:#x}"), kept = format_args!("{page_lo:#x}..{page_hi:#x}"), slab = format_args!("{wrap_lo:#x}..{wrap_hi:#x}"), run = format_args!("{run_lo:#x}..{run_hi:#x}"), replaced = replaced_pages.len(), replaced_mb = again >> 20, first = ?old, "direct bind: a slab made in place of 16 MiB or more of slabs");
            }
        }
        for &(s, e, g) in &replaced_pages {
            super::direct::slab_gone(s, e, g, None);
        }
    }
    drop(state);

    SLABS_MADE.fetch_add(1, Relaxed);
    // Only coalescing an already-resident slab (or any slab when arena residency
    // is disabled) can displace a buffer referenced by a descriptor-heap piece.
    // Ephemeral non-resident root-view slabs must not bump `KEPT_LOST` / `KEPT_EDITS`
    // and trigger redundant full heap-mirror piece walks.
    if !replaced_old.is_empty() && (was_resident || !arena_residency_enabled()) {
        super::buffers::note_kept_edit(true);
    }
    if !replaced_old.is_empty() {
        SLABS_COALESCED.fetch_add(replaced_old.len() as u64, Relaxed);
        super::exec::let_go_later(replaced_old);
    }

    Some(View {
        buffer,
        offset: at - wrap_lo,
        copy: false,
        arena_resident: resident,
    })
}

/// `XH_GPU_PAGE_SERVE_AT_BIND=1` (`direct::page_serve`): the view `[at, at + len)` as a
/// live slab of the arena whose pages the page table reads. A bind can hold a view no
/// slab stands for any more (kept by the submission's own list of wrapped ranges after
/// the slab was evicted, or made while an invalidation elsewhere raced with the wrap and
/// so never entered the arena): the page table then has nothing for its page and a
/// direct-bind program reads zeros. `None`: no slab could be made (three tries).
pub(crate) fn serve(host: &Host, at: usize, len: usize) -> Option<View> {
    let end = at.checked_add(len.max(1))?;
    for _ in 0..3 {
        {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            if let Some((_, slab)) = state.slabs.range(..=at).next_back()
                && slab.end >= end
            {
                touch_frame(slab);
                super::direct::slab_made(slab.start, slab.buffer.gpuAddress(), at, end, &[]);
                return Some(View {
                    buffer: slab.buffer.clone(),
                    offset: at - slab.start,
                    copy: false,
                    arena_resident: slab.resident,
                });
            }
        }
        lookup_or_wrap(host, at, len.max(1))?;
    }
    None
}

/// Promotes (and increments the residency pin count of) the live arena slab
/// starting at `start` (matching `buffer`) in the arena's queue-level
/// `MTLResidencySet`. Called by `heaps.rs` when a descriptor-heap piece
/// attaches to the slab, keeping ephemeral root-view slabs out of permanent
/// wired GPU residency. Pair every `true` return with [`unpin_resident`] when
/// the piece detaches or is evicted.
pub(crate) fn make_resident(host: &Host, start: usize, buffer: &Buffer) -> bool {
    if !enabled() || !arena_residency_enabled() {
        return false;
    }
    // Fast read path: already resident; bump `pin_count` atomically while the
    // read lock prevents concurrent `unpin_resident` demotion or slab eviction.
    {
        let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
        let live = state
            .slabs
            .get(&start)
            .filter(|slab| std::ptr::eq(&*slab.buffer.0, &*buffer.0));
        let Some(slab) = live else {
            drop(state);
            return pin_held(buffer);
        };
        if slab.resident {
            slab.pin_count.fetch_add(1, Relaxed);
            touch_frame(slab);
            return true;
        }
    }
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    let matches = state
        .slabs
        .get(&start)
        .is_some_and(|s| std::ptr::eq(&*s.buffer.0, &*buffer.0));
    if !matches {
        return false;
    }
    if state.slabs[&start].resident {
        let slab = &state.slabs[&start];
        slab.pin_count.fetch_add(1, Relaxed);
        touch_frame(slab);
        return true;
    }
    let buf = state.slabs[&start].buffer.clone();
    let ok = add_to_residency(&mut state, host, &buf);
    if let Some(slab) = state.slabs.get_mut(&start) {
        slab.resident = ok;
        if ok {
            slab.pin_count.fetch_add(1, Relaxed);
            touch_frame(slab);
        }
    }
    ok
}

/// Decrements the residency pin count of the live arena slab starting at `start`
/// (matching `buffer`). When `pin_count` reaches zero and the slab is resident,
/// marks `slab.resident = false` and queues GPU-serial-safe removal from the
/// queue-level `MTLResidencySet` via `in_flight::snapshot()`'s `barrier` serial.
pub(crate) fn unpin_resident(start: usize, buffer: &Buffer) {
    if !enabled() || !arena_residency_enabled() {
        return;
    }
    // Fast read path: when `pin_count > 1`, decrement without taking the write lock.
    {
        let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
        let live = state
            .slabs
            .get(&start)
            .filter(|slab| std::ptr::eq(&*slab.buffer.0, &*buffer.0));
        let Some(slab) = live else {
            drop(state);
            unpin_held(buffer);
            return;
        };
        let mut cur = slab.pin_count.load(Relaxed);
        loop {
            if cur <= 1 {
                break;
            }
            match slab
                .pin_count
                .compare_exchange_weak(cur, cur - 1, Relaxed, Relaxed)
            {
                Ok(_) => {
                    touch_frame(slab);
                    return;
                }
                Err(next) => cur = next,
            }
        }
    }
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    let demote_buf = {
        let Some(slab) = state.slabs.get_mut(&start) else {
            return;
        };
        if !std::ptr::eq(&*slab.buffer.0, &*buffer.0) {
            return;
        }
        let prev = slab.pin_count.load(Relaxed);
        let next = prev.saturating_sub(1);
        slab.pin_count.store(next, Relaxed);
        touch_frame(slab);
        // (Stage 3 of direct bind: a slab a record's view begins in stays resident.)
        if next == 0 && slab.resident && !super::direct::pinned_in(slab.start, slab.end) {
            slab.resident = false;
            Some(slab.buffer.clone())
        } else {
            None
        }
    };
    if let Some(buf) = demote_buf {
        retire_from_residency(
            &mut state.residency,
            &buf,
            "unpinned (its last piece let go)",
            0,
        );
    }
}

/// Stage 3 of direct bind: the live slab that holds title address `at` is in the
/// arena's residency set from now on, with no pin counted for it: it stays while a
/// record's view begins in one of its pages (`direct::pinned_in`, asked where a slab
/// would be demoted). False if no slab holds `at` or there is no residency set.
pub(crate) fn keep_resident(host: &Host, at: usize) -> bool {
    if !enabled() || !arena_residency_enabled() {
        return false;
    }
    {
        let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
        match state.slabs.range(..=at).next_back() {
            Some((_, slab)) if at < slab.end => {
                if slab.resident {
                    return true;
                }
            }
            _ => return false,
        }
    }
    let mut state = ARENA.write().unwrap_or_else(|e| e.into_inner());
    let Some((start, buffer)) = state
        .slabs
        .range(..=at)
        .next_back()
        .filter(|(_, slab)| at < slab.end)
        .map(|(&start, slab)| (start, slab.buffer.clone()))
    else {
        return false;
    };
    if state.slabs[&start].resident {
        return true;
    }
    let ok = add_to_residency(&mut state, host, &buffer);
    if let Some(slab) = state.slabs.get_mut(&start) {
        slab.resident = ok;
    }
    ok
}

/// Fast path for root views (address with unknown length):
/// * `None` — arena off or `at` is outside VM-managed memory (caller falls back to kernel query).
/// * `Some(None)` — `at` is inside VM-managed memory, but uncommitted or `PAGE_NOACCESS`.
/// * `Some(Some(view))` — persistent arena view covering `at` with zero `mach_vm_region` syscalls.
pub(crate) fn root_view(host: &Host, at: usize) -> Option<Option<View>> {
    if !enabled() || !super::buffers::listening() || at == 0 {
        return None;
    }
    // Fastest path: already inside a live arena slab.
    {
        let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
        if let Some((_, slab)) = state.slabs.range(..=at).next_back()
            && at < slab.end
        {
            touch_frame(slab);
            ROOT_HITS.fetch_add(1, Relaxed);
            return Some(Some(View {
                buffer: slab.buffer.clone(),
                offset: at - slab.start,
                copy: false,
                arena_resident: slab.resident,
            }));
        }
    }
    match xenora_host::services::memory::vm::readable_run(at, ROOT_WINDOW) {
        xenora_host::services::memory::vm::VmReadable::Unmanaged => None,
        xenora_host::services::memory::vm::VmReadable::Unreadable => {
            ROOT_UNREADABLE.fetch_add(1, Relaxed);
            Some(None)
        }
        xenora_host::services::memory::vm::VmReadable::Readable { hi, .. } => {
            let len = (hi - at).min(ROOT_WINDOW).max(1);
            Some(lookup_or_wrap(host, at, len))
        }
    }
}

/// Whether `buffer` is still the live arena slab starting at `start`.
pub(crate) fn still_kept(start: usize, buffer: &Buffer) -> bool {
    if !enabled() {
        return false;
    }
    let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
    state
        .slabs
        .get(&start)
        .is_some_and(|s| std::ptr::eq(&*s.buffer.0, &*buffer.0))
}

/// Batched [`still_kept`] check under one read lock.
pub(crate) fn still_kept_each<'a>(items: &[(usize, &'a Buffer)], out: &mut [bool]) {
    if !enabled() {
        return;
    }
    let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
    for ((start, buffer), slot) in items.iter().zip(out.iter_mut()) {
        if !*slot
            && state
                .slabs
                .get(start)
                .is_some_and(|s| std::ptr::eq(&*s.buffer.0, &*buffer.0))
        {
            *slot = true;
        }
    }
}

/// Total bytes currently wrapped in live arena slabs.
pub(crate) fn bytes() -> usize {
    if !enabled() {
        return 0;
    }
    let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
    state.slabs.values().map(|s| s.end - s.start).sum()
}

/// For the owner census: every live slab as (in the residency set, start, end).
pub(crate) fn slab_ranges() -> Vec<(bool, usize, usize)> {
    if !enabled() {
        return Vec::new();
    }
    let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
    state
        .slabs
        .values()
        .map(|s| (s.resident, s.start, s.end))
        .collect()
}

/// Live allocation count and MiB held in the arena's residency set.
pub(crate) fn residency_members() -> (usize, u64) {
    if !enabled() {
        return (0, 0);
    }
    let Ok(state) = ARENA.try_read() else {
        return (0, 0);
    };
    let Some(res) = &state.residency else {
        return (0, 0);
    };
    let n = res.members.len() + res.leaving_latest.len();
    let bytes: u64 = res
        .members
        .values()
        .map(|a| MTLAllocation::allocatedSize(&**a) as u64)
        .sum::<u64>()
        + res.leaving_latest.values().map(|&(_, b)| b).sum::<u64>();
    (n, bytes >> 20)
}

/// Of the resident slabs (`(start, end)`, disjoint, by start): the bytes that lie
/// over the title memory of live host-only textures (render targets, depth
/// buffers, unordered-access textures: their contents are in Metal, the title's
/// memory under them is not what anything is made of) and of title-filled ones,
/// each byte once however many textures share it; and the largest slab. A slab is
/// wired whole, so this is memory kept in RAM for a buffer view that reaches over
/// a texture's memory (a view "to the end of its heap").
fn under_textures(resident: &[(usize, usize)]) -> (usize, usize, usize) {
    let largest = resident.iter().map(|&(s, e)| e - s).max().unwrap_or(0);
    let mut out = [0usize; 2];
    let ranges = super::textures::census_ranges();
    for (which, host_only) in [true, false].into_iter().enumerate() {
        let mut of: Vec<(usize, usize)> = ranges
            .iter()
            .filter(|r| (r.0 != 0) == host_only && r.1 < r.2)
            .map(|r| (r.1, r.2))
            .collect();
        of.sort_unstable();
        // (The union: targets of a transient heap share memory.)
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(of.len());
        for (s, e) in of {
            match merged.last_mut() {
                Some(last) if s <= last.1 => last.1 = last.1.max(e),
                _ => merged.push((s, e)),
            }
        }
        for (s, e) in merged {
            let first = resident.partition_point(|&(_, end)| end <= s);
            for &(ss, se) in &resident[first..] {
                if ss >= e {
                    break;
                }
                out[which] += se.min(e) - ss.max(s);
            }
        }
    }
    (out[0], out[1], largest)
}

/// Human-readable summary for the `Metal resources` stats line.
fn summary_slabs() -> String {
    if !enabled() {
        return String::new();
    }
    // (The resident slabs, by start: disjoint. Taken before the textures are asked,
    // so that the arena's lock is not held across theirs.)
    let resident: Vec<(usize, usize)> = {
        let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
        state
            .slabs
            .values()
            .filter(|s| s.resident)
            .map(|s| (s.start, s.end))
            .collect()
    };
    let (under_host_only, under_filled, largest) = under_textures(&resident);
    let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
    let total: usize = state.slabs.values().map(|s| s.end - s.start).sum();
    let res_slabs = state.slabs.values().filter(|s| s.resident).count();
    let res_mb: usize = state
        .slabs
        .values()
        .filter(|s| s.resident)
        .map(|s| s.end - s.start)
        .sum::<usize>()
        >> 20;
    format!(
        " [arena: {} slabs {} MB (res {} slabs {} MB, of which over the title memory of host-only textures {} MB, of title-filled ones {} MB; largest resident {} MB) hits={} misses={} root_hits={} made={} coalesced={} evicted={} demoted={} ({} MB) res_commits={} raced={} raced_elsewhere={}]",
        state.slabs.len(),
        total >> 20,
        res_slabs,
        res_mb,
        under_host_only >> 20,
        under_filled >> 20,
        largest >> 20,
        HITS.load(Relaxed),
        MISSES.load(Relaxed),
        ROOT_HITS.load(Relaxed),
        SLABS_MADE.load(Relaxed),
        SLABS_COALESCED.load(Relaxed),
        SLABS_EVICTED.load(Relaxed),
        SLABS_DEMOTED.load(Relaxed),
        SLABS_DEMOTED_BYTES.load(Relaxed) >> 20,
        RESIDENCY_COMMITS.load(Relaxed),
        RACED.load(Relaxed),
        RACED_ELSEWHERE.load(Relaxed),
    )
}

/// For the stats line: the slabs, and the held buffers (`XH_MEM_ARENA_HOLD_PINNED`).
pub(crate) fn summary() -> String {
    let mut out = summary_slabs();
    if hold_pinned() && !out.is_empty() {
        let (n, bytes) = {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            (
                state.held.len(),
                state
                    .held
                    .values()
                    .map(|h| h.buffer.length())
                    .sum::<usize>(),
            )
        };
        out.push_str(&format!("; replaced slabs held in the residency set while pinned: {n} now ({} MB), {} ever, {} let go by their pieces, {} let go after {HOLD_FRAMES} frames", bytes >> 20, HELD_EVER.load(Relaxed), HELD_LET_GO.load(Relaxed), HELD_EXPIRED.load(Relaxed)));
    }
    out
}

/// Fault-report helper: slabs covering any of `addresses`.
pub(crate) fn covering(addresses: &[u64]) -> String {
    use std::fmt::Write as _;
    if !enabled() {
        return String::new();
    }
    let Ok(state) = ARENA.try_read() else {
        return String::new();
    };
    let mut out = String::new();
    for &a in addresses {
        let a = a as usize;
        if let Some((_, slab)) = state.slabs.range(..=a).next_back()
            && a < slab.end
        {
            let _ = writeln!(
                out,
                "[xhost]   {a:#x} is in an arena slab {:#x}..{:#x}",
                slab.start, slab.end
            );
        }
    }
    let _ = writeln!(out, "[xhost]   arena slabs live: {}", state.slabs.len());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::{buffers, test_host};
    use objc2_metal::{MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder};
    use xenora_host::services::memory::{phys, vm};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    struct ArenaGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
    }
    impl ArenaGuard {
        fn new() -> Self {
            let lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            TEST_ENABLED.with(|t| t.set(Some(true)));
            buffers::LISTENING_TEST.with(|t| t.set(true));
            let _ = vm::on_mapping_replaced(buffers::replaced);
            let _ = vm::on_protection_changed(crate::metal::readable::protected);
            Self { _lock: lock }
        }
    }
    impl Drop for ArenaGuard {
        fn drop(&mut self) {
            TEST_ENABLED.with(|t| t.set(None));
            buffers::LISTENING_TEST.with(|t| t.set(false));
        }
    }

    /// Arena wraps a VM-managed committed reservation into one persistent slab,
    /// serves repeated lookups and root views from that exact MTLBuffer, executes
    /// a real Metal GPU blit through the slab, and evicts it cleanly on decommit/remap.
    #[test]
    fn arena_slabs_persist_coalesce_and_invalidate_on_vm_events() {
        let Some(host) = test_host() else { return };
        let _guard = ArenaGuard::new();

        const G: usize = vm::GRANULARITY;
        let s = slab_size();
        let raw_base = vm::reserve(
            None,
            s + 8 * G,
            vm::PAGE_READWRITE,
            &vm::ReserveOpts::default(),
        )
        .expect("reserve");
        let base = raw_base.next_multiple_of(s);
        vm::commit(base + G, 2 * G, vm::PAGE_READWRITE).expect("commit");
        // SAFETY: committed RW pages.
        unsafe {
            std::slice::from_raw_parts_mut((base + G) as *mut u8, G).fill(0x3c);
            std::slice::from_raw_parts_mut((base + 2 * G) as *mut u8, G).fill(0x00);
        }

        // Lookup inside committed run -> one arena slab covering [base+G .. base+3G).
        // Slabs start non-resident (ephemeral root views) until promoted by `make_resident`.
        let v1 = lookup_or_wrap(host, base + G + 0x123, 0x400).expect("v1");
        let v2 = lookup_or_wrap(host, base + 2 * G + 0x456, 0x400).expect("v2");
        assert!(
            std::ptr::eq(&*v1.buffer.0, &*v2.buffer.0),
            "both views share one arena slab"
        );
        assert!(
            !v1.arena_resident,
            "slab starts non-resident until promoted"
        );
        assert!(
            make_resident(host, v1.buffer.contents().as_ptr() as usize, &v1.buffer),
            "slab promotes to arena residency set"
        );
        let v1_res = lookup_or_wrap(host, base + G + 0x123, 0x400).expect("v1 resident");
        assert!(
            v1_res.arena_resident,
            "promoted slab reports arena_resident=true"
        );
        assert!(still_kept(
            v1.buffer.contents().as_ptr() as usize,
            &v1.buffer
        ));

        // Root view fast path hits the same slab for readable addresses and rejects reserved holes.
        let rv = root_view(host, base + 2 * G + 0x80)
            .expect("managed")
            .expect("readable");
        assert!(std::ptr::eq(&*rv.buffer.0, &*v1.buffer.0));
        assert!(
            root_view(host, base + 0x10).expect("managed").is_none(),
            "reserved hole must be unreadable"
        );

        // Commit residency and verify real Metal GPU copy through the arena slab.
        commit_residency();
        objc2::rc::autoreleasepool(|_| {
            let cmd = host.queue.commandBuffer().unwrap();
            let blit = cmd.blitCommandEncoder().unwrap();
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &v1.buffer, v1.offset, &v2.buffer, v2.offset, 0x400,
                );
            }
            blit.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
        });
        let dst = unsafe { std::slice::from_raw_parts((base + 2 * G + 0x456) as *const u8, 0x400) };
        assert!(
            dst.iter().all(|&b| b == 0x3c),
            "GPU blit wrote through arena slab in place"
        );

        // Commit adjacent pages [base+3G .. base+5G): non-overlapping access
        // trims against the existing slab (no cascading merge), whereas a view
        // straddling the boundary coalesces cleanly into one slab.
        vm::commit(base + 3 * G, 2 * G, vm::PAGE_READWRITE).expect("commit more");
        let v3 = lookup_or_wrap(host, base + 3 * G + 0x20, 0x200).expect("v3");
        assert!(
            !std::ptr::eq(&*v3.buffer.0, &*v1.buffer.0),
            "non-overlapping adjacent slab does not force merge"
        );
        let v_span = lookup_or_wrap(host, base + 2 * G + 0x100, 2 * G).expect("v_span");
        let v1_after = lookup_or_wrap(host, base + G + 0x123, 0x400).expect("v1 after coalesce");
        assert!(
            std::ptr::eq(&*v_span.buffer.0, &*v1_after.buffer.0),
            "spanning view coalesced overlapping slabs"
        );
        assert!(
            v_span.arena_resident,
            "coalesced slab inherits residency from resident predecessor"
        );

        // Decommit middle page -> triggers vm mapping_replaced -> settle() evicts the slab.
        vm::decommit(base + 2 * G, G).expect("decommit");
        let (evicted, resident_evicted) = settle();
        assert!(
            evicted >= 1 && resident_evicted >= 1,
            "decommit must evict overlapping resident arena slab"
        );
        assert!(!still_kept(
            v_span.buffer.contents().as_ptr() as usize,
            &v_span.buffer
        ));
        assert!(
            root_view(host, base + 2 * G + 0x10)
                .expect("managed")
                .is_none()
        );

        // Physical page remap invalidation test (into reserved page `base + 7 * G`).
        let p = phys::allocate(2).expect("phys pages");
        let p0 = phys::resolve(p[0]).expect("p0");
        let p1 = phys::resolve(p[1]).expect("p1");
        vm::map_physical(base + 7 * G, G, Some(p0)).expect("map p0");
        let vp = lookup_or_wrap(host, base + 7 * G + 0x40, 0x100).expect("vp");
        assert!(still_kept(
            vp.buffer.contents().as_ptr() as usize,
            &vp.buffer
        ));
        vm::map_physical(base + 7 * G, G, Some(p1)).expect("remap p1");
        assert!(settle().0 >= 1, "physical remap must evict arena slab");
        assert!(!still_kept(
            vp.buffer.contents().as_ptr() as usize,
            &vp.buffer
        ));

        // PAGE_NOACCESS protection change invalidation test.
        let v4 = lookup_or_wrap(host, base + 4 * G + 0x10, 0x100).expect("v4");
        assert!(still_kept(
            v4.buffer.contents().as_ptr() as usize,
            &v4.buffer
        ));
        vm::protect(base + 4 * G, G, vm::PAGE_NOACCESS).expect("noaccess");
        assert!(settle().0 >= 1, "PAGE_NOACCESS must evict arena slab");
        assert!(!still_kept(
            v4.buffer.contents().as_ptr() as usize,
            &v4.buffer
        ));

        // Unmanaged memory returns None so buffers.rs fallback handles it.
        let host_vec = vec![0u8; 8192];
        assert!(lookup_or_wrap(host, host_vec.as_ptr() as usize, 1024).is_none());
        assert!(root_view(host, host_vec.as_ptr() as usize).is_none());

        vm::release(raw_base).expect("release");
        settle();
        commit_residency();
    }

    /// Arena slabs survive the 64-frame `buffers::settle` net (they are managed by `vm.rs`),
    /// and `Views::of` serves them with `arena_resident == true` and zero `KEPT` churn.
    #[test]
    fn arena_views_survive_64_frame_net_and_report_committed_runs() {
        let Some(host) = test_host() else { return };
        let _guard = ArenaGuard::new();

        const G: usize = vm::GRANULARITY;
        let base = vm::reserve(None, 6 * G, vm::PAGE_READWRITE, &vm::ReserveOpts::default())
            .expect("reserve");
        assert_eq!(vm::committed_run(base, base + G), None);
        assert_eq!(vm::readable_run(base, G), vm::VmReadable::Unreadable);

        vm::commit(base + G, 2 * G, vm::PAGE_READWRITE).expect("commit rw");
        vm::commit(base + 3 * G, G, vm::PAGE_READONLY).expect("commit ro");
        assert_eq!(
            vm::committed_run(base + G + 0x100, base + 2 * G),
            Some((base + G, base + 4 * G))
        );
        assert_eq!(
            vm::readable_run(base + G + 0x100, 5 * G),
            vm::VmReadable::Readable {
                lo: base + G,
                hi: base + 4 * G,
                stops: true
            }
        );

        let mut views = buffers::Views::default();
        let v1 = views.of(host, base + G + 0x40, 0x200, false).expect("v1");
        assert!(
            !v1.arena_resident,
            "ephemeral views do not auto-pin residency"
        );
        assert!(make_resident(
            host,
            v1.buffer.contents().as_ptr() as usize,
            &v1.buffer
        ));
        views.finish();

        // Crossing multiple 64-frame boundaries must NOT evict live arena slabs.
        let lost_before = buffers::kept_lost();
        buffers::settle(1);
        buffers::settle(65);
        buffers::settle(130);
        assert_eq!(
            buffers::kept_lost(),
            lost_before,
            "64-frame net must not drop managed arena slabs"
        );
        assert!(buffers::still_kept(
            v1.buffer.contents().as_ptr() as usize,
            &v1.buffer
        ));

        let v2 = views
            .of(host, base + 2 * G + 0x40, 0x200, false)
            .expect("v2");
        assert!(
            std::ptr::eq(&*v1.buffer.0, &*v2.buffer.0),
            "same persistent slab after 130 frames"
        );
        views.finish();

        // Explicit release invalidates the slab and bumps kept_lost on settle().
        vm::release(base).expect("release");
        buffers::settle(131);
        assert!(buffers::kept_lost() > lost_before);
        assert!(!buffers::still_kept(
            v1.buffer.contents().as_ptr() as usize,
            &v1.buffer
        ));
        commit_residency();
    }

    struct OpenGuard(bool);
    impl OpenGuard {
        fn begin() -> Self {
            crate::metal::exec::in_flight::open_begin();
            Self(true)
        }
        fn commit_and_wait(mut self, host: &Host) -> u64 {
            self.0 = false;
            objc2::rc::autoreleasepool(|_| {
                let cmd = host.queue.commandBuffer().unwrap();
                cmd.commit();
                let serial = crate::metal::exec::in_flight::committed(&cmd);
                cmd.waitUntilCompleted();
                serial
            })
        }
    }
    impl Drop for OpenGuard {
        fn drop(&mut self) {
            if self.0 {
                crate::metal::exec::in_flight::open_discard();
            }
        }
    }

    /// `make_resident` / `unpin_resident` reference-count pins on a slab, keep
    /// it resident until `pin_count` hits 0, defer `MTLResidencySet` removal
    /// until `done >= barrier`, and saturate safely on extra unpins.
    #[test]
    fn arena_make_and_unpin_refcount_and_serial_safe_demotion() {
        let Some(host) = test_host() else { return };
        let _guard = ArenaGuard::new();

        const G: usize = vm::GRANULARITY;
        let base = vm::reserve(None, 4 * G, vm::PAGE_READWRITE, &vm::ReserveOpts::default())
            .expect("reserve");
        vm::commit(base + G, 2 * G, vm::PAGE_READWRITE).expect("commit");

        let v = lookup_or_wrap(host, base + G + 0x40, 0x200).expect("view");
        let start = v.buffer.contents().as_ptr() as usize;
        let key = Retained::as_ptr(&v.buffer.0) as *const () as usize;
        assert!(!v.arena_resident, "slab starts unpinned and non-resident");

        // Two pins: refcount == 2, resident == true.
        assert!(make_resident(host, start, &v.buffer));
        assert!(make_resident(host, start, &v.buffer));
        {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            let slab = state.slabs.get(&start).expect("slab");
            assert!(slab.resident);
            assert_eq!(slab.pin_count.load(Relaxed), 2);
            assert!(
                state
                    .residency
                    .as_ref()
                    .expect("res")
                    .members
                    .contains_key(&key)
            );
        }

        // First unpin: refcount drops to 1; slab stays resident and in `members`.
        unpin_resident(start, &v.buffer);
        {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            let slab = state.slabs.get(&start).expect("slab");
            assert!(slab.resident, "slab must stay resident while pin_count > 0");
            assert_eq!(slab.pin_count.load(Relaxed), 1);
            assert!(
                state
                    .residency
                    .as_ref()
                    .expect("res")
                    .members
                    .contains_key(&key)
            );
        }

        // Second unpin while a command buffer is open: slab marks non-resident
        // and queues in `leaving_latest` with `until >= last + 1`.
        let demoted_before = SLABS_DEMOTED.load(Relaxed);
        let open = OpenGuard::begin();
        unpin_resident(start, &v.buffer);
        let until = {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            let slab = state.slabs.get(&start).expect("slab");
            assert!(
                !slab.resident,
                "slab marks non-resident when pin_count reaches 0"
            );
            assert_eq!(slab.pin_count.load(Relaxed), 0);
            let res = state.residency.as_ref().expect("res");
            assert!(!res.members.contains_key(&key));
            res.leaving_latest
                .get(&key)
                .expect("queued in leaving_latest")
                .0
        };

        // Extra unpin when pin_count == 0 saturates safely.
        unpin_resident(start, &v.buffer);
        {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            assert_eq!(
                state
                    .slabs
                    .get(&start)
                    .expect("slab")
                    .pin_count
                    .load(Relaxed),
                0
            );
        }

        // Commit residency before the open command buffer finishes: must NOT remove
        // while `done < until`.
        commit_residency();
        {
            let (done_now, _, _, _) = crate::metal::exec::in_flight::snapshot();
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            let res = state.residency.as_ref().expect("res");
            if done_now < until {
                assert!(
                    res.leaving_latest.contains_key(&key),
                    "must stay in residency set until GPU finishes barrier serial"
                );
            }
        }

        // Finish the open command buffer (`done >= until`) and commit residency:
        // allocation is now removed from `res.set` and `leaving_latest`.
        let serial = open.commit_and_wait(host);
        assert!(serial >= until);
        commit_residency();
        {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            let res = state.residency.as_ref().expect("res");
            assert!(!res.members.contains_key(&key));
            assert!(
                !res.leaving_latest.contains_key(&key),
                "demoted allocation must drain after GPU completion"
            );
        }
        assert!(SLABS_DEMOTED.load(Relaxed) > demoted_before);

        vm::release(base).expect("release");
        settle();
        commit_residency();
    }

    /// Re-pinning a slab before `commit_residency()` drains its `leaving` entry
    /// cancels the pending removal so the buffer stays resident, and a later
    /// unpin at a higher barrier serial is not prematurely evicted by the stale
    /// earlier `leaving` entry.
    #[test]
    fn arena_repin_before_commit_keeps_allocation_resident() {
        let Some(host) = test_host() else { return };
        let _guard = ArenaGuard::new();

        const G: usize = vm::GRANULARITY;
        let base = vm::reserve(None, 4 * G, vm::PAGE_READWRITE, &vm::ReserveOpts::default())
            .expect("reserve");
        vm::commit(base + G, 2 * G, vm::PAGE_READWRITE).expect("commit");

        let v = lookup_or_wrap(host, base + G + 0x40, 0x200).expect("view");
        let start = v.buffer.contents().as_ptr() as usize;
        let key = Retained::as_ptr(&v.buffer.0) as *const () as usize;

        assert!(make_resident(host, start, &v.buffer));
        commit_residency();

        // Unpin while CB1 is open, then immediately re-pin before CB1 completes.
        let open1 = OpenGuard::begin();
        unpin_resident(start, &v.buffer);
        {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            let res = state.residency.as_ref().expect("res");
            assert!(!res.members.contains_key(&key));
            assert!(res.leaving_latest.contains_key(&key));
        }

        // Re-pin cancels removal from `leaving_latest` and restores `members`.
        assert!(make_resident(host, start, &v.buffer));
        {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            let slab = state.slabs.get(&start).expect("slab");
            assert!(slab.resident);
            assert_eq!(slab.pin_count.load(Relaxed), 1);
            let res = state.residency.as_ref().expect("res");
            assert!(res.members.contains_key(&key));
            assert!(!res.leaving_latest.contains_key(&key));
        }

        // Completing CB1 and calling `commit_residency()` drains the stale
        // `Leaving` entry without removing `key` from `members` / `res.set`.
        let _serial1 = open1.commit_and_wait(host);
        commit_residency();
        {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            let slab = state.slabs.get(&start).expect("slab");
            assert!(
                slab.resident,
                "re-pinned slab must stay resident across commit"
            );
            assert_eq!(slab.pin_count.load(Relaxed), 1);
            let res = state.residency.as_ref().expect("res");
            assert!(res.members.contains_key(&key));
            assert!(!res.leaving_latest.contains_key(&key));
        }

        // Double-unpin superseding test: unpin at barrier A -> re-pin -> finish A ->
        // unpin again at barrier B (> A) -> `commit_residency()` drains entry A
        // without removing `key` because entry B is still pending.
        let open_a = OpenGuard::begin();
        unpin_resident(start, &v.buffer);
        assert!(make_resident(host, start, &v.buffer));
        let serial_a = open_a.commit_and_wait(host);

        let open_b = OpenGuard::begin();
        unpin_resident(start, &v.buffer);
        let until_b = {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            state
                .residency
                .as_ref()
                .expect("res")
                .leaving_latest
                .get(&key)
                .expect("entry B")
                .0
        };
        assert!(until_b > serial_a);

        commit_residency();
        {
            let (done_now, _, _, _) = crate::metal::exec::in_flight::snapshot();
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            let res = state.residency.as_ref().expect("res");
            if done_now < until_b {
                assert_eq!(
                    res.leaving_latest.get(&key).map(|&(u, _)| u),
                    Some(until_b),
                    "stale earlier Leaving entry must not remove newer unpin before barrier B"
                );
            }
        }

        let _serial_b = open_b.commit_and_wait(host);
        commit_residency();
        {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            let res = state.residency.as_ref().expect("res");
            assert!(!res.members.contains_key(&key));
            assert!(!res.leaving_latest.contains_key(&key));
        }

        vm::release(base).expect("release");
        settle();
        commit_residency();
    }

    /// `trim_cold_slabs` evicts unpinned non-resident slabs older than
    /// `idle_frames()` while protecting pinned slabs and recently touched slabs.
    #[test]
    fn arena_trim_cold_slabs_protects_pinned_and_recent_slabs() {
        let Some(host) = test_host() else { return };
        let _guard = ArenaGuard::new();

        const G: usize = vm::GRANULARITY;
        // Commit three non-adjacent pages so each gets its own distinct slab.
        let base = vm::reserve(None, 7 * G, vm::PAGE_READWRITE, &vm::ReserveOpts::default())
            .expect("reserve");
        vm::commit(base + G, G, vm::PAGE_READWRITE).expect("commit cold");
        vm::commit(base + 3 * G, G, vm::PAGE_READWRITE).expect("commit recent");
        vm::commit(base + 5 * G, G, vm::PAGE_READWRITE).expect("commit pinned");

        let v_cold = lookup_or_wrap(host, base + G + 0x10, 0x100).expect("cold");
        let v_recent = lookup_or_wrap(host, base + 3 * G + 0x10, 0x100).expect("recent");
        let v_pinned = lookup_or_wrap(host, base + 5 * G + 0x10, 0x100).expect("pinned");

        let s_cold = v_cold.buffer.contents().as_ptr() as usize;
        let s_recent = v_recent.buffer.contents().as_ptr() as usize;
        let s_pinned = v_pinned.buffer.contents().as_ptr() as usize;
        assert_ne!(s_cold, s_recent);
        assert_ne!(s_recent, s_pinned);

        assert!(make_resident(host, s_pinned, &v_pinned.buffer));

        let idle = idle_frames();
        assert!(idle > 0);
        // Stamp deterministic ages: cold & pinned at frame 100, recent at frame 100 + idle.
        {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            state
                .slabs
                .get(&s_cold)
                .expect("cold")
                .last_used_frame
                .store(100, Relaxed);
            state
                .slabs
                .get(&s_pinned)
                .expect("pinned")
                .last_used_frame
                .store(100, Relaxed);
            state
                .slabs
                .get(&s_recent)
                .expect("recent")
                .last_used_frame
                .store(100 + idle, Relaxed);
        }

        // At exact boundary `100 + idle`: `100 + idle < 100 + idle` is false -> all kept.
        trim_cold_slabs(100 + idle);
        assert!(
            still_kept(s_cold, &v_cold.buffer),
            "cold slab kept at exact idle boundary"
        );
        assert!(still_kept(s_recent, &v_recent.buffer), "recent slab kept");
        assert!(still_kept(s_pinned, &v_pinned.buffer), "pinned slab kept");

        // One frame past boundary: cold unpinned slab is evicted; recent & pinned survive.
        trim_cold_slabs(100 + idle + 1);
        assert!(
            !still_kept(s_cold, &v_cold.buffer),
            "cold unpinned slab must be evicted"
        );
        assert!(
            still_kept(s_recent, &v_recent.buffer),
            "recent unpinned slab must be protected"
        );
        assert!(
            still_kept(s_pinned, &v_pinned.buffer),
            "pinned slab must be protected regardless of age"
        );

        // Unpinning `s_pinned` refreshes its `last_used_frame` to `current_frame()`,
        // so it survives until `current_frame() + idle + 1`.
        unpin_resident(s_pinned, &v_pinned.buffer);
        let unpinned_at = {
            let state = ARENA.read().unwrap_or_else(|e| e.into_inner());
            state
                .slabs
                .get(&s_pinned)
                .expect("unpinned slab")
                .last_used_frame
                .load(Relaxed)
        };
        trim_cold_slabs(unpinned_at + idle);
        assert!(
            still_kept(s_pinned, &v_pinned.buffer),
            "just-unpinned slab protected for idle window"
        );
        trim_cold_slabs(unpinned_at + idle + 1);
        assert!(
            !still_kept(s_pinned, &v_pinned.buffer),
            "unpinned slab evicted once cold"
        );

        vm::release(base).expect("release");
        settle();
        commit_residency();
    }
}
