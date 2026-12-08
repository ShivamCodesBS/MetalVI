//! Direct bind, the host's side (`DESIGN-BINDING.md`; the layout is
//! `victory_shader::emit::direct`): the words of a view record that programs
//! read (dwords 3 to 7), the page table and the texture table.
//!
//! `XH_GPU_DIRECT_BIND` (off by default):
//! - `compute`: compute programs are translated for direct bind (the shader cache keys
//!   them apart) and bound with the root block at buffer 0 in place of the mirror; a
//!   hand-written kernel written for the mirror keeps the old binding. In this step the
//!   bind still syncs the mirror as before (so everything a program reads is resident
//!   exactly as it was, and the tables are filled as in `check`): what changes is what
//!   the GPU reads. `compute,check`: with the check below.
//! - `check`: THE SHADOW STEP of stage 1b. Nothing a program reads changes.
//!   Every view record gets its dwords 3 to 7 when the title makes the view;
//!   the page table is filled by the arena (every 64 KiB page a slab reaches into, and
//!   one slab a page: `arena::lookup_or_wrap`), the texture table from what the heap
//!   mirror writes (a texture or typed entry under its record's id); and at
//!   every bind of a compute program each view slot its tables name is
//!   resolved on the CPU the way a direct-bind program would resolve it and
//!   compared with the mirror's 24-byte entry. What does not agree is
//!   counted by kind and the first ones are said.
//!
//! What the shadow step found (runs `s1b_c1` to `s1b_d6`,
//! `analysis/host/agents/bind2/S1b/PREDICTIONS.md`): pages cannot be published from the
//! mirror's entries (an entry may be of another record than the slot holds now), so the
//! arena publishes them; texture-view ids must be given back (a placed texture's view is
//! a new key for every texture the title streams), so each heap slot's id is counted.
//!
//! Memory: the page table is 16.5 MiB of shared memory, of which only the pages written
//! are touched; the texture table 2 MiB; 4 bytes a slot of the title's view heaps and
//! 8 bytes an id for the counts (about 6 MiB). A direct bind names the title's heap (its
//! own buffer, `heap_buffer`) and the two tables resident on its encoder.

use std::collections::HashMap;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst,
};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use objc2_metal::{MTLBuffer as _, MTLDevice as _, MTLResourceOptions};
use victory_shader::emit::direct as d;

use super::{Buffer, Host, Shared};
use crate::descriptor::View;

/// What `XH_GPU_DIRECT_BIND` asks for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    /// Records and tables are made and checked; programs read the mirror.
    Check,
    /// Compute programs read the records and the tables; `true`: checked as well.
    Compute(bool),
    /// Stage 2: the programs of every stage do (vertex, mesh, pixel, compute).
    All(bool),
    /// Stage 3: as `All`, and the bind looks nothing up in the mirror of the title's
    /// heap: buffers are resident from their records ([`slots_written`], [`ensure_pending`]),
    /// textures and typed buffers are published by their id (the mirror of the ids'
    /// own heap, `heaps::of_ids`), and the bind walks texture slots only.
    Stage3,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XH_GPU_DIRECT_BIND").as_deref().map(str::trim) {
        Ok("check") => {
            tracing::warn!("XH_GPU_DIRECT_BIND=check: view records carry the direct-bind words, the page table and the texture table are filled from the heap mirror, and every compute bind checks them against the mirror; no program reads them");
            Mode::Check
        }
        Ok(v @ ("compute" | "compute,check")) => {
            tracing::warn!(check = v.ends_with("check"), "XH_GPU_DIRECT_BIND=compute: compute programs read the title's view records, the page table and the texture table; the bind still syncs the mirror");
            Mode::Compute(v.ends_with("check"))
        }
        Ok(v @ ("all" | "all,check")) => {
            tracing::warn!(check = v.ends_with("check"), "XH_GPU_DIRECT_BIND=all: the programs of every stage read the title's view records, the page table and the texture table; the bind still syncs the mirror for textures");
            Mode::All(v.ends_with("check"))
        }
        Ok("stage3" | "direct") => {
            tracing::warn!("XH_GPU_DIRECT_BIND=stage3: the programs of every stage read the title's view records; buffers are held resident from their records, textures are published by view id, and a bind walks its texture slots only (the mirror of the title's heap is not synced for these programs)");
            Mode::Stage3
        }
        Ok("" | "0" | "off") | Err(_) => Mode::Off,
        Ok(other) => {
            tracing::warn!(value = other, "XH_GPU_DIRECT_BIND: not a mode this build has (check, compute, compute,check, all, all,check, stage3); off");
            Mode::Off
        }
    })
}

#[inline]
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Whether compute programs are direct-bound.
#[inline]
pub(crate) fn compute() -> bool {
    matches!(mode(), Mode::Compute(_) | Mode::All(_) | Mode::Stage3)
}

/// `XH_GPU_DIRECT_NOT=<hash>[,<hash>...]`: programs that stay on the old binding (the
/// mirror of the title's heap, the old translation) while the session is a direct-bind
/// one. A collector for splitting a fault between how a program reads and what it is
/// handed; unset: nothing.
pub(crate) fn kept_classic(program: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let list: Vec<String> = std::env::var("XH_GPU_DIRECT_NOT").map(|v| v.split(',').map(|h| h.trim().to_owned()).filter(|h| !h.is_empty()).collect()).unwrap_or_default();
        if !list.is_empty() {
            tracing::warn!(programs = ?list, "XH_GPU_DIRECT_NOT: these programs keep the old binding inside the direct-bind session");
        }
        list
    });
    let kept = !list.is_empty() && list.iter().any(|h| h == program);
    if kept {
        tracing::warn!(program, "XH_GPU_DIRECT_NOT: made for the old binding");
    }
    kept
}

/// Whether the programs of draws (vertex, mesh, pixel) are direct-bound.
#[inline]
pub(crate) fn draws() -> bool {
    matches!(mode(), Mode::All(_) | Mode::Stage3)
}

/// Stage 3: whether the bind of a direct-bind program leaves the mirror of the title's
/// heap alone (see [`Mode::Stage3`]).
#[inline]
pub(crate) fn stage3() -> bool {
    mode() == Mode::Stage3
}

/// Whether compute binds are checked against the mirror.
#[inline]
pub(crate) fn checking() -> bool {
    matches!(mode(), Mode::Check | Mode::Compute(true) | Mode::All(true))
}

/// For a direct bind: the page table, the texture table, the address of the zeros.
pub(crate) fn bind_tables() -> Option<(&'static Buffer, &'static Buffer, u64)> {
    tables().map(|t| (&t.pages, &t.textures, t.null[0]))
}

/// The first page of the page table's high segment. `XH_GPU_DIRECT_PAGE0=<hex address>`;
/// by default `0x6f_0000_0000` (the title's high region began at `0x70_0000_0000` in
/// every run looked at: `analysis/host/agents/bind2/G3/REPORT.md` section 1).
pub(crate) fn page0() -> u64 {
    static PAGE0: OnceLock<u64> = OnceLock::new();
    *PAGE0.get_or_init(|| {
        let address = std::env::var("XH_GPU_DIRECT_PAGE0")
            .ok()
            .and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
            .unwrap_or(0x6f_0000_0000);
        address >> 16
    })
}

struct Tables {
    pages: Buffer,
    textures: Buffer,
    /// What the mirror's null entry holds: the address of the zeros, the null texture's id.
    null: [u64; 2],
}

// SAFETY: shared Metal buffers, written with single stores.
unsafe impl Send for Tables {}
unsafe impl Sync for Tables {}

static TABLES: OnceLock<Option<Tables>> = OnceLock::new();

/// Makes the two tables (once; nothing with the switch off).
pub(crate) fn init(host: &Host) {
    if !on() {
        return;
    }
    TABLES.get_or_init(|| {
        let shared = super::shared_buffer_options();
        let pages = host
            .device
            .newBufferWithLength_options(d::PAGE_TABLE_BYTES as usize, shared)?;
        let textures = host.device.newBufferWithLength_options(
            (d::TEXTURE_IDS * d::TEXTURE_ENTRY_BYTES) as usize,
            shared,
        )?;
        let nulls = super::heaps::nulls(host)?;
        let null = nulls.view();
        // (Every entry until a view's texture is published under its id: the null texture,
        // as the mirror's null entry has it. The eight null ids stay so.)
        for id in 0..d::TEXTURE_IDS as usize {
            // SAFETY: inside the table.
            unsafe {
                textures
                    .contents()
                    .as_ptr()
                    .cast::<u64>()
                    .add(id * 2)
                    .write_unaligned(null[1])
            };
        }
        tracing::info!(
            page_table_mb = d::PAGE_TABLE_BYTES >> 20,
            texture_table_mb = (d::TEXTURE_IDS * d::TEXTURE_ENTRY_BYTES) >> 20,
            page0 = format_args!("{:#x}", page0() << 16),
            "direct bind: the page table and the texture table are made"
        );
        Some(Tables {
            pages: Shared(pages),
            textures: Shared(textures),
            null: [null[0], null[1]],
        })
    });
}

fn tables() -> Option<&'static Tables> {
    TABLES.get().and_then(Option::as_ref)
}

// ---- counters ------------------------------------------------------------------------

macro_rules! counters {
    ($($name:ident),* $(,)?) => {
        $(static $name: AtomicU64 = AtomicU64::new(0);)*
        const COUNTERS: &[(&str, &AtomicU64)] = &[$((stringify!($name), &$name)),*];
    };
}

counters! {
    RECORDS_BUFFER, RECORDS_TYPED, RECORDS_TEXTURE, RECORDS_NULL_BUFFER, RECORDS_NULL_TEXTURE, RECORDS_OUTSIDE,
    TEXTURE_IDS_MADE, TYPED_IDS_MADE, TEXTURE_IDS_RECYCLED, TYPED_IDS_RECYCLED, TEXTURE_IDS_FULL, TYPED_IDS_FULL,
    SLOTS_WRITTEN, SLOTS_OUTSIDE_HEAPS,
    SLABS_PUBLISHED, SLABS_UNPUBLISHED, PAGES_PUBLISHED, PAGES_REPUBLISHED_SAME, PAGES_MOVED, PAGES_CLEARED, PAGES_GIVEN_BACK, PAGE_CONFLICTS, TEXTURES_PUBLISHED, TYPED_PUBLISHED,
    WRAPPED_AGAIN_MB, ALLOCATED_PEAK_MB, HEAP_BUFFERS_MADE,
    BUFFER_SLOTS_BY_PAGE, PAGES_NAMED, BUFFER_NOT_WRAPPED, NOTHING_SLOTS,
    DIRECT_BINDS, CHECK_BINDS, CHECK_SLOTS, CHECK_OK, REPAIRED,
    PIN_NOTES, ENSURED, ENSURE_FAILED, ENSURE_GIVEN_UP, PAGES_LOST_PINNED, PAGES_HELD_BY_GRACE, IDS_EAGER, IDS_LEFT_TO_BINDS, PICKING_BEGAN, UPLOADS_FAILED_AT_KEPT_LOOK, UPLOADS_FAILED_AT_BINDS, SLOTS_FREED_IDS, SLOTS_FREED_PAGES, IDS_UNKEPT, IDS_NULLED, SHADOW_RECORDS, TEXTURE_SLOTS, TEXTURE_SLOTS_ATTENTION, TEXTURE_SLOTS_UNSETTLED, TEXTURE_SLOTS_ENCODER, ROOT_SLABS_HELD, KERNEL_BINDS,
    WRONG_NO_RECORD, WRONG_KIND, WRONG_BUFFER_ADDRESS, WRONG_BUFFER_UNPUBLISHED, WRONG_BUFFER_LENGTH, WRONG_BUFFER_MIRROR_NULL,
    WRONG_TEXTURE_ID, WRONG_TEXTURE_LEVEL, WRONG_TEXTURE_MIRROR_NULL, WRONG_TYPED_ID, WRONG_TYPED_FIRST, WRONG_NULL_RECORD,
    TABLE_STRIDES_WRITTEN,
    TABLE_STRIDES_LEFT_OVER,
    IDS_FLIPPED, IDS_FLIPPED_AFTER_UNKEEP, IDS_FLIPPED_DISTINCT, IDS_FLIP_FRAMES, IDS_REFILLED_LATE,
    PAGES_UNSERVED_AT_BIND, PAGES_SERVED_AT_BIND, PAGES_NOT_SERVED,
    PAGE_CLEARS_UNDER_WORK, PAGE_CLEARS_UNDER_DRAW, PAGE_CLEARS_DEFERRED, PAGE_CLEARS_DRAINED, PAGE_CLEARS_SUPERSEDED,
}

fn count(c: &AtomicU64) {
    c.fetch_add(1, Relaxed);
}

/// The line, with the periodic counters (totals of the run so far).
pub(crate) fn line() {
    if !on() {
        return;
    }
    let mut out = format!("frame={}", super::stats::C.frames.load(Relaxed));
    for (name, c) in COUNTERS {
        out += &format!(" {}={}", name.to_lowercase(), c.load(Relaxed));
    }
    out += &format!(" arena_grown={}", super::arena::GROWN.load(Relaxed));
    if stage3() {
        // (The second is in MiB already.)
        let (slabs, bytes) = super::arena::residency_members();
        out += &format!(" arena_resident_slabs={slabs} arena_resident_mb={bytes}");
    }
    out += &format!(
        " texture_ids_in_use={} typed_ids_in_use={}",
        TEXTURE_IDS_MADE
            .load(Relaxed)
            .saturating_sub(TEXTURE_IDS_RECYCLED.load(Relaxed)),
        TYPED_IDS_MADE
            .load(Relaxed)
            .saturating_sub(TYPED_IDS_RECYCLED.load(Relaxed))
    );
    tracing::info!("Metal direct bind (totals of the run so far) {out}");
}

// ---- ids -------------------------------------------------------------------------------

/// Frames an id that no slot's record names any more is kept before another view may
/// get it: a program that has read the record a moment before the slot was written again
/// still finds the id's own entry.
const ID_GRACE: u32 = 8;

/// Top bit packed into [`HeapSlots::ids`] when that slot counted `+1` toward
/// [`IdState::eager_slots`] (persistent GPU-heap slots).
const SLOT_EAGER: u32 = 1 << 31;
const _: () = assert!(d::TEXTURE_IDS <= SLOT_EAGER);

/// The ids of one kind (texture views, typed buffer views): by what names the view, and back.
struct Ids<K> {
    map: HashMap<K, u32>,
    key_of: HashMap<u32, K>,
    free: Vec<u32>,
    next: u32,
}

/// Texture-view ids by the record's two host words (which name the view), and typed
/// buffer views' ids by address, length, format and access.
static TEXTURE_IDS: RwLock<Option<Ids<u64>>> = RwLock::new(None);
static TYPED_IDS: RwLock<Option<Ids<(u64, u32, u32, bool)>>> = RwLock::new(None);

/// Of every id: how many slots of the title's view heaps hold a record that names it,
/// and the frame a record was last made with it. Ids that came down to no slot wait in
/// `unnamed` (with the frame) for [`sweep`].
struct IdState {
    slots: Box<[AtomicU32]>,
    named: Box<[AtomicU32]>,
    unnamed: Mutex<Vec<(u32, u32)>>,
    /// Stage 3: ids that came down to no slot because the title FREED the last slot that
    /// named them ([`sweep_freed`]), with the frame: given back after [`FREED_GRACE`].
    freed: Mutex<Vec<(u32, u32)>>,
    /// Stage 3: how many live slots of the PERSISTENT part of the title's view heap
    /// currently name the id (see [`eager`]); and whether the id's own record was
    /// written since its mirror was last told of it.
    eager_slots: Box<[AtomicU32]>,
    dirty: Box<[AtomicBool]>,
}

fn id_state() -> &'static IdState {
    static STATE: OnceLock<IdState> = OnceLock::new();
    STATE.get_or_init(|| IdState {
        slots: (0..d::TEXTURE_IDS).map(|_| AtomicU32::new(0)).collect(),
        named: (0..d::TEXTURE_IDS).map(|_| AtomicU32::new(0)).collect(),
        unnamed: Mutex::new(Vec::new()),
        freed: Mutex::new(Vec::new()),
        eager_slots: (0..d::TEXTURE_IDS).map(|_| AtomicU32::new(0)).collect(),
        dirty: (0..d::TEXTURE_IDS)
            .map(|_| AtomicBool::new(false))
            .collect(),
    })
}

fn frame_now() -> u32 {
    super::stats::C.frames.load(Relaxed) as u32
}

fn id_for<K: std::hash::Hash + Eq + Copy>(
    ids: &RwLock<Option<Ids<K>>>,
    key: K,
    first: u32,
    end: u32,
    made: &AtomicU64,
    full: &AtomicU64,
) -> u32 {
    let state = id_state();
    if let Some(&id) = ids
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.map.get(&key))
    {
        // (Under the lock [`sweep`] takes alone: an id asked for now is not given away.)
        state.named[id as usize].store(frame_now(), Relaxed);
        return id;
    }
    let mut ids = ids.write().unwrap_or_else(|e| e.into_inner());
    let ids = ids.get_or_insert_with(|| Ids {
        map: HashMap::new(),
        key_of: HashMap::new(),
        free: Vec::new(),
        next: first,
    });
    if let Some(&id) = ids.map.get(&key) {
        state.named[id as usize].store(frame_now(), Relaxed);
        return id;
    }
    let id = match ids.free.pop() {
        Some(id) => id,
        None if ids.next < end => {
            ids.next += 1;
            ids.next - 1
        }
        None => {
            // (Said by the counter: the view reads the null texture.)
            count(full);
            return 0;
        }
    };
    ids.map.insert(key, id);
    ids.key_of.insert(id, key);
    state.named[id as usize].store(frame_now(), Relaxed);
    // (A new view under this id: its entry being filled is not the old view coming back.)
    flips::forget(id);
    count(made);
    id
}

/// The id a record names: a texture view's, a typed buffer view's; 0 if it names none.
fn id_of(r: &[u32; 8]) -> u32 {
    if r[0] != d::TAG || r[3] & d::FLAG_NULL != 0 {
        return 0;
    }
    let id = match r[3] & d::KIND_MASK {
        d::KIND_TEXTURE => r[4],
        d::KIND_BUFFER if r[3] >> d::FORMAT_SHIFT & 255 != 0 => r[5] >> 16,
        _ => 0,
    };
    if (8..d::TEXTURE_IDS).contains(&id) {
        id
    } else {
        0
    }
}

/// A view heap of the title's: for each slot the id its record named when the host last
/// wrote the slot (the title itself writes only the first dword of a slot it frees:
/// `analysis/host/agents/bind2/G1/REPORT.md` 1.2, so a freed slot keeps its id counted
/// until the slot is written again).
struct HeapSlots {
    start: u64,
    end: u64,
    ids: Box<[AtomicU32]>,
    /// Stage 3: for each slot the page-table entry (plus one) its record's buffer view
    /// begins in, which the slot counts in [`Pins`]; 0: none.
    pages: &'static [AtomicU32],
    /// Stage 3: where the stride words of the heap's slots are for programs (the
    /// contents of the mirror's side buffer, `heaps::Mirror::strides`); 0 until the
    /// mirror is made ([`heap_strides`]).
    strides: AtomicUsize,
    /// Stage 3: the heap's first slot that is NOT of its persistent part, plus one; 0:
    /// not asked yet ([`eager_end`]). And how often it was asked without an answer.
    eager_end: AtomicU64,
    eager_tries: AtomicU32,
    /// Stage 3: where [`sweep_freed`] goes on in the next frame.
    swept: AtomicU32,
}

/// The first slot of `heap` that is not of the persistent part of the title's view heap
/// (`heaplayout`: the pool of single slots and the tables that live as long as their
/// object; after them the chunks the title copies each draw's tables into). All of
/// another heap (one no program reads: the title sets one view heap) is "not
/// persistent": 0. `u32::MAX` while the title's words cannot be read or do not fit this
/// heap: every slot counts as persistent then, as before this was asked.
fn eager_end(heap: &HeapSlots) -> u32 {
    let known = heap.eager_end.load(Relaxed);
    if known != 0 {
        return (known - 1) as u32;
    }
    let count = ((heap.end - heap.start) / u64::from(d::RECORD_BYTES)) as u32;
    let end = match super::heaplayout::first_transient(heap.start, count) {
        Ok(first) => first,
        Err(super::heaplayout::Refused([Some(reservation), ..]))
            if reservation != 0 && reservation != heap.start =>
        {
            0
        }
        // (Each try reads the title's words through the kernel: not for ever.)
        Err(_) if heap.eager_tries.fetch_add(1, Relaxed) < 600 => return u32::MAX,
        Err(_) => u32::MAX,
    };
    if heap.eager_end.swap(u64::from(end) + 1, Relaxed) == 0 {
        if (end as usize) < heap.ids.len() {
            let state = id_state();
            for slot in &heap.ids[end as usize..] {
                let prev = slot.fetch_and(!SLOT_EAGER, Relaxed);
                let id = prev & !SLOT_EAGER;
                if prev & SLOT_EAGER != 0 && id != 0 {
                    state.eager_slots[id as usize].fetch_sub(1, Relaxed);
                }
            }
        }
        tracing::info!(
            start = format_args!("{:#x}", heap.start),
            count,
            persistent_slots = format_args!(
                "{}",
                if end == u32::MAX {
                    "all (the title's words do not describe this heap)".to_owned()
                } else {
                    end.to_string()
                }
            ),
            "direct bind: the views named by a heap's persistent slots are made when written; the others when a bind reads them"
        );
    }
    end
}

/// `n` counters of 0 in memory that is never given back and not touched until used.
fn zeroed_atomics(n: usize) -> &'static [AtomicU32] {
    let layout = std::alloc::Layout::array::<AtomicU32>(n.max(1)).expect("a size that fits");
    // SAFETY: zeroed memory of that size is `n` counters of 0; it is never freed.
    unsafe {
        let p = std::alloc::alloc_zeroed(layout).cast::<AtomicU32>();
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        std::slice::from_raw_parts(p, n)
    }
}

// ---- stage 3: buffers resident from their records -------------------------------------
//
// A direct-bind program finds a buffer view's memory through the page table, with no
// bind naming it. So the arena slab over that memory must be there, published and in
// the arena's residency set for as long as a record names the memory. Each slot of the
// title's view heaps counts the 64 KiB page its record's view begins in (`Pins::pins`,
// as the ids are counted); the arena keeps a slab resident while a page of it is
// counted ([`pinned_in`]); and a view whose page is not known to be covered is noted
// for the replay thread, which makes the slab before the command buffer is committed
// ([`ensure_pending`]).

/// Per page-table entry: how many slots' records begin a buffer view there; how far
/// from the page's start the slab is known to reach for them (`have`: the largest
/// offset plus length made sure of; `low`: 64 KiB less the smallest offset); and the
/// frame (plus one) in which a record that begins a view there was last written
/// (`named`).
///
/// The count alone is not the page's life. The title makes each draw's constant view
/// and its placed views in ONE record per context, copies that record into the draw's
/// table with its own 32-byte move, which the host does not see, and writes the same
/// record again for the next draw (`analysis/host/agents/bind2/G1/REPORT.md` 2.4, C6:
/// about 5.5 thousand constant views and 9.5 thousand placed views a frame). So the
/// count of the earlier draw's page is 0 again before its list is even submitted, while
/// the copy in the table still names the page. A page therefore stays held for
/// [`PAGE_GRACE`] frames after the last record that named it was written.
struct Pins {
    pins: &'static [AtomicU32],
    have: &'static [AtomicU32],
    low: &'static [AtomicU32],
    named: &'static [AtomicU32],
}

/// Frames a page stays held after the last record that begins a view in it was written
/// (a list is replayed in the frame it was recorded in or the next; as [`ID_GRACE`]).
const PAGE_GRACE: u32 = ID_GRACE;

impl Pins {
    /// Whether the arena must keep the slab over page-table entry `entry`: a slot's
    /// record counts it, or a record named it within the last [`PAGE_GRACE`] frames.
    #[inline]
    fn held(&self, entry: usize, frame: u32) -> bool {
        if self.pins[entry].load(SeqCst) != 0 {
            return true;
        }
        let named = self.named[entry].load(Relaxed);
        let held = named != 0 && frame < named.saturating_add(PAGE_GRACE);
        if held {
            count(&PAGES_HELD_BY_GRACE);
        }
        held
    }
}

fn pins() -> &'static Pins {
    static PINS: OnceLock<Pins> = OnceLock::new();
    PINS.get_or_init(|| {
        let n = (d::HIGH_PAGES + d::LOW_PAGES) as usize;
        Pins {
            pins: zeroed_atomics(n),
            have: zeroed_atomics(n),
            low: zeroed_atomics(n),
            named: zeroed_atomics(n),
        }
    })
}

/// Buffer view `(frame, at, len)` notes written within the last [`PAGE_GRACE`] frames
/// before the first picker runs ([`ever_picked`]); combined with live `heap.pages` slots
/// once when Stage 3 enters the world so overwritten front-end buffers are never wrapped.
static DEFERRED_RECENT: Mutex<Vec<(u32, u64, u32)>> = Mutex::new(Vec::new());
static PICKING_STARTED: AtomicBool = AtomicBool::new(false);

/// Stage 3: whether at least one program that picks from the heap has run in this session.
/// Before that (front end / intro video), Stage 3 binds via Stage 2's `by_page` path so
/// unused startup buffers are not eagerly wrapped and Bink2 video frames do not run
/// `of_ids.sync_buffers`.
#[inline]
pub(crate) fn ever_picked() -> bool {
    PICKING_STARTED.load(Relaxed)
}

fn collect_initial_notes(
    heaps: &[Arc<HeapSlots>],
    recent: Vec<(u32, u64, u32)>,
    frame: u32,
) -> Vec<(u64, u32)> {
    let p = pins();
    let mut notes = Vec::new();
    for (written_frame, at, len) in recent {
        if written_frame.saturating_add(PAGE_GRACE) <= frame {
            continue;
        }
        let page = d::page_entry(at, page0());
        if page == d::NO_PAGE {
            continue;
        }
        let idx = page as usize;
        let offset = (at & 0xffff) as u32;
        if p.have[idx].load(Relaxed) < offset.saturating_add(len)
            || p.low[idx].load(Relaxed) < 0x1_0000 - offset
        {
            notes.push((at, len));
        }
    }
    for heap in heaps {
        for slot in 0..heap.pages.len() {
            if heap.pages[slot].load(Relaxed) == 0 {
                continue;
            }
            let handle = heap.start + (slot as u64) * u64::from(d::RECORD_BYTES);
            if let Some((page, at, len)) = pin_of(&record(handle)) {
                let offset = (at & 0xffff) as u32;
                if p.have[page].load(Relaxed) < offset.saturating_add(len)
                    || p.low[page].load(Relaxed) < 0x1_0000 - offset
                {
                    notes.push((at, len));
                }
            }
        }
    }
    notes
}

/// Views to make sure of (address, length), noted by the title's threads and by the
/// arena when a counted page lost its slab; and those that could not be made, with the
/// frame they were first asked in (tried again once a frame for a while).
static ENSURE: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());
static ENSURE_PENDING: AtomicBool = AtomicBool::new(false);
/// By view (address, length): the frame it first failed in and the frame it is next
/// tried in (after 1, 2, 4 ... 64 frames: a record of memory that is not committed is
/// copied into the heap again in every frame, and each try is a question to the memory
/// service; run `s3_a2`: 180,889 failed tries of some hundreds of views).
static RETRY: Mutex<Option<HashMap<(u64, u32), (u32, u32)>>> = Mutex::new(None);
/// Frames a view that could not be made is tried again.
const RETRY_FRAMES: u32 = 600;

/// The page a record's buffer view begins in, the view's address and its length: what
/// the record's slot counts. None for a texture, a null view, an empty one, or memory
/// outside the page table.
fn pin_of(r: &[u32; 8]) -> Option<(usize, u64, u32)> {
    if r[0] != d::TAG
        || r[3] & d::FLAG_NULL != 0
        || r[3] & d::KIND_MASK != d::KIND_BUFFER
        || r[6] == 0
    {
        return None;
    }
    let page = u64::from(r[7]);
    if page == d::NO_PAGE || page >= d::HIGH_PAGES + d::LOW_PAGES {
        return None;
    }
    Some((
        page as usize,
        u64::from(r[4]) | u64::from(r[5] & 0xffff) << 32,
        r[6],
    ))
}

/// The stride word a program reads for a slot from the side buffer, from the record.
fn stride_of(r: &[u32; 8]) -> u32 {
    if r[0] != d::TAG || r[3] & d::FLAG_NULL != 0 || r[3] & d::KIND_MASK != d::KIND_BUFFER {
        return 0;
    }
    let mut word = r[3] >> d::STRIDE_SHIFT;
    if r[3] & d::FLAG_INTEGER != 0 {
        word |= victory_shader::emit::VIEW_INTEGER;
    }
    if r[3] & d::FLAG_SIGNED != 0 {
        word |= victory_shader::emit::VIEW_SIGNED;
    }
    word
}

/// Whether a slot's record counts a page in `[start, end)` of title memory, or one
/// named it a few frames ago ([`Pins::held`]): the arena keeps such a slab in its
/// residency set (stage 3).
fn partial_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !cfg!(test) && std::env::var("XH_GPU_DIRECT_PARTIAL").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!("[xhost] XH_GPU_DIRECT_PARTIAL=1: a buffer view only the beginning of which is committed has that beginning made resident");
        }
        on
    })
}

pub(crate) fn pinned_in(start: usize, end: usize) -> bool {
    if !stage3() || !ever_picked() {
        return false;
    }
    let p = pins();
    let frame = frame_now();
    let mut page = start as u64 & !(PAGE64 - 1);
    while page < end as u64 {
        let entry = d::page_entry(page, page0());
        if entry != d::NO_PAGE && p.held(entry as usize, frame) {
            return true;
        }
        page += PAGE64;
    }
    false
}

/// Stage 3, before a command buffer is committed (the replay thread): every view noted
/// since the last call has its slab made, published and put in the arena's residency
/// set, which is committed right after.
pub(crate) fn ensure_pending(host: &Host) {
    if !stage3() || !ever_picked() {
        return;
    }
    init(host);
    let Some(t) = tables() else { return };
    let frame = frame_now();
    let work = if ENSURE_PENDING.swap(false, SeqCst) {
        std::mem::take(&mut *ENSURE.lock().unwrap_or_else(|e| e.into_inner()))
    } else {
        Vec::new()
    };
    static RETRIED: AtomicU32 = AtomicU32::new(0);
    // (What is noted anew and failed before waits for its turn; what is due is taken out
    // and put back below if it fails again.)
    let (work, again) = {
        let mut retry = RETRY.lock().unwrap_or_else(|e| e.into_inner());
        let retry = retry.get_or_insert_with(HashMap::new);
        let work: Vec<(u64, u32)> = if retry.is_empty() {
            work
        } else {
            work.into_iter()
                .filter(|key| !retry.contains_key(key))
                .collect()
        };
        let mut again = Vec::new();
        if !retry.is_empty() && RETRIED.swap(frame, Relaxed) != frame {
            retry.retain(|&(at, len), &mut (since, next)| {
                let due = next <= frame;
                if due {
                    again.push((at, len, since));
                }
                !due
            });
        }
        (work, again)
    };
    if work.is_empty() && again.is_empty() {
        return;
    }
    let p = pins();
    let mut failed = Vec::new();
    for (at, len, since) in work
        .into_iter()
        .map(|(at, len)| (at, len, frame))
        .chain(again)
    {
        let page = d::page_entry(at, page0());
        if page == d::NO_PAGE {
            continue;
        }
        // (Tried again: only while a record still names the page, or did lately.)
        if since != frame && !p.held(page as usize, frame) {
            continue;
        }
        let whole = super::arena::lookup_or_wrap(host, at as usize, len.max(1) as usize);
        let mut made = whole.as_ref().is_some_and(|view| {
            !view.copy && (view.arena_resident || super::arena::keep_resident(host, at as usize))
        });
        // (`XH_GPU_DIRECT_PARTIAL=1`, off by default: a view only the beginning of which is
        // committed, as a streamed buffer's is while its pages come in, has that beginning
        // made a slab: the console's GPU reads what is mapped of it, and so did the old
        // binding, which wrapped the view's pages whether committed or not. Without it the
        // whole view read nothing until all of it was there: the water's meshes, 2026-12-05.)
        let mut len = len;
        if !made && whole.is_none() && partial_on() {
            let from = at as usize;
            if let Some((_, run_hi)) =
                xenora_host::services::memory::vm::committed_run(from, from + 1)
            {
                let part = (run_hi - from).min(len.max(1) as usize);
                if part < len.max(1) as usize
                    && super::arena::lookup_or_wrap(host, from, part).is_some_and(|view| {
                        !view.copy
                            && (view.arena_resident || super::arena::keep_resident(host, from))
                    })
                {
                    made = true;
                    len = part as u32;
                    static PARTLY: AtomicU32 = AtomicU32::new(0);
                    let n = PARTLY.fetch_add(1, Relaxed);
                    if n < 16 || (n + 1).is_power_of_two() {
                        tracing::warn!(
                            n = n + 1,
                            at = format_args!("{at:#x}"),
                            part,
                            frame,
                            "direct bind: the committed beginning of a buffer view made resident (XH_GPU_DIRECT_PARTIAL)"
                        );
                    }
                }
            }
        }
        if !made || page_slot(t, page).load(Relaxed) == 0 {
            // (Why, the first times: what the memory service holds there.)
            static SAID: AtomicU32 = AtomicU32::new(0);
            let n = SAID.fetch_add(1, Relaxed);
            if n < 48 || (n + 1).is_power_of_two() {
                let (from, end) = (at as usize, at as usize + len.max(1) as usize);
                let wrap = match &whole {
                    None => "none",
                    Some(v) if v.copy => "a copy",
                    Some(v) if !v.arena_resident => "not resident",
                    Some(_) => "made",
                };
                let whole_run = xenora_host::services::memory::vm::committed_run(from, end);
                let first_run = xenora_host::services::memory::vm::committed_run(from, from + 1);
                tracing::warn!(n = n + 1, at = format_args!("{at:#x}"), len, since, frame, wrap, made, page, entry = format_args!("{:#x}", page_slot(t, page).load(Relaxed)), whole_run = ?whole_run.map(|(l, h)| format!("{l:#x}..{h:#x}")), first_run = ?first_run.map(|(l, h)| format!("{l:#x}..{h:#x}")), gpu_window = xenora_host::services::memory::filed::in_gpu_window(from, end - from), memory = %xenora_host::services::memory::vm::describe_range(from & !0xffff, end.next_multiple_of(1 << 16)), "direct bind: why a buffer view was not made resident");
            }
        }
        if made && page_slot(t, page).load(Relaxed) != 0 {
            let offset = (at & 0xffff) as u32;
            p.have[page as usize].fetch_max(offset.saturating_add(len), Relaxed);
            p.low[page as usize].fetch_max(0x1_0000 - offset, Relaxed);
            count(&ENSURED);
        } else if since.saturating_add(RETRY_FRAMES) > frame {
            let n = ENSURE_FAILED.fetch_add(1, Relaxed);
            if n < 16 || (n + 1).is_power_of_two() {
                tracing::warn!(
                    n = n + 1,
                    at = format_args!("{at:#x}"),
                    len,
                    since,
                    frame,
                    "direct bind: a buffer view a record names has no arena slab now (memory not committed, or not the memory service's): tried again for a while; a program reads nothing there meanwhile"
                );
            }
            failed.push((at, len, since));
        } else {
            count(&ENSURE_GIVEN_UP);
        }
    }
    if !failed.is_empty() {
        let mut retry = RETRY.lock().unwrap_or_else(|e| e.into_inner());
        let retry = retry.get_or_insert_with(HashMap::new);
        for (at, len, since) in failed {
            if retry.len() >= 1 << 16 {
                count(&ENSURE_GIVEN_UP);
                continue;
            }
            retry.insert((at, len), (since, frame + (frame - since).clamp(1, 64)));
        }
    }
}

/// Stage 3: the mirror of the title's view heap at `start` was made, with the side
/// buffer of stride words `strides`: from now on [`slots_written`] writes each slot's
/// word there, and the words of the records there are now are written here.
pub(crate) fn heap_strides(start: u64, strides: &Buffer) {
    if !stage3() {
        return;
    }
    // (Kept for the run: the title's threads write through the pointer.)
    static KEPT: Mutex<Vec<Buffer>> = Mutex::new(Vec::new());
    KEPT.lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(strides.clone());
    let heap = {
        let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps.iter().find(|h| h.start == start).cloned()
    };
    let Some(heap) = heap else { return };
    let words = strides.contents().as_ptr().cast::<u32>();
    heap.strides.store(words as usize, Relaxed);
    let slots = (((heap.end - heap.start) / u64::from(d::RECORD_BYTES)) as usize)
        .min(victory_shader::emit::SLOT_STRIDES_COUNT as usize);
    let mut written = 0u32;
    for i in 0..slots {
        let word = stride_of(&record(start + (i as u64) * u64::from(d::RECORD_BYTES)));
        if word != 0 {
            // SAFETY: inside the side buffer (`SLOT_STRIDES_COUNT` dwords).
            unsafe { words.add(i).write_unaligned(word) };
            written += 1;
        }
    }
    tracing::info!(
        start = format_args!("{start:#x}"),
        slots,
        written,
        "direct bind: the stride words of the title's view heap are written from its records"
    );
}

static HEAPS: RwLock<Vec<Arc<HeapSlots>>> = RwLock::new(Vec::new());

/// The title made a heap of `count` view slots at `start`.
pub(crate) fn heap_made(start: u64, count: u32) {
    if !on() {
        return;
    }
    let heap = Arc::new(HeapSlots {
        start,
        end: start + u64::from(count) * u64::from(d::RECORD_BYTES),
        ids: (0..count).map(|_| AtomicU32::new(0)).collect(),
        pages: if stage3() {
            zeroed_atomics(count as usize)
        } else {
            &[]
        },
        strides: AtomicUsize::new(0),
        eager_end: AtomicU64::new(0),
        eager_tries: AtomicU32::new(0),
        swept: AtomicU32::new(0),
    });
    let mut heaps = HEAPS.write().unwrap_or_else(|e| e.into_inner());
    let state = id_state();
    let p = pins();
    let now = frame_now();
    heaps.retain(|h| {
        let keep = h.end <= heap.start || h.start >= heap.end;
        if !keep {
            for s in 0..h.ids.len() {
                let prev = h.ids[s].swap(0, Relaxed);
                let (id, was_eager) = (prev & !SLOT_EAGER, prev & SLOT_EAGER != 0);
                if was_eager && id != 0 {
                    state.eager_slots[id as usize].fetch_sub(1, Relaxed);
                }
                if id != 0 && state.slots[id as usize].fetch_sub(1, Relaxed) == 1 {
                    state
                        .unnamed
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push((id, now));
                }
                if let Some(counted) = h.pages.get(s) {
                    let page = counted.swap(0, Relaxed);
                    if page != 0 {
                        p.pins[page as usize - 1].fetch_sub(1, SeqCst);
                    }
                }
            }
        }
        keep
    });
    tracing::info!(
        start = format_args!("{start:#x}"),
        count,
        mb = (count as usize * 4) >> 20,
        "direct bind: a view heap's slots are counted (which id each record names)"
    );
    heaps.push(heap);
}

/// The host wrote the records of `count` view slots from `handle` on (a view made, or
/// records copied): the ids they name now are counted, those they named before let go.
pub(crate) fn slots_written(handle: u64, count: u32) {
    if !on() {
        return;
    }
    let _front_hold = super::heaps::front_hold::timer(
        &super::heaps::front_hold::SLOTS_WRITTEN_NS,
        &super::heaps::front_hold::SLOTS_WRITTEN_MAX_NS,
    );
    if super::heaps::front_hold::on() {
        super::heaps::front_hold::SLOTS_WRITTEN_CALLS.fetch_add(1, Relaxed);
        super::heaps::front_hold::SLOTS_WRITTEN_SLOTS.fetch_add(u64::from(count), Relaxed);
    }
    let heap = {
        let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps
            .iter()
            .find(|h| (h.start..h.end).contains(&handle))
            .cloned()
    };
    let Some(heap) = heap else {
        SLOTS_OUTSIDE_HEAPS.fetch_add(u64::from(count), Relaxed);
        return;
    };
    SLOTS_WRITTEN.fetch_add(u64::from(count), Relaxed);
    let state = id_state();
    let first = ((handle - heap.start) / u64::from(d::RECORD_BYTES)) as usize;
    let s3 = stage3();
    let live = s3 && ever_picked();
    let now = frame_now();
    let named = now.saturating_add(1);
    let mut notes: Vec<(u64, u32)> = Vec::new();
    let mut deferred_views: Vec<(u64, u32)> = Vec::new();
    // (Stage 3: ids a persistent slot names from now on, whose mirror is told: below.)
    let eager_before = if s3 { eager_end(&heap) as usize } else { 0 };
    let mut eager_ids: Vec<u32> = Vec::new();
    for i in 0..count as usize {
        let Some(slot) = heap.ids.get(first + i) else {
            break;
        };
        let r = record(handle + (i as u64) * u64::from(d::RECORD_BYTES));
        if s3 {
            // (The page the record's buffer view begins in is counted for the slot, the
            // one it counted before let go; a view not known to be covered is noted.)
            let p = pins();
            let pin = pin_of(&r);
            let new = pin.map_or(0, |(page, ..)| page as u32 + 1);
            if let Some(counted) = heap.pages.get(first + i) {
                let old = counted.swap(new, Relaxed);
                if old != new {
                    if new != 0 {
                        p.pins[new as usize - 1].fetch_add(1, SeqCst);
                    }
                    if old != 0 {
                        p.pins[old as usize - 1].fetch_sub(1, SeqCst);
                    }
                }
            }
            if let Some((page, at, len)) = pin {
                // (The page is held from now for some frames whatever this slot holds
                // next: the title may have copied the record already. See [`Pins`].)
                if p.named[page].load(Relaxed) != named {
                    p.named[page].store(named, Relaxed);
                }
                let offset = (at & 0xffff) as u32;
                if p.have[page].load(Relaxed) < offset.saturating_add(len)
                    || p.low[page].load(Relaxed) < 0x1_0000 - offset
                {
                    if live {
                        notes.push((at, len));
                    } else {
                        deferred_views.push((at, len));
                    }
                }
            }
            let strides = heap.strides.load(Relaxed);
            if strides != 0 && first + i < victory_shader::emit::SLOT_STRIDES_COUNT as usize {
                // SAFETY: inside the mirror's side buffer of stride words, which is kept.
                unsafe {
                    (strides as *mut u32)
                        .add(first + i)
                        .write_unaligned(stride_of(&r))
                };
            }
        }
        let id = id_of(&r);
        let is_eager = s3 && id != 0 && first + i < eager_before;
        let packed = if is_eager { id | SLOT_EAGER } else { id };
        let prev = slot.swap(packed, Relaxed);
        let (old, old_eager) = (prev & !SLOT_EAGER, prev & SLOT_EAGER != 0);
        if is_eager {
            let was_eager = if old == id && old_eager {
                true
            } else {
                state.eager_slots[id as usize].fetch_add(1, Relaxed) != 0
            };
            if state.dirty[id as usize].swap(false, Relaxed) || !was_eager {
                eager_ids.push(id);
            }
        }
        if old_eager && !(old == id && is_eager) && old != 0 {
            state.eager_slots[old as usize].fetch_sub(1, Relaxed);
        }
        if old == id {
            continue;
        }
        if id != 0 {
            state.slots[id as usize].fetch_add(1, Relaxed);
        }
        if old != 0 && state.slots[old as usize].fetch_sub(1, Relaxed) == 1 {
            state
                .unnamed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((old, now));
        }
    }
    if !deferred_views.is_empty() {
        let mut def = DEFERRED_RECENT.lock().unwrap_or_else(|e| e.into_inner());
        if PICKING_STARTED.load(SeqCst) {
            drop(def);
            notes.append(&mut deferred_views);
        } else {
            def.retain(|&(f, ..)| f.saturating_add(PAGE_GRACE) > now);
            def.extend(deferred_views.into_iter().map(|(at, len)| (now, at, len)));
        }
    }
    if !notes.is_empty() {
        PIN_NOTES.fetch_add(notes.len() as u64, Relaxed);
        ENSURE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .append(&mut notes);
        ENSURE_PENDING.store(true, SeqCst);
    }
    for id in eager_ids {
        IDS_EAGER.fetch_add(1, Relaxed);
        // (The id's record is written already, by `finish`: only the note.)
        super::heaps::written_by(
            id_heap().0 + u64::from(id) * u64::from(d::RECORD_BYTES),
            1,
            || {},
        );
    }
}

/// Stage 3: whether the ids' mirror makes the view `id` when its record is written (a
/// pass over the ids' heap), and not only when a bind reads it.
///
/// It does for a view that a slot of the PERSISTENT part of the title's view heap
/// currently names: a program may pick such a slot by an index the GPU works out, with
/// no bind that names it (`heaplayout`: the title makes such an index from a view's own
/// persistent record). Every other view (one made in a heap no program reads; one a
/// record names that the host has only seen being made, not yet written into a slot) is
/// left to the bind of the draw that reads it, as the title's mirror leaves the
/// transient part of the heap to the binds (`XH_GPU_HEAP_TABLES_OWN`).
///
/// AND ONLY WHILE PROGRAMS THAT PICK ARE BEING RUN ([`picking`]). In the front end and
/// on the loading screens none is, and the title makes its views there while the scene
/// is still being read from the disc: made at once, their uploads fail or leave levels
/// out, and they are made again as each level arrives (run `s3_m1`: 26 thousand of 31
/// thousand failed uploads, "its memory is not readable", in those 80 seconds; 81 in
/// all with the old binding, whose mirror is first passed over in the world's first
/// frame, for the same reason: nothing picked before).
pub(crate) fn eager(id: u32) -> bool {
    let live = PICKED.load(Relaxed).saturating_add(PICK_FRAMES) > frame_now();
    let known = live
        && id_state()
            .eager_slots
            .get(id as usize)
            .is_none_or(|e| e.load(Relaxed) != 0);
    if !known {
        count(&IDS_LEFT_TO_BINDS);
    }
    known
}

/// Stage 3: whether programs that pick from the heap are currently running (so `of_ids`'s
/// once-a-frame `look_at_held` is running).
#[inline]
pub(crate) fn picking_live() -> bool {
    PICKED.load(Relaxed).saturating_add(PICK_FRAMES) > frame_now()
}

/// Stage 3: whether at least one live persistent GPU-heap slot currently names `id`.
#[inline]
pub(crate) fn id_eager_live(id: u32) -> bool {
    id_state()
        .eager_slots
        .get(id as usize)
        .is_some_and(|e| e.load(Relaxed) != 0)
}

/// Stage 3: `(eager_live, any_slot)` for view `id` — whether at least one live
/// persistent GPU-heap slot currently names `id`, and whether any slot of any heap
/// currently names `id`.
#[inline]
pub(crate) fn id_keep_status(id: u32) -> (bool, bool) {
    let state = id_state();
    let idx = id as usize;
    (
        state
            .eager_slots
            .get(idx)
            .is_some_and(|e| e.load(Relaxed) != 0),
        state.slots.get(idx).is_some_and(|s| s.load(Relaxed) != 0),
    )
}

/// Stage 3: whether any slot of any heap currently names `id`.
#[inline]
pub(crate) fn id_any_slot(id: u32) -> bool {
    id_state()
        .slots
        .get(id as usize)
        .is_some_and(|s| s.load(Relaxed) != 0)
}

/// Stage 3: the ids' mirror let go of an entry no persistent slot names and no recent
/// table draw read.
#[inline]
pub(crate) fn id_unkept() {
    count(&IDS_UNKEPT);
}

/// The frame (plus one) a program that picks from the heap by an index the GPU works out
/// was last bound in (a translated one that picks buffers, a hand-written kernel).
static PICKED: AtomicU32 = AtomicU32::new(0);
/// Frames after the last such bind in which views are still made when written.
const PICK_FRAMES: u32 = 3;

/// Such a program is bound in frame `frame`. True if none was for a while: what the ids'
/// mirror left to the binds meanwhile is found by its next pass, which then looks at
/// every id (the caller has that pass made anew).
pub(crate) fn picking(frame: u32) -> bool {
    let was = PICKED.swap(frame.saturating_add(1), Relaxed);
    let went_live = was.saturating_add(PICK_FRAMES) <= frame.saturating_add(1);
    if !PICKING_STARTED.load(Relaxed) {
        let mut def = DEFERRED_RECENT.lock().unwrap_or_else(|e| e.into_inner());
        if !PICKING_STARTED.swap(true, SeqCst) {
            let recent = std::mem::take(&mut *def);
            drop(def);
            if stage3() {
                let heaps: Vec<Arc<HeapSlots>> =
                    HEAPS.read().unwrap_or_else(|e| e.into_inner()).clone();
                let mut notes = collect_initial_notes(&heaps, recent, frame);
                if !notes.is_empty() {
                    PIN_NOTES.fetch_add(notes.len() as u64, Relaxed);
                    ENSURE
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .append(&mut notes);
                    ENSURE_PENDING.store(true, SeqCst);
                }
            }
        }
    }
    if went_live {
        count(&PICKING_BEGAN);
        super::heaps::notes_lost();
    }
    went_live
}

/// How many frames [`sweep_freed`] takes to look at non-persistent staging heaps once.
const FREED_SWEEP_FRAMES: u32 = 4;
/// Frames an id whose last slot the title freed is kept before it is given back to
/// another view.
const FREED_GRACE: u32 = 2;

/// Last frame (plus one) in which [`sweep_freed_persistent`] swept persistent GPU-heap
/// slots synchronously before `of_ids.sync_buffers`.
static SWEPT_PERSISTENT: AtomicU32 = AtomicU32::new(0);

/// A texture's upload failed (its memory could not be read), in the once-a-frame look at
/// kept textures or in the look a bind of a draw makes: counted apart (stage 3's line).
pub(crate) fn upload_failed(kept_look: bool) {
    if on() {
        count(if kept_look {
            &UPLOADS_FAILED_AT_KEPT_LOOK
        } else {
            &UPLOADS_FAILED_AT_BINDS
        });
    }
}

fn sweep_heap_range(heap: &HeapSlots, from: usize, to: usize, frame: u32) {
    let state = id_state();
    let p = pins();
    for slot in from..to {
        let raw = heap.ids[slot].load(Relaxed);
        let page = heap.pages.get(slot).map_or(0, |c| c.load(Relaxed));
        if raw == 0 && page == 0 {
            continue;
        }
        let handle = heap.start + (slot as u64) * u64::from(d::RECORD_BYTES);
        // SAFETY: a slot of the title's view heap, which stays mapped.
        if unsafe { (handle as *const u32).read_unaligned() } == d::TAG {
            continue;
        }
        // (A host write of the slot that comes between the look and this is safe: it
        // calls `slots_written` after its record is there, which counts from what it
        // finds here. One that came and went entirely between the two, with the same
        // id or page, is put right by looking once more.)
        if raw != 0
            && heap.ids[slot]
                .compare_exchange(raw, 0, Relaxed, Relaxed)
                .is_ok()
        {
            let (id, was_eager) = (raw & !SLOT_EAGER, raw & SLOT_EAGER != 0);
            if was_eager && id != 0 {
                state.eager_slots[id as usize].fetch_sub(1, Relaxed);
            }
            let left = state.slots[id as usize].fetch_sub(1, Relaxed);
            if id_of(&record(handle)) == id
                && heap.ids[slot]
                    .compare_exchange(0, raw, Relaxed, Relaxed)
                    .is_ok()
            {
                if was_eager && id != 0 {
                    state.eager_slots[id as usize].fetch_add(1, Relaxed);
                }
                state.slots[id as usize].fetch_add(1, Relaxed);
            } else {
                count(&SLOTS_FREED_IDS);
                if left == 1 {
                    state
                        .freed
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push((id, frame));
                }
            }
        }
        if page != 0
            && let Some(counted) = heap.pages.get(slot)
            && counted.compare_exchange(page, 0, Relaxed, Relaxed).is_ok()
        {
            p.pins[page as usize - 1].fetch_sub(1, SeqCst);
            if pin_of(&record(handle)).is_some_and(|(now, ..)| now as u32 + 1 == page)
                && counted.compare_exchange(0, page, Relaxed, Relaxed).is_ok()
            {
                p.pins[page as usize - 1].fetch_add(1, SeqCst);
            } else {
                count(&SLOTS_FREED_PAGES);
            }
        }
    }
}

/// Stage 3, once a frame before `of_ids.sync_buffers`: checks every persistent GPU-heap
/// slot whose `ids` or `pages` entry is non-zero so freed slots drop `eager_slots`,
/// `slots`, and `pins` before `of_ids` scans or runs `look_at_held` (matching the old
/// mirror's same-frame unkeep of freed persistent slots).
pub(crate) fn sweep_freed_persistent(frame: u32) {
    if !stage3() {
        return;
    }
    let mark = frame.saturating_add(1);
    if SWEPT_PERSISTENT.swap(mark, Relaxed) == mark {
        return;
    }
    let heaps: Vec<Arc<HeapSlots>> = HEAPS.read().unwrap_or_else(|e| e.into_inner()).clone();
    for heap in heaps {
        let slots = heap.ids.len();
        let end = match eager_end(&heap) {
            0 => continue,
            u32::MAX => slots,
            end => (end as usize).min(slots),
        };
        if end != 0 {
            sweep_heap_range(&heap, 0, end, frame);
        }
    }
}

/// Stage 3, once a frame at present: sweeps non-persistent staging heaps (and persistent
/// heaps during frames where `of_ids.sync_buffers` did not run).
fn sweep_freed(frame: u32) {
    let persistent_done = SWEPT_PERSISTENT.load(Relaxed) == frame.saturating_add(1);
    let heaps: Vec<Arc<HeapSlots>> = HEAPS.read().unwrap_or_else(|e| e.into_inner()).clone();
    for heap in heaps {
        let slots = heap.ids.len();
        let eager = eager_end(&heap);
        if persistent_done && eager != 0 {
            continue;
        }
        let end = match eager {
            0 | u32::MAX => slots,
            end => (end as usize).min(slots),
        };
        if end == 0 {
            continue;
        }
        let step = end.div_ceil(FREED_SWEEP_FRAMES as usize);
        let from = heap.swept.load(Relaxed) as usize % end;
        let to = (from + step).min(end);
        heap.swept
            .store(if to >= end { 0 } else { to as u32 }, Relaxed);
        sweep_heap_range(&heap, from, to, frame);
    }
}

/// Once a frame: ids no slot has named for [`ID_GRACE`] frames go back to be given to
/// other views; their entries of the texture table read the null texture again.
pub(crate) fn sweep() {
    if !on() {
        return;
    }
    let state = id_state();
    let frame = frame_now();
    if stage3() {
        sweep_freed(frame);
    }
    let mut due: Vec<(u32, u32, bool)> = {
        let mut unnamed = state.unnamed.lock().unwrap_or_else(|e| e.into_inner());
        let n = unnamed.partition_point(|&(_, since)| since.saturating_add(ID_GRACE) <= frame);
        unnamed
            .drain(..n)
            .map(|(id, since)| (id, since, false))
            .collect()
    };
    {
        // (Those the title freed: after the short grace.)
        let mut freed = state.freed.lock().unwrap_or_else(|e| e.into_inner());
        let n = freed.partition_point(|&(_, since)| since.saturating_add(FREED_GRACE) <= frame);
        due.extend(freed.drain(..n).map(|(id, since)| (id, since, true)));
    }
    // (`XH_GPU_RETIRE_SEQ=1`: what the frame count lets go waits on until the runs
    // handed over so far, and one being encoded, have settled; then it goes through
    // the same looks as below, a slot that names the id again keeping it.)
    if super::exec::retire::seq_on() {
        due = settled_ids(due, u64::from(frame));
    }
    if due.is_empty() {
        return;
    }
    let mut later_unnamed = Vec::new();
    let mut later_freed = Vec::new();
    let mut textures = TEXTURE_IDS.write().unwrap_or_else(|e| e.into_inner());
    let mut typed = TYPED_IDS.write().unwrap_or_else(|e| e.into_inner());
    for (id, _, freed) in due {
        // (Named by a slot again, or asked for again a moment ago: the write of that
        // record's slot comes.)
        if state.slots[id as usize].load(Relaxed) != 0 {
            continue;
        }
        let named = state.named[id as usize].load(Relaxed);
        // (`XH_GPU_RETIRE_SEQ=1`: an id named again while it waited in the queue, more
        // than the grace ago, was let through by the frame count above although the runs
        // of that naming had not all settled: the stamp it waited for was of the naming
        // before (`XH_GPU_RETIRE_CHECK`, one at world entry in runs pb_k1, pb_l2, pb_l3).
        // It goes back to wait again, with a stamp of now.)
        let named_unsettled = super::exec::retire::seq_on()
            && named != 0
            && super::exec::retire::stamp_of_frame(u64::from(named), u64::from(frame)).is_some_and(
                |stamp| !super::exec::retire::reached(stamp, super::exec::retire_settled()),
            );
        if named_unsettled {
            super::exec::retire::NAMED_AGAIN.fetch_add(1, Relaxed);
        }
        if named_unsettled
            || named.saturating_add(if freed { FREED_GRACE } else { ID_GRACE }) > frame
        {
            if freed {
                later_freed.push((id, named));
            } else {
                later_unnamed.push((id, named));
            }
            continue;
        }
        let gone = if id < d::TYPED_IDS {
            typed.as_mut().is_some_and(|ids| {
                ids.key_of
                    .remove(&id)
                    .map(|key| (ids.map.remove(&key), ids.free.push(id)))
                    .is_some()
            })
        } else {
            textures.as_mut().is_some_and(|ids| {
                ids.key_of
                    .remove(&id)
                    .map(|key| (ids.map.remove(&key), ids.free.push(id)))
                    .is_some()
            })
        };
        if gone {
            // (`XH_GPU_RETIRE_CHECK=1`: the runs that may have read a record naming
            // the id (recorded in frame `named`, replayed then or in the next) have
            // not all settled, and its table entry is written over now.)
            if super::exec::retire::check_on()
                && named != 0
                && let Some(stamp) =
                    super::exec::retire::stamp_of_frame(u64::from(named), u64::from(frame))
            {
                let settled = super::exec::retire_settled();
                if !super::exec::retire::reached(stamp, settled) {
                    super::exec::retire::violation(
                        if freed {
                            "direct: an id the title freed given back"
                        } else {
                            "direct: an id no slot names given back"
                        },
                        stamp,
                        settled,
                    );
                }
            }
            if let Some(t) = tables() {
                put_texture(t, id, t.null[1], 0, 0);
            }
            shadow_set(id, [0; 3]);
            count(if id < d::TYPED_IDS {
                &TYPED_IDS_RECYCLED
            } else {
                &TEXTURE_IDS_RECYCLED
            });
        }
    }
    drop((textures, typed));
    if !later_unnamed.is_empty() {
        later_unnamed.sort_unstable_by_key(|&(_, since)| since);
        let mut unnamed = state.unnamed.lock().unwrap_or_else(|e| e.into_inner());
        later_unnamed.append(&mut unnamed);
        later_unnamed.sort_by_key(|&(_, since)| since);
        *unnamed = later_unnamed;
    }
    if !later_freed.is_empty() {
        later_freed.sort_unstable_by_key(|&(_, since)| since);
        let mut freed = state.freed.lock().unwrap_or_else(|e| e.into_inner());
        later_freed.append(&mut freed);
        later_freed.sort_by_key(|&(_, since)| since);
        *freed = later_freed;
    }
}

/// `XH_GPU_RETIRE_SEQ=1` ([`sweep`]): ids the frame count gave back, held until the
/// runs that may name them have settled ([`super::exec::retire`]).
static RETIRING_IDS: Mutex<Option<super::exec::retire::Queue<(u32, u32, bool)>>> = Mutex::new(None);

/// `due` goes into the queue with the stamp of now; what has settled comes out.
fn settled_ids(due: Vec<(u32, u32, bool)>, frame: u64) -> Vec<(u32, u32, bool)> {
    use super::exec::{retire, retire_settled, retire_stamp};
    let mut guard = RETIRING_IDS.lock().unwrap_or_else(|e| e.into_inner());
    let queue = guard.get_or_insert_with(Default::default);
    let retired = due.len();
    if retired != 0 {
        let stamp = retire_stamp();
        for one in due {
            queue.push(stamp, frame, one);
        }
    }
    let out = queue.release(retire_settled());
    retire::note_queue(retired, out.len(), queue.len(), queue.oldest_age(frame));
    out
}

/// Entry `id` of the texture table: the least level and the flags first, then the
/// texture (a stand-in takes any level).
fn put_texture(t: &Tables, id: u32, resource: u64, low: u32, flags: u32) {
    if id == 0 || id >= d::TEXTURE_IDS {
        return;
    }
    // SAFETY: inside the table.
    unsafe {
        let e = t
            .textures
            .contents()
            .as_ptr()
            .cast::<u8>()
            .add((id * d::TEXTURE_ENTRY_BYTES) as usize);
        e.add(8).cast::<u32>().write_unaligned(low);
        e.add(12).cast::<u32>().write_unaligned(flags);
        e.cast::<u64>().write_unaligned(resource);
    }
}

// ---- the page table, filled by the arena -------------------------------------------------

const PAGE64: u64 = 1 << 16;

fn page_slot(t: &Tables, entry: u64) -> &AtomicU64 {
    // SAFETY: an entry of the table (the high pages, then the low ones).
    unsafe {
        &*t.pages
            .contents()
            .as_ptr()
            .cast::<AtomicU64>()
            .add(entry.min(d::HIGH_PAGES + d::LOW_PAGES - 1) as usize)
    }
}

/// What the page table holds for the 64 KiB page at title address `page` when the slab
/// over title memory from `start`, whose buffer the GPU has at `gpu`, serves it: the
/// GPU's address of the page's first byte (below the buffer if the slab begins inside
/// the page: views begin inside the slab).
fn slab_value(start: usize, gpu: u64, page: u64) -> u64 {
    gpu.wrapping_add(page).wrapping_sub(start as u64)
}

/// The arena's slab over title memory from `start` (the GPU has its buffer at `gpu`)
/// answers for `from..to`, where the slabs `replaced` did before: every 64 KiB page
/// there reads it.
pub(crate) fn slab_made(
    start: usize,
    gpu: u64,
    from: usize,
    to: usize,
    replaced: &[(usize, usize, u64)],
) {
    let Some(t) = tables() else { return };
    count(&SLABS_PUBLISHED);
    let mut page = from as u64 & !(PAGE64 - 1);
    while page < to as u64 {
        let entry = d::page_entry(page, page0());
        if entry != d::NO_PAGE {
            let value = slab_value(start, gpu, page);
            let was = page_slot(t, entry).swap(value, Relaxed);
            // (`XH_GPU_PAGE_CLEAR_AFTER_WORK=1`: a clear that waited for this entry is
            // not made any more; what it left in the entry is no other slab's claim.)
            let waited = page_clear::superseded(entry);
            if was == 0 || (waited && was != value) {
                count(&PAGES_PUBLISHED);
            } else if was == value {
                count(&PAGES_REPUBLISHED_SAME);
            } else if replaced.iter().any(|&(s, e, g)| {
                (s as u64) < page + PAGE64 && e as u64 > page && slab_value(s, g, page) == was
            }) {
                count(&PAGES_MOVED);
            } else {
                // (A page two slabs answer for: the arena's rule does not hold there.)
                let n = PAGE_CONFLICTS.fetch_add(1, Relaxed);
                if n < 24 || (n + 1).is_power_of_two() {
                    tracing::warn!(
                        n = n + 1,
                        page = format_args!("{page:#x}"),
                        slab = format_args!("{start:#x} for {from:#x}..{to:#x}"),
                        was = format_args!("{was:#x}"),
                        now = format_args!("{value:#x}"),
                        "direct bind: a 64 KiB page that another arena slab answered for: its page-table entry now serves the newer"
                    );
                }
            }
        }
        page += PAGE64;
    }
}

/// The arena's slab that answered for `start..end` does so no longer (gone, or not
/// resident): the pages that still read it read `before` (a resident slab whose buffer
/// reaches over them) as far as that reaches, else nothing (a view there has length 0
/// and the host's zeros).
pub(crate) fn slab_gone(start: usize, end: usize, gpu: u64, before: Option<(usize, usize, u64)>) {
    let Some(t) = tables() else { return };
    count(&SLABS_UNPUBLISHED);
    let mut page = start as u64 & !(PAGE64 - 1);
    while page < end as u64 {
        let entry = d::page_entry(page, page0());
        let to = match before {
            Some((s, e, g)) if e as u64 >= (page + PAGE64).min(end as u64) => {
                slab_value(s, g, page)
            }
            _ => 0,
        };
        if entry != d::NO_PAGE
            && page_clear::clear(t, entry, slab_value(start, gpu, page), to, page)
        {
            count(if to == 0 {
                &PAGES_CLEARED
            } else {
                &PAGES_GIVEN_BACK
            });
            // (Stage 3: what was made sure of for the page is not any more; if records
            // still count it, the views there are made sure of again before the next
            // command buffer is committed.)
            if stage3() {
                let p = pins();
                let have = p.have[entry as usize].swap(0, Relaxed);
                let low = p.low[entry as usize].swap(0, Relaxed);
                if have != 0 && low != 0 && p.held(entry as usize, frame_now()) {
                    let first = 0x1_0000 - low.min(0x1_0000);
                    count(&PAGES_LOST_PINNED);
                    ENSURE
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push((page + u64::from(first), have.saturating_sub(first).max(1)));
                    ENSURE_PENDING.store(true, SeqCst);
                }
            }
        }
        page += PAGE64;
    }
}

// ---- a page-table entry is not taken away under work that reads it ------------------------

/// The page table is read by the GPU when a program RUNS, not when its draw is encoded:
/// a direct-bind program finds a buffer view (a draw's constants) by the entry of the
/// view's 64 KiB page. The arena keeps a slab's buffer alive and resident until the
/// command buffers that may read it have finished (`arena::retire_from_residency`,
/// `exec::let_go_later`), but [`slab_gone`] wrote 0 into the page's entry at once: a
/// draw already encoded, whose command buffer the GPU had not run yet, then read a view
/// of length 0 and the host's zeros for its constants (a colour of 0, a transform of 0:
/// it draws nothing). The loading artwork's one-frame black frames, while the world's
/// loading under it has slabs evicted (`arena::settle`, `arena::trim_cold_slabs`).
///
/// `XH_GPU_PAGE_CLEAR_AFTER_WORK=1` (off by default): an entry that would be cleared
/// while command buffers are unfinished or one is being encoded keeps its value until
/// they have completed (`in_flight::snapshot`'s barrier, as the residency removal), and
/// is cleared then ([`drain`], before each command buffer is committed) unless a slab
/// was published over it meanwhile.
///
/// `XH_GPU_PAGE_CLEAR_LOG=1` (or the switch): counts the clears made or put off while
/// work was unfinished (`page_clears_under_work`), and those of a page a front-end bind
/// read in this frame or the one before (`page_clears_under_draw`, the first 80 said).
pub(crate) mod page_clear {
    use super::*;

    pub(crate) fn after_work() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = !cfg!(test) && std::env::var("XH_GPU_PAGE_CLEAR_AFTER_WORK").is_ok_and(|v| v.trim() == "1");
            if on {
                eprintln!("[xhost] XH_GPU_PAGE_CLEAR_AFTER_WORK=1: a page-table entry is cleared when the command buffers that may read it have finished");
            }
            on
        })
    }

    pub(crate) fn logging() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            after_work() || std::env::var("XH_GPU_PAGE_CLEAR_LOG").is_ok_and(|v| v.trim() == "1")
        })
    }

    /// Frame (plus one) in which a bind last read each entry's page.
    fn read_by_bind() -> &'static [AtomicU32] {
        static READ: OnceLock<&'static [AtomicU32]> = OnceLock::new();
        READ.get_or_init(|| zeroed_atomics((d::HIGH_PAGES + d::LOW_PAGES) as usize))
    }

    /// A bind of a direct-bind program found a buffer view in the page of `entry`.
    #[inline]
    pub(crate) fn bind_reads(entry: u32) {
        if logging()
            && let Some(read) = read_by_bind().get(entry as usize)
        {
            read.store(frame_now().saturating_add(1), Relaxed);
        }
    }

    /// Clears that wait: entry -> (barrier serial, the value to clear, what to write).
    static WAITING: Mutex<Option<std::collections::HashMap<u64, (u64, u64, u64)>>> =
        Mutex::new(None);
    static WAITING_N: AtomicU64 = AtomicU64::new(0);

    /// The entry of `page` goes from `expected` to `to` (0, or a slab that reaches over
    /// it), now or once the work that may read it has finished. Whether it held
    /// `expected` (the caller's bookkeeping for a cleared page follows either way).
    pub(super) fn clear(t: &Tables, entry: u64, expected: u64, to: u64, page: u64) -> bool {
        let slot = page_slot(t, entry);
        if !logging() {
            return slot
                .compare_exchange(expected, to, Relaxed, Relaxed)
                .is_ok();
        }
        if slot.load(Relaxed) != expected {
            return false;
        }
        let (done, _last, barrier, unfinished) = super::super::exec::in_flight::snapshot();
        let under_work = barrier > done;
        if under_work {
            count(&PAGE_CLEARS_UNDER_WORK);
            let frame = frame_now();
            let read = read_by_bind()
                .get(entry as usize)
                .map_or(0, |r| r.load(Relaxed));
            if read != 0 && frame <= read {
                let n = PAGE_CLEARS_UNDER_DRAW.fetch_add(1, Relaxed);
                if n < 80 {
                    tracing::info!(
                        n = n + 1,
                        frame,
                        page = format_args!("{page:#x}"),
                        entry,
                        read_in_frame = read - 1,
                        done,
                        barrier,
                        unfinished,
                        put_off = after_work(),
                        picked = ever_picked(),
                        "page clear under a draw: the entry of a page a bind read is taken away while its command buffers have not finished"
                    );
                }
            }
        }
        if under_work && after_work() {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let waiting = waiting.get_or_insert_with(Default::default);
            waiting.insert(entry, (barrier, expected, to));
            WAITING_N.store(waiting.len() as u64, Relaxed);
            count(&PAGE_CLEARS_DEFERRED);
            return true;
        }
        slot.compare_exchange(expected, to, Relaxed, Relaxed)
            .is_ok()
    }

    /// A slab was published for `entry`: a clear that waited for it is dropped. Whether one did.
    pub(super) fn superseded(entry: u64) -> bool {
        if WAITING_N.load(Relaxed) == 0 {
            return false;
        }
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(waiting) = waiting.as_mut() else {
            return false;
        };
        let was = waiting.remove(&entry).is_some();
        if was {
            WAITING_N.store(waiting.len() as u64, Relaxed);
            count(&PAGE_CLEARS_SUPERSEDED);
        }
        was
    }

    /// Before a command buffer is committed: the clears whose command buffers have
    /// finished are made (an entry that holds something else by now is left).
    pub(crate) fn drain() {
        if WAITING_N.load(Relaxed) == 0 {
            return;
        }
        let Some(t) = tables() else { return };
        let (done, ..) = super::super::exec::in_flight::snapshot();
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(waiting) = waiting.as_mut() else {
            return;
        };
        waiting.retain(|&entry, &mut (until, expected, to)| {
            if until > done {
                return true;
            }
            if page_slot(t, entry)
                .compare_exchange(expected, to, Relaxed, Relaxed)
                .is_ok()
            {
                count(&PAGE_CLEARS_DRAINED);
            } else {
                count(&PAGE_CLEARS_SUPERSEDED);
            }
            false
        });
        WAITING_N.store(waiting.len() as u64, Relaxed);
    }
}

// ---- a page a bind reads is one the page table serves --------------------------------------

/// The loading artwork's black frames (runs `la_7`, `la_9`): a by-page bind was given a
/// view of a draw's constants, but the page table held 0 for the view's 64 KiB page, at
/// the bind and still after the present, for every draw of the frame (all their constants
/// lie in one page). The arena publishes a page only when it MAKES a slab; a view that
/// comes from elsewhere (see `arena::serve`) publishes nothing, and the program, which
/// finds its constants through the page table, reads zeros: nothing is drawn.
///
/// `XH_GPU_PAGE_SERVE_AT_BIND=1` (off by default): a bind that finds the entry of a
/// buffer view's page empty has the arena serve the view (a live slab, published) and
/// names that slab. `pages_unserved_at_bind` counts the empty entries found either way.
pub(crate) mod page_serve {
    use super::*;

    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = !cfg!(test) && std::env::var("XH_GPU_PAGE_SERVE_AT_BIND").is_ok_and(|v| v.trim() == "1");
            if on {
                eprintln!("[xhost] XH_GPU_PAGE_SERVE_AT_BIND=1: a bind that finds no page-table entry for a buffer view's page has the arena serve it");
            }
            on
        })
    }

    /// Whether the page table has nothing for `page` (counted).
    #[inline]
    pub(crate) fn unserved(page: u32) -> bool {
        let Some(t) = tables() else { return false };
        if page_slot(t, u64::from(page)).load(Relaxed) != 0 {
            return false;
        }
        count(&PAGES_UNSERVED_AT_BIND);
        true
    }

    /// The view at `at` served by a live slab, or `None` (said, the first times).
    pub(crate) fn serve(
        host: &Host,
        program: &str,
        at: u64,
        len: u32,
        page: u32,
    ) -> Option<super::super::buffers::View> {
        let view = super::super::arena::serve(host, at as usize, len as usize);
        let now = tables().map_or(0, |t| page_slot(t, u64::from(page)).load(Relaxed));
        if view.is_some() && now != 0 {
            let n = PAGES_SERVED_AT_BIND.fetch_add(1, Relaxed);
            if n < 40 {
                tracing::info!(
                    n = n + 1,
                    frame = frame_now(),
                    program,
                    at = format_args!("{at:#x}"),
                    len,
                    page,
                    entry = format_args!("{now:#x}"),
                    picked = ever_picked(),
                    "page served at a bind: its entry was empty"
                );
            }
            view
        } else {
            let n = PAGES_NOT_SERVED.fetch_add(1, Relaxed);
            if n < 40 {
                tracing::warn!(
                    n = n + 1,
                    frame = frame_now(),
                    program,
                    at = format_args!("{at:#x}"),
                    len,
                    page,
                    made = view.is_some(),
                    "page NOT served at a bind: the arena made no slab that publishes it"
                );
            }
            None
        }
    }
}

// ---- what the front end's draws read, at the bind and after the present --------------------

/// `XH_GPU_FRONT_HOLD_LOG=1`, before the first heap picker: every buffer view a by-page
/// bind finds (a draw's constants) is kept as it is at the bind: the record in the draw's
/// table, the page-table entry, the first 48 bytes of the view's memory. After the present
/// (the GPU has run the frame) the same three are read again and both are said: for a
/// black frame in full, for a lit one as counts. Tells apart constants that were zero when
/// the draw was encoded, ones that changed or went away before the GPU was done, a record
/// the title wrote again, and a page entry that changed.
pub(crate) mod front_reads {
    use super::*;

    struct Read {
        frame: u32,
        program: String,
        stage: u8,
        handle: u64,
        at: u64,
        len: u32,
        page: u32,
        record: [u32; 8],
        entry: u64,
        bytes: Option<[u8; 48]>,
    }

    static READS: Mutex<Vec<Read>> = Mutex::new(Vec::new());
    static LINES: AtomicU64 = AtomicU64::new(0);

    fn bytes_at(at: u64, len: u32) -> Option<[u8; 48]> {
        let n = (len as usize).min(48);
        if n == 0 {
            return Some([0; 48]);
        }
        xenora_host::services::memory::vm::committed_run(at as usize, at as usize + n)?;
        let mut out = [0u8; 48];
        // SAFETY: committed, readable title memory (just asked).
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), n) };
        Some(out)
    }

    fn entry_of(page: u32) -> u64 {
        tables().map_or(0, |t| page_slot(t, u64::from(page)).load(Relaxed))
    }

    #[inline]
    pub(crate) fn note(program: &str, stage: u8, handle: u64, at: u64, len: u32, page: u32) {
        if !super::super::heaps::front_hold::on() || ever_picked() {
            return;
        }
        let read = Read {
            frame: frame_now(),
            program: program[..program.len().min(8)].to_owned(),
            stage,
            handle,
            at,
            len,
            page,
            record: record(handle),
            entry: entry_of(page),
            bytes: bytes_at(at, len),
        };
        let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
        if reads.len() < 256 {
            reads.push(read);
        }
    }

    fn hex(b: &Option<[u8; 48]>, len: u32) -> String {
        match b {
            None => "NOT COMMITTED".to_owned(),
            Some(b) => b[..(len as usize).min(48)]
                .chunks(4)
                .map(|c| {
                    c.iter()
                        .rev()
                        .map(|x| format!("{x:02x}"))
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
                .join(" "),
        }
    }

    /// After the present of `frame` (the GPU is done with it): what was kept since the
    /// last present, against what is there now.
    pub(crate) fn report(frame: u64, black: bool) {
        let reads = std::mem::take(&mut *READS.lock().unwrap_or_else(|e| e.into_inner()));
        if reads.is_empty() || !super::super::heaps::front_hold::on() {
            return;
        }
        let (
            mut zero_then,
            mut gone_then,
            mut bytes_changed,
            mut gone_now,
            mut record_changed,
            mut entry_changed,
            mut entry_zero_then,
        ) = (0, 0, 0, 0, 0, 0, 0);
        let mut lines = Vec::new();
        for r in &reads {
            let now_record = record(r.handle);
            let now_entry = entry_of(r.page);
            let now_bytes = bytes_at(r.at, r.len);
            let z = r.bytes.is_some_and(|b| b.iter().all(|&x| x == 0)) && r.len != 0;
            zero_then += u32::from(z);
            gone_then += u32::from(r.bytes.is_none());
            bytes_changed +=
                u32::from(r.bytes.is_some() && now_bytes.is_some() && r.bytes != now_bytes);
            gone_now += u32::from(r.bytes.is_some() && now_bytes.is_none());
            record_changed += u32::from(now_record != r.record);
            entry_changed += u32::from(now_entry != r.entry);
            entry_zero_then += u32::from(r.entry == 0);
            if black {
                lines.push(format!(
                    "[{}] {} stage {} slot {:#x} view {:#x}+{} page {} | entry {:#x} -> {:#x} | record {:08x?} -> {} | bytes {} -> {}",
                    r.frame,
                    r.program,
                    r.stage,
                    r.handle,
                    r.at,
                    r.len,
                    r.page,
                    r.entry,
                    now_entry,
                    r.record,
                    if now_record == r.record { "same".to_owned() } else { format!("{now_record:08x?}") },
                    hex(&r.bytes, r.len),
                    if now_bytes == r.bytes { "same".to_owned() } else { hex(&now_bytes, r.len) },
                ));
            }
        }
        if LINES.fetch_add(1, Relaxed) < 6000 {
            tracing::info!(frame, black, n = reads.len(), zero_at_bind = zero_then, not_committed_at_bind = gone_then, entry_zero_at_bind = entry_zero_then, bytes_changed, not_committed_now = gone_now, record_changed, entry_changed, reads = %lines.join(" ;; "), "front reads");
        }
    }
}

// ---- the record's words --------------------------------------------------------------

/// What a view's record says to programs, worked out before the record's own two words
/// are (those name a texture view: its id is by them).
pub(crate) enum Words {
    /// Dwords 3 to 7, whole.
    Buffer([u32; 5]),
    /// A texture view: dword 3; dword 4 is the id of the record's words.
    Texture(u32),
}

/// The direct-bind words of `view`'s record; `None` for a sampler (its heap's records are
/// 16 bytes, and programs read samplers as before).
pub(crate) fn words(view: &View) -> Option<Words> {
    const BUFFER_DIMENSION: u32 = 1;
    if matches!(view, View::Sampler(_) | View::ConsoleSampler(_)) {
        return None;
    }
    let null_buffer = [d::KIND_BUFFER | d::FLAG_NULL, 0, 0, 0, d::NO_PAGE as u32];
    match super::heaps::direct_buffer(view) {
        Some(Some((at, len, writes, stride_word, typed))) => {
            let mut d3 = d::KIND_BUFFER
                | if writes { d::FLAG_WRITES } else { 0 }
                | (stride_word & 0xffff) << d::STRIDE_SHIFT;
            if stride_word & victory_shader::emit::VIEW_INTEGER != 0 {
                d3 |= d::FLAG_INTEGER;
            }
            if stride_word & victory_shader::emit::VIEW_SIGNED != 0 {
                d3 |= d::FLAG_SIGNED;
            }
            let len = len.min(u64::from(u32::MAX)) as u32;
            let mut typed_id = 0;
            if let Some(format) = typed {
                // (While typed buffers are texture-buffer objects the format's number only
                // says that there is one: the DXGI number, which is never 0 here.)
                d3 |= (format & 0xff).max(1) << d::FORMAT_SHIFT;
                typed_id = id_for(
                    &TYPED_IDS,
                    (at, len, format, writes),
                    8,
                    d::TYPED_IDS,
                    &TYPED_IDS_MADE,
                    &TYPED_IDS_FULL,
                );
                count(&RECORDS_TYPED);
            } else {
                count(&RECORDS_BUFFER);
            }
            let page = d::page_entry(at, page0());
            if page == d::NO_PAGE {
                count(&RECORDS_OUTSIDE);
            }
            Some(Words::Buffer([
                d3,
                at as u32,
                (at >> 32) as u32 & 0xffff | typed_id << 16,
                len,
                page as u32,
            ]))
        }
        Some(None) => {
            count(&RECORDS_NULL_BUFFER);
            Some(Words::Buffer(null_buffer))
        }
        None => match view {
            // (A view of no resource: null, of the class its description names.)
            View::Shader(0, desc) | View::Unordered(0, _, desc) => {
                if (*desc).is_some_and(|d| d[1] == BUFFER_DIMENSION) {
                    count(&RECORDS_NULL_BUFFER);
                    Some(Words::Buffer(null_buffer))
                } else {
                    count(&RECORDS_NULL_TEXTURE);
                    Some(Words::Buffer([d::KIND_TEXTURE | d::FLAG_NULL, 0, 0, 0, 0]))
                }
            }
            View::Unordered(..) | View::Placed(true, ..) => {
                Some(Words::Texture(d::KIND_TEXTURE | d::FLAG_WRITES))
            }
            _ => Some(Words::Texture(d::KIND_TEXTURE)),
        },
    }
}

/// Dwords 3 to 7 of the record whose own words are `i` and `generation`.
pub(crate) fn finish(words: Words, i: u32, generation: u32) -> [u32; 5] {
    match words {
        Words::Buffer(w) => {
            // (A typed buffer view: its id's own record names this view from now on.)
            if w[2] >> 16 != 0 {
                shadow_set(w[2] >> 16, [d::TAG, i, generation]);
            }
            w
        }
        Words::Texture(d3) => {
            count(&RECORDS_TEXTURE);
            let id = id_for(
                &TEXTURE_IDS,
                u64::from(i) | u64::from(generation) << 32,
                d::TYPED_IDS,
                d::TEXTURE_IDS,
                &TEXTURE_IDS_MADE,
                &TEXTURE_IDS_FULL,
            );
            shadow_set(id, [d::TAG, i, generation]);
            [d3, id, 0, 0, 0]
        }
    }
}

// ---- the tables, filled from the mirror ------------------------------------------------

/// The eight dwords of the title's record at `handle`.
fn record(handle: u64) -> [u32; 8] {
    // SAFETY: a slot of the title's view heap (32 bytes), which stays mapped.
    unsafe { (handle as *const [u32; 8]).read_unaligned() }
}

/// The heap mirror wrote `entry` for the view slot at `handle`: the texture it says is
/// published under the id of the record there (a texture view's, a typed buffer view's).
/// A buffer's memory is not published from here: the arena fills the page table
/// ([`slab_made`]). The mirror's null entry publishes nothing: another slot's record of
/// the same view may be bound ([`check_slot`] repairs at a direct bind).
pub(crate) fn mirror_wrote(handle: u64, entry: [u64; 3]) {
    let Some(t) = tables() else { return };
    let r = record(handle);
    if r[0] != d::TAG || r[3] & d::FLAG_NULL != 0 {
        return;
    }
    let [_, resource, meta] = entry;
    if resource == 0 || resource == t.null[1] {
        return;
    }
    match r[3] & d::KIND_MASK {
        d::KIND_BUFFER if r[3] >> d::FORMAT_SHIFT & 255 != 0 => {
            put_texture(t, r[5] >> 16, resource, 0, (meta >> 32) as u32 & 255);
            count(&TYPED_PUBLISHED);
        }
        d::KIND_TEXTURE => {
            put_texture(t, r[4], resource, meta as u32, 0);
            count(&TEXTURES_PUBLISHED);
        }
        _ => {}
    }
}

// ---- the check -------------------------------------------------------------------------

fn said(counter: &AtomicU64, what: std::fmt::Arguments<'_>) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    counter.fetch_add(1, Relaxed);
    if SAID.fetch_add(1, Relaxed) < 60 {
        tracing::warn!("direct bind check: {what}");
    }
}

/// The view slot at `handle`, whose mirror entry is `entry` (current: the bind has just
/// synced it), resolved as a direct-bind program resolves it and compared.
pub(crate) fn check_slot(program: &str, handle: u64, entry: [u64; 3], repair: bool) {
    let Some(t) = tables() else { return };
    count(&CHECK_SLOTS);
    let r = record(handle);
    let [address, resource, meta] = entry;
    let mirror_null_buffer = address == 0 || address == t.null[0];
    let mirror_null_texture = resource == 0 || resource == t.null[1];
    let page = |at: u64| -> u64 { page_slot(t, at).load(Relaxed) };
    let texture = |id: u32| -> (u64, u32, u32) {
        let id = id.min(d::TEXTURE_IDS - 1);
        // SAFETY: inside the table.
        unsafe {
            let e = t
                .textures
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add((id * d::TEXTURE_ENTRY_BYTES) as usize);
            (
                e.cast::<u64>().read_unaligned(),
                e.add(8).cast::<u32>().read_unaligned(),
                e.add(12).cast::<u32>().read_unaligned(),
            )
        }
    };
    if r[0] != d::TAG || r[3] & d::KIND_MASK == 0 {
        // (No words: reads as null. Right if the mirror has nothing there either.)
        if mirror_null_buffer && mirror_null_texture {
            count(&CHECK_OK);
        } else {
            said(
                &WRONG_NO_RECORD,
                format_args!(
                    "{program} slot {handle:#x}: the mirror has an entry {entry:x?}, the record no direct words (dwords {r:x?})"
                ),
            );
        }
        return;
    }
    if r[3] & d::FLAG_NULL != 0 {
        if mirror_null_buffer && mirror_null_texture {
            count(&CHECK_OK);
        } else {
            said(
                &WRONG_NULL_RECORD,
                format_args!(
                    "{program} slot {handle:#x}: a null record (dwords {r:x?}), the mirror has {entry:x?}"
                ),
            );
        }
        return;
    }
    match r[3] & d::KIND_MASK {
        d::KIND_BUFFER => {
            let typed = r[3] >> d::FORMAT_SHIFT & 255 != 0;
            if mirror_null_buffer {
                // (The mirror could not bind the view's memory, or holds the slot back.)
                count(&WRONG_BUFFER_MIRROR_NULL);
                return;
            }
            let at = page(u64::from(r[7]));
            let mut ok = true;
            if at == 0 {
                said(
                    &WRONG_BUFFER_UNPUBLISHED,
                    format_args!(
                        "{program} slot {handle:#x}: the mirror binds {address:#x} + {}, the record's page (entry {}) is not published (dwords {r:x?})",
                        meta as u32, r[7]
                    ),
                );
                ok = false;
            } else if at.wrapping_add(u64::from(r[4] & 0xffff)) != address {
                said(
                    &WRONG_BUFFER_ADDRESS,
                    format_args!(
                        "{program} slot {handle:#x}: the mirror binds {address:#x}, the record resolves to {:#x} ({:#x} apart; dwords {r:x?})",
                        at.wrapping_add(u64::from(r[4] & 0xffff)),
                        at.wrapping_add(u64::from(r[4] & 0xffff))
                            .wrapping_sub(address)
                    ),
                );
                ok = false;
            }
            if r[6] != meta as u32 {
                said(
                    &WRONG_BUFFER_LENGTH,
                    format_args!(
                        "{program} slot {handle:#x}: the mirror's length {}, the record's {} (dwords {r:x?})",
                        meta as u32, r[6]
                    ),
                );
                ok = false;
            }
            if typed || resource != 0 {
                let (id, _, flags) = texture(r[5] >> 16);
                if typed != (resource != 0) || (typed && id != resource) {
                    said(
                        &WRONG_TYPED_ID,
                        format_args!(
                            "{program} slot {handle:#x}: the mirror's texture-buffer object {resource:#x}, the record's (typed {typed}, id {}) {id:#x}",
                            r[5] >> 16
                        ),
                    );
                    ok = false;
                } else if typed && flags & 255 != (meta >> 32) as u32 & 255 {
                    said(
                        &WRONG_TYPED_FIRST,
                        format_args!(
                            "{program} slot {handle:#x}: the mirror's first element {}, the table's {}",
                            (meta >> 32) as u32 & 255,
                            flags & 255
                        ),
                    );
                    ok = false;
                }
                if !ok && repair && typed && resource != 0 {
                    put_texture(t, r[5] >> 16, resource, 0, (meta >> 32) as u32 & 255);
                    count(&REPAIRED);
                }
            }
            if ok {
                count(&CHECK_OK);
            }
        }
        d::KIND_TEXTURE => {
            let (id, least, _) = texture(r[4]);
            if mirror_null_texture {
                // (Held back until resident, not made yet, or gone. Wrong only if the
                // table still has a texture there.)
                if id == t.null[1] {
                    count(&CHECK_OK);
                    return;
                }
                count(&WRONG_TEXTURE_MIRROR_NULL);
            } else if id != resource {
                said(
                    &WRONG_TEXTURE_ID,
                    format_args!(
                        "{program} slot {handle:#x}: the mirror's texture {resource:#x}, the record's id {} holds {id:#x}",
                        r[4]
                    ),
                );
            } else if least != meta as u32 {
                said(
                    &WRONG_TEXTURE_LEVEL,
                    format_args!(
                        "{program} slot {handle:#x}: the mirror's least level bits {:#x}, the table's {least:#x} (id {})",
                        meta as u32, r[4]
                    ),
                );
            } else {
                count(&CHECK_OK);
                return;
            }
            // (A direct bind: the program reads what the mirror would have bound.)
            if repair {
                put_texture(
                    t,
                    r[4],
                    if mirror_null_texture {
                        t.null[1]
                    } else {
                        resource
                    },
                    meta as u32,
                    0,
                );
                count(&REPAIRED);
            }
        }
        _ => said(
            &WRONG_KIND,
            format_args!(
                "{program} slot {handle:#x}: a record of kind {} (dwords {r:x?})",
                r[3] & d::KIND_MASK
            ),
        ),
    }
}

/// The arena made a slab in place of slabs of `bytes` in all (their buffers live until
/// the GPU is done with the frame: both are allocated meanwhile).
pub(crate) fn wrapped_again(bytes: u64) {
    static BYTES: AtomicU64 = AtomicU64::new(0);
    let all = BYTES.fetch_add(bytes, Relaxed) + bytes;
    WRAPPED_AGAIN_MB.store(all >> 20, Relaxed);
}

/// At a bind: what the device has allocated, the most so far (one bind in 64 looks).
pub(crate) fn look_at_allocated(host: &Host) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) % 64 == 0 {
        ALLOCATED_PEAK_MB.fetch_max(host.device.currentAllocatedSize() as u64 >> 20, Relaxed);
    }
}

/// The title's view heap as the GPU reads it: one buffer over its memory, made once and
/// kept. Not an arena slab: the arena makes a slab again when a view beside it arrives,
/// and the heap is no view of the title's (run `s1b_d1`).
pub(crate) fn heap_buffer(host: &Host, start: u64, bytes: usize) -> Option<(Buffer, u64)> {
    static HEAP_BUFFERS: Mutex<Vec<(u64, usize, Buffer, u64)>> = Mutex::new(Vec::new());
    let mut all = HEAP_BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, buffer, at)) = all.iter().find(|h| h.0 == start && h.1 == bytes) {
        return Some((buffer.clone(), *at));
    }
    const PAGE: u64 = 16 << 10;
    let lo = start & !(PAGE - 1);
    let span = ((start + bytes as u64).next_multiple_of(PAGE) - lo) as usize;
    xenora_host::services::memory::filed::ensure(1, lo as usize, span);
    // SAFETY: the title's heap of view records, which it keeps for the run; Metal maps
    // the pages itself and refuses a range it cannot.
    let buffer = unsafe {
        host.device
            .newBufferWithBytesNoCopy_length_options_deallocator(
                std::ptr::NonNull::new(lo as *mut std::ffi::c_void)?,
                span,
                super::shared_buffer_options(),
                None,
            )
    }?;
    let buffer = Shared(buffer);
    let at = buffer.gpuAddress() + (start - lo);
    count(&HEAP_BUFFERS_MADE);
    tracing::info!(
        start = format_args!("{start:#x}"),
        mb = span >> 20,
        "direct bind: the title's view heap is wrapped for the GPU"
    );
    all.push((start, bytes, buffer.clone(), at));
    Some((buffer, at))
}

// ---- stage 3: the hand-written kernels read the title's records ---------------------------

/// Whether a hand-written kernel that picks views by their index in the title's view
/// heap reads the title's own records through the root block (`direct_heap.metal`) and
/// not the host's copy of the heap, which then nobody passes over: stage 3, unless
/// `XH_GPU_DIRECT_KERNELS=0` (the kernels as before, for pairs of one binary).
pub(crate) fn kernels() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        stage3() && std::env::var("XH_GPU_DIRECT_KERNELS").map_or(true, |v| v.trim() != "0")
    })
}

/// The source such a kernel is compiled from: with [`kernels`], `direct_heap.metal`
/// before it and the define that makes the kernel take its heap through that.
pub(crate) fn kernel_source(source: &str) -> std::borrow::Cow<'_, str> {
    if kernels() {
        std::borrow::Cow::Owned(format!(
            "#define XH_DIRECT_HEAP 1\n{}\n{source}",
            include_str!("direct_heap.metal")
        ))
    } else {
        std::borrow::Cow::Borrowed(source)
    }
}

/// The root block for a kernel as a buffer of its own (the 40 bytes a direct-bind
/// program of the title is given at buffer 0: `draw.rs`), for the title's view heap of
/// `bytes` at `start`; and the three buffers the block names, which the kernel's pass
/// must name too (the heap, the page table, the texture table). Made once a heap.
pub(crate) fn root_block(host: &Host, start: u64, bytes: usize) -> Option<(Buffer, [Buffer; 3])> {
    static BLOCKS: Mutex<Vec<(u64, usize, Buffer)>> = Mutex::new(Vec::new());
    init(host);
    let t = tables()?;
    let (heap, at) = heap_buffer(host, start, bytes)?;
    let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let block = match blocks.iter().find(|b| b.0 == start && b.1 == bytes) {
        Some((_, _, block)) => block.clone(),
        None => {
            let block = Shared(
                host.device
                    .newBufferWithLength_options(64, super::shared_buffer_options())?,
            );
            let root: [u64; 5] = [
                at,
                t.pages.gpuAddress(),
                t.textures.gpuAddress(),
                page0(),
                t.null[0],
            ];
            // SAFETY: 40 bytes into a buffer of 64.
            unsafe {
                block
                    .contents()
                    .as_ptr()
                    .cast::<[u64; 5]>()
                    .write_unaligned(root)
            };
            tracing::info!(
                start = format_args!("{start:#x}"),
                "direct bind: the root block for hand-written kernels is made"
            );
            blocks.push((start, bytes, block.clone()));
            block
        }
    };
    Some((block, [heap, t.pages.clone(), t.textures.clone()]))
}

/// A hand-written kernel was given the root block.
pub(crate) fn kernel_bound() {
    count(&KERNEL_BINDS);
}

// ---- the bind without the walk (step iii) ------------------------------------------------

/// Whether the bind of a direct-bind program still looks every buffer slot up in the
/// mirror (`XH_GPU_DIRECT_WALK=1`: as steps i and ii did; for pairs of one binary).
pub(crate) fn walks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_DIRECT_WALK").is_ok_and(|v| v.trim() == "1"))
}

/// What the bind of a direct-bind program does for a view slot of its tables.
pub(crate) enum Slot {
    /// No record, or a null one: the program reads nothing there, and the bind does nothing.
    Nothing,
    /// A plain buffer view: its memory at `at`, `len` bytes; the number of its page-table
    /// entry. The bind names the page's slab to the encoder once ([`page_key`]).
    Buffer {
        at: u64,
        len: u32,
        writes: bool,
        page: u32,
    },
    /// A texture view or a typed buffer view: as before the switch (the mirror's entry,
    /// which names the texture to the encoder, orders passes, stamps its use).
    Other,
}

/// The class of the record at `handle` (a slot of the title's view heap), counted.
#[inline]
pub(crate) fn slot(handle: u64) -> Slot {
    let class = slot_quiet(handle);
    match class {
        Slot::Nothing => count(&NOTHING_SLOTS),
        Slot::Buffer { .. } => count(&BUFFER_SLOTS_BY_PAGE),
        Slot::Other => {}
    }
    class
}

/// As [`slot`], not counted.
#[inline]
pub(crate) fn slot_quiet(handle: u64) -> Slot {
    let r = record(handle);
    if r[0] != d::TAG || r[3] & d::FLAG_NULL != 0 || r[3] & d::KIND_MASK == 0 {
        return Slot::Nothing;
    }
    if r[3] & d::KIND_MASK == d::KIND_BUFFER && r[3] >> d::FORMAT_SHIFT & 255 == 0 {
        return Slot::Buffer {
            at: u64::from(r[4]) | u64::from(r[5] & 0xffff) << 32,
            len: r[6],
            writes: r[3] & d::FLAG_WRITES != 0,
            page: r[7],
        };
    }
    Slot::Other
}

/// The key under which an encoder remembers that it has named the slab of a page (apart
/// from the keys of buffers and textures, which are addresses, and of heaps).
#[inline]
pub(crate) fn page_key(page: u32, writes: bool) -> usize {
    1 << 61 | (page as usize) << 1 | usize::from(writes)
}

/// Entry `id` of the texture table as it is: the texture, the least level's bits, the flags.
fn texture_entry(t: &Tables, id: u32) -> (u64, u32, u32) {
    let id = id.min(d::TEXTURE_IDS - 1);
    // SAFETY: inside the table.
    unsafe {
        let e = t
            .textures
            .contents()
            .as_ptr()
            .cast::<u8>()
            .add((id * d::TEXTURE_ENTRY_BYTES) as usize);
        (
            e.cast::<u64>().read_unaligned(),
            e.add(8).cast::<u32>().read_unaligned(),
            e.add(12).cast::<u32>().read_unaligned(),
        )
    }
}

/// At the bind of a direct-bind program, for a texture or typed-buffer slot the walk has
/// just looked at: the mirror's entry for the slot is current, and the texture table is
/// put right for the record's id where it does not say the same (an entry published for
/// another record than the slot held, [`mirror_wrote`]). Until textures are published
/// where they are made.
#[inline]
pub(crate) fn repair(handle: u64, entry: [u64; 3]) {
    let Some(t) = tables() else { return };
    let r = record(handle);
    if r[0] != d::TAG || r[3] & d::FLAG_NULL != 0 {
        return;
    }
    let [_, resource, meta] = entry;
    match r[3] & d::KIND_MASK {
        d::KIND_TEXTURE => {
            let want = if resource == 0 { t.null[1] } else { resource };
            let (have, least, _) = texture_entry(t, r[4]);
            if have != want || (resource != 0 && least != meta as u32) {
                put_texture(t, r[4], want, meta as u32, 0);
                count(&REPAIRED);
            }
        }
        d::KIND_BUFFER if r[3] >> d::FORMAT_SHIFT & 255 != 0 && resource != 0 => {
            let first = (meta >> 32) as u32 & 255;
            let (have, _, flags) = texture_entry(t, r[5] >> 16);
            if have != resource || flags & 255 != first {
                put_texture(t, r[5] >> 16, resource, 0, first);
                count(&REPAIRED);
            }
        }
        _ => {}
    }
}

/// A page's slab was named to an encoder; `gpu`: where the arena says the view at `at`
/// is for the GPU. With the check on: compared with what the page table says.
pub(crate) fn page_named(program: &str, handle: u64, at: u64, page: u32, gpu: u64) {
    count(&PAGES_NAMED);
    if !checking() {
        return;
    }
    let Some(t) = tables() else { return };
    count(&CHECK_SLOTS);
    let entry = page_slot(t, u64::from(page)).load(Relaxed);
    if entry == 0 {
        said(
            &WRONG_BUFFER_UNPUBLISHED,
            format_args!(
                "{program} slot {handle:#x}: the arena has the view at {at:#x} at {gpu:#x}, the record's page (entry {page}) is not published"
            ),
        );
    } else if entry.wrapping_add(at & 0xffff) != gpu {
        said(
            &WRONG_BUFFER_ADDRESS,
            format_args!(
                "{program} slot {handle:#x}: the arena has the view at {at:#x} at {gpu:#x}, the page table resolves it to {:#x}",
                entry.wrapping_add(at & 0xffff)
            ),
        );
    } else {
        count(&CHECK_OK);
    }
}

/// A buffer view's memory that Metal does not wrap (the old binding copies it for the
/// command buffer; a direct-bind program reads its page, which nothing publishes).
pub(crate) fn not_wrapped(program: &str, handle: u64, at: u64, len: u32) {
    let n = BUFFER_NOT_WRAPPED.fetch_add(1, Relaxed);
    if n < 16 || (n + 1).is_power_of_two() {
        tracing::warn!(
            n = n + 1,
            program,
            slot = format_args!("{handle:#x}"),
            at = format_args!("{at:#x}"),
            len,
            "direct bind: a buffer view whose memory the arena does not serve: the program reads nothing there"
        );
    }
}

/// A program was bound as a direct-bind one.
pub(crate) fn bound() {
    count(&DIRECT_BINDS);
}

/// A compute bind was checked.
pub(crate) fn checked_bind() {
    count(&CHECK_BINDS);
}

// ---- stage 3: a table slot's stride word, written at the bind -------------------------------

/// Whether the bind of a stage-3 program that reads stride words writes them for the
/// typed views of its tables ([`stride_at_bind`]); `XH_GPU_DIRECT_TABLE_STRIDES=0`: not
/// (as before, for pairs of one binary).
pub(crate) fn table_strides() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_DIRECT_TABLE_STRIDES").map_or(true, |v| v.trim() != "0")
    })
}

/// Stage 3, at the bind of a program that reads the side buffer of stride words: the word
/// of the table slot at `handle`, which holds a typed buffer view, is written from the
/// slot's record.
///
/// [`slots_written`] writes a slot's word when the HOST writes the slot. A draw's or
/// dispatch's table is not written by the host: the title copies each record into it
/// with its own 32-byte move ([`Pins`]; `bind2/G1/REPORT.md` 2.4), so the word of a table
/// slot stayed what it was when the mirror was made: 0. The old binding and stages 1 and
/// 2 never showed it, because their bind syncs the mirror's entry of every table slot
/// and with it the word. A translated program takes a typed view's integer and signed
/// flags from that word (`lower.rs` `integer_view`, for views of its tables too), and
/// with 0 there its 16-bit loads and stores convert values where the console moves bits:
/// the title's face network (`CS_*Operation`: 16-bit integer views holding halves) came
/// out as noise near zero, and faces did not move (runs `rb_pa`, `fa_3`; with the old
/// binding `fa_1` and with `all,check` `fa_2` they do).
pub(crate) fn stride_at_bind(handle: u64) -> Option<(u32, u32)> {
    // (Every kind of slot: a slot that held a typed view of an integer format for one
    // dispatch holds a plain buffer, a constant buffer or a texture for the next user
    // of the title's ring, and a word left from the first is a state neither the old
    // binding nor stage 3 before this ever had. Run `fa_4`, which rewrote typed slots
    // only: a black slab across the street at 86 to 89 s that `fa_1`, `fa_2` and `fa_3`
    // do not have.)
    let r = record(handle);
    let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let heap = heaps.iter().find(|h| (h.start..h.end).contains(&handle))?;
    let words = heap.strides.load(Relaxed);
    let slot = ((handle - heap.start) / u64::from(d::RECORD_BYTES)) as usize;
    if words == 0 || slot >= victory_shader::emit::SLOT_STRIDES_COUNT as usize {
        return None;
    }
    let word = stride_of(&r);
    // SAFETY: inside the mirror's side buffer of stride words, which is kept
    // ([`heap_strides`]). (Read first: a word that is right already dirties nothing.)
    unsafe {
        let at = (words as *mut u32).add(slot);
        let old = at.read_unaligned();
        if old == word {
            return None;
        }
        at.write_unaligned(word);
        count(&TABLE_STRIDES_WRITTEN);
        Some((old, word))
    }
}

/// [`stride_at_bind`] took integer flags off a slot that `program` reads as something
/// else: the word was left from the slot's earlier typed view. Counted, and logged at
/// the powers of two of each program's count.
pub(crate) fn stride_left_over(
    program: &str,
    what: std::fmt::Arguments<'_>,
    handle: u64,
    old: u32,
    new: u32,
) {
    static SEEN: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
    count(&TABLE_STRIDES_LEFT_OVER);
    let n = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let n = seen
            .get_or_insert_with(HashMap::new)
            .entry(program.to_string())
            .or_insert(0);
        *n += 1;
        *n
    };
    if n.is_power_of_two() {
        tracing::warn!(
            "direct bind stride left over: {program} {what} slot {handle:#x}: the side buffer had {old:#x}, the record says {new:#x} (dwords {:x?}) n={n} frame={}",
            record(handle),
            frame_now()
        );
    }
}

// ---- the audit (XH_GPU_DIRECT_AUDIT) ------------------------------------------------------

/// `XH_GPU_DIRECT_AUDIT=<hash>[,<hash>...]`: at every bind of these programs as direct-bind
/// ones, each view slot of their tables is looked at as the program will read it, and
/// what does not agree is counted and said (the first of each kind a program, then at
/// powers of two): the stride word of the slot in the side buffer against the record's
/// (a program reads the integer and signed flags of a typed view there); a typed buffer
/// view's id against the texture table (null: nothing published) and against where the
/// ids' mirror has the view; a plain buffer's page against the page table. Unset: one
/// boolean test a bind.
pub(crate) fn audited(program: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let list: Vec<String> = std::env::var("XH_GPU_DIRECT_AUDIT").map(|v| v.split(',').map(|h| h.trim().to_owned()).filter(|h| !h.is_empty()).collect()).unwrap_or_default();
        if !list.is_empty() {
            tracing::warn!(programs = ?list, "XH_GPU_DIRECT_AUDIT: the view slots of these programs' tables are audited at every direct bind");
        }
        list
    });
    !list.is_empty() && list.iter().any(|h| h == program)
}

/// One slot of an audited program's table (`what`: the table's root slot, the entry's
/// offset in dwords and its kind); `ids_entry`: what the ids' mirror holds for the id
/// the record names (stage 3, once it is live).
pub(crate) fn audit_slot(
    program: &str,
    what: std::fmt::Arguments<'_>,
    handle: u64,
    ids_entry: Option<[u64; 3]>,
) {
    static SEEN: Mutex<Option<HashMap<(String, &'static str), u64>>> = Mutex::new(None);
    let Some(t) = tables() else { return };
    let r = record(handle);
    let mut found: Vec<(&'static str, String)> = Vec::new();
    // The stride word a program reads for the slot.
    let heap = {
        let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps
            .iter()
            .find(|h| (h.start..h.end).contains(&handle))
            .cloned()
    };
    let side = heap.as_ref().and_then(|h| {
        let words = h.strides.load(Relaxed);
        let slot = ((handle - h.start) / u64::from(d::RECORD_BYTES)) as usize;
        // SAFETY: inside the side buffer (`SLOT_STRIDES_COUNT` dwords), which is kept.
        (words != 0 && slot < victory_shader::emit::SLOT_STRIDES_COUNT as usize)
            .then(|| unsafe { (words as *const u32).add(slot).read_unaligned() })
    });
    let own = stride_of(&r);
    match side {
        Some(word) if word != own => found.push((
            "stride-word",
            format!("the side buffer has {word:#x}, the record says {own:#x}"),
        )),
        None => found.push((
            "no-side-buffer",
            "the heap has no side buffer of stride words".to_owned(),
        )),
        _ => {}
    }
    if r[0] != d::TAG {
        found.push(("no-record", "no record of the host's".to_owned()));
    } else if r[3] & d::FLAG_NULL != 0 || r[3] & d::KIND_MASK == 0 {
        found.push(("null", "a null record".to_owned()));
    } else if r[3] & d::KIND_MASK == d::KIND_BUFFER {
        let at = u64::from(r[4]) | u64::from(r[5] & 0xffff) << 32;
        let page = page_slot(t, u64::from(r[7])).load(Relaxed);
        let resolved = page.wrapping_add(at & 0xffff);
        if page == 0 {
            found.push((
                "page-unpublished",
                format!(
                    "the page of {at:#x} + {} (entry {}) is not published",
                    r[6], r[7]
                ),
            ));
        }
        if r[3] >> d::FORMAT_SHIFT & 255 != 0 {
            let id = r[5] >> 16;
            let (resource, _, flags) = texture_entry(t, id);
            if id == 0 {
                found.push(("typed-no-id", "a typed view without an id".to_owned()));
            } else if resource == 0 || resource == t.null[1] {
                found.push(("typed-null", format!("typed id {id}: the texture table holds the null texture (ids' mirror: {ids_entry:x?})")));
            } else if let Some([gpu, mirrored, meta]) = ids_entry {
                if mirrored != resource {
                    found.push(("typed-other-object", format!("typed id {id}: the texture table holds {resource:#x}, the ids' mirror {mirrored:#x}")));
                } else if page != 0 && gpu != resolved {
                    found.push(("typed-apart", format!("typed id {id}: the ids' mirror has the view at {gpu:#x}, the page table resolves {at:#x} to {resolved:#x} (another Metal buffer than plain views of this memory read)")));
                } else if flags & 255 != (meta >> 32) as u32 & 255 {
                    found.push((
                        "typed-first",
                        format!(
                            "typed id {id}: first element {} in the table, {} in the ids' mirror",
                            flags & 255,
                            (meta >> 32) as u32 & 255
                        ),
                    ));
                }
            }
        }
    }
    if r[0] == d::TAG && r[3] & d::FLAG_NULL == 0 && r[3] & d::KIND_MASK == d::KIND_TEXTURE {
        // A texture view: what the texture table holds for the record's id is what the
        // program samples.
        let id = id_of(&r);
        let (resource, _, _) = texture_entry(t, id);
        if id == 0 {
            found.push(("texture-no-id", "a texture view without an id".to_owned()));
        } else if resource == 0 || resource == t.null[0] || resource == t.null[1] {
            found.push(("texture-null", format!("texture id {id}: the texture table holds the null texture (ids' mirror: {ids_entry:x?})")));
        } else if let Some([_, mirrored, _]) = ids_entry
            && mirrored != resource
        {
            found.push(("texture-other-object", format!("texture id {id}: the texture table holds {resource:#x}, the ids' mirror {mirrored:#x}")));
        } else if ids_entry.is_none() {
            found.push(("texture-not-mirrored", format!("texture id {id}: the texture table holds {resource:#x}, the ids' mirror has no entry")));
        }
    }
    if found.is_empty() {
        found.push(("ok", String::new()));
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(HashMap::new);
    for (kind, text) in found {
        let n = seen.entry((program.to_owned(), kind)).or_insert(0);
        *n += 1;
        if kind != "ok" && n.is_power_of_two() {
            tracing::warn!(
                n = *n,
                frame = frame_now(),
                "direct bind audit: {program} {what} slot {handle:#x}: {kind}: {text} (dwords {r:x?})"
            );
        } else if kind == "ok" && n.is_power_of_two() && *n >= 1024 {
            tracing::info!(
                n = *n,
                frame = frame_now(),
                "direct bind audit: {program}: slots that agree so far"
            );
        }
    }
}

// ---- stage 3: textures and typed buffers published by id -----------------------------------
//
// The ids have a heap of their own: 131,072 view records of 32 bytes in host memory, of
// which record `id` holds the three words of a title record that names the view (the
// tag and the record's two host words). `heaps::of_ids` mirrors that heap as it mirrors a
// heap of the title's: every mechanism the mirror has for a view's texture (made within
// the budget, held resident, held back until its residency is committed, its least
// level, stand-ins, lazy unordered views, eviction, the frame's look at kept textures)
// then works per view and not per slot of the title's heap, and what it writes for
// entry `id` is entry `id` of the texture table ([`id_wrote`]), with no slot between.

/// The ids' heap: its address and its count of records.
pub(crate) fn id_heap() -> (u64, u32) {
    static HEAP: OnceLock<usize> = OnceLock::new();
    let start = *HEAP.get_or_init(|| zeroed_atomics(d::TEXTURE_IDS as usize * 8).as_ptr() as usize);
    (start as u64, d::TEXTURE_IDS)
}

/// The record of `id` in the ids' heap holds `words` from now on (a view's tag and two
/// host words; zeros: the id names no view any more).
///
/// Zeros are noted for the ids' mirror at once, as a write of the title's is: the mirror
/// lets go of what it keeps for the id. A view's words are NOT noted here: the view is
/// only being made, and the mirror is told when a persistent slot comes to hold a
/// record that names the id ([`slots_written`], [`eager`]); until then, and for ever if
/// none does, the bind of a draw that reads the view makes it.
fn shadow_set(id: u32, words: [u32; 3]) {
    if !stage3() || id < 8 || id >= d::TEXTURE_IDS {
        return;
    }
    let handle = id_heap().0 + u64::from(id) * u64::from(d::RECORD_BYTES);
    // SAFETY: a record of the ids' heap.
    if unsafe { (handle as *const [u32; 3]).read_unaligned() } == words {
        return;
    }
    count(&SHADOW_RECORDS);
    settle(id, None);
    let state = id_state();
    if words == [0; 3] {
        state.dirty[id as usize].store(false, Relaxed);
        // SAFETY: as above; single stores, read by the mirror's passes.
        super::heaps::written_by(handle, 1, || unsafe {
            (handle as *mut [u32; 3]).write_unaligned(words)
        });
    } else {
        // SAFETY: as above.
        unsafe { (handle as *mut [u32; 3]).write_unaligned(words) };
        state.dirty[id as usize].store(true, Relaxed);
    }
}

/// For each id: 1 once the mirror of the ids' heap has said that a bind has nothing to
/// do for it (a texture the title fills, read only, resident in the mirror's set and
/// its entry written); 0: a bind that reads it asks the mirror (a texture the host
/// writes or a pass must be ordered after, a view not made yet, a typed buffer).
fn settled() -> &'static [AtomicU32] {
    static SETTLED: OnceLock<usize> = OnceLock::new();
    let p = *SETTLED.get_or_init(|| zeroed_atomics(d::TEXTURE_IDS as usize).as_ptr() as usize);
    // SAFETY: that many counters, never freed.
    unsafe { std::slice::from_raw_parts(p as *const AtomicU32, d::TEXTURE_IDS as usize) }
}

/// What [`settled`] holds for an id settled in frame `frame`: never 0.
#[inline]
fn settled_mark(frame: u32) -> u32 {
    1 << 31 | frame & 0x7fff_ffff
}

/// See [`settled`]. `Some(frame)`: a bind has nothing more to do for the id IN THIS
/// FRAME. In the next frame a bind asks once more, and the mirror looks at the texture
/// as the bind of a draw always did: once a frame, uploading it again if the title
/// wrote it. Settled for good, as this was first written, a video's planes, which the
/// title writes in every frame, were looked at only by the frame's look at kept
/// textures, every twelfth frame: green frames in run `s3_cell2`, and the user saw the
/// logo video jump back and forth. `None`: a bind asks.
///
/// The mark does NOT stand on `textures::STALED` (the count of title-filled textures
/// the runtime's file reads wrote behind the title's back), as it first did and as the
/// old binding's memo does: that count is of ALL textures and moves about 72 times a
/// frame while the world streams, so every move sent every drawn view (some 32 thousand)
/// back to the mirror: 65 % of all texture slots in run `s3_walk2` (48.7 million asks).
/// A texture the runtime fills in the middle of a frame is therefore uploaded at its
/// first bind of the NEXT frame, not at its next bind of this one. What that delays by
/// a frame is a streamed level's arrival; the title's own writes (a video's planes) are
/// found by the look itself and were once a frame before too.
#[inline]
pub(crate) fn settle(id: u32, done: Option<u32>) {
    if let Some(s) = settled().get(id as usize) {
        let done = done.map_or(0, settled_mark);
        if s.load(Relaxed) != done {
            s.store(done, Relaxed);
        }
    }
}

/// What [`settled`] holds for an id whose use was named in the encoder `serial`.
#[inline]
fn named_mark(serial: u32) -> u32 {
    1 << 30 | serial & 0x3fff_ffff
}

/// A number for an encoder that no other encoder of the run has ([`settle_named`]).
pub(crate) fn encoder_serial() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    NEXT.fetch_add(1, Relaxed) & 0x3fff_ffff
}

/// The view `id` is not settled for the frame, but all a bind does for it is name what
/// it reads for the encoder (a typed buffer view's texture-buffer object, a texture
/// the host writes that is only read here, nothing at all for a view not made yet),
/// and the bind of encoder `serial` has just done that: the next binds IN THAT ENCODER
/// have nothing to do for it. (Run `s3_k1`: half of all texture slots were such views,
/// asked about at every bind: 23.1 of 46.1 million; the Phase I census has 5,190 typed
/// entries a frame.) Written over by [`settle`] when the id's entry is written again.
#[inline]
pub(crate) fn settle_named(id: u32, frame: u32, serial: u32) {
    if let Some(s) = settled().get(id as usize) {
        let was = s.load(Relaxed);
        if was != settled_mark(frame) && was != named_mark(serial) {
            s.store(named_mark(serial), Relaxed);
        }
    }
}

/// Whether a bind of frame `frame`, in the encoder `serial`, that reads the view `id`
/// must ask the ids' mirror about it.
#[inline]
pub(crate) fn attention(id: u32, frame: u32, serial: u32) -> bool {
    count(&TEXTURE_SLOTS);
    let was = settled().get(id as usize).map_or(0, |s| s.load(Relaxed));
    let needed = was != settled_mark(frame) && was != named_mark(serial);
    if needed {
        // (Apart: views with no mark, which ask at every bind; views settled in an
        // earlier frame, which ask once a frame; views named in another encoder,
        // which ask once an encoder.)
        count(if was == 0 {
            &TEXTURE_SLOTS_UNSETTLED
        } else if was >> 31 != 0 {
            &TEXTURE_SLOTS_ATTENTION
        } else {
            &TEXTURE_SLOTS_ENCODER
        });
    }
    needed
}

/// The mirror of the ids' heap wrote `entry` for `id`: entry `id` of the texture table.
pub(crate) fn id_wrote(id: u32, entry: [u64; 3]) {
    let Some(t) = tables() else { return };
    settle(id, None);
    let [_, resource, meta] = entry;
    if resource == 0 || resource == t.null[1] {
        put_texture(t, id, t.null[1], 0, 0);
        count(&IDS_NULLED);
        flips::nulled(id);
    } else if id < d::TYPED_IDS {
        put_texture(t, id, resource, 0, (meta >> 32) as u32 & 255);
        count(&TYPED_PUBLISHED);
        flips::filled(id);
    } else {
        put_texture(t, id, resource, meta as u32, 0);
        count(&TEXTURES_PUBLISHED);
        flips::filled(id);
    }
}

/// The flip collector (always on, a few atomics per entry write): an id whose entry was
/// written null and then filled again for the SAME view within [`flips::WINDOW`] frames is
/// a texture that read the null texture (black) for those frames and came back: the
/// black-and-back the user sees. Counted apart when the null came from
/// `heaps::unkeep_inactive_ids` (`ids_flipped_after_unkeep`); `ids_flip_frames` is the sum
/// of the frames spent null, `ids_flipped_distinct` the ids that flipped at least once,
/// `ids_refilled_late` fills more than the window after their null.
pub(crate) mod flips {
    use super::*;
    use std::cell::Cell;

    pub(crate) const WINDOW: u32 = 16;
    const BY_UNKEEP: u32 = 1 << 31;

    thread_local! {
        static UNKEEPING: Cell<bool> = const { Cell::new(false) };
    }

    fn per_id(which: usize) -> &'static [AtomicU32] {
        static AT: [OnceLock<usize>; 2] = [OnceLock::new(), OnceLock::new()];
        let p =
            *AT[which].get_or_init(|| zeroed_atomics(d::TEXTURE_IDS as usize).as_ptr() as usize);
        // SAFETY: that many counters, never freed.
        unsafe { std::slice::from_raw_parts(p as *const AtomicU32, d::TEXTURE_IDS as usize) }
    }

    /// `heaps::unkeep_inactive_ids` is writing nulls on this thread (`true`) or done.
    pub(crate) fn unkeeping(on: bool) {
        UNKEEPING.with(|u| u.set(on));
    }

    pub(super) fn forget(id: u32) {
        if let Some(s) = per_id(0).get(id as usize) {
            s.store(0, Relaxed);
        }
    }

    pub(super) fn nulled(id: u32) {
        let Some(s) = per_id(0).get(id as usize) else {
            return;
        };
        // (The first null of a run of them is what the frames are counted from.)
        if s.load(Relaxed) == 0 {
            let by = if UNKEEPING.with(Cell::get) {
                BY_UNKEEP
            } else {
                0
            };
            s.store((frame_now().saturating_add(1) & !BY_UNKEEP) | by, Relaxed);
        }
    }

    pub(super) fn filled(id: u32) {
        let Some(s) = per_id(0).get(id as usize) else {
            return;
        };
        let was = s.swap(0, Relaxed);
        if was == 0 {
            return;
        }
        let gap = frame_now()
            .saturating_add(1)
            .saturating_sub(was & !BY_UNKEEP);
        if gap > WINDOW {
            count(&IDS_REFILLED_LATE);
            return;
        }
        count(&IDS_FLIPPED);
        if was & BY_UNKEEP != 0 {
            count(&IDS_FLIPPED_AFTER_UNKEEP);
        }
        IDS_FLIP_FRAMES.fetch_add(u64::from(gap), Relaxed);
        if per_id(1)[id as usize].fetch_add(1, Relaxed) == 0 {
            count(&IDS_FLIPPED_DISTINCT);
        }
    }
}

/// The id of the view the record at `handle` names, if it is a texture view or a typed
/// buffer view: what a stage 3 bind does anything for. A plain buffer view, a null one
/// and a slot without a record: `None`.
#[inline]
pub(crate) fn texture_slot(handle: u64) -> Option<u32> {
    let id = id_of(&record(handle));
    (id != 0).then_some(id)
}

/// A slot of the title's view heap (`count` slots from `start`) that holds no record: a
/// program that reads it reads nothing (the slot the empty-BVH stand-in gives programs
/// that read title memory by address). Searched from the end; kept and looked at again
/// with one read.
pub(crate) fn null_record_slot(start: u64, count: u32) -> u32 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let empty =
        |slot: u32| record(start + u64::from(slot) * u64::from(d::RECORD_BYTES))[0] != d::TAG;
    let last = LAST.load(Relaxed);
    if last >> 24 == start >> 4
        && ((last & 0xff_ffff) as u32) < count
        && empty((last & 0xff_ffff) as u32)
    {
        return (last & 0xff_ffff) as u32;
    }
    let slot = (0..count).rev().find(|&slot| empty(slot)).unwrap_or(0);
    LAST.store((start >> 4) << 24 | u64::from(slot & 0xff_ffff), Relaxed);
    slot
}

/// A root view's slab was held resident for the submission (stage 3).
pub(crate) fn root_slab_held() {
    count(&ROOT_SLABS_HELD);
}

/// Whether `handle` is a record of the ids' own heap.
pub(crate) fn in_id_heap(handle: u64) -> bool {
    let (start, count) = id_heap();
    (start..start + u64::from(count) * u64::from(d::RECORD_BYTES)).contains(&handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_null_filled_again_is_a_flip_and_a_new_view_is_not() {
        // (Ids high up, which no other test names; the counters are the run's, so deltas.)
        let (a, b, c) = (d::TEXTURE_IDS - 3, d::TEXTURE_IDS - 2, d::TEXTURE_IDS - 1);
        let flipped = IDS_FLIPPED.load(Relaxed);
        let by_unkeep = IDS_FLIPPED_AFTER_UNKEEP.load(Relaxed);
        let distinct = IDS_FLIPPED_DISTINCT.load(Relaxed);
        // Nulled by the unkeep, filled again: one flip, after the unkeep.
        flips::unkeeping(true);
        flips::nulled(a);
        flips::unkeeping(false);
        flips::filled(a);
        // Nulled elsewhere twice (one run of nulls), filled twice: one flip, and a fill
        // with no null before it is nothing.
        flips::nulled(b);
        flips::nulled(b);
        flips::filled(b);
        flips::filled(b);
        // Nulled, then the id given to another view: its fill is not a flip.
        flips::nulled(c);
        flips::forget(c);
        flips::filled(c);
        assert_eq!(IDS_FLIPPED.load(Relaxed) - flipped, 2);
        assert_eq!(IDS_FLIPPED_AFTER_UNKEEP.load(Relaxed) - by_unkeep, 1);
        assert_eq!(IDS_FLIPPED_DISTINCT.load(Relaxed) - distinct, 2);
    }

    #[test]
    fn freed_persistent_slot_drops_eager_and_slot_counts_immediately() {
        let mut backing = vec![0u32; 8 * 4];
        let start = backing.as_mut_ptr() as u64;
        // Slot 0: texture view record naming id 70_000.
        let test_id: u32 = 70_000;
        backing[0] = d::TAG;
        backing[3] = d::KIND_TEXTURE;
        backing[4] = test_id;
        let pages = zeroed_atomics(4);
        let heap = HeapSlots {
            start,
            end: start + 4 * u64::from(d::RECORD_BYTES),
            ids: (0..4).map(|_| AtomicU32::new(0)).collect(),
            pages,
            strides: AtomicUsize::new(0),
            eager_end: AtomicU64::new(3), // persistent_slots = 2
            eager_tries: AtomicU32::new(0),
            swept: AtomicU32::new(0),
        };
        let state = id_state();
        let base_eager = state.eager_slots[test_id as usize].load(Relaxed);
        let base_slots = state.slots[test_id as usize].load(Relaxed);

        // Simulate persistent slot 0 holding `test_id | SLOT_EAGER` and staging slot 3 holding `test_id`.
        heap.ids[0].store(test_id | SLOT_EAGER, Relaxed);
        heap.ids[3].store(test_id, Relaxed);
        state.eager_slots[test_id as usize].fetch_add(1, Relaxed);
        state.slots[test_id as usize].fetch_add(2, Relaxed);
        backing[3 * 8] = d::TAG;
        backing[3 * 8 + 3] = d::KIND_TEXTURE;
        backing[3 * 8 + 4] = test_id;

        assert_eq!(
            state.eager_slots[test_id as usize].load(Relaxed),
            base_eager + 1
        );
        assert_eq!(state.slots[test_id as usize].load(Relaxed), base_slots + 2);

        // Title frees persistent slot 0 by writing free-list link over dword 0.
        backing[0] = 0x0000_0010;
        sweep_heap_range(&heap, 0, 2, 100);

        // Persistent eager count drops immediately to base, while staging slot 3 still counts 1 non-eager slot.
        assert_eq!(
            state.eager_slots[test_id as usize].load(Relaxed),
            base_eager
        );
        assert_eq!(state.slots[test_id as usize].load(Relaxed), base_slots + 1);
        assert_eq!(heap.ids[0].load(Relaxed), 0);

        // Free staging slot 3 as well; total slot count returns to base and `freed` records `test_id`.
        backing[3 * 8] = 0;
        sweep_heap_range(&heap, 2, 4, 101);
        assert_eq!(state.slots[test_id as usize].load(Relaxed), base_slots);
        state
            .freed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&(id, _)| id != test_id);
    }

    #[test]
    fn collect_initial_notes_drops_expired_front_end_views_and_keeps_live_slots() {
        let va_base = 0x70_1234_0000u64;
        let page = d::page_entry(va_base, page0());
        let mut backing = vec![0u32; 8 * 2];
        // Slot 0 currently holds a live 256-byte CBV at `va_base + 0x100`.
        let live_at = va_base + 0x100;
        backing[0] = d::TAG;
        backing[3] = d::KIND_BUFFER;
        backing[4] = live_at as u32;
        backing[5] = (live_at >> 32) as u32 & 0xffff;
        backing[6] = 256;
        backing[7] = page as u32;

        let pages = zeroed_atomics(2);
        pages[0].store(page as u32 + 1, Relaxed);
        let heap = Arc::new(HeapSlots {
            start: backing.as_mut_ptr() as u64,
            end: backing.as_mut_ptr() as u64 + 2 * u64::from(d::RECORD_BYTES),
            ids: (0..2).map(|_| AtomicU32::new(0)).collect(),
            pages,
            strides: AtomicUsize::new(0),
            eager_end: AtomicU64::new(3),
            eager_tries: AtomicU32::new(0),
            swept: AtomicU32::new(0),
        });

        // Expired 20 MiB view from frame 10 is ignored; recent staging view from frame 98 and live slot 0 are kept.
        let recent_at = va_base + 0x800;
        let recent = vec![(10, va_base, 20 << 20), (98, recent_at, 512)];
        let notes = collect_initial_notes(&[heap], recent, 100);
        assert_eq!(notes, vec![(recent_at, 512), (live_at, 256)]);
    }
}
