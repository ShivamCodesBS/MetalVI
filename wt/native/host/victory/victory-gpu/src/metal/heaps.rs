//! The title's descriptor heaps as the converter's shaders read them.
//!
//! A translated shader reads its views and samplers from two Metal buffers,
//! the CBV/SRV/UAV heap and the sampler heap: arrays of 24-byte entries
//! (`IRDescriptorTableEntry`: a GPU address, a texture id, metadata),
//! indexed by the title's own descriptor index (`xenora_shader_metal`'s
//! notes). A [`Mirror`] is that buffer for one title heap, with entry `i`
//! made from the record the title wrote at descriptor `i`
//! (`crate::descriptor::view`).
//!
//! Nothing tells this backend when the title writes a descriptor (it
//! copies them as bytes too), so entries are made **when a draw is about
//! to read them**: [`Mirror::sync`] for one slot (what the draw's tables
//! name), [`Mirror::sync_buffers`] for every buffer view of the heap (for
//! shaders that pick buffers by an index they compute: more than half of
//! the title's mesh programs). A slot whose record is unchanged keeps its
//! entry.
//!
//! A buffer entry is a GPU address inside a Metal buffer over the title's
//! memory, and those live for one submission ([`super::buffers`]). The
//! mirror keeps the buffers its entries point into (`Piece`s, mostly two
//! megabytes of title memory each) and, when one is made again, moves
//! every entry in it by the difference: at the first read through a table
//! in a submission, and once a frame for the whole heap.
//!
//! What an entry points at stays alive while the entry does: a texture
//! view, a sampler state, the piece of title memory. So an entry no draw
//! refreshed is stale, never dangling; and a slot without a view points at
//! zeros (`Nulls`).
//!
//! A typed buffer view also gets the texture-buffer view of the same
//! bytes that the converter's typed loads and stores read, where Metal
//! can make one (a format it has, at an offset it can begin at); without
//! one such loads read nothing.
//! shortcut: unordered access to depth textures and to textures placed in
//! memory, and views in formats Metal cannot view a texture in, stay null.
//! shortcut: textures picked from the heap by a computed index are only
//! there if a table named their slot before (or [`Mirror::sync_buffers`]
//! found their host texture already made).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBuffer, MTLDevice, MTLPixelFormat, MTLResourceOptions, MTLSamplerState, MTLTexture,
    MTLTextureSwizzle, MTLTextureSwizzleChannels, MTLTextureType,
};

use super::buffers::Views;
use super::format::{self, Class};
use super::sampler::{self, Sampler};
use super::textures::{self, HostTexture};
use super::{Buffer, Host, Shared, Texture};
use crate::descriptor::View;
use crate::object::This;

/// A hasher for keys that are numbers of the backend's own (addresses of
/// Metal objects, slot numbers): the standard one, made to withstand keys
/// chosen by an adversary, took a third of the backend's time on the
/// thread that runs the title's lists (XH_SAMPLE: `hash_one`, `Sip13Rounds`).
#[derive(Default, Clone, Copy)]
pub(crate) struct IdHasher(u64);

impl std::hash::Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(29);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

pub(crate) type IdSet = std::collections::HashSet<usize, std::hash::BuildHasherDefault<IdHasher>>;
type IdMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<IdHasher>>;

/// Bytes of a descriptor table entry.
pub(crate) const ENTRY: usize = 24;

/// What a draw must make resident for a slot it reads.
#[derive(Clone)]
pub(crate) enum Use {
    Texture(Texture, bool),
    /// A compute UAV write to a `DXGI_FORMAT_R16_TYPELESS` (`Depth16Unorm`) texture's
    /// lazy `R16Uint`/`R16Unorm` twin; must be flushed into the backing `Depth16Unorm`
    /// slices once the compute encoder ends.
    DepthTwinUav(Arc<HostTexture>, Texture),
    /// A read-only title-filled texture already resident in this heap's
    /// queue-level `MTLResidencySet` (skips per-call `useResource` and `Retained::clone`).
    ResidentTexture,
    Buffer(Buffer, bool),
    /// A read-only buffer already resident in the arena's queue-level `MTLResidencySet`.
    ArenaBuffer,
    /// A buffer and the texture-buffer view of it.
    Typed(Buffer, Texture, bool),
    /// A texture-buffer view whose backing buffer is already arena-resident.
    ArenaTyped(Texture, bool),
}

/// What a slot let go of, kept alive until every command buffer that could have
/// read it has completed on the GPU (`done_through() >= barrier_serial`), with
/// a frame-based safety cap in case the GPU hangs. Holds `Kept::Texture` and
/// `Kept::Typed` (`MTLTextureTypeTextureBuffer` views whose parent pool buffer
/// remains alive) so Metal never dereferences a freed view under `MTLResidencySet`.
static GRAVEYARD: Mutex<std::collections::VecDeque<(u64, u64, Kept)>> =
    Mutex::new(std::collections::VecDeque::new());

fn bury(kept: Option<Kept>) {
    // (Nothing to keep: the lock is not taken for it, once a record made.)
    if kept.is_none() {
        return;
    }
    let (done, _, barrier, _) = super::exec::in_flight::snapshot();
    let frame = super::stats::C.frames.load(Relaxed);
    let mut dropped = Vec::new();
    {
        let mut graves = GRAVEYARD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(kept) = kept {
            graves.push_back((barrier, frame, kept));
        }
        let max_wait = defer_frames();
        while graves
            .front()
            .is_some_and(|(until, at, _)| done >= *until || at.saturating_add(max_wait) <= frame)
        {
            if let Some((until, _, old)) = graves.pop_front() {
                // (`XH_GPU_RETIRE_CHECK`: let go on the frame cap, its command
                // buffers not finished.)
                if done < until && super::exec::retire::check_on() {
                    super::exec::retire::violation(
                        "heaps: a kept view let go on the frame cap under unfinished command buffers",
                        until,
                        done,
                    );
                }
                dropped.push(old);
            }
        }
    }
    drop(dropped);
}

/// Drops any buried `Kept` entries whose GPU command-buffer barrier has completed,
/// reclaiming evicted `HostTexture`s and overwritten typed-buffer views promptly.
fn drain_graveyard(done: u64, frame: u64) {
    let mut dropped = Vec::new();
    {
        let mut graves = GRAVEYARD.lock().unwrap_or_else(|e| e.into_inner());
        let max_wait = defer_frames();
        while graves
            .front()
            .is_some_and(|(until, at, _)| done >= *until || at.saturating_add(max_wait) <= frame)
        {
            if let Some((until, _, old)) = graves.pop_front() {
                // (`XH_GPU_RETIRE_CHECK`: let go on the frame cap, its command
                // buffers not finished.)
                if done < until && super::exec::retire::check_on() {
                    super::exec::retire::violation(
                        "heaps: a kept view let go on the frame cap under unfinished command buffers",
                        until,
                        done,
                    );
                }
                dropped.push(old);
            }
        }
    }
    drop(dropped);
}

/// What a texture entry's minimum LOD was made of, to make it again when the
/// levels of the texture the title has written change (a streamed texture
/// gets its larger levels after its entry was made, and nothing rewrites the
/// entry): the title's own clamp, the view's first level (host numbering),
/// and the first resident level the entry was made under.
struct Clamp {
    base: f32,
    first: u32,
    resident: std::sync::atomic::AtomicU32,
}

impl Clamp {
    fn new(base: f32, first: u32, resident: u32) -> Clamp {
        Clamp {
            base,
            first,
            resident: std::sync::atomic::AtomicU32::new(resident),
        }
    }

    /// The minimum LOD for a texture whose first resident level is `resident`.
    fn min_lod(&self, resident: u32) -> f32 {
        self.base.max(resident.saturating_sub(self.first) as f32)
    }
}

/// A shader view of a host texture, with the clamp its entry carries.
struct ShaderView {
    view: Texture,
    min_lod: f32,
    clamp: Clamp,
}

enum Kept {
    Texture {
        texture: Arc<HostTexture>,
        view: Texture,
        writes: bool,
        clamp: Clamp,
    },
    /// The texture-buffer view of a typed buffer entry (its bytes are a
    /// piece's: see [`Piece`]), plus an optional backing shadow buffer when
    /// a format Metal has no native texture-buffer pixel format for (such as
    /// `DXGI_FORMAT_R32G32B32_FLOAT`, dxgi 6) is expanded to `RGBA32Float`.
    Typed(Texture, Option<Buffer>),
    Sampler(#[allow(dead_code)] Sampler),
}

/// A Metal buffer over title memory that buffer entries of the heap point
/// into: what [`Views::of`] gave for some view's bytes (mostly two
/// megabytes around them), kept with the entries. Entries hold addresses
/// in it; when it is made again (the buffers over title memory live for
/// one submission), every entry in it moves by the same amount.
struct Piece {
    /// The title memory it covers.
    start: usize,
    end: usize,
    buffer: Buffer,
    /// The GPU address of `start`.
    base: u64,
    /// The submission it was last made in, and the frame.
    epoch: u64,
    frame: u32,
    /// The frame a slot last bound, attached, or refreshed through this piece
    /// (never overwritten by background `still_kept` walks, so dead/cold pieces
    /// can be pruned and unpinned accurately).
    last_use_frame: u32,
    /// Whether an entry in it is written through.
    writes: bool,
    /// A copy of memory Metal would not wrap: made again in every
    /// submission.
    copy: bool,
    /// Backed by an arena slab pinned by `arena::make_resident` for this piece.
    /// Paired 1:1 with `arena::unpin_resident` on replacement or drop.
    arena_resident: bool,
    /// The slots whose entries point into it (and some that did: checked
    /// against the slot's own word when read).
    slots: Vec<u32>,
    /// The length at which `slots` is next gone through ([`Piece::push_slot`];
    /// 0: at 4,096).
    compact_at: usize,
    /// The texture-buffer views made over `buffer` (by offset in it,
    /// length, format, whether written through): the title copies the same
    /// typed views into its ring of per-draw slots in every frame, some
    /// 5,500 of them, and each was made and let go again as a Metal object
    /// (a tenth of the list thread, run rf1).
    typed: HashMap<(usize, u64, u32, bool), (Texture, u64)>,
}

impl Piece {
    /// Releases this piece's residency pin on its arena slab, if it acquired one
    /// via `arena::make_resident`. Idempotent (guarded by `arena_resident`).
    fn unpin(&mut self) {
        if std::mem::replace(&mut self.arena_resident, false) {
            super::arena::unpin_resident(self.buffer.contents().as_ptr() as usize, &self.buffer);
        }
    }

    /// Appends `slot`, and goes through the list (slots that point elsewhere
    /// by now and slots listed twice are taken out) when it has grown to
    /// twice what the last such pass left of it, 4,096 at least: transient
    /// constant buffer views would otherwise grow it to millions of stale
    /// entries between the 30-frame `prune_dead_pieces` sweeps.
    ///
    /// The pass costs the whole list (a filter with a read of every listed
    /// slot's own word, a sort, a dedup). Until 2026-12-01 it ran every 2,048
    /// additions once the list held 4,096, whatever the list's length: a
    /// piece that tens of thousands of slots point into paid that length some
    /// 25 times a frame. Doubling makes it a constant per addition.
    /// `XH_GPU_PIECE_COMPACT=<n>`: every `n` additions, as before (2048).
    #[inline]
    fn push_slot(&mut self, slot: u32, id: u32, slot_piece: &[u32]) {
        self.slots.push(slot);
        let len = self.slots.len();
        let due = match compact_every() {
            0 => len >= self.compact_at.max(4096),
            every => len >= 4096 && len.is_multiple_of(every),
        };
        if due {
            self.compact(id, slot_piece);
        }
    }

    #[cold]
    fn compact(&mut self, id: u32, slot_piece: &[u32]) {
        let started = std::time::Instant::now();
        let before = self.slots.len();
        let expected = id + 1;
        self.slots
            .retain(|&s| slot_piece.get(s as usize).copied() == Some(expected));
        self.slots.sort_unstable();
        self.slots.dedup();
        if self.slots.capacity() > self.slots.len() * 4 + 256 {
            self.slots.shrink_to_fit();
        }
        self.compact_at = self.slots.len() * 2;
        PIECE_COMPACTIONS.fetch_add(1, Relaxed);
        PIECE_COMPACT_SLOTS.fetch_add(before as u64, Relaxed);
        PIECE_COMPACT_NANOS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        PIECE_COMPACT_LARGEST.fetch_max(before as u64, Relaxed);
    }
}

/// [`Piece::push_slot`]: 0 (the default), a list is gone through when it has
/// doubled; `XH_GPU_PIECE_COMPACT=<n>`: every `n` additions.
fn compact_every() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_PIECE_COMPACT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// [`Piece::push_slot`]'s passes over a slot list: how many, the listed
/// slots they went through, the time they took, and the longest list.
pub(crate) static PIECE_COMPACTIONS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIECE_COMPACT_SLOTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIECE_COMPACT_NANOS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIECE_COMPACT_LARGEST: AtomicU64 = AtomicU64::new(0);

/// Waits for a mirror's lock on the threads that sync and bind (the lock was
/// held when asked for): how many, and for how long.
pub(crate) static SLOTS_LOCK_WAITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static SLOTS_LOCK_WAIT_NANOS: AtomicU64 = AtomicU64::new(0);

impl Drop for Piece {
    fn drop(&mut self) {
        self.unpin();
    }
}

/// What entries without a view of the title's point at: a buffer of zeros,
/// a texel of zeros and a plain sampler. A shader that reads a slot the
/// title left empty (or the backend has nothing for) then reads zeros, as
/// through D3D12's null views, instead of an address that is not there
/// (which loses the whole command buffer on this GPU).
pub(crate) struct Nulls {
    pub(crate) buffer: Buffer,
    pub(crate) texture: Texture,
    sampler: Sampler,
}

impl Nulls {
    pub(crate) fn view(&self) -> [u64; 3] {
        [
            self.buffer.gpuAddress(),
            self.texture.gpuResourceID().to_raw(),
            0,
        ]
    }

    fn entry(&self, samplers: bool) -> [u64; 3] {
        if samplers {
            [self.sampler.gpuResourceID().to_raw(), 0, 0]
        } else {
            self.view()
        }
    }
}

pub(crate) fn nulls(host: &Host) -> Option<&'static Nulls> {
    static NULLS: std::sync::OnceLock<Option<Nulls>> = std::sync::OnceLock::new();
    NULLS
        .get_or_init(|| {
            let buffer = host.device.newBufferWithLength_options(64 << 10, super::shared_buffer_options())?;
            // SAFETY: a plain 2D texture of one texel; ShaderWrite included so any
            // null/deferred bindless UAV write can never trigger a GPU page fault.
            let descriptor = unsafe { objc2_metal::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::RGBA8Unorm, 1, 1, false) };
            descriptor.setUsage(objc2_metal::MTLTextureUsage::ShaderRead | objc2_metal::MTLTextureUsage::ShaderWrite);
            let texture = host.device.newTextureWithDescriptor(&descriptor)?;
            let zero = [0u8; 4];
            // SAFETY: one texel of four bytes.
            unsafe {
                texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    objc2_metal::MTLRegion { origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 }, size: objc2_metal::MTLSize { width: 1, height: 1, depth: 1 } },
                    0,
                    std::ptr::NonNull::from(&zero).cast(),
                    4,
                );
            }
            let sampler = sampler::state(host, &sampler::Desc::of_words(&[0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0, 0, 0, 1000.0f32.to_bits()]))?;
            Some(Nulls { buffer: Shared(buffer), texture: Shared(texture), sampler })
        })
        .as_ref()
}

/// `XH_GPU_HEAP_PIECES_LAZY`: which pieces were found over a kept buffer,
/// remembered until a kept buffer is let go.
///
/// A sync asked of every piece, at every sync, whether its buffer is still
/// the kept one (`buffers::still_kept_each`: a lookup each under the kept
/// table's lock, twice over, whenever anything at all was kept or reported
/// since the sync before: 27% of the syncs of run wk1; the others walked
/// the pieces to move their epoch: 11.8 ms a frame for some 7,000 pieces
/// in 12 syncs). But a piece found kept stays kept until a kept buffer
/// LEAVES the table (`buffers::kept_lost`: three such moments in 190
/// frames of that run). So: the pieces found kept carry the stamp of the
/// walk that found them, and while `kept_lost` stands a stamped piece is
/// current in any submission, with nothing done per piece.
#[derive(Default)]
struct Stamp {
    /// By piece: the walk that found it kept (0: none).
    of: Vec<u64>,
    /// The latest walk (0: none yet), and `buffers::kept_lost` when it
    /// began.
    now: u64,
    lost: u64,
}

impl Stamp {
    /// Piece `id` was found kept and no kept buffer left since.
    fn holds(&self, id: u32, lost: u64) -> bool {
        self.now != 0 && self.lost == lost && self.of.get(id as usize) == Some(&self.now)
    }

    /// Whether the latest walk still says which pieces are kept.
    fn stands(&self, lost: u64) -> bool {
        self.now != 0 && self.lost == lost
    }

    /// A new walk begins, under `lost` (read before the walk looks).
    fn begin(&mut self, lost: u64) {
        self.now += 1;
        self.lost = lost;
    }

    /// Piece `id` was found kept: by the walk, or by a look of its own
    /// since (`lost` read after that look: nothing left since the walk
    /// began, so nothing left since the look either).
    fn join(&mut self, id: u32, lost: u64) -> bool {
        if self.stands(lost) {
            if self.of.len() <= id as usize {
                self.of.resize(id as usize + 1, 0);
            }
            self.of[id as usize] = self.now;
        }
        self.stands(lost)
    }

    /// Piece `id` has another buffer now, or is gone.
    fn leave(&mut self, id: u32) {
        if let Some(of) = self.of.get_mut(id as usize) {
            *of = 0;
        }
    }
}

/// [`Stamp`]: off (the default), on, or on with every stamped piece asked
/// about anyway at each sync (`check`: those not kept are counted,
/// `heap_pieces_check_wrong`, and treated as the path before would).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lazy {
    Off,
    On,
    Check,
}

#[cfg(test)]
thread_local! {
    static LAZY_TEST: std::cell::Cell<Lazy> = const { std::cell::Cell::new(Lazy::Off) };
}

fn pieces_lazy() -> Lazy {
    #[cfg(test)]
    return LAZY_TEST.with(|mode| mode.get());
    #[cfg_attr(test, allow(unreachable_code))]
    static MODE: std::sync::OnceLock<Lazy> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XH_GPU_HEAP_PIECES_LAZY").as_deref().map(str::trim) {
        Ok("1") => {
            tracing::warn!("XH_GPU_HEAP_PIECES_LAZY=1: the heap mirror's pieces are asked about once per kept buffer let go, not at every sync");
            Lazy::On
        }
        Ok("check") => {
            tracing::warn!("XH_GPU_HEAP_PIECES_LAZY=check: as 1, and every piece taken as kept is asked about at each sync (heap_pieces_check_wrong)");
            Lazy::Check
        }
        _ => Lazy::Off,
    })
}

/// [`Stamp`]: syncs that walked the pieces, pieces those walks asked about,
/// syncs that took the stamp, pieces that joined by a look of their own;
/// check mode: stamped pieces asked about, and found not kept.
pub(crate) static PIECES_WALKS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIECES_LOOKED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIECES_STAMP_SYNCS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIECES_JOINED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIECES_CHECKED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIECES_CHECK_WRONG: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct Slots {
    /// See [`Stamp`].
    stamp: Stamp,
    /// `XH_GPU_HEAP_TABLES_OWN=check`: the frame (plus one) and the
    /// transient slots its later syncs made.
    own_made: (u32, Vec<u32>),
    /// The record each entry was made from (0: none, the entry is null).
    keys: Vec<u64>,
    /// For each entry that is a buffer's: the piece it points into, plus
    /// one (0: not a buffer's).
    piece: Vec<u32>,
    pieces: Vec<Option<Piece>>,
    /// Pieces by the start of their memory.
    by_start: std::collections::BTreeMap<usize, u32>,
    kept: IdMap<u32, Kept>,
    /// The frame (plus one) the whole heap's records were last looked at
    /// in, and [`LOST`] then.
    scanned: (u32, u64),
    /// `XH_GPU_HEAP_WATCH`: the write watch over the heap's records
    /// (`memory::track::watch`; `Some(usize::MAX)`: none to be had), the
    /// slots made null by a piece that went (looked at again by the next
    /// pass: no write marks them), and the frame (plus one) of the last
    /// whole pass that checks the watch.
    watch: Option<usize>,
    recheck: Vec<u32>,
    watch_full: u32,
    /// The frame (plus one) the kept textures were last looked at in
    /// ([`Mirror::look_at_kept`]).
    looked: u32,
    /// The last sync's look at which pieces are still kept: the kept
    /// buffers' edit count then ([`super::buffers::kept_edits`]), and the
    /// pieces found kept with the buffer each had ([`Mirror::sync_buffers`]).
    kept_check: Option<(u64, Vec<(u32, usize)>)>,
    /// Slots whose record names a texture that was not made: the title
    /// held no memory for it, or the budget was used up. Looked at again a
    /// few a frame ([`Mirror::look_at_kept`]): nothing else does while the
    /// record stays as it is.
    waiting: std::collections::VecDeque<u32>,
    waits: std::collections::HashSet<u32>,
    residency: Option<Residency>,
    /// Counts the changes of what the entries point at (a piece's buffer,
    /// a texture view): the residency set is brought up to them.
    changes: u64,
    resident_at: u64,
    /// With the residency set: what entries came to point at since it was
    /// last brought up to date (added then), and the count of changes when
    /// it was last gone through whole (what nothing points at any more is
    /// taken out then).
    to_add: Vec<Allocation>,
    reconciled_at: u64,
    reconciled_frame: u32,
    /// The frame (plus one) in which a commit last went through the set
    /// whole ([`commit_residency`]): once a frame at most there too.
    reconciled_commit: u64,
    /// Typed buffer entries without their texture-buffer view (not read
    /// through a table yet, or since their piece was made again).
    untyped: std::collections::HashSet<u32>,
    /// For each slot, the frame (plus one) a draw last read it through a
    /// table in: a whole-heap pass leaves the changed records of such
    /// slots to the draws (the fork's `copied_waits`: the title copies its
    /// per-draw records into the heap as bytes by the hundred thousand a
    /// frame, and the draws that read them through tables make their
    /// entries anyway).
    by_table: Vec<u32>,
    /// 1-bit-per-slot mask tracking whether `kept` contains an entry for `index`,
    /// avoiding 40k+/frame `HashMap::remove` lookups on plain CBV/buffer slots.
    has_kept: Vec<u64>,
    /// Last piece matched by `sync_batch`'s transient CBV fast path, persisted
    /// across draws so the 1st CBV of consecutive draws hits the range check.
    last_piece: Option<u32>,
    /// The slots whose kept entry is a texture's, by host texture (its
    /// address): what [`Mirror::look_at_kept`] goes through, each texture
    /// once, and its slots only when something about it changed.
    by_texture: IdMap<usize, Held>,
    /// Slots whose kept entry is `Kept::Typed(_, Some(shadow))` (e.g.
    /// `R32G32B32_FLOAT` expanded to `RGBA32Float`), kept tiny (0..4 slots)
    /// so `reconcile` keeps their shadow buffers resident.
    shadow_typed: std::collections::HashSet<u32, std::hash::BuildHasherDefault<IdHasher>>,
    /// Slots deferred by `LazyUav` (host-only `View::Unordered` whose texture had
    /// not yet been materialized during a whole-heap scan), storing `(saved_key, tex)`
    /// so `slots.keys[index]` holds the real descriptor key (avoiding false-positive
    /// `XH_GPU_HEAP_REGIONS` unseen-record warnings) while auto-syncing as soon as
    /// `tex.made().is_some()`.
    lazy_uavs: IdMap<u32, (u64, Arc<HostTexture>)>,
    /// Slots whose texture entry waits for the residency set to be
    /// committed with their texture ([`entry_after_residency`]): they read
    /// null until then.
    held_back: std::collections::HashSet<u32, std::hash::BuildHasherDefault<IdHasher>>,
    /// `textures::HOST_MADE_GEN` when the entries that hold a stand-in were last gone through
    /// ([`Mirror::drain_stand_ins`]).
    stand_ins_seen: u64,
    /// Persistent slots evicted by LRU texture budget management; restored
    /// lazily only if budget later drops below 80% (or immediately on table draw).
    evicted: std::collections::VecDeque<u32>,
    evicted_set: std::collections::HashSet<u32, std::hash::BuildHasherDefault<IdHasher>>,
    /// Last frame in which `evict_lru_textures` found zero evictable textures,
    /// avoiding repeated `by_texture` scans within the same frame.
    evict_checked_frame: u32,
    /// Persistent-region slots observed changing without a descriptor method
    /// (genuine byte-copies): re-checked on every mid-frame regional sync so
    /// they never stay stale until the next frame's full scan.
    hot_persistent: Vec<u32>,
    hot_persistent_set: std::collections::HashSet<u32, std::hash::BuildHasherDefault<IdHasher>>,
}

/// A host texture some entries keep, and which.
struct Held {
    texture: Arc<HostTexture>,
    slots: std::collections::HashSet<u32, std::hash::BuildHasherDefault<IdHasher>>,
    /// Some entry reads it (not only entries of views the host writes).
    read: bool,
    /// The first resident level its entries' clamps were last brought to
    /// (`u32::MAX`: they are to be gone through).
    resident: u32,
    /// True if any slot in `slots` currently holds a stand-in `MTLTexture` view
    /// so `reconcile` keeps that stand-in resident even after `texture.made()` becomes `Some`.
    has_stand_in: bool,
}

impl Slots {
    /// Whether `texture` (entered as `view`) is resident for the command
    /// buffers the GPU has now: of a pool heap (resident from its making),
    /// or a member of this mirror's residency set since its last commit.
    /// Without a set everything is named to the encoders: true.
    fn texture_committed(&self, texture: &HostTexture, view: &Texture) -> bool {
        let Some(residency) = self.residency.as_ref() else {
            return true;
        };
        if texture.heap_resident() {
            return true;
        }
        let key =
            objc2::rc::Retained::as_ptr(&texture.made().unwrap_or(view).0) as *const () as usize;
        residency.members.contains_key(&key) && !residency.fresh.contains(&key)
    }

    /// Entry `index` keeps `kept` from now on: what it kept before.
    fn keep(&mut self, index: u32, kept: Kept) -> Option<Kept> {
        let mut now = 0;
        if let Kept::Texture {
            texture,
            view,
            writes,
            clamp,
        } = &kept
        {
            now = Arc::as_ptr(texture) as usize;
            let stand_in = textures::is_stand_in(view);
            let held = self.by_texture.entry(now).or_insert_with(|| Held {
                texture: texture.clone(),
                slots: Default::default(),
                read: false,
                resident: u32::MAX,
                has_stand_in: false,
            });
            held.slots.insert(index);
            held.read |= !*writes;
            held.has_stand_in |= stand_in;
            if clamp.resident.load(Relaxed) != held.resident {
                held.resident = u32::MAX;
            }
        }
        if matches!(&kept, Kept::Typed(_, Some(_))) {
            self.shadow_typed.insert(index);
        } else if !self.shadow_typed.is_empty() {
            self.shadow_typed.remove(&index);
        }
        let was = self.kept.insert(index, kept);
        if let Some(word) = self.has_kept.get_mut((index >> 6) as usize) {
            *word |= 1u64 << (index & 63);
        }
        self.unlist(index, &was, now);
        was
    }

    /// Entry `index` keeps nothing from now on: what it kept.
    fn unkeep(&mut self, index: u32) -> Option<Kept> {
        if let Some(word) = self.has_kept.get_mut((index >> 6) as usize) {
            let bit = 1u64 << (index & 63);
            if *word & bit == 0 {
                return None;
            }
            *word &= !bit;
        }
        let was = self.kept.remove(&index);
        self.unlist(index, &was, 0);
        was
    }

    /// `index` held `was` and holds the texture at `now` (0: none) instead.
    /// Increments `self.changes` only when an allocation may actually have left
    /// the mirror's residency set (last slot of a texture, removed shadow typed
    /// buffer, or replaced stand-in view), avoiding needless 30k-entry reconciles
    /// on transient slot churn.
    fn unlist(&mut self, index: u32, was: &Option<Kept>, now: usize) {
        let mut removed_alloc = false;
        if matches!(was, Some(Kept::Typed(_, Some(_))))
            && !matches!(self.kept.get(&index), Some(Kept::Typed(_, Some(_))))
        {
            removed_alloc |= self.shadow_typed.remove(&index);
        }
        if let Some(Kept::Texture { texture, view, .. }) = was {
            let key = Arc::as_ptr(texture) as usize;
            if key != now
                && let Some(held) = self.by_texture.get_mut(&key)
            {
                held.slots.remove(&index);
                if held.slots.is_empty() {
                    self.by_texture.remove(&key);
                    removed_alloc = true;
                }
            } else if key == now && textures::is_stand_in(view) {
                removed_alloc = true;
            }
        }
        if removed_alloc {
            self.changes += 1;
        }
    }

    /// The piece that holds `[at, at + len)`, if one does.
    fn piece_over(&self, at: usize, len: usize) -> Option<u32> {
        let (_, &id) = self.by_start.range(..=at).next_back()?;
        let piece = self.pieces[id as usize].as_ref()?;
        (piece.end >= at + len).then_some(id)
    }
}

pub(crate) struct Mirror {
    /// The entries: `count` of them.
    pub(crate) buffer: Buffer,
    /// View heaps: bytes per element of the buffer view at each slot
    /// (`victory_shader::emit::SLOT_STRIDES`), for shaders that pick
    /// buffers from the heap.
    pub(crate) strides: Option<Buffer>,
    start: u64,
    count: u32,
    samplers: bool,
    slots: Mutex<Slots>,
    /// Entries after the title's `count` for the views of title memory by
    /// address (`super::directory`): 0 unless that directory is on.
    pub(crate) tail: u32,
    /// The `super::directory` generation the tail was last written for.
    pub(crate) tail_generation: std::sync::atomic::AtomicU64,
    /// The first slot of the heap's transient part, if the title's own
    /// words describe this heap (`super::heaplayout`); read at the first
    /// whole-heap sync under [`heap_regions`].
    transient: std::sync::OnceLock<Option<u32>>,
    /// Submission epoch at which a sampler mirror was last synced across all slots.
    samplers_epoch: std::sync::atomic::AtomicU64,
    /// Number of slots currently tracked in `Slots::lazy_uavs` (lock-free fast path).
    lazy_uav_count: std::sync::atomic::AtomicUsize,
    /// Last `textures::HOST_MADE_GEN` drained for `Slots::lazy_uavs`.
    lazy_uav_gen: std::sync::atomic::AtomicU64,
    /// The frame (never 0) a draw or dispatch last read each slot in, by a
    /// table or by an index the CPU can work out ([`Mirror::used`]); empty
    /// for a sampler heap. What `textures::by_use` regulates by.
    used: Box<[std::sync::atomic::AtomicU32]>,
    /// `XH_GPU_DIRECT_BIND=stage3`: the mirror of the ids' own heap ([`of_ids`]): slot
    /// `id` holds a record that names the view with that id, and what is written for
    /// it is entry `id` of the texture table direct-bind programs read.
    ids: bool,
}

/// Entries made, by kind: textures, buffers, samplers, null (a record the
/// backend has no entry for); whole-heap passes; and the buffer entries
/// that got a texture-buffer view for typed loads.
pub(crate) static MADE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// What the bridge between the title's memory and Metal really costs, as
/// opposed to [`MADE`] (which counts entries written: a plain buffer or a
/// null entry is three words in the mirror, no Metal object): Metal
/// objects actually made (texture-buffer views, texture views, no-copy
/// buffers come from `buffers::WRAPPED`, textures from `textures::MADE`),
/// and bytes read to find changes (the whole-heap passes' record words, the
/// fingerprints) and bytes copied (uploads, copies of memory Metal would
/// not wrap). Said per frame by [`unified_line`].
pub(crate) mod cost {
    use std::sync::atomic::AtomicU64;
    pub(crate) static TYPED_VIEWS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static TYPED_FOUND: AtomicU64 = AtomicU64::new(0);
    pub(crate) static TEXTURE_VIEWS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SCANNED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FINGERPRINTED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static COPIED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static IN_PLACE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static WATCH_SYNCS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static WATCH_PAGES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static WATCH_SLOTS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static WATCH_MISSED: AtomicU64 = AtomicU64::new(0);
}

/// From the progress line: the costs of [`cost`] per frame since the line
/// before ("Metal unified (per frame)").
pub(crate) fn unified_line() {
    use cost::*;
    static LAST: Mutex<Option<[u64; 17]>> = Mutex::new(None);
    let now = [
        super::stats::C.frames.load(Relaxed),
        TYPED_VIEWS.load(Relaxed),
        TEXTURE_VIEWS.load(Relaxed),
        super::buffers::WRAPPED.load(Relaxed),
        super::textures::MADE.load(Relaxed),
        MADE[0].load(Relaxed) + MADE[1].load(Relaxed) + MADE[3].load(Relaxed),
        SCANNED.load(Relaxed),
        FINGERPRINTED.load(Relaxed),
        COPIED.load(Relaxed) + super::textures::UPLOADED_BYTES.load(Relaxed),
        TYPED_FOUND.load(Relaxed),
        IN_PLACE.load(Relaxed),
        super::buffers::DROPPED.load(Relaxed),
        WATCH_SYNCS.load(Relaxed),
        WATCH_PAGES.load(Relaxed),
        WATCH_SLOTS.load(Relaxed),
        xenora_host::services::memory::track::WATCH_FAULTS.load(Relaxed),
        WATCH_MISSED.load(Relaxed),
    ];
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let was = last.replace(now).unwrap_or([0; 17]);
    let frames = now[0].saturating_sub(was[0]).max(1);
    let per = |i: usize| now[i].saturating_sub(was[i]) / frames;
    let kb = |i: usize| now[i].saturating_sub(was[i]) / frames >> 10;
    tracing::info!(
        frames,
        objects_typed_views = per(1),
        typed_views_found = per(9),
        objects_texture_views = per(2),
        objects_nocopy_buffers = per(3),
        objects_textures = per(4),
        entries_written = per(5),
        scanned_kb = kb(6),
        fingerprinted_kb = kb(7),
        fingerprints_in_place = per(10),
        copied_kb = kb(8),
        kept_buffers_dropped = per(11),
        watch_syncs = per(12),
        watch_pages_dirty = per(13),
        watch_slots_visited = per(14),
        watch_faults = per(15),
        watch_missed_total = now[16],
        "Metal unified (per frame since the line before)"
    );
}

/// Slots a piece listed more than once when it was made again: each listing
/// used to move the slot's entry by the piece's move, so an entry listed
/// twice pointed one whole move past its bytes, into whatever buffer the GPU
/// has there (writes of any program landing in unrelated title memory).
pub(crate) static LISTED_TWICE: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_PIECE_DEDUP=0`: a piece's slot list is not made unique before
/// its entries are moved (the old behaviour, to compare fault rates).
fn piece_dedup() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_PIECE_DEDUP").map_or(true, |v| v != "0"))
}

static MIRRORS: Mutex<Option<HashMap<usize, Arc<Mirror>>>> = Mutex::new(None);

/// The memory of the mirrored view heaps (start, end), for [`written`].
static RANGES: std::sync::RwLock<Vec<(u64, u64)>> = std::sync::RwLock::new(Vec::new());
/// Slots of mirrored view heaps the title wrote through the descriptor
/// methods since a whole-heap pass last took them: first handle, count.
static WRITTEN: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());
/// Counts the times [`WRITTEN`] was emptied because it grew too long:
/// every mirror then looks at its whole heap again.
static LOST: AtomicU64 = AtomicU64::new(0);
/// The frame the last whole-heap pass was made in.
static PICKED: AtomicU64 = AtomicU64::new(0);
/// The frame of the last whole-heap pass over a heap of the title's (not the ids' own,
/// `of_ids`), and whether notes of the title's writes were dropped since ([`written_by`]).
static PICKED_TITLE: AtomicU64 = AtomicU64::new(0);
static NOTES_DROPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Entries looked up anew by `Mirror::drain_stand_ins`.
static STAND_INS_SWAPPED: AtomicU64 = AtomicU64::new(0);

/// What a mirror's entries point at, as a Metal residency set: attached to
/// a command buffer it makes all of it resident for every pass, where
/// naming each resource to each encoder cost a call apiece.
/// Something a residency set holds: a buffer or a texture.
struct Allocation(
    objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLAllocation>>,
);
// SAFETY: Metal resources are free-threaded.
unsafe impl Send for Allocation {}

fn allocation_of_buffer(buffer: &Buffer) -> Allocation {
    use objc2::Message;
    let allocation: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLAllocation> =
        objc2::runtime::ProtocolObject::from_ref(&*buffer.0);
    Allocation(allocation.retain())
}

fn allocation_of_texture(texture: &Texture) -> Allocation {
    use objc2::Message;
    let allocation: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLAllocation> =
        objc2::runtime::ProtocolObject::from_ref(&*texture.0);
    Allocation(allocation.retain())
}

struct Residency {
    set: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLResidencySet>>,
    /// What is in it, by address (kept alive here).
    members: IdMap<
        usize,
        objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLAllocation>>,
    >,
    /// Allocations were added or removed since the set was last committed:
    /// it is committed before the next command buffer is
    /// ([`commit_residency`]), not at every change (a commit goes through
    /// the whole set, some nine thousand allocations in the world, and
    /// tables add to it at every other draw).
    dirty: bool,
    /// What nothing points at any more, with the number of the last command
    /// buffer that may still read it: taken out of the set once that one
    /// has finished ([`commit_residency`], [`defer_removals`]).
    leaving: std::collections::VecDeque<Leaving>,
    /// Last frame on which removal-only `leaving` drain triggered a commit,
    /// allowing removals to piggyback on addition commits instead of forcing
    /// a kernel `MTLResidencySet.commit()` on every submission.
    last_removal_frame: u64,
    /// Members added since the set was last committed: not resident yet
    /// for the command buffers the GPU has now ([`entry_after_residency`]).
    fresh: IdSet,
}

/// `XH_GPU_HEAP_ENTRY_AFTER_RESIDENCY=0`: as before, a texture entry is
/// written into the mirror when it is made, whatever the state of the
/// residency set.
///
/// The mirror is one buffer that the CPU writes while command buffers
/// committed earlier have not run: what an entry says when the GPU reads it
/// is what the CPU wrote last. A texture new to the mirror is added to the
/// residency set at once but the set is committed only before the encoding
/// thread's next command buffer, so for that long a program of an earlier
/// command buffer that picks the slot by index sampled a texture that was
/// not resident. For a private, read-only, uncompressed texture of more
/// than a few texels this GPU gives the command buffer up
/// (`kIOGPUCommandBufferCallbackErrorPageFault`; reproduced without the
/// game, CHAT.md entry 104: `analysis/host/agents/gpu-fault/premise/`).
/// So such an entry is held back: the slot reads null (as before the entry
/// was made) until the set has been committed with its texture
/// ([`commit_residency`]), which is before the command buffer whose draws
/// asked for it is committed.
fn entry_after_residency() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_HEAP_ENTRY_AFTER_RESIDENCY").map_or(true, |v| v.trim() != "0")
    })
}

/// Entries held back so far ([`entry_after_residency`]), those held back
/// while command buffers were with the GPU, and those written since.
pub(crate) static HELD_BACK: AtomicU64 = AtomicU64::new(0);
pub(crate) static HELD_BACK_UNDER_WORK: AtomicU64 = AtomicU64::new(0);
pub(crate) static HELD_BACK_WRITTEN: AtomicU64 = AtomicU64::new(0);
/// Binds of a front-end video plane written and named instead of held back (`Mirror::front_video`).
pub(crate) static FRONT_VIDEO: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_FRONT_ALL=1` (off by default): before the first program that picks from the
/// heap (`direct::ever_picked`, the front end and the loading screens), the title's mirror
/// in stage 3 holds back NO texture entry: every texture a front-end bind reads or writes
/// is written into its slot and named to the encoder (`Use::Texture`), as
/// [`Mirror::front_video`] does for video planes. The loading artwork went black for single
/// frames while the world's descriptor floods made `committed` come and go (run `la_1`,
/// CHAT.md 252). Nothing changes once a program has picked from the heap.
pub(crate) fn front_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_FRONT_ALL").is_ok_and(|v| v.trim() == "1"))
}

/// `XH_GPU_FRONT_HOLD_LOG=1` (off by default): what the front end's draws read of entries
/// held back as null in the title's mirror (stage 3, before `direct::ever_picked`), frame by
/// frame, and the time the host spends on the title's descriptor writes and the mirrors'
/// syncs. A line a second (`front hold (since the last line)`), and a line for each frame in
/// which a bind read a held-back entry (`front hold read`, 3000 at most).
pub(crate) mod front_hold {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(crate) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("XH_GPU_FRONT_HOLD_LOG").is_ok_and(|v| v.trim() == "1"))
    }

    pub(crate) static HOLDS_MADE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static HELD_READS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static RELEASED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SLOTS_WRITTEN_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SLOTS_WRITTEN_MAX_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SLOTS_WRITTEN_CALLS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SLOTS_WRITTEN_SLOTS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SYNC_BUFFERS_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SYNC_BUFFERS_MAX_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static DRAIN_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static DRAIN_MAX_NS: AtomicU64 = AtomicU64::new(0);
    static READ_LINES: AtomicU64 = AtomicU64::new(0);

    /// Adds the time from its making to its end to `total`, and keeps the longest in `max`.
    pub(crate) struct Timer(Option<(std::time::Instant, &'static AtomicU64, &'static AtomicU64)>);
    impl Drop for Timer {
        fn drop(&mut self) {
            if let Some((t, total, max)) = self.0 {
                let ns = t.elapsed().as_nanos() as u64;
                total.fetch_add(ns, Relaxed);
                max.fetch_max(ns, Relaxed);
            }
        }
    }
    pub(crate) fn timer(total: &'static AtomicU64, max: &'static AtomicU64) -> Timer {
        Timer(on().then(|| (std::time::Instant::now(), total, max)))
    }

    /// The frame's held-back reads: (frame, reads, the first textures described).
    static FRAME: Mutex<(u64, u64, Vec<String>)> = Mutex::new((u64::MAX, 0, Vec::new()));

    fn flush(f: &mut (u64, u64, Vec<String>)) {
        if f.0 != u64::MAX && f.1 != 0 && READ_LINES.fetch_add(1, Relaxed) < 3000 {
            tracing::info!(frame = f.0, reads = f.1, textures = %f.2.join(" | "), "front hold read");
        }
        f.1 = 0;
        f.2.clear();
    }

    /// A bind of the front end read an entry held back as null (`made`: held at this bind).
    pub(crate) fn held_read(frame: u64, what: impl FnOnce() -> String) {
        HELD_READS.fetch_add(1, Relaxed);
        let mut f = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if f.0 != frame {
            flush(&mut f);
            f.0 = frame;
        }
        f.1 += 1;
        if f.2.len() < 4 {
            f.2.push(what());
        }
    }

    /// Once a command buffer commit: the line a second.
    pub(crate) fn tick(frame: u64) {
        static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        if last.is_some_and(|l| now.duration_since(l).as_millis() < 1000) {
            return;
        }
        *last = Some(now);
        drop(last);
        {
            let mut f = FRAME.lock().unwrap_or_else(|e| e.into_inner());
            if f.0 < frame {
                flush(&mut f);
                f.0 = u64::MAX;
            }
        }
        let ms = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / 1e6;
        tracing::info!(
            frame,
            picked = super::super::direct::ever_picked(),
            holds_made = HOLDS_MADE.swap(0, Relaxed),
            held_reads = HELD_READS.swap(0, Relaxed),
            released_front_all = RELEASED.swap(0, Relaxed),
            slots_written_calls = SLOTS_WRITTEN_CALLS.swap(0, Relaxed),
            slots_written_slots = SLOTS_WRITTEN_SLOTS.swap(0, Relaxed),
            slots_written_ms = format_args!("{:.1}", ms(&SLOTS_WRITTEN_NS)),
            slots_written_longest_ms = format_args!("{:.1}", ms(&SLOTS_WRITTEN_MAX_NS)),
            sync_buffers_ms = format_args!("{:.1}", ms(&SYNC_BUFFERS_NS)),
            sync_buffers_longest_ms = format_args!("{:.1}", ms(&SYNC_BUFFERS_MAX_NS)),
            drain_written_ms = format_args!("{:.1}", ms(&DRAIN_NS)),
            drain_written_longest_ms = format_args!("{:.1}", ms(&DRAIN_MAX_NS)),
            "front hold (since the last line)"
        );
    }

    /// The front end's operations in the order they run, with the frame number the
    /// replay gives them; written as one line at each present (`front ops before present`,
    /// 6000 lines at most): what ran between the previous present and this one.
    static OPS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static OP_LINES: AtomicU64 = AtomicU64::new(0);
    std::thread_local! {
        static CALL: std::cell::RefCell<Option<(u32, String)>> = const { std::cell::RefCell::new(None) };
    }

    pub(crate) fn op(frame: u32, what: String) {
        let mut o = OPS.lock().unwrap_or_else(|e| e.into_inner());
        if o.len() < 96 {
            o.push(format!("[{frame}] {what}"));
        }
    }

    /// The present of `frame`: the ops since the last one, and what is shown.
    pub(crate) fn present(frame: u64, shown: String) {
        let ops = std::mem::take(&mut *OPS.lock().unwrap_or_else(|e| e.into_inner()));
        if OP_LINES.fetch_add(1, Relaxed) < 6000 {
            tracing::info!(frame, shown = %shown, thread = ?std::thread::current().id(), n = ops.len(), ops = %ops.join(" ; "), "front ops before present");
        }
    }

    /// A call begins (`exec::call`); its outcome comes with `stats::call`.
    pub(crate) fn call_begin(frame: u32, what: String) {
        CALL.with(|c| *c.borrow_mut() = Some((frame, what)));
    }

    pub(crate) fn call_end(outcome: &str) {
        if let Some((frame, what)) = CALL.with(|c| c.borrow_mut().take()) {
            op(frame, format!("{what} {outcome}"));
        }
    }

    pub(crate) fn describe(texture: &super::HostTexture, writes: bool, made: bool) -> String {
        format!(
            "{}x{} dxgi {} mips {}{}{}{}{}",
            texture.width,
            texture.height,
            texture.dxgi,
            texture.mips,
            if texture.host_only { " host-only" } else { "" },
            if texture.written_piecewise() {
                " piecewise"
            } else {
                ""
            },
            if writes { " writes" } else { "" },
            if made {
                " (held at this bind)"
            } else {
                " (held earlier)"
            },
        )
    }
}

/// An allocation waiting to leave a residency set: the number of the last
/// command buffer that may read it, the frame it began waiting in, its bytes.
struct Leaving {
    until: u64,
    frame: u64,
    bytes: usize,
    allocation: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLAllocation>>,
}

/// The longest a removal waits for its command buffers, in frames
/// (`XH_GPU_RESIDENCY_DEFER_FRAMES`, default 8): past it, it goes through
/// whatever the GPU says (counted as forced). An allocation kept in the set
/// stays wired: the wait must not grow without end behind one slow or
/// unfinished command buffer.
fn defer_frames() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_RESIDENCY_DEFER_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(8)
    })
}

/// For the progress line: removals waiting now and their bytes, the peak of
/// those bytes, the oldest wait in frames, removals forced by the bound.
pub(crate) static LEAVING_N: AtomicU64 = AtomicU64::new(0);
pub(crate) static LEAVING_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static LEAVING_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static LEAVING_OLDEST_FRAMES: AtomicU64 = AtomicU64::new(0);
pub(crate) static LEAVING_FORCED: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_RESIDENCY_DEFER=1` (off by default): what a mirror's entries no longer
/// point at is taken out of its residency set only later; by default at once, as before, while command
/// buffers committed earlier may still be running and reading it through
/// the addresses in the heap (default on: taken out once they have
/// finished). The set is the queue's: what it holds at a commit is what is
/// resident from then on for every command buffer still with the GPU, so
/// the old way let a no-copy buffer's or a texture's pages go out of the
/// GPU's tables under work that read them (GPU address faults in passes
/// whose heap pieces were made again for a replaced mapping, runs sn1, so2).
pub(crate) fn defer_removals() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (Deferring every removal held 13,000 allocations, 6 to 8 GB, wired at
    // world load: Metal "Insufficient Memory" and the memory guard, runs sw1
    // to sw3. Now only what an unfinished command buffer was given waits,
    // up to `defer_cap` bytes.)
    *ON.get_or_init(|| std::env::var("XH_GPU_RESIDENCY_DEFER").map_or(true, |v| v.trim() != "0"))
}

/// The most bytes removals may hold in the sets while they wait
/// (`XH_GPU_RESIDENCY_DEFER_MB`, default 256): one past it is made at once,
/// counted and said.
fn defer_cap() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_RESIDENCY_DEFER_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256)
            << 20
    })
}

/// Removals made at once although an unfinished command buffer held them
/// (the byte cap was reached).
pub(crate) static LEAVING_CAPPED: AtomicU64 = AtomicU64::new(0);

/// The latest residency removals, for the report of a failed command
/// buffer: (frame, title address or 0, bytes, a texture, the last command
/// buffer committed when it was decided, how many were unfinished then,
/// the number of the last committed when it was taken out (0: not yet)).
static REMOVALS: Mutex<std::collections::VecDeque<Removal>> =
    Mutex::new(std::collections::VecDeque::new());
static REMOVALS_DECIDED: AtomicU64 = AtomicU64::new(0);
static REMOVALS_MADE: AtomicU64 = AtomicU64::new(0);
/// Taken out while command buffers committed before it were unfinished.
static REMOVALS_UNDER_WORK: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
struct Removal {
    frame: u64,
    key: usize,
    at: usize,
    gpu: u64,
    bytes: usize,
    texture: bool,
    decided: u64,
    unfinished: usize,
    made: u64,
}

fn note_removal(
    allocation: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLAllocation>,
    decided: u64,
    unfinished: usize,
) {
    use objc2::runtime::NSObjectProtocol;
    REMOVALS_DECIDED.fetch_add(1, Relaxed);
    // (Both asked: not every allocation that has a GPU address has
    // `contents`, an acceleration structure for one, and a message an
    // object does not answer raises an Objective-C exception, which
    // unwinds through the autorelease pool of `run_parts` and released its
    // open encoders: Metal's "Command encoder released without
    // endEncoding" abort, runs sq1 to sq4.)
    let buffer = allocation.respondsToSelector(objc2::sel!(gpuAddress))
        && allocation.respondsToSelector(objc2::sel!(contents));
    // SAFETY: selectors of MTLBuffer, asked only of an object that answers both.
    let (at, gpu) = if buffer {
        unsafe {
            let contents: *mut std::ffi::c_void = objc2::msg_send![allocation, contents];
            let gpu: u64 = objc2::msg_send![allocation, gpuAddress];
            (contents as usize, gpu)
        }
    } else {
        (0, 0)
    };
    let removal = Removal {
        frame: super::stats::C.frames.load(Relaxed),
        key: allocation as *const _ as *const () as usize,
        at,
        gpu,
        bytes: objc2_metal::MTLAllocation::allocatedSize(allocation),
        texture: !buffer,
        decided,
        unfinished,
        made: 0,
    };
    let mut ring = REMOVALS.lock().unwrap_or_else(|e| e.into_inner());
    if ring.len() >= 256 {
        ring.pop_front();
    }
    ring.push_back(removal);
}

fn note_removal_made(key: usize, made: u64, under_work: bool) {
    REMOVALS_MADE.fetch_add(1, Relaxed);
    if under_work {
        REMOVALS_UNDER_WORK.fetch_add(1, Relaxed);
    }
    let mut ring = REMOVALS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = ring.iter_mut().rev().find(|r| r.key == key && r.made == 0) {
        r.made = made;
    }
}

/// For a failed command buffer (number `serial`): the residency removals
/// noted, and those made after it was committed (what its work may have
/// lost under it), with their memory.
pub(crate) fn residency_report(serial: u64) -> String {
    use std::fmt::Write as _;
    let ring = REMOVALS.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = format!(
        "residency: removals decided {} made {} made with earlier command buffers unfinished {} (XH_GPU_RESIDENCY_DEFER={}); this command buffer is number {serial}\n",
        REMOVALS_DECIDED.load(Relaxed),
        REMOVALS_MADE.load(Relaxed),
        REMOVALS_UNDER_WORK.load(Relaxed),
        if defer_removals() { "1" } else { "0" },
    );
    let under: Vec<&Removal> = ring.iter().filter(|r| r.made >= serial).collect();
    let _ = writeln!(
        out,
        "residency: taken out of the set after this command buffer was committed (it may have read them): {}",
        under.len()
    );
    for r in under.iter().take(64) {
        let _ = writeln!(
            out,
            "  REMOVED UNDER IT {} {:#x} bytes at title {:#x} gpu {:#x}..{:#x} frame {} decided at {} ({} unfinished then) made at {}",
            if r.texture { "texture" } else { "buffer" },
            r.bytes,
            r.at,
            r.gpu,
            r.gpu + r.bytes as u64,
            r.frame,
            r.decided,
            r.unfinished,
            r.made
        );
    }
    let _ = writeln!(out, "residency: the latest removals ({} kept):", ring.len());
    for r in ring.iter().rev().take(24) {
        let _ = writeln!(
            out,
            "  {} {:#x} bytes at title {:#x} gpu {:#x} frame {} decided at {} ({} unfinished) made at {}",
            if r.texture { "texture" } else { "buffer" },
            r.bytes,
            r.at,
            r.gpu,
            r.frame,
            r.decided,
            r.unfinished,
            r.made
        );
    }
    out
}
// SAFETY: residency sets and the resources in them are free-threaded; the
// mirror's lock orders the changes.
unsafe impl Send for Residency {}

/// Whether a descriptor method's write is noted for the next sync: while
/// whole-heap passes are being made (the title's frame counter no more than
/// one past the last sync's frame), and ALWAYS with `XH_GPU_HEAP_REGIONS`:
/// there the later syncs of a frame learn of persistent records from these
/// notes alone, and a note dropped because the title's counter ran two
/// frames ahead of the submission being encoded (submissions are encoded
/// behind the title) left a record made by a device method unseen until the
/// next frame's pass (run wp2: `unseen_records` 3,020, nearly all while the
/// world loaded; their records carry the host's own tag, so each was written
/// by a device method or copied from a record that was).
fn notes_kept(frames: u64, picked: u64, regions: bool) -> bool {
    regions || frames.saturating_sub(picked) <= 1
}

/// The notes in `written` for the heap at `[start, end)`, left where they
/// are: what the descriptor methods wrote while a pass was reading the heap
/// (the title records on its own threads meanwhile).
fn noted_for(written: &[(u64, u32)], start: u64, end: u64) -> Vec<(u64, u32)> {
    written
        .iter()
        .copied()
        .filter(|(handle, _)| (start..end).contains(handle))
        .collect()
}

/// The title wrote `count` descriptors from `handle` on through a
/// descriptor method (create or copy): noted for the next whole-heap pass
/// of the mirror of that heap, if it has one.
pub(crate) fn written(handle: u64, count: u32) {
    written_by(handle, count, || ());
}

/// The next pass of every mirror looks at every slot (stage 3 of direct bind: what the
/// ids' mirror left to the binds is wanted made now, `direct::picking`).
pub(crate) fn notes_lost() {
    LOST.fetch_add(1, Relaxed);
}

/// [`written`] with the write itself (`write` stores the records): made
/// and noted under the notes' lock. A pass over every slot reads the heap
/// and THEN takes, under the same lock, the notes that arrived meanwhile
/// (`noted_for`): so a record it saw changed has its note there, however
/// the title's thread was scheduled between its store and its note. (Run
/// wp4, on a slow machine: 2 placed views seen changed with no note among
/// 42,276 written during passes; placed views are what the title makes by
/// the thousand a frame through device methods.)
pub(crate) fn written_by(handle: u64, count: u32, write: impl FnOnce()) {
    // (Only while whole-heap passes are being made: the next one after a
    // pause looks at every slot anyway. The ids' heap is host memory whose
    // passes rely on `WRITTEN` notes rather than per-frame whole scans.)
    if !super::direct::in_id_heap(handle)
        && !notes_kept(
            super::stats::C.frames.load(Relaxed),
            PICKED.load(Relaxed),
            heap_regions() != 0,
        )
    {
        return write();
    }
    let mirrored = {
        let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
        ranges
            .iter()
            .any(|&(start, end)| (start..end).contains(&handle))
    };
    if !mirrored {
        return write();
    }
    // (Stage 3 of direct bind: the title's own heap is passed over only for what still
    // reads its mirror, a hand-written kernel that picks from the heap. While nothing
    // does, its writes are not noted: the notes would only pile up. The pass that comes
    // after such a pause looks at every slot: `LOST`.)
    if super::direct::stage3()
        && !super::direct::in_id_heap(handle)
        && super::stats::C
            .frames
            .load(Relaxed)
            .saturating_sub(PICKED_TITLE.load(Relaxed))
            > 2
    {
        if !NOTES_DROPPED.swap(true, Relaxed) {
            LOST.fetch_add(1, Relaxed);
        }
        return write();
    }
    let mut written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    write();
    if written.len() >= 1 << 20 {
        written.clear();
        LOST.fetch_add(1, Relaxed);
    }
    written.push((handle, count));
}

/// Of the mirrored view heaps, the one whose range holds `handle` (its
/// title heap, and the mirror); and every mirrored heap's range, as text,
/// for a log line that says where a handle is not.
pub(crate) fn containing(handle: u64) -> (Option<(usize, Arc<Mirror>)>, String) {
    let mirrors = MIRRORS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mirrors) = mirrors.as_ref() else {
        return (None, String::new());
    };
    let step = |m: &Mirror| if m.samplers { 16u64 } else { 32 };
    let found = mirrors
        .iter()
        .find(|(_, m)| !m.samplers && m.index(handle).is_some())
        .map(|(h, m)| (*h, m.clone()));
    let ranges = mirrors
        .iter()
        .map(|(h, m)| {
            format!(
                "{h:x}:{:x}..{:x}{}",
                m.start,
                m.start + u64::from(m.count) * step(m),
                if m.samplers { "s" } else { "" }
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    (found, ranges)
}

/// The mirror of title heap `heap`, made at its first use by a draw.
pub(crate) fn of(host: &Host, heap: usize) -> Option<Arc<Mirror>> {
    if heap == 0 {
        return None;
    }
    let title = crate::descriptor::heap(heap as This);
    let (start, count, samplers) = (title.start, title.count(), title.samplers());
    let mut mirrors = MIRRORS.lock().unwrap_or_else(|e| e.into_inner());
    let mirrors = mirrors.get_or_insert_with(HashMap::new);
    if let Some(found) = mirrors.get(&heap)
        && (found.start, found.count, found.samplers) == (start, count, samplers)
    {
        return Some(found.clone());
    }
    // (A view heap gets the tail of the memory directory's views after
    // the title's entries: `super::directory`.)
    let tail = if samplers {
        0
    } else {
        super::directory::tail_slots()
    };
    let buf_opts = super::shared_buffer_options();
    let buffer = host
        .device
        .newBufferWithLength_options((count + tail).max(1) as usize * ENTRY, buf_opts)?;
    let strides = if samplers {
        None
    } else {
        Some(Shared(host.device.newBufferWithLength_options(
            victory_shader::emit::SLOT_STRIDES_COUNT as usize * 4,
            buf_opts,
        )?))
    };
    tracing::info!(
        heap = format_args!("{heap:#x}"),
        count,
        samplers,
        mb = (count as usize * ENTRY) >> 20,
        "descriptor heap mirrored for the converter's shaders (entries are made as draws read them)"
    );
    // Every entry starts as the null one.
    let null = nulls(host)?.entry(samplers);
    // SAFETY: the buffer holds `count` entries of three words.
    unsafe {
        std::slice::from_raw_parts_mut(
            buffer.contents().as_ptr().cast::<[u64; 3]>(),
            (count + tail).max(1) as usize,
        )
    }
    .fill(null);
    let mirror = Arc::new(Mirror {
        buffer: Shared(buffer),
        strides,
        start,
        count,
        samplers,
        slots: Mutex::new(Slots {
            keys: vec![0; count as usize],
            piece: vec![0; count as usize],
            by_table: vec![0; count as usize],
            has_kept: vec![0; (count as usize).div_ceil(64)],
            ..Default::default()
        }),
        tail,
        tail_generation: std::sync::atomic::AtomicU64::new(0),
        transient: std::sync::OnceLock::new(),
        samplers_epoch: std::sync::atomic::AtomicU64::new(0),
        lazy_uav_count: std::sync::atomic::AtomicUsize::new(0),
        lazy_uav_gen: std::sync::atomic::AtomicU64::new(0),
        used: (0..if samplers { 0 } else { count })
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect(),
        ids: false,
    });
    if samplers {
        mirror.sync_samplers(host, 0);
    }
    // (Stage 3 of direct bind: the stride words are written from the records, by
    // whoever writes a record; the bind does not sync this mirror.)
    if let Some(strides) = &mirror.strides {
        super::direct::heap_strides(start, strides);
    }
    mirrors.insert(heap, mirror.clone());
    if !samplers {
        RANGES
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push((start, start + u64::from(count) * 32));
    }
    Some(mirror)
}

static IDS: std::sync::OnceLock<Option<Arc<Mirror>>> = std::sync::OnceLock::new();

/// The mirror of the ids' own heap, if it has been made ([`of_ids`]).
fn ids_made() -> Option<&'static Arc<Mirror>> {
    IDS.get().and_then(Option::as_ref)
}

/// `XH_GPU_DIRECT_BIND=stage3`: the mirror of the ids' own heap (`direct::id_heap`), made
/// once. A mirror like any other (its textures are made, kept, held resident, evicted
/// and looked at once a frame by the same code), whose slots are view ids: its entry
/// `id` is published as entry `id` of the texture table ([`Mirror::write`]).
pub(crate) fn of_ids(host: &Host) -> Option<&'static Arc<Mirror>> {
    IDS.get_or_init(|| {
        let (start, count) = super::direct::id_heap();
        let buffer = host.device.newBufferWithLength_options(count as usize * ENTRY, super::shared_buffer_options())?;
        let null = nulls(host)?.entry(false);
        // SAFETY: the buffer holds `count` entries of three words.
        unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<[u64; 3]>(), count as usize) }.fill(null);
        let mirror = Arc::new(Mirror {
            buffer: Shared(buffer),
            strides: None,
            start,
            count,
            samplers: false,
            slots: Mutex::new(Slots {
                keys: vec![0; count as usize],
                piece: vec![0; count as usize],
                by_table: vec![0; count as usize],
                has_kept: vec![0; (count as usize).div_ceil(64)],
                ..Default::default()
            }),
            tail: 0,
            tail_generation: std::sync::atomic::AtomicU64::new(0),
            transient: std::sync::OnceLock::from(None),
            samplers_epoch: std::sync::atomic::AtomicU64::new(0),
            lazy_uav_count: std::sync::atomic::AtomicUsize::new(0),
            lazy_uav_gen: std::sync::atomic::AtomicU64::new(0),
            used: (0..count).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            ids: true,
        });
        MIRRORS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(usize::MAX, mirror.clone());
        RANGES.write().unwrap_or_else(|e| e.into_inner()).push((start, start + u64::from(count) * 32));
        tracing::info!(count, mb = (count as usize * ENTRY) >> 20, "direct bind, stage 3: the views' ids have a heap of their own, mirrored as a heap of the title's is: textures and typed buffers are published by id");
        Some(mirror)
    })
    .as_ref()
}

/// The title released a descriptor heap.
pub(crate) fn released(heap: usize) {
    if let Some(mirrors) = MIRRORS.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        && let Some(mirror) = mirrors.remove(&heap)
    {
        RANGES
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&(start, _)| start != mirror.start || mirror.samplers);
        if let Some(watch) = mirror
            .slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .watch
            .take()
            && watch != usize::MAX
        {
            xenora_host::services::memory::track::unwatch(watch);
        }
    }
}

/// What a record resolves to on the host.
enum Resolved {
    Null,
    /// A host-only `View::Unordered` texture whose Metal backing has not been
    /// materialized yet, encountered during a whole-heap scan (`!from_table`):
    /// left unmade so unused pre-registered UAVs don't consume ~520 MB of VRAM,
    /// tracked in `Slots::lazy_uavs` so it auto-syncs as soon as the texture is
    /// materialized (by a render target, copy, SRV, or table binding).
    LazyUav(Arc<HostTexture>),
    Texture {
        texture: Arc<HostTexture>,
        view: Texture,
        writes: bool,
        min_lod: f32,
        clamp: Clamp,
    },
    /// Title memory `[at, at + len)`; `stride` as the table of strides
    /// holds it; `typed`: the DXGI format of a typed view's elements.
    Buffer {
        at: u64,
        len: u64,
        writes: bool,
        stride: u32,
        typed: Option<u32>,
    },
    Sampler(Sampler, f32),
}

fn lazy_uav() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !cfg!(test)
        && *ON.get_or_init(|| std::env::var("XH_GPU_LAZY_UAV").map_or(true, |v| v.trim() != "0"))
}

/// The words of a buffer view's description: first element, element
/// count, structure stride, whether raw, format.
fn buffer_words(d: &[u32], unordered: bool) -> (u64, u64, u32, bool, u32) {
    if unordered {
        (
            u64::from(d[2]) | u64::from(d[3]) << 32,
            u64::from(d[4]),
            d[5],
            d[8] & 1 != 0,
            d[0],
        )
    } else {
        (
            u64::from(d[4]) | u64::from(d[5]) << 32,
            u64::from(d[6]),
            d[7],
            d[8] & 1 != 0,
            d[0],
        )
    }
}

/// A buffer view of `total` bytes at `base`, described by `d`.
fn buffer_view(base: u64, total: u64, d: &[u32], unordered: bool) -> Resolved {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let (first, count, stride, raw, format) = buffer_words(d, unordered);
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    let unit = if stride > 0 {
        u64::from(stride)
    } else if raw {
        4
    } else {
        element
    };
    let offset = first.saturating_mul(unit);
    if unit == 0 || offset >= total {
        return Resolved::Null;
    }
    let len = count.saturating_mul(unit).min(total - offset);
    // As the console's descriptor holds it for indexed reads: the
    // structure's stride; raw: 1 (the index is the byte); typed: the
    // format's, with what kind of integers it holds.
    let kind = match (stride, raw, format) {
        (0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62) => VIEW_INTEGER,
        (0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    };
    let typed = (stride == 0 && !raw && element > 0).then_some(format);
    let stride = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        element as u32
    } | kind;
    Resolved::Buffer {
        at: base + offset,
        len,
        writes: unordered,
        stride,
        typed,
    }
}

/// The Metal type a shader view's description names (none: the texture's own).
fn stand_in_kind(desc: Option<&[u32; 10]>, texture: &HostTexture) -> MTLTextureType {
    match desc.map(|d| d[1]) {
        Some(2) => MTLTextureType::Type1D,
        Some(3) => MTLTextureType::Type1DArray,
        Some(4) => MTLTextureType::Type2D,
        Some(5) => MTLTextureType::Type2DArray,
        Some(6) => MTLTextureType::Type2DMultisample,
        Some(7) => MTLTextureType::Type2DMultisampleArray,
        Some(8) => MTLTextureType::Type3D,
        Some(9) => MTLTextureType::TypeCube,
        Some(10) => MTLTextureType::TypeCubeArray,
        _ => match (texture.depth > 1, texture.slices > 1, texture.samples > 1) {
            (true, ..) => MTLTextureType::Type3D,
            (_, true, false) => MTLTextureType::Type2DArray,
            (_, false, true) => MTLTextureType::Type2DMultisample,
            (_, true, true) => MTLTextureType::Type2DMultisampleArray,
            _ => MTLTextureType::Type2D,
        },
    }
}

/// Low 12 bits of D3D12's default `D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING` (0x1688): R, G, B, A.
const IDENTITY_SWIZZLE: u32 = 0x688;

/// Decode D3D12's `Shader4ComponentMapping` (`d[2]`) into `(key, Option<MTLTextureSwizzleChannels>)`.
/// Returns `(IDENTITY_SWIZZLE, None)` when the mapping is identity (or unset/0).
fn component_mapping(raw: u32) -> (u32, Option<MTLTextureSwizzleChannels>) {
    if raw == 0 || (raw & 0xfff) == IDENTITY_SWIZZLE {
        return (IDENTITY_SWIZZLE, None);
    }
    let ch = |shift: u32, fallback: MTLTextureSwizzle| match (raw >> shift) & 7 {
        0 => MTLTextureSwizzle::Red,
        1 => MTLTextureSwizzle::Green,
        2 => MTLTextureSwizzle::Blue,
        3 => MTLTextureSwizzle::Alpha,
        4 => MTLTextureSwizzle::Zero,
        5 => MTLTextureSwizzle::One,
        _ => fallback,
    };
    let channels = MTLTextureSwizzleChannels {
        red: ch(0, MTLTextureSwizzle::Red),
        green: ch(3, MTLTextureSwizzle::Green),
        blue: ch(6, MTLTextureSwizzle::Blue),
        alpha: ch(9, MTLTextureSwizzle::Alpha),
    };
    let is_id = channels.red == MTLTextureSwizzle::Red
        && channels.green == MTLTextureSwizzle::Green
        && channels.blue == MTLTextureSwizzle::Blue
        && channels.alpha == MTLTextureSwizzle::Alpha;
    if is_id {
        (IDENTITY_SWIZZLE, None)
    } else {
        (raw & 0xfff, Some(channels))
    }
}

/// Whether `a` and `b` are linear/sRGB or UNORM/SNORM twins in the same Metal pixel format view family.
/// Allows linear UAVs/SRVs over sRGB targets (`RGBA8`/`BGRA8`/`BC1`/`BC2`/`BC3`/`BC7`) and
/// UNORM↔SNORM normal/data views (`BC4`/`BC5`/`RG8`/`RG16`/`RGBA8`).
fn srgb_alias(a: MTLPixelFormat, b: MTLPixelFormat) -> bool {
    matches!(
        (a, b),
        (MTLPixelFormat::RGBA8Unorm_sRGB, MTLPixelFormat::RGBA8Unorm)
            | (MTLPixelFormat::RGBA8Unorm, MTLPixelFormat::RGBA8Unorm_sRGB)
            | (MTLPixelFormat::RGBA8Unorm, MTLPixelFormat::RGBA8Snorm)
            | (MTLPixelFormat::RGBA8Snorm, MTLPixelFormat::RGBA8Unorm)
            | (MTLPixelFormat::BGRA8Unorm_sRGB, MTLPixelFormat::BGRA8Unorm)
            | (MTLPixelFormat::BGRA8Unorm, MTLPixelFormat::BGRA8Unorm_sRGB)
            | (MTLPixelFormat::RG8Unorm, MTLPixelFormat::RG8Snorm)
            | (MTLPixelFormat::RG8Snorm, MTLPixelFormat::RG8Unorm)
            | (MTLPixelFormat::RG16Unorm, MTLPixelFormat::RG16Snorm)
            | (MTLPixelFormat::RG16Snorm, MTLPixelFormat::RG16Unorm)
            | (MTLPixelFormat::BC1_RGBA_sRGB, MTLPixelFormat::BC1_RGBA)
            | (MTLPixelFormat::BC1_RGBA, MTLPixelFormat::BC1_RGBA_sRGB)
            | (MTLPixelFormat::BC2_RGBA_sRGB, MTLPixelFormat::BC2_RGBA)
            | (MTLPixelFormat::BC2_RGBA, MTLPixelFormat::BC2_RGBA_sRGB)
            | (MTLPixelFormat::BC3_RGBA_sRGB, MTLPixelFormat::BC3_RGBA)
            | (MTLPixelFormat::BC3_RGBA, MTLPixelFormat::BC3_RGBA_sRGB)
            | (MTLPixelFormat::BC4_RUnorm, MTLPixelFormat::BC4_RSnorm)
            | (MTLPixelFormat::BC4_RSnorm, MTLPixelFormat::BC4_RUnorm)
            | (MTLPixelFormat::BC5_RGUnorm, MTLPixelFormat::BC5_RGSnorm)
            | (MTLPixelFormat::BC5_RGSnorm, MTLPixelFormat::BC5_RGUnorm)
            | (
                MTLPixelFormat::BC7_RGBAUnorm_sRGB,
                MTLPixelFormat::BC7_RGBAUnorm
            )
            | (
                MTLPixelFormat::BC7_RGBAUnorm,
                MTLPixelFormat::BC7_RGBAUnorm_sRGB
            )
    )
}

/// Composes D3D12's `Shader4ComponentMapping` (`d[2]`) with the D3D12→Metal stencil channel
/// remap for `X32_TYPELESS_G8X24_UINT` / `X24_TYPELESS_G8_UINT`: D3D12 places stencil in
/// channel `.g` (1), whereas Metal's `X32_Stencil8` places stencil in channel `.r` (0).
fn stencil_component_mapping(raw: u32) -> (u32, MTLTextureSwizzleChannels) {
    let eff = if raw == 0 {
        IDENTITY_SWIZZLE
    } else {
        raw & 0xfff
    };
    let ch = |shift: u32, fallback: MTLTextureSwizzle| match (eff >> shift) & 7 {
        1 => MTLTextureSwizzle::Red,
        0 | 2 | 4 => MTLTextureSwizzle::Zero,
        3 | 5 => MTLTextureSwizzle::One,
        _ => fallback,
    };
    let channels = MTLTextureSwizzleChannels {
        red: ch(0, MTLTextureSwizzle::Zero),
        green: ch(3, MTLTextureSwizzle::Red),
        blue: ch(6, MTLTextureSwizzle::Zero),
        alpha: ch(9, MTLTextureSwizzle::One),
    };
    (0x1000 | eff, channels)
}

/// The view of `texture` a shader view's description names (none: all of
/// the texture, in its own format).
/// Views refused because their format cannot be a view of the texture's (below).
pub(crate) static VIEWS_OF_ANOTHER_FORMAT: AtomicU64 = AtomicU64::new(0);

/// Which block-compressed family a format is of (0: none). A view of one family over a
/// texture of another is one Metal aborts on.
fn block_family(format: MTLPixelFormat) -> u8 {
    match format {
        MTLPixelFormat::BC1_RGBA | MTLPixelFormat::BC1_RGBA_sRGB => 1,
        MTLPixelFormat::BC2_RGBA | MTLPixelFormat::BC2_RGBA_sRGB => 2,
        MTLPixelFormat::BC3_RGBA | MTLPixelFormat::BC3_RGBA_sRGB => 3,
        MTLPixelFormat::BC4_RUnorm | MTLPixelFormat::BC4_RSnorm => 4,
        MTLPixelFormat::BC5_RGUnorm | MTLPixelFormat::BC5_RGSnorm => 5,
        MTLPixelFormat::BC6H_RGBFloat | MTLPixelFormat::BC6H_RGBUfloat => 6,
        MTLPixelFormat::BC7_RGBAUnorm | MTLPixelFormat::BC7_RGBAUnorm_sRGB => 7,
        _ => 0,
    }
}

/// Whether a view in format `pixel` can be made of a texture in format `own` at all: the
/// same block-compressed family, and for two formats whose texel sizes are known the same
/// size. A record that names a view of a texture the title has since replaced in the same
/// memory (the record's slot freed, its words left) resolves to the NEW texture; a view
/// of the old format over it is what Metal's own check aborts the process on
/// ("source texture pixelFormat (BC3_RGBA_sRGB) not compatible with texture view
/// pixelFormat (BC5_RGUnorm)", run `s3_cell1`). Such a view reads nothing.
fn view_possible(pixel: MTLPixelFormat, own: MTLPixelFormat) -> bool {
    if pixel == own {
        return true;
    }
    let possible = block_family(pixel) == block_family(own)
        && !matches!((format::texel_bytes(pixel), format::texel_bytes(own)), (Some(a), Some(b)) if a != b);
    if !possible {
        let n = VIEWS_OF_ANOTHER_FORMAT.fetch_add(1, Relaxed);
        if n < 8 || (n + 1).is_power_of_two() {
            tracing::warn!(n = n + 1, view = ?pixel, texture = ?own, "a view in a format that cannot be a view of its texture (a record of a texture since replaced in the same memory): it reads nothing");
        }
    }
    possible
}

fn texture_view(texture: &HostTexture, desc: Option<&[u32; 10]>) -> Option<ShaderView> {
    // (`XH_GPU_DEPTH_TWIN`: a 16-bit view of a twinned depth plane reads the twin.)
    if let Some(view) = super::plane::shader(texture, desc) {
        return Some(ShaderView {
            view,
            min_lod: 0.0,
            clamp: Clamp::new(0.0, 0, 0),
        });
    }
    let Some(d) = desc else {
        // (All of the texture, from the first level the title's memory filled.)
        let resident = texture.resident_from();
        return Some(ShaderView {
            view: texture.texture().clone(),
            min_lod: resident as f32,
            clamp: Clamp::new(0.0, 0, resident),
        });
    };
    // Dimension, then first level, levels, first slice, slices, and the
    // word the minimum LOD is in.
    let (kind, first_level, levels, first_slice, slices, min_lod) = match d[1] {
        2 => (MTLTextureType::Type1D, d[4], d[5], 0, 1, d[6]),
        3 => (MTLTextureType::Type1DArray, d[4], d[5], d[6], d[7], d[8]),
        4 => (MTLTextureType::Type2D, d[4], d[5], 0, 1, d[7]),
        5 => (MTLTextureType::Type2DArray, d[4], d[5], d[6], d[7], d[9]),
        8 => (MTLTextureType::Type3D, d[4], d[5], 0, 1, d[6]),
        9 => (MTLTextureType::TypeCube, d[4], d[5], 0, 6, d[6]),
        10 => (
            MTLTextureType::TypeCubeArray,
            d[4],
            d[5],
            d[6],
            d[7].saturating_mul(6),
            d[8],
        ),
        // Multisampled: the texture as it is.
        6 | 7 => {
            return Some(ShaderView {
                view: texture.texture().clone(),
                min_lod: 0.0,
                clamp: Clamp::new(0.0, 0, 0),
            });
        }
        _ => return None,
    };
    let own = texture.texture().textureType();
    // A one-dimensional target is a 2D texture one texel high on the host.
    let kind = match (kind, own) {
        (MTLTextureType::Type1D, MTLTextureType::Type2D | MTLTextureType::Type2DArray) => {
            MTLTextureType::Type2D
        }
        (MTLTextureType::Type1DArray, MTLTextureType::Type2D | MTLTextureType::Type2DArray) => {
            MTLTextureType::Type2DArray
        }
        (kind, _) => kind,
    };
    if (kind == MTLTextureType::Type3D) != (own == MTLTextureType::Type3D) || texture.samples > 1 {
        return None;
    }
    // (Title levels to the host's: its largest `skip` are not there.)
    let skip = texture.skip;
    let title_end = first_level.saturating_add(levels.max(1));
    let below = skip.saturating_sub(first_level);
    let first_level = first_level.saturating_sub(skip);
    let levels = title_end
        .saturating_sub(skip)
        .saturating_sub(first_level)
        .max(1);
    let min_lod_word = f32::from_bits(min_lod);
    let min_lod = if below > 0 && min_lod_word.is_finite() {
        (min_lod_word - below as f32).max(0.0).to_bits()
    } else {
        min_lod
    };
    if first_level >= texture.mips || first_slice >= texture.slices {
        return None;
    }
    let levels = levels.min(texture.mips - first_level).max(1);
    let slices = if kind == MTLTextureType::Type3D {
        1
    } else {
        slices.min(texture.slices - first_slice).max(1)
    };
    if matches!(
        kind,
        MTLTextureType::TypeCube | MTLTextureType::TypeCubeArray
    ) && (slices < 6 || slices % 6 != 0)
    {
        return None;
    }
    // The stencil plane of a depth-stencil texture has a format of its own.
    let stencil_plane = matches!(d[0], 22 | 47);
    let pixel = if stencil_plane && texture.format.metal == MTLPixelFormat::Depth32Float_Stencil8 {
        MTLPixelFormat::X32_Stencil8
    } else if stencil_plane {
        return None;
    } else {
        format::of_view(d[0], texture.format, false)
    };
    let (swizzle_key, swizzle) = if stencil_plane {
        let (key, sw) = stencil_component_mapping(d[2]);
        (key, Some(sw))
    } else {
        component_mapping(d[2])
    };
    let whole = pixel == texture.format.metal
        && kind == own
        && first_level == 0
        && levels == texture.mips
        && first_slice == 0
        && slices == texture.slices
        && swizzle.is_none();
    let base = f32::from_bits(min_lod);
    let base = if base.is_finite() { base.max(0.0) } else { 0.0 };
    // Not below the first level the title's memory filled: the larger ones
    // hold garbage on the host (the blocky noise over the world). (The
    // entry is made again when that level changes: `Clamp`.)
    let resident = texture.resident_from();
    let clamp = Clamp::new(base, first_level, resident);
    let min_lod = clamp.min_lod(resident);
    if whole {
        return Some(ShaderView {
            view: texture.texture().clone(),
            min_lod,
            clamp,
        });
    }
    let same_size_alias = texture
        .texture()
        .usage()
        .contains(objc2_metal::MTLTextureUsage::PixelFormatView)
        && format::texel_bytes(pixel).is_some()
        && format::texel_bytes(pixel) == format::texel_bytes(texture.format.metal);
    if pixel != texture.format.metal
        && !texture.format.typeless
        && texture.format.class != Class::DepthStencil
        && !srgb_alias(texture.format.metal, pixel)
        && !same_size_alias
    {
        // Made without the right to be viewed in another format.
        return None;
    }
    if texture.format.class != Class::DepthStencil
        && !stencil_plane
        && !view_possible(pixel, texture.format.metal)
    {
        return None;
    }
    let view = texture.shaped_view(
        pixel,
        kind,
        (first_level, levels),
        (first_slice, slices),
        swizzle_key,
        || {
            // SAFETY: the ranges were checked against the texture's levels and
            // slices, and the type against its own.
            unsafe {
                match swizzle {
                    Some(sw) => texture
                        .texture()
                        .newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(
                            pixel,
                            kind,
                            NSRange {
                                location: first_level as usize,
                                length: levels as usize,
                            },
                            NSRange {
                                location: first_slice as usize,
                                length: slices as usize,
                            },
                            sw,
                        ),
                    None => texture
                        .texture()
                        .newTextureViewWithPixelFormat_textureType_levels_slices(
                            pixel,
                            kind,
                            NSRange {
                                location: first_level as usize,
                                length: levels as usize,
                            },
                            NSRange {
                                location: first_slice as usize,
                                length: slices as usize,
                            },
                        ),
                }
            }
            .map(Shared)
        },
    )?;
    Some(ShaderView {
        view,
        min_lod,
        clamp,
    })
}

/// The one level of `texture` an unordered access view's description
/// names.
fn unordered_view(host: &Host, texture: &HostTexture, desc: Option<&[u32; 10]>) -> Option<Texture> {
    texture.mark_shader_viewed();
    // (`XH_GPU_DEPTH_TWIN`: unordered access to a twinned depth plane is to the twin.)
    if let Some(view) = super::plane::unordered(texture, desc) {
        return Some(view);
    }
    if let Some(view) = super::plane::unordered_r16_depth(host, texture, desc) {
        return Some(view);
    }
    if texture.format.class != Class::Color || texture.samples > 1 {
        return None;
    }
    let Some(d) = desc else {
        if texture.mips == 1 {
            texture.used(1);
            return Some(texture.texture().clone());
        }
        return None;
    };
    // (D3D12's 2 and 3 are 1D and 1D arrays: 1D on the host when the
    // texture is, `textures::unordered_1d`; else views of a 2D one.)
    let own = texture.kind;
    let own_1d = matches!(own, MTLTextureType::Type1D | MTLTextureType::Type1DArray);
    let (kind, level, first_slice, slices) = match d[1] {
        2 if own_1d => (MTLTextureType::Type1D, d[2], 0, 1),
        3 if own_1d => (MTLTextureType::Type1DArray, d[2], d[3], d[4]),
        2 | 4 => (MTLTextureType::Type2D, d[2], 0, 1),
        3 | 5 => (MTLTextureType::Type2DArray, d[2], d[3], d[4]),
        8 => (MTLTextureType::Type3D, d[2], 0, 1),
        _ => return None,
    };
    if (kind == MTLTextureType::Type3D) != (own == MTLTextureType::Type3D)
        || level >= texture.mips
        || first_slice >= texture.slices
    {
        return None;
    }
    let slices = if kind == MTLTextureType::Type3D {
        1
    } else {
        slices.min(texture.slices - first_slice).max(1)
    };
    let pixel = format::of_view(d[0], texture.format, false);
    if pixel == texture.format.metal
        && kind == own
        && texture.mips == 1
        && first_slice == 0
        && slices == texture.slices
    {
        texture.used(1);
        return Some(texture.texture().clone());
    }
    if pixel != texture.format.metal
        && !texture.format.typeless
        && !srgb_alias(texture.format.metal, pixel)
    {
        return None;
    }
    if !view_possible(pixel, texture.format.metal) {
        return None;
    }
    texture.shaped_view(
        pixel,
        kind,
        (level, 1),
        (first_slice, slices),
        IDENTITY_SWIZZLE,
        || {
            // SAFETY: level and slices were checked against the texture.
            unsafe {
                texture
                    .texture()
                    .newTextureViewWithPixelFormat_textureType_levels_slices(
                        pixel,
                        kind,
                        NSRange {
                            location: level as usize,
                            length: 1,
                        },
                        NSRange {
                            location: first_slice as usize,
                            length: slices as usize,
                        },
                    )
            }
            .map(Shared)
        },
    )
}

/// The entry of a shader view of `texture` (a stand-in while it is a
/// host-only texture not made yet).
fn shader_entry(
    host: &Host,
    texture: Arc<HostTexture>,
    desc: Option<&[u32; 10]>,
    make_textures: bool,
) -> Resolved {
    texture.mark_shader_viewed();
    if make_textures {
        texture.for_draw();
    }
    // A host-only texture not made yet has had nothing written to it: its
    // reads are zeros, a stand-in's (`textures::stand_in`), and it is not
    // made for this (run wj1: the mirror's syncs made all 1,179).
    if texture.host_only && texture.made().is_none() && texture.twin.is_none() {
        let kind = stand_in_kind(desc, &texture);
        let pixel = desc.map_or(texture.format.metal, |d| {
            format::of_view(d[0], texture.format, false)
        });
        if let Some(view) =
            textures::stand_in(host, kind, pixel, texture.format.class, texture.samples)
        {
            return Resolved::Texture {
                texture,
                view,
                writes: false,
                min_lod: 0.0,
                clamp: Clamp::new(0.0, 0, 0),
            };
        }
    }
    match texture_view(&texture, desc) {
        Some(v) => Resolved::Texture {
            texture,
            view: v.view,
            writes: false,
            min_lod: v.min_lod,
            clamp: v.clamp,
        },
        None => Resolved::Null,
    }
}

/// What the view the title recorded is on the host. `make_textures`: host
/// textures are made (and filled) for it; else only one that exists
/// already is used. `from_table`: true when bound explicitly by a draw or
/// compute table (false during whole-heap scans).
fn resolve(host: &Host, view: &View, make_textures: bool, from_table: bool) -> Resolved {
    let texture_of = |resource: usize| {
        if make_textures {
            textures::of(host, resource as This)
        } else {
            textures::existing(resource as This)
        }
    };
    let shader_view = |texture: Arc<HostTexture>, desc: Option<&[u32; 10]>| {
        shader_entry(host, texture, desc, make_textures)
    };
    if let Some(buffer) = buffer_of(view) {
        return buffer;
    }
    match view {
        View::Constant(..) => Resolved::Null,
        View::Shader(resource, desc) => match texture_of(*resource) {
            Some(texture) => shader_view(texture, desc.as_ref()),
            None => Resolved::Null,
        },
        View::Unordered(resource, _counter, desc) => match texture_of(*resource) {
            Some(texture)
                if !from_table && lazy_uav() && texture.host_only && texture.made().is_none() =>
            {
                Resolved::LazyUav(texture)
            }
            Some(texture) => match unordered_view(host, &texture, desc.as_ref()) {
                Some(view) => Resolved::Texture {
                    texture,
                    view,
                    writes: true,
                    min_lod: 0.0,
                    clamp: Clamp::new(0.0, 0, 0),
                },
                None => Resolved::Null,
            },
            None => Resolved::Null,
        },
        View::Sampler(words) => {
            let desc = sampler::Desc::of_words(words);
            sampler::state(host, &desc).map_or(Resolved::Null, |s| Resolved::Sampler(s, desc.bias))
        }
        View::ConsoleSampler(words) => {
            let desc = sampler::Desc::of_console(words);
            sampler::state(host, &desc).map_or(Resolved::Null, |s| Resolved::Sampler(s, desc.bias))
        }
        View::Placed(unordered, resource, desc) => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: Option<&[u32; 10]> = desc[..10].try_into().ok();
            // (Over the memory of a texture the host writes it is a view of
            // that texture, which costs nothing and may be written too:
            // `HostTexture::alias`.)
            let over_written = textures::host_written_at(address);
            if *unordered {
                let made = over_written
                    .then(|| textures::placed(host, address, resource))
                    .flatten()
                    .filter(|t| t.is_alias());
                if let Some(ref texture) = made
                    && !from_table
                    && lazy_uav()
                    && texture.host_only
                    && texture.made().is_none()
                {
                    return Resolved::LazyUav(texture.clone());
                }
                return match made
                    .and_then(|texture| Some((unordered_view(host, &texture, words)?, texture)))
                {
                    Some((view, texture)) => Resolved::Texture {
                        texture,
                        view,
                        writes: true,
                        min_lod: 0.0,
                        clamp: Clamp::new(0.0, 0, 0),
                    },
                    None => {
                        static SAID: AtomicU64 = AtomicU64::new(0);
                        if SAID.fetch_add(1, Relaxed) < 6 {
                            tracing::warn!(
                                address = format_args!("{address:#x}"),
                                format = desc[0],
                                over_written,
                                "an unordered view placed in memory: null (its writes are dropped; one of the first)"
                            );
                        }
                        Resolved::Null
                    }
                };
            }
            if !make_textures && !over_written {
                return Resolved::Null;
            }
            match textures::placed(host, address, resource) {
                Some(texture) => shader_view(texture, words),
                None => Resolved::Null,
            }
        }
    }
}

/// The texture-buffer view of the `len` bytes at `offset` of `buffer`, in
/// DXGI format `dxgi`: what the converter's typed buffer loads and stores
/// read. With it the element of the view its first texel is (the view may
/// have to begin before the bytes, on the alignment Metal asks for).
fn typed_view(
    host: &Host,
    buffer: &Buffer,
    offset: usize,
    len: u64,
    dxgi: u32,
    writes: bool,
) -> Option<(Texture, u64)> {
    use objc2_metal::{MTLResource, MTLTextureDescriptor, MTLTextureUsage};
    let pixel = format::of(dxgi, false)
        .filter(|f| f.exact && !f.typeless && f.class == Class::Color)?
        .metal;
    let element = format::texel_bytes(pixel)? as usize;
    let alignment = host
        .device
        .minimumTextureBufferAlignmentForPixelFormat(pixel)
        .max(1);
    let start = offset / alignment * alignment;
    let before = offset - start;
    let elements = (len as usize + before) / element;
    if before % element != 0 || before / element > 255 || elements == 0 || elements > 1 << 27 {
        return None;
    }
    let usage = if writes {
        MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite
    } else {
        MTLTextureUsage::ShaderRead
    };
    // SAFETY: a width checked above; Metal answers nil to what it cannot view.
    let descriptor = unsafe {
        MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(
            pixel,
            elements,
            buffer.resourceOptions(),
            usage,
        )
    };
    let bytes = (elements * element).next_multiple_of(alignment);
    if start + bytes > buffer.length() {
        return None;
    }
    let view = buffer.newTextureWithDescriptor_offset_bytesPerRow(&descriptor, start, bytes)?;
    cost::TYPED_VIEWS.fetch_add(1, Relaxed);
    Some((Shared(view), (before / element) as u64))
}

/// Expands a read-only `DXGI_FORMAT_R32G32B32_FLOAT` (`dxgi == 6`) typed buffer
/// view (`elements` packed `float3`s = 12 bytes/element) into a private
/// `StorageModeShared` shadow buffer in `MTLPixelFormatRGBA32Float`
/// (`(x, y, z, 1.0)` = 16 bytes/element) with a matching texture-buffer view.
/// Metal has no 96-bit `RGB32Float` pixel format for texture buffers, so without
/// this shadow view every typed load from an `R32G32B32_FLOAT` SRV reads zero.
fn typed_view_rgb32f(
    host: &Host,
    buffer: &Buffer,
    offset: usize,
    len: u64,
) -> Option<(Texture, Buffer)> {
    use objc2_metal::{
        MTLBuffer, MTLDevice, MTLPixelFormat, MTLResource, MTLResourceOptions, MTLStorageMode,
        MTLTextureDescriptor, MTLTextureUsage,
    };
    if buffer.storageMode() != MTLStorageMode::Shared {
        return None;
    }
    let elements = (len as usize) / 12;
    let src_bytes = elements.checked_mul(12)?;
    if elements == 0 || elements > (1 << 27) || offset.checked_add(src_bytes)? > buffer.length() {
        return None;
    }
    let pixel = MTLPixelFormat::RGBA32Float;
    let alignment = host
        .device
        .minimumTextureBufferAlignmentForPixelFormat(pixel)
        .max(16);
    let dst_bytes = elements.checked_mul(16)?.next_multiple_of(alignment);
    let shadow = host
        .device
        .newBufferWithLength_options(dst_bytes, super::shared_buffer_options())?;
    // SAFETY: `offset + elements * 12 <= buffer.length()` and `elements * 16 <= dst_bytes`,
    // both buffers are `StorageModeShared`, and unaligned reads handle arbitrary 4-byte offsets.
    unsafe {
        let src = buffer.contents().as_ptr().cast::<u8>().add(offset);
        let dst = shadow.contents().as_ptr().cast::<[u32; 4]>();
        for i in 0..elements {
            let p = src.add(i * 12).cast::<u32>();
            let x = p.read_unaligned();
            let y = p.add(1).read_unaligned();
            let z = p.add(2).read_unaligned();
            dst.add(i).write([x, y, z, 1.0f32.to_bits()]);
        }
    }
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, Relaxed) {
        let sample_n = elements.min(6);
        let mut sample = Vec::with_capacity(sample_n);
        unsafe {
            let dst = shadow.contents().as_ptr().cast::<[f32; 4]>();
            for i in 0..sample_n {
                let v = dst.add(i).read();
                sample.push((v[0], v[1], v[2]));
            }
        }
        tracing::info!(
            dxgi = 6,
            offset,
            len,
            elements,
            ?sample,
            "built RGBA32Float shadow texture-buffer view for R32G32B32_FLOAT typed SRV"
        );
    }
    // SAFETY: `elements` checked above and `dst_bytes <= shadow.length()`.
    let descriptor = unsafe {
        MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(
            pixel,
            elements,
            shadow.resourceOptions(),
            MTLTextureUsage::ShaderRead,
        )
    };
    let view = shadow.newTextureWithDescriptor_offset_bytesPerRow(&descriptor, 0, dst_bytes)?;
    cost::TYPED_VIEWS.fetch_add(1, Relaxed);
    Some((Shared(view), Shared(shadow)))
}

/// Checks whether the `R32G32B32_FLOAT` source slice in `buffer` at `offset`
/// still matches the `(x, y, z, 1.0)` elements stored in `shadow`.
fn rgb32f_matches(buffer: &Buffer, offset: usize, len: u64, shadow: &Buffer) -> bool {
    use objc2_metal::{MTLBuffer, MTLResource, MTLStorageMode};
    if buffer.storageMode() != MTLStorageMode::Shared {
        return false;
    }
    let elements = (len as usize) / 12;
    let Some(src_bytes) = elements.checked_mul(12) else {
        return false;
    };
    let Some(dst_bytes) = elements.checked_mul(16) else {
        return false;
    };
    if elements == 0
        || offset
            .checked_add(src_bytes)
            .is_none_or(|end| end > buffer.length())
        || dst_bytes > shadow.length()
    {
        return false;
    }
    unsafe {
        let src = buffer.contents().as_ptr().cast::<u8>().add(offset);
        let dst = shadow.contents().as_ptr().cast::<[u32; 4]>();
        for i in 0..elements {
            let p = src.add(i * 12).cast::<u32>();
            let cur = dst.add(i).read();
            if cur[0] != p.read_unaligned()
                || cur[1] != p.add(1).read_unaligned()
                || cur[2] != p.add(2).read_unaligned()
            {
                return false;
            }
        }
    }
    true
}

/// A typed buffer view that got no texture-buffer view ([`typed_view`]
/// answered none: a format Metal has no exact one for, an offset off the
/// element, past the buffer's end): the converter's typed loads through it
/// read nothing and its typed stores are dropped. Said once per format.
fn typed_view_missing(dxgi: u32, offset: usize, len: u64, writes: bool) {
    static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&dxgi) {
        seen.push(dxgi);
        tracing::warn!(
            dxgi,
            offset,
            len,
            writes,
            "a typed buffer view without a texture-buffer view: its typed loads read nothing, its typed stores are dropped (first of its format)"
        );
    }
}

/// What a view of buffer memory is on the host; `None` for a view of
/// anything else.
fn buffer_of(view: &View) -> Option<Resolved> {
    const BUFFER: u32 = 1;
    Some(match view {
        &View::Constant(address, size) if address != 0 && size != 0 => Resolved::Buffer {
            at: address,
            len: u64::from(size),
            writes: false,
            stride: 0,
            typed: None,
        },
        View::Constant(..) => Resolved::Null,
        // A ray-tracing acceleration structure's view
        // (`D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`): no
        // resource, the structure's address in the description's union
        // (dwords 4 and 5). Only
        // with `XH_GPU_EMPTY_BVH=real` (before, such entries were null).
        &View::Shader(_, Some(d))
            if d[1] == 11 && (super::directory::enabled() || super::rt_accel::on()) =>
        {
            let at = u64::from(d[4]) | u64::from(d[5]) << 32;
            if at == 0 {
                Resolved::Null
            } else {
                // (4 KiB: the tracers walk the structure through the memory
                // directory, never through this entry; as long as its buffer,
                // every heap sync wrapped up to 64 MiB a structure, run sp2.)
                Resolved::Buffer {
                    at,
                    len: 4096,
                    writes: false,
                    stride: 1,
                    typed: None,
                }
            }
        }
        View::Shader(resource, desc) | View::Unordered(resource, _, desc) => {
            let (data, total) = crate::resource::buffer_bytes(*resource as This)?;
            match desc {
                Some(d) if d[1] == BUFFER => {
                    buffer_view(data as u64, total, d, matches!(view, View::Unordered(..)))
                }
                _ => Resolved::Null,
            }
        }
        View::Placed(unordered, resource, desc) if resource[0] == BUFFER => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            // The resource description's width.
            let total = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            if address == 0 {
                Resolved::Null
            } else {
                buffer_view(address, total, &desc[..10], *unordered)
            }
        }
        _ => return None,
    })
}

/// For `super::direct`: `view` as a buffer view, as the mirror resolves one: `None` if it
/// is none (a texture's, a sampler's); `Some(None)` a buffer view of nothing; else its
/// title address, length, whether it is unordered access, its stride word and a typed
/// view's format.
pub(crate) fn direct_buffer(view: &View) -> Option<Option<(u64, u64, bool, u32, Option<u32>)>> {
    match buffer_of(view)? {
        Resolved::Buffer {
            at,
            len,
            writes,
            stride,
            typed,
        } => Some(Some((at, len, writes, stride, typed))),
        _ => Some(None),
    }
}

/// The title address and length of the buffer view the title recorded at
/// `handle`, if it is one.
pub(crate) fn buffer_range(handle: u64) -> Option<(u64, u64)> {
    match buffer_of(&crate::descriptor::view(handle)?) {
        Some(Resolved::Buffer { at, len, .. }) => Some((at, len)),
        _ => None,
    }
}

/// As [`buffer_range`], with a typed view's element format (its DXGI number).
pub(crate) fn buffer_typed(handle: u64) -> Option<(u64, u64, Option<u32>)> {
    match buffer_of(&crate::descriptor::view(handle)?) {
        Some(Resolved::Buffer { at, len, typed, .. }) => Some((at, len, typed)),
        _ => None,
    }
}

/// The entries of a heap the title did not bind: all null.
pub(crate) fn unbound(host: &Host) -> Option<Buffer> {
    let null = nulls(host)?.view();
    let buffer = host
        .device
        .newBufferWithLength_options(170 * ENTRY, super::shared_buffer_options())?;
    // SAFETY: the buffer holds 170 entries of three words.
    unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<[u64; 3]>(), 170) }
        .fill(null);
    Some(Shared(buffer))
}

/// Where the bytes of the buffer view the title recorded at `handle` are
/// in its memory, and how many.
pub(crate) fn buffer_at(handle: u64) -> Option<(u64, u64)> {
    match buffer_of(&crate::descriptor::view(handle)?) {
        Some(Resolved::Buffer { at, len, .. }) => Some((at, len)),
        _ => None,
    }
}

impl Mirror {
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The mirror's lock; a wait for it is counted and timed
    /// ([`SLOTS_LOCK_WAITS`]: nothing is measured when it is free).
    fn lock_slots(&self) -> std::sync::MutexGuard<'_, Slots> {
        match self.slots.try_lock() {
            Ok(slots) => slots,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = std::time::Instant::now();
                let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
                SLOTS_LOCK_WAITS.fetch_add(1, Relaxed);
                SLOTS_LOCK_WAIT_NANOS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
                slots
            }
        }
    }

    /// Whether this mirror puts the textures its entries point at into its own residency
    /// set. Stage 3 of direct bind: the mirror of the ids' heap does, for every view;
    /// the mirror of the title's heap (passed over still for the hand-written kernels
    /// that read it) does not, so that no texture is a member of two sets: an entry of
    /// it is written once the ids' mirror has the texture resident ([`Mirror::committed`]).
    fn owns_textures(&self) -> bool {
        self.ids || !super::direct::stage3()
    }

    /// [`Slots::texture_committed`] for a mirror that owns its textures; for one that
    /// does not, whether the ids' mirror has `texture` resident.
    fn committed(&self, slots: &Slots, texture: &HostTexture, view: &Texture) -> bool {
        if self.owns_textures() {
            return slots.texture_committed(texture, view);
        }
        if texture.heap_resident() {
            return true;
        }
        let Some(ids) = ids_made() else { return false };
        let ids = ids.lock_slots();
        ids.residency.is_some() && ids.texture_committed(texture, view)
    }

    /// Stage 3 of direct bind, the mirror of the title's heap, before the first program
    /// that picks from the heap has run (the front end: binds still go by page through
    /// this mirror, `draw.rs`): a texture the title fills piece by piece and a draw only
    /// reads (the logo video's planes), or one the host renders (the target the planes
    /// are composed into, read by the next draw), that no residency set vouches for. Its entry is
    /// written, not held back as null, and the bind names it to each encoder that reads
    /// it (`Use::Texture`), as a mirror that owns no residency set did before stage 3.
    /// Never true once a program has picked from the heap (in game): from then on this
    /// mirror is not bound through, and the table's entries are reset as the front
    /// end's ids are given back (`direct.rs`). `XH_GPU_FRONT_VIDEO=0`: off.
    fn front_video(
        &self,
        slots: &Slots,
        texture: &HostTexture,
        view: &Texture,
        writes: bool,
    ) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !self.ids
            && !self.samplers
            && super::direct::stage3()
            && !super::direct::ever_picked()
            && ((!writes
                && (texture.host_only || texture.written_piecewise())
                && *ON.get_or_init(|| {
                    std::env::var("XH_GPU_FRONT_VIDEO").map_or(true, |v| v.trim() != "0")
                }))
                || front_all())
            && !self.committed(slots, texture, view)
    }

    /// `XH_GPU_FRONT_VIDEO_LOG=1`: what this mirror (the title's, stage 3, before the
    /// first heap picker) decides for each texture a bind asks about, the first two times
    /// for each texture and slot from frame 440, 400 lines at most.
    fn front_log(
        &self,
        slots: &Slots,
        index: u32,
        texture: &HostTexture,
        view: &Texture,
        writes: bool,
        path: &str,
        front: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if self.ids
            || self.samplers
            || !*ON.get_or_init(|| {
                std::env::var("XH_GPU_FRONT_VIDEO_LOG").is_ok_and(|v| v.trim() == "1")
            })
            || !super::direct::stage3()
            || super::direct::ever_picked()
        {
            return;
        }
        let frame = super::stats::C.frames.load(Relaxed);
        if frame < 440 {
            return;
        }
        static SEEN: Mutex<Option<std::collections::HashMap<(u32, usize), u32>>> = Mutex::new(None);
        static LINES: AtomicU64 = AtomicU64::new(0);
        {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let n = seen
                .get_or_insert_with(Default::default)
                .entry((index, texture as *const HostTexture as usize))
                .or_insert(0);
            *n += 1;
            if *n > 2 {
                return;
            }
        }
        if LINES.fetch_add(1, Relaxed) >= 400 {
            return;
        }
        tracing::info!(
            frame,
            index,
            path,
            front,
            texture = format_args!("{:#x}", texture as *const HostTexture as usize),
            size = format_args!("{}x{}", texture.width, texture.height),
            dxgi = texture.dxgi,
            mips = texture.mips,
            writes,
            host_only = texture.host_only,
            piecewise = texture.written_piecewise(),
            heap_resident = texture.heap_resident(),
            committed = self.committed(slots, texture, view),
            held_back = slots.held_back.contains(&index),
            stand_in = textures::is_stand_in(view),
            made = texture.made().is_some(),
            view_id = format_args!("{:#x}", view.gpuResourceID().to_raw()),
            entry = format_args!("{:#x}", self.read(index)[1]),
            "front video log"
        );
    }

    /// The descriptor index of `handle`, if it lies in this heap.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = if self.samplers { 16 } else { 32 };
        let index = handle.checked_sub(self.start)? / step;
        (index < u64::from(self.count)).then_some(index as u32)
    }

    /// The byte offset of `handle` in the title's heap: what a translated
    /// shader's user data holds for a table.
    pub(crate) fn offset(&self, handle: u64) -> Option<u32> {
        self.index(handle).map(|_| (handle - self.start) as u32)
    }

    fn entries(&self) -> *mut [u64; 3] {
        self.buffer.contents().as_ptr().cast()
    }

    fn write(&self, index: u32, entry: [u64; 3]) {
        // SAFETY: `index < count`, and the buffer holds `count` entries of
        // three words (shared storage, never moved).
        unsafe { self.entries().add(index as usize).write_unaligned(entry) };
        // (`XH_GPU_DIRECT_BIND`: what the entry says, published for the title's record
        // of the slot. Not for the entries after the title's own.)
        if self.ids {
            // (Stage 3: the entry of view `index` itself.)
            super::direct::id_wrote(index, entry);
        } else if super::direct::on()
            && !super::direct::stage3()
            && !self.samplers
            && index < self.count - self.tail
        {
            super::direct::mirror_wrote(self.start + u64::from(index) * 32, entry);
        }
    }

    /// The entry at `index` as the shaders read it (`XH_GPU_HEAP_SYNC_CHECK`).
    /// The title address of the heap's first slot.
    pub(crate) fn start_handle(&self) -> u64 {
        self.start
    }

    /// Bytes of the title's own view heap this mirrors (32 a slot; without the
    /// entries after the title's).
    pub(crate) fn title_bytes(&self) -> usize {
        (self.count - self.tail) as usize * 32
    }

    pub(crate) fn entry(&self, index: u32) -> Option<[u64; 3]> {
        (index < self.count).then(|| self.read(index))
    }

    fn read(&self, index: u32) -> [u64; 3] {
        // SAFETY: as `write`.
        unsafe { self.entries().add(index as usize).read_unaligned() }
    }

    fn write_stride(&self, index: u32, stride: u32) {
        if let Some(strides) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: the buffer holds that many dwords.
            unsafe {
                strides
                    .contents()
                    .as_ptr()
                    .cast::<u32>()
                    .add(index as usize)
                    .write_unaligned(stride)
            };
        }
    }

    /// The entry of slot `index` as the shaders read it (a dump's).
    /// The title's handle of slot `index`.
    pub(crate) fn handle_of(&self, index: u32) -> u64 {
        self.start + u64::from(index) * if self.samplers { 16 } else { 32 }
    }

    pub(crate) fn entry_at(&self, index: u32) -> [u64; 3] {
        self.read(index)
    }

    /// (`XH_GPU_DUMP_READS`) Slot `index` in words: what the host holds for
    /// it now (the Metal view's own size, levels and format; whether it is a
    /// stand-in), the entry the shaders read, and the title's record. For a
    /// material whose textures are picked by indices the CPU never sees.
    pub(crate) fn describe(&self, index: u32) -> String {
        if index >= self.count {
            return format!("beyond the heap's {} slots", self.count);
        }
        let record: String = format!("{:?}", crate::descriptor::view(self.handle_of(index)))
            .chars()
            .take(230)
            .collect();
        let entry = self.read(index);
        let Ok(slots) = self.slots.try_lock() else {
            return format!("slots busy; entry {entry:x?}; record {record}");
        };
        let held = match slots.kept.get(&index) {
            Some(Kept::Texture { texture, view, .. }) => format!(
                "texture view {}x{} levels {} slices {} {:?}{}{}; host texture {}x{} levels {} dxgi {}",
                view.0.width(),
                view.0.height(),
                view.0.mipmapLevelCount(),
                view.0.arrayLength(),
                view.0.pixelFormat(),
                if textures::is_stand_in(view) {
                    " STAND-IN"
                } else {
                    ""
                },
                if texture.made().is_none() {
                    " NOT MADE"
                } else {
                    ""
                },
                texture.width,
                texture.height,
                texture.mips,
                texture.dxgi,
            ),
            Some(Kept::Typed(_, _)) => "a typed buffer's view".to_owned(),
            Some(Kept::Sampler(_)) => "a sampler".to_owned(),
            None => format!(
                "NOTHING KEPT (piece {}, waits {})",
                slots.piece[index as usize],
                slots.waits.contains(&index)
            ),
        };
        format!("{held}; entry {entry:x?}; record {record}")
    }

    pub(crate) fn texture_at(&self, index: u32) -> Option<Texture> {
        if index >= self.count {
            return None;
        }
        let slots = self.slots.try_lock().ok()?;
        match slots.kept.get(&index) {
            Some(Kept::Texture { view, .. }) => Some(view.clone()),
            _ => None,
        }
    }

    /// `XH_GPU_HEAP_AUDIT=1`: every buffer entry against the piece it is said
    /// to point into, every fourth frame. An entry whose address is not in
    /// its piece's Metal buffer points at whatever buffer the GPU has there:
    /// a program's stores through it land in unrelated title memory (what
    /// the streamed chunks with one bit set in every word look like).
    fn audit(&self, slots: &Slots, host: &Host, frame: u32) {
        use objc2_metal::MTLResource as _;
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if self.samplers
            || !*ON.get_or_init(|| std::env::var("XH_GPU_HEAP_AUDIT").is_ok_and(|v| v == "1"))
        {
            return;
        }
        static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
        static FOUND: AtomicU64 = AtomicU64::new(0);
        static RUNS: AtomicU64 = AtomicU64::new(0);
        if frame % 4 != 0
            || LAST.swap(u64::from(frame) << 32 | (self.start & 0xFFFF_FFFF), Relaxed)
                == (u64::from(frame) << 32 | (self.start & 0xFFFF_FFFF))
        {
            return;
        }
        let null = nulls(host).map_or([0; 3], |n| n.view());
        let (mut buffers, mut bad) = (0u32, 0u32);
        let mut say = |what: &str, index: u32, entry: [u64; 3], piece: Option<&Piece>| {
            bad += 1;
            let n = FOUND.fetch_add(1, Relaxed);
            if n < 48 || n.is_power_of_two() {
                tracing::error!(
                    what,
                    slot = index,
                    address = format_args!("{:#x}", entry[0]),
                    view = format_args!("{:#x}", entry[1]),
                    metadata = format_args!("{:#x}", entry[2]),
                    key = format_args!("{:#x}", slots.keys.get(index as usize).copied().unwrap_or(0)),
                    piece = ?piece.map(|p| format!("{:#x}..{:#x} base {:#x} buffer {:#x}+{:#x} frame {} copy {}", p.start, p.end, p.base, p.buffer.gpuAddress(), p.buffer.length(), p.frame, p.copy)),
                    frame,
                    so_far = n + 1,
                    "XH_GPU_HEAP_AUDIT: a buffer entry that does not point into its piece"
                );
            }
        };
        for index in 0..self.count {
            let entry = self.read(index);
            let p = slots.piece.get(index as usize).copied().unwrap_or(0);
            if p == 0 {
                // (A texture's entry has no address; an empty one the null view's.)
                if entry[0] != 0 && entry[0] != null[0] {
                    say("an address and no piece", index, entry, None);
                }
                continue;
            }
            buffers += 1;
            match slots.pieces.get(p as usize - 1).and_then(Option::as_ref) {
                None => say("its piece is gone", index, entry, None),
                Some(piece) => {
                    let len = (piece.end - piece.start) as u64;
                    let (buffer, room) = (piece.buffer.gpuAddress(), piece.buffer.length() as u64);
                    if entry[0] < piece.base || entry[0] >= piece.base + len {
                        say("outside its piece", index, entry, Some(piece));
                    } else if piece.base < buffer || piece.base + len > buffer + room {
                        say("its piece is not in its buffer", index, entry, Some(piece));
                    }
                }
            }
        }
        if RUNS.fetch_add(1, Relaxed) % 64 == 0 || bad != 0 {
            tracing::warn!(
                frame,
                heap = format_args!("{:#x}", self.start),
                buffers,
                bad,
                found_so_far = FOUND.load(Relaxed),
                "XH_GPU_HEAP_AUDIT: buffer entries looked at"
            );
        }
    }

    /// A draw or dispatch of frame `frame` reads slot `index` (lock-free:
    /// called for every entry a table names and every pick the CPU knows).
    #[inline]
    pub(crate) fn used(&self, index: u32, frame: u32) {
        if let Some(slot) = self.used.get(index as usize) {
            slot.store(frame.max(1), Relaxed);
        }
    }

    /// [`textures::by_use`]: the budget of title-filled textures regulated
    /// by what draws read, once a frame before the kept look makes textures
    /// again. Demoted textures a draw read in the last frames are promoted
    /// while there is room below the pressure mark; room that is missing,
    /// and anything above the budget, is made by demoting the textures
    /// read longest ago (those whose use is known first, then those nothing
    /// was ever seen to read, oldest first).
    fn regulate_by_use(&self, slots: &mut Slots, frame: u32) {
        /// A texture not read for this many frames may be demoted; one
        /// nothing was ever seen to read, after this many since it was made.
        const COLD_FRAMES: u32 = 45;
        const UNSEEN_FRAMES: u32 = 150;
        /// Promotions a frame, in bytes (their uploads are this frame's).
        const PROMOTE_BYTES: u64 = 64 << 20;
        // (Stage 3 of direct bind: binds stamp what they read in the mirror of the ids'
        // heap; the mirror of the title's heap, passed over only for the hand-written
        // kernels that read it, has no stamps and regulates nothing.)
        if self.samplers
            || !heap_textures_on()
            || !textures::by_use()
            || (super::direct::stage3() && !self.ids)
        {
            return;
        }
        let budget = heap_budget_bytes();
        if budget == 0 {
            return;
        }
        let mut wanted: Vec<(u32, u64, usize)> = Vec::new();
        // Small ones no draw is known to read (made, bytes at the cap, key).
        let mut unread: Vec<(u32, u64, usize)> = Vec::new();
        // (use known, last use or made, bytes, key)
        let mut cold: Vec<(bool, u32, u64, usize)> = Vec::new();
        let (mut demoted, mut hot_bytes, mut hot) = (0u64, 0u64, 0u64);
        // (`XH_GPU_KEPT_SLICE`: an eighth of the held textures a frame, and those an
        // event named, unless memory is pressed: `kept_slice`.)
        let sliced = kept_slice::sliced(frame);
        let check = kept_slice::mode() == kept_slice::Mode::Check;
        let events = if sliced || check {
            kept_slice::events(frame)
        } else {
            Default::default()
        };
        for (&key, held) in &slots.by_texture {
            let visited = !sliced && !check
                || kept_slice::visits(key, frame, held.read, held.resident, &events);
            if sliced && !visited {
                continue;
            }
            let t = &held.texture;
            if !held.read
                || t.host_only
                || t.is_host_written()
                || t.is_alias()
                || t.is_evicted()
                || t.gone()
                || t.remake()
            {
                continue;
            }
            // (`XH_GPU_REGULATE_EARLY`: a texture that is not demoted needs the last
            // read of all its slots only when it is not hot; whether it is hot is
            // known at the first slot (or the draws' own stamp) read within
            // COLD_FRAMES. `check`: both, compared.)
            let early = regulate_early::mode();
            if early != regulate_early::Mode::Off && !t.is_demoted() {
                let hot_soon = regulate_early::hot(
                    t.drawn_frame(),
                    held.slots
                        .iter()
                        .filter_map(|&s| self.used.get(s as usize))
                        .map(|u| u.load(Relaxed)),
                    frame,
                    COLD_FRAMES,
                );
                if early == regulate_early::Mode::On && hot_soon {
                    hot += 1;
                    hot_bytes += t.allocated_bytes();
                    continue;
                }
                if early == regulate_early::Mode::Check {
                    let read = held
                        .slots
                        .iter()
                        .filter_map(|&s| self.used.get(s as usize))
                        .map(|u| u.load(Relaxed))
                        .max()
                        .unwrap_or(0)
                        .max(t.drawn_frame());
                    regulate_early::checked(
                        hot_soon,
                        read != 0 && frame.saturating_sub(read) < COLD_FRAMES,
                    );
                }
            }
            let read = held
                .slots
                .iter()
                .filter_map(|&s| self.used.get(s as usize))
                .map(|u| u.load(Relaxed))
                .max()
                .unwrap_or(0)
                .max(t.drawn_frame());
            if t.is_demoted() {
                demoted += 1;
                if read != 0 && frame.saturating_sub(read) <= 2 {
                    if check && !visited {
                        kept_slice::deferred(kept_slice::D_PROMOTE);
                    }
                    wanted.push((read, t.full_bytes(), key));
                } else {
                    unread.push((t.last_use_frame(), t.full_bytes(), key));
                }
            } else if read != 0 && frame.saturating_sub(read) < COLD_FRAMES {
                hot += 1;
                hot_bytes += t.allocated_bytes();
            } else if t.can_demote() {
                let since = if read != 0 { read } else { t.last_use_frame() };
                if frame.saturating_sub(since)
                    >= if read != 0 {
                        COLD_FRAMES
                    } else {
                        UNSEEN_FRAMES
                    }
                {
                    cold.push((read != 0, since, t.allocated_bytes(), key));
                }
            }
        }
        let effective = textures::effective_filled_bytes();
        let mut room = (budget / 100 * 95).saturating_sub(effective);
        // (The most lately read first, the smaller first among those.)
        wanted.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let (mut promoted, mut promoted_bytes, mut short, mut promoted_unread) =
            (0u64, 0u64, 0u64, 0u64);
        for &(_, bytes, key) in &wanted {
            if bytes > room || promoted_bytes >= PROMOTE_BYTES {
                short += bytes;
                continue;
            }
            if slots
                .by_texture
                .get(&key)
                .is_some_and(|held| held.texture.promote())
            {
                room -= bytes;
                promoted_bytes += bytes;
                promoted += 1;
            }
        }
        // While the budget has room to spare (under 80% of it used), the
        // small textures no draw is known to read are promoted too, the
        // longest made first: a program may read one by an index only the
        // GPU knows (the mural of the wall beside the palm in the user's
        // save stayed at 64 texels in run tx3 with 400 MB of the budget
        // free: most of a scene's textures are made small in the frames it
        // loads in, and only those a draw was seen to read came back). With
        // a budget that holds every texture at the cap, every texture ends
        // at the cap; under pressure these are the first to be small again.
        let spare = (budget / 100 * 80).saturating_sub(effective.saturating_add(promoted_bytes));
        if short == 0 && spare != 0 {
            let mut spare = spare;
            unread.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            for &(_, bytes, key) in &unread {
                if promoted_bytes >= PROMOTE_BYTES {
                    break;
                }
                if bytes > spare {
                    continue;
                }
                if slots
                    .by_texture
                    .get(&key)
                    .is_some_and(|held| held.texture.promote())
                {
                    spare -= bytes;
                    promoted_bytes += bytes;
                    promoted += 1;
                    promoted_unread += 1;
                }
            }
        }
        // Room: for what could not be promoted (a frame's worth of
        // promotions at most: the rest is asked for again), and back under
        // the budget if it is passed.
        let over = if effective >= budget {
            effective - budget / 100 * 92
        } else {
            0
        };
        let need = if room >= PROMOTE_BYTES {
            0
        } else {
            short.min(PROMOTE_BYTES)
        } + over;
        let (mut demotions, mut freed) = (0u64, 0u64);
        if need != 0
            && (slots.evict_checked_frame == 0
                || frame >= slots.evict_checked_frame.saturating_add(6))
        {
            slots.evict_checked_frame = frame;
            cold.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(b.2.cmp(&a.2)));
            for &(_, _, bytes, key) in &cold {
                if freed >= need {
                    break;
                }
                if slots
                    .by_texture
                    .get(&key)
                    .is_some_and(|held| held.texture.demote())
                {
                    freed += bytes;
                    demotions += 1;
                }
            }
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if (promoted != 0 || demotions != 0 || frame % 256 == 0)
            && (SAID.fetch_add(1, Relaxed) < 48 || frame % 32 == 0)
        {
            tracing::info!(
                frame,
                held = slots.by_texture.len(),
                read_lately = hot,
                read_lately_mb = hot_bytes >> 20,
                small = demoted,
                wanted = wanted.len(),
                promoted,
                of_which_unread = promoted_unread,
                small_unread = unread.len(),
                promoted_mb = promoted_bytes >> 20,
                not_promoted_mb = short >> 20,
                cold = cold.len(),
                demoted_now = demotions,
                freed_mb = freed >> 20,
                live_mb = effective >> 20,
                budget_mb = budget >> 20,
                promotions = textures::PROMOTIONS.load(Relaxed),
                demotions = textures::DEMOTIONS.load(Relaxed),
                made_small = textures::BORN_SMALL.load(Relaxed),
                "Metal textures by use (XH_GPU_TEXTURE_BY_USE): what draws read is kept at the cap, the rest small"
            );
        }
    }

    /// [`tables_own`]: an exact pick's slot, counted when it lies in the
    /// transient part (which no later sync looks at).
    pub(crate) fn note_pick(&self, index: u32) {
        if tables_own() != 0
            && !self.samplers
            && let Some(Some(first)) = self.transient.get()
            && index >= *first
            && index < self.count
            && own::PICKS_TRANSIENT.fetch_add(1, Relaxed) < 16
        {
            tracing::warn!(
                heap = format_args!("{:#x}", self.start),
                slot = index,
                first_transient_slot = first,
                "XH_GPU_HEAP_TABLES_OWN: a pick by an index the CPU knows lands in the transient part (made by the pick itself; picks by GPU data may do the same unseen)"
            );
        }
    }

    /// The first slot of the heap's transient part ([`heap_regions`]), if
    /// the title's own words describe this heap; said once.
    fn transient(&self) -> Option<u32> {
        if let Some(known) = self.transient.get() {
            return *known;
        }
        // (Asked again at later syncs while the words do not fit, a few
        // hundred times: they are set before the heap is made, so a refusal
        // is not expected to pass; each distinct refusal is said with what
        // was read.)
        static TRIES: AtomicU64 = AtomicU64::new(0);
        static SAID: std::sync::Mutex<Option<super::heaplayout::Refused>> =
            std::sync::Mutex::new(None);
        match super::heaplayout::first_transient(self.start, self.count) {
            Ok(first) => {
                let [_, _, chunks, chunk] = super::heaplayout::words();
                tracing::info!(
                    heap = format_args!("{:#x}", self.start),
                    slots = self.count,
                    first_transient_slot = first,
                    transient_slots = self.count - first,
                    chunks = format_args!("{chunks:?}"),
                    chunk_bytes = format_args!("{chunk:x?}"),
                    "XH_GPU_HEAP_REGIONS: the title's view heap, as its own words lay it out: persistent slots, then the chunks its tables are copied into"
                );
                let _ = self.transient.set(Some(first));
                Some(first)
            }
            Err(refused) => {
                let tries = TRIES.fetch_add(1, Relaxed);
                let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                if *said != Some(refused) {
                    *said = Some(refused);
                    let [reservation, persistent, chunks, chunk] = refused.0;
                    tracing::warn!(
                        heap = format_args!("{:#x}", self.start),
                        slots = self.count,
                        heap_bytes = format_args!("{:#x}", u64::from(self.count) * 32),
                        reservation = format_args!("{reservation:x?}"),
                        persistent_bytes = format_args!("{persistent:x?}"),
                        chunks = format_args!("{chunks:x?}"),
                        chunk_bytes = format_args!("{chunk:x?}"),
                        transient_bytes = format_args!(
                            "{:x?}",
                            chunks
                                .zip(chunk)
                                .and_then(|(n, bytes)| n.checked_mul(bytes))
                        ),
                        tries,
                        "XH_GPU_HEAP_REGIONS: the title's layout words do not describe this heap (wanted: reservation = heap, persistent_bytes + chunks x chunk_bytes = heap_bytes; None: not readable): every slot is looked at, as before"
                    );
                }
                if tries >= 600 {
                    let _ = self.transient.set(None);
                }
                None
            }
        }
    }

    /// The record key of slot `index`: 0 for none.
    pub(crate) fn key(&self, index: u32) -> u64 {
        let handle = self.start + u64::from(index) * if self.samplers { 16 } else { 32 };
        crate::descriptor::record_at(handle).map_or(0, |[_, i, generation]| {
            u64::from(generation) << 32 | u64::from(i)
        })
    }

    /// Makes piece `id` anew for this submission, if it is not of it: the
    /// Metal buffer over its memory as it is mapped now, with every entry
    /// in it moved to the new buffer. False if the memory is not there any
    /// more: its entries are null then, and are looked at again when read.
    fn refresh(
        &self,
        slots: &mut Slots,
        host: &Host,
        views: &mut Views,
        (epoch, frame): (u64, u32),
        id: u32,
    ) -> bool {
        let lazy = pieces_lazy() != Lazy::Off;
        if lazy && slots.stamp.holds(id, super::buffers::kept_lost()) {
            return slots.pieces[id as usize].is_some();
        }
        let Some(piece) = slots.pieces[id as usize].as_mut() else {
            return false;
        };
        if piece.epoch == epoch && !piece.copy {
            return true;
        }
        // Kept across submissions and not reported replaced: as it was.
        if !piece.copy
            && super::buffers::still_kept(piece.buffer.contents().as_ptr() as usize, &piece.buffer)
        {
            (piece.epoch, piece.frame) = (epoch, frame);
            if lazy && slots.stamp.join(id, super::buffers::kept_lost()) {
                PIECES_JOINED.fetch_add(1, Relaxed);
            }
            return true;
        }
        slots.stamp.leave(id);
        let null = nulls(host).map_or([0; 3], |n| n.view());
        let made = views.of(host, piece.start, piece.end - piece.start, piece.writes);
        let moved = made.as_ref().map(|memory| {
            (memory.buffer.gpuAddress() + memory.offset as u64).wrapping_sub(piece.base)
        });
        // The same buffer still (kept across submissions): nothing moves.
        if moved == Some(0) {
            (piece.epoch, piece.frame) = (epoch, frame);
            piece.copy = made.as_ref().is_some_and(|memory| memory.copy);
            return true;
        }
        // Its slots: those that still point into it. Each once: a slot made
        // again into the same piece is listed again (`sync_slot`, and a slot
        // that went to another piece and came back), and an entry moved once
        // per listing ends up a whole move past its bytes.
        let mut listed = std::mem::take(&mut piece.slots);
        let (base, start, end) = (piece.base, piece.start, piece.end);
        listed.sort_unstable();
        let mut twice = 0u64;
        let mut previous = u32::MAX;
        for &slot in &listed {
            if slot == previous && slots.piece[slot as usize] == id + 1 {
                twice += 1;
            }
            previous = slot;
        }
        if twice != 0 {
            let n = LISTED_TWICE.fetch_add(twice, Relaxed);
            if n < 64 || (n + twice).is_power_of_two() {
                tracing::warn!(
                    piece = format_args!("{start:#x}..{end:#x}"),
                    twice,
                    so_far = n + twice,
                    moved = format_args!("{:#x}", moved.unwrap_or(0)),
                    old_base = format_args!("{base:#x}"),
                    frame,
                    dedup = piece_dedup(),
                    "a piece made again lists slots more than once: without dedup their entries move more than once and point past their bytes"
                );
            }
        }
        if piece_dedup() {
            listed.dedup();
        }
        let mut still = Vec::with_capacity(listed.len());
        for slot in listed {
            if slots.piece[slot as usize] != id + 1 {
                continue;
            }
            // A texture-buffer view is of the old buffer: the slot is made
            // again when next read through a table.
            let typed = matches!(slots.kept.get(&slot), Some(Kept::Typed(_, _)));
            match moved {
                Some(moved) if !typed => {
                    let [address, id, metadata] = self.read(slot);
                    self.write(slot, [address.wrapping_add(moved), id, metadata]);
                    still.push(slot);
                }
                _ => {
                    self.write(slot, null);
                    self.write_stride(slot, 0);
                    slots.piece[slot as usize] = 0;
                    slots.keys[slot as usize] = u64::MAX;
                    slots.recheck.push(slot);
                    bury(slots.unkeep(slot));
                }
            }
        }
        match (made, slots.pieces[id as usize].is_some()) {
            (Some(memory), true) if !still.is_empty() => {
                // Always call `make_resident` (never short-circuit on `memory.arena_resident`)
                // so `arena`'s per-slab `pin_count` pairs 1:1 with `Piece::unpin`.
                let arena_resident = !memory.copy
                    && super::arena::make_resident(
                        host,
                        memory.buffer.contents().as_ptr() as usize,
                        &memory.buffer,
                    );
                if residency_set() && !arena_resident {
                    slots.to_add.push(allocation_of_buffer(&memory.buffer));
                }
                let Some(piece) = slots.pieces[id as usize].as_mut() else {
                    if arena_resident {
                        super::arena::unpin_resident(
                            memory.buffer.contents().as_ptr() as usize,
                            &memory.buffer,
                        );
                    }
                    return false;
                };
                let was_arena = piece.arena_resident;
                piece.unpin();
                piece.base = memory.buffer.gpuAddress() + memory.offset as u64;
                piece.copy = memory.copy;
                piece.arena_resident = arena_resident;
                super::exec::let_go_later(std::mem::replace(&mut piece.buffer, memory.buffer));
                super::exec::let_go_later(std::mem::take(&mut piece.typed));
                (piece.epoch, piece.frame, piece.last_use_frame) = (epoch, frame, frame);
                piece.slots = still;
                if !was_arena {
                    slots.changes += 1;
                }
                true
            }
            // Gone, or nothing points into it any more.
            (made, _) => {
                if let Some(mut piece) = slots.pieces[id as usize].take() {
                    if slots.by_start.get(&piece.start) == Some(&id) {
                        slots.by_start.remove(&piece.start);
                    }
                    if slots.last_piece == Some(id) {
                        slots.last_piece = None;
                    }
                    if !piece.arena_resident {
                        slots.changes += 1;
                    }
                    piece.unpin();
                    piece.slots.clear();
                    piece.slots.shrink_to_fit();
                    super::exec::let_go_later(piece);
                }
                made.is_some()
            }
        }
    }

    /// The piece over `[at, at + len)` of title memory, current for this
    /// submission, made if there is none.
    fn piece(
        &self,
        slots: &mut Slots,
        host: &Host,
        views: &mut Views,
        (epoch, frame): (u64, u32),
        at: usize,
        len: usize,
        writes: bool,
    ) -> Option<u32> {
        let _g0 = super::g0::scope(super::g0::PIECE);
        if let Some(id) = slots.piece_over(at, len) {
            if let Some(piece) = slots.pieces[id as usize].as_mut()
                && writes
                && !piece.writes
            {
                // Written through from now on: made again as such.
                piece.writes = true;
                piece.epoch = 0;
                slots.stamp.leave(id);
            }
            if self.refresh(slots, host, views, (epoch, frame), id)
                && let Some(piece) = slots.pieces[id as usize].as_mut()
            {
                piece.last_use_frame = frame;
                return Some(id);
            }
        }
        let memory = views.of(host, at, len, writes)?;
        // What the buffer covers: the pages around the range, or (a copy
        // of memory Metal would not wrap) the range itself.
        let start = at - memory.offset;
        // The piece of that very buffer, if there is one (a larger piece
        // that begins before a smaller one is not found by address above).
        if let Some(&id) = slots.by_start.get(&start)
            && let Some(piece) = slots.pieces[id as usize].as_mut()
            && piece.end >= at + len
        {
            piece.writes |= writes;
            if self.refresh(slots, host, views, (epoch, frame), id)
                && let Some(piece) = slots.pieces[id as usize].as_mut()
            {
                piece.last_use_frame = frame;
                return Some(id);
            }
        }
        // Always call `make_resident` (never short-circuit on `memory.arena_resident`)
        // so `arena`'s per-slab `pin_count` pairs 1:1 with `Piece::unpin`.
        let arena_resident = !memory.copy
            && super::arena::make_resident(
                host,
                memory.buffer.contents().as_ptr() as usize,
                &memory.buffer,
            );
        if residency_set() && !arena_resident {
            slots.to_add.push(allocation_of_buffer(&memory.buffer));
        }
        let piece = Piece {
            start,
            end: start + memory.buffer.length(),
            base: memory.buffer.gpuAddress(),
            copy: memory.copy,
            arena_resident,
            buffer: memory.buffer,
            epoch,
            frame,
            last_use_frame: frame,
            writes,
            slots: Vec::new(),
            compact_at: 0,
            typed: HashMap::new(),
        };
        let id = match slots.pieces.iter().position(Option::is_none) {
            Some(free) => {
                slots.pieces[free] = Some(piece);
                free as u32
            }
            None => {
                slots.pieces.push(Some(piece));
                slots.pieces.len() as u32 - 1
            }
        };
        slots.stamp.leave(id);
        // (A piece this one takes the place of in the index is let go
        // when nothing points into it any more: `refresh` / `prune_dead_pieces`.)
        slots.by_start.insert(start, id);
        Some(id)
    }

    /// Makes entry `index` what the title's record there says, if it is
    /// not that already, and says what a draw reading it must make
    /// resident. `epoch` numbers the submission (the buffers over title
    /// memory live for one), `frame` the frame.
    pub(crate) fn sync(
        &self,
        host: &Host,
        views: &mut Views,
        at: (u64, u32),
        index: u32,
        make_textures: bool,
    ) -> Option<Use> {
        if index >= self.count {
            return None;
        }
        let mut slots = self.lock_slots();
        slots.by_table[index as usize] = at.1 + 1;
        self.sync_slot_inner(
            &mut slots,
            host,
            views,
            at,
            index,
            make_textures,
            false,
            true,
        )
    }

    /// Syncs multiple table slots under one lock acquisition (`bind_tables` hot path).
    /// When `allow_resident_tex` is true and this heap already has a queue-level
    /// `MTLResidencySet`, read-only title-filled textures return `Use::ResidentTexture`
    /// to skip per-draw `useResource` and `MTLTexture` retain/release.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync_batch(
        &self,
        host: &Host,
        views: &mut Views,
        at: (u64, u32),
        indices: &[(u32, u64)],
        make_textures: bool,
        allow_resident_tex: bool,
        out: &mut Vec<(u32, u64, Option<Use>)>,
    ) {
        if indices.is_empty() {
            return;
        }
        let mut slots = self.lock_slots();
        let resident_ok = allow_resident_tex && residency_set() && slots.residency.is_some();
        let mut last_piece = slots.last_piece;
        let lazy_on = pieces_lazy() != Lazy::Off;
        let kept_lost = if lazy_on {
            super::buffers::kept_lost()
        } else {
            0
        };
        let mut fast_made = 0u64;
        for &(index, key) in indices {
            if index >= self.count {
                out.push((index, key, None));
                continue;
            }
            slots.by_table[index as usize] = at.1 + 1;
            // Fast path for transient CBVs & plain read-only non-typed buffers (~42k/frame):
            // reuses `last_piece` and skips `take_not_resident`, `resolve`, `piece_over`,
            // and `kept.remove` (via `has_kept` bitset).
            if !self.samplers && key != 0 && slots.keys[index as usize] != key {
                let handle = self.start + u64::from(index) * 32;
                if let Some(view) = crate::descriptor::view(handle)
                    && let Some(Resolved::Buffer {
                        at: address,
                        len: size,
                        writes: false,
                        stride,
                        typed: None,
                    }) = buffer_of(&view)
                    && address != 0
                    && size != 0
                {
                    let (start, len) = (address as usize, size as usize);
                    let id = match last_piece {
                        Some(id)
                            if slots
                                .pieces
                                .get(id as usize)
                                .and_then(|o| o.as_ref())
                                .is_some_and(|p| {
                                    !p.copy
                                        && p.start <= start
                                        && p.end >= start + len
                                        && (p.epoch == at.0
                                            || (lazy_on && slots.stamp.holds(id, kept_lost)))
                                }) =>
                        {
                            Some(id)
                        }
                        _ => self.piece(&mut slots, host, views, at, start, len, false),
                    };
                    if let Some(id) = id {
                        let slots_ref = &mut *slots;
                        if let Some(piece) = slots_ref.pieces[id as usize].as_mut() {
                            last_piece = Some(id);
                            piece.last_use_frame = at.1;
                            let gpu = piece.base + (start - piece.start) as u64;
                            let arena_resident = piece.arena_resident;
                            let used = if arena_resident {
                                Use::ArenaBuffer
                            } else {
                                Use::Buffer(piece.buffer.clone(), false)
                            };
                            if slots_ref.piece[index as usize] != id + 1 {
                                slots_ref.piece[index as usize] = id + 1;
                                piece.push_slot(index, id, &slots_ref.piece);
                            }
                            slots_ref.keys[index as usize] = key;
                            self.write(index, [gpu, 0, size & 0xffff_ffff]);
                            self.write_stride(index, stride);
                            let was = slots_ref.unkeep(index);
                            if was.is_some() {
                                bury(was);
                            }
                            if !slots_ref.untyped.is_empty() {
                                slots_ref.untyped.remove(&index);
                            }
                            fast_made += 1;
                            out.push((index, key, Some(used)));
                            continue;
                        }
                    }
                }
            }
            let used = self.sync_slot_inner(
                &mut slots,
                host,
                views,
                at,
                index,
                make_textures,
                resident_ok,
                true,
            );
            out.push((index, key, used));
        }
        slots.last_piece = last_piece;
        if fast_made != 0 {
            MADE[1].fetch_add(fast_made, Relaxed);
        }
    }

    /// Stage 3 (`self.ids`): before `look_at_kept` runs, lets go of any id whose
    /// persistent GPU-heap slot count is zero (`!eager_live`) and which no table
    /// draw has bound in the last two frames (`last_table == 0 || frame > last_table + 1`),
    /// except typed buffers (`id < TYPED_IDS`) that still have a CPU staging slot.
    /// The id itself stays reserved in `direct` until `FREED_GRACE` / `ID_GRACE`
    /// expires, and `id_heap[id]` keeps its record so any later table bind re-syncs
    /// it cleanly, while `slots.by_texture` no longer holds or probes dead textures.
    fn unkeep_inactive_ids(&self, slots: &mut Slots, host: &Host, frame: u32) {
        let should_drop = |id: u32, slots: &Slots| -> bool {
            let (eager_live, any_slot) = super::direct::id_keep_status(id);
            if eager_live {
                return false;
            }
            if any_slot && id < victory_shader::emit::direct::TYPED_IDS {
                return false;
            }
            let last_table = self
                .used
                .get(id as usize)
                .map_or(0, |u| u.load(Relaxed))
                .max(
                    slots
                        .by_table
                        .get(id as usize)
                        .copied()
                        .unwrap_or(0)
                        .saturating_sub(1),
                );
            // (`XH_GPU_RETIRE_SEQ=1`: the null written into the id's entry below is
            // read by every run not yet settled; "two frames" was the lag the present's
            // wait allowed. Without it, and with a queue of 24 runs, the binds of two
            // frames ago may not have run yet: the id waits until they have settled.)
            let by_frames = last_table == 0 || frame > last_table.saturating_add(1);
            if by_frames
                && last_table != 0
                && super::exec::retire::seq_on()
                && super::exec::retire::stamp_of_frame(u64::from(last_table), u64::from(frame))
                    .is_some_and(|stamp| {
                        !super::exec::retire::reached(stamp, super::exec::retire_settled())
                    })
            {
                super::exec::retire::UNKEEP_WAITED.fetch_add(1, Relaxed);
                return false;
            }
            by_frames
        };
        let mut to_drop: Vec<u32> = slots
            .kept
            .keys()
            .copied()
            .filter(|&id| should_drop(id, slots))
            .collect();
        if !slots.waits.is_empty() {
            to_drop.extend(
                slots
                    .waits
                    .iter()
                    .copied()
                    .filter(|&id| should_drop(id, slots)),
            );
        }
        if !slots.lazy_uavs.is_empty() {
            to_drop.extend(
                slots
                    .lazy_uavs
                    .keys()
                    .copied()
                    .filter(|&id| should_drop(id, slots)),
            );
        }
        if to_drop.is_empty() {
            return;
        }
        to_drop.sort_unstable();
        to_drop.dedup();
        let null = nulls(host).map_or([0; 3], |n| n.entry(self.samplers));
        for id in to_drop {
            if (id as usize) < slots.keys.len() {
                slots.keys[id as usize] = 0;
                slots.piece[id as usize] = 0;
            }
            if !slots.held_back.is_empty() {
                slots.held_back.remove(&id);
            }
            if !slots.untyped.is_empty() {
                slots.untyped.remove(&id);
            }
            if !slots.waits.is_empty() {
                slots.waits.remove(&id);
            }
            if !slots.evicted_set.is_empty() {
                slots.evicted_set.remove(&id);
            }
            if !slots.lazy_uavs.is_empty() && slots.lazy_uavs.remove(&id).is_some() {
                self.lazy_uav_count.store(slots.lazy_uavs.len(), Relaxed);
            }
            self.write(id, null);
            bury(slots.unkeep(id));
            super::direct::id_unkept();
        }
    }

    /// Once a frame, every texture an entry holds is looked at as a draw
    /// reading it through a table would look at it: a record the title
    /// leaves unchanged is otherwise never looked at again by the whole-heap
    /// pass, and the textures of the world's materials are picked from the
    /// heap by a computed index, through no table. So
    /// - a texture uploaded while the title was still streaming it stayed
    ///   what it was then (zeros, or its smallest levels: flat colour) for
    ///   as long as the record stayed, however often the memory was reported
    ///   written (run nf1: 10,402 made stale, 1,651 uploaded again);
    /// - a texture the title released stayed alive in the entry, the
    ///   title's record being left where it was: the textures of every scene
    ///   the run went through were kept, and used up any budget for making
    ///   new ones (`XH_GPU_HEAP_TEXTURE_MB`; run ng1: 1.5 GB full with 1,280
    ///   title textures alive, 16 million slot looks refused).
    ///
    /// `XH_GPU_KEPT_LOOK=0`: as before.
    fn look_at_kept(&self, slots: &mut Slots, host: &Host, views: &mut Views, at: (u64, u32)) {
        let frame = at.1;
        if kept_by_texture() {
            return self.look_at_held(slots, host, views, at);
        }
        let (mut gone, mut again) = (Vec::new(), Vec::new());
        // (Each host texture looked at once, `XH_GPU_KEPT_LOOK_ONCE`: some
        // 75,000 entries hold some 1,300 host textures (run od1), and the
        // look at one is the same for every entry holding it.)
        let once = kept_look_once();
        let mut looked: std::collections::HashMap<
            usize,
            bool,
            std::hash::BuildHasherDefault<IdHasher>,
        > = Default::default();
        for (&index, kept) in &slots.kept {
            let Kept::Texture {
                texture,
                view,
                writes,
                clamp,
            } = kept
            else {
                continue;
            };
            if texture.gone() {
                gone.push(index);
                continue;
            }
            if *writes || texture.host_only {
                // (A view over a texture the host writes, which the title
                // has released since.)
                if texture.remake() {
                    again.push(index);
                }
                continue;
            }
            let remade = if once {
                *looked
                    .entry(Arc::as_ptr(texture) as usize)
                    .or_insert_with(|| {
                        texture.for_kept_look();
                        texture.remake()
                    })
            } else {
                texture.for_kept_look();
                texture.remake()
            };
            // (The look found the title's levels changed past what this
            // host texture has room for, or its memory gone.)
            if remade {
                again.push(index);
                continue;
            }
            let resident = texture.resident_from();
            if resident != clamp.resident.swap(resident, Relaxed) {
                // (Held back: written with this clamp when its texture is resident.)
                if !slots.held_back.contains(&index) {
                    self.write(
                        index,
                        [
                            0,
                            view.gpuResourceID().to_raw(),
                            u64::from(clamp.min_lod(resident).to_bits()),
                        ],
                    );
                }
                super::textures::CLAMPS_REMADE.fetch_add(1, Relaxed);
            }
        }
        if !gone.is_empty() {
            let null = nulls(host).map_or([0; 3], |n| n.entry(self.samplers));
            KEPT_GONE.fetch_add(gone.len() as u64, Relaxed);
            for index in gone {
                // (The key stays: the record is the title's, unchanged, and
                // names nothing now; looked up again it resolves to null.)
                let was = slots.unkeep(index);
                bury(was);
                self.write(index, null);
            }
            slots.changes += 1;
        }
        // Made again for the levels the title holds now (or let go, where
        // it holds none any more: then the slot waits, below).
        for index in again {
            let _ = self.sync_slot(slots, host, views, at, index, true);
        }
        if heap_textures_on() && textures::effective_filled_bytes() >= heap_budget_bytes() {
            let _ = self.evict_lru_textures(slots, host, frame);
        }
        self.look_at_waiting(slots, host, views, at);
        // (With that, placed textures nothing holds any more.)
        // (Every eighth frame while the budget is nearly used up: `XH_GPU_PLACED_IDLE_PRESSURE`.)
        if frame % 64 == 17 || (frame % 32 == 1 && super::textures::pressed()) {
            super::textures::sweep_placed(frame);
        }
    }

    /// Evicts cold title-filled textures from this mirror in strict tier order:
    /// 1. First drains completed graveyard entries and sweeps dead unreferenced
    ///    placed textures (`textures::sweep_placed`) before touching any live slot.
    /// 2. Evicts `TransientOnly` (per-draw table region) and `TableBound` (cold
    ///    table-bound) textures down to the 92% low-water mark (at/above
    ///    `textures::is_relieved`, preventing upgrade/evict ping-pong).
    /// 3. Protects `PersistentBindless` textures (e.g. ped face/skin and world
    ///    material textures read via `ResourceDescriptorHeap[idx]` whose
    ///    `last_use_frame` never updates via `Root::Table`) whenever below 100%
    ///    budget, and only falls back to evicting the largest old bindless
    ///    textures down to 95% if truly at/over 100% budget.
    fn evict_lru_textures(&self, slots: &mut Slots, host: &Host, frame: u32) -> u64 {
        // (`textures::by_use`: nothing is emptied; `regulate_by_use` demotes.)
        if self.samplers || !heap_textures_on() || textures::by_use() {
            return 0;
        }
        let budget = heap_budget_bytes();
        if budget == 0 {
            return 0;
        }
        // Cooldown: evict at most once every 16 frames to prevent intra-frame
        // evict <-> refill thrash and residency commit storms.
        if !cfg!(test)
            && slots.evict_checked_frame != 0
            && frame < slots.evict_checked_frame.saturating_add(16)
        {
            return 0;
        }
        // Reclaim completed graveyard textures and dead unreferenced placed
        // textures BEFORE evicting any live heap slot.
        let (done, ..) = super::exec::in_flight::snapshot();
        drain_graveyard(done, u64::from(frame));
        super::textures::sweep_placed(frame);

        let effective = textures::effective_filled_bytes();
        let low_water = budget / 100 * 92;
        if effective < budget {
            return 0;
        }
        let target = effective.saturating_sub(low_water).max(16 << 20);
        self.evict_lru_textures_target(slots, host, frame, target, budget)
    }

    /// Evicts cold title-filled textures (never touching `PersistentBindless`
    /// world textures) until `target` bytes are shed or no eligible candidates
    /// remain. Shared by static heap-budget eviction and unified `cardmem`
    /// GPU-pressure eviction.
    fn evict_lru_textures_target(
        &self,
        slots: &mut Slots,
        host: &Host,
        frame: u32,
        target: u64,
        budget: u64,
    ) -> u64 {
        if target == 0 || self.samplers || !heap_textures_on() || textures::by_use() {
            return 0;
        }
        slots.evict_checked_frame = frame;
        // Bound pending in-flight evicted bytes awaiting GPU completion so peak
        // physical memory cannot spike before `drain_graveyard` reclaims them.
        if textures::EVICTING_BYTES.load(Relaxed) >= (256 << 20) {
            return 0;
        }
        // Never evict `PersistentBindless` world textures (their `last_use_frame`
        // never updates via `ResourceDescriptorHeap[idx]`, so evicting them wipes
        // active murals, buildings, palm fronds, and sky textures to pitch black).
        let over_budget = false;
        let emergency_target = target.max(32 << 20);
        let first_transient = self.transient.get().copied().flatten();
        let candidates: Vec<TieredEvictCandidate> = slots
            .by_texture
            .iter()
            .filter_map(|(&key, held)| {
                let t = &held.texture;
                if t.host_only
                    || t.is_host_written()
                    || t.is_alias()
                    || t.is_evicted()
                    || !held.read
                    || held.slots.is_empty()
                {
                    return None;
                }
                let bytes = t.allocated_bytes();
                if bytes == 0 {
                    return None;
                }
                let tier = classify_evict_tier(&held.slots, first_transient, &slots.by_table);
                Some(TieredEvictCandidate {
                    key,
                    tier,
                    last_use: t.last_use_frame(),
                    bytes,
                })
            })
            .collect();
        let chosen =
            select_tiered_evictions(&candidates, frame, target, over_budget, emergency_target);
        if chosen.is_empty() {
            return 0;
        }
        let null = nulls(host).map_or([0; 3], |n| n.entry(self.samplers));
        let mut freed = 0u64;
        let mut count = 0u64;
        for key in chosen {
            let Some(held) = slots.by_texture.get(&key) else {
                continue;
            };
            let bytes = held.texture.mark_evicted();
            let slot_list: Vec<u32> = held.slots.iter().copied().collect();
            for slot_idx in slot_list {
                if matches!(slots.kept.get(&slot_idx), Some(Kept::Texture { texture, .. }) if Arc::as_ptr(texture) as usize == key)
                {
                    let was = slots.unkeep(slot_idx);
                    bury(was);
                    self.write(slot_idx, null);
                    if first_transient.is_none_or(|ft| slot_idx < ft)
                        && slots.evicted.len() < 65_536
                        && slots.evicted_set.insert(slot_idx)
                    {
                        slots.evicted.push_back(slot_idx);
                    }
                }
            }
            slots.by_texture.remove(&key);
            freed = freed.saturating_add(bytes);
            count += 1;
        }
        if count != 0 {
            slots.changes += 1;
            textures::EVICTED_COUNT.fetch_add(count, Relaxed);
            textures::EVICTED_BYTES.fetch_add(freed, Relaxed);
            textures::sweep_evicted();
            static LOGS: AtomicU64 = AtomicU64::new(0);
            let n = LOGS.fetch_add(1, Relaxed);
            if n < 8 || n % 64 == 0 {
                tracing::info!(
                    frame,
                    evicted = count,
                    freed_mb = freed >> 20,
                    effective_mb = textures::effective_filled_bytes() >> 20,
                    live_mb = textures::FILLED_LIVE_BYTES.load(Relaxed) >> 20,
                    evicting_mb = textures::EVICTING_BYTES.load(Relaxed) >> 20,
                    budget_mb = budget >> 20,
                    over_budget,
                    "LRU texture eviction freed cold textures down to low-water mark"
                );
            }
        }
        freed
    }

    /// Some of the slots that wait for a texture: is there memory for it
    /// now, and budget?
    fn look_at_waiting(&self, slots: &mut Slots, host: &Host, views: &mut Views, at: (u64, u32)) {
        // (`XH_GPU_DUMP`: in a dumped frame, once, the slots that wait and
        // what each one's record describes: a material whose texture reads
        // as nothing is found by its heap index here.)
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if !self.samplers && super::dump::active(at.1) && LOGGED.swap(at.1, Relaxed) != at.1 {
            tracing::warn!(
                frame = at.1,
                waiting = slots.waiting.len(),
                has_budget = heap_has_budget(),
                heap = format_args!("{:#x}", self.start),
                "XH_GPU_DUMP: heap slots that wait for a texture"
            );
            for &index in &slots.waiting {
                let view = crate::descriptor::view(self.start + u64::from(index) * 32);
                let what = format!("{view:?}");
                tracing::warn!(index, record = %what.chars().take(260).collect::<String>(), "XH_GPU_DUMP: a heap slot that waits for a texture");
            }
        }
        let budget = heap_budget_bytes();
        if !slots.waiting.is_empty() && heap_textures_on() && !heap_has_budget() {
            let _ = self.evict_lru_textures(slots, host, at.1);
        }
        if heap_has_budget() {
            // (The oldest first, WAIT_LOOKS of them, and the newest, `XH_GPU_WAIT_NEWEST`
            // of them: a slot the title wrote a moment ago is the one a scene
            // that is coming into view waits for. All taken out first: one that is
            // still waiting is put back at the end, to be taken again at once.)
            let (oldest, newest) = (slots.waiting.len().min(WAIT_LOOKS), wait_newest());
            let batch: Vec<u32> = (0..oldest + newest)
                .map_while(|n| {
                    if n < oldest {
                        slots.waiting.pop_front()
                    } else {
                        slots.waiting.pop_back()
                    }
                })
                .collect();
            for index in batch {
                if !heap_has_budget() {
                    slots.waiting.push_front(index);
                    continue;
                }
                slots.waits.remove(&index);
                if slots.keys[index as usize] != self.key(index)
                    || slots.kept.contains_key(&index)
                    || slots.piece[index as usize] != 0
                {
                    continue;
                }
                let _ = self.sync_slot(slots, host, views, at, index, true);
            }
            // When VRAM is cleanly below 85% of budget (7% hysteresis below
            // the 92% eviction low-water mark), restore previously evicted
            // persistent slots without causing thrash, stopping at 90%.
            if !slots.evicted.is_empty()
                && budget != 0
                && textures::effective_filled_bytes() < budget / 100 * 85
            {
                let stop_at = budget / 100 * 90;
                for _ in 0..64 {
                    if textures::effective_filled_bytes() >= stop_at {
                        break;
                    }
                    let Some(index) = slots.evicted.pop_front() else {
                        break;
                    };
                    slots.evicted_set.remove(&index);
                    if index >= self.count
                        || slots.keys[index as usize] != self.key(index)
                        || slots.kept.contains_key(&index)
                        || slots.piece[index as usize] != 0
                    {
                        continue;
                    }
                    let _ = self.sync_slot(slots, host, views, at, index, true);
                }
            }
        }
        WAITING.store(slots.waiting.len() as u64, Relaxed);
    }

    /// [`Self::look_at_kept`] by host texture (`XH_GPU_KEPT_BY_TEXTURE`, on
    /// by default; `0`: entry by entry, as before): some 1,300 textures are
    /// kept by some 77,000 entries, and going through all of those in every
    /// frame took 15 to 18 ms of a still shot (runs qi6, rb1). A texture's
    /// entries are gone through only when it is gone, to be made again, or
    /// its first resident level changed.
    fn look_at_held(&self, slots: &mut Slots, host: &Host, views: &mut Views, at: (u64, u32)) {
        // Harvest completed async GPU fingerprints first so changed textures are
        // marked stale before we walk `slots.by_texture`.
        // (`kept_parts`: with the overlap counters, each part below timed.)
        let mut laps = kept_parts::Laps::start();
        kept_parts::add(&kept_parts::LOOKS, 1);
        super::detile::poll_fingerprints();
        laps.lap(kept_parts::POLL_PRINTS);
        let frame = at.1;
        self.regulate_by_use(slots, frame);
        laps.lap(kept_parts::REGULATE);
        kept_parts::add(&kept_parts::WALKED, slots.by_texture.len() as u64);
        let mut reqs_micros = 0u64;
        let (mut gone, mut again, mut clamps) = (Vec::new(), Vec::new(), Vec::new());
        let use_gpu_fp = super::detile::gpu_fingerprint_enabled();
        let mut gpu_reqs = Vec::new();
        static EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let every = *EVERY.get_or_init(|| {
            std::env::var("XH_GPU_KEPT_LOOK_EVERY")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(12)
        });
        HELD.store(slots.by_texture.len() as u64, Relaxed);
        let sliced = kept_slice::sliced(frame);
        let check = kept_slice::mode() == kept_slice::Mode::Check;
        let events = if sliced || check {
            kept_slice::events(frame)
        } else {
            Default::default()
        };
        let mut visited_n = 0u64;
        for (&key, held) in &mut slots.by_texture {
            let visited = !sliced && !check
                || kept_slice::visits(key, frame, held.read, held.resident, &events);
            if sliced && !visited {
                continue;
            }
            visited_n += 1;
            // (`check`: what the full walk does to a texture the slice would not
            // have visited this frame is counted, by kind.)
            let late = check && !visited;
            let texture = &held.texture;
            if texture.gone() {
                if late {
                    kept_slice::deferred(kept_slice::D_GONE);
                }
                gone.push(key);
                continue;
            }
            if !held.read || texture.host_only {
                // (Only views over a texture the host writes, which the
                // title has released since.)
                if texture.remake() {
                    again.push(key);
                }
                continue;
            }
            // (Each texture every `XH_GPU_KEPT_LOOK_EVERY`th frame, 12, at once when
            // the storage layer or a mapping said its memory changed, and in
            // the frame it is first kept: with the textures of a scene made
            // small rather than left out there are some 27,000 of them, and
            // a look at each in every frame took 62 ms of one, run rc1.)
            // (Stage 3 of direct bind: a bind only stamps a texture the title fills as
            // read (`Mirror::used`); it is looked at here, at this look's own pace, as a
            // texture a program picks by an index the GPU works out always was. Looking
            // at every texture a draw read in every frame was tried: run `s3_b1`, the
            // frame's look 18 ms of a frame against 6.6.)
            if !self.owns_textures() {
                // (Stage 3, the mirror of the title's heap: the ids' mirror looks at
                // every texture; here only what became of it is followed, below.)
            } else if self.ids && held.slots.iter().all(|&s| !super::direct::id_any_slot(s)) {
                // (Stage 3: every id holding this texture has lost all slots in the
                // title's heaps and is only staying one frame for in-flight draws;
                // never probe or re-upload its unmapped guest memory.)
                continue;
            } else if held.resident == u32::MAX
                || every <= 1
                || texture.stale()
                || texture.mip_pending()
                || if sliced {
                    kept_slice::look_due(key, frame) || events.contains(&key)
                } else {
                    ((key >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40)
                        .wrapping_add(frame as usize)
                        % every
                        == 0
                }
            {
                // (Sliced: looked at every second visit, every 16th frame (12 before),
                // and at once when an event names it. Its own back-off in
                // `looked_at_for_draw` still decides whether the look reads anything.)
                let timed = laps.on().then(std::time::Instant::now);
                let before = gpu_reqs.len();
                if use_gpu_fp {
                    texture.for_kept_look_batched(Some((host, &mut gpu_reqs)));
                } else {
                    texture.for_kept_look();
                }
                if late && gpu_reqs.len() != before {
                    kept_slice::deferred(kept_slice::D_LOOK);
                }
                if let Some(t) = timed {
                    reqs_micros += t.elapsed().as_micros() as u64;
                }
            }
            if texture.remake() {
                if late {
                    kept_slice::deferred(kept_slice::D_AGAIN);
                }
                again.push(key);
                continue;
            }
            let resident = texture.resident_from();
            if resident != held.resident {
                if late {
                    kept_slice::deferred(kept_slice::D_CLAMP);
                }
                held.resident = resident;
                clamps.push(key);
            }
        }
        kept_parts::add(&kept_parts::VISITED, visited_n);
        laps.lap(kept_parts::WALK);
        if laps.on() {
            // (The looks inside the walk are their own part.)
            kept_parts::MICROS[kept_parts::WALK].fetch_sub(
                reqs_micros.min(kept_parts::MICROS[kept_parts::WALK].load(Relaxed)),
                Relaxed,
            );
            kept_parts::MICROS[kept_parts::REQS].fetch_add(reqs_micros, Relaxed);
            kept_parts::add(&kept_parts::REQS_MADE, gpu_reqs.len() as u64);
        }
        if !gpu_reqs.is_empty() {
            super::detile::submit_fingerprints(host, gpu_reqs);
        }
        laps.lap(kept_parts::SUBMIT_PRINTS);
        let of = |slots: &Slots, key: usize| -> Vec<u32> {
            slots
                .by_texture
                .get(&key)
                .map(|held| held.slots.iter().copied().collect())
                .unwrap_or_default()
        };
        let holds = |slots: &Slots, index: u32, key: usize| matches!(slots.kept.get(&index), Some(Kept::Texture { texture, .. }) if Arc::as_ptr(texture) as usize == key);
        if !gone.is_empty() {
            let null = nulls(host).map_or([0; 3], |n| n.entry(self.samplers));
            for key in gone {
                for index in of(slots, key) {
                    if !holds(slots, index, key) {
                        continue;
                    }
                    // (The key stays: the record is the title's, unchanged, and
                    // names nothing now; looked up again it resolves to null.)
                    KEPT_GONE.fetch_add(1, Relaxed);
                    let was = slots.unkeep(index);
                    bury(was);
                    self.write(index, null);
                }
                slots.by_texture.remove(&key);
            }
            slots.changes += 1;
        }
        for key in clamps {
            for index in of(slots, key) {
                if let Some(Kept::Texture {
                    texture,
                    view,
                    writes: false,
                    clamp,
                }) = slots.kept.get(&index)
                    && Arc::as_ptr(texture) as usize == key
                {
                    let resident = texture.resident_from();
                    if resident != clamp.resident.swap(resident, Relaxed) {
                        // (Held back: written with this clamp when its texture is resident.)
                        if !slots.held_back.contains(&index) {
                            self.write(
                                index,
                                [
                                    0,
                                    view.gpuResourceID().to_raw(),
                                    u64::from(clamp.min_lod(resident).to_bits()),
                                ],
                            );
                        }
                        super::textures::CLAMPS_REMADE.fetch_add(1, Relaxed);
                    }
                }
            }
        }
        laps.lap(kept_parts::GONE_CLAMPS);
        // Made again for the levels the title holds now (or let go, where
        // it holds none any more: then the slot waits, below).
        // Never truncate `again` after `take_remake()` already consumed the flag,
        // or dropped textures stay stuck at low mips permanently.
        for key in again {
            for index in of(slots, key) {
                if holds(slots, index, key) {
                    kept_parts::add(&kept_parts::MADE_AGAIN, 1);
                    let _ = self.sync_slot(slots, host, views, at, index, true);
                }
            }
        }
        laps.lap(kept_parts::AGAIN);
        if heap_textures_on() && textures::effective_filled_bytes() >= heap_budget_bytes() {
            let _ = self.evict_lru_textures(slots, host, frame);
        }
        laps.lap(kept_parts::EVICT);
        self.look_at_waiting(slots, host, views, at);
        laps.lap(kept_parts::WAITING);
        // (Every eighth frame while the budget is nearly used up: `XH_GPU_PLACED_IDLE_PRESSURE`.)
        if frame % 64 == 17 || (frame % 8 == 1 && super::textures::pressed()) {
            super::textures::sweep_placed(frame);
        }
        laps.lap(kept_parts::SWEEP);
    }

    fn used_buffer(&self, slots: &Slots, index: u32) -> Option<Use> {
        let piece = slots.pieces[slots.piece[index as usize].checked_sub(1)? as usize].as_ref()?;
        Some(match slots.kept.get(&index) {
            Some(Kept::Typed(view, Some(shadow))) => {
                Use::Typed(shadow.clone(), view.clone(), false)
            }
            Some(Kept::Typed(view, None)) if piece.arena_resident && !piece.writes => {
                Use::ArenaTyped(view.clone(), false)
            }
            Some(Kept::Typed(view, None)) => {
                Use::Typed(piece.buffer.clone(), view.clone(), piece.writes)
            }
            _ if piece.arena_resident && !piece.writes => Use::ArenaBuffer,
            _ => Use::Buffer(piece.buffer.clone(), piece.writes),
        })
    }

    fn sync_slot(
        &self,
        slots: &mut Slots,
        host: &Host,
        views: &mut Views,
        at: (u64, u32),
        index: u32,
        make_textures: bool,
    ) -> Option<Use> {
        self.sync_slot_inner(slots, host, views, at, index, make_textures, false, false)
    }

    /// [`Mirror::sync_slot_made`], and for the mirror of the ids' heap (stage 3 of direct
    /// bind) whether a bind that reads view `index` has anything left to do for it:
    /// nothing once its entry is a texture the title fills, read only, resident in this
    /// mirror's set and written (`Use::ResidentTexture`, not held back).
    #[allow(clippy::too_many_arguments)]
    fn sync_slot_inner(
        &self,
        slots: &mut Slots,
        host: &Host,
        views: &mut Views,
        at: (u64, u32),
        index: u32,
        make_textures: bool,
        allow_resident_tex: bool,
        from_table: bool,
    ) -> Option<Use> {
        let used = self.sync_slot_made(
            slots,
            host,
            views,
            at,
            index,
            make_textures,
            allow_resident_tex,
            from_table,
        );
        if self.ids {
            let done =
                matches!(used, Some(Use::ResidentTexture)) && !slots.held_back.contains(&index);
            super::direct::settle(index, done.then_some(at.1));
        }
        used
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_slot_made(
        &self,
        slots: &mut Slots,
        host: &Host,
        views: &mut Views,
        at: (u64, u32),
        index: u32,
        make_textures: bool,
        allow_resident_tex: bool,
        from_table: bool,
    ) -> Option<Use> {
        let g0 = super::g0::scope(super::g0::slot(from_table, super::g0::UNDECIDED));
        let g0_is = |kind: u8| g0.retag(super::g0::slot(from_table, kind));
        let handle = self.start + u64::from(index) * if self.samplers { 16 } else { 32 };
        let key = self.key(index);
        // A typed buffer's texture-buffer view costs no memory: made
        // whatever the texture budget says ([`heap_typed_views`]).
        let make_typed = make_textures || heap_typed_views();
        if slots.keys[index as usize] == key {
            // A buffer's entry: current once its piece is.
            if let Some(id) = slots.piece[index as usize].checked_sub(1) {
                if self.refresh(slots, host, views, at, id)
                    && slots.piece[index as usize] == id + 1
                    && !(make_typed && slots.untyped.contains(&index))
                {
                    let shadow_stale = if slots.shadow_typed.contains(&index) {
                        match (slots.pieces[id as usize].as_ref(), slots.kept.get(&index)) {
                            (Some(piece), Some(Kept::Typed(_, Some(shadow)))) => {
                                let entry = self.read(index);
                                let inside =
                                    entry[0].wrapping_sub(piece.buffer.gpuAddress()) as usize;
                                let len = entry[2] & 0xffff_ffff;
                                !rgb32f_matches(&piece.buffer, inside, len, shadow)
                            }
                            _ => true,
                        }
                    } else {
                        false
                    };
                    if !shadow_stale {
                        if from_table && let Some(piece) = slots.pieces[id as usize].as_mut() {
                            piece.last_use_frame = at.1;
                        }
                        g0_is(super::g0::EQ_BUFFER);
                        return self.used_buffer(slots, index);
                    }
                }
                // (Its memory is gone, or its typed view was of the old
                // buffer: looked at anew below.)
            } else {
                match slots.kept.get(&index) {
                    // (Released by the title, evicted by LRU, or to be made again for the
                    // levels the title holds now: looked up anew below.)
                    Some(Kept::Texture { texture, .. })
                        if texture.gone() || texture.remake() || texture.is_evicted() => {}
                    // (A stand-in for a texture made since: looked up anew.)
                    Some(Kept::Texture { texture, view, .. })
                        if texture.made().is_some() && textures::is_stand_in(view) => {}
                    Some(Kept::Texture {
                        texture,
                        view,
                        writes,
                        clamp,
                    }) => {
                        g0_is(super::g0::EQ_TEXTURE);
                        if from_table {
                            texture.touch_use(at.1);
                        }
                        if texture.host_only {
                            texture.ensure_non_volatile();
                        }
                        if !self.ids
                            || !super::direct::picking_live()
                            || super::direct::id_eager_live(index)
                            || texture.stale()
                            || texture.written_piecewise()
                        {
                            texture.for_draw();
                        }
                        if *writes {
                            texture.host_wrote();
                            super::texback::note(texture);
                        }
                        // The upload that just ran (or an earlier one) may have
                        // found more levels of the texture written by the title
                        // than the entry's clamp was made under: the entry says
                        // so from now on (else a streamed texture stays as soft
                        // as it was when its entry was made).
                        let resident = texture.resident_from();
                        if resident != clamp.resident.swap(resident, Relaxed) {
                            // (Held back: written with this clamp when its texture is resident.)
                            if !slots.held_back.contains(&index) {
                                self.write(
                                    index,
                                    [
                                        0,
                                        view.gpuResourceID().to_raw(),
                                        u64::from(clamp.min_lod(resident).to_bits()),
                                    ],
                                );
                            }
                            super::textures::CLAMPS_REMADE.fetch_add(1, Relaxed);
                        }
                        if *writes && texture.depth_uav_twin.is_some() {
                            return Some(Use::DepthTwinUav(texture.clone(), view.clone()));
                        }
                        let front = self.front_video(slots, texture, view, *writes);
                        self.front_log(slots, index, texture, view, *writes, "kept", front);
                        if front {
                            // (The front end's video plane: see `front_video`.)
                            let view = view.clone();
                            let entry = [
                                0,
                                view.gpuResourceID().to_raw(),
                                u64::from(clamp.min_lod(resident).to_bits()),
                            ];
                            if slots.held_back.remove(&index) {
                                self.write(index, entry);
                                if front_all() && front_hold::on() {
                                    front_hold::RELEASED.fetch_add(1, Relaxed);
                                }
                            }
                            FRONT_VIDEO.fetch_add(1, Relaxed);
                            return Some(Use::Texture(view, *writes));
                        }
                        if front_hold::on()
                            && !self.ids
                            && !self.samplers
                            && !super::direct::ever_picked()
                            && slots.held_back.contains(&index)
                        {
                            front_hold::held_read(super::stats::C.frames.load(Relaxed), || {
                                front_hold::describe(texture, *writes, false)
                            });
                        }
                        if allow_resident_tex && !*writes && !texture.host_only {
                            return Some(Use::ResidentTexture);
                        }
                        return Some(Use::Texture(view.clone(), *writes));
                    }
                    Some(Kept::Sampler(_)) => return None,
                    // Null: nothing to make for this record (a texture
                    // that was not to be made may be wanted now).
                    _ if key == 0 || !make_textures => {
                        g0_is(super::g0::EQ_NULL);
                        return None;
                    }
                    _ => {}
                }
            }
        }
        // A texture-buffer view is made for an entry read through a table.
        let _ = super::textures::take_not_resident();
        let view = if key != 0 {
            crate::descriptor::view(handle)
        } else {
            None
        };
        let resolved = match &view {
            Some(view) => {
                let _g0 = super::g0::scope(super::g0::RESOLVE);
                resolve(host, view, make_textures, from_table)
            }
            None => Resolved::Null,
        };
        if let Resolved::LazyUav(texture) = resolved {
            g0_is(super::g0::LAZY_UAV);
            // Leave the host-only UAV texture unmade until a draw/dispatch table binds it
            // OR the backing texture is materialized (RT/copy/SRV), at which point
            // `sync_ready_lazy_uavs` / `sync_buffers` drains `slots.lazy_uavs` automatically.
            // Store the real descriptor `key` (not `u64::MAX`) so full-heap passes under
            // `XH_GPU_HEAP_REGIONS=1` do not misreport deferred UAVs as unseen byte-copies.
            let null = nulls(host).map_or([0; 3], |n| n.entry(self.samplers));
            slots.keys[index as usize] = key;
            slots.piece[index as usize] = 0;
            slots.lazy_uavs.insert(index, (key, texture));
            self.lazy_uav_count.store(slots.lazy_uavs.len(), Relaxed);
            self.write(index, null);
            self.write_stride(index, 0);
            let was = slots.unkeep(index);
            if was.is_some() {
                bury(was);
            }
            return None;
        }
        if !slots.lazy_uavs.is_empty() && slots.lazy_uavs.remove(&index).is_some() {
            self.lazy_uav_count.store(slots.lazy_uavs.len(), Relaxed);
        }
        if !slots.evicted_set.is_empty() {
            slots.evicted_set.remove(&index);
        }
        // A texture that was not made (no memory for it at the title's, or
        // no budget left) is looked for again later. Include texture `View::Shader`
        // skipped due to `!make_textures` as well as `View::Placed` so bindless
        // SRVs never stay permanently NULL after an over-budget frame.
        let skipped_texture_for_budget = !make_textures
            && match &view {
                Some(View::Placed(false, ..)) => true,
                Some(View::Shader(res, _)) => crate::resource::buffer_bytes(*res as This).is_none(),
                _ => false,
            };
        if matches!(resolved, Resolved::Null)
            && (super::textures::take_not_resident() || skipped_texture_for_budget)
            && slots.waits.insert(index)
        {
            slots.waiting.push_back(index);
        }
        let prev_piece = slots.piece[index as usize];
        slots.keys[index as usize] = key;
        slots.piece[index as usize] = 0;
        let null = nulls(host).map_or([0; 3], |n| n.entry(self.samplers));
        // (The front end's video plane, `front_video`: written, not held back.)
        let mut front = false;
        let (entry, kept, used, stride, counter) = match resolved {
            Resolved::Texture {
                texture,
                view,
                writes,
                min_lod,
                clamp,
            } => {
                g0_is(super::g0::MADE_TEXTURE);
                if from_table {
                    texture.touch_use(at.1);
                }
                if writes {
                    texture.host_wrote();
                    super::texback::note(&texture);
                } else if textures::by_use() {
                    texture.fill_before_shown();
                }
                if residency_set() && self.owns_textures() {
                    // (The texture a view is of holds its memory; the view is
                    // not an allocation of its own: a view and its texture
                    // both in the set made the kernel panic when the second
                    // of them was taken out, "IOGPUGroupMemory::
                    // remove_memory_object() memory object not found", runs
                    // x2, L1, L2.)
                    // (A stand-in is its own texture; a texture not made has none.
                    // A texture sub-allocated from `TextureHeapPool` is already
                    // resident via the pool's queue-level `MTLResidencySet`.)
                    if !texture.heap_resident() {
                        slots
                            .to_add
                            .push(allocation_of_texture(texture.made().unwrap_or(&view)));
                    }
                    // (A twin's own texture: views of it are not allocations.)
                    if let Some(twin) = &texture.twin {
                        slots.to_add.push(allocation_of_texture(&twin.uint));
                        slots.to_add.push(allocation_of_texture(&twin.stencil));
                    }
                    if let Some(uint) = texture.depth_uav_twin.as_ref().and_then(|t| t.uint()) {
                        slots.to_add.push(allocation_of_texture(uint));
                    }
                }
                let entry = [
                    0,
                    view.gpuResourceID().to_raw(),
                    u64::from(min_lod.to_bits()),
                ];
                let used = if writes && texture.depth_uav_twin.is_some() {
                    Use::DepthTwinUav(texture.clone(), view.clone())
                } else if {
                    front = self.front_video(slots, &texture, &view, writes);
                    self.front_log(slots, index, &texture, &view, writes, "made", front);
                    front
                } {
                    Use::Texture(view.clone(), writes)
                } else if allow_resident_tex && !writes && !texture.host_only {
                    Use::ResidentTexture
                } else {
                    Use::Texture(view.clone(), writes)
                };
                (
                    entry,
                    Some(Kept::Texture {
                        texture,
                        view,
                        writes,
                        clamp,
                    }),
                    Some(used),
                    0,
                    0,
                )
            }
            Resolved::Buffer {
                at: address,
                len,
                writes,
                stride,
                typed,
            } => match {
                if writes && !self.samplers && super::dump::watch_writable() {
                    let end = self.start + u64::from(self.count) * 32;
                    if len >= 16 << 20 || (address < end && address + len > self.start) {
                        super::dump::big_writable(
                            index,
                            handle,
                            address,
                            len,
                            (self.start, end),
                            at.1,
                        );
                    }
                }
                self.piece(
                    slots,
                    host,
                    views,
                    at,
                    address as usize,
                    len as usize,
                    writes,
                )
            } {
                Some(_)
                    if writes && {
                        super::buffers::note_writable(
                            address as usize,
                            len as usize,
                            "unordered view",
                            at.1,
                        );
                        false
                    } =>
                {
                    unreachable!()
                }
                Some(id) => {
                    let Some(piece) = slots.pieces[id as usize].as_mut() else {
                        return None;
                    };
                    piece.last_use_frame = at.1;
                    slots.piece[index as usize] = id + 1;
                    if prev_piece != id + 1 {
                        piece.push_slot(index, id, &slots.piece);
                    }
                    let offset = address as usize - piece.start;
                    let gpu = piece.base + offset as u64;
                    let arena_resident = piece.arena_resident;
                    // (Inside the Metal buffer the piece's start may lie
                    // past its first byte: a range held by a larger one.)
                    let inside = (gpu - piece.buffer.gpuAddress()) as usize;
                    let view: Option<(Texture, u64, Option<Buffer>)> =
                        typed.filter(|_| make_typed).and_then(|dxgi| {
                            if dxgi == 6 && !writes {
                                let (view, shadow) =
                                    typed_view_rgb32f(host, &piece.buffer, inside, len)?;
                                return Some((view, 0, Some(shadow)));
                            }
                            let key = (inside, len, dxgi, writes);
                            if let Some((found, first)) = piece.typed.get(&key) {
                                cost::TYPED_FOUND.fetch_add(1, Relaxed);
                                return Some((found.clone(), *first, None));
                            }
                            let (made, first) =
                                typed_view(host, &piece.buffer, inside, len, dxgi, writes)?;
                            if piece.typed.len() < 8192 {
                                piece.typed.insert(key, (made.clone(), first));
                            }
                            Some((made, first, None))
                        });
                    if typed.is_some() && view.is_none() && !make_typed {
                        slots.untyped.insert(index);
                    } else if !slots.untyped.is_empty() {
                        slots.untyped.remove(&index);
                    }
                    match view {
                        Some((view, first, Some(shadow))) => {
                            g0_is(super::g0::MADE_TYPED);
                            if residency_set() {
                                slots.to_add.push(allocation_of_buffer(&shadow));
                            }
                            MADE[5].fetch_add(1, Relaxed);
                            let entry = [
                                gpu,
                                view.gpuResourceID().to_raw(),
                                len & 0xffff_ffff | first << 32 | 1 << 63,
                            ];
                            let used = Use::Typed(shadow.clone(), view.clone(), false);
                            (
                                entry,
                                Some(Kept::Typed(view, Some(shadow))),
                                Some(used),
                                stride,
                                1,
                            )
                        }
                        Some((view, first, None)) => {
                            g0_is(super::g0::MADE_TYPED);
                            // (A typed view lies over the piece's buffer, which is
                            // in the set: not added itself, see above.)
                            MADE[5].fetch_add(1, Relaxed);
                            let entry = [
                                gpu,
                                view.gpuResourceID().to_raw(),
                                len & 0xffff_ffff | first << 32 | 1 << 63,
                            ];
                            let used = if arena_resident && !writes {
                                Use::ArenaTyped(view.clone(), false)
                            } else {
                                Use::Typed(piece.buffer.clone(), view.clone(), writes)
                            };
                            (entry, Some(Kept::Typed(view, None)), Some(used), stride, 1)
                        }
                        None => {
                            g0_is(super::g0::MADE_PLAIN);
                            if let Some(dxgi) = typed.filter(|_| make_typed) {
                                typed_view_missing(dxgi, inside, len, writes);
                            }
                            let used = if arena_resident && !writes {
                                Use::ArenaBuffer
                            } else {
                                Use::Buffer(piece.buffer.clone(), writes)
                            };
                            ([gpu, 0, len & 0xffff_ffff], None, Some(used), stride, 1)
                        }
                    }
                }
                None => {
                    g0_is(super::g0::MADE_NULL);
                    (null, None, None, 0, 3)
                }
            },
            Resolved::Sampler(state, bias) => {
                g0_is(super::g0::MADE_SAMPLER);
                (
                    [state.gpuResourceID().to_raw(), 0, u64::from(bias.to_bits())],
                    Some(Kept::Sampler(state)),
                    None,
                    0,
                    2,
                )
            }
            Resolved::Null | Resolved::LazyUav(_) => {
                g0_is(super::g0::MADE_NULL);
                (null, None, None, 0, 3)
            }
        };
        MADE[counter].fetch_add(1, Relaxed);
        // (A texture the residency set has not been committed with: the
        // slot reads null until it has, `entry_after_residency`.)
        let hold = match &kept {
            Some(Kept::Texture { texture, view, .. }) => {
                !front
                    && (entry_after_residency() || !self.owns_textures())
                    && !self.committed(slots, texture, view)
            }
            _ => false,
        };
        if front {
            FRONT_VIDEO.fetch_add(1, Relaxed);
        }
        if hold {
            if front_hold::on() && !self.ids && !self.samplers && !super::direct::ever_picked() {
                front_hold::HOLDS_MADE.fetch_add(1, Relaxed);
                if let Some(Kept::Texture {
                    texture, writes, ..
                }) = &kept
                {
                    front_hold::held_read(super::stats::C.frames.load(Relaxed), || {
                        front_hold::describe(texture, *writes, true)
                    });
                }
            }
            self.write(index, null);
            slots.held_back.insert(index);
            HELD_BACK.fetch_add(1, Relaxed);
            if super::exec::in_flight::snapshot().3 != 0 {
                HELD_BACK_UNDER_WORK.fetch_add(1, Relaxed);
            }
        } else {
            if !slots.held_back.is_empty() {
                slots.held_back.remove(&index);
            }
            self.write(index, entry);
        }
        self.write_stride(index, stride);
        let was = match kept {
            Some(kept) => slots.keep(index, kept),
            None => slots.unkeep(index),
        };
        bury(was);
        used
    }

    /// The entries held back whose texture the residency set has been
    /// committed with: written now ([`entry_after_residency`]). A slot that
    /// keeps something else since is forgotten.
    fn write_held_back(&self, slots: &mut Slots) {
        if slots.held_back.is_empty() {
            return;
        }
        let held: Vec<u32> = slots.held_back.iter().copied().collect();
        for index in held {
            match slots.kept.get(&index) {
                Some(Kept::Texture {
                    texture,
                    view,
                    clamp,
                    ..
                }) => {
                    if self.committed(slots, texture, view) {
                        self.write(
                            index,
                            [
                                0,
                                view.gpuResourceID().to_raw(),
                                u64::from(clamp.min_lod(clamp.resident.load(Relaxed)).to_bits()),
                            ],
                        );
                        slots.held_back.remove(&index);
                        HELD_BACK_WRITTEN.fetch_add(1, Relaxed);
                    }
                }
                _ => {
                    slots.held_back.remove(&index);
                }
            }
        }
    }

    /// Syncs every changed slot of a sampler heap mirror so shaders that index
    /// `SamplerDescriptorHeap[i]` directly (`_SMP(i)`) see the real sampler states
    /// (wrap/repeat, anisotropy, point filtering, shadow comparison) rather than
    /// the initial `ClampToEdge` null sampler.
    pub(crate) fn sync_samplers(&self, host: &Host, epoch: u64) {
        if !self.samplers {
            return;
        }
        if epoch != 0
            && self
                .samplers_epoch
                .load(std::sync::atomic::Ordering::Acquire)
                == epoch
        {
            return;
        }
        let mut slots = self.lock_slots();
        if epoch != 0
            && self
                .samplers_epoch
                .load(std::sync::atomic::Ordering::Relaxed)
                == epoch
        {
            return;
        }
        let null = nulls(host).map_or([0; 3], |n| n.entry(true));
        for index in 0..self.count {
            let key = self.key(index);
            if slots.keys[index as usize] == key {
                continue;
            }
            slots.keys[index as usize] = key;
            let view = if key != 0 {
                crate::descriptor::view(self.handle_of(index))
            } else {
                None
            };
            let resolved = view.map_or(Resolved::Null, |v| resolve(host, &v, false, false));
            let (entry, kept, counter) = match resolved {
                Resolved::Sampler(state, bias) => (
                    [state.gpuResourceID().to_raw(), 0, u64::from(bias.to_bits())],
                    Some(Kept::Sampler(state)),
                    2,
                ),
                _ => (null, None, 3),
            };
            self.write(index, entry);
            MADE[counter].fetch_add(1, Relaxed);
            let was = match kept {
                Some(kept) => slots.keep(index, kept),
                None => slots.unkeep(index),
            };
            bury(was);
        }
        if epoch != 0 {
            self.samplers_epoch
                .store(epoch, std::sync::atomic::Ordering::Release);
        }
    }

    /// A changed record found by a whole-heap pass. Nearly all of them are
    /// the title's per-draw constant buffer views (hundreds of thousands a
    /// frame, copied into the heap as bytes): those take a short way, an
    /// address in the piece of memory the one before was in, mostly.
    fn sync_changed(
        &self,
        slots: &mut Slots,
        host: &Host,
        views: &mut Views,
        at: (u64, u32),
        index: u32,
        last: &mut Option<u32>,
    ) {
        let handle = self.handle_of(index);
        let key = self.key(index);
        // The short ways, for what nearly all changed records are (run rh1:
        // of 60,000 in a pass, 20,000 slots the title emptied, 30,000 plain
        // buffer views, a third of them one record copied into many slots).
        if !self.samplers && key == 0 {
            // No record any more: the null entry.
            let null = nulls(host).map_or([0; 3], |n| n.entry(false));
            self.write(index, null);
            self.write_stride(index, 0);
            slots.keys[index as usize] = 0;
            slots.piece[index as usize] = 0;
            let was = slots.unkeep(index);
            if was.is_some() {
                bury(was);
            }
            if !slots.untyped.is_empty() {
                slots.untyped.remove(&index);
            }
            MADE[3].fetch_add(1, Relaxed);
            return;
        }
        if !self.samplers
            && let Some(view) = crate::descriptor::view(handle)
            && let Some(Resolved::Buffer {
                at: address,
                len: size,
                writes: false,
                stride,
                typed: None,
            }) = buffer_of(&view)
            && address != 0
            && size != 0
        {
            let (start, len) = (address as usize, size as usize);
            let within = |slots: &Slots, id: u32| {
                slots.pieces[id as usize].as_ref().is_some_and(|p| {
                    !p.copy
                        && p.start <= start
                        && p.end >= start + len
                        && (p.epoch == at.0
                            || (pieces_lazy() != Lazy::Off
                                && slots.stamp.holds(id, super::buffers::kept_lost())))
                })
            };
            let id = match *last {
                Some(id) if within(slots, id) => Some(id),
                _ => self.piece(slots, host, views, at, start, len, false),
            };
            if let Some(id) = id
                && let Some(piece) = slots.pieces[id as usize].as_mut()
            {
                *last = Some(id);
                piece.last_use_frame = at.1;
                self.write(
                    index,
                    [
                        piece.base + (start - piece.start) as u64,
                        0,
                        size & 0xffff_ffff,
                    ],
                );
                if slots.piece[index as usize] != id + 1 {
                    slots.piece[index as usize] = id + 1;
                    piece.push_slot(index, id, &slots.piece);
                }
                slots.keys[index as usize] = key;
                self.write_stride(index, stride);
                let was = slots.unkeep(index);
                if was.is_some() {
                    bury(was);
                }
                if !slots.untyped.is_empty() {
                    slots.untyped.remove(&index);
                }
                MADE[1].fetch_add(1, Relaxed);
                return;
            }
        }
        // (`XH_GPU_HEAP_MAKE_TEXTURES=1`: a texture a slot names is made and
        // uploaded here too, not only once a table names the slot: the
        // world's materials pick their textures by a computed index, and
        // without it sample nothing: black albedo, run w9.)
        let _ = self.sync_slot(slots, host, views, at, index, heap_makes_textures());
    }

    /// Slot `to` holds the record `key` that slot `from` was made from in
    /// this pass (the title copies one record into several slots: run rh1,
    /// some 10,000 different records in 65,000 changed slots): its entry,
    /// stride, piece and what it keeps, copied, not made again (no view
    /// looked up, no texture found or looked at, no texture-buffer view
    /// made). False, and nothing done, for anything but a texture or a
    /// typed buffer entry still current.
    fn copy_made(&self, slots: &mut Slots, from: u32, to: u32, key: u64) -> bool {
        if from == to || slots.keys[from as usize] != key {
            return false;
        }
        let kept = match slots.kept.get(&from) {
            Some(Kept::Texture {
                texture,
                view,
                writes,
                clamp,
            }) => {
                if texture.gone() || texture.remake() || texture.is_evicted() {
                    return false;
                }
                texture.touch_use(super::stats::C.frames.load(Relaxed) as u32);
                if *writes {
                    texture.host_wrote();
                    super::texback::note(texture);
                }
                let clamp = Clamp {
                    base: clamp.base,
                    first: clamp.first,
                    resident: std::sync::atomic::AtomicU32::new(clamp.resident.load(Relaxed)),
                };
                Kept::Texture {
                    texture: texture.clone(),
                    view: view.clone(),
                    writes: *writes,
                    clamp,
                }
            }
            Some(Kept::Typed(view, shadow)) => Kept::Typed(view.clone(), shadow.clone()),
            _ => return false,
        };
        let piece = slots.piece[from as usize];
        if let Some(id) = piece.checked_sub(1) {
            let Some(p) = slots.pieces[id as usize].as_mut() else {
                return false;
            };
            p.last_use_frame = super::stats::C.frames.load(Relaxed) as u32;
            if slots.piece[to as usize] != piece {
                p.slots.push(to);
            }
        }
        let typed = matches!(kept, Kept::Typed(_, _));
        slots.keys[to as usize] = key;
        slots.piece[to as usize] = piece;
        // (A source whose entry is held back reads null: so does the copy,
        // and both are written when their texture is resident.)
        if slots.held_back.contains(&from) {
            slots.held_back.insert(to);
        } else if !slots.held_back.is_empty() {
            slots.held_back.remove(&to);
        }
        self.write(to, self.read(from));
        self.write_stride(to, self.read_stride(from));
        if !slots.untyped.is_empty() {
            slots.untyped.remove(&to);
        }
        let was = slots.keep(to, kept);
        bury(was);
        if typed {
            MADE[5].fetch_add(1, Relaxed);
            MADE[1].fetch_add(1, Relaxed);
        } else {
            MADE[0].fetch_add(1, Relaxed);
        }
        SAME_RECORD_COPIES.fetch_add(1, Relaxed);
        true
    }

    fn read_stride(&self, index: u32) -> u32 {
        match &self.strides {
            // SAFETY: as `write_stride`.
            Some(strides) if index < victory_shader::emit::SLOT_STRIDES_COUNT => unsafe {
                strides
                    .contents()
                    .as_ptr()
                    .cast::<u32>()
                    .add(index as usize)
                    .read_unaligned()
            },
            _ => 0,
        }
    }

    /// `XH_GPU_HEAP_CHANGED_LOG=1`: now and then, what the changed records
    /// of a whole-heap pass are (by kind of view, how many different
    /// records among them, and how the slots lie): what making their
    /// entries, some 30,000 a frame, could be spared.
    fn changed_census(&self, found: &[u32]) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("XH_GPU_HEAP_CHANGED_LOG").is_ok_and(|v| v == "1")) {
            return;
        }
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Relaxed) % 97 != 96 || found.len() < 64 {
            return;
        }
        let mut kinds: std::collections::BTreeMap<&'static str, u32> = Default::default();
        let mut keys: std::collections::HashSet<u64> = Default::default();
        let mut runs = 0u32;
        let mut previous = u32::MAX;
        for &index in found {
            runs += u32::from(index != previous.wrapping_add(1));
            previous = index;
            let key = self.key(index);
            keys.insert(key);
            let kind = match crate::descriptor::view(self.handle_of(index)) {
                None if key == 0 => "no record",
                None => "a record of a view that is gone",
                Some(view) => match (&view, buffer_of(&view)) {
                    (View::Constant(..), _) => "constant",
                    (
                        _,
                        Some(Resolved::Buffer {
                            typed: Some(_),
                            writes: true,
                            ..
                        }),
                    ) => "typed buffer, written",
                    (_, Some(Resolved::Buffer { typed: Some(_), .. })) => "typed buffer",
                    (_, Some(Resolved::Buffer { writes: true, .. })) => "buffer, written",
                    (_, Some(Resolved::Buffer { .. })) => "buffer",
                    (_, Some(_)) => "buffer view that is null",
                    (View::Shader(..), None) => "texture",
                    (View::Unordered(..), None) => "texture, written",
                    (View::Placed(false, ..), None) => "placed texture",
                    (View::Placed(true, ..), None) => "placed texture, written",
                    (View::Sampler(_) | View::ConsoleSampler(_), None) => "sampler",
                },
            };
            *kinds.entry(kind).or_default() += 1;
        }
        tracing::info!(changed = found.len(), different_records = keys.len(), runs_of_consecutive_slots = runs, first = found.first().copied().unwrap_or(0), last = found.last().copied().unwrap_or(0), kinds = ?kinds, "XH_GPU_HEAP_CHANGED_LOG: the changed records of a whole-heap pass");
    }

    /// The slots whose record is not the one their entry was made from, in
    /// order, and how many more such are left to the tables: the whole heap
    /// is looked at, 1.2 million records in the world, at every sync, on
    /// `XH_GPU_HEAP_SCAN_THREADS` threads (4; 1: on this one, as before).
    fn changed_records(&self, keys: &[u64], by_table: &[u32], frame: u32) -> (Vec<u32>, u64) {
        self.changed_records_in(keys, by_table, frame, 0, self.count)
    }

    /// [`Self::changed_records`] of the slots `first..end` only.
    fn changed_records_in(
        &self,
        keys: &[u64],
        by_table: &[u32],
        frame: u32,
        first: u32,
        end: u32,
    ) -> (Vec<u32>, u64) {
        let end = end.min(self.count);
        let first = first.min(end);
        let find = |from: u32, to: u32| {
            let (mut found, mut left) = (Vec::new(), 0u64);
            for index in from..to {
                let key = self.key(index);
                if keys[index as usize] != key {
                    // Read through a table in the last few frames: the
                    // draw that reads it next makes it.
                    // So is a constant buffer view (its record says what it
                    // is): the title copies some sixty thousand of those a
                    // frame into a ring of slots, each for the one draw
                    // that names it in a table; programs pick structured
                    // and typed buffers by index, which have strides.
                    let constant = key >> 62 == 1;
                    if (constant && constants_to_tables())
                        || tables_first()
                            && (constant || by_table[index as usize] + TABLE_FRAMES > frame + 1)
                    {
                        left += 1;
                        continue;
                    }
                    found.push(index);
                }
            }
            (found, left)
        };
        static THREADS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let threads = (*THREADS.get_or_init(|| {
            std::env::var("XH_GPU_HEAP_SCAN_THREADS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(4)
        }))
        .clamp(1, 16);
        if threads == 1 || end - first < 1 << 16 {
            return find(first, end);
        }
        let step = (end - first).div_ceil(threads);
        std::thread::scope(|scope| {
            let find = &find;
            let parts: Vec<_> = (1..threads)
                .map(|t| {
                    scope.spawn(move || {
                        find(
                            (first + t * step).min(end),
                            (first + (t + 1) * step).min(end),
                        )
                    })
                })
                .collect();
            let (mut found, mut left) = find(first, (first + step).min(end));
            for part in parts {
                if let Ok((more, more_left)) = part.join() {
                    found.extend(more);
                    left += more_left;
                }
            }
            (found, left)
        })
    }

    /// For the caller of [`Self::sync_buffers`] (`arm-replay`'s once-a-frame
    /// sync): whether a record of the heap may have changed since the last
    /// sync: a watched page written, a slot to look at again, a write by
    /// the descriptor methods. True whenever it cannot know (no watch).
    pub(crate) fn changed_since_sync(&self) -> bool {
        // (The ids' own heap: every write of it is noted, and the notes are taken up by
        // `drain_written_fast` where the frame's pass is reused. Run `s3_a2`: passed over
        // whole 40 times a frame, 27 ms of one.)
        if self.ids {
            return false;
        }
        let slots = self.lock_slots();
        let Some(watch) = slots.watch.filter(|&w| w != usize::MAX && heap_watch()) else {
            return true;
        };
        if !slots.recheck.is_empty() || xenora_host::services::memory::track::any_dirty(watch) {
            return true;
        }
        drop(slots);
        let stride = if self.samplers { 16u64 } else { 32 };
        let end = self.start + u64::from(self.count) * stride;
        WRITTEN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(handle, _)| (self.start..end).contains(&handle))
    }

    /// `XH_GPU_HEAP_WATCH`: the changed records in the pages of the heap
    /// written since the last pass (all of them at the first), the slots a
    /// piece made null since, and what the descriptor methods wrote; every
    /// `XH_GPU_HEAP_WATCH_FULL` frames a whole pass instead, which counts
    /// what the watch would have missed (`watch_missed`: should stay 0).
    fn changed_watched(
        &self,
        slots: &mut Slots,
        watch: usize,
        frame: u32,
        mine: &[(u64, u32)],
    ) -> (Vec<u32>, u64) {
        use xenora_host::services::memory::track;
        let mut pages = Vec::new();
        let Some(base) = track::take_dirty(watch, &mut pages) else {
            return (Vec::new(), 0);
        };
        let page = track::host_page();
        let stride = if self.samplers { 16usize } else { 32 };
        let start = self.start as usize;
        let end = start + self.count as usize * stride;
        let mut found = Vec::new();
        let mut visited = 0u64;
        for &p in &pages {
            let lo = (base + p as usize * page).max(start);
            let hi = (base + (p as usize + 1) * page).min(end);
            if lo >= hi {
                continue;
            }
            let (first, last) = (
                ((lo - start) / stride) as u32,
                (hi - start).div_ceil(stride) as u32,
            );
            visited += u64::from(last - first);
            for index in first..last.min(self.count) {
                if slots.keys[index as usize] != self.key(index) {
                    found.push(index);
                }
            }
        }
        for index in std::mem::take(&mut slots.recheck) {
            if index < self.count && slots.keys[index as usize] != self.key(index) {
                found.push(index);
            }
        }
        for &(handle, count) in mine {
            let Some(first) = self.index(handle) else {
                continue;
            };
            found.extend(
                (first..first.saturating_add(count).min(self.count))
                    .filter(|&i| slots.keys[i as usize] != self.key(i)),
            );
        }
        let full = heap_watch_full();
        if full != 0 && frame + 1 >= slots.watch_full + full {
            slots.watch_full = frame + 1;
            let (all, _) = self.changed_records(&slots.keys, &slots.by_table, frame);
            cost::SCANNED.fetch_add(u64::from(self.count) * 12, Relaxed);
            let seen: IdSet = found.iter().map(|&i| i as usize).collect();
            let missed = all
                .iter()
                .filter(|&&i| !seen.contains(&(i as usize)))
                .count() as u64;
            if missed != 0 {
                let n = cost::WATCH_MISSED.fetch_add(missed, Relaxed);
                if n < 8 {
                    tracing::warn!(
                        missed,
                        frame,
                        "XH_GPU_HEAP_WATCH: a whole pass found changed records the write watch had not marked (made now)"
                    );
                }
            }
            found = all;
        }
        found.sort_unstable();
        found.dedup();
        // What a whole pass leaves to the tables, left here too: constant
        // buffer records (`XH_GPU_HEAP_SCAN_CONSTANTS=0`, as a whole pass
        // leaves them at every pass: the draw that names one makes it), and
        // (`XH_GPU_HEAP_TABLES_FIRST`) slots a table read lately, which a
        // later whole pass would make once the tables stop reading them:
        // those are looked at again by the next pass, no write marks them.
        let mut left = 0u64;
        if constants_to_tables() || tables_first() {
            found.retain(|&index| {
                let key = self.key(index);
                let constant = key >> 62 == 1;
                if constant && constants_to_tables() {
                    left += 1;
                    return false;
                }
                if tables_first()
                    && (constant || slots.by_table[index as usize] + TABLE_FRAMES > frame + 1)
                {
                    left += 1;
                    slots.recheck.push(index);
                    return false;
                }
                true
            });
        }
        cost::WATCH_SYNCS.fetch_add(1, Relaxed);
        cost::WATCH_PAGES.fetch_add(pages.len() as u64, Relaxed);
        cost::WATCH_SLOTS.fetch_add(visited, Relaxed);
        cost::SCANNED.fetch_add(visited * 12, Relaxed);
        (found, left)
    }

    /// [`Self::changed_records`] over the blocks `blocks` only
    /// (`XH_GPU_HEAP_HOT_BLOCKS`), on this thread.
    fn changed_in_blocks(
        &self,
        keys: &[u64],
        by_table: &[u32],
        frame: u32,
        blocks: &[u32],
    ) -> (Vec<u32>, u64) {
        let (mut found, mut left) = (Vec::new(), 0u64);
        for &b in blocks {
            for index in b * HOT_BLOCK..((b + 1) * HOT_BLOCK).min(self.count) {
                let key = self.key(index);
                if keys[index as usize] != key {
                    let constant = key >> 62 == 1;
                    if (constant && constants_to_tables())
                        || tables_first()
                            && (constant || by_table[index as usize] + TABLE_FRAMES > frame + 1)
                    {
                        left += 1;
                        continue;
                    }
                    found.push(index);
                }
            }
        }
        (found, left)
    }

    /// Every buffer view of the heap made current, for a shader that picks
    /// buffers by an index it computes; and textures whose host texture
    /// exists already. Returns everything the heap's entries point at
    /// (each resource once), to be made resident.
    ///
    /// shortcut: the Metal buffers that entries nothing read through a
    /// table point into are made again once a frame, not in every
    /// submission: such a buffer stays alive with its entries and is the
    /// title's memory itself, unless the title had other pages mapped at
    /// that address since (then those entries read the old pages until the
    /// next frame).
    pub(crate) fn sync_buffers(
        &self,
        host: &Host,
        views: &mut Views,
        (epoch, frame): (u64, u32),
    ) -> Synced {
        use super::stats::{C, add};
        let _front_hold = front_hold::timer(
            &front_hold::SYNC_BUFFERS_NS,
            &front_hold::SYNC_BUFFERS_MAX_NS,
        );
        let started = std::time::Instant::now();
        let lap = |counter: &AtomicU64, since: &mut std::time::Instant| {
            add(counter, since.elapsed().as_micros() as u64);
            *since = std::time::Instant::now();
        };
        let mut since = started;
        PICKED.store(u64::from(frame), Relaxed);
        if !self.ids {
            PICKED_TITLE.store(u64::from(frame), Relaxed);
            NOTES_DROPPED.store(false, Relaxed);
        }
        let mut slots = self.lock_slots();
        // (With the memory service reporting replaced mappings, a piece is
        // current until one is reported; without, once a frame.)
        let kept = super::buffers::listening();
        let id_of = |p: &Piece| objc2::rc::Retained::as_ptr(&p.buffer.0).cast::<()>() as usize;
        let mut invalidated_in_place = false;
        let lazy = if kept { pieces_lazy() } else { Lazy::Off };
        if lazy != Lazy::Off {
            // (`XH_GPU_HEAP_PIECES_LAZY`, see `Stamp`: the walk only when a
            // kept buffer was let go since the last one.)
            let lost = super::buffers::kept_lost();
            if slots.stamp.stands(lost) {
                PIECES_STAMP_SYNCS.fetch_add(1, Relaxed);
                if lazy == Lazy::Check {
                    let stamped: Vec<u32> = (0..slots.pieces.len() as u32)
                        .filter(|&id| {
                            slots.stamp.holds(id, lost) && slots.pieces[id as usize].is_some()
                        })
                        .collect();
                    let still = super::buffers::still_kept_each(
                        stamped
                            .iter()
                            .filter_map(|&id| slots.pieces[id as usize].as_ref())
                            .map(|p| (p.buffer.contents().as_ptr() as usize, &p.buffer)),
                    );
                    PIECES_CHECKED.fetch_add(stamped.len() as u64, Relaxed);
                    for (&id, still) in stamped.iter().zip(still) {
                        if !still {
                            // (And made again below, as before.)
                            slots.stamp.leave(id);
                            if PIECES_CHECK_WRONG.fetch_add(1, Relaxed) < 16
                                && let Some(p) = slots.pieces[id as usize].as_ref()
                            {
                                tracing::warn!(
                                    piece = format_args!("{:#x}..{:#x}", p.start, p.end),
                                    lost,
                                    frame,
                                    "XH_GPU_HEAP_PIECES_LAZY=check: a piece taken as kept is not"
                                );
                            }
                        }
                    }
                }
            } else {
                slots.stamp.begin(lost);
                let all: Vec<u32> = (0..slots.pieces.len() as u32)
                    .filter(|&id| slots.pieces[id as usize].as_ref().is_some_and(|p| !p.copy))
                    .collect();
                let still = super::buffers::still_kept_each(
                    all.iter()
                        .filter_map(|&id| slots.pieces[id as usize].as_ref())
                        .map(|p| (p.buffer.contents().as_ptr() as usize, &p.buffer)),
                );
                PIECES_WALKS.fetch_add(1, Relaxed);
                PIECES_LOOKED.fetch_add(all.len() as u64, Relaxed);
                for (&id, still) in all.iter().zip(still) {
                    if still {
                        slots.stamp.join(id, lost);
                    }
                }
            }
            slots.kept_check = None;
            // The pieces without the stamp (copies, pieces made since the
            // walk, pieces over memory nothing keeps): as before.
            let stamp = &slots.stamp;
            let loose: Vec<u32> = (0..slots.pieces.len() as u32)
                .filter(|&id| !stamp.holds(id, lost))
                .filter(|&id| {
                    slots.pieces[id as usize]
                        .as_ref()
                        .is_some_and(|p| p.epoch != epoch)
                })
                .collect();
            if !loose.is_empty() {
                invalidated_in_place = true;
            }
            for id in loose {
                self.refresh(&mut slots, host, views, (epoch, frame), id);
            }
        } else if kept
            && pieces_by_edits()
            && let Some((edits, _)) = &slots.kept_check
            && *edits == super::buffers::kept_edits()
        {
            // (No kept buffer was kept, replaced or let go since the last
            // sync looked: the pieces it found kept, each over the same
            // buffer still, are kept now, without a lookup each: 0.7 ms a
            // sync before, over some 7,500 pieces, run wd1. A piece remade
            // since over another buffer is looked at as before.)
            let check = heap_sync_check();
            let (edits, found) = slots.kept_check.take().unwrap_or_default();
            let mut moved = Vec::with_capacity(found.len());
            for &(id, buffer) in &found {
                if let Some(Some(p)) = slots.pieces.get_mut(id as usize)
                    && !p.copy
                    && id_of(p) == buffer
                {
                    (p.epoch, p.frame) = (epoch, frame);
                    moved.push((id, buffer));
                }
            }
            if check {
                let still = super::buffers::still_kept_each(
                    moved
                        .iter()
                        .filter_map(|&(id, _)| slots.pieces[id as usize].as_ref())
                        .map(|p| (p.buffer.contents().as_ptr() as usize, &p.buffer)),
                );
                let wrong = still.iter().filter(|s| !**s).count();
                SYNC_CHECKED.fetch_add(moved.len() as u64, Relaxed);
                if wrong != 0 {
                    SYNC_CHECK_WRONG.fetch_add(wrong as u64, Relaxed);
                    tracing::warn!(
                        wrong,
                        of = moved.len(),
                        heap = format_args!("{:#x}", self.start),
                        "XH_GPU_HEAP_SYNC_CHECK: pieces taken as kept that are not"
                    );
                }
            }
            SYNC_PIECES_FAST.fetch_add(1, Relaxed);
            slots.kept_check = Some((edits, moved));
        } else if kept {
            let edits = super::buffers::kept_edits();
            // (The kept buffers looked at once for all pieces: asked piece by
            // piece, under the lock each time, it took 2 ms a sync.)
            let stale: Vec<usize> = (0..slots.pieces.len())
                .filter(|&id| {
                    slots.pieces[id]
                        .as_ref()
                        .is_some_and(|p| p.epoch != epoch && !p.copy)
                })
                .collect();
            let still = super::buffers::still_kept_each(
                stale
                    .iter()
                    .filter_map(|&id| slots.pieces[id].as_ref())
                    .map(|p| (p.buffer.contents().as_ptr() as usize, &p.buffer)),
            );
            for (id, still) in stale.into_iter().zip(still) {
                if still && let Some(piece) = slots.pieces[id].as_mut() {
                    (piece.epoch, piece.frame) = (epoch, frame);
                }
            }
            // (Which pieces are kept now, with their buffers, for the next
            // sync to take without asking: one more look under the lock.)
            SYNC_PIECES_SLOW.fetch_add(1, Relaxed);
            let current: Vec<u32> = (0..slots.pieces.len() as u32)
                .filter(|&id| {
                    slots.pieces[id as usize]
                        .as_ref()
                        .is_some_and(|p| p.epoch == epoch && !p.copy)
                })
                .collect();
            let still = super::buffers::still_kept_each(
                current
                    .iter()
                    .filter_map(|&id| slots.pieces[id as usize].as_ref())
                    .map(|p| (p.buffer.contents().as_ptr() as usize, &p.buffer)),
            );
            let found: Vec<(u32, usize)> = current
                .iter()
                .zip(still)
                .filter(|(_, still)| *still)
                .filter_map(|(&id, _)| slots.pieces[id as usize].as_ref().map(|p| (id, id_of(p))))
                .collect();
            slots.kept_check = Some((edits, found));
        }
        if lazy == Lazy::Off {
            for id in 0..slots.pieces.len() as u32 {
                if slots.pieces[id as usize].as_ref().is_some_and(|p| {
                    if kept {
                        p.epoch != epoch
                    } else {
                        p.frame != frame
                    }
                }) {
                    invalidated_in_place = true;
                    self.refresh(&mut slots, host, views, (epoch, frame), id);
                }
            }
        }
        lap(&C.heap_pieces_micros, &mut since);
        if self.ids {
            drop(slots);
            super::direct::sweep_freed_persistent(frame);
            slots = self.lock_slots();
            lap(&C.heap_scan_find_micros, &mut since);
        }
        {
            // Now and then: what the pieces are (how many Metal buffers the
            // heap's buffer entries need, and whether they are kept).
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) % 512 == 0 && tracing::enabled!(tracing::Level::INFO) {
                let (
                    mut small,
                    mut medium,
                    mut large,
                    mut managed,
                    mut copies,
                    mut slots_in,
                    mut bytes,
                ) = (0u32, 0u32, 0u32, 0u32, 0u32, 0usize, 0usize);
                let (mut longest, mut over_4096) = (0usize, 0u32);
                for piece in slots.pieces.iter().flatten() {
                    match piece.end - piece.start {
                        0..=4096 => small += 1,
                        4097..=65536 => medium += 1,
                        _ => large += 1,
                    }
                    managed += u32::from(xenora_host::services::memory::vm::manages(
                        piece.start,
                        piece.end - piece.start,
                    ));
                    copies += u32::from(piece.copy);
                    slots_in += piece.slots.len();
                    longest = longest.max(piece.slots.len());
                    over_4096 += u32::from(piece.slots.len() >= 4096);
                    bytes += piece.end - piece.start;
                }
                let textures = slots.by_texture.len();
                tracing::info!(regions = %regions::line(self.transient.get().copied().flatten()), tables_own = %own::line(), same_record_copies = SAME_RECORD_COPIES.load(Relaxed), hot_syncs = HOT_SYNCS.load(Relaxed), hot_blocks_looked = HOT_BLOCKS_LOOKED.load(Relaxed), cold_changes = COLD_CHANGES.load(Relaxed), pieces = slots.pieces.iter().flatten().count(), small, medium, large, managed, copies, slots_in, longest_slot_list = longest, slot_lists_of_4096_or_more = over_4096, mb = bytes >> 20, textures, "heap mirror: the Metal buffers its buffer entries point into (by size: a page, up to 64 KiB, larger; in memory the service manages; copies)");
            }
        }
        // Which records changed: every slot is looked at once a frame
        // (most hold what they held); in between, the slots the title wrote
        // through the descriptor methods.
        //
        // shortcut: a record the title copies into the heap as bytes is
        // seen by shaders that pick from the heap up to two frames late.
        let (mine, lost) = {
            let mut written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            let stride = if self.samplers { 16u64 } else { 32 };
            let end = self.start + u64::from(self.count) * stride;
            let mut mine = Vec::new();
            written.retain(|&(handle, count)| {
                let here = (self.start..end).contains(&handle);
                if here {
                    mine.push((handle, count));
                }
                !here
            });
            (mine, LOST.load(Relaxed))
        };
        // (Every other frame: the title copies its per-draw records into
        // the heap as bytes by the hundred thousand a frame, and those are
        // read through tables, which look at their slots themselves.)
        // (`XH_GPU_HEAP_HOT_BLOCKS=1`: after the frame's first whole-heap
        // pass, the later syncs of the frame look only at the blocks of
        // slots that changed in the last `HOT_FRAMES` frames, and at the
        // slots the descriptor methods wrote.)
        let hot = hot_blocks()
            && !self.samplers
            && !self.ids
            && slots.scanned.1 == lost
            && slots.scanned.0 == frame + 1;
        // (`XH_GPU_HEAP_REGIONS`: the heap's transient part begins at this
        // slot; after the frame's first pass over every slot, the later
        // syncs of the frame look at that part only, and at the slots the
        // descriptor methods wrote: see `heap_regions`.)
        let regions = if self.samplers || self.ids {
            0
        } else {
            heap_regions()
        };
        let transient = if regions != 0 { self.transient() } else { None };
        let scan_every = scan_frames(regions != 0 && tables_own() == 1);
        let regional = transient.filter(|_| {
            slots.scanned.1 == lost
                && slots.scanned.0 != 0
                && frame + 1 < slots.scanned.0 + scan_every.max(1)
        });
        // (Stage 3, the ids' heap: host memory whose writes are all noted in
        // `WRITTEN`; a full pass runs only on the first sync and when `LOST`
        // moved, e.g. `direct::picking`.)
        let full_due = if self.ids {
            slots.scanned.1 != lost || slots.scanned.0 == 0
        } else {
            slots.scanned.1 != lost
                || slots.scanned.0 == 0
                || frame + 1 >= slots.scanned.0 + scan_every
        };
        // (Whether the sync before this one was in this frame or the one
        // before: only then were the descriptor methods' writes all noted,
        // `written`.)
        let followed = slots.scanned.1 == lost && slots.scanned.0 != 0 && slots.scanned.0 >= frame;
        if hot || regional.is_some() || full_due {
            MADE[4].fetch_add(u64::from(!hot && regional.is_none()), Relaxed);
            let mut last = None;
            // (The ids' heap is host memory: no write watch; its writes are all noted.)
            let watched = heap_watch() && !self.samplers && !self.ids;
            if watched && slots.watch.is_none() {
                let watch = xenora_host::services::memory::track::watch(
                    self.start as usize,
                    self.count as usize * 32,
                );
                if watch.is_none() {
                    tracing::warn!(
                        heap = format_args!("{:#x}", self.start),
                        "XH_GPU_HEAP_WATCH: no write watch left for this heap: whole-heap passes"
                    );
                }
                slots.watch = Some(watch.unwrap_or(usize::MAX));
            }
            let watch = slots.watch.filter(|&w| watched && w != usize::MAX);
            let (found, left) = if let Some(watch) = watch {
                slots.scanned = (frame + 1, lost);
                self.changed_watched(&mut slots, watch, frame, &mine)
            } else if let Some(first) = regional {
                // (`XH_GPU_HEAP_TABLES_OWN`: the transient part is not
                // looked at; `check`: looked at and made as before, and
                // the slots noted for the count at the next frame's pass.)
                let own = tables_own();
                let (mut found, mut left) = if own == 1 {
                    own::SYNCS.fetch_add(1, Relaxed);
                    (Vec::new(), 0)
                } else {
                    cost::SCANNED.fetch_add(u64::from(self.count - first) * 12, Relaxed);
                    self.changed_records_in(&slots.keys, &slots.by_table, frame, first, self.count)
                };
                if own == 2 {
                    own::SYNCS.fetch_add(1, Relaxed);
                    own::CHECK_MADE.fetch_add(found.len() as u64, Relaxed);
                    if slots.own_made.0 != frame + 1 {
                        slots.own_made = (frame + 1, Vec::new());
                    }
                    slots.own_made.1.extend_from_slice(&found);
                }
                // (What the descriptor methods wrote, wherever it lies, and
                // the slots a piece that went made null.)
                for &(handle, count) in &mine {
                    let Some(at) = self.index(handle) else {
                        continue;
                    };
                    found.extend(
                        (at..at.saturating_add(count).min(self.count))
                            .filter(|&i| slots.keys[i as usize] != self.key(i)),
                    );
                }
                for index in std::mem::take(&mut slots.recheck) {
                    if index < self.count && slots.keys[index as usize] != self.key(index) {
                        found.push(index);
                    }
                }
                if regions == 1 {
                    for &index in &slots.hot_persistent {
                        if index < self.count && slots.keys[index as usize] != self.key(index) {
                            found.push(index);
                        }
                    }
                }
                found.sort_unstable();
                found.dedup();
                regions::SYNCS.fetch_add(1, Relaxed);
                if regions == 2 {
                    // (`check`: a pass over every slot as well; what it
                    // finds in the persistent part that this sync did not
                    // is counted, and made, so the picture is the old
                    // path's.)
                    let (all, left_all) = self.changed_records(&slots.keys, &slots.by_table, frame);
                    cost::SCANNED.fetch_add(u64::from(self.count) * 12, Relaxed);
                    let (mut records, mut gone) = (0u64, 0u64);
                    for &index in all.iter().take_while(|&&i| i < first) {
                        if found.binary_search(&index).is_err() {
                            if self.key(index) == 0 {
                                gone += 1
                            } else {
                                records += 1
                            }
                            regions::say(
                                self.start,
                                index,
                                self.key(index),
                                frame,
                                "a sync of the transient part would have left it",
                            );
                        }
                    }
                    regions::MISSED.fetch_add(records, Relaxed);
                    regions::MISSED_GONE.fetch_add(gone, Relaxed);
                    found.extend(all);
                    found.sort_unstable();
                    found.dedup();
                    left = left_all;
                }
                (found, left)
            } else if hot {
                let blocks: Vec<u32> = {
                    let marks = HOT.lock().unwrap_or_else(|e| e.into_inner());
                    marks
                        .iter()
                        .find(|(start, _)| *start == self.start)
                        .map_or_else(Vec::new, |(_, m)| {
                            (0..m.len() as u32)
                                .filter(|&b| m[b as usize] + HOT_FRAMES > frame + 1)
                                .collect()
                        })
                };
                let (mut found, left) =
                    self.changed_in_blocks(&slots.keys, &slots.by_table, frame, &blocks);
                // (And what the descriptor methods wrote, wherever it lies.)
                for &(handle, count) in &mine {
                    let Some(first) = self.index(handle) else {
                        continue;
                    };
                    found.extend(
                        (first..first.saturating_add(count).min(self.count))
                            .filter(|&i| slots.keys[i as usize] != self.key(i)),
                    );
                }
                found.sort_unstable();
                found.dedup();
                HOT_SYNCS.fetch_add(1, Relaxed);
                HOT_BLOCKS_LOOKED.fetch_add(blocks.len() as u64, Relaxed);
                cost::SCANNED.fetch_add(blocks.len() as u64 * u64::from(HOT_BLOCK) * 12, Relaxed);
                (found, left)
            } else {
                slots.scanned = (frame + 1, lost);
                // (`XH_GPU_HEAP_TABLES_OWN=check`: what became of the
                // transient slots the passes of an earlier frame made.)
                let (made_in, made) = std::mem::take(&mut slots.own_made);
                if made_in != 0 && made_in != frame + 1 {
                    let asked = made
                        .iter()
                        .filter(|&&i| slots.by_table[i as usize] == made_in)
                        .count() as u64;
                    own::CHECK_ASKED.fetch_add(asked, Relaxed);
                    own::CHECK_UNASKED.fetch_add(made.len() as u64 - asked, Relaxed);
                } else {
                    slots.own_made = (made_in, made);
                }
                let (found, left) = self.changed_records(&slots.keys, &slots.by_table, frame);
                // (Each slot's three record words read.)
                cost::SCANNED.fetch_add(u64::from(self.count) * 12, Relaxed);
                if hot_blocks() && !self.samplers {
                    let mut marks = HOT.lock().unwrap_or_else(|e| e.into_inner());
                    if !marks.iter().any(|(start, _)| *start == self.start) {
                        marks.push((self.start, vec![0; self.count.div_ceil(HOT_BLOCK) as usize]));
                    }
                    let Some((_, m)) = marks.iter_mut().find(|(start, _)| *start == self.start)
                    else {
                        unreachable!()
                    };
                    // (Changes found in a block cold until now: what the
                    // later syncs of the frame before would not have seen
                    // had they been written before them.)
                    let mut cold = 0u64;
                    for &index in &found {
                        let b = (index / HOT_BLOCK) as usize;
                        cold += u64::from(m[b] + HOT_FRAMES <= frame);
                        m[b] = frame + 1;
                    }
                    COLD_CHANGES.fetch_add(cold, Relaxed);
                }
                if let Some(first) = transient {
                    // The frame's pass over every slot: what changed in
                    // the persistent part with no descriptor method saying
                    // so (`found` is in slot order). A slot the title gave
                    // back (its record gone under the free list's link) is
                    // expected; a record is what the decoded contract says
                    // does not happen, and each one was read up to a frame
                    // late by programs that pick it by index.
                    let mut told: Vec<u32> = std::mem::take(&mut slots.recheck);
                    for &(handle, count) in &mine {
                        let Some(at) = self.index(handle) else {
                            continue;
                        };
                        told.extend(at..at.saturating_add(count).min(self.count));
                    }
                    // (And what they wrote while this pass read the heap:
                    // noted after `mine` was taken, seen by the pass already.
                    // Those notes stay for the next sync.)
                    let during = {
                        let written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
                        let stride = if self.samplers { 16u64 } else { 32 };
                        noted_for(
                            &written,
                            self.start,
                            self.start + u64::from(self.count) * stride,
                        )
                    };
                    let before = told.len();
                    for &(handle, count) in &during {
                        let Some(at) = self.index(handle) else {
                            continue;
                        };
                        told.extend(at..at.saturating_add(count).min(self.count));
                    }
                    regions::DURING.fetch_add((told.len() - before) as u64, Relaxed);
                    told.sort_unstable();
                    let (mut records, mut gone) = (0u64, 0u64);
                    for &index in found.iter().take_while(|&&i| i < first) {
                        if !followed || told.binary_search(&index).is_ok() {
                            continue;
                        }
                        if self.key(index) == 0 {
                            gone += 1;
                        } else {
                            records += 1;
                            regions::UNSEEN_KIND[(self.key(index) >> 62) as usize & 3]
                                .fetch_add(1, Relaxed);
                            regions::say(
                                self.start,
                                index,
                                self.key(index),
                                frame,
                                "found by the frame's pass over every slot",
                            );
                            if slots.hot_persistent.len() < 4096
                                && slots.hot_persistent_set.insert(index)
                            {
                                slots.hot_persistent.push(index);
                            }
                        }
                    }
                    regions::FULL.fetch_add(1, Relaxed);
                    regions::UNSEEN.fetch_add(records, Relaxed);
                    regions::GONE.fetch_add(gone, Relaxed);
                }
                (found, left)
            };
            lap(&C.heap_scan_find_micros, &mut since);
            let mut changed = 0u64;
            self.changed_census(&found);
            // (`XH_GPU_HEAP_SAME_RECORD`: the slot each record was last made
            // into in this pass, for the copies of it in other slots.)
            let same = same_record() && !self.samplers;
            let mut made: HashMap<u64, u32, std::hash::BuildHasherDefault<IdHasher>> =
                Default::default();
            // (`XH_GPU_HEAP_TABLES_OWN=1`, the frame's pass over every
            // slot: a transient slot whose record changed is not MADE (run
            // wp2: that pass then made a whole frame's tables at once,
            // 54,700 slots a frame, as many as all the syncs made before);
            // its entry is emptied, so that it holds nothing alive, and the
            // bind of the draw that reads it makes it.)
            let leave_from = if tables_own() == 1 && regional.is_none() {
                transient
            } else {
                None
            };
            let nothing = leave_from.and_then(|_| nulls(host)).map(|n| n.view());
            for index in found {
                if let (Some(first), Some(nothing)) = (leave_from, nothing)
                    && index >= first
                {
                    if slots.keys[index as usize] != u64::MAX {
                        self.write(index, nothing);
                        self.write_stride(index, 0);
                        slots.piece[index as usize] = 0;
                        slots.keys[index as usize] = u64::MAX;
                        bury(slots.unkeep(index));
                        own::EMPTIED.fetch_add(1, Relaxed);
                        invalidated_in_place = true;
                    }
                    continue;
                }
                // (Still: making one record's entry may null others, which
                // the next pass finds.)
                let key = self.key(index);
                // (Stage 3, the ids' heap: a view no persistent slot of the title's heap
                // names is made by the bind of the draw that reads it, `direct::eager`.)
                if self.ids
                    && key != 0
                    && slots.keys[index as usize] != key
                    && !super::direct::eager(index)
                {
                    continue;
                }
                if slots.keys[index as usize] != key {
                    changed += 1;
                    view_census::changed(key, frame);
                    if same
                        && key != 0
                        && let Some(&from) = made.get(&key)
                        && self.copy_made(&mut slots, from, index, key)
                    {
                        continue;
                    }
                    self.sync_changed(&mut slots, host, views, (epoch, frame), index, &mut last);
                    if same
                        && key != 0
                        && slots.keys[index as usize] == key
                        && matches!(
                            slots.kept.get(&index),
                            Some(Kept::Texture { .. } | Kept::Typed(_, _))
                        )
                    {
                        made.insert(key, index);
                    }
                }
            }
            add(&C.heap_scan_changed, changed);
            add(&C.heap_scan_left_to_tables, left);
            lap(&C.heap_scan_micros, &mut since);
        } else {
            for (handle, count) in mine {
                let Some(first) = self.index(handle) else {
                    continue;
                };
                let mut last = None;
                for index in first..first.saturating_add(count).min(self.count) {
                    let key = self.key(index);
                    if slots.keys[index as usize] != key
                        && !(self.ids && key != 0 && !super::direct::eager(index))
                    {
                        self.sync_changed(
                            &mut slots,
                            host,
                            views,
                            (epoch, frame),
                            index,
                            &mut last,
                        );
                    }
                }
            }
        }
        lap(&C.heap_written_micros, &mut since);
        if !self.samplers && slots.looked != frame + 1 && kept_look() && !super::wire::enabled() {
            slots.looked = frame + 1;
            if self.ids {
                let mut laps = kept_parts::Laps::start();
                kept_parts::add(
                    &kept_parts::UNKEEP_WALKED,
                    (slots.kept.len() + slots.waits.len() + slots.lazy_uavs.len()) as u64,
                );
                if unkeep_ids() {
                    super::direct::flips::unkeeping(true);
                    self.unkeep_inactive_ids(&mut slots, host, frame);
                    super::direct::flips::unkeeping(false);
                }
                laps.lap(kept_parts::UNKEEP_IDS);
            }
            {
                let _g0 = super::g0::scope(super::g0::LOOK_AT_KEPT);
                self.look_at_kept(&mut slots, host, views, (epoch, frame));
            }
            invalidated_in_place = true;
            lap(&C.heap_kept_micros, &mut since);
        }
        if !self.samplers && !slots.shadow_typed.is_empty() {
            let shadow_slots: Vec<u32> = slots.shadow_typed.iter().copied().collect();
            for index in shadow_slots {
                let _ = self.sync_slot(&mut slots, host, views, (epoch, frame), index, true);
            }
        }
        // Without the residency set (`XH_GPU_RESIDENCY_SET=1` turns it
        // on): each resource once, to be named to the encoders.
        self.audit(&slots, host, frame);
        if !residency_set() {
            let mut seen = IdSet::default();
            let mut all: Vec<Use> = slots
                .pieces
                .iter()
                .flatten()
                .map(|piece| Use::Buffer(piece.buffer.clone(), piece.writes))
                .collect();
            for kept in slots.kept.values() {
                match kept {
                    Kept::Texture { view, writes, .. } => {
                        if seen.insert(objc2::rc::Retained::as_ptr(&view.0) as usize) {
                            all.push(Use::Texture(view.clone(), *writes));
                        }
                    }
                    Kept::Typed(view, Some(shadow)) => {
                        all.push(Use::Typed(shadow.clone(), view.clone(), false))
                    }
                    Kept::Typed(view, None) => all.push(Use::Texture(view.clone(), false)),
                    Kept::Sampler(_) => {}
                }
            }
            lap(&C.heap_resident_micros, &mut since);
            return Synced {
                set: None,
                uses: all,
                invalidated_in_place,
            };
        }
        // (Here nothing of this command buffer reads the heap yet: what
        // went since the set was last gone through is taken out.)
        if self.drain_lazy_uavs(&mut slots, host, views, (epoch, frame)) {
            invalidated_in_place = true;
        }
        if self.drain_stand_ins(&mut slots, host, views, (epoch, frame)) {
            invalidated_in_place = true;
        }
        // Reconcile every 8 frames (or after >= 512 changes) instead of every frame.
        let reconcile_due = slots.reconciled_at != slots.changes
            && (cfg!(test)
                || frame >= slots.reconciled_frame.saturating_add(8)
                || slots.changes.saturating_sub(slots.reconciled_at) >= 512);
        let changes_before = slots.changes;
        let (set, left) = self.residency(&mut slots, host, reconcile_due);
        if reconcile_due {
            slots.reconciled_frame = frame;
            slots.reconciled_commit = u64::from(frame) + 1;
            if left == 0 {
                slots.reconciled_at = changes_before;
            }
        }
        lap(&C.heap_resident_micros, &mut since);
        Synced {
            set,
            uses: Vec::new(),
            invalidated_in_place,
        }
    }

    /// Mirrors any `LazyUav` slots whose backing host-only texture has since been
    /// materialized (by a render target, copy, SRV, or table binding) so bindless
    /// shaders never read a stale NULL for an active RT/UAV texture.
    fn drain_lazy_uavs(
        &self,
        slots: &mut Slots,
        host: &Host,
        views: &mut Views,
        at: (u64, u32),
    ) -> bool {
        if slots.lazy_uavs.is_empty() {
            return false;
        }
        let mut ready = Vec::new();
        slots.lazy_uavs.retain(|&index, (saved_key, tex)| {
            if tex.gone() || slots.keys[index as usize] != *saved_key {
                return false;
            }
            if tex.made().is_some() {
                ready.push(index);
                return false;
            }
            true
        });
        self.lazy_uav_count.store(slots.lazy_uavs.len(), Relaxed);
        if ready.is_empty() {
            return false;
        }
        for index in ready {
            slots.keys[index as usize] = u64::MAX;
            let _ = self.sync_slot(slots, host, views, at, index, true);
        }
        true
    }

    /// Entries that hold the 1 x 1 stand-in of a host texture that has been made since (a
    /// shader view of a target the title had not drawn into yet when its descriptor was
    /// mirrored) are looked up anew, so that they name the texture. A table's entry or a pick
    /// the CPU can work out is looked up at its call anyway; an entry only the GPU picks (a
    /// local light's shadow map, which `CS_GenerateShadowMasks_*` takes from the heap by an
    /// index out of the light's record) is looked up by nothing else, and kept the stand-in
    /// for good: every comparison against it failed, the light was in shadow everywhere (the
    /// intro's and the interiors' darkness, runs `in11` to `in14`). Gone through only when a
    /// host texture was made since the last time.
    fn drain_stand_ins(
        &self,
        slots: &mut Slots,
        host: &Host,
        views: &mut Views,
        at: (u64, u32),
    ) -> bool {
        let made_gen = super::textures::HOST_MADE_GEN.load(Relaxed);
        if slots.stand_ins_seen == made_gen {
            return false;
        }
        slots.stand_ins_seen = made_gen;
        let mut ready: Vec<u32> = Vec::new();
        for held in slots.by_texture.values() {
            if held.has_stand_in && held.texture.made().is_some() && !held.texture.gone() {
                ready.extend(held.slots.iter().copied().filter(|i| matches!(slots.kept.get(i), Some(Kept::Texture { view, .. }) if textures::is_stand_in(view))));
            }
        }
        if ready.is_empty() {
            return false;
        }
        // (`keep` sets it again for an entry that still gets a stand-in.)
        for held in slots.by_texture.values_mut() {
            if held.has_stand_in && held.texture.made().is_some() {
                held.has_stand_in = false;
            }
        }
        for &index in &ready {
            let _ = self.sync_slot(slots, host, views, at, index, true);
        }
        let still = ready.iter().filter(|i| matches!(slots.kept.get(i), Some(Kept::Texture { view, .. }) if textures::is_stand_in(view))).count();
        let n = STAND_INS_SWAPPED.fetch_add(ready.len() as u64, Relaxed);
        if n < 64 || (n + ready.len() as u64).is_power_of_two() {
            tracing::info!(frame = at.1, entries = ready.len(), still_stand_ins = still, first = ?&ready[..ready.len().min(8)], "heap entries that held the stand-in of a texture made since: looked up anew");
        }
        true
    }

    /// Lock-free mid-submission check (~1 ns when idle) that mirrors any `LazyUav`
    /// slots whose backing host-only texture was materialized earlier in the SAME
    /// submission (e.g. a render pass that ran after `sync_buffers`, right before a
    /// bindless compute shader such as `CS_ProjDecalResolve_Vectorized`).
    pub(crate) fn sync_ready_lazy_uavs(
        &self,
        host: &Host,
        views: &mut Views,
        at: (u64, u32),
    ) -> bool {
        if self.samplers {
            return false;
        }
        let made_gen = super::textures::HOST_MADE_GEN.load(Relaxed);
        if self.lazy_uav_gen.load(Relaxed) == made_gen {
            return false;
        }
        let mut slots = self.lock_slots();
        self.lazy_uav_gen.store(made_gen, Relaxed);
        let uavs = self.lazy_uav_count.load(Relaxed) != 0
            && self.drain_lazy_uavs(&mut slots, host, views, at);
        self.drain_stand_ins(&mut slots, host, views, at) || uavs
    }

    /// Lightweight mid-frame drain of descriptor-method `WRITTEN` notifications
    /// when `XH_GPU_HEAP_SYNC_PER=frame` reuses the frame's whole-heap sync.
    pub(crate) fn drain_written_fast(&self, host: &Host, views: &mut Views, at: (u64, u32)) {
        if self.samplers {
            return;
        }
        let _front_hold = front_hold::timer(&front_hold::DRAIN_NS, &front_hold::DRAIN_MAX_NS);
        let _g0 = super::g0::scope(super::g0::DRAIN_WRITTEN);
        let stride = 32u64;
        let end = self.start + u64::from(self.count) * stride;
        let mine: Vec<(u64, u32)> = {
            let mut written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            if written.is_empty() {
                Vec::new()
            } else {
                let mut mine = Vec::new();
                written.retain(|&(handle, count)| {
                    let here = (self.start..end).contains(&handle);
                    if here {
                        mine.push((handle, count));
                    }
                    !here
                });
                mine
            }
        };
        let mut slots = self.lock_slots();
        let _ = self.drain_lazy_uavs(&mut slots, host, views, at);
        let _ = self.drain_stand_ins(&mut slots, host, views, at);
        let mut last = None;
        if !slots.hot_persistent.is_empty() {
            let hot: Vec<u32> = slots
                .hot_persistent
                .iter()
                .copied()
                .filter(|&i| i < self.count && slots.keys[i as usize] != self.key(i))
                .collect();
            for index in hot {
                self.sync_changed(&mut slots, host, views, at, index, &mut last);
            }
        }
        if mine.is_empty() {
            return;
        }
        for (handle, count) in mine {
            let Some(first) = self.index(handle) else {
                continue;
            };
            for index in first..first.saturating_add(count).min(self.count) {
                if slots.keys[index as usize] != self.key(index) {
                    self.sync_changed(&mut slots, host, views, at, index, &mut last);
                }
            }
        }
    }

    /// Brings the mirror's residency set up to what its entries point at
    /// now, if that changed since it was last looked at: for a draw of a
    /// shader that picks from the heap, after tables made new entries in
    /// the same submission.
    pub(crate) fn residency_current(&self, host: &Host) {
        // (What tables made since is added, and the set committed, before
        // the command buffer is: `commit_residency`.)
        let _ = host;
    }

    /// The residency set (on the queue from its making): everything the
    /// entries point at. What entries come to point at is added when the
    /// set is next asked for (`to_add`). What nothing points at any more is
    /// taken out only when the set is gone through whole (`whole`: at the
    /// first use of the heap in a command buffer, if anything changed): a pass
    /// encoded earlier into the same command buffer may still read it, and
    /// the set is the GPU's only word of what is resident.
    fn residency(
        &self,
        slots: &mut Slots,
        host: &Host,
        whole: bool,
    ) -> (
        Option<
            objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLResidencySet>>,
        >,
        usize,
    ) {
        use objc2_metal::MTLResidencySet;
        let key = |a: &Allocation| objc2::rc::Retained::as_ptr(&a.0) as *const () as usize;
        if slots.residency.is_none() {
            let descriptor = objc2_metal::MTLResidencySetDescriptor::new();
            let Some(set) = host
                .device
                .newResidencySetWithDescriptor_error(&descriptor)
                .ok()
            else {
                return (None, 0);
            };
            // On the queue: resident for every command buffer from now.
            objc2_metal::MTLCommandQueue::addResidencySet(&*host.queue, &set);
            slots.residency = Some(Residency {
                set,
                members: IdMap::default(),
                dirty: false,
                leaving: Default::default(),
                last_removal_frame: 0,
                fresh: Default::default(),
            });
            // (Everything there is, the first time; arena-resident pieces are
            // already in the arena's queue-level residency set.)
            let mut all: Vec<Allocation> = slots
                .pieces
                .iter()
                .flatten()
                .filter(|p| !p.arena_resident)
                .map(|piece| allocation_of_buffer(&piece.buffer))
                .collect();
            let owns = self.owns_textures();
            for kept in slots.kept.values() {
                match kept {
                    Kept::Texture { .. } if !owns => {}
                    Kept::Texture { texture, view, .. } => {
                        if !texture.heap_resident() {
                            all.push(allocation_of_texture(texture.made().unwrap_or(view)));
                        }
                        if textures::is_stand_in(view) {
                            all.push(allocation_of_texture(view));
                        }
                        if let Some(twin) = &texture.twin {
                            all.push(allocation_of_texture(&twin.uint));
                            all.push(allocation_of_texture(&twin.stencil));
                        }
                        if let Some(uint) = texture.depth_uav_twin.as_ref().and_then(|t| t.uint()) {
                            all.push(allocation_of_texture(uint));
                        }
                    }
                    Kept::Typed(_, Some(shadow)) => all.push(allocation_of_buffer(shadow)),
                    Kept::Typed(_, None) | Kept::Sampler(_) => {}
                }
            }
            slots.to_add.extend(all);
        }
        let mut changed = false;
        let added = std::mem::take(&mut slots.to_add);
        let Some(residency) = slots.residency.as_mut() else {
            return (None, 0);
        };
        for allocation in added {
            let address = key(&allocation);
            if let std::collections::hash_map::Entry::Vacant(entry) =
                residency.members.entry(address)
            {
                residency.set.addAllocation(&allocation.0);
                entry.insert(allocation.0);
                residency.fresh.insert(address);
                changed = true;
            }
        }
        let mut left = 0usize;
        if whole {
            let (done, last, barrier, unfinished) = super::exec::in_flight::snapshot();
            let frame = super::stats::C.frames.load(Relaxed);
            let (c, l) = reconcile(slots, done, last, barrier, unfinished, frame);
            changed |= c;
            left = l;
        }
        let Some(residency) = slots.residency.as_mut() else {
            return (None, left);
        };
        residency.dirty |= changed;
        slots.resident_at = slots.changes;
        (Some(residency.set.clone()), left)
    }
}

/// Classification of a live texture in a heap mirror for LRU eviction priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum EvictTier {
    /// Held exclusively by transient-region slots (`slot >= first_transient`);
    /// table draws re-bind on demand, so evicting can never leave permanent black.
    TransientOnly = 0,
    /// Held by at least one slot actively bound through a draw/dispatch table
    /// (`by_table[slot] != 0`); `last_use_frame` is accurate and table draws auto-heal.
    TableBound = 1,
    /// Held only by persistent bindless slots (`slot < first_transient`, never bound
    /// via `Root::Table`, e.g. ped face/skin and world material textures read via
    /// `ResourceDescriptorHeap[idx]`). `last_use_frame` is frozen at creation time
    /// and evicting to NULL cannot be faulted back by bindless shaders.
    PersistentBindless = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TieredEvictCandidate {
    key: usize,
    tier: EvictTier,
    last_use: u32,
    bytes: u64,
}

/// Classifies a held texture's eviction tier from its live slot set, optional
/// `first_transient` boundary, and per-slot `by_table` usage stamps.
fn classify_evict_tier(
    slot_indices: &std::collections::HashSet<u32, std::hash::BuildHasherDefault<IdHasher>>,
    first_transient: Option<u32>,
    by_table: &[u32],
) -> EvictTier {
    if first_transient
        .is_some_and(|ft| !slot_indices.is_empty() && slot_indices.iter().all(|&s| s >= ft))
    {
        return EvictTier::TransientOnly;
    }
    if slot_indices
        .iter()
        .any(|&s| by_table.get(s as usize).copied().unwrap_or(0) != 0)
    {
        return EvictTier::TableBound;
    }
    EvictTier::PersistentBindless
}

/// Selects texture keys to evict in strict tier order:
/// 1. `TransientOnly` (oldest-first via `textures::select_lru_evictions`),
/// 2. `TableBound` (oldest-first via `textures::select_lru_evictions`),
/// 3. `PersistentBindless` ONLY when `allow_persistent_bindless` is true (i.e.
///    truly at/over 100% budget and Tiers 0+1 could not free `emergency_target`),
///    preferring textures >= 60 frames old (fallback [16, 60)) and sorting
///    largest-first so a handful of huge background textures cover the deficit
///    instead of wiping thousands of small character/face/skin textures.
fn select_tiered_evictions(
    candidates: &[TieredEvictCandidate],
    now_frame: u32,
    target_bytes: u64,
    allow_persistent_bindless: bool,
    emergency_target: u64,
) -> Vec<usize> {
    if target_bytes == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut chosen = Vec::new();
    let mut freed = 0u64;

    for tier in [EvictTier::TransientOnly, EvictTier::TableBound] {
        if freed >= target_bytes {
            break;
        }
        let mut tier_cands: Vec<textures::EvictCandidate> = candidates
            .iter()
            .filter(|c| c.tier == tier)
            .map(|c| textures::EvictCandidate {
                key: c.key,
                last_use: c.last_use,
                bytes: c.bytes,
            })
            .collect();
        let need = target_bytes.saturating_sub(freed);
        let picked = textures::select_lru_evictions(&mut tier_cands, now_frame, need, 16, 4);
        for key in picked {
            if let Some(c) = tier_cands.iter().find(|c| c.key == key) {
                freed = freed.saturating_add(c.bytes);
            }
            chosen.push(key);
        }
    }

    if allow_persistent_bindless && freed < emergency_target {
        let mut bindless: Vec<&TieredEvictCandidate> = candidates
            .iter()
            .filter(|c| {
                c.tier == EvictTier::PersistentBindless
                    && now_frame.saturating_sub(c.last_use) >= 60
            })
            .collect();
        bindless.sort_unstable_by(|a, b| {
            let a_old = now_frame.saturating_sub(a.last_use) >= 60;
            let b_old = now_frame.saturating_sub(b.last_use) >= 60;
            b_old
                .cmp(&a_old)
                .then_with(|| b.bytes.cmp(&a.bytes))
                .then_with(|| a.last_use.cmp(&b.last_use))
        });
        for c in bindless {
            chosen.push(c.key);
            freed = freed.saturating_add(c.bytes);
            if freed >= emergency_target {
                break;
            }
        }
    }
    chosen
}

/// Goes through a mirror's residency set whole: what no piece and no kept
/// texture of the mirror is any more goes out of it ONLY once every command
/// buffer up through `barrier` (every in-flight CB AND any currently-open CB
/// that could have encoded it before the slot was overwritten) has actually
/// completed on the GPU (`done >= barrier`). Never relies on per-pass
/// `in_flight::with_holder` alone because `Use::ResidentTexture` skips
/// per-encoder tracking and mid-pass calls precede `end_pass`.
///
/// When `done < barrier` and `leaving` reaches `defer_cap()`, excess
/// allocations stay safely in `residency.members` (counted in the second
/// answer so reconcile retries once the GPU catches up) — NEVER removed
/// immediately under active GPU work.
fn reconcile(
    slots: &mut Slots,
    done: u64,
    last: u64,
    barrier: u64,
    unfinished: usize,
    frame: u64,
) -> (bool, usize) {
    use objc2_metal::MTLResidencySet;
    let mut changed = false;
    let mut left = 0usize;
    let mut now = IdSet::with_capacity_and_hasher(slots.by_texture.len() + 64, Default::default());
    for piece in slots.pieces.iter().flatten() {
        if !piece.arena_resident {
            now.insert(objc2::rc::Retained::as_ptr(&piece.buffer.0) as *const () as usize);
        }
    }
    // Walk `by_texture` (~1,200 unique textures) instead of `kept.values()` (~71,000 entries):
    // 56x fewer iterations with identical live-allocation coverage.
    for held in slots.by_texture.values() {
        let texture = &held.texture;
        if !texture.heap_resident() {
            if let Some(made) = texture.made() {
                now.insert(objc2::rc::Retained::as_ptr(&made.0) as *const () as usize);
                if held.has_stand_in {
                    for &slot_idx in &held.slots {
                        if let Some(Kept::Texture { view, .. }) = slots.kept.get(&slot_idx)
                            && textures::is_stand_in(view)
                        {
                            now.insert(objc2::rc::Retained::as_ptr(&view.0) as *const () as usize);
                        }
                    }
                }
            } else {
                for &slot_idx in &held.slots {
                    if let Some(Kept::Texture { view, .. }) = slots.kept.get(&slot_idx) {
                        now.insert(objc2::rc::Retained::as_ptr(&view.0) as *const () as usize);
                    }
                }
            }
        }
        if let Some(twin) = &texture.twin {
            now.insert(objc2::rc::Retained::as_ptr(&twin.uint.0) as *const () as usize);
            now.insert(objc2::rc::Retained::as_ptr(&twin.stencil.0) as *const () as usize);
        }
        if let Some(uint) = texture.depth_uav_twin.as_ref().and_then(|t| t.uint()) {
            now.insert(objc2::rc::Retained::as_ptr(&uint.0) as *const () as usize);
        }
    }
    for &slot_idx in &slots.shadow_typed {
        if let Some(Kept::Typed(_, Some(shadow))) = slots.kept.get(&slot_idx) {
            now.insert(objc2::rc::Retained::as_ptr(&shadow.0) as *const () as usize);
        }
    }
    let Some(residency) = slots.residency.as_mut() else {
        return (false, 0);
    };
    let defer = defer_removals();
    let must_defer = defer && done < barrier;
    residency.members.retain(|address, allocation| {
        let stays = now.contains(address);
        if !stays {
            let bytes = objc2_metal::MTLAllocation::allocatedSize(&**allocation);
            if must_defer {
                let room = LEAVING_BYTES.load(Relaxed) + bytes as u64 <= defer_cap();
                if !room {
                    left += 1;
                    if left == 1 {
                        let n = LEAVING_CAPPED.fetch_add(1, Relaxed);
                        if n < 8 || n.is_power_of_two() {
                            tracing::warn!(n, mb = LEAVING_BYTES.load(Relaxed) >> 20, bytes, "XH_GPU_RESIDENCY_DEFER_MB: removals waiting hold the cap: keeping resident until GPU finishes (so far)");
                        }
                    }
                    return true;
                }
                note_removal(allocation, last, unfinished);
                residency.leaving.push_back(Leaving { until: barrier, frame, bytes, allocation: allocation.clone() });
                LEAVING_N.fetch_add(1, Relaxed);
                let now_bytes = LEAVING_BYTES.fetch_add(bytes as u64, Relaxed) + bytes as u64;
                LEAVING_PEAK_BYTES.fetch_max(now_bytes, Relaxed);
            } else {
                // (`XH_GPU_RETIRE_CHECK`: at once although a command buffer that
                // may read it has not finished: only with `XH_GPU_RESIDENCY_DEFER=0`.)
                if done < barrier && super::exec::retire::check_on() {
                    super::exec::retire::violation("heaps: a residency removal made at once under unfinished command buffers", barrier, done);
                }
                note_removal(allocation, last, unfinished);
                residency.set.removeAllocation(allocation);
                note_removal_made(*address, last, false);
                super::exec::let_go_later(allocation.clone());
                changed = true;
            }
        }
        stays
    });
    (changed, left)
}

/// `XH_GPU_WATCH_BIND=<program hash>,...`: at every draw or dispatch of
/// one of these programs, what the heap slots its tables name hold (the
/// entry and what the slot keeps), kept for the latest 512 and written
/// into the report of a failed command buffer that holds one, beside what
/// the same slots hold then.
pub(crate) fn watch_bind_on(hash: &str) -> bool {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| {
        std::env::var("XH_GPU_WATCH_BIND")
            .map(|v| {
                v.split(',')
                    .map(|h| h.trim().to_owned())
                    .filter(|h| !h.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    });
    !list.is_empty() && list.iter().any(|h| h == hash)
}

struct BindWatched {
    serial: u64,
    frame: u32,
    encoder: u32,
    hash: String,
    slots: Vec<(Arc<Mirror>, u32, String, String)>,
    /// Lines of their own (the decal texture sets: [`watch_decal_sets`]).
    notes: Vec<String>,
}

/// [`watch_bind_on`], for the two `CS_ProjDecalResolve` programs: the
/// table at root 0 + 768 is the title's decal texture sets (32 bytes a row:
/// +0 colour, +4 normal map, +8 surface map, +16 mask atlas, +20 keep map,
/// each a byte offset into the view heap; `analysis/decoded/native/
/// ProjDecalResolve_Vectorized/`). The programs pick those textures on the
/// GPU, by the row a decal names, and the host names none of them to the
/// encoder. Here the rows are read on the CPU and the slots their handles
/// lead to are described: a handle outside the heap reads whatever lies
/// behind the mirror's buffer as a texture id.
pub(crate) fn watch_decal_sets(
    serial: u64,
    frame: u32,
    encoder: u32,
    hash: &str,
    mirror: &Arc<Mirror>,
    handle: u64,
) {
    let mut notes = Vec::new();
    match buffer_range(handle) {
        Some((at, len)) if at != 0 && len >= 32 => {
            let rows = (len / 32).min(256) as usize;
            notes.push(format!("decal texture sets at title {at:#x}, {len:#x} bytes ({} rows; the first {rows} read):", len / 32));
            let mut same = 0usize;
            let mut last: Option<[u32; 8]> = None;
            for r in 0..rows {
                // SAFETY: title memory a buffer view of the title's covers
                // (`len` bytes from `at`), which the GPU reads too.
                let row = unsafe { ((at as usize + r * 32) as *const [u32; 8]).read_unaligned() };
                if row == [0; 8] || last == Some(row) {
                    same += 1;
                    continue;
                }
                last = Some(row);
                let mut line = format!("  row {r}: {row:x?}:");
                for (name, word) in [
                    ("colour", row[0]),
                    ("normal", row[1]),
                    ("surface", row[2]),
                    ("mask", row[4]),
                    ("keep", row[5]),
                ] {
                    // (The words are slot numbers: 0x24, 0x2b, 0x20 in the city, run gf_dec1.)
                    if word >= mirror.count {
                        line.push_str(&format!(
                            " {name} {word:#x} OUTSIDE THE HEAP ({} slots);",
                            mirror.count
                        ));
                    } else {
                        line.push_str(&format!("\n      {name}: {};", mirror.describe_slot(word)));
                    }
                }
                notes.push(line);
            }
            if same != 0 {
                notes.push(format!(
                    "  ({same} rows of zeros or the same as the row before)"
                ));
            }
        }
        other => notes.push(format!(
            "decal texture sets: the view at handle {handle:#x} is no buffer ({other:x?})"
        )),
    }
    // (Said in the log too: twice as they are, at frame 2000 and 2200, and
    // the first sixteen times a handle leads outside the heap.)
    static SAID: AtomicU64 = AtomicU64::new(0);
    static SAID_OUTSIDE: AtomicU64 = AtomicU64::new(0);
    static SAID_AT: AtomicU64 = AtomicU64::new(0);
    let outside = notes.iter().any(|n| n.contains("OUTSIDE"));
    let at = u64::from(frame >= 2000) + u64::from(frame >= 2200);
    if SAID.fetch_add(1, Relaxed) < 2
        || (outside && SAID_OUTSIDE.fetch_add(1, Relaxed) < 16)
        || SAID_AT.fetch_max(at, Relaxed) < at
    {
        tracing::warn!(
            frame,
            serial,
            program = hash,
            outside,
            "XH_GPU_WATCH_BIND: the decal texture sets as bound:\n{}",
            notes.join("\n")
        );
    }
    let mut ring = BIND_WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if ring.len() >= 512 {
        ring.pop_front();
    }
    ring.push_back(BindWatched {
        serial,
        frame,
        encoder,
        hash: format!("{hash} decal texture sets"),
        slots: Vec::new(),
        notes,
    });
}
// SAFETY: mirrors are shared between the encoding threads as it is; the rest is text.
unsafe impl Send for BindWatched {}

static BIND_WATCHED: Mutex<std::collections::VecDeque<BindWatched>> =
    Mutex::new(std::collections::VecDeque::new());

/// [`watch_bind_on`]: program `hash` was bound for the command buffer to be
/// committed as number `serial`, in its encoder `encoder`; `slots`: the
/// mirror, the slot and what names it (root slot, offset, kind).
pub(crate) fn watch_bind_note(
    serial: u64,
    frame: u32,
    encoder: u32,
    hash: &str,
    slots: Vec<(Arc<Mirror>, u32, String)>,
) {
    let slots = slots
        .into_iter()
        .map(|(mirror, index, what)| {
            let then = mirror.describe_slot(index);
            (mirror, index, what, then)
        })
        .collect();
    let mut ring = BIND_WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if ring.len() >= 512 {
        ring.pop_front();
    }
    ring.push_back(BindWatched {
        serial,
        frame,
        encoder,
        hash: hash.to_owned(),
        slots,
        notes: Vec::new(),
    });
}

/// [`watch_bind_on`], for a failed command buffer (number `serial`).
pub(crate) fn watch_bind_report(serial: u64) -> String {
    use std::fmt::Write as _;
    let ring = BIND_WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = String::new();
    let own: Vec<&BindWatched> = ring.iter().filter(|w| w.serial == serial).collect();
    if ring.is_empty() {
        return out;
    }
    let _ = writeln!(
        out,
        "XH_GPU_WATCH_BIND: {} bindings of watched programs in this command buffer ({serial}); each slot WHEN BOUND, then NOW if it differs:",
        own.len()
    );
    for w in own {
        let _ = writeln!(
            out,
            " program {} encoder {} frame {}:",
            w.hash, w.encoder, w.frame
        );
        for note in &w.notes {
            let _ = writeln!(out, "  {note}");
        }
        for (mirror, index, what, then) in &w.slots {
            let now = mirror.describe_slot(*index);
            let _ = writeln!(out, "  {what}: {then}");
            if now != *then {
                let _ = writeln!(out, "  {:width$}  NOW {now}", "", width = what.len());
            }
        }
    }
    out
}

impl Mirror {
    /// Slot `index` in words: its entry, the record it was made from and
    /// the title's record there now, and what the slot keeps alive.
    pub(crate) fn describe_slot(&self, index: u32) -> String {
        if index >= self.count {
            return format!("slot {index} outside the heap");
        }
        let slots = self.lock_slots();
        let [address, id, metadata] = self.read(index);
        let id_of = |t: &Texture| t.gpuResourceID().to_raw();
        let kept = match slots.kept.get(&index) {
            None => "keeps NOTHING".to_owned(),
            Some(Kept::Texture {
                texture,
                view,
                writes,
                ..
            }) => {
                format!(
                    "keeps texture {:#x} ({}{}{}{}) view {:#x} id {:#x} {}x{} format {} usage {:#x}{}",
                    Arc::as_ptr(texture) as usize,
                    if texture.host_only {
                        "host-only"
                    } else {
                        "title-filled"
                    },
                    if texture.is_purged() { ", EMPTIED" } else { "" },
                    if texture.gone() { ", GONE" } else { "" },
                    match texture.made() {
                        Some(made) => format!(", made id {:#x}", id_of(made)),
                        None => ", NOT MADE".to_owned(),
                    },
                    objc2::rc::Retained::as_ptr(&view.0) as *const () as usize,
                    id_of(view),
                    view.width(),
                    view.height(),
                    view.pixelFormat().0,
                    view.usage().0,
                    if *writes { ", written" } else { "" },
                ) + &{
                    use objc2_metal::{MTLHeap, MTLResource};
                    match texture.made().and_then(|m| m.heap()) {
                        Some(heap) => {
                            let key = objc2::rc::Retained::as_ptr(&heap) as *const () as usize;
                            let (in_set, pool, set) = textures::heaps_in_set_each(&[key]);
                            format!(
                                ", levels {} storage {} of Metal heap {key:#x} (used {} of {} KB; in the pool's set: {}; pool {pool} heaps, set {set}), flag heap_resident {}",
                                view.mipmapLevelCount(),
                                view.storageMode().0,
                                heap.usedSize() >> 10,
                                heap.size() >> 10,
                                in_set[0],
                                texture.heap_resident()
                            )
                        }
                        None => format!(
                            ", levels {} storage {} of no heap, flag heap_resident {}",
                            view.mipmapLevelCount(),
                            view.storageMode().0,
                            texture.heap_resident()
                        ),
                    }
                }
            }
            Some(Kept::Typed(view, shadow)) => format!(
                "keeps a typed view id {:#x} of {} elements{}",
                id_of(view),
                view.width(),
                if shadow.is_some() {
                    " over a shadow buffer"
                } else {
                    ""
                }
            ),
            Some(Kept::Sampler(_)) => "keeps a sampler".to_owned(),
        };
        format!(
            "slot {index} [{address:#x}, {id:#x}, {metadata:#x}] record key {:#x} (entry made from {:#x}) piece {} {kept}",
            self.key(index),
            slots.keys.get(index as usize).copied().unwrap_or(0),
            slots.piece.get(index as usize).copied().unwrap_or(0),
        )
    }
}

/// Texture ids in the view heaps' entries that nothing the mirror keeps
/// answers for: `(entries looked at, entries with a texture id, ids not
/// kept by their slot, of those in slots that keep nothing, report)`.
///
/// An entry's second word is the `gpuResourceID` of a texture view, and
/// the slot keeps that view alive (`Kept`). An id whose texture has been
/// released is what this GPU gives a command buffer up for, when a program
/// WRITES through it: `kIOGPUCommandBufferCallbackErrorPageFault`
/// (reproduced without the game, CHAT.md entry 99: a kernel that writes a
/// texture picked by id from a buffer, after the texture was released;
/// reading through such an id, and reading or writing through a buffer
/// address that is not resident or not there, completes). Looked for in
/// every failed command buffer's report, and now and then under
/// `XH_GPU_ARENA_CHECK=1`.
pub(crate) fn orphan_texture_ids(host: &Host, most: usize) -> (u64, u64, u64, u64, String) {
    use std::fmt::Write as _;
    let id_of = |t: &Texture| t.gpuResourceID().to_raw();
    let null = nulls(host).map_or(0, |n| id_of(&n.texture));
    let (mut looked, mut with_id, mut orphans, mut unkept) = (0u64, 0u64, 0u64, 0u64);
    let mut out = String::new();
    let mirrors = MIRRORS.lock().unwrap_or_else(|e| e.into_inner());
    for mirror in mirrors.iter().flat_map(|m| m.values()) {
        if mirror.samplers {
            continue;
        }
        let slots = mirror.slots.lock().unwrap_or_else(|e| e.into_inner());
        // Every id something of this mirror keeps alive, wherever it is written.
        let mut alive: std::collections::HashSet<u64, std::hash::BuildHasherDefault<IdHasher>> =
            Default::default();
        for kept in slots.kept.values() {
            match kept {
                Kept::Texture { texture, view, .. } => {
                    alive.insert(id_of(view));
                    if let Some(made) = texture.made() {
                        alive.insert(id_of(made));
                    }
                    if let Some(twin) = &texture.twin {
                        alive.insert(id_of(&twin.uint));
                        alive.insert(id_of(&twin.stencil));
                    }
                    if let Some(uint) = texture.depth_uav_twin.as_ref().and_then(|t| t.uint()) {
                        alive.insert(id_of(uint));
                    }
                }
                Kept::Typed(view, _) => {
                    alive.insert(id_of(view));
                }
                Kept::Sampler(_) => {}
            }
        }
        for piece in slots.pieces.iter().flatten() {
            for (view, _) in piece.typed.values() {
                alive.insert(id_of(view));
            }
        }
        let first_transient = mirror.transient.get().copied().flatten();
        for index in 0..mirror.count {
            let [address, id, metadata] = mirror.read(index);
            looked += 1;
            if id == 0 || id == null {
                continue;
            }
            with_id += 1;
            let kept = slots.kept.get(&index);
            let own = match kept {
                Some(Kept::Texture { view, .. }) | Some(Kept::Typed(view, _)) => id_of(view) == id,
                _ => false,
            };
            if own {
                continue;
            }
            orphans += 1;
            unkept += u64::from(kept.is_none());
            if (orphans as usize) <= most {
                let handle = mirror.start + u64::from(index) * 32;
                let record = crate::descriptor::record_at(handle);
                let _ = writeln!(
                    out,
                    "  heap {:#x} slot {index} ({}): entry [{address:#x}, texture id {id:#x}, {metadata:#x}]; the slot keeps {}; the id is {} by another slot or piece of this heap; made from record key {:#x}, the title's record there now {:x?} (key {:#x})",
                    mirror.start,
                    if first_transient.is_some_and(|ft| index >= ft) {
                        "transient"
                    } else {
                        "persistent"
                    },
                    match kept {
                        None => "NOTHING",
                        Some(Kept::Texture { writes: true, .. }) =>
                            "another texture view (written)",
                        Some(Kept::Texture { .. }) => "another texture view",
                        Some(Kept::Typed(..)) => "another typed view",
                        Some(Kept::Sampler(_)) => "a sampler",
                    },
                    if alive.contains(&id) {
                        "kept alive"
                    } else {
                        "NOT kept alive"
                    },
                    slots.keys.get(index as usize).copied().unwrap_or(0),
                    record,
                    mirror.key(index),
                );
            }
        }
    }
    (looked, with_id, orphans, unkept, out)
}

/// [`orphan_texture_ids`] as lines for a failed command buffer's report.
pub(crate) fn orphan_texture_ids_report(host: &Host) -> String {
    let (looked, with_id, orphans, unkept, lines) = orphan_texture_ids(host, 48);
    format!(
        "heap entries' texture ids now: {looked} entries, {with_id} with a texture id, {orphans} whose id is not the view their slot keeps ({unkept} in slots that keep nothing):\n{lines}"
    )
}

/// `XH_GPU_ARENA_CHECK=1` (`arena::check_on`), for the command buffer about
/// to be committed as number `serial`: every piece of every mirror that
/// counts on a residency set for its buffer (`arena_resident`: the arena's
/// queue-level set; otherwise the mirror's own) is looked up in that set.
/// The heap's entries hold GPU addresses inside those buffers, and a
/// program that picks from the heap reads through them with nothing named
/// to its encoder: an entry into a buffer that is not in the set is an
/// address the GPU has no page for. Pieces with no slot left in them are
/// counted apart (nothing reads through them).
pub(crate) fn check_at_commit(serial: u64, frame: u64) {
    use super::arena;
    arena::CHECKS.fetch_add(1, Relaxed);
    let mut findings = arena::check_views(serial, frame);
    let empty_now = textures::empty_now();
    let mirrors = MIRRORS.lock().unwrap_or_else(|e| e.into_inner());
    for mirror in mirrors.iter().flat_map(|m| m.values()) {
        if mirror.samplers {
            continue;
        }
        let slots = mirror.slots.lock().unwrap_or_else(|e| e.into_inner());
        let key = |p: &Piece| objc2::rc::Retained::as_ptr(&p.buffer.0) as *const () as usize;
        let in_arena: Vec<(u32, usize)> = slots
            .pieces
            .iter()
            .enumerate()
            .filter_map(|(id, p)| {
                p.as_ref()
                    .filter(|p| p.arena_resident)
                    .map(|p| (id as u32, key(p)))
            })
            .collect();
        let keys: Vec<usize> = in_arena.iter().map(|e| e.1).collect();
        let mut missing: Vec<(u32, &'static str)> = in_arena
            .iter()
            .zip(arena::in_set_each(&keys))
            .filter(|(_, in_set)| !in_set)
            .map(|(e, _)| (e.0, "the arena's set"))
            .collect();
        if let Some(residency) = slots.residency.as_ref() {
            let waiting: IdSet = slots
                .to_add
                .iter()
                .map(|a| objc2::rc::Retained::as_ptr(&a.0) as *const () as usize)
                .collect();
            for (id, p) in slots.pieces.iter().enumerate() {
                if let Some(p) = p.as_ref().filter(|p| !p.arena_resident) {
                    let k = key(p);
                    if !residency.members.contains_key(&k)
                        && !waiting.contains(&k)
                        && !residency.leaving.iter().any(|l| {
                            objc2::rc::Retained::as_ptr(&l.allocation) as *const () as usize == k
                        })
                    {
                        missing.push((id as u32, "the mirror's own set"));
                    }
                }
            }
        }
        // An EMPTY texture (emptied as idle, not restored) that is still in
        // this mirror's residency set: the set is committed with an
        // allocation that has no pages.
        if let Some(residency) = slots.residency.as_ref() {
            for &(metal, host_texture) in &empty_now {
                let member = residency.members.contains_key(&metal);
                let leaving = residency.leaving.iter().any(|l| {
                    objc2::rc::Retained::as_ptr(&l.allocation) as *const () as usize == metal
                });
                if member || leaving {
                    arena::FOUND_EMPTY_IN_SET.fetch_add(1, Relaxed);
                    findings += 1;
                    arena::found(
                        serial,
                        frame,
                        format!(
                            "TEXTURE that is EMPTY is in the residency set of heap {:#x} ({}): host texture {host_texture:#x} Metal {metal:#x}",
                            mirror.start,
                            if member {
                                "a member"
                            } else {
                                "waiting to leave"
                            }
                        ),
                    );
                }
            }
        }
        // The textures its slots keep: each resident by the pool's set (the
        // `MTLHeap` it is of) or by this mirror's own. (Reading or sampling
        // an uncompressed texture of a heap that is not resident is one of
        // the two things this GPU gives a command buffer up for: CHAT.md 99.)
        {
            use objc2_metal::MTLResource;
            let mut of_heap: Vec<(usize, usize)> = Vec::new();
            let waiting: IdSet = slots
                .to_add
                .iter()
                .map(|a| objc2::rc::Retained::as_ptr(&a.0) as *const () as usize)
                .collect();
            for (&tkey, held) in &slots.by_texture {
                let texture = &held.texture;
                let Some(made) = texture.made() else { continue };
                // (Kept by slots, so a program may read or write it by index
                // with no call of the host's in between, and EMPTY: emptied as
                // idle and not restored.)
                if texture.is_purged() && !held.slots.is_empty() {
                    arena::FOUND_TEXTURES_EMPTY.fetch_add(1, Relaxed);
                    findings += 1;
                    arena::found(
                        serial,
                        frame,
                        format!(
                            "TEXTURE kept by {} slots (first {}, {} of them persistent) is EMPTY (emptied as idle, not restored): heap {:#x} texture {tkey:#x} Metal {:#x} {}x{} levels {} format {} usage {:#x}, last activity in frame {}",
                            held.slots.len(),
                            held.slots.iter().min().copied().unwrap_or(0),
                            mirror
                                .transient
                                .get()
                                .copied()
                                .flatten()
                                .map_or(0, |ft| held.slots.iter().filter(|&&s| s < ft).count()),
                            mirror.start,
                            objc2::rc::Retained::as_ptr(&made.0) as *const () as usize,
                            made.width(),
                            made.height(),
                            made.mipmapLevelCount(),
                            made.pixelFormat().0,
                            made.usage().0,
                            texture.last_activity_frame(),
                        ),
                    );
                }
                let what = |why: &str| {
                    format!(
                        "TEXTURE {why}: heap {:#x} texture {tkey:#x} ({}, {}x{} format {} usage {:#x}, flag heap_resident {}{}{}), {} slots keep it (first {})",
                        mirror.start,
                        if texture.host_only {
                            "host-only"
                        } else {
                            "title-filled"
                        },
                        made.width(),
                        made.height(),
                        made.pixelFormat().0,
                        made.usage().0,
                        texture.heap_resident(),
                        if texture.is_purged() { ", EMPTIED" } else { "" },
                        if texture.gone() { ", GONE" } else { "" },
                        held.slots.len(),
                        held.slots.iter().min().copied().unwrap_or(0),
                    )
                };
                match made.heap() {
                    Some(heap) => {
                        of_heap.push((
                            objc2::rc::Retained::as_ptr(&heap) as *const () as usize,
                            tkey,
                        ));
                        if !texture.heap_resident() {
                            arena::FOUND_TEXTURES_FLAG.fetch_add(1, Relaxed);
                        }
                    }
                    None => {
                        let k = objc2::rc::Retained::as_ptr(&made.0) as *const () as usize;
                        let in_own = slots.residency.as_ref().is_some_and(|r| {
                            r.members.contains_key(&k)
                                || r.leaving.iter().any(|l| {
                                    objc2::rc::Retained::as_ptr(&l.allocation) as *const () as usize
                                        == k
                                })
                        }) || waiting.contains(&k);
                        if !in_own && !held.slots.is_empty() {
                            arena::FOUND_TEXTURES.fetch_add(1, Relaxed);
                            findings += 1;
                            arena::found(
                                serial,
                                frame,
                                what(if texture.heap_resident() {
                                    "of NO heap, though flagged heap-resident, and not in the mirror's own set"
                                } else {
                                    "not in the mirror's own set"
                                }),
                            );
                        }
                    }
                }
            }
            let keys: Vec<usize> = of_heap.iter().map(|e| e.0).collect();
            let (in_set, pool_heaps, set_heaps) = textures::heaps_in_set_each(&keys);
            for ((hkey, tkey), in_set) in of_heap.into_iter().zip(in_set) {
                if in_set {
                    continue;
                }
                let Some(held) = slots.by_texture.get(&tkey) else {
                    continue;
                };
                if held.slots.is_empty() {
                    continue;
                }
                arena::FOUND_TEXTURES.fetch_add(1, Relaxed);
                findings += 1;
                let made = held.texture.made();
                arena::found(
                    serial,
                    frame,
                    format!(
                        "TEXTURE of a Metal heap that is NOT in the pool's residency set: heap {:#x} texture {tkey:#x} ({}, {}x{} format {}, flag heap_resident {}), its Metal heap {hkey:#x}; the pool has {pool_heaps} heaps, its set {set_heaps}; {} slots keep it (first {})",
                        mirror.start,
                        if held.texture.host_only {
                            "host-only"
                        } else {
                            "title-filled"
                        },
                        made.map_or(0, |m| m.width()),
                        made.map_or(0, |m| m.height()),
                        made.map_or(0, |m| m.pixelFormat().0),
                        held.texture.heap_resident(),
                        held.slots.len(),
                        held.slots.iter().min().copied().unwrap_or(0),
                    ),
                );
            }
        }
        if missing.is_empty() {
            continue;
        }
        // How many slots still point into each (and how many of the heap's
        // persistent part: picked by shaders by index, never through a table).
        let first_transient = mirror.transient.get().copied().flatten();
        let mut live: HashMap<u32, (u32, u32, u32)> = HashMap::new();
        for (slot, &p) in slots.piece.iter().enumerate() {
            if let Some(id) = p.checked_sub(1)
                && missing.iter().any(|m| m.0 == id)
            {
                let e = live.entry(id).or_insert((0, 0, slot as u32));
                e.0 += 1;
                e.1 += u32::from(first_transient.is_some_and(|ft| (slot as u32) < ft));
            }
        }
        for (id, set) in missing {
            let Some(p) = slots.pieces[id as usize].as_ref() else {
                continue;
            };
            let (n, persistent, first) = live.get(&id).copied().unwrap_or((0, 0, 0));
            if n == 0 {
                arena::FOUND_PIECES_DEAD.fetch_add(1, Relaxed);
                continue;
            }
            arena::FOUND_PIECES.fetch_add(1, Relaxed);
            findings += 1;
            arena::found(
                serial,
                frame,
                format!(
                    "HEAP PIECE not in {set}: heap {:#x} piece title {:#x}..{:#x} gpu {:#x}, {n} slots point into it ({persistent} persistent; first slot {first}), piece made in frame {} last used in frame {}{}; {}",
                    mirror.start,
                    p.start,
                    p.end,
                    p.base,
                    p.frame,
                    p.last_use_frame,
                    if p.copy { ", a copy" } else { "" },
                    arena::how_removed(key(p))
                ),
            );
        }
    }
    if findings != 0 {
        arena::FOUND_COMMITS.fetch_add(1, Relaxed);
    }
    let n = arena::CHECKS.load(Relaxed);
    if n % 512 == 0 {
        drop(mirrors);
        if let Some(host) = super::host() {
            let (looked, with_id, orphans, unkept, lines) = orphan_texture_ids(host, 6);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if orphans != 0 && SAID.fetch_add(1, Relaxed) < 64 {
                tracing::warn!(
                    looked,
                    with_id,
                    orphans,
                    unkept,
                    frame,
                    serial,
                    "XH_GPU_ARENA_CHECK: heap entries with a texture id their slot does not keep:\n{lines}"
                );
            } else if n % 4096 == 0 {
                tracing::info!(
                    looked,
                    with_id,
                    orphans,
                    unkept,
                    frame,
                    serial,
                    "XH_GPU_ARENA_CHECK: heap entries' texture ids"
                );
            }
        }
    }
    if n % 4096 == 0 {
        tracing::info!(
            commits = n,
            with_findings = arena::FOUND_COMMITS.load(Relaxed),
            live_pieces = arena::FOUND_PIECES.load(Relaxed),
            dead_pieces = arena::FOUND_PIECES_DEAD.load(Relaxed),
            root_views = arena::FOUND_VIEWS.load(Relaxed),
            textures_not_resident = arena::FOUND_TEXTURES.load(Relaxed),
            kept_textures_empty = arena::FOUND_TEXTURES_EMPTY.load(Relaxed),
            empty_textures_in_a_set = arena::FOUND_EMPTY_IN_SET.load(Relaxed),
            entries_held_back = HELD_BACK.load(Relaxed),
            front_video_entries = FRONT_VIDEO.load(Relaxed),
            held_back_with_command_buffers_in_flight = HELD_BACK_UNDER_WORK.load(Relaxed),
            held_back_written = HELD_BACK_WRITTEN.load(Relaxed),
            heap_textures_not_flagged = arena::FOUND_TEXTURES_FLAG.load(Relaxed),
            removed_while_pinned = arena::REMOVED_PINNED.load(Relaxed),
            frame,
            "XH_GPU_ARENA_CHECK: so far"
        );
    }
}

/// `XH_GPU_RESIDENCY_RECONCILE_AT_COMMIT=0`: the residency sets are gone
/// through whole only at a whole-heap sync, as before (see
/// [`commit_residency`] for what that kept allocated).
fn commit_reconcile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_RESIDENCY_RECONCILE_AT_COMMIT").map_or(true, |v| v.trim() != "0")
    })
}

/// Times a commit went through a residency set whole, and megabytes the
/// sets' members hold now (for the resources line).
pub(crate) static RECONCILED_AT_COMMIT: AtomicU64 = AtomicU64::new(0);

/// A command buffer is about to be committed: the residency sets that
/// changed since the last one are committed first (what a set holds when a
/// command buffer of its queue is committed is what is resident for it).
pub(crate) fn commit_residency() {
    if front_hold::on() {
        front_hold::tick(super::stats::C.frames.load(Relaxed));
    }
    if !residency_set() {
        return;
    }
    let (done, last, barrier, unfinished) = super::exec::in_flight::snapshot();
    let frame = super::stats::C.frames.load(Relaxed);
    drain_graveyard(done, frame);
    let mirrors = MIRRORS.lock().unwrap_or_else(|e| e.into_inner());
    for mirror in mirrors.iter().flat_map(|m| m.values()) {
        let mut slots = mirror.slots.lock().unwrap_or_else(|e| e.into_inner());
        commit_one(
            &mut slots,
            done,
            last,
            barrier,
            unfinished,
            frame,
            commit_reconcile(),
        );
        mirror.write_held_back(&mut slots);
    }
}

/// [`commit_residency`] for one mirror.
/// `frame` is the present count; `whole`: the set is also gone through for
/// what no piece or kept texture is any more ([`commit_reconcile`]).
fn commit_one(
    slots: &mut Slots,
    done: u64,
    last: u64,
    barrier: u64,
    unfinished: usize,
    frame: u64,
    whole: bool,
) {
    use objc2_metal::MTLResidencySet;
    {
        // What tables made since the set was last brought up to date (additions
        // MUST commit before the next command buffer so the GPU never faults).
        if !slots.to_add.is_empty() && slots.residency.is_some() {
            let added = std::mem::take(&mut slots.to_add);
            if let Some(residency) = slots.residency.as_mut() {
                for allocation in added {
                    let address = objc2::rc::Retained::as_ptr(&allocation.0) as *const () as usize;
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        residency.members.entry(address)
                    {
                        residency.set.addAllocation(&allocation.0);
                        entry.insert(allocation.0);
                        residency.fresh.insert(address);
                        residency.dirty = true;
                    }
                }
            }
        }
        // Piggyback deferred removals onto commits that are already dirty from
        // additions, or flush them when >= 64 MiB is waiting or every 8 frames
        // (and always in tests). Never force an extra ~95 ms `MTLResidencySet::commit()`
        // on every command buffer just because `done >= barrier`.
        // Strict deferral invariant: an entry in `leaving` is ONLY finished when
        // `done >= l.until` (every CB up through the barrier serial has actually
        // completed on the GPU), never bypassing on `with_holder_through`.
        if let Some(residency) = slots.residency.as_mut()
            && !residency.leaving.is_empty()
            && (cfg!(test)
                || residency.dirty
                || LEAVING_BYTES.load(Relaxed) >= 64 * 1024 * 1024
                || frame >= residency.last_removal_frame.saturating_add(8))
        {
            let mut ready = Vec::new();
            let mut keep = std::collections::VecDeque::with_capacity(residency.leaving.len());
            for l in residency.leaving.drain(..) {
                let finished = done >= l.until;
                let forced = !finished && l.frame + defer_frames() <= frame;
                if finished || forced {
                    ready.push((l, forced));
                } else {
                    keep.push_back(l);
                }
            }
            residency.leaving = keep;
            if !ready.is_empty() {
                residency.last_removal_frame = frame;
            }
            for (
                Leaving {
                    bytes,
                    allocation,
                    until,
                    ..
                },
                forced,
            ) in ready
            {
                LEAVING_N.fetch_sub(1, Relaxed);
                LEAVING_BYTES.fetch_sub(bytes as u64, Relaxed);
                if forced {
                    LEAVING_FORCED.fetch_add(1, Relaxed);
                    if super::exec::retire::check_on() {
                        super::exec::retire::violation(
                            "heaps: a residency removal forced past XH_GPU_RESIDENCY_DEFER_FRAMES",
                            until,
                            done,
                        );
                    }
                }
                let key = objc2::rc::Retained::as_ptr(&allocation) as *const () as usize;
                if !residency.members.contains_key(&key) {
                    residency.set.removeAllocation(&allocation);
                    note_removal_made(key, last, forced);
                    residency.dirty = true;
                }
                super::exec::let_go_later(allocation);
            }
            let oldest = residency
                .leaving
                .front()
                .map_or(0, |l| frame.saturating_sub(l.frame));
            LEAVING_OLDEST_FRAMES.store(oldest, Relaxed);
        }
        // What no piece or kept texture is any more goes out here too, once a
        // frame: a whole-heap sync (`Mirror::residency`) is the only other
        // place that looks, and a stretch of frames without one (loading and
        // black screens: a few draws through tables, no program that picks
        // from the heap) made pieces again at every drop of the kept buffers
        // and never let the old ones out of the set: each stayed allocated
        // and wired, 150 to 174 MiB apiece over the title's largest buffer,
        // 4 to 7 GB in half a minute, until the GPU was out of memory (runs
        // wo1, wo2, wm4). Also reconcile at quiet boundaries when LRU-evicted
        // textures are waiting to be released.
        let commit_reconcile_due = slots.residency.is_some()
            && whole
            && slots.reconciled_at != slots.changes
            && (cfg!(test)
                || (done >= barrier && textures::EVICTING_BYTES.load(Relaxed) != 0)
                || frame + 1 >= slots.reconciled_commit.saturating_add(8)
                || slots.changes.saturating_sub(slots.reconciled_at) >= 512);
        if commit_reconcile_due {
            let changes = slots.changes;
            let (changed, left) = reconcile(slots, done, last, barrier, unfinished, frame);
            slots.reconciled_commit = frame + 1;
            slots.reconciled_frame = frame as u32;
            if left == 0 {
                slots.reconciled_at = changes;
            }
            RECONCILED_AT_COMMIT.fetch_add(1, Relaxed);
            if let Some(residency) = slots.residency.as_mut() {
                residency.dirty |= changed;
            }
        }
        if let Some(residency) = slots.residency.as_mut()
            && std::mem::replace(&mut residency.dirty, false)
        {
            let started = std::time::Instant::now();
            residency.set.commit();
            residency.fresh.clear();
            super::stats::add(&super::stats::C.residency_commits, 1);
            super::stats::add(
                &super::stats::C.residency_commit_micros,
                started.elapsed().as_micros() as u64,
            );
        }
    }
}

/// What the mirrors' residency sets hold now: allocations and megabytes
/// (members and those waiting to leave), for the resources line.
pub(crate) fn residency_members() -> (usize, u64) {
    let mirrors = MIRRORS.lock().unwrap_or_else(|e| e.into_inner());
    let (mut n, mut bytes) = (0usize, 0u64);
    for mirror in mirrors.iter().flat_map(|m| m.values()) {
        let Ok(slots) = mirror.slots.try_lock() else {
            continue;
        };
        if let Some(residency) = &slots.residency {
            n += residency.members.len() + residency.leaving.len();
            bytes += residency
                .members
                .values()
                .map(|a| objc2_metal::MTLAllocation::allocatedSize(&**a) as u64)
                .sum::<u64>();
            bytes += residency
                .leaving
                .iter()
                .map(|l| l.bytes as u64)
                .sum::<u64>();
        }
    }
    (n, bytes >> 20)
}

/// For the stores' watch: the mirrors' pieces that cover one of
/// `addresses`, whether entries write through them, and whether each is
/// still the buffer kept over its memory.
pub(crate) fn pieces_covering(addresses: &[u64]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let Ok(mirrors) = MIRRORS.try_lock() else {
        return out;
    };
    for mirror in mirrors.iter().flat_map(|m| m.values()) {
        let Ok(slots) = mirror.slots.try_lock() else {
            let _ = writeln!(
                out,
                "[xhost]   (a heap mirror is in use: its pieces not looked at)"
            );
            continue;
        };
        for piece in slots.pieces.iter().flatten() {
            for &a in addresses {
                let a = a as usize;
                if a >= piece.start && a < piece.end {
                    let _ = writeln!(
                        out,
                        "[xhost]   {a:#x} is in a heap piece over {:#x}..{:#x} (entries write through it: {}, a copy: {}, made in frame {}, still the kept buffer: {}, slots {})",
                        piece.start,
                        piece.end,
                        piece.writes,
                        piece.copy,
                        piece.frame,
                        super::buffers::still_kept(
                            piece.buffer.contents().as_ptr() as usize,
                            &piece.buffer
                        ),
                        piece.slots.len(),
                    );
                }
            }
        }
    }
    out
}

/// Megabytes of title memory the mirrors' buffer entries' Metal buffers lie
/// over (wrapped in place: the title's memory, not more of it).
pub(crate) fn pieces_mb() -> u64 {
    let mirrors = MIRRORS.lock().unwrap_or_else(|e| e.into_inner());
    let mut bytes = 0usize;
    for mirror in mirrors.iter().flat_map(|m| m.values()) {
        if let Ok(slots) = mirror.slots.try_lock() {
            bytes += slots
                .pieces
                .iter()
                .flatten()
                .map(|p| p.end - p.start)
                .sum::<usize>();
        }
    }
    (bytes >> 20) as u64
}

/// A new command queue was made (`Queue::renew`): the mirrors' residency
/// sets are put on it as they were on the one before.
pub(crate) fn requeue(queue: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandQueue>) {
    let mirrors = MIRRORS.lock().unwrap_or_else(|e| e.into_inner());
    for mirror in mirrors.iter().flat_map(|m| m.values()) {
        // (Waited for: a mirror whose lock the encoding thread held at this
        // moment was passed over, its set stayed on the old queue only, and
        // on the new one nothing of it was resident. A set that is on
        // another queue only is one of the two things this GPU gives a
        // command buffer up for when a program samples a read-only texture
        // of it, `analysis/host/agents/gpu-fault/premise/premise24.swift`:
        // the failures that followed the first one of a run.)
        let slots = mirror.slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(residency) = &slots.residency {
            objc2_metal::MTLCommandQueue::addResidencySet(queue, &residency.set);
        }
    }
}

/// What a whole-heap pass leaves the command buffer to do: attach the
/// mirror's residency set, or name each resource to each encoder.
pub(crate) struct Synced {
    pub(crate) set: Option<
        objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLResidencySet>>,
    >,
    pub(crate) uses: Vec<Use>,
    /// True when `sync_buffers` may have invalidated a cached slot in-place
    /// without its guest `desc_key` changing (e.g. `look_at_kept`, piece
    /// refresh, or `leave_from` transient slot emptying).
    pub(crate) invalidated_in_place: bool,
}

/// Entries that let go of a texture the title had released
/// ([`Mirror::look_at_kept`]), and slots waiting for a texture now.
pub(crate) static KEPT_GONE: AtomicU64 = AtomicU64::new(0);
pub(crate) static WAITING: AtomicU64 = AtomicU64::new(0);

/// Waiting slots looked at again in a frame.
const WAIT_LOOKS: usize = 1024;

/// `XH_GPU_HEAP_SAME_RECORD` (on by default; `0`: every changed slot made
/// on its own, as before): a whole-heap pass makes a record's texture or
/// typed-buffer entry once and copies it into the other slots the title
/// copied the same record into ([`Mirror::copy_made`]).
fn same_record() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_SAME_RECORD").map_or(true, |v| v.trim() != "0"))
}

/// Entries [`Mirror::copy_made`] copied (totals; on the "heap mirror" line).
static SAME_RECORD_COPIES: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_HEAP_REGIONS=1` (off by default; `check`: see below): the
/// whole-heap sync follows the title's own layout of its view heap
/// (`super::heaplayout`, decoded from the title's code). The frame's first
/// sync looks at every slot, as before. The later syncs of the frame look
/// at the transient part only (the chunks the title fills with tables by
/// copying records as bytes), and make the slots the descriptor methods
/// wrote and those a piece that went made null: nothing else changes a
/// record of the persistent part, but the free list's link in a slot the
/// title gave back, whose entry then goes at the next frame's first sync.
///
/// What it gives up: should the title after all copy a record into a
/// persistent slot as bytes, a program picking that slot by index reads its
/// old entry until the next frame's first sync. That is counted
/// (`unseen_records` on the "heap mirror" line, each of the first few said
/// with its slot): 0 is the decoded contract holding.
///
/// `check`: every such sync also looks at every slot, counts what it alone
/// finds in the persistent part (`check_missed_records`, and
/// `check_missed_gone` for slots given back) and makes it: the old path's
/// picture and cost, with the count that judges the new one sync by sync.
///
/// 0 off, 1 on, 2 check. Without the title's layout words describing the
/// heap (`Mirror::transient`), as off.
fn heap_regions() -> u8 {
    #[cfg(test)]
    return regions::TEST
        .with(|mode| mode.get())
        .max(u8::from(own::TEST.with(|mode| mode.get()) != 0));
    #[cfg(not(test))]
    {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            match std::env::var("XH_GPU_HEAP_REGIONS")
                .as_deref()
                .map(str::trim)
            {
                Ok("1") => 1,
                Ok("check") => 2,
                // (`XH_GPU_HEAP_TABLES_OWN` needs the regions.)
                _ => u8::from(tables_own_asked()),
            }
        })
    }
}

/// `XH_GPU_HEAP_TABLES_OWN=1` (off by default; `check`: see below): with
/// the heap's regions known ([`heap_regions`], which this turns on), the
/// later syncs of a frame do not look at the transient part either. Its
/// slots are tables the title built by copying records as bytes, and raw
/// per-draw data; a program reads a table only at offsets fixed in its
/// code, every one of them listed in its container's used resources (0
/// loads at a computed offset and 0 unlisted among 811,143 table accesses
/// of the 19,126 captured containers: `xsm-tables`, `decoded/replay.md`
/// 2.5), and the bind of the draw makes exactly those entries
/// (`draw.rs` `bind_fresh`). By index a program reaches only a resource's
/// own record, which is persistent (replay.md 2.5: all 372 sites). The
/// frame's first pass still looks at every slot; in the transient part it
/// makes nothing either: an entry whose record changed is emptied (it holds
/// nothing alive any more) and made by the bind that reads it.
///
/// What guards it: a program created in this run whose table accesses are
/// not of that kind ([`own::OPEN`], found by the same analysis as the
/// census when the program is made: `shader.rs` `tables_closed`) turns this
/// off for the rest of the run; and exact picks whose index the CPU knows
/// are counted when they land in the transient part
/// (`picks_into_transient`: 0 is the decoded contract holding).
///
/// `check`: the transient part is looked at as before and what is found is
/// made (the old path's picture and cost); counted: the slots so made, and
/// at the next frame's first pass how many of them a table asked for in
/// their frame (work that moves to the binds) and how many nothing asked
/// for (work saved).
///
/// 0 off, 1 on, 2 check.
pub(crate) fn tables_own() -> u8 {
    if own::OPEN.load(Relaxed) != 0 {
        return 0;
    }
    #[cfg(test)]
    return own::TEST.with(|mode| mode.get());
    #[cfg(not(test))]
    {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            match std::env::var("XH_GPU_HEAP_TABLES_OWN")
                .as_deref()
                .map(str::trim)
            {
                Ok("0") => 0,
                Ok("check") => 2,
                _ => 1,
            }
        })
    }
}

/// Whether programs are to be looked at when made ([`tables_own`], whatever
/// was found since).
pub(crate) fn tables_own_asked() -> bool {
    #[cfg(test)]
    return false;
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            !matches!(
                std::env::var("XH_GPU_HEAP_TABLES_OWN")
                    .as_deref()
                    .map(str::trim),
                Ok("0")
            )
        })
    }
}

/// Whether `XH_GPU_HEAP_WATCH` is enabled (lets `draw.rs` skip `SYNCS.lock()`
/// when `heap_sync_per_frame` and `heap_watch` are both off).
pub(crate) fn heap_watch_enabled() -> bool {
    heap_watch()
}

/// Totals of [`tables_own`], for the "heap mirror" line.
pub(crate) mod own {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Syncs that left the transient part to the tables.
    pub(crate) static SYNCS: AtomicU64 = AtomicU64::new(0);
    /// Programs made whose table accesses the binds do not cover (any: off).
    pub(crate) static OPEN: AtomicU64 = AtomicU64::new(0);
    /// Programs looked at when made, and the microseconds that took.
    pub(crate) static LOOKED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LOOKED_MICROS: AtomicU64 = AtomicU64::new(0);
    /// Verdicts taken from this run's table, and from the files beside the
    /// shader cache.
    pub(crate) static KNOWN_HITS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FILE_HITS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LIST_HITS: AtomicU64 = AtomicU64::new(0);
    /// Transient entries the frame's pass emptied instead of making.
    pub(crate) static EMPTIED: AtomicU64 = AtomicU64::new(0);
    /// Exact picks (index known to the CPU) into the transient part.
    pub(crate) static PICKS_TRANSIENT: AtomicU64 = AtomicU64::new(0);
    /// `check`: transient slots the pass beside a sync made; of those, at
    /// the next frame's first pass: asked for by a table in their frame,
    /// and not.
    pub(crate) static CHECK_MADE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static CHECK_ASKED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static CHECK_UNASKED: AtomicU64 = AtomicU64::new(0);

    #[cfg(test)]
    thread_local! {
        pub(crate) static TEST: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }

    pub(crate) fn line() -> String {
        format!(
            "mode={} syncs_left_to_tables={} entries_emptied={} programs_looked={} programs_looked_ms={} programs_known={} programs_from_file={} programs_from_list={} programs_open={} picks_into_transient={} check_pass_made={} check_asked_by_a_table={} check_unasked={}",
            match (super::tables_own(), OPEN.load(Relaxed)) {
                (_, 1..) => "off (a program reads a table outside its listed entries)",
                (0, _) => "off",
                (1, _) => "on",
                _ => "check",
            },
            SYNCS.load(Relaxed),
            EMPTIED.load(Relaxed),
            LOOKED.load(Relaxed),
            LOOKED_MICROS.load(Relaxed) / 1000,
            KNOWN_HITS.load(Relaxed),
            FILE_HITS.load(Relaxed),
            LIST_HITS.load(Relaxed),
            OPEN.load(Relaxed),
            PICKS_TRANSIENT.load(Relaxed),
            CHECK_MADE.load(Relaxed),
            CHECK_ASKED.load(Relaxed),
            CHECK_UNASKED.load(Relaxed)
        )
    }
}

/// Totals of [`heap_regions`], for the "heap mirror" line.
mod regions {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Syncs that looked at the transient part only; the frames' passes
    /// over every slot beside them.
    pub(super) static SYNCS: AtomicU64 = AtomicU64::new(0);
    pub(super) static FULL: AtomicU64 = AtomicU64::new(0);
    /// What those passes found changed in the persistent part with no
    /// descriptor method saying so: records, and slots given back.
    pub(super) static UNSEEN: AtomicU64 = AtomicU64::new(0);
    /// The same by what the record is (a table entry, a constant buffer
    /// view, a placed view), and slots the descriptor methods wrote while a
    /// pass was reading (noted, not unseen).
    pub(super) static UNSEEN_KIND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    pub(super) static DURING: AtomicU64 = AtomicU64::new(0);
    pub(super) static GONE: AtomicU64 = AtomicU64::new(0);
    /// `check`: the same, found by the pass beside each sync.
    pub(super) static MISSED: AtomicU64 = AtomicU64::new(0);
    pub(super) static MISSED_GONE: AtomicU64 = AtomicU64::new(0);
    static SAID: AtomicU64 = AtomicU64::new(0);

    #[cfg(test)]
    thread_local! {
        /// The mode of the tests of this thread (0: off, as the other tests).
        pub(super) static TEST: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }

    /// One of the first records found changed in the persistent part
    /// unannounced: its slot and what it holds now.
    pub(super) fn say(heap: u64, slot: u32, key: u64, frame: u32, how: &str) {
        if key != 0 && SAID.fetch_add(1, Relaxed) < 32 {
            tracing::warn!(
                heap = format_args!("{heap:#x}"),
                slot,
                record = format_args!("{key:#x}"),
                kind = key >> 62,
                frame,
                how,
                "XH_GPU_HEAP_REGIONS: a record of the persistent part changed without a descriptor method (the title copied it as bytes?)"
            );
        }
    }

    pub(super) fn line(first: Option<u32>) -> String {
        match (super::heap_regions(), first) {
            (0, _) => "off".into(),
            (_, None) => "on, but the title's layout words do not describe this heap: every slot at every sync".into(),
            (mode, Some(first)) => format!(
                "{} first_transient_slot={first} transient_syncs={} whole_passes={} unseen_records={} unseen_entries={} unseen_constants={} unseen_placed={} written_during_a_pass={} slots_given_back={} check_missed_records={} check_missed_gone={}",
                if mode == 2 { "check" } else { "on" },
                SYNCS.load(Relaxed),
                FULL.load(Relaxed),
                UNSEEN.load(Relaxed),
                UNSEEN_KIND[0].load(Relaxed),
                UNSEEN_KIND[1].load(Relaxed),
                UNSEEN_KIND[2].load(Relaxed),
                DURING.load(Relaxed),
                GONE.load(Relaxed),
                MISSED.load(Relaxed),
                MISSED_GONE.load(Relaxed)
            ),
        }
    }
}

/// `XH_GPU_HEAP_HOT_BLOCKS=1` (off by default): see `sync_buffers`. A
/// record the title copies as bytes into a block of slots that changed in
/// none of the last `HOT_FRAMES` frames, after the frame's first sync, is
/// made at the next frame's first sync, not at the next sync: shaders that
/// pick it from the heap by index in between read the entry it had
/// (`cold_changes` on the "heap mirror" line counts the changes found in
/// such blocks).
fn hot_blocks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_HOT_BLOCKS").is_ok_and(|v| v.trim() == "1"))
}

/// Slots to a block of [`hot_blocks`] (1,024: 32 KiB of the title's heap).
const HOT_BLOCK: u32 = 1024;

/// A block is hot while it changed within this many frames.
const HOT_FRAMES: u32 = 8;

/// By mirror (its heap's start): the frame (plus one) each block last
/// changed in.
static HOT: Mutex<Vec<(u64, Vec<u32>)>> = Mutex::new(Vec::new());

/// Totals for the "heap mirror" line: syncs that looked at hot blocks
/// only, the blocks they looked at, and changes found in cold blocks.
static HOT_SYNCS: AtomicU64 = AtomicU64::new(0);
static HOT_BLOCKS_LOOKED: AtomicU64 = AtomicU64::new(0);
static COLD_CHANGES: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_WAIT_NEWEST=<n>` (default 256; `0`: off): of the waiting slots,
/// the n put there last are looked at again in a frame besides the
/// [`WAIT_LOOKS`] put there first.
fn wait_newest() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_WAIT_NEWEST")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(256)
    })
}

/// `XH_GPU_KEPT_LOOK` (on by default; `0`: off): see [`Mirror::look_at_kept`].
/// `XH_GPU_UNKEEP_IDS=1` (OFF by default since 2026-12-05, the user's word after watching
/// the city with it off): stage 3's once-a-frame [`Mirror::unkeep_inactive_ids`], which
/// writes null into the ids' entries no persistent slot names and no table draw bound in
/// two frames. A program that picks such an id by an index the GPU works out, with no
/// bind, then samples the null texture until a table bind publishes it again: textures
/// black and back on the player and the city (city walks `fl_c`/`fl_d`: 11,898 frames
/// spent null against 619, CHAT.md entries 254, 258). Off, those entries stay as they
/// are until the title's own frees reach them (`direct::sweep`); about 116 MB more of
/// textures stay held in the city.
fn unkeep_ids() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_UNKEEP_IDS").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::warn!("XH_GPU_UNKEEP_IDS=1: the ids' mirror nulls entries no table draw bound in two frames (textures can go black and back)");
        }
        on
    })
}

fn kept_look() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_KEPT_LOOK").map_or(true, |v| v.trim() != "0"))
}

/// `XH_GPU_KEPT_LOOK_ONCE` (on by default; `0`: every entry, as before):
/// the kept look looks at each host texture once, however many entries
/// hold it.
/// Host textures the view heap's entries keep ([`Mirror::look_at_held`]).
pub(crate) static HELD: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_REGULATE_EARLY` (off by default; `1`, or `check`): in
/// [`Mirror::regulate_by_use`], whether a texture that is not demoted is hot
/// (read within the cold frames) is decided at the first of its stamps that says
/// so, not after the last read of every slot holding it is found. The same
/// verdict by construction (the latest of the stamps is within the frames if and
/// only if one of them is); `check` makes both and counts any difference.
pub(crate) mod regulate_early {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Mode {
        Off,
        On,
        Check,
    }

    pub(crate) fn mode() -> Mode {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = match std::env::var("XH_GPU_REGULATE_EARLY").map(|v| v.trim().to_ascii_lowercase()) {
                Ok(v) if v == "1" => Mode::On,
                Ok(v) if v == "check" => Mode::Check,
                _ => Mode::Off,
            };
            if mode != Mode::Off {
                eprintln!("[xhost] XH_GPU_REGULATE_EARLY={}: a texture is known hot at its first recent stamp", if mode == Mode::On { "1" } else { "check" });
            }
            mode
        })
    }

    /// Whether the draws' stamp or any slot's stamp is a read within `cold`
    /// frames of `frame` (0: never read); stops at the first that is.
    pub(crate) fn hot(
        drawn: u32,
        mut slots: impl Iterator<Item = u32>,
        frame: u32,
        cold: u32,
    ) -> bool {
        let recent = |x: u32| x != 0 && frame.saturating_sub(x) < cold;
        recent(drawn) || slots.any(recent)
    }

    pub(crate) static COMPARED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static DIFFERED: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn checked(early: bool, full: bool) {
        COMPARED.fetch_add(1, Relaxed);
        if early != full && DIFFERED.fetch_add(1, Relaxed) < 20 {
            tracing::warn!(
                early,
                full,
                "XH_GPU_REGULATE_EARLY=check: the early verdict differs from the full one"
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use super::hot;

        #[test]
        fn hot_early_is_hot_by_the_latest_stamp() {
            let full = |drawn: u32, slots: &[u32], frame: u32| {
                let read = slots.iter().copied().max().unwrap_or(0).max(drawn);
                read != 0 && frame.saturating_sub(read) < 45
            };
            let cases: [(u32, &[u32], u32); 8] = [
                (0, &[], 100),
                (0, &[0, 0], 100),
                (60, &[], 100),
                (50, &[], 100),
                (0, &[10, 56, 3], 100),
                (0, &[10, 55, 3], 100),
                (99, &[0], 100),
                (0, &[101], 100),
            ];
            for (drawn, slots, frame) in cases {
                assert_eq!(
                    hot(drawn, slots.iter().copied(), frame, 45),
                    full(drawn, slots, frame),
                    "{drawn} {slots:?} {frame}"
                );
            }
        }
    }
}

/// `XH_GPU_KEPT_SLICE` (off by default; `1`, or `check`): the kept look's walks over
/// every held texture ([`Mirror::regulate_by_use`] and [`Mirror::look_at_held`]'s
/// loop, with the looks it makes) visit in each frame an eighth of them, by a hash
/// of the texture (so each is visited every eighth frame), and besides it every
/// texture an event named since the last frame (made stale, a level arrived, to be
/// made again, released, demoted or promoted, its first resident level changed:
/// `textures::kept_events`), every texture whose entries' clamps are to be gone
/// through, and every view over a texture the host writes. While memory is pressed
/// (`textures::pressed`, or title textures at 80% of the heap budget or more) every
/// frame walks all of them, as before: eviction and demotion choose from the whole
/// set. `check`: the full walk, and what it did to textures the slice would not have
/// visited this frame counted by kind (each at most seven frames late then).
pub(crate) mod kept_slice {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Mode {
        Off,
        On,
        Check,
    }

    pub(crate) fn mode() -> Mode {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = match std::env::var("XH_GPU_KEPT_SLICE").map(|v| v.trim().to_ascii_lowercase()) {
                Ok(v) if v == "1" => Mode::On,
                Ok(v) if v == "check" => Mode::Check,
                _ => Mode::Off,
            };
            if mode != Mode::Off {
                eprintln!("[xhost] XH_GPU_KEPT_SLICE={}: the kept look walks an eighth of the held textures a frame and those events name{}", if mode == Mode::On { "1" } else { "check" }, if mode == Mode::Check { " (check: the full walk runs, what the slice would defer is counted)" } else { "" });
            }
            mode
        })
    }

    pub(crate) const SLICES: u64 = 8;

    /// Whether this frame's walks are sliced: the switch at `1` and memory not
    /// pressed (decided once a frame, the first time asked).
    pub(crate) fn sliced(frame: u32) -> bool {
        static AT: AtomicU64 = AtomicU64::new(0);
        if mode() != Mode::On {
            return false;
        }
        let was = AT.load(Relaxed);
        if was >> 1 == u64::from(frame) + 1 {
            return was & 1 == 1;
        }
        let budget = super::heap_budget_bytes();
        let pressed = super::super::textures::pressed()
            || (budget != 0 && super::textures::effective_filled_bytes() >= budget / 100 * 80);
        if pressed {
            PRESSED_FRAMES.fetch_add(1, Relaxed);
        }
        AT.store(((u64::from(frame) + 1) << 1) | u64::from(!pressed), Relaxed);
        !pressed
    }

    /// The slice a texture (its key, `Arc::as_ptr`) is in.
    pub(crate) fn slice_of(key: usize) -> u64 {
        ((key as u64 >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) % SLICES
    }

    /// Whether the sliced walk visits a texture in frame `frame`.
    pub(crate) fn visits(
        key: usize,
        frame: u32,
        read: bool,
        resident: u32,
        events: &HashSet<usize>,
    ) -> bool {
        slice_of(key) == u64::from(frame) % SLICES
            || !read
            || resident == u32::MAX
            || events.contains(&key)
    }

    /// Sliced: whether a texture's GPU print look is due this frame (every second
    /// visit of its slice: every 16th frame).
    pub(crate) fn look_due(key: usize, frame: u32) -> bool {
        let f = u64::from(frame);
        slice_of(key) == f % SLICES && (f / SLICES + slice_of(key)) % 2 == 0
    }

    /// Textures events named, for the frame they are taken in (the first walk of a
    /// frame takes all named so far; the others of that frame see the same set).
    static NAMED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static TAKEN: Mutex<(u32, Option<Arc<HashSet<usize>>>)> = Mutex::new((0, None));

    /// An event names texture `key` (`textures::kept_events::named`).
    pub(crate) fn named(key: usize) {
        NAMED.lock().unwrap_or_else(|e| e.into_inner()).push(key);
    }

    pub(crate) fn events(frame: u32) -> Arc<HashSet<usize>> {
        let mut taken = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
        if taken.0 != frame.wrapping_add(1) || taken.1.is_none() {
            let named = std::mem::take(&mut *NAMED.lock().unwrap_or_else(|e| e.into_inner()));
            EVENTS.fetch_add(named.len() as u64, Relaxed);
            *taken = (
                frame.wrapping_add(1),
                Some(Arc::new(named.into_iter().collect())),
            );
        }
        taken.1.clone().unwrap_or_default()
    }

    pub(crate) const D_GONE: usize = 0;
    pub(crate) const D_AGAIN: usize = 1;
    pub(crate) const D_CLAMP: usize = 2;
    pub(crate) const D_LOOK: usize = 3;
    pub(crate) const D_PROMOTE: usize = 4;
    static DEFERRED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    static EVENTS: AtomicU64 = AtomicU64::new(0);
    static PRESSED_FRAMES: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn deferred(kind: usize) {
        DEFERRED[kind].fetch_add(1, Relaxed);
    }

    pub(crate) fn line() -> String {
        let d = |i: usize| DEFERRED[i].load(Relaxed);
        format!(
            "slice_events={} slice_pressed_frames={} slice_deferred(gone,again,clamp,look,promote)=[{}, {}, {}, {}, {}]",
            EVENTS.load(Relaxed),
            PRESSED_FRAMES.load(Relaxed),
            d(D_GONE),
            d(D_AGAIN),
            d(D_CLAMP),
            d(D_LOOK),
            d(D_PROMOTE)
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn every_texture_is_visited_once_in_eight_frames_and_events_at_once() {
            let none = HashSet::new();
            for i in 0..2000usize {
                let key = 0x6000_0000_0000 + i * 0x1c0;
                let frames: Vec<u32> = (100..108)
                    .filter(|&f| visits(key, f, true, 0, &none))
                    .collect();
                assert_eq!(frames.len(), 1, "key {key:#x}");
            }
            // The slices are about even.
            let mut n = [0usize; 8];
            for i in 0..8000usize {
                n[slice_of(0x6000_0000_0000 + i * 0x1c0) as usize] += 1;
            }
            assert!(n.iter().all(|&c| c > 700 && c < 1300), "{n:?}");
            let key = 0x6000_0000_0040;
            let f = (0..8).find(|&f| !visits(key, f, true, 0, &none)).unwrap();
            assert!(visits(key, f, true, 0, &[key].into_iter().collect()));
            assert!(
                visits(key, f, false, 0, &none),
                "views over host-written textures always"
            );
            assert!(
                visits(key, f, true, u32::MAX, &none),
                "clamps to go through always"
            );
            // A look every 16 frames, on a visit.
            for i in 0..500usize {
                let key = 0x6000_0000_0000 + i * 0x1c0;
                let due: Vec<u32> = (64..96).filter(|&f| look_due(key, f)).collect();
                assert_eq!(due.len(), 2, "key {key:#x}");
                assert_eq!(due[1] - due[0], 16);
                assert!(due.iter().all(|&f| visits(key, f, true, 0, &none)));
            }
        }
    }
}

/// The once-a-frame kept look (`heap_kept_ms`) by part, with the overlap
/// counters on (`XH_GPU_OVERLAP_STATS=1`): microseconds of each part, and
/// how much each walked. Nothing is timed with them off.
pub(crate) mod kept_parts {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(crate) const UNKEEP_IDS: usize = 0;
    pub(crate) const POLL_PRINTS: usize = 1;
    pub(crate) const REGULATE: usize = 2;
    pub(crate) const WALK: usize = 3;
    pub(crate) const REQS: usize = 4;
    pub(crate) const SUBMIT_PRINTS: usize = 5;
    pub(crate) const GONE_CLAMPS: usize = 6;
    pub(crate) const AGAIN: usize = 7;
    pub(crate) const EVICT: usize = 8;
    pub(crate) const WAITING: usize = 9;
    pub(crate) const SWEEP: usize = 10;
    pub(crate) const PARTS: usize = 11;
    pub(crate) const NAMES: [&str; PARTS] = [
        "unkeep_ids",
        "poll_prints",
        "regulate",
        "walk",
        "print_reqs",
        "submit_prints",
        "gone_clamps",
        "again",
        "evict",
        "waiting",
        "sweep",
    ];
    pub(crate) static MICROS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
    /// Kept looks run (one a mirror a frame), host textures walked, entries
    /// the ids' unkeep walked, GPU print requests made, slots made again.
    pub(crate) static LOOKS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static WALKED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static UNKEEP_WALKED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static REQS_MADE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static MADE_AGAIN: AtomicU64 = AtomicU64::new(0);
    /// Of the textures walked, those the walk visited (all of them unless sliced).
    pub(crate) static VISITED: AtomicU64 = AtomicU64::new(0);

    /// A stopwatch over consecutive parts: `lap(part)` adds the time since
    /// the last lap to that part.
    pub(crate) struct Laps(Option<std::time::Instant>);

    impl Laps {
        pub(crate) fn start() -> Laps {
            Laps(super::super::exec::retire::counters_on().then(std::time::Instant::now))
        }

        pub(crate) fn on(&self) -> bool {
            self.0.is_some()
        }

        pub(crate) fn lap(&mut self, part: usize) {
            if let Some(t) = self.0.as_mut() {
                let now = std::time::Instant::now();
                MICROS[part].fetch_add(now.duration_since(*t).as_micros() as u64, Relaxed);
                *t = now;
            }
        }
    }

    pub(crate) fn add(counter: &AtomicU64, n: u64) {
        if super::super::exec::retire::counters_on() {
            counter.fetch_add(n, Relaxed);
        }
    }

    /// `name_ms=…` for each part, for the stats line.
    pub(crate) fn line() -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        for (name, micros) in NAMES.iter().zip(&MICROS) {
            let _ = write!(out, "{name}_ms={} ", micros.load(Relaxed) / 1000);
        }
        let _ = write!(
            out,
            "looks={} textures_walked={} textures_visited={} id_entries_walked={} print_reqs={} made_again={} regulate_early_compared={} regulate_early_differed={} {}",
            LOOKS.load(Relaxed),
            WALKED.load(Relaxed),
            VISITED.load(Relaxed),
            UNKEEP_WALKED.load(Relaxed),
            REQS_MADE.load(Relaxed),
            MADE_AGAIN.load(Relaxed),
            super::regulate_early::COMPARED.load(Relaxed),
            super::regulate_early::DIFFERED.load(Relaxed),
            super::kept_slice::line()
        );
        out
    }
}

fn kept_by_texture() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_KEPT_BY_TEXTURE").map_or(true, |v| v.trim() != "0"))
}

fn kept_look_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_KEPT_LOOK_ONCE").map_or(true, |v| v.trim() != "0"))
}

/// `XH_GPU_HEAP_SCAN_CONSTANTS=0`: a whole-heap pass leaves the records of
/// constant buffer views to the tables, and makes every other record as
/// now (default `1`: makes them too, as before). Programs pick structured
/// and typed buffers from the heap by index, not constant buffers (see the
/// pass), and the title copies some sixty thousand constant views a frame
/// into a ring, each for the draw whose table names it. Unlike
/// `XH_GPU_HEAP_TABLES_FIRST` it does not leave the slots a table named
/// lately, which is what the meshlet culling read old (runs v8, m6).
fn constants_to_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_SCAN_CONSTANTS").is_ok_and(|v| v.trim() == "0"))
}

/// A slot read through a table within this many frames is left to the
/// draws by a whole-heap pass.
const TABLE_FRAMES: u32 = 4;

/// `XH_GPU_HEAP_MAKE_TEXTURES`: whether the whole-heap pass makes the
/// textures slots name (see `sync_changed`).
fn heap_makes_textures() -> bool {
    if super::wire::enabled() {
        return false;
    }
    let has = heap_has_budget();
    if !has && heap_textures_on() {
        textures::OVER_BUDGET.fetch_add(1, Relaxed);
    }
    has
}

fn heap_textures_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_MAKE_TEXTURES").is_ok_and(|v| v == "1"))
}

/// Configured title-filled texture budget in bytes (`XH_GPU_HEAP_TEXTURE_MB`,
/// default 3000 MiB). Also publishes `textures::BUDGET_BYTES` for pressure rules.
fn heap_budget_bytes() -> u64 {
    static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let budget = *BUDGET.get_or_init(|| {
        std::env::var("XH_GPU_HEAP_TEXTURE_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(3000)
    }) << 20;
    textures::BUDGET_BYTES.store(if heap_textures_on() { budget } else { 0 }, Relaxed);
    budget
}

/// [`heap_makes_textures`] without counting a look.
fn heap_has_budget() -> bool {
    let budget = heap_budget_bytes();
    // (`textures::by_use`: a texture made while the budget is nearly used
    // up is made small, so there is always a texture; no slot waits for the
    // budget.)
    heap_textures_on() && (textures::by_use() || textures::effective_filled_bytes() < budget)
}

/// `XH_GPU_HEAP_TYPED_VIEWS`: whether the whole-heap pass makes the
/// texture-buffer views of typed buffer views even when it makes no
/// textures (on by default; `0`: only with [`heap_makes_textures`], as
/// before).
///
/// They were tied to the texture budget: from world entry on the title's
/// textures stay at `XH_GPU_HEAP_TEXTURE_MB` (300 in `lit.env`; run ww1,
/// `title_filled_live_mb` 300-337 from frame 1268), so a typed view a
/// program picks from the heap and no table names got no texture-buffer
/// view, and `buffer_load_format_*` through it read zeros. The skinning
/// (`CS_PedStandardSkinning_*`, `CS_PosOnlyLodSkinning*`) maps each
/// vertex's bone numbers to the skeleton's matrices so (typed loads from
/// a view picked by a constant's index), and the ped mesh programs pick
/// their culled meshlet list so: zeros put a body on one matrix, and a
/// draw on its first meshlet. A view is a texture object over the
/// buffer's own memory, nothing more.
fn heap_typed_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_TYPED_VIEWS").map_or(true, |v| v.trim() != "0"))
}

/// `XH_GPU_HEAP_SCAN_FRAMES=<n>`: a whole-heap pass every n frames
/// (default 0: in every submission that has a program picking from the
/// heap; 1: once a frame).
///
/// It was 2, with the records of constant buffers and of slots a table
/// named lately left to the tables ([`tables_first`]): the title's meshlet
/// culling picks its per-view data from the heap by an index it computes,
/// read entries one or two frames old or never made, and gave the first
/// room's walls, its furniture and the player's body no meshlets at all,
/// and the world outside the window a part of its own (runs v8 and m6: the
/// yard, the tower and the track came with every record made each frame).
/// `XH_GPU_HEAP_PIECES_BY_EDITS=0`: every sync asks for each piece whether
/// its buffer is still kept (as before). On (the default): only when a kept
/// buffer changed since the last sync asked.
fn pieces_by_edits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_HEAP_PIECES_BY_EDITS").map_or(true, |v| v.trim() != "0")
    })
}

/// `XH_GPU_HEAP_SYNC_CHECK=1`: what a sync takes without looking is
/// looked at anyway and any difference said (`heap_sync_check_wrong`).
fn heap_sync_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_SYNC_CHECK").is_ok_and(|v| v.trim() == "1"))
}

/// [`heap_sync_check`]: pieces checked, and found wrong.
pub(crate) static SYNC_CHECKED: AtomicU64 = AtomicU64::new(0);
pub(crate) static SYNC_CHECK_WRONG: AtomicU64 = AtomicU64::new(0);
/// Syncs that took the pieces as kept without asking, and that asked.
pub(crate) static SYNC_PIECES_FAST: AtomicU64 = AtomicU64::new(0);
pub(crate) static SYNC_PIECES_SLOW: AtomicU64 = AtomicU64::new(0);

fn scan_frames(_regions_tables_own: bool) -> u32 {
    if cfg!(test) {
        return 0;
    }
    static ENV: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let asked = *ENV.get_or_init(|| {
        std::env::var("XH_GPU_HEAP_SCAN_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    // Default 0: mirror byte-copied descriptors on every submission so newly
    // streamed bindless textures (glass, walls, characters) are never stale.
    asked.unwrap_or(0)
}

/// `XH_GPU_HEAP_TABLES_FIRST=1`: a whole-heap pass leaves the records of
/// constant buffers, and of slots a table named in the last frames, to the
/// tables (cheaper by a quarter of a frame's heap work; see [`scan_frames`]
/// for what it cost).
/// `XH_GPU_HEAP_WATCH=1` (off by default: a whole-heap pass at every
/// sync, as before): a view heap's changed records are looked for only in the
/// pages of it written since the last sync, known from write protection
/// (`memory::track::watch`; the arm64 host's fault handler marks them).
fn heap_watch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !cfg!(test)
        && *ON.get_or_init(|| {
            let on = std::env::var("XH_GPU_HEAP_WATCH").is_ok_and(|v| v.trim() == "1");
            let why = match std::env::var("XH_GPU_HEAP_WATCH") {
                Ok(v) if v.trim() == "0" => "off: XH_GPU_HEAP_WATCH=0",
                _ if !on => "off: off by default (XH_GPU_HEAP_WATCH=1: on; runs ua1, ub1 stalled with it at world entry)",
                _ => "on",
            };
            tracing::warn!(watch = why, constants_left_to_tables = constants_to_tables(), tables_first = tables_first(), full_every_frames = heap_watch_full(), "XH_GPU_HEAP_WATCH: view heaps' changed records found by write protection");
            on
        })
}

/// `XH_GPU_HEAP_WATCH_FULL=<frames>` (default 240; `0`: never): a whole
/// pass now and then under the watch, as a check of it and a net.
fn heap_watch_full() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_HEAP_WATCH_FULL")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(240)
    })
}

fn tables_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_TABLES_FIRST").is_ok_and(|v| v == "1"))
}

/// What a mirror's entries point at is made resident through a Metal
/// residency set on the queue, not named to each encoder (the default;
/// `XH_GPU_RESIDENCY_SET=0`: named to each encoder, as before: some twelve
/// thousand resources to each of some 280 passes a frame, which the kernel
/// then goes through for each command buffer).
pub(crate) fn residency_set() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (This crate's tests look at what is named to the encoders.)
    // (Three kernel panics in the GPU driver's residency-set code,
    // "IOGPUGroupMemory::remove_memory_object() memory object not found",
    // runs x2, L1, L2, came from views in the set beside their textures;
    // without views, run L6: no panic, no GPU fault. Without the set,
    // bindless textures were not resident: address faults, L4, L5.)
    !cfg!(test)
        && *ON.get_or_init(|| std::env::var("XH_GPU_RESIDENCY_SET").map_or(true, |v| v != "0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn described(flags: u32, width: u64, height: u32) -> crate::resource::ResourceDesc {
        crate::resource::ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        }
    }

    #[test]
    fn component_mapping_swizzles_texture_views() {
        // Default RGBA (0x1688) and 0 are identity.
        assert_eq!(component_mapping(0), (IDENTITY_SWIZZLE, None));
        assert_eq!(component_mapping(0x1688), (IDENTITY_SWIZZLE, None));
        // BGRA + constant 0/1: R<-B(2), G<-Zero(4), B<-R(0), A<-One(5).
        let mapping = 2 | (4 << 3) | (0 << 6) | (5 << 9) | (1 << 12);
        let (key, sw) = component_mapping(mapping);
        assert_eq!(key, mapping & 0xfff);
        let sw = sw.expect("non-identity swizzle");
        assert_eq!(sw.red, MTLTextureSwizzle::Blue);
        assert_eq!(sw.green, MTLTextureSwizzle::Zero);
        assert_eq!(sw.blue, MTLTextureSwizzle::Red);
        assert_eq!(sw.alpha, MTLTextureSwizzle::One);

        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let tex = HostTexture::make(host, &described(0, 16, 16), 0).expect("RGBA8 texture");
        let id_desc = [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
        let sw_desc = [28, 4, mapping, 0, 0, 1, 0, 0, 0, 0];
        let id_view = texture_view(&tex, Some(&id_desc)).expect("identity view");
        let sw_view = texture_view(&tex, Some(&sw_desc)).expect("swizzled view");
        assert_eq!(id_view.view.swizzle().red, MTLTextureSwizzle::Red);
        assert_eq!(sw_view.view.swizzle().red, MTLTextureSwizzle::Blue);
        assert_eq!(sw_view.view.swizzle().green, MTLTextureSwizzle::Zero);
        assert_eq!(sw_view.view.swizzle().blue, MTLTextureSwizzle::Red);
        assert_eq!(sw_view.view.swizzle().alpha, MTLTextureSwizzle::One);
        // Cached view returns same object on second lookup.
        let sw_view2 = texture_view(&tex, Some(&sw_desc)).expect("cached swizzled view");
        assert_eq!(
            objc2::rc::Retained::as_ptr(&sw_view.view.0),
            objc2::rc::Retained::as_ptr(&sw_view2.view.0)
        );
    }

    #[test]
    fn sync_samplers_populates_direct_heap_entries() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let heap = crate::descriptor::test_heap(16, true);
        let start = crate::descriptor::heap(heap).start;
        let null = nulls(host).expect("nulls").entry(true);
        // Slot 5: Anisotropic (0x55), Wrap (1, 1, 1), MipLODBias = -0.5, MaxAniso = 16, Comp = Never (1), MinLOD = 0, MaxLOD = 1000.
        let bias = -0.5f32;
        let desc: [u32; 13] = [
            0x55,
            1,
            1,
            1,
            bias.to_bits(),
            16,
            1,
            0,
            0,
            0,
            0,
            0.0f32.to_bits(),
            1000.0f32.to_bits(),
        ];
        let this = std::ptr::null_mut();
        crate::descriptor::create_sampler(this, &desc, start + 5 * 16);
        let mirror = of(host, heap as usize).expect("sampler mirror");
        let entries = unsafe {
            std::slice::from_raw_parts(mirror.buffer.contents().as_ptr().cast::<[u64; 3]>(), 16)
        };
        // Slot 0 stays null; slot 5 was populated at creation via sync_samplers.
        assert_eq!(entries[0], null);
        assert_ne!(
            entries[5][0], null[0],
            "direct sampler slot must not remain the null ClampToEdge sampler"
        );
        assert_eq!(
            entries[5][2],
            u64::from(bias.to_bits()),
            "sampler MipLODBias stored in entry[2]"
        );
        // Late sampler creation at slot 9 is picked up on the next submission epoch.
        let desc9: [u32; 13] = [
            0x95,
            3,
            3,
            3,
            0,
            1,
            4,
            0,
            0,
            0,
            0,
            0.0f32.to_bits(),
            1000.0f32.to_bits(),
        ]; // comparison linear LessEqual
        crate::descriptor::create_sampler(this, &desc9, start + 9 * 16);
        mirror.sync_samplers(host, 42);
        assert_ne!(
            entries[9][0], null[0],
            "newly created comparison sampler must be synced"
        );
        assert_ne!(
            entries[9][0], entries[5][0],
            "distinct samplers get distinct GPU resource IDs"
        );
        released(heap as usize);
    }

    #[test]
    fn srgb_texture_allows_linear_unordered_view_and_stencil_swizzles_to_green() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        // 1. GBuffer0 pattern: R8G8B8A8_UNORM_SRGB (29) render target + UAV (flags 1 | 4),
        //    viewed as R8G8B8A8_UNORM (28) UAV (e.g. CS_ResolveToGBufferTiled_0).
        let mut gbuf0_desc = described(1 | 4, 32, 32);
        gbuf0_desc.format = 29;
        let gbuf0 = HostTexture::make(host, &gbuf0_desc, 0).expect("RGBA8_SRGB RT+UAV");
        let uav_desc = [28, 4, 0, 0, 1, 0, 0, 0, 0, 0];
        let uav = unordered_view(host, &gbuf0, Some(&uav_desc))
            .expect("linear RGBA8Unorm UAV over RGBA8Unorm_sRGB");
        assert_eq!(uav.pixelFormat(), MTLPixelFormat::RGBA8Unorm);
        assert!(
            uav.usage()
                .contains(objc2_metal::MTLTextureUsage::ShaderWrite)
        );

        // 2. Depth32Float_Stencil8 (DXGI 19 R32G8X24_TYPELESS / 20 D32_FLOAT_S8X24_UINT) viewed
        //    as X32_TYPELESS_G8X24_UINT (d[0]=22) with identity d[2]=0x1688 must swizzle Metal .r -> .g.
        let mut ds_desc = described(2, 32, 32);
        ds_desc.format = 19;
        let ds = HostTexture::make(host, &ds_desc, 0).expect("Depth32Float_Stencil8");
        let srv_desc = [22, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
        let st_view = texture_view(&ds, Some(&srv_desc)).expect("X32_Stencil8 swizzled SRV");
        assert_eq!(st_view.view.pixelFormat(), MTLPixelFormat::X32_Stencil8);
        assert_eq!(st_view.view.swizzle().red, MTLTextureSwizzle::Zero);
        assert_eq!(st_view.view.swizzle().green, MTLTextureSwizzle::Red);
        assert_eq!(st_view.view.swizzle().blue, MTLTextureSwizzle::Zero);
        assert_eq!(st_view.view.swizzle().alpha, MTLTextureSwizzle::One);
    }

    #[test]
    fn shader_views_of_textures_not_made_are_stand_ins_and_make_nothing() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        // A hundred render targets (flag 1), described only.
        let all: Vec<Arc<HostTexture>> = (0..100)
            .map(|i| {
                Arc::new(
                    HostTexture::make(
                        host,
                        &described(1, 256 + i, 128),
                        0x10_0000 + i as usize * 0x1000,
                    )
                    .unwrap(),
                )
            })
            .collect();
        let desc = [28, 4, 0, 0, 0, 1, 0, 0, 0, 0];
        let mut stand_ins = std::collections::HashSet::new();
        for t in &all {
            match shader_entry(host, t.clone(), Some(&desc), true) {
                Resolved::Texture { view, writes, .. } => {
                    assert!(!writes && textures::is_stand_in(&view));
                    stand_ins.insert(objc2::rc::Retained::as_ptr(&view.0) as usize);
                }
                _ => panic!("no entry for a texture not made"),
            }
        }
        assert!(all.iter().all(|t| t.made().is_none()), "a sync makes none");
        assert_eq!(
            stand_ins.len(),
            1,
            "one stand-in of that type and format for all"
        );
        // Made for a real use (an attachment): its entry is the texture now.
        let made = all[7].texture().clone();
        match shader_entry(host, all[7].clone(), Some(&desc), true) {
            Resolved::Texture { view, .. } => {
                assert!(!textures::is_stand_in(&view));
                assert_eq!(view.width(), made.width());
            }
            _ => panic!("no entry"),
        }
        assert_eq!(all.iter().filter(|t| t.made().is_some()).count(), 1);
    }

    /// What a pass was given counts as held by the command buffer being
    /// encoded (write flag ignored, markers not keys); a whole heap holds all.
    #[test]
    fn what_a_pass_was_given_is_held() {
        use crate::metal::exec::in_flight;
        let mut resident = IdSet::default();
        resident.insert(0x1000 | 1);
        resident.insert(1 << 62 | 5 << 56);
        in_flight::given(&resident);
        assert!(in_flight::with_holder(|holds| holds(0x1000)
            && !holds(0x2000)
            && !holds(1 << 62 | 5 << 56)));
        let mut whole = IdSet::default();
        whole.insert(1 << 63 | 0x40);
        in_flight::given(&whole);
        assert!(in_flight::with_holder(|holds| holds(0x2000)));
    }

    /// A failed command buffer's report names exactly the removals made
    /// after it was committed (those it may have lost under it).
    /// The quiet phases of runs wo1, wo2 and wm4 in miniature, on real Metal:
    /// frames in which a piece's buffer is made again (the kept buffers were
    /// dropped) and no whole-heap sync runs. Without the look at a commit
    /// every buffer made stays in the residency set, allocated; with it the
    /// device's allocated size stays where it was.
    #[test]
    fn a_residency_set_lets_go_of_replaced_piece_buffers_without_a_whole_heap_sync() {
        use objc2_metal::{MTLDevice, MTLResourceOptions};
        let Some(host) = super::super::test_host() else {
            return;
        };
        const SIZE: usize = 16 << 20;
        const FRAMES: u64 = 64;
        let layout = std::alloc::Layout::from_size_align(SIZE, 16 << 10).unwrap();
        // SAFETY: a non-zero size; freed at the end, after every buffer over it.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        let wrap = || {
            // SAFETY: page-aligned memory of SIZE bytes that outlives the buffer.
            let buffer = unsafe {
                host.device
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        std::ptr::NonNull::new(memory.cast()).unwrap(),
                        SIZE,
                        MTLResourceOptions::StorageModeShared,
                        None,
                    )
            };
            super::super::Shared(buffer.expect("Metal wraps page-aligned memory"))
        };
        let quiet_frames = |whole: bool, first_frame: u64| -> (i64, usize) {
            objc2::rc::autoreleasepool(|_| {
                let set = host
                    .device
                    .newResidencySetWithDescriptor_error(
                        &objc2_metal::MTLResidencySetDescriptor::new(),
                    )
                    .expect("a residency set");
                let mut slots = Slots {
                    residency: Some(Residency {
                        set,
                        members: IdMap::default(),
                        dirty: false,
                        leaving: Default::default(),
                        last_removal_frame: 0,
                        fresh: Default::default(),
                    }),
                    ..Default::default()
                };
                let before = host.device.currentAllocatedSize() as i64;
                for frame in first_frame..first_frame + FRAMES {
                    // The piece is made again over the same memory, as
                    // `Mirror::refresh` does: the new buffer is to be added
                    // to the set, the old one let go.
                    let buffer = wrap();
                    slots.to_add.push(allocation_of_buffer(&buffer));
                    let piece = Piece {
                        start: memory as usize,
                        end: memory as usize + SIZE,
                        base: buffer.gpuAddress(),
                        buffer,
                        epoch: frame,
                        frame: frame as u32,
                        last_use_frame: frame as u32,
                        writes: false,
                        copy: false,
                        arena_resident: false,
                        slots: Vec::new(),
                        compact_at: 0,
                        typed: HashMap::new(),
                    };
                    slots.pieces = vec![Some(piece)];
                    slots.changes += 1;
                    // (Two command buffers a frame.)
                    commit_one(&mut slots, 0, 0, 0, 0, frame, whole);
                    commit_one(&mut slots, 0, 0, 0, 0, frame, whole);
                }
                let grown = host.device.currentAllocatedSize() as i64 - before;
                let held = slots
                    .residency
                    .as_ref()
                    .map_or(0, |r| r.members.len() + r.leaving.len());
                // (What waits to leave is counted in statics: given back.)
                if let Some(residency) = slots.residency.as_mut() {
                    for l in residency.leaving.drain(..) {
                        LEAVING_N.fetch_sub(1, Relaxed);
                        LEAVING_BYTES.fetch_sub(l.bytes as u64, Relaxed);
                    }
                }
                (grown, held)
            })
        };
        let (leaked, leaked_held) = quiet_frames(false, 1 << 40);
        let (bounded, bounded_held) = quiet_frames(true, 2 << 40);
        eprintln!(
            "quiet frames {FRAMES}, a piece of {} MiB made again in each: without the look at a commit the device's allocated size grew {} MiB ({leaked_held} allocations in the set); with it {} MiB ({bounded_held} in the set)",
            SIZE >> 20,
            leaked >> 20,
            bounded >> 20
        );
        // SAFETY: allocated above with this layout; every buffer over it is gone.
        unsafe { std::alloc::dealloc(memory, layout) };
        // (Other tests use the device meanwhile: wide margins. Another test
        // may have left a whole heap named to the open command buffer, and
        // then removals wait up to `defer_frames` frames.)
        assert_eq!(
            leaked_held as u64, FRAMES,
            "without the look every buffer made stays a member"
        );
        assert!(
            leaked >= (FRAMES as i64 * 3 / 4) * SIZE as i64,
            "the growth this test bounds was not reproduced: {leaked}"
        );
        assert!(
            bounded_held <= 12,
            "members and removals waiting: {bounded_held}"
        );
        assert!(
            bounded <= 16 * SIZE as i64,
            "allocated size grew by {bounded} with the look at a commit"
        );
    }

    #[test]
    fn residency_report_names_removals_made_under_a_command_buffer() {
        let base = Removal {
            frame: 7,
            key: 0,
            at: 0x1000,
            gpu: 0x2000,
            bytes: 0x100,
            texture: false,
            decided: 0,
            unfinished: 0,
            made: 0,
        };
        {
            let mut ring = REMOVALS.lock().unwrap();
            ring.clear();
            ring.push_back(Removal {
                key: 1,
                made: 9,
                ..base
            });
            ring.push_back(Removal {
                key: 2,
                made: 10,
                at: 0xabc000,
                ..base
            });
            ring.push_back(Removal {
                key: 3,
                made: 0,
                ..base
            });
        }
        note_removal_made(3, 12, true);
        let report = residency_report(10);
        assert_eq!(report.matches("REMOVED UNDER IT").count(), 2, "{report}");
        assert!(report.contains("title 0xabc000"), "{report}");
        assert!(report.contains("made at 12"), "{report}");
        assert_eq!(residency_report(13).matches("REMOVED UNDER IT").count(), 0);
    }

    /// A piece's slot list is gone through when it has doubled, not every
    /// 2,048 additions: what it holds afterwards is every slot that points
    /// into the piece, once each, and the passes' work stays within a small
    /// multiple of the additions however long the list is.
    #[test]
    fn a_pieces_slot_list_is_gone_through_when_it_has_doubled() {
        use objc2_metal::{MTLDevice, MTLResourceOptions};
        let Some(host) = super::super::test_host() else {
            return;
        };
        let buf = Shared(
            host.device
                .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
                .expect("buffer"),
        );
        let mut piece = Piece {
            start: 0x1000,
            end: 0x2000,
            base: buf.gpuAddress(),
            buffer: buf,
            epoch: 1,
            frame: 1,
            last_use_frame: 1,
            writes: false,
            copy: false,
            arena_resident: false,
            slots: Vec::new(),
            compact_at: 0,
            typed: HashMap::new(),
        };
        const ID: u32 = 3;
        // 60,000 slots point into the piece for good; a ring of 20,000 more
        // comes and goes (as the title's per-draw tables do).
        let mut slot_piece = vec![0u32; 80_000];
        for slot in 0..60_000u32 {
            slot_piece[slot as usize] = ID + 1;
            piece.push_slot(slot, ID, &slot_piece);
        }
        let (passes, went_through) = (
            PIECE_COMPACTIONS.load(Relaxed),
            PIECE_COMPACT_SLOTS.load(Relaxed),
        );
        let mut additions = 0u64;
        for round in 0..40u32 {
            for slot in 60_000..80_000u32 {
                // Leaves the piece, and comes back in every other round.
                slot_piece[slot as usize] = 0;
                if (slot + round) % 2 == 0 {
                    slot_piece[slot as usize] = ID + 1;
                    piece.push_slot(slot, ID, &slot_piece);
                    additions += 1;
                }
            }
        }
        // (Other tests of this binary may add to the counters meanwhile: a lower bound only
        // where that matters, and the list itself is checked exactly.)
        let passes = PIECE_COMPACTIONS.load(Relaxed) - passes;
        let went_through = PIECE_COMPACT_SLOTS.load(Relaxed) - went_through;
        assert!(passes >= 1, "the list was gone through");
        let mut live: Vec<u32> = (0..80_000u32)
            .filter(|&s| slot_piece[s as usize] == ID + 1)
            .collect();
        let mut listed: Vec<u32> = piece
            .slots
            .iter()
            .copied()
            .filter(|&s| slot_piece[s as usize] == ID + 1)
            .collect();
        listed.sort_unstable();
        listed.dedup();
        live.sort_unstable();
        assert_eq!(
            listed, live,
            "every slot that points into the piece is listed"
        );
        assert!(
            piece.slots.len() <= live.len() * 2 + 4096,
            "the list stays within twice what points into the piece: {} for {}",
            piece.slots.len(),
            live.len()
        );
        if compact_every() == 0 {
            assert!(
                went_through <= additions * 4,
                "{went_through} listed slots gone through for {additions} additions: not a constant per addition"
            );
        }
    }

    /// Strict residency deferral invariant: an allocation removed while
    /// `done < barrier` (an earlier CB is unfinished OR the current CB `last+1`
    /// is still open) MUST stay in `leaving` until `done >= barrier`, even if
    /// `in_flight::with_holder` did not record it (e.g. `Use::ResidentTexture`).
    #[test]
    fn residency_removal_waits_for_completed_serial_even_without_explicit_holder() {
        use objc2_metal::{MTLDevice, MTLResourceOptions};
        let Some(host) = super::super::test_host() else {
            return;
        };
        let set = host
            .device
            .newResidencySetWithDescriptor_error(&objc2_metal::MTLResidencySetDescriptor::new())
            .expect("a residency set");
        let mut slots = Slots {
            residency: Some(Residency {
                set,
                members: IdMap::default(),
                dirty: false,
                leaving: Default::default(),
                last_removal_frame: 0,
                fresh: Default::default(),
            }),
            ..Default::default()
        };
        let buf = Shared(
            host.device
                .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
                .expect("buffer"),
        );
        let alloc = allocation_of_buffer(&buf);
        let addr = objc2::rc::Retained::as_ptr(&alloc.0) as *const () as usize;
        slots.to_add.push(alloc);
        let piece = Piece {
            start: 0x1000,
            end: 0x2000,
            base: buf.gpuAddress(),
            buffer: buf,
            epoch: 1,
            frame: 1,
            last_use_frame: 1,
            writes: false,
            copy: false,
            arena_resident: false,
            slots: Vec::new(),
            compact_at: 0,
            typed: HashMap::new(),
        };
        slots.pieces = vec![Some(piece)];
        slots.changes = 1;

        // Add to residency set (CB 10 committed, done through 10, no open CB).
        commit_one(&mut slots, 10, 10, 10, 0, 100, false);
        assert!(
            slots
                .residency
                .as_ref()
                .unwrap()
                .members
                .contains_key(&addr)
        );

        // Drop piece during encoding of CB 11 (`done=10, last=10, barrier=11, unfinished=0`).
        // Even with 0 unfinished CBs and nothing in `in_flight::OPEN`, `done < barrier`
        // MUST defer removal with `until == 11` instead of removing immediately.
        slots.pieces.clear();
        slots.changes = 2;
        commit_one(&mut slots, 10, 10, 11, 0, 100, true);
        {
            let r = slots.residency.as_ref().unwrap();
            assert!(!r.members.contains_key(&addr));
            assert_eq!(
                r.leaving.len(),
                1,
                "must defer while CB 11 is still open/unfinished"
            );
            assert_eq!(r.leaving[0].until, 11);
        }

        // Later commit while CB 11 is STILL unfinished (`done=10, last=12, barrier=13`):
        // MUST NOT remove `until == 11` yet!
        commit_one(&mut slots, 10, 12, 13, 2, 101, false);
        assert_eq!(
            slots.residency.as_ref().unwrap().leaving.len(),
            1,
            "must stay deferred while done (10) < until (11)"
        );

        // Once GPU completes through CB 11 (`done=11 >= until=11`): drains cleanly!
        commit_one(&mut slots, 11, 12, 13, 1, 101, false);
        assert!(
            slots.residency.as_ref().unwrap().leaving.is_empty(),
            "must drain once done (11) >= until (11)"
        );
    }

    /// Serializes unit tests that enable `regions::TEST` and assert exact deltas
    /// on the process-global `regions::*` atomic counters.
    static REGIONS_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Persistent slots that the title updates by raw bytes (without calling a
    /// descriptor method) are remembered in `hot_persistent` after the first
    /// full pass catches them, so subsequent mid-frame regional syncs re-sync
    /// them immediately instead of leaving them stale until the next frame.
    #[test]
    fn hot_persistent_slots_resync_mid_frame_under_heap_regions() {
        let _guard = REGIONS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let null = std::ptr::null();
        let heap = crate::descriptor::test_heap(64, false);
        let start = crate::descriptor::heap(heap).start;
        let mirror = of(host, heap as usize).unwrap();
        mirror.transient.set(Some(32)).unwrap();
        let entry = |index: usize| -> [u64; 3] {
            // SAFETY: mirror buffer holds 64 entries.
            unsafe {
                mirror
                    .buffer
                    .contents()
                    .as_ptr()
                    .cast::<[u64; 3]>()
                    .add(index)
                    .read_unaligned()
            }
        };
        let buf_a = vec![0u8; 512];
        let buf_b = vec![0u8; 512];
        let cbv = |slot: u64, ptr: u64, size: u32| {
            crate::descriptor::create_cbv(
                null,
                &[ptr as u32, (ptr >> 32) as u32, size, 0],
                start + slot * 32,
            )
        };
        let copy = |from: u64, to: u64| unsafe {
            std::ptr::copy_nonoverlapping(
                (start + from * 32) as *const u8,
                (start + to * 32) as *mut u8,
                32,
            );
        };
        let sync = |epoch: u64, frame: u32| {
            let mut views = Views::default();
            mirror.sync_buffers(host, &mut views, (epoch, frame));
            views.finish();
        };
        regions::TEST.with(|mode| mode.set(1));
        cbv(1, buf_a.as_ptr() as u64, 128);
        cbv(2, buf_b.as_ptr() as u64, 256);
        sync(1, 0);

        // First unannounced byte-copy into persistent slot 10: caught on frame 1 full pass
        // and recorded in `hot_persistent`.
        copy(1, 10);
        sync(2, 1);
        assert_eq!(entry(10)[2], 128);

        // Second unannounced byte-copy into persistent slot 10 MID-FRAME (regional sync):
        // `hot_persistent` catches and re-syncs it immediately without waiting for frame 2!
        copy(2, 10);
        sync(3, 1);
        assert_eq!(
            entry(10)[2],
            256,
            "hot persistent byte-copied slot must resync on mid-frame regional sync"
        );

        regions::TEST.with(|mode| mode.set(0));
        released(heap as usize);
    }

    #[test]
    fn buffer_views_say_where_their_bytes_are() {
        // A structured view: elements 3.. of 24 bytes, 10 of them.
        let d = [0u32, 1, 0x1688, 0, 3, 0, 10, 24, 0, 0];
        match buffer_view(0x1_0000, 1 << 20, &d, false) {
            Resolved::Buffer {
                at,
                len,
                writes,
                stride,
                typed,
            } => assert_eq!(
                (at, len, writes, stride, typed),
                (0x1_0000 + 72, 240, false, 24, None)
            ),
            _ => panic!("not a buffer"),
        }
        // A raw one: dwords; its index is the byte.
        let d = [39u32, 1, 0x1688, 0, 4, 0, 64, 0, 1, 0];
        match buffer_view(0x1_0000, 1 << 20, &d, false) {
            Resolved::Buffer {
                at, len, stride, ..
            } => assert_eq!((at, len, stride), (0x1_0010, 256, 1)),
            _ => panic!("not a buffer"),
        }
        // An unordered typed view of R32_UINT, cut at the buffer's end.
        let d = [42u32, 1, 2, 0, 1000, 0, 0, 0, 0, 0];
        match buffer_view(0x2_0000, 64, &d, true) {
            Resolved::Buffer {
                at,
                len,
                writes,
                stride,
                typed,
            } => {
                assert_eq!((at, len, writes, typed), (0x2_0008, 56, true, Some(42)));
                assert_eq!(stride, 4 | victory_shader::emit::VIEW_INTEGER);
            }
            _ => panic!("not a buffer"),
        }
        // Past the end, or of no element size: nothing.
        assert!(matches!(
            buffer_view(0x2_0000, 64, &[42, 1, 0, 0, 100, 0, 1, 0, 0, 0], false),
            Resolved::Null
        ));
        assert!(matches!(
            buffer_view(0x2_0000, 64, &[0, 1, 0, 0, 0, 0, 1, 0, 0, 0], false),
            Resolved::Null
        ));
    }

    /// A heap's mirror: empty slots point at the null resources; a
    /// constant buffer view becomes the address of the Metal buffer over
    /// its memory; a typed buffer view also gets a texture-buffer view
    /// that begins at its first element; a slot the title rewrites is made
    /// again, one it left alone is not.
    #[test]
    fn a_mirror_follows_the_titles_records() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let null = std::ptr::null();
        let heap = crate::descriptor::test_heap(8, false);
        let start = crate::descriptor::heap(heap).start;
        let mirror = of(host, heap as usize).unwrap();
        assert!(
            std::ptr::eq(&*of(host, heap as usize).unwrap(), &*mirror),
            "one mirror per heap"
        );
        let entry = |index: usize| -> [u64; 3] {
            // SAFETY: the mirror's buffer holds eight entries.
            unsafe {
                mirror
                    .buffer
                    .contents()
                    .as_ptr()
                    .cast::<[u64; 3]>()
                    .add(index)
                    .read_unaligned()
            }
        };
        let nothing = nulls(host).unwrap().view();
        assert_eq!((entry(0), entry(7)), (nothing, nothing));
        assert_eq!(
            (
                mirror.index(start + 3 * 32),
                mirror.index(start + 8 * 32),
                mirror.offset(start + 96)
            ),
            (Some(3), None, Some(96))
        );

        let constants = vec![0u8; 256];
        let floats: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let at = constants.as_ptr() as u64;
        crate::descriptor::create_cbv(
            null,
            &[at as u32, (at >> 32) as u32, 256, 0],
            start + 2 * 32,
        );
        // A typed view (R32_FLOAT) of 16 elements from the fourth on.
        let memory = floats.as_ptr() as u64;
        let mut view = [0u32; 16];
        (view[0], view[1], view[4], view[6]) = (41, 1, 4, 16);
        (view[10], view[11]) = (memory as u32, (memory >> 32) as u32);
        let mut buffer = [0u32; 14];
        (buffer[0], buffer[4]) = (1, 256);
        crate::descriptor::create_placed_srv(null, &buffer, &view, start + 4 * 32);
        assert_eq!(
            (
                buffer_range(start + 4 * 32),
                buffer_range(start + 2 * 32),
                buffer_range(start)
            ),
            (Some((memory + 16, 64)), Some((at, 256)), None)
        );

        let mut views = Views::default();
        let Some(Use::Buffer(wrapped, false)) = mirror.sync(host, &mut views, (1, 0), 2, true)
        else {
            panic!("not a buffer")
        };
        let [address, id, metadata] = entry(2);
        assert_eq!((id, metadata), (0, 256));
        assert_eq!(
            address - wrapped.gpuAddress(),
            at - wrapped.contents().as_ptr() as u64,
            "the address of the title's bytes in the buffer over them"
        );
        let Some(Use::Typed(over, typed, false)) = mirror.sync(host, &mut views, (1, 0), 4, true)
        else {
            panic!("not a typed buffer")
        };
        let [address, id, metadata] = entry(4);
        assert_eq!(
            address - over.gpuAddress(),
            memory + 16 - over.contents().as_ptr() as u64
        );
        assert_eq!(
            (id, metadata & 0xffff_ffff, metadata >> 63),
            (typed.gpuResourceID().to_raw(), 64, 1)
        );
        // The texture view begins `first` elements before the view's bytes.
        let first = (metadata >> 32) & 0xff;
        assert_eq!(
            typed.bufferOffset() as u64 + first * 4,
            address - over.gpuAddress()
        );
        assert!(typed.width() as u64 >= first + 16);
        // The strides: none for constants, the element's bytes for the view.
        let stride = |index: usize| -> u32 {
            // SAFETY: the table holds a dword per slot.
            unsafe {
                mirror
                    .strides
                    .as_ref()
                    .unwrap()
                    .contents()
                    .as_ptr()
                    .cast::<u32>()
                    .add(index)
                    .read_unaligned()
            }
        };
        assert_eq!((stride(2), stride(4)), (0, 4));
        // Unchanged in this submission: the same buffer. Read through a
        // table in the next: made again (the buffers over title memory
        // live for one). For shaders that pick from the whole heap: once a
        // frame. Either way one buffer serves both views here.
        let same = |used: Option<Use>| matches!(used, Some(Use::Buffer(b, _)) if std::ptr::eq(&*b.0, &*wrapped.0));
        assert!(same(mirror.sync(host, &mut views, (1, 0), 2, true)));
        let synced = mirror.sync_buffers(host, &mut views, (1, 0));
        assert!(
            (2..=3).contains(&synced.uses.len()),
            "the buffers over the views' memory and the typed view, each once"
        );
        views.finish();
        let mut views = Views::default();
        let was = entry(2);
        mirror.sync_buffers(host, &mut views, (2, 0));
        assert_eq!(entry(2), was, "the same frame: as it was");
        assert!(
            !same(mirror.sync(host, &mut views, (2, 0), 2, true)),
            "another submission, through a table: made again"
        );
        // Another frame: every piece is made again, and its entries move
        // with it; they still name the same bytes.
        views.finish();
        let mut views = Views::default();
        mirror.sync_buffers(host, &mut views, (3, 9));
        let [address, _, _] = entry(2);
        let Some(Use::Buffer(now, _)) = mirror.sync(host, &mut views, (3, 9), 2, true) else {
            panic!("not a buffer")
        };
        assert_eq!(
            address.wrapping_sub(now.gpuAddress()),
            at.wrapping_sub(now.contents().as_ptr() as u64)
        );
        // The typed view was of the old buffer: the remade piece nulls the
        // entry, and the same pass makes it again, a typed view of the new
        // buffer (texture-buffer views cost no memory and are made by the
        // whole-heap pass too, `heap_typed_views`), not the old one.
        assert_eq!(entry(4)[2], 64 | 1 << 63);
        assert_ne!(
            entry(4)[1],
            typed.gpuResourceID().to_raw(),
            "a view of the new buffer"
        );
        assert!(matches!(
            mirror.sync(host, &mut views, (3, 9), 4, true),
            Some(Use::Typed(..))
        ));
        assert_eq!(entry(4)[2] >> 63, 1);
        // The title empties a slot: its entry is null again.
        // SAFETY: a slot of the heap's own memory.
        unsafe { ((start + 2 * 32) as *mut u32).write_unaligned(0) };
        assert!(mirror.sync(host, &mut views, (3, 9), 2, true).is_none());
        assert_eq!(entry(2), nothing);
        views.finish();
        released(heap as usize);
    }

    /// `XH_GPU_HEAP_REGIONS`: after the frame's first pass, a sync follows
    /// the persistent part by the descriptor methods' writes and the
    /// transient part by looking; and the counters judge the case the
    /// decoded contract says does not occur (a record copied into a
    /// persistent slot as bytes), and the one it says does (a slot given
    /// back under the free list's link).
    /// With the regions on, a descriptor method's write is noted however
    /// far the title's frame counter is ahead of the last sync (wp2: notes
    /// dropped two frames ahead were the unseen records); without, as before.
    /// And the notes of one heap are read without being taken.
    #[test]
    fn a_device_write_is_always_noted_when_syncs_go_by_regions() {
        assert!(notes_kept(10, 10, false) && notes_kept(11, 10, false));
        assert!(
            !notes_kept(12, 10, false),
            "no whole-heap pass for two frames: the next looks at every slot anyway"
        );
        assert!(
            notes_kept(12, 10, true) && notes_kept(500, 10, true),
            "the later syncs of a frame have nothing but the notes"
        );
        let written = [(0x1000u64, 2u32), (0x9000, 1), (0x1fe0, 1), (0x2000, 4)];
        assert_eq!(
            noted_for(&written, 0x1000, 0x2000),
            vec![(0x1000, 2), (0x1fe0, 1)]
        );
        assert_eq!(written.len(), 4);
        // The store is made whether or not the handle is in a mirrored
        // heap (here: not), once.
        let mut stored = 0;
        written_by(0x10, 1, || stored += 1);
        assert_eq!(stored, 1);
    }

    /// The stamp alone: what makes a walk's finding stand and fall.
    #[test]
    fn a_stamp_stands_until_a_kept_buffer_is_let_go() {
        let mut stamp = Stamp::default();
        assert!(!stamp.stands(7) && !stamp.holds(0, 7), "no walk yet");
        assert!(!stamp.join(0, 7), "nothing to join before a walk");
        stamp.begin(7);
        assert!(stamp.join(0, 7) && stamp.join(5, 7));
        assert!(
            stamp.holds(0, 7) && stamp.holds(5, 7) && !stamp.holds(3, 7) && !stamp.holds(99, 7)
        );
        // A piece made again, or gone: it alone leaves.
        stamp.leave(5);
        stamp.leave(1000);
        assert!(stamp.holds(0, 7) && !stamp.holds(5, 7));
        // A kept buffer was let go: nothing holds, and nothing joins the
        // old walk any more.
        assert!(!stamp.stands(8) && !stamp.holds(0, 8));
        assert!(!stamp.join(5, 8));
        // The next walk: only what it finds.
        stamp.begin(8);
        assert!(
            !stamp.holds(0, 8),
            "found by the walk before, not by this one"
        );
        assert!(stamp.join(5, 8) && stamp.holds(5, 8) && !stamp.holds(5, 7));
    }

    /// Syncs with `XH_GPU_HEAP_PIECES_LAZY` over memory the memory service
    /// manages, with its reports: the pieces are asked about once, taken
    /// as kept by later syncs, asked about again after a kept buffer was
    /// let go (a mapping under one replaced, address and size as before),
    /// and the piece over that mapping is made again.
    #[test]
    fn pieces_are_walked_when_a_kept_buffer_was_let_go_and_not_at_every_sync() {
        use std::sync::atomic::Ordering::Relaxed;
        use xenora_host::services::memory::vm;
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        const MIB: usize = 1 << 20;
        let _ = vm::on_mapping_replaced(crate::metal::buffers::replaced);
        crate::metal::buffers::LISTENING_TEST.with(|t| t.set(true));
        LAZY_TEST.with(|mode| mode.set(Lazy::On));
        // Two stretches of title memory, 2 MiB aligned and 4 MiB apart:
        // two pieces.
        let base = vm::reserve(None, 16 * MIB, 1, &Default::default()).expect("a reservation");
        let first = (base + 2 * MIB).next_multiple_of(2 * MIB);
        let second = first + 4 * MIB;
        vm::commit(first, 2 * MIB, 4).expect("commit");
        vm::commit(second, 2 * MIB, 4).expect("commit");
        let null = std::ptr::null();
        let heap = crate::descriptor::test_heap(64, false);
        let start = crate::descriptor::heap(heap).start;
        let mirror = of(host, heap as usize).unwrap();
        let entry = |index: usize| -> [u64; 3] {
            // SAFETY: the mirror's buffer holds 64 entries.
            unsafe {
                mirror
                    .buffer
                    .contents()
                    .as_ptr()
                    .cast::<[u64; 3]>()
                    .add(index)
                    .read_unaligned()
            }
        };
        let cbv = |slot: u64, at: usize| {
            crate::descriptor::create_cbv(
                null,
                &[at as u32, (at as u64 >> 32) as u32, 256, 0],
                start + slot * 32,
            )
        };
        let mut epoch = 100;
        let mut sync = |frame: u32| {
            epoch += 1;
            // (As each command buffer begins: `exec.rs` `next_epoch`.)
            crate::metal::buffers::settle(u64::from(frame));
            let mut views = Views::default();
            mirror.sync_buffers(host, &mut views, (epoch, frame));
            views.finish();
        };
        let counts = || {
            [
                PIECES_WALKS.load(Relaxed),
                PIECES_LOOKED.load(Relaxed),
                PIECES_STAMP_SYNCS.load(Relaxed),
                PIECES_JOINED.load(Relaxed),
                PIECES_CHECKED.load(Relaxed),
                PIECES_CHECK_WRONG.load(Relaxed),
            ]
        };
        let since = |was: [u64; 6]| {
            let now = counts();
            std::array::from_fn::<u64, 6, _>(|i| now[i] - was[i])
        };
        let pieces = || {
            mirror
                .slots
                .lock()
                .unwrap()
                .pieces
                .iter()
                .flatten()
                .filter(|p| !p.copy)
                .count()
        };
        let stamped = || {
            let slots = mirror.slots.lock().unwrap();
            (0..slots.pieces.len() as u32)
                .filter(|&id| slots.stamp.holds(id, crate::metal::buffers::kept_lost()))
                .count()
        };

        // (Frame 1: the net of `settle` lets everything go once per 64
        // frames; frames 1 to 5 are one such span.)
        cbv(2, first + 0x1000);
        cbv(3, second + 0x2000);
        let was = counts();
        sync(1);
        let (a, b) = (entry(2)[0], entry(3)[0]);
        assert!(a != 0 && b != 0 && a != b);
        assert_eq!(
            (pieces(), since(was)),
            (2, [1, 0, 0, 0, 0, 0]),
            "the first sync walks (no pieces yet) and makes the two"
        );
        // The next sync: each piece is looked at once on its own (made
        // after the walk) and joins it.
        sync(1);
        assert_eq!((stamped(), since(was)), (2, [1, 0, 1, 2, 0, 0]));
        // From then on: nothing per piece, in the frame and the next,
        // also after a buffer was KEPT at a new start and after a mapping
        // was replaced that no kept buffer covers.
        sync(1);
        sync(2);
        let lost = crate::metal::buffers::kept_lost();
        vm::commit(first + 8 * MIB, 2 * MIB, 4).expect("commit");
        cbv(4, first + 8 * MIB + 0x100);
        vm::commit(base, 0x10000, 4).expect("commit");
        vm::decommit(base, 0x10000).expect("decommit");
        sync(2);
        assert_eq!(
            crate::metal::buffers::kept_lost(),
            lost,
            "keeping one more and a report beside them take nothing away"
        );
        sync(2);
        assert_eq!(
            (pieces(), stamped(), since(was)),
            (3, 3, [1, 0, 5, 3, 0, 0]),
            "five syncs took the stamp; the third piece joined by its own look"
        );
        assert_eq!((entry(2)[0], entry(3)[0]), (a, b), "entries as they were");

        // Check mode on the same state: every stamped piece asked, none wrong.
        LAZY_TEST.with(|mode| mode.set(Lazy::Check));
        sync(2);
        assert_eq!(since(was), [1, 0, 6, 3, 3, 0]);
        LAZY_TEST.with(|mode| mode.set(Lazy::On));

        // The mapping under the first piece is replaced, address and size
        // as before (decommit and commit: other pages). Its kept buffer is
        // let go at the next command buffer's start; that sync walks, finds
        // the two others kept, and makes the first piece again over the
        // new pages.
        // SAFETY: committed memory of ours.
        unsafe { ((first + 0x1000) as *mut u8).write(0x11) };
        vm::decommit(first, 2 * MIB).expect("decommit");
        vm::commit(first, 2 * MIB, 4).expect("commit");
        let was = counts();
        sync(3);
        assert_eq!(
            crate::metal::buffers::kept_lost(),
            lost + 1,
            "a kept buffer over a replaced mapping is a loss"
        );
        assert_eq!(
            since(was),
            [1, 3, 0, 0, 0, 0],
            "one walk over the three pieces"
        );
        assert_eq!(stamped(), 2, "the two the walk found kept");
        assert_eq!(entry(3)[0], b, "the piece beside it did not move");
        let moved = entry(2)[0];
        assert_ne!(
            moved, a,
            "the entry points into the buffer over the new pages"
        );
        // SAFETY: committed memory of ours.
        unsafe { ((first + 0x1000) as *mut u8).write(0x22) };
        let piece_sees = {
            let slots = mirror.slots.lock().unwrap();
            let p = slots
                .pieces
                .iter()
                .flatten()
                .find(|p| p.start <= first + 0x1000 && p.end > first + 0x1000)
                .expect("the piece");
            // SAFETY: the piece's buffer covers the address.
            unsafe {
                p.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(first + 0x1000 - p.start)
                    .read()
            }
        };
        assert_eq!(
            piece_sees, 0x22,
            "the piece's buffer is the memory mapped there now"
        );
        // And it joins at the next sync; check mode agrees.
        LAZY_TEST.with(|mode| mode.set(Lazy::Check));
        sync(3);
        assert_eq!((stamped(), since(was)), (3, [1, 3, 1, 1, 2, 0]));
        assert_eq!(entry(2)[0], moved);

        eprintln!("lazy pieces: ran on a real Metal device; entry moved {a:#x} -> {moved:#x}");
        LAZY_TEST.with(|mode| mode.set(Lazy::Off));
        crate::metal::buffers::LISTENING_TEST.with(|t| t.set(false));
    }

    #[test]
    fn a_sync_by_regions_looks_at_the_transient_part_and_counts_what_the_persistent_part_hid() {
        use std::sync::atomic::Ordering::Relaxed;
        let _guard = REGIONS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        eprintln!("heap regions: running on a real Metal device");
        let null = std::ptr::null();
        let heap = crate::descriptor::test_heap(64, false);
        let start = crate::descriptor::heap(heap).start;
        let mirror = of(host, heap as usize).unwrap();
        // The title's layout: 32 persistent slots, then the chunks.
        mirror.transient.set(Some(32)).unwrap();
        let entry = |index: usize| -> [u64; 3] {
            // SAFETY: the mirror's buffer holds 64 entries.
            unsafe {
                mirror
                    .buffer
                    .contents()
                    .as_ptr()
                    .cast::<[u64; 3]>()
                    .add(index)
                    .read_unaligned()
            }
        };
        let nothing = nulls(host).unwrap().view();
        let made = |index: usize| entry(index) != nothing && entry(index)[2] == 256;
        let constants = vec![0u8; 1024];
        let at = constants.as_ptr() as u64;
        let cbv = |slot: u64| {
            crate::descriptor::create_cbv(
                null,
                &[at as u32, (at >> 32) as u32, 256, 0],
                start + slot * 32,
            )
        };
        // The title's own copy of a record, as bytes (its table builder's
        // 32-byte moves): no descriptor method is called.
        let copy = |from: u64, to: u64| {
            // SAFETY: two slots of the heap's own memory.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (start + from * 32) as *const u8,
                    (start + to * 32) as *mut u8,
                    32,
                )
            }
        };
        let sync = |epoch: u64, frame: u32| {
            let mut views = Views::default();
            mirror.sync_buffers(host, &mut views, (epoch, frame));
            views.finish();
        };
        let counts = || {
            [
                regions::SYNCS.load(Relaxed),
                regions::FULL.load(Relaxed),
                regions::UNSEEN.load(Relaxed),
                regions::GONE.load(Relaxed),
                regions::MISSED.load(Relaxed),
                regions::MISSED_GONE.load(Relaxed),
            ]
        };
        let since = |was: [u64; 6]| {
            let now = counts();
            std::array::from_fn::<u64, 6, _>(|i| now[i] - was[i])
        };
        regions::TEST.with(|mode| mode.set(1));
        let was = counts();

        // Frame 0, first sync: every slot.
        cbv(2);
        sync(1, 0);
        assert!(made(2));
        assert_eq!(
            since(was),
            [0, 1, 0, 0, 0, 0],
            "the first pass is over every slot and has nothing to judge yet"
        );

        // Later in the frame: a view created in a persistent slot (said),
        // its record copied into a table of the transient part (looked
        // at), and a record copied as bytes into a persistent slot.
        cbv(3);
        copy(2, 40);
        copy(2, 5);
        sync(2, 0);
        assert!(made(3), "a persistent slot a descriptor method wrote");
        assert!(made(40), "a transient slot the title copied a record into");
        assert_eq!(
            entry(5),
            nothing,
            "a persistent slot written as bytes is not looked at by this sync"
        );
        assert_eq!(since(was), [1, 1, 0, 0, 0, 0]);

        // The next frame's first pass finds it, makes it, and counts it.
        sync(3, 1);
        assert!(made(5));
        assert!(made(2) && made(3) && made(40), "what was made stays");
        assert_eq!(
            since(was),
            [1, 2, 1, 0, 0, 0],
            "one record changed in the persistent part unannounced"
        );

        // The title gives slot 3 back: the free list's link goes over the
        // record's first dword. The entry stays for the frame, then goes;
        // that is counted apart from records.
        // SAFETY: a slot of the heap's own memory.
        unsafe { ((start + 3 * 32) as *mut u32).write_unaligned(7) };
        sync(4, 1);
        assert!(
            made(3),
            "a slot given back keeps its entry until the next frame's first pass"
        );
        sync(5, 2);
        assert_eq!(entry(3), nothing);
        assert_eq!(since(was), [2, 3, 1, 1, 0, 0]);

        // `check`: the pass beside the sync finds a record copied into a
        // persistent slot at once, makes it and counts it; a slot given
        // back likewise, apart.
        regions::TEST.with(|mode| mode.set(2));
        copy(2, 6);
        copy(2, 41);
        // SAFETY: as above.
        unsafe { ((start + 5 * 32) as *mut u32).write_unaligned(9) };
        sync(6, 2);
        assert!(made(6) && made(41));
        assert_eq!(entry(5), nothing);
        assert_eq!(since(was), [3, 3, 1, 1, 1, 1]);
        // And with nothing hidden, it counts nothing.
        cbv(7);
        copy(7, 42);
        sync(7, 2);
        assert!(made(7) && made(42));
        assert_eq!(since(was), [4, 3, 1, 1, 1, 1]);

        // Off: every sync is over every slot again.
        regions::TEST.with(|mode| mode.set(0));
        copy(2, 8);
        sync(8, 2);
        assert!(made(8));
        assert_eq!(since(was), [4, 3, 1, 1, 1, 1]);
        released(heap as usize);
    }

    /// `XH_GPU_HEAP_TABLES_OWN`: a later sync of the frame makes what the
    /// descriptor methods wrote and leaves the transient part; the bind of
    /// the draw that reads a table entry makes it; the next frame's first
    /// pass makes the rest. Check mode makes the transient part as before
    /// and says how much of it a table asked for. A program that reads a
    /// table outside its listed entries turns it off.
    #[test]
    fn the_transient_part_is_left_to_the_tables_that_read_it() {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let null = std::ptr::null();
        let heap = crate::descriptor::test_heap(64, false);
        let start = crate::descriptor::heap(heap).start;
        let mirror = of(host, heap as usize).unwrap();
        mirror.transient.set(Some(32)).unwrap();
        let entry = |index: usize| -> [u64; 3] {
            // SAFETY: the mirror's buffer holds 64 entries.
            unsafe {
                mirror
                    .buffer
                    .contents()
                    .as_ptr()
                    .cast::<[u64; 3]>()
                    .add(index)
                    .read_unaligned()
            }
        };
        let nothing = nulls(host).unwrap().view();
        let made = |index: usize| entry(index) != nothing && entry(index)[2] == 256;
        let constants = vec![0u8; 1024];
        let at = constants.as_ptr() as u64;
        let cbv = |slot: u64| {
            crate::descriptor::create_cbv(
                null,
                &[at as u32, (at >> 32) as u32, 256, 0],
                start + slot * 32,
            )
        };
        let copy = |from: u64, to: u64| {
            // SAFETY: two slots of the heap's own memory.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (start + from * 32) as *const u8,
                    (start + to * 32) as *mut u8,
                    32,
                )
            }
        };
        let sync = |epoch: u64, frame: u32| {
            let mut views = Views::default();
            mirror.sync_buffers(host, &mut views, (epoch, frame));
            views.finish();
        };
        // What a draw's bind does for a table entry it lists.
        let bind = |epoch: u64, frame: u32, index: u32| {
            let mut views = Views::default();
            mirror.sync(host, &mut views, (epoch, frame), index, true);
            views.finish();
        };
        let counts = || {
            [
                own::SYNCS.load(Relaxed),
                own::CHECK_MADE.load(Relaxed),
                own::CHECK_ASKED.load(Relaxed),
                own::CHECK_UNASKED.load(Relaxed),
                own::PICKS_TRANSIENT.load(Relaxed),
            ]
        };
        let since = |was: [u64; 5]| {
            let now = counts();
            std::array::from_fn::<u64, 5, _>(|i| now[i] - was[i])
        };
        own::TEST.with(|mode| mode.set(1));
        let was = counts();

        // Frame 0, first sync: every slot.
        cbv(2);
        copy(2, 39);
        sync(1, 0);
        assert!(made(2));
        assert_eq!(
            entry(39),
            nothing,
            "the pass over every slot makes nothing in the transient part"
        );
        // Later in the frame: a view made by a descriptor method, and two
        // tables built by copying records.
        cbv(3);
        copy(2, 40);
        copy(3, 41);
        sync(2, 0);
        assert!(made(3), "a persistent slot a descriptor method wrote");
        assert_eq!(
            (entry(40), entry(41)),
            (nothing, nothing),
            "the transient part is not looked at"
        );
        assert_eq!(since(was), [1, 0, 0, 0, 0]);
        // The draw that reads the table entry makes it, and it alone.
        bind(2, 0, 40);
        assert!(made(40));
        assert_eq!(entry(41), nothing);
        // A pick by an index the CPU knows that lands there is counted.
        mirror.note_pick(40);
        mirror.note_pick(3);
        assert_eq!(since(was), [1, 0, 0, 0, 1]);
        // The next frame's first pass: every slot looked at; a transient
        // entry whose record is as it was made from stays, one whose record
        // changed is emptied, and its bind makes it.
        // (Another record than slot 2's: a view of 512 bytes.)
        crate::descriptor::create_cbv(
            null,
            &[at as u32, (at >> 32) as u32, 512, 0],
            start + 6 * 32,
        );
        copy(6, 40);
        let emptied = own::EMPTIED.load(Relaxed);
        sync(3, 1);
        assert!(made(3));
        assert_eq!((entry(40), entry(41)), (nothing, nothing));
        assert_eq!(
            own::EMPTIED.load(Relaxed) - emptied,
            2,
            "slot 40 (made, record changed) and slot 41 (never made, said once)"
        );
        bind(3, 1, 40);
        bind(3, 1, 41);
        assert!(entry(40) != nothing && entry(40)[2] == 512 && made(41));
        sync(4, 2);
        assert!(
            entry(40)[2] == 512 && made(41),
            "made from the record that is there: left alone"
        );
        assert_eq!(own::EMPTIED.load(Relaxed) - emptied, 2);

        // Check mode: the transient part made as before; one of the two
        // slots is then asked for by a table, one by nothing.
        own::TEST.with(|mode| mode.set(2));
        copy(2, 42);
        copy(3, 43);
        sync(5, 2);
        assert!(
            made(42) && made(43),
            "check mode's picture is the old path's"
        );
        bind(5, 2, 42);
        // (Three made: the two, and slot 39, emptied at the start and
        // never asked for, which the old path makes.)
        assert!(made(39));
        assert_eq!(since(was), [2, 3, 0, 0, 1]);
        sync(6, 3);
        assert_eq!(
            since(was),
            [2, 3, 1, 2, 1],
            "judged at the next frame's first pass"
        );

        // A program whose table reads the binds do not cover: off, the
        // transient part is looked at by every sync again.
        own::TEST.with(|mode| mode.set(1));
        own::OPEN.store(1, Relaxed);
        copy(2, 44);
        sync(7, 3);
        own::OPEN.store(0, Relaxed);
        assert!(made(44));
        assert_eq!(since(was), [2, 3, 1, 2, 1]);

        own::TEST.with(|mode| mode.set(0));
        released(heap as usize);
    }

    #[test]
    fn evict_lru_protects_persistent_bindless_textures_and_prefers_transient_and_large_emergency() {
        let mut s_trans: std::collections::HashSet<u32, std::hash::BuildHasherDefault<IdHasher>> =
            Default::default();
        s_trans.insert(100);
        s_trans.insert(150);
        let mut s_table: std::collections::HashSet<u32, std::hash::BuildHasherDefault<IdHasher>> =
            Default::default();
        s_table.insert(10);
        let mut s_bindless: std::collections::HashSet<
            u32,
            std::hash::BuildHasherDefault<IdHasher>,
        > = Default::default();
        s_bindless.insert(12);
        let mut s_mixed: std::collections::HashSet<u32, std::hash::BuildHasherDefault<IdHasher>> =
            Default::default();
        s_mixed.insert(12);
        s_mixed.insert(120);

        let mut by_table = vec![0u32; 200];
        by_table[10] = 5;

        assert_eq!(
            classify_evict_tier(&s_trans, Some(100), &by_table),
            EvictTier::TransientOnly
        );
        assert_eq!(
            classify_evict_tier(&s_table, Some(100), &by_table),
            EvictTier::TableBound
        );
        assert_eq!(
            classify_evict_tier(&s_bindless, Some(100), &by_table),
            EvictTier::PersistentBindless
        );
        assert_eq!(
            classify_evict_tier(&s_mixed, Some(100), &by_table),
            EvictTier::PersistentBindless
        );

        const KIB: u64 = 1 << 10;
        const MIB: u64 = 1 << 20;
        let candidates = [
            // Lucia's face: persistent bindless, loaded earliest (frame 10), small (64 KiB).
            TieredEvictCandidate {
                key: 1,
                tier: EvictTier::PersistentBindless,
                last_use: 10,
                bytes: 64 * KIB,
            },
            // Large old background bindless texture (4 MiB, frame 12).
            TieredEvictCandidate {
                key: 2,
                tier: EvictTier::PersistentBindless,
                last_use: 12,
                bytes: 4 * MIB,
            },
            // Cold table-bound texture (2 MiB, frame 100).
            TieredEvictCandidate {
                key: 3,
                tier: EvictTier::TableBound,
                last_use: 100,
                bytes: 2 * MIB,
            },
            // Transient-only texture (2 MiB, frame 150).
            TieredEvictCandidate {
                key: 4,
                tier: EvictTier::TransientOnly,
                last_use: 150,
                bytes: 2 * MIB,
            },
            // Freshly streamed bindless texture (8 MiB, frame 195 -> age 5 < 16).
            TieredEvictCandidate {
                key: 5,
                tier: EvictTier::PersistentBindless,
                last_use: 195,
                bytes: 8 * MIB,
            },
        ];

        // Below 100% budget (`allow_persistent_bindless = false`): ONLY transient & table-bound
        // textures may be evicted; persistent bindless textures (keys 1, 2, 5) are 100% protected.
        let non_emergency = select_tiered_evictions(&candidates, 200, 10 * MIB, false, 6 * MIB);
        assert_eq!(non_emergency, vec![4, 3]);
        assert!(
            !non_emergency.contains(&1),
            "persistent bindless ped face texture must not be evicted below 100% budget"
        );
        assert!(!non_emergency.contains(&2));

        // Truly over 100% budget (`allow_persistent_bindless = true`): exhausts TransientOnly (4)
        // and TableBound (3) first (4 MiB), then falls back to largest old PersistentBindless (2: 4 MiB)
        // to meet `emergency_target` (6 MiB), sparing both Lucia's small face (1) and fresh texture (5).
        let emergency = select_tiered_evictions(&candidates, 200, 10 * MIB, true, 6 * MIB);
        assert_eq!(emergency, vec![4, 3, 2]);
        assert!(
            !emergency.contains(&1),
            "largest-first emergency fallback must spare small ped face/skin textures"
        );
        assert!(
            !emergency.contains(&5),
            "freshly streamed (< 16 frames) bindless texture must not be evicted"
        );
    }

    #[test]
    fn piece_prune_and_drop_unpin_arena_slab_and_compact_slots() {
        use xenora_host::services::memory::vm;
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                crate::metal::arena::TEST_ENABLED.with(|t| t.set(None));
                crate::metal::buffers::LISTENING_TEST.with(|t| t.set(false));
            }
        }
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let _guard = Guard;
        crate::metal::arena::TEST_ENABLED.with(|t| t.set(Some(true)));
        crate::metal::buffers::LISTENING_TEST.with(|t| t.set(true));
        let _ = vm::on_mapping_replaced(crate::metal::buffers::replaced);

        const G: usize = vm::GRANULARITY;
        let base = vm::reserve(None, 4 * G, vm::PAGE_READWRITE, &vm::ReserveOpts::default())
            .expect("reserve");
        vm::commit(base + G, 2 * G, vm::PAGE_READWRITE).expect("commit");
        let addr = base + G + 0x100;

        let heap = crate::descriptor::test_heap(32, false);
        let start = crate::descriptor::heap(heap).start;
        let mirror = of(host, heap as usize).expect("mirror");
        crate::descriptor::create_cbv(
            std::ptr::null(),
            &[addr as u32, (addr as u64 >> 32) as u32, 256, 0],
            start + 2 * 32,
        );

        let mut views = Views::default();
        let used = mirror.sync(host, &mut views, (1, 10), 2, false);
        views.finish();
        assert!(
            matches!(used, Some(Use::ArenaBuffer)),
            "VM-managed CBV piece must pin arena slab"
        );
        assert!(
            crate::metal::arena::lookup_or_wrap(host, addr, 256)
                .expect("slab")
                .arena_resident,
            "arena slab must be resident while pinned by a live heap piece"
        );

        {
            let mut slots = mirror.slots.lock().unwrap();
            let piece_id = slots.piece[2].checked_sub(1).expect("slot 2 has piece") as usize;
            assert!(slots.pieces[piece_id].as_ref().unwrap().arena_resident);
            // Bloat `piece.slots` with 400 stale slot references; `prune_dead_pieces`
            // must compact them while keeping the live piece pinned.
            slots.pieces[piece_id]
                .as_mut()
                .unwrap()
                .slots
                .extend(std::iter::repeat_n(9u32, 400));
            let (pruned, _, compacted) = mirror.prune_dead_pieces(&mut slots, 30, 16);
            assert_eq!(pruned, 0, "live piece must not be pruned");
            assert!(
                compacted >= 400,
                "stale slot refs must be compacted: {compacted}"
            );
            assert_eq!(slots.pieces[piece_id].as_ref().unwrap().slots, vec![2]);

            // Detach slot 2 so live count == 0: within grace window (< 16 frames) it stays;
            // past grace window (>= 16 frames) it prunes and calls `arena::unpin_resident`.
            slots.piece[2] = 0;
            let (pruned_early, _, _) = mirror.prune_dead_pieces(&mut slots, 20, 16);
            assert_eq!(
                pruned_early, 0,
                "piece within idle grace window must not prune yet"
            );
            let (pruned_now, _, _) = mirror.prune_dead_pieces(&mut slots, 30, 16);
            assert_eq!(pruned_now, 1, "unreferenced idle piece must be pruned");
            assert!(slots.pieces[piece_id].is_none());
        }
        assert!(
            !crate::metal::arena::lookup_or_wrap(host, addr, 256)
                .expect("slab")
                .arena_resident,
            "pruning dead piece must unpin arena slab via arena::unpin_resident"
        );

        // Re-pin via slot 3, then drop the mirror: `Drop for Piece` must also unpin the slab.
        crate::descriptor::create_cbv(
            std::ptr::null(),
            &[addr as u32, (addr as u64 >> 32) as u32, 256, 0],
            start + 3 * 32,
        );
        let mut views = Views::default();
        assert!(matches!(
            mirror.sync(host, &mut views, (2, 31), 3, false),
            Some(Use::ArenaBuffer)
        ));
        views.finish();
        assert!(
            crate::metal::arena::lookup_or_wrap(host, addr, 256)
                .expect("slab")
                .arena_resident
        );
        released(heap as usize);
        drop(mirror);
        assert!(
            !crate::metal::arena::lookup_or_wrap(host, addr, 256)
                .expect("slab")
                .arena_resident,
            "dropping Mirror must unpin arena slab via Drop for Piece"
        );

        vm::release(base).expect("release");
        crate::metal::arena::settle();
        crate::metal::arena::commit_residency();
    }

    #[test]
    fn bc5_array_component_mapping_swizzles_cleanly() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let mut desc = described(0, 64, 64);
        desc.format = 83; // DXGI_FORMAT_BC5_UNORM
        desc.depth_or_array_size = 4;
        let tex = HostTexture::make(host, &desc, 0).expect("BC5_UNORM 2DArray texture");
        // Default RGBA (0x1688): identity swizzle on 4-slice Texture2DArray.
        let id_srv = [83, 5, 0x1688, 0, 0, 1, 0, 4, 0, 0];
        let id_view = texture_view(&tex, Some(&id_srv)).expect("BC5 identity 2DArray view");
        assert_eq!(id_view.view.pixelFormat(), MTLPixelFormat::BC5_RGUnorm);
        assert_eq!(id_view.view.textureType(), MTLTextureType::Type2DArray);
        assert_eq!(id_view.view.arrayLength(), 4);
        // Custom swizzle: R, G, FORCE_VALUE_1 (5), FORCE_VALUE_1 (5) -> 0x1b48.
        let sw_mapping = (1 << 3) | (5 << 6) | (5 << 9) | (1 << 12);
        assert_eq!(sw_mapping, 0x1b48);
        let sw_srv = [83, 5, sw_mapping, 0, 0, 1, 0, 4, 0, 0];
        let sw_view = texture_view(&tex, Some(&sw_srv)).expect("BC5 swizzled 2DArray view");
        assert_eq!(sw_view.view.pixelFormat(), MTLPixelFormat::BC5_RGUnorm);
        assert_eq!(sw_view.view.textureType(), MTLTextureType::Type2DArray);
        assert_eq!(sw_view.view.swizzle().red, MTLTextureSwizzle::Red);
        assert_eq!(sw_view.view.swizzle().green, MTLTextureSwizzle::Green);
        assert_eq!(sw_view.view.swizzle().blue, MTLTextureSwizzle::One);
        assert_eq!(sw_view.view.swizzle().alpha, MTLTextureSwizzle::One);
    }
}

/// The "Metal view table census" line: what a table indexed by view would
/// hold and change, measured on the current path (cheap counters only).
pub(crate) mod view_census {
    use std::collections::HashSet;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Per frame: changed slots by what their record is (table entry,
    /// constant whole, placed whole, null), and distinct table entries and
    /// placed views among them.
    struct Frame {
        frame: u32,
        by_kind: [u64; 4],
        entries: HashSet<u32>,
        placed: HashSet<u64>,
    }
    static NOW: Mutex<Option<Frame>> = Mutex::new(None);
    /// The last whole frame's figures, and their maxima so far.
    static LAST: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static MAX: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

    pub(crate) fn changed(key: u64, frame: u32) {
        let mut now = NOW.lock().unwrap_or_else(|e| e.into_inner());
        if now.as_ref().is_none_or(|f| f.frame != frame) {
            if let Some(f) = now.take() {
                let v = [
                    f.by_kind[0],
                    f.by_kind[1],
                    f.by_kind[2],
                    f.by_kind[3],
                    f.entries.len() as u64,
                    f.placed.len() as u64,
                ];
                for (i, x) in v.into_iter().enumerate() {
                    LAST[i].store(x, Relaxed);
                    MAX[i].fetch_max(x, Relaxed);
                }
            }
            *now = Some(Frame {
                frame,
                by_kind: [0; 4],
                entries: HashSet::new(),
                placed: HashSet::new(),
            });
        }
        let Some(f) = now.as_mut() else { return };
        if key == 0 {
            f.by_kind[3] += 1;
            return;
        }
        match key >> 62 {
            0 => {
                f.by_kind[0] += 1;
                f.entries.insert(key as u32);
            }
            1 => f.by_kind[1] += 1,
            _ => {
                f.by_kind[2] += 1;
                f.placed.insert(key);
            }
        }
    }

    pub(crate) fn line() {
        use crate::descriptor::{CREATED, FREED, NAMED_AS, view_table_census};
        static BEFORE: Mutex<Option<(u64, [u64; 9])>> = Mutex::new(None);
        let frames = super::super::stats::C.frames.load(Relaxed);
        let now = [
            CREATED[0].load(Relaxed),
            CREATED[1].load(Relaxed),
            CREATED[2].load(Relaxed),
            CREATED[3].load(Relaxed),
            CREATED[4].load(Relaxed),
            NAMED_AS[0].load(Relaxed),
            NAMED_AS[1].load(Relaxed),
            NAMED_AS[2].load(Relaxed),
            FREED.load(Relaxed),
        ];
        let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
        let (f0, b) = before.unwrap_or((frames, now));
        *before = Some((frames, now));
        let per = |i: usize| (now[i] - b[i]) / (frames - f0).max(1);
        let (alive, free, shapes) = view_table_census();
        let (buffers, buffer_bytes) = super::super::textures::buffers_alive();
        let t = super::super::textures::textures_by_size();
        let l = |i: usize| LAST[i].load(Relaxed);
        let m = |i: usize| MAX[i].load(Relaxed);
        tracing::info!(
            frame = frames,
            made_cbv_a_frame = per(0),
            made_srv_a_frame = per(1),
            made_uav_a_frame = per(2),
            made_sampler_a_frame = per(3),
            made_placed_a_frame = per(4),
            as_entry_a_frame = per(5),
            as_constant_a_frame = per(6),
            as_placed_a_frame = per(7),
            entries_freed_a_frame = per(8),
            entries_alive = alive,
            entries_free = free,
            placed_shapes = shapes,
            changed_entry = l(0),
            changed_constant = l(1),
            changed_placed = l(2),
            changed_null = l(3),
            distinct_entries = l(4),
            distinct_placed = l(5),
            distinct_entries_max = m(4),
            distinct_placed_max = m(5),
            textures_64 = t[0],
            textures_256 = t[1],
            textures_1024 = t[2],
            textures_more = t[3],
            textures_made = t[4],
            textures_refused = super::super::textures::refused(),
            texture_live_mb = super::super::textures::LIVE_BYTES.load(Relaxed) >> 20,
            texture_budget_mb = super::super::textures::BUDGET_BYTES.load(Relaxed) >> 20,
            buffers_alive = buffers,
            buffer_mb = buffer_bytes >> 20,
            kept_buffers = super::super::buffers::kept_count(),
            residency_all_views = t[4] + super::super::buffers::kept_count(),
            "Metal view table census (a frame: averages since the line before; changed_*: the last whole frame)"
        );
    }
}

/// The working-set bound (`super::budget`): first always prunes dead pieces
/// with zero live slots (unpinning their arena slabs via `arena::unpin_resident`
/// and compacting bloated `piece.slots` lists), then when the device's allocated
/// size is past the working-set bound, lets go of pieces no draw has bound lately,
/// least recently used first. Called every 30 frames from `stats::frame`.
pub(crate) fn trim_pieces(host: &Host, now: u32) {
    let mirrors: Vec<Arc<Mirror>> = MIRRORS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .flat_map(|m| m.values().cloned())
        .collect();
    let (mut dead_n, mut dead_bytes, mut compacted) = (0u64, 0u64, 0u64);
    for mirror in &mirrors {
        if let Ok(mut slots) = mirror.slots.try_lock() {
            let (n, b, c) = mirror.prune_dead_pieces(&mut slots, now, 16);
            dead_n += n;
            dead_bytes += b;
            compacted += c;
        }
    }
    if dead_n != 0 || compacted != 0 {
        tracing::info!(
            frame = now,
            dead_pieces_pruned = dead_n,
            dead_pieces_mb = dead_bytes >> 20,
            stale_slot_refs_compacted = compacted,
            "pruned unreferenced heap mirror pieces and compacted slot lists"
        );
    }
    let allocated = host.device.currentAllocatedSize() as u64;
    let recommended = host.device.recommendedMaxWorkingSetSize();
    let excess = super::budget::excess(allocated, recommended);
    if excess == 0 {
        return;
    }
    let emergency = recommended != 0 && allocated >= recommended / 100 * 75;
    super::budget::OVER.fetch_add(1, Relaxed);
    // Every eligible piece of every mirror, as the policy sees them (using real
    // `last_use_frame`, never the blanket `still_kept` walk frame). Protect
    // pieces referenced by persistent bindless slots (`< first_transient`)
    // unless truly in >= 75% OOM emergency, since bindless draws do not bump
    // `piece.last_use_frame`.
    let mut entries = Vec::new();
    for (m, mirror) in mirrors.iter().enumerate() {
        let Ok(slots) = mirror.slots.try_lock() else {
            continue;
        };
        let first_transient = mirror.transient.get().copied().flatten();
        for (id, piece) in slots.pieces.iter().enumerate() {
            if let Some(p) = piece {
                if !emergency
                    && let Some(ft) = first_transient
                    && p.slots.iter().any(|&s| {
                        s < ft && slots.piece.get(s as usize).copied() == Some(id as u32 + 1)
                    })
                {
                    continue;
                }
                entries.push(super::budget::Entry {
                    id: (m as u64) << 32 | id as u64,
                    bytes: (p.end - p.start) as u64,
                    frame: p.last_use_frame,
                });
            }
        }
    }
    let chosen = super::budget::choose(&entries, excess, now, super::budget::idle_frames());
    for (m, mirror) in mirrors.iter().enumerate() {
        let ids: Vec<u32> = chosen
            .iter()
            .filter(|&&c| (c >> 32) as usize == m)
            .map(|&c| c as u32)
            .collect();
        if ids.is_empty() {
            continue;
        }
        let Ok(mut slots) = mirror.slots.try_lock() else {
            continue;
        };
        for id in ids {
            mirror.let_go(&mut slots, host, id);
        }
    }
}

impl Mirror {
    /// Drops pieces with zero live heap slots pointing into them (after a short
    /// idle grace window so transient ring pieces reused every frame don't churn),
    /// unpins their arena slabs via `arena::unpin_resident`, and compacts bloated
    /// `piece.slots` vectors on surviving pieces.
    /// Returns `(pruned_pieces, pruned_bytes, compacted_slots)`.
    fn prune_dead_pieces(
        &self,
        slots: &mut Slots,
        now: u32,
        min_idle_frames: u32,
    ) -> (u64, u64, u64) {
        if self.samplers || slots.pieces.is_empty() {
            return (0, 0, 0);
        }
        let mut live_counts = vec![0u32; slots.pieces.len()];
        for &p in &slots.piece {
            if let Some(id) = p.checked_sub(1)
                && let Some(c) = live_counts.get_mut(id as usize)
            {
                *c = c.saturating_add(1);
            }
        }
        let mut pruned = 0u64;
        let mut pruned_bytes = 0u64;
        let mut compacted = 0u64;
        for id in 0..slots.pieces.len() {
            let live = live_counts[id];
            if live == 0 {
                let is_idle = slots.pieces[id].as_ref().is_some_and(|p| {
                    let age = now.wrapping_sub(p.last_use_frame);
                    age >= min_idle_frames && age < u32::MAX / 2
                });
                if is_idle && let Some(mut piece) = slots.pieces[id].take() {
                    let id_u32 = id as u32;
                    slots.stamp.leave(id_u32);
                    if slots.by_start.get(&piece.start) == Some(&id_u32) {
                        slots.by_start.remove(&piece.start);
                    }
                    if slots.last_piece == Some(id_u32) {
                        slots.last_piece = None;
                    }
                    if !piece.arena_resident {
                        slots.changes += 1;
                    }
                    pruned += 1;
                    pruned_bytes += (piece.end - piece.start) as u64;
                    piece.unpin();
                    piece.slots.clear();
                    piece.slots.shrink_to_fit();
                    super::exec::let_go_later(piece);
                }
            } else if let Some(piece) = slots.pieces[id].as_mut()
                && piece.slots.len() > (live as usize * 4).max(256)
            {
                let before = piece.slots.len();
                let expected = id as u32 + 1;
                let slot_piece = &slots.piece;
                piece
                    .slots
                    .retain(|&s| slot_piece.get(s as usize).copied() == Some(expected));
                piece.slots.sort_unstable();
                piece.slots.dedup();
                if piece.slots.capacity() > piece.slots.len() * 4 + 256 {
                    piece.slots.shrink_to_fit();
                }
                compacted += before.saturating_sub(piece.slots.len()) as u64;
            }
        }
        (pruned, pruned_bytes, compacted)
    }

    /// Lets piece `id` go: its slots read null and are looked at again when read
    /// (as when its memory goes), its buffer released once the GPU is past it.
    fn let_go(&self, slots: &mut Slots, host: &Host, id: u32) {
        let null = nulls(host).map_or([0; 3], |n| n.view());
        let Some(mut piece) = slots.pieces[id as usize].take() else {
            return;
        };
        slots.stamp.leave(id);
        for &slot in &piece.slots {
            if slots.piece[slot as usize] == id + 1 {
                self.write(slot, null);
                self.write_stride(slot, 0);
                slots.piece[slot as usize] = 0;
                slots.keys[slot as usize] = u64::MAX;
                slots.recheck.push(slot);
                bury(slots.unkeep(slot));
            }
        }
        if slots.by_start.get(&piece.start) == Some(&id) {
            slots.by_start.remove(&piece.start);
        }
        if slots.last_piece == Some(id) {
            slots.last_piece = None;
        }
        if !piece.arena_resident {
            slots.changes += 1;
        }
        piece.unpin();
        piece.slots.clear();
        piece.slots.shrink_to_fit();
        super::budget::RELEASED.fetch_add(1, Relaxed);
        super::budget::RELEASED_BYTES.fetch_add((piece.end - piece.start) as u64, Relaxed);
        super::exec::let_go_later(piece);
    }
}

/// Proactive `cardmem`-driven LRU texture eviction: when `MTLDevice::currentAllocatedSize()`
/// exceeds `figures.target()` (even if title-filled texture bytes are still below the static
/// `XH_GPU_HEAP_TEXTURE_MB`), shed cold non-bindless textures across descriptor heap mirrors
/// so unified RAM stays under the GPU working-set target.
pub(crate) fn evict_textures_under_pressure(
    host: &Host,
    frame: u32,
    figures: super::budget::Figures,
) -> u64 {
    let excess = figures.excess_over_target();
    if excess == 0 || !heap_textures_on() || textures::by_use() {
        return 0;
    }
    let (done, ..) = super::exec::in_flight::snapshot();
    drain_graveyard(done, u64::from(frame));
    super::textures::sweep_placed(frame);

    let mirrors: Vec<Arc<Mirror>> = MIRRORS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .flat_map(|m| m.values().cloned())
        .collect();
    let mut remaining = excess;
    let mut total_freed = 0u64;
    for mirror in &mirrors {
        if mirror.samplers || remaining == 0 {
            continue;
        }
        let Ok(mut slots) = mirror.slots.try_lock() else {
            continue;
        };
        let freed =
            mirror.evict_lru_textures_target(&mut slots, host, frame, remaining, figures.target());
        if freed != 0 {
            total_freed = total_freed.saturating_add(freed);
            remaining = remaining.saturating_sub(freed);
        }
    }
    if total_freed != 0 {
        super::budget::PRESSURE_EVICTED.fetch_add(1, Relaxed);
        super::budget::PRESSURE_EVICTED_BYTES.fetch_add(total_freed, Relaxed);
        tracing::info!(
            frame,
            freed_mb = total_freed >> 20,
            used_mb = figures.used >> 20,
            target_mb = figures.target() >> 20,
            budget_mb = figures.budget >> 20,
            "cardmem pressure evicted cold textures to hold GPU working-set target"
        );
    }
    total_freed
}

/// Queues idle `host_only` Metal textures that are NOT referenced by any active
/// or persistent descriptor heap slot for `MTLPurgeableState::Empty` physical RAM
/// reclamation. Also unkeeps stale transient-only `host_only` slots (`>= first_transient`,
/// idle >= scaled `XH_GPU_HOST_TEXTURE_IDLE`) so unused transient targets/UAVs can be purged
/// and transparently restored if bound again later.
pub(crate) fn purge_idle_host_textures(frame: u32, pressure: super::budget::Pressure) {
    let idle = super::budget::scaled_idle_frames(super::textures::host_idle_frames(), pressure);
    if idle == 0 {
        return;
    }
    let mirrors: Vec<Arc<Mirror>> = MIRRORS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .flat_map(|m| m.values().cloned())
        .collect();
    let null = super::host().and_then(nulls).map_or([0; 3], |n| n.view());
    let mut protected = std::collections::HashSet::new();
    let mut unkept_transient = 0u64;
    for mirror in &mirrors {
        if mirror.samplers {
            continue;
        }
        // Runs once every 30 frames (~every 5-10 s); take the lock directly so
        // async GPU encoding on the worker thread doesn't starve purge sweeps.
        let mut slots = mirror.slots.lock().unwrap_or_else(|e| e.into_inner());
        let first_transient = mirror.transient.get().copied().flatten();
        let mut stale_transient = Vec::new();
        for (&key, held) in &slots.by_texture {
            let t = &held.texture;
            if !t.host_only {
                continue;
            }
            let transient_only = first_transient
                .is_some_and(|ft| !held.slots.is_empty() && held.slots.iter().all(|&s| s >= ft));
            let last = t.last_activity_frame();
            let age = frame.wrapping_sub(last);
            let can_unkeep = transient_only
                && !t.is_alias()
                && t.made().is_some()
                && t.allocated_bytes() >= (256 << 10)
                && last != 0
                && age >= idle
                && age < u32::MAX / 2;
            if can_unkeep {
                stale_transient.push(key);
            } else {
                protected.insert(key);
                if let Some(src_key) = t.source_key() {
                    protected.insert(src_key);
                }
            }
        }
        if !stale_transient.is_empty() {
            unkept_transient += stale_transient.len() as u64;
            for key in stale_transient {
                let Some(held) = slots.by_texture.get(&key) else {
                    continue;
                };
                let slot_list: Vec<u32> = held.slots.iter().copied().collect();
                for slot_idx in slot_list {
                    if matches!(slots.kept.get(&slot_idx), Some(Kept::Texture { texture, .. }) if Arc::as_ptr(texture) as usize == key)
                    {
                        let was = slots.unkeep(slot_idx);
                        bury(was);
                        mirror.write(slot_idx, null);
                        slots.keys[slot_idx as usize] = u64::MAX;
                    }
                }
                slots.by_texture.remove(&key);
            }
            slots.changes += 1;
        }
    }
    let queued = super::textures::queue_idle_host_purges(frame, &protected, idle);
    if unkept_transient != 0 || queued != 0 {
        tracing::info!(
            frame,
            ?pressure,
            idle,
            protected = protected.len(),
            unkept_transient,
            queued,
            "host_only idle texture purge sweep"
        );
    }
}

/// Bytes of the mirrors' own Metal buffers (entries and strides), for the census.
pub(crate) fn mirror_buffer_bytes() -> u64 {
    let mirrors = MIRRORS.lock().unwrap_or_else(|e| e.into_inner());
    mirrors
        .iter()
        .flat_map(|m| m.values())
        .map(|m| (m.buffer.length() + m.strides.as_ref().map_or(0, |s| s.length())) as u64)
        .sum()
}
