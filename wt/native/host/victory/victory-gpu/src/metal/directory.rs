//! The memory directory of programs that read title memory by address
//! (`victory_shader::emit::SLOT_MEMORY`): the title's own ray tracers walk
//! its acceleration structures by 40-bit address.
//!
//! On, with `XH_GPU_EMPTY_BVH=real` (the default stays the empty directory
//! of `super::ambient`; `XH_GPU_EMPTY_BVH=0` still refuses those programs).
//!
//! The translated program reads, for the 64 KiB page of each address, a
//! directory entry of two dwords (copy number `n`, byte offset of the page
//! in that copy) and then the raw view at view-heap slot
//! `USER_MEMORY_BASE + n`. Here:
//!
//! - a "copy" is no copy: a no-copy Metal buffer over the title's memory
//!   itself, of 2 MiB where the memory around allows it (else 64 KiB), made
//!   when a program first touched the page;
//! - the views are entries in a tail of every view heap's mirror, after the
//!   title's own entries (`heaps::Mirror::tail`): `USER_MEMORY_BASE` is the
//!   first tail slot (the null entry, reads zeros), copy `n` at `+ n`;
//! - which pages are needed is learnt as the Windows backend learns it
//!   (`crate::memory`): an access to a page without a copy reads zeros and
//!   writes its page number into the fault buffer (`SLOT_FAULTS`); the host
//!   reads that buffer at the next bind of such a program (at most once a
//!   frame) and maps those pages for the dispatches to come. A structure's
//!   pages therefore read as misses for the first frame it is walked in.
//!
//! Limits: the directory is `MEMORY_PAGES` (2^22) entries of 8 bytes, 32
//! MiB, for 256 GiB of addresses from `first_page` (`USER_MEMORY_PAGE0`).
//! The views are reached through the bindless heap (no argument-table
//! limit). What costs is what is wired: a piece is a no-copy buffer on the
//! queue's residency set, so its pages can be neither compressed nor paged
//! (runs wa1/wa2: 2.0-2.7 GB wired, the memory guard). So ([`Ledger`]):
//! - `XH_GPU_BVH_WIRED_MB` (default 1024) bounds the bytes of all pieces;
//!   when it is met the least recently used pieces that nothing holds go
//!   (down to 7/8 of it). A tracer's fault piece that cannot fit is not
//!   made (its pages read zeros: a ray misses; `budget_refused`). A
//!   builder's piece is never refused: it is made over the bound
//!   (`over_budget`, said once a second with what is held), since a store
//!   dropped or an input read as zeros corrupts a structure, and the title's
//!   CPU reads some of them back (run wa3: 1,730 refusals, then a title
//!   access violation);
//! - a builder's destinations and inputs (root UAVs, root SRVs, addresses
//!   in root constants) are held from the bind until the command buffer
//!   that holds the dispatch completes (the next commit's number against
//!   `exec::in_flight::done_through`, and the encoder's in-flight set for
//!   one committed later), not for a count of frames (wa3: 16-frame pins
//!   held every piece of the world-load burst), then are ordinary pieces;
//!   a finished structure the tracers walk stays by use;
//! - a destination whose title buffer the backend does not know (the
//!   builder's own sub-allocations) starts at `XH_GPU_BVH_DEST_MB` (default
//!   4) and doubles, to at most 256 MiB, each time a store is dropped past
//!   it: no 256 MiB per destination;
//! - `XH_GPU_BVH_PIECES` (default 4096: wa10 ran at 2,048 with a peak of 1,438
//!   in wa7-wa9; 16,384 made every heap sync dearer, wa9) tail slots, 24 bytes each a view
//!   heap; a mirror's tail is written once whole, then only the slots that
//!   changed since its stamp.
//!
//! Pages are mapped read-only (`MEMORY_READ_ONLY`: a store by address is
//! dropped) except the destinations of the builder stages let run by
//! `XH_GPU_BVH_BUILD` ([`FAMILIES`], [`Directory::given`]).
//! shortcut: unpinned pieces not made again for `XH_GPU_BVH_REMAP` frames
//! (600) go, and pinned ones whose title buffer was released: memory the
//! title unmaps and maps again under a piece is read through the old pages
//! until then.
//! shortcut: the fault buffer is read while the GPU may still be writing
//! it: a page noted meanwhile is lost or seen twice, both harmless.

use std::collections::{BTreeMap, HashSet};
use std::ptr::NonNull;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};
use victory_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY};

use super::{Buffer, Host, Shared};

/// The title's `XboxBvhBuilder.dll` stages (names from their PDB paths in
/// the captured containers; hashes from run `ru1`), by the family
/// `XH_GPU_BVH_BUILD` names (a comma list; `all` every one, and the three
/// stages of unknown name). Stages of one family feed each other through
/// memory (`crate::pipeline`: a family runs whole or not at all).
pub(crate) const FAMILIES: &[(&str, &[(&str, &str)])] = &[
    (
        "rehydrate",
        &[
            ("4ddd6f9702fab2a7", "DecompressHeader"),
            ("caa78b8ca62bc3d6", "Box16Rehydration"),
            ("28918b7150a7aad5", "Box32Rehydration"),
            ("5e68767498c57eb6", "LeafRehydration"),
        ],
    ),
    (
        "instances",
        &[
            ("190fbf0ebe040169", "LoadInstances"),
            ("35e51bb27a463294", "SplitInstances"),
            ("7bb5b1b91d283a28", "RearrangeBVHs"),
        ],
    ),
    (
        "build",
        &[
            ("f6e47efa50226beb", "LoadTriangles"),
            ("3df629ffc3d0a2a6", "RearrangeTriangles"),
            ("3b90165a77d95cdf", "ResetCounterValues"),
            ("5c09eb42b7a3c362", "CopyCounters"),
            ("f94e5d8bf4e1cf05", "ResetToIndexBuffer"),
            ("6f6a359d1166bb27", "CalculateMortonCodes"),
            ("c85822de2e41cfaa", "CalculateMortonCodes64"),
            ("4b5aedc0e96b0770", "BitonicPreSortCS"),
            ("198f6dfd2b81bcea", "BitonicOuterSortCS"),
            ("9205d2655bf8cc88", "BitonicOuterSort64CS"),
            ("cb9647e77864cb3a", "BitonicInnerSortCS"),
            ("bb55c842c391589f", "RadixReset"),
            ("14394a322f6dd5c2", "RadixCount"),
            ("e63d22c4def9ba6a", "RadixAlloc"),
            ("e95858837a9aa22d", "PrefixSum64"),
            ("f6eb6498409ca974", "PrefixSum256"),
            ("5e19e7c728d956df", "PrefixSum512"),
            ("f28a33a89eaa2caa", "BuildBVHSplits"),
            ("a197f50cd8481541", "BuildBVHSplits64"),
            ("ffd93c8a029ff016", "FindTreelets"),
            ("5552dac6a2b7a1fd", "ConstructBVH4"),
            ("162216b9cfd91aaf", "GetBVHCompactedSize"),
            // (The 64-bit Morton path's other two sorts and the headers'
            // writer: refused in runs sf2 and sh1 as of no family, so the
            // 64-bit sort ran on unsorted keys and ConstructBVH4 built from
            // them: the stages of a build run whole or not at all.)
            ("a63e2dfc25ba3155", "BitonicPreSort64CS"),
            ("894c91654720595f", "BitonicInnerSort64CS"),
            ("3cea4534bbc15632", "InitHeaders"),
            // (Also CopyRaytracingAccelerationStructure: the compacted copy a
            // build is moved to; refused in run sf2, so no built structure was
            // where the title keeps it.)
            ("b0fc38d36f25b863", "CopyAndCompactBVH"),
        ],
    ),
    (
        "refit",
        &[
            ("5279ae36796c31fc", "RefitBVH4"),
            ("5062bc7a48e842f8", "ReloadTriangles"),
            ("c42a31951201f9a0", "CopyForBVHUpdate"),
        ],
    ),
];

/// The family of builder stage `hash` and its name; `None` for one not in
/// [`FAMILIES`].
pub(crate) fn family_of(hash: &str) -> Option<(&'static str, &'static str)> {
    FAMILIES.iter().find_map(|(f, stages)| {
        stages
            .iter()
            .find(|(h, _)| *h == hash)
            .map(|(_, n)| (*f, *n))
    })
}

/// Whether builder stage `hash` may run (`XH_GPU_BVH_BUILD`, only with the
/// directory on).
pub(crate) fn builder_allowed(hash: &str) -> bool {
    static ON: OnceLock<Vec<String>> = OnceLock::new();
    let on = ON.get_or_init(|| {
        std::env::var("XH_GPU_BVH_BUILD")
            .map(|v| {
                v.split(',')
                    .map(|f| f.trim().to_ascii_lowercase())
                    .filter(|f| !f.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    });
    enabled()
        && (on.iter().any(|f| f == "all")
            || family_of(hash).is_some_and(|(f, _)| on.iter().any(|o| o == f)))
}

/// The first extent of a builder destination outside every known title
/// buffer, `XH_GPU_BVH_DEST_MB` (default 4); it doubles on a store dropped
/// past it, to [`DEST_GROW_MAX`]. A destination inside a known title buffer
/// goes to that buffer's end, at most [`DEST_GROW_MAX`].
pub(crate) fn dest_max() -> usize {
    static MB: OnceLock<usize> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("XH_GPU_BVH_DEST_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4usize)
            .max(1)
    }) << 20
}

/// The most a destination is grown to (256 MiB were given to every one in
/// runs wa1/wa2: 2.0-2.7 GB wired).
const DEST_GROW_MAX: usize = 256 << 20;

/// `XH_GPU_BVH_WIRED_MB` (default 1024): the most bytes of title memory
/// wired for ray programs at once.
fn wired_max() -> usize {
    static MB: OnceLock<usize> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("XH_GPU_BVH_WIRED_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1024usize)
            .max(16)
    }) << 20
}

/// `XH_GPU_BVH_LOG=1`.
pub(crate) fn log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_BVH_LOG").is_ok_and(|v| v.trim() == "1"))
}

const PAGE: usize = 64 << 10;
const PIECE: usize = 2 << 20;

/// `XH_GPU_EMPTY_BVH=real`: programs that read title memory by address run
/// over this directory.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_EMPTY_BVH").is_ok_and(|v| v.trim().eq_ignore_ascii_case("real"))
    })
}

/// Tail slots of a view heap's mirror: the null entry and one per piece.
pub(crate) fn tail_slots() -> u32 {
    if enabled() { pieces_max() + 1 } else { 0 }
}

fn pieces_max() -> u32 {
    static MAX: OnceLock<u32> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("XH_GPU_BVH_PIECES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4096)
            .clamp(1, 1 << 16)
    })
}

fn remap_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_BVH_REMAP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(600)
            .max(1)
    })
}

/// A piece of title memory wired for ray programs.
pub(crate) struct Piece<B> {
    at: usize,
    len: usize,
    buffer: B,
    /// The key the in-flight bookkeeping knows it by (`exec::in_flight`:
    /// the buffer object's address): held while an unfinished command
    /// buffer was given it.
    key: usize,
    /// Held until every command buffer up to this number has completed (a
    /// builder destination or input: the next commit after its last bind);
    /// 0 for a tracer's fault piece; `HELD_UNTIL_RELEASED` for a buffer a
    /// dropped store fell in.
    serial: u64,
    /// The frame it was mapped or last bound in (the least recent go first).
    used: u32,
}

/// A piece's `serial`: held until its title buffer is released.
pub(crate) const HELD_UNTIL_RELEASED: u64 = u64::MAX;

/// The bookkeeping of the pieces, without Metal (unit-tested): slots,
/// holds that follow the GPU, the wired budget, least-recently-used
/// eviction, and the log of changed slots a mirror's tail is brought up to.
pub(crate) struct Ledger<B> {
    /// Piece `n` (1-based, its tail slot) at `pieces[n - 1]`.
    pieces: Vec<Option<Piece<B>>>,
    free: Vec<u32>,
    by_start: BTreeMap<usize, u32>,
    slots_max: u32,
    budget: usize,
    wired: usize,
    /// Counts changes of slots; `log` the (generation, slot) of the last
    /// `LOG_MAX` ones.
    generation: u64,
    log: std::collections::VecDeque<(u64, u32)>,
    /// (done, generation) of the last search that found nothing to evict.
    nothing_to_evict: std::cell::Cell<Option<(u64, u64)>>,
    pub(crate) searches_saved: std::cell::Cell<u64>,
}

const LOG_MAX: usize = 1 << 14;

/// Why a piece was not made.
#[derive(Debug, PartialEq)]
pub(crate) enum Refused {
    /// Every slot holds a held piece.
    Slots,
    /// The held pieces leave no room under the budget.
    Budget,
}

/// What [`Ledger::room`] found.
#[derive(Debug, PartialEq)]
pub(crate) struct Room {
    /// To evict first (least recently used, not held).
    pub(crate) victims: Vec<u32>,
    /// The piece goes over the budget (only when it must be made).
    pub(crate) over: bool,
}

impl<B> Ledger<B> {
    pub(crate) fn new(slots_max: u32, budget: usize) -> Self {
        Self {
            pieces: Vec::new(),
            free: Vec::new(),
            by_start: BTreeMap::new(),
            slots_max,
            budget,
            wired: 0,
            generation: 1,
            log: Default::default(),
            nothing_to_evict: Default::default(),
            searches_saved: Default::default(),
        }
    }

    pub(crate) fn live(&self) -> usize {
        self.pieces.len() - self.free.len()
    }

    pub(crate) fn wired(&self) -> usize {
        self.wired
    }

    fn slots(&self) -> impl Iterator<Item = (u32, &Piece<B>)> {
        self.pieces
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.as_ref().map(|p| (i as u32 + 1, p)))
    }

    /// The pieces `held` says may not go, and their bytes.
    pub(crate) fn held(&self, held: &dyn Fn(&Piece<B>) -> bool) -> (usize, usize) {
        self.slots()
            .filter(|(_, p)| held(p))
            .fold((0, 0), |(n, b), (_, p)| (n + 1, b + p.len))
    }

    fn changed(&mut self, n: u32) {
        self.generation += 1;
        if self.log.len() >= LOG_MAX {
            self.log.pop_front();
        }
        self.log.push_back((self.generation, n));
    }

    /// The pieces to evict so that one of `len` bytes fits (least recently
    /// used of those `held` lets go first; when eviction is needed, down to
    /// 7/8 of the budget, so the search is not made for every piece of a
    /// burst). `must`: a builder's piece, made over the budget rather than
    /// refused (its stores and the title's reads of them are not to be
    /// lost); otherwise refused.
    /// `done`: the command buffers completed (a search that found nothing
    /// to evict is not made again until it or the pieces change).
    pub(crate) fn room(
        &self,
        len: usize,
        must: bool,
        done: u64,
        held: &dyn Fn(&Piece<B>) -> bool,
    ) -> Result<Room, Refused> {
        let need_slot = self.free.is_empty() && self.pieces.len() as u32 >= self.slots_max;
        if !need_slot && self.wired + len <= self.budget {
            return Ok(Room {
                victims: Vec::new(),
                over: false,
            });
        }
        if !need_slot && self.nothing_to_evict.get() == Some((done, self.generation)) {
            self.searches_saved.set(self.searches_saved.get() + 1);
            return if must {
                Ok(Room {
                    victims: Vec::new(),
                    over: true,
                })
            } else {
                Err(Refused::Budget)
            };
        }
        let target = self.budget - self.budget / 8;
        let mut old: Vec<(u32, u32, usize)> = self
            .slots()
            .filter(|(_, p)| !held(p))
            .map(|(n, p)| (p.used, n, p.len))
            .collect();
        old.sort_unstable();
        let (mut victims, mut wired) = (Vec::new(), self.wired);
        for (_, n, l) in old {
            if wired + len <= target && !(need_slot && victims.is_empty()) {
                break;
            }
            victims.push(n);
            wired -= l;
        }
        if victims.is_empty() {
            self.nothing_to_evict.set(Some((done, self.generation)));
        }
        if need_slot && victims.is_empty() {
            return Err(Refused::Slots);
        }
        let over = wired + len > self.budget;
        if over && !must {
            return Err(Refused::Budget);
        }
        Ok(Room { victims, over })
    }

    /// A piece over `[at, at + len)` in a slot (after [`Ledger::room`]'s
    /// victims were removed): its slot.
    pub(crate) fn insert(
        &mut self,
        at: usize,
        len: usize,
        buffer: B,
        key: usize,
        serial: u64,
        frame: u32,
    ) -> u32 {
        let n = self.free.pop().unwrap_or_else(|| {
            self.pieces.push(None);
            self.pieces.len() as u32
        });
        self.pieces[n as usize - 1] = Some(Piece {
            at,
            len,
            buffer,
            key,
            serial,
            used: frame,
        });
        self.by_start.insert(at, n);
        self.wired += len;
        self.changed(n);
        n
    }

    pub(crate) fn remove(&mut self, n: u32) -> Option<Piece<B>> {
        let piece = self.pieces.get_mut((n as usize).checked_sub(1)?)?.take()?;
        self.by_start.remove(&piece.at);
        self.wired -= piece.len;
        self.free.push(n);
        self.changed(n);
        Some(piece)
    }

    /// The pieces that overlap `[at, end)`.
    pub(crate) fn overlapping(&self, at: usize, end: usize) -> Vec<u32> {
        self.by_start
            .range(at.saturating_sub(1 << 30)..end)
            .filter(|(_, n)| {
                self.pieces[**n as usize - 1]
                    .as_ref()
                    .is_some_and(|p| p.at + p.len > at)
            })
            .map(|(_, n)| *n)
            .collect()
    }

    /// The pieces over `[at, end)` held until command buffer `serial` has
    /// completed (never shortened) and used in `frame`; their keys.
    pub(crate) fn hold(&mut self, at: usize, end: usize, serial: u64, frame: u32) -> Vec<usize> {
        let mut keys = Vec::new();
        for n in self.overlapping(at, end) {
            if let Some(p) = self.pieces[n as usize - 1].as_mut() {
                p.serial = p.serial.max(serial);
                p.used = frame;
                keys.push(p.key);
            }
        }
        keys
    }

    /// The slots changed after generation `since`; `None`: more than the
    /// log holds (write the tail whole).
    pub(crate) fn changed_since(&self, since: u64) -> Option<Vec<u32>> {
        if since == self.generation {
            return Some(Vec::new());
        }
        if since == 0 || self.log.front().is_none_or(|(g, _)| *g > since + 1) {
            return None;
        }
        let mut slots: Vec<u32> = self
            .log
            .iter()
            .filter(|(g, _)| *g > since)
            .map(|(_, n)| *n)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        Some(slots)
    }

    pub(crate) fn get(&self, n: u32) -> Option<&Piece<B>> {
        self.pieces.get((n as usize).checked_sub(1)?)?.as_ref()
    }
}

/// Whether piece `p` may not be evicted: a held pool, a builder piece whose
/// command buffers have not all completed (`done`: every command buffer up
/// to this number has), or one an unfinished command buffer was given
/// (`holds`, for a command buffer committed after the number was taken).
fn held_by<B>(p: &Piece<B>, done: u64, holds: &dyn Fn(usize) -> bool) -> bool {
    p.serial > done || (p.serial != 0 && holds(p.key))
}

/// How a builder stage was given an address.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Given {
    Uav(u32),
    Srv(u32),
    /// Root parameter, word.
    Constants(u32, u32),
}

impl Given {
    fn kind_name(self) -> &'static str {
        match self {
            Self::Uav(_) => "root UAV",
            Self::Srv(_) => "root SRV",
            Self::Constants(..) => "root constants",
        }
    }

    fn slot(self) -> u32 {
        match self {
            Self::Uav(s) | Self::Srv(s) => s,
            Self::Constants(p, w) => p << 16 | w,
        }
    }
}

/// A dumped frame: a tracer `hash` was given the structure at `address`:
/// its header, and whether a recorded build made it.
pub(crate) fn note_tracer(hash: &str, address: u64, frame: u32) {
    let mut header = [0u8; 64];
    let read = address != 0 && crate::null::read_into(address as *const u8, &mut header);
    let w = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
    let recorded = BUILDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .find(address as usize);
    tracing::warn!(
        frame,
        hash,
        structure = format_args!("{address:#x}"),
        read,
        valid = read && structure_size(&header).is_some(),
        size_64b = w(4),
        num_elements = w(12),
        recorded = %recorded.map_or("no recorded build".to_owned(), |(s, e, k)| format!("{k:?} {s:#x}+{:#x}", e - s)),
        "XH_GPU_DUMP: a ray tracer's structure"
    );
}

/// What a recorded range of a build is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildRange {
    /// The structure written (`DestAccelerationStructureData`, of the size
    /// the builder's own prebuild information gives).
    Dest = 0,
    /// The build's scratch (`ScratchAccelerationStructureData`).
    Scratch = 1,
    /// A structure read (an update's source, a copy's source).
    Source = 2,
    /// A post-build information destination (compacted size and the like:
    /// the title's CPU reads it back).
    Postbuild = 3,
}

impl BuildRange {
    fn from_u32(k: u32) -> Option<Self> {
        Some(match k {
            0 => Self::Dest,
            1 => Self::Scratch,
            2 => Self::Source,
            3 => Self::Postbuild,
            _ => return None,
        })
    }

    pub(crate) fn writes(self) -> bool {
        self != Self::Source
    }
}

/// The ranges the title gave the structure builder (`XboxBvhBuilder.dll`'s
/// build, rehydrate, copy and post-build calls, recorded by the host's hook
/// on those exports before the builder runs): the only memory a builder
/// stage may write. A range recorded over an older one replaces it (the
/// memory was given to another build).
#[derive(Default)]
pub(crate) struct Builds {
    ranges: BTreeMap<usize, (usize, BuildRange, u64)>,
    order: std::collections::VecDeque<(usize, u64)>,
    /// The last `HISTORY` records (start, end, kind, number), replaced ones
    /// included, for a fault's report.
    history: std::collections::VecDeque<(usize, usize, BuildRange, u64)>,
    seq: u64,
    /// The live structures: every build destination, by first byte, without
    /// a count limit; gone only when another destination overlaps it (a
    /// rebuild there) or the memory service replaces its mapping. Scratch,
    /// inputs and post-build records never take one away (wa20: 145 live
    /// ranges for 400 structures, the rest refused to the tracers).
    structures: BTreeMap<usize, usize>,
    /// Map entries visited by overlap searches (for the work-bound test).
    pub(crate) steps: std::cell::Cell<u64>,
}

/// The starts of the entries of `map` (non-overlapping ranges by first
/// byte, `end_of` their end) that overlap `[at, end)`: the one that begins
/// before `at`, and those that begin inside: O(log n + found), where a scan
/// from the map's start was O(n) per record (wa21: the first world frame
/// never ended once the structures map had no count limit).
fn overlapping<V>(
    map: &BTreeMap<usize, V>,
    at: usize,
    end: usize,
    end_of: impl Fn(&V) -> usize,
    steps: &std::cell::Cell<u64>,
) -> Vec<usize> {
    let mut found = Vec::new();
    if let Some((&s, v)) = map.range(..at).next_back() {
        steps.set(steps.get() + 1);
        if end_of(v) > at {
            found.push(s);
        }
    }
    for (&s, _) in map.range(at..end) {
        steps.set(steps.get() + 1);
        found.push(s);
    }
    found
}

const HISTORY: usize = 4096;

const BUILDS_MAX: usize = 1 << 16;

impl Builds {
    pub(crate) fn record(&mut self, at: usize, len: usize, kind: BuildRange) {
        if at == 0 || len == 0 {
            return;
        }
        let (mut at, mut end) = (at, at.saturating_add(len));
        let old: Vec<(usize, usize, BuildRange)> =
            overlapping(&self.ranges, at, end, |v| v.0, &self.steps)
                .into_iter()
                .map(|s| {
                    let (e, k, _) = self.ranges[&s];
                    (s, e, k)
                })
                .collect();
        if kind == BuildRange::Source {
            // An input never takes a writer's range away (its memory is mapped
            // through that one); overlapping inputs (a vertex buffer many
            // builds share) merge.
            if old.iter().any(|(_, _, k)| k.writes()) {
                return;
            }
            for (s, e, _) in &old {
                at = at.min(*s);
                end = end.max(*e);
            }
        }
        for (s, _, _) in &old {
            self.ranges.remove(s);
        }
        if kind == BuildRange::Dest {
            let over = overlapping(&self.structures, at, end, |e| *e, &self.steps);
            for s in over {
                self.structures.remove(&s);
            }
            self.structures.insert(at, end);
        }
        self.seq += 1;
        self.ranges.insert(at, (end, kind, self.seq));
        self.order.push_back((at, self.seq));
        if self.history.len() >= HISTORY {
            self.history.pop_front();
        }
        self.history.push_back((at, end, kind, self.seq));
        while self.order.len() > BUILDS_MAX {
            if let Some((s, seq)) = self.order.pop_front()
                && self.ranges.get(&s).is_some_and(|r| r.2 == seq)
            {
                self.ranges.remove(&s);
            }
        }
    }

    /// The recorded range `address` lies in.
    pub(crate) fn find(&self, address: usize) -> Option<(usize, usize, BuildRange)> {
        let (&s, &(e, k, _)) = self.ranges.range(..=address).next_back()?;
        (address < e).then_some((s, e, k))
    }

    pub(crate) fn len(&self) -> usize {
        self.ranges.len()
    }

    /// The live structure `address` lies in.
    pub(crate) fn structure(&self, address: usize) -> Option<(usize, usize)> {
        let (&s, &e) = self.structures.range(..=address).next_back()?;
        (address < e).then_some((s, e))
    }

    pub(crate) fn structures(&self) -> usize {
        self.structures.len()
    }

    /// The memory of `[at, end)` was replaced: the structures there are gone.
    pub(crate) fn released(&mut self, at: usize, end: usize) {
        let over = overlapping(&self.structures, at, end, |e| *e, &self.steps);
        for s in over {
            self.structures.remove(&s);
        }
    }

    /// The recorded ranges (live or in the history) that touch `[at, end)`,
    /// newest first.
    pub(crate) fn covering(&self, at: usize, end: usize) -> Vec<(usize, usize, BuildRange, u64)> {
        let mut found: Vec<_> = self
            .history
            .iter()
            .rev()
            .filter(|(s, e, _, _)| *s < end && *e > at)
            .copied()
            .collect();
        found.truncate(8);
        found
    }
}

static BUILDS: Mutex<Builds> = Mutex::new(Builds {
    ranges: BTreeMap::new(),
    order: std::collections::VecDeque::new(),
    history: std::collections::VecDeque::new(),
    seq: 0,
    structures: BTreeMap::new(),
    steps: std::cell::Cell::new(0),
});
pub(crate) static BUILDS_RECORDED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static REFAULTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static RECORDED_FAULTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static SRV_MAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static UNRECORDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `XH_GPU_BVH_STRUCTURE_FAULTS=1`: a tracer's fault page inside a recorded
/// build or live structure is mapped, and structure pieces never age out
/// (24baf694, c68ff177). Off by default: with it, runs wa20-wa25 were darker
/// and slower than the main line (1b81fdc) and no shadow ray hit; it stays
/// off until the offline harness shows hits (RT-STATE).
pub(crate) fn structure_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_BVH_STRUCTURE_FAULTS").is_ok_and(|v| v.trim() == "1"))
}

/// `XH_GPU_BVH_VALIDATE=1`: the structures tracers are given are walked on
/// the CPU (`super::validate`), once a second, at encoding and again when
/// the tracer's command buffer has completed.
pub(crate) fn validate_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enabled() && std::env::var("XH_GPU_BVH_VALIDATE").is_ok_and(|v| v.trim() == "1")
    })
}

/// The live build ranges and live structures, under one taking of the lock.
fn builds_counts() -> (usize, usize) {
    let builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
    (builds.len(), builds.structures())
}

/// The host's hook on the builder's exports: the title gave a build the
/// range `[at, at + len)` as `kind` (a [`BuildRange`] number).
pub fn record_build(kind: u32, at: u64, len: u64) {
    if let Some(kind) = BuildRange::from_u32(kind) {
        BUILDS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record(at as usize, len as usize, kind);
        BUILDS_RECORDED.fetch_add(1, Relaxed);
    }
}

/// Mappings the memory service replaced or released since the directory
/// last looked (`buffers::replaced`, the service's one listener: it only
/// pushes here, under the service's lock). A piece made over such memory
/// still names the old physical pages, which the title may since have
/// mapped somewhere else for anything at all: a builder writing through it
/// wrote into that (wa7: a float NaN in a CPU pointer). Pieces over a
/// replaced range are evicted before the next bind uses them.
static REPLACED: Mutex<(Vec<(usize, usize)>, bool)> = Mutex::new((Vec::new(), false));
pub(crate) static REMAP_EVICTIONS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// The memory service replaced the mapping of `[at, at + len)`.
pub(crate) fn mapping_replaced(at: usize, len: usize) {
    if !enabled() || len == 0 {
        return;
    }
    let mut r = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
    if r.0.len() >= 1 << 16 {
        r.1 = true;
    } else {
        r.0.push((at, len));
    }
}

/// Whether a 64-bit value read as an address is float data: half-float
/// infinities in its top 16 bits, or a float NaN or infinity in its top 32.
pub fn looks_like_float(v: u64) -> bool {
    let (h16, h32) = ((v >> 48) as u16, (v >> 32) as u32);
    matches!(h16, 0x7c00 | 0xfc00 | 0x7e00 | 0xfe00)
        || matches!(h32, 0x7fc0_0000 | 0xffc0_0000 | 0x7f80_0000 | 0xff80_0000)
}

/// A title access violation at `address` with the guest's registers `gprs`
/// (RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8-R15): if the address is
/// float data, which recorded build ranges (live, or among the last 4,096
/// recorded) cover the memory around each register that holds an address,
/// and where near them a word with the bad value's top half lies (the place
/// the pointer was loaded from).
pub fn float_pointer_note(address: u64, gprs: &[u64; 16]) {
    const NAMES: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    if !enabled() {
        return;
    }
    let bad = gprs
        .iter()
        .copied()
        .chain([address])
        .find(|v| looks_like_float(*v));
    let Some(bad) = bad else { return };
    eprintln!(
        "[xhost] title memory directory: the faulting pointer {bad:#x} is float data; recorded builder ranges near the registers:"
    );
    let Ok(builds) = BUILDS.try_lock() else {
        eprintln!("[xhost]   (the build records are locked)");
        return;
    };
    for (name, &r) in NAMES.iter().zip(gprs) {
        if r < 0x1_0000_0000 || looks_like_float(r) {
            continue;
        }
        for (s, e, kind, seq) in
            builds.covering(r.saturating_sub(0x1000) as usize, r as usize + 0x1000)
        {
            eprintln!(
                "[xhost]   {name}={r:#x}: in {kind:?} range {s:#x}+{:#x} (record #{seq})",
                e - s
            );
        }
        // The words around it that share the bad pointer's top half.
        let mut words = [0u8; 0x400];
        let from = (r as usize).saturating_sub(0x200) & !7;
        if crate::null::read_into(from as *const u8, &mut words) {
            for (i, w) in words.chunks(8).enumerate() {
                let v = u64::from_le_bytes(w.try_into().unwrap());
                if v >> 32 == bad >> 32 {
                    let at = from + i * 8;
                    let cover = builds
                        .covering(at, at + 8)
                        .first()
                        .map_or("no recorded range".to_owned(), |(s, e, k, q)| {
                            format!("{k:?} range {s:#x}+{:#x} (record #{q})", e - s)
                        });
                    eprintln!(
                        "[xhost]   word {v:#x} at {at:#x} ({name}{:+#x}): {cover}",
                        at as i64 - r as i64
                    );
                }
            }
        }
    }
}

/// Page ranges opened for builder writes, each until the command buffer
/// that last used it has completed; then its pages are read-only again
/// (memory a build was given and the title later reuses for anything else
/// is not left writable). Ranges are whole 64 KiB pages and do not overlap
/// (touching ones merge).
#[derive(Default)]
pub(crate) struct Writes {
    open: BTreeMap<usize, (usize, u64)>,
}

impl Writes {
    /// Whether `[at, end)` lies in one open range; its use extended to
    /// command buffer `serial` if so.
    pub(crate) fn extend(&mut self, at: usize, end: usize, serial: u64) -> bool {
        match self.open.range_mut(..=at).next_back() {
            Some((_, (e, s))) if *e >= end => {
                *s = (*s).max(serial);
                true
            }
            _ => false,
        }
    }

    pub(crate) fn insert(&mut self, at: usize, end: usize, serial: u64) {
        let (mut a, mut b, mut s) = (at, end, serial);
        let touching: Vec<usize> = self
            .open
            .range(..=end)
            .filter(|(_, (e, _))| *e >= at)
            .map(|(&k, _)| k)
            .collect();
        for k in touching {
            if let Some((e, t)) = self.open.remove(&k) {
                a = a.min(k);
                b = b.max(e);
                s = s.max(t);
            }
        }
        self.open.insert(a, (b, s));
    }

    /// The ranges whose last command buffer has completed (`done`): taken
    /// out, to be made read-only.
    pub(crate) fn close(&mut self, done: u64) -> Vec<(usize, usize)> {
        let gone: Vec<(usize, usize)> = self
            .open
            .iter()
            .filter(|(_, (_, s))| *s <= done)
            .map(|(&a, &(e, _))| (a, e))
            .collect();
        for (a, _) in &gone {
            self.open.remove(a);
        }
        gone
    }

    /// The ranges that touch `[at, end)` forgotten (their piece went).
    pub(crate) fn forget(&mut self, at: usize, end: usize) {
        let gone: Vec<usize> = self
            .open
            .range(..end)
            .filter(|(_, (e, _))| *e > at)
            .map(|(&k, _)| k)
            .collect();
        for k in gone {
            self.open.remove(&k);
        }
    }

    pub(crate) fn writable(&self, address: usize) -> bool {
        self.open
            .range(..=address)
            .next_back()
            .is_some_and(|(_, (e, _))| address < *e)
    }
}

pub(crate) struct Directory {
    /// `MEMORY_PAGES` entries of (copy | `MEMORY_READ_ONLY`, byte offset).
    pub(crate) entries: Buffer,
    pub(crate) faults: Buffer,
    ledger: Ledger<Buffer>,
    /// Ranges opened for builder writes (merged); a range inside one costs
    /// a lookup and a pin. A range loses its record when a piece in it goes.
    open: Writes,
    /// Runs Metal would not wrap (first byte, length): not asked again
    /// until the next remap (run wa5 asked for the same two many times a
    /// frame).
    metal_refused: HashSet<(usize, usize)>,
    /// Addresses builder stages were given that no recorded build holds:
    /// not opened, said once each (the first 64).
    unrecorded: HashSet<usize>,
    /// Unrecorded addresses by (stage, how given, slot), since the start.
    unrecorded_by: BTreeMap<(&'static str, &'static str, u32), u64>,
    /// `XH_GPU_BVH_VALIDATE`: when the last check was, and the structure to
    /// check again once the command buffer with its tracer has completed.
    validated_at: Option<std::time::Instant>,
    validate_after: Option<(u64, u64)>,
    /// Pieces evicted lately (first byte -> end, frame), for counting re-faults.
    evicted_pages: BTreeMap<usize, (usize, u32)>,
    /// The learnt extent of destinations outside every known title buffer,
    /// by their first byte (doubled on a store dropped past them).
    extents: std::collections::HashMap<usize, usize>,
    /// Pages Metal would not wrap: not tried again until the next remap.
    refused: HashSet<u32>,
    read_in: u32,
    mapped_in: u32,
    said_full: Option<std::time::Instant>,
    budget_refused: u64,
    /// Builder pieces made over the bound, and when that was last said.
    over_budget: u64,
    said_over: Option<std::time::Instant>,
    /// The keys of the pieces the builder stage being bound uses
    /// ([`Directory::take_keys`]: named to its encoder, so the in-flight
    /// bookkeeping holds them until its command buffer completes).
    keys: Vec<usize>,
    /// Sizes of the finished structures found at destinations (header
    /// `size_64b` x 64) by address, and their sum: the title's real need.
    structures: std::collections::HashMap<usize, usize>,
    structure_bytes: usize,
    /// `XH_GPU_BVH_LOG`: totals since the last line, the last structure a
    /// tracer named, when the last line was, the first builder frame.
    noted: u64,
    opened: u64,
    pub(crate) last_structure: u64,
    said_at: Option<std::time::Instant>,
    first_build: Option<u32>,
    evictions: u64,
    pub(crate) tracers: u64,
    pub(crate) tracers_without_structure: u64,
    builds: BTreeMap<&'static str, u64>,
    dropped: u64,
    dropped_page: u32,
    /// Pieces resident for every command buffer (on the queue); pieces
    /// dropped wait `RETIRE` frames in `retired` before they leave it.
    residency: Option<Shared<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLResidencySet>>>,
    retired: Vec<(u32, Vec<Piece<Buffer>>)>,
    residency_dirty: bool,
    frame: u32,
    /// The last builder stages bound and the ranges they were given (for a
    /// dropped store's line and the growth of a destination).
    recent: std::collections::VecDeque<(String, Vec<(usize, usize)>)>,
    said_dropped: u32,
    /// The first 64 KiB page the directory covers (`USER_MEMORY_PAGE0`).
    pub(crate) page0: u32,
    said_outside: u32,
}

const RETIRE: u32 = 8;

/// The most a builder's piece waits for committed command buffers to
/// complete when the bound is met.
const WAIT_MS: u128 = 50;
pub(crate) static WAITED_MICROS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// The last `RING` operations on pieces (what, first byte, length, frame),
/// in plain atomics: [`fault_note`] prints them from a fault's handler
/// without a lock or an allocation.
const RING: usize = 64;
static RING_OPS: [[std::sync::atomic::AtomicU64; 3]; RING] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; RING];
static RING_NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const RING_MADE_FAULT: u64 = 1;
const RING_MADE_BUILDER: u64 = 2;
const RING_EVICTED: u64 = 3;
const RING_RETIRED: u64 = 4;
const RING_REFUSED: u64 = 5;
const RING_METAL_REFUSED: u64 = 6;
const RING_NAMES: [&str; 7] = [
    "?",
    "made (fault)",
    "made (builder)",
    "evicted (pages unlisted)",
    "released by Metal",
    "refused (bound)",
    "Metal would not wrap",
];

fn ring(op: u64, at: usize, len: usize, frame: u32) {
    let i = RING_NEXT.fetch_add(1, Relaxed) % RING;
    RING_OPS[i][0].store(op | u64::from(frame) << 8, Relaxed);
    RING_OPS[i][1].store(at as u64, Relaxed);
    RING_OPS[i][2].store(len as u64, Relaxed);
}

/// For the report of a trap the title's code raised itself (a failed assertion's int3: a
/// resource pointer outside its file's chunks, a heap block's guard word not its address):
/// which recorded build ranges (live, or among the last 4,096 recorded) share a 64 KiB
/// page with what each register points at. A page is opened for builder stores whole
/// ([`Writes`]: "ranges are whole 64 KiB pages"), so title data that shares a page with a
/// destination, a scratch or a post-build record is exposed to a builder stage's stray
/// store for as long as that build's command buffer runs; "INSIDE" is the range itself.
pub fn register_note(gprs: &[u64; 16]) {
    if !enabled() {
        return;
    }
    let Ok(builds) = BUILDS.try_lock() else {
        eprintln!("[xhost] title memory directory: (the build records are locked)");
        return;
    };
    eprintln!(
        "[xhost] title memory directory: recorded builder ranges sharing a 64 KiB page with a register's target ({} recorded so far):",
        BUILDS_RECORDED.load(Relaxed)
    );
    for line in register_lines(&builds, gprs) {
        eprintln!("[xhost]   {line}");
    }
}

/// [`register_note`]'s lines.
pub(crate) fn register_lines(builds: &Builds, gprs: &[u64; 16]) -> Vec<String> {
    const NAMES: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    let mut lines = Vec::new();
    for (i, (name, &r)) in NAMES.iter().zip(gprs).enumerate() {
        // (Not the stack pointer; not small integers; not float data.)
        if i == 4 || r < 0x1_0000_0000 || looks_like_float(r) {
            continue;
        }
        let (r, page) = (r as usize, r as usize & !(PAGE - 1));
        for (s, e, kind, seq) in builds.covering(page, page + PAGE) {
            let place = if (s..e).contains(&r) {
                "INSIDE".to_owned()
            } else if r < s {
                format!("{:#x} bytes BEFORE", s - r)
            } else {
                format!("{:#x} bytes PAST THE END of", r - e)
            };
            lines.push(format!(
                "{name}={r:#x}: {place} {kind:?} range {s:#x}+{:#x} (record #{seq} of {})",
                e - s,
                builds.seq
            ));
        }
    }
    if lines.is_empty() {
        lines.push("none".to_owned());
    }
    lines
}

/// From a fatal fault's handler: the directory's last operations on pieces,
/// those that cover `address` marked. The directory never changes a page's
/// protection or mapping for the CPU (it makes and drops no-copy Metal
/// buffers only); this says whether the page was in one when it faulted.
/// No lock, no allocation: written to standard error a line at a time.
pub fn fault_note(address: usize) {
    use std::io::Write as _;
    struct Line([u8; 160], usize);
    impl std::fmt::Write for Line {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            let n = s.len().min(self.0.len() - self.1);
            self.0[self.1..self.1 + n].copy_from_slice(&s.as_bytes()[..n]);
            self.1 += n;
            Ok(())
        }
    }
    let say = |args: std::fmt::Arguments| {
        let mut line = Line([0; 160], 0);
        let _ = std::fmt::Write::write_fmt(&mut line, args);
        // SAFETY: fd 2, a buffer on this stack.
        unsafe { libc::write(2, line.0.as_ptr().cast(), line.1) };
    };
    if !enabled() {
        return;
    }
    let next = RING_NEXT.load(Relaxed);
    say(format_args!(
        "[xhost] title memory directory: the last {} piece operations (oldest first; * covers {address:#x}):\n",
        next.min(RING)
    ));
    for k in next.saturating_sub(RING)..next {
        let r = &RING_OPS[k % RING];
        let (w, at, len) = (
            r[0].load(Relaxed),
            r[1].load(Relaxed) as usize,
            r[2].load(Relaxed) as usize,
        );
        let mark = if (at..at + len).contains(&address) {
            '*'
        } else {
            ' '
        };
        say(format_args!(
            "[xhost]  {mark} frame {} {} {at:#x}+{len:#x}\n",
            w >> 8,
            RING_NAMES[(w & 0xff).min(6) as usize]
        ));
    }
    let _ = std::io::stderr().flush();
}

pub(crate) static OUTSIDE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The directory's first page: 16 GiB below the lowest title buffer made so
/// far, on a 64 GiB boundary (under Rosetta the title's memory begins at a
/// few GiB: 0; on the arm64 host at some 448 GiB). `XH_GPU_BVH_FROM=<hex
/// address>` sets it.
fn first_page() -> u32 {
    let from = std::env::var("XH_GPU_BVH_FROM")
        .ok()
        .and_then(|v| usize::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok());
    let at = from.unwrap_or_else(|| {
        super::textures::lowest_buffer().map_or(0, |low| {
            low.saturating_sub(16 << 30) & !((64usize << 30) - 1)
        })
    });
    (at / PAGE) as u32
}

/// Title buffers made in the acceleration-structure state (counted only:
/// opening those pools whole wired most of runs wa1/wa2's 2 GB; the
/// builder's stores into them are learnt from dropped stores).
static STRUCTURE_BUFFERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The D3D12 layer made a buffer `[at, at + len)` in the acceleration-
/// structure state.
pub(crate) fn structure_buffer(_at: usize, len: usize) {
    if enabled() && len > 0 {
        STRUCTURE_BUFFERS.fetch_add(1, Relaxed);
    }
}

/// `XH_GPU_BVH_ROOT_VIEWS=1`: builder stages' root views bound as views
/// too (unused by them: they read through the directory).
pub(crate) fn bind_builder_root_views() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_BVH_ROOT_VIEWS").is_ok_and(|v| v.trim() == "1"))
}

/// `XH_GPU_BVH_HEAP_TRACERS=1`: ray programs that pick from the whole view
/// heap run too (each submission then syncs the whole heap).
pub(crate) fn heap_tracers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_BVH_HEAP_TRACERS").is_ok_and(|v| v.trim() == "1"))
}

/// The directory's own work, for the Metal progress line.
pub(crate) static WORK_MICROS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static TAIL_ENTRIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static PIECES_MAPPED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static PAGES_OPENED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static EVICTIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static NOT_BUFFERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static BUDGET_REFUSED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static OVER_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static MAPPED_PEAK_MB: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// For the Metal progress line: `ms/tail_entries/pieces_mapped/pages_opened/evictions/stores_dropped`.
pub(crate) fn progress() -> String {
    format!(
        "{}ms/{}/{}/{}/{}/{}/{}/{}MB/outside {}/budget_refused {}/over_budget {}",
        WORK_MICROS.load(Relaxed) / 1000,
        TAIL_ENTRIES.load(Relaxed),
        PIECES_MAPPED.load(Relaxed),
        PAGES_OPENED.load(Relaxed),
        EVICTIONS.load(Relaxed),
        DROPPED.load(Relaxed),
        NOT_BUFFERS.load(Relaxed),
        MAPPED_PEAK_MB.load(Relaxed),
        OUTSIDE.load(Relaxed),
        BUDGET_REFUSED.load(Relaxed),
        OVER_BUDGET.load(Relaxed)
    )
}

pub(crate) fn get(host: &Host) -> Option<&'static Mutex<Directory>> {
    static DIR: OnceLock<Option<Mutex<Directory>>> = OnceLock::new();
    DIR.get_or_init(|| {
        let entries = host.device.newBufferWithLength_options(MEMORY_PAGES as usize * 8, MTLResourceOptions::StorageModeShared)?;
        let faults = host.device.newBufferWithLength_options(MEMORY_FAULTS as usize * 4, MTLResourceOptions::StorageModeShared)?;
        tracing::info!(directory_mb = (MEMORY_PAGES as usize * 8) >> 20, from = format_args!("{:#x}", (first_page() as u64) << 16), span_gb = (MEMORY_PAGES as u64 * PAGE as u64) >> 30, pieces = pieces_max(), wired_max_mb = wired_max() >> 20, dest_mb = dest_max() >> 20, "title memory directory (XH_GPU_EMPTY_BVH=real): ray programs read title memory by address, pages learnt from faults");
        Some(Mutex::new(Directory {
            entries: Shared(entries),
            faults: Shared(faults),
            ledger: Ledger::new(pieces_max(), wired_max()),
            open: Writes::default(),
            metal_refused: HashSet::new(),
            unrecorded: HashSet::new(),
            unrecorded_by: BTreeMap::new(),
            evicted_pages: BTreeMap::new(),
            validated_at: None,
            validate_after: None,
            extents: Default::default(),
            refused: HashSet::new(),
            read_in: u32::MAX,
            mapped_in: 0,
            said_full: None,
            budget_refused: 0,
            over_budget: 0,
            said_over: None,
            keys: Vec::new(),
            structures: Default::default(),
            structure_bytes: 0,
            noted: 0,
            opened: 0,
            last_structure: 0,
            said_at: None,
            first_build: None,
            evictions: 0,
            tracers: 0,
            tracers_without_structure: 0,
            builds: BTreeMap::new(),
            dropped: 0,
            dropped_page: 0,
            residency: {
                let descriptor = objc2_metal::MTLResidencySetDescriptor::new();
                let set = host.device.newResidencySetWithDescriptor_error(&descriptor).ok();
                if let Some(set) = &set {
                    objc2_metal::MTLCommandQueue::addResidencySet(&*host.queue, set);
                }
                set.map(Shared)
            },
            retired: Vec::new(),
            residency_dirty: false,
            frame: 0,
            recent: std::collections::VecDeque::new(),
            said_dropped: 0,
            page0: first_page(),
            said_outside: 0,
        }))
    })
    .as_ref()
}

/// How making a piece ended.
enum Made {
    Yes,
    /// Metal would not wrap the range.
    Metal,
    Refused,
}

impl Directory {
    /// The entry of absolute 64 KiB page `page` (title address / 64 KiB),
    /// None outside the directory's span (its last entry is never filled).
    fn entry(&self, page: usize) -> Option<&mut [u32; 2]> {
        let at = page.checked_sub(self.page0 as usize)?;
        if at >= MEMORY_PAGES as usize - 1 {
            return None;
        }
        self.entries_mut().get_mut(at)
    }

    fn entries_mut(&self) -> &mut [[u32; 2]] {
        // SAFETY: a shared buffer of `MEMORY_PAGES` entries of two dwords,
        // written only under the directory's lock (the GPU only reads it).
        unsafe {
            std::slice::from_raw_parts_mut(
                self.entries.contents().as_ptr().cast::<[u32; 2]>(),
                MEMORY_PAGES as usize,
            )
        }
    }

    /// Before a bind of a program that reads by address in `frame`: the
    /// pages noted missing since the last look are mapped (once a frame).
    pub(crate) fn learn(&mut self, host: &Host, frame: u32) {
        if self.read_in == frame {
            return;
        }
        self.read_in = frame;
        self.frame = frame;
        self.drain_replaced();
        // Pieces dropped long enough ago leave the residency set.
        if let Some(set) = &self.residency {
            use objc2_metal::MTLResidencySet;
            let mut kept = Vec::new();
            for (at, pieces) in std::mem::take(&mut self.retired) {
                if frame.wrapping_sub(at) >= RETIRE {
                    for p in &pieces {
                        set.removeAllocation(objc2::runtime::ProtocolObject::from_ref(
                            &*p.buffer.0,
                        ));
                        ring(RING_RETIRED, p.at, p.len, frame);
                    }
                    self.residency_dirty = true;
                } else {
                    kept.push((at, pieces));
                }
            }
            self.retired = kept;
        }
        if let Some((address, serial)) = self.validate_after
            && super::exec::in_flight::done_through() >= serial
        {
            self.validate_after = None;
            self.validate_report(address, "after its command buffer completed");
        }
        // Write ranges whose command buffers have all completed: read-only
        // again.
        for (a, e) in self.open.close(super::exec::in_flight::done_through()) {
            for page in a / PAGE..e / PAGE {
                if let Some(entry) = self.entry(page)
                    && entry[0] != 0
                {
                    entry[0] |= MEMORY_READ_ONLY;
                }
            }
        }
        if frame.wrapping_sub(self.mapped_in) >= remap_frames() {
            self.mapped_in = frame;
            // Unpinned pieces not used for `XH_GPU_BVH_REMAP` frames go (the
            // title may have unmapped their memory), and pinned ones whose
            // title buffer was released (the world streams for hours).
            let done = super::exec::in_flight::done_through();
            let builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
            let old: Vec<u32> = super::exec::in_flight::with_holder(|holds| {
                self.ledger
                    .slots()
                    .filter(|(_, p)| {
                        // (Memory of a live structure is not dead for being no
                        // title buffer, and does not age out: tracers walk it every
                        // frame without telling. wa20: 5,158 evictions, among them
                        // every structure piece at each remap.)
                        let in_structure = structure_faults()
                            && builds
                                .structure(p.at)
                                .is_some_and(|(_, e)| e >= p.at + p.len)
                            || builds.find(p.at).is_some();
                        let dead = !in_structure
                            && super::textures::buffer_range(p.at)
                                .is_none_or(|(_, e)| e < p.at + p.len);
                        let busy = p.serial != HELD_UNTIL_RELEASED
                            && (p.serial > done || (p.serial != 0 && holds(p.key)));
                        ages_out(
                            busy,
                            p.serial == HELD_UNTIL_RELEASED,
                            dead,
                            in_structure,
                            frame.wrapping_sub(p.used),
                            remap_frames(),
                        )
                    })
                    .map(|(n, _)| n)
                    .collect()
            });
            // (The build lock goes before anything else is done under the
            // directory's: nothing below may take it again on this thread.)
            drop(builds);
            for n in old {
                self.evict(n);
            }
            self.refused.clear();
            self.metal_refused.clear();
        }
        let base = self.faults.contents().as_ptr().cast::<u32>();
        let mut noted = Vec::new();
        for i in 1..MEMORY_FAULTS as usize - 1 {
            // SAFETY: inside the fault buffer; volatile as the GPU writes it.
            let page = unsafe { base.add(i).read_volatile() };
            if page != 0 {
                unsafe { base.add(i).write_volatile(0) };
                if page >= MEMORY_PAGES - 1 {
                    // (Below or past the directory's span: clamped there.)
                    self.outside(u32::MAX);
                } else {
                    noted.push(page + self.page0);
                }
            }
        }
        self.noted += noted.len() as u64;
        let before = PIECES_MAPPED.load(Relaxed);
        for page in &noted {
            self.map(host, *page);
        }
        if before == 0 && PIECES_MAPPED.load(Relaxed) > 0 {
            tracing::info!(
                pieces = self.ledger.live(),
                frame,
                "title memory directory: the first pieces of title memory mapped for ray programs"
            );
        }
    }

    /// Piece `n` dropped: the pages that point at it read as missing again,
    /// the open ranges it lies in forgotten (opened again at the next bind
    /// that names them), the buffer kept `RETIRE` frames for command
    /// buffers in flight.
    fn evict(&mut self, n: u32) {
        let Some(piece) = self.ledger.remove(n) else {
            return;
        };
        for page in piece.at / PAGE..(piece.at + piece.len) / PAGE {
            if let Some(e) = self.entry(page)
                && e[0] & !MEMORY_READ_ONLY == n
            {
                *e = [0, 0];
            }
        }
        let (at, end) = (piece.at, piece.at + piece.len);
        self.open.forget(at, end);
        self.structures_gone(at, end);
        if self.evicted_pages.len() >= 1 << 16 {
            self.evicted_pages.clear();
        }
        self.evicted_pages.insert(at, (end, self.frame));
        self.evictions += 1;
        EVICTIONS.fetch_add(1, Relaxed);
        ring(RING_EVICTED, at, end - at, self.frame);
        self.retired.push((self.frame, vec![piece]));
    }

    /// One piece over `[start, end)` (whole pages, at most 1 GiB: an entry's
    /// offset is 32 bits) for the pages there with no piece yet, held to
    /// command buffer `serial` (0: a tracer's fault piece, refused at the
    /// bound; any other: a builder's, made over the bound if it must be).
    fn piece(&mut self, host: &Host, start: usize, end: usize, serial: u64) -> Made {
        let Some(pointer) = NonNull::new(start as *mut std::ffi::c_void) else {
            return Made::Metal;
        };
        if end <= start {
            return Made::Metal;
        }
        // Metal first: a range it will not wrap (a page with no access) is
        // known for 4-40 microseconds, before any search for room (run wa4's
        // stall at frame 2834: 400,000 searches, most for halves Metal then
        // refused).
        // SAFETY: Metal maps the pages itself and refuses a range it cannot;
        // it never changes their protection for the CPU. The title keeps the
        // memory as it would for the console's GPU while the buffer is in use.
        if self.metal_refused.contains(&(start, end - start)) {
            return Made::Metal;
        }
        xenora_host::services::memory::zeros::touched(
            xenora_host::services::memory::zeros::T_NOCOPY,
            start,
            end - start,
        );
        xenora_host::services::memory::filed::ensure(2, start, end - start);
        let made = unsafe {
            host.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    pointer,
                    end - start,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        };
        let Some(buffer) = made else {
            ring(RING_METAL_REFUSED, start, end - start, self.frame);
            self.metal_refused.insert((start, end - start));
            return Made::Metal;
        };
        let must = serial != 0;
        let mut room = self.room(end - start, must);
        // At the bound with builds held by command buffers already committed:
        // wait for them (a build burst is not latency-sensitive), so the bound
        // is real rather than gone over. (At most `WAIT_MS` a piece; what the
        // encoder being filled holds cannot be waited for here.)
        if must
            && matches!(room, Ok(Room { over: true, .. }))
            && super::exec::in_flight::unfinished() > 0
        {
            let started = std::time::Instant::now();
            let done = super::exec::in_flight::done_through();
            while started.elapsed().as_millis() < WAIT_MS
                && super::exec::in_flight::done_through() == done
                && super::exec::in_flight::unfinished() > 0
            {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            WAITED_MICROS.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            room = self.room(end - start, must);
        }
        let victims = match room {
            Ok(Room { victims, over }) => {
                if over {
                    self.over_budget += 1;
                    OVER_BUDGET.fetch_add(1, Relaxed);
                    if self.said_over.is_none_or(|t| t.elapsed().as_secs() >= 1) {
                        self.said_over = Some(std::time::Instant::now());
                        let done = super::exec::in_flight::done_through();
                        let (held, held_bytes) = super::exec::in_flight::with_holder(|holds| {
                            self.ledger.held(&|p| held_by(p, done, holds))
                        });
                        tracing::warn!(
                            mb = (end - start) >> 20,
                            wired_mb = self.ledger.wired() >> 20,
                            held,
                            held_mb = held_bytes >> 20,
                            over = self.over_budget,
                            "title memory directory over its bound (XH_GPU_BVH_WIRED_MB) for a builder's piece: builds in the encoder being filled need more than the bound"
                        );
                    }
                }
                victims
            }
            Err(why) => {
                self.budget_refused += 1;
                BUDGET_REFUSED.fetch_add(1, Relaxed);
                if self.said_full.is_none_or(|t| t.elapsed().as_secs() >= 1) {
                    self.said_full = Some(std::time::Instant::now());
                    tracing::warn!(
                        ?why,
                        mb = (end - start) >> 20,
                        wired_mb = self.ledger.wired() >> 20,
                        builder = must,
                        refused = self.budget_refused,
                        "title memory directory at its bound (XH_GPU_BVH_WIRED_MB / XH_GPU_BVH_PIECES): a piece not made, its pages read zeros"
                    );
                }
                ring(RING_REFUSED, start, end - start, self.frame);
                return Made::Refused;
            }
        };
        for n in victims {
            self.evict(n);
        }
        if let Some(set) = &self.residency {
            use objc2_metal::MTLResidencySet;
            set.addAllocation(objc2::runtime::ProtocolObject::from_ref(&*buffer));
            self.residency_dirty = true;
        }
        PIECES_MAPPED.fetch_add(1, Relaxed);
        let key = objc2::rc::Retained::as_ptr(&buffer) as *const () as usize & !1;
        let n = self
            .ledger
            .insert(start, end - start, Shared(buffer), key, serial, self.frame);
        ring(
            if must {
                RING_MADE_BUILDER
            } else {
                RING_MADE_FAULT
            },
            start,
            end - start,
            self.frame,
        );
        MAPPED_PEAK_MB.fetch_max((self.ledger.wired() >> 20) as u64, Relaxed);
        for p in start / PAGE..end / PAGE {
            if let Some(e) = self.entry(p)
                && e[0] == 0
            {
                *e = [n | MEMORY_READ_ONLY, ((p * PAGE) - start) as u32];
            }
        }
        Made::Yes
    }

    /// [`Ledger::room`] with what is held now: a builder piece of a stage
    /// bound and not completed, or one an unfinished command buffer has.
    fn room(&self, len: usize, must: bool) -> Result<Room, Refused> {
        let done = super::exec::in_flight::done_through();
        super::exec::in_flight::with_holder(|holds| {
            self.ledger
                .room(len, must, done, &|p| held_by(p, done, holds))
        })
    }

    /// The pages of `[at, end)` without a piece, mapped in runs (one piece a
    /// run, at most 1 GiB).
    fn map_runs(&mut self, host: &Host, at: usize, end: usize, serial: u64) {
        let (first, last) = (at / PAGE, end.div_ceil(PAGE));
        let mut p = first;
        while p < last {
            match self.entry(p) {
                None => {
                    self.outside(p as u32);
                    return;
                }
                Some(e) if e[0] != 0 => p += 1,
                Some(_) => {
                    let mut q = p + 1;
                    while q < last
                        && q - p < (1 << 30) / PAGE
                        && self.entry(q).is_some_and(|e| e[0] == 0)
                    {
                        q += 1;
                    }
                    if !self.split(host, p, q, serial) {
                        return;
                    }
                    p = q;
                }
            }
        }
    }

    /// Pages `[p, q)` as one piece, else (Metal would not wrap them whole)
    /// as halves, down to single pages. False: the bound was met.
    fn split(&mut self, host: &Host, p: usize, q: usize, serial: u64) -> bool {
        match self.piece(host, p * PAGE, q * PAGE, serial) {
            Made::Yes => true,
            Made::Refused => false,
            // (Below 2 MiB the run is let go: a range with holes of no
            // access is not searched page by page.)
            Made::Metal if q - p <= PIECE / PAGE => true,
            Made::Metal => {
                let m = p + (q - p) / 2;
                self.split(host, p, m, serial) && self.split(host, m, q, serial)
            }
        }
    }

    fn map(&mut self, host: &Host, page: u32) {
        if page < 32 || self.refused.contains(&page) {
            return;
        }
        // (A fault in a piece evicted within the last 600 frames: a re-fault.)
        let byte = page as usize * PAGE;
        if let Some((&s, &(e, when))) = self.evicted_pages.range(..=byte).next_back()
            && byte < e
        {
            if self.frame.wrapping_sub(when) < 600 {
                REFAULTS.fetch_add(1, Relaxed);
            }
            self.evicted_pages.remove(&s);
        }
        let Some(&mut [now, _]) = self.entry(page as usize) else {
            self.outside(page);
            return;
        };
        if now != 0 {
            return;
        }
        // Only memory of the title's GPU buffers: a fault note of anything
        // else (a tracer's ray through a structure not yet there, a pointer
        // read out of garbage) took a slot and wired 2 MiB (runs sr1, sr2).
        // shortcut: structures the builder placed in its own sub-allocations
        // outside every known title buffer are seen only while open for
        // writes (then read through those pieces).
        let at = page as usize * PAGE;
        // A structure's memory is most often none of the title's buffers
        // (the builder's own sub-allocations): a page in a range the hook
        // recorded for a build is mapped with that range (wa19: 7,844 fault
        // pages refused as "not a title buffer", every ray of the tracers read
        // zeros there and missed, CS_RaytraceShadows_Mixed stored nothing).
        let recorded = structure_faults()
            .then(|| {
                let builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
                builds
                    .find(at)
                    .or_else(|| builds.structure(at).map(|(s, e)| (s, e, BuildRange::Dest)))
            })
            .flatten();
        let range = fault_range(super::textures::buffer_range(at), recorded);
        let Some((start, end)) = range else {
            self.refused.insert(page);
            NOT_BUFFERS.fetch_add(1, Relaxed);
            return;
        };
        if recorded.is_some() && super::textures::buffer_range(at).is_none() {
            RECORDED_FAULTS.fetch_add(1, Relaxed);
        }
        // The 2 MiB around it, inside its buffer.
        let lo = (at & !(PIECE - 1)).max(start & !(PAGE - 1));
        let hi = ((at & !(PIECE - 1)) + PIECE).min(end.div_ceil(PAGE) * PAGE);
        self.map_runs(host, lo, hi, 0);
        if self.entry(page as usize).is_some_and(|e| e[0] == 0) {
            self.refused.insert(page);
        }
    }

    /// `[at, end)` writable for builder stages, its pages mapped and pinned
    /// to command buffer `serial`; a range inside one opened before costs a lookup and
    /// a pin.
    fn open(&mut self, host: &Host, at: usize, end: usize, serial: u64) {
        let (at, end) = (at & !(PAGE - 1), end.div_ceil(PAGE) * PAGE);
        if at == 0 || end <= at {
            return;
        }
        if self.open.extend(at, end, serial) {
            let keys = self.ledger.hold(at, end, serial, self.frame);
            self.keys.extend(keys);
            return;
        }
        self.map_runs(host, at, end, serial);
        // Pieces mapped there before (fault pieces) are pinned too.
        let keys = self.ledger.hold(at, end, serial, self.frame);
        self.keys.extend(keys);
        let mut opened = 0;
        let mut whole = true;
        for page in at / PAGE..end / PAGE {
            match self.entry(page) {
                Some(e) if e[0] & MEMORY_READ_ONLY != 0 => {
                    e[0] &= !MEMORY_READ_ONLY;
                    opened += 1;
                }
                Some(e) if e[0] == 0 => whole = false,
                _ => {}
            }
        }
        self.opened += opened;
        PAGES_OPENED.fetch_add(opened, Relaxed);
        // (Recorded only when every page got a piece: a range cut short by
        // the bound is tried again at the next bind.)
        if !whole {
            return;
        }
        self.open.insert(at, end, serial);
    }

    /// A builder stage was given `address` (a root view, or a 64-bit
    /// address in its root constants): the recorded build range it lies in
    /// is mapped and held until the stage's command buffer completes,
    /// writable if the build writes it. An address no recorded build holds
    /// is not opened at all (stores there are dropped and counted); said
    /// once. Returns the range opened.
    /// Pieces over mappings the memory service replaced: evicted.
    fn drain_replaced(&mut self) {
        let (ranges, all) = {
            let mut r = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
            (std::mem::take(&mut r.0), std::mem::replace(&mut r.1, false))
        };
        {
            let mut builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
            for &(at, len) in &ranges {
                builds.released(at, at + len);
            }
        }
        let victims: Vec<u32> = if all {
            self.ledger.slots().map(|(n, _)| n).collect()
        } else {
            let mut v: Vec<u32> = ranges
                .iter()
                .flat_map(|&(at, len)| self.ledger.overlapping(at, at + len))
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        for n in victims {
            self.evict(n);
            REMAP_EVICTIONS.fetch_add(1, Relaxed);
        }
    }

    pub(crate) fn given(
        &mut self,
        host: &Host,
        address: usize,
        hash: &str,
        how: Given,
    ) -> Option<(usize, usize)> {
        self.drain_replaced();
        let found = BUILDS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .find(address);
        let Some((at, end, kind)) = found else {
            // (A pair of constant words no build holds is most often no
            // address at all: not counted.)
            if matches!(how, Given::Constants(..)) {
                return None;
            }
            UNRECORDED.fetch_add(1, Relaxed);
            // (By stage and by where it was given: a root UAV is a destination
            // not opened; a root SRV an input, read through faults as any title
            // buffer is; a pair of constant words most often no address at all.)
            let key = (
                family_of(hash).map_or("?", |f| f.1),
                how.kind_name(),
                how.slot(),
            );
            if self.unrecorded_by.len() < 512 || self.unrecorded_by.contains_key(&key) {
                *self.unrecorded_by.entry(key).or_insert(0) += 1;
            }
            if self.unrecorded.len() < 64 && self.unrecorded.insert(address) {
                tracing::warn!(
                    address = format_args!("{address:#x}"),
                    frame = self.frame,
                    "title memory directory: a builder stage was given an address no recorded build holds: not opened"
                );
            }
            // An input (root SRV) in a known title buffer the hook did not
            // record: mapped read-only before the stage runs (at most 64 MiB of
            // its buffer from there), so it does not read zeros.
            if let Given::Srv(_) = how
                && let Some((_, buffer_end)) = super::textures::buffer_range(address)
            {
                let serial = super::exec::in_flight::last() + 1;
                let (a, e) = (
                    address & !(PAGE - 1),
                    buffer_end.min(address + (64 << 20)).div_ceil(PAGE) * PAGE,
                );
                self.map_runs(host, a, e, serial);
                let keys = self.ledger.hold(a, e, serial, self.frame);
                self.keys.extend(keys);
                SRV_MAPPED.fetch_add(1, Relaxed);
            }
            return None;
        };
        if kind == BuildRange::Dest {
            self.census(at);
        }
        let serial = super::exec::in_flight::last() + 1;
        if kind.writes() {
            self.open(host, at, end, serial);
        } else {
            let (a, e) = (at & !(PAGE - 1), end.div_ceil(PAGE) * PAGE);
            self.map_runs(host, a, e, serial);
            let keys = self.ledger.hold(a, e, serial, self.frame);
            self.keys.extend(keys);
        }
        Some((at, end))
    }

    /// The structure census: a valid header at the destination `at` counts
    /// the structure there once, by its size (a build that has run).
    fn census(&mut self, at: usize) {
        let mut header = [0u8; 64];
        if crate::null::read_into(at as *const u8, &mut header)
            && let Some(size) = structure_size(&header)
        {
            let before = self.structures.insert(at, size).unwrap_or(0);
            self.structure_bytes = self.structure_bytes + size - before;
        }
    }

    /// A tracer was given the top level at `address` (`XH_GPU_BVH_VALIDATE`).
    pub(crate) fn validate_given(&mut self, address: u64) {
        if address == 0 || self.validated_at.is_some_and(|t| t.elapsed().as_secs() < 1) {
            return;
        }
        self.validated_at = Some(std::time::Instant::now());
        self.validate_report(address, "at encoding");
        self.validate_after = Some((address, super::exec::in_flight::last() + 1));
    }

    fn validate_report(&self, address: u64, when: &'static str) {
        let read = |at: u64, out: &mut [u8]| crate::null::read_into(at as *const u8, out);
        let mapped = |at: u64| self.entry(at as usize / PAGE).is_some_and(|e| e[0] != 0);
        let r = super::validate::walk(address, true, &read, &mapped);
        let live = BUILDS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .structure(address as usize);
        tracing::warn!(
            frame = self.frame,
            when,
            top = format_args!("{address:#x}"),
            top_valid = r.header_ok && r.first_failure.is_none(),
            live_structure = ?live.map(|(s, e)| format!("{s:#x}+{:#x}", e - s)),
            size = r.size,
            nodes = r.nodes,
            boxes = r.boxes,
            instances = r.instances,
            triangles = r.triangles,
            bottom_levels_valid = format!("{} of {}", r.bottoms_ok, r.bottoms),
            bad_triangles = r.bad_triangles,
            pages_mapped = format!("{} of {}", r.pages_mapped, r.pages),
            first_failure = %r.first_failure.map_or("none".to_owned(), |(a, k)| format!("{k} at {a:#x}")),
            "XH_GPU_BVH_VALIDATE: the top level a tracer walks, checked on the CPU"
        );
        // (`XH_GPU_BVH_SNAPSHOT=<dir>`: the first walk after completion, kept.)
        static TAKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if when != "at encoding"
            && let Some(dir) = std::env::var_os("XH_GPU_BVH_SNAPSHOT")
            && !TAKEN.swap(true, Relaxed)
        {
            let written = super::validate::snapshot(
                std::path::Path::new(&dir),
                address,
                self.frame,
                &r,
                &read,
            );
            tracing::warn!(
                ?written,
                pages = r.page_list.len(),
                "XH_GPU_BVH_SNAPSHOT: the pages of the top level and its bottom levels written"
            );
        }
    }

    /// The structures counted in `[at, end)` are gone (their piece was
    /// evicted: a structure the title still has is counted again at the next
    /// build that names it).
    fn structures_gone(&mut self, at: usize, end: usize) {
        if self.structures.is_empty() {
            return;
        }
        let mut gone = 0;
        self.structures.retain(|&s, &mut size| {
            let inside = (at..end).contains(&s);
            gone += if inside { size } else { 0 };
            !inside
        });
        self.structure_bytes -= gone;
    }

    /// The keys of the pieces the stage just bound uses (to be named to
    /// its encoder's in-flight set).
    pub(crate) fn take_keys(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.keys)
    }

    /// An address outside the directory's span: counted, and the first ones
    /// said (`u32::MAX`: a note the translator clamped, its page unknown).
    fn outside(&mut self, page: u32) {
        OUTSIDE.fetch_add(1, Relaxed);
        if self.said_outside < 16 {
            self.said_outside += 1;
            let at = if page == u32::MAX {
                "below or past the span".to_owned()
            } else {
                format!("{:#x}", (page as u64) << 16)
            };
            tracing::warn!(address = %at, from = format_args!("{:#x}", (self.page0 as u64) << 16), span_gb = (MEMORY_PAGES as u64 * PAGE as u64) >> 30, "title memory directory: an address outside its span (XH_GPU_BVH_FROM moves it)");
        }
    }

    /// Before a bind: the residency set brought up to the pieces (one
    /// commit for all changes since the last bind). Whether it is there.
    pub(crate) fn resident(&mut self) -> bool {
        let Some(set) = &self.residency else {
            return false;
        };
        if std::mem::take(&mut self.residency_dirty) {
            use objc2_metal::MTLResidencySet;
            set.commit();
        }
        true
    }

    /// A builder stage `hash` bound with destinations `ranges`.
    pub(crate) fn note_ranges(&mut self, hash: &str, ranges: Vec<(usize, usize)>) {
        if self.recent.len() >= 12 {
            self.recent.pop_front();
        }
        self.recent.push_back((hash.to_owned(), ranges));
    }

    /// At each bind: whether a store was dropped since the last look (the
    /// page the translator left in the fault buffer's dword 0): counted and
    /// said with the builder stages bound last. Nothing is opened for it:
    /// a builder writes only inside recorded build ranges.
    pub(crate) fn look_for_dropped(&mut self) {
        let base = self.faults.contents().as_ptr().cast::<u32>();
        // SAFETY: dword 0 of the fault buffer; volatile as the GPU writes it.
        let page = unsafe { base.read_volatile() };
        if page == 0 {
            return;
        }
        unsafe { base.write_volatile(0) };
        let page = page + self.page0;
        self.dropped += 1;
        DROPPED.fetch_add(1, Relaxed);
        let at = page as usize * PAGE;
        if self.said_dropped < 64 {
            self.said_dropped += 1;
            let recent = self
                .recent
                .iter()
                .rev()
                .map(|(h, r)| {
                    format!(
                        "{}:{h}[{}]",
                        family_of(h).map_or("?", |f| f.1),
                        r.iter()
                            .map(|(a, e)| format!("{a:#x}+{:#x}", e.saturating_sub(*a)))
                            .collect::<Vec<_>>()
                            .join(" ")
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            let buffer = super::textures::buffer_range(at).map_or(
                "none (no title buffer: an address from half-built data)".to_owned(),
                |(a, e)| format!("{a:#x}+{:#x}", e - a),
            );
            tracing::warn!(address = format_args!("{:#x}", u64::from(page) << 16), frame = self.frame, in_title_buffer = %buffer, recent = %recent, "title memory directory: a store by address dropped on a page no builder stage was given");
        }
        self.dropped_page = page;
    }

    /// `XH_GPU_BVH_LOG`: a builder stage of `family` bound in `frame`
    /// (said for the first dozen frames with builder stages).
    pub(crate) fn note_build(&mut self, hash: &str, frame: u32) {
        if !log_on() {
            return;
        }
        *self
            .builds
            .entry(family_of(hash).map_or("all", |f| f.0))
            .or_insert(0) += 1;
        let first = *self.first_build.get_or_insert(frame);
        if frame.wrapping_sub(first) < 12 {
            let (family, name) = family_of(hash).unwrap_or(("all", "?"));
            tracing::info!(
                frame,
                family,
                name,
                hash,
                "XH_GPU_BVH_LOG: a builder stage dispatched"
            );
        }
    }

    /// `XH_GPU_BVH_LOG`: once a second at most, the header of the structure
    /// the last tracer named, and the directory's totals.
    pub(crate) fn say(&mut self, frame: u32) {
        if !log_on() || self.said_at.is_some_and(|t| t.elapsed().as_secs() < 1) {
            return;
        }
        self.said_at = Some(std::time::Instant::now());
        let mut header = [0u8; 64];
        let read = self.last_structure != 0
            && crate::null::read_into(self.last_structure as *const u8, &mut header);
        // (Taken once, before the line: two `BUILDS.lock()` among one macro's
        // arguments kept the first guard alive while taking the second on the
        // same thread, a self-deadlock at the first logged builder stage: runs
        // wa21-wa23.)
        let counts = builds_counts();
        let w = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
        tracing::info!(
            frame,
            structure = format_args!("{:#x}", self.last_structure),
            read,
            // (A header read while a build rewrites it reads garbage: the
            // fields below count only when it is a valid one.)
            valid = structure_size(&header).is_some(),
            word0 = format_args!("{:#x}", w(0)),
            offset_to_nodes = format_args!("{:#x}", w(40)),
            size_64b = w(4),
            num_elements = w(12),
            root_node_ptr = format_args!("{:#x}", w(48)),
            faults_noted = self.noted,
            pieces = self.ledger.live(),
            held_mb = {
                let done = super::exec::in_flight::done_through();
                super::exec::in_flight::with_holder(|holds| self.ledger.held(&|p| held_by(p, done, holds))).1 >> 20
            },
            over_budget = self.over_budget,
            structures = self.structures.len(),
            structure_kb = self.structure_bytes >> 10,
            searches_saved = self.ledger.searches_saved.get(),
            waited_ms = WAITED_MICROS.load(Relaxed) / 1000,
            pages_opened_for_writes = self.opened,
            mapped_mb = self.ledger.wired() >> 20,
            evictions = self.evictions,
            budget_refused = self.budget_refused,
            builds_recorded = BUILDS_RECORDED.load(Relaxed),
            build_ranges = counts.0,
            unrecorded = UNRECORDED.load(Relaxed),
            remap_evictions = REMAP_EVICTIONS.load(Relaxed),
            unrecorded_inputs_mapped = SRV_MAPPED.load(Relaxed),
            fault_pages_in_recorded_builds = RECORDED_FAULTS.load(Relaxed),
            fault_pages_refused = NOT_BUFFERS.load(Relaxed),
            refaults_within_600_frames = REFAULTS.load(Relaxed),
            live_structures = counts.1,
            unrecorded_by = %{
                let mut top: Vec<_> = self.unrecorded_by.iter().collect();
                top.sort_unstable_by_key(|(_, n)| std::cmp::Reverse(**n));
                top.iter().take(10).map(|((st, how, slot), n)| format!("{st}/{how}/{slot:#x}:{n}")).collect::<Vec<_>>().join(" ")
            },
            stores_dropped = self.dropped,
            last_dropped_at = format_args!("{:#x}", u64::from(self.dropped_page) << 16),
            tracer_binds = self.tracers,
            tracer_binds_without_structure = self.tracers_without_structure,
            builder_binds = %self.builds.iter().map(|(f, n)| format!("{f}:{n}")).collect::<Vec<_>>().join(","),
            header = %header.chunks(4).map(|w| format!("{:08x}", u32::from_le_bytes(w.try_into().unwrap()))).collect::<Vec<_>>().join(" "),
            "XH_GPU_BVH_LOG: the top-level structure and the title memory directory"
        );
        self.noted = 0;
        self.opened = 0;
        self.tracers = 0;
        self.dropped = 0;
        self.tracers_without_structure = 0;
        self.builds.clear();
    }

    /// The tail of view heap `mirror` brought to the pieces: slot `count`
    /// the null entry, `count + n` piece `n` as a raw buffer. Whole the
    /// first time (or when the mirror is far behind), else only the slots
    /// changed since its stamp (run wa2 wrote 3.3 million entries).
    pub(crate) fn fill_tail(&self, mirror: &super::heaps::Mirror, null: [u64; 3]) {
        let stamp = mirror.tail_generation.load(Relaxed);
        if mirror.tail == 0 || stamp == self.ledger.generation {
            return;
        }
        let count = mirror.count() as usize;
        // SAFETY: the mirror's buffer holds `count + tail` entries.
        let tail = unsafe {
            std::slice::from_raw_parts_mut(
                mirror
                    .buffer
                    .contents()
                    .as_ptr()
                    .cast::<[u64; 3]>()
                    .add(count),
                mirror.tail as usize,
            )
        };
        let entry = |n: u32| {
            self.ledger
                .get(n)
                .map_or(null, |p| [p.buffer.gpuAddress(), 0, p.len as u64])
        };
        let written = match self.ledger.changed_since(stamp) {
            Some(slots) => {
                for &n in &slots {
                    if let Some(t) = tail.get_mut(n as usize) {
                        *t = entry(n);
                    }
                }
                slots.len()
            }
            None => {
                tail.fill(null);
                for (n, _) in self.ledger.slots() {
                    if let Some(t) = tail.get_mut(n as usize) {
                        *t = entry(n);
                    }
                }
                self.ledger.live()
            }
        };
        TAIL_ENTRIES.fetch_add(written as u64, Relaxed);
        mirror
            .tail_generation
            .store(self.ledger.generation, Relaxed);
    }

    pub(crate) fn generation(&self) -> u64 {
        self.ledger.generation
    }

    /// The buffers a dispatch must have resident.
    pub(crate) fn buffers(&self) -> impl Iterator<Item = &Buffer> {
        self.ledger.slots().map(|(_, p)| &p.buffer)
    }
}

/// Whether a piece goes at a remap: never while a command buffer holds it;
/// a pool when its buffer is dead; a piece of a live structure never by age
/// (only by the budget's least-recently-used order or its memory replaced);
/// any other when dead or unused for `max_age` frames.
fn ages_out(
    busy: bool,
    pool: bool,
    dead: bool,
    in_structure: bool,
    age: u32,
    max_age: u32,
) -> bool {
    if busy {
        false
    } else if pool {
        dead
    } else {
        dead || (!in_structure && age >= max_age)
    }
}

/// The range a tracer's fault page is mapped with: its title buffer, else
/// the build range the hook recorded around it (a structure or a build's
/// input), else none (refused).
fn fault_range(
    buffer: Option<(usize, usize)>,
    recorded: Option<(usize, usize, BuildRange)>,
) -> Option<(usize, usize)> {
    buffer.or(recorded.map(|(s, e, _)| (s, e)))
}

/// The size in bytes of the structure whose 64-byte header is `header`,
/// if the header is a valid one (the console's layout: version 6 in the
/// low 16 bits of word 0, or 0 as this builder's top levels have it (run
/// wa10: every tracer's structure read 0 there), `totalSizeIn64BNodes` at 4, `numElements` at 12,
/// `offsetToNodes` at 40 inside the structure; `rootNodePtr`'s unit is not
/// known, so it is not checked);
/// None for anything else (run wa4 summed garbage headers to 62 GB).
pub(crate) fn structure_size(header: &[u8; 64]) -> Option<usize> {
    let w = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap()) as usize;
    let size = w(4) * 64;
    let ok = matches!(w(0) & 0xffff, 0 | 6)
        && size >= 128
        && size <= DEST_GROW_MAX
        && w(12) != 0
        && w(12) <= size / 64
        && w(40) >= 64
        && w(40) < size;
    ok.then_some(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: usize = 1 << 20;

    /// `held_by` with no command buffer committed late.
    fn held(done: u64) -> impl Fn(&Piece<()>) -> bool {
        move |p| held_by(p, done, &|_| false)
    }

    #[test]
    fn budget_evicts_least_recently_used_not_held() {
        let mut l = Ledger::<()>::new(100, 10 * MB);
        let a = l.insert(0x1000_0000, 4 * MB, (), 1, 0, 1);
        let b = l.insert(0x2000_0000, 4 * MB, (), 2, 0, 2);
        assert_eq!(
            l.room(2 * MB, false, 0, &held(0)),
            Ok(Room {
                victims: vec![],
                over: false
            })
        );
        // Eviction goes down to 7/8 of the budget: the oldest first.
        assert_eq!(
            l.room(4 * MB, false, 0, &held(0)),
            Ok(Room {
                victims: vec![a],
                over: false
            })
        );
        // a held by command buffer 5: b goes.
        l.hold(0x1000_0000, 0x1000_0000 + MB, 5, 3);
        assert_eq!(
            l.room(4 * MB, false, 4, &held(4)),
            Ok(Room {
                victims: vec![b],
                over: false
            })
        );
        // Both held: a tracer's piece is refused, a builder's goes over.
        l.hold(0x2000_0000, 0x2000_0000 + MB, 5, 3);
        assert_eq!(l.room(4 * MB, false, 4, &held(4)), Err(Refused::Budget));
        assert_eq!(
            l.room(4 * MB, true, 4, &held(4)),
            Ok(Room {
                victims: vec![],
                over: true
            })
        );
        // Command buffer 5 completed: both may go again.
        assert_eq!(
            l.room(4 * MB, false, 5, &held(5)),
            Ok(Room {
                victims: vec![a],
                over: false
            })
        );
        // A late-committed command buffer that was given b holds it.
        let late = |p: &Piece<()>| held_by(p, 5, &|k| k == 2);
        assert_eq!(
            l.room(4 * MB, false, 5, &late),
            Ok(Room {
                victims: vec![a],
                over: false
            })
        );
        assert_eq!(l.room(8 * MB, false, 6, &late), Err(Refused::Budget));
    }

    #[test]
    fn pools_held_until_released_and_fault_pieces_never_held() {
        let mut l = Ledger::<()>::new(100, 4 * MB);
        let _pool = l.insert(0, 2 * MB, (), 1, HELD_UNTIL_RELEASED, 0);
        let fault = l.insert(4 * MB, 2 * MB, (), 2, 0, 0);
        // (A fault piece's key in an in-flight set does not hold it.)
        let p = |p: &Piece<()>| held_by(p, u64::MAX - 1, &|_| true);
        assert_eq!(
            l.room(2 * MB, false, u64::MAX - 1, &p),
            Ok(Room {
                victims: vec![fault],
                over: false
            })
        );
    }

    #[test]
    fn slots_bound_and_reuse() {
        let mut l = Ledger::<()>::new(2, 1 << 40);
        let a = l.insert(0, MB, (), 1, 7, 0);
        let b = l.insert(2 * MB, MB, (), 2, 0, 1);
        assert_eq!(
            l.room(MB, false, 0, &held(0)).map(|r| r.victims),
            Ok(vec![b])
        );
        assert!(l.remove(b).is_some());
        assert_eq!(l.wired(), MB);
        let c = l.insert(4 * MB, MB, (), 3, 7, 2);
        assert_eq!(c, b, "a freed slot is reused");
        assert_eq!(l.room(MB, true, 0, &held(0)), Err(Refused::Slots));
        assert_eq!(
            l.room(MB, false, 7, &held(7)).map(|r| r.victims),
            Ok(vec![a])
        );
    }

    #[test]
    fn overlapping_and_hold_never_shortens() {
        let mut l = Ledger::<()>::new(10, 1 << 40);
        let a = l.insert(0x10_0000, 0x20_0000, (), 0xa0, 0, 0);
        let b = l.insert(0x40_0000, 0x10_0000, (), 0xb0, 0, 0);
        assert_eq!(l.overlapping(0x2f_0000, 0x41_0000), vec![a, b]);
        assert_eq!(l.overlapping(0x30_0000, 0x40_0000), Vec::<u32>::new());
        assert_eq!(l.hold(0, 0x100_0000, 9, 1), vec![0xa0, 0xb0]);
        l.hold(0, 0x100_0000, 3, 2);
        assert_eq!(l.get(a).unwrap().serial, 9);
        assert_eq!(l.held(&held(8)), (2, 0x30_0000));
        assert_eq!(l.held(&held(9)), (0, 0));
    }

    /// Run wa3's world-load burst: about 3,500 builder binds a frame over
    /// 782 new destination pieces (342 MB), one commit a frame, each
    /// command buffer completing a frame later; the world keeps streaming
    /// (new pieces every frame) for 120 frames. The 1024 MB bound holds
    /// with no refusal and never goes over: what is held is two frames'
    /// pieces. (With wa3's 16-frame pins it was 16 frames' worth: refused.)
    #[test]
    fn world_load_burst_holds_within_the_bound() {
        let mut l = Ledger::<()>::new(16384, 1024 * MB);
        let piece = 7 * PAGE;
        let mut next_at = 0x70_0000_0000usize;
        let (mut refused, mut over, mut peak) = (0, 0, 0);
        for frame in 0..120u32 {
            // The command buffer of this frame is number frame + 1; the
            // previous frame's completes during this one.
            let serial = u64::from(frame) + 1;
            let done = u64::from(frame.saturating_sub(1));
            let base = next_at;
            for i in 0..782 {
                match l.room(piece, true, done, &held(done)) {
                    Ok(Room { victims, over: o }) => {
                        over += o as u32;
                        for v in victims {
                            l.remove(v);
                        }
                        l.insert(next_at, piece, (), next_at, serial, frame);
                    }
                    Err(_) => refused += 1,
                }
                next_at += piece;
                let _ = i;
            }
            // 3,500 binds over this frame's pieces.
            for k in 0..3500usize {
                let at = base + (k % 782) * piece;
                l.hold(at, at + piece, serial, frame);
            }
            peak = peak.max(l.wired());
            assert!(
                l.held(&held(done)).1 <= 2 * 782 * piece,
                "frame {frame}: held more than two frames' pieces"
            );
        }
        assert_eq!((refused, over), (0, 0));
        assert!(peak <= 1024 * MB, "peak {} MB", peak / MB);
    }

    #[test]
    fn tail_log_gives_only_changed_slots() {
        let mut l = Ledger::<()>::new(10, 1 << 40);
        assert_eq!(l.changed_since(0), None, "a new mirror is written whole");
        let a = l.insert(0, MB, (), 0, 0, 0);
        let stamp = l.generation;
        assert_eq!(l.changed_since(stamp), Some(vec![]));
        let b = l.insert(MB, MB, (), 0, 0, 0);
        l.remove(a);
        assert_eq!(l.changed_since(stamp), Some(vec![a, b]));
        for i in 0..LOG_MAX as u32 + 2 {
            let n = l.insert(0x1000_0000 + i as usize * MB, MB, (), 0, 0, 0);
            l.remove(n);
        }
        assert_eq!(l.changed_since(stamp), None);
    }

    #[test]
    fn a_search_that_found_nothing_is_not_made_again() {
        let mut l = Ledger::<()>::new(100, 4 * MB);
        l.insert(0, 4 * MB, (), 1, 9, 0);
        assert_eq!(
            l.room(MB, true, 3, &held(3)),
            Ok(Room {
                victims: vec![],
                over: true
            })
        );
        for _ in 0..1000 {
            assert_eq!(
                l.room(MB, true, 3, &held(3)),
                Ok(Room {
                    victims: vec![],
                    over: true
                })
            );
        }
        assert_eq!(l.searches_saved.get(), 1000);
        // Another completion or another piece: searched again.
        assert_eq!(
            l.room(MB, false, 9, &held(9)).map(|r| r.victims),
            Ok(vec![1])
        );
    }

    #[test]
    fn structure_sizes_from_valid_headers_only() {
        let header = |w: [(usize, u32); 5]| {
            let mut h = [0u8; 64];
            for (i, v) in w {
                h[i..i + 4].copy_from_slice(&v.to_le_bytes());
            }
            h
        };
        // wa4's top level: version 6, 2055 x 64 B, 594 elements, nodes at 0x17b80, root 0x4035.
        assert_eq!(
            structure_size(&header([
                (0, 6),
                (4, 2055),
                (12, 594),
                (40, 0x17b80),
                (48, 0x4035)
            ])),
            Some(2055 * 64)
        );
        // Word 0 0, as wa10's top levels: valid; another version: not.
        assert_eq!(
            structure_size(&header([
                (0, 0),
                (4, 0x53bf),
                (12, 0x26b6),
                (40, 0x100),
                (48, 0x4035)
            ])),
            Some(0x53bf * 64)
        );
        assert_eq!(
            structure_size(&header([
                (0, 3),
                (4, 2055),
                (12, 594),
                (40, 0x17b80),
                (48, 0x4035)
            ])),
            None
        );
        // Sizes past 256 MiB, nodes outside, more elements than nodes: garbage.
        assert_eq!(
            structure_size(&header([
                (0, 6),
                (4, 0x7fff_ffff),
                (12, 5),
                (40, 0x100),
                (48, 1)
            ])),
            None
        );
        assert_eq!(
            structure_size(&header([(0, 6), (4, 100), (12, 5), (40, 0x10000), (48, 1)])),
            None
        );
        assert_eq!(
            structure_size(&header([(0, 6), (4, 100), (12, 500), (40, 0x100), (48, 1)])),
            None
        );
    }

    /// A build whose stages store anywhere: only the pages of the ranges
    /// recorded for it change; everything else (the title's CPU objects
    /// next to them included) is as it was. (The model of the GPU side: a
    /// store goes through iff its page is writable, as the translator's
    /// guard and the directory's read-only bit make it.)
    #[test]
    fn stray_builder_stores_change_nothing_outside_recorded_ranges() {
        const BASE: usize = 0x70_0000_0000;
        let mut memory = vec![0xc5u8; 64 * PAGE];
        let before = memory.clone();
        let mut builds = Builds::default();
        builds.record(BASE + 3 * PAGE + 0x100, 0x1800, BuildRange::Dest);
        builds.record(BASE + 10 * PAGE, 2 * PAGE, BuildRange::Scratch);
        builds.record(BASE + 20 * PAGE, PAGE, BuildRange::Source);
        let mut writes = Writes::default();
        // The stage is given its recorded addresses and some it was not.
        for given in [
            BASE + 3 * PAGE + 0x200,
            BASE + 10 * PAGE + 8,
            BASE + 20 * PAGE,
            BASE + 40 * PAGE,
        ] {
            if let Some((at, end, kind)) = builds.find(given)
                && kind.writes()
            {
                writes.insert(at & !(PAGE - 1), end.div_ceil(PAGE) * PAGE, 1);
            }
        }
        // Stores everywhere, as a builder fed garbage would make them.
        let mut x = 0x1234_5678u64;
        for _ in 0..100_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let at = BASE + (x as usize % memory.len());
            if writes.writable(at) {
                memory[at - BASE] = 0x11;
            }
        }
        let pages_of = |p: usize| p == 3 || p == 10 || p == 11;
        for (i, (m, b)) in memory.iter().zip(&before).enumerate() {
            if !pages_of(i / PAGE) {
                assert_eq!(
                    m,
                    b,
                    "byte {:#x} outside the recorded ranges' pages changed",
                    BASE + i
                );
            }
        }
        // The source and the unrecorded address were never writable.
        assert!(!writes.writable(BASE + 20 * PAGE) && !writes.writable(BASE + 40 * PAGE));
        // Once the command buffer completed, nothing stays writable.
        assert_eq!(writes.close(1).len(), 2);
        assert!(!writes.writable(BASE + 3 * PAGE + 0x200) && !writes.writable(BASE + 10 * PAGE));
    }

    #[test]
    fn recorded_builds_replace_overlapping_older_ones() {
        let mut b = Builds::default();
        b.record(0x1000, 0x1000, BuildRange::Dest);
        b.record(0x3000, 0x1000, BuildRange::Scratch);
        assert_eq!(b.find(0x1fff), Some((0x1000, 0x2000, BuildRange::Dest)));
        assert_eq!(b.find(0x2000), None);
        // The memory given to another build: the old range goes.
        b.record(0x1800, 0x2000, BuildRange::Postbuild);
        assert_eq!(b.find(0x1000), None);
        assert_eq!(
            b.find(0x3000),
            Some((0x1800, 0x3800, BuildRange::Postbuild))
        );
        assert_eq!(b.find(0x3900), None, "the scratch it overlapped went too");
        assert_eq!(b.len(), 1);
        b.record(0, 10, BuildRange::Dest);
        b.record(0x9000, 0, BuildRange::Dest);
        assert_eq!(b.len(), 1, "empty ranges and address 0 are not recorded");
    }

    #[test]
    fn write_ranges_merge_and_close_when_their_command_buffer_completes() {
        let mut w = Writes::default();
        w.insert(0, PAGE, 3);
        w.insert(PAGE, 2 * PAGE, 5);
        assert!(w.extend(0, 2 * PAGE, 4));
        assert_eq!(
            w.close(4),
            vec![],
            "merged: held to the later command buffer"
        );
        assert_eq!(w.close(5), vec![(0, 2 * PAGE)]);
        w.insert(4 * PAGE, 5 * PAGE, 9);
        w.forget(4 * PAGE + 10, 4 * PAGE + 20);
        assert!(!w.writable(4 * PAGE));
    }

    #[test]
    fn a_trap_report_names_the_builder_ranges_that_share_a_page_with_a_register() {
        const BASE: usize = 0x70_0000_0000;
        let mut builds = Builds::default();
        builds.record(BASE + 3 * PAGE + 0x100, 0x200, BuildRange::Dest);
        builds.record(BASE + 9 * PAGE, 16, BuildRange::Postbuild);
        let mut gprs = [0u64; 16];
        gprs[0] = (BASE + 3 * PAGE + 0x300) as u64; // rax: the first byte past the destination
        gprs[1] = (BASE + 3 * PAGE + 0x180) as u64; // rcx: inside it
        gprs[2] = (BASE + 9 * PAGE + 0x8000) as u64; // rdx: far past a post-build record, same page
        gprs[3] = (BASE + 10 * PAGE) as u64; // rbx: the next page: not exposed
        gprs[4] = (BASE + 3 * PAGE + 0x180) as u64; // rsp: never reported
        gprs[5] = 0x1234; // rbp: no address
        let lines = register_lines(&builds, &gprs);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(
            lines[0].starts_with("rax=")
                && lines[0].contains("0x0 bytes PAST THE END of Dest range"),
            "{lines:?}"
        );
        assert!(
            lines[1].starts_with("rcx=") && lines[1].contains("INSIDE Dest range"),
            "{lines:?}"
        );
        assert!(
            lines[2].starts_with("rdx=")
                && lines[2].contains("0x7ff0 bytes PAST THE END of Postbuild range"),
            "{lines:?}"
        );
        assert_eq!(register_lines(&builds, &[0; 16]), ["none"]);
    }

    #[test]
    fn float_data_in_pointers_is_recognised() {
        assert!(
            looks_like_float(0x7fc0_0000_80b4_0278),
            "wa7: a float NaN on top"
        );
        assert!(
            looks_like_float(0x7c00_7c00_fc00_fc08),
            "wa6: half-float infinities"
        );
        assert!(!looks_like_float(0x0000_0083_ed34_0100));
        assert!(!looks_like_float(0x0000_7000_0000_0000));
    }

    #[test]
    fn a_fault_names_the_recorded_ranges_around_it_even_replaced_ones() {
        let mut b = Builds::default();
        b.record(0x1_0000, 0x1000, BuildRange::Scratch);
        b.record(0x1_0800, 0x1000, BuildRange::Dest);
        // The scratch was replaced by the destination, but the history has both.
        assert_eq!(b.find(0x1_0100), None);
        let near = b.covering(0x1_0100, 0x1_0108);
        assert_eq!(near, vec![(0x1_0000, 0x1_1000, BuildRange::Scratch, 1)]);
        assert_eq!(b.covering(0x1_0900, 0x1_0908).first().map(|r| r.3), Some(2));
    }

    /// A piece over a mapping the memory service replaced is among those
    /// `drain_replaced` evicts (the ledger's overlap search).
    #[test]
    fn pieces_over_a_replaced_mapping_are_found() {
        let mut l = Ledger::<()>::new(10, 1 << 40);
        let a = l.insert(0x70_0000_0000, 2 * MB, (), 1, 0, 0);
        let _b = l.insert(0x70_0040_0000, 2 * MB, (), 2, 0, 0);
        assert_eq!(
            l.overlapping(0x70_0010_0000, 0x70_0010_0000 + PAGE),
            vec![a]
        );
    }

    #[test]
    fn inputs_merge_and_never_take_a_writers_range() {
        let mut b = Builds::default();
        b.record(0x10_000, 0x1000, BuildRange::Dest);
        // An input over the destination is not recorded.
        b.record(0x10_800, 0x1000, BuildRange::Source);
        assert_eq!(
            b.find(0x10_900),
            Some((0x10_000, 0x11_000, BuildRange::Dest))
        );
        assert_eq!(b.find(0x11_400), None);
        // A vertex buffer two builds share: one range.
        b.record(0x20_000, 0x1000, BuildRange::Source);
        b.record(0x20_800, 0x1000, BuildRange::Source);
        assert_eq!(
            b.find(0x20_100),
            Some((0x20_000, 0x21_800, BuildRange::Source))
        );
        // A writer over an input takes it.
        b.record(0x20_400, 0x100, BuildRange::Scratch);
        assert_eq!(b.find(0x20_100), None);
    }

    #[test]
    fn a_fault_in_a_recorded_structure_is_mapped_not_refused() {
        let mut b = Builds::default();
        b.record(0x745c_c38e_00, 0x2_c800, BuildRange::Dest);
        let at = 0x745c_c400_00;
        assert_eq!(
            fault_range(None, b.find(at)),
            Some((0x745c_c38e_00, 0x745c_c38e_00 + 0x2_c800))
        );
        assert_eq!(
            fault_range(Some((0x10, 0x20)), b.find(at)),
            Some((0x10, 0x20)),
            "a title buffer first"
        );
        assert_eq!(fault_range(None, b.find(0x1)), None);
    }

    /// Structures stay live however many builds come after them, unless a
    /// later destination overlaps them or their memory is replaced; scratch
    /// and inputs never take them away.
    #[test]
    fn live_structures_have_no_ring_limit() {
        let mut b = Builds::default();
        b.record(0x1000_0000, 0x1_0000, BuildRange::Dest);
        for i in 0..(BUILDS_MAX + HISTORY + 10) {
            let at = 0x2000_0000 + i * 0x100;
            b.record(
                at,
                0x80,
                if i % 2 == 0 {
                    BuildRange::Scratch
                } else {
                    BuildRange::Source
                },
            );
        }
        // Scratch over the structure itself does not drop it.
        b.record(0x1000_8000, 0x100, BuildRange::Scratch);
        assert_eq!(b.structure(0x1000_0100), Some((0x1000_0000, 0x1001_0000)));
        // A rebuild overlapping it replaces it; replaced memory drops it.
        b.record(0x1000_4000, 0x2_0000, BuildRange::Dest);
        assert_eq!(b.structure(0x1000_0100), None);
        assert_eq!(b.structure(0x1000_4100), Some((0x1000_4000, 0x1002_4000)));
        b.released(0x1001_0000, 0x1001_1000);
        assert_eq!(b.structure(0x1000_4100), None);
    }

    /// Pieces of live structures touched every frame do not age out; others do.
    #[test]
    fn structure_pieces_do_not_thrash_at_remap() {
        // A structure piece, untouched by any bind for longer than the age limit.
        assert!(!ages_out(false, false, false, true, 10_000, 600));
        // Not dead for lying in no title buffer while it is a structure.
        assert!(!ages_out(false, false, false, true, 0, 600));
        // An ordinary fault piece ages out; a dead one goes; a busy one never.
        assert!(ages_out(false, false, false, false, 600, 600));
        assert!(ages_out(false, false, true, false, 0, 600));
        assert!(!ages_out(true, false, true, false, 10_000, 600));
        // Under the bound, the ledger evicts nothing for a working set touched every frame.
        let mut l = Ledger::<()>::new(4096, 1024 << 20);
        for i in 0..200 {
            l.insert(0x70_0000_0000 + i * (2 << 20), 2 << 20, (), i, 0, 0);
        }
        for frame in 0..100 {
            assert_eq!(
                l.room(2 << 20, false, frame, &|_| false)
                    .map(|r| r.victims.len()),
                Ok(0)
            );
        }
    }

    /// wa21's first world frame, in work: hundreds of thousands of builds
    /// (destinations, scratch, inputs) with no structure ever leaving: the
    /// overlap searches stay O(1) a record (entries visited, not time).
    #[test]
    fn records_cost_constant_work_however_many_structures_live() {
        let mut b = Builds::default();
        let n = 200_000usize;
        for i in 0..n {
            let at = 0x70_0000_0000 + i * 0x1_0000;
            b.record(at, 0x8000, BuildRange::Dest);
            b.record(
                0x80_0000_0000 + (i % 64) * 0x10_0000,
                0x10_0000,
                BuildRange::Scratch,
            );
            b.record(0x90_0000_0000 + i * 0x100, 0x80, BuildRange::Source);
        }
        assert_eq!(b.structures(), n);
        let per_record = b.steps.get() as f64 / (3 * n) as f64;
        assert!(per_record < 3.0, "{per_record} entries visited a record");
        // Faults into the structures: a lookup each.
        for i in (0..n).step_by(97) {
            assert!(b.structure(0x70_0000_0000 + i * 0x1_0000 + 0x10).is_some());
        }
    }

    /// The path the log line takes at a builder stage (an unrecorded address,
    /// then a recorded one, then the line's counts), on one thread, under a
    /// timeout: a lock taken twice fails the test instead of hanging it.
    #[test]
    fn the_log_lines_counts_take_the_build_lock_once() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            record_build(0, 0x7_4000_0000, 0x1000);
            let unrecorded = BUILDS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .find(0x7_4c04_2861);
            let recorded = BUILDS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .find(0x7_4000_0010);
            let counts = builds_counts();
            let line = format!("{:?} {:?} {} {}", unrecorded, recorded, counts.0, counts.1);
            let _ = tx.send(line);
        });
        let line = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the build lock was taken twice on one thread");
        assert!(line.starts_with("None Some("));
    }
}

/// Bytes of title memory the directory has mapped for ray programs (for the census).
pub(crate) fn wired_bytes(host: &Host) -> usize {
    get(host)
        .and_then(|d| d.try_lock().ok().map(|d| d.ledger.wired()))
        .unwrap_or(0)
}
