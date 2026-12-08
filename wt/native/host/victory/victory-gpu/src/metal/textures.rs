//! Host textures: the Metal side of the title's texture resources.
//!
//! A title texture is console memory in a tiled layout plus a description.
//! Its host texture is made the first time the backend needs it (a clear, a
//! render target binding, a copy, a present; later a draw that samples it),
//! not when the title creates the resource: the title creates far more
//! than a frame touches.
//!
//! Two kinds, by the description's flags:
//! * render targets, depth buffers and unordered-access textures: their
//!   contents exist on the host alone (private storage);
//! * everything else is filled by the title in its own memory: the host
//!   texture is shared storage, uploaded from that memory through
//!   `victory_formats`' detiling ([`HostTexture::upload`]) and uploaded
//!   again when the runtime says the memory was written
//!   ([`memory_written`]).
//!
//! shortcut: there is no write watch on this host yet. The runtime's
//! writes (file reads, streaming) mark a texture stale; the title's own
//! are found by looking at the memory of textures draws read
//! ([`HostTexture::for_draw`]), some frames late and not always.
//! shortcut: what the host renders is not tiled back into title memory; a
//! title that reads a render target's memory with the CPU sees zeros.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLAllocation, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLHazardTrackingMode, MTLHeap,
    MTLHeapDescriptor, MTLHeapType, MTLOrigin, MTLPixelFormat, MTLPurgeableState, MTLRegion,
    MTLResidencySet, MTLResidencySetDescriptor, MTLResourceOptions, MTLSize, MTLStorageMode,
    MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};

use super::format::{self, Class, Format};
use super::{Host, Shared, Texture};
use crate::descriptor::RtvRecord;
use crate::object::This;
use crate::resource::ResourceDesc;

const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;
const RENDER_TARGET: u32 = 1;
const DEPTH: u32 = 2;
const UNORDERED: u32 = 4;

pub(crate) struct HostTexture {
    /// For the memory census: how often it was handed out as an attachment
    /// ([`target`], [`subresource_target`]) and as any view ([`HostTexture::view`],
    /// [`HostTexture::shaped_view`]; attachments included), and the frame of the
    /// last of either (0: never).
    pub(crate) uses: [std::sync::atomic::AtomicU32; 3],
    /// The Metal texture, once made: at once for a texture the title fills,
    /// at its first use ([`HostTexture::texture`]) for a host-only one
    /// (`XH_GPU_LAZY_TARGETS`, on unless `0`: run wg1 had 1,155 MB of 687
    /// host-only textures never used, among them eight 3840x2160 targets the
    /// title never draws into at our resolution). Private: every path to the
    /// Metal object goes through the accessor, which makes it.
    made: std::sync::OnceLock<Texture>,
    /// What making it later needs (taken when made).
    lazy: Mutex<Option<Lazy>>,
    pub(crate) format: Format,
    /// Metal texture type (kept here so lazy-alias checks never force-materialize `made`).
    pub(crate) kind: MTLTextureType,
    /// Whether this texture is created with `MTLTextureUsage::PixelFormatView`.
    pixel_format_view: bool,
    /// The title's format number.
    pub(crate) dxgi: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Depth of a 3D texture, else 1.
    pub(crate) depth: u32,
    /// Array slices (1 for 3D).
    pub(crate) slices: u32,
    pub(crate) mips: u32,
    pub(crate) samples: u32,
    /// A target, depth buffer or unordered-access texture: what it holds
    /// was put there by the host.
    pub(crate) host_only: bool,
    /// `XH_GPU_DEPTH_TWIN`: the 16-bit twin of a depth texture the title
    /// also writes as unordered access ([`super::plane`]).
    pub(crate) twin: Option<super::plane::Twin>,
    /// Lazily-allocated `R16Uint`/`R16Unorm` UAV twin for `R16_TYPELESS` (`dxgi == 53`)
    /// depth+UAV textures (e.g. local-light 6-face shadow maps copied via compute).
    pub(crate) depth_uav_twin: Option<super::plane::LazyDepthTwin>,
    desc: ResourceDesc,
    /// The title memory it was described over.
    memory: usize,
    state: Mutex<State>,
    /// The first mip level the last upload filled (a streamed texture's
    /// title memory holds its smaller levels only; the larger ones on the
    /// host hold whatever the GPU's memory held: sampling is clamped to
    /// this level).
    resident_from: std::sync::atomic::AtomicU32,
    /// The title's largest levels left out on the host
    /// (`XH_GPU_TEXTURE_MAX`): host level n is the title's level n + skip.
    pub(crate) skip: u32,
    /// The texture's own `Arc`, once it is in one of the tables.
    me: std::sync::OnceLock<std::sync::Weak<HostTexture>>,
    /// The frame a draw last read it in (for [`HostTexture::next_start`]: a
    /// texture nothing has read for long may be one the title let go of).
    seen: std::sync::atomic::AtomicU32,
    /// The title released the resource: heap entries still holding the
    /// texture (the title leaves its records in the heap) let go of it
    /// ([`HostTexture::gone`]).
    gone: std::sync::atomic::AtomicBool,
    /// The levels left out for the cap alone (`XH_GPU_TEXTURE_MAX`);
    /// `skip` is larger when the title's memory held fewer levels than
    /// that when the texture was made ([`first_resident`]).
    cap_skip: u32,
    /// Made with more levels left out than the cap says, for the budget
    /// ([`pressure_levels`]): made again when the budget has room.
    degraded: bool,
    /// Made with its small levels only ([`by_use`]), and whether it could
    /// be (it has levels above the floor); the bytes it takes at the cap.
    demoted: bool,
    can_demote: bool,
    full_bytes: u64,
    /// The frame a draw last read it in ([`Self::for_draw`], [`Self::touch_use`]);
    /// unlike `last_use_frame`, not set by an upload.
    drawn: std::sync::atomic::AtomicU32,
    /// The levels the title's memory holds are no longer the ones the host
    /// texture was made for (a larger one arrived and there is no room for
    /// it, or the memory went away): whoever holds the texture looks it up
    /// again and gets one made anew ([`HostTexture::remake`]).
    remake: std::sync::atomic::AtomicBool,
    /// A view placed over the memory of a texture the host writes
    /// ([`HostTexture::alias`]): that texture, of which this one's Metal
    /// texture is a view in another format.
    source: Option<Arc<HostTexture>>,
    /// Where the title's levels lie in its memory, start and end in
    /// bytes from the texture's start, by the title's level; the levels in
    /// the mip tail and all of a texture this cannot say it of are left out.
    ranges: std::sync::OnceLock<Vec<(usize, usize)>>,
    /// [`HostTexture::memory_range`], worked out once.
    span: std::sync::OnceLock<(usize, usize)>,
    /// What the texture would take at caps of 256, 512, 1024 and 2048 texels
    /// and uncapped (`CENSUS`); zeros for what the host fills itself.
    census: [u64; 5],
    /// The same for the levels the title's memory held when it was made.
    census_resident: [u64; 5],
    /// Lock-free mirror of `!host_only && !state.current && !state.host_wrote`
    /// so `heaps::look_at_held` and `for_draw` avoid locking 27,000 mutexes/frame.
    stale_flag: std::sync::atomic::AtomicBool,
    /// Set when a mapping or DirectStorage write lands in `[used_end, cap_end)`
    /// above the levels a cramped texture (`skip > cap_skip`) currently holds,
    /// waking `heaps::look_at_held` on the very next frame without marking the
    /// existing small levels stale.
    mip_arrived: std::sync::atomic::AtomicBool,
    /// Lock-free mirror of `host_only || state.host_wrote`.
    host_wrote_flag: std::sync::atomic::AtomicBool,
    /// Monotonic counter bumped on each upload to discard stale async GPU fingerprints.
    upload_gen: std::sync::atomic::AtomicU32,
    /// Frame when `for_draw` last checked this texture (fast-path skip on repeat draws).
    last_draw_frame: std::sync::atomic::AtomicU32,
    /// Frame when this texture was last created, bound, uploaded, or drawn
    /// (never touched by background `for_kept_look` scans, so LRU eviction
    /// accurately separates active textures from cold off-screen ones).
    last_use_frame: std::sync::atomic::AtomicU32,
    /// Set true once LRU eviction selects this texture for removal; its bytes
    /// are immediately credited to `EVICTING_BYTES` while the Metal allocation
    /// stays safely alive in `GRAVEYARD`/`residency.leaving` until GPU completion.
    evicted: std::sync::atomic::AtomicBool,
    /// Exact Metal allocated bytes owned by this texture (from
    /// `heapTextureSizeAndAlignWithDescriptor().size` for `MTLHeap`-backed
    /// textures, or `MTLTexture::allocatedSize()` for standalone allocations).
    alloc_bytes: AtomicU64,
    /// True when backed by `TextureHeapPool`'s queue-resident `MTLHeap`s
    /// (already resident via the pool's `MTLResidencySet`; `heaps.rs` must not
    /// also add the individual sub-allocated texture to a mirror residency set).
    heap_resident: AtomicBool,
    /// Frame when this texture's Metal backing was materialized (0: not yet made).
    made_frame: std::sync::atomic::AtomicU32,
    /// True when an idle `host_only` texture's physical backing was reclaimed
    /// via `MTLResource::setPurgeableState(MTLPurgeableState::Empty)`. Restored
    /// transparently to `NonVolatile` + zero-cleared on next access.
    purged: AtomicBool,
    /// True once any SRV, UAV, or Placed view has been created for this texture
    /// (used by `XH_GPU_DONT_CARE_STORE=1` so render-pass store elision knows
    /// whether bindless shaders could sample this attachment across passes).
    shader_viewed: AtomicBool,
    /// True when another `HostTexture` aliases this texture's memory (`Self::alias`).
    aliased: AtomicBool,
    /// Metadata for zero-clearing a `host_only` texture if restored after purge.
    zero_meta: Option<(Class, (u32, u32, u32), bool)>,
}

#[derive(Default)]
struct State {
    /// Views of the texture in other formats, made on demand.
    views: Vec<(MTLPixelFormat, Texture)>,
    /// Views of some of its levels and slices, as a type, in a format and
    /// component swizzle: one object per distinct view, however many
    /// descriptors name it (each is a resource the draws that may read it
    /// have to name).
    shaped: Vec<([usize; 7], Texture)>,
    /// Title memory was uploaded, and has not been written since.
    current: bool,
    /// The host wrote it (a clear, a copy): title memory is not its source
    /// any more.
    host_wrote: bool,
    /// A sparse checksum of the title's memory when it was last uploaded
    /// or looked at ([`HostTexture::for_draw`]).
    print: Option<u64>,
    /// GPU-computed hash (`detile::fingerprint_batch`) over `arena` slabs.
    gpu_print: Option<u64>,
    /// `XH_GPU_PIECEWISE_STRIPES`: the checksum of a few stripes of the memory at
    /// the last look, and the looks since the last whole one ([`stripes::decide`]).
    stripes: Option<u64>,
    stripe_looks: u32,
    /// `XH_GPU_FINGERPRINT_FAST=check`: the checksum as it decides and the fast
    /// one, of the same bytes at the last look ([`fast::compare`]).
    fast_pair: Option<(u64, u64)>,
    /// The frame the memory was last looked at in, and after how many
    /// frames it is looked at again (1 for a texture just seen rewritten).
    looked: u32,
    every: u32,
    /// How often it was seen rewritten.
    changes: u32,
    /// The frame the next level up of a partly resident texture was last
    /// looked for in ([`HostTexture::next_level_arrived`]), and after how
    /// many frames it is looked for again (more after an upload that the
    /// look asked for found no more levels than before).
    probed: u32,
    probe_every: u32,
    /// The frame an upload last failed in, and for how many frames it is
    /// not tried again.
    failed: u32,
    retry: u32,
    /// The frame a larger level than the host texture has room for was
    /// first seen in (0: none seen).
    grew: u32,
}

/// What an upload did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Uploaded {
    /// The first mip level that had memory (streamed textures have their
    /// small levels only).
    pub(crate) first_level: u32,
    pub(crate) subresources: u32,
    pub(crate) bytes: u64,
    /// Whether any byte of the title's memory was not zero.
    pub(crate) nonzero: bool,
}

#[cfg(test)]
thread_local! {
    static TEST_TEXTURE_MAX: std::cell::Cell<Option<Option<u32>>> = const { std::cell::Cell::new(None) };
    static TEST_RESIDENT_ONLY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `XH_GPU_TEXTURE_MAX`: the largest size a title-filled texture keeps.
fn texture_max() -> Option<u32> {
    #[cfg(test)]
    if let Some(v) = TEST_TEXTURE_MAX.with(|c| c.get()) {
        return v;
    }
    static MAX: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("XH_GPU_TEXTURE_MAX")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&m| m >= 16)
    })
}

/// A switch that is on unless set to `0`.
fn default_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v.trim() != "0")
}

/// `XH_GPU_TEXTURE_ZERO_LEVELS` (on; `0`: off): a level whose bytes in title
/// memory are all zero was mapped but not written yet (the title maps the
/// pages of a streamed texture, then fills them), and is not resident.
fn zero_levels() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| default_on("XH_GPU_TEXTURE_ZERO_LEVELS"))
}

/// `XH_GPU_TEXTURE_PROBE` (on; `0`: off): a partly resident texture is
/// looked at every few frames for the next level up having arrived.
fn probing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| default_on("XH_GPU_TEXTURE_PROBE"))
}

/// `XH_GPU_TEXTURE_NEIGHBOUR=1` (off): levels of a texture that lie where
/// another texture the title placed starts are that one's bytes, not its
/// own (the title packs the next texture where the larger levels of a
/// streamed one would be): not resident.
fn neighbour_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_TEXTURE_NEIGHBOUR").is_ok_and(|v| v.trim() == "1"))
}

/// A texture another one's level may lie behind was read by a draw within
/// this many frames.
const NEIGHBOUR_FRAMES: u32 = 600;

/// `XH_GPU_TEXTURE_MAX_KB=<kib>`: the most a title-filled texture keeps on
/// the host, in KiB of texels as the title stores them: its largest levels
/// are left out until it fits (a block-compressed texture keeps more texels
/// than an uncompressed one for the same bytes). Together with
/// `XH_GPU_TEXTURE_MAX`, whichever leaves out more.
fn texture_max_kib() -> Option<u64> {
    static MAX: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("XH_GPU_TEXTURE_MAX_KB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&m| m >= 4)
    })
}

/// `XH_GPU_TEXTURE_USED_ONLY` (on by default; `0`: off): of a texture made with
/// its largest levels left out (`skip`), only the memory of the levels it
/// has is read for an upload and for the checksum, and only writes to that
/// memory make it stale. The title's layout puts the largest level last: a
/// texture capped at 256 texels from 1,024 holds 6% of its memory, and each
/// stream-in of its top level (written in place after the small ones) made
/// all of it stale, read all of it, and uploaded the same levels again.
fn used_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| default_on("XH_GPU_TEXTURE_USED_ONLY"))
}

/// Bytes of title memory read for uploads, and bytes of the whole textures
/// that were not read ([`used_only`]).
pub(crate) static UPLOAD_READ: AtomicU64 = AtomicU64::new(0);
pub(crate) static UPLOAD_NOT_READ: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_ALIASES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `XH_GPU_PLACED_ALIAS` (on by default; `0`: off): see [`HostTexture::alias`].
fn aliases() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ALIASES.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !cfg!(test) && *ON.get_or_init(|| default_on("XH_GPU_PLACED_ALIAS"))
}

/// The title's textures the host writes, by the start of their memory
/// (the resource), and how many placed views became views of one.
static WRITTEN: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
/// Non-`host_only` textures written on the GPU (e.g. baked ped BC7/BC5
/// decoration textures), keyed by title memory address so `View::Placed` aliases
/// find the GPU-baked Metal texture instead of reading empty CPU memory.
static WRITTEN_HOST: Mutex<BTreeMap<usize, std::sync::Weak<HostTexture>>> =
    Mutex::new(BTreeMap::new());
pub(crate) static ALIASES: AtomicU64 = AtomicU64::new(0);

/// Whether a texture the host writes starts at `address` (a view placed
/// there is a view of it: [`HostTexture::alias`]).
pub(crate) fn host_written_at(address: u64) -> bool {
    aliases()
        && (lock(&WRITTEN).contains_key(&(address as usize))
            || lock(&WRITTEN_HOST)
                .get(&(address as usize))
                .and_then(|w| w.upgrade())
                .is_some_and(|t| !t.gone()))
}

const NOT_READABLE: &str = "its memory is not readable";
/// Frames a larger level has to have been there before the texture is made
/// again for it.
const SETTLE_FRAMES: u32 = 6;
/// Why [`HostTexture::make`] made nothing for a texture the title holds no
/// memory for now: not a refusal to remember, it is asked again.
pub(crate) const NOT_RESIDENT: &str = "the title holds no memory for it now";

thread_local! {
    /// [`of`] or [`placed`] on this thread answered none for [`NOT_RESIDENT`].
    static WAITS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether [`of`] or [`placed`] answered none on this thread, since this
/// was last asked, because the title holds no memory for the texture now.
pub(crate) fn take_not_resident() -> bool {
    WAITS.with(|w| w.replace(false))
}

/// `XH_GPU_TEXTURE_RESIDENT` (on by default; `0`: every level of every
/// texture, as before): see [`HostTexture::make`].
fn resident_only() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_RESIDENT_ONLY.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !cfg!(test) && *ON.get_or_init(|| default_on("XH_GPU_TEXTURE_RESIDENT"))
}

enum Residency {
    /// Nothing can be said from the layout: as if all were there.
    Unknown,
    /// Not even the smallest levels.
    None,
    /// The title's levels from this one on.
    From(u32),
}

/// Contiguous readable bytes starting at `at` (clamped to `want`) answered
/// directly from `VM`'s segment map with zero syscalls; `None` if `at` lies
/// outside VM-managed memory (caller falls back to `crate::null::read_into`).
fn vm_readable_bytes(at: usize, want: usize) -> Option<usize> {
    if at == 0 || want == 0 {
        return Some(0);
    }
    match xenora_host::services::memory::vm::readable_run(at, want) {
        xenora_host::services::memory::vm::VmReadable::Readable { hi, .. } => {
            Some(hi.saturating_sub(at))
        }
        xenora_host::services::memory::vm::VmReadable::Unreadable => Some(0),
        xenora_host::services::memory::vm::VmReadable::Unmanaged => None,
    }
}

/// Whether the byte range `[addr, addr + len)` holds any non-zero byte, without
/// copying the whole mip into a heap buffer. Probes start, middle and end first
/// (~ns for resident mips); scans in 4 KiB stack chunks only if all three probes
/// are zero. Unreadable bytes count as non-zero (conservatively keeping the mip
/// resident, matching the CPU path).
fn memory_range_nonzero(addr: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let probe = |off: usize| -> bool {
        let take = (len - off).min(64);
        let mut buf = [0u8; 64];
        !crate::null::read_into((addr + off) as *const u8, &mut buf[..take])
            || buf[..take].iter().any(|&b| b != 0)
    };
    if probe(0) {
        return true;
    }
    if len > 64 {
        let mid = (len / 2).saturating_sub(32);
        if probe(mid) || probe(len - 64) {
            return true;
        }
    }
    if len <= 192 {
        return false;
    }
    let mut chunk = [0u8; 4096];
    let mut off = 64;
    let end = len - 64;
    while off < end {
        let take = (end - off).min(chunk.len());
        if !crate::null::read_into((addr + off) as *const u8, &mut chunk[..take])
            || chunk[..take].iter().any(|&b| b != 0)
        {
            return true;
        }
        off += take;
    }
    false
}

/// The first level of the texture `desc` describes at `memory` that the
/// title's memory holds: the smaller a level the nearer the start it lies,
/// so that is the first one whose last byte can be read (answered from `VM`
/// with zero syscalls for managed memory, or one kernel read per level tried
/// for unmanaged memory).
fn first_resident(desc: &ResourceDesc, memory: usize) -> Residency {
    // Fast zero-syscall check via VM's segment map first.
    let vm_first = vm_readable_bytes(memory, 1);
    if vm_first == Some(0) {
        return Residency::None;
    }
    let readable = |at: usize| {
        let mut byte = [0u8; 1];
        crate::null::read_into(at as *const u8, &mut byte)
    };
    if vm_first.is_none() && !readable(memory) {
        return Residency::None;
    }
    let Some(layout) = crate::resource::texture_layout(desc) else {
        return Residency::Unknown;
    };
    let layout = &layout.planes[0].layout;
    if !layout.addressable() || layout.size == 0 {
        return Residency::Unknown;
    }
    let vm_avail = if vm_first.is_some() {
        usize::try_from(layout.size)
            .ok()
            .and_then(|sz| vm_readable_bytes(memory, sz))
    } else {
        None
    };
    let mut larger = u64::MAX;
    for level in 0..layout.mips.len().max(1) as u32 {
        let have = layout.bytes_from(level);
        // (No smaller than the level before: the levels that share the
        // first block, or a layout whose slices each hold their chain.)
        if have == 0 || have >= larger {
            break;
        }
        if let Some(avail) = vm_avail {
            if usize::try_from(have).is_ok_and(|h| h <= avail) {
                return Residency::From(level);
            }
        } else if usize::try_from(have).is_ok_and(|have| readable(memory + have - 1)) {
            return Residency::From(level);
        }
        larger = have;
    }
    Residency::None
}

/// Bytes of the levels `skip..mips` of a texture of this shape in `format`.
fn level_bytes(
    format: &Format,
    (width, height, depth, slices, mips): (u32, u32, u32, u32, u32),
    skip: u32,
) -> u64 {
    let Some(element) = format::texel_bytes(format.metal) else {
        return 0;
    };
    let block = if format.class == Class::Block { 4 } else { 1 };
    let sum: u64 = (skip..mips)
        .map(|l| {
            let (w, h, d) = (
                (width >> l).max(1),
                (height >> l).max(1),
                (depth >> l).max(1),
            );
            u64::from(w.div_ceil(block)) * u64::from(h.div_ceil(block)) * u64::from(d) * element
        })
        .sum();
    sum * u64::from(slices)
}

/// Levels to leave out for a cap of `max` texels (0: none) and of `kib`
/// KiB (0: none).
fn skip_for(format: &Format, shape: (u32, u32, u32, u32, u32), max: u32, kib: u64) -> u32 {
    let (width, height, _, _, mips) = shape;
    let mut skip = 0;
    while skip + 1 < mips
        && ((max != 0 && (width.max(height) >> skip) > max)
            || (kib != 0 && level_bytes(format, shape, skip) > kib << 10))
    {
        skip += 1;
    }
    skip
}

/// Bytes the title-filled host textures alive would take at the caps of
/// `HostTexture::census`.
pub(crate) static CENSUS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// The same at the levels the title's memory holds now at the time the
/// texture was made (`first_resident`): what raising the cap would really
/// cost. (`CENSUS` counts every level the shape has, held or not, and
/// said 8.3 GB at 1,024 texels in run qi6.) And how many textures have
/// levels above 256 texels resident.
pub(crate) static CENSUS_RESIDENT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(crate) static ABOVE_256: AtomicU64 = AtomicU64::new(0);
/// Whole-heap passes that did not make a texture a slot names because the
/// budget (`XH_GPU_HEAP_TEXTURE_MB`) was used up (counted per slot look).
pub(crate) static OVER_BUDGET: AtomicU64 = AtomicU64::new(0);
/// The budget of title-filled host textures in bytes (`XH_GPU_HEAP_TEXTURE_MB`,
/// set by the heap mirror; 0: not known yet), what [`pressed`] and
/// [`relieved`] measure the live bytes against.
pub(crate) static BUDGET_BYTES: AtomicU64 = AtomicU64::new(0);
/// Textures made with more levels left out than the cap says because the
/// budget was nearly used up, and made again for their levels once it was
/// not.
pub(crate) static DEGRADED: AtomicU64 = AtomicU64::new(0);
pub(crate) static UPGRADED: AtomicU64 = AtomicU64::new(0);

/// Bytes of title-filled host textures currently evicted by LRU and awaiting
/// GPU command buffer completion before their `HostTexture::drop` reclaims them.
pub(crate) static EVICTING_BYTES: AtomicU64 = AtomicU64::new(0);
/// Cumulative title-filled textures and bytes evicted by LRU.
pub(crate) static EVICTED_COUNT: AtomicU64 = AtomicU64::new(0);
pub(crate) static EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Effective title-filled live bytes, excluding textures already evicted by LRU
/// that are only kept alive in `GRAVEYARD`/`residency.leaving` until the GPU
/// finishes in-flight command buffers.
pub(crate) fn effective_filled_bytes() -> u64 {
    FILLED_LIVE_BYTES
        .load(Relaxed)
        .saturating_sub(EVICTING_BYTES.load(Relaxed))
}

/// Whether `live.saturating_sub(evicting)` is at or above 96% of `budget`.
pub(crate) fn is_pressed(live: u64, evicting: u64, budget: u64) -> bool {
    budget != 0 && live.saturating_sub(evicting) >= budget / 100 * 96
}

/// Whether `live.saturating_sub(evicting)` is strictly below 85% of `budget`
/// (cleanly below the 88% LRU eviction low-water mark so LRU eviction does not
/// immediately trigger a degraded-mip upgrade storm that refills VRAM back to 98%).
pub(crate) fn is_relieved(live: u64, evicting: u64, budget: u64) -> bool {
    budget != 0 && live.saturating_sub(evicting) < budget / 100 * 85
}

/// Whether the title-filled host textures use 96% of the budget or more
/// (hysteresis upper bound above the 88% LRU low-water mark and 85% relief mark).
pub(crate) fn pressed() -> bool {
    is_pressed(
        FILLED_LIVE_BYTES.load(Relaxed),
        EVICTING_BYTES.load(Relaxed),
        BUDGET_BYTES.load(Relaxed),
    )
}

/// Whether they use less than 85% of it (strictly below the 88% post-LRU
/// low-water mark so mip recovery only runs once VRAM genuinely eases).
fn relieved() -> bool {
    is_relieved(
        FILLED_LIVE_BYTES.load(Relaxed),
        EVICTING_BYTES.load(Relaxed),
        BUDGET_BYTES.load(Relaxed),
    )
}

/// `XH_GPU_TEXTURE_MIN_EVICT_AGE=<frames>` (default 8): minimum age in frames
/// before LRU eviction may touch a warm texture during production runs.
#[cfg(not(test))]
fn min_evict_age() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_TEXTURE_MIN_EVICT_AGE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(8)
    })
}

/// Candidate for LRU eviction of a cold title-filled texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EvictCandidate {
    pub(crate) key: usize,
    pub(crate) last_use: u32,
    pub(crate) bytes: u64,
}

/// Picks least-recently-used texture keys to evict until `target_bytes` is
/// freed. Never evicts textures used within the last `fallback_age` frames
/// (currently on-screen / in-flight). Prefers textures unused for at least
/// `min_age` frames, sorted oldest-first (ties broken largest-first), and falls
/// back to `[fallback_age, min_age)` only if older textures do not cover
/// `target_bytes`.
pub(crate) fn select_lru_evictions(
    candidates: &mut [EvictCandidate],
    now_frame: u32,
    target_bytes: u64,
    min_age: u32,
    fallback_age: u32,
) -> Vec<usize> {
    if target_bytes == 0 || candidates.is_empty() {
        return Vec::new();
    }
    #[cfg(not(test))]
    let (min_age, fallback_age) = (min_age.max(30), fallback_age.max(min_evict_age()));
    let age_of = |c: &EvictCandidate| now_frame.saturating_sub(c.last_use);
    // Partition into cold (>= min_age) and warm ([fallback_age, min_age)),
    // skipping hot (< fallback_age) unconditionally.
    candidates.sort_unstable_by(|a, b| {
        let a_age = age_of(a);
        let b_age = age_of(b);
        let a_cold = a_age >= min_age;
        let b_cold = b_age >= min_age;
        b_cold
            .cmp(&a_cold)
            .then_with(|| a.last_use.cmp(&b.last_use))
            .then_with(|| b.bytes.cmp(&a.bytes))
    });
    let mut chosen = Vec::new();
    let mut freed = 0u64;
    for c in candidates.iter() {
        if age_of(c) < fallback_age {
            continue;
        }
        chosen.push(c.key);
        freed = freed.saturating_add(c.bytes);
        if freed >= target_bytes {
            break;
        }
    }
    chosen
}

/// `XH_GPU_TEXTURE_PRESSURE=<levels>` (default 1; `0`: off): while the
/// title-filled host textures use 95% of the budget (`XH_GPU_HEAP_TEXTURE_MB`),
/// a texture made for a slot is made with this many more levels left out
/// than the cap says (one is a quarter of the bytes: 128 texels a side for
/// a cap of 256). Without it the slot gets no texture at all and the
/// surface is black (run qi6: the budget was full from frame 1,582, 400,000
/// slots waited for a texture, every one of them black). The texture is made
/// again for the cap once the textures use less than 80% of the budget.
fn pressure_levels() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_TEXTURE_PRESSURE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1)
    })
}

/// `XH_GPU_PLACED_IDLE_PRESSURE=<frames>` (default 24; `0`: off): the idle
/// time after which a placed texture nothing holds is let go while the
/// budget is [`pressed`] (`XH_GPU_PLACED_IDLE` otherwise).
fn pressure_idle() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_PLACED_IDLE_PRESSURE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(24)
    })
}

/// `XH_GPU_TEXTURE_BY_USE` (on; `0`: off, the budget as before): the budget
/// of title-filled textures goes to the textures draws read.
///
/// The title's materials read their textures by index from the whole heap,
/// so nothing bound them and the host knew no use of them: a texture was
/// kept at the size it was made at for as long as its record stayed, the
/// budget (`XH_GPU_HEAP_TEXTURE_MB`) filled in order of arrival with the
/// textures of everything the title holds around the player, nothing could
/// be let go of ("persistent bindless": letting go would have blacked out
/// whatever was read unseen), and what arrived after that got no texture or
/// a soft one (the user's run of 2026-11-30 in the open city: 1,152 of
/// 1,200 MB for hours, 730 slots without a texture, 82,473 looks refused
/// for the budget, 112,572 textures made with levels left out, 0 MB freed
/// by eviction: flat sepia buildings and ground, a road sign as a 2 x 2
/// blur of its atlas).
///
/// Now a draw stamps the slots its programs pick (`Mirror::note_pick`: the
/// indices the CPU can work out, `victory_shader::resource::PickIndex`),
/// and the kept look regulates by them: a texture not read is *demoted* to
/// its levels of at most [`floor_texels`] (made again small: never empty,
/// since a program may read it by an index only the GPU knows), one that is
/// read is *promoted* to the cap, and room for that is made by demoting
/// what was read longest ago.
pub(crate) fn by_use() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !cfg!(test) && *ON.get_or_init(|| default_on("XH_GPU_TEXTURE_BY_USE"))
}

/// `XH_GPU_TEXTURE_FLOOR=<texels>` (default 64): the size a demoted texture
/// keeps ([`by_use`]). A block-compressed 64 x 64 texture with its levels is
/// some 5 KiB against 350 KiB at 512.
fn floor_texels() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_TEXTURE_FLOOR")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n >= 4)
            .unwrap_or(64)
    })
}

/// Title memory addresses of the textures that are to be small
/// ([`by_use`]): asked when one is made (so a texture made again for the
/// levels the title holds stays small), and those to be made at the cap
/// whatever the budget says at that moment (a promotion that was given
/// room).
/// Bytes of textures made at the cap in this frame without a promotion
/// behind them (new records, levels that arrived): past [`FILL_BYTES`] the
/// frame's further ones are made small. Every texture is filled before an
/// entry shows it ([`HostTexture::fill_before_shown`]), so what a frame
/// may make at full size is what it may upload: at a change of scene
/// hundreds arrive at once (494 ms of uploads a frame, run pc3), and those
/// past the allowance are there at once, small, and promoted over the next
/// frames if draws read them.
static FILL_NOW: (AtomicU64, AtomicU64) = (AtomicU64::new(u64::MAX), AtomicU64::new(0));
const FILL_BYTES: u64 = 48 << 20;

/// Whether this frame's allowance of full-size makes is used up; `bytes`
/// are counted against it if not.
fn fill_spent(bytes: u64) -> bool {
    let frame = super::stats::C.frames.load(Relaxed);
    if FILL_NOW.0.swap(frame, Relaxed) != frame {
        FILL_NOW.1.store(0, Relaxed);
    }
    if FILL_NOW.1.load(Relaxed) >= FILL_BYTES {
        return true;
    }
    FILL_NOW.1.fetch_add(bytes, Relaxed);
    false
}

static DEMOTED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static PROMOTING: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// Demotions and promotions so far, and textures made small because the
/// budget was nearly used up when they were made.
pub(crate) static DEMOTIONS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PROMOTIONS: AtomicU64 = AtomicU64::new(0);
pub(crate) static BORN_SMALL: AtomicU64 = AtomicU64::new(0);
fn mip_count(desc: &ResourceDesc) -> u32 {
    match desc.mip_levels {
        0 => {
            let depth = if desc.dimension == TEXTURE_3D {
                u32::from(desc.depth_or_array_size)
            } else {
                1
            };
            32 - (desc.width as u32)
                .max(desc.height)
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

/// What a texture is for, from its description's flags.
pub(crate) fn role(flags: u32) -> &'static str {
    match (
        flags & DEPTH != 0,
        flags & RENDER_TARGET != 0,
        flags & UNORDERED != 0,
    ) {
        (true, _, true) => "depth + unordered access",
        (true, _, false) => "depth",
        (false, true, true) => "render target + unordered access",
        (false, true, false) => "render target",
        (false, false, true) => "unordered access",
        (false, false, false) => "title-filled",
    }
}

/// A host-only texture not made yet: its description and how to make it.
struct Lazy {
    descriptor: Shared<MTLTextureDescriptor>,
    usage: MTLTextureUsage,
    unordered: bool,
    target: bool,
    flags: u32,
    class: Class,
    extent: (u32, u32, u32),
}

/// `XH_GPU_LAZY_TARGETS=0`: host-only textures are made when the title
/// creates them, as before.
fn lazy_targets() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_LAZY_TARGETS").map_or(true, |v| v.trim() != "0"))
}

/// Host-only textures made at their first use, and those made in all.
pub(crate) static LAZY_MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LAZY_DESCRIBED: AtomicU64 = AtomicU64::new(0);

/// The last host-only textures made at their first use (Metal texture, frame): for
/// a failed command buffer's report (`passdesc`).
static MADE_RECENTLY: Mutex<std::collections::VecDeque<(usize, u32)>> =
    Mutex::new(std::collections::VecDeque::new());

/// Whether `texture` was made at its first use in `frame`.
/// (`_frame` is the command list's; the record is in the presented-frame count: a
/// texture made in this or the previous presented frame counts.)
pub(crate) fn made_this_frame(texture: &ProtocolObject<dyn MTLTexture>, _frame: u32) -> bool {
    let p = texture as *const _ as *const () as usize;
    let now = super::stats::C.frames.load(Relaxed) as u32;
    MADE_RECENTLY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(t, f)| t == p && now.wrapping_sub(f) <= 1)
}

/// Host-only textures made at their first use, by the place that made them
/// (file, line): for the census, to name what makes them.
static MADE_AT: Mutex<BTreeMap<(&'static str, u32), u64>> = Mutex::new(BTreeMap::new());

pub(crate) fn made_at() -> String {
    let sites = MADE_AT.lock().unwrap_or_else(|e| e.into_inner());
    let mut rows: Vec<_> = sites.iter().collect();
    rows.sort_by(|a, b| b.1.cmp(a.1));
    rows.iter()
        .take(8)
        .map(|((f, l), n)| format!("{}:{l} {n}", f.rsplit('/').next().unwrap_or(f)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Stand-ins for host-only textures not made yet, by Metal texture type,
/// pixel format and sample count: 1x1 (6 faces for a cube), zeroed, read
/// only. A texture nothing has written reads zero, as the console's
/// zeroed memory would: a shader view of it gets this until the texture is
/// made for a real use (an attachment, an unordered view, a copy), and
/// then the heap mirror's entry is made anew (`is_stand_in`).
static STAND_INS: Mutex<BTreeMap<(usize, usize, usize), Texture>> = Mutex::new(BTreeMap::new());

pub(crate) fn stand_in(
    host: &Host,
    kind: MTLTextureType,
    pixel: MTLPixelFormat,
    class: Class,
    samples: u32,
) -> Option<Texture> {
    let key = (kind.0, pixel.0, samples as usize);
    let mut g = STAND_INS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = g.get(&key) {
        return Some(t.clone());
    }
    let descriptor = MTLTextureDescriptor::new();
    descriptor.setTextureType(kind);
    descriptor.setPixelFormat(pixel);
    // SAFETY: 1x1, one level and slice: within every limit.
    unsafe {
        descriptor.setWidth(1);
        descriptor.setHeight(1);
        descriptor.setDepth(1);
        descriptor.setMipmapLevelCount(1);
        descriptor.setArrayLength(1);
        descriptor.setSampleCount(samples.max(1) as usize);
    }
    let slices: u32 = if matches!(
        kind,
        MTLTextureType::TypeCube | MTLTextureType::TypeCubeArray
    ) {
        6
    } else {
        1
    };
    let is_1d = matches!(kind, MTLTextureType::Type1D | MTLTextureType::Type1DArray);
    let texture = if !is_1d {
        descriptor.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(MTLStorageMode::Private);
        match host.device.newTextureWithDescriptor(&descriptor) {
            Some(texture) => {
                zero(host, &texture, class, (1, slices, 1));
                Some(texture)
            }
            None => None,
        }
    } else {
        None
    };
    let texture = match texture {
        Some(texture) => texture,
        None => {
            // 1D textures and non-renderable formats (e.g. RGB9E5Float, X32_Stencil8)
            // reject `MTLTextureUsage::RenderTarget`; fall back to read-only so
            // `heaps::shader_entry` never falls through and eagerly materializes
            // a full-size lazy host-only texture.
            descriptor.setUsage(MTLTextureUsage::ShaderRead);
            let shared_zero =
                samples <= 1 && class == Class::Color && format::texel_bytes(pixel).is_some();
            descriptor.setStorageMode(if shared_zero {
                MTLStorageMode::Shared
            } else {
                MTLStorageMode::Private
            });
            let texture = host.device.newTextureWithDescriptor(&descriptor)?;
            if shared_zero && let Some(bpp) = format::texel_bytes(pixel) {
                let bpp = bpp as usize;
                let zeros = [0u8; 64];
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                };
                let row = if is_1d { 0 } else { bpp };
                let img = if kind == MTLTextureType::Type3D {
                    bpp
                } else {
                    0
                };
                for slice in 0..slices as usize {
                    // SAFETY: 1x1x1 shared texture; `zeros` holds 64 >= max texel bytes (16).
                    unsafe {
                        texture
                            .replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                                region,
                                0,
                                slice,
                                NonNull::from(&zeros).cast(),
                                row,
                                img,
                            );
                    }
                }
            }
            texture
        }
    };
    let t = Shared(texture);
    g.insert(key, t.clone());
    Some(t)
}

/// Whether `view` is one of the stand-ins.
pub(crate) fn is_stand_in(view: &Texture) -> bool {
    let p = Retained::as_ptr(&view.0) as *const () as usize;
    STAND_INS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .any(|t| Retained::as_ptr(&t.0) as *const () as usize == p)
}

// ---------------------------------------------------------------------------
// Size-classed `MTLHeap`-backed `StorageModePrivate` pool for title-filled
// textures (`XH_GPU_TEXTURE_HEAP`, on by default when `XH_GPU_DETILE` is active).
//
// Sub-allocates small/medium `title_filled` textures (<= 512 KiB) out of
// size-classed automatic private `MTLHeap`s (2 / 4 / 8 MiB) owned by one
// queue-level `MTLResidencySet`. Larger textures (> 512 KiB) allocate
// standalone `StorageModePrivate` so LRU eviction returns 100% of their
// physical pages immediately without leaving 16 MiB heaps half-pinned.
// This:
//   1. Eliminates ~16 KiB per-texture hardware page rounding waste on small textures.
//   2. Eliminates ~15,000+ `IOAccelerator` CPU VM regions (moves to Private).
//   3. Collapses ~30,000 individual texture allocations in `heaps`'s
//      `MTLResidencySet` down to ~100-200 `MTLHeap` entries (~100x faster commits).
// ---------------------------------------------------------------------------

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_TEXTURE_HEAP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn texture_heap_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_TEXTURE_HEAP.with(|t| t.get()) {
        return on;
    }
    if cfg!(test) {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !super::detile::enabled() {
            return false;
        }
        std::env::var("XH_GPU_TEXTURE_HEAP")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
    })
}

fn private_filled_on() -> bool {
    texture_heap_on()
        || (!cfg!(test)
            && super::detile::enabled()
            && std::env::var("XH_GPU_PRIVATE_TEXTURES")
                .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false")))
}

/// Size-classed `(max_item_bytes, heap_bytes)` buckets for `TextureHeapPool`.
const TEX_HEAP_BUCKETS: [(usize, usize); 3] = [
    (64 << 10, 1 << 20),
    (256 << 10, 2 << 20),
    (512 << 10, 4 << 20),
];

fn tex_heap_bucket(size: usize) -> Option<(u8, usize)> {
    for (idx, &(max_item, heap_size)) in TEX_HEAP_BUCKETS.iter().enumerate() {
        if size <= max_item {
            return Some((idx as u8, heap_size));
        }
    }
    None
}

type MetalHeap = Shared<ProtocolObject<dyn MTLHeap>>;
type HeapAlloc = Retained<ProtocolObject<dyn MTLAllocation>>;

struct HeapSlot {
    heap: MetalHeap,
    size: usize,
    bucket: u8,
    last_alloc_frame: u64,
}

struct HeapLeaving {
    until: u64,
    key: usize,
    size: usize,
    allocation: HeapAlloc,
    _heap: MetalHeap,
}

struct HeapResidency {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    queue_ptr: usize,
    members: HashMap<usize, HeapAlloc>,
    leaving: VecDeque<HeapLeaving>,
    dirty: bool,
}

struct TextureHeapPool {
    device_ptr: usize,
    heaps: Vec<HeapSlot>,
    residency: Option<HeapResidency>,
}

// SAFETY: Metal heaps, residency sets, and allocations are thread-safe and guarded by `TEX_HEAPS`.
unsafe impl Send for TextureHeapPool {}

static TEX_HEAPS: Mutex<TextureHeapPool> = Mutex::new(TextureHeapPool {
    device_ptr: 0,
    heaps: Vec::new(),
    residency: None,
});

pub(crate) static TEX_HEAP_ALLOCS: AtomicU64 = AtomicU64::new(0);
pub(crate) static TEX_HEAP_RECLAIMED: AtomicU64 = AtomicU64::new(0);

fn heap_alloc_of(heap: &MetalHeap) -> HeapAlloc {
    use objc2::Message;
    let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*heap.0);
    alloc.retain()
}

fn ensure_heap_residency<'a>(
    pool: &'a mut TextureHeapPool,
    host: &Host,
) -> Option<&'a mut HeapResidency> {
    if !super::heaps::residency_set() {
        return None;
    }
    let queue_ptr =
        (&*host.queue as *const ProtocolObject<dyn MTLCommandQueue>) as *const () as usize;
    if let Some(res) = pool.residency.as_mut() {
        if res.queue_ptr != queue_ptr {
            MTLCommandQueue::addResidencySet(&*host.queue, &res.set);
            res.queue_ptr = queue_ptr;
            res.dirty = true;
        }
        return pool.residency.as_mut();
    }
    let desc = MTLResidencySetDescriptor::new();
    let set = host
        .device
        .newResidencySetWithDescriptor_error(&desc)
        .ok()?;
    MTLCommandQueue::addResidencySet(&*host.queue, &set);
    let mut members = HashMap::new();
    for slot in &pool.heaps {
        let a = heap_alloc_of(&slot.heap);
        let key = Retained::as_ptr(&a) as *const () as usize;
        set.addAllocation(&a);
        members.insert(key, a);
    }
    let dirty = !members.is_empty();
    pool.residency = Some(HeapResidency {
        set,
        queue_ptr,
        members,
        leaving: VecDeque::new(),
        dirty,
    });
    pool.residency.as_mut()
}

/// Allocates a `StorageModePrivate` + `MTLHazardTrackingMode::Untracked` texture
/// from `TextureHeapPool`, returning `(texture, exact_bytes, heap_resident)`.
fn alloc_from_heap(
    host: &Host,
    descriptor: &MTLTextureDescriptor,
) -> Option<(Retained<ProtocolObject<dyn MTLTexture>>, u64, bool)> {
    let sa = host
        .device
        .heapTextureSizeAndAlignWithDescriptor(descriptor);
    if sa.size == 0 {
        return None;
    }
    let (bucket, heap_size) = tex_heap_bucket(sa.size)?;
    let dev_ptr = (&*host.device as *const ProtocolObject<dyn MTLDevice>) as *const () as usize;
    let frame = super::stats::C.frames.load(Relaxed);
    let mut pool = TEX_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    if pool.device_ptr != dev_ptr {
        pool.device_ptr = dev_ptr;
        pool.heaps.clear();
        pool.residency = None;
    }
    let resident_on = super::heaps::residency_set();
    // Best-fit selection within the matching size bucket: pack new textures into
    // the fullest heap that fits so sparse heaps drain naturally to `usedSize() == 0`
    // and get returned to macOS by `trim_empty_heaps`.
    let mut best: Option<(usize, usize)> = None;
    for (idx, slot) in pool.heaps.iter().enumerate() {
        if slot.bucket == bucket {
            let avail = slot.heap.0.maxAvailableSizeWithAlignment(sa.align);
            if avail >= sa.size && best.is_none_or(|(_, b)| avail < b) {
                best = Some((idx, avail));
            }
        }
    }
    if let Some((idx, _)) = best
        && let Some(tex) = pool.heaps[idx].heap.0.newTextureWithDescriptor(descriptor)
    {
        pool.heaps[idx].last_alloc_frame = frame;
        TEX_HEAP_ALLOCS.fetch_add(1, Relaxed);
        return Some((tex, sa.size as u64, resident_on && pool.residency.is_some()));
    }
    let hd = MTLHeapDescriptor::new();
    hd.setType(MTLHeapType::Automatic);
    hd.setStorageMode(MTLStorageMode::Private);
    hd.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
    hd.setSize(heap_size);
    let heap = Shared(host.device.newHeapWithDescriptor(&hd)?);
    let tex = heap.0.newTextureWithDescriptor(descriptor)?;
    let heap_resident = if let Some(res) = ensure_heap_residency(&mut pool, host) {
        let a = heap_alloc_of(&heap);
        let key = Retained::as_ptr(&a) as *const () as usize;
        if let std::collections::hash_map::Entry::Vacant(e) = res.members.entry(key) {
            res.set.addAllocation(&a);
            e.insert(a);
            // Commit immediately when a brand-new MTLHeap is created so NO
            // command buffer (`detile`, `exec`, `zero`, or another thread) can
            // ever reference a texture on an uncommitted heap and fault.
            res.set.commit();
            res.dirty = false;
            super::stats::add(&super::stats::C.residency_commits, 1);
        }
        true
    } else {
        false
    };
    pool.heaps.push(HeapSlot {
        heap,
        size: heap_size,
        bucket,
        last_alloc_frame: frame,
    });
    TEX_HEAP_ALLOCS.fetch_add(1, Relaxed);
    Some((tex, sa.size as u64, heap_resident))
}

/// Re-attaches `TextureHeapPool`'s residency set to a renewed command queue (`Queue::renew`).
pub(crate) fn requeue_heaps(queue: &ProtocolObject<dyn MTLCommandQueue>) {
    let mut pool = TEX_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(res) = pool.residency.as_mut() else {
        return;
    };
    MTLCommandQueue::addResidencySet(queue, &res.set);
    res.queue_ptr = (queue as *const ProtocolObject<dyn MTLCommandQueue>) as *const () as usize;
    res.set.commit();
    res.dirty = false;
}

/// Commits any pending texture-heap residency additions or GPU-completed removals
/// and drains completed `host_only` texture purge requests.
pub(crate) fn commit_heap_residency() {
    let (done, ..) = super::exec::in_flight::snapshot();
    drain_purge_queue(done);
    let mut pool = TEX_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(res) = pool.residency.as_mut() else {
        return;
    };
    while let Some(front) = res.leaving.front() {
        if front.until <= done {
            let item = res.leaving.pop_front().unwrap();
            if !res.members.contains_key(&item.key) {
                res.set.removeAllocation(&item.allocation);
                res.dirty = true;
            }
        } else {
            break;
        }
    }
    if std::mem::replace(&mut res.dirty, false) {
        res.set.commit();
        super::stats::add(&super::stats::C.residency_commits, 1);
    }
}

/// `XH_GPU_ARENA_CHECK=1` (`heaps::check_at_commit`): whether each heap (by
/// address) is in the pool's residency set now (a member, or retired and
/// not yet taken out), and how many heaps the pool has and the set holds.
pub(crate) fn heaps_in_set_each(keys: &[usize]) -> (Vec<bool>, usize, usize) {
    let pool = TEX_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    match pool.residency.as_ref() {
        Some(res) => (
            keys.iter()
                .map(|k| res.members.contains_key(k) || res.leaving.iter().any(|l| l.key == *k))
                .collect(),
            pool.heaps.len(),
            res.members.len(),
        ),
        None => (vec![false; keys.len()], pool.heaps.len(), 0),
    }
}

/// Pure selection policy for [`trim_empty_heaps`] (ported from `larp-amd`'s
/// `heaps.rs` 1-spare-per-kind hysteresis).
///
/// Each item in `slots` is `(bucket, is_empty, last_alloc_frame)`.
/// Returns the indices of empty heaps to retire, keeping up to `spares_per_bucket`
/// most-recently-allocated empty heaps per bucket warm to prevent create/destroy
/// and `MTLResidencySet::commit()` thrashing at bucket boundaries.
fn select_empty_heaps_to_retire(
    slots: &[(u8, bool, u64)],
    frame: u64,
    min_idle: u64,
    spares_per_bucket: usize,
) -> Vec<usize> {
    let mut by_bucket: [Vec<(usize, u64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (idx, &(bucket, is_empty, last_alloc_frame)) in slots.iter().enumerate() {
        if !is_empty || frame.saturating_sub(last_alloc_frame) < min_idle {
            continue;
        }
        if let Some(list) = by_bucket.get_mut(bucket as usize) {
            list.push((idx, last_alloc_frame));
        }
    }
    let mut retire = Vec::new();
    for list in &mut by_bucket {
        if list.len() <= spares_per_bucket {
            continue;
        }
        // Keep the newest `spares_per_bucket` empty heaps; retire the oldest ones.
        list.sort_by_key(|&(idx, last_alloc)| (std::cmp::Reverse(last_alloc), idx));
        for &(idx, _) in &list[spares_per_bucket..] {
            retire.push(idx);
        }
    }
    retire.sort_unstable();
    retire
}

/// Retires completely empty `MTLHeap`s back to macOS, keeping 1 warm spare per
/// size bucket under normal pressure (`larp-amd` `heaps.rs` hysteresis) and
/// reclaiming all empty heaps immediately under `High`/`Critical` GPU pressure.
pub(crate) fn trim_empty_heaps(frame: u64, pressure: super::budget::Pressure) {
    let Ok(mut pool) = TEX_HEAPS.try_lock() else {
        return;
    };
    if pool.heaps.is_empty() {
        return;
    }
    let min_idle = match pressure {
        super::budget::Pressure::Normal => 15,
        super::budget::Pressure::High | super::budget::Pressure::Critical => 4,
    };
    let spares = super::budget::spare_empty_heaps_per_bucket(pressure);
    let snapshot: Vec<(u8, bool, u64)> = pool
        .heaps
        .iter()
        .map(|s| (s.bucket, s.heap.0.usedSize() == 0, s.last_alloc_frame))
        .collect();
    let retire_indices = select_empty_heaps_to_retire(&snapshot, frame, min_idle, spares);
    if retire_indices.is_empty() {
        return;
    }
    let (_done, _last, barrier, _unfinished) = super::exec::in_flight::snapshot();
    let mut retired = Vec::with_capacity(retire_indices.len());
    // Remove in descending index order so `swap_remove` never invalidates earlier indices.
    for idx in retire_indices.into_iter().rev() {
        retired.push(pool.heaps.swap_remove(idx));
    }
    let count = retired.len() as u64;
    let reclaimed_bytes: u64 = retired.iter().map(|s| s.size as u64).sum();
    if let Some(res) = pool.residency.as_mut() {
        for slot in retired {
            let key = Retained::as_ptr(&slot.heap.0) as *const () as usize;
            if let Some(alloc) = res.members.remove(&key) {
                res.leaving.push_back(HeapLeaving {
                    until: barrier,
                    key,
                    size: slot.size,
                    allocation: alloc,
                    _heap: slot.heap,
                });
            } else {
                super::exec::let_go_later(slot.heap);
            }
        }
    } else {
        super::exec::let_go_later(retired);
    }
    TEX_HEAP_RECLAIMED.fetch_add(count, Relaxed);
    tracing::info!(
        frame,
        heaps_reclaimed = count,
        mb = reclaimed_bytes >> 20,
        ?pressure,
        spares_kept = spares,
        "reclaimed empty title-filled MTLHeaps"
    );
}

/// Allocation count and MiB held in `TextureHeapPool`'s residency set.
pub(crate) fn heap_residency_members() -> (usize, u64) {
    let Ok(pool) = TEX_HEAPS.try_lock() else {
        return (0, 0);
    };
    let Some(res) = &pool.residency else {
        return (0, 0);
    };
    let active_bytes: u64 = pool.heaps.iter().map(|s| s.size as u64).sum();
    let leaving_bytes: u64 = res.leaving.iter().map(|l| l.size as u64).sum();
    let n = res.members.len() + res.leaving.len();
    (n, (active_bytes + leaving_bytes) >> 20)
}

/// Compact stats summary of `TextureHeapPool` occupancy for the `Metal resources` log line.
pub(crate) fn heap_pool_summary() -> String {
    let Ok(pool) = TEX_HEAPS.try_lock() else {
        return String::new();
    };
    let n = pool.heaps.len();
    let leaving = pool.residency.as_ref().map_or(0, |r| r.leaving.len());
    let reclaimed = TEX_HEAP_RECLAIMED.load(Relaxed);
    if n == 0 && leaving == 0 && reclaimed == 0 {
        return String::new();
    }
    let alloc_bytes: u64 = pool.heaps.iter().map(|s| s.size as u64).sum();
    let used_bytes: u64 = pool.heaps.iter().map(|s| s.heap.0.usedSize() as u64).sum();
    let mut buckets = [0usize; 3];
    for s in &pool.heaps {
        if let Some(c) = buckets.get_mut(s.bucket as usize) {
            *c += 1;
        }
    }
    format!(
        " [tex_heaps: {n} heaps ({}/{}/{}) {}/{} MB used/alloc, leaving={leaving}, reclaimed={reclaimed}]",
        buckets[0],
        buckets[1],
        buckets[2],
        used_bytes >> 20,
        alloc_bytes >> 20
    )
}

// ---------------------------------------------------------------------------
// Idle `host_only` texture physical memory reclamation via `setPurgeableState`
// (`XH_GPU_HOST_TEXTURE_IDLE`, default 90 frames; `0` disables).
// ---------------------------------------------------------------------------

static PURGE_LOCK: Mutex<()> = Mutex::new(());
struct PendingPurge {
    until: u64,
    queued_use: u32,
    texture: Arc<HostTexture>,
}
static PURGE_QUEUE: Mutex<VecDeque<PendingPurge>> = Mutex::new(VecDeque::new());
pub(crate) static HOST_PURGED_COUNT: AtomicU64 = AtomicU64::new(0);
pub(crate) static HOST_PURGED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HOST_RESTORED_COUNT: AtomicU64 = AtomicU64::new(0);

/// The latest textures emptied and restored (frame, host texture, Metal
/// texture, width, height, levels, pixel format, bytes, emptied or
/// restored), for a failed command buffer's report.
static PURGE_LOG: Mutex<VecDeque<(u64, usize, usize, usize, usize, usize, u64, u64, bool)>> =
    Mutex::new(VecDeque::new());

fn note_purge(t: &HostTexture, made: &Texture, emptied: bool) {
    let mut log = PURGE_LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.len() >= 128 {
        log.pop_front();
    }
    log.push_back((
        super::stats::C.frames.load(Relaxed),
        t as *const HostTexture as usize,
        Retained::as_ptr(&made.0) as *const () as usize,
        made.0.width(),
        made.0.height(),
        made.0.mipmapLevelCount(),
        made.0.pixelFormat().0 as u64,
        t.alloc_bytes.load(Relaxed),
        emptied,
    ));
}

/// `XH_GPU_ARENA_CHECK=1`: the Metal textures (by address, with the host
/// texture's) that are empty now: emptied as idle, not restored.
pub(crate) fn empty_now() -> Vec<(usize, usize)> {
    // (No lock while none ever was.)
    if HOST_PURGED_COUNT.load(Relaxed) == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    if let Some(m) = lock(&TEXTURES).as_ref() {
        for t in m.values().filter(|t| t.purged.load(Relaxed)) {
            let host = Arc::as_ptr(t) as usize;
            if let Some(made) = t.made.get() {
                out.push((Retained::as_ptr(&made.0) as *const () as usize, host));
            }
            if let Some(twin) = &t.twin {
                out.push((Retained::as_ptr(&twin.uint.0) as *const () as usize, host));
                out.push((
                    Retained::as_ptr(&twin.stencil.0) as *const () as usize,
                    host,
                ));
            }
            if let Some(uint) = t.depth_uav_twin.as_ref().and_then(|d| d.uint()) {
                out.push((Retained::as_ptr(&uint.0) as *const () as usize, host));
            }
        }
    }
    out
}

/// For a failed command buffer's report: the host-only textures emptied as
/// idle (`XH_GPU_HOST_TEXTURE_IDLE`) and restored, lately, and how many are
/// empty now.
pub(crate) fn purge_report() -> String {
    use std::fmt::Write as _;
    let log = PURGE_LOG.lock().unwrap_or_else(|e| e.into_inner());
    let empty_now = lock(&TEXTURES)
        .as_ref()
        .map_or(0, |m| m.values().filter(|t| t.purged.load(Relaxed)).count());
    let mut out = format!(
        "idle host-only textures: emptied {} so far ({} MB), restored {}, EMPTY NOW {}; the latest:\n",
        HOST_PURGED_COUNT.load(Relaxed),
        HOST_PURGED_BYTES.load(Relaxed) >> 20,
        HOST_RESTORED_COUNT.load(Relaxed),
        empty_now
    );
    for &(frame, host, metal, w, h, levels, format, bytes, emptied) in log.iter().rev().take(32) {
        let _ = writeln!(
            out,
            "  frame {frame}: {} texture {host:#x} (Metal {metal:#x}) {w}x{h} levels {levels} format {format} {} KB",
            if emptied { "EMPTIED " } else { "restored" },
            bytes >> 10
        );
    }
    out
}

pub(crate) fn host_idle_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        if cfg!(test) {
            return 0;
        }
        std::env::var("XH_GPU_HOST_TEXTURE_IDLE")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(60)
    })
}

/// Queues idle, unreferenced `host_only` textures (>= 256 KiB) for physical page
/// reclamation once all in-flight command buffers finish.
/// `protected` holds `Arc::as_ptr` addresses of textures currently referenced by
/// any descriptor heap mirror (never purges textures still bound in a heap).
/// `idle` is the pressure-scaled idle frame threshold (`0` disables).
pub(crate) fn queue_idle_host_purges(frame: u32, protected: &HashSet<usize>, idle: u32) -> u64 {
    if idle == 0 {
        return 0;
    }
    let candidates: Vec<(Arc<HostTexture>, u32)> = {
        let g = lock(&TEXTURES);
        let Some(m) = g.as_ref() else { return 0 };
        m.values()
            .filter_map(|t| {
                if !t.host_only
                    || t.source.is_some()
                    || t.made.get().is_none()
                    || t.purged.load(Relaxed)
                {
                    return None;
                }
                let key = Arc::as_ptr(t) as usize;
                if protected.contains(&key) {
                    return None;
                }
                let bytes = t.allocated_bytes();
                if bytes < (256 << 10) {
                    return None;
                }
                let last = t.last_activity_frame();
                let age = frame.wrapping_sub(last);
                (last != 0 && age >= idle && age < u32::MAX / 2).then(|| (t.clone(), last))
            })
            .collect()
    };
    if candidates.is_empty() {
        return 0;
    }
    let (_done, _last, barrier, _unfinished) = super::exec::in_flight::snapshot();
    let mut q = PURGE_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let mut added = 0u64;
    for (texture, queued_use) in candidates {
        let key = Arc::as_ptr(&texture) as usize;
        if !q.iter().any(|p| Arc::as_ptr(&p.texture) as usize == key) {
            q.push_back(PendingPurge {
                until: barrier,
                queued_use,
                texture,
            });
            added += 1;
        }
    }
    added
}

/// Completes GPU-safe `MTLPurgeableState::Empty` transitions for queued idle
/// `host_only` textures whose barrier command buffers have finished.
pub(crate) fn drain_purge_queue(done: u64) {
    let mut ready = Vec::new();
    {
        let Ok(mut q) = PURGE_QUEUE.try_lock() else {
            return;
        };
        while let Some(front) = q.front() {
            if front.until <= done {
                ready.push(q.pop_front().unwrap());
            } else {
                break;
            }
        }
    }
    if ready.is_empty() {
        return;
    }
    let mut purged_n = 0u64;
    let mut purged_bytes = 0u64;
    let _g = PURGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for item in ready {
        let t = &item.texture;
        if t.purged.load(Relaxed) || t.gone() {
            continue;
        }
        // Re-check that nothing touched the texture while waiting for GPU completion.
        let now_use = t.last_activity_frame();
        if now_use != item.queued_use {
            continue;
        }
        let Some(made) = t.made.get() else { continue };
        let size = t.alloc_bytes.load(Relaxed);
        let _ = objc2_metal::MTLResource::setPurgeableState(&*made.0, MTLPurgeableState::Empty);
        note_purge(t, made, true);
        if let Some(twin) = &t.twin {
            let _ = objc2_metal::MTLResource::setPurgeableState(
                &*twin.uint.0,
                MTLPurgeableState::Empty,
            );
            let _ = objc2_metal::MTLResource::setPurgeableState(
                &*twin.stencil.0,
                MTLPurgeableState::Empty,
            );
        }
        if let Some(uint) = t.depth_uav_twin.as_ref().and_then(|d| d.uint()) {
            let _ = objc2_metal::MTLResource::setPurgeableState(&*uint.0, MTLPurgeableState::Empty);
        }
        t.purged.store(true, Release);
        let _ = LIVE_BYTES.fetch_update(Relaxed, Relaxed, |live| Some(live.saturating_sub(size)));
        census_add(t.desc.flags, made.0.pixelFormat().0 as u64, size, false);
        purged_n += 1;
        purged_bytes += size;
    }
    if purged_n != 0 {
        HOST_PURGED_COUNT.fetch_add(purged_n, Relaxed);
        HOST_PURGED_BYTES.fetch_add(purged_bytes, Relaxed);
        tracing::info!(
            purged = purged_n,
            freed_mb = purged_bytes >> 20,
            total_purged = HOST_PURGED_COUNT.load(Relaxed),
            total_freed_mb = HOST_PURGED_BYTES.load(Relaxed) >> 20,
            "reclaimed idle host_only Metal textures via MTLPurgeableState::Empty"
        );
    }
}

/// Makes the Metal texture of `l`, counts it and zeroes it when it can be
/// drawn into (a title's texture starts as zeroed memory).
/// Returns `(texture, allocated_bytes, heap_resident)`.
fn make_metal(
    host: &Host,
    l: &Lazy,
    host_only: bool,
) -> Result<(Retained<ProtocolObject<dyn MTLTexture>>, u64, bool), &'static str> {
    let mut usage = l.usage;
    let (texture, bytes, heap_resident) = if !host_only && texture_heap_on() {
        l.descriptor.setStorageMode(MTLStorageMode::Private);
        l.descriptor
            .setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        if let Some(got) = alloc_from_heap(host, &l.descriptor) {
            got
        } else {
            l.descriptor
                .setHazardTrackingMode(MTLHazardTrackingMode::Default);
            let tex = host
                .device
                .newTextureWithDescriptor(&l.descriptor)
                .ok_or("Metal made no texture")?;
            let sz = tex.allocatedSize() as u64;
            (tex, sz, false)
        }
    } else {
        let texture = match host.device.newTextureWithDescriptor(&l.descriptor) {
            Some(texture) => texture,
            // (A format Metal does not render to: as before, not zeroed.)
            None if l.unordered && !l.target && usage.contains(MTLTextureUsage::RenderTarget) => {
                usage.remove(MTLTextureUsage::RenderTarget);
                l.descriptor.setUsage(usage);
                host.device
                    .newTextureWithDescriptor(&l.descriptor)
                    .ok_or("Metal made no texture")?
            }
            None => return Err("Metal made no texture"),
        };
        let sz = texture.allocatedSize() as u64;
        (texture, sz, false)
    };
    MADE.fetch_add(1, Relaxed);
    MADE_BYTES.fetch_add(bytes, Relaxed);
    LIVE_BYTES.fetch_add(bytes, Relaxed);
    if !host_only {
        FILLED_LIVE_BYTES.fetch_add(bytes, Relaxed);
    } else {
        HOST_MADE_GEN.fetch_add(1, Relaxed);
    }
    census_add(l.flags, texture.pixelFormat().0 as u64, bytes, true);
    if usage.contains(MTLTextureUsage::RenderTarget) {
        zero(host, &texture, l.class, l.extent);
    }
    Ok((texture, bytes, heap_resident))
}

/// Monotonic counter bumped whenever a `host_only` Metal texture is materialized,
/// letting `heaps::Mirror::sync_ready_lazy_uavs` skip locking on the 99.99% fast path.
pub(crate) static HOST_MADE_GEN: AtomicU64 = AtomicU64::new(0);

impl HostTexture {
    /// Whether this texture is sub-allocated from `TextureHeapPool`'s
    /// queue-resident `MTLHeap`s (so `heaps.rs` must not add it to a mirror's
    /// per-heap `MTLResidencySet`).
    #[inline]
    pub(crate) fn heap_resident(&self) -> bool {
        self.heap_resident.load(Relaxed)
    }

    /// Restores a previously purged idle `host_only` texture back to
    /// `MTLPurgeableState::NonVolatile` (and zero-clears it if renderable).
    /// Lock-free 1-instruction fast path when not purged.
    #[inline]
    pub(crate) fn ensure_non_volatile(&self) {
        if !self.purged.load(Acquire) {
            return;
        }
        self.restore_purged();
    }

    #[cold]
    fn restore_purged(&self) {
        let _g = PURGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !self.purged.load(Acquire) {
            return;
        }
        let Some(made) = self.made.get() else {
            self.purged.store(false, Release);
            return;
        };
        let prev =
            objc2_metal::MTLResource::setPurgeableState(&*made.0, MTLPurgeableState::NonVolatile);
        note_purge(self, made, false);
        if let Some(twin) = &self.twin {
            let _ = objc2_metal::MTLResource::setPurgeableState(
                &*twin.uint.0,
                MTLPurgeableState::NonVolatile,
            );
            let _ = objc2_metal::MTLResource::setPurgeableState(
                &*twin.stencil.0,
                MTLPurgeableState::NonVolatile,
            );
        }
        if let Some(uint) = self.depth_uav_twin.as_ref().and_then(|d| d.uint()) {
            let _ = objc2_metal::MTLResource::setPurgeableState(
                &*uint.0,
                MTLPurgeableState::NonVolatile,
            );
        }
        let size = self.alloc_bytes.load(Relaxed);
        let frame = super::stats::C.frames.load(Relaxed) as u32;
        LIVE_BYTES.fetch_add(size, Relaxed);
        census_add(self.desc.flags, made.0.pixelFormat().0 as u64, size, true);
        self.last_use_frame.store(frame.max(1), Relaxed);
        self.purged.store(false, Release);
        HOST_RESTORED_COUNT.fetch_add(1, Relaxed);
        if prev == MTLPurgeableState::Empty
            && let Some((class, extent, zero_on_restore)) = self.zero_meta
            && zero_on_restore
        {
            #[cfg(test)]
            let host = super::test_host();
            #[cfg(not(test))]
            let host = super::host();
            if let Some(host) = host {
                zero(host, &made.0, class, extent);
            }
        }
    }

    /// The Metal texture, made now if it was not yet (its first use). The
    /// caller's place is counted when it makes one ([`made_at`]).
    #[track_caller]
    pub(crate) fn texture(&self) -> &Texture {
        let site = std::panic::Location::caller();
        if let Some(src) = &self.source {
            src.ensure_non_volatile();
        }
        self.ensure_non_volatile();
        self.made.get_or_init(|| {
            if let Some(src) = &self.source {
                let src_tex = src.texture();
                if self.format.metal == src.format.metal {
                    return src_tex.clone();
                }
                if let Some(view) = src_tex.newTextureViewWithPixelFormat(self.format.metal) {
                    return Shared(view);
                }
                return src_tex.clone();
            }
            {
                let mut sites = MADE_AT.lock().unwrap_or_else(|e| e.into_inner());
                *sites.entry((site.file(), site.line())).or_insert(0) += 1;
            }
            let lazy = self.lazy.lock().unwrap_or_else(|e| e.into_inner()).take();
            // (In unit tests the textures are the test host's.)
            #[cfg(test)]
            let host = super::test_host();
            #[cfg(not(test))]
            let host = super::host();
            let (Some(lazy), Some(host)) = (lazy, host) else {
                panic!("a host texture with neither a Metal texture nor its description");
            };
            LAZY_MADE.fetch_add(1, Relaxed);
            match make_metal(host, &lazy, self.host_only) {
                Ok((texture, bytes, heap_res)) => {
                    let frame = super::stats::C.frames.load(Relaxed) as u32;
                    self.alloc_bytes.store(bytes, Relaxed);
                    self.heap_resident.store(heap_res, Relaxed);
                    self.made_frame.store(frame.max(1), Relaxed);
                    self.last_use_frame.store(frame.max(1), Relaxed);
                    let mut recent = MADE_RECENTLY.lock().unwrap_or_else(|e| e.into_inner());
                    if recent.len() >= 256 {
                        recent.pop_front();
                    }
                    recent.push_back((Retained::as_ptr(&texture) as *const () as usize, frame));
                    drop(recent);
                    Shared(texture)
                }
                Err(why) => {
                    // (It was made before at the title's create with this very
                    // description; failing now is the device out of memory.)
                    tracing::error!(
                        why,
                        width = self.width,
                        height = self.height,
                        "a host texture made at its first use failed: a 1x1 stand-in"
                    );
                    // SAFETY: as in `make`; a smaller size of an accepted description.
                    unsafe {
                        lazy.descriptor.setWidth(1);
                        lazy.descriptor.setHeight(1);
                        lazy.descriptor.setDepth(1);
                        lazy.descriptor.setMipmapLevelCount(1);
                    }
                    let fallback = host
                        .device
                        .newTextureWithDescriptor(&lazy.descriptor)
                        .expect("a 1x1 texture");
                    self.alloc_bytes
                        .store(fallback.allocatedSize() as u64, Relaxed);
                    Shared(fallback)
                }
            }
        })
    }

    /// The Metal texture if it was made (for counting: does not make it).
    pub(crate) fn made(&self) -> Option<&Texture> {
        self.made.get()
    }

    /// The host texture for a title texture described by `desc` over
    /// `memory`, or why there is none.
    pub(crate) fn make(
        host: &Host,
        desc: &ResourceDesc,
        memory: usize,
    ) -> Result<HostTexture, &'static str> {
        let depth_buffer = desc.flags & DEPTH != 0;
        let target = desc.flags & RENDER_TARGET != 0;
        let unordered = desc.flags & UNORDERED != 0;
        let Some(format) = format::of(desc.format, depth_buffer) else {
            return Err("no Metal format");
        };
        let (width, height) = (
            u32::try_from(desc.width).map_err(|_| "too wide")?,
            desc.height.max(1),
        );
        if width == 0 || width > 16384 || height > 16384 {
            return Err("size outside Metal's limits");
        }
        let count = u32::from(desc.depth_or_array_size).max(1);
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (count, 1)
        } else {
            (1, count)
        };
        let samples = desc.sample_count.max(1);
        // Metal stops the process on a description it does not accept, so
        // what it would refuse is refused here.
        if samples > 1 && !host.device.supportsTextureSampleCount(samples as usize) {
            return Err("a sample count this GPU does not have");
        }
        if depth > 2048 || slices > 2048 {
            return Err("more slices than Metal has");
        }
        if desc.dimension == TEXTURE_3D && (depth_buffer || samples > 1) {
            return Err("a 3D texture that is a depth buffer or multisampled");
        }
        // No more levels than the size has, and one for multisampled textures.
        let full = 32 - width.max(height).max(depth).leading_zeros();
        let mips = if samples > 1 {
            1
        } else {
            mip_count(desc).clamp(1, full)
        };
        let kind = match (desc.dimension, slices, samples) {
            (TEXTURE_3D, ..) => MTLTextureType::Type3D,
            // One-dimensional textures cannot be rendered to on Metal: a
            // target of that shape is a 2D texture one texel high. One the
            // title writes as unordered access stays 1D (`unordered_1d`):
            // made 2D, its shader views were 2D while the translated
            // programs read it as 1D (`PS_CalculateExposure` 00fae014
            // samples a 4096x1 curve so, run xa4).
            (TEXTURE_1D, 1, _) if !target && (!unordered || unordered_1d()) => {
                MTLTextureType::Type1D
            }
            (TEXTURE_1D, _, _) if !target && (!unordered || unordered_1d()) => {
                MTLTextureType::Type1DArray
            }
            (_, 1, 1) => MTLTextureType::Type2D,
            (_, _, 1) => MTLTextureType::Type2DArray,
            (_, 1, _) => MTLTextureType::Type2DMultisample,
            _ => MTLTextureType::Type2DMultisampleArray,
        };
        let host_only = depth_buffer || target || unordered;
        // (`XH_GPU_DEPTH_TWIN`: the class plane of the tiled lighting is
        // 16-bit depth here as on the console.)
        let format = super::plane::plane_format(
            desc.format,
            depth_buffer && unordered,
            kind == MTLTextureType::Type2D,
            mips,
            samples,
        )
        .unwrap_or(format);
        // (Non-depth `R32_TYPELESS` + UAV uses `R32Uint` backing so Metal permits
        // `ShaderAtomic` across all 3D slices while still allowing `R32Float`/
        // `R32Uint`/`R32Sint` views via `PixelFormatView`.)
        let format = format::backing(desc.format, format, unordered, depth_buffer, samples);
        // (A texture programs may change atomically has texels Metal's
        // atomics can address: `atomic_textures`.)
        let format = super::atomic_textures::format(format, unordered && !depth_buffer);
        // `XH_GPU_TEXTURE_MAX=<texels>`: a texture the title fills keeps
        // only its levels of at most that size on the host (a 16 GiB
        // machine holds the title's streamed textures no other way;
        // sampling sees a softer texture).
        let shape = (width, height, depth, slices, mips);
        let cappable = !host_only
            && samples == 1
            && desc.dimension != TEXTURE_3D
            && desc.dimension != TEXTURE_1D;
        let skip = match (texture_max(), texture_max_kib()) {
            (None, None) => 0,
            (max, kib) if cappable => skip_for(&format, shape, max.unwrap_or(0), kib.unwrap_or(0)),
            _ => 0,
        };
        // `XH_GPU_TEXTURE_RESIDENT` (on by default): a texture the title
        // fills gets host levels only from the first one the title's memory
        // holds now, and none at all while it holds none (the title streams
        // its textures level by level: of some 21,000 it had described at
        // world entry, run nh1, most had their small levels only or no
        // memory yet, and whole host textures for all of them were more than
        // any budget this machine has). When a larger level arrives the
        // texture is made again ([`HostTexture::remake`]).
        let cap_skip = skip;
        let mut resident_level = 0;
        let skip = if !host_only && samples == 1 && resident_only() {
            match first_resident(desc, memory) {
                Residency::Unknown => skip,
                Residency::None => return Err(NOT_RESIDENT),
                Residency::From(level) if cappable => {
                    resident_level = level.min(mips - 1);
                    skip.max(resident_level)
                }
                Residency::From(_) => skip,
            }
        } else {
            skip
        };
        // (`XH_GPU_TEXTURE_PRESSURE`: the budget is nearly used up: one more
        // level or more left out, not a black texture. Not one that is small
        // already.)
        // (`XH_GPU_TEXTURE_BY_USE`: a texture nothing reads, or one made
        // while the budget is nearly used up, keeps its small levels only;
        // `full_bytes` is what it takes when it is promoted.)
        let full_bytes = level_bytes(&format, shape, skip);
        let floor_skip = if cappable && by_use() {
            skip_for(&format, shape, floor_texels(), 0)
        } else {
            0
        };
        let (cap_skip, skip, degraded, demoted) = if floor_skip > skip {
            let promoting = lock(&PROMOTING).as_mut().is_some_and(|p| p.remove(&memory));
            let listed = lock(&DEMOTED).as_ref().is_some_and(|d| d.contains(&memory));
            let small = !promoting && (listed || pressed() || fill_spent(full_bytes));
            if small && !listed {
                BORN_SMALL.fetch_add(1, Relaxed);
                lock(&DEMOTED)
                    .get_or_insert_with(HashSet::new)
                    .insert(memory);
            }
            if small {
                (cap_skip.max(floor_skip), floor_skip, false, true)
            } else {
                (cap_skip, skip, false, false)
            }
        } else if !by_use()
            && cappable
            && pressure_levels() != 0
            && (width.max(height) >> skip) > 64
            && pressed()
        {
            let more = pressure_levels().min(mips.saturating_sub(1).saturating_sub(skip));
            DEGRADED.fetch_add(u64::from(more > 0), Relaxed);
            (cap_skip + more, skip + more, more > 0, false)
        } else {
            (cap_skip, skip, false, false)
        };
        let can_demote = floor_skip > skip && !demoted;
        let mut census = [0u64; 5];
        let mut census_resident = [0u64; 5];
        if !host_only && samples == 1 {
            for (i, cap) in [256, 512, 1024, 2048, 0].into_iter().enumerate() {
                census[i] = level_bytes(
                    &format,
                    shape,
                    if cappable {
                        skip_for(&format, shape, cap, 0)
                    } else {
                        0
                    },
                );
                CENSUS[i].fetch_add(census[i], Relaxed);
                census_resident[i] = level_bytes(
                    &format,
                    shape,
                    if cappable {
                        skip_for(&format, shape, cap, 0).max(resident_level)
                    } else {
                        0
                    },
                );
                CENSUS_RESIDENT[i].fetch_add(census_resident[i], Relaxed);
            }
            ABOVE_256.fetch_add(u64::from(census_resident[1] > census_resident[0]), Relaxed);
        }
        let (width, height, mips) = ((width >> skip).max(1), (height >> skip).max(1), mips - skip);
        let mut usage = MTLTextureUsage::ShaderRead;
        if (target || depth_buffer) && format.class != Class::Block {
            usage |= MTLTextureUsage::RenderTarget;
        }
        if unordered && format.class == Class::Color {
            usage |= MTLTextureUsage::ShaderWrite;
            // (Also a target, so that it can be zeroed when made: a texture
            // only programs write starts with whatever the GPU's memory held,
            // and programs that read before they write, or that do not run
            // here, spread it: huge values drove the title's auto-exposure
            // to black, run z2.)
            usage |= MTLTextureUsage::RenderTarget;
            usage |= super::atomic_textures::usage(format.metal, kind, samples);
        }
        // (A texture the host writes may be read through a view placed
        // over its memory in another format of the same size: `alias`.
        // sRGB/UNORM/SNORM color and BC textures also need `PixelFormatView`
        // so cross-format SRVs/UAVs — e.g. `BC7_UNORM` ↔ `BC7_UNORM_SRGB`,
        // `BC5_UNORM` ↔ `BC5_SNORM`, or `RGBA8_UNORM` ↔ `RGBA8_UNORM_SRGB` —
        // succeed instead of returning NULL.)
        let srgb_viewable = matches!(
            format.metal,
            MTLPixelFormat::RGBA8Unorm_sRGB
                | MTLPixelFormat::BGRA8Unorm_sRGB
                | MTLPixelFormat::RGBA8Unorm
                | MTLPixelFormat::RGBA8Snorm
                | MTLPixelFormat::BGRA8Unorm
                | MTLPixelFormat::RG8Unorm
                | MTLPixelFormat::RG8Snorm
                | MTLPixelFormat::RG16Unorm
                | MTLPixelFormat::RG16Snorm
                | MTLPixelFormat::BC1_RGBA
                | MTLPixelFormat::BC1_RGBA_sRGB
                | MTLPixelFormat::BC2_RGBA
                | MTLPixelFormat::BC2_RGBA_sRGB
                | MTLPixelFormat::BC3_RGBA
                | MTLPixelFormat::BC3_RGBA_sRGB
                | MTLPixelFormat::BC4_RUnorm
                | MTLPixelFormat::BC4_RSnorm
                | MTLPixelFormat::BC5_RGUnorm
                | MTLPixelFormat::BC5_RGSnorm
                | MTLPixelFormat::BC7_RGBAUnorm
                | MTLPixelFormat::BC7_RGBAUnorm_sRGB
        );
        if format.typeless
            || srgb_viewable
            || (host_only && format.class == Class::Color && aliases())
        {
            usage |= MTLTextureUsage::PixelFormatView;
        }
        let pixel_format_view = usage.contains(MTLTextureUsage::PixelFormatView);
        let descriptor = MTLTextureDescriptor::new();
        descriptor.setTextureType(kind);
        descriptor.setPixelFormat(format.metal);
        // SAFETY: sizes checked above; Metal refuses what it cannot make
        // by returning no texture.
        unsafe {
            descriptor.setWidth(width as usize);
            descriptor.setHeight(height as usize);
            descriptor.setDepth(depth as usize);
            descriptor.setMipmapLevelCount(mips as usize);
            descriptor.setArrayLength(slices as usize);
            descriptor.setSampleCount(samples as usize);
        }
        descriptor.setUsage(usage);
        descriptor.setStorageMode(if host_only || private_filled_on() {
            MTLStorageMode::Private
        } else {
            MTLStorageMode::Shared
        });
        let zero_meta = host_only.then_some((
            format.class,
            (mips, slices, depth),
            usage.contains(MTLTextureUsage::RenderTarget),
        ));
        let lazy = Lazy {
            descriptor: Shared(descriptor),
            usage,
            unordered,
            target,
            flags: desc.flags,
            class: format.class,
            extent: (mips, slices, depth),
        };
        let made = std::sync::OnceLock::new();
        let mut init_bytes = 0u64;
        let mut init_heap_res = false;
        let init_frame = super::stats::C.frames.load(Relaxed) as u32;
        let lazy = if host_only && lazy_targets() {
            LAZY_DESCRIBED.fetch_add(1, Relaxed);
            Some(lazy)
        } else {
            let (tex, bytes, heap_res) = make_metal(host, &lazy, host_only)?;
            init_bytes = bytes;
            init_heap_res = heap_res;
            let _ = made.set(Shared(tex));
            None
        };
        let init_made_frame = if made.get().is_some() {
            init_frame.max(1)
        } else {
            0
        };
        let twin = super::plane::make(
            host,
            desc.format,
            depth_buffer && unordered,
            kind,
            (width, height),
            mips,
            samples,
        );
        let depth_uav_twin = super::plane::lazy_r16_depth(
            desc.format,
            depth_buffer && unordered,
            kind,
            mips,
            samples,
        );
        Ok(HostTexture {
            made,
            lazy: Mutex::new(lazy),
            format,
            kind,
            pixel_format_view,
            dxgi: desc.format,
            width,
            height,
            depth,
            slices,
            mips,
            samples,
            host_only,
            twin,
            depth_uav_twin,
            desc: *desc,
            memory,
            state: Mutex::new(State::default()),
            resident_from: std::sync::atomic::AtomicU32::new(0),
            skip,
            me: std::sync::OnceLock::new(),
            seen: std::sync::atomic::AtomicU32::new(0),
            uses: Default::default(),
            gone: std::sync::atomic::AtomicBool::new(false),
            cap_skip,
            degraded,
            demoted,
            can_demote,
            full_bytes,
            drawn: Default::default(),
            remake: std::sync::atomic::AtomicBool::new(false),
            source: None,
            ranges: std::sync::OnceLock::new(),
            span: std::sync::OnceLock::new(),
            census,
            census_resident,
            stale_flag: std::sync::atomic::AtomicBool::new(!host_only),
            mip_arrived: std::sync::atomic::AtomicBool::new(false),
            host_wrote_flag: std::sync::atomic::AtomicBool::new(host_only),
            upload_gen: std::sync::atomic::AtomicU32::new(0),
            last_draw_frame: std::sync::atomic::AtomicU32::new(u32::MAX),
            last_use_frame: std::sync::atomic::AtomicU32::new(init_frame),
            evicted: std::sync::atomic::AtomicBool::new(false),
            alloc_bytes: AtomicU64::new(init_bytes),
            heap_resident: AtomicBool::new(init_heap_res),
            made_frame: std::sync::atomic::AtomicU32::new(init_made_frame),
            purged: AtomicBool::new(false),
            shader_viewed: AtomicBool::new(
                (desc.flags & UNORDERED) != 0 || is_placed_shader_viewed(memory),
            ),
            aliased: AtomicBool::new(false),
            zero_meta,
        })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The texture seen in `format` (the texture itself if that is its own).
    pub(crate) fn view(&self, format: MTLPixelFormat) -> Texture {
        self.used(1);
        if format == self.format.metal {
            return self.texture().clone();
        }
        let mut state = self.state();
        if let Some((_, view)) = state.views.iter().find(|(f, _)| *f == format) {
            return view.clone();
        }
        match self.texture().newTextureViewWithPixelFormat(format) {
            Some(view) => {
                let view = Shared(view);
                state.views.push((format, view.clone()));
                view
            }
            None => self.texture().clone(),
        }
    }

    /// The view of `levels` and `slices` (first, count) as `kind` in
    /// `format`, made by `make` the first time it is asked for.
    /// Counts a use for the census (`which`: 0 attachment, 1 view).
    pub(crate) fn used(&self, which: usize) {
        let frame = super::stats::C.frames.load(Relaxed) as u32;
        let _ = self.uses[which].fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_add(1)));
        self.uses[2].store(frame.max(1), Relaxed);
        self.last_use_frame.store(frame, Relaxed);
        if let Some(src) = &self.source {
            src.used(which);
        }
    }

    pub(crate) fn shaped_view(
        &self,
        format: MTLPixelFormat,
        kind: MTLTextureType,
        levels: (u32, u32),
        slices: (u32, u32),
        swizzle: u32,
        make: impl FnOnce() -> Option<Texture>,
    ) -> Option<Texture> {
        self.used(1);
        let key = [
            format.0,
            kind.0,
            levels.0 as usize,
            levels.1 as usize,
            slices.0 as usize,
            slices.1 as usize,
            swizzle as usize,
        ];
        let mut state = self.state();
        if let Some((_, view)) = state.shaped.iter().find(|(k, _)| *k == key) {
            return Some(view.clone());
        }
        let view = make()?;
        super::heaps::cost::TEXTURE_VIEWS.fetch_add(1, Relaxed);
        state.shaped.push((key, view.clone()));
        Some(view)
    }

    /// Whether the title released the texture's resource. A heap record
    /// naming it is stale then (on the console too: a released resource's
    /// descriptors are not to be used), and the mirror's entry for it, which
    /// would keep the host texture alive for as long as the title leaves the
    /// record where it is, lets go ([`super::heaps`], the kept look).
    pub(crate) fn gone(&self) -> bool {
        self.gone.load(Relaxed)
    }

    /// Whether the texture is to be made again: see the field. (A view
    /// over a texture the host writes: when the title released that one,
    /// or when a lazy alias's backing `source` has since been materialized.)
    pub(crate) fn remake(&self) -> bool {
        self.remake.load(Relaxed)
            || self
                .source
                .as_ref()
                .is_some_and(|s| s.gone() || (self.made.get().is_none() && s.made().is_some()))
    }

    /// The host texture for a view the title placed at the start of the
    /// memory of `source`, a texture the host writes (a target, an
    /// unordered-access texture), in another format: a Metal view of that
    /// texture in the view's format. On the console the two are one piece of
    /// memory: the title's programs write its diffuse light images as 32-bit
    /// integers through unordered views (R32_UINT) and its lighting reads
    /// them as shared-exponent colour (R9G9B9E5) through views placed at the
    /// same address. Made as a texture of its own, filled from the title's
    /// memory, such a view read what the CPU's side of that memory held:
    /// nothing, and the lighting had no indirect light (run nq1: a constant
    /// written to the integer image, the room still black).
    ///
    /// `None`: not the same shape, or formats Metal does not view as one
    /// another.
    fn alias(source: &Arc<HostTexture>, desc: &ResourceDesc, memory: usize) -> Option<HostTexture> {
        let format = format::of(desc.format, false)
            .filter(|f| matches!(f.class, Class::Color | Class::Block) && !f.typeless)?;
        // (A view in the narrow format of a texture widened for atomics is
        // that texture: `atomic_textures`.)
        let format = if super::atomic_textures::same(format.metal, source.format.metal) {
            source.format
        } else {
            format
        };
        let same_size = format::texel_bytes(format.metal).is_some()
            && format::texel_bytes(format.metal) == format::texel_bytes(source.format.metal);
        let req_count = u32::from(desc.depth_or_array_size).max(1);
        let shape_ok = match (source.kind, desc.dimension) {
            (MTLTextureType::Type2D, TEXTURE_2D) => {
                req_count == 1 && source.slices == 1 && source.depth == 1
            }
            (MTLTextureType::Type2DArray, TEXTURE_2D) => {
                req_count == source.slices && source.depth == 1
            }
            (MTLTextureType::Type3D, TEXTURE_3D) => req_count == source.depth && source.slices == 1,
            _ => false,
        };
        let host_written = source.host_only || source.is_host_written();
        let class_ok = format.class == source.format.class
            && matches!(source.format.class, Class::Color | Class::Block);
        let format_ok =
            format.metal == source.format.metal || (same_size && source.pixel_format_view);
        let expected_w = (desc.width >> source.skip).max(1);
        let expected_h = (desc.height.max(1) >> source.skip).max(1);
        if !host_written
            || !class_ok
            || !format_ok
            || !shape_ok
            || source.samples != 1
            || u64::from(source.width) != expected_w
            || source.height != expected_h
            || source.mips + source.skip < mip_count(desc).max(1)
        {
            return None;
        }
        let src_tex = source.texture();
        let texture = if format.metal == source.format.metal {
            src_tex.clone()
        } else {
            // SAFETY: a colour format of the same texel size as the
            // texture's, which was made with the right to be viewed so.
            Shared(src_tex.newTextureViewWithPixelFormat(format.metal)?)
        };
        let made = std::sync::OnceLock::from(texture);
        ALIASES.fetch_add(1, Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        static SAID_3D: AtomicU64 = AtomicU64::new(0);
        let log_it = if source.depth > 1 || source.slices > 1 {
            SAID_3D.fetch_add(1, Relaxed) < 24
        } else {
            SAID.fetch_add(1, Relaxed) < 12
        };
        if log_it {
            tracing::info!(
                memory = format_args!("{memory:#x}"),
                view = desc.format,
                of = source.dxgi,
                width = source.width,
                height = source.height,
                depth = source.depth,
                slices = source.slices,
                "a view placed over the memory of a texture the host writes: a view of that texture"
            );
        }
        source.aliased.store(true, Relaxed);
        source.mark_shader_viewed();
        Some(HostTexture {
            made,
            lazy: Mutex::new(None),
            format,
            kind: source.kind,
            pixel_format_view: source.pixel_format_view,
            dxgi: desc.format,
            width: source.width,
            height: source.height,
            depth: source.depth,
            slices: source.slices,
            mips: source.mips,
            samples: 1,
            host_only: true,
            twin: None,
            depth_uav_twin: None,
            desc: *desc,
            memory,
            state: Mutex::new(State::default()),
            resident_from: std::sync::atomic::AtomicU32::new(0),
            skip: source.skip,
            me: std::sync::OnceLock::new(),
            seen: std::sync::atomic::AtomicU32::new(0),
            uses: Default::default(),
            gone: std::sync::atomic::AtomicBool::new(false),
            cap_skip: 0,
            degraded: false,
            demoted: false,
            can_demote: false,
            full_bytes: 0,
            drawn: Default::default(),
            remake: std::sync::atomic::AtomicBool::new(false),
            source: Some(source.clone()),
            ranges: std::sync::OnceLock::new(),
            span: std::sync::OnceLock::new(),
            census: [0; 5],
            census_resident: [0; 5],
            stale_flag: std::sync::atomic::AtomicBool::new(false),
            mip_arrived: std::sync::atomic::AtomicBool::new(false),
            host_wrote_flag: std::sync::atomic::AtomicBool::new(true),
            upload_gen: std::sync::atomic::AtomicU32::new(0),
            last_draw_frame: std::sync::atomic::AtomicU32::new(u32::MAX),
            last_use_frame: std::sync::atomic::AtomicU32::new(
                super::stats::C.frames.load(Relaxed) as u32
            ),
            evicted: std::sync::atomic::AtomicBool::new(false),
            alloc_bytes: AtomicU64::new(0),
            heap_resident: AtomicBool::new(source.heap_resident()),
            made_frame: std::sync::atomic::AtomicU32::new(0),
            purged: AtomicBool::new(false),
            shader_viewed: AtomicBool::new(true),
            aliased: AtomicBool::new(true),
            zero_meta: None,
        })
    }

    /// Whether this is a view of a texture the host writes ([`Self::alias`]).
    pub(crate) fn is_alias(&self) -> bool {
        self.source.is_some()
    }

    pub(crate) fn is_aliased(&self) -> bool {
        self.aliased.load(Relaxed)
    }

    pub(crate) fn mark_shader_viewed(&self) {
        if !self.shader_viewed.load(Relaxed) {
            self.shader_viewed.store(true, Relaxed);
        }
        if let Some(src) = &self.source
            && !src.shader_viewed.load(Relaxed)
        {
            src.shader_viewed.store(true, Relaxed);
        }
    }

    /// Whether any SRV, UAV, twin, or placed alias can read this texture in a shader.
    pub(crate) fn can_be_shader_read(&self) -> bool {
        self.shader_viewed.load(Relaxed)
            || self.aliased.load(Relaxed)
            || self.source.is_some()
            || self.twin.is_some()
            || self.depth_uav_twin.is_some()
            || (self.desc.flags & UNORDERED) != 0
    }

    /// `Arc::as_ptr` key of the backing texture if this is an alias.
    pub(crate) fn source_key(&self) -> Option<usize> {
        self.source.as_ref().map(|s| Arc::as_ptr(s) as usize)
    }

    /// Latest frame when this texture was materialized, attached, viewed, or bound (0 if never).
    /// Whether its Metal texture was emptied as idle ([`drain_purge_queue`])
    /// and not restored since (for `heaps::describe_slot`).
    pub(crate) fn is_purged(&self) -> bool {
        self.purged.load(Relaxed)
    }

    pub(crate) fn last_activity_frame(&self) -> u32 {
        self.uses[2]
            .load(Relaxed)
            .max(self.last_use_frame.load(Relaxed))
            .max(self.made_frame.load(Relaxed))
    }

    /// Frame when this texture was last actively created, bound, uploaded, or drawn.
    pub(crate) fn last_use_frame(&self) -> u32 {
        self.last_use_frame.load(Relaxed)
    }

    /// Marks this texture as actively used in `frame` (protects it from LRU eviction).
    pub(crate) fn touch_use(&self, frame: u32) {
        self.last_use_frame.store(frame, Relaxed);
        self.drawn.store(frame.max(1), Relaxed);
    }

    /// Whether LRU eviction has retired this texture (slots must re-resolve if needed).
    pub(crate) fn is_evicted(&self) -> bool {
        self.evicted.load(Relaxed)
    }

    /// Metal allocated bytes owned by this texture (0 for aliases, purged, or unmaterialized lazy targets).
    pub(crate) fn allocated_bytes(&self) -> u64 {
        if self.source.is_some() || self.purged.load(Relaxed) {
            return 0;
        }
        self.alloc_bytes.load(Relaxed)
    }

    /// Marks a title-filled texture as evicted by LRU and credits its bytes to
    /// `EVICTING_BYTES` immediately so the same frame does not over-evict while
    /// the Metal allocation waits in `GRAVEYARD`/`residency.leaving` for GPU completion.
    pub(crate) fn mark_evicted(&self) -> u64 {
        if self.host_only || self.source.is_some() {
            return 0;
        }
        if !self.evicted.swap(true, Relaxed) {
            let size = self.allocated_bytes();
            EVICTING_BYTES.fetch_add(size, Relaxed);
            return size;
        }
        0
    }

    /// Whether the texture was made with its small levels only ([`by_use`]).
    pub(crate) fn is_demoted(&self) -> bool {
        self.demoted
    }

    /// Whether it has levels above the floor to give up.
    pub(crate) fn can_demote(&self) -> bool {
        self.can_demote
    }

    /// The frame a draw last read it in through a table (0: never).
    pub(crate) fn drawn_frame(&self) -> u32 {
        self.drawn.load(Relaxed)
    }

    /// The bytes the texture takes at the cap (what a promotion costs).
    pub(crate) fn full_bytes(&self) -> u64 {
        self.full_bytes
    }

    /// [`by_use`]: the texture is to be made again with its small levels
    /// only; `false` if that would free nothing (small already, written by
    /// the host, a view of another, on its way out).
    pub(crate) fn demote(&self) -> bool {
        if !self.can_demote
            || self.host_only
            || self.source.is_some()
            || self.memory == 0
            || self.host_wrote_flag.load(Relaxed)
            || self.evicted.load(Relaxed)
            || self.remake.load(Relaxed)
        {
            return false;
        }
        lock(&DEMOTED)
            .get_or_insert_with(HashSet::new)
            .insert(self.memory);
        self.remake.store(true, Relaxed);
        kept_events::named(self);
        DEMOTIONS.fetch_add(1, Relaxed);
        true
    }

    /// [`by_use`]: a demoted texture is to be made again at the cap,
    /// whatever the budget says when it is made (the caller gave it room).
    pub(crate) fn promote(&self) -> bool {
        if !self.demoted || self.remake.load(Relaxed) || self.evicted.load(Relaxed) {
            return false;
        }
        if let Some(demoted) = lock(&DEMOTED).as_mut() {
            demoted.remove(&self.memory);
        }
        lock(&PROMOTING)
            .get_or_insert_with(HashSet::new)
            .insert(self.memory);
        self.remake.store(true, Relaxed);
        kept_events::named(self);
        PROMOTIONS.fetch_add(1, Relaxed);
        true
    }

    /// [`by_use`]: the texture's levels are uploaded now if they never
    /// were, before a heap entry shows it to programs. A texture made again
    /// (promoted, demoted, for levels that arrived) took the place of the
    /// one before it in the entry at once and was filled by the kept look
    /// within its time allowance, some frames later for most: until then
    /// programs read what its memory held, and memory taken again from a
    /// texture heap is not zero. Promotions and demotions make textures
    /// again all the time, and the garbage (huge values in a block-compressed
    /// HDR texture, say) drove the title's exposure to black: 84 of 140
    /// pictures of the city black in run tx2, none in fp0 without the policy.
    pub(crate) fn fill_before_shown(&self) {
        if self.host_only
            || self.source.is_some()
            || self.host_wrote_flag.load(Relaxed)
            || self.upload_gen.load(Relaxed) != 0
            || !self.stale()
        {
            return;
        }
        self.looked_at_for_draw(false, None);
    }

    /// Whether the host has written this texture (e.g. GPU-baked ped BC textures).
    pub(crate) fn is_host_written(&self) -> bool {
        self.host_wrote_flag.load(Relaxed)
    }

    /// The host wrote the texture: title memory is not its source any more.
    pub(crate) fn host_wrote(&self) {
        self.resident_from.store(0, Relaxed);
        kept_events::named(self);
        if !self.host_only
            && self.memory != 0
            && aliases()
            && let Some(weak) = self.me.get()
        {
            lock(&WRITTEN_HOST).insert(self.memory, weak.clone());
        }
        if self.host_wrote_flag.swap(true, Relaxed) {
            return;
        }
        self.stale_flag.store(false, Relaxed);
        self.mip_arrived.store(false, Relaxed);
        self.state().host_wrote = true;
    }

    /// Marks the real `Depth16Unorm` backing texture as ahead of its lazy R16
    /// UAV twin so the next compute UAV write seeds untouched slices from depth.
    pub(crate) fn mark_depth_ahead(&self) {
        if let Some(twin) = self.depth_uav_twin.as_ref() {
            twin.mark_depth_ahead();
        }
    }

    /// Whether title memory has to be uploaded before the texture is read:
    /// one the title fills, not uploaded since its memory was last written,
    /// and not written by the host. Lock-free fast check.
    pub(crate) fn stale(&self) -> bool {
        !self.host_only && self.stale_flag.load(Relaxed)
    }

    /// Whether a mapping or runtime write landed in `[used_end, cap_end)` above
    /// the levels a cramped texture currently holds: `heaps::look_at_held`
    /// inspects it on the very next frame rather than waiting up to 12 frames.
    #[inline]
    pub(crate) fn mip_pending(&self) -> bool {
        !self.host_only && self.mip_arrived.load(Relaxed)
    }

    /// Applies an asynchronous GPU fingerprint result (`detile::fingerprint_batch`).
    /// Returns `true` if the texture changed and was marked stale for re-upload.
    pub(crate) fn apply_gpu_fingerprint(
        &self,
        hash: u64,
        expected_gen: u32,
        baseline: bool,
    ) -> bool {
        if self.host_only
            || self.host_wrote_flag.load(Relaxed)
            || self.upload_gen.load(Relaxed) != expected_gen
        {
            return false;
        }
        let mut state = self.state();
        if state.host_wrote || !state.current {
            return false;
        }
        if baseline || state.gpu_print.is_none() {
            state.gpu_print = Some(hash);
            return false;
        }
        if state.gpu_print == Some(hash) {
            let most = match (self.written_piecewise(), state.changes) {
                (true, 1..) => 8,
                (true, 0) => 32,
                (false, 0) if self.format.class == Class::Block && self.mips > 1 => 4096,
                (false, _) if self.format.class == Class::Block => 256,
                (false, _) => 64,
            };
            state.every = (state.every.max(1) * 2).min(most);
            return false;
        }
        state.gpu_print = Some(hash);
        state.changes += 1;
        state.every = 1;
        state.current = false;
        self.stale_flag.store(true, Relaxed);
        kept_events::named(self);
        REUPLOADS.fetch_add(1, Relaxed);
        true
    }

    /// Builds a batched GPU fingerprint request over `arena` slabs for this
    /// texture, if it lives in VM-managed memory.
    fn gpu_fingerprint_req(&self, host: &Host) -> Option<super::detile::FingerprintReq> {
        let me = self.me.get()?;
        let (start, end) = self.memory_range();
        let size = end.checked_sub(start).filter(|&s| s >= 64)?;
        let byte_len = u32::try_from(size).ok()?;
        let src_view = super::arena::lookup_or_wrap(host, start, size)?;
        let whole = self.written_piecewise() && size <= piecewise_whole_bytes();
        Some(super::detile::FingerprintReq {
            texture: me.clone(),
            upload_gen: self.upload_gen.load(Relaxed),
            src_view,
            byte_len,
            whole,
        })
    }

    /// Whether the title plausibly rewrites the texture's memory piece by
    /// piece (a glyph atlas, a video plane, a picture it composes): one
    /// level of uncompressed texels of at most 64 MiB. All of such a
    /// texture's memory is looked at for changes; of others (assets with
    /// mip levels, block-compressed ones) a sample.
    pub(super) fn written_piecewise(&self) -> bool {
        let (start, end) = self.memory_range();
        self.mips == 1 && self.format.class == Class::Color && end - start <= 64 << 20
    }

    /// A checksum of the title's memory under the texture, read through
    /// the kernel: all of it for a texture [`Self::written_piecewise`],
    /// else 64 bytes at up to 256 places spread over it. `None` if the
    /// memory is not readable.
    fn fingerprint(&self) -> Option<u64> {
        let (start, end) = self.memory_range();
        let size = end.checked_sub(start).filter(|s| *s >= 64)?;
        // (`XH_GPU_FINGERPRINT_FAST`: `1` the eight-lane checksum decides, `check` the
        // old one decides and the fast one is made beside it and compared.)
        let mode = fast::mode();
        let mut prints = fast::Prints::new(mode);
        let mut mix = |bytes: &[u8]| prints.feed(bytes);
        fast::LAST.set(None);
        fingerprint_said(size);
        let places = (size / 64).min(256);
        let step = (size - 64) / places.max(2).saturating_sub(1).max(1);
        let whole = self.written_piecewise() && size <= piecewise_whole_bytes();
        // `XH_GPU_FINGERPRINT_IN_PLACE=1` (off by default: through the
        // kernel, as before): on unified memory the title's pages are this process's
        // own, so where they are mapped readable (one region query, mostly)
        // the checksum reads them where they are: no buffer allocated and
        // filled by `mach_vm_read_overwrite` (some 15 ms a frame blocked in
        // it, perf-heap), and of a sampled texture only the 256 places, not
        // the whole half megabyte around them. The same checksum, so prints
        // taken either way compare.
        // shortcut: the title could unmap the pages between the query and
        // the read (a fault in the host then); its textures' memory is
        // released through the resource calls this backend sees first.
        if fingerprint_in_place() && super::buffers::readable_end(start, size) == Some(start + size)
        {
            xenora_host::services::memory::filed::ensure(4, start, size);
            // SAFETY: mapped readable for all of `size` bytes just now.
            let bytes = unsafe { std::slice::from_raw_parts(start as *const u8, size) };
            super::heaps::cost::IN_PLACE.fetch_add(1, Relaxed);
            if whole {
                FINGERPRINT_BYTES[0].fetch_add(size as u64, Relaxed);
                super::heaps::cost::FINGERPRINTED.fetch_add(size as u64, Relaxed);
                mix(bytes);
            } else {
                FINGERPRINT_BYTES[2].fetch_add(places as u64 * 64, Relaxed);
                super::heaps::cost::FINGERPRINTED.fetch_add(places as u64 * 64, Relaxed);
                for i in 0..places {
                    let at = (i * step).min(size - 64);
                    mix(&bytes[at..at + 64]);
                }
            }
            return Some(prints.finish());
        }
        // (`XH_GPU_FINGERPRINT_LOCKED`: the look read where it is, under the memory
        // manager's lock taken to read: `fast::locked`. `1`: so, the copy where it
        // cannot be; `check`: both, the copy's print decides, the two compared.)
        let locked = fast::locked_mode();
        let mut in_place: Option<u64> = None;
        if locked != fast::Mode::Off {
            let timed = super::exec::retire::counters_on().then(std::time::Instant::now);
            crate::null::before_read(start as *const u8, size);
            let asked = timed.map(|t| {
                let now = std::time::Instant::now();
                fast::LOCKED_ASK_MICROS
                    .fetch_add(now.duration_since(t).as_micros() as u64, Relaxed);
                now
            });
            let mut ip = fast::Prints::new(mode);
            let got = xenora_host::services::memory::vm::with_readable(start, size, |bytes| {
                if whole {
                    ip.feed(bytes);
                } else {
                    for i in 0..places {
                        let at = (i * step).min(size - 64);
                        ip.feed(&bytes[at..at + 64]);
                    }
                }
            });
            match got {
                Ok(()) => {
                    let read = if whole { size } else { places * 64 };
                    fast::note_locked(read, asked.map(|t| t.elapsed()));
                    if locked == fast::Mode::On {
                        FINGERPRINT_BYTES[if whole { 0 } else { 2 }]
                            .fetch_add(read as u64, Relaxed);
                        super::heaps::cost::FINGERPRINTED.fetch_add(read as u64, Relaxed);
                        return Some(ip.finish());
                    }
                    in_place = Some(ip.finish());
                }
                Err(why) => fast::fell_back(why),
            }
        }
        let copied = (|| {
            let mut mix = |bytes: &[u8]| prints.feed(bytes);
            if whole {
                super::heaps::cost::FINGERPRINTED.fetch_add(size as u64, Relaxed);
                FINGERPRINT_BYTES[0].fetch_add(size as u64, Relaxed);
                thread_local! {
                    static WHOLE_BIG: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                let timed = super::exec::retire::counters_on().then(std::time::Instant::now);
                let read = WHOLE_BIG.with(|buf| {
                    let mut buf = buf.borrow_mut();
                    if buf.len() < size {
                        buf.resize(size, 0);
                    }
                    if !fast::read(start, &mut buf[..size]) {
                        return false;
                    }
                    let copied = timed.map(|t| (t, std::time::Instant::now()));
                    mix(&buf[..size]);
                    if let Some((t, c)) = copied {
                        fast::note_whole(size, c.duration_since(t), c.elapsed());
                    }
                    true
                });
                return read.then(|| prints.finish());
            }
            // (Up to half a megabyte: read in one call and the places taken
            // from the copy. Each place read by a call of its own, 256 calls
            // into the kernel a texture, was 12% of the thread that runs the
            // title's lists, run rd1: some 26,000 textures are kept in a scene.)
            if size <= 1 << 19 {
                FINGERPRINT_BYTES[1].fetch_add(size as u64, Relaxed);
                super::heaps::cost::FINGERPRINTED.fetch_add(size as u64, Relaxed);
                thread_local! {
                    static WHOLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                let read = WHOLE.with(|whole| {
                    let mut whole = whole.borrow_mut();
                    if whole.len() < size {
                        whole.resize(size, 0);
                    }
                    if !fast::read(start, &mut whole[..size]) {
                        return false;
                    }
                    for i in 0..places {
                        let at = (i * step).min(size - 64);
                        mix(&whole[at..at + 64]);
                    }
                    true
                });
                return read.then(|| prints.finish());
            }
            FINGERPRINT_BYTES[2].fetch_add(places as u64 * 64, Relaxed);
            super::heaps::cost::FINGERPRINTED.fetch_add(places as u64 * 64, Relaxed);
            let mut bytes = [0u8; 64];
            for i in 0..places {
                if !crate::null::read_into(
                    (start + (i * step).min(size - 64)) as *const u8,
                    &mut bytes,
                ) {
                    return None;
                }
                mix(&bytes);
            }
            Some(prints.finish())
        })();
        if let Some(ip) = in_place {
            fast::locked_checked(ip, copied);
        }
        copied
    }

    /// Before a draw or dispatch reads the texture through a view: title
    /// memory is uploaded if it is known to be newer; and since nothing
    /// tells this backend of the title's own writes (a video decoder's
    /// frames, the glyphs it adds to an atlas, textures it composes on the
    /// CPU), the memory is looked at ([`Self::fingerprint`]) in some of the
    /// frames the texture is used in, and uploaded again when it changed:
    /// in every frame for a texture just seen to change; else every eighth
    /// at most for one that changed before and may be written piece by
    /// piece, every 32nd for such a one that never changed, and every 64th
    /// for others.
    ///
    /// shortcut: a change shows up to that many frames late; in a texture
    /// with mip levels or compressed blocks, a write that misses every
    /// place the checksum reads is not seen at all.
    /// Schedules a degraded texture to be remade at full capped resolution once
    /// budget pressure has eased (rate-limited to 8 upgrades per frame).
    fn try_schedule_upgrade(&self) {
        if self.degraded && relieved() && !self.remake.load(Relaxed) {
            static SPENT: (AtomicU64, AtomicU64) = (AtomicU64::new(u64::MAX), AtomicU64::new(0));
            let frame = super::stats::C.frames.load(Relaxed);
            if SPENT.0.swap(frame, Relaxed) != frame {
                SPENT.1.store(0, Relaxed);
            }
            if SPENT.1.fetch_add(1, Relaxed) < 8 {
                UPGRADED.fetch_add(1, Relaxed);
                self.remake.store(true, Relaxed);
                kept_events::named(self);
            }
        }
    }

    pub(crate) fn for_draw(&self) {
        if self.host_only || self.host_wrote_flag.load(Relaxed) {
            return;
        }
        let frame = super::stats::C.frames.load(Relaxed) as u32;
        self.seen.store(frame, Relaxed);
        self.last_use_frame.store(frame, Relaxed);
        self.drawn.store(frame.max(1), Relaxed);
        self.try_schedule_upgrade();
        // Lock-free fast path: already checked and current this frame.
        if !self.stale_flag.load(Relaxed) && self.last_draw_frame.load(Relaxed) == frame {
            return;
        }
        let started = std::time::Instant::now();
        let g0 = super::g0::scope(super::g0::UPLOAD);
        self.looked_at_for_draw(false, None);
        drop(g0);
        if !self.stale_flag.load(Relaxed) {
            self.last_draw_frame.store(frame, Relaxed);
        }
        super::stats::add(
            &super::stats::C.upload_micros,
            started.elapsed().as_micros() as u64,
        );
    }

    /// As [`Self::for_draw`], for the heap mirror's once-a-frame look at
    /// every texture an entry keeps (`heaps::look_at_kept`): no draw is
    /// known to read the texture in this frame, so a small texture that may
    /// be written piece by piece is not read whole in every frame for it
    /// (all of them were, some 70 ms a frame, run pc1), only as often as a
    /// larger one.
    pub(crate) fn for_kept_look(&self) {
        self.for_kept_look_batched(None);
    }

    /// Batched variant of [`Self::for_kept_look`]: when `gpu_batch` is provided
    /// and GPU fingerprinting is active, enqueues GPU hash jobs over `arena`
    /// slabs instead of reading guest RAM through `mach_vm_read_overwrite`.
    pub(crate) fn for_kept_look_batched(
        &self,
        gpu_batch: Option<(&Host, &mut Vec<super::detile::FingerprintReq>)>,
    ) {
        if self.host_only || self.host_wrote_flag.load(Relaxed) {
            return;
        }
        self.seen
            .store(super::stats::C.frames.load(Relaxed) as u32, Relaxed);
        self.try_schedule_upgrade();
        self.looked_at_for_draw(true, gpu_batch);
    }

    fn looked_at_for_draw(
        &self,
        kept_look: bool,
        gpu_batch: Option<(&Host, &mut Vec<super::detile::FingerprintReq>)>,
    ) {
        let frame = super::stats::C.frames.load(Relaxed) as u32;
        // (An upload that failed is not tried again at once: a texture
        // whose memory is gone was tried in every frame, 205,000 failures in
        // run nh1. With `XH_GPU_TEXTURE_RESIDENT`, one whose memory cannot
        // be read at all is let go and made again when there is memory.)
        let upload =
            |precomputed_print: Option<u64>| match self.upload_with_print(precomputed_print) {
                Ok(_) => self.state().retry = 0,
                Err(why) => {
                    UPLOADS_FAILED.fetch_add(1, Relaxed);
                    super::direct::upload_failed(kept_look);
                    super::stats::unsupported(why);
                    let mut state = self.state();
                    state.failed = frame;
                    state.retry = (state.retry * 2).clamp(8, 256);
                    if why == NOT_READABLE && resident_only() {
                        self.remake.store(true, Relaxed);
                        kept_events::named(self);
                    }
                }
            };
        if self.stale() {
            {
                let state = self.state();
                if state.retry != 0 && frame.wrapping_sub(state.failed) < state.retry {
                    return;
                }
            }
            // (The kept look uploads for at most `XH_GPU_KEPT_UPLOAD_MS` a
            // frame, 25: at a change of scene hundreds of textures arrive at
            // once, and uploading them all in the frame they were first seen
            // in made that frame take one to two seconds, run pc3: 494 ms of
            // uploads a frame over the first hundred frames of the world. The
            // rest stay as they are until a later frame; a draw that reads
            // one through a table uploads it at once, as before.)
            if kept_look {
                static SPENT: (AtomicU64, AtomicU64) =
                    (AtomicU64::new(u64::MAX), AtomicU64::new(0));
                static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let budget = *BUDGET.get_or_init(|| {
                    std::env::var("XH_GPU_KEPT_UPLOAD_MS")
                        .ok()
                        .and_then(|v| v.trim().parse::<u64>().ok())
                        .unwrap_or(50)
                        * 1000
                });
                if SPENT.0.swap(u64::from(frame), Relaxed) != u64::from(frame) {
                    SPENT.1.store(0, Relaxed);
                }
                if budget != 0 && SPENT.1.load(Relaxed) >= budget {
                    UPLOADS_PUT_OFF.fetch_add(1, Relaxed);
                    return;
                }
                let started = std::time::Instant::now();
                upload(None);
                SPENT
                    .1
                    .fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                return;
            }
            return upload(None);
        }
        // A texture with levels the title had not written when it was
        // uploaded, or made without the levels the title did not hold then:
        // the next level up is looked at every few frames (a single read or
        // four), not with the sparse checksum below.
        let room = self.resident_from.load(Relaxed) > 0;
        let cramped = !room && self.skip > self.cap_skip;
        let arrived = self.mip_arrived.swap(false, Relaxed);
        if (room || cramped) && probing() {
            let due = {
                let mut state = self.state();
                let due = !state.host_wrote
                    && (arrived || frame.wrapping_sub(state.probed) >= state.probe_every.max(4));
                if due {
                    state.probed = frame;
                }
                due
            };
            if due && self.next_level_arrived() {
                // (Made again, the texture gets its levels by `first_resident`,
                // which asks for a level's last byte to be readable: a level
                // whose first bytes share a mapped page with the smaller ones
                // looks arrived to the samples above and is not there for
                // that. Some 220 textures were made again every dozen frames
                // for it, 2,840 times a minute in a still shot, run pa1: asked
                // the same way here, and less and less often while it says no.)
                if cramped && !self.level_end_readable(self.skip - 1) {
                    let mut state = self.state();
                    state.grew = 0;
                    state.probe_every = (state.probe_every.max(4) * 2).min(256);
                    return;
                }
                if cramped {
                    // When all levels up to `cap_skip` are already readable and
                    // non-zero (e.g. BC7/BC5 128->256 at `XH_GPU_TEXTURE_MAX=256`),
                    // `HostTexture::make` will never keep any larger level, so
                    // remake at once without waiting `SETTLE_FRAMES`.
                    if self.cap_levels_ready() {
                        OUTGROWN.fetch_add(1, Relaxed);
                        self.remake.store(true, Relaxed);
                        kept_events::named(self);
                        return;
                    }
                    // No room for it here: made again, larger; once the
                    // level is still there some frames on (the title maps a
                    // texture's levels one after the other within a few
                    // frames: made again at once it was made again for each
                    // of them, 26,800 times for 16,000 textures in run nj1).
                    let mut state = self.state();
                    if state.grew == 0 {
                        state.grew = frame.max(1);
                        state.probe_every = SETTLE_FRAMES;
                        return;
                    }
                    if frame.wrapping_sub(state.grew) < SETTLE_FRAMES {
                        return;
                    }
                    OUTGROWN.fetch_add(1, Relaxed);
                    self.remake.store(true, Relaxed);
                    kept_events::named(self);
                    return;
                }
                PROBED.fetch_add(1, Relaxed);
                REUPLOADS.fetch_add(1, Relaxed);
                let before = self.resident_from.load(Relaxed);
                upload(None);
                // (The level was there by the look's few samples and the
                // upload still did not take it: looked for less often, not
                // uploaded again every fourth frame, 40,000 times in run nh1.)
                let mut state = self.state();
                state.probe_every = if self.resident_from.load(Relaxed) < before {
                    4
                } else {
                    (state.probe_every.max(4) * 2).min(256)
                };
                return;
            }
        }
        // When batched GPU fingerprinting is active, `for_draw` still checks
        // `written_piecewise()` textures (Bink2 video planes, glyph atlases,
        // CPU occluder depth) synchronously: during front-end/intro video
        // playback `heap_syncs == 0` so `look_at_held` never runs, transient
        // table slots are unkept before `look_at_held`, and triple-buffered
        // video planes need 0-latency upload before the draw to avoid stale
        // or backwards frames. Non-piecewise textures (mipmapped/BC assets)
        // are checked in one GPU pass by `look_at_held`.
        let (start, end) = self.memory_range();
        let mem_size = end.saturating_sub(start);
        if !kept_look && super::detile::gpu_fingerprint_enabled() && !self.written_piecewise() {
            return;
        }
        // Piecewise textures actively drawn via `for_draw` are checked
        // synchronously there; skip redundant async GPU checks in
        // `look_at_held` so they don't clobber `state.looked` before the draw.
        if kept_look && self.written_piecewise() {
            let last_draw = self.last_draw_frame.load(Relaxed);
            if last_draw != u32::MAX && frame.wrapping_sub(last_draw) <= 4 {
                return;
            }
        }
        {
            let mut state = self.state();
            if state.host_wrote {
                return;
            }
            // Immutable mipmapped BC1-BC7 asset textures come from `.rpf` files
            // (storage writes already mark them stale via `memory_written`).
            // Start their periodic re-hash backoff at 256 frames so `kept_look`
            // does not immediately re-wrap and read 700+ MB of cold guest texture
            // RAM through `arena` slabs right after upload.
            if state.looked == 0
                && state.changes == 0
                && !self.written_piecewise()
                && self.format.class == Class::Block
                && self.mips > 1
            {
                state.looked = frame;
                state.every = 256;
                return;
            }
            if frame.wrapping_sub(state.looked) < state.every.max(1) {
                return;
            }
            state.looked = frame;
        }
        // (`XH_MEM_FILE_BACKED`: memory given back holds what its file holds, as when it
        // was last read; a request that writes it says so itself. Nothing to look for.)
        {
            let (start, end) = self.memory_range();
            let timed = super::exec::retire::counters_on().then(std::time::Instant::now);
            let gone =
                xenora_host::services::memory::filed::any_gone(start, end.saturating_sub(start));
            if let Some(t) = timed {
                fast::GONE_ASKS.fetch_add(1, Relaxed);
                fast::GONE_ASK_MICROS.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
            }
            if gone {
                return;
            }
        }
        if kept_look
            && super::detile::gpu_fingerprint_enabled()
            && let Some((host, reqs)) = gpu_batch
            && let Some(req) = self.gpu_fingerprint_req(host)
        {
            reqs.push(req);
            return;
        }
        // (`XH_GPU_PIECEWISE_STRIPES`: a texture read whole at each look is first
        // looked at in a few stripes; unchanged there, the whole read waits for a
        // later look. With the overlap counters: what the looks cost, by caller.)
        let timed = super::exec::retire::counters_on().then(std::time::Instant::now);
        fast::LAST.set(None);
        let print = match stripes::decide(self, mem_size) {
            stripes::Decision::Unchanged(known) => known,
            stripes::Decision::Whole => self.fingerprint(),
            stripes::Decision::Check(known) => {
                let whole = self.fingerprint();
                stripes::checked(self, known, whole, mem_size);
                whole
            }
        };
        if let Some(started) = timed {
            stripes::LOOK_MICROS[usize::from(kept_look)]
                .fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            stripes::LOOKS[usize::from(kept_look)].fetch_add(1, Relaxed);
        }
        let made_fast = fast::LAST.take();
        let changed = {
            let mut state = self.state();
            let changed = print.is_some() && state.print.is_some() && print != state.print;
            fast::compare(self, &mut state, print, made_fast, changed);
            state.changes += u32::from(changed);
            // One seen to change is looked at often; one that never did,
            // rarely (looking is reading it: all of it, if piecewise).
            // (A small one, at most `XH_GPU_TEXTURE_LOOK_KB` of memory, 1024 by
            // default: every frame. The title's CPU-rasterised occluder depth
            // is such a texture, rewritten each frame and read by the depth
            // pyramid its culling tests against; seen up to eight frames late,
            // the culling of a frame used the occluders of an earlier view.)
            static SMALL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let small = *SMALL.get_or_init(|| {
                std::env::var("XH_GPU_TEXTURE_LOOK_KB")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(1024)
                    << 10
            });
            let most = match (self.written_piecewise(), state.changes) {
                (true, _) if mem_size <= small && !kept_look => 1,
                // Actively drawn dynamic piecewise textures (e.g. Bink2 4K/1080p Y/Cr/Cb
                // video planes > 1 MiB) must check every frame so a repeated 30 fps frame
                // across consecutive presents never backs `state.every` off to 2..8 frames.
                (true, 1..) if !kept_look => 1,
                (true, 1..) => 8,
                (true, 0) => 32,
                // (Compressed blocks come from the title's files, whose arrival
                // the storage layer tells: looked at rarely.)
                (false, _) if self.format.class == Class::Block => 256,
                (false, _) => 64,
            };
            state.every = if changed {
                1
            } else {
                (state.every.max(1) * 2).min(most)
            };
            if state.print.is_none() {
                state.print = print;
            }
            changed
        };
        if changed {
            REUPLOADS.fetch_add(1, Relaxed);
            upload(print);
        }
    }

    /// Where the title's levels lie in its memory ([`Self::ranges`]).
    fn level_ranges(&self) -> &[(usize, usize)] {
        self.ranges.get_or_init(|| {
            if self.slices != 1
                || self.depth != 1
                || self.samples != 1
                || self.desc.dimension == TEXTURE_3D
                || self.host_only
            {
                return Vec::new();
            }
            let Some(layout) = crate::resource::texture_layout(&self.desc) else {
                return Vec::new();
            };
            let layout = &layout.planes[0].layout;
            if layout.slices != 1
                || layout.thick
                || layout.mips.is_empty()
                || layout.mips.len() > 32
            {
                return Vec::new();
            }
            // (The console layout: the smallest levels share the first block,
            // the others follow from the smallest up, level 0 last.)
            let tail = (layout.first_tail_mip as usize).min(layout.mips.len());
            (0..tail)
                .map(|level| {
                    let end = if level == 0 {
                        layout.slice_size
                    } else {
                        layout.mips[level - 1].offset
                    };
                    (layout.mips[level].offset as usize, end as usize)
                })
                .collect()
        })
    }

    /// Where the next other title texture that was uploaded and read by a
    /// draw lately starts inside this one's memory (bytes from its start),
    /// if one does.
    fn next_start(&self, size: usize) -> Option<usize> {
        let start = self.memory;
        if size < 2 {
            return None;
        }
        let frame = super::stats::C.frames.load(Relaxed) as u32;
        let filled = lock(&FILLED);
        for (&at, (_, _, other)) in filled.range(start + 1..start + size) {
            if let Some(other) = other.upgrade()
                && !std::ptr::eq(&*other, self)
                && frame.wrapping_sub(other.seen.load(Relaxed)) < NEIGHBOUR_FRAMES
            {
                return Some(at - start);
            }
        }
        None
    }

    /// Whether title level `level` has readable, non-zero bytes in title memory
    /// right now (and is not cut off by a neighbour texture). Supports both
    /// single-slice 2D textures (`level_ranges`) and multi-slice 2D arrays /
    /// cubemaps (`slices > 1`).
    fn level_arrived(&self, level: u32) -> bool {
        if self.resident_from.load(Relaxed) == 0
            && level < self.skip
            && !self.level_end_readable(level)
        {
            return false;
        }
        let sample_span = |base: usize, from: usize, to: usize| -> bool {
            if to <= from + 64 {
                return false;
            }
            let mut bytes = [0u8; 64];
            (1..8).step_by(2).any(|eighth| {
                let at = base + from + ((to - from) / 8 * eighth & !63);
                crate::null::read_into(at as *const u8, &mut bytes) && bytes.iter().any(|&b| b != 0)
            })
        };
        if let Some(&(from, to)) = self.level_ranges().get(level as usize) {
            if neighbour_on() && self.next_start(to).is_some_and(|at| at < to) {
                return false;
            }
            return sample_span(self.memory, from, to);
        }
        if self.slices > 1
            && self.depth == 1
            && self.samples == 1
            && self.desc.dimension != TEXTURE_3D
            && !self.host_only
        {
            if !self.level_end_readable(level) {
                return false;
            }
            let Some(t) = crate::resource::texture_layout(&self.desc) else {
                return false;
            };
            let layout = &t.planes[0].layout;
            let tail = (layout.first_tail_mip as usize).min(layout.mips.len());
            if layout.thick || layout.slices <= 1 || (level as usize) >= tail {
                return false;
            }
            let Ok(total_end) = usize::try_from(layout.bytes_from(level)) else {
                return false;
            };
            if neighbour_on() && self.next_start(total_end).is_some_and(|at| at < total_end) {
                return false;
            }
            let from = layout.mips[level as usize].offset as usize;
            let to = (if level == 0 {
                layout.slice_size
            } else {
                layout.mips[level as usize - 1].offset
            }) as usize;
            let slice_bytes = layout.slice_size as usize;
            let n = layout.slices as usize;
            // Check final slice first, then slice 0 and two interior slices so a
            // blank slice never masks newly streamed array mips.
            let candidates = [n - 1, 0, n / 2, n / 4];
            return candidates
                .into_iter()
                .any(|s| sample_span(self.memory + s * slice_bytes, from, to));
        }
        false
    }

    /// Whether the level above the first resident one has bytes in the
    /// title's memory now that it did not have when the texture was
    /// uploaded: readable, not all zero (and not another texture's).
    fn next_level_arrived(&self) -> bool {
        let Some(level) = (self.resident_from.load(Relaxed) + self.skip).checked_sub(1) else {
            return false;
        };
        self.level_arrived(level)
    }

    /// Whether all levels this host texture will ever keep (`>= cap_skip`) are
    /// already readable and non-zero so `cramped` can remake without waiting
    /// `SETTLE_FRAMES`.
    fn cap_levels_ready(&self) -> bool {
        self.skip.saturating_sub(1) <= self.cap_skip
            || (self.level_end_readable(self.cap_skip) && self.level_arrived(self.cap_skip))
    }

    /// Whether the last byte of the title's level `level` (and so, by the
    /// layout, of every smaller one) can be read: [`first_resident`]'s test.
    fn level_end_readable(&self, level: u32) -> bool {
        let Some(layout) = crate::resource::texture_layout(&self.desc) else {
            return false;
        };
        let have = layout.planes[0].layout.bytes_from(level);
        if have == 0 {
            return false;
        }
        let Ok(have) = usize::try_from(have) else {
            return false;
        };
        if let Some(avail) = vm_readable_bytes(self.memory, have) {
            return avail >= have;
        }
        let mut byte = [0u8; 1];
        crate::null::read_into((self.memory + have - 1) as *const u8, &mut byte)
    }

    /// Texels across and down at mip `level`.
    /// The first mip level with the title's data (see `resident_from`).
    pub(crate) fn resident_from(&self) -> u32 {
        if self.host_only {
            0
        } else {
            self.resident_from.load(Relaxed)
        }
    }

    pub(crate) fn level_size(&self, level: u32) -> (u32, u32, u32) {
        (
            (self.width >> level).max(1),
            (self.height >> level).max(1),
            (self.depth >> level).max(1),
        )
    }

    /// The texture's one plane in the console's layout and where it lies in
    /// title memory, for [`super::texback`]; none for a texture without
    /// title memory, with planes, in a tiling mode the layout library does
    /// not address, or with levels left out on the host.
    ///
    /// `xor`: the pipe configuration to address an XOR mode (`_X`, `_T`)
    /// with, the default layout of every texture the title allows as a
    /// render target or depth buffer; without it those are refused, as
    /// before the layout library had their tables.
    pub(crate) fn title_plane(
        &self,
        xor: Option<victory_formats::texture::PipeConfig>,
    ) -> Result<(victory_formats::texture::Layout, usize), &'static str> {
        if self.memory == 0 {
            return Err("it has no title memory");
        }
        if self.skip != 0 {
            return Err("levels left out on the host");
        }
        if self.samples > 1 {
            return Err("multisampled");
        }
        let t = crate::resource::texture_layout(&self.desc).ok_or("no console layout for it")?;
        let [plane] = &t.planes[..] else {
            return Err("more than one plane");
        };
        let layout = match xor {
            Some(config) if !plane.layout.addressable() => plane.layout.clone().with_xor(config),
            _ => plane.layout.clone(),
        };
        if !layout.addressable() {
            return Err(if layout.desc.swizzle.xor() {
                if xor.is_some() {
                    "an XOR tiling mode without tables"
                } else {
                    "an XOR tiling mode (XH_GPU_TEXTURE_BACK_XOR=1 addresses these)"
                }
            } else {
                "a tiling mode the layout library does not address"
            });
        }
        Ok((
            layout,
            self.memory
                + usize::try_from(plane.offset)
                    .map_err(|_| "its plane lies past the address space")?,
        ))
    }

    /// What a refusal of [`Self::title_plane`] is about: the title's
    /// description of the texture and where it lies.
    pub(crate) fn title_facts(&self) -> String {
        let swizzle = crate::resource::texture_layout(&self.desc)
            .and_then(|t| t.planes.first().map(|p| p.layout.desc.swizzle.0));
        format!(
            "memory {:#x} flags {:#x} layout {:#x} swizzle {:?} samples {} host_only {}",
            self.memory, self.desc.flags, self.desc.layout, swizzle, self.samples, self.host_only
        )
    }

    /// Fills the texture from the title's memory: every mip level and array
    /// slice that has memory, detiled. The memory is read through the
    /// kernel, so a texture whose memory is gone (or was never committed)
    /// is an error, not a fault.
    pub(crate) fn upload(&self) -> Result<Uploaded, &'static str> {
        self.upload_with_print(None)
    }

    fn upload_with_print(&self, precomputed_print: Option<u64>) -> Result<Uploaded, &'static str> {
        if self.host_only {
            return Err("its contents are the host's");
        }
        if !self.format.exact || !matches!(self.format.class, Class::Color | Class::Block) {
            return Err("stored differently on the host: needs a conversion");
        }
        if self.samples > 1 {
            return Err("multisampled");
        }
        let layout =
            crate::resource::texture_layout(&self.desc).ok_or("no console layout for it")?;
        let layout = &layout.planes[0].layout;
        if !layout.addressable() {
            return Err("a tiling mode the layout library does not address");
        }
        let size = usize::try_from(layout.size).map_err(|_| "too large")?;
        // The levels from the first the host texture has (`XH_GPU_TEXTURE_USED_ONLY`:
        // those the cap left out are not read), if all of them are there,
        // else the smaller levels from the first that is.
        let mut first_level = if used_only() {
            self.skip.min((self.mips + self.skip).saturating_sub(1))
        } else {
            0
        };
        let last = (self.mips + self.skip).saturating_sub(1);

        // Zero-copy GPU detile path (`XH_GPU_DETILE`): reads AMD RDNA2 tiled bytes
        // directly from `arena` Metal slabs without `mach_vm_read_overwrite`, CPU
        // allocations, CPU detiling, or `replaceRegion`.
        let host_opt = {
            #[cfg(test)]
            {
                super::test_host()
            }
            #[cfg(not(test))]
            {
                super::host()
            }
        };
        if super::detile::enabled()
            && let Some(host) = host_opt
            && let Ok(max_have) = usize::try_from(layout.bytes_from(first_level))
            && let Some(avail) = vm_readable_bytes(self.memory, max_have)
        {
            let mut gpu_first = first_level;
            let mut have = 0usize;
            loop {
                let need =
                    usize::try_from(layout.bytes_from(gpu_first)).map_err(|_| "too large")?;
                if need <= avail {
                    have = need;
                    break;
                }
                gpu_first += 1;
                if gpu_first >= self.mips + self.skip
                    || layout.bytes_from(gpu_first) as usize >= need
                {
                    return Err(NOT_READABLE);
                }
            }
            if neighbour_on() && gpu_first < last {
                if let Some(limit) = self.next_start(size) {
                    let before = gpu_first;
                    while gpu_first < last && layout.bytes_from(gpu_first) as usize > limit {
                        gpu_first += 1;
                    }
                    NEIGHBOUR_CUTS.fetch_add(u64::from(gpu_first > before), Relaxed);
                }
            }
            if zero_levels() && gpu_first < last {
                let ranges = self.level_ranges();
                let before = gpu_first;
                while gpu_first < last {
                    let Some(&(from, to)) = ranges.get(gpu_first as usize) else {
                        break;
                    };
                    if !(from < to && to <= have)
                        || memory_range_nonzero(self.memory + from, to - from)
                    {
                        break;
                    }
                    gpu_first += 1;
                }
                ZEROED_LEVELS.fetch_add(u64::from(gpu_first - before), Relaxed);
            }
            have = usize::try_from(layout.bytes_from(gpu_first))
                .unwrap_or(have)
                .min(have);
            if have > 0
                && let Some(src_view) = super::arena::lookup_or_wrap(host, self.memory, have)
            {
                // Keep `state.print` in sync for `written_piecewise()` textures
                // checked synchronously by `for_draw()` (e.g. Bink2 video planes,
                // glyph atlases, CPU occluder depth). Computed before GPU detile
                // so a concurrent title write can never be missed.
                let cpu_print = if precomputed_print.is_some() {
                    precomputed_print
                } else if self.written_piecewise() {
                    self.fingerprint()
                } else {
                    None
                };
                let cur_gen = self.upload_gen.fetch_add(1, Relaxed).wrapping_add(1);
                let attach_hash = if super::detile::gpu_fingerprint_enabled() {
                    self.me.get().and_then(|me| {
                        let (mstart, mend) = self.memory_range();
                        let msize = mend.saturating_sub(mstart).min(have);
                        let byte_len = u32::try_from(msize).ok().filter(|&n| n >= 64)?;
                        Some(super::detile::UploadHashAttach {
                            texture: me.clone(),
                            upload_gen: cur_gen,
                            byte_len,
                            whole: self.written_piecewise() && msize <= piecewise_whole_bytes(),
                        })
                    })
                } else {
                    None
                };
                if let Some(gpu_res) = super::detile::enqueue_upload(
                    host,
                    self.texture(),
                    layout,
                    &src_view,
                    gpu_first,
                    self.skip,
                    self.mips,
                    self.slices,
                    |l| self.level_size(l),
                    attach_hash,
                ) {
                    UPLOAD_NOT_READ.fetch_add(size.saturating_sub(have) as u64, Relaxed);
                    let uploaded = Uploaded {
                        first_level: gpu_first,
                        subresources: gpu_res.subresources,
                        bytes: gpu_res.bytes,
                        nonzero: true,
                    };
                    {
                        let mut state = self.state();
                        state.current = true;
                        state.gpu_print = None;
                        state.print = cpu_print;
                    }
                    self.stale_flag.store(false, Relaxed);
                    UPLOADS.fetch_add(1, Relaxed);
                    UPLOADED_BYTES.fetch_add(uploaded.bytes, Relaxed);
                    {
                        let mut by = lock(&UPLOADED_BY);
                        let e = by.entry(self.memory).or_insert((
                            0,
                            0,
                            self.dxgi,
                            self.width,
                            self.height,
                            self.mips,
                            self.skip,
                        ));
                        e.0 += 1;
                        e.1 += uploaded.bytes;
                    }
                    self.resident_from
                        .store(uploaded.first_level.saturating_sub(self.skip), Relaxed);
                    kept_events::named(self);
                    self.last_use_frame
                        .store(super::stats::C.frames.load(Relaxed) as u32, Relaxed);
                    note_filled(self);
                    return Ok(uploaded);
                }
            }
        }

        let mut tiled =
            vec![0u8; usize::try_from(layout.bytes_from(first_level)).map_err(|_| "too large")?];
        let not_read = size.saturating_sub(tiled.len());
        loop {
            let have = usize::try_from(layout.bytes_from(first_level)).map_err(|_| "too large")?;
            if crate::null::read_into(self.memory as *const u8, &mut tiled[..have]) {
                tiled.truncate(have);
                break;
            }
            first_level += 1;
            if first_level >= self.mips + self.skip
                || layout.bytes_from(first_level) as usize >= have
            {
                return Err(NOT_READABLE);
            }
        }
        UPLOAD_READ.fetch_add(tiled.len() as u64, Relaxed);
        UPLOAD_NOT_READ.fetch_add(not_read as u64, Relaxed);
        // Levels the memory under them says are not the title's (yet).
        if neighbour_on() && first_level < last {
            // The next texture starts where larger levels would be: the
            // bytes from there on are its own.
            if let Some(limit) = self.next_start(size) {
                let before = first_level;
                while first_level < last && layout.bytes_from(first_level) as usize > limit {
                    first_level += 1;
                }
                NEIGHBOUR_CUTS.fetch_add(u64::from(first_level > before), Relaxed);
            }
        }
        if zero_levels() && first_level < last {
            let ranges = self.level_ranges();
            let before = first_level;
            while first_level < last {
                let Some(&(from, to)) = ranges.get(first_level as usize) else {
                    break;
                };
                // (A level this cannot place in the bytes read counts as resident.)
                if !(from < to && to <= tiled.len()) || tiled[from..to].iter().any(|&b| b != 0) {
                    break;
                }
                first_level += 1;
            }
            ZEROED_LEVELS.fetch_add(u64::from(first_level - before), Relaxed);
        }
        let nonzero = tiled.iter().any(|&b| b != 0);
        let element = layout.desc.element_bytes as usize;
        let mut uploaded = Uploaded {
            first_level,
            subresources: 0,
            bytes: 0,
            nonzero,
        };
        let mut linear = Vec::new();
        for level in first_level.max(self.skip)..self.mips + self.skip {
            let Some(mip) = layout.mips.get(level as usize) else {
                break;
            };
            let row = mip.width as usize * element;
            let image = row * mip.height as usize;
            let (w, h, d) = self.level_size(level - self.skip);
            for slice in 0..self.slices {
                linear.clear();
                linear.resize(image * mip.depth as usize, 0);
                layout
                    .detile(&tiled, level, slice, &mut linear, row, image)
                    .map_err(|_| "detiling failed")?;
                let tex = self.texture();
                if objc2_metal::MTLResource::storageMode(&*tex.0) == MTLStorageMode::Private {
                    #[cfg(test)]
                    let host = super::test_host();
                    #[cfg(not(test))]
                    let host = super::host();
                    let Some(host) = host else {
                        return Err("no host for private texture upload");
                    };
                    let Some(staging) = (unsafe {
                        host.device.newBufferWithBytes_length_options(
                            NonNull::new_unchecked(linear.as_mut_ptr().cast()),
                            linear.len(),
                            MTLResourceOptions::StorageModeShared,
                        )
                    }) else {
                        return Err("no staging buffer for private texture upload");
                    };
                    if let Some(cmd) = host.queue.commandBuffer()
                        && let Some(blit) = cmd.blitCommandEncoder()
                    {
                        unsafe {
                            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                                &staging,
                                0,
                                row,
                                image,
                                MTLSize { width: w as usize, height: h as usize, depth: d as usize },
                                &tex.0,
                                slice as usize,
                                (level - self.skip) as usize,
                                MTLOrigin { x: 0, y: 0, z: 0 },
                            );
                        }
                        blit.endEncoding();
                        cmd.commit();
                    }
                } else {
                    let region = MTLRegion {
                        origin: MTLOrigin { x: 0, y: 0, z: 0 },
                        size: MTLSize {
                            width: w as usize,
                            height: h as usize,
                            depth: d as usize,
                        },
                    };
                    // SAFETY: `linear` holds `depth` images of `image` bytes in
                    // rows of `row`, which is what the region of this level is
                    // in the texture's format.
                    unsafe {
                        tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                            region,
                            (level - self.skip) as usize,
                            slice as usize,
                            NonNull::new_unchecked(linear.as_mut_ptr().cast()),
                            row,
                            image,
                        );
                    }
                }
                uploaded.subresources += 1;
                uploaded.bytes += linear.len() as u64;
            }
        }
        let print = precomputed_print.or_else(|| self.fingerprint());
        self.upload_gen.fetch_add(1, Relaxed);
        {
            let mut state = self.state();
            state.current = true;
            state.print = print;
        }
        self.stale_flag.store(false, Relaxed);
        UPLOADS.fetch_add(1, Relaxed);
        UPLOADED_BYTES.fetch_add(uploaded.bytes, Relaxed);
        {
            // (Which textures the uploads are of: `most_uploaded`.)
            let mut by = lock(&UPLOADED_BY);
            let e = by.entry(self.memory).or_insert((
                0,
                0,
                self.dxgi,
                self.width,
                self.height,
                self.mips,
                self.skip,
            ));
            e.0 += 1;
            e.1 += uploaded.bytes;
        }
        self.resident_from
            .store(uploaded.first_level.saturating_sub(self.skip), Relaxed);
        kept_events::named(self);
        self.last_use_frame
            .store(super::stats::C.frames.load(Relaxed) as u32, Relaxed);
        note_filled(self);
        Ok(uploaded)
    }

    /// The title memory the host texture is made from: all of the
    /// texture's, or (`XH_GPU_TEXTURE_USED_ONLY`) of a texture with its
    /// largest levels left out the memory of the levels it has, which is
    /// the start of it.
    fn memory_range(&self) -> (usize, usize) {
        *self.span.get_or_init(|| {
            let layout = crate::resource::texture_layout(&self.desc);
            let size = layout.as_ref().map_or(0, |t| t.size as usize);
            let used = match &layout {
                Some(t) if used_only() && self.skip > 0 && !self.host_only => {
                    usize::try_from(t.planes[0].layout.bytes_from(self.skip))
                        .ok()
                        .filter(|&b| b != 0)
                        .map_or(size, |b| b.min(size))
                }
                _ => size,
            };
            (self.memory, self.memory + used)
        })
    }

    /// End of the title memory range that could supply levels up to `cap_skip`.
    /// Equal to `memory_range().1` unless `self.skip > self.cap_skip` (`cramped`),
    /// where newly streamed higher mips land in `[used_end, cap_end)`.
    fn cap_memory_end(&self) -> usize {
        let (start, used_end) = self.memory_range();
        if self.host_only || self.skip <= self.cap_skip {
            return used_end;
        }
        let Some(t) = crate::resource::texture_layout(&self.desc) else {
            return used_end;
        };
        let size = t.size as usize;
        let cap_bytes = if used_only() && self.cap_skip > 0 {
            usize::try_from(t.planes[0].layout.bytes_from(self.cap_skip))
                .ok()
                .filter(|&b| b != 0)
                .map_or(size, |b| b.min(size))
        } else {
            size
        };
        start.saturating_add(cap_bytes).max(used_end)
    }
}

/// Clears every level and slice of a new target to zero. A title's
/// texture starts as the zeroed memory it was allocated in; a new Metal
/// texture holds whatever its storage held (seen: not zeros on an Apple
/// GPU), and a title may read or present a target before it draws to it.
///
/// shortcut: a target with more than 64 subresources, and an
/// unordered-access texture that is no render target, start undefined.
fn zero(
    host: &Host,
    texture: &ProtocolObject<dyn MTLTexture>,
    class: Class,
    (mips, slices, depth): (u32, u32, u32),
) {
    use objc2_metal::{
        MTLClearColor, MTLCommandEncoder, MTLLoadAction, MTLRenderPassDescriptor, MTLStoreAction,
    };
    if u64::from(mips) * u64::from(slices) * u64::from(depth) > 64 {
        return;
    }
    let Some(commands) = host.queue.commandBuffer() else {
        return;
    };
    for level in 0..mips {
        let planes = if depth > 1 {
            (depth >> level).max(1)
        } else {
            1
        };
        for slice in 0..slices {
            for plane in 0..planes {
                let pass = MTLRenderPassDescriptor::new();
                match class {
                    Class::Depth | Class::DepthStencil => {
                        let attachment = pass.depthAttachment();
                        attachment.setTexture(Some(texture));
                        attachment.setLevel(level as usize);
                        attachment.setSlice(slice as usize);
                        attachment.setLoadAction(MTLLoadAction::Clear);
                        attachment.setStoreAction(MTLStoreAction::Store);
                        attachment.setClearDepth(0.0);
                        if class == Class::DepthStencil {
                            let attachment = pass.stencilAttachment();
                            attachment.setTexture(Some(texture));
                            attachment.setLevel(level as usize);
                            attachment.setSlice(slice as usize);
                            attachment.setLoadAction(MTLLoadAction::Clear);
                            attachment.setStoreAction(MTLStoreAction::Store);
                            attachment.setClearStencil(0);
                        }
                    }
                    _ => {
                        // SAFETY: attachment 0 exists.
                        let attachment =
                            unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
                        attachment.setTexture(Some(texture));
                        attachment.setLevel(level as usize);
                        attachment.setSlice(slice as usize);
                        attachment.setDepthPlane(plane as usize);
                        attachment.setLoadAction(MTLLoadAction::Clear);
                        attachment.setStoreAction(MTLStoreAction::Store);
                        attachment.setClearColor(MTLClearColor {
                            red: 0.0,
                            green: 0.0,
                            blue: 0.0,
                            alpha: 0.0,
                        });
                    }
                }
                if let Some(encoder) = commands.renderCommandEncoderWithDescriptor(&pass) {
                    encoder.endEncoding();
                }
            }
        }
    }
    // Not waited for: Metal orders later uses of the texture behind it.
    commands.commit();
}

/// Host textures by title resource.
static TEXTURES: Mutex<Option<HashMap<usize, Arc<HostTexture>>>> = Mutex::new(None);
/// Title textures the host could not make a texture for (asked once).
static REFUSED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// Uploaded title-filled textures by the start of their memory, for
/// [`memory_written`]: `(used_end, cap_end, texture)`.
static FILLED: Mutex<BTreeMap<usize, (usize, usize, std::sync::Weak<HostTexture>)>> =
    Mutex::new(BTreeMap::new());
/// The longest range in `FILLED`.
static LONGEST: AtomicU64 = AtomicU64::new(0);

pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static MADE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes of the host textures alive now (made minus dropped).
pub(crate) static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Of those, the textures the title fills (not targets, depth buffers or
/// unordered-access textures): what the heap pass's budget is counted in.
/// (Counted in all of them, the targets alone used the budget up and most
/// materials got no texture: black albedo, run f4.)
pub(crate) static FILLED_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);

/// For the memory census (`XH_MEM_CENSUS=1`): live host textures by role
/// (0 title-filled, 1 render target, 2 depth, 3 unordered) and by role and
/// Metal pixel format, count and bytes. Kept always (a few atomics and one
/// small map touched per texture made or dropped).
pub(crate) static ROLE_LIVE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) static ROLE_FORMAT: Mutex<BTreeMap<(u8, u64), (u64, u64)>> = Mutex::new(BTreeMap::new());

pub(crate) fn role_of(flags: u32) -> u8 {
    if flags & DEPTH != 0 {
        2
    } else if flags & RENDER_TARGET != 0 {
        1
    } else if flags & UNORDERED != 0 {
        3
    } else {
        0
    }
}

fn census_add(flags: u32, format: u64, bytes: u64, made: bool) {
    let role = role_of(flags);
    let live = &ROLE_LIVE[role as usize];
    let mut map = ROLE_FORMAT.lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry((role, format)).or_insert((0, 0));
    if made {
        live.fetch_add(bytes, Relaxed);
        *entry = (entry.0 + 1, entry.1 + bytes);
    } else {
        let _ = live.fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(bytes)));
        *entry = (entry.0.saturating_sub(1), entry.1.saturating_sub(bytes));
    }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        // (A view of another texture has no memory of its own.)
        if self.source.is_some() {
            return;
        }
        // (Never made: nothing was counted.)
        let Some(made) = self.made.get() else { return };
        let size = self.alloc_bytes.load(Relaxed);
        if !self.purged.load(Relaxed) {
            let _ =
                LIVE_BYTES.fetch_update(Relaxed, Relaxed, |live| Some(live.saturating_sub(size)));
            census_add(self.desc.flags, made.0.pixelFormat().0 as u64, size, false);
        }
        if !self.host_only {
            let _ = FILLED_LIVE_BYTES
                .fetch_update(Relaxed, Relaxed, |live| Some(live.saturating_sub(size)));
            if self.evicted.load(Relaxed) {
                let _ = EVICTING_BYTES
                    .fetch_update(Relaxed, Relaxed, |ev| Some(ev.saturating_sub(size)));
            }
        }
        for (total, mine) in CENSUS
            .iter()
            .zip(self.census)
            .chain(CENSUS_RESIDENT.iter().zip(self.census_resident))
        {
            let _ = total.fetch_update(Relaxed, Relaxed, |live| Some(live.saturating_sub(mine)));
        }
        if self.census_resident[1] > self.census_resident[0] {
            let _ = ABOVE_256.fetch_update(Relaxed, Relaxed, |live| Some(live.saturating_sub(1)));
        }
    }
}
/// Uploads by texture (its memory): how often, bytes, format, host size,
/// levels and levels left out.
static UPLOADED_BY: Mutex<BTreeMap<usize, (u64, u64, u32, u32, u32, u32, u32)>> =
    Mutex::new(BTreeMap::new());

/// The textures uploaded most (by bytes) since this was last asked, for the
/// log: a few textures the title rewrites in every frame can be most of a
/// frame's uploads.
pub(crate) fn most_uploaded() -> String {
    let mut by = lock(&UPLOADED_BY);
    let mut all: Vec<(usize, (u64, u64, u32, u32, u32, u32, u32))> =
        by.iter().map(|(k, v)| (*k, *v)).collect();
    by.clear();
    let (times, bytes) = all.iter().fold((0, 0), |(t, b), (_, v)| (t + v.0, b + v.1));
    all.sort_unstable_by_key(|(_, v)| std::cmp::Reverse(v.1));
    let top: Vec<String> = all
        .iter()
        .take(10)
        .map(|(at, (n, b, dxgi, w, h, mips, skip))| {
            format!(
                "{at:x} dxgi {dxgi} {w}x{h} levels {mips} left out {skip}: {n} times {} KiB",
                b >> 10
            )
        })
        .collect();
    format!(
        "{} textures {times} uploads {} MiB | {}",
        all.len(),
        bytes >> 20,
        top.join(" | ")
    )
}

/// Uploads the kept look left for a later frame (`XH_GPU_KEPT_UPLOAD_MS`).
pub(crate) static UPLOADS_PUT_OFF: AtomicU64 = AtomicU64::new(0);
pub(crate) static UPLOADS: AtomicU64 = AtomicU64::new(0);
/// Uploads that failed, and uploads made again because the title was seen
/// to have rewritten the memory.
pub(crate) static UPLOADS_FAILED: AtomicU64 = AtomicU64::new(0);
pub(crate) static REUPLOADS: AtomicU64 = AtomicU64::new(0);
/// Levels left out of uploads because their bytes were all zero, uploads
/// that left levels out for lying behind another texture's start, and
/// uploads the probe for an arrived level made again; entries of the
/// heap whose minimum LOD was made again for new resident levels.
pub(crate) static ZEROED_LEVELS: AtomicU64 = AtomicU64::new(0);
pub(crate) static NEIGHBOUR_CUTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PROBED: AtomicU64 = AtomicU64::new(0);
pub(crate) static CLAMPS_REMADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static UPLOADED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static REFUSALS: AtomicU64 = AtomicU64::new(0);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn note_filled(texture: &HostTexture) {
    let (start, end) = texture.memory_range();
    let cap_end = texture.cap_memory_end().max(end);
    LONGEST.fetch_max((cap_end - start) as u64, Relaxed);
    if let Some(me) = texture.me.get() {
        let mut filled = lock(&FILLED);
        let was = filled.insert(start, (end, cap_end, me.clone()));
        if neighbour_on() && was.is_none_or(|(_, _, w)| !std::ptr::eq(w.as_ptr(), me.as_ptr())) {
            // A texture that starts inside another's memory: that one is
            // uploaded again, without the levels that are this one's.
            let longest = LONGEST.load(Relaxed) as usize;
            for (_, (stop, _, other)) in filled.range(start.saturating_sub(longest)..start) {
                if *stop > start
                    && let Some(other) = other.upgrade()
                    && !std::ptr::eq(&*other, texture)
                {
                    let mut st = other.state();
                    st.current = false;
                    if !st.host_wrote {
                        other.stale_flag.store(true, Relaxed);
                        kept_events::named(&other);
                    }
                }
            }
        }
    }
}

/// The host texture of title texture `resource`, made now if it is not
/// there; `None` for buffers and for what the host has no texture for.
static PLACED_SHADER_VIEWED: std::sync::RwLock<Option<HashSet<usize>>> =
    std::sync::RwLock::new(None);

fn is_placed_shader_viewed(memory: usize) -> bool {
    memory != 0
        && PLACED_SHADER_VIEWED
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|s| s.contains(&memory))
}

pub(crate) fn mark_resource_shader_viewed(resource: usize) {
    if let Some(found) = lock(&TEXTURES)
        .as_ref()
        .and_then(|t| t.get(&resource))
        .cloned()
    {
        found.mark_shader_viewed();
    }
}

pub(crate) fn mark_placed_shader_viewed(memory: usize) {
    if memory == 0 {
        return;
    }
    if is_placed_shader_viewed(memory) {
        return;
    }
    let newly_added = {
        let mut guard = PLACED_SHADER_VIEWED
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.get_or_insert_with(HashSet::new).insert(memory)
    };
    if newly_added && let Some(map) = lock(&TEXTURES).as_ref() {
        for tex in map.values() {
            if tex.memory == memory {
                tex.mark_shader_viewed();
            }
        }
    }
}

pub(crate) fn of(host: &Host, resource: This) -> Option<Arc<HostTexture>> {
    if resource.is_null() {
        return None;
    }
    let viewed = crate::resource::is_shader_viewed(resource);
    let key = resource as usize;
    if let Some(found) = lock(&TEXTURES).as_ref().and_then(|t| t.get(&key))
        && !found.remake()
        && !found.is_evicted()
    {
        if viewed {
            found.mark_shader_viewed();
        }
        return Some(found.clone());
    }
    if lock(&REFUSED).as_ref().is_some_and(|r| r.contains(&key)) {
        return None;
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    match autoreleasepool(|_| HostTexture::make(host, &desc, memory as usize)) {
        Ok(texture) => {
            if viewed {
                texture.mark_shader_viewed();
            }
            let texture = Arc::new(texture);
            // Two threads may have made it: the first one in stays (one to
            // be made again gives way).
            let texture = {
                let mut textures = lock(&TEXTURES);
                let textures = textures.get_or_insert_with(HashMap::new);
                match textures.get(&key) {
                    Some(there) if !there.remake() && !there.is_evicted() => there.clone(),
                    _ => {
                        textures.insert(key, texture.clone());
                        texture
                    }
                }
            };
            let _ = texture.me.set(Arc::downgrade(&texture));
            Some(texture)
        }
        Err(why) if why == NOT_RESIDENT => {
            // (The one to be made again, if there was one, goes.)
            if let Some(textures) = lock(&TEXTURES).as_mut()
                && textures.get(&key).is_some_and(|t| t.remake())
            {
                textures.remove(&key);
            }
            NOT_RESIDENT_LOOKS.fetch_add(1, Relaxed);
            WAITS.with(|w| w.set(true));
            None
        }
        Err(why) => {
            REFUSALS.fetch_add(1, Relaxed);
            if lock(&REFUSED).get_or_insert_with(HashSet::new).insert(key) {
                tracing::warn!(
                    format = desc.format,
                    name = format::name(desc.format),
                    width = desc.width,
                    height = desc.height,
                    role = role(desc.flags),
                    why,
                    "no host texture for a title texture"
                );
            }
            None
        }
    }
}

/// Host textures of textures the title placed in memory itself and views
/// without a resource object, by address and description (the words of the
/// description but its filler, as `resource::texture_at` keys them).
static PLACED: Mutex<Option<HashMap<(u64, [u32; 14]), Option<Arc<HostTexture>>>>> =
    Mutex::new(None);

/// The host texture of a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
///
/// shortcut: nothing says when the title is done with such a texture: one
/// that nothing holds and nothing read for a while is let go
/// ([`sweep_placed`]).
pub(crate) fn placed(host: &Host, address: u64, desc: &[u32; 14]) -> Option<Arc<HostTexture>> {
    const _: () = assert!(size_of::<ResourceDesc>() == 56);
    let mut key = *desc;
    (key[1], key[13]) = (0, 0);
    if let Some(found) = lock(&PLACED).as_ref().and_then(|t| t.get(&(address, key)))
        && !found.as_ref().is_some_and(|t| t.remake() || t.is_evicted())
    {
        return found.clone();
    }
    // SAFETY: fourteen words are a resource description.
    let description = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    // (Placed at the start of a texture the host writes: a view of it.)
    let source = if aliases() {
        lock(&WRITTEN)
            .get(&(address as usize))
            .copied()
            .and_then(|resource| of(host, resource as This))
            .or_else(|| {
                lock(&WRITTEN_HOST)
                    .get(&(address as usize))
                    .and_then(|w| w.upgrade())
                    .filter(|t| !t.gone())
            })
    } else {
        None
    };
    let alias = source.and_then(|source| {
        autoreleasepool(|_| HostTexture::alias(&source, &description, address as usize))
    });
    let made = match alias.map_or_else(
        || autoreleasepool(|_| HostTexture::make(host, &description, address as usize)),
        Ok,
    ) {
        Ok(texture) => Some(Arc::new(texture)),
        Err(why) if why == NOT_RESIDENT => {
            // Not remembered: asked again when a slot that names it is next
            // looked at (and the one to be made again, if there was one, goes).
            if let Some(placed) = lock(&PLACED).as_mut() {
                placed.remove(&(address, key));
            }
            NOT_RESIDENT_LOOKS.fetch_add(1, Relaxed);
            WAITS.with(|w| w.set(true));
            return None;
        }
        Err(why) => {
            REFUSALS.fetch_add(1, Relaxed);
            tracing::warn!(
                format = description.format,
                name = format::name(description.format),
                width = description.width,
                height = description.height,
                why,
                "no host texture for a texture placed in memory"
            );
            None
        }
    };
    let made = {
        let mut placed = lock(&PLACED);
        let placed = placed.get_or_insert_with(HashMap::new);
        match placed.get(&(address, key)) {
            Some(there) if !there.as_ref().is_some_and(|t| t.remake() || t.is_evicted()) => {
                there.clone()
            }
            _ => {
                placed.insert((address, key), made.clone());
                made
            }
        }
    };
    if let Some(texture) = &made {
        let _ = texture.me.set(Arc::downgrade(texture));
    }
    made
}

/// Released textures something still held when the title released them (a
/// heap entry mostly), placed textures let go by [`sweep_placed`], and how
/// many placed ones there are now.
pub(crate) static HELD_AFTER_RELEASE: AtomicU64 = AtomicU64::new(0);
/// Textures made again because a larger level arrived that the host texture
/// had no room for, and looks that found no memory for a texture.
pub(crate) static OUTGROWN: AtomicU64 = AtomicU64::new(0);
pub(crate) static NOT_RESIDENT_LOOKS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PLACED_FREED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PLACED_LIVE: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_PLACED_IDLE=<frames>` (default 300; 0: never, as before): a
/// placed texture nothing holds but the table of them, and nothing has
/// read for this many frames, is let go (made and filled again if a record
/// names it later). Nothing says when the title is done with a texture it
/// placed in memory itself; kept for the run, those of every scene the run
/// went through stayed and used the heap pass's budget up
/// (`XH_GPU_HEAP_TEXTURE_MB`), which left the scene on screen without
/// textures.
pub(crate) fn sweep_placed(frame: u32) {
    static IDLE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let idle = *IDLE.get_or_init(|| {
        std::env::var("XH_GPU_PLACED_IDLE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(300)
    });
    // (Under pressure ([`pressure_idle`]): the idle time is short.)
    let idle = if idle != 0 && pressure_idle() != 0 && pressed() {
        idle.min(pressure_idle())
    } else {
        idle
    };
    {
        let mut placed = lock(&PLACED);
        let Some(placed) = placed.as_mut() else {
            return;
        };
        if idle != 0 {
            let before = placed.len();
            placed.retain(|_, texture| match texture {
                Some(texture) => {
                    !texture.is_evicted()
                        && !texture.remake()
                        && (Arc::strong_count(texture) > 1
                            || frame.saturating_sub(texture.last_use_frame()) < idle)
                }
                None => true,
            });
            PLACED_FREED.fetch_add((before - placed.len()) as u64, Relaxed);
        }
        PLACED_LIVE.store(placed.values().flatten().count() as u64, Relaxed);
    }
    lock(&FILLED).retain(|_, (_, _, w)| w.strong_count() > 0);
}

/// Drops references to LRU-evicted textures from `PLACED` and `TEXTURES` so
/// their `Arc<HostTexture>` drops (and reclaims VRAM + `FILLED_LIVE_BYTES`)
/// as soon as `heaps::GRAVEYARD` and `residency.leaving` drain after GPU completion.
pub(crate) fn sweep_evicted() {
    if let Some(placed) = lock(&PLACED).as_mut() {
        let before = placed.len();
        placed.retain(|_, texture| !texture.as_ref().is_some_and(|t| t.is_evicted()));
        PLACED_FREED.fetch_add((before - placed.len()) as u64, Relaxed);
        PLACED_LIVE.store(placed.values().flatten().count() as u64, Relaxed);
    }
    if let Some(textures) = lock(&TEXTURES).as_mut() {
        textures.retain(|_, texture| !texture.is_evicted());
    }
    lock(&FILLED).retain(|_, (_, _, w)| w.strong_count() > 0);
}

/// The title's buffer resources by the start of their memory (end,
/// resource): what a root view's address lies in says how far a shader may
/// read from it.
static BUFFERS: Mutex<BTreeMap<usize, (usize, usize)>> = Mutex::new(BTreeMap::new());

/// Buffer resources alive and the bytes of title memory they span (view
/// table census).
pub(crate) fn buffers_alive() -> (usize, usize) {
    let buffers = lock(&BUFFERS);
    (
        buffers.len(),
        buffers
            .iter()
            .map(|(&at, &(end, _))| end.saturating_sub(at))
            .sum(),
    )
}

/// Host textures alive by their larger side (up to 64, 256, 1024, more
/// texels), and all of them (view table census).
pub(crate) fn textures_by_size() -> [usize; 5] {
    let all = lock(&TEXTURES);
    let mut n = [0usize; 5];
    for t in all.iter().flat_map(|m| m.values()) {
        let side = t.width.max(t.height);
        n[match side {
            0..=64 => 0,
            65..=256 => 1,
            257..=1024 => 2,
            _ => 3,
        }] += 1;
        n[4] += 1;
    }
    n
}

/// Title textures the host refused to make so far (no memory there, or no
/// budget), as the census counts them.
pub(crate) fn refused() -> usize {
    lock(&REFUSED).as_ref().map_or(0, |r| r.len())
}

/// The end of the title buffer `address` lies in, if it lies in one.
pub(crate) fn buffer_end(address: usize) -> Option<usize> {
    let buffers = lock(&BUFFERS);
    let (_, &(end, _)) = buffers.range(..=address).next_back()?;
    (address < end).then_some(end)
}

/// The lowest title buffer's first byte.
pub(crate) fn lowest_buffer() -> Option<usize> {
    lock(&BUFFERS).keys().next().copied()
}

/// The title buffer `address` lies in: its start and end.
pub(crate) fn buffer_range(address: usize) -> Option<(usize, usize)> {
    let buffers = lock(&BUFFERS);
    let (&start, &(end, _)) = buffers.range(..=address).next_back()?;
    (address < end).then_some((start, end))
}

/// A buffer resource was released.
pub(crate) fn buffer_released(resource: usize, data: usize) {
    let mut buffers = lock(&BUFFERS);
    if buffers.get(&data).is_some_and(|&(_, r)| r == resource) {
        buffers.remove(&data);
    }
}

/// The host texture of `resource` if it was made.
pub(crate) fn existing(resource: This) -> Option<Arc<HostTexture>> {
    lock(&TEXTURES)
        .as_ref()
        .and_then(|t| t.get(&(resource as usize)).cloned())
}

/// The title released `resource`: lists that recorded its host texture
/// keep it until they have run.
pub(crate) fn released(resource: usize) {
    lock(&WRITTEN).retain(|_, r| *r != resource);
    let gone = lock(&TEXTURES).as_mut().and_then(|t| t.remove(&resource));
    if let Some(texture) = &gone {
        texture.gone.store(true, Relaxed);
        kept_events::named(&texture);
        if texture.host_only && texture.source.is_none() {
            // (`XH_MEM_ZERO_WATCH`: its memory is the title's to reuse from here.)
            let (s, e) = texture.memory_range();
            xenora_host::services::memory::zeros::unwatch(s, e - s);
        }
        if texture.host_only
            && let Some(placed) = lock(&PLACED).as_mut()
        {
            let before = placed.len();
            placed.retain(|_, t| {
                !t.as_ref()
                    .is_some_and(|a| a.source.as_ref().is_some_and(|s| s.gone()))
            });
            if placed.len() < before {
                PLACED_FREED.fetch_add((before - placed.len()) as u64, Relaxed);
                PLACED_LIVE.store(placed.values().flatten().count() as u64, Relaxed);
            }
        }
        if Arc::strong_count(texture) > 1 {
            HELD_AFTER_RELEASE.fetch_add(1, Relaxed);
        }
    }
    if let Some(texture) = gone
        && !texture.host_only
    {
        let mut filled = lock(&FILLED);
        if filled
            .get(&texture.memory)
            .is_some_and(|(_, _, t)| t.as_ptr() == Arc::as_ptr(&texture))
        {
            filled.remove(&texture.memory);
        }
    }
    if let Some(refused) = lock(&REFUSED).as_mut() {
        refused.remove(&resource);
    }
    lock(&UNTRIED).retain(|&r| r != resource);
}

/// `XH_GPU_PIECEWISE_STRIPES=1` (off by default; `check`: looked at both ways,
/// decided as before): a texture the title may write piece by piece
/// ([`HostTexture::written_piecewise`]) is read WHOLE through the kernel at each
/// look, and one seen to change once and drawn is looked at in every frame. In the
/// standing cell view that was some 14 MB a frame (`fingerprinted_kb` of the
/// "Metal unified" line, all of it `piecewise_whole_mb`, run `pb_i3`), on the
/// thread that replays the lists (`uploads_ms`, and `heap_kept_ms` for the kept
/// look). With this switch such a texture of more than `XH_GPU_STRIPES_MIN_KB`
/// (256) is first read in [`STRIPES`] stripes of [`STRIPE`] bytes spread over its
/// memory, a call into the kernel each; if they hold what they held at the last
/// look, and the whole memory was read within the last
/// `XH_GPU_STRIPES_WHOLE_EVERY` (8) looks, the look takes the texture as
/// unchanged. A change seen in the stripes, or a look that is due, reads it whole
/// as before (an upload follows a change and wants the whole checksum).
///
/// shortcut: a write that touches none of the stripes is seen up to
/// `XH_GPU_STRIPES_WHOLE_EVERY` looks late (a video plane is rewritten whole; a
/// glyph atlas gets a few glyphs). `check` counts each such case
/// (`stripes_missed`) and says the first 20.
pub(crate) mod stripes {
    use super::{HostTexture, Relaxed};
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicU64;

    pub(crate) const STRIPES: usize = 16;
    pub(crate) const STRIPE: usize = 1024;

    /// 0 off, 1 on, 2 check.
    pub(crate) fn mode() -> u8 {
        static MODE: OnceLock<u8> = OnceLock::new();
        *MODE.get_or_init(|| {
            if cfg!(test) {
                return 0;
            }
            let mode = match std::env::var("XH_GPU_PIECEWISE_STRIPES").as_deref().map(str::trim) {
                Ok("1") => 1,
                Ok("check") => 2,
                _ => 0,
            };
            if mode != 0 {
                eprintln!("[xhost] XH_GPU_PIECEWISE_STRIPES={}: textures read whole at each look are first looked at in {STRIPES} stripes (whole at least every {} looks, above {} KiB)", if mode == 1 { "1" } else { "check" }, whole_every(), min_bytes() >> 10);
            }
            mode
        })
    }

    fn whole_every() -> u32 {
        static N: OnceLock<u32> = OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("XH_GPU_STRIPES_WHOLE_EVERY")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(8)
        })
    }

    fn min_bytes() -> usize {
        static N: OnceLock<usize> = OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("XH_GPU_STRIPES_MIN_KB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(256)
                << 10
        })
    }

    /// Where the stripes of `size` bytes begin: spread evenly, the last ending at the end.
    pub(crate) fn offsets(size: usize) -> Vec<usize> {
        if size < STRIPES * STRIPE {
            return Vec::new();
        }
        let span = size - STRIPE;
        (0..STRIPES).map(|i| span * i / (STRIPES - 1)).collect()
    }

    /// What the look does.
    pub(crate) enum Decision {
        /// Read it whole (as before the switch).
        Whole,
        /// Unchanged by the stripes: the print it had.
        Unchanged(Option<u64>),
        /// `check`: read it whole, and the stripes said unchanged (`Some`) or not.
        Check(Option<Option<u64>>),
    }

    /// Looks, stripe looks, whole reads left out and their bytes, misses (`check`),
    /// and with the overlap counters each look's time by caller (0 a draw, 1 the kept look).
    pub(crate) static STRIPE_LOOKS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static WHOLE_SKIPPED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static WHOLE_SKIPPED_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static MISSED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LOOK_MICROS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(crate) static LOOKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    /// The pure rule: given the stripes' print at the last look and now, the
    /// looks since the last whole read, and whether a whole print is known.
    /// Returns (skip the whole read, looks since the whole read after this one).
    pub(crate) fn rule(
        before: Option<u64>,
        now: Option<u64>,
        looks: u32,
        known: bool,
        every: u32,
    ) -> (bool, u32) {
        match (before, now) {
            (Some(b), Some(n)) if b == n && known && looks + 1 < every.max(1) => (true, looks + 1),
            _ => (false, 0),
        }
    }

    pub(crate) fn decide(texture: &HostTexture, size: usize) -> Decision {
        let mode = mode();
        if mode == 0
            || !texture.written_piecewise()
            || size <= min_bytes()
            || size > super::piecewise_whole_bytes()
        {
            return Decision::Whole;
        }
        let now = print(texture);
        STRIPE_LOOKS.fetch_add(1, Relaxed);
        let mut state = texture.state();
        let (skip, looks) = rule(
            state.stripes,
            now,
            state.stripe_looks,
            state.print.is_some(),
            whole_every(),
        );
        state.stripes = now;
        state.stripe_looks = looks;
        let known = state.print;
        drop(state);
        if mode == 2 {
            return Decision::Check(skip.then_some(known));
        }
        if skip {
            WHOLE_SKIPPED.fetch_add(1, Relaxed);
            WHOLE_SKIPPED_BYTES.fetch_add(size as u64, Relaxed);
            return Decision::Unchanged(known);
        }
        Decision::Whole
    }

    /// `check`: the stripes said unchanged (`said` holds the print then known) and
    /// the whole read says otherwise.
    pub(crate) fn checked(
        texture: &HostTexture,
        said: Option<Option<u64>>,
        whole: Option<u64>,
        size: usize,
    ) {
        let Some(known) = said else { return };
        if whole.is_some() && known.is_some() && whole != known {
            let n = MISSED.fetch_add(1, Relaxed) + 1;
            if n <= 20 {
                let (start, _) = texture.memory_range();
                tracing::warn!(
                    n,
                    memory = format_args!("{start:#x}"),
                    kb = size >> 10,
                    width = texture.width,
                    height = texture.height,
                    dxgi = texture.dxgi,
                    frame = super::super::stats::C.frames.load(Relaxed),
                    "XH_GPU_PIECEWISE_STRIPES=check: the stripes said unchanged, the whole memory changed"
                );
            }
        }
    }

    /// The checksum of the stripes, read through the kernel (`None`: not readable).
    fn print(texture: &HostTexture) -> Option<u64> {
        let (start, end) = texture.memory_range();
        let mut buf = [0u8; STRIPE];
        let mut print = 0xcbf2_9ce4_8422_2325_u64;
        for at in offsets(end.saturating_sub(start)) {
            if !crate::null::read_into((start + at) as *const u8, &mut buf) {
                return None;
            }
            for word in buf.chunks_exact(8) {
                print = (print ^ u64::from_le_bytes(word.try_into().unwrap_or_default()))
                    .wrapping_mul(0x0000_0100_0000_01b3)
                    .rotate_left(23);
            }
        }
        Some(print)
    }

    #[cfg(test)]
    mod tests {
        use super::{STRIPE, STRIPES, offsets, rule};

        #[test]
        fn stripes_spread_over_the_memory_and_end_at_its_end() {
            assert!(offsets(STRIPES * STRIPE - 1).is_empty());
            let o = offsets(1 << 21);
            assert_eq!(o.len(), STRIPES);
            assert_eq!(o[0], 0);
            assert_eq!(*o.last().unwrap(), (1 << 21) - STRIPE);
            assert!(o.windows(2).all(|w| w[1] >= w[0] + STRIPE));
        }

        #[test]
        fn the_whole_read_is_left_out_only_while_the_stripes_hold_and_not_too_long() {
            // First look: no stripes known: whole.
            assert_eq!(rule(None, Some(5), 0, true, 8), (false, 0));
            // Same stripes, a whole print known: left out, counted.
            assert_eq!(rule(Some(5), Some(5), 0, true, 8), (true, 1));
            assert_eq!(rule(Some(5), Some(5), 6, true, 8), (true, 7));
            // The eighth look since the whole one is whole again.
            assert_eq!(rule(Some(5), Some(5), 7, true, 8), (false, 0));
            // Changed stripes, unreadable stripes, no whole print: whole.
            assert_eq!(rule(Some(5), Some(6), 3, true, 8), (false, 0));
            assert_eq!(rule(Some(5), None, 3, true, 8), (false, 0));
            assert_eq!(rule(Some(5), Some(5), 3, false, 8), (false, 0));
            // Every look whole when asked for every 1.
            assert_eq!(rule(Some(5), Some(5), 0, true, 1), (false, 0));
        }
    }
}

/// Bytes [`HostTexture::fingerprint`] read through the kernel (totals):
/// whole textures written piece by piece, whole small ones for a sample,
/// and samples read place by place.
static FINGERPRINT_BYTES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Now and then (every 8,192nd fingerprint): what fingerprints read.
fn fingerprint_said(size: usize) {
    static N: AtomicU64 = AtomicU64::new(0);
    static LARGEST: AtomicU64 = AtomicU64::new(0);
    LARGEST.fetch_max(size as u64, Relaxed);
    if N.fetch_add(1, Relaxed) % 8192 == 8191 {
        let mb = |i: usize| FINGERPRINT_BYTES[i].load(Relaxed) >> 20;
        tracing::info!(
            fingerprints = N.load(Relaxed),
            piecewise_whole_mb = mb(0),
            small_whole_mb = mb(1),
            sampled_mb = mb(2),
            largest_kb = LARGEST.load(Relaxed) >> 10,
            frame = super::stats::C.frames.load(Relaxed),
            "texture fingerprints: what they read of title memory (totals)"
        );
    }
}

/// `XH_GPU_PIECEWISE_WHOLE_KB=<n>` (default 65536: all of them, as before):
/// a texture written piece by piece of more than this is fingerprinted by
/// samples, as other textures are, not read whole at every look.
/// Decided by its size alone, so a texture's prints stay of one kind.
/// `XH_GPU_FINGERPRINT_IN_PLACE=1` (off by default): see [`HostTexture::fingerprint`].
fn fingerprint_in_place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (Off by default: run tk2 ended on a bus error in this read, the
    // title's pages gone between the region query and the read. `1`: on.)
    *ON.get_or_init(|| std::env::var("XH_GPU_FINGERPRINT_IN_PLACE").is_ok_and(|v| v.trim() == "1"))
}

fn piecewise_whole_bytes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_PIECEWISE_WHOLE_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(65536)
            << 10
    })
}

/// Title memory `[at, at + len)` was written behind the title's back (the
/// runtime's file reads and copies): uploaded textures over it are stale,
/// and cramped textures (`skip > cap_skip`) whose `[used_end, cap_end)`
/// range receives newly mapped/filled higher mips are woken up for remake.
pub(crate) fn memory_written(at: usize, len: usize) {
    let longest = LONGEST.load(Relaxed) as usize;
    if longest == 0 || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let filled = lock(&FILLED);
    for (&start, (stop, cap_stop, texture)) in filled.range(at.saturating_sub(longest)..end) {
        if start >= end || *cap_stop <= at {
            continue;
        }
        let Some(texture) = texture.upgrade() else {
            continue;
        };
        let hits_used = *stop > at;
        let hits_cap = *cap_stop > *stop && end > *stop;
        let mut state = texture.state();
        if hits_used {
            // (Counted apart: marks of a texture that was current, which the next
            // look uploads again, and the rest: already stale, or written by
            // the host. Run ra1 had 378 marks a frame in a still shot and no
            // upload at all.)
            STALED_CURRENT.fetch_add(u64::from(state.current), Relaxed);
            state.current = false;
            if !state.host_wrote {
                texture.stale_flag.store(true, Relaxed);
                kept_events::named(&texture);
            }
            // (And its next level is looked for at the next look, not when
            // the probing next comes round: up to 256 frames on.)
            state.probed = 0;
            state.probe_every = 0;
            STALED.fetch_add(1, Relaxed);
        }
        if hits_cap && !state.host_wrote {
            state.probed = 0;
            state.probe_every = 0;
            texture.mip_arrived.store(true, Relaxed);
            kept_events::named(&texture);
            MIP_WAKEUPS.fetch_add(1, Relaxed);
        }
    }
}
pub(crate) static STALED: AtomicU64 = AtomicU64::new(0);
/// Of [`STALED`], the marks that took a current texture's upload away.
pub(crate) static STALED_CURRENT: AtomicU64 = AtomicU64::new(0);
/// Wake-ups of cramped textures (`skip > cap_skip`) when higher mips land in `[used_end, cap_end)`.
pub(crate) static MIP_WAKEUPS: AtomicU64 = AtomicU64::new(0);

/// How many host textures exist now.
pub(crate) fn live() -> usize {
    lock(&TEXTURES).as_ref().map_or(0, HashMap::len)
}

/// For the memory census: the title memory under each live host texture
/// (start, end) with its role (see [`role_of`]); views of other textures
/// left out.
/// For the memory census: the host-only textures (targets, depth, unordered)
/// by how they were used: never; only as attachments (written, never read
/// through a view of their own); not in the last 600 frames; and the largest
/// sixteen with their uses.
pub(crate) fn census_uses() -> String {
    use std::fmt::Write as _;
    let frame = super::stats::C.frames.load(Relaxed) as u32;
    let g = lock(&TEXTURES);
    let Some(m) = g.as_ref() else {
        return String::new();
    };
    let mut list: Vec<&Arc<HostTexture>> = m
        .values()
        .filter(|t| t.host_only && t.source.is_none())
        .collect();
    list.sort_by_key(|t| std::cmp::Reverse(t.made().map_or(0, |m| m.0.allocatedSize())));
    let (mut never, mut only_attached, mut idle, mut all) =
        ((0u64, 0u32), (0u64, 0u32), (0u64, 0u32), 0u64);
    for t in &list {
        let bytes = t.made().map_or(0, |m| m.0.allocatedSize()) as u64;
        all += bytes;
        let [attached, viewed, last] = [0, 1, 2].map(|i| t.uses[i].load(Relaxed));
        if viewed == 0 {
            never = (never.0 + bytes, never.1 + 1);
        } else if viewed <= attached {
            only_attached = (only_attached.0 + bytes, only_attached.1 + 1);
        }
        if viewed != 0 && frame.wrapping_sub(last) > 600 {
            idle = (idle.0 + bytes, idle.1 + 1);
        }
    }
    let mut out = format!(
        "host-only textures {} MB made ({} described, {} of them made at first use, {} never made; made at: {}); never used {} MB ({}), only attached {} MB ({}), idle 600+ frames {} MB ({}); largest:",
        all >> 20,
        LAZY_DESCRIBED.load(Relaxed),
        LAZY_MADE.load(Relaxed),
        list.iter().filter(|t| t.made().is_none()).count(),
        made_at(),
        never.0 >> 20,
        never.1,
        only_attached.0 >> 20,
        only_attached.1,
        idle.0 >> 20,
        idle.1
    );
    for t in list.iter().take(16) {
        let [attached, viewed, last] = [0, 1, 2].map(|i| t.uses[i].load(Relaxed));
        let _ = write!(
            out,
            " [{} {}x{}x{} fmt{} {} MB att {attached} views {viewed} idle {}]",
            ["filled", "target", "depth", "unordered"][role_of(t.desc.flags) as usize],
            t.width,
            t.height,
            t.slices.max(t.depth),
            t.format.metal.0,
            t.made().map_or(0, |m| m.0.allocatedSize()) >> 20,
            if last == 0 {
                "never".to_string()
            } else {
                frame.wrapping_sub(last).to_string()
            }
        );
    }
    out
}

pub(crate) fn census_ranges() -> Vec<(u8, usize, usize)> {
    lock(&TEXTURES).as_ref().map_or(Vec::new(), |m| {
        m.values()
            .filter(|t| t.source.is_none() && t.memory != 0)
            .map(|t| {
                let (s, e) = t.memory_range();
                (role_of(t.desc.flags), s, e)
            })
            .collect()
    })
}

/// For the owner census (`XH_MEM_OWNERS=1`; codes of the host's
/// `services/memory/owners.rs`): the title memory of every live host texture,
/// those with a resource object ([`TEXTURES`]) and those the title placed in
/// memory itself ([`PLACED`], which [`census_ranges`] does not look at), each
/// texture once, views of other textures left out. A title-filled texture gives
/// the memory of the levels the host has (0 placed, 1 with an object) and, as 2,
/// what follows it up to the end of its layout as far as the title's memory can
/// be read: the levels the cap or the budget left out, or whatever the title put
/// where they would be. Host-only textures: 3 target, 4 depth, 5 unordered. The
/// title's buffer resources: 6.
pub(crate) fn owner_ranges() -> Vec<(u8, usize, usize)> {
    let mut list: Vec<(bool, Arc<HostTexture>)> = Vec::new();
    if let Some(m) = lock(&TEXTURES).as_ref() {
        list.extend(m.values().map(|t| (false, t.clone())));
    }
    if let Some(m) = lock(&PLACED).as_ref() {
        list.extend(m.values().flatten().map(|t| (true, t.clone())));
    }
    // (The tables' locks are not held while layouts are worked out and the
    // memory manager is asked.)
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(list.len() * 2);
    let frame = super::stats::C.frames.load(Relaxed) as u32;
    for (placed, t) in &list {
        if t.source.is_some() || t.memory == 0 || !seen.insert(Arc::as_ptr(t) as usize) {
            continue;
        }
        let (s, e) = t.memory_range();
        if t.host_only {
            out.push((2 + role_of(t.desc.flags).max(1), s, e));
            continue;
        }
        out.push((u8::from(!placed), s, e));
        let layout = crate::resource::texture_layout(&t.desc);
        let size = layout.as_ref().map_or(0, |l| l.size as usize);
        if size > e - s {
            // (64 KiB more than the layout: whether readable memory ends with it.)
            let run = vm_readable_bytes(t.memory, size + 0x1_0000).unwrap_or(size);
            let readable = run.min(size);
            if readable > e - s {
                out.push((2, e, t.memory + readable));
            }
            // Markers for the dry run of "the levels above the cap are given back"
            // (8: what no policy of the host's reads, the levels the cap alone
            // leaves out; 9: of a texture a draw read in the last two frames;
            // 10: of a texture whose readable memory ends where its layout ends).
            let cappable =
                t.samples == 1 && t.desc.dimension != TEXTURE_3D && t.desc.dimension != TEXTURE_1D;
            let title_shape = (
                t.width << t.skip,
                t.height << t.skip,
                t.depth,
                t.slices,
                t.mips + t.skip,
            );
            let cap_skip = if cappable {
                skip_for(
                    &t.format,
                    title_shape,
                    texture_max().unwrap_or(0),
                    texture_max_kib().unwrap_or(0),
                )
            } else {
                0
            };
            let kept = layout
                .as_ref()
                .and_then(|l| usize::try_from(l.planes[0].layout.bytes_from(cap_skip)).ok())
                .filter(|&b| b != 0)
                .unwrap_or(size);
            if cap_skip > 0 && readable > kept {
                let (from, to) = (t.memory + kept, t.memory + readable);
                out.push((8, from, to));
                let drawn = t.drawn.load(Relaxed);
                if drawn != 0 && frame.wrapping_sub(drawn) <= 2 {
                    out.push((9, from, to));
                }
                if run >= size && t.memory + run <= (t.memory + size).next_multiple_of(0x1_0000) {
                    out.push((10, from, to));
                }
            }
        }
    }
    drop(list);
    out.extend(lock(&BUFFERS).iter().map(|(&at, &(end, _))| (6, at, end)));
    out
}

/// One attachment of a render pass: a mip level and slice of a host
/// texture, seen in the view's format.
#[derive(Clone)]
pub(crate) struct Target {
    pub(crate) texture: Arc<HostTexture>,
    pub(crate) view: Texture,
    pub(crate) format: MTLPixelFormat,
    pub(crate) level: u32,
    pub(crate) slice: u32,
    /// The depth slice of a 3D texture.
    pub(crate) plane: u32,
}

impl Target {
    /// Width and height of what a pass renders to.
    pub(crate) fn size(&self) -> (u32, u32) {
        let (w, h, _) = self.texture.level_size(self.level);
        (w, h)
    }
}

/// Mip level, array slice and depth plane a render target view names
/// (`dimension` and the words after it, as `D3D12_RENDER_TARGET_VIEW_DESC`).
pub(crate) fn target_subresource(desc: &[u32; 6]) -> (u32, u32, u32) {
    let [_, dimension, a, b, _, _] = *desc;
    match dimension {
        // 1D and 2D: mip.
        2 | 4 => (a, 0, 0),
        // Arrays: mip, first slice.
        3 | 5 => (a, b, 0),
        // Multisampled array: first slice.
        7 => (0, a, 0),
        // 3D: mip, first depth slice.
        8 => (a, 0, b),
        _ => (0, 0, 0),
    }
}

/// As [`target_subresource`] for a depth view
/// (`D3D12_DEPTH_STENCIL_VIEW_DESC`: format, dimension, flags, then the
/// view's words).
pub(crate) fn depth_subresource(desc: &[u32; 6]) -> (u32, u32) {
    let [_, dimension, _, a, b, _] = *desc;
    match dimension {
        1 | 3 => (a, 0),
        2 | 4 => (a, b),
        6 => (0, a),
        _ => (0, 0),
    }
}

/// The attachment a render target or depth view names.
pub(crate) fn target(host: &Host, record: &RtvRecord, depth: bool) -> Option<Target> {
    let texture = of(host, record.resource)?;
    let desc = record.view_desc();
    let (level, slice, plane) = match (&desc, depth) {
        (Some(d), false) => target_subresource(d),
        (Some(d), true) => {
            let (level, slice) = depth_subresource(d);
            (level, slice, 0)
        }
        (None, _) => (0, 0, 0),
    };
    if level >= texture.mips || slice >= texture.slices || plane >= texture.level_size(level).2 {
        return None;
    }
    let format = format::of_view(desc.map_or(0, |d| d[0]), texture.format, depth);
    note_view_format(desc.map_or(0, |d| d[0]), texture.dxgi, format, depth);
    texture.used(0);
    let view = texture.view(format);
    Some(Target {
        texture,
        view,
        format,
        level,
        slice,
        plane,
    })
}

/// Whether Metal can attach the target to a render pass (a texture made for
/// compute programs alone was made without that use).
pub(crate) fn attachable(target: &Target) -> bool {
    use objc2_metal::MTLTexture;
    target.view.usage().contains(MTLTextureUsage::RenderTarget)
}

/// One subresource of a title texture as an attachment, seen in DXGI
/// format `view` (0: the texture's own): for resolves.
pub(crate) fn subresource_target(
    host: &Host,
    resource: This,
    subresource: u32,
    view: u32,
) -> Option<Target> {
    let texture = of(host, resource)?;
    let (level, slice) = (subresource % texture.mips, subresource / texture.mips);
    if slice >= texture.slices {
        return None;
    }
    let depth = matches!(texture.format.class, Class::Depth | Class::DepthStencil);
    let format = format::of_view(view, texture.format, depth);
    texture.used(0);
    let view = texture.view(format);
    Some(Target {
        texture,
        view,
        format,
        level,
        slice,
        plane: 0,
    })
}

/// Every distinct format a title texture was described in, by role, with
/// how many: logged the first time each is seen ([`note_resource`]).
static FORMATS: Mutex<BTreeMap<(u32, &'static str), u64>> = Mutex::new(BTreeMap::new());
static VIEW_FORMATS: Mutex<BTreeMap<(u32, u32, bool), u64>> = Mutex::new(BTreeMap::new());
/// Title resources created, by kind: buffers, title-filled textures,
/// render targets, depth buffers, unordered-access textures.
pub(crate) static CREATED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(crate) static RELEASED: AtomicU64 = AtomicU64::new(0);
/// Title-filled textures nothing has uploaded yet, for `XH_GPU_UPLOAD_TEST`.
static UNTRIED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn upload_test() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("XH_GPU_UPLOAD_TEST")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// The title created a resource: counted, and a texture's format logged the
/// first time it is seen in its role.
pub(crate) fn note_resource(resource: This, desc: &ResourceDesc) {
    const BUFFER: u32 = 1;
    if desc.dimension == BUFFER {
        CREATED[0].fetch_add(1, Relaxed);
        if let Some((data, len)) = crate::resource::buffer_bytes(resource) {
            lock(&BUFFERS).insert(
                data as usize,
                (data as usize + len as usize, resource as usize),
            );
        }
        return;
    }
    let kind = match desc.flags & 7 {
        0 => 1,
        f if f & DEPTH != 0 => 3,
        f if f & RENDER_TARGET != 0 => 2,
        _ => 4,
    };
    CREATED[kind].fetch_add(1, Relaxed);
    if kind != 1
        && let Some((memory, _)) = crate::resource::texture_memory(resource)
        && !memory.is_null()
    {
        lock(&WRITTEN).insert(memory as usize, resource as usize);
    }
    if kind == 1 && upload_test() > 0 {
        lock(&UNTRIED).push(resource as usize);
    }
    let role = role(desc.flags);
    let mut formats = lock(&FORMATS);
    let seen = formats.entry((desc.format, role)).or_insert(0);
    *seen += 1;
    if *seen == 1 {
        let depth = desc.flags & DEPTH != 0;
        let unordered = desc.flags & UNORDERED != 0;
        let metal = format::of(desc.format, depth)
            .map(|f| format::backing(desc.format, f, unordered, depth, desc.sample_count.max(1)));
        tracing::info!(
            dxgi = desc.format,
            name = format::name(desc.format),
            role,
            metal = ?metal.map(|f| f.metal),
            exact = metal.is_some_and(|f| f.exact),
            first = format_args!("{}x{}x{} mips {} samples {}", desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels, desc.sample_count),
            "texture format in use (first texture of this format and role)"
        );
    }
}

fn note_view_format(view: u32, texture: u32, metal: MTLPixelFormat, depth: bool) {
    let mut formats = lock(&VIEW_FORMATS);
    let seen = formats.entry((view, texture, depth)).or_insert(0);
    *seen += 1;
    if *seen == 1 {
        tracing::info!(
            view,
            view_name = format::name(view),
            texture,
            texture_name = format::name(texture),
            depth,
            ?metal,
            "target view format in use (first view of this texture format in this view format; 0: the texture's own)"
        );
    }
}

/// The formats seen so far, for the log's summary: `(number, role, count)`.
pub(crate) fn formats_seen() -> Vec<(u32, &'static str, u64)> {
    lock(&FORMATS)
        .iter()
        .map(|(&(f, role), &n)| (f, role, n))
        .collect()
}

/// `XH_GPU_UPLOAD_TEST`: uploads up to the asked number of title-filled
/// textures nothing used yet, and logs what came of it. A test of the
/// detiling and upload path on the title's real textures while no draw
/// samples them; it shows nothing on screen.
pub(crate) fn upload_some(host: &Host) {
    let n = upload_test();
    if n == 0 {
        return;
    }
    let batch: Vec<usize> = {
        let mut untried = lock(&UNTRIED);
        let take = untried.len().min(n);
        untried.drain(..take).collect()
    };
    if batch.is_empty() {
        return;
    }
    let (mut ok, mut with_data, mut bytes) = (0u32, 0u32, 0u64);
    let mut failed: BTreeMap<(&'static str, u32), u32> = BTreeMap::new();
    let mut done: BTreeMap<u32, u32> = BTreeMap::new();
    for resource in batch {
        let Some(texture) = of(host, resource as This) else {
            *failed.entry(("no host texture", 0)).or_insert(0) += 1;
            continue;
        };
        match autoreleasepool(|_| texture.upload()) {
            Ok(u) => {
                ok += 1;
                with_data += u32::from(u.nonzero);
                bytes += u.bytes;
                *done.entry(texture.dxgi).or_insert(0) += 1;
            }
            Err(why) => *failed.entry((why, texture.dxgi)).or_insert(0) += 1,
        }
    }
    tracing::info!(
        uploaded = ok,
        with_data,
        kib = bytes >> 10,
        by_format = ?done.iter().map(|(&f, &n)| (format::name(f), n)).collect::<Vec<_>>(),
        failed = ?failed.iter().map(|(&(why, f), &n)| (why, format::name(f), n)).collect::<Vec<_>>(),
        "XH_GPU_UPLOAD_TEST: title-filled textures detiled and uploaded (a test of the path; nothing samples them yet)"
    );
}

/// Reads `w` x `h` texels at `(x, y)` of one level and slice of a texture
/// back through a blit, waiting for it: rows of `bytes` per texel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_texels(
    host: &Host,
    texture: &ProtocolObject<dyn MTLTexture>,
    level: u32,
    slice: u32,
    (x, y): (u32, u32),
    (w, h): (u32, u32),
    bytes: usize,
) -> Option<Vec<u8>> {
    autoreleasepool(|_| {
        super::detile::flush();
        let row = w as usize * bytes;
        let len = row * h as usize;
        let buffer = host
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)?;
        let commands = host.queue.commandBuffer()?;
        let blit = commands.blitCommandEncoder()?;
        // SAFETY: the region lies inside the level (the callers clamp it)
        // and the buffer holds `h` rows of `row` bytes.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                texture,
                slice as usize,
                level as usize,
                MTLOrigin { x: x as usize, y: y as usize, z: 0 },
                MTLSize { width: w as usize, height: h as usize, depth: 1 },
                &buffer,
                0,
                row,
                len,
            );
        }
        blit.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        if commands.status() != MTLCommandBufferStatus::Completed {
            return None;
        }
        // SAFETY: a shared buffer of `len` bytes the GPU has finished with.
        Some(
            unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u8>(), len) }
                .to_vec(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::test_host;

    #[test]
    fn host_only_textures_are_described_until_first_use_and_made_once() {
        let Some(host) = test_host() else { return };
        // A render target: a description only, no Metal allocation.
        let target =
            HostTexture::make(host, &desc(28, 512, 256, 1, RENDER_TARGET), 0x2000).unwrap();
        assert!(target.made().is_none());
        assert_eq!((target.width, target.height), (512, 256));
        // Its first use makes it, once; later uses get the same texture.
        let first = Retained::as_ptr(&target.texture().0) as usize;
        assert_eq!(Retained::as_ptr(&target.texture().0) as usize, first);
        assert_eq!(Retained::as_ptr(&target.made().unwrap().0) as usize, first);
        assert_eq!(target.texture().width(), 512);
        // A view is a first use too.
        let depth = HostTexture::make(host, &desc(40, 64, 64, 1, DEPTH), 0x3000).unwrap();
        assert!(depth.made().is_none());
        let _ = depth.view(depth.format.metal);
        assert!(depth.made().is_some());
        // Released while never made: nothing to free, nothing counted back.
        let never =
            HostTexture::make(host, &desc(28, 4096, 4096, 1, RENDER_TARGET), 0x4000).unwrap();
        assert!(never.made().is_none());
        drop(never);
        // A texture the title fills is made at once.
        let filled = HostTexture::make(host, &desc(28, 64, 64, 1, 0), 0x5000).unwrap();
        assert!(filled.made().is_some());
    }

    #[test]
    fn a_target_made_at_first_use_reads_zero() {
        let Some(host) = test_host() else { return };
        let target = HostTexture::make(host, &desc(28, 16, 16, 1, RENDER_TARGET), 0x6000).unwrap();
        // (Read back after the zeroing: same queue, committed before.)
        let texels =
            read_texels(host, &target.texture().0, 0, 0, (0, 0), (16, 16), 4).expect("read back");
        assert!(texels.iter().all(|&b| b == 0));
    }

    fn desc(format: u32, width: u64, height: u32, mips: u16, flags: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: mips,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        }
    }

    #[test]
    fn view_descriptions_name_their_subresource() {
        // Texture2D mip 3; array mip 1 slice 4; 3D mip 2 depth 5.
        assert_eq!(target_subresource(&[28, 4, 3, 0, 0, 0]), (3, 0, 0));
        assert_eq!(target_subresource(&[28, 5, 1, 4, 1, 0]), (1, 4, 0));
        assert_eq!(target_subresource(&[28, 8, 2, 5, 1, 0]), (2, 0, 5));
        assert_eq!(depth_subresource(&[40, 3, 0, 2, 0, 0]), (2, 0));
        assert_eq!(depth_subresource(&[40, 4, 0, 1, 6, 1]), (1, 6));
        assert_eq!(role(1), "render target");
        assert_eq!(role(0), "title-filled");
        assert_eq!(role(6), "depth + unordered access");
    }

    /// A console-tiled texture in title memory comes out of the host
    /// texture as the texels that were tiled into it: RGBA8 (4 KiB S mode,
    /// the default for textures the title fills) with a mip chain, and a
    /// block-compressed one.
    #[test]
    fn tiled_title_memory_uploads_detiled() {
        let Some(host) = test_host() else { return };
        for (format, bytes, block) in [(28u32, 4usize, 1u32), (71, 8, 4), (98, 16, 4)] {
            let d = desc(format, 256, 128, 0, 0);
            let layout = crate::resource::texture_layout(&d).unwrap();
            let layout = &layout.planes[0].layout;
            let mut tiled = vec![0u8; layout.size as usize];
            // Every element of every level gets bytes that say where it is.
            let mut levels = Vec::new();
            for (level, mip) in layout.mips.iter().enumerate() {
                let row = mip.width as usize * bytes;
                let mut linear = vec![0u8; row * mip.height as usize];
                for (i, b) in linear.iter_mut().enumerate() {
                    *b = (i as u8)
                        .wrapping_mul(13)
                        .wrapping_add(level as u8 * 31 + 7);
                }
                layout
                    .tile(&mut tiled, level as u32, 0, &linear, row, linear.len())
                    .unwrap();
                levels.push(linear);
            }
            let texture = HostTexture::make(host, &d, tiled.as_ptr() as usize).unwrap();
            assert_eq!(texture.mips, 9);
            let uploaded = texture.upload().unwrap();
            assert_eq!(
                (
                    uploaded.first_level,
                    uploaded.subresources,
                    uploaded.nonzero
                ),
                (0, 9, true)
            );
            assert!(!texture.stale());
            for (level, linear) in levels.iter().enumerate() {
                let (w, h, _) = texture.level_size(level as u32);
                // Blocks cover whole texels of four: read back the level's
                // elements (Metal copies compressed data by block).
                let (ew, eh) = (w.div_ceil(block), h.div_ceil(block));
                let mut back = vec![0u8; ew as usize * eh as usize * bytes];
                // SAFETY: `back` holds the level in rows of its elements.
                unsafe {
                    texture
                        .texture()
                        .getBytes_bytesPerRow_fromRegion_mipmapLevel(
                            NonNull::new(back.as_mut_ptr().cast()).unwrap(),
                            ew as usize * bytes,
                            MTLRegion {
                                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                                size: MTLSize {
                                    width: w as usize,
                                    height: h as usize,
                                    depth: 1,
                                },
                            },
                            level,
                        );
                }
                assert_eq!(&back, linear, "format {format} level {level}");
            }
        }
    }

    /// Memory that is not there is an error, and a texture whose large
    /// levels have no memory uploads its small ones.
    #[test]
    fn missing_memory_is_an_error_not_a_fault() {
        let Some(host) = test_host() else { return };
        let d = desc(28, 64, 64, 1, 0);
        let texture = HostTexture::make(host, &d, 0x1000).unwrap();
        assert_eq!(texture.upload(), Err("its memory is not readable"));
        assert!(texture.stale());
        // A render target is not uploaded at all.
        let target = HostTexture::make(host, &desc(28, 64, 64, 1, 1), 0x1000).unwrap();
        assert!(target.host_only && !target.stale());
        assert_eq!(target.upload(), Err("its contents are the host's"));
    }

    /// Targets in the title's formats: colour, typeless with an sRGB view,
    /// the depth formats and their stand-in; cleared through a render pass
    /// and read back.
    #[test]
    fn targets_are_made_viewed_and_read_back() {
        use objc2_metal::{MTLClearColor, MTLLoadAction, MTLRenderPassDescriptor, MTLStoreAction};
        let Some(host) = test_host() else { return };
        for (format, flags) in [
            (28, 1),
            (27, 1),
            (10, 1),
            (24, 1),
            (26, 5),
            (39, 2),
            (44, 2),
            (19, 2),
            (53, 2),
            (118, 2),
        ] {
            let texture = HostTexture::make(host, &desc(format, 96, 64, 1, flags), 0).unwrap();
            assert!(texture.host_only, "format {format}");
        }
        let texture = HostTexture::make(host, &desc(27, 96, 64, 1, 1), 0).unwrap();
        // A new target is zeros, as the memory the title allocated it in.
        assert_eq!(
            read_texels(host, &texture.texture(), 0, 0, (95, 63), (1, 1), 4).unwrap(),
            [0; 4]
        );
        let mipped = HostTexture::make(host, &desc(28, 64, 64, 0, 1), 0).unwrap();
        assert_eq!(mipped.mips, 7);
        assert_eq!(
            read_texels(host, &mipped.texture(), 3, 0, (7, 7), (1, 1), 4).unwrap(),
            [0; 4]
        );
        let srgb = texture.view(MTLPixelFormat::RGBA8Unorm_sRGB);
        assert_eq!(srgb.pixelFormat(), MTLPixelFormat::RGBA8Unorm_sRGB);
        // The view is kept.
        assert!(std::ptr::eq(
            &*texture.view(MTLPixelFormat::RGBA8Unorm_sRGB).0,
            &*srgb.0
        ));
        autoreleasepool(|_| {
            let pass = MTLRenderPassDescriptor::new();
            // SAFETY: attachment 0 exists.
            let color = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            color.setTexture(Some(&texture.texture()));
            color.setLoadAction(MTLLoadAction::Clear);
            color.setStoreAction(MTLStoreAction::Store);
            color.setClearColor(MTLClearColor {
                red: 1.0,
                green: 0.5,
                blue: 0.25,
                alpha: 1.0,
            });
            let commands = host.queue.commandBuffer().unwrap();
            commands
                .renderCommandEncoderWithDescriptor(&pass)
                .unwrap()
                .endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
        });
        let texels = read_texels(host, &texture.texture(), 0, 0, (10, 10), (2, 1), 4).unwrap();
        assert_eq!(texels, [255, 128, 64, 255, 255, 128, 64, 255]);
    }

    #[test]
    fn runtime_writes_make_uploaded_textures_stale() {
        let Some(host) = test_host() else { return };
        let d = desc(61, 64, 64, 1, 0);
        let size = crate::resource::texture_layout(&d).unwrap().size as usize;
        let memory = vec![5u8; size];
        let resource = crate::resource::test_texture_at(d, memory.as_ptr() as usize);
        let texture = of(host, resource).unwrap();
        assert!(texture.stale());
        texture.upload().unwrap();
        assert!(!texture.stale());
        // A write elsewhere leaves it; one inside makes it stale.
        memory_written(memory.as_ptr() as usize + size, 64);
        assert!(!texture.stale());
        memory_written(memory.as_ptr() as usize + size - 1, 64);
        assert!(texture.stale());
        texture.upload().unwrap();
        texture.host_wrote();
        memory_written(memory.as_ptr() as usize, 1);
        assert!(
            !texture.stale(),
            "a texture the host wrote is not uploaded over"
        );
        assert!(existing(resource).is_some());
        released(resource as usize);
        assert!(existing(resource).is_none());
    }

    #[test]
    fn memory_range_nonzero_detects_sparse_and_zero_ranges() {
        let mut buf = vec![0u8; 16384];
        let base = buf.as_ptr() as usize;
        assert!(!memory_range_nonzero(base, 0));
        assert!(!memory_range_nonzero(base, 32));
        assert!(!memory_range_nonzero(base, buf.len()));
        // Non-zero byte in the middle (missed by start/end/mid 64B probes).
        buf[5000] = 1;
        assert!(memory_range_nonzero(base, buf.len()));
        let last = buf.len() - 1;
        buf[5000] = 0;
        buf[last] = 0x80;
        assert!(memory_range_nonzero(base, buf.len()));
        buf[last] = 0;
        buf[0] = 0x01;
        assert!(memory_range_nonzero(base, buf.len()));
        // Unreadable address conservatively reports true.
        assert!(memory_range_nonzero(0x1000, 128));
    }

    /// Large (`> 128 KiB`) `written_piecewise()` textures (e.g. Bink2 video
    /// planes) must be checked and re-uploaded synchronously by `for_draw()`
    /// even when `XH_GPU_FINGERPRINT_GPU=1` and `look_at_held()` never runs
    /// (front-end / intro video where `heap_syncs == 0`).
    #[test]
    fn large_piecewise_video_plane_reuploads_via_for_draw_under_gpu_fingerprint() {
        struct ResetTestEnabled(Option<bool>);
        impl Drop for ResetTestEnabled {
            fn drop(&mut self) {
                super::super::detile::TEST_ENABLED.with(|c| c.set(self.0));
            }
        }
        let Some(host) = test_host() else { return };
        let _guard =
            ResetTestEnabled(super::super::detile::TEST_ENABLED.with(|c| c.replace(Some(true))));
        // 512x512 R8_UNORM (256 KiB > 128 KiB): single-level uncompressed video plane.
        let d = desc(61, 512, 512, 1, 0);
        let size = crate::resource::texture_layout(&d).unwrap().size as usize;
        assert!(size >= (256 << 10));
        let mut memory = vec![0x11u8; size];
        let resource = crate::resource::test_texture_at(d, memory.as_ptr() as usize);
        let texture = of(host, resource).unwrap();
        assert!(texture.written_piecewise());

        let base_frame = super::super::stats::C.frames.fetch_add(10, Relaxed) + 10;
        super::super::stats::C.frames.store(base_frame, Relaxed);
        texture.for_draw();
        assert_eq!(
            read_texels(host, texture.texture(), 0, 0, (100, 100), (1, 1), 1).unwrap(),
            [0x11]
        );

        // CPU writes next video frame; `for_draw()` on the next frame must upload it immediately.
        memory.fill(0x42);
        super::super::stats::C.frames.store(base_frame + 1, Relaxed);
        texture.for_draw();
        assert_eq!(
            read_texels(host, texture.texture(), 0, 0, (100, 100), (1, 1), 1).unwrap(),
            [0x42]
        );

        // Unchanged memory on the following frame must not re-upload.
        let uploads_before = UPLOADS.load(Relaxed);
        super::super::stats::C.frames.store(base_frame + 2, Relaxed);
        texture.for_draw();
        assert_eq!(
            UPLOADS.load(Relaxed),
            uploads_before,
            "unchanged video plane must not re-upload"
        );

        // Another video frame write must be detected and uploaded immediately.
        memory.fill(0x99);
        super::super::stats::C.frames.store(base_frame + 3, Relaxed);
        texture.for_draw();
        assert_eq!(
            read_texels(host, texture.texture(), 0, 0, (100, 100), (1, 1), 1).unwrap(),
            [0x99]
        );

        released(resource as usize);
    }

    /// Placed `R9G9B9E5_SHAREDEXP` (67) views over GPU-written `R32_UINT` (42)
    /// `Type2DArray` (e.g. `SkyRadianceCache_Camera` 128x128x6 cubemap) and
    /// `Type3D` (e.g. `AerialPerspectiveVolumes`, `CloudMultiScatteringCache`)
    /// textures must alias the underlying Metal texture instead of falling
    /// through to an independent zeroed CPU-backed texture.
    #[test]
    fn host_texture_alias_supports_2d_array_and_3d_rgb9e5_over_r32uint() {
        struct ResetAliases(Option<bool>);
        impl Drop for ResetAliases {
            fn drop(&mut self) {
                super::TEST_ALIASES.with(|c| c.set(self.0));
            }
        }
        let Some(host) = test_host() else { return };
        let _guard = ResetAliases(super::TEST_ALIASES.with(|c| c.replace(Some(true))));
        // 1. Type2DArray (6 slices, cubemap-compatible): R32_UINT UAV -> R9G9B9E5_SHAREDEXP alias
        let uav_cube_desc = ResourceDesc {
            dimension: TEXTURE_2D,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 6,
            mip_levels: 1,
            format: 42, // R32_UINT
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: UNORDERED,
        };
        let src_cube = Arc::new(HostTexture::make(host, &uav_cube_desc, 0x1_0000_0000).unwrap());
        assert_eq!(
            src_cube.texture().textureType(),
            MTLTextureType::Type2DArray
        );
        assert_eq!(src_cube.slices, 6);
        assert_eq!(src_cube.depth, 1);

        let alias_cube_desc = ResourceDesc {
            format: 67,
            flags: 0,
            ..uav_cube_desc
        };
        let aliased_cube = HostTexture::alias(&src_cube, &alias_cube_desc, 0x1_0000_0000)
            .expect("Type2DArray R9G9B9E5 alias over R32_UINT UAV must succeed");
        assert!(aliased_cube.is_alias());
        assert_eq!(aliased_cube.format.metal, MTLPixelFormat::RGB9E5Float);
        assert_eq!(
            aliased_cube.texture().textureType(),
            MTLTextureType::Type2DArray
        );
        assert_eq!(aliased_cube.slices, 6);
        assert_eq!(aliased_cube.depth, 1);
        // Must support TypeCube view creation for cubemap sky sampling.
        let cube_view = unsafe {
            aliased_cube
                .texture()
                .newTextureViewWithPixelFormat_textureType_levels_slices(
                    MTLPixelFormat::RGB9E5Float,
                    MTLTextureType::TypeCube,
                    objc2_foundation::NSRange {
                        location: 0,
                        length: 1,
                    },
                    objc2_foundation::NSRange {
                        location: 0,
                        length: 6,
                    },
                )
        };
        assert!(
            cube_view.is_some(),
            "6-slice RGB9E5Float alias must support TypeCube view"
        );

        // 2. Type3D (depth 8): R32_UINT UAV -> R9G9B9E5_SHAREDEXP alias
        let uav_3d_desc = ResourceDesc {
            dimension: TEXTURE_3D,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 8,
            mip_levels: 1,
            format: 42, // R32_UINT
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: UNORDERED,
        };
        let src_3d = Arc::new(HostTexture::make(host, &uav_3d_desc, 0x1_0001_0000).unwrap());
        assert_eq!(src_3d.texture().textureType(), MTLTextureType::Type3D);
        assert_eq!(src_3d.depth, 8);
        assert_eq!(src_3d.slices, 1);

        let alias_3d_desc = ResourceDesc {
            format: 67,
            flags: 0,
            ..uav_3d_desc
        };
        let aliased_3d = HostTexture::alias(&src_3d, &alias_3d_desc, 0x1_0001_0000)
            .expect("Type3D R9G9B9E5 alias over R32_UINT UAV must succeed");
        assert!(aliased_3d.is_alias());
        assert_eq!(aliased_3d.format.metal, MTLPixelFormat::RGB9E5Float);
        assert_eq!(aliased_3d.texture().textureType(), MTLTextureType::Type3D);
        assert_eq!(aliased_3d.depth, 8);
        assert_eq!(aliased_3d.slices, 1);
    }

    #[test]
    fn select_lru_evictions_protects_recent_and_picks_coldest_largest_first() {
        let mut cands = vec![
            EvictCandidate {
                key: 1,
                last_use: 99,
                bytes: 10 << 20,
            }, // hot (age 1 < 4): NEVER evict
            EvictCandidate {
                key: 2,
                last_use: 97,
                bytes: 10 << 20,
            }, // hot (age 3 < 4): NEVER evict
            EvictCandidate {
                key: 3,
                last_use: 92,
                bytes: 8 << 20,
            }, // warm (age 8 in [4, 16))
            EvictCandidate {
                key: 4,
                last_use: 50,
                bytes: 4 << 20,
            }, // cold (age 50 >= 16), smaller
            EvictCandidate {
                key: 5,
                last_use: 50,
                bytes: 12 << 20,
            }, // cold (age 50 >= 16), larger tie -> first!
            EvictCandidate {
                key: 6,
                last_use: 70,
                bytes: 6 << 20,
            }, // cold (age 30 >= 16)
        ];
        // Request 14 MiB: picks key 5 (12 MiB) then key 4 (4 MiB) = 16 MiB >= 14 MiB; stops.
        let picked = select_lru_evictions(&mut cands, 100, 14 << 20, 16, 4);
        assert_eq!(picked, vec![5, 4]);

        // Request 100 MiB: picks all cold then warm, NEVER hot (keys 1, 2).
        let picked_all = select_lru_evictions(&mut cands, 100, 100 << 20, 16, 4);
        assert_eq!(picked_all, vec![5, 4, 6, 3]);
        assert!(!picked_all.contains(&1) && !picked_all.contains(&2));
    }

    #[test]
    fn effective_filled_bytes_and_pressure_hysteresis() {
        let budget = 1000u64 << 20;
        let live = 980u64 << 20;
        assert!(
            is_pressed(live, 0, budget),
            "98% of budget should be pressed"
        );
        assert!(
            !is_relieved(live, 0, budget),
            "98% of budget should not be relieved"
        );

        // Evicting 100 MiB down to 88% low-water mark immediately clears pressure
        // without prematurely triggering degraded-mip upgrades (which wait until < 85%).
        let evicting = 100u64 << 20;
        assert_eq!(live.saturating_sub(evicting), 880 << 20);
        assert!(
            !is_pressed(live, evicting, budget),
            "88% effective should not be pressed"
        );
        assert!(
            !is_relieved(live, evicting, budget),
            "88% post-LRU should not immediately trigger upgrade thrash"
        );

        // Below 85%: cleanly relieved for smooth mip recovery.
        let low = 840u64 << 20;
        assert!(!is_pressed(low, 0, budget), "84% should not be pressed");
        assert!(
            is_relieved(low, 0, budget),
            "84% should be relieved for mip recovery"
        );

        // In the hysteresis band [85%, 96%): neither pressed nor relieved.
        let mid = 940u64 << 20;
        assert!(
            !is_pressed(mid, 0, budget),
            "94% should not trigger pressure degradation"
        );
        assert!(
            !is_relieved(mid, 0, budget),
            "94% should not trigger upgrade thrash"
        );
    }

    #[test]
    fn r32_typeless_uav_uses_r32uint_with_shader_atomic_and_r32float_alias() {
        struct ResetAliases(Option<bool>);
        impl Drop for ResetAliases {
            fn drop(&mut self) {
                super::TEST_ALIASES.with(|c| c.set(self.0));
            }
        }
        let Some(host) = test_host() else { return };
        let _guard = ResetAliases(super::TEST_ALIASES.with(|c| c.replace(Some(true))));

        // 2D and 3D R32_TYPELESS (39) + UNORDERED_ACCESS must back with R32Uint + PixelFormatView | ShaderAtomic.
        for (dim, depth) in [(TEXTURE_2D, 1u16), (TEXTURE_3D, 8u16)] {
            let uav_desc = ResourceDesc {
                dimension: dim,
                alignment: 0,
                width: 16,
                height: 16,
                depth_or_array_size: depth,
                mip_levels: 1,
                format: 39, // R32_TYPELESS
                sample_count: 1,
                sample_quality: 0,
                layout: 0,
                flags: UNORDERED,
            };
            let tex = Arc::new(HostTexture::make(host, &uav_desc, 0x2_0000_0000).unwrap());
            assert_eq!(tex.format.metal, MTLPixelFormat::R32Uint);
            assert!(tex.format.typeless);
            let mtl = tex.texture();
            assert_eq!(mtl.pixelFormat(), MTLPixelFormat::R32Uint);
            assert!(
                mtl.usage().contains(MTLTextureUsage::PixelFormatView),
                "must have PixelFormatView"
            );
            // Note: Apple's AGX driver masks `MTLTextureUsageShaderAtomic` (0x20) out of
            // `MTLTexture::usage()` readback even when enabled on the descriptor; assert the
            // descriptor's `atomic_textures::usage` directly.
            assert!(
                crate::metal::atomic_textures::usage(tex.format.metal, tex.kind, tex.samples)
                    .contains(MTLTextureUsage::ShaderAtomic),
                "must request ShaderAtomic on descriptor"
            );
            assert!(
                mtl.usage().contains(MTLTextureUsage::ShaderWrite),
                "must have ShaderWrite"
            );

            // Direct format views: R32Float, R32Uint, R32Sint all work seamlessly.
            assert_eq!(
                tex.view(MTLPixelFormat::R32Float).pixelFormat(),
                MTLPixelFormat::R32Float
            );
            assert_eq!(
                tex.view(MTLPixelFormat::R32Uint).pixelFormat(),
                MTLPixelFormat::R32Uint
            );
            assert_eq!(
                tex.view(MTLPixelFormat::R32Sint).pixelFormat(),
                MTLPixelFormat::R32Sint
            );

            // Placed R32_FLOAT (41) alias view over the R32_TYPELESS UAV succeeds cleanly.
            let alias_desc = ResourceDesc {
                format: 41,
                flags: 0,
                ..uav_desc
            };
            let aliased = HostTexture::alias(&tex, &alias_desc, 0x2_0000_0000)
                .expect("R32Float alias over R32_TYPELESS UAV must succeed");
            assert!(aliased.is_alias());
            assert_eq!(aliased.format.metal, MTLPixelFormat::R32Float);
            assert_eq!(aliased.texture().pixelFormat(), MTLPixelFormat::R32Float);
        }

        // Non-UAV R32_TYPELESS (RT only) keeps R32Float backing.
        let rt_desc = desc(39, 16, 16, 1, RENDER_TARGET);
        let rt = HostTexture::make(host, &rt_desc, 0x2_0001_0000).unwrap();
        assert_eq!(rt.format.metal, MTLPixelFormat::R32Float);
    }

    #[test]
    fn alias_preserves_lazy_source_and_stand_in_handles_1d() {
        struct ResetAliases(Option<bool>);
        impl Drop for ResetAliases {
            fn drop(&mut self) {
                super::TEST_ALIASES.with(|c| c.set(self.0));
            }
        }
        let Some(host) = test_host() else { return };
        let _guard = ResetAliases(super::TEST_ALIASES.with(|c| c.replace(Some(true))));
        let uav_desc = ResourceDesc {
            dimension: TEXTURE_2D,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 42, // R32_UINT
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: UNORDERED,
        };
        let src = Arc::new(HostTexture::make(host, &uav_desc, 0x3_0000_0000).unwrap());
        assert!(src.made().is_none(), "host-only texture should start lazy");

        // A mismatched alias check must NOT materialize `src`.
        let wrong_size = ResourceDesc {
            format: 67,
            width: 32,
            flags: 0,
            ..uav_desc
        };
        assert!(HostTexture::alias(&src, &wrong_size, 0x3_0000_0000).is_none());
        assert!(
            src.made().is_none(),
            "rejected alias must not materialize lazy source"
        );

        // A matching placed alias materializes `src` and wraps the pixel-format view directly.
        let ok_desc = ResourceDesc {
            format: 67,
            flags: 0,
            ..uav_desc
        };
        let alias =
            HostTexture::alias(&src, &ok_desc, 0x3_0000_0000).expect("placed alias should succeed");
        assert!(
            src.made().is_some(),
            "matching placed alias materializes source texture"
        );
        assert!(
            alias.made().is_some(),
            "placed alias holds materialized pixel-format view"
        );
        assert_eq!(alias.texture().pixelFormat(), MTLPixelFormat::RGB9E5Float);
        assert!(!alias.remake());

        // `stand_in` must succeed for 1D textures and non-renderable formats instead of returning None.
        let s1d = stand_in(
            host,
            MTLTextureType::Type1D,
            MTLPixelFormat::R32Float,
            Class::Color,
            1,
        );
        assert!(
            s1d.is_some(),
            "1D stand-in must succeed without RenderTarget"
        );
        let srgb9e5 = stand_in(
            host,
            MTLTextureType::Type2D,
            MTLPixelFormat::RGB9E5Float,
            Class::Color,
            1,
        );
        assert!(
            srgb9e5.is_some(),
            "RGB9E5Float stand-in must succeed without RenderTarget"
        );
    }

    #[test]
    fn texture_heap_pool_suballocates_private_and_host_only_purges_and_restores() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        // 1. Verify `TextureHeapPool` sub-allocates Private textures, accounts bytes,
        // and updates heap residency cleanly.
        struct HeapGuard;
        impl Drop for HeapGuard {
            fn drop(&mut self) {
                TEST_TEXTURE_HEAP.with(|t| t.set(None));
            }
        }
        let _guard = HeapGuard;
        TEST_TEXTURE_HEAP.with(|t| t.set(Some(true)));
        let filled_desc = ResourceDesc {
            dimension: TEXTURE_2D,
            alignment: 0,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // R8G8B8A8_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let before_allocs = TEX_HEAP_ALLOCS.load(Relaxed);
        let t1 = HostTexture::make(host, &filled_desc, 0).expect("heap-backed filled texture");
        assert!(
            TEX_HEAP_ALLOCS.load(Relaxed) > before_allocs,
            "title-filled texture should sub-allocate from TextureHeapPool"
        );
        let heap = objc2_metal::MTLResource::heap(&*t1.texture().0)
            .expect("MTLTexture <= 512 KiB should be backed by an MTLHeap");
        assert!(
            heap.size() <= (8 << 20),
            "size-classed heap must be <= 8 MiB, got {}",
            heap.size()
        );
        assert_eq!(
            objc2_metal::MTLResource::storageMode(&*t1.texture().0),
            MTLStorageMode::Private
        );
        assert!(
            t1.allocated_bytes() > 0,
            "heap-backed texture must account exact sub-allocated bytes"
        );
        // Verify a large (> 512 KiB) title-filled texture allocates standalone Private (no heap pinning).
        let big_desc = ResourceDesc {
            width: 1024,
            height: 1024,
            ..filled_desc
        };
        let t_big = HostTexture::make(host, &big_desc, 0).expect("large standalone filled texture");
        assert!(
            objc2_metal::MTLResource::heap(&*t_big.texture().0).is_none(),
            "> 512 KiB texture should allocate standalone Private"
        );
        assert_eq!(
            objc2_metal::MTLResource::storageMode(&*t_big.texture().0),
            MTLStorageMode::Private
        );
        drop(t_big);
        // Verify adding the backing MTLHeap to an MTLResidencySet and committing works on real Metal.
        let rdesc = MTLResidencySetDescriptor::new();
        let rset = host
            .device
            .newResidencySetWithDescriptor_error(&rdesc)
            .expect("residency set");
        let halloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*heap);
        rset.addAllocation(halloc);
        rset.commit();
        rset.removeAllocation(halloc);
        rset.commit();
        commit_heap_residency();
        drop(t1);

        // 2. Verify idle `host_only` texture purges to `MTLPurgeableState::Empty`
        // and transparently restores to `NonVolatile` on next `texture()` access.
        let rt_desc = ResourceDesc {
            dimension: TEXTURE_2D,
            alignment: 0,
            width: 1024,
            height: 512,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // R8G8B8A8_UNORM = 2 MiB
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: RENDER_TARGET,
        };
        let rt = Arc::new(HostTexture::make(host, &rt_desc, 0).expect("rt"));
        let _ = rt.texture();
        let bytes = rt.allocated_bytes();
        assert!(bytes >= (1 << 20), "2 MiB RT should report >= 1 MiB");
        assert!(!rt.purged.load(Relaxed));
        // Enqueue directly via PURGE_QUEUE with barrier = 0 and matching queued_use.
        let queued_use = rt.last_activity_frame();
        PURGE_QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(PendingPurge {
                until: 0,
                queued_use,
                texture: rt.clone(),
            });
        drain_purge_queue(u64::MAX);
        assert!(
            rt.purged.load(Relaxed),
            "drain_purge_queue must purge idle host_only texture"
        );
        assert_eq!(
            rt.allocated_bytes(),
            0,
            "purged texture should report 0 live bytes"
        );

        // Accessing `rt.texture()` restores it to NonVolatile and accounts bytes again.
        let _ = rt.texture();
        assert!(
            !rt.purged.load(Relaxed),
            "texture() must restore purged host_only texture"
        );
        assert_eq!(
            rt.allocated_bytes(),
            bytes,
            "restored texture must recover its live bytes"
        );
    }

    #[test]
    fn cramped_texture_wakes_and_upgrades_on_mapping_above_used_range() {
        struct CapGuard(Option<Option<u32>>, Option<bool>);
        impl Drop for CapGuard {
            fn drop(&mut self) {
                super::TEST_TEXTURE_MAX.with(|c| c.set(self.0));
                super::TEST_RESIDENT_ONLY.with(|c| c.set(self.1));
            }
        }
        let Some(host) = test_host() else { return };
        let _guard = CapGuard(
            super::TEST_TEXTURE_MAX.with(|c| c.replace(Some(Some(256)))),
            super::TEST_RESIDENT_ONLY.with(|c| c.replace(Some(true))),
        );

        // 1024x1024 BC7_UNORM_SRGB (99), full mip chain (11 mips), SW_64KB_S (0x109).
        // On RDNA2 64KB_S, tail mips (128x128..1x1, skip=3) sit in [0, 64 KiB)
        // and the 256x256 mip (cap_skip=2) sits in [64 KiB, 128 KiB).
        let d = ResourceDesc {
            dimension: TEXTURE_2D,
            alignment: 0,
            width: 1024,
            height: 1024,
            depth_or_array_size: 1,
            mip_levels: 11,
            format: 99, // BC7_UNORM_SRGB
            sample_count: 1,
            sample_quality: 0,
            layout: 0x109,
            flags: 0,
        };
        let layout = crate::resource::texture_layout(&d).expect("BC7 layout");
        let total = (layout.size as usize).next_multiple_of(65536);
        let tail_bytes = layout.planes[0].layout.bytes_from(3) as usize;
        let cap_bytes = layout.planes[0].layout.bytes_from(2) as usize;
        assert_eq!(tail_bytes, 65536);
        assert_eq!(cap_bytes, 131072);

        // Reserve `total` as PROT_NONE, map only the 64 KiB tail initially.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(raw, libc::MAP_FAILED);
        struct MmapGuard(*mut libc::c_void, usize);
        impl Drop for MmapGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = libc::munmap(self.0, self.1);
                }
            }
        }
        let _mmap = MmapGuard(raw, total);
        let base = raw as usize;
        assert_eq!(
            unsafe { libc::mprotect(raw, tail_bytes, libc::PROT_READ | libc::PROT_WRITE) },
            0
        );
        unsafe { std::slice::from_raw_parts_mut(raw.cast::<u8>(), tail_bytes) }.fill(0x5a);

        let resource = crate::resource::test_texture_at(d, base);
        let tex = of(host, resource).expect("cramped tail-only texture");
        assert_eq!(tex.cap_skip, 2);
        assert_eq!(tex.skip, 3, "only 128x128 tail is mapped initially");
        assert_eq!(tex.width, 128);
        tex.upload().expect("upload tail");
        assert!(!tex.stale());
        assert!(!tex.mip_pending());
        assert_eq!(tex.memory_range(), (base, base + tail_bytes));
        assert_eq!(tex.cap_memory_end(), base + cap_bytes);

        // Simulate a texture whose periodic probe backed off to 256 frames while off-camera.
        let base_frame = (super::super::stats::C.frames.fetch_add(20, Relaxed) + 20) as u32;
        super::super::stats::C
            .frames
            .store(u64::from(base_frame), Relaxed);
        {
            let mut st = tex.state();
            st.probed = base_frame;
            st.probe_every = 256;
        }

        // Mappings above 256x256 (e.g. 512x512 at [128 KiB, ...)) must NOT wake or stale it.
        memory_written(base + cap_bytes, 65536);
        assert!(!tex.stale());
        assert!(!tex.mip_pending());

        // Now stream in the 256x256 mip at [64 KiB, 128 KiB).
        let mip2_ptr = unsafe { raw.cast::<u8>().add(tail_bytes) };
        assert_eq!(
            unsafe {
                libc::mprotect(
                    mip2_ptr.cast(),
                    cap_bytes - tail_bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                )
            },
            0
        );
        unsafe { std::slice::from_raw_parts_mut(mip2_ptr, cap_bytes - tail_bytes) }.fill(0xa5);
        let before_wake = MIP_WAKEUPS.load(Relaxed);
        memory_written(base + tail_bytes, cap_bytes - tail_bytes);

        // Must wake `mip_pending()` WITHOUT marking the existing small upload stale.
        assert!(
            !tex.stale(),
            "write above used_end must not force an early small re-upload"
        );
        assert!(
            tex.mip_pending(),
            "mapping into [used_end, cap_end) must set mip_pending"
        );
        assert!(MIP_WAKEUPS.load(Relaxed) > before_wake);

        // On the very next frame (delta = 1 << 256), `for_kept_look` must immediately remake it.
        let before_outgrown = OUTGROWN.load(Relaxed);
        super::super::stats::C
            .frames
            .store(u64::from(base_frame + 1), Relaxed);
        tex.for_kept_look();
        assert!(!tex.mip_pending());
        assert!(
            tex.remake(),
            "cramped texture at cap_skip must request remake immediately"
        );
        assert!(OUTGROWN.load(Relaxed) > before_outgrown);

        // Looking up `of(host, resource)` now replaces it with the 256x256 host texture.
        let upgraded = of(host, resource).expect("upgraded 256x256 texture");
        assert_eq!(upgraded.skip, 2);
        assert_eq!(upgraded.width, 256);
        assert!(!upgraded.remake());
        released(resource as usize);
    }

    #[test]
    fn cramped_2d_array_texture_upgrades_when_slices_reach_cap_mip() {
        struct CapGuard(Option<Option<u32>>, Option<bool>);
        impl Drop for CapGuard {
            fn drop(&mut self) {
                super::TEST_TEXTURE_MAX.with(|c| c.set(self.0));
                super::TEST_RESIDENT_ONLY.with(|c| c.set(self.1));
            }
        }
        let Some(host) = test_host() else { return };
        let _guard = CapGuard(
            super::TEST_TEXTURE_MAX.with(|c| c.replace(Some(Some(256)))),
            super::TEST_RESIDENT_ONLY.with(|c| c.replace(Some(true))),
        );

        // 512x512x4 BC7_UNORM (98) 2D texture array (10 mips: cap_skip=1 for 256x256, tail=2 for 128x128), SW_64KB_S (0x109).
        let d = ResourceDesc {
            dimension: TEXTURE_2D,
            alignment: 0,
            width: 512,
            height: 512,
            depth_or_array_size: 4,
            mip_levels: 10,
            format: 98,
            sample_count: 1,
            sample_quality: 0,
            layout: 0x109,
            flags: 0,
        };
        let layout = crate::resource::texture_layout(&d).expect("BC7 2DArray layout");
        let total = (layout.size as usize).next_multiple_of(65536);
        let init_bytes = layout.planes[0].layout.bytes_from(2) as usize;
        let cap_bytes = layout.planes[0].layout.bytes_from(1) as usize;
        assert!(cap_bytes > init_bytes);

        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(raw, libc::MAP_FAILED);
        struct MmapGuard(*mut libc::c_void, usize);
        impl Drop for MmapGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = libc::munmap(self.0, self.1);
                }
            }
        }
        let _mmap = MmapGuard(raw, total);
        let base = raw as usize;
        assert_eq!(
            unsafe { libc::mprotect(raw, init_bytes, libc::PROT_READ | libc::PROT_WRITE) },
            0
        );
        // Fill slice 0 (including its 256x256 mip) with non-zero data while leaving slice 3's
        // 256x256 mip zeroed once mapped, verifying multi-slice sampling handles blank slices.
        unsafe { std::slice::from_raw_parts_mut(raw.cast::<u8>(), init_bytes) }.fill(0x3c);

        let resource = crate::resource::test_texture_at(d, base);
        let tex = of(host, resource).expect("cramped 2DArray texture");
        assert_eq!(tex.slices, 4);
        assert_eq!(tex.cap_skip, 1);
        assert_eq!(tex.skip, 2);
        assert_eq!(tex.width, 128);
        tex.upload().expect("upload 2DArray tail");

        // Map [init_bytes, cap_bytes) as zeros (slice 3's 256x256 mip is blank, slice 0's is 0x3c).
        let more_ptr = unsafe { raw.cast::<u8>().add(init_bytes) };
        assert_eq!(
            unsafe {
                libc::mprotect(
                    more_ptr.cast(),
                    cap_bytes - init_bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                )
            },
            0
        );
        memory_written(base + init_bytes, cap_bytes - init_bytes);
        assert!(tex.mip_pending());

        let frame = (super::super::stats::C.frames.fetch_add(5, Relaxed) + 5) as u32;
        super::super::stats::C
            .frames
            .store(u64::from(frame), Relaxed);
        tex.for_kept_look();
        assert!(
            tex.remake(),
            "2DArray texture must detect newly mapped cap mip across slices"
        );

        let upgraded = of(host, resource).expect("upgraded 2DArray texture");
        assert_eq!(upgraded.skip, 1);
        assert_eq!(upgraded.width, 256);
        assert_eq!(upgraded.slices, 4);
        released(resource as usize);
    }
}

/// `XH_GPU_UNORDERED_1D` (on; `0`: off, as before): a 1D texture the title
/// writes as unordered access is a Metal 1D texture (clears by a kernel,
/// `standin::clear_1d`), not a 2D one a texel high.
pub(crate) fn unordered_1d() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_UNORDERED_1D").map_or(true, |v| v.trim() != "0"))
}

/// `XH_GPU_FINGERPRINT_FAST` (off by default): the checksum of a look at title
/// memory ([`HostTexture::fingerprint`]) made in eight independent lanes, the same
/// mixing step in each (exclusive or, multiply, rotate), folded at the end: the old
/// checksum is one chain whose every step waits on the multiply before it (some
/// 6.7 GB a second on a performance core, harness `agents/overlap` job 3), the
/// eight lanes run side by side (some 44 GB a second). Every byte is still read
/// and mixed, so no change is seen less than before. `1`: it decides; `check`: the
/// old one decides, the fast one is made beside it over the same bytes and the
/// verdicts are compared ([`compare`]). A print is kept only in a texture's state
/// for the next look of this process (`State::print`), compared with prints of
/// the same function only; nothing persists it and the GPU's prints are apart.
/// Also, with the overlap counters: whole looks split into the read and the mix.
pub(crate) mod fast {
    use super::{HostTexture, State};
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
            let mode = match std::env::var("XH_GPU_FINGERPRINT_FAST")
                .map(|v| v.trim().to_ascii_lowercase())
            {
                Ok(v) if v == "1" => Mode::On,
                Ok(v) if v == "check" => Mode::Check,
                _ => Mode::Off,
            };
            if mode != Mode::Off {
                eprintln!(
                    "[xhost] XH_GPU_FINGERPRINT_FAST={}: texture looks checksum in eight lanes{}",
                    if mode == Mode::On { "1" } else { "check" },
                    if mode == Mode::Check {
                        " beside the old checksum, which decides; verdicts compared"
                    } else {
                        ""
                    }
                );
            }
            mode
        })
    }

    /// `XH_GPU_FINGERPRINT_SPLIT` (off by default; `1`, or `check`): a look's read
    /// of less than 1 MiB is made in kernel calls of 32 KiB, which the kernel copies
    /// straight, instead of one call that goes by a copy object (some 30 us a call
    /// above 32 KiB; harness: 64 KiB 31 us against 4 us, 256 KiB 44 against 17,
    /// 512 KiB 54 against 34; from 1 MiB one call is as fast). The same bytes.
    /// `check`: read both ways, the one call's bytes used, differences counted (only
    /// a write by the title between the two reads makes one).
    pub(crate) fn split_mode() -> Mode {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = match std::env::var("XH_GPU_FINGERPRINT_SPLIT").map(|v| v.trim().to_ascii_lowercase()) {
                Ok(v) if v == "1" => Mode::On,
                Ok(v) if v == "check" => Mode::Check,
                _ => Mode::Off,
            };
            if mode != Mode::Off {
                eprintln!("[xhost] XH_GPU_FINGERPRINT_SPLIT={}: texture looks under 1 MiB read in 32 KiB kernel calls", if mode == Mode::On { "1" } else { "check" });
            }
            mode
        })
    }

    pub(crate) const SPLIT_PIECE: usize = 32 << 10;
    pub(crate) const SPLIT_BELOW: usize = 1 << 20;
    pub(crate) static SPLIT_READS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SPLIT_CHECKED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SPLIT_DIFFERED: AtomicU64 = AtomicU64::new(0);

    /// Whether a read of `len` bytes goes in pieces.
    pub(crate) fn split(len: usize) -> bool {
        len > SPLIT_PIECE && len < SPLIT_BELOW
    }

    /// A look's read of title memory at `start` into `dst` (`null::read_into`, or
    /// in pieces: [`split_mode`]).
    pub(crate) fn read(start: usize, dst: &mut [u8]) -> bool {
        // (With the overlap counters: the questions asked first and the kernel's copy
        // timed apart, `read_ask_ms` and `read_kernel_ms`.)
        let timed = super::super::exec::retire::counters_on().then(std::time::Instant::now);
        crate::null::before_read(start as *const u8, dst.len());
        let asked = timed.map(|t| {
            let now = std::time::Instant::now();
            ASK_MICROS.fetch_add(now.duration_since(t).as_micros() as u64, Relaxed);
            now
        });
        let ok = read_asked(start, dst);
        if let Some(t) = asked {
            KERNEL_MICROS.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
            KERNEL_READS.fetch_add(1, Relaxed);
        }
        ok
    }

    pub(crate) static ASK_MICROS: AtomicU64 = AtomicU64::new(0);
    /// The look's question whether memory under it was given back (`filed::any_gone`).
    pub(crate) static GONE_ASKS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static GONE_ASK_MICROS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static KERNEL_MICROS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static KERNEL_READS: AtomicU64 = AtomicU64::new(0);

    fn read_asked(start: usize, dst: &mut [u8]) -> bool {
        let mode = split_mode();
        if mode == Mode::Off || !split(dst.len()) {
            return crate::null::kernel_read(start as *const u8, dst);
        }
        SPLIT_READS.fetch_add(1, Relaxed);
        if mode == Mode::On {
            return crate::null::read_into_pieces(start as *const u8, dst, SPLIT_PIECE);
        }
        let mut pieces = vec![0u8; dst.len()];
        let split_ok = crate::null::read_into_pieces(start as *const u8, &mut pieces, SPLIT_PIECE);
        let ok = crate::null::kernel_read(start as *const u8, dst);
        if split_ok && ok {
            SPLIT_CHECKED.fetch_add(1, Relaxed);
            if pieces != *dst {
                SPLIT_DIFFERED.fetch_add(1, Relaxed);
            }
        } else if split_ok != ok {
            SPLIT_DIFFERED.fetch_add(1, Relaxed);
        }
        ok
    }

    /// `XH_GPU_FINGERPRINT_LOCKED` (off by default; `1`, or `check`): a look reads
    /// the title's memory where it is, under the memory manager's lock taken to read
    /// (`vm::with_readable`: nothing can unmap or protect it meanwhile), what is to
    /// be asked first asked before (`null::before_read`); no copy, no kernel call. The
    /// kernel's copy where it cannot: without `XH_MEM_VM_SHORT_LOCK=1`, memory the
    /// manager does not manage, or not all of it readable ([`fell_back`], by why).
    /// `check`: both; the copy's print decides, the two prints compared (they differ
    /// only when the title wrote between the two reads).
    pub(crate) fn locked_mode() -> Mode {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = match std::env::var("XH_GPU_FINGERPRINT_LOCKED").map(|v| v.trim().to_ascii_lowercase()) {
                Ok(v) if v == "1" => Mode::On,
                Ok(v) if v == "check" => Mode::Check,
                _ => Mode::Off,
            };
            if mode != Mode::Off {
                eprintln!(
                    "[xhost] XH_GPU_FINGERPRINT_LOCKED={}: texture looks read title memory in place under the memory manager's read lock{}{}",
                    if mode == Mode::On { "1" } else { "check" },
                    if mode == Mode::Check { "; the kernel copy beside it decides, prints compared" } else { "" },
                    if xenora_host::services::memory::vm::short_lock() { "" } else { " (XH_MEM_VM_SHORT_LOCK is off: every look falls back to the copy)" }
                );
            }
            mode
        })
    }

    pub(crate) static LOCKED_LOOKS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LOCKED_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LOCKED_ASK_MICROS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LOCKED_MICROS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LOCKED_CHECKED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LOCKED_DIFFERED: AtomicU64 = AtomicU64::new(0);
    /// Falls back to the copy: the short lock off, unmanaged memory, not readable, other.
    pub(crate) static FELL_BACK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    pub(crate) fn note_locked(bytes: usize, took: Option<std::time::Duration>) {
        LOCKED_LOOKS.fetch_add(1, Relaxed);
        LOCKED_BYTES.fetch_add(bytes as u64, Relaxed);
        if let Some(took) = took {
            LOCKED_MICROS.fetch_add(took.as_micros() as u64, Relaxed);
        }
    }

    pub(crate) fn fell_back(why: &str) {
        let i = match why {
            "short lock off" => 0,
            "unmanaged" => 1,
            "not readable" => 2,
            _ => 3,
        };
        FELL_BACK[i].fetch_add(1, Relaxed);
    }

    pub(crate) fn locked_checked(in_place: u64, copied: Option<u64>) {
        let Some(copied) = copied else { return };
        LOCKED_CHECKED.fetch_add(1, Relaxed);
        if in_place != copied {
            LOCKED_DIFFERED.fetch_add(1, Relaxed);
        }
    }

    const SEED: u64 = 0xcbf2_9ce4_8422_2325;
    const K: u64 = 0x0000_0100_0000_01b3;

    /// The checksum(s) of one look, fed piece by piece.
    pub(crate) struct Prints {
        mode: Mode,
        old: u64,
        lanes: [u64; 8],
        words: u64,
    }

    impl Prints {
        pub(crate) fn new(mode: Mode) -> Prints {
            let mut lanes = [0u64; 8];
            for (i, lane) in lanes.iter_mut().enumerate() {
                *lane = SEED ^ (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            }
            Prints {
                mode,
                old: SEED,
                lanes,
                words: 0,
            }
        }

        #[inline]
        fn step(h: u64, word: &[u8]) -> u64 {
            (h ^ u64::from_le_bytes(word.try_into().unwrap_or_default()))
                .wrapping_mul(K)
                .rotate_left(23)
        }

        /// The bytes' whole 8-byte words (a last part shorter than 8 is left
        /// out, as the old checksum leaves it out).
        pub(crate) fn feed(&mut self, bytes: &[u8]) {
            if self.mode != Mode::On {
                let mut h = self.old;
                for word in bytes.chunks_exact(8) {
                    h = Self::step(h, word);
                }
                self.old = h;
            }
            if self.mode == Mode::Off {
                return;
            }
            let mut rest = bytes;
            if self.words % 8 == 0 {
                let blocks = rest.chunks_exact(64);
                let tail = blocks.remainder();
                let mut l = self.lanes;
                let mut n = 0u64;
                for block in blocks {
                    for (i, lane) in l.iter_mut().enumerate() {
                        *lane = Self::step(*lane, &block[i * 8..i * 8 + 8]);
                    }
                    n += 8;
                }
                self.lanes = l;
                self.words += n;
                rest = tail;
            }
            for word in rest.chunks_exact(8) {
                let i = (self.words % 8) as usize;
                self.lanes[i] = Self::step(self.lanes[i], word);
                self.words += 1;
            }
        }

        fn lanes_folded(&self) -> u64 {
            let mut h = self.words.wrapping_mul(K);
            for lane in self.lanes {
                h = (h ^ lane)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .rotate_left(29);
            }
            h
        }

        /// The print that decides; with `check`, the fast one is left in [`LAST`].
        pub(crate) fn finish(&self) -> u64 {
            match self.mode {
                Mode::Off => self.old,
                Mode::On => self.lanes_folded(),
                Mode::Check => {
                    LAST.set(Some(self.lanes_folded()));
                    self.old
                }
            }
        }
    }

    thread_local! {
        /// `check`: the fast print of this thread's last look.
        pub(crate) static LAST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    }

    /// `check`: looks compared, verdicts that differed, looks not compared (the
    /// print that decides was replaced in between, by an upload).
    pub(crate) static COMPARED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static DIFFERED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static NOT_COMPARED: AtomicU64 = AtomicU64::new(0);

    /// `check`, at a look's verdict (`changed`, by the old print): whether the
    /// fast print's verdict over the same bytes is the same. The first 20 that
    /// differ are logged.
    pub(super) fn compare(
        t: &HostTexture,
        state: &mut State,
        print: Option<u64>,
        made_fast: Option<u64>,
        changed: bool,
    ) {
        if mode() != Mode::Check {
            return;
        }
        let (Some(p), Some(f)) = (print, made_fast) else {
            state.fast_pair = None;
            return;
        };
        match state.fast_pair {
            Some((old_p, old_f)) if Some(old_p) == state.print => {
                COMPARED.fetch_add(1, Relaxed);
                let fast_changed = f != old_f;
                if fast_changed != changed {
                    let n = DIFFERED.fetch_add(1, Relaxed);
                    if n < 20 {
                        let (start, end) = t.memory_range();
                        tracing::warn!(
                            n,
                            address = format_args!("{start:#x}"),
                            kb = (end - start) >> 10,
                            width = t.width,
                            height = t.height,
                            dxgi = t.dxgi,
                            old_changed = changed,
                            fast_changed,
                            frame = super::super::stats::C.frames.load(Relaxed),
                            "XH_GPU_FINGERPRINT_FAST=check: the fast checksum's verdict differs from the old one's"
                        );
                    }
                }
            }
            _ => {
                NOT_COMPARED.fetch_add(1, Relaxed);
            }
        }
        state.fast_pair = Some((p, f));
    }

    /// With the overlap counters: whole looks, their bytes, and the time of
    /// the read (`null::read_into`: the kernel copy and what it asks first) and
    /// of the mix; and how many looks and bytes by size.
    pub(crate) static WHOLE_LOOKS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static WHOLE_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static READ_MICROS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static MIX_MICROS: AtomicU64 = AtomicU64::new(0);
    pub(crate) const SIZES: [usize; 5] = [256 << 10, 1 << 20, 4 << 20, 16 << 20, usize::MAX];
    pub(crate) static BY_SIZE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    pub(crate) static BY_SIZE_BYTES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    pub(crate) fn note_whole(size: usize, read: std::time::Duration, mix: std::time::Duration) {
        WHOLE_LOOKS.fetch_add(1, Relaxed);
        WHOLE_BYTES.fetch_add(size as u64, Relaxed);
        READ_MICROS.fetch_add(read.as_micros() as u64, Relaxed);
        MIX_MICROS.fetch_add(mix.as_micros() as u64, Relaxed);
        let i = SIZES.iter().position(|&s| size <= s).unwrap_or(4);
        BY_SIZE[i].fetch_add(1, Relaxed);
        BY_SIZE_BYTES[i].fetch_add(size as u64, Relaxed);
    }

    /// For the stats line.
    pub(crate) fn line() -> String {
        let n = |c: &AtomicU64| c.load(Relaxed);
        format!(
            "whole_looks={} whole_mb={} whole_read_ms={} whole_mix_ms={} by_size(256k,1m,4m,16m,more)={:?} by_size_mb={:?} fast_compared={} fast_differed={} fast_not_compared={} split_reads={} split_checked={} split_differed={} reads={} read_ask_ms={} read_kernel_ms={} gone_asks={} gone_ask_ms={} locked_looks={} locked_mb={} locked_ask_ms={} locked_read_and_mix_ms={} locked_checked={} locked_differed={} locked_fell_back(lock_off,unmanaged,unreadable,other)={:?}",
            n(&WHOLE_LOOKS),
            n(&WHOLE_BYTES) >> 20,
            n(&READ_MICROS) / 1000,
            n(&MIX_MICROS) / 1000,
            BY_SIZE.iter().map(n).collect::<Vec<_>>(),
            BY_SIZE_BYTES.iter().map(|c| n(c) >> 20).collect::<Vec<_>>(),
            n(&COMPARED),
            n(&DIFFERED),
            n(&NOT_COMPARED),
            n(&SPLIT_READS),
            n(&SPLIT_CHECKED),
            n(&SPLIT_DIFFERED),
            n(&KERNEL_READS),
            n(&ASK_MICROS) / 1000,
            n(&KERNEL_MICROS) / 1000,
            n(&GONE_ASKS),
            n(&GONE_ASK_MICROS) / 1000,
            n(&LOCKED_LOOKS),
            n(&LOCKED_BYTES) >> 20,
            n(&LOCKED_ASK_MICROS) / 1000,
            n(&LOCKED_MICROS) / 1000,
            n(&LOCKED_CHECKED),
            n(&LOCKED_DIFFERED),
            FELL_BACK.iter().map(n).collect::<Vec<_>>(),
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn print(mode: Mode, pieces: &[&[u8]]) -> (u64, Option<u64>) {
            LAST.set(None);
            let mut p = Prints::new(mode);
            for piece in pieces {
                p.feed(piece);
            }
            (p.finish(), LAST.take())
        }

        #[test]
        fn only_reads_between_one_piece_and_a_mebibyte_are_split() {
            assert!(!split(64));
            assert!(!split(SPLIT_PIECE));
            assert!(split(SPLIT_PIECE + 1));
            assert!(split(512 << 10));
            assert!(!split(SPLIT_BELOW));
            assert!(!split(8 << 20));
        }

        #[test]
        fn off_and_check_decide_by_the_old_checksum_and_check_makes_the_fast_one_beside() {
            let bytes: Vec<u8> = (0..4099u32).map(|i| (i * 31 + i / 7) as u8).collect();
            // The old checksum, written out as it was.
            let mut old = SEED;
            for word in bytes.chunks_exact(8) {
                old = (old ^ u64::from_le_bytes(word.try_into().unwrap()))
                    .wrapping_mul(K)
                    .rotate_left(23);
            }
            assert_eq!(print(Mode::Off, &[&bytes]), (old, None));
            let (decides, fast) = print(Mode::Check, &[&bytes]);
            assert_eq!(decides, old);
            assert_eq!(fast, Some(print(Mode::On, &[&bytes]).0));
            assert_ne!(fast, Some(old));
        }

        #[test]
        fn the_fast_checksum_sees_every_word_and_does_not_depend_on_how_it_is_fed() {
            let bytes: Vec<u8> = (0..(1u32 << 16)).map(|i| (i ^ (i >> 5)) as u8).collect();
            let whole = print(Mode::On, &[&bytes]).0;
            // In 64-byte places (the sampled look), and in odd pieces of whole words.
            let places: Vec<&[u8]> = bytes.chunks(64).collect();
            assert_eq!(print(Mode::On, &places).0, whole);
            let odd: Vec<&[u8]> = bytes.chunks(8 * 13).collect();
            assert_eq!(print(Mode::On, &odd).0, whole);
            // One bit of any word changes it, and so does swapping two words of a lane.
            for at in [0usize, 7, 8, 63, 64, 4095, bytes.len() - 1] {
                let mut b = bytes.clone();
                b[at] ^= 1;
                assert_ne!(print(Mode::On, &[&b]).0, whole, "byte {at}");
            }
            let mut b = bytes.clone();
            let (x, y) = (b[0..8].to_vec(), b[64..72].to_vec());
            b[0..8].copy_from_slice(&y);
            b[64..72].copy_from_slice(&x);
            assert_ne!(print(Mode::On, &[&b]).0, whole);
        }
    }
}

/// `XH_GPU_KEPT_SLICE` (`heaps::kept_slice`): a texture whose state the kept look
/// acts on changed (made stale, a level arrived, to be made again, its first
/// resident level changed): the sliced walk visits it in the next frame.
pub(crate) mod kept_events {
    use super::HostTexture;

    #[inline]
    pub(crate) fn named(t: &HostTexture) {
        if super::super::heaps::kept_slice::mode() != super::super::heaps::kept_slice::Mode::Off {
            super::super::heaps::kept_slice::named(t as *const HostTexture as usize);
        }
    }
}

#[cfg(test)]
mod empty_heap_hysteresis_tests {
    use super::select_empty_heaps_to_retire;

    #[test]
    fn keeps_one_newest_empty_spare_per_bucket_at_normal_pressure() {
        // (bucket, is_empty, last_alloc_frame)
        let slots = [
            (0, true, 10), // bucket 0 oldest empty -> retire
            (0, true, 40), // bucket 0 newest empty -> keep as spare
            (0, false, 5), // bucket 0 in use -> never retire
            (1, true, 20), // bucket 1 sole empty -> keep as spare
            (2, true, 12), // bucket 2 oldest empty -> retire
            (2, true, 30), // bucket 2 mid empty -> retire
            (2, true, 50), // bucket 2 newest empty -> keep as spare
            (2, true, 95), // bucket 2 too recent (< 15 idle at frame 100) -> skip
        ];
        assert_eq!(
            select_empty_heaps_to_retire(&slots, 100, 15, 1),
            vec![0, 4, 5]
        );
    }

    #[test]
    fn releases_all_empty_heaps_under_pressure() {
        let slots = [
            (0, true, 10),
            (0, true, 40),
            (0, false, 5),
            (1, true, 20),
            (2, true, 97), // only 3 frames idle (< 4) -> skip
        ];
        assert_eq!(
            select_empty_heaps_to_retire(&slots, 100, 4, 0),
            vec![0, 1, 3]
        );
    }
}
