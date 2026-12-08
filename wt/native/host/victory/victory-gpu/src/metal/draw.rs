//! Draws and dispatches, encoded for Metal.
//!
//! A draw record ([`DrawCall`]) and its pipeline's host side become:
//!
//! * a **render pass** over the targets the title bound, kept open across
//!   consecutive draws to the same targets (load and store; clears and
//!   copies between draws end it);
//! * a **pipeline state** made for that pass's formats
//!   ([`super::pipeline::Variant`]), with rasterizer and depth-stencil state
//!   set on the encoder (they are encoder state on Metal);
//! * the converter's **binding model**, per stage: the title's view heap
//!   and sampler heap as their mirrors ([`super::heaps`]) at buffer indices
//!   0 and 1, and the stage's top-level argument buffer at index 2: its
//!   user-data dwords (root constants, the byte offsets of descriptor
//!   tables in their heaps, addresses the host computes), the GPU addresses
//!   of root views, and the address of its immediate samplers' table;
//! * vertex buffers at index 6 + slot with their stride, the draw
//!   arguments and index type at indices 4 and 5, then the draw itself;
//!   `drawMeshThreadgroups` for mesh pipelines, `dispatchThreadgroups` for
//!   compute.
//!
//! Everything a draw's entries point at is named to the encoder
//! (`useResource`): Metal does not see resources reached through GPU
//! addresses and ids.
//!
//! Buffers are the title's memory itself ([`super::buffers`]): a root view
//! or a buffer view at title address `a` is the address of the Metal
//! buffer over that memory plus `a`'s offset in it.
//!
//! Indirect executions run their records through Metal's indirect draws
//! and dispatches (the record layouts are the same), one command per
//! record; a count the title keeps in GPU memory is read on the CPU, after
//! what was encoded before it has run.
//!
//! Not run, each counted under its reason (`stats`): indirect executions
//! whose signature changes root arguments, `DispatchMeshX` with arguments
//! in GPU memory, indexed rectangle lists, pipelines that read title
//! memory by address, pixel stages that write integer targets, topologies
//! Metal lacks. Rectangle lists without vertex inputs are drawn as their
//! first triangles (counted).

use std::collections::{HashMap, HashSet};
use std::ptr::NonNull;
use std::sync::Mutex;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCompareFunction,
    MTLComputeCommandEncoder, MTLCullMode, MTLDepthClipMode, MTLDepthStencilDescriptor,
    MTLDepthStencilState, MTLDevice, MTLIndexType, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderStages, MTLResource,
    MTLResourceOptions, MTLResourceUsage, MTLScissorRect, MTLSize, MTLStencilDescriptor,
    MTLStencilOperation, MTLStoreAction, MTLTriangleFillMode, MTLViewport, MTLWinding,
};
use victory_shader::emit::{
    SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, USER_DISPATCH_THREADS_X, USER_MEMORY_BASE,
    USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
};
use victory_shader::{ResourceType, RootType};
use xenora_shader_metal::{ArgumentKind, StageInfo};

use super::exec::Run;
use super::format::Class;
use super::heaps::{self, Mirror, Use};
use super::indirect::{self, Mode};
use super::pipeline::{Description, Graphics, HostPipeline, StencilFace, Variant};
use super::record::{
    Call, CopyEnd, DrawCall, DrawState, Op, Recording, RootArgument, RootArguments, Targets,
    TextureCopy,
};
use super::shader::{MetalShader, Stage};
use super::stats::{self, C, add};
use super::textures::Target;
use super::{Buffer, Host, Shared, wire};

/// How a hand-written kernel is to be dispatched ([`Run::native_pass`]).
pub(super) enum NativeCall {
    /// Group counts, one per record (a plain dispatch: one); `true`: the counts are threads.
    Groups(Vec<[u32; 3]>, bool),
    /// `commands` records of three group counts, `stride` bytes apart from `offset` of `buffer`.
    Indirect {
        buffer: Buffer,
        offset: usize,
        stride: usize,
        commands: usize,
    },
}

impl NativeCall {
    /// Dispatches the pipeline bound on `encoder` with groups of `size` threads.
    pub(super) fn dispatch(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        size: [u32; 3],
    ) {
        let per_group = MTLSize {
            width: size[0] as usize,
            height: size[1] as usize,
            depth: size[2] as usize,
        };
        if super::g0::no_work() {
            super::g0::NO_WORK_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        match self {
            NativeCall::Groups(list, threads) => {
                for g in list {
                    let g = if *threads {
                        std::array::from_fn(|i| g[i].div_ceil(size[i].max(1)))
                    } else {
                        *g
                    };
                    if g.contains(&0) {
                        continue;
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width: g[0] as usize,
                            height: g[1] as usize,
                            depth: g[2] as usize,
                        },
                        per_group,
                    );
                }
            }
            NativeCall::Indirect {
                buffer,
                offset,
                stride,
                commands,
            } => {
                for i in 0..*commands {
                    // SAFETY: each bounded record (three group counts) lies in its slot of the buffer.
                    unsafe {
                        encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(buffer, offset + i * stride, per_group)
                    };
                }
            }
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        matches!(self, NativeCall::Groups(list, _) if list.is_empty())
    }
}

/// `D3D_PRIMITIVE_TOPOLOGY` of the console's rectangle lists.
const RECTANGLES: u32 = 17;
/// `DispatchX`: the counts are threads, not groups.
pub(super) const THREAD_DIMENSIONS: u32 = 0x20;
/// The one argument of an indirect execution's signature
/// (`D3D12_INDIRECT_ARGUMENT_TYPE`; 105 is the console's single-pass
/// dispatch, run as a plain one).
const INDIRECT_DRAW: u32 = indirect::DRAW;
const INDIRECT_INDEXED: u32 = indirect::INDEXED;
const INDIRECT_DISPATCH: u32 = indirect::DISPATCH;
const INDIRECT_MESH: u32 = indirect::MESH;
const INDIRECT_DISPATCH_SINGLE: u32 = indirect::DISPATCH_SINGLE;

/// An open render pass.
pub(super) struct Pass {
    pub(super) encoder: Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>,
    /// What it renders to: texture, level, slice and plane of each
    /// attachment (depth last).
    key: Vec<(usize, u32, u32, u32)>,
    variant: Variant,
    size: (u32, u32),
    depth: bool,
    stencil: bool,
    overlay: bool,
    /// The overlay's key ([`wire::Key`]), when there is one.
    overlay_key: Option<wire::Key>,
    /// Draws encoded into the overlay during this pass (flushed in `end_pass`).
    overlay_draws: u64,
    /// `XH_GPU_DUMP`: its colour targets, to be copied at its end.
    dump: Vec<super::dump::Attached>,
    /// Resources named to the encoder so far.
    pub(super) resident: heaps::IdSet,
    /// [`state_filter`]: the heap buffers last set at indices 0 and 1 of
    /// the vertex, fragment and mesh tables (0: not set yet).
    heaps_set: [[usize; 2]; 3],
    /// [`state_filter`]: the encoder state the last draw left.
    last: Option<Last>,
    /// [`bind_same`]: what the last call bound, per vertex, fragment and
    /// mesh table.
    bound: [Option<Bound>; 3],
    /// Heaps active when `table_groups_seen` was populated, per stage.
    table_heaps: [[usize; 2]; 3],
    /// `(shader_ptr, root_slot, table_base_handle)` groups already synced &
    /// marked resident on this encoder for each stage, mapped to extra barrier
    /// scope bits (`SCOPE_TEXTURES` if a typed-buffer UAV was seen).
    table_groups_seen:
        [std::collections::HashMap<(usize, u8, u64), u8, super::pipeline::FxBuild>; 3],
}

/// What a stage was bound to by a call ([`bind_same`]): a later call of the
/// same program, heaps and root arguments on the same encoder finds every
/// binding it would make already there.
#[derive(Clone, PartialEq)]
pub(super) struct Bound {
    shader: usize,
    heaps: [usize; 2],
    threads_x: u32,
    root: super::record::RootArguments,
}

/// The encoder state a draw sets, as compared with the last draw's.
#[derive(Clone, Copy, PartialEq)]
struct Fixed {
    viewport: [u32; 6],
    scissor: [i32; 4],
    stencil_ref: u32,
    cull: MTLCullMode,
    winding: MTLWinding,
    fill: MTLTriangleFillMode,
    bias: [u32; 3],
    clip: MTLDepthClipMode,
    blend: [u32; 4],
}

#[derive(Clone, Copy)]
struct Last {
    pipeline: usize,
    depth: usize,
    fixed: Fixed,
}

/// What the open compute pass was last given ([`state_filter`]).
#[derive(Default)]
pub(super) struct ComputeSet {
    pipeline: usize,
    heaps: [usize; 2],
    /// [`bind_same`]: what the last dispatch bound.
    bound: Option<Bound>,
    /// Heaps active when `table_groups_seen` was populated.
    table_heaps: [usize; 2],
    /// `(shader_ptr, root_slot, table_base_handle)` groups already synced &
    /// marked resident on this compute encoder, mapped to extra barrier scope
    /// bits (`SCOPE_TEXTURES` if a typed-buffer UAV was seen).
    table_groups_seen: std::collections::HashMap<(usize, u8, u64), u8, super::pipeline::FxBuild>,
    /// Extra write scope bits from the last `bind` on this compute pass
    /// (preserved across `bind_same` hits).
    last_extra_scope: u8,
}

/// `XH_GPU_BIND_SAME=1` (off by default: runs tf0-tf2 found 450 hits in
/// 8.6 million calls): with [`state_filter`], a call of the program the stage's last
/// call ran, with the same heaps and the same root arguments, on the same
/// encoder, binds nothing: its tables, residency names and argument bytes
/// are those the encoder holds already (no other code sets the argument
/// buffer's index; the title cannot change descriptors mid-submission).
fn bind_same() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_BIND_SAME").is_ok_and(|v| v.trim() == "1"))
}

/// `XH_GPU_BIND_ARGS_MEMO=0`: the argument step looks everything up per
/// call (as before). On (the default): per command buffer, the empty-BVH
/// null slot (a backward search of the whole view heap) is kept and
/// checked with one read, a table's buffer address is kept by handle, and
/// a written root view is noted for fault reports once.
fn bind_args_memo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_BIND_ARGS_MEMO").map_or(true, |v| v.trim() != "0"))
}

/// `XH_GPU_HEAP_SYNC_PER=frame`: a view heap's whole-heap buffer sync
/// (`sync_buffers`, before the first program in a command buffer that
/// picks from the heap) runs once a frame per heap and later command
/// buffers of the frame reuse its answer and residency set. Default
/// (`buffer`): once per command buffer, as before. shortcut: without a
/// heap generation from the title's descriptor writes, entries the title
/// writes later in the frame are not seen by heap-picking programs until
/// the next frame, and a buffer remapped mid-frame stays the old one.
pub(super) fn heap_sync_per_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_SYNC_PER").is_ok_and(|v| v.trim() == "frame"))
}

/// `XH_GPU_STATE_FILTER=0`: every draw and dispatch sets all of its encoder
/// state again (as before); by default a setter whose value the encoder
/// already has from the call before is left out. (Metal keeps an encoder's
/// state from call to call; the encoder retains what is bound to it, so an
/// address compared here cannot be another object's while it is open.)
fn state_filter() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_STATE_FILTER").map_or(true, |v| v.trim() != "0"))
}

/// The address of an object, as a key.
fn addr<T: ?Sized>(object: &T) -> usize {
    (object as *const T).cast::<u8>() as usize
}

/// Which buffer table of an encoder a stage binds on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Table {
    Vertex,
    Fragment,
    Mesh,
    Compute,
}

/// An encoder a stage's buffers are set on.
enum Encoder<'a> {
    Render(&'a ProtocolObject<dyn MTLRenderCommandEncoder>),
    Compute(&'a ProtocolObject<dyn MTLComputeCommandEncoder>),
}

impl Encoder<'_> {
    fn buffer(
        &self,
        table: Table,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        offset: usize,
        index: usize,
    ) {
        // SAFETY: a live buffer, an offset inside it and an index below
        // Metal's 31.
        unsafe {
            match (self, table) {
                (Encoder::Render(e), Table::Vertex) => {
                    e.setVertexBuffer_offset_atIndex(Some(buffer), offset, index)
                }
                (Encoder::Render(e), Table::Fragment) => {
                    e.setFragmentBuffer_offset_atIndex(Some(buffer), offset, index)
                }
                (Encoder::Render(e), _) => {
                    e.setMeshBuffer_offset_atIndex(Some(buffer), offset, index)
                }
                (Encoder::Compute(e), _) => e.setBuffer_offset_atIndex(Some(buffer), offset, index),
            }
        }
    }

    /// The encoder object's address (what tells one encoder from the next while it lives).
    fn address(&self) -> usize {
        match self {
            Encoder::Render(e) => {
                std::ptr::from_ref::<ProtocolObject<dyn MTLRenderCommandEncoder>>(e).cast::<()>()
                    as usize
            }
            Encoder::Compute(e) => {
                std::ptr::from_ref::<ProtocolObject<dyn MTLComputeCommandEncoder>>(e).cast::<()>()
                    as usize
            }
        }
    }

    fn resident(&self, table: Table, resource: &ProtocolObject<dyn MTLResource>, writes: bool) {
        let usage = if writes {
            MTLResourceUsage::Read | MTLResourceUsage::Write
        } else {
            MTLResourceUsage::Read
        };
        match self {
            Encoder::Render(e) => {
                let stages = match table {
                    Table::Vertex => MTLRenderStages::Vertex,
                    Table::Fragment => MTLRenderStages::Fragment,
                    _ => MTLRenderStages::Mesh,
                };
                e.useResource_usage_stages(resource, usage, stages);
            }
            Encoder::Compute(e) => e.useResource_usage(resource, usage),
        }
    }
}

/// Stage 3 of direct bind: whether all a bind does for a view with this use is name what it
/// reads for the encoder, once (`direct::settle_named`): a view that is only read, or one
/// not made. Not a view that is written (each bind of it widens the barrier it needs) and
/// not a depth plane's twin (each bind notes it).
fn named_once(used: Option<&Use>) -> bool {
    matches!(
        used,
        None | Some(
            Use::Texture(_, false)
                | Use::ArenaTyped(_, false)
                | Use::Typed(_, _, false)
                | Use::Buffer(_, false)
                | Use::ArenaBuffer
                | Use::ResidentTexture
        )
    )
}

/// What a hand-written kernel that picks views by their index in the title's view heap is
/// given for the heap ([`Run::native_heap`]): the host's copy of it (24 bytes a slot), or,
/// in stage 3 of direct bind, the root block through which the kernel reads the title's own
/// records; the side buffer of stride words; and the heap's count of slots.
pub(super) struct NativeHeap {
    pub(super) buffer: super::Buffer,
    pub(super) strides: Option<super::Buffer>,
    count: u32,
}

impl NativeHeap {
    pub(super) fn count(&self) -> u32 {
        self.count
    }
}

/// What a view heap's entries point at, ready to be named to an encoder
/// in one call per kind of use.
pub(super) struct Named {
    _kept: Vec<Use>,
    /// Buffers first: `read_buffers` of them.
    read: Vec<NonNull<ProtocolObject<dyn MTLResource>>>,
    read_buffers: usize,
    written: Vec<NonNull<ProtocolObject<dyn MTLResource>>>,
}

impl Named {
    fn of(mut uses: Vec<Use>) -> Named {
        let (mut read, mut written) = (Vec::new(), Vec::new());
        uses.sort_by_key(|used| matches!(used, Use::Texture(..) | Use::DepthTwinUav(..)));
        let read_buffers = uses
            .iter()
            .filter(|used| matches!(used, Use::Buffer(_, false)))
            .count();
        for used in &uses {
            let (resource, writes): (&ProtocolObject<dyn MTLResource>, bool) = match used {
                Use::Texture(texture, writes) | Use::ArenaTyped(texture, writes) => {
                    (ProtocolObject::from_ref(&*texture.0), *writes)
                }
                Use::DepthTwinUav(_, view) => (ProtocolObject::from_ref(&*view.0), true),
                Use::Buffer(buffer, writes) | Use::Typed(buffer, _, writes) => {
                    (ProtocolObject::from_ref(&*buffer.0), *writes)
                }
                Use::ArenaBuffer | Use::ResidentTexture => continue,
            };
            if writes { &mut written } else { &mut read }.push(NonNull::from(resource));
            if let Use::Typed(_, view, writes) = used {
                let resource: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*view.0);
                if *writes { &mut written } else { &mut read }.push(NonNull::from(resource));
            }
        }
        // (Typed views' textures follow their buffers: counted as buffers
        // only up to the first of them.)
        let read_buffers = read_buffers.min(read.len());
        Named {
            _kept: uses,
            read,
            read_buffers,
            written,
        }
    }

    /// `buffers_only`: the textures are left out (the wireframe view's
    /// render passes: no pixel stage of the title's runs in them, and the
    /// title's vertex and mesh stages read buffers; one that samples a
    /// texture it picked from the heap would fault, and be counted).
    fn name(&self, encoder: &Encoder<'_>, buffers_only: bool) {
        let read = if buffers_only {
            &self.read[..self.read_buffers]
        } else {
            &self.read[..]
        };
        for (resources, usage) in [
            (read, MTLResourceUsage::Read),
            (
                &self.written[..],
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            ),
        ] {
            let Some(first) = NonNull::new(resources.as_ptr().cast_mut()) else {
                continue;
            };
            if resources.is_empty() {
                continue;
            }
            // SAFETY: `resources` holds that many live resources (kept in
            // `_kept` for as long as this is).
            unsafe {
                match encoder {
                    Encoder::Render(e) => e.useResources_count_usage_stages(
                        first,
                        resources.len(),
                        usage,
                        MTLRenderStages::Vertex | MTLRenderStages::Fragment | MTLRenderStages::Mesh,
                    ),
                    Encoder::Compute(e) => {
                        e.useResources_count_usage(first, resources.len(), usage)
                    }
                }
            }
        }
    }
}

/// Why a call that has a host pipeline was not encoded.
type Skip = &'static str;

/// Depth-stencil states by what they are made from.
type DepthKey = (bool, bool, u32, bool, u8, u8, [u32; 8]);
struct DepthStates(
    HashMap<
        DepthKey,
        Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
        super::pipeline::FxBuild,
    >,
);
// SAFETY: depth-stencil states are immutable and free-threaded.
unsafe impl Send for DepthStates {}
static DEPTH_STATES: Mutex<Option<DepthStates>> = Mutex::new(None);
thread_local! {
    /// The depth-stencil state the last draw on this thread took
    /// (`stats::call_memo`): states are made once per key and kept.
    static LAST_DEPTH: std::cell::RefCell<Option<(DepthKey, Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>)>> = const { std::cell::RefCell::new(None) };
}

fn stencil_operation(d3d: u32) -> MTLStencilOperation {
    match d3d {
        2 => MTLStencilOperation::Zero,
        3 => MTLStencilOperation::Replace,
        4 => MTLStencilOperation::IncrementClamp,
        5 => MTLStencilOperation::DecrementClamp,
        6 => MTLStencilOperation::Invert,
        7 => MTLStencilOperation::IncrementWrap,
        8 => MTLStencilOperation::DecrementWrap,
        _ => MTLStencilOperation::Keep,
    }
}

/// `XH_GPU_DEPTH_EQUAL`: what an EQUAL depth test becomes (D3D numbers:
/// 7 GREATER_EQUAL, 4 LESS_EQUAL, 8 ALWAYS); `None`: EQUAL.
fn equal_as() -> Option<u32> {
    static AS: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *AS.get_or_init(|| match std::env::var("XH_GPU_DEPTH_EQUAL").as_deref() {
        Ok("ge") => Some(7),
        Ok("le") => Some(4),
        Ok("always") => Some(8),
        Ok("nowrite") => Some(0),
        _ => None,
    })
}

/// `XH_GPU_CONSERVATIVE=<k>` (4; 1 or 0: off, the draw once as before): a draw without render
/// targets whose pipeline asks for conservative rasterisation (`ConservativeRaster` in its
/// rasteriser state: the title's light and fog volume proxies, which mark the screen tiles a
/// volume touches and are drawn to a grid of 40 x 23 pixels, one a tile) is made `k * k` times,
/// shifted by parts of a pixel. Metal has no conservative rasterisation; drawn once, a volume marks only the tiles
/// whose centre it covers, and a light that covers no centre lights nothing.
/// shortcut: `k * k` points of a pixel, not all of it: a sliver between the points is missed.
pub(super) fn conservative_grid() -> u32 {
    static K: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("XH_GPU_CONSERVATIVE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4)
            .min(16)
    })
}

/// `XH_GPU_CONSERVATIVE_MSAA=1` (off by default; only with `XH_GPU_CONSERVATIVE` at 4): the
/// shifted draws of `ps_light_proxy_conservative` 5ad3a82b1c3cc63a are made 4 times, not 16,
/// into a pass of 4 samples at programmable positions, which test the same 16 points of a
/// pixel. `k = 4` tests the points `c - (dx, dy)`, `dx, dy` in {-3/8, -1/8, 1/8, 3/8}, `c` the
/// pixel centre. Here: samples at `c + (sx, sy)`, `sx, sy` in {-1/8, +1/8} (positions 6/16 and
/// 10/16 of a pixel, on Metal's 1/16 grid), and the viewport shifted by `(dx, dy)` in
/// {-1/4, +1/4}: the points `c + s - d` are the same 16. A pixel is shaded once a draw when
/// any of its samples is covered (the pixel program reads only the pixel centre `[[position]]`
/// and a flat input, no sample index, no sample mask, no centroid). A comma list of pixel
/// program hashes in place of `1` names others (unchecked: they must not shade per sample).
/// The device without programmable sample positions: the 16 draws, one log line.
pub(super) fn conservative_msaa(pixel: &str) -> bool {
    static ON: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let on = ON.get_or_init(|| match std::env::var("XH_GPU_CONSERVATIVE_MSAA") {
        Ok(v) if v.trim() == "1" => vec!["5ad3a82b1c3cc63a".to_owned()],
        Ok(v) if !v.trim().is_empty() && v.trim() != "0" => v
            .split(',')
            .map(|h| h.trim().to_owned())
            .filter(|h| !h.is_empty())
            .collect(),
        _ => Vec::new(),
    });
    on.iter().any(|h| h == pixel)
}

/// `XH_GPU_CONSERVATIVE_MSAA=all`: which pixel programs take the 4 samples (`msaa_all.rs`).
#[path = "msaa_all.rs"]
pub(super) mod msaa_all;

/// The 4 sample positions of `conservative_msaa` (pixel coordinates, top-left origin; each a
/// multiple of 1/16, so Metal keeps them exactly).
pub(super) const CONSERVATIVE_MSAA_SAMPLES: [(f32, f32); 4] = [
    (0.375, 0.375),
    (0.625, 0.375),
    (0.375, 0.625),
    (0.625, 0.625),
];

/// Draws made so (for the log).
pub(super) static CONSERVATIVE_DRAWS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// `XH_GPU_CONCURRENT=<hash>,...` (off by default): compute programs whose
/// plain dispatches may run at the same time as each other (and as other
/// dispatches of the listed programs after them, until a dispatch of another
/// program: that one waits for all of them). For programs run once per
/// object over data of their own: the ped skinning programs
/// (`512416d975ace48b` is 190 dispatches of 5 to 17 groups of 32 threads a
/// frame, 7.6 ms of GPU time measured one by one; consecutive in the title's
/// order, 136 in a row in the dumped frame). Metal's default compute pass is
/// serial: each dispatch finishes before the next begins.
/// `XH_GPU_CONCURRENT=barriers`: every compute pass is a concurrent one,
/// ordered only at the title's barriers (`Op::Barrier`), as D3D12 orders
/// dispatches; the host's own kernels in a pass get a barrier after them.
/// `XH_GPU_CONCURRENT=same`: the same, but dispatches overlap only while
/// they are of one program: a dispatch of another program waits for all
/// before it (a barrier), as if the title had put one there. The
/// conservative form (runs tj2, tj3 faulted with `barriers`).
/// Either way, the encoders after a concurrent pass wait for it (a fence).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Concurrency {
    Listed,
    Barriers,
    Same,
}

pub(super) fn concurrent_mode() -> Concurrency {
    static ON: std::sync::OnceLock<Concurrency> = std::sync::OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("XH_GPU_CONCURRENT").as_deref().map(str::trim) {
            Ok("0" | "off" | "none") => Concurrency::Listed,
            Ok("barriers") => Concurrency::Barriers,
            Ok("same") => Concurrency::Same,
            Ok(v) if !v.is_empty() => Concurrency::Listed,
            _ => Concurrency::Same,
        },
    )
}

pub(super) fn all_concurrent() -> bool {
    concurrent_mode() != Concurrency::Listed
}

fn concurrent_program(hash: &str) -> bool {
    if all_concurrent() {
        return true;
    }
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let raw = std::env::var("XH_GPU_CONCURRENT").unwrap_or_default();
        let trimmed = raw.trim();
        if matches!(trimmed, "" | "0" | "off" | "none") {
            return Vec::new();
        }
        trimmed
            .split(',')
            .map(|h| h.trim().to_owned())
            .filter(|h| !h.is_empty())
            .collect()
    })
    .iter()
    .any(|l| l == hash)
}

/// The depth-stencil state of a pipeline in a pass with or without a depth
/// and a stencil attachment.
fn depth_state(
    host: &Host,
    g: &Graphics,
    depth: bool,
    stencil: bool,
) -> Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
    depth_state_for(host, g, depth, stencil, false)
}

/// `XH_GPU_SKIP_CASCADES=<list>` (off by default): the sun's cascades whose
/// draws are not made (`0,3`: the nearest and the farthest). The title draws
/// its four cascades into one 1280x5120 depth image, each in its own 1280x1280
/// viewport (a run of the dumped frame, rd3: 413, 786, 634 and 65 draws of
/// 1,898 in two frames); a cascade left out stays at its cleared depth, so
/// the shadow mask programs find nothing there to shadow with. A far cascade
/// costs the encoding thread about as much as a near one (a draw is some 20 us
/// there) and matters little in an interior.
fn skipped_cascades() -> u32 {
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        std::env::var("XH_GPU_SKIP_CASCADES")
            .unwrap_or_default()
            .split(',')
            .filter_map(|n| n.trim().parse::<u32>().ok())
            .filter(|&n| n < 4)
            .fold(0, |mask, n| mask | 1 << n)
    })
}

/// `XH_GPU_CLASS_PLANE=always` (off by default): an EQUAL depth test that
/// writes no depth, against a depth target in the console's 16-bit
/// depth-stencil format (DXGI 118-120, `Depth32Float_Stencil8` on the
/// host), passes everywhere. The title's tiled lighting (`VS_TiledLighting`
/// + `TL_PS_*`, `PS_SSSResolve`) draws each material class at depth
/// `class / 65535` with EQUAL against such a texture, whose depth plane
/// `CS_GenerateMaterialMasks` writes as unordered access; on Metal that
/// unordered access view is null (`heaps.rs`, `unordered_view`: colour
/// textures only), so the plane never holds the classes and every tiled
/// lighting draw fails its depth test (runs g1, gm1, k3: the lit target is
/// the same before and after the whole TL pass). With the switch each class
/// lights every pixel of the tiles its vertex program keeps (tiles without
/// the class are culled there from the title's per-tile class mask): right
/// in tiles of one class, wrong where classes share a tile. A stand-in until
/// the plane gets a colour twin drawn into it, as the Windows path does
/// (`resource.rs`, `Twin`, `HostList::pass_plane`).
fn class_plane_always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_CLASS_PLANE").is_ok_and(|v| v.trim() == "always"))
}

/// As [`depth_state`]; `class_plane`: the depth target is a 16-bit
/// depth-stencil texture of the console's (see [`class_plane_always`]).
fn depth_state_for(
    host: &Host,
    g: &Graphics,
    depth: bool,
    stencil: bool,
    class_plane: bool,
) -> Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
    let test = depth && g.depth_enable;
    let stencil = stencil && g.stencil_enable;
    let face = |f: &StencilFace| [f.fail, f.depth_fail, f.pass, f.func];
    let faces: [u32; 8] = if stencil {
        let (f, b) = (face(&g.front), face(&g.back));
        [f[0], f[1], f[2], f[3], b[0], b[1], b[2], b[3]]
    } else {
        [0; 8]
    };
    // `XH_GPU_DEPTH_EQUAL=ge|le|always`: an EQUAL depth test (a pass over
    // the depth a pre-pass wrote) as that instead. The console gives both
    // passes bit-identical positions; translated vertex programs compiled
    // apart by Metal need not, and EQUAL then fails almost everywhere.
    // (`=nowrite`: every test of a draw that does not write depth passes.)
    let func = match (g.depth_func, equal_as()) {
        (_, Some(0)) if !g.depth_write => 8,
        (_, Some(0)) => g.depth_func,
        (3, Some(f)) => f,
        (3, None) if class_plane && !g.depth_write && class_plane_always() => 8,
        (f, _) => f,
    };
    let key: DepthKey = (
        test,
        test && g.depth_write,
        if test { func } else { 8 },
        stencil,
        g.stencil_read_mask,
        g.stencil_write_mask,
        faces,
    );
    let memo = stats::call_memo();
    if memo
        && let Some(state) = LAST_DEPTH.with_borrow(|last| {
            last.as_ref()
                .filter(|(k, _)| *k == key)
                .map(|(_, s)| s.clone())
        })
    {
        return state;
    }
    let mut states = DEPTH_STATES.lock().unwrap_or_else(|e| e.into_inner());
    let state = states
        .get_or_insert_with(|| DepthStates(HashMap::default()))
        .0
        .entry(key)
        .or_insert_with(|| {
            let d = MTLDepthStencilDescriptor::new();
            d.setDepthCompareFunction(if test {
                super::sampler::compare(func)
            } else {
                MTLCompareFunction::Always
            });
            d.setDepthWriteEnabled(test && g.depth_write);
            if stencil {
                let side = |f: &StencilFace| {
                    let s = MTLStencilDescriptor::new();
                    s.setStencilCompareFunction(super::sampler::compare(f.func));
                    s.setStencilFailureOperation(stencil_operation(f.fail));
                    s.setDepthFailureOperation(stencil_operation(f.depth_fail));
                    s.setDepthStencilPassOperation(stencil_operation(f.pass));
                    s.setReadMask(u32::from(g.stencil_read_mask));
                    s.setWriteMask(u32::from(g.stencil_write_mask));
                    s
                };
                d.setFrontFaceStencil(Some(&side(&g.front)));
                d.setBackFaceStencil(Some(&side(&g.back)));
            }
            host.device.newDepthStencilStateWithDescriptor(&d)
        })
        .clone();
    if memo {
        LAST_DEPTH.with_borrow_mut(|last| *last = Some((key, state.clone())));
    }
    state
}

/// `XH_GPU_HEAP_SYNC_TEST=1`: every stage is treated as one that picks
/// buffers from the whole view heap, so that the whole-heap pass runs (and
/// is timed) on the title's real heap in frames whose shaders do not need
/// it. A debugging aid.
/// `XH_GPU_BIND_MEMO=0`: every call looks at every table entry it reads
/// in the heap mirror again (a lock, the title's record read, the kept
/// texture's upload check), as before. On (the default): an entry is
/// looked at once per command buffer, and later calls reuse the answer.
/// Off by itself in frames with `XH_GPU_FLOW` or a dump, which want every
/// look.
fn bind_memo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_BIND_MEMO").map_or(true, |v| v.trim() != "0"))
}

pub(super) type BindMemoMap = std::collections::HashMap<
    (usize, u32),
    (u64, u64, Option<heaps::Use>),
    super::pipeline::FxBuild,
>;

struct FrameBindMemo {
    frame: u32,
    kept_gen: u64,
    map: BindMemoMap,
}

static FRAME_BIND_MEMO: std::sync::Mutex<Option<FrameBindMemo>> = std::sync::Mutex::new(None);

pub(super) fn take_bind_memo(frame: u32) -> (BindMemoMap, u64) {
    let kept_gen = super::buffers::kept_generation();
    let mut guard = FRAME_BIND_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(mut saved) = guard.take() {
        if saved.frame != frame || saved.kept_gen != kept_gen {
            saved.map.clear();
        }
        return (saved.map, kept_gen);
    }
    (BindMemoMap::default(), kept_gen)
}

pub(super) fn return_bind_memo(frame: u32, kept_gen: u64, mut map: BindMemoMap) {
    let cur_kept = super::buffers::kept_generation();
    if kept_gen != cur_kept {
        map.clear();
    }
    let mut guard = FRAME_BIND_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(FrameBindMemo {
        frame,
        kept_gen: cur_kept,
        map,
    });
}

/// Nested timers of the binding path ("Metal binding split" line): ns and
/// count per named statement group; `args_other` and `heap_other` are each
/// step's total less its named parts.
pub(super) mod split {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub(crate) const NAMES: &[&str] = &[
        "args_total",
        "args_setup",
        "ud_constants",
        "ud_table",
        "ud_threads",
        "ud_membase",
        "ud_viewbias",
        "ud_rootaddr",
        "ud_viewaddr",
        "ud_unsupported",
        "rv_strides",
        "rv_memory",
        "rv_faults",
        "rv_root_memory",
        "rv_root_note",
        "rv_root_name",
        "rv_null",
        "samplers",
        "args_loop_rest",
        "heap_total",
        "heap_reuse_check",
        "heap_sync_buffers",
        "heap_after_sync",
        "heap_residency_current",
        "heap_name",
        "bind_draw",
        "bind_dispatch",
        "root_cache_hit",
        "root_slow",
        "root_slow_buffer_end",
        "root_slow_in_place",
        "root_slow_window",
        "root_slow_copy",
        "heap_sync_skipped",
        "root_window_kept",
        "root_window_query",
        "root_window_wrap",
        "root_window_wraps_made",
        "pick_exact",
        "pick_unknown",
        "pick_null",
        "pick_checked",
        "pick_check_wrong",
    ];
    pub(crate) const ARGS_TOTAL: usize = 0;
    pub(crate) const ARGS_SETUP: usize = 1;
    pub(crate) const UD: usize = 2;
    pub(crate) const RV: usize = 10;
    pub(crate) const SAMPLERS: usize = 17;
    pub(crate) const ARGS_LOOP_REST: usize = 18;
    pub(crate) const HEAP_TOTAL: usize = 19;
    pub(crate) const HEAP_REUSE: usize = 20;
    pub(crate) const HEAP_SYNC: usize = 21;
    pub(crate) const HEAP_AFTER: usize = 22;
    pub(crate) const HEAP_CURRENT: usize = 23;
    pub(crate) const HEAP_NAME: usize = 24;
    pub(crate) const BIND_DRAW: usize = 25;
    pub(crate) const BIND_DISPATCH: usize = 26;
    pub(crate) const ROOT_HIT: usize = 27;
    pub(crate) const ROOT_SLOW: usize = 28;
    pub(crate) const ROOT_SLOW_END: usize = 29;
    pub(crate) const ROOT_SLOW_IN_PLACE: usize = 30;
    pub(crate) const ROOT_SLOW_WINDOW: usize = 31;
    pub(crate) const ROOT_SLOW_COPY: usize = 32;
    pub(crate) const HEAP_SKIPPED: usize = 33;
    pub(crate) const WINDOW_KEPT: usize = 34;
    pub(crate) const WINDOW_QUERY: usize = 35;
    pub(crate) const WINDOW_WRAP: usize = 36;
    pub(crate) const WINDOW_WRAPS_MADE: usize = 37;
    pub(crate) const PICK_EXACT: usize = 38;
    pub(crate) const PICK_UNKNOWN: usize = 39;
    pub(crate) const PICK_NULL: usize = 40;
    pub(crate) const PICK_CHECKED: usize = 41;
    pub(crate) const PICK_CHECK_WRONG: usize = 42;
    const K: usize = 43;
    static NS: [AtomicU64; K] = [const { AtomicU64::new(0) }; K];
    static N: [AtomicU64; K] = [const { AtomicU64::new(0) }; K];
    /// Slots the whole-heap syncs found changed (`heap_scan_changed` across
    /// the call), and the syncs.
    pub(crate) static SYNC_CHANGED: AtomicU64 = AtomicU64::new(0);

    /// `XH_GPU_BIND_SPLIT=1` (off by default): fine-grained per-dword / per-program
    /// binding timers (`~40 Instant::now()` calls + `PROGRAMS` mutex lock per draw).
    #[inline]
    pub(crate) fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("XH_GPU_BIND_SPLIT").is_ok_and(|v| v.trim() == "1"))
    }

    #[inline]
    pub(crate) fn now() -> Option<std::time::Instant> {
        enabled().then(std::time::Instant::now)
    }

    #[inline]
    pub(crate) fn add(i: usize, since: std::time::Instant) {
        if !enabled() {
            return;
        }
        NS[i].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
        N[i].fetch_add(1, Relaxed);
    }

    #[inline]
    pub(crate) fn add_opt(i: usize, since: Option<std::time::Instant>) {
        if let Some(since) = since {
            NS[i].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
            N[i].fetch_add(1, Relaxed);
        }
    }

    #[inline]
    pub(crate) fn add_ns(i: usize, ns: u64) {
        if !enabled() {
            return;
        }
        NS[i].fetch_add(ns, Relaxed);
        N[i].fetch_add(1, Relaxed);
    }

    /// Per program (by hash), binding ns and calls: the ten largest are
    /// said with the split line.
    static PROGRAMS: std::sync::Mutex<
        Option<
            std::collections::HashMap<
                usize,
                (String, bool, u64, u64),
                super::super::pipeline::FxBuild,
            >,
        >,
    > = std::sync::Mutex::new(None);

    #[inline]
    pub(crate) fn program(key: usize, hash: &str, compute: bool, ns: u64) {
        if !enabled() {
            return;
        }
        let mut all = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
        let e = all
            .get_or_insert_with(Default::default)
            .entry(key)
            .or_insert_with(|| (hash.to_owned(), compute, 0, 0));
        e.2 += ns;
        e.3 += 1;
    }

    /// The split line (totals of the run, ms with three decimals left off:
    /// `_us` is microseconds) and the ten programs with the most binding.
    pub(crate) fn line() {
        let ns = |i: usize| NS[i].load(Relaxed);
        let mut out = String::new();
        for (i, name) in NAMES.iter().enumerate() {
            out += &format!(
                "{name}_us={} {name}_n={} ",
                ns(i) / 1000,
                N[i].load(Relaxed)
            );
        }
        let named: u64 = (ARGS_SETUP..=ARGS_LOOP_REST).map(ns).sum();
        out += &format!(
            "args_other_us={} ",
            ns(ARGS_TOTAL).saturating_sub(named) / 1000
        );
        let named: u64 = (HEAP_REUSE..=HEAP_NAME).map(ns).sum();
        out += &format!(
            "heap_other_us={} sync_changed_slots={}",
            ns(HEAP_TOTAL).saturating_sub(named) / 1000,
            SYNC_CHANGED.load(Relaxed)
        );
        {
            use super::super::heaps::{
                SYNC_CHECK_WRONG, SYNC_CHECKED, SYNC_PIECES_FAST, SYNC_PIECES_SLOW,
            };
            out += &super::super::readable::counters();
            {
                use super::super::heaps::{
                    PIECES_CHECK_WRONG, PIECES_CHECKED, PIECES_JOINED, PIECES_LOOKED,
                    PIECES_STAMP_SYNCS, PIECES_WALKS,
                };
                out += &format!(
                    " heap_pieces_walks={} heap_pieces_looked={} heap_pieces_stamp_syncs={} heap_pieces_joined={} heap_pieces_checked={} heap_pieces_check_wrong={}",
                    PIECES_WALKS.load(Relaxed),
                    PIECES_LOOKED.load(Relaxed),
                    PIECES_STAMP_SYNCS.load(Relaxed),
                    PIECES_JOINED.load(Relaxed),
                    PIECES_CHECKED.load(Relaxed),
                    PIECES_CHECK_WRONG.load(Relaxed)
                );
            }
            out += &format!(
                " heap_pieces_fast={} heap_pieces_slow={} heap_sync_checked={} heap_sync_check_wrong={}",
                SYNC_PIECES_FAST.load(Relaxed),
                SYNC_PIECES_SLOW.load(Relaxed),
                SYNC_CHECKED.load(Relaxed),
                SYNC_CHECK_WRONG.load(Relaxed)
            );
        }
        tracing::info!("Metal binding split (totals of the run so far) {out}");
        let all = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(all) = all.as_ref() {
            let mut top: Vec<_> = all.values().collect();
            top.sort_by(|a, b| b.2.cmp(&a.2));
            let total: u64 = all.values().map(|p| p.2).sum();
            let list: Vec<String> = top
                .iter()
                .take(10)
                .map(|(hash, compute, ns, n)| {
                    format!(
                        "{}:{hash}:{}us:{}calls",
                        if *compute { "cs" } else { "draw" },
                        ns / 1000,
                        n
                    )
                })
                .collect();
            tracing::info!(
                "Metal binding top programs (totals) programs={} binding_us={} top={}",
                all.len(),
                total / 1000,
                list.join(",")
            );
        }
    }
}

/// `XH_GPU_ROOT_CACHE=0`: a title root view's memory is looked up per
/// command buffer as before (`root_memory_now`: the buffer resource's end
/// under a lock, then the wrapped ranges, the kept buffers or a new no-copy
/// buffer, 22.7 us a call in run tl2). On (the default): the no-copy buffer
/// found for a buffer resource (by its end, which names it while it lives)
/// is kept on the encoding thread for the frame, while no kept buffer is let
/// go over a replaced mapping (`buffers::kept_generation`); a root view is
/// then that buffer and an offset. shortcut: without the memory service's
/// reports (`buffers::listening` false) a mapping replaced mid-frame under
/// the same buffer resource is seen from the next frame.
fn root_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_ROOT_CACHE").map_or(true, |v| v.trim() != "0"))
}

/// `XH_GPU_HEAP_SYNC_SKIP=0`: a whole-heap sync in every command buffer
/// that needs one, as before. On (the default): a sync made earlier in the
/// frame on this thread is reused while the heap mirror says nothing
/// changed since it (`Mirror::changed_since_sync`, arm-unified's write
/// watch; it answers "changed" whenever it cannot know) and no kept buffer
/// was let go.
fn heap_sync_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_SYNC_SKIP").map_or(true, |v| v.trim() != "0"))
}

type ResidencySet = Retained<ProtocolObject<dyn objc2_metal::MTLResidencySet>>;

/// A whole-heap sync kept for later submissions of the frame: frame, kept
/// generation, what it named, its residency set.
pub(super) type KeptSync = (u32, u64, Named, Option<ResidencySet>);

/// Whole-heap syncs by view heap, shared by the threads that run
/// submissions (`XH_GPU_ASYNC=1` runs them on "xh-gpu-held" and on others:
/// kept per thread, run uf1 reused none).
struct Syncs(Option<HashMap<usize, KeptSync, super::pipeline::FxBuild>>);
// SAFETY: Metal buffers, textures and residency sets may be used from any
// thread; `Named`'s pointers are into objects its `Use`s keep alive; the
// map is only reached under the mutex.
unsafe impl Send for Syncs {}
static SYNCS: Mutex<Syncs> = Mutex::new(Syncs(None));

thread_local! {
    /// [`root_cache`]: (frame, kept generation) and, by buffer resource end,
    /// the no-copy buffer over it (its start, its end).
    static ROOTS: std::cell::RefCell<((u32, u64), HashMap<usize, (usize, usize, Buffer, bool), super::pipeline::FxBuild>)> = Default::default();
    /// Stretches of title memory the kernel said are mapped, for this frame
    /// and kept generation (`root_memory_now`).
    static WINDOWS: std::cell::RefCell<((u32, u64), Vec<(usize, usize)>)> = const { std::cell::RefCell::new(((0, 0), Vec::new())) };
}

fn root_windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_ROOT_WINDOWS").map_or(true, |v| v.trim() != "0"))
}

/// At a submission's end: its whole-heap syncs, for later ones of the frame.
pub(super) fn keep_syncs(frame: u32, synced: Vec<(usize, Named, Option<ResidencySet>)>) {
    if !(heap_sync_per_frame() || heap_sync_skip() || super::direct::stage3()) {
        return;
    }
    let generation = super::buffers::kept_generation();
    let mut s = SYNCS.lock().unwrap_or_else(|e| e.into_inner());
    let s = s.0.get_or_insert_with(Default::default);
    s.retain(|_, k| k.0 == frame);
    for (key, named, set) in synced {
        s.insert(key, (frame, generation, named, set));
    }
}

/// `XH_GPU_HEAP_PICKS_EXACT=0`: a program that picks from the heap makes
/// the whole heap current (`sync_buffers`) whatever its picks. On (the
/// default): a program whose every pick's index the CPU knows at the call
/// (`MetalShader::cpu_picks`) makes exactly those slots current, through
/// the same per-slot path a table uses, and no whole-heap sync.
fn heap_picks_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_PICKS_EXACT").map_or(true, |v| v.trim() != "0"))
}

/// `XH_GPU_HEAP_SYNC_CHECK=1`: each exact pick is compared with what the
/// whole-heap pass makes of the same slot right after.
fn heap_sync_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_SYNC_CHECK").is_ok_and(|v| v.trim() == "1"))
}

/// The heap slot a pick reads at this call: the heap byte is the pick's
/// offset plus its index shifted, the index read where the analysis found
/// it (a root constant; a constant buffer's field in title memory, through
/// the table entry that views it). `None`: not readable now.
pub(super) fn pick_slot(
    pick: &victory_shader::resource::HeapPick,
    root: &RootArguments,
    mirror: &Mirror,
    range: &mut PickRange,
) -> Option<u32> {
    use victory_shader::resource::PickIndex;
    let value = match &pick.index {
        PickIndex::Fixed => 0,
        &PickIndex::RootConstant { slot, dword } => match root.0.get(usize::from(slot)) {
            Some(RootArgument::Constants(words)) => *words.get(dword as usize)?,
            _ => return None,
        },
        PickIndex::Computed(value) => cpu_dword(value, root, range)?,
        &PickIndex::TableConstantBuffer {
            table: slot,
            entry,
            field,
        } => {
            let handle = table(root, slot)? + u64::from(entry);
            let (at, len) = heaps::buffer_range(handle)?;
            if u64::from(field) + 4 > len || at == 0 {
                return None;
            }
            // SAFETY: title memory a constant buffer view the title made
            // covers (`len` bytes from `at`), which the GPU reads too.
            unsafe { ((at + u64::from(field)) as *const u32).read_unaligned() }
        }
        PickIndex::Gpu => return None,
    };
    let byte = pick
        .offset
        .wrapping_add(value.wrapping_shl(u32::from(pick.shift)));
    mirror.index(mirror.start_handle() + u64::from(byte))
}

/// The buffer the picks of one call last read an index from: the table
/// entry that views it, where its bytes are, how many, and whether all of
/// them can be read (a material's picks all read one row of one table of
/// indices: looked up and asked about once a call).
pub(super) type PickRange = Option<((u8, u32), u64, u64, bool)>;

/// What `value` works out to at this call (`PickIndex::Computed`): root
/// constants as bound, dwords of title memory through the buffer views the
/// call's tables name. `None`: something it reads is not there now.
fn cpu_dword(
    value: &victory_shader::resource::CpuDword,
    root: &RootArguments,
    range: &mut PickRange,
) -> Option<u32> {
    use victory_shader::resource::CpuDword as D;
    Some(match value {
        D::Const(c) => *c,
        D::RootConstant { slot, dword } => match root.0.get(usize::from(*slot)) {
            Some(RootArgument::Constants(words)) => *words.get(*dword as usize)?,
            _ => return None,
        },
        D::TableBuffer {
            table: slot,
            entry,
            at,
        } => {
            let byte = u64::from(cpu_dword(at, root, range)?);
            let (base, len, whole) = match *range {
                Some((key, base, len, whole)) if key == (*slot, *entry) => (base, len, whole),
                _ => {
                    let (base, len) = heaps::buffer_range(table(root, *slot)? + u64::from(*entry))?;
                    use xenora_host::services::memory::vm::{VmReadable, readable_run};
                    let whole = base != 0 && len != 0 && usize::try_from(len).is_ok_and(|len| matches!(readable_run(base as usize, len), VmReadable::Readable { hi, .. } if hi >= base as usize + len));
                    *range = Some(((*slot, *entry), base, len, whole));
                    (base, len, whole)
                }
            };
            if base == 0 || byte + 4 > len {
                return None;
            }
            if whole {
                // SAFETY: every byte of the view (`len` from `base`) is
                // committed and readable title memory, asked just above.
                unsafe { ((base + byte) as *const u32).read_unaligned() }
            } else {
                let mut bytes = [0u8; 4];
                if !crate::null::read_into((base + byte) as *const u8, &mut bytes) {
                    return None;
                }
                u32::from_le_bytes(bytes)
            }
        }
        D::Add(a, b) => cpu_dword(a, root, range)?.wrapping_add(cpu_dword(b, root, range)?),
        D::Mul(a, b) => cpu_dword(a, root, range)?.wrapping_mul(cpu_dword(b, root, range)?),
        D::Or(a, b) => cpu_dword(a, root, range)? | cpu_dword(b, root, range)?,
        D::And(a, b) => cpu_dword(a, root, range)? & cpu_dword(b, root, range)?,
        D::Shl(a, n) => cpu_dword(a, root, range)?.wrapping_shl(u32::from(*n)),
        D::Shr(a, n) => cpu_dword(a, root, range)?.wrapping_shr(u32::from(*n)),
    })
}

fn heap_sync_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_HEAP_SYNC_TEST").is_ok_and(|v| v == "1"))
}

pub(super) fn table(root: &RootArguments, slot: u8) -> Option<u64> {
    match root.0.get(usize::from(slot)) {
        Some(RootArgument::Table(handle)) => Some(*handle),
        _ => None,
    }
}

/// Why a call of `shader` with these root arguments does not run: one of
/// its image atomics would store through a texture whose texels are
/// narrower than the bytes Metal's atomic addresses for each (the stores
/// pass the texture's memory and land in whatever lies behind it:
/// `atomic_textures`). Textures with unordered access in a narrow integer
/// format are made wide there; this is every other case (a typeless texture
/// seen as a narrow integer, a depth plane's twin, a narrow normalised or
/// float format), said once a program and format.
fn atomic_misfit(root: &RootArguments, shader: &MetalShader) -> Option<Skip> {
    use crate::descriptor::View;
    for site in &shader.atomic_sites {
        let Some(offset) = site.offset_dwords else {
            continue;
        };
        for u in shader.used.iter().filter(|u| {
            u.kind == ResourceType::Uav
                && u.root == RootType::Table
                && u.dwords == 8
                && u.table_offset_dwords == offset
        }) {
            let Some(View::Unordered(resource, _, desc)) = table(root, u.slot)
                .and_then(|t| crate::descriptor::view(t + u64::from(offset) * 4))
            else {
                continue;
            };
            let Some(texture) = super::textures::existing(resource as crate::object::This) else {
                continue;
            };
            let pixel = match super::plane::unordered(&texture, desc.as_ref()) {
                Some(twin) => objc2_metal::MTLTexture::pixelFormat(&*twin.0),
                None => super::format::of_view(desc.map_or(0, |d| d[0]), texture.format, false),
            };
            if super::atomic_textures::too_narrow(pixel, site.bytes) {
                static SAID: std::sync::Mutex<Vec<(String, usize)>> =
                    std::sync::Mutex::new(Vec::new());
                let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                if said.len() < 64 && !said.iter().any(|(h, f)| *h == shader.hash && *f == pixel.0)
                {
                    said.push((shader.hash.clone(), pixel.0));
                    tracing::warn!(hash = %shader.hash, register = u.lower_bound, texture = super::format::name(texture.dxgi), view = ?pixel, atomic_bytes = site.bytes, width = texture.width, height = texture.height, "an image atomic into a texture with narrower texels: the call is not run (its stores would pass the texture's memory; first of this program and format)");
                }
                return Some(
                    "an image atomic into a texture with narrower texels than Metal's atomics address",
                );
            }
        }
    }
    None
}

fn view(root: &RootArguments, slot: u8) -> Option<u64> {
    match root.0.get(usize::from(slot)) {
        Some(RootArgument::View(address)) => Some(*address),
        _ => None,
    }
}

/// The two heap mirrors of a draw: views, samplers.
struct Heaps {
    views: Option<std::sync::Arc<Mirror>>,
    samplers: Option<std::sync::Arc<Mirror>>,
}

impl Heaps {
    /// The byte offset of a table in the heap it lies in.
    fn offset(&self, handle: u64) -> u32 {
        let found = self
            .views
            .as_ref()
            .and_then(|m| m.offset(handle))
            .or_else(|| self.samplers.as_ref().and_then(|m| m.offset(handle)));
        found.unwrap_or_else(|| {
            stats::unsupported(
                "a descriptor table outside the bound heaps (its shader reads offset 0)",
            );
            0
        })
    }
}

impl Run<'_> {
    /// Null entries for a heap the title did not bind: the stage's heap
    /// pointers must name something.
    fn nothing(&mut self) -> Option<Buffer> {
        if self.nothing.is_none() {
            self.nothing = heaps::unbound(self.host);
        }
        self.nothing.clone()
    }

    /// Scratch memory of this list's, for bytes Metal's own copy
    /// (`setBytes`, at most 4 KiB) cannot take.
    fn scratch(&mut self, bytes: &[u8]) -> Option<Buffer> {
        let mut bytes = bytes.to_vec();
        // SAFETY: the bytes are copied by Metal at this call.
        let buffer = unsafe {
            self.host.device.newBufferWithBytes_length_options(
                NonNull::new(bytes.as_mut_ptr())?.cast(),
                bytes.len(),
                super::shared_buffer_options(),
            )
        }?;
        let buffer = Shared(buffer);
        self.scratch.push(buffer.clone());
        Some(buffer)
    }

    /// The title memory a root view names, for as far as a shader may read
    /// from it: to the end of the title buffer it lies in, else of a
    /// window of the memory after it.
    /// The empty-BVH null slot of the bound view heap
    /// ([`super::ambient::empty_bvh_null_slot`] searches the whole heap
    /// backwards); with [`bind_args_memo`] kept per command buffer and
    /// checked with one read of the kept slot.
    fn null_slot(&mut self, heaps: &Heaps) -> u32 {
        let host = self.host;
        let Some(mirror) = heaps.views.as_deref() else {
            return 0;
        };
        if !bind_args_memo() {
            return super::ambient::empty_bvh_null_slot(host, Some(mirror));
        }
        let key = mirror as *const heaps::Mirror as usize;
        if let Some(&slot) = self.bind_null_slot.get(&key)
            && let Some(nulls) = heaps::nulls(host)
            && (slot as usize) < mirror.count() as usize
        {
            // SAFETY: `slot` is below the mirror's count of three-word
            // entries in shared memory (read as the search reads them).
            let entry = unsafe {
                let p = mirror
                    .buffer
                    .contents()
                    .as_ptr()
                    .cast::<u64>()
                    .add(slot as usize * 3);
                [
                    p.read_volatile(),
                    p.add(1).read_volatile(),
                    p.add(2).read_volatile(),
                ]
            };
            if entry == nulls.view() {
                return slot;
            }
        }
        add(&C.bind_args_null_slot_searches, 1);
        let slot = super::ambient::empty_bvh_null_slot(host, Some(mirror));
        self.bind_null_slot.insert(key, slot);
        slot
    }

    /// Where the buffer a table entry views begins in the title's memory
    /// (0: not a buffer view); with [`bind_args_memo`] kept per command
    /// buffer by handle (descriptors hold still while the submission runs).
    fn view_address(&mut self, handle: u64) -> u64 {
        if !bind_args_memo() {
            return heaps::buffer_range(handle).map_or(0, |(at, _)| at);
        }
        *self
            .bind_view_address
            .entry(handle)
            .or_insert_with(|| heaps::buffer_range(handle).map_or(0, |(at, _)| at))
    }

    fn root_memory(&mut self, address: u64, writes: bool) -> Option<super::buffers::View> {
        if let Some(known) = self.roots.get(&(address, writes)) {
            return known.clone();
        }
        let at = address as usize;
        let cached = root_cache().then(|| {
            let t = split::now();
            let end = super::textures::buffer_end(at)?;
            let now = (self.frame, super::buffers::kept_generation());
            let hit = ROOTS.with(|r| {
                let mut r = r.borrow_mut();
                if r.0 != now {
                    *r = (now, HashMap::default());
                }
                r.1.get(&end)
                    .filter(|(start, stop, _, _)| *start <= at && end <= *stop)
                    .cloned()
            });
            match hit {
                Some((start, stop, buffer, arena_resident)) => {
                    self.views.hold_arena(start, stop, &buffer, arena_resident);
                    split::add_opt(split::ROOT_HIT, t);
                    Some(Ok(super::buffers::View {
                        buffer,
                        offset: at - start,
                        copy: false,
                        arena_resident,
                    }))
                }
                None => Some(Err(end)),
            }
        });
        if let Some(Some(Ok(view))) = cached {
            self.roots.insert((address, writes), Some(view.clone()));
            return Some(view);
        }
        let t = split::now();
        let found = self.root_memory_now(address, writes);
        split::add_opt(split::ROOT_SLOW, t);
        // (The buffer found for the whole resource, kept for the frame.)
        if let Some(Some(Err(end))) = cached
            && let Some(view) = &found
            && !view.copy
        {
            let start = at - view.offset;
            let stop = start + view.buffer.0.length();
            if end <= stop {
                ROOTS.with(|r| {
                    r.borrow_mut()
                        .1
                        .insert(end, (start, stop, view.buffer.clone(), view.arena_resident))
                });
            }
        }
        self.roots.insert((address, writes), found.clone());
        found
    }

    fn root_memory_now(&mut self, address: u64, writes: bool) -> Option<super::buffers::View> {
        const WINDOW: usize = 4 << 20;
        let at = address as usize;
        let host = self.host;
        // (In place only: how far the view reaches is this backend's
        // guess, and a copy of that written back would clear what the
        // title wrote there meanwhile.)
        let _ = writes;
        let t = split::now();
        let end = super::textures::buffer_end(at);
        split::add_opt(split::ROOT_SLOW_END, t);
        if let Some(end) = end {
            let t = split::now();
            let view = self.views.in_place(host, at, end - at);
            split::add_opt(split::ROOT_SLOW_IN_PLACE, t);
            if view.is_some() {
                return view;
            }
        }
        // Persistent slab arena (`XH_MEM_ARENA=1`): serves VM-managed root
        // views directly from `vm.rs` + disjoint slabs with zero `mach_vm_region` calls.
        if let Some(found) = super::arena::root_view(host, at) {
            if let Some(view) = &found {
                let start = at - view.offset;
                let stop = start + view.buffer.0.length();
                self.views
                    .hold_arena(start, stop, &view.buffer, view.arena_resident);
            }
            return found;
        }
        let t = split::now();
        // Not in a buffer resource (or one whose end is not there any
        // more): as much of a window as is mapped there.
        // (Nearly every root view of the title lies here, in memory no buffer
        // resource names: run tq0, 707,673 of 708,974 looks, each asking the
        // kernel how far the memory is mapped: 22.8 µs. What the kernel said
        // of a stretch is kept for the frame: an address inside a stretch
        // known mapped, with a constant buffer's 64 KiB still before the
        // stretch's end, needs no call. `XH_GPU_ROOT_WINDOWS=0`: every look
        // asks, as before.)
        // (`XH_GPU_ROOT_MAP`: for memory the memory service manages, the
        // kernel's answers are kept in `readable.rs` until the service
        // reports the mapping replaced or its protection changed: also the
        // answers the tables below never keep, "not readable" and "readable,
        // and it stops within 64 KiB". `check`: the kernel is asked as
        // well, its answer is the one used, and differences are counted.)
        let mode = super::readable::mode();
        let from_map = (mode != super::readable::Mode::Off)
            .then(|| {
                let q = split::now();
                let (ours, kept) = match super::readable::end(at, WINDOW, 64 << 10) {
                    super::readable::Found::Kept(end) => {
                        split::add_opt(split::WINDOW_KEPT, q);
                        (end, true)
                    }
                    super::readable::Found::Asked(end) => {
                        split::add_opt(split::WINDOW_QUERY, q);
                        (end, false)
                    }
                    super::readable::Found::Unmanaged => return None,
                };
                if mode == super::readable::Mode::Check {
                    let kernel = super::buffers::readable_end(at, WINDOW);
                    super::readable::check(at, 64 << 10, kept, ours, kernel);
                    return Some(kernel);
                }
                Some(ours)
            })
            .flatten();
        let now = (self.frame, super::buffers::kept_generation());
        // (First the stretches kept across frames and threads, dropped when
        // the memory service reports a mapping in them replaced.)
        let kept = (from_map.is_none() && root_windows())
            .then(|| super::buffers::stretch_end(at, 64 << 10))
            .flatten();
        if kept.is_some() {
            split::add_opt(split::WINDOW_KEPT, t);
        }
        let known = (from_map.is_none() && root_windows() && kept.is_none()).then(|| {
            WINDOWS.with(|w| {
                let mut w = w.borrow_mut();
                if w.0 != now {
                    *w = (now, Vec::new());
                }
                w.1.iter()
                    .find(|&&(lo, hi)| lo <= at && at + (64 << 10) <= hi)
                    .map(|&(_, hi)| hi.min(at + WINDOW))
            })
        });
        let end = match known {
            _ if from_map.is_some() => from_map.flatten(),
            _ if kept.is_some() => kept.map(|hi| hi.min(at + WINDOW)),
            Some(Some(end)) => {
                split::add_opt(split::ROOT_HIT, t);
                Some(end)
            }
            _ => {
                let q = split::now();
                let end = if root_windows() {
                    super::buffers::readable_stretch(at, 16 << 20)
                } else {
                    super::buffers::readable_end(at, WINDOW)
                };
                split::add_opt(split::WINDOW_QUERY, q);
                if let (Some(end), true) = (end, root_windows()) {
                    WINDOWS.with(|w| {
                        let mut w = w.borrow_mut();
                        // (A stretch that continues a known one lengthens it.)
                        if let Some(old) = w.1.iter_mut().find(|(lo, hi)| *lo <= at && at <= *hi) {
                            old.1 = old.1.max(end);
                        } else {
                            if w.1.len() >= 64 {
                                w.1.remove(0);
                            }
                            w.1.push((at, end));
                        }
                    });
                }
                end
            }
        };
        let end = end.map(|end| end.min(at + WINDOW));
        let w = split::now();
        let made = super::buffers::WRAPPED.load(std::sync::atomic::Ordering::Relaxed);
        let window = end.and_then(|end| self.views.in_place(host, at, end - at));
        split::add_opt(split::WINDOW_WRAP, w);
        split::add_ns(
            split::WINDOW_WRAPS_MADE,
            (super::buffers::WRAPPED.load(std::sync::atomic::Ordering::Relaxed) - made) * 1000,
        );
        split::add_opt(split::ROOT_SLOW_WINDOW, t);
        if window.is_some() {
            return window;
        }
        let t = split::now();
        // Metal would not wrap it in place. A view the shader only reads
        // (constants: a material's colours, its alpha-test threshold) is
        // copied as far as a constant buffer reaches: without it the
        // shader reads zeros. (A written one stays unbound: see above.)
        if writes {
            return None;
        }
        let copied = super::buffers::readable_end(at, 64 << 10)
            .and_then(|end| self.views.of(host, at, end - at, false));
        if copied.is_some() {
            super::stats::add(&super::stats::C.root_views_copied, 1);
        }
        split::add_opt(split::ROOT_SLOW_COPY, t);
        copied
    }

    /// `XH_GPU_DUMP_WHO`: one numbered draw's log line, the heap slots its
    /// pixel program picks (each described once, its texture copied out
    /// once) and its constant buffers (each content once).
    fn who_draw(&mut self, record: &DrawCall<'_>, pipeline: &HostPipeline, n: u32, outcome: &str) {
        let Some(Ok(pixel)) = &pipeline.pixel else {
            return;
        };
        let root = record.root();
        let constants: Vec<String> = root
            .0
            .iter()
            .enumerate()
            .filter_map(|(slot, a)| match a {
                RootArgument::Constants(words) => {
                    Some(format!("{slot}:{:x?}", &words[..words.len().min(8)]))
                }
                _ => None,
            })
            .collect();
        let geometry = pipeline
            .geometry
            .as_ref()
            .map_or(String::new(), |g| format!("{} {}", g.stage.name(), g.hash));
        let scissor = record
            .state
            .scissors
            .first()
            .map(|r| (r.left, r.top, r.right, r.bottom));
        // The heap slots its picks name at this call.
        let mut slots = String::new();
        let mut new_textures = Vec::new();
        if let Some(mirror) = heaps::of(self.host, record.state.heaps[0]) {
            let heap = std::sync::Arc::as_ptr(&mirror) as usize;
            let (picks, exact) = match &pixel.cpu_picks {
                Some(p) => (p.as_slice(), true),
                None => (pixel.known_picks.as_slice(), false),
            };
            let mut range: PickRange = None;
            slots = format!(
                "{}{}",
                if exact { "" } else { "(not all known) " },
                picks
                    .iter()
                    .map(|p| pick_slot(p, root, &mirror, &mut range)
                        .map_or("?".to_owned(), |i| i.to_string()))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            let mut range: PickRange = None;
            for index in picks
                .iter()
                .filter_map(|p| pick_slot(p, root, &mirror, &mut range))
            {
                if !super::dump::who_new_slot(heap, index) {
                    continue;
                }
                tracing::warn!(frame = self.frame, n, index, slot = %mirror.describe(index), "XH_GPU_DUMP_WHO: a heap slot");
                if let Some(t) = mirror.texture_at(index) {
                    new_textures.push((index, t));
                }
            }
        }
        // Its constant buffers, by content.
        let mut buffers = Vec::new();
        for u in pixel.used.iter().filter(|u| u.kind == ResourceType::Cbv) {
            let at = match u.root {
                RootType::Table => table(root, u.slot)
                    .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                    .and_then(|h| match crate::descriptor::view(h) {
                        Some(crate::descriptor::View::Constant(a, n)) => Some((a, u64::from(n))),
                        _ => heaps::buffer_at(h),
                    }),
                _ => view(root, u.slot).map(|a| (a, 256)),
            };
            let Some((address, len)) = at.filter(|(a, _)| *a != 0) else {
                continue;
            };
            let mut bytes = vec![0u8; (len as usize).min(1024) & !3];
            if !crate::null::read_into(address as *const u8, &mut bytes) {
                continue;
            }
            let (id, new) = super::dump::who_buffer(&bytes);
            buffers.push(format!("b{}:{id:x}", u.lower_bound));
            if new {
                let words: Vec<String> = bytes
                    .chunks_exact(4)
                    .map(|c| format!("{:x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                    .collect();
                tracing::warn!(id = format_args!("{id:x}"), len, words = %words.join(" "), "XH_GPU_DUMP_WHO: a constant buffer's words (to 1 KiB)");
            }
        }
        tracing::warn!(frame = self.frame, n, outcome, ps = %pixel.hash, geometry = %geometry, scissor = ?scissor, root_constants = %constants.join(" "), slots = %slots, buffers = %buffers.join(" "), "XH_GPU_DUMP_WHO: a draw");
        // (`XH_GPU_DUMP_WHO_GEOMETRY=<hash>,...`: for the first draws of
        // these geometry programs in a dumped frame, every root argument
        // and every resource either stage declares, as the host resolves
        // it at this call, with the first 512 bytes of each buffer: what a
        // vertex or mesh stage computes from is in no target. DEBUG ONLY.)
        static WATCHED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let watched = WATCHED.get_or_init(|| {
            std::env::var("XH_GPU_DUMP_WHO_GEOMETRY")
                .unwrap_or_default()
                .split(',')
                .map(|h| h.trim().to_owned())
                .filter(|h| !h.is_empty())
                .collect()
        });
        if let Some(g) = pipeline
            .geometry
            .as_ref()
            .filter(|g| watched.iter().any(|h| *h == g.hash))
            && SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24
        {
            let arguments: Vec<String> = root
                .0
                .iter()
                .enumerate()
                .map(|(slot, a)| match a {
                    RootArgument::Constants(words) => {
                        format!("{slot}:c{:x?}", &words[..words.len().min(16)])
                    }
                    RootArgument::Table(h) => format!("{slot}:t{h:x}"),
                    RootArgument::View(a) => format!("{slot}:v{a:x}"),
                    _ => format!("{slot}:-"),
                })
                .collect();
            tracing::warn!(frame = self.frame, n, geometry = %g.hash, root = %arguments.join(" "), "XH_GPU_DUMP_WHO_GEOMETRY: the draw's root arguments");
            for (stage, shader) in [("geometry", g), ("pixel", pixel)] {
                for u in &shader.used {
                    let (handle, at) = match u.root {
                        RootType::Table => {
                            let h = table(root, u.slot)
                                .map(|t| t + u64::from(u.table_offset_dwords) * 4);
                            (
                                h,
                                h.and_then(|h| match crate::descriptor::view(h) {
                                    Some(crate::descriptor::View::Constant(a, n)) => {
                                        Some((a, u64::from(n)))
                                    }
                                    _ => heaps::buffer_at(h),
                                }),
                            )
                        }
                        _ => (None, view(root, u.slot).map(|a| (a, 256))),
                    };
                    let described = handle
                        .and_then(crate::descriptor::view)
                        .map_or(String::new(), |v| {
                            format!("{v:?}").chars().take(160).collect()
                        });
                    let words = at.filter(|(a, _)| *a != 0).and_then(|(address, len)| {
                        let mut bytes = vec![0u8; (len as usize).min(512) & !3];
                        crate::null::read_into(address as *const u8, &mut bytes).then(|| {
                            bytes
                                .chunks_exact(4)
                                .map(|c| {
                                    format!("{:x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                })
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                    });
                    tracing::warn!(frame = self.frame, n, stage, resource = ?u, handle = ?handle.map(|h| format!("{h:x}")), at = ?at.map(|(a, l)| format!("{a:x}+{l}")), view = %described, words = %words.unwrap_or_default(), "XH_GPU_DUMP_WHO_GEOMETRY: a resource a stage declares");
                }
            }
        }
        if !new_textures.is_empty() {
            let (host, frame) = (self.host, self.frame);
            if let Some(commands) = self.commands_raw() {
                super::dump::who_textures(host, commands, frame, n, new_textures);
            }
        }
    }

    /// Ends the open render pass, if there is one.
    pub(super) fn end_pass(&mut self) {
        let _g0 = super::g0::scope(super::g0::PASS_END);
        if let Some(pass) = self.pass.take() {
            if super::untracked_buffers()
                && let Some(fence) = self.signal_engine_fence(super::exec::ENG_RENDER)
            {
                pass.encoder.updateFence_afterStages(
                    &fence,
                    MTLRenderStages::Vertex
                        | MTLRenderStages::Fragment
                        | MTLRenderStages::Object
                        | MTLRenderStages::Mesh,
                );
            }
            pass.encoder.endEncoding();
            if pass.overlay_draws > 0 {
                if let Some(k) = pass.overlay_key {
                    wire::drew(k, pass.overlay_draws);
                }
                wire::DRAWN[0].fetch_add(pass.overlay_draws, std::sync::atomic::Ordering::Relaxed);
                wire::DRAWN[1].fetch_add(pass.overlay_draws, std::sync::atomic::Ordering::Relaxed);
            }
            // (What it was given, for the residency removals that wait on
            // the command buffer: `exec::in_flight`.)
            if super::heaps::defer_removals() {
                super::exec::in_flight::given(&pass.resident);
            }
            if !pass.dump.is_empty() {
                let label = format!(
                    "frame {} {}x{} {} targets, depth {}",
                    self.frame,
                    pass.size.0,
                    pass.size.1,
                    pass.dump.len(),
                    pass.depth
                );
                let host = self.host;
                if let Some(commands) = self.commands_raw() {
                    super::dump::after_pass(host, commands, label, pass.dump);
                }
            }
        }
        if let Some(encoder) = self.compute.take() {
            // (A concurrent pass or untracked buffers: what comes after waits for all of it.)
            if (self.compute_concurrent && super::draw::concurrent_mode() != Concurrency::Listed)
                || super::untracked_buffers()
            {
                if let Some(fence) = self.signal_engine_fence(super::exec::ENG_COMPUTE) {
                    encoder.updateFence(&fence);
                }
            }
            encoder.endEncoding();
            if super::heaps::defer_removals() {
                super::exec::in_flight::given(&self.compute_resident);
            }
            self.compute_resident.clear();
            self.compute_set = ComputeSet::default();
            self.compute_dirty_scope = 0;
            if !self.dirty_depth_twins.is_empty() {
                let twins = std::mem::take(&mut self.dirty_depth_twins);
                let host = self.host;
                let wait_fence = if (self.fence_pending[super::exec::ENG_COMPUTE]
                    & super::exec::FENCE_RENDER)
                    != 0
                {
                    self.fences[super::exec::ENG_COMPUTE].clone()
                } else {
                    None
                };
                let mut waited = false;
                if let Some(commands) = self.commands_raw() {
                    for tex in &twins {
                        let fence = if !waited { wait_fence.as_deref() } else { None };
                        if super::plane::flush_r16_depth(host, commands, tex, fence) {
                            waited = true;
                        }
                    }
                }
                if waited {
                    self.fence_pending[super::exec::ENG_COMPUTE] &= !super::exec::FENCE_RENDER;
                }
            }
        }
    }

    /// Sets a compute pipeline state on the open compute pass, unless the
    /// last dispatch in it left that one there ([`state_filter`]).
    fn set_compute_pipeline(
        &mut self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
    ) {
        if !self.dirty_depth_twins.is_empty() {
            let host = self.host;
            let concurrent = self.compute_concurrent;
            let mut seeded = false;
            for tex in &self.dirty_depth_twins {
                if super::plane::seed_r16_twin_if_needed(host, encoder, tex, concurrent) {
                    seeded = true;
                }
            }
            if seeded {
                self.compute_set.pipeline = 0;
                if concurrent {
                    self.compute_dirty_scope &= !super::exec::SCOPE_TEXTURES;
                }
            }
        }
        let id = addr(state);
        if !state_filter() || std::mem::replace(&mut self.compute_set.pipeline, id) != id {
            encoder.setComputePipelineState(state);
        }
    }

    /// The compute pass dispatches are being encoded into: the open one
    /// (consecutive dispatches share it; Metal runs them in order), else a
    /// new one, after whatever render pass was open.
    pub(super) fn compute_encoder(
        &mut self,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>, Skip> {
        if self.compute.is_none() {
            let _g0 = super::g0::scope(super::g0::COMPUTE_OPEN);
            self.end_pass();
            self.split_if_full();
            // (A run of dispatches the title needs no order between, see
            // `XH_GPU_CONCURRENT`, goes into a concurrent pass: the
            // default pass waits for each dispatch to finish before the
            // next begins, and these are a few groups of 32 threads each.)
            let concurrent = self.compute_concurrent;
            // (`XH_GPU_PASS_TIMES`: from a pass descriptor that samples
            // the pass's start and end.)
            self.compute = if super::gputime::pass_times() {
                let host = self.host;
                let descriptor = super::gputime::compute_pass(
                    &mut self.samples,
                    &host.device,
                    self.encoder_n + 1,
                    concurrent,
                    self.frame,
                );
                self.commands_raw()
                    .and_then(|c| c.computeCommandEncoderWithDescriptor(&descriptor))
            } else {
                self.commands_raw().and_then(|c| {
                    if concurrent {
                        c.computeCommandEncoderWithDispatchType(
                            objc2_metal::MTLDispatchType::Concurrent,
                        )
                    } else {
                        c.computeCommandEncoder()
                    }
                })
            };
            if let Some(encoder) = self.compute.clone() {
                self.label(&*encoder, "compute");
            }
            self.compute_dirty_scope = 0;
            add(&C.compute_passes, 1);
        }
        self.compute.clone().ok_or("Metal made no compute pass")
    }

    /// A compute pass of its own for a hand-written kernel that stands in for a program of the
    /// title (`rt_tracers`, `rt_shadow_rays`), and how the title's call says to dispatch it.
    /// Such a kernel sets its own pipeline and buffers, which the pass the title's programs
    /// share must not see (that pass remembers what is bound: `compute_set`): the caller ends
    /// this pass again once it has dispatched ([`Self::end_pass`]).
    ///
    /// An indirect call's records are bounded as the title's own programs' are: on the GPU
    /// where it may have written them since the last wait, else read on the CPU.
    pub(super) fn native_pass(
        &mut self,
        record: &DrawCall<'_>,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
            NativeCall,
        ),
        Skip,
    > {
        self.end_pass();
        // Hand-written RT / wave64 kernels may issue multiple dependent
        // dispatches in one pass: always run them on a serial compute encoder.
        self.compute_concurrent = false;
        let call = match record.call {
            Call::Dispatch { groups, flags } => {
                NativeCall::Groups(vec![groups], flags & THREAD_DIMENSIONS != 0)
            }
            Call::Indirect {
                signature,
                stride,
                kind,
                max,
                arguments,
                count,
            } => {
                if !matches!(kind, INDIRECT_DISPATCH | INDIRECT_DISPATCH_SINGLE) {
                    return Err("an indirect execution of a kind its pipeline does not run");
                }
                let commands =
                    self.indirect_commands(signature, kind, stride, max, arguments, count)?;
                if commands == 0 {
                    NativeCall::Groups(Vec::new(), false)
                } else if indirect::mode() == Mode::Clamp
                    && self.gpu_writes_pending
                    && !super::dump::on_cpu(self.frame)
                {
                    if let Some(slots) = self.clamp_made_ahead(
                        kind,
                        stride as usize,
                        commands,
                        arguments,
                        0,
                        record.state.pipeline,
                    ) {
                        NativeCall::Indirect {
                            buffer: slots.buffer.clone(),
                            offset: slots.offset,
                            stride: indirect::SLOT,
                            commands,
                        }
                    } else {
                        // (The bounding kernel goes into the same pass, before the caller's.)
                        let _ = self.compute_encoder()?;
                        match self.clamp_now(
                            kind,
                            stride as usize,
                            commands,
                            arguments,
                            record.state.pipeline,
                        ) {
                            Some(slots) => NativeCall::Indirect {
                                buffer: slots.buffer.clone(),
                                offset: slots.offset,
                                stride: indirect::SLOT,
                                commands,
                            },
                            None => return Err("indirect arguments that could not be bounded"),
                        }
                    }
                } else {
                    let records =
                        self.indirect_records(kind, stride, commands, arguments, record.state)?;
                    NativeCall::Groups(records.iter().map(|r| [r[0], r[1], r[2]]).collect(), false)
                }
            }
            _ => return Err("a draw with a compute pipeline"),
        };
        let encoder = self.compute_encoder()?;
        // (Whatever the bounding kernel left bound is not the title's programs' either.)
        self.compute_set = ComputeSet::default();
        Ok((encoder, call))
    }

    /// Like [`Self::native_pass`], for a single-kernel RT dispatch that can share
    /// an open concurrent compute encoder when per-pass timing and frame dumping
    /// are inactive — avoiding an encoder split and fence stall around every RT pass.
    pub(super) fn native_pass_shared(
        &mut self,
        record: &DrawCall<'_>,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
            NativeCall,
        ),
        Skip,
    > {
        let can_share =
            !super::gputime::pass_times() && !super::dump::active(self.frame) && all_concurrent();
        if !can_share {
            return self.native_pass(record);
        }
        if self.compute.is_none() || !self.compute_concurrent {
            self.end_pass();
            self.compute_concurrent = true;
        }
        let call = match record.call {
            Call::Dispatch { groups, flags } => {
                NativeCall::Groups(vec![groups], flags & THREAD_DIMENSIONS != 0)
            }
            Call::Indirect {
                signature,
                stride,
                kind,
                max,
                arguments,
                count,
            } => {
                if !matches!(kind, INDIRECT_DISPATCH | INDIRECT_DISPATCH_SINGLE) {
                    return Err("an indirect execution of a kind its pipeline does not run");
                }
                let commands =
                    self.indirect_commands(signature, kind, stride, max, arguments, count)?;
                if commands == 0 {
                    NativeCall::Groups(Vec::new(), false)
                } else if indirect::mode() == Mode::Clamp
                    && self.gpu_writes_pending
                    && !super::dump::on_cpu(self.frame)
                {
                    if let Some(slots) = self.clamp_made_ahead(
                        kind,
                        stride as usize,
                        commands,
                        arguments,
                        0,
                        record.state.pipeline,
                    ) {
                        NativeCall::Indirect {
                            buffer: slots.buffer.clone(),
                            offset: slots.offset,
                            stride: indirect::SLOT,
                            commands,
                        }
                    } else {
                        let _ = self.compute_encoder()?;
                        match self.clamp_now(
                            kind,
                            stride as usize,
                            commands,
                            arguments,
                            record.state.pipeline,
                        ) {
                            Some(slots) => NativeCall::Indirect {
                                buffer: slots.buffer.clone(),
                                offset: slots.offset,
                                stride: indirect::SLOT,
                                commands,
                            },
                            None => return Err("indirect arguments that could not be bounded"),
                        }
                    }
                } else {
                    let records =
                        self.indirect_records(kind, stride, commands, arguments, record.state)?;
                    NativeCall::Groups(records.iter().map(|r| [r[0], r[1], r[2]]).collect(), false)
                }
            }
            _ => return Err("a draw with a compute pipeline"),
        };
        let encoder = self.compute_encoder()?;
        if !call.is_empty()
            && (self.compute_concurrent || super::untracked_buffers())
            && self.compute_dirty_scope != 0
        {
            use objc2_metal::MTLComputeCommandEncoder as _;
            encoder.memoryBarrierWithScope(super::exec::barrier_scope(self.compute_dirty_scope));
            add(&C.concurrent_barriers, 1);
            self.compute_dirty_scope = 0;
        }
        self.compute_set = ComputeSet::default();
        Ok((encoder, call))
    }

    /// Finishes a single-kernel RT dispatch started by [`Self::native_pass_shared`].
    /// When sharing an open concurrent compute encoder, records `dirty_scope` and
    /// leaves the encoder open for subsequent dispatches; otherwise closes the pass.
    pub(super) fn end_native_pass(&mut self, dirty_scope: u8) {
        let can_share =
            !super::gputime::pass_times() && !super::dump::active(self.frame) && all_concurrent();
        if can_share && self.compute.is_some() && self.compute_concurrent {
            self.compute_set = ComputeSet::default();
            if dirty_scope != 0 {
                self.compute_dirty_scope |= dirty_scope;
                self.gpu_writes_pending = true;
            }
        } else {
            self.end_pass();
            if dirty_scope != 0 {
                self.gpu_writes_pending = true;
            }
        }
    }

    /// A whole heap made current for this submission (a program that picks views from it
    /// by an index the GPU works out; in stage 3 of direct bind the ids' own heap, for every
    /// direct-bind program and every hand-written kernel that reads the title's heap): its
    /// pass of this frame is taken up again if `can_reuse` and one was made, else the heap
    /// is passed over; its residency set goes with the command buffer. What the pass says
    /// must be named for an encoder is kept in `heaps_synced` under the mirror's address.
    fn heap_pass(
        &mut self,
        mirror: &std::sync::Arc<Mirror>,
        can_reuse: bool,
        t: Option<std::time::Instant>,
    ) {
        let host = self.host;
        let key = std::sync::Arc::as_ptr(mirror) as usize;
        // (`XH_GPU_HEAP_SYNC_PER=frame`: this frame's sync of the heap,
        // made in an earlier command buffer, serves this one too.)
        let frame = self.frame;
        if can_reuse
            && !self.heaps_synced.contains_key(&key)
            && let Some((_, _, named, set)) = {
                let mut s = SYNCS.lock().unwrap_or_else(|e| e.into_inner());
                let s = s.0.get_or_insert_with(Default::default);
                let usable = s
                    .get(&key)
                    .is_some_and(|k| k.0 == frame && k.1 == super::buffers::kept_generation());
                if usable && (heap_sync_per_frame() || !mirror.changed_since_sync()) {
                    // With queue-level residency sets, `Named` is empty: clone the
                    // cached residency set instead of removing it so all async
                    // submissions in this frame reuse it without waiting for settle.
                    if s.get(&key).is_some_and(|k| k.2._kept.is_empty()) {
                        s.get(&key)
                            .map(|k| (k.0, k.1, Named::of(Vec::new()), k.3.clone()))
                    } else {
                        s.remove(&key)
                    }
                } else {
                    None
                }
            }
        {
            // Drain any mid-frame descriptor-method writes for this heap (~1 µs if empty).
            mirror.drain_written_fast(host, &mut self.views, (self.epoch, self.frame));
            split::add_ns(split::HEAP_SKIPPED, 0);
            if let (Some(set), Some(commands)) = (&set, self.commands_raw()) {
                commands.useResidencySet(set);
                self.residency_sets.push(set.clone());
            }
            add(&C.heap_syncs_reused, 1);
            self.heaps_synced.insert(key, named);
            self.heaps_synced_set.insert(key, set);
        }
        split::add_opt(split::HEAP_REUSE, t);
        if !self.heaps_synced.contains_key(&key) {
            let started = std::time::Instant::now();
            let changed = C
                .heap_scan_changed
                .load(std::sync::atomic::Ordering::Relaxed);
            let g0_sync = super::g0::scope(super::g0::HEAP_SYNC);
            let synced = mirror.sync_buffers(host, &mut self.views, (self.epoch, self.frame));
            drop(g0_sync);
            if synced.invalidated_in_place {
                self.bind_memo.clear();
                self.compute_set.table_groups_seen.clear();
                if let Some(p) = self.pass.as_mut() {
                    for m in &mut p.table_groups_seen {
                        m.clear();
                    }
                }
            }
            split::SYNC_CHANGED.fetch_add(
                C.heap_scan_changed
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .wrapping_sub(changed),
                std::sync::atomic::Ordering::Relaxed,
            );
            split::add(split::HEAP_SYNC, started);
            let t = split::now();
            if let (Some(set), Some(commands)) = (&synced.set, self.commands_raw()) {
                commands.useResidencySet(set);
                // (And the command buffers this submission goes on in.)
                self.residency_sets.push(set.clone());
            }
            // Publish immediately for subsequent async submissions in the same frame
            // (when using residency sets, `synced.uses` is empty so sharing costs 1 retain).
            if can_reuse && synced.uses.is_empty() {
                let generation = super::buffers::kept_generation();
                let mut s = SYNCS.lock().unwrap_or_else(|e| e.into_inner());
                let s = s.0.get_or_insert_with(Default::default);
                s.retain(|_, k| k.0 == frame);
                s.insert(
                    key,
                    (frame, generation, Named::of(Vec::new()), synced.set.clone()),
                );
            }
            add(&C.heap_syncs, 1);
            add(&C.heap_sync_micros, started.elapsed().as_micros() as u64);
            self.heaps_synced.insert(key, Named::of(synced.uses));
            self.heaps_synced_set.insert(key, synced.set);
            split::add_opt(split::HEAP_AFTER, t);
        }
        if mirror.sync_ready_lazy_uavs(host, &mut self.views, (self.epoch, self.frame)) {
            self.bind_memo.clear();
            self.compute_set.table_groups_seen.clear();
            if let Some(p) = self.pass.as_mut() {
                for m in &mut p.table_groups_seen {
                    m.clear();
                }
            }
        }
        let t = split::now();
        mirror.residency_current(host);
        split::add_opt(split::HEAP_CURRENT, t);
    }

    /// The title's whole view heap for a hand-written kernel that picks views by their heap
    /// index (a material's mesh buffers and textures: `rt_common.metal`'s `HeapEntry`): the
    /// host's copy of the heap, every buffer view of it made current for this command buffer
    /// and everything its entries point at named for `encoder`'s pass, as for a program of the
    /// title that picks from the heap. The copy's buffer holds `count()` entries of 24 bytes in
    /// the title's slot order.
    ///
    /// Stage 3 of direct bind (`direct::kernels`): the kernel reads the title's own records
    /// (`direct_heap.metal`), so what it is given is the root block, and the title's heap is
    /// not passed over at all: its buffer views are resident from their records
    /// (`direct::ensure_pending`), and its texture views are made current, resident and
    /// published by the pass over the ids' heap, as for a direct-bind program of the title.
    pub(super) fn native_heap(
        &mut self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        record: &DrawCall<'_>,
    ) -> Option<NativeHeap> {
        let host = self.host;
        let mirror = heaps::of(host, record.state.heaps[0])?;
        if super::direct::kernels() {
            let ids = heaps::of_ids(host)?.clone();
            let key = std::sync::Arc::as_ptr(&ids) as usize;
            // (A kernel picks from the heap: `direct::picking`.)
            let went_live = super::direct::picking(self.frame);
            if went_live {
                self.heaps_synced.remove(&key);
                self.heaps_synced_set.remove(&key);
            }
            self.heap_pass(&ids, !went_live, None);
            // (Named for this pass whether or not a residency set holds them: the pass is
            // the kernel's own.)
            self.heaps_synced
                .get(&key)?
                .name(&Encoder::Compute(encoder), false);
            let (root, read) =
                super::direct::root_block(host, mirror.start_handle(), mirror.title_bytes())?;
            for buffer in &read {
                encoder.useResource_usage(
                    ProtocolObject::from_ref(&*buffer.0),
                    MTLResourceUsage::Read,
                );
            }
            super::direct::kernel_bound();
            return Some(NativeHeap {
                buffer: root,
                strides: mirror.strides.clone(),
                count: mirror.count(),
            });
        }
        let key = std::sync::Arc::as_ptr(&mirror) as usize;
        if !self.heaps_synced.contains_key(&key) {
            let started = std::time::Instant::now();
            let synced = mirror.sync_buffers(host, &mut self.views, (self.epoch, self.frame));
            if let (Some(set), Some(commands)) = (&synced.set, self.commands_raw()) {
                commands.useResidencySet(set);
                // (And the command buffers this submission goes on in.)
                self.residency_sets.push(set.clone());
            }
            add(&C.heap_syncs, 1);
            add(&C.heap_sync_micros, started.elapsed().as_micros() as u64);
            self.heaps_synced.insert(key, Named::of(synced.uses));
            self.heaps_synced_set.insert(key, synced.set);
        }
        mirror.residency_current(host);
        // (Named for this pass whether or not a residency set holds them: the pass is the
        // kernel's own.)
        self.heaps_synced[&key].name(&Encoder::Compute(encoder), false);
        Some(NativeHeap {
            buffer: mirror.buffer.clone(),
            strides: mirror.strides.clone(),
            count: mirror.count(),
        })
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_DONT_CARE_STORE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `XH_GPU_DONT_CARE_STORE=1` (off by default): promotes render-pass attachment
/// `StoreAction::Store` to `StoreAction::DontCare` when lookahead across the
/// submission proves the attachment subresource is overwritten by a full-view
/// `ClearColor` / `ClearDepth` before any possible shader, copy, resolve, or
/// upscale read.
pub(crate) fn dont_care_store_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_DONT_CARE_STORE.with(|t| t.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_DONT_CARE_STORE").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!(
                "XH_GPU_DONT_CARE_STORE=1: bindless-safe StoreAction::DontCare lookahead enabled"
            );
        }
        on
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StoreAspect {
    Color,
    Depth,
    Stencil,
}

fn targets_key_matches(targets: &Targets, pass_key: &[(usize, u32, u32, u32)]) -> bool {
    if targets.color.len() + 1 != pass_key.len() {
        return false;
    }
    for (slot, &expected) in targets.color.iter().zip(pass_key.iter()) {
        let got = match slot {
            Some(t) => (
                std::sync::Arc::as_ptr(&t.texture) as usize,
                t.level,
                t.slice,
                t.plane,
            ),
            None => (0, 0, 0, 0),
        };
        if got != expected {
            return false;
        }
    }
    let depth_got = match &targets.depth {
        Some(t) => (
            std::sync::Arc::as_ptr(&t.texture) as usize,
            t.level,
            t.slice,
            0,
        ),
        None => (0, 0, 0, 0),
    };
    depth_got == pass_key[targets.color.len()]
}

fn targets_touch_tex(targets: &Targets, tex_ptr: usize) -> bool {
    targets
        .color
        .iter()
        .flatten()
        .chain(&targets.depth)
        .any(|t| std::sync::Arc::as_ptr(&t.texture) as usize == tex_ptr)
}

fn copy_touches_tex(copy: &TextureCopy, tex_ptr: usize) -> bool {
    let end_touches = |end: &CopyEnd| matches!(end, CopyEnd::Texture { texture, .. } if std::sync::Arc::as_ptr(texture) as usize == tex_ptr);
    end_touches(&copy.src) || end_touches(&copy.dst)
}

impl Run<'_> {
    pub(super) fn store_action_dont_care(
        &self,
        pass_key: &[(usize, u32, u32, u32)],
        current_targets: &Targets,
        target: &Target,
        aspect: StoreAspect,
    ) -> bool {
        if !dont_care_store_on()
            || self.lookahead_recording.is_null()
            || self.wireframe
            || super::dump::active(self.frame)
            // (`XH_GPU_LIT=1`: the backend itself reads the G-buffer's albedo,
            // `lit::note_albedo`, which no op of the recording shows. Only that pass
            // is left out: with every pass left out the switch did nothing under the
            // play settings, which carry `XH_GPU_LIT=1`.)
            || (super::lit::enabled() && pass_key.len() == 7)
            || target.texture.samples > 1
            || target.texture.is_alias()
            || target.texture.is_aliased()
            || target.texture.twin.is_some()
            || target.texture.depth_uav_twin.is_some()
        {
            return false;
        }
        let tex_ptr = std::sync::Arc::as_ptr(&target.texture) as usize;
        let plane = if aspect == StoreAspect::Color {
            target.plane
        } else {
            0
        };
        let shader_readable = target.texture.can_be_shader_read();

        const MAX_SCAN_OPS: usize = 512;
        let mut scanned = 0usize;
        let mut in_same_pass = true;
        let mut cur_targets: Option<&Targets> = Some(current_targets);
        let mut cur_targets_known = true;
        let mut same_targets = true;

        // SAFETY: `lookahead_recording` and every entry of `lookahead_tail` point
        // to `Recording`s immutably borrowed by `Run::list_from` on the call stack.
        let head = unsafe { &*self.lookahead_recording };
        let start_idx = (self.at_op + 1).min(head.ops.len());
        let head_slice = &head.ops[start_idx..];

        let iter_lists = std::iter::once((head_slice, true)).chain(self.lookahead_tail.iter().map(
            |&(rec_ptr, off)| {
                let rec = unsafe { &*rec_ptr };
                let s = &rec.ops[off.min(rec.ops.len())..];
                (s, off == 0)
            },
        ));

        for (list_idx, (ops, known_empty_at_start)) in iter_lists.enumerate() {
            if list_idx > 0 {
                in_same_pass = false;
                cur_targets = None;
                cur_targets_known = known_empty_at_start;
                same_targets = false;
            }
            for op in ops {
                scanned += 1;
                if scanned > MAX_SCAN_OPS {
                    return false;
                }
                match op {
                    Op::Targets(next_t) => {
                        cur_targets = Some(next_t);
                        cur_targets_known = true;
                        if in_same_pass {
                            same_targets = targets_key_matches(next_t, pass_key);
                        }
                        continue;
                    }
                    Op::Call(call) if in_same_pass && !call.compute() && same_targets => {
                        continue;
                    }
                    Op::CopyMemory { .. }
                    | Op::Write { .. }
                    | Op::Unsupported(_)
                    | Op::RtBuild(_)
                    | Op::RtCopy { .. } => {
                        in_same_pass = false;
                        continue;
                    }
                    Op::Barrier => {
                        in_same_pass = false;
                        continue;
                    }
                    Op::Wait(_) | Op::Upscale(_) => return false,
                    Op::CopyTexture(copy) => {
                        in_same_pass = false;
                        if copy_touches_tex(copy, tex_ptr) {
                            return false;
                        }
                    }
                    Op::Resolve { dst, src } => {
                        in_same_pass = false;
                        if std::sync::Arc::as_ptr(&dst.texture) as usize == tex_ptr
                            || std::sync::Arc::as_ptr(&src.texture) as usize == tex_ptr
                        {
                            return false;
                        }
                    }
                    Op::ClearColor {
                        target: ct, rects, ..
                    } => {
                        in_same_pass = false;
                        if std::sync::Arc::as_ptr(&ct.texture) as usize == tex_ptr {
                            if rects.1 == 0
                                && aspect == StoreAspect::Color
                                && ct.level == target.level
                                && ct.slice == target.slice
                                && ct.plane == plane
                            {
                                return true;
                            }
                            if rects.1 > 0 {
                                return false;
                            }
                        }
                    }
                    Op::ClearDepth {
                        target: dt,
                        flags,
                        rects,
                        ..
                    } => {
                        in_same_pass = false;
                        if std::sync::Arc::as_ptr(&dt.texture) as usize == tex_ptr {
                            if rects.1 == 0 && dt.level == target.level && dt.slice == target.slice
                            {
                                if aspect == StoreAspect::Depth && (*flags & 1) != 0 {
                                    return true;
                                }
                                if aspect == StoreAspect::Stencil && (*flags & 2) != 0 {
                                    return true;
                                }
                            }
                            if rects.1 > 0 {
                                return false;
                            }
                        }
                    }
                    Op::Call(call) => {
                        in_same_pass = false;
                        if shader_readable {
                            return false;
                        }
                        if !call.compute() {
                            if !cur_targets_known {
                                return false;
                            }
                            if cur_targets.is_some_and(|ct| targets_touch_tex(ct, tex_ptr)) {
                                return false;
                            }
                        }
                    }
                    // Pure state-setting ops (`Pipeline`, `Table`, `Constants`, `View`,
                    // `VertexBuffers`, `IndexBuffer`, `Viewports`, `Scissors`, etc.) stay
                    // in whatever phase (`in_same_pass`) we are currently in.
                    _ => {}
                }
            }
        }
        false
    }

    /// The render pass over `targets`: the open one if it is over them,
    /// else a new one. When the title binds no colour or depth targets
    /// (UAV-only rasterization such as `ps_light_proxy_conservative` and
    /// `PS_FogVolumeProxy` at 40×23 tile resolution), `size_hint` gives the
    /// render-targetless pass dimensions from the viewport or scissor.
    fn pass(&mut self, targets: &Targets, size_hint: Option<(u32, u32)>) -> Result<(), Skip> {
        let _g0 = super::g0::scope(super::g0::PASS_OPEN);
        if self.wireframe {
            return self.pass_wireframe(targets);
        }
        let targetless = targets
            .color
            .iter()
            .flatten()
            .chain(&targets.depth)
            .next()
            .is_none();
        let targetless_size = if targetless {
            let Some((w, h)) = size_hint.filter(|&(w, h)| w > 0 && h > 0) else {
                return Err("a draw without render targets");
            };
            Some((w, h))
        } else {
            None
        };
        let mut key: Vec<(usize, u32, u32, u32)> = Vec::with_capacity(10);
        for target in &targets.color {
            key.push(match target {
                Some(t) => (
                    std::sync::Arc::as_ptr(&t.texture) as usize,
                    t.level,
                    t.slice,
                    t.plane,
                ),
                None => (0, 0, 0, 0),
            });
        }
        key.push(match &targets.depth {
            Some(t) => (
                std::sync::Arc::as_ptr(&t.texture) as usize,
                t.level,
                t.slice,
                0,
            ),
            None => (0, 0, 0, 0),
        });
        // (`XH_GPU_CONSERVATIVE_MSAA`: a targetless pass of 4 samples is another pass; the
        // key's last word is 0 for the pass of one sample, as before.)
        let targetless_samples = if targetless && self.conservative_msaa {
            4u32
        } else {
            1
        };
        if let Some((w, h)) = targetless_size {
            key.push((
                usize::MAX,
                w,
                h,
                if targetless_samples > 1 {
                    targetless_samples
                } else {
                    0
                },
            ));
        }
        // (A clear held since the pass opened: the pass is begun again,
        // to clear in its load action.)
        if self.pass.as_ref().is_some_and(|p| p.key == key) && self.pending_clears.is_empty() {
            return Ok(());
        }
        self.end_pass();
        self.split_if_full();
        // (`XH_GPU_FOLD_CLEARS`: the held clears of this pass's views
        // become its load actions; the others are encoded first, so they
        // come before the pass as they did in the list.)
        let views: Vec<usize> = targets
            .color
            .iter()
            .map(|t| {
                t.as_ref()
                    .map_or(0, |t| (Retained::as_ptr(&t.view.0) as usize))
            })
            .chain([targets
                .depth
                .as_ref()
                .map_or(0, |t| (Retained::as_ptr(&t.view.0) as usize))])
            .collect();
        let mut folded: Vec<super::exec::PendingClear> = Vec::new();
        // (Only into a pass that will be made: the checks below, first.)
        let valid = targets.color.len() <= 8
            && (targetless
                || targets
                    .color
                    .iter()
                    .flatten()
                    .chain(&targets.depth)
                    .next()
                    .is_some_and(|f| {
                        targets
                            .color
                            .iter()
                            .flatten()
                            .chain(&targets.depth)
                            .all(|t| t.texture.samples == f.texture.samples)
                    }))
            && targets
                .color
                .iter()
                .flatten()
                .all(|t| matches!(t.texture.format.class, Class::Color))
            && targets
                .depth
                .iter()
                .all(|t| matches!(t.texture.format.class, Class::Depth | Class::DepthStencil));
        if !valid {
            self.flush_clears();
        }
        if !self.pending_clears.is_empty() {
            let twin = targets
                .depth
                .as_ref()
                .is_some_and(|t| t.texture.twin.is_some());
            let (mine, others): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending_clears)
                .into_iter()
                .partition(|p| {
                    let (k, view) = p.key();
                    let color = targets.color.len();
                    key.iter().zip(&views).enumerate().any(|(i, (pk, v))| {
                        *pk == k
                            && *v == view
                            && k.0 != 0
                            && (if p.depth.is_some() {
                                i == color && !twin
                            } else {
                                i < color
                            })
                    })
                });
            self.pending_clears = others;
            self.flush_clears();
            // (Of two held clears of one view, the later one.)
            for p in mine {
                let k = p.key();
                folded.retain(|q| q.key() != k || (q.depth.is_some() != p.depth.is_some()));
                folded.push(p);
            }
        }
        if targets.color.len() > 8 {
            return Err("more than eight render targets");
        }
        let all = || targets.color.iter().flatten().chain(&targets.depth);
        let (samples, mut size) = if let Some((w, h)) = targetless_size {
            (targetless_samples, (w, h))
        } else {
            let Some(first) = all().next() else {
                return Err("a draw without render targets");
            };
            (first.texture.samples, first.size())
        };
        for t in all() {
            if t.texture.samples != samples {
                return Err("render targets of different sample counts");
            }
            let (w, h) = t.size();
            size = (size.0.min(w), size.1.min(h));
        }
        let descriptor = MTLRenderPassDescriptor::new();
        if let Some((w, h)) = targetless_size {
            descriptor.setRenderTargetWidth(w as usize);
            descriptor.setRenderTargetHeight(h as usize);
            descriptor.setDefaultRasterSampleCount(samples as usize);
            if samples == 4 {
                let positions =
                    CONSERVATIVE_MSAA_SAMPLES.map(|(x, y)| objc2_metal::MTLSamplePosition { x, y });
                // SAFETY: four positions for a pass of four samples; Metal copies them.
                unsafe { descriptor.setSamplePositions_count(positions.as_ptr(), positions.len()) };
            }
        }
        let mut variant = Variant {
            color: [0; 8],
            title_targets: targets.color.len() as u8,
            depth: 0,
            stencil: 0,
            samples,
            wireframe: self.wireframe,
            continuation: false,
        };
        for (i, target) in targets.color.iter().enumerate() {
            let Some(t) = target else { continue };
            if !matches!(t.texture.format.class, Class::Color) {
                return Err("a render target that is not a colour texture on the host");
            }
            // SAFETY: one of eight attachments.
            let a = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(i) };
            a.setTexture(Some(&t.view));
            a.setLevel(t.level as usize);
            a.setSlice(t.slice as usize);
            a.setDepthPlane(t.plane as usize);
            a.setLoadAction(MTLLoadAction::Load);
            if let Some(c) = folded
                .iter()
                .find(|p| p.depth.is_none() && p.key().1 == views[i])
            {
                a.setLoadAction(MTLLoadAction::Clear);
                a.setClearColor(MTLClearColor {
                    red: f64::from(c.color[0]),
                    green: f64::from(c.color[1]),
                    blue: f64::from(c.color[2]),
                    alpha: f64::from(c.color[3]),
                });
            }
            a.setStoreAction(
                if self.store_action_dont_care(&key, targets, t, StoreAspect::Color) {
                    add(&C.dont_care_color, 1);
                    MTLStoreAction::DontCare
                } else {
                    MTLStoreAction::Store
                },
            );
            variant.color[i] = t.format.0;
        }
        let (mut depth, mut stencil) = (false, false);
        if let Some(t) = &targets.depth {
            if !matches!(t.texture.format.class, Class::Depth | Class::DepthStencil) {
                return Err("a depth target that is not a depth texture on the host");
            }
            let held = folded.iter().find_map(|p| p.depth);
            let a = descriptor.depthAttachment();
            a.setTexture(Some(&t.view));
            a.setLevel(t.level as usize);
            a.setSlice(t.slice as usize);
            a.setLoadAction(MTLLoadAction::Load);
            if let Some((flags, value, _)) = held
                && flags & 1 != 0
            {
                a.setLoadAction(MTLLoadAction::Clear);
                a.setClearDepth(f64::from(value));
            }
            a.setStoreAction(
                if self.store_action_dont_care(&key, targets, t, StoreAspect::Depth) {
                    add(&C.dont_care_depth, 1);
                    MTLStoreAction::DontCare
                } else {
                    MTLStoreAction::Store
                },
            );
            variant.depth = t.format.0;
            depth = true;
            if t.texture.format.class == Class::DepthStencil {
                let a = descriptor.stencilAttachment();
                a.setTexture(Some(&t.view));
                a.setLevel(t.level as usize);
                a.setSlice(t.slice as usize);
                a.setLoadAction(MTLLoadAction::Load);
                if let Some((flags, _, value)) = held
                    && flags & 2 != 0
                {
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setClearStencil(u32::from(value));
                }
                a.setStoreAction(
                    if self.store_action_dont_care(&key, targets, t, StoreAspect::Stencil) {
                        add(&C.dont_care_stencil, 1);
                        MTLStoreAction::DontCare
                    } else {
                        MTLStoreAction::Store
                    },
                );
                variant.stencil = t.format.0;
                stencil = true;
            }
        }
        // XH_GPU_WIREFRAME: the backend's overlay as one more attachment.
        let mut overlay = false;
        let mut overlay_key = None;
        let depth_id = key.last().map_or(0, |d| d.0);
        if variant.wireframe
            && !targetless
            && samples == 1
            && targets.color.len() < 8
            && let Some((texture, clear, k)) = wire::attach(self.host, size, depth_id)
        {
            overlay_key = Some(k);
            let i = targets.color.len();
            // SAFETY: one of eight attachments.
            let a = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(i) };
            a.setTexture(Some(&texture));
            a.setLoadAction(if clear {
                MTLLoadAction::Clear
            } else {
                MTLLoadAction::Load
            });
            // (Clay: the sky where nothing was drawn.)
            a.setClearColor(if wire::clay() {
                MTLClearColor {
                    red: 0.62,
                    green: 0.70,
                    blue: 0.78,
                    alpha: 1.0,
                }
            } else {
                MTLClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 0.0,
                }
            });
            a.setStoreAction(MTLStoreAction::Store);
            variant.color[i] = wire::OVERLAY_FORMAT.0;
            overlay = true;
        }
        // XH_GPU_LIT: the G-buffer (six targets and a depth buffer, an sRGB
        // albedo first) gives the stand-in ambient its surface colours.
        if super::lit::enabled()
            && targets.color.len() == 6
            && targets.depth.is_some()
            && let Some(Some(t)) = targets.color.first()
            && t.format == MTLPixelFormat::RGBA8Unorm_sRGB
        {
            super::lit::note_albedo(&t.view);
        }
        let mut dump = Vec::new();
        if super::dump::active(self.frame) && samples == 1 {
            for (index, target) in targets.color.iter().enumerate() {
                let Some(t) = target else { continue };
                if t.texture.depth > 1 {
                    continue;
                }
                let (width, height) = t.size();
                dump.push(super::dump::Attached {
                    view: t.view.clone(),
                    format: t.format,
                    level: t.level,
                    slice: t.slice,
                    width,
                    height,
                    index,
                    origin: None,
                });
            }
        }
        // (`XH_GPU_DEPTH_TWIN`: a twinned depth target gets its plane from
        // the twin first, in a pass of its own.)
        if let Some(t) = &targets.depth
            && let Some(twin) = t.texture.twin.as_ref()
        {
            let host = self.host;
            // (A dumped frame: the twin's codes, and the plane as the pass
            // then finds it.)
            let dumped = super::dump::active(self.frame).then(|| {
                let (width, height) = t.size();
                let frame = self.frame;
                let twin = super::dump::Attached {
                    view: twin.uint.clone(),
                    format: MTLPixelFormat::R16Uint,
                    level: 0,
                    slice: 0,
                    width,
                    height,
                    index: 0,
                    origin: None,
                };
                let plane = super::dump::Attached {
                    view: t.view.clone(),
                    format: t.format,
                    level: t.level,
                    slice: t.slice,
                    width,
                    height,
                    index: 1,
                    origin: None,
                };
                (frame, twin, plane)
            });
            if let Some(commands) = self.commands_raw() {
                let drawn = super::plane::draw(host, commands, t);
                if let Some((frame, twin, plane)) = dumped {
                    super::dump::after_pass(
                        host,
                        commands,
                        format!("frame {frame} class plane: twin 0, depth plane 1 (drawn {drawn})"),
                        vec![twin, plane],
                    );
                }
            }
        }
        {
            let host = self.host;
            super::gputime::render_pass(
                &mut self.samples,
                &host.device,
                self.encoder_n + 1,
                super::gputime::Kind::Render,
                super::gputime::targets_text(targets),
                folded.len() as u32,
                &descriptor,
            );
        }
        self.passes.push((
            self.encoder_n + 1,
            super::passdesc::describe(&descriptor, self.frame),
        ));
        let Some(encoder) = self
            .commands_raw()
            .and_then(|c| c.renderCommandEncoderWithDescriptor(&descriptor))
        else {
            self.pending_clears = folded;
            self.flush_clears();
            return Err("Metal made no render pass");
        };
        self.label(&*encoder, "render");
        for t in all() {
            t.texture.host_wrote();
        }
        if let Some(t) = &targets.depth {
            t.texture.mark_depth_ahead();
        }
        add(&C.passes, 1);
        add(&C.draw_passes, 1);
        self.pass = Some(Pass {
            encoder,
            key,
            variant,
            size,
            depth,
            stencil,
            overlay,
            overlay_key,
            overlay_draws: 0,
            dump,
            resident: heaps::IdSet::default(),
            heaps_set: [[0; 2]; 3],
            last: None,
            bound: [None, None, None],
            table_heaps: [[0; 2]; 3],
            table_groups_seen: Default::default(),
        });
        Ok(())
    }

    /// Lean wireframe-only render pass: attaches ONLY the single RGBA8 overlay
    /// as colour attachment 0 plus the pass's depth/stencil target, skipping
    /// all title colour attachments (zero G-buffer load/store/write bandwidth).
    /// Keyed by `(size, depth)` so consecutive passes over the same depth buffer
    /// stay in a single Metal render pass.
    fn pass_wireframe(&mut self, targets: &Targets) -> Result<(), Skip> {
        let all = || targets.color.iter().flatten().chain(&targets.depth);
        let Some(first) = all().next() else {
            return Err("a draw without render targets");
        };
        let (samples, mut size) = (first.texture.samples, first.size());
        for t in all() {
            if t.texture.samples != samples {
                return Err("render targets of different sample counts");
            }
            let (w, h) = t.size();
            size = (size.0.min(w), size.1.min(h));
        }
        if samples != 1 || !wire::shaped_as_the_plane(size) {
            return Err(
                "a pass outside the wireframe view (shadow map, probe or offscreen target)",
            );
        }
        if wire::world_started() && targets.depth.is_none() {
            return Err("a pass without a depth target (left out of the wireframe view)");
        }
        if let Some(t) = &targets.depth
            && !matches!(t.texture.format.class, Class::Depth | Class::DepthStencil)
        {
            return Err("a depth target that is not a depth texture on the host");
        }
        let depth_key = match &targets.depth {
            Some(t) => (
                std::sync::Arc::as_ptr(&t.texture) as usize,
                t.level,
                t.slice,
                0,
            ),
            None => (0, 0, 0, 0),
        };
        let key = vec![(0, size.0, size.1, 1), depth_key];
        if self.pass.as_ref().is_some_and(|p| p.key == key) && self.pending_clears.is_empty() {
            return Ok(());
        }
        self.end_pass();
        self.split_if_full();
        let depth_view = targets
            .depth
            .as_ref()
            .map_or(0, |t| Retained::as_ptr(&t.view.0) as usize);
        let mut folded: Vec<super::exec::PendingClear> = Vec::new();
        if !self.pending_clears.is_empty() {
            let twin = targets
                .depth
                .as_ref()
                .is_some_and(|t| t.texture.twin.is_some());
            let (mine, others): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending_clears)
                .into_iter()
                .partition(|p| {
                    let (k, view) = p.key();
                    p.depth.is_some()
                        && !twin
                        && depth_key.0 != 0
                        && k == depth_key
                        && view == depth_view
                });
            self.pending_clears = others;
            self.flush_clears();
            for p in mine {
                let k = p.key();
                folded.retain(|q| q.key() != k);
                folded.push(p);
            }
        }
        let Some((texture, clear, overlay_key)) = wire::attach(self.host, size, depth_key.0) else {
            return Err("a pass outside the wireframe view (no overlay)");
        };
        let descriptor = MTLRenderPassDescriptor::new();
        let mut variant = Variant {
            color: [0; 8],
            title_targets: 0,
            depth: 0,
            stencil: 0,
            samples: 1,
            wireframe: true,
            continuation: false,
        };
        // SAFETY: attachment 0 exists.
        let a = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&texture));
        a.setLoadAction(if clear {
            MTLLoadAction::Clear
        } else {
            MTLLoadAction::Load
        });
        a.setClearColor(if wire::clay() {
            MTLClearColor {
                red: 0.62,
                green: 0.70,
                blue: 0.78,
                alpha: 1.0,
            }
        } else {
            MTLClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            }
        });
        a.setStoreAction(MTLStoreAction::Store);
        variant.color[0] = wire::OVERLAY_FORMAT.0;
        let (mut depth, mut stencil) = (false, false);
        if let Some(t) = &targets.depth {
            let held = folded.iter().find_map(|p| p.depth);
            let a = descriptor.depthAttachment();
            a.setTexture(Some(&t.view));
            a.setLevel(t.level as usize);
            a.setSlice(t.slice as usize);
            a.setLoadAction(MTLLoadAction::Load);
            if let Some((flags, value, _)) = held
                && flags & 1 != 0
            {
                a.setLoadAction(MTLLoadAction::Clear);
                a.setClearDepth(f64::from(value));
            }
            a.setStoreAction(MTLStoreAction::Store);
            variant.depth = t.format.0;
            depth = true;
            if t.texture.format.class == Class::DepthStencil {
                let a = descriptor.stencilAttachment();
                a.setTexture(Some(&t.view));
                a.setLevel(t.level as usize);
                a.setSlice(t.slice as usize);
                a.setLoadAction(MTLLoadAction::Load);
                if let Some((flags, _, value)) = held
                    && flags & 2 != 0
                {
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setClearStencil(u32::from(value));
                }
                a.setStoreAction(MTLStoreAction::Store);
                variant.stencil = t.format.0;
                stencil = true;
            }
            if t.texture.twin.is_some() {
                let host = self.host;
                if let Some(commands) = self.commands_raw() {
                    let _ = super::plane::draw(host, commands, t);
                }
            }
        }
        {
            let host = self.host;
            super::gputime::render_pass(
                &mut self.samples,
                &host.device,
                self.encoder_n + 1,
                super::gputime::Kind::Render,
                super::gputime::targets_text(targets),
                folded.len() as u32,
                &descriptor,
            );
        }
        self.passes.push((
            self.encoder_n + 1,
            super::passdesc::describe(&descriptor, self.frame),
        ));
        let Some(encoder) = self
            .commands_raw()
            .and_then(|c| c.renderCommandEncoderWithDescriptor(&descriptor))
        else {
            self.pending_clears = folded;
            self.flush_clears();
            return Err("Metal made no render pass");
        };
        self.label(&*encoder, "render");
        if let Some(t) = &targets.depth {
            t.texture.host_wrote();
            t.texture.mark_depth_ahead();
        }
        add(&C.passes, 1);
        add(&C.draw_passes, 1);
        self.pass = Some(Pass {
            encoder,
            key,
            variant,
            size,
            depth,
            stencil,
            overlay: true,
            overlay_key: Some(overlay_key),
            overlay_draws: 0,
            dump: Vec::new(),
            resident: heaps::IdSet::default(),
            heaps_set: [[0; 2]; 3],
            last: None,
            bound: [None, None, None],
            table_heaps: [[0; 2]; 3],
            table_groups_seen: Default::default(),
        });
        Ok(())
    }

    /// Binds what one stage reads: the heaps, its argument buffer, and
    /// names what its tables' entries point at to the encoder.
    fn bind(
        &mut self,
        encoder: &Encoder<'_>,
        on: Table,
        shader: &MetalShader,
        record: &DrawCall<'_>,
        heaps: &Heaps,
        resident: &mut heaps::IdSet,
        threads_x: u32,
    ) -> Result<(), Skip> {
        let _g0 = super::g0::scope(super::g0::BIND);
        if !super::g0::bind_timers() {
            return self.bind_now(encoder, on, shader, record, heaps, resident, threads_x);
        }
        let started = std::time::Instant::now();
        let bound = self.bind_now(encoder, on, shader, record, heaps, resident, threads_x);
        let ns = started.elapsed().as_nanos() as u64;
        add(&C.bind_micros, ns / 1000);
        split::add_ns(
            if on == Table::Compute {
                split::BIND_DISPATCH
            } else {
                split::BIND_DRAW
            },
            ns,
        );
        split::program(addr(shader), &shader.hash, on == Table::Compute, ns);
        bound
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_now(
        &mut self,
        encoder: &Encoder<'_>,
        on: Table,
        shader: &MetalShader,
        record: &DrawCall<'_>,
        heaps: &Heaps,
        resident: &mut heaps::IdSet,
        threads_x: u32,
    ) -> Result<(), Skip> {
        let host = self.host;
        let root = record.root();
        // (Sub-steps timed in nanoseconds for the "Metal binding" line.)
        let mut lap_at = super::g0::bind_timers().then(std::time::Instant::now);
        let mut lap = |counter: &std::sync::atomic::AtomicU64| {
            let Some(at) = lap_at else { return };
            let now = std::time::Instant::now();
            add(counter, (now - at).as_nanos() as u64);
            lap_at = Some(now);
        };
        add(&C.bind_calls, 1);
        let resident_calls = std::cell::Cell::new(0u64);
        // (`XH_GPU_FLOW`: what the stage is bound to read and write.)
        let flow = super::flow::on().then(|| format!("{} {}", shader.stage.name(), shader.hash));
        if super::dump::watch_writable() {
            super::dump::BINDING.store(
                u64::from_str_radix(&shader.hash, 16).unwrap_or(0),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        if let Some(program) = &flow {
            super::flow::call(program, shader.picks_from_heap);
        }
        let views_key = heaps
            .views
            .as_ref()
            .map_or(0, |m| std::sync::Arc::as_ptr(m) as usize);
        let samplers_key = heaps
            .samplers
            .as_ref()
            .map_or(0, |m| std::sync::Arc::as_ptr(m) as usize);
        let same =
            bind_same() && state_filter() && flow.is_none() && !super::dump::active(self.frame);
        let wanted = same.then(|| Bound {
            shader: addr(shader),
            heaps: [views_key, samplers_key],
            threads_x,
            root: root.clone(),
        });
        if let Some(wanted) = &wanted {
            let last = match on {
                Table::Compute => self.compute_set.bound.as_ref(),
                table => self
                    .pass
                    .as_ref()
                    .and_then(|p| p.bound[table as usize].as_ref()),
            };
            if last == Some(wanted) {
                add(&C.bind_same_hits, 1);
                lap(&C.bind_prelude_nanos);
                return Ok(());
            }
        }
        let bound = self.bind_fresh(
            encoder,
            on,
            shader,
            record,
            heaps,
            resident,
            threads_x,
            flow,
            &mut lap,
            &resident_calls,
        );
        // (What the encoder now holds for the stage: the call's bindings, or
        // nothing known after a call that failed part way.)
        let now = if bound.is_ok() { wanted } else { None };
        match on {
            Table::Compute => self.compute_set.bound = now,
            table => {
                if let Some(p) = self.pass.as_mut() {
                    p.bound[table as usize] = now;
                }
            }
        }
        bound
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_fresh(
        &mut self,
        encoder: &Encoder<'_>,
        on: Table,
        shader: &MetalShader,
        record: &DrawCall<'_>,
        heaps: &Heaps,
        resident: &mut heaps::IdSet,
        threads_x: u32,
        flow: Option<String>,
        lap: &mut impl FnMut(&std::sync::atomic::AtomicU64),
        resident_calls: &std::cell::Cell<u64>,
    ) -> Result<(), Skip> {
        let host = self.host;
        let root = record.root();
        let mut dirty_depth_twins = std::mem::take(&mut self.dirty_depth_twins);
        let mut extra_scope = 0u8;
        let mut name = |resident: &mut heaps::IdSet, used: &Use| match used {
            Use::Texture(texture, writes) => {
                if *writes {
                    super::dump::note_uav(texture);
                } else {
                    super::dump::note_read(texture);
                }
                if resident.insert(Retained::as_ptr(&texture.0) as usize | usize::from(*writes)) {
                    resident_calls.set(resident_calls.get() + 1);
                    {
                        let _g0 = super::g0::scope(super::g0::NAME_RESIDENT);
                        encoder.resident(on, ProtocolObject::from_ref(&*texture.0), *writes);
                    }
                }
            }
            Use::DepthTwinUav(host_tex, view) => {
                super::dump::note_uav(view);
                if resident.insert(Retained::as_ptr(&view.0) as usize | 1) {
                    resident_calls.set(resident_calls.get() + 1);
                    {
                        let _g0 = super::g0::scope(super::g0::NAME_RESIDENT);
                        encoder.resident(on, ProtocolObject::from_ref(&*view.0), true);
                    }
                }
                if !dirty_depth_twins
                    .iter()
                    .any(|t| std::sync::Arc::ptr_eq(t, host_tex))
                {
                    dirty_depth_twins.push(host_tex.clone());
                }
            }
            Use::ArenaBuffer | Use::ResidentTexture => {}
            Use::ArenaTyped(view, writes) => {
                if *writes {
                    extra_scope |= super::exec::SCOPE_TEXTURES;
                }
                if resident.insert(Retained::as_ptr(&view.0) as usize | usize::from(*writes)) {
                    resident_calls.set(resident_calls.get() + 1);
                    {
                        let _g0 = super::g0::scope(super::g0::NAME_RESIDENT);
                        encoder.resident(on, ProtocolObject::from_ref(&*view.0), *writes);
                    }
                }
            }
            Use::Buffer(buffer, writes) | Use::Typed(buffer, _, writes) => {
                if resident.insert(Retained::as_ptr(&buffer.0) as usize | usize::from(*writes)) {
                    resident_calls.set(resident_calls.get() + 1);
                    {
                        let _g0 = super::g0::scope(super::g0::NAME_RESIDENT);
                        encoder.resident(on, ProtocolObject::from_ref(&*buffer.0), *writes);
                    }
                }
                if let Use::Typed(_, view, writes) = used {
                    if *writes {
                        extra_scope |= super::exec::SCOPE_TEXTURES;
                    }
                    if resident.insert(Retained::as_ptr(&view.0) as usize | usize::from(*writes)) {
                        {
                            let _g0 = super::g0::scope(super::g0::NAME_RESIDENT);
                            encoder.resident(on, ProtocolObject::from_ref(&*view.0), *writes);
                        }
                    }
                }
            }
        };
        super::direct::init(host);
        // The heaps; and what their empty entries point at.
        let nothing = self.nothing().ok_or("Metal made no buffer")?;
        if let Some(nulls) = heaps::nulls(host)
            && resident.insert(1 << 62 | (on as usize) << 56)
        {
            {
                let _g0 = super::g0::scope(super::g0::NAME_RESIDENT);
                encoder.resident(on, ProtocolObject::from_ref(&*nulls.buffer.0), true);
            }
            encoder.resident(
                on,
                ProtocolObject::from_ref(&*nulls.texture.0),
                on == Table::Compute,
            );
        }
        let views = heaps.views.as_ref().map_or(&nothing, |m| &m.buffer);
        if let Some(mirror) = &heaps.samplers {
            let _g0 = super::g0::scope(super::g0::BIND_SAMPLERS);
            mirror.sync_samplers(host, self.epoch);
        }
        let samplers = heaps.samplers.as_ref().map_or(&nothing, |m| &m.buffer);
        // (Left out where the encoder has them there from the call before.)
        let pair = [
            addr::<ProtocolObject<dyn MTLBuffer>>(views),
            addr::<ProtocolObject<dyn MTLBuffer>>(samplers),
        ];
        let set = match on {
            _ if !state_filter() => None,
            Table::Compute => Some(&mut self.compute_set.heaps),
            table => self.pass.as_mut().map(|p| &mut p.heaps_set[table as usize]),
        };
        if set.is_none_or(|was| std::mem::replace(was, pair) != pair) {
            encoder.buffer(on, views, 0, 0);
            encoder.buffer(on, samplers, 0, 1);
        }
        // A direct-bind program (`super::direct`): at buffer 0 the root block in place
        // of the mirror: where the title's own heap of view records is for the GPU, the
        // page table, the texture table, the first page and the zeros.
        if shader.direct() {
            let (pages, textures, null) =
                super::direct::bind_tables().ok_or("direct bind: its tables are not made")?;
            // (No view heap set: the program's records read as the host's zeros, which hold no record.)
            let heap = match &heaps.views {
                Some(mirror) => Some(
                    super::direct::heap_buffer(host, mirror.start_handle(), mirror.title_bytes())
                        .ok_or(
                        "direct bind: the title's view heap lies in memory Metal does not wrap",
                    )?,
                ),
                None => None,
            };
            let root: [u64; 5] = [
                heap.as_ref().map_or(null, |h| h.1),
                pages.gpuAddress(),
                textures.gpuAddress(),
                super::direct::page0(),
                null,
            ];
            for b in heap.iter().map(|h| &h.0).chain([pages, textures]) {
                if resident.insert(Retained::as_ptr(&b.0) as usize | (on as usize) << 57) {
                    encoder.resident(on, ProtocolObject::from_ref(&*b.0), false);
                }
            }
            let pointer = NonNull::from(&root).cast();
            // SAFETY: Metal copies the 40 bytes at this call.
            unsafe {
                match (encoder, on) {
                    (Encoder::Render(e), Table::Vertex) => {
                        e.setVertexBytes_length_atIndex(pointer, 40, 0)
                    }
                    (Encoder::Render(e), Table::Fragment) => {
                        e.setFragmentBytes_length_atIndex(pointer, 40, 0)
                    }
                    (Encoder::Render(e), _) => e.setMeshBytes_length_atIndex(pointer, 40, 0),
                    (Encoder::Compute(e), _) => e.setBytes_length_atIndex(pointer, 40, 0),
                }
            }
            // (The next program of the old binding on this stage sets the mirror again.)
            match on {
                Table::Compute => self.compute_set.heaps = [0; 2],
                table => {
                    if let Some(p) = self.pass.as_mut() {
                        p.heaps_set[table as usize] = [0; 2];
                    }
                }
            }
            super::direct::bound();
        }
        lap(&C.bind_prelude_nanos);
        // What its tables name, cached per `(shader, root_slot, table_base)` on this encoder.
        let dump_active = super::dump::active(self.frame);
        let memo = bind_memo() && flow.is_none() && !dump_active;
        let cur_kept_gen = super::buffers::kept_generation();
        if self.bind_memo_kept_gen != cur_kept_gen {
            self.bind_memo.clear();
            self.bind_memo_kept_gen = cur_kept_gen;
            // (Stage 3: and what was named once for this encoder is asked about again, as
            // the memo's entries are: a kept buffer was let go, a typed view may lie over it.)
            self.direct_encoder = (0, 0);
        }
        let cur_staled = super::textures::STALED.load(std::sync::atomic::Ordering::Relaxed);
        let group_cache = memo && state_filter();
        let allow_resident_tex = flow.is_none() && !dump_active;
        let shader_ptr = addr(shader);
        let heaps_pair = [
            heaps
                .views
                .as_ref()
                .map_or(0, |m| std::sync::Arc::as_ptr(m) as usize),
            heaps
                .samplers
                .as_ref()
                .map_or(0, |m| std::sync::Arc::as_ptr(m) as usize),
        ];
        let mut seen = if group_cache {
            match on {
                Table::Compute => {
                    if self.compute_set.table_heaps != heaps_pair {
                        self.compute_set.table_heaps = heaps_pair;
                        self.compute_set.table_groups_seen.clear();
                    }
                    std::mem::take(&mut self.compute_set.table_groups_seen)
                }
                table => {
                    if let Some(p) = self.pass.as_mut() {
                        if p.table_heaps[table as usize] != heaps_pair {
                            p.table_heaps[table as usize] = heaps_pair;
                            p.table_groups_seen[table as usize].clear();
                        }
                        std::mem::take(&mut p.table_groups_seen[table as usize])
                    } else {
                        Default::default()
                    }
                }
            }
        } else {
            Default::default()
        };
        let mut entries = 0u64;
        let mut hits = 0u64;
        let mut group_hits = 0u64;
        let mut saw_depth_twin = false;
        let mut saw_typed_uav = false;
        let mut pending_groups = [((0usize, 0u8, 0u64)); 8];
        let mut pending_len = 0usize;
        let mut view_misses = std::mem::take(&mut self.bind_view_misses);
        let mut sampler_misses = std::mem::take(&mut self.bind_sampler_misses);
        let mut batch_out = std::mem::take(&mut self.bind_batch_out);
        view_misses.clear();
        sampler_misses.clear();
        // (`XH_GPU_DIRECT_BIND=stage3`: once the first program that picks from the heap runs,
        // the bind does nothing for a buffer view (its slab is resident from the record that
        // names it) and asks the mirror of the ids' own heap, not the mirror of the title's,
        // about the textures and typed buffers its slots name. Before that — front end and
        // intro video — Stage 3 stays on Stage 2's `by_page` bind.)
        let s3_mode = shader.direct() && super::direct::stage3();
        let went_live = s3_mode
            && (shader.picks_from_heap || heap_sync_test())
            && super::direct::picking(self.frame);
        let s3 = s3_mode && super::direct::ever_picked();
        let ids = if s3 { heaps::of_ids(host) } else { None };
        if went_live && let Some(ids) = ids {
            let key = std::sync::Arc::as_ptr(ids) as usize;
            self.heaps_synced.remove(&key);
            self.heaps_synced_set.remove(&key);
            resident.remove(&(key | 1 << 63));
        }
        // (Stage 3: this encoder's number, for the views a bind names once an encoder
        // (`direct::settle_named`). A new encoder has a new set of what is named and, as a
        // rule, another address; either one differing gives a new number, so a number is
        // never carried over to another encoder.)
        let serial = if s3 {
            let address = encoder.address();
            if resident.insert(1 << 61) || self.direct_encoder.0 != address {
                self.direct_encoder = (address, super::direct::encoder_serial());
            }
            self.direct_encoder.1
        } else {
            0
        };
        if s3 {
            super::direct::look_at_allocated(host);
        }
        let by_page = shader.direct() && !super::direct::walks() && !s3;
        let table_strides = s3 && shader.picks_from_heap && super::direct::table_strides();
        let g0_walk = super::g0::scope(super::g0::BIND_WALK);
        for group in &shader.table_groups {
            let Some(base) = table(root, group.slot) else {
                continue;
            };
            let gkey = (shader_ptr, group.slot, base);
            if group_cache && let Some(&gscope) = seen.get(&gkey) {
                group_hits += 1;
                // (The words all the same: a table seen before at this place has been
                // written again by the title since, when its ring came round; the
                // programs read the records as they are now, and the words go with them.)
                if table_strides {
                    for u in &group.entries {
                        if u.kind != ResourceType::Sampler {
                            super::direct::stride_at_bind(
                                base + u64::from(u.table_offset_dwords) * 4,
                            );
                        }
                    }
                }
                if gscope != 0 {
                    saw_typed_uav = true;
                }
                continue;
            }
            let mut group_depth_twin = false;
            for u in &group.entries {
                let handle = base + u64::from(u.table_offset_dwords) * 4;
                if let Some(program) = &flow
                    && let Some(resource) = super::flow::view(handle)
                {
                    super::flow::uses(program, &resource, u.kind == ResourceType::Uav);
                }
                let is_sampler = u.kind == ResourceType::Sampler;
                // (`XH_GPU_DIRECT_BIND`, step iii: a direct-bind program resolves its buffer
                // views itself; the bind names the slab of each view's 64 KiB page to the
                // encoder once and looks nothing up in the mirror. Textures and typed
                // buffers go on as before.)
                if by_page && !is_sampler {
                    match super::direct::slot(handle) {
                        super::direct::Slot::Nothing => continue,
                        super::direct::Slot::Buffer {
                            at,
                            len,
                            writes,
                            page,
                        } => {
                            super::direct::page_clear::bind_reads(page);
                            // (`XH_GPU_PAGE_SERVE_AT_BIND=1`: nothing in the page table for the page:
                            // the arena serves the view and its slab is named here.)
                            if super::direct::page_serve::unserved(page)
                                && super::direct::page_serve::on()
                            {
                                if let Some(view) = super::direct::page_serve::serve(
                                    host,
                                    &shader.hash,
                                    at,
                                    len.max(1),
                                    page,
                                ) {
                                    resident.insert(super::direct::page_key(page, writes));
                                    resident_calls.set(resident_calls.get() + 1);
                                    encoder.resident(
                                        on,
                                        ProtocolObject::from_ref(&*view.buffer.0),
                                        writes,
                                    );
                                }
                            }
                            super::direct::front_reads::note(
                                &shader.hash,
                                on as u8,
                                handle,
                                at,
                                len,
                                page,
                            );
                            // (Held resident by the submission, or named to this encoder: once.)
                            if !self.views.page_pinned(page)
                                && resident.insert(super::direct::page_key(page, writes))
                            {
                                match self
                                    .views
                                    .of(host, at as usize, len.max(1) as usize, writes)
                                {
                                    Some(view) if !view.copy => {
                                        if !self.views.pin(host, &view, page) {
                                            resident_calls.set(resident_calls.get() + 1);
                                            encoder.resident(
                                                on,
                                                ProtocolObject::from_ref(&*view.buffer.0),
                                                writes,
                                            );
                                        }
                                        super::direct::page_named(
                                            &shader.hash,
                                            handle,
                                            at,
                                            page,
                                            view.buffer.gpuAddress() + view.offset as u64,
                                        );
                                    }
                                    _ => super::direct::not_wrapped(&shader.hash, handle, at, len),
                                }
                            }
                            continue;
                        }
                        super::direct::Slot::Other => {}
                    }
                }
                let (mirror, index) = if s3 && !is_sampler {
                    // (Stage 3. A constant buffer view is a plain buffer: nothing. Else the
                    // record says what the slot holds: a texture view's or typed buffer
                    // view's id is stamped as read in this frame, and only one a bind has
                    // something to do for goes on to the ids' mirror below.)
                    // (A typed view's integer flags are read from the side buffer of stride
                    // words by slot; the title's own copy put the record here, so nothing
                    // wrote this slot's word: `direct::stride_at_bind`, for every slot of
                    // the table, whatever it holds.)
                    if table_strides
                        && let Some((was, now)) = super::direct::stride_at_bind(handle)
                        && u.kind != ResourceType::Cbv
                        && was & victory_shader::emit::VIEW_INTEGER != 0
                        && now & victory_shader::emit::VIEW_INTEGER == 0
                    {
                        super::direct::stride_left_over(
                            &shader.hash,
                            format_args!(
                                "root {} +{} {:?}",
                                group.slot,
                                u.table_offset_dwords * 4,
                                u.kind
                            ),
                            handle,
                            was,
                            now,
                        );
                    }
                    if u.kind == ResourceType::Cbv {
                        continue;
                    }
                    let (Some(ids), Some(id)) = (ids, super::direct::texture_slot(handle)) else {
                        continue;
                    };
                    ids.used(id, self.frame);
                    if !super::direct::attention(id, self.frame, serial) {
                        continue;
                    }
                    (ids, id)
                } else {
                    let mirror = if is_sampler {
                        &heaps.samplers
                    } else {
                        &heaps.views
                    };
                    let Some(mirror) = mirror else { continue };
                    let Some(index) = mirror.index(handle) else {
                        continue;
                    };
                    if !is_sampler {
                        mirror.used(index, self.frame);
                    }
                    (mirror, index)
                };
                entries += 1;
                if memo {
                    let key = (std::sync::Arc::as_ptr(mirror) as usize, index);
                    let desc_key = mirror.key(index);
                    if let Some(&(cached_key, valid_stale, ref known)) = self.bind_memo.get(&key)
                        && cached_key == desc_key
                        && (valid_stale == u64::MAX || valid_stale == cur_staled)
                    {
                        hits += 1;
                        // (Stage 3: the memo says the view's entry is current and needs nothing
                        // named: the next binds of this frame skip it.)
                        if s3 && !is_sampler && matches!(known, Some(Use::ResidentTexture)) {
                            super::direct::settle(index, Some(self.frame));
                        }
                        if let Some(used) = known {
                            if matches!(used, Use::DepthTwinUav(..)) {
                                group_depth_twin = true;
                                saw_depth_twin = true;
                            }
                            if matches!(used, Use::Typed(_, _, true) | Use::ArenaTyped(_, true)) {
                                saw_typed_uav = true;
                            }
                            name(resident, used);
                        }
                        // (Stage 3: what the view reads is named for this encoder now.)
                        if s3 && !is_sampler && named_once(known.as_ref()) {
                            super::direct::settle_named(index, self.frame, serial);
                        }
                        // (A direct-bind program reads the texture table: put right here.)
                        if by_page
                            && !is_sampler
                            && let Some(entry) = mirror.entry(index)
                        {
                            super::direct::repair(handle, entry);
                        }
                        continue;
                    }
                    if is_sampler {
                        sampler_misses.push((index, desc_key));
                    } else {
                        view_misses.push((index, desc_key));
                    }
                } else {
                    let desc_key = mirror.key(index);
                    if is_sampler {
                        sampler_misses.push((index, desc_key));
                    } else {
                        view_misses.push((index, desc_key));
                    }
                }
            }
            if group_cache && !group_depth_twin && pending_len < pending_groups.len() {
                pending_groups[pending_len] = gkey;
                pending_len += 1;
            }
        }
        // (The walk over the tables' entries apart from the making of the
        // entries the memo did not answer: `bind_tables_walk_ms`.)
        drop(g0_walk);
        lap(&C.bind_walk_nanos);
        let view_mirror = if s3 { ids } else { heaps.views.as_ref() };
        if !view_misses.is_empty()
            && let Some(mirror) = view_mirror
        {
            let mirror_ptr = std::sync::Arc::as_ptr(mirror) as usize;
            batch_out.clear();
            {
                let _g0 = super::g0::scope(super::g0::BIND_VIEW_BATCH);
                mirror.sync_batch(
                    host,
                    &mut self.views,
                    (self.epoch, self.frame),
                    &view_misses,
                    true,
                    allow_resident_tex,
                    &mut batch_out,
                );
            }
            let _g0 = super::g0::scope(super::g0::BIND_AFTER_BATCH);
            for (index, desc_key, used) in batch_out.drain(..) {
                if by_page && let Some(entry) = mirror.entry(index) {
                    super::direct::repair(mirror.handle_of(index), entry);
                }
                let is_depth_twin = matches!(&used, Some(Use::DepthTwinUav(..)));
                if let Some(used) = &used {
                    if is_depth_twin {
                        saw_depth_twin = true;
                    }
                    if matches!(used, Use::Typed(_, _, true) | Use::ArenaTyped(_, true)) {
                        saw_typed_uav = true;
                    }
                    name(resident, used);
                }
                if s3 && memo && named_once(used.as_ref()) {
                    super::direct::settle_named(index, self.frame, serial);
                }
                if memo && !is_depth_twin {
                    let valid_stale = match &used {
                        Some(
                            Use::ArenaBuffer
                            | Use::Buffer(..)
                            | Use::Typed(..)
                            | Use::ArenaTyped(..),
                        ) => u64::MAX,
                        None if desc_key == 0 => u64::MAX,
                        _ => cur_staled,
                    };
                    self.bind_memo
                        .insert((mirror_ptr, index), (desc_key, valid_stale, used));
                }
            }
        }
        if !sampler_misses.is_empty()
            && let Some(mirror) = &heaps.samplers
        {
            let mirror_ptr = std::sync::Arc::as_ptr(mirror) as usize;
            batch_out.clear();
            let _g0 = super::g0::scope(super::g0::BIND_SAMPLERS);
            mirror.sync_batch(
                host,
                &mut self.views,
                (self.epoch, self.frame),
                &sampler_misses,
                true,
                false,
                &mut batch_out,
            );
            for (index, desc_key, used) in batch_out.drain(..) {
                if let Some(used) = &used {
                    name(resident, used);
                }
                if memo {
                    self.bind_memo
                        .insert((mirror_ptr, index), (desc_key, u64::MAX, used));
                }
            }
        }
        self.bind_view_misses = view_misses;
        self.bind_sampler_misses = sampler_misses;
        self.bind_batch_out = batch_out;
        // (`XH_GPU_WATCH_BIND=<program hashes>`: what this program's table slots
        // hold now, kept for a failed command buffer's report.)
        if heaps::watch_bind_on(&shader.hash)
            && let Some(mirror) = &heaps.views
        {
            let mut watched = Vec::new();
            for group in &shader.table_groups {
                let Some(base) = table(root, group.slot) else {
                    continue;
                };
                for u in group
                    .entries
                    .iter()
                    .filter(|u| u.kind != ResourceType::Sampler)
                {
                    if let Some(index) = mirror.index(base + u64::from(u.table_offset_dwords) * 4) {
                        watched.push((
                            mirror.clone(),
                            index,
                            format!(
                                "root {} +{} {:?}",
                                group.slot,
                                u.table_offset_dwords * 4,
                                u.kind
                            ),
                        ));
                    }
                    if group.slot == 0
                        && u.table_offset_dwords * 4 == 768
                        && matches!(
                            shader.hash.as_str(),
                            "c4183d3cbee28e8e" | "e4a9f58e3acfcf7b"
                        )
                    {
                        heaps::watch_decal_sets(
                            super::exec::in_flight::last() + 1,
                            self.frame,
                            self.encoder_n,
                            &shader.hash,
                            mirror,
                            base + u64::from(u.table_offset_dwords) * 4,
                        );
                    }
                }
            }
            heaps::watch_bind_note(
                super::exec::in_flight::last() + 1,
                self.frame,
                self.encoder_n,
                &shader.hash,
                watched,
            );
        }
        // (`XH_GPU_DIRECT_AUDIT`: the listed programs' table slots as they will read them, after the bind has done its part.)
        if shader.direct() && super::direct::audited(&shader.hash) {
            for group in &shader.table_groups {
                let Some(base) = table(root, group.slot) else {
                    continue;
                };
                for u in group
                    .entries
                    .iter()
                    .filter(|u| u.kind != ResourceType::Sampler)
                {
                    let handle = base + u64::from(u.table_offset_dwords) * 4;
                    let ids_entry = ids.and_then(|m| {
                        super::direct::texture_slot(handle).and_then(|id| m.entry(id))
                    });
                    super::direct::audit_slot(
                        &shader.hash,
                        format_args!(
                            "root {} +{} {:?}",
                            group.slot,
                            u.table_offset_dwords * 4,
                            u.kind
                        ),
                        handle,
                        ids_entry,
                    );
                }
            }
        }
        let typed_flag = if saw_typed_uav {
            super::exec::SCOPE_TEXTURES
        } else {
            0
        };
        if group_cache {
            if !saw_depth_twin {
                for &gkey in &pending_groups[..pending_len] {
                    seen.insert(gkey, typed_flag);
                }
            }
            match on {
                Table::Compute => self.compute_set.table_groups_seen = seen,
                table => {
                    if let Some(p) = self.pass.as_mut() {
                        p.table_groups_seen[table as usize] = seen;
                    }
                }
            }
        }
        if group_hits != 0 {
            add(&C.bind_same_hits, group_hits);
        }
        add(&C.bind_table_entries, entries);
        add(&C.bind_memo_hits, hits);
        lap(&C.bind_tables_nanos);
        // Buffers it picks from the whole heap: when the CPU knows every
        // index at this call, exactly those slots.
        let heap_started = split::now();
        // (Stage 3: of the views a program picks from the heap by an index the CPU can work
        // out, a buffer view needs nothing; a texture's or typed buffer's id is stamped
        // and, where a bind has something to do for it, asked of the ids' mirror.)
        if s3
            && let (Some(title), Some(ids)) = (&heaps.views, ids)
            && (shader.cpu_picks.is_some() || !shader.known_picks.is_empty())
        {
            let _g0 = super::g0::scope(super::g0::BIND_PICKS);
            let ids_ptr = std::sync::Arc::as_ptr(ids) as usize;
            let mut pick_misses = std::mem::take(&mut self.bind_view_misses);
            let mut pick_out = std::mem::take(&mut self.bind_batch_out);
            pick_misses.clear();
            let mut pick_range: PickRange = None;
            for pick in shader.cpu_picks.iter().flatten().chain(&shader.known_picks) {
                let Some(index) = pick_slot(pick, root, title, &mut pick_range) else {
                    continue;
                };
                let Some(id) = super::direct::texture_slot(title.handle_of(index)) else {
                    continue;
                };
                ids.used(id, self.frame);
                if !super::direct::attention(id, self.frame, serial) {
                    continue;
                }
                let desc_key = ids.key(id);
                if memo
                    && let Some(&(cached_key, valid_stale, ref known)) =
                        self.bind_memo.get(&(ids_ptr, id))
                    && cached_key == desc_key
                    && (valid_stale == u64::MAX || valid_stale == cur_staled)
                {
                    if let Some(used) = known {
                        name(resident, used);
                    }
                    if named_once(known.as_ref()) {
                        super::direct::settle_named(id, self.frame, serial);
                    }
                    continue;
                }
                pick_misses.push((id, desc_key));
            }
            if !pick_misses.is_empty() {
                pick_out.clear();
                ids.sync_batch(
                    host,
                    &mut self.views,
                    (self.epoch, self.frame),
                    &pick_misses,
                    true,
                    allow_resident_tex,
                    &mut pick_out,
                );
                for (index, desc_key, used) in pick_out.drain(..) {
                    let is_depth_twin = matches!(&used, Some(Use::DepthTwinUav(..)));
                    if let Some(used) = &used {
                        name(resident, used);
                    }
                    if memo && named_once(used.as_ref()) {
                        super::direct::settle_named(index, self.frame, serial);
                    }
                    if memo && !is_depth_twin {
                        let valid_stale = match &used {
                            Some(
                                Use::ArenaBuffer
                                | Use::Buffer(..)
                                | Use::Typed(..)
                                | Use::ArenaTyped(..),
                            ) => u64::MAX,
                            None if desc_key == 0 => u64::MAX,
                            _ => cur_staled,
                        };
                        self.bind_memo
                            .insert((ids_ptr, index), (desc_key, valid_stale, used));
                    }
                }
            }
            self.bind_view_misses = pick_misses;
            self.bind_batch_out = pick_out;
        }
        let exact = !s3
            && heap_picks_exact()
            && !heap_sync_test()
            && shader.cpu_picks.is_some()
            && heaps.views.is_some();
        if exact && let (Some(picks), Some(mirror)) = (&shader.cpu_picks, &heaps.views) {
            let _g0 = super::g0::scope(super::g0::BIND_PICKS);
            let t = split::now();
            let mirror_ptr = std::sync::Arc::as_ptr(mirror) as usize;
            let mut pick_misses = std::mem::take(&mut self.bind_view_misses);
            let mut pick_out = std::mem::take(&mut self.bind_batch_out);
            pick_misses.clear();
            let check = heap_sync_check();
            let mut all_indices = if check {
                Vec::with_capacity(picks.len())
            } else {
                Vec::new()
            };
            let mut pick_range: PickRange = None;
            for pick in picks {
                match pick_slot(pick, root, mirror, &mut pick_range) {
                    Some(index) => {
                        if check {
                            all_indices.push(index);
                        }
                        mirror.note_pick(index);
                        mirror.used(index, self.frame);
                        // (A direct-bind program's pick of a buffer view: by its page, as in the walk.)
                        if by_page {
                            let handle = mirror.handle_of(index);
                            match super::direct::slot(handle) {
                                super::direct::Slot::Nothing => continue,
                                super::direct::Slot::Buffer {
                                    at,
                                    len,
                                    writes,
                                    page,
                                } => {
                                    super::direct::page_clear::bind_reads(page);
                                    // (`XH_GPU_PAGE_SERVE_AT_BIND=1`: nothing in the page table for the page:
                                    // the arena serves the view and its slab is named here.)
                                    if super::direct::page_serve::unserved(page)
                                        && super::direct::page_serve::on()
                                    {
                                        if let Some(view) = super::direct::page_serve::serve(
                                            host,
                                            &shader.hash,
                                            at,
                                            len.max(1),
                                            page,
                                        ) {
                                            resident.insert(super::direct::page_key(page, writes));
                                            resident_calls.set(resident_calls.get() + 1);
                                            encoder.resident(
                                                on,
                                                ProtocolObject::from_ref(&*view.buffer.0),
                                                writes,
                                            );
                                        }
                                    }
                                    super::direct::front_reads::note(
                                        &shader.hash,
                                        on as u8,
                                        handle,
                                        at,
                                        len,
                                        page,
                                    );
                                    // (Held resident by the submission, or named to this encoder: once.)
                                    if !self.views.page_pinned(page)
                                        && resident.insert(super::direct::page_key(page, writes))
                                    {
                                        match self.views.of(
                                            host,
                                            at as usize,
                                            len.max(1) as usize,
                                            writes,
                                        ) {
                                            Some(view) if !view.copy => {
                                                if !self.views.pin(host, &view, page) {
                                                    resident_calls.set(resident_calls.get() + 1);
                                                    encoder.resident(
                                                        on,
                                                        ProtocolObject::from_ref(&*view.buffer.0),
                                                        writes,
                                                    );
                                                }
                                                super::direct::page_named(
                                                    &shader.hash,
                                                    handle,
                                                    at,
                                                    page,
                                                    view.buffer.gpuAddress() + view.offset as u64,
                                                );
                                            }
                                            _ => super::direct::not_wrapped(
                                                &shader.hash,
                                                handle,
                                                at,
                                                len,
                                            ),
                                        }
                                    }
                                    continue;
                                }
                                super::direct::Slot::Other => {}
                            }
                        }
                        let desc_key = mirror.key(index);
                        if memo {
                            if let Some(&(cached_key, valid_stale, ref known)) =
                                self.bind_memo.get(&(mirror_ptr, index))
                                && cached_key == desc_key
                                && (valid_stale == u64::MAX || valid_stale == cur_staled)
                            {
                                if let Some(used) = known {
                                    name(resident, used);
                                } else {
                                    split::add_ns(split::PICK_NULL, 0);
                                }
                                continue;
                            }
                        }
                        pick_misses.push((index, desc_key));
                    }
                    None => split::add_ns(split::PICK_UNKNOWN, 0),
                }
            }
            if !pick_misses.is_empty() {
                pick_out.clear();
                mirror.sync_batch(
                    host,
                    &mut self.views,
                    (self.epoch, self.frame),
                    &pick_misses,
                    true,
                    allow_resident_tex,
                    &mut pick_out,
                );
                for (index, desc_key, used) in pick_out.drain(..) {
                    let is_depth_twin = matches!(&used, Some(Use::DepthTwinUav(..)));
                    if let Some(used) = &used {
                        name(resident, used);
                    } else {
                        split::add_ns(split::PICK_NULL, 0);
                    }
                    if memo && !is_depth_twin {
                        let valid_stale = match &used {
                            Some(
                                Use::ArenaBuffer
                                | Use::Buffer(..)
                                | Use::Typed(..)
                                | Use::ArenaTyped(..),
                            ) => u64::MAX,
                            None if desc_key == 0 => u64::MAX,
                            _ => cur_staled,
                        };
                        self.bind_memo
                            .insert((mirror_ptr, index), (desc_key, valid_stale, used));
                    }
                }
            }
            self.bind_view_misses = pick_misses;
            self.bind_batch_out = pick_out;
            split::add_opt(split::PICK_EXACT, t);
            if check {
                // What the whole-heap pass makes of the same slots.
                let before: Vec<_> = all_indices.iter().map(|&i| mirror.entry(i)).collect();
                let synced = mirror.sync_buffers(host, &mut self.views, (self.epoch, self.frame));
                self.bind_memo.clear();
                drop(synced);
                for (&i, was) in all_indices.iter().zip(before) {
                    if mirror.entry(i) != was {
                        split::add_ns(split::PICK_CHECK_WRONG, 0);
                        tracing::warn!(program = %shader.hash, slot = i, "XH_GPU_HEAP_SYNC_CHECK: an exact pick's entry differs from the whole-heap pass's");
                    }
                }
                split::add_ns(split::PICK_CHECKED, 0);
            }
        }
        // (Not all known: the slots of those that are, are read by this
        // call all the same: `textures::by_use`.)
        if !exact
            && !s3
            && !shader.known_picks.is_empty()
            && let Some(mirror) = &heaps.views
        {
            let mut pick_range: PickRange = None;
            for pick in &shader.known_picks {
                if let Some(index) = pick_slot(pick, root, mirror, &mut pick_range) {
                    mirror.used(index, self.frame);
                }
            }
        }
        // (`XH_GPU_WATCH_BIND`: and the slots it picks from the heap, where the CPU can tell.)
        if heaps::watch_bind_on(&shader.hash)
            && let Some(mirror) = &heaps.views
        {
            let mut watched = Vec::new();
            let mut pick_range: PickRange = None;
            for pick in shader.cpu_picks.iter().flatten().chain(&shader.known_picks) {
                if let Some(index) = pick_slot(pick, root, mirror, &mut pick_range) {
                    watched.push((mirror.clone(), index, format!("pick +{:#x}", pick.offset)));
                }
            }
            let what = format!(
                "{} picks ({})",
                shader.hash,
                if exact {
                    "all known to the CPU: those slots synced"
                } else {
                    "not all known: the whole heap"
                }
            );
            heaps::watch_bind_note(
                super::exec::in_flight::last() + 1,
                self.frame,
                self.encoder_n,
                &what,
                watched,
            );
        }
        // (Stage 3: the heap that is passed over is the ids' own, for every direct-bind
        // program, once for each encoder: what it holds is then resident and published
        // for the pass. Whether the pass MAKES the views that were written, or leaves
        // them to the binds, goes by whether programs that pick from the heap are being
        // run: `direct::picking`. When the first of them comes, `went_live` above cleared
        // any prior pass so this pass is made anew and looks at every id.)
        let pass = if s3 {
            ids.filter(|ids| !resident.contains(&(std::sync::Arc::as_ptr(ids) as usize | 1 << 63)))
        } else if !exact && (shader.picks_from_heap || heap_sync_test()) {
            heaps.views.as_ref()
        } else {
            None
        };
        if let Some(mirror) = pass {
            let _g0 = super::g0::scope(super::g0::BIND_HEAP);
            let t = split::now();
            let key = std::sync::Arc::as_ptr(mirror) as usize;
            // (Stage 3: the ids' mirror's pass of the frame serves every later encoder and
            // submission of the frame; what is written meanwhile is noted and taken up.)
            let can_reuse = (s3 && !went_live)
                || heap_sync_per_frame()
                || (heap_sync_skip() && super::heaps::heap_watch_enabled());
            self.heap_pass(mirror, can_reuse, t);
            // (Without a residency set: everything named once per pass,
            // for all of its stages, in one call per kind of use.)
            if resident.insert(key | 1 << 63) {
                let started = std::time::Instant::now();
                self.heaps_synced[&key].name(encoder, self.wireframe && on != Table::Compute);
                add(
                    &C.heap_resident_micros,
                    started.elapsed().as_micros() as u64,
                );
                split::add(split::HEAP_NAME, started);
            }
            split::add_opt(split::HEAP_TOTAL, heap_started);
        }
        lap(&C.bind_heap_nanos);
        // (`XH_GPU_DIRECT_BIND=check`: every view slot the program's tables name, and
        // every slot it picks that the CPU can work out, as a direct-bind program would
        // resolve it, against the mirror's entry as it is now.)
        // (A direct-bind program: the texture table is put right for these slots where it
        // does not say what the mirror says: the program reads what the mirror would
        // have bound. Until textures are published where they are made.)
        // (Step iii: the bind by page puts the table right in its walk; this second pass
        // over the slots is then made only for the check.)
        if (on == Table::Compute || shader.direct())
            && !s3
            && (super::direct::checking() || (shader.direct() && !by_page))
            && let Some(mirror) = &heaps.views
        {
            let repair = shader.direct();
            super::direct::checked_bind();
            super::direct::look_at_allocated(host);
            for group in &shader.table_groups {
                let Some(base) = table(root, group.slot) else {
                    continue;
                };
                for u in group
                    .entries
                    .iter()
                    .filter(|u| u.kind != ResourceType::Sampler)
                {
                    let handle = base + u64::from(u.table_offset_dwords) * 4;
                    // (What the bind did by page has no current entry in the mirror: checked there.)
                    if by_page
                        && !matches!(
                            super::direct::slot_quiet(handle),
                            super::direct::Slot::Other
                        )
                    {
                        continue;
                    }
                    if let Some(entry) = mirror.index(handle).and_then(|index| mirror.entry(index))
                    {
                        super::direct::check_slot(&shader.hash, handle, entry, repair);
                    }
                }
            }
            let mut pick_range: PickRange = None;
            for pick in shader.cpu_picks.iter().flatten() {
                if let Some(entry) = pick_slot(pick, root, mirror, &mut pick_range)
                    .and_then(|index| mirror.entry(index).map(|e| (mirror.handle_of(index), e)))
                {
                    if by_page
                        && !matches!(
                            super::direct::slot_quiet(entry.0),
                            super::direct::Slot::Other
                        )
                    {
                        continue;
                    }
                    super::direct::check_slot(&shader.hash, entry.0, entry.1, repair);
                }
            }
        }
        let args_started = split::now();
        let g0_args = super::g0::scope(super::g0::BIND_ARGS);
        // The argument buffer.
        let layout = &shader.info.arguments;
        if layout.size == 0 {
            drop(name);
            self.dirty_depth_twins = dirty_depth_twins;
            if on == Table::Compute {
                self.compute_set.last_extra_scope = extra_scope | typed_flag;
            }
            add(&C.bind_resident_calls, resident_calls.get());
            split::add_opt(split::ARGS_TOTAL, args_started);
            return Ok(());
        }
        let t = split::now();
        // (On the stack when small: most are a few words.)
        let mut small = [0u8; 512];
        let mut large = Vec::new();
        let bytes: &mut [u8] = if layout.size as usize <= small.len() {
            &mut small[..layout.size as usize]
        } else {
            large.resize(layout.size as usize, 0);
            &mut large[..]
        };
        let mut put = |at: usize, value: &[u8]| {
            if let Some(to) = bytes.get_mut(at..at + value.len()) {
                to.copy_from_slice(value);
            }
        };
        let args_memo = bind_args_memo();
        split::add_opt(split::ARGS_SETUP, t);
        // (What the loop spends outside the named groups: its own walk.)
        let mut named_ns = 0u64;
        let loop_started = split::now();
        let mut part = |i: usize, since: Option<std::time::Instant>| {
            if let Some(since) = since {
                let ns = since.elapsed().as_nanos() as u64;
                named_ns += ns;
                split::add_ns(i, ns);
            }
        };
        for entry in &layout.entries {
            let at = entry.offset as usize;
            match entry.kind {
                ArgumentKind::UserData { dwords } => {
                    add(&C.bind_args_user_entries, 1);
                    for u in shader
                        .info
                        .host
                        .user_data
                        .iter()
                        .filter(|u| u.index < dwords)
                    {
                        let t = split::now();
                        let group = match u.root {
                            RootType::Constants => 0,
                            RootType::Table => 1,
                            RootType::Other(kind) if kind == USER_DISPATCH_THREADS_X => 2,
                            RootType::Other(kind) if kind == USER_MEMORY_BASE => 3,
                            RootType::Other(kind) if kind == USER_VIEW_BIAS => 4,
                            RootType::Other(kind)
                                if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 =>
                            {
                                5
                            }
                            RootType::Other(kind)
                                if kind == USER_VIEW_ADDRESS || kind == USER_VIEW_ADDRESS + 1 =>
                            {
                                6
                            }
                            _ => 7,
                        };
                        let value = match u.root {
                            RootType::Constants => match root.0.get(usize::from(u.slot)) {
                                Some(RootArgument::Constants(words)) => {
                                    words.get(u.dword as usize).copied().unwrap_or(0)
                                }
                                _ => 0,
                            },
                            RootType::Table => {
                                table(root, u.slot).map_or(0, |handle| heaps.offset(handle))
                            }
                            RootType::Other(kind) if kind == USER_DISPATCH_THREADS_X => threads_x,
                            // (`XH_GPU_EMPTY_BVH=real`: the first slot of the view heap's
                            // tail of title memory views, `super::directory`.)
                            RootType::Other(kind)
                                if kind == USER_MEMORY_BASE && super::directory::enabled() =>
                            {
                                heaps
                                    .views
                                    .as_deref()
                                    .filter(|m| m.tail > 0)
                                    .map_or(0, |m| m.count())
                            }
                            RootType::Other(kind) if kind == USER_MEMORY_BASE => {
                                let started = super::g0::bind_clock();
                                // (Stage 3: the mirror's entries of the title's heap are not kept
                                // up; a slot whose record is none is what a program reads nothing from.)
                                let slot = if s3 {
                                    heaps.views.as_deref().map_or(0, |m| {
                                        super::direct::null_record_slot(
                                            m.start_handle(),
                                            (m.title_bytes() / 32) as u32,
                                        )
                                    })
                                } else {
                                    self.null_slot(heaps)
                                };
                                super::g0::bind_lap(&C.bind_args_null_slot_nanos, started);
                                slot
                            }
                            RootType::Other(kind)
                                if kind == victory_shader::emit::USER_MEMORY_PAGE0 =>
                            {
                                if super::directory::enabled() {
                                    super::directory::get(host).map_or(0, |d| {
                                        d.lock().unwrap_or_else(|e| e.into_inner()).page0
                                    })
                                } else {
                                    0
                                }
                            }
                            // A view on the host begins where the title's does.
                            RootType::Other(kind) if kind == USER_VIEW_BIAS => 0,
                            RootType::Other(kind)
                                if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 =>
                            {
                                let address = view(root, u.slot).unwrap_or(0);
                                if kind == USER_ROOT_ADDRESS {
                                    address as u32
                                } else {
                                    (address >> 32) as u32
                                }
                            }
                            RootType::Other(kind)
                                if kind == USER_VIEW_ADDRESS || kind == USER_VIEW_ADDRESS + 1 =>
                            {
                                let started = super::g0::bind_clock();
                                let address = table(root, u.slot)
                                    .map_or(0, |t| self.view_address(t + u64::from(u.dword) * 4));
                                super::g0::bind_lap(&C.bind_args_view_address_nanos, started);
                                // (`XH_GPU_BVH_VALIDATE`: the top level walked on the CPU.)
                                if kind == USER_VIEW_ADDRESS
                                    && !shader.bvh_builder
                                    && super::directory::validate_on()
                                    && let Some(d) = super::directory::get(host)
                                {
                                    d.lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .validate_given(address);
                                }
                                // (A dumped frame: each tracer's structure, said with its header.)
                                if kind == USER_VIEW_ADDRESS
                                    && !shader.bvh_builder
                                    && super::directory::enabled()
                                    && super::dump::active(self.frame)
                                {
                                    super::directory::note_tracer(
                                        &shader.hash,
                                        address,
                                        self.frame,
                                    );
                                }
                                // (`XH_GPU_BVH_LOG`: the structure a tracer walks.)
                                if kind == USER_VIEW_ADDRESS
                                    && !shader.bvh_builder
                                    && super::directory::log_on()
                                    && let Some(d) = super::directory::get(host)
                                {
                                    let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
                                    if address != 0 {
                                        d.last_structure = address;
                                    } else {
                                        d.tracers_without_structure += 1;
                                    }
                                }
                                if kind == USER_VIEW_ADDRESS {
                                    address as u32
                                } else {
                                    (address >> 32) as u32
                                }
                            }
                            _ => {
                                stats::unsupported(
                                    "a user-data dword of a kind the backend does not fill (reads 0)",
                                );
                                0
                            }
                        };
                        put(at + 4 * u.index as usize, &value.to_le_bytes());
                        part(split::UD + group, t);
                    }
                }
                ArgumentKind::RootView {
                    slot,
                    table: false,
                    kind,
                } => {
                    add(&C.bind_args_root_views, 1);
                    let writes = kind == xenora_shader_metal::ViewKind::Uav;
                    let t = split::now();
                    // (Groups: strides 0, memory 1, faults 2, null 6 timed
                    // whole; a title root view in three parts, 3 to 5.)
                    let mut group = None;
                    let address = if slot == SLOT_STRIDES {
                        group = Some(0);
                        match heaps.views.as_ref().and_then(|m| m.strides.as_ref()) {
                            Some(strides) => {
                                name(resident, &Use::Buffer(strides.clone(), false));
                                strides.gpuAddress()
                            }
                            None => {
                                return Err(
                                    "a shader that picks buffers from the heap without a view heap bound",
                                );
                            }
                        }
                    } else if (slot == SLOT_MEMORY || slot == SLOT_FAULTS)
                        && super::directory::enabled()
                    {
                        let directory = super::directory::get(host)
                            .ok_or("Metal made no title memory directory")?;
                        let mut directory = directory.lock().unwrap_or_else(|e| e.into_inner());
                        if slot == SLOT_MEMORY {
                            let started = std::time::Instant::now();
                            directory.learn(host, self.frame);
                            directory.look_for_dropped();
                            // A builder stage's destinations take its stores: its root
                            // UAVs and the title-buffer addresses in its root constants
                            // (pairs of dwords), each to the end of the title buffer it
                            // lies in (at most `XH_GPU_BVH_DEST_MB`).
                            if shader.bvh_builder {
                                // Its root views and the 64-bit addresses in its root constants:
                                // each opens the build range the title recorded for it (the hook on
                                // `XboxBvhBuilder.dll`'s exports) and nothing else.
                                let mut given = Vec::new();
                                for u in shader.used.iter().filter(|u| {
                                    u.root == RootType::Descriptor
                                        && matches!(u.kind, ResourceType::Uav | ResourceType::Srv)
                                }) {
                                    if let Some(at) = view(root, u.slot).filter(|a| *a != 0) {
                                        given.push((
                                            at as usize,
                                            if u.kind == ResourceType::Uav {
                                                super::directory::Given::Uav(u32::from(u.slot))
                                            } else {
                                                super::directory::Given::Srv(u32::from(u.slot))
                                            },
                                        ));
                                    }
                                }
                                for (p, argument) in root.0.iter().enumerate() {
                                    if let RootArgument::Constants(words) = argument {
                                        for (i, pair) in words.windows(2).enumerate() {
                                            if pair[1] != 0 && pair[1] < 0x100 {
                                                given.push((
                                                    (u64::from(pair[0]) | u64::from(pair[1]) << 32)
                                                        as usize,
                                                    super::directory::Given::Constants(
                                                        p as u32, i as u32,
                                                    ),
                                                ));
                                            }
                                        }
                                    }
                                }
                                let mut ranges = Vec::new();
                                for (at, how) in given {
                                    if let Some(range) =
                                        directory.given(host, at, &shader.hash, how)
                                    {
                                        ranges.push(range);
                                    }
                                }
                                // Held by this encoder's command buffer until it completes.
                                for key in directory.take_keys() {
                                    resident.insert(key);
                                }
                                if super::directory::log_on() {
                                    directory.note_ranges(&shader.hash, ranges);
                                }
                                directory.note_build(&shader.hash, self.frame);
                                // (The run's bottom-of-pipe writes then wait for its completion.)
                                self.by_address_writes = true;
                            }
                            if !shader.bvh_builder {
                                directory.tracers += 1;
                            }
                            directory.say(self.frame);
                            let mirror = heaps.views.as_deref().filter(|m| m.tail > 0).ok_or("a program that reads title memory by address without a view heap tail for its views")?;
                            let null = heaps::nulls(host).ok_or("Metal made no null views")?.view();
                            directory.fill_tail(mirror, null);
                            // The pieces are on the queue's residency set; without one,
                            // named once per encoder and set of pieces.
                            if !directory.resident()
                                && resident.insert(0x5d << 56 | directory.generation() as usize)
                            {
                                for piece in directory.buffers() {
                                    name(resident, &Use::Buffer(piece.clone(), false));
                                }
                            }
                            super::directory::WORK_MICROS.fetch_add(
                                started.elapsed().as_micros() as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            name(resident, &Use::Buffer(directory.entries.clone(), false));
                            directory.entries.gpuAddress()
                        } else {
                            name(resident, &Use::Buffer(directory.faults.clone(), true));
                            directory.faults.gpuAddress()
                        }
                    } else if slot == SLOT_MEMORY {
                        group = Some(1);
                        let bvh = super::ambient::empty_bvh(host)
                            .ok_or("Metal made no empty BVH directory")?;
                        name(resident, &Use::Buffer(bvh.directory.clone(), false));
                        bvh.directory.gpuAddress()
                    } else if slot == SLOT_FAULTS {
                        group = Some(2);
                        let bvh = super::ambient::empty_bvh(host)
                            .ok_or("Metal made no empty BVH fault buffer")?;
                        name(resident, &Use::Buffer(bvh.faults.clone(), true));
                        bvh.faults.gpuAddress()
                    } else if shader.bvh_builder
                        && super::directory::enabled()
                        && !super::directory::bind_builder_root_views()
                    {
                        // A builder stage reaches its root views through the memory
                        // directory by their addresses (`USER_ROOT_ADDRESS`); the bound
                        // view is not read. Wrapping each one (to the end of its
                        // buffer) for thousands of dispatches a frame was most of the
                        // load's binding time, runs sr1/sr2 (`XH_GPU_BVH_ROOT_VIEWS=1`:
                        // bound as before).
                        heaps::nulls(host).map_or(0, |nulls| nulls.buffer.gpuAddress())
                    } else {
                        match view(root, slot).filter(|a| *a != 0) {
                            Some(address) => match self.root_memory(address, writes) {
                                Some(memory) => {
                                    part(split::RV + 3, t);
                                    if let Some(program) = &flow {
                                        super::flow::uses(
                                            program,
                                            &super::flow::memory(address),
                                            writes,
                                        );
                                    }
                                    let t = split::now();
                                    if writes && (!args_memo || self.bind_noted.insert(address)) {
                                        let started = super::g0::bind_clock();
                                        let end = super::textures::buffer_end(address as usize)
                                            .unwrap_or(address as usize + 1);
                                        super::buffers::note_writable(
                                            address as usize,
                                            end - address as usize,
                                            "root view (to the end of its buffer)",
                                            self.frame,
                                        );
                                        super::g0::bind_lap(&C.bind_args_note_nanos, started);
                                    }
                                    part(split::RV + 4, t);
                                    let t = split::now();
                                    if s3
                                        && !writes
                                        && !memory.arena_resident
                                        && !memory.copy
                                        && self.views.pin_view(host, &memory)
                                    {
                                        // (Stage 3: a root view's slab is held resident by the
                                        // submission, not named to every encoder that reads it.)
                                        super::direct::root_slab_held();
                                    } else if writes || !memory.arena_resident {
                                        name(resident, &Use::Buffer(memory.buffer.clone(), writes));
                                    } else {
                                        // (`XH_GPU_ARENA_CHECK=1`: not named, counted on the arena's set.)
                                        super::arena::relied(&memory.buffer);
                                    }
                                    let address = memory.buffer.gpuAddress() + memory.offset as u64;
                                    part(split::RV + 5, t);
                                    address
                                }
                                None => return Err("a root view of memory that is not there"),
                            },
                            // Not set by the title: zeros to read.
                            None => {
                                group = Some(6);
                                heaps::nulls(host).map_or(0, |nulls| nulls.buffer.gpuAddress())
                            }
                        }
                    };
                    put(at, &address.to_le_bytes());
                    if let Some(group) = group {
                        part(split::RV + group, t);
                    }
                }
                ArgumentKind::StaticSamplers { .. } => match &shader.samplers {
                    Some(samplers) => {
                        let t = split::now();
                        name(resident, &Use::Buffer(samplers.clone(), false));
                        put(at, &samplers.gpuAddress().to_le_bytes());
                        part(split::SAMPLERS, t);
                    }
                    None => return Err("immediate samplers without their table"),
                },
                ArgumentKind::RootView { table: true, .. } | ArgumentKind::Other { .. } => {
                    return Err("an argument buffer entry of a kind the backend does not fill");
                }
            }
        }
        drop(part);
        drop(name);
        self.dirty_depth_twins = dirty_depth_twins;
        if on == Table::Compute {
            self.compute_set.last_extra_scope = extra_scope | typed_flag;
        }
        if let Some(loop_started) = loop_started {
            split::add_ns(
                split::ARGS_LOOP_REST,
                (loop_started.elapsed().as_nanos() as u64).saturating_sub(named_ns),
            );
        }
        split::add_opt(split::ARGS_TOTAL, args_started);
        drop(g0_args);
        lap(&C.bind_args_nanos);
        add(&C.bind_resident_calls, resident_calls.get());
        if super::capture_cs::on() {
            super::capture_cs::args(on == Table::Compute, bytes);
        }
        let index = xenora_shader_metal::runtime::ARGUMENT_BUFFER_BIND_POINT as usize;
        if bytes.len() <= 4096 {
            let Some(pointer) = NonNull::new(bytes.as_mut_ptr()) else {
                return Ok(());
            };
            // SAFETY: Metal copies the bytes at this call.
            unsafe {
                match (encoder, on) {
                    (Encoder::Render(e), Table::Vertex) => {
                        e.setVertexBytes_length_atIndex(pointer.cast(), bytes.len(), index)
                    }
                    (Encoder::Render(e), Table::Fragment) => {
                        e.setFragmentBytes_length_atIndex(pointer.cast(), bytes.len(), index)
                    }
                    (Encoder::Render(e), _) => {
                        e.setMeshBytes_length_atIndex(pointer.cast(), bytes.len(), index)
                    }
                    (Encoder::Compute(e), _) => {
                        e.setBytes_length_atIndex(pointer.cast(), bytes.len(), index)
                    }
                }
            }
        } else {
            let buffer = self.scratch(&bytes).ok_or("Metal made no buffer")?;
            encoder.buffer(on, &buffer, 0, index);
        }
        lap(&C.bind_set_nanos);
        Ok(())
    }

    /// Encodes a draw with a graphics pipeline.
    pub(super) fn draw(
        &mut self,
        record: &DrawCall<'_>,
        description: &Description,
        pipeline: &HostPipeline,
    ) -> Result<(), Skip> {
        self.shadow_stale(record, pipeline);
        // (`XH_GPU_DUMP_READS` names a pixel program too: in a dumped frame
        // the textures its draw reads, and the depth target as the draw
        // found it, are copied out.)
        if super::dump::active(self.frame) {
            for stage in pipeline.geometry.iter().chain(match &pipeline.pixel {
                Some(Ok(p)) => Some(p),
                _ => None,
            }) {
                self.find_constants(record, &stage.used, &stage.hash);
            }
        }
        let reads = super::dump::active(self.frame)
            && matches!(&pipeline.pixel, Some(Ok(p)) if super::dump::reads_wanted(&p.hash));
        if reads {
            super::dump::collect_reads();
        }
        // (`XH_GPU_DUMP_WHO`: a draw into the G-buffer of a dumped frame is
        // numbered, its pass ended after it, and the texels it changed
        // marked with its number; see `dump.rs`.)
        let who_targets: Option<Vec<super::dump::Attached>> = (super::dump::who_on()
            && super::dump::active(self.frame))
        .then(|| {
            let colour: Vec<_> = record
                .state
                .targets
                .color
                .iter()
                .enumerate()
                .filter_map(|(index, t)| t.as_ref().map(|t| (index, t)))
                .collect();
            let big = colour.iter().any(|(_, t)| {
                let (w, h) = t.size();
                w >= 1280 && h >= 720
            });
            (colour.len() >= 2 && big).then(|| {
                colour
                    .iter()
                    .filter(|(_, t)| t.texture.depth <= 1)
                    .map(|&(index, t)| {
                        let (width, height) = t.size();
                        super::dump::Attached {
                            view: t.view.clone(),
                            format: t.format,
                            level: t.level,
                            slice: t.slice,
                            width,
                            height,
                            index,
                            origin: None,
                        }
                    })
                    .collect()
            })
        })
        .flatten();
        if super::dump::who_on() && who_targets.is_none() && super::dump::who_pending() {
            self.end_pass();
            let host = self.host;
            if let Some(commands) = self.commands_raw() {
                super::dump::who_flush(host, commands);
            }
        }
        if let Some(targets) = &who_targets
            && !super::dump::who_tracks(self.frame, targets)
        {
            if let Some(pass) = self.pass.as_mut() {
                pass.dump.clear();
            }
            self.end_pass();
            let (host, frame) = (self.host, self.frame);
            if let Some(commands) = self.commands_raw() {
                super::dump::who_step(host, commands, frame, targets, 0);
            }
        }
        // (A pipeline that asks for conservative rasterisation, which Metal does not have: the
        // draw is made `k * k` times, each with its viewport shifted by a part of a pixel, so
        // that a pixel is shaded where the geometry covers any of `k * k` points of it instead
        // of its centre alone. `conservative_grid`.)
        let grid = conservative_grid();
        // (`XH_GPU_CONSERVATIVE_ODD=1`, a test: frames of odd number draw once, as before, so
        // that two frames dumped in a row show the same shot both ways.)
        static ODD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let grid = if *ODD
            .get_or_init(|| std::env::var("XH_GPU_CONSERVATIVE_ODD").is_ok_and(|v| v.trim() == "1"))
            && self.frame % 2 == 1
        {
            1
        } else {
            grid
        };
        // (Only where nothing is drawn into a target: the title's volume proxies, which mark tiles
        // through unordered views and whose marks are the same however often they are made. Its
        // cables and many world meshes ask for conservative rasterisation too, into the G-buffer:
        // those stay drawn once, the centre rule: run in5 had hundreds of them a frame.)
        let targetless = record.state.targets.color.iter().flatten().next().is_none()
            && record.state.targets.depth.is_none();
        let ran = if grid > 1
            && targetless
            && description
                .graphics
                .as_ref()
                .is_some_and(|g| g.conservative != 0)
        {
            let mut ran = Ok(());
            // (`XH_GPU_CONSERVATIVE_MSAA`: 4 draws, 2 x 2 shifts of a quarter pixel, into a pass
            // of 4 samples at +-1/8 of the centre: the same 16 points. `conservative_msaa`.)
            // (`XH_GPU_CONSERVATIVE_MSAA=all`: any pixel program that does not shade per
            // sample, `msaa_all`.)
            let msaa = grid == 4
                && msaa_all::wanted(pipeline)
                && {
                    static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let device = &self.host.device;
                    *SUPPORTED.get_or_init(|| {
                    let yes = device.areProgrammableSamplePositionsSupported() && device.supportsTextureSampleCount(4);
                    if !yes {
                        tracing::warn!("XH_GPU_CONSERVATIVE_MSAA: the device has no programmable sample positions at 4 samples; the 16 shifted draws as before");
                    }
                    yes
                })
                };
            let (side, count) = if msaa {
                (2u32, 4u32)
            } else {
                (grid, grid * grid)
            };
            msaa_all::counted(grid, msaa);
            self.conservative_msaa = msaa;
            for j in 0..count {
                let at = |i: u32| {
                    if msaa {
                        (i as f32 + 0.5) / 2.0 - 0.5
                    } else {
                        (i as f32 + 0.5) / grid as f32 - 0.5
                    }
                };
                self.jitter = Some((at(j % side), at(j / side)));
                let r = self.draw_now(record, description, pipeline);
                if j == 0 || r.is_err() {
                    ran = r;
                }
                if ran.is_err() {
                    break;
                }
            }
            self.jitter = None;
            self.conservative_msaa = false;
            // (In a dumped frame: what the draw is, an indirect one's record read from the
            // title's memory: how many instances, which is how many lights or volumes.)
            if super::dump::active(self.frame) {
                let call = match record.call {
                    Call::Indirect {
                        kind,
                        max,
                        arguments,
                        ..
                    } => {
                        let mut bytes = [0u8; 20];
                        let read = crate::null::read_into(arguments as *const u8, &mut bytes);
                        let w: Vec<u32> = bytes
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        format!("indirect kind {kind} max {max} record {w:?} (read {read})")
                    }
                    other => format!("{other:?}").chars().take(160).collect(),
                };
                let programs = format!(
                    "{} / {}",
                    pipeline.geometry.as_ref().map_or("", |g| g.hash.as_str()),
                    match &pipeline.pixel {
                        Some(Ok(p)) => p.hash.as_str(),
                        _ => "",
                    }
                );
                tracing::warn!(frame = self.frame, programs = %programs, call = %call, outcome = ran.err().unwrap_or("ran"), "XH_GPU_DUMP: a draw that asks for conservative rasterisation");
                if let Some(Ok(pixel)) = &pipeline.pixel
                    && pixel.hash == "5ad3a82b1c3cc63a"
                {
                    let instances = match record.call {
                        Call::Draw { instances, .. } | Call::DrawIndexed { instances, .. } => {
                            instances
                        }
                        _ => 0,
                    };
                    self.proxy_lights(record, &pixel.used, instances);
                }
            }
            let n = CONSERVATIVE_DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    each = count,
                    samples = if msaa { 4 } else { 1 },
                    frame = self.frame,
                    "draws of pipelines that ask for conservative rasterisation, made shifted (XH_GPU_CONSERVATIVE)"
                );
            }
            ran
        } else {
            self.draw_now(record, description, pipeline)
        };
        if let Some(targets) = &who_targets {
            let n = super::dump::who_next();
            if let Some(pass) = self.pass.as_mut() {
                pass.dump.clear();
            }
            self.end_pass();
            let (host, frame) = (self.host, self.frame);
            if let Some(commands) = self.commands_raw() {
                super::dump::who_step(host, commands, frame, targets, n);
            }
            self.who_draw(record, pipeline, n, ran.err().unwrap_or("ran"));
        }
        if reads {
            let mut read = super::dump::take_read();
            if let Some(t) = &record.state.targets.depth {
                read.push(t.view.clone());
            }
            let hash = match &pipeline.pixel {
                Some(Ok(p)) => p.hash.clone(),
                _ => String::new(),
            };
            // (And the words of each constant buffer the pixel program reads,
            // and its root constants, as the title's memory holds them now.)
            if let Some(Ok(pixel)) = &pipeline.pixel {
                let root = record.root();
                for (slot, argument) in root.0.iter().enumerate() {
                    if let RootArgument::Constants(words) = argument {
                        tracing::warn!(frame = self.frame, hash = %hash, slot, words = format_args!("{:x?}", &words[..words.len().min(32)]), "XH_GPU_DUMP: a pixel program's root constants");
                    }
                }
                for u in pixel.used.iter().filter(|u| u.kind == ResourceType::Cbv) {
                    let at = match u.root {
                        RootType::Table => table(root, u.slot)
                            .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                            .and_then(|h| match crate::descriptor::view(h) {
                                Some(crate::descriptor::View::Constant(a, n)) => {
                                    Some((a, u64::from(n)))
                                }
                                _ => heaps::buffer_at(h),
                            }),
                        _ => view(root, u.slot).map(|a| (a, 256)),
                    };
                    let Some((address, len)) = at.filter(|(a, _)| *a != 0) else {
                        continue;
                    };
                    let n = (len as usize).min(2048) / 4;
                    let mut bytes = vec![0u8; n * 4];
                    if crate::null::read_into(address as *const u8, &mut bytes) {
                        let words: Vec<f32> = bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        tracing::warn!(frame = self.frame, hash = %hash, register = u.lower_bound, address = format_args!("{address:#x}"), len, as_floats = ?words, "XH_GPU_DUMP: a pixel program's constant buffer (its words to 2 KiB, as floats; word i at byte 4i)");
                    }
                }
                // (And of each buffer it reads through a table, the 16 words
                // at the byte offset its second root constant gives: a
                // material's row of heap indices in the title's texture
                // index table (659fd970 reads `t23[s14 + 4k]` so), with the
                // draw's scissor to tell the draws of one program apart.)
                let offset = root.0.iter().find_map(|a| match a {
                    RootArgument::Constants(words) => words.get(1).copied(),
                    _ => None,
                });
                let scissor = record
                    .state
                    .scissors
                    .first()
                    .map(|r| (r.left, r.top, r.right, r.bottom));
                for u in pixel
                    .used
                    .iter()
                    .filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table)
                {
                    let Some(offset) = offset else { break };
                    let Some((address, len)) = table(root, u.slot)
                        .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                        .and_then(heaps::buffer_at)
                        .filter(|(a, _)| *a != 0)
                    else {
                        continue;
                    };
                    if u64::from(offset) + 64 > len {
                        continue;
                    }
                    let mut bytes = [0u8; 64];
                    if crate::null::read_into(
                        (address + u64::from(offset)) as *const u8,
                        &mut bytes,
                    ) {
                        let words: Vec<u32> = bytes
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        tracing::warn!(frame = self.frame, hash = %hash, register = u.lower_bound, offset, scissor = ?scissor, words = format_args!("{words:x?}"), "XH_GPU_DUMP: a pixel program's table buffer at its second root constant");
                        // (What the heap holds at each of the first twelve,
                        // read as slots of the heap the table lies in.)
                        if let Some((_, mirror)) =
                            table(root, u.slot).and_then(|t| heaps::containing(t).0)
                        {
                            for (k, &index) in words.iter().take(12).enumerate() {
                                tracing::warn!(frame = self.frame, hash = %hash, row_byte = k * 4, index, slot = %mirror.describe(index), "XH_GPU_DUMP: a heap slot of a pixel program's index row");
                                if let Some(tex) = mirror.texture_at(index) {
                                    read.push(tex);
                                }
                            }
                        }
                    }
                }
            }
            self.end_pass();
            let host = self.host;
            let label = format!(
                "frame {} reads of draw {hash} (last: its depth target after it)",
                self.frame
            );
            if let Some(commands) = self.commands_raw() {
                super::dump::after_pass(host, commands, label, super::dump::as_targets(read));
            }
        }
        if super::dump::active(self.frame) {
            let targets: Vec<String> = record
                .state
                .targets
                .color
                .iter()
                .map(|t| {
                    t.as_ref().map_or("-".to_owned(), |t| {
                        let (w, h) = t.size();
                        format!("{}:{w}x{h}", t.format.0)
                    })
                })
                .collect();
            let pixel = match &pipeline.pixel {
                Some(Ok(p)) => p.hash.as_str(),
                _ => "",
            };
            let geometry = pipeline.geometry.as_ref().map_or(String::new(), |g| {
                match g.info.reflection.stage {
                    // (A mesh program: the vertices and primitives it is declared with, after a cap.)
                    xenora_shader_metal::StageInfo::Mesh(ref m) => format!(
                        "{} {} v{} p{}",
                        g.stage.name(),
                        g.hash,
                        m.max_vertex_output_count,
                        m.max_primitive_output_count
                    ),
                    _ => format!("{} {}", g.stage.name(), g.hash),
                }
            });
            // (And the state that decides which pixels a draw may write.)
            let st = &record.state;
            let geometry = format!(
                "{geometry} scissor {:?} viewport {:?} depth {:?} bounds {:?}",
                st.scissors
                    .first()
                    .map(|r| (r.left, r.top, r.right, r.bottom)),
                st.viewports.first().map(|v| (
                    v.x,
                    v.y,
                    v.width,
                    v.height,
                    v.min_depth,
                    v.max_depth
                )),
                description.graphics.as_ref().map(|g| (
                    g.depth_enable,
                    g.depth_write,
                    g.depth_func,
                    g.stencil_enable,
                    g.cull,
                    g.depth_clip
                )),
                st.depth_bounds,
            );
            // (In order, for passes at the picture's size: with the stencil
            // state, the depth target and the call.)
            let depth_target = st.targets.depth.as_ref().map(|t| {
                let (w, h) = t.size();
                format!("{}:{w}x{h} dxgi {}", t.format.0, t.texture.dxgi)
            });
            let big = st
                .targets
                .color
                .iter()
                .flatten()
                .map(|t| t.size())
                .chain(st.targets.depth.as_ref().map(|t| t.size()))
                .any(|(w, h)| w >= 1280 && h >= 720 && w == h * 16 / 9);
            if big {
                let stencil = description
                    .graphics
                    .as_ref()
                    .filter(|g| g.stencil_enable)
                    .map(|g| {
                        let f = |f: &StencilFace| (f.fail, f.depth_fail, f.pass, f.func);
                        (
                            st.stencil_ref,
                            g.stencil_read_mask,
                            g.stencil_write_mask,
                            f(&g.front),
                            f(&g.back),
                        )
                    });
                let call = match record.call {
                    Call::Indirect {
                        kind,
                        max,
                        arguments,
                        ..
                    } => format!("indirect kind {kind} max {max} at {arguments:#x}"),
                    Call::MeshX {
                        groups, arguments, ..
                    } => format!("meshx {groups} args {}", arguments != 0),
                    other => format!("{other:?}"),
                };
                let call = format!("{call} {}", super::dump::take_records());
                super::dump::ordered(format!(
                    "[{}] depth {depth_target:?} | {} | ps {pixel} | {geometry} | stencil(ref,rmask,wmask,front,back) {stencil:?} | {call}",
                    targets.join(","),
                    ran.err().unwrap_or("ran")
                ));
            }
            // (The sun shadow atlas, a depth target four times as tall as it is
            // wide: one 1280x1280 cascade a quarter, from the top. Every draw
            // into it, in order, with its viewport's cascade and its call as
            // executed: an indirect draw's records are the counts the title's
            // culling wrote.)
            if let Some((w, h)) = st.targets.depth.as_ref().map(|t| t.size())
                && h == 4 * w
            {
                let cascade = st.viewports.first().map(|v| (v.y / w as f32) as i32);
                let call = match record.call {
                    Call::Indirect {
                        kind,
                        max,
                        arguments,
                        ..
                    } => format!("indirect kind {kind} max {max} at {arguments:#x}"),
                    Call::MeshX {
                        groups, arguments, ..
                    } => format!("meshx {groups} args {}", arguments != 0),
                    other => format!("{other:?}"),
                };
                super::dump::ordered(format!(
                    "atlas {w}x{h} cascade {cascade:?} | {} | ps {pixel} | {geometry} | {call} {}",
                    ran.err().unwrap_or("ran"),
                    super::dump::take_records()
                ));
            }
            super::dump::draw(
                targets.join(","),
                ran.err().unwrap_or("ran"),
                pixel,
                geometry,
            );
        }
        ran
    }

    fn draw_now(
        &mut self,
        record: &DrawCall<'_>,
        description: &Description,
        pipeline: &HostPipeline,
    ) -> Result<(), Skip> {
        let _g0 = super::g0::scope(super::g0::DRAW);
        let host = self.host;
        let state = record.state;
        let (Some(g), Some(geometry)) = (description.graphics.as_ref(), pipeline.geometry.as_ref())
        else {
            return Err("a draw with a compute pipeline");
        };
        let mesh = geometry.stage == Stage::Mesh;
        if super::blame::skipped(&geometry.hash) {
            return Err("a program whose command buffer the GPU did not finish (skipped since)");
        }
        // (`XH_GPU_SKIP_SHADERS` names pixel stages too.)
        if !self.wireframe
            && let Some(Ok(pixel)) = &pipeline.pixel
            && super::blame::skipped(&pixel.hash)
        {
            return Err("a pixel stage on the skip list");
        }
        for stage in pipeline
            .geometry
            .iter()
            .chain(match &pipeline.pixel {
                Some(Ok(p)) if !self.wireframe => Some(p),
                _ => None,
            })
            .filter(|s| !s.atomic_sites.is_empty())
        {
            if let Some(why) = atomic_misfit(record.root(), stage) {
                return Err(why);
            }
        }
        // (`XH_GPU_SKIP_CASCADES`: a draw into a sun cascade of the 1280x5120 image.)
        if skipped_cascades() != 0
            && let Some(depth) = state.targets.depth.as_ref()
            && depth.size() == (1280, 5120)
            && let Some(v) = state.viewports.first()
            && skipped_cascades() >> ((v.y / 1280.0) as u32).min(3) & 1 != 0
        {
            return Err("a draw into a sun cascade that XH_GPU_SKIP_CASCADES leaves out");
        }
        if super::blame::alone(&geometry.hash) && self.alone.is_none() {
            self.flush();
            self.alone = Some(geometry.hash.clone());
            let ran = self.draw_now(record, description, pipeline);
            self.flush();
            return ran;
        }
        if self.wireframe
            && let Some(lean) = super::flow::lean()
            && lean.layout(state)
        {
            return Err(
                "a draw into targets that feed only pixel shading (left out of the lean wireframe view)",
            );
        }
        let flow =
            super::flow::on().then(|| format!("{} {}", geometry.stage.name(), geometry.hash));
        if let (Some(program), Call::Indirect { arguments, .. }) = (&flow, record.call) {
            super::flow::arguments(program, arguments);
        }
        let rectangles = state.topology == RECTANGLES;
        // What is drawn, before anything is bound.
        enum What {
            Vertices {
                first: usize,
                count: usize,
                instances: usize,
                first_instance: usize,
            },
            Indexed {
                count: usize,
                instances: usize,
                first_index: u32,
                base_vertex: i32,
                first_instance: usize,
            },
            Mesh {
                groups: usize,
            },
            /// `commands` records `stride` bytes apart from `offset` of
            /// `buffer`, each a draw (0), an indexed draw (1) or a mesh
            /// dispatch (10): the title's own in its memory (unbounded),
            /// or as a kernel of the backend's bounded them (`indirect`).
            Indirect {
                kind: u32,
                commands: usize,
                stride: usize,
                buffer: Buffer,
                offset: usize,
            },
            /// The records of an indirect execution, read on this side
            /// when the GPU had written them: those that draw something.
            Records {
                kind: u32,
                records: Vec<[u32; 5]>,
            },
        }
        let mut what = match record.call {
            Call::Indirect {
                signature,
                stride,
                kind,
                max,
                arguments,
                count,
            } => {
                if (kind == INDIRECT_MESH) != mesh
                    || !matches!(kind, INDIRECT_DRAW | INDIRECT_INDEXED | INDIRECT_MESH)
                {
                    return Err("an indirect execution of a kind its pipeline does not run");
                }
                let commands =
                    self.indirect_commands(signature, kind, stride, max, arguments, count)?;
                let indices = if kind == INDIRECT_INDEXED {
                    indirect::indices_of(state.index)
                } else {
                    0
                };
                // For indirect indexed rectangles with per-vertex inputs,
                // GPU-side expansion allocates scratch vertices sized to the
                // bound index buffer (`indices / 3 * commands`). If a huge
                // shared index buffer is bound, read the exact `indexCount`
                // from the indirect record(s) instead so scratch stays small.
                let gpu_rect_fits = if rectangles
                    && !mesh
                    && !self.wireframe
                    && kind == INDIRECT_INDEXED
                    && g.inputs.iter().any(|e| !e.per_instance)
                {
                    let max_stride = g
                        .inputs
                        .iter()
                        .filter(|e| !e.per_instance)
                        .filter_map(|e| state.vertex.get(e.slot as usize).copied().flatten())
                        .map(|v| u64::from(v.stride))
                        .max()
                        .unwrap_or(0);
                    (indices / 3)
                        .saturating_mul(commands as u64)
                        .saturating_mul(6)
                        .saturating_mul(max_stride)
                        <= indirect::MAX_RECT_SCRATCH_BYTES
                } else {
                    true
                };
                // Bounded on the GPU where the GPU may have written them
                // since the last wait (and the kernel can read them).
                let bounded = match indirect::mode() {
                    Mode::Clamp
                        if gpu_rect_fits
                            && self.gpu_writes_pending
                            && commands != 0
                            && !super::dump::on_cpu(self.frame) =>
                    {
                        self.clamp_made_ahead(
                            kind,
                            stride as usize,
                            commands,
                            arguments,
                            indices,
                            state.pipeline,
                        )
                        .or_else(|| {
                            if count == 0 {
                                self.end_pass();
                                self.clamp_now_with_indices(
                                    kind,
                                    stride as usize,
                                    commands,
                                    arguments,
                                    indices,
                                    state.pipeline,
                                )
                            } else {
                                None
                            }
                        })
                    }
                    _ => None,
                };
                if let Some(slots) = bounded {
                    What::Indirect {
                        kind,
                        commands,
                        stride: indirect::SLOT,
                        buffer: slots.buffer,
                        offset: slots.offset,
                    }
                } else if gpu_rect_fits && indirect::mode() == Mode::Unbounded {
                    let Some(records) =
                        self.views
                            .of(host, arguments as usize, stride as usize * commands, false)
                    else {
                        return Err("indirect arguments in memory that is not there");
                    };
                    What::Indirect {
                        kind,
                        commands,
                        stride: stride as usize,
                        buffer: records.buffer,
                        offset: records.offset,
                    }
                } else {
                    let records =
                        self.indirect_records(kind, stride, commands, arguments, state)?;
                    self.encoded.push(super::exec::Encoded {
                        encoder: self.encoder_n,
                        shader: geometry.clone(),
                        what: if mesh {
                            "indirect mesh dispatch"
                        } else {
                            "indirect draw"
                        },
                        numbers: records.first().map_or([0; 3], |r| [r[0], r[1], r[2]]),
                        arguments,
                        records: records.len() as u32,
                        pass: super::gputime::layout(state),
                        bound: None,
                    });
                    What::Records { kind, records }
                }
            }
            Call::Draw {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } if !mesh => What::Vertices {
                first: first_vertex as usize,
                count: vertices as usize,
                instances: instances as usize,
                first_instance: first_instance as usize,
            },
            Call::DrawIndexed {
                indices,
                instances,
                first_index,
                base_vertex,
                first_instance,
            } if !mesh => What::Indexed {
                count: indices as usize,
                instances: instances as usize,
                first_index,
                base_vertex,
                first_instance: first_instance as usize,
            },
            Call::Mesh { groups: [x, _, _] }
            | Call::MeshX {
                groups: x,
                arguments: 0,
                ..
            } if mesh => What::Mesh { groups: x as usize },
            Call::MeshX { .. } => {
                return Err(
                    "an indirect mesh dispatch through DispatchMeshX (the layout of its arguments is not known)",
                );
            }
            Call::Draw { .. } | Call::DrawIndexed { .. } => {
                return Err("a vertex draw with a mesh pipeline");
            }
            Call::Mesh { .. } => return Err("a mesh dispatch with a vertex pipeline"),
            Call::Dispatch { .. } => return Err("a dispatch with a graphics pipeline"),
        };
        // The console's rectangle lists are its screen-space passes (fills,
        // post-processing, the lighting's tiles): the wireframe view shows
        // the scene's geometry, and their edges over it are only noise.
        if rectangles && self.wireframe {
            return Err(
                "a rectangle list (screen-space passes are left out of the wireframe view)",
            );
        }
        if self.wireframe && (wire::clay() || wire::world_started()) {
            // (Draws that test depth and do not write it, such as roads,
            // decals and glass, are drawn too: as the wireframe view
            // shows them.)
            if !g.depth_enable {
                return Err(
                    "a draw without a depth test (screen-space passes are left out of the wireframe view)",
                );
            }
            // (Mesh-shader draws that do not write depth hung the GPU when
            // filled, run q3: left out of the solid view.)
            if wire::clay() && mesh && !g.depth_write {
                return Err("a mesh draw that does not write depth (left out of the solid view)");
            }
            // (Always/Never: full-screen passes, not geometry.)
            if g.depth_func == 8 || g.depth_func <= 1 {
                return Err(
                    "a draw whose depth test always or never passes (left out of the wireframe view)",
                );
            }
            if matches!(what, What::Vertices { count: 0..=4, .. }) {
                return Err(
                    "a draw of four vertices or fewer (full-screen triangles are left out of the wireframe view)",
                );
            }
        }
        let primitive = match state.topology {
            _ if mesh => MTLPrimitiveType::Triangle,
            1 => MTLPrimitiveType::Point,
            2 => MTLPrimitiveType::Line,
            3 => MTLPrimitiveType::LineStrip,
            4 | RECTANGLES => MTLPrimitiveType::Triangle,
            5 => MTLPrimitiveType::TriangleStrip,
            _ => return Err("a topology Metal lacks (fans, quads, adjacency, patches)"),
        };
        match &what {
            What::Vertices { count: 0, .. }
            | What::Indexed { count: 0, .. }
            | What::Mesh { groups: 0 }
            | What::Indirect { commands: 0, .. } => return Ok(()),
            What::Records { records, .. } if records.is_empty() => return Ok(()),
            What::Vertices { instances: 0, .. } | What::Indexed { instances: 0, .. } => {
                return Ok(());
            }
            _ => {}
        }
        // Indexed rectangle lists with per-vertex inputs (e.g. reflection
        // tiles via `PS_CompositeIndirectDrawBlend`): expand 3 indexed corners
        // per rectangle into 6 non-indexed triangle vertices on the GPU in a
        // compute pre-pass before the render pass opens.
        let mut indexed_expanded: Option<Vec<(u32, Buffer, usize)>> = None;
        if rectangles
            && !mesh
            && !self.wireframe
            && matches!(
                &what,
                What::Indexed { .. }
                    | What::Indirect {
                        kind: INDIRECT_INDEXED,
                        ..
                    }
                    | What::Records {
                        kind: INDIRECT_INDEXED,
                        ..
                    }
            )
            && let Some((slot_inputs, pos_input)) = self.prepare_indexed_rect_inputs(g, state)?
        {
            let (idx_view, idx_kind, each) = self.index_buffer(state)?;
            let total_indices = indirect::indices_of(state.index).min(u64::from(u32::MAX)) as u32;
            let index_is_u16 = idx_kind == MTLIndexType::UInt16;
            match what {
                What::Indexed {
                    count,
                    instances,
                    first_index,
                    base_vertex,
                    first_instance,
                } => {
                    let index = state.index.unwrap_or_default();
                    let offset = (first_index as usize).saturating_mul(each);
                    if offset.saturating_add(count.saturating_mul(each)) > index.bytes as usize {
                        return Err("an indexed draw past the end of its index buffer");
                    }
                    let rects = count / 3;
                    if rects == 0 {
                        return Ok(());
                    }
                    let rec: [u32; 5] = [
                        count as u32,
                        instances as u32,
                        first_index,
                        base_vertex as u32,
                        first_instance as u32,
                    ];
                    let mut bytes = [0u8; 20];
                    for (k, w) in rec.iter().enumerate() {
                        bytes[k * 4..(k + 1) * 4].copy_from_slice(&w.to_le_bytes());
                    }
                    let in_args = self.scratch(&bytes).ok_or("Metal made no buffer")?;
                    let expanded = self
                        .expand_indexed_rects(
                            &in_args,
                            0,
                            20,
                            1,
                            rects,
                            &idx_view.buffer,
                            idx_view.offset,
                            total_indices,
                            index_is_u16,
                            &slot_inputs,
                            pos_input.as_ref(),
                            false,
                        )
                        .ok_or("indexed rectangles could not be expanded on the GPU")?;
                    indexed_expanded = Some(expanded.slots);
                    what = What::Vertices {
                        first: 0,
                        count: rects * 6,
                        instances,
                        first_instance,
                    };
                }
                What::Records {
                    kind: INDIRECT_INDEXED,
                    records,
                } => {
                    let max_rects = records
                        .iter()
                        .map(|r| (r[0] / 3) as usize)
                        .max()
                        .unwrap_or(0);
                    if max_rects == 0 {
                        return Ok(());
                    }
                    let mut bytes = Vec::with_capacity(records.len() * 20);
                    for r in &records {
                        for w in r {
                            bytes.extend_from_slice(&w.to_le_bytes());
                        }
                    }
                    let in_args = self.scratch(&bytes).ok_or("Metal made no buffer")?;
                    let expanded = self
                        .expand_indexed_rects(
                            &in_args,
                            0,
                            20,
                            records.len(),
                            max_rects,
                            &idx_view.buffer,
                            idx_view.offset,
                            total_indices,
                            index_is_u16,
                            &slot_inputs,
                            pos_input.as_ref(),
                            false,
                        )
                        .ok_or("indexed rectangles could not be expanded on the GPU")?;
                    let mut out_records = Vec::with_capacity(records.len());
                    for (i, r) in records.iter().enumerate() {
                        let rects = r[0] / 3;
                        if rects > 0 && r[1] > 0 {
                            out_records.push([
                                rects * 6,
                                r[1],
                                (i * max_rects * 6) as u32,
                                r[4],
                                0,
                            ]);
                        }
                    }
                    if out_records.is_empty() {
                        return Ok(());
                    }
                    indexed_expanded = Some(expanded.slots);
                    what = What::Records {
                        kind: INDIRECT_DRAW,
                        records: out_records,
                    };
                }
                What::Indirect {
                    kind: INDIRECT_INDEXED,
                    commands,
                    stride,
                    buffer,
                    offset,
                } => {
                    let max_rects = (total_indices / 3) as usize;
                    if max_rects == 0 {
                        return Ok(());
                    }
                    let expanded = self
                        .expand_indexed_rects(
                            &buffer,
                            offset,
                            stride,
                            commands,
                            max_rects,
                            &idx_view.buffer,
                            idx_view.offset,
                            total_indices,
                            index_is_u16,
                            &slot_inputs,
                            pos_input.as_ref(),
                            true,
                        )
                        .ok_or("indexed rectangles could not be expanded on the GPU")?;
                    let out_args = expanded.out_args.ok_or("Metal made no buffer")?;
                    indexed_expanded = Some(expanded.slots);
                    what = What::Indirect {
                        kind: INDIRECT_DRAW,
                        commands,
                        stride: 16,
                        buffer: out_args,
                        offset: 0,
                    };
                }
                other => {
                    what = other;
                }
            }
        }
        let targetless_size = state
            .viewports
            .first()
            .map(|v| {
                (
                    v.width.ceil().max(0.0) as u32,
                    v.height.ceil().max(0.0) as u32,
                )
            })
            .filter(|&(w, h)| w > 0 && h > 0)
            .or_else(|| {
                state
                    .scissors
                    .first()
                    .map(|r| {
                        (
                            (r.right - r.left).max(0) as u32,
                            (r.bottom - r.top).max(0) as u32,
                        )
                    })
                    .filter(|&(w, h)| w > 0 && h > 0)
            });
        self.pass(&state.targets, targetless_size)?;
        let (variant, size, has_depth, has_stencil, overlay) = match &self.pass {
            Some(p) => (p.variant, p.size, p.depth, p.stencil, p.overlay),
            None => return Err("Metal made no render pass"),
        };
        if self.wireframe && wire::clay() && !has_depth {
            return Err("a pass without a depth target (left out of the clay view)");
        }
        let metal = match {
            let _g0 = super::g0::scope(super::g0::DRAW_PIPELINE);
            pipeline.render(host, description, &variant)
        } {
            Ok(metal) => metal,
            Err(e) => {
                // The reason, kept for the run: there are few distinct ones.
                static REASONS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
                let reason = e.reason();
                let mut reasons = REASONS.lock().unwrap_or_else(|e| e.into_inner());
                return Err(match reasons.iter().find(|r| **r == reason) {
                    Some(known) => known,
                    None if reasons.len() < 256 => {
                        reasons.push(Box::leak(reason.into_boxed_str()));
                        reasons[reasons.len() - 1]
                    }
                    None => "no pipeline state for these targets",
                });
            }
        };
        // The scissor: inside the targets, and not empty.
        let scissor = state
            .scissors
            .first()
            .copied()
            .unwrap_or(super::record::Rect {
                left: 0,
                top: 0,
                right: size.0 as i32,
                bottom: size.1 as i32,
            });
        let (left, top) = (
            scissor.left.clamp(0, size.0 as i32),
            scissor.top.clamp(0, size.1 as i32),
        );
        let (right, bottom) = (
            scissor.right.clamp(left, size.0 as i32),
            scissor.bottom.clamp(top, size.1 as i32),
        );
        if right == left || bottom == top {
            return Ok(());
        }
        // (`XH_GPU_ABLATE`, a scissor class's frame: drawn through one pixel at
        // the origin. The pass's last state holds this rectangle, so the next
        // draw sets its own again.)
        let (left, top, right, bottom) = if super::ablate::on() && super::ablate::scissor() {
            (0, 0, 1, 1)
        } else {
            (left, top, right, bottom)
        };
        let class_plane = state
            .targets
            .depth
            .as_ref()
            .is_some_and(|t| (118..=120).contains(&t.texture.dxgi));
        let Some(depth_state) = depth_state_for(host, g, has_depth, has_stencil, class_plane)
        else {
            return Err("Metal made no depth-stencil state");
        };
        let heaps = Heaps {
            views: heaps::of(host, state.heaps[0]),
            samplers: heaps::of(host, state.heaps[1]),
        };
        let Some(pass) = self.pass.as_mut() else {
            return Err("Metal made no render pass");
        };
        let encoder = pass.encoder.clone();
        let mut resident = std::mem::take(&mut pass.resident);
        let bound = (|| {
            let e = Encoder::Render(&encoder);
            self.bind(
                &e,
                if mesh { Table::Mesh } else { Table::Vertex },
                geometry,
                record,
                &heaps,
                &mut resident,
                0,
            )?;
            if variant.wireframe {
                // (Clay: where the eye looks through the pass, and a
                // focal length for a field of view of some fifty degrees.)
                let colour = if wire::clay() {
                    [
                        size.0 as f32 / 2.0,
                        size.1 as f32 / 2.0,
                        size.1 as f32 * 1.07,
                        0.0,
                    ]
                } else {
                    wire::colour(state.pipeline)
                };
                // SAFETY: Metal copies the bytes at this call.
                unsafe {
                    encoder.setFragmentBytes_length_atIndex(NonNull::from(&colour).cast(), 16, 0)
                };
            } else if let Some(Ok(pixel)) = &pipeline.pixel {
                self.bind(&e, Table::Fragment, pixel, record, &heaps, &mut resident, 0)?;
            }
            Ok::<(), Skip>(())
        })();
        if let Some(pass) = self.pass.as_mut() {
            pass.resident = resident;
        }
        bound?;
        if let Some(program) = &flow {
            super::flow::draw(program, state, overlay);
        }
        // Vertex buffers of the input layout; rectangles are completed in
        // buffers of the backend's.
        // A rectangle whose corners the vertex stage makes from the vertex
        // number alone, one to a draw (or to an instance): drawn as a strip
        // of four, the stage asked for corner 3 as well. The title's stages
        // of this kind take the corner from the number's bits (a table of
        // four), so number 3 is the corner across from 0; drawn as its first
        // triangle the sun's light and every tiled pass covered half of each
        // rectangle (run v1). `XH_GPU_RECT_STRIP=0`: the first triangle only.
        let mut rect_strip = false;
        if !mesh {
            if let Some(indexed_slots) = indexed_expanded {
                for (slot, buffer, stride) in &indexed_slots {
                    // SAFETY: live scratch buffer of expanded vertices.
                    unsafe {
                        encoder.setVertexBuffer_offset_attributeStride_atIndex(
                            Some(&buffer.0),
                            0,
                            *stride,
                            xenora_shader_metal::runtime::VERTEX_BUFFER_BIND_POINT as usize
                                + *slot as usize,
                        );
                    }
                }
                for slot in g
                    .inputs
                    .iter()
                    .map(|e| e.slot)
                    .collect::<std::collections::BTreeSet<u32>>()
                {
                    if indexed_slots.iter().any(|(s, _, _)| *s == slot) {
                        continue;
                    }
                    let Some(v) = state
                        .vertex
                        .get(slot as usize)
                        .copied()
                        .flatten()
                        .filter(|v| v.address != 0 && v.bytes != 0)
                    else {
                        return Err("an input layout slot without a vertex buffer");
                    };
                    let Some(memory) =
                        self.views
                            .of(host, v.address as usize, v.bytes as usize, false)
                    else {
                        return Err("a vertex buffer in memory that is not there");
                    };
                    // SAFETY: a live buffer and an offset inside it.
                    unsafe {
                        encoder.setVertexBuffer_offset_attributeStride_atIndex(
                            Some(&memory.buffer),
                            memory.offset,
                            v.stride as usize,
                            xenora_shader_metal::runtime::VERTEX_BUFFER_BIND_POINT as usize
                                + slot as usize,
                        );
                    }
                }
                add(&C.rectangles_expanded, 1);
            } else {
                let first = match what {
                    What::Vertices { first, .. } => first,
                    _ => 0,
                };
                let count = match what {
                    What::Vertices { count, .. } => count,
                    _ => 0,
                };
                let expanded = rectangles
                    && matches!(what, What::Vertices { .. })
                    && self.rectangles(&encoder, g, state, first, count)?;
                if expanded && let What::Vertices { first, count, .. } = &mut what {
                    (*first, *count) = (0, *count / 3 * 6);
                } else if rectangles {
                    // Without vertex inputs (or indexed, in the wireframe view) the corners come from the vertex
                    // number, which only the vertex stage can turn into the
                    // fourth: each rectangle is drawn as its first triangle.
                    add(&C.rectangles_as_triangles, 1);
                    static STRIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    rect_strip = matches!(what, What::Vertices { count: 3, .. })
                        && *STRIP.get_or_init(|| {
                            std::env::var("XH_GPU_RECT_STRIP").map_or(true, |v| v != "0")
                        });
                }
                if !expanded {
                    for slot in g
                        .inputs
                        .iter()
                        .map(|e| e.slot)
                        .collect::<std::collections::BTreeSet<u32>>()
                    {
                        let Some(v) = state
                            .vertex
                            .get(slot as usize)
                            .copied()
                            .flatten()
                            .filter(|v| v.address != 0 && v.bytes != 0)
                        else {
                            return Err("an input layout slot without a vertex buffer");
                        };
                        let Some(memory) =
                            self.views
                                .of(host, v.address as usize, v.bytes as usize, false)
                        else {
                            return Err("a vertex buffer in memory that is not there");
                        };
                        // SAFETY: a live buffer and an offset inside it.
                        unsafe {
                            encoder.setVertexBuffer_offset_attributeStride_atIndex(
                                Some(&memory.buffer),
                                memory.offset,
                                v.stride as usize,
                                xenora_shader_metal::runtime::VERTEX_BUFFER_BIND_POINT as usize
                                    + slot as usize,
                            );
                        }
                    }
                }
            }
        }
        // Encoder state (`state_filter`: what the pass has from the draw
        // before is not set again).
        let viewport = state
            .viewports
            .first()
            .copied()
            .unwrap_or(super::record::Viewport {
                x: 0.0,
                y: 0.0,
                width: size.0 as f32,
                height: size.1 as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            });
        // (A conservative draw's shift: see `Run::draw`.)
        let viewport = match self.jitter {
            Some((dx, dy)) => super::record::Viewport {
                x: viewport.x + dx,
                y: viewport.y + dy,
                ..viewport
            },
            None => viewport,
        };
        // (`XH_GPU_CULL=none`: nothing is culled by its facing, an
        // experiment: the ground seen through the first room's window came
        // out as every other triangle, run r3.)
        static NO_CULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_cull =
            *NO_CULL.get_or_init(|| std::env::var("XH_GPU_CULL").as_deref() == Ok("none"));
        // (`XH_GPU_NO_WORK`: the draw is encoded into one texel, with next to no vertices.)
        let no_work = super::g0::no_work();
        let (left, top, right, bottom) = if no_work {
            super::g0::NO_WORK_DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (0, 0, 1, 1)
        } else {
            (left, top, right, bottom)
        };
        let g0_state = super::g0::scope(super::g0::DRAW_STATE);
        let now = Fixed {
            viewport: [
                viewport.x,
                viewport.y,
                viewport.width,
                viewport.height,
                viewport.min_depth,
                viewport.max_depth,
            ]
            .map(f32::to_bits),
            scissor: [left, top, right, bottom],
            stencil_ref: state.stencil_ref,
            cull: match g.cull {
                _ if no_cull => MTLCullMode::None,
                2 => MTLCullMode::Front,
                3 => MTLCullMode::Back,
                _ => MTLCullMode::None,
            },
            winding: if g.front_counter_clockwise {
                MTLWinding::CounterClockwise
            } else {
                MTLWinding::Clockwise
            },
            fill: if (variant.wireframe && !wire::clay()) || g.fill == 2 {
                MTLTriangleFillMode::Lines
            } else {
                MTLTriangleFillMode::Fill
            },
            bias: [
                g.depth_bias as f32,
                g.slope_scaled_depth_bias,
                g.depth_bias_clamp,
            ]
            .map(f32::to_bits),
            clip: if g.depth_clip {
                MTLDepthClipMode::Clip
            } else {
                MTLDepthClipMode::Clamp
            },
            blend: state.blend_factor.map(f32::to_bits),
        };
        let this = Last {
            pipeline: addr::<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>(&metal),
            depth: addr::<ProtocolObject<dyn MTLDepthStencilState>>(&depth_state),
            fixed: now,
        };
        let was = if state_filter() {
            self.pass.as_mut().and_then(|p| p.last.replace(this))
        } else {
            None
        };
        let was_fixed = was.map(|w| w.fixed);
        if was.is_none_or(|w| w.pipeline != this.pipeline) {
            encoder.setRenderPipelineState(&metal);
        }
        if was_fixed.is_none_or(|w| w.viewport != now.viewport) {
            encoder.setViewport(MTLViewport {
                originX: f64::from(viewport.x),
                originY: f64::from(viewport.y),
                width: f64::from(viewport.width),
                height: f64::from(viewport.height),
                znear: f64::from(viewport.min_depth),
                zfar: f64::from(viewport.max_depth),
            });
        }
        if was_fixed.is_none_or(|w| w.scissor != now.scissor) {
            encoder.setScissorRect(MTLScissorRect {
                x: left as usize,
                y: top as usize,
                width: (right - left) as usize,
                height: (bottom - top) as usize,
            });
        }
        if was.is_none_or(|w| w.depth != this.depth) {
            encoder.setDepthStencilState(Some(&depth_state));
        }
        if was_fixed.is_none_or(|w| w.stencil_ref != now.stencil_ref) {
            encoder.setStencilReferenceValue(state.stencil_ref);
        }
        if was_fixed.is_none_or(|w| w.cull != now.cull) {
            encoder.setCullMode(now.cull);
        }
        if was_fixed.is_none_or(|w| w.winding != now.winding) {
            encoder.setFrontFacingWinding(now.winding);
        }
        if was_fixed.is_none_or(|w| w.fill != now.fill) {
            encoder.setTriangleFillMode(now.fill);
        }
        if was_fixed.is_none_or(|w| w.bias != now.bias) {
            encoder.setDepthBias_slopeScale_clamp(
                g.depth_bias as f32,
                g.slope_scaled_depth_bias,
                g.depth_bias_clamp,
            );
        }
        if was_fixed.is_none_or(|w| w.clip != now.clip) {
            encoder.setDepthClipMode(now.clip);
        }
        if was_fixed.is_none_or(|w| w.blend != now.blend) {
            let [r, green, b, a] = state.blend_factor;
            encoder.setBlendColorRed_green_blue_alpha(r, green, b, a);
        }
        drop(g0_state);
        // The draw.
        let g0_call = super::g0::scope(super::g0::DRAW_CALL);
        let direct = match &what {
            What::Vertices {
                count,
                instances,
                first,
                ..
            } => Some([*count as u32, *instances as u32, *first as u32]),
            What::Indexed {
                count,
                instances,
                first_index,
                ..
            } => Some([*count as u32, *instances as u32, *first_index]),
            What::Mesh { groups } => Some([*groups as u32, 1, 1]),
            What::Indirect { .. } => None,
            What::Records { .. } => None,
        };
        let indirect = match &what {
            What::Indirect { commands, .. } => Some(*commands as u32),
            _ => None,
        };
        let params = |words: [u32; 5], index_type: u16| {
            // SAFETY: Metal copies the bytes at these calls.
            unsafe {
                encoder.setVertexBytes_length_atIndex(
                    NonNull::from(&words).cast(),
                    20,
                    xenora_shader_metal::runtime::DRAW_ARGUMENTS_BIND_POINT as usize,
                );
                encoder.setVertexBytes_length_atIndex(
                    NonNull::from(&index_type).cast(),
                    2,
                    xenora_shader_metal::runtime::UNIFORMS_BIND_POINT as usize,
                );
            }
        };
        // Rectangles the vertex stage makes from the vertex number, several
        // to a draw (the title's tiled lighting and weathering): drawn a
        // second time below with the stage's continuation form
        // (`shader::translate_rect_continuation`), which covers the other
        // half of each. What that draw is, kept from here:
        enum Again {
            Vertices(usize, usize, usize, usize),
            Indexed(usize, usize, u32, i32, usize),
            Indirect(Buffer, usize, usize, usize),
            IndirectIndexed(Buffer, usize, usize, usize),
            Records(Vec<[u32; 5]>),
            RecordsIndexed(Vec<[u32; 5]>),
        }
        let again = if rectangles
            && !mesh
            && !rect_strip
            && !self.wireframe
            && g.inputs.is_empty()
            && pipeline.continuation.is_some()
            && super::pipeline::rect_continuation()
        {
            match &what {
                What::Vertices {
                    first,
                    count,
                    instances,
                    first_instance,
                } => Some(Again::Vertices(*first, *count, *instances, *first_instance)),
                What::Indexed {
                    count,
                    instances,
                    first_index,
                    base_vertex,
                    first_instance,
                } => Some(Again::Indexed(
                    *count,
                    *instances,
                    *first_index,
                    *base_vertex,
                    *first_instance,
                )),
                What::Indirect {
                    kind: INDIRECT_DRAW,
                    commands,
                    stride,
                    buffer,
                    offset,
                } => Some(Again::Indirect(buffer.clone(), *offset, *commands, *stride)),
                What::Indirect {
                    kind: INDIRECT_INDEXED,
                    commands,
                    stride,
                    buffer,
                    offset,
                } => Some(Again::IndirectIndexed(
                    buffer.clone(),
                    *offset,
                    *commands,
                    *stride,
                )),
                What::Records {
                    kind: INDIRECT_DRAW,
                    records,
                } => Some(Again::Records(records.clone())),
                What::Records {
                    kind: INDIRECT_INDEXED,
                    records,
                } => Some(Again::RecordsIndexed(records.clone())),
                _ => None,
            }
        } else {
            None
        };
        match what {
            What::Vertices {
                first,
                count,
                instances,
                first_instance,
            } => {
                let (primitive, count) = if rect_strip {
                    (MTLPrimitiveType::TriangleStrip, 4)
                } else {
                    (primitive, count)
                };
                let (count, instances) = if no_work {
                    (count.min(3), instances.min(1))
                } else {
                    (count, instances)
                };
                params(
                    [
                        count as u32,
                        instances as u32,
                        first as u32,
                        first_instance as u32,
                        0,
                    ],
                    0,
                );
                // SAFETY: counts of the title's draw; the buffers bound
                // above are what the stage reads.
                unsafe {
                    encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        primitive,
                        first,
                        count,
                        instances,
                        first_instance,
                    )
                };
            }
            What::Indirect {
                kind,
                commands,
                stride,
                buffer,
                offset,
            } => {
                let records = super::buffers::View {
                    buffer,
                    offset,
                    copy: false,
                    arena_resident: false,
                };
                let index = if kind == INDIRECT_INDEXED {
                    Some(self.index_buffer(state)?)
                } else {
                    None
                };
                let threads = match &geometry.info.reflection.stage {
                    StageInfo::Mesh(info) => info.num_threads,
                    _ => [1, 1, 1],
                };
                let index_type: u16 = index.as_ref().map_or(0, |(_, kind, _)| kind.0 as u16 + 1);
                for i in 0..commands {
                    let at = records.offset + i * stride;
                    // SAFETY: each record lies inside the buffer over the
                    // arguments (wrapped whole above); the draw arguments
                    // the vertex stage may read are the record itself,
                    // whose layout is Metal's indirect arguments'.
                    unsafe {
                        if kind != INDIRECT_MESH {
                            encoder.setVertexBuffer_offset_atIndex(
                                Some(&records.buffer),
                                at,
                                xenora_shader_metal::runtime::DRAW_ARGUMENTS_BIND_POINT as usize,
                            );
                            encoder.setVertexBytes_length_atIndex(
                                NonNull::from(&index_type).cast(),
                                2,
                                xenora_shader_metal::runtime::UNIFORMS_BIND_POINT as usize,
                            );
                        }
                        if no_work {
                            // (A direct draw in the indirect one's place: the GPU's count is not read.)
                            if kind == INDIRECT_MESH {
                                encoder.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                                    MTLSize { width: 1, height: 1, depth: 1 },
                                    MTLSize { width: 1, height: 1, depth: 1 },
                                    MTLSize { width: threads[0].max(1) as usize, height: threads[1].max(1) as usize, depth: threads[2].max(1) as usize },
                                );
                            } else {
                                encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(primitive, 0, 3, 1, 0);
                            }
                            continue;
                        }
                        match (&index, kind) {
                            (Some((memory, index_kind, _)), _) => encoder
                                .drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(primitive, *index_kind, &memory.buffer, memory.offset, &records.buffer, at),
                            (None, INDIRECT_MESH) => encoder.drawMeshThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                                &records.buffer,
                                at,
                                MTLSize { width: 1, height: 1, depth: 1 },
                                MTLSize { width: threads[0].max(1) as usize, height: threads[1].max(1) as usize, depth: threads[2].max(1) as usize },
                            ),
                            (None, _) => encoder.drawPrimitives_indirectBuffer_indirectBufferOffset(primitive, &records.buffer, at),
                        }
                    }
                }
                add(&C.indirect_commands, commands as u64);
            }
            What::Records { kind, records } => {
                let index = if kind == INDIRECT_INDEXED {
                    Some(self.index_buffer(state)?)
                } else {
                    None
                };
                let threads = match &geometry.info.reflection.stage {
                    StageInfo::Mesh(info) => info.num_threads,
                    _ => [1, 1, 1],
                };
                for r in &records {
                    // (`XH_GPU_NO_WORK`: three indices or vertices, one instance, one mesh group.)
                    let clamped = if kind == INDIRECT_MESH {
                        [r[0].min(1), r[1].min(1), r[2].min(1), r[3], r[4]]
                    } else {
                        [r[0].min(3), r[1].min(1), r[2], r[3], r[4]]
                    };
                    let r = if no_work { &clamped } else { r };
                    match (&index, kind) {
                        (Some((memory, index_kind, each)), _) => {
                            params(*r, index_kind.0 as u16 + 1);
                            // SAFETY: the indices lie inside the buffer
                            // (checked when the record was read).
                            unsafe {
                                encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                                    primitive,
                                    r[0] as usize,
                                    *index_kind,
                                    &memory.buffer,
                                    memory.offset + r[2] as usize * each,
                                    r[1] as usize,
                                    r[3] as i32 as isize,
                                    r[4] as usize,
                                );
                            }
                        }
                        (None, INDIRECT_MESH) => encoder.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                            MTLSize { width: r[0] as usize, height: r[1] as usize, depth: r[2] as usize },
                            MTLSize { width: 1, height: 1, depth: 1 },
                            MTLSize { width: threads[0].max(1) as usize, height: threads[1].max(1) as usize, depth: threads[2].max(1) as usize },
                        ),
                        (None, _) => {
                            params([r[0], r[1], r[2], r[3], 0], 0);
                            // SAFETY: counts of the title's record, bounded
                            // when it was read.
                            unsafe { encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(primitive, r[2] as usize, r[0] as usize, r[1] as usize, r[3] as usize) };
                        }
                    }
                }
                add(&C.indirect_commands, records.len() as u64);
            }
            What::Indexed {
                count,
                instances,
                first_index,
                base_vertex,
                first_instance,
            } => {
                let (memory, kind, each) = self.index_buffer(state)?;
                let index = state.index.unwrap_or_default();
                let offset = first_index as usize * each;
                if offset + count * each > index.bytes as usize {
                    return Err("an indexed draw past the end of its index buffer");
                }
                let (count, instances) = if no_work {
                    (count.min(3), instances.min(1))
                } else {
                    (count, instances)
                };
                params(
                    [
                        count as u32,
                        instances as u32,
                        first_index,
                        base_vertex as u32,
                        first_instance as u32,
                    ],
                    kind.0 as u16 + 1,
                );
                // SAFETY: the indices lie inside the buffer (checked).
                unsafe {
                    encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                        primitive,
                        count,
                        kind,
                        &memory.buffer,
                        memory.offset + offset,
                        instances,
                        base_vertex as isize,
                        first_instance,
                    );
                }
            }
            What::Mesh { groups } => {
                let threads = match &geometry.info.reflection.stage {
                    StageInfo::Mesh(info) => info.num_threads,
                    _ => [1, 1, 1],
                };
                let one = MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                };
                let groups = if no_work { groups.min(1) } else { groups };
                // The console numbers mesh groups along x only.
                encoder.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                    MTLSize {
                        width: groups,
                        height: 1,
                        depth: 1,
                    },
                    one,
                    MTLSize {
                        width: threads[0].max(1) as usize,
                        height: threads[1].max(1) as usize,
                        depth: threads[2].max(1) as usize,
                    },
                );
            }
        }
        if let Some(again) = again
            && let Ok(second) = pipeline.render(
                host,
                description,
                &Variant {
                    continuation: true,
                    ..variant
                },
            )
        {
            encoder.setRenderPipelineState(&second.0);
            // (The next draw sets its own state again.)
            if let Some(last) = self.pass.as_mut().and_then(|p| p.last.as_mut()) {
                last.pipeline = 0;
            }
            match again {
                Again::Vertices(first, count, instances, first_instance) => {
                    params(
                        [
                            count as u32,
                            instances as u32,
                            first as u32,
                            first_instance as u32,
                            0,
                        ],
                        0,
                    );
                    // SAFETY: the title's draw again, with the same buffers bound.
                    unsafe {
                        encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                            primitive,
                            first,
                            count,
                            instances,
                            first_instance,
                        )
                    };
                }
                Again::Indexed(count, instances, first_index, base_vertex, first_instance) => {
                    let (memory, index_kind, each) = self.index_buffer(state)?;
                    let offset = first_index as usize * each;
                    params(
                        [
                            count as u32,
                            instances as u32,
                            first_index,
                            base_vertex as u32,
                            first_instance as u32,
                        ],
                        index_kind.0 as u16 + 1,
                    );
                    // SAFETY: the indices were checked in the first pass.
                    unsafe {
                        encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                            primitive,
                            count,
                            index_kind,
                            &memory.buffer,
                            memory.offset + offset,
                            instances,
                            base_vertex as isize,
                            first_instance,
                        );
                    }
                }
                Again::Indirect(buffer, offset, commands, stride) => {
                    let index_type = 0u16;
                    for i in 0..commands {
                        let at = offset + i * stride;
                        // SAFETY: the records the first pass drew from.
                        unsafe {
                            encoder.setVertexBuffer_offset_atIndex(
                                Some(&buffer.0),
                                at,
                                xenora_shader_metal::runtime::DRAW_ARGUMENTS_BIND_POINT as usize,
                            );
                            encoder.setVertexBytes_length_atIndex(
                                NonNull::from(&index_type).cast(),
                                2,
                                xenora_shader_metal::runtime::UNIFORMS_BIND_POINT as usize,
                            );
                            encoder.drawPrimitives_indirectBuffer_indirectBufferOffset(
                                primitive, &buffer.0, at,
                            );
                        }
                    }
                }
                Again::IndirectIndexed(buffer, offset, commands, stride) => {
                    let (memory, index_kind, _) = self.index_buffer(state)?;
                    let index_type: u16 = index_kind.0 as u16 + 1;
                    for i in 0..commands {
                        let at = offset + i * stride;
                        // SAFETY: the records and index buffer the first pass drew from.
                        unsafe {
                            encoder.setVertexBuffer_offset_atIndex(
                                Some(&buffer.0),
                                at,
                                xenora_shader_metal::runtime::DRAW_ARGUMENTS_BIND_POINT as usize,
                            );
                            encoder.setVertexBytes_length_atIndex(
                                NonNull::from(&index_type).cast(),
                                2,
                                xenora_shader_metal::runtime::UNIFORMS_BIND_POINT as usize,
                            );
                            encoder.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(primitive, index_kind, &memory.buffer, memory.offset, &buffer.0, at);
                        }
                    }
                }
                Again::Records(records) => {
                    for r in &records {
                        params([r[0], r[1], r[2], r[3], 0], 0);
                        // SAFETY: counts of the title's record, bounded when it was read.
                        unsafe {
                            encoder
                                .drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                                    primitive,
                                    r[2] as usize,
                                    r[0] as usize,
                                    r[1] as usize,
                                    r[3] as usize,
                                )
                        };
                    }
                }
                Again::RecordsIndexed(records) => {
                    let (memory, index_kind, each) = self.index_buffer(state)?;
                    for r in &records {
                        params(*r, index_kind.0 as u16 + 1);
                        // SAFETY: the indices were checked when the records were read.
                        unsafe {
                            encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                                primitive,
                                r[0] as usize,
                                index_kind,
                                &memory.buffer,
                                memory.offset + r[2] as usize * each,
                                r[1] as usize,
                                r[3] as i32 as isize,
                                r[4] as usize,
                            );
                        }
                    }
                }
            }
            add(&C.rectangles_expanded, 1);
        }
        drop(g0_call);
        if let Some(numbers) = direct {
            self.encoded.push(super::exec::Encoded {
                encoder: self.encoder_n,
                shader: geometry.clone(),
                what: if mesh { "mesh dispatch" } else { "draw" },
                numbers,
                arguments: 0,
                records: 0,
                pass: super::gputime::layout(state),
                bound: None,
            });
        }
        if let Some(records) = indirect {
            let what = if mesh {
                "indirect mesh dispatch (records in a buffer)"
            } else {
                "indirect draw (records in a buffer)"
            };
            self.encoded.push(super::exec::Encoded {
                encoder: self.encoder_n,
                shader: geometry.clone(),
                what,
                numbers: [0; 3],
                arguments: 0,
                records,
                pass: super::gputime::layout(state),
                bound: None,
            });
        }
        if overlay && let Some(pass) = self.pass.as_mut() {
            pass.overlay_draws += 1;
        }
        Ok(())
    }

    /// The bound index buffer over the title's memory, its index type and
    /// the bytes of an index.
    fn index_buffer(
        &mut self,
        state: &DrawState,
    ) -> Result<(super::buffers::View, MTLIndexType, usize), Skip> {
        let Some(index) = state.index.filter(|i| i.address != 0 && i.bytes != 0) else {
            return Err("an indexed draw without an index buffer");
        };
        let (kind, each) = match index.format {
            57 => (MTLIndexType::UInt16, 2usize),
            42 => (MTLIndexType::UInt32, 4),
            _ => return Err("an index buffer of an unknown format"),
        };
        match self.views.of(
            self.host,
            index.address as usize,
            index.bytes as usize,
            false,
        ) {
            Some(memory) => Ok((memory, kind, each)),
            None => Err("an index buffer in memory that is not there"),
        }
    }

    /// How many records an indirect execution runs: the signature's one
    /// argument each, `max` of them, or fewer if the title names a count in
    /// GPU memory. That count may be what an earlier dispatch of this list
    /// wrote: what was encoded so far runs first, then it is read.
    pub(super) fn indirect_commands(
        &mut self,
        signature: usize,
        kind: u32,
        stride: u32,
        max: u32,
        arguments: u64,
        count: u64,
    ) -> Result<usize, Skip> {
        const MOST: u32 = 1 << 16;
        let least = match kind {
            INDIRECT_DRAW => 16,
            INDIRECT_INDEXED => 20,
            _ => 12,
        };
        match crate::signature::layout(signature as crate::object::This) {
            Some((_, [_])) => {}
            _ => {
                return Err(
                    "an indirect execution whose signature has more than one argument (it changes root arguments)",
                );
            }
        }
        if arguments == 0 || stride < least {
            return Err("an indirect execution without arguments in a buffer");
        }
        let mut commands = max;
        if count != 0 {
            self.flush();
            let mut word = [0u8; 4];
            if !crate::null::read_into(count as *const u8, &mut word) {
                return Err("an indirect execution whose count is in memory that is not there");
            }
            commands = commands.min(u32::from_le_bytes(word));
            add(&C.indirect_counts_read, 1);
        }
        if commands > MOST {
            return Err("an indirect execution of more than 65536 records");
        }
        Ok(commands as usize)
    }

    /// The records of an indirect execution, read from the title's memory
    /// once the GPU has written what it was to write there: what was
    /// encoded since the last dispatch runs first. Records that draw
    /// nothing are left out; so are records outside what D3D12 allows a
    /// dispatch (65535 groups a dimension, 2^22 mesh groups in all) or
    /// past their index buffer, which no title submits knowingly: they are
    /// counted and said, with the program and where they were read.
    pub(super) fn indirect_records(
        &mut self,
        kind: u32,
        stride: u32,
        commands: usize,
        arguments: u64,
        state: &DrawState,
    ) -> Result<Vec<[u32; 5]>, Skip> {
        if commands == 0 {
            return Ok(Vec::new());
        }
        if self.gpu_writes_pending {
            add(&C.indirect_flushes, 1);
            self.flush();
        }
        let words = indirect::words(kind);
        let stride = stride as usize;
        let mut bytes = vec![0u8; stride * (commands - 1) + words * 4];
        if !crate::null::read_into(arguments as *const u8, &mut bytes) {
            return Err("indirect arguments in memory that is not there");
        }
        let indices = if kind == INDIRECT_INDEXED {
            indirect::indices_of(state.index)
        } else {
            0
        };
        let mut records = Vec::new();
        if super::dump::tally(self.frame) {
            // (A draw record is empty when its instance count is, which is what the
            // LOD culls leave in the records of the levels nothing is at: for those
            // kinds the second number decides what is counted as zero.)
            let word = |i: usize, w: usize| {
                let at = i * stride + w * 4;
                u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
            };
            let by_instances = matches!(kind, INDIRECT_DRAW | INDIRECT_INDEXED);
            super::dump::tally_records(
                self.frame,
                kind,
                (0..commands).map(|i| {
                    if by_instances && word(i, 1) == 0 {
                        0
                    } else {
                        word(i, 0)
                    }
                }),
            );
        }
        // (`XH_GPU_DUMP`: the first records as the title's programs left them.)
        if super::dump::active(self.frame) {
            let raw: Vec<String> = (0..commands.min(3))
                .map(|i| {
                    let w: Vec<String> = (0..words)
                        .map(|w| {
                            let at = i * stride + w * 4;
                            format!(
                                "{:x}",
                                u32::from_le_bytes([
                                    bytes[at],
                                    bytes[at + 1],
                                    bytes[at + 2],
                                    bytes[at + 3]
                                ])
                            )
                        })
                        .collect();
                    w.join(" ")
                })
                .collect();
            super::dump::records(format!("records {commands} [{}]", raw.join("; ")));
        }
        for i in 0..commands {
            let mut r = [0u32; 5];
            for (w, word) in r.iter_mut().enumerate().take(words) {
                let at = i * stride + w * 4;
                *word =
                    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
            }
            // (The bounds: `indirect::bound`, which the kernel that bounds
            // records on the GPU applies too.)
            let (bounded, status) = indirect::bound(kind, r, indices);
            add(&C.indirect_records, 1);
            add(
                &C.indirect_mesh_not_along_x,
                u64::from(status & indirect::NOT_ALONG_X != 0),
            );
            add(
                &C.indirect_instances_clamped,
                u64::from(status & indirect::INSTANCES_CLAMPED != 0),
            );
            match status & 0xff {
                indirect::EMPTY => add(&C.indirect_records_empty, 1),
                indirect::VALID => records.push(bounded),
                _ => {
                    let n = C
                        .indirect_records_invalid
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if n < 64 || n.is_power_of_two() {
                        let shaders: Vec<String> =
                            crate::pipeline::stages(state.pipeline as crate::object::This)
                                .map(|(stage, hash, _)| format!("{stage} {hash}"))
                                .collect();
                        tracing::error!(n, kind, record = i, of = commands, words = ?&r[..words], arguments = format_args!("{arguments:#x}"), stride, indices, ?shaders, frame = self.frame, "an indirect record outside what the API allows (garbage where a program was to write arguments?): not run");
                    }
                }
            }
        }
        Ok(records)
    }

    /// Collects the per-vertex buffer views and element layouts needed by
    /// [`Run::expand_indexed_rects`] for an indexed `RECTLIST` draw. Returns
    /// `Ok(None)` if the pipeline has no per-vertex input elements.
    fn prepare_indexed_rect_inputs(
        &mut self,
        g: &Graphics,
        state: &DrawState,
    ) -> Result<Option<(Vec<indirect::RectSlotInput>, Option<indirect::RectPosInput>)>, Skip> {
        let mut next = [0u32; 32];
        let mut placed: Vec<(u32, u32, u32, bool, bool)> = Vec::new();
        for e in &g.inputs {
            let slot = e.slot.min(31) as usize;
            let size =
                xenora_shader_metal::metal::vertex_format(e.format).map_or(0, |(_, size)| size);
            let offset = if e.offset == u32::MAX {
                next[slot].next_multiple_of(size.clamp(1, 4))
            } else {
                e.offset
            };
            next[slot] = offset.saturating_add(size);
            let is_pos = e.semantic.eq_ignore_ascii_case("POSITION") && e.index == 0;
            placed.push((e.slot, offset, e.format, e.per_instance, is_pos));
        }
        if !placed.iter().any(|e| !e.3) {
            return Ok(None);
        }
        let mut slots = Vec::new();
        let mut pos_input: Option<indirect::RectPosInput> = None;
        for slot in placed
            .iter()
            .map(|e| e.0)
            .collect::<std::collections::BTreeSet<u32>>()
        {
            let per_instance = placed.iter().any(|e| e.0 == slot && e.3);
            if per_instance {
                continue;
            }
            let Some(v) = state
                .vertex
                .get(slot as usize)
                .copied()
                .flatten()
                .filter(|v| v.address != 0 && v.bytes != 0)
            else {
                return Err("an input layout slot without a vertex buffer");
            };
            let stride = v.stride as usize;
            if stride == 0 {
                return Err("rectangle vertices outside their buffer");
            }
            let Some(memory) =
                self.views
                    .of(self.host, v.address as usize, v.bytes as usize, false)
            else {
                return Err("a vertex buffer in memory that is not there");
            };
            let mut elems = Vec::new();
            for &(_, offset, format, _, is_pos) in placed.iter().filter(|e| e.0 == slot && !e.3) {
                if let Some((comps, kind)) = indirect::rect_elem_format(format) {
                    if is_pos && comps >= 2 && pos_input.is_none() {
                        pos_input = Some(indirect::RectPosInput {
                            buffer: memory.buffer.clone(),
                            offset: memory.offset,
                            bytes: v.bytes as usize,
                            stride,
                            elem_offset: offset,
                            kind,
                        });
                    }
                    elems.push(indirect::RectElem {
                        offset,
                        kind,
                        comps,
                        pad: 0,
                    });
                }
            }
            slots.push(indirect::RectSlotInput {
                slot,
                buffer: memory.buffer,
                offset: memory.offset,
                bytes: v.bytes as usize,
                stride,
                elems,
            });
        }
        if slots.is_empty() {
            return Ok(None);
        }
        Ok(Some((slots, pos_input)))
    }

    /// Binds vertex buffers holding the rectangles of vertices
    /// `first..first + count` as two triangles each, the fourth corner made
    /// from the other three (`crate::primitive`). False if the pipeline has
    /// no per-vertex inputs to make it from.
    fn rectangles(
        &mut self,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        g: &Graphics,
        state: &DrawState,
        first: usize,
        count: usize,
    ) -> Result<bool, Skip> {
        // Byte offsets as D3D12 places appended elements.
        let mut next = [0u32; 32];
        let mut placed: Vec<(u32, u32, u32, bool)> = Vec::new();
        for e in &g.inputs {
            let slot = e.slot.min(31) as usize;
            let size =
                xenora_shader_metal::metal::vertex_format(e.format).map_or(0, |(_, size)| size);
            let offset = if e.offset == u32::MAX {
                next[slot].next_multiple_of(size.clamp(1, 4))
            } else {
                e.offset
            };
            next[slot] = offset.saturating_add(size);
            placed.push((e.slot, offset, e.format, e.per_instance));
        }
        if !placed.iter().any(|e| !e.3) {
            return Ok(false);
        }
        let rects = count / 3;
        for slot in placed
            .iter()
            .map(|e| e.0)
            .collect::<std::collections::BTreeSet<u32>>()
        {
            let Some(v) = state
                .vertex
                .get(slot as usize)
                .copied()
                .flatten()
                .filter(|v| v.address != 0)
            else {
                return Err("an input layout slot without a vertex buffer");
            };
            let per_instance = placed.iter().any(|e| e.0 == slot && e.3);
            let index =
                xenora_shader_metal::runtime::VERTEX_BUFFER_BIND_POINT as usize + slot as usize;
            if per_instance {
                let Some(memory) =
                    self.views
                        .of(self.host, v.address as usize, v.bytes as usize, false)
                else {
                    return Err("a vertex buffer in memory that is not there");
                };
                // SAFETY: a live buffer and an offset inside it.
                unsafe {
                    encoder.setVertexBuffer_offset_attributeStride_atIndex(
                        Some(&memory.buffer),
                        memory.offset,
                        v.stride as usize,
                        index,
                    )
                };
                continue;
            }
            let stride = v.stride as usize;
            let elements: Vec<(u32, u32)> = placed
                .iter()
                .filter(|e| e.0 == slot)
                .map(|e| (e.1, e.2))
                .collect();
            if stride == 0 || (first + count) * stride > v.bytes as usize {
                return Err("rectangle vertices outside their buffer");
            }
            let mut source = vec![0u8; rects * 3 * stride];
            if !crate::null::read_into(
                (v.address as usize + first * stride) as *const u8,
                &mut source,
            ) {
                return Err("rectangle vertices in memory that is not there");
            }
            let mut expanded = vec![0u8; rects * 6 * stride];
            crate::primitive::expand_rects(&source, &mut expanded, stride, &elements);
            let buffer = self.scratch(&expanded).ok_or("Metal made no buffer")?;
            // SAFETY: a live buffer of whole vertices.
            unsafe {
                encoder.setVertexBuffer_offset_attributeStride_atIndex(
                    Some(&buffer),
                    0,
                    stride,
                    index,
                )
            };
        }
        add(&C.rectangles_expanded, 1);
        Ok(true)
    }

    /// Encodes a dispatch with a compute pipeline.
    /// `XH_GPU_CULL_TALLY` frames: what a meshlet culling dispatch
    /// (`CS_BatchCullMeshlets`, `_Prev`) is given, read on the CPU as the
    /// program reads it: one 24-byte record a thread group in the buffer at
    /// heap slot `constants[1]`, from the offset the per-view buffer (`t77`)
    /// begins with; the record's low 24 bits name the heap slot of the mesh's
    /// buffer, whose first word holds its meshlet count. A group whose mesh
    /// entry is null in the mirror, or of another length than the title's
    /// view, reads zeros and makes no meshlets.
    fn cull_inputs(&mut self, record: &DrawCall<'_>, pipeline: &HostPipeline) {
        if self.gpu_writes_pending {
            self.flush();
        }
        let read32 = |at: u64| -> Option<u32> {
            let mut b = [0u8; 4];
            crate::null::read_into(at as *const u8, &mut b).then(|| u32::from_le_bytes(b))
        };
        let groups = match record.call {
            Call::Dispatch { groups, .. } => groups[0],
            Call::Indirect { arguments, .. } => read32(arguments).unwrap_or(0),
            _ => 0,
        };
        let Some(mirror) = heaps::of(self.host, record.state.heaps[0]) else {
            return;
        };
        let root = record.root();
        let Some((_, slot)) = root.0.iter().find_map(|a| match a {
            RootArgument::Constants(w) if w.len() >= 2 => Some((w[0], w[1])),
            _ => None,
        }) else {
            return;
        };
        let null = heaps::nulls(self.host).map(|n| n.view());
        let mut class = [0u32; 8];
        let mut notes = Vec::new();
        let scene = (slot < mirror.count())
            .then(|| heaps::buffer_range(mirror.handle_of(slot)))
            .flatten();
        let view = pipeline
            .compute
            .as_ref()
            .and_then(|(s, _)| {
                s.used.iter().find(|u| {
                    u.root == RootType::Table && u.kind == ResourceType::Srv && u.lower_bound == 77
                })
            })
            .and_then(|u| table(root, u.slot).map(|t| t + u64::from(u.table_offset_dwords) * 4))
            .and_then(heaps::buffer_range);
        let base = view.and_then(|(at, _)| read32(at));
        for g in 0..groups.min(4096) {
            let (Some((at, len)), Some(base)) = (scene, base) else {
                class[1] += 1;
                continue;
            };
            let offset = u64::from(base) + 24 * u64::from(g);
            if offset + 24 > len {
                class[2] += 1;
                continue;
            }
            let (Some(w0), Some(w3)) = (read32(at + offset), read32(at + offset + 12)) else {
                class[7] += 1;
                continue;
            };
            let (index, first) = (w0 & 0x00ff_ffff, w3 & 0xffff);
            let k = match (index < mirror.count())
                .then(|| heaps::buffer_range(mirror.handle_of(index)))
                .flatten()
            {
                None => 3,
                Some((mesh, bytes)) => {
                    let entry = mirror.entry_at(index);
                    if Some(entry) == null || entry[0] == 0 {
                        4
                    } else if entry[2] & 0xffff_ffff != bytes & 0xffff_ffff {
                        5
                    } else if read32(mesh).is_none_or(|count| first >= count & 0x1_ffff) {
                        6
                    } else {
                        0
                    }
                }
            };
            class[k] += 1;
            if k != 0 && notes.len() < 2 {
                notes.push(format!(
                    "group {g}: slot {index} {} view {:x?} entry {:x?}",
                    super::dump::CULL_CLASSES[k],
                    crate::descriptor::view(
                        mirror.handle_of(index.min(mirror.count().saturating_sub(1)))
                    ),
                    mirror.entry_at(index.min(mirror.count().saturating_sub(1)))
                ));
            }
        }
        if scene.is_none() || base.is_none() {
            notes.push(format!(
                "scene slot {slot} range {scene:x?} entry {:x?}, per-view {view:x?} base {base:x?}",
                (slot < mirror.count()).then(|| mirror.entry_at(slot))
            ));
        }
        super::dump::cull_in(self.frame, groups, class, notes);
    }

    /// `XH_GPU_POKE=<hash>:b<register>:<dword>:<value>,...`: before a
    /// dispatch of compute program `hash`, the dword at that index of its
    /// constant buffer `register` is set to `value` in the title's memory
    /// (decimal or 0x hex; `&<mask>`: the word and the mask; `|<mask>`: the
    /// word or the mask). For a switch the title keeps in a constant buffer
    /// that the port wants the other way. Mind what the word is: a wrong
    /// one (a float written over with 1, run ri2) ended in GPU address
    /// faults.
    fn poke(&mut self, record: &DrawCall<'_>, pipeline: &HostPipeline) {
        static POKES: std::sync::OnceLock<Vec<(String, u32, u64, (u8, u32))>> =
            std::sync::OnceLock::new();
        let pokes = POKES.get_or_init(|| {
            std::env::var("XH_GPU_POKE")
                .unwrap_or_default()
                .split(',')
                .filter_map(|entry| {
                    let mut parts = entry.trim().split(':');
                    let hash = parts.next()?.trim().to_owned();
                    let register = parts.next()?.trim().strip_prefix('b')?.parse().ok()?;
                    let number = |text: &str| match text.trim().strip_prefix("0x") {
                        Some(hex) => u64::from_str_radix(hex, 16).ok(),
                        None => text.trim().parse().ok(),
                    };
                    let dword = number(parts.next()?)?;
                    let value = parts.next()?.trim();
                    let value = match (value.strip_prefix('&'), value.strip_prefix('|')) {
                        (Some(mask), _) => (1, number(mask)? as u32),
                        (_, Some(mask)) => (2, number(mask)? as u32),
                        _ => (0, number(value)? as u32),
                    };
                    Some((hash, register, dword, value))
                })
                .collect()
        });
        if pokes.is_empty() {
            return;
        }
        let Some((shader, _)) = pipeline.compute.as_ref() else {
            return;
        };
        let root = record.root();
        for (_, register, dword, value) in pokes.iter().filter(|p| p.0 == shader.hash) {
            let Some(u) = shader
                .used
                .iter()
                .find(|u| u.kind == ResourceType::Cbv && u.lower_bound == *register)
            else {
                continue;
            };
            let address = match u.root {
                RootType::Table => table(root, u.slot)
                    .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                    .and_then(heaps::buffer_at)
                    .map(|(address, _)| address),
                _ => view(root, u.slot),
            };
            let Some(address) = address.filter(|a| *a != 0) else {
                continue;
            };
            let at = address + dword * 4;
            let mut was = [0u8; 4];
            let read = crate::null::read_into(at as *const u8, &mut was);
            let value = match *value {
                (1, mask) => u32::from_le_bytes(was) & mask,
                (2, mask) => u32::from_le_bytes(was) | mask,
                (_, value) => value,
            };
            let written = read && crate::null::write_from(at as *mut u8, &value.to_le_bytes());
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                let mut head = [0u8; 8];
                let _ = crate::null::read_into(address as *const u8, &mut head);
                tracing::info!(hash = %shader.hash, register, dword, value = format_args!("{value:#x}"), at = format_args!("{at:#x}"), was = format_args!("{:#x}", u32::from_le_bytes(was)), read, written, first_words = format_args!("{:#x} {:#x}", u32::from_le_bytes([head[0], head[1], head[2], head[3]]), u32::from_le_bytes([head[4], head[5], head[6], head[7]])), frame = self.frame, "XH_GPU_POKE: a constant buffer word set before a dispatch");
            }
        }
    }

    /// `XH_GPU_SHADOW_NO_RAYS=1`: no screen tile is left to the title's
    /// shadow rays. `CS_ShadowTileClassify` 9991e29f gives each 16-pixel tile
    /// a class word (its buffer u17, at index 2 x tiles + tile; the tile
    /// count is the second word of its constant buffer b26), in which bits 2
    /// and 13 send the tile to `CS_TraceShadowRays_Checkerboard`, which has
    /// no host side: such tiles kept a tile-wide "lit" from the raster pass,
    /// a band of sunlight in square steps round every silhouette indoors
    /// (run rh2; the decoding: `analysis/host/agents/lighting/`). Before
    /// `CS_CalcRasterClassificationListCounts` eae3498e makes its lists the
    /// two bits are cleared in the title's memory, on the CPU: the GPU is
    /// waited for first.
    ///
    /// shortcut: a wait in the middle of every frame (a pass on the GPU,
    /// `Run::edit_words`, does it without: `XH_GPU_SHADOW_NO_RAYS_GPU=1`).
    fn shadow_no_rays(&mut self, record: &DrawCall<'_>, pipeline: &HostPipeline) {
        // (`XH_GPU_SHADOW_NO_RAYS=hair`: as `1`, but a tile with bit 6 keeps
        // bit 2 and loses only bit 13: it stays in ray list 19. Bit 6 was
        // taken for "hair"; run rq1 shows it on a far building's tiles, not on
        // the head's. Kept for the record; it changed nothing in ro2, ro3.
        // `XH_GPU_SHADOW_HAIR_BIT14=1`: bit 14 is set on every tile's word:
        // the hair lighting `TL_PS_*_HAIR` then takes a depth-weighted blur of
        // 13 taps of the shadow image instead of its centre texel. Run rr5:
        // the lit squares at a sunlit rim of hair become round blobs, and a
        // grid of dark dots appears on sunlit ground: not a fix, a proof that
        // the lighting reads the bit. `analysis/host/agents/hair/`.)
        static ON: std::sync::OnceLock<(u8, bool)> = std::sync::OnceLock::new();
        let (mode, hair_bit14) = *ON.get_or_init(|| {
            let mode = match std::env::var("XH_GPU_SHADOW_NO_RAYS").as_deref() {
                Ok("1") => 1,
                Ok("hair") => 2,
                _ => 0,
            };
            (
                mode,
                std::env::var("XH_GPU_SHADOW_HAIR_BIT14").is_ok_and(|v| v == "1"),
            )
        });
        if let Some((shader, _)) = pipeline.compute.as_ref()
            && matches!(
                shader.hash.as_str(),
                "0c028454b58543f0" | "9991e29feaa26e3e"
            )
        {
            super::hairshadow::chain_ran(self.frame);
        }
        // (Off: in a dumped frame the class words are still read and counted,
        // not edited.)
        if mode == 0 && !super::dump::active(self.frame) {
            return;
        }
        // (A dumped frame: what `CS_CopyShadowTileCounts` 1b665832 is given
        // (its constants: the factors it scales lists 18-24 by) and, at the
        // shadow tracer's dispatch after it, the records it wrote (one of 32
        // bytes a list), beside the address the tracer's indirect dispatch
        // reads.)
        if super::dump::active(self.frame)
            && let Some((shader, _)) = pipeline.compute.as_ref()
        {
            static COPY: std::sync::Mutex<Option<(u64, u64, Vec<u32>)>> =
                std::sync::Mutex::new(None);
            static TRACED_OUT: std::sync::Mutex<Option<(String, u64, u64)>> =
                std::sync::Mutex::new(None);
            let root = record.root();
            let of = |kind: ResourceType, register: u32| {
                let u = shader
                    .used
                    .iter()
                    .find(|u| u.kind == kind && u.lower_bound == register)?;
                match u.root {
                    RootType::Table => table(root, u.slot)
                        .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                        .and_then(heaps::buffer_at),
                    _ => view(root, u.slot).map(|address| (address, 8)),
                }
            };
            match shader.hash.as_str() {
                "1b665832ef2a0ca6" => {
                    let mut cb = [0u8; 0x28];
                    let words = of(ResourceType::Cbv, 26)
                        .filter(|(a, _)| crate::null::read_into(*a as *const u8, &mut cb))
                        .map(|_| {
                            cb.chunks_exact(4)
                                .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                                .collect::<Vec<u32>>()
                        })
                        .unwrap_or_default();
                    // (The records go to u30, the table at user data 4 + 488 dwords:
                    // `s_load_dwordx4 s[8:11], s[4:5], 0x7a0`, stored at list x 32 bytes;
                    // u43 is the per-chunk counts it sums and clears, u39 the prefix
                    // sums. wa13 read u43 by mistake.)
                    let (args, len) = of(ResourceType::Uav, 30).unwrap_or((0, 0));
                    tracing::warn!(frame = self.frame, args = format_args!("{args:#x}"), len, constants = ?words.iter().map(|w| format!("{w:#x}")).collect::<Vec<_>>(), factors = ?words.iter().skip(4).take(5).map(|w| f32::from_bits(*w)).collect::<Vec<_>>(), "XH_GPU_DUMP: CS_CopyShadowTileCounts given (b26 words; lists 22-24 scaled by words 4-6 if bit 6 of word 0, else 18/20 by word 7 and 19/21 by word 8)");
                    *COPY.lock().unwrap_or_else(|e| e.into_inner()) = Some((args, len, words));
                }
                // `CS_SetShadowMaskIndirectArgs` 495c6013 (disassembled): runs
                // right before each shadow ray dispatch and writes its 32-byte
                // arguments buffer (u50) as element 4 of the typed counter
                // buffer u31, divided by 2 - bit 1 of b5 word 0x88 when bit 0 is
                // set (the checkerboard's half), and element 5 into u51 when its
                // root constant is not 0. Its inputs, said here.
                // (At the deferred apply: what the last shadow tracer left in its
                // output buffer, now that it has run.)
                "577248728544d74b" => {
                    if let Some((hash, at, len)) =
                        TRACED_OUT.lock().unwrap_or_else(|e| e.into_inner()).take()
                    {
                        self.flush();
                        let mut bytes = vec![0u8; (len as usize).min(16 << 20)];
                        let read = crate::null::read_into(at as *const u8, &mut bytes);
                        let n = bytes.len().max(1) as f64;
                        let zero = bytes.iter().filter(|b| **b == 0).count() as f64 * 100.0 / n;
                        let full = bytes.iter().filter(|b| **b == 0xff).count() as f64 * 100.0 / n;
                        let mean = bytes.iter().map(|b| f64::from(*b)).sum::<f64>() / n;
                        tracing::warn!(frame = self.frame, tracer = %hash, at = format_args!("{at:#x}"), len, read, zero_byte_pct = format!("{zero:.2}"), ff_byte_pct = format!("{full:.2}"), mean_byte = format!("{mean:.2}"), first = ?&bytes[..bytes.len().min(48)], "XH_GPU_DUMP: a shadow tracer's output buffer after it ran (at the deferred apply)");
                    }
                }
                "495c6013589afd60" => {
                    let mut cb = [0u8; 4];
                    let checker = of(ResourceType::Cbv, 5)
                        .filter(|(a, _)| crate::null::read_into((*a + 0x88) as *const u8, &mut cb))
                        .map(|_| u32::from_le_bytes(cb));
                    let (counts, len) = of(ResourceType::Uav, 31).unwrap_or((0, 0));
                    let mut words = [0u8; 32];
                    let read =
                        counts != 0 && crate::null::read_into(counts as *const u8, &mut words);
                    let w: Vec<u32> = words
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let constant = root.0.iter().find_map(|a| {
                        if let RootArgument::Constants(c) = a {
                            c.first().copied()
                        } else {
                            None
                        }
                    });
                    tracing::warn!(
                        frame = self.frame,
                        counts = format_args!("{counts:#x}"),
                        len,
                        read,
                        words = ?w,
                        b5_0x88 = ?checker,
                        root_constant = ?constant,
                        args = %of(ResourceType::Uav, 50).map_or("?".to_owned(), |(a, l)| format!("{a:#x}+{l:#x}")),
                        args2 = %of(ResourceType::Uav, 51).map_or("?".to_owned(), |(a, l)| format!("{a:#x}+{l:#x}")),
                        "XH_GPU_DUMP: CS_SetShadowMaskIndirectArgs given (the next shadow ray dispatch's group count is words[4] / (2 - bit 1 of b5 0x88 if its bit 0))"
                    );
                }
                "559d9f0184e15fe3" | "0ea6fac38d096770" | "0873f80dd84a3c5c" => {
                    // (Where it writes: every UAV it uses, buffer or texture, with
                    // its range, so the program that takes its result can be found.)
                    let uavs: Vec<String> = shader
                        .used
                        .iter()
                        .filter(|u| u.kind == ResourceType::Uav)
                        .map(|u| {
                            format!(
                                "u{}:{}",
                                u.lower_bound,
                                of(ResourceType::Uav, u.lower_bound)
                                    .map_or("texture or unresolved".to_owned(), |(a, l)| format!(
                                        "{a:#x}+{l:#x}"
                                    ))
                            )
                        })
                        .collect();
                    let srvs: Vec<String> = shader
                        .used
                        .iter()
                        .filter(|u| u.kind == ResourceType::Srv)
                        .filter_map(|u| {
                            of(ResourceType::Srv, u.lower_bound)
                                .map(|(a, l)| format!("t{}:{a:#x}+{l:#x}", u.lower_bound))
                        })
                        .collect();
                    tracing::warn!(frame = self.frame, hash = %shader.hash, uavs = %uavs.join(" "), buffer_srvs = %srvs.join(" "), "XH_GPU_DUMP: a shadow tracer's outputs and buffer inputs");
                    if let Some(out) = shader
                        .used
                        .iter()
                        .filter(|u| u.kind == ResourceType::Uav)
                        .find_map(|u| of(ResourceType::Uav, u.lower_bound))
                    {
                        *TRACED_OUT.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some((shader.hash.clone(), out.0, out.1));
                    }
                    let copied = COPY.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    let arguments = match record.call {
                        Call::Indirect { arguments, .. } => arguments,
                        _ => 0,
                    };
                    if let Some((args, len, _)) = copied
                        && args != 0
                    {
                        self.flush();
                        let mut bytes = vec![0u8; (len as usize).min(25 * 32)];
                        let read = crate::null::read_into(args as *const u8, &mut bytes);
                        let lists: Vec<String> = bytes
                            .chunks_exact(32)
                            .enumerate()
                            .map(|(i, r)| {
                                format!(
                                    "{i}:[{} {} {}]",
                                    u32::from_le_bytes([r[0], r[1], r[2], r[3]]),
                                    u32::from_le_bytes([r[4], r[5], r[6], r[7]]),
                                    u32::from_le_bytes([r[8], r[9], r[10], r[11]])
                                )
                            })
                            .collect();
                        let list = (arguments >= args && arguments < args + len)
                            .then(|| (arguments - args) / 32);
                        tracing::warn!(frame = self.frame, hash = %shader.hash, arguments = format_args!("{arguments:#x}"), its_list = ?list, read, records = %lists.join(" "), "XH_GPU_DUMP: a shadow ray dispatch's arguments against the records CS_CopyShadowTileCounts wrote");
                        // Who wrote its arguments: a buffer copy of this frame, from which list.
                        let copy = super::exec::copied_to(arguments as usize);
                        let mut now = [0u8; 12];
                        let _ = crate::null::read_into(arguments as *const u8, &mut now);
                        let words: Vec<u32> = now
                            .chunks_exact(4)
                            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                            .collect();
                        tracing::warn!(
                            frame = self.frame,
                            hash = %shader.hash,
                            arguments = format_args!("{arguments:#x}"),
                            now = ?words,
                            in_title_buffer = %super::textures::buffer_range(arguments as usize).map_or("none".to_owned(), |(a, e)| format!("{a:#x}+{:#x}", e - a)),
                            copied_from = %copy.map_or("no copy of the dumped frames".to_owned(), |(dst, src, len, f)| if src == 0 { format!("a bottom-of-pipe write of {len} bytes at {dst:#x} in frame {f} (made by the CPU)") } else { format!("{src:#x} -> {dst:#x} len {len} in frame {f}, the source {}", if (src as u64) >= args && (src as u64) < args + len_u30(len) { format!("list {} of CS_CopyShadowTileCounts' records", (src as u64 - args) / 32) } else { "outside its records".to_owned() }) }),
                            "XH_GPU_DUMP: who wrote a shadow ray dispatch's arguments"
                        );
                    }
                }
                _ => {}
            }
        }
        #[allow(unused)]
        fn len_u30(_: usize) -> u64 {
            25 * 32
        }
        // The class words' address and the tile count, from the classifier's dispatch.
        static WORDS: std::sync::Mutex<Option<(u64, u64, u32, u32)>> = std::sync::Mutex::new(None);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let Some((shader, _)) = pipeline.compute.as_ref() else {
            return;
        };
        match shader.hash.as_str() {
            "9991e29feaa26e3e" => {
                let root = record.root();
                let of = |kind: ResourceType, register: u32| {
                    let u = shader
                        .used
                        .iter()
                        .find(|u| u.kind == kind && u.lower_bound == register)?;
                    match u.root {
                        RootType::Table => table(root, u.slot)
                            .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                            .and_then(heaps::buffer_at),
                        _ => view(root, u.slot).map(|address| (address, 8)),
                    }
                };
                let (Some((words, len)), Some((constants, _))) =
                    (of(ResourceType::Uav, 17), of(ResourceType::Cbv, 26))
                else {
                    return;
                };
                let mut head = [0u8; 8];
                if words == 0
                    || constants == 0
                    || !crate::null::read_into(constants as *const u8, &mut head)
                {
                    return;
                }
                // (b26 dword 0: the flags the list program reads bit 8 of; dword 1: the tile count.)
                let flags = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
                *WORDS.lock().unwrap_or_else(|e| e.into_inner()) = Some((
                    words,
                    len,
                    u32::from_le_bytes([head[4], head[5], head[6], head[7]]),
                    flags,
                ));
            }
            "eae3498e6553afa8" => {
                let Some((words, len, count, flags)) =
                    WORDS.lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    return;
                };
                // (`XH_GPU_SHADOW_HAIR`: bits cleared from and set on every word
                // after the ray bits: `hairshadow::mode`.)
                let (hair_clear, hair_set) = super::hairshadow::mode();
                let (first, bytes) = (u64::from(count) * 8, count as usize * 4);
                if count == 0 || count > 1 << 16 || first + bytes as u64 > len {
                    return;
                }
                // (`XH_GPU_SHADOW_NO_RAYS_GPU=1`: by a pass on the GPU between
                // the two programs, without the wait, unless the frame is dumped
                // (the words are wanted on the CPU's side then). Off by default:
                // it bought no frame time (runs rr2, rq3: the encoding thread
                // waits for the GPU as long with it) and the batch that had it
                // on ended in a title fault four times in seven, against one in
                // seven before; whether it or the "fast" build profile those
                // runs also used is to blame is not known.)
                static ON_GPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let hair_set_all = if hair_bit14 { 0x4000 } else { 0 };
                let hair_set = hair_set | hair_set_all;
                let edit = if mode == 2 {
                    [0x2004 | hair_clear, 0x40, 0x2000 | hair_clear, hair_set]
                } else {
                    [0x2004 | hair_clear, 0x40, 0x2004 | hair_clear, hair_set]
                };
                if *ON_GPU.get_or_init(|| {
                    std::env::var("XH_GPU_SHADOW_NO_RAYS_GPU").is_ok_and(|v| v == "1")
                }) && (hair_clear | hair_set) == 0
                    && !super::dump::active(self.frame)
                    && self.edit_words(words + first, count as usize, edit)
                {
                    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
                        tracing::info!(
                            tiles = count,
                            frame = self.frame,
                            "XH_GPU_SHADOW_NO_RAYS: the tiles' class words, the ray bits cleared by a pass on the GPU"
                        );
                    }
                    return;
                }
                self.flush();
                let mut classes = vec![0u8; bytes];
                if !crate::null::read_into((words + first) as *const u8, &mut classes) {
                    return;
                }
                // (In a dumped frame the words as the classifier left them go to
                // `classes-<frame>.bin` beside the screenshots: a word a tile,
                // rows of the tiles' count across.)
                if super::dump::active(self.frame)
                    && let Some(dir) = std::env::var_os("XH_GPU_SCREENSHOT")
                {
                    let _ = std::fs::write(
                        std::path::PathBuf::from(dir)
                            .join(format!("classes-{:06}.bin", self.frame)),
                        &classes,
                    );
                }
                let mut old_words = Some(
                    classes
                        .chunks_exact(4)
                        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                        .collect::<Vec<u32>>(),
                );
                if mode == 0 {
                    let words = old_words.take().unwrap_or_default();
                    let (ray, raster) = (
                        words.iter().filter(|w| *w & 0x2004 != 0).count(),
                        words.iter().filter(|w| *w & 1 != 0).count(),
                    );
                    let mut by_bit = [0u32; 16];
                    for w in &words {
                        for (bit, n) in by_bit.iter_mut().enumerate() {
                            *n += w >> bit & 1;
                        }
                    }
                    use super::hairshadow::{census, census_text};
                    tracing::warn!(frame = self.frame, tiles = count, ray_tiles = ray, raster_tiles = raster, flags = format_args!("{flags:#x}"), by_bit = ?by_bit, lists = %census_text(&census(&words, flags)), "XH_GPU_DUMP: the shadow tiles' classes as the title's classifier left them (bits 2 and 13: ray tiles)");
                    // (The words and the lists as a picture beside the screenshots:
                    // `tools/tile_overlay.py` lays them over the presented frame.)
                    if let Some(dir) = std::env::var_os("XH_GPU_SCREENSHOT") {
                        let dir = std::path::PathBuf::from(dir);
                        let _ = std::fs::write(
                            dir.join(format!("classes-{:06}.bin", self.frame)),
                            &classes,
                        );
                        let _ = std::fs::write(
                            dir.join(format!("classes-{:06}.flags", self.frame)),
                            flags.to_le_bytes(),
                        );
                        let across = if count == 3600 {
                            80
                        } else {
                            (count as f64 * 16.0 / 9.0).sqrt().round() as usize
                        };
                        let _ = super::hairshadow::picture(
                            &words,
                            across,
                            flags,
                            &dir.join(format!("lists-{:06}-title.bmp", self.frame)),
                        );
                    }
                    return;
                }
                let looks_like_classes = old_words
                    .as_ref()
                    .is_some_and(|w| w.iter().all(|w| w >> 16 == 0));
                if (hair_clear | hair_set) != 0
                    && !looks_like_classes
                    && SAID.load(std::sync::atomic::Ordering::Relaxed) < 64
                {
                    tracing::warn!(
                        tiles = count,
                        frame = self.frame,
                        "XH_GPU_SHADOW_HAIR: the words at the classifier's index are not class words (a word with bits above 15): left as they are"
                    );
                }
                let (mut ray, mut raster, mut changed) = (0u32, 0u32, false);
                // (How many words have each bit, as the classifier left them.)
                let mut by_bit = [0u32; 32];
                for word in classes.chunks_exact_mut(4) {
                    let class = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                    ray += u32::from(class & 0x2004 != 0);
                    raster += u32::from(class & 1 != 0);
                    for (bit, n) in by_bit.iter_mut().enumerate() {
                        *n += class >> bit & 1;
                    }
                    let far = class & 0x40 != 0;
                    let mut new = if mode == 2 && far {
                        class & !0x2000
                    } else {
                        class & !0x2004
                    };
                    if hair_bit14 {
                        new |= 0x4000;
                    }
                    // (Only on words that look like class words: a word with
                    // bits above 15 means the range is not the class words
                    // in this frame (td2, td3: pointers given bits 0 and 1
                    // faulted the title at world entry); see below.)
                    if looks_like_classes {
                        new = new & !hair_clear | hair_set;
                    }
                    changed |= new != class;
                    word.copy_from_slice(&new.to_le_bytes());
                }
                let written =
                    !changed || crate::null::write_from((words + first) as *mut u8, &classes);
                // (The tiles on each of the title's lists, before and after the
                // edit; in a dumped frame also the edited words and both as
                // pictures, `lists-<frame>-{title,edited}.bmp`: `hairshadow`.)
                let (before, after) = {
                    let unpack = |b: &[u8]| -> Vec<u32> {
                        b.chunks_exact(4)
                            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                            .collect()
                    };
                    (old_words.take().unwrap_or_default(), unpack(&classes))
                };
                let dumped = super::dump::active(self.frame);
                let n = SAID.load(std::sync::atomic::Ordering::Relaxed);
                if n < 6 || self.frame % 128 == 0 || dumped {
                    use super::hairshadow::{census, census_text};
                    tracing::info!(before = %census_text(&census(&before, flags)), after = %census_text(&census(&after, flags)), flags = format_args!("{flags:#x}"), frame = self.frame, "XH_GPU_SHADOW_HAIR: tiles on each raster list (0-17) and ray list (18-21), as the title classed them and as edited");
                }
                if dumped && let Some(dir) = std::env::var_os("XH_GPU_SCREENSHOT") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::write(
                        dir.join(format!("classes-{:06}-edited.bin", self.frame)),
                        &classes,
                    );
                    let across = if count == 3600 {
                        80
                    } else {
                        (count as f64 * 16.0 / 9.0).sqrt().round() as usize
                    };
                    let _ = super::hairshadow::picture(
                        &before,
                        across,
                        flags,
                        &dir.join(format!("lists-{:06}-title.bmp", self.frame)),
                    );
                    let _ = super::hairshadow::picture(
                        &after,
                        across,
                        flags,
                        &dir.join(format!("lists-{:06}-edited.bmp", self.frame)),
                    );
                }
                let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 6 || n % 512 == 0 || super::dump::active(self.frame) {
                    let by_bit: Vec<String> = by_bit
                        .iter()
                        .enumerate()
                        .filter(|(_, n)| **n != 0)
                        .map(|(bit, n)| format!("{bit}:{n}"))
                        .collect();
                    tracing::info!(tiles = count, to_the_rays = ray, with_the_raster_bit = raster, by_bit = %by_bit.join(" "), written, frame = self.frame, "XH_GPU_SHADOW_NO_RAYS: the tiles' class words, the ray bits cleared");
                }
            }
            hash => {
                // (Which list each raster shadow kernel takes, from b27 dword 0:
                // once a kernel for the first frames, and in a dumped frame.)
                let Some((_, name)) = super::hairshadow::RASTER_KERNELS
                    .iter()
                    .find(|(h, _)| *h == hash)
                else {
                    return;
                };
                static KERNELS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if KERNELS.load(std::sync::atomic::Ordering::Relaxed) >= 64
                    && self.frame % 128 != 0
                    && !super::dump::active(self.frame)
                {
                    return;
                }
                KERNELS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let root = record.root();
                let Some(u) = shader
                    .used
                    .iter()
                    .find(|u| u.kind == ResourceType::Cbv && u.lower_bound == 27)
                else {
                    return;
                };
                let at = match u.root {
                    RootType::Table => table(root, u.slot)
                        .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                        .and_then(heaps::buffer_at)
                        .map(|(a, _)| a),
                    _ => view(root, u.slot),
                };
                let mut word = [0u8; 4];
                if let Some(at) = at.filter(|a| *a != 0)
                    && crate::null::read_into(at as *const u8, &mut word)
                {
                    let word = u32::from_le_bytes(word);
                    tracing::info!(
                        hash,
                        kernel = name,
                        list = word & 31,
                        b27_dword0 = format_args!("{word:#x}"),
                        frame = self.frame,
                        "XH_GPU_SHADOW_HAIR: a raster shadow kernel and the list it takes"
                    );
                }
            }
        }
    }

    /// `XH_GPU_SHADOW_STALE=1`: the tiled lighting's sun shadow image (t71)
    /// and the tiles' class words are written only in frames in which the
    /// title runs its tiled sun shadow chain (`CS_ShadowUnifiedClearRaster`
    /// 0c028454, `CS_ShadowTileClassify` 9991e29f, `CS_ShadowRenderTiled*`).
    /// Run td1: after frame 2327 none of them runs (all four dumped frames,
    /// 150 to 270 s), yet `TL_PS_PBR_MATERIAL_HAIR` e5a6ec76 still reads
    /// t71 (dump 344-14 of frame 2414: a woman in the yard, the last scene
    /// the chain drew, under a street scene) and the stale class words'
    /// bit 14 (blur or centre texel, per 16-pixel tile). Its gate is b5
    /// dword 12 (byte 0x30, e5a6ec76 0xcd8-0xce8): 0 gives a shadow of 0 and
    /// reads neither. In a frame without the chain this word is set to 0
    /// before the draw (in the title's memory, as `XH_GPU_POKE` does).
    ///
    /// shortcut: no sun on hair in such frames, instead of a shadow of
    /// another scene; why the title does not run the chain there is open.
    fn shadow_stale(&mut self, record: &DrawCall<'_>, pipeline: &HostPipeline) {
        // (`XH_GPU_SHADOW_STALE=always`: in every frame: hair takes no direct
        // sun at all, for use with `XH_GPU_SHADOW_HAIR=raster`, where
        // hair in every tile would otherwise be lit by cascades that have no
        // head in them (run ti1). Gives up sunlit hair outdoors.)
        static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| match std::env::var("XH_GPU_SHADOW_STALE").as_deref() {
            Ok("1") => 1,
            Ok("always") => 2,
            _ => 0,
        });
        if on == 0 {
            return;
        }
        let Some(Ok(shader)) = pipeline.pixel.as_ref() else {
            return;
        };
        if !super::hairshadow::STALE_READERS.contains(&shader.hash.as_str())
            || (on == 1 && super::hairshadow::chain_ran_in(self.frame))
        {
            return;
        }
        let root = record.root();
        let Some(u) = shader
            .used
            .iter()
            .find(|u| u.kind == ResourceType::Cbv && u.lower_bound == 5)
        else {
            return;
        };
        let address = match u.root {
            RootType::Table => table(root, u.slot)
                .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                .and_then(heaps::buffer_at)
                .map(|(a, _)| a),
            _ => view(root, u.slot),
        };
        let Some(at) = address.filter(|a| *a != 0).map(|a| a + 0x30) else {
            return;
        };
        let mut was = [0u8; 4];
        if !crate::null::read_into(at as *const u8, &mut was) || was == [0; 4] {
            return;
        }
        let written = crate::null::write_from(at as *mut u8, &[0u8; 4]);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 6 || self.frame % 128 == 0 {
            tracing::info!(hash = %shader.hash, was = format_args!("{:#x}", u32::from_le_bytes(was)), written, frame = self.frame, "XH_GPU_SHADOW_STALE: no sun shadow chain this frame: the hair lighting's shadow gate set to 0");
        }
    }

    pub(super) fn dispatch(
        &mut self,
        record: &DrawCall<'_>,
        pipeline: &HostPipeline,
    ) -> Result<(), Skip> {
        if !self.wireframe
            && super::rt_accel::on()
            && let Some(ran) = super::rt_tracers::try_dispatch(self, record, pipeline)
        {
            return ran;
        }
        self.poke(record, pipeline);
        if !self.wireframe {
            self.shadow_no_rays(record, pipeline);
        }
        if super::dump::tally(self.frame)
            && pipeline.compute.as_ref().is_some_and(|(s, _)| {
                matches!(s.hash.as_str(), "3b471c122be79b3e" | "fc5e66f8f873d3bb")
            })
        {
            self.cull_inputs(record, pipeline);
        }
        // (`XH_GPU_WRITABLE_WATCH=1`: where `CS_BatchCullInitArgs` writes its
        // records, and what else of the title's memory shows the same
        // physical pages then.)
        if super::dump::watch_writable()
            && pipeline
                .compute
                .as_ref()
                .is_some_and(|(s, _)| s.hash == "9146291b38ea9ce1")
        {
            let root = record.root();
            let handle = pipeline
                .compute
                .as_ref()
                .and_then(|(s, _)| {
                    s.used
                        .iter()
                        .find(|u| u.root == RootType::Table && u.kind == ResourceType::Uav)
                })
                .and_then(|u| {
                    table(root, u.slot).map(|t| t + u64::from(u.table_offset_dwords) * 4)
                });
            if let Some(handle) = handle {
                let range = heaps::buffer_range(handle);
                let entry = heaps::of(self.host, record.state.heaps[0])
                    .and_then(|m| m.index(handle).map(|i| (i, m.entry_at(i))));
                super::dump::init_args(
                    self.frame,
                    handle,
                    range,
                    entry,
                    format!("{:?}", record.call),
                );
            }
        }
        // (`XH_GPU_DUMP`: in a dumped frame, the textures a dispatch writes
        // are copied out right after it.)
        let dumped = super::dump::active(self.frame);
        let lit = !self.wireframe
            && super::lit::enabled()
            && pipeline
                .compute
                .as_ref()
                .is_some_and(|(s, _)| super::lit::program(&s.hash));
        let shadow_fill = (!self.wireframe)
            .then(super::lit::shadow_fill)
            .flatten()
            .filter(|_| {
                pipeline
                    .compute
                    .as_ref()
                    .is_some_and(|(s, _)| super::lit::shadow_program(&s.hash))
            });
        let ambient_role = (!self.wireframe && super::ambient::on())
            .then(|| pipeline.compute.as_ref().and_then(|(s, _)| s.ambient))
            .flatten();
        // (`XH_GPU_ZERO_OUTPUTS=<hash>,...`: what these programs write is
        // cleared to zero right after they run, an experiment.)
        let zeroed = pipeline
            .compute
            .as_ref()
            .is_some_and(|(s, _)| super::standin::zeroed(&s.hash));
        // (`XH_GPU_FILL_AFTER`: a test, see `lit::fill_after`. Taken with
        // the zeroing's path: both need what the program wrote.)
        let fill_after = pipeline
            .compute
            .as_ref()
            .and_then(|(s, _)| super::lit::fill_after(&s.hash));
        let zeroed_or_filled = zeroed || fill_after.is_some();
        // (`XH_GPU_WATCH_WRITES`: once a second, what these programs write.)
        let watched = pipeline
            .compute
            .as_ref()
            .is_some_and(|(s, _)| super::dump::watch_due(&s.hash));
        // (`XH_GPU_WATCH_BUFFER`: once a second, the words of a buffer it reads.)
        if let Some((shader, _)) = pipeline.compute.as_ref() {
            let registers = super::dump::watch_buffer_registers(&shader.hash);
            if !registers.is_empty()
                && super::dump::once_a_second(&format!("{}:buffer", shader.hash))
            {
                let root = record.root();
                for u in shader
                    .used
                    .iter()
                    .filter(|u| u.kind == ResourceType::Srv && registers.contains(&u.lower_bound))
                {
                    let at = match u.root {
                        RootType::Table => table(root, u.slot)
                            .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                            .and_then(heaps::buffer_at),
                        _ => view(root, u.slot).map(|a| (a, 32)),
                    };
                    let Some((address, _)) = at.filter(|(a, _)| *a != 0) else {
                        continue;
                    };
                    let mut bytes = [0u8; 32];
                    if crate::null::read_into(address as *const u8, &mut bytes) {
                        let floats: Vec<f32> = bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        tracing::warn!(frame = self.frame, seconds = format_args!("{:.1}", super::dump::watch_seconds()), hash = %shader.hash, register = u.lower_bound, address = format_args!("{address:#x}"), ?floats, "XH_GPU_WATCH_BUFFER: a buffer a program reads, as the title's memory holds it at the dispatch");
                        super::dump::note_watched(&floats);
                    }
                }
            }
        }
        // (`XH_GPU_WATCH_VALUES=1`: the irradiance cache's per-probe values buffer, the one
        // `CS_Primary_EstimateProbeShadingChange` 76c35de1 reads at its table's byte 0x40, is
        // learnt from that program's dispatch; from then on every compute program that names
        // memory overlapping it, through a table, a root view or a pick from the heap, is
        // logged once per way it names it. A program with picks whose index only the GPU knows
        // is logged once too: it could reach the buffer unseen.)
        if super::dump::watch_values()
            && let Some((shader, _)) = pipeline.compute.as_ref()
        {
            let root = record.root();
            if shader.hash == "76c35de1c2444e67"
                && let Some(u) = shader.used.iter().find(|u| {
                    u.kind == ResourceType::Srv
                        && u.root == RootType::Table
                        && u.table_offset_dwords == 16
                })
                && let Some((at, len)) = table(root, u.slot)
                    .map(|t| t + 0x40)
                    .and_then(heaps::buffer_at)
                    .filter(|(a, _)| *a != 0)
            {
                super::dump::watch_values_range(at, len, self.frame);
            }
            if let Some((lo, hi)) = super::dump::watch_values_at() {
                let over = |at: u64, len: u64| at < hi && at + len > lo;
                for u in shader
                    .used
                    .iter()
                    .filter(|u| matches!(u.kind, ResourceType::Srv | ResourceType::Uav))
                {
                    let at = match u.root {
                        RootType::Table => table(root, u.slot)
                            .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                            .and_then(heaps::buffer_at),
                        _ => view(root, u.slot).map(|a| (a, 4)),
                    };
                    if let Some((at, len)) = at.filter(|&(a, l)| a != 0 && over(a, l)) {
                        super::dump::watch_values_named(
                            self.frame,
                            &shader.hash,
                            format!(
                                "{:?} register {} (table byte {:#x})",
                                u.kind,
                                u.lower_bound,
                                u.table_offset_dwords * 4
                            ),
                            at,
                            len,
                        );
                    }
                }
                if let Some(mirror) = heaps::of(self.host, record.state.heaps[0]) {
                    let (picks, exact) = match &shader.cpu_picks {
                        Some(p) => (p.as_slice(), true),
                        None => (shader.known_picks.as_slice(), false),
                    };
                    let mut range: PickRange = None;
                    for (k, pick) in picks.iter().enumerate() {
                        let Some(index) = pick_slot(pick, root, &mirror, &mut range) else {
                            continue;
                        };
                        if let Some((at, len)) = heaps::buffer_at(mirror.handle_of(index))
                            .filter(|&(a, l)| a != 0 && over(a, l))
                        {
                            super::dump::watch_values_named(
                                self.frame,
                                &shader.hash,
                                format!(
                                    "heap pick {k} of {} (slot {index}, heap byte {:#x})",
                                    picks.len(),
                                    pick.offset
                                ),
                                at,
                                len,
                            );
                        }
                    }
                    if !exact && shader.picks_from_heap {
                        super::dump::watch_values_named(
                            self.frame,
                            &shader.hash,
                            "HAS PICKS ONLY THE GPU KNOWS (could reach it unseen)".to_owned(),
                            0,
                            0,
                        );
                    }
                }
            }
        }
        // (`XH_GPU_WATCH_BUFFERS=<hash>,...`: once a second for each of these compute programs,
        // every buffer it names through its tables and root views as the title's memory holds
        // it at the dispatch: how long, how many of its words (to 64 KiB) are not zero, the
        // largest, and its first 24; and the dispatch's own counts, an indirect one's read from
        // its arguments. For following a chain of counters and requests from program to program.)
        if let Some((shader, _)) = pipeline.compute.as_ref()
            && super::dump::watch_buffers(&shader.hash)
            && super::dump::once_a_second(&format!("{}:buffers", shader.hash))
        {
            let root = record.root();
            let call = match record.call {
                Call::Indirect {
                    kind,
                    max,
                    arguments,
                    ..
                } => {
                    let mut bytes = [0u8; 12];
                    let read = crate::null::read_into(arguments as *const u8, &mut bytes);
                    let w: Vec<u32> = bytes
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    format!("indirect kind {kind} max {max} arguments {w:?} (read {read})")
                }
                other => format!("{other:?}").chars().take(120).collect(),
            };
            tracing::warn!(frame = self.frame, seconds = format_args!("{:.1}", super::dump::watch_seconds()), hash = %shader.hash, call = %call, "XH_GPU_WATCH_BUFFERS: a dispatch");
            for u in shader.used.iter().filter(|u| {
                matches!(
                    u.kind,
                    ResourceType::Srv | ResourceType::Uav | ResourceType::Cbv
                )
            }) {
                let at = match u.root {
                    RootType::Table => table(root, u.slot)
                        .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                        .and_then(|h| match crate::descriptor::view(h) {
                            Some(crate::descriptor::View::Constant(a, n)) => {
                                Some((a, u64::from(n)))
                            }
                            _ => heaps::buffer_at(h),
                        }),
                    _ => view(root, u.slot).map(|a| (a, 256)),
                };
                let Some((address, len)) = at.filter(|(a, _)| *a != 0) else {
                    continue;
                };
                let mut bytes = vec![0u8; (len as usize).min(64 << 10) & !3];
                if !crate::null::read_into(address as *const u8, &mut bytes) {
                    continue;
                }
                let words: Vec<u32> = bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let nonzero = words.iter().filter(|&&w| w != 0).count();
                let first_nonzero = words.iter().position(|&w| w != 0);
                tracing::warn!(
                    frame = self.frame,
                    hash = %shader.hash,
                    kind = ?u.kind,
                    register = u.lower_bound,
                    table_dwords = u.table_offset_dwords,
                    address = format_args!("{address:#x}"),
                    len,
                    words_read = words.len(),
                    nonzero,
                    first_nonzero = ?first_nonzero,
                    largest = format_args!("{:#x}", words.iter().copied().max().unwrap_or(0)),
                    first = format_args!("{:x?}", &words[..words.len().min(24)]),
                    "XH_GPU_WATCH_BUFFERS: a buffer the program names"
                );
            }
        }
        if !dumped
            && !lit
            && shadow_fill.is_none()
            && ambient_role.is_none()
            && !zeroed_or_filled
            && !watched
        {
            return self.dispatch_now(record, pipeline);
        }
        if !dumped && !lit && shadow_fill.is_none() && !zeroed_or_filled && !watched {
            let ran = self.dispatch_now(record, pipeline);
            if let Some(role) = ambient_role {
                if ran.is_ok() {
                    self.ambient_after(record, pipeline, role, false);
                } else if super::ambient::instead_of_skipped(
                    role,
                    pipeline
                        .compute
                        .as_ref()
                        .map_or("", |(s, _)| s.hash.as_str()),
                ) {
                    self.ambient_after(record, pipeline, role, true);
                }
            }
            return ran;
        }
        if dumped && let Some((shader, _)) = pipeline.compute.as_ref() {
            self.find_constants(record, &shader.used, &shader.hash);
            // (`CS_ShadowMaskPrunePrescalarizedLightMask`: the buffer at the head of its second
            // table, a pair of words for each shadow index: where that light's rectangle of the
            // shadow tile table begins, in pixels, as the tiled lighting adds it to a pixel's
            // position. Read from the title's memory: the GPU writes it, so this is the frame
            // before's when it is not yet written back.)
            if shader.hash == "307e048e4cdd99d4"
                && let Some(u) = shader.used.iter().find(|u| {
                    u.kind == ResourceType::Srv && u.root == RootType::Table && u.stride == 8
                })
                && let Some((at, len)) = table(record.root(), u.slot)
                    .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                    .and_then(heaps::buffer_at)
                    .filter(|(a, _)| *a != 0)
            {
                let mut bytes = vec![0u8; (len as usize).min(512) & !7];
                let read = crate::null::read_into(at as *const u8, &mut bytes);
                let pairs: Vec<(i32, i32)> = bytes
                    .chunks_exact(8)
                    .map(|c| {
                        (
                            i32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                            i32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        )
                    })
                    .collect();
                tracing::warn!(frame = self.frame, at = format_args!("{at:#x}"), len, read, pairs = ?pairs, "XH_GPU_DUMP: the shadow tile table's offsets by shadow index");
            }
        }
        super::dump::collect_uavs();
        let reads = dumped
            && pipeline
                .compute
                .as_ref()
                .is_some_and(|(s, _)| super::dump::reads_wanted(&s.hash));
        if reads {
            super::dump::collect_reads();
        }
        let ran = self.dispatch_now(record, pipeline);
        if dumped {
            // (In the frame's order with its draws.)
            let hash = pipeline
                .compute
                .as_ref()
                .map_or("?", |(s, _)| s.hash.as_str());
            // (`XH_GPU_DUMP_TABLES=<hash>[,...]`: with what its root names: the
            // constants, and the first words of each buffer its tables name,
            // as the title's heap holds them now.)
            static TABLES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
            let tables = TABLES.get_or_init(|| {
                std::env::var("XH_GPU_DUMP_TABLES")
                    .unwrap_or_default()
                    .split(',')
                    .map(|h| h.trim().to_owned())
                    .filter(|h| !h.is_empty())
                    .collect()
            });
            let mut root_text = String::new();
            // (`all`: every program of the dumped frame, to find who binds an address.)
            if tables.iter().any(|h| h == hash || h == "all") {
                let root = record.root();
                for (slot, argument) in root.0.iter().enumerate() {
                    if let RootArgument::Constants(words) = argument {
                        root_text +=
                            &format!(" | constants {slot}: {:x?}", &words[..words.len().min(8)]);
                    }
                }
                // (`XH_GPU_DUMP_TABLE_BYTES=1`: and the bytes of each view of placed
                // memory, once the dispatch has run, as `tables-<n>-<view>.bin`
                // beside the screenshots: what the program read and left.)
                static FILES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let files = std::env::var("XH_GPU_DUMP_TABLE_BYTES")
                    .is_ok_and(|v| v == "1")
                    .then(|| std::env::var_os("XH_GPU_SCREENSHOT"))
                    .flatten()
                    .map(std::path::PathBuf::from);
                let n = FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if files.is_some() {
                    self.flush();
                    root_text += &format!(" | files {n}");
                }
                for u in pipeline
                    .compute
                    .as_ref()
                    .map_or(&[][..], |(s, _)| &s.used[..])
                    .iter()
                    .filter(|u| u.root == RootType::Table)
                {
                    let Some(handle) =
                        table(root, u.slot).map(|t| t + u64::from(u.table_offset_dwords) * 4)
                    else {
                        continue;
                    };
                    use crate::descriptor::View;
                    let entry = heaps::of(self.host, record.state.heaps[0])
                        .and_then(|m| m.index(handle).map(|i| m.entry_at(i)));
                    // (The view as the title made it: a resource's memory and the
                    // description's first element, count and stride; and what the
                    // mirror's entry holds for it: the length a store is checked against.)
                    let view = match crate::descriptor::view(handle) {
                        Some(View::Unordered(r, _, desc)) | Some(View::Shader(r, desc)) => {
                            let (at, bytes) =
                                crate::resource::buffer_bytes(r as crate::object::This)
                                    .map_or((0, 0), |(p, n)| (p as usize, n));
                            // (Words 0 and 8 too: the format, and the raw flag.)
                            format!(
                                "resource {at:x}+{bytes:x} desc {:x?}",
                                desc.map(|d| [d[0], d[2], d[3], d[4], d[5], d[8]])
                            )
                        }
                        Some(View::Constant(at, bytes)) => format!("constants {at:x}+{bytes:x}"),
                        Some(View::Placed(_, _, d)) => {
                            let at = u64::from(d[10]) | u64::from(d[11]) << 32;
                            let len = entry.map_or(0, |e| (e[2] & 0xFFFF_FFFF) as usize);
                            if let Some(dir) = files.as_ref().filter(|_| len != 0 && len <= 4 << 20)
                            {
                                let mut bytes = vec![0u8; len];
                                if crate::null::read_into(at as *const u8, &mut bytes) {
                                    let _ = std::fs::write(
                                        dir.join(format!(
                                            "tables-{n}-{:?}{}.bin",
                                            u.kind, u.lower_bound
                                        )),
                                        &bytes,
                                    );
                                }
                            }
                            format!("placed {at:x} {:x?}", &d[..8])
                        }
                        other => format!("{other:?}"),
                    };
                    root_text +=
                        &format!(" | {:?}{} {view} entry {:x?}", u.kind, u.lower_bound, entry);
                }
            }
            super::dump::ordered(format!(
                "compute {hash} {:?} {} {}{root_text}",
                record.call,
                ran.err().unwrap_or("ran"),
                super::dump::take_records()
            ));
        }
        let read = super::dump::take_read();
        if reads && ran.is_ok() {
            let hash = pipeline
                .compute
                .as_ref()
                .map_or("?", |(s, _)| s.hash.as_str())
                .to_owned();
            self.end_pass();
            let host = self.host;
            let label = format!("frame {} reads of compute {hash}", self.frame);
            if let Some(commands) = self.commands_raw() {
                super::dump::after_pass(host, commands, label, super::dump::as_targets(read));
            }
        }
        let written = super::dump::take_written();
        if dumped
            && ran.is_ok()
            && pipeline
                .compute
                .as_ref()
                .is_some_and(|(s, _)| super::dump::writes_wanted(&s.hash))
        {
            let hash = pipeline
                .compute
                .as_ref()
                .map_or("?", |(s, _)| s.hash.as_str())
                .to_owned();
            self.end_pass();
            let host = self.host;
            let label = format!("frame {} writes of compute {hash}", self.frame);
            if let Some(commands) = self.commands_raw() {
                super::dump::after_pass(
                    host,
                    commands,
                    label,
                    super::dump::as_targets(written.clone()),
                );
            }
        }
        if watched && ran.is_ok() {
            let hash = pipeline
                .compute
                .as_ref()
                .map_or("?", |(s, _)| s.hash.as_str())
                .to_owned();
            self.end_pass();
            let host = self.host;
            let label = format!(
                "frame {} watch of compute {hash} at {:.1} s",
                self.frame,
                super::dump::watch_seconds()
            );
            if let Some(commands) = self.commands_raw() {
                super::dump::after_pass(
                    host,
                    commands,
                    label,
                    super::dump::as_targets(written.clone()),
                );
            }
        }
        if lit && ran.is_ok() {
            super::lit::note(&written);
        }
        if zeroed && ran.is_ok() {
            self.end_pass();
            let host = self.host;
            if let Some(commands) = self.commands_raw() {
                super::standin::zero(host, commands, &written);
            }
        }
        if let Some(value) = shadow_fill
            && ran.is_ok()
        {
            self.end_pass();
            if let Some(commands) = self.commands_raw() {
                super::lit::fill(commands, &written, value);
            }
        }
        if let Some(value) = fill_after
            && ran.is_ok()
        {
            self.end_pass();
            if let Some(commands) = self.commands_raw() {
                super::lit::fill_float(commands, &written, value);
            }
        }
        if let Some(role) = ambient_role {
            if ran.is_ok() {
                self.ambient_after(record, pipeline, role, false);
            } else if super::ambient::instead_of_skipped(
                role,
                pipeline
                    .compute
                    .as_ref()
                    .map_or("", |(s, _)| s.hash.as_str()),
            ) {
                self.ambient_after(record, pipeline, role, true);
            }
        }
        let uavs = if dumped && super::dump::writes_unlisted() {
            super::dump::as_targets(written)
        } else {
            Vec::new()
        };
        if ran.is_ok() && !uavs.is_empty() {
            let hash = pipeline
                .compute
                .as_ref()
                .map_or("?", |(s, _)| s.hash.as_str())
                .to_owned();
            self.end_pass();
            let host = self.host;
            let label = format!("frame {} compute {hash}", self.frame);
            if let Some(commands) = self.commands_raw() {
                super::dump::after_pass(host, commands, label, uavs);
            }
        }
        ran
    }

    /// A dispatch of a title compute program that has no host side but a
    /// stand-in of the backend's ([`super::standin`]): the textures its
    /// tables name are found as for a program that runs, and the stand-in
    /// is encoded in its place. False if it has none, or nothing was done.
    /// `XH_GPU_DUMP_FIND_CONSTANTS=1` (a dumped frame): every program's
    /// constant buffers (to 4 KiB) and the first 64 bytes of its buffer views
    /// are searched for the title's pre-exposure values: the pair the last
    /// `XH_GPU_WATCH_BUFFER` read saw (its first two floats), and the initial
    /// 16 / 0.0625; each place is logged with the program and register. Which
    /// lighting program receives the current factor, a stale one, or none.
    /// (`XH_GPU_DUMP`, a dumped frame) What `ps_light_proxy_conservative` 5ad3a82b1c3cc63a tests
    /// before it marks a tile for a light, read from the title's memory for each instance of one
    /// of its draws (listing: `analysis/decoded/light-proxy/`). The program marks nothing for an
    /// instance unless: the instance's word at byte 12 has its top bit set, or the light's entry
    /// in the colour table (register 55, by the low 9 bits of the light record's word at byte 16)
    /// has a luminance times its fourth value above 0.001; and the instance's nearest depth (byte
    /// 128) is below the tile's farthest, which is clamped between the view's value at byte 0x34
    /// and the half float in element 1024 of register 46.
    fn proxy_lights(
        &self,
        record: &DrawCall<'_>,
        used: &[victory_shader::native::UsedResource],
        instances: u32,
    ) {
        let root = record.root();
        let at = |slot: u8, bytes: u64| {
            table(root, slot)
                .map(|t| t + bytes)
                .and_then(heaps::buffer_at)
                .filter(|(a, _)| *a != 0)
        };
        let slot_of = |user: u8| {
            used.iter()
                .find(|u| u.root == RootType::Table && u.user_data == user)
                .map(|u| u.slot)
        };
        let (Some(t0), Some(t1)) = (slot_of(8), slot_of(9)) else {
            tracing::warn!(
                frame = self.frame,
                "XH_GPU_DUMP: light proxies: the tables are not both named"
            );
            return;
        };
        let read = |place: Option<(u64, u64)>, offset: u64, n: usize| -> Option<Vec<u32>> {
            let (a, len) = place?;
            if offset + n as u64 * 4 > len {
                return None;
            }
            let mut bytes = vec![0u8; n * 4];
            crate::null::read_into((a + offset) as *const u8, &mut bytes).then(|| {
                bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            })
        };
        let f = |w: u32| f32::from_bits(w);
        let (inst, view_, lights, colours, frame_, limits, flags) = (
            at(t1, 0),
            at(t1, 0x60),
            at(t0, 0xa0),
            at(t0, 0xc0),
            at(t0, 0x80),
            at(t0, 0x40),
            at(t0, 0),
        );
        let lens =
            [inst, view_, lights, colours, frame_, limits, flags].map(|p| p.map_or(0, |(_, l)| l));
        let view_words = read(view_, 0x10, 12).unwrap_or_default();
        let grid = read(frame_, 0x50c, 4).unwrap_or_default();
        // (A half float's value; the element is read both as a 4-byte and as a 2-byte one.)
        let half = |h: u32| {
            let (e, m) = ((h >> 10) & 31, (h & 1023) as f32);
            let v = if e == 0 {
                m * 2f32.powi(-24)
            } else if e == 31 {
                f32::INFINITY
            } else {
                (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15)
            };
            if h & 0x8000 != 0 { -v } else { v }
        };
        let limit = [read(limits, 1024 * 4, 1), read(limits, 1024 * 2, 1)]
            .map(|w| w.map(|w| (w[0], half(w[0] & 0xffff))));
        tracing::warn!(
            frame = self.frame,
            instances,
            lens = ?lens,
            view_0x10 = ?view_words.iter().map(|&w| f(w)).collect::<Vec<_>>(),
            grid = ?grid,
            far_limit = ?limit,
            "XH_GPU_DUMP: light proxies: a draw's buffers (instances, view, lights, colours, frame, limits, flags)"
        );
        for i in 0..instances.min(48) {
            let Some(w) = read(inst, u64::from(i) * 136, 34) else {
                tracing::warn!(
                    frame = self.frame,
                    i,
                    "XH_GPU_DUMP: light proxies: an instance not read"
                );
                continue;
            };
            let light = w[3] & 0x1ff;
            let record_ = read(lights, u64::from(light) * 512, 32);
            let colour_index = record_.as_ref().map(|r| r[4] & 0x1ff);
            let colour = colour_index
                .and_then(|c| read(colours, u64::from(c) * 16, 4))
                .map(|c| [f(c[0]), f(c[1]), f(c[2]), f(c[3])]);
            let lum = colour.map(|c| (c[1] * 0.7154 + c[0] * 0.2125 + c[2] * 0.0721) * c[3]);
            tracing::warn!(
                frame = self.frame,
                i,
                position = ?[f(w[0]), f(w[1]), f(w[2])],
                word12 = format_args!("{:#x}", w[3]),
                enabled = (w[3] as i32) < 0,
                word44 = format_args!("{:#x}", w[11]),
                radius = f(w[28]),
                near = f(w[32]),
                far = f(w[33]),
                light,
                light_first = ?record_.as_ref().map(|r| [f(r[0]), f(r[1]), f(r[2])]),
                light_word16 = ?record_.as_ref().map(|r| format!("{:#x}", r[4])),
                colour_index = ?colour_index,
                shadow_index = ?record_.as_ref().map(|r| r[21] & 0x1ff),
                shadow_strength = ?record_.as_ref().map(|r| r[24] >> 24),
                traces = ?record_.as_ref().map(|r| r[6] & 0x1000_0000 != 0),
                colour = ?colour,
                lum = ?lum,
                passes_colour = lum.is_some_and(|l| l > 0.001),
                "XH_GPU_DUMP: light proxies: an instance"
            );
            // (The light's two textures, which the tiled lighting's pixel programs pick from the
            // heap by the low 24 bits of the record's words at bytes 48 and 76 (0: none) and
            // multiply the light's colour by: what the host holds in those slots.)
            if let (Some(r), Some(mirror)) = (&record_, heaps::of(self.host, record.state.heaps[0]))
            {
                // (The light's record in register 22, 136 bytes, by bits 9 to 17 of the light's
                // word at byte 16 (0x1ff: none): `CS_GenerateShadowMasks_*` picks the light's
                // shadow map from the heap by that record's word at byte 4 and compares against
                // it. What the host holds in that slot.)
                let extra = (r[4] >> 9) & 0x1ff;
                if extra != 0x1ff
                    && let Some(e) = read(flags, u64::from(extra) * 136, 34)
                {
                    tracing::warn!(frame = self.frame, light, extra, words = format_args!("{:x?}", &e[..8]), slot = e[1], held = %mirror.describe(e[1]), "XH_GPU_DUMP: light proxies: a light's shadow map");
                }
                for (byte, word) in [(48, r[12]), (76, r[19])] {
                    let slot = word & 0x00ff_ffff;
                    if slot != 0 {
                        tracing::warn!(frame = self.frame, light, byte, word = format_args!("{word:#x}"), slot, held = %mirror.describe(slot), "XH_GPU_DUMP: light proxies: a light's texture");
                    }
                }
            }
        }
    }

    fn find_constants(
        &self,
        record: &DrawCall<'_>,
        used: &[victory_shader::native::UsedResource],
        hash: &str,
    ) {
        if !super::dump::find_constants_on() {
            return;
        }
        let targets = super::dump::constant_targets();
        let root = record.root();
        for u in used
            .iter()
            .filter(|u| matches!(u.kind, ResourceType::Cbv | ResourceType::Srv))
        {
            // (A table's constant buffer view is a `View::Constant`, which
            // `buffer_at` does not resolve: run xa12 found nothing for the
            // tiled lighting's table-rooted b11 so.)
            let at = match u.root {
                RootType::Table => table(root, u.slot)
                    .map(|t| t + u64::from(u.table_offset_dwords) * 4)
                    .and_then(|h| match crate::descriptor::view(h) {
                        Some(crate::descriptor::View::Constant(a, n)) => Some((a, u64::from(n))),
                        _ => heaps::buffer_at(h),
                    }),
                _ => view(root, u.slot).map(|a| (a, 4096)),
            };
            let Some((address, len)) = at.filter(|(a, _)| *a != 0) else {
                if u.kind == ResourceType::Cbv || u.lower_bound == 90 {
                    tracing::warn!(frame = self.frame, hash, kind = ?u.kind, register = u.lower_bound, "XH_GPU_DUMP_FIND_CONSTANTS: a buffer of the program not resolved");
                }
                continue;
            };
            let n = (len as usize).min(if u.kind == ResourceType::Cbv {
                4096
            } else {
                64
            }) & !3;
            let mut bytes = vec![0u8; n];
            if n == 0 || !crate::null::read_into(address as *const u8, &mut bytes) {
                continue;
            }
            // (The exposure buffer t90 itself, whatever it holds.)
            if u.kind == ResourceType::Srv && u.lower_bound == 90 {
                let floats: Vec<f32> = bytes
                    .chunks_exact(4)
                    .take(8)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                tracing::warn!(
                    frame = self.frame,
                    hash,
                    address = format_args!("{address:#x}"),
                    ?floats,
                    "XH_GPU_DUMP_FIND_CONSTANTS: the t90 a program reads"
                );
            }
            for (i, c) in bytes.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if let Some((name, want)) = targets
                    .iter()
                    .find(|(_, t)| *t != 0.0 && v.is_finite() && ((v - t) / t).abs() < 1e-4)
                {
                    tracing::warn!(frame = self.frame, hash, kind = ?u.kind, register = u.lower_bound, word = i, value = v, matches = %name, want, "XH_GPU_DUMP_FIND_CONSTANTS: a pre-exposure value a program receives");
                }
            }
        }
    }

    pub(super) fn stand_in(&mut self, record: &DrawCall<'_>) -> bool {
        use objc2_metal::MTLTexture as _;
        let Some((hash, container)) =
            crate::pipeline::stages(record.state.pipeline as crate::object::This)
                .find(|s| s.0 == "compute")
                .map(|s| (s.1.to_owned(), s.2.to_vec()))
        else {
            return false;
        };
        // `XH_GPU_FILL_SKIPPED`: an untranslated program's texture outputs
        // are cleared to a value in its place (what it would have written
        // for "nothing found": a shadow ray that hit nothing).
        if let Some(value) = super::lit::fill_skipped(&hash) {
            let Some(mirror) = heaps::of(self.host, record.state.heaps[0]) else {
                return false;
            };
            let root = record.root();
            let (host, epoch_frame) = (self.host, (self.epoch, self.frame));
            let mut written = Vec::new();
            for u in super::shader::used_resources(&container)
                .iter()
                .filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav)
            {
                let Some(handle) =
                    table(root, u.slot).map(|t| t + u64::from(u.table_offset_dwords) * 4)
                else {
                    continue;
                };
                let Some(index) = mirror.index(handle) else {
                    continue;
                };
                if let Some(Use::Texture(view, _)) =
                    mirror.sync(host, &mut self.views, epoch_frame, index, true)
                {
                    written.push(view);
                }
            }
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                let what: Vec<String> = written
                    .iter()
                    .map(|t| format!("{}x{} {:?}", t.0.width(), t.0.height(), t.0.pixelFormat()))
                    .collect();
                tracing::info!(hash, value, textures = ?what, frame = self.frame, "XH_GPU_FILL_SKIPPED: a skipped program's outputs cleared");
            }
            if written.is_empty() {
                return false;
            }
            self.end_pass();
            return match self.commands_raw() {
                Some(commands) => {
                    super::lit::fill_any(commands, &written, value);
                    true
                }
                None => false,
            };
        }
        if !super::standin::wanted(&container) {
            return false;
        }
        let Some(mirror) = heaps::of(self.host, record.state.heaps[0]) else {
            return false;
        };
        let root = record.root();
        let host = self.host;
        let epoch_frame = (self.epoch, self.frame);
        let colour = |t: &super::Texture| {
            matches!(
                t.0.pixelFormat(),
                MTLPixelFormat::RG11B10Float | MTLPixelFormat::RGBA16Float
            ) && t.0.textureType() == objc2_metal::MTLTextureType::Type2D
        };
        let (mut read, mut written, mut all) = (Vec::new(), Vec::new(), Vec::new());
        for u in super::shader::used_resources(&container)
            .iter()
            .filter(|u| {
                u.root == RootType::Table && matches!(u.kind, ResourceType::Srv | ResourceType::Uav)
            })
        {
            let Some(handle) =
                table(root, u.slot).map(|t| t + u64::from(u.table_offset_dwords) * 4)
            else {
                continue;
            };
            let Some(index) = mirror.index(handle) else {
                continue;
            };
            let Some(Use::Texture(view, _)) =
                mirror.sync(host, &mut self.views, epoch_frame, index, true)
            else {
                continue;
            };
            all.push(format!(
                "{:?} slot {} +{}: {}x{} {:?} levels {}",
                u.kind,
                u.slot,
                u.table_offset_dwords,
                view.0.width(),
                view.0.height(),
                view.0.pixelFormat(),
                view.0.mipmapLevelCount()
            ));
            if colour(&view) {
                if u.kind == ResourceType::Uav {
                    written.push(view)
                } else {
                    read.push(view)
                }
            }
        }
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
            tracing::info!(textures = ?all, call = ?record.call, frame = self.frame, "a stand-in for CS_AlphTransmissionPrefilterMip: what the program's tables name");
        }
        read.sort_by_key(|t| std::cmp::Reverse(t.0.width()));
        written.sort_by_key(|t| std::cmp::Reverse(t.0.width()));
        written.dedup_by(|a, b| Retained::as_ptr(&a.0) == Retained::as_ptr(&b.0));
        let Some(from) = read.first().cloned() else {
            return false;
        };
        written.retain(|t| Retained::as_ptr(&t.0) != Retained::as_ptr(&from.0));
        if written.is_empty() {
            return false;
        }
        self.end_pass();
        let host = self.host;
        match self.commands_raw() {
            Some(commands) => super::standin::downsample(host, commands, &from, &written),
            None => false,
        }
    }

    /// `instead`: the title's program was skipped (`XH_GPU_AMBIENT_SKIPPED`):
    /// the stand-in writes its image in its place, ignoring what it held.
    fn ambient_after(
        &mut self,
        record: &DrawCall<'_>,
        pipeline: &HostPipeline,
        role: super::ambient::Role,
        instead: bool,
    ) {
        use super::ambient::{AIR, DEPTH_CANDIDATES, LIGHT_CANDIDATES, RADIANCE, Role, Views};
        use objc2_metal::MTLTexture as _;
        let Some((shader, _)) = pipeline.compute.as_ref() else {
            return;
        };
        let Some(mirror) = heaps::of(self.host, record.state.heaps[0]) else {
            return;
        };
        let root = record.root();
        let host = self.host;
        let epoch_frame = (self.epoch, self.frame);
        let mut entry = |kind: ResourceType, (slot, offset): (u8, u32)| -> Option<super::Texture> {
            shader.used.iter().find(|u| {
                u.kind == kind
                    && u.root == RootType::Table
                    && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let handle = table(root, slot)? + u64::from(offset) * 4;
            let index = mirror.index(handle)?;
            match mirror.sync(host, &mut self.views, epoch_frame, index, true)? {
                Use::Texture(view, _) | Use::DepthTwinUav(_, view) => Some(view),
                _ => None,
            }
        };
        // (The title's exposure scalars, where the program has their buffer:
        // t90, sixteen bytes an element.)
        if role == Role::Radiance
            && let Some(u) = shader.used.iter().find(|u| {
                u.kind == ResourceType::Srv
                    && u.root == RootType::Table
                    && u.lower_bound == 90
                    && u.stride == 16
            })
            && let Some(handle) =
                table(root, u.slot).map(|t| t + u64::from(u.table_offset_dwords) * 4)
            && let Some((address, len)) = heaps::buffer_at(handle)
            && len >= 8
        {
            let mut words = [0u8; 8];
            if crate::null::read_into(address as *const u8, &mut words) {
                super::ambient::note_exposure(
                    f32::from_le_bytes([words[0], words[1], words[2], words[3]]),
                    f32::from_le_bytes([words[4], words[5], words[6], words[7]]),
                );
            }
        }
        let (at, image) = match role {
            Role::Resolve => {
                let mut found = None;
                for &cand in LIGHT_CANDIDATES {
                    if let Some(t) = entry(ResourceType::Uav, cand)
                        && t.0.pixelFormat() == MTLPixelFormat::R32Uint
                        && t.0.textureType() != objc2_metal::MTLTextureType::Type3D
                    {
                        found = Some((cand, t));
                        break;
                    }
                }
                let Some(pair) = found else {
                    super::ambient::note_mismatch(role, "other tables");
                    return;
                };
                pair
            }
            Role::Radiance => {
                let Some(t) = entry(ResourceType::Uav, RADIANCE) else {
                    super::ambient::note_mismatch(role, "other tables");
                    return;
                };
                (RADIANCE, t)
            }
            Role::Air => {
                let Some(t) = entry(ResourceType::Uav, AIR) else {
                    super::ambient::note_mismatch(role, "other tables");
                    return;
                };
                (AIR, t)
            }
        };
        // The program's other unordered textures of the image's format and
        // size: `XH_GPU_AMBIENT_ALSO=all` or `=<dword offset>,...` (a test:
        // which of the resolve's outputs the lighting takes for what) has
        // the stand-in's image copied into those too; a dumped frame lists
        // them all.
        let mut others: Vec<(u32, super::Texture)> = Vec::new();
        if role == Role::Resolve
            && (super::dump::active(epoch_frame.1) || !ambient_also().is_empty())
        {
            let offsets: Vec<(u8, u32)> = shader
                .used
                .iter()
                .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Table)
                .map(|u| (u.slot, u.table_offset_dwords))
                .collect();
            for (slot, offset) in offsets {
                if (slot, offset) != at
                    && let Some(t) = entry(ResourceType::Uav, (slot, offset))
                {
                    others.push((offset, t));
                }
            }
        }
        let depth = match role {
            Role::Resolve => {
                let mut best: Option<super::Texture> = None;
                let mut fallback: Option<super::Texture> = None;
                for &cand in DEPTH_CANDIDATES {
                    if let Some(d) = entry(ResourceType::Srv, cand)
                        && (d.0.width(), d.0.height()) == (image.0.width(), image.0.height())
                    {
                        if super::ambient::is_depth_or_r32f(d.0.pixelFormat()) {
                            best = Some(d);
                            break;
                        }
                        if fallback.is_none() {
                            fallback = Some(d);
                        }
                    }
                }
                match best.or(fallback) {
                    Some(d) => d,
                    None => {
                        super::ambient::note_mismatch(role, "other tables");
                        return;
                    }
                }
            }
            Role::Radiance | Role::Air => image.clone(),
        };
        let expected_format = if role == Role::Resolve {
            MTLPixelFormat::R32Uint
        } else {
            MTLPixelFormat::RG11B10Float
        };
        let is_3d = image.0.textureType() == objc2_metal::MTLTextureType::Type3D;
        if image.0.pixelFormat() != expected_format
            || (depth.0.width(), depth.0.height()) != (image.0.width(), image.0.height())
            || is_3d != (role == Role::Air)
        {
            super::ambient::note_mismatch(role, "another image");
            return;
        }
        self.end_pass();
        let host = self.host;
        let written = image.clone();
        let size_of_image = (image.0.width(), image.0.height(), image.0.pixelFormat());
        // (A dumped frame: the image as the stand-in leaves it.)
        let dumped = (super::dump::active(self.frame) && !is_3d).then(|| {
            let attached = super::dump::Attached {
                view: image.clone(),
                format: image.0.pixelFormat(),
                level: 0,
                slice: 0,
                width: image.0.width() as u32,
                height: image.0.height() as u32,
                index: 0,
                origin: None,
            };
            (
                format!(
                    "frame {} ambient stand-in {role:?} (instead of a skipped program: {instead})",
                    self.frame
                ),
                attached,
            )
        });
        if let Some(commands) = self.commands_raw() {
            let done = if instead {
                super::ambient::instead(host, commands, role, &Views { image, depth })
            } else {
                super::ambient::after(host, commands, role, &Views { image, depth })
            };
            // (The test: the image into the program's other outputs like it.)
            if done {
                let also = ambient_also();
                let like: Vec<&(u32, super::Texture)> = others
                    .iter()
                    .filter(|(offset, t)| {
                        (also.iter().any(|a| a == "all")
                            || also.iter().any(|a| a.parse() == Ok(*offset)))
                            && t.0.pixelFormat() == size_of_image.2
                            && (t.0.width(), t.0.height()) == (size_of_image.0, size_of_image.1)
                    })
                    .collect();
                if !like.is_empty()
                    && let Some(blit) = commands.blitCommandEncoder()
                {
                    use objc2_metal::{MTLBlitCommandEncoder as _, MTLCommandEncoder as _};
                    for (_, t) in like {
                        // SAFETY: level 0 of two textures of one size and format.
                        unsafe {
                            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                                &written.0,
                                0,
                                0,
                                objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
                                objc2_metal::MTLSize { width: size_of_image.0, height: size_of_image.1, depth: 1 },
                                &t.0,
                                0,
                                0,
                                objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
                            );
                        }
                    }
                    blit.endEncoding();
                }
            }
            if let Some((label, attached)) = dumped {
                let mut all = vec![attached];
                for (offset, t) in &others {
                    if t.0.textureType() == objc2_metal::MTLTextureType::Type2D {
                        all.push(super::dump::Attached {
                            view: t.clone(),
                            format: t.0.pixelFormat(),
                            level: 0,
                            slice: 0,
                            width: t.0.width() as u32,
                            height: t.0.height() as u32,
                            index: *offset as usize,
                            origin: None,
                        });
                    }
                }
                super::dump::after_pass(
                    host,
                    commands,
                    format!(
                        "{label} done {done} (targets after 0: the program's other outputs by table offset)"
                    ),
                    all,
                );
            }
        }
    }

    /// (`XH_GPU_CAPTURE_CS`: the dispatch bound as it is about to be, in a pass of its own, for
    /// `capture_cs.rs` to read what it can read.)
    fn capture_cs(&mut self, record: &DrawCall<'_>, shader: &MetalShader) {
        // (A dispatch with no work in it is passed over: a later one is captured.)
        if !super::capture_cs::has_work(self, record, &shader.hash) {
            return;
        }
        self.end_pass();
        let heaps = Heaps {
            views: heaps::of(self.host, record.state.heaps[0]),
            samplers: heaps::of(self.host, record.state.heaps[1]),
        };
        let Ok(encoder) = self.compute_encoder() else {
            return;
        };
        let threads_x = match record.call {
            Call::Dispatch { groups, flags } if flags & THREAD_DIMENSIONS != 0 => groups[0],
            _ => 0,
        };
        super::capture_cs::arm();
        let mut resident = std::mem::take(&mut self.compute_resident);
        let bound = self.bind(
            &Encoder::Compute(&encoder),
            Table::Compute,
            shader,
            record,
            &heaps,
            &mut resident,
            threads_x,
        );
        self.compute_resident = resident;
        super::capture_cs::take(
            self,
            record,
            shader,
            heaps.views.as_deref(),
            heaps.samplers.as_deref(),
            &encoder,
            bound,
        );
    }

    fn dispatch_now(&mut self, record: &DrawCall<'_>, pipeline: &HostPipeline) -> Result<(), Skip> {
        let ran = self.dispatch_inner(record, pipeline);
        // Immediately flush any R16_TYPELESS depth-array UAV twin written by this
        // dispatch (e.g. `CS_DepthCopy`) into its `Depth16Unorm` slices so subsequent
        // dynamic shadow draws and `image_sample_c_lz` readers see the live depths.
        if !self.dirty_depth_twins.is_empty() {
            self.end_pass();
        }
        ran
    }

    fn dispatch_inner(
        &mut self,
        record: &DrawCall<'_>,
        pipeline: &HostPipeline,
    ) -> Result<(), Skip> {
        let _g0 = super::g0::scope(super::g0::DISPATCH);
        let no_work = super::g0::no_work();
        let host = self.host;
        let Some((shader, metal)) = pipeline.compute.as_ref() else {
            return Err("a dispatch with a graphics pipeline");
        };
        if super::blame::skipped(&shader.hash) {
            return Err("a program whose command buffer the GPU did not finish (skipped since)");
        }
        if self.wireframe && (shader.upscaler || shader.wire_skip || shader.memory_by_address) {
            return Err("shading/lighting/RT compute skipped in wireframe mode");
        }
        if shader.upscaler && super::lit::skips_upscaler() {
            return Err("a pass of the title's upscaler, which the lit view does not show");
        }
        if !shader.atomic_sites.is_empty()
            && let Some(why) = atomic_misfit(record.root(), shader)
        {
            return Err(why);
        }
        // (A plain dispatch of a listed program goes into a concurrent pass,
        // anything else into a serial one: the pass changes between them.)
        let concurrent = (all_concurrent() || matches!(record.call, Call::Dispatch { .. }))
            && concurrent_program(&shader.hash);
        if self.compute.is_some() && self.compute_concurrent != concurrent {
            self.end_pass();
        }
        self.compute_concurrent = concurrent;
        // (`same`: another program than the pass's last dispatch waits for
        // what is before it; also wait when an internal helper like `clamp_encode`,
        // `edit_indirect`, or `native_pass_shared` ran and cleared `compute_set.pipeline == 0`.)
        if (concurrent || super::untracked_buffers())
            && self.compute_dirty_scope != 0
            && let Some(encoder) = &self.compute
            && (self.compute_set.pipeline == 0
                || (concurrent
                    && concurrent_mode() == Concurrency::Same
                    && self.encoded.last().is_some_and(|e| {
                        e.encoder == self.encoder_n
                            && e.shader.hash != shader.hash
                            && !(shader.concurrent_family != 0
                                && e.shader.concurrent_family == shader.concurrent_family)
                    })))
        {
            encoder.memoryBarrierWithScope(super::exec::barrier_scope(self.compute_dirty_scope));
            add(&C.concurrent_barriers, 1);
            self.compute_dirty_scope = 0;
        }
        if self.wireframe
            && let Some(lean) = super::flow::lean()
            && lean.program(&shader.hash)
        {
            return Err(
                "a program whose outputs feed only pixel shading (left out of the lean wireframe view)",
            );
        }
        if super::flow::on()
            && let Call::Indirect { arguments, .. } = record.call
        {
            super::flow::arguments(&format!("compute {}", shader.hash), arguments);
        }
        // A suspect (`blame`) runs in a command buffer of its own.
        if super::blame::alone(&shader.hash) && self.alone.is_none() {
            self.flush();
            self.alone = Some(shader.hash.clone());
            let ran = self.dispatch(record, pipeline);
            self.flush();
            return ran;
        }
        if super::capture_cs::on() && super::capture_cs::due(&shader.hash) {
            self.capture_cs(record, shader);
        }
        let size = shader
            .info
            .threads_per_group()
            .unwrap_or([1, 1, 1])
            .map(|n| n.max(1));
        let (groups, flags) = match record.call {
            Call::Dispatch { groups, flags } => (groups, flags),
            Call::Indirect {
                signature,
                stride,
                kind,
                max,
                arguments,
                count,
            } => {
                if !matches!(kind, INDIRECT_DISPATCH | INDIRECT_DISPATCH_SINGLE) {
                    return Err("an indirect execution of a kind its pipeline does not run");
                }
                let commands =
                    self.indirect_commands(signature, kind, stride, max, arguments, count)?;
                if commands == 0 {
                    return Ok(());
                }
                if super::gputime::split_programs(self.frame)
                    && self
                        .encoded
                        .last()
                        .is_some_and(|e| e.shader.hash != shader.hash)
                {
                    self.end_pass();
                }
                // Bounded on the GPU, in the pass the dispatch goes into,
                // where the GPU may have written the records since the
                // last wait.
                if indirect::mode() == Mode::Clamp
                    && self.gpu_writes_pending
                    && !super::dump::on_cpu(self.frame)
                {
                    let slots = self
                        .clamp_made_ahead(
                            kind,
                            stride as usize,
                            commands,
                            arguments,
                            0,
                            record.state.pipeline,
                        )
                        .or_else(|| {
                            let _ = self.compute_encoder().ok()?;
                            self.clamp_now(
                                kind,
                                stride as usize,
                                commands,
                                arguments,
                                record.state.pipeline,
                            )
                        });
                    if let Some(slots) = slots {
                        let encoder = self.compute_encoder()?;
                        let heaps = Heaps {
                            views: heaps::of(host, record.state.heaps[0]),
                            samplers: heaps::of(host, record.state.heaps[1]),
                        };
                        let mut resident = std::mem::take(&mut self.compute_resident);
                        let bound = self.bind(
                            &Encoder::Compute(&encoder),
                            Table::Compute,
                            shader,
                            record,
                            &heaps,
                            &mut resident,
                            0,
                        );
                        self.compute_resident = resident;
                        if bound.is_ok() {
                            let _g0 = super::g0::scope(super::g0::DISPATCH_CALL);
                            self.set_compute_pipeline(&encoder, metal);
                            for i in 0..if no_work { 0 } else { commands } {
                                // SAFETY: each bounded record (three group
                                // counts) lies in its slot of the buffer.
                                unsafe {
                                    encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                        &slots.buffer,
                                        slots.offset + i * indirect::SLOT,
                                        MTLSize { width: size[0] as usize, height: size[1] as usize, depth: size[2] as usize },
                                    );
                                }
                            }
                            add(&C.indirect_commands, commands as u64);
                            self.gpu_writes_pending = true;
                            self.compute_dirty_scope |=
                                shader.write_scope | self.compute_set.last_extra_scope;
                            self.encoded.push(super::exec::Encoded {
                                encoder: self.encoder_n,
                                shader: shader.clone(),
                                what: "indirect dispatch (bounded on the GPU)",
                                numbers: [0; 3],
                                arguments,
                                records: commands as u32,
                                pass: 0,
                                bound: Some((slots.buffer.0.clone(), slots.offset)),
                            });
                        }
                        return bound;
                    }
                }
                if indirect::mode() != Mode::Unbounded {
                    let records =
                        self.indirect_records(kind, stride, commands, arguments, record.state)?;
                    if records.is_empty() {
                        return Ok(());
                    }
                    let heaps = Heaps {
                        views: heaps::of(host, record.state.heaps[0]),
                        samplers: heaps::of(host, record.state.heaps[1]),
                    };
                    let encoder = self.compute_encoder()?;
                    let mut resident = std::mem::take(&mut self.compute_resident);
                    let bound = self.bind(
                        &Encoder::Compute(&encoder),
                        Table::Compute,
                        shader,
                        record,
                        &heaps,
                        &mut resident,
                        0,
                    );
                    self.compute_resident = resident;
                    if bound.is_ok() {
                        let _g0 = super::g0::scope(super::g0::DISPATCH_CALL);
                        self.set_compute_pipeline(&encoder, metal);
                        for r in records.iter().filter(|_| !no_work) {
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                MTLSize {
                                    width: r[0] as usize,
                                    height: r[1] as usize,
                                    depth: r[2] as usize,
                                },
                                MTLSize {
                                    width: size[0] as usize,
                                    height: size[1] as usize,
                                    depth: size[2] as usize,
                                },
                            );
                        }
                        add(&C.indirect_commands, records.len() as u64);
                        self.gpu_writes_pending = true;
                        self.compute_dirty_scope |=
                            shader.write_scope | self.compute_set.last_extra_scope;
                        self.encoded.push(super::exec::Encoded {
                            encoder: self.encoder_n,
                            shader: shader.clone(),
                            what: "indirect dispatch",
                            numbers: [records[0][0], records[0][1], records[0][2]],
                            arguments,
                            records: records.len() as u32,
                            pass: 0,
                            bound: None,
                        });
                    }
                    return bound;
                }
                let Some(records) =
                    self.views
                        .of(host, arguments as usize, stride as usize * commands, false)
                else {
                    return Err("indirect arguments in memory that is not there");
                };
                let heaps = Heaps {
                    views: heaps::of(host, record.state.heaps[0]),
                    samplers: heaps::of(host, record.state.heaps[1]),
                };
                let encoder = self.compute_encoder()?;
                let mut resident = std::mem::take(&mut self.compute_resident);
                let bound = self.bind(
                    &Encoder::Compute(&encoder),
                    Table::Compute,
                    shader,
                    record,
                    &heaps,
                    &mut resident,
                    0,
                );
                self.compute_resident = resident;
                if bound.is_ok() {
                    let _g0 = super::g0::scope(super::g0::DISPATCH_CALL);
                    self.set_compute_pipeline(&encoder, metal);
                    for i in 0..if no_work { 0 } else { commands } {
                        // SAFETY: each record (three group counts) lies
                        // inside the buffer over the arguments.
                        unsafe {
                            encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                &records.buffer,
                                records.offset + i * stride as usize,
                                MTLSize { width: size[0] as usize, height: size[1] as usize, depth: size[2] as usize },
                            );
                        }
                    }
                    add(&C.indirect_commands, commands as u64);
                    self.gpu_writes_pending = true;
                    self.compute_dirty_scope |=
                        shader.write_scope | self.compute_set.last_extra_scope;
                    self.encoded.push(super::exec::Encoded {
                        encoder: self.encoder_n,
                        shader: shader.clone(),
                        what: "indirect dispatch (GPU)",
                        numbers: [0; 3],
                        arguments,
                        records: commands as u32,
                        pass: 0,
                        bound: None,
                    });
                }
                return bound;
            }
            _ => return Err("a draw with a compute pipeline"),
        };
        // Counted in threads: whole groups of them, and the program is told
        // how many run along x, where it asks.
        let (groups, threads_x) = if flags & THREAD_DIMENSIONS != 0 {
            (
                std::array::from_fn(|i| groups[i].div_ceil(size[i])),
                groups[0],
            )
        } else {
            (groups, 0)
        };
        if groups.contains(&0) {
            return Ok(());
        }
        if super::gputime::split_programs(self.frame)
            && self
                .encoded
                .last()
                .is_some_and(|e| e.shader.hash != shader.hash)
        {
            self.end_pass();
        }
        let heaps = Heaps {
            views: heaps::of(host, record.state.heaps[0]),
            samplers: heaps::of(host, record.state.heaps[1]),
        };
        let encoder = self.compute_encoder()?;
        let mut resident = std::mem::take(&mut self.compute_resident);
        let bound = self.bind(
            &Encoder::Compute(&encoder),
            Table::Compute,
            shader,
            record,
            &heaps,
            &mut resident,
            threads_x,
        );
        self.compute_resident = resident;
        if bound.is_ok() {
            let _g0 = super::g0::scope(super::g0::DISPATCH_CALL);
            self.set_compute_pipeline(&encoder, metal);
            if no_work {
                super::g0::NO_WORK_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: groups[0] as usize,
                        height: groups[1] as usize,
                        depth: groups[2] as usize,
                    },
                    MTLSize {
                        width: size[0] as usize,
                        height: size[1] as usize,
                        depth: size[2] as usize,
                    },
                );
            }
            self.gpu_writes_pending = true;
            self.compute_dirty_scope |= shader.write_scope | self.compute_set.last_extra_scope;
            self.encoded.push(super::exec::Encoded {
                encoder: self.encoder_n,
                shader: shader.clone(),
                what: "dispatch",
                numbers: groups,
                arguments: 0,
                records: 0,
                pass: 0,
                bound: None,
            });
        }
        bound
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::pipeline::Kind;
    use crate::metal::record::{Op, Recording, Rect, VertexView, Viewport};
    use crate::metal::textures::{HostTexture, Target, read_texels};
    use crate::resource::ResourceDesc;
    use std::sync::Arc;
    use victory_shader::UsedResource;
    use victory_shader::emit::UserData;
    use xenora_shader_metal as xsm;

    #[test]
    fn root_arguments_are_read_by_kind() {
        let root = RootArguments(vec![
            RootArgument::Table(0x7000),
            RootArgument::View(0x9000),
            RootArgument::Constants(vec![1, 2]),
        ]);
        assert_eq!(
            (table(&root, 0), table(&root, 1), table(&root, 9)),
            (Some(0x7000), None, None)
        );
        assert_eq!((view(&root, 1), view(&root, 0)), (Some(0x9000), None));
        assert_eq!(stencil_operation(3), MTLStencilOperation::Replace);
        assert_eq!(stencil_operation(0), MTLStencilOperation::Keep);
    }

    /// An index the CPU works out at the call (`PickIndex::Computed`): root
    /// constants as bound, sums, shifts and masks; a buffer the call's
    /// tables do not name, or a root slot that holds no constants, is no
    /// index (the pick is left to the whole-heap pass).
    #[test]
    fn a_computed_pick_index_is_worked_out_from_the_root_arguments() {
        use victory_shader::resource::CpuDword as D;
        let b = |d: D| Box::new(d);
        let root = RootArguments(vec![
            RootArgument::Table(0),
            RootArgument::View(0x9000),
            RootArgument::Constants(vec![7, 0x2d57720]),
        ]);
        let mut range: PickRange = None;
        let row = D::Add(b(D::RootConstant { slot: 2, dword: 1 }), b(D::Const(28)));
        assert_eq!(cpu_dword(&row, &root, &mut range), Some(0x2d57720 + 28));
        let field = D::And(
            b(D::Shr(
                b(D::Mul(
                    b(D::RootConstant { slot: 2, dword: 0 }),
                    b(D::Const(12)),
                )),
                2,
            )),
            b(D::Or(b(D::Shl(b(D::Const(1)), 4)), b(D::Const(5)))),
        );
        assert_eq!(
            cpu_dword(&field, &root, &mut range),
            Some((7 * 12 >> 2) & (16 | 5))
        );
        assert_eq!(
            cpu_dword(&D::RootConstant { slot: 2, dword: 2 }, &root, &mut range),
            None
        );
        assert_eq!(
            cpu_dword(&D::RootConstant { slot: 1, dword: 0 }, &root, &mut range),
            None
        );
        // (Root slot 1 is no table: there is no buffer to read the index from.)
        assert_eq!(
            cpu_dword(
                &D::TableBuffer {
                    table: 1,
                    entry: 2752,
                    at: b(row)
                },
                &root,
                &mut range
            ),
            None
        );
        assert!(range.is_none());
    }

    /// A pipeline that neither tests depth nor has a depth attachment gets
    /// a state that passes everything; one state per distinct description.
    #[test]
    fn depth_states_follow_the_pipeline_and_the_pass() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let g = Graphics::default();
        let with = depth_state(host, &g, true, false).unwrap();
        let again = depth_state(host, &g, true, false).unwrap();
        let without = depth_state(host, &g, false, false).unwrap();
        assert!(std::ptr::eq(&*with, &*again));
        assert!(!std::ptr::eq(&*with, &*without));
    }

    /// What a translation says of a stage, for one written by hand: its
    /// user data in a top-level argument buffer of `dwords` dwords.
    fn info(
        stage: Stage,
        entry: &str,
        reflection: StageInfo,
        user_data: Vec<UserData>,
        dwords: u32,
    ) -> xsm::MetalShader {
        let entries = if dwords == 0 {
            Vec::new()
        } else {
            vec![xsm::ArgumentEntry {
                offset: 0,
                size: 4 * dwords,
                kind: ArgumentKind::UserData { dwords },
                parameter: Some(0),
            }]
        };
        xsm::MetalShader {
            stage,
            metallib: Vec::new(),
            entry_point: entry.to_owned(),
            reflection: xsm::Reflection {
                shader_type: String::new(),
                entry_point: entry.to_owned(),
                needs_function_constants: false,
                function_constants: Vec::new(),
                top_level: Vec::new(),
                stage: reflection,
            },
            reflection_json: String::new(),
            root_signature: xsm::HostRootSignature {
                params: Vec::new(),
                static_samplers: Vec::new(),
                flags: 0,
            },
            arguments: xsm::ArgumentLayout {
                entries,
                size: 4 * dwords,
            },
            resources: Vec::new(),
            host: xsm::HostBindings {
                user_data,
                ..Default::default()
            },
            dxil_len: 0,
            timing: xsm::Timing::default(),
        }
    }

    fn target(host: &Host, width: u64, height: u32) -> (Arc<HostTexture>, Target) {
        target_of(host, 28, width, height)
    }

    /// A render target of the DXGI `format`.
    fn target_of(host: &Host, format: u32, width: u64, height: u32) -> (Arc<HostTexture>, Target) {
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 1,
        };
        let texture = Arc::new(HostTexture::make(host, &desc, 0).unwrap());
        let target = Target {
            texture: texture.clone(),
            view: texture.texture().clone(),
            format: texture.format.metal,
            level: 0,
            slice: 0,
            plane: 0,
        };
        (texture, target)
    }

    /// A depth buffer (D32_FLOAT) nothing but a depth view was made of.
    fn depth_target(host: &Host, width: u64, height: u32) -> (Arc<HostTexture>, Target) {
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 40,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 2,
        };
        let texture = Arc::new(HostTexture::make(host, &desc, 0).unwrap());
        let target = Target {
            texture: texture.clone(),
            view: texture.texture().clone(),
            format: texture.format.metal,
            level: 0,
            slice: 0,
            plane: 0,
        };
        (texture, target)
    }

    /// A pass's key as `Run::pass` builds it: each colour view, then the depth view.
    fn pass_key(targets: &Targets) -> Vec<(usize, u32, u32, u32)> {
        let mut key: Vec<_> = targets
            .color
            .iter()
            .map(|t| {
                t.as_ref().map_or((0, 0, 0, 0), |t| {
                    (Arc::as_ptr(&t.texture) as usize, t.level, t.slice, t.plane)
                })
            })
            .collect();
        key.push(targets.depth.as_ref().map_or((0, 0, 0, 0), |t| {
            (Arc::as_ptr(&t.texture) as usize, t.level, t.slice, 0)
        }));
        key
    }

    /// `XH_GPU_DONT_CARE_STORE=1` (`Run::store_action_dont_care`): a pass's attachment is
    /// not stored only when the rest of the submission shows a clear of the whole view
    /// before anything that could read it.
    #[test]
    fn a_store_is_dropped_only_before_a_whole_clear_nothing_reads_first() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        TEST_DONT_CARE_STORE.with(|t| t.set(Some(true)));
        let (colour, colour_target) = target(host, 64, 32);
        let (_other, other_target) = target(host, 64, 32);
        let (_depth, depth) = depth_target(host, 64, 32);
        let targets = Targets {
            color: vec![Some(colour_target.clone())],
            depth: Some(depth.clone()),
            missing: 0,
        };
        let elsewhere = Targets {
            color: vec![Some(other_target.clone())],
            depth: None,
            missing: 0,
        };
        let key = pass_key(&targets);
        let draw = || {
            Op::Call(Call::Draw {
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            })
        };
        let dispatch = || {
            Op::Call(Call::Dispatch {
                groups: [1, 1, 1],
                flags: 0,
            })
        };
        let clear_colour = |t: &Target, rects| Op::ClearColor {
            target: Box::new(t.clone()),
            color: [0.0; 4],
            rects,
        };
        let clear_depth = |t: &Target, flags, rects| Op::ClearDepth {
            target: Box::new(t.clone()),
            flags,
            depth: 1.0,
            stencil: 0,
            rects,
        };
        // The recording begins with the pass's own targets and first draw (the op the
        // pass is opened at, `at_op` 1); `rest` is what the look ahead sees.
        let asks = |rest: Vec<Op>, tail: Vec<Vec<Op>>, target: &Target, aspect: StoreAspect| {
            let mut recording = Recording::default();
            recording.ops.push(Op::Targets(Box::new(targets.clone())));
            recording.ops.push(draw());
            recording.ops.extend(rest);
            let tail: Vec<Recording> = tail
                .into_iter()
                .map(|ops| Recording {
                    ops,
                    ..Recording::default()
                })
                .collect();
            let mut run = Run::new(host);
            run.at_op = 1;
            run.lookahead_recording = &recording;
            run.lookahead_tail = tail.iter().map(|r| (r as *const Recording, 0)).collect();
            let said = run.store_action_dont_care(&key, &targets, target, aspect);
            run.lookahead_recording = std::ptr::null();
            run.lookahead_tail.clear();
            said
        };
        use StoreAspect::{Color, Depth, Stencil};

        // More draws of the same pass, then whole clears: neither is stored.
        assert!(asks(
            vec![draw(), clear_colour(&colour_target, (0, 0))],
            vec![],
            &colour_target,
            Color
        ));
        assert!(asks(
            vec![
                draw(),
                clear_colour(&colour_target, (0, 0)),
                clear_depth(&depth, 1, (0, 0))
            ],
            vec![],
            &depth,
            Depth
        ));
        // The clear names what it clears: depth alone leaves the stencil stored, and the
        // other way round; a clear of another texture is no clear of this one.
        assert!(!asks(
            vec![clear_depth(&depth, 1, (0, 0))],
            vec![],
            &depth,
            Stencil
        ));
        assert!(asks(
            vec![clear_depth(&depth, 2, (0, 0))],
            vec![],
            &depth,
            Stencil
        ));
        assert!(!asks(
            vec![clear_depth(&depth, 2, (0, 0))],
            vec![],
            &depth,
            Depth
        ));
        assert!(!asks(
            vec![clear_colour(&other_target, (0, 0))],
            vec![],
            &colour_target,
            Color
        ));
        // A clear of rectangles keeps the rest of the view: stored.
        assert!(!asks(
            vec![clear_colour(&colour_target, (0, 1))],
            vec![],
            &colour_target,
            Color
        ));
        // The end of the submission with no clear (a presented picture): stored.
        assert!(!asks(vec![draw()], vec![], &colour_target, Color));
        assert!(!asks(vec![], vec![], &depth, Depth));
        // The clear in the submission's next list counts too.
        assert!(asks(
            vec![],
            vec![vec![clear_colour(&colour_target, (0, 0))]],
            &colour_target,
            Color
        ));
        // A copy from the target before its clear reads it: stored.
        let copy = Op::CopyTexture(Box::new(TextureCopy {
            dst: CopyEnd::Texture {
                texture: other_target.texture.clone(),
                subresource: 0,
            },
            at: [0; 3],
            src: CopyEnd::Texture {
                texture: colour.clone(),
                subresource: 0,
            },
            source_box: None,
        }));
        assert!(!asks(
            vec![copy, clear_colour(&colour_target, (0, 0))],
            vec![],
            &colour_target,
            Color
        ));
        // A draw into other targets, or a dispatch, between the pass and the clear: a
        // depth buffer no shader view was made of cannot be read by either...
        assert!(asks(
            vec![
                Op::Targets(Box::new(elsewhere.clone())),
                draw(),
                clear_depth(&depth, 1, (0, 0))
            ],
            vec![],
            &depth,
            Depth
        ));
        assert!(asks(
            vec![dispatch(), clear_depth(&depth, 1, (0, 0))],
            vec![],
            &depth,
            Depth
        ));
        // ...a later draw over the same depth buffer loads it: stored.
        assert!(!asks(
            vec![dispatch(), draw(), clear_depth(&depth, 1, (0, 0))],
            vec![],
            &depth,
            Depth
        ));
        // ...and a texture the title made a shader view of may be read by any call
        // through the heaps: stored.
        colour.mark_shader_viewed();
        assert!(!asks(
            vec![dispatch(), clear_colour(&colour_target, (0, 0))],
            vec![],
            &colour_target,
            Color
        ));
        assert!(!asks(
            vec![
                Op::Targets(Box::new(elsewhere.clone())),
                draw(),
                clear_colour(&colour_target, (0, 0))
            ],
            vec![],
            &colour_target,
            Color
        ));
        // (With nothing between the pass and the clear the view does not matter.)
        assert!(asks(
            vec![clear_colour(&colour_target, (0, 0))],
            vec![],
            &colour_target,
            Color
        ));
        // Off: always stored.
        TEST_DONT_CARE_STORE.with(|t| t.set(Some(false)));
        assert!(!asks(
            vec![clear_colour(&colour_target, (0, 0))],
            vec![],
            &colour_target,
            Color
        ));
        TEST_DONT_CARE_STORE.with(|t| t.set(None));
    }

    /// Stages written by hand to the converter's binding model: the heaps
    /// at buffers 0 and 1 (entries of three words, the first a GPU
    /// address), the stage's argument buffer at 2 (its user-data dwords),
    /// vertex inputs from attribute 11 on, read from buffer 6.
    const STAGES: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Entry { const device float4 *colours; ulong id; ulong metadata; };
struct Words { device uint *words; ulong id; ulong metadata; };
struct Arguments { uint user[4]; };
struct In { float2 position [[attribute(11)]]; };
struct Out { float4 position [[position]]; };
vertex Out test_vertex(In in [[stage_in]]) {
    Out out;
    out.position = float4(in.position, 0.5, 1.0);
    return out;
}
// The colour is in the constant buffer the table at user-data dword 1
// names: the dword is the table's byte offset in the heap.
fragment float4 test_fragment(const device Entry *heap [[buffer(0)]], constant Arguments &arguments [[buffer(2)]]) {
    return heap[arguments.user[1] / 32].colours[0];
}
// Writes through the unordered buffer view the table at dword 0 names;
// dword 2 is a root constant.
// A mesh stage: each threadgroup makes one triangle over a half of the
// view, the left one for group 0, the right one for group 1.
struct MeshVertex { float4 position [[position]]; };
using TestMesh = metal::mesh<MeshVertex, void, 3, 1, metal::topology::triangle>;
[[mesh]] void test_mesh(TestMesh output, uint3 group [[threadgroup_position_in_grid]]) {
    float left = float(group.x) - 1.0;
    output.set_primitive_count(1);
    MeshVertex v;
    v.position = float4(left, 3.0, 0.5, 1.0);
    output.set_vertex(0, v);
    v.position = float4(left, -1.0, 0.5, 1.0);
    output.set_vertex(1, v);
    v.position = float4(left + 1.0, -1.0, 0.5, 1.0);
    output.set_vertex(2, v);
    output.set_index(0, 0);
    output.set_index(1, 1);
    output.set_index(2, 2);
}
kernel void test_compute(const device Words *heap [[buffer(0)]], constant Arguments &arguments [[buffer(2)]], uint3 id [[thread_position_in_grid]]) {
    heap[arguments.user[0] / 32].words[id.x] = id.x * 3 + arguments.user[2];
}
"#;

    /// A draw runs end to end as a translated one would: a vertex stage fed
    /// by the input layout from a vertex buffer in "title" memory, a pixel
    /// stage that finds its constants through the mirror of the title's
    /// descriptor heap at the offset its user data holds for the table; a
    /// rectangle list is completed to its fourth corner; and a dispatch
    /// writes "title" memory in place through an unordered buffer view.
    #[test]
    fn draws_and_dispatches_run_through_the_converters_binding_model() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let null = std::ptr::null();
        // The title's heap: a constant buffer view at slot 3, an unordered
        // view of a buffer placed in memory at slot 5.
        let heap = crate::descriptor::test_heap(16, false);
        let start = crate::descriptor::heap(heap).start;
        let colour: Vec<f32> = vec![0.0, 1.0, 0.5, 1.0];
        let constants = colour.as_ptr() as u64;
        crate::descriptor::create_cbv(
            null,
            &[constants as u32, (constants >> 32) as u32, 16, 0],
            start + 3 * 32,
        );
        let mut written = vec![0u32; 64];
        let memory = written.as_mut_ptr() as u64;
        let mut placed = [0u32; 16];
        (placed[0], placed[1], placed[4]) = (42, 1, 64);
        (placed[10], placed[11]) = (memory as u32, (memory >> 32) as u32);
        let mut buffer = [0u32; 14];
        (buffer[0], buffer[4]) = (1, 256);
        crate::descriptor::create_placed_uav(null, &buffer, &placed, start + 5 * 32);

        let vertex = MetalShader::for_test(
            host,
            STAGES,
            info(
                Stage::Vertex,
                "test_vertex",
                StageInfo::Vertex(xsm::reflection::VertexInfo {
                    vertex_id_index: -1,
                    instance_id_index: -1,
                    needs_draw_params: false,
                    output_size_in_bytes: 16,
                    inputs: vec![xsm::reflection::Attribute {
                        name: "position0".into(),
                        index: 0,
                        element_type: "Float".into(),
                        columns: 2,
                    }],
                    outputs: Vec::new(),
                }),
                Vec::new(),
                0,
            ),
            Vec::new(),
        );
        let table = |kind: ResourceType| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        };
        let pixel = MetalShader::for_test(
            host,
            STAGES,
            info(
                Stage::Pixel,
                "test_fragment",
                StageInfo::Fragment(xsm::reflection::FragmentInfo {
                    num_render_targets: 1,
                    rt_index_int: 0,
                    discards: false,
                }),
                vec![UserData {
                    index: 1,
                    slot: 0,
                    root: RootType::Table,
                    dword: 0,
                }],
                4,
            ),
            vec![table(ResourceType::Cbv)],
        );
        let graphics = Graphics {
            cull: 1,
            depth_enable: false,
            topology: 3,
            target_count: 1,
            inputs: vec![xsm::metal::InputElement {
                semantic: "POSITION".into(),
                index: 0,
                format: 16,
                slot: 0,
                offset: 0,
                per_instance: false,
                step_rate: 0,
            }],
            ..Graphics::default()
        };
        let description = Description {
            kind: Kind::Vertex,
            stages: vec!["vertex", "pixel"],
            root: None,
            graphics: Some(graphics),
        };
        let pipeline = HostPipeline::for_test(host, Some(vertex), Some(pixel), None);

        // A triangle over the left half, then a rectangle (three corners:
        // top left, bottom left, bottom right of the right half's lower
        // part) whose fourth corner the backend makes.
        let vertices: Vec<[f32; 2]> = vec![
            [-1.0, 3.0],
            [-1.0, -1.0],
            [0.0, -1.0],
            [0.0, 0.0],
            [0.0, -1.0],
            [1.0, -1.0],
        ];
        let (texture, colour_target) = target(host, 64, 32);
        let mut state = DrawState::new(0);
        state.heaps = [heap as usize, 0];
        state.graphics = RootArguments(vec![RootArgument::Table(start + 3 * 32)]);
        state.topology = 4;
        state.vertex = vec![Some(VertexView {
            address: vertices.as_ptr() as u64,
            bytes: 48,
            stride: 8,
        })];
        state.viewports = vec![Viewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 32.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        state.scissors = vec![Rect {
            left: 0,
            top: 0,
            right: 64,
            bottom: 32,
        }];
        state.targets = Targets {
            color: vec![Some(colour_target)],
            depth: None,
            missing: 0,
        };
        let mut run = Run::new(host);
        let draw = |first_vertex| Call::Draw {
            vertices: 3,
            instances: 1,
            first_vertex,
            first_instance: 0,
        };
        assert_eq!(
            run.draw(
                &DrawCall {
                    call: draw(0),
                    state: &state
                },
                &description,
                &pipeline
            ),
            Ok(())
        );
        state.topology = RECTANGLES;
        assert_eq!(
            run.draw(
                &DrawCall {
                    call: draw(3),
                    state: &state
                },
                &description,
                &pipeline
            ),
            Ok(())
        );
        // What the backend does not draw says so.
        state.topology = 6;
        assert!(
            run.draw(
                &DrawCall {
                    call: draw(0),
                    state: &state
                },
                &description,
                &pipeline
            )
            .is_err()
        );
        assert!(
            run.dispatch(
                &DrawCall {
                    call: Call::Dispatch {
                        groups: [1, 1, 1],
                        flags: 0
                    },
                    state: &state
                },
                &pipeline
            )
            .is_err()
        );

        // The dispatch: 4 groups of 16 threads write 64 dwords.
        let compute = MetalShader::for_test(
            host,
            STAGES,
            info(
                Stage::Compute,
                "test_compute",
                StageInfo::Compute {
                    threads: [16, 1, 1],
                },
                vec![
                    UserData {
                        index: 0,
                        slot: 0,
                        root: RootType::Table,
                        dword: 0,
                    },
                    UserData {
                        index: 2,
                        slot: 1,
                        root: RootType::Constants,
                        dword: 1,
                    },
                ],
                4,
            ),
            vec![table(ResourceType::Uav)],
        );
        let computes = HostPipeline::for_test(host, None, None, Some(compute));
        state.compute = RootArguments(vec![
            RootArgument::Table(start + 5 * 32),
            RootArgument::Constants(vec![0, 1000]),
        ]);
        assert_eq!(
            run.dispatch(
                &DrawCall {
                    call: Call::Dispatch {
                        groups: [4, 1, 1],
                        flags: 0
                    },
                    state: &state
                },
                &computes
            ),
            Ok(())
        );
        // Counted in threads (the console's `DispatchX`): 20 threads are 2 groups.
        assert_eq!(
            run.dispatch(
                &DrawCall {
                    call: Call::Dispatch {
                        groups: [20, 1, 1],
                        flags: THREAD_DIMENSIONS
                    },
                    state: &state
                },
                &computes
            ),
            Ok(())
        );
        run.flush();

        let read = |x, y| read_texels(host, &texture.texture(), 0, 0, (x, y), (1, 1), 4).unwrap();
        let drawn = vec![0, 255, 128, 255];
        // The triangle covers the left half (its right edge is at x = 32).
        assert_eq!(
            (read(2, 2), read(30, 30), read(40, 2)),
            (drawn.clone(), drawn.clone(), vec![0; 4])
        );
        // The rectangle: the right half's lower half, both of its triangles.
        assert_eq!(
            (read(34, 30), read(62, 18), read(62, 30), read(62, 14)),
            (drawn.clone(), drawn.clone(), drawn, vec![0; 4])
        );
        // The dispatch wrote the "title's" memory itself.
        let expected: Vec<u32> = (0..64).map(|i| i * 3 + 1000).collect();
        assert_eq!(written, expected);
        crate::metal::heaps::released(heap as usize);
    }

    /// A pass of a float target and an integer one (the title's lit colour
    /// beside a `uint` material id, RGBA16_FLOAT + R32_UINT): a pixel stage
    /// whose output for the integer target is integer, as translations of
    /// the title's are (the converter's `rt_index_int`), draws into both,
    /// and the integer target holds the output's bits, not a converted
    /// value. One whose output there is float is refused.
    #[test]
    fn integer_targets_take_integer_outputs_bit_for_bit() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct In { float2 position [[attribute(11)]]; };
struct Out { float4 position [[position]]; };
vertex Out test_vertex(In in [[stage_in]]) {
    Out out;
    out.position = float4(in.position, 0.5, 1.0);
    return out;
}
struct Targets { float4 colour [[color(0)]]; uint id [[color(1)]]; };
fragment Targets test_ids(Out in [[stage_in]]) {
    Targets t;
    t.colour = float4(0.25, 0.5, 0.75, 1.0);
    // The bits of -2.5, and bits no float conversion keeps.
    t.id = in.position.x < 32.0 ? as_type<uint>(-2.5f) : 0xDEADBEEFu;
    return t;
}
"#;
        let vertex = || {
            MetalShader::for_test(
                host,
                SOURCE,
                info(
                    Stage::Vertex,
                    "test_vertex",
                    StageInfo::Vertex(xsm::reflection::VertexInfo {
                        vertex_id_index: -1,
                        instance_id_index: -1,
                        needs_draw_params: false,
                        output_size_in_bytes: 16,
                        inputs: vec![xsm::reflection::Attribute {
                            name: "position0".into(),
                            index: 0,
                            element_type: "Float".into(),
                            columns: 2,
                        }],
                        outputs: Vec::new(),
                    }),
                    Vec::new(),
                    0,
                ),
                Vec::new(),
            )
        };
        let pixel = |rt_index_int| {
            MetalShader::for_test(
                host,
                SOURCE,
                info(
                    Stage::Pixel,
                    "test_ids",
                    StageInfo::Fragment(xsm::reflection::FragmentInfo {
                        num_render_targets: 2,
                        rt_index_int,
                        discards: false,
                    }),
                    Vec::new(),
                    0,
                ),
                Vec::new(),
            )
        };
        let graphics = Graphics {
            cull: 1,
            depth_enable: false,
            topology: 3,
            target_count: 2,
            inputs: vec![xsm::metal::InputElement {
                semantic: "POSITION".into(),
                index: 0,
                format: 16,
                slot: 0,
                offset: 0,
                per_instance: false,
                step_rate: 0,
            }],
            ..Graphics::default()
        };
        let description = Description {
            kind: Kind::Vertex,
            stages: vec!["vertex", "pixel"],
            root: None,
            graphics: Some(graphics),
        };
        let pipeline = HostPipeline::for_test(host, Some(vertex()), Some(pixel(0b10)), None);
        let float_output = HostPipeline::for_test(host, Some(vertex()), Some(pixel(0)), None);

        // One triangle over the whole view.
        let vertices: Vec<[f32; 2]> = vec![[-1.0, 3.0], [-1.0, -1.0], [3.0, -1.0]];
        let (colour, colour_target) = target_of(host, 10, 64, 32);
        let (ids, id_target) = target_of(host, 42, 64, 32);
        let mut state = DrawState::new(0);
        state.topology = 4;
        state.vertex = vec![Some(VertexView {
            address: vertices.as_ptr() as u64,
            bytes: 24,
            stride: 8,
        })];
        state.viewports = vec![Viewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 32.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        state.scissors = vec![Rect {
            left: 0,
            top: 0,
            right: 64,
            bottom: 32,
        }];
        state.targets = Targets {
            color: vec![Some(colour_target), Some(id_target)],
            depth: None,
            missing: 0,
        };
        let mut run = Run::new(host);
        let draw = DrawCall {
            call: Call::Draw {
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            state: &state,
        };
        assert!(run.draw(&draw, &description, &float_output).is_err());
        assert_eq!(run.draw(&draw, &description, &pipeline), Ok(()));
        run.flush();

        let id = |x| {
            u32::from_le_bytes(
                read_texels(host, &ids.texture(), 0, 0, (x, 4), (1, 1), 4)
                    .unwrap()
                    .try_into()
                    .unwrap(),
            )
        };
        assert_eq!((id(2), id(60)), ((-2.5f32).to_bits(), 0xDEAD_BEEF));
        // RGBA16_FLOAT 0.25, 0.5, 0.75, 1.0.
        let half: Vec<u8> = [0x3400u16, 0x3800, 0x3a00, 0x3c00]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        assert_eq!(
            read_texels(host, &colour.texture(), 0, 0, (2, 4), (1, 1), 8).unwrap(),
            half
        );
    }

    /// Mesh pipelines and indirect executions: a mesh dispatch draws one
    /// threadgroup's triangle per group; an indirect one takes its group
    /// count from "title" memory; indirect draws run a record each, as many
    /// as the count the title keeps in memory says.
    #[test]
    fn mesh_dispatches_and_indirect_executions_run() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let mesh = MetalShader::for_test(
            host,
            STAGES,
            info(
                Stage::Mesh,
                "test_mesh",
                StageInfo::Mesh(xsm::reflection::MeshInfo {
                    max_vertex_output_count: 3,
                    max_primitive_output_count: 1,
                    primitive_topology: "Triangle".into(),
                    max_payload_size_in_bytes: 0,
                    num_threads: [1, 1, 1],
                }),
                Vec::new(),
                0,
            ),
            Vec::new(),
        );
        // Its pixel stage reads the colour as the first test's does.
        let heap = crate::descriptor::test_heap(8, false);
        let start = crate::descriptor::heap(heap).start;
        let colour: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
        let constants = colour.as_ptr() as u64;
        crate::descriptor::create_cbv(
            std::ptr::null(),
            &[constants as u32, (constants >> 32) as u32, 16, 0],
            start + 32,
        );
        let pixel = || {
            MetalShader::for_test(
                host,
                STAGES,
                info(
                    Stage::Pixel,
                    "test_fragment",
                    StageInfo::Fragment(xsm::reflection::FragmentInfo {
                        num_render_targets: 1,
                        rt_index_int: 0,
                        discards: false,
                    }),
                    vec![UserData {
                        index: 1,
                        slot: 0,
                        root: RootType::Table,
                        dword: 0,
                    }],
                    4,
                ),
                vec![UsedResource {
                    kind: ResourceType::Cbv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                }],
            )
        };
        let graphics = Graphics {
            cull: 1,
            depth_enable: false,
            topology: 3,
            target_count: 1,
            ..Graphics::default()
        };
        let description = Description {
            kind: Kind::Mesh,
            stages: vec!["mesh", "pixel"],
            root: None,
            graphics: Some(graphics.clone()),
        };
        let meshes = HostPipeline::for_test(host, Some(mesh), Some(pixel()), None);
        let (direct, direct_target) = target(host, 64, 32);
        let (indirect, indirect_target) = target(host, 64, 32);
        let mut state = DrawState::new(0);
        state.heaps = [heap as usize, 0];
        state.graphics = RootArguments(vec![RootArgument::Table(start + 32)]);
        state.topology = 4;
        state.targets = Targets {
            color: vec![Some(direct_target)],
            depth: None,
            missing: 0,
        };
        let mut run = Run::new(host);
        // One group: the left half only.
        assert_eq!(
            run.draw(
                &DrawCall {
                    call: Call::Mesh { groups: [1, 1, 1] },
                    state: &state
                },
                &description,
                &meshes
            ),
            Ok(())
        );
        // Indirectly, two groups: both halves.
        let groups = [2u32, 1, 1];
        let signature = crate::signature::test_signature(12, INDIRECT_MESH) as usize;
        state.targets = Targets {
            color: vec![Some(indirect_target)],
            depth: None,
            missing: 0,
        };
        let call = Call::Indirect {
            signature,
            stride: 12,
            kind: INDIRECT_MESH,
            max: 1,
            arguments: groups.as_ptr() as u64,
            count: 0,
        };
        assert_eq!(
            run.draw(
                &DrawCall {
                    call,
                    state: &state
                },
                &description,
                &meshes
            ),
            Ok(())
        );
        // A vertex draw with a mesh pipeline is not one.
        assert!(
            run.draw(
                &DrawCall {
                    call: Call::Draw {
                        vertices: 3,
                        instances: 1,
                        first_vertex: 0,
                        first_instance: 0
                    },
                    state: &state
                },
                &description,
                &meshes
            )
            .is_err()
        );

        // Indirect draws of a vertex pipeline: three records in memory, of
        // which the count in memory says two run (the third would cover
        // the right half).
        let vertex = MetalShader::for_test(
            host,
            STAGES,
            info(
                Stage::Vertex,
                "test_vertex",
                StageInfo::Vertex(xsm::reflection::VertexInfo {
                    vertex_id_index: -1,
                    instance_id_index: -1,
                    needs_draw_params: false,
                    output_size_in_bytes: 16,
                    inputs: vec![xsm::reflection::Attribute {
                        name: "position0".into(),
                        index: 0,
                        element_type: "Float".into(),
                        columns: 2,
                    }],
                    outputs: Vec::new(),
                }),
                Vec::new(),
                0,
            ),
            Vec::new(),
        );
        let inputs = vec![xsm::metal::InputElement {
            semantic: "POSITION".into(),
            index: 0,
            format: 16,
            slot: 0,
            offset: 0,
            per_instance: false,
            step_rate: 0,
        }];
        let lists = Description {
            kind: Kind::Vertex,
            stages: vec!["vertex", "pixel"],
            root: None,
            graphics: Some(Graphics { inputs, ..graphics }),
        };
        let vertices_pipeline = HostPipeline::for_test(host, Some(vertex), Some(pixel()), None);
        // Three small triangles: top left, bottom left, and one over the
        // right half.
        let vertices: Vec<[f32; 2]> = vec![
            [-1.0, 1.0],
            [-1.0, 0.5],
            [-0.5, 0.5],
            [-1.0, -0.5],
            [-1.0, -1.0],
            [-0.5, -1.0],
            [0.0, 3.0],
            [0.0, -1.0],
            [1.0, -1.0],
        ];
        let records: Vec<[u32; 4]> = vec![[3, 1, 0, 0], [3, 1, 3, 0], [3, 1, 6, 0]];
        let count = 2u32;
        let (drawn, drawn_target) = target(host, 64, 32);
        state.targets = Targets {
            color: vec![Some(drawn_target)],
            depth: None,
            missing: 0,
        };
        state.vertex = vec![Some(VertexView {
            address: vertices.as_ptr() as u64,
            bytes: 72,
            stride: 8,
        })];
        let signature = crate::signature::test_signature(16, INDIRECT_DRAW) as usize;
        let call = Call::Indirect {
            signature,
            stride: 16,
            kind: INDIRECT_DRAW,
            max: 3,
            arguments: records.as_ptr() as u64,
            count: (&raw const count) as u64,
        };
        assert_eq!(
            run.draw(
                &DrawCall {
                    call,
                    state: &state
                },
                &lists,
                &vertices_pipeline
            ),
            Ok(())
        );
        // Of a kind the pipeline does not run: said, not drawn.
        let call = Call::Indirect {
            signature,
            stride: 12,
            kind: INDIRECT_DISPATCH,
            max: 1,
            arguments: groups.as_ptr() as u64,
            count: 0,
        };
        assert!(
            run.draw(
                &DrawCall {
                    call,
                    state: &state
                },
                &lists,
                &vertices_pipeline
            )
            .is_err()
        );
        run.flush();

        let red = vec![255, 0, 0, 255];
        let read = |texture: &Arc<HostTexture>, x, y| {
            read_texels(host, &texture.texture(), 0, 0, (x, y), (1, 1), 4).unwrap()
        };
        assert_eq!(
            (read(&direct, 2, 30), read(&direct, 34, 30)),
            (red.clone(), vec![0; 4]),
            "one group"
        );
        assert_eq!(
            (read(&indirect, 2, 30), read(&indirect, 34, 30)),
            (red.clone(), red.clone()),
            "two groups, counted in memory"
        );
        assert_eq!(
            (
                read(&drawn, 2, 6),
                read(&drawn, 2, 30),
                read(&drawn, 34, 30)
            ),
            (red.clone(), red, vec![0; 4]),
            "two of three records"
        );
        crate::metal::heaps::released(heap as usize);
    }

    /// Indirect records that a dispatch of the same command buffer writes
    /// are bounded on the GPU, with nothing waited for: a draw record the
    /// dispatch fills is drawn; one it leaves as the title's allocator did
    /// (all ones) and one of zeros draw nothing and are counted as such;
    /// and an indirect dispatch runs with the groups the dispatch before
    /// it wrote.
    #[test]
    fn records_the_gpu_writes_are_bounded_on_the_gpu_without_a_wait() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        if indirect::mode() != Mode::Clamp {
            return;
        }
        let null = std::ptr::null();
        let heap = crate::descriptor::test_heap(16, false);
        let start = crate::descriptor::heap(heap).start;
        let colour: Vec<f32> = vec![0.0, 1.0, 0.5, 1.0];
        let constants = colour.as_ptr() as u64;
        crate::descriptor::create_cbv(
            null,
            &[constants as u32, (constants >> 32) as u32, 16, 0],
            start + 3 * 32,
        );
        // Two buffers of "title" memory the compute stage writes through
        // unordered views: the records (all ones, but for four dwords of
        // zeros), and what the indirect dispatch writes.
        let mut records = vec![u32::MAX; 64];
        records[32..36].fill(0);
        let mut second = vec![0u32; 64];
        for (slot, memory) in [
            (5u64, records.as_mut_ptr() as u64),
            (6, second.as_mut_ptr() as u64),
        ] {
            let mut placed = [0u32; 16];
            (placed[0], placed[1], placed[4]) = (42, 1, 64);
            (placed[10], placed[11]) = (memory as u32, (memory >> 32) as u32);
            let mut buffer = [0u32; 14];
            (buffer[0], buffer[4]) = (1, 256);
            crate::descriptor::create_placed_uav(null, &buffer, &placed, start + slot * 32);
        }
        let table = |kind: ResourceType| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        };
        let compute = MetalShader::for_test(
            host,
            STAGES,
            info(
                Stage::Compute,
                "test_compute",
                StageInfo::Compute {
                    threads: [16, 1, 1],
                },
                vec![
                    UserData {
                        index: 0,
                        slot: 0,
                        root: RootType::Table,
                        dword: 0,
                    },
                    UserData {
                        index: 2,
                        slot: 1,
                        root: RootType::Constants,
                        dword: 1,
                    },
                ],
                4,
            ),
            vec![table(ResourceType::Uav)],
        );
        let computes = HostPipeline::for_test(host, None, None, Some(compute));
        let vertex = MetalShader::for_test(
            host,
            STAGES,
            info(
                Stage::Vertex,
                "test_vertex",
                StageInfo::Vertex(xsm::reflection::VertexInfo {
                    vertex_id_index: -1,
                    instance_id_index: -1,
                    needs_draw_params: false,
                    output_size_in_bytes: 16,
                    inputs: vec![xsm::reflection::Attribute {
                        name: "position0".into(),
                        index: 0,
                        element_type: "Float".into(),
                        columns: 2,
                    }],
                    outputs: Vec::new(),
                }),
                Vec::new(),
                0,
            ),
            Vec::new(),
        );
        let pixel = MetalShader::for_test(
            host,
            STAGES,
            info(
                Stage::Pixel,
                "test_fragment",
                StageInfo::Fragment(xsm::reflection::FragmentInfo {
                    num_render_targets: 1,
                    rt_index_int: 0,
                    discards: false,
                }),
                vec![UserData {
                    index: 1,
                    slot: 0,
                    root: RootType::Table,
                    dword: 0,
                }],
                4,
            ),
            vec![table(ResourceType::Cbv)],
        );
        let inputs = vec![xsm::metal::InputElement {
            semantic: "POSITION".into(),
            index: 0,
            format: 16,
            slot: 0,
            offset: 0,
            per_instance: false,
            step_rate: 0,
        }];
        let graphics = Graphics {
            cull: 1,
            depth_enable: false,
            topology: 3,
            target_count: 1,
            inputs,
            ..Graphics::default()
        };
        let description = Description {
            kind: Kind::Vertex,
            stages: vec!["vertex", "pixel"],
            root: None,
            graphics: Some(graphics),
        };
        let draws = HostPipeline::for_test(host, Some(vertex), Some(pixel), None);
        // The dispatch writes dwords 0..16 of the records: 3, 6, 9, 12, ...
        // As a draw record the first four are 3 vertices, 6 instances, from
        // vertex 9: a triangle over the left half lies there.
        let mut vertices: Vec<[f32; 2]> = vec![[0.0, 0.0]; 12];
        vertices[9..12].copy_from_slice(&[[-1.0, 3.0], [-1.0, -1.0], [0.0, -1.0]]);
        let (texture, colour_target) = target(host, 64, 32);
        let mut state = DrawState::new(0);
        state.heaps = [heap as usize, 0];
        state.graphics = RootArguments(vec![RootArgument::Table(start + 3 * 32)]);
        state.compute = RootArguments(vec![
            RootArgument::Table(start + 5 * 32),
            RootArgument::Constants(vec![0, 3]),
        ]);
        state.topology = 4;
        state.vertex = vec![Some(VertexView {
            address: vertices.as_ptr() as u64,
            bytes: 96,
            stride: 8,
        })];
        state.targets = Targets {
            color: vec![Some(colour_target)],
            depth: None,
            missing: 0,
        };
        let signature = crate::signature::test_signature(16, INDIRECT_DRAW) as usize;
        let at = |dword: usize| records.as_ptr() as u64 + 4 * dword as u64;
        let indirect_draw = |dword: usize| Call::Indirect {
            signature,
            stride: 16,
            kind: INDIRECT_DRAW,
            max: 1,
            arguments: at(dword),
            count: 0,
        };
        let dispatch_signature = crate::signature::test_signature(12, INDIRECT_DISPATCH) as usize;
        let mut recording = Recording::default();
        recording.ops = vec![
            Op::Call(Call::Dispatch {
                groups: [1, 1, 1],
                flags: 0,
            }),
            // Filled by the dispatch; left as it was (all ones); zeros.
            Op::Call(indirect_draw(0)),
            Op::Call(indirect_draw(16)),
            Op::Call(indirect_draw(32)),
        ];
        let before = [&C.indirect_records_on_gpu, &C.indirect_flushes]
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
        let mut run = Run::new(host);
        assert_eq!(
            run.dispatch(
                &DrawCall {
                    call: Call::Dispatch {
                        groups: [1, 1, 1],
                        flags: 0
                    },
                    state: &state
                },
                &computes
            ),
            Ok(())
        );
        assert!(run.gpu_writes_pending);
        run.clamp_ahead(&recording, 1, state.index);
        for op in 1..4 {
            run.at_op = op;
            let Op::Call(call) = recording.ops[op] else {
                unreachable!()
            };
            assert_eq!(
                run.draw(
                    &DrawCall {
                        call,
                        state: &state
                    },
                    &description,
                    &draws
                ),
                Ok(())
            );
        }
        // An indirect dispatch of the same program into the second buffer:
        // its groups are dwords 0..3 of the records, which the first
        // dispatch made 3, 6, 9 (and which were all ones before).
        state.compute = RootArguments(vec![
            RootArgument::Table(start + 6 * 32),
            RootArgument::Constants(vec![0, 500]),
        ]);
        run.at_op = 4;
        let call = Call::Indirect {
            signature: dispatch_signature,
            stride: 12,
            kind: INDIRECT_DISPATCH,
            max: 1,
            arguments: at(0),
            count: 0,
        };
        assert_eq!(
            run.dispatch(
                &DrawCall {
                    call,
                    state: &state
                },
                &computes
            ),
            Ok(())
        );
        // Nothing was waited for: what the GPU writes is still pending.
        assert!(run.gpu_writes_pending, "no wait");
        run.flush();
        let after = [&C.indirect_records_on_gpu, &C.indirect_flushes]
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
        assert!(after[0] >= before[0] + 4, "four records bounded on the GPU");
        assert_eq!(
            &records[..4],
            &[3, 6, 9, 12],
            "the dispatch wrote the record"
        );
        let read = |x, y| read_texels(host, &texture.texture(), 0, 0, (x, y), (1, 1), 4).unwrap();
        assert_eq!(
            (read(2, 2), read(30, 30), read(40, 2)),
            (vec![0, 255, 128, 255], vec![0, 255, 128, 255], vec![0; 4]),
            "the record the dispatch filled was drawn, the others drew nothing"
        );
        // 3 groups of 16 threads along x: dwords 0..48 of the 64.
        let expected: Vec<u32> = (0..64)
            .map(|i| if i < 48 { i * 3 + 500 } else { 0 })
            .collect();
        assert_eq!(
            second, expected,
            "the indirect dispatch ran with the groups the first wrote"
        );
        let _ = after[1];
        crate::metal::heaps::released(heap as usize);
    }

    /// The wireframe view: the same draw goes out as its triangle's edges
    /// in the pipeline's flat colour, the pixel stage (which would fill it)
    /// replaced; and into the overlay, where the pass gets one.
    #[test]
    fn the_wireframe_view_draws_edges_in_a_flat_colour() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let vertex = MetalShader::for_test(
            host,
            STAGES,
            info(
                Stage::Vertex,
                "test_vertex",
                StageInfo::Vertex(xsm::reflection::VertexInfo {
                    vertex_id_index: -1,
                    instance_id_index: -1,
                    needs_draw_params: false,
                    output_size_in_bytes: 16,
                    inputs: vec![xsm::reflection::Attribute {
                        name: "position0".into(),
                        index: 0,
                        element_type: "Float".into(),
                        columns: 2,
                    }],
                    outputs: Vec::new(),
                }),
                Vec::new(),
                0,
            ),
            Vec::new(),
        );
        // A pixel stage that could not even be bound (its table is not
        // set): the view does not run it.
        let pixel = MetalShader::for_test(
            host,
            STAGES,
            info(
                Stage::Pixel,
                "test_fragment",
                StageInfo::Fragment(xsm::reflection::FragmentInfo {
                    num_render_targets: 1,
                    rt_index_int: 0,
                    discards: false,
                }),
                Vec::new(),
                4,
            ),
            Vec::new(),
        );
        let inputs = vec![xsm::metal::InputElement {
            semantic: "POSITION".into(),
            index: 0,
            format: 16,
            slot: 0,
            offset: 0,
            per_instance: false,
            step_rate: 0,
        }];
        let graphics = Graphics {
            cull: 1,
            depth_enable: false,
            topology: 3,
            target_count: 1,
            inputs,
            ..Graphics::default()
        };
        let description = Description {
            kind: Kind::Vertex,
            stages: vec!["vertex", "pixel"],
            root: None,
            graphics: Some(graphics),
        };
        let pipeline = HostPipeline::for_test(host, Some(vertex), Some(pixel), None);
        // A triangle well inside a 640x360 target: corners at (160, 90),
        // (160, 270), (480, 270).
        let vertices: Vec<[f32; 2]> = vec![[-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]];
        let (texture, colour_target) = target(host, 640, 360);
        let mut state = DrawState::new(0x7f00_1230);
        state.topology = 4;
        state.vertex = vec![Some(VertexView {
            address: vertices.as_ptr() as u64,
            bytes: 24,
            stride: 8,
        })];
        state.targets = Targets {
            color: vec![Some(colour_target)],
            depth: None,
            missing: 0,
        };
        wire::plane_size(1280, 720);
        let mut run = Run::new(host);
        run.wireframe = true;
        assert_eq!(
            run.draw(
                &DrawCall {
                    call: Call::Draw {
                        vertices: 3,
                        instances: 1,
                        first_vertex: 0,
                        first_instance: 0
                    },
                    state: &state
                },
                &description,
                &pipeline
            ),
            Ok(())
        );
        let overlaid = run.pass.as_ref().is_some_and(|p| p.overlay);
        run.flush();
        let colour: Vec<u8> = wire::colour(0x7f00_1230)
            .iter()
            .map(|c| (c * 255.0).round() as u8)
            .collect();
        let read = |texture: &ProtocolObject<dyn objc2_metal::MTLTexture>, x, y| {
            read_texels(host, texture, 0, 0, (x, y), (1, 1), 4).unwrap()
        };
        // On the left edge (x = 160) and the bottom edge (y = 270): the
        // colour in the wireframe overlay; inside and outside: nothing.
        // The title's own colour target is not attached or written in
        // wireframe-only mode (zero G-buffer bandwidth).
        // (Within a step of it: how a half rounds is the GPU's business.)
        let is = |texel: Vec<u8>| texel.iter().zip(&colour).all(|(a, b)| a.abs_diff(*b) <= 1);
        let edge = |texture: &ProtocolObject<dyn objc2_metal::MTLTexture>| {
            (159..=161).any(|x| is(read(texture, x, 180)))
                && (269..=271).any(|y| is(read(texture, 300, y)))
        };
        assert_eq!(
            read(&texture.texture(), 160, 180),
            vec![0; 4],
            "the title's own colour target is left untouched"
        );
        assert_eq!(
            (
                read(&texture.texture(), 200, 240),
                read(&texture.texture(), 500, 100)
            ),
            (vec![0; 4], vec![0; 4]),
            "and nothing else"
        );
        assert!(overlaid, "wireframe pass attaches its own overlay");
        let overlays = wire::take_for_present();
        assert!(
            overlays.iter().any(|overlay| edge(overlay)),
            "the overlay holds the triangle's edges"
        );
        assert!(
            overlays
                .iter()
                .all(|overlay| read(overlay, 200, 240) == vec![0; 4]
                    && read(overlay, 500, 100) == vec![0; 4]),
            "inside and outside of the triangle stay empty"
        );
    }

    #[test]
    fn render_targetless_uav_draw_executes_fragment_shader() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        const TARGETLESS_SHADERS: &str = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct VOut { float4 pos [[position]]; };
            vertex VOut tl_vert(uint vid [[vertex_id]]) {
                VOut o;
                float2 p = float2((vid << 1) & 2, vid & 2);
                o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
                return o;
            }
            struct Entry { device atomic_uint *p; ulong tex; ulong meta; };
            struct AB { uint ud[4]; };
            fragment void tl_frag(VOut in [[stage_in]], constant uchar *rh [[buffer(0)]], constant AB &ab [[buffer(2)]]) {
                uint slot = ab.ud[1] >> 5u;
                constant Entry *e = reinterpret_cast<constant Entry *>(rh + ulong(slot) * 24ul);
                atomic_fetch_add_explicit(e->p, 1u, memory_order_relaxed);
            }
        "#;
        let vertex = MetalShader::for_test(
            host,
            TARGETLESS_SHADERS,
            info(
                Stage::Vertex,
                "tl_vert",
                StageInfo::Vertex(xsm::reflection::VertexInfo {
                    vertex_id_index: -1,
                    instance_id_index: -1,
                    needs_draw_params: false,
                    output_size_in_bytes: 16,
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                }),
                Vec::new(),
                0,
            ),
            Vec::new(),
        );
        let pixel = MetalShader::for_test(
            host,
            TARGETLESS_SHADERS,
            info(
                Stage::Pixel,
                "tl_frag",
                StageInfo::Fragment(xsm::reflection::FragmentInfo {
                    num_render_targets: 0,
                    rt_index_int: 0,
                    discards: false,
                }),
                vec![UserData {
                    index: 1,
                    slot: 0,
                    root: RootType::Table,
                    dword: 0,
                }],
                4,
            ),
            vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
        );
        let graphics = Graphics {
            cull: 1,
            depth_enable: false,
            topology: 3,
            target_count: 0,
            inputs: Vec::new(),
            ..Graphics::default()
        };
        let description = Description {
            kind: Kind::Vertex,
            stages: vec!["vertex", "pixel"],
            root: None,
            graphics: Some(graphics),
        };
        let pipeline = HostPipeline::for_test(host, Some(vertex), Some(pixel), None);
        let heap = crate::descriptor::test_heap(8, false);
        let start = crate::descriptor::heap(heap).start;
        let mut out_val = [0u32; 64];
        let at = out_val.as_mut_ptr() as u64;
        // Raw buffer UAV at slot 1.
        let res_desc: [u32; 14] = [1, 0, 0, 0, 256, 0, 1, 1 | (1 << 16), 0, 1, 0, 1, 4, 0];
        let uav_desc: [u32; 16] = [
            41,
            1,
            0,
            0,
            64,
            0,
            1,
            0,
            0,
            0,
            at as u32,
            (at >> 32) as u32,
            0,
            0,
            0,
            0,
        ];
        crate::descriptor::create_placed_uav(std::ptr::null(), &res_desc, &uav_desc, start + 32);
        let mut state = DrawState::new(0x7f00_9999);
        state.heaps = [heap as usize, 0];
        state.graphics = RootArguments(vec![RootArgument::Table(start + 32)]);
        state.topology = 4;
        state.viewports = vec![Viewport {
            x: 0.0,
            y: 0.0,
            width: 40.0,
            height: 23.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        state.scissors = vec![Rect {
            left: 0,
            top: 0,
            right: 40,
            bottom: 23,
        }];
        state.targets = Targets {
            color: Vec::new(),
            depth: None,
            missing: 0,
        };
        let mut run = Run::new(host);
        assert_eq!(
            run.draw(
                &DrawCall {
                    call: Call::Draw {
                        vertices: 3,
                        instances: 1,
                        first_vertex: 0,
                        first_instance: 0
                    },
                    state: &state
                },
                &description,
                &pipeline
            ),
            Ok(())
        );
        run.flush();
        heaps::released(heap as usize);
        assert_eq!(
            out_val[0],
            40 * 23,
            "all 40x23 tiles must be rasterized into the UAV in a render-targetless pass"
        );
    }

    /// Indexed `RECTLIST` draws — both direct `Call::DrawIndexed` and indirect
    /// `Call::Indirect { kind: INDIRECT_INDEXED }` (including the GPU-clamped
    /// `gpu_writes_pending` path) — expand all 3 indexed corners into 2 full
    /// triangles on the GPU and cover the synthesized fourth corner.
    #[test]
    fn indexed_rectangles_direct_and_indirect_draw_both_triangles() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        const RECT_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct In { float2 position [[attribute(11)]]; };
struct Out { float4 position [[position]]; };
vertex Out rect_vs(In in [[stage_in]]) {
    Out o;
    o.position = float4(in.position, 0.0, 1.0);
    return o;
}
fragment float4 rect_fs() {
    return float4(0.0, 1.0, 0.5, 1.0);
}
"#;
        let vertex = MetalShader::for_test(
            host,
            RECT_SHADER,
            info(
                Stage::Vertex,
                "rect_vs",
                StageInfo::Vertex(xsm::reflection::VertexInfo {
                    vertex_id_index: -1,
                    instance_id_index: -1,
                    needs_draw_params: false,
                    output_size_in_bytes: 16,
                    inputs: vec![xsm::reflection::Attribute {
                        name: "position0".into(),
                        index: 0,
                        element_type: "Float".into(),
                        columns: 2,
                    }],
                    outputs: Vec::new(),
                }),
                Vec::new(),
                0,
            ),
            Vec::new(),
        );
        let pixel = MetalShader::for_test(
            host,
            RECT_SHADER,
            info(
                Stage::Pixel,
                "rect_fs",
                StageInfo::Fragment(xsm::reflection::FragmentInfo {
                    num_render_targets: 1,
                    rt_index_int: 0,
                    discards: false,
                }),
                Vec::new(),
                0,
            ),
            Vec::new(),
        );
        let graphics = Graphics {
            cull: 1,
            depth_enable: false,
            topology: 19,
            target_count: 1,
            inputs: vec![xsm::metal::InputElement {
                semantic: "POSITION".into(),
                index: 0,
                format: 16,
                slot: 0,
                offset: 0,
                per_instance: false,
                step_rate: 0,
            }],
            ..Graphics::default()
        };
        let description = Description {
            kind: Kind::Vertex,
            stages: vec!["vertex", "pixel"],
            root: None,
            graphics: Some(graphics),
        };
        let pipeline = HostPipeline::for_test(host, Some(vertex), Some(pixel), None);

        // Two rectangles in NDC:
        // - Left lower quadrant (`[-1, 0] x [-1, 0]`): corner 0 (TL, BL, TR) -> 4th corner BR `(0, -1)`
        // - Right upper quadrant (`[0, 1] x [0, 1]`): corner 1 (TL, BL, BR) -> 4th corner TR `(1, 1)`
        let vertices: [[f32; 2]; 6] = [
            [-1.0, 0.0],
            [-1.0, -1.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 0.0],
        ];
        let indices: [u16; 6] = [0, 1, 2, 3, 4, 5];
        let indirect_record: [u32; 5] = [3, 1, 3, 0, 0];

        let (texture, colour_target) = target(host, 64, 32);
        let mut state = DrawState::new(0x7f00_abcd);
        state.topology = RECTANGLES;
        state.vertex = vec![Some(VertexView {
            address: vertices.as_ptr() as u64,
            bytes: (vertices.len() * 8) as u32,
            stride: 8,
        })];
        state.index = Some(crate::metal::record::IndexView {
            address: indices.as_ptr() as u64,
            bytes: (indices.len() * 2) as u32,
            format: 57,
        });
        state.viewports = vec![Viewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 32.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        state.scissors = vec![Rect {
            left: 0,
            top: 0,
            right: 64,
            bottom: 32,
        }];
        state.targets = Targets {
            color: vec![Some(colour_target)],
            depth: None,
            missing: 0,
        };

        let signature = crate::signature::test_signature(20, INDIRECT_INDEXED) as usize;
        let mut run = Run::new(host);
        // 1. Direct indexed rectangle draw (left lower quadrant, corner 0).
        assert_eq!(
            run.draw(
                &DrawCall {
                    call: Call::DrawIndexed {
                        indices: 3,
                        instances: 1,
                        first_index: 0,
                        base_vertex: 0,
                        first_instance: 0
                    },
                    state: &state
                },
                &description,
                &pipeline,
            ),
            Ok(())
        );
        // 2. Indirect indexed rectangle draw via the GPU-clamped path (right upper quadrant, corner 1).
        run.gpu_writes_pending = true;
        assert_eq!(
            run.draw(
                &DrawCall {
                    call: Call::Indirect {
                        signature,
                        stride: 20,
                        kind: INDIRECT_INDEXED,
                        max: 1,
                        arguments: indirect_record.as_ptr() as u64,
                        count: 0
                    },
                    state: &state,
                },
                &description,
                &pipeline,
            ),
            Ok(())
        );
        run.flush();

        let read = |x, y| read_texels(host, &texture.texture(), 0, 0, (x, y), (1, 1), 4).unwrap();
        let drawn = vec![0, 255, 128, 255];
        let empty = vec![0, 0, 0, 0];
        // Left lower quadrant: x in 0..32, y in 16..32 (Metal origin top-left).
        // (2, 18) is near TL (1st tri); (30, 30) is near synthesized BR 4th corner (2nd tri).
        assert_eq!(read(2, 18), drawn, "direct indexed rect 1st triangle");
        assert_eq!(
            read(30, 30),
            drawn,
            "direct indexed rect synthesized 4th corner"
        );
        assert_eq!(read(2, 2), empty, "left upper quadrant untouched");
        // Right upper quadrant: x in 32..64, y in 0..16.
        // (34, 14) is near BL (1st tri); (62, 2) is near synthesized TR 4th corner (2nd tri).
        assert_eq!(read(34, 14), drawn, "indirect indexed rect 1st triangle");
        assert_eq!(
            read(62, 2),
            drawn,
            "indirect indexed rect synthesized 4th corner"
        );
        assert_eq!(read(62, 30), empty, "right lower quadrant untouched");
    }
}

/// `XH_GPU_AMBIENT_ALSO`: see `Run::ambient_after`.
fn ambient_also() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("XH_GPU_AMBIENT_ALSO")
            .unwrap_or_default()
            .split(',')
            .map(|a| a.trim().to_owned())
            .filter(|a| !a.is_empty())
            .collect()
    })
}
