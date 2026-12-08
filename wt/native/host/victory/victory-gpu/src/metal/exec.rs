//! Runs what the title's lists recorded, when the title submits them.
//!
//! One list after the other, in submission order. The ops of a
//! submission's lists go into one Metal command buffer, which is committed
//! and waited for at the submission's end; then the lists' bottom-of-pipe
//! writes are stored, as on the console when its GPU has got that far.
//!
//! shortcut: every list is waited for, so the title's CPU and the GPU never
//! overlap (the Windows half began the same way); with it a fence the
//! title signals after `ExecuteCommandLists` is truthfully complete, and
//! fences need nothing from the backend. Overlap them with completion
//! handlers once draws make the wait matter.
//! shortcut: a clear is its own render pass; the draws that follow load
//! what it stored. Make it the load action of their pass when the passes
//! cost too much.
//! shortcut: a list's waits for memory values (`list::ValueWait`) are
//! looked at when it is submitted and counted if unmet, but the list runs
//! anyway: nothing a later pass of another queue computes is read yet.

use std::hash::{Hash, Hasher};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBlitOption, MTLClearColor, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLLoadAction, MTLOrigin,
    MTLRenderPassDescriptor, MTLResourceOptions, MTLSize, MTLStoreAction, MTLTexture,
};

use super::Host;
use super::buffers::Views;
use super::clear;
use super::format::{self, Class};
use super::pipeline::Kind;
use super::record::{Call, CopyEnd, DrawCall, DrawState, Op, Recording, Rect, TextureCopy};
use super::stats::{self, C, Outcome, add};
use super::textures::{HostTexture, Target};
use crate::object::This;
use crate::queue::Written;

type Commands = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// Numbers the command buffers of the run: what lives for one (the Metal
/// buffers over title memory) is tagged with it.
static EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The number of the command buffer that starts now: a new one each time,
/// or (while the memory service reports replaced mappings, so that the
/// buffers over title memory outlive a submission) one that changes only
/// when such buffers were dropped.
/// With `XH_WATCH_STORES`: the number of the submission to come, until its
/// first command buffer is made (0: looked at already).
static WATCH_BETWEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_epoch() -> u64 {
    match super::buffers::settle(C.frames.load(std::sync::atomic::Ordering::Relaxed)) {
        Some(generation) => generation << 32,
        None => EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    }
}

/// Command buffers the GPU had not finished when their wait ran out, with
/// their number and when they were committed.
struct Stuck(Commands, u64, std::time::Instant);
// SAFETY: only `status` is asked of them, which any thread may.
unsafe impl Send for Stuck {}
static STUCK: std::sync::Mutex<Vec<Stuck>> = std::sync::Mutex::new(Vec::new());

static STUCK_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Command buffers the GPU did not finish in time, so far.
static UNFINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn done(status: MTLCommandBufferStatus) -> bool {
    status == MTLCommandBufferStatus::Completed || status == MTLCommandBufferStatus::Error
}

/// What became of the command buffers that were not finished in time: said
/// once for each when the GPU has finished it or given it up.
fn later(stuck: &mut Vec<Stuck>) {
    stuck.retain(|Stuck(commands, n, committed)| {
        let status = commands.status();
        if status != MTLCommandBufferStatus::Completed && status != MTLCommandBufferStatus::Error {
            return true;
        }
        tracing::error!(
            unfinished = n,
            status = ?status,
            seconds_after_commit = format_args!("{:.1}", committed.elapsed().as_secs_f64()),
            gpu_seconds = format_args!("{:.3}", commands.GPUEndTime() - commands.GPUStartTime()),
            error = ?commands.error().map(|e| e.localizedDescription().to_string()),
            "a command buffer that was not finished in time has ended since"
        );
        false
    });
    STUCK_NOW.store(stuck.len() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// One list being run.
pub(super) struct Run<'h> {
    pub(super) host: &'h Host,
    commands: Option<Commands>,
    /// Command buffers committed and not waited for yet, in order, each
    /// with what was encoded into it ([`Run::split`]).
    committed: Vec<Committed>,
    /// Residency sets the submission's command buffers are given (a heap
    /// mirror's, from the first draw that picks from the heap on).
    pub(super) residency_sets: Vec<Retained<ProtocolObject<dyn objc2_metal::MTLResidencySet>>>,
    /// Indirect records bounded on the GPU ([`super::indirect`]).
    pub(super) clamps: super::indirect::Clamps,
    /// The op being run, in its recording (and the recording's address key).
    pub(super) at_recording: usize,
    pub(super) at_op: usize,
    /// Borrowed recording and tail slices active during `list_from` for
    /// `XH_GPU_DONT_CARE_STORE=1` attachment store-action lookahead.
    pub(super) lookahead_recording: *const Recording,
    pub(super) lookahead_tail: Vec<(*const Recording, usize)>,
    /// Something that writes memory on the GPU was encoded since indirect
    /// draws were last looked ahead for (or the recording has just begun).
    pub(super) scan_due: bool,
    pub(super) views: Views,
    writes: Vec<(u64, Written, usize)>,
    /// The run's bottom-of-pipe values promised to the lists that wait for them
    /// ([`promised`]) before the GPU ran it: (address, promise number).
    promises: Vec<(u64, u64)>,
    /// A program that writes title memory by address (a structure builder
    /// stage, `super::directory`) was encoded: the run's bottom-of-pipe
    /// writes wait for its command buffers ([`bottom_writes_early`]).
    pub(super) by_address_writes: bool,
    /// Compute-written textures on their way into title memory
    /// (`XH_GPU_TEXTURE_BACK`, [`super::texback`]): copied after what this
    /// run encoded, landed once its command buffers completed.
    texture_backs: Vec<super::texback::Back>,
    /// The render pass draws are being encoded into (`draw`).
    pub(super) pass: Option<super::draw::Pass>,
    pub(super) epoch: u64,
    /// The frame the list runs in (presents so far).
    pub(super) frame: u32,
    /// View heaps whose buffer views were all made current for this
    /// command buffer, with what their entries point at.
    pub(super) heaps_synced:
        std::collections::HashMap<usize, super::draw::Named, super::pipeline::FxBuild>,
    /// `XH_GPU_BIND_MEMO`: what a table entry (view heap, index) pointed
    /// at when first resolved in this frame (`(desc_key, valid_stale_gen, Use)`).
    /// Persists across submissions of the same frame, validated lock-free against
    /// `mirror.key(index)`, `buffers::kept_generation()`, and `textures::STALED`.
    pub(super) bind_memo: std::collections::HashMap<
        (usize, u32),
        (u64, u64, Option<super::heaps::Use>),
        super::pipeline::FxBuild,
    >,
    pub(super) bind_memo_kept_gen: u64,
    /// Stage 3 of direct bind: the encoder the last bind was in (its address) and the
    /// number it was given (`draw.rs` `bind_fresh`, `direct::settle_named`).
    pub(super) direct_encoder: (usize, u32),
    /// Scratch buffers reused across `bind_tables` calls to avoid per-draw allocations.
    pub(super) bind_view_misses: Vec<(u32, u64)>,
    pub(super) bind_sampler_misses: Vec<(u32, u64)>,
    pub(super) bind_batch_out: Vec<(u32, u64, Option<super::heaps::Use>)>,
    /// `R16_TYPELESS` (`Depth16Unorm`) textures whose lazy UAV twin was written
    /// in the open compute pass and must be flushed into their `Depth16Unorm`
    /// slices as soon as the compute encoder ends.
    pub(super) dirty_depth_twins: Vec<std::sync::Arc<super::textures::HostTexture>>,
    /// `XH_GPU_BIND_ARGS_MEMO`, per command buffer: the empty-BVH null slot
    /// by view heap, buffer addresses by table entry handle, and written
    /// root views already noted.
    pub(super) bind_null_slot: std::collections::HashMap<usize, u32, super::pipeline::FxBuild>,
    pub(super) bind_view_address: std::collections::HashMap<u64, u64, super::pipeline::FxBuild>,
    pub(super) bind_noted: std::collections::HashSet<u64, super::pipeline::FxBuild>,
    /// The residency set each of `heaps_synced` came with.
    pub(super) heaps_synced_set: std::collections::HashMap<
        usize,
        Option<Retained<ProtocolObject<dyn objc2_metal::MTLResidencySet>>>,
        super::pipeline::FxBuild,
    >,
    /// The memory root views name, found once per command buffer.
    pub(super) roots: std::collections::HashMap<
        (u64, bool),
        Option<super::buffers::View>,
        super::pipeline::FxBuild,
    >,
    pub(super) nothing: Option<super::Buffer>,
    /// Buffers of the backend's own that this command buffer reads.
    pub(super) scratch: Vec<super::Buffer>,
    /// `XH_GPU_WIREFRAME`: draws go out as lines in flat colours (`wire`).
    pub(super) wireframe: bool,
    /// The compute pass consecutive dispatches are being encoded into, and
    /// what was named to it.
    pub(super) compute: Option<Retained<ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>>>,
    /// The one program the command buffer holds, if it is one run alone
    /// ([`super::blame`]).
    pub(super) alone: Option<String>,
    pub(super) compute_resident: super::heaps::IdSet,
    /// The open compute pass is a concurrent one (`XH_GPU_CONCURRENT`):
    /// its dispatches may overlap each other.
    pub(super) compute_concurrent: bool,
    /// Bitmask of resource scopes written by un-barriered dispatches in the
    /// open concurrent compute encoder (`SCOPE_BUFFERS`, `SCOPE_TEXTURES`, or
    /// `0` when clean since encoder start or the last `memoryBarrierWithScope`).
    pub(super) compute_dirty_scope: u8,
    /// What the open compute pass was last given (`draw::state_filter`).
    pub(super) compute_set: super::draw::ComputeSet,
    /// A dispatch was encoded since the command buffer began: memory the
    /// GPU writes (indirect arguments among it) is not final on the CPU's
    /// side until it has run.
    pub(super) gpu_writes_pending: bool,
    /// A conservative draw's shift of its viewport, in pixels (`draw::conservative_grid`).
    pub(super) jitter: Option<(f32, f32)>,
    /// A conservative draw made as 4 draws into a pass of 4 samples at programmable positions
    /// (`draw::conservative_msaa`): the targetless pass it opens is made so.
    pub(super) conservative_msaa: bool,
    /// What was encoded into the command buffer, call by call, for the
    /// report of one the GPU does not finish.
    pub(super) encoded: Vec<Encoded>,
    /// Counts the command buffer's render and compute encoders: each is
    /// labelled with its kind and number, which is how the GPU names the
    /// encoder it was in when a command buffer fails.
    pub(super) encoder_n: u32,
    /// What each render pass of the command buffer attaches, by encoder number
    /// (`passdesc`): for the report of a failed command buffer.
    pub(super) passes: Vec<(u32, String)>,
    /// Per-pass GPU timestamps of the command buffer (`gputime`,
    /// `XH_GPU_PASS_TIMES`).
    pub(super) samples: Option<super::gputime::Samples>,
    /// Whole-view clears not encoded yet (`XH_GPU_FOLD_CLEARS`): the next
    /// render pass over the view clears it in its load action instead of
    /// a pass of its own; anything else encodes them first.
    pub(super) pending_clears: Vec<PendingClear>,
    /// Per-engine fences (`ENG_RENDER`, `ENG_COMPUTE`, `ENG_BLIT`, `ENG_ACCEL`).
    /// Each engine updates only its own fence so parallel GPU engines never
    /// race on a shared `MTLFence` instance.
    pub(super) fences: [Option<Retained<ProtocolObject<dyn objc2_metal::MTLFence>>>; 4],
    /// Per-source-engine pending-wait bitmask (`FENCE_RENDER = 1`,
    /// `FENCE_COMPUTE = 2`, `FENCE_BLIT = 4`, `FENCE_ACCEL = 8`). Set to
    /// `FENCE_ALL` when that engine calls `updateFence`, and each destination
    /// engine clears its own bit once its first encoder calls `wait_fence`.
    pub(super) fence_pending: [u8; 4],
    /// `XH_GPU_COPY_IN_COMPUTE`: the blit pass copies between buffers left open for the
    /// next one (`copy_cs`); ended before any other pass and at a commit.
    pub(super) blit: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBlitCommandEncoder>>>,
}

pub(super) const ENG_RENDER: usize = 0;
pub(super) const ENG_COMPUTE: usize = 1;
pub(super) const ENG_BLIT: usize = 2;
pub(super) const ENG_ACCEL: usize = 3;

pub(super) const FENCE_RENDER: u8 = 1 << ENG_RENDER;
pub(super) const FENCE_COMPUTE: u8 = 1 << ENG_COMPUTE;
pub(super) const FENCE_BLIT: u8 = 1 << ENG_BLIT;
pub(super) const FENCE_ACCEL: u8 = 1 << ENG_ACCEL;
pub(super) const FENCE_ALL: u8 = FENCE_RENDER | FENCE_COMPUTE | FENCE_BLIT | FENCE_ACCEL;

pub(super) const SCOPE_BUFFERS: u8 = 1;
pub(super) const SCOPE_TEXTURES: u8 = 2;
pub(super) const SCOPE_ALL: u8 = SCOPE_BUFFERS | SCOPE_TEXTURES;

pub(super) fn barrier_scope(bits: u8) -> objc2_metal::MTLBarrierScope {
    match bits & SCOPE_ALL {
        SCOPE_BUFFERS => objc2_metal::MTLBarrierScope::Buffers,
        SCOPE_TEXTURES => objc2_metal::MTLBarrierScope::Textures,
        _ => objc2_metal::MTLBarrierScope::Buffers | objc2_metal::MTLBarrierScope::Textures,
    }
}

/// `XH_GPU_COPY_IN_COMPUTE`: small copies between buffers in the open compute pass, and one
/// blit pass for back-to-back copies (`copy_cs.rs`).
#[path = "copy_cs.rs"]
pub(super) mod copy_cs;

/// An encoder that can wait for a fence ([`Run::label`]).
pub(super) trait WaitFence {
    const ENGINE_BIT: u8;
    fn wait_fence(&self, fence: &ProtocolObject<dyn objc2_metal::MTLFence>);
}
impl WaitFence for ProtocolObject<dyn objc2_metal::MTLRenderCommandEncoder> {
    const ENGINE_BIT: u8 = FENCE_RENDER;
    fn wait_fence(&self, fence: &ProtocolObject<dyn objc2_metal::MTLFence>) {
        use objc2_metal::{MTLRenderCommandEncoder as _, MTLRenderStages};
        self.waitForFence_beforeStages(
            fence,
            MTLRenderStages::Vertex
                | MTLRenderStages::Fragment
                | MTLRenderStages::Object
                | MTLRenderStages::Mesh,
        );
    }
}
impl WaitFence for ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder> {
    const ENGINE_BIT: u8 = FENCE_COMPUTE;
    fn wait_fence(&self, fence: &ProtocolObject<dyn objc2_metal::MTLFence>) {
        use objc2_metal::MTLComputeCommandEncoder as _;
        self.waitForFence(fence);
    }
}
impl WaitFence for ProtocolObject<dyn objc2_metal::MTLBlitCommandEncoder> {
    const ENGINE_BIT: u8 = FENCE_BLIT;
    fn wait_fence(&self, fence: &ProtocolObject<dyn objc2_metal::MTLFence>) {
        use objc2_metal::MTLBlitCommandEncoder as _;
        self.waitForFence(fence);
    }
}

/// A whole-view clear held for the next render pass ([`fold_clears`]).
pub(super) struct PendingClear {
    pub(super) target: Target,
    /// None: a colour clear.
    pub(super) depth: Option<(u32, f32, u8)>,
    pub(super) color: [f32; 4],
}

impl PendingClear {
    /// The attachment it is of, as a render pass's key names one
    /// (`draw::Run::pass`), and the view (a clear folds only into a pass
    /// over the same view object).
    pub(super) fn key(&self) -> ((usize, u32, u32, u32), usize) {
        let t = &self.target;
        let plane = if self.depth.is_some() { 0 } else { t.plane };
        (
            (
                std::sync::Arc::as_ptr(&t.texture) as usize,
                t.level,
                t.slice,
                plane,
            ),
            (Retained::as_ptr(&t.view.0) as usize),
        )
    }
}

/// `XH_GPU_FOLD_CLEARS` (on by default; `0`: off): a clear of a whole view is
/// held and becomes the load action of the next render pass over that view (on
/// a tile GPU a clear pass of its own stores the cleared view to memory and the
/// pass after loads it back).
pub(super) fn fold_clears() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_FOLD_CLEARS").map_or(true, |v| v.trim() != "0"))
}

/// A command buffer that was committed, and what it holds.
struct Committed {
    commands: Commands,
    /// Its number among the run command buffers committed ([`in_flight`]).
    serial: u64,
    encoded: Vec<Encoded>,
    alone: Option<String>,
    samples: Option<super::gputime::Samples>,
    /// What its render passes attach (`passdesc`).
    passes: Vec<(u32, String)>,
    /// The frame it was committed in, and that frame's `XH_GPU_ABLATE` class
    /// (`ablate::seq`, `ablate::tag`; for `XH_GPU_CB_UNION`).
    frame: (u32, Option<(u32, u32)>),
}

/// `XH_GPU_FAULT_REPORT=0`: a failed command buffer's report leaves out what
/// went from under it while it ran (on by default: it costs a few counters and
/// rings of 256 entries, filled only when residency or mappings change).
fn fault_report() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_FAULT_REPORT").map_or(true, |v| v.trim() != "0"))
}

/// The run command buffers committed to the GPU and not known finished, in
/// order. What the heap mirrors' residency sets let go of is taken out of
/// them only once every command buffer committed while it was in them has
/// finished ([`in_flight::done_through`]): a set is the queue's, and what
/// it holds when a later command buffer is committed is what is resident
/// for the GPU from then on, the earlier ones still running included.
pub(crate) mod in_flight {
    use super::Commands;
    use std::sync::atomic::{
        AtomicU64, AtomicUsize,
        Ordering::{Acquire, Relaxed, Release},
    };

    struct Entry(u64, Commands, Given);

    /// What a command buffer's passes were given: the Metal objects (by
    /// address) their bindings named, and whether a program in it picks
    /// from a whole heap (it may read anything the heap's set holds).
    #[derive(Default)]
    pub(crate) struct Given {
        keys: super::super::heaps::IdSet,
        whole: bool,
    }

    /// What the passes of the command buffer being encoded now were given
    /// (one for all encoding threads: two runs at once only make it wider).
    static OPEN: std::sync::Mutex<Option<Given>> = std::sync::Mutex::new(None);
    /// Number of command buffers currently created/encoding and not yet committed.
    static OPEN_BUFFERS: AtomicUsize = AtomicUsize::new(0);

    /// Marks that a new command buffer has begun encoding on this queue.
    pub(crate) fn open_begin() {
        OPEN_BUFFERS.fetch_add(1, Release);
    }

    /// Marks that an uncommitted command buffer was discarded (e.g. Run dropped).
    pub(crate) fn open_discard() {
        let _ = OPEN_BUFFERS.fetch_update(Release, Relaxed, |n| Some(n.saturating_sub(1)));
        if OPEN_BUFFERS.load(Acquire) == 0 {
            let _ = OPEN.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }

    /// A pass ended: what it named (`Pass::resident`, `compute_resident`:
    /// object addresses, bit 0 the write flag; bit 63 marks a whole heap
    /// named, bit 62 the null entries).
    pub(crate) fn given(resident: &super::super::heaps::IdSet) {
        if resident.is_empty() {
            return;
        }
        let mut open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        let open = open.get_or_insert_with(Given::default);
        for &k in resident {
            if k & (3 << 62) != 0 {
                open.whole |= k & (1 << 63) != 0;
                continue;
            }
            open.keys.insert(k & !1);
        }
    }

    /// Calls `f` with a test of whether an unfinished command buffer (or
    /// the one being encoded) may read the object at an address, under one
    /// taking of the locks.
    pub(crate) fn with_holder<R>(f: impl FnOnce(&dyn Fn(usize) -> bool) -> R) -> R {
        let mut list = LIST.lock().unwrap_or_else(|e| e.into_inner());
        prune(&mut list);
        let open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        let whole = open.as_ref().is_some_and(|g| g.whole) || list.iter().any(|e| e.2.whole);
        let holds = |key: usize| {
            whole
                || open.as_ref().is_some_and(|g| g.keys.contains(&key))
                || list.iter().any(|e| e.2.keys.contains(&key))
        };
        f(&holds)
    }

    /// Like [`with_holder`], but only checks command buffers numbered at most
    /// `until` (plus `OPEN` only while `SERIAL < until`, before command buffer
    /// `until` has been committed). Once an allocation has left a heap mirror
    /// before command buffer `until` commits, no command buffer started after
    /// `until` can reference it — preventing `OPEN.whole` of later frames from
    /// pinning dead allocations until `defer_frames` forces their removal.
    pub(crate) fn with_holder_through<R>(f: impl FnOnce(&dyn Fn(u64, usize) -> bool) -> R) -> R {
        let mut list = LIST.lock().unwrap_or_else(|e| e.into_inner());
        prune(&mut list);
        let last = SERIAL.load(Relaxed);
        let open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        let holds = |until: u64, key: usize| {
            if until > last
                && open
                    .as_ref()
                    .is_some_and(|g| g.whole || g.keys.contains(&key))
            {
                return true;
            }
            list.iter()
                .any(|e| e.0 <= until && (e.2.whole || e.2.keys.contains(&key)))
        };
        f(&holds)
    }
    // SAFETY: only `status` is asked of them, which any thread may.
    unsafe impl Send for Entry {}

    static LIST: std::sync::Mutex<std::collections::VecDeque<Entry>> =
        std::sync::Mutex::new(std::collections::VecDeque::new());
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    /// The most found unfinished at once.
    static DEEPEST: AtomicU64 = AtomicU64::new(0);

    /// `commands` was committed: its number.
    pub(crate) fn committed(commands: &Commands) -> u64 {
        let mut list = LIST.lock().unwrap_or_else(|e| e.into_inner());
        let serial = SERIAL.fetch_add(1, Relaxed) + 1;
        let _ = OPEN_BUFFERS.fetch_update(Release, Relaxed, |n| Some(n.saturating_sub(1)));
        prune(&mut list);
        let given = OPEN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        list.push_back(Entry(serial, commands.clone(), given));
        DEEPEST.fetch_max(list.len() as u64, Relaxed);
        serial
    }

    /// Lets go of every finished one, wherever it stands: a command buffer
    /// held here holds what it was given, so one slow one at the front must
    /// not keep those behind it (and their memory) alive.
    fn prune(list: &mut std::collections::VecDeque<Entry>) {
        // (With the overlap counters: Metal status asks made here, `in_flight_status_asks`;
        // a list that is longer with more work in flight costs more of them at every
        // commit and residency decision.)
        if super::retire::counters_on() {
            super::C
                .in_flight_status_asks
                .fetch_add(list.len() as u64, Relaxed);
        }
        list.retain(|e| !super::done(objc2_metal::MTLCommandBuffer::status(&*e.1)));
    }

    /// The number of the last command buffer committed so far.
    pub(crate) fn last() -> u64 {
        SERIAL.load(Relaxed)
    }

    /// Every command buffer numbered up to this has finished.
    pub(crate) fn done_through() -> u64 {
        let mut list = LIST.lock().unwrap_or_else(|e| e.into_inner());
        prune(&mut list);
        list.front().map_or(SERIAL.load(Relaxed), |e| e.0 - 1)
    }

    /// The serial that every command buffer currently in flight OR currently
    /// being encoded will have completed by (`last + 1` while a command buffer
    /// is open/encoding, else `last`). Any residency removal or deferred drop
    /// decided now MUST NOT execute until `done_through() >= barrier_serial()`.
    pub(crate) fn barrier_serial() -> u64 {
        let last = SERIAL.load(Relaxed);
        let has_open = OPEN_BUFFERS.load(Acquire) > 0
            || OPEN.lock().unwrap_or_else(|e| e.into_inner()).is_some();
        if has_open { last + 1 } else { last }
    }

    /// Atomic snapshot `(done_through, last, barrier_serial, unfinished)` under
    /// one `LIST` lock acquisition so residency deferral and draining observe
    /// mutually consistent serials.
    pub(crate) fn snapshot() -> (u64, u64, u64, usize) {
        let mut list = LIST.lock().unwrap_or_else(|e| e.into_inner());
        prune(&mut list);
        let last = SERIAL.load(Relaxed);
        let done = list.front().map_or(last, |e| e.0 - 1);
        let unfinished = list.len();
        let has_open = OPEN_BUFFERS.load(Acquire) > 0
            || OPEN.lock().unwrap_or_else(|e| e.into_inner()).is_some();
        let barrier = if has_open { last + 1 } else { last };
        (done, last, barrier, unfinished)
    }

    /// How many are unfinished now (as far as known).
    pub(crate) fn unfinished() -> usize {
        let mut list = LIST.lock().unwrap_or_else(|e| e.into_inner());
        prune(&mut list);
        list.len()
    }

    pub(crate) fn report() -> String {
        let list = LIST.lock().unwrap_or_else(|e| e.into_inner());
        let states: Vec<String> = list
            .iter()
            .take(16)
            .map(|e| {
                format!(
                    "{}:{:?}",
                    e.0,
                    objc2_metal::MTLCommandBuffer::status(&*e.1).0
                )
            })
            .collect();
        format!(
            "in flight now: {} command buffers (deepest so far {}; last committed {}): {}\n",
            list.len(),
            DEEPEST.load(Relaxed),
            SERIAL.load(Relaxed),
            states.join(" ")
        )
    }
}

/// How many calls a command buffer holds before the next pass begins a new
/// one (`XH_GPU_SPLIT=<calls>`; 0: one command buffer a submission). The
/// one before is committed and not waited for: the GPU runs it while the
/// rest of the submission is encoded.
fn split_calls() -> usize {
    static CALLS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CALLS.get_or_init(|| {
        std::env::var("XH_GPU_SPLIT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4096)
    })
}

/// One call encoded into a command buffer.
pub(super) struct Encoded {
    /// The number of the encoder it went into ([`Run::label`]).
    pub(super) encoder: u32,
    /// Its vertex, mesh or compute stage.
    pub(super) shader: std::sync::Arc<super::shader::MetalShader>,
    pub(super) what: &'static str,
    /// Counts as encoded (groups, or vertices and instances), the address
    /// of indirect arguments, and how many records of them ran.
    pub(super) numbers: [u32; 3],
    pub(super) arguments: u64,
    pub(super) records: u32,
    /// The number of the render pass's target layout (`gputime::layout`;
    /// 0: none, or the measuring mode is off).
    pub(super) pass: u32,
    /// An indirect dispatch bounded on the GPU: the shared buffer and
    /// offset of its first bounded record (`indirect::SLOT` bytes each,
    /// three group counts first), read when the command buffer has run
    /// (`XH_GPU_PASS_TIMES`: the groups that really ran, `gputime`).
    pub(super) bound: Option<(Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>, usize)>,
}

impl<'h> Run<'h> {
    pub(super) fn new(host: &'h Host) -> Run<'h> {
        let frame = C.frames.load(std::sync::atomic::Ordering::Relaxed) as u32;
        let (bind_memo, bind_memo_kept_gen) = super::draw::take_bind_memo(frame);
        Run {
            host,
            commands: None,
            committed: Vec::new(),
            residency_sets: Vec::new(),
            clamps: Default::default(),
            at_recording: 0,
            at_op: 0,
            lookahead_recording: std::ptr::null(),
            lookahead_tail: Vec::new(),
            scan_due: true,
            views: Views::default(),
            writes: Vec::new(),
            promises: Vec::new(),
            by_address_writes: false,
            texture_backs: Vec::new(),
            pass: None,
            epoch: next_epoch(),
            frame,
            heaps_synced: Default::default(),
            bind_memo,
            bind_memo_kept_gen,
            direct_encoder: (0, 0),
            bind_view_misses: Vec::with_capacity(64),
            bind_sampler_misses: Vec::with_capacity(16),
            bind_batch_out: Vec::with_capacity(64),
            dirty_depth_twins: Vec::new(),
            bind_null_slot: Default::default(),
            bind_view_address: Default::default(),
            bind_noted: Default::default(),
            heaps_synced_set: Default::default(),
            roots: Default::default(),
            nothing: None,
            scratch: Vec::new(),
            wireframe: super::wire::enabled(),
            compute: None,
            compute_resident: Default::default(),
            compute_concurrent: false,
            compute_dirty_scope: 0,
            compute_set: Default::default(),
            alone: None,
            gpu_writes_pending: behind_pending(),
            jitter: None,
            conservative_msaa: false,
            encoded: Vec::new(),
            encoder_n: 0,
            passes: Vec::new(),
            samples: None,
            pending_clears: Vec::new(),
            fences: [None, None, None, None],
            fence_pending: [0; 4],
            blit: None,
        }
    }
}

/// A run let go with a render or compute pass still open: the pass is
/// ended here, and said. (Metal aborts the process when an encoder is
/// released without `endEncoding`: `[_MTLCommandEncoder dealloc]` from the
/// autorelease pool of `run_parts`, runs sq1 to sq4.) What was encoded into
/// it is never committed: the command buffer goes with the run.
impl Drop for Run<'_> {
    fn drop(&mut self) {
        self.end_copy_blit();
        if self.pass.is_none() && self.compute.is_none() {
            if self.commands.take().is_some() {
                in_flight::open_discard();
            }
            return;
        }
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 16 || n.is_power_of_two() {
            tracing::error!(
                n,
                render = self.pass.is_some(),
                compute = self.compute.is_some(),
                at_op = self.at_op,
                encoded = self.encoded.len(),
                committed = self.committed.len(),
                frame = self.frame,
                thread = ?std::thread::current().name(),
                backtrace = %std::backtrace::Backtrace::force_capture(),
                "a run was let go with a pass still open: ended here (its command buffer is not committed)"
            );
        }
        self.dirty_depth_twins.clear();
        self.end_pass();
        if self.commands.take().is_some() {
            in_flight::open_discard();
        }
    }
}

impl Run<'_> {
    /// The command buffer, for an encoder of its own: the render pass
    /// draws were going into ends.
    fn commands(&mut self) -> Option<&Commands> {
        self.end_pass();
        self.split_if_full();
        self.commands_raw()
    }

    /// A blit pass for the title's copies (`what`: for `gpu-passes.txt`,
    /// `XH_GPU_PASS_TIMES`), after whatever pass was open.
    fn blit_encoder(
        &mut self,
        what: &'static str,
    ) -> Option<Retained<ProtocolObject<dyn objc2_metal::MTLBlitCommandEncoder>>> {
        self.commands()?;
        if super::gputime::pass_times() {
            let host = self.host;
            let descriptor = super::gputime::blit_pass(
                &mut self.samples,
                &host.device,
                self.encoder_n + 1,
                what,
            );
            self.commands_raw()
                .and_then(|c| c.blitCommandEncoderWithDescriptor(&descriptor))
        } else {
            self.commands_raw().and_then(|c| c.blitCommandEncoder())
        }
    }

    /// The command buffer, whatever is open in it.
    pub(super) fn commands_raw(&mut self) -> Option<&Commands> {
        self.end_copy_blit();
        if self.commands.is_none() {
            // (`XH_WATCH_STORES`: before a submission's first command
            // buffer, what changed since the one before had run.)
            if super::watch::on() && self.committed.is_empty() {
                let submission = WATCH_BETWEEN.swap(0, std::sync::atomic::Ordering::Relaxed);
                if submission != 0 {
                    super::watch::check(
                        self.frame,
                        submission,
                        "BETWEEN submissions, the GPU idle",
                        &Vec::new,
                    );
                }
            }
            // (`XH_TRACK_LOADS`: the loaded chunks' heads, before anything of this
            // submission is with the GPU.)
            if self.committed.is_empty() && xenora_host::services::memory::track::on() {
                let frame = self.frame;
                xenora_host::services::memory::track::heads(&|| {
                    format!(
                        "found BEFORE a submission's first command buffer (frame {frame}): changed while the GPU had nothing of ours since the last submission ran"
                    )
                });
            }
            // (With what the GPU says of each encoder, should it fail;
            // `XH_GPU_ENCODER_STATUS=0`: without, and a failed command
            // buffer's report then names no encoder.)
            let descriptor = objc2_metal::MTLCommandBufferDescriptor::new();
            if encoder_status() {
                descriptor.setErrorOptions(
                    objc2_metal::MTLCommandBufferErrorOption::EncoderExecutionStatus,
                );
            }
            self.commands = self.host.queue.commandBufferWithDescriptor(&descriptor);
            add(&C.command_buffers, 1);
            if let Some(commands) = &self.commands {
                in_flight::open_begin();
                for set in &self.residency_sets {
                    commands.useResidencySet(set);
                }
            }
        }
        self.commands.as_ref()
    }

    /// Commits what was encoded so far without waiting for it: the GPU
    /// begins on it while the submission goes on being encoded. What it
    /// reads stays alive until [`Run::flush`] has waited for it.
    pub(super) fn split(&mut self) {
        self.end_pass();
        self.end_copy_blit();
        if let Some(commands) = self.commands.take() {
            super::detile::flush();
            // (Stage 3 of direct bind: the slabs of the buffer views recorded since the
            // last commit are made and put in the arena's set, which is committed next.)
            super::direct::ensure_pending(self.host);
            super::arena::commit_residency();
            super::textures::commit_heap_residency();
            super::heaps::commit_residency();
            // (`XH_GPU_ARENA_CHECK=1`: what this command buffer may read by
            // address with nothing named, against the sets as committed.)
            if super::arena::check_on() {
                super::heaps::check_at_commit(in_flight::last() + 1, u64::from(self.frame));
            }
            commands.commit();
            let serial = in_flight::committed(&commands);
            self.committed.push(Committed {
                commands,
                serial,
                encoded: std::mem::take(&mut self.encoded),
                alone: self.alone.clone(),
                samples: self.samples.take(),
                passes: std::mem::take(&mut self.passes),
                frame: (super::ablate::seq(), super::ablate::tag()),
            });
            self.encoder_n = 0;
            // Consecutive command buffers on the same queue are strictly ordered by Metal.
            self.fence_pending = [0; 4];
            self.cap_in_flight();
        }
    }

    /// Keeps the GPU's queue short (`XH_GPU_IN_FLIGHT=<n>`, default 3; 0:
    /// no cap): with more than that many of this submission's command
    /// buffers committed and unfinished, waits (up to two seconds) for the
    /// oldest. A deep queue of heavy work is what keeps the whole machine's
    /// GPU (the window server's included) busy behind it.
    fn cap_in_flight(&self) {
        static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let most = *MOST.get_or_init(|| {
            std::env::var("XH_GPU_IN_FLIGHT")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(3)
        });
        if most == 0 {
            return;
        }
        let unfinished: Vec<&Committed> = self
            .committed
            .iter()
            .filter(|c| !done(c.commands.status()))
            .collect();
        if unfinished.len() <= most {
            return;
        }
        let oldest = &unfinished[0].commands;
        let started = std::time::Instant::now();
        while !done(oldest.status()) && started.elapsed() < std::time::Duration::from_secs(2) {
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
        add(&C.wait_micros, started.elapsed().as_micros() as u64);
        add(&C.in_flight_waits, 1);
        super::gputime::waited(
            super::gputime::Wait::InFlightCap,
            SETTLER.get(),
            started.elapsed().as_micros() as u64,
            None,
        );
    }

    /// Before a new pass: a command buffer that holds enough goes to the
    /// GPU ([`split_calls`]).
    pub(super) fn split_if_full(&mut self) {
        let most = split_calls();
        let full = if super::gputime::enabled() {
            self.encoder_n != 0
        } else {
            most != 0 && self.encoded.len() >= most
        };
        if full && self.alone.is_none() && self.commands.is_some() {
            add(&C.splits, 1);
            self.split();
        }
    }

    /// `XH_GPU_TEXTURE_BACK`: the textures compute programs were bound to
    /// write are copied into buffers of ours, after everything encoded so far
    /// ([`super::texback`]); [`Run::flush`] lands them in title memory.
    fn record_texture_backs(&mut self) {
        if !super::texback::pending() {
            return;
        }
        let Some(blit) = self.blit_encoder("texture back") else {
            return;
        };
        self.label(&*blit, "blit");
        let host = self.host;
        let backs = super::texback::record(host, &blit);
        self.end_blit(&blit);
        if !backs.is_empty() {
            self.gpu_writes_pending = true;
            self.texture_backs.extend(backs);
        }
    }

    /// Sends what was encoded so far to the GPU and waits for it, and for
    /// everything of this submission committed before it.
    #[track_caller]
    pub(super) fn flush(&mut self) {
        let _g0 = super::g0::scope(super::g0::FLUSH);
        let caller = std::panic::Location::caller();
        self.record_texture_backs();
        self.split();
        // (`XH_GPU_ASYNC`: the submissions before this one have run, and
        // their writes are made, before this one's are waited for.)
        behind_drain();
        let mut committed = std::mem::take(&mut self.committed);
        if let Some(last) = committed.last() {
            SENT_FRAME.fetch_max(u64::from(self.frame), std::sync::atomic::Ordering::Relaxed);
            let started = std::time::Instant::now();
            // Waited for, but not for ever: the title has a watchdog on its
            // render thread (30 s), and a command buffer the GPU does not
            // finish (a translated program that does not end) would have it
            // end the process. Six seconds; after one that did not finish,
            // the next are given one.
            let patience = std::time::Duration::from_secs(if last.alone.is_some() {
                3
            } else if UNFINISHED.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                6
            } else {
                1
            });
            // (The queue runs them in order: the last is done after the
            // others. Most are done within a millisecond: looked at closely
            // for that long, then every tenth of one.)
            while !done(last.commands.status()) && started.elapsed() < patience {
                if started.elapsed() < std::time::Duration::from_micros(1500) {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(100));
                }
            }
            add(&C.wait_micros, started.elapsed().as_micros() as u64);
            if done(last.commands.status()) {
                DONE_FRAME.fetch_max(u64::from(self.frame), std::sync::atomic::Ordering::Relaxed);
            }
            super::gputime::waited(
                super::gputime::Wait::Flush,
                SETTLER.get(),
                started.elapsed().as_micros() as u64,
                Some(caller),
            );
            let mut renew = false;
            for one in &mut committed {
                renew |= self.settle(one, started, patience);
            }
            if renew {
                // A GPU that keeps giving command buffers up stalls the
                // whole machine's display with each: past
                // `XH_GPU_MAX_FAILURES` (default 4; 0: never) the process
                // ends rather than go on.
                static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let most = *MOST.get_or_init(|| {
                    std::env::var("XH_GPU_MAX_FAILURES")
                        .ok()
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(4)
                });
                let failed = FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if most != 0 && failed >= most {
                    tracing::error!(
                        failed,
                        frame = self.frame,
                        "XH_GPU_MAX_FAILURES: the GPU gave up this many command buffers; ending the process before it locks the display"
                    );
                    eprintln!(
                        "[xhost] FATAL: {failed} failed Metal command buffers (XH_GPU_MAX_FAILURES={most}); exiting"
                    );
                    std::process::exit(86);
                }
                // The GPU ignores what this queue submits after a failure:
                // on with a new one.
                let renewed = self.host.queue.renew(&self.host.device);
                static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    tracing::error!(
                        renewed,
                        frame = self.frame,
                        "after a failed command buffer: a new command queue (what the failed one was to draw and write is lost)"
                    );
                }
            }
            if STUCK_NOW.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                later(&mut STUCK.lock().unwrap_or_else(|e| e.into_inner()));
            }
        }
        if xenora_host::services::memory::track::on() {
            static RAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let frame = self.frame;
            xenora_host::services::memory::track::heads(&|| {
                let mut calls: Vec<String> = Vec::new();
                for (b, c) in committed.iter().enumerate() {
                    for e in &c.encoded {
                        calls.push(format!(
                            "{b}:{}:{}:{}",
                            e.encoder,
                            e.what.split(' ').next().unwrap_or(""),
                            e.shader.hash
                        ));
                    }
                }
                let mut names: Vec<&str> =
                    calls.iter().filter_map(|c| c.rsplit(':').next()).collect();
                names.sort_unstable();
                names.dedup();
                format!(
                    "found AFTER submission {n} ran (frame {frame}; {} command buffers, {} calls, {} programs): {}\n[xhost] TRACK HEAD   its calls in order (command buffer:encoder:kind:program): {}",
                    committed.len(),
                    calls.len(),
                    names.len(),
                    names.join(","),
                    calls.join(" "),
                )
            });
        }
        if super::watch::on() {
            static SUBMISSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let programs = || {
                let mut names: Vec<String> = committed
                    .iter()
                    .flat_map(|c| c.encoded.iter())
                    .map(|e| {
                        format!(
                            "{}:{}",
                            e.what.split(' ').next().unwrap_or(""),
                            e.shader.hash
                        )
                    })
                    .collect();
                names.sort_unstable();
                names.dedup();
                names
            };
            let submission = SUBMISSION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            super::watch::check(
                self.frame,
                submission,
                "after the submission ran",
                &programs,
            );
            WATCH_BETWEEN.store(submission + 1, std::sync::atomic::Ordering::Relaxed);
        }
        drop(committed);
        settle_small(self.frame);
        super::dump::settle();
        self.alone = None;
        self.encoded.clear();
        self.passes.clear();
        self.encoder_n = 0;
        self.gpu_writes_pending = false;
        self.scan_due = true;
        self.clamps.finish(self.frame);
        // (As the shadows' write-back below: the GPU is done with them.)
        if !self.texture_backs.is_empty() {
            super::texback::land(std::mem::take(&mut self.texture_backs));
        }
        self.views.finish();
        {
            let mut sets = std::mem::take(&mut self.heaps_synced_set);
            let synced: Vec<_> = self
                .heaps_synced
                .drain()
                .map(|(key, named)| (key, named, sets.remove(&key).flatten()))
                .collect();
            super::draw::keep_syncs(self.frame, synced);
        }
        self.heaps_synced.clear();
        self.heaps_synced_set.clear();
        self.bind_memo.clear();
        self.bind_null_slot.clear();
        self.bind_view_address.clear();
        self.bind_noted.clear();
        self.residency_sets.clear();
        self.roots.clear();
        self.scratch.clear();
        // (A run settled behind the title is at its end: the epoch is the
        // encoding thread's to count.)
        if !SETTLER.get() {
            self.epoch = next_epoch();
        }
    }

    /// What became of one committed command buffer, after the wait: its
    /// times are counted; one the GPU did not finish or gave up is reported
    /// and its programs blamed. True if the GPU gave it up (the queue is to
    /// be renewed).
    fn settle(
        &self,
        one: &mut Committed,
        started: std::time::Instant,
        patience: std::time::Duration,
    ) -> bool {
        let commands = &one.commands;
        let status = commands.status();
        if done(status) {
            // (What the GPU itself took, of the wait.)
            // (A command buffer Metal did not time has a start of 0: its
            // "time" would be the machine's uptime (run gm_conc2's
            // command_buffers_ms of 378,538 a frame). Counted as none.)
            let raw = ((commands.GPUEndTime() - commands.GPUStartTime()).max(0.0) * 1e6) as u64;
            let gpu = if commands.GPUStartTime() > 0.0 {
                raw
            } else {
                0
            };
            add(&C.gpu_micros, gpu);
            add(
                &C.kernel_micros,
                ((commands.kernelEndTime() - commands.kernelStartTime()).max(0.0) * 1e6) as u64,
            );
            super::gputime::command_buffer(gpu, &one.encoded);
            if super::ablate::counting() {
                super::ablate::command_buffer(
                    one.frame.0,
                    one.frame.1,
                    commands.GPUStartTime(),
                    commands.GPUEndTime(),
                );
            }
            if let Some(samples) = one.samples.take() {
                super::gputime::settled(
                    samples,
                    &one.encoded,
                    raw.max(1),
                    (commands.GPUStartTime(), commands.GPUEndTime()),
                    &self.host.device,
                );
            }
        }
        if !done(status) {
            let n = UNFINISHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            add(&C.host_errors, 1);
            if n < 8 {
                tracing::error!(
                    seconds = patience.as_secs(),
                    "a Metal command buffer did not finish in time: the list goes on without it (what it was to write is not there)"
                );
            }
            // What was in it is news only if nothing unfinished is
            // ahead of it on the GPU: behind such a one everything
            // waits, whatever it holds.
            let ahead = {
                let mut stuck = STUCK.lock().unwrap_or_else(|e| e.into_inner());
                later(&mut stuck);
                let ahead = !stuck.is_empty();
                stuck.push(Stuck(commands.clone(), n, started));
                STUCK_NOW.store(stuck.len() as u64, std::sync::atomic::Ordering::Relaxed);
                ahead
            };
            self.report_unfinished(n, ahead, &one.encoded);
            if !ahead {
                let programs: Vec<String> = one
                    .encoded
                    .iter()
                    .map(|e| e.shader.hash.clone())
                    .collect::<std::collections::HashSet<_>>()
                    .into_iter()
                    .collect();
                super::blame::unfinished(&programs, one.alone.as_deref());
            }
            return false;
        }
        if let Some(hash) = &one.alone
            && status == MTLCommandBufferStatus::Completed
        {
            super::blame::finished_alone(hash);
        }
        if status == MTLCommandBufferStatus::Completed {
            return false;
        }
        // The programs of the encoder the GPU was in are suspects from now
        // on (`blame`): each runs in a command buffer of its own, and the
        // one that fails there is named.
        let ignored = commands.error().is_some_and(|e| e.code() == 4);
        let faulted = self.report_failed(commands, one.serial, &one.encoded, &one.passes);
        if !ignored {
            let programs: Vec<String> = one
                .encoded
                .iter()
                .filter(|e| faulted.is_empty() || faulted.contains(&e.encoder))
                .map(|e| e.shader.hash.clone())
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .collect();
            super::blame::unfinished(&programs, one.alone.as_deref());
            super::blame::trace_next(&programs);
        }
        let n = C
            .host_errors
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 16 {
            tracing::warn!(error = ?commands.error().map(|e| e.localizedDescription().to_string()), ignored, "a Metal command buffer failed");
        }
        true
    }

    pub(super) fn any_fence_pending(&self) -> bool {
        self.fence_pending != [0; 4]
    }

    pub(super) fn ensure_engine_fence(
        &mut self,
        engine: usize,
    ) -> Option<Retained<ProtocolObject<dyn objc2_metal::MTLFence>>> {
        if self.fences[engine].is_none() {
            self.fences[engine] = self.host.device.newFence();
        }
        self.fences[engine].clone()
    }

    pub(super) fn signal_engine_fence(
        &mut self,
        engine: usize,
    ) -> Option<Retained<ProtocolObject<dyn objc2_metal::MTLFence>>> {
        let fence = self.ensure_engine_fence(engine)?;
        self.fence_pending[engine] = FENCE_ALL;
        Some(fence)
    }

    pub(super) fn take_pending_fences(
        &mut self,
        mask: u8,
    ) -> Vec<Retained<ProtocolObject<dyn objc2_metal::MTLFence>>> {
        let mut out = Vec::new();
        for i in 0..4 {
            if (self.fence_pending[i] & mask) != 0 {
                if let Some(fence) = &self.fences[i] {
                    out.push(fence.clone());
                }
                self.fence_pending[i] &= !mask;
            }
        }
        out
    }

    pub(super) fn end_blit(&mut self, blit: &ProtocolObject<dyn MTLBlitCommandEncoder>) {
        if super::untracked_buffers()
            && let Some(fence) = self.signal_engine_fence(ENG_BLIT)
        {
            blit.updateFence(&fence);
        }
        blit.endEncoding();
    }

    /// Numbers and labels an encoder of the command buffer.
    /// (`XH_GPU_LABELS=0`: numbered only, the label left out: a string
    /// made and given to Metal per encoder. `report_failed` finds encoders
    /// by these labels: with them off it names no encoder of a failed
    /// command buffer, and `blame` learns no faulted program from it. For
    /// measuring, and for runs that do not fault.)
    pub(super) fn label<E: MTLCommandEncoder + objc2::Message + WaitFence>(
        &mut self,
        encoder: &E,
        kind: &str,
    ) {
        self.encoder_n += 1;
        for i in 0..4 {
            if (self.fence_pending[i] & E::ENGINE_BIT) != 0 {
                if let Some(fence) = &self.fences[i] {
                    encoder.wait_fence(fence);
                }
                self.fence_pending[i] &= !E::ENGINE_BIT;
            }
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| std::env::var("XH_GPU_LABELS").map_or(true, |v| v.trim() != "0")) {
            encoder.setLabel(Some(&objc2_foundation::NSString::from_str(&format!(
                "{kind} {}",
                self.encoder_n
            ))));
        }
    }

    /// A command buffer the GPU gave up: what it says of each encoder
    /// (completed, the one it was in, those after it), and the calls of the
    /// encoders it did not complete, to `gpu-failed-<n>.txt` in the state
    /// directory. A command buffer ignored because of an earlier failure
    /// is only counted.
    fn report_failed(
        &self,
        commands: &Commands,
        serial: u64,
        encoded: &[Encoded],
        passes: &[(u32, String)],
    ) -> std::collections::HashSet<u32> {
        use objc2_metal::MTLCommandBufferEncoderInfo;
        use std::fmt::Write;
        static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static IGNORED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Some(error) = commands.error() else {
            return Default::default();
        };
        // (kIOGPUCommandBufferCallbackErrorSubmissionsIgnored.)
        if error.code() == 4 {
            let n = IGNORED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::error!(
                    n,
                    frame = self.frame,
                    "the GPU ignored a command buffer because one before it failed: it has not run"
                );
            }
            return Default::default();
        }
        let n = FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut text = format!(
            "command buffer failed: {} (code {}), frame {}, {} calls, GPU time {:.3} s\n",
            error.localizedDescription(),
            error.code(),
            self.frame,
            encoded.len(),
            commands.GPUEndTime() - commands.GPUStartTime()
        );
        let mut unfinished = std::collections::HashSet::new();
        // SAFETY: the key is a static of the framework's.
        let infos = error
            .userInfo()
            .objectForKey(unsafe { objc2_metal::MTLCommandBufferEncoderInfoErrorKey });
        if let Some(infos) = infos {
            // SAFETY: under this key lies an array of encoder infos.
            let infos: Retained<
                objc2_foundation::NSArray<
                    ProtocolObject<dyn objc2_metal::MTLCommandBufferEncoderInfo>,
                >,
            > = unsafe { Retained::cast_unchecked(infos) };
            for info in infos.iter() {
                let state = match info.errorState() {
                    objc2_metal::MTLCommandEncoderErrorState::Completed => "completed",
                    objc2_metal::MTLCommandEncoderErrorState::Affected => "affected",
                    objc2_metal::MTLCommandEncoderErrorState::Pending => "pending",
                    objc2_metal::MTLCommandEncoderErrorState::Faulted => "FAULTED",
                    _ => "unknown",
                };
                // (The binding's `label()` panics on nil, and an encoder of
                // a failed buffer can have none: that took the process down
                // right after a GPU fault it would have survived, run f1.)
                // SAFETY: `label` of an encoder info: an NSString or nil.
                let label: Option<Retained<objc2_foundation::NSString>> =
                    unsafe { objc2::msg_send![&*info, label] };
                let label = label.map(|l| l.to_string()).unwrap_or_default();
                let _ = writeln!(text, "encoder {label:14} {state}");
                if state != "completed"
                    && let Some(number) =
                        label.rsplit(' ').next().and_then(|n| n.parse::<u32>().ok())
                {
                    unfinished.insert((number, state));
                }
            }
        }
        for (i, e) in encoded.iter().enumerate() {
            let state = unfinished
                .iter()
                .find(|(number, _)| *number == e.encoder)
                .map(|(_, state)| *state);
            if let Some(state) = state.filter(|s| *s != "pending" || n == 0) {
                let _ = writeln!(
                    text,
                    "{i:5} encoder {:4} {state:9} {:28} {} {:?} arguments {:#x} records {}",
                    e.encoder, e.what, e.shader.hash, e.numbers, e.arguments, e.records
                );
            }
        }
        // What the passes it did not finish draw into, and the device's memory.
        for (number, attached) in passes {
            if unfinished.iter().any(|(n, _)| n == number) {
                let _ = write!(text, "render pass of encoder {number}:\n{attached}");
            }
        }
        text.push_str(&super::passdesc::memory(&self.host.device));
        // What could have gone from under it while it ran: residency
        // removals, released buffers, replaced mappings (`XH_GPU_FAULT_REPORT=0`: left out).
        if fault_report() {
            text.push_str(&super::heaps::residency_report(serial));
            text.push_str(&super::arena::check_report(serial));
            text.push_str(&super::heaps::orphan_texture_ids_report(self.host));
            text.push_str(&super::heaps::watch_bind_report(serial));
            text.push_str(&super::textures::purge_report());
            text.push_str(&super::buffers::replaced_report());
            text.push_str(&in_flight::report());
        }
        if n < 16 && !cfg!(test) {
            let path = xenora_host::paths::state_dir().join(format!("gpu-failed-{n}.txt"));
            let _ = std::fs::write(&path, &text);
            tracing::error!(path = %path.display(), first = %text.lines().next().unwrap_or(""), "a Metal command buffer failed: what the GPU says of its encoders, and the calls of those it did not complete");
        }
        unfinished
            .iter()
            .filter(|(_, state)| *state == "FAULTED")
            .map(|(number, _)| *number)
            .collect()
    }

    /// Writes what the unfinished command buffer held, call by call, to
    /// `gpu-unfinished-<n>.txt` in the state directory.
    fn report_unfinished(&self, n: u64, ahead: bool, encoded: &[Encoded]) {
        use std::fmt::Write;
        if n >= 8 || cfg!(test) {
            return;
        }
        let mut text = format!(
            "command buffer not finished in time (number {n} of the run, frame {}, {} calls; an unfinished one ahead of it: {ahead})\n",
            self.frame,
            encoded.len()
        );
        for (i, e) in encoded.iter().enumerate() {
            let _ = writeln!(
                text,
                "{i:5} {:28} {} {:?} arguments {:#x} records {}",
                e.what, e.shader.hash, e.numbers, e.arguments, e.records
            );
        }
        let path = xenora_host::paths::state_dir().join(format!("gpu-unfinished-{n}.txt"));
        let _ = std::fs::write(&path, text);
        tracing::error!(path = %path.display(), calls = encoded.len(), "what the unfinished command buffer held");
    }

    /// A whole-view colour clear: held for the next render pass
    /// ([`fold_clears`]), else a pass of its own.
    fn clear_color(&mut self, target: &Target, color: [f32; 4]) {
        if fold_clears() {
            let one = PendingClear {
                target: target.clone(),
                depth: None,
                color,
            };
            let key = one.key();
            self.pending_clears
                .retain(|p| p.depth.is_some() || p.key() != key);
            self.pending_clears.push(one);
            add(&C.clears_color, 1);
            return;
        }
        self.clear_color_now(target, color);
    }

    /// A render pass that clears and stores, and draws nothing.
    fn clear_color_now(&mut self, target: &Target, color: [f32; 4]) {
        // (A one-dimensional texture, which Metal cannot render into: a
        // kernel writes the value, `standin::clear_1d`.)
        if matches!(
            target.view.textureType(),
            objc2_metal::MTLTextureType::Type1D | objc2_metal::MTLTextureType::Type1DArray
        ) {
            self.end_pass();
            let host = self.host;
            let done = self
                .commands_raw()
                .is_some_and(|c| super::standin::clear_1d(host, c, &target.view, color));
            if done {
                target.texture.host_wrote();
                add(&C.clears_color, 1);
            } else {
                stats::unsupported(
                    "a clear of a 1D texture in a format the host's kernel does not write",
                );
            }
            return;
        }
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: attachment 0 exists.
        let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setTexture(Some(&target.view));
        attachment.setLevel(target.level as usize);
        attachment.setSlice(target.slice as usize);
        attachment.setDepthPlane(target.plane as usize);
        attachment.setLoadAction(MTLLoadAction::Clear);
        attachment.setStoreAction(MTLStoreAction::Store);
        attachment.setClearColor(MTLClearColor {
            red: f64::from(color[0]),
            green: f64::from(color[1]),
            blue: f64::from(color[2]),
            alpha: f64::from(color[3]),
        });
        self.empty_pass(&pass, super::gputime::Kind::Clear);
        target.texture.host_wrote();
        if !fold_clears() {
            add(&C.clears_color, 1);
        }
    }

    fn clear_depth(&mut self, target: &Target, flags: u32, depth: f32, stencil: u8) {
        // (A twinned depth target gets its plane drawn before its pass:
        // its clear stays a pass of its own.)
        if fold_clears() && target.texture.twin.is_none() {
            let one = PendingClear {
                target: target.clone(),
                depth: Some((flags, depth, stencil)),
                color: [0.0; 4],
            };
            let key = one.key();
            // (A later clear of the same view: of what both clear, the
            // later's values; what only the earlier clears, kept.)
            if let Some(at) = self
                .pending_clears
                .iter()
                .position(|p| p.depth.is_some() && p.key() == key)
            {
                let (old, ..) = self.pending_clears.remove(at).depth.unwrap_or_default();
                if old & !flags != 0 {
                    // Different parts cleared to different values: the
                    // earlier is encoded now (then the later is held).
                    let earlier = PendingClear {
                        target: target.clone(),
                        depth: Some((old, depth, stencil)),
                        color: [0.0; 4],
                    };
                    self.pending_clears.insert(at, earlier);
                    self.flush_clears();
                }
            }
            self.pending_clears.push(one);
            add(&C.clears_depth, 1);
            return;
        }
        self.clear_depth_now(target, flags, depth, stencil);
    }

    /// The title's barrier: in a concurrent compute pass, the dispatches
    /// after it wait for the writes of those before it. Inside a merged render
    /// pass that bound writable UAVs, ends the pass so subsequent draws observe
    /// coherent UAV writes (Apple Silicon TBDR forbids Fragment->Vertex
    /// intra-pass memory barriers).
    pub(super) fn barrier(&mut self) {
        if (self.compute_concurrent || super::untracked_buffers())
            && self.compute_dirty_scope != 0
            && let Some(encoder) = &self.compute
        {
            use objc2_metal::MTLComputeCommandEncoder as _;
            encoder.memoryBarrierWithScope(barrier_scope(self.compute_dirty_scope));
            add(&C.concurrent_barriers, 1);
            self.compute_dirty_scope = 0;
        }
        if self.pass.as_ref().is_some_and(|p| {
            p.resident
                .iter()
                .any(|&k| (k & (3 << 62)) == 0 && (k & 1) != 0)
        }) {
            self.end_pass();
        }
    }

    /// Encodes the held clears, each a pass of its own, in order.
    pub(super) fn flush_clears(&mut self) {
        for one in std::mem::take(&mut self.pending_clears) {
            match one.depth {
                None => self.clear_color_now(&one.target, one.color),
                Some((flags, depth, stencil)) => {
                    self.clear_depth_now(&one.target, flags, depth, stencil)
                }
            }
        }
    }

    fn clear_depth_now(&mut self, target: &Target, flags: u32, depth: f32, stencil: u8) {
        let pass = MTLRenderPassDescriptor::new();
        let has_stencil = target.texture.format.class == Class::DepthStencil;
        let action = |cleared: bool| {
            if cleared {
                MTLLoadAction::Clear
            } else {
                MTLLoadAction::Load
            }
        };
        let attachment = pass.depthAttachment();
        attachment.setTexture(Some(&target.view));
        attachment.setLevel(target.level as usize);
        attachment.setSlice(target.slice as usize);
        attachment.setLoadAction(action(flags & 1 != 0));
        attachment.setStoreAction(MTLStoreAction::Store);
        attachment.setClearDepth(f64::from(depth));
        if has_stencil {
            let attachment = pass.stencilAttachment();
            attachment.setTexture(Some(&target.view));
            attachment.setLevel(target.level as usize);
            attachment.setSlice(target.slice as usize);
            attachment.setLoadAction(action(flags & 2 != 0));
            attachment.setStoreAction(MTLStoreAction::Store);
            attachment.setClearStencil(u32::from(stencil));
        }
        self.empty_pass(&pass, super::gputime::Kind::Clear);
        target.texture.host_wrote();
        target.texture.mark_depth_ahead();
        if !fold_clears() || target.texture.twin.is_some() {
            add(&C.clears_depth, 1);
        }
    }

    /// A clear of rectangles of a view: scissored draws of the backend's
    /// own clear shaders (`clear`). `depth`: flags, depth and stencil of a
    /// depth clear; none: a colour clear to `color`.
    fn clear_rects(
        &mut self,
        target: &Target,
        color: [f32; 4],
        depth: Option<(u32, f32, u8)>,
        rects: &[Rect],
    ) {
        let host = self.host;
        let done = self.commands().is_some_and(|commands| match depth {
            Some((flags, depth, stencil)) => {
                clear::depth(host, commands, target, flags, depth, stencil, rects)
            }
            None => clear::color(host, commands, target, color, rects),
        });
        if !done {
            add(&C.clears_of_rects_not_run, 1);
            return stats::unsupported("a clear of rectangles the clear pass has no pipeline for");
        }
        target.texture.host_wrote();
        if depth.is_some() {
            target.texture.mark_depth_ahead();
        }
        add(&C.passes, 1);
        add(&C.clears_of_rects, 1);
        add(
            if depth.is_some() {
                &C.clears_depth
            } else {
                &C.clears_color
            },
            1,
        );
    }

    fn empty_pass(&mut self, pass: &MTLRenderPassDescriptor, kind: super::gputime::Kind) {
        self.end_pass();
        self.split_if_full();
        let device = &self.host.device;
        super::gputime::render_pass(
            &mut self.samples,
            device,
            self.encoder_n + 1,
            kind,
            String::new(),
            0,
            pass,
        );
        self.passes.push((
            self.encoder_n + 1,
            super::passdesc::describe(pass, self.frame),
        ));
        if let Some(encoder) = self
            .commands()
            .and_then(|c| c.renderCommandEncoderWithDescriptor(pass))
        {
            self.label(&*encoder, "clear");
            encoder.endEncoding();
            add(&C.passes, 1);
        }
    }

    /// Title memory to title memory, in order with what the list encoded
    /// before it: a copy on the GPU between the buffers over the two
    /// ranges, where Metal can make it (both wrapped in place, dword
    /// offsets and length, not overlapping in one buffer); else what was
    /// encoded runs first and the bytes are copied on the CPU's side.
    fn copy_memory(&mut self, dst: usize, src: usize, len: usize) {
        add(&C.copies_memory, 1);
        add(&C.copies_memory_bytes, len as u64);
        if len == 0 {
            return;
        }
        // (`XH_GPU_DUMP`: in the frame's order with its draws and dispatches.)
        if super::dump::active(self.frame) {
            // (Small ones too, and each remembered by destination: an indirect
            // dispatch's arguments are often a 12-byte copy, `copied_to`.)
            super::dump::ordered(format!("copy {src:x} -> {dst:x} len {len:x}"));
            COPIED_TO
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(dst, (src, len, self.frame));
        }
        // `XH_GPU_SMALL_COPIES=log|zero` (an audit of what the title's CPU
        // reads back in small pieces: counters and the like): copies of at
        // most 16 bytes are noted and their values logged when the
        // submission has run; `zero`: the copy is not made and the
        // destination is zeroed instead.
        if len <= 16 && small_copies() != 0 {
            SMALL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((dst, src, len));
            if small_copies() == 2 {
                return;
            }
        }
        if super::flow::on() {
            super::flow::copy(
                &super::flow::memory(src as u64),
                &super::flow::memory(dst as u64),
            );
        }
        if super::indirect::mode() != super::indirect::Mode::Cpu
            && self.copy_memory_on_gpu(dst, src, len)
        {
            add(&C.copies_memory_on_gpu, 1);
            self.gpu_writes_pending = true;
            return;
        }
        self.flush();
        // Through the kernel both ways: neither range is known to be there.
        let mut bytes = vec![0u8; len];
        if !crate::null::read_into(src as *const u8, &mut bytes)
            || !crate::null::write_from(dst as *mut u8, &bytes)
        {
            add(&C.copies_memory_failed, 1);
        }
    }

    fn copy_memory_on_gpu(&mut self, dst: usize, src: usize, len: usize) -> bool {
        // (Nothing to keep in order with: the CPU's copy is as good.)
        if !self.gpu_writes_pending && self.commands.is_none() && self.committed.is_empty() {
            return false;
        }
        if len > 64 << 20 {
            return false;
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("XH_GPU_COPY_MEMORY").map_or(true, |v| v != "cpu")) {
            return false;
        }
        let overlapping = src < dst + len && dst < src + len;
        if overlapping && len > 16 << 20 {
            return false;
        }
        let host = self.host;
        let (Some(from), Some(to)) = (
            self.views.of(host, src, len, false),
            self.views.of(host, dst, len, true),
        ) else {
            return false;
        };
        if from.copy || to.copy {
            return false;
        }
        let bounce = if overlapping {
            let Some(buf) = host
                .device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModePrivate)
            else {
                return false;
            };
            Some(super::Shared(buf))
        } else {
            None
        };
        super::buffers::note_writable(dst, len, "copy between buffers", self.frame);
        if self.copy_in_compute(&from, &to, len, overlapping) {
            return true;
        }
        let Some(blit) = self.copy_blit() else {
            return false;
        };
        if let Some(tmp) = bounce {
            // SAFETY: overlapping ranges copied via a private bounce buffer so
            // `src` and `dst` are never read/written simultaneously on the GPU.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &from.buffer,
                    from.offset,
                    &*tmp,
                    0,
                    len,
                );
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &*tmp, 0, &to.buffer, to.offset, len,
                );
            }
            self.scratch.push(tmp);
        } else {
            // SAFETY: both ranges lie inside their buffers (the views hold
            // `len` bytes from their offsets) and do not overlap; macOS Metal
            // supports 1-byte alignment for `copyFromBuffer`.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &from.buffer,
                    from.offset,
                    &to.buffer,
                    to.offset,
                    len,
                )
            };
        }
        self.copy_blit_done(blit);
        true
    }

    fn copy_texture(&mut self, copy: &TextureCopy) {
        let host = self.host;
        match (&copy.dst, &copy.src) {
            (
                CopyEnd::Texture {
                    texture: to,
                    subresource: to_sub,
                },
                CopyEnd::Texture {
                    texture: from,
                    subresource: from_sub,
                },
            ) => {
                let (to_level, to_slice) = match subresource(to, *to_sub) {
                    Subresource::Host(l, s) => (l, s),
                    Subresource::Skipped => {
                        // A GPU-baked mip above `XH_GPU_TEXTURE_MAX` is omitted on the host,
                        // but still marks the destination as host-written so CPU detile/LRU
                        // does not overwrite or evict the lower mips that do land.
                        to.host_wrote();
                        return;
                    }
                    Subresource::Invalid => {
                        return stats::unsupported(
                            "a texture copy naming a subresource the texture does not have",
                        );
                    }
                };
                let (from_level, from_slice) = match subresource(from, *from_sub) {
                    Subresource::Host(l, s) => (l, s),
                    Subresource::Skipped => return,
                    Subresource::Invalid => {
                        return stats::unsupported(
                            "a texture copy naming a subresource the texture does not have",
                        );
                    }
                };
                if from.samples != to.samples {
                    return not_run("a texture copy between different sample counts");
                }
                if from.stale() {
                    let _ = from.upload();
                }
                // Metal copies between textures of one format; a typeless
                // family's members are views of each other; other formats
                // of one element size go through a buffer.
                let Some(source) = same_format(from, to) else {
                    return self.copy_elements(
                        copy,
                        from,
                        (from_level, from_slice),
                        to,
                        (to_level, to_slice),
                    );
                };
                let (w, h, d) = from.level_size(from_level);
                let (origin, size) = region(copy.source_box, (w, h, d));
                if !fits(
                    to,
                    to_level,
                    copy.at,
                    size,
                    from.format.class == Class::Block,
                ) {
                    return not_run("a texture copy that does not fit its destination");
                }
                let Some(blit) = self.blit_encoder("texture copy") else {
                    return;
                };
                self.label(&*blit, "blit");
                // SAFETY: both regions were checked against their levels.
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        &source,
                        from_slice as usize,
                        from_level as usize,
                        origin,
                        size,
                        &to.texture(),
                        to_slice as usize,
                        to_level as usize,
                        MTLOrigin { x: copy.at[0] as usize, y: copy.at[1] as usize, z: copy.at[2] as usize },
                    );
                }
                self.end_blit(&blit);
                to.host_wrote();
                to.mark_depth_ahead();
                add(&C.copies_texture_to_texture, 1);
                if super::flow::on() {
                    super::flow::copy(&super::flow::texture(from), &super::flow::texture(to));
                }
            }
            (
                CopyEnd::Texture {
                    texture: to,
                    subresource: to_sub,
                },
                CopyEnd::Memory {
                    address,
                    format,
                    width,
                    height,
                    depth,
                    row_pitch,
                },
            ) => {
                let (level, slice) = match subresource(to, *to_sub) {
                    Subresource::Host(l, s) => (l, s),
                    Subresource::Skipped => {
                        to.host_wrote();
                        return;
                    }
                    Subresource::Invalid => {
                        return stats::unsupported(
                            "a texture copy naming a subresource the texture does not have",
                        );
                    }
                };
                let Some((rows, bytes, element)) =
                    linear_rows(*format, *width, *height, *depth, *row_pitch)
                else {
                    return not_run("a copy from memory in a format without a size");
                };
                if !matches!(to.format.class, Class::Color | Class::Block) || !to.format.exact {
                    return not_run(
                        "a copy from memory into a texture stored differently on the host",
                    );
                }
                let (_, size) = region(None, (*width, *height, *depth));
                if !fits(to, level, copy.at, size, to.format.class == Class::Block) {
                    return not_run("a copy from memory that does not fit its destination");
                }
                let Some(view) = self.views.of(host, *address, bytes, false) else {
                    return not_run("a copy from memory that is not there");
                };
                if view.offset % element != 0 {
                    return not_run("a copy from memory at an address Metal cannot start a row at");
                }
                let Some(blit) = self.blit_encoder("texture copy") else {
                    return;
                };
                self.label(&*blit, "blit");
                // SAFETY: the view holds `bytes` from its offset, which is
                // `rows` rows of `row_pitch` per depth slice.
                unsafe {
                    blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        &view.buffer,
                        view.offset,
                        *row_pitch as usize,
                        *row_pitch as usize * rows,
                        size,
                        &to.texture(),
                        slice as usize,
                        level as usize,
                        MTLOrigin { x: copy.at[0] as usize, y: copy.at[1] as usize, z: copy.at[2] as usize },
                    );
                }
                self.end_blit(&blit);
                to.host_wrote();
                add(&C.copies_memory_to_texture, 1);
                if super::flow::on() {
                    super::flow::copy(
                        &super::flow::memory(*address as u64),
                        &super::flow::texture(to),
                    );
                }
            }
            (
                CopyEnd::Memory {
                    address,
                    format,
                    width,
                    height,
                    depth,
                    row_pitch,
                },
                CopyEnd::Texture {
                    texture: from,
                    subresource: from_sub,
                },
            ) => {
                let (level, slice) = match subresource(from, *from_sub) {
                    Subresource::Host(l, s) => (l, s),
                    Subresource::Skipped => return,
                    Subresource::Invalid => {
                        return stats::unsupported(
                            "a texture copy naming a subresource the texture does not have",
                        );
                    }
                };
                let (origin, size) = region(copy.source_box, from.level_size(level));
                let block = if from.format.class == Class::Block {
                    4
                } else {
                    1
                };
                let Some((element, _)) = crate::resource::element(*format) else {
                    return not_run("a read back in a format without a size");
                };
                // The destination's rows are the footprint's; the copy is
                // as large as the source region.
                let rows = size.height.div_ceil(block);
                let row = size.width.div_ceil(block) * element as usize;
                if *row_pitch as usize % element as usize != 0
                    || (*row_pitch as usize) < row
                    || size.width > *width as usize
                    || size.height > *height as usize
                    || size.depth > *depth as usize
                {
                    return not_run("a read back whose rows do not fit the footprint");
                }
                let image = *row_pitch as usize * rows;
                let bytes = image * (size.depth - 1) + *row_pitch as usize * (rows - 1) + row;
                let options = match from.format.class {
                    Class::Depth | Class::DepthStencil if !from.format.exact => {
                        return not_run(
                            "a read back of a depth buffer stored differently on the host",
                        );
                    }
                    Class::DepthStencil => MTLBlitOption::DepthFromDepthStencil,
                    _ => MTLBlitOption::None,
                };
                // What Metal writes a row of: the host texture's elements.
                // They must be the footprint's, or rows run past what the
                // title gave them (and the last past the footprint).
                let host_element = match from.format.class {
                    Class::DepthStencil => Some(4),
                    Class::Depth => crate::resource::element(from.dxgi).map(|(e, _)| e),
                    _ => format::texel_bytes(from.format.metal),
                };
                if host_element != Some(element) {
                    return not_run(
                        "a read back of a texture whose elements are of another size on the host",
                    );
                }
                if copy.at[0] as usize + size.width > *width as usize
                    || copy.at[1] as usize + size.height > *height as usize
                    || copy.at[2] != 0 && copy.at[2] as usize + size.depth > *depth as usize
                {
                    return not_run("a read back that does not fit its footprint where it is put");
                }
                if from.stale() {
                    let _ = from.upload();
                }
                // Where in the footprint the copy lands.
                let at = *address
                    + copy.at[1] as usize / block * *row_pitch as usize
                    + copy.at[0] as usize / block * element as usize;
                {
                    // The distinct read backs of the run, each said once.
                    static SAID: std::sync::Mutex<
                        Option<std::collections::HashSet<(u32, u32, usize, usize, u32)>>,
                    > = std::sync::Mutex::new(None);
                    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                    let said = said.get_or_insert_with(Default::default);
                    if said.len() < 64
                        && said.insert((*format, from.dxgi, size.width, size.height, *row_pitch))
                    {
                        tracing::info!(
                            to = format_args!("{at:#x}"),
                            bytes,
                            footprint = format::name(*format),
                            texture = format::name(from.dxgi),
                            host_format = ?from.format.metal,
                            exact = from.format.exact,
                            size = ?(size.width, size.height, size.depth),
                            put_at = ?copy.at,
                            row_pitch,
                            buffer_end = format_args!("{:#x}", super::textures::buffer_end(at).unwrap_or(0)),
                            frame = self.frame,
                            "a read back of a texture into title memory (first of its shape)"
                        );
                    }
                }
                let Some(view) = self.views.of(host, at, bytes, true) else {
                    return not_run("a read back into memory that is not there");
                };
                super::buffers::note_writable(at, bytes, "read back", self.frame);
                if view.offset % element as usize != 0 {
                    return not_run("a read back to an address Metal cannot start a row at");
                }
                let Some(blit) = self.blit_encoder("texture copy") else {
                    return;
                };
                self.label(&*blit, "blit");
                // SAFETY: the region was clamped to the level, and the view
                // holds the rows written.
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                        &from.texture(),
                        slice as usize,
                        level as usize,
                        origin,
                        size,
                        &view.buffer,
                        view.offset,
                        *row_pitch as usize,
                        image,
                        options,
                    );
                }
                self.end_blit(&blit);
                self.gpu_writes_pending = true;
                add(&C.copies_texture_to_memory, 1);
                if super::flow::on() {
                    super::flow::copy(&super::flow::texture(from), &super::flow::cpu());
                }
            }
            (CopyEnd::Memory { .. }, CopyEnd::Memory { .. }) => {
                stats::unsupported("a texture copy between two buffers")
            }
        }
    }

    /// A copy between textures of different formats whose elements are the
    /// same size: D3D12 copies the bytes, element for element (a texel of
    /// `R32G32B32A32_UINT` becomes a block of BC3: how titles fill
    /// block-compressed textures on the GPU). Metal copies textures of one
    /// format only, so the elements go out to a buffer and in again.
    fn copy_elements(
        &mut self,
        copy: &TextureCopy,
        from: &HostTexture,
        (from_level, from_slice): (u32, u32),
        to: &HostTexture,
        (to_level, to_slice): (u32, u32),
    ) {
        let plain = |t: &HostTexture| {
            matches!(t.format.class, Class::Color | Class::Block) && t.format.exact
        };
        let (Some(bytes), true) = (
            format::texel_bytes(from.format.metal),
            format::texel_bytes(from.format.metal) == format::texel_bytes(to.format.metal),
        ) else {
            return not_run("a texture copy between formats of different element sizes");
        };
        if !plain(from) || !plain(to) {
            return not_run("a texture copy between formats stored differently on the host");
        }
        let bytes = bytes as usize;
        let block = |t: &HostTexture| {
            if t.format.class == Class::Block {
                4usize
            } else {
                1
            }
        };
        let (origin, size) = region(copy.source_box, from.level_size(from_level));
        if size.depth != 1
            || origin.x % block(from) != 0
            || origin.y % block(from) != 0
            || copy.at[0] as usize % block(to) != 0
            || copy.at[1] as usize % block(to) != 0
        {
            return not_run(
                "a texture copy between formats that is not of whole elements of one slice",
            );
        }
        // Elements copied, and the texels they are in the destination (the
        // last block of a level may overhang its texels).
        let (across, down) = (
            size.width.div_ceil(block(from)),
            size.height.div_ceil(block(from)),
        );
        let (w, h, _) = to.level_size(to_level);
        let (x, y) = (copy.at[0] as usize, copy.at[1] as usize);
        if across == 0
            || down == 0
            || x + (across - 1) * block(to) >= w as usize
            || y + (down - 1) * block(to) >= h as usize
            || copy.at[2] != 0
        {
            return not_run("a texture copy that does not fit its destination");
        }
        let texels = MTLSize {
            width: (across * block(to)).min(w as usize - x),
            height: (down * block(to)).min(h as usize - y),
            depth: 1,
        };
        let (row, image) = (across * bytes, across * bytes * down);
        let Some(staging) = self
            .host
            .device
            .newBufferWithLength_options(image, MTLResourceOptions::StorageModePrivate)
        else {
            return;
        };
        let Some(blit) = self.blit_encoder("texture element copy") else {
            return;
        };
        self.label(&*blit, "blit");
        // SAFETY: the source region was clamped to its level, the buffer
        // holds its elements, and the destination region was checked.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &from.texture(),
                from_slice as usize,
                from_level as usize,
                origin,
                size,
                &staging,
                0,
                row,
                image,
            );
            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &staging,
                0,
                row,
                image,
                texels,
                &to.texture(),
                to_slice as usize,
                to_level as usize,
                MTLOrigin { x, y, z: 0 },
            );
        }
        self.end_blit(&blit);
        to.host_wrote();
        add(&C.copies_texture_to_texture, 1);
        add(&C.copies_between_formats, 1);
        if super::flow::on() {
            super::flow::copy(&super::flow::texture(from), &super::flow::texture(to));
        }
    }

    /// The title's upscale (`ffx`): MetalFX from its colour, depth and motion
    /// into its output, here in the list's order.
    fn upscale(&mut self, upscale: &super::record::Upscale) {
        let host = self.host;
        let of = |r: usize| {
            (r != 0)
                .then(|| super::textures::of(host, r as This))
                .flatten()
        };
        let (Some(color), Some(output)) = (of(upscale.color), of(upscale.output)) else {
            return stats::unsupported("an upscale whose colour or output has no host texture");
        };
        let (depth, motion) = (of(upscale.depth), of(upscale.motion));
        self.end_pass();
        if self.any_fence_pending() {
            self.split();
        }
        let frame = self.frame;
        let Some(commands) = self.commands_raw() else {
            return;
        };
        let done = if super::metalfx::native() {
            // `XH_GPU_UPSCALER=native`: the title's picture as it rendered it, copied across.
            super::metalfx::copy(
                host,
                commands,
                upscale,
                color.texture(),
                output.texture(),
                frame,
            )
        } else {
            super::metalfx::upscale(
                host,
                commands,
                upscale,
                color.texture(),
                depth.as_ref().map(|d| d.texture()),
                motion.as_ref().map(|m| m.texture()),
                output.texture(),
                frame,
            )
        };
        if done {
            output.host_wrote();
        }
        if super::framegen::on()
            && let (Some(depth), Some(motion)) = (depth.as_ref(), motion.as_ref())
        {
            super::framegen::capture_upscale(
                host,
                commands,
                upscale,
                depth.texture(),
                motion.texture(),
                frame,
            );
        }
    }

    /// A multisampled colour target resolved into another texture, through
    /// a pass that draws nothing.
    fn resolve(&mut self, dst: &Target, src: &Target) {
        if src.texture.samples <= 1
            || dst.texture.samples != 1
            || src.texture.format.class != Class::Color
        {
            add(&C.resolves_not_run, 1);
            return stats::unsupported(
                "a resolve that is not multisampled colour to single-sampled",
            );
        }
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: attachment 0 exists.
        let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setTexture(Some(&src.view));
        attachment.setSlice(src.slice as usize);
        attachment.setLoadAction(MTLLoadAction::Load);
        attachment.setStoreAction(MTLStoreAction::StoreAndMultisampleResolve);
        attachment.setResolveTexture(Some(&dst.texture.view(src.format)));
        attachment.setResolveLevel(dst.level as usize);
        attachment.setResolveSlice(dst.slice as usize);
        self.empty_pass(&pass, super::gputime::Kind::Clear);
        dst.texture.host_wrote();
        add(&C.resolves, 1);
    }

    /// A draw or dispatch with the state it runs in. Its pipeline's host
    /// side is asked for (made on first use, if no worker made it since
    /// the title created the pipeline); without one the call is counted
    /// under the reason and skipped, as is a call the backend cannot
    /// encode yet.
    fn call(&mut self, record: &DrawCall<'_>) {
        stats::progress();
        let pipeline = record.state.pipeline as This;
        let Some(state) = crate::pipeline::metal_state(pipeline) else {
            stats::call(
                Kind::None,
                &record.call,
                Outcome::Skipped("no pipeline bound"),
            );
            return;
        };
        let kind = state.description.kind;
        if super::heaps::front_hold::on() && !super::direct::ever_picked() {
            let shaders: Vec<&str> = crate::pipeline::stages(pipeline)
                .filter(|s| s.0 != "vertex")
                .map(|s| &s.1[..s.1.len().min(8)])
                .collect();
            let target = record
                .state
                .targets
                .color
                .iter()
                .flatten()
                .next()
                .map_or_else(
                    || "-".to_owned(),
                    |t| {
                        format!(
                            "{}x{} {:p}",
                            t.size().0,
                            t.size().1,
                            std::sync::Arc::as_ptr(&t.texture)
                        )
                    },
                );
            super::heaps::front_hold::call_begin(
                self.frame,
                format!("{} {} >{}", record.call.name(), shaders.join("+"), target),
            );
        }
        // Wireframe-only mode: reject shading/RT/post compute and non-scene
        // draws (shadow maps, cubemaps, screen-space passes) before translating
        // or compiling their pipelines.
        if self.wireframe {
            if record.call.compute() {
                if state.wire_skip_compute(pipeline) {
                    stats::call(
                        kind,
                        &record.call,
                        Outcome::Skipped("shading/lighting/RT compute skipped in wireframe mode"),
                    );
                    return;
                }
            } else if let Some(why) = wireframe_skip_draw(record, &state.description) {
                stats::call(kind, &record.call, Outcome::Skipped(why));
                return;
            }
        }
        let first = stats::pipeline_used(record.state.pipeline, kind);
        if first {
            note_pipeline(record, state);
        }
        if !record.call.compute() {
            note_layout(record.state);
        }
        let made = state.host(
            self.host,
            crate::pipeline::stages(pipeline),
            kind == Kind::Compute && compute_waits(),
        );
        if made
            .as_ref()
            .is_err_and(|e| std::ptr::eq(*e, &super::pipeline::PENDING))
        {
            stats::pipeline_pending(record.state.pipeline);
            stats::call(
                kind,
                &record.call,
                Outcome::Skipped("pipeline pending (a worker is still making it)"),
            );
            return;
        }
        if first {
            // (A pipeline whose pixel stage alone has no Metal function has
            // a host side for the wireframe view only.)
            let pixel = made
                .as_ref()
                .ok()
                .and_then(|p| p.pixel_unavailable())
                .filter(|_| !self.wireframe);
            let why_not = made.as_ref().err().copied().or(pixel);
            if let Some(why) = why_not {
                // Which shaders: what a fix of the translation starts from.
                let shaders: Vec<String> = crate::pipeline::stages(pipeline)
                    .map(|(stage, hash, _)| format!("{stage} {hash}"))
                    .collect();
                if crate::pipeline::stages(pipeline)
                    .any(|(stage, hash, _)| stage == "compute" && super::native_cs::has(hash))
                {
                    tracing::info!(why = %why.reason(), ?shaders, "a compute program without a translation runs as its hand-written kernel (native_cs)");
                } else {
                    tracing::warn!(kind = kind.name(), why = %why.reason(), ?shaders, "a pipeline in use has no host side: its draws are skipped");
                }
            }
            stats::pipeline_made(kind, why_not.map(|e| e.reason()));
        }
        // (`XH_GPU_ABLATE`: in a measuring frame a call of a listed program is
        // left out here, before anything of `draw`/`dispatch`, the hand-written
        // kernels and stand-ins runs: no pass is opened or ended for it. A left
        // out dispatch still counts as one the GPU may write memory with, so
        // the calls after it take the same indirect paths as in a control
        // frame. Or a draw goes through a scissor of one pixel; see `ablate`.)
        let ablated = if super::ablate::on() {
            super::ablate::verdict(pipeline)
        } else {
            None
        };
        if ablated == Some(super::ablate::Mode::Skip) {
            let hosted = made.is_ok()
                || (kind == Kind::Compute
                    && super::native_cs::on()
                    && crate::pipeline::stages(pipeline)
                        .any(|s| s.0 == "compute" && super::native_cs::has(s.1)));
            super::ablate::skipped(hosted);
            if record.call.compute() && hosted {
                self.gpu_writes_pending = true;
            }
            stats::call(
                kind,
                &record.call,
                Outcome::Skipped("left out in a measuring frame (XH_GPU_ABLATE)"),
            );
            return;
        }
        let host_pipeline = match made {
            Ok(host_pipeline) => host_pipeline,
            Err(e) => {
                // A compute program that needs 64-lane waves and has a hand-written kernel
                // (`native_cs`).
                if kind == Kind::Compute
                    && !std::ptr::eq(e, &super::pipeline::PENDING)
                    && super::native_cs::on()
                {
                    let stage = crate::pipeline::stages(pipeline)
                        .find(|s| s.0 == "compute" && super::native_cs::has(s.1))
                        .map(|s| (s.1.to_owned(), s.2.to_vec()));
                    let encoders_before = self.encoder_n;
                    if let Some((hash, container)) = stage
                        && let Some(ran) =
                            super::native_cs::dispatch(self, record, &hash, &container)
                    {
                        super::gputime::name_native(
                            &mut self.samples,
                            encoders_before,
                            self.encoder_n,
                            &format!("wave64 [{hash}]"),
                        );
                        if ran.is_ok() && super::ablate::on() {
                            super::ablate::ran(true);
                        }
                        stats::call(
                            kind,
                            &record.call,
                            match ran {
                                Ok(()) => Outcome::Ran,
                                Err(why) => Outcome::Skipped(why),
                            },
                        );
                        return;
                    }
                }
                // (A compute program with a stand-in of the backend's.)
                if kind == Kind::Compute
                    && !std::ptr::eq(e, &super::pipeline::PENDING)
                    && self.stand_in(record)
                {
                    stats::call(
                        kind,
                        &record.call,
                        Outcome::Skipped("run as the backend's stand-in"),
                    );
                    return;
                }
                stats::call(kind, &record.call, Outcome::Skipped(&e.reason()));
                return;
            }
        };
        if trace_budget(record.state.pipeline)
            || host_pipeline
                .compute
                .as_ref()
                .is_some_and(|(shader, _)| super::blame::trace(&shader.hash))
        {
            trace_call(record, state, host_pipeline);
        }
        let scissored =
            ablated == Some(super::ablate::Mode::Scissor) && host_pipeline.compute.is_none();
        if scissored {
            super::ablate::set_scissor(true);
        }
        let encoded = if host_pipeline.compute.is_some() {
            self.dispatch(record, host_pipeline)
        } else {
            self.draw(record, &state.description, host_pipeline)
        };
        if scissored {
            super::ablate::set_scissor(false);
            if encoded.is_ok() {
                super::ablate::scissored();
            }
        }
        match encoded {
            Ok(()) => {
                if super::ablate::on() {
                    super::ablate::ran(host_pipeline.compute.is_some());
                }
                stats::call(kind, &record.call, Outcome::Ran);
            }
            Err(why) => {
                if stats::call(kind, &record.call, Outcome::Skipped(why)) {
                    let shaders: Vec<String> = crate::pipeline::stages(pipeline)
                        .map(|(stage, hash, _)| format!("{stage} {hash}"))
                        .collect();
                    tracing::warn!(
                        why,
                        ?shaders,
                        "the shaders of the first call skipped for this reason"
                    );
                }
            }
        }
    }
}

/// Early wireframe-only draw filter: skips screen-space rectangle lists,
/// non-plane-shaped targets (shadow maps, cubemaps, blur chains), and once
/// the 3D world starts, depthless or non-depth-tested full-screen passes.
fn wireframe_skip_draw(
    record: &DrawCall<'_>,
    description: &super::pipeline::Description,
) -> Option<&'static str> {
    if record.state.topology == 17 {
        return Some("a rectangle list (screen-space passes are left out of the wireframe view)");
    }
    let targets = &record.state.targets;
    let mut all = targets.color.iter().flatten().chain(&targets.depth);
    let first = all.next()?;
    let (samples, mut size) = (first.texture.samples, first.size());
    for t in all {
        let (w, h) = t.size();
        size = (size.0.min(w), size.1.min(h));
    }
    if samples != 1 || !super::wire::shaped_as_the_plane(size) {
        return Some("a pass outside the wireframe view (shadow map, probe or offscreen target)");
    }
    if super::wire::world_started() {
        if targets.depth.is_none() {
            return Some("a pass without a depth target (left out of the wireframe view)");
        }
        if let Some(g) = &description.graphics {
            if !g.depth_enable || g.depth_func == 8 || g.depth_func <= 1 {
                return Some(
                    "a screen-space draw without depth testing (left out of the wireframe view)",
                );
            }
            if matches!(
                record.call,
                Call::Draw {
                    vertices: 0..=4,
                    ..
                }
            ) {
                return Some(
                    "a full-screen draw of four vertices or fewer (left out of the wireframe view)",
                );
            }
            if super::wire::clay() && description.kind == Kind::Mesh && !g.depth_write {
                return Some("a mesh draw that does not write depth (left out of the solid view)");
            }
        }
    }
    None
}

/// `XH_GPU_ENCODER_STATUS=0`: command buffers are made without Metal's
/// per-encoder execution status (on by default: what `report_failed` reads).
fn encoder_status() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_ENCODER_STATUS").map_or(true, |v| v.trim() != "0"))
}

/// Whether a dispatch waits for its pipeline when a worker is still making
/// it (the default; `XH_GPU_COMPUTE_PENDING=1`: it is skipped as pending,
/// as draws are).
fn compute_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_COMPUTE_PENDING").map_or(true, |v| v != "1"))
}

/// `XH_GPU_TRACE_CALLS=<n>`: the first `n` calls of each pipeline that has
/// a host side are logged whole (a debugging aid).
fn trace_budget(pipeline: usize) -> bool {
    static EACH: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    static SEEN: std::sync::Mutex<Option<std::collections::HashMap<usize, u32>>> =
        std::sync::Mutex::new(None);
    let each = *EACH.get_or_init(|| {
        std::env::var("XH_GPU_TRACE_CALLS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    });
    if each == 0 {
        return false;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let n = seen
        .get_or_insert_with(Default::default)
        .entry(pipeline)
        .or_insert(0);
    *n += 1;
    *n <= each
}

/// Everything a call runs with, as the backend reads it.
fn trace_call(
    record: &DrawCall<'_>,
    state: &super::pipeline::State,
    pipeline: &super::pipeline::HostPipeline,
) {
    use victory_shader::RootType;
    let s = record.state;
    let root = record.root();
    let mut text = format!(
        "{:?} topology {} heaps {:x?}",
        record.call, s.topology, s.heaps
    );
    let _ = std::fmt::Write::write_fmt(
        &mut text,
        format_args!(
            "\n  viewports {:?} scissors {:?} blend_factor {:?} stencil_ref {}",
            s.viewports, s.scissors, s.blend_factor, s.stencil_ref
        ),
    );
    let _ = std::fmt::Write::write_fmt(
        &mut text,
        format_args!("\n  index {:x?} vertex {:x?}", s.index, s.vertex),
    );
    let _ = std::fmt::Write::write_fmt(&mut text, format_args!("\n  root {:x?}", root.0));
    if let Some(g) = &state.description.graphics {
        let _ = std::fmt::Write::write_fmt(
            &mut text,
            format_args!(
                "\n  graphics: blend0 {:?} fill {} cull {} ccw {} depth {}/{}/{} stencil {} topology {} targets {:?} depth format {} samples {} inputs {:?}",
                g.blend[0],
                g.fill,
                g.cull,
                g.front_counter_clockwise,
                g.depth_enable,
                g.depth_write,
                g.depth_func,
                g.stencil_enable,
                g.topology,
                &g.target_formats[..g.target_count as usize],
                g.depth_format,
                g.samples,
                g.inputs
            ),
        );
    }
    let target = |t: &Option<super::textures::Target>| {
        t.as_ref().map(|t| {
            format!(
                "{} {:?} level {} slice {} of {:p}",
                format::name(t.texture.dxgi),
                t.size(),
                t.level,
                t.slice,
                std::sync::Arc::as_ptr(&t.texture)
            )
        })
    };
    let _ = std::fmt::Write::write_fmt(
        &mut text,
        format_args!(
            "\n  targets {:?} depth {:?}",
            s.targets.color.iter().map(target).collect::<Vec<_>>(),
            target(&s.targets.depth)
        ),
    );
    let stages = pipeline
        .geometry
        .iter()
        .chain(pipeline.pixel.iter().flatten())
        .chain(pipeline.compute.iter().map(|(shader, _)| shader));
    for shader in stages {
        let _ = std::fmt::Write::write_fmt(
            &mut text,
            format_args!(
                "\n  stage {}: arguments {:?}\n    user data {:?}\n    root cbvs {:?} srvs {:?} uavs {:?} static samplers {} picks from heap {}\n    reflection {:?}",
                shader.stage.name(),
                shader.info.arguments,
                shader.info.host.user_data,
                shader.info.host.root_cbvs,
                shader.info.host.root_srvs,
                shader.info.host.root_uavs,
                shader.info.host.static_samplers.len(),
                shader.picks_from_heap,
                shader.info.reflection.stage,
            ),
        );
        for u in shader.used.iter() {
            let view = match (u.root, root.0.get(usize::from(u.slot))) {
                (RootType::Table, Some(super::record::RootArgument::Table(handle))) => {
                    let at = handle + u64::from(u.table_offset_dwords) * 4;
                    let view = crate::descriptor::view(at);
                    let texture = match &view {
                        Some(
                            crate::descriptor::View::Shader(r, _)
                            | crate::descriptor::View::Unordered(r, _, _),
                        ) => super::textures::existing(*r as This).map(|t| {
                            format!(
                                " = host texture {} {}x{}x{} mips {} stale {}",
                                format::name(t.dxgi),
                                t.width,
                                t.height,
                                t.depth.max(t.slices),
                                t.mips,
                                t.stale()
                            )
                        }),
                        _ => None,
                    };
                    format!("at {at:#x}: {view:x?}{}", texture.unwrap_or_default())
                }
                _ => String::new(),
            };
            let _ = std::fmt::Write::write_fmt(&mut text, format_args!("\n    used {u:?} {view}"));
        }
    }
    tracing::info!("XH_GPU_TRACE_CALLS: {text}");
}

fn not_run(what: &'static str) {
    add(&C.copies_not_run, 1);
    stats::unsupported(what);
}

/// Mip level and array slice of a title subresource index, mapping past any
/// top mips left out by `XH_GPU_TEXTURE_MAX` (`texture.skip`).
enum Subresource {
    Host(u32, u32),
    /// Title mip `0..texture.skip` omitted on the host by the texture size cap.
    Skipped,
    /// Out-of-range slice (e.g., stencil plane of a depth-stencil texture).
    Invalid,
}

fn subresource(texture: &HostTexture, index: u32) -> Subresource {
    let title_mips = texture.mips + texture.skip;
    let (title_level, slice) = (index % title_mips, index / title_mips);
    // Past the slices are the planes of a depth-stencil texture: the depth
    // plane is the one the host can copy.
    if slice >= texture.slices {
        return Subresource::Invalid;
    }
    if title_level < texture.skip {
        return Subresource::Skipped;
    }
    Subresource::Host(title_level - texture.skip, slice)
}

/// The source region a copy names: the box, clamped to the level, or all
/// of the level.
fn region(source_box: Option<[u32; 6]>, (w, h, d): (u32, u32, u32)) -> (MTLOrigin, MTLSize) {
    let [left, top, front, right, bottom, back] = source_box.unwrap_or([0, 0, 0, w, h, d]);
    let (right, bottom, back) = (right.min(w), bottom.min(h), back.min(d));
    let (left, top, front) = (left.min(right), top.min(bottom), front.min(back));
    (
        MTLOrigin {
            x: left as usize,
            y: top as usize,
            z: front as usize,
        },
        MTLSize {
            width: (right - left) as usize,
            height: (bottom - top) as usize,
            depth: (back - front) as usize,
        },
    )
}

/// Whether a region of `size` at `at` lies inside a level of `texture`
/// (block-compressed levels are whole blocks: the last may overhang).
fn fits(texture: &HostTexture, level: u32, at: [u32; 3], size: MTLSize, blocks: bool) -> bool {
    let (w, h, d) = texture.level_size(level);
    let round = |n: u32| if blocks { n.next_multiple_of(4) } else { n } as usize;
    size.width > 0
        && size.height > 0
        && size.depth > 0
        && at[0] as usize + size.width <= round(w)
        && at[1] as usize + size.height <= round(h)
        && at[2] as usize + size.depth <= d as usize
}

/// The source texture as the destination's format has it, if Metal can
/// copy between the two.
fn same_format(from: &HostTexture, to: &HostTexture) -> Option<super::Texture> {
    if from.format.metal == to.format.metal {
        return Some(from.texture().clone());
    }
    let alike = from.format.class == to.format.class
        && from.format.class == Class::Color
        && format::texel_bytes(from.format.metal) == format::texel_bytes(to.format.metal)
        && from.format.typeless;
    alike.then(|| from.view(to.format.metal))
}

/// Rows per depth slice, the bytes spanned, and the bytes of an element,
/// of linear texels in memory.
fn linear_rows(
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
) -> Option<(usize, usize, usize)> {
    let (element, block) = crate::resource::element(format)?;
    let rows = u64::from(height).div_ceil(block).max(1);
    let row = u64::from(width).div_ceil(block) * element;
    let depth = u64::from(depth).max(1);
    if u64::from(row_pitch) < row || !u64::from(row_pitch).is_multiple_of(element) {
        return None;
    }
    let bytes = u64::from(row_pitch) * (rows * depth - 1) + row;
    Some((
        rows as usize,
        usize::try_from(bytes).ok()?,
        element as usize,
    ))
}

/// The first use of a pipeline by a call: what the shader pass will be
/// asked to translate, once per pipeline.
fn note_pipeline(record: &DrawCall<'_>, state: &super::pipeline::State) {
    let d = &state.description;
    let root = d.root.as_deref();
    let shaders: Vec<String> = crate::pipeline::stages(record.state.pipeline as This)
        .map(|(stage, hash, code)| format!("{stage} {hash} ({} bytes)", code.len()))
        .collect();
    tracing::debug!(
        pipeline = format_args!("{:#x}", record.state.pipeline),
        kind = d.kind.name(),
        call = record.call.name(),
        ?shaders,
        root_parameters = root.map(|r| r.parameters.len()),
        root_flags = ?root.map(|r| format!("{:#x}", r.flags)),
        heap_indexed = root.map(|r| r.heap_indexed()),
        static_samplers = root.map(|r| r.static_samplers.len()),
        targets = ?d.graphics.as_ref().map(|g| g.target_formats[..g.target_count as usize].to_vec()),
        depth_format = d.graphics.as_ref().map(|g| g.depth_format),
        topology = d.graphics.as_ref().map(|g| g.topology),
        "pipeline first used by a call (its shaders would be translated now)"
    );
}

/// The target layout a graphics call runs with.
fn note_layout(state: &DrawState) {
    // (`stats::call_memo`: not looked at again for the targets the call
    // before had: what is said of a layout depends on the textures and
    // their levels and view formats alone.)
    thread_local! {
        static LAST: std::cell::Cell<Option<[(usize, usize, u32); 9]>> = const { std::cell::Cell::new(None) };
    }
    let memo = stats::call_memo() && state.targets.color.len() <= 8;
    if memo {
        let mut key = [(0usize, 0usize, 0u32); 9];
        for (k, target) in key
            .iter_mut()
            .zip(state.targets.color.iter().chain([&state.targets.depth]))
        {
            if let Some(t) = target {
                *k = (
                    std::sync::Arc::as_ptr(&t.texture) as usize,
                    t.format.0,
                    t.level,
                );
            }
        }
        if LAST.replace(Some(key)) == Some(key) {
            return;
        }
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for target in state.targets.color.iter().chain([&state.targets.depth]) {
        match target {
            Some(t) => (t.texture.dxgi, t.format.0, t.size(), t.texture.samples).hash(&mut hasher),
            None => 0u8.hash(&mut hasher),
        }
    }
    stats::layout_used(
        || {
            let one = |t: &Option<Target>| match t {
                Some(t) => {
                    let (w, h) = t.size();
                    format!(
                        "{} {w}x{h}{}",
                        format::name(t.texture.dxgi),
                        if t.texture.samples > 1 {
                            format!(" x{}", t.texture.samples)
                        } else {
                            String::new()
                        }
                    )
                }
                None => "none".to_owned(),
            };
            let color: Vec<String> = state.targets.color.iter().map(one).collect();
            format!(
                "colour [{}] depth {}",
                color.join(", "),
                one(&state.targets.depth)
            )
        },
        hasher.finish(),
    );
}

/// A run of the recording's rectangles.
fn rects_of(recording: &Recording, (first, count): (u32, u32)) -> &[Rect] {
    recording
        .rects
        .get(first as usize..first as usize + count as usize)
        .unwrap_or(&[])
}

/// Runs one list's recording.
fn run(host: &Host, recording: &Recording) {
    let mut run = Run::new(host);
    run.list(recording);
    run.finish();
}

impl Run<'_> {
    /// Encodes one list's recording after what the submission's earlier
    /// lists encoded.
    fn list(&mut self, recording: &Recording) {
        let _ = self.list_from(recording, 0, true, &[]);
        self.flush_clears();
    }

    /// Runs the recording's ops from `from` on, in the state the ops
    /// before them left. Stops at a wait for a memory value that is not
    /// there and returns its place (the ops from it on are held); `past`:
    /// waits are not stopped at (the first only, if the recording is
    /// resumed at one that was given up). `tail`: subsequent lists in the
    /// same submission so `clamp_ahead_parts` can pre-clamp across list
    /// boundaries without splitting open TBDR render passes.
    fn list_from(
        &mut self,
        recording: &Recording,
        from: usize,
        past: bool,
        tail: &[(&Recording, usize)],
    ) -> Option<usize> {
        self.lookahead_recording = recording as *const Recording;
        self.lookahead_tail.clear();
        self.lookahead_tail
            .extend(tail.iter().map(|&(r, off)| (r as *const Recording, off)));
        let res = self.list_from_inner(recording, from, past, tail);
        self.lookahead_recording = std::ptr::null();
        self.lookahead_tail.clear();
        res
    }

    fn list_from_inner(
        &mut self,
        recording: &Recording,
        from: usize,
        past: bool,
        tail: &[(&Recording, usize)],
    ) -> Option<usize> {
        let run = self;
        let _g0 = super::g0::scope(super::g0::LIST_OPS);
        run.at_recording = recording as *const Recording as usize;
        let mut state = DrawState::new(recording.initial_pipeline);
        for op in &recording.ops[..from.min(recording.ops.len())] {
            state.apply(op, recording);
        }
        add(&C.ops, recording.ops.len().saturating_sub(from) as u64);
        let mut skip_until = 0usize;
        for (at, op) in recording.ops.iter().enumerate().skip(from) {
            if at < skip_until {
                continue;
            }
            if let Op::Wait(wait) = op {
                if wait.met() {
                    add(&C.waits_waited_for, 1);
                } else if holds() && !(past && at == from) {
                    run.flush_clears();
                    return Some(at);
                } else {
                    let n = C
                        .waits_unmet
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if n < 8 {
                        tracing::warn!(
                            ?wait,
                            held = holds(),
                            "a list runs past a wait for a memory value that is not there"
                        );
                    }
                }
                continue;
            }
            if state.apply(op, recording) {
                if let Op::Targets(targets) = op {
                    add(&C.target_sets, 1);
                    add(&C.targets_without_texture, u64::from(targets.missing));
                }
                continue;
            }
            if !run.pending_clears.is_empty()
                && !matches!(
                    op,
                    Op::ClearColor { rects: (_, 0), .. }
                        | Op::ClearDepth { rects: (_, 0), .. }
                        | Op::Write { .. }
                        | Op::Barrier
                )
                && !(run.wireframe
                    && matches!(
                        op,
                        Op::Upscale(_) | Op::RtBuild(_) | Op::RtCopy { .. } | Op::Resolve { .. }
                    ))
                && !matches!(op, Op::Call(call) if !call.compute())
            {
                let _g0 = super::g0::scope(super::g0::CLEAR);
                run.flush_clears();
            }
            if super::heaps::front_hold::on() && !super::direct::ever_picked() {
                let t = |t: &super::textures::Target| {
                    format!(
                        "{}x{} {:p}",
                        t.size().0,
                        t.size().1,
                        std::sync::Arc::as_ptr(&t.texture)
                    )
                };
                match op {
                    Op::ClearColor {
                        target,
                        color,
                        rects,
                    } => super::heaps::front_hold::op(
                        run.frame,
                        format!("clear >{} {:?} rects {}", t(target), color, rects.1),
                    ),
                    Op::CopyTexture(_) => {
                        super::heaps::front_hold::op(run.frame, "copy texture".to_owned())
                    }
                    Op::Resolve { .. } => {
                        super::heaps::front_hold::op(run.frame, "resolve".to_owned())
                    }
                    Op::Upscale(_) => super::heaps::front_hold::op(run.frame, "upscale".to_owned()),
                    _ => {}
                }
            }
            let _g0 = match op {
                Op::ClearColor { .. } | Op::ClearDepth { .. } => super::g0::scope(super::g0::CLEAR),
                Op::Call(_) => super::g0::scope(super::g0::CALL),
                Op::CopyMemory { .. } => super::g0::scope(super::g0::COPY_MEMORY),
                Op::CopyTexture(_) => super::g0::scope(super::g0::COPY_TEXTURE),
                Op::Resolve { .. } => super::g0::scope(super::g0::OP_RESOLVE),
                Op::Barrier => super::g0::scope(super::g0::BARRIER),
                Op::Upscale(_) => super::g0::scope(super::g0::UPSCALE),
                Op::RtBuild(_) | Op::RtCopy { .. } => super::g0::scope(super::g0::RT),
                _ => super::g0::scope(super::g0::LIST_OPS),
            };
            match op {
                Op::ClearColor {
                    target,
                    color,
                    rects: (_, 0),
                } => {
                    if !(run.wireframe && super::wire::world_started()) {
                        run.clear_color(target, *color);
                    }
                }
                Op::ClearDepth {
                    target,
                    flags,
                    depth,
                    stencil,
                    rects: (_, 0),
                } => {
                    if !(run.wireframe
                        && super::wire::world_started()
                        && !super::wire::shaped_as_the_plane(target.size()))
                    {
                        run.clear_depth(target, *flags, *depth, *stencil);
                    }
                }
                Op::ClearColor {
                    target,
                    color,
                    rects,
                } => {
                    if !(run.wireframe && super::wire::world_started()) {
                        run.clear_rects(target, *color, None, rects_of(recording, *rects));
                    }
                }
                Op::ClearDepth {
                    target,
                    flags,
                    depth,
                    stencil,
                    rects,
                } => {
                    if !(run.wireframe
                        && super::wire::world_started()
                        && !super::wire::shaped_as_the_plane(target.size()))
                    {
                        run.clear_rects(
                            target,
                            [0.0; 4],
                            Some((*flags, *depth, *stencil)),
                            rects_of(recording, *rects),
                        );
                    }
                }
                Op::Call(call) => {
                    run.at_op = at;
                    if call.compute() {
                        let wire_skipped = run.wireframe
                            && crate::pipeline::metal_state(state.pipeline as This)
                                .is_some_and(|s| s.wire_skip_compute(state.pipeline as This));
                        if !wire_skipped
                            && matches!(call, Call::Indirect { count: 0, .. })
                            && run.gpu_writes_pending
                            && super::indirect::mode() == super::indirect::Mode::Clamp
                            && !super::dump::on_cpu(run.frame)
                        {
                            let _g0 = super::g0::scope(super::g0::CLAMP_AHEAD);
                            run.clamp_ahead_compute(recording, at);
                        }
                        run.call(&DrawCall {
                            call: *call,
                            state: &state,
                        });
                        if !wire_skipped {
                            run.scan_due = true;
                        }
                    } else {
                        // The first draw after something that writes memory:
                        // the indirect draws across this and following draw-only
                        // lists get their records bounded before their pass begins.
                        if std::mem::replace(&mut run.scan_due, false)
                            && run.gpu_writes_pending
                            && super::indirect::mode() == super::indirect::Mode::Clamp
                        {
                            let _g0 = super::g0::scope(super::g0::CLAMP_AHEAD);
                            run.clamp_ahead_parts(recording, at, tail, state.index);
                        }
                        run.call(&DrawCall {
                            call: *call,
                            state: &state,
                        });
                    }
                }
                Op::CopyMemory { dst, src, len } => {
                    run.copy_memory(*dst, *src, *len);
                    run.scan_due = true;
                }
                Op::CopyTexture(copy) => {
                    run.copy_texture(copy);
                    run.scan_due = true;
                }
                Op::Resolve { dst, src } => {
                    if !run.wireframe {
                        run.resolve(dst, src);
                    }
                }
                Op::Write {
                    address,
                    what,
                    bytes,
                } => {
                    // (A dumped frame: remembered as a writer of its address.)
                    if super::dump::active(run.frame) {
                        COPIED_TO
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(*address as usize, (0, *bytes, run.frame));
                    }
                    run.writes.push((*address, *what, *bytes))
                }
                Op::Unsupported(what) => stats::unsupported(what),
                Op::Barrier => run.barrier(),
                Op::Upscale(upscale) => {
                    if !run.wireframe {
                        run.upscale(upscale);
                    }
                }
                Op::RtBuild(build) => {
                    if run.wireframe {
                        // Skip Metal BVH build in wireframe mode; still satisfy
                        // post-build compacted-size queries so the guest CPU never
                        // reads uninitialized/zero sizes.
                        const COMPACTED: [u8; 8] = 256u64.to_le_bytes();
                        for post in &build.postbuild {
                            if post.dest_va != 0 {
                                let _ =
                                    crate::null::write_from(post.dest_va as *mut u8, &COMPACTED);
                            }
                        }
                    } else if build.kind != 0 {
                        // Batch consecutive independent BLAS builds/refits into one
                        // concurrent prep encoder, one acceleration structure encoder,
                        // and one stub/postbuild blit encoder.
                        let mut batch = vec![build.as_ref()];
                        let mut next = at + 1;
                        while let Some(Op::RtBuild(other)) = recording.ops.get(next) {
                            if other.kind == 0 {
                                break;
                            }
                            let collides = batch.iter().any(|prev| {
                                prev.dest_va != 0
                                    && (prev.dest_va == other.dest_va
                                        || (other.source_va != 0
                                            && prev.dest_va == other.source_va))
                            });
                            if collides {
                                break;
                            }
                            batch.push(other.as_ref());
                            next += 1;
                        }
                        skip_until = next;
                        super::rt_accel::encode_blas_batch(run, &batch);
                        run.scan_due = true;
                    } else {
                        super::rt_accel::encode_build(run, build);
                        run.scan_due = true;
                    }
                }
                Op::RtCopy { dst, src, mode } => {
                    if !run.wireframe {
                        super::rt_accel::encode_copy(run, *dst, *src, *mode);
                        run.scan_due = true;
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// The submission's lists have run: their bottom-of-pipe writes.
    fn finish(mut self) {
        if !self.bind_memo.is_empty() {
            super::draw::return_bind_memo(
                self.frame,
                self.bind_memo_kept_gen,
                std::mem::take(&mut self.bind_memo),
            );
        }
        self.flush();
        self.bottom_writes();
    }

    /// The run is handed to the settling thread before the GPU ran it: the
    /// values its lists write at the bottom of the pipe are promised to the
    /// lists of other queues that wait for them ([`promised`]); the title's
    /// memory is not touched until the lists have run ([`Run::bottom_writes`]).
    fn promise_writes(&mut self) {
        for &(address, what, bytes) in &self.writes {
            // (A time is not known before it is taken; nothing waits for one.)
            if let Written::Value(value) = what {
                self.promises
                    .push((address, promised::promise(address, value, bytes)));
            }
        }
    }

    fn bottom_writes(&mut self) {
        add(&C.writes, self.writes.len() as u64);
        for (address, what, bytes) in std::mem::take(&mut self.writes) {
            what.write(address as *mut u8, bytes);
            super::buffers::note_bottom_write(address, bytes, self.frame);
            if wait_log() {
                let mut word = [0u8; 8];
                let _ = crate::null::read_into(address as *const u8, &mut word[..bytes.min(8)]);
                let waited = WAITED
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains(&address);
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3000 {
                    tracing::info!(address = format_args!("{address:#x}"), value = u64::from_le_bytes(word), bytes, waited, thread = ?std::thread::current().id(), "WAITLOG write");
                }
            }
        }
        // (The values are in the title's memory now: the promises are kept.)
        for (address, number) in std::mem::take(&mut self.promises) {
            promised::kept(address, number);
        }
    }
}

/// Bottom-of-pipe values of runs the GPU has not finished (`XH_GPU_ASYNC`).
///
/// The console's GPU stores such a value when it has run everything recorded
/// before it in its list, and the title reads it two ways: its other queues'
/// lists wait for it (`Op::Wait`: how it orders its queues), and its CPU reads
/// it as "the GPU is done with this": it then frees and reuses the memory those
/// lists wrote (transient buffers, a build's scratch). Stored into the title's
/// memory when the run is only encoded, the second reader is told so while the
/// GPU still has those lists' stores to make, and they land in whatever the
/// title has put there since: a few bytes of small integers in a loaded object
/// (title faults at exe+0xb7b9b and exe+0x108557, its assertions at
/// exe+0x4da6315 and exe+0x1884a; run wa6 was the same with a build's scratch).
/// So the two readers are served apart: a wait is answered from the value
/// promised here ([`value`], asked by `ValueWait::holds`), which keeps the
/// queues in the title's order without waiting for the GPU, and the title's
/// memory gets the value from the settling thread once the run's command
/// buffers have completed, before its fence signals.
pub(crate) mod promised {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    /// By address: the latest promise's (value, bytes, number).
    static TABLE: Mutex<(BTreeMap<u64, (u64, usize, u64)>, u64)> = Mutex::new((BTreeMap::new(), 0));
    static ANY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// `value` (its low `bytes` bytes) will be at `address`; the promise's number.
    pub(crate) fn promise(address: u64, value: u64, bytes: usize) -> u64 {
        let mut t = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        t.1 += 1;
        let number = t.1;
        t.0.insert(address, (value, bytes, number));
        ANY.store(t.0.len(), std::sync::atomic::Ordering::Release);
        number
    }

    /// The value last promised at `address` and not yet stored there (its low
    /// four bytes for a 32-bit store).
    pub(crate) fn value(address: u64) -> Option<u64> {
        // (No promise at all: no lock. A wait is asked at every submission.)
        if ANY.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return None;
        }
        let t = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        t.0.get(&address).map(|&(value, bytes, _)| {
            if bytes == 4 {
                value & 0xFFFF_FFFF
            } else {
                value
            }
        })
    }

    /// How many addresses hold a promise not yet kept.
    pub(crate) fn pending() -> usize {
        ANY.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Promise `number` at `address` was kept (the value is in memory): it is
    /// forgotten unless a later run has promised another value there since.
    pub(crate) fn kept(address: u64, number: u64) {
        let mut t = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        if t.0.get(&address).is_some_and(|p| p.2 == number) {
            t.0.remove(&address);
        }
        ANY.store(t.0.len(), std::sync::atomic::Ordering::Release);
    }
}

/// What a queue holds back: submissions whose lists wait for a memory value
/// that is not there yet, and what the queue was given after them.
///
/// A list that waits for a memory value is one the console's GPU stops at
/// until another queue's list has written the value at the bottom of its
/// pipe: how the title orders work between its queues (its compute queue's
/// volume and lighting passes after the graphics queue's depth). The title
/// submits the waiting lists first as often as not, so run when submitted
/// they read what the lists they were to follow have not made yet. Here
/// they are kept, with their queue's later submissions and fence signals
/// behind them in order, and run by whichever thread's submission (or
/// signal) makes the value come (the Windows half's `queue::Held`).
///
/// A wait stands where the title recorded it (`Op::Wait`): what a list
/// records before it runs at once (and its bottom-of-pipe writes are made:
/// they are what another queue's wait is for), what follows is kept with
/// the lists after it, and runs when the value comes, up to the next wait
/// that is not met. Held by whole submissions or whole lists, two queues
/// whose lists each write the other's value before their own wait never
/// run (first runs of this: five to six lists a frame given up).
/// The title submits everything from one thread, the lists that wait
/// first and the list that writes their values up to two seconds later
/// (measured: fourteen lists round its four worker queues at the start of
/// a frame, each waiting for its own slot of a table of frame numbers, and
/// one list of the frame's main queue that writes all fourteen slots after
/// the thread has run the frame before): nothing but that thread's next
/// submissions can let a held list go.
///
/// shortcut: a value that has not come after twenty seconds is given up
/// ([`GIVEN_UP`], counted): the list runs then, from a thread of the
/// backend's, as every such list did before this. (The title ends the
/// process when its render thread has not come round in thirty.)
const GIVEN_UP: std::time::Duration = std::time::Duration::from_secs(20);

/// A list's recording and the op it is to be taken up at.
struct Part {
    recording: Recording,
    next: usize,
}

impl Part {
    /// The wait it stands at, if it stands at one.
    fn wait(&self) -> Option<&crate::list::ValueWait> {
        match self.recording.ops.get(self.next) {
            Some(Op::Wait(wait)) => Some(wait),
            _ => None,
        }
    }
}

enum HeldItem {
    /// The lists not run to their ends yet.
    Run {
        lists: std::collections::VecDeque<Part>,
    },
    Signal {
        fence: usize,
        value: u64,
    },
    /// Page mappings the title asked of the queue (`CopyPageMappingsBatchX`):
    /// to, from (0: unmapped), length. Made when what the queue holds
    /// before them has run: lists submitted earlier read and write the
    /// pages those addresses showed when they were submitted.
    Pages {
        ranges: Vec<(u64, u64, u64)>,
    },
}

struct Held {
    queue: usize,
    at: std::time::Instant,
    item: HeldItem,
}
// SAFETY: recordings hold Metal resources (free-threaded) and addresses of
// title memory; they are run by one thread at a time.
unsafe impl Send for Held {}

#[derive(Default)]
struct Holding {
    items: std::collections::VecDeque<Held>,
    /// Queues one of whose held submissions is running now.
    busy: std::collections::HashSet<usize>,
    timer: bool,
}

static HOLDING: std::sync::Mutex<Option<Holding>> = std::sync::Mutex::new(None);

/// `XH_GPU_WAIT_LOG=<seconds>` (a debugging aid): from that long after the
/// start, the bottom-of-pipe writes and the submissions with lists that
/// wait, as they come.
fn wait_log() -> bool {
    static ON: std::sync::OnceLock<Option<(u64, std::time::Instant)>> = std::sync::OnceLock::new();
    let on = ON.get_or_init(|| {
        std::env::var("XH_GPU_WAIT_LOG")
            .ok()
            .and_then(|v| v.parse().ok())
            .map(|after| (after, std::time::Instant::now()))
    });
    on.is_some_and(|(after, since)| since.elapsed().as_secs() >= after)
}
static WAITED: std::sync::Mutex<std::collections::BTreeSet<u64>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// `XH_GPU_VALUE_WAITS=0`: nothing is held; a list that waits runs when it
/// is submitted, as before.
fn holds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_VALUE_WAITS").map_or(true, |v| v != "0"))
}

/// Runs `lists` from where they stand: up to a wait that is not met, where
/// the command buffer is committed and waited for and the bottom-of-pipe
/// writes so far are made; on from there if those writes were what the wait
/// was for. What is left in `lists` is held. `past`: the wait the first
/// list stands at is given up.
/// One submission's lists run at a time (`XH_GPU_ONE_RUN=0`: as before, a
/// queue's own in order, different queues at once).
///
/// Lists held for a memory value go on from whatever thread finds the value
/// there (a signal, a present, the timer), while another queue's submission
/// may be half encoded with part of it committed and running. Each run
/// begins by letting go of the buffers kept over replaced mappings
/// ([`next_epoch`]) and has the heap mirrors' pieces made again over them:
/// the Metal buffer the other run's committed programs still write through
/// by its address is freed, the address goes to the next buffer made (over
/// other title memory), and those writes land there, at the same offset in
/// a page: bits set in every word of 4 KiB-aligned stretches of streamed
/// resources (run qb3; the title then faults on pointers with bit 0 or bit
/// 32 set, some tens of seconds later).
static ONE_RUN: std::sync::Mutex<()> = std::sync::Mutex::new(());
static RUNS_WAITED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn one_run() -> Option<std::sync::MutexGuard<'static, ()>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("XH_GPU_ONE_RUN").map_or(true, |v| v != "0")) {
        // (Still counted: how often two would have run at once.)
        if ONE_RUN.try_lock().is_err() {
            said_waited();
        }
        return None;
    }
    match ONE_RUN.try_lock() {
        Ok(guard) => Some(guard),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => {
            said_waited();
            Some(ONE_RUN.lock().unwrap_or_else(|e| e.into_inner()))
        }
    }
}

fn said_waited() {
    let n = RUNS_WAITED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(n, frame = C.frames.load(std::sync::atomic::Ordering::Relaxed), thread = ?std::thread::current().name(), "XH_GPU_ONE_RUN: a submission's lists came to run while another's were running (so far)");
    }
}

impl Run<'static> {
    /// [`Run::finish`] with `XH_GPU_ASYNC`: what was encoded is committed
    /// and the run handed to the settling thread, which waits for it and
    /// makes its bottom-of-pipe writes; the thread that encoded it goes on.
    fn finish_behind(mut self) {
        if !behind() {
            return self.finish();
        }
        self.record_texture_backs();
        self.split();
        super::draw::return_bind_memo(
            self.frame,
            self.bind_memo_kept_gen,
            std::mem::take(&mut self.bind_memo),
        );
        // (Nothing with the GPU and nothing ahead: as before.)
        if self.committed.is_empty() && !behind_pending() {
            return self.finish();
        }
        // The bottom-of-pipe values are PROMISED now ([`promised`]), not when
        // the GPU has run the lists: they order the title's queues among
        // themselves (a list of another queue waits for the value), and the
        // title's memory gets them when the lists have run. (Until 2026-11-28
        // they were stored into the title's memory here, for every run without
        // a by-address writer; `XH_GPU_BOTTOM_WRITES=early` does that again.)
        // Why promised so early: everything is encoded
        // by one thread at a time into one Metal queue, so what is encoded
        // after the write runs after these lists as it is. (Made by the
        // settling thread, with the lists that waited run from a third
        // thread, the title's submissions overtook them: 25 waits given up
        // after twenty seconds each, run rd2.) What tells the title that
        // the GPU is done, its fences, is still signalled when it is.
        // Not for a run with by-address writers: the title reads those values
        // as "the GPU is done" too, and reused a build's scratch for its own
        // objects while the builder's stages still wrote empty bounds (±inf)
        // into it (run wa6: a CPU pointer 0x7c007c00fc00fc08). Its writes are
        // made by the settling thread once its command buffers completed.
        if bottom_writes_early(self.by_address_writes) {
            self.bottom_writes();
        } else {
            self.promise_writes();
        }
        let host = self.host;
        let mut state = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
        // (Not more than a few submissions ahead of the GPU.)
        if !SETTLER.get() {
            let most = behind_most();
            let _g0 = super::g0::scope(super::g0::WAIT_BEHIND_MOST);
            // (With the overlap counters on: how long the encoding thread is held
            // because the GPU is `most` runs behind it, `behind_cap_wait_ms`. With
            // the present's wait off, this is where the frame's wait for the GPU
            // goes when the GPU is the slower side.)
            let counted = retire::counters_on()
                && state
                    .items
                    .iter()
                    .filter(|item| matches!(item, Behind::Run(_)))
                    .count()
                    >= most;
            let started = counted.then(std::time::Instant::now);
            while state
                .items
                .iter()
                .filter(|item| matches!(item, Behind::Run(_)))
                .count()
                >= most
            {
                state = BEHIND_CHANGED
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
            if let Some(started) = started {
                add(&C.behind_cap_waits, 1);
                add(
                    &C.behind_cap_wait_micros,
                    started.elapsed().as_micros() as u64,
                );
            }
        }
        if !std::mem::replace(&mut state.threads, true) {
            let _ = std::thread::Builder::new()
                .name("xh-gpu-settle".to_owned())
                .spawn(move || settler(host));
        }
        state.pushed += 1;
        state.pushed_seq += 1;
        if retire::counters_on() {
            let runs = state
                .items
                .iter()
                .filter(|item| matches!(item, Behind::Run(_)))
                .count() as u64
                + 1
                + u64::from(state.busy);
            C.behind_runs_deepest
                .fetch_max(runs, std::sync::atomic::Ordering::Relaxed);
        }
        state.items.push_back(Behind::Run(Sent(self)));
        add(&C.submissions_behind, 1);
        drop(state);
        BEHIND_CHANGED.notify_all();
    }
}

/// `XH_GPU_ASYNC=<n>` (0, off, by default; 1: on, at most 8 submissions
/// ahead of the GPU; more than 1: at most that many): a submission's lists
/// are encoded and committed, and the thread that submitted them goes on;
/// a thread of the backend's waits for the GPU and then makes the fence
/// signals the title asked for after them, in order. The GPU runs a submission while the next is
/// encoded (waited for at its end, as before, it took 36 to 83 ms of a
/// frame in which the GPU ran as long). Whatever reads on the CPU what the
/// GPU writes ([`Run::flush`]), a page mapping and a present wait for what
/// is behind first. Off while a mode is on that looks at each submission
/// after it ran (`XH_GPU_TIMES`, `XH_GPU_DUMP`, `XH_WATCH_STORES`,
/// `XH_TRACK_LOADS`, `XH_GPU_SMALL_COPIES`).
/// Whether a run's bottom-of-pipe writes (memory values the title's other
/// queues and its CPU wait for) are stored into the title's memory when it is
/// handed to the settling thread, before the GPU ran it: never, unless
/// `XH_GPU_BOTTOM_WRITES=early` asks for the old order (and then not for a run
/// that writes title memory by address). They are made after its command
/// buffers have completed, with its fence signals (the settler's order: flush,
/// which waits for completion; bottom writes; then the signals queued behind);
/// the lists that wait for the values are answered from [`promised`].
fn bottom_writes_early(by_address_writes: bool) -> bool {
    static EARLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !by_address_writes
        && *EARLY.get_or_init(|| {
            std::env::var("XH_GPU_BOTTOM_WRITES").is_ok_and(|v| v.trim() == "early")
        })
}

pub(crate) fn behind() -> bool {
    behind_most() != 0
}

fn behind_most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let asked = std::env::var("XH_GPU_ASYNC")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let looked_at = super::gputime::enabled()
            || super::watch::on()
            || xenora_host::services::memory::track::on()
            || small_copies() != 0
            || std::env::var_os("XH_GPU_DUMP").is_some();
        match asked {
            0 => 0,
            _ if looked_at => {
                tracing::warn!(
                    "XH_GPU_ASYNC is off: a mode that looks at each submission after it ran is on"
                );
                0
            }
            1 => 8,
            n => n,
        }
    })
}

/// What is settled behind the title, in order.
enum Behind {
    Run(Sent),
    Signal { fence: usize, value: u64 },
}

struct Sent(Run<'static>);
// SAFETY: a run is one thread's at a time (the thread that encoded it hands
// it over whole), and Metal's objects are free-threaded.
unsafe impl Send for Sent {}

/// Something let go while submissions that may read it were with the GPU.
struct Dead(#[allow(dead_code)] Box<dyn std::any::Any>);
// SAFETY: only dropped, and Metal's objects may be released on any thread.
unsafe impl Send for Dead {}

struct BehindState {
    items: std::collections::VecDeque<Behind>,
    /// The settling thread has one in hand.
    busy: bool,
    /// Runs handed over and runs settled so far.
    pushed: u64,
    settled: u64,
    /// All items (runs and fence signals) handed over and settled so far.
    pushed_seq: u64,
    settled_seq: u64,
    /// What was let go, with the number of the run after whose settling
    /// nothing with the GPU reads it any more.
    dead: Vec<(u64, Dead)>,
    threads: bool,
}

static BEHIND: std::sync::Mutex<BehindState> = std::sync::Mutex::new(BehindState {
    items: std::collections::VecDeque::new(),
    busy: false,
    pushed: 0,
    settled: 0,
    pushed_seq: 0,
    settled_seq: 0,
    dead: Vec::new(),
    threads: false,
});
static BEHIND_CHANGED: std::sync::Condvar = std::sync::Condvar::new();
thread_local! {
    /// This is the settling thread.
    static SETTLER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The frame (presents so far) of the latest run whose command buffers the
/// GPU has all completed, and of the latest one handed to it.
static DONE_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SENT_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// For a fault report: how far the GPU's completed work is behind the title
/// (`frame`: presents so far). The title unloads a streamed object, and its
/// loader hands the memory out again, on reference counts and three frames
/// alone (`analysis/decoded/streaming.md` 11 and 12): work the GPU still has
/// from more than two frames back writes into the next owner's memory.
pub(crate) fn lag_report(frame: u64) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let (done, sent) = (DONE_FRAME.load(Relaxed), SENT_FRAME.load(Relaxed));
    let held = HOLDING.try_lock().ok().and_then(|h| {
        h.as_ref().map(|h| {
            (
                h.items
                    .iter()
                    .filter(|i| matches!(i.item, HeldItem::Run { .. }))
                    .count(),
                h.items
                    .iter()
                    .filter(|i| matches!(i.item, HeldItem::Run { .. }))
                    .map(|i| i.at.elapsed().as_millis())
                    .max()
                    .unwrap_or(0),
            )
        })
    });
    let behind = BEHIND.try_lock().map_or_else(
        |_| "?".to_owned(),
        |s| {
            format!(
                "{} with the settling thread{}",
                s.items.len(),
                if s.busy { ", one being waited for" } else { "" }
            )
        },
    );
    format!(
        "frame now {frame}; the latest run handed to the GPU was of frame {sent}, the latest the GPU completed of frame {done} ({} frames behind the title); command buffers given up unfinished so far {} ({} still with the GPU); runs {behind}; submissions held for a memory value {}",
        frame.saturating_sub(done),
        UNFINISHED.load(Relaxed),
        STUCK_NOW.load(Relaxed),
        held.map_or_else(
            || "?".to_owned(),
            |(n, oldest)| format!("{n} (the oldest for {oldest} ms)")
        ),
    )
}

/// For the resources line: what is with the settling thread (runs and fence
/// signals queued, runs handed over and settled so far), what was let go and
/// still waits for a run to settle ([`let_go_later`]), and the bottom-of-pipe
/// values promised and not yet stored ([`promised`]).
pub(crate) fn behind_report() -> String {
    let state = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
    let runs = state
        .items
        .iter()
        .filter(|item| matches!(item, Behind::Run(_)))
        .count();
    format!(
        "queued {} (runs {runs}) busy {} pushed {} settled {} let-go-waiting {} (oldest waits for run {}) promises {}",
        state.items.len(),
        state.busy,
        state.pushed,
        state.settled,
        state.dead.len(),
        state.dead.iter().map(|d| d.0).min().unwrap_or(0),
        promised::pending()
    )
}

fn behind_pending() -> bool {
    if !behind() {
        return false;
    }
    let state = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
    !state.items.is_empty() || state.busy
}

/// Sequence number of the latest item (run or fence signal) handed to the
/// settling thread.
pub(crate) fn behind_seq() -> u64 {
    if !behind() {
        return 0;
    }
    BEHIND.lock().unwrap_or_else(|e| e.into_inner()).pushed_seq
}

/// Waits until everything handed over up through `seq` has been settled
/// (leaving newer submissions running on the GPU in parallel with CPU encoding).
pub(crate) fn behind_drain_through(seq: u64) {
    runner_drain();
    if seq == 0 || !behind() || SETTLER.get() {
        return;
    }
    let mut state = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
    if state.settled_seq >= seq {
        return;
    }
    let started = std::time::Instant::now();
    let _g0 = super::g0::scope(super::g0::BEHIND_DRAIN);
    while state.settled_seq < seq {
        state = BEHIND_CHANGED
            .wait(state)
            .unwrap_or_else(|e| e.into_inner());
    }
    add(&C.behind_drains, 1);
    add(&C.behind_drain_micros, started.elapsed().as_micros() as u64);
}

/// Waits until everything handed over has been settled.
pub(crate) fn behind_drain() {
    runner_drain();
    if !behind() || SETTLER.get() {
        return;
    }
    let mut state = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
    if state.items.is_empty() && !state.busy {
        return;
    }
    let started = std::time::Instant::now();
    let _g0 = super::g0::scope(super::g0::BEHIND_DRAIN);
    while !state.items.is_empty() || state.busy {
        state = BEHIND_CHANGED
            .wait(state)
            .unwrap_or_else(|e| e.into_inner());
    }
    add(&C.behind_drains, 1);
    add(&C.behind_drain_micros, started.elapsed().as_micros() as u64);
}

/// A fence signal while submissions are being settled behind the title:
/// true if it was put behind them (made when they have run).
pub(crate) fn signal_behind(fence: usize, value: u64) -> bool {
    if !behind() {
        return false;
    }
    let mut state = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
    if state.items.is_empty() && !state.busy {
        return false;
    }
    state.pushed_seq += 1;
    state.items.push_back(Behind::Signal { fence, value });
    drop(state);
    BEHIND_CHANGED.notify_all();
    true
}

/// Lets `thing` go once no submission with the GPU can read it any more:
/// at once without `XH_GPU_ASYNC`; with it, when the run being encoded now
/// has been settled (a Metal buffer the heap's entries pointed at is named
/// to no command buffer: nothing but this keeps it alive for one).
pub(crate) fn let_go_later<T: 'static>(thing: T) {
    if !behind() {
        return;
    }
    let mut state = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
    let after = state.pushed + 1;
    state.dead.push((after, Dead(Box::new(thing))));
}

/// The stamp a thing retired now carries ([`retire`]): the number of runs handed
/// to the settling thread so far, plus one for a run that may be being encoded
/// right now (as [`let_go_later`] counts). Runs, not `pushed_seq`: that one also
/// counts fence signals, and the run being encoded has no number yet, so "the
/// latest sequence number plus one" could be a signal's and leave that run out.
/// 0 without `XH_GPU_ASYNC` (every run is waited for before its call returns).
pub(crate) fn retire_stamp() -> u64 {
    if !behind() {
        return 0;
    }
    BEHIND.lock().unwrap_or_else(|e| e.into_inner()).pushed + 1
}

/// Runs the settling thread has finished (their command buffers completed),
/// in the numbering of [`retire_stamp`]. With nothing handed over left and no
/// run being encoded, a stamp of one more than the runs handed over is reached
/// too: the run it allowed for does not exist. Without `XH_GPU_ASYNC` every stamp
/// is 0 and so is this (stamps compare by wrapping difference: the largest number
/// would read as one BEFORE 0).
pub(crate) fn retire_settled() -> u64 {
    if !behind() {
        return 0;
    }
    let state = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
    if state.items.is_empty() && !state.busy && ONE_RUN.try_lock().is_ok() {
        return state.pushed + 1;
    }
    state.settled
}

/// Runs handed over so far (0 without `XH_GPU_ASYNC`).
fn runs_pushed() -> u64 {
    if !behind() {
        return 0;
    }
    BEHIND.lock().unwrap_or_else(|e| e.into_inner()).pushed
}

/// Sequence-tagged retirement and its self-check (Track 2 of
/// `HANDOFF-PATH-B-33MS.md`), both off by default.
///
/// `XH_GPU_RETIRE_SEQ=1`: what the backend gives back for reuse on a count of
/// frames alone is also held until the runs that may have named it have been
/// settled ([`retire_stamp`], [`retire_settled`]). Of the retire paths, only the
/// direct-bind ids ([`super::direct::sweep`]) were frame-counted: the residency
/// removals of the heap mirrors, the arena and the texture heaps already wait
/// for the command buffers' completion (`in_flight::barrier_serial`), and
/// [`let_go_later`] for the runs'. With the present waiting for the whole frame
/// (the default) a frame count was enough: at the present nothing is with the
/// GPU. With `XH_GPU_PRESENT_DRAIN=0` the GPU may hold up to two frames' work
/// when the once-a-frame sweep runs, and an id the title freed two frames ago
/// (`FREED_GRACE`) could be given to another view under work that reads it.
///
/// `XH_GPU_RETIRE_CHECK=1`: counts (and says the first few of) removals and
/// recyclings of something whose last use may not have settled yet. Does not
/// change what is removed. Zero is the pass mark.
///
/// Either switch, or `XH_GPU_PRESENT_DRAIN=0`, also turns on the overlap
/// counters (`behind_cap_wait_ms`, `title_between_ms`, ...: one line of their
/// own, `Metal overlap`).
pub(crate) mod retire {
    use std::collections::VecDeque;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(crate) fn seq_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = !cfg!(test) && std::env::var("XH_GPU_RETIRE_SEQ").is_ok_and(|v| v.trim() == "1");
            if on {
                eprintln!("[xhost] XH_GPU_RETIRE_SEQ=1: ids given back on a count of frames also wait for the runs that may name them to settle");
            }
            on
        })
    }

    pub(crate) fn check_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = !cfg!(test) && std::env::var("XH_GPU_RETIRE_CHECK").is_ok_and(|v| v.trim() == "1");
            if on {
                eprintln!("[xhost] XH_GPU_RETIRE_CHECK=1: removals of what in-flight work may still use are counted (retire_check_violations; 0 passes)");
            }
            on
        })
    }

    /// The overlap counters are kept (a few clock reads a submission).
    pub(crate) fn counters_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            !cfg!(test)
                && (seq_on()
                    || check_on()
                    || std::env::var("XH_GPU_PRESENT_DRAIN").is_ok_and(|v| v.trim() == "0")
                    || std::env::var("XH_GPU_OVERLAP_STATS").is_ok_and(|v| v.trim() == "1"))
        })
    }

    /// Things waiting to be given back, each with the stamp it must see
    /// settled and the frame it was retired in. Stamps are pushed in an order
    /// that does not go down (they are read from one counter that only grows);
    /// [`Queue::release`] gives back from the front up to the first one not
    /// settled. Compared by wrapping difference, so a counter that wrapped
    /// round still orders right.
    pub(crate) struct Queue<T> {
        items: VecDeque<(u64, u64, T)>,
    }

    impl<T> Default for Queue<T> {
        fn default() -> Self {
            Queue {
                items: VecDeque::new(),
            }
        }
    }

    /// `a` is at or before `b` in a numbering that may wrap round.
    pub(crate) fn reached(stamp: u64, settled: u64) -> bool {
        settled.wrapping_sub(stamp) as i64 >= 0
    }

    impl<T> Queue<T> {
        pub(crate) fn push(&mut self, stamp: u64, frame: u64, thing: T) {
            self.items.push_back((stamp, frame, thing));
        }

        /// What `settled` lets go, oldest first.
        pub(crate) fn release(&mut self, settled: u64) -> Vec<T> {
            let mut out = Vec::new();
            while self
                .items
                .front()
                .is_some_and(|&(stamp, ..)| reached(stamp, settled))
            {
                if let Some((_, _, thing)) = self.items.pop_front() {
                    out.push(thing);
                }
            }
            out
        }

        pub(crate) fn len(&self) -> usize {
            self.items.len()
        }

        /// Frames the oldest waiting thing has waited at `frame` (0: none waits).
        pub(crate) fn oldest_age(&self, frame: u64) -> u64 {
            self.items
                .front()
                .map_or(0, |&(_, at, _)| frame.saturating_sub(at))
        }
    }

    /// Things retired into a queue, given back from one, the longest a queue
    /// was, the oldest wait in frames at the last look.
    pub(crate) static RETIRED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static RELEASED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LONGEST: AtomicU64 = AtomicU64::new(0);
    pub(crate) static OLDEST_FRAMES: AtomicU64 = AtomicU64::new(0);
    /// `XH_GPU_RETIRE_CHECK`: removals of something whose last use may not
    /// have settled; page mappings made at once while runs were unsettled.
    pub(crate) static VIOLATIONS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static MAPPINGS_UNDER_WORK: AtomicU64 = AtomicU64::new(0);

    /// After a queue was pushed to and released from.
    pub(crate) fn note_queue(retired: usize, released: usize, len: usize, oldest: u64) {
        RETIRED.fetch_add(retired as u64, Relaxed);
        RELEASED.fetch_add(released as u64, Relaxed);
        LONGEST.fetch_max(len as u64, Relaxed);
        OLDEST_FRAMES.store(oldest, Relaxed);
    }

    /// `XH_GPU_RETIRE_CHECK`: one removal or recycling under work that may use it.
    pub(crate) fn violation(what: &'static str, stamp: u64, settled: u64) {
        let n = VIOLATIONS.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                n,
                what,
                stamp,
                settled,
                frame = super::C.frames.load(Relaxed),
                "XH_GPU_RETIRE_CHECK: removed or recycled while work that may use it had not settled (so far)"
            );
        }
    }

    /// Ids that came out of the retire queue named again since, under runs not
    /// all settled: sent back to wait (`direct::sweep`).
    pub(crate) static NAMED_AGAIN: AtomicU64 = AtomicU64::new(0);
    /// Ids' mirror entries whose let-go (`heaps::unkeep_inactive_ids`) waited for
    /// the runs of their last table bind to settle.
    pub(crate) static UNKEEP_WAITED: AtomicU64 = AtomicU64::new(0);

    /// Runs handed over at the start of each of the last 16 frames (the
    /// stats' frame count), for [`stamp_of_frame`]: kept with the check or the
    /// gate on.
    static AT_FRAME: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

    /// A frame begins (`stats::frame`, after its count went up).
    pub(crate) fn note_frame(frame: u64) {
        if check_on() || seq_on() {
            AT_FRAME[(frame % 16) as usize].store(super::runs_pushed(), Relaxed);
        }
    }

    /// The stamp of what a record written in frame `named` may have been used
    /// by: a list is replayed in the frame it was recorded in or the next
    /// (the rule `ID_GRACE` rests on), so by the start of frame `named + 2`
    /// all of it was handed over. None: that is more than 15 frames ago (it
    /// has settled long since, the present bounds the lag to two frames) or
    /// not reached yet (then everything handed over so far counts).
    pub(crate) fn stamp_of_frame(named: u64, now: u64) -> Option<u64> {
        let end = named + 2;
        if end > now {
            return Some(super::retire_stamp());
        }
        if now - end >= 16 {
            return None;
        }
        Some(AT_FRAME[(end % 16) as usize].load(Relaxed))
    }

    /// `XH_GPU_RETIRE_CHECK`: a page mapping is made at once (not behind the
    /// lists a queue holds) while runs are with the settling thread: work
    /// already given to the GPU reads through the new pages.
    pub(crate) fn mapping_at_once() {
        if check_on() && super::behind_pending() {
            MAPPINGS_UNDER_WORK.fetch_add(1, Relaxed);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{Queue, reached};

        #[test]
        fn a_queue_gives_back_in_order_up_to_the_settled_stamp() {
            let mut q = Queue::default();
            q.push(3, 10, 'a');
            q.push(3, 10, 'b');
            q.push(5, 11, 'c');
            q.push(9, 12, 'd');
            assert!(q.release(2).is_empty());
            assert_eq!(q.release(4), vec!['a', 'b']);
            assert_eq!(q.len(), 2);
            assert_eq!(q.oldest_age(15), 4);
            assert_eq!(q.release(8), vec!['c']);
            assert_eq!(q.release(9), vec!['d']);
            assert_eq!(q.len(), 0);
            assert_eq!(q.oldest_age(15), 0);
        }

        #[test]
        fn a_queue_stops_at_the_first_unsettled_stamp() {
            // (Stamps do not go down as pushed; one that did would wait for the
            // one before it, never be given back early.)
            let mut q = Queue::default();
            q.push(4, 0, 1);
            q.push(2, 0, 2);
            assert!(q.release(3).is_empty());
            assert_eq!(q.release(4), vec![1, 2]);
        }

        #[test]
        fn stamps_order_across_a_wrap() {
            assert!(reached(u64::MAX - 1, u64::MAX));
            assert!(reached(u64::MAX, 2));
            assert!(!reached(2, u64::MAX));
            let mut q = Queue::default();
            q.push(u64::MAX - 1, 0, 'a');
            q.push(u64::MAX, 0, 'b');
            q.push(1, 0, 'c');
            assert_eq!(q.release(u64::MAX - 1), vec!['a']);
            assert_eq!(q.release(0), vec!['b']);
            assert_eq!(q.release(1), vec!['c']);
        }

        #[test]
        fn a_zero_stamp_is_settled_at_once() {
            // (Without `XH_GPU_ASYNC` the stamp is 0 and so is what is settled.
            // The largest number is not "everything": by wrapping difference it is
            // just before 0.)
            let mut q = Queue::default();
            q.push(0, 0, ());
            assert!(q.release(u64::MAX).is_empty());
            assert_eq!(q.release(0).len(), 1);
        }
    }
}

/// Where the title's presenting thread spends a frame (`title_between_ms`,
/// `title_execute_ms`, `title_released_ms`, `title_present_ms` on the
/// `Metal overlap` line, with [`retire::counters_on`]): inside the backend's
/// three calls that take time (a submission, a fence signal that lets held
/// lists run, a present) and between them, which is the title's own code on
/// that thread (taken from the replay session's `wt/replay2`). Counted only on
/// the thread that presents; the four add up to its whole frame. With the
/// present's wait off, a frame that does not shorten puts the time here or in
/// `behind_cap_wait_ms`.
pub(crate) mod on_thread {
    use super::{C, add};
    use std::cell::Cell;
    thread_local! {
        static PRESENTS: Cell<bool> = const { Cell::new(false) };
        static LEFT: Cell<Option<std::time::Instant>> = const { Cell::new(None) };
        static DEPTH: Cell<u32> = const { Cell::new(0) };
    }
    #[derive(Clone, Copy)]
    pub(crate) enum Call {
        Execute,
        Released,
        Present,
    }
    pub(crate) struct Inside(Call, std::time::Instant, bool);

    /// The backend is entered (nested calls count once, as the outer one).
    pub(crate) fn enter(call: Call) -> Option<Inside> {
        if !super::retire::counters_on() {
            return None;
        }
        let now = std::time::Instant::now();
        if matches!(call, Call::Present) {
            PRESENTS.set(true);
        }
        let outer = DEPTH.replace(DEPTH.get() + 1) == 0;
        if outer
            && PRESENTS.get()
            && let Some(left) = LEFT.get()
        {
            add(&C.title_between_micros, (now - left).as_micros() as u64);
        }
        Some(Inside(call, now, outer))
    }

    impl Drop for Inside {
        fn drop(&mut self) {
            DEPTH.set(DEPTH.get().saturating_sub(1));
            if !self.2 || !PRESENTS.get() {
                return;
            }
            let now = std::time::Instant::now();
            let counter = match self.0 {
                Call::Execute => &C.title_execute_micros,
                Call::Released => &C.title_released_micros,
                Call::Present => &C.title_present_micros,
            };
            add(counter, (now - self.1).as_micros() as u64);
            LEFT.set(Some(now));
        }
    }
}

fn settler(host: &'static Host) {
    SETTLER.set(true);
    xenora_host::services::thread::qos::helper_thread("xh-gpu-settle");
    let _ = host;
    loop {
        let item = {
            let mut state = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(item) = state.items.pop_front() {
                    state.busy = true;
                    break item;
                }
                state = BEHIND_CHANGED
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };
        let mut ran = false;
        // (With the overlap counters: the settling thread's own CPU time,
        // `settle_cpu_ms`: its waits for command buffers look at their status in
        // a loop, on a core the replay could have had.)
        let cpu_started = retire::counters_on().then(thread_cpu_nanos);
        autoreleasepool(|_| match item {
            Behind::Run(Sent(mut run)) => {
                run.flush();
                run.bottom_writes();
                ran = true;
            }
            Behind::Signal { fence, value } => {
                let _ = crate::fence::signal(fence as This, value);
            }
        });
        let dead: Vec<Dead> = {
            let mut state = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
            state.busy = false;
            state.settled += u64::from(ran);
            state.settled_seq += 1;
            let settled = state.settled;
            let (free, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut state.dead)
                .into_iter()
                .partition(|(after, _)| *after <= settled);
            state.dead = keep;
            free.into_iter().map(|(_, dead)| dead).collect()
        };
        if let Some(cpu_started) = cpu_started {
            add(
                &C.settle_cpu_micros,
                thread_cpu_nanos().saturating_sub(cpu_started) / 1000,
            );
        }
        // Wake present/fence waiters BEFORE releasing retired Metal objects
        // (`larp-amd` `LARP_OPT_RELEASE_HELD` / `larp-reaper` pattern).
        BEHIND_CHANGED.notify_all();
        reap_dead(dead);
    }
}

/// `XH_GPU_REAPER` (default on; `0`/`off` disables): offloads settled
/// `MTLBuffer`/`MTLTexture`/`MTLHeap` drops from the GPU settling thread onto
/// a bounded background E-core reaper thread (`xh-reaper`), ported from
/// `larp-amd`'s `LARP_OPT_RELEASE_HELD`.
fn reaper_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !cfg!(test)
            && std::env::var("XH_GPU_REAPER")
                .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
    })
}

pub(crate) static REAPED_BATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static REAPED_ITEMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn reaper_tx() -> Option<&'static std::sync::mpsc::SyncSender<Vec<Dead>>> {
    static TX: std::sync::OnceLock<Option<std::sync::mpsc::SyncSender<Vec<Dead>>>> =
        std::sync::OnceLock::new();
    TX.get_or_init(|| {
        if !reaper_on() {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<Dead>>(64);
        std::thread::Builder::new()
            .name("xh-reaper".to_owned())
            .spawn(move || {
                xenora_host::services::thread::qos::helper_thread("xh-reaper");
                while let Ok(batch) = rx.recv() {
                    let n = batch.len() as u64;
                    autoreleasepool(|_| drop(batch));
                    REAPED_BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    REAPED_ITEMS.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
                }
            })
            .ok()?;
        Some(tx)
    })
    .as_ref()
}

fn reap_dead(dead: Vec<Dead>) {
    if dead.is_empty() {
        return;
    }
    if let Some(tx) = reaper_tx() {
        match tx.try_send(dead) {
            Ok(()) => return,
            Err(
                std::sync::mpsc::TrySendError::Full(batch)
                | std::sync::mpsc::TrySendError::Disconnected(batch),
            ) => {
                autoreleasepool(|_| drop(batch));
                return;
            }
        }
    }
    autoreleasepool(|_| drop(dead));
}

fn run_parts(host: &'static Host, lists: &mut std::collections::VecDeque<Part>, mut past: bool) {
    let _g0 = super::g0::scope(super::g0::LISTS);
    let started = std::time::Instant::now();
    let cpu_started = thread_cpu_nanos();
    replay_class();
    // (`XH_WORKGROUP=1`: the replaying thread is a member of the frame's work interval.)
    xenora_host::services::thread::workgroup::join_current("replay");
    // (With the overlap counters: on which kind of core the replay's CPU time ran.)
    let levels_started = retire::counters_on().then(thread_levels).flatten();
    while !lists.is_empty() {
        let mut stopped = false;
        // (With the counting-only mode the guard marks a run in progress.)
        let _one = one_run();
        let _mark = if _one.is_none() {
            ONE_RUN.try_lock().ok()
        } else {
            None
        };
        autoreleasepool(|_| {
            let mut run = {
                let _g0 = super::g0::scope(super::g0::RUN_NEW);
                Run::new(host)
            };
            while !lists.is_empty() {
                let outcome = {
                    let head = &lists[0];
                    let tail: Vec<(&Recording, usize)> = lists
                        .iter()
                        .skip(1)
                        .map(|p| (&p.recording, p.next))
                        .collect();
                    run.list_from(
                        &head.recording,
                        head.next,
                        std::mem::replace(&mut past, false),
                        &tail,
                    )
                };
                match outcome {
                    None => {
                        lists.pop_front();
                    }
                    Some(at) => {
                        if let Some(part) = lists.front_mut() {
                            part.next = at;
                        }
                        stopped = true;
                        break;
                    }
                }
            }
            {
                let _g0 = super::g0::scope(super::g0::CLEAR);
                run.flush_clears();
            }
            let _g0 = super::g0::scope(super::g0::FINISH_BEHIND);
            run.finish_behind();
        });
        if stopped
            && lists
                .front()
                .and_then(Part::wait)
                .is_some_and(|wait| !wait.met())
        {
            break;
        }
    }
    add(&C.exec_micros, started.elapsed().as_micros() as u64);
    add(
        &C.exec_cpu_micros,
        thread_cpu_nanos().saturating_sub(cpu_started) / 1000,
    );
    if let (Some(before), Some(after)) =
        (levels_started, levels_started.and_then(|_| thread_levels()))
    {
        // (Mach time units are 125/3 ns on this hardware.)
        let micros = |ticks: u64| ticks * 125 / 3 / 1000;
        add(
            &C.exec_fast_micros,
            micros(after[0].time.saturating_sub(before[0].time)),
        );
        add(
            &C.exec_slow_micros,
            micros(after[1].time.saturating_sub(before[1].time)),
        );
        add(
            &C.exec_fast_instructions,
            after[0].instructions.saturating_sub(before[0].instructions),
        );
        add(
            &C.exec_slow_instructions,
            after[1].instructions.saturating_sub(before[1].instructions),
        );
        add(
            &C.exec_fast_cycles,
            after[0].cycles.saturating_sub(before[0].cycles),
        );
        add(
            &C.exec_slow_cycles,
            after[1].cycles.saturating_sub(before[1].cycles),
        );
    }
}

/// `XH_GPU_REPLAY_QOS=1` (off by default): a thread that replays lists asks, at its
/// first replay, for the scheduler's interactive class (the title's threads are of
/// the default class unless `XH_QOS=1`), so that with more threads ready than there
/// are performance cores the replay is not the one moved to an efficiency core.
/// Tried once on 2026-11-30 beside other sessions' work, where the runs' spread hid
/// any effect (`CHAT.md` entry 112); `lists_cpu_fast_ms` and `lists_cpu_slow_ms`
/// now say directly where the replay ran. `XH_QOS_SPLIT=1` turns it on too, and the
/// thread then keeps the class whatever the title sets for it (a title thread that
/// replays has an override another thread started on it ended first); the call's
/// answer and the thread's scheduled priority after it are said once a thread.
fn replay_class() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    thread_local! {
        static ASKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if !*ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_REPLAY_QOS").is_ok_and(|v| v.trim() == "1") || xenora_host::services::thread::qos::split_on();
        if on {
            eprintln!("[xhost] XH_GPU_REPLAY_QOS=1 (or XH_QOS_SPLIT=1): threads that replay lists ask for the interactive class");
        }
        on
    }) || ASKED.replace(true)
    {
        return;
    }
    if let Some((said, priority)) = xenora_host::services::thread::replay_thread_enter() {
        eprintln!(
            "[xhost] XH_GPU_REPLAY_QOS: a replaying thread asked for the interactive class (answer {said}, scheduled priority now {priority})"
        );
    }
}

/// What this thread has run so far on one kind of core: instructions, cycles and
/// time (user and system, in Mach time units).
#[derive(Clone, Copy, Default)]
struct Level {
    instructions: u64,
    cycles: u64,
    time: u64,
}

/// This thread's counts on the performance cores (`[0]`) and on the efficiency
/// cores (`[1]`), from the kernel (`proc_pidinfo`, flavour `PROC_PIDTHREADCOUNTS`,
/// 34: one record of five 64-bit counts per performance level after an 8-byte
/// head, levels in the order of `hw.perflevel*`). `None` where the kernel does not
/// answer in that shape. With `XH_GPU_OVERLAP_STATS=1` the replay of the lists is
/// measured with it (`lists_cpu_fast_ms`, `lists_cpu_slow_ms`, instructions and
/// cycles on the "Metal overlap" line): the replay's CPU time for the same lists
/// grew by half whenever it stopped waiting for the GPU (59 to 91 ms a frame in the
/// city, runs `pb_q0`, `pb_q1`), and this says whether it then ran more
/// instructions or the same ones on slower cores or at a lower clock.
fn thread_levels() -> Option<[Level; 2]> {
    unsafe extern "C" {
        fn proc_pidinfo(pid: i32, flavor: i32, arg: u64, buffer: *mut u8, size: i32) -> i32;
        fn pthread_threadid_np(thread: usize, id: *mut u64) -> i32;
        fn getpid() -> i32;
    }
    const THREAD_COUNTS: i32 = 34;
    let mut words = [0u64; 11];
    let mut id = 0u64;
    // SAFETY: libc calls that fill the given buffers, which are as large as said.
    let got = unsafe {
        if pthread_threadid_np(0, &mut id) != 0 {
            return None;
        }
        proc_pidinfo(getpid(), THREAD_COUNTS, id, words.as_mut_ptr().cast(), 88)
    };
    if got != 88 || words[0] & 0xffff != 2 {
        return None;
    }
    let level = |at: usize| Level {
        instructions: words[at],
        cycles: words[at + 1],
        time: words[at + 2] + words[at + 3],
    };
    Some([level(1), level(6)])
}

/// The CPU time this thread has used, in nanoseconds: beside the elapsed
/// time of a replay (`lists_ms`) it says how much of it was waiting (a lock
/// another thread held, a page the kernel had to bring back) and how much was
/// work (`lists_cpu_ms`).
fn thread_cpu_nanos() -> u64 {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock_id: u32) -> u64;
    }
    /// `CLOCK_THREAD_CPUTIME_ID` of `<time.h>` on macOS.
    const THREAD_CPUTIME: u32 = 16;
    // SAFETY: a libc call that takes a number and returns one.
    unsafe { clock_gettime_nsec_np(THREAD_CPUTIME) }
}

/// `XH_GPU_RUNNER=1` (off by default): the title's submitting thread does not
/// replay its lists itself. `ExecuteCommandLists` puts the submission behind
/// what is held ([`HOLDING`]) and returns; one thread of the backend's, the
/// runner, runs what is held in the order it came (by [`release`], as the
/// thread that submitted did before), so the title records its next lists
/// while the earlier ones are encoded. Why: the title alone (`XH_GPU=null`)
/// makes 20 frames a second in the city, with the renderer about 5, and of a
/// frame of 203 ms its submitting thread spent 186 replaying lists (run
/// hn_boot2).
/// What keeps the order: a fence signal and a page mapping asked of a queue go
/// behind everything held, of any queue (they came after it); a present, a
/// CPU read of what the GPU wrote and a mapping made at once wait until the
/// runner has gone through all that was held when they came
/// ([`runner_drain`]). Only the runner runs what is held then (no timer
/// thread, and the title's threads only wake it).
/// Tried and taken out again (run hn_run2): the present put behind what is
/// held too, so that the title is a frame ahead. The world's first pictures
/// came up dark and hazy (the mural wall) and the GPU gave up four command
/// buffers within 75 s: with the title a frame ahead, what the replay reads
/// of the title's memory when it encodes is a frame newer than the lists.
fn runner_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !cfg!(test) && std::env::var("XH_GPU_RUNNER").is_ok_and(|v| v.trim() == "1"))
}

/// `asked`: counted up by everything that gives the runner something to look
/// at; `done`: the count the runner's last finished pass began with.
struct Runner {
    asked: u64,
    done: u64,
    spawned: bool,
}
static RUNNER: std::sync::Mutex<Runner> = std::sync::Mutex::new(Runner {
    asked: 0,
    done: 0,
    spawned: false,
});
static RUNNER_CHANGED: std::sync::Condvar = std::sync::Condvar::new();
thread_local! {
    /// This is the runner's thread.
    static RUNNER_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Something was put behind what is held: the runner looks (and is started
/// with the first).
fn runner_kick(host: &'static Host) {
    let mut runner = RUNNER.lock().unwrap_or_else(|e| e.into_inner());
    runner.asked += 1;
    if !std::mem::replace(&mut runner.spawned, true) {
        let _ = std::thread::Builder::new()
            .name("xh-gpu-runner".to_owned())
            .spawn(move || runner_loop(host));
    }
    drop(runner);
    RUNNER_CHANGED.notify_all();
}

/// As [`runner_kick`], from where there is no host at hand: nothing if the
/// runner was never started (nothing is held then).
fn runner_poke() {
    let mut runner = RUNNER.lock().unwrap_or_else(|e| e.into_inner());
    if runner.spawned {
        runner.asked += 1;
        drop(runner);
        RUNNER_CHANGED.notify_all();
    }
}

fn runner_loop(host: &'static Host) {
    RUNNER_THREAD.set(true);
    loop {
        // Until something asks; every 50 ms what is held too long is run past
        // its wait (as the timer thread does without the runner).
        let (snapshot, force) = {
            let mut runner = RUNNER.lock().unwrap_or_else(|e| e.into_inner());
            let mut timed_out = false;
            while runner.asked == runner.done && !timed_out {
                let (guard, timeout) = RUNNER_CHANGED
                    .wait_timeout(runner, std::time::Duration::from_millis(50))
                    .unwrap_or_else(|e| e.into_inner());
                runner = guard;
                timed_out = timeout.timed_out();
            }
            (runner.asked, runner.asked == runner.done)
        };
        if HOLDING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|h| !h.items.is_empty())
        {
            release(host, force);
        }
        let mut runner = RUNNER.lock().unwrap_or_else(|e| e.into_inner());
        runner.done = runner.done.max(snapshot);
        drop(runner);
        RUNNER_CHANGED.notify_all();
    }
}

/// Waits until the runner has gone through everything that was held when
/// this was called (what still waits for a memory value stays held, as it
/// does without the runner). Nothing on the runner's own thread, on the
/// settling thread (the runner may be waiting for it) or without the runner.
pub(crate) fn runner_drain() {
    if !runner_on() || RUNNER_THREAD.get() || SETTLER.get() {
        return;
    }
    let mut runner = RUNNER.lock().unwrap_or_else(|e| e.into_inner());
    if !runner.spawned {
        return;
    }
    runner.asked += 1;
    let mine = runner.asked;
    RUNNER_CHANGED.notify_all();
    let started = std::time::Instant::now();
    while runner.done < mine {
        runner = RUNNER_CHANGED
            .wait(runner)
            .unwrap_or_else(|e| e.into_inner());
    }
    add(&C.runner_drains, 1);
    add(&C.runner_drain_micros, started.elapsed().as_micros() as u64);
}

/// Runs what is held and can run now: the first thing each queue holds, if
/// it is a signal or lists whose value has come (`force`: or that were
/// held for [`GIVEN_UP`]), then what that lets run, until nothing more can.
fn release(host: &'static Host, force: bool) {
    loop {
        let next = {
            let mut holding = HOLDING.lock().unwrap_or_else(|e| e.into_inner());
            let Some(holding) = holding.as_mut() else {
                return;
            };
            let mut first = std::collections::HashSet::new();
            let mut pick = None;
            for (i, held) in holding.items.iter().enumerate() {
                if !first.insert(held.queue) || holding.busy.contains(&held.queue) {
                    continue;
                }
                let (ready, given_up) = match &held.item {
                    HeldItem::Signal { .. } => (true, false),
                    HeldItem::Pages { .. } => (true, false),
                    HeldItem::Run { lists } => {
                        let met = lists
                            .front()
                            .and_then(Part::wait)
                            .is_none_or(|wait| wait.met());
                        (met, !met && force && held.at.elapsed() > GIVEN_UP)
                    }
                };
                if ready || given_up {
                    pick = Some((i, given_up));
                    break;
                }
            }
            pick.and_then(|(i, given_up)| holding.items.remove(i).map(|held| (i, given_up, held)))
                .inspect(|(_, _, held)| {
                    holding.busy.insert(held.queue);
                })
        };
        let Some((index, given_up, held)) = next else {
            return;
        };
        let mut back = None;
        match held.item {
            HeldItem::Run { mut lists } => {
                add(&C.value_wait_micros, held.at.elapsed().as_micros() as u64);
                if given_up {
                    add(&C.waits_given_up, 1);
                }
                run_parts(host, &mut lists, given_up);
                if !lists.is_empty() {
                    back = Some(Held {
                        queue: held.queue,
                        at: std::time::Instant::now(),
                        item: HeldItem::Run { lists },
                    });
                }
            }
            HeldItem::Signal { fence, value } => {
                if !signal_behind(fence, value) {
                    let _ = crate::fence::signal(fence as This, value);
                }
            }
            HeldItem::Pages { ranges } => map_pages(&ranges),
        }
        if let Some(holding) = HOLDING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // (What is left of it stays ahead of what its queue was given
            // after it: nothing of that queue was taken meanwhile.)
            if let Some(back) = back {
                let at = index.min(holding.items.len());
                holding.items.insert(at, back);
            }
            holding.busy.remove(&held.queue);
        }
    }
}

/// A fence signal on `queue`: true if it was put behind what the queue
/// holds (it is made when that has run).
pub(crate) fn signal_held(queue: usize, fence: usize, value: u64) -> bool {
    let mut holding = HOLDING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(holding) = holding.as_mut() else {
        return false;
    };
    // (`XH_GPU_RUNNER`: behind what any queue holds: the submissions before
    // this signal may not have been run yet.)
    let behind = if runner_on() {
        !holding.busy.is_empty() || !holding.items.is_empty()
    } else {
        holding.busy.contains(&queue) || holding.items.iter().any(|held| held.queue == queue)
    };
    if !behind {
        return false;
    }
    holding.items.push_back(Held {
        queue,
        at: std::time::Instant::now(),
        item: HeldItem::Signal { fence, value },
    });
    true
}

/// Makes page mappings now (the page mappers the runtime gave the device).
pub(crate) fn map_pages(ranges: &[(u64, u64, u64)]) {
    // (After the submissions before them have run, as on the queue.)
    behind_drain();
    let ok = match (
        crate::resource::many_page_mapper(),
        crate::resource::page_mapper(),
    ) {
        (Some(many), _) => many(ranges),
        (None, Some(map)) => ranges
            .iter()
            .fold(true, |ok, &(to, from, len)| map(to, from, len) && ok),
        (None, None) => false,
    };
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("a page mapping failed"));
    }
}

/// Page mappings asked of `queue`: true if they were put behind what the
/// queue holds (they are made when that has run). `XH_GPU_PAGES_HELD=0`:
/// never, as before (made at once, ahead of the lists held).
pub(crate) fn pages_held(queue: usize, ranges: &[(u64, u64, u64)]) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    add(&C.page_mappings, 1);
    if !*ON.get_or_init(|| std::env::var("XH_GPU_PAGES_HELD").map_or(true, |v| v != "0")) {
        retire::mapping_at_once();
        return false;
    }
    let mut guard = HOLDING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(holding) = guard.as_mut() else {
        drop(guard);
        retire::mapping_at_once();
        return false;
    };
    let behind = if runner_on() {
        !holding.busy.is_empty() || !holding.items.is_empty()
    } else {
        holding.busy.contains(&queue) || holding.items.iter().any(|held| held.queue == queue)
    };
    if !behind {
        drop(guard);
        retire::mapping_at_once();
        return false;
    }
    add(&C.page_mappings_held, 1);
    holding.items.push_back(Held {
        queue,
        at: std::time::Instant::now(),
        item: HeldItem::Pages {
            ranges: ranges.to_vec(),
        },
    });
    drop(guard);
    if runner_on() {
        runner_poke();
    }
    true
}

/// A fence was signalled or a frame presented: what waited for that runs.
pub(crate) fn released(host: &'static Host) {
    let _inside = on_thread::enter(on_thread::Call::Released);
    if runner_on() {
        runner_kick(host);
        return;
    }
    if HOLDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|h| !h.items.is_empty())
    {
        release(host, false);
    }
}

/// `ExecuteCommandLists` on `queue`: the lists of one submission, in order;
/// run now as far as their waits for memory values allow, the rest held
/// ([`HeldItem`]).
pub(crate) fn execute(host: &'static Host, queue: usize, lists: &[This]) {
    if super::heaps::front_hold::on() && !super::direct::ever_picked() {
        super::heaps::front_hold::op(
            C.frames.load(std::sync::atomic::Ordering::Relaxed) as u32,
            format!(
                "SUBMIT queue {queue:#x} lists {} on {:?}",
                lists.len(),
                std::thread::current().id()
            ),
        );
    }
    let _inside = on_thread::enter(on_thread::Call::Execute);
    add(&C.submissions, 1);
    add(&C.lists, lists.len() as u64);
    let mut all: std::collections::VecDeque<Part> = lists
        .iter()
        .filter_map(|&list| {
            Some(Part {
                recording: crate::list::take_recording(list)?,
                next: 0,
            })
        })
        .collect();
    if wait_log() {
        let waits = |part: &Part| -> Vec<(usize, String, bool)> {
            part.recording
                .ops
                .iter()
                .enumerate()
                .filter_map(|(at, op)| match op {
                    Op::Wait(wait) => Some((at, format!("{:#x}", wait.address()), wait.met())),
                    _ => None,
                })
                .collect()
        };
        if all.iter().any(|part| !waits(part).is_empty()) {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            WAITED.lock().unwrap_or_else(|e| e.into_inner()).extend(
                all.iter()
                    .flat_map(|part| part.recording.ops.iter())
                    .filter_map(|op| match op {
                        Op::Wait(wait) => Some(wait.address()),
                        _ => None,
                    }),
            );
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 600 {
                let shape: Vec<String> = all
                    .iter()
                    .map(|part| format!("{}w{:?}", part.recording.ops.len(), waits(part)))
                    .collect();
                tracing::info!(queue = format_args!("{queue:#x}"), thread = ?std::thread::current().id(), lists = ?shape, "WAITLOG submission (ops of each list, and its waits: at op, address, met)");
            }
        }
    }
    if runner_on() && holds() {
        if !all.is_empty() {
            let mut guard = HOLDING.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .get_or_insert_with(Default::default)
                .items
                .push_back(Held {
                    queue,
                    at: std::time::Instant::now(),
                    item: HeldItem::Run { lists: all },
                });
            drop(guard);
            add(&C.runner_submissions, 1);
            runner_kick(host);
        }
        return;
    }
    let behind = holds() && {
        let mut guard = HOLDING.lock().unwrap_or_else(|e| e.into_inner());
        let holding = guard.get_or_insert_with(Default::default);
        holding.busy.contains(&queue) || holding.items.iter().any(|held| held.queue == queue)
    };
    // As far as the first wait that is not met (nothing of the queue's is
    // held ahead of this).
    if !behind {
        run_parts(host, &mut all, false);
    }
    if !all.is_empty() {
        add(&C.submissions_held, 1);
        let mut guard = HOLDING.lock().unwrap_or_else(|e| e.into_inner());
        let holding = guard.get_or_insert_with(Default::default);
        holding.items.push_back(Held {
            queue,
            at: std::time::Instant::now(),
            item: HeldItem::Run { lists: all },
        });
        if !std::mem::replace(&mut holding.timer, true) {
            // What is held too long is run from here.
            let _ = std::thread::Builder::new()
                .name("xh-gpu-held".to_owned())
                .spawn(move || {
                    loop {
                        std::thread::sleep(std::time::Duration::from_millis(50));
                        if HOLDING
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .as_ref()
                            .is_some_and(|h| !h.items.is_empty())
                        {
                            release(host, true);
                        }
                    }
                });
        }
    }
    if holds() {
        release(host, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::record::Recording;
    use crate::metal::test_host;
    use crate::metal::textures::read_texels;
    use crate::resource::ResourceDesc;
    use std::sync::Arc;

    fn texture(
        host: &Host,
        format: u32,
        width: u64,
        height: u32,
        flags: u32,
        memory: usize,
    ) -> Arc<HostTexture> {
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
            flags,
        };
        Arc::new(HostTexture::make(host, &desc, memory).unwrap())
    }

    fn whole(texture: &Arc<HostTexture>) -> Target {
        Target {
            texture: texture.clone(),
            view: texture.texture().clone(),
            format: texture.format.metal,
            level: 0,
            slice: 0,
            plane: 0,
        }
    }

    /// A recorded list runs in order: a clear, a copy of the cleared target
    /// into another texture, a read back of that into title memory, a
    /// memory copy of what was read back, and a bottom-of-pipe write, each
    /// seeing what the one before left.
    #[test]
    fn a_recording_runs_in_order_on_the_gpu() {
        let Some(host) = test_host() else { return };
        let target = texture(host, 28, 64, 32, 1, 0);
        let other = texture(host, 28, 64, 32, 1, 0);
        let mut read_back = vec![0u8; 4 * 256 + 32];
        let mut copied = vec![0u8; 16];
        let mut written = 0u64;
        let mut r = Recording::default();
        r.push(Op::ClearColor {
            target: Box::new(whole(&target)),
            color: [1.0, 0.0, 0.5, 1.0],
            rects: (0, 0),
        });
        r.push(Op::CopyTexture(Box::new(TextureCopy {
            dst: CopyEnd::Texture {
                texture: other.clone(),
                subresource: 0,
            },
            at: [8, 4, 0],
            src: CopyEnd::Texture {
                texture: target.clone(),
                subresource: 0,
            },
            source_box: Some([0, 0, 0, 16, 8, 1]),
        })));
        // Four rows of eight texels from (8, 4) of the copy, pitched 256.
        r.push(Op::CopyTexture(Box::new(TextureCopy {
            dst: CopyEnd::Memory {
                address: read_back.as_mut_ptr() as usize,
                format: 28,
                width: 8,
                height: 4,
                depth: 1,
                row_pitch: 256,
            },
            at: [0, 0, 0],
            src: CopyEnd::Texture {
                texture: other.clone(),
                subresource: 0,
            },
            source_box: Some([8, 4, 0, 16, 8, 1]),
        })));
        r.push(Op::CopyMemory {
            dst: copied.as_mut_ptr() as usize,
            src: read_back.as_ptr() as usize + 256,
            len: 16,
        });
        r.push(Op::Write {
            address: (&raw mut written) as u64,
            what: Written::Value(0x1122_3344_5566_7788),
            bytes: 8,
        });
        // A clear of two rectangles of the copy: those texels and no others.
        let rects = r.rects(&[
            Rect {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            },
            Rect {
                left: 20,
                top: 8,
                right: 200,
                bottom: 12,
            },
        ]);
        r.push(Op::ClearColor {
            target: Box::new(whole(&other)),
            color: [0.0, 0.0, 1.0, 0.0],
            rects,
        });
        run(host, &r);
        let read = |x, y| read_texels(host, &other.texture(), 0, 0, (x, y), (1, 1), 4).unwrap();
        assert_eq!(
            (read(3, 3), read(4, 3), read(3, 4)),
            (vec![0, 0, 255, 0], vec![0; 4], vec![0; 4])
        );
        assert_eq!(
            (
                read(20, 8),
                read(23, 11),
                read(19, 8),
                read(63, 11),
                read(63, 12)
            ),
            (
                vec![0, 0, 255, 0],
                vec![0, 0, 255, 0],
                vec![255, 0, 128, 255],
                vec![0, 0, 255, 0],
                vec![0; 4]
            )
        );
        let texel = [255, 0, 128, 255];
        assert_eq!(
            read_texels(host, &target.texture(), 0, 0, (63, 31), (1, 1), 4).unwrap(),
            texel
        );
        assert_eq!(
            read_texels(host, &other.texture(), 0, 0, (8, 4), (1, 1), 4).unwrap(),
            texel
        );
        assert_eq!(
            read_texels(host, &other.texture(), 0, 0, (23, 7), (1, 1), 4).unwrap(),
            texel
        );
        for row in 0..4 {
            assert_eq!(
                read_back[row * 256..row * 256 + 32],
                texel.repeat(8),
                "row {row}"
            );
        }
        assert_eq!(
            read_back[32..36],
            [0; 4],
            "the pitch's padding is not written"
        );
        assert_eq!(copied, texel.repeat(4));
        assert_eq!(written, 0x1122_3344_5566_7788);
    }

    /// Linear texels in title memory copied into a texture (an upload
    /// through `CopyTextureRegion`), block compressed and not; and a depth
    /// clear with stencil.
    #[test]
    fn memory_uploads_into_textures_and_depth_clears() {
        let Some(host) = test_host() else { return };
        // 16x8 RGBA8 in rows pitched 80 bytes, into (4, 4) of a 32x16 texture.
        let mut memory = vec![0u8; 80 * 7 + 64];
        for (i, b) in memory.iter_mut().enumerate() {
            *b = i as u8;
        }
        let to = texture(host, 28, 32, 16, 0, 0);
        let bc = texture(host, 77, 32, 16, 0, 0);
        let blocks: Vec<u8> = (0..16 * 8 * 2).map(|i| (i * 7) as u8).collect();
        let depth = texture(host, 44, 32, 16, 2, 0);
        let mut r = Recording::default();
        r.push(Op::CopyTexture(Box::new(TextureCopy {
            dst: CopyEnd::Texture {
                texture: to.clone(),
                subresource: 0,
            },
            at: [4, 4, 0],
            src: CopyEnd::Memory {
                address: memory.as_ptr() as usize,
                format: 28,
                width: 16,
                height: 8,
                depth: 1,
                row_pitch: 80,
            },
            source_box: None,
        })));
        // 32x8 texels of BC3: 8 blocks by 2, rows pitched 128, at (0, 8).
        r.push(Op::CopyTexture(Box::new(TextureCopy {
            dst: CopyEnd::Texture {
                texture: bc.clone(),
                subresource: 0,
            },
            at: [0, 8, 0],
            src: CopyEnd::Memory {
                address: blocks.as_ptr() as usize,
                format: 77,
                width: 32,
                height: 8,
                depth: 1,
                row_pitch: 128,
            },
            source_box: None,
        })));
        r.push(Op::ClearDepth {
            target: Box::new(whole(&depth)),
            flags: 3,
            depth: 0.25,
            stencil: 7,
            rects: (0, 0),
        });
        // Then the left half's depth alone, and a corner's stencil alone.
        let rects = r.rects(&[Rect {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        }]);
        r.push(Op::ClearDepth {
            target: Box::new(whole(&depth)),
            flags: 1,
            depth: 0.75,
            stencil: 0,
            rects,
        });
        let rects = r.rects(&[Rect {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        }]);
        r.push(Op::ClearDepth {
            target: Box::new(whole(&depth)),
            flags: 2,
            depth: 0.0,
            stencil: 9,
            rects,
        });
        // Out of the destination: not run.
        r.push(Op::CopyTexture(Box::new(TextureCopy {
            dst: CopyEnd::Texture {
                texture: to.clone(),
                subresource: 0,
            },
            at: [20, 4, 0],
            src: CopyEnd::Memory {
                address: memory.as_ptr() as usize,
                format: 28,
                width: 16,
                height: 8,
                depth: 1,
                row_pitch: 80,
            },
            source_box: None,
        })));
        run(host, &r);
        assert!(!to.stale(), "the host wrote it");
        // Depth and stencil of four texels: inside both rectangles, inside
        // the first only, and outside.
        let plane = |x: u32, y: u32, stencil: bool| -> Vec<u8> {
            use objc2_metal::{MTLBuffer, MTLDevice};
            objc2::rc::autoreleasepool(|_| {
                let bytes = if stencil { 1 } else { 4 };
                let buffer = host
                    .device
                    .newBufferWithLength_options(
                        bytes,
                        objc2_metal::MTLResourceOptions::StorageModeShared,
                    )
                    .unwrap();
                let commands = host.queue.commandBuffer().unwrap();
                let blit = commands.blitCommandEncoder().unwrap();
                // SAFETY: one texel of one plane into a buffer that holds it.
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                        &depth.texture(),
                        0,
                        0,
                        MTLOrigin { x: x as usize, y: y as usize, z: 0 },
                        MTLSize { width: 1, height: 1, depth: 1 },
                        &buffer,
                        0,
                        bytes,
                        bytes,
                        if stencil { MTLBlitOption::StencilFromDepthStencil } else { MTLBlitOption::DepthFromDepthStencil },
                    );
                }
                blit.endEncoding();
                commands.commit();
                commands.waitUntilCompleted();
                // SAFETY: a shared buffer of `bytes` bytes.
                unsafe {
                    std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u8>(), bytes)
                }
                .to_vec()
            })
        };
        let depth_at = |x, y| f32::from_le_bytes(plane(x, y, false).try_into().unwrap());
        assert_eq!(
            (depth_at(2, 2), depth_at(10, 10), depth_at(20, 10)),
            (0.75, 0.75, 0.25)
        );
        assert_eq!(
            (plane(2, 2, true), plane(10, 10, true), plane(20, 10, true)),
            (vec![9], vec![7], vec![7])
        );
        let got = read_texels(host, &to.texture(), 0, 0, (4, 4), (16, 8), 4).unwrap();
        for row in 0..8 {
            assert_eq!(
                got[row * 64..row * 64 + 64],
                memory[row * 80..row * 80 + 64],
                "row {row}"
            );
        }
        assert_eq!(
            read_texels(host, &to.texture(), 0, 0, (20, 4), (1, 1), 4).unwrap(),
            [0; 4]
        );
        // The compressed blocks, read back as blocks.
        let mut back = vec![0u8; 16 * 8 * 2];
        // SAFETY: two rows of eight 16-byte blocks.
        unsafe {
            bc.texture().getBytes_bytesPerRow_fromRegion_mipmapLevel(
                std::ptr::NonNull::new(back.as_mut_ptr().cast()).unwrap(),
                128,
                objc2_metal::MTLRegion {
                    origin: MTLOrigin { x: 0, y: 8, z: 0 },
                    size: MTLSize {
                        width: 32,
                        height: 8,
                        depth: 1,
                    },
                },
                0,
            );
        }
        assert_eq!(back, blocks);
    }

    /// An uncompressed texture whose texels are as large as a block,
    /// copied into a block-compressed one: each texel becomes a block.
    #[test]
    fn texels_become_blocks_between_formats_of_one_size() {
        let Some(host) = test_host() else { return };
        // 8x4 texels of R32G32B32A32_UINT: the bytes of 8x4 BC3 blocks.
        let blocks: Vec<u8> = (0..8 * 4 * 16).map(|i| (i * 11 + 3) as u8).collect();
        let from = texture(host, 3, 8, 4, 0, 0);
        // SAFETY: four rows of eight 16-byte texels.
        unsafe {
            from.texture()
                .replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    objc2_metal::MTLRegion {
                        origin: MTLOrigin { x: 0, y: 0, z: 0 },
                        size: MTLSize {
                            width: 8,
                            height: 4,
                            depth: 1,
                        },
                    },
                    0,
                    std::ptr::NonNull::new(blocks.as_ptr().cast_mut().cast()).unwrap(),
                    128,
                );
        }
        from.host_wrote();
        let to = texture(host, 77, 64, 32, 0, 0);
        let filler = vec![0xaau8; 16 * 8 * 16];
        // SAFETY: eight rows of sixteen 16-byte blocks.
        unsafe {
            to.texture()
                .replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    objc2_metal::MTLRegion {
                        origin: MTLOrigin { x: 0, y: 0, z: 0 },
                        size: MTLSize {
                            width: 64,
                            height: 32,
                            depth: 1,
                        },
                    },
                    0,
                    std::ptr::NonNull::new(filler.as_ptr().cast_mut().cast()).unwrap(),
                    256,
                );
        }
        let mut r = Recording::default();
        // All of it at block (4, 2); and a box of 2x1 texels at the origin.
        r.push(Op::CopyTexture(Box::new(TextureCopy {
            dst: CopyEnd::Texture {
                texture: to.clone(),
                subresource: 0,
            },
            at: [16, 8, 0],
            src: CopyEnd::Texture {
                texture: from.clone(),
                subresource: 0,
            },
            source_box: None,
        })));
        r.push(Op::CopyTexture(Box::new(TextureCopy {
            dst: CopyEnd::Texture {
                texture: to.clone(),
                subresource: 0,
            },
            at: [0, 0, 0],
            src: CopyEnd::Texture {
                texture: from.clone(),
                subresource: 0,
            },
            source_box: Some([6, 3, 0, 8, 4, 1]),
        })));
        // Not at a block of the destination: not run.
        r.push(Op::CopyTexture(Box::new(TextureCopy {
            dst: CopyEnd::Texture {
                texture: to.clone(),
                subresource: 0,
            },
            at: [2, 0, 0],
            src: CopyEnd::Texture {
                texture: from.clone(),
                subresource: 0,
            },
            source_box: None,
        })));
        run(host, &r);
        let read = |x: usize, y: usize, across: usize, down: usize| {
            let mut back = vec![0u8; across * down * 16];
            // SAFETY: `down` rows of `across` 16-byte blocks.
            unsafe {
                to.texture().getBytes_bytesPerRow_fromRegion_mipmapLevel(
                    std::ptr::NonNull::new(back.as_mut_ptr().cast()).unwrap(),
                    across * 16,
                    objc2_metal::MTLRegion {
                        origin: MTLOrigin { x, y, z: 0 },
                        size: MTLSize {
                            width: across * 4,
                            height: down * 4,
                            depth: 1,
                        },
                    },
                    0,
                );
            }
            back
        };
        assert_eq!(read(16, 8, 8, 4), blocks);
        assert_eq!(read(0, 0, 2, 1), blocks[3 * 128 + 6 * 16..]);
        assert_eq!(read(8, 0, 1, 1), [0xaa; 16], "nothing else was written");
    }

    #[test]
    fn regions_and_rows() {
        assert_eq!(linear_rows(28, 16, 8, 1, 80), Some((8, 80 * 7 + 64, 4)));
        assert_eq!(linear_rows(77, 32, 8, 1, 128), Some((2, 128 + 128, 16)));
        assert_eq!(
            linear_rows(28, 16, 8, 1, 60),
            None,
            "rows shorter than their texels"
        );
        assert_eq!(linear_rows(28, 16, 8, 1, 66), None);
        let (origin, size) = region(Some([8, 4, 0, 100, 8, 1]), (64, 32, 1));
        assert_eq!(
            (origin.x, origin.y, size.width, size.height, size.depth),
            (8, 4, 56, 4, 1)
        );
        let (origin, size) = region(None, (64, 32, 1));
        assert_eq!((origin.x, size.width, size.height), (0, 64, 32));
    }
}

/// `XH_GPU_SMALL_COPIES`: 0 off, 1 `log`, 2 `zero`.
/// A dumped frame's buffer copies by destination: (source, length, frame);
/// source 0: a bottom-of-pipe write (`Op::Write`, made by the CPU).
static COPIED_TO: std::sync::Mutex<std::collections::BTreeMap<usize, (usize, usize, u32)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The copy (source, length, frame) of the dumped frames that wrote a range
/// holding `address`, if any.
pub(crate) fn copied_to(address: usize) -> Option<(usize, usize, usize, u32)> {
    let copies = COPIED_TO.lock().unwrap_or_else(|e| e.into_inner());
    let (&dst, &(src, len, frame)) = copies.range(..=address).next_back()?;
    (address < dst + len).then_some((dst, src, len, frame))
}

fn small_copies() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XH_GPU_SMALL_COPIES").as_deref() {
        Ok("log") => 1,
        Ok("zero") => 2,
        _ => 0,
    })
}

/// The small copies of the submission being encoded: destination, source, length.
static SMALL: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// After a submission has run: the values its small copies carried (each
/// source's first values and every large one, a few hundred lines in all),
/// and in `zero` mode zeros at their destinations.
fn settle_small(frame: u32) {
    if small_copies() == 0 {
        return;
    }
    let pending = std::mem::take(&mut *SMALL.lock().unwrap_or_else(|e| e.into_inner()));
    static SEEN: std::sync::Mutex<Option<std::collections::HashMap<usize, u32>>> =
        std::sync::Mutex::new(None);
    static LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    for (dst, src, len) in pending {
        let mut bytes = vec![0u8; len];
        let read = crate::null::read_into(src as *const u8, &mut bytes);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let large = words.iter().any(|&w| w != 0);
        let n = seen.entry(src & !0xFFF).or_insert(0);
        *n += 1;
        if (*n <= 3 || large) && LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 600 {
            tracing::warn!(frame, src = format_args!("{src:#x}"), dst = format_args!("{dst:#x}"), len, read, large, words = ?words.iter().map(|w| format!("{w:#x}")).collect::<Vec<_>>(), "XH_GPU_SMALL_COPIES: a small copy between title memory");
        }
        if small_copies() == 2 {
            let zeros = vec![0u8; len];
            let _ = crate::null::write_from(dst as *mut u8, &zeros);
        }
    }
}

#[cfg(test)]
mod bottom_of_pipe_order {
    use super::promised;

    /// The order a run's effects reach the title, as `finish_behind` and
    /// the settler make them.
    fn order(early: bool) -> Vec<&'static str> {
        let mut steps = vec!["commit"];
        steps.push(if early { "bottom writes" } else { "promises" });
        steps.push("completed");
        if !early {
            steps.push("bottom writes");
        }
        steps.push("fence signals");
        steps
    }

    /// The invariant: nothing the title's CPU can read says "the GPU is done"
    /// before the run's command buffers completed, whatever the run holds.
    #[test]
    fn a_run_tells_the_title_nothing_before_it_completed() {
        // (The default: no `XH_GPU_BOTTOM_WRITES=early` in a test's environment.)
        for by_address in [false, true] {
            assert!(!super::bottom_writes_early(by_address));
            let steps = order(super::bottom_writes_early(by_address));
            let completed = steps.iter().position(|s| *s == "completed").unwrap();
            for told in ["bottom writes", "fence signals"] {
                assert!(
                    steps.iter().position(|s| *s == told).unwrap() > completed,
                    "{told} before completion"
                );
            }
            assert!(steps.iter().position(|s| *s == "promises").unwrap() < completed);
        }
    }

    /// A wait of another queue's list is met by the promise, with the title's
    /// memory still holding the old value; the store comes at completion.
    #[test]
    fn a_wait_is_met_by_a_promise_while_the_memory_keeps_the_old_value() {
        let mut slot = 41u64;
        let address = &raw mut slot as u64;
        let wait = crate::list::ValueWait::for_test(address, 3, 42, false); // equal to 42, 32 bits
        assert!(!wait.met());
        let mut run_writes = vec![(
            address,
            crate::queue::Written::Value(0xdead_0000_0000_002a),
            4usize,
        )];
        let number = promised::promise(address, 0xdead_0000_0000_002a, 4);
        assert_eq!(promised::value(address), Some(42));
        assert!(wait.met(), "the list that waits goes on");
        assert_eq!(slot, 41, "the title's memory says nothing yet");
        // Completion: the store, then the promise is forgotten.
        for (at, what, bytes) in run_writes.drain(..) {
            what.write(at as *mut u8, bytes);
        }
        promised::kept(address, number);
        assert_eq!((slot, promised::value(address)), (42, None));
        assert!(wait.met());
    }

    /// What promised-but-not-completed runs can hold: one entry an address,
    /// however many runs promise (the title writes the same few hundred slots
    /// every frame), and nothing once each run has completed, in any order.
    #[test]
    fn promises_are_bounded_by_the_addresses_written_and_all_go_at_completion() {
        let mut slots = vec![0u64; 300];
        let base = slots.as_mut_ptr() as u64;
        let before = promised::pending();
        let mut runs: Vec<Vec<(u64, u64)>> = Vec::new();
        for run in 0..10_000u64 {
            let made: Vec<(u64, u64)> = (0..300u64)
                .filter(|i| (i + run) % 3 == 0)
                .map(|i| (base + i * 8, promised::promise(base + i * 8, run, 8)))
                .collect();
            runs.push(made);
            // (Other tests of this module hold a promise or two of their own meanwhile.)
            assert!(
                promised::pending().saturating_sub(before) <= 300 + 8,
                "more promises than addresses"
            );
            // (At most eight runs are ahead of the GPU: the oldest completes.)
            if runs.len() > 8 {
                for (address, number) in runs.remove(0) {
                    promised::kept(address, number);
                }
            }
        }
        // The rest complete newest first: an older completion never removes a newer promise, and none is left.
        while let Some(run) = runs.pop() {
            for (address, number) in run {
                promised::kept(address, number);
            }
        }
        assert!(
            (0..300u64).all(|i| promised::value(base + i * 8).is_none()),
            "a promise outlived every run"
        );
    }

    /// Two runs in flight write the same slot (a frame number): waits see the
    /// later value; the first run's completion does not take the later promise
    /// away, and the memory gets the values in the GPU's order.
    #[test]
    fn a_later_promise_outlives_an_earlier_runs_completion() {
        let mut slot = 0u64;
        let address = &raw mut slot as u64;
        let first = promised::promise(address, 7, 8);
        let second = promised::promise(address, 8, 8);
        assert_eq!(promised::value(address), Some(8));
        crate::queue::Written::Value(7).write(address as *mut u8, 8);
        promised::kept(address, first);
        assert_eq!((slot, promised::value(address)), (7, Some(8)));
        crate::queue::Written::Value(8).write(address as *mut u8, 8);
        promised::kept(address, second);
        assert_eq!((slot, promised::value(address)), (8, None));
    }

    /// Unaligned (1-byte offset/length) and overlapping buffer copies run
    /// directly on the GPU without forcing a synchronous CPU `flush()`.
    #[test]
    fn gpu_copy_memory_handles_unaligned_and_overlapping_ranges() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        // Allocate page-aligned memory so `newBufferWithBytesNoCopy` wraps it in place.
        let size = 65536usize;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        let mem = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), size) };
        for (i, b) in mem.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xff) as u8;
        }
        let base = ptr as usize;

        // 1. Unaligned odd source, destination, and length (non-overlapping).
        let src1 = base + 17;
        let dst1 = base + 8195;
        let len1 = 1029;
        let expected1 = mem[17..17 + len1].to_vec();

        // 2. Overlapping forward copy (dst inside src..src+len).
        let src2 = base + 20480;
        let dst2 = base + 20480 + 131;
        let len2 = 4099;
        let expected2 = mem[20480..20480 + len2].to_vec();

        let mut run = super::Run::new(host);
        run.gpu_writes_pending = true;
        assert!(
            run.copy_memory_on_gpu(dst1, src1, len1),
            "unaligned copy must run on GPU"
        );
        assert!(
            run.copy_memory_on_gpu(dst2, src2, len2),
            "overlapping copy must run on GPU via bounce"
        );
        run.flush();

        assert_eq!(
            &mem[8195..8195 + len1],
            &expected1[..],
            "unaligned GPU blit bytes"
        );
        assert_eq!(
            &mem[20480 + 131..20480 + 131 + len2],
            &expected2[..],
            "overlapping GPU bounce blit bytes"
        );

        unsafe { libc::munmap(ptr, size) };
    }
}
