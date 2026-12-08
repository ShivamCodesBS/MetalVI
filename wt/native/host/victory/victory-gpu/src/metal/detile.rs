//! Zero-copy GPU texture detiling and batched GPU texture change detection
//! (`XH_GPU_DETILE`, on by default when `XH_MEM_ARENA=1`).
//!
//! Title-filled textures live in guest memory in AMD RDNA2 micro-tiled layout
//! (`victory_formats::texture::Layout`). Without this module, every upload
//! copies guest RAM through `mach_vm_read_overwrite`, detiles it on the CPU,
//! and submits it via `replaceRegion`, while `look_at_kept` copies 10–13 MB/frame
//! through `mach_vm_read_overwrite` to fingerprint textures on the CPU.
//!
//! With `detile`:
//! * Guest texture memory is accessed directly from `arena` zero-copy `MTLBuffer`
//!   slabs on the GPU — zero `mach_vm_read_overwrite`, zero CPU detile buffers,
//!   zero `replaceRegion`.
//! * `detile_subresource` (`detile.metal`) unpacks any addressable RDNA2 layout
//!   (linear, 256 B / 4 KiB / 64 KiB S & D, thin 1D/2D/2DArray/Cube, thick 3D,
//!   mip tails, 1/2/4/8/16-byte elements including BC1–BC7) into a reusable
//!   `StorageModePrivate` scratch ring buffer, followed by `MTLBlitCommandEncoder`
//!   `copyFromBuffer:toTexture:` into the `MTLTexture`.
//! * Uploads are batched into one pending command buffer and flushed strictly
//!   before `Run::split` commits its rendering/compute command buffer on the
//!   same `MTLCommandQueue`.
//! * `fingerprint_batch` (`detile.metal`) hashes textures due for change checks
//!   in one GPU dispatch directly over `arena` slabs, eliminating CPU
//!   fingerprinting (`kept_textures_look_ms`) without any risk of CPU SIGBUS.

use std::collections::{HashSet, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary,
    MTLOrigin, MTLResource, MTLResourceOptions, MTLResourceUsage, MTLSize, MTLStorageMode,
    MTLTexture, MTLTextureType, MTLTextureUsage,
};
use victory_formats::texture::{Dimension, Layout, Swizzle};

use super::buffers::View;
use super::textures::HostTexture;
use super::{Buffer, Host, Shared, Texture};

const SOURCE: &str = include_str!("detile.metal");
const RING_SLOTS: usize = 4;
const ALIGN_256: usize = 256;

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_OPTIMIZE_TEX: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `XH_GPU_OPTIMIZE_TEX=1` (off by default): calls `blit.optimizeContentsForGPUAccess`
/// on newly uploaded read-only `StorageModePrivate` textures inside `flush_locked`'s
/// existing blit encoder so AGX can apply lossless hardware texture compression/twiddling.
pub(crate) fn optimize_tex_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_OPTIMIZE_TEX.with(|t| t.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XH_GPU_OPTIMIZE_TEX").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("XH_GPU_OPTIMIZE_TEX=1: calling optimizeContentsForGPUAccess on private uploaded textures");
        }
        on
    })
}

/// Whether GPU texture detiling is active (`XH_GPU_DETILE`; defaults to `arena::enabled()`).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ENABLED.with(|t| t.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("XH_GPU_DETILE") {
        Ok(v) if v.trim() == "0" => false,
        Ok(v) if v.trim() == "1" => true,
        _ => super::arena::enabled(),
    })
}

/// Whether batched GPU texture fingerprinting is active (`XH_GPU_FINGERPRINT_GPU`; defaults to `enabled()`).
pub(crate) fn gpu_fingerprint_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ENABLED.with(|t| t.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("XH_GPU_FINGERPRINT_GPU") {
        Ok(v) if v.trim() == "0" => false,
        Ok(v) if v.trim() == "1" => true,
        _ => enabled(),
    })
}

fn scratch_size() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        let mb = std::env::var("XH_GPU_DETILE_SCRATCH_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(4, 64);
        mb << 20
    })
}

pub(crate) static GPU_UPLOADS: AtomicU64 = AtomicU64::new(0);
pub(crate) static GPU_UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static GPU_BATCHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static GPU_FALLBACKS: AtomicU64 = AtomicU64::new(0);
pub(crate) static GPU_HASH_BATCHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static GPU_HASH_JOBS: AtomicU64 = AtomicU64::new(0);
pub(crate) static GPU_HASH_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static GPU_HASH_CHANGES: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct DetileParams {
    src_base: u64,
    slice_size: u64,
    mip_offset: u64,
    dst_base: u64,
    width: u32,
    height: u32,
    depth_or_slices: u32,
    pitch: u32,
    dst_row_pitch: u32,
    dst_depth_pitch: u32,
    element_bytes: u32,
    is_linear: u32,
    block_log2: u32,
    tail_x: u32,
    tail_y: u32,
    x_shift: u32,
    y_shift: u32,
    z_shift: u32,
    x_mask: u32,
    y_mask: u32,
    z_mask: u32,
    x_count: u32,
    y_count: u32,
    z_count: u32,
    src_aligned: u32,
    _pad0: u32,
    x_bits: [u8; 8],
    y_bits: [u8; 8],
    z_bits: [u8; 8],
}

const _: () = assert!(size_of::<DetileParams>() == 144);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HashJob {
    src_gpu_addr: u64,
    byte_len: u32,
    whole: u32,
}

const _: () = assert!(size_of::<HashJob>() == 16);

/// Micro tile (256-byte) bit tables matching `victory_formats::texture::MICRO`.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

fn swizzle_axes(layout: &Layout) -> ([u8; 8], u32, [u8; 8], u32, [u8; 8], u32) {
    if layout.desc.swizzle == Swizzle::LINEAR {
        return ([0; 8], 0, [0; 8], 0, [0; 8], 0);
    }
    let display = matches!(layout.desc.swizzle.0, 2 | 6 | 10 | 18 | 22 | 26);
    let kind = if layout.thick {
        2
    } else {
        usize::from(display)
    };
    let element_log2 = layout.desc.element_bytes.trailing_zeros() as usize;
    let block_log2 = layout.alignment.trailing_zeros();
    let mut axes: [Vec<u8>; 3] = Default::default();
    let micro = MICRO[kind][element_log2];
    for bit in 0..8u8 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        if axes[axis].len() <= index {
            axes[axis].resize(index + 1, 0);
        }
        axes[axis][index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit as u8);
    }
    let pack = |v: &[u8]| {
        let mut arr = [0u8; 8];
        let n = v.len().min(8);
        arr[..n].copy_from_slice(&v[..n]);
        (arr, n as u32)
    };
    let (xb, xc) = pack(&axes[0]);
    let (yb, yc) = pack(&axes[1]);
    let (zb, zc) = pack(&axes[2]);
    (xb, xc, yb, yc, zb, zc)
}

struct Pipelines {
    device_ptr: usize,
    detile: Shared<ProtocolObject<dyn MTLComputePipelineState>>,
    hash: Shared<ProtocolObject<dyn MTLComputePipelineState>>,
}

static PIPELINES: Mutex<Option<Pipelines>> = Mutex::new(None);

fn pipelines(
    host: &Host,
) -> Option<(
    Shared<ProtocolObject<dyn MTLComputePipelineState>>,
    Shared<ProtocolObject<dyn MTLComputePipelineState>>,
)> {
    let dev_ptr = (&*host.device as *const ProtocolObject<dyn MTLDevice>) as *const () as usize;
    let mut guard = PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = guard.as_ref()
        && p.device_ptr == dev_ptr
    {
        return Some((p.detile.clone(), p.hash.clone()));
    }
    let built = autoreleasepool(|_| {
        let src = NSString::from_str(SOURCE);
        let lib = host
            .device
            .newLibraryWithSource_options_error(&src, None)
            .ok()?;
        let detile_fn = lib.newFunctionWithName(&NSString::from_str("detile_subresource"))?;
        let hash_fn = lib.newFunctionWithName(&NSString::from_str("fingerprint_batch"))?;
        let detile = host
            .device
            .newComputePipelineStateWithFunction_error(&detile_fn)
            .ok()?;
        let hash = host
            .device
            .newComputePipelineStateWithFunction_error(&hash_fn)
            .ok()?;
        Some(Pipelines {
            device_ptr: dev_ptr,
            detile: Shared(detile),
            hash: Shared(hash),
        })
    })?;
    let pair = (built.detile.clone(), built.hash.clone());
    *guard = Some(built);
    Some(pair)
}

struct PendingCopy {
    src_offset: usize,
    bytes_per_row: usize,
    bytes_per_image: usize,
    size: (usize, usize, usize),
    dst_texture: Texture,
    dst_level: usize,
    dst_slice: usize,
}

struct PendingHashTarget {
    texture: Weak<HostTexture>,
    upload_gen: u32,
    baseline: bool,
}

struct PendingBatch {
    device_ptr: usize,
    queue_ptr: usize,
    commands: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    compute: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    slot_idx: usize,
    cursor: usize,
    copies: Vec<PendingCopy>,
    retained_src: Vec<Buffer>,
    src_ptrs: HashSet<usize>,
    hash_jobs: Vec<HashJob>,
    hash_targets: Vec<PendingHashTarget>,
}

struct ScratchSlot {
    device_ptr: usize,
    buffer: Buffer,
    in_flight: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    last_used_frame: u64,
}

struct InFlightHashBatch {
    commands: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    _job_buf: Buffer,
    out_buf: Buffer,
    _retained_src: Vec<Buffer>,
    targets: Vec<PendingHashTarget>,
}

struct DetileState {
    slots: Vec<ScratchSlot>,
    next_slot: usize,
    pending: Option<PendingBatch>,
    hash_batches: VecDeque<InFlightHashBatch>,
}

// SAFETY: Metal command buffers, encoders, and buffers are accessed strictly
// under `DETILE`'s mutex so no command encoder is ever touched concurrently.
unsafe impl Send for DetileState {}

static DETILE: Mutex<DetileState> = Mutex::new(DetileState {
    slots: Vec::new(),
    next_slot: 0,
    pending: None,
    hash_batches: VecDeque::new(),
});

/// Fast lock-free flag indicating whether `DETILE.pending` has queued GPU work.
static HAS_PENDING: AtomicBool = AtomicBool::new(false);
/// Fast lock-free flag indicating whether `DETILE.hash_batches` has completed/in-flight hash work.
static HAS_HASHES: AtomicBool = AtomicBool::new(false);

fn cmd_done(status: MTLCommandBufferStatus) -> bool {
    matches!(
        status,
        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
    )
}

fn queue_ptr(host: &Host) -> usize {
    (&*host.queue as *const ProtocolObject<dyn MTLCommandQueue>) as *const () as usize
}

fn device_ptr(host: &Host) -> usize {
    (&*host.device as *const ProtocolObject<dyn MTLDevice>) as *const () as usize
}

fn acquire_slot(state: &mut DetileState, host: &Host) -> Option<usize> {
    let dev = device_ptr(host);
    // Drop slots belonging to another device (e.g. test host switch).
    if state.slots.first().is_some_and(|s| s.device_ptr != dev) {
        state.slots.clear();
        state.next_slot = 0;
    }
    let size = scratch_size();
    let frame = super::stats::C.frames.load(Relaxed);
    // Prefer an already-finished slot.
    for i in 0..state.slots.len() {
        let idx = (state.next_slot + i) % state.slots.len();
        let free = state.slots[idx]
            .in_flight
            .as_ref()
            .is_none_or(|c| cmd_done(c.status()));
        if free {
            state.slots[idx].in_flight = None;
            state.slots[idx].last_used_frame = frame;
            state.next_slot = (idx + 1) % RING_SLOTS;
            return Some(idx);
        }
    }
    // Lazily grow up to RING_SLOTS.
    if state.slots.len() < RING_SLOTS {
        let buf = host
            .device
            .newBufferWithLength_options(size, MTLResourceOptions::StorageModePrivate)?;
        let idx = state.slots.len();
        state.slots.push(ScratchSlot {
            device_ptr: dev,
            buffer: Shared(buf),
            in_flight: None,
            last_used_frame: frame,
        });
        state.next_slot = (idx + 1) % RING_SLOTS;
        return Some(idx);
    }
    // All 4 slots are simultaneously in flight (heavy burst streaming): wait on the oldest.
    let idx = state.next_slot % state.slots.len();
    if let Some(cmd) = state.slots[idx].in_flight.take() {
        cmd.waitUntilCompleted();
    }
    state.slots[idx].last_used_frame = frame;
    state.next_slot = (idx + 1) % state.slots.len();
    Some(idx)
}

/// Drops completed detile scratch slots beyond 1 warm slot that have been idle
/// for >= 60 frames, reclaiming up to 24 MiB of burst `StorageModePrivate` RAM.
pub(crate) fn trim_idle_scratch(frame: u64) {
    let Ok(mut state) = DETILE.try_lock() else {
        return;
    };
    if state.pending.is_some() || state.slots.len() <= 1 {
        return;
    }
    let mut kept = 0usize;
    let mut i = 0;
    while i < state.slots.len() {
        let idle = state.slots[i]
            .in_flight
            .as_ref()
            .is_none_or(|c| cmd_done(c.status()))
            && frame.saturating_sub(state.slots[i].last_used_frame) >= 60;
        if idle && kept >= 1 {
            state.slots.swap_remove(i);
        } else {
            kept += 1;
            i += 1;
        }
    }
    if !state.slots.is_empty() {
        state.next_slot %= state.slots.len();
    } else {
        state.next_slot = 0;
    }
}

fn ensure_batch<'a>(state: &'a mut DetileState, host: &Host) -> Option<&'a mut PendingBatch> {
    let qptr = queue_ptr(host);
    let dptr = device_ptr(host);
    let needs_flush = state
        .pending
        .as_ref()
        .is_some_and(|b| b.queue_ptr != qptr || b.device_ptr != dptr);
    if needs_flush {
        flush_locked(state, false);
    }
    if state.pending.is_none() {
        let slot_idx = acquire_slot(state, host)?;
        let commands = host.queue.commandBuffer()?;
        let compute = commands.computeCommandEncoder()?;
        state.pending = Some(PendingBatch {
            device_ptr: dptr,
            queue_ptr: qptr,
            commands,
            compute,
            slot_idx,
            cursor: 0,
            copies: Vec::with_capacity(64),
            retained_src: Vec::with_capacity(16),
            src_ptrs: HashSet::with_capacity(16),
            hash_jobs: Vec::new(),
            hash_targets: Vec::new(),
        });
        HAS_PENDING.store(true, Relaxed);
    }
    state.pending.as_mut()
}

fn flush_locked(state: &mut DetileState, wait: bool) {
    let Some(batch) = state.pending.take() else {
        HAS_PENDING.store(false, Relaxed);
        return;
    };
    HAS_PENDING.store(false, Relaxed);

    // If upload baseline hash jobs were attached to this batch, dispatch them before ending compute.
    let mut attached_hash: Option<(Buffer, Buffer, Vec<PendingHashTarget>)> = None;
    if !batch.hash_jobs.is_empty() {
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
        if let Some(host) = host_opt
            && device_ptr(host) == batch.device_ptr
            && let Some((_, hash_pso)) = pipelines(host)
        {
            let count = batch.hash_jobs.len();
            let jobs_bytes = count * size_of::<HashJob>();
            let out_bytes = count * size_of::<u64>();
            if let (Some(job_buf), Some(out_buf)) = (
                host.device
                    .newBufferWithLength_options(jobs_bytes, MTLResourceOptions::StorageModeShared),
                host.device
                    .newBufferWithLength_options(out_bytes, MTLResourceOptions::StorageModeShared),
            ) {
                // SAFETY: `job_buf` has `jobs_bytes` bytes of shared memory.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        batch.hash_jobs.as_ptr().cast::<u8>(),
                        job_buf.contents().as_ptr().cast::<u8>(),
                        jobs_bytes,
                    );
                }
                let count_u32 = count as u32;
                batch.compute.setComputePipelineState(&hash_pso.0);
                // SAFETY: buffers 0 and 1 match `fingerprint_batch`, buffer 2 holds `job_count`.
                unsafe {
                    batch.compute.setBuffer_offset_atIndex(Some(&job_buf), 0, 0);
                    batch.compute.setBuffer_offset_atIndex(Some(&out_buf), 0, 1);
                    batch.compute.setBytes_length_atIndex(
                        NonNull::new_unchecked((&raw const count_u32).cast_mut().cast()),
                        size_of::<u32>(),
                        2,
                    );
                }
                batch.compute.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: count,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                );
                GPU_HASH_BATCHES.fetch_add(1, Relaxed);
                GPU_HASH_JOBS.fetch_add(count as u64, Relaxed);
                attached_hash = Some((Shared(job_buf), Shared(out_buf), batch.hash_targets));
            }
        }
    }

    batch.compute.endEncoding();

    if !batch.copies.is_empty()
        && let Some(blit) = batch.commands.blitCommandEncoder()
    {
        let scratch = &state.slots[batch.slot_idx].buffer.0;
        for c in &batch.copies {
            // SAFETY: `src_offset`, `bytes_per_row`, `bytes_per_image`, and `size`
            // were validated to lie inside `scratch` and the target texture mip.
            unsafe {
                blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    scratch,
                    c.src_offset,
                    c.bytes_per_row,
                    c.bytes_per_image,
                    MTLSize { width: c.size.0, height: c.size.1, depth: c.size.2 },
                    &c.dst_texture.0,
                    c.dst_slice,
                    c.dst_level,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
        }
        if optimize_tex_on() {
            let mut seen_tex: Vec<usize> = Vec::new();
            for c in &batch.copies {
                let ptr = Retained::as_ptr(&c.dst_texture.0) as *const () as usize;
                if seen_tex.contains(&ptr) {
                    continue;
                }
                seen_tex.push(ptr);
                let tex = &c.dst_texture.0;
                let usage = tex.usage();
                if tex.storageMode() == MTLStorageMode::Private
                    && !usage.contains(MTLTextureUsage::ShaderWrite)
                    && !usage.contains(MTLTextureUsage::RenderTarget)
                {
                    blit.optimizeContentsForGPUAccess(tex);
                    super::stats::add(&super::stats::C.textures_gpu_optimized, 1);
                }
            }
        }
        blit.endEncoding();
    }

    super::arena::commit_residency();
    super::textures::commit_heap_residency();
    batch.commands.commit();
    GPU_BATCHES.fetch_add(1, Relaxed);

    if let Some((job_buf, out_buf, targets)) = attached_hash {
        state.hash_batches.push_back(InFlightHashBatch {
            commands: batch.commands.clone(),
            _job_buf: job_buf,
            out_buf,
            _retained_src: batch.retained_src,
            targets,
        });
        HAS_HASHES.store(true, Relaxed);
    } else if !batch.retained_src.is_empty() {
        super::exec::let_go_later(batch.retained_src);
    }

    if wait {
        batch.commands.waitUntilCompleted();
    } else {
        state.slots[batch.slot_idx].in_flight = Some(batch.commands);
    }
}

/// Commits any pending GPU detile batch without waiting (ordered before the
/// next command buffer committed on `host.queue`). Fast lock-free no-op when
/// nothing is queued.
pub(crate) fn flush() {
    if !HAS_PENDING.load(Relaxed) {
        return;
    }
    let mut state = DETILE.lock().unwrap_or_else(|e| e.into_inner());
    flush_locked(&mut state, false);
}

/// Commits any pending GPU detile batch and waits until the GPU completes it
/// (for unit tests calling `getBytes` on CPU).
pub(crate) fn flush_and_wait() {
    let mut state = DETILE.lock().unwrap_or_else(|e| e.into_inner());
    flush_locked(&mut state, true);
}

/// Optional baseline hash request attached to an upload so `upload()` records
/// the exact initial GPU fingerprint of the bytes just detiled without any CPU read.
pub(crate) struct UploadHashAttach {
    pub(crate) texture: Weak<HostTexture>,
    pub(crate) upload_gen: u32,
    pub(crate) byte_len: u32,
    pub(crate) whole: bool,
}

/// Result of a GPU detile upload.
pub(crate) struct GpuUploadResult {
    pub(crate) subresources: u32,
    pub(crate) bytes: u64,
}

/// Enqueues GPU compute detiling + blit copies for `mips` of `dst_texture`
/// starting from `first_level.max(skip)` up to `mips + skip`, reading directly
/// from `src_view` (`arena` zero-copy `MTLBuffer` or test `MTLBuffer`).
///
/// Returns `None` if GPU detile cannot handle this texture (caller falls back to CPU).
#[allow(clippy::too_many_arguments)]
pub(crate) fn enqueue_upload(
    host: &Host,
    dst_texture: &Texture,
    layout: &Layout,
    src_view: &View,
    first_level: u32,
    skip: u32,
    host_mips: u32,
    slices: u32,
    level_size: impl Fn(u32) -> (u32, u32, u32),
    attach_hash: Option<UploadHashAttach>,
) -> Option<GpuUploadResult> {
    if !layout.addressable() {
        return None;
    }
    let (detile_pso, _) = pipelines(host)?;
    let element_bytes = layout.desc.element_bytes;
    if !matches!(element_bytes, 1 | 2 | 4 | 8 | 16) {
        return None;
    }
    let is_3d = layout.desc.dimension == Dimension::Tex3d;
    let is_1d = matches!(
        dst_texture.0.textureType(),
        MTLTextureType::Type1D | MTLTextureType::Type1DArray
    );
    let is_linear = layout.desc.swizzle == Swizzle::LINEAR;
    let block_log2 = if is_linear {
        0
    } else {
        layout.alignment.trailing_zeros()
    };
    let (x_bits, x_count, y_bits, y_count, z_bits, z_count) = swizzle_axes(layout);
    let (x_shift, x_mask) = if is_linear {
        (0, 0)
    } else {
        (layout.block[0].trailing_zeros(), layout.block[0] - 1)
    };
    let (y_shift, y_mask) = if is_linear {
        (0, 0)
    } else {
        (layout.block[1].trailing_zeros(), layout.block[1] - 1)
    };
    let (z_shift, z_mask) = if is_linear || !layout.thick {
        (0, 0)
    } else {
        (layout.block[2].trailing_zeros(), layout.block[2] - 1)
    };
    let src_aligned = u32::from(src_view.offset.is_multiple_of(element_bytes as usize));
    let cap = scratch_size();

    // Pre-check that every individual mip fits inside one scratch buffer slot.
    let start_level = first_level.max(skip);
    let end_level = host_mips + skip;
    let mut mip_plans = Vec::with_capacity((end_level - start_level) as usize);
    for level in start_level..end_level {
        let Some(mip) = layout.mips.get(level as usize) else {
            break;
        };
        let depth_or_slices = if is_3d { mip.depth } else { slices };
        if mip.width == 0 || mip.height == 0 || depth_or_slices == 0 {
            continue;
        }
        let row_pitch = (mip.width as usize * element_bytes as usize).next_multiple_of(16);
        let depth_pitch = row_pitch.checked_mul(mip.height as usize)?;
        let total = depth_pitch.checked_mul(depth_or_slices as usize)?;
        if total > cap {
            GPU_FALLBACKS.fetch_add(1, Relaxed);
            return None;
        }
        let (w, h, d) = level_size(level - skip);
        mip_plans.push((
            level,
            *mip,
            depth_or_slices,
            row_pitch,
            depth_pitch,
            total,
            (w as usize, h as usize, d as usize),
        ));
    }

    let mut state = DETILE.lock().unwrap_or_else(|e| e.into_inner());
    let mut subresources = 0u32;
    let mut total_bytes = 0u64;
    let src_ptr = Retained::as_ptr(&src_view.buffer.0) as *const () as usize;

    for (idx, (level, mip, depth_or_slices, row_pitch, depth_pitch, total, (w, h, d))) in
        mip_plans.into_iter().enumerate()
    {
        let aligned_total = total.next_multiple_of(ALIGN_256);
        if state
            .pending
            .as_ref()
            .is_some_and(|b| b.cursor + aligned_total > cap)
        {
            flush_locked(&mut state, false);
        }
        // Ensure batch is open; split borrows cleanly by reading slot index first.
        let (slot_idx, dst_base) = {
            let batch = ensure_batch(&mut state, host)?;
            (batch.slot_idx, batch.cursor)
        };
        let scratch_buf = state.slots[slot_idx].buffer.clone();
        let batch = state.pending.as_mut()?;

        if batch.src_ptrs.insert(src_ptr) {
            batch.compute.useResource_usage(
                ProtocolObject::from_ref(&*src_view.buffer.0),
                MTLResourceUsage::Read,
            );
            batch.retained_src.push(src_view.buffer.clone());
        }

        let (tail_x, tail_y) = mip.tail.map_or((0, 0), |t| (t.x, t.y));
        let params = DetileParams {
            src_base: src_view.offset as u64,
            slice_size: layout.slice_size,
            mip_offset: mip.offset,
            dst_base: dst_base as u64,
            width: mip.width,
            height: mip.height,
            depth_or_slices,
            pitch: mip.pitch,
            dst_row_pitch: row_pitch as u32,
            dst_depth_pitch: depth_pitch as u32,
            element_bytes,
            is_linear: u32::from(is_linear),
            block_log2,
            tail_x,
            tail_y,
            x_shift,
            y_shift,
            z_shift,
            x_mask,
            y_mask,
            z_mask,
            x_count,
            y_count,
            z_count,
            src_aligned,
            _pad0: 0,
            x_bits,
            y_bits,
            z_bits,
        };

        batch.compute.setComputePipelineState(&detile_pso.0);
        // SAFETY: buffers 0 and 1 match `detile_subresource`, buffer 2 holds `DetileParams`.
        unsafe {
            batch
                .compute
                .setBuffer_offset_atIndex(Some(&src_view.buffer.0), 0, 0);
            batch
                .compute
                .setBuffer_offset_atIndex(Some(&scratch_buf.0), 0, 1);
            batch.compute.setBytes_length_atIndex(
                NonNull::new_unchecked((&raw const params).cast_mut().cast()),
                size_of::<DetileParams>(),
                2,
            );
        }
        let tg = if mip.height == 1 {
            MTLSize {
                width: 64.min(mip.width as usize).max(1),
                height: 1,
                depth: 1,
            }
        } else {
            MTLSize {
                width: 8.min(mip.width as usize).max(1),
                height: 8.min(mip.height as usize).max(1),
                depth: 1,
            }
        };
        batch.compute.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: mip.width as usize,
                height: mip.height as usize,
                depth: depth_or_slices as usize,
            },
            tg,
        );

        let dst_level = (level - skip) as usize;
        if is_3d {
            batch.copies.push(PendingCopy {
                src_offset: dst_base,
                bytes_per_row: row_pitch,
                bytes_per_image: depth_pitch,
                size: (w, h, d),
                dst_texture: dst_texture.clone(),
                dst_level,
                dst_slice: 0,
            });
            subresources += 1;
        } else {
            let (bpr, bpi) = if is_1d {
                (0, 0)
            } else {
                (row_pitch, depth_pitch)
            };
            for slice in 0..slices as usize {
                batch.copies.push(PendingCopy {
                    src_offset: dst_base + slice * depth_pitch,
                    bytes_per_row: bpr,
                    bytes_per_image: bpi,
                    size: (w, h, 1),
                    dst_texture: dst_texture.clone(),
                    dst_level,
                    dst_slice: slice,
                });
                subresources += 1;
            }
        }
        batch.cursor += aligned_total;
        total_bytes += total as u64;

        // Attach baseline hash job on the first mip plan while `src_view.buffer` is guaranteed retained.
        if idx == 0
            && let Some(ref req) = attach_hash
            && req.byte_len > 0
        {
            let gpu_addr = src_view.buffer.0.gpuAddress() + src_view.offset as u64;
            batch.hash_jobs.push(HashJob {
                src_gpu_addr: gpu_addr,
                byte_len: req.byte_len,
                whole: u32::from(req.whole),
            });
            batch.hash_targets.push(PendingHashTarget {
                texture: req.texture.clone(),
                upload_gen: req.upload_gen,
                baseline: true,
            });
            GPU_HASH_BYTES.fetch_add(u64::from(req.byte_len), Relaxed);
        }
    }

    GPU_UPLOADS.fetch_add(1, Relaxed);
    GPU_UPLOAD_BYTES.fetch_add(total_bytes, Relaxed);
    Some(GpuUploadResult {
        subresources,
        bytes: total_bytes,
    })
}

/// Request for a batched GPU texture fingerprint check.
pub(crate) struct FingerprintReq {
    pub(crate) texture: Weak<HostTexture>,
    pub(crate) upload_gen: u32,
    pub(crate) src_view: View,
    pub(crate) byte_len: u32,
    pub(crate) whole: bool,
}

/// Submits a batch of GPU texture fingerprint jobs directly over `arena` slabs
/// in a single compute dispatch. Non-blocking; results are harvested on a later
/// frame by [`poll_fingerprints`].
pub(crate) fn submit_fingerprints(host: &Host, reqs: Vec<FingerprintReq>) -> bool {
    if reqs.is_empty() {
        return true;
    }
    let Some((_, hash_pso)) = pipelines(host) else {
        return false;
    };
    let count = reqs.len();
    let jobs_bytes = count * size_of::<HashJob>();
    let out_bytes = count * size_of::<u64>();
    let Some(job_buf) = host
        .device
        .newBufferWithLength_options(jobs_bytes, MTLResourceOptions::StorageModeShared)
    else {
        return false;
    };
    let Some(out_buf) = host
        .device
        .newBufferWithLength_options(out_bytes, MTLResourceOptions::StorageModeShared)
    else {
        return false;
    };
    let Some(commands) = host.queue.commandBuffer() else {
        return false;
    };
    let Some(compute) = commands.computeCommandEncoder() else {
        return false;
    };

    let mut jobs = Vec::with_capacity(count);
    let mut targets = Vec::with_capacity(count);
    let mut retained_src = Vec::new();
    let mut seen_ptrs = HashSet::new();
    let mut bytes = 0u64;

    for r in reqs {
        let ptr = Retained::as_ptr(&r.src_view.buffer.0) as *const () as usize;
        if seen_ptrs.insert(ptr) {
            compute.useResource_usage(
                ProtocolObject::from_ref(&*r.src_view.buffer.0),
                MTLResourceUsage::Read,
            );
            retained_src.push(r.src_view.buffer.clone());
        }
        let gpu_addr = r.src_view.buffer.0.gpuAddress() + r.src_view.offset as u64;
        jobs.push(HashJob {
            src_gpu_addr: gpu_addr,
            byte_len: r.byte_len,
            whole: u32::from(r.whole),
        });
        targets.push(PendingHashTarget {
            texture: r.texture,
            upload_gen: r.upload_gen,
            baseline: false,
        });
        bytes += if r.whole {
            u64::from(r.byte_len)
        } else {
            u64::from((r.byte_len / 64).min(256) * 64)
        };
    }

    // SAFETY: `job_buf` has `jobs_bytes` bytes of shared memory.
    unsafe {
        std::ptr::copy_nonoverlapping(
            jobs.as_ptr().cast::<u8>(),
            job_buf.contents().as_ptr().cast::<u8>(),
            jobs_bytes,
        );
    }

    let count_u32 = count as u32;
    compute.setComputePipelineState(&hash_pso.0);
    // SAFETY: buffers 0 and 1 match `fingerprint_batch`, buffer 2 holds `job_count`.
    unsafe {
        compute.setBuffer_offset_atIndex(Some(&job_buf), 0, 0);
        compute.setBuffer_offset_atIndex(Some(&out_buf), 0, 1);
        compute.setBytes_length_atIndex(
            NonNull::new_unchecked((&raw const count_u32).cast_mut().cast()),
            size_of::<u32>(),
            2,
        );
    }
    compute.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: count,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    compute.endEncoding();
    commands.commit();

    GPU_HASH_BATCHES.fetch_add(1, Relaxed);
    GPU_HASH_JOBS.fetch_add(count as u64, Relaxed);
    GPU_HASH_BYTES.fetch_add(bytes, Relaxed);

    let mut state = DETILE.lock().unwrap_or_else(|e| e.into_inner());
    state.hash_batches.push_back(InFlightHashBatch {
        commands,
        _job_buf: Shared(job_buf),
        out_buf: Shared(out_buf),
        _retained_src: retained_src,
        targets,
    });
    HAS_HASHES.store(true, Relaxed);
    true
}

/// Harvests any completed GPU fingerprint batches (non-blocking) and notifies
/// textures whose GPU hash changed so they re-upload on the next check/draw.
pub(crate) fn poll_fingerprints() {
    if !HAS_HASHES.load(Relaxed) {
        return;
    }
    let mut ready = Vec::new();
    {
        let mut state = DETILE.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(front) = state.hash_batches.front() {
            if !cmd_done(front.commands.status()) {
                break;
            }
            if let Some(batch) = state.hash_batches.pop_front() {
                ready.push(batch);
            }
        }
        if state.hash_batches.is_empty() {
            HAS_HASHES.store(false, Relaxed);
        }
    }
    for batch in ready {
        if batch.commands.status() != MTLCommandBufferStatus::Completed {
            continue;
        }
        let n = batch.targets.len();
        // SAFETY: `out_buf` is `StorageModeShared`, holds `n` `u64`s, and the GPU finished.
        let hashes = unsafe {
            std::slice::from_raw_parts(batch.out_buf.0.contents().as_ptr().cast::<u64>(), n)
        };
        for (target, &hash) in batch.targets.into_iter().zip(hashes) {
            if let Some(tex) = target.texture.upgrade()
                && tex.apply_gpu_fingerprint(hash, target.upload_gen, target.baseline)
            {
                GPU_HASH_CHANGES.fetch_add(1, Relaxed);
            }
        }
    }
}

/// Human-readable summary for the stats line.
pub(crate) fn summary() -> String {
    if !enabled() && !gpu_fingerprint_enabled() {
        return String::new();
    }
    format!(
        " [detile: uploads={} ({} MB) batches={} fallbacks={} gpu_hash_batches={} jobs={} ({} MB) changes={}]",
        GPU_UPLOADS.load(Relaxed),
        GPU_UPLOAD_BYTES.load(Relaxed) >> 20,
        GPU_BATCHES.load(Relaxed),
        GPU_FALLBACKS.load(Relaxed),
        GPU_HASH_BATCHES.load(Relaxed),
        GPU_HASH_JOBS.load(Relaxed),
        GPU_HASH_BYTES.load(Relaxed) >> 20,
        GPU_HASH_CHANGES.load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::test_host;
    use crate::metal::textures::HostTexture;
    use crate::resource::ResourceDesc;
    use objc2_metal::MTLRegion;
    use victory_formats::texture::TextureDesc;

    fn make_desc(
        dim: u32,
        format: u32,
        width: u64,
        height: u32,
        depth_or_array: u16,
        mips: u16,
    ) -> ResourceDesc {
        ResourceDesc {
            dimension: dim,
            alignment: 0,
            width,
            height,
            depth_or_array_size: depth_or_array,
            mip_levels: mips,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        }
    }

    fn run_gpu_hash(
        host: &Host,
        buf: &ProtocolObject<dyn MTLBuffer>,
        offset: usize,
        len: u32,
        whole: bool,
    ) -> u64 {
        let (_, hash_pso) = pipelines(host).expect("hash pipeline");
        let job = HashJob {
            src_gpu_addr: buf.gpuAddress() + offset as u64,
            byte_len: len,
            whole: u32::from(whole),
        };
        let job_buf = host
            .device
            .newBufferWithLength_options(
                size_of::<HashJob>(),
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        let out_buf = host
            .device
            .newBufferWithLength_options(size_of::<u64>(), MTLResourceOptions::StorageModeShared)
            .unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const job).cast::<u8>(),
                job_buf.contents().as_ptr().cast::<u8>(),
                size_of::<HashJob>(),
            );
        }
        let cmd = host.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        let count = 1u32;
        enc.useResource_usage(ProtocolObject::from_ref(buf), MTLResourceUsage::Read);
        enc.setComputePipelineState(&hash_pso.0);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&job_buf), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 1);
            enc.setBytes_length_atIndex(
                NonNull::new_unchecked((&raw const count).cast_mut().cast()),
                size_of::<u32>(),
                2,
            );
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        unsafe { *out_buf.contents().as_ptr().cast::<u64>() }
    }

    /// Verifies GPU detile matches `victory_formats::Layout::detile` bit-for-bit
    /// across RGBA8, R8 (non-power-of-two 1920x1088), RGBA16F, RGBA32F, BC1, BC7,
    /// 2D array, 3D (thick & thin), 1D, mip tails, and multiple RDNA2 swizzle modes.
    #[test]
    fn gpu_detile_matches_cpu_oracle_across_formats_and_swizzles() {
        let Some(host) = test_host() else { return };

        // 1. 2D mip-chained formats (default console layout, including mip tails + BC sub-4x4 mips)
        for (dxgi, bpe, block, w, h, mips, slices) in [
            (28u32, 4usize, 1u32, 256u64, 128u32, 0u16, 1u16), // RGBA8 full mip chain + tail
            (61, 1, 1, 1920, 1088, 1, 1),                      // R8 1080p Y-plane
            (10, 8, 1, 128, 96, 0, 1),                         // RGBA16F non-pow2 + tail
            (2, 16, 1, 64, 64, 0, 1),                          // RGBA32F 16-byte element
            (71, 8, 4, 256, 128, 0, 1),                        // BC1 8-byte block + 2x1 / 1x1 mips
            (98, 16, 4, 128, 128, 0, 4),                       // BC7 2D array (4 slices)
            (28, 4, 1, 64, 48, 4, 3),                          // RGBA8 2D array (3 slices)
        ] {
            let d = make_desc(3, dxgi, w, h, slices, mips);
            let layout = &crate::resource::texture_layout(&d).unwrap().planes[0].layout;
            let mut tiled = vec![0u8; layout.size as usize];
            let mut expected = Vec::new();
            for (level, mip) in layout.mips.iter().enumerate() {
                let row = mip.width as usize * bpe;
                let mut level_slices = Vec::new();
                for slice in 0..slices as u32 {
                    let mut linear = vec![0u8; row * mip.height as usize];
                    for (i, b) in linear.iter_mut().enumerate() {
                        *b = ((i as u32)
                            .wrapping_mul(17)
                            .wrapping_add(level as u32 * 41 + slice * 73 + dxgi))
                            as u8;
                    }
                    layout
                        .tile(&mut tiled, level as u32, slice, &linear, row, linear.len())
                        .unwrap();
                    level_slices.push(linear);
                }
                expected.push(level_slices);
            }
            // Place at an unaligned offset inside a shared MTLBuffer too (test offset handling).
            let src_off = 256usize;
            let src_buf = host
                .device
                .newBufferWithLength_options(
                    src_off + tiled.len(),
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    tiled.as_ptr(),
                    src_buf.contents().as_ptr().cast::<u8>().add(src_off),
                    tiled.len(),
                );
            }
            let view = View {
                buffer: Shared(src_buf),
                offset: src_off,
                copy: false,
                arena_resident: false,
            };
            let tex = HostTexture::make(host, &d, 0).unwrap();
            let res = enqueue_upload(
                host,
                tex.texture(),
                layout,
                &view,
                0,
                0,
                tex.mips,
                tex.slices,
                |l| tex.level_size(l),
                None,
            )
            .expect("gpu detile");
            assert_eq!(res.subresources, tex.mips * tex.slices);
            flush_and_wait();

            for (level, slice_list) in expected.iter().enumerate() {
                let (lw, lh, _) = tex.level_size(level as u32);
                let (ew, eh) = (lw.div_ceil(block), lh.div_ceil(block));
                let row = ew as usize * bpe;
                let mut back = vec![0u8; row * eh as usize];
                for (slice, want) in slice_list.iter().enumerate() {
                    unsafe {
                        tex.texture()
                            .getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                                NonNull::new(back.as_mut_ptr().cast()).unwrap(),
                                row,
                                back.len(),
                                MTLRegion {
                                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                                    size: MTLSize {
                                        width: lw as usize,
                                        height: lh as usize,
                                        depth: 1,
                                    },
                                },
                                level,
                                slice,
                            );
                    }
                    assert_eq!(
                        &back, want,
                        "dxgi={dxgi} {w}x{h}x{slices} level={level} slice={slice}"
                    );
                }
            }
        }

        // 2. Explicit swizzle modes: LINEAR, SW_256B_S, SW_4KB_S, SW_4KB_D, SW_64KB_S, SW_64KB_D + thick 3D
        for (dim, swizzle, w, h, d, mips) in [
            (Dimension::Tex2d, Swizzle::LINEAR, 96, 48, 1, 3),
            (Dimension::Tex2d, Swizzle::SW_256B_S, 64, 64, 1, 4),
            (Dimension::Tex2d, Swizzle::SW_4KB_D, 128, 96, 1, 5),
            (Dimension::Tex2d, Swizzle::SW_64KB_S, 256, 256, 1, 6),
            (Dimension::Tex2d, Swizzle::SW_64KB_D, 256, 128, 1, 5),
            (Dimension::Tex3d, Swizzle::SW_4KB_S, 32, 32, 16, 4),
            (Dimension::Tex3d, Swizzle::SW_64KB_S, 64, 32, 16, 4),
            (Dimension::Tex1d, Swizzle::LINEAR, 256, 1, 1, 1),
        ] {
            let td = TextureDesc {
                dimension: dim,
                width: w,
                height: h,
                depth_or_array: d,
                mips,
                format: 28,
                samples: 1,
                swizzle,
            };
            let layout = &victory_formats::texture::Texture::new(&td).unwrap().planes[0].layout;
            let mut tiled = vec![0u8; layout.size as usize];
            let mut expected = Vec::new();
            for (level, mip) in layout.mips.iter().enumerate() {
                let row = mip.width as usize * 4;
                let image = row * mip.height as usize;
                let mut linear = vec![0u8; image * mip.depth as usize];
                for (i, b) in linear.iter_mut().enumerate() {
                    *b = ((i as u32)
                        .wrapping_mul(29)
                        .wrapping_add(level as u32 * 53 + swizzle.0 * 7))
                        as u8;
                }
                layout
                    .tile(&mut tiled, level as u32, 0, &linear, row, image)
                    .unwrap();
                expected.push(linear);
            }
            let src_buf = host
                .device
                .newBufferWithLength_options(tiled.len(), MTLResourceOptions::StorageModeShared)
                .unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    tiled.as_ptr(),
                    src_buf.contents().as_ptr().cast::<u8>(),
                    tiled.len(),
                );
            }
            let view = View {
                buffer: Shared(src_buf),
                offset: 0,
                copy: false,
                arena_resident: false,
            };
            let rd_dim = match dim {
                Dimension::Tex1d => 2,
                Dimension::Tex2d => 3,
                Dimension::Tex3d => 4,
            };
            let rd = make_desc(rd_dim, 28, u64::from(w), h, d as u16, mips as u16);
            let tex = HostTexture::make(host, &rd, 0).unwrap();
            enqueue_upload(
                host,
                tex.texture(),
                layout,
                &view,
                0,
                0,
                tex.mips,
                tex.slices,
                |l| tex.level_size(l),
                None,
            )
            .expect("gpu detile swizzle");
            flush_and_wait();

            for (level, want) in expected.iter().enumerate() {
                let (lw, lh, ld) = tex.level_size(level as u32);
                let row = lw as usize * 4;
                let image = row * lh as usize;
                let mut back = vec![0u8; image * ld as usize];
                unsafe {
                    tex.texture()
                        .getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                            NonNull::new(back.as_mut_ptr().cast()).unwrap(),
                            if dim == Dimension::Tex1d { 0 } else { row },
                            if dim == Dimension::Tex3d { image } else { 0 },
                            MTLRegion {
                                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                                size: MTLSize {
                                    width: lw as usize,
                                    height: lh as usize,
                                    depth: ld as usize,
                                },
                            },
                            level,
                            0,
                        );
                }
                assert_eq!(&back, want, "dim={dim:?} swizzle={swizzle:?} level={level}");
            }
        }
    }

    /// Verifies `fingerprint_batch` is deterministic and catches 1-byte flips in
    /// both `whole=true` (including odd trailing bytes & unaligned base) and `whole=false`.
    #[test]
    fn gpu_fingerprint_detects_single_byte_mutations() {
        let Some(host) = test_host() else { return };
        let len = 131_077usize; // intentionally not a multiple of 8
        let offset = 3usize; // intentionally unaligned base
        let buf = host
            .device
            .newBufferWithLength_options(offset + len, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let ptr = unsafe { buf.contents().as_ptr().cast::<u8>().add(offset) };
        unsafe {
            for i in 0..len {
                *ptr.add(i) = ((i * 31 + 17) & 0xff) as u8;
            }
        }
        let h0 = run_gpu_hash(host, &buf, offset, len as u32, true);
        let h1 = run_gpu_hash(host, &buf, offset, len as u32, true);
        assert_eq!(h0, h1, "whole hash must be deterministic");

        // Flip very last trailing byte (tests remainder path).
        unsafe { *ptr.add(len - 1) ^= 0x01 };
        let h_last = run_gpu_hash(host, &buf, offset, len as u32, true);
        assert_ne!(h0, h_last, "whole hash must detect last-byte flip");
        unsafe { *ptr.add(len - 1) ^= 0x01 };

        // Flip a byte in the middle.
        unsafe { *ptr.add(65_432) ^= 0x80 };
        let h_mid = run_gpu_hash(host, &buf, offset, len as u32, true);
        assert_ne!(h0, h_mid, "whole hash must detect mid-buffer flip");
        unsafe { *ptr.add(65_432) ^= 0x80 };
        assert_eq!(run_gpu_hash(host, &buf, offset, len as u32, true), h0);

        // Sampled mode (`whole=false`): deterministic and detects flip at byte 0.
        let s0 = run_gpu_hash(host, &buf, offset, len as u32, false);
        assert_eq!(s0, run_gpu_hash(host, &buf, offset, len as u32, false));
        unsafe { *ptr.add(0) ^= 0x40 };
        let s1 = run_gpu_hash(host, &buf, offset, len as u32, false);
        assert_ne!(s0, s1, "sampled hash must detect flip at sample 0");
    }

    /// End-to-end test of batched GPU fingerprinting (`submit_fingerprints` ->
    /// `poll_fingerprints` -> `HostTexture::apply_gpu_fingerprint`) marking a
    /// mutated texture stale while ignoring stale `upload_gen` results.
    #[test]
    fn batched_gpu_fingerprint_marks_mutated_texture_stale() {
        let Some(host) = test_host() else { return };
        let d = make_desc(3, 61, 64, 64, 1, 1);
        let size = crate::resource::texture_layout(&d).unwrap().size as usize;
        let buf = host
            .device
            .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let ptr = buf.contents().as_ptr().cast::<u8>();
        unsafe { std::ptr::write_bytes(ptr, 0x33, size) };
        let tex = Arc::new(HostTexture::make(host, &d, ptr as usize).unwrap());
        tex.upload().unwrap();
        assert!(!tex.stale());

        let view = View {
            buffer: Shared(buf.clone()),
            offset: 0,
            copy: false,
            arena_resident: false,
        };
        // 1. Submit initial baseline batch (sets `gpu_print`, does not mark stale).
        assert!(submit_fingerprints(
            host,
            vec![FingerprintReq {
                texture: Arc::downgrade(&tex),
                upload_gen: 1,
                src_view: view.clone(),
                byte_len: size as u32,
                whole: true
            }]
        ));
        // Wait for the batch command buffer to complete, then poll.
        {
            let state = DETILE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(last) = state.hash_batches.back() {
                last.commands.waitUntilCompleted();
            }
        }
        poll_fingerprints();
        assert!(!tex.stale(), "baseline hash must not mark texture stale");

        // 2. Unchanged second batch: still not stale.
        assert!(submit_fingerprints(
            host,
            vec![FingerprintReq {
                texture: Arc::downgrade(&tex),
                upload_gen: 1,
                src_view: view.clone(),
                byte_len: size as u32,
                whole: true
            }]
        ));
        {
            let state = DETILE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(last) = state.hash_batches.back() {
                last.commands.waitUntilCompleted();
            }
        }
        poll_fingerprints();
        assert!(!tex.stale(), "unchanged buffer must stay current");

        // 3. Mutate 1 byte; stale `upload_gen=0` result is ignored, current `upload_gen=1` marks stale!
        unsafe { *ptr.add(size / 2) ^= 0xFF };
        assert!(submit_fingerprints(
            host,
            vec![FingerprintReq {
                texture: Arc::downgrade(&tex),
                upload_gen: 0,
                src_view: view.clone(),
                byte_len: size as u32,
                whole: true
            }]
        ));
        {
            let state = DETILE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(last) = state.hash_batches.back() {
                last.commands.waitUntilCompleted();
            }
        }
        poll_fingerprints();
        assert!(!tex.stale(), "mismatched upload_gen must be ignored");

        assert!(submit_fingerprints(
            host,
            vec![FingerprintReq {
                texture: Arc::downgrade(&tex),
                upload_gen: 1,
                src_view: view,
                byte_len: size as u32,
                whole: true
            }]
        ));
        {
            let state = DETILE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(last) = state.hash_batches.back() {
                last.commands.waitUntilCompleted();
            }
        }
        poll_fingerprints();
        assert!(tex.stale(), "1-byte mutation must mark texture stale");
    }
}
