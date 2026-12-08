//! `XH_GPU_DUMP=<k>`: what each render pass of one frame left in its colour
//! targets, for finding the pass where the picture goes wrong (black, NaN).
//!
//! The frame is the k-th after the first frame of the world (more than a
//! thousand calls, `stats::frame`). At the end of each of its render passes
//! every colour target (of a 2D texture, one sample) is copied into a
//! shared buffer in the same command buffer; after the submission's wait
//! (`Run::flush`) the copies are read: one log line per target (format,
//! size, mean of the finite values per channel, the share of NaN, of
//! infinities and of all-zero texels) and, with `XH_GPU_SCREENSHOT=<dir>`,
//! a BMP of it at most 480 texels wide (`dump-<pass>-<target>.bmp`; HDR
//! values shown as x / (1 + x)). DEBUG ONLY.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary, MTLOrigin,
    MTLPixelFormat as P, MTLResourceOptions, MTLSize, MTLTexture, MTLTextureType,
};

use super::{Host, Texture};

/// The frame number of the first frame of the world (0: not yet).
static FIRST_WORLD: AtomicU64 = AtomicU64::new(0);
/// Passes dumped so far.
static PASSES: AtomicU64 = AtomicU64::new(0);

/// `XH_GPU_DUMP=<k>[,<k>...]`: the world frames dumped.
fn wanted() -> &'static [u64] {
    static K: OnceLock<Vec<u64>> = OnceLock::new();
    K.get_or_init(|| {
        std::env::var("XH_GPU_DUMP")
            .unwrap_or_default()
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect()
    })
}

/// `stats::frame` saw a frame of the world: the frame number (presents so
/// far).
pub(crate) fn world_frame(frame: u64) {
    if !wanted().is_empty() || tally_range().is_some() {
        let _ = FIRST_WORLD.compare_exchange(0, frame, Relaxed, Relaxed);
    }
}

/// Whether passes of frame `frame` (`Run::frame`) are dumped.
pub(crate) fn active(frame: u32) -> bool {
    let wanted = wanted();
    if wanted.is_empty() {
        return false;
    }
    TIMED_START.get_or_init(std::time::Instant::now);
    let first = FIRST_WORLD.load(Relaxed);
    if first == 0 || u64::from(frame) < first {
        return false;
    }
    if timed(frame) {
        return true;
    }
    let at = u64::from(frame) - first;
    // (`XH_GPU_DUMP_EVERY=<n>`: every n-th world frame from the first one
    // named on: the title's shots begin at another frame in every run.)
    static EVERY: OnceLock<u64> = OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("XH_GPU_DUMP_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    });
    wanted.contains(&at)
        || (every != 0
            && wanted
                .first()
                .is_some_and(|&start| at >= start && (at - start) % every == 0))
}

/// Whether a frame has been chosen for a dump by `XH_GPU_DUMP_SECONDS`.
fn dump_chosen() -> bool {
    CHOSEN_ANY.load(Relaxed)
}
static CHOSEN_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// When the first frame was asked about (`XH_GPU_DUMP_SECONDS`' zero).
static TIMED_START: OnceLock<std::time::Instant> = OnceLock::new();

/// `XH_GPU_DUMP_SECONDS=<s>[,<s>...]` (rising; with `XH_GPU_DUMP` set, to a
/// frame never reached if no frame is wanted by number): the first frame of
/// the world at or after each of these times is dumped too. The seconds
/// count from the first frame asked about (the first submission: within a
/// second of a run's first screenshot, the zero of `strip.py`'s labels), so
/// that a moment of a scripted run (`XH_KEYS`) is dumped whatever the frame
/// rate made its frame number.
fn timed(frame: u32) -> bool {
    static TIMES: OnceLock<Vec<f64>> = OnceLock::new();
    static SEEN: AtomicU64 = AtomicU64::new(0);
    static NEXT: AtomicU64 = AtomicU64::new(0);
    static CHOSEN: AtomicU64 = AtomicU64::new(u64::MAX);
    let times = TIMES.get_or_init(|| {
        std::env::var("XH_GPU_DUMP_SECONDS")
            .unwrap_or_default()
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect()
    });
    if times.is_empty() {
        return false;
    }
    let frame = u64::from(frame);
    if SEEN.swap(frame, Relaxed) != frame {
        let next = NEXT.load(Relaxed) as usize;
        if times.get(next).is_some_and(|&at| {
            TIMED_START
                .get()
                .is_some_and(|s| s.elapsed().as_secs_f64() >= at)
        }) {
            NEXT.store(next as u64 + 1, Relaxed);
            CHOSEN.store(frame, Relaxed);
            CHOSEN_ANY.store(true, Relaxed);
            tracing::warn!(
                frame,
                seconds = times[next],
                "XH_GPU_DUMP_SECONDS: this frame is dumped"
            );
        }
    }
    // (`XH_GPU_DUMP_RUN=<n>`: and the n frames after each chosen one: what
    // one frame writes and the next reads, by texture id.)
    static RUN: OnceLock<u64> = OnceLock::new();
    let run = *RUN.get_or_init(|| {
        std::env::var("XH_GPU_DUMP_RUN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    });
    let chosen = CHOSEN.load(Relaxed);
    chosen != u64::MAX && frame >= chosen && frame <= chosen + run
}

/// `XH_GPU_CULL_TALLY=<from>-<to>` (world frames, counted as `XH_GPU_DUMP`'s
/// are): in these frames the records of indirect executions are read by the
/// CPU (as in a dumped frame, but nothing else is dumped) and counted, one
/// line a frame: by kind of execution, how many records, how many of them
/// with a first number of zero (a mesh draw the title's culling left
/// nothing of), and the sum of the first numbers. For what the culling
/// does from frame to frame of one shot.
fn tally_range() -> Option<(u64, u64)> {
    static R: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    *R.get_or_init(|| {
        let v = std::env::var("XH_GPU_CULL_TALLY").ok()?;
        let (a, b) = v.split_once('-')?;
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    })
}

/// Whether the indirect records of frame `frame` are counted.
pub(crate) fn tally(frame: u32) -> bool {
    let Some((from, to)) = tally_range() else {
        return false;
    };
    let first = FIRST_WORLD.load(Relaxed);
    first != 0 && u64::from(frame) >= first + from && u64::from(frame) <= first + to
}

/// Whether the indirect records of frame `frame` are read by the CPU.
pub(crate) fn on_cpu(frame: u32) -> bool {
    active(frame) || tally(frame)
}

/// The frame being counted, and by kind: records, records with a first
/// number of zero, the sum of the first numbers.
static TALLY: Mutex<(u32, BTreeMap<u32, [u64; 3]>)> = Mutex::new((0, BTreeMap::new()));

pub(crate) fn tally_records(frame: u32, kind: u32, first: impl Iterator<Item = u32>) {
    let mut tally = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    if tally.0 != frame {
        if !tally.1.is_empty() {
            let by_kind: Vec<String> = tally
                .1
                .iter()
                .map(|(kind, [n, zero, sum])| {
                    format!("kind {kind}: {n} records, {zero} zero, sum {sum}")
                })
                .collect();
            tracing::warn!(frame = tally.0, by_kind = %by_kind.join(" | "), "XH_GPU_CULL_TALLY");
        }
        *tally = (frame, BTreeMap::new());
    }
    let e = tally.1.entry(kind).or_insert([0; 3]);
    for v in first {
        e[0] += 1;
        e[1] += u64::from(v == 0);
        e[2] += u64::from(v);
    }
}

/// One colour target of a pass, as `Run::pass` attached it.
pub(crate) struct Attached {
    pub(crate) view: Texture,
    pub(crate) format: P,
    pub(crate) level: u32,
    pub(crate) slice: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) index: usize,
    /// A texel block of a 3D texture: where it starts (x, y, z); the copy is
    /// `width` x `height` x 1 from there, slice 0.
    pub(crate) origin: Option<(u32, u32, u32)>,
}

struct Pending {
    pass: u64,
    label: String,
    target: Attached,
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    bytes: usize,
}
// SAFETY: Metal buffers and textures are free-threaded.
unsafe impl Send for Pending {}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

fn texel_bytes(format: P) -> Option<usize> {
    Some(match format {
        P::RGBA32Float => 16,
        P::RGBA16Float | P::RG32Float | P::RG32Uint => 8,
        P::RGBA8Unorm
        | P::RGBA8Unorm_sRGB
        | P::BGRA8Unorm
        | P::BGRA8Unorm_sRGB
        | P::RG11B10Float
        | P::RGB10A2Unorm
        | P::RG16Float
        | P::R32Float
        | P::R32Uint
        | P::RGB9E5Float => 4,
        P::R16Float | P::RG8Unorm | P::R16Uint => 2,
        P::R8Unorm => 1,
        _ => return None,
    })
}

fn is_bc(format: P) -> bool {
    matches!(
        format,
        P::BC1_RGBA
            | P::BC1_RGBA_sRGB
            | P::BC2_RGBA
            | P::BC2_RGBA_sRGB
            | P::BC3_RGBA
            | P::BC3_RGBA_sRGB
            | P::BC4_RUnorm
            | P::BC4_RSnorm
            | P::BC5_RGUnorm
            | P::BC5_RGSnorm
            | P::BC6H_RGBFloat
            | P::BC6H_RGBUfloat
            | P::BC7_RGBAUnorm
            | P::BC7_RGBAUnorm_sRGB
    )
}

struct BcDumpPipelines {
    tex2d: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    tex2d_array: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}
unsafe impl Send for BcDumpPipelines {}
unsafe impl Sync for BcDumpPipelines {}

fn bc_dump_pipelines(host: &Host) -> Option<&'static BcDumpPipelines> {
    static CACHE: OnceLock<Option<BcDumpPipelines>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let src = r#"
#include <metal_stdlib>
using namespace metal;
struct D { uint w, h, level, slice; };
static inline uchar4 pack_rgba8(float4 c) {
    float4 s = clamp(c, 0.0f, 1.0f) * 255.0f + 0.5f;
    return uchar4(uchar(s.x), uchar(s.y), uchar(s.z), uchar(s.w));
}
kernel void dump_bc_2d(texture2d<float, access::read> tex [[texture(0)]], device uchar4 *out [[buffer(0)]], constant D &d [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= d.w || gid.y >= d.h) return;
    out[gid.y * d.w + gid.x] = pack_rgba8(tex.read(gid, d.level));
}
kernel void dump_bc_2d_array(texture2d_array<float, access::read> tex [[texture(0)]], device uchar4 *out [[buffer(0)]], constant D &d [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= d.w || gid.y >= d.h) return;
    out[gid.y * d.w + gid.x] = pack_rgba8(tex.read(gid, d.slice, d.level));
}
"#;
            let lib = host.device.newLibraryWithSource_options_error(&NSString::from_str(src), None).ok()?;
            let f2 = lib.newFunctionWithName(&NSString::from_str("dump_bc_2d"))?;
            let f2a = lib.newFunctionWithName(&NSString::from_str("dump_bc_2d_array"))?;
            let tex2d = host.device.newComputePipelineStateWithFunction_error(&f2).ok()?;
            let tex2d_array = host.device.newComputePipelineStateWithFunction_error(&f2a).ok()?;
            Some(BcDumpPipelines { tex2d, tex2d_array })
        })
        .as_ref()
}

/// After a pass of a dumped frame ended: copies of its colour targets go
/// into buffers in `commands`.
pub(crate) fn after_pass(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    label: String,
    targets: Vec<Attached>,
) {
    let pass = PASSES.fetch_add(1, Relaxed);
    let Some(blit) = commands.blitCommandEncoder() else {
        return;
    };
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let mut bc_targets: Vec<Attached> = Vec::new();
    for target in targets {
        // (Depth: its depth plane, read as one float a texel.)
        let depth = matches!(
            target.format,
            P::Depth32Float | P::Depth32Float_Stencil8 | P::Depth16Unorm
        );
        let sixteen = target.format == P::Depth16Unorm;
        let mut target = target;
        let Some(bytes) = (if depth {
            Some(if sixteen { 2 } else { 4 })
        } else {
            texel_bytes(target.format)
        }) else {
            if is_bc(target.format)
                && matches!(
                    target.view.0.textureType(),
                    MTLTextureType::Type2D | MTLTextureType::Type2DArray
                )
            {
                bc_targets.push(target);
            } else {
                tracing::info!(pass, index = target.index, format = ?target.format, "XH_GPU_DUMP: a target of a format not decoded");
            }
            continue;
        };
        let (w, h) = (target.width as usize, target.height as usize);
        // (At most 512 MiB of copies waiting for the submission's end: a
        // frame's dispatches write hundreds of large textures.)
        if pending
            .iter()
            .map(|p| p.target.width as usize * p.target.height as usize * p.bytes)
            .sum::<usize>()
            + w * h * bytes
            > 512 << 20
        {
            tracing::warn!(pass, index = target.index, label = %label, "XH_GPU_DUMP: a target not copied (512 MiB of copies wait for this submission's end)");
            continue;
        }
        let Some(buffer) = host
            .device
            .newBufferWithLength_options(w * h * bytes, MTLResourceOptions::StorageModeShared)
        else {
            continue;
        };
        if depth {
            let options = if target.format == P::Depth32Float_Stencil8 {
                objc2_metal::MTLBlitOption::DepthFromDepthStencil
            } else {
                objc2_metal::MTLBlitOption::empty()
            };
            // SAFETY: the depth plane of a whole level into a buffer of its size.
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                    &target.view.0,
                    target.slice as usize,
                    target.level as usize,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize { width: w, height: h, depth: 1 },
                    &buffer,
                    0,
                    w * bytes,
                    w * h * bytes,
                    options,
                );
            }
            // (A 16-bit plane: its codes.)
            target.format = if sixteen { P::R16Uint } else { P::R32Float };
            pending.push(Pending {
                pass,
                label: label.clone(),
                target,
                buffer,
                bytes,
            });
            continue;
        }
        let (slice, origin) = match target.origin {
            Some((x, y, z)) => (
                0,
                MTLOrigin {
                    x: x as usize,
                    y: y as usize,
                    z: z as usize,
                },
            ),
            None => (target.slice as usize, MTLOrigin { x: 0, y: 0, z: 0 }),
        };
        // SAFETY: the whole level of a 2D texture (or slice), or a block of
        // one depth slice of a 3D one, into a buffer of its size.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &target.view.0,
                slice,
                target.level as usize,
                origin,
                MTLSize { width: w, height: h, depth: 1 },
                &buffer,
                0,
                w * bytes,
                w * h * bytes,
            );
        }
        pending.push(Pending {
            pass,
            label: label.clone(),
            target,
            buffer,
            bytes,
        });
    }
    blit.endEncoding();
    if !bc_targets.is_empty()
        && let Some(pipes) = bc_dump_pipelines(host)
        && let Some(enc) = commands.computeCommandEncoder()
    {
        for mut target in bc_targets {
            let (w, h) = (target.width as usize, target.height as usize);
            let bytes = 4usize;
            if w == 0
                || h == 0
                || pending
                    .iter()
                    .map(|p| p.target.width as usize * p.target.height as usize * p.bytes)
                    .sum::<usize>()
                    + w * h * bytes
                    > 512 << 20
            {
                continue;
            }
            let Some(buffer) = host
                .device
                .newBufferWithLength_options(w * h * bytes, MTLResourceOptions::StorageModeShared)
            else {
                continue;
            };
            let is_arr = target.view.0.textureType() == MTLTextureType::Type2DArray;
            let pipe = if is_arr {
                &pipes.tex2d_array
            } else {
                &pipes.tex2d
            };
            enc.setComputePipelineState(pipe);
            let params: [u32; 4] = [target.width, target.height, target.level, target.slice];
            // SAFETY: valid texture, buffer, and 16-byte params matching kernel signature.
            unsafe {
                enc.setTexture_atIndex(Some(&*target.view.0), 0);
                enc.setBuffer_offset_atIndex(Some(&*buffer), 0, 0);
                enc.setBytes_length_atIndex(
                    std::ptr::NonNull::new(params.as_ptr().cast_mut().cast()).unwrap(),
                    16,
                    1,
                );
            }
            let gw = (w + 7) / 8;
            let gh = (h + 7) / 8;
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: gw,
                    height: gh,
                    depth: 1,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
            let orig_fmt = target.format;
            target.format = P::RGBA8Unorm;
            pending.push(Pending {
                pass,
                label: format!("{label} [decoded {orig_fmt:?}]"),
                target,
                buffer,
                bytes,
            });
        }
        enc.endEncoding();
    }
}

fn half(h: u16) -> f32 {
    let (sign, exp, mant) = (
        (h >> 15) as u32,
        ((h >> 10) & 0x1f) as u32,
        (h & 0x3ff) as u32,
    );
    let bits = match (exp, mant) {
        (0, 0) => sign << 31,
        (0, m) => {
            // subnormal
            let v = m as f32 / 1024.0 * 2f32.powi(-14);
            return if sign == 1 { -v } else { v };
        }
        (31, 0) => sign << 31 | 0x7f80_0000,
        (31, m) => sign << 31 | 0x7fc0_0000 | m << 13,
        (e, m) => sign << 31 | (e + 112) << 23 | m << 13,
    };
    f32::from_bits(bits)
}

fn small_float(v: u32, mant_bits: u32) -> f32 {
    let (exp, mant) = (v >> mant_bits, v & ((1 << mant_bits) - 1));
    match exp {
        0 => mant as f32 / (1 << mant_bits) as f32 * 2f32.powi(-14),
        31 => {
            if mant == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => (1.0 + mant as f32 / (1 << mant_bits) as f32) * 2f32.powi(e as i32 - 15),
    }
}

/// A texel as up to four floats.
fn texel(format: P, b: &[u8]) -> [f32; 4] {
    let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let f32_at = |i: usize| f32::from_bits(u32_at(i));
    match format {
        P::RGBA32Float => [f32_at(0), f32_at(4), f32_at(8), f32_at(12)],
        P::RG32Float => [f32_at(0), f32_at(4), 0.0, 1.0],
        P::RGBA16Float => [
            half(u16_at(0)),
            half(u16_at(2)),
            half(u16_at(4)),
            half(u16_at(6)),
        ],
        P::RG16Float => [half(u16_at(0)), half(u16_at(2)), 0.0, 1.0],
        P::R16Float => [half(u16_at(0)), 0.0, 0.0, 1.0],
        P::R32Float => [f32_at(0), 0.0, 0.0, 1.0],
        P::R32Uint => [u32_at(0) as f32, 0.0, 0.0, 1.0],
        // (The hair visibility buffer: a 64-bit word a texel, its upper
        // half the depth; summarised as words below.)
        P::RG32Uint => [(u32_at(4) >> 8) as f32 / 16_777_216.0, 0.0, 0.0, 1.0],
        P::R16Uint => [f32::from(u16_at(0)), 0.0, 0.0, 1.0],
        P::RGB9E5Float => {
            let v = u32_at(0);
            let scale = 2f32.powi((v >> 27) as i32 - 24);
            [
                (v & 511) as f32 * scale,
                (v >> 9 & 511) as f32 * scale,
                (v >> 18 & 511) as f32 * scale,
                1.0,
            ]
        }
        P::RGBA8Unorm | P::RGBA8Unorm_sRGB => [
            b[0] as f32 / 255.0,
            b[1] as f32 / 255.0,
            b[2] as f32 / 255.0,
            b[3] as f32 / 255.0,
        ],
        P::BGRA8Unorm | P::BGRA8Unorm_sRGB => [
            b[2] as f32 / 255.0,
            b[1] as f32 / 255.0,
            b[0] as f32 / 255.0,
            b[3] as f32 / 255.0,
        ],
        P::RG8Unorm => [b[0] as f32 / 255.0, b[1] as f32 / 255.0, 0.0, 1.0],
        P::R8Unorm => [b[0] as f32 / 255.0, 0.0, 0.0, 1.0],
        P::RGB10A2Unorm => {
            let v = u32_at(0);
            [
                (v & 0x3ff) as f32 / 1023.0,
                (v >> 10 & 0x3ff) as f32 / 1023.0,
                (v >> 20 & 0x3ff) as f32 / 1023.0,
                (v >> 30) as f32 / 3.0,
            ]
        }
        P::RG11B10Float => {
            let v = u32_at(0);
            [
                small_float(v & 0x7ff, 6),
                small_float(v >> 11 & 0x7ff, 6),
                small_float(v >> 22, 5),
                1.0,
            ]
        }
        _ => [0.0; 4],
    }
}

/// The dumped frame's draws, by the colour targets they draw into and what
/// became of them (ran, or why skipped): (count, a pixel stage's hash).
static DRAWS: Mutex<BTreeMap<(String, &'static str), (u64, String)>> = Mutex::new(BTreeMap::new());

/// The dumped frame's draws by (length of the targets' text: tells the
/// G-buffer's from others, outcome, geometry stage and hash).
static GEOMETRY: Mutex<BTreeMap<(usize, &'static str, String), u64>> = Mutex::new(BTreeMap::new());

/// The dumped frame's draws in the order the title made them, runs of the
/// same line as one: (line, how many).
static ORDER: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());

/// One draw of the dumped frame, in order (`line`: its targets, programs
/// and the state that decides which pixels it may write).
pub(crate) fn ordered(line: String) {
    let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
    match order.last_mut() {
        Some((last, n)) if *last == line => *n += 1,
        _ => order.push((line, 1)),
    }
}

thread_local! {
    /// The indirect records of the draw being encoded, as text.
    static RECORDS: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

pub(crate) fn records(text: String) {
    RECORDS.with(|r| *r.borrow_mut() = text);
}

pub(crate) fn take_records() -> String {
    RECORDS.with(|r| std::mem::take(&mut *r.borrow_mut()))
}

/// `Run::draw` in the dumped frame: what became of one draw.
pub(crate) fn draw(targets: String, outcome: &'static str, pixel: &str, geometry: String) {
    // (By geometry stage too: which programs' draws ran and which were lost.)
    *GEOMETRY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry((targets.len(), outcome, geometry))
        .or_insert(0) += 1;
    let mut draws = DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    let e = draws
        .entry((targets, outcome))
        .or_insert_with(|| (0, pixel.to_owned()));
    e.0 += 1;
}

/// `XH_MEM_FIND=<f32>,<f32>,...` (with `XH_GPU_DUMP_SECONDS`): at the first
/// dumped frame, the title's committed memory is searched for these floats in
/// a row, and each place found (at most 40) is logged with 96 floats around
/// it (from 64 bytes before): where the title keeps a block of tunables it
/// copies into a constant buffer, so that its neighbours can be read.
fn find_in_memory() {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Ok(raw) = std::env::var("XH_MEM_FIND") else {
        return;
    };
    if DONE.swap(true, Relaxed) {
        return;
    }
    // (On a thread of its own, at a low priority and in slices: run xa8's
    // search on the title's submission thread held the title past its 30 s
    // watchdog.)
    let _ = std::thread::Builder::new()
        .name("xh-mem-find".into())
        .spawn(move || {
            for one in raw.split(';') {
                let pattern: Vec<u8> = one
                    .split(',')
                    .filter_map(|v| v.trim().parse::<f32>().ok())
                    .flat_map(f32::to_le_bytes)
                    .collect();
                if pattern.len() >= 8 {
                    search(&pattern, one);
                }
            }
        });
}

fn search(pattern: &[u8], text: &str) {
    let started = std::time::Instant::now();
    let (mut found, mut scanned) = (0usize, 0usize);
    let mut chunk = vec![0u8; 1 << 20];
    let ranges = xenora_host::services::memory::vm::census_ranges();
    let total: usize = ranges.iter().map(|(lo, hi, ..)| hi - lo).sum();
    let mut said = 0usize;
    'all: for (lo, hi, ..) in ranges {
        if scanned >> 29 != said {
            said = scanned >> 29;
            tracing::warn!(
                pattern = text,
                scanned_mb = scanned >> 20,
                total_mb = total >> 20,
                found,
                seconds = started.elapsed().as_secs(),
                "XH_MEM_FIND: searching"
            );
        }
        let mut at = lo;
        while at < hi {
            let n = (hi - at).min(chunk.len());
            if crate::null::read_into(at as *const u8, &mut chunk[..n]) {
                scanned += n;
                let mut i = 0;
                while let Some(k) = chunk[i..n]
                    .windows(pattern.len())
                    .position(|w| w == pattern)
                {
                    let hit = at + i + k;
                    let mut around = [0u8; 384];
                    let from = hit.saturating_sub(64);
                    if crate::null::read_into(from as *const u8, &mut around) {
                        let floats: Vec<f32> = around
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        tracing::warn!(
                            pattern = text,
                            address = format_args!("{hit:#x}"),
                            from = format_args!("{from:#x}"),
                            ?floats,
                            "XH_MEM_FIND: the pattern found (floats from 64 bytes before it)"
                        );
                    }
                    // (The first hits of a pattern: where they live, and the
                    // 64-bit words around them read as pointers: what each
                    // points at, its first word (a vtable, if an object) and
                    // where that lies in the title's image.)
                    if found < 4 {
                        describe_place(hit);
                    }
                    found += 1;
                    if found >= 60 {
                        break 'all;
                    }
                    i += k + 4;
                }
            }
            at += n.saturating_sub(pattern.len()).max(1);
            // (A slice a millisecond apart: the title's threads keep their cores.)
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    tracing::warn!(
        pattern = text,
        found,
        scanned_mb = scanned >> 20,
        ms = started.elapsed().as_millis() as u64,
        "XH_MEM_FIND: the title's memory searched (done; of all the committed memory)"
    );
}

fn describe_place(hit: usize) {
    use xenora_host::services::memory::vm;
    let (lo, hi) = (hit.saturating_sub(0x200) & !0xf, (hit + 0x400) & !0xf);
    for line in vm::describe_range(lo, hi).lines().take(6) {
        tracing::warn!(
            address = format_args!("{hit:#x}"),
            "XH_MEM_FIND: allocation: {line}"
        );
    }
    let (report, _) = vm::page_report(hit);
    for line in report.lines().take(4) {
        tracing::warn!(
            address = format_args!("{hit:#x}"),
            "XH_MEM_FIND: page: {line}"
        );
    }
    let mut words = [0u8; 0x600];
    if !crate::null::read_into(lo as *const u8, &mut words) {
        return;
    }
    let mut lines = Vec::new();
    for (i, w) in words.chunks_exact(8).enumerate() {
        let v = u64::from_le_bytes(w.try_into().unwrap_or([0; 8]));
        // (Words that look like title addresses: what is there.)
        if !(0x1_0000_0000..0x8000_0000_0000).contains(&v) {
            continue;
        }
        let mut head = [0u8; 32];
        if !crate::null::read_into(v as *const u8, &mut head) {
            continue;
        }
        let first = u64::from_le_bytes(head[..8].try_into().unwrap_or([0; 8]));
        let text: String = head
            .iter()
            .map(|&b| {
                if b.is_ascii_graphic() || b == b' ' {
                    b as char
                } else {
                    '.'
                }
            })
            .collect();
        lines.push(format!(
            "+{:#x}: {v:#x} -> [{first:#x} = {}] {:?}",
            lo + i * 8,
            xenora_host::module::describe(first as usize),
            text
        ));
        if lines.len() >= 40 {
            break;
        }
    }
    let raw: Vec<String> = words
        .chunks_exact(8)
        .map(|w| format!("{:x}", u64::from_le_bytes(w.try_into().unwrap_or([0; 8]))))
        .collect();
    tracing::warn!(address = format_args!("{hit:#x}"), from = format_args!("{lo:#x}"), words = %raw.join(" "), "XH_MEM_FIND: 1.5 KiB around the place, as 64-bit words");
    for l in lines {
        tracing::warn!(
            address = format_args!("{hit:#x}"),
            "XH_MEM_FIND: a pointer near it: {l}"
        );
    }
}

/// After the submission's wait: the copies are read, logged and written.
pub(crate) fn settle() {
    if dump_chosen() {
        find_in_memory();
    }
    for ((targets, outcome), (n, pixel)) in
        std::mem::take(&mut *DRAWS.lock().unwrap_or_else(|e| e.into_inner()))
    {
        tracing::warn!(targets = %targets, outcome, n, pixel = %pixel, "XH_GPU_DUMP: draws of the frame by targets and outcome");
    }
    for ((targets, outcome, geometry), n) in
        std::mem::take(&mut *GEOMETRY.lock().unwrap_or_else(|e| e.into_inner()))
    {
        tracing::warn!(targets, outcome, n, geometry = %geometry, "XH_GPU_DUMP: draws of the frame by geometry stage");
    }
    for (seq, (line, n)) in std::mem::take(&mut *ORDER.lock().unwrap_or_else(|e| e.into_inner()))
        .into_iter()
        .enumerate()
    {
        tracing::warn!(seq, n, line = %line, "XH_GPU_DUMP: draws of the frame in order");
    }
    let pending = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
    for p in pending {
        let (w, h) = (p.target.width as usize, p.target.height as usize);
        // SAFETY: a shared buffer of w * h texels the GPU has finished writing.
        let data = unsafe {
            std::slice::from_raw_parts(p.buffer.contents().as_ptr() as *const u8, w * h * p.bytes)
        };
        let (mut sum, mut finite) = ([0f64; 4], [0u64; 4]);
        let (mut lo, mut hi) = ([f32::INFINITY; 4], [f32::NEG_INFINITY; 4]);
        let (mut nans, mut infs, mut zeros) = (0u64, 0u64, 0u64);
        for t in data.chunks_exact(p.bytes) {
            let v = texel(p.target.format, t);
            if v.iter().any(|x| x.is_nan()) {
                nans += 1;
            }
            if v.iter().any(|x| x.is_infinite()) {
                infs += 1;
            }
            if t.iter().all(|&b| b == 0) {
                zeros += 1;
            }
            for c in 0..4 {
                if v[c].is_finite() {
                    sum[c] += f64::from(v[c]);
                    finite[c] += 1;
                    lo[c] = lo[c].min(v[c]);
                    hi[c] = hi[c].max(v[c]);
                }
            }
        }
        let n = (w * h).max(1) as f64;
        let mean: Vec<String> = (0..4)
            .map(|c| format!("{:.4}", sum[c] / finite[c].max(1) as f64))
            .collect();
        // (The sun shadow atlas, four cascades one above the other: each
        // quarter's raw values, as the BMP saturates them.)
        if h == 4 * w && p.bytes == 2 {
            for c in 0..4 {
                let band = &data[c * w * w * 2..(c + 1) * w * w * 2];
                let (mut lo, mut hi, mut sum, mut zero, mut full) =
                    (u16::MAX, 0u16, 0u64, 0u64, 0u64);
                for t in band.chunks_exact(2) {
                    let v = u16::from_le_bytes([t[0], t[1]]);
                    lo = lo.min(v);
                    hi = hi.max(v);
                    sum += u64::from(v);
                    zero += u64::from(v == 0);
                    full += u64::from(v == u16::MAX);
                }
                let n = (w * w) as f64;
                tracing::warn!(pass = p.pass, label = %p.label, cascade = c, min = lo, max = hi, mean = format!("{:.1}", sum as f64 / n), zero_pct = format!("{:.2}", zero as f64 * 100.0 / n), max_value_pct = format!("{:.2}", full as f64 * 100.0 / n), "XH_GPU_DUMP: a shadow atlas cascade's raw 16-bit values");
            }
        }
        let range: Vec<String> = (0..4)
            .filter(|&c| finite[c] > 0)
            .map(|c| format!("{:.4}..{:.4}", lo[c], hi[c]))
            .collect();
        // (A packed integer image, a shadow tracer's visibility bits among
        // them: the share of bits set.)
        if matches!(
            p.target.format,
            P::R32Uint | P::RG32Uint | P::RGBA32Uint | P::R16Uint | P::R8Uint
        ) {
            let set: u64 = data.iter().map(|b| u64::from(b.count_ones())).sum();
            tracing::warn!(pass = p.pass, target = p.target.index, label = %p.label, width = w, height = h, bits_set_pct = format!("{:.3}", set as f64 * 100.0 / (data.len().max(1) * 8) as f64), "XH_GPU_DUMP: bits set in an integer image");
        }
        // How bright, and how unevenly: the luminance at the median, the
        // 90th and the 99th hundredth of the texels and the largest (of a
        // scene, a mean says little: a sunlit patch is a hundred times the
        // room beside it). A 32-bit integer image is read as shared-exponent
        // colour for this (R9G9B9E5: the title's diffuse light images are
        // stored so), every third texel of either.
        let bright = match p.target.format {
            P::RGBA16Float | P::RG11B10Float | P::RGBA32Float | P::R32Uint | P::RGB9E5Float => {
                let e5 = p.target.format == P::R32Uint;
                let mut lums: Vec<f32> = data
                    .chunks_exact(p.bytes)
                    .step_by(3)
                    .map(|t| {
                        let c = if e5 {
                            let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                            let scale = 2f32.powi((v >> 27) as i32 - 24);
                            [
                                (v & 511) as f32 * scale,
                                (v >> 9 & 511) as f32 * scale,
                                (v >> 18 & 511) as f32 * scale,
                                1.0,
                            ]
                        } else {
                            texel(p.target.format, t)
                        };
                        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                    })
                    .filter(|l| l.is_finite())
                    .collect();
                lums.sort_unstable_by(f32::total_cmp);
                let at = |q: f64| {
                    lums.get(((lums.len() as f64 - 1.0) * q) as usize)
                        .copied()
                        .unwrap_or(0.0)
                };
                let over = lums.iter().rev().take_while(|&&l| l > 100.0).count() as f64 * 100.0
                    / lums.len().max(1) as f64;
                format!(
                    "{}min {:.2e} p10 {:.2e} p50 {:.2e} p90 {:.2e} p99 {:.2e} max {:.2e} over100 {over:.2}%",
                    if e5 { "as rgb9e5: " } else { "" },
                    at(0.0),
                    at(0.1),
                    at(0.5),
                    at(0.9),
                    at(0.99),
                    at(1.0)
                )
            }
            // (A display-referred picture, 0..1: how much of it is
            // saturated, any of r, g, b at its top code.)
            P::RGB10A2Unorm
            | P::RGBA8Unorm
            | P::RGBA8Unorm_sRGB
            | P::BGRA8Unorm
            | P::BGRA8Unorm_sRGB => {
                let n = (data.len() / p.bytes).max(1);
                let sat = data
                    .chunks_exact(p.bytes)
                    .filter(|t| texel(p.target.format, t)[..3].iter().any(|&c| c >= 0.999))
                    .count();
                let mut lums: Vec<f32> = data
                    .chunks_exact(p.bytes)
                    .step_by(3)
                    .map(|t| {
                        let c = texel(p.target.format, t);
                        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                    })
                    .collect();
                lums.sort_unstable_by(f32::total_cmp);
                let at = |q: f64| {
                    lums.get(((lums.len() as f64 - 1.0) * q) as usize)
                        .copied()
                        .unwrap_or(0.0)
                };
                format!(
                    "display: p50 {:.3} p90 {:.3} p99 {:.3} saturated {:.2}%",
                    at(0.5),
                    at(0.9),
                    at(0.99),
                    sat as f64 * 100.0 / n as f64
                )
            }
            _ => String::new(),
        };
        // (A 1D texture, a curve: 8 of its texels, evenly spaced, first channel.)
        if p.target.index >= 300 && h == 1 && w > 1 {
            let samples: Vec<String> = (0..8)
                .map(|i| {
                    let x = i * (w - 1) / 7;
                    format!(
                        "[{x}] {:.4}",
                        texel(p.target.format, &data[x * p.bytes..(x + 1) * p.bytes])[0]
                    )
                })
                .collect();
            tracing::warn!(pass = p.pass, label = %p.label, width = w, format = ?p.target.format, samples = %samples.join(" "), "XH_GPU_DUMP: a 1D texture (a curve), 8 texels");
        }
        // (A small 32-bit integer image, the tile masks of the tiled
        // lighting among them: every word.)
        if p.target.format == P::R32Uint && w * h <= 256 {
            let words: Vec<String> = data
                .chunks_exact(4)
                .map(|t| format!("{:x}", u32::from_le_bytes([t[0], t[1], t[2], t[3]])))
                .collect();
            let rows: Vec<String> = words.chunks(w.max(1)).map(|r| r.join(" ")).collect();
            tracing::warn!(pass = p.pass, target = p.target.index, label = %p.label, width = w, height = h, words = %rows.join(" | "), "XH_GPU_DUMP: the words of a small integer image (rows from the top)");
        }
        if p.target.format == P::R8Unorm && w * h <= 256 {
            let rows: Vec<String> = data
                .chunks(w.max(1))
                .map(|r| {
                    r.iter()
                        .map(|b| format!("{b:x}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .collect();
            tracing::warn!(pass = p.pass, target = p.target.index, label = %p.label, width = w, height = h, bytes = %rows.join(" | "), "XH_GPU_DUMP: the bytes of a small 8-bit image (rows from the top)");
        }
        // (The hair visibility buffer, R32G32Uint: `PS_HairStrandVBuffer`
        // writes its word shifted left one (bit 0 clear), `CS_VisHair`
        // with a 64-bit image_atomic_umax; `PS_ResolveDepth` c599b17a
        // takes only words with bit 0 set into depth. How many texels are
        // empty, and of the rest how many have bit 0 set: none set means
        // the compute rasteriser's atomics left nothing here.)
        if p.target.format == P::RG32Uint {
            let (mut empty, mut odd, mut n) = (0u64, 0u64, 0u64);
            for t in data.chunks_exact(8) {
                let word = u64::from_le_bytes([t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]]);
                n += 1;
                if word == 0 {
                    empty += 1;
                } else if word & 1 != 0 {
                    odd += 1;
                }
            }
            tracing::warn!(pass = p.pass, target = p.target.index, label = %p.label, width = w, height = h, texels = n, empty, bit0_set = odd, even = n - empty - odd, "XH_GPU_DUMP: a 64-bit integer image (hair visibility words: empty, bit 0 set, bit 0 clear)");
        }
        // (16-bit codes: which ones, and how many texels of each.)
        if p.target.format == P::R16Uint {
            let mut codes: std::collections::BTreeMap<u16, u64> = std::collections::BTreeMap::new();
            for t in data.chunks_exact(2) {
                *codes.entry(u16::from_le_bytes([t[0], t[1]])).or_insert(0) += 1;
            }
            let mut most: Vec<(u16, u64)> = codes.iter().map(|(&c, &n)| (c, n)).collect();
            most.sort_unstable_by_key(|&(_, n)| std::cmp::Reverse(n));
            let text: Vec<String> = most
                .iter()
                .take(24)
                .map(|(c, n)| format!("{c}:{n}"))
                .collect();
            tracing::warn!(pass = p.pass, label = %p.label, distinct = codes.len(), most = %text.join(" "), "XH_GPU_DUMP: the codes of a 16-bit plane (code:texels, most common first)");
        }
        // (Which texture: the one a view is of, so that what one program
        // writes can be found among what another reads.)
        let id = {
            use objc2_metal::MTLTexture as _;
            let view = &p.target.view.0;
            view.parentTexture()
                .map_or(objc2::rc::Retained::as_ptr(view) as usize, |parent| {
                    objc2::rc::Retained::as_ptr(&parent) as usize
                })
        };
        tracing::warn!(
            pass = p.pass,
            target = p.target.index,
            id = format_args!("{:x}", id & 0xff_ffff),
            label = %p.label,
            format = ?p.target.format,
            width = w,
            height = h,
            mean = %mean.join(","),
            min_max = %range.join(","),
            nan_pct = format!("{:.2}", nans as f64 * 100.0 / n),
            inf_pct = format!("{:.2}", infs as f64 * 100.0 / n),
            zero_pct = format!("{:.2}", zeros as f64 * 100.0 / n),
            luminance = %bright,
            "XH_GPU_DUMP: a colour target at the end of a pass"
        );
        let Some(dir) = std::env::var_os("XH_GPU_SCREENSHOT") else {
            continue;
        };
        // (`XH_GPU_DUMP_RAW=<part of a pass's label>`, for instance
        // `6 targets`: the targets of those passes also as they are in
        // memory, every texel and every byte of it, in
        // `dump-<pass>-<target>.raw` behind one text line `width height
        // bytes-a-texel format`. The BMP leaves out the fourth component
        // and squeezes the rest, which loses a packed word such as the
        // G-buffer's 12 + 12 bit normal. An underscore in the value stands
        // for a space: the run lists split their settings at spaces.)
        static RAW: OnceLock<Option<String>> = OnceLock::new();
        let raw_wanted = RAW
            .get_or_init(|| {
                std::env::var("XH_GPU_DUMP_RAW")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
                    .map(|v| v.trim().replace('_', " "))
            })
            .as_ref()
            .is_some_and(|parts| {
                parts
                    .split(',')
                    .any(|part| !part.is_empty() && p.label.contains(part))
            });
        // (A `XH_GPU_DUMP_WHO` map and its targets: always.)
        if raw_wanted || p.label.contains("who map") {
            let mut raw = format!("{w} {h} {} {:?}\n", p.bytes, p.target.format).into_bytes();
            raw.extend_from_slice(data);
            let path = std::path::Path::new(&dir)
                .join(format!("dump-{:03}-{}.raw", p.pass, p.target.index));
            let _ = std::fs::write(path, raw);
        }
        // (`XH_GPU_DUMP_WIDTH=<texels>`: another width than 480, for a
        // defect a pixel or a tile wide.)
        static WIDTH: OnceLock<usize> = OnceLock::new();
        let width = *WIDTH.get_or_init(|| {
            std::env::var("XH_GPU_DUMP_WIDTH")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .filter(|&w| w >= 16)
                .unwrap_or(480)
        });
        let step = w.div_ceil(width).max(1);
        let (ow, oh) = (w / step, h / step);
        if ow == 0 || oh == 0 {
            continue;
        }
        let mut bgra = Vec::with_capacity(ow * oh * 4);
        for y in 0..oh {
            for x in 0..ow {
                let at = ((y * step) * w + x * step) * p.bytes;
                let v = texel(p.target.format, &data[at..at + p.bytes]);
                let shade = |x: f32| -> u8 {
                    if x.is_nan() {
                        return 255;
                    }
                    let x = x.max(0.0);
                    ((x / (1.0 + x)).sqrt() * 255.0) as u8
                };
                // (NaN shows magenta.)
                let nan = v.iter().take(3).any(|x| x.is_nan());
                let (r, g, b) = if nan {
                    (255, 0, 255)
                } else {
                    (shade(v[0]), shade(v[1]), shade(v[2]))
                };
                bgra.extend([b, g, r, 255]);
            }
        }
        let path =
            std::path::Path::new(&dir).join(format!("dump-{:03}-{}.bmp", p.pass, p.target.index));
        let _ = std::fs::write(path, super::present::bmp(&bgra, ow as u32, oh as u32));
    }
}

thread_local! {
    /// Writable textures the dispatch being bound names (a dumped frame).
    static UAVS: std::cell::RefCell<Option<Vec<Texture>>> = const { std::cell::RefCell::new(None) };
}

/// A dispatch of a dumped frame begins binding: its writable textures are
/// collected ([`note_uav`]) until [`take_uavs`].
pub(crate) fn collect_uavs() {
    UAVS.with(|u| *u.borrow_mut() = Some(Vec::new()));
}

pub(crate) fn note_uav(texture: &Texture) {
    UAVS.with(|u| {
        if let Some(all) = u.borrow_mut().as_mut()
            && !all
                .iter()
                .any(|t| Retained::as_ptr(&t.0) == Retained::as_ptr(&texture.0))
        {
            all.push(texture.clone());
        }
    });
}

thread_local! {
    /// Textures the dispatch being bound reads (a dumped frame, a program
    /// of `XH_GPU_DUMP_READS`).
    static READS: std::cell::RefCell<Option<Vec<Texture>>> = const { std::cell::RefCell::new(None) };
}

/// `XH_GPU_DUMP_WRITES=<hash>,...`: in a dumped frame, the textures these
/// compute programs write are copied out after them too (labelled `writes
/// of`).
pub(crate) fn writes_wanted(hash: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("XH_GPU_DUMP_WRITES")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_owned())
            .filter(|h| !h.is_empty())
            .collect()
    })
    .iter()
    .any(|h| h == hash)
}

/// Whether `XH_GPU_DUMP_WRITES` names no program: then a dumped frame
/// copies every compute program's written textures; with a list, only the
/// listed ones' (as `writes of`, [`writes_wanted`]): a frame's dispatches
/// write hundreds of large textures and the copies waiting for the
/// submission's end are capped at 512 MiB, so the frame's last ones were lost.
pub(crate) fn writes_unlisted() -> bool {
    static NONE: OnceLock<bool> = OnceLock::new();
    *NONE.get_or_init(|| {
        std::env::var("XH_GPU_DUMP_WRITES")
            .unwrap_or_default()
            .split(',')
            .all(|h| h.trim().is_empty())
    })
}

/// `XH_GPU_WATCH_WRITES=<hash>,...`: in any frame, at most once a second,
/// the textures these compute programs write are copied out and logged
/// (labelled `watch of`, with the seconds since the first): an exposure
/// value's history over a whole run, in the dump's own lines.
pub(crate) fn watch_due(hash: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        std::env::var("XH_GPU_WATCH_WRITES")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_owned())
            .filter(|h| !h.is_empty())
            .collect()
    });
    list.iter().any(|h| h == hash) && once_a_second(hash)
}

/// Whether a second has passed since `key` was last due (true the first time).
pub(crate) fn once_a_second(hash: &str) -> bool {
    // (A timer per key: one written every frame took the second from the
    // others, run xa4.)
    static LAST: Mutex<Vec<(String, std::time::Instant)>> = Mutex::new(Vec::new());
    WATCH_START.get_or_init(std::time::Instant::now);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    match last.iter_mut().find(|(h, _)| h == hash) {
        Some((_, t)) if t.elapsed().as_secs_f64() < 1.0 => false,
        Some((_, t)) => {
            *t = std::time::Instant::now();
            true
        }
        None => {
            last.push((hash.to_owned(), std::time::Instant::now()));
            true
        }
    }
}

static WATCH_START: OnceLock<std::time::Instant> = OnceLock::new();

/// `XH_GPU_WATCH_BUFFER=<hash>:<register>,...`: in any frame, at most once
/// a second, the first 32 bytes of the buffer a compute program reads at
/// shader register t<register> are logged as floats (the title's exposure
/// pair the radiance cache reads at t90, say). Its registers for `hash`.
pub(crate) fn watch_buffer_registers(hash: &str) -> Vec<u32> {
    static LIST: OnceLock<Vec<(String, u32)>> = OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("XH_GPU_WATCH_BUFFER")
            .unwrap_or_default()
            .split(',')
            .filter_map(|e| {
                let (h, r) = e.trim().split_once(':')?;
                Some((h.to_owned(), r.trim().parse().ok()?))
            })
            .collect()
    })
    .iter()
    .filter(|(h, _)| h == hash)
    .map(|(_, r)| *r)
    .collect()
}

/// `XH_GPU_WATCH_BUFFERS=<hash>,...`: see `Run::dispatch`.
pub(crate) fn watch_buffers(hash: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("XH_GPU_WATCH_BUFFERS")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_owned())
            .filter(|h| !h.is_empty())
            .collect()
    })
    .iter()
    .any(|h| h == hash)
}

/// `XH_GPU_WATCH_VALUES=1`: see `Run::dispatch`.
pub(crate) fn watch_values() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_WATCH_VALUES").is_ok_and(|v| v.trim() == "1"))
}

static VALUES_AT: Mutex<Option<(u64, u64)>> = Mutex::new(None);
static VALUES_NAMED: Mutex<Option<std::collections::HashSet<(String, String)>>> = Mutex::new(None);

pub(crate) fn watch_values_range(at: u64, len: u64, frame: u32) {
    let mut was = VALUES_AT.lock().unwrap_or_else(|e| e.into_inner());
    if *was != Some((at, at + len)) {
        tracing::warn!(
            frame,
            at = format_args!("{at:#x}"),
            len,
            "XH_GPU_WATCH_VALUES: the values buffer (as 76c35de1 names it)"
        );
        *was = Some((at, at + len));
        // (Another buffer: who names it is asked anew.)
        *VALUES_NAMED.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

pub(crate) fn watch_values_at() -> Option<(u64, u64)> {
    *VALUES_AT.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn watch_values_named(frame: u32, hash: &str, how: String, at: u64, len: u64) {
    if VALUES_NAMED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert((hash.to_owned(), how.clone()))
    {
        tracing::warn!(frame, hash, how = %how, at = format_args!("{at:#x}"), len, "XH_GPU_WATCH_VALUES: a program names it");
    }
}

/// Seconds since the first watched write.
pub(crate) fn watch_seconds() -> f64 {
    WATCH_START.get().map_or(0.0, |t| t.elapsed().as_secs_f64())
}

/// `XH_GPU_DUMP_READS=<hash>,...`: in a dumped frame, the textures these
/// compute programs read are copied out too (labelled `reads of`).
pub(crate) fn reads_wanted(hash: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("XH_GPU_DUMP_READS")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_owned())
            .filter(|h| !h.is_empty())
            .collect()
    })
    .iter()
    .any(|h| h == hash)
}

pub(crate) fn collect_reads() {
    READS.with(|u| *u.borrow_mut() = Some(Vec::new()));
}

pub(crate) fn note_read(texture: &Texture) {
    READS.with(|u| {
        if let Some(all) = u.borrow_mut().as_mut()
            && !all
                .iter()
                .any(|t| Retained::as_ptr(&t.0) == Retained::as_ptr(&texture.0))
        {
            all.push(texture.clone());
        }
    });
}

pub(crate) fn take_read() -> Vec<Texture> {
    READS.with(|u| u.borrow_mut().take()).unwrap_or_default()
}

/// The writable textures collected.
pub(crate) fn take_written() -> Vec<Texture> {
    UAVS.with(|u| u.borrow_mut().take()).unwrap_or_default()
}

/// The 2D textures, as targets to copy; of a 3D one (a colour LUT) its
/// first, middle and last depth slice, and its diagonal (i, i, i) at 8
/// places as 1x1 blocks (labelled by their index: 100 + slice, 200 + i).
pub(crate) fn as_targets(all: Vec<Texture>) -> Vec<Attached> {
    use objc2_metal::{MTLTexture, MTLTextureType};
    let mut out = Vec::new();
    for (index, t) in all
        .into_iter()
        .filter(|t| t.0.sampleCount() == 1)
        .enumerate()
    {
        let (format, width, height, depth) = (
            t.0.pixelFormat(),
            t.0.width() as u32,
            t.0.height() as u32,
            t.0.depth() as u32,
        );
        match t.0.textureType() {
            MTLTextureType::Type2D => out.push(Attached {
                view: t,
                format,
                level: 0,
                slice: 0,
                width,
                height,
                index,
                origin: None,
            }),
            // (A 1D texture, a curve: its one row, as a picture one texel high.)
            MTLTextureType::Type1D | MTLTextureType::Type1DArray => out.push(Attached {
                view: t,
                format,
                level: 0,
                slice: 0,
                width,
                height: 1,
                index: 300 + index,
                origin: None,
            }),
            MTLTextureType::Type3D if depth > 0 => {
                // (A shallow volume, as the prescalarised light masks' 13 slices: every slice.)
                let slices: Vec<u32> = if depth <= 16 {
                    (0..depth).collect()
                } else {
                    vec![0, depth / 2, depth - 1]
                };
                for z in slices {
                    out.push(Attached {
                        view: t.clone(),
                        format,
                        level: 0,
                        slice: 0,
                        width,
                        height,
                        index: 100 + z as usize,
                        origin: Some((0, 0, z)),
                    });
                }
                let n = width.min(height).min(depth);
                for i in 0..8u32 {
                    let at = (i * (n - 1)) / 7;
                    out.push(Attached {
                        view: t.clone(),
                        format,
                        level: 0,
                        slice: 0,
                        width: 1,
                        height: 1,
                        index: 200 + at as usize,
                        origin: Some((at, at, at)),
                    });
                }
            }
            _ => {}
        }
    }
    out
}

/// The program whose tables are being bound (its hash as a number; 0: none
/// yet): for diagnostics that name who made a heap entry.
pub(crate) static BINDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `XH_GPU_WRITABLE_WATCH=1`: writable buffer views of 16 MiB and more, and
/// those that lie over the descriptor heap itself, are said when their heap
/// entry is made (which record, what it describes, for which program, and
/// what the memory service knows of the memory).
pub(crate) fn watch_writable() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_WRITABLE_WATCH").is_ok_and(|v| v == "1"))
}

pub(crate) fn big_writable(
    index: u32,
    handle: u64,
    address: u64,
    len: u64,
    heap: (u64, u64),
    frame: u32,
) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashMap<(u32, u64, u64, u64), u32>>> =
        std::sync::Mutex::new(None);
    let program = BINDING.load(std::sync::atomic::Ordering::Relaxed);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    let known = seen.len();
    let times = seen.entry((index, address, len, program)).or_insert(0);
    *times += 1;
    if *times > 1 || known >= 400 {
        return;
    }
    let view = crate::descriptor::view(handle);
    let over_heap = address < heap.1 && address + len > heap.0;
    tracing::warn!(
        index,
        handle = format_args!("{handle:#x}"),
        address = format_args!("{address:#x}"),
        len = format_args!("{len:#x}"),
        over_heap,
        heap = format_args!("{:#x}..{:#x}", heap.0, heap.1),
        program = format_args!("{program:016x}"),
        frame,
        managed = xenora_host::services::memory::vm::manages(address as usize, len as usize),
        view = ?view,
        "XH_GPU_WRITABLE_WATCH: a large writable buffer view"
    );
    if known == 0 || (over_heap && known < 40) {
        let (lo, hi) = (
            heap.0.min(address).saturating_sub(64 << 20),
            heap.1.max(address + len) + (64 << 20),
        );
        for line in xenora_host::services::memory::vm::describe_range(lo as usize, hi as usize)
            .lines()
            .take(80)
        {
            tracing::warn!("XH_GPU_WRITABLE_WATCH:   {line}");
        }
    }
    if known < 6 {
        for at in [address, address + len / 2, address + len - 1] {
            let (text, _) = xenora_host::services::memory::vm::page_report(at as usize);
            for line in text.lines().take(2) {
                tracing::warn!("XH_GPU_WRITABLE_WATCH:   {line}");
            }
        }
    }
}

/// `XH_GPU_CULL_TALLY` frames: what the meshlet culling dispatches of a frame
/// were given, by class (see `Run::cull_inputs`), said when the frame is over.
pub(crate) const CULL_CLASSES: [&str; 8] = [
    "ok",
    "no scene buffer",
    "record past the scene buffer",
    "mesh slot holds no buffer view",
    "mesh entry null in the mirror",
    "mesh entry of another length",
    "first meshlet past the mesh's count",
    "record unreadable",
];
static CULL_IN: Mutex<(u32, u32, u32, [u32; 8], Vec<String>)> =
    Mutex::new((0, 0, 0, [0; 8], Vec::new()));

pub(crate) fn cull_in(frame: u32, groups: u32, class: [u32; 8], notes: Vec<String>) {
    let mut all = CULL_IN.lock().unwrap_or_else(|e| e.into_inner());
    if all.0 != frame {
        if all.1 != 0 {
            let by_class: Vec<String> = CULL_CLASSES
                .iter()
                .zip(all.3)
                .filter(|(_, n)| *n != 0)
                .map(|(name, n)| format!("{name}: {n}"))
                .collect();
            tracing::warn!(frame = all.0, dispatches = all.1, groups = all.2, by_class = %by_class.join(" | "), notes = %all.4.join(" ; "), "XH_GPU_CULL_IN");
        }
        *all = (frame, 0, 0, [0; 8], Vec::new());
    }
    all.1 += 1;
    all.2 += groups;
    for (sum, n) in all.3.iter_mut().zip(class) {
        *sum += n;
    }
    for note in notes {
        if all.4.len() < 6 {
            all.4.push(note);
        }
    }
}

/// `XH_GPU_WRITABLE_WATCH=1`: a dispatch of the culling's argument reset: the
/// view it writes, once per place, and whenever that place shows physical
/// pages that some other title address shows too.
pub(crate) fn init_args(
    frame: u32,
    handle: u64,
    range: Option<(u64, u64)>,
    entry: Option<(u32, [u64; 3])>,
    call: String,
) {
    static SEEN: Mutex<Option<std::collections::HashMap<(u64, u64), u32>>> = Mutex::new(None);
    let Some((at, len)) = range else {
        tracing::warn!(
            frame,
            handle = format_args!("{handle:#x}"),
            ?entry,
            call,
            "XH_GPU_WRITABLE_WATCH: InitArgs writes a view that names no buffer"
        );
        return;
    };
    let (pool, others) =
        xenora_host::services::memory::vm::other_views(at as usize, len as usize, 6);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    let known = seen.len();
    let times = seen.entry((at, len)).or_insert(0);
    *times += 1;
    let shared = !others.is_empty();
    if (*times > 1 && !(shared && *times < 6)) || known > 300 {
        return;
    }
    tracing::warn!(
        frame,
        handle = format_args!("{handle:#x}"),
        at = format_args!("{at:#x}"),
        len = format_args!("{len:#x}"),
        pool = format_args!("{:#x}", pool.unwrap_or(0)),
        others = format_args!("{others:x?}"),
        entry = format_args!("{entry:x?}"),
        view = ?crate::descriptor::view(handle),
        call,
        "XH_GPU_WRITABLE_WATCH: InitArgs writes"
    );
    if known < 4 || shared {
        let (text, _) = xenora_host::services::memory::vm::page_report(at as usize);
        for line in text.lines().take(8) {
            tracing::warn!("XH_GPU_WRITABLE_WATCH:   {line}");
        }
    }
}

/// The floats `XH_GPU_WATCH_BUFFER` read last (for [`constant_targets`]).
static WATCHED: Mutex<Vec<f32>> = Mutex::new(Vec::new());

pub(crate) fn note_watched(floats: &[f32]) {
    *WATCHED.lock().unwrap_or_else(|e| e.into_inner()) = floats.to_vec();
}

pub(crate) fn find_constants_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_DUMP_FIND_CONSTANTS").is_ok_and(|v| v.trim() == "1"))
}

/// What [`find_constants`] looks for: the watched pair's two words now, and
/// the initial pair 16 / 0.0625.
pub(crate) fn constant_targets() -> Vec<(&'static str, f32)> {
    let w = WATCHED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut out = vec![("initial 16", 16.0), ("initial 0.0625", 0.0625)];
    if let (Some(&a), Some(&b)) = (w.first(), w.get(1)) {
        out.push(("current first word", a));
        out.push(("current second word", b));
    }
    out
}

// ---------------------------------------------------------------------
// `XH_GPU_DUMP_WHO=1`: in a dumped frame, which draw painted each texel of
// the G-buffer, and what that draw read.
//
// Every draw into a set of two or more colour targets at the picture's size
// gets a number (from 1, counted over the run's dumped frames) and a log
// line (`XH_GPU_DUMP_WHO: a draw`): its programs, its root constants, the
// heap slots its pixel program picks, and its constant buffers by content
// id (each content once: `a constant buffer's words`). After the draw its
// pass is ended and a kernel compares the first two colour targets with
// their copies from before it: where either changed, the draw's number
// goes into a 32-bit image of the targets' size (`who map`, target 90 of
// the label `who map`, always written raw: `dump-<pass>-90.raw`). The
// targets themselves follow under the same label as they were when the
// map was copied. Each heap slot is described once (`a heap slot`), and its
// texture copied out once (label `who textures`, the target's index is the
// heap slot; an array's middle slice at 1,000,000 + slot; level 1 of a texture wider than
// 128), up to 256 MiB a frame.
// A draw that leaves both targets as they were is not seen. DEBUG ONLY:
// a dumped frame takes seconds.

pub(crate) fn who_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_DUMP_WHO").is_ok_and(|v| v.trim() == "1"))
}

struct Who {
    key: usize,
    frame: u32,
    size: (u32, u32),
    before: [Texture; 2],
    ids: Texture,
    /// The colour targets of the last draw seen: (view, format, level, slice, index).
    targets: Vec<(Texture, P, u32, u32, usize)>,
    flushes: u32,
}

static WHO: Mutex<Option<Who>> = Mutex::new(None);
static WHO_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WHO_SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static WHO_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
static WHO_SLOTS: Mutex<Option<std::collections::HashSet<(usize, u32)>>> = Mutex::new(None);
static WHO_BUFFERS: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

struct WhoKernel(Retained<ProtocolObject<dyn MTLComputePipelineState>>);
// SAFETY: a Metal pipeline state is free-threaded.
unsafe impl Send for WhoKernel {}
// SAFETY: as above.
unsafe impl Sync for WhoKernel {}

fn who_kernel(host: &Host) -> Option<&'static WhoKernel> {
    static KERNEL: OnceLock<Option<WhoKernel>> = OnceLock::new();
    KERNEL
        .get_or_init(|| {
            let src = r#"
#include <metal_stdlib>
using namespace metal;
kernel void who(texture2d<float, access::read> t0 [[texture(0)]], texture2d<float, access::read> t1 [[texture(1)]],
                texture2d<float, access::read_write> p0 [[texture(2)]], texture2d<float, access::read_write> p1 [[texture(3)]],
                texture2d<uint, access::write> ids [[texture(4)]], constant uint &n [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= ids.get_width() || gid.y >= ids.get_height()) return;
    float4 a = t0.read(gid), b = t1.read(gid);
    if (n == 0) {
        ids.write(uint4(0), gid);
    } else if (any(a != p0.read(gid)) || any(b != p1.read(gid))) {
        ids.write(uint4(n, 0, 0, 0), gid);
    }
    p0.write(a, gid);
    p1.write(b, gid);
}
"#;
            let lib = match host.device.newLibraryWithSource_options_error(&NSString::from_str(src), None) {
                Ok(lib) => lib,
                Err(e) => {
                    tracing::warn!(error = %e, "XH_GPU_DUMP_WHO: the kernel does not compile");
                    return None;
                }
            };
            let f = lib.newFunctionWithName(&NSString::from_str("who"))?;
            Some(WhoKernel(host.device.newComputePipelineStateWithFunction_error(&f).ok()?))
        })
        .as_ref()
}

/// Which texture a view is of.
fn who_key(view: &Texture) -> usize {
    view.0
        .parentTexture()
        .map_or(Retained::as_ptr(&view.0) as usize, |parent| {
            Retained::as_ptr(&parent) as usize
        })
}

/// Whether a colour target can be read as floats by the kernel.
fn who_reads(t: &Attached) -> bool {
    t.level == 0
        && t.slice == 0
        && t.view.0.textureType() == MTLTextureType::Type2D
        && t.view.0.sampleCount() == 1
        && matches!(
            t.format,
            P::RGBA8Unorm
                | P::RGBA8Unorm_sRGB
                | P::BGRA8Unorm
                | P::BGRA8Unorm_sRGB
                | P::RGB10A2Unorm
                | P::RG11B10Float
                | P::RGBA16Float
                | P::RGBA32Float
                | P::R8Unorm
                | P::RG8Unorm
                | P::R16Float
                | P::RG16Float
                | P::R32Float
                | P::RG32Float
                | P::RGB9E5Float
        )
}

/// The next draw's number.
pub(crate) fn who_next() -> u32 {
    WHO_SEQ.fetch_add(1, Relaxed) + 1
}

/// Whether a map is waiting to be copied out ([`who_flush`]).
pub(crate) fn who_pending() -> bool {
    WHO_PENDING.load(Relaxed)
}

/// Whether the map being made is of these targets in this frame (else the
/// targets are to be copied before the draw: [`who_step`] with number 0).
pub(crate) fn who_tracks(frame: u32, targets: &[Attached]) -> bool {
    let Some(first) = targets.iter().find(|t| who_reads(t)) else {
        return true;
    };
    WHO.lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|w| {
            w.frame == frame
                && w.key == who_key(&first.view)
                && w.size == (first.width, first.height)
        })
}

/// With no pass open: draw `n` has run (0: none yet, the targets as they
/// are become the copies and the map is cleared).
pub(crate) fn who_step(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    frame: u32,
    targets: &[Attached],
    n: u32,
) {
    use objc2_metal::{MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage};
    let mut reads = targets.iter().filter(|t| who_reads(t));
    let Some(first) = reads.next() else { return };
    let second = reads
        .find(|t| (t.width, t.height) == (first.width, first.height))
        .unwrap_or(first);
    let Some(kernel) = who_kernel(host) else {
        return;
    };
    let key = who_key(&first.view);
    let size = (first.width, first.height);
    let mut who = WHO.lock().unwrap_or_else(|e| e.into_inner());
    let mut n = n;
    if !who
        .as_ref()
        .is_some_and(|w| w.frame == frame && w.key == key && w.size == size)
    {
        if let Some(old) = who.as_mut() {
            who_copy_out(host, commands, old);
        }
        let make = |format: P| -> Option<Texture> {
            // SAFETY: a plain 2D texture of the targets' size, one level.
            let d = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    format,
                    size.0 as usize,
                    size.1 as usize,
                    false,
                )
            };
            d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
            d.setStorageMode(MTLStorageMode::Private);
            Some(super::Shared(host.device.newTextureWithDescriptor(&d)?))
        };
        let (Some(a), Some(b), Some(ids)) =
            (make(P::RGBA32Float), make(P::RGBA32Float), make(P::R32Uint))
        else {
            return;
        };
        if n != 0 {
            tracing::warn!(
                frame,
                n,
                "XH_GPU_DUMP_WHO: a draw into targets not copied before it: not in the map"
            );
        }
        n = 0;
        tracing::warn!(frame, width = size.0, height = size.1, first = ?first.format, second = ?second.format, first_index = first.index, second_index = second.index, "XH_GPU_DUMP_WHO: a map begins (the two targets compared)");
        *who = Some(Who {
            key,
            frame,
            size,
            before: [a, b],
            ids,
            targets: Vec::new(),
            flushes: 0,
        });
    }
    let Some(w) = who.as_mut() else { return };
    let Some(enc) = commands.computeCommandEncoder() else {
        return;
    };
    enc.setComputePipelineState(&kernel.0);
    // SAFETY: five textures of one size as the kernel declares them, and 4 bytes of arguments.
    unsafe {
        enc.setTexture_atIndex(Some(&*first.view.0), 0);
        enc.setTexture_atIndex(Some(&*second.view.0), 1);
        enc.setTexture_atIndex(Some(&*w.before[0].0), 2);
        enc.setTexture_atIndex(Some(&*w.before[1].0), 3);
        enc.setTexture_atIndex(Some(&*w.ids.0), 4);
        enc.setBytes_length_atIndex(
            std::ptr::NonNull::new((&raw const n).cast_mut().cast()).unwrap(),
            4,
            0,
        );
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: (size.0 as usize).div_ceil(8),
            height: (size.1 as usize).div_ceil(8),
            depth: 1,
        },
        MTLSize {
            width: 8,
            height: 8,
            depth: 1,
        },
    );
    enc.endEncoding();
    w.targets = targets
        .iter()
        .map(|t| (t.view.clone(), t.format, t.level, t.slice, t.index))
        .collect();
    if n != 0 {
        WHO_PENDING.store(true, Relaxed);
    }
}

fn who_copy_out(host: &Host, commands: &ProtocolObject<dyn MTLCommandBuffer>, w: &mut Who) {
    if !WHO_PENDING.swap(false, Relaxed) {
        return;
    }
    w.flushes += 1;
    if w.flushes > 6 {
        return;
    }
    let (width, height) = w.size;
    let mut out = vec![Attached {
        view: w.ids.clone(),
        format: P::R32Uint,
        level: 0,
        slice: 0,
        width,
        height,
        index: 90,
        origin: None,
    }];
    for (view, format, level, slice, index) in &w.targets {
        let (tw, th) = (
            (view.0.width() as u32 >> level).max(1),
            (view.0.height() as u32 >> level).max(1),
        );
        out.push(Attached {
            view: view.clone(),
            format: *format,
            level: *level,
            slice: *slice,
            width: tw,
            height: th,
            index: *index,
            origin: None,
        });
    }
    after_pass(
        host,
        commands,
        format!(
            "frame {} who map (draws to {}; copy {})",
            w.frame,
            WHO_SEQ.load(Relaxed),
            w.flushes
        ),
        out,
    );
}

/// With no pass open: the map as it is now, and its targets, are copied out
/// (a draw of another kind follows the ones it saw).
pub(crate) fn who_flush(host: &Host, commands: &ProtocolObject<dyn MTLCommandBuffer>) {
    if let Some(w) = WHO.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        who_copy_out(host, commands, w);
    }
}

/// Whether heap slot `index` of the heap at `heap` is new to this run's
/// maps (then it is described and its texture copied).
pub(crate) fn who_new_slot(heap: usize, index: u32) -> bool {
    WHO_SLOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert((heap, index))
}

/// The content id of a constant buffer's bytes, and whether it is new.
pub(crate) fn who_buffer(bytes: &[u8]) -> (u64, bool) {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    let id = h.finish() & 0xffff_ffff_ffff;
    (
        id,
        WHO_BUFFERS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(id),
    )
}

/// With no pass open: textures of heap slots seen for the first time are
/// copied out, level 0 (`slots`: heap slot and view).
pub(crate) fn who_textures(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    frame: u32,
    n: u32,
    slots: Vec<(u32, Texture)>,
) {
    let mut out = Vec::new();
    for (slot, view) in slots {
        let (format, width, height) = (
            view.0.pixelFormat(),
            view.0.width() as u32,
            view.0.height() as u32,
        );
        let array = match view.0.textureType() {
            MTLTextureType::Type2D => false,
            MTLTextureType::Type2DArray => true,
            _ => continue,
        };
        if view.0.sampleCount() != 1 {
            continue;
        }
        // (Level 1 of a texture wider than 128 that has one: a quarter of the bytes, and a level
        // the samplers read too.)
        let level = u32::from(width > 128 && height > 1 && view.0.mipmapLevelCount() > 1);
        let (width, height) = ((width >> level).max(1), (height >> level).max(1));
        let bytes = u64::from(width) * u64::from(height) * 4 * if array { 2 } else { 1 };
        // (The budget is a frame's.)
        static FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if FRAME.swap(frame, Relaxed) != frame {
            WHO_TEXTURE_BYTES.store(0, Relaxed);
        }
        if WHO_TEXTURE_BYTES.fetch_add(bytes, Relaxed) + bytes > 256 << 20 {
            tracing::warn!(
                frame,
                n,
                slot,
                "XH_GPU_DUMP_WHO: a texture not copied (256 MiB of them are, this frame)"
            );
            continue;
        }
        if array {
            let middle = (view.0.arrayLength() / 2) as u32;
            out.push(Attached {
                view: view.clone(),
                format,
                level,
                slice: middle,
                width,
                height,
                index: 1_000_000 + slot as usize,
                origin: None,
            });
        }
        out.push(Attached {
            view,
            format,
            level,
            slice: 0,
            width,
            height,
            index: slot as usize,
            origin: None,
        });
    }
    if !out.is_empty() {
        after_pass(
            host,
            commands,
            format!("frame {frame} who textures (first read by draw {n}; index: heap slot)"),
            out,
        );
    }
}
