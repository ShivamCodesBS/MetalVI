//! `XH_GPU_CAPTURE_CS=<hash>[,<hash>...]`: everything a dispatch of a listed compute program can
//! read, written to disk as it is just before the dispatch runs, for `xsm-kdiff --capture` to run
//! the translated function and a hand-written kernel over (`analysis/decoded/native/CAPTURE.md`
//! is the format: the contract between this file and `shader-metal/src/bin/kdiff.rs`).
//!
//! `XH_GPU_CAPTURE_DIR=<dir>` (required): captures go to `<dir>/<hash>/<k>/`.
//! `XH_GPU_CAPTURE_AFTER=<seconds>` (100): counted from the first dispatch the backend sees.
//! `XH_GPU_CAPTURE_COUNT=<n>` (2): dispatches captured per program.
//! `XH_GPU_CAPTURE_MAX_MB=<n>` (512): the most bytes one capture stages and writes.
//!
//! How. `draw.rs` ends the open pass and binds the dispatch in a pass of its own, exactly as the
//! dispatch is about to be bound (`Run::capture_cs`); the argument buffer's bytes are taken where
//! binding hands them to the encoder ([`args`]). In that pass, where everything the program may
//! read has been made resident for it, a kernel copies every range of memory the entries and root
//! views point at, through the same GPU addresses the program would use, into a staging buffer.
//! The pass is ended and everything committed is waited for ([`Run::flush`]); textures are then
//! read back level by level through blits. The dispatch itself is encoded afterwards, as ever.
//!
//! What is captured: the entries the program's own tables name (`MetalShader::table_groups`), its
//! root views, the heap's strides if it reads them, and, for a program that picks buffers from the
//! whole heap by an index it computes (`picks_from_heap`), the whole mirror and every plain buffer
//! entry of it that fits the budget (said in `notes`). Not captured, and said in `unsupported`:
//! title memory by address (root views 253 and 254), multisampled textures, formats with no
//! size here, textures a program picks from the heap by a computed index.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBlitOption, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLLanguageVersion, MTLLibrary, MTLOrigin, MTLPixelFormat,
    MTLResourceOptions, MTLResourceUsage, MTLSize, MTLTexture, MTLTextureType,
};
use victory_shader::ResourceType;
use victory_shader::emit::{SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES};
use xenora_shader_metal::ArgumentKind;

use super::draw::{THREAD_DIMENSIONS, table};
use super::exec::Run;
use super::heaps::{self, Mirror};
use super::record::{Call, DrawCall, RootArgument};
use super::shader::MetalShader;
use super::{Host, Shared};

struct Config {
    hashes: Vec<String>,
    dir: PathBuf,
    after: f64,
    count: u32,
    budget: u64,
    started: std::time::Instant,
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let hashes: Vec<String> = std::env::var("XH_GPU_CAPTURE_CS").ok()?.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
            if hashes.is_empty() {
                return None;
            }
            let Some(dir) = std::env::var_os("XH_GPU_CAPTURE_DIR").filter(|d| !d.is_empty()) else {
                eprintln!("[xhost] capture-cs: XH_GPU_CAPTURE_CS is set without XH_GPU_CAPTURE_DIR: nothing will be captured");
                return None;
            };
            let number = |name: &str, default: f64| std::env::var(name).ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(default);
            let config = Config {
                hashes,
                dir: PathBuf::from(dir),
                after: number("XH_GPU_CAPTURE_AFTER", 100.0),
                count: number("XH_GPU_CAPTURE_COUNT", 2.0).max(1.0) as u32,
                budget: (number("XH_GPU_CAPTURE_MAX_MB", 512.0).max(1.0) as u64) << 20,
                started: std::time::Instant::now(),
            };
            eprintln!(
                "[xhost] capture-cs: {} programs, {} dispatches each, from {} s after now, at most {} MB a capture, to {}",
                config.hashes.len(),
                config.count,
                config.after,
                config.budget >> 20,
                config.dir.display()
            );
            Some(config)
        })
        .as_ref()
}

/// Whether the switch is set at all: the one test a dispatch pays when it is not.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| config().is_some())
}

/// Per program: captures taken, attempts that failed, dispatches passed over for having no work.
static TAKEN: Mutex<Option<HashMap<String, (u32, u32, u32)>>> = Mutex::new(None);
static ALL_TAKEN: AtomicBool = AtomicBool::new(false);
/// An attempt that fails (a refused binding, a command buffer the GPU did not finish) is tried
/// again at the program's next dispatch, this many times.
const MOST_FAILURES: u32 = 6;
/// A dispatch with no work in it (thread groups of zero; an indirect one without a record that
/// runs) is passed over, and a later one captured in its place, this many times a program.
const MOST_EMPTY: u32 = 1024;

/// Whether the dispatch of `hash` about to be encoded is one to capture.
pub(crate) fn due(hash: &str) -> bool {
    let Some(config) = config() else { return false };
    if ALL_TAKEN.load(Ordering::Relaxed)
        || !config.hashes.iter().any(|h| h == hash)
        || config.started.elapsed().as_secs_f64() < config.after
    {
        return false;
    }
    let taken = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
    let (done, failed, empty) = taken
        .as_ref()
        .and_then(|t| t.get(hash))
        .copied()
        .unwrap_or((0, 0, 0));
    done < config.count && failed < MOST_FAILURES && empty < MOST_EMPTY
}

/// An indirect dispatch's records as the dispatch finds them.
struct Records {
    kind: u32,
    stride: u32,
    max: u32,
    arguments: u64,
    count: u64,
    /// `stride` bytes a record, the last one its three words only: read on the GPU from the
    /// buffer the host hands the dispatch (`gpu`), or, without one, `title`.
    bytes: Vec<u8>,
    /// The same bytes as a read of title memory on the CPU gives them (empty: not readable).
    title: Vec<u8>,
    /// Where `bytes` were read on the GPU: the GPU address of the host's buffer over the
    /// records and their offset in it. `Err`: why they were not, and `bytes` are `title`.
    gpu: Result<(u64, usize), String>,
    /// Per record: its three words, what the host runs of it (`indirect::bound`), the status.
    each: Vec<([u32; 3], [u32; 3], u32)>,
}

impl Records {
    fn runs(&self) -> Vec<[u32; 3]> {
        self.each
            .iter()
            .filter(|r| r.2 & 0xff == super::indirect::VALID)
            .map(|r| r.1)
            .collect()
    }

    /// The three words of record `i` in `bytes` (zeros where there are none).
    fn raw(bytes: &[u8], stride: u32, i: usize) -> [u32; 3] {
        std::array::from_fn(|w| {
            bytes
                .get(i * stride as usize + w * 4..)
                .and_then(|b| b.get(..4))
                .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or_default()))
        })
    }

    /// Whether the CPU's read of title memory is not what the GPU holds.
    fn differs(&self) -> bool {
        self.gpu.is_ok() && !self.title.is_empty() && self.title != self.bytes
    }

    fn said(&self) -> String {
        let hex = |bytes: &[u8]| {
            (0..self.each.len().min(4))
                .map(|i| Self::raw(bytes, self.stride, i))
                .map(|r| format!("{:x} {:x} {:x}", r[0], r[1], r[2]))
                .collect::<Vec<_>>()
                .join("; ")
        };
        let head = format!(
            "{} records at {:#x}, of which {} run",
            self.each.len(),
            self.arguments,
            self.runs().len()
        );
        match &self.gpu {
            Ok((address, offset)) => format!(
                "{head}; the first as the GPU holds them, read back from the host's buffer {address:#x}+{offset:#x} (hex): [{}]; title memory read on the CPU: {}",
                hex(&self.bytes),
                if self.title.is_empty() {
                    "not readable".to_owned()
                } else if self.differs() {
                    format!("DIFFERS [{}]", hex(&self.title))
                } else {
                    "the same".to_owned()
                }
            ),
            Err(why) => format!(
                "{head}; the first as read on the CPU (hex): [{}]; NOT READ ON THE GPU ({why})",
                hex(&self.bytes)
            ),
        }
    }
}

/// `len` bytes of title memory at `at` as the GPU holds them now: copied by a blit, in a command
/// buffer of its own that is waited for, out of the buffer the host hands an indirect dispatch
/// for that memory (`indirect.rs` `clamp_jobs`, and the unbounded mode: `Views::of`, the same
/// call). The queue runs command buffers in the order committed, so what the blit reads is what
/// everything committed before it left. With the bytes: the buffer's GPU address, the offset.
fn gpu_bytes(run: &mut Run<'_>, at: u64, len: usize) -> Result<(Vec<u8>, u64, usize), String> {
    let host = run.host;
    let view = run
        .views
        .of(host, at as usize, len, false)
        .ok_or("the host has no buffer over that memory")?;
    if view.copy {
        return Err("Metal does not wrap that memory: the host's buffer is a copy made on the CPU, and it bounds such records on the CPU".to_owned());
    }
    autoreleasepool(|_| {
        let buffer = host
            .device
            .newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or("Metal made no buffer")?;
        let commands = host.queue.commandBuffer().ok_or("no command buffer")?;
        let blit = commands.blitCommandEncoder().ok_or("no blit encoder")?;
        // SAFETY: `len` bytes at `view.offset` lie inside the view's buffer (`Views::of`), and
        // the destination holds at least `len`.
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &view.buffer.0,
                view.offset,
                &buffer,
                0,
                len,
            )
        };
        blit.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        if commands.status() != MTLCommandBufferStatus::Completed {
            return Err("the blit that reads them did not complete".to_owned());
        }
        // SAFETY: a shared buffer of at least `len` bytes the GPU has finished with.
        Ok((
            unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u8>(), len) }
                .to_vec(),
            view.buffer.0.gpuAddress(),
            view.offset,
        ))
    })
}

/// The records of `call`, if it is an indirect dispatch. `wait`: first the pass that is open is
/// ended and everything encoded so far committed and waited for (`Run::flush`: the open render
/// or compute pass, a concurrent one and a bounding kernel's included, and what earlier
/// submissions still had running), whatever the backend believes is pending.
///
/// Read twice: on the GPU ([`gpu_bytes`]: the bytes the dispatch acts on; the host's bounding
/// kernel and Metal's indirect call read that buffer, never the CPU's mapping) and on the CPU
/// from title memory, as `Run::indirect_records` does. The count word, where a call names one,
/// is read on the CPU, as the host reads it (`Run::indirect_commands`). The records are bounded
/// by `indirect::bound`, the rule the bounding kernel applies too.
fn records(run: &mut Run<'_>, call: &Call, wait: bool) -> Result<Option<Records>, String> {
    let Call::Indirect {
        signature,
        stride,
        kind,
        max,
        arguments,
        count,
    } = *call
    else {
        return Ok(None);
    };
    if !matches!(
        kind,
        super::indirect::DISPATCH | super::indirect::DISPATCH_SINGLE
    ) {
        return Err("an indirect execution of a kind a compute pipeline does not run".to_owned());
    }
    if !matches!(
        crate::signature::layout(signature as crate::object::This),
        Some((_, [_]))
    ) || arguments == 0
        || stride < 12
    {
        return Err("an indirect dispatch the host does not run (its signature, or no arguments in a buffer)".to_owned());
    }
    if wait {
        run.flush();
    }
    let mut commands = max;
    if count != 0 {
        let mut word = [0u8; 4];
        if !crate::null::read_into(count as *const u8, &mut word) {
            return Err(
                "an indirect dispatch whose count is in memory that is not there".to_owned(),
            );
        }
        commands = commands.min(u32::from_le_bytes(word));
    }
    if commands > 1 << 16 {
        return Err("an indirect dispatch of more than 65536 records".to_owned());
    }
    let len = if commands == 0 {
        0
    } else {
        stride as usize * (commands as usize - 1) + 12
    };
    let (bytes, gpu) = match if len == 0 {
        Err("no records".to_owned())
    } else {
        gpu_bytes(run, arguments, len)
    } {
        Ok((bytes, address, offset)) => (bytes, Ok((address, offset))),
        Err(why) => (Vec::new(), Err(why)),
    };
    let mut title = vec![0u8; len];
    if len != 0 && !crate::null::read_into(arguments as *const u8, &mut title) {
        title.clear();
    }
    let bytes = match &gpu {
        Ok(_) => bytes,
        Err(_) if len != 0 && title.is_empty() => {
            return Err("indirect arguments in memory that is not there".to_owned());
        }
        Err(_) => title.clone(),
    };
    let each = (0..commands as usize)
        .map(|i| {
            let raw = Records::raw(&bytes, stride, i);
            let (bounded, status) = super::indirect::bound(kind, [raw[0], raw[1], raw[2], 0, 0], 0);
            (raw, [bounded[0], bounded[1], bounded[2]], status)
        })
        .collect();
    Ok(Some(Records {
        kind,
        stride,
        max,
        arguments,
        count,
        bytes,
        title,
        gpu,
        each,
    }))
}

/// What a capture that found no work after its wait fails with (not counted as a failure).
const NO_WORK: &str = "no work in the dispatch";

/// Whether the dispatch about to be captured has work in it: thread groups that are not all
/// zero, or, for an indirect one, a record that runs as the GPU holds it once everything encoded
/// before has run ([`records`]). One without is passed over, said, and not counted as a capture.
///
/// The wait leaves the backend believing nothing is pending, and it would then bound this
/// dispatch's records from the CPU's read instead of on the GPU: what it believed before is put
/// back, so the dispatch goes the way it would have gone without the capture.
pub(super) fn has_work(run: &mut Run<'_>, record: &DrawCall<'_>, hash: &str) -> bool {
    let pending = run.gpu_writes_pending;
    let work = has_work_now(run, record, hash);
    run.gpu_writes_pending |= pending;
    work
}

fn has_work_now(run: &mut Run<'_>, record: &DrawCall<'_>, hash: &str) -> bool {
    let (work, saw) = match record.call {
        Call::Dispatch { groups, .. } => (groups != [0; 3], format!("thread groups {groups:?}")),
        _ => match records(run, &record.call, true) {
            Ok(Some(r)) => (!r.runs().is_empty(), r.said()),
            // (What the capture itself will refuse, and say.)
            _ => (true, String::new()),
        },
    };
    if !work {
        passed_over(hash, run.frame, &saw);
    }
    work
}

fn passed_over(hash: &str, frame: u32, saw: &str) {
    let Some(config) = config() else { return };
    let mut taken = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
    let taken = taken.get_or_insert_with(HashMap::new);
    let tally = taken.entry(hash.to_owned()).or_insert((0, 0, 0));
    tally.2 += 1;
    let n = tally.2;
    if n <= 2 || n.is_power_of_two() || n == MOST_EMPTY {
        eprintln!(
            "[xhost] capture-cs: {hash} frame {frame}: a dispatch with no work passed over ({saw}); {n} so far{}",
            if n == MOST_EMPTY {
                ": GIVEN UP, no dispatch of this program had work"
            } else {
                ""
            }
        );
    }
    done_if_all(config, taken);
}

fn done_if_all(config: &Config, taken: &HashMap<String, (u32, u32, u32)>) {
    if config.hashes.iter().all(|h| {
        taken
            .get(h)
            .is_some_and(|t| t.0 >= config.count || t.1 >= MOST_FAILURES || t.2 >= MOST_EMPTY)
    }) && !ALL_TAKEN.swap(true, Ordering::Relaxed)
    {
        let each: Vec<String> = config
            .hashes
            .iter()
            .map(|h| format!("{h} {}", taken.get(h).map_or(0, |t| t.0)))
            .collect();
        eprintln!(
            "[xhost] capture-cs: DONE, captures taken: {}",
            each.join(", ")
        );
    }
}

static ARMED: AtomicBool = AtomicBool::new(false);
static ARGS: Mutex<Option<Vec<u8>>> = Mutex::new(None);

/// The next compute binding is the capture's: its argument buffer is kept.
pub(super) fn arm() {
    *ARGS.lock().unwrap_or_else(|e| e.into_inner()) = None;
    ARMED.store(true, Ordering::Relaxed);
}

/// From binding, with the argument buffer's bytes as they are handed to the encoder.
pub(super) fn args(compute: bool, bytes: &[u8]) {
    if compute && ARMED.swap(false, Ordering::Relaxed) {
        *ARGS.lock().unwrap_or_else(|e| e.into_inner()) = Some(bytes.to_vec());
    }
}

const KERNEL: &str = r#"#include <metal_stdlib>
using namespace metal;
struct Job { ulong from; ulong to; ulong bytes; ulong unused; };
kernel void xh_capture_copy(device uchar *out [[buffer(0)]], constant Job &job [[buffer(1)]], uint3 t [[thread_position_in_grid]]) {
    const device uchar *in = reinterpret_cast<const device uchar *>(job.from);
    ulong at = ulong(t.x) * 4096ul;
    ulong end = min(at + 4096ul, job.bytes);
    for (ulong i = at; i < end; ++i) { out[job.to + i] = in[i]; }
}
"#;
/// Bytes a thread of the kernel copies.
const CHUNK: u64 = 4096;
/// What the last copy of a capture leaves after the staged bytes: the GPU ran them all.
const MARK: u64 = 0x5843_4350_4143_4b4f;
/// The most of a root view that is captured (the title names no length: it is taken to the end of
/// its buffer).
const ROOT_MOST: u64 = 4 << 20;

fn kernel(host: &Host) -> Option<&'static Shared<ProtocolObject<dyn MTLComputePipelineState>>> {
    static MADE: OnceLock<Option<Shared<ProtocolObject<dyn MTLComputePipelineState>>>> =
        OnceLock::new();
    MADE.get_or_init(|| {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let library: Retained<ProtocolObject<dyn MTLLibrary>> = match host
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(KERNEL), Some(&options))
        {
            Ok(library) => library,
            Err(e) => {
                eprintln!(
                    "[xhost] capture-cs: the copy kernel does not compile: {}",
                    e.localizedDescription()
                );
                return None;
            }
        };
        let function = library.newFunctionWithName(&NSString::from_str("xh_capture_copy"))?;
        host.device
            .newComputePipelineStateWithFunction_error(&function)
            .ok()
            .map(Shared)
    })
    .as_ref()
}

fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn list(items: &[String]) -> String {
    format!("[{}]", items.join(","))
}

fn words(entry: [u64; 3]) -> String {
    format!(
        "[\"{:#x}\",\"{:#x}\",\"{:#x}\"]",
        entry[0], entry[1], entry[2]
    )
}

/// Bytes of an element of a format as a blit lays it in a buffer, the texels a block spans along
/// each axis, and the plane a blit takes of a depth and stencil texture (`None`: all there is).
fn layout(format: MTLPixelFormat) -> Option<(usize, usize, MTLBlitOption)> {
    use MTLPixelFormat as P;
    Some(match format {
        P::Depth32Float => (4, 1, MTLBlitOption::None),
        P::Depth16Unorm => (2, 1, MTLBlitOption::None),
        P::Depth32Float_Stencil8 => (4, 1, MTLBlitOption::DepthFromDepthStencil),
        // (The stencil plane of a Depth32Float_Stencil8 texture, as `heaps.rs` `texture_view`
        // makes it: a byte a texel.)
        P::X32_Stencil8 => (1, 1, MTLBlitOption::StencilFromDepthStencil),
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
        | P::BC6H_RGBUfloat
        | P::BC6H_RGBFloat
        | P::BC7_RGBAUnorm
        | P::BC7_RGBAUnorm_sRGB => (
            super::format::texel_bytes(format)? as usize,
            4,
            MTLBlitOption::None,
        ),
        other => (
            super::format::texel_bytes(other)? as usize,
            1,
            MTLBlitOption::None,
        ),
    })
}

/// How a texture's levels lie in its file: for each level, each slice (layer, cube face) after
/// the other, a 3D level's images one after the other.
struct Plan {
    /// What the blits read: the texture, or, for a stencil plane, the depth and stencil texture
    /// it is a view of, from this slice and level on.
    source: Retained<ProtocolObject<dyn MTLTexture>>,
    first: [usize; 2],
    option: MTLBlitOption,
    element: usize,
    block: usize,
    images: usize,
    /// Width, height, depth, bytes a row, rows.
    levels: Vec<[usize; 5]>,
    total: usize,
}

fn plan(texture: &Retained<ProtocolObject<dyn MTLTexture>>) -> Result<Plan, String> {
    if texture.sampleCount() > 1 {
        return Err(format!("multisampled ({} samples)", texture.sampleCount()));
    }
    let format = texture.pixelFormat();
    let (element, block, option) =
        layout(format).ok_or_else(|| format!("pixel format {} has no size here", format.0))?;
    let (source, first) = if format == MTLPixelFormat::X32_Stencil8 {
        match texture.parentTexture() {
            Some(parent) if parent.pixelFormat() == MTLPixelFormat::Depth32Float_Stencil8 => (parent, [texture.parentRelativeSlice(), texture.parentRelativeLevel()]),
            _ => return Err("a stencil plane (pixel format 261) that is no view of a Depth32Float_Stencil8 texture".to_owned()),
        }
    } else {
        (texture.clone(), [0, 0])
    };
    let kind = texture.textureType();
    let images = texture.arrayLength().max(1)
        * if kind == MTLTextureType::TypeCube || kind == MTLTextureType::TypeCubeArray {
            6
        } else {
            1
        };
    let mut levels = Vec::new();
    let mut total = 0usize;
    for level in 0..texture.mipmapLevelCount() {
        let (w, h, d) = (
            (texture.width() >> level).max(1),
            (texture.height() >> level).max(1),
            (texture.depth() >> level).max(1),
        );
        let (row, rows) = (w.div_ceil(block) * element, h.div_ceil(block));
        levels.push([w, h, d, row, rows]);
        total += row * rows * d * images;
    }
    Ok(Plan {
        source,
        first,
        option,
        element,
        block,
        images,
        levels,
        total,
    })
}

fn read_texture(host: &Host, plan: &Plan) -> Result<Vec<u8>, String> {
    let total = plan.total;
    autoreleasepool(|_| {
        let buffer = host
            .device
            .newBufferWithLength_options(total.max(1), MTLResourceOptions::StorageModeShared)
            .ok_or("Metal made no buffer")?;
        let commands = host.queue.commandBuffer().ok_or("no command buffer")?;
        let blit = commands.blitCommandEncoder().ok_or("no blit encoder")?;
        let mut at = 0usize;
        for (level, &[w, h, d, row, rows]) in plan.levels.iter().enumerate() {
            for image in 0..plan.images {
                // SAFETY: the whole level of a slice the texture has, into `row * rows * d` bytes
                // of the buffer at `at`.
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                        &plan.source,
                        plan.first[0] + image,
                        plan.first[1] + level,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        MTLSize { width: w, height: h, depth: d },
                        &buffer,
                        at,
                        row,
                        row * rows,
                        plan.option,
                    );
                }
                at += row * rows * d;
            }
        }
        blit.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        if commands.status() != MTLCommandBufferStatus::Completed {
            return Err("the blit that reads it did not complete".to_owned());
        }
        // SAFETY: a shared buffer of `total` bytes the GPU has finished with.
        Ok(
            unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u8>(), total) }
                .to_vec(),
        )
    })
}

/// A view-heap entry the capture describes.
struct Named {
    from: String,
    access: &'static str,
    handle: u64,
}

fn merge(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (at, len) in ranges {
        match out.last_mut() {
            Some(last) if at <= last.0 + last.1 => last.1 = last.1.max(at + len - last.0),
            _ => out.push((at, len)),
        }
    }
    out
}

/// The capture of the dispatch `record`, bound a moment ago on `encoder` (`bound`: how that went)
/// in a pass of its own. Ends that pass.
#[allow(clippy::too_many_arguments)]
pub(super) fn take(
    run: &mut Run<'_>,
    record: &DrawCall<'_>,
    shader: &MetalShader,
    views: Option<&Mirror>,
    samplers: Option<&Mirror>,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    bound: Result<(), &'static str>,
) {
    ARMED.store(false, Ordering::Relaxed);
    let args = ARGS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default();
    let Some(config) = config() else { return };
    // (As in `has_work`: the dispatch that follows is bounded as it would have been.)
    let pending = run.gpu_writes_pending;
    take_now(
        run, record, shader, views, samplers, encoder, bound, &args, config,
    );
    run.gpu_writes_pending |= pending;
}

#[allow(clippy::too_many_arguments)]
fn take_now(
    run: &mut Run<'_>,
    record: &DrawCall<'_>,
    shader: &MetalShader,
    views: Option<&Mirror>,
    samplers: Option<&Mirror>,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    bound: Result<(), &'static str>,
    args: &[u8],
    config: &'static Config,
) {
    let hash = shader.hash.as_str();
    let index = TAKEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|t| t.get(hash))
        .map_or(0, |t| t.0);
    let dir = config.dir.join(hash).join(index.to_string());
    let outcome = match bound {
        Ok(()) => capture(
            run, record, shader, views, samplers, encoder, args, config, &dir, index,
        ),
        Err(why) => Err(format!(
            "the dispatch does not bind ({why}): it will not run either"
        )),
    };
    // (Whatever happened: the pass bound for the capture is over, the dispatch gets a new one.)
    run.end_pass();
    if let Err(why) = &outcome
        && why.starts_with(NO_WORK)
    {
        return passed_over(hash, run.frame, why);
    }
    let mut taken = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
    let taken = taken.get_or_insert_with(HashMap::new);
    let tally = taken.entry(hash.to_owned()).or_insert((0, 0, 0));
    match outcome {
        Ok(said) => {
            tally.0 += 1;
            eprintln!(
                "[xhost] capture-cs: {hash} #{index} frame {}: {said} -> {}",
                run.frame,
                dir.display()
            );
        }
        Err(why) => {
            tally.1 += 1;
            eprintln!(
                "[xhost] capture-cs: {hash} #{index} frame {} NOT CAPTURED ({why}); attempt {} of {MOST_FAILURES}",
                run.frame, tally.1
            );
        }
    }
    done_if_all(config, taken);
}

#[allow(clippy::too_many_arguments)]
fn capture(
    run: &mut Run<'_>,
    record: &DrawCall<'_>,
    shader: &MetalShader,
    views: Option<&Mirror>,
    samplers: Option<&Mirror>,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    args: &[u8],
    config: &Config,
    dir: &Path,
    index: u32,
) -> Result<String, String> {
    let host = run.host;
    let root = record.root();
    let nulls = heaps::nulls(host).ok_or("Metal made no null views")?;
    let null = nulls.view();
    let mut notes: Vec<String> = Vec::new();
    let mut unsupported: Vec<String> = Vec::new();

    // What the program's tables name: slot by slot.
    let mut view_slots: BTreeMap<u32, Named> = BTreeMap::new();
    let mut sampler_slots: BTreeMap<u32, Named> = BTreeMap::new();
    for group in &shader.table_groups {
        let Some(base) = table(root, group.slot) else {
            notes.push(format!("root parameter {} is no table in this call: the {} entries the program reads through it are not captured", group.slot, group.entries.len()));
            continue;
        };
        for u in &group.entries {
            let handle = base + u64::from(u.table_offset_dwords) * 4;
            let is_sampler = u.kind == ResourceType::Sampler;
            let (mirror, slots) = if is_sampler {
                (samplers, &mut sampler_slots)
            } else {
                (views, &mut view_slots)
            };
            let Some(slot) = mirror.and_then(|m| m.index(handle)) else {
                notes.push(format!(
                    "root parameter {} + {} dwords ({:?}) lies in no bound heap: not captured",
                    group.slot, u.table_offset_dwords, u.kind
                ));
                continue;
            };
            let from = format!(
                "root parameter {} + {} dwords, {:?} register {}",
                group.slot, u.table_offset_dwords, u.kind, u.lower_bound
            );
            let access = if u.kind == ResourceType::Uav {
                "uav"
            } else {
                "srv"
            };
            match slots.get_mut(&slot) {
                Some(named) => {
                    if access == "uav" {
                        named.access = access;
                    }
                }
                None => {
                    slots.insert(
                        slot,
                        Named {
                            from,
                            access,
                            handle,
                        },
                    );
                }
            }
        }
    }

    // What each view entry is, and the memory to copy.
    let mut wanted: Vec<(u64, u64)> = Vec::new();
    // (for the note on memory two GPU ranges both show: GPU address, title address, bytes)
    let mut titled: Vec<(u64, u64, u64)> = Vec::new();
    let mut view_json: Vec<String> = Vec::new();
    let mut textures: Vec<(u32, String, super::Texture)> = Vec::new();
    let (mut n_buffers, mut n_typed, mut n_null) = (0usize, 0usize, 0usize);
    for (&slot, named) in &view_slots {
        let mirror = views.ok_or("no view heap")?;
        let entry = mirror.entry_at(slot);
        let head = format!(
            "{{\"slot\":{slot},\"from\":{},\"access\":\"{}\",\"entry\":{}",
            quote(&named.from),
            named.access,
            words(entry)
        );
        let record_of = heaps::buffer_typed(named.handle);
        let title = record_of.map_or(String::new(), |(at, _, _)| {
            format!(",\"title_address\":\"{at:#x}\"")
        });
        if entry == null || entry == [0; 3] {
            n_null += 1;
            view_json.push(format!("{head},\"is\":\"null\"}}"));
        } else if let Some(texture) = mirror.texture_at(slot) {
            if texture.gpuResourceID().to_raw() != entry[1] {
                notes.push(format!("view slot {slot}: the entry names resource {:#x}, the view the mirror keeps is {:#x} (captured: the kept view)", entry[1], texture.gpuResourceID().to_raw()));
            }
            textures.push((slot, head, texture));
        } else if entry[1] != 0 && entry[1] != null[1] && entry[2] >> 63 != 0 {
            // A typed buffer: the bytes, and what its texture-buffer view is made of.
            let (len, first) = (entry[2] & 0xffff_ffff, entry[2] >> 32 & 0x7fff_ffff);
            let writes = matches!(
                crate::descriptor::view(named.handle),
                Some(
                    crate::descriptor::View::Unordered(..)
                        | crate::descriptor::View::Placed(true, ..)
                )
            );
            let dxgi = record_of.and_then(|r| r.2);
            let rgb32f = dxgi == Some(6) && !writes;
            let pixel = if rgb32f {
                Some(MTLPixelFormat::RGBA32Float)
            } else {
                dxgi.and_then(|d| super::format::of(d, false))
                    .map(|f| f.metal)
            };
            match pixel.and_then(|p| super::format::texel_bytes(p).map(|b| (p, b))) {
                Some((pixel, element)) if len != 0 => {
                    n_typed += 1;
                    wanted.push((entry[0], len));
                    if let Some((at, _, _)) = record_of {
                        titled.push((entry[0], at, len));
                    }
                    if rgb32f {
                        notes.push(format!("view slot {slot}: a typed view of 12-byte float3 elements, which the host shows through a copy widened to 16 bytes made when the view was; the capture holds the 12-byte elements as they are now, and a replay widens those"));
                    }
                    view_json.push(format!(
                        "{head},\"is\":\"typed\",\"address\":\"{:#x}\",\"length\":{len},\"first\":{first},\"format\":{},\"element_bytes\":{},\"writes\":{writes},\"rgb32f\":{rgb32f},\"dxgi\":{}{title}}}",
                        entry[0],
                        pixel.0,
                        if rgb32f { 12 } else { element },
                        dxgi.unwrap_or(0)
                    ));
                }
                _ => {
                    unsupported.push(format!("view slot {slot} ({}): a typed buffer view whose format (DXGI {:?}) or length ({len}) the capture has nothing for; null in a replay", named.from, dxgi));
                    view_json.push(format!("{head},\"is\":\"missing\",\"why\":\"a typed buffer view in a format the capture has nothing for\"}}"));
                }
            }
        } else if entry[0] != 0 && (entry[1] == 0 || entry[1] == null[1]) {
            let len = entry[2] & 0xffff_ffff;
            n_buffers += 1;
            if len != 0 {
                wanted.push((entry[0], len));
                if let Some((at, _, _)) = record_of {
                    titled.push((entry[0], at, len));
                }
            }
            view_json.push(format!(
                "{head},\"is\":\"buffer\",\"address\":\"{:#x}\",\"length\":{len}{title}}}",
                entry[0]
            ));
        } else {
            unsupported.push(format!("view slot {slot} ({}): an entry {} with a texture the mirror does not hand out; null in a replay", named.from, words(entry)));
            view_json.push(format!(
                "{head},\"is\":\"missing\",\"why\":\"a texture the mirror does not hand out\"}}"
            ));
        }
    }

    // The argument buffer: its layout, and the memory its root views point at.
    let layout = &shader.info.arguments;
    if args.len() != layout.size as usize {
        return Err(format!(
            "binding handed over {} bytes of arguments, the program's layout has {}",
            args.len(),
            layout.size
        ));
    }
    let mut entry_json: Vec<String> = Vec::new();
    let mut strides: Option<Vec<u8>> = None;
    for e in &layout.entries {
        let head = format!("{{\"offset\":{},\"size\":{}", e.offset, e.size);
        let address = || {
            args.get(e.offset as usize..e.offset as usize + 8)
                .map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap_or_default()))
        };
        match e.kind {
            ArgumentKind::UserData { dwords } => entry_json.push(format!(
                "{head},\"kind\":\"user_data\",\"dwords\":{dwords}}}"
            )),
            ArgumentKind::StaticSamplers { count } => entry_json.push(format!(
                "{head},\"kind\":\"static_samplers\",\"count\":{count}}}"
            )),
            ArgumentKind::RootView {
                slot, table: false, ..
            } if slot == SLOT_STRIDES => {
                let buffer = views
                    .and_then(|m| m.strides.as_ref())
                    .ok_or("the program reads the heap's strides and no view heap is bound")?;
                // SAFETY: a shared buffer the CPU writes and the GPU only reads.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        buffer.contents().as_ptr().cast::<u8>(),
                        buffer.length(),
                    )
                }
                .to_vec();
                entry_json.push(format!(
                    "{head},\"kind\":\"strides\",\"file\":\"strides.bin\",\"length\":{}}}",
                    bytes.len()
                ));
                strides = Some(bytes);
            }
            ArgumentKind::RootView {
                slot, table: false, ..
            } if slot == SLOT_MEMORY || slot == SLOT_FAULTS => {
                unsupported.push(format!("root view {slot}: the program reads title memory by address, which is not captured"));
                entry_json.push(format!(
                    "{head},\"kind\":\"title_memory\",\"slot\":{slot}}}"
                ));
            }
            ArgumentKind::RootView {
                slot,
                table: false,
                kind,
            } => {
                let at = address();
                let title = match root.0.get(usize::from(slot)) {
                    Some(RootArgument::View(a)) if *a != 0 => Some(*a),
                    _ => None,
                };
                let head =
                    format!("{head},\"kind\":\"root_view\",\"slot\":{slot},\"view\":\"{kind:?}\"");
                match title {
                    _ if at == 0 || at == nulls.buffer.gpuAddress() => {
                        entry_json.push(format!("{head},\"is\":\"null\"}}"))
                    }
                    Some(title) => match super::textures::buffer_end(title as usize) {
                        Some(end) => {
                            let whole = end as u64 - title;
                            let len = whole.min(ROOT_MOST);
                            wanted.push((at, len));
                            titled.push((at, title, len));
                            entry_json.push(format!("{head},\"is\":\"memory\",\"address\":\"{at:#x}\",\"length\":{len},\"title_address\":\"{title:#x}\",\"truncated\":{}}}", len < whole));
                        }
                        None => {
                            unsupported.push(format!("root view {slot} at title address {title:#x}: in no title buffer whose end is known, not captured (zeros in a replay)"));
                            entry_json.push(format!(
                                "{head},\"is\":\"null\",\"title_address\":\"{title:#x}\"}}"
                            ));
                        }
                    },
                    None => {
                        unsupported.push(format!("root view {slot}: bound to {at:#x} without a title address, not captured (zeros in a replay)"));
                        entry_json.push(format!("{head},\"is\":\"null\"}}"));
                    }
                }
            }
            other => {
                return Err(format!(
                    "an argument buffer entry of a kind the capture does not know ({other:?})"
                ));
            }
        }
    }

    // The budget, in this order: the argument buffer, the strides and (for a program that picks
    // from the whole heap) the mirror; the memory the tables and root views name; the textures,
    // smallest first; and only then the memory of picks, smallest first.
    let mb = |bytes: u64| format!("{:.1} MB", bytes as f64 / (1u64 << 20) as f64);
    let raw: Option<Vec<u8>> = match (shader.picks_from_heap, views) {
        (false, _) => None,
        (true, None) => {
            return Err("the program picks from the view heap and none is bound".to_owned());
        }
        // SAFETY: the mirror's buffer holds at least `count` entries of 24 bytes (shared storage).
        (true, Some(mirror)) => Some(
            unsafe {
                std::slice::from_raw_parts(
                    mirror.buffer.contents().as_ptr().cast::<u8>(),
                    (mirror.count() as usize * 24).min(mirror.buffer.length()),
                )
            }
            .to_vec(),
        ),
    };
    let fixed = args.len() as u64
        + strides.as_ref().map_or(0, |s| s.len() as u64)
        + raw.as_ref().map_or(0, |r| r.len() as u64);
    let must: u64 = merge(wanted.clone()).iter().map(|r| r.1).sum();
    if fixed + must > config.budget {
        return Err(format!(
            "the memory its tables and root views name is {}, with {} of arguments and heap, the budget {} MB (XH_GPU_CAPTURE_MAX_MB)",
            mb(must),
            mb(fixed),
            config.budget >> 20
        ));
    }
    let mut used = fixed + must;
    let mut planned: Vec<(u32, String, super::Texture, Result<Plan, String>)> = textures
        .into_iter()
        .map(|(slot, head, texture)| {
            let p = plan(&texture.0);
            (slot, head, texture, p)
        })
        .collect();
    planned.sort_by_key(|t| t.3.as_ref().map_or(0, |p| p.total));
    let (mut texture_bytes, mut left_textures, mut left_texture_bytes) = (0u64, 0usize, 0u64);
    for t in &mut planned {
        let Ok(total) = t.3.as_ref().map(|p| p.total as u64) else {
            continue;
        };
        if used + total <= config.budget {
            used += total;
            texture_bytes += total;
        } else {
            left_textures += 1;
            left_texture_bytes += total;
            t.3 = Err(format!(
                "{}: left out, the capture's budget of {} MB has {} left after the memory the tables name and the smaller textures",
                mb(total),
                config.budget >> 20,
                mb(config.budget - used)
            ));
        }
    }
    let (mut picked_bytes, mut left_picks, mut left_pick_bytes) = (0u64, 0usize, 0u64);
    let mut whole: Option<(Vec<u8>, usize, usize)> = None;
    if let Some(raw) = raw {
        let count = raw.len() / 24;
        let mut seen: HashSet<(u64, u64)> = wanted.iter().copied().collect();
        let mut plain = 0usize;
        // The picks the dispatch certainly makes: those whose index the host can work out at
        // the call (a root constant, a constant buffer's field: `draw.rs` `pick_slot`). Their
        // buffers are taken first, whatever their size (the scene buffer of the meshlet culls
        // is 174 MiB, the largest of the heap, and was what smallest first left out).
        let mut first: HashSet<(u64, u64)> = HashSet::new();
        let mut first_slots: Vec<u32> = Vec::new();
        if let Some(mirror) = views {
            let mut range = None;
            for pick in shader.cpu_picks.as_deref().unwrap_or(&shader.known_picks) {
                let Some(slot) = super::draw::pick_slot(pick, root, mirror, &mut range) else {
                    continue;
                };
                let Some(e) = raw.get(slot as usize * 24..slot as usize * 24 + 24) else {
                    continue;
                };
                let w = |i: usize| {
                    u64::from_le_bytes(e[8 * i..8 * i + 8].try_into().unwrap_or_default())
                };
                if w(0) != 0
                    && w(0) != null[0]
                    && w(1) == 0
                    && w(2) >> 32 == 0
                    && w(2) != 0
                    && first.insert((w(0), w(2)))
                {
                    first_slots.push(slot);
                }
            }
        }
        let (mut first_in, mut first_bytes) = (0usize, 0u64);
        let mut picks: Vec<(bool, u64, u64)> = Vec::new();
        for e in raw.chunks_exact(24) {
            let w =
                |i: usize| u64::from_le_bytes(e[8 * i..8 * i + 8].try_into().unwrap_or_default());
            let (at, len) = (w(0), w(2) & 0xffff_ffff);
            if at == 0 || at == null[0] || w(1) != 0 || w(2) >> 32 != 0 || len == 0 {
                continue;
            }
            plain += 1;
            if seen.insert((at, len)) {
                picks.push((!first.contains(&(at, len)), len, at));
            }
        }
        // (Those the host can name first, then smallest first, so the largest of the others are
        // what is left out; entries naming the same bytes are one.)
        picks.sort_unstable();
        let mut out: HashSet<(u64, u64)> = HashSet::new();
        for &(other, len, at) in &picks {
            if used + len <= config.budget {
                used += len;
                picked_bytes += len;
                wanted.push((at, len));
                if !other {
                    first_in += 1;
                    first_bytes += len;
                }
            } else {
                left_pick_bytes += len;
                out.insert((at, len));
                if !other {
                    unsupported.push(format!("a buffer of {} the program picks from the heap at this call (the host can name it) is left out for the budget: raise XH_GPU_CAPTURE_MAX_MB; null in a replay", mb(len)));
                }
            }
        }
        notes.push(format!(
            "picks the host can name at the call: heap slots {first_slots:?}; {first_in} of their buffers ({}) were taken before the others (the rest of them: named by the tables already, or left out as said)",
            mb(first_bytes)
        ));
        for e in raw.chunks_exact(24) {
            let w =
                |i: usize| u64::from_le_bytes(e[8 * i..8 * i + 8].try_into().unwrap_or_default());
            if w(1) == 0 && w(2) >> 32 == 0 && out.contains(&(w(0), w(2))) {
                left_picks += 1;
            }
        }
        notes.push(format!(
            "the program picks buffers from the whole view heap by an index it computes: view_heap.bin is the whole mirror ({count} slots); of the {} distinct plain buffers in it beyond what the tables name, {} ({}) have their memory in the capture, taken smallest first after everything the tables name, and {} ({}; {left_picks} entries, the largest) do not (budget): those, and every texture and typed entry the tables do not name, are null in a replay",
            picks.len(),
            picks.len() - out.len(),
            mb(picked_bytes),
            out.len(),
            mb(left_pick_bytes)
        ));
        whole = Some((raw, plain - left_picks, left_picks));
    }
    let budget_json = format!(
        "{{\"limit\":{},\"fixed\":{fixed},\"named_memory\":{must},\"textures\":{texture_bytes},\"picked_memory\":{picked_bytes},\"left_out\":{{\"textures\":{left_textures},\"texture_bytes\":{left_texture_bytes},\"picked_entries\":{left_picks},\"picked_bytes\":{left_pick_bytes}}}}}",
        config.budget
    );
    if shader.cpu_picks.is_some() || !shader.known_picks.is_empty() {
        notes.push("the program has picks from the heap whose index the host works out at the call: they are captured only as far as the lines above say".to_owned());
    }
    if shader.memory_by_address {
        unsupported.push("the program reads or writes title memory by address: none of that memory is in the capture".to_owned());
    }

    // The copies, in the pass the dispatch was bound in.
    let ranges = merge(wanted);
    let total: u64 = ranges.iter().map(|r| r.1).sum();
    for (i, a) in titled.iter().enumerate() {
        for b in &titled[i + 1..] {
            let same_range = ranges
                .iter()
                .any(|r| (r.0..r.0 + r.1).contains(&a.0) && (r.0..r.0 + r.1).contains(&b.0));
            if !same_range && a.1 < b.1 + b.2 && b.1 < a.1 + a.2 && notes.len() < 64 {
                notes.push(format!("title memory {:#x}+{:#x} and {:#x}+{:#x} overlap and are bound through two host buffers ({:#x}, {:#x}): a replay has two copies, a store through one is not seen through the other", a.1, a.2, b.1, b.2, a.0, b.0));
            }
        }
    }
    let state = kernel(host).ok_or("no copy kernel")?;
    let staging = host
        .device
        .newBufferWithLength_options(total as usize + 16, MTLResourceOptions::StorageModeShared)
        .ok_or("Metal made no staging buffer")?;
    let mark = host
        .device
        .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
        .ok_or("Metal made no buffer")?;
    // SAFETY: a shared buffer of 16 bytes.
    unsafe { mark.contents().as_ptr().cast::<u64>().write_unaligned(MARK) };
    encoder.setComputePipelineState(&state.0);
    encoder.useResource_usage(ProtocolObject::from_ref(&*mark), MTLResourceUsage::Read);
    let width = state.threadExecutionWidth().max(1);
    let mut places = Vec::with_capacity(ranges.len());
    let mut place = 0u64;
    let mut copy = |from: u64, to: u64, bytes: u64| {
        let job = [from, to, bytes, 0];
        // SAFETY: the staging buffer, and 32 bytes Metal copies at the call.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&staging), 0, 0);
            encoder.setBytes_length_atIndex(NonNull::from(&job).cast(), 32, 1);
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: bytes.div_ceil(CHUNK) as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width,
                height: 1,
                depth: 1,
            },
        );
    };
    for &(at, len) in &ranges {
        copy(at, place, len);
        places.push(place);
        place += len;
    }
    copy(mark.gpuAddress(), total, 8);
    run.end_pass();
    run.flush();
    // SAFETY: a shared buffer of `total + 16` bytes; the GPU is waited for above.
    let staged = unsafe {
        std::slice::from_raw_parts(
            staging.contents().as_ptr().cast::<u8>(),
            total as usize + 16,
        )
    };
    if staged[total as usize..total as usize + 8] != MARK.to_le_bytes() {
        return Err(
            "the GPU did not finish the copies (the command buffer was lost or not done in time)"
                .to_owned(),
        );
    }

    // The thread groups (an indirect dispatch's records are read now, after the wait).
    let mut indirect: Option<Records> = None;
    let size = shader
        .info
        .threads_per_group()
        .unwrap_or([1, 1, 1])
        .map(|n| n.max(1));
    let (call, groups, threads_x): (&str, Vec<[u32; 3]>, u32) = match record.call {
        Call::Dispatch { groups, flags } if flags & THREAD_DIMENSIONS != 0 => (
            "dispatch",
            vec![std::array::from_fn(|i| groups[i].div_ceil(size[i]))],
            groups[0],
        ),
        Call::Dispatch { groups, .. } => ("dispatch", vec![groups], 0),
        Call::Indirect { .. } => {
            let r = records(run, &record.call, true)?.ok_or("no records")?;
            let runs = r.runs();
            if runs.is_empty() {
                return Err(format!("{NO_WORK} after the wait: {}", r.said()));
            }
            notes.push(format!("an indirect dispatch: {}; read after everything encoded before it had run (records.bin: the GPU's bytes if read there); `groups` are the records that run, in order, bounded as the host bounds them", r.said()));
            if r.differs() {
                unsupported.push(format!("the indirect records as the GPU holds them are not what the CPU reads at title address {:#x}: two mappings of that memory ({})", r.arguments, r.said()));
            }
            indirect = Some(r);
            ("indirect", runs, 0)
        }
        _ => return Err("a draw with a compute pipeline".to_owned()),
    };
    if groups.iter().all(|g| *g == [0; 3]) {
        return Err(format!("{NO_WORK}: thread groups {groups:?}"));
    }
    let indirect_json = indirect.as_ref().map_or("null".to_owned(), |r| {
        let status = |s: u32| ["empty", "valid", "invalid"].get((s & 0xff) as usize).copied().unwrap_or("invalid");
        let each: Vec<String> = r
            .each
            .iter()
            .enumerate()
            .map(|(i, (raw, run, s))| {
                let title = if r.title.is_empty() { "null".to_owned() } else { let t = Records::raw(&r.title, r.stride, i); format!("[{},{},{}]", t[0], t[1], t[2]) };
                format!("{{\"raw\":[{},{},{}],\"title\":{title},\"groups\":[{},{},{}],\"status\":\"{}\"}}", raw[0], raw[1], raw[2], run[0], run[1], run[2], status(*s))
            })
            .collect();
        let read = match &r.gpu {
            Ok((address, offset)) => format!("\"read\":\"gpu\",\"buffer_address\":\"{address:#x}\",\"buffer_offset\":{offset},\"title_differs\":{}", r.differs()),
            Err(why) => format!("\"read\":\"cpu\",\"why_cpu\":{},\"title_differs\":false", quote(why)),
        };
        format!(
            "{{\"kind\":{},\"stride\":{},\"max\":{},\"title_address\":\"{:#x}\",\"count_address\":\"{:#x}\",{read},\"file\":\"records.bin\",\"length\":{},\"records\":{}}}",
            r.kind, r.stride, r.max, r.arguments, r.count, r.bytes.len(), list(&each)
        )
    });

    // Written from here on.
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let write = |name: &str, bytes: &[u8]| {
        std::fs::write(dir.join(name), bytes).map_err(|e| format!("{name}: {e}"))
    };
    write("args.bin", args)?;
    if let Some(r) = &indirect {
        write("records.bin", &r.bytes)?;
    }
    if let Some(bytes) = &strides {
        write("strides.bin", bytes)?;
    }
    let mut memory_json = Vec::with_capacity(ranges.len());
    if ranges.len() > 256 {
        // (A whole heap's ranges: one file, each range where `place` says.)
        write("memory.bin", &staged[..total as usize])?;
    }
    for (i, (&(at, len), &place)) in ranges.iter().zip(&places).enumerate() {
        if ranges.len() > 256 {
            memory_json.push(format!("{{\"address\":\"{at:#x}\",\"length\":{len},\"file\":\"memory.bin\",\"place\":{place}}}"));
        } else {
            write(
                &format!("m{i}.bin"),
                &staged[place as usize..(place + len) as usize],
            )?;
            memory_json.push(format!(
                "{{\"address\":\"{at:#x}\",\"length\":{len},\"file\":\"m{i}.bin\",\"place\":0}}"
            ));
        }
    }
    let mut written = total + args.len() as u64 + strides.as_ref().map_or(0, |s| s.len() as u64);
    if let Some((raw, _, _)) = &whole {
        write("view_heap.bin", raw)?;
        written += raw.len() as u64;
    }

    // The textures, level by level.
    super::detile::flush();
    let n_textures = planned.len();
    planned.sort_by_key(|t| t.0);
    for (slot, head, texture, plan) in planned {
        let swizzle = texture.swizzle();
        let what = format!(
            "\"type\":{},\"format\":{},\"width\":{},\"height\":{},\"depth\":{},\"mips\":{},\"array\":{},\"samples\":{},\"usage\":{},\"stand_in\":{},\"swizzle\":[{},{},{},{}]",
            texture.textureType().0,
            texture.pixelFormat().0,
            texture.width(),
            texture.height(),
            texture.depth(),
            texture.mipmapLevelCount(),
            texture.arrayLength(),
            texture.sampleCount(),
            texture.usage().0,
            super::textures::is_stand_in(&texture),
            swizzle.red.0,
            swizzle.green.0,
            swizzle.blue.0,
            swizzle.alpha.0
        );
        match plan.and_then(|read| read_texture(host, &read).map(|bytes| (read, bytes))) {
            Ok((read, bytes)) => {
                write(&format!("t{slot}.bin"), &bytes)?;
                written += bytes.len() as u64;
                let levels: Vec<String> = read.levels.iter().map(|l| format!("{{\"width\":{},\"height\":{},\"depth\":{},\"bytes_per_row\":{},\"rows\":{}}}", l[0], l[1], l[2], l[3], l[4])).collect();
                view_json.push(format!("{head},\"is\":\"texture\",{what},\"file\":\"t{slot}.bin\",\"element_bytes\":{},\"block\":{},\"images\":{},\"levels\":{}}}", read.element, read.block, read.images, list(&levels)));
                if texture.pixelFormat() == MTLPixelFormat::Depth32Float_Stencil8 {
                    notes.push(format!("view slot {slot}: a depth and stencil texture, of which only the depth is captured"));
                }
                if texture.pixelFormat() == MTLPixelFormat::X32_Stencil8 {
                    notes.push(format!("view slot {slot}: the stencil plane of a depth and stencil texture (a byte a texel; `swizzle` is the view's)"));
                }
            }
            Err(why) => {
                unsupported.push(format!(
                    "view slot {slot}: its texture is not captured ({why}); null in a replay"
                ));
                view_json.push(format!(
                    "{head},\"is\":\"missing\",{what},\"why\":{}}}",
                    quote(&why)
                ));
            }
        }
    }

    // The samplers, by their descriptions.
    let mut sampler_json = Vec::new();
    for (&slot, named) in &sampler_slots {
        let entry = samplers.map_or([0; 3], |m| m.entry_at(slot));
        let head = format!(
            "{{\"slot\":{slot},\"from\":{},\"entry\":{}",
            quote(&named.from),
            words(entry)
        );
        let desc = match crate::descriptor::view(named.handle) {
            Some(crate::descriptor::View::Sampler(w)) => Some(super::sampler::Desc::of_words(&w)),
            Some(crate::descriptor::View::ConsoleSampler(w)) => {
                Some(super::sampler::Desc::of_console(&w))
            }
            _ => None,
        };
        match desc {
            Some(d) => sampler_json.push(format!(
                "{head},\"is\":\"sampler\",\"filter\":{},\"address\":[{},{},{}],\"anisotropy\":{},\"comparison\":{},\"border_bits\":[{},{},{},{}],\"min_lod_bits\":{},\"max_lod_bits\":{},\"bias_bits\":{}}}",
                d.filter,
                d.address[0],
                d.address[1],
                d.address[2],
                d.anisotropy,
                d.comparison,
                d.border[0].to_bits(),
                d.border[1].to_bits(),
                d.border[2].to_bits(),
                d.border[3].to_bits(),
                d.min_lod.to_bits(),
                d.max_lod.to_bits(),
                d.bias.to_bits()
            )),
            None => sampler_json.push(format!("{head},\"is\":\"null\"}}")),
        }
    }

    let root_json: Vec<String> = root
        .0
        .iter()
        .enumerate()
        .map(|(slot, a)| match a {
            RootArgument::Table(handle) => {
                let (heap, at) = match (views.and_then(|m| m.index(*handle)), samplers.and_then(|m| m.index(*handle))) {
                    (Some(i), _) => ("views", i),
                    (_, Some(i)) => ("samplers", i),
                    _ => ("none", 0),
                };
                format!("{{\"slot\":{slot},\"kind\":\"table\",\"handle\":\"{handle:#x}\",\"heap\":\"{heap}\",\"first_slot\":{at}}}")
            }
            RootArgument::View(address) => format!("{{\"slot\":{slot},\"kind\":\"view\",\"title_address\":\"{address:#x}\"}}"),
            RootArgument::Constants(w) => format!("{{\"slot\":{slot},\"kind\":\"constants\",\"words\":{}}}", list(&w.iter().map(u32::to_string).collect::<Vec<_>>())),
            RootArgument::Unset => format!("{{\"slot\":{slot},\"kind\":\"unset\"}}"),
        })
        .collect();
    let meta = format!(
        "{{\n\"version\":3,\n\"source\":\"xhost\",\n\"hash\":\"{}\",\n\"index\":{index},\n\"frame\":{},\n\"seconds\":{:.3},\n\"call\":\"{call}\",\n\"threads_per_group\":[{},{},{}],\n\"groups\":{},\n\"threads_x\":{threads_x},\n\"indirect\":{indirect_json},\n\"budget\":{budget_json},\n\"args\":{{\"file\":\"args.bin\",\"size\":{},\"entries\":{}}},\n\"root\":{},\n\"memory\":{},\n\"view_heap\":{{\"slots\":{},\"null\":{},\"whole\":{}}},\n\"sampler_heap\":{{\"slots\":{}}},\n\"views\":{},\n\"samplers\":{},\n\"notes\":{},\n\"unsupported\":{}\n}}\n",
        shader.hash,
        run.frame,
        config.started.elapsed().as_secs_f64(),
        size[0],
        size[1],
        size[2],
        list(
            &groups
                .iter()
                .map(|g| format!("[{},{},{}]", g[0], g[1], g[2]))
                .collect::<Vec<_>>()
        ),
        args.len(),
        list(&entry_json),
        list(&root_json),
        list(&memory_json),
        views.map_or(0, |m| m.count()),
        words(null),
        whole
            .as_ref()
            .map_or("null".to_owned(), |(_, taken, left)| format!(
                "{{\"file\":\"view_heap.bin\",\"buffers\":{taken},\"left_out\":{left}}}"
            )),
        samplers.map_or(0, |m| m.count()),
        format!("[\n{}\n]", view_json.join(",\n")),
        format!("[\n{}\n]", sampler_json.join(",\n")),
        list(&notes.iter().map(|n| quote(n)).collect::<Vec<_>>()),
        list(&unsupported.iter().map(|n| quote(n)).collect::<Vec<_>>()),
    );
    // (Last: a directory with no meta.json is a capture that did not finish.)
    write("meta.json", meta.as_bytes())?;
    for u in &unsupported {
        eprintln!(
            "[xhost] capture-cs: {} #{index} UNSUPPORTED: {u}",
            shader.hash
        );
    }
    Ok(format!(
        "groups {:?}{}, {} view slots ({n_buffers} buffers, {n_typed} typed, {n_textures} textures, {n_null} null), {} samplers, {} memory ranges, {} MB written, left out for the budget: {left_textures} textures ({}) and {left_picks} picked buffer entries ({}), {} notes, {} unsupported",
        groups.first().copied().unwrap_or([0; 3]),
        if groups.len() > 1 {
            format!(" and {} more records", groups.len() - 1)
        } else {
            String::new()
        },
        view_slots.len(),
        sampler_slots.len(),
        ranges.len(),
        written >> 20,
        mb(left_texture_bytes),
        mb(left_pick_bytes),
        notes.len(),
        unsupported.len()
    ))
}
