//! `XH_GPU_RT=metal`: the title's `CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled`
//! (17829ac71aab4e8d) as a hand-written Metal kernel on the host's own ray structures
//! (`rt_accel`). The kernel is `rt_distant_shadow_upsample.metal`; what it was written from is
//! `analysis/decoded/work-rt/17829ac7.md` (a difference against the sister
//! `CS_RTDistantShadowTrace32_Tiled`, `a1b20bc4-part1.md` / `-part2.md`). This file finds the
//! title's resources for it (the two tables of the program's root signature, by the offsets the
//! program itself loads them from, and the view heap the alpha test picks textures from) and
//! dispatches it in the title's place.
//!
//! The program: per tile of a tile list, one thread a 4 x 4 pixel block traces one pixel of it
//! toward the light (t355, then t356 for what the first misses), and writes the block's 2 x 2
//! half-resolution texels of u44: the traced texel blends history with the new value, the other
//! three copy the reprojected history or, where there is none, take the visibility of the most
//! depth-similar of the four neighbouring threads.
//!
//! (The binding, heap sync, refusals and statistics are copied from `rt_distant_shadow_32.rs`.)

use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice, MTLLanguageVersion, MTLLibrary, MTLMathMode, MTLResourceUsage, MTLTexture,
};

use super::draw::table;
use super::exec::Run;
use super::heaps;
use super::record::DrawCall;
use super::rt_accel;
use super::rt_common::{buffer, is_depth, is_sint, is_stencil, is_uint, texture};
use super::{Buffer, Host, Texture};

pub(super) const HASH: &str = "17829ac71aab4e8d";

const SOURCE: &str = concat!(
    include_str!("rt_common.metal"),
    include_str!("rt_distant_shadow_upsample.metal")
);

const FUNCTION: &str = "cs_rt_distant_shadow_trace_temporal_upsample4x32_tiled";

/// The kernel's group: the console's wave of 32 as 8 x 4 threads (`i = (tid.y << 3) + tid.x`, 0x3c).
pub(super) const GROUP: [u32; 3] = [8, 4, 1];

/// Counters the kernel adds to (see the kernel's `stats`).
pub(super) const STATS: usize = 16;

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

pub(super) struct Kernels {
    /// The depth view (t364) a color texture; a depth texture.
    pub(super) variants: [Pipeline; 2],
    pub(super) stats: Buffer,
}

unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

#[cfg(test)]
fn compile(host: &Host, depth_texture: bool) -> Option<Pipeline> {
    compile_source(host, SOURCE, depth_texture)
}

/// `source` (this kernel's, or a sister program's: this kernel's source with its defines) compiled.
pub(super) fn compile_source(host: &Host, source: &str, depth_texture: bool) -> Option<Pipeline> {
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
    // (The program's comparisons let NaN through in places: IEEE arithmetic, no fast math.)
    opts.setMathMode(MTLMathMode::Safe);
    // (`XH_GPU_RT_FASTMATH=1`: fast math and the text `rt_common::fast_source` makes; off: as here.)
    let (mode, source) = super::rt_common::prepare(source);
    opts.setMathMode(mode);
    let source = super::direct::kernel_source(&source);
    let source = if depth_texture {
        format!("#define DEPTH_TEXTURE 1\n{source}")
    } else {
        source.into_owned()
    };
    let lib: Retained<ProtocolObject<dyn MTLLibrary>> = match host
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&opts))
    {
        Ok(lib) => lib,
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: the distant shadow upsample kernel does not compile: {}",
                e.localizedDescription()
            );
            return None;
        }
    };
    let func = lib.newFunctionWithName(&NSString::from_str(FUNCTION))?;
    match host.device.newComputePipelineStateWithFunction_error(&func) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: no pipeline of the distant shadow upsample kernel: {}",
                e.localizedDescription()
            );
            None
        }
    }
}

fn kernels(host: &Host) -> Option<&'static Kernels> {
    static CACHE: OnceLock<Option<Kernels>> = OnceLock::new();
    kernels_of(host, &CACHE, SOURCE, STATS)
}

/// The program of `source` compiled once into `cache`, with a counters' buffer of `words` words.
pub(super) fn kernels_of(
    host: &Host,
    cache: &'static OnceLock<Option<Kernels>>,
    source: &str,
    words: usize,
) -> Option<&'static Kernels> {
    cache
        .get_or_init(|| {
            let stats = super::Shared(host.device.newBufferWithLength_options(
                words * 4,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )?);
            Some(Kernels {
                variants: [
                    compile_source(host, source, false)?,
                    compile_source(host, source, true)?,
                ],
                stats,
            })
        })
        .as_ref()
}

/// The kernel's `Args`: lengths of its buffer views (bytes, or elements for t340 and the
/// instance records), u31's DXGI format, the heap's slot count, the stencil flag.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Args {
    pub(super) b16: u32,
    pub(super) b32: u32,
    pub(super) b362: u32,
    pub(super) b31: u32,
    /// u31's DXGI format (0: structured or raw).
    pub(super) f31: u32,
    pub(super) b33: u32,
    pub(super) b13: u32,
    pub(super) b347: u32,
    pub(super) n340: u32,
    pub(super) b351: u32,
    pub(super) b17: u32,
    pub(super) b10: u32,
    pub(super) n355: u32,
    pub(super) n356: u32,
    pub(super) nheap: u32,
    /// The flags view t209 gives its value in x (a stencil view on Metal), not in y.
    pub(super) stencil_in_x: u32,
    pub(super) b18: u32,
    pub(super) pad: [u32; 3],
}

pub(crate) static DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// The DXGI format of the buffer view at `handle` (0: a structured or raw view).
fn view_format(handle: u64) -> Option<u32> {
    use crate::descriptor::View;
    match crate::descriptor::view(handle)? {
        View::Shader(_, Some(d)) | View::Unordered(_, _, Some(d)) => Some(d[0]),
        View::Shader(_, None) | View::Unordered(_, _, None) => Some(0),
        View::Placed(_, _, d) => Some(d[0]),
        _ => None,
    }
}

/// The formats `rt_common.metal`'s `load_format_x` reads as the console's typed load does.
fn typed(handle: u64) -> Option<u32> {
    let f = view_format(handle)?;
    if matches!(f, 0 | 39 | 41 | 42 | 43 | 54 | 56 | 57 | 61 | 62) {
        return Some(f);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| eprintln!("[xhost] rt-metal: distant shadows upsample: u31 is a typed view of DXGI format {f} the kernel has no load for"));
    None
}

/// The elements of `size` bytes the view at `handle` holds.
fn count(handle: u64, size: u64) -> u32 {
    heaps::buffer_range(handle).map_or(0, |(_, len)| (len / size).min(u64::from(u32::MAX)) as u32)
}

/// A program of the upsample family as the dispatch sees it: its compiled kernel, whether it
/// traces the leak plug (a third top level, t357 at T1 dword 40, bound at buffer 19), and its own
/// dispatch counter and last-call note for its report line.
pub(super) struct Variant {
    pub(super) kernels: fn(&Host) -> Option<&'static Kernels>,
    pub(super) leak_plug: bool,
    pub(super) dispatches: &'static AtomicU64,
    pub(super) last_call: &'static std::sync::Mutex<String>,
}

/// The title's dispatch of the program, run as the kernel.
pub(super) fn dispatch(run: &mut Run<'_>, record: &DrawCall<'_>) -> Result<(), &'static str> {
    dispatch_variant(
        run,
        record,
        &Variant {
            kernels,
            leak_plug: false,
            dispatches: &DISPATCHES,
            last_call: &LAST_CALL,
        },
    )
}

/// The title's dispatch of a program of the upsample family, run as its kernel.
pub(super) fn dispatch_variant(
    run: &mut Run<'_>,
    record: &DrawCall<'_>,
    variant: &Variant,
) -> Result<(), &'static str> {
    let host = run.host;
    let kernels =
        (variant.kernels)(host).ok_or("distant shadows upsample: the kernel is not there")?;
    let root = record.root();
    // T0 = user data 4 = root table 0; T1 = user data 5 = root table 1 (17829ac7.md I).
    let t0 = table(root, 0).ok_or("distant shadows upsample: no root table 0")?;
    let t1 = table(root, 1).ok_or("distant shadows upsample: no root table 1")?;
    let heap = record.state.heaps[0];
    // (A descriptor's place in the table: the offsets are the program's own, in dwords.)
    let h0 = |dword: u64| t0 + dword * 4;
    let h1 = |dword: u64| t1 + dword * 4;

    let tlas = |handle: u64,
                none: &'static str,
                unbuilt: &'static str|
     -> Result<std::sync::Arc<rt_accel::RtTlasEntry>, &'static str> {
        let va = rt_accel::tlas_va_from_handle(handle).ok_or(none)?;
        rt_accel::get_tlas(va).ok_or(unbuilt)
    };
    let t355 = tlas(
        h1(24),
        "distant shadows upsample: no address of t355 (TLAS 1)",
        "distant shadows upsample: t355 (TLAS 1) is not built yet",
    )?;
    let t356 = tlas(
        h1(8),
        "distant shadows upsample: no address of t356 (TLAS 2)",
        "distant shadows upsample: t356 (TLAS 2) is not built yet",
    )?;
    let meta355 = t355
        .instance_meta
        .clone()
        .ok_or("distant shadows upsample: t355 has no instance records")?;
    let meta356 = t356
        .instance_meta
        .clone()
        .ok_or("distant shadows upsample: t356 has no instance records")?;
    // The leak plug's top level (afeea48b.md D: T1 dword 40). Nothing is read from it after a hit.
    let t357 = if variant.leak_plug {
        Some(tlas(
            h1(40),
            "distant shadows upsample (leak plug): no address of t357 (leak-plug TLAS)",
            "distant shadows upsample (leak plug): t357 (leak-plug TLAS) is not built yet",
        )?)
    } else {
        None
    };

    macro_rules! tex {
        ($handle:expr, $what:literal) => {
            texture(run, heap, $handle)
                .ok_or(concat!("distant shadows upsample: no texture ", $what))?
        };
    }
    let t364 = tex!(h1(56), "t364 (depth)");
    let t205 = tex!(h0(416), "t205 (normal)");
    let t209 = tex!(h0(200), "t209 (flags)");
    let t204 = tex!(h0(240), "t204 (material)");
    let t363 = tex!(h1(72), "t363 (motion)");
    let t365 = tex!(h1(64), "t365 (previous depth)");
    let t366 = tex!(h1(48), "t366 (history)");
    let u44 = tex!(h1(80), "u44 (output)");
    super::rt_common::note_sun_rays(
        run,
        heap,
        "distant shadows upsample / leak plug upsample",
        h1(80),
        h1(48),
        h1(64),
    );
    let float = |t: &Texture| {
        let f = t.pixelFormat();
        !(is_uint(f) || is_sint(f) || is_depth(f))
    };
    let depth_format = t364.pixelFormat();
    if is_uint(depth_format) || is_sint(depth_format) {
        return Err("distant shadows upsample: the depth view t364 is an integer texture");
    }
    if ![&t205, &t204, &t363, &t365].into_iter().all(float) {
        return Err(
            "distant shadows upsample: a texture read as float (t205, t204, t363, t365) that is no float color texture",
        );
    }
    if !is_uint(t209.pixelFormat()) {
        return Err("distant shadows upsample: the flags view t209 is no unsigned integer texture");
    }
    if !is_uint(t366.pixelFormat()) || !is_uint(u44.pixelFormat()) {
        return Err(
            "distant shadows upsample: the history (t366) or output (u44) image is no unsigned integer texture",
        );
    }

    macro_rules! buf {
        ($handle:expr, $least:expr, $what:literal) => {
            buffer(run, $handle, $least, false)
                .ok_or(concat!("distant shadows upsample: no buffer ", $what))?
        };
    }
    let f31 = typed(h0(480)).ok_or(
        "distant shadows upsample: u31 is a typed view of a format the kernel has no load for",
    )?;
    let b_t16 = buf!(h1(32), 288, "t16 (view)");
    let b_b32 = buf!(h1(88), 16, "b32");
    let b_t362 = buf!(h1(16), 8, "t362 (tile list starts and counts)");
    let b_u31 = buf!(h0(480), 4, "u31 (tile words)");
    let b_b33 = buf!(h0(560), 256, "b33");
    let b_t13 = buf!(h0(80), 2048, "t13 (frame)");
    let b_t347 = buf!(h0(8), 68, "t347");
    let b_t340 = buf!(h0(64), 116, "t340 (materials)");
    let b_t351 = buf!(h0(168), 32, "t351 (UV rows)");
    let b_b17 = buf!(h1(112), 272, "b17");
    let b_t10 = buf!(h1(0), 340, "t10");
    let b_b18 = buf!(h1(96), 48, "b18 (light)");

    let nheap = heaps::of(host, heap)
        .ok_or("distant shadows upsample: no view heap")?
        .count();

    let args = Args {
        b16: count(h1(32), 1),
        b32: count(h1(88), 1),
        b362: count(h1(16), 1),
        b31: count(h0(480), 1),
        f31,
        b33: count(h0(560), 1),
        b13: count(h0(80), 1),
        b347: count(h0(8), 1),
        n340: count(h0(64), 116),
        b351: count(h0(168), 1),
        b17: count(h1(112), 1),
        b10: count(h1(0), 1),
        n355: t355.instance_count,
        n356: t356.instance_count,
        nheap,
        stencil_in_x: u32::from(is_stencil(t209.pixelFormat())),
        b18: count(h1(96), 1),
        pad: [0; 3],
    };

    let (encoder, call) = run.native_pass_shared(record)?;
    note_call(variant.last_call, &call);
    if call.is_empty() {
        run.end_native_pass(0);
        return Ok(());
    }
    let Some(mirror) = run.native_heap(&encoder, record) else {
        run.end_native_pass(0);
        return Err("distant shadows upsample: no view heap");
    };
    let bound = Bound {
        tlases: [&t355, &t356],
        metas: [&meta355, &meta356],
        buffers: [
            &b_t16, &b_b32, &b_t362, &b_u31, &b_b33, &b_t13, &b_t347, &b_t340, &b_t351, &b_b17,
            &b_t10, &b_b18,
        ],
        heap: &mirror.buffer,
        textures: [&t364, &t205, &t209, &t204, &t363, &t365, &t366, &u44],
        args,
    };
    encode(&encoder, kernels, &kernels.stats, &bound);
    if let Some(t357) = &t357 {
        super::rt_distant_shadow_32::encode_leak_plug(&encoder, t357);
    }
    call.dispatch(&encoder, GROUP);
    run.end_native_pass(super::exec::SCOPE_TEXTURES);
    variant.dispatches.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// How the title issued its last dispatch of the program (for the `rt-metal` line).
static LAST_CALL: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

fn note_call(slot: &std::sync::Mutex<String>, call: &super::draw::NativeCall) {
    use super::draw::NativeCall;
    let text = match call {
        NativeCall::Groups(list, threads) => {
            format!("{:?}{}", list, if *threads { " (threads)" } else { "" })
        }
        NativeCall::Indirect { commands, .. } => {
            format!("indirect, bounded on the GPU: {commands} record(s)")
        }
    };
    *slot.lock().unwrap_or_else(|e| e.into_inner()) = text;
}

/// For the `[xhost] rt-metal` line: the kernel's own counters since the start.
pub(super) fn stats_line() -> String {
    use objc2_metal::MTLBuffer as _;
    let Some(host) = super::host() else {
        return String::new();
    };
    let Some(k) = kernels(host) else {
        return "no kernel".to_owned();
    };
    // SAFETY: the buffer holds STATS words; the GPU may be adding to them (a count read a little early).
    let w: [u32; STATS] = unsafe {
        k.stats
            .contents()
            .as_ptr()
            .cast::<[u32; STATS]>()
            .read_volatile()
    };
    let last = LAST_CALL.lock().unwrap_or_else(|e| e.into_inner()).clone();
    format!(
        "last call {last}; dispatches={} with_tile={} in_view={} t1_rays={} t1_hits={} t2_rays={} t2_hits={} non_opaque_by_material={} alpha_tested={} non_opaque_accepted={} history_reset={} texels_stored={} texels_blended={} texels_history_copied={} texels_filled_from_neighbour={} texels_filled_own={} texels_history_unusable={}",
        DISPATCHES.load(Ordering::Relaxed),
        w[0],
        w[1],
        w[2],
        w[3],
        w[4],
        w[5],
        w[6],
        w[7],
        w[8],
        w[9],
        w[10],
        w[11],
        w[12],
        w[13],
        w[14],
        w[15]
    )
}

/// What the kernel is given, in the order of its arguments.
pub(super) struct Bound<'a> {
    /// t355 (TLAS 1), t356 (TLAS 2).
    pub(super) tlases: [&'a rt_accel::RtTlasEntry; 2],
    /// Their instance records.
    pub(super) metas: [&'a Buffer; 2],
    /// t16, b32, t362, u31, b33, t13, t347, t340, t351, b17, t10, b18: buffer and offset.
    pub(super) buffers: [&'a (Buffer, usize); 12],
    /// The view heap's entries (`heaps::Mirror::buffer`).
    pub(super) heap: &'a Buffer,
    /// t364, t205, t209, t204, t363, t365, t366, u44.
    pub(super) textures: [&'a Texture; 8],
    pub(super) args: Args,
}

/// Sets the kernel and everything it reads and writes on `encoder` (counters into `stats`,
/// heap resources named by `Run::native_heap`).
pub(super) fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    kernels: &Kernels,
    stats: &Buffer,
    bound: &Bound<'_>,
) {
    encoder.setComputePipelineState(
        &kernels.variants[usize::from(is_depth(bound.textures[0].pixelFormat()))],
    );
    // SAFETY: every buffer is bound at an offset inside it; the arguments are copied.
    unsafe {
        for (index, t) in bound.tlases.into_iter().enumerate() {
            encoder.setAccelerationStructure_atBufferIndex(Some(&t.accel), index);
        }
        for (index, m) in bound.metas.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(m), 0, 2 + index);
        }
        for (index, (b, offset)) in bound.buffers.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(b), *offset, 4 + index);
        }
        encoder.setBuffer_offset_atIndex(Some(bound.heap), 0, 16);
        encoder.setBytes_length_atIndex(NonNull::from(&bound.args).cast(), size_of::<Args>(), 17);
        encoder.setBuffer_offset_atIndex(Some(stats), 0, 18);
        for (index, t) in bound.textures.into_iter().enumerate() {
            encoder.setTexture_atIndex(Some(t), index);
        }
    }
    // Every structure's referenced bottom levels.
    for t in bound.tlases {
        t.use_blases(encoder);
    }
}

#[cfg(test)]
pub(super) mod tests {
    // (The test helpers are copied from rt_distant_shadow_32.rs's tests.)
    use super::*;
    use crate::metal::Shared;
    use crate::metal::buffers::Views;
    use crate::metal::rt_accel::{RtBuild, RtGeometrySpec};
    use objc2_metal::{
        MTLBuffer, MTLCommandEncoder, MTLCommandQueue, MTLOrigin, MTLPixelFormat, MTLRegion,
        MTLResourceOptions, MTLSize, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage,
    };

    /// The kernel is Metal: both variants compile and make pipelines on this machine's GPU.
    #[test]
    fn rt_distant_shadow_upsample_kernel_compiles() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        assert!(
            compile(host, false).is_some(),
            "the kernel (depth as a color texture) does not compile"
        );
        assert!(
            compile(host, true).is_some(),
            "the kernel (depth as a depth texture) does not compile"
        );
    }

    /// A 2D texture of `w` x `h` texels of `size` bytes each, texel (x, y) = `texel(x, y)`.
    pub(in crate::metal) fn tex(
        host: &Host,
        format: MTLPixelFormat,
        w: usize,
        h: usize,
        size: usize,
        texel: impl Fn(usize, usize) -> Vec<u8>,
    ) -> Texture {
        // SAFETY: a plain 2D texture.
        let d = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, w, h, false,
            )
        };
        d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        d.setStorageMode(MTLStorageMode::Shared);
        let t = host.device.newTextureWithDescriptor(&d).expect("a texture");
        let mut bytes = Vec::with_capacity(w * h * size);
        for y in 0..h {
            for x in 0..w {
                let b = texel(x, y);
                assert_eq!(b.len(), size);
                bytes.extend(b);
            }
        }
        let all = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        // SAFETY: whole rows of the texel's size.
        unsafe {
            t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                all,
                0,
                NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap(),
                size * w,
            )
        };
        Shared(t)
    }

    pub(in crate::metal) fn words(t: &Texture, w: usize, h: usize) -> Vec<u32> {
        let mut out = vec![0u32; w * h];
        let all = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        // SAFETY: an R32Uint texture of w x h.
        unsafe {
            t.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out.as_mut_ptr().cast()).unwrap(),
                w * 4,
                all,
                0,
            )
        };
        out
    }

    pub(in crate::metal) fn buf(
        host: &Host,
        bytes: usize,
        set: &[(usize, u32)],
    ) -> (Buffer, usize) {
        let b = host
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .expect("a buffer");
        // SAFETY: inside the buffer (whole words; the callers' offsets are below its length).
        unsafe {
            let p = b.contents().as_ptr().cast::<u8>();
            std::ptr::write_bytes(p, 0, bytes.max(16));
            for &(at, word) in set {
                p.add(at).cast::<u32>().write_unaligned(word);
            }
        }
        (Shared(b), 0)
    }

    /// A triangle geometry from title-like memory: float3 vertices, u32 indices.
    pub(in crate::metal) struct Mesh {
        verts: Vec<[f32; 3]>,
        indices: Vec<u32>,
        opaque: bool,
    }

    fn spec(m: &Mesh) -> RtGeometrySpec {
        RtGeometrySpec {
            kind: 0,
            flags: u32::from(m.opaque),
            transform_va: 0,
            index_format: 42,
            vertex_format: 6,
            index_count: m.indices.len() as u32,
            vertex_count: m.verts.len() as u32,
            index_va: m.indices.as_ptr() as u64,
            vertex_va: m.verts.as_ptr() as u64,
            vertex_stride: 12,
        }
    }

    /// A square in the plane z, wound the way the program's back-face culling keeps for rays
    /// going -z (as the sister's test established).
    pub(in crate::metal) fn square(x0: f32, x1: f32, y0: f32, y1: f32, z: f32) -> Mesh {
        let verts = vec![[x0, y0, z], [x0, y1, z], [x1, y1, z], [x1, y0, z]]; // BL, TL, TR, BR
        Mesh {
            verts,
            indices: vec![0, 3, 2, 0, 2, 1],
            opaque: true,
        }
    }

    /// An identity instance: InstanceID `id`, mask `mask`, contribution `contrib`, flags 0.
    pub(in crate::metal) fn instance(id: u32, mask: u32, contrib: u32, blas: u64) -> [u8; 64] {
        let mut inst = [0u8; 64];
        for (i, f) in [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.]
            .iter()
            .enumerate()
        {
            inst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        inst[48..52].copy_from_slice(&(id | mask << 24).to_le_bytes());
        inst[52..56].copy_from_slice(&contrib.to_le_bytes());
        inst[56..64].copy_from_slice(&blas.to_le_bytes());
        inst
    }

    pub(in crate::metal) fn blas_build(va: u64, meshes: &[Mesh]) -> RtBuild {
        RtBuild {
            dest_va: va,
            source_va: 0,
            kind: 1,
            flags: 0,
            num_descs: meshes.len() as u32,
            descs_layout: 0,
            instance_descs_va: 0,
            instance_ptrs: Vec::new(),
            geometries: meshes.iter().map(spec).collect(),
            postbuild: Vec::new(),
        }
    }

    pub(in crate::metal) fn tlas_build(va: u64, instances: &[[u8; 64]]) -> RtBuild {
        RtBuild {
            dest_va: va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: instances.len() as u32,
            descs_layout: 0,
            instance_descs_va: instances.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        }
    }

    /// The scene's raw depth, constant over each half-resolution texel (so no reference-pixel
    /// switch anywhere), by half-res texel (hx, hy). vs = t16 dw2 / ((dw3 + 1) - d) = 1 / (1 - d):
    /// 0.5 -> 2, 0.75 -> 4, 0.875 -> 8, 0.9 -> ~10, 0.9375 -> 16.
    fn depth(x: usize, y: usize) -> f32 {
        match (x / 2, y / 2) {
            (0, 0) => 0.5,
            (0, 1) | (0, 2) => 0.875,
            (1, 1) | (0, 3) | (2, 2) | (2, 3) | (3, 3) => 0.9375,
            (1, 2) => 0.9,
            _ => 0.75,
        }
    }

    /// One 16 x 16 tile (tile word x 0, y 0, bit 18 = traced), ONE group: tile list k = 0 holds
    /// base 0, count 1, so group 0's entries are 0 (lanes 0-15) and 1 (lanes 16-31, refused by
    /// the count check 0x98: they write nothing). Every value worked out from 17829ac7.md:
    ///
    /// A: lane i's block origin (bx, by) = (4 (i&1) + 8 ((i>>3)&1), 4 ((i>>1)&1) + 8 ((i>>2)&1)).
    /// Quad 0 = lanes 0 (0,0), 1 (4,0), 2 (0,4), 3 (4,4). b33 dw55 = 0: traced pixel = block
    /// origin, traced texel (s80, s79) = (0, 0) of each block.
    /// View (t16): W = H = 16, dw2 = 1, dw3 = 0, rows dw4 = 16, dw6 = 15, dw8 = -16, dw9 = 15,
    /// dw12 = 1, dw1 = 1: the view ray at pixel (x, y) is (2x, 2y, 1), P = vs (2x, 2y, 1).
    /// Own vs of the traced texels (`depth`): lane 0: 2, lane 1: 4, lane 2: 8, lane 3: 16; all
    /// other lanes 4. Traced P: lane 0 (0,0,2), lane 1 (32,0,4), lane 2 (0,64,8), lane 3
    /// (128,128,16), others (8bx, 8by, 4) with bx or by >= 8.
    /// Light L = (0,0,-1), b33 dw52 = 0: tmin1 = 2.5e-5, O = P + (0,0,~4096), the ray runs down.
    /// TLAS 1: instance 0 (mask 0x80, opaque) square x 30..34, y -2..2 at z 100: lane 1 only
    /// (t ~ 4000): vis 0; instance 1 (mask 0x40, excluded by 0xA0) over lane 3 at z 100: no hit.
    /// TLAS 2: one square far away (x 1000..1004): every lane missing traversal 1 misses it.
    /// No material has dw2 == t13 dw452: flg 0 everywhere. vis: lane 1 0, all other lanes 1.
    /// F: b17 dw64 = 0, dw65 = 100: cap = trunc(12 * avs / 100 + 4) = 4 (avs 2, 4, 8), 5 (avs 16).
    /// G: t209 = 0 (no st3, no sign flip). The normal t205 (0, 8, 128) decodes to ~(2.4e-4,
    /// 2.4e-4, 1): dn = 2x Nx + 2y Ny + Nz ~ 1.00..1.012, g^2 < 2e-4, thrD ~ 0.025, tol ~ 1.
    /// History: no motion; previous view rows (b33 dw0-10) = the current ones, no camera delta,
    /// t10 dw68-70 = 0, t365 = vs of the pixel: every distance ~ 0 < lim (= tol 48 vs / 16).
    /// The reference pixel of texel (tx, ty) is its own (qx, qy) (even), so the half-res gather
    /// sits exactly on texel (qx/2, qy/2): weight w = 1, the others 0.
    /// `history`: t366 = (9 << 8) | 128 (valid: count 9, byte 128) or 0 (count 0: every ok_k = 0,
    /// sum 0 <= 1e-4: history unusable everywhere).
    fn run_tile(history: bool) -> (Vec<u32>, Vec<u32>) {
        let host = crate::metal::test_host().expect("a Metal device");
        let kernels = kernels(host).expect("the kernel");

        let blas_a = [square(30.0, 34.0, -2.0, 2.0, 100.0)];
        let blas_b = [square(126.0, 130.0, 126.0, 130.0, 100.0)];
        let blas_f = [square(1000.0, 1004.0, 1000.0, 1004.0, 50.0)];

        let mut mem: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; 65536]).collect();
        let va: Vec<u64> = mem.iter_mut().map(|m| m.as_mut_ptr() as u64).collect();
        let (va_a, va_b, va_f, va_1, va_2) = (va[0], va[1], va[2], va[3], va[4]);
        let inst1 = [instance(1, 0x80, 0, va_a), instance(2, 0x40, 0, va_b)];
        let inst2 = [instance(3, 0x80, 0, va_f)];
        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        for b in [
            blas_build(va_a, &blas_a),
            blas_build(va_b, &blas_b),
            blas_build(va_f, &blas_f),
        ] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        for b in [tlas_build(va_1, &inst1), tlas_build(va_2, &inst2)] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        let t355 = rt_accel::get_tlas(va_1).unwrap();
        let t356 = rt_accel::get_tlas(va_2).unwrap();
        let (meta355, meta356) = (
            t355.instance_meta.clone().unwrap(),
            t356.instance_meta.clone().unwrap(),
        );

        let f = |x: f32| x.to_bits();
        let t364 = tex(host, MTLPixelFormat::R32Float, 16, 16, 4, |x, y| {
            depth(x, y).to_le_bytes().to_vec()
        });
        let t205 = tex(host, MTLPixelFormat::RGBA8Unorm, 16, 16, 4, |_, _| {
            vec![0, 0x00, 0x08, 0x80]
        });
        let t209 = tex(host, MTLPixelFormat::RG8Uint, 16, 16, 2, |_, _| vec![0, 0]);
        let t204 = tex(host, MTLPixelFormat::RGBA8Unorm, 16, 16, 4, |_, _| {
            vec![0, 0, 0, 0]
        });
        let t363 = tex(host, MTLPixelFormat::RG16Float, 16, 16, 4, |_, _| {
            vec![0, 0, 0, 0]
        });
        let t365 = tex(host, MTLPixelFormat::R32Float, 16, 16, 4, |x, y| {
            (1.0f32 / (1.0 - depth(x, y))).to_le_bytes().to_vec()
        });
        let word = if history { 9u32 << 8 | 128 } else { 0 };
        let t366 = tex(host, MTLPixelFormat::R32Uint, 8, 8, 4, |_, _| {
            word.to_le_bytes().to_vec()
        });
        // (The output starts as 7: a texel the kernel does not write keeps it.)
        let u44 = tex(host, MTLPixelFormat::R32Uint, 8, 8, 4, |_, _| {
            7u32.to_le_bytes().to_vec()
        });

        let t16 = buf(
            host,
            288,
            &[
                (0x04, f(1.0)),
                (0x08, f(1.0)),
                (0x0c, f(0.0)),
                (0x10, f(16.0)),
                (0x18, f(15.0)),
                (0x20, f(-16.0)),
                (0x24, f(15.0)),
                (0x30, f(1.0)),
                (0x44, f(16.0)),
                (0x48, f(16.0)),
                (0x4c, f(0.0625)),
                (0x50, f(0.0625)),
            ],
        );
        let b32 = buf(host, 16, &[(0, 0)]);
        let t362 = buf(host, 16, &[(0, 0), (4, 1)]);
        let u31 = buf(host, 16, &[(0, 1 << 18)]);
        let b33 = buf(
            host,
            256,
            &[
                (0x00, f(16.0)),
                (0x08, f(15.0)),
                (0x14, f(-16.0)),
                (0x18, f(15.0)),
                (0x28, f(1.0)),
                (0xd0, f(0.0)),
                (0xd4, 0),
                (0xdc, 0),
            ],
        );
        let t13 = buf(host, 2048, &[(0x5f0, 0), (0x710, 0xdead)]);
        let t347 = buf(host, 68, &[]);
        let t340 = buf(host, 116 * 16, &[]);
        let t351 = buf(host, 128, &[]);
        let b17 = buf(host, 512, &[(0x100, f(0.0)), (0x104, f(100.0))]);
        let t10 = buf(host, 340, &[]);
        let b18 = buf(host, 48, &[(0x08, f(0.0)), (0x18, f(0.0)), (0x28, f(-1.0))]);
        // An empty heap (nheap 0: the alpha path never samples).
        let heap = Shared(
            host.device
                .newBufferWithLength_options(48, MTLResourceOptions::StorageModeShared)
                .expect("a buffer"),
        );
        // The test's own counters (tests may run side by side).
        let (stats, _) = buf(host, STATS * 4, &[]);

        let args = Args {
            b16: 288,
            b32: 16,
            b362: 16,
            b31: 16,
            f31: 0,
            b33: 256,
            b13: 2048,
            b347: 68,
            n340: 16,
            b351: 128,
            b17: 512,
            b10: 340,
            n355: 2,
            n356: 1,
            nheap: 0,
            stencil_in_x: 0,
            b18: 48,
            pad: [0; 3],
        };
        let bound = Bound {
            tlases: [&t355, &t356],
            metas: [&meta355, &meta356],
            buffers: [
                &t16, &b32, &t362, &u31, &b33, &t13, &t347, &t340, &t351, &b17, &t10, &b18,
            ],
            heap: &heap,
            textures: [&t364, &t205, &t209, &t204, &t363, &t365, &t366, &u44],
            args,
        };
        let encoder = cmd.computeCommandEncoder().unwrap();
        encode(&encoder, kernels, &stats, &bound);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: GROUP[0] as usize,
                height: GROUP[1] as usize,
                depth: 1,
            },
        );
        encoder.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), objc2_metal::MTLCommandBufferStatus::Completed);
        // SAFETY: the counters' buffer holds STATS words.
        let counted: [u32; STATS] = unsafe {
            stats
                .contents()
                .as_ptr()
                .cast::<[u32; STATS]>()
                .read_volatile()
        };
        for v in [va_a, va_b, va_f, va_1, va_2] {
            rt_accel::mapping_replaced(v as usize, 64);
        }
        drop((blas_a, blas_b, blas_f, mem));
        (words(&u44, 8, 8), counted.to_vec())
    }

    fn check(texels: &[u32], want: impl Fn(usize, usize) -> u32) -> Vec<String> {
        let mut failures = Vec::new();
        for hy in 0..8 {
            for hx in 0..8 {
                let w = want(hx, hy);
                if texels[hy * 8 + hx] != w {
                    failures.push(format!(
                        "u44 ({hx}, {hy}) = {:#x}, want {w:#x}",
                        texels[hy * 8 + hx]
                    ));
                }
            }
        }
        failures
    }

    /// History unusable everywhere (t366 count 0). Traced texels ("traced texel, history bad"):
    /// vis, count cnt = 1: lit (1 << 8) | 255 = 0x1ff, lane 1 (1 << 8) | 0 = 0x100.
    /// The other texels: the spatial fill (bad, not blended, cap != 0), e_k = 1 - |svsR| / |svs_k|
    /// over own, X = i^1, D = i^3, Y = i^2 in that order, strict <:
    ///   lane 0 (own 2 v1; X lane 1 4 v0; Y lane 2 8 v1; D lane 3 16 v1):
    ///     (1,0) svsR 4: eO -1, eX 0 -> X: vis 0, m 0 < thrD -> count 1: 0x100;
    ///     (0,1) svsR 8: eO -3, eX -1 (X), eD 0.5 (D), eY 0 (Y): vis 1: 0x1ff;
    ///     (1,1) svsR 16: eO -7, eX -3 (X: 0), eD 0 (D: 1), eY -1: vis 1: 0x1ff.
    ///   lane 1 (own 4 v0): its texels are all vs 4: eO 0, own: 0x100.
    ///   lane 2 (own 8 v1; X lane 3 16 v1; Y lane 0 2 v1; D lane 1 4 v0), half-res (0..1, 2..3):
    ///     (1,0) svsR ~10: eO -0.25, eX 0.375, eD -1.5, eY -4: own, vis 1, m 0.25 >= thrD ->
    ///       count sat(10 / 512) = 0.0195, trunc(0.52) = 0: 0x0ff;
    ///     (0,1) svsR 16: eO -1, eX 0 (X: 1): 0x1ff;
    ///     (1,1) svsR 4: eO 0.5, eX 0.75, eD 0 (D: 0), eY -1: 0x100.
    ///   lane 3 (own 16 v1; X lane 2 8 v1; Y lane 1 4 v0; D lane 0 2 v1), half-res (2..3, 2..3):
    ///     (1,0) svsR 4: eO 0.75, eX 0.5 (X: 1), eD -1, eY 0 (Y: 0): 0x100;
    ///     (0,1), (1,1) svsR 16: own: 0x1ff.
    ///   every other lane: all vs 4, own, vis 1: 0x1ff.
    /// Counters: 16 with a tile, 16 in view, 16 traversal-1 rays, 1 hit, 15 traversal-2 rays, no
    /// hit, no non-opaque candidate, no reset, 64 texels stored, none blended or copied, 6 filled
    /// from a neighbour (lane 0: 3, lane 2: 2, lane 3: 1), 42 filled keeping their own, 64 with
    /// unusable history.
    #[test]
    fn rt_distant_shadow_upsample_fill_from_quad_without_history() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let (texels, counted) = run_tile(false);
        let mut failures = check(&texels, |hx, hy| match (hx, hy) {
            (1, 0) | (2..=3, 0..=1) | (1, 3) | (3, 2) => 0x100,
            (1, 2) => 0x0ff,
            _ => 0x1ff,
        });
        let want_counts = [16, 16, 16, 1, 15, 0, 0, 0, 0, 0, 64, 0, 0, 6, 42, 64];
        if counted != want_counts {
            failures.push(format!("counters {counted:?}, want {want_counts:?}"));
        }
        for line in &failures {
            println!("rt_distant_shadow_upsample: {line}");
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// History valid everywhere (count 9, byte 128: hv = (128 * 0.003921569)^2 = 0.25196466, n = 9).
    /// Traced texels blend: c = min(n + 1, cap) = min(10, cap); vis' = hv + (vis - hv) / c:
    ///   cap 4, vis 1: 0.43897349, sqrt 0.66255, 255 s + 0.5 = 169.45 -> (4 << 8) | 169 = 0x4a9;
    ///   cap 4, vis 0 (lane 1, half-res (2,0)): 0.18897349, sqrt 0.43471, 111.35 -> 0x46f;
    ///   cap 5, vis 1 (lane 3, avs 16, half-res (2,2)): 0.40157172, sqrt 0.63370, 162.09 -> 0x5a2.
    /// The other texels copy the history: vis hv (sqrt 0.50196, 128.50 -> 128), count n = 9 (no
    /// + 1, no cap): (9 << 8) | 128 = 0x980.
    /// Counters as without history except: 16 blended, 48 copied, no fill, none unusable.
    #[test]
    fn rt_distant_shadow_upsample_traced_blends_others_copy_history() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let (texels, counted) = run_tile(true);
        let mut failures = check(&texels, |hx, hy| match (hx % 2, hy % 2, hx, hy) {
            (0, 0, 2, 0) => 0x46f,
            (0, 0, 2, 2) => 0x5a2,
            (0, 0, _, _) => 0x4a9,
            _ => 0x980,
        });
        let want_counts = [16, 16, 16, 1, 15, 0, 0, 0, 0, 0, 64, 16, 48, 0, 0, 0];
        if counted != want_counts {
            failures.push(format!("counters {counted:?}, want {want_counts:?}"));
        }
        for line in &failures {
            println!("rt_distant_shadow_upsample: {line}");
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
