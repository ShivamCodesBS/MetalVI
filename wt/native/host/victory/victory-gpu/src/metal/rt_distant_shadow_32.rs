//! `XH_GPU_RT=metal`: the title's `CS_RTDistantShadowTrace32_Tiled` (a1b20bc47e3c9597) as a
//! hand-written Metal kernel on the host's own ray structures (`rt_accel`). The kernel is
//! `rt_distant_shadow_32.metal`; what it was written from is
//! `analysis/decoded/work-rt/a1b20bc4-part1.md` and `-part2.md`. This file finds the title's
//! resources for it (the two tables of the program's root signature, by the offsets the program
//! itself loads them from, and the view heap the alpha test picks textures from) and dispatches
//! it in the title's place.
//!
//! The program shadows the sun for distant geometry: per tile of a tile list, one thread a 2 x 2
//! quad traces one pixel of the quad toward the light on two top levels (t355, then t356 for
//! what the first misses, the second's hits fading in with the distance), possibly the quad's
//! opposite pixel too (when the wave's results differ), blends the result with the reprojected
//! history and stores visibility and history count packed in one half-resolution texel (u44).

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

pub(super) const HASH: &str = "a1b20bc47e3c9597";

const SOURCE: &str = concat!(
    include_str!("rt_common.metal"),
    include_str!("rt_distant_shadow_32.metal")
);

/// The kernel's group: the console's wave of 32 as 8 x 4 threads (part 1 A).
pub(super) const GROUP: [u32; 3] = [8, 4, 1];

/// Counters the kernel adds to (see the kernel's `stats`).
pub(super) const STATS: usize = 16;

/// One program of the family compiled: its two pipelines and its own counters.
pub(super) struct Kernels {
    /// The depth view (t364) a color texture; a depth texture.
    pub(super) variants: [Retained<ProtocolObject<dyn MTLComputePipelineState>>; 2],
    pub(super) stats: Buffer,
}

unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

#[cfg(test)]
fn compile(
    host: &Host,
    depth_texture: bool,
) -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    compile_source(host, SOURCE, depth_texture)
}

/// `source` (this kernel's, or a sister program's: this kernel's source with its defines) compiled.
pub(super) fn compile_source(
    host: &Host,
    source: &str,
    depth_texture: bool,
) -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
    // (The program's comparisons let NaN through in places (part 1 B): IEEE arithmetic, no fast math.)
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
                "[xhost] rt-metal: the distant shadow kernel does not compile: {}",
                e.localizedDescription()
            );
            return None;
        }
    };
    let func =
        lib.newFunctionWithName(&NSString::from_str("cs_rt_distant_shadow_trace32_tiled"))?;
    match host.device.newComputePipelineStateWithFunction_error(&func) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: no pipeline of the distant shadow kernel: {}",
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
    SAID.call_once(|| eprintln!("[xhost] rt-metal: distant shadows: u31 is a typed view of DXGI format {f} the kernel has no load for"));
    None
}

/// The elements of `size` bytes the view at `handle` holds.
fn count(handle: u64, size: u64) -> u32 {
    heaps::buffer_range(handle).map_or(0, |(_, len)| (len / size).min(u64::from(u32::MAX)) as u32)
}

/// A program of the family as the dispatch sees it: its compiled kernel, whether it traces the
/// leak plug (a third top level, t357 at T1 dword 40, bound at buffer 19), and its own dispatch
/// counter and last-call note for its report line.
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

/// The title's dispatch of a program of the family, run as its kernel.
pub(super) fn dispatch_variant(
    run: &mut Run<'_>,
    record: &DrawCall<'_>,
    variant: &Variant,
) -> Result<(), &'static str> {
    let host = run.host;
    let kernels = (variant.kernels)(host).ok_or("distant shadows: the kernel is not there")?;
    let root = record.root();
    // T0 = user data 4 = root table 0; T1 = user data 5 = root table 1 (part 1 A, G).
    let t0 = table(root, 0).ok_or("distant shadows: no root table 0")?;
    let t1 = table(root, 1).ok_or("distant shadows: no root table 1")?;
    let heap = record.state.heaps[0];
    // (A descriptor is 8 dwords of the table: the offsets are the program's own, in dwords.)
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
        "distant shadows: no address of t355 (TLAS 1)",
        "distant shadows: t355 (TLAS 1) is not built yet",
    )?;
    let t356 = tlas(
        h1(8),
        "distant shadows: no address of t356 (TLAS 2)",
        "distant shadows: t356 (TLAS 2) is not built yet",
    )?;
    let meta355 = t355
        .instance_meta
        .clone()
        .ok_or("distant shadows: t355 has no instance records")?;
    let meta356 = t356
        .instance_meta
        .clone()
        .ok_or("distant shadows: t356 has no instance records")?;
    // The leak plug's top level (e8c96235 LP.1: T1 dword 40). Nothing is read from it after a hit.
    let t357 = if variant.leak_plug {
        Some(tlas(
            h1(40),
            "distant shadows (leak plug): no address of t357 (leak-plug TLAS)",
            "distant shadows (leak plug): t357 (leak-plug TLAS) is not built yet",
        )?)
    } else {
        None
    };

    macro_rules! tex {
        ($handle:expr, $what:literal) => {
            texture(run, heap, $handle).ok_or(concat!("distant shadows: no texture ", $what))?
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
        "distant shadows 32 / leak plug",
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
        return Err("distant shadows: the depth view t364 is an integer texture");
    }
    if ![&t205, &t204, &t363, &t365].into_iter().all(float) {
        return Err(
            "distant shadows: a texture read as float (t205, t204, t363, t365) that is no float color texture",
        );
    }
    if !is_uint(t209.pixelFormat()) {
        return Err("distant shadows: the flags view t209 is no unsigned integer texture");
    }
    if !is_uint(t366.pixelFormat()) || !is_uint(u44.pixelFormat()) {
        return Err(
            "distant shadows: the history (t366) or output (u44) image is no unsigned integer texture",
        );
    }

    macro_rules! buf {
        ($handle:expr, $least:expr, $what:literal) => {
            buffer(run, $handle, $least, false)
                .ok_or(concat!("distant shadows: no buffer ", $what))?
        };
    }
    let f31 = typed(h0(480))
        .ok_or("distant shadows: u31 is a typed view of a format the kernel has no load for")?;
    let b_t16 = buf!(h1(32), 288, "t16 (view)");
    let b_b32 = buf!(h1(88), 16, "b32");
    let b_t362 = buf!(h1(16), 8, "t362 (tile list starts)");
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
        .ok_or("distant shadows: no view heap")?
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
        return Err("distant shadows: no view heap");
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
    encode(&encoder, kernels, &bound);
    if let Some(t357) = &t357 {
        encode_leak_plug(&encoder, t357);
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
        "last call {last}; dispatches={} in_view={} sky={} t1_rays={} t1_hits={} t2_rays={} t2_hits={} second_pass_groups={} t3_rays={} t3_hits={} t4_rays={} t4_hits={} non_opaque_by_material={} alpha_tested={} non_opaque_accepted={} history_reset={} history_blended={}",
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

/// The leak-plug programs' third top level (t357) at buffer 19, its bottom levels named to the
/// encoder as the other two's are (after `encode`).
pub(super) fn encode_leak_plug(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    t357: &rt_accel::RtTlasEntry,
) {
    // SAFETY: an acceleration structure argument at a buffer index the kernel declares.
    unsafe { encoder.setAccelerationStructure_atBufferIndex(Some(&t357.accel), 19) };
    t357.use_blases(encoder);
}

/// Sets the kernel and everything it reads and writes on `encoder` (the heap's resources are
/// named by `Run::native_heap`).
pub(super) fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    kernels: &Kernels,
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
        encoder.setBuffer_offset_atIndex(Some(&kernels.stats), 0, 18);
        for (index, t) in bound.textures.into_iter().enumerate() {
            encoder.setTexture_atIndex(Some(t), index);
        }
    }
    for t in bound.tlases {
        t.use_blases(encoder);
    }
}

#[cfg(test)]
pub(super) mod tests {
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
    fn rt_distant_shadow_32_kernel_compiles() {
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

    /// A square in the plane z (x from x0 to x1, y from y0 to y1) as two triangles. `facing_down`:
    /// the winding the program's culling keeps for rays going -z (as `rt_screen_probes`'s test
    /// established, from `rt_shadow_rays`'s proof for +z: (BL, BR, TR), (BL, TR, TL)); else the
    /// other winding, which back-face culling drops for such rays.
    pub(in crate::metal) fn square(
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
        z: f32,
        facing_down: bool,
        opaque: bool,
    ) -> Mesh {
        let verts = vec![[x0, y0, z], [x0, y1, z], [x1, y1, z], [x1, y0, z]]; // BL, TL, TR, BR
        let indices = if facing_down {
            vec![0, 3, 2, 0, 2, 1]
        } else {
            vec![0, 1, 2, 0, 2, 3]
        };
        Mesh {
            verts,
            indices,
            opaque,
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

    /// One 16 x 16 tile (tile word: x 0, y 0, bit 18 = traced), two groups (group 0: rows 0-7,
    /// group 1: rows 8-15), every value worked out from the decode (part 1, part 2):
    ///
    /// View (t16): W = H = 16, 1/W = 1/H = 1/16; depth A (dw2) 1, depth B (dw3) 0; rows
    /// dw4 = 16, dw6 = 15, dw8 = -16, dw9 = 15, dw12 = 1 (the others 0), dw1 = 1. Depth 0.5
    /// everywhere (the sky quad below: 0): vs = 1 / ((0 + 1) - 0.5) = 2. ndc x = (2x + 1) / 16 - 1,
    /// ndc y = 1 - (2y + 1) / 16 (exact), so the view ray is (16 ndcX + 15, -16 ndcY + 15, 1) =
    /// (2x, 2y, 1) and P = (4x, 4y, 2) exactly. Flags t209 = 0 (no sign flip), material 0 (no flip).
    /// Light (b18 dw2, 6, 10) L = (0, 0, -1); b33 dw52 = 0: b8 = 0, bias h = 0.5e-4, t-min 1 =
    /// 2.5e-5, origin O = P + 2.5e-5 N2 + (0, 0, 4096) (z rounds to 4098), the ray runs down.
    /// |L.N2| ~ 1, s = sat((2 - 140) / 60) = 0: t-min 2 = 2.5e-5 + ~0.2 + 8.5 ~ 8.7.
    ///
    /// Pixel choice (B): frame 0, b33 dw55 = 0, kk = (py0 >> 3) + (px0 >> 3) = group + (lx >> 2).
    /// kk 0: (ex, ey); kk 1: (ex + 1, ey + 1); kk 2: (ex, ey + 1). Equal depths: no switch.
    /// Group 0: lx 0-3 take (2lx, 2ly) -> P = (8lx, 8ly); lx 4-7 take (2lx + 1, 2ly + 1) ->
    /// P = (8lx + 4, 8ly + 4). Group 1: lx 0-3 take (2lx + 1, 9 + 2ly) -> P = (8lx + 4, 36 + 8ly);
    /// lx 4-7 take (2lx, 9 + 2ly) -> P = (8lx, 36 + 8ly). The opposite pixel (x ^ 1, y ^ 1):
    /// group 0 lx 0-3 (8lx + 4, 8ly + 4), lx 4-7 (8lx, 8ly); group 1 lx 0-3 (8lx, 32 + 8ly).
    ///
    /// TLAS 1 (t355), all squares at y from -2 to 30 (group 0's rows only) unless said:
    ///   instance 0 (mask 0x80, opaque BLAS O): x 6..10 at z 10 kept (group 0 lx 1: hit, t = 4088);
    ///     x -2..2, y 30..62 at z 10 kept (group 1's OPPOSITE pixels of lx 0: P.x = 0);
    ///     x 58..62 wound the culled way (group 0 lx 7: culled, no hit).
    ///   instance 1 (mask 0x20: the mask's other bit; contribution 10, non-opaque BLAS N) at z 20:
    ///     geometry 0 x 14..18 (lx 2), material 10: alpha-tested, threshold 0.25, sample .y 0.5:
    ///       accepted -> hit; geometry 1 x 22..26 (lx 3), material 11, threshold 0.75: rejected;
    ///     geometry 2 x 34..38 (lx 4), material 12: dw1 bit 5 clear, dw0 & 7 == 3: accepted;
    ///     geometry 3 x 42..46 (lx 5), material 13: dw0 & 7 = 4: rejected.
    ///     (Alpha: InstanceID 2 -> t347[bfe(id, 10, 13) = 0]: texture slot dw12 = 1, dw15 = 0 ->
    ///     t351[0 + (2 & 0x3ff)] = UV rows (0, 0, 0, 0.5), (0, 0, 0, 0.5): uv = (0.5, 0.5).)
    ///   instance 2 (mask 0x40: excluded by 0xA0, opaque) x 50..54 at z 30 (lx 6: no hit).
    /// No material has dw2 == t13 dw452 (0xdead): every flag is 0.
    /// TLAS 2 (t356): instance 0 (mask 0x80, opaque) x -2..2, y -3..2 at z 170: only group 0's
    ///   (lx 0, ly 0) pixel P = (0, 0) (traversal 1 missed it), t ~ 3928 in [8.7, 4087.3).
    ///   Its hit point H = (0, 0, 170): vis = sat((170 - 200) * -0.016666668) = 0.5.
    ///
    /// First pass, group 0: lx 0: ly 0 -> 0.5, ly 1-3 -> 1; lx 1, 2, 4 -> 0; lx 3, 5, 6, 7 -> 1.
    /// The visibilities differ, no flag, b33 dw53 = 0 (v13 = 0), b33 dw57 bit 4 set: the second
    /// pass runs; no opposite pixel of group 0 is under anything: vis2 = 1, flags 0 (v13 stays 0).
    /// Averages: (lx 0, ly 0) 0.75; lx 1, 2, 4: 0.5; the rest 1.
    /// Group 1: thread (0, 0)'s quad (0..1, 8..9) has depth 0: a sky quad, u44 (0, 4) = 0, out of
    /// the decision. Every other first pixel is lit (1): all equal, no second pass (else lx 0,
    /// ly 1-3 would average with their shadowed opposite pixels to 0.5): 1.
    ///
    /// History (N), v14 = 0: no motion (t363 0), previous view rays (b33 dw0-10) = the current
    /// ones (dw0 = 16, dw2 = 15, dw5 = -16, dw6 = 15, dw10 = 1), no camera delta, t10 dw68-70 = 0,
    /// previous depth t365 = 2 = |svs|: every distance is 0 (< lim, lim > 0 as t16 dw1 = 1). The
    /// reference pixel is (ex, ey) (equal depths); its half-res position hx = W/2 * pu - 0.25 =
    /// xR / 2 is whole: fx = fy = 0, weight w (u0, v0) = 1, the others 0. History t366 =
    /// 3 << 8 | 128: n = 3 + 1 = 4, cap = trunc(12 * sat((2 - 0) / (100 - 0)) + 4) = 4 (b17 dw64 =
    /// 0, dw65 = 100): count 4; hv = (128 * 0.003921569)^2 = 0.25196466; vis = hv + (vis - hv) / 4.
    /// Stored (4 << 8) | trunc(255 sqrt(vis) + 0.5):
    ///   vis 1    -> 0.43897349, sqrt 0.66255075, 169.45 -> 169: 0x4a9
    ///   vis 0.5  -> 0.31397349, sqrt 0.56033337, 143.39 -> 143: 0x48f
    ///   vis 0.75 -> 0.37647349, sqrt 0.61357433, 156.96 -> 156: 0x49c
    /// With b33 dw53 = 1 instead (`reset`): v13 = -1 in both groups, count 0 (no history), group 0
    /// still takes the second pass (its visibilities differ): stored trunc(255 sqrt(vis) + 0.5):
    ///   1 -> 255.5 -> 255; 0.5 -> 180.81 -> 180; 0.75 -> 221.34 -> 221.
    fn run_tile(reset: bool) -> (Vec<u32>, Vec<u32>) {
        let host = crate::metal::test_host().expect("a Metal device");
        let kernels = kernels(host).expect("the kernel");

        let blas_o = [
            square(6.0, 10.0, -2.0, 30.0, 10.0, true, true),
            square(-2.0, 2.0, 30.0, 62.0, 10.0, true, true),
            square(58.0, 62.0, -2.0, 30.0, 10.0, false, true),
        ];
        let blas_n = [
            square(14.0, 18.0, -2.0, 30.0, 20.0, true, false),
            square(22.0, 26.0, -2.0, 30.0, 20.0, true, false),
            square(34.0, 38.0, -2.0, 30.0, 20.0, true, false),
            square(42.0, 46.0, -2.0, 30.0, 20.0, true, false),
        ];
        let blas_m = [square(50.0, 54.0, -2.0, 30.0, 30.0, true, true)];
        let blas_f = [square(-2.0, 2.0, -3.0, 2.0, 170.0, true, true)];

        let mut mem: Vec<Vec<u8>> = (0..6).map(|_| vec![0u8; 65536]).collect();
        let va: Vec<u64> = mem.iter_mut().map(|m| m.as_mut_ptr() as u64).collect();
        let (va_o, va_n, va_m, va_f, va_1, va_2) = (va[0], va[1], va[2], va[3], va[4], va[5]);
        let inst1 = [
            instance(1, 0x80, 0, va_o),
            instance(2, 0x20, 10, va_n),
            instance(3, 0x40, 0, va_m),
        ];
        let inst2 = [instance(4, 0x80, 0, va_f)];
        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        for b in [
            blas_build(va_o, &blas_o),
            blas_build(va_n, &blas_n),
            blas_build(va_m, &blas_m),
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
        let sky = |x: usize, y: usize| x < 2 && (8..10).contains(&y);
        let t364 = tex(host, MTLPixelFormat::R32Float, 16, 16, 4, |x, y| {
            (if sky(x, y) { 0.0f32 } else { 0.5 })
                .to_le_bytes()
                .to_vec()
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
        let t365 = tex(host, MTLPixelFormat::R32Float, 16, 16, 4, |_, _| {
            2.0f32.to_le_bytes().to_vec()
        });
        let t366 = tex(host, MTLPixelFormat::R32Uint, 8, 8, 4, |_, _| {
            (3u32 << 8 | 128).to_le_bytes().to_vec()
        });
        // (The output starts as 7: a texel the kernel does not write keeps it.)
        let u44 = tex(host, MTLPixelFormat::R32Uint, 8, 8, 4, |_, _| {
            7u32.to_le_bytes().to_vec()
        });
        // The alpha texture: one texel, .y = 0.5 (half 0x3800).
        let alpha = tex(host, MTLPixelFormat::RGBA16Float, 1, 1, 8, |_, _| {
            vec![0, 0, 0x00, 0x38, 0, 0, 0, 0]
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
        let t362 = buf(host, 16, &[(0, 0)]);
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
                (0xd4, u32::from(reset)),
                (0xdc, 0),
                (0xe4, 16),
            ],
        );
        let t13 = buf(host, 2048, &[(0x5f0, 0), (0x710, 0xdead)]);
        let t347 = buf(host, 68, &[(48, 1), (60, 0)]);
        let t340 = buf(
            host,
            116 * 16,
            &[
                (116 * 10 + 4, 32),
                (116 * 10 + 84, f(0.25)),
                (116 * 11 + 4, 32),
                (116 * 11 + 84, f(0.75)),
                (116 * 12, 3),
                (116 * 13, 4),
            ],
        );
        let t351 = buf(host, 32 * 4, &[(64 + 12, f(0.5)), (64 + 28, f(0.5))]);
        let b17 = buf(host, 512, &[(0x100, f(0.0)), (0x104, f(100.0))]);
        let t10 = buf(host, 340, &[]);
        let b18 = buf(host, 48, &[(0x08, f(0.0)), (0x18, f(0.0)), (0x28, f(-1.0))]);
        // The heap: slot 1 is the alpha texture (slot 0 too: unused). Entries {va, id, min LOD 0}.
        let heap = host
            .device
            .newBufferWithLength_options(48, MTLResourceOptions::StorageModeShared)
            .expect("a buffer");
        let id = alpha.gpuResourceID().to_raw();
        // SAFETY: two entries of three words.
        unsafe {
            heap.contents()
                .as_ptr()
                .cast::<[u64; 3]>()
                .cast::<[[u64; 3]; 2]>()
                .write([[0, id, 0], [0, id, 0]])
        };
        let heap = Shared(heap);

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
            n355: 3,
            n356: 1,
            nheap: 2,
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
        // SAFETY: the counters' buffer holds STATS words.
        let before: [u32; STATS] = unsafe {
            kernels
                .stats
                .contents()
                .as_ptr()
                .cast::<[u32; STATS]>()
                .read_volatile()
        };
        let encoder = cmd.computeCommandEncoder().unwrap();
        encoder.useResource_usage(ProtocolObject::from_ref(&*alpha.0), MTLResourceUsage::Read);
        encode(&encoder, kernels, &bound);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 2,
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
        // SAFETY: as above.
        let after: [u32; STATS] = unsafe {
            kernels
                .stats
                .contents()
                .as_ptr()
                .cast::<[u32; STATS]>()
                .read_volatile()
        };
        let counted: Vec<u32> = (0..STATS).map(|i| after[i] - before[i]).collect();
        for v in [va_o, va_n, va_m, va_f, va_1, va_2] {
            rt_accel::mapping_replaced(v as usize, 64);
        }
        drop((blas_o, blas_n, blas_m, blas_f, mem));
        (words(&u44, 8, 8), counted)
    }

    /// The texel (hx, hy) of u44 the decode gives: `lit`, `half`, `fade` for first-pass /
    /// averaged visibilities 1, 0.5, 0.75 (see `run_tile`).
    fn want(hx: usize, hy: usize, lit: u32, half: u32, fade: u32) -> u32 {
        if hy >= 4 {
            return if (hx, hy) == (0, 4) { 0 } else { lit };
        }
        match hx {
            0 => {
                if hy == 0 {
                    fade
                } else {
                    lit
                }
            }
            1 | 2 | 4 => half,
            _ => lit,
        }
    }

    fn check(texels: &[u32], lit: u32, half: u32, fade: u32) -> Vec<String> {
        let mut failures = Vec::new();
        for hy in 0..8 {
            for hx in 0..8 {
                let w = want(hx, hy, lit, half, fade);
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

    /// Shadowed by the first structure (opaque, alpha-accepted, material-accepted), only by the
    /// second with its distance fade, unshadowed (miss, alpha-rejected, material-rejected,
    /// masked out, culled), the second pass taken (group 0) and not (group 1), a sky quad, and
    /// the history blend with a known previous value (count 3, byte 128).
    #[test]
    fn rt_distant_shadow_32_two_structures_second_pass_and_history() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let (texels, counted) = run_tile(false);
        let mut failures = check(&texels, 0x4a9, 0x48f, 0x49c);
        // Counters: 64 threads in view; 1 sky; traversal 1: 64 rays (the sky quad traces before
        // its depth test), 12 hits (group 0 lx 1, 2, 4); traversal 2: 52 rays, 1 hit; one group
        // takes the second pass: 32 rays of traversal 3 and 32 of traversal 4, no hits; candidates
        // decided by the material word 8 (lx 4, 5), alpha-tested 8 (lx 2, 3), accepted 8 (lx 2, 4);
        // no reset; 63 threads blended.
        let want_counts = [64, 1, 64, 12, 52, 1, 1, 32, 0, 32, 0, 8, 8, 8, 0, 63];
        if counted != want_counts {
            failures.push(format!("counters {counted:?}, want {want_counts:?}"));
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// The same scene with b33 dword 53 set: the history is reset (count 0) in both groups, the
    /// second pass still taken where the visibilities differ.
    #[test]
    fn rt_distant_shadow_32_reset_stores_count_zero() {
        if crate::metal::test_host().is_none() {
            return;
        }
        let (texels, counted) = run_tile(true);
        let mut failures = check(&texels, 255, 180, 221);
        let want_counts = [64, 1, 64, 12, 52, 1, 1, 32, 0, 32, 0, 8, 8, 8, 63, 0];
        if counted != want_counts {
            failures.push(format!("counters {counted:?}, want {want_counts:?}"));
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
